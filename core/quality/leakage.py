from __future__ import annotations

import glob
import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize_text(text: str) -> str:
    return " ".join(TOKEN_RE.findall(text.lower()))


def word_ngrams(tokens: list[str], n: int = 3) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _extract_items_from_file(path: Path) -> list[dict[str, Any]]:
    """Extract {"text": str, "family_id": str | None} pairs from one eval fixture file."""
    items: list[dict[str, Any]] = []
    if path.suffix == ".json":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return items
        # Eval suites may be {"cases": [{"turns": [{"text": "..."}]}]} with optional
        # case-level "family_id" / "user_text" used for heldout-family firewall checks.
        if isinstance(data, dict) and isinstance(data.get("cases"), list):
            for case in data["cases"]:
                if not isinstance(case, dict):
                    continue
                family_id = case.get("family_id")
                if isinstance(case.get("user_text"), str):
                    items.append({"text": case["user_text"], "family_id": family_id})
                for turn in case.get("turns", []):
                    if isinstance(turn, dict) and isinstance(turn.get("text"), str):
                        items.append({"text": turn["text"], "family_id": family_id})
        elif isinstance(data, list):
            # Bare array of cases, e.g. [{"id": ..., "user_text": ..., "family_id": ..., ...}].
            for item in data:
                if isinstance(item, dict):
                    family_id = item.get("family_id")
                    for key in ("text", "prompt", "user", "input", "user_text"):
                        if isinstance(item.get(key), str):
                            items.append({"text": item[key], "family_id": family_id})
    elif path.suffix == ".jsonl":
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                family_id = obj.get("family_id")
                if isinstance(obj.get("user_text"), str):
                    items.append({"text": obj["user_text"], "family_id": family_id})
                for msg in obj.get("messages", []):
                    if (
                        isinstance(msg, dict)
                        and msg.get("role") == "user"
                        and isinstance(msg.get("content"), str)
                    ):
                        items.append({"text": msg["content"], "family_id": family_id})
    else:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                items.append({"text": line.strip(), "family_id": None})
    return items


def _extract_texts_from_file(path: Path) -> list[str]:
    return [item["text"] for item in _extract_items_from_file(path)]


class LeakageFirewall:
    """Blocks exact and high-overlap near-duplicate training prompts against held-out eval sets."""

    def __init__(
        self,
        eval_texts: Iterable[str],
        *,
        jaccard_threshold: float = 0.8,
        family_ids: Iterable[str] = (),
    ) -> None:
        self.jaccard_threshold = jaccard_threshold
        self.exact: set[str] = set()
        self.family_ids: set[str] = {str(f).strip() for f in family_ids if str(f).strip()}
        self.eval_ngrams: list[tuple[str, set[tuple[str, ...]]]] = []
        for raw in eval_texts:
            norm = normalize_text(raw)
            if not norm:
                continue
            self.exact.add(norm)
            toks = norm.split()
            if len(toks) >= 4:
                self.eval_ngrams.append((norm, word_ngrams(toks, n=3)))

    @classmethod
    def from_patterns(
        cls,
        patterns: Iterable[str],
        *,
        base_dir: Path | None = None,
        jaccard_threshold: float = 0.8,
    ) -> LeakageFirewall:
        texts: list[str] = []
        family_ids: list[str] = []
        for pattern in patterns:
            expanded = Path(pattern).expanduser()
            glob_str = str(
                expanded if expanded.is_absolute() or base_dir is None else (base_dir / expanded)
            )
            for match in sorted(glob.glob(glob_str, recursive=True)):
                p = Path(match)
                if p.is_file():
                    for item in _extract_items_from_file(p):
                        texts.append(item["text"])
                        if item.get("family_id") is not None:
                            family_ids.append(str(item["family_id"]))
        return cls(texts, jaccard_threshold=jaccard_threshold, family_ids=family_ids)

    def check_family(self, family_id: str | None) -> bool:
        """True when the record's family_id belongs to a held-out eval family."""
        if family_id is None:
            return False
        return str(family_id).strip() in self.family_ids

    def check(self, candidate_text: str) -> tuple[bool, str | None]:
        """Returns (is_leaked, matched_eval_text)."""
        norm = normalize_text(candidate_text)
        if not norm:
            return False, None
        if norm in self.exact:
            return True, norm
        toks = norm.split()
        if len(toks) < 4:
            return False, None
        cand_ng = word_ngrams(toks, n=3)
        if not cand_ng:
            return False, None
        for eval_norm, eval_ng in self.eval_ngrams:
            inter = len(cand_ng & eval_ng)
            if inter == 0:
                continue
            union = len(cand_ng | eval_ng)
            if union > 0 and (inter / union) >= self.jaccard_threshold:
                return True, eval_norm
        return False, None
