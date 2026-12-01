from __future__ import annotations

import glob
import json
import re
from collections.abc import Iterable
from pathlib import Path

TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize_text(text: str) -> str:
    return " ".join(TOKEN_RE.findall(text.lower()))


def word_ngrams(tokens: list[str], n: int = 3) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _extract_texts_from_file(path: Path) -> list[str]:
    texts: list[str] = []
    if path.suffix == ".json":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return texts
        # Support Nori-style eval suites: {"cases": [{"turns": [{"text": "..."}]}]}
        if isinstance(data, dict) and isinstance(data.get("cases"), list):
            for case in data["cases"]:
                for turn in case.get("turns", []):
                    if isinstance(turn, dict) and isinstance(turn.get("text"), str):
                        texts.append(turn["text"])
        elif isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    for key in ("text", "prompt", "user", "input"):
                        if isinstance(item.get(key), str):
                            texts.append(item[key])
    elif path.suffix == ".jsonl":
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                if isinstance(obj.get("user_text"), str):
                    texts.append(obj["user_text"])
                for msg in obj.get("messages", []):
                    if isinstance(msg, dict) and msg.get("role") == "user" and isinstance(msg.get("content"), str):
                        texts.append(msg["content"])
    else:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                texts.append(line.strip())
    return texts


class LeakageFirewall:
    """Blocks exact and high-overlap near-duplicate training prompts against held-out eval sets."""

    def __init__(self, eval_texts: Iterable[str], *, jaccard_threshold: float = 0.8) -> None:
        self.jaccard_threshold = jaccard_threshold
        self.exact: set[str] = set()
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
        collected: list[str] = []
        for pattern in patterns:
            expanded = Path(pattern).expanduser()
            glob_str = str(expanded if expanded.is_absolute() or base_dir is None else (base_dir / expanded))
            for match in sorted(glob.glob(glob_str, recursive=True)):
                p = Path(match)
                if p.is_file():
                    collected.extend(_extract_texts_from_file(p))
        return cls(collected, jaccard_threshold=jaccard_threshold)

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
