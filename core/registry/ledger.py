from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from core.config import REPO_ROOT


def ledger_path(repo_root: Path = REPO_ROOT) -> Path:
    return repo_root / "registry" / "runs.jsonl"


def leaderboard_path(repo_root: Path = REPO_ROOT) -> Path:
    return repo_root / "registry" / "LEADERBOARD.md"


def append_run(record: dict[str, Any], repo_root: Path = REPO_ROOT) -> Path:
    path = ledger_path(repo_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def load_runs(repo_root: Path = REPO_ROOT) -> list[dict[str, Any]]:
    path = ledger_path(repo_root)
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def write_leaderboard(repo_root: Path = REPO_ROOT) -> Path:
    runs = load_runs(repo_root)
    out = leaderboard_path(repo_root)
    out.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# mlx-forge Experiment Leaderboard",
        "",
        "| Run ID | Project | Model | Size (MB) | Status | Metrics | Git SHA |",
        "| :--- | :--- | :--- | ---: | :---: | :--- | :--- |",
    ]
    for r in reversed(runs):
        status = "PASS" if r.get("passed") else "FAIL"
        size = f"{r['size_mb']:.1f}" if isinstance(r.get("size_mb"), (int, float)) else "—"
        metrics = r.get("metrics") or {}
        metrics_str = ", ".join(f"{k}={v}" for k, v in metrics.items()) if metrics else "—"
        lines.append(
            f"| `{r.get('run_id', '—')}` | `{r.get('project', '—')}` | `{r.get('model_alias', '—')}` "
            f"| {size} | **{status}** | {metrics_str} | `{r.get('git_sha', '—')}` |"
        )
    if not runs:
        lines.append("| *(no runs yet)* | — | — | — | — | — | — |")

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
