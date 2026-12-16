from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from core.config import ProjectConfig
from core.registry.ledger import append_run, write_leaderboard


def _extract_metrics(stdout: str, patterns: dict[str, str]) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    for key, pat in patterns.items():
        m = re.search(pat, stdout, flags=re.MULTILINE)
        if not m:
            continue
        raw = m.group(1)
        try:
            metrics[key] = float(raw)
        except ValueError:
            metrics[key] = raw
    return metrics


def run_eval(
    project: ProjectConfig,
    run_id: str,
    *,
    gateway_model: str | None = None,
    cases: Path | None = None,
) -> dict[str, Any]:
    """Score a model explicitly registered with the gateway; never guess a deployment."""
    run_dir = project.resolve_run_dir(run_id)
    meta = json.loads((run_dir / "run.json").read_text())
    model = (
        gateway_model
        or os.environ.get("CUTTER_GATEWAY_MODEL")
        or project.eval_cfg.get("gateway_model")
    )
    if not model:
        raise ValueError("Register the export with the gateway and pass --gateway-model")
    if not meta.get("fused_model_dir") or not Path(meta["fused_model_dir"]).is_dir():
        raise FileNotFoundError("Export this run before evaluation")
    fused_dir = Path(meta["fused_model_dir"])
    template = project.eval_cfg.get("command")
    if not template:
        raise ValueError(f"No eval.command configured in {project.root / 'project.yaml'}")
    values = {
        "base_url": os.environ.get("CUTTER_GATEWAY_URL", "http://localhost:4000/v1"),
        "model": model,
        "model_path": str(fused_dir),
        "run_dir": str(run_dir),
        "project_root": str(project.root),
    }
    formatted = template.format(**{k: shlex.quote(v) for k, v in values.items()})
    if cases:
        formatted += " --cases " + shlex.quote(str(cases))
    proc = subprocess.run(
        formatted,
        shell=True,
        check=False,
        cwd=project.resolve_path(project.eval_cfg.get("cwd", ".")),
        capture_output=True,
        text=True,
    )

    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    (run_dir / "eval.log").write_text(combined, encoding="utf-8")

    patterns = project.eval_cfg.get("metric_patterns", {})
    metrics = _extract_metrics(combined, patterns)

    manifest_mb = None
    manifest_path = fused_dir / "manifest.json"
    if manifest_path.exists():
        manifest_mb = json.loads(manifest_path.read_text()).get("total_mb")

    record = {
        "timestamp": datetime.now(UTC).isoformat(),
        "run_id": meta["run_id"],
        "project": project.name,
        "model_alias": meta["model_alias"],
        "base_model": meta["base_model"],
        "git_sha": meta.get("git_sha", "unknown"),
        "size_mb": manifest_mb,
        "exit_code": proc.returncode,
        "passed": proc.returncode == 0,
        "metrics": metrics,
    }
    append_run(record)
    write_leaderboard()
    print(f"[eval] exit={proc.returncode} metrics={metrics}")
    return record
