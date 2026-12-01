from __future__ import annotations

import json
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from core.config import ProjectConfig
from core.eval.server import serve_mlx_model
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


def run_eval(project: ProjectConfig, run_id: str) -> dict[str, Any]:
    """Serve a fused run via `mlx_lm.server`, execute project eval_cmd, and log to registry."""
    run_dir = project.resolve_run_dir(run_id)
    meta = json.loads((run_dir / "run.json").read_text())
    fused_dir = Path(meta.get("fused_model_dir", ""))
    if not fused_dir.exists():
        raise FileNotFoundError(
            f"Fused model not found for run '{meta['run_id']}'. Run `make fuse PROJECT={project.name} RUN={run_id}` first."
        )

    cmd_template = project.eval_cfg.get("command")
    if not cmd_template:
        raise ValueError(f"No eval.command configured in {project.root / 'project.yaml'}")
    cwd = project.resolve_path(project.eval_cfg.get("cwd", "."))

    model_alias = meta.get("model_alias")
    model_spec = project.models.get(model_alias, {}) if model_alias else {}
    chat_template_args = (
        meta.get("chat_template_args")
        or model_spec.get("chat_template_args")
        or project.eval_cfg.get("chat_template_args")
    )

    with serve_mlx_model(fused_dir, chat_template_args=chat_template_args) as (base_url, _port):
        formatted = cmd_template.format(
            base_url=base_url,
            model=str(fused_dir),
            model_path=str(fused_dir),
            run_dir=str(run_dir),
            project_root=str(project.root),
        )
        print(f"[eval] running: {formatted} (cwd={cwd})")
        proc = subprocess.run(
            formatted,
            shell=True,
            check=False,
            cwd=cwd,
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
