from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class ProjectConfig:
    name: str
    root: Path
    raw: dict[str, Any]
    models: dict[str, dict[str, Any]] = field(default_factory=dict)
    teacher: dict[str, Any] = field(default_factory=dict)
    dataset: dict[str, Any] = field(default_factory=dict)
    eval_cfg: dict[str, Any] = field(default_factory=dict)
    export_cfg: dict[str, Any] = field(default_factory=dict)
    publish_cfg: dict[str, Any] = field(default_factory=dict)

    @property
    def artifacts_dir(self) -> Path:
        return REPO_ROOT / "artifacts" / self.name

    @property
    def runs_dir(self) -> Path:
        return self.artifacts_dir / "runs"

    @property
    def data_dir(self) -> Path:
        return self.artifacts_dir / "data"

    def resolve_path(self, rel_or_abs: str | Path) -> Path:
        p = Path(rel_or_abs).expanduser()
        return p if p.is_absolute() else (self.root / p).resolve()

    def model_spec(self, alias: str) -> dict[str, Any]:
        if alias not in self.models:
            known = ", ".join(sorted(self.models.keys()))
            raise KeyError(f"Unknown model alias '{alias}' for project '{self.name}'. Known: {known}")
        return self.models[alias]

    def resolve_run_dir(self, run_id: str) -> Path:
        if run_id == "latest":
            return self._resolve_latest_run_dir()
        target = self.runs_dir / run_id
        if not target.exists():
            raise FileNotFoundError(f"Run directory not found: {target}")
        return target

    def _passed_run_ids(self) -> set[str]:
        """Run ids marked successful in the experiment ledger (registry/runs.jsonl)."""
        from core.registry.ledger import load_runs

        return {
            r["run_id"]
            for r in load_runs(repo_root=REPO_ROOT)
            if r.get("project") == self.name and r.get("passed") is True and r.get("run_id")
        }

    def _is_latest_eligible(self, run_dir: Path, passed_ids: set[str]) -> bool:
        """A run is eligible for 'latest' when it is complete, not a dry/failed
        attempt, compatible with this project, and marked successful. Only
        runs whose run.json carries no ``status`` field (historical runs
        predating status fields) fall back to a passed ledger entry; any
        other status — including 'running' — is judged solely by run.json."""
        meta_path = run_dir / "run.json"
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if not isinstance(meta, dict):
            return False
        if meta.get("project", self.name) != self.name:
            return False
        if meta.get("dry_run") is True or meta.get("status") in {"dry_run", "dry-run", "failed", "error"}:
            return False
        outputs = meta.get("outputs") or []
        if any(not (run_dir / rel).exists() for rel in outputs):
            return False
        status = meta.get("status")
        if status is None:
            return run_dir.name in passed_ids
        return status == "success"

    def _resolve_latest_run_dir(self) -> Path:
        if not self.runs_dir.exists():
            raise FileNotFoundError(f"No runs found in {self.runs_dir}")
        passed_ids = self._passed_run_ids()
        candidates = sorted(
            [
                p
                for p in self.runs_dir.iterdir()
                if p.is_dir() and (p / "run.json").exists() and self._is_latest_eligible(p, passed_ids)
            ],
            key=lambda p: (p.stat().st_mtime, p.name),
            reverse=True,
        )
        if not candidates:
            raise FileNotFoundError(
                f"No successful run directories for project '{self.name}' in {self.runs_dir}"
            )
        return candidates[0]


def load_project(name: str, repo_root: Path = REPO_ROOT) -> ProjectConfig:
    if name == "example-quickstart":
        from dataclasses import replace

        return replace(load_project("example", repo_root), name=name)
    project_root = repo_root / "projects" / name
    cfg_path = project_root / "project.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Project config not found: {cfg_path}")
    raw = yaml.safe_load(cfg_path.read_text()) or {}
    return ProjectConfig(
        name=raw.get("name", name),
        root=project_root,
        raw=raw,
        models=raw.get("models", {}),
        teacher=raw.get("teacher", {}),
        dataset=raw.get("dataset", {}),
        eval_cfg=raw.get("eval", {}),
        export_cfg=raw.get("export", {}),
        publish_cfg=raw.get("publish", {}),
    )


def load_preset(preset_name: str, repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    path = Path(preset_name)
    if not path.is_absolute():
        if not preset_name.endswith(".yaml"):
            path = repo_root / "configs" / f"{preset_name}.yaml"
        else:
            path = repo_root / "configs" / preset_name
    if not path.exists():
        raise FileNotFoundError(f"Training preset not found: {path}")
    return yaml.safe_load(path.read_text()) or {}
