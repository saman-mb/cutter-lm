from __future__ import annotations

import json
from pathlib import Path

from core.config import ProjectConfig


def publish_model(
    project: ProjectConfig,
    run_id: str,
    *,
    repo_id_override: str | None = None,
    private: bool | None = None,
) -> str:
    """Upload a fused MLX model directory to Hugging Face Hub."""
    from huggingface_hub import HfApi

    run_dir = project.resolve_run_dir(run_id)
    meta = json.loads((run_dir / "run.json").read_text())
    fused_dir = Path(meta.get("fused_model_dir", ""))
    if not fused_dir.exists():
        raise FileNotFoundError(
            f"Fused model not found for run '{meta['run_id']}'. Run `make fuse PROJECT={project.name} RUN={run_id}` first."
        )

    repo_id = repo_id_override or project.publish_cfg.get("hf_repo_template", "").format(
        project=project.name,
        model=meta["model_alias"],
        run_id=meta["run_id"],
    )
    if not repo_id:
        raise ValueError(
            "No publish destination configured. Set publish.hf_repo_template in project.yaml or pass --repo-id."
        )
    is_private = bool(project.publish_cfg.get("private", True)) if private is None else private

    api = HfApi()
    api.create_repo(repo_id=repo_id, private=is_private, exist_ok=True)
    url = api.upload_folder(
        folder_path=str(fused_dir),
        repo_id=repo_id,
        commit_message=f"Upload {meta['run_id']} ({meta['model_alias']} {meta.get('git_sha', '')})",
    )
    print(f"[publish] uploaded {fused_dir} -> {repo_id} ({url})")
    return str(url)
