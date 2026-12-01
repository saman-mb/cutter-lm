from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from core.config import ProjectConfig


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(model_dir: Path, meta: dict[str, Any]) -> Path:
    files = {}
    total_bytes = 0
    for p in sorted(model_dir.rglob("*")):
        if p.is_file() and p.name != "manifest.json":
            size = p.stat().st_size
            total_bytes += size
            files[str(p.relative_to(model_dir))] = {
                "bytes": size,
                "sha256": _sha256_file(p),
            }
    manifest = {
        **meta,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "files": files,
    }
    out = model_dir / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    return out


def fuse_and_quantize(
    project: ProjectConfig,
    run_id: str,
    *,
    dry_run: bool = False,
) -> Path:
    """Fuse LoRA adapter into BF16 weights, then quantize once to 4-bit/8-bit MLX."""
    run_dir = project.resolve_run_dir(run_id)
    meta = json.loads((run_dir / "run.json").read_text())
    base_model = meta["base_model"]
    adapter_dir = Path(meta["adapter_dir"])

    q_bits = int(project.export_cfg.get("quantize_bits", 4))
    q_group_size = int(project.export_cfg.get("quantize_group_size", 64))
    keep_bf16 = bool(project.export_cfg.get("keep_bf16_fused", False))

    bf16_dir = run_dir / "fused-bf16"
    quant_dir = run_dir / f"fused-{q_bits}bit"

    fuse_cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "fuse",
        "--model",
        base_model,
        "--adapter-path",
        str(adapter_dir),
        "--save-path",
        str(bf16_dir),
    ]
    quant_cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "convert",
        "--hf-path",
        str(bf16_dir),
        "--mlx-path",
        str(quant_dir),
        "-q",
        "--q-bits",
        str(q_bits),
        "--q-group-size",
        str(q_group_size),
    ]

    print(f"[fuse] step 1 (BF16 fuse): {' '.join(fuse_cmd)}")
    print(f"[fuse] step 2 ({q_bits}-bit quant): {' '.join(quant_cmd)}")
    if dry_run:
        return quant_dir

    if bf16_dir.exists():
        shutil.rmtree(bf16_dir)
    if quant_dir.exists():
        shutil.rmtree(quant_dir)

    subprocess.run(fuse_cmd, check=True)
    subprocess.run(quant_cmd, check=True)

    if not keep_bf16 and bf16_dir.exists():
        shutil.rmtree(bf16_dir)

    manifest_path = build_manifest(
        quant_dir,
        {
            "run_id": meta["run_id"],
            "project": project.name,
            "model_alias": meta["model_alias"],
            "base_model": base_model,
            "quantize_bits": q_bits,
            "quantize_group_size": q_group_size,
            "git_sha": meta.get("git_sha", "unknown"),
        },
    )
    meta["fused_model_dir"] = str(quant_dir)
    meta["manifest_path"] = str(manifest_path)
    (run_dir / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[fuse] ready: {quant_dir} (manifest={manifest_path})")
    return quant_dir
