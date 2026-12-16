"""Transactional export of fused models to MLX and GGUF with SHA-256 manifests.

Export formats ('mlx4', 'mlx8', 'gguf') are built into a temporary sibling
staging directory next to the run's final output directories and promoted
atomically only after every format succeeds. BF16 fused weights are retained
until all formats succeed, and a failure leaves the previous valid output
untouched. See docs/exports.md for pinned tools and prerequisites.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from core.config import ProjectConfig
from core.export import gguf as gguf_export

MANIFEST_VERSION = 2
DEFAULT_VERIFY_PROMPT = "Reply with OK."

# Accepted MLX formats are mlx<N> for N in 2..8 (mlx4/mlx8 are the documented defaults).
_MLX_FORMAT_RE = re.compile(r"^mlx([2-8])$")

_TOKENIZER_FILENAMES = {
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "chat_template.jinja",
}


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(model_dir: Path, meta: dict[str, Any]) -> Path:
    """Write manifest.json: versioned, relative-path SHA-256 checksums for the export."""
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
        "manifest_version": MANIFEST_VERSION,
        **meta,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "files": files,
        # Never verified by construction; _record_verification sets this after a
        # successful gateway check, so manifests can't claim verification early.
        "verified": False,
    }
    out = model_dir / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    return out


def _resolve_formats(
    export_cfg: dict[str, Any], requested: Sequence[str] | None, q_bits: int
) -> list[str]:
    if requested is None:
        configured = export_cfg.get("formats")
        requested = list(configured) if configured else [f"mlx{q_bits}"]
    formats: list[str] = []
    for fmt in requested:
        if fmt not in formats:
            formats.append(fmt)
    for fmt in formats:
        if fmt == "gguf" or _MLX_FORMAT_RE.match(fmt):
            continue
        raise ValueError(
            f"Unsupported export format '{fmt}'. Supported formats: mlx<N> "
            "(e.g. mlx4, mlx8) and gguf."
        )
    return formats


def _output_dir_name(fmt: str) -> str:
    match = _MLX_FORMAT_RE.match(fmt)
    if match:
        return f"fused-{match.group(1)}bit"
    return "fused-gguf"


def _tokenizer_metadata(source_dir: Path) -> dict[str, Any]:
    chat_template: str | None = None
    tc_path = source_dir / "tokenizer_config.json"
    if tc_path.is_file():
        try:
            chat_template = json.loads(tc_path.read_text()).get("chat_template")
        except (json.JSONDecodeError, OSError):
            chat_template = None
    if chat_template is None:
        jinja_path = source_dir / "chat_template.jinja"
        if jinja_path.is_file():
            chat_template = jinja_path.read_text()
    files = sorted(
        p.name for p in source_dir.iterdir() if p.is_file() and p.name in _TOKENIZER_FILENAMES
    )
    return {
        "files": files,
        "chat_template_present": chat_template is not None,
        "chat_template": chat_template,
    }


def _export_meta(
    project: ProjectConfig,
    meta: dict[str, Any],
    fmt: str,
    base_model: str,
    q_group_size: int,
    llama_cpp_root: Path | None,
    tokenizer_meta: dict[str, Any],
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "run_id": meta["run_id"],
        "project": project.name,
        "model_alias": meta["model_alias"],
        "base_model": base_model,
        "format": fmt,
        "git_sha": meta.get("git_sha", "unknown"),
        "exported_at": _utc_now_iso(),
        "tokenizer": tokenizer_meta,
    }
    match = _MLX_FORMAT_RE.match(fmt)
    if match:
        out["quantize_bits"] = int(match.group(1))
        out["quantize_group_size"] = q_group_size
    else:
        out["gguf_quant_type"] = gguf_export.PINNED_QUANT_TYPE
        out["llama_cpp_dir"] = str(llama_cpp_root)
        out["llama_cpp_commit"] = project.export_cfg.get("llama_cpp_commit") or "unknown"
    return out


def _rollback_batch(batch: list[tuple[Path, Path | None]]) -> list[Path]:
    """Undo a partial batch promotion: remove newly promoted content, restore backups.

    ``batch`` holds (original_path, backup_path_or_None) pairs. Entries with a
    backup are put back in place; entries without one only existed after the
    batch started and are removed. Returns the backups that could not be
    restored -- those must be preserved for manual recovery, never deleted.
    """
    orphans: list[Path] = []
    for original, backup in reversed(batch):
        try:
            if original.is_dir() and not original.is_symlink():
                shutil.rmtree(original)
            elif original.exists() or original.is_symlink():
                original.unlink()
            if backup is not None:
                backup.rename(original)
        except OSError:
            if backup is not None:
                orphans.append(backup)
    return orphans


def _quantize_format(
    fmt: str,
    bf16_dir: Path,
    staged_dir: Path,
    q_group_size: int,
    llama_cpp_root: Path | None,
    model_alias: str,
) -> None:
    match = _MLX_FORMAT_RE.match(fmt)
    if match:
        cmd = [
            sys.executable,
            "-m",
            "mlx_lm",
            "convert",
            "--hf-path",
            str(bf16_dir),
            "--mlx-path",
            str(staged_dir),
            "-q",
            "--q-bits",
            match.group(1),
            "--q-group-size",
            str(q_group_size),
        ]
        print(f"[fuse] quantize ({fmt}): {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        return

    staged_dir.mkdir(parents=True, exist_ok=True)
    f16_gguf = staged_dir.parent / "intermediate-f16.gguf"
    gguf_export.convert_hf_to_gguf(bf16_dir, f16_gguf, llama_cpp_root)
    gguf_export.quantize_gguf(
        f16_gguf, staged_dir / f"{model_alias}.gguf", llama_cpp_root
    )


def _chat_completion_via_gateway(
    base_url: str, api_key: str, model: str, prompt: str, *, timeout: float = 60.0
) -> str:
    """Call an OpenAI-compatible gateway (no raw local engine inference)."""
    url = base_url.rstrip("/") + "/chat/completions"
    payload = json.dumps(
        {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 64}
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=payload, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.load(resp)
    return data["choices"][0]["message"]["content"] or ""


def _verify_export(project: ProjectConfig, fmt: str) -> dict[str, Any]:
    """Opt-in gateway smoke test; requires an explicit model mapping.

    Returns a status dict. A nonempty gateway reply is recorded as
    'gateway_smoke_test'; artifact identity is never inferred from it, so no
    status here counts as artifact verification.
    """
    verify_cfg = project.export_cfg.get("verify") or {}
    if not verify_cfg.get("enabled", False):
        return {"status": "unverified", "reason": "verification_disabled"}
    gateway_model = (verify_cfg.get("model_map") or {}).get(fmt)
    if not gateway_model:
        return {"status": "unverified", "reason": "no_gateway_model_mapping"}
    base_url = verify_cfg.get("gateway_base_url")
    if not base_url:
        return {"status": "unverified", "reason": "no_gateway_base_url"}
    api_key = os.environ.get(str(verify_cfg.get("api_key_env", "OPENAI_API_KEY")), "")
    prompt = str(verify_cfg.get("prompt", DEFAULT_VERIFY_PROMPT))
    try:
        reply = _chat_completion_via_gateway(base_url, api_key, gateway_model, prompt)
    except (OSError, http.client.HTTPException, ValueError, KeyError) as exc:
        # A gateway transport/protocol error must not fail a valid export.
        return {"status": "unverified", "reason": f"gateway_error: {exc}"}
    if not reply.strip():
        return {"status": "unverified", "reason": "empty_gateway_response"}
    # A nonempty reply only proves the gateway endpoint answered for the mapped
    # model id. Artifact identity is not inferred from that, so this is recorded
    # as a smoke test and never as an artifact-verification claim.
    return {
        "status": "gateway_smoke_test",
        "gateway_model": gateway_model,
        "verified_at": _utc_now_iso(),
        "response_chars": len(reply.strip()),
        "artifact_verified": False,
    }


def _record_verification(target_dir: Path, result: dict[str, Any]) -> None:
    manifest_path = target_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["verification"] = result
    # "verified" requires artifact-specific evidence (e.g. checksum comparison
    # against the exported build); a gateway smoke test never sets it.
    manifest["verified"] = bool(result.get("artifact_verified", False))
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


def fuse_and_quantize(
    project: ProjectConfig,
    run_id: str,
    *,
    dry_run: bool = False,
    formats: Sequence[str] | None = None,
    llama_cpp_dir: Path | str | None = None,
) -> Path:
    """Fuse LoRA adapter into BF16 weights, then export the requested formats.

    Formats are 'mlx4'/'mlx8' (mlx_lm-quantized MLX) and 'gguf' (pinned llama.cpp
    convert_hf_to_gguf.py + llama-quantize Q4_K_M). With formats=None the default
    is taken from export.formats or derived from export.quantize_bits (legacy
    behavior). All outputs are staged in a temporary sibling directory and
    promoted only after every format succeeds; promotion is a single batch --
    targets and run.json are backed up into a unique rollback directory until
    the whole batch (including run.json) is in place, and any failure restores
    the previous outputs and metadata exactly. Returns the primary export
    directory.
    """
    run_dir = project.resolve_run_dir(run_id)
    meta = json.loads((run_dir / "run.json").read_text())
    base_model = meta["base_model"]
    adapter_dir = Path(meta["adapter_dir"])

    q_bits = int(project.export_cfg.get("quantize_bits", 4))
    q_group_size = int(project.export_cfg.get("quantize_group_size", 64))
    keep_bf16 = bool(project.export_cfg.get("keep_bf16_fused", False))
    requested = _resolve_formats(project.export_cfg, formats, q_bits)
    llama_cpp_root = (
        gguf_export.resolve_llama_cpp_dir(llama_cpp_dir, project.export_cfg)
        if "gguf" in requested
        else None
    )

    targets = {fmt: run_dir / _output_dir_name(fmt) for fmt in requested}
    primary = targets[requested[0]]

    if dry_run:
        print(f"[fuse] dry run: would export [{', '.join(requested)}] -> {primary}")
        return primary

    stage_root = Path(tempfile.mkdtemp(prefix=".export-staging-", dir=run_dir))
    bf16_dir = stage_root / "fused-bf16"
    try:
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
        print(f"[fuse] step 1 (BF16 fuse): {' '.join(fuse_cmd)}")
        subprocess.run(fuse_cmd, check=True)

        tokenizer_meta = _tokenizer_metadata(bf16_dir)
        for fmt in requested:
            staged = stage_root / _output_dir_name(fmt)
            _quantize_format(fmt, bf16_dir, staged, q_group_size, llama_cpp_root, meta["model_alias"])
            manifest_path = build_manifest(
                staged,
                _export_meta(
                    project, meta, fmt, base_model, q_group_size, llama_cpp_root, tokenizer_meta
                ),
            )
            print(f"[fuse] staged {fmt} -> {staged} (manifest={manifest_path})")

        # Promote the whole batch transactionally: back up every path that will
        # be replaced (each target plus run.json) into a unique rollback
        # directory first, then move the staged outputs and new run.json into
        # place. Backups are only deleted once the entire batch succeeded; any
        # failure restores the previous state exactly.
        placements: list[tuple[Path, Path]] = [
            (targets[fmt], stage_root / _output_dir_name(fmt)) for fmt in requested
        ]
        if keep_bf16:
            placements.append((run_dir / "fused-bf16", bf16_dir))
        run_json = run_dir / "run.json"
        meta["export_formats"] = requested
        meta["exports"] = {fmt: str(targets[fmt]) for fmt in requested}

        rollback_dir = Path(tempfile.mkdtemp(prefix=".export-rollback-", dir=run_dir))
        batch: list[tuple[Path, Path | None]] = []
        try:
            for original, _staged in [*placements, (run_json, None)]:
                if original.exists():
                    backup = rollback_dir / original.name
                    original.rename(backup)
                    batch.append((original, backup))
                else:
                    batch.append((original, None))
            for original, staged in placements:
                staged.rename(original)
                print(f"[fuse] promoted -> {original}")
            meta["verification"] = {fmt: _verify_export(project, fmt) for fmt in requested}
            for fmt in requested:
                _record_verification(targets[fmt], meta["verification"][fmt])
            meta["fused_model_dir"] = str(primary)
            meta["manifest_path"] = str(primary / "manifest.json")
            meta_text = json.dumps(meta, indent=2) + "\n"
            run_json.write_text(meta_text)
        except BaseException:
            orphans = _rollback_batch(batch)
            if orphans:
                print(
                    f"[fuse] WARNING: restore failed for {orphans}; backups preserved "
                    f"in {rollback_dir} for manual recovery",
                    file=sys.stderr,
                )
            else:
                shutil.rmtree(rollback_dir, ignore_errors=True)
            raise
        shutil.rmtree(rollback_dir, ignore_errors=True)
        print(f"[fuse] ready: {primary} (manifest={primary / 'manifest.json'})")
        return primary
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)