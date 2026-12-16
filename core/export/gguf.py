"""GGUF export via a pinned llama.cpp checkout.

This module only shells out to the pinned llama.cpp conversion and quantization
entry points (convert_hf_to_gguf.py, llama-quantize) using argv lists; it never
runs local engine inference. Transactional staging/promotion is owned by
core.export.fuse.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

# Pinned llama.cpp entry points and quantization recipe (see docs/exports.md).
CONVERT_SCRIPT_NAME = "convert_hf_to_gguf.py"
QUANTIZE_BIN_NAME = "llama-quantize"
PINNED_QUANT_TYPE = "Q4_K_M"


def resolve_llama_cpp_dir(llama_cpp_dir: Path | str | None, export_cfg: dict[str, Any]) -> Path:
    """Resolve the llama.cpp checkout from the explicit argument or export config."""
    candidate = llama_cpp_dir or export_cfg.get("llama_cpp_dir")
    if not candidate:
        raise ValueError(
            "GGUF export requires llama_cpp_dir: pass llama_cpp_dir= or set "
            "export.llama_cpp_dir in project.yaml to a llama.cpp checkout containing "
            f"{CONVERT_SCRIPT_NAME} and {QUANTIZE_BIN_NAME}."
        )
    resolved = Path(candidate).expanduser().resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"llama_cpp_dir does not exist: {resolved}")
    return resolved


def convert_hf_to_gguf(
    bf16_dir: Path,
    out_gguf: Path,
    llama_cpp_dir: Path,
) -> Path:
    """Convert a fused BF16/HF directory to an F16 GGUF via the pinned converter."""
    script = llama_cpp_dir / CONVERT_SCRIPT_NAME
    if not script.is_file():
        raise FileNotFoundError(
            f"Pinned converter not found: {script}. Check out the pinned llama.cpp "
            "revision documented in docs/exports.md."
        )
    cmd = [
        sys.executable,
        str(script),
        str(bf16_dir),
        "--outtype",
        "f16",
        "--outfile",
        str(out_gguf),
    ]
    subprocess.run(cmd, check=True)
    if not out_gguf.is_file():
        raise RuntimeError(f"GGUF conversion produced no output file: {out_gguf}")
    return out_gguf


def quantize_gguf(
    f16_gguf: Path,
    out_gguf: Path,
    llama_cpp_dir: Path,
    quant_type: str = PINNED_QUANT_TYPE,
) -> Path:
    """Quantize an F16 GGUF using the pinned llama-quantize binary (Q4_K_M by default)."""
    quant_bin = llama_cpp_dir / QUANTIZE_BIN_NAME
    if not quant_bin.is_file():
        raise FileNotFoundError(
            f"Pinned quantizer not found: {quant_bin}. Build llama.cpp in {llama_cpp_dir}."
        )
    cmd = [str(quant_bin), str(f16_gguf), str(out_gguf), quant_type]
    subprocess.run(cmd, check=True)
    if not out_gguf.is_file():
        raise RuntimeError(f"GGUF quantization produced no output file: {out_gguf}")
    return out_gguf