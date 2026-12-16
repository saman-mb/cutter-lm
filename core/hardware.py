"""Portable hardware discovery and conservative training recommendations.

`detect_hardware()` probes the local machine with stdlib tools only (no torch,
no CUDA/ROCm runtime initialization) and reports graceful ``None`` values when
a probe is unavailable. `doctor(project)` combines that inventory with project
configuration to emit diagnostics and a *conservative* training recommendation:
memory figures for models are clearly labelled estimates, and distributed GPU
memory is never aggregated into a falsely larger single-device budget.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from core.config import REPO_ROOT, ProjectConfig

PROBE_TIMEOUT_SECONDS = 5.0

# Packages whose installed versions doctor reports when present.
KEY_DEPENDENCIES: tuple[str, ...] = ("mlx", "mlx-lm", "huggingface-hub", "jsonschema", "pyyaml", "torch")

# Optional llama.cpp binaries used for GGUF export; never required.
GGUF_TOOLS: tuple[str, ...] = ("llama-quantize", "llama-cli", "llama-convert-hf-to-gguf")

# bf16 LoRA heuristic: 2 bytes/param for weights, plus a factor covering
# activations, gradients, and LoRA optimizer state. A rough planning aid only.
BF16_BYTES_PER_PARAM = 2.0
TRAINING_OVERHEAD_FACTOR = 1.6

# "Qwen3-0.6B", "Qwen2.5-3B-Instruct", "Llama-3.1-8B" -> parameter count.
_PARAM_COUNT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[bB](?![a-zA-Z0-9])")

# user:pass@ in URLs must never be echoed by doctor.
_URL_CREDENTIAL_RE = re.compile(r"(//)([^/@\s:]+):([^/@\s]+)@")


def _run_command(cmd: list[str]) -> str | None:
    """Run a command with a timeout; return stdout or None on any failure."""
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    return proc.stdout


def _to_float(value: str) -> float | None:
    try:
        return float(value.strip())
    except (TypeError, ValueError):
        return None


def _detect_platform() -> str:
    system = platform.system().strip().lower()
    return system or "unknown"


def _detect_processor() -> str:
    return platform.machine().strip().lower() or "unknown"


def _detect_ram_gb() -> float | None:
    system = _detect_platform()
    if system == "darwin":
        out = _run_command(["sysctl", "-n", "hw.memsize"])
        if out is not None:
            mem = _to_float(out)
            if mem:
                return round(mem / (1024**3), 2)
    elif system == "linux":
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    kb = _to_float(line.split()[1])
                    if kb:
                        return round(kb / (1024**2), 2)
        except OSError:
            return None
    return None


def _detect_disk_free_gb() -> float | None:
    try:
        usage = shutil.disk_usage(Path.cwd())
    except OSError:
        return None
    return round(usage.free / (1024**3), 2)


def _detect_metal() -> bool | None:
    """Apple Silicon has Metal; non-Apple Darwin hosts are unknown, not False."""
    if _detect_platform() != "darwin":
        return False
    return True if _detect_processor() == "arm64" else None


def _detect_cuda_gpus() -> list[dict[str, Any]]:
    out = _run_command(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
    if out is None:
        return []
    gpus: list[dict[str, Any]] = []
    for line in out.splitlines():
        name, _, mem_mib = line.rpartition(",")
        name = name.strip()
        mem = _to_float(mem_mib)
        if not name:
            continue
        entry: dict[str, Any] = {"name": name}
        entry["memory_gb"] = round(mem / 1024, 2) if mem else None
        gpus.append(entry)
    return gpus


def _detect_rocm_gpus() -> list[dict[str, Any]]:
    out = _run_command(["rocm-smi", "--showproductname", "--csv"])
    if out is None:
        return []
    gpus: list[dict[str, Any]] = []
    for line in out.splitlines():
        # CSV rows look like: "GPU[0],GPU: AMD Instinct MI300X,..."
        parts = [p.strip() for p in line.split(",")]
        for part in parts:
            if part.upper().startswith("GPU:"):
                name = part[len("GPU:") :].strip()
                if name:
                    gpus.append({"name": name, "memory_gb": None})
                break
    return gpus


def _env_int(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw is None:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value > 0 else None


def _detect_distributed_env() -> dict[str, Any]:
    """Read torchrun/SLURM launcher env without initializing any runtime."""
    world_size = _env_int("WORLD_SIZE") or 1
    local_world_size = _env_int("LOCAL_WORLD_SIZE")
    num_nodes = _env_int("NNODES") or _env_int("SLURM_NNODES")
    if num_nodes is None and local_world_size and local_world_size > 0:
        num_nodes = max(1, world_size // local_world_size)
    if num_nodes is None:
        num_nodes = 1
    master_addr = os.environ.get("MASTER_ADDR") or None
    return {"world_size": world_size, "num_nodes": num_nodes, "master_addr": master_addr}


def detect_hardware() -> dict[str, Any]:
    """Return a JSON-serializable inventory of the local machine.

    Every probe degrades gracefully: unavailable values are ``None`` (scalars)
    or ``[]`` (GPU lists) rather than errors. No training or GPU runtime is
    initialized.
    """
    return {
        "platform": _detect_platform(),
        "processor": _detect_processor(),
        "cpu_count": os.cpu_count(),
        "ram_gb": _detect_ram_gb(),
        "disk_free_gb": _detect_disk_free_gb(),
        "metal": _detect_metal(),
        "gpus": {"cuda": _detect_cuda_gpus(), "rocm": _detect_rocm_gpus()},
        "distributed": _detect_distributed_env(),
    }


# ---------------------------------------------------------------------------
# estimation helpers
# ---------------------------------------------------------------------------


def parse_params_b(base_model: str | None) -> float | None:
    """Extract a parameter count in billions from a model name, e.g. 0.6/3/8."""
    if not base_model:
        return None
    matches = _PARAM_COUNT_RE.findall(base_model)
    if not matches:
        return None
    try:
        return float(matches[-1])
    except ValueError:
        return None


def estimate_training_memory_gb(params_b: float | None) -> float | None:
    """Rough bf16-LoRA training memory estimate. Labelled as an estimate."""
    if params_b is None:
        return None
    return round(params_b * 1e9 * BF16_BYTES_PER_PARAM * TRAINING_OVERHEAD_FACTOR / (1024**3), 2)


def _hf_hub_cache_dir() -> Path:
    explicit = os.environ.get("HUGGINGFACE_HUB_CACHE")
    if explicit:
        return Path(explicit).expanduser()
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _model_snapshot_dir(cache_dir: Path, base_model: str) -> Path:
    org, _, name = base_model.rpartition("/")
    slug = f"models--{org.replace('/', '--') if org else ''}--{name}"
    return cache_dir / slug


# ---------------------------------------------------------------------------
# doctor
# ---------------------------------------------------------------------------


def _check_python() -> dict[str, Any]:
    try:
        pyproject = (REPO_ROOT / "pyproject.toml").read_text()
    except OSError:
        pyproject = ""
    match = re.search(r'requires-python\s*=\s*">=\s*(\d+)\.(\d+)"', pyproject)
    if match:
        required = (int(match.group(1)), int(match.group(2)))
        required_str = f">={required[0]}.{required[1]}"
    else:
        required = (3, 11)  # fallback to the documented floor
        required_str = ">=3.11 (default)"
    return {
        "version": platform.python_version(),
        "required": required_str,
        "ok": sys.version_info >= required,
    }


def _check_dependencies() -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for name in KEY_DEPENDENCIES:
        try:
            version: str | None = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            version = None
        result[name] = {"installed": version is not None, "version": version}
    return result


def _check_model_cache(project: ProjectConfig, cache_dir: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    for alias, spec in (project.models or {}).items():
        base_model = spec.get("base_model") if isinstance(spec, dict) else None
        if not base_model:
            cache[alias] = {"base_model": None, "cached": None, "cache_dir": None}
            continue
        snapshot = _model_snapshot_dir(cache_dir, base_model)
        cache[alias] = {
            "base_model": base_model,
            "cached": (snapshot / "snapshots").is_dir(),
            "cache_dir": str(snapshot),
        }
    return cache


def _check_teacher(teacher: dict[str, Any]) -> dict[str, Any]:
    base_url = teacher.get("base_url") or None
    if base_url:
        base_url = _URL_CREDENTIAL_RE.sub(r"\1***:***@", str(base_url))
    return {
        "configured": bool(base_url and teacher.get("model")),
        "base_url": base_url,
        "model": teacher.get("model") or None,
        "note": "configuration only; no inference or network calls performed",
    }


def _check_dataset(project: ProjectConfig) -> dict[str, Any]:
    ds = project.dataset or {}
    schema_ok = bool(ds.get("schema_path")) and project.resolve_path(ds["schema_path"]).is_file()
    prompt_keys = ("teacher_system_prompt", "student_system_prompt")
    prompts_ok = all(
        bool(ds.get(key)) and project.resolve_path(ds[key]).is_file() for key in prompt_keys
    )
    processed = project.data_dir / "processed"
    processed_ok = (processed / "train.jsonl").is_file() and (processed / "valid.jsonl").is_file()
    return {
        "schema_ok": schema_ok,
        "prompts_ok": prompts_ok,
        "processed_ok": processed_ok,
        "ready": schema_ok and prompts_ok and processed_ok,
    }


def _check_gguf_tools() -> dict[str, dict[str, Any]]:
    return {tool: {"available": shutil.which(tool) is not None} for tool in GGUF_TOOLS}


def _select_backend_and_memory(hw: dict[str, Any]) -> tuple[str | None, float | None, list[str]]:
    """Pick a training backend and its single-device memory budget.

    Distributed GPU memory is deliberately never aggregated: the budget is one
    device's memory, because a naive aggregate would overstate what a single
    (non-distributed) training run can hold.
    """
    notes: list[str] = []
    gpus = hw.get("gpus") or {}
    cuda_mem = [g.get("memory_gb") for g in gpus.get("cuda", []) if g.get("memory_gb")]
    metal = hw.get("metal")
    if hw.get("platform") == "darwin" and metal is not False:
        notes.append("memory budget from unified RAM; Metal training via mlx_lm")
        return "mlx", hw.get("ram_gb"), notes
    if cuda_mem:
        budget = max(cuda_mem)
        notes.append("memory budget is single-GPU maximum, not the multi-GPU aggregate")
        return "cuda", budget, notes
    notes.append("no supported training backend detected on this host")
    return None, None, notes


def _evaluate_model(alias: str, spec: dict[str, Any], hw: dict[str, Any]) -> dict[str, Any]:
    base_model = spec.get("base_model")
    manual_mem = _to_float_safe(spec.get("estimated_memory_gb"))
    override_params = _to_float_safe(spec.get("params_b"))
    params_b = override_params if override_params is not None else parse_params_b(base_model)

    if manual_mem is not None:
        estimated_gb: float | None = manual_mem
        estimate_source = "manual_override"
    else:
        estimated_gb = estimate_training_memory_gb(params_b)
        estimate_source = "heuristic" if estimated_gb is not None else "unknown"

    _backend, budget_gb, _ = _select_backend_and_memory(hw)
    if estimated_gb is None or budget_gb is None:
        fit = "unknown"
    elif estimated_gb <= budget_gb:
        fit = "fits_estimated"
    else:
        fit = "may_not_fit"

    return {
        "alias": alias,
        "base_model": base_model,
        "params_b": params_b,
        "estimated_memory_gb": estimated_gb,
        "estimate_source": estimate_source,
        "fit": fit,
    }


def _to_float_safe(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        return _to_float(value)
    return None


def _evaluate_models(project: ProjectConfig, hw: dict[str, Any]) -> dict[str, dict[str, Any]]:
    models = project.models or {}
    return {alias: _evaluate_model(alias, spec or {}, hw) for alias, spec in models.items()}


def _recommend(project: ProjectConfig, hw: dict[str, Any]) -> dict[str, Any]:
    models = project.models or {}
    per_model = _evaluate_models(project, hw)
    backend, budget_gb, notes = _select_backend_and_memory(hw)

    fitting = [
        entry
        for entry in per_model.values()
        if entry["fit"] == "fits_estimated" and entry["estimated_memory_gb"] is not None
    ]
    known = [entry for entry in per_model.values() if entry["estimated_memory_gb"] is not None]

    chosen: dict[str, Any] | None = None
    fit: str | None = None
    if fitting:
        # Largest model that still fits under the estimate.
        chosen = max(fitting, key=lambda e: e["estimated_memory_gb"])
        fit = "fits_estimated"
    elif backend is not None and known:
        # No hard ceiling: suggest the smallest known model but flag the risk.
        chosen = min(known, key=lambda e: e["estimated_memory_gb"])
        fit = chosen["fit"] if chosen["fit"] == "may_not_fit" else "unknown"
        notes.append(
            f"estimated memory for '{chosen['alias']}' may exceed available resources; "
            "reduce batch size or sequence length before concluding it cannot run"
        )
    else:
        fit = "unknown"
        notes.append("no model recommendation: parameter sizes or memory budget are unknown")

    distributed = hw.get("distributed") or {}
    if (distributed.get("world_size") or 1) > 1 or (distributed.get("num_nodes") or 1) > 1:
        notes.append("distributed launch detected; aggregate memory across ranks is not assumed")
    if per_model and any(e["fit"] == "unknown" for e in per_model.values()):
        notes.append("some models have unknown size; set params_b or estimated_memory_gb in the spec")

    return {
        "alias": chosen["alias"] if chosen else None,
        "base_model": chosen["base_model"] if chosen else None,
        "backend": backend,
        "preset": (models[chosen["alias"]].get("preset") if chosen else None),
        "estimated_memory_gb": chosen["estimated_memory_gb"] if chosen else None,
        "estimate_source": chosen["estimate_source"] if chosen else None,
        "available_memory_gb": budget_gb,
        "fit": fit,
        "fit_is_estimate": True,
        "per_model": per_model,
        "notes": notes,
    }


def doctor(project: ProjectConfig, *, hardware: dict[str, Any] | None = None) -> dict[str, Any]:
    """Diagnostics plus a conservative training recommendation for a project.

    Performs no inference, no network calls, and reads no secrets. Memory
    figures for models are labelled estimates, never guarantees.
    """
    hw = hardware if hardware is not None else detect_hardware()
    return {
        "project": project.name,
        "python": _check_python(),
        "dependencies": _check_dependencies(),
        "model_cache": _check_model_cache(project, _hf_hub_cache_dir()),
        "teacher": _check_teacher(project.teacher or {}),
        "dataset": _check_dataset(project),
        "gguf_tools": _check_gguf_tools(),
        "hardware": hw,
        "recommendation": _recommend(project, hw),
    }


def doctor_json(project: ProjectConfig, **kwargs: Any) -> str:
    """doctor() as a JSON string for CLI or CI consumption."""
    return json.dumps(doctor(project, **kwargs), indent=2, sort_keys=True)