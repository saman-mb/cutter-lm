"""Build payloads and render the shared offline dashboard for cutter-lm projects.

The dashboard UI lives in a single shared template (``dashboard.html`` next to
this module) rendered by both the static generator (``generate_dashboard``) and
the live HTTP server (``core.registry.server``). The template is offline
vanilla JS: no CDN, no framework. Untrusted data reaches the page only through
the embedded JSON payload, which is escaped so it can never break out of the
script block.
"""

from __future__ import annotations

import json
import math
import os
import platform
import re
import resource
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from core.config import ProjectConfig
from core.train.runner import strip_log_colors

TEMPLATE_PATH = Path(__file__).resolve().parent / "dashboard.html"

# Dataset preview limits: keep the embedded payload small and local.
TRAIN_PREVIEW_LIMIT = 40
TRAIN_FIELD_LIMIT = 240

_SUMMARY_RE = re.compile(
    r"Raw Model\s+\d+/\d+\s+\(([0-9.]+)%\)\s*·\s*End-to-End UX\s+\d+/\d+\s+\(([0-9.]+)%\)"
    r"\s*·\s*schema-first\s+([0-9.]+)%\s*·\s*p50\s+([0-9.]+)ms\s*·\s*p95\s+([0-9.]+)ms"
)
_TRAIN_RE = re.compile(r"^\s*(\d+)\s+([0-9.]+)\s+[▲▼]\s+(\d+)", re.MULTILINE)
_VAL_RE = re.compile(r"^\s*(\d+)\s+val\s+([0-9.]+)", re.MULTILINE)


def _parse_eval_suites(eval_log: Path) -> tuple[dict[str, dict[str, int]], list[dict[str, str]]]:
    """Legacy eval.log parsing: '<case> <suite> PASS|FAIL <detail...>' lines."""
    suites: dict[str, dict[str, int]] = {}
    cases: list[dict[str, str]] = []
    if not eval_log.exists():
        return suites, cases
    for line in eval_log.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 3 or parts[2] not in {"PASS", "FAIL"}:
            continue
        case_id, suite, result = parts[0], parts[1], parts[2]
        detail = " ".join(parts[3:]) if len(parts) > 3 else ""
        bucket = suites.setdefault(suite, {"pass": 0, "total": 0})
        bucket["total"] += 1
        if result == "PASS":
            bucket["pass"] += 1
        cases.append({"case": case_id, "suite": suite, "result": result, "detail": detail})
    return suites, cases


def _parse_train_log(train_log: Path) -> dict[str, list[dict[str, float]]]:
    if not train_log.exists():
        return {"train": [], "val": []}
    txt = strip_log_colors(train_log.read_text(encoding="utf-8", errors="ignore"))
    train_pts = [
        {"step": int(m.group(1)), "loss": float(m.group(2)), "tok_s": int(m.group(3))}
        for m in _TRAIN_RE.finditer(txt)
    ]
    val_pts = [{"step": int(m.group(1)), "loss": float(m.group(2))} for m in _VAL_RE.finditer(txt)]
    return {"train": train_pts, "val": val_pts}


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Nearest-rank percentile over an ascending list."""
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, max(0, math.ceil(pct / 100.0 * len(sorted_values)) - 1))
    return float(sorted_values[idx])


def _latency_stats(latencies_ms: list[float]) -> dict[str, float] | None:
    if not latencies_ms:
        return None
    ordered = sorted(latencies_ms)
    return {
        "count": len(ordered),
        "p50_ms": _percentile(ordered, 50),
        "p95_ms": _percentile(ordered, 95),
        "avg_ms": round(sum(ordered) / len(ordered), 3),
    }


def _parse_results_json(run_dir: Path) -> dict[str, Any] | None:
    """Read run_dir/eval-reports/results.json {metrics, cases:[...]} into dashboard form.

    Derived views (accuracy, per-category pass rates, confusion matrix, latency
    percentiles) are computed from the recorded cases only — never invented.
    """
    path = run_dir / "eval-reports" / "results.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(data, dict):
        return None

    raw_metrics = data.get("metrics")
    metrics = raw_metrics if isinstance(raw_metrics, dict) else {}
    raw_cases = data.get("cases") if isinstance(data.get("cases"), list) else []

    cases: list[dict[str, Any]] = []
    for entry in raw_cases:
        if not isinstance(entry, dict):
            continue
        latency = entry.get("latency_ms")
        cases.append(
            {
                "id": str(entry.get("id", "")),
                "category": str(entry.get("category", "general")),
                "expected": entry.get("expected"),
                "prediction": entry.get("prediction"),
                "passed": bool(entry.get("passed")),
                "error": entry.get("error") or "",
                "latency_ms": latency if isinstance(latency, (int, float)) else None,
            }
        )

    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    accuracy = (passed / total) if total else None

    categories: dict[str, dict[str, int]] = {}
    for c in cases:
        bucket = categories.setdefault(c["category"], {"pass": 0, "total": 0})
        bucket["total"] += 1
        if c["passed"]:
            bucket["pass"] += 1

    confusion: dict[str, Any] | None = None
    if cases and all(isinstance(c["expected"], str) and isinstance(c["prediction"], str) for c in cases):
        labels = sorted({c["expected"] for c in cases} | {c["prediction"] for c in cases})
        index = {label: i for i, label in enumerate(labels)}
        matrix = [[0] * len(labels) for _ in labels]
        for c in cases:
            matrix[index[c["expected"]]][index[c["prediction"]]] += 1
        confusion = {"labels": labels, "matrix": matrix}

    latencies = [c["latency_ms"] for c in cases if c["latency_ms"] is not None]
    memory = metrics.get("peak_mem_mb") or metrics.get("memory_mb")

    return {
        "metrics": metrics,
        "cases": cases,
        "accuracy": accuracy,
        "passed": passed,
        "total": total,
        "categories": categories,
        "confusion": confusion,
        "latency": _latency_stats(latencies),
        "memory_mb": memory if isinstance(memory, (int, float)) else None,
    }


def collect_project_runs(project: ProjectConfig) -> list[dict[str, Any]]:
    """Collect metadata, loss curves, and per-suite eval metrics for all runs.

    Each run carries the legacy eval.log-derived keys (``summary``, ``suites``,
    ``cases``, ``loss``) plus ``results`` from eval-reports/results.json (or
    ``None`` when that report is absent) and ``memory_mb`` when recorded.
    """
    if not project.runs_dir.exists():
        return []
    runs: list[dict[str, Any]] = []
    for run_dir in sorted(project.runs_dir.iterdir()):
        meta_path = run_dir / "run.json"
        if not run_dir.is_dir() or not meta_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        manifest_path = run_dir / "fused-4bit" / "manifest.json"
        size_mb = None
        if manifest_path.exists():
            try:
                man = json.loads(manifest_path.read_text(encoding="utf-8"))
                size_mb = man.get("total_mb", man.get("total_size_mb"))
            except (json.JSONDecodeError, OSError):
                size_mb = None

        eval_log = run_dir / "eval.log"
        summary: dict[str, float] = {}
        if eval_log.exists():
            m = _SUMMARY_RE.search(eval_log.read_text(encoding="utf-8", errors="ignore"))
            if m:
                summary = {
                    "raw_pct": float(m.group(1)),
                    "ux_pct": float(m.group(2)),
                    "schema_pct": float(m.group(3)),
                    "p50_ms": float(m.group(4)),
                    "p95_ms": float(m.group(5)),
                }
        suites, cases = _parse_eval_suites(eval_log)
        loss = _parse_train_log(run_dir / "train.log")
        results = _parse_results_json(run_dir)
        memory_mb = None
        if isinstance(meta.get("peak_memory_mb"), (int, float)):
            memory_mb = meta["peak_memory_mb"]
        elif results and results.get("memory_mb") is not None:
            memory_mb = results["memory_mb"]
        runs.append(
            {
                "run_id": meta.get("run_id", run_dir.name),
                "model_alias": meta.get("model_alias", "unknown"),
                "created_at": meta.get("created_at", ""),
                "size_mb": size_mb,
                "memory_mb": memory_mb,
                "summary": summary,
                "suites": suites,
                "cases": cases,
                "loss": loss,
                "results": results,
            }
        )
    return runs


def _truncate_text(value: Any, limit: int = TRAIN_FIELD_LIMIT) -> str:
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False)
        if not isinstance(value, str):  # pragma: no cover - json.dumps always returns str
            value = str(value)
    value = value.strip()
    if len(value) <= limit:
        return value
    return value[: limit - 1] + "…"


def _preview_record(line_no: int, rec: dict[str, Any]) -> dict[str, Any]:
    prompt = ""
    output = ""
    messages = rec.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            if msg.get("role") == "user" and not prompt:
                prompt = _truncate_text(msg.get("content", ""))
            elif msg.get("role") == "assistant":
                output = _truncate_text(msg.get("content", ""))
    return {
        "line": line_no,
        "category": str(rec.get("category", "general")),
        "fields": sorted(str(k) for k in rec),
        "prompt": prompt,
        "output": output,
    }


def collect_dataset(project: ProjectConfig) -> dict[str, Any]:
    """Read data_dir/quality.json plus a limited local train.jsonl preview.

    Missing files produce an explicit unavailable state; the preview never
    fabricates records.
    """
    data_dir = project.data_dir
    quality_path = data_dir / "quality.json"
    quality: Any = None
    quality_error: str | None = None
    if quality_path.is_file():
        try:
            quality = json.loads(quality_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            quality_error = f"quality.json unreadable: {exc}"

    train_path: Path | None = None
    for candidate in (data_dir / "processed" / "train.jsonl", data_dir / "train.jsonl"):
        if candidate.is_file():
            train_path = candidate
            break

    train_preview: dict[str, Any] | None = None
    if train_path is not None:
        records: list[dict[str, Any]] = []
        total_lines = 0
        truncated = False
        for line_no, line in enumerate(
            train_path.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1
        ):
            if not line.strip():
                continue
            total_lines += 1
            if len(records) >= TRAIN_PREVIEW_LIMIT:
                truncated = True
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                records.append({"line": line_no, "category": "general", "fields": [],
                                "prompt": _truncate_text(line), "output": ""})
                continue
            if isinstance(rec, dict):
                records.append(_preview_record(line_no, rec))
        train_preview = {"records": records, "total_lines": total_lines, "truncated": truncated}

    return {
        "available": quality is not None or train_preview is not None,
        "quality": quality,
        "quality_error": quality_error,
        "quality_path": str(quality_path) if quality_path.is_file() else None,
        "train_path": str(train_path) if train_path is not None else None,
        "train_preview": train_preview,
    }


def collect_host_stats() -> dict[str, Any]:
    """Infrastructure snapshot from the Python standard library only."""
    stats: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "load_avg": None,
        "disk": None,
        "process_peak_rss_mb": None,
    }
    try:
        stats["load_avg"] = [round(v, 3) for v in os.getloadavg()]
    except (OSError, AttributeError):
        pass
    try:
        usage = shutil.disk_usage(str(Path.cwd()))
        stats["disk"] = {"total": usage.total, "free": usage.free, "used": usage.used}
    except OSError:
        pass
    try:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports bytes, Linux reports kilobytes.
        divisor = 1024 * 1024 if sys.platform == "darwin" else 1024
        stats["process_peak_rss_mb"] = round(peak / divisor, 1)
    except Exception:  # noqa: BLE001, S110 - host stats must never break the dashboard
        pass
    return stats


def build_payload(
    project: ProjectConfig,
    *,
    projects: list[str],
    mode: str,
    host_stats: dict[str, Any] | None,
) -> dict[str, Any]:
    """Assemble the full dashboard payload for either live or static mode."""
    generated_at = datetime.now(UTC).isoformat(timespec="seconds")
    return {
        "mode": mode,
        "project": project.name,
        "projects": projects,
        "generated_at": generated_at,
        "runs": collect_project_runs(project),
        "dataset": collect_dataset(project),
        "host": host_stats,
        "provenance": {
            "generated_at": generated_at,
            "mode": mode,
            "project": project.name,
            "runs_dir": str(project.runs_dir),
            "data_dir": str(project.data_dir),
            "generator": "cutter-lm core.registry.dashboard",
        },
    }


def load_dashboard_template() -> str:
    return TEMPLATE_PATH.read_text(encoding="utf-8")


def encode_payload(payload: dict[str, Any]) -> str:
    """Serialize payload for safe embedding inside a <script> block.

    ``<``, ``>``, and ``&`` are escaped so no untrusted string can close the
    script tag or start a new one.
    """
    return (
        json.dumps(payload, ensure_ascii=True)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


def render_dashboard_html(payload: dict[str, Any]) -> str:
    return load_dashboard_template().replace("__PAYLOAD_JSON__", encode_payload(payload))


def generate_dashboard(project: ProjectConfig) -> Path:
    """Write the static dashboard under `artifacts/<project>/dashboard.html`."""
    payload = build_payload(
        project, projects=[project.name], mode="static", host_stats=collect_host_stats()
    )
    html = render_dashboard_html(payload)
    out_path = project.artifacts_dir / "dashboard.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path