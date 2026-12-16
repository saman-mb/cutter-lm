"""Offline evaluation, failure, and comparison reports for one eval run.

Redacted (default) output projects allowlisted aggregate numeric metrics only: no
model paths, no unlisted metric fields, and no raw cases. Private detail lands in a
separate ``results.private.json`` so the shareable ``results.json`` never carries it.
Every target path must be free: existing files are never overwritten, so an input
report or a previous run's output cannot be clobbered.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

SCHEMA = "cutter-lm.eval-report/1"

# Aggregate metrics safe to share. `pass_rate` is expressed in percentage points
# (0-100), not as a 0-1 fraction; unlisted metric names are dropped when redacted.
ALLOWED_AGGREGATE_METRICS: tuple[str, ...] = (
    "pass_rate",
    "failure_rate",
    "cases_total",
    "cases_passed",
    "cases_failed",
    "latency_mean_ms",
    "latency_p50_ms",
    "latency_p95_ms",
    "latency_max_ms",
)
METRIC_LABELS: dict[str, str] = {
    "pass_rate": "Pass rate",
    "failure_rate": "Failure rate",
    "cases_total": "Cases observed",
    "cases_passed": "Cases passed",
    "cases_failed": "Cases failed",
    "latency_mean_ms": "Latency mean",
    "latency_p50_ms": "Latency p50",
    "latency_p95_ms": "Latency p95",
    "latency_max_ms": "Latency max",
}
METRIC_UNITS: dict[str, str] = {
    "pass_rate": "%",
    "failure_rate": "%",
    "cases_total": "",
    "cases_passed": "",
    "cases_failed": "",
    "latency_mean_ms": "ms",
    "latency_p50_ms": "ms",
    "latency_p95_ms": "ms",
    "latency_max_ms": "ms",
}

REPORT_KEYS: tuple[str, ...] = (
    "evaluation_html",
    "failures_html",
    "comparison_html",
    "results_json",
    "results_private_json",
    "benchmark_png",
)
_EVALUATION_HTML = "evaluation.html"
_FAILURES_HTML = "failures.html"
_COMPARISON_HTML = "comparison.html"
_RESULTS_JSON = "results.json"
_PRIVATE_JSON = "results.private.json"
_BENCHMARK_PNG = "benchmark.png"

_INK = "#12222b"
_TEAL = "#0f7a72"
_PAPER = "#f6f1e7"

_STYLE = """
    :root {
      --paper: #f6f1e7; --paper-2: #efe7d7; --rule: #d8cdb6;
      --ink: #12222b; --ink-soft: #4d606b; --teal: #0f7a72; --teal-wash: #dfeeeb;
      --signal: #9c3b26;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; padding: 40px 24px 64px; color: var(--ink); background: var(--paper);
      font: 15px/1.55 "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif;
    }
    .sheet { max-width: 980px; margin: 0 auto; background: #fffdf8; border: 1px solid var(--rule);
      border-top: 4px solid var(--teal); padding: 34px 38px 44px; }
    .eyebrow { font: 600 11px/1 ui-sans-serif, -apple-system, "Helvetica Neue", sans-serif;
      letter-spacing: 0.16em; text-transform: uppercase; color: var(--teal); }
    h1 { font-size: 30px; font-weight: 600; letter-spacing: -0.01em; margin: 10px 0 4px; }
    h2 { font-size: 15px; font-weight: 600; margin: 34px 0 12px; padding-bottom: 6px;
      border-bottom: 1px solid var(--rule); }
    .meta { font: 13px/1.7 ui-sans-serif, -apple-system, "Helvetica Neue", sans-serif; color: var(--ink-soft); }
    .meta code { font: 13px ui-monospace, SFMono-Regular, Menlo, monospace; color: var(--ink); }
    .tag { display: inline-block; margin-left: 8px; padding: 2px 9px; border: 1px solid var(--teal);
      border-radius: 999px; background: var(--teal-wash); color: var(--teal);
      font: 600 11px/1.6 ui-sans-serif, -apple-system, sans-serif; letter-spacing: 0.08em;
      text-transform: uppercase; }
    .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; margin-top: 22px; }
    .card { border: 1px solid var(--rule); background: var(--paper-2); padding: 14px 16px; }
    .card .label { font: 600 10px/1 ui-sans-serif, -apple-system, sans-serif; letter-spacing: 0.14em;
      text-transform: uppercase; color: var(--ink-soft); }
    .card .value { margin-top: 8px; font-size: 27px; font-weight: 600;
      font-variant-numeric: tabular-nums; }
    .card .note { font: 12px/1.4 ui-sans-serif, -apple-system, sans-serif; color: var(--ink-soft); }
    table { width: 100%; border-collapse: collapse; font-size: 14px; }
    caption { caption-side: top; text-align: left; padding-bottom: 8px;
      font: 12px/1.4 ui-sans-serif, -apple-system, sans-serif; color: var(--ink-soft); }
    th, td { text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--rule); vertical-align: top; }
    th { font: 600 10px/1 ui-sans-serif, -apple-system, sans-serif; letter-spacing: 0.12em;
      text-transform: uppercase; color: var(--ink-soft); }
    td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
    .notice { border-left: 3px solid var(--teal); background: var(--teal-wash); padding: 12px 16px;
      margin: 22px 0 0; font-size: 14px; }
    footer { margin-top: 34px; padding-top: 12px; border-top: 1px solid var(--rule);
      font: 12px/1.6 ui-sans-serif, -apple-system, sans-serif; color: var(--ink-soft); }
"""

_FOOTNOTE = "Observed measurements only. Values are reported as measured for this run; no targets, projections, or estimates."


class ReportClobberError(FileExistsError):
    """Raised when a report path already exists; reports never overwrite existing files."""


def _numeric(value: Any) -> float | None:
    """Return value as a number when it is one, else None (bools are not measurements)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value


def _project_metrics(metrics: dict[str, Any], *, allowlisted_only: bool) -> dict[str, float]:
    projected: dict[str, float] = {}
    for name, value in metrics.items():
        if allowlisted_only and name not in ALLOWED_AGGREGATE_METRICS:
            continue
        number = _numeric(value)
        if number is None:
            continue
        projected[name] = number
    if allowlisted_only:
        # Shareable ordering follows the allowlist so every artifact lists metrics the same way.
        projected = {name: projected[name] for name in ALLOWED_AGGREGATE_METRICS if name in projected}
    return projected


def _case_counts(cases: list[dict[str, Any]]) -> dict[str, Any]:
    by_category: dict[str, dict[str, int]] = {}
    failed = 0
    for case in cases:
        category = str(case.get("category", "uncategorised"))
        bucket = by_category.setdefault(category, {"total": 0, "failed": 0})
        bucket["total"] += 1
        if not case.get("passed"):
            bucket["failed"] += 1
            failed += 1
    return {
        "total": len(cases),
        "passed": len(cases) - failed,
        "failed": failed,
        "by_category": dict(sorted(by_category.items())),
    }


def _failing_cases(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [case for case in cases if not case.get("passed")]


def _metric_label(metric: str) -> str:
    return METRIC_LABELS.get(metric, metric.replace("_", " "))


def _format_metric(metric: str, value: float) -> str:
    """Render one measurement with its unit; integer counts print without a decimal part."""
    unit = METRIC_UNITS.get(metric, "")
    text = f"{value:.1f}" if isinstance(value, float) else str(value)
    if not unit:
        return text
    return f"{text}{unit}" if unit == "%" else f"{text} {unit}"


def _format_ms(value: float) -> str:
    text = f"{value:.1f}" if isinstance(value, float) else str(value)
    return f"{text} ms"


def _format_delta(delta: float, metric: str) -> str:
    unit = METRIC_UNITS.get(metric, "")
    text = f"{delta:+.1f}"
    if unit == "%":
        return f"{text} pp"
    return f"{text} {unit}" if unit else text


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _dump_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2) + "\n"


def _page(title: str, visibility: str, benchmark_hash: str, body: str) -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>cutter-lm · {_esc(title)}</title>
<style>{_STYLE}</style>
</head>
<body>
<div class="sheet">
  <div class="eyebrow">cutter-lm · offline report</div>
  <h1>{_esc(title)}</h1>
  <div class="meta">
    Benchmark hash <code>{_esc(benchmark_hash or "unlabelled")}</code><span class="tag">{_esc(visibility)}</span>
  </div>
{body}
  <footer>{_FOOTNOTE}</footer>
</div>
</body>
</html>
"""


def _metric_rows(metrics: dict[str, float]) -> str:
    rows = "\n".join(
        f"      <tr><td>{_esc(_metric_label(metric))}</td>"
        f'<td class="num">{_esc(_format_metric(metric, value))}</td>'
        f'<td class="num">{_esc(METRIC_UNITS.get(metric) or "—")}</td></tr>'
        for metric, value in metrics.items()
    )
    return f"""    <h2>Observed metrics</h2>
    <table>
      <caption>Aggregate measurements recorded for this run.</caption>
      <thead><tr><th>Metric</th><th class="num">Observed</th><th class="num">Unit</th></tr></thead>
      <tbody>
{rows}
      </tbody>
    </table>"""


def _cards(metrics: dict[str, float], counts: dict[str, Any]) -> str:
    preferred = ("pass_rate", "latency_p50_ms", "latency_p95_ms")
    picked = {name: metrics[name] for name in preferred if name in metrics}
    picked.setdefault("cases_total", counts["total"])
    notes = {
        "pass_rate": "share of cases passed",
        "latency_p50_ms": "median per-case latency",
        "latency_p95_ms": "95th percentile per-case latency",
        "cases_total": f"{counts['passed']} passed · {counts['failed']} failed",
    }
    cards = "\n".join(
        f'    <div class="card"><div class="label">{_esc(_metric_label(metric))}</div>'
        f'<div class="value">{_esc(_format_metric(metric, value))}</div>'
        f'<div class="note">{_esc(notes.get(metric, "observed"))}</div></div>'
        for metric, value in picked.items()
    )
    return f'  <div class="cards">\n{cards}\n  </div>'


def _category_rows(counts: dict[str, Any]) -> str:
    rows = "\n".join(
        f'      <tr><td>{_esc(category)}</td><td class="num">{bucket["total"]}</td>'
        f'<td class="num">{bucket["failed"]}</td></tr>'
        for category, bucket in counts["by_category"].items()
    )
    return f"""    <table>
      <caption>Aggregate case counts by category.</caption>
      <thead><tr><th>Category</th><th class="num">Observed</th><th class="num">Failed</th></tr></thead>
      <tbody>
{rows}
      </tbody>
    </table>"""


def _render_evaluation(
    *,
    benchmark_hash: str,
    model: str | None,
    metrics: dict[str, float],
    counts: dict[str, Any],
    redacted: bool,
) -> str:
    visibility = "Redacted" if redacted else "Private"
    body: list[str] = []
    if not redacted and model:
        body.append(f'  <div class="meta">Model <code>{_esc(model)}</code></div>')
    body += [_cards(metrics, counts), _metric_rows(metrics)]
    if redacted:
        body.append(
            '  <div class="notice">Redacted report: model identity, raw cases, and unlisted metric fields '
            "are withheld. Only allowlisted aggregate measurements are published.</div>"
        )
        if counts["by_category"]:
            body.append("  <h2>Failures by category</h2>\n" + _category_rows(counts))
    return _page("Evaluation report", visibility, benchmark_hash, "\n".join(body))


def _failing_case_row(case: dict[str, Any]) -> str:
    latency = _numeric(case.get("latency_ms"))
    latency_cell = _esc(_format_ms(latency)) if latency is not None else "—"
    return (
        f'      <tr><td>{_esc(case.get("id"))}</td><td>{_esc(case.get("category"))}</td>'
        f"<td>{_esc(case.get('expected'))}</td><td>{_esc(case.get('prediction'))}</td>"
        f'<td class="num">{latency_cell}</td>'
        f"<td>{_esc(case.get('error'))}</td></tr>"
    )


def _render_failures(
    *,
    benchmark_hash: str,
    counts: dict[str, Any],
    failing: list[dict[str, Any]],
    redacted: bool,
) -> str:
    body: list[str] = []
    if redacted:
        body.append(
            '  <div class="notice">Redacted report: failing case content is withheld. '
            f"{counts['failed']} of {counts['total']} observed cases failed.</div>"
        )
        if counts["by_category"]:
            body.append("  <h2>Failures by category</h2>\n" + _category_rows(counts))
        return _page("Failure summary", "Redacted", benchmark_hash, "\n".join(body))

    body.append(f'  <div class="meta">{len(failing)} of {counts["total"]} observed cases failed.</div>')
    if not failing:
        body.append('  <div class="notice">No failing cases were recorded for this run.</div>')
        return _page("Failure detail", "Private", benchmark_hash, "\n".join(body))

    rows = "\n".join(_failing_case_row(case) for case in failing)
    body.append(
        f"""    <h2>Failing cases</h2>
    <table>
      <caption>Case-level observations for the {len(failing)} failing cases.</caption>
      <thead><tr><th>Case</th><th>Category</th><th>Expected</th><th>Prediction</th>
      <th class="num">Latency</th><th>Error</th></tr></thead>
      <tbody>
{rows}
      </tbody>
    </table>"""
    )
    return _page("Failure detail", "Private", benchmark_hash, "\n".join(body))


def _render_comparison(
    *,
    benchmark_hash: str,
    baseline_hash: str,
    current: dict[str, float],
    baseline: dict[str, float],
    redacted: bool,
) -> str:
    names = [name for name in current if name in baseline]
    rows = []
    for name in names:
        delta = float(current[name]) - float(baseline[name])
        rows.append(
            f'      <tr><td>{_esc(_metric_label(name))}</td>'
            f'<td class="num">{_esc(_format_metric(name, current[name]))}</td>'
            f'<td class="num">{_esc(_format_metric(name, baseline[name]))}</td>'
            f'<td class="num">{_esc(_format_delta(delta, name))}</td></tr>'
        )
    if not rows:
        body = '  <div class="notice">No shared aggregate metrics between the two runs.</div>'
    else:
        comparison_rows = "\n".join(rows)
        body = f"""    <h2>Observed comparison</h2>
    <table>
      <caption>Current vs. baseline measurements; Δ is current minus baseline.</caption>
      <thead><tr><th>Metric</th><th class="num">Current</th><th class="num">Baseline</th>
      <th class="num">Δ</th></tr></thead>
      <tbody>
{comparison_rows}
      </tbody>
    </table>"""
    hashes = '  <div class="meta">Baseline <code>' + _esc(baseline_hash or "unlabelled") + "</code></div>"
    visibility = "Redacted" if redacted else "Private"
    return _page("Run comparison", visibility, benchmark_hash, f"{hashes}\n{body}")


def _render_benchmark_png(metrics: dict[str, float], benchmark_hash: str, path: Path) -> None:
    """Draw the shareable benchmark card with Pillow, imported lazily so the module stays dependency-free."""
    from PIL import Image, ImageDraw, ImageFont

    groups: dict[str, list[tuple[str, float]]] = {}
    for metric, value in metrics.items():
        groups.setdefault(METRIC_UNITS.get(metric, ""), []).append((metric, value))
    # One shared scale per unit group, so bars are never compared across different units.
    ordered = sorted(groups.items(), key=lambda item: (item[0] != "%", item[0]))
    ordered = [
        (unit, sorted(rows, key=lambda row: ALLOWED_AGGREGATE_METRICS.index(row[0]))) for unit, rows in ordered
    ]

    header_h, group_h, row_h, group_gap, footer_h = 190, 30, 54, 12, 84
    body_h = sum(group_h + row_h * len(rows) + group_gap for _, rows in ordered)
    height = header_h + body_h + footer_h + (row_h if not ordered else 0)
    image = Image.new("RGB", (1200, height), _PAPER)
    draw = ImageDraw.Draw(image)

    def font(size: int) -> Any:
        try:
            return ImageFont.load_default(size=size)
        except TypeError:  # Pillow < 10.1 has no sized default font
            return ImageFont.load_default()

    title_font = font(38)
    label_font = font(20)
    small_font = font(17)

    draw.rectangle([0, 0, 1200, 8], fill=_TEAL)
    draw.text((60, 40), "cutter-lm benchmark", font=title_font, fill=_INK)
    draw.text((60, 96), f"Benchmark hash: {benchmark_hash or 'unlabelled'}", font=small_font, fill=_INK)
    draw.text((60, 126), "Observed measurements only.", font=small_font, fill=_TEAL)

    y = header_h
    for unit, rows in ordered:
        peak = max([float(value) for _, value in rows] + ([100.0] if unit == "%" else []))
        axis_label = f"Axis 0-{peak:g} {unit}" if unit else "Index"
        draw.text((60, y), axis_label, font=small_font, fill=_INK)
        y += group_h
        for metric, value in rows:
            draw.text((78, y + 6), _metric_label(metric), font=label_font, fill=_INK)
            bar_x, bar_max = 430, 560
            bar_w = max(int(bar_max * (float(value) / peak)), 2) if peak else 2
            draw.rectangle([bar_x, y + 4, bar_x + bar_w, y + 30], fill=_TEAL)
            draw.text((bar_x + bar_w + 14, y + 6), _format_metric(metric, value), font=label_font, fill=_INK)
            y += row_h
        y += group_gap
    if not ordered:
        draw.text((60, header_h), "No allowlisted aggregate metrics recorded.", font=label_font, fill=_INK)

    draw.line([60, height - 56, 1140, height - 56], fill="#d8cdb6", width=1)
    draw.text((60, height - 44), _FOOTNOTE, font=small_font, fill=_INK)
    image.save(path)


def _load_png_renderer() -> Any | None:
    """Return the Pillow renderer when Pillow is installed, else None (no installs, no network)."""
    try:
        from PIL import Image  # noqa: F401
    except ImportError:
        return None
    return _render_benchmark_png


def _validated_inputs(result: Any, comparison: Any) -> tuple[dict[str, Any], dict[str, Any] | None]:
    if not isinstance(result, dict):
        raise TypeError("result must be a dict")
    metrics = result.get("metrics")
    if not isinstance(metrics, dict):
        raise TypeError("result['metrics'] must be a dict of observed metrics")
    cases = result.get("cases", [])
    if not isinstance(cases, list) or any(not isinstance(case, dict) for case in cases):
        raise TypeError("result['cases'] must be a list of case dicts")
    if comparison is None:
        return result, None
    if not isinstance(comparison, dict):
        raise TypeError("comparison must be a dict")
    baseline = comparison.get("metrics")
    if not isinstance(baseline, dict):
        raise TypeError("comparison['metrics'] must be a dict of observed metrics")
    return result, comparison


def generate_reports(
    result: dict,
    output_dir: Path,
    *,
    redacted: bool = True,
    comparison: dict | None = None,
) -> dict[str, Path]:
    """Render offline evaluation/failure/comparison reports and return each written artifact path.

    ``results.json`` is always the shareable aggregate projection; private detail is
    written to ``results.private.json`` only when ``redacted`` is False. ``benchmark.png``
    is rendered when Pillow is importable and omitted otherwise. Existing files at any
    target path raise :class:`ReportClobberError` before anything is written.
    """
    result, comparison = _validated_inputs(result, comparison)

    out_dir = Path(output_dir)
    if out_dir.exists() and not out_dir.is_dir():
        raise NotADirectoryError(f"output_dir is not a directory: {out_dir}")

    cases: list[dict[str, Any]] = list(result.get("cases", []))
    counts = _case_counts(cases)
    benchmark_hash = str(result.get("benchmark_hash", ""))
    public_metrics = _project_metrics(result["metrics"], allowlisted_only=True)
    failing = _failing_cases(cases)

    evaluation_html = _render_evaluation(
        benchmark_hash=benchmark_hash,
        model=str(result["model"]) if result.get("model") else None,
        metrics=public_metrics,
        counts=counts,
        redacted=redacted,
    )
    failures_html = _render_failures(
        benchmark_hash=benchmark_hash,
        counts=counts,
        failing=failing,
        redacted=redacted,
    )

    comparison_html = None
    baseline_metrics: dict[str, float] = {}
    baseline_hash = ""
    if comparison is not None:
        baseline_metrics = _project_metrics(comparison["metrics"], allowlisted_only=True)
        baseline_hash = str(comparison.get("benchmark_hash", ""))
        comparison_html = _render_comparison(
            benchmark_hash=benchmark_hash,
            baseline_hash=baseline_hash,
            current=public_metrics,
            baseline=baseline_metrics,
            redacted=redacted,
        )

    payload = {
        "schema": SCHEMA,
        "redacted": True,
        "benchmark_hash": benchmark_hash,
        "metrics": public_metrics,
        "case_counts": counts,
    }
    private_payload = {
        "schema": SCHEMA,
        "redacted": False,
        "benchmark_hash": benchmark_hash,
        "model": result.get("model"),
        "metrics": dict(result["metrics"]),
        "cases": cases,
    }

    render_png = _load_png_renderer()
    text_artifacts: list[tuple[str, str, str]] = [
        ("evaluation_html", _EVALUATION_HTML, evaluation_html),
        ("failures_html", _FAILURES_HTML, failures_html),
    ]
    if comparison_html is not None:
        text_artifacts.append(("comparison_html", _COMPARISON_HTML, comparison_html))
    text_artifacts.append(("results_json", _RESULTS_JSON, _dump_json(payload)))
    if not redacted:
        text_artifacts.append(("results_private_json", _PRIVATE_JSON, _dump_json(private_payload)))

    planned = [name for _, name, _ in text_artifacts] + ([_BENCHMARK_PNG] if render_png else [])
    existing = [name for name in planned if (out_dir / name).exists()]
    if existing:
        raise ReportClobberError(
            f"refusing to overwrite existing file(s) in {out_dir}: {', '.join(sorted(existing))}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for key, name, text in text_artifacts:
        target = out_dir / name
        target.write_text(text, encoding="utf-8")
        paths[key] = target
    if render_png is not None:
        target = out_dir / _BENCHMARK_PNG
        render_png(public_metrics, benchmark_hash, target)
        paths["benchmark_png"] = target
    return paths