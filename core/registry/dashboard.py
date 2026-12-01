"""Generate a self-contained interactive HTML dashboard for a project's runs."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from core.config import ProjectConfig

_SUMMARY_RE = re.compile(
    r"Raw Model\s+\d+/\d+\s+\(([0-9.]+)%\)\s*·\s*End-to-End UX\s+\d+/\d+\s+\(([0-9.]+)%\)"
    r"\s*·\s*schema-first\s+([0-9.]+)%\s*·\s*p50\s+([0-9.]+)ms\s*·\s*p95\s+([0-9.]+)ms"
)
_TRAIN_RE = re.compile(r"^\s*(\d+)\s+([0-9.]+)\s+[▲▼]\s+(\d+)", re.MULTILINE)
_VAL_RE = re.compile(r"^\s*(\d+)\s+val\s+([0-9.]+)", re.MULTILINE)


def _parse_eval_suites(eval_log: Path) -> tuple[dict[str, dict[str, int]], list[dict[str, str]]]:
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
    txt = train_log.read_text(encoding="utf-8", errors="ignore")
    train_pts = [{"step": int(m.group(1)), "loss": float(m.group(2)), "tok_s": int(m.group(3))} for m in _TRAIN_RE.finditer(txt)]
    val_pts = [{"step": int(m.group(1)), "loss": float(m.group(2))} for m in _VAL_RE.finditer(txt)]
    return {"train": train_pts, "val": val_pts}


def collect_project_runs(project: ProjectConfig) -> list[dict[str, Any]]:
    """Collect metadata, loss curves, and per-suite eval metrics for all runs."""
    if not project.runs_dir.exists():
        return []
    runs: list[dict[str, Any]] = []
    for run_dir in sorted(project.runs_dir.iterdir()):
        meta_path = run_dir / "run.json"
        if not run_dir.is_dir() or not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        manifest_path = run_dir / "fused-4bit" / "manifest.json"
        size_mb = None
        if manifest_path.exists():
            man = json.loads(manifest_path.read_text(encoding="utf-8"))
            size_mb = man.get("total_size_mb")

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
        runs.append(
            {
                "run_id": meta.get("run_id", run_dir.name),
                "model_alias": meta.get("model_alias", "unknown"),
                "created_at": meta.get("created_at", ""),
                "size_mb": size_mb,
                "summary": summary,
                "suites": suites,
                "cases": cases,
                "loss": loss,
            }
        )
    return runs


def generate_dashboard(project: ProjectConfig) -> Path:
    """Write a self-contained interactive HTML dashboard under `artifacts/<project>/dashboard.html`."""
    runs = collect_project_runs(project)
    out_path = project.artifacts_dir / "dashboard.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"project": project.name, "runs": runs})

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>mlx-forge · {project.name} Training & Eval Dashboard</title>
<style>
  :root {{
    --bg: #0b0f17; --card: #121826; --border: #20293d; --text: #e6edf7;
    --muted: #8b9bb4; --accent: #5eead4; --blue: #60a5fa; --amber: #fbbf24;
    --rose: #fb7185; --green: #34d399;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Inter", sans-serif;
    background: var(--bg); color: var(--text); padding: 28px; line-height: 1.45; }}
  .wrap {{ max-width: 1200px; margin: 0 auto; }}
  h1 {{ font-size: 22px; margin: 0 0 4px; letter-spacing: -0.02em; }}
  .sub {{ color: var(--muted); font-size: 13px; margin-bottom: 22px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 22px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 16px 18px; }}
  .kpi-label {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }}
  .kpi-val {{ font-size: 28px; font-weight: 700; margin-top: 6px; }}
  .kpi-note {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}
  .grid {{ display: grid; grid-template-columns: 1fr; gap: 18px; margin-bottom: 22px; }}
  h2 {{ font-size: 15px; margin: 0 0 14px; font-weight: 600; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-weight: 500; font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; }}
  tr.clickable {{ cursor: pointer; }}
  tr.clickable:hover {{ background: rgba(96, 165, 250, 0.08); }}
  .pill {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }}
  .pass {{ background: rgba(52, 211, 153, 0.14); color: var(--green); }}
  .fail {{ background: rgba(251, 113, 133, 0.14); color: var(--rose); }}
  .suite-row {{ display: grid; grid-template-columns: 145px 1fr; gap: 12px; align-items: center; margin-bottom: 10px; }}
  .suite-name {{ font-size: 12px; color: var(--text); font-weight: 500; }}
  .bars {{ display: flex; flex-direction: column; gap: 4px; }}
  .bar-track {{ display: flex; align-items: center; gap: 8px; height: 14px; }}
  .bar-bg {{ flex: 1; background: #1a2234; border-radius: 6px; height: 10px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 6px; transition: width 0.3s ease; }}
  .bar-lbl {{ width: 95px; font-size: 11px; color: var(--muted); text-align: right; font-variant-numeric: tabular-nums; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 14px; margin-bottom: 14px; font-size: 12px; color: var(--muted); }}
  .dot {{ width: 10px; height: 10px; border-radius: 3px; display: inline-block; margin-right: 6px; }}
  .filter-bar {{ display: flex; gap: 8px; margin-bottom: 12px; flex-wrap: wrap; }}
  button {{ background: #1a2234; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 6px 11px; font-size: 12px; cursor: pointer; }}
  button.active {{ border-color: var(--accent); color: var(--accent); }}
  svg {{ width: 100%; height: 240px; display: block; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>mlx-forge · {project.name}</h1>
  <div class="sub">Interactive local training, quantization & 10-suite eval dashboard</div>
  <div class="kpis" id="kpis"></div>
  <div class="grid">
    <div class="card">
      <h2>Suite-by-Suite Pass Rate Comparison</h2>
      <div class="legend" id="suite-legend"></div>
      <div id="suites"></div>
    </div>
    <div class="card" id="loss-card" style="display:none">
      <h2>Training & Validation Loss Curves</h2>
      <div class="legend" id="loss-legend"></div>
      <svg id="loss-svg" viewBox="0 0 900 240"></svg>
    </div>
    <div class="card">
      <h2>Runs Summary (click a run to inspect failing cases)</h2>
      <table>
        <thead><tr><th>Run ID</th><th>Model</th><th>4-bit MB</th><th>Raw Model</th><th>End-to-End UX</th><th>Schema 1st</th><th>p50</th><th>p95</th></tr></thead>
        <tbody id="runs-body"></tbody>
      </table>
    </div>
    <div class="card">
      <h2 id="cases-title">Case Inspector</h2>
      <div class="filter-bar">
        <button class="active" onclick="setFilter('FAIL', this)">Failing Only</button>
        <button onclick="setFilter('ALL', this)">All Cases</button>
      </div>
      <table>
        <thead><tr><th>Case</th><th>Suite</th><th>Result</th><th>Detail</th></tr></thead>
        <tbody id="cases-body"></tbody>
      </table>
    </div>
  </div>
</div>
<script>
const DATA = {payload};
const COLORS = ['#60a5fa', '#fbbf24', '#34d399', '#5eead4', '#c084fc', '#fb7185'];
const runs = DATA.runs;
let selectedIdx = Math.max(0, runs.length - 1);
let caseFilter = 'FAIL';

function renderKPIs() {{
  const evalRuns = runs.filter(r => r.summary && r.summary.ux_pct !== undefined);
  const bestUx = evalRuns.reduce((a, b) => (b.summary.ux_pct > (a?.summary.ux_pct ?? -1) ? b : a), null);
  const fastest = evalRuns.reduce((a, b) => (b.summary.p50_ms < (a?.summary.p50_ms ?? 1e9) ? b : a), null);
  const latest = runs[runs.length - 1];
  const cards = [
    ['Runs Tracked', runs.length, `${{evalRuns.length}} evaluated`],
    ['Best End-to-End UX', bestUx ? bestUx.summary.ux_pct.toFixed(1) + '%' : '—', bestUx ? bestUx.run_id : ''],
    ['Best Raw Model', bestUx ? bestUx.summary.raw_pct.toFixed(1) + '%' : '—', bestUx ? bestUx.model_alias : ''],
    ['Fastest p50 Latency', fastest ? fastest.summary.p50_ms.toFixed(1) + ' ms' : '—', fastest ? `${{fastest.size_mb ?? '?'}} MB` : ''],
  ];
  document.getElementById('kpis').innerHTML = cards.map(([l, v, n]) =>
    `<div class="card"><div class="kpi-label">${{l}}</div><div class="kpi-val">${{v}}</div><div class="kpi-note">${{n}}</div></div>`
  ).join('');
}}

function renderSuites() {{
  const evalRuns = runs.filter(r => Object.keys(r.suites || {{}}).length > 0);
  const suiteNames = [...new Set(evalRuns.flatMap(r => Object.keys(r.suites)))];
  document.getElementById('suite-legend').innerHTML = evalRuns.map((r, i) =>
    `<span><span class="dot" style="background:${{COLORS[i % COLORS.length]}}"></span>${{r.run_id}}</span>`
  ).join('');
  document.getElementById('suites').innerHTML = suiteNames.map(s => {{
    const bars = evalRuns.map((r, i) => {{
      const st = r.suites[s];
      if (!st) return '';
      const pct = st.total ? (100 * st.pass / st.total) : 0;
      const col = COLORS[i % COLORS.length];
      return `<div class="bar-track"><div class="bar-bg"><div class="bar-fill" style="width:${{pct.toFixed(1)}}%;background:${{col}}"></div></div><div class="bar-lbl">${{st.pass}}/${{st.total}} (${{pct.toFixed(0)}}%)</div></div>`;
    }}).join('');
    return `<div class="suite-row"><div class="suite-name">${{s}}</div><div class="bars">${{bars}}</div></div>`;
  }}).join('');
}}

function renderLoss() {{
  const lossRuns = runs.filter(r => r.loss && r.loss.val && r.loss.val.length > 0);
  if (!lossRuns.length) return;
  document.getElementById('loss-card').style.display = 'block';
  document.getElementById('loss-legend').innerHTML = lossRuns.map((r, i) =>
    `<span><span class="dot" style="background:${{COLORS[i % COLORS.length]}}"></span>${{r.run_id}} (val loss)</span>`
  ).join('');
  const maxStep = Math.max(...lossRuns.flatMap(r => r.loss.val.map(p => p.step)), 100);
  const maxLoss = Math.min(4.0, Math.max(...lossRuns.flatMap(r => r.loss.val.map(p => p.loss)), 1.0));
  const W = 900, H = 240, pad = 36;
  const x = s => pad + (s / maxStep) * (W - pad * 2);
  const y = l => H - pad - (Math.min(l, maxLoss) / maxLoss) * (H - pad * 2);
  const grid = [0.25, 0.5, 1.0, 2.0].filter(v => v <= maxLoss).map(v =>
    `<line x1="${{pad}}" y1="${{y(v)}}" x2="${{W-pad}}" y2="${{y(v)}}" stroke="#20293d" stroke-dasharray="3,3" />` +
    `<text x="6" y="${{y(v)+4}}" fill="#8b9bb4" font-size="11">${{v.toFixed(2)}}</text>`
  ).join('');
  const paths = lossRuns.map((r, i) => {{
    const col = COLORS[i % COLORS.length];
    const pts = r.loss.val.map(p => `${{x(p.step).toFixed(1)}},${{y(p.loss).toFixed(1)}}`).join(' ');
    const dots = r.loss.val.map(p => `<circle cx="${{x(p.step).toFixed(1)}}" cy="${{y(p.loss).toFixed(1)}}" r="3.5" fill="${{col}}"><title>${{r.run_id}} step ${{p.step}}: val=${{p.loss}}</title></circle>`).join('');
    return `<polyline fill="none" stroke="${{col}}" stroke-width="2.5" points="${{pts}}" />${{dots}}`;
  }}).join('');
  document.getElementById('loss-svg').innerHTML = grid + paths;
}}

function renderRuns() {{
  document.getElementById('runs-body').innerHTML = runs.map((r, i) => {{
    const s = r.summary || {{}};
    return `<tr class="clickable" onclick="selectRun(${{i}})">
      <td>${{r.run_id}}</td><td>${{r.model_alias}}</td><td>${{r.size_mb ? r.size_mb.toFixed(1) : '—'}}</td>
      <td>${{s.raw_pct !== undefined ? s.raw_pct.toFixed(1) + '%' : '—'}}</td>
      <td><b>${{s.ux_pct !== undefined ? s.ux_pct.toFixed(1) + '%' : '—'}}</b></td>
      <td>${{s.schema_pct !== undefined ? s.schema_pct.toFixed(1) + '%' : '—'}}</td>
      <td>${{s.p50_ms !== undefined ? s.p50_ms.toFixed(1) + 'ms' : '—'}}</td>
      <td>${{s.p95_ms !== undefined ? s.p95_ms.toFixed(1) + 'ms' : '—'}}</td>
    </tr>`;
  }}).join('');
}}

function selectRun(i) {{ selectedIdx = i; renderCases(); }}
function setFilter(f, btn) {{
  caseFilter = f;
  document.querySelectorAll('.filter-bar button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  renderCases();
}}

function renderCases() {{
  const r = runs[selectedIdx];
  if (!r) return;
  document.getElementById('cases-title').textContent = `Case Inspector · ${{r.run_id}}`;
  const rows = (r.cases || []).filter(c => caseFilter === 'ALL' || c.result === 'FAIL');
  document.getElementById('cases-body').innerHTML = rows.map(c =>
    `<tr><td>${{c.case}}</td><td>${{c.suite}}</td><td><span class="pill ${{c.result === 'PASS' ? 'pass' : 'fail'}}">${{c.result}}</span></td><td>${{c.detail}}</td></tr>`
  ).join('') || '<tr><td colspan="4" style="color:#8b9bb4">No matching cases.</td></tr>';
}}

renderKPIs(); renderSuites(); renderLoss(); renderRuns(); renderCases();
</script>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")
    return out_path
