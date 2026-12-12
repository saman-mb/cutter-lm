"""Live HTTP server for the D3.js cutter-lm training & eval dashboard."""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from core.config import REPO_ROOT, load_project
from core.registry.dashboard import collect_project_runs


def _list_projects(repo_root: Path) -> list[str]:
    proj_dir = repo_root / "projects"
    if not proj_dir.exists():
        return []
    return sorted(
        p.name for p in proj_dir.iterdir() if p.is_dir() and not p.name.startswith("_") and (p / "project.yaml").exists()
    )


def _live_html(default_project: str) -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>cutter-lm · Live D3 Cockpit</title>
<script src="https://d3js.org/d3.v7.min.js"></script>
<style>
  :root {{
    --bg: #070b14; --card: rgba(17, 24, 39, 0.78); --border: rgba(148, 163, 184, 0.14);
    --text: #f1f5f9; --muted: #94a3b8; --teal: #2dd4bf; --blue: #60a5fa;
    --amber: #fbbf24; --rose: #fb7185; --green: #34d399;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; color: var(--text); padding: 28px;
    font-family: "Inter", -apple-system, BlinkMacSystemFont, sans-serif;
    background:
      radial-gradient(900px 500px at 12% -10%, rgba(45, 212, 191, 0.12), transparent 60%),
      radial-gradient(800px 450px at 90% 0%, rgba(96, 165, 250, 0.14), transparent 60%),
      var(--bg);
  }}
  .wrap {{ max-width: 1280px; margin: 0 auto; }}
  .header {{ display: flex; justify-content: space-between; align-items: flex-end; flex-wrap: wrap; gap: 12px; margin-bottom: 24px; }}
  h1 {{ font-size: 26px; font-weight: 700; margin: 0; letter-spacing: -0.03em; }}
  .sub {{ color: var(--muted); font-size: 13px; margin-top: 4px; }}
  .toolbar {{ display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }}
  .badge {{ font-size: 11px; padding: 5px 11px; border-radius: 999px; border: 1px solid rgba(45, 212, 191, 0.35); color: var(--teal); background: rgba(45, 212, 191, 0.08); }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 20px; }}
  .card {{
    background: var(--card); backdrop-filter: blur(14px);
    border: 1px solid var(--border); border-radius: 16px; padding: 18px 20px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.28);
  }}
  .kpi-label {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); }}
  .kpi-val {{ font-size: 32px; font-weight: 700; margin-top: 6px; font-variant-numeric: tabular-nums;
    background: linear-gradient(90deg, #f8fafc, #94a3b8); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }}
  .kpi-note {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}
  .two-col {{ display: grid; grid-template-columns: 1.55fr 1fr; gap: 18px; margin-bottom: 18px; }}
  @media (max-width: 960px) {{ .two-col {{ grid-template-columns: 1fr; }} }}
  h2 {{ font-size: 15px; margin: 0 0 12px; font-weight: 600; display: flex; align-items: center; justify-content: space-between; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 14px; margin-bottom: 10px; font-size: 12px; color: var(--muted); }}
  .dot {{ width: 9px; height: 9px; border-radius: 3px; display: inline-block; margin-right: 6px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 10px 10px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-weight: 500; font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; }}
  tr.clickable {{ cursor: pointer; transition: background 0.15s ease; }}
  tr.clickable:hover, tr.selected {{ background: rgba(96, 165, 250, 0.1); }}
  .pill {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }}
  .pass {{ background: rgba(52, 211, 153, 0.14); color: var(--green); }}
  .fail {{ background: rgba(251, 113, 133, 0.14); color: var(--rose); }}
  .controls {{ display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-bottom: 12px; }}
  button, input, select {{
    background: rgba(15, 23, 42, 0.85); color: var(--text); border: 1px solid var(--border);
    border-radius: 9px; padding: 6px 12px; font-size: 12px; outline: none;
  }}
  button {{ cursor: pointer; }}
  button.active {{ border-color: var(--teal); color: var(--teal); background: rgba(45, 212, 191, 0.08); }}
  .tooltip {{
    position: fixed; pointer-events: none; opacity: 0; z-index: 50;
    background: rgba(15, 23, 42, 0.94); border: 1px solid rgba(148, 163, 184, 0.25);
    backdrop-filter: blur(10px); border-radius: 10px; padding: 9px 12px;
    font-size: 12px; color: var(--text); box-shadow: 0 12px 32px rgba(0,0,0,0.45);
    transition: opacity 0.12s ease;
  }}
  .axis text {{ fill: #94a3b8; font-size: 11px; }}
  .axis path, .axis line {{ stroke: rgba(148, 163, 184, 0.18); }}
  .grid line {{ stroke: rgba(148, 163, 184, 0.09); stroke-dasharray: 3,3; }}
</style>
</head>
<body>
<div class="tooltip" id="tip"></div>
<div class="wrap">
  <div class="header">
    <div>
      <h1>cutter-lm · <span id="proj-name">{default_project}</span></h1>
      <div class="sub">Live Docker D3.js cockpit — polls disk runs &amp; training logs every 5s</div>
    </div>
    <div class="toolbar">
      <select id="proj-select" onchange="switchProject(this.value)"></select>
      <button id="poll-btn" class="active" onclick="togglePoll()">Auto-refresh: ON (5s)</button>
      <div class="badge" id="run-badge">Loading...</div>
    </div>
  </div>

  <div class="kpis" id="kpis"></div>

  <div class="two-col">
    <div class="card">
      <h2>Suite-by-Suite Pass Rate (%) <span style="color:var(--muted);font-size:11px">Dashed line = 95% target</span></h2>
      <div class="legend" id="suite-legend"></div>
      <div id="suites-chart"></div>
    </div>
    <div class="card">
      <h2>Latency vs. End-to-End UX <span style="color:var(--muted);font-size:11px">Bubble = 4-bit MB</span></h2>
      <div id="scatter-chart"></div>
    </div>
  </div>

  <div class="card" id="loss-card" style="margin-bottom:18px; display:none">
    <h2>Training &amp; Validation Loss Convergence <span style="color:var(--muted);font-size:11px">Live from train.log</span></h2>
    <div class="legend" id="loss-legend"></div>
    <div id="loss-chart"></div>
  </div>

  <div class="card" style="margin-bottom:18px">
    <h2>Runs Leaderboard <span style="color:var(--muted);font-size:11px">Click any row to inspect cases</span></h2>
    <table>
      <thead><tr><th>Run ID</th><th>Model</th><th>4-bit MB</th><th>Raw Model</th><th>End-to-End UX</th><th>Schema 1st</th><th>p50</th><th>p95</th></tr></thead>
      <tbody id="runs-body"></tbody>
    </table>
  </div>

  <div class="card">
    <h2 id="cases-title">Case Inspector</h2>
    <div class="controls">
      <button class="active" onclick="setFilter('FAIL', this)">Failing Only</button>
      <button onclick="setFilter('PASS', this)">Passing Only</button>
      <button onclick="setFilter('ALL', this)">All Cases</button>
      <input id="case-search" placeholder="Filter by case or suite..." oninput="renderCases()" />
    </div>
    <table>
      <thead><tr><th>Case</th><th>Suite</th><th>Result</th><th>Detail</th></tr></thead>
      <tbody id="cases-body"></tbody>
    </table>
  </div>
</div>

<script>
const COLORS = ['#60a5fa', '#fbbf24', '#34d399', '#2dd4bf', '#a78bfa', '#fb7185', '#f472b6', '#38bdf8'];
let currentProject = {json.dumps(default_project)};
let runs = [];
let selectedRunId = null;
let caseFilter = 'FAIL';
let autoPoll = true;
let lastSig = '';
const tip = d3.select('#tip');

function showTip(html, event) {{
  tip.html(html).style('opacity', 1).style('left', (event.clientX + 14) + 'px').style('top', (event.clientY - 14) + 'px');
}}
function hideTip() {{ tip.style('opacity', 0); }}

function togglePoll() {{
  autoPoll = !autoPoll;
  const btn = document.getElementById('poll-btn');
  btn.textContent = autoPoll ? 'Auto-refresh: ON (5s)' : 'Auto-refresh: PAUSED';
  btn.classList.toggle('active', autoPoll);
}}

function switchProject(name) {{
  currentProject = name;
  selectedRunId = null;
  lastSig = '';
  document.getElementById('proj-name').textContent = name;
  fetchData();
}}

function renderKPIs() {{
  const evalRuns = runs.filter(r => r.summary && r.summary.ux_pct !== undefined);
  const bestUx = evalRuns.reduce((a, b) => (b.summary.ux_pct > (a?.summary.ux_pct ?? -1) ? b : a), null);
  const fastest = evalRuns.reduce((a, b) => (b.summary.p50_ms < (a?.summary.p50_ms ?? 1e9) ? b : a), null);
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

function renderSuitesD3() {{
  const evalRuns = runs.filter(r => Object.keys(r.suites || {{}}).length > 0);
  const container = d3.select('#suites-chart').html('');
  if (!evalRuns.length) return;
  const suites = [...new Set(evalRuns.flatMap(r => Object.keys(r.suites)))];
  document.getElementById('suite-legend').innerHTML = evalRuns.map((r, i) =>
    `<span><span class="dot" style="background:${{COLORS[i % COLORS.length]}}"></span>${{r.run_id}}</span>`
  ).join('');
  const margin = {{top: 10, right: 20, bottom: 72, left: 42}};
  const width = 680 - margin.left - margin.right;
  const height = 310 - margin.top - margin.bottom;
  const svg = container.append('svg')
    .attr('viewBox', `0 0 ${{width + margin.left + margin.right}} ${{height + margin.top + margin.bottom}}`)
    .append('g').attr('transform', `translate(${{margin.left}},${{margin.top}})`);
  const x0 = d3.scaleBand().domain(suites).range([0, width]).paddingInner(0.22);
  const x1 = d3.scaleBand().domain(evalRuns.map(r => r.run_id)).range([0, x0.bandwidth()]).padding(0.1);
  const y = d3.scaleLinear().domain([0, 100]).range([height, 0]);
  svg.append('g').attr('class', 'grid').call(d3.axisLeft(y).ticks(5).tickSize(-width).tickFormat(''));
  svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${{height}})`)
    .call(d3.axisBottom(x0)).selectAll('text').attr('transform', 'rotate(-28)').style('text-anchor', 'end');
  svg.append('g').attr('class', 'axis').call(d3.axisLeft(y).ticks(5).tickFormat(d => d + '%'));
  svg.append('line').attr('x1', 0).attr('x2', width).attr('y1', y(95)).attr('y2', y(95))
    .attr('stroke', '#2dd4bf').attr('stroke-width', 1.4).attr('stroke-dasharray', '5,4');
  const groups = svg.selectAll('g.suite').data(suites).join('g').attr('transform', d => `translate(${{x0(d)}},0)`);
  groups.selectAll('rect')
    .data(s => evalRuns.map((r, idx) => {{
      const st = r.suites[s] || {{pass: 0, total: 0}};
      const pct = st.total ? (100 * st.pass / st.total) : 0;
      return {{suite: s, run: r.run_id, idx, pass: st.pass, total: st.total, pct}};
    }}))
    .join('rect')
    .attr('x', d => x1(d.run)).attr('width', x1.bandwidth())
    .attr('y', d => y(d.pct)).attr('height', d => height - y(d.pct))
    .attr('rx', 4).attr('fill', d => COLORS[d.idx % COLORS.length])
    .on('mousemove', (e, d) => showTip(`<b>${{d.suite}}</b><br>${{d.run}}<br>${{d.pass}}/${{d.total}} (${{d.pct.toFixed(1)}}%)`, e))
    .on('mouseleave', hideTip);
}}

function renderScatterD3() {{
  const evalRuns = runs.filter(r => r.summary && r.summary.ux_pct !== undefined);
  const container = d3.select('#scatter-chart').html('');
  if (!evalRuns.length) return;
  const margin = {{top: 16, right: 20, bottom: 42, left: 46}};
  const width = 420 - margin.left - margin.right;
  const height = 310 - margin.top - margin.bottom;
  const svg = container.append('svg')
    .attr('viewBox', `0 0 ${{width + margin.left + margin.right}} ${{height + margin.top + margin.bottom}}`)
    .append('g').attr('transform', `translate(${{margin.left}},${{margin.top}})`);
  const maxP50 = Math.max(250, d3.max(evalRuns, d => d.summary.p50_ms) * 1.2);
  const x = d3.scaleLinear().domain([0, maxP50]).range([0, width]);
  const y = d3.scaleLinear().domain([50, 100]).range([height, 0]);
  const r = d3.scaleSqrt().domain([200, 1200]).range([8, 22]);
  svg.append('rect').attr('x', 0).attr('y', y(100)).attr('width', width).attr('height', y(95) - y(100)).attr('fill', 'rgba(45, 212, 191, 0.08)');
  svg.append('g').attr('class', 'grid').call(d3.axisLeft(y).ticks(5).tickSize(-width).tickFormat(''));
  svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${{height}})`).call(d3.axisBottom(x).ticks(5).tickFormat(d => d + 'ms'));
  svg.append('g').attr('class', 'axis').call(d3.axisLeft(y).ticks(5).tickFormat(d => d + '%'));
  svg.selectAll('circle').data(evalRuns).join('circle')
    .attr('cx', d => x(d.summary.p50_ms)).attr('cy', d => y(d.summary.ux_pct))
    .attr('r', d => r(d.size_mb || 400))
    .attr('fill', (d, i) => COLORS[i % COLORS.length]).attr('fill-opacity', 0.78).attr('stroke', '#fff').attr('stroke-width', 1.2)
    .on('mousemove', (e, d) => showTip(`<b>${{d.run_id}}</b><br>UX: ${{d.summary.ux_pct}}% · Raw: ${{d.summary.raw_pct}}%<br>p50: ${{d.summary.p50_ms}}ms · Size: ${{d.size_mb ?? '?'}} MB`, e))
    .on('mouseleave', hideTip);
  svg.selectAll('text.lbl').data(evalRuns).join('text')
    .attr('x', d => x(d.summary.p50_ms)).attr('y', d => y(d.summary.ux_pct) - 14)
    .attr('text-anchor', 'middle').attr('fill', '#cbd5e1').attr('font-size', 10).text(d => d.model_alias);
}}

function renderLossD3() {{
  const lossRuns = runs.filter(r => r.loss && ((r.loss.train && r.loss.train.length) || (r.loss.val && r.loss.val.length)));
  if (!lossRuns.length) {{ document.getElementById('loss-card').style.display = 'none'; return; }}
  document.getElementById('loss-card').style.display = 'block';
  document.getElementById('loss-legend').innerHTML = lossRuns.map((r, i) =>
    `<span><span class="dot" style="background:${{COLORS[i % COLORS.length]}}"></span>${{r.run_id}} (solid=val, faint=train)</span>`
  ).join('');
  const container = d3.select('#loss-chart').html('');
  const margin = {{top: 14, right: 24, bottom: 32, left: 46}};
  const width = 1140 - margin.left - margin.right;
  const height = 240 - margin.top - margin.bottom;
  const svg = container.append('svg')
    .attr('viewBox', `0 0 ${{width + margin.left + margin.right}} ${{height + margin.top + margin.bottom}}`)
    .append('g').attr('transform', `translate(${{margin.left}},${{margin.top}})`);
  const allPts = lossRuns.flatMap(r => [...(r.loss.train || []), ...(r.loss.val || [])]);
  const x = d3.scaleLinear().domain([0, d3.max(allPts, d => d.step) || 900]).range([0, width]);
  const y = d3.scaleLinear().domain([0, Math.min(3.5, d3.max(allPts, d => d.loss) || 1)]).range([height, 0]);
  svg.append('g').attr('class', 'grid').call(d3.axisLeft(y).ticks(5).tickSize(-width).tickFormat(''));
  svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${{height}})`).call(d3.axisBottom(x));
  svg.append('g').attr('class', 'axis').call(d3.axisLeft(y));
  const line = d3.line().x(d => x(d.step)).y(d => y(Math.min(3.5, d.loss))).curve(d3.curveMonotoneX);
  lossRuns.forEach((r, i) => {{
    const col = COLORS[i % COLORS.length];
    if (r.loss.train && r.loss.train.length) {{
      svg.append('path').datum(r.loss.train).attr('fill', 'none').attr('stroke', col).attr('stroke-opacity', 0.35).attr('stroke-width', 1.6).attr('d', line);
    }}
    if (r.loss.val && r.loss.val.length) {{
      svg.append('path').datum(r.loss.val).attr('fill', 'none').attr('stroke', col).attr('stroke-width', 2.8).attr('d', line);
      svg.selectAll(`.dot-${{i}}`).data(r.loss.val).join('circle')
        .attr('cx', d => x(d.step)).attr('cy', d => y(Math.min(3.5, d.loss)))
        .attr('r', 4).attr('fill', col).attr('stroke', '#070b14').attr('stroke-width', 1.5)
        .on('mousemove', (e, d) => showTip(`<b>${{r.run_id}}</b><br>Step ${{d.step}} · val_loss=${{d.loss}}`, e))
        .on('mouseleave', hideTip);
    }}
  }});
}}

function renderRuns() {{
  document.getElementById('runs-body').innerHTML = runs.map(r => {{
    const s = r.summary || {{}};
    return `<tr class="clickable ${{r.run_id === selectedRunId ? 'selected' : ''}}" onclick="selectRun('${{r.run_id}}')">
      <td>${{r.run_id}}</td><td>${{r.model_alias}}</td><td>${{r.size_mb ? r.size_mb.toFixed(1) : '—'}}</td>
      <td>${{s.raw_pct !== undefined ? s.raw_pct.toFixed(1) + '%' : '—'}}</td>
      <td><b>${{s.ux_pct !== undefined ? s.ux_pct.toFixed(1) + '%' : '—'}}</b></td>
      <td>${{s.schema_pct !== undefined ? s.schema_pct.toFixed(1) + '%' : '—'}}</td>
      <td>${{s.p50_ms !== undefined ? s.p50_ms.toFixed(1) + 'ms' : '—'}}</td>
      <td>${{s.p95_ms !== undefined ? s.p95_ms.toFixed(1) + 'ms' : '—'}}</td>
    </tr>`;
  }}).join('');
}}

function selectRun(id) {{ selectedRunId = id; renderRuns(); renderCases(); }}
function setFilter(f, btn) {{
  caseFilter = f;
  document.querySelectorAll('.controls button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  renderCases();
}}

function renderCases() {{
  const r = runs.find(x => x.run_id === selectedRunId) || runs[runs.length - 1];
  if (!r) return;
  const q = (document.getElementById('case-search').value || '').toLowerCase();
  document.getElementById('cases-title').textContent = `Case Inspector · ${{r.run_id}}`;
  const rows = (r.cases || []).filter(c =>
    (caseFilter === 'ALL' || c.result === caseFilter) &&
    (!q || c.case.toLowerCase().includes(q) || c.suite.toLowerCase().includes(q) || c.detail.toLowerCase().includes(q))
  );
  document.getElementById('cases-body').innerHTML = rows.map(c =>
    `<tr><td>${{c.case}}</td><td>${{c.suite}}</td><td><span class="pill ${{c.result === 'PASS' ? 'pass' : 'fail'}}">${{c.result}}</span></td><td>${{c.detail}}</td></tr>`
  ).join('') || '<tr><td colspan="4" style="color:#94a3b8">No matching cases.</td></tr>';
}}

async function fetchData() {{
  try {{
    const res = await fetch(`/api/runs?project=${{encodeURIComponent(currentProject)}}`, {{cache: 'no-store'}});
    const data = await res.json();
    const sel = document.getElementById('proj-select');
    if (data.projects && sel.options.length !== data.projects.length) {{
      sel.innerHTML = data.projects.map(p => `<option value="${{p}}" ${{p === currentProject ? 'selected' : ''}}>${{p}}</option>`).join('');
    }}
    const sig = JSON.stringify(data.runs.map(r => [r.run_id, r.summary, r.loss?.train?.length, r.loss?.val?.length]));
    if (sig === lastSig) return;
    lastSig = sig;
    runs = data.runs || [];
    if (!selectedRunId && runs.length) selectedRunId = runs[runs.length - 1].run_id;
    document.getElementById('run-badge').textContent = `${{runs.length}} run${{runs.length === 1 ? '' : 's'}} · live`;
    renderKPIs(); renderSuitesD3(); renderScatterD3(); renderLossD3(); renderRuns(); renderCases();
  }} catch (err) {{
    document.getElementById('run-badge').textContent = 'offline';
  }}
}}

fetchData();
setInterval(() => {{ if (autoPoll) fetchData(); }}, 5000);
</script>
</body>
</html>
"""


def create_handler(repo_root: Path, default_project: str) -> type[BaseHTTPRequestHandler]:
    class DashboardHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/healthz":
                self._send_json({"ok": True})
                return
            if parsed.path == "/api/runs":
                qs = parse_qs(parsed.query)
                proj_name = (qs.get("project") or [default_project])[0]
                projects = _list_projects(repo_root)
                try:
                    proj = load_project(proj_name, repo_root=repo_root)
                    runs: list[dict[str, Any]] = collect_project_runs(proj)
                except FileNotFoundError:
                    runs = []
                self._send_json({"project": proj_name, "projects": projects, "runs": runs})
                return
            if parsed.path == "/":
                body = _live_html(default_project).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_error(404)

        def _send_json(self, obj: dict[str, Any]) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return DashboardHandler


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Live D3.js dashboard server for cutter-lm")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8095)
    parser.add_argument("--project", default="example")
    args = parser.parse_args(argv)

    server = ThreadingHTTPServer((args.host, args.port), create_handler(REPO_ROOT, args.project))
    print(f"[dashboard-server] listening on http://{args.host}:{args.port} (project={args.project})")
    server.serve_forever()


if __name__ == "__main__":
    main()
