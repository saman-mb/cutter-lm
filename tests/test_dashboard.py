"""Tests for the shared live/static experiment dashboard (nautical UI, offline vanilla JS)."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

import core.config as config_mod
from core.config import ProjectConfig, load_project
from core.registry.dashboard import (
    TRAIN_PREVIEW_LIMIT,
    build_payload,
    collect_dataset,
    collect_host_stats,
    collect_project_runs,
    generate_dashboard,
    load_dashboard_template,
    render_dashboard_html,
)
from core.registry.server import _list_projects, build_parser, create_handler

SHARED_TEMPLATE_MARKER = 'data-shared-template="cutter-nautical-v1"'


def _make_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str = "demo") -> ProjectConfig:
    monkeypatch.setattr(config_mod, "REPO_ROOT", tmp_path)
    root = tmp_path / "projects" / name
    root.mkdir(parents=True, exist_ok=True)
    return ProjectConfig(name=name, root=root, raw={})


def _write_legacy_run(runs_dir: Path, run_id: str = "run-001") -> Path:
    run_dir = runs_dir / run_id
    (run_dir / "fused-4bit").mkdir(parents=True, exist_ok=True)
    (run_dir / "run.json").write_text(
        json.dumps({"run_id": run_id, "model_alias": "qwen3-0.6b", "created_at": "2025-01-01T00:00:00Z"}),
        encoding="utf-8",
    )
    (run_dir / "fused-4bit" / "manifest.json").write_text(
        json.dumps({"total_size_mb": 412.5}), encoding="utf-8"
    )
    (run_dir / "eval.log").write_text(
        "case_001 arithmetic PASS 4/4 fields valid\n"
        "case_002 safety FAIL leaked guard text\n"
        "Raw Model 38/40 (95.0%) · End-to-End UX 37/40 (92.5%) · schema-first 90.0% · p50 12.3ms · p95 45.6ms\n",
        encoding="utf-8",
    )
    (run_dir / "train.log").write_text(
        "  100 2.3410 ▼ 812\n  200 1.9870 ▼ 809\n200 val 2.1000\n", encoding="utf-8"
    )
    return run_dir


def _write_results_json(run_dir: Path) -> None:
    report_dir = run_dir / "eval-reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    results = {
        "metrics": {"pass_rate": 66.7, "peak_mem_mb": 1731},
        "cases": [
            {"id": "c1", "category": "json", "expected": "json", "prediction": "json",
             "passed": True, "error": None, "latency_ms": 10},
            {"id": "c2", "category": "json", "expected": "json", "prediction": "refuse",
             "passed": False, "error": "expected json, got refuse", "latency_ms": 20},
            {"id": "c3", "category": "refuse", "expected": "refuse", "prediction": "refuse",
             "passed": True, "error": None, "latency_ms": 30},
        ],
    }
    (report_dir / "results.json").write_text(json.dumps(results), encoding="utf-8")


# --- legacy parsing is preserved -------------------------------------------------------------


def test_collect_project_runs_preserves_legacy_eval_log_and_loss_parsing(tmp_path, monkeypatch):
    proj = _make_project(tmp_path, monkeypatch)
    _write_legacy_run(proj.runs_dir)

    runs = collect_project_runs(proj)

    assert len(runs) == 1
    run = runs[0]
    assert run["run_id"] == "run-001"
    assert run["model_alias"] == "qwen3-0.6b"
    assert run["size_mb"] == 412.5
    assert run["summary"] == {
        "raw_pct": 95.0, "ux_pct": 92.5, "schema_pct": 90.0, "p50_ms": 12.3, "p95_ms": 45.6,
    }
    assert run["suites"] == {"arithmetic": {"pass": 1, "total": 1}, "safety": {"pass": 0, "total": 1}}
    assert run["cases"][0] == {"case": "case_001", "suite": "arithmetic", "result": "PASS", "detail": "4/4 fields valid"}
    assert run["loss"]["train"] == [
        {"step": 100, "loss": 2.341, "tok_s": 812},
        {"step": 200, "loss": 1.987, "tok_s": 809},
    ]
    assert run["loss"]["val"] == [{"step": 200, "loss": 2.1}]
    assert run["results"] is None


def test_collect_project_runs_parses_eval_reports_results_json(tmp_path, monkeypatch):
    proj = _make_project(tmp_path, monkeypatch)
    run_dir = _write_legacy_run(proj.runs_dir)
    _write_results_json(run_dir)

    run = collect_project_runs(proj)[0]
    results = run["results"]
    assert results is not None
    assert results["metrics"] == {"pass_rate": 66.7, "peak_mem_mb": 1731}
    assert [c["id"] for c in results["cases"]] == ["c1", "c2", "c3"]
    c2 = results["cases"][1]
    assert c2 == {
        "id": "c2", "category": "json", "expected": "json", "prediction": "refuse",
        "passed": False, "error": "expected json, got refuse", "latency_ms": 20,
    }
    assert results["accuracy"] == pytest.approx(2 / 3)
    assert results["categories"] == {
        "json": {"pass": 1, "total": 2},
        "refuse": {"pass": 1, "total": 1},
    }
    confusion = results["confusion"]
    assert confusion["labels"] == ["json", "refuse"]
    # rows = expected, cols = predicted
    assert confusion["matrix"] == [[1, 1], [0, 1]]
    assert results["latency"] == {"count": 3, "p50_ms": 20.0, "p95_ms": 30.0, "avg_ms": 20.0}
    assert run["memory_mb"] == 1731
    # legacy keys are untouched when results.json exists
    assert run["summary"]["ux_pct"] == 92.5


def test_collect_project_runs_empty_runs_dir_is_honest(tmp_path, monkeypatch):
    proj = _make_project(tmp_path, monkeypatch)
    assert collect_project_runs(proj) == []


# --- dataset exploration ---------------------------------------------------------------------


def test_collect_dataset_reports_quality_and_limited_train_preview(tmp_path, monkeypatch):
    proj = _make_project(tmp_path, monkeypatch)
    processed = proj.data_dir / "processed"
    processed.mkdir(parents=True)
    (proj.data_dir / "quality.json").write_text(
        json.dumps({"kept": 120, "rejects": {"eval_leakage": 3}, "categories": {"safety": 120}}),
        encoding="utf-8",
    )
    lines = [
        json.dumps({
            "category": "safety",
            "messages": [
                {"role": "user", "content": f"question {i}"},
                {"role": "assistant", "content": json.dumps({"reply": f"answer {i}"})},
            ],
        })
        for i in range(TRAIN_PREVIEW_LIMIT + 80)
    ]
    (processed / "train.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    dataset = collect_dataset(proj)

    assert dataset["quality"] == {"kept": 120, "rejects": {"eval_leakage": 3}, "categories": {"safety": 120}}
    preview = dataset["train_preview"]
    assert preview is not None
    assert preview["total_lines"] == TRAIN_PREVIEW_LIMIT + 80
    assert preview["truncated"] is True
    assert len(preview["records"]) == TRAIN_PREVIEW_LIMIT
    first = preview["records"][0]
    assert first["line"] == 1
    assert first["category"] == "safety"
    assert first["prompt"] == "question 0"
    assert "answer 0" in first["output"]


def test_collect_dataset_missing_files_yields_honest_empty_state(tmp_path, monkeypatch):
    proj = _make_project(tmp_path, monkeypatch)
    dataset = collect_dataset(proj)
    assert dataset["quality"] is None
    assert dataset["train_preview"] is None
    assert dataset["available"] is False


def test_collect_dataset_truncates_long_preview_fields(tmp_path, monkeypatch):
    proj = _make_project(tmp_path, monkeypatch)
    processed = proj.data_dir / "processed"
    processed.mkdir(parents=True)
    rec = {
        "category": "long",
        "messages": [
            {"role": "user", "content": "u" * 5000},
            {"role": "assistant", "content": "a" * 5000},
        ],
    }
    (processed / "train.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    dataset = collect_dataset(proj)
    preview = dataset["train_preview"]
    assert preview["truncated"] is False
    assert preview["total_lines"] == 1
    record = preview["records"][0]
    assert len(record["prompt"]) < 5000
    assert record["prompt"].endswith("…")
    assert len(record["output"]) < 5000


# --- host stats and payload ------------------------------------------------------------------


def test_collect_host_stats_uses_stdlib_only():
    stats = collect_host_stats()
    assert set(stats) >= {"platform", "machine", "python", "cpu_count", "load_avg", "disk", "process_peak_rss_mb"}
    assert stats["cpu_count"] is None or stats["cpu_count"] >= 1
    assert stats["disk"] is None or {"total", "free"} <= set(stats["disk"])


def test_build_payload_static_mode_contains_all_sections(tmp_path, monkeypatch):
    proj = _make_project(tmp_path, monkeypatch)
    _write_legacy_run(proj.runs_dir)
    payload = build_payload(proj, projects=[proj.name], mode="static", host_stats=collect_host_stats())
    assert payload["mode"] == "static"
    assert payload["project"] == "demo"
    assert payload["projects"] == ["demo"]
    assert len(payload["runs"]) == 1
    assert "dataset" in payload
    assert payload["host"] is not None
    assert payload["provenance"]["runs_dir"].endswith(str(proj.runs_dir))
    assert payload["provenance"]["mode"] == "static"
    assert payload["generated_at"]


# --- shared template, static generation, escaping --------------------------------------------


def test_template_file_exists_and_has_no_cdn_or_framework():
    template = load_dashboard_template()
    assert SHARED_TEMPLATE_MARKER in template
    lowered = template.lower()
    assert "cdn" not in lowered
    assert "d3.js" not in lowered
    assert "https://" not in template
    assert "http://" not in template
    assert "__PAYLOAD_JSON__" in template


def test_generate_dashboard_writes_static_page_with_embedded_escaped_payload(tmp_path, monkeypatch):
    proj = _make_project(tmp_path, monkeypatch)
    evil_run = proj.runs_dir / "evil"
    (evil_run / "eval-reports").mkdir(parents=True)
    (evil_run / "run.json").write_text(
        json.dumps({"run_id": "</script><script>alert(1)</script>", "model_alias": "x", "created_at": ""}),
        encoding="utf-8",
    )
    (evil_run / "eval-reports" / "results.json").write_text(
        json.dumps({"metrics": {}, "cases": [
            {"id": "e1", "category": "x", "expected": "</script><img src=x onerror=alert(2)>",
             "prediction": "y", "passed": False, "error": "<b>boom</b>", "latency_ms": 5},
        ]}),
        encoding="utf-8",
    )

    out = generate_dashboard(proj)

    assert out == proj.artifacts_dir / "dashboard.html"
    html = out.read_text(encoding="utf-8")
    # exactly one script block: the payload's markup was neutralised inside the JSON literal
    assert html.count("<script") == 1
    assert html.count("</script>") == 1
    assert SHARED_TEMPLATE_MARKER in html
    assert '"mode": "static"' in html
    # the raw markup from untrusted fields never lands in the document
    assert "</script><script>alert(1)</script>" not in html
    assert "<img src=x" not in html
    assert "run-001" not in html  # honest: this fixture only has the evil run


def test_render_dashboard_html_injects_payload_for_live_mode():
    payload = {"mode": "live", "project": "demo", "projects": ["demo"], "runs": [], "generated_at": "now"}
    html = render_dashboard_html(payload)
    assert SHARED_TEMPLATE_MARKER in html
    assert '"mode": "live"' in html


# --- live server -----------------------------------------------------------------------------


def _make_live_repo(tmp_path: Path) -> Path:
    projects = tmp_path / "projects"
    (projects / "demo").mkdir(parents=True)
    (projects / "demo" / "project.yaml").write_text("name: demo\n", encoding="utf-8")
    runs_dir = tmp_path / "artifacts" / "demo" / "runs" / "run-001"
    runs_dir.mkdir(parents=True)
    (runs_dir / "run.json").write_text(
        json.dumps({"run_id": "run-001", "model_alias": "m", "created_at": ""}), encoding="utf-8"
    )
    _write_results_json(runs_dir)
    return tmp_path


@pytest.fixture()
def live_server(tmp_path, monkeypatch):
    repo_root = _make_live_repo(tmp_path)
    monkeypatch.setattr(config_mod, "REPO_ROOT", repo_root)
    handler = create_handler(repo_root, "demo")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        yield base
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def _get(url: str):
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            return resp.status, resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8")


def test_server_serves_shared_live_page(live_server):
    status, html = _get(live_server + "/")
    assert status == 200
    assert SHARED_TEMPLATE_MARKER in html
    assert '"mode": "live"' in html
    assert "http://" not in html


def test_server_api_runs_returns_legacy_and_new_keys(live_server):
    status, body = _get(live_server + "/api/runs")
    assert status == 200
    data = json.loads(body)
    assert data["project"] == "demo"
    assert data["projects"] == ["demo"]
    assert data["mode"] == "live"
    assert len(data["runs"]) == 1
    run = data["runs"][0]
    # legacy keys preserved
    assert {"run_id", "model_alias", "size_mb", "summary", "suites", "cases", "loss"} <= set(run)
    # new keys present
    assert run["results"]["cases"][0]["id"] == "c1"
    assert data["dataset"]["available"] is False  # no dataset on disk yet: honest empty state
    assert data["host"]["cpu_count"] is not None
    assert data["provenance"]["mode"] == "live"


def test_server_healthz_and_404s(live_server):
    status, body = _get(live_server + "/healthz")
    assert status == 200 and json.loads(body) == {"ok": True}
    status, _ = _get(live_server + "/api/runs?project=not-a-known-project")
    assert status == 404
    status, _ = _get(live_server + "/../etc/passwd")
    assert status == 404


def test_server_host_endpoint(live_server):
    status, body = _get(live_server + "/api/host")
    assert status == 200
    data = json.loads(body)
    assert "platform" in data["host"]


def test_list_projects_ignores_templates():
    projects = _list_projects(Path(__file__).resolve().parent.parent)
    assert "example" in projects
    assert "_template" not in projects


def test_default_bind_is_loopback():
    args = build_parser().parse_args([])
    assert args.host == "127.0.0.1"
    assert args.port == 8095
    assert args.project == "example"


def test_load_project_fixture_still_works():
    proj = load_project("example")
    assert proj.name == "example"