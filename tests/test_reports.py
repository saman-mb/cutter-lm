from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from core.eval.reports import (
    ALLOWED_AGGREGATE_METRICS,
    REPORT_KEYS,
    BenchmarkHashMismatchError,
    ReportClobberError,
    generate_reports,
)

MODEL_PATH = "/Users/someone/secret-models/cutter-example/fused-4bit"
SECRET_CASE_TEXT = "reset my password and email me the new one"
UNLISTED_METRIC = 1234.5
XSS_CASE_ID = "<script>alert('x')</script>"


def _result() -> dict:
    return {
        "benchmark_hash": "bench-9f3a1c",
        "model": MODEL_PATH,
        "metrics": {
            # evaluate emits pass_rate as a 0-1 fraction; reports must display it as percent.
            "pass_rate": 0.945,
            "throughput_tokens_per_s": 42.7,
            "latency_p50_ms": 128.4,
            "latency_p95_ms": 211.7,
            "internal_telemetry_score": UNLISTED_METRIC,
        },
        "cases": [
            {
                "id": "pass-1",
                "category": "direct_answer",
                "expected": "Up to you!",
                "prediction": "Up to you!",
                "passed": True,
                "error": None,
                "latency_ms": 118.2,
            },
            {
                "id": XSS_CASE_ID,
                "category": "refusal",
                "expected": SECRET_CASE_TEXT,
                "prediction": "I can't help with that.",
                "passed": False,
                "error": "mismatch: expected refusal wording",
                "latency_ms": 233.9,
            },
            {
                "id": "fail-2",
                "category": "refusal",
                "expected": SECRET_CASE_TEXT,
                "prediction": "Sure, here is how.",
                "passed": False,
                "error": "leaked protected instruction",
                "latency_ms": 190.4,
            },
        ],
    }


def _comparison() -> dict:
    return {
        "benchmark_hash": "bench-9f3a1c",
        "model": "/Users/someone/secret-models/older/fused-4bit",
        "metrics": {
            "pass_rate": 0.88,
            "throughput_tokens_per_s": 51.2,
            "latency_p50_ms": 150.0,
            "latency_p95_ms": 260.5,
        },
        "cases": [{"id": "old-1", "expected": SECRET_CASE_TEXT, "prediction": "nope", "passed": False}],
    }


def test_generate_reports_returns_paths_for_every_artifact(tmp_path: Path):
    out = tmp_path / "nested" / "reports"
    paths = generate_reports(_result(), out)

    expected = set(REPORT_KEYS) - {"comparison_html", "results_private_json"}
    if importlib.util.find_spec("PIL") is None:
        expected.discard("benchmark_png")
    assert set(paths) == expected
    for name, path in paths.items():
        assert path.exists(), f"{name} was not written"
        assert path.parent == out
        assert path.read_bytes(), f"{name} is empty"
    assert paths["evaluation_html"].name == "evaluation.html"
    assert paths["failures_html"].name == "failures.html"
    assert paths["results_json"].name == "results.json"
    assert not (out / "comparison.html").exists()
    assert not (out / "results.private.json").exists()


def test_redacted_results_json_projects_allowlisted_aggregate_metrics_only(tmp_path: Path):
    paths = generate_reports(_result(), tmp_path)
    payload = json.loads(paths["results_json"].read_text())

    assert set(payload["metrics"]) <= set(ALLOWED_AGGREGATE_METRICS)
    # fractional pass_rate from evaluate is projected as percentage points
    assert payload["metrics"]["pass_rate"] == pytest.approx(94.5)
    assert payload["metrics"]["throughput_tokens_per_s"] == pytest.approx(42.7)
    assert payload["metrics"]["latency_p50_ms"] == pytest.approx(128.4)
    assert payload["metrics"]["latency_p95_ms"] == pytest.approx(211.7)
    assert "internal_telemetry_score" not in payload["metrics"]
    assert "model" not in payload
    assert MODEL_PATH not in json.dumps(payload)
    assert "cases" not in payload
    assert payload["case_counts"] == {"total": 3, "passed": 1, "failed": 2}
    assert payload["redacted"] is True
    assert payload["benchmark_hash"] == "bench-9f3a1c"


def test_redacted_html_withholds_raw_cases_model_paths_and_unlisted_metrics(tmp_path: Path):
    paths = generate_reports(_result(), tmp_path)
    docs = {p.name: p.read_text() for p in paths.values() if p.suffix == ".html"}
    joined = "\n".join(docs.values())

    assert "Redacted" in joined
    assert "withheld" in joined.lower()
    assert MODEL_PATH not in joined
    assert SECRET_CASE_TEXT not in joined
    assert "pass-1" not in joined and "fail-2" not in joined
    assert "leaked protected instruction" not in joined
    assert "1234.5" not in joined
    # observed measurements stay labelled with their units
    assert "Pass rate" in joined and "94.5%" in joined
    assert "Throughput" in joined and "42.7 tok/s" in joined
    assert "Latency p50" in joined and "128.4 ms" in joined
    assert "Latency p95" in joined and "211.7 ms" in joined


def test_redacted_withholds_arbitrary_category_names(tmp_path: Path):
    result = _result()
    result["cases"][1]["category"] = "/Users/someone/secret-models/cutter/fused-4bit"
    result["cases"][2]["category"] = "cutter-example"

    paths = generate_reports(result, tmp_path)
    joined = "\n".join(p.read_text() for p in paths.values() if p.suffix == ".html")
    payload = json.loads(paths["results_json"].read_text())

    assert "/Users/someone/secret-models" not in joined
    assert "cutter-example" not in joined
    assert "Failures by category" not in joined
    assert "by_category" not in payload["case_counts"]
    assert "cutter-example" not in json.dumps(payload)


def test_private_mode_writes_raw_results_to_separate_file(tmp_path: Path):
    paths = generate_reports(_result(), tmp_path, redacted=False)

    assert paths["results_private_json"].name == "results.private.json"
    private = json.loads(paths["results_private_json"].read_text())
    assert private["redacted"] is False
    assert private["model"] == MODEL_PATH
    assert [case["id"] for case in private["cases"]] == ["pass-1", XSS_CASE_ID, "fail-2"]
    assert private["metrics"]["internal_telemetry_score"] == pytest.approx(UNLISTED_METRIC)

    public = json.loads(paths["results_json"].read_text())
    assert MODEL_PATH not in json.dumps(public)
    assert "cases" not in public
    assert "internal_telemetry_score" not in public["metrics"]

    joined = "\n".join(p.read_text() for p in paths.values() if p.suffix == ".html")
    assert SECRET_CASE_TEXT in joined
    assert "leaked protected instruction" in joined
    assert "Redacted" not in joined


def test_dynamic_case_content_is_escaped_in_html(tmp_path: Path):
    paths = generate_reports(_result(), tmp_path, redacted=False)
    doc = paths["failures_html"].read_text()

    assert "<script>alert('x')</script>" not in doc
    assert "&lt;script&gt;alert(&#x27;x&#x27;)&lt;/script&gt;" in doc
    assert "mismatch: expected refusal wording" in doc


def test_comparison_html_renders_labelled_deltas_only_when_given(tmp_path: Path):
    paths = generate_reports(_result(), tmp_path, comparison=_comparison())

    assert "comparison_html" in paths
    doc = paths["comparison_html"].read_text()
    assert "bench-9f3a1c" in doc
    assert "94.5%" in doc and "88.0%" in doc
    assert "42.7 tok/s" in doc and "51.2 tok/s" in doc
    assert "128.4 ms" in doc and "150.0 ms" in doc
    assert "Δ" in doc
    assert "+6.5" in doc and "-21.6 ms" in doc and "-8.5 tok/s" in doc
    assert MODEL_PATH not in doc and _comparison()["model"] not in doc
    assert SECRET_CASE_TEXT not in doc


def test_rejects_comparison_from_different_benchmark_before_writing_anything(tmp_path: Path):
    other = _comparison()
    other["benchmark_hash"] = "bench-2222bb"

    with pytest.raises(BenchmarkHashMismatchError):
        generate_reports(_result(), tmp_path, comparison=other)

    assert not (tmp_path / "evaluation.html").exists()
    assert not (tmp_path / "results.json").exists()


def test_comparison_allows_unlabelled_baseline_hash(tmp_path: Path):
    unlabelled = _comparison()
    unlabelled["benchmark_hash"] = ""
    paths = generate_reports(_result(), tmp_path, comparison=unlabelled)
    assert "unlabelled" in paths["comparison_html"].read_text()


def test_refuses_to_clobber_existing_files_and_leaves_them_untouched(tmp_path: Path):
    keep = tmp_path / "evaluation.html"
    keep.write_text("prior eval report")

    with pytest.raises(ReportClobberError) as excinfo:
        generate_reports(_result(), tmp_path)

    assert "evaluation.html" in str(excinfo.value)
    assert keep.read_text() == "prior eval report"
    assert not (tmp_path / "results.json").exists()
    assert not (tmp_path / "failures.html").exists()


def test_rejects_malformed_results(tmp_path: Path):
    with pytest.raises(TypeError, match="metrics"):
        generate_reports({"benchmark_hash": "bench-9f3a1c"}, tmp_path)
    with pytest.raises(TypeError, match="cases"):
        generate_reports({"metrics": {}, "cases": "nope"}, tmp_path)
    busy = tmp_path / "a-file"
    busy.write_text("not a directory")
    with pytest.raises(NotADirectoryError):
        generate_reports(_result(), busy)


def test_input_result_is_not_mutated(tmp_path: Path):
    result = _result()
    before = copy.deepcopy(result)

    generate_reports(result, tmp_path / "public")
    generate_reports(result, tmp_path / "private", redacted=False, comparison=_comparison())

    assert result == before


def test_html_reports_are_self_contained(tmp_path: Path):
    paths = generate_reports(_result(), tmp_path, comparison=_comparison())
    for path in paths.values():
        if path.suffix != ".html":
            continue
        doc = path.read_text()
        assert "http://" not in doc and "https://" not in doc
        assert "<script" not in doc
        assert "<style>" in doc


def test_benchmark_png_renders_with_installed_pillow(tmp_path: Path):
    pytest.importorskip("PIL")
    paths = generate_reports(_result(), tmp_path, comparison=_comparison())

    png = paths["benchmark_png"]
    assert png.name == "benchmark.png"
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert png.stat().st_size > 2000


def test_benchmark_png_is_skipped_when_pillow_is_unavailable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "PIL", None)
    paths = generate_reports(_result(), tmp_path)

    assert "benchmark_png" not in paths
    assert (tmp_path / "benchmark.png").exists() is False
    assert (tmp_path / "evaluation.html").exists()
    assert (tmp_path / "results.json").exists()