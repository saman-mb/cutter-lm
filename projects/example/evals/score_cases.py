"""Score the bundled held-out cases against an OpenAI-compatible endpoint.

Runs real chat-completion requests via :mod:`core.eval.benchmark`, writes the
full per-case report to ``<report-dir>/results.json``, and prints the metric
lines that project.yaml knows how to parse. Exits nonzero when the endpoint
is unavailable or any request fails; never invents metrics.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.eval.benchmark import (
    BenchmarkInputError,
    EndpointUnavailableError,
    evaluate,
    validate_cases,
)


def default_cases_path() -> Path:
    return Path(__file__).resolve().parent / "cases" / "heldout.json"


def load_cases(cases_path: Path) -> list[dict]:
    """Load and validate a cases file as either a bare fixture array or a ``{"cases": [...]}`` wrapper."""
    return validate_cases(json.loads(cases_path.read_text(encoding="utf-8")))


def main() -> int:
    parser = argparse.ArgumentParser(description="Score bundled example eval cases")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--system-prompt-file", required=True)
    parser.add_argument("--report-dir", required=True)
    parser.add_argument("--cases", default=None, help="Defaults to evals/cases/heldout.json")
    parser.add_argument("--schema", default=None, help="Defaults to <project>/schema/output.schema.json")
    args = parser.parse_args()

    prompt_path = Path(args.system_prompt_file)
    if not prompt_path.is_file() or not prompt_path.read_text(encoding="utf-8").strip():
        print(f"system prompt not found: {prompt_path}")
        return 1

    cases_path = Path(args.cases) if args.cases else default_cases_path()
    if not cases_path.is_file():
        print(f"eval cases not found: {cases_path}")
        return 1
    try:
        cases = load_cases(cases_path)
    except (json.JSONDecodeError, BenchmarkInputError) as exc:
        print(f"invalid eval cases file {cases_path}: {exc}")
        return 1

    project_root = Path(__file__).resolve().parents[1]
    schema_path = Path(args.schema) if args.schema else project_root / "schema" / "output.schema.json"
    schema = None
    if schema_path.is_file():
        schema = json.loads(schema_path.read_text(encoding="utf-8"))

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    try:
        report = evaluate(
            cases,
            base_url=args.base_url,
            model=args.model,
            system_prompt=prompt_path.read_text(encoding="utf-8"),
            schema=schema,
        )
    except EndpointUnavailableError as exc:
        (report_dir / "results.json").write_text(
            json.dumps({"error": str(exc), "model": args.model, "cases": []}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"endpoint unavailable: {exc}")
        return 1
    except BenchmarkInputError as exc:
        print(f"invalid eval cases: {exc}")
        return 1

    (report_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    metrics = report["metrics"]
    print(f"cases: {metrics['cases']}")
    if metrics["pass_rate"] is not None:
        print(f"pass rate: {metrics['pass_rate'] * 100.0:.1f}%")
    if metrics["latency_p50_ms"] is not None:
        print(f"p50 {metrics['latency_p50_ms']:.1f}ms")
    if metrics["latency_p95_ms"] is not None:
        print(f"p95 {metrics['latency_p95_ms']:.1f}ms")
    failures = metrics["failures"]
    print(
        "failures: "
        f"request_errors={failures['request_errors']} "
        f"invalid_json={failures['invalid_json']} "
        f"schema_invalid={failures['schema_invalid']} "
        f"expected_mismatch={failures['expected_mismatch']}"
    )
    return 1 if failures["request_errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())