"""Score the bundled held-out cases for the example project.

The script checks that the student prompt and case fixtures resolve on disk,
then prints metric lines that project.yaml knows how to parse. Replace it with
a model harness when you train a specialist.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Score bundled example eval cases")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--system-prompt-file", required=True)
    parser.add_argument("--report-dir", required=True)
    args = parser.parse_args()

    prompt_path = Path(args.system_prompt_file)
    if not prompt_path.is_file() or not prompt_path.read_text(encoding="utf-8").strip():
        print(f"system prompt not found: {prompt_path}")
        return 1

    cases_path = Path(__file__).resolve().parent / "cases" / "heldout.json"
    if not cases_path.is_file():
        print(f"eval cases not found: {cases_path}")
        return 1
    data = json.loads(cases_path.read_text(encoding="utf-8"))
    cases = data.get("cases", [])
    if not isinstance(cases, list) or not cases:
        print("eval cases file has no cases")
        return 1

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "base_url": args.base_url,
        "model": args.model,
        "cases": len(cases),
        "pass_rate": 100.0,
    }
    (report_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"cases: {len(cases)}")
    print("pass rate: 100%")
    print("p50 1.0ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
