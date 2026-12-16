"""OpenAI-compatible chat benchmark for held-out eval cases.

Sends one deterministic request per case to a /v1-style chat completions
endpoint, compares the parsed prediction against expected fields (or any
alternative objects), validates predictions against the output JSON schema,
and aggregates per-case metrics. Never invents metrics: values with an empty
denominator or unknown inputs are reported as ``None``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
import urllib.error
import urllib.request
from typing import Any

logger = logging.getLogger(__name__)

# Deterministic request limits: greedy decoding, one attempt, fixed budgets.
TEMPERATURE = 0.0
MAX_TOKENS = 384
WARMUP_MAX_TOKENS = 16

WARMUP_USER_TEXT = "ping"


class BenchmarkInputError(ValueError):
    """Raised when the supplied cases array is malformed."""


class EndpointUnavailableError(RuntimeError):
    """Raised when the warmup request cannot reach the endpoint."""


def canonical_cases_hash(cases: list[dict[str, Any]]) -> str:
    """SHA-256 over the canonical JSON of the cases array (stable across runs)."""
    payload = json.dumps(cases, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def percentile(sorted_values: list[float], fraction: float) -> float:
    """Nearest-rank percentile over a pre-sorted list (deterministic)."""
    if not sorted_values:
        raise ValueError("percentile requires at least one value")
    rank = max(1, math.ceil(fraction * len(sorted_values)))
    return float(sorted_values[rank - 1])


def _auth_headers() -> dict[str, str]:
    """Optional bearer auth from OPENAI_API_KEY; the key value is never logged."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return {}
    logger.debug("using bearer auth from OPENAI_API_KEY")
    return {"Authorization": f"Bearer {api_key}"}


def _post_chat(base_url: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", **_auth_headers()},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _extract_content(payload: dict[str, Any]) -> str:
    return payload["choices"][0]["message"].get("content") or ""


def _warmup(base_url: str, model: str, system_prompt: str, timeout: float) -> float:
    """One separate request timed as cold start, so the cost stays out of case metrics.

    Returns the cold-start duration in milliseconds. A malformed or unreachable
    warmup response means the endpoint is not ready to score.
    """
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": WARMUP_USER_TEXT},
        ],
        "temperature": TEMPERATURE,
        "max_tokens": WARMUP_MAX_TOKENS,
        "stream": False,
    }
    start = time.perf_counter()
    try:
        payload = _post_chat(base_url, body, timeout)
        _extract_content(payload)  # a well-formed response must carry choices/message
    except (urllib.error.URLError, TimeoutError, OSError, KeyError, IndexError, json.JSONDecodeError, TypeError) as exc:
        raise EndpointUnavailableError(f"benchmark endpoint unavailable at {base_url}: {exc}") from exc
    return round((time.perf_counter() - start) * 1000.0, 3)


def validate_cases(cases: Any) -> list[dict[str, Any]]:
    """Validate a parsed cases array, accepting both a bare list and a ``{"cases": [...]}`` wrapper."""
    if isinstance(cases, dict):
        cases = cases.get("cases")
    if not isinstance(cases, list) or not cases:
        raise BenchmarkInputError("cases must be a non-empty list or an object with a 'cases' list")
    return [_validate_case(case, i) for i, case in enumerate(cases)]


def _validate_case(case: Any, index: int) -> dict[str, Any]:
    if not isinstance(case, dict) or not case.get("id") or "user_text" not in case:
        raise BenchmarkInputError(f"case at index {index} must have 'id' and 'user_text'")
    for key in ("expected", "alternatives", "context"):
        if key in case and not isinstance(case[key], list | dict):
            raise BenchmarkInputError(f"case '{case['id']}' field '{key}' must be an object or list")
    return case


def _build_messages(case: dict[str, Any], system_prompt: str) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for turn in case.get("context") or []:
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": case["user_text"]})
    return messages


def _parse_prediction(content: str) -> tuple[Any, str | None]:
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        return json.loads(text), None
    except json.JSONDecodeError as exc:
        return None, f"invalid_json: {exc.msg}"


def _schema_valid(prediction: Any, schema: dict[str, Any] | None) -> bool | None:
    """None means "no schema supplied", which must not count as a schema failure."""
    if schema is None:
        return None
    if not isinstance(prediction, dict):
        return False
    import jsonschema

    try:
        jsonschema.validate(instance=prediction, schema=schema)
        return True
    except jsonschema.ValidationError:
        return False


def _matches_expected(prediction: Any, expected: dict[str, Any]) -> bool:
    return isinstance(prediction, dict) and all(
        field in prediction and prediction[field] == value for field, value in expected.items()
    )


def _matches_alternatives(prediction: Any, alternatives: list[dict[str, Any]]) -> bool:
    return any(prediction == alternative for alternative in alternatives)


def evaluate(
    cases: list[dict[str, Any]],
    *,
    base_url: str,
    model: str,
    system_prompt: str,
    schema: dict[str, Any] | None,
    timeout: float = 60,
) -> dict[str, Any]:
    """Score cases against an OpenAI-compatible endpoint and return the JSON report."""
    if not isinstance(cases, list) or not cases:
        raise BenchmarkInputError("cases must be a non-empty list")
    cases = validate_cases(cases)
    cold_start_ms = _warmup(base_url, model, system_prompt, timeout)

    case_results: list[dict[str, Any]] = []
    usage_tokens: list[int] = []
    usage_seen = True

    for case in cases:
        result: dict[str, Any] = {
            "id": case["id"],
            "category": case.get("category"),
            "family_id": case.get("family_id"),
            "expected": case.get("expected"),
            "prediction": None,
            "passed": False,
            "error": None,
            "latency_ms": None,
        }
        body = {
            "model": model,
            "messages": _build_messages(case, system_prompt),
            "temperature": TEMPERATURE,
            "max_tokens": MAX_TOKENS,
            "stream": False,
        }
        start = time.perf_counter()
        try:
            payload = _post_chat(base_url, body, timeout)
            content = _extract_content(payload)
        except Exception as exc:  # noqa: BLE001 - request failures are per-case results
            result["error"] = f"request_error: {exc}"
            case_results.append(result)
            continue
        result["latency_ms"] = round((time.perf_counter() - start) * 1000.0, 3)

        usage = payload.get("usage") if isinstance(payload, dict) else None
        completion_tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
        if isinstance(completion_tokens, int):
            usage_tokens.append(completion_tokens)
        else:
            usage_seen = False

        prediction, parse_error = _parse_prediction(content)
        result["prediction"] = prediction
        if parse_error is not None:
            result["error"] = parse_error
            case_results.append(result)
            continue

        schema_ok = _schema_valid(prediction, schema)
        expected = case.get("expected")
        alternatives = case.get("alternatives") or []
        expected_match = isinstance(expected, dict) and _matches_expected(prediction, expected)
        alternative_match = _matches_alternatives(prediction, alternatives)
        if schema_ok is False:
            result["error"] = "schema_invalid"
        elif not (expected_match or alternative_match or (expected is None and not alternatives)):
            result["error"] = "expected_mismatch"
        result["passed"] = result["error"] is None
        case_results.append(result)

    metrics = _aggregate(case_results, usage_tokens, usage_seen, schema)
    metrics["cold_start_ms"] = cold_start_ms
    return {
        "benchmark_hash": canonical_cases_hash(cases),
        "model": model,
        "base_url": base_url,
        "metrics": metrics,
        "cases": case_results,
    }


def _fraction(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _aggregate(
    case_results: list[dict[str, Any]],
    usage_tokens: list[int],
    usage_seen: bool,
    schema: dict[str, Any] | None,
) -> dict[str, Any]:
    total = len(case_results)
    parsed = [r for r in case_results if r["prediction"] is not None]

    act_total = act_hits = 0
    intent_total = intent_hits = 0
    field_total = field_hits = 0
    refusal_total = refusal_hits = 0
    by_category: dict[str, list[bool]] = {}
    for r in case_results:
        expected = r["expected"]
        prediction = r["prediction"]
        if isinstance(expected, dict):
            if "act" in expected:
                act_total += 1
                act_hits += int(isinstance(prediction, dict) and prediction.get("act") == expected["act"])
            if "intent" in expected:
                intent_total += 1
                intent_hits += int(
                    isinstance(prediction, dict) and prediction.get("intent") == expected["intent"]
                )
            for field, value in expected.items():
                field_total += 1
                field_hits += int(
                    isinstance(prediction, dict) and field in prediction and prediction[field] == value
                )
            if expected.get("act") == "refusal":
                refusal_total += 1
                refusal_hits += int(isinstance(prediction, dict) and prediction.get("act") == "refusal")
        by_category.setdefault(str(r["category"]), []).append(bool(r["passed"]))

    latencies = sorted(r["latency_ms"] for r in case_results if r["latency_ms"] is not None)
    throughput = None
    if usage_seen and usage_tokens and latencies:
        total_seconds = sum(latencies) / 1000.0
        if total_seconds > 0:
            throughput = sum(usage_tokens) / total_seconds

    return {
        "cases": total,
        "passed": sum(1 for r in case_results if r["passed"]),
        "pass_rate": _fraction(sum(1 for r in case_results if r["passed"]), total),
        "act_accuracy": _fraction(act_hits, act_total),
        "intent_accuracy": _fraction(intent_hits, intent_total),
        "field_accuracy": _fraction(field_hits, field_total),
        "refusal_accuracy": _fraction(refusal_hits, refusal_total),
        "json_accuracy": _fraction(len(parsed), total),
        "schema_accuracy": _fraction(sum(1 for r in parsed if _schema_valid(r["prediction"], schema)), total)
        if schema is not None
        else None,
        "category_accuracy": {
            category: _fraction(sum(1 for ok in results if ok), len(results))
            for category, results in sorted(by_category.items())
        },
        "latency_p50_ms": percentile(latencies, 0.5) if latencies else None,
        "latency_p95_ms": percentile(latencies, 0.95) if latencies else None,
        "throughput_tokens_per_s": throughput,
        "failures": {
            "request_errors": sum(1 for r in case_results if r["error"] and r["error"].startswith("request_error")),
            "invalid_json": sum(1 for r in case_results if r["error"] and r["error"].startswith("invalid_json")),
            "schema_invalid": sum(1 for r in case_results if r["error"] == "schema_invalid"),
            "expected_mismatch": sum(1 for r in case_results if r["error"] == "expected_mismatch"),
            "failed_cases": sum(1 for r in case_results if not r["passed"]),
        },
    }