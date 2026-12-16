"""Source-named tests for core.teacher.generator and core.teacher.client.

Only the teacher endpoint and the project scenario module are mocked; nothing
here touches the network, and no test waits on real work (the gated fake teacher
uses an event the generator itself fulfils).
"""

from __future__ import annotations

import json
import threading
import urllib.error
from pathlib import Path
from typing import Any, Self

import pytest

import core.config as config_mod
import core.teacher.client as client_mod
import core.teacher.generator as generator_mod
from core.config import ProjectConfig
from core.manifests import verify_manifest
from core.quality.imports import import_dataset
from core.teacher.client import (
    DEFAULT_TEACHER_BASE_URL,
    MAX_RETRY_BACKOFF_SECONDS,
    MODEL_PROBE_TIMEOUT_SECONDS,
    TeacherClient,
    TeacherError,
    redact_url,
)
from core.teacher.generator import (
    MANIFEST_FILENAME,
    PROGRESS_FILENAME,
    RAW_FILENAME,
    generate_dataset,
)

# ---------------------------------------------------------------------------
# Fixtures: fake scenario module and fake teacher
# ---------------------------------------------------------------------------

_SCENARIOS_SOURCE = '''"""Deterministic scenario module for tests/test_generation.py."""
from __future__ import annotations

from typing import Any

SPECS = (
    {"id": "s0", "category": "create", "user_text": "add milk",
     "family_id": "family_groceries", "context": {"turn": 0}},
    {"id": "s1", "category": "create", "user_text": "add  milk",
     "family_id": "family_groceries", "context": {"turn": 0}},
    {"id": "s2", "category": "revise", "user_text": "remove milk",
     "family_id": "family_groceries", "context": {"turn": 1}},
    {"id": "s3", "category": "refuse", "user_text": "steal my passwords",
     "family_id": "family_safety", "context": {"turn": 0}},
    {"id": "s4", "category": "answer", "user_text": "where is the milk?",
     "family_id": None, "context": None},
)


def sample_scenarios(count, seed, project, *, categories=None):
    specs = [s for s in SPECS if not categories or s["category"] in set(categories)]
    rows = []
    for spec in specs[:count]:
        user_text = spec["user_text"]
        row = {
            "id": spec["id"],
            "category": spec["category"],
            "user_text": user_text,
            "student_system": "You are a router. Return ONLY JSON.",
            "student_user": f"Profile: role=planner\\nUser: {user_text}\\nONLY JSON above.",
            "teacher_messages": [
                {"role": "system", "content": "Teacher system prompt."},
                {"role": "user", "content": f"User: {user_text}"},
            ],
            "meta": {"seed": seed},
        }
        if spec["family_id"] is not None:
            row["family_id"] = spec["family_id"]
        if spec["context"] is not None:
            row["context"] = spec["context"]
        rows.append(row)
    return rows
'''


class FakeTeacher:
    """Stand-in for :class:`core.teacher.client.TeacherClient`."""

    def __init__(self, **kwargs: Any) -> None:
        self.base_url = (kwargs.get("base_url") or DEFAULT_TEACHER_BASE_URL).rstrip("/")
        self.timeout = kwargs.get("timeout", 90.0)
        self.temperature = kwargs.get("temperature", 0.2)
        self.max_tokens = kwargs.get("max_tokens", 384)
        self.max_retries = kwargs.get("max_retries", 3)
        self.model = "fake-teacher-8b"
        self.calls: list[list[dict[str, str]]] = []
        self._lock = threading.Lock()

    def resolve_model(self) -> str:
        return self.model

    def safe_base_url(self) -> str:
        return redact_url(self.base_url)

    def complete(self, messages: list[dict[str, str]], **_: Any) -> str:
        with self._lock:
            self.calls.append(messages)
        user = str(messages[-1].get("content", ""))
        if "steal" in user:
            return "I can not help with that."
        if "explode" in user:
            raise RuntimeError("teacher exploded")
        return json.dumps({"intent": "create_item", "reply": "done"})


@pytest.fixture
def project(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(config_mod, "REPO_ROOT", tmp_path)
    root = tmp_path / "projects" / "demo"
    (root / "generators").mkdir(parents=True)
    (root / "generators" / "scenarios.py").write_text(_SCENARIOS_SOURCE, encoding="utf-8")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    return ProjectConfig(
        name="demo",
        root=root,
        raw={},
        teacher={"base_url": DEFAULT_TEACHER_BASE_URL, "model": "fake-teacher-8b"},
        dataset={"require_json": True},
    )


def _install_teacher(monkeypatch, teacher: FakeTeacher) -> FakeTeacher:
    monkeypatch.setattr(generator_mod, "TeacherClient", lambda **_: teacher)
    return teacher


def _read_records(raw_path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _read_progress(project: ProjectConfig) -> dict[str, Any]:
    return json.loads((project.data_dir / PROGRESS_FILENAME).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# generate_dataset: dedup, validation, family/context propagation
# ---------------------------------------------------------------------------


def test_generate_dataset_dedupes_normalized_requests_before_calling_teacher(project, monkeypatch):
    teacher = _install_teacher(monkeypatch, FakeTeacher())

    raw_path = generate_dataset(project, count=5, workers=2)

    records = _read_records(raw_path)
    # s0 and s1 differ only in whitespace, so one of them never reaches the teacher.
    assert len(teacher.calls) == 4
    assert len(records) == 3
    ids = [rec["id"] for rec in records]
    assert len(set(ids)) == 3
    assert all(len(i) == 64 and all(c in "0123456789abcdef" for c in i) for i in ids)

    progress = _read_progress(project)
    assert progress["scenarios"] == 5
    assert progress["pending"] == 4
    assert progress["accepted"] == 3
    assert progress["rejected"] == 1
    assert progress["duplicate"] == 1
    assert progress["error"] == 0
    assert progress["reject_reasons"] == {"invalid_json": 1}
    assert progress["total_records"] == 3


def test_generate_dataset_propagates_family_id_and_context(project, monkeypatch):
    _install_teacher(monkeypatch, FakeTeacher())

    raw_path = generate_dataset(project, count=5)
    records = _read_records(raw_path)

    by_scenario = {rec["meta"]["scenario_id"]: rec for rec in records}
    assert set(by_scenario) == {"s0", "s2", "s4"}

    assert by_scenario["s0"]["family_id"] == "family_groceries"
    assert by_scenario["s2"]["family_id"] == "family_groceries"
    assert by_scenario["s0"]["meta"]["context"] == {"turn": 0}
    assert by_scenario["s2"]["meta"]["context"] == {"turn": 1}
    # No explicit scenario family -> the scenario id is the family.
    assert by_scenario["s4"]["family_id"] == "s4"
    assert "context" not in by_scenario["s4"]["meta"]
    assert by_scenario["s0"]["meta"]["teacher_model"] == "fake-teacher-8b"


def test_generate_dataset_preserves_record_shape_used_by_imports(project, monkeypatch):
    _install_teacher(monkeypatch, FakeTeacher())

    raw_path = generate_dataset(project, count=5)
    record = _read_records(raw_path)[0]

    assert set(record) == {"id", "category", "family_id", "user_text", "messages", "meta"}
    assert [m["role"] for m in record["messages"]] == ["system", "user", "assistant"]
    assert record["user_text"]
    assert record["messages"][-1]["content"].startswith("{")

    source = project.root.parent / "seed.jsonl"
    source.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "add sugar"},
                    {"role": "assistant", "content": '{"intent":"create_item","reply":"ok"}'},
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    result = import_dataset(project, source)
    assert result["imported"] == 1
    assert result["total_records"] == 4


def test_generate_dataset_resume_skips_content_ids_already_in_raw(project, monkeypatch):
    teacher = _install_teacher(monkeypatch, FakeTeacher())
    raw_path = generate_dataset(project, count=5)
    assert len(teacher.calls) == 4
    first_run = _read_progress(project)

    second_teacher = _install_teacher(monkeypatch, FakeTeacher())
    second_run_path = generate_dataset(project, count=5)
    assert second_run_path == raw_path
    # Only the rejected scenario is retried; accepted ones are already on disk.
    assert len(second_teacher.calls) == 1
    progress = _read_progress(project)
    assert progress["resumed_existing_records"] == 3
    assert progress["accepted"] == 0
    assert progress["duplicate"] == 4
    assert progress["rejected"] == 1
    assert progress["total_records"] == first_run["total_records"] == 3


def test_generate_dataset_resume_false_appends_without_destroying_records(project, monkeypatch):
    _install_teacher(monkeypatch, FakeTeacher())
    generate_dataset(project, count=5)

    rerun_teacher = _install_teacher(monkeypatch, FakeTeacher())
    raw_path = generate_dataset(project, count=5, resume=False)

    assert len(rerun_teacher.calls) == 4
    records = _read_records(raw_path)
    # Nothing is discarded, so imported/user records survive a non-resuming run.
    assert len(records) == 6
    progress = _read_progress(project)
    assert progress["resumed_existing_records"] == 0
    # Only the whitespace-variant duplicate inside the batch is still skipped.
    assert progress["duplicate"] == 1


def test_generate_dataset_categories_filter_is_applied(project, monkeypatch):
    teacher = _install_teacher(monkeypatch, FakeTeacher())

    raw_path = generate_dataset(project, count=5, categories=["revise"])
    records = _read_records(raw_path)

    assert {rec["category"] for rec in records} == {"revise"}
    assert len(teacher.calls) == 1
    assert _read_progress(project)["categories"] == ["revise"]


def test_generate_dataset_recovers_from_incomplete_trailing_line(project, monkeypatch):
    _install_teacher(monkeypatch, FakeTeacher())
    data_dir = project.data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    raw_path = data_dir / RAW_FILENAME
    raw_path.write_text(
        '{"id": "legacy-1", "category": "create", "messages": []}\n'
        '{"id": "corrupt"\n'
        '{"id": "trunc',
        encoding="utf-8",
    )

    raw_path = generate_dataset(project, count=5)

    text = raw_path.read_text(encoding="utf-8")
    assert '"id": "trunc' not in text
    assert text.endswith("\n")
    assert len(text.splitlines()) == 5  # legacy + corrupt + 3 accepted

    progress = _read_progress(project)
    assert progress["recovered_partial_lines"] == len('{"id": "trunc')
    assert progress["corrupt_lines"] == 1
    assert progress["accepted"] == 3
    assert progress["total_records"] == 5


def test_generate_dataset_truncates_multibyte_partial_tail_without_losing_earlier_bytes(project, monkeypatch):
    _install_teacher(monkeypatch, FakeTeacher())
    raw_path = project.data_dir / RAW_FILENAME
    project.data_dir.mkdir(parents=True, exist_ok=True)
    complete = b'{"id": "legacy-1", "category": "create", "messages": []}\n'
    # An interrupted write stops mid-multibyte character; the partial line is
    # invalid JSON and must be truncated away without touching earlier bytes.
    # 11 ASCII bytes + 3 bytes of \u4f60 + 2 of 3 bytes of \u597d: cut mid-character.
    partial = '{"reply": "\u4f60\u597d"}'.encode("utf-8")[:16]
    assert partial[:11] == b'{"reply": "'
    assert partial[11:] == "\u4f60".encode("utf-8") + "\u597d".encode("utf-8")[:2]
    with pytest.raises(UnicodeDecodeError):
        partial.decode("utf-8")
    raw_path.write_bytes(complete + partial)
    assert len(partial) == 16

    raw_path = generate_dataset(project, count=5)

    data = raw_path.read_bytes()
    assert data.startswith(complete)
    assert data.endswith(b"\n")
    progress = _read_progress(project)
    assert progress["recovered_partial_lines"] == 16
    assert progress["accepted"] == 3
    assert progress["total_records"] == 4


def test_generate_dataset_resume_preserves_valid_final_record_missing_newline(project, monkeypatch):
    _install_teacher(monkeypatch, FakeTeacher())
    generate_dataset(project, count=5, categories=["revise"])
    raw_path = project.data_dir / RAW_FILENAME
    preserved = raw_path.read_bytes()
    # Simulate an interruption that left a valid JSON final record without its
    # trailing newline; resume must keep the record and append the separator.
    raw_path.write_bytes(preserved[:-1])

    resume_teacher = _install_teacher(monkeypatch, FakeTeacher())
    generate_dataset(project, count=5)

    data = raw_path.read_bytes()
    assert data.startswith(preserved)
    assert data.endswith(b"\n")
    progress = _read_progress(project)
    assert progress["recovered_partial_lines"] == 0
    assert progress["resumed_existing_records"] == 1
    assert progress["duplicate"] == 2  # the preserved record plus the batch whitespace dup
    assert progress["accepted"] == 2
    assert progress["rejected"] == 1
    assert len(resume_teacher.calls) == 3  # the preserved scenario never re-hits the teacher
    assert len(_read_records(raw_path)) == 3


def test_generate_dataset_counts_teacher_errors_without_stopping(project, monkeypatch, capsys):
    teacher = FakeTeacher()
    original_complete = teacher.complete

    def flaky(messages, **kwargs):
        if "milk?" in str(messages[-1].get("content", "")):
            raise RuntimeError("explode")
        return original_complete(messages, **kwargs)

    teacher.complete = flaky  # type: ignore[method-assign]
    _install_teacher(monkeypatch, teacher)

    generate_dataset(project, count=5)

    progress = _read_progress(project)
    assert progress["error"] == 1
    assert progress["accepted"] == 2
    assert progress["errors"] and "explode" in progress["errors"][0]
    captured = capsys.readouterr()
    assert "[generate] done" in captured.out


def test_generate_dataset_bounds_in_flight_teacher_calls(project, monkeypatch):
    workers = 3

    class GatedTeacher(FakeTeacher):
        """Blocks until `workers` calls are simultaneously in flight."""

        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.peak_in_flight = 0
            self._in_flight = 0
            self._all_up = threading.Event()

        def complete(self, messages, **kwargs):
            with self._lock:
                self._in_flight += 1
                self.peak_in_flight = max(self.peak_in_flight, self._in_flight)
                if self._in_flight >= workers:
                    self._all_up.set()
            try:
                assert self._all_up.wait(timeout=10), "generator never ran calls concurrently"
                return super().complete(messages, **kwargs)
            finally:
                with self._lock:
                    self._in_flight -= 1

    teacher = _install_teacher(monkeypatch, GatedTeacher())

    generate_dataset(project, count=5, workers=workers)

    assert teacher.peak_in_flight <= workers
    assert teacher.peak_in_flight == workers
    assert len(teacher.calls) == 4


def test_generate_dataset_writes_progress_and_dataset_manifest(project, monkeypatch):
    _install_teacher(monkeypatch, FakeTeacher())

    raw_path = generate_dataset(project, count=5)

    manifest_path = project.data_dir / MANIFEST_FILENAME
    assert manifest_path.is_file()
    assert verify_manifest(manifest_path) is True
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["kind"] == "dataset"
    assert manifest["files"][RAW_FILENAME]["sha256"]
    assert manifest["metadata"]["project"] == "demo"
    assert manifest["metadata"]["counts"] == {"accepted": 3, "rejected": 1, "duplicate": 1, "error": 0}
    assert raw_path.name == RAW_FILENAME


def test_generate_dataset_never_logs_secrets(project, monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-super-secret-value")
    project.teacher = {
        "base_url": "http://heropw:topsecret@localhost:4000/v1",
        "model": "fake-teacher-8b",
    }
    _install_teacher(monkeypatch, FakeTeacher())

    raw_path = generate_dataset(project, count=5)

    captured = capsys.readouterr()
    for secret in ("sk-super-secret-value", "topsecret", "heropw"):
        assert secret not in captured.out
        assert secret not in captured.err
        assert secret not in (project.data_dir / PROGRESS_FILENAME).read_text(encoding="utf-8")
        assert secret not in (project.data_dir / MANIFEST_FILENAME).read_text(encoding="utf-8")
        assert secret not in raw_path.read_text(encoding="utf-8")


def test_generate_dataset_uses_gateway_default_base_url(project, monkeypatch):
    teacher = _install_teacher(monkeypatch, FakeTeacher(base_url=None))
    project.teacher = {"model": "fake-teacher-8b"}

    generate_dataset(project, count=1)

    assert teacher.base_url == DEFAULT_TEACHER_BASE_URL.rstrip("/")
    assert _read_progress(project)["teacher_base_url"] == DEFAULT_TEACHER_BASE_URL


# ---------------------------------------------------------------------------
# TeacherClient: gateway defaults, bearer auth, bounded retries, masking
# ---------------------------------------------------------------------------


class _FakeResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return json.dumps(self._payload).encode("utf-8")

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False


def _patch_urlopen(monkeypatch, handler):
    calls: list[tuple[Any, float | None]] = []

    def fake_urlopen(req, timeout=None):
        calls.append((req, timeout))
        return handler(req, timeout)

    monkeypatch.setattr(client_mod.urllib.request, "urlopen", fake_urlopen)
    return calls


def _chat_payload(content: str = "  hello  ") -> dict[str, Any]:
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


class _BytesBody:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def read(self, limit: int = -1) -> bytes:
        return self._data if limit < 0 else self._data[:limit]

    def close(self) -> None:
        return None


def _refuse_connection(req, timeout):
    raise urllib.error.URLError("connection refused")


def _unauthorized(req, timeout):
    raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, None)


def _unavailable_with_echoed_key(req, timeout):
    body = b'{"error":"Authorization: Bearer sk-echoed-secret for http://heropw:topsecret@localhost:4000/v1"}'
    raise urllib.error.HTTPError(req.full_url, 503, "Unavailable", {}, _BytesBody(body))


def _reply_with(content: str):
    def handler(req, timeout):
        return _FakeResponse(_chat_payload(content))

    return handler


def test_teacher_client_defaults_to_gateway_and_authenticates_from_env(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    calls = _patch_urlopen(monkeypatch, _reply_with("hi"))
    client = TeacherClient(model="gpt-4o-mini", timeout=12.5)

    assert client.base_url == DEFAULT_TEACHER_BASE_URL
    assert client.complete([{"role": "user", "content": "hey"}]) == "hi"
    req, timeout = calls[0]
    assert req.full_url == f"{DEFAULT_TEACHER_BASE_URL}/chat/completions"
    assert timeout == 12.5
    assert req.get_header("Authorization") is None

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    authed_calls = _patch_urlopen(monkeypatch, _reply_with("hello"))
    authed = TeacherClient(model="gpt-4o-mini")

    assert authed.complete([{"role": "user", "content": "hey"}]) == "hello"
    assert len(authed_calls) == 1
    assert authed_calls[0][0].get_header("Authorization") == "Bearer sk-test-key"


def test_teacher_client_resolve_model_probes_gateway_with_bounded_timeout(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    calls = _patch_urlopen(
        monkeypatch,
        lambda req, timeout: _FakeResponse({"data": [{"id": "embed-ada"}, {"id": "teacher-8b"}]}),
    )
    client = TeacherClient()

    assert client.resolve_model() == "teacher-8b"
    assert calls[0][0].full_url == f"{DEFAULT_TEACHER_BASE_URL}/models"
    assert calls[0][1] == MODEL_PROBE_TIMEOUT_SECONDS


def test_teacher_client_resolve_model_failure_is_actionable(monkeypatch):
    def refuse(req, timeout):
        raise urllib.error.URLError("connection refused")

    _patch_urlopen(monkeypatch, refuse)
    client = TeacherClient()

    with pytest.raises(TeacherError) as excinfo:
        client.resolve_model()
    assert DEFAULT_TEACHER_BASE_URL in str(excinfo.value)
    assert "teacher.model" in str(excinfo.value)


def test_teacher_client_retries_are_bounded_with_capped_backoff(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    calls = _patch_urlopen(monkeypatch, _refuse_connection)
    sleeps: list[float] = []
    monkeypatch.setattr(client_mod.time, "sleep", sleeps.append)
    client = TeacherClient(model="teacher-8b", max_retries=3, timeout=5.0)

    with pytest.raises(TeacherError) as excinfo:
        client.complete([{"role": "user", "content": "hey"}])

    assert len(calls) == 4  # initial attempt + max_retries
    assert sleeps == [0.5, 1.0, 2.0]
    assert all(delay <= MAX_RETRY_BACKOFF_SECONDS for delay in sleeps)
    assert "after 4 attempt(s)" in str(excinfo.value)


def test_teacher_client_does_not_retry_deterministic_http_errors(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    calls = _patch_urlopen(monkeypatch, _unauthorized)
    sleeps: list[float] = []
    monkeypatch.setattr(client_mod.time, "sleep", sleeps.append)
    client = TeacherClient(model="teacher-8b", max_retries=3)

    with pytest.raises(TeacherError) as excinfo:
        client.complete([{"role": "user", "content": "hey"}])

    assert len(calls) == 1
    assert sleeps == []
    assert "401" in str(excinfo.value)


def test_teacher_client_retries_gateway_errors_and_sanitizes_secrets(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-echoed-secret")

    calls = _patch_urlopen(monkeypatch, _unavailable_with_echoed_key)
    monkeypatch.setattr(client_mod.time, "sleep", lambda _: None)
    client = TeacherClient(base_url="http://heropw:topsecret@localhost:4000/v1", model="teacher-8b")

    with pytest.raises(TeacherError) as excinfo:
        client.complete([{"role": "user", "content": "hey"}])

    assert len(calls) == client.max_retries + 1
    message = str(excinfo.value)
    assert "sk-echoed-secret" not in message
    assert "topsecret" not in message
    assert "heropw" not in message
    assert "Bearer ***" in message
    assert client.safe_base_url() == "http://***@localhost:4000/v1"


def test_redact_url_masks_userinfo_only():
    assert redact_url("http://user:pw@localhost:4000/v1") == "http://***@localhost:4000/v1"
    assert redact_url("http://localhost:4000/v1") == "http://localhost:4000/v1"
    assert redact_url("localhost:4000/v1") == "localhost:4000/v1"