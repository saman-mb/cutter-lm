"""Tests for the Raspberry Pi deployment example.

Everything here runs offline: the shell wrappers are exercised with DRY_RUN=1
(they only print commands) and client.py is exercised against a mocked
gateway client. Physical Pi hardware is not required and not verified.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from pathlib import Path
from typing import ClassVar

import pytest

EXAMPLE_DIR = Path(__file__).resolve().parents[1] / "examples" / "raspberry-pi"
STUDENT_PROMPT_SNIPPET = "deterministic task router"
# Must stay aligned with the pinned revision documented for core/export/gguf.py (docs/exports.md).
PINNED_LLAMA_TAG = "b4510"
# LiteLLM gateway default: clients must never target the llama-server raw endpoint.
LITELLM_GATEWAY_URL = "http://localhost:4000/v1"
RAW_LLASERVER_URL = "http://127.0.0.1:8080/v1"


def load_client_module():
    spec = importlib.util.spec_from_file_location("pi_gateway_client", EXAMPLE_DIR / "client.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RecordingGatewayClient:
    """Mock stand-in for core.teacher.client.TeacherClient (no network)."""

    instances: ClassVar[list[RecordingGatewayClient]] = []

    def __init__(self, base_url, model="auto", timeout=90.0, **kwargs):
        self.base_url = base_url
        self.requested_model = model
        self.timeout = timeout
        self.calls: list[list[dict[str, str]]] = []
        RecordingGatewayClient.instances.append(self)

    def complete(self, messages, **kwargs):
        self.calls.append(messages)
        return '{"act": "answer", "intent": "answer", "reply": "4"}'

    def resolve_model(self):
        if self.requested_model and self.requested_model != "auto":
            return self.requested_model
        return "cutter-student-0.6b"


@pytest.fixture()
def client_module(monkeypatch):
    RecordingGatewayClient.instances = []
    module = load_client_module()
    monkeypatch.setattr(module, "TeacherClient", RecordingGatewayClient)
    return module


def run_script(name: str, *args: str, env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    env = {"PATH": os.environ["PATH"], "DRY_RUN": "1"}
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        ["bash", str(EXAMPLE_DIR / name), *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )


def test_infer_posts_student_prompt_and_reports_latency(client_module, capsys):
    client_module.main(["infer", "--prompt", "add 2 + 2"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["response"] == '{"act": "answer", "intent": "answer", "reply": "4"}'
    assert payload["prompt"] == "add 2 + 2"
    assert payload["model"] == "cutter-student-0.6b"
    assert payload["latency_s"] >= 0.0
    instance = RecordingGatewayClient.instances[-1]
    assert instance.base_url == LITELLM_GATEWAY_URL
    messages = instance.calls[0]
    assert messages[0]["role"] == "system"
    assert STUDENT_PROMPT_SNIPPET in messages[0]["content"]
    assert messages[1] == {"role": "user", "content": "add 2 + 2"}


def test_infer_uses_configured_gateway_env_defaults(client_module, monkeypatch, capsys):
    monkeypatch.setenv("GATEWAY_URL", "http://pi.local:9090/v1")
    monkeypatch.setenv("GATEWAY_MODEL", "student")
    client_module.main(["infer", "--prompt", "hi"])
    payload = json.loads(capsys.readouterr().out)
    instance = RecordingGatewayClient.instances[-1]
    assert instance.base_url == "http://pi.local:9090/v1"
    assert payload["model"] == "student"


def test_benchmark_defaults_to_litellm_gateway(client_module, capsys):
    client_module.main(["benchmark", "--runs", "1"])
    json.loads(capsys.readouterr().out)
    instance = RecordingGatewayClient.instances[-1]
    assert instance.base_url == LITELLM_GATEWAY_URL


def test_benchmark_returns_measured_timing_json(client_module, capsys):
    client_module.main(["benchmark", "--runs", "3"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["model"] == "cutter-student-0.6b"
    assert len(payload["results"]) == 3
    for result in payload["results"]:
        assert result["latency_s"] >= 0.0
        assert result["prompt"]
    stats = payload["latency_s"]
    assert stats["count"] == 3
    assert stats["min"] <= stats["mean"] <= stats["max"]
    instance = RecordingGatewayClient.instances[-1]
    assert len(instance.calls) == 3
    assert STUDENT_PROMPT_SNIPPET in instance.calls[0][0]["content"]


def test_benchmark_prompt_file_limits_runs(client_module, tmp_path, capsys):
    prompt_file = tmp_path / "prompts.txt"
    prompt_file.write_text("one\n\ntwo\n")
    client_module.main(["benchmark", "--prompt-file", str(prompt_file)])
    payload = json.loads(capsys.readouterr().out)
    assert [r["prompt"] for r in payload["results"]] == ["one", "two"]


def test_setup_sh_dry_run_is_print_only(tmp_path):
    result = run_script(
        "setup.sh",
        env_extra={
            "HOME": str(tmp_path),
            "LLAMA_CMAKE_FLAGS": "-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF",
        },
    )
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert PINNED_LLAMA_TAG in out
    assert "git clone" in out
    assert "cmake" in out
    assert "-DGGML_NATIVE=OFF" in out
    assert not (tmp_path / "llama.cpp").exists()


def test_infer_sh_dry_run_prints_client_invocation():
    result = run_script(
        "infer.sh",
        "hello world",
        env_extra={"GATEWAY_URL": "http://pi.local:8080/v1", "GATEWAY_MODEL": "student"},
    )
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "client.py" in out
    assert "infer" in out
    assert "--model student" in out
    assert "http://pi.local:8080/v1" in out
    assert "hello world" in out


def test_infer_sh_dry_run_defaults_to_litellm_gateway():
    result = run_script("infer.sh", "hello")
    assert result.returncode == 0, result.stderr
    assert LITELLM_GATEWAY_URL in result.stdout
    assert "8080" not in result.stdout


def test_infer_sh_requires_a_prompt():
    result = run_script("infer.sh")
    assert result.returncode != 0
    assert "usage" in (result.stderr + result.stdout).lower()


def test_benchmark_sh_dry_run_prints_client_invocation():
    result = run_script("benchmark.sh", env_extra={"RUNS": "5"})
    assert result.returncode == 0, result.stderr
    assert "benchmark" in result.stdout
    assert "--runs 5" in result.stdout
    assert LITELLM_GATEWAY_URL in result.stdout
    assert "8080" not in result.stdout


def test_readme_documents_pinned_build_and_gguf_registration():
    content = (EXAMPLE_DIR / "README.md").read_text()
    assert PINNED_LLAMA_TAG in content
    assert "b4725" not in content
    assert "GGUF" in content
    assert "gateway" in content.lower()
    assert "DRY_RUN" in content


def test_readme_routes_clients_only_through_litellm_gateway():
    content = (EXAMPLE_DIR / "README.md").read_text()
    assert "LiteLLM" in content
    assert "llama-server" in content
    assert "localhost:4000" in content
    # The raw llama-server endpoint may appear only as the LiteLLM backend
    # registration target (litellm_params.api_base), never as a client-facing
    # URL, curl target, or GATEWAY_URL value.
    for line in content.splitlines():
        if RAW_LLASERVER_URL in line:
            assert "api_base" in line, f"raw endpoint used outside LiteLLM backend config: {line}"
            continue
        assert "GATEWAY_URL" not in line or RAW_LLASERVER_URL not in line


def test_readme_shows_registering_backend_under_litellm_alias():
    content = (EXAMPLE_DIR / "README.md").read_text()
    lower = content.lower()
    assert "model_list" in lower
    assert "alias" in lower