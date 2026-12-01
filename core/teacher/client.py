from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any


class TeacherClient:
    """Minimal OpenAI-compatible client for local LM Studio / mlx_lm.server teachers."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:1235/v1",
        model: str = "auto",
        timeout: float = 90.0,
        temperature: float = 0.2,
        max_tokens: int = 384,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.requested_model = model
        self.timeout = timeout
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._resolved_model: str | None = None

    def resolve_model(self) -> str:
        if self._resolved_model:
            return self._resolved_model
        if self.requested_model and self.requested_model != "auto":
            self._resolved_model = self.requested_model
            return self._resolved_model

        urls = [self.base_url]
        if "1235" in self.base_url:
            urls.append(self.base_url.replace("1235", "1234"))
        for base in urls:
            try:
                req = urllib.request.Request(f"{base}/models", method="GET")
                with urllib.request.urlopen(req, timeout=3.0) as resp:
                    payload = json.loads(resp.read().decode())
                models = [
                    m["id"]
                    for m in payload.get("data", [])
                    if isinstance(m, dict)
                    and "id" in m
                    and "embed" not in m["id"].lower()
                ]
                if models:
                    self.base_url = base
                    self._resolved_model = models[0]
                    return self._resolved_model
            except (urllib.error.URLError, TimeoutError, OSError, KeyError, json.JSONDecodeError):
                continue
        raise RuntimeError(
            f"Could not detect a loaded teacher model at {self.base_url}. "
            "Start LM Studio with a local teacher model or set teacher.model in project.yaml."
        )

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        retries: int = 2,
    ) -> str:
        model = self.resolve_model()
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
            "reasoning_effort": "none",
            "stream": False,
        }
        data = json.dumps(body).encode("utf-8")
        last_err: Exception | None = None
        for attempt in range(retries + 1):
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                content = payload["choices"][0]["message"].get("content") or ""
                return content.strip()
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt < retries:
                    time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"Teacher completion failed after {retries + 1} attempts: {last_err}")
