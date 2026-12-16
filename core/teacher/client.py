"""OpenAI-compatible teacher client for LM Studio, ``mlx_lm.server`` and LiteLLM gateways.

Public API:
    DEFAULT_TEACHER_BASE_URL
        Gateway default (``http://localhost:4000/v1``).
    API_KEY_ENV_VAR
        Environment variable holding the optional bearer key. Never stored in
        project configs and never printed.
    redact_url(url) -> str
        URL with embedded userinfo credentials replaced by ``***``.
    TeacherClient(base_url, model, timeout, temperature, max_tokens, max_retries)
        ``resolve_model()`` and ``complete(messages)`` with bounded retries and
        exponential, capped backoff. Error messages are sanitized: no API keys
        and no URL credentials.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any

DEFAULT_TEACHER_BASE_URL = "http://localhost:4000/v1"
API_KEY_ENV_VAR = "OPENAI_API_KEY"

MODEL_PROBE_TIMEOUT_SECONDS = 5.0
MAX_RETRIES = 3
RETRY_BACKOFF_BASE_SECONDS = 0.5
MAX_RETRY_BACKOFF_SECONDS = 8.0

# Only these statuses are worth another attempt; every other 4xx is a
# deterministic rejection (bad model, bad auth, bad body) that retrying cannot fix.
RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})

_TRANSPORT_ERRORS = (urllib.error.URLError, TimeoutError, OSError)
_BEARER_RE = re.compile(r"(?i)\bbearer\s+[a-z0-9._~+/-]+=*")
_URL_CREDENTIALS_RE = re.compile(r"://[^/\s@]+:[^/\s@]+@")
_ERROR_DETAIL_LIMIT = 500


class TeacherError(RuntimeError):
    """Raised when a teacher request fails. Messages never contain credentials."""


class _RetryableTeacherError(TeacherError):
    """Internal marker: the failure may succeed on a later attempt."""


def redact_url(url: str) -> str:
    """Return ``url`` with embedded ``user:password@`` credentials masked."""
    if "://" not in url:
        return url
    scheme, _, rest = url.partition("://")
    at = rest.rfind("@")
    slash = rest.find("/")
    if at > 0 and (slash == -1 or at < slash):
        return f"{scheme}://***@{rest[at + 1 :]}"
    return url


def sanitize_message(text: str, *, limit: int = _ERROR_DETAIL_LIMIT) -> str:
    """Strip bearer tokens and URL credentials from ``text``; bound its length.

    Applied to teacher error bodies because gateways echo request details back.
    """
    masked = _BEARER_RE.sub("Bearer ***", text)
    return _URL_CREDENTIALS_RE.sub("://***@", masked)[:limit]


def _retry_delay_seconds(attempt: int) -> float:
    """Exponential backoff, capped so a stalled teacher cannot block forever."""
    return min(MAX_RETRY_BACKOFF_SECONDS, RETRY_BACKOFF_BASE_SECONDS * (2**attempt))


def _error_detail(exc: urllib.error.HTTPError) -> str:
    try:
        body = exc.read(4 * _ERROR_DETAIL_LIMIT).decode("utf-8", "replace")
    except Exception:  # noqa: BLE001 - error bodies are best-effort only
        body = ""
    return sanitize_message(body.strip())


class TeacherClient:
    """Minimal OpenAI-compatible chat client with bounded retries and timeouts."""

    def __init__(
        self,
        base_url: str = DEFAULT_TEACHER_BASE_URL,
        model: str = "auto",
        timeout: float = 90.0,
        temperature: float = 0.2,
        max_tokens: int = 384,
        max_retries: int = MAX_RETRIES,
    ) -> None:
        self.base_url = (base_url or DEFAULT_TEACHER_BASE_URL).rstrip("/")
        self.requested_model = model
        self.timeout = timeout
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max(0, int(max_retries))
        self._resolved_model: str | None = None

    def safe_base_url(self) -> str:
        """Base URL suitable for logs and manifests (credentials masked)."""
        return redact_url(self.base_url)

    def api_key(self) -> str | None:
        """Optional bearer key from the environment, read per request."""
        key = os.environ.get(API_KEY_ENV_VAR)
        return key.strip() if key and key.strip() else None

    def resolve_model(self) -> str:
        if self._resolved_model:
            return self._resolved_model

        if self.requested_model and self.requested_model != "auto":
            self._resolved_model = self.requested_model
            return self._resolved_model

        try:
            req = urllib.request.Request(
                f"{self.base_url}/models", method="GET", headers=self._headers(json_body=False)
            )
            with urllib.request.urlopen(req, timeout=MODEL_PROBE_TIMEOUT_SECONDS) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except (*_TRANSPORT_ERRORS, ValueError) as exc:
            raise TeacherError(
                f"Could not detect a loaded teacher model at {self.safe_base_url()} "
                f"({type(exc).__name__}). Set teacher.model in project.yaml or start the teacher."
            ) from exc

        models = [
            m["id"]
            for m in (payload.get("data") or [])
            if isinstance(m, dict) and isinstance(m.get("id"), str) and "embed" not in m["id"].lower()
        ]
        if not models:
            raise TeacherError(
                f"Teacher at {self.safe_base_url()} reported no chat models. "
                "Load a model or set teacher.model in project.yaml."
            )
        self._resolved_model = models[0]
        return self._resolved_model

    def _headers(self, *, json_body: bool) -> dict[str, str]:
        headers = {"Content-Type": "application/json"} if json_body else {}
        key = self.api_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        retries: int | None = None,
    ) -> str:
        """Return the assistant reply text, retrying transient failures only."""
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
        attempts = self.max_retries if retries is None else max(0, int(retries))

        last_error = "no attempt made"
        for attempt in range(attempts + 1):
            try:
                return self._post(data)
            except _RetryableTeacherError as exc:
                last_error = str(exc)
                if attempt < attempts:
                    time.sleep(_retry_delay_seconds(attempt))
            except TeacherError:
                raise
        raise TeacherError(
            f"Teacher completion failed after {attempts + 1} attempt(s) at "
            f"{self.safe_base_url()}: {sanitize_message(last_error)}"
        )

    def _post(self, data: bytes) -> str:
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=data,
            headers=self._headers(json_body=True),
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = _error_detail(exc)
            message = f"HTTP {exc.code} from {self.safe_base_url()}{': ' + detail if detail else ''}"
            if exc.code in RETRYABLE_STATUS:
                raise _RetryableTeacherError(message) from exc
            raise TeacherError(message) from exc
        except _TRANSPORT_ERRORS as exc:
            raise _RetryableTeacherError(
                f"transport error at {self.safe_base_url()}: {type(exc).__name__}: {exc}"
            ) from exc
        except ValueError as exc:
            raise TeacherError(f"Malformed teacher JSON at {self.safe_base_url()}: {exc}") from exc

        try:
            content = payload["choices"][0]["message"].get("content") or ""
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise TeacherError(f"Malformed teacher response at {self.safe_base_url()}") from exc
        return str(content).strip()