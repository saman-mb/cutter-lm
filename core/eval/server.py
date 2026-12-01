from __future__ import annotations

import json
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@contextmanager
def serve_mlx_model(
    model_path: str | Path,
    *,
    port: int | None = None,
    startup_timeout: float = 90.0,
    chat_template_args: dict[str, Any] | None = None,
) -> Iterator[tuple[str, int]]:
    """Start an ephemeral OpenAI-compatible `mlx_lm.server` and tear it down on exit."""
    bind_port = port or _free_port()
    base_url = f"http://127.0.0.1:{bind_port}/v1"
    cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "server",
        "--model",
        str(model_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(bind_port),
    ]
    if chat_template_args:
        cmd.extend(["--chat-template-args", json.dumps(chat_template_args)])
    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="ignore") as log_file:
        proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + startup_timeout
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    log_file.seek(0)
                    out = log_file.read()
                    raise RuntimeError(f"mlx_lm.server exited prematurely ({proc.returncode}): {out[-600:]}")
                try:
                    with urllib.request.urlopen(f"{base_url}/models", timeout=1.5) as resp:
                        if resp.status == 200:
                            break
                except (urllib.error.URLError, TimeoutError, OSError):
                    time.sleep(0.5)
            else:
                raise TimeoutError(f"mlx_lm.server failed to become ready within {startup_timeout}s")
            yield base_url, bind_port
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
