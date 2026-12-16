"""Thin wrapper around `mlx_lm.lora` that injects default `chat_template_args`
and reports allocator peak memory after training.

The peak-memory line uses the same format as `mlx_lm.cache_prompt`
(``Peak memory: X.XXX GB``) so ``core.train.runner`` can parse it from the
captured training log into run telemetry.
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
from typing import Any


def install_chat_template_defaults(chat_template_args: dict[str, Any]) -> None:
    """Wrap `PreTrainedTokenizerBase.apply_chat_template` with default kwargs."""
    if not chat_template_args:
        return
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase

    orig = PreTrainedTokenizerBase.apply_chat_template

    @functools.wraps(orig)
    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        for k, v in chat_template_args.items():
            kwargs.setdefault(k, v)
        return orig(self, *args, **kwargs)

    PreTrainedTokenizerBase.apply_chat_template = wrapped  # type: ignore[method-assign]


def report_peak_memory() -> None:
    """Print mlx allocator peak memory, parsed by core.train.runner telemetry."""
    try:
        import mlx.core as mx
    except ImportError:
        return
    print(f"Peak memory: {mx.get_peak_memory() / 1e9:.3f} GB", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run mlx_lm.lora with chat_template_args defaults")
    parser.add_argument("--chat-template-args", default="{}", help="JSON object of default apply_chat_template kwargs")
    args, remainder = parser.parse_known_args(argv)
    if remainder and remainder[0] == "--":
        remainder = remainder[1:]

    extra = json.loads(args.chat_template_args)
    if not isinstance(extra, dict):
        raise TypeError("--chat-template-args must decode to a JSON object")
    install_chat_template_defaults(extra)

    from mlx_lm import lora

    sys.argv = ["mlx_lm.lora", *remainder]
    lora.main()
    report_peak_memory()


if __name__ == "__main__":
    main()
