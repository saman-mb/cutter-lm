# Export Formats: Transactional MLX & GGUF Exports

`cutter-lm export` fuses the LoRA adapter into BF16 weights and exports one or
more delivery formats. Exports are transactional: everything is built into a
temporary staging directory (`.export-staging-*` sibling of the final output
directories) and promoted into place only after **every** requested format
succeeds. Promotion covers the whole batch: every output directory that will be
replaced — plus `run.json` — is first moved into a unique rollback directory
(`.export-rollback-*`), and those backups are only deleted once the entire
batch, including the new `run.json`, is in place. If promotion or the
`run.json` replacement fails at any point, previously promoted outputs are
removed, all backups are restored, and the previous exports and run metadata
survive byte-exactly; unrelated `*.old` files in the run directory are never
touched. If a restore itself fails, the affected backup is preserved in the
rollback directory and its path is reported on stderr for manual recovery.
BF16 fused weights are retained until all formats succeed.

## API

```python
from core.export.fuse import fuse_and_quantize

fuse_and_quantize(
    project,
    run_id,
    *,
    dry_run: bool = False,
    formats: Sequence[str] | None = None,   # e.g. ["mlx4", "mlx8", "gguf"]
    llama_cpp_dir: Path | str | None = None,
) -> Path  # primary export directory
```

- `formats=None` preserves legacy behavior: the format list is taken from
  `export.formats` in `project.yaml`, or derived from `export.quantize_bits`
  (default `mlx4` -> `artifacts/<project>/runs/<run>/fused-4bit`).
- Supported formats: `mlx4`, `mlx8` (any `mlx<N>`, 2–8) and `gguf`.
- `gguf` requires `llama_cpp_dir` (argument or `export.llama_cpp_dir`);
  otherwise a `ValueError` is raised before anything runs.

### project.yaml example

```yaml
export:
  quantize_bits: 4
  quantize_group_size: 64
  keep_bf16_fused: false
  formats: [mlx4, gguf]
  llama_cpp_dir: ~/dev/llama.cpp
  llama_cpp_commit: b4510            # revision your checkout is pinned to (recorded in manifests)

  # Optional opt-in verification (see below).
  verify:
    enabled: true
    gateway_base_url: https://gateway.example.com/v1
    api_key_env: GATEWAY_API_KEY     # env var holding the key; never stored in yaml
    prompt: "Reply with OK."
    model_map:                       # explicit exported-model -> gateway model mapping
      mlx4: cutter-mlx4
      gguf: cutter-gguf
```

## Manifests

Each export directory contains a versioned `manifest.json`
(`manifest_version: 2`) with:

- relative-path SHA-256 checksums and sizes for every file in the export,
- run metadata (`run_id`, `project`, `model_alias`, `base_model`, `git_sha`, `exported_at`),
- format metadata (`format`, `quantize_bits`/`quantize_group_size` for MLX,
  `gguf_quant_type`, `llama_cpp_dir`, `llama_cpp_commit` for GGUF),
- tokenizer/chat-template metadata (tokenizer file list, `chat_template_present`,
  `chat_template` when available),
- verification status (below).

## Gateway smoke test (opt-in)

Verification calls a configured OpenAI-compatible **gateway** (`/chat/completions`)
for each exported format that has an explicit entry in `verify.model_map`.
There is no raw local engine inference: `mlx_lm.generate` and `llama-cli` are
never invoked.

The check is a **gateway smoke test**, not artifact verification: a nonempty
reply only proves that the gateway endpoint answered for the mapped model id.
Artifact identity is never inferred from that, so the manifest records
`verification.status: "gateway_smoke_test"` (with `artifact_verified: false`)
and `"verified": false`. `"verified": true` requires artifact-specific
evidence (e.g. a checksum comparison against the exported build), which this
pipeline does not yet produce. Every other outcome stays `"verified": false`
with a `verification.reason`, for example:

- `verification_disabled` — `export.verify.enabled` is not set,
- `no_gateway_model_mapping` — no explicit `model_map` entry for the format,
- `no_gateway_base_url` — `gateway_base_url` missing,
- `gateway_error: <detail>` — the gateway call failed,
- `empty_gateway_response` — the gateway returned no usable content.

A failed smoke test never fails an otherwise valid export.

## Pinned tools & prerequisites

| Tool | Pin | Notes |
| --- | --- | --- |
| `mlx_lm` (`fuse`, `convert`) | `>=0.24.0` (pyproject) | Apple Silicon, MLX backend; invoked as `python -m mlx_lm ...` |
| llama.cpp `convert_hf_to_gguf.py` | your pinned checkout (`export.llama_cpp_dir` + `llama_cpp_commit`) | invoked via argv: `<python> <llama_cpp_dir>/convert_hf_to_gguf.py <bf16> --outtype f16 --outfile <f16.gguf>` |
| `llama-quantize` | same checkout, built | invoked via argv: `<llama_cpp_dir>/llama-quantize <f16.gguf> <out.gguf> Q4_K_M` |

- The GGUF quantization recipe is fixed to **Q4_K_M**; other quant types are not
  supported by this pipeline.
- Convert and quantize steps are invoked with argument lists (never shell
  strings) so paths with spaces are safe.
- Prerequisites for GGUF: a built llama.cpp checkout containing
  `convert_hf_to_gguf.py` and a compiled `llama-quantize` binary. Record the
  checkout revision in `export.llama_cpp_commit`; it is written into every GGUF
  manifest for reproducibility.

## Limits

- MLX export requires Apple Silicon and the MLX runtime; GGUF conversion runs
  CPU-side and needs enough RAM to hold the F16 intermediate.
- Only one run is exported per invocation; there is no batched/parallel export.
- The F16 GGUF intermediate lives in the staging directory and is discarded on
  success; only the quantized `.gguf` is promoted.
- The gateway check sends a single short prompt per format; it validates
  gateway availability and model mapping only — not artifact identity and not
  model quality (quality gates live in `core/quality` and `core/eval`).
- Rollback restores the previous state of every promoted target and
  `run.json`; if restoring a target fails, its backup is preserved in the
  `.export-rollback-*` directory and the path is reported on stderr.
- Tests are mock-only (`tests/test_export_formats.py`); they never install,
  download, or run inference.