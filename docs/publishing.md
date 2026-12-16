# Publishing cutter-lm models to Hugging Face

Publication is deliberately two-phase: everything is prepared and privacy-checked
**locally first**, and the upload only ever ships the staged package — never a raw
run directory, dataset dump, or log tree.

## Workflow

```bash
make fuse   PROJECT=nutribot RUN=<run_id>   # produces fused_model_dir in run.json
make eval   PROJECT=nutribot RUN=<run_id>   # optional: measured metrics for the model card
cutter-lm publish --project nutribot --run <run_id>
```

`publish` refuses to run when `run.json` has a missing or blank `fused_model_dir`
(rejected before any path conversion), so you always fuse first.

## API (`core/export/publish.py`)

| Function | Purpose |
| :--- | :--- |
| `prepare_package(project, run_id, *, kind='model', public_dataset=None) -> Path` | Stages a **fresh** local package under `artifacts/<project>/publish/<kind>-<run_id>`. No network access. |
| `publish_package(local_dir, *, repo_id, repo_type='model', private=True, ...)` | Explicit upload of a prepared package. `repo_type` ∈ `model` / `dataset` / `space`. **Private by default.** |
| `publish_model(project, run_id, *, repo_id_override=None, private=None)` | Combines both for a fused run; repo id comes from `publish.hf_repo_template` in `project.yaml` or `--repo-id`. |

Package kinds:

- **`model`** — allowlisted model files (`*.safetensors`, `*.json`, `*.npz`, `*.txt`, `*.model`, …),
  a generated `README.md` model card, and optionally `benchmark.png` (sanitized from
  `eval-reports/`). A public dataset subset is included under `dataset/` **only** when
  `public_dataset` is passed explicitly.
- **`dataset`** — requires `public_dataset`: the explicitly selected shareable data only
  (`.jsonl` / `.json` / `.csv` / `.md`), plus a README with row counts. Never the raw corpus.
- **`space`** — requires `public_dataset`: a static interactive Space (`sdk: static`) that
  renders up to 100 public examples via `index.html` + `examples.json`. No weights shipped.

## Privacy guarantees

- **Explicit allowlists.** Only files with allowlisted suffixes are staged; hidden files,
  non-allowlisted extensions, and the run directory itself (`run.json`, `eval.log`,
  `lora_config.yaml`, adapters, raw data) are never copied.
- **No symlinks.** Symlinked files are skipped during staging, and `publish_package`
  refuses any directory containing symlinks.
- **No local paths or credentials.** After staging, every text file is scanned for local
  path markers (`127.0.0.1`, `localhost`, `file://`, project/repo roots) and credential
  markers (`hf_token`, `Bearer `, `api_key`, SSH keys). Any hit raises
  `PublishPrivacyError` and nothing is uploaded.
- **Model card from safe fields only.** Base model/revision, purpose, limitations, dataset
  origin/counts, whitelisted training hyperparameters (never path-bearing keys), method,
  measured **scalar** metrics from the run ledger, quantization settings, hardware,
  reproduction hints, inference notes, and license/attribution. Anything unconfigured is
  marked `unknown`.
- **Sanitized benchmark image.** `benchmark.png` is re-emitted with only PNG-critical
  chunks (IHDR/PLTE/IDAT/…), stripping metadata chunks that can embed local paths.
- **Private by default.** `publish.private` in `project.yaml` (default `true`) and the
  `private=True` default in `publish_package` mean a repo is never accidentally public.
- **No network during preparation.** `prepare_package` is pure local file work; the HF
  client is created lazily only at upload time.