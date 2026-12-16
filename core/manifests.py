"""Versioned reproducibility manifests and resumable stage primitives.

Public API:
    sha256_file(path) -> str
        Streaming SHA256 hex digest of a file.
    stable_id(value) -> str
        Canonical-JSON (sorted keys, compact separators) SHA256 of any
        JSON-serializable value; stable across dict ordering.
    write_manifest(path, kind, metadata, files, base_dir=None) -> Path
        Write a versioned manifest documenting dataset/run/evaluation/export
        artifacts with relative checksums, atomically replacing ``path``.
    verify_manifest(path) -> bool
        True iff the manifest is well-formed and every documented file still
        matches its recorded sha256.
    stage(run_dir, name, inputs, outputs)
        Context manager yielding ``should_run: bool``. A stage is skipped only
        when the previous run succeeded with identical input fingerprints and
        all outputs are intact. Exceptions and missing outputs are recorded as
        failures in ``<run_dir>/state.json``.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterator

MANIFEST_SCHEMA_VERSION = 1
MANIFEST_KINDS = ("dataset", "run", "evaluation", "export")

_CHUNK = 1024 * 1024


def sha256_file(path: str | Path) -> str:
    """Return the hex SHA256 digest of ``path``, reading the file in chunks."""
    p = Path(path)
    digest = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def stable_id(value: Any) -> str:
    """Return a SHA256 hex digest of the canonical JSON encoding of ``value``.

    Canonical form: sorted object keys, compact separators, ensure_ascii off.
    Two structurally equal values produce the same id regardless of the
    insertion order of their dict keys.
    """
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _file_entry(path: Path) -> dict[str, Any]:
    return {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}


def _atomic_write_json(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=2, sort_keys=False)
            fh.write("\n")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write_manifest(
    path: str | Path,
    kind: str,
    metadata: dict[str, Any],
    files: list[str] | dict[str, str | Path],
    base_dir: str | Path | None = None,
) -> Path:
    """Write a reproducibility manifest at ``path`` and return that path.

    Args:
        path: Destination manifest file (atomically replaced).
        kind: One of ``MANIFEST_KINDS`` (dataset/run/evaluation/export).
        metadata: Free-form manifest metadata recorded verbatim.
        files: Either a list of paths (relative to ``base_dir``) or a mapping
            of manifest-relative name -> source file to checksum.
        base_dir: Directory that manifest-relative paths resolve against.
            Defaults to the manifest's parent directory.

    Every recorded file must exist. Checksums are stored relative to the
    manifest so the manifest stays relocatable.
    """
    if kind not in MANIFEST_KINDS:
        raise ValueError(f"Unknown manifest kind {kind!r}. Must be one of: {', '.join(MANIFEST_KINDS)}")
    manifest_path = Path(path)
    root = Path(base_dir) if base_dir is not None else manifest_path.parent

    if isinstance(files, dict):
        file_specs = list(files.items())
    else:
        file_specs = [(str(rel), rel) for rel in files]

    recorded: dict[str, Any] = {}
    for rel_name, source in file_specs:
        src = Path(source)
        src = src if src.is_absolute() else root / src
        if not src.is_file():
            raise FileNotFoundError(f"Manifest file not found for {rel_name!r}: {src}")
        recorded[rel_name] = _file_entry(src)

    doc = {
        "kind": kind,
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "created_at": datetime.now(UTC).isoformat(),
        "metadata": metadata,
        "files": recorded,
    }
    _atomic_write_json(manifest_path, doc)
    return manifest_path


def verify_manifest(path: str | Path) -> bool:
    """Return True iff the manifest at ``path`` is valid and every documented
    file is present with a matching sha256. Never raises."""
    manifest_path = Path(path)
    try:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        if doc.get("schema_version") != MANIFEST_SCHEMA_VERSION:
            return False
        if doc.get("kind") not in MANIFEST_KINDS:
            return False
        files = doc.get("files")
        if not isinstance(files, dict):
            return False
        root = manifest_path.parent
        for rel_name, entry in files.items():
            src = root / rel_name
            if not src.is_file():
                return False
            if entry.get("size_bytes") != src.stat().st_size:
                return False
            if sha256_file(src) != entry.get("sha256"):
                return False
        return True
    except (OSError, ValueError):
        return False


# ---------------------------------------------------------------------------
# Resumable stages
# ---------------------------------------------------------------------------


def _input_fingerprint(inputs: list[str | Path]) -> dict[str, str]:
    return {Path(p).name: sha256_file(p) for p in inputs}


def _outputs_intact(entry: dict[str, Any], run_dir: Path) -> bool:
    outputs = entry.get("outputs")
    if not isinstance(outputs, dict) or not outputs:
        return False
    for rel_name, rec in outputs.items():
        src = run_dir / rel_name
        if not src.is_file():
            return False
        if rec.get("sha256") != sha256_file(src):
            return False
    return True


def _load_state(state_path: Path) -> dict[str, Any]:
    try:
        doc = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(doc, dict) and isinstance(doc.get("stages"), dict):
            return doc
    except (OSError, ValueError):
        pass
    return {"stages": {}}


@contextmanager
def stage(run_dir: str | Path, name: str, inputs: list[str | Path], outputs: list[str | Path]) -> Iterator[bool]:
    """Resumable stage context manager.

    Yields ``should_run``: True when the stage must execute, False when it can
    be skipped because the previous run of ``name`` succeeded with identical
    input fingerprints (sha256 per input file name) and every output listed
    here is still present with a matching checksum.

    On completion the state entry records ``started_at``, ``finished_at``,
    ``duration_seconds``, input fingerprints and output checksums. If the body
    raises, or completes without producing/writing all ``outputs``, the stage
    is marked ``failed`` with the reason; exceptions are re-raised. State is
    persisted atomically to ``<run_dir>/state.json`` on every transition.
    """
    rdir = Path(run_dir)
    state_path = rdir / "state.json"
    out_rel = [str(Path(p).name) if not Path(p).is_absolute() else str(Path(p).relative_to(rdir)) for p in outputs]

    fingerprints = _input_fingerprint(inputs)
    state = _load_state(state_path)
    entry = state["stages"].get(name, {})

    should_run = not (
        entry.get("status") == "success"
        and entry.get("inputs") == fingerprints
        and _outputs_intact(entry, rdir)
    )

    if should_run:
        entry = {
            "status": "running",
            "started_at": datetime.now(UTC).isoformat(),
            "inputs": fingerprints,
        }
        state["stages"][name] = entry
        _atomic_write_json(state_path, state)

    started = datetime.fromisoformat(entry["started_at"])

    def _finish(error: str | None) -> None:
        finished = datetime.now(UTC)
        entry["finished_at"] = finished.isoformat()
        entry["duration_seconds"] = (finished - started).total_seconds()
        if error is None:
            entry["status"] = "success"
            entry.pop("error", None)
            entry["outputs"] = {rel: _file_entry(rdir / rel) for rel in out_rel}
        else:
            entry["status"] = "failed"
            entry["error"] = error
        state["stages"][name] = entry
        _atomic_write_json(state_path, state)

    if not should_run:
        yield should_run
        return

    try:
        yield should_run
    except BaseException as exc:
        _finish(f"{type(exc).__name__}: {exc}")
        raise

    missing = [rel for rel in out_rel if not (rdir / rel).is_file()]
    _finish(f"missing outputs: {', '.join(missing)}" if missing else None)