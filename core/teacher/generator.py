from __future__ import annotations

import importlib.util
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from core.config import ProjectConfig
from core.teacher.client import TeacherClient


def _load_scenario_module(project: ProjectConfig) -> Any:
    mod_path = project.root / "generators" / "scenarios.py"
    if not mod_path.exists():
        raise FileNotFoundError(f"Scenario generator not found: {mod_path}")
    spec = importlib.util.spec_from_file_location(f"{project.name}_scenarios", mod_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load scenario generator module: {mod_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def generate_dataset(
    project: ProjectConfig,
    count: int,
    *,
    seed: int = 42,
    workers: int = 4,
    resume: bool = True,
    categories: list[str] | None = None,
) -> Path:
    """Generate synthetic training JSONL via a local teacher with checkpointing."""
    import inspect

    project.data_dir.mkdir(parents=True, exist_ok=True)
    out_path = project.data_dir / "raw.jsonl"

    seen_ids: set[str] = set()
    if resume and out_path.exists():
        for line in out_path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                seen_ids.add(json.loads(line)["id"])
            except (KeyError, json.JSONDecodeError):
                continue

    mod = _load_scenario_module(project)
    sig = inspect.signature(mod.sample_scenarios)
    if categories and "categories" in sig.parameters:
        scenarios = mod.sample_scenarios(count=count, seed=seed, project=project, categories=categories)
    else:
        scenarios = mod.sample_scenarios(count=count, seed=seed, project=project)
        if categories:
            allowed = set(categories)
            scenarios = [s for s in scenarios if s.get("category") in allowed]
    pending = [s for s in scenarios if s["id"] not in seen_ids]

    if not pending:
        print(f"[generate] {len(seen_ids)} samples already present in {out_path}; nothing to do.")
        return out_path

    tcfg = project.teacher
    client = TeacherClient(
        base_url=tcfg.get("base_url", "http://127.0.0.1:1235/v1"),
        model=tcfg.get("model", "auto"),
        timeout=float(tcfg.get("timeout", 90.0)),
        temperature=float(tcfg.get("temperature", 0.2)),
        max_tokens=int(tcfg.get("max_tokens", 384)),
    )
    resolved_model = client.resolve_model()
    print(f"[generate] teacher={resolved_model} @ {client.base_url} · pending={len(pending)}/{len(scenarios)}")

    def _run_one(scenario: dict[str, Any]) -> dict[str, Any] | None:
        reply = client.complete(scenario["teacher_messages"])
        if not reply:
            return None
        return {
            "id": scenario["id"],
            "category": scenario.get("category", "general"),
            "user_text": scenario.get("user_text", ""),
            "messages": [
                {"role": "system", "content": scenario["student_system"]},
                {"role": "user", "content": scenario["student_user"]},
                {"role": "assistant", "content": reply},
            ],
            "meta": {
                "teacher_model": resolved_model,
                **scenario.get("meta", {}),
            },
        }

    written = 0
    failed = 0
    with out_path.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(_run_one, s) for s in pending]
        for idx, fut in enumerate(as_completed(futures), start=1):
            try:
                rec = fut.result()
            except Exception as exc:  # noqa: BLE001
                failed += 1
                print(f"[generate] error ({failed}): {exc}")
                continue
            if rec is None:
                failed += 1
                continue
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            written += 1
            if idx % 50 == 0 or idx == len(pending):
                print(f"[generate] progress {idx}/{len(pending)} (written={written}, failed={failed})")

    print(f"[generate] done: {written} new rows written to {out_path} (failed={failed})")
    return out_path
