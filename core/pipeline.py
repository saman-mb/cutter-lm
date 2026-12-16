"""Local quickstart and full training orchestration."""

import json
import os
from argparse import Namespace
from dataclasses import replace

from core.config import REPO_ROOT, ProjectConfig
from core.eval.runner import run_eval
from core.export.fuse import fuse_and_quantize
from core.hardware import doctor
from core.manifests import stage
from core.quality.split import filter_and_split
from core.teacher.generator import generate_dataset
from core.train.runner import run_lora_train


def run_pipeline(project: ProjectConfig, args: Namespace) -> int:
    quick = args.cmd == "quickstart"
    if quick and project.name != "example":
        raise ValueError("Quickstart uses the bundled example. Use run for another recipe.")
    model = args.model or ("qwen3-0.6b" if quick else doctor(project)["recommendation"]["alias"])
    if not model:
        raise ValueError("No model recommendation; choose --model")
    spec = project.model_spec(model)
    preset = args.preset or ("quickstart" if quick else spec["preset"])
    gateway = args.gateway_model or os.environ.get("CUTTER_GATEWAY_MODEL")
    stages = ([] if quick else ["generate"]) + ["filter", "train", "export"]
    if gateway or not quick:
        stages.append("evaluate")
    plan = {"project": project.name, "model": model, "preset": preset, "stages": stages}
    if args.dry_run:
        print(json.dumps(plan))
        return 0

    # Never train a public demo on a user's imported data or overwrite their splits.
    if quick:
        project = replace(project, name="example-quickstart")
    else:
        generate_dataset(project, count=args.count, resume=True)
    filter_and_split(project)
    data = project.data_dir / "processed"
    state = project.artifacts_dir / "pipeline"
    state.mkdir(parents=True, exist_ok=True)
    pointer = state / "trained.json"
    inputs = [data / "train.jsonl", data / "valid.jsonl", project.root / "project.yaml"]
    inputs.append(REPO_ROOT / "configs" / f"{preset}.yaml")
    if not args.resume:
        pointer.unlink(missing_ok=True)
    with stage(state, f"train:{model}:{preset}", inputs, [pointer]) as execute:
        if execute:
            run = run_lora_train(project, model, preset_override=preset)
            pointer.write_text(json.dumps({"run": run.name}))
    run_id = json.loads(pointer.read_text())["run"]
    run = project.resolve_run_dir(run_id)
    adapter = run / "adapters" / "adapters.safetensors"
    if not adapter.is_file():
        raise FileNotFoundError("Missing saved adapter; rerun without --resume")
    fuse_and_quantize(project, run_id)
    if not gateway:
        print(
            f"Export ready at {run}. Evaluation not run. Register it with the gateway, then rerun with "
            "--resume --gateway-model ALIAS to evaluate."
        )
        return 0 if quick else 2
    result = run_eval(
        project,
        run_id,
        gateway_model=gateway,
        cases=project.root / "evals/smoke.json" if quick else None,
    )
    return 0 if result["passed"] else 1
