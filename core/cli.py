from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from core.config import REPO_ROOT, load_project
from core.eval.runner import run_eval
from core.export.fuse import fuse_and_quantize
from core.export.publish import publish_model
from core.quality.split import filter_and_split
from core.registry.dashboard import generate_dashboard
from core.registry.ledger import write_leaderboard
from core.teacher.generator import generate_dataset
from core.train.runner import run_lora_train


def _scaffold_project(name: str) -> Path:
    src = REPO_ROOT / "projects" / "_template"
    dst = REPO_ROOT / "projects" / name
    if dst.exists():
        raise FileExistsError(f"Project already exists: {dst}")
    shutil.copytree(src, dst)
    cfg = dst / "project.yaml"
    cfg.write_text(cfg.read_text().replace("__PROJECT_NAME__", name))
    print(f"[new-project] created {dst}")
    return dst


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cutter", description="Train, evaluate and export specialist models"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_new = sub.add_parser("new-project", help="Scaffold a new project under projects/<name>")
    p_new.add_argument("name")

    p_gen = sub.add_parser("generate", help="Generate synthetic dataset using local teacher")
    p_gen.add_argument("--project", required=True)
    p_gen.add_argument("--count", type=int, default=4000)
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--workers", type=int, default=4)
    p_gen.add_argument(
        "--categories",
        default=None,
        help="Optional comma-separated scenario categories for targeted top-up",
    )

    p_flt = sub.add_parser("filter", help="Validate, leakage-check, deduplicate, and split dataset")
    p_flt.add_argument("--project", required=True)
    p_flt.add_argument("--seed", type=int, default=42)

    p_trn = sub.add_parser("train", help="Run BF16 LoRA training via mlx_lm.lora")
    p_trn.add_argument("--project", required=True)
    p_trn.add_argument("--model", required=True)
    p_trn.add_argument("--preset", default=None)
    p_trn.add_argument("--dry-run", action="store_true")

    p_fus = sub.add_parser("fuse", help="Fuse LoRA adapter and quantize to 4-bit MLX")
    p_fus.add_argument("--project", required=True)
    p_fus.add_argument("--run", default="latest")
    p_fus.add_argument("--dry-run", action="store_true")

    p_evl = sub.add_parser("eval", help="Evaluate a gateway-registered export")
    p_evl.add_argument("--project", required=True)
    p_evl.add_argument("--run", default="latest")
    p_evl.add_argument("--gateway-model")

    p_pub = sub.add_parser("publish", help="Upload fused model to Hugging Face Hub")
    p_pub.add_argument("--project", required=True)
    p_pub.add_argument("--run", default="latest")
    p_pub.add_argument("--repo-id", default=None)

    sub.add_parser("leaderboard", help="Regenerate registry/LEADERBOARD.md")

    p_dash = sub.add_parser("dashboard", help="Generate interactive HTML dashboard for a project")
    p_dash.add_argument("--project", required=True)
    p_trn.add_argument("--backend", choices=["mlx", "peft"], default="mlx")
    p_trn.add_argument("--options", type=Path, help="PEFT launcher/training options JSON")
    p_trn.add_argument("--output-dir", type=Path)
    p_trn.add_argument("--resume-from")
    p_trn.add_argument("--patience", type=int)
    p_dash.add_argument("--live", action="store_true")
    p_dash.add_argument("--port", type=int, default=8095)
    for name in ("doctor", "demo"):
        sub.add_parser(name).add_argument("--project", default="example")
    for name in ("run", "quickstart"):
        cmd = sub.add_parser(name)
        cmd.add_argument("project", nargs="?", default="example")
        cmd.add_argument("--model")
        cmd.add_argument("--preset")
        cmd.add_argument("--count", type=int, default=4000)
        cmd.add_argument("--dry-run", action="store_true")
        cmd.add_argument("--resume", action="store_true")
        cmd.add_argument("--gateway-model")
    recipes = sub.add_parser("recipes")
    recipes.add_argument("action", choices=["list", "info", "validate"])
    recipes.add_argument("name", nargs="?")
    imp = sub.add_parser("import")
    imp.add_argument("source")
    imp.add_argument("--project", default="example")
    imp.add_argument("--format", default="auto")
    imp.add_argument("--split", default="train")
    imp.add_argument("--input-column", default="input")
    imp.add_argument("--output-column", default="output")
    imp.add_argument("--preview", action="store_true")
    compare = sub.add_parser("compare")
    compare.add_argument("files", nargs="+", type=Path)
    compare.add_argument("--baseline", help="Baseline filename or path (default: first file)")
    report = sub.add_parser("report")
    report.add_argument("result", type=Path)
    report.add_argument("--output", type=Path, required=True)
    report.add_argument("--baseline", type=Path)
    report.add_argument("--include-private", action="store_true")
    improve = sub.add_parser("improve")
    improve.add_argument("validation", type=Path)
    improve.add_argument("--budget", type=int, default=1000)
    export = sub.add_parser("export")
    export.add_argument("--project", default="example")
    export.add_argument("--run", default="latest")
    export.add_argument("--formats", nargs="+", choices=["mlx4", "mlx8", "gguf"])
    export.add_argument("--llama-cpp-dir", type=Path)
    export.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "new-project":
        _scaffold_project(args.name)
        return 0
    if args.cmd == "leaderboard":
        path = write_leaderboard()
        print(f"[leaderboard] updated {path}")
        return 0

    if args.cmd == "recipes":
        from core.recipes import list_recipes, recipe_info, validate_recipe

        if args.action != "list" and not args.name:
            raise SystemExit("recipes info/validate needs a recipe name")
        result = (
            sorted(set(list_recipes()) | {"example"})
            if args.action == "list"
            else recipe_info(args.name)
            if args.action == "info"
            else validate_recipe(args.name)
        )
        print(json.dumps(result, indent=2, default=str))
        return int(args.action == "validate" and not result["ok"])
    if args.cmd == "compare":
        from core.eval.compare import compare_results

        results = {str(p): json.loads(p.read_text()) for p in args.files}
        if len(results) < 2:
            raise SystemExit("Provide at least two distinct result files")
        print(
            json.dumps(
                compare_results(results, baseline=args.baseline or str(args.files[0])), indent=2
            )
        )
        return 0
    if args.cmd == "report":
        from core.eval.reports import generate_reports

        paths = generate_reports(
            json.loads(args.result.read_text()),
            args.output,
            redacted=not args.include_private,
            comparison=json.loads(args.baseline.read_text()) if args.baseline else None,
        )
        print(json.dumps(paths, default=str))
        return 0
    if args.cmd == "improve":
        from core.improve import plan_improvement

        print(
            json.dumps(
                plan_improvement(json.loads(args.validation.read_text()), budget=args.budget)
            )
        )
        return 0

    project = load_project(args.project)
    if args.cmd == "doctor":
        from core.hardware import doctor

        print(json.dumps(doctor(project), indent=2))
        return 0
    if args.cmd == "demo":
        sample = json.loads((project.root / "seeds/starter.jsonl").read_text().splitlines()[0])
        print(
            json.dumps(
                {"mode": "labelled fixture, not live inference", "messages": sample["messages"]}
            )
        )
        return 0
    if args.cmd in {"quickstart", "run"}:
        from core.pipeline import run_pipeline

        return run_pipeline(project, args)
    if args.cmd == "import":
        from core.quality.imports import import_dataset

        print(
            json.dumps(
                import_dataset(
                    project,
                    args.source,
                    format=args.format,
                    input_column=args.input_column,
                    output_column=args.output_column,
                    preview=args.preview,
                    split=args.split,
                ),
                indent=2,
            )
        )
        return 0
    if args.cmd == "export":
        fuse_and_quantize(
            project,
            args.run,
            formats=args.formats,
            llama_cpp_dir=args.llama_cpp_dir,
            dry_run=args.dry_run,
        )
        return 0
    if args.cmd == "generate":
        cats = (
            [c.strip() for c in args.categories.split(",") if c.strip()]
            if args.categories
            else None
        )
        generate_dataset(
            project, count=args.count, seed=args.seed, workers=args.workers, categories=cats
        )
    elif args.cmd == "filter":
        filter_and_split(project, seed=args.seed)
    elif args.cmd == "train":
        if args.backend == "peft":
            from core.train.backends import build_command

            model = project.models.get(args.model, {}).get("base_model", args.model)
            if not args.dry_run and not args.output_dir:
                raise SystemExit("PEFT training requires --output-dir")
            command = build_command(
                model,
                project.data_dir / "processed",
                args.output_dir or project.runs_dir / "peft",
                json.loads(args.options.read_text()) if args.options else {},
            )
            if args.dry_run:
                print(json.dumps(command))
                return 0
            return subprocess.run(command, check=False).returncode
        run_lora_train(
            project,
            args.model,
            preset_override=args.preset,
            dry_run=args.dry_run,
            resume_from=args.resume_from,
            patience=args.patience,
        )
    elif args.cmd == "fuse":
        fuse_and_quantize(project, args.run, dry_run=args.dry_run)
    elif args.cmd == "eval":
        res = run_eval(project, args.run, gateway_model=args.gateway_model)
        return 0 if res.get("passed") else 1
    elif args.cmd == "publish":
        publish_model(project, args.run, repo_id_override=args.repo_id)
    elif args.cmd == "dashboard":
        if args.live:
            from core.registry.server import main as serve

            serve(["--project", project.name, "--port", str(args.port)])
            return 0
        out = generate_dashboard(project)
        print(f"[dashboard] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
