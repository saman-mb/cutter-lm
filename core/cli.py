from __future__ import annotations

import argparse
import shutil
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
    parser = argparse.ArgumentParser(prog="mlx-forge", description="Apple Silicon MLX fine-tuning monorepo CLI")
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

    p_evl = sub.add_parser("eval", help="Serve fused model and run project eval harness")
    p_evl.add_argument("--project", required=True)
    p_evl.add_argument("--run", default="latest")

    p_pub = sub.add_parser("publish", help="Upload fused model to Hugging Face Hub")
    p_pub.add_argument("--project", required=True)
    p_pub.add_argument("--run", default="latest")
    p_pub.add_argument("--repo-id", default=None)

    sub.add_parser("leaderboard", help="Regenerate registry/LEADERBOARD.md")

    p_dash = sub.add_parser("dashboard", help="Generate interactive HTML dashboard for a project")
    p_dash.add_argument("--project", required=True)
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

    project = load_project(args.project)
    if args.cmd == "generate":
        cats = [c.strip() for c in args.categories.split(",") if c.strip()] if args.categories else None
        generate_dataset(project, count=args.count, seed=args.seed, workers=args.workers, categories=cats)
    elif args.cmd == "filter":
        filter_and_split(project, seed=args.seed)
    elif args.cmd == "train":
        run_lora_train(project, args.model, preset_override=args.preset, dry_run=args.dry_run)
    elif args.cmd == "fuse":
        fuse_and_quantize(project, args.run, dry_run=args.dry_run)
    elif args.cmd == "eval":
        res = run_eval(project, args.run)
        return 0 if res.get("passed") else 1
    elif args.cmd == "publish":
        publish_model(project, args.run, repo_id_override=args.repo_id)
    elif args.cmd == "dashboard":
        out = generate_dashboard(project)
        print(f"[dashboard] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
