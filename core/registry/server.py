"""Live HTTP server for the shared cutter-lm experiment dashboard.

Serves the same nautical template used by the static generator
(``core.registry.dashboard``) with a live payload refreshed from disk. Binds
to loopback by default and only serves projects that exist under
``<repo_root>/projects``.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from core.config import REPO_ROOT, ProjectConfig, load_project
from core.registry.dashboard import (
    build_payload,
    collect_host_stats,
    encode_payload,
    load_dashboard_template,
)


def _list_projects(repo_root: Path) -> list[str]:
    proj_dir = repo_root / "projects"
    if not proj_dir.exists():
        return []
    projects = {p.name for p in proj_dir.iterdir() if p.is_dir() and not p.name.startswith("_") and (p / "project.yaml").exists()}
    if "example" in projects:
        projects.add("example-quickstart")
    return sorted(projects)


def _build_live_payload(repo_root: Path, project_name: str, projects: list[str]) -> dict[str, Any]:
    """Assemble the live payload; unknown or broken projects degrade honestly."""
    try:
        project: ProjectConfig = load_project(project_name, repo_root=repo_root)
        return build_payload(
            project, projects=projects, mode="live", host_stats=collect_host_stats()
        )
    except FileNotFoundError:
        generated_at = datetime.now(UTC).isoformat(timespec="seconds")
        return {
            "mode": "live",
            "project": project_name,
            "projects": projects,
            "generated_at": generated_at,
            "runs": [],
            "dataset": {
                "available": False,
                "quality": None,
                "quality_error": None,
                "quality_path": None,
                "train_path": None,
                "train_preview": None,
            },
            "host": collect_host_stats(),
            "provenance": {
                "generated_at": generated_at,
                "mode": "live",
                "project": project_name,
                "runs_dir": None,
                "data_dir": None,
                "generator": "cutter-lm core.registry.server",
            },
        }


def _live_html(repo_root: Path, default_project: str) -> str:
    payload = _build_live_payload(repo_root, default_project, _list_projects(repo_root))
    return load_dashboard_template().replace("__PAYLOAD_JSON__", encode_payload(payload))


def create_handler(repo_root: Path, default_project: str) -> type[BaseHTTPRequestHandler]:
    class DashboardHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/healthz":
                self._send_json({"ok": True})
                return
            if parsed.path == "/api/runs":
                qs = parse_qs(parsed.query)
                proj_name = (qs.get("project") or [default_project])[0]
                projects = _list_projects(repo_root)
                if proj_name not in projects:
                    self.send_error(404, f"Unknown project '{proj_name}'")
                    return
                payload = _build_live_payload(repo_root, proj_name, projects)
                self._send_json(payload)
                return
            if parsed.path == "/api/host":
                self._send_json({"host": collect_host_stats()})
                return
            if parsed.path == "/":
                body = _live_html(repo_root, default_project).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_error(404)

        def _send_json(self, obj: dict[str, Any]) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return DashboardHandler


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Live dashboard server for cutter-lm")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (loopback by default)")
    parser.add_argument("--port", type=int, default=8095)
    parser.add_argument("--project", default="example")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    server = ThreadingHTTPServer((args.host, args.port), create_handler(REPO_ROOT, args.project))
    print(f"[dashboard-server] listening on http://{args.host}:{args.port} (project={args.project})")
    server.serve_forever()


if __name__ == "__main__":
    main()