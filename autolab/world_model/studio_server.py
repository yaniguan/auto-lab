"""Lightweight local HTTP server for the Auto-Lab Sim-to-Real Protocol Studio.

Serves the static Studio HTML and provides a zero-dependency REST API backed by
SQLite + append-only JSONL (`RolloutLedger`), pre-execution Critic evaluation,
`labbench-posttrain` JSONL export, wet-lab outcome backfill, and brain context.

Usage:
    python -m autolab.world_model.studio_server --port 8765 --data-dir .autolab_ledger
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from autolab.world_model.critic import evaluate_protocol_critic, run_critic_loop
from autolab.world_model.flywheel import (
    build_brain_context,
    export_posttrain_preferences,
    fit_wetlab_residual_calibrator,
    records_to_jsonl,
)
from autolab.world_model.ledger import RolloutLedger


def _default_studio_html_path() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    site_path = repo_root / "site" / "sim" / "index.html"
    if site_path.exists():
        return site_path
    return repo_root / "docs" / "sim_studio" / "index.html"


class StudioHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying a shared RolloutLedger and Studio HTML path."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        ledger: RolloutLedger,
        studio_html_path: Path,
    ) -> None:
        self.ledger = ledger
        self.studio_html_path = studio_html_path
        super().__init__(server_address, StudioRequestHandler)


class StudioRequestHandler(BaseHTTPRequestHandler):
    """REST and static-HTML request handler for the local Studio server."""

    server: StudioHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep stdout/stderr quiet during unit/integration tests unless overridden
        return

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PATCH, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _send_json(self, status: int, payload: Any) -> None:
        raw = json.dumps(payload, ensure_ascii=True).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_bytes(
        self,
        status: int,
        data: bytes,
        content_type: str,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Request body must be a JSON object.")
        return data

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_cors_headers()
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors_headers()
            self.end_headers()
            return

        if path in ("/", "/index.html"):
            html_path = self.server.studio_html_path
            if not html_path.exists():
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error": f"Studio HTML not found at {html_path}"},
                )
                return
            self._send_bytes(
                HTTPStatus.OK,
                html_path.read_bytes(),
                "text/html; charset=utf-8",
            )
            return

        if path == "/api/health":
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "rollout_count": self.server.ledger.count(),
                    "db_path": str(self.server.ledger.db_path),
                    "jsonl_path": str(self.server.ledger.jsonl_path),
                },
            )
            return

        if path == "/api/rollouts":
            proto_id = qs.get("protocol_id", [None])[0]
            limit = int(qs.get("limit", ["100"])[0])
            recs = self.server.ledger.list_rollouts(protocol_id=proto_id, limit=limit)
            self._send_json(
                HTTPStatus.OK,
                {"count": len(recs), "rollouts": [r.to_dict() for r in recs]},
            )
            return

        if path.startswith("/api/rollouts/"):
            run_id = path.removeprefix("/api/rollouts/").strip("/")
            if "/" not in run_id and run_id:
                rec = self.server.ledger.get_rollout(run_id)
                if rec is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown run_id: {run_id}"})
                    return
                self._send_json(HTTPStatus.OK, rec.to_dict())
                return

        if path == "/api/export/posttrain-jsonl":
            proto_id = qs.get("protocol_id", [None])[0]
            recs = self.server.ledger.list_rollouts(protocol_id=proto_id, limit=5000)
            items = export_posttrain_preferences(recs)
            jsonl_text = records_to_jsonl(items)
            self._send_bytes(
                HTTPStatus.OK,
                jsonl_text.encode("utf-8"),
                "application/x-ndjson; charset=utf-8",
                extra_headers={
                    "Content-Disposition": 'attachment; filename="labbench_posttrain_export.jsonl"'
                },
            )
            return

        if path == "/api/brain/context":
            proto_id = qs.get("protocol_id", [None])[0]
            limit = int(qs.get("limit", ["20"])[0])
            ctx = build_brain_context(self.server.ledger, protocol_id=proto_id, limit=limit)
            self._send_json(HTTPStatus.OK, ctx)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON payload: {exc}"})
            return

        if path == "/api/rollouts":
            proto_json = body.get("protocol_json")
            if not isinstance(proto_json, dict):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing object field 'protocol_json'."})
                return
            rec = self.server.ledger.append_rollout(
                protocol_id=str(body.get("protocol_id") or proto_json.get("protocol_id") or "custom/protocol"),
                protocol_name=str(body.get("protocol_name") or proto_json.get("title") or "Protocol"),
                protocol_json=proto_json,
                sim_metrics=dict(body.get("sim_metrics") or {}),
                world_model_metrics=dict(body.get("world_model_metrics") or {}),
                critic_verdict=dict(body.get("critic_verdict") or {}),
                parent_run_id=body.get("parent_run_id"),
                diff_from_parent=body.get("diff_from_parent"),
                source=str(body.get("source") or "studio_ui"),
                real_outcome=body.get("real_outcome"),
                run_id=body.get("run_id"),
            )
            self._send_json(HTTPStatus.CREATED, rec.to_dict())
            return

        if path == "/api/critic/evaluate":
            proto = body.get("protocol") or body.get("protocol_json")
            if not isinstance(proto, dict):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing object field 'protocol'."})
                return
            run_loop = bool(body.get("run_loop", False))
            max_iters = int(body.get("max_iters", 5))
            log_to_ledger = bool(body.get("log_to_ledger", False))
            ledger_arg = self.server.ledger if log_to_ledger else None

            if run_loop:
                loop_res = run_critic_loop(proto, max_iters=max_iters, ledger=ledger_arg)
                self._send_json(HTTPStatus.OK, loop_res.to_dict())
                return

            report = evaluate_protocol_critic(proto)
            logged_id = None
            if ledger_arg is not None:
                rec = ledger_arg.append_rollout(
                    protocol_id=str(proto.get("protocol_id") or "custom/protocol"),
                    protocol_name=str(proto.get("title") or "Protocol"),
                    protocol_json=proto,
                    sim_metrics=report.metrics,
                    world_model_metrics=report.world_model_gate,
                    critic_verdict={
                        "passed": report.passed,
                        "gate_decision": report.gate_decision,
                        "violations": report.violations,
                        "bottlenecks": report.bottlenecks,
                        "formal_verification": report.formal_verification,
                    },
                    parent_run_id=body.get("parent_run_id"),
                    source="api",
                )
                logged_id = rec.run_id
            self._send_json(
                HTTPStatus.OK,
                {"report": report.to_dict(), "run_id": logged_id},
            )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})

    def do_PATCH(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        if path.startswith("/api/rollouts/") and path.endswith("/real-outcome"):
            run_id = path.removeprefix("/api/rollouts/").removesuffix("/real-outcome").strip("/")
            try:
                body = self._read_json_body()
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON payload: {exc}"})
                return
            outcome = body.get("real_outcome", body)
            if not isinstance(outcome, dict):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "real_outcome must be a JSON object."})
                return
            try:
                updated = self.server.ledger.backfill_real_outcome(run_id, outcome)
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                return
            all_recs = self.server.ledger.list_rollouts(limit=5000)
            cal = fit_wetlab_residual_calibrator(all_recs)
            self._send_json(
                HTTPStatus.OK,
                {
                    "record": updated.to_dict(),
                    "calibration": cal.to_dict(),
                },
            )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})


def create_studio_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    data_dir: str | Path = ".autolab_ledger",
    studio_html_path: str | Path | None = None,
) -> StudioHTTPServer:
    """Instantiate a configured StudioHTTPServer ready for serve_forever()."""
    ledger = RolloutLedger(data_dir)
    html_path = Path(studio_html_path) if studio_html_path is not None else _default_studio_html_path()
    return StudioHTTPServer((host, int(port)), ledger, html_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Auto-Lab Sim-to-Real Studio local server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--data-dir", default=".autolab_ledger", help="Directory for SQLite + JSONL ledger")
    parser.add_argument("--studio-html", default=None, help="Optional override path to Studio index.html")
    args = parser.parse_args(argv)

    srv = create_studio_server(
        host=args.host,
        port=args.port,
        data_dir=args.data_dir,
        studio_html_path=args.studio_html,
    )
    print(
        f"Auto-Lab Sim Studio server listening on http://{args.host}:{srv.server_port} "
        f"(ledger: {srv.ledger.data_dir})"
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
