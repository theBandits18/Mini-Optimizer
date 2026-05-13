from __future__ import annotations

import json
from pathlib import Path
from http.server import BaseHTTPRequestHandler

import pandas as pd

from optimizer import optimize


INDEX_HTML = Path(__file__).resolve().parent.parent / "index.html"


class handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        path = _normalized_path(self.path)

        if path in {"/", "/api", "/api/index"}:
            _write_html(self, 200, INDEX_HTML.read_text(encoding="utf-8"))
            return

        if path in {"/health", "/api/health"}:
            _write_json(self, 200, {"status": "ok"})
            return

        if path in {"/optimize", "/api/optimize"}:
            _write_json(self, 405, {"error": "Method not allowed"})
            return

        _write_json(self, 404, {"error": "Not found"})

    def do_POST(self) -> None:
        path = _normalized_path(self.path)
        if path not in {"/optimize", "/api/optimize"}:
            if path in {"/", "/api", "/api/index", "/health", "/api/health"}:
                _write_json(self, 405, {"error": "Method not allowed"})
                return
            _write_json(self, 404, {"error": "Not found"})
            return

        content_length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(content_length)

        try:
            payload = json.loads(raw_body.decode("utf-8") if raw_body else "{}")
        except json.JSONDecodeError:
            _write_json(self, 400, {"error": "Request body must be valid JSON"})
            return

        try:
            trades = payload["trades"]
            stop_losses = payload["stop_losses"]
            take_profits = payload["take_profits"]
            top_n = int(payload.get("top_n", 5))
            trades_df = pd.DataFrame(trades)
            results = optimize(
                trades_df=trades_df,
                stop_losses=[float(value) for value in stop_losses],
                take_profits=[float(value) for value in take_profits],
                top_n=top_n,
            )
        except KeyError as error:
            _write_json(self, 400, {"error": f"Missing required field: {error.args[0]}"})
            return
        except (TypeError, ValueError) as error:
            _write_json(self, 400, {"error": str(error)})
            return

        _write_json(self, 200, {"results": results, "count": len(results)})


def _normalized_path(path: str) -> str:
    cleaned = path.split("?", 1)[0].rstrip("/")
    return cleaned or "/"


def _write_json(request: BaseHTTPRequestHandler, status_code: int, payload: dict) -> None:
    body = json.dumps(payload).encode("utf-8")
    request.send_response(status_code)
    request.send_header("Content-Type", "application/json")
    request.send_header("Content-Length", str(len(body)))
    request.end_headers()
    request.wfile.write(body)


def _write_html(request: BaseHTTPRequestHandler, status_code: int, html: str) -> None:
    body = html.encode("utf-8")
    request.send_response(status_code)
    request.send_header("Content-Type", "text/html; charset=utf-8")
    request.send_header("Content-Length", str(len(body)))
    request.end_headers()
    request.wfile.write(body)
