from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler

import pandas as pd

from optimizer import optimize


class handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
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
            top_n = payload.get("top_n", 5)
        except KeyError as error:
            _write_json(self, 400, {"error": f"Missing required field: {error.args[0]}"})
            return

        try:
            top_n = int(top_n)
            trades_df = pd.DataFrame(trades)
            results = optimize(
                trades_df=trades_df,
                stop_losses=[float(value) for value in stop_losses],
                take_profits=[float(value) for value in take_profits],
                top_n=top_n,
            )
        except (TypeError, ValueError) as error:
            _write_json(self, 400, {"error": str(error)})
            return

        _write_json(self, 200, {"results": results, "count": len(results)})

    def do_GET(self) -> None:
        _write_json(self, 405, {"error": "Method not allowed"})


def _write_json(request: BaseHTTPRequestHandler, status_code: int, payload: dict) -> None:
    body = json.dumps(payload).encode("utf-8")
    request.send_response(status_code)
    request.send_header("Content-Type", "application/json")
    request.send_header("Content-Length", str(len(body)))
    request.end_headers()
    request.wfile.write(body)
