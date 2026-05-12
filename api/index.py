from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler


class handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        payload = {
            "name": "Mini Optimizer",
            "status": "ok",
            "endpoints": {
                "health": "/health",
                "optimize": "/optimize",
            },
            "usage": {
                "method": "POST",
                "path": "/optimize",
                "json_body": {
                    "trades": [
                        {
                            "trade_id": 1,
                            "entry_time": "2024-01-01T09:30:00Z",
                            "exit_time": "2024-01-01T10:00:00Z",
                            "pnl": 10.0,
                            "mae": 2.0,
                            "mfe": 15.0,
                        }
                    ],
                    "stop_losses": [5.0],
                    "take_profits": [12.0],
                    "top_n": 5,
                },
            },
        }
        _write_json(self, 200, payload)

    def do_POST(self) -> None:
        _write_json(self, 405, {"error": "Method not allowed"})


def _write_json(request: BaseHTTPRequestHandler, status_code: int, payload: dict) -> None:
    body = json.dumps(payload).encode("utf-8")
    request.send_response(status_code)
    request.send_header("Content-Type", "application/json")
    request.send_header("Content-Length", str(len(body)))
    request.end_headers()
    request.wfile.write(body)
