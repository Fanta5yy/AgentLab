"""Restricted model API relay for solve containers without public egress.

The relay has no benchmark data or workspace mounts. It accepts only model
inference POSTs for the frozen model and injects credentials on the host side.
It is not a general HTTP proxy and never follows upstream redirects.
"""

from __future__ import annotations

import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import socket
import time


def allowed_request(path: str, payload: dict, provider: str, model: str) -> bool:
    endpoint = "/v1/chat/completions" if provider == "deepseek" else "/v1/responses"
    return path == endpoint and payload.get("model") == model


def connect_before_request(connection, *, attempts: int = 6) -> None:
    """Retry DNS only before sending any HTTP request, never model inference."""
    for index in range(attempts):
        try:
            connection.connect()
            return
        except socket.gaierror:
            connection.close()
            if index + 1 == attempts:
                raise
            time.sleep(min(0.1 * 2 ** index, 1))


class Relay(BaseHTTPRequestHandler):
    def log_message(self, *_args) -> None:
        pass  # Never log request bodies or credentials.

    def do_GET(self) -> None:
        self.send_response(200 if self.path == "/health" else 403)
        self.end_headers()

    def do_POST(self) -> None:
        provider, model = os.environ["RELAY_PROVIDER"], os.environ["RELAY_MODEL"]
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 16 * 1024 * 1024:
                raise ValueError("invalid body size")
            body = self.rfile.read(length)
            payload = json.loads(body)
            if not isinstance(payload, dict) or not allowed_request(self.path, payload, provider, model):
                raise ValueError("endpoint or model denied")
        except (ValueError, TypeError):
            self.send_error(403)
            return
        host = "api.deepseek.com" if provider == "deepseek" else "api.openai.com"
        path = "/chat/completions" if provider == "deepseek" else "/v1/responses"
        connection = http.client.HTTPSConnection(host, timeout=180)
        upstream_request_started = False
        try:
            connect_before_request(connection)
            upstream_request_started = True
            connection.request("POST", path, body=body, headers={
                "Authorization": "Bearer " + os.environ["RELAY_API_KEY"],
                "Content-Type": "application/json",
            })
            response = connection.getresponse()
            self.send_response(response.status)
            self.send_header("Content-Type", response.getheader("Content-Type", "application/json"))
            self.end_headers()
            print(json.dumps({"event": "response", "requested_model": model, "status": response.status}), flush=True)
            pending, recorded = b"", False
            while chunk := response.read1(65536):
                self.wfile.write(chunk)
                self.wfile.flush()
                if not recorded:
                    pending += chunk
                    # Log only the serving model identifier, never solution text.
                    for line in pending.splitlines():
                        candidate = line[6:] if line.startswith(b"data: ") else line
                        try:
                            serving = json.loads(candidate).get("model")
                        except (ValueError, AttributeError):
                            continue
                        if serving:
                            print(json.dumps({"event": "serving_model", "model": serving}), flush=True)
                            recorded = True
                            break
                    if len(pending) > 1024 * 1024:
                        recorded = True
        except (OSError, http.client.HTTPException) as exc:
            print(json.dumps({"event": "relay_error", "type": type(exc).__name__,
                              "upstream_request_started": upstream_request_started}), flush=True)
            if not upstream_request_started:
                self.send_error(503)
        finally:
            connection.close()


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 8080), Relay).serve_forever()
