"""Minimal HTTP server that follows Vertex AI custom prediction routes."""

from __future__ import annotations

import json
import logging
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from vertex_poc.service import PredictionService

logger = logging.getLogger(__name__)
MAX_REQUEST_BYTES = 1_500_000


def make_handler(
    service: PredictionService,
    *,
    predict_route: str = "/predict",
    health_route: str = "/health",
) -> type[BaseHTTPRequestHandler]:
    """Create a request handler for local tests and Vertex AI routes."""

    class PredictionHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path != health_route:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            self._send_json(HTTPStatus.OK, {"status": "ready"})

        def do_POST(self) -> None:
            if self.path != predict_route:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if size <= 0 or size > MAX_REQUEST_BYTES:
                    raise ValueError("request body must be between 1 byte and 1.5 MB")
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict) or "instances" not in body:
                    raise ValueError("request body must contain an instances array")
                predictions = service.predict_instances(body["instances"])
                self._send_json(HTTPStatus.OK, {"predictions": predictions})
            except (json.JSONDecodeError, UnicodeDecodeError, ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception:
                logger.exception("Prediction request failed")
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "prediction failed"})

        def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:
            logger.info("%s - %s", self.address_string(), format % args)

    return PredictionHandler


def main() -> None:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
    service = PredictionService.from_environment()
    port = int(os.getenv("AIP_HTTP_PORT", "8080"))
    server = ThreadingHTTPServer(
        ("0.0.0.0", port),
        make_handler(
            service,
            predict_route=os.getenv("AIP_PREDICT_ROUTE", "/predict"),
            health_route=os.getenv("AIP_HEALTH_ROUTE", "/health"),
        ),
    )
    logger.info("Prediction server listening on port %d", port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Stopping prediction server")
    finally:
        server.server_close()
