"""Local HTTP smoke tests for health and prediction routes."""

import http.client
import json
import threading
from http.server import ThreadingHTTPServer

from vertex_poc.server import make_handler
from vertex_poc.service import PredictionService


class FakeEstimator:
    def predict(self, frame):
        return frame["score"].to_numpy(dtype=int) + 1


def test_health_and_predict_endpoints() -> None:
    service = PredictionService(
        {"estimator": FakeEstimator(), "feature_columns": ("score",), "task": "regression", "target": "value"}
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(service))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        client.request("GET", "/health")
        health = client.getresponse()
        assert health.status == 200
        assert json.loads(health.read()) == {"status": "ready"}

        client.request(
            "POST",
            "/predict",
            body=json.dumps({"instances": [{"score": 4}, {"score": 8}]}),
            headers={"Content-Type": "application/json"},
        )
        prediction = client.getresponse()
        assert prediction.status == 200
        assert json.loads(prediction.read()) == {"predictions": [5, 9]}
        client.close()
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
