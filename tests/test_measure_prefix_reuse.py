"""Regression: the usage example in scripts/measure_prefix_reuse.py leaves --model
out, and the server answered its first request with 400 missing required field: model.

Runs without MLX, against a stand-in that applies the server's rules for the model field.
"""
import json
import os
import subprocess
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "measure_prefix_reuse.py"
# Set with --model-id and --model-alias; not the server's default name, which a
# script could otherwise pass by guessing.
SERVED, ALIAS = "mistral-5-nano-q4", "legacy"


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/get_server_info":
            self.reply(200, {"served_model_name": SERVED})
        elif self.path == "/v1/models":
            self.reply(200, {"object": "list", "data": [
                {"id": SERVED, "object": "model"},
                {"id": ALIAS, "object": "model", "parent": SERVED}]})
        else:
            self.reply(404, {"error": {"message": "not found"}})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        model = body.get("model")
        self.server.models.append(model)
        if not model:
            self.reply(400, {"error": {"message": "missing required field: model"}})
        elif model not in (SERVED, ALIAS):
            self.reply(404, {"error": {"message": "unknown model"}})
        else:
            self.reply(200, {
                "choices": [{"message": {"role": "assistant", "content": "OK"}}],
                "usage": {"prompt_tokens": 40 * len(body["messages"]),
                          "prompt_tokens_details": {"cached_tokens": 0}}})

    def log_message(self, *args):
        pass


class TestMeasurePrefixReuse(unittest.TestCase):
    def measure(self, *extra):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.models = []
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            # The usage example's options, with fewer and shorter steps.
            run = subprocess.run(
                [sys.executable, SCRIPT, "--base-url", f"http://127.0.0.1:{server.server_port}",
                 "--server-pid", str(os.getpid()), "--steps", "2", "--step-tokens", "30", *extra],
                capture_output=True, text=True, timeout=30)
        finally:
            server.shutdown()
            server.server_close()
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(len(run.stdout.splitlines()), 3)  # two steps and the summary
        return server.models

    def test_usage_example_without_model_asks_the_server(self):
        self.assertEqual(self.measure(), [SERVED, SERVED])

    def test_model_option_is_sent_as_given(self):
        self.assertEqual(self.measure("--model", ALIAS), [ALIAS, ALIAS])


if __name__ == "__main__":
    unittest.main()
