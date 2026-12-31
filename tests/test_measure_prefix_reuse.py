"""Regression tests for scripts/measure_prefix_reuse.py.

Runs without MLX, against a stand-in that applies the server's rules for the model field
and, on macOS, a worker child holding a GPU-only Metal buffer that ps RSS omits.
"""
import contextlib
import json
import os
import signal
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
METAL_MIB = 384

# Private GPU storage filled by a blit command never faults into the CPU page table,
# matching quantized weights and KV caches that ps RSS omits on Apple Silicon.
_METAL_WORKER = """
import ctypes, os, sys

mib = int(sys.argv[1])
if mib > 0:
    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
    metal.MTLCreateSystemDefaultDevice.argtypes = []
    msg0 = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
    msg_buf = ctypes.CFUNCTYPE(
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong
    )(("objc_msgSend", objc))

    class NSRange(ctypes.Structure):
        _fields_ = [("location", ctypes.c_ulong), ("length", ctypes.c_ulong)]

    msg_fill = ctypes.CFUNCTYPE(
        None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, NSRange, ctypes.c_uint8
    )(("objc_msgSend", objc))

    dev = metal.MTLCreateSystemDefaultDevice()
    if not dev:
        print("NO_METAL", flush=True)
        sys.exit(0)
    size = mib << 20
    storage_private = 2 << 4
    buf = msg_buf(dev, objc.sel_registerName(b"newBufferWithLength:options:"), size, storage_private)
    if not buf:
        raise RuntimeError("newBufferWithLength failed")
    queue = msg0(dev, objc.sel_registerName(b"newCommandQueue"))
    cmd = msg0(queue, objc.sel_registerName(b"commandBuffer"))
    blit = msg0(cmd, objc.sel_registerName(b"blitCommandEncoder"))
    msg_fill(blit, objc.sel_registerName(b"fillBuffer:range:value:"), buf, NSRange(0, size), 0x5A)
    msg0(blit, objc.sel_registerName(b"endEncoding"))
    msg0(cmd, objc.sel_registerName(b"commit"))
    msg0(cmd, objc.sel_registerName(b"waitUntilCompleted"))

print(f"READY {os.getpid()}", flush=True)
sys.stdin.read()
"""

# Mirrors chonkengine-serve spawning its Python MLX worker child: --server-pid points at
# the parent server process while Metal buffers live in the child process.
_SERVER_TREE = """
import subprocess, sys

worker_code, mib = sys.argv[1], sys.argv[2]
worker = subprocess.Popen(
    [sys.executable, "-c", worker_code, mib],
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
)
try:
    line = worker.stdout.readline().strip()
    print(line, flush=True)
    if line.startswith("READY "):
        sys.stdin.read()
finally:
    worker.stdin.close()
    worker.stdout.close()
    try:
        worker.wait(timeout=5)
    except subprocess.TimeoutExpired:
        worker.kill()
        worker.wait()
"""


@contextlib.contextmanager
def server_process_tree(metal_mib):
    proc = subprocess.Popen(
        [sys.executable, "-c", _SERVER_TREE, _METAL_WORKER, str(metal_mib)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    worker_pid = None
    try:
        line = proc.stdout.readline().strip()
        if line == "NO_METAL":
            yield None
            return
        if not line.startswith("READY "):
            err = proc.stderr.read()
            raise RuntimeError(f"worker tree failed to start: {line!r} {err}")
        worker_pid = int(line.split()[1])
        yield proc.pid
    finally:
        proc.stdin.close()
        proc.stdout.close()
        proc.stderr.close()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        if worker_pid is not None:
            with contextlib.suppress(ProcessLookupError):
                os.kill(worker_pid, signal.SIGKILL)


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
    def measure(self, *extra, server_pid=None):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.models = []
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            run = subprocess.run(
                [sys.executable, SCRIPT, "--base-url", f"http://127.0.0.1:{server.server_port}",
                 "--server-pid", str(os.getpid() if server_pid is None else server_pid),
                 "--steps", "2", "--step-tokens", "30", *extra],
                capture_output=True, text=True, timeout=30)
        finally:
            server.shutdown()
            server.server_close()
        self.assertEqual(run.returncode, 0, run.stderr)
        rows = [json.loads(line) for line in run.stdout.splitlines()]
        self.assertEqual([row["step"] for row in rows[:-1]], [0, 1])
        self.assertIn("summary", rows[-1])
        return server.models, rows

    def test_usage_example_without_model_asks_the_server(self):
        models, _ = self.measure()
        self.assertEqual(models, [SERVED, SERVED])

    def test_model_option_is_sent_as_given(self):
        models, _ = self.measure("--model", ALIAS)
        self.assertEqual(models, [ALIAS, ALIAS])

    @unittest.skipUnless(sys.platform == "darwin", "Metal physical footprint is macOS-only")
    def test_peak_gib_includes_worker_metal_graphics_memory(self):
        with server_process_tree(0) as idle_pid:
            _, idle_rows = self.measure(server_pid=idle_pid)
        with server_process_tree(METAL_MIB) as metal_pid:
            if metal_pid is None:
                self.skipTest("Metal device unavailable")
            _, metal_rows = self.measure(server_pid=metal_pid)

        idle_peak = idle_rows[-1]["summary"]["peak_gib"]
        metal_peak = metal_rows[-1]["summary"]["peak_gib"]
        # Allow up to 0.02 GiB for independent two-decimal rounding of the two readings.
        expected_gain = round(METAL_MIB / 1024 - 0.02, 2)
        self.assertGreaterEqual(round(metal_peak - idle_peak, 2), expected_gain)
        for row in metal_rows[:-1]:
            self.assertGreaterEqual(round(row["peak_gib"] - idle_peak, 2), expected_gain)


if __name__ == "__main__":
    unittest.main()
