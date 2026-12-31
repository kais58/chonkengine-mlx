#!/usr/bin/env python3
"""Measure prefix reuse, latency and peak memory on a running server.

Simulates an agent run: each step re-sends the whole conversation plus a new
tool result, which is the pattern that stopped reusing tokens at 8,192.
Run it once per CHONKENGINE_MLX_PREFIX_LIMIT value against a server started
with a matching --ctx. Example (Mac Studio, 64 GiB):

    python scripts/measure_prefix_reuse.py --base-url http://127.0.0.1:8002 \
        --server-pid $(pgrep -f chonkengine-serve | head -1) --steps 14 --step-tokens 3000
"""
import argparse
import ctypes
import errno
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request


if sys.platform == "darwin":
    _RUSAGE_INFO_V0 = 0
    _LIBC = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
    _LIBC.proc_listchildpids.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    _LIBC.proc_listchildpids.restype = ctypes.c_int
    _LIBC.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    _LIBC.proc_pid_rusage.restype = ctypes.c_int

    class _RusageInfoV0(ctypes.Structure):
        _fields_ = [
            ("ri_uuid", ctypes.c_uint8 * 16),
            ("ri_user_time", ctypes.c_uint64),
            ("ri_system_time", ctypes.c_uint64),
            ("ri_pkg_idle_wkups", ctypes.c_uint64),
            ("ri_interrupt_wkups", ctypes.c_uint64),
            ("ri_pageins", ctypes.c_uint64),
            ("ri_wired_size", ctypes.c_uint64),
            ("ri_resident_size", ctypes.c_uint64),
            ("ri_phys_footprint", ctypes.c_uint64),
            ("ri_proc_start_abstime", ctypes.c_uint64),
            ("ri_proc_exit_abstime", ctypes.c_uint64),
        ]

    def _child_pids(ppid):
        # proc_listchildpids returns the count written (capped at cap), not bytes.
        cap = 32
        while True:
            buf = (ctypes.c_int * cap)()
            count = _LIBC.proc_listchildpids(ppid, buf, ctypes.sizeof(buf))
            if count < 0:
                return []
            if count < cap:
                return [buf[i] for i in range(count) if buf[i] > 0]
            cap *= 2

    def _phys_footprint_bytes(pid, *, required=False):
        info = _RusageInfoV0()
        ctypes.set_errno(0)
        if _LIBC.proc_pid_rusage(pid, _RUSAGE_INFO_V0, ctypes.byref(info)) != 0:
            err = ctypes.get_errno()
            if not required and err == errno.ESRCH:
                return 0
            raise OSError(err, os.strerror(err), f"pid {pid}")
        return info.ri_phys_footprint

    def footprint_gib(pid, *, required=False):
        """Physical footprint of the server and its worker tree, in GiB.

        ps RSS omits GPU-only Metal allocations and compressed pages on macOS;
        ri_phys_footprint charges Metal buffers without double-counting shared pages.
        """
        total = _phys_footprint_bytes(pid, required=required)
        seen = {pid, os.getpid()}
        queue = [pid]
        while queue:
            for child in _child_pids(queue.pop()):
                if child not in seen:
                    seen.add(child)
                    queue.append(child)
                    total += _phys_footprint_bytes(child)
        return total / (1024 ** 3)
else:
    def footprint_gib(pid, *, required=False):
        """Resident size of the server and its worker tree, in GiB."""
        out = subprocess.run(["ps", "-eo", "pid=,ppid=,rss="],
                             capture_output=True, text=True, check=True).stdout
        rss_kib = {}
        children = {}
        for line in out.splitlines():
            if not line.strip():
                continue
            p, pp, rss = (int(x) for x in line.split())
            rss_kib[p] = rss
            children.setdefault(pp, []).append(p)
        if pid not in rss_kib:
            if required:
                raise ProcessLookupError(errno.ESRCH, os.strerror(errno.ESRCH), f"pid {pid}")
            return 0.0
        total = rss_kib[pid]
        seen = {pid, os.getpid()}
        queue = [pid]
        while queue:
            for child in children.get(queue.pop(), ()):
                if child not in seen:
                    seen.add(child)
                    queue.append(child)
                    total += rss_kib.get(child, 0)
        return total / (1024 * 1024)


def served_model(base_url, timeout):
    """The server's own name for its model; /v1/models would list aliases too."""
    with urllib.request.urlopen(base_url + "/get_server_info", timeout=timeout) as resp:
        return json.load(resp)["served_model_name"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8002")
    ap.add_argument("--model", default="", help="model name to request (default: ask the server)")
    ap.add_argument("--server-pid", type=int, required=True)
    ap.add_argument("--steps", type=int, default=14)
    ap.add_argument("--step-tokens", type=int, default=3000, help="approximate new prompt tokens per step")
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--timeout", type=int, default=1200)
    args = ap.parse_args()

    peak = [footprint_gib(args.server_pid, required=True)]
    model = args.model or served_model(args.base_url, args.timeout)
    lock = threading.Lock()
    stop = threading.Event()

    def record_sample():
        gib = footprint_gib(args.server_pid)
        with lock:
            if gib > peak[0]:
                peak[0] = gib

    def sample():
        while not stop.wait(0.05):
            record_sample()

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    # ~0.75 words per token is rough; the server's prompt_tokens is what counts.
    messages = []
    rows = []
    try:
        for step in range(args.steps):
            filler = " ".join(f"step{step}-w{i}" for i in range(int(args.step_tokens / 3)))
            messages.append({"role": "user", "content": f"Tool result {step}: {filler}\nReply with OK."})
            body = {"model": model, "messages": messages, "max_tokens": args.max_tokens, "temperature": 0}
            req = urllib.request.Request(args.base_url + "/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            start = time.time()
            with urllib.request.urlopen(req, timeout=args.timeout) as resp:
                data = json.load(resp)
            seconds = time.time() - start
            record_sample()
            with lock:
                step_peak = round(peak[0], 2)
            usage = data["usage"]
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            messages.append(data["choices"][0]["message"] | {"role": "assistant"})
            rows.append(dict(step=step, prompt=usage["prompt_tokens"], reused=cached, seconds=round(seconds, 2),
                             peak_gib=step_peak))
            print(json.dumps(rows[-1]), flush=True)
    finally:
        stop.set()
        sampler.join(timeout=1)
    with lock:
        final_peak = round(peak[0], 2)
    print(json.dumps(dict(summary=dict(
        max_reused=max(r["reused"] for r in rows),
        max_step_seconds=max(r["seconds"] for r in rows),
        peak_gib=final_peak))))


if __name__ == "__main__":
    main()
