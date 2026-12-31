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
import json
import subprocess
import threading
import time
import urllib.request


def rss_gib(pid):
    """Resident size of the server and its worker children, in GiB (unified memory)."""
    pids = [str(pid)]
    out = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout.split()
    pids += out
    total = 0
    for p in pids:
        kb = subprocess.run(["ps", "-o", "rss=", "-p", p], capture_output=True, text=True).stdout.strip()
        total += int(kb or 0)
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
    model = args.model or served_model(args.base_url, args.timeout)

    peak = [0.0]
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            peak[0] = max(peak[0], rss_gib(args.server_pid))
            time.sleep(0.5)

    threading.Thread(target=sample, daemon=True).start()
    # ~0.75 words per token is rough; the server's prompt_tokens is what counts.
    messages = []
    rows = []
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
        usage = data["usage"]
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        messages.append(data["choices"][0]["message"] | {"role": "assistant"})
        rows.append(dict(step=step, prompt=usage["prompt_tokens"], reused=cached, seconds=round(seconds, 2),
                         peak_gib=round(peak[0], 2)))
        print(json.dumps(rows[-1]), flush=True)
    stop.set()
    print(json.dumps(dict(summary=dict(
        max_reused=max(r["reused"] for r in rows),
        max_step_seconds=max(r["seconds"] for r in rows),
        peak_gib=round(peak[0], 2)))))


if __name__ == "__main__":
    main()
