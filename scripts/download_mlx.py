#!/usr/bin/env python3
"""Fetch and verify the pinned oQ3e MLX weights and the official Tekken v15 tokenizer."""

import argparse
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODEL = "mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ3e-mtp"
REVISION = "f5391b326877e7b399250bf833d3970eb7352d98"
TOKENIZER = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
MISTRAL_REVISION = "001e8a39c5a0559a4da5683056bcc5547f0a2a18"


def verify(path, item):
    if path.stat().st_size != item["size"]:
        raise ValueError(f"Incorrect size: {path}")
    with path.open("rb") as src:
        if "lfs" in item:
            expected = item["lfs"]["oid"]
            actual = hashlib.file_digest(src, "sha256").hexdigest()
        else:
            expected = item["oid"]
            h = hashlib.sha1(f"blob {item['size']}\0".encode())
            h.update(src.read())
            actual = h.hexdigest()
    if actual != expected:
        raise ValueError(f"Checksum mismatch: {path}. Move the file aside before retrying.")


def fetch(dest, repo, rev, item):
    name = item["path"]
    if Path(name).name != name or name.startswith("."):
        raise ValueError("Unexpected checkpoint filename")
    path = dest / name
    if path.exists():
        verify(path, item)
    else:
        tmp = dest / (name + ".partial")
        for attempt in range(12):
            if tmp.exists() and tmp.stat().st_size >= item["size"]:
                break
            if attempt:
                time.sleep(min(attempt * 2, 15))
            # Resume from the on-disk offset on every retry. Internal curl
            # retries can truncate the whole partial shard after a timeout.
            url = f"https://huggingface.co/{repo}/resolve/{rev}/{name}"
            proc = subprocess.run(["curl", "-fsSL", "--connect-timeout", "15",
                                   "--speed-limit", "65536", "--speed-time", "45",
                                   "-C", "-", "-o", str(tmp), url])
            if proc.returncode == 0:
                break
        verify(tmp, item)
        os.replace(tmp, path)
    print(f"Verified {name} ({item['size']:,} bytes)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    jobs = []
    for repo, rev in [(MODEL, REVISION), (TOKENIZER, MISTRAL_REVISION)]:
        data = subprocess.check_output(["curl", "-fsSL", "--retry", "3",
            f"https://huggingface.co/api/models/{repo}/tree/{rev}"])
        for item in json.loads(data):
            if item["type"] != "file" or item["path"].startswith("."):
                continue
            if repo == TOKENIZER and item["path"] != "tekken.json":
                continue
            jobs.append((repo, rev, item))
    names = {job[2]["path"] for job in jobs}
    if "tekken.json" not in names or sum(n.endswith(".safetensors") for n in names) != 10:
        raise ValueError("Incomplete file list from Hugging Face")
    jobs.sort(key=lambda job: job[2]["size"])
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(fetch, args.destination, *job) for job in jobs]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
