# Run ChonkEngine on Apple Silicon

The MLX preset builds the C++ CLI and HTTP server for macOS. Each process starts a
private Python worker on the same machine. MLX runs the model on Metal. C++ handles
Tekken tokenization, prompt formatting, image preprocessing, reasoning controls,
stop strings, JSON constraints, tool calls and streaming. The worker exchanges
MessagePack frames with the engine over a Unix socket pair and opens no TCP port.

## Install

Use a native arm64 terminal, Xcode Command Line Tools, Git, curl and Python 3.12.
Allow at least 55 GiB of free disk space. The oQ3e language weights occupy about
42 GiB of unified memory. Vision adds about 3 GiB. Allow additional room for macOS,
other applications, activations and the context cache. On a 64 GiB Mac, unload
other large models before starting the CLI or server. Each instance loads its own copy.

Run these commands from the checkout root.

```sh
scripts/setup_mlx.sh
source .venv/bin/activate
export MODEL="$PWD/models/NemoChonk-Nano-95B-A7B-Preview-oQ3e-mtp"
python scripts/download_mlx.py "$MODEL"
```

The setup script creates a local virtual environment and configures CMake with
its interpreter. Set `PYTHON` to the Python executable before first setup if needed.
Keep the checkout and virtual environment together. Reconfigure after moving them.

The downloader pins the [MLX checkpoint](https://huggingface.co/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ3e-mtp/tree/f5391b326877e7b399250bf833d3970eb7352d98)
and adds [Mistral's original tekken.json](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/001e8a39c5a0559a4da5683056bcc5547f0a2a18/tekken.json).
It checks sizes and SHA-256 hashes for LFS objects and Git blob IDs for other
files. Run it again to resume partial transfers or verify existing files.
The model comes with a [separate license](https://huggingface.co/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ3e-mtp/blob/f5391b326877e7b399250bf833d3970eb7352d98/LICENSE.md).

## Generate text

```sh
build-mlx/apps/chonkengine --model-dir "$MODEL" --greedy --no-thinking \
  --prompt 'What is the capital of France?' --max-new 32 --stats
```

## Serve locally

```sh
build-mlx/apps/chonkengine-serve --model-dir "$MODEL" --host 127.0.0.1 --port 8002
```

Use a second terminal to send a request.

```sh
curl -fsS http://127.0.0.1:8002/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mistral-5-nano","messages":[{"role":"user","content":"What is 29 times 31?"}],"temperature":0,"reasoning_effort":"low","max_tokens":256}'
```

For clients that still use an older model name, pass `--model-alias old-name`
to the server. Repeat the option for additional names. The server lists the
canonical model first in `/v1/models` and includes its ID as the `parent` of each
alias. All names share the same loaded weights and generation queue.

Add `--vision` at startup to accept image inputs. Stop the server with Ctrl-C
to release the model. Run either app with `--help` for supported options.

## Optional depth-1 speculative decoding

Add `--spec mtp` to the CLI or server to load the checkpoint's built-in MTP
head. On the CLI add `--greedy`, or request `"temperature": 0` over HTTP.
The default is `--spec none`. The only supported draft depth is one.
Loading the head and its Q4 draft projection adds about 2.1 GiB on the
pinned checkpoint, plus the draft cache. The base model verifies every
proposal with its full vocabulary. No overlay or separate model is needed.

The worker drafts for greedy text with at least three output positions.
Sampling, repetition/frequency/presence penalties, images, structured JSON,
forced or restricted tools and explicit thinking budgets use ordinary
decoding. A hit on a prefix saved by ordinary decoding also keeps that
request on the ordinary path. Streaming, masking, stop conditions and
cancellation still run per token. Batched Metal arithmetic may round
differently from single-token execution, so check representative prompts
before relying on identical output.

Use `/get_server_info` to check `speculative_backend` and `mtp_drafts`.
The counters `chonkengine_mtp_rounds_total`, `chonkengine_mtp_drafted_tokens_total`
and `chonkengine_mtp_accepted_tokens_total` in `/metrics` update on completion.
Restart with `--spec none` and remove any `--mtp-drafts` flag to disable the
head and reclaim memory.

## Execution limits

- One Metal device runs one generation at a time. Concurrent HTTP requests queue
  in submission order. The MLX build supports `--max-running 1`.
  Tensor parallelism, CUDA profiling and NVIDIA benchmarks are disabled.
- The defaults are `--ctx 8192` and `--prefill-chunk 256`. The context includes
  generated tokens. Monitor memory pressure before raising either value.
- The worker retains one text prefix checkpoint at a complete prefill chunk
  boundary, up to 32,768 tokens (`CHONKENGINE_MLX_PREFIX_LIMIT` overrides the
  bound; the checkpoint is an extra copy of the cache, so measure peak memory
  with `scripts/measure_prefix_reuse.py` before raising it). A subsequent prompt must match that prefix
  and have at least one additional token to reuse it. Images bypass this cache.
- The worker uses the [oMLX Mistral Large 5 model and loader](https://github.com/jundot/omlx/tree/396847114fd1b39a91ce0d2ccf8a07c5283b6a6a/omlx/patches/mistral_large5)
  and [MLX LM samplers](https://github.com/ml-explore/mlx-lm/tree/0d4d3d04f8ab7ce4a51e7209e8615755a48ba94d).
  The setup script pins both revisions because some loader functions are internal.
  ChonkEngine owns the HTTP endpoint. There is no separate oMLX service to configure.

## Verify

The Metal tests create a small random model locally. Setting
`CHONKENGINE_TEST_TEKKEN` also exercises the C++ CLI and constrained decoding
with the official tokenizer.

```sh
source .venv/bin/activate
CHONKENGINE_TEST_TEKKEN="$MODEL/tekken.json" ctest --preset mlx
```

To exercise the full model, start the server with `--vision` and run
`python scripts/e2e_verify.py --base-url http://127.0.0.1:8002` in another terminal.
The suite checks actual generated answers, tool calls, JSON, images, long prompts,
prefix reuse and concurrent clients.
