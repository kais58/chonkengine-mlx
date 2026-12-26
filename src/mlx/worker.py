"""Single-owner Metal inference for the C++ engine. No network listener."""

import json
import socket
import struct
import sys
import traceback
from pathlib import Path

import msgpack
import numpy as np
import omlx  # Configure Metal before MLX initializes its device.
import mlx.core as mx
from mlx_lm.sample_utils import make_sampler
from mlx.utils import tree_flatten, tree_map
from omlx.patches.mistral_large5.config import ModelConfig
from omlx.patches.mistral_large5.loading import _load_shard, _quantize_model_for_weights
from omlx.patches.mistral_large5.model import Model

VOCAB = 262144


def load_checkpoint(path, vision):
    path = Path(path)
    config = json.loads((path / "config.json").read_text())
    if (config.get("model_type") != "mistral_large5"
            or config["text_config"]["vocab_size"] != VOCAB
            or config.get("eos_token_id", 2) != 2):
        raise ValueError("Expected an MLX Mistral 5 Nano checkpoint")
    index = json.loads((path / "model.safetensors.index.json").read_text())
    expected = set(index["weight_map"].values())
    # Only the pinned index determines which files to open. macOS can leave
    # AppleDouble ._*.safetensors sidecars on NFS volumes.
    if not expected or any(Path(p).name != p or not p.endswith(".safetensors")
                           or not (path / p).is_file() for p in expected):
        raise ValueError("Checkpoint shards do not match model.safetensors.index.json")
    if not mx.metal.is_available():
        raise RuntimeError("Metal is unavailable")
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(256 << 20)
    print(f"MLX {mx.__version__} on {mx.device_info()['device_name']}, "
          f"loading {len(expected)} shards (vision={vision})", file=sys.stderr)
    cfg = ModelConfig.from_dict(config)
    skip = ("language_model.mtp.",)
    if not vision:
        cfg.vision_config = None
        skip += ("vision_tower.", "multi_modal_projector.")
    elif cfg.vision_config is None:
        raise ValueError("Checkpoint has no vision tower")
    model = Model(cfg)
    weights = {}
    for shard in sorted(expected):
        print(f"Loading {shard}", file=sys.stderr)
        tensors = _load_shard(path / shard, skip)
        if weights.keys() & tensors.keys():
            raise ValueError(f"Duplicate tensor in {shard}")
        weights.update(tensors)
    weights = model.sanitize(weights)
    _quantize_model_for_weights(model, weights, cfg)
    model.load_weights(list(weights.items()), strict=True)
    model.eval()
    mx.eval(model.parameters())
    mx.clear_cache()
    return model


def weight_sizes(model):
    sizes = dict(dense=0, experts=0, vision=0, total=mx.device_info()["memory_size"])
    for name, tensor in tree_flatten(model.parameters()):
        if name.startswith(("vision_tower.", "multi_modal_projector.")):
            sizes["vision"] += tensor.nbytes
        elif ".switch_mlp." in name:
            sizes["experts"] += tensor.nbytes
        else:
            sizes["dense"] += tensor.nbytes
    return sizes


def unpack_image(image):
    # ChonkEngine has already resized and CLIP-normalized each 14x14 patch.
    h, w = image["h"], image["w"]
    bits = np.frombuffer(image["data"], dtype="<u2").reshape(h, w, 3, 14, 14)
    chw = bits.transpose(2, 0, 3, 1, 4).reshape(3, h * 14, w * 14)
    return mx.array(chw).view(mx.bfloat16)


class Sampler:
    def __init__(self, params):
        self.sample = make_sampler(temp=params["temperature"], top_p=params["top_p"],
                                   min_p=params["min_p"], top_k=params["top_k"])
        mx.random.seed(params["seed"])
        self.penalties = (params["presence"], params["frequency"], params["repetition"])
        self.counts = None if self.penalties == (0, 0, 1) else mx.zeros((VOCAB,), mx.float32)

    def __call__(self, logits, mask):
        logits = logits.reshape(1, VOCAB).astype(mx.float32)
        if self.counts is not None:
            presence, frequency, repetition = self.penalties
            adjusted = mx.where(logits < 0, logits * repetition, logits / repetition)
            logits = mx.where(self.counts > 0, adjusted - presence - frequency * self.counts, logits)
        if mask:
            allowed = np.unpackbits(np.frombuffer(mask, dtype=np.uint8), bitorder="little")
            if allowed.size != VOCAB or not allowed.any():
                raise ValueError("Empty or malformed token mask")
            logits = mx.where(mx.array(allowed).astype(mx.bool_), logits, -mx.inf)
        token = self.sample(logits - mx.logsumexp(logits, axis=-1, keepdims=True))
        tid = int(token.item())
        if self.counts is not None:
            self.counts[tid] += 1
            mx.eval(self.counts)
        return tid


def copy_states(layers):
    # Rebuild lists and create independent MLX array handles before the
    # next in-place KV update. ArraysCache also contains recurrent GDP state.
    return tree_map(lambda a: mx.array(a) if isinstance(a, mx.array) else a,
                    [layer.state for layer in layers])


class Prefix:
    """One bounded, text-only prefill checkpoint across consecutive requests."""

    def __init__(self):
        self.ids = []
        self.states = None

    def restore(self, ids, layers):
        n = len(self.ids)
        if n and len(ids) > n and ids[:n] == self.ids:
            for layer, state in zip(layers, self.states, strict=True):
                layer.state = state
            # The decoder owns these handles now. Retain an independent copy.
            self.states = copy_states(layers)
            return n
        return 0

    def save(self, ids, layers):
        self.ids = ids
        self.states = copy_states(layers)


class Decode:
    def __init__(self, model, request, prefix):
        self.lm = model.language_model
        self.cache = self.lm.make_cache()
        self.sampler = Sampler(request["sampling"])
        self.ids = mx.array([request["prompt"]], dtype=mx.int32)
        self.embeds = None
        self.prefix = prefix if request["reuse"] and not request["images"] else None
        self.prompt = request["prompt"]
        self.offset = self.prefix.restore(self.prompt, self.cache) if self.prefix else 0
        chunk = request["chunk"]
        self.save_at = min(len(self.prompt) - 1, 8192) // chunk * chunk
        self.token = None
        if request["images"]:
            pixels = [unpack_image(image) for image in request["images"]]
            self.embeds = model.get_input_embeddings(
                self.ids, pixel_values=pixels, image_sizes=[p.shape[1:] for p in pixels]
            ).inputs_embeds
            mx.eval(self.embeds)

    def forward(self, count, prefill):
        if self.token is not None:
            ids = mx.array([[self.token]], dtype=mx.int32)
            embeds = None
        else:
            end = self.offset + count
            ids = self.ids[:, self.offset:end]
            embeds = None if self.embeds is None else self.embeds[:, self.offset:end]
            self.offset = end
        return self.lm(inputs=ids if embeds is None else None, inputs_embeds=embeds,
                       cache=self.cache, skip_logits=prefill).logits

    def prefill(self, count):
        logits = self.forward(count, True)
        mx.eval(logits, [layer.state for layer in self.cache])
        if self.prefix and self.offset == self.save_at:
            self.prefix.save(self.prompt[:self.offset], self.cache)

    def step(self, mask):
        self.token = self.sampler(self.forward(1, False), mask)
        return self.token


def serve(conn):
    model = decode = None
    prefix = Prefix()
    with conn.makefile("rb") as stream:
        while header := stream.read(4):
            size, = struct.unpack("!I", header)
            req = msgpack.unpackb(stream.read(size))
            op = req["op"]
            result = None
            if op == "load":
                model = load_checkpoint(req["path"], req["vision"])
                result = weight_sizes(model)
            elif op == "start":
                decode = Decode(model, req, prefix)
                result = decode.offset
            elif op == "prefill":
                decode.prefill(req["count"])
            elif op == "step":
                result = decode.step(req.get("mask"))
            elif op == "end":
                decode = None
            else:
                raise ValueError("Unknown MLX operation")
            send(conn, result)
            del req


def send(conn, result):
    data = msgpack.packb(result)
    conn.sendall(struct.pack("!I", len(data)) + data)


if __name__ == "__main__":
    with socket.socket(fileno=0) as connection:
        try:
            serve(connection)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            traceback.print_exc()
            send(connection, {"error": str(exc)[:500]})
            sys.exit(1)
