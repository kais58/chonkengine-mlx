"""Fast Metal tests, including a small randomly initialized GDP + MoE + DSA model."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mlx"))
from worker import (Decode, Model, ModelConfig, MtpDecode, Prefix, Sampler, VOCAB,
                    load_checkpoint, mx, np, start_decode, unpack_image)
from mlx.utils import tree_flatten
from omlx.patches.mistral_large5.config import TextConfig, VisionConfig

SAMPLING = dict(seed=789, temperature=0., top_p=1., min_p=0., top_k=0,
                frequency=0., presence=0., repetition=1.)


def tiny_checkpoint(path, *, mtp=False):
    mx.random.seed(123)
    text = TextConfig(
        vocab_size=VOCAB, hidden_size=64, num_attention_heads=4, head_dim=32,
        intermediate_size=128, hybrid_layer_pattern="M-M*E",
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=32,
        linear_value_head_dim=16, n_routed_experts=8, num_experts_per_tok=2,
        moe_intermediate_size=64, moe_latent_size=32, index_topk=8,
        index_n_heads=2, index_head_dim=16)
    if mtp:
        text.mtp_config = dict(n_layers=1, depth=3, shortcut_moe=True,
                               dsa=dict(topk=8, n_heads=2, head_dim=16))
        text.num_nextn_predict_layers = 1
    vision = VisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                          num_attention_heads=4, head_dim=8, image_size=56)
    cfg = ModelConfig(text_config=text, vision_config=vision)
    model = Model(cfg)
    if mtp:
        model.language_model.attach_mtp()
    name = "model.safetensors"
    weights = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(path / name), weights)
    (path / "config.json").write_text(json.dumps(cfg.to_dict()))
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(weights, name)}))
    (path / ("._" + name)).write_bytes(b"unrelated sidecar")


class TestMLX(unittest.TestCase):
    def test_mask_and_penalties(self):
        sampler = Sampler(dict(SAMPLING, presence=1., frequency=.1, repetition=1.2))
        mask = np.zeros(VOCAB // 8, dtype=np.uint8)
        mask[2] = 0b10010000
        logits = mx.zeros((1, 1, VOCAB))
        logits[0, 0, 0] = 100
        logits[0, 0, 23] = .5
        self.assertEqual(sampler(logits, mask.tobytes()), 23)
        self.assertEqual(sampler(logits, mask.tobytes()), 20)
        with self.assertRaises(ValueError):
            sampler(logits, b"\x00")

    def test_seed(self):
        logits = mx.zeros((1, 1, VOCAB))

        def sample(seed):
            sampler = Sampler(dict(SAMPLING, temperature=.7, seed=seed))
            return [sampler(logits, None) for _ in range(4)]

        self.assertEqual(sample(123), sample(123))
        self.assertNotEqual(sample(123), sample(456))

    def test_patches(self):
        # Non-square input detects swaps of the row and column axes.
        patches = np.arange(2*4*3*14*14, dtype=np.uint16).reshape(2, 4, 3, 14, 14)
        pixels = unpack_image(dict(h=2, w=4, data=patches.tobytes()))
        self.assertEqual(pixels.shape, (3, 28, 56))
        self.assertEqual(pixels[1, 20, 43].view(mx.uint16).item(), patches[1, 3, 1, 6, 1])

    def test_mtp(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            tiny_checkpoint(path)
            with self.assertRaisesRegex(ValueError, "MTP head"):
                load_checkpoint(path, False, mtp=True)
            tiny_checkpoint(path, mtp=True)
            self.assertNotIn("mtp", load_checkpoint(path, False).language_model)
            model = load_checkpoint(path, False, mtp=True)
            prefix = Prefix()

            def start(ids, draft=True, reuse=True, limit=12):
                req = dict(prompt=ids, images=[], sampling=SAMPLING, mtp=draft,
                           limit=limit, reuse=reuse, chunk=8)
                dec = start_decode(model, req, prefix)
                restored = dec.offset
                while dec.offset < len(ids) - 1:
                    dec.prefill(min(8, len(ids) - 1 - dec.offset))
                return dec, restored

            def run(dec, n=12):
                return [dec.step(None) for _ in range(n)]

            base = [1, 3, 500, 126, 700, 2091, 881, 1123]
            for i, suffix in enumerate(([495], [42, 4], [300, 299, 4], [495])):
                ids = base + suffix
                expected = run(start(ids, False, False)[0])
                dec, restored = start(ids)
                self.assertEqual(restored, 8 if i else 0)
                self.assertEqual(run(dec), expected)
                self.assertGreater(dec.stats["rounds"], 0)
                self.assertEqual(sum(dec.stats.values()), 12)
                self.assertEqual(dec.cache[dec.lm.model.fa_idx][0].offset, len(ids) + 11)

            # Alternate exact guesses and intentional misses, including a new
            # mask for the deferred row. Keep the real draft history updates.
            ids = base * 2 + [4]
            mask = np.zeros(VOCAB // 8, dtype=np.uint8)
            mask[1] = 1
            masks = [None, None, mask.tobytes()] + [None] * 9
            plain, _ = start(ids, False, False)
            expected = [plain.step(m) for m in masks]
            self.assertEqual(expected[2], 8)
            for hit in (True, False):
                dec, _ = start(ids)
                self.assertIsInstance(dec, MtpDecode)
                real = dec.draft

                def force(feed):
                    real(feed)
                    i = 11 - dec.remaining
                    return mx.array([[(expected[i] + int(not hit)) % VOCAB]], mx.int32)

                dec.draft = force
                actual = [dec.step(m) for m in masks]
                self.assertEqual(actual, expected)
                self.assertEqual(dec.stats["accepted"], 5 if hit else 0)
                self.assertEqual(dec.stats["rounds"], 5 if hit else 10)
                self.assertEqual(dec.cache[dec.lm.model.fa_idx][0].offset, len(ids) + 11)

            # Abandon an accepted draft before its second result is published.
            dec, _ = start(ids)
            first = dec.step(None)
            dec.draft = lambda _: mx.array([[expected[1]]], mx.int32)
            self.assertEqual([first, dec.step(None)], expected[:2])
            self.assertIsNotNone(dec.pending)
            cold = run(start(ids, False, False)[0])
            self.assertEqual(run(start(ids)[0]), cold)
            # Ordinary requests can use a speculative prefix and vice versa.
            self.assertEqual(run(start(ids, False)[0]), cold)
            prefix = Prefix()
            start(ids, False)
            dec, restored = start(ids)
            self.assertEqual(restored, 16)
            self.assertNotIsInstance(dec, MtpDecode)
            self.assertEqual(run(dec), cold)
            for prompt in ([1], [1, 3]):
                self.assertEqual(run(start(prompt)[0]), run(start(prompt, False, False)[0]))

    def test_decode(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            tiny_checkpoint(path)
            model = load_checkpoint(path, True)
            prefix = Prefix()
            def run(tail, reuse=True, images=None):
                req = dict(prompt=[1, 3, 34, 55, 66, 77, 88, 99, *tail], images=images or [],
                           sampling=SAMPLING, reuse=reuse, chunk=8)
                decode = Decode(model, req, prefix)
                start = decode.offset
                if not start:
                    decode.prefill(8)
                decode.prefill(len(tail) - 1)
                logits = decode.forward(1, False)
                mx.eval(logits)
                return start, logits
            self.assertEqual(run([101, 102])[0], 0)
            for tail in [[105, 106, 107], [101, 102]]:
                warm, a = run(tail)
                cold, b = run(tail, False)
                self.assertEqual((warm, cold), (8, 0))
                self.assertTrue(mx.allclose(a, b, atol=1e-4).item())
            data = np.zeros(2 * 2 * 3 * 14 * 14, dtype=np.uint16).tobytes()
            start, logits = run([10, 13, 4], images=[dict(h=2, w=2, data=data)])
            self.assertEqual(start, 0)
            self.assertTrue(mx.isfinite(logits).all().item())
            (path / "model.safetensors").unlink()
            with self.assertRaises(ValueError):
                load_checkpoint(path, False)

    @unittest.skipUnless(os.environ.get("CHONKENGINE_TEST_TEKKEN"), "set CHONKENGINE_TEST_TEKKEN")
    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            tiny_checkpoint(path)
            (path / "tekken.json").symlink_to(Path(os.environ["CHONKENGINE_TEST_TEKKEN"]).resolve())
            result = subprocess.run([os.environ["CHONKENGINE_TEST_CLI"], "--model-dir", tmp,
                                     "--prompt", "Testing the MLX backend", "--greedy",
                                     "--max-new", "3", "--print-token-ids", "--stats"],
                                    capture_output=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))
            self.assertIn(b"generated ids:", result.stderr)
            self.assertIn(b"expert weights (MLX)", result.stderr)
            tiny_checkpoint(path, mtp=True)
            args = [os.environ["CHONKENGINE_TEST_CLI"], "--model-dir", tmp,
                    "--prompt", "Count to ten", "--greedy", "--max-new", "8",
                    "--print-token-ids", "--stats"]
            plain = subprocess.run(args, capture_output=True, check=True, timeout=90)
            spec = subprocess.run(args + ["--spec", "mtp", "--mtp-drafts", "1"],
                                  capture_output=True, check=True, timeout=90)
            for response in (plain, spec):
                self.assertIn(b"generated ids:", response.stderr)
            def ids(response):
                return response.stderr.split(b"generated ids:")[1].splitlines()[0]
            self.assertEqual(ids(plain), ids(spec))
            self.assertIn(b"spec rounds (mtp/lookup)", spec.stderr)
            bad = subprocess.run(args + ["--spec", "mtp", "--mtp-drafts", "2"],
                                 capture_output=True, timeout=15)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn(b"only --mtp-drafts 1", bad.stderr)

    @unittest.skipUnless(os.environ.get("CHONKENGINE_TEST_TEKKEN"), "set CHONKENGINE_TEST_TEKKEN")
    def test_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            tiny_checkpoint(path, mtp=True)
            (path / "tekken.json").symlink_to(Path(os.environ["CHONKENGINE_TEST_TEKKEN"]).resolve())
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            base = f"http://127.0.0.1:{port}"

            def request(route, data=None):
                body = json.dumps(data).encode() if data is not None else None
                req = urllib.request.Request(base + route, body, {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=5) as res:
                    return json.load(res)

            server = subprocess.Popen([os.environ["CHONKENGINE_TEST_SERVE"], "--model-dir", tmp,
                                       "--host", "127.0.0.1", "--port", str(port),
                                       "--ctx", "512", "--prefill-chunk", "16", "--spec", "mtp",
                                       "--model-alias", "legacy", "--model-alias", "second"])
            try:
                deadline = time.monotonic() + 90
                while time.monotonic() < deadline:
                    self.assertIsNone(server.poll(), "Server exited during warmup")
                    try:
                        if request("/health")["status"] == "ok":
                            break
                    except OSError:
                        time.sleep(.2)
                else:
                    self.fail("Server failed to start")
                info = request("/get_server_info")
                self.assertEqual(info["version"], "chonkengine-mlx")
                self.assertEqual(info["speculative_backend"], "mtp")
                self.assertEqual(info["mtp_drafts"], 1)
                self.assertFalse(info["enable_session_radix_cache"])
                self.assertEqual(info["context_length"], 512)
                self.assertEqual(info["max_running_requests"], 1)
                models = request("/v1/models")["data"]
                self.assertEqual([m["id"] for m in models], ["mistral-5-nano", "legacy", "second"])
                self.assertEqual(request("/v1/models/legacy")["parent"], "mistral-5-nano")
                with self.assertRaises(urllib.error.HTTPError) as error:
                    request("/v1/models/unknown")
                self.assertEqual(error.exception.code, 404)
                chat = {"model": "legacy", "max_tokens": 1, "temperature": 0,
                        "messages": [{"role": "user", "content": "hello"}]}
                self.assertEqual(request("/v1/chat/completions", chat)["model"], "legacy")
                with self.assertRaises(urllib.error.HTTPError) as error:
                    request("/v1/chat/completions", dict(chat, model="unknown"))
                self.assertEqual(error.exception.code, 404)
                toks = request("/tokenize", {"text": "Testing the MLX backend", "model": "second"})
                self.assertGreater(toks["count"], 0)
                self.assertEqual(toks["count"], len(toks["tokens"]))

                def rounds():
                    with urllib.request.urlopen(base + "/metrics", timeout=5) as res:
                        return int(next(line.split()[1] for line in res
                                        if line.startswith(b"chonkengine_mtp_rounds_total ")))

                self.assertEqual(rounds(), 0)
                route = "/v1/chat/completions"
                greedy = dict(chat, max_tokens=8, messages=[{"role": "user", "content": "Count to ten"}])
                result = request(route, greedy)
                self.assertEqual(result["usage"]["completion_tokens"], 8)
                initial = rounds()
                self.assertGreater(initial, 0)
                for override in ({"temperature": .7}, {"frequency_penalty": .2},
                                 {"max_tokens": 2}, {"response_format": {"type": "json_object"}}):
                    request(route, {**greedy, **override})
                    self.assertEqual(rounds(), initial)
                self.assertEqual(request(route, greedy)["choices"], result["choices"])
                self.assertGreater(rounds(), initial)
            finally:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
            self.assertEqual(server.returncode, 0)


if __name__ == "__main__":
    unittest.main()
