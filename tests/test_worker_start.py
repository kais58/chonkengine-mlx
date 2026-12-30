"""Regression: the server and CLI built from 54399afa stopped at startup with
ModuleNotFoundError: No module named 'prefix_limit'.

Runs without Metal or MLX.
"""
import socket
import subprocess
import tempfile
import unittest
import venv
from pathlib import Path

WORKER = Path(__file__).resolve().parents[1] / "src" / "mlx" / "worker.py"

# Installed packages the worker imports, reduced to the names it asks for.
# prefix_limit is the worker's own module and must never be listed here.
PACKAGES = {
    "msgpack.py": "",
    "numpy.py": "",
    "mlx/core.py": "",
    "mlx/utils.py": "tree_flatten = tree_map = None",
    "mlx_lm/sample_utils.py": "make_sampler = None",
    "omlx/patches/mistral_large5/config.py": "ModelConfig = None",
    "omlx/patches/mistral_large5/loading.py": "_load_shard = _quantize_model_for_weights = None",
    "omlx/patches/mistral_large5/model.py": "Model = None",
}


class TestWorkerStart(unittest.TestCase):
    def test_isolated_worker_starts_and_stops_at_end_of_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            # -I ignores PYTHONPATH, so the packages need an environment of their own.
            venv.create(tmp, symlinks=True)
            site, = Path(tmp).glob("lib/python*/site-packages")
            for name, source in PACKAGES.items():
                path = site / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(source)
            engine, stdin = socket.socketpair()
            engine.close()
            with stdin:
                # Same flags as worker.cpp.
                run = subprocess.run([Path(tmp) / "bin" / "python", "-I", "-u", WORKER],
                                     stdin=stdin, capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
