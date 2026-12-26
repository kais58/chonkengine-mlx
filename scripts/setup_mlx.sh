#!/bin/bash
# Build the C++ apps and their local MLX worker in the same checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $(uname -sm) != "Darwin arm64" ]]; then
    echo 'Run this script in a native arm64 terminal on Apple Silicon.' >&2
    exit 1
fi
if [[ ! -x .venv/bin/python ]]; then
    "${PYTHON:-python3.12}" -m venv .venv
fi
source .venv/bin/activate
python -m pip install uv
uv pip install --python "$PWD/.venv/bin/python" \
    'cmake>=3.28,<4' ninja 'mlx==0.32.5' 'mlx-vlm==0.8.1' \
    'transformers==5.25.1' 'mistral-common==1.13.1' psutil msgpack \
    'mlx-lm @ git+https://github.com/ml-explore/mlx-lm@0d4d3d04f8ab7ce4a51e7209e8615755a48ba94d'
# Only import oMLX's Mistral 5 model and loader. The full server has
# different dependency pins and is unnecessary for the worker.
uv pip install --python "$PWD/.venv/bin/python" --no-deps \
    'omlx @ https://github.com/jundot/omlx/archive/396847114fd1b39a91ce0d2ccf8a07c5283b6a6a.tar.gz'
python -I -c 'import omlx, mlx.core as mx, msgpack; from omlx.patches.mistral_large5.loading import _load_shard, _quantize_model_for_weights; print(mx.device_info()["device_name"])'
cmake --preset mlx -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build --preset mlx --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-6}"
