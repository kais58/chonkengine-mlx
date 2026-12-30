"""Bound on the prompt prefix the MLX worker keeps for reuse. No MLX imports."""

import os

# Raised from a hard-coded 8192. Agent conversations grow past 8K tokens and
# each turn re-sent the whole history, so reuse stopped at 8192 and the rest was
# prefilled again every step. The saved checkpoint is an extra copy of the cache,
# so the bound stays finite to protect a 64 GiB machine that already holds
# ~42 GiB of weights. Override with CHONKENGINE_MLX_PREFIX_LIMIT.
DEFAULT_PREFIX_LIMIT = 32768
ENV_NAME = "CHONKENGINE_MLX_PREFIX_LIMIT"


def prefix_limit(environ=os.environ):
    raw = environ.get(ENV_NAME)
    if raw is None or raw == "":
        return DEFAULT_PREFIX_LIMIT
    limit = int(raw)  # a typo must stop the worker, not silently change memory use
    if limit < 0:
        raise ValueError(f"{ENV_NAME} must not be negative")
    return limit


def save_point(prompt_len, chunk, limit):
    """Last complete prefill chunk boundary within the limit that leaves one token to decode."""
    return min(prompt_len - 1, limit) // chunk * chunk
