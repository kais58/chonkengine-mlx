"""Regression for HOD-22: agent runs stopped reusing prompt tokens at 8,192.

Runs without MLX; the worker takes its save point from these functions.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mlx"))
from prefix_limit import DEFAULT_PREFIX_LIMIT, ENV_NAME, prefix_limit, save_point


class TestPrefixLimit(unittest.TestCase):
    def test_long_agent_prompt_is_saved_beyond_8192(self):
        # Job 174731 grew past 8,192 tokens; the old cap saved exactly 8,192.
        self.assertEqual(save_point(20_000, 256, DEFAULT_PREFIX_LIMIT), 19_968)
        self.assertGreater(save_point(20_000, 256, DEFAULT_PREFIX_LIMIT), 8192)

    def test_bounded_and_chunk_aligned(self):
        self.assertEqual(save_point(100_000, 256, 32_768), 32_768)
        self.assertEqual(save_point(100_000, 256, 32_800), 32_768)

    def test_always_leaves_one_token_to_decode(self):
        self.assertEqual(save_point(512, 256, 32_768), 256)  # 511 -> 256
        self.assertEqual(save_point(100, 256, 32_768), 0)

    def test_old_ceiling_still_selectable(self):
        self.assertEqual(save_point(20_000, 256, 8192), 8192)
        self.assertEqual(prefix_limit({ENV_NAME: "8192"}), 8192)

    def test_env_default_and_validation(self):
        self.assertEqual(prefix_limit({}), 32_768)
        self.assertEqual(prefix_limit({ENV_NAME: ""}), 32_768)
        with self.assertRaises(ValueError):
            prefix_limit({ENV_NAME: "-1"})
        with self.assertRaises(ValueError):
            prefix_limit({ENV_NAME: "32k"})


if __name__ == "__main__":
    unittest.main()
