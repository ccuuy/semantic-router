"""Synthetic single-rank fixtures. No model downloads or GPU."""

import unittest
from unittest.mock import patch

from analyze import percentile
from cache_benefit import Predictor, Scope
from sg import translate, workers


class AdapterTest(unittest.TestCase):
    def setUp(self):
        self.r = {
            "timestamp": 100,
            "dp_rank": 0,
            "num_running_reqs": 3,
            "num_waiting_reqs": 5,
            "num_used_tokens": 3372,
            "max_total_num_tokens": 4672,
            "token_usage": 0.7217,
        }
        self.raw = {"loads": [self.r]}
        self.now = 100.05

    def test_worker_identity(self):
        w = {
            "url": "http://127.0.0.1:8101",
            "model_id": "big",
            "worker_type": "regular",
            "is_healthy": True,
            "load": 8,
        }
        with patch("sg.read", return_value={"workers": [w]}):
            self.assertEqual(workers("big"), [w])
            w["model_id"] = "small"
            with self.assertRaises(ValueError):
                workers("big")

    def test_cache_scope(self):
        p = Predictor()
        a, b = [
            Scope("lab", m, "single", "qwen25", "round_robin") for m in ["big", "small"]
        ]
        tokens = list(range(64))
        f = p.predict(a, tokens)
        p.observe(
            f.prediction_id,
            prompt_tokens=64,
            cached_tokens=0,
            preparation_verified=True,
        )
        self.assertEqual(p.predict(a, tokens).matched_prefix_tokens, 48)
        self.assertEqual(p.predict(b, tokens).matched_prefix_tokens, 0)

    def test_p95(self):
        self.assertEqual(percentile(list(range(20, 0, -1))), 19)

    def test_load(self):
        rank = translate(self.raw, 8101, self.now)
        self.assertEqual(
            rank["router_estimated_headroom_tokens"], 4672 - self.r["num_used_tokens"]
        )
        self.assertEqual(rank["vllm_waiting_requests"], self.r["num_waiting_reqs"])

    def test_stale(self):
        for t in (self.now + 1, self.now - 2):
            rank = translate(self.raw, 8101, t)
            self.assertFalse(rank["observation_fresh"])
            self.assertNotIn("router_estimated_headroom_tokens", rank)

    def test_invalid_observations(self):
        self.r.pop("num_waiting_reqs")
        self.r["token_usage"] = 1.2
        rank = translate(self.raw, 8101, self.now)
        self.assertNotIn("vllm_waiting_requests", rank)
        self.assertNotIn("vllm_kv_cache_usage", rank)
        self.assertNotIn("router_estimated_headroom_tokens", rank)

    def test_multiple(self):
        self.raw["loads"].append(dict(self.r, dp_rank=1))
        with self.assertRaises(ValueError):
            translate(self.raw, 8101, self.now)
