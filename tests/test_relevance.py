"""CPU-only TGA feature checks; no real model weights or training calls."""

import unittest

import torch

from federation import tga_relevance as tga


class RelevanceTests(unittest.TestCase):
    def test_sampling_matches_native_optimizer_branch(self):
        for steps, acc in ((94, 4), (100, 4), (33, 1)):
            micros = steps * acc
            count = micros // acc // 10
            grid = [i * micros // (count * acc) for i in range(count * acc)]
            expected = [i for i in range(micros) if (i + 1) % acc == 0 and i + 1 - acc in grid]
            self.assertEqual(tga.sample_indices(steps, acc), expected)
        self.assertEqual(tga.sample_indices(100, 4), list(range(3, 400, 20)))

    def test_column_similarity_not_flattened(self):
        a = torch.tensor([[100.0, 1.0], [0.0, 0.0]])
        b = torch.tensor([[100.0, -1.0], [0.0, 0.0]])
        scores = tga.cosine_scores({"0": a, "1": b}, ["0", "1"])
        torch.testing.assert_close(scores, torch.eye(2), rtol=0, atol=0)
        zeros = tga.cosine_scores(
            {"0": a.to(torch.bfloat16), "1": torch.zeros_like(a, dtype=torch.bfloat16)}, ["0", "1"]
        )
        torch.testing.assert_close(zeros, torch.diag(torch.tensor([1.0, 0.0])), atol=0, rtol=0)
