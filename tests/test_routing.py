"""CPU checks for native TGA admission and GCR round semantics."""

import hashlib
import math
import random
import unittest
from pathlib import Path

import torch

from federation import tga_admission
from federation.tga_routing import decide


class TGARoutingTests(unittest.TestCase):
    def setUp(self):
        # Reversed insertion order tests that ties follow numeric client IDs.
        clients = {
            str(i): dict(model_id="small" if i in (0, 1, 10) else "large") for i in reversed(range(11))
        }
        edges = {
            f"{src}_to_{dst}": dict(source=src, target=dst)
            for src, a in clients.items()
            for dst, b in clients.items()
            if a["model_id"] != b["model_id"]
        }
        self.cfg = dict(clients=clients, edges=edges, rounds=20, seed=4, federation=dict(mode="tga_weighted"))
        self.scores = torch.full((11, 11), -0.9)

    def test_native_functions_match_project_tga_source(self):
        # Portable release includes the upstream module, so this check also
        # works on a compute node without the GitHub source checkout.
        text = Path(tga_admission.__file__).read_text(encoding="utf-8")
        self.assertEqual(
            hashlib.sha256(text.encode()).hexdigest(),
            "cbdff1c2105fb2c436b54c381d3cbb60d67ef7ddd628036f8e1327d0c89f0857",
        )

    def test_native_top_two_and_weights_in_donor_id_order(self):
        self.scores[0, 3] = -0.1
        self.scores[0, 8] = -0.6
        self.scores[3, 10] = -0.1
        self.scores[3, 1] = -0.6
        # Same-family score cannot change either donor pool.
        self.scores[0, 1] = self.scores[3, 2] = 1.0
        selected = decide(self.cfg, self.scores, 20)
        expected = 1.0 / (1.0 + math.exp(-1.0))
        self.assertEqual(selected["0"]["donors"], ["3", "8"])
        self.assertEqual(selected["3"]["donors"], ["1", "10"])
        self.assertAlmostEqual(selected["0"]["weights"][0], expected, places=6)
        self.assertAlmostEqual(selected["3"]["weights"][1], expected, places=6)
        self.assertEqual(selected["2"]["donors"], ["0", "1"])  # negative tie
        for dst, decision in selected.items():
            self.assertEqual(decision["round"], 20)
            self.assertTrue(decision["gate_fit"])
            self.assertAlmostEqual(sum(decision["weights"]), 1.0, places=6)
            for src in decision["donors"]:
                self.assertEqual(decision["scores"][src], self.scores[int(dst), int(src)].item())

        self.cfg["federation"]["mode"] = "tga_uniform"
        for dst, decision in decide(self.cfg, self.scores, 20).items():
            self.assertEqual(selected[dst]["donors"], decision["donors"])
            self.assertEqual(decision["weights"], [0.5, 0.5])

    def test_native_random_at_post_local_barrier_and_replay(self):
        self.cfg["federation"]["mode"] = "tga_random"
        global_state = random.getstate()
        for t in (1, 2, 20):
            selected = decide(self.cfg, self.scores, t)
            self.assertEqual(selected, decide(self.cfg, self.scores, t))
            for dst, decision in selected.items():
                actual = self.cfg["clients"]
                pool = sorted(
                    int(src) for src in actual if actual[src]["model_id"] != actual[dst]["model_id"]
                )
                rng = random.Random(4 + 1009 * t + 9176 * int(dst))
                expected = [str(cid) for cid in sorted(rng.sample(pool, 2))]
                self.assertEqual(decision["donors"], expected)
                self.assertEqual(decision["weights"], [0.5, 0.5])
        self.assertEqual(global_state, random.getstate())

    def test_reject_bad_round_matrix_and_graph(self):
        for t in (0, 21, True):
            with self.subTest(t=t), self.assertRaises(ValueError):
                decide(self.cfg, self.scores, t)
        with self.assertRaises(ValueError):
            decide(self.cfg, self.scores[:-1], 1)
        self.scores[0, 2] = float("nan")
        with self.assertRaises(ValueError):
            decide(self.cfg, self.scores, 1)
        self.scores.zero_()
        del self.cfg["edges"]["0_to_2"]
        with self.assertRaises(ValueError):
            decide(self.cfg, self.scores, 1)
