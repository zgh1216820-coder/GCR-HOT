"""Run using python -m unittest discover -s tests."""

import json
import unittest

import torch
from repro.calibrate import coupling
from repro.prepare import DATA, reconstruct, calibration_rows
from federation.runtime import transport
from federation.protocol import module_pairs, trainable_names, SMALL, LARGE


class PaperSetup(unittest.TestCase):
    def test_plans(self):
        for scene, count in (("DRAKE", 10), ("HFLB", 9)):
            plan = json.loads((DATA / (scene + ".json")).read_bytes())
            self.assertEqual(len(set(plan["calibration"])), 128)
            self.assertEqual(set(plan["rounds"]), set(map(str, range(count))))
            for rows in plan["rounds"].values():
                self.assertEqual(len(rows), 20)
                for i, row in enumerate(rows):
                    self.assertEqual(len(row["local"]), 400)
                    self.assertLessEqual(max(row["local"]) // 100000, i // 5)
                    for role in ("probe", "fit"):
                        self.assertEqual(len(row[role]), 4)
                        self.assertEqual({q // 100000 for q in row[role]}, {i // 5})
                    self.assertFalse(set(row["probe"]) & set(row["fit"]))
        self.assertEqual(len(module_pairs()), 8)
        self.assertEqual(
            [len(trainable_names(mid)) for mid in (SMALL, LARGE)], [224, 392]
        )

    def test_time_and_replay(self):
        shards = [[{"id": 0}], [{"id": 1}]]
        seq = reconstruct(shards, [0, 100000] * 200, "0", 6, "local")
        self.assertEqual(seq[0]["role"], "REPLAY_TRAIN")
        self.assertEqual(seq[1]["role"], "LOCAL_TRAIN")
        with self.assertRaises(ValueError):
            reconstruct(shards, [100000] * 400, "0", 1, "local")
        example = {
            "conversations": [
                {"from": "human", "value": "Q"},
                {"from": "gpt", "value": "A"},
            ]
        }
        prompts = calibration_rows([[example] * 128], list(range(128)))
        self.assertEqual(len(prompts[-1]["row"]["conversations"]), 1)
        self.assertEqual(len(example["conversations"]), 2)

    def test_direction_and_mass(self):
        rng = torch.Generator().manual_seed(122)
        a = torch.randn(48, 5, generator=rng)
        b = torch.randn(48, 8, generator=rng)
        b[:, 0] = 0
        q = coupling(a, b)
        self.assertEqual(q.shape, (5, 8))
        self.assertTrue((q.sum(1) - 1 / 5).abs().max().item() <= 1e-6)
        self.assertTrue((q.sum(0) - 1 / 8).abs().max().item() <= 1e-6)
        qi = coupling(a[:, :3], b[:, :6])
        for x, y, h, w, m, n in [(q, qi, 8, 6, 5, 3), (q.T, qi.T, 5, 3, 8, 6)]:
            actual = transport(torch.ones(h, w), x, y)
            self.assertTrue(torch.allclose(actual, torch.ones(m, n), atol=1e-5))


if __name__ == "__main__":
    unittest.main()
