"""CPU checks connecting native admission to transport, gates and round storage."""

import tempfile
import unittest
from pathlib import Path

import torch

from federation.exchange import exchange
from federation.protocol import SCENES, SMALL, TGA_MODES, blueprint, federation_settings, graph, module_pairs
from federation.runtime import transport


class TGAIntegration(unittest.TestCase):
    transport = staticmethod(transport)

    def setup_scene(self, scene, mode):
        base = blueprint(scene)
        edges, groups = graph(base, mode)
        cfg = dict(
            base, edges=edges, homogeneous_groups=groups, federation=federation_settings(base, scene, mode)
        )
        cfg["r1_receiver"] = dict(base["r1_receiver"], clients=dict.fromkeys(base["clients"], {}))
        forward = dict(modules=module_pairs())
        q = torch.tensor([[2.0, 3.0, 1.0], [1.0, 5.0, 2.0]])
        maps = {n: dict(qout=q, qin=q) for n in forward["modules"]}
        changes = {}
        for cid, spec in base["clients"].items():
            small = spec["model_id"] == SMALL
            width = 2 if small else 3
            names = forward["modules"].keys() if small else forward["modules"].values()
            pattern = torch.arange(width**2, dtype=torch.float32).view(width, width) + 1
            changes[cid] = {name: pattern * (int(cid) + 1) for name in names}
        return cfg, maps, changes

    def test_candidate_weights_and_directions_in_both_scenarios(self):
        for scene in SCENES:
            for mode in TGA_MODES:
                with self.subTest(scene=scene, mode=mode):
                    cfg, maps, changes = self.setup_scene(scene, mode)
                    ids = list(changes)
                    # Distinct rows have overlapping pools but different weights.
                    cells = torch.arange(len(ids), dtype=torch.float32)
                    scores = torch.cos(cells[:, None] - cells[None, :])
                    records = {c: dict(parameters={}, injected={}) for c in ids}

                    def fit(cid, rec, previous, proposal):
                        decision = rec["source_selection"]
                        self.assertEqual(len(decision["donors"]), 2)
                        edges = [cfg["edges"][f"{s}_to_{cid}"] for s in decision["donors"]]
                        for dst, src in edges[0]["modules"].items():
                            expected = torch.zeros_like(proposal[dst])
                            for e, w in zip(edges, decision["weights"]):
                                joint = maps[src if e["reverse"] else dst]
                                a, b = joint["qout"], joint["qin"]
                                if e["reverse"]:
                                    a, b = a.T, b.T
                                a, b = a / a.sum(1, keepdim=True), b / b.sum(1, keepdim=True)
                                expected += w * (a @ changes[e["source"]][src] @ b.T)
                            torch.testing.assert_close(proposal[dst], expected)
                        return proposal, {}

                    gates = exchange(cfg, records, changes, {}, maps, self.transport, fit, task_scores=scores)
                    self.assertEqual(set(gates), set(ids))

    def test_interrupted_round_restores_summary_gate_and_local_overlay(self):
        from federation.train import run_rounds

        cfg, maps, changes = self.setup_scene("HFLB", "tga_weighted")
        cfg["rounds"] = 2
        cfg["input_hashes"] = {"MAPS.pt": "synthetic"}
        completed = set()

        def local(_cfg, cid, previous, r):
            completed.add((cid, r))
            return (
                dict(
                    parameters={"p": torch.tensor([float(r)])},
                    injected=previous["injected"] if previous else {},
                    round=r,
                ),
                changes[cid],
                [0.0],
            )

        def summary(_cfg, r, prev):
            self.assertTrue(all((c, r) in completed for c in changes))
            if r == 1:
                self.assertIsNone(prev)
            else:
                self.assertEqual(set(prev), set(changes))
                self.assertTrue(all(v.item() == 1 for v in prev.values()))
            n = len(changes)
            scores = torch.eye(n) + torch.arange(n).float().expand(n, n) / (r * n)
            return (
                {c: torch.full((1, 1), float(r)) for c in changes},
                scores,
                {c: dict(round=r) for c in changes},
            )

        def fit(_cfg, cid, rec, prev, proposal, r):
            self.assertEqual(prev is None, r == 1)
            if prev:
                self.assertEqual(prev["round"], r - 1)
            return {k: v + rec["injected"].get(k, 0) for k, v in proposal.items()}, dict(round=r)

        def fail(_cfg, r, prev):
            if r == 2:
                raise InterruptedError("interrupted before summary commit")
            return summary(_cfg, r, prev)

        with tempfile.TemporaryDirectory() as tmp:
            results = []
            for name in ("continuous", "interrupted"):
                variant = dict(cfg, output=str(Path(tmp) / name))
                if name == "interrupted":
                    with self.assertRaises(InterruptedError):
                        run_rounds(variant, maps, local, fit, self.transport, fail)
                    completed.clear()
                run_rounds(variant, maps, local, fit, self.transport, summary)
                path = Path(variant["output"]) / "ROUND_002/ROUND_STATE.pt"
                results.append(torch.load(path, map_location="cpu", weights_only=False))
            left, right = results
            self.assertEqual(right["server"]["summary_round"], 2)
            for cid in changes:
                self.assertEqual(left["receiver"][cid], right["receiver"][cid])
                a, b = left["clients"][cid], right["clients"][cid]
                self.assertEqual(a["source_selection"], b["source_selection"])
                self.assertEqual(b["task_summary"]["round"], 2)
                for key in changes[cid]:
                    torch.testing.assert_close(a["injected"][key], b["injected"][key], rtol=0, atol=0)
