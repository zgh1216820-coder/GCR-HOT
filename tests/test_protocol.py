"""Paper-specific protocol, input binding, and metric tests without model downloads."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from federation import io
from federation.__main__ import plan, register
from federation.evaluation import normalized_metric, score_prediction, summarize, unit_receipt
from federation.exchange import exchange
from federation.payload import LoRASnapshot, lora_round_delta
from federation.protocol import MODES, SCENES, SMALL, blueprint, graph, module_pairs
from federation.runtime import transport


class PublishedProtocol(unittest.TestCase):
    def test_bidirectional_coverage(self):
        for name, n, all_edges in (("DRAKE", 10, 48), ("HFLB", 9, 36)):
            for mode in MODES:
                p = plan(name, mode)
                self.assertEqual(p["candidate_edges"], all_edges)
                self.assertEqual(p["active_edges"], all_edges if mode == "full" else 2 * n)
                self.assertEqual(len(p["homogeneous_groups"]), 2 if mode == "full" else 0)
        self.assertEqual(len(module_pairs()), 8)
        self.assertEqual(len(blueprint("DRAKE")["clients"]["0"]["trainable_parameters"]), 224)
        self.assertEqual(len(blueprint("HFLB")["clients"]["2"]["trainable_parameters"]), 392)

    def test_round_payload_is_product_difference(self):
        a, b = torch.tensor([[1.0, 2.0]]), torch.tensor([[3.0], [4.0]])
        x = LoRASnapshot("default", 2.0, a, b)
        y = LoRASnapshot("default", 2.0, a + 1, b - 2)
        got = lora_round_delta(x, y)
        torch.testing.assert_close(got, 2 * ((b - 2) @ (a + 1) - b @ a))
        self.assertFalse(torch.equal(got, 2 * ((y.b - x.b) @ (y.a - x.a))))

    def test_full_same_model_factors_and_cross_model_writes(self):
        for name in SCENES:
            cfg = blueprint(name)
            for spec in cfg["clients"].values():
                spec["trainable_parameters"] = ["A", "B"]
            cfg["edges"], cfg["homogeneous_groups"] = graph(cfg, "full")
            cfg["federation"] = {"mode": "full"}
            records = {}
            deltas = {}
            pairs = module_pairs()
            maps = {key: dict(qin=torch.ones(3, 4), qout=torch.ones(1, 2)) for key in pairs}
            for cid, spec in cfg["clients"].items():
                small = spec["model_id"] == SMALL
                names = pairs.keys() if small else pairs.values()
                value = float(cid)
                deltas[cid] = {k: torch.full((1, 3) if small else (2, 4), value) for k in names}
                records[cid] = dict(
                    parameters={"A": torch.tensor(value), "B": torch.tensor(2 * value)}, injected={}
                )

            def fit(dst, record, old, proposal):
                return proposal, {}

            gates = exchange(cfg, records, deltas, {}, maps, transport, fit)
            for cid, spec in cfg["clients"].items():
                peers = [k for k, v in cfg["clients"].items() if v["model_id"] == spec["model_id"]]
                expected = sum(map(int, peers)) / len(peers)
                self.assertAlmostEqual(records[cid]["parameters"]["A"].item(), expected, places=5)
                self.assertAlmostEqual(records[cid]["parameters"]["B"].item(), 2 * expected, places=5)
                donors = set(cfg["clients"]) - set(peers)
                self.assertEqual(set(gates[cid]["donors"]), donors)
                for k, val in records[cid]["injected"].items():
                    self.assertEqual(val.shape, deltas[cid][k].shape)
                    torch.testing.assert_close(val, torch.full_like(val, sum(map(int, donors)) / len(donors)))

    def test_registered_inputs_and_optimizer_budget(self):
        cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as temp, patch("federation.__main__.sources", return_value={}):
            root = Path(temp).resolve()
            try:
                os.chdir(root)
                scene = "HFLB"
                base = blueprint(scene, str(root / "map.pt"), str(root / "cal.json"))
                io.atomic(root / "map.pt", {})
                io.atomic(root / "cal.json", [])
                io.atomic(root / "empty.pt", {})
                rows = []
                for key in ("probe", "fit", "local"):
                    io.atomic(root / key, [])
                for cid, spec in base["clients"].items():
                    base["r1_receiver"].setdefault("clients", {})[cid] = {
                        str(i): {k: str(root / k) for k in ("probe", "fit")} for i in range(1, 21)
                    }
                    spec.update(
                        round_exposures={str(i): str(root / "local") for i in range(1, 21)},
                        checkpoint=str(root / "empty.pt"),
                    )
                    rows.append(dict(client_id=int(cid), model_id=spec["model_id"], datasets=[{}] * 4))
                base["scenario_path"] = str(root / "scenarios" / (spec["scenario"] + ".json"))
                io.atomic(base["scenario_path"], rows)
                path = root / "inputs.json"
                io.atomic(path, base)
                for mode in MODES:
                    spec0 = register(scene, mode, path, root / mode, write=True)
                    self.assertEqual(spec0, register(scene, mode, path, root / mode))
                io.atomic(root / "probe", [{"row": {}}])
                with self.assertRaises(ValueError):
                    register(scene, "full", path, root / "full")
                base["clients"]["1"]["steps"] = 99
                io.atomic(path, base)
                with self.assertRaises(ValueError):
                    register(scene, "full", path, root / "full")
            finally:
                os.chdir(cwd)

    def test_native_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "pred.json"
            io.atomic(p, [dict(precision=0.25, recall=0.75, accuracy=0.88)])
            self.assertEqual(score_prediction(p, normalized_metric({"type": "multi-choice"})), 0.88)
            self.assertEqual(score_prediction(p, normalized_metric({})), 0.375)
            self.assertRaises(ValueError, score_prediction, p, "unknown")

    def test_task_average_then_client_average(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            units = {"a": {"owner": "0", "metric": "accuracy"}, "b": {"owner": "1", "metric": "accuracy"}}
            identity = {"test": "fixture"}
            for cid in ("0", "1"):
                home = root / ("client" + cid)
                io.atomic(home / "IDENTITY.json", dict(identity, client=cid))
                checks = {}
                for key, task in units.items():
                    target = home / key
                    score = 0.8 if task["owner"] == cid else 0.3
                    io.atomic(
                        target / f"client{cid}_round20_{key}.json",
                        [dict(sentence="A", gt_sentence="A"), dict(accuracy=score)],
                    )
                    receipt = unit_receipt(target, identity, cid, key, task, key, 1)
                    io.atomic(target / "COMMIT.json", receipt)
                    checks[key] = receipt
                io.atomic(home / "COMPLETE.json", checks)
            summarize(identity, units, root)
            values = io.read(root / "SELF_OTHERS.json")
            self.assertEqual(values["observed_units"], 4)
            self.assertEqual(values["client_macro"], {"Self": 0.8, "Others": 0.3})
