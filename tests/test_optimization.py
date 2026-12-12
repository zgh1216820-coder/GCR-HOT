"""CPU regression checks for independent client and gate optimizer checkpoints."""

import copy
import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn


class LoRALinear(nn.Module):
    """Minimal PEFT-compatible block for exercising CPU optimizer replay."""

    def __init__(self, base, adapter_name, r, lora_alpha, lora_dropout):
        super().__init__()
        self.base_layer = base
        self.lora_A = nn.ModuleDict({adapter_name: nn.Linear(3, r, bias=False)})
        self.lora_B = nn.ModuleDict({adapter_name: nn.Linear(r, 3, bias=False)})
        self.lora_dropout = nn.ModuleDict({adapter_name: nn.Dropout(lora_dropout)})
        self.active_adapters = [adapter_name]
        self.scaling = {adapter_name: lora_alpha / r}
        self.merged = self.disable_adapters = self.fan_in_fan_out = False

    def forward(self, x):
        return self.base_layer(x) + self.scaling["default"] * self.lora_B["default"](
            self.lora_A["default"](x)
        )


NAMES = ["fixture.layers.0.k_proj", "fixture.layers.0.v_proj"]


class SmallModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(
            LoRALinear(
                nn.Linear(3, 3, bias=False), adapter_name="default", r=2, lora_alpha=4, lora_dropout=0.0
            )
            for _ in NAMES
        )

    def forward(self, x, use_cache=False):
        return SimpleNamespace(loss=sum(block(x) for block in self.blocks).square().mean())


def load_fixture_model(spec):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        return SmallModel().eval().requires_grad_(False), None, None, None


def rows(cfg, path):
    return [
        dict(owner_client="1", role="LOCAL_TRAIN", dataset_split="TRAIN", row={"x": torch.eye(3)})
        for _ in range(4)
    ]


class CheckpointReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from federation import client

        cls.client = client

    def setUp(self):
        for fn, impl in (
            ("load_model", load_fixture_model),
            ("module_index", lambda model: dict(zip(NAMES, model.blocks))),
            ("read_batch", rows),
            ("clean_batch", lambda batch: batch),
        ):
            self.enter_patch(self.client, fn, impl)
        self.enter_patch(
            self.client.rt, "batches", lambda model, tok, proc, args, model_id, examples: iter(examples)
        )
        model = load_fixture_model({})[0]
        spec = dict(
            trainable_parameters=[k for k, _ in model.named_parameters() if "lora_" in k],
            lr=0.001,
            steps=2,
            accumulation=2,
            gradient_clip=1.0,
            checkpoint="fixture",
            initialization_seed=1,
            round_exposures={"1": "local", "2": "local"},
            model_id="tiny",
        )
        roles = ("probe", "fit", "diagnose")
        paths = {k: k for k in roles}
        gate = {"clients": {"1": {"1": paths, "2": paths}}, "lr": 0.01, "maximum": 1.0}
        self.cfg = dict(
            clients={"1": spec},
            seed=1,
            input_hashes=dict(paths, fixture="fixture", local="local"),
            edges={"out": {"source": "1", "modules": dict(zip(NAMES, NAMES))}},
            r1_receiver=gate,
            r1_group_budget=dict.fromkeys(roles, 4),
        )

    def enter_patch(self, obj, name, implementation):
        context = patch.object(obj, name, implementation)
        context.start()
        self.addCleanup(context.stop)

    def test_local_adam_replay(self):
        first, _, _ = self.client.local(self.cfg, "1", None, 1)
        second, outgoing, _ = self.client.local(self.cfg, "1", first, 2)
        replay, repeat_outgoing, _ = self.client.local(self.cfg, "1", first, 2)
        self.assertEqual(first["optimizer"]["state"][0]["step"].item(), 2)
        self.assertEqual(second["optimizer"]["state"][0]["step"].item(), 4)
        self.assertEqual(second["local_end_parameters_sha256"], replay["local_end_parameters_sha256"])
        for key in NAMES:
            self.assertTrue(torch.equal(outgoing[key], repeat_outgoing[key]))

    def test_receiver_adam_replay(self):
        proposal = {k: torch.eye(3) * (i + 1) * 0.1 for i, k in enumerate(NAMES)}
        model = load_fixture_model({})[0]
        weights = {k: p.detach().clone() for k, p in model.named_parameters() if "lora_" in k}
        record = dict(parameters=weights, rng=self.client.rt.rng_state(), injected={})
        record["injected"], first = self.client.receive(self.cfg, "1", record, None, proposal, 1)
        second, gate = self.client.receive(self.cfg, "1", record, first, proposal, 2)
        replay, replay_gate = self.client.receive(self.cfg, "1", record, first, proposal, 2)
        self.assertEqual(first["optimizer"]["state"][0]["step"].item(), 4)
        self.assertEqual(gate["optimizer_steps"], 8)
        self.assertEqual(replay_gate["optimizer_steps"], 8)
        for key in NAMES:
            self.assertTrue(torch.equal(second[key], replay[key]))

    def assert_rng_equal(self, left, right):
        self.assertEqual(left["python"], right["python"])
        np.testing.assert_equal(left["numpy"], right["numpy"])
        self.assertTrue(torch.equal(left["torch_cpu"], right["torch_cpu"]))
        self.assertEqual(len(left["torch_cuda"]), len(right["torch_cuda"]))
        for a, b in zip(left["torch_cuda"], right["torch_cuda"]):
            self.assertTrue(torch.equal(a, b))

    def test_optional_diagnosis_preserves_fit_and_random_stream(self):
        def jittered_batches(model, tok, proc, args, model_id, examples):
            for example in examples:
                multiplier = random.random() + np.random.random() + torch.rand(()).item()
                yield {"x": example["x"] * multiplier}

        self.enter_patch(self.client.rt, "batches", jittered_batches)
        rng_state = self.client.rt.rng_state
        self.addCleanup(self.client.rt.set_rng, rng_state())
        proposal = {k: torch.eye(3) * (i + 1) * 0.1 for i, k in enumerate(NAMES)}
        model = load_fixture_model({})[0]
        params = {k: v.detach().clone() for k, v in model.named_parameters() if "lora_" in k}
        record = dict(parameters=params, rng=rng_state(), injected={})
        record["injected"], initial = self.client.receive(self.cfg, "1", record, None, proposal, 1)
        start = copy.deepcopy(initial["gate_rng"])
        streams, gates, updates = [], [], []
        for diagnose in (True, False):
            cfg = copy.deepcopy(self.cfg)
            if not diagnose:
                cfg["r1_receiver"]["clients"]["1"]["2"].pop("diagnose")
            self.client.rt.set_rng(start)
            self.assert_rng_equal(rng_state(), start)
            update, gate = self.client.receive(cfg, "1", record, initial, proposal, 2)
            streams.append(rng_state())
            self.assert_rng_equal(gate["gate_rng"], streams[-1])
            self.assertEqual(gate["diagnostic_examples"], 4 if diagnose else 0)
            self.assertEqual("prior_diagnosis" in gate, diagnose)
            updates.append(update)
            gates.append(gate)
        self.assert_rng_equal(streams[0], streams[1])
        self.assertFalse(torch.equal(start["torch_cpu"], streams[0]["torch_cpu"]))
        self.assert_rng_equal(start, initial["gate_rng"])
        torch.testing.assert_close(updates[0], updates[1], rtol=0, atol=0)
        for key in ("coefficients", "gate"):
            torch.testing.assert_close(gates[0][key], gates[1][key], rtol=0, atol=0)
        torch.testing.assert_close(
            gates[0]["optimizer"]["state"], gates[1]["optimizer"]["state"], rtol=0, atol=0
        )
        self.assertEqual(gates[0]["optimizer"]["param_groups"], gates[1]["optimizer"]["param_groups"])


if __name__ == "__main__":
    unittest.main()
