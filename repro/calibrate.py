"""Calibrate both axes of the K/V channel couplings before federated training."""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
from pathlib import Path

import torch


def coupling(target, source, epsilon=0.1, tolerance=1e-6, iterations=50_000):
    """Uniform balanced transport. Rows index 1B channels, columns index 3B channels."""
    if (
        target.ndim != 2
        or source.ndim != 2
        or len(target) != len(source)
        or len(target) < 2
    ):
        raise ValueError("Need matched observations of both models")
    if epsilon <= 0 or tolerance <= 0 or iterations < 100:
        raise ValueError("Invalid Sinkhorn parameters")

    def normed(features):
        x = features.double()
        if not torch.isfinite(x).all():
            raise ValueError("Nonfinite calibration activations")
        x = x - x.mean(0)
        return x / x.norm(dim=0).clamp_min(1e-30)

    cost = 1 - normed(target).T @ normed(source)
    a, b = [cost.new_full((dim,), 1.0 / dim) for dim in cost.shape]
    a, b = a / a.sum(), b / b.sum()
    # Shifting row and column potentials preserves the balanced solution.
    cost = cost - cost.min(1, keepdim=True).values
    cost = cost - cost.min(0, keepdim=True).values
    temperature = max(epsilon, float(cost.max() - cost.min()) / 8)
    temperatures = []
    for _ in range(7):
        if temperature <= epsilon:
            break
        temperatures.append(temperature)
        temperature = max(epsilon, temperature / 4)
    temperatures.append(epsilon)
    f, g = torch.zeros_like(a), torch.zeros_like(b)
    used = 0
    for i, temp in enumerate(temperatures):
        budget = (
            iterations - used
            if i == len(temperatures) - 1
            else max(10, iterations // (10 * len(temperatures)))
        )
        kernel = -cost / temp
        u, v = f / temp, g / temp
        for step in range(budget):
            u = a.log() - torch.logsumexp(kernel + v[None, :], dim=1)
            v = b.log() - torch.logsumexp(kernel + u[:, None], dim=0)
            if step % 10 == 0 or step == budget - 1:
                plan = torch.exp(kernel + u[:, None] + v[None, :])
                error = max(
                    (plan.sum(1) - a).abs().max().item(),
                    (plan.sum(0) - b).abs().max().item(),
                )
                if error <= tolerance:
                    break
        used += step + 1
        f, g = u * temp, v * temp
    if not torch.isfinite(plan).all() or error > tolerance:
        raise ArithmeticError(f"Unconverged transport, marginal error {error:g}")
    return plan


def capture(spec, names, examples):
    from federation.client import load_model
    from federation.runtime import generate

    model, tok, proc, args = load_model(spec)
    modules = dict(model.named_modules())
    outputs = {n: {"qin": [], "qout": []} for n in names}
    visited = set()

    def hook(name):
        def collect(module, inputs, value):
            if name in visited:
                return
            visited.add(name)
            hidden = value[0] if isinstance(value, (tuple, list)) else value
            for axis, tensor in (("qin", inputs[0]), ("qout", hidden)):
                outputs[name][axis].append(tensor[0, -1].detach().float().cpu())

        return collect

    handles = []
    try:
        for name in names:
            handles.append(modules[name].register_forward_hook(hook(name)))
        for item in examples:
            if item["role"] != "CAL" or item["dataset_split"] != "TRAIN":
                raise ValueError("Only use the reserved calibration prompts")
            prompt = copy.deepcopy(item["row"])
            first = prompt["conversations"][0]
            if first["from"] not in ("user", "human"):
                raise ValueError("Missing user prompt")
            prompt["conversations"] = [first, {"from": "gpt", "value": ""}]
            visited.clear()
            generate(model, tok, proc, args, prompt, 1)
            if visited != set(names):
                raise RuntimeError("Missing K/V responses")
    finally:
        for handle in handles:
            handle.remove()
    return {
        n: {k: torch.stack(v) for k, v in axes.items()} for n, axes in outputs.items()
    }


def calibrate(inputs, gpu):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    from federation.protocol import module_pairs, SMALL, LARGE

    setup = json.loads(inputs.read_bytes())
    path = Path(setup["map_path"])
    if path.exists():
        raise FileExistsError(f"Frozen mapping already exists at {path}")
    rows = json.loads(Path(setup["calibration_path"]).read_bytes())
    if len(rows) != 128:
        raise ValueError("Need the 128 reserved image groups")
    pairs = module_pairs()
    if len(pairs) != 8:
        raise ValueError("Expected K,V in four layers")
    reps = {}
    for cid, mid, names in [
        ("1", SMALL, list(pairs)),
        ("2", LARGE, list(pairs.values())),
    ]:
        spec = setup["clients"][cid]
        if spec["model_id"] != mid:
            raise ValueError("Unexpected reference architecture")
        reps[cid] = capture(spec, names, rows)
        gc.collect()
        torch.cuda.empty_cache()
    maps = {}
    for small, large in pairs.items():
        maps[small] = {
            axis: coupling(reps["1"][small][axis], reps["2"][large][axis])
            for axis in ("qin", "qout")
        }
    with path.open("xb") as f:
        torch.save({"modules": maps}, f)
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    options = parser.parse_args()
    calibrate(options.inputs, options.gpu)
