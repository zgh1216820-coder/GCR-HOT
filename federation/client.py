"""Local AdamW and supervised reception of projected donor updates."""

import random
from pathlib import Path

import numpy as np
import torch

from . import io as c
from . import runtime as rt
from .payload import lora_round_delta, snapshot_lora
from .receiver import apply_receiver_step, learn_gate
from .runtime import clean_batch, coefficient_hooks, construction_rng, module_index, tensor_signature


def cpu(value):
    if torch.is_tensor(value):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, dict):
        return {k: cpu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu(v) for v in value)
    return value


def load_model(spec):
    from .backend import load_sft_model

    torch.set_num_threads(4)
    with construction_rng(spec["initialization_seed"]):
        model, tokenizer, processor, args = load_sft_model(
            model_id=spec.get("model_path") or spec["model_id"],
            checkpoint=Path(spec["checkpoint"]),
            scenario_name=spec["scenario"],
            num_clients=spec["num_clients"],
        )
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model.eval()
    model.requires_grad_(False)
    return model, tokenizer, processor, args


def restore(named, values):
    with torch.no_grad():
        for name, value in values.items():
            param = named[name]
            if param.shape != value.shape or param.dtype != value.dtype:
                raise ValueError(f"Incompatible checkpoint parameter {name}")
            param.copy_(value)


def read_batch(contract, path):
    if c.file_hash(path) != contract["input_hashes"][path]:
        raise ValueError(f"Training data changed: {path}")
    return c.read(path)


def local(contract, client, previous, round_no):
    spec = contract["clients"][client]
    model, tok, processor, args = load_model(spec)
    device = next(model.parameters()).device
    named = dict(model.named_parameters())
    trainable = {k: named[k].requires_grad_(True) for k in spec["trainable_parameters"]}
    optimizer = torch.optim.AdamW(trainable.values(), lr=spec["lr"], weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    if previous is not None:
        if set(previous["parameters"]) != set(trainable):
            raise ValueError("Incomplete client parameters in checkpoint")
        restore(named, previous["parameters"])
        optimizer.load_state_dict(cpu(previous["optimizer"]))
        scheduler.load_state_dict(previous["scheduler"])
        rt.set_rng(previous["rng"])
    else:
        seed = contract["seed"] + int(client)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    start_hash = tensor_signature(trainable)
    modules = module_index(model)
    source_names = sorted(
        {n for e in contract["edges"].values() if e["source"] == client for n in e["modules"].values()}
    )
    before = {n: snapshot_lora(modules[n]) for n in source_names}
    prior = previous["injected"] if previous is not None else {}
    hooks = {n: modules[n] for n in prior}
    deltas = {n: v.to(device) for n, v in prior.items()}
    exposure = spec["round_exposures"][str(round_no)]
    rows = read_batch(contract, exposure)
    if len(rows) != spec["steps"] * spec["accumulation"] or any(
        str(r["owner_client"]) != client
        or r["role"] not in ("LOCAL_TRAIN", "REPLAY_TRAIN")
        or r["dataset_split"].upper() != "TRAIN"
        for r in rows
    ):
        raise ValueError("Unexpected local exposure owner, role or budget")
    batches = iter(rt.batches(model, tok, processor, args, spec["model_id"], [r["row"] for r in rows]))
    losses = []
    with coefficient_hooks(hooks, deltas, torch.ones(len(hooks), device=device)):
        for step in range(spec["steps"]):
            optimizer.zero_grad(set_to_none=True)
            total = 0.0
            for _ in range(spec["accumulation"]):
                loss = (
                    model(**dict(clean_batch(next(batches)), use_cache=False)).loss.float()
                    / spec["accumulation"]
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite local loss")
                loss.backward()
                total += loss.detach().item()
            torch.nn.utils.clip_grad_norm_(trainable.values(), spec["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            losses.append(total)
            if (step + 1) % 10 == 0:
                c.atomic(
                    Path(contract["output"]) / "TRAIN_PROGRESS.json",
                    dict(round=round_no, client=client, step=step + 1, phase="local", loss=total),
                )
    delta = {n: lora_round_delta(before[n], snapshot_lora(modules[n])) for n in source_names}
    weights = cpu(trainable)
    record = dict(
        parameters=weights,
        optimizer=cpu(optimizer.state_dict()),
        scheduler=cpu(scheduler.state_dict()),
        rng=rt.rng_state(),
        injected=prior,
        round=round_no,
        cursor=len(rows),
        start_parameters_sha256=start_hash,
        local_end_parameters_sha256=tensor_signature(weights),
        exposure_sha256=contract["input_hashes"][exposure],
        checkpoint_sha256=contract["input_hashes"][spec["checkpoint"]],
        initialization_seed=spec["initialization_seed"],
    )
    if delta:
        record["outgoing_delta_sha256"] = tensor_signature(delta)
        record["outgoing_norms"] = {n: value.norm().item() for n, value in delta.items()}
    return record, delta, losses


def receive(contract, client, record, previous_gate, proposal, round_no):
    spec = contract["clients"][client]
    model, tok, processor, args = load_model(spec)
    restore(dict(model.named_parameters()), record["parameters"])
    # Local and gate optimizers have independent random streams across clients.
    rt.set_rng(record["rng"] if previous_gate is None else previous_gate["gate_rng"])
    device = next(model.parameters()).device
    modules = module_index(model)
    delta = {k: v.to(device) for k, v in proposal.items()}
    prior = {k: v.to(device) for k, v in record["injected"].items()}
    names = sorted(delta)
    selected = {k: modules[k] for k in names}
    ones = torch.ones(len(names), device=device)

    def objective(batch, coefficients):
        combined = apply_receiver_step(prior, delta, coefficients)
        with coefficient_hooks(selected, combined, ones):
            return model(**dict(clean_batch(batch), use_cache=False)).loss.float()

    receiver = contract["r1_receiver"]
    paths = receiver["clients"][client][str(round_no)]
    batches = {}
    for role in ("probe", "fit", "diagnose"):
        if role == "diagnose" and role not in paths:
            continue
        rows = read_batch(contract, paths[role])
        if len(rows) != contract["r1_group_budget"][role] or any(
            str(r["owner_client"]) != client
            or r["role"] != "LOCAL_TRAIN"
            or r["dataset_split"].upper() != "TRAIN"
            for r in rows
        ):
            raise ValueError("Unexpected receiver supervision")
        batches[role] = rt.batches(model, tok, processor, args, spec["model_id"], [r["row"] for r in rows])
    diagnostic_seed = int(c.digest([contract["seed"], client, round_no, "r1_feature_permutation"])[:15], 16)
    prior_gate = (
        None if previous_gate is None else dict(previous_gate, optimizer=cpu(previous_gate["optimizer"]))
    )
    alpha, gate = learn_gate(
        names,
        "gradient",
        receiver["maximum"],
        objective,
        batches["probe"],
        batches["fit"],
        prior_gate,
        receiver["lr"],
        device,
        permutation_seed=diagnostic_seed,
        diagnostic_batches=batches.get("diagnose"),
    )
    gate.update(
        diagnostic_examples=contract["r1_group_budget"]["diagnose"] if "diagnose" in batches else 0,
        gate_rng=rt.rng_state(),
        proposal_norms={k: delta[k].norm().item() for k in names},
        injected_norms={k: (alpha[i] * delta[k]).norm().item() for i, k in enumerate(names)},
        **{role + "_sha256": contract["input_hashes"][paths[role]] for role in batches},
    )
    return cpu(apply_receiver_step(prior, delta, alpha)), cpu(gate)
