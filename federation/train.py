"""All-client round barrier, durable commits and final native-evaluation handoff."""

import os
from pathlib import Path

import torch

from . import io as c
from . import runtime as rt
from .exchange import exchange
from .protocol import TGA_MODES
from .runtime import tensor_signature
from .storage import POLICY, trim_committed, write_round


def run_rounds(cfg, maps, local_step, receive_step, transport, task_summary_step=None):
    root = Path(cfg["output"])
    root.mkdir(parents=True, exist_ok=True)
    key = c.digest(cfg)
    c.atomic(root / "CONTRACT.json", cfg, immutable=True)
    if (root / "COMPLETED.json").exists():
        done = c.validate_commit(root)
        last = c.read(root / "R1_TRAINING_COMPLETE.json")
        if done["rounds"] != cfg["rounds"] or last["contract_sha256"] != key:
            raise ValueError("Completion belongs to a different run")
        return
    ids = sorted(cfg["clients"], key=int)
    use_tga = cfg.get("federation", {}).get("mode") in TGA_MODES
    if use_tga and task_summary_step is None:
        from .tga_relevance import collect_round

        task_summary_step = collect_round
    markers = sorted(root.glob("ROUND_*/ROUND_COMMIT.json"))
    state = None
    receivers = set(cfg["r1_receiver"]["clients"])
    for i, path in enumerate(markers, 1):
        marker = c.read(path)
        if (
            path.parent.name != f"ROUND_{i:03d}"
            or marker["round"] != i
            or marker["contract_sha256"] != key
            or sorted(marker["clients"], key=int) != ids
            or not marker["optimizer_scheduler_method_rng_complete"]
        ):
            raise ValueError("Broken round commit chain")
    if markers:
        last = len(markers)
        if last > cfg["rounds"]:
            raise ValueError("Extra committed rounds")
        trim_committed(root, last, cfg["rounds"], key)
        state = torch.load(
            markers[-1].parent / "ROUND_STATE.pt",
            map_location="cpu",
            mmap=os.name != "nt",
            weights_only=False,
        )
        if (
            state["round"] != last
            or state["contract_sha256"] != key
            or set(state["clients"]) != set(ids)
            or set(state["receiver"]) != receivers
        ):
            raise ValueError("Incomplete client or receiver checkpoint")
        if use_tga:
            server = state["server"]
            if server.get("summary_round") != last or set(server.get("task_vectors", {})) != set(ids):
                raise ValueError("Missing or stale TGA task-vector history")
        rt.set_rng(state["rng"])

    for round_no in range(len(markers) + 1, cfg["rounds"] + 1):
        records, updates, losses = {}, {}, {}
        for cid in ids:
            previous = state["clients"][cid] if state else None
            records[cid], updates[cid], losses[cid] = local_step(cfg, cid, previous, round_no)
        old_gates = state["receiver"] if state else {}
        previous_vectors = state["server"]["task_vectors"] if state and use_tga else None
        state = None
        server = {}
        task_scores = None
        if use_tga:
            vectors, task_scores, receipts = task_summary_step(cfg, round_no, previous_vectors)
            if set(vectors) != set(ids) or set(receipts) != set(ids):
                raise ValueError("Incomplete TGA round summary")
            server = dict(summary_round=round_no, task_vectors=vectors)
            for cid in ids:
                records[cid]["task_summary"] = receipts[cid]
            del previous_vectors

        def fit(client, record, gate, proposal):
            return receive_step(cfg, client, record, gate, proposal, round_no)

        gates = exchange(
            cfg, records, updates, old_gates, maps, transport, fit, round_no=round_no, task_scores=task_scores
        )
        for cid, record in records.items():
            record["committed_parameters_sha256"] = tensor_signature(record["parameters"])
        edge = next(iter(cfg["edges"].values()))
        state = dict(
            round=round_no,
            clients=records,
            receiver=gates,
            server=server,
            maps={
                "architecture_coupling": dict(
                    path=edge["map_path"], sha256=cfg["input_hashes"][edge["map_path"]]
                )
            },
            rng=rt.rng_state(),
            contract_sha256=key,
            logs=losses,
        )
        del updates
        write_round(root, state, cfg["clients"])
        trim_committed(root, round_no, cfg["rounds"], key)

    final = c.read(root / f"ROUND_{cfg['rounds']:03d}" / "ROUND_COMMIT.json")
    c.atomic(
        root / "R1_TRAINING_COMPLETE.json",
        dict(
            contract_sha256=key,
            round=cfg["rounds"],
            state_sha256=final["sha256"],
            official_evaluation="PENDING_SEPARATE_NATIVE_EVALUATION",
        ),
        immutable=True,
    )
    c.commit(
        root,
        [
            p
            for p in root.rglob("*")
            if p.is_file() and p.name != "COMPLETED.json" and not p.name.endswith(".tmp")
        ],
        rounds=cfg["rounds"],
    )


def train(cfg):
    from transformers import modeling_flash_attention_utils as flash

    from .client import local, receive
    from .runtime import transport

    if cfg["r1_checkpoint_policy"] != POLICY:
        raise ValueError("Unsupported checkpoint retention policy")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not hasattr(flash, "deterministic_g"):
        raise ValueError("Frozen Flash Attention deterministic interface required")
    flash.deterministic_g = True
    map_path = next(iter(cfg["edges"].values()))["map_path"]
    maps = torch.load(map_path, map_location="cpu", weights_only=False)["modules"]
    run_rounds(cfg, maps, local, receive, transport)
