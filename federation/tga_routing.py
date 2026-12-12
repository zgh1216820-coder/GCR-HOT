"""Apply TGA admission to the opposite-architecture K/V donor pool.

tga_admission.py is the unmodified TGA tga/admission.py. The federation
adapter below binds its row, allowed client IDs, round and weighting policy.
"""

from types import SimpleNamespace

import torch

from .tga_admission import _tg_select_source_ids, _tg_sparse_softmax_weights


def decide(contract, scores, round_no):
    """Return decisions for all receivers after all clients complete round_no.

    Rows of scores correspond to receivers, columns to donors. Indices in both
    dimensions are the numeric client IDs. The producer binds these scores to
    the completed training round; this function only applies admission.
    """
    mode = contract["federation"]["mode"]
    if mode not in ("tga_weighted", "tga_uniform", "tga_random"):
        raise ValueError(f"Unknown TGA admission mode: {mode}")
    if type(round_no) is not int or not 1 <= round_no <= contract["rounds"]:
        raise ValueError("TGA admission requires a completed round in the contract")

    clients = contract["clients"]
    ids = [str(i) for i in range(len(clients))]
    if set(ids) != set(clients):
        raise ValueError("The TGA relevance matrix uses contiguous client IDs from 0")
    if (
        not isinstance(scores, torch.Tensor)
        or scores.device.type != "cpu"
        or not scores.is_floating_point()
        or scores.shape != (len(ids), len(ids))
    ):
        raise ValueError("Expected a square floating-point CPU matrix indexed by all client IDs")
    models = {cid: clients[cid]["model_id"] for cid in ids}
    families = {m: [int(c) for c in ids if models[c] == m] for m in set(models.values())}
    if len(families) != 2:
        raise ValueError("TGA-HOT requires the two registered model families")
    pools = {dst: [int(src) for src in ids if models[src] != models[dst]] for dst in ids}
    expected_edges = {(str(src), dst) for dst, pool in pools.items() for src in pool}
    edges = [(e["source"], e["target"]) for e in contract["edges"].values()]
    if len(edges) != len(expected_edges) or set(edges) != expected_edges:
        raise ValueError("Candidate graph differs from the bidirectional opposite-model pool")

    # Native TGA receives curr_round=0 before any local round; at this barrier
    # round_no local rounds have already completed, including their summaries.
    context = dict(curr_round=round_no, model_ids=families)
    args = SimpleNamespace(
        seed=contract["seed"],
        fedmosaic_tg_topk=2,
        fedmosaic_tg_min_sim=-1.0,
        fedmosaic_tg_source_scope="all",
        fedmosaic_tg_hetero_quota=0,
        softmax_temp=0.5,
        fedmosaic_tg_source_policy="random_matched" if mode == "tga_random" else "similarity",
        fedmosaic_tg_weight_policy="similarity_softmax" if mode == "tga_weighted" else "uniform",
    )
    decisions = {}
    for dst, pool in pools.items():
        receiver = int(dst)
        row = scores[receiver]
        if not torch.isfinite(row[pool]).all():
            raise ValueError(f"Nonfinite TGA score in the donor pool for receiver {dst}")
        donors = sorted(_tg_select_source_ids(row, pool, receiver, args, context))
        weights = _tg_sparse_softmax_weights(row, pool, receiver, args, context, selected_sources=donors)
        decisions[dst] = dict(
            round=round_no,
            donors=[str(src) for src in donors],
            weights=weights[donors].tolist(),
            scores={str(src): row[src].item() for src in pool},
            gate_fit=bool(donors),
        )
    return decisions
