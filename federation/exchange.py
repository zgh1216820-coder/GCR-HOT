"""Synchronous same-model FedAvg and cross-model transport from frozen local deltas."""

import math

import torch

from .protocol import TGA_MODES


def average_peers(updates, peers, names, weights=None):
    if not peers or len(peers) != len(set(peers)):
        raise ValueError("Expected distinct source clients")
    expected = set(names)
    if not expected or any(set(updates[c]) != expected for c in peers):
        raise ValueError("Incomplete outgoing K/V payload")
    if weights is not None and (
        len(weights) != len(peers)
        or any(not math.isfinite(w) or w <= 0 for w in weights)
        or not math.isclose(math.fsum(weights), 1.0, rel_tol=1e-6)
    ):
        raise ValueError("Selected donors and normalized positive weights must match")
    result = {}
    for name in sorted(expected):
        reference = updates[peers[0]][name]
        total = torch.zeros_like(reference, dtype=torch.float32)
        for index, client in enumerate(peers):
            value = updates[client][name]
            if value.shape != total.shape or value.dtype != torch.float32 or not torch.isfinite(value).all():
                raise ValueError(f"Invalid donor block {client}/{name}")
            total.add_(value, alpha=weights[index] if weights is not None else 1.0)
        result[name] = total if weights is not None else total.div_(len(peers))
    return result


def average_adapters(records, groups):
    for group in groups:
        members = group["clients"]
        for name in group["shared_parameters"]:
            first = records[members[0]]["parameters"][name]
            total = torch.zeros_like(first, dtype=torch.float32)
            for client in members:
                value = records[client]["parameters"][name]
                if (
                    value.shape != first.shape
                    or value.dtype != first.dtype
                    or not torch.isfinite(value).all()
                ):
                    raise ValueError(f"Incompatible same-model parameter {client}/{name}")
                total.add_(value)
            average = total.div_(len(members)).to(first.dtype)
            for client in members:
                records[client]["parameters"][name] = average.clone()


def candidate(edge, donor_mean, maps, transport):
    result = {}
    for dst, src in edge["modules"].items():
        # The archived coupling is keyed by the small model's projection.
        pair = maps[src if edge["reverse"] else dst]
        qout, qin = pair["qout"], pair["qin"]
        if edge["reverse"]:
            qout, qin = qout.T, qin.T
        result[dst] = transport(donor_mean[src], qout, qin, input_reconstruction=edge["input_reconstruction"])
    return result


def exchange(contract, records, updates, previous_gates, maps, transport, fit, round_no=1, task_scores=None):
    """All outgoing deltas exist before any aggregation or target writes."""
    mode = contract.get("federation", {}).get("mode")
    if mode in TGA_MODES and contract["homogeneous_groups"]:
        raise ValueError("Personalized modes keep local LoRA factors on their owner")
    decisions = None
    if mode in TGA_MODES:
        from .tga_routing import decide

        decisions = decide(contract, task_scores, round_no)
    average_adapters(records, contract["homogeneous_groups"])
    by_target = {}
    for edge in contract["edges"].values():
        by_target.setdefault(edge["target"], []).append(edge)
    proposals = {}
    gates = {}
    for dst, incoming in by_target.items():
        edge = incoming[0]
        for other in incoming[1:]:
            if any(other[k] != edge[k] for k in ("modules", "map_path", "input_reconstruction", "reverse")):
                raise ValueError("A shared-map mean requires the same transport operator for all peers")
        weights = None
        if decisions is not None:
            decision = decisions[dst]
            records[dst]["source_selection"] = decision
            peers = tuple(decision["donors"])
            weights = decision.get("weights")
            if not peers:
                raise ValueError("Expected selected sources")
        else:
            peers = tuple(sorted((e["source"] for e in incoming), key=int))
        # Transport is linear. Only dense, equal-weight proposals can share this cache.
        cache_key = (
            peers,
            edge["map_path"],
            edge["reverse"],
            tuple(sorted(edge["modules"].items())),
            edge["input_reconstruction"],
        )
        if decisions is not None or cache_key not in proposals:
            mean = average_peers(updates, peers, edge["modules"].values(), weights)
            proposal = candidate(edge, mean, maps, transport)
            if decisions is None:
                proposals[cache_key] = proposal
            del mean
        else:
            proposal = proposals[cache_key]
        injected, gate = fit(dst, records[dst], previous_gates.get(dst), proposal)
        records[dst]["injected"] = injected
        gates[dst] = dict(gate, donors=list(peers))
    return gates
