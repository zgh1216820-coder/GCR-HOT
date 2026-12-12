"""Communication plans anchored to the paper's 1B/3B configurations."""

from .io import digest

SMALL = "thkim0305/llama3.2_1B_vl"
LARGE = "thkim0305/llama3.2_3B_vl"
TGA_MODES = ("tga_weighted", "tga_uniform", "tga_random")

MODES = (*TGA_MODES, "full")
SCENES = ("DRAKE", "HFLB")
MODELS = {"DRAKE": (10, (0, 1, 8, 9)), "HFLB": (9, (0, 1, 5))}
PREFIX = "base_model.model.language_model.model.layers"


def module_pairs():
    """Return the projection pairing, small receiver -> large sender."""
    return {
        f"{PREFIX}.{small}.self_attn.{key}_proj": f"{PREFIX}.{large}.self_attn.{key}_proj"
        for small, large in zip([4, 5, 6, 7], [7, 9, 11, 13])
        for key in ("k", "v")
    }


def trainable_names(model_id):
    layers = {SMALL: 16, LARGE: 28}[model_id]
    return [
        f"{PREFIX}.{layer}.{name}.lora_{factor}.default.weight"
        for layer in range(layers)
        for name in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        )
        for factor in ("A", "B")
    ]


def blueprint(scene, map_path="MAPS.pt", calibration_path="calibration.json"):
    count, small = MODELS[scene]
    clients = {}
    for i in range(count):
        mid = SMALL if i in small else LARGE
        clients[str(i)] = dict(
            model_id=mid,
            initialization_seed=1,
            steps=100,
            accumulation=4,
            scenario=f"{scene}_hetero_llava_llama_1B_3B",
            num_clients=count,
            trainable_parameters=trainable_names(mid),
            lr=2e-5,
            gradient_clip=1.0,
        )
    return dict(
        clients=clients,
        rounds=20,
        seed=1,
        map_path=map_path,
        calibration_path=calibration_path,
        r1_receiver=dict(lr=0.01, maximum=1.0, mode="gradient"),
        r1_group_budget=dict(probe=4, fit=4, diagnose=4),
    )


def federation_settings(base, scene, mode):
    if mode not in MODES:
        raise ValueError(f"Unknown communication mode: {mode}")
    settings = dict(
        schema=1,
        mode=mode,
        scene=scene,
        parent=digest(base),
        homogeneous="equal_factor_fedavg",
        cross_model="equal_donor_mean",
        map_policy="shared_frozen_architecture_joint",
        gate_rng="per_client_persistent",
    )
    if mode in TGA_MODES:
        from .tga_relevance import relevance_policy

        settings.update(
            schema=3,
            homogeneous="disabled",
            admission=mode,
            candidate_pool="all_opposite_model_clients",
            relevance="frozen_shared_1B_training_gradient_summary",
            summary_protocol=relevance_policy(),
            score="mean_of_column_cosines",
            summary_history="native_half_ema",
            selection_time="after_all_local_steps_before_any_receiver_write",
            first_exchange="after_round_1",
            last_exchange="before_native_final_evaluation",
            top_k=2,
            tie_break="ascending_numeric_client_id",
            min_similarity=-1.0,
            weighting="similarity_softmax" if mode == "tga_weighted" else "uniform",
            temperature=0.5,
            cross_model="selected_weighted_sum",
            source_policy="random_matched" if mode == "tga_random" else "similarity",
        )
    return settings


def graph(base, mode):
    if mode not in MODES:
        raise ValueError("Unknown topology")
    clients = base["clients"]
    forward = dict(
        modules=module_pairs(),
        input_reconstruction="legacy_target_average",
        map_path=base["map_path"],
        calibration_path=base["calibration_path"],
    )
    groups = {}
    for client in sorted(clients, key=int):
        groups.setdefault(clients[client]["model_id"], []).append(client)
    if set(groups) != {SMALL, LARGE}:
        raise ValueError("Unexpected model family")
    reverse_names = {src: dst for dst, src in forward["modules"].items()}
    if len(reverse_names) != len(forward["modules"]) or len(reverse_names) != 8:
        raise ValueError("Expected a bijective pairing of eight named K/V blocks")
    edges = {}
    for src, spec in clients.items():
        for dst, peer in clients.items():
            if spec["model_id"] == peer["model_id"]:
                continue
            reverse = spec["model_id"] == SMALL
            edges[f"{src}_to_{dst}"] = dict(
                source=src,
                target=dst,
                reverse=reverse,
                modules=reverse_names if reverse else forward["modules"],
                map_path=forward["map_path"],
                calibration_path=forward["calibration_path"],
                input_reconstruction=forward["input_reconstruction"],
            )
    homogeneous = []
    if mode == "full":
        for members in groups.values():
            names = sorted(clients[members[0]]["trainable_parameters"])
            if not names or any(sorted(clients[c]["trainable_parameters"]) != names for c in members):
                raise ValueError("Same-architecture participants must expose identical parameter names")
            homogeneous.append(dict(clients=members, shared_parameters=names))
    return edges, homogeneous
