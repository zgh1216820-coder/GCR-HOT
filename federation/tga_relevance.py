"""TGA task summaries on the completed local-training exposures of a HOT round."""

import hashlib
import inspect
from pathlib import Path

from .protocol import SMALL

NATIVE_TRAINER = "federated_methods/fedmosaic.py"
NATIVE_SHA256 = "13360f177cdbcb38cc277d706d9285e29b5eed0ea0f5206468fe922e4867aced"
GRAD_FREQ = 10
ROW_RATIO = 0.4
NOISE_STD = 1e-4


def relevance_policy():
    return dict(
        representation_model=SMALL,
        representation_adapters="disabled",
        checkpoint="empty_overlay",
        label_source="current_completed_local_and_replay_train_exposures",
        grad_freq=GRAD_FREQ,
        sampling="native_optimizer_boundary_last_microbatch",
        gradient_ratio=ROW_RATIO,
        gradient_noise_type="gaussian",
        gradient_noise_std=NOISE_STD,
        rng="seed_client_round_independent_of_arm",
        previous_round_ema=0.5,
        score="mean_of_per_column_client_cosines",
        native_gradient_sha256=NATIVE_SHA256,
    )


def native_source_hashes():
    path = Path(NATIVE_TRAINER).resolve(strict=True)
    if hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest() != NATIVE_SHA256:
        raise ValueError("The native TGA gradient implementation changed")
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest()}


def sample_indices(steps, accumulation):
    """Mirror the intersection of the trainer's sampling grid and optimizer boundaries."""
    count = steps // GRAD_FREQ * accumulation
    if steps <= 0 or accumulation <= 0 or count == 0:
        raise ValueError("Too few local steps for native TGA sampling")
    size = steps * accumulation
    grid = {i * size // count for i in range(count)}
    return [start + accumulation - 1 for start in range(0, size, accumulation) if start in grid]


def cosine_scores(vectors, clients):
    import torch
    import torch.nn.functional as F

    if set(vectors) != set(clients) or clients != [str(i) for i in range(len(clients))] or not clients:
        raise ValueError("TGA similarity requires a summary for every registered client")
    stack = torch.stack([vectors[c] for c in clients])
    if stack.ndim != 3 or not stack.shape[1] or not stack.shape[2] or not torch.isfinite(stack).all():
        raise ValueError("Invalid TGA task summary")
    # The original trainer normalizes each column separately in its stored precision.
    similarities = []
    for column in range(stack.shape[-1]):
        unit = F.normalize(stack[:, :, column], dim=-1)
        similarities.append((unit @ unit.T).T)
    scores = torch.stack(similarities).mean(dim=0).float()
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite TGA similarity")
    return scores


def batch_gradient(model, language_model, batch, native_gradient):
    """Read the same two activations and supervised next-token positions as TGA."""
    from contextlib import ExitStack

    from .client import clean_batch

    arguments = clean_batch(batch)
    lower = language_model.model.layers[-1].mlp.down_proj
    norm = language_model.model.norm
    values = {}

    def save_input(name):
        def hook(module, inputs):
            values[name] = inputs[0]

        return hook

    with ExitStack() as hooks:
        hooks.enter_context(lower.register_forward_pre_hook(save_input("mlp")))
        hooks.enter_context(norm.register_forward_pre_hook(save_input("norm")))
        output = model(**dict(arguments, use_cache=False))
    labels = arguments["labels"]
    if (
        output.logits.shape[:2] != labels.shape
        or values["mlp"].shape[:2] != labels.shape
        or values["norm"].shape[:2] != labels.shape
    ):
        raise ValueError("The multimodal processor must supply labels on the expanded token sequence")
    shifted = labels[:, 1:]
    mask = shifted != -100
    if not mask.any():
        raise ValueError("Sample has no supervised next-token labels for TGA")
    gradient = native_gradient(
        output.logits[:, :-1][mask],
        shifted[mask],
        language_model.lm_head.weight,
        values["mlp"][:, :-1][mask],
        norm,
        values["norm"][:, :-1][mask],
    )
    return gradient[: int(gradient.shape[0] * ROW_RATIO)]


def collect_round(cfg, round_no, previous_vectors):
    import torch
    from federated_methods.fedmosaic import get_grad_penultimate

    from .client import load_model, read_batch, rt
    from .runtime import construction_rng, tensor_signature

    actual = Path(inspect.getsourcefile(inspect.unwrap(get_grad_penultimate))).resolve()
    identity = native_source_hashes()
    if str(actual) not in identity or cfg["source_hashes"].get(str(actual)) != identity[str(actual)]:
        raise ValueError("The loaded task-gradient operator must match the registered implementation")
    clients = sorted(cfg["clients"], key=int)
    if not 1 <= round_no <= cfg["rounds"] or set(previous_vectors or {}) != (
        set(clients) if round_no > 1 else set()
    ):
        raise ValueError("TGA history coverage does not match the completed round")
    specs = [cfg["clients"][c] for c in clients if cfg["clients"][c]["model_id"] == SMALL]
    if not specs or len({(s["checkpoint"], s["initialization_seed"]) for s in specs}) != 1:
        raise ValueError("All clients must use the same frozen 1B reference")
    reference = specs[0]
    overlay = torch.load(reference["checkpoint"], map_location="cpu", weights_only=True)
    if not isinstance(overlay, dict) or overlay:
        raise ValueError("TGA requires the unmodified shared reference checkpoint")
    vectors, receipts = {}, {}
    with construction_rng(cfg["seed"]), torch.no_grad():
        model, tok, processor, args = load_model(reference)
        language_model = model.base_model.language_model
        with model.disable_adapter():
            for cid in clients:
                spec = cfg["clients"][cid]
                path = spec["round_exposures"][str(round_no)]
                rows = read_batch(cfg, path)
                if len(rows) != spec["steps"] * spec["accumulation"] or any(
                    str(r["owner_client"]) != cid
                    or r["role"] not in ("LOCAL_TRAIN", "REPLAY_TRAIN")
                    or r["dataset_split"].upper() != "TRAIN"
                    for r in rows
                ):
                    raise ValueError("Unexpected source, split or size of TGA exposures")
                indices = sample_indices(spec["steps"], spec["accumulation"])
                seed = int(hashlib.sha256(f"tga/{cfg['seed']}/{cid}/{round_no}".encode()).hexdigest()[:8], 16)
                total = None
                with construction_rng(seed):
                    batches = rt.batches(
                        model, tok, processor, args, SMALL, [rows[i]["row"] for i in indices]
                    )
                    for _, batch in zip(indices, batches, strict=True):
                        grad = batch_gradient(model, language_model, batch, get_grad_penultimate)
                        noisy = grad + torch.randn_like(grad) * NOISE_STD
                        if total is None:
                            total = noisy
                        else:
                            total.add_(noisy)
                current = total.cpu() / len(indices)
                if round_no > 1:
                    before = previous_vectors[cid]
                    if (
                        before.shape != current.shape
                        or before.dtype != current.dtype
                        or before.device.type != "cpu"
                    ):
                        raise ValueError("Incompatible previous-round TGA summary")
                    current = (current + before) / 2
                vectors[cid] = current
                receipts[cid] = dict(
                    round=round_no,
                    owner=cid,
                    rows=indices,
                    replay_rows=sum(rows[i]["role"] == "REPLAY_TRAIN" for i in indices),
                    seed=seed,
                    exposure_sha256=cfg["input_hashes"][path],
                    reference_sha256=cfg["input_hashes"][reference["checkpoint"]],
                    summary_sha256=tensor_signature({"task_vector": current}),
                )
    return vectors, cosine_scores(vectors, clients), receipts
