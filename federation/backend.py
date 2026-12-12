"""Standard single-LoRA model construction using the public FedMosaic backend."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import torch


def build_project_args(
    device: str,
    scenario: str,
    num_clients: int,
    runtime_mode: str = "crossarch_hot_sft",
):
    from configuration.VLM_config_new import DataArguments, ModelArguments, TrainingConfig

    if runtime_mode != "crossarch_hot_sft":
        raise ValueError(f"unsupported HOT reference runtime mode: {runtime_mode}")
    model_args = ModelArguments(
        model_name_or_path="thkim0305/llama3.2_1B_vl",
        model_type="llama3",
        version="llama3",
    )
    data_args = DataArguments(is_multimodal=True, image_aspect_ratio="pad", get_prompt=False)
    training_args = TrainingConfig(
        output_dir=str(Path.cwd() / "results" / "gcr_hot_backend"),
        mode=runtime_mode,
        note="gcr_hot",
        scenario=scenario,
        num_clients=num_clients,
        num_rounds=5,
        num_tasks=4,
        num_iter=100,
        is_continual=True,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        model_max_length=20000,
        bits=16,
        bf16=True,
        fp16=False,
        tf32=True,
        deepspeed=None,
        use_task_vector=False,
        gradient_checkpointing=False,
        dataloader_num_workers=0,
        lora_enable=True,
        lora_r=128,
        lora_alpha=256,
        lora_dropout=0.05,
        load_pretrained_lora=False,
        report_to=[],
    )
    # TrainingArguments resolves the actual torch device.  Refuse an accidental
    # CPU materialization when the caller requested CUDA.
    if device.startswith("cuda") and training_args.device.type != "cuda":
        raise RuntimeError(f"TrainingConfig did not resolve CUDA: {training_args.device}")
    return model_args, data_args, training_args


def load_sft_model(
    *, model_id: str, checkpoint: Path, scenario_name: str, num_clients: int
) -> tuple[torch.nn.Module, Any, Any, Any]:
    from utils.train_utils import get_VLMmodel

    if "vl" not in model_id.lower() or "llama3" not in model_id.lower():
        raise ValueError("Keep the public checkpoint folder name, e.g. llama3.2_1B_vl")
    model_args, data_args, training_args = build_project_args(
        "cuda:0", scenario_name, num_clients, runtime_mode="crossarch_hot_sft"
    )
    model_args.model_name_or_path = model_id
    model, tokenizer, processor, runtime_data_args = get_VLMmodel(
        model_args, training_args, {}, copy.deepcopy(data_args)
    )
    inner = processor.tokenizer
    inner.model_max_length = tokenizer.model_max_length
    if hasattr(inner, "init_kwargs"):
        inner.init_kwargs["model_max_length"] = tokenizer.model_max_length
    inner.padding_side = tokenizer.padding_side
    if inner.pad_token is None and tokenizer.pad_token is not None:
        inner.pad_token = tokenizer.pad_token
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state:
        raise ValueError("Expected empty adapter overlay for the pretrained model")

    current = model.state_dict()
    unexpected = sorted(set(state) - set(current))
    shape_bad = sorted(
        key for key in state if key in current and tuple(state[key].shape) != tuple(current[key].shape)
    )
    if unexpected or shape_bad:
        raise RuntimeError(f"SFT_CHECKPOINT_MODEL_MISMATCH:unexpected={unexpected[:5]}:shape={shape_bad[:5]}")
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(f"SFT_UNEXPECTED_KEYS:{incompatible.unexpected_keys[:5]}")
    model.eval().to(device=torch.device("cuda:0"), dtype=torch.bfloat16)
    return model, tokenizer, processor, runtime_data_args
