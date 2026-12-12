"""Runtime shared by map calibration, training, and evaluation."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import random
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn


def rng_state():
    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch_cpu=torch.get_rng_state(),
        torch_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    )


def set_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"]:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


@contextlib.contextmanager
def construction_rng(seed):
    import random

    import numpy as np
    import torch

    saved = rng_state()
    try:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        yield
    finally:
        set_rng(saved)


def tensor_signature(values):
    import torch

    digest = hashlib.sha256()
    for name, value in sorted(values.items()):
        tensor = value.detach().cpu().contiguous()
        header = json.dumps([name, str(tensor.dtype), list(tensor.shape)], separators=(",", ":")).encode()
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        # 保留BF16原始字节，不转成Python浮点列表或巨型JSON。
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def move_batch(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in batch.items():
        if key in {"prompt", "image_file"}:
            continue
        if torch.is_tensor(value):
            value = value.to(device)
            if value.is_floating_point():
                value = value.to(torch.bfloat16)
        elif isinstance(value, list) and value and all(torch.is_tensor(item) for item in value):
            value = [item.to(device=device, dtype=torch.bfloat16) for item in value]
        result[key] = value
    return result


def batches(model, tok, proc, da, mid, rows):
    from torch.utils.data import DataLoader
    from utils.train_utils import make_supervised_data_module

    dm = make_supervised_data_module(
        client_data=copy.deepcopy(rows),
        tokenizer=tok,
        processor=proc,
        data_args=copy.deepcopy(da),
        model_id=mid,
    )
    loader = DataLoader(
        dm["train_dataset"], batch_size=1, shuffle=False, collate_fn=dm["data_collator"], num_workers=0
    )
    for raw in loader:
        yield move_batch(raw, next(model.parameters()).device)


def clean_batch(batch):
    # 掩码是分析元数据，不能作为模型forward关键字。
    return {k: v for k, v in batch.items() if k not in ("representation_masks", "task")}


def _attention_linears(model: nn.Module) -> dict[str, nn.Module]:
    suffixes = {"q_proj", "k_proj", "v_proj", "o_proj"}
    result = {}
    for name, module in model.named_modules():
        if "language_model" not in name or ".self_attn." not in name:
            continue
        if name.rsplit(".", 1)[-1] in suffixes and hasattr(module, "weight"):
            result[name] = module
    return result


def _canonical_attention_name(name: str) -> str:
    marker = "language_model."
    position = name.find(marker)
    if position < 0:
        raise ValueError(f"not a language attention module name: {name}")
    return name[position:]


def _base_linear(module: nn.Module) -> nn.Linear:
    base = getattr(module, "base_layer", module)
    if not isinstance(base, nn.Linear):
        raise TypeError(f"attention projection is not Linear/PEFT Linear: {type(module)!r}")
    return base


def module_index(model):
    modules = dict(model.named_modules())
    modules.update({_canonical_attention_name(n): m for n, m in _attention_linears(model).items()})
    return modules


@contextlib.contextmanager
def coefficient_hooks(modules, deltas, coefficients):
    handles = []

    def make(name, index):
        d = deltas[name]

        def hook(module, inputs, output):
            if not torch.is_tensor(output):
                raise RuntimeError("LINEAR_OUTPUT_REQUIRED")
            change = torch.nn.functional.linear(inputs[0].to(d.dtype), d).to(output.dtype)
            # Python float与零维BF16张量的标量乘法舍入不同；先FP32乘再回写。
            scaled = (change.float() * coefficients[index].float()).to(output.dtype)
            return output + scaled

        return hook

    try:
        # Apply the incoming update inside the base layer, before PEFT adds the local LoRA output.
        for i, (name, module) in enumerate(modules.items()):
            handles.append(_base_linear(module).register_forward_hook(make(name, i)))
        yield
    finally:
        for handle in handles:
            handle.remove()


def conditional(q):
    """Row conditionals of the receiver-by-sender joint transport plan."""
    q = q.double()
    if not torch.isfinite(q).all() or (q < 0).any() or (q.sum(1) <= 0).any():
        raise ValueError("Transport requires finite, nonnegative masses and no empty rows")
    return q / q.sum(1, keepdim=True).clamp_min(1e-30)


def transport(weight, qout, qin, input_reconstruction="legacy_target_average"):
    """Use the same conditional direction on both projection axes."""
    if (
        input_reconstruction != "legacy_target_average"
        or weight.ndim != 2
        or qout.shape[1] != weight.shape[0]
        or qin.shape[1] != weight.shape[1]
    ):
        raise ValueError("Wrong axis order or unsupported coupling convention")
    return conditional(qout).to(weight) @ weight @ conditional(qin).T.to(weight)


def generate(model, tokenizer, processor, data_args, row, max_new_tokens=1):
    from eval_scripts.eval_VLM_CL import CustomStoppingCriteria
    from models.llava import conversation as conversation_lib_llava
    from models.llava.mm_utils import KeywordsStoppingCriteria
    from torch.utils.data import DataLoader
    from transformers import StoppingCriteriaList
    from utils.data_loader_VLM import DataCollatorForGenerationDataset, GenerationDataset

    dataset = GenerationDataset([copy.deepcopy(row)], tokenizer, data_args, processor)
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=DataCollatorForGenerationDataset(tokenizer),
        num_workers=0,
    )
    batch = next(iter(loader))
    device = next(model.parameters()).device
    inputs = batch["input_ids"].to(device)
    stopping = StoppingCriteriaList(
        [
            CustomStoppingCriteria(),
            KeywordsStoppingCriteria([conversation_lib_llava.default_conversation.sep], tokenizer, inputs),
        ]
    )
    payload = dict(
        input_ids=inputs,
        attention_mask=batch["attention_mask"].to(device),
        do_sample=False,
        num_beams=1,
        max_new_tokens=max_new_tokens,
        use_cache=True,
        pad_token_id=tokenizer.eos_token_id,
        stopping_criteria=stopping,
    )
    if "pixel_values" in batch:
        images = batch["pixel_values"]
        payload["pixel_values"] = (
            [x.to(device, dtype=torch.bfloat16) for x in images]
            if isinstance(images, list)
            else images.to(device, dtype=torch.bfloat16)
        )
    with torch.inference_mode():
        output = model.generate(**payload)[:, inputs.shape[1] :]
    return dict(
        prediction=tokenizer.batch_decode(output, skip_special_tokens=True)[0].strip(),
        gold=str(batch["gold"][0]).strip(),
        prompt=str(batch["prompt"][0]),
    )
