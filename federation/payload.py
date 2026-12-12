"""标准线性 LoRA 的轮初因子快照及轮末有效改动。"""

import math
from dataclasses import dataclass

import torch
from torch import nn

PAYLOAD_VERSION = "standard_lora_fp32_v1"


@dataclass(frozen=True)
class LoRASnapshot:
    adapter: str
    scale: float
    a: torch.Tensor
    b: torch.Tensor


@torch.no_grad()
def snapshot_lora(module):
    """仅接受固定基座、单个活跃标准适配器、输出维在前的线性层。"""
    base = getattr(module, "base_layer", None)
    if type(base) is not nn.Linear or any(p.requires_grad for p in base.parameters()):
        raise ValueError("需要冻结的标准线性基座")
    if getattr(module, "fan_in_fan_out", None) is not False:
        raise ValueError("需要输出维在前的线性权重")
    if module.merged or module.disable_adapters:
        raise ValueError("不支持已合并或已停用的适配器")
    active = module.active_adapters
    if isinstance(active, str):
        active = [active]
    if len(active) != 1:
        raise ValueError("需要恰好一个活跃适配器")
    adapter = active[0]
    if getattr(module, "use_dora", {}).get(adapter, False) or adapter in getattr(module, "lora_variant", {}):
        raise ValueError("不支持 DoRA 或其他 LoRA 变体")
    if any(
        adapter not in field for field in (module.lora_A, module.lora_B, module.scaling, module.lora_dropout)
    ):
        raise ValueError("活跃适配器缺少低秩因子、缩放或 dropout 配置")
    drop = module.lora_dropout[adapter]
    if type(drop) not in (nn.Dropout, nn.Identity) or (
        isinstance(drop, nn.Dropout) and drop.training and drop.p
    ):
        raise ValueError("需要确定性的 LoRA dropout")
    a, b = module.lora_A[adapter], module.lora_B[adapter]
    if any(type(layer) is not nn.Linear or layer.bias is not None for layer in (a, b)):
        raise ValueError("需要无偏置标准线性 LoRA 因子")
    if a.out_features != b.in_features or (b.out_features, a.in_features) != tuple(base.weight.shape):
        raise ValueError("低秩因子与基座的形状不一致")
    scale = float(module.scaling[adapter])
    if not math.isfinite(scale):
        raise ValueError("LoRA 缩放必须有限")
    factors = [layer.weight.detach().to(device="cpu", dtype=torch.float32, copy=True) for layer in (a, b)]
    if any(not torch.isfinite(t).all() for t in factors):
        raise ValueError("LoRA 因子含非有限数值")
    return LoRASnapshot(adapter, scale, *factors)


@torch.no_grad()
def lora_round_delta(before, after):
    """在 CPU FP32 中计算 s(B末A末−B初A初)，避免将微小改动加到低精度基座。"""
    if (before.adapter, before.scale, before.a.shape, before.b.shape) != (
        after.adapter,
        after.scale,
        after.a.shape,
        after.b.shape,
    ):
        raise ValueError("轮内适配器身份、缩放或形状变化")
    # 加载模型时第三方库会设置进程的矩阵精度；仅在本次计算内变更。
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        with torch.autocast(device_type="cpu", enabled=False):
            delta = (after.b @ after.a).sub_(before.b @ before.a).mul_(before.scale)
    finally:
        torch.set_float32_matmul_precision(precision)
    if not torch.isfinite(delta).all():
        raise ValueError("本轮 LoRA 改动含非有限数值")
    return delta
