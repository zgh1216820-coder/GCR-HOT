"""在联邦接收阶段拟合有界的梯度条件门。"""

from __future__ import annotations

import math
import re

import torch
from torch import nn


def apply_receiver_step(prior, deltas, coefficients):
    """按模块名排序，在FP32中生成供单个前向挂钩使用的累计更新。"""
    names = sorted(deltas)
    if coefficients.ndim != 1 or coefficients.numel() != len(names):
        raise ValueError("接收系数必须与排序后的模块逐一对应")
    cumulative = {name: value.detach().float() for name, value in prior.items()}
    for i, name in enumerate(names):
        direction = deltas[name].detach().float()
        if direction.device != coefficients.device:
            raise ValueError("接收改动与系数必须在同一设备")
        update = coefficients[i].float() * direction
        if name in cumulative:
            previous = cumulative[name]
            if previous.shape != update.shape or previous.device != update.device:
                raise ValueError("接收改动和历史累计更新的形状或设备不同")
            update = previous + update
        cumulative[name] = update
    return cumulative


class ReceiverGate(nn.Module):
    def __init__(self, names, mode, maximum):
        super().__init__()
        if mode != "gradient":
            raise ValueError("未知的接收门模式")
        if not 0 < maximum <= 1:
            raise ValueError("接收系数上限必须位于 (0,1]")
        if not names or len(set(names)) != len(names):
            raise ValueError("接收模块列表必须非空且不重复")
        layers = [re.match(r"^(.+\.layers\.\d+)\.", name) for name in names]
        if any(layer is None for layer in layers):
            raise ValueError("接收模块必须带真实层号")
        layer_names = [layer.group(1) for layer in layers]
        mapping = {key: i for i, key in enumerate(sorted(set(layer_names)))}
        index = torch.tensor([mapping[key] for key in layer_names])
        self.register_buffer("layer_index", index, persistent=False)
        self.layer = nn.Parameter(torch.full((len(mapping),), -2.1972246))
        self.module = nn.Parameter(torch.zeros(len(names)))
        self.condition = nn.Parameter(torch.zeros(2), requires_grad=True)
        self.maximum = maximum

    def forward(self, features):
        sums = torch.zeros_like(self.layer).scatter_add(0, self.layer_index, self.module)
        counts = torch.bincount(self.layer_index, minlength=len(self.layer)).to(sums)
        offset = self.module - (sums / counts)[self.layer_index]
        return self.maximum * torch.sigmoid(self.layer[self.layer_index] + offset + features @ self.condition)


def feature_permutation(size, seed):
    """用独立随机数生成单环置换，每个模块都取另一模块的完整特征行。"""
    if size < 2:
        raise ValueError("乱序对照需要至少两个模块")
    order = torch.randperm(size, generator=torch.Generator().manual_seed(seed))
    indices = torch.empty_like(order)
    indices[order] = order.roll(-1)
    return indices


@torch.no_grad()
def prior_diagnosis(gate, real, permuted, batches, objective, has_previous):
    from .runtime import rng_state, set_rng

    # 诊断数据加载器也会消耗随机数，退出后恢复训练轨迹。
    snapshot = rng_state()
    try:
        coefficients = {
            k: gate(f) for k, f in (("real", real), ("permuted", permuted), ("none", torch.zeros_like(real)))
        }
        losses = {k: [] for k in coefficients}
        for batch in batches:
            batch_rng = rng_state()
            for k, alpha in coefficients.items():
                set_rng(batch_rng)
                value = objective(batch, alpha)
                if value.ndim or not torch.isfinite(value):
                    raise ValueError("跨轮诊断需要有限标量损失")
                losses[k].append(float(value))
        if not losses["real"]:
            raise ValueError("跨轮诊断批次为空")
        return dict(
            source="previous_round" if has_previous else "initialization",
            coefficients=coefficients,
            losses=losses,
        )
    finally:
        set_rng(snapshot)


def learn_gate(
    names,
    mode,
    maximum,
    objective,
    probe_batches,
    fit_batches,
    previous,
    lr,
    device,
    *,
    permutation_seed=None,
    diagnostic_batches=None,
):
    """使用分开的探针与拟合批次，一轮后返回系数和持久门状态。"""
    gate = ReceiverGate(names, mode, maximum).to(device)
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("接收门需要有限的正学习率")
    named_parameters = {key: value for key, value in gate.named_parameters() if value.requires_grad}
    parameters = tuple(named_parameters.values())
    optimizer = torch.optim.Adam(parameters, lr=lr)
    if previous:
        if (previous["names"], previous["mode"], previous["maximum"], previous["lr"]) != (
            list(names),
            mode,
            maximum,
            lr,
        ):
            raise ValueError("跨轮接收门合同不一致")
        gate.load_state_dict(previous["gate"], strict=True)
        optimizer.load_state_dict(previous["optimizer"])
    derivatives = []
    for batch in probe_batches:
        # 固定零注入参考点；只求沿候选方向的标量梯度。
        reference = torch.zeros(len(names), device=device, requires_grad=True)
        loss = objective(batch, reference)
        if loss.ndim != 0 or not torch.isfinite(loss):
            raise ValueError("接收探针损失必须是有限标量")
        (gradient,) = torch.autograd.grad(loss, reference)
        if not torch.isfinite(gradient).all():
            raise ValueError("接收探针梯度非有限")
        derivatives.append(gradient.detach())
    if not derivatives:
        raise ValueError("探针批次为空")
    probes = torch.stack(derivatives)
    # 先按每块最大梯度缩放，避免平方溢出，零方向保持为零信号。
    scale = probes.abs().amax(dim=0)
    normalized = probes / torch.where(scale > 0, scale, torch.ones_like(scale))
    mean = probes.double().mean(0).to(probes)
    rms = normalized.square().mean(0).sqrt().clamp_min(1e-12)
    raw_features = torch.stack(
        ((-normalized.mean(0) / rms).clamp(-1, 1), (-normalized.sign()).mean(0)), dim=-1
    )
    features = raw_features
    audit = dict(raw_features=raw_features, probe_gradients=probes)
    if diagnostic_batches is not None:
        if permutation_seed is None:
            raise ValueError("乱序对照必须指定种子")
        index = feature_permutation(len(names), permutation_seed)
        permuted = raw_features[index.to(raw_features.device)]
        audit.update(feature_permutation=index, permutation_seed=permutation_seed)
        audit["prior_diagnosis"] = prior_diagnosis(
            gate, raw_features, permuted, diagnostic_batches, objective, bool(previous)
        )
    initial_coefficients = gate(features).detach()
    fit_count = 0
    fit_trace = []
    for batch in fit_batches:
        fit_count += 1
        optimizer.zero_grad(set_to_none=True)
        alpha = gate(features)
        loss = objective(batch, alpha)
        if loss.ndim != 0 or not torch.isfinite(loss):
            raise ValueError("接收拟合损失必须是有限标量")
        # 仅计算门的梯度，不向目标函数使用的其他权重累积梯度。
        gradients = torch.autograd.grad(loss, parameters)
        for parameter, gradient in zip(parameters, gradients):
            if not torch.isfinite(gradient).all():
                raise ValueError("接收拟合梯度非有限")
            parameter.grad = gradient
        before = {k: p.detach().clone() for k, p in named_parameters.items()}
        optimizer.step()
        with torch.no_grad():
            fit_trace.append(
                dict(
                    optimizer_step=int(optimizer.state[gate.layer]["step"]),
                    adam_eps=optimizer.param_groups[0]["eps"],
                    gate_gradients={k: p.grad.detach().clone() for k, p in named_parameters.items()},
                    parameter_delta={k: p - before[k] for k, p in named_parameters.items()},
                    coefficient_delta=gate(features) - alpha.detach(),
                )
            )
    if not fit_count:
        raise ValueError("拟合批次为空")
    coefficients = gate(features).detach()
    if not torch.isfinite(coefficients).all():
        raise ValueError("接收系数非有限")
    return coefficients, dict(
        names=list(names),
        mode=mode,
        maximum=maximum,
        lr=lr,
        gate=gate.state_dict(),
        optimizer=optimizer.state_dict(),
        coefficients=coefficients,
        probe_gradient=mean,
        features=features,
        initial_coefficients=initial_coefficients,
        fit_steps=fit_count,
        optimizer_steps=int(optimizer.state[gate.layer]["step"]),
        fit_trace=fit_trace,
        **audit,
    )
