"""Final native Self/Others evaluation with per-task checkpoint binding."""

import json
import logging
import math
import tempfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from . import io as c
from .protocol import MODELS

MODE = "gcr_hot"


def normalized_metric(unit: dict) -> str:
    if unit.get("type") == "multi-choice":
        return "accuracy"
    raw = str(unit.get("metric", "F1")).lower().replace("_", "-")
    return "rouge-l" if raw in {"rougel", "rouge-l"} else "f1"


def score_prediction(path: Path, metric: str) -> float:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload or not isinstance(payload[-1], dict):
        raise ValueError(f"invalid prediction payload: {path}")
    scores = payload[-1]
    if metric == "accuracy":
        value = float(scores["accuracy"])
    elif metric == "f1":
        precision = float(scores["precision"])
        recall = float(scores["recall"])
        value = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    elif metric == "rouge-l":
        raw = scores["ROUGE_L"]
        value = float(raw[0] if isinstance(raw, (list, tuple)) else raw)
    else:
        raise ValueError(f"unsupported metric: {metric}")
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"invalid score {value} in {path}")
    return value


def identify(contract):
    """绑定训练输出、原生场景、评测实现和提交身份。"""
    scene = contract["federation"]["scene"]
    count = MODELS[scene][0]
    scenario_name = f"{scene}_hetero_llava_llama_1B_3B"
    client_ids = {str(i) for i in range(count)}
    if contract["rounds"] != 20 or set(contract["clients"]) != client_ids:
        raise ValueError("Evaluation requires a complete 20-round run")
    root = Path(contract["output"])
    if c.read(root / "CONTRACT.json") != contract:
        raise ValueError("冻结合同与训练目录不一致")
    scenario = Path("scenarios", scenario_name + ".json").resolve()
    if (
        Path(contract["scenario_path"]).resolve() != scenario
        or Path(contract["data_root"]).resolve() != Path.cwd()
        or c.file_hash(scenario) != contract["input_hashes"][str(scenario)]
    ):
        raise ValueError("原生场景与训练数据根目录不匹配")
    units = {}
    clients = c.read(scenario)
    if [r["client_id"] for r in clients] != list(range(count)):
        raise ValueError("场景中的客户端编号或顺序不完整")
    for row in clients:
        owner = str(row["client_id"])
        spec = contract["clients"][owner]
        if (
            spec["scenario"] != scenario_name
            or spec["model_id"] != row["model_id"]
            or spec["num_clients"] != count
            or len(row["datasets"]) != 4
        ):
            raise ValueError("客户端模型或其四项任务与冻结场景不一致")
        for task in row["datasets"]:
            name = f"{task['dataset']}-{task['subset_id']}"
            if (
                name in units
                or Path(name).name != name
                or task.get("type", "open-ended") not in ("multi-choice", "open-ended")
            ):
                raise ValueError("场景任务重名、身份或类型无效")
            units[name] = dict(
                owner=owner, metric=normalized_metric(task), type=task.get("type", "open-ended")
            )
    digest = c.digest(contract)
    finished = c.read(root / "COMPLETED.json")
    for i in range(1, 21):
        relative = f"ROUND_{i:03d}/ROUND_COMMIT.json"
        marker = c.read(root / relative)
        if (
            marker["round"] != i
            or marker["contract_sha256"] != digest
            or set(marker["clients"]) != client_ids
            or marker["optimizer_scheduler_method_rng_complete"] is not True
            or finished["files"].get(relative) != c.file_hash(root / relative)
        ):
            raise ValueError("训练提交链不完整或合同身份不一致")
        if "r1_checkpoint_policy" in contract:
            audit = f"ROUND_{i:03d}/ROUND_AUDIT.pt"
            if (
                marker.get("storage_policy") != contract["r1_checkpoint_policy"]
                or finished["files"].get(audit) != marker.get("audit_sha256")
                or c.file_hash(root / audit) != marker["audit_sha256"]
            ):
                raise ValueError("滚动训练缺少完整逐轮审计")
    state_path = root / "ROUND_020" / "ROUND_STATE.pt"
    training_complete = root / "R1_TRAINING_COMPLETE.json"
    if (
        c.read(training_complete)
        != dict(
            contract_sha256=digest,
            round=20,
            state_sha256=marker["sha256"],
            official_evaluation="PENDING_SEPARATE_NATIVE_EVALUATION",
        )
        or finished["status"] != "COMPLETED"
        or finished["rounds"] != 20
        or finished["test_used"] is not False
        or finished["files"][training_complete.name] != c.file_hash(training_complete)
        or finished["files"]["CONTRACT.json"] != c.file_hash(root / "CONTRACT.json")
        or finished["files"]["ROUND_020/ROUND_STATE.pt"] != marker["sha256"]
        or c.file_hash(state_path) != marker["sha256"]
    ):
        raise ValueError("未取得正式训练完成回执或末轮状态 SHA256 不符")
    for path, expected in contract["source_hashes"].items():
        if c.file_hash(path) != expected:
            raise ValueError(f"训练实现身份不一致 {path}")
    source_files = [
        Path(__file__),
        Path("eval_scripts/eval_VLM_CL.py"),
        Path("utils/data_loader_VLM.py"),
        Path("utils/eval_metrics.py"),
        Path("utils/train_utils.py"),
    ]
    identity = dict(
        schema="GCR_HOT_SELF_OTHERS_V1",
        contract_sha256=digest,
        state_sha256=marker["sha256"],
        scenario_sha256=c.file_hash(scenario),
        batch_size=4,
        max_new_tokens=512,
        temperature=0.0,
        sources={p.name: c.file_hash(p) for p in source_files},
    )
    return identity, units, state_path


@contextmanager
def committed_model(model, spec, current, expected_modules):
    """逐键恢复客户端本地权重并在原训练投影位置安装累计矩阵。"""
    import torch

    from .runtime import coefficient_hooks, module_index

    if (
        set(current["parameters"]) != set(spec["trainable_parameters"])
        or set(current["injected"]) != expected_modules
    ):
        raise ValueError("提交中的本地权重或接收位置不完整")
    model.eval().requires_grad_(False)
    named = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in current["parameters"].items():
            param = named[name]
            if param.shape != value.shape or param.dtype != value.dtype or not torch.isfinite(value).all():
                raise ValueError(f"本地权重的维度、精度或数值无效 {name}")
            param.copy_(value)
    modules = module_index(model)
    selected, deltas = {}, {}
    for name, value in current["injected"].items():
        base = modules[name].base_layer
        if (
            value.dtype != torch.float32
            or value.shape != base.weight.shape
            or not torch.isfinite(value).all()
        ):
            raise ValueError(f"累计接收矩阵的维度、精度或数值无效 {name}")
        selected[name] = modules[name]
        deltas[name] = value.to(base.weight.device)
    device = next(model.parameters()).device
    with (
        torch.no_grad(),
        torch.autocast(device.type, enabled=False),
        coefficient_hooks(selected, deltas, torch.ones(len(deltas), device=device, dtype=torch.float32)),
    ):
        yield


def unit_receipt(folder, identity, client, name, unit, rows_hash, count):
    file = folder / f"client{client}_round20_{name}.json"
    predictions = c.read(file)
    if (
        len(predictions) != count + 1
        or not count
        or any(
            not isinstance(r.get("sentence"), str) or not isinstance(r.get("gt_sentence"), str)
            for r in predictions[:-1]
        )
    ):
        raise ValueError("原生逐题结果数量或内容不完整")
    return dict(
        identity=c.digest(identity),
        client=client,
        task=name,
        owner=unit["owner"],
        split="Self" if client == unit["owner"] else "Others",
        metric=unit["metric"],
        rows_sha256=rows_hash,
        count=count,
        prediction_sha256=c.file_hash(file),
        score=score_prediction(file, unit["metric"]),
    )


def run_client(contract, identity, units, state_path, root, client):
    import torch
    from eval_scripts import eval_VLM_CL as native

    from .client import load_model

    count = MODELS[contract["federation"]["scene"]][0]
    scenario_name = contract["clients"][client]["scenario"]
    client_ids = {str(i) for i in range(count)}
    state = torch.load(state_path, map_location="cpu", mmap=True, weights_only=False)
    expected_receivers = set(contract["r1_receiver"]["clients"])
    if (
        state["round"] != 20
        or state["contract_sha256"] != identity["contract_sha256"]
        or set(state["clients"]) != client_ids
        or set(state["receiver"]) != expected_receivers
    ):
        raise ValueError("末轮内容与提交标记不一致")
    current = state["clients"][client]
    del state
    spec = contract["clients"][client]
    checkpoint = Path(spec["checkpoint"])
    seed = spec["initialization_seed"]
    if (
        current["round"] != 20
        or current["initialization_seed"] != seed
        or current["checkpoint_sha256"] != contract["input_hashes"][str(checkpoint)]
        or c.file_hash(checkpoint) != current["checkpoint_sha256"]
    ):
        raise ValueError("末轮客户端基座或构造种子与训练时不同")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model, tok, processor, data_args = load_model(spec)
    tok.padding_side = processor.tokenizer.padding_side = model.config.tokenizer_padding_side = "left"
    if tok.model_max_length != 20000:
        raise ValueError("原生评测需要 20000 的上下文长度")
    expected = {n for edge in contract["edges"].values() if edge["target"] == client for n in edge["modules"]}
    args = SimpleNamespace(
        mode=MODE,
        eval_iter=None,
        eval_temp=0.0,
        num_clients=count,
        num_rounds=5,
        num_tasks=4,
        num_iter=100,
        round_to_eval=20,
    )
    folder = root / f"client{client}"
    folder.mkdir(parents=True, exist_ok=True)
    c.atomic(folder / "IDENTITY.json", dict(identity, client=client), immutable=True)
    with committed_model(model, spec, current, expected):
        train, test = native.get_datalists(args, scenario_name)
        del train
        receipts = {}
        for owner, infos in test.items():
            for info in infos:
                name, rows = info["data_name"], info["data"]
                unit = units[name]
                if unit["owner"] != str(owner) or unit["type"] != info["type"] or name in receipts:
                    raise ValueError("原生评测任务与冻结场景不一致")
                rows_hash = c.digest(rows)
                target = folder / name
                if not target.exists():
                    # 整个任务目录作为一次原子提交，半途退出时可从该任务重跑。
                    with tempfile.TemporaryDirectory(dir=folder) as work:
                        stage = Path(work) / "unit"
                        stage.mkdir()
                        args.note = str(stage.resolve().relative_to((Path("eval_results") / MODE).resolve()))
                        dataset = native.GenerationDataset(rows, tok, data_args, processor)
                        evaluator = (
                            native.evaluate_choices if info["type"] == "multi-choice" else native.evaluate
                        )
                        evaluator(
                            dataset,
                            name,
                            20,
                            model,
                            tok,
                            next(model.parameters()).device,
                            512,
                            args,
                            logging.getLogger(__name__),
                            int(client),
                            4,
                        )
                        receipt = unit_receipt(stage, identity, client, name, unit, rows_hash, len(rows))
                        c.atomic(stage / "COMMIT.json", receipt, immutable=True)
                        stage.rename(target)
                receipt = unit_receipt(target, identity, client, name, unit, rows_hash, len(rows))
                if c.read(target / "COMMIT.json") != receipt:
                    raise ValueError("原生预测提交身份或内容发生变化")
                receipts[name] = receipt
    if set(receipts) != set(units):
        raise ValueError("客户端评测未覆盖所有任务")
    c.atomic(folder / "COMPLETE.json", receipts, immutable=True)


def summarize(identity, units, root):
    client_ids = {u["owner"] for u in units.values()}
    scores = {"Self": [], "Others": []}
    data_identities = {}
    for client in sorted(client_ids, key=int):
        folder = root / f"client{client}"
        if c.read(folder / "IDENTITY.json") != dict(identity, client=client):
            raise ValueError("单客户端评测身份不匹配")
        receipts = c.read(folder / "COMPLETE.json")
        if set(receipts) != set(units):
            raise ValueError("单客户端汇总覆盖不足")
        values = {"Self": [], "Others": []}
        for name, unit in units.items():
            record = receipts[name]
            row_identity = (record["rows_sha256"], record["count"])
            if data_identities.setdefault(name, row_identity) != row_identity:
                raise ValueError("不同客户端使用的原生题序不一致")
            actual = unit_receipt(folder / name, identity, client, name, unit, *row_identity)
            if record != actual or record != c.read(folder / name / "COMMIT.json"):
                raise ValueError("汇总时发现逐任务提交不一致")
            values[actual["split"]].append(actual["score"])
        for split, per_client in values.items():
            scores[split].append(sum(per_client) / len(per_client))
    c.atomic(
        root / "SELF_OTHERS.json",
        dict(
            identity=identity,
            observed_units=len(client_ids) * len(units),
            client_macro={k: sum(v) / len(v) for k, v in scores.items()},
            client_scores=scores,
        ),
        immutable=True,
    )


def evaluate(cfg):
    identity, units, state = identify(cfg)
    folder = Path("eval_results") / MODE / identity["contract_sha256"]
    for cid in sorted(cfg["clients"], key=int):
        run_client(cfg, identity, units, state, folder, cid)
    summarize(identity, units, folder)
    return folder / "SELF_OTHERS.json"
