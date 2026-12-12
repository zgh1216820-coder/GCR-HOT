"""正式训练的滚动完整轮持久化，仅清理同一冻结合同已提交的旧张量。"""

import os
import shutil

import torch

from . import io as c

POLICY = "rolling_two_final_one_v1"


def sync_dir(directory):
    if os.name == "posix":
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def state_bytes(value):
    if torch.is_tensor(value):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(state_bytes(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(state_bytes(v) for v in value)
    return 0


def write_round(root, state, clients, source_payload=None):
    folder = root / f"ROUND_{state['round']:03d}"
    folder.mkdir(parents=True, exist_ok=True)
    if folder.resolve() != root.resolve() / folder.name or (folder / "ROUND_COMMIT.json").exists():
        raise ValueError("滚动断点目录无效或已提交")
    remaining = shutil.disk_usage(root).free
    size = state_bytes(state) + state_bytes(source_payload)
    if remaining < size + max(size // 20, 256 * 1024**2):
        raise OSError(f"当前磁盘可用{remaining}字节，完整轮张量需{size}字节及序列化余量")
    details = {
        cid: {
            k: v
            for k, v in record.items()
            if k not in ("parameters", "optimizer", "rng", "scheduler", "injected")
        }
        for cid, record in state["clients"].items()
    }
    audit = dict(
        round=state["round"],
        contract_sha256=state["contract_sha256"],
        clients=details,
        logs=state["logs"],
        receiver=state.get("receiver", {}),
        maps=state["maps"],
    )
    hashes = {}
    products = [("ROUND_AUDIT.pt", audit), ("ROUND_STATE.pt", state)]
    if source_payload is not None:
        products.append(("SOURCE_ROUND_DELTA.pt", source_payload))
    for name, value in products:
        target = folder / name
        tmp = target.with_suffix(".pt.tmp")
        if tmp.is_symlink() or target.is_symlink():
            raise ValueError("断点路径不能使用符号链接")
        with tmp.open("wb") as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, target)
        hashes[name] = c.file_hash(target)
    c.atomic(
        folder / "ROUND_COMMIT.json",
        dict(
            round=state["round"],
            contract_sha256=state["contract_sha256"],
            clients=list(clients),
            sha256=hashes["ROUND_STATE.pt"],
            audit_sha256=hashes["ROUND_AUDIT.pt"],
            optimizer_scheduler_method_rng_complete=True,
            storage_policy=POLICY,
            source_delta_sha256=hashes.get("SOURCE_ROUND_DELTA.pt"),
        ),
        immutable=True,
    )
    sync_dir(folder)
    sync_dir(root)


def trim_committed(root, latest, final, digest):
    """保留本轮与前一轮，末轮只保留可恢复的最终完整状态。"""
    if latest < 1:
        return
    latest_dir = root / f"ROUND_{latest:03d}"
    newest = c.read(latest_dir / "ROUND_COMMIT.json")
    if (
        newest.get("storage_policy") != POLICY
        or newest["contract_sha256"] != digest
        or newest["round"] != latest
        or c.file_hash(latest_dir / "ROUND_STATE.pt") != newest["sha256"]
    ):
        raise ValueError("最新轮合同、状态或摘要不符")
    for i in range(1, latest + 1):
        folder = root / f"ROUND_{i:03d}"
        marker = c.read(folder / "ROUND_COMMIT.json")
        large = folder / "ROUND_STATE.pt"
        if (
            folder.resolve() != root.resolve() / folder.name
            or large.is_symlink()
            or marker.get("storage_policy") != POLICY
            or marker["contract_sha256"] != digest
            or marker["round"] != i
            or c.file_hash(folder / "ROUND_AUDIT.pt") != marker["audit_sha256"]
        ):
            raise ValueError("滚动轮来源或逐轮审计不一致")
        if i >= latest - int(latest != final):
            if not large.is_file():
                raise ValueError("缺少保留范围内的完整轮")
            continue
        if large.exists():
            if c.file_hash(large) != marker["sha256"]:
                raise ValueError("待轮换的状态与本合同提交不一致")
            large.unlink()
            sync_dir(folder)
