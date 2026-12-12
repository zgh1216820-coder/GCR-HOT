"""Recreate the experiment inputs from public task shards and row indices."""

from __future__ import annotations

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"


def digest(value):
    buf = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(buf).hexdigest()


@lru_cache(maxsize=8192)
def photo_id(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reconstruct(rows, indices, client, number, key):
    """Higher digits encode the source stage. Preserve repeats and the recorded order."""
    items = []
    current = (number - 1) // 5
    for code in indices:
        stage, j = divmod(code, 100_000)
        if not 0 <= stage <= current or (key != "local" and stage != current):
            raise ValueError(f"Out-of-stage access in client {client}, round {number}")
        raw = rows[stage][j]
        item = dict(
            row=raw,
            row_sha256=digest(raw),
            owner_client=client,
            dataset_split="TRAIN",
            role="LOCAL_TRAIN" if stage == current else "REPLAY_TRAIN",
        )
        if key != "local":
            names = raw["image"]
            photos = names if isinstance(names, list) else [names]
            item["image_group"] = digest(sorted({photo_id(n) for n in photos}))
        items.append(item)
    if len(items) != (400 if key == "local" else 4):
        raise ValueError("Unexpected number of examples")
    return items


def calibration_rows(rows, indices):
    if len(indices) != 128 or len(set(indices)) != 128:
        raise ValueError("Expected 128 distinct calibration records")
    output = []
    for j in indices:
        raw = rows[0][j]
        first = raw["conversations"][0]
        if first["from"] not in ("human", "user"):
            raise ValueError("Expected a user prompt at index zero")
        output.append(
            dict(
                row=dict(raw, conversations=[first]),
                role="CAL",
                owner_client="1",
                dataset_split="TRAIN",
                source_index=j,
            )
        )
    return output


def iter_batches(plan, scene):
    if digest(scene) != plan["scenario"]:
        raise ValueError(
            "Scenario mismatch. Check the FedMosaic revision and client order."
        )
    for entry in scene:
        who = str(entry["client_id"])
        rows = []
        for task in entry["datasets"]:
            path = Path(
                "dataset", task["dataset"], "train", f"dataset-{task['subset_id']}.json"
            )
            data = json.loads(path.read_bytes())
            if digest(data) != plan["train_splits"][path.as_posix()]:
                raise ValueError(f"Task content or order differs in {path}")
            rows.append(data)
        if who == "1":
            yield who, 0, "cal", calibration_rows(rows, plan["calibration"])
        schedule = plan["rounds"][who]
        if len(schedule) != 20:
            raise ValueError("Expected a complete 20-round schedule")
        for number, split in enumerate(schedule, start=1):
            for key in ("local", "probe", "fit", "diagnose"):
                if key == "diagnose" and key not in split:
                    continue
                batch = reconstruct(rows, split[key], who, number, key)
                if digest(batch) != split[key + "_digest"]:
                    raise ValueError(
                        f"Batch verification failed for {who}/{number}/{key}"
                    )
                yield who, number, key, batch


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return str(path)


def build(scene_name, output, models, check_only=False):
    scenario = Path(
        "scenarios", scene_name + "_hetero_llava_llama_1B_3B.json"
    ).resolve()
    scene = json.loads(scenario.read_bytes())
    plan = json.loads((DATA / (scene_name + ".json")).read_bytes())
    if check_only:
        checked = sum(len(batch) for _, _, _, batch in iter_batches(plan, scene))
        print(
            f"{scene_name} verified {checked} entries, including replay and calibration"
        )
        return
    import torch
    from federation.protocol import SMALL, LARGE, module_pairs, trainable_names

    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"Choose a fresh input directory, {output} contains files"
        )
    output.mkdir(parents=True, exist_ok=True)
    start = output / "empty.pt"
    torch.save({}, start)
    receiver = dict(clients={}, lr=0.01, maximum=1.0, mode="gradient")
    clients = {}
    pairs = module_pairs()
    for entry in scene:
        who, mid = str(entry["client_id"]), entry["model_id"]
        if mid not in (SMALL, LARGE):
            raise ValueError(mid)
        spec = dict(
            checkpoint=str(start),
            initialization_seed=1,
            model_id=mid,
            num_clients=len(scene),
            scenario=scenario.stem,
            trainable_parameters=trainable_names(mid),
            evaluations=[],
            shared_modules=sorted(pairs.keys() if mid == SMALL else pairs.values()),
            steps=100,
            accumulation=4,
            lr=2e-5,
            gradient_clip=1.0,
            round_exposures={},
        )
        if models is not None:
            cp = (models / mid.split("/")[-1]).resolve(strict=True)
            spec["model_path"] = str(cp)
        clients[who] = spec
        receiver["clients"][who] = {}
    for who, number, key, batch in iter_batches(plan, scene):
        if key == "cal":
            calibration = write(output / "calibration.json", batch)
            continue
        path = write(output / f"client{who}" / f"{number:02}_{key}.json", batch)
        if key == "local":
            clients[who]["round_exposures"][str(number)] = path
        else:
            rec = receiver["clients"][who].setdefault(str(number), {})
            rec[key] = path
            rec["local_norms"] = dict.fromkeys(clients[who]["shared_modules"], 1.0)
    result = dict(
        scenario_path=str(scenario),
        clients=clients,
        r1_receiver=receiver,
        map_path=str(output / "MAPS.pt"),
        calibration_path=calibration,
    )
    print(write(output / "inputs.json", result))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scene", choices=["DRAKE", "HFLB"], required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument(
        "--models", type=Path, help="Directory containing both model folders"
    )
    cli.add_argument(
        "--check-only",
        action="store_true",
        help="Verify training shards without writing files",
    )
    args = cli.parse_args()
    build(args.scene, args.output, args.models, args.check_only)
