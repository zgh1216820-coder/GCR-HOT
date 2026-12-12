"""Separate stages for the two paper benchmarks. Run inside the FedMosaic checkout."""

import argparse
import json
import os
from pathlib import Path

from . import io
from .protocol import MODES, SCENES, TGA_MODES, blueprint, federation_settings, graph


def plan(scene, mode):
    cfg = blueprint(scene)
    edges, groups = graph(cfg, mode)
    n = len(cfg["clients"])
    return dict(
        scene=scene,
        mode=mode,
        clients=n,
        rounds=20,
        steps_per_round=100,
        candidate_edges=len(edges),
        active_edges=2 * n if mode in TGA_MODES else len(edges),
        homogeneous_groups=[v["clients"] for v in groups],
    )


def sources(mode):
    files = list(Path(__file__).resolve().parent.glob("*.py"))
    files.extend(
        Path(f).resolve()
        for f in (
            "configuration/VLM_config_new.py",
            "utils/train_utils.py",
            "utils/data_loader_VLM.py",
            "models/llava/llava_multi.py",
            "eval_scripts/eval_VLM_CL.py",
            "utils/eval_metrics.py",
        )
    )
    hashes = {str(file): io.file_hash(file) for file in files}
    if mode in TGA_MODES:
        from .tga_relevance import native_source_hashes

        hashes.update(native_source_hashes())
    return hashes


def build_contract(scene, mode, manifest, home):
    """Bind a local materialization and its calibration map before the first step."""
    from .storage import POLICY

    manifest = manifest.resolve(strict=True)
    bundle = io.read(manifest)
    cfg = blueprint(scene, bundle["map_path"], bundle["calibration_path"])
    expected = cfg["clients"]
    ids = set(expected)
    receiver = bundle["r1_receiver"]
    if set(bundle["clients"]) != ids or set(receiver["clients"]) != ids:
        raise ValueError("Every client must participate in local training and reception")
    for k, v in cfg["r1_receiver"].items():
        if receiver.get(k, v) != v:
            raise ValueError(f"Unexpected gate setting: {k}")
    scenario = Path(bundle["scenario_path"]).resolve(strict=True)
    if scenario != (Path.cwd() / "scenarios" / (expected["0"]["scenario"] + ".json")).resolve(strict=True):
        raise ValueError("Use the matching public scenario under the current FedMosaic root")
    rows = io.read(scenario)
    if [r["client_id"] for r in rows] != list(range(len(ids))):
        raise ValueError("Expected dense client IDs in the public scenario")
    files = {str(manifest), str(scenario), cfg["map_path"], cfg["calibration_path"]}
    rounds = {str(i) for i in range(1, 21)}
    data_files = set()
    for cid, spec in bundle["clients"].items():
        ref = expected[cid]
        if any(spec.get(key, value) != value for key, value in ref.items()):
            raise ValueError(f"Training specification differs from paper settings: {cid}")
        row = rows[int(cid)]
        if row["model_id"] != ref["model_id"] or len(row["datasets"]) != 4:
            raise ValueError("Wrong model allocation or number of tasks")
        ref.update(spec)
        if set(spec["round_exposures"]) != rounds or set(receiver["clients"][cid]) != rounds:
            raise ValueError("Missing local or reception rounds")
        files.add(spec["checkpoint"])
        data_files.update(spec["round_exposures"].values())
        for batch in receiver["clients"][cid].values():
            if not all(k in batch for k in ("probe", "fit")) or batch["probe"] == batch["fit"]:
                raise ValueError("Separate probe and fit batches required")
            data_files.update(batch[k] for k in ("probe", "fit", "diagnose") if k in batch)
    cfg["r1_receiver"]["clients"] = receiver["clients"]
    files.update(data_files)
    for path in files:
        if not Path(path).is_absolute():
            raise ValueError(f"Relative path in prepared inputs: {path}")
    hashes = {name: io.file_hash(name) for name in sorted(files)}
    # Bind image metadata too. Exposure JSON alone would not notice replaced images.
    pictures = set()
    for path in data_files:
        for entry in io.read(path):
            image = entry["row"].get("image") or []
            pictures.update([image] if isinstance(image, str) else image)
    stats = []
    for picture in sorted(pictures):
        st = Path(picture).stat()
        stats.append((picture, st.st_size, st.st_mtime_ns))
    edges, groups = graph(cfg, mode)
    cfg.update(
        federation=federation_settings(cfg, scene, mode),
        edges=edges,
        homogeneous_groups=groups,
        source_hashes=sources(mode),
        input_hashes=hashes,
        r1_checkpoint_policy=POLICY,
        output=str(home / "train"),
        data_root=str(Path.cwd()),
        scenario_path=str(scenario),
        image_identity=io.digest(stats),
    )
    return cfg


def register(scene, mode, manifest, home, write=False):
    cfg = build_contract(scene, mode, manifest, home)
    key = io.digest(cfg)
    contract = home / "contract.json"
    if write:
        io.atomic(contract, cfg, immutable=True)
        io.atomic(home / "REGISTERED.json", {"contract": key}, immutable=True)
    if io.read(contract) != cfg or io.read(home / "REGISTERED.json") != {"contract": key}:
        raise ValueError("Source, data, or configuration changed since prepare")
    return io.read(contract)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("plan", help="Inspect the paper topologies without models or data")
    for stage in ("prepare", "train", "evaluate"):
        p = sub.add_parser(stage)
        p.add_argument("--scene", required=True, choices=SCENES)
        p.add_argument("--mode", required=True, choices=MODES)
        p.add_argument("--inputs", required=True, type=Path)
        if stage != "prepare":
            p.add_argument("--gpu", required=True, type=int)
    args = parser.parse_args()
    if args.stage == "plan":
        print(json.dumps([plan(sc, m) for sc in SCENES for m in MODES], indent=2))
        return
    if args.stage != "prepare":
        if args.gpu < 0:
            parser.error("GPU index must be nonnegative")
        os.environ.update(
            CUDA_VISIBLE_DEVICES=str(args.gpu),
            CUBLAS_WORKSPACE_CONFIG=":4096:8",
            FLASH_ATTENTION_DETERMINISTIC="1",
        )
    home = args.inputs.resolve(strict=True).parent / "runs" / args.mode
    home.mkdir(exist_ok=True, parents=True)
    from filelock import FileLock

    with FileLock(str(home / "writer.lock"), timeout=0):
        cfg = register(args.scene, args.mode, args.inputs, home, write=args.stage == "prepare")
        if args.stage == "prepare":
            print(home / "contract.json", io.digest(cfg))
        elif args.stage == "train":
            from .train import train

            train(cfg)
        else:
            from .evaluation import evaluate

            print(evaluate(cfg))


if __name__ == "__main__":
    main()
