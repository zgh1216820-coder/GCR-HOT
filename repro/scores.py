"""Reproduce descriptive results from the released score and reception records.

Run from the repository root with Python 3.10+. No GPU or model files are needed.
"""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

DATA = Path(__file__).resolve().parent.parent / "data"
MODES = ("tga_weighted", "tga_uniform", "tga_random", "full")


def rows(name, scene):
    with (DATA / name).open(encoding="utf-8", newline="") as f:
        return [a for a in csv.DictReader(f) if a["scene"] == scene]


def compare(scene):
    result = defaultdict(dict)
    labels, tests = {}, {}
    for a in rows("self.csv", scene):
        cid, key = a["client"], a["mode"]
        slot = (cid, int(a["stage"]))
        signature = tuple(
            a[k] for k in ("task", "metric", "count", "rows_sha256", "model")
        )
        if signature != tests.setdefault(slot, signature) or slot in result[key]:
            raise ValueError(f"Mismatched or duplicate evaluation {key}/{slot}")
        labels[cid] = a["model"]
        result[key][slot] = float(a["score"])
    ids = sorted(labels, key=int)
    if len(ids) != {"DRAKE": 10, "HFLB": 9}[scene] or set(result) != set(MODES):
        raise ValueError("Incomplete results")
    client = {}
    for key, evaluation in result.items():
        if set(evaluation) != {(cid, stage) for cid in ids for stage in range(1, 5)}:
            raise ValueError("Missing task evaluation")
        client[key] = {
            cid: mean(evaluation[cid, k] for k in range(1, 5)) for cid in ids
        }
    historical = defaultdict(dict)
    for a in rows("baselines.csv", scene):
        point = historical[a["method"]]
        if a["client"] in point:
            raise ValueError("Repeated baseline client")
        point[a["client"]] = float(a["score"])
    if len(historical) != 9 or any(
        set(point) != set(ids) for point in historical.values()
    ):
        raise ValueError("Missing historical client")
    ref = {k: mean(a.values()) for k, a in historical.items()}
    self_scores = {k: mean(a.values()) for k, a in client.items()}
    best = max(ref, key=ref.get)
    main = self_scores["tga_weighted"]
    print(f"\n{scene}  Self (%)")
    for name, value in sorted(ref.items(), key=lambda x: -x[1]):
        print(f"  {name:16} {value:.3f}")
    for name in MODES:
        groups = [
            mean(client[name][cid] for cid in ids if labels[cid] == m)
            for m in ("1B", "3B")
        ]
        print(
            f"  {name:16} {self_scores[name]:.3f}  (1B {groups[0]:.3f}, 3B {groups[1]:.3f})"
        )
    print(
        f"  vs {best}, difference of displayed scores {round(main, 3) - round(ref[best], 3):+.3f} pp"
    )
    print(f"  difference before rounding {main - ref[best]:+.9f} pp")
    for name, references in ((best, historical), ("full", {"full": client["full"]})):
        diffs = [client["tga_weighted"][cid] - references[name][cid] for cid in ids]
        leave_one_out = []
        for omit in ids:

            def remaining(d):
                return mean(d[cid] for cid in ids if cid != omit)

            leave_one_out.append(
                remaining(client["tga_weighted"])
                - max(map(remaining, references.values()))
            )
        print(
            f"  vs {name}, wins {sum(x > 0 for x in diffs)}/{len(ids)}, median {median(diffs):.3f} pp,"
            f" exclusion range {min(leave_one_out):.3f} to {max(leave_one_out):.3f} pp"
        )
    gaps = [
        mean(result["tga_weighted"][i, k] - result["full"][i, k] for i in ids)
        for k in range(1, 5)
    ]
    print("  final gaps by learning stage (pp)", " ".join(f"{x:+.3f}" for x in gaps))
    return self_scores


def diagnostics(scene):
    data = rows("reception.csv", scene)
    samples = defaultdict(list)
    residuals = defaultdict(list)
    for a in data:
        blocks = [
            (a[f"name_{j}"], float(a[f"alpha_{j}"]), float(a[f"added_norm_{j}"]))
            for j in range(1, 9)
        ]
        coeff = {n: v for n, v, _ in blocks}
        stage = (int(a["round"]) - 1) // 5
        for name, v in coeff.items():
            if name.endswith("/k"):
                samples[a["client"], stage].append(
                    abs(v - coeff[name[:-1] + "v"]) * 100
                )
        for granularity in ("global", "layer"):
            buckets = defaultdict(list)
            for name, v, u in blocks:
                buckets[name.split("/")[0] if granularity == "layer" else "all"].append(
                    (u / v, u)
                )
            sq = 0.0
            for values in buckets.values():
                den = sum(d * d for d, u in values)
                slope = sum(d * u for d, u in values) / den if den else 0.0
                sq += sum((slope * d - u) ** 2 for d, u in values)
            residuals[granularity].append(
                (sq / sum(u * u for _, _, u in blocks)) ** 0.5 * 100
            )
    if any(len(gaps) != 20 for gaps in samples.values()):
        raise ValueError("Each stage requires 5 rounds x 4 layers per client")
    ids = sorted({x[0] for x in samples})
    stages = [median(median(samples[c, s]) for c in ids) for s in range(4)]
    print("  within-layer K/V scaling gaps (pp)", " ".join(f"{x:.3f}" for x in stages))
    print(
        "  median write residual (%)",
        {k: round(median(v), 2) for k, v in residuals.items()},
    )
    print(
        "  opposite derivative signs",
        sum(int(a["kv_opposite"]) for a in data),
        "of",
        len(data) * 4,
    )


if __name__ == "__main__":
    for benchmark in ("DRAKE", "HFLB"):
        compare(benchmark)
        diagnostics(benchmark)
