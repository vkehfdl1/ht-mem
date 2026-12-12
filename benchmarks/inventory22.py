import csv
import io
import json
import subprocess
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from benchmarks.run_track21 import summarize

BASE = "e87c9c7"


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True)


def seed_errors(node: object, ddof: int) -> Iterator[tuple[float, float]]:
    if isinstance(node, list):
        for item in node:
            yield from seed_errors(item, ddof)
    if isinstance(node, dict):
        values = node.get("per_seed")
        if (
            "mean" in node
            and isinstance(values, list)
            and values
            and all(isinstance(x, (float, int)) for x in values)
        ):
            delta = 0.0
            if "std" in node:
                std = float(np.std(values, ddof=ddof)) if len(values) > 1 else 0.0
                delta = abs(std - node["std"])
            yield abs(float(np.mean(values)) - node["mean"]), delta
        for item in node.values():
            yield from seed_errors(item, ddof)


def main() -> None:
    report = json.loads(Path("docs/results/track22/inventory.json").read_text())
    paths = git("ls-tree", "-r", "--name-only", BASE, "--", "docs/results").splitlines()
    entries = report["e87c9c7_files"]
    if paths != [r["path"] for r in entries] or len(paths) != 70:
        raise ArithmeticError("Manifest differs from archived paths")
    if (
        Counter(r["runnability"] for r in entries)
        != report["runnability_counts_e87c9c7"]
    ):
        raise ArithmeticError("Incorrect inventory totals")
    observed = {}
    files = {}
    for item in entries + report["branch_only_results"]:
        path = item["path"]
        ref = item.get("commit", BASE)
        raw = git("show", f"{ref}:{path}")
        if not path.endswith(".json"):
            files[path] = raw
            continue
        data = json.loads(raw)
        files[path] = data
        errors = list(seed_errors(data, int(ref != "2f19b80")))
        if errors:
            maxima = np.max(errors, axis=0)
            if not np.all(maxima <= 1e-4):
                raise ArithmeticError((path, maxima))
            observed[Path(path).name] = len(errors)
    expected = {
        r["check"].split(" in ")[-1]: r["blocks_checked"]
        for r in report["aggregate_checks"]
        if "mean/std" in r["check"]
    }
    if observed != expected:
        raise ArithmeticError((observed, expected))

    root = "docs/results/track21/"
    rows = list(csv.DictReader(io.StringIO(files[root + "limit.csv"])))
    summary = files[root + "limit.json"]
    counts = {
        col: sum(float(r[col]) > 1e-7 for r in rows) for col in rows[0] if col != "qid"
    }
    if (
        counts != summary["strictly_realizable"]
        or min(float(r["circle4_gap"]) for r in rows) != summary["min_circle_gap"]
    ):
        raise ArithmeticError("LIMIT")
    for dataset in ("scifact", "nfcorpus"):
        data = files[root + dataset + ".json"]
        runs = [
            list(csv.DictReader(io.StringIO(files[f"{root}{dataset}-{seed}.csv"])))
            for seed in data["seeds"]
        ]
        if summarize(runs) != data["results"]:
            raise ArithmeticError(dataset)
    by_name = {Path(p).name: obj for p, obj in files.items()}
    if (
        by_name["audit_saturation.json"]
        != by_name["results_track11_domains.json"]["saturation_audit"]
    ):
        raise ArithmeticError("Saturation audit")
    for key, filename in (
        ("pilot_val_tuning", "pilot_val_tuning"),
        ("part_a_bge_small", "results_part_a_bge"),
        ("part_b_gemma2", "results_part_b_gemma2"),
        ("part_c_synergy", "results_part_c_synergy"),
    ):
        if by_name["results_track12_showdown.json"][key] != by_name[filename + ".json"]:
            raise ArithmeticError(key)
    for name, n in (
        ("e2e_bundle_parity_and_bench.json", 16),
        ("results_t19a_rust_e2e_polytree.json", 23),
    ):
        data = by_name[name]
        checked = 0
        for rust in data["rust_metrics"].values():
            for metric, delta in (
                ("nDCG@10", "delta_ndcg10"),
                ("MRR@10", "delta_mrr10"),
                ("Recall@10", "delta_recall10"),
                ("AllGold@10", "delta_allgold10"),
            ):
                if delta in rust:
                    gap = abs(rust["metrics"][metric] - data["python_metrics"][metric])
                    if abs(gap - rust[delta]) > 1e-12:
                        raise ArithmeticError((name, metric))
                    checked += 1
        if checked != n:
            raise ArithmeticError((name, checked))
    for name, n in (
        ("results_t19b_legalbench_3seed.json", 162),
        ("results_t19b_scale200k_crossover.json", 174),
    ):
        data = by_name[name]
        checked = 0
        for method, stats in data["summary"].items():
            for metric, stat in stats.items():
                if not isinstance(stat, dict) or "per_seed" not in stat:
                    continue
                actual = []
                for seed in data["meta"]["seeds"]:
                    group = data["per_seed"][str(seed)]
                    row = group.get("methods", group)[method]
                    actual.append(row.get("metrics", row)[metric])
                if not np.allclose(actual, stat["per_seed"], atol=1e-4, rtol=0):
                    raise ArithmeticError((method, metric))
                checked += 1
        if checked != n:
            raise ArithmeticError((name, checked))
    print("ARCHIVE_OK", len(paths), len(files) - len(paths), sum(observed.values()))


if __name__ == "__main__":
    main()
