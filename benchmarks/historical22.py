import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

from benchmarks.inventory22 import git

ROOT = Path(os.environ["RUN_TMP"])
OUT = Path("docs/results/track22")


def measurements(node: Any, prefix: str = "") -> dict[str, float]:
    values: dict[str, float] = {}
    if isinstance(node, dict):
        for k, v in node.items():
            if k in ("nDCG@10", "AllGold@10", "MRR@10", "Recall@10", "Recall@20"):
                values[f"{prefix}/{k}"] = float(v["mean"] if isinstance(v, dict) else v)
            elif isinstance(v, dict):
                values.update(measurements(v, f"{prefix}/{k}"))
    return values


def extract(data: Any) -> dict[str, float]:
    scores: dict[str, float] = {}
    if isinstance(data, list):
        for suite in data:
            scores.update(measurements(suite["results"], suite["suite"]))
    elif "suites" in data:
        for key, row in data["suites"].items():
            scores.update(measurements(row["summary"], key))
    else:
        stream = data["herb_continual_stream"]
        for stage, metrics in stream["htmem_disjoint_dynamic_beam_intrusion"].items():
            if "mean" in metrics:
                scores[stage] = float(metrics["mean"])
            else:
                for name, values in metrics.items():
                    if isinstance(values, dict) and "mean" in values:
                        scores[f"{stage}/{name}"] = float(values["mean"])
        for key, row in stream["retreever_ca_negative_suppression_audit"].items():
            if isinstance(row, dict):
                for metric, values in row.items():
                    if isinstance(values, dict) and "mean" in values:
                        scores[f"{key}/{metric}"] = float(values["mean"])
    return scores


def main(track: str) -> None:
    paths = json.loads((OUT / "inventory.json").read_text())["branch_only_results"]
    revision = {"17": "2f19b80", "18": "35c85b6"}[track]
    rows = []
    for item in paths:
        if item["commit"] != revision:
            continue
        name = Path(item["path"]).name
        original = json.loads(git("show", f"{revision}:{item['path']}"))
        source = (
            ROOT / "track17/results" / name
            if track == "17"
            else ROOT / "track18" / name.removeprefix("qspg_v2_")
        )
        data = json.loads(source.read_text())
        if track == "17":
            for key in ("seeds", "epochs", "backbone"):
                if data["meta"][key] != original["meta"][key]:
                    raise ValueError((name, key))
            for suite, expected in original.get("suites", {}).items():
                for key in ("n_docs", "split_sizes"):
                    if data["suites"][suite][key] != expected[key]:
                        raise ValueError((suite, key))
        else:
            if [x["n_docs"] for x in data] != [x["n_docs"] for x in original]:
                raise ValueError(name)
        old, new = extract(original), extract(data)
        if not old or old.keys() != new.keys():
            raise ArithmeticError((name, old.keys() ^ new.keys()))
        for metric in sorted(old):
            rows.append(
                (name, metric, old[metric], new[metric], new[metric] - old[metric])
            )
        (OUT / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    if not rows:
        raise RuntimeError("No comparable observations")
    with (OUT / f"track{track}-diff.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["archive", "metric", "original", "replay", "difference"])
        writer.writerows(rows)
    print("MATCHED_FIELDS", len(rows), "MAX_DELTA", max(abs(r[-1]) for r in rows))


if __name__ == "__main__":
    main(sys.argv[1])
