import csv
import hashlib
import json
import os
from pathlib import Path


def main() -> None:
    tmp = Path(os.environ["RUN_TMP"])
    reference = Path("docs/results/track21")
    replay = tmp / "replay" / reference
    files = {}
    expected = {p.name for p in reference.iterdir() if p.is_file()}
    if expected != {p.name for p in replay.iterdir() if p.is_file()}:
        raise RuntimeError("Incomplete reproduction")
    for filename in sorted(expected):
        before, after = reference / filename, replay / filename
        if filename.endswith(".csv"):
            with before.open() as original, after.open() as reproduced:
                left, right = csv.DictReader(original), csv.DictReader(reproduced)
                count = 0
                worst = 0.0
                if left.fieldnames != right.fieldnames:
                    raise ArithmeticError(filename)
                for a, b in zip(left, right, strict=True):
                    if a.pop("qid") != b.pop("qid"):
                        raise ArithmeticError(filename)
                    count += 1
                    worst = max(worst, *(abs(float(a[k]) - float(b[k])) for k in a))
            if not count or worst > 1e-9:
                raise ArithmeticError((filename, count, worst))
            files[filename] = {
                "queries": count,
                "max_absolute_error": worst,
                "sha256": hashlib.sha256(after.read_bytes()).hexdigest(),
                "byte_equal": before.read_bytes() == after.read_bytes(),
            }
        else:
            base, fresh = json.loads(before.read_text()), json.loads(after.read_text())
            elapsed = fresh.pop("seconds", None)
            base.pop("seconds", None)
            if base != fresh:
                raise ArithmeticError(filename)
            files[filename] = {"matches_except_runtime": True, "seconds": elapsed}

    operators = json.loads((tmp / "operators.json").read_text())[
        "stage1_operator_parity"
    ]
    if len(operators) != 10 or any(
        r["exact_topk_id_match_pct"] != 100 or r["max_score_diff"] >= 1e-4
        for r in operators.values()
    ):
        raise ArithmeticError("Python/Rust mismatch")
    report = {"reference": "e87c9c7", "track21": files, "operators": operators}
    out = Path("docs/results/track22/replay.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"REPLAY_OK files={len(files)} operators={len(operators)}")


if __name__ == "__main__":
    main()
