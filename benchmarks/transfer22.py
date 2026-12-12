import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from benchmarks.block22 import OUT, backbone, train
from benchmarks.corpora22 import TARGETS, Domain, encode, target
from benchmarks.run_track21 import SEEDS, load
from ht_mem import HTMemConfig, HTMemEngine, MultiViewTreeHead, TopKLoRAEncoder
from ht_mem.metrics import evaluate_rankings
from ht_mem.neural_modules import build_content_mask
from ht_mem.poly_screen import PolyScreen

Row = dict[str, str | int | float]


def paired(rows: list[Row], arm: str, baseline: str) -> list[float]:
    by_query: dict[str, list[float]] = {}
    for r in rows:
        by_query.setdefault(str(r["qid"]), []).append(
            float(r[arm]) - float(r[baseline])
        )
    diff = np.array([np.mean(v) for v in by_query.values()])
    rng = np.random.default_rng(2026)
    means = np.concatenate(
        [rng.choice(diff, (500, len(diff))).mean(1) for _ in range(20)]
    )
    return [float(diff.mean()), *np.quantile(means, [0.025, 0.975]).tolist()]


@torch.no_grad()
def views(
    engine: HTMemEngine, domain: Domain
) -> tuple[MultiViewTreeHead, torch.Tensor]:
    head, encoder = engine.text_model, engine.lora_encoder
    if not isinstance(head, MultiViewTreeHead) or encoder is None:
        raise RuntimeError("Missing trained PolyTree head")
    batches = []
    for i in range(0, len(domain.qids), 32):
        texts = [domain.data.queries[q] for q in domain.qids[i : i + 32]]
        h, cls, mask = encoder.forward_texts(texts)
        content = build_content_mask(mask, prefix_tokens=encoder.prefix_tokens)
        batch = head.encode_views(F.normalize(cls), h, content)
        if not isinstance(batch, torch.Tensor):
            raise TypeError("Expected views")
        batches.append(batch)
    return head, torch.cat(batches).double()


@torch.no_grad()
def compare(engine: HTMemEngine, domain: Domain, seed: int) -> list[Row]:
    head, y = views(engine, domain)
    screen = PolyScreen(head, domain.keys)
    rows: list[Row] = []
    doc_index = {d: i for i, d in enumerate(domain.doc_ids)}
    for i, q in enumerate(domain.qids):
        j = (i + len(y) // 2) % len(y)
        mixed = torch.cat([y[i, :16], y[j, 16:]])
        for mode, query in (("natural", y[i]), ("paired", mixed)):
            if seed == 42 and domain.name == "scidocs" and i < 12:
                torch.save(
                    (query, head.log_poly_beta.detach()),
                    Path(os.environ["RUN_TMP"]) / f"{mode}-{i}.pt",
                )
            truth = head.score_single_cands(query, screen.keys)
            means = screen.keys @ query.mean(0)
            refs = [q] if mode == "natural" else [q, domain.qids[j]]
            exclude = [doc_index[r] for r in refs if r in doc_index]
            result = screen.search(query, 10 + len(exclude))
            grouped = screen.search_grouped(query, 10 + len(exclude))
            ids = [int(d) for d in result.ids if int(d) not in exclude][:10]
            grouped_ids = [int(d) for d in grouped.ids if int(d) not in exclude][:10]
            proxy = head.score_single_cands(
                query.reshape(2, 16, -1).mean(dim=1), screen.keys
            )
            means[exclude] = -torch.inf
            truth[exclude] = -torch.inf
            proxy[exclude] = -torch.inf
            gold: dict[str, int] = {}
            for ref in refs:
                for d, grade in domain.data.test[ref].items():
                    if d not in refs:
                        gold[d] = max(gold.get(d, 0), grade)
            exact = truth.argsort(descending=True, stable=True)[:10].tolist()
            order = means.argsort(descending=True, stable=True)
            pool = order[:16].sort().values
            fixed = pool[truth[pool].argsort(descending=True, stable=True)[:10]]
            p16 = proxy.argsort(descending=True, stable=True)[:16].sort().values
            proxy_ids = p16[truth[p16].argsort(descending=True, stable=True)[:10]]
            if ids != exact or grouped_ids != exact:
                raise ArithmeticError((q, mode, ids, grouped_ids, exact))
            row: Row = {
                "qid": q,
                "seed": seed,
                "mode": mode,
                "second": refs[-1] if mode == "paired" else "",
                "width": result.width,
                "candidates": result.candidates,
                "group_candidates": grouped.candidates,
                "proxy16_exact": int(proxy_ids.tolist() == exact),
                "group_exact": int(grouped_ids == exact),
                "mean_gap": float(means[order[9]] - means[order[16]]),
                "fixed_exact": int(fixed.tolist() == exact),
                "screen_exact": 1,
                "missing_gold": len(gold.keys() - doc_index.keys()),
            }
            if float(row["mean_gap"]) > result.width + 1e-10 and not row["fixed_exact"]:
                raise ArithmeticError("Gap certificate violated")
            for arm, ranked in (
                ("full", ids),
                ("fixed", fixed.tolist()),
                ("proxy16", proxy_ids.tolist()),
            ):
                row[arm] = evaluate_rankings(
                    {q: [domain.doc_ids[d] for d in ranked]}, {q: gold}, ks=(10,)
                )["nDCG@10"]
            rows.append(row)
    return rows


def main() -> None:
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    model = backbone()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    encoder = TopKLoRAEncoder(model_name=model, device=device)
    data = load("scifact")
    source = Domain.build("scifact", data, encoder)
    domains = [source]
    for name in ("nfcorpus", *TARGETS):
        domains.append(Domain.build(name, target(name), encoder))
        print("ENCODED", name, flush=True)
    blocked = {
        " ".join(d.data.queries[q].casefold().split()) for d in domains for q in d.qids
    }
    fit = sorted(
        q
        for q in data.train
        if " ".join(data.queries[q].casefold().split()) not in blocked
    )
    texts = [data.queries[q] for q in fit]
    x = encode(encoder, texts)
    labels = torch.zeros(len(fit), len(source.keys))
    doc_map = {d: i for i, d in enumerate(source.doc_ids)}
    positives = [[doc_map[d] for d in data.train[q]] for q in fit]
    for i, indices in enumerate(positives):
        labels[i, indices] = 1
    all_rows: dict[str, list[Row]] = {d.name: [] for d in domains}
    for seed in SEEDS:
        cfg = HTMemConfig(
            backbone_name=model, device="cpu", seed=seed, partitioner="balanced_kmeans"
        )
        engine = HTMemEngine(cfg).fit_index(source.keys.numpy())
        engine.fit_text_e2e(texts, positives, epochs=3, batch_size=32)
        for domain in domains:
            all_rows[domain.name].extend(compare(engine, domain, seed))
        for arm in ("flat", "blocks", "frozen"):
            scorer = None
            if arm != "frozen":
                index = source.flat if arm == "flat" else source.blocks
                scorer = train(index, (x, labels), seed, epochs=5, temperature=0.04)
            for d in domains:
                positions = {doc: i for i, doc in enumerate(d.doc_ids)}
                dest = all_rows[d.name][-2 * len(d.qids) :: 2]
                for i, batch in enumerate(d.queries.split(32)):
                    with torch.no_grad():
                        scores = (
                            batch @ d.keys.T
                            if scorer is None
                            else scorer(batch, d.flat if arm == "flat" else d.blocks)
                        )
                    for offset, score in enumerate(scores):
                        pos = i * 32 + offset
                        q = d.qids[pos]
                        if q in positions:
                            score[positions[q]] = -torch.inf
                        ids = score.argsort(descending=True, stable=True)[:10]
                        dest[pos][arm] = evaluate_rankings(
                            {q: [d.doc_ids[int(j)] for j in ids]},
                            {q: d.data.test[q]},
                            ks=(10,),
                        )["nDCG@10"]
        print("TRANSFER_SEED", seed, flush=True)
    summary = {}
    for name, rows in all_rows.items():
        with (OUT / f"transfer-{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
        for mode in ("natural", "paired"):
            subset = [r for r in rows if r["mode"] == mode]
            stats: dict[str, float | list[float]] = {
                key: float(np.mean([float(r[key]) for r in subset]))
                for key in subset[0]
                if key not in {"qid", "seed", "mode", "second"}
            }
            stats["count"] = len(subset)
            stats["misses"] = sum(1 for r in subset if not r["fixed_exact"])
            stats["safe"] = sum(
                1 for r in subset if float(r["mean_gap"]) > float(r["width"])
            )
            if mode == "natural":
                stats["blocks_minus_flat"] = paired(subset, "blocks", "flat")
                stats["blocks_minus_frozen"] = paired(subset, "blocks", "frozen")
            summary[f"{name}/{mode}"] = stats
    report = {"fit": len(fit), "seeds": SEEDS, "results": summary}
    (OUT / "transfer.json").write_text(json.dumps(report, indent=2) + "\n")
    print("TRANSFER_OK")


if __name__ == "__main__":
    main()
