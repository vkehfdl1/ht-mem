import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import NullFormatter
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.titlesize": 8.0,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 6.0,
    "axes.linewidth": 0.7,
    "grid.linewidth": 0.45,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_NAVY = "#1B365D"
C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_RED = "#D55E00"
C_ORANGE = "#E69F00"
C_PURPLE = "#7E57C2"
C_MAGENTA = "#CC79A7"
C_GRAY = "#6B7280"
C_SLATE = "#334155"

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "docs" / "results" / "icml_revision"


def _load(name: str) -> dict:
    return json.loads((RES / name).read_text(encoding="utf-8"))


def _box(ax, x, y, w, h, text, fc, ec, tc="#111827", fs=6.1, bold=False, lw=0.9, ls="-"):
    rect = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.010,rounding_size=0.016",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
    )
    ax.add_patch(rect)
    ax.text(
        x + w / 2.0,
        y + h / 2.0,
        text,
        ha="center",
        va="center",
        color=tc,
        fontsize=fs,
        fontweight="bold" if bold else "normal",
        linespacing=1.18,
    )


def _arrow(ax, x1, y1, x2, y2, color="#374151", lw=0.95, rad=0.0, ls="-"):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=3.6,head_width=2.0",
        color=color,
        linewidth=lw,
        linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(arr)


def make_fig1_architecture(out_dir: str):
    fig, ax = plt.subplots(figsize=(6.85, 2.35))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    bg_top = FancyBboxPatch(
        (0.008, 0.595),
        0.984,
        0.392,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        linewidth=0.75,
    )
    ax.add_patch(bg_top)
    ax.text(
        0.02,
        0.958,
        "1. Frozen Balanced Leaf Substrate (100% Frozen Single Vectors, 0s Doc Re-Embedding, 0.0000 Subtree Drift)",
        fontsize=6.6,
        fontweight="bold",
        color=C_NAVY,
        va="center",
    )

    _box(
        ax,
        0.020,
        0.630,
        0.165,
        0.278,
        "Frozen Doc Store\n$V \\in \\mathbb{S}^{N \\times d}$\n(Immutable Keys)",
        "#EFF6FF",
        C_BLUE,
        fs=5.9,
        bold=True,
    )
    _box(
        ax,
        0.212,
        0.630,
        0.250,
        0.278,
        "3-Tier Balanced Partitioner\n$N{<}4\\mathrm{K}$: Bal. Sph. k-Means\n$4\\mathrm{K}$–$100\\mathrm{K}$: Soft-Band e-means\n${\\geq}100\\mathrm{K}$: Strict Bal. e-means",
        "#ECFDF5",
        C_TEAL,
        fs=5.55,
        bold=True,
    )
    _box(
        ax,
        0.488,
        0.630,
        0.228,
        0.278,
        "Balanced Leaves ($L{=}32$)\n1.20x Overlap $\\cdot$ Free-Slot Fill\nDisjoint / Staged Growth",
        "#FFFFFF",
        C_SLATE,
        fs=5.65,
    )
    _box(
        ax,
        0.742,
        0.630,
        0.238,
        0.278,
        "Two Free Index Primitives\n(i) O(1) Leaf-Sibling Negatives\n(ii) Partition-Local IDF Weights",
        "#FFF7ED",
        C_ORANGE,
        fs=5.65,
        bold=True,
    )
    _arrow(ax, 0.187, 0.769, 0.210, 0.769)
    _arrow(ax, 0.464, 0.769, 0.486, 0.769)
    _arrow(ax, 0.718, 0.769, 0.740, 0.769)

    bg_bl = FancyBboxPatch(
        (0.008, 0.025),
        0.486,
        0.525,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor="#F5F3FF",
        edgecolor="#C4B5FD",
        linewidth=0.75,
    )
    ax.add_patch(bg_bl)
    ax.text(
        0.02,
        0.520,
        "2. Single-Stage O(1) Query Conditioning Heads (No Leaf Attn)",
        fontsize=6.5,
        fontweight="bold",
        color=C_PURPLE,
        va="center",
    )
    _box(
        ax,
        0.022,
        0.375,
        0.456,
        0.115,
        "Prefix-Cached Top-K Query LoRA (0.12–0.96% Backbone Params)\nEmits Token States $H_q \\in \\mathbb{R}^{L_q \\times d}$ and Anchor $q_{\\mathrm{cls}} \\in \\mathbb{S}^{d-1}$",
        "#FFFFFF",
        C_PURPLE,
        fs=5.55,
    )
    _box(
        ax,
        0.022,
        0.218,
        0.456,
        0.130,
        "Head A: Regularized Branch Cross-Attention (PTCA)\nBranch-Level $f_\\theta(H_q, c_b)$ ($\\|\\Delta_b\\|_2 \\leq 0.85$) — Breaks $d$-Rank Cap",
        "#FEF3C7",
        C_ORANGE,
        fs=5.55,
    )
    _box(
        ax,
        0.022,
        0.052,
        0.456,
        0.140,
        "Head B: Pure-InfoNCE Multi-View Head (MVH, Default)\n$M{=}32$ Bounded Views $y_m = \\pi(q_{\\mathrm{cls}} + \\Delta_m)$ + Leaf-Sibling Negatives\nEliminates Route-CE Overfitting on Unseen Domains",
        "#EDE9FE",
        C_PURPLE,
        fs=5.55,
        bold=True,
    )

    bg_br = FancyBboxPatch(
        (0.514, 0.025),
        0.478,
        0.525,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor="#F0FDF4",
        edgecolor="#86EFAC",
        linewidth=0.75,
    )
    ax.add_patch(bg_br)
    ax.text(
        0.526,
        0.520,
        "3. Dual Zero-Retrain Serving Paths (Identical Trained Weights)",
        fontsize=6.5,
        fontweight="bold",
        color=C_TEAL,
        va="center",
    )
    _box(
        ax,
        0.528,
        0.295,
        0.450,
        0.190,
        "Path A: Hierarchical Balanced Tree (Depth 2–3)\nSublinear $O(\\log N)$ Routing + Packed Leaf Scoring\nPure-Rust .htmem/ Serving ($7.1\\mathrm{ms}$ Metal, 0.0000 Drift)",
        "#FFFFFF",
        C_BLUE,
        fs=5.6,
        bold=True,
    )
    _box(
        ax,
        0.528,
        0.058,
        0.450,
        0.200,
        "Path B: Zero-Retrain HNSW Companion\nFAISS HNSW ($M{=}32$) + Shared Multi-View Rescoring\nTarget Regime: Medium-to-Large (15K–1M+) Clustered & Growing",
        "#ECFDF5",
        C_TEAL,
        fs=5.6,
        bold=True,
    )

    _arrow(ax, 0.840, 0.626, 0.375, 0.556, color=C_ORANGE, lw=1.05, rad=-0.038)
    _arrow(ax, 0.480, 0.140, 0.525, 0.380, color=C_BLUE, lw=1.05, rad=0.08)
    _arrow(ax, 0.480, 0.115, 0.525, 0.155, color=C_TEAL, lw=1.15, rad=0.0)

    fig.tight_layout(pad=0.12)
    fig.savefig(os.path.join(out_dir, "fig1_architecture.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_fig2_causal_and_hierarchy(out_dir: str):
    e1 = _load("exp1_herb3a_5seed_decomp.json")
    e1x = _load("exp1_herb3a_5seed_decomp_extra.json")
    e2 = _load("exp2_hierarchy_vs_flat.json")

    fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.65), gridspec_kw={"width_ratios": [1.18, 1.0]})

    ax = axes[0]
    labels = [
        "Frozen Full-Scan (100%)",
        "Cold Balanced Tree (2.3%)",
        "Old Cross-Attn w/ Leaf Attn*",
        "Tree + LoRA + MLP",
        "Tree + LoRA + Cross-Attn (No Leaf)",
        "Tree + LoRA + MLP + LSN",
        "Tree + Multi-View + LSN (0 LoRA)",
        "Tree + LoRA + Multi-View + LSN",
        "Flat Query-LoRA (100% Scan)",
        "HNSW Companion (2.3%, 0s Retrain)",
    ]
    means = [
        e1["baselines_deterministic"]["Frozen_FullScan"]["nDCG@10"],
        e1["baselines_deterministic"]["Tree_Cold"]["nDCG@10"],
        0.3014,
        e1["variants"]["Tree_LoRA_MLP"]["nDCG@10"]["mean"],
        e1["variants"]["Tree_LoRA_HeavyAttn"]["nDCG@10"]["mean"],
        e1["variants"]["Tree_LoRA_MLP_LSN"]["nDCG@10"]["mean"],
        e1x["Tree_PolyTree_NoLoRA_LSN"]["nDCG@10"]["mean"],
        e1["variants"]["Tree_LoRA_PolyTree_LSN"]["nDCG@10"]["mean"],
        e1["variants"]["Flat_QueryLoRA"]["nDCG@10"]["mean"],
        e1["variants"]["HNSW_PolyTree_LSN_T870"]["nDCG@10"]["mean"],
    ]
    stds = [
        0.0,
        0.0,
        0.0259,
        e1["variants"]["Tree_LoRA_MLP"]["nDCG@10"]["std"],
        e1["variants"]["Tree_LoRA_HeavyAttn"]["nDCG@10"]["std"],
        e1["variants"]["Tree_LoRA_MLP_LSN"]["nDCG@10"]["std"],
        e1x["Tree_PolyTree_NoLoRA_LSN"]["nDCG@10"]["std"],
        e1["variants"]["Tree_LoRA_PolyTree_LSN"]["nDCG@10"]["std"],
        e1["variants"]["Flat_QueryLoRA"]["nDCG@10"]["std"],
        e1["variants"]["HNSW_PolyTree_LSN_T870"]["nDCG@10"]["std"],
    ]
    colors = [
        C_GRAY,
        C_SLATE,
        C_RED,
        C_ORANGE,
        "#D97706",
        "#60A5FA",
        C_PURPLE,
        C_BLUE,
        "#475569",
        C_TEAL,
    ]
    y = np.arange(len(labels))
    bars = ax.barh(y, means, xerr=stds, height=0.68, color=colors, edgecolor="#1F2937", linewidth=0.45, capsize=2.0, error_kw={"lw": 0.75})
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.0)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 0.565)
    ax.set_xlabel("HERB 3A Test nDCG@10 (5 Seeds, 0% Unseen Overlap)")
    ax.set_title("(a) 5-Seed Causal Decomposition (Tree · LoRA · Attn · LSN)", fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, val, sd in zip(bars, means, stds):
        ax.text(val + sd + 0.008, bar.get_y() + bar.get_height() / 2.0, f"{val:.3f}", va="center", ha="left", fontsize=5.8, fontweight="bold")

    ax2 = axes[1]
    sw = e2["scaling_sweep"]
    ns = np.array([r["n_docs"] / 1000.0 for r in sw])
    series = [
        ("Flat_IVF_Fine_L32", "1-Level Flat IVF (L=32)", C_RED, "o", "-"),
        ("Flat_IVF_Coarse", "1-Level Flat IVF (sqrt N)", C_ORANGE, "s", "--"),
        ("Random_LSH", "Random LSH (1.4% R@10)", C_GRAY, "x", ":"),
        ("HTMEM_Tree_Depth2", "HT-MEM Tree (Depth 2)", C_BLUE, "^", "-"),
        ("HTMEM_Tree_Depth3", "HT-MEM Tree (Depth 3)", C_TEAL, "D", "-"),
    ]
    for key, lbl, col, mk, ls in series:
        ms = [r["methods"][key]["total_1q_ms"] for r in sw]
        ax2.plot(ns, ms, marker=mk, linestyle=ls, color=col, lw=1.35, markersize=4.0, label=lbl)

    ax2.annotate(
        "15,625 centroids\n(43.2s build)",
        xy=(500, sw[-1]["methods"]["Flat_IVF_Fine_L32"]["total_1q_ms"]),
        xytext=(135, 2.28),
        fontsize=5.6,
        color=C_RED,
        arrowprops={"arrowstyle": "->", "color": C_RED, "lw": 0.75},
    )
    ax2.annotate(
        "1,494 protos\n3.9x faster, 19.8s build",
        xy=(500, sw[-1]["methods"]["HTMEM_Tree_Depth3"]["total_1q_ms"]),
        xytext=(128, 0.12),
        fontsize=5.6,
        color=C_TEAL,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_TEAL, "lw": 0.75},
    )
    ax2.set_xscale("log")
    ax2.set_xticks([15, 38.5, 100, 250, 500])
    ax2.set_xticklabels(["15K", "38.5K", "100K", "250K", "500K"])
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.set_xlim(12.5, 620.0)
    ax2.set_ylim(0.0, 2.85)
    ax2.set_xlabel("Corpus Size $N$ (Clustered 384d Vectors)")
    ax2.set_ylabel("Single-Query Index Latency (ms, 4T CPU)")
    ax2.set_title("(b) Hierarchy vs. Flat IVF & LSH Scaling", fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=5.5)

    fig.tight_layout(pad=0.35)
    fig.savefig(os.path.join(out_dir, "fig2_causal_decomp_and_hierarchy.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_fig3_mechanistic_proofs(out_dir: str):
    e3 = _load("exp3_mechanistic_viz.json")
    fig, axes = plt.subplots(1, 3, figsize=(6.85, 2.32), gridspec_kw={"width_ratios": [1.35, 1.0, 1.05]})

    ax = axes[0]
    ex = e3["attention_heatmap_heavy"]["top_examples"][2]
    toks = ex["tokens"]
    keep_idx = [i for i, t in enumerate(toks) if t not in ("can", "you", "for", "the", "in", "?") and not t.startswith("##")]
    if len(keep_idx) > 10:
        keep_idx = keep_idx[:10]
    shown_toks = [toks[i] for i in keep_idx]
    b_labels = [f"B{b['branch_id']}: {b['label'].replace('Force', 'F.')}" for b in ex["branches"]]
    mat = np.array([[b["attn"][i] for i in keep_idx] for b in ex["branches"]], dtype=np.float64)
    im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=max(0.55, float(mat.max())))
    ax.set_xticks(np.arange(len(shown_toks)))
    ax.set_xticklabels(shown_toks, rotation=38, ha="right", fontsize=5.6)
    ax.set_yticks(np.arange(len(b_labels)))
    ax.set_yticklabels(b_labels, fontsize=5.7)
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = mat[r, c]
            if v >= 0.08:
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=4.9, color="white" if v > 0.35 else "#111827")
    ax.set_title("(a) Prototype-Conditioned Attention", fontweight="bold")
    ax.set_xlabel("Query Content Tokens (Unseen T3 Query)", fontsize=6.5)

    ax2 = axes[1]
    h64_flat = np.array(e3["svd_spectrum"]["herb3a_64d_211q"]["flat_frozen"]["normalized_sv"])
    h64_ht = np.array(e3["svd_spectrum"]["herb3a_64d_211q"]["htmem_cross_attn_unmasked"]["normalized_sv"])
    l128_flat = np.array(e3["svd_spectrum"]["limit_full_128d_150q"]["flat_frozen"]["normalized_sv"])
    l128_ht = np.array(e3["svd_spectrum"]["limit_full_128d_150q"]["htmem_cross_attn_unmasked"]["normalized_sv"])

    ax2.semilogy(np.arange(1, len(h64_flat) + 1), np.maximum(h64_flat, 1e-6), "--", color=C_GRAY, lw=1.1, label="HERB-64d Flat (R=64)")
    ax2.semilogy(np.arange(1, len(h64_ht) + 1), np.maximum(h64_ht, 1e-6), "-", color=C_BLUE, lw=1.35, label="HERB-64d HT-MEM (R=211)")
    ax2.semilogy(np.arange(1, len(l128_flat) + 1), np.maximum(l128_flat, 1e-6), ":", color=C_RED, lw=1.1, label="LIMIT-128d Flat (R=128)")
    ax2.semilogy(np.arange(1, len(l128_ht) + 1), np.maximum(l128_ht, 1e-6), "-", color=C_TEAL, lw=1.35, label="LIMIT-128d HT-MEM (R=150)")
    ax2.axvline(64, color=C_BLUE, linestyle=":", lw=0.7, alpha=0.65)
    ax2.axvline(128, color=C_TEAL, linestyle=":", lw=0.7, alpha=0.65)
    ax2.set_ylim(1e-5, 1.5)
    ax2.set_xlabel("Singular Value Index $k$")
    ax2.set_ylabel("Normalized $\\sigma_k / \\sigma_1$")
    ax2.set_title("(b) Unmasked Score-Matrix SVD", fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.90, fontsize=5.0)

    ax3 = axes[2]
    pts = e3["w1_vs_drop"]["points"]
    stage_styles = {
        "T1_seen": (C_TEAL, "o", "HERB T1 (Seen)"),
        "T2_unseen": (C_BLUE, "^", "HERB T2 (Unseen)"),
        "T3_unseen": (C_ORANGE, "s", "HERB T3 (Unseen)"),
        "External_Domain": (C_RED, "D", "External (Legal/FiQA)"),
    }
    xs_all, ys_all = [], []
    for st, (col, mk, lbl) in stage_styles.items():
        sub = [p for p in pts if p["stage"] == st]
        if not sub:
            continue
        xs = [p["w1_rel_aff"] for p in sub]
        ys = [p["gain_over_frozen"] for p in sub]
        xs_all.extend(xs)
        ys_all.extend(ys)
        ax3.scatter(xs, ys, c=col, marker=mk, s=22, alpha=0.88, edgecolors="#111827", linewidths=0.35, label=lbl)

    xs_np = np.array(xs_all, dtype=np.float64)
    ys_np = np.array(ys_all, dtype=np.float64)
    slope, intercept = np.polyfit(xs_np, ys_np, 1)
    x_line = np.linspace(xs_np.min(), xs_np.max(), 50)
    ax3.plot(x_line, slope * x_line + intercept, "--", color=C_NAVY, lw=1.05)
    ax3.axhline(0.0, color=C_GRAY, linestyle=":", lw=0.75)
    corr = e3["w1_vs_drop"]["correlations_all_including_external"]["w1_rel_aff_vs_gain_over_frozen"]
    ax3.text(
        0.04,
        0.06,
        f"$r = {corr['pearson_r']:.2f}$\n$p = {corr['pearson_p']:.3f}$",
        transform=ax3.transAxes,
        ha="left",
        va="bottom",
        fontsize=5.8,
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#CBD5E1", "lw": 0.6},
    )
    ax3.set_ylim(-0.17, 0.56)
    ax3.set_xlabel("Relative Prototype Shift $W_1^{\\mathrm{rel}}$")
    ax3.set_ylabel("Transfer Gain ($\\Delta$nDCG@10 vs. Frozen)")
    ax3.set_title("(c) Empirical $W_1^{\\mathrm{rel}}$ vs. Transfer", fontweight="bold")
    ax3.grid(True, linestyle="--", alpha=0.4)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=4.8)

    fig.tight_layout(pad=0.30)
    fig.savefig(os.path.join(out_dir, "fig3_mechanistic_proofs.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_fig4_industry_and_backbones(out_dir: str):
    e4 = _load("exp4_industry_baselines.json")
    q3_lb = _load("exp5_backbone_qwen3_legalbench_s42.json")["legalbench_s42_from_task319"]["methods"]
    q3_herb_path = RES / "exp5_backbone_qwen3.json"
    q3_herb = json.loads(q3_herb_path.read_text(encoding="utf-8")).get("herb3a", {}).get("methods", {}) if q3_herb_path.is_file() else {}
    e1 = _load("exp1_herb3a_5seed_decomp.json")

    fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.55), gridspec_kw={"width_ratios": [1.08, 1.0]})

    ax = axes[0]
    lb = e4["legalbench"]["methods"]
    hb = e4["herb"]["methods"]
    pts_spec = [
        ("FAISS_HNSW_Frozen", "HNSW Frozen", C_GRAY, "o"),
        ("HNSW_Plus_MiniLM_L2_Top20", "HNSW + MiniLM-L2", C_ORANGE, "s"),
        ("HNSW_Plus_BGE_Reranker_Large_Top20", "HNSW + BGE-Rerank-L (560M)", C_RED, "v"),
        ("ColBERTv2_Exact_MaxSim", "ColBERTv2 MaxSim", C_PURPLE, "P"),
        ("MUVERA_FDE_R200", "MUVERA FDE (d=2048)", C_MAGENTA, "D"),
        ("HTMEM_MultiView_Tree", "HT-MEM Tree", C_BLUE, "^"),
        ("HTMEM_HNSW_Companion", "HT-MEM HNSW Companion", C_TEAL, "*"),
    ]
    for key, lbl, col, mk in pts_spec:
        lv = lb[key]
        hv = hb[key]
        ms_mean = 0.5 * (
            (lv.get("idx_1q_ms") or lv.get("total_idx_rr_1q_ms") or lv.get("idx_1q_ms_cpu"))
            + (hv.get("idx_1q_ms") or hv.get("total_idx_rr_1q_ms") or hv.get("idx_1q_ms_cpu"))
        )
        ndcg_mean = 0.5 * (lv["nDCG@10"] + hv["nDCG@10"])
        ram_mean = 0.5 * (
            (lv.get("ram_mb") or lv.get("total_ram_fp16_mb") or lv.get("ram_fp16_mb"))
            + (hv.get("ram_mb") or hv.get("total_ram_fp16_mb") or hv.get("ram_fp16_mb"))
        )
        size = max(28.0, min(145.0, 22.0 + ram_mean * 0.145))
        if key == "HTMEM_HNSW_Companion":
            size = 115.0
        ax.scatter([ms_mean], [ndcg_mean], s=size, c=col, marker=mk, alpha=0.92, edgecolors="#111827", linewidths=0.55, label=f"{lbl} ({ram_mean:.0f}MB)", zorder=4)
    ax.annotate(
        "HT-MEM HNSW\n0.574 nDCG @ 0.43ms\n49MB (1x RAM)",
        xy=(0.43, 0.574),
        xytext=(1.15, 0.555),
        fontsize=5.5,
        fontweight="bold",
        color=C_TEAL,
        arrowprops={"arrowstyle": "->", "color": C_TEAL, "lw": 0.8},
    )
    ax.set_xscale("log")
    ax.set_xlim(0.12, 650.0)
    ax.set_ylim(0.14, 0.65)
    ax.set_xlabel("Mean Serving Latency: Index + Rerank (ms/q, log)")
    ax.set_ylabel("Mean nDCG@10 (LegalBench + HERB 3A)")
    ax.set_title("(a) Industry Baselines: Speed, Memory & Accuracy", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=4.7, markerscale=0.62)

    ax2 = axes[1]
    groups = [
        "BGE-small\n33M (384d)\nHERB 3A",
        "EmbGemma-2\n271M (768d)\nLegalBench",
        "Qwen3-0.6B\n600M (1024d)\nLegalBench",
    ]
    frozen_v = [e1["baselines_deterministic"]["Frozen_FullScan"]["nDCG@10"], 0.4328, q3_lb["Frozen_Dense_FullScan"]["nDCG@10_mean"]]
    qlora_v = [e1["variants"]["Flat_QueryLoRA"]["nDCG@10"]["mean"], 0.6950, q3_lb["Flat_QueryLoRA"]["nDCG@10_mean"]]
    tree_v = [e1["variants"]["Tree_LoRA_PolyTree_LSN"]["nDCG@10"]["mean"], 0.6997, q3_lb["HTMEM_LR_PTCA"]["nDCG@10_mean"]]
    hnsw_v = [e1["variants"]["HNSW_PolyTree_LSN_T870"]["nDCG@10"]["mean"], 0.7119, q3_lb["HTMEM_HNSW_Companion"]["nDCG@10_mean"]]

    if q3_herb:
        groups.append("Qwen3-0.6B\n600M (1024d)\nHERB 3A")
        frozen_v.append(q3_herb["Frozen_Dense_FullScan"]["nDCG@10_mean"])
        qlora_v.append(q3_herb["Flat_QueryLoRA"]["nDCG@10_mean"])
        tree_v.append(max(q3_herb["HTMEM_LR_PTCA"]["nDCG@10_mean"], q3_herb["HTMEM_PolyTree32"]["nDCG@10_mean"]))
        hnsw_v.append(q3_herb["HTMEM_HNSW_Companion"]["nDCG@10_mean"])

    x = np.arange(len(groups))
    w = 0.20
    ax2.bar(x - 1.5 * w, frozen_v, width=w, color=C_GRAY, label="Frozen Dense (100%)")
    ax2.bar(x - 0.5 * w, qlora_v, width=w, color=C_ORANGE, label="Flat Query-LoRA (100%)")
    ax2.bar(x + 0.5 * w, tree_v, width=w, color=C_BLUE, label="HT-MEM Tree (2–5%)")
    ax2.bar(x + 1.5 * w, hnsw_v, width=w, color=C_TEAL, label="HT-MEM HNSW (1–2%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(groups, fontsize=5.4)
    ax2.set_ylim(0.0, 0.86)
    ax2.set_ylabel("Test nDCG@10")
    ax2.set_title("(b) Scaling Across Backbone Sizes (33M to 600M)", fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=5.0, ncol=2)

    fig.tight_layout(pad=0.35)
    fig.savefig(os.path.join(out_dir, "fig4_industry_pareto_and_backbones.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_fig5_scale_and_rust(out_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.35), gridspec_kw={"width_ratios": [1.05, 1.0]})

    ax = axes[0]
    pts = [
        (30.50, 0.4517, "Frozen Full", C_GRAY, "o", (0, -9)),
        (1.25, 0.4506, "Frozen HNSW", C_SLATE, "o", (6, -3)),
        (0.72, 0.5312, "QLoRA-221K HNSW", C_ORANGE, "s", (6, -6)),
        (1.26, 0.5544, "QLoRA-664K HNSW", C_RED, "D", (6, 2)),
        (157.60, 0.5398, "Std Poly-32 Full\n(157.6ms)", C_PURPLE, "P", (-38, -14)),
        (4.07, 0.5382, "Std HNSW->Poly32", C_MAGENTA, "v", (6, -10)),
        (4.56, 0.5474, "HT-MEM HNSW+LSN\n(4.56ms, 34.6x)", C_TEAL, "*", (8, -2)),
    ]
    for ms, nd, lbl, col, mk, off in pts:
        ax.scatter([ms], [nd], s=90 if mk == "*" else 30, c=col, marker=mk, edgecolors="#111827", linewidths=0.45, zorder=4)
        ax.annotate(lbl, xy=(ms, nd), xytext=off, textcoords="offset points", fontsize=5.4, color=col, fontweight="bold" if mk == "*" else "normal")
    ax.set_xscale("log")
    ax.set_xlim(0.45, 280.0)
    ax.set_ylim(0.435, 0.572)
    ax.set_xlabel("Single-Query Index Latency (ms, 4T CPU, log)")
    ax.set_ylabel("HotpotQA 200K Test nDCG@10")
    ax.set_title("(a) 200K Scale Crossover (SimCSE-BERT 768d)", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax2 = axes[1]
    rt_labels = ["PyTorch\nMPS bs=1", "PyTorch\nCPU1 bs=1", "Rust Metal\nbs=1 (2.6x)", "PyTorch\nMPS bs=32", "Rust Metal\nbs=32"]
    pt_ms = [18.53, 14.18, 7.101, 2.220, 3.916]
    rt_cols = [C_GRAY, C_SLATE, C_TEAL, C_ORANGE, C_BLUE]
    xr = np.arange(len(rt_labels))
    bars = ax2.bar(xr, pt_ms, width=0.58, color=rt_cols, edgecolor="#1F2937", linewidth=0.45)
    for b, v in zip(bars, pt_ms):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 0.45, f"{v:.2f}ms", ha="center", va="bottom", fontsize=5.6, fontweight="bold")
    ax2.set_xticks(xr)
    ax2.set_xticklabels(rt_labels, fontsize=5.7)
    ax2.set_ylim(0.0, 21.8)
    ax2.set_ylabel("End-to-End Raw-Text Latency (ms/q)")
    ax2.set_title("(b) Pure-Rust .htmem/ Parity (265/265 = 100%)", fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=0.35)
    fig.savefig(os.path.join(out_dir, "fig5_scale_and_rust.pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
    os.makedirs(out_dir, exist_ok=True)
    make_fig1_architecture(out_dir)
    make_fig2_causal_and_hierarchy(out_dir)
    make_fig3_mechanistic_proofs(out_dir)
    make_fig4_industry_and_backbones(out_dir)
    make_fig5_scale_and_rust(out_dir)
    print("REGENERATED_5_ICML_FIGURES")


if __name__ == "__main__":
    main()
