import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.titlesize": 7.8,
    "axes.labelsize": 7.3,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 5.6,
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
    fig, ax = plt.subplots(figsize=(6.75, 2.26))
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
        0.240,
        0.278,
        "3-Tier Auto Partitioner\n$N{<}4\\text{k}$: Bal. Sph. K-Means\n$4\\text{k}$–$100\\text{k}$: SoftBand $\\cdot$ ${\\geq}100\\text{k}$: Strict",
        "#ECFDF5",
        C_TEAL,
        fs=5.75,
        bold=True,
    )
    _box(
        ax,
        0.479,
        0.630,
        0.228,
        0.278,
        "Balanced Leaves ($L{=}32$)\n93–99% Free-Slot Fill $\\cdot$ 1.20× Ov.\nDisjoint / Staged Online Growth",
        "#EEF2FF",
        C_NAVY,
        fs=5.75,
        bold=True,
    )
    _box(
        ax,
        0.734,
        0.630,
        0.246,
        0.278,
        "Two Free Tree Primitives\n(i) IntraNeg8: $O(1)$ Sibling Negs\n(ii) leaf_local SPLADE Scalpel",
        "#FFFBEB",
        C_ORANGE,
        tc="#78350F",
        fs=5.8,
        bold=True,
    )

    _arrow(ax, 0.185, 0.769, 0.212, 0.769, C_BLUE)
    _arrow(ax, 0.452, 0.769, 0.479, 0.769, C_TEAL)
    _arrow(ax, 0.707, 0.769, 0.734, 0.769, C_NAVY)

    bg_left = FancyBboxPatch(
        (0.008, 0.015),
        0.542,
        0.485,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor="#FFFDF9",
        edgecolor="#CBD5E1",
        linewidth=0.75,
    )
    ax.add_patch(bg_left)
    ax.text(
        0.020,
        0.470,
        "2. Two Complementary $O(1)$ Heads (Lemma 3.3: $\\|\\Delta\\|_2 \\leq 0.85$)",
        fontsize=6.4,
        fontweight="bold",
        color=C_NAVY,
        va="center",
    )

    _box(
        ax,
        0.020,
        0.130,
        0.145,
        0.285,
        "Raw Query $x$\nTop-$K$ LoRA\n$H_q, q_{\\mathrm{cls}}$\n(Prefix-Cached)",
        "#FEF2F2",
        C_RED,
        fs=5.8,
        bold=True,
    )
    _box(
        ax,
        0.193,
        0.272,
        0.342,
        0.155,
        "Head 1: CrossAttn (v4.2.1) — $q(x, c_\\ell)$\nPrototype-Conditioned: Breaks $d$-Rank Cap (LIMIT)",
        "#F5F3FF",
        C_PURPLE,
        fs=5.65,
        bold=True,
    )
    _box(
        ax,
        0.193,
        0.042,
        0.342,
        0.200,
        "Head 2: PolyTree-32 (v5.0 Default, 321K–642K)\n$M{=}32$ Bounded Views $y_m = \\pi(q_{\\mathrm{cls}} + \\Delta_m)$\nPure InfoNCE + IntraNeg8 + Detached Dual Gate",
        "#ECFDF5",
        C_TEAL,
        tc="#064E3B",
        fs=5.7,
        bold=True,
        lw=1.1,
    )

    _arrow(ax, 0.165, 0.320, 0.193, 0.345, C_RED)
    _arrow(ax, 0.165, 0.215, 0.193, 0.155, C_RED)

    bg_right = FancyBboxPatch(
        (0.568, 0.015),
        0.424,
        0.485,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor="#F8FAFC",
        edgecolor=C_BLUE,
        linewidth=0.85,
    )
    ax.add_patch(bg_right)
    ax.text(
        0.580,
        0.470,
        "3. Two Zero-Retrain Backends (Identical Weights)",
        fontsize=6.4,
        fontweight="bold",
        color=C_NAVY,
        va="center",
    )

    _box(
        ax,
        0.582,
        0.258,
        0.396,
        0.172,
        "Path A: Self-Contained PolyTree-32 Tree\n$\\leq 50\\text{k}$ Dual-Modal $\\cdot$ Continual Unseen $\\cdot$ Fast Build\nSparse Branch Rescue + Pure-Rust .htmem/ (100%)",
        "#EFF6FF",
        C_BLUE,
        tc=C_NAVY,
        fs=5.6,
        bold=True,
        lw=1.0,
    )
    _box(
        ax,
        0.582,
        0.042,
        0.396,
        0.182,
        "Path B: Zero-Retrain HNSW-Poly32 Companion\nFAISS HNSW ($M{=}32$) + Shared Views + leaf_local CSR\nCures FiQA/NFCorpus/CoSQA/Legal $\\cdot$ Wins $N{\\geq}100\\text{k}$",
        "#FFF7ED",
        C_RED,
        tc="#7C2D12",
        fs=5.6,
        bold=True,
        lw=1.0,
    )

    _arrow(ax, 0.535, 0.345, 0.582, 0.345, C_PURPLE, lw=0.85, ls="--")
    _arrow(ax, 0.535, 0.180, 0.582, 0.310, C_TEAL, lw=1.05)
    _arrow(ax, 0.535, 0.125, 0.582, 0.125, C_TEAL, lw=1.05)

    _arrow(ax, 0.560, 0.630, 0.470, 0.427, C_NAVY, lw=0.85)
    ax.text(
        0.515,
        0.546,
        "Frozen Prototypes $c_b, c_{b,\\ell}$",
        fontsize=5.5,
        color=C_NAVY,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.95),
    )

    _arrow(ax, 0.815, 0.630, 0.815, 0.500, C_ORANGE, lw=0.95)
    ax.text(
        0.815,
        0.546,
        "IntraNeg8 + leaf_local CSR",
        fontsize=5.6,
        color="#B45309",
        ha="center",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.95),
    )

    plt.tight_layout(pad=0.06)
    fig.savefig(os.path.join(out_dir, "fig1_architecture.pdf"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig2_theory_and_continual(out_dir: str):
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.12), gridspec_kw={"width_ratios": [1.02, 1.12, 1.24]})

    ax = axes[0]
    methods_a = ["QL389", "QL111", "Poly32", "PT32\n(v5.0)", "CrossAttn\n(v4.2.1)"]
    r10_vals = [0.0589, 0.0611, 0.0656, 0.0544, 0.1111]
    r10_stds = [0.0038, 0.0069, 0.0038, 0.0126, 0.0315]
    hr_vals = [128.0, 128.0, 128.0, 128.0, 150.0]
    xa = np.arange(len(methods_a))
    bar_cols = [C_GRAY, C_BLUE, C_PURPLE, C_ORANGE, C_TEAL]

    ax.bar(xa, r10_vals, yerr=r10_stds, width=0.56, color=bar_cols, alpha=0.88, capsize=2.0, error_kw={"lw": 0.7})
    ax.set_xticks(xa)
    ax.set_xticklabels(methods_a, fontsize=5.6)
    ax.set_ylim(0.0, 0.185)
    ax.set_yticks([0.0, 0.04, 0.08, 0.12, 0.16])
    ax.set_ylabel("Unmasked R@10 (3-Seed)")
    ax.set_title("(a) LIMIT-full d=128 (Unmasked)")
    ax.grid(axis="y", alpha=0.30)

    ax2 = ax.twinx()
    ax2.axhline(128.0, color=C_RED, ls="--", lw=0.85, alpha=0.85)
    ax2.plot(xa, hr_vals, "D-", color=C_NAVY, markersize=3.8, lw=1.1, label="Unm. HardRank")
    ax2.set_ylim(95, 178)
    ax2.set_yticks([100, 128, 150])
    ax2.set_ylabel("Unmasked HardRank", color=C_NAVY)
    ax2.tick_params(axis="y", colors=C_NAVY)

    ax2.text(0.05, 131.5, "Linear Cap d=128", fontsize=5.0, color=C_RED, fontweight="bold")
    ax2.text(
        2.15,
        162.5,
        "CrossAttn: HR=150>128 (3/3)\nPT32: view collapse (cos=1.00)",
        ha="center",
        fontsize=4.85,
        fontweight="bold",
        color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.14", fc="#EEF2FF", ec=C_NAVY, lw=0.5),
    )

    ax = axes[1]
    pts = [
        (0.370, 0.1814, "QL389", C_GRAY, "o", 22, (4, -3), "left"),
        (1.875, 0.1858, "SupHyb", C_GRAY, "v", 24, (4, -2), "left"),
        (0.728, 0.2226, "2S-QL→P", C_MAGENTA, "P", 26, (-5, 0), "right"),
        (1.675, 0.2325, "Poly-32\n(100%)", C_PURPLE, "D", 24, (5, -2), "left"),
        (1.210, 0.2154, "v4.2.1 P", C_RED, "x", 26, (0, -9), "center"),
        (1.988, 0.2565, "v4.2.1 D", C_RED, "^", 24, (1, -10), "center"),
        (0.488, 0.2468, "HNSW P\nT200", C_BLUE, "o", 24, (-4, -10), "center"),
        (0.651, 0.2575, "v5.0 PT32\nPure (.258)", C_NAVY, "s", 34, (-5, 11), "center"),
        (1.238, 0.2649, "HNSW P\nT870", C_BLUE, "^", 28, (4, 8), "left"),
        (1.364, 0.2939, "v5.0 PT32 Dual\n#1 (.294, 1.36ms)", C_TEAL, "*", 85, (5, 1), "left"),
        (3.214, 0.2638, "HNSW D\nLL", C_ORANGE, "s", 24, (5, -1), "left"),
        (16.44, 0.2704, "HNSW D\nCL", C_ORANGE, "D", 22, (-4, -11), "right"),
    ]
    pareto_x = [0.488, 0.651, 1.364]
    pareto_y = [0.2468, 0.2575, 0.2939]
    ax.plot(pareto_x, pareto_y, "--", color=C_TEAL, lw=0.95, alpha=0.8)

    for px, py, lbl, col, mk, sz, offs, ha in pts:
        ax.scatter([px], [py], color=col, marker=mk, s=sz, zorder=5, edgecolors="white" if mk == "*" else None, linewidths=0.4)
        ax.annotate(
            lbl,
            xy=(px, py),
            xytext=offs,
            textcoords="offset points",
            fontsize=4.65,
            fontweight="bold" if col in (C_TEAL, C_NAVY) else "normal",
            color=col if col != C_GRAY else C_SLATE,
            ha=ha,
            va="center",
        )

    ax.set_xscale("log")
    ax.set_xlim(0.24, 28.0)
    ax.set_xticks([0.5, 1.0, 2.0, 5.0, 15.0])
    ax.set_xticklabels(["0.5", "1", "2", "5", "15"])
    ax.set_ylim(0.165, 0.320)
    ax.set_yticks([0.18, 0.22, 0.26, 0.30])
    ax.set_xlabel("4T CPU Index Latency idx_1q (ms, log)")
    ax.set_ylabel("HERB 3A nDCG@10 (5-Seed)")
    ax.set_title("(b) HERB 3A Accuracy–Speed Pareto")
    ax.grid(True, which="major", alpha=0.30)

    ax = axes[2]
    stages = ["T1\n(Seen)", "T2\n(+8 Un.)", "T3\n(+8 Un.)", "S3\nMacro"]
    xc = np.arange(len(stages))

    pt_disj_d = [0.4100, 0.3470, 0.2946, 0.3505]
    pt_stg_d = [0.4123, 0.3456, 0.2895, 0.3491]
    pt_disj_p = [0.3669, 0.3274, 0.2623, 0.3189]
    poly32 = [0.3567, 0.3390, 0.2615, 0.3191]
    hnsw_p = [0.3982, 0.3219, 0.2423, 0.3208]
    hnsw_d = [0.3904, 0.2979, 0.2269, 0.3051]
    v421_p = [0.3040, 0.3019, 0.2003, 0.2687]
    ql111 = [0.2757, 0.2502, 0.1681, 0.2313]

    ax.plot(xc, pt_disj_d, "s-", color=C_TEAL, lw=1.65, markersize=3.8, label="v5 PT32 Disj D (1.19ms)")
    ax.plot(xc, pt_stg_d, "^--", color="#0F766E", lw=1.05, markersize=3.0, label="v5 PT32 Stg D (1.22ms)")
    ax.plot(xc, pt_disj_p, "o-", color=C_NAVY, lw=1.50, markersize=3.5, label="v5 PT32 Disj P (0.51ms)")
    ax.plot(xc, poly32, "D:", color=C_PURPLE, lw=1.15, markersize=3.0, label="Poly-32 100% (1.62ms)")
    ax.plot(xc, hnsw_p, "v-.", color=C_BLUE, lw=1.05, markersize=2.9, label="v5 HNSW Onl P (1.11ms)")
    ax.plot(xc, hnsw_d, "P:", color=C_ORANGE, lw=1.00, markersize=3.1, label="v5 HNSW Onl D (15.6ms)")
    ax.plot(xc, v421_p, "x--", color=C_RED, lw=1.05, markersize=3.3, label="v4.2.1 Disj P (1.02ms)")
    ax.plot(xc, ql111, ".--", color=C_GRAY, lw=0.90, markersize=3.2, label="QLoRA 111K (0.34ms)")

    ax.set_xticks(xc)
    ax.set_xticklabels(stages, fontsize=5.8)
    ax.set_ylabel("Stage 3 nDCG@10 (5-Seed)")
    ax.set_ylim(0.14, 0.62)
    ax.set_yticks([0.15, 0.25, 0.35, 0.45])
    ax.set_title("(c) HERB T1→T2→T3 (0 Retrain)")
    ax.grid(axis="y", alpha=0.30)

    ax.text(
        1.65,
        0.432,
        "Disj Dual: +5.2%p vs HNSW Dual (13.1×)\nDisj Pure: 0.000 drift, 3.2× vs Poly-32",
        ha="center",
        fontsize=4.60,
        fontweight="bold",
        color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.12", fc="#EEF2FF", ec=C_NAVY, lw=0.5),
    )
    ax.legend(
        loc="upper center",
        ncol=2,
        frameon=True,
        framealpha=0.96,
        borderpad=0.12,
        columnspacing=0.35,
        handlelength=1.05,
        fontsize=4.45,
    )

    plt.tight_layout(pad=0.18, w_pad=0.45)
    fig.savefig(os.path.join(out_dir, "fig2_theory_and_continual.pdf"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig3_domains_and_symlora(out_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.04), gridspec_kw={"width_ratios": [1.32, 1.0]})

    ax = axes[0]
    domains = [
        "HERB 3A*\n(38.5k)",
        "MultiHop*\n(609d)",
        "LegalB.*\n(18.3k)",
        "FiQA\n(57.6k)",
        "CoSQA-U\n(6.7k)",
        "NFCorp.\n(3.6k)",
    ]
    xd = np.arange(len(domains))
    wd = 0.205
    m_sup = [0.1858, 0.8381, 0.6944, 0.4179, 0.8123, 0.3821]
    m_v421 = [0.2565, 0.8685, 0.7000, 0.3722, 0.8001, 0.3334]
    m_pt32 = [0.2939, 0.8932, 0.6997, 0.3852, 0.7922, 0.3364]
    m_hnsw = [0.2704, 0.9011, 0.7119, 0.4251, 0.8193, 0.3807]

    ax.bar(xd - 1.5 * wd, m_sup, width=wd, color=C_GRAY, alpha=0.84, label="100% Sup-Hybrid (CSR)")
    ax.bar(xd - 0.5 * wd, m_v421, width=wd, color=C_ORANGE, alpha=0.90, label="v4.2.1 CrossAttn")
    ax.bar(xd + 0.5 * wd, m_pt32, width=wd, color=C_BLUE, alpha=0.92, label="v5.0 PolyTree-32 (Path A)")
    ax.bar(xd + 1.5 * wd, m_hnsw, width=wd, color=C_TEAL, alpha=0.95, label="v5.0 HNSW-Poly32 (Path B)")

    tags = [
        (0 + 0.5 * wd, 0.294, "#1 PT32\n+10.8%p", C_BLUE),
        (1 + 1.5 * wd, 0.901, ".901\n#1", C_TEAL),
        (2 + 1.5 * wd, 0.712, ".712\n8.9×", C_TEAL),
        (3 + 1.5 * wd, 0.425, "Cured\n.425", C_TEAL),
        (4 + 1.5 * wd, 0.819, ".819\nPure", C_TEAL),
        (5 + 1.5 * wd, 0.382, "Tie\n(p=.75)", C_NAVY),
    ]
    for tx, ty, txt, col in tags:
        ax.text(tx, ty + 0.018, txt, ha="center", va="bottom", fontsize=4.8, fontweight="bold", color=col)

    ax.set_xticks(xd)
    ax.set_xticklabels(domains, fontsize=5.6)
    ax.set_ylim(0.0, 1.15)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("nDCG@10 (Fixed CSR)")
    ax.set_title("(a) 6-Domain Fair Comparison: v5.0 Cures v4.2.1 Drops")
    ax.grid(axis="y", alpha=0.30)
    ax.legend(
        loc="upper right",
        ncol=2,
        frameon=True,
        framealpha=0.96,
        borderpad=0.12,
        columnspacing=0.45,
        handlelength=1.0,
        fontsize=4.75,
    )

    ax = axes[1]
    suites = ["MultiHop\n(609d)", "HippoC.\n(1.5k)", "HERB 3A\n(Unseen)", "HERB 3B\n(30-Pr.)", "4-Suite\nMean"]
    xs = np.arange(len(suites))
    ws = 0.195
    sym_all12 = [0.8436, 0.6584, 0.2537, 0.3032, 0.5147]
    sym_stale = [0.6995, 0.5814, 0.1472, 0.1807, 0.4022]
    v5_pure = [0.8720, 0.6352, 0.2657, 0.3885, 0.5404]
    v5_dual = [0.8878, 0.6883, 0.2898, 0.3906, 0.5641]

    ax.bar(xs - 1.5 * ws, sym_all12, width=ws, color=C_PURPLE, label="Sym-All12 (Re-Emb)")
    ax.bar(xs - 0.5 * ws, sym_stale, width=ws, color=C_RED, alpha=0.84, label="Sym-All12 (Stale)")
    ax.bar(xs + 0.5 * ws, v5_pure, width=ws, color=C_BLUE, label="v5 PT32 Pure (0s)")
    ax.bar(xs + 1.5 * ws, v5_dual, width=ws, color=C_TEAL, label="v5 PT32 Dual (0s)")

    ax.scatter([0 + 0.5 * ws], [0.8978], marker="*", s=46, color=C_NAVY, zorder=6, label="Synergy (.898/.901)")
    ax.scatter([0 + 1.5 * ws], [0.9010], marker="*", s=46, color=C_NAVY, zorder=6)
    ax.annotate(
        "Sym-Top3 + v5.0\n.898 / .901",
        xy=(0.24, 0.905),
        xytext=(0.82, 0.935),
        fontsize=4.9,
        fontweight="bold",
        color=C_NAVY,
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.7),
    )
    ax.annotate(
        "4/4 Dual Wins (.564)\n3/4 Pure Wins (.540)",
        xy=(4 + 1.5 * ws, 0.575),
        xytext=(2.55, 0.66),
        fontsize=4.95,
        fontweight="bold",
        color=C_TEAL,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.75, connectionstyle="arc3,rad=-0.22"),
    )

    ax.set_xticks(xs)
    ax.set_xticklabels(suites, fontsize=5.55)
    ax.set_ylim(0.0, 1.15)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("nDCG@10 (bge-small, 3-Seed)")
    ax.set_title("(b) Unified v5.0 vs. Full-Reindex Sym-LoRA")
    ax.grid(axis="y", alpha=0.30)
    ax.legend(
        loc="upper right",
        ncol=1,
        frameon=True,
        framealpha=0.96,
        borderpad=0.12,
        handlelength=1.0,
        fontsize=4.7,
    )

    plt.tight_layout(pad=0.18, w_pad=0.45)
    fig.savefig(os.path.join(out_dir, "fig3_domains_and_symlora.pdf"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig4_scale_crossover(out_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.02), gridspec_kw={"width_ratios": [1.14, 1.0]})

    ax = axes[0]
    pts = [
        (30.46, 0.4517, "Frozen Full", C_GRAY, "o", 22, (0, -8), "center"),
        (1.25, 0.4506, "Frozen HNSW", C_GRAY, "s", 22, (4, -3), "left"),
        (4.05, 0.4528, "PT32 0.62%\n(candR .655)", C_RED, "x", 28, (5, 1), "left"),
        (6.50, 0.4972, "PT32 1.56%\n(candR .775)", C_RED, "^", 28, (5, -2), "left"),
        (0.72, 0.5312, "QL221K\n(ef128)", C_ORANGE, "o", 24, (2, -11), "center"),
        (1.28, 0.5446, "QL221K\n(ef256)", C_ORANGE, "s", 24, (-5, 0), "right"),
        (1.26, 0.5544, "QL664K HNSW (.554, p=.18)", C_MAGENTA, "P", 32, (2, 8), "left"),
        (28.54, 0.5640, "QL664K Full (.564, 28.5ms)", C_MAGENTA, "D", 24, (-2, 8), "center"),
        (157.60, 0.5398, "Std Poly-32 Full\n(.540, 157.6ms)", C_PURPLE, "D", 28, (6, -15), "right"),
        (4.07, 0.5382, "Std HNSW→P32", C_PURPLE, "v", 24, (4, -11), "left"),
        (2.71, 0.5399, "v5 HNSW\nT200", C_BLUE, "s", 26, (-3, -11), "center"),
        (4.56, 0.5474, "v5 HNSW-Poly32 + IN8\n.5474 @ 4.56ms (34.6×)", C_TEAL, "*", 95, (5, 6), "left"),
    ]
    ax.annotate(
        "",
        xy=(5.0, 0.5468),
        xytext=(142.0, 0.5405),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.95, ls="--", connectionstyle="arc3,rad=-0.10"),
    )
    ax.text(
        24.0,
        0.5165,
        "34.6× faster vs Poly-32\n+0.77%p (p=.0016)",
        fontsize=4.75,
        fontweight="bold",
        color=C_TEAL,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88),
    )

    for px, py, lbl, col, mk, sz, offs, ha in pts:
        ax.scatter([px], [py], color=col, marker=mk, s=sz, zorder=5, edgecolors="white" if mk == "*" else None, linewidths=0.4)
        ax.annotate(
            lbl,
            xy=(px, py),
            xytext=offs,
            textcoords="offset points",
            fontsize=4.65,
            fontweight="bold" if col in (C_TEAL, C_RED) else "normal",
            color=col if col != C_GRAY else C_SLATE,
            ha=ha,
            va="center",
        )

    ax.set_xscale("log")
    ax.set_xlim(0.48, 255.0)
    ax.set_xticks([1, 3, 10, 30, 150])
    ax.set_xticklabels(["1", "3", "10", "30", "150"])
    ax.set_ylim(0.435, 0.588)
    ax.set_yticks([0.45, 0.49, 0.53, 0.57])
    ax.set_xlabel("4T CPU Index Latency idx_1q (ms, log)")
    ax.set_ylabel("HotpotQA 200k nDCG@10 (3-Seed)")
    ax.set_title("(a) 200k Scale Crossover (SimCSE-BERT)")
    ax.grid(True, which="major", alpha=0.30)

    ax = axes[1]
    labels = [
        "All-Level\ne-means (GPU)",
        "FaissLloyd\n25ep (CPU)",
        "Lloyd 25ep\n(GPU)",
        "Tiered-SoftBand\n(1M, Gini .111)",
        "v4.1 Bal.\nK-Means (CPU)",
        "v5.0 Auto/Strict\n(≥100k, .052)",
    ]
    times = [245.35, 155.27, 139.41, 46.04, 40.17, 36.37]
    colors = [C_RED, C_GRAY, C_ORANGE, "#D97706", C_BLUE, C_TEAL]
    y = np.arange(len(labels))
    ax.barh(y, times, color=colors, height=0.58)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=5.65)
    ax.invert_yaxis()
    ax.set_xlabel("1M Real MS MARCO depth=3 Build Time (s)")
    ax.set_title("(b) 1M 3-Tier Auto Build & Balance Gini")
    ax.set_xlim(0, 410)
    ax.grid(axis="x", alpha=0.30)
    for yi, t in enumerate(times):
        tag = f" {t + 1e-6:.1f}s"
        if yi == 0:
            tag += " (85% in leaves)"
        elif yi == 3:
            tag += " (Gini .111)"
        elif yi == 4:
            tag += " (Gini .075)"
        elif yi == 5:
            tag += " (6.75×, R@10 .801)"
        ax.text(
            t + 4.5,
            yi,
            tag,
            va="center",
            fontsize=5.4,
            fontweight="bold" if yi == 5 else "normal",
            color=C_TEAL if yi == 5 else ("#B45309" if yi == 3 else "#111827"),
        )

    plt.tight_layout(pad=0.18, w_pad=0.48)
    fig.savefig(os.path.join(out_dir, "fig4_scale_crossover.pdf"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_figE1_rust_serving(out_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(6.65, 2.22), gridspec_kw={"width_ratios": [1.0, 1.0]})

    ax = axes[0]
    labels_v5 = [
        "PyTorch\nMPS bs=1",
        "Rust CPU\n1t bs=1",
        "PyTorch\nCPU bs=1",
        "Rust Metal\n1t bs=1",
        "PyTorch\nCPU bs=32",
        "Rust CPU\n8t bs=32",
        "Rust Metal\n8t bs=32",
        "PyTorch\nMPS bs=32",
    ]
    lats_v5 = [18.528, 19.051, 14.176, 7.101, 9.484, 8.358, 3.916, 2.220]
    cols_v5 = [C_GRAY, C_ORANGE, C_BLUE, C_TEAL, C_BLUE, C_ORANGE, C_NAVY, C_PURPLE]
    x5 = np.arange(len(labels_v5))
    ax.bar(x5, lats_v5, width=0.58, color=cols_v5, alpha=0.92)
    ax.axvline(3.5, color=C_GRAY, ls="--", lw=0.75, alpha=0.8)
    ax.set_xticks(x5)
    ax.set_xticklabels(labels_v5, fontsize=5.1)
    ax.set_ylim(0.0, 24.5)
    ax.set_ylabel("Raw-Text Latency (ms/query)")
    ax.set_title("(a) v5.0 PolyTree-32 .htmem/ (265/265 = 100%)")
    ax.grid(axis="y", alpha=0.30)
    for xi, lv in enumerate(lats_v5):
        tag = f"{lv:.2f}"
        if xi == 3:
            tag = "7.10ms\n(2.61×)"
        elif xi == 6:
            tag = "3.92ms"
        elif xi == 7:
            tag = "2.22ms\n(MPS)"
        ax.text(
            xi,
            lv + 0.45,
            tag,
            ha="center",
            va="bottom",
            fontsize=5.0,
            fontweight="bold" if xi in (3, 7) else "normal",
            color=C_TEAL if xi == 3 else (C_PURPLE if xi == 7 else "#111827"),
        )
    ax.text(1.5, 22.3, "Interactive bs=1", ha="center", fontsize=5.4, fontweight="bold", color=C_NAVY)
    ax.text(5.5, 22.3, "Batched bs=32 (Honest MPS Lead)", ha="center", fontsize=5.4, fontweight="bold", color=C_SLATE)

    ax = axes[1]
    labels_v4 = [
        "PyTorch\nMPS bs=1",
        "Rust CPU\n1t bs=1",
        "PyTorch\nCPU bs=1",
        "Rust Metal\n1t bs=1",
        "Rust CPU\n8t bs=32",
        "PyTorch\nCPU bs=32",
        "Rust Metal\n8t bs=32",
        "PyTorch\nMPS bs=32",
    ]
    lats_v4 = [16.251, 12.081, 8.602, 4.997, 5.677, 3.533, 3.232, 2.431]
    cols_v4 = [C_GRAY, C_ORANGE, C_BLUE, C_TEAL, C_ORANGE, C_BLUE, C_NAVY, C_PURPLE]
    x4 = np.arange(len(labels_v4))
    ax.bar(x4, lats_v4, width=0.58, color=cols_v4, alpha=0.92)
    ax.axvline(3.5, color=C_GRAY, ls="--", lw=0.75, alpha=0.8)
    ax.set_xticks(x4)
    ax.set_xticklabels(labels_v4, fontsize=5.1)
    ax.set_ylim(0.0, 21.5)
    ax.set_ylabel("Raw-Text Latency (ms/query)")
    ax.set_title("(b) v4.2 CrossAttn .htmem/ (265/265 = 100%)")
    ax.grid(axis="y", alpha=0.30)
    for xi, lv in enumerate(lats_v4):
        tag = f"{lv:.2f}"
        if xi == 3:
            tag = "5.00ms\n(3.25×)"
        elif xi == 6:
            tag = "3.23ms"
        elif xi == 7:
            tag = "2.43ms\n(MPS)"
        ax.text(
            xi,
            lv + 0.40,
            tag,
            ha="center",
            va="bottom",
            fontsize=5.0,
            fontweight="bold" if xi in (3, 7) else "normal",
            color=C_TEAL if xi == 3 else (C_PURPLE if xi == 7 else "#111827"),
        )
    ax.text(1.5, 19.5, "Interactive bs=1", ha="center", fontsize=5.4, fontweight="bold", color=C_NAVY)
    ax.text(5.5, 19.5, "Batched bs=32 (Honest MPS Lead)", ha="center", fontsize=5.4, fontweight="bold", color=C_SLATE)

    plt.tight_layout(pad=0.20, w_pad=0.48)
    fig.savefig(os.path.join(out_dir, "figE1_rust_serving.pdf"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def main():
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
    os.makedirs(out_dir, exist_ok=True)
    make_fig1_architecture(out_dir)
    make_fig2_theory_and_continual(out_dir)
    make_fig3_domains_and_symlora(out_dir)
    make_fig4_scale_crossover(out_dir)
    make_figE1_rust_serving(out_dir)
    print("REGENERATED_5_V50_ICML_FIGURES")


if __name__ == "__main__":
    main()
