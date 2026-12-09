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
    "axes.titlesize": 7.9,
    "axes.labelsize": 7.4,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 5.8,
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
C_LIGHT_GRAY = "#CBD5E1"


def _box(ax, x, y, w, h, text, fc, ec, tc="#111827", fs=6.3, bold=False, lw=0.9, ls="-"):
    rect = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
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
        arrowstyle="-|>,head_length=3.8,head_width=2.1",
        color=color,
        linewidth=lw,
        linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(arr)


def make_fig1_architecture(out_dir: str):
    fig, ax = plt.subplots(figsize=(6.75, 2.02))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    bg_top = FancyBboxPatch(
        (0.008, 0.565),
        0.984,
        0.42,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        linewidth=0.75,
    )
    ax.add_patch(bg_top)
    ax.text(
        0.02,
        0.955,
        "Frozen Document Plane (100% Frozen Single Vectors, 0s Re-Embedding, Subtree-Invariant Dynamic Growth)",
        fontsize=6.8,
        fontweight="bold",
        color=C_NAVY,
        va="center",
    )

    _box(
        ax,
        0.02,
        0.61,
        0.175,
        0.292,
        "Frozen Doc Store\n$V \\in \\mathbb{S}^{N \\times d}$\n(Immutable Keys)",
        "#EFF6FF",
        C_BLUE,
        bold=True,
    )
    _box(
        ax,
        0.223,
        0.61,
        0.242,
        0.292,
        "3-Tier Auto Partitioner\n$N{<}4\\text{k}$: Bal. Sph. K-Means\n$4\\text{k}$–$100\\text{k}$: SoftBand $\\cdot$ ${\\geq}100\\text{k}$: Strict",
        "#ECFDF5",
        C_TEAL,
        fs=6.0,
        bold=True,
    )
    _box(
        ax,
        0.493,
        0.61,
        0.228,
        0.292,
        "Capacity-Balanced Tree\n$L{=}32$ (93–99% Free-Slot Fill)\nFrozen Prototypes $\\{c_b, c_{b,\\ell}\\}$",
        "#EEF2FF",
        C_NAVY,
        fs=6.1,
        bold=True,
    )
    _box(
        ax,
        0.749,
        0.61,
        0.233,
        0.292,
        "Dynamic Growth (0 Retrain)\nDisjoint: $0.0000$ Subtree Drift\nOnline Staged: 0-Label Buffer",
        "#FFF7ED",
        C_RED,
        fs=6.0,
        bold=True,
    )

    _arrow(ax, 0.195, 0.756, 0.223, 0.756, C_BLUE)
    _arrow(ax, 0.465, 0.756, 0.493, 0.756, C_TEAL)
    _arrow(ax, 0.721, 0.756, 0.749, 0.756, C_NAVY)

    bg_bot = FancyBboxPatch(
        (0.008, 0.015),
        0.745,
        0.45,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor="#FFFDF9",
        edgecolor="#CBD5E1",
        linewidth=0.75,
    )
    ax.add_patch(bg_bot)
    ax.text(
        0.02,
        0.052,
        "Core Pure-Dense Query Plane ($O(1)$ Content-Addressed Params, Zero Cluster-ID Weights, $\\|\\Delta\\|_2 \\leq 0.85$)",
        fontsize=6.6,
        fontweight="bold",
        color=C_NAVY,
        va="center",
    )

    _box(
        ax,
        0.02,
        0.118,
        0.16,
        0.295,
        "Raw Query $q$\nTop-$K$ Query LoRA\n$H_q \\in \\mathbb{R}^{L_q \\times d},\\; q_0$",
        "#FEF2F2",
        C_RED,
        bold=True,
    )
    _box(
        ax,
        0.21,
        0.118,
        0.25,
        0.295,
        "Shared $O(1)$ Prototype-Token\nCross-Attention $f_\\theta(H_q, c_v)$\n$q_b = f_\\theta(H_q, c_b)$ (Zero IDs)",
        "#F5F3FF",
        C_PURPLE,
        bold=True,
    )
    _box(
        ax,
        0.49,
        0.118,
        0.245,
        0.295,
        "Beam Route & Leaf Re-Rank\nTop-$k_b \\rightarrow$ Top-$k_\\ell$ ($2$–$30\\%$ Docs)\n$q_{b,\\ell} = f_\\theta(H_q, c_{b,\\ell}),\\; K_\\ell q_{b,\\ell}$",
        "#ECFDF5",
        C_TEAL,
        bold=True,
    )

    _arrow(ax, 0.180, 0.265, 0.210, 0.265, C_RED)
    _arrow(ax, 0.460, 0.265, 0.490, 0.265, C_PURPLE)

    bg_ext = FancyBboxPatch(
        (0.768, 0.015),
        0.224,
        0.45,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor="#FFFBEB",
        edgecolor=C_ORANGE,
        linewidth=0.95,
        linestyle="--",
    )
    ax.add_patch(bg_ext)
    ax.text(
        0.880,
        0.432,
        "Optional Extension (Sec. 5.4)",
        fontsize=6.2,
        fontweight="bold",
        color="#B45309",
        ha="center",
        va="center",
    )
    _box(
        ax,
        0.782,
        0.092,
        0.196,
        0.292,
        "Dual-Modal SPLADE\nLeaf Scalpel (0-Param)\nResidual / Local-IDF-Lift\n+ $O(1)$ Modality Gate",
        "#FEF3C7",
        C_ORANGE,
        tc="#78350F",
        fs=6.1,
        bold=True,
        lw=0.85,
        ls="--",
    )

    _arrow(ax, 0.735, 0.242, 0.782, 0.242, C_ORANGE, lw=0.9, ls="--")

    _arrow(ax, 0.540, 0.610, 0.340, 0.415, C_NAVY, lw=0.95)
    ax.text(
        0.378,
        0.516,
        "Frozen $c_b, c_{b,\\ell}$ (Content-Addressed)",
        fontsize=6.0,
        color=C_NAVY,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.11", fc="white", ec="none", alpha=0.96),
    )
    _arrow(ax, 0.640, 0.610, 0.640, 0.415, C_TEAL, lw=0.95)
    ax.text(
        0.640,
        0.516,
        "Packed Leaf Keys $K_\\ell$",
        fontsize=6.0,
        color=C_TEAL,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.11", fc="white", ec="none", alpha=0.96),
    )

    plt.tight_layout(pad=0.08)
    fig.savefig(os.path.join(out_dir, "fig1_architecture.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_fig2_theorems(out_dir: str):
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.06), gridspec_kw={"width_ratios": [0.96, 1.08, 1.26]})

    ax = axes[0]
    dims = [8, 16, 32, 46]
    x = np.arange(len(dims))
    flat_r2 = [0.5550, 0.9975, 1.0000, 1.0000]
    part_r2 = [0.9975, 1.0000, 1.0000, 1.0000]
    flat_eff = [7.20, 15.26, 30.93, 44.04]
    part_eff = [33.18, 39.86, 42.62, 43.33]

    w = 0.35
    ax.bar(x - w / 2, flat_r2, width=w, color=C_GRAY, alpha=0.82, label="Flat Oracle R@2")
    ax.bar(x + w / 2, part_r2, width=w, color=C_TEAL, alpha=0.92, label="Part. Oracle (B=8)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"d={d}" for d in dims])
    ax.set_ylim(0.0, 1.38)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("Recall@2")
    ax.set_title("(a) Thm. 3.1 Bound: Free-Query Oracle")
    ax.grid(axis="y", alpha=0.32)
    ax.text(
        -0.32,
        1.14,
        "+44.3%p R@2 (HR 8→45)\nFree-Query $U^{(b)}$, LIMIT-small",
        fontsize=5.2,
        fontweight="bold",
        color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.14", fc="#ECFDF5", ec=C_TEAL, lw=0.5),
    )

    ax2 = ax.twinx()
    ax2.plot(x, flat_eff, "o--", color=C_RED, markersize=2.6, lw=0.95, label="Flat EffR")
    ax2.plot(x, part_eff, "s-", color=C_NAVY, markersize=2.6, lw=1.05, label="Part. Oracle EffR")
    ax2.set_ylim(0, 62)
    ax2.set_yticks([0, 15, 30, 45])
    ax2.set_ylabel("Effective Rank", color=C_NAVY)
    ax2.tick_params(axis="y", colors=C_NAVY)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(
        h1 + h2,
        l1 + l2,
        loc="lower right",
        frameon=True,
        framealpha=0.95,
        borderpad=0.16,
        handlelength=1.0,
        fontsize=4.9,
    )

    ax = axes[1]
    labels_b = ["1.4%", "5%", "10%", "25%", "100%*"]
    xs = np.arange(len(labels_b))
    r10_128 = [0.0744, 0.1022, 0.1056, 0.1111, 0.1111]
    r10_128_e = [0.0255, 0.0310, 0.0267, 0.0315, 0.0315]

    ax.errorbar(
        xs,
        r10_128,
        yerr=r10_128_e,
        fmt="s-",
        color=C_TEAL,
        lw=1.55,
        markersize=4.0,
        capsize=2.2,
        elinewidth=0.8,
        label="HT-MEM v4.2.1 (R@10)",
    )
    ax.axhline(0.0656, color=C_PURPLE, ls=":", lw=1.1, label="Poly-32 100% (.0656)")
    ax.axhline(0.0611, color=C_BLUE, ls="--", lw=0.95, label="QLoRA 111K (.0611)")
    ax.axhline(0.0578, color=C_RED, ls="-.", lw=0.95, label="QLoRA 389K (.0578)")

    ax.set_xticks(xs)
    ax.set_xticklabels(labels_b)
    ax.set_xlim(-0.28, 4.35)
    ax.set_xlabel("Leaf Coverage (*100% Unmasked)")
    ax.set_ylabel("Held-Out R@10 (3-Seed)")
    ax.set_ylim(0.032, 0.176)
    ax.set_yticks([0.04, 0.08, 0.12, 0.16])
    ax.set_title("(b) LIMIT-full d=128 (Unmasked HR=150)")
    ax.grid(axis="y", alpha=0.32)

    ax.text(
        2.15,
        0.148,
        "100% Unmasked: HR=150>128 (3/3)\nEffR 60.9 vs 19–39 | p=.004–.016",
        ha="center",
        fontsize=5.0,
        fontweight="bold",
        color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.14", fc="#EEF2FF", ec=C_NAVY, lw=0.5),
    )
    ax.legend(
        loc="lower right",
        frameon=True,
        framealpha=0.96,
        borderpad=0.15,
        handlelength=1.1,
        fontsize=4.9,
    )

    ax = axes[2]
    stages = ["T1\n(14 Seen)", "T2\n(+8 Unseen)", "T3\n(+8 Unseen)", "Macro\n(38.5k)"]
    xc = np.arange(len(stages))

    poly32 = [0.3552, 0.3433, 0.2604, 0.3196]
    twostg = [0.3342, 0.3294, 0.2500, 0.3045]
    ht_disj = [0.3021, 0.3020, 0.2024, 0.2688]
    ht_disj_e = [0.0478, 0.0111, 0.0420, 0.0279]
    ht_stg = [0.3028, 0.2904, 0.1984, 0.2639]
    sadpt = [0.3395, 0.2776, 0.1891, 0.2687]
    ql389 = [0.2969, 0.2533, 0.1815, 0.2439]
    retree = [0.2891, 0.0595, 0.0528, 0.1338]

    ax.plot(xc, poly32, "D:", color=C_PURPLE, lw=1.25, markersize=3.2, label="Poly-32 (12.3ms)")
    ax.plot(xc, twostg, "P--", color=C_MAGENTA, lw=1.15, markersize=3.4, label="2-Stg Poly (7.4ms)")
    ax.errorbar(
        xc,
        ht_disj,
        yerr=ht_disj_e,
        fmt="s-",
        color=C_NAVY,
        lw=1.6,
        markersize=3.6,
        capsize=1.8,
        elinewidth=0.7,
        label="HT-MEM Disj (2.8ms)",
    )
    ax.plot(xc, ht_stg, "^-", color=C_TEAL, lw=1.1, markersize=3.0, label="HT-MEM Stg (3.1ms)")
    ax.plot(xc, sadpt, "o-.", color=C_ORANGE, lw=1.05, markersize=2.8, label="Fair SearchAdpt")
    ax.plot(xc, ql389, "x--", color=C_GRAY, lw=0.95, markersize=3.2, label="QLoRA 389K")
    ax.plot(xc, retree, "v--", color=C_RED, lw=1.05, markersize=3.0, label="Fair Sym-ReTreever")

    ax.set_xticks(xc)
    ax.set_xticklabels(stages, fontsize=5.9)
    ax.set_ylabel("Stage 3 nDCG@10 (5-Seed)")
    ax.set_ylim(0.0, 0.625)
    ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax.set_title("(c) HERB T1→T2→T3 (Fair Baselines)")
    ax.grid(axis="y", alpha=0.32)
    ax.text(
        1.95,
        0.382,
        "HT-MEM: 4.5× faster idx vs Poly-32\n0.000 T1 subtree drift",
        fontsize=4.85,
        fontweight="bold",
        color=C_NAVY,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.13", fc="#EEF2FF", ec=C_NAVY, lw=0.5),
    )
    ax.legend(
        loc="upper center",
        ncol=2,
        frameon=True,
        framealpha=0.96,
        borderpad=0.12,
        columnspacing=0.36,
        handlelength=1.05,
        fontsize=4.55,
    )

    plt.tight_layout(pad=0.20, w_pad=0.48)
    fig.savefig(os.path.join(out_dir, "fig2_theorems.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_fig3_domains_and_symlora(out_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 1.94), gridspec_kw={"width_ratios": [1.26, 1.0]})

    ax = axes[0]
    domains = [
        "HERB 3A*\n(38.5k)",
        "MultiHop*\n(609d)",
        "LegalBench\n(18.3k)",
        "CoSQA-Uniq\n(6.7k)",
        "FiQA\n(57.6k)",
        "NFCorpus\n(3.6k)",
    ]
    xd = np.arange(len(domains))
    wd = 0.25
    m_sup = [0.1842, 0.8374, 0.6463, 0.8122, 0.4159, 0.3820]
    m_pure = [0.2247, 0.8504, 0.7000, 0.8001, 0.3114, 0.3334]
    m_dual = [0.2599, 0.8698, 0.6991, 0.7866, 0.3722, 0.3121]

    ax.bar(xd - wd, m_sup, width=wd, color=C_ORANGE, alpha=0.90, label="100% Sup-Hybrid (CSR)")
    ax.bar(xd, m_pure, width=wd, color=C_BLUE, alpha=0.92, label="HT-MEM v4.2.1 Pure-Dense")
    ax.bar(xd + wd, m_dual, width=wd, color=C_TEAL, alpha=0.94, label="HT-MEM v4.2.1 Dual")

    tags = [
        (0 + wd, 0.260, "+7.6%p\n1.55×", C_TEAL),
        (1 + wd, 0.870, "+3.2%p", C_TEAL),
        (2, 0.700, "+5.4%p\nPure", C_BLUE),
        (3, 0.812, "tie\n(p=.22)", C_NAVY),
        (4 + wd, 0.416, "-4.4%p\n2.16×", C_RED),
        (5, 0.382, "-4.9%p", C_RED),
    ]
    for tx, ty, txt, col in tags:
        ax.text(tx, ty + 0.018, txt, ha="center", va="bottom", fontsize=4.95, fontweight="bold", color=col)

    ax.set_xticks(xd)
    ax.set_xticklabels(domains, fontsize=5.7)
    ax.set_ylim(0.0, 1.12)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("nDCG@10 (All 6 Corpora)")
    ax.set_title("(a) Fair Showdown: Sup-Hybrid vs. HT-MEM v4.2.1")
    ax.grid(axis="y", alpha=0.32)
    ax.legend(
        loc="upper right",
        frameon=True,
        framealpha=0.96,
        borderpad=0.14,
        handlelength=1.0,
        fontsize=5.15,
    )

    ax = axes[1]
    suites = ["MultiHop\n(609d)", "HERB 3A\n(Unseen)", "HERB 3B\n(30-Prod)", "HippoCamp\n(Personal)", "4-Suite\nMean"]
    xs = np.arange(len(suites))
    ws = 0.195
    sym_all12 = [0.8436, 0.2537, 0.3032, 0.6584, 0.5147]
    sym_stale = [0.6995, 0.1472, 0.1807, 0.5814, 0.4022]
    ht_pure = [0.8515, 0.2236, 0.3436, 0.6212, 0.5100]
    ht_dual = [0.8707, 0.2639, 0.3454, 0.6814, 0.5403]

    ax.bar(xs - 1.5 * ws, sym_all12, width=ws, color=C_PURPLE, label="Sym-All12 (Re-Emb)")
    ax.bar(xs - 0.5 * ws, sym_stale, width=ws, color=C_RED, alpha=0.84, label="Sym-All12 (Stale)")
    ax.bar(xs + 0.5 * ws, ht_pure, width=ws, color=C_BLUE, label="v4.2.1 Pure (0s)")
    ax.bar(xs + 1.5 * ws, ht_dual, width=ws, color=C_TEAL, label="v4.2.1 Dual (0s)")

    ax.scatter([0 + 0.5 * ws], [0.8801], marker="*", s=50, color=C_NAVY, zorder=6, label="Synergy (.8801)")
    ax.annotate(
        "+4.1%p\nSynergy",
        xy=(0.14, 0.884),
        xytext=(0.76, 0.89),
        fontsize=5.1,
        fontweight="bold",
        color=C_NAVY,
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.7),
    )
    ax.annotate(
        "4/4 Dual Wins\n(0s Re-Emb)",
        xy=(4 + 1.5 * ws, 0.555),
        xytext=(1.95, 0.67),
        fontsize=5.2,
        fontweight="bold",
        color=C_TEAL,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.75, connectionstyle="arc3,rad=-0.24"),
    )

    ax.set_xticks(xs)
    ax.set_xticklabels(suites, fontsize=5.7)
    ax.set_ylim(0.0, 1.12)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("nDCG@10 (bge-small, 3-Seed)")
    ax.set_title("(b) Unified v4.2.1 vs. Full-Reindex Sym-LoRA")
    ax.grid(axis="y", alpha=0.32)
    ax.legend(
        loc="upper right",
        ncol=1,
        frameon=True,
        framealpha=0.96,
        borderpad=0.14,
        handlelength=1.0,
        fontsize=4.9,
    )

    plt.tight_layout(pad=0.20, w_pad=0.48)
    fig.savefig(os.path.join(out_dir, "fig3_domains_symlora.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_fig4_scale_and_geometry(out_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 1.88), gridspec_kw={"width_ratios": [1.10, 1.0]})

    ax = axes[0]
    labels = [
        "All-Level\ne-means (GPU)",
        "FaissLloyd\n25ep (CPU)",
        "Lloyd 25ep\n(GPU)",
        "Tiered-SoftBand\n(1M, Gini .111)",
        "v4.1 Bal.\nK-Means (CPU)",
        "v4.2 Auto/Strict\n(≥100k, .052)",
    ]
    times = [245.35, 155.27, 139.41, 46.04, 40.17, 36.37]
    colors = [C_RED, C_GRAY, C_ORANGE, "#D97706", C_BLUE, C_TEAL]
    y = np.arange(len(labels))
    ax.barh(y, times, color=colors, height=0.58)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=5.8)
    ax.invert_yaxis()
    ax.set_xlabel("1M Real MS MARCO depth=3 Build Time (s)")
    ax.set_title("(a) 1M Scaling: Why Auto Uses Strict ≥100k")
    ax.set_xlim(0, 395)
    ax.grid(axis="x", alpha=0.32)
    for yi, t in enumerate(times):
        tag = f" {t + 1e-6:.1f}s"
        if yi == 0:
            tag += " (85% in tiny leaves)"
        elif yi == 3:
            tag += " (slower than v4.1)"
        elif yi == 5:
            tag += " (6.75×, R@10 .801)"
        ax.text(
            t + 4.0,
            yi,
            tag,
            va="center",
            fontsize=5.55,
            fontweight="bold" if yi == 5 else "normal",
            color=C_TEAL if yi == 5 else ("#B45309" if yi == 3 else "#111827"),
        )

    ax = axes[1]
    modes = [
        "Naive\nAddDoc",
        "Old Online\n(No Stage)",
        "Staged Online\n(0-Label)",
        "Disjoint\nDynamic",
    ]
    xm = np.arange(len(modes))
    wm = 0.34

    t1_ndcg_diff = [0.01851, 0.01238, 0.00195, 0.00000]
    leaf_k = [1.988, 2.967, 1.459, 1.395]

    bars = ax.bar(xm - wm / 2, t1_ndcg_diff, width=wm, color=[C_RED, C_ORANGE, C_BLUE, C_TEAL], alpha=0.88, label="T1-Scoped nDCG Δ")
    ax.set_xticks(xm)
    ax.set_xticklabels(modes, fontsize=5.8)
    ax.set_ylim(0.0, 0.0265)
    ax.set_yticks([0.0, 0.005, 0.010, 0.015, 0.020])
    ax.set_ylabel("T1-Scoped nDCG Max Δ")
    ax.set_title("(b) HERB T1→T2→T3 Staging Buffer Audit")
    ax.grid(axis="y", alpha=0.32)

    ax2 = ax.twinx()
    ax2.plot(xm + wm / 2, leaf_k, "s-", color=C_NAVY, lw=1.45, markersize=4.0, label="Stage 3 Leaves (×10³)")
    ax2.set_ylim(0.0, 4.15)
    ax2.set_yticks([0, 1, 2, 3])
    ax2.set_ylabel("Stage 3 Leaves (×10³)", color=C_NAVY)
    ax2.tick_params(axis="y", colors=C_NAVY)

    ax.text(2 - wm / 2, 0.0027, ".0020\n(-6.4×)", ha="center", va="bottom", fontsize=5.0, fontweight="bold", color=C_BLUE)
    ax.text(3 - wm / 2, 0.0008, ".0000", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=C_TEAL)
    ax2.text(0 + wm / 2, 2.13, "1.99k", ha="center", va="bottom", fontsize=5.1, color=C_NAVY)
    ax2.text(1 + wm / 2, 3.10, "2.97k", ha="center", va="bottom", fontsize=5.1, color=C_NAVY)
    ax2.text(2 + wm / 2, 1.60, "1.46k\n(-51%)", ha="center", va="bottom", fontsize=5.0, fontweight="bold", color=C_NAVY)
    ax2.text(3 + wm / 2, 1.54, "1.40k", ha="center", va="bottom", fontsize=5.1, fontweight="bold", color=C_NAVY)

    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(
        [bars[0], h2[0]],
        [lb1[0], lb2[0]],
        loc="upper right",
        frameon=True,
        framealpha=0.96,
        borderpad=0.14,
        handlelength=1.05,
        fontsize=5.0,
    )

    plt.tight_layout(pad=0.20, w_pad=0.48)
    fig.savefig(os.path.join(out_dir, "fig4_scale_geometry.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_figE1_rust_serving(out_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.05), gridspec_kw={"width_ratios": [1.15, 1.0]})

    ax = axes[0]
    benches = [
        "MultiHop\nDn 1t",
        "HERB\nDn 1t",
        "FiQA\nDn 1t",
        "100k d3\nDn 1t",
        "HERB\nDual 1t",
        "HERB\nE2E 1t",
    ]
    speedups = [5.39, 3.67, 2.38, 2.35, 2.29, 1.48]
    xb = np.arange(len(benches))

    ax.bar(xb, speedups, width=0.52, color=[C_BLUE, C_BLUE, C_BLUE, C_BLUE, C_TEAL, C_PURPLE])
    ax.axhline(1.0, color=C_GRAY, ls="--", lw=0.7)
    ax.set_xticks(xb)
    ax.set_xticklabels(benches, fontsize=6.2)
    ax.set_ylim(0.0, 6.4)
    ax.set_ylabel("Single-Thread Speedup vs. Python (×)")
    ax.set_title("(a) Pure-Rust Core Speedup (100.0% Top-10 Parity)")
    ax.grid(axis="y", alpha=0.32)
    for xi, sp in enumerate(speedups):
        ax.text(xi, sp + 0.14, f"{sp:.2f}×", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#111827")

    ax = axes[1]
    runtimes = ["PyTorch MPS\n(bs=1)", "Rust CPU\n(bs=1)", "PyTorch CPU\n(bs=1)", "Rust Metal\n(bs=1)", "Rust Metal\n(bs=32)"]
    lats = [16.25, 12.08, 8.60, 4.997, 3.232]
    rcols = [C_GRAY, C_ORANGE, C_BLUE, C_TEAL, C_NAVY]
    xr = np.arange(len(runtimes))

    ax.bar(xr, lats, width=0.52, color=rcols)
    ax.set_xticks(xr)
    ax.set_xticklabels(runtimes, fontsize=6.0)
    ax.set_ylim(0.0, 19.2)
    ax.set_ylabel("Raw-Text Latency (ms/query)")
    ax.set_title("(b) E2E Raw-Text Bundle (.htmem/, |ΔnDCG|=0)")
    ax.grid(axis="y", alpha=0.32)
    for xi, lv in enumerate(lats):
        tag = f"{lv:.2f}ms"
        if xi == 3:
            tag = "5.00ms\n(3.25× MPS)"
        elif xi == 4:
            tag = "3.23ms\n(309 QPS)"
        ax.text(
            xi,
            lv + 0.35,
            tag,
            ha="center",
            va="bottom",
            fontsize=5.6,
            fontweight="bold" if xi >= 3 else "normal",
            color="#111827",
        )

    plt.tight_layout(pad=0.25, w_pad=0.55)
    fig.savefig(os.path.join(out_dir, "figE1_rust_serving.pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
    os.makedirs(out_dir, exist_ok=True)
    make_fig1_architecture(out_dir)
    make_fig2_theorems(out_dir)
    make_fig3_domains_and_symlora(out_dir)
    make_fig4_scale_and_geometry(out_dir)
    make_figE1_rust_serving(out_dir)
    print("REGENERATED_5_ICML_FIGURES")


if __name__ == "__main__":
    main()
