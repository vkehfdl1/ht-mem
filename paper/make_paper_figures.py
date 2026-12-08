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
    "axes.titlesize": 8.1,
    "axes.labelsize": 7.6,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.1,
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
C_GRAY = "#6B7280"
C_LIGHT_GRAY = "#CBD5E1"


def _box(ax, x, y, w, h, text, fc, ec, tc="#111827", fs=6.5, bold=False, lw=0.9, ls="-"):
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
    fig, ax = plt.subplots(figsize=(6.75, 2.16))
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
        "Frozen Document Plane (100% Frozen Single Vectors, 0s Re-Indexing, Disjoint Online Growth)",
        fontsize=6.9,
        fontweight="bold",
        color=C_NAVY,
        va="center",
    )

    _box(
        ax,
        0.02,
        0.61,
        0.185,
        0.292,
        "Frozen Doc Store\n$V \\in \\mathbb{S}^{N \\times d}$\n(Immutable Keys)",
        "#EFF6FF",
        C_BLUE,
        bold=True,
    )
    _box(
        ax,
        0.235,
        0.61,
        0.225,
        0.292,
        "Auto-Tiered Partitioner\n$N \\geq 4096$: BalEmeans-SoftBand\n$N < 4096$: Bal. Sph. K-Means",
        "#ECFDF5",
        C_TEAL,
        bold=True,
    )
    _box(
        ax,
        0.49,
        0.61,
        0.235,
        0.292,
        "Capacity-Balanced Tree\n$L = 32$ (93–99% Free-Slot Fill)\nFrozen Prototypes $\\{c_b, c_{b,\\ell}\\}$",
        "#EEF2FF",
        C_NAVY,
        bold=True,
    )
    _box(
        ax,
        0.755,
        0.61,
        0.225,
        0.292,
        "Disjoint Dynamic Growth\n$T_1 \\rightarrow T_2 \\rightarrow T_3$ ($B: 14 \\rightarrow 33$)\n$0.0000$ Drift on Old Branches",
        "#FFF7ED",
        C_RED,
        bold=True,
    )

    _arrow(ax, 0.205, 0.756, 0.235, 0.756, C_BLUE)
    _arrow(ax, 0.460, 0.756, 0.490, 0.756, C_TEAL)
    _arrow(ax, 0.725, 0.756, 0.755, 0.756, C_NAVY)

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
        "Core Pure-Dense Query Plane (O(1) Content-Addressed Params, Zero Cluster-ID Weights)",
        fontsize=6.8,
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
        fontsize=6.3,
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
        fs=6.2,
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
        fontsize=6.1,
        color=C_NAVY,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.11", fc="white", ec="none", alpha=0.96),
    )
    _arrow(ax, 0.640, 0.610, 0.640, 0.415, C_TEAL, lw=0.95)
    ax.text(
        0.640,
        0.516,
        "Packed Leaf Keys $K_\\ell$",
        fontsize=6.1,
        color=C_TEAL,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.11", fc="white", ec="none", alpha=0.96),
    )

    plt.tight_layout(pad=0.08)
    fig.savefig(os.path.join(out_dir, "fig1_architecture.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_fig2_theorems(out_dir: str):
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.10), gridspec_kw={"width_ratios": [0.95, 1.12, 1.23]})

    ax = axes[0]
    dims = [8, 16, 32, 46]
    x = np.arange(len(dims))
    flat_r2 = [0.5550, 0.9975, 1.0000, 1.0000]
    part_r2 = [0.9975, 1.0000, 1.0000, 1.0000]
    flat_eff = [7.20, 15.26, 30.93, 44.04]
    part_eff = [33.18, 39.86, 42.62, 43.33]

    w = 0.35
    ax.bar(x - w / 2, flat_r2, width=w, color=C_GRAY, alpha=0.82, label="Flat R@2")
    ax.bar(x + w / 2, part_r2, width=w, color=C_TEAL, alpha=0.92, label="HT-MEM R@2")
    ax.set_xticks(x)
    ax.set_xticklabels([f"d={d}" for d in dims])
    ax.set_ylim(0.0, 1.32)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("Recall@2")
    ax.set_title("(a) Thm. 3.1: LIMIT-small (46d)")
    ax.grid(axis="y", alpha=0.32)
    ax.text(
        0.02,
        1.16,
        "+44.3%p R@2 (HardR 8→45)",
        fontsize=5.7,
        fontweight="bold",
        color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.15", fc="#ECFDF5", ec=C_TEAL, lw=0.5),
    )

    ax2 = ax.twinx()
    ax2.plot(x, flat_eff, "o--", color=C_RED, markersize=2.8, lw=0.95, label="Flat EffR")
    ax2.plot(x, part_eff, "s-", color=C_NAVY, markersize=2.8, lw=1.05, label="HT-MEM EffR")
    ax2.set_ylim(0, 58)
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
        borderpad=0.18,
        handlelength=1.1,
        fontsize=5.4,
    )

    ax = axes[1]
    leaf_pcts = [1.4, 5.0, 10.0, 25.0, 50.0, 100.0]
    ndcg_384 = [0.1152, 0.1340, 0.1412, 0.1491, 0.1491, 0.1491]
    ndcg_128 = [0.0714, 0.0882, 0.0853, 0.0842, 0.0814, 0.0814]
    xs = np.arange(len(leaf_pcts))

    ax.plot(xs, ndcg_384, "o-", color=C_BLUE, lw=1.55, markersize=3.8, label="HT-MEM Pure-Dense (d=384)")
    ax.plot(xs, ndcg_128, "s-", color=C_TEAL, lw=1.55, markersize=3.6, label="HT-MEM Pure-Dense (d=128)")
    ax.axhline(0.1246, color=C_BLUE, ls="--", lw=0.95, alpha=0.85)
    ax.axhline(0.1163, color=C_ORANGE, ls=":", lw=1.1, alpha=0.95)
    ax.axhline(0.0425, color=C_TEAL, ls="--", lw=0.95, alpha=0.85)

    ax.text(5.15, 0.1265, "Q-LoRA d=384 (.125)", ha="right", va="bottom", fontsize=5.3, color=C_BLUE)
    ax.text(5.15, 0.1135, "Poly-32 d=384 (.116)", ha="right", va="top", fontsize=5.3, color="#B45309")
    ax.text(5.15, 0.0445, "100% Q-LoRA d=128 (.043)", ha="right", va="bottom", fontsize=5.3, color=C_TEAL)

    ax.set_xticks(xs)
    ax.set_xticklabels(["1.4%", "5%", "10%", "25%", "50%", "100%"])
    ax.set_xlim(-0.25, 5.25)
    ax.set_xlabel("Active Leaf Coverage (Zero SPLADE)")
    ax.set_ylabel("Held-Out nDCG@10")
    ax.set_ylim(0.025, 0.185)
    ax.set_title("(b) Thm. 3.1 & Rem. 3.2: LIMIT-full 50k")
    ax.grid(axis="y", alpha=0.32)

    ax.annotate(
        "p=.029 vs Q-LoRA\np=.002 vs Poly-32",
        xy=(3, 0.1491),
        xytext=(1.65, 0.162),
        fontsize=5.4,
        fontweight="bold",
        color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.7),
    )
    ax.annotate(
        "2.08× (p=.006)",
        xy=(1, 0.0882),
        xytext=(1.55, 0.098),
        fontsize=5.5,
        fontweight="bold",
        color=C_TEAL,
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.7),
    )
    ax.legend(
        loc="center right",
        bbox_to_anchor=(0.99, 0.25),
        frameon=True,
        framealpha=0.95,
        borderpad=0.18,
        handlelength=1.2,
        fontsize=5.3,
    )

    ax = axes[2]
    stages = ["T1\n(14 Seen)", "T2\n(+8 Unseen)", "T3\n(+8 Unseen)", "Macro\n(38.5k)"]
    xc = np.arange(len(stages))

    ht_disj = [0.3315, 0.3037, 0.2117, 0.2823]
    ht_disj_e = [0.0427, 0.0121, 0.0382, 0.0227]
    qlora = [0.2736, 0.2496, 0.1675, 0.2302]
    qlora_e = [0.0107, 0.0041, 0.0083, 0.0069]
    sadpt = [0.3435, 0.1415, 0.0897, 0.1915]
    sadpt_e = [0.0162, 0.0130, 0.0140, 0.0125]
    retree = [0.2534, 0.0168, 0.0171, 0.0958]
    retree_e = [0.0330, 0.0048, 0.0077, 0.0111]
    frozen = [0.1796, 0.1273, 0.1314, 0.1461]

    ax.errorbar(xc, ht_disj, yerr=ht_disj_e, fmt="s-", color=C_NAVY, lw=1.6, markersize=3.8, capsize=2.0, elinewidth=0.75, label="HT-MEM Disjoint (2.3%)")
    ax.errorbar(xc, qlora, yerr=qlora_e, fmt="o-", color=C_BLUE, lw=1.2, markersize=3.2, capsize=1.8, elinewidth=0.65, label="100% Query-LoRA")
    ax.errorbar(xc, sadpt, yerr=sadpt_e, fmt="^-", color=C_ORANGE, lw=1.2, markersize=3.4, capsize=1.8, elinewidth=0.65, label="Search-Adaptor (-74%)")
    ax.errorbar(xc, retree, yerr=retree_e, fmt="v--", color=C_RED, lw=1.2, markersize=3.4, capsize=1.8, elinewidth=0.65, label="ReTreever-CA (-93%)")
    ax.plot(xc, frozen, "d:", color=C_GRAY, lw=1.0, markersize=2.8, label="100% Frozen Dense")

    ax.set_xticks(xc)
    ax.set_xticklabels(stages, fontsize=6.1)
    ax.set_ylabel("Stage 3 nDCG@10 (5-Seed)")
    ax.set_ylim(0.0, 0.525)
    ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax.set_title("(c) Thm. 3.4: HERB T1→T2→T3 (0 Retrain)")
    ax.grid(axis="y", alpha=0.32)
    ax.text(
        1.78,
        0.340,
        "T1 Drift = 0.000000\n#1 Macro .2823 (p=.0001)",
        fontsize=5.3,
        fontweight="bold",
        color=C_NAVY,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.14", fc="#EEF2FF", ec=C_NAVY, lw=0.5),
    )
    ax.legend(
        loc="upper center",
        ncol=2,
        frameon=True,
        framealpha=0.96,
        borderpad=0.14,
        columnspacing=0.42,
        handlelength=1.05,
        fontsize=4.75,
    )

    plt.tight_layout(pad=0.22, w_pad=0.52)
    fig.savefig(os.path.join(out_dir, "fig2_theorems.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_fig3_domains_and_symlora(out_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 1.98), gridspec_kw={"width_ratios": [1.22, 1.0]})

    ax = axes[0]
    domains = [
        "HERB 3A*\n(38.5k, 2.3%)",
        "MultiHop*\n(609d, 30%)",
        "HERB 3B\n(38.5k, 2.3%)",
        "LegalBench\n(18.3k, 4.6%)",
        "FiQA\n(57.6k, 2.2%)",
        "CoSQA\n(20.6k, 4.2%)",
    ]
    xd = np.arange(len(domains))
    wd = 0.25
    m_fd = [0.1314, 0.6292, 0.1541, 0.4328, 0.3131, 0.4330]
    m_fh = [0.1440, 0.6812, 0.1759, 0.4364, 0.3886, 0.4442]
    m_ht = [0.2682, 0.8757, 0.3403, 0.6375, 0.4014, 0.4556]
    speed_tags = ["20.4×", "p=.0001", "v4.2", "5.2×", "17.2×", "7.1×"]

    ax.bar(xd - wd, m_fd, width=wd, color=C_LIGHT_GRAY, edgecolor="#94A3B8", lw=0.45, label="100% Frozen Dense")
    ax.bar(xd, m_fh, width=wd, color=C_ORANGE, alpha=0.88, label="100% Frozen Hybrid Full-Scan")
    ax.bar(xd + wd, m_ht, width=wd, color=C_TEAL, label="HT-MEM Dual + Scalpel (2–30%)")

    for i, (val, tag) in enumerate(zip(m_ht, speed_tags)):
        ax.text(i + wd, val + 0.018, tag, ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=C_TEAL)

    ax.set_xticks(xd)
    ax.set_xticklabels(domains, fontsize=5.9)
    ax.set_ylim(0.0, 1.08)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("nDCG@10")
    ax.set_title("(a) Extension: Dual HT-MEM vs. 100% Frozen Hybrid")
    ax.grid(axis="y", alpha=0.32)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, borderpad=0.18, handlelength=1.0, fontsize=5.6)

    ax = axes[1]
    suites = ["MultiHop\n(609d)", "HERB 3A\n(Unseen)", "HERB 3B\n(30-Prod)", "HippoCamp\n(Personal)", "4-Suite\nMean"]
    xs = np.arange(len(suites))
    ws = 0.20
    sym_top3 = [0.8395, 0.2298, 0.2658, 0.6321, 0.4918]
    sym_all12 = [0.8436, 0.2537, 0.3032, 0.6584, 0.5147]
    sym_stale = [0.6995, 0.1472, 0.1807, 0.5814, 0.4022]
    ht_o1 = [0.8450, 0.2579, 0.3710, 0.6084, 0.5206]

    ax.bar(xs - 1.5 * ws, sym_top3, width=ws, color=C_LIGHT_GRAY, edgecolor="#64748B", lw=0.45, label="Sym-Top3 (Re-Emb)")
    ax.bar(xs - 0.5 * ws, sym_all12, width=ws, color=C_PURPLE, label="Sym-All12 (Re-Emb)")
    ax.bar(xs + 0.5 * ws, sym_stale, width=ws, color=C_RED, alpha=0.84, label="Sym-All12 (Stale)")
    ax.bar(xs + 1.5 * ws, ht_o1, width=ws, color=C_BLUE, label="HT-MEM Pure-Dense (0s)")

    ax.scatter([0], [0.8784], marker="*", s=54, color=C_TEAL, zorder=6, label="Synergy: Sym+HT (.8784)")
    ax.annotate(
        "+3.9%p\nSynergy",
        xy=(0.05, 0.8784),
        xytext=(0.74, 0.855),
        fontsize=5.4,
        fontweight="bold",
        color=C_TEAL,
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.7),
    )
    ax.annotate(
        "+6.8%p",
        xy=(2 + 1.5 * ws, 0.375),
        xytext=(1.55, 0.51),
        fontsize=5.8,
        fontweight="bold",
        color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.7),
    )

    ax.set_xticks(xs)
    ax.set_xticklabels(suites, fontsize=5.9)
    ax.set_ylim(0.0, 1.08)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("nDCG@10 (Pure-Dense, bge-small)")
    ax.set_title("(b) Pure-Dense HT-MEM vs. Symmetric LoRA")
    ax.grid(axis="y", alpha=0.32)
    ax.legend(
        loc="upper right",
        ncol=1,
        frameon=True,
        framealpha=0.95,
        borderpad=0.16,
        handlelength=1.0,
        fontsize=5.2,
    )

    plt.tight_layout(pad=0.22, w_pad=0.52)
    fig.savefig(os.path.join(out_dir, "fig3_domains_symlora.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_fig4_scale_and_geometry(out_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 1.94), gridspec_kw={"width_ratios": [1.08, 1.0]})

    ax = axes[0]
    labels = [
        "All-Level\ne-means (GPU)",
        "FaissLloyd\n25ep (CPU)",
        "Lloyd 25ep\n(GPU)",
        "v4.1 Bal.\nK-Means (CPU)",
        "v4.2 Auto-\nTiered (GPU+CPU)",
    ]
    times = [245.35, 155.27, 139.41, 40.17, 36.37]
    colors = [C_RED, C_GRAY, C_ORANGE, C_BLUE, C_TEAL]
    y = np.arange(len(labels))
    ax.barh(y, times, color=colors, height=0.56)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.1)
    ax.invert_yaxis()
    ax.set_xlabel("1M Real MS MARCO depth=3 Build Time (s)")
    ax.set_title("(a) 1M Scaling: Auto-Tiered Tree Build (0 Dead Leaves)")
    ax.set_xlim(0, 385)
    ax.grid(axis="x", alpha=0.32)
    for yi, t in enumerate(times):
        tag = f" {t + 1e-6:.1f}s"
        if yi == 0:
            tag += " (85% leaves)"
        elif yi == 4:
            tag += " (6.75×, Gini .052)"
        ax.text(
            t + 4.0,
            yi,
            tag,
            va="center",
            fontsize=5.9,
            fontweight="bold" if yi == 4 else "normal",
            color=C_TEAL if yi == 4 else "#111827",
        )

    ax = axes[1]
    modes = ["Naive AddDoc\n(Fixed B=14)", "Online Dynamic\n(Unlabeled B→33)", "Disjoint Dynamic\n(Thm. 3.4 B→33)"]
    xm = np.arange(len(modes))
    wm = 0.25

    t1_drift = [0.5836, 0.5956, 0.0000]
    leaf_k = [1.988, 2.967, 1.449]
    t2_std_x10 = [0.333, 0.236, 0.121]

    ax.bar(xm - wm, t1_drift, width=wm, color=C_RED, alpha=0.86, label="T1 Leaf Drift (max |Δ|)")
    ax.bar(xm, t2_std_x10, width=wm, color=C_ORANGE, alpha=0.90, label="T2 Seed Std (×10)")
    ax.set_xticks(xm)
    ax.set_xticklabels(modes, fontsize=6.0)
    ax.set_ylim(0.0, 0.90)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_ylabel("Drift / Variance (Lower is Better)")
    ax.set_title("(b) HERB T1→T2→T3 Geometric Stability Audit")
    ax.grid(axis="y", alpha=0.32)

    ax2 = ax.twinx()
    ax2.plot(xm + wm, leaf_k, "s-", color=C_NAVY, lw=1.4, markersize=4.2, label="Stage 3 Leaves (×10³)")
    ax2.set_ylim(0.0, 4.45)
    ax2.set_yticks([0, 1, 2, 3, 4])
    ax2.set_ylabel("Total Leaves (×10³)", color=C_NAVY)
    ax2.tick_params(axis="y", colors=C_NAVY)

    ax.text(2 - wm, 0.025, "0.000", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_TEAL)
    ax.text(2, 0.145, ".012", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#92400E")
    ax2.text(0 + wm, 2.18, "1.99k\n(+37%)", ha="center", va="bottom", fontsize=5.2, color=C_NAVY)
    ax2.text(1 + wm, 3.16, "2.97k", ha="center", va="bottom", fontsize=5.3, color=C_NAVY)
    ax2.text(2 + wm, 1.66, "1.45k", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=C_NAVY)

    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(
        h1 + h2,
        lb1 + lb2,
        loc="upper center",
        ncol=2,
        frameon=True,
        framealpha=0.96,
        borderpad=0.14,
        columnspacing=0.5,
        handlelength=1.05,
        fontsize=5.0,
    )

    plt.tight_layout(pad=0.22, w_pad=0.52)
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
