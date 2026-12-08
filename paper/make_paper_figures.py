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
    "axes.titlesize": 8.2,
    "axes.labelsize": 7.8,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.4,
    "axes.linewidth": 0.7,
    "grid.linewidth": 0.45,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_NAVY = "#1B365D"
C_BLUE = "#2E6F9E"
C_TEAL = "#1F8A70"
C_RED = "#C0392B"
C_ORANGE = "#D97706"
C_PURPLE = "#6D4C9E"
C_GRAY = "#6B7280"


def _box(ax, x, y, w, h, text, fc, ec, tc="#111827", fs=6.8, bold=False, lw=0.9):
    rect = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.014,rounding_size=0.02",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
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
        linespacing=1.16,
    )


def _arrow(ax, x1, y1, x2, y2, color="#374151", lw=0.95, rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=3.8,head_width=2.1",
        color=color,
        linewidth=lw,
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(arr)


def make_fig1_architecture(out_dir: str):
    fig, ax = plt.subplots(figsize=(6.75, 2.15))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    bg_top = FancyBboxPatch((0.008, 0.56), 0.984, 0.42, boxstyle="round,pad=0.01,rounding_size=0.015",
                            facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.7, linestyle="--")
    ax.add_patch(bg_top)
    ax.text(0.02, 0.945, "Offline Index Plane (100% Frozen Single-Vector Docs, 0s Re-Indexing on Adaptation)",
            fontsize=7.0, fontweight="bold", color=C_NAVY, va="center")

    _box(ax, 0.02, 0.61, 0.175, 0.275, "Frozen Doc Store\n$V \\in \\mathbb{S}^{N \\times d}$\n(+ Optional SPLADE CSR)", "#EFF6FF", C_BLUE, bold=True)
    _box(ax, 0.23, 0.61, 0.225, 0.275, "Auto-Tiered Partitioner\n$N \\geq 4096$: BalEmeans-SoftBand\n$N < 4096$: Bal. Sph. K-Means", "#ECFDF5", C_TEAL, bold=True)
    _box(ax, 0.49, 0.61, 0.235, 0.275, "Balanced Packed Tree\n$L = 32$ (93–99% Fill, Free-Slot)\nFrozen Prototypes $\\{c_b, c_{b,\\ell}\\}$", "#EEF2FF", C_NAVY, bold=True)
    _box(ax, 0.76, 0.61, 0.215, 0.275, "Single-Tree Dual Leaves\nFrozen Dense Keys $K_\\ell$\n+ Zero-Param SPLADE Scalpel", "#FEF3C7", C_ORANGE, bold=True)

    _arrow(ax, 0.195, 0.748, 0.23, 0.748, C_BLUE)
    _arrow(ax, 0.455, 0.748, 0.49, 0.748, C_TEAL)
    _arrow(ax, 0.725, 0.748, 0.76, 0.748, C_NAVY)

    bg_bot = FancyBboxPatch((0.008, 0.02), 0.984, 0.45, boxstyle="round,pad=0.01,rounding_size=0.015",
                            facecolor="#FFFDF9", edgecolor="#E2E8F0", linewidth=0.7)
    ax.add_patch(bg_bot)
    ax.text(0.02, 0.055, "Online Query Plane (Pure O(1) Content-Addressed Params, Zero Cluster-ID Weights, 2–30% Active Docs)",
            fontsize=7.0, fontweight="bold", color=C_RED, va="center")

    _box(ax, 0.02, 0.125, 0.155, 0.295, "Raw Query $q$\nTop-$K$ LoRA Encoder\n$H_q \\in \\mathbb{R}^{L_q \\times d},\\; q_0$", "#FEF2F2", C_RED, bold=True)
    _box(ax, 0.21, 0.125, 0.255, 0.295, "Shared $O(1)$ Prototype-Token\nCross-Attention $f_\\theta(H_q, c_v)$\n$q_b = q_0 + \\Delta_\\theta(H_q, c_b)$", "#F5F3FF", C_PURPLE, bold=True)
    _box(ax, 0.50, 0.125, 0.225, 0.295, "Beam Route + Leaf Refine\nTop-$k_b$ Branches $\\to$ Top-$k_\\ell$ Leaves\n$q_{b,\\ell} = f_\\theta(H_q, c_{b,\\ell})$", "#EFF6FF", C_BLUE, bold=True)
    _box(ax, 0.76, 0.125, 0.215, 0.295, "Dual-Modal Leaf Scoring\n$(1 - \\alpha_s)\\,z(K_\\ell q_{b,\\ell}) + \\alpha_s\\,z(S_\\ell)$\nTop-$k$ Docs ($O(\\log N)$)", "#ECFDF5", C_TEAL, bold=True)

    _arrow(ax, 0.175, 0.272, 0.21, 0.272, C_RED)
    _arrow(ax, 0.465, 0.272, 0.50, 0.272, C_PURPLE)
    _arrow(ax, 0.725, 0.272, 0.76, 0.272, C_BLUE)

    _arrow(ax, 0.56, 0.61, 0.36, 0.42, C_NAVY, lw=0.9)
    ax.text(0.455, 0.515, "Frozen $c_b, c_{b,\\ell}$ (Content-Addressed)", fontsize=6.4, color=C_NAVY, ha="center",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.95))
    _arrow(ax, 0.868, 0.61, 0.868, 0.42, C_ORANGE, lw=0.9)
    ax.text(0.868, 0.515, "Packed Leaf Slice", fontsize=6.4, color=C_ORANGE, ha="center",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.95))

    plt.tight_layout(pad=0.1)
    fig.savefig(os.path.join(out_dir, "fig1_architecture.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_fig2_theorems(out_dir: str):
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.10), gridspec_kw={"width_ratios": [1.0, 0.98, 1.32]})

    ax = axes[0]
    dims = [8, 16, 32, 46]
    x = np.arange(len(dims))
    flat_r2 = [0.5550, 0.9975, 1.0000, 1.0000]
    part_r2 = [0.9975, 1.0000, 1.0000, 1.0000]
    flat_eff = [7.20, 15.26, 30.93, 44.04]
    part_eff = [33.18, 39.86, 42.62, 43.33]

    w = 0.34
    ax.bar(x - w / 2, flat_r2, width=w, color=C_GRAY, alpha=0.85, label="Flat R@2")
    ax.bar(x + w / 2, part_r2, width=w, color=C_TEAL, alpha=0.9, label="HT-MEM R@2")
    ax.set_xticks(x)
    ax.set_xticklabels([f"d={d}" for d in dims])
    ax.set_ylim(0.0, 1.28)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("Recall@2")
    ax.set_title("(a) Thm 1: LIMIT-small (46d)")
    ax.grid(axis="y", alpha=0.35)
    ax.text(0.02, 1.15, "+44.3%p R@2 (HardR: 8→45)", fontsize=6.0, fontweight="bold", color=C_TEAL,
            bbox=dict(boxstyle="round,pad=0.16", fc="#ECFDF5", ec=C_TEAL, lw=0.5))

    ax2 = ax.twinx()
    ax2.plot(x, flat_eff, "o--", color=C_RED, markersize=3.0, lw=1.0, label="Flat EffR")
    ax2.plot(x, part_eff, "s-", color=C_NAVY, markersize=3.0, lw=1.1, label="HT-MEM EffR")
    ax2.set_ylim(0, 56)
    ax2.set_yticks([0, 15, 30, 45])
    ax2.set_ylabel("Effective Rank", color=C_NAVY)
    ax2.tick_params(axis="y", colors=C_NAVY)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", frameon=True, framealpha=0.95, borderpad=0.2, handlelength=1.2, fontsize=5.8)

    ax = axes[1]
    dims_f = [16, 32, 64, 128]
    xf = np.arange(len(dims_f))
    r2_q = [0.0000, 0.0000, 0.0000, 0.0167]
    r2_p = [0.0000, 0.0033, 0.0033, 0.0167]
    r2_h = [0.0000, 0.0033, 0.0400, 0.0733]
    wf = 0.25
    ax.bar(xf - wf, r2_q, width=wf, color=C_GRAY, label="100% Q-LoRA")
    ax.bar(xf, r2_p, width=wf, color=C_ORANGE, label="100% Poly-m16")
    ax.bar(xf + wf, r2_h, width=wf, color=C_BLUE, label="HT-MEM (2%)")
    ax.set_xticks(xf)
    ax.set_xticklabels([f"d={d}" for d in dims_f])
    ax.set_ylim(0.0, 0.095)
    ax.set_ylabel("Held-Out Recall@2")
    ax.set_title("(b) Thm 1: LIMIT-full (HardR=150)")
    ax.grid(axis="y", alpha=0.35)
    ax.text(2 + wf, 0.043, "15×", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=C_BLUE)
    ax.text(3 + wf, 0.076, "4.4×", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=C_BLUE)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, borderpad=0.22, handlelength=1.1, fontsize=6.0)

    ax = axes[2]
    methods = ["ReTr-7", "S-Adpt", "Froz.", "Q-LoRA", "Poly32", "HT-Dn", "HT-Du", "v4.2"]
    val_s = [0.3245, 0.4065, 0.1527, 0.2938, 0.3841, 0.3622, 0.3475, np.nan]
    test_s = [0.0073, 0.0559, 0.1314, 0.1615, 0.2306, 0.2142, 0.2360, 0.2804]
    test_err = [0.0040, 0.0014, 0.0, 0.0104, 0.0134, 0.0113, 0.0171, 0.0]
    xm = np.arange(len(methods))
    wm = 0.36
    ax.bar(xm[:-1] - wm / 2, val_s[:-1], width=wm, color="#CBD5E1", edgecolor="#94A3B8", lw=0.5, label="Seen Val (22p)")
    bar_colors = [C_RED, C_RED, C_GRAY, C_GRAY, C_ORANGE, C_BLUE, C_TEAL, C_NAVY]
    ax.bar(xm + wm / 2, test_s, width=wm, yerr=test_err, capsize=1.6, error_kw={"lw": 0.7},
           color=bar_colors, label="Unseen Test (8p)")
    ax.set_xticks(xm)
    ax.set_xticklabels(methods, fontsize=6.2, rotation=22, ha="right")
    ax.set_ylim(0.0, 0.46)
    ax.set_ylabel("nDCG@10")
    ax.set_title("(c) Thm 2: HERB 3A (0% Unseen, 5-Seed)")
    ax.grid(axis="y", alpha=0.35)
    ax.text(0 + wm / 2, 0.025, "-98%", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_RED)
    ax.text(1 + wm / 2, 0.072, "-86%", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_RED)
    ax.text(7 + wm / 2, 0.288, ".280", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=C_NAVY)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, borderpad=0.2, handlelength=1.1, fontsize=6.0)

    plt.tight_layout(pad=0.25, w_pad=0.55)
    fig.savefig(os.path.join(out_dir, "fig2_theorems.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_fig3_domains_and_symlora(out_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.02), gridspec_kw={"width_ratios": [1.15, 1.0]})

    ax = axes[0]
    domains = ["LegalBench\n(18.3k, 4.6%)", "FiQA\n(57.6k, 2.2%)", "CoSQA\n(20.6k, 4.2%)", "HERB 3B\n(38.5k, 2.3%)", "MultiHop\n(609d, 31%)"]
    xd = np.arange(len(domains))
    wd = 0.20
    m_fd = [0.4328, 0.3131, 0.4330, 0.1541, 0.6994]
    m_fh = [0.4364, 0.3886, 0.4442, 0.1761, 0.7209]
    m_ql = [0.6162, 0.3519, 0.4607, 0.2606, 0.8373]
    m_ht = [0.6375, 0.4014, 0.4556, 0.3403, 0.8806]

    ax.bar(xd - 1.5 * wd, m_fd, width=wd, color="#9CA3AF", label="Frozen Dense 100%")
    ax.bar(xd - 0.5 * wd, m_fh, width=wd, color="#CBD5E1", edgecolor="#64748B", lw=0.5, label="Frozen Hybrid 100%")
    ax.bar(xd + 0.5 * wd, m_ql, width=wd, color=C_ORANGE, label="Query-LoRA 100%")
    ax.bar(xd + 1.5 * wd, m_ht, width=wd, color=C_TEAL, label="HT-MEM Dual (2–31%)")
    ax.set_xticks(xd)
    ax.set_xticklabels(domains, fontsize=6.2)
    ax.set_ylim(0.0, 0.98)
    ax.set_ylabel("nDCG@10")
    ax.set_title("(a) Specialist & Enterprise Benchmarks")
    ax.grid(axis="y", alpha=0.35)
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.95, borderpad=0.2, handlelength=1.0, columnspacing=0.5)

    ax = axes[1]
    suites = ["MultiHop\n(bge)", "HERB 3A\n(Unseen)", "HERB 3B\n(30-Prod)", "HippoCamp\n(Personal)", "4-Suite\nMean"]
    xs = np.arange(len(suites))
    ws = 0.20
    q_lora = [0.8046, 0.1572, 0.2676, 0.6152, 0.4611]
    sym_all12 = [0.8436, 0.2537, 0.3032, 0.6584, 0.5147]
    sym_stale = [0.6995, 0.1472, 0.1807, 0.5814, 0.4022]
    ht_o1 = [0.8450, 0.2579, 0.3710, 0.6084, 0.5206]

    ax.bar(xs - 1.5 * ws, q_lora, width=ws, color="#9CA3AF", label="Q-LoRA 100%")
    ax.bar(xs - 0.5 * ws, sym_all12, width=ws, color=C_PURPLE, label="Sym-All12 (Re-Emb)")
    ax.bar(xs + 0.5 * ws, sym_stale, width=ws, color=C_RED, alpha=0.82, label="Sym-All12 (Stale)")
    ax.bar(xs + 1.5 * ws, ht_o1, width=ws, color=C_BLUE, label="HT-MEM (0s Re-Emb)")
    ax.set_xticks(xs)
    ax.set_xticklabels(suites, fontsize=6.2)
    ax.set_ylim(0.0, 0.98)
    ax.set_ylabel("nDCG@10 (bge-small)")
    ax.set_title("(b) vs. Symmetric Full-Reindex LoRA")
    ax.grid(axis="y", alpha=0.35)
    ax.annotate("+6.8%p", xy=(2 + 1.5 * ws, 0.375), xytext=(1.65, 0.52), fontsize=6.1, fontweight="bold", color=C_BLUE,
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.7))
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.95, borderpad=0.2, handlelength=0.95, columnspacing=0.45)

    plt.tight_layout(pad=0.25, w_pad=0.55)
    fig.savefig(os.path.join(out_dir, "fig3_domains_symlora.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_fig4_scale_and_rust(out_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 1.96), gridspec_kw={"width_ratios": [1.05, 1.0]})

    ax = axes[0]
    labels = ["All-Level\ne-means (GPU)", "FaissLloyd\n25ep (CPU)", "Lloyd\n25ep (GPU)", "v4.1 Bal.\nK-Means", "v4.2 Auto-\nTiered"]
    times = [245.35, 155.27, 139.41, 40.17, 36.37]
    colors = [C_RED, C_GRAY, C_ORANGE, C_BLUE, C_TEAL]
    y = np.arange(len(labels))
    ax.barh(y, times, color=colors, height=0.56)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.3)
    ax.invert_yaxis()
    ax.set_xlabel("1M MS MARCO depth=3 Build Time (s)")
    ax.set_title("(a) 1M Real Passages Tree Build (Gini 0.052)")
    ax.set_xlim(0, 300)
    ax.grid(axis="x", alpha=0.35)
    for yi, t in enumerate(times):
        tag = f" {t:.1f}s" + (" (6.75×)" if yi == 4 else "")
        ax.text(t + 3.0, yi, tag, va="center", fontsize=6.3, fontweight="bold" if yi == 4 else "normal",
                color=C_TEAL if yi == 4 else "#111827")

    ax = axes[1]
    benches = ["MultiHop\nDn 1t", "HERB\nDn 1t", "FiQA\nDn 1t", "100k d3\nDn 1t", "HERB\nDual 1t", "HERB\nE2E 1t", "E2E Text\nMetal"]
    py_ms = [0.096, 0.178, 0.172, 0.226, 0.739, 1.369, 16.25]
    rs_ms = [0.018, 0.049, 0.072, 0.096, 0.322, 0.924, 4.997]
    speedups = [p / r for p, r in zip(py_ms, rs_ms)]
    xb = np.arange(len(benches))
    ax.bar(xb, speedups, width=0.54, color=[C_BLUE, C_BLUE, C_BLUE, C_BLUE, C_TEAL, C_PURPLE, C_NAVY])
    ax.axhline(1.0, color=C_GRAY, linestyle="--", lw=0.7)
    ax.set_xticks(xb)
    ax.set_xticklabels(benches, fontsize=6.0)
    ax.set_ylim(0.0, 6.4)
    ax.set_ylabel("Speedup vs. Python (×)")
    ax.set_title("(b) Pure-Rust v4.2 Speedup (100% Top-10 Parity)")
    ax.grid(axis="y", alpha=0.35)
    for xi, sp in enumerate(speedups):
        ax.text(xi, sp + 0.12, f"{sp:.2f}×", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#111827")

    plt.tight_layout(pad=0.25, w_pad=0.55)
    fig.savefig(os.path.join(out_dir, "fig4_scale_rust.pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
    os.makedirs(out_dir, exist_ok=True)
    make_fig1_architecture(out_dir)
    make_fig2_theorems(out_dir)
    make_fig3_domains_and_symlora(out_dir)
    make_fig4_scale_and_rust(out_dir)
    print("REGENERATED_4_ICML_FIGURES")


if __name__ == "__main__":
    main()
