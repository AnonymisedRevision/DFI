"""Figures of the paper (vector PDF + PNG previews), from results/grid/*, results/synth2.json, results/checks2.json and
results/theory_checks.json.  usage: python make_figures2.py ends synth2 checks2 paths2"""
import os, json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fsl.data import DATASETS, DS_NAMES

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.labelsize": 7.5, "legend.fontsize": 6.3,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.linewidth": 0.6, "lines.linewidth": 1.1,
                     "pdf.fonttype": 42})
C_RAW, C_Q, C_CMP = "#2b6cb0", "#dd6b20", "#2f855a"
COMP = [("synth2-cifar100", "CIFAR $\\cup_2$"), ("synth3-cifar100", "CIFAR $\\cup_3$"), ("synth2-dtd", "DTD $\\cup_2$"),
        ("synth3-dtd", "DTD $\\cup_3$"), ("synth2-gtsrb", "GTSRB $\\cup_2$"), ("synth3-gtsrb", "GTSRB $\\cup_3$"),
        ("synth2-resisc45", "RESISC $\\cup_2$"), ("synth3-resisc45", "RESISC $\\cup_3$"),
        ("cifar_super", "CIFAR superclasses"), ("omni_alpha", "Omniglot alphabets"), ("officehome", "Office-Home")]


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_synth2():
    R = json.load(open(os.path.join(ROOT, "results", "synth2.json")))
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.3))
    fig.subplots_adjust(left=0.12, right=0.98, top=0.9, bottom=0.45, wspace=0.32)
    Ks = [1, 2, 5, 10, 20, 50]
    ax = axes[0]
    for key, lab, st in (("prototype", "prototype = 2nd order, $T{=}\\infty$", dict(color="k", lw=1.4)),
                         ("first_inf", "1st order, $T{=}\\infty$", dict(color=C_RAW, ls="--")),
                         ("second_4.0", "2nd order, $T{=}4$", dict(color=C_Q)),
                         ("first_0.0", "$T{=}0$ (1-NN)", dict(color=C_CMP))):
        ax.plot(Ks, [R[f"bary_K{k}"][key] for k in Ks], marker="o", ms=2.2, label=lab, **st)
    ax.axhline(R["bary_bayes_known_means"], color="0.5", lw=0.6, ls=":")
    ax.set_xscale("log"); ax.set_xlabel("shots $K$"); ax.set_ylabel("risk [%]")
    ax.set_title("(a) barycentric classes", fontsize=7)
    ax.legend(frameon=False, fontsize=5.0, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=1)
    ax = axes[1]
    grid = [float(t) for t in R["xor_grid"]]
    xs = [0.25 if t == 0 else (128.0 if math.isinf(t) else t) for t in grid]
    cmap = plt.get_cmap("viridis")
    for i, K in enumerate((2, 5, 20, 50, 200, 1000)):
        row = [R[f"xor_K{K}"][f"first_{t if not math.isinf(t) else 'inf'}"] if False else
               R[f"xor_K{K}"]["first_" + (str(t) if not math.isinf(t) else "inf")] for t in grid]
        ax.plot(xs, row, color=cmap(i / 5), marker="o", ms=1.8, label=f"$K={K}$")
        j = int(np.argmin(row)); ax.plot(xs[j], row[j], marker="*", color=cmap(i / 5), ms=5)
    ax.axhline(R["xor_bayes"], color="0.4", lw=0.6, ls=":")
    ax.axhline(R["xor_nn_limit"], color="0.4", lw=0.6, ls="--")
    ax.set_xscale("log"); ax.set_xticks([0.25, 1, 4, 16, 128]); ax.set_xticklabels(["0", "1", "4", "16", "$\\infty$"])
    ax.set_xlabel("logic $T$"); ax.set_title("(b) compound (XOR) classes", fontsize=7)
    ax.legend(frameon=False, fontsize=5.0, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.27), columnspacing=0.8,
              handlelength=1.2)
    save(fig, "fig_synth2")


def _cells():
    from make_rev import Cells, parse_cmp, load_old_dsn
    import glob as _g
    C = Cells("main")
    Cc = Cells("compound", parse=parse_cmp) if _g.glob(os.path.join(ROOT, "results", "grid", "compound", "*.npz")) else None
    return C, Cc


def fig_ends():
    """Fig. 1: the two ends of the same family, per benchmark: possibility end (T = 0) minus valuation end (T = inf)
    as bars, calibrated logic minus valuation end as markers; DFI-I (inductive) and DFI-G (transductive), 5 shots."""
    C, Cc = _cells()
    labels = [DS_NAMES[d] for d in DATASETS] + ([c[1] for c in COMP] if Cc else [])
    n = len(DATASETS)
    y = np.arange(len(labels))[::-1].astype(float)
    y[n:] -= 0.6
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.98), sharey=True)
    for ax, (m, title) in zip(axes, [("dfi_i", "inductive: DFI-I (1-NN $-$ Euclidean NCC)"),
                                      ("dfi_g", "transductive: DFI-G ($T{=}0$ $-$ $T{=}\\infty$)")]):
        for off, st, col, lab in ((0.18, "raw", C_RAW, "raw features"), (-0.18, "quot", C_Q, "quotient features")):
            e, c = [], []
            for ds in DATASETS:
                ks = [k for k in C.key if k[1] == ds and k[3] == 5 and k[4] == st and k[5] == 0 and k[2] == 5]
                e.append(C.diff(ks, m, "zero", m, "inf")); c.append(C.diff(ks, m, "cal", m, "inf"))
            ax.barh(y[:n] + off, e, height=0.34, color=col, label=lab)
            ax.plot(c, y[:n] + off, "D", ms=2.6, mfc="white", mec="k", mew=0.6, lw=0)
        if Cc:
            e, c = [], []
            for pr, _ in COMP:
                ks = [k for k in Cc.key if k[1] == pr and k[2] == 5]
                e.append(Cc.diff(ks, m, "zero", m, "inf")); c.append(Cc.diff(ks, m, "cal", m, "inf"))
            ax.barh(y[n:], e, height=0.5, color=C_CMP, label="compound concepts")
            ax.plot(c, y[n:], "D", ms=2.6, mfc="white", mec="k", mew=0.6, lw=0, label="calibrated logic")
        ax.axvline(0, color="k", lw=0.6)
        ax.axhline((y[n - 1] + y[n]) / 2 if Cc else y[-1] - 0.5, color="0.6", lw=0.5, ls=":")
        ax.set_title(title, fontsize=7.5)
        ax.set_xlabel("accuracy relative to the valuation end $T{=}\\infty$ [pts]")
        ax.grid(axis="x", lw=0.3, alpha=0.5)
    axes[0].set_yticks(y); axes[0].set_yticklabels(labels)
    h, l = axes[1].get_legend_handles_labels()
    lg = axes[1].legend(h, l, loc="upper right", ncol=1, frameon=True, framealpha=1.0, borderpad=0.4)
    lg.get_frame().set_linewidth(0.4); lg.get_frame().set_edgecolor("0.7")
    fig.subplots_adjust(left=0.15, right=0.99, top=0.925, bottom=0.141, wspace=0.06)
    save(fig, "fig_ends")


def fig_checks2():
    """(a) decision changes per query vs the sharp bound; (b) DFI-G step norms; (c) N_eff/K vs components per class."""
    import glob as _g
    ch = json.load(open(os.path.join(ROOT, "results", "checks2.json"))) if os.path.exists(
        os.path.join(ROOT, "results", "checks2.json")) else {}
    tc = json.load(open(os.path.join(ROOT, "results", "theory_checks.json")))
    dss = ["cifar100", "dtd", "eurosat", "gtsrb", "omniglot", "resisc45"]
    cols = ["#2b6cb0", "#dd6b20", "#38a169", "#e53e3e", "#805ad5", "#8b5e3c"]
    # supplementary figure: DFI-G step norms
    figc, axc = plt.subplots(1, 1, figsize=(3.3, 1.9))
    for i, ds in enumerate(dss):
        st = tc.get(f"converge_{ds}", {}).get("steps")
        if st:
            axc.semilogy(np.arange(1, len(st) + 1), st, color=cols[i], lw=0.9, label=DS_NAMES[ds])
    axc.set_xlabel("iteration $t$"); axc.set_ylabel("$\\|\\mu_{t+1}-\\mu_t\\|$")
    axc.legend(frameon=False, fontsize=5, ncol=2)
    figc.tight_layout()
    save(figc, "fig_converge")
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.85))
    ax = axes[0]
    for i, ds in enumerate(dss):
        r = ch.get(f"switches2_{ds}")
        if r is None:
            continue
        hb = np.array(r["pair_ties_hist"], float)
        ax.bar(np.arange(len(hb)) + (i - 2.5) * 0.13, hb / hb.sum(), width=0.13, color=cols[i], label=DS_NAMES[ds])
    ax.set_xlabel("ties per class pair")
    ax.set_ylabel("fraction of pairs"); ax.set_title("(a) sharp finite path", fontsize=7)
    ax.legend(frameon=False, fontsize=4.5, ncol=1)
    ax = axes[1]
    C, Cc = _cells()
    base4 = ["cifar100", "dtd", "gtsrb", "resisc45"]
    for m, col, lab in (("dfi_i", "#2b6cb0", "DFI-I"), ("dfi_l", "#805ad5", "DFI-L"), ("dfi_g", "#dd6b20", "DFI-G"),
                        ("dfi_d", "#38a169", "DFI-D")):
        ys = []
        ks = [k for k in C.key if k[1] in base4 and k[0] in ("dinov2", "clip") and k[3] == 5 and k[4] == "raw" and k[5] == 0]
        ys.append(np.nanmean([C.neff(k, m) for k in ks]))
        for B in (2, 3):
            ks = [k for k in (Cc.key if Cc else []) if k[1].startswith(f"synth{B}") and k[2] == 5]
            ys.append(np.nanmean([Cc.neff(k, m) for k in ks]) if ks else np.nan)
        ax.plot([1, 2, 3], ys, marker="o", ms=2.5, color=col, label=lab)
    ax.set_xticks([1, 2, 3]); ax.set_xlabel("components per class $B$"); ax.set_ylabel("$N_{\\mathrm{eff}}/K$")
    ax.set_title("(b) calibrated logic", fontsize=7)
    ax.legend(frameon=False, fontsize=4.5)
    fig.tight_layout(w_pad=0.5)
    save(fig, "fig_checks2")


def fig_paths2():
    """Accuracy along the logic on base (dashed) and novel (solid) episodes, DINOv2, 5 shots, raw; stars: selected."""
    from analyse_grid import grid_means
    G = grid_means("main")
    from make_rev import Cells
    C = Cells("main")
    dss = ["cifar100", "dtd", "eurosat", "gtsrb", "omniglot", "resisc45"]
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 3.3))
    for ax, ds in zip(axes.flat, dss):
        tag = f"dinov2_{ds}_N5K5_raw_s0"
        if tag not in G:
            continue
        for m, col, lab in (("dfi_i", "#2b6cb0", "DFI-I"), ("dfi_g", "#dd6b20", "DFI-G")):
            bc, ev, g = G[tag][m]
            idx = [i for i, kw in enumerate(g) if m == "dfi_i" or kw.get("tau") == 0.05]
            Ts = [g[i]["T"] for i in idx]
            xs = [3.0 if math.isinf(t) else (0.002 if t == 0 else t) for t in Ts]
            o = np.argsort(xs)
            xs = np.array(xs)[o]; b = 100 * bc[idx][o]; e = 100 * ev[idx][o]
            ax.plot(xs, e, color=col, marker="o", ms=1.8, label=f"{lab}, novel")
            ax.plot(xs, b, color=col, ls="--", lw=0.8, label=f"{lab}, base")
            kw = C.kw(("dinov2", ds, 5, 5, "raw", 0), m)
            if kw is not None and (m == "dfi_i" or kw.get("tau") == 0.05):
                t = kw["T"]; x = 3.0 if math.isinf(t) else (0.002 if t == 0 else t)
                j = int(np.argmin(np.abs(np.log(xs) - np.log(x))))
                ax.plot(xs[j], e[j], marker="*", color=col, ms=6, mec="k", mew=0.4)
        ax.set_xscale("log"); ax.set_xticks([0.002, 0.01, 0.1, 3.0]); ax.set_xticklabels(["0", "0.01", "0.1", "$\\infty$"])
        ax.set_title(DS_NAMES[ds], fontsize=7); ax.grid(lw=0.3, alpha=0.5)
    axes[1, 0].set_xlabel("logic $T$"); axes[1, 1].set_xlabel("logic $T$"); axes[1, 2].set_xlabel("logic $T$")
    axes[0, 0].set_ylabel("accuracy [%]"); axes[1, 0].set_ylabel("accuracy [%]")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "fig_paths2")


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["synth2"]
    for w in which:
        globals()["fig_" + w]()
