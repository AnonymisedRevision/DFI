"""Tables and number macros of the paper, from the full-grid logs (results/grid/*).

Writes paper/tab_*.tex (tables), paper/numbers_rev.tex (letter-only macros: every number quoted in the text) and
results/rev.json (all summary quantities).
"""
import os, json, math, glob, sys
import numpy as np
from scipy import stats
from analyse_grid import summarise, grid_means, parse_main, wilcoxon_sign, ci95, INF
from fsl.data import DATASETS, DS_NAMES, BB_NAMES

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PAPER = os.path.join(ROOT, "paper_assets")
BBS = ["dinov2", "clip", "dino", "vitsup", "rn50"]
NAMES = {"ncc": "NCC (cos)", "ncc_euc": "NCC (Eucl.)", "nn1": "1-NN", "logreg": "LR", "dsn": "DSN", "imp": "IMP",
         "knn": "$k$-NN", "fknn": "F$k$NN", "frnn": "FRNN", "parzen": "Parzen", "dfi_i": "\\textbf{DFI-I}",
         "maslov_n": "self-norm.", "owa2": "OWA", "boltz2": "Boltzmann", "dfi_l": "\\textbf{DFI-L}",
         "softkm": "Soft-km", "ptmap": "PT-MAP", "lp": "LP", "bdcspn": "BD-CSPN", "laplacianshot": "LapShot",
         "tim": "TIM-GD", "dfi_p": "DFI-P", "dfi_g": "\\textbf{DFI-G}", "dfi_d": "\\textbf{DFI-D}",
         "atim": "$\\alpha$-TIM", "paddle": "PADDLE", "dfi_gf": "DFI-G free", "dfi_gm": "\\textbf{DFI-G Dir.}"}
PLAIN = {k: v.replace("\\textbf{", "").replace("}", "").replace("$", "").replace("\\alpha", "alpha")
         for k, v in NAMES.items()}
IND_BASE = ["ncc", "ncc_euc", "nn1", "logreg", "dsn", "imp", "knn", "fknn", "frnn", "parzen"]
TRA_BASE = ["softkm", "ptmap", "lp", "bdcspn", "laplacianshot", "tim"]
PAIRS = [("dfi_i", "ncc_euc"), ("dfi_l", "logreg"), ("dfi_g", "ptmap"), ("dfi_d", "tim")]
HEADS = {"dfi_i": "DFI-I", "dfi_l": "DFI-L", "dfi_g": "DFI-G", "dfi_d": "DFI-D", "dfi_p": "DFI-P"}
COMP = [("synth2-cifar100", "CIFAR-100 $\\cup_2$"), ("synth3-cifar100", "CIFAR-100 $\\cup_3$"),
        ("synth2-dtd", "DTD $\\cup_2$"), ("synth3-dtd", "DTD $\\cup_3$"), ("synth2-gtsrb", "GTSRB $\\cup_2$"),
        ("synth3-gtsrb", "GTSRB $\\cup_3$"), ("synth2-resisc45", "RESISC45 $\\cup_2$"),
        ("synth3-resisc45", "RESISC45 $\\cup_3$"), ("cifar_super", "CIFAR-100 superclasses"),
        ("omni_alpha", "Omniglot alphabets"), ("officehome", "Office-Home")]
M = {}          # LaTeX macros (letters only)
BB_SHORT = {"dinov2": "DINOv2", "clip": "CLIP", "dino": "DINO", "vitsup": "the supervised ViT", "rn50": "ResNet-50"}
WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}
R = {}          # machine-readable summary


def wrt(name, txt):
    open(os.path.join(PAPER, name), "w", encoding="utf-8").write(txt)


def fit(tab, width="\\textwidth"):
    return "\\begin{adjustbox}{max width=" + width + "}\n" + tab + "\n\\end{adjustbox}"


def fmt(v, d=1):
    return "--" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


def sg(v, d=2):
    return "--" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:+.{d}f}"


def bold_row(vals, d=1, best=None):
    r = np.round(vals, d)
    b = np.nanmax(r) if best is None else best
    return [("\\textbf{" + fmt(v, d) + "}") if (not np.isnan(v) and round(v, d) == b) else fmt(v, d) for v in vals]


def load_old_dsn():
    out = {}
    for f in glob.glob(os.path.join(ROOT, "results", "raw", "main", "*.npz")):
        p = os.path.basename(f)[:-4].split("_")
        if len(p) != 4:
            continue
        z = np.load(f)
        if "dsn" in z.files:
            out[f"{p[0]}_{p[1]}_N5{p[2]}_{p[3]}_s0"] = z["dsn"]
    return out


def parse_cmp(tag):
    p = os.path.basename(tag)
    bb, rest = p.split("_", 1)
    pr, K = rest.rsplit("_K", 1)
    return bb, pr, int(K)


def parse_imb(tag):
    bb, ds, K = os.path.basename(tag).split("_")
    return bb, ds, int(K[1:])


class Cells:
    """Per-cell results of one grid mode: rule-selected accuracies and full grid means."""

    def __init__(self, mode, parse=parse_main, extra=None, **kw):
        self.S = summarise(mode, **kw)
        self.G = grid_means(mode, ev=kw.get("ev", "ev"), cal=kw.get("cal", "cal"))
        self.key = {parse(tag): tag for tag in self.S}
        if extra:
            for tag, arr in extra.items():
                if tag in self.S:
                    self.S[tag]["dsn"] = {"cal": {"acc": arr, "kw": {}, "neff": float("nan"), "idx": 0}}

    def ep(self, k, m, rule="cal"):
        d = self.S[self.key[k]].get(m, {})
        return d[rule]["acc"] if rule in d else None

    def acc(self, k, m, rule="cal"):
        e = self.ep(k, m, rule)
        return np.nan if e is None else 100 * float(np.mean(e))

    def neff(self, k, m, rule="cal"):
        d = self.S[self.key[k]].get(m, {})
        return d[rule]["neff"] if rule in d else np.nan

    def kw(self, k, m, rule="cal"):
        d = self.S[self.key[k]].get(m, {})
        return d[rule]["kw"] if rule in d else None

    def avg(self, ks, m, rule="cal"):
        v = [self.acc(k, m, rule) for k in ks]
        return float(np.nanmean(v)) if v and not all(np.isnan(v)) else np.nan

    def fixed(self, ks, m):
        """Accuracy of the single grid point that is best on average over the cells ks (across-cell oracle)."""
        arr = np.stack([self.G[self.key[k]][m][1] for k in ks if m in self.G[self.key[k]]])
        i = int(np.argmax(arr.mean(0)))
        return 100 * float(arr[:, i].mean()), self.G[self.key[ks[0]]][m][2][i]

    def wl(self, ks, a, ra, b, rb):
        s = [wilcoxon_sign(self.ep(k, a, ra), self.ep(k, b, rb)) for k in ks
             if self.ep(k, a, ra) is not None and self.ep(k, b, rb) is not None]
        return sum(x > 0 for x in s), sum(x < 0 for x in s), len(s)

    def diff(self, ks, a, ra, b, rb):
        v = [self.acc(k, a, ra) - self.acc(k, b, rb) for k in ks]
        v = [x for x in v if not np.isnan(x)]
        return float(np.mean(v)) if v else np.nan


def best_of(C, ks, ms, rule="cal"):
    av = {m: C.avg(ks, m, rule) for m in ms}
    av = {m: v for m, v in av.items() if not np.isnan(v)}
    m = max(av, key=av.get)
    return m, av[m]


def main_keys(C, K=5, st="raw", N=5, seed=0, bbs=None):
    return [k for k in C.key if k[3] == K and k[4] == st and k[5] == seed and k[2] == N and (bbs is None or k[0] in bbs)]


# ---------------------------------------------------------------------------------------------- tables
def decomp_row(C, ks, h, b, tag, label):
    base = C.avg(ks, b)
    dpar = C.diff(ks, h, "inf", b, "cal"); wpar = C.wl(ks, h, "inf", b, "cal")
    dcal = C.diff(ks, h, "cal", h, "inf"); wcal = C.wl(ks, h, "cal", h, "inf")
    dsaf = C.diff(ks, h, "safe", h, "inf"); wsaf = C.wl(ks, h, "safe", h, "inf")
    fx, fkw = C.fixed(ks, h)
    dfix = fx - C.avg(ks, h, "inf")
    dora = C.diff(ks, h, "oracle", h, "inf")
    ne = float(np.nanmean([C.neff(k, h, "cal") for k in ks]))
    R[f"decomp_{h}_{tag}"] = dict(base=base, dpar=dpar, wpar=wpar, dcal=dcal, wcal=wcal, dsaf=dsaf, wsaf=wsaf,
                                  dfix=dfix, fixed_kw={k: str(v) for k, v in fkw.items()}, dora=dora, neff=ne, n=len(ks))
    return (f"{HEADS[h]} & {label} & {PLAIN[b]} {fmt(base)} & {sg(dpar)} ({wpar[0]}/{wpar[1]}) & "
            f"{sg(dcal)} ({wcal[0]}/{wcal[1]}) & {sg(dsaf)} ({wsaf[0]}/{wsaf[1]}) & {sg(dfix)} & "
            f"{sg(dora)} & {fmt(ne, 2)} \\\\")


def table_decomp(C, Cc=None):
    rows = []
    for st in ("raw", "quot"):
        ks = main_keys(C, 5, st)
        rows += [decomp_row(C, ks, h, b, st, st) for h, b in PAIRS] + ["\\midrule"]
    if Cc is not None:
        ks = [k for k in Cc.key if k[2] == 5]
        rows += [decomp_row(Cc, ks, h, b, "cmp", "cmp.") for h, b in PAIRS]
    if rows[-1] == "\\midrule":
        rows = rows[:-1]
    head = ("Head & Feat. & Extended head & $T{=}\\infty$ $-$ ext. & cal.\\ $-$ $T{=}\\infty$ & safe $-$ $T{=}\\infty$ & "
            "fixed $T$ $-$ $T{=}\\infty$ & oracle $-$ $T{=}\\infty$ & $N_{\\mathrm{eff}}/K$ \\\\")
    tab = "\n".join(["\\begin{tabular}{llccccccc}", "\\toprule", head, "\\midrule"] + rows +
                    ["\\bottomrule", "\\end{tabular}"])
    cap = ("What each DFI head adds, 5 shots: mean accuracy differences (points) over dataset--encoder cells (raw, quotient: "
           "50 each; compound: 22 protocol--encoder cells), with significant per-cell wins/losses (paired Wilcoxon, "
           "$p<0.05$). $T{=}\\infty$ $-$ ext.: the head's own valuation member against the head it extends "
           "(parametrisation). cal., safe: logic selected on base classes by argmax and by safe paired selection "
           "(Proposition~\\ref{prop:safe}), against $T{=}\\infty$ (dequantisation). fixed $T$: the grid point best on "
           "average over the cells; oracle: the best grid point of each cell. $N_{\\mathrm{eff}}/K$: effective fraction of "
           "exemplars at the calibrated logic (1 at the valuation end).")
    return "\n".join(["\\begin{table*}[t]", "\\centering", "\\caption{" + cap + "}", "\\label{tab:decomp}",
                      "\\setlength{\\tabcolsep}{3.5pt}\\footnotesize", fit(tab), "\\end{table*}"])


def table_bench(C, K, st, ms, label, caption, star=True):
    ks_all = main_keys(C, K, st)
    rows = []
    for ds in DATASETS:
        ks = [k for k in ks_all if k[1] == ds]
        if ks:
            rows.append(f"{DS_NAMES[ds]} & " + " & ".join(bold_row([C.avg(ks, m) for m in ms])) + " \\\\")
    avgs = [C.avg(ks_all, m) for m in ms]
    A = np.array([[C.acc(k, m) for m in ms] for k in ks_all])
    ranks = np.mean([stats.rankdata(-np.round(a, 1)) for a in A], 0)
    rows += ["\\midrule", "Average & " + " & ".join(bold_row(avgs)) + " \\\\",
             "Avg.\\ rank & " + " & ".join(bold_row(list(ranks), 2, best=np.min(np.round(ranks, 2)))) + " \\\\"]
    for m, a, r in zip(ms, avgs, ranks):
        R[f"bench_{m}_K{K}_{st}"] = {"avg": a, "rank": float(r)}
    tab = "\n".join(["\\begin{tabular}{l" + "c" * len(ms) + "}", "\\toprule", "Dataset & " +
                     " & ".join(NAMES[m] for m in ms) + " \\\\", "\\midrule"] + rows + ["\\bottomrule", "\\end{tabular}"])
    env = "table*" if star else "table"
    return "\n".join([f"\\begin{{{env}}}[t]", "\\centering", "\\caption{" + caption + "}", f"\\label{{{label}}}",
                      "\\setlength{\\tabcolsep}{3pt}\\footnotesize",
                      fit(tab, "\\textwidth" if star else "\\columnwidth"), f"\\end{{{env}}}"])


def table_compound(Cc, K, ms, label, compact=False, shift=None):
    rows, groups = [], {"rand": [], "nat": []}
    for pr, name in COMP:
        ks = [k for k in Cc.key if k[1] == pr and k[2] == K]
        if ks:
            if not (compact and pr.startswith("synth")):
                rows.append(f"{name} & " + " & ".join(bold_row([Cc.avg(ks, m) for m in ms])) + " \\\\")
            groups["rand" if pr.startswith("synth") else "nat"].append(pr)
    rows.append("\\midrule")
    for g, gname in (("rand", "random unions"), ("nat", "natural compounds"), ("all", "all")):
        prs = groups["rand"] + groups["nat"] if g == "all" else groups[g]
        ks = [k for k in Cc.key if k[1] in prs and k[2] == K]
        vals = [Cc.avg(ks, m) for m in ms]
        for m, v in zip(ms, vals):
            R[f"cmp_{m}_K{K}_{g}"] = v
        rows.append(f"Average, {gname} & " + " & ".join(bold_row(vals)) + " \\\\")
    if shift is not None:
        Cs, Cr, Cr2 = shift
        ks = [k for k in Cc.key if k[2] == K]
        rows.append("\\midrule")
        for nm, CC in (("All, calibrated on fine classes", Cs), ("Fine novel classes, cal.\\ on fine", Cr),
                       ("Fine novel classes, cal.\\ on compounds", Cr2)):
            vals = [CC.avg(ks, m) for m in ms]
            for m, v in zip(ms, vals):
                R[f"cmpshift_{m}_{nm[:12]}"] = v
            rows.append(f"{nm} & " + " & ".join(bold_row(vals)) + " \\\\")
    tab = "\n".join(["\\begin{tabular}{l" + "c" * len(ms) + "}", "\\toprule", "Protocol & " +
                     " & ".join(NAMES[m] for m in ms) + " \\\\", "\\midrule"] + rows + ["\\bottomrule", "\\end{tabular}"])
    cap = (f"Compound concepts, {K} shots, mean over DINOv2 and CLIP. A class is a union of $B$ random fine classes "
           "($\\cup_B$, $B\\in\\{2,3\\}$, on CIFAR-100, DTD, GTSRB and RESISC45) or a natural compound; every method is "
           "calibrated on base compound classes." +
           (" Bottom: topology shift, with every hyper-parameter calibrated on tasks of the fine classes inside the base "
            "compounds (tested on all compound protocols), and tasks of fine novel classes calibrated either way."
            if shift is not None else "") +
           (" Per-protocol results in the supplement." if compact else ""))
    return "\n".join(["\\begin{table*}[t]", "\\centering", "\\caption{" + cap + "}", f"\\label{{{label}}}",
                      "\\setlength{\\tabcolsep}{3pt}\\footnotesize", fit(tab), "\\end{table*}"])


def table_shift(Cc, Cs, Cr, Cr2, ms):
    """Cc: cal compound / test compound; Cs: cal fine / test compound; Cr: cal fine / test fine; Cr2: cal compound /
    test fine."""
    ks = [k for k in Cc.key if k[2] == 5]
    rows = []
    for m in ms:
        has_inf = any("inf" in Cc.S[Cc.key[k]].get(m, {}) for k in ks)
        inf_ = Cc.avg(ks, m, "inf") if has_inf else np.nan
        a_in, a_sh, a_or = Cc.avg(ks, m), Cs.avg(ks, m), Cc.avg(ks, m, "oracle")
        r_in, r_sh = Cr.avg(ks, m), Cr2.avg(ks, m)
        R[f"shift_{m}"] = dict(inf=inf_, cal_cmp=a_in, cal_fine=a_sh, oracle=a_or, rev_in=r_in, rev_shift=r_sh)
        rows.append(f"{NAMES[m]} & {fmt(inf_)} & {fmt(a_in)} & {fmt(a_sh)} & {fmt(a_or)} & {fmt(r_in)} & "
                    f"{fmt(r_sh)} \\\\")
    tab = "\n".join(["\\begin{tabular}{lcccc|cc}", "\\toprule",
                     " & \\multicolumn{4}{c|}{test: compound} & \\multicolumn{2}{c}{test: fine} \\\\",
                     "Method & $T{=}\\infty$ & cal.\\ cmp. & cal.\\ fine & oracle & cal.\\ fine & cal.\\ cmp. \\\\",
                     "\\midrule"] + rows + ["\\bottomrule", "\\end{tabular}"])
    cap = ("Topology shift, 5 shots, mean over the 22 compound protocol--encoder cells. Left: tested on compound novel "
           "classes with every hyper-parameter calibrated on compound base classes (cal.\\ cmp., the protocol of "
           "Table~\\ref{tab:compound5} of the main paper) or on ordinary tasks built from the fine classes inside the base compounds "
           "(cal.\\ fine), which do not reveal the compound structure. Right: the reverse, tested on tasks of fine novel "
           "classes.")
    return "\n".join(["\\begin{table}[t]", "\\centering", "\\caption{" + cap + "}", "\\label{tab:shift}",
                      "\\setlength{\\tabcolsep}{2.5pt}\\footnotesize", fit(tab, "\\columnwidth"), "\\end{table}"])


def hier_boot(diffs, reps=10000, seed=0, rope=0.5):
    """diffs: {dataset: {unit: diff}} -> mean, 95% CI and ROPE probabilities, resampling datasets and units within."""
    rng = np.random.RandomState(seed)
    dss = list(diffs)
    vals = [np.array(list(diffs[d].values())) for d in dss]
    means = np.empty(reps)
    for r in range(reps):
        tot = [vals[i][rng.randint(0, len(vals[i]), len(vals[i]))].mean() for i in rng.randint(0, len(dss), len(dss))]
        means[r] = np.mean(tot)
    full = float(np.mean([v.mean() for v in vals]))
    return dict(mean=full, lo=float(np.percentile(means, 2.5)), hi=float(np.percentile(means, 97.5)),
                p_gt=float((means > rope).mean()), p_rope=float((np.abs(means) <= rope).mean()),
                p_lt=float((means < -rope).mean()))


def pair_boot(C, ks, a, ra, b, rb, unit=lambda k: k[0]):
    d = {}
    for k in ks:
        x = C.acc(k, a, ra) - C.acc(k, b, rb)
        if not np.isnan(x):
            d.setdefault(k[1], {})[unit(k)] = x
    return hier_boot(d)


def friedman_holm(C, ks, ms, ref):
    """Friedman test over cells x methods, and Holm-adjusted Wilcoxon tests (cell means) of ref against the others."""
    A = np.array([[C.acc(k, m) for m in ms] for k in ks])
    chi, p = stats.friedmanchisquare(*A.T)
    i = ms.index(ref)
    ps = []
    for j, m in enumerate(ms):
        if j != i:
            d = A[:, i] - A[:, j]
            pv = stats.wilcoxon(d, zero_method="zsplit").pvalue if not np.allclose(d, 0) else 1.0
            ps.append((m, float(d.mean()), float(pv)))
    order = np.argsort([x[2] for x in ps])
    adj, run = {}, 0.0
    for r, o in enumerate(order):
        m, dm, pv = ps[o]
        run = max(run, min(1.0, (len(ps) - r) * pv))
        adj[m] = (dm, run)
    return float(p), adj


def table_imb(Ci, C, ms):
    """Class-imbalanced transduction (Dirichlet(2) query proportions) against balanced queries, DINOv2 and CLIP."""
    rows = []
    for m in ms:
        cells = []
        for K in (1, 5):
            ki = [k for k in Ci.key if k[2] == K]
            dss = sorted({k[1] for k in ki})
            kb = [k for k in C.key if k[0] in ("dinov2", "clip") and k[1] in dss and k[3] == K and k[4] == "raw"
                  and k[5] == 0 and k[2] == 5]
            bal = C.avg(kb, m) if any(m in C.S[C.key[k]] for k in kb) else np.nan
            imb = Ci.avg(ki, m)
            R[f"imb_{m}_K{K}"] = dict(bal=bal, imb=imb, drop=(bal - imb) if not np.isnan(bal) else np.nan)
            cells += [fmt(bal), fmt(imb)]
        rows.append(f"{NAMES[m]} & " + " & ".join(cells) + " \\\\")
    tab = "\n".join(["\\begin{tabular}{lcccc}", "\\toprule",
                     " & \\multicolumn{2}{c}{1 shot} & \\multicolumn{2}{c}{5 shots} \\\\",
                     "Method & balanced & Dirichlet(2) & balanced & Dirichlet(2) \\\\", "\\midrule"] + rows +
                    ["\\bottomrule", "\\end{tabular}"])
    cap = ("Class-imbalanced transduction: query proportions drawn from a Dirichlet(2) distribution~\\cite{veilleux2021realistic}, "
           "every method calibrated on base episodes with the same imbalance; mean over DINOv2 and CLIP and the ten "
           "benchmarks (5 shots: Omniglot excluded, too few images per character). DFI-G Dir.: Dirichlet mass prior "
           "(Algorithm~\\ref{alg:dfig}); DFI-G free: uniform prior.")
    return "\n".join(["\\begin{table}[t]", "\\centering", "\\caption{" + cap + "}", "\\label{tab:imb}",
                      "\\setlength{\\tabcolsep}{3pt}\\footnotesize", fit(tab, "\\columnwidth"), "\\end{table}"])


def seed_cells(C, Cseeds, st):
    """{seed: [keys]} for DINOv2 + CLIP, 5-shot, over splits 0..9 (split 0 from the main grid)."""
    out = {0: main_keys(C, 5, st, bbs=("dinov2", "clip"))}
    for k in Cseeds.key:
        if k[3] == 5 and k[4] == st and k[0] in ("dinov2", "clip"):
            out.setdefault(k[5], []).append(k)
    return {s: v for s, v in out.items() if len(v) == 20}


def table_seeds(C, Cs, ms, pairs):
    rows, prow = [], []
    for st in ("raw", "quot"):
        sc = seed_cells(C, Cs, st)
        src = lambda s: C if s == 0 else Cs
        per = {m: [src(s).avg(ks, m) for s, ks in sorted(sc.items())] for m in ms}
        rows.append(f"{st} & {len(sc)} & " + " & ".join(f"{np.mean(per[m]):.1f}{{\\tiny$\\pm${np.std(per[m], ddof=1):.1f}}}"
                                                        for m in ms) + " \\\\")
        for a, b in pairs:
            d = np.array(per[a]) - np.array(per[b])
            hb = {}
            for s, ks in sc.items():
                for k in ks:
                    hb.setdefault(k[1], {})[(k[0], s)] = src(s).acc(k, a) - src(s).acc(k, b)
            h = hier_boot(hb)
            R[f"seeds_{a}_{b}_{st}"] = dict(mean=float(d.mean()), sd=float(d.std(ddof=1)), pos=int((d > 0).sum()),
                                            n=len(d), lo=h["lo"], hi=h["hi"], p_gt=h["p_gt"], p_rope=h["p_rope"],
                                            p_lt=h["p_lt"])
            prow.append(f"{PLAIN[a]} $-$ {PLAIN[b]} & {st} & {d.mean():+.2f} & {d.std(ddof=1):.2f} & {(d > 0).sum()}/{len(d)} & "
                        f"[{h['lo']:+.2f}, {h['hi']:+.2f}] & {h['p_gt']:.2f} / {h['p_rope']:.2f} / {h['p_lt']:.2f} \\\\")
    t1 = "\n".join(["\\begin{tabular}{ll" + "c" * len(ms) + "}", "\\toprule", "Feat. & splits & " +
                    " & ".join(NAMES[m] for m in ms) + " \\\\", "\\midrule"] + rows + ["\\bottomrule", "\\end{tabular}"])
    t2 = "\n".join(["\\begin{tabular}{llccccc}", "\\toprule",
                    "Comparison & Feat. & mean & sd & splits $>0$ & 95\\% CI & $P(>0.5)$ / ROPE / $P(<-0.5)$ \\\\",
                    "\\midrule"] + prow + ["\\bottomrule", "\\end{tabular}"])
    cap = ("Robustness to the class split, 5 shots, DINOv2 and CLIP: accuracy averaged over the ten benchmarks, mean $\\pm$ "
           "standard deviation over class-disjoint splits (top), and paired differences per split with a hierarchical "
           "bootstrap over benchmarks and (encoder, split) units and a region of practical equivalence of $\\pm0.5$ "
           "points (bottom).")
    return "\n".join(["\\begin{table*}[t]", "\\centering", "\\caption{" + cap + "}", "\\label{tab:seeds}",
                      "\\setlength{\\tabcolsep}{3pt}\\footnotesize", fit(t1), "\\\\[4pt]", fit(t2), "\\end{table*}"])


def table_curves(C, Cc):
    ms = ["parzen", "maslov_n", "dfi_i", "owa2", "boltz2"]
    rows = []
    for name, CC, ks in (("raw", C, main_keys(C, 5, "raw")), ("quot", C, main_keys(C, 5, "quot")),
                         ("compound", Cc, [k for k in Cc.key if k[2] == 5] if Cc else [])):
        if not ks:
            continue
        cal = [CC.avg(ks, m) for m in ms]
        ora = [CC.avg(ks, m, "oracle") for m in ms]
        for m, a, o in zip(ms, cal, ora):
            R[f"curve_{m}_{name}"] = dict(cal=a, oracle=o)
        rows.append(f"{name} & " + " & ".join(f"{fmt(a)} / {fmt(o)}" for a, o in zip(cal, ora)) + " \\\\")
    hdr = ("Features & Parzen (1st order) & self-norm.~(A5$'$ fails) & \\textbf{Maslov} (DFI-I) & OWA (A4 fails) & "
           "Boltzmann (A2 fails) \\\\")
    tab = "\n".join(["\\begin{tabular}{lccccc}", "\\toprule", hdr, "\\midrule"] + rows + ["\\bottomrule", "\\end{tabular}"])
    cap = ("Curves from mean to max at equal calibration budget (ten grid points each), inductive, 5 shots: calibrated / "
           "oracle accuracy averaged over cells. All second-order except Parzen; at $T{=}\\infty$ and $T{=}0$ the three "
           "second-order curves coincide (Euclidean NCC and 1-NN).")
    return "\n".join(["\\begin{table}[t]", "\\centering", "\\caption{" + cap + "}", "\\label{tab:curves}",
                      "\\setlength{\\tabcolsep}{2.5pt}\\footnotesize", fit(tab, "\\columnwidth"), "\\end{table}"])


def table_shots(C, Csh):
    """Shots and ways (raw features, DINOv2 + CLIP, ten benchmarks where feasible)."""
    def ks_for(N, K):
        src = C if (N == 5 and K in (1, 5)) else Csh
        return src, [k for k in src.key if k[2] == N and k[3] == K and k[4] == "raw" and k[0] in ("dinov2", "clip")
                     and k[5] == 0]
    settings = [(5, K) for K in (1, 2, 3, 5, 10, 20)] + [(10, 5), (20, 5)]
    rows = []
    for N, K in settings:
        src, ks = ks_for(N, K)
        if not ks:
            continue
        di = src.diff(ks, "dfi_i", "cal", "ncc_euc", "cal"); dg = src.diff(ks, "dfi_g", "cal", "ptmap", "cal")
        dd = src.diff(ks, "dfi_d", "cal", "tim", "cal")
        ni = np.nanmean([src.neff(k, "dfi_i") for k in ks]); ng = np.nanmean([src.neff(k, "dfi_g") for k in ks])
        bt, bv = best_of(src, ks, ["ptmap", "lp", "tim"])
        bd, bdfi = best_of(src, ks, ["dfi_g", "dfi_d"])
        R[f"shots_N{N}K{K}"] = dict(n=len(ks), di=di, dg=dg, dd=dd, ni=ni, ng=ng, best=bt, bestv=bv, bdfi=bdfi, bd=bd)
        rows.append(f"{N} & {K} & {len(ks)} & {sg(di)} & {fmt(ni, 2)} & {sg(dg)} & {fmt(ng, 2)} & {sg(dd)} & "
                    f"{PLAIN[bt]} {fmt(bv)} & {sg(bdfi - bv)} \\\\")
    tab = "\n".join(["\\begin{tabular}{rrrcccccccc}", "\\toprule",
                     "$N$ & $K$ & cells & DFI-I $-$ NCC & $N_{\\mathrm{eff}}/K$ & DFI-G $-$ PT-MAP & $N_{\\mathrm{eff}}/K$ & "
                     "DFI-D $-$ TIM & best baseline & best DFI $-$ best \\\\", "\\midrule"] + rows +
                    ["\\bottomrule", "\\end{tabular}"])
    cap = ("Shots and ways, raw features, DINOv2 and CLIP, mean over the benchmarks with enough classes and images "
           "(cells). $N_{\\mathrm{eff}}/K$ at the calibrated logic; best baseline among PT-MAP, LP and TIM-GD.")
    return "\n".join(["\\begin{table*}[t]", "\\centering", "\\caption{" + cap + "}", "\\label{tab:shots}",
                      "\\setlength{\\tabcolsep}{3pt}\\footnotesize", fit(tab), "\\end{table*}"])


def table_full(C, K, st, ms, kind, label):
    """Supplementary: every encoder x dataset cell with 95% CI (calibrated selection)."""
    lines = ["\\begin{table*}[p]", "\\centering",
             f"\\caption{{All cells: {kind} {K}-shot accuracy (\\%) $\\pm$ 95\\% CI (1000 episodes), "
             f"{'raw' if st == 'raw' else 'quotient'} features, hyper-parameters calibrated on base classes.}}",
             f"\\label{{{label}}}", "\\setlength{\\tabcolsep}{2.2pt}\\scriptsize",
             "\\begin{tabular}{ll" + "c" * len(ms) + "}", "\\toprule",
             "Encoder & Dataset & " + " & ".join(NAMES[m] for m in ms) + " \\\\", "\\midrule"]
    for bb in BBS:
        first = True
        for ds in DATASETS:
            k = (bb, ds, 5, K, st, 0)
            if k not in C.key:
                continue
            v, c = [], []
            for m in ms:
                e = C.ep(k, m)
                if e is None:
                    v.append(np.nan); c.append(np.nan)
                else:
                    a, h = ci95(e); v.append(a); c.append(h)
            b = np.nanmax(np.round(v, 1))
            cs = []
            for x, e in zip(v, c):
                t = "--" if np.isnan(x) else f"{x:.1f}{{\\tiny$\\pm${e:.1f}}}"
                cs.append("\\textbf{" + t + "}" if (not np.isnan(x) and round(x, 1) == b) else t)
            lines.append((BB_NAMES[bb] if first else "") + f" & {DS_NAMES[ds]} & " + " & ".join(cs) + " \\\\")
            first = False
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines += ["\\end{tabular}", "\\end{table*}"]
    return "\n".join(lines)


def macro(name, val):
    assert name.isalpha(), name
    M[name] = val


def prop_drop(Cx, ks):
    """Dequantised propagation: best-over-alpha accuracy at h = 1 minus at h = 0, mean over cells."""
    d = []
    for k in ks:
        g = Cx.G[Cx.key[k]].get("dfi_p")
        if g is None:
            continue
        ev, grid = g[1], g[2]
        a1 = max(ev[i] for i, kw in enumerate(grid) if kw["h"] == 1.0)
        a0 = max(ev[i] for i, kw in enumerate(grid) if kw["h"] == 0.0)
        d.append(100 * (a1 - a0))
    return float(np.mean(d)) if d else np.nan


def bound_numbers():
    n, Mq, B0, delta = 200, 75, math.comb(5, 2) * 4, 0.05
    ep = math.sqrt(8 / n * math.log(4 * (4 * n * Mq * B0 + 1) / delta))
    cls = {}
    for ds, Cb in (("cifar100", 50), ("cub", 100), ("dtd", 24), ("eurosat", 5), ("flowers102", 51), ("gtsrb", 22),
                   ("omniglot", 330), ("pets", 18), ("resisc45", 22), ("svhn", 5)):
        k = Cb // 5
        cls[ds] = (2 * math.sqrt(2 * math.log(2 * 10) / k) if k else float("inf")) + 5 * math.sqrt(math.log(1 / delta) / (2 * Cb))
    return ep, cls


def compute_macros(C, Cc=None, Cs=None, Cr=None, Cr2=None, Cimb=None, Cseeds=None, Csh=None):
    q = lambda key, f="dcal": R.get(key, {}).get(f, np.nan)
    for h, H in (("dfi_i", "I"), ("dfi_l", "L"), ("dfi_g", "G"), ("dfi_d", "D")):
        for st, S in (("raw", "raw"), ("quot", "quot"), ("cmp", "cmp")):
            macro(f"revDeq{H}{S}", fmt(q(f"decomp_{h}_{st}"), 2))
            macro(f"revPar{H}{S}", fmt(q(f"decomp_{h}_{st}", "dpar"), 2))
            w = R.get(f"decomp_{h}_{st}", {}).get("wcal", (0, 0, 0))
            macro(f"revDeq{H}{S}W", str(w[0])); macro(f"revDeq{H}{S}L", str(w[1]))
    sl = cl = n = 0
    for h in ("dfi_i", "dfi_l", "dfi_g", "dfi_d"):
        for st in ("raw", "quot", "cmp"):
            r = R.get(f"decomp_{h}_{st}")
            if r:
                sl += r["wsaf"][1]; cl += r["wcal"][1]; n += r["wsaf"][2]
    macro("revSafeLosses", str(sl)); macro("revCalLosses", str(cl)); macro("revSafeCells", str(n))
    for st, S in (("raw", "Raw"), ("quot", "Quot")):
        ks = main_keys(C, 5, st)
        bt, bv = best_of(C, ks, TRA_BASE); bd, bdv = best_of(C, ks, ["dfi_g", "dfi_d"])
        macro(f"revBestTra{S}", sg(bdv - bv, 2)); R[f"best_tra_{st}"] = (bt, bv, bd, bdv)
        bi, biv = best_of(C, ks, IND_BASE); bdi, bdiv = best_of(C, ks, ["dfi_i", "dfi_l"])
        macro(f"revBestInd{S}", sg(bdiv - biv, 2)); R[f"best_ind_{st}"] = (bi, biv, bdi, bdiv)
        macro(f"revEndI{S.lower()}", fmt(-C.diff(ks, "dfi_i", "zero", "dfi_i", "inf"), 2))
        macro(f"revEndG{S.lower()}", fmt(-C.diff(ks, "dfi_g", "zero", "dfi_g", "inf"), 2))
    ks_r, ks_q = main_keys(C, 5, "raw"), main_keys(C, 5, "quot")
    macro("revQuotGainG", fmt(C.avg(ks_q, "dfi_g") - C.avg(ks_r, "dfi_g"), 1))
    macro("revQuotGainP", fmt(C.avg(ks_q, "ptmap") - C.avg(ks_r, "ptmap"), 1))
    def pfmt(p):
        return "$p<10^{-3}$" if p < 1e-3 else f"$p={p:.3f}$"
    try:
        p, adj = friedman_holm(C, ks_r, TRA_BASE + ["dfi_g", "dfi_d"], "dfi_d")
        R["holm_dfi_d_raw"] = adj; R["friedman_raw_p"] = p
        pq, adjq = friedman_holm(C, ks_q, TRA_BASE + ["dfi_g", "dfi_d"], "dfi_d")
        R["holm_dfi_d_quot"] = adjq
        pr_, pq_ = pfmt(adj["tim"][1]), pfmt(adjq["tim"][1])
        macro("revHolmDTIM", f"Holm-adjusted {pr_} on both feature types" if pr_ == pq_ else
              f"Holm-adjusted {pr_} on raw and {pq_} on quotient features")
        macro("revFriedman", f"$p<10^{{{int(math.floor(math.log10(max(p, pq, 1e-300)))) + 1}}}$")
        p2, adj2 = friedman_holm(C, ks_r, TRA_BASE + ["dfi_g", "dfi_d"], "dfi_g")
        R["holm_dfi_g_raw"] = adj2
        lost = [PLAIN[m] for m, (d, pv) in adj2.items() if m != "dfi_d" and (d < 0 or pv >= 0.05)]
        macro("revHolmGnot", ", ".join(lost) if lost else "none")
    except Exception as e:
        print("friedman skipped", e)
    # parametrisation of DFI-G, sign-aware wording
    pg_r, pg_q = q("decomp_dfi_g_raw", "dpar"), q("decomp_dfi_g_quot", "dpar")
    side = lambda v: f"{abs(v):.2f} points {'below' if v < 0 else 'above'} PT-MAP"
    macro("revParGtext", f"{side(pg_r)} on raw features and {side(pg_q)} with quotient features")
    # how often the calibrated logic of DFI-L / DFI-D is the valuation end (raw)
    for h, nm in (("dfi_l", "L"), ("dfi_d", "D")):
        fr = np.mean([math.isinf(C.kw(k, h)["T"]) for k in ks_r])
        fq = np.mean([math.isinf(C.kw(k, h)["T"]) for k in ks_q])
        macro(f"revFin{nm}inf", f"{100 * fr:.0f}\\%")
        macro(f"revFin{nm}infq", f"{100 * fq:.0f}\\%")
    # benchmarks where the possibility end wins (raw, either head) and the worst gap of the calibrated logic to the
    # better end at the benchmark level
    wins, worst = [], 0.0
    for st, ks in (("raw", ks_r), ("quot", ks_q)):
        for ds in DATASETS:
            kd = [k for k in ks if k[1] == ds]
            for h in ("dfi_i", "dfi_g"):
                ze, ca = C.diff(kd, h, "zero", h, "inf"), C.diff(kd, h, "cal", h, "inf")
                if st == "raw" and ze > 0.2 and DS_NAMES[ds] not in wins:
                    wins.append(DS_NAMES[ds])
                worst = min(worst, ca - max(0.0, ze))
    macro("revEndWins", (", ".join(wins[:-1]) + " and " + wins[-1]) if len(wins) > 1 else (wins[0] if wins else "none"))
    macro("revEndWorst", f"{abs(worst):.2f}")
    macro("revSelfNorm", fmt(C.avg(ks_r, "dfi_i") - C.avg(ks_r, "maslov_n"), 2))
    macro("revPropRaw", fmt(prop_drop(C, ks_r), 1)); macro("revPropQuot", fmt(prop_drop(C, ks_q), 1))
    macro("revNeffIquot", fmt(np.nanmean([C.neff(k, "dfi_i") for k in ks_q]), 2))
    macro("revNeffGquot", fmt(np.nanmean([C.neff(k, "dfi_g") for k in ks_q]), 2))
    base4 = ["cifar100", "dtd", "gtsrb", "resisc45"]
    k4 = [k for k in ks_r if k[1] in base4 and k[0] in ("dinov2", "clip")]
    macro("revNeffGraw", fmt(np.nanmean([C.neff(k, "dfi_g") for k in k4]), 2))
    macro("revNeffIraw", fmt(np.nanmean([C.neff(k, "dfi_i") for k in k4]), 2))
    ep, cls = bound_numbers()
    macro("revBoundEp", f"{ep:.2f}"); macro("revBoundOmni", f"{min(cls.values()):.2f}")
    if Cc is not None:
        kc = [k for k in Cc.key if k[2] == 5]
        for m, nm in (("ptmap", "PTMAP"), ("ncc_euc", "NCC"), ("dfi_g", "G"), ("dfi_i", "I")):
            macro(f"revCmp{nm}", fmt(Cc.avg(kc, m), 1))
        macro("revNeffGcmp", fmt(np.nanmean([Cc.neff(k, "dfi_g") for k in kc]), 2))
        groups = {"Rand": [k for k in kc if k[1].startswith("synth")], "Nat": [k for k in kc if not k[1].startswith("synth")],
                  "": kc}
        for g, ks in groups.items():
            if not ks:
                continue
            bt, bv = best_of(Cc, ks, TRA_BASE + IND_BASE)
            bd, bdv = best_of(Cc, ks, ["dfi_i", "dfi_l", "dfi_g", "dfi_d"])
            R[f"best_cmp_{g or 'all'}"] = (bt, bv, bd, bdv)
            macro(f"revBestCmp{g}", sg(bdv - bv, 2))
        ends = []
        for pr, _ in COMP:
            ks = [k for k in kc if k[1] == pr]
            if ks:
                ends.append(max(Cc.diff(ks, "dfi_i", "zero", "dfi_i", "inf"), Cc.diff(ks, "dfi_g", "zero", "dfi_g", "inf")))
        macro("revEndMaxCmp", fmt(max(ends), 1))
        macro("revPropCmp", fmt(prop_drop(Cc, kc), 1))
        for B, nm in ((2, "two"), (3, "three")):
            ks = [k for k in kc if k[1].startswith(f"synth{B}")]
            macro(f"revNeffG{nm}", fmt(np.nanmean([Cc.neff(k, "dfi_g") for k in ks]), 2))
            macro(f"revNeffI{nm}", fmt(np.nanmean([Cc.neff(k, "dfi_i") for k in ks]), 2))
        if Cs is not None:
            for m, nm in (("dfi_g", "G"), ("dfi_i", "I"), ("dfi_d", "D")):
                r = R.get(f"shift_{m}")
                if r:
                    macro(f"revShift{nm}", fmt(r["cal_cmp"] - r["cal_fine"], 1))
                    macro(f"revShift{nm}above", fmt(r["cal_fine"] - r["inf"], 1))
                    macro(f"revRevShift{nm}", fmt(r["rev_in"] - r["rev_shift"], 1))
    ch = json.load(open(os.path.join(ROOT, "results", "checks2.json"))) if os.path.exists(
        os.path.join(ROOT, "results", "checks2.json")) else {}
    sw = [v for k, v in ch.items() if k.startswith("switches2_")]
    if sw:
        macro("revSwDom", fmt(100 * np.mean([v["frac_dominance"] for v in sw]), 0))
        macro("revSwZero", fmt(100 * np.mean([v["frac_zero"] for v in sw]), 0))
        macro("revSwMax", str(int(max(v["decision_changes_max"] for v in sw))))
        R["switch_violations"] = int(sum(v["violations"] for v in sw))
    sk = [v for k, v in ch.items() if k.startswith("sinkhorn_")]
    if sk:
        macro("revSkResid", f"{100 * np.mean([v['it20_sk50']['resid_mean'] for v in sk]):.1f}\\%")
        macro("revSkAcc", fmt(np.mean([abs(v['it200_sk500']['acc'] - v['it20_sk50']['acc']) for v in sk]), 2))
        R["sinkhorn_max_change"] = float(np.max([abs(v['it200_sk500']['acc'] - v['it20_sk50']['acc']) for v in sk]))
    ts = [v for k, v in ch.items() if k.startswith("timsched_") and k.endswith("K5")]
    if ts:
        macro("revTimSched", sg(np.mean([v["orig"] - v["ours"] for v in ts]), 2))
    nc = {k: v for k, v in ch.items() if k.startswith("ncal2_")}
    if nc:
        for m, nm in (("dfi_i", "I"), ("dfi_g", "G")):
            vs = [v for k, v in nc.items() if k.endswith(m)]
            macro(f"revReg{nm}Few", fmt(np.mean([v["regret"]["25"][0] for v in vs]), 2))
            macro(f"revReg{nm}Many", fmt(np.mean([v["regret"]["200"][0] for v in vs]), 2))
            macro(f"revAvail{nm}", fmt(np.mean([v["oracle"] - v["best_inf"] for v in vs]), 2))
    co = {k: v for k, v in ch.items() if k.startswith("cost2_") and k.endswith("_K5")}
    if co:
        for m, nm in (("dfi_i", "I"), ("ncc_euc", "NCC"), ("dfi_g", "G"), ("ptmap", "PTMAP"), ("dfi_l", "L"),
                      ("logreg", "LR"), ("dfi_d", "D"), ("tim", "TIM")):
            v = co.get(f"cost2_{m}_K5")
            if v:
                macro(f"revCost{nm}", f"{v['ms_per_episode'] * 1000 / 1000:.2g}")
    sy = json.load(open(os.path.join(ROOT, "results", "synth2.json")))
    macro("revSynProto", fmt(sy["bary_K5"]["prototype"], 1)); macro("revSynFirst", fmt(sy["bary_K5"]["first_inf"], 1))
    macro("revSynNN", fmt(sy["xor_nn_limit"], 1)); macro("revSynBayes", fmt(sy["xor_bayes"], 1))
    macro("revSynAbsCos", fmt(np.mean([sy[f"xor_K{K}"]["abs_cos_barycentre"] for K in (2, 5, 20, 50, 200, 1000)]), 0))
    grid = [float(t) for t in sy["xor_grid"]]
    arg = lambda K: grid[int(np.argmin([sy[f"xor_K{K}"]["first_" + (str(t) if not math.isinf(t) else "inf")]
                                        for t in grid]))]
    macro("revSynArgTwo", f"$T={arg(2):g}$"); macro("revSynArgLarge", f"$T={arg(20):g}$")
    if Csh is not None:
        r2, r20 = R.get("shots_N5K2"), R.get("shots_N5K20")
        if r2 and r20:
            macro("revNeffGKtwo", fmt(r2["ng"], 2)); macro("revNeffGKtwenty", fmt(r20["ng"], 2))
    # size of the significant per-cell losses of argmax against the head's own valuation end
    losses = []
    for CC, kss in ((C, ks_r), (C, ks_q), (Cc, [k for k in Cc.key if k[2] == 5] if Cc is not None else [])):
        for h in ("dfi_i", "dfi_l", "dfi_g", "dfi_d"):
            for k in kss:
                a, b = CC.ep(k, h, "cal"), CC.ep(k, h, "inf")
                if a is not None and b is not None and wilcoxon_sign(a, b) < 0:
                    losses.append((CC.acc(k, h, "cal") - CC.acc(k, h, "inf"), h, k))
    if losses:
        worst_l = min(losses, key=lambda x: x[0])
        R["cal_losses"] = [(round(d, 2), h, list(map(str, k))) for d, h, k in losses]
        n_small = sum(abs(d) < 0.5 for d, _, _ in losses)
        macro("revCalLossText", f"{len(losses)} for argmax" + (
            "" if n_small == len(losses) else
            f", {WORDS.get(n_small, str(n_small))} of them below half a point and the largest "
            f"{abs(worst_l[0]):.1f} points, for {HEADS[worst_l[1]]} with {BB_SHORT[worst_l[2][0]]} on "
            f"{DS_NAMES[worst_l[2][1]]}"))
    if sk:
        macro("revSkAccMax", fmt(R["sinkhorn_max_change"], 2))
    if nc:
        worst_n = max(nc.items(), key=lambda kv: kv[1]["regret"]["400"][0])
        _, bb_, ds_, *m_ = worst_n[0].split("_")
        R["ncal_worst"] = (worst_n[0], worst_n[1]["regret"])
        r100, r400 = worst_n[1]["regret"]["100"][0], worst_n[1]["regret"]["400"][0]
        macro("revRegWorstText",
              f"on {DS_NAMES[ds_]} with {BB_SHORT[bb_]} the regret of {HEADS['_'.join(m_)]} "
              + (f"stays at {r400:.1f} points from 100 to 400 base episodes" if abs(r100 - r400) < 0.1 else
                 f"only falls from {r100:.2f} to {r400:.2f} points between 100 and 400 base episodes"))
    tt = [t for t in grid]
    r1000 = [sy["xor_K1000"]["first_" + (str(t) if not math.isinf(t) else "inf")] for t in tt]
    macro("revSynNNthousand", fmt(r1000[tt.index(0.0)], 1))
    macro("revSynBestThousand", fmt(min(r1000), 1))
    macro("revSynArgThousand", f"$T={tt[int(np.argmin(r1000))]:g}$")
    robust_texts(Cc)
    for k in ("revSeedsText", "revShotsText", "revImbText", "revFairText", "revCmpVsText", "revEndCmpText"):
        M.setdefault(k, "(pending)")
    for name in ("revShiftG", "revShiftI", "revShiftGabove", "revShiftIabove", "revRevShiftG", "revRevShiftI",
                 "revNeffGtwo", "revNeffGthree", "revNeffIthree", "revNeffGKtwo", "revNeffGKtwenty", "revSwDom",
                 "revSwZero", "revSwMax", "revSkResid", "revSkAcc", "revRegIFew", "revRegIMany", "revRegGFew",
                 "revRegGMany", "revAvailI", "revAvailG", "revTimSched", "revCostI", "revCostNCC", "revCostG",
                 "revCostPTMAP", "revCostL", "revCostLR", "revCostD", "revCostTIM", "revCmpPTMAP", "revCmpNCC",
                 "revCmpG", "revCmpI", "revNeffGcmp", "revBestCmpRand", "revBestCmpNat", "revBestCmp",
                 "revEndMaxCmp", "revPropCmp", "revHolmDTIM"):
        M.setdefault(name, "?")


def robust_texts(Cc):
    """Sentences of the robustness paragraphs and of the compound comparison, generated from R (tables above)."""
    S = lambda a, b, st: R.get(f"seeds_{a}_{b}_{st}")
    pairs = [("dfi_i", "ncc_euc"), ("dfi_g", "ptmap"), ("dfi_g", "lp"), ("dfi_g", "tim")]
    s = {(a, b, st): S(a, b, st) for a, b in pairs for st in ("raw", "quot")}
    if all(s.values()):
        pos = [k for k in s if k[1] != "tim"]
        every = all(s[k]["pos"] == s[k]["n"] for k in pos)
        ci_ok = all(s[k]["lo"] > 0 for k in pos)
        n = s[("dfi_i", "ncc_euc", "raw")]["n"]
        msd = max(s[k]["sd"] for k in pos)
        v = lambda a, b, st: sg(s[(a, b, st)]["mean"], 2)

        def rel(x, feat):
            if x["p_rope"] >= 0.9:
                return (f"practically equivalent {feat} (bootstrap probability {x['p_rope']:.2f} of a difference within "
                        "$\\pm0.5$ points)")
            return (f"{abs(x['mean']):.2f} points {'lower' if x['mean'] < 0 else 'higher'} {feat} "
                    f"({x['pos']} of {x['n']} splits above)")
        def rel2(x):
            if x["p_rope"] >= 0.9:
                return "practically equivalent to it"
            return f"{abs(x['mean']):.2f} points {'below' if x['mean'] < 0 else 'above'} it"
        R["seeds_max_sd"] = msd
        macro("revSeedsText",
              f"Over {WORDS.get(n, str(n))} class-disjoint base--novel splits (DINOv2 and CLIP, 5 shots; supplementary "
              f"Table~\\ref{{S-tab:seeds}}) the advantages of DFI-I over the Euclidean centroid "
              f"({v('dfi_i', 'ncc_euc', 'raw')} points raw, {v('dfi_i', 'ncc_euc', 'quot')} quotient) and of DFI-G over "
              f"PT-MAP ({v('dfi_g', 'ptmap', 'raw')}, {v('dfi_g', 'ptmap', 'quot')}) and LP ({v('dfi_g', 'lp', 'raw')}, "
              f"{v('dfi_g', 'lp', 'quot')}) keep their sign on {'every' if every else 'most'} split"
              + (", with hierarchical-bootstrap intervals that exclude zero" if ci_ok else "") +
              f"; DFI-G is {rel2(s[('dfi_g', 'tim', 'raw')]).replace(' it', ' TIM-GD')} on raw features and "
              f"{rel2(s[('dfi_g', 'tim', 'quot')])} with quotient features.")
    sh = {(N, K): R.get(f"shots_N{N}K{K}") for N, K in [(5, 1), (5, 2), (5, 3), (5, 5), (5, 10), (5, 20), (10, 5), (20, 5)]}
    if all(sh.values()):
        ks = [(5, K) for K in (1, 2, 3, 5, 10, 20)]
        mono = all(sh[ks[i + 1]][h] >= sh[ks[i]][h] for i in range(len(ks) - 1) for h in ("di", "dg"))
        gaps = [x["bdfi"] - x["bestv"] for x in sh.values()]
        bests = sorted({PLAIN[x["best"]] for x in sh.values()})
        bds = sorted({PLAIN[x["bd"]] for x in sh.values()})
        k1, k2, k20, w10, w20 = sh[(5, 1)], sh[(5, 2)], sh[(5, 20)], sh[(10, 5)], sh[(20, 5)]
        macro("revShotsText",
              f"The gain over the extended heads {'grows steadily' if mono else 'varies'} with the shots (supplementary "
              f"Table~\\ref{{S-tab:shots}}): from {sg(k1['di'])} (DFI-I) and {sg(k1['dg'])} (DFI-G) points at one shot to "
              f"{sg(k20['di'])} and {sg(k20['dg'])} at 20 shots; DFI-G gains {sg(w10['dg'])} and {sg(w20['dg'])} at 10 "
              f"and 20 ways, and "
              + (f"{' or '.join(bds)} stays {min(gaps):.2f} to {max(gaps):.2f} points above {' or '.join(bests)} "
                 f"throughout." if min(gaps) >= 0 else
                 f"the best DFI head ({' or '.join(bds)}) is between {min(gaps):+.2f} and {max(gaps):+.2f} points from "
                 f"the best baseline ({' or '.join(bests)})."))
    im = {(m, K): R.get(f"imb_{m}_K{K}") for m in ("ptmap", "lp", "tim", "atim", "dfi_g", "dfi_gm", "dfi_d") for K in (1, 5)}
    if all(im.values()):
        g5, gm5, gm1 = im[("dfi_g", 5)], im[("dfi_gm", 5)], im[("dfi_gm", 1)]

        def cmp_(a, b, name):
            d = round(a, 1) - round(b, 1)
            return (f"level with {name} ({b:.1f})" if abs(d) < 0.5 else
                    f"{abs(d):.1f} points {'below' if d < 0 else 'above'} {name} ({b:.1f})")
        one = [cmp_(gm1["imb"], im[("lp", 1)]["imb"], "LP"), cmp_(gm1["imb"], im[("atim", 1)]["imb"], "$\\alpha$-TIM")]
        one_txt = ("level with both" if all(x.startswith("level") for x in one) else " and ".join(one))
        macro("revImbText",
              f"Under Dirichlet(2) query proportions (supplementary Table~\\ref{{S-tab:imb}}) balanced masses fail as in "
              f"PT-MAP and TIM-GD (DFI-G loses {g5['drop']:.1f} points at 5 shots); the Dirichlet mass prior recovers "
              f"{gm5['imb'] - g5['imb']:.1f} of them, which brings DFI-G {cmp_(gm5['imb'], im[('lp', 5)]['imb'], 'LP')} and "
              f"{cmp_(gm5['imb'], im[('atim', 5)]['imb'], '$\\alpha$-TIM')}; at one shot it is {one_txt}.")
    fs = glob.glob(os.path.join(ROOT, "results", "raw", "fair2", "*.npz"))
    std = [f for f in fs if "_std-" in f]
    cmp_ = [f for f in fs if "_std-" not in f]
    if len(std) >= 20 and len(cmp_) >= 22:
        mean = lambda L, m: 100 * float(np.mean([np.load(f)[m].astype(np.float64).mean() for f in L]))
        s_t, s_d, c_t, c_d = mean(std, "tim12"), mean(std, "dfid48"), mean(cmp_, "tim12"), mean(cmp_, "dfid48")
        R["fair2"] = dict(std_tim=s_t, std_dfid=s_d, cmp_tim=c_t, cmp_dfid=c_d, n_std=len(std), n_cmp=len(cmp_))
        macro("revFairText",
              f"the two heads {'tie' if abs(s_d - s_t) < 0.2 else 'differ by %.1f points' % (s_d - s_t)} on standard "
              f"benchmarks (DFI-D {s_d:.1f}, TIM-GD {s_t:.1f}; 5 shots, DINOv2 and CLIP) and DFI-D keeps a "
              f"{c_d - c_t:.1f}-point advantage on compound concepts ({c_d:.1f} against {c_t:.1f})")
    if Cc is not None:
        kc = [k for k in Cc.key if k[2] == 5]
        grp = {"rand": ([k for k in kc if k[1].startswith("synth")], "the eight random unions"),
               "nat": ([k for k in kc if not k[1].startswith("synth")], "the three natural compounds")}
        info = {}
        for g, (ks, gname) in grp.items():
            bt, bv = best_of(Cc, ks, TRA_BASE + IND_BASE)
            bd, bdv = best_of(Cc, ks, ["dfi_i", "dfi_l", "dfi_g", "dfi_d"])
            w, l, n = Cc.wl(ks, bd, "cal", bt, "cal")
            d = bdv - bv
            verb = ("exceeds" if d >= 0.3 and w > l else "ties" if abs(d) < 0.5 else "trails" if d < 0 else "exceeds")
            info[g] = (bt, bd, d, w, l, n, verb, gname)
        bt_all, bv_all = best_of(Cc, kc, TRA_BASE + IND_BASE)
        bd_all, bdv_all = best_of(Cc, kc, ["dfi_i", "dfi_l", "dfi_g", "dfi_d"])
        wa, la, na = Cc.wl(kc, bd_all, "cal", bt_all, "cal")
        part = lambda x, first: (f"{PLAIN[x[1]] + ' ' if first or x[1] != info['rand'][1] else ''}{x[6]} {PLAIN[x[0]]}, "
                                 + (f"the best baseline on {x[7]} ({sg(x[2])} points; {x[3]} significant wins and {x[4]} "
                                    f"losses in {x[5]} cells)" if first else
                                    f"the best on {x[7]} ({sg(x[2])}; {x[3]} wins, {x[4]} losses in {x[5]} cells)"))
        txt = part(info["rand"], True) + ", and " + part(info["nat"], False)
        if info["rand"][0] != info["nat"][0]:
            txt += "; no baseline is best on both"
        txt += (f", and over all compound cells {PLAIN[bd_all]} exceeds the best single baseline, {PLAIN[bt_all]}, by "
                f"{sg(bdv_all - bv_all)} points ({wa} wins, {la} losses)" if bdv_all > bv_all else
                f", and over all compound cells {PLAIN[bd_all]} is {abs(bdv_all - bv_all):.2f} points below "
                f"{PLAIN[bt_all]}")
        macro("revCmpVsText", txt + ".")
        macro("revBestCmpU", f"{abs(bdv_all - bv_all):.2f}")
        macro("revDeqGcmpOne", fmt(R.get("decomp_dfi_g_cmp", {}).get("dcal", np.nan), 1))
        worst = None
        for pr, _ in COMP:
            ks = [k for k in kc if k[1] == pr]
            for h in ("dfi_i", "dfi_g"):
                ze, ca = Cc.diff(ks, h, "zero", h, "inf"), Cc.diff(ks, h, "cal", h, "inf")
                gap = ca - max(0.0, ze)
                worst = gap if worst is None else min(worst, gap)
        R["end_cmp_worst"] = worst
        macro("revEndCmpText", "above both ends on every compound protocol" if worst > 0 else
              f"within {abs(worst):.2f} points of the better end on every compound protocol")
        sh = {m: R.get(f"cmpshift_{m}_All, calibra") for m in TRA_BASE + IND_BASE + ["dfi_i", "dfi_l", "dfi_g", "dfi_d"]}
        sh = {m: v for m, v in sh.items() if v is not None and not np.isnan(v)}
        if sh:
            bt_s = max((m for m in sh if not m.startswith("dfi")), key=sh.get)
            bd_s = max((m for m in sh if m.startswith("dfi")), key=sh.get)
            d = round(sh[bd_s], 1) - round(sh[bt_s], 1)
            rel_ = "remains level with" if abs(d) < 0.5 else ("stays above" if d > 0 else "falls below")
            macro("revShiftBestText", f"{PLAIN[bd_s]} {rel_} the best baseline ({sh[bd_s]:.1f} against {sh[bt_s]:.1f} for "
                                      f"{PLAIN[bt_s]})")


def write_macros():
    with open(os.path.join(PAPER, "numbers_rev.tex"), "w", encoding="utf-8") as fh:
        fh.write("% generated by code/make_rev.py\n")
        for k, v in sorted(M.items()):
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")


if __name__ == "__main__":
    C = Cells("main", extra=load_old_dsn())
    print(len(C.key), "main cells")
    have = lambda mode: len(glob.glob(os.path.join(ROOT, "results", "grid", mode, "*.npz"))) > 0
    Cc = Cells("compound", parse=parse_cmp) if have("compound") else None
    wrt("tab_decomp.tex", table_decomp(C, Cc))
    TRA = TRA_BASE + ["dfi_g", "dfi_d"]
    IND = ["ncc", "ncc_euc", "nn1", "logreg", "dsn", "imp", "fknn", "parzen", "dfi_i", "dfi_l"]
    for st in ("raw", "quot"):
        nm = "raw" if st == "raw" else "quotient"
        wrt(f"tab_trans5_{st}.tex", table_bench(C, 5, st, TRA, f"tab:trans5{st}",
            f"Transductive 5-shot accuracy (\\%), {nm} features, mean over five frozen encoders (1000 episodes each). "
            "Bold: best; average ranks of the cell means, ties at one decimal averaged."))
        wrt(f"tab_ind5_{st}.tex", table_bench(C, 5, st, IND, f"tab:ind5{st}",
            f"Inductive 5-shot accuracy (\\%), {nm} features, mean over five frozen encoders. NCC (Eucl.) is DFI-I at "
            "$T{=}\\infty$; Parzen is the first-order rule~\\eqref{eq:evidence} of the main paper."))
        wrt(f"tab_trans1_{st}.tex", table_bench(C, 1, st, TRA_BASE + ["dfi_p", "dfi_g", "dfi_d"], f"tab:trans1{st}",
            f"Transductive 1-shot accuracy (\\%), {nm} features, mean over five frozen encoders. With one support per class "
            "the Maslov mean is the identity: DFI-D coincides with TIM-GD and DFI-G has one component per class, so only "
            "the propagation head DFI-P dequantises."))
    if Cc is not None:
        CM = ["ncc_euc", "nn1", "logreg", "parzen", "dfi_i", "dfi_l", "ptmap", "lp", "tim", "dfi_g", "dfi_d"]
        try:
            Cs = Cells("compound", parse=parse_cmp, cal="calfine", ev="ev")
            Cr = Cells("compound", parse=parse_cmp, cal="calfine", ev="evfine")
            Cr2 = Cells("compound", parse=parse_cmp, cal="cal", ev="evfine")
            wrt("tab_shift.tex", table_shift(Cc, Cs, Cr, Cr2, ["dfi_i", "dfi_l", "dfi_g", "dfi_d", "lp", "tim"]))
            shift = (Cs, Cr, Cr2)
        except Exception as e:
            print("shift table skipped:", e)
            shift = None
        for K in (5, 10):
            if any(k[2] == K for k in Cc.key):
                wrt(f"tab_compound{K}_rev.tex", table_compound(Cc, K, CM, f"tab:compound{K}", compact=(K == 5),
                                                               shift=shift if K == 5 else None))
        if any(k[2] == 5 for k in Cc.key):
            wrt("tab_compound5_full.tex", table_compound(Cc, 5, CM, "tab:compound5full"))
    wrt("tab_curves.tex", table_curves(C, Cc))
    full = []
    TRA_F = ["softkm", "ptmap", "lp", "bdcspn", "laplacianshot", "tim", "dfi_p", "dfi_g", "dfi_d"]
    IND_F = ["ncc", "ncc_euc", "nn1", "logreg", "dsn", "imp", "knn", "fknn", "frnn", "parzen", "dfi_i", "dfi_l"]
    for st in ("raw", "quot"):
        for K in (1, 5):
            full.append(table_full(C, K, st, TRA_F, "transductive", f"tab:full_t_{st}{K}"))
        full.append(table_full(C, 5, st, IND_F, "inductive", f"tab:full_i_{st}5"))
    wrt("tab_full_rev.tex", "\n\n\\clearpage\n".join(full))
    if have("imb"):
        Ci = Cells("imb", parse=parse_imb)
        wrt("tab_imb.tex", table_imb(Ci, C, ["ptmap", "lp", "tim", "atim", "paddle", "dfi_p", "dfi_g", "dfi_gf",
                                             "dfi_gm", "dfi_d"]))
    if have("seeds"):
        Cs_ = Cells("seeds")
        wrt("tab_seeds_rev.tex", table_seeds(C, Cs_, ["ncc_euc", "nn1", "logreg", "parzen", "dfi_i", "ptmap", "lp",
                                                      "tim", "dfi_g", "dfi_p"],
                                            [("dfi_i", "ncc_euc"), ("dfi_g", "ptmap"), ("dfi_g", "lp"), ("dfi_g", "tim")]))
    Csh = None
    if have("shots"):
        Csh = Cells("shots")
        wrt("tab_shots.tex", table_shots(C, Csh))
    loc = locals()
    compute_macros(C, Cc, loc.get("Cs"), loc.get("Cr"), loc.get("Cr2"), loc.get("Ci"), loc.get("Cs_"), Csh)
    write_macros()
    json.dump(R, open(os.path.join(ROOT, "results", "rev.json"), "w"), indent=1, default=str)
    print(open(os.path.join(PAPER, "tab_decomp.tex")).read()[-1500:])
