"""Offline analysis of the full-grid logs (run_grid.py).

For every cell and method it applies the selection rules
  cal    argmax of the mean base-episode accuracy (ties -> first grid point, i.e. T = inf);
         if fewer than N calibration classes exist, the method's default setting (no calibration)
  safe   (DFI heads) Proposition 12: incumbent = best T = inf configuration; a finite-T configuration is accepted
         only if its class-level lower confidence bound on the paired gain is > 0 (level 0.05 / #candidates);
         incumbent whenever floor(C_cal / N) < 2
  inf    best T = inf configuration (the head's own valuation end, other hyper-parameters calibrated)
  zero   best T = 0 configuration (possibility end), when the grid has one
  oracle best grid point on the novel episodes (ceiling, not a method)
and returns per-episode novel accuracies, the selected configuration and the mean N_eff/K.
"""
import os, json, glob, math
import numpy as np
from scipy import stats

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "grid")
INF = float("inf")
DEFAULT = {"logreg": {"wd": 1e-3}, "imp": {"lam": 0.3}, "knn": {"k": 5}, "fknn": {"k": 5}, "softkm": {"tau": 0.1},
           "ptmap": {"lam": 10.0}, "lp": {"alpha": 0.8, "sigma": 0.1}, "bdcspn": {"tau": 0.1},
           "laplacianshot": {"lam": 0.3}, "tim": {"temp": 15.0}, "dfi_p": {"h": 1.0, "alpha": 0.8},
           "dfi_l": {"T": INF, "wd": 1e-3}, "dfi_g": {"T": INF, "tau": 0.1}, "dfi_d": {"T": INF, "temp": 15.0},
           "dfi_gf": {"T": INF, "tau": 0.1}, "dfi_gm": {"T": INF, "tau": 0.1, "mass_alpha": INF},
           "atim": {"alpha": 2.0}, "paddle": {"lam": 1.0, "beta": 10.0}}
LOGIC = {"parzen": "T", "dfi_i": "T", "owa2": "T", "boltz2": "T", "maslov_n": "T", "dfi_l": "T", "dfi_g": "T",
         "dfi_d": "T", "dfi_gf": "T", "dfi_gm": "T", "dfi_p": "h"}
DFI = ("dfi_i", "dfi_l", "dfi_g", "dfi_d", "dfi_p", "dfi_gm", "dfi_gf", "parzen", "owa2", "boltz2", "maslov_n")


def _val(v):
    return INF if v == "inf" else v


def load_cell(path):
    z = np.load(path + ".npz")
    meta = json.load(open(path + ".json"))
    ids = np.load(path + "_ids.npz")
    grids = {m: [{k: _val(v) for k, v in kw.items()} for kw in g] for m, g in meta["grids"].items()}
    return z, meta, ids, grids


def is_end(kw, m, which):
    key = LOGIC.get(m)
    if key is None:
        return False
    v = kw.get(key)
    if m == "dfi_p":
        return (v == 1.0) if which == "inf" else (v == 0.0)
    return math.isinf(v) if which == "inf" else (v == 0.0)


def lcb_classlevel(pc_g, pc_0, cid, level):
    """Class-level t lower bound of the paired gain of grid point g over the incumbent."""
    d = (pc_g.astype(np.float64) - pc_0.astype(np.float64))
    cls = np.unique(cid)
    gc = np.array([d[cid == c].mean() for c in cls])
    if len(gc) < 2:
        return -np.inf, float(d.mean())
    se = gc.std(ddof=1) / np.sqrt(len(gc))
    t = stats.t.ppf(1 - level, len(gc) - 1)
    return float(gc.mean() - t * se), float(d.mean())


def select(z, meta, ids, grids, m, cal="cal", ev="ev", N=5, delta=0.05, fallback=True):
    """Returns {rule: (grid index or None, per-episode novel accuracy array)}."""
    g = grids[m]
    if f"{m}|{ev}|acc" not in z:
        return {}
    A_ev = z[f"{m}|{ev}|acc"].astype(np.float32)
    A_cal = z[f"{m}|{cal}|acc"].astype(np.float32).mean(1)
    Ncal = meta["sets"][cal]["N"]
    out = {}
    if fallback and Ncal < N:
        d = DEFAULT.get(m, {})
        cand = [i for i, kw in enumerate(g) if all((kw.get(k) == v) or (isinstance(v, float) and math.isinf(v) and
                                                    math.isinf(kw.get(k, 0.0))) for k, v in d.items())]
        ib = cand[0] if cand else 0
        out["cal"] = ib
    else:
        out["cal"] = int(np.argmax(A_cal))
    inf_idx = [i for i, kw in enumerate(g) if is_end(kw, m, "inf")]
    zero_idx = [i for i, kw in enumerate(g) if is_end(kw, m, "zero")]
    if inf_idx:
        out["inf"] = inf_idx[int(np.argmax(A_cal[inf_idx]))] if not (fallback and Ncal < N) else out["cal"]
    if zero_idx:
        out["zero"] = zero_idx[int(np.argmax(A_cal[zero_idx]))]
    out["oracle"] = int(np.argmax(A_ev.mean(1)))
    if m in DFI and inf_idx:
        i0 = out["inf"]
        cid = ids[cal] if cal in ids.files else None
        k = len(np.unique(cid)) // N if cid is not None else 0
        if (fallback and Ncal < N) or k < 2 or f"{m}|{cal}|pc" not in z:
            out["safe"] = i0
        else:
            pc = z[f"{m}|{cal}|pc"]
            key = LOGIC[m]
            other = {k: v for k, v in g[i0].items() if k != key}
            # candidates: the logic only, other hyper-parameters fixed at the incumbent's calibrated values
            cands = [i for i in range(len(g)) if i not in inf_idx and all(g[i].get(k) == v for k, v in other.items())]
            best, bgain = i0, 0.0
            for i in cands:
                L, gain = lcb_classlevel(pc[i], pc[i0], cid, delta / max(1, len(cands)))
                if L > 0 and gain > bgain:
                    best, bgain = i, gain
            out["safe"] = best
    res = {}
    for r, i in out.items():
        ne = z.get(f"{m}|{ev}|neff")
        res[r] = {"idx": i, "kw": g[i], "acc": A_ev[i], "neff": (float(np.nanmean(ne[i].astype(np.float32)))
                                                           if ne is not None else float("nan"))}
    return res


def cell_paths(mode):
    return sorted(p[:-4] for p in glob.glob(os.path.join(ROOT, mode, "*.npz")) if not p.endswith("_ids.npz"))


def parse_main(tag):
    """dinov2_cifar100_N5K5_raw_s0 -> (bb, ds, N, K, st, seed)"""
    p = os.path.basename(tag).split("_")
    bb, ds = p[0], p[1]
    nk = p[2]; N = int(nk[1:nk.index("K")]); K = int(nk[nk.index("K") + 1:])
    return bb, ds, N, K, p[3], int(p[4][1:])


def ci95(a):
    a = np.asarray(a, np.float64)
    return 100 * a.mean(), 100 * 1.96 * a.std(ddof=1) / np.sqrt(len(a))


def wilcoxon_sign(a, b, alpha=0.05):
    """+1 / -1 / 0 for a significantly better / worse / tied (two-sided paired Wilcoxon, per-episode)."""
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    if np.allclose(d, 0):
        return 0
    try:
        p = stats.wilcoxon(d, zero_method="zsplit").pvalue
    except ValueError:
        return 0
    return 0 if p >= alpha else (1 if d.mean() > 0 else -1)


def grid_means(mode, ev="ev", cal="cal"):
    """{tag: {method: (base mean acc per grid point, novel mean acc per grid point, grid)}}"""
    out = {}
    for path in cell_paths(mode):
        z, meta, ids, grids = load_cell(path)
        d = {}
        for m, g in grids.items():
            if f"{m}|{ev}|acc" in z and f"{m}|{cal}|acc" in z:
                d[m] = (z[f"{m}|{cal}|acc"].astype(np.float32).mean(1), z[f"{m}|{ev}|acc"].astype(np.float32).mean(1), g)
        out[os.path.basename(path)] = d
    return out


def summarise(mode, methods=None, rules=("cal", "safe", "inf", "zero", "oracle"), cal="cal", ev="ev", fallback=True):
    """{tag: {method: {rule: {...}}}} for every cell of a mode."""
    out = {}
    for path in cell_paths(mode):
        z, meta, ids, grids = load_cell(path)
        ms = methods or list(grids)
        N = meta["sets"][ev]["N"]
        out[os.path.basename(path)] = {m: {r: v for r, v in select(z, meta, ids, grids, m, cal=cal, ev=ev, N=N,
                                                                   fallback=fallback).items() if r in rules}
                                       for m in ms if m in grids}
    return out


if __name__ == "__main__":
    S = summarise("main")
    for tag, d in list(S.items())[:4]:
        print(tag, {m: {r: round(100 * float(v["acc"].mean()), 1) for r, v in rr.items()} for m, rr in d.items()
                    if m in ("ncc", "ncc_euc", "dfi_i", "ptmap", "dfi_g", "tim", "dfi_d", "lp", "dfi_p")})
