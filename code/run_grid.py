"""Full-grid logging: the experiments of the paper.

Every method is evaluated at EVERY point of its grid on every episode set of a cell (base calibration episodes,
novel evaluation episodes, and for compound protocols also fine-class episodes for the topology-shift test).
Per-class accuracies are stored for calibration sets (class-level statistics, safe selection) and per-episode
accuracies for evaluation sets, together with N_eff/K and Sinkhorn residuals where available. Selection rules
(argmax, safe paired selection, fixed defaults, oracles) are applied offline by analyse_grid.py.

Episodes use the same seeds as run_main.py / run_compound.py / run_extra.py, so cells are paired with the results
of those drivers (DSN baseline, equal-budget tuning).
Output: results/grid/<mode>/<tag>.npz, <tag>.json (grids, set sizes) and <tag>_ids.npz (episode class ids)

modes
  main      standard benchmarks (raw + quot), 5-way 1/5-shot, all methods
  compound  compound protocols, K = 5, 10; sets cal / ev (compound) and calfine / evfine (fine classes)
  imb       Dirichlet(2) query proportions, 1/5-shot (Omniglot 5-shot infeasible)
  shots     K in {2, 3, 10, 20} and N in {10, 20} (5-shot), raw features
  seeds     extra class splits (K = 5, raw + quot)
"""
import os, sys, json, time, argparse, math
import numpy as np
import torch
from fsl.data import (load_features, split_labels, episodes, episodes_imbalanced, Feats, DATASETS,
                      synth_compounds, coarse_labels, components)
from fsl import methods as M

torch.backends.cuda.matmul.allow_tf32 = False
INF = M.INF
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "grid")
FUN = {**M.INDUCTIVE, **M.TRANSDUCTIVE}

TI = (INF, 0.5, 0.3, 0.2, 0.1, 0.05, 0.03, 0.02, 0.01, 0.0)       # inductive logics
TOWA = (INF, 8.0, 4.0, 2.0, 1.0, 0.5, 0.3, 0.2, 0.1, 0.0)        # OWA rank scale (dimensionless)
TL = (INF, 0.3, 0.1, 0.05, 0.02)
TG = (INF, 0.3, 0.1, 0.05, 0.02, 0.01, 0.005, 0.0)
TD = (INF, 0.3, 0.1, 0.05, 0.02)
GRID = {
    "ncc": [{}], "ncc_euc": [{}], "nn1": [{}], "frnn": [{}],
    "logreg": [{"wd": w} for w in (1e-4, 1e-3, 1e-2)],
    "imp": [{"lam": l} for l in (0.2, 0.3, 0.5)],
    "knn": [{"k": k} for k in (3, 5, 7, 10)],
    "fknn": [{"k": k} for k in (3, 5, 7, 10)],
    "parzen": [{"T": t} for t in TI],
    "dfi_i": [{"T": t} for t in TI],
    "owa2": [{"T": t} for t in TOWA],
    "boltz2": [{"T": t} for t in TI],
    "dfi_l": [{"T": t, "wd": w} for t in TL for w in (1e-4, 1e-3, 1e-2)],
    "softkm": [{"tau": t} for t in (0.05, 0.1, 0.2)],
    "ptmap": [{"lam": l} for l in (5.0, 10.0, 20.0)],
    "lp": [{"alpha": a, "sigma": s} for s in (0.05, 0.1, 0.2) for a in (0.5, 0.8, 0.95)],
    "bdcspn": [{"tau": t} for t in (0.05, 0.1, 0.2)],
    "laplacianshot": [{"lam": l} for l in (0.1, 0.3, 1.0)],
    "tim": [{"temp": t} for t in (10.0, 15.0, 25.0)],
    "dfi_p": [{"h": h, "alpha": a} for h in (1.0, 0.5, 0.25, 0.1, 0.0) for a in (0.5, 0.8, 0.95)],
    "dfi_g": [{"T": t, "tau": u} for t in TG for u in (0.05, 0.1)],
    "dfi_d": [{"T": t, "temp": g} for t in TD for g in (10.0, 15.0, 25.0)],
    # imbalance-only heads
    "dfi_gf": [{"T": t, "tau": u} for t in TG for u in (0.05, 0.1)],
    "dfi_gm": [{"T": t, "tau": u, "mass_alpha": a} for t in (INF, 0.1, 0.05, 0.02) for u in (0.05, 0.1)
               for a in (1.0, 2.0, 10.0, INF)],
    "atim": [{"alpha": a} for a in (2.0, 5.0, 10.0)],
    "paddle": [{"lam": l, "beta": b} for l in (0.5, 1.0, 2.0) for b in (5.0, 10.0, 20.0)],
    "maslov_n": [{"T": t} for t in TI if t != 0],          # self-normalised first-order rule (ablation)
}
# with one support per class the Maslov mean is the identity: only the T = inf member is evaluated
ONE_SHOT_INERT = {"parzen", "dfi_i", "owa2", "boltz2", "dfi_l", "dfi_d", "maslov_n"}
MAIN = ["ncc", "ncc_euc", "nn1", "logreg", "imp", "knn", "fknn", "frnn", "parzen", "dfi_i", "maslov_n", "owa2", "boltz2",
        "dfi_l", "softkm", "ptmap", "lp", "bdcspn", "laplacianshot", "tim", "dfi_p", "dfi_g", "dfi_d"]
IMB = ["ncc", "nn1", "softkm", "ptmap", "lp", "tim", "atim", "paddle", "dfi_p", "dfi_g", "dfi_gf", "dfi_gm", "dfi_d"]


def grid_for(m, K):
    g = GRID[m]
    if K == 1 and m in ONE_SHOT_INERT:
        g = [kw for kw in g if math.isinf(kw.get("T", INF))]
    if K == 1 and m == "dfi_g":
        g = [kw for kw in g if math.isinf(kw["T"])]
    return g


def run_set(fn, kw, Fe, eps, N, chunk):
    """Per-class accuracy (E, N), per-episode accuracy (E,), N_eff/K (E,) or None, Sinkhorn residual or None."""
    S, Ys, Qi, Yq = eps
    pc, pe, ne, rs = [], [], [], []
    for a in range(0, len(S), chunk):
        Fs, ys, Fq, yq = Fe.batch(S[a:a + chunk], Ys[a:a + chunk], Qi[a:a + chunk], Yq[a:a + chunk])
        st = {}
        with torch.no_grad():
            sc = fn(Fs, Fq, N, stats=st, **kw)
        ok = (sc.argmax(-1) == yq).float()
        oh = torch.nn.functional.one_hot(yq, N).float()
        pc.append(((ok[..., None] * oh).sum(1) / oh.sum(1).clamp_min(1)).cpu().numpy())
        pe.append(ok.mean(1).cpu().numpy())
        if "neff" in st:
            ne.append(st["neff"].float().cpu().numpy())
        if "resid" in st:
            rs.append(st["resid"].float().cpu().numpy())
    cat = lambda L: np.concatenate(L) if L else None
    return cat(pc), cat(pe), cat(ne), cat(rs)


def log_cell(path, sets, methods, K, chunk=250):
    """sets: {name: (Feats, episodes, N)}. Saves one npz per cell."""
    out, meta = {}, {"grids": {}, "sets": {}}
    for name, (Fe, eps, N) in sets.items():
        meta["sets"][name] = {"N": N, "n": int(len(eps[0]))}
    for m in methods:
        g = grid_for(m, K)
        meta["grids"][m] = [{k: (str(v) if isinstance(v, float) and (math.isinf(v)) else v) for k, v in kw.items()}
                            for kw in g]
        for name, (Fe, eps, N) in sets.items():
            ch = max(10, chunk // max(1, (N // 5) ** 2)) if m == "dfi_p" else chunk
            PC, PE, NE, RS = [], [], [], []
            for kw in g:
                pc, pe, ne, rs = run_set(FUN[m], kw, Fe, eps, N, ch)
                PC.append(pc); PE.append(pe)
                NE.append(ne if ne is not None else np.full(len(pe), np.nan, np.float32))
                if rs is not None:
                    RS.append(rs)
            out[f"{m}|{name}|acc"] = np.stack(PE).astype(np.float16)
            if name.startswith("cal"):
                out[f"{m}|{name}|pc"] = np.stack(PC).astype(np.float16)
            if not all(np.isnan(x).all() for x in NE):
                out[f"{m}|{name}|neff"] = np.stack(NE).astype(np.float16)
            if RS:
                out[f"{m}|{name}|resid"] = np.stack(RS).astype(np.float16)
    np.savez_compressed(path + ".npz", **out)
    json.dump(meta, open(path + ".json", "w"))


def class_ids(lab, eps):
    S = eps[0]
    N = eps[1].max() + 1
    K = S.shape[1] // N
    return lab[S[:, ::K]].astype(np.int32)


def cells_main(a):
    for seed in a.seeds:
        for bb in a.backbones:
            for ds in a.datasets:
                for K in a.shots:
                    for st in a.settings:
                        yield ("main", bb, ds, K, st, seed)


def build_main(bb, ds, K, st, seed, N=5, n_cal=200, n_ev=1000):
    X, y = load_features(ds, bb)
    base, nov = split_labels(y, seed=seed)
    raw = Feats(X, base)
    if st == "raw":
        Fcal, cal_idx, Fev = raw, base, raw
    else:
        rng = np.random.RandomState(seed + 7)
        bcls = rng.permutation(np.unique(y[base]))
        A = np.isin(y, bcls[: len(bcls) // 2]); A_idx = np.where(A)[0]
        cal_idx = base[~np.isin(base, A_idx)]
        Fcal = raw.quotient(A_idx, y[A_idx])
        Fev = raw.quotient(base, y[base])
    Ncal = min(N, len(np.unique(y[cal_idx])))
    cal = episodes(y, cal_idx, Ncal, K, 15, n_cal, seed=seed + 11)
    ev = episodes(y, nov, N, K, 15, n_ev, seed=seed + 1)
    return {"cal": (Fcal, cal, Ncal), "ev": (Fev, ev, N)}, {"cal": class_ids(y, cal)}


def build_compound(pr, bb, K, seed=0):
    from run_compound import compound
    X, lab = compound(pr, bb, seed)
    if pr.startswith("synth"):
        fine = load_features(pr[5:].split(":")[1], bb)[1]
    elif pr == "cifar_super":
        fine = load_features("cifar100", bb)[1]
    elif pr == "omni_alpha":
        fine = load_features("omniglot", bb)[1]
    else:                                    # Office-Home: fine class = (category, domain)
        dom = components("officehome", lab)
        fine = lab * 10 + dom
    keep = np.where(lab >= 0)[0]
    b, n = split_labels(lab[keep], seed=seed)
    base, nov = keep[b], keep[n]
    Fe = Feats(X, base)
    Ncal = min(5, len(np.unique(lab[base])))
    sets = {"cal": (Fe, episodes(lab, base, Ncal, K, 15, 200, seed=seed + 11), Ncal),
            "ev": (Fe, episodes(lab, nov, 5, K, 15, 1000, seed=seed + 1), 5)}
    finel = np.where(lab >= 0, fine, -1)
    sets["calfine"] = (Fe, episodes(finel, base, 5, K, 15, 200, seed=seed + 13), 5)
    sets["evfine"] = (Fe, episodes(finel, nov, 5, K, 15, 1000, seed=seed + 3), 5)
    return sets, {"cal": class_ids(lab, sets["cal"][1]), "calfine": class_ids(finel, sets["calfine"][1])}


def build_imb(bb, ds, K):
    X, y = load_features(ds, bb)
    base, nov = split_labels(y, seed=0)
    Fe = Feats(X, base)
    cal = episodes_imbalanced(y, base, 5, K, 15, 200, seed=11)
    ev = episodes_imbalanced(y, nov, 5, K, 15, 1000, seed=1)
    return {"cal": (Fe, cal, 5), "ev": (Fe, ev, 5)}, {"cal": class_ids(y, cal)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--backbones", default="dinov2,clip,dino,vitsup,rn50")
    ap.add_argument("--shots", default="1,5")
    ap.add_argument("--ways", default="5")
    ap.add_argument("--settings", default="raw,quot")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--methods", default="")
    ap.add_argument("--protocols", default="synth2:cifar100,synth3:cifar100,synth2:dtd,synth3:dtd,synth2:gtsrb,"
                                           "synth3:gtsrb,synth2:resisc45,synth3:resisc45,cifar_super,omni_alpha,"
                                           "officehome")
    a = ap.parse_args()
    a.backbones = a.backbones.split(","); a.datasets = a.datasets.split(",")
    a.shots = [int(k) for k in a.shots.split(",")]; a.settings = a.settings.split(",")
    a.seeds = [int(s) for s in a.seeds.split(",")]; ways = [int(w) for w in a.ways.split(",")]
    out_dir = os.path.join(ROOT, a.mode); os.makedirs(out_dir, exist_ok=True)
    jobs = []
    if a.mode in ("main", "seeds", "shots"):
        meths = a.methods.split(",") if a.methods else MAIN
        for seed in a.seeds:
            for bb in a.backbones:
                for ds in a.datasets:
                    for N in ways:
                        for K in a.shots:
                            for st in a.settings:
                                tag = f"{bb}_{ds}_N{N}K{K}_{st}_s{seed}"
                                jobs.append((tag, lambda bb=bb, ds=ds, K=K, st=st, seed=seed, N=N:
                                             build_main(bb, ds, K, st, seed, N=N), meths, K))
    elif a.mode == "compound":
        meths = a.methods.split(",") if a.methods else MAIN
        for bb in a.backbones:
            for pr in a.protocols.split(","):
                for K in a.shots:
                    tag = f"{bb}_{pr.replace(':', '-')}_K{K}"
                    jobs.append((tag, lambda pr=pr, bb=bb, K=K: build_compound(pr, bb, K), meths, K))
    elif a.mode == "imb":
        meths = a.methods.split(",") if a.methods else IMB
        for bb in a.backbones:
            for ds in a.datasets:
                for K in a.shots:
                    if ds == "omniglot" and K > 1:
                        continue
                    tag = f"{bb}_{ds}_K{K}"
                    jobs.append((tag, lambda bb=bb, ds=ds, K=K: build_imb(bb, ds, K), meths, K))
    for tag, build, meths, K in jobs:
        path = os.path.join(out_dir, tag)
        if os.path.exists(path + ".npz"):
            continue
        t0 = time.time()
        try:
            sets, ids = build()
        except AssertionError as e:
            print(f"skip {tag}: {e}", flush=True)
            continue
        log_cell(path, sets, meths, K)
        np.savez_compressed(path + "_ids.npz", **ids)
        z = np.load(path + ".npz")
        summ = " ".join(f"{m}={100 * z[f'{m}|ev|acc'].astype(np.float32).mean(1).max():.1f}" for m in meths
                        if f"{m}|ev|acc" in z)
        print(f"{tag:36s} (oracle-best) {summ} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
