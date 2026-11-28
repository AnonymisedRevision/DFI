"""Extra experiments.

imbalance : realistic transduction, Dirichlet(2) query proportions; methods calibrated on base episodes drawn
            with the same imbalance. Output results/raw/imbalance/<bb>_<ds>_K<k>.npz
ncal      : calibration-size study (Theorem 11): per-episode accuracies of DFI-I / DFI-G on every grid point for
            1000 base and 1000 novel episodes; random calibration subsets of size n -> regret of the selected logic.
fair      : fixed-logic DFI (no calibration) and TIM-GD with an enlarged grid. Output results/raw/fair/...
fair2     : equal tuning effort, TIM-GD (12 settings) against DFI-D (48 settings), 5 shots, standard and compound
            protocols (the paper's tuning-effort paragraph). Output results/raw/fair2/<bb>_<protocol>_K5.npz
The paper uses fair2 only; imbalance, ncal and fair are superseded by run_grid.py imb and run_checks2.py ncal.
"""
import os, sys, json, time, argparse
import numpy as np
import torch
from fsl.data import load_features, split_labels, episodes, episodes_imbalanced, Feats, DATASETS
from fsl import methods as M
from run_main import GRIDS, FUN, evaluate

torch.backends.cuda.matmul.allow_tf32 = False
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
INF = M.INF


def calibrate(m, grid, Fe, cal, N):
    best, bkw = -1, grid[0]
    for kw in grid:
        a = evaluate(FUN[m], kw, Fe, cal, N).mean()
        if a > best:
            best, bkw = a, kw
    return bkw


def run_imbalance(bbs, dss, shots):
    out = os.path.join(RES, "raw", "imbalance"); os.makedirs(out, exist_ok=True)
    FUN["maslov_t_free"] = lambda Fs, Fq, N, **kw: M.maslov_trans(Fs, Fq, N, balanced=False, **kw)
    GR = {"ptmap": GRIDS["ptmap"], "lp": GRIDS["lp"], "tim": GRIDS["tim"], "maslov_t": GRIDS["maslov_t"],
          "maslov_t_free": GRIDS["maslov_t"], "maslov_d": GRIDS["maslov_d"], "softkm": GRIDS["softkm"]}
    for bb in bbs:
        for ds in dss:
            for K in shots:
                f = os.path.join(out, f"{bb}_{ds}_K{K}.npz")
                if os.path.exists(f):
                    continue
                t0 = time.time()
                X, y = load_features(ds, bb)
                base, nov = split_labels(y, seed=0)
                Fe = Feats(X, base)
                cal = episodes_imbalanced(y, base, 5, K, 15, 200, seed=11)
                ev = episodes_imbalanced(y, nov, 5, K, 15, 1000, seed=1)
                res, ch = {}, {}
                for m, g in GR.items():
                    kw = calibrate(m, g, Fe, cal, 5)
                    res[m] = evaluate(FUN[m], kw, Fe, ev, 5)
                    ch[m] = {k: str(v) for k, v in kw.items()}
                np.savez(f, **res); json.dump(ch, open(f[:-4] + ".json", "w"))
                print(f"imb {bb} {ds} K={K} " + " ".join(f"{m}={100*v.mean():.1f}" for m, v in res.items()) +
                      f" ({time.time()-t0:.0f}s)", flush=True)


def run_ncal(bbs, dss, K=5, reps=300):
    out = {}
    for bb in bbs:
        for ds in dss:
            X, y = load_features(ds, bb)
            base, nov = split_labels(y, seed=0)
            Fe = Feats(X, base)
            cal = episodes(y, base, min(5, len(np.unique(y[base]))), K, 15, 1000, seed=31)
            ev = episodes(y, nov, 5, K, 15, 1000, seed=1)
            Ncal = min(5, len(np.unique(y[base])))
            for m in ("maslov", "maslov_t"):
                grid = GRIDS[m]
                A_cal = np.stack([evaluate(FUN[m], kw, Fe, cal, Ncal) for kw in grid])   # (G, 1000)
                A_ev = np.stack([evaluate(FUN[m], kw, Fe, ev, 5) for kw in grid]).mean(1)  # (G,)
                rng = np.random.RandomState(0)
                reg = {}
                for n in (5, 10, 25, 50, 100, 200, 400):
                    r = []
                    for _ in range(reps):
                        sub = rng.choice(1000, n, replace=False)
                        g = int(A_cal[:, sub].mean(1).argmax())
                        r.append(100 * (A_ev.max() - A_ev[g]))
                    reg[n] = (float(np.mean(r)), float(np.percentile(r, 90)))
                out[f"{bb}_{ds}_{m}"] = {"regret": reg, "oracle": float(100 * A_ev.max()),
                                         "fixed_inf": float(100 * A_ev[0])}
                print("ncal", bb, ds, m, reg, flush=True)
    json.dump(out, open(os.path.join(RES, "ncal.json"), "w"), indent=1)


def run_fair(bbs, dss, shots):
    out = os.path.join(RES, "raw", "fair"); os.makedirs(out, exist_ok=True)
    big_tim = [{"temp": t, "l_cond": c, "l_ce": e} for t in (10.0, 15.0, 25.0) for c in (0.1, 0.3) for e in (0.1, 0.5)]
    for bb in bbs:
        for ds in dss:
            for K in shots:
                f = os.path.join(out, f"{bb}_{ds}_K{K}.npz")
                if os.path.exists(f):
                    continue
                X, y = load_features(ds, bb)
                base, nov = split_labels(y, seed=0)
                Fe = Feats(X, base)
                cal = episodes(y, base, min(5, len(np.unique(y[base]))), K, 15, 200, seed=11)
                ev = episodes(y, nov, 5, K, 15, 1000, seed=1)
                Ncal = min(5, len(np.unique(y[base])))
                res = {"tim_big": evaluate(FUN["tim"], calibrate("tim", big_tim, Fe, cal, Ncal), Fe, ev, 5),
                       "dfig_fixed": evaluate(FUN["maslov_t"], {"T": 0.1, "tau": 0.05}, Fe, ev, 5),
                       "dfig_inf": evaluate(FUN["maslov_t"], {"T": INF, "tau": 0.05}, Fe, ev, 5),
                       "dfid_fixed": evaluate(FUN["maslov_d"], {"T": 0.3, "temp": 10.0}, Fe, ev, 5),
                       "dfid_inf": evaluate(FUN["maslov_d"], {"T": INF, "temp": 10.0}, Fe, ev, 5),
                       "dfii_fixed": evaluate(FUN["maslov"], {"T": 0.1}, Fe, ev, 5)}
                np.savez(f, **res)
                print(f"fair {bb} {ds} K={K} " + " ".join(f"{m}={100*v.mean():.1f}" for m, v in res.items()), flush=True)


def run_fair2(bbs):
    """Equal tuning effort: TIM-GD with a 12-point grid and DFI-D with a 48-point grid (logic x the same 12 TIM
    settings), 5 shots, on the standard raw cells and on the compound protocols."""
    from run_compound import compound
    from fsl.data import synth_compounds
    out = os.path.join(RES, "raw", "fair2"); os.makedirs(out, exist_ok=True)
    tim12 = [{"temp": t, "l_cond": c, "l_ce": e} for t in (10.0, 15.0, 25.0) for c in (0.1, 0.3) for e in (0.1, 0.5)]
    dfid48 = [dict(T=T, **g) for T in (INF, 0.3, 0.1, 0.05) for g in tim12]
    protos = [f"std:{d}" for d in DATASETS] + ["synth2:cifar100", "synth3:cifar100", "synth2:dtd", "synth3:dtd",
                                                "synth2:gtsrb", "synth3:gtsrb", "synth2:resisc45", "synth3:resisc45",
                                                "cifar_super", "omni_alpha", "officehome"]
    for bb in bbs:
        for pr in protos:
            f = os.path.join(out, f"{bb}_{pr.replace(':', '-')}_K5.npz")
            if os.path.exists(f):
                continue
            t0 = time.time()
            if pr.startswith("std:"):
                X, lab = load_features(pr[4:], bb)
                keep = np.arange(len(lab))
            else:
                X, lab = compound(pr, bb)
                keep = np.where(lab >= 0)[0]
            b, n = split_labels(lab[keep], seed=0)
            base, nov = keep[b], keep[n]
            Fe = Feats(X, base)
            Ncal = min(5, len(np.unique(lab[base])))
            cal = episodes(lab, base, Ncal, 5, 15, 200, seed=11)
            ev = episodes(lab, nov, 5, 5, 15, 1000, seed=1)
            res = {"tim12": evaluate(FUN["tim"], calibrate("tim", tim12, Fe, cal, Ncal), Fe, ev, 5),
                   "dfid48": evaluate(FUN["maslov_d"], calibrate("maslov_d", dfid48, Fe, cal, Ncal), Fe, ev, 5)}
            np.savez(f, **res)
            print(f"fair2 {bb} {pr} " + " ".join(f"{m}={100*v.mean():.1f}" for m, v in res.items()) +
                  f" ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    ap.add_argument("--backbones", default="dinov2,clip")
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--shots", default="1,5")
    a = ap.parse_args()
    bbs, dss, shots = a.backbones.split(","), a.datasets.split(","), [int(k) for k in a.shots.split(",")]
    if a.mode == "imbalance":
        run_imbalance(bbs, dss, shots)
    elif a.mode == "ncal":
        run_ncal(bbs, dss)
    elif a.mode == "fair":
        run_fair(bbs, dss, shots)
    elif a.mode == "fair2":
        run_fair2(bbs)
