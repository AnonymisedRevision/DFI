"""Main experiment: standard few-shot benchmarks, inductive + transductive, raw (CL2N) and quotient features.

Hyper-parameters of EVERY method are calibrated on episodes drawn from base classes only (never on novel
classes), from a small grid. In the 'quot' setting the quotient used for calibration is fitted on one half of the
base classes and calibration episodes are drawn from the other half (no optimism); evaluation uses the quotient
fitted on all base classes. Output: results/raw/main/<bb>_<ds>_K<k>_<setting>.npz  (+ .json with choices)
"""
import os, sys, json, time, argparse
import numpy as np
import torch
from fsl.data import load_features, split_labels, episodes, Feats, DATASETS
from fsl import methods as M

torch.backends.cuda.matmul.allow_tf32 = False
INF = M.INF
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "raw", "main")

GRIDS = {
    "ncc": [{}], "nn1": [{}], "dsn": [{}],
    "logreg": [{"wd": w} for w in (1e-4, 1e-3, 1e-2)],
    "imp": [{"lam": l} for l in (0.2, 0.3, 0.5)],
    "maslov": [{"T": t} for t in (INF, 0.3, 0.1, 0.05, 0.03)],
    "maslov_n": [{"T": t} for t in (INF, 0.3, 0.1, 0.05, 0.03)],
    "softkm": [{"tau": t} for t in (0.05, 0.1, 0.2)],
    "ptmap": [{"lam": l} for l in (5.0, 10.0, 20.0)],
    "lp": [{"alpha": a} for a in (0.5, 0.8, 0.95)],
    "bdcspn": [{"tau": t} for t in (0.05, 0.1, 0.2)],
    "laplacianshot": [{"lam": l} for l in (0.1, 0.3, 1.0)],
    "tim": [{"temp": t} for t in (10.0, 15.0, 25.0)],
    "maslov_t": [{"T": t, "tau": u} for t in (INF, 0.3, 0.1, 0.05) for u in (0.05, 0.1)],
    "maslov_d": [{"T": t, "temp": g} for t in (INF, 0.3, 0.1, 0.05) for g in (10.0, 15.0, 25.0)],
    "maslov_lr": [{"T": t, "wd": w} for t in (INF, 0.3, 0.1, 0.05) for w in (1e-4, 1e-3, 1e-2)],
}
FUN = {**M.INDUCTIVE, **M.TRANSDUCTIVE}


def evaluate(fn, kw, Fe, eps, N, chunk=250):
    S, Ys, Qi, Yq = eps
    accs = []
    for a in range(0, len(S), chunk):
        Fs, ys, Fq, yq = Fe.batch(S[a:a + chunk], Ys[a:a + chunk], Qi[a:a + chunk], Yq[a:a + chunk])
        with torch.no_grad():
            sc = fn(Fs, Fq, N, **kw)
        accs.append((sc.argmax(-1) == yq).float().mean(1).cpu().numpy())
    return np.concatenate(accs)


def run_cell(ds, bb, K, setting, methods, n_cal=200, n_ev=1000, seed=0):
    X, y = load_features(ds, bb)
    base, nov = split_labels(y, seed=seed)
    raw = Feats(X, base)
    if setting == "raw":
        Fcal, cal_idx, Fev = raw, base, raw
    else:
        rng = np.random.RandomState(seed + 7)
        bcls = rng.permutation(np.unique(y[base]))
        A = np.isin(y, bcls[: len(bcls) // 2]); A_idx = np.where(A)[0]
        B_idx = base[~np.isin(base, A_idx)]
        Fcal, cal_idx = raw.quotient(A_idx, y[A_idx]), B_idx
        Fev = raw.quotient(base, y[base])
    n_cal_cls = len(np.unique(y[cal_idx]))
    Ncal = min(5, n_cal_cls)
    cal = episodes(y, cal_idx, Ncal, K, 15, n_cal, seed=seed + 11)
    ev = episodes(y, nov, 5, K, 15, n_ev, seed=seed + 1)
    res, choice = {}, {}
    for m in methods:
        grid = GRIDS[m]
        if K == 1 and m in ("maslov", "maslov_n", "imp", "dsn"):
            grid = grid[:1]                       # identical for a single support
        best, bkw = -1, grid[0]
        if len(grid) > 1:
            for kw in grid:
                a = evaluate(FUN[m], kw, Fcal, cal, Ncal).mean()
                if a > best:
                    best, bkw = a, kw
        res[m] = evaluate(FUN[m], bkw, Fev, ev, 5)
        choice[m] = {k: (str(v) if isinstance(v, float) and np.isinf(v) else v) for k, v in bkw.items()}
    return res, choice


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--backbones", default="dinov2,clip,dino,vitsup,rn50")
    ap.add_argument("--shots", default="1,5")
    ap.add_argument("--settings", default="raw,quot")
    ap.add_argument("--methods", default=",".join(GRIDS))
    ap.add_argument("--n_ev", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    out_dir = a.out
    os.makedirs(out_dir, exist_ok=True)
    methods = a.methods.split(",")
    for bb in a.backbones.split(","):
        for ds in a.datasets.split(","):
            for K in [int(k) for k in a.shots.split(",")]:
                for st in a.settings.split(","):
                    tag = f"{bb}_{ds}_K{K}_{st}" + (f"_s{a.seed}" if a.seed else "")
                    f = os.path.join(out_dir, tag + ".npz")
                    if os.path.exists(f):
                        continue
                    t0 = time.time()
                    res, choice = run_cell(ds, bb, K, st, methods, n_ev=a.n_ev, seed=a.seed)
                    np.savez(f, **res)
                    json.dump(choice, open(os.path.join(out_dir, tag + ".json"), "w"))
                    line = " ".join(f"{m}={100*v.mean():.1f}" for m, v in res.items())
                    print(f"{tag:32s} {line} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
