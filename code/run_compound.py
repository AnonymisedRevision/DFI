"""Compound (reducible) concepts: a class is a finite union of irreducible components.

protocols: synth<B>:<ds>  (union of B random fine classes), cifar_super, omni_alpha, officehome
Class-disjoint split at the level of compound classes; hyper-parameters of every method calibrated on base
compound episodes (same protocol). Output: results/raw/compound/<bb>_<protocol>_K<k>.npz (+ .json)
"""
import os, sys, json, time, argparse
import numpy as np
import torch
from fsl.data import load_features, split_labels, episodes, Feats, synth_compounds, coarse_labels
from run_main import GRIDS, FUN, evaluate

torch.backends.cuda.matmul.allow_tf32 = False
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "raw", "compound")


def compound(protocol, bb, seed=0):
    if protocol.startswith("synth"):
        B, ds = protocol[5:].split(":")
        X, y = load_features(ds, bb)
        lab = synth_compounds(y, int(B), seed)
    elif protocol == "cifar_super":
        X, y = load_features("cifar100", bb); lab = coarse_labels("cifar100", y)
    elif protocol == "omni_alpha":
        X, y = load_features("omniglot", bb); lab = coarse_labels("omniglot", y)
    elif protocol == "officehome":
        X, y = load_features("officehome", bb); lab = y.copy()
    else:
        raise ValueError(protocol)
    return X, lab


def run_cell(protocol, bb, K, methods, n_cal=200, n_ev=1000, seed=0):
    X, lab = compound(protocol, bb, seed)
    keep = np.where(lab >= 0)[0]
    base, nov = split_labels(lab[keep], seed=seed)
    base, nov = keep[base], keep[nov]
    Fe = Feats(X, base)
    Ncal = min(5, len(np.unique(lab[base])))
    cal = episodes(lab, base, Ncal, K, 15, n_cal, seed=seed + 11)
    ev = episodes(lab, nov, 5, K, 15, n_ev, seed=seed + 1)
    res, choice = {}, {}
    for m in methods:
        grid = GRIDS[m]
        best, bkw = -1, grid[0]
        if len(grid) > 1:
            for kw in grid:
                a = evaluate(FUN[m], kw, Fe, cal, Ncal).mean()
                if a > best:
                    best, bkw = a, kw
        res[m] = evaluate(FUN[m], bkw, Fe, ev, 5)
        choice[m] = {k: (str(v) if isinstance(v, float) and np.isinf(v) else v) for k, v in bkw.items()}
    return res, choice


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocols", default="synth2:cifar100,synth3:cifar100,synth2:dtd,synth3:dtd,synth2:gtsrb,"
                                           "synth3:gtsrb,synth2:resisc45,synth3:resisc45,cifar_super,omni_alpha,officehome")
    ap.add_argument("--backbones", default="dinov2,clip")
    ap.add_argument("--shots", default="5,10")
    ap.add_argument("--methods", default=",".join(GRIDS))
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for bb in a.backbones.split(","):
        for pr in a.protocols.split(","):
            for K in [int(k) for k in a.shots.split(",")]:
                tag = f"{bb}_{pr.replace(':', '-')}_K{K}"
                f = os.path.join(OUT, tag + ".npz")
                if os.path.exists(f):
                    continue
                t0 = time.time()
                res, choice = run_cell(pr, bb, K, a.methods.split(","))
                np.savez(f, **res)
                json.dump(choice, open(os.path.join(OUT, tag + ".json"), "w"))
                print(f"{tag:30s} " + " ".join(f"{m}={100*v.mean():.1f}" for m, v in res.items()) +
                      f" ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
