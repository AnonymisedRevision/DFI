"""Finiteness check for the transductive pipeline (Theorem 10): label switches of DFI-G (20 iterations, tau=0.05)
along a log-grid of 200 temperatures, per query, DINOv2, 5-way 5-shot, 200 tasks. Appends switches_trans_* to
results/theory_checks.json (not reported in the paper)."""
import os, json
import numpy as np
import torch
from fsl.data import load_features, split_labels, episodes, Feats
from fsl import methods as M

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "theory_checks.json")
res = json.load(open(OUT))
grid = [float(t) for t in np.logspace(-2.5, 1, 200)]
for ds in ("cifar100", "eurosat", "gtsrb"):
    X, y = load_features(ds, "dinov2")
    base, nov = split_labels(y, seed=0)
    Fe = Feats(X, base)
    Fs, _, Fq, _ = Fe.batch(*episodes(y, nov, 5, 5, 15, 200, seed=1))
    prev, cnt = None, torch.zeros(Fq.shape[:2], device=Fq.device)
    with torch.no_grad():
        for T in grid:
            yh = M.maslov_trans(Fs, Fq, 5, T=T, tau=0.05).argmax(-1)
            if prev is not None:
                cnt += (yh != prev).float()
            prev = yh
    c = cnt.flatten().cpu().numpy()
    res[f"switches_trans_{ds}"] = {"mean": float(c.mean()), "max": float(c.max()), "frac_zero": float((c == 0).mean()),
                                   "hist": np.bincount(c.astype(int), minlength=6)[:6].tolist()}
    print(ds, res[f"switches_trans_{ds}"], flush=True)
json.dump(res, open(OUT, "w"))
