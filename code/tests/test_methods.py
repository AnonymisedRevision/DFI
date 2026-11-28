"""Smoke test of the batched methods on cached features (DINOv2, class-disjoint split): accuracy and time per method.
usage: python tests/test_methods.py cifar100,dtd"""
import os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fsl.data import load_features, split_labels, episodes, Feats
from fsl import methods as M

torch.backends.cuda.matmul.allow_tf32 = False

for ds in sys.argv[1].split(","):
    X, y = load_features(ds, "dinov2")
    base, nov = split_labels(y, seed=0)
    Fe = Feats(X, base)
    for K in (1, 5):
        S, Ys, Qi, Yq = episodes(y, nov, 5, K, 15, 300, seed=1)
        Fs, ys, Fq, yq = Fe.batch(S, Ys, Qi, Yq)
        out = []
        for name, f, kw in [("ncc", M.ncc, {}), ("meancos", M.maslov_ind, {"T": M.INF}),
                            ("maslov.1", M.maslov_ind, {"T": 0.1}), ("nn1", M.nn1, {}),
                            ("lr", M.logreg, {}), ("dsn", M.dsn, {}), ("imp", M.imp, {}),
                            ("softkm", M.softkmeans, {}), ("ptmap", M.ptmap, {}), ("lp", M.labelprop, {}),
                            ("bdcspn", M.bdcspn, {}), ("lapshot", M.laplacianshot, {}), ("tim", M.tim_gd, {}),
                            ("mt_inf", M.maslov_trans, {"T": M.INF}), ("mt.1", M.maslov_trans, {"T": 0.1}),
                            ("mt.05", M.maslov_trans, {"T": 0.05})]:
            t0 = time.time()
            with torch.no_grad():
                sc = f(Fs, Fq, 5, **kw)
            acc = (sc.argmax(-1) == yq).float().mean().item() * 100
            out.append(f"{name}={acc:.1f}({time.time()-t0:.1f}s)")
        print(ds, K, " ".join(out), flush=True)
