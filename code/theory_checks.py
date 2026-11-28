"""Empirical checks of the theory.

(a) switches : number of label changes of the inductive Maslov rule along a fine log-grid of T, per query,
               versus the looser bound C(N,2)(2K-1) (superseded by `run_checks2.py switches`).
(b) converge : free energy F(z_t) and step norms ||z_{t+1}-z_t|| of DFI-G over iterations (Theorem 13,
               supplementary Fig. S1).
(c) paths    : accuracy along the dequantisation path on base (calibration) vs novel episodes, inductive (K=5) and
               transductive (K=1,5) (superseded by the full-grid logs, supplementary Fig. S2).
Writes results/theory_checks.json; the paper uses (b) only.
"""
import os, sys, json, math, time
import numpy as np
import torch
from fsl.data import load_features, split_labels, episodes, Feats
from fsl import methods as M

torch.backends.cuda.matmul.allow_tf32 = False
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "theory_checks.json")
TGRID = [float(t) for t in np.logspace(-3, 3, 1201)]


def switches(ds, bb="dinov2", K=5, n=200):
    X, y = load_features(ds, bb)
    base, nov = split_labels(y, seed=0)
    Fe = Feats(X, base)
    Fs, _, Fq, yq = Fe.batch(*episodes(y, nov, 5, K, 15, n, seed=1))
    S = torch.einsum("emd,enkd->emnk", Fq, M.by_class(Fs, 5)).double()
    prev, cnt = None, torch.zeros(S.shape[:2], device=S.device)
    for T in TGRID:
        E = T * (torch.logsumexp(S / T, -1) - math.log(K))
        yh = E.argmax(-1)
        if prev is not None:
            cnt += (yh != prev).float()
        prev = yh
    c = cnt.flatten().cpu().numpy()
    return {"bound": math.comb(5, 2) * (2 * K - 1), "mean": float(c.mean()), "max": float(c.max()),
            "hist": np.bincount(c.astype(int), minlength=6)[:6].tolist(), "frac_zero": float((c == 0).mean())}


def free_energy(Fs, Fq, Mu, N, T, tau):
    E, nK, d = Fs.shape
    K = nK // N
    S = (Fq @ Mu.transpose(1, 2)).view(E, -1, N, K)
    Ec = S.mean(-1) if math.isinf(T) else T * (torch.logsumexp(S / T, -1) - math.log(K))
    P = M.sinkhorn(Ec / tau, iters=200)
    H = -(P * torch.log(P + 1e-30)).sum((1, 2))
    return ((P * Ec).sum((1, 2)) / tau + H + (Fs * Mu).sum((1, 2)) / tau), P


def converge(ds, bb="dinov2", K=5, n=100, iters=100, T=0.1, tau=0.1, prox=1.0):
    X, y = load_features(ds, bb)
    base, nov = split_labels(y, seed=0)
    Fe = Feats(X, base)
    Fs, _, Fq, yq = Fe.batch(*episodes(y, nov, 5, K, 15, n, seed=1))
    Fs, Fq = M.task_centre(Fs, Fq)
    E, nK, d = Fs.shape
    Mu = Fs.clone()
    Fv, steps, accs = [], [], []
    for it in range(iters):
        F_, P = free_energy(Fs, Fq, Mu, 5, T, tau)
        Fv.append(F_.mean().item())
        S = (Fq @ Mu.transpose(1, 2)).view(E, -1, 5, K)
        rho = torch.softmax(S / T, -1)
        R = (P[..., None] * rho).reshape(E, -1, nK)
        G = Fs + R.transpose(1, 2) @ Fq
        mass = 1 + R.sum(1)[..., None]
        Mn = M.l2n(G + prox * mass * Mu)
        steps.append((Mn - Mu).norm(dim=(1, 2)).mean().item())
        Mu = Mn
        Ec = T * (torch.logsumexp(((Fq @ Mu.transpose(1, 2)).view(E, -1, 5, K)) / T, -1) - math.log(K))
        accs.append((Ec.argmax(-1) == yq).float().mean().item())
    dF = np.diff(Fv)
    return {"F": Fv, "steps": steps, "acc": accs, "min_dF": float(dF.min()), "n_decrease": int((dF < -1e-6).sum())}


def paths(ds, bb="dinov2", n=300):
    X, y = load_features(ds, bb)
    base, nov = split_labels(y, seed=0)
    Fe = Feats(X, base)
    grid = [M.INF, 1.0, 0.5, 0.3, 0.2, 0.1, 0.07, 0.05, 0.03, 0.02, 0.01]
    out = {"T": [str(t) for t in grid]}
    for K, kind in ((5, "ind"), (1, "trans"), (5, "trans")):
        for split, idx in (("base", base), ("novel", nov)):
            Fs, _, Fq, yq = Fe.batch(*episodes(y, idx, 5, K, 15, n, seed=21 if split == "base" else 1))
            accs = []
            with torch.no_grad():
                for t in grid:
                    if kind == "ind":
                        sc = M.maslov_norm(Fs, Fq, 5, T=t)
                    else:
                        sc = M.maslov_trans(Fs, Fq, 5, T=t, tau=0.05)
                    accs.append(100 * (sc.argmax(-1) == yq).float().mean().item())
            out[f"{kind}{K}_{split}"] = accs
    return out


if __name__ == "__main__":
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    dss = ["cifar100", "dtd", "eurosat", "gtsrb", "omniglot", "resisc45"]
    for ds in dss:
        t0 = time.time()
        res[f"switches_{ds}"] = switches(ds)
        res[f"converge_{ds}"] = converge(ds)
        res[f"paths_{ds}"] = paths(ds)
        print(ds, res[f"switches_{ds}"], "minDF", res[f"converge_{ds}"]["min_dF"],
              f"({time.time()-t0:.0f}s)", flush=True)
        json.dump(res, open(OUT, "w"))
