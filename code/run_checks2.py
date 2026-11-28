"""Numerical checks of the algorithms and of the theory (writes results/checks2.json).

sinkhorn : DFI-G as run (20 outer iterations, 50 Sinkhorn scalings) vs 200 outer iterations and 500 scalings;
           column-marginal residuals.
timsched : TIM-GD with the schedule of the original paper (Adam, lr 1e-4, 1000 iterations) vs ours (1e-3, 150).
switches : sharp switch bound (Theorem 9). Per query and class pair, sign changes of the difference of empirical
           survival functions of the similarities, observed ties on a 4001-point log-grid of T, and decision changes
           per query against C(N,2)(K-1) = 40 (Fig. 3a).
ncal     : calibration-size study for the second-order DFI-I and DFI-G (1000 base, 1000 novel episodes).
cost     : wall-clock per episode with warm-up, median of 7 repetitions.
"""
import os, sys, json, time, math, argparse
import numpy as np
import torch
from fsl.data import load_features, split_labels, episodes, Feats, DATASETS
from fsl import methods as M
from run_grid import GRID, FUN, run_set, grid_for

torch.backends.cuda.matmul.allow_tf32 = False
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "checks2.json")
INF = M.INF


def cell(ds, bb, K=5, n_cal=200, n_ev=1000, seed=0):
    X, y = load_features(ds, bb)
    base, nov = split_labels(y, seed=seed)
    Fe = Feats(X, base)
    Ncal = min(5, len(np.unique(y[base])))
    return y, base, nov, Fe, Ncal


def calibrated(m, Fe, cal, Ncal, K):
    g = grid_for(m, K)
    a = [run_set(FUN[m], kw, Fe, cal, Ncal, 250)[1].mean() for kw in g]
    return g[int(np.argmax(a))]


def do_sinkhorn(res, bbs, dss):
    for bb in bbs:
        for ds in dss:
            y, base, nov, Fe, Ncal = cell(ds, bb)
            cal = episodes(y, base, Ncal, 5, 15, 200, seed=11)
            ev = episodes(y, nov, 5, 5, 15, 1000, seed=1)
            kw = calibrated("dfi_g", Fe, cal, Ncal, 5)
            row = {"kw": {k: str(v) for k, v in kw.items()}}
            for it, sk in ((20, 50), (200, 50), (20, 500), (200, 500)):
                pc, pe, ne, rs = run_set(FUN["dfi_g"], dict(kw, iters=it, sk_iters=sk), Fe, ev, 5, 250)
                row[f"it{it}_sk{sk}"] = {"acc": float(100 * pe.mean()),
                                         "resid_mean": float(np.mean(rs)), "resid_max": float(np.max(rs))}
            res[f"sinkhorn_{bb}_{ds}"] = row
            print("sinkhorn", bb, ds, {k: v for k, v in row.items() if k != "kw"}, flush=True)


def do_timsched(res, bbs, dss):
    for bb in bbs:
        for ds in dss:
            for K in (1, 5):
                y, base, nov, Fe, Ncal = cell(ds, bb, K)
                cal = episodes(y, base, Ncal, K, 15, 200, seed=11)
                ev = episodes(y, nov, 5, K, 15, 1000, seed=1)
                row = {}
                for name, extra in (("ours", {}), ("orig", {"iters": 1000, "lr": 1e-4})):
                    g = [dict(kw, **extra) for kw in GRID["tim"]]
                    a = [run_set(FUN["tim"], kw, Fe, cal, Ncal, 250)[1].mean() for kw in g]
                    kw = g[int(np.argmax(a))]
                    row[name] = float(100 * run_set(FUN["tim"], kw, Fe, ev, 5, 250)[1].mean())
                res[f"timsched_{bb}_{ds}_K{K}"] = row
                print("timsched", bb, ds, K, row, flush=True)


def survival_sign_changes(a, b):
    """Sign changes of C(lam) = #{a > lam}/Ka - #{b > lam}/Kb (partial sums of coefficients by decreasing
    exponent). a: (..., Ka), b: (..., Kb) -> (...) integer tensor."""
    v = torch.cat([a, b], -1)
    w = torch.cat([torch.full_like(a, 1.0 / a.shape[-1]), torch.full_like(b, -1.0 / b.shape[-1])], -1)
    o = v.argsort(-1, descending=True)
    ps = torch.cumsum(w.gather(-1, o), -1)[..., :-1]
    ps = torch.where(ps.abs() < 1e-9, torch.zeros_like(ps), ps)
    s = torch.sign(ps)
    # count sign changes ignoring zeros: forward-fill the last nonzero sign
    out = torch.zeros(s.shape[:-1], dtype=torch.long, device=s.device)
    last = torch.zeros(s.shape[:-1], device=s.device)
    for t in range(s.shape[-1]):
        st = s[..., t]
        out += ((st != 0) & (last != 0) & (st != last)).long()
        last = torch.where(st != 0, st, last)
    return out


def do_switches(res, dss, bb="dinov2", K=5, n=200):
    grid = torch.logspace(-3.5, 3.5, 4001, dtype=torch.float64)
    for ds in dss:
        y, base, nov, Fe, Ncal = cell(ds, bb, K)
        Fs, _, Fq, _ = Fe.batch(*episodes(y, nov, 5, K, 15, n, seed=1))
        S = torch.einsum("emd,enkd->emnk", Fq, M.by_class(Fs, 5)).double()          # (E, M, 5, K)
        E_, Mq = S.shape[:2]
        pairs = [(c, c2) for c in range(5) for c2 in range(c + 1, 5)]
        prev, chg = None, torch.zeros(E_, Mq, device=S.device)
        psign = [None] * len(pairs)
        tie_cnt = [torch.zeros(E_, Mq, dtype=torch.long, device=S.device) for _ in pairs]
        for T in grid.tolist():
            Ec = T * (torch.logsumexp(S / T, -1) - math.log(K))
            yh = Ec.argmax(-1)
            if prev is not None:
                chg += (yh != prev).float()
            prev = yh
            for i, (c, c2) in enumerate(pairs):
                sg = torch.sign(Ec[:, :, c] - Ec[:, :, c2])
                if psign[i] is not None:
                    tie_cnt[i] += ((sg * psign[i]) < 0).long()
                psign[i] = torch.where(sg != 0, sg, psign[i]) if psign[i] is not None else sg
        bp = torch.cat([survival_sign_changes(S[:, :, c], S[:, :, c2]).flatten() for c, c2 in pairs]).cpu().numpy()
        ti = torch.cat([t.flatten() for t in tie_cnt]).cpu().numpy()
        c = chg.flatten().cpu().numpy()
        res[f"switches2_{ds}"] = {
            "bound_total": math.comb(5, 2) * (K - 1), "decision_changes_mean": float(c.mean()),
            "decision_changes_max": float(c.max()), "frac_zero": float((c == 0).mean()),
            "pair_bound_hist": np.bincount(bp, minlength=K).tolist(), "pair_ties_hist": np.bincount(ti, minlength=K).tolist(),
            "violations": int((ti > bp).sum()), "frac_dominance": float((bp == 0).mean()),
            "frac_pairs_exact": float((ti == bp).mean())}
        print("switches2", ds, res[f"switches2_{ds}"], flush=True)


def do_ncal(res, bbs, dss, K=5, reps=300):
    for bb in bbs:
        for ds in dss:
            y, base, nov, Fe, Ncal = cell(ds, bb, K)
            cal = episodes(y, base, Ncal, K, 15, 1000, seed=31)
            ev = episodes(y, nov, 5, K, 15, 1000, seed=1)
            for m in ("dfi_i", "dfi_g"):
                g = grid_for(m, K)
                A_cal = np.stack([run_set(FUN[m], kw, Fe, cal, Ncal, 250)[1] for kw in g])
                A_ev = np.stack([run_set(FUN[m], kw, Fe, ev, 5, 250)[1] for kw in g]).mean(1)
                inf_idx = [i for i, kw in enumerate(g) if math.isinf(kw["T"])]
                rng = np.random.RandomState(0)
                reg = {}
                for n in (5, 10, 25, 50, 100, 200, 400):
                    r = []
                    for _ in range(reps):
                        sub = rng.choice(1000, n, replace=False)
                        r.append(100 * (A_ev.max() - A_ev[int(A_cal[:, sub].mean(1).argmax())]))
                    reg[n] = (float(np.mean(r)), float(np.percentile(r, 90)))
                res[f"ncal2_{bb}_{ds}_{m}"] = {"regret": reg, "oracle": float(100 * A_ev.max()),
                                               "best_inf": float(100 * A_ev[inf_idx].max())}
                print("ncal2", bb, ds, m, reg[200], flush=True)


def do_cost(res):
    X, y = load_features("cifar100", "dinov2")
    base, nov = split_labels(y, seed=0)
    Fe = Feats(X, base)
    for K in (1, 5):
        eps = episodes(y, nov, 5, K, 15, 1000, seed=1)
        Fs, ys, Fq, yq = Fe.batch(*eps)
        for m in ("ncc", "ncc_euc", "nn1", "parzen", "dfi_i", "logreg", "dfi_l", "ptmap", "lp", "tim", "dfi_g",
                  "dfi_d", "dfi_p"):
            g = grid_for(m, K)
            kw = [k for k in g if not math.isinf(k.get("T", 1.0))] or g
            kw = kw[len(kw) // 2]
            with torch.no_grad():
                FUN[m](Fs, Fq, 5, **kw)                     # warm-up
            ts = []
            for _ in range(7):
                torch.cuda.synchronize(); t0 = time.perf_counter()
                with torch.no_grad():
                    FUN[m](Fs, Fq, 5, **kw)
                torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
            res[f"cost2_{m}_K{K}"] = {"ms_per_episode": float(np.median(ts)), "iqr": float(np.subtract(*np.percentile(ts, [75, 25])))}
            print("cost2", m, K, res[f"cost2_{m}_K{K}"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", default="sinkhorn,timsched,switches,ncal,cost")
    a = ap.parse_args()
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    bbs = ["dinov2", "clip"]
    for w in a.what.split(","):
        if w == "sinkhorn":
            do_sinkhorn(res, bbs, DATASETS)
        elif w == "timsched":
            do_timsched(res, bbs, DATASETS)
        elif w == "switches":
            do_switches(res, ["cifar100", "dtd", "eurosat", "gtsrb", "omniglot", "resisc45"])
        elif w == "ncal":
            do_ncal(res, bbs, DATASETS)
        elif w == "cost":
            do_cost(res)
        json.dump(res, open(OUT, "w"), indent=1)
