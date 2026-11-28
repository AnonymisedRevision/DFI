"""Monte-Carlo study of Proposition 8 (no universal logic; CPU). Writes results/synth2.json (Fig. 2).

(a) barycentric classes  x|c ~ N(m_c, s^2 I), d = 20, |m_1 - m_2| = r: risk vs K of the prototype rule, the
    first-order rule (2) at T = inf (mean similarity), the second-order rule at several T, and 1-NN.
(b) compound (XOR) classes  x|1 ~ .5N(v,.)+.5N(-v,.), x|2 ~ .5N(w,.)+.5N(-w,.), v ⊥ w, |v| = |w| = r:
    risk along T for K in {2, 5, 20, 50, 200, 1000} (the risk-minimising T depends on K), Bayes risk and the
    asymptotic nearest-neighbour risk E[2 eta (1 - eta)] (Cover-Hart limit).
(c) a barycentre rule that beats chance with equal class means: assign q to the class whose barycentre direction
    has the larger |cos(q, s_bar_c)|; the barycentre's CLT fluctuation is aligned with the class covariance.
Kernel: kappa(q, s) = -||q - s||^2 / 2 (Gaussian log-kernel), as in Proposition 8.
"""
import os, json
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm

rng = np.random.default_rng(7)
d, sig, r = 20, 1.0, 3.0
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "synth2.json")


def M(a, T):
    if np.isinf(T):
        return a.mean(-1)
    if T == 0:
        return a.max(-1)
    return T * (logsumexp(a / T, axis=-1) - np.log(a.shape[-1]))


def sq(Q, S):
    return (Q ** 2).sum(-1)[:, :, None] + (S ** 2).sum(-1)[:, None, :] - 2 * np.einsum("bmd,bkd->bmk", Q, S)


def draw(model, cls, B, n):
    z = sig * rng.standard_normal((B, n, d))
    if model == "bary":
        mean = np.zeros(d); mean[0] = r / 2 if cls == 1 else -r / 2
        return z + mean
    sgn = rng.choice([-1.0, 1.0], size=(B, n, 1))
    comp = np.zeros(d); comp[0 if cls == 1 else 1] = r
    return z + sgn * comp


def risks(model, K, Ts, B=400, m=100, reps=5):
    out = {}
    for _ in range(reps):
        S1, S2 = draw(model, 1, B, K), draw(model, 2, B, K)
        Q = np.concatenate([draw(model, 1, B, m), draw(model, 2, B, m)], 1)
        y = np.r_[np.ones(m), 2 * np.ones(m)]
        k1, k2 = -0.5 * sq(Q, S1), -0.5 * sq(Q, S2)
        s11, s22 = -0.5 * sq(S1, S1), -0.5 * sq(S2, S2)
        err = lambda a, b: float(np.mean(np.where(a >= b, 1.0, 2.0) != y[None]))
        out.setdefault("prototype", []).append(err(-((Q - S1.mean(1, keepdims=True)) ** 2).sum(-1),
                                                    -((Q - S2.mean(1, keepdims=True)) ** 2).sum(-1)))
        c1 = np.abs(np.einsum("bmd,bd->bm", Q, S1.mean(1) / np.linalg.norm(S1.mean(1), axis=-1, keepdims=True)))
        c2 = np.abs(np.einsum("bmd,bd->bm", Q, S2.mean(1) / np.linalg.norm(S2.mean(1), axis=-1, keepdims=True)))
        out.setdefault("abs_cos_barycentre", []).append(err(c1, c2))
        for T in Ts:
            e1, e2 = M(k1, T), M(k2, T)
            out.setdefault(f"first_{T}", []).append(err(e1, e2))
            out.setdefault(f"second_{T}", []).append(err(e1 - 0.5 * M(s11, T).mean(-1)[:, None],
                                                         e2 - 0.5 * M(s22, T).mean(-1)[:, None]))
    return {k: 100 * float(np.mean(v)) for k, v in out.items()}


def xor_limits(n=4_000_000):
    x = sig * rng.standard_normal((n, 2)); x[:, 0] += r * rng.choice([-1.0, 1.0], n)
    la = np.logaddexp(r * x[:, 0] / sig ** 2, -r * x[:, 0] / sig ** 2)
    lb = np.logaddexp(r * x[:, 1] / sig ** 2, -r * x[:, 1] / sig ** 2)
    eta = 1 / (1 + np.exp(lb - la))
    return 100 * float(np.mean(eta < 0.5)), 100 * float(np.mean(2 * eta * (1 - eta)))


res = {}
TS = [np.inf, 4.0, 1.0, 0.0]
for K in (1, 2, 5, 10, 20, 50):
    res[f"bary_K{K}"] = risks("bary", K, TS)
    print("bary", K, {k: round(v, 2) for k, v in res[f"bary_K{K}"].items()}, flush=True)
res["bary_bayes_known_means"] = 100 * float(norm.cdf(-r / (2 * sig)))
GT = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, np.inf]
for K, B, reps in ((2, 400, 5), (5, 400, 5), (20, 400, 5), (50, 400, 5), (200, 200, 4), (1000, 40, 5)):
    res[f"xor_K{K}"] = risks("xor", K, GT, B=B, reps=reps)
    row = [res[f"xor_K{K}"][f"first_{T}"] for T in GT]
    print("xor", K, " ".join(f"{v:.1f}" for v in row), "argmin T =", GT[int(np.argmin(row))],
          "| abs-cos barycentre rule", round(res[f"xor_K{K}"]["abs_cos_barycentre"], 2), flush=True)
res["xor_grid"] = [str(t) for t in GT]
res["xor_bayes"], res["xor_nn_limit"] = xor_limits()
print("xor Bayes %.2f, 1-NN limit %.2f" % (res["xor_bayes"], res["xor_nn_limit"]))
json.dump(res, open(OUT, "w"), indent=1)
