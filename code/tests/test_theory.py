"""Data-free checks of the theory and of the implementation (CPU, a few seconds, random tasks with fixed seeds).

usage: python code/tests/test_theory.py        (exit status 1 if a check fails)
Each check names the result of the paper that it tests numerically.
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fsl import methods as M  # noqa: E402

D64 = torch.float64
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def unit(g, *shape, dtype=D64):
    return M.l2n(torch.randn(*shape, dtype=dtype, generator=g))


def characterisation(g):
    """Theorem 1 and Table I: the Maslov mean satisfies the axioms, the listed alternatives violate them."""
    a = torch.randn(500, 6, dtype=D64, generator=g)
    T = 0.3
    A1 = torch.allclose(M.mmean(a[:, torch.randperm(6, generator=g)], T), M.mmean(a, T))
    bump = a.clone()
    bump[:, 2] += 1e-3
    A2 = bool((M.mmean(bump, T) > M.mmean(a, T)).all())
    A3 = torch.allclose(M.mmean(torch.full((10, 6), 0.7, dtype=D64), T), torch.full((10,), 0.7, dtype=D64))
    m = M.mmean(a[:, :3], T)
    A4 = torch.allclose(M.mmean(torch.cat([m[:, None].expand(-1, 3), a[:, 3:]], 1), T), M.mmean(a, T))
    A5 = torch.allclose(M.mmean(a + 2.0, T), M.mmean(a, T) + 2.0)
    check("Maslov mean satisfies (A1) symmetry, (A2) strict monotonicity, (A3) idempotence, (A4) decomposability "
          "and (A5') translation equivariance (Theorem 1)", A1 and A2 and A3 and A4 and A5)
    no_A2 = bool((M.boltzmann(bump, T) < M.boltzmann(a, T)).any())
    no_A3 = not torch.allclose(T * torch.logsumexp(torch.full((10, 6), 0.7, dtype=D64) / T, -1),
                               torch.full((10,), 0.7, dtype=D64))
    mo = M.owa_exp(a[:, :3], T)
    no_A4 = not torch.allclose(M.owa_exp(torch.cat([mo[:, None].expand(-1, 3), a[:, 3:]], 1), T), M.owa_exp(a, T))
    check("Table I: the Boltzmann operator violates (A2), unnormalised log-sum-exp (A3), exponential-rank OWA (A4)",
          no_A2 and no_A3 and no_A4)


def maslov_mean(g):
    """Definition 2 and Corollary 2."""
    a = torch.randn(2000, 7, dtype=D64, generator=g)
    check("Maslov mean: T = inf is the mean, T = 0 the max (Definition 2)",
          torch.allclose(M.mmean(a, M.INF), a.mean(-1)) and torch.equal(M.mmean(a, 0.0), a.amax(-1)))
    Ts = [1e3, 10.0, 1.0, 0.3, 0.1, 0.03, 0.01, 1e-3]
    v = torch.stack([M.mmean(a, t) for t in Ts])
    mono = bool((v[1:] >= v[:-1] - 1e-12).all())
    inside = bool((v >= a.mean(-1) - 1e-9).all() and (v <= a.amax(-1) + 1e-12).all())
    check("Maslov mean: decreasing in T, between the mean and the max", mono and inside)
    check("Maslov mean: M_{lT}(l a) = l M_T(a), so a common rescaling of the similarities moves the logic",
          torch.allclose(M.mmean(2.5 * a, 0.5), 2.5 * M.mmean(a, 0.2)))
    S = 0.2 * torch.randn(400, 10, 5, 4, dtype=D64, generator=g)            # (E, M, N, K) similarities
    ends = all(torch.equal(M.mmean(S, T).argmax(-1), M.mmean(3.0 * S, T).argmax(-1)) for T in (M.INF, 0.0))
    inner = bool((M.mmean(S, 0.05).argmax(-1) != M.mmean(3.0 * S, 0.05).argmax(-1)).any())
    check("Corollary 2: decisions are invariant under a -> l a at T in {0, inf} and not at a finite T", ends and inner)


def second_order(g):
    """Proposition 6 (a)-(c)."""
    E, N, K, d, Q = 300, 5, 4, 16, 30
    Fs, Fq = unit(g, E, N * K, d), unit(g, E, Q, d)
    check("DFI-I at T = inf is the Euclidean nearest centroid (Proposition 6a)",
          torch.allclose(2 * M.second_order(Fs, Fq, N, T=M.INF), M.ncc_euc(Fs, Fq, N)))
    agree = (M.second_order(Fs, Fq, N, T=0.0).argmax(-1) == M.nn1(Fs, Fq, N).argmax(-1)).double().mean().item()
    check("DFI-I at T = 0 is the nearest exemplar on the sphere (Proposition 6b)", agree == 1.0,
          f"agreement {agree:.4f}")
    C = M.by_class(Fs, N)
    S = torch.einsum("emd,enkd->emnk", Fq, C)
    Sss = torch.einsum("enjd,enkd->enjk", C, C)
    same, inv = True, True
    for T in (0.5, 0.1, 0.02):
        sc = M.mmean(S, T) - 0.5 * M.mmean(Sss, T).mean(-1)[:, None, :]
        same &= torch.allclose(sc, M.second_order(Fs, Fq, N, T=T))
        sh = M.mmean(S - 7.0, T) - 0.5 * M.mmean(Sss - 7.0, T).mean(-1)[:, None, :]
        inv &= torch.equal(sc.argmax(-1), sh.argmax(-1))
    check("DFI-I implements eq. (4) and its decisions are unchanged by kappa -> kappa + t (Proposition 6c)",
          same and inv)


def switch_bound(g):
    """Theorem 9: at most C(N,2)(K-1) changes of the first-order decision along T, at most K-1 crossings per pair."""
    grid = torch.logspace(-3, 3, 3001, dtype=D64).tolist()
    for N, K in ((5, 1), (5, 3), (3, 5)):
        E, Q, d = 60, 15, 8
        Fs, Fq = unit(g, E, N * K, d), unit(g, E, Q, d)
        prev, prev_sign = None, None
        changes = torch.zeros(E, Q, dtype=torch.long)
        cross = torch.zeros(E, Q, N, N, dtype=torch.long)
        for T in grid:
            ev = M.parzen(Fs, Fq, N, T=T)                                    # (E, Q, N) first-order evidence
            yh = ev.argmax(-1)
            sign = torch.sign(ev[..., :, None] - ev[..., None, :])
            if prev is not None:
                changes += (yh != prev).long()
                cross += (sign * prev_sign < 0).long()
            prev, prev_sign = yh, sign
        bound = math.comb(N, 2) * (K - 1)
        mx, mp = int(changes.max()), int(cross.max())
        check(f"first-order decision path, N = {N}, K = {K}: at most C(N,2)(K-1) = {bound} changes and at most K-1 = "
              f"{K - 1} crossings per class pair (Theorem 9)", mx <= bound and mp <= K - 1,
              f"observed at most {mx} changes, {mp} crossings")


def propagation(g):
    """Proposition 14: h = 1 is label propagation."""
    E, N, K, d, Q = 50, 5, 2, 16, 20
    Fs, Fq = unit(g, E, N * K, d, dtype=torch.float32), unit(g, E, Q, d, dtype=torch.float32)
    a, b = M.dfi_prop(Fs, Fq, N, h=1.0), M.labelprop(Fs, Fq, N)
    check("DFI-P at h = 1 has the scores of label propagation (Proposition 14)", torch.allclose(a, b),
          f"max |diff| {(a - b).abs().max().item():.1e}")


def one_shot(g):
    """With one support per class the Maslov mean is the identity: DFI-D is TIM-GD."""
    E, N, d, Q = 40, 5, 16, 30
    Fs, Fq = unit(g, E, N, d, dtype=torch.float32), unit(g, E, Q, d, dtype=torch.float32)
    a = 15.0 * M.tim_gd(Fs, Fq, N, temp=15.0)
    b = M.maslov_disc2(Fs, Fq, N, T=M.INF, temp=15.0)
    agree = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
    check("one shot: DFI-D coincides with TIM-GD", agree == 1.0 and torch.allclose(a, b, atol=1e-3),
          f"decision agreement {agree:.4f}, max |score diff| {(a - b).abs().max().item():.1e}")


if __name__ == "__main__":
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    gen = torch.Generator().manual_seed(0)
    for test in (characterisation, maslov_mean, second_order, switch_bound, propagation, one_shot):
        test(gen)
    print(f"\n{sum(RESULTS)} of {len(RESULTS)} checks passed", flush=True)
    sys.exit(0 if all(RESULTS) else 1)
