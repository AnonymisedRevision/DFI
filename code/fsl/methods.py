"""Batched few-shot classifiers on L2-normalised frozen features.

Shapes: Fs (E, N*K, d) supports in class-major order (class c = rows c*K..c*K+K-1), Fq (E, M, d) queries.
Every method returns scores (E, M, N); the prediction is the argmax over the last axis.

Proposed heads (dequantised few-shot inference, DFI; registry names of INDUCTIVE / TRANSDUCTIVE below)
  dfi_i  second_order(T)       second-order dequantised evidence (Definition 3, eq. (4)); T = inf: Euclidean NCC,
                               T = 0: nearest exemplar
  dfi_l  maslov_lr2(T, wd)     logistic regression whose class score is the Maslov mean over K learned per-class
                               prototypes (initialised at the supports)
  dfi_g  maslov_trans2(T, tau) generative transduction, block coordinate ascent of the free energy (Alg. 1, eq. (6));
                               mass = balanced (Sinkhorn), dirichlet (dfi_gm) or free (dfi_gf)
  dfi_d  maslov_disc2(T, temp) discriminative transduction (TIM-type objective on Maslov class scores)
  dfi_p  dfi_prop(h, alpha)    dequantised label propagation F_h (eq. (7))
  parzen(T)                    first-order rule, eq. (2): Parzen window / PNN with a vMF kernel of bandwidth T
Baselines: NCC, 1-NN, LR, DSN, IMP, k-NN, fuzzy k-NN, FRNN (inductive); soft k-means, PT-MAP, LP, LaplacianShot,
BD-CSPN, TIM-GD, alpha-TIM, PADDLE (transductive).  maslov_ind, maslov_trans, maslov_disc, maslov_lr and
maslov_norm are the earlier first-order variants, kept for the ablations.
"""
import math
import torch
import torch.nn.functional as F

INF = float("inf")


def l2n(X, eps=1e-8):
    return X / X.norm(dim=-1, keepdim=True).clamp_min(eps)


def by_class(Fs, N):
    E, nK, d = Fs.shape
    return Fs.view(E, N, nK // N, d)


def task_centre(Fs, Fq):
    m = torch.cat([Fs, Fq], 1).mean(1, keepdim=True)
    return l2n(Fs - m), l2n(Fq - m)


def sinkhorn(L, iters=50):
    """Rows sum to 1, columns to M/N (balanced class masses). L: logits (E, M, N)."""
    P = torch.exp(L - L.amax(-1, keepdim=True))
    M, N = P.shape[1], P.shape[2]
    for _ in range(iters):
        P = P / P.sum(1, keepdim=True) * (M / N)
        P = P / P.sum(2, keepdim=True)
    return P


# ----------------------------------------------------------------------------------------------- inductive
def ncc(Fs, Fq, N, **kw):
    return Fq @ l2n(by_class(Fs, N).mean(2)).transpose(1, 2)


def maslov_ind(Fs, Fq, N, T=INF, **kw):
    S = torch.einsum("emd,enkd->emnk", Fq, by_class(Fs, N))          # (E, M, N, K)
    if math.isinf(T):
        return S.mean(-1)
    K = S.shape[-1]
    return T * (torch.logsumexp(S / T, -1) - math.log(K))


def maslov_norm(Fs, Fq, N, T=INF, **kw):
    """Self-normalised first-order Maslov evidence (ablation 'maslov_n' of run_grid.py)
        E_c^T(q) / sqrt( mean_j E_c^T(s_j) ),
    i.e. the Maslov integral of the query observable divided by the square root of the support valuation integrated
    against itself. T=inf: <q, s_bar>/||s_bar|| = NCC (barycentre projected on the sphere); T->0: nearest exemplar."""
    C = by_class(Fs, N)
    S = torch.einsum("emd,enkd->emnk", Fq, C)
    Sss = torch.einsum("enjd,enkd->enjk", C, C)
    K = S.shape[-1]
    if math.isinf(T):
        E, Es = S.mean(-1), Sss.mean(-1)
    else:
        E = T * (torch.logsumexp(S / T, -1) - math.log(K))
        Es = T * (torch.logsumexp(Sss / T, -1) - math.log(K))
    return E / Es.mean(-1).clamp_min(1e-6).sqrt()[:, None, :]


def nn1(Fs, Fq, N, **kw):
    """Nearest support (the T -> 0 limit of maslov_ind: a possibility / join over the support set)."""
    return torch.einsum("emd,enkd->emnk", Fq, by_class(Fs, N)).amax(-1)


def logreg(Fs, Fq, N, wd=1e-3, steps=150, lr=0.1, scale=10.0, **kw):
    E, nK, d = Fs.shape
    y = torch.arange(N, device=Fs.device).repeat_interleave(nK // N)[None].expand(E, -1)
    W = torch.zeros(E, d, N, device=Fs.device, requires_grad=True)
    b = torch.zeros(E, 1, N, device=Fs.device, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr)
    with torch.enable_grad():
        for _ in range(steps):
            opt.zero_grad()
            logit = scale * (Fs @ W) + b
            loss = F.cross_entropy(logit.reshape(-1, N), y.reshape(-1)) + wd * (W ** 2).sum() / E
            loss.backward()
            opt.step()
    return (scale * (Fq @ W) + b).detach()


def dsn(Fs, Fq, N, **kw):
    """Deep subspace networks (Simon et al. 2020) on frozen features: affine class subspaces of dim K-1."""
    C = by_class(Fs, N)                                              # (E, N, K, d)
    K = C.shape[2]
    m = C.mean(2)                                                    # (E, N, d)
    if K == 1:
        return Fq @ l2n(m).transpose(1, 2)
    U = torch.linalg.svd((C - m[:, :, None]).transpose(-1, -2), full_matrices=False).U[..., : K - 1]  # (E,N,d,K-1)
    R = Fq[:, :, None, :] - m[:, None]                               # (E, M, N, d)
    proj = torch.einsum("emnd,endk->emnk", R, U)
    return -((R ** 2).sum(-1) - (proj ** 2).sum(-1))


def imp(Fs, Fq, N, lam=0.3, **kw):
    """Infinite mixture prototypes (Allen et al. 2019), inductive: DP-means over each class's supports with a
    cosine-distance threshold lam; class score = max over the class's clusters of cos(q, cluster mean)."""
    C = by_class(Fs, N)
    E, _, K, d = C.shape
    sums = torch.zeros(E, N, K, d, device=Fs.device); cnt = torch.zeros(E, N, K, device=Fs.device)
    sums[:, :, 0] = C[:, :, 0]; cnt[:, :, 0] = 1
    for k in range(1, K):
        x = C[:, :, k]                                               # (E, N, d)
        mu = l2n(sums)
        sim = torch.einsum("end,enkd->enk", x, mu).masked_fill(cnt == 0, -9)
        best, arg = sim.max(-1)
        new = best < 1 - lam
        # slot for new cluster = first empty slot
        empty = (cnt == 0).float().argmax(-1)
        slot = torch.where(new, empty, arg)
        oh = F.one_hot(slot, K).float()                              # (E, N, K)
        sums = sums + oh[..., None] * x[:, :, None]
        cnt = cnt + oh
    mu = l2n(sums)
    sc = torch.einsum("emd,enkd->emnk", Fq, mu).masked_fill((cnt == 0)[:, None], -9)
    return sc.amax(-1)


# ----------------------------------------------------------------------------------------------- transductive
def softkmeans(Fs, Fq, N, tau=0.1, iters=10, **kw):
    Fs, Fq = task_centre(Fs, Fq)
    C = by_class(Fs, N)
    S0, K = C.sum(2), C.shape[2]
    P = l2n(S0)
    for _ in range(iters):
        W = torch.softmax(Fq @ P.transpose(1, 2) / tau, -1)          # (E, M, N)
        P = l2n((S0 + W.transpose(1, 2) @ Fq) / (K + W.sum(1))[..., None])
    return Fq @ P.transpose(1, 2)


def ptmap(Fs, Fq, N, lam=10.0, alpha=0.2, iters=30, **kw):
    """PT-MAP (Hu et al. 2021) MAP/Sinkhorn prototype estimation, squared Euclidean distances."""
    Fs, Fq = task_centre(Fs, Fq)
    C = by_class(Fs, N)
    K = C.shape[2]
    Mu = C.mean(2)                                                    # (E, N, d)
    Ys = F.one_hot(torch.arange(N, device=Fs.device).repeat_interleave(K), N).float()[None]
    for _ in range(iters):
        D = torch.cdist(Fq, Mu) ** 2                                   # (E, M, N)
        P = sinkhorn(-lam * D)
        Z = torch.cat([Fs, Fq], 1)
        W = torch.cat([Ys.expand(Fs.shape[0], -1, -1), P], 1)
        Mn = (W.transpose(1, 2) @ Z) / W.sum(1)[..., None]
        Mu = Mu + alpha * (Mn - Mu)
    return -torch.cdist(Fq, Mu) ** 2


def _knn_graph(X, k, sigma):
    S = X @ X.transpose(1, 2)
    W = torch.exp((S - 1) / sigma)
    n = W.shape[1]
    W = W * (1 - torch.eye(n, device=X.device))[None]
    thr = W.topk(k, dim=-1).values[..., -1:]
    W = W * (W >= thr)
    W = (W + W.transpose(1, 2)) / 2
    dg = W.sum(-1).clamp_min(1e-8) ** -0.5
    return dg[..., None] * W * dg[:, None, :]


def labelprop(Fs, Fq, N, k=10, alpha=0.8, sigma=0.1, **kw):
    """Label propagation (Zhou et al. 2004) on a kNN graph over supports + queries."""
    Fs, Fq = task_centre(Fs, Fq)
    X = torch.cat([Fs, Fq], 1)
    E, n, _ = X.shape
    Wn = _knn_graph(X, k, sigma)
    Y = torch.zeros(E, n, N, device=X.device)
    K = Fs.shape[1] // N
    Y[:, : Fs.shape[1]] = F.one_hot(torch.arange(N, device=X.device).repeat_interleave(K), N).float()
    Z = torch.linalg.solve(torch.eye(n, device=X.device)[None] - alpha * Wn, Y)
    return Z[:, Fs.shape[1]:]


def bdcspn(Fs, Fq, N, tau=0.1, **kw):
    """BD-CSPN (Liu et al. 2020): cross-class bias diminishing + intra-class prototype rectification."""
    Fs, Fq = l2n(Fs), l2n(Fq)
    Fq = l2n(Fq + (Fs.mean(1, keepdim=True) - Fq.mean(1, keepdim=True)))
    K = Fs.shape[1] // N
    P = l2n(by_class(Fs, N).mean(2))
    X = torch.cat([Fs, Fq], 1)
    Ys = F.one_hot(torch.arange(N, device=Fs.device).repeat_interleave(K), N).float()[None].expand(Fs.shape[0], -1, -1)
    pseudo = torch.cat([Ys, F.one_hot((Fq @ P.transpose(1, 2)).argmax(-1), N).float()], 1)
    Wt = torch.softmax(X @ P.transpose(1, 2) / tau, -1) * pseudo
    P = l2n(Wt.transpose(1, 2) @ X / Wt.sum(1)[..., None].clamp_min(1e-12))
    return Fq @ P.transpose(1, 2)


def laplacianshot(Fs, Fq, N, lam=0.3, knn=3, tau=0.1, iters=20, **kw):
    """LaplacianShot (Ziko et al. 2020): bound optimisation of  sum y_qc d2_qc - (lam/2) sum w_qp y_q.y_p
    + entropy, i.e.  y_q <- softmax((-d2_q + lam * sum_p w_qp y_p) / tau), with BD-CSPN-rectified prototypes
    and a binary kNN affinity among queries."""
    Fs, Fq = task_centre(Fs, Fq)
    S = bdcspn(Fs, Fq, N, tau=tau)                                    # cosine to rectified prototypes
    d2 = 2 - 2 * S
    Sq = Fq @ Fq.transpose(1, 2)
    M = Sq.shape[1]
    Sq = Sq - 9 * torch.eye(M, device=Fq.device)[None]
    idx = Sq.topk(knn, -1).indices
    W = torch.zeros_like(Sq).scatter_(-1, idx, 1.0)
    W = (W + W.transpose(1, 2)) / 2
    Y = torch.softmax(-d2 / tau, -1)
    for _ in range(iters):
        Y = torch.softmax((-d2 + lam * (W @ Y)) / tau, -1)
    return torch.log(Y + 1e-12)


def tim_gd(Fs, Fq, N, iters=150, lr=1e-3, temp=15.0, l_ce=0.1, l_cond=0.1, **kw):
    """TIM-GD (Boudiaf et al. 2020): maximise query mutual information + support CE, cosine classifier."""
    K = Fs.shape[1] // N
    y = torch.arange(N, device=Fs.device).repeat_interleave(K)
    W = l2n(by_class(Fs, N).mean(2)).clone().requires_grad_(True)
    opt = torch.optim.Adam([W], lr=lr)
    with torch.enable_grad():
        for _ in range(iters):
            opt.zero_grad()
            Wn = l2n(W)
            ls = temp * Fs @ Wn.transpose(1, 2)
            lq = temp * Fq @ Wn.transpose(1, 2)
            ce = F.cross_entropy(ls.reshape(-1, N), y.repeat(Fs.shape[0]))
            pq = torch.softmax(lq, -1)
            marg = pq.mean(1)
            h_marg = -(marg * torch.log(marg + 1e-12)).sum(-1).mean()
            h_cond = -(pq * torch.log(pq + 1e-12)).sum(-1).mean()
            loss = l_ce * ce - (h_marg - l_cond * h_cond)
            loss.backward()
            opt.step()
    return (Fq @ l2n(W).transpose(1, 2)).detach()


def maslov_trans(Fs, Fq, N, T=0.1, tau=0.1, iters=20, prox=1.0, balanced=True, return_trace=False, **kw):
    """Proposed transductive inference: coordinate ascent of the two-level free energy
        F = sum_q sum_c P_qc [ E^T_c(q; mu) / tau ] + H(P) + (1/tau) sum_j <s_j, mu_j>
    with components mu_j seeded by the supports (one per support), class evidence
        E^T_c(q) = T log mean_{j in c} exp(<q, mu_j>/T)  (valuation for T=inf, possibility for T->0),
    class posteriors P by Sinkhorn (balanced masses) or softmax, within-class responsibilities
    rho_qj = softmax_{j in c}(<q,mu_j>/T), and a proximal vMF M-step mu_j <- n(g_j + prox * m_j * mu_j)."""
    Fs, Fq = task_centre(Fs, Fq)
    E, nK, d = Fs.shape
    K = nK // N
    Mu = Fs.clone()                                                   # (E, nK, d) components
    trace = []
    for it in range(iters):
        S = (Fq @ Mu.transpose(1, 2)).view(E, -1, N, K)               # (E, M, N, K)
        if math.isinf(T):
            Ec = S.mean(-1)
            rho = torch.full_like(S, 1.0 / K)
        else:
            Ec = T * (torch.logsumexp(S / T, -1) - math.log(K))
            rho = torch.softmax(S / T, -1)
        P = sinkhorn(Ec / tau) if balanced else torch.softmax(Ec / tau, -1)
        R = (P[..., None] * rho).reshape(E, -1, nK)                    # (E, M, nK) responsibilities
        G = Fs + R.transpose(1, 2) @ Fq                                # (E, nK, d)
        mass = 1 + R.sum(1)[..., None]
        Mu = l2n(G + prox * mass * Mu)
        if return_trace:
            trace.append((P.argmax(-1)).clone())
    S = (Fq @ Mu.transpose(1, 2)).view(E, -1, N, K)
    Ec = S.mean(-1) if math.isinf(T) else T * (torch.logsumexp(S / T, -1) - math.log(K))
    return (Ec, trace) if return_trace else Ec


def maslov_disc(Fs, Fq, N, T=0.1, iters=150, lr=1e-3, temp=10.0, l_ce=0.1, l_cond=0.1, **kw):
    """Proposed discriminative instance (DFI-D): mutual-information transduction (TIM objective) with one
    weight vector per support, aggregated per class by the Maslov mean:
        logit_c(q) = temp * M_T(<q, w_c1>, ..., <q, w_cK>).
    T=inf: mean of per-exemplar linear logits = a single linear functional per class (TIM, a valuation head);
    T->0: max over exemplar weights (possibility head)."""
    E, nK, d = Fs.shape
    K = nK // N
    y = torch.arange(N, device=Fs.device).repeat_interleave(K)
    W = Fs.clone().view(E, N, K, d).requires_grad_(True)

    def logits(X, Wn):
        S = torch.einsum("emd,enkd->emnk", X, Wn)
        A = S.mean(-1) if math.isinf(T) else T * (torch.logsumexp(S / T, -1) - math.log(K))
        return temp * A
    opt = torch.optim.Adam([W], lr=lr)
    with torch.enable_grad():
        for _ in range(iters):
            opt.zero_grad()
            Wn = l2n(W)
            ls, lq = logits(Fs, Wn), logits(Fq, Wn)
            ce = F.cross_entropy(ls.reshape(-1, N), y.repeat(E))
            pq = torch.softmax(lq, -1)
            marg = pq.mean(1)
            h_marg = -(marg * torch.log(marg + 1e-12)).sum(-1).mean()
            h_cond = -(pq * torch.log(pq + 1e-12)).sum(-1).mean()
            loss = l_ce * ce - (h_marg - l_cond * h_cond)
            loss.backward()
            opt.step()
    return logits(Fq, l2n(W)).detach()


def maslov_lr(Fs, Fq, N, T=0.1, wd=1e-3, steps=150, lr=0.1, scale=10.0, **kw):
    """Proposed inductive discriminative instance (DFI-L): multinomial logistic regression with one weight vector
    per support, aggregated per class by the Maslov mean,  logit_c(q) = scale * M_T(<q, w_c1>, ..., <q, w_cK>) + b_c.
    T=inf: one linear functional per class (logistic regression, a valuation head); T->0: maxout over exemplars."""
    E, nK, d = Fs.shape
    K = nK // N
    y = torch.arange(N, device=Fs.device).repeat_interleave(K)[None].expand(E, -1)
    W = Fs.clone().view(E, N, K, d).requires_grad_(True)
    b = torch.zeros(E, 1, N, device=Fs.device, requires_grad=True)

    def logits(X):
        S = torch.einsum("emd,enkd->emnk", X, W)
        A = S.mean(-1) if math.isinf(T) else T * (torch.logsumexp(S / T, -1) - math.log(K))
        return scale * A + b
    opt = torch.optim.Adam([W, b], lr=lr)
    with torch.enable_grad():
        for _ in range(steps):
            opt.zero_grad()
            loss = F.cross_entropy(logits(Fs).reshape(-1, N), y.reshape(-1)) + wd * (W ** 2).sum() / E
            loss.backward()
            opt.step()
    return logits(Fq).detach()


# ================================================================ aggregators, second-order evidence and DFI heads
# Aggregators on the last axis. T = inf: mean; T = 0: max.  Maslov: T log mean exp(a/T) (first-order evidence).
def mmean(S, T, dim=-1):
    if math.isinf(T):
        return S.mean(dim)
    if T == 0:
        return S.amax(dim)
    return T * (torch.logsumexp(S / T, dim) - math.log(S.shape[dim]))


def owa_exp(S, lam, dim=-1):
    """OWA operator with exponential rank weights w_r ~ exp(-r/lam) on the values sorted in decreasing order
    (lam = inf: mean; lam = 0: max). A one-parameter curve from mean to max that violates (A4)."""
    if math.isinf(lam):
        return S.mean(dim)
    if lam == 0:
        return S.amax(dim)
    Ss = S.sort(dim, descending=True).values
    K = S.shape[dim]
    w = torch.exp(-torch.arange(K, device=S.device, dtype=S.dtype) / lam)
    w = w / w.sum()
    return (Ss * w).sum(dim)


def boltzmann(S, T, dim=-1):
    """Boltzmann operator sum_k softmax(a/T)_k a_k (T = inf: mean; T = 0: max). Violates monotonicity (A2)."""
    if math.isinf(T):
        return S.mean(dim)
    if T == 0:
        return S.amax(dim)
    return (torch.softmax(S / T, dim) * S).sum(dim)


AGG = {"maslov": mmean, "owa": owa_exp, "boltz": boltzmann}


def neff_ratio(S, T, yhat):
    """Effective number of exemplars carrying the evidence of the predicted class, divided by K:
    N_eff = exp H(rho), rho_j ~ exp(s_j / T) (1 at the valuation end, 1/K at the possibility end).
    S: (E, M, N, K) exemplar-level scores, yhat: (E, M). Returns the mean over queries, shape (E,)."""
    E, M, N, K = S.shape
    if math.isinf(T) or K == 1:
        return torch.ones(E, device=S.device)
    Sp = S.gather(2, yhat[:, :, None, None].expand(E, M, 1, K)).squeeze(2)
    if T == 0:
        return torch.full((E,), 1.0 / K, device=S.device)
    lp = torch.log_softmax(Sp / T, -1)
    return ((-(lp.exp() * lp).sum(-1)).exp() / K).mean(1)


def ncc_euc(Fs, Fq, N, **kw):
    """Euclidean nearest centroid (SimpleShot): -||q - s_bar_c||^2 (up to the constant ||q||^2)."""
    m = by_class(Fs, N).mean(2)
    return 2 * Fq @ m.transpose(1, 2) - (m ** 2).sum(-1)[:, None, :]


def parzen(Fs, Fq, N, T=INF, stats=None, **kw):
    """First-order Maslov evidence, rule (2): the Parzen-window / PNN classifier with a vMF kernel of bandwidth T
    (T = inf: mean cosine; T = 0: nearest exemplar)."""
    S = torch.einsum("emd,enkd->emnk", Fq, by_class(Fs, N))
    sc = mmean(S, T)
    if stats is not None:
        stats["neff"] = neff_ratio(S, T, sc.argmax(-1))
    return sc


def second_order(Fs, Fq, N, T=INF, agg="maslov", stats=None, **kw):
    """Proposed inductive head (DFI-I): second-order dequantised evidence
        D_c^T(q) = k(q,q) - 2 A_T[k(q, S_c)] + mean_j A_T[k(s_j, S_c)],   decision argmin_c D,
    i.e. score A_T[k(q,S_c)] - 1/2 mean_j A_T[k(s_j,S_c)].  With A = Maslov mean: T = inf gives the Euclidean
    nearest centroid ||q - s_bar||^2 exactly, T = 0 the nearest exemplar; invariant under k -> k + t."""
    C = by_class(Fs, N)
    S = torch.einsum("emd,enkd->emnk", Fq, C)
    Sss = torch.einsum("enjd,enkd->enjk", C, C)
    A = AGG[agg]
    sc = A(S, T) - 0.5 * A(Sss, T).mean(-1)[:, None, :]
    if stats is not None and agg == "maslov":
        stats["neff"] = neff_ratio(S, T, sc.argmax(-1))
    return sc


def knn(Fs, Fq, N, k=5, **kw):
    """k-nearest-neighbour vote over all supports (ties broken by the summed similarity)."""
    E, nK, d = Fs.shape
    K = nK // N
    S = Fq @ Fs.transpose(1, 2)                                       # (E, M, nK)
    k = min(k, nK)
    v, i = S.topk(k, -1)
    lab = i // K
    oh = F.one_hot(lab, N).float()                                    # (E, M, k, N)
    return oh.sum(2) + 1e-3 * (oh * v[..., None]).sum(2)


def fuzzy_knn(Fs, Fq, N, k=5, m=2.0, **kw):
    """Fuzzy k-NN (Keller et al. 1985) with crisp support memberships: u_c(q) = sum_{j in kNN} 1[y_j=c] d_j^{-2/(m-1)}
    / sum_{j in kNN} d_j^{-2/(m-1)}, d_j = ||q - s_j||."""
    E, nK, d = Fs.shape
    K = nK // N
    S = Fq @ Fs.transpose(1, 2)
    k = min(k, nK)
    v, i = S.topk(k, -1)
    dist2 = (2 - 2 * v).clamp_min(1e-8)
    w = dist2 ** (-1.0 / (m - 1))
    oh = F.one_hot(i // K, N).float()
    return (oh * w[..., None]).sum(2) / w.sum(-1, keepdim=True)


def frnn_owa(Fs, Fq, N, **kw):
    """OWA-based fuzzy-rough nearest neighbour (Jensen & Cornelis 2011; Verbiest et al. 2013), additive weights:
    score_c = 1/2 [ OWA_max_{s in c} R(q,s) + OWA_min_{s not in c} (1 - R(q,s)) ],  R = (1 + cos)/2."""
    E, nK, d = Fs.shape
    K = nK // N
    R = (1 + Fq @ Fs.transpose(1, 2)) / 2                             # (E, M, nK)
    Rc = R.view(E, R.shape[1], N, K)

    def addw(p):
        w = torch.arange(p, 0, -1, device=Fs.device, dtype=R.dtype)
        return w / w.sum()                                            # decreasing: soft max on sorted-desc values
    up = (Rc.sort(-1, descending=True).values * addw(K)).sum(-1)      # (E, M, N)
    oh = F.one_hot(torch.arange(N, device=Fs.device).repeat_interleave(K), N).bool()   # (nK, N)
    out = torch.empty_like(up)
    wl = addw(nK - K)
    for c in range(N):
        other = (1 - R[..., ~oh[:, c]])                               # (E, M, nK-K)
        out[..., c] = (other.sort(-1, descending=False).values * wl).sum(-1)   # soft min
    return 0.5 * (up + out)


def dfi_prop(Fs, Fq, N, h=1.0, k=10, alpha=0.8, sigma=0.1, iters=60, **kw):
    """Proposed propagation head (DFI-P): Maslov dequantisation of label propagation,
        F_h = h log[(I - (alpha S)^{o 1/h})^{-1} Y]      (entrywise power),
    h = 1: label propagation (sum over walks of products of weights, semiring (+, x));
    h -> 0: max-product closure, i.e. the geodesic nearest-exemplar rule with edge costs -log(alpha S_ij).
    Decisions only need the argmax, computed in the log domain for h < 1."""
    Fs, Fq = task_centre(Fs, Fq)
    X = torch.cat([Fs, Fq], 1)
    E, n, _ = X.shape
    nS = Fs.shape[1]
    K = nS // N
    Wn = _knn_graph(X, k, sigma)
    Y = torch.zeros(E, n, N, device=X.device)
    Y[:, :nS] = F.one_hot(torch.arange(N, device=X.device).repeat_interleave(K), N).float()
    if h == 1:
        Z = torch.linalg.solve(torch.eye(n, device=X.device)[None] - alpha * Wn, Y)
        return Z[:, nS:]
    with torch.no_grad():
        L = torch.log(alpha * Wn).clamp_min(-1e30)                    # -inf -> very negative (no edge)
        L = torch.where(Wn > 0, L, torch.full_like(L, -float("inf")))
        L = L / h if h > 0 else L
        logY = torch.where(Y > 0, torch.zeros_like(Y), torch.full_like(Y, -float("inf")))
        G = logY.clone()
        for _ in range(iters):
            cand = L[..., None] + G[:, None, :, :]                    # (E, n, n, N)
            step = cand.amax(2) if h == 0 else torch.logsumexp(cand, 2)
            Gn = torch.maximum(logY, step) if h == 0 else torch.logaddexp(logY, step)
            done = torch.equal(Gn, G) if h == 0 else bool(((Gn - G).abs().nan_to_num(0) < 1e-6).all())
            G = Gn
            if done:
                break
    return G[:, nS:].nan_to_num(neginf=-1e30)


def maslov_trans2(Fs, Fq, N, T=0.1, tau=0.1, iters=20, prox=1.0, mass="balanced", mass_alpha=2.0, sk_iters=50,
                  stats=None, **kw):
    """DFI-G (Alg. 1): T = 0 allowed (hard max over components); class masses either 'balanced' (Sinkhorn
    projection on the transport polytope), 'free' (softmax, uniform prior) or 'dirichlet' (proportions pi with a
    Dirichlet(mass_alpha) prior: P_qc ~ pi_c exp(E_c/tau), pi_c = (sum_q P_qc + a - 1)/(M + N(a - 1)), every block
    in closed form; a = 1: EM proportions, a = inf: uniform prior)."""
    Fs, Fq = task_centre(Fs, Fq)
    E, nK, d = Fs.shape
    M = Fq.shape[1]
    K = nK // N
    Mu = Fs.clone()
    logpi = torch.full((E, 1, N), -math.log(N), device=Fs.device)
    for it in range(iters):
        S = (Fq @ Mu.transpose(1, 2)).view(E, M, N, K)
        Ec = mmean(S, T)
        if math.isinf(T):
            rho = torch.full_like(S, 1.0 / K)
        elif T == 0:
            rho = F.one_hot(S.argmax(-1), K).float()
        else:
            rho = torch.softmax(S / T, -1)
        if mass == "balanced":
            P = sinkhorn(Ec / tau, iters=sk_iters)
        elif mass == "free":
            P = torch.softmax(Ec / tau, -1)
        else:
            P = torch.softmax(Ec / tau + logpi, -1)
            if not math.isinf(mass_alpha):
                pi = (P.sum(1, keepdim=True) + mass_alpha - 1) / (M + N * (mass_alpha - 1))
                logpi = torch.log(pi.clamp_min(1e-12))
        R = (P[..., None] * rho).reshape(E, M, nK)
        G = Fs + R.transpose(1, 2) @ Fq
        mass_j = 1 + R.sum(1)[..., None]
        Mu = l2n(G + prox * mass_j * Mu)
    S = (Fq @ Mu.transpose(1, 2)).view(E, M, N, K)
    Ec = mmean(S, T)
    sc = Ec / tau + logpi if mass == "dirichlet" else Ec
    if stats is not None:
        stats["neff"] = neff_ratio(S, T, sc.argmax(-1))
        if mass == "balanced":
            stats["resid"] = ((P.sum(1) - M / N).abs().amax(-1) / (M / N))     # column-marginal violation
    return sc


def maslov_disc2(Fs, Fq, N, T=0.1, iters=150, lr=1e-3, temp=10.0, l_ce=0.1, l_cond=0.1, stats=None, **kw):
    """DFI-D with T = 0 allowed and N_eff diagnostics (otherwise identical to maslov_disc)."""
    E, nK, d = Fs.shape
    K = nK // N
    y = torch.arange(N, device=Fs.device).repeat_interleave(K)
    W = Fs.clone().view(E, N, K, d).requires_grad_(True)

    def sims(X, Wn):
        return torch.einsum("emd,enkd->emnk", X, Wn)
    opt = torch.optim.Adam([W], lr=lr)
    with torch.enable_grad():
        for _ in range(iters):
            opt.zero_grad()
            Wn = l2n(W)
            ls, lq = temp * mmean(sims(Fs, Wn), T), temp * mmean(sims(Fq, Wn), T)
            ce = F.cross_entropy(ls.reshape(-1, N), y.repeat(E))
            pq = torch.softmax(lq, -1)
            marg = pq.mean(1)
            h_marg = -(marg * torch.log(marg + 1e-12)).sum(-1).mean()
            h_cond = -(pq * torch.log(pq + 1e-12)).sum(-1).mean()
            loss = l_ce * ce - (h_marg - l_cond * h_cond)
            loss.backward()
            opt.step()
    with torch.no_grad():
        S = sims(Fq, l2n(W))
        sc = temp * mmean(S, T)
        if stats is not None:
            stats["neff"] = neff_ratio(S, T, sc.argmax(-1))
    return sc


def maslov_lr2(Fs, Fq, N, T=0.1, wd=1e-3, steps=150, lr=0.1, scale=10.0, stats=None, **kw):
    """DFI-L with T = 0 allowed and N_eff diagnostics (otherwise identical to maslov_lr)."""
    E, nK, d = Fs.shape
    K = nK // N
    y = torch.arange(N, device=Fs.device).repeat_interleave(K)[None].expand(E, -1)
    W = Fs.clone().view(E, N, K, d).requires_grad_(True)
    b = torch.zeros(E, 1, N, device=Fs.device, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr)
    with torch.enable_grad():
        for _ in range(steps):
            opt.zero_grad()
            lg = scale * mmean(torch.einsum("emd,enkd->emnk", Fs, W), T) + b
            loss = F.cross_entropy(lg.reshape(-1, N), y.reshape(-1)) + wd * (W ** 2).sum() / E
            loss.backward()
            opt.step()
    with torch.no_grad():
        S = torch.einsum("emd,enkd->emnk", Fq, W)
        sc = scale * mmean(S, T) + b
        if stats is not None:
            stats["neff"] = neff_ratio(S, T, sc.argmax(-1))
    return sc


def _tsallis(p, a):
    return (1 - (p.clamp_min(1e-12) ** a).sum(-1)) / (a - 1)


def alpha_tim(Fs, Fq, N, alpha=2.0, iters=150, lr=1e-3, temp=15.0, l_ce=0.1, l_cond=0.1, **kw):
    """alpha-TIM (Veilleux et al. 2021): TIM-GD with Tsallis alpha-entropies in place of the Shannon entropies."""
    K = Fs.shape[1] // N
    y = torch.arange(N, device=Fs.device).repeat_interleave(K)
    W = l2n(by_class(Fs, N).mean(2)).clone().requires_grad_(True)
    opt = torch.optim.Adam([W], lr=lr)
    with torch.enable_grad():
        for _ in range(iters):
            opt.zero_grad()
            Wn = l2n(W)
            ls, lq = temp * Fs @ Wn.transpose(1, 2), temp * Fq @ Wn.transpose(1, 2)
            ce = F.cross_entropy(ls.reshape(-1, N), y.repeat(Fs.shape[0]))
            pq = torch.softmax(lq, -1)
            loss = l_ce * ce - (_tsallis(pq.mean(1), alpha).mean() - l_cond * _tsallis(pq, alpha).mean())
            loss.backward()
            opt.step()
    return (Fq @ l2n(W).transpose(1, 2)).detach()


def paddle(Fs, Fq, N, lam=1.0, beta=10.0, iters=25, **kw):
    """PADDLE-type transduction (Martin et al. 2022): soft k-means on the sphere with a minimum-description-length
    penalty on the class marginal, u_qc ~ exp(-beta ||q - w_c||^2 / 2 + lam * log pi_c), pi = mean_q u_q,
    w_c = mean of class-c supports and u-weighted queries."""
    Fs, Fq = task_centre(Fs, Fq)
    C = by_class(Fs, N)
    K = C.shape[2]
    W = C.mean(2)
    S0 = C.sum(2)
    logpi = torch.full((Fs.shape[0], 1, N), -math.log(N), device=Fs.device)
    for _ in range(iters):
        D = torch.cdist(Fq, W) ** 2
        U = torch.softmax(-beta * D / 2 + lam * logpi, -1)
        logpi = torch.log(U.mean(1, keepdim=True).clamp_min(1e-12))
        W = (S0 + U.transpose(1, 2) @ Fq) / (K + U.sum(1))[..., None]
    return -beta * torch.cdist(Fq, W) ** 2 / 2 + lam * logpi


INDUCTIVE = {"ncc": ncc, "nn1": nn1, "logreg": logreg, "dsn": dsn, "imp": imp, "maslov": maslov_ind,
             "maslov_n": maslov_norm, "maslov_lr": maslov_lr,
             "ncc_euc": ncc_euc, "parzen": parzen, "dfi_i": second_order,
             "owa2": lambda Fs, Fq, N, T=INF, **kw: second_order(Fs, Fq, N, T=T, agg="owa", **kw),
             "boltz2": lambda Fs, Fq, N, T=INF, **kw: second_order(Fs, Fq, N, T=T, agg="boltz", **kw),
             "knn": knn, "fknn": fuzzy_knn, "frnn": frnn_owa, "dfi_l": maslov_lr2}
TRANSDUCTIVE = {"softkm": softkmeans, "ptmap": ptmap, "lp": labelprop, "bdcspn": bdcspn,
                "laplacianshot": laplacianshot, "tim": tim_gd, "maslov_t": maslov_trans, "maslov_d": maslov_disc,
                "dfi_g": maslov_trans2, "dfi_d": maslov_disc2, "dfi_p": dfi_prop,
                "dfi_gm": lambda Fs, Fq, N, **kw: maslov_trans2(Fs, Fq, N, mass="dirichlet", **kw),
                "dfi_gf": lambda Fs, Fq, N, **kw: maslov_trans2(Fs, Fq, N, mass="free", **kw),
                "atim": alpha_tim, "paddle": paddle}
