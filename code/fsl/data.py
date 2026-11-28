"""Features, label structures and batched episodes for all protocols.

Protocols
  standard        classes = dataset classes; class-disjoint split (base / novel)
  synth:B         compound classes = unions of B random fine classes (split over compound classes)
  cifar_super     compound classes = CIFAR-100 superclasses (5 fine classes each)
  omni_alpha      compound classes = Omniglot alphabets (characters as components)
  officehome      compound classes = object categories, components = 4 visual domains
"""
import os
import glob
import numpy as np
import torch

CACHE = os.environ.get("FSL_CACHE", os.path.join(os.path.expanduser("~"), "fsl_cache"))
FEAT = os.path.join(CACHE, "features")
DEV = "cuda" if torch.cuda.is_available() else "cpu"

DATASETS = ["cifar100", "cub", "dtd", "eurosat", "flowers102", "gtsrb", "omniglot", "pets", "resisc45", "svhn"]
BACKBONES = {"dinov2": "vit_small_patch14_dinov2.lvd142m",
             "clip": "vit_base_patch16_clip_224.openai",
             "dino": "vit_small_patch16_224.dino",
             "vitsup": "vit_small_patch16_224.augreg_in21k_ft_in1k",
             "rn50": "resnet50.a1_in1k"}
BB_NAMES = {"dinov2": "DINOv2 ViT-S/14", "clip": "CLIP ViT-B/16", "dino": "DINO ViT-S/16",
            "vitsup": "ViT-S/16 (IN-21k)", "rn50": "ResNet-50 (IN-1k)"}
DS_NAMES = {"cifar100": "CIFAR-100", "cub": "CUB", "dtd": "DTD", "eurosat": "EuroSAT", "flowers102": "Flowers",
            "gtsrb": "GTSRB", "omniglot": "Omniglot", "pets": "Pets", "resisc45": "RESISC45", "svhn": "SVHN",
            "officehome": "Office-Home", "pacs": "PACS"}


def load_features(ds, bb):
    X = np.load(os.path.join(FEAT, ds, BACKBONES.get(bb, bb) + ".npy")).astype(np.float32)
    y = np.load(os.path.join(FEAT, ds, "labels.npy")).astype(np.int64)
    return X, y


def coarse_labels(ds, y):
    """Natural compound structure: returns (compound label per image) for cifar100 / omniglot / officehome."""
    if ds == "cifar100":
        import pyarrow.parquet as pq
        f = sorted(glob.glob(os.path.join(CACHE, "data", "hf", "cifar100", "**", "*.parquet"), recursive=True))[0]
        t = pq.read_table(f, columns=["fine_label", "coarse_label"])
        fine = np.array(t.column("fine_label").to_pylist()); co = np.array(t.column("coarse_label").to_pylist())
        assert np.array_equal(fine, y), "cifar100 label order mismatch"
        return co
    if ds == "omniglot":
        import torchvision.datasets as D
        d = D.Omniglot(os.path.join(CACHE, "data"), background=False, download=False)
        alpha = {a: i for i, a in enumerate(d._alphabets)}
        char_alpha = np.array([alpha[c.replace("/", "\\").split("\\")[0]] for c in d._characters])
        return char_alpha[y]
    if ds in ("officehome", "pacs"):
        return y.copy()          # categories are the compounds; domains are the components
    raise ValueError(ds)


def components(ds, y):
    """Component (irreducible part) label per image for natural compounds (fine class or domain)."""
    if ds in ("officehome", "pacs"):
        return np.load(os.path.join(FEAT, ds, "domains.npy"))
    return y.copy()


def split_labels(lab, seed=0, frac=0.5):
    """Class-disjoint split of the label set `lab` (one label per image). Returns (base_idx, novel_idx)."""
    rng = np.random.RandomState(seed)
    cls = rng.permutation(np.unique(lab))
    nb = int(round(frac * len(cls)))
    base = np.isin(lab, cls[:nb])
    return np.where(base)[0], np.where(~base)[0]


def synth_compounds(y, B, seed=0):
    """Compound label = index of a random group of B fine classes (classes left over are dropped)."""
    rng = np.random.RandomState(1000 + seed)
    fine = rng.permutation(np.unique(y))
    G = len(fine) // B
    lab = np.full(len(y), -1)
    for g in range(G):
        lab[np.isin(y, fine[g * B:(g + 1) * B])] = g
    return lab


def episodes_imbalanced(lab, idx, N=5, K=1, Q=15, T=1000, seed=1, alpha=2.0):
    """Realistic transductive episodes (Veilleux et al. 2021): query class proportions ~ Dirichlet(alpha),
    total N*Q queries, at least one per class. Fixed total size, so episodes can be batched."""
    rng = np.random.RandomState(seed)
    lab_i = lab[idx]
    by = {c: idx[lab_i == c] for c in np.unique(lab_i) if c >= 0}
    M = N * Q
    cls = np.array([c for c in by if len(by[c]) >= K + 1])
    S = np.empty((T, N * K), np.int64); Qi = np.empty((T, M), np.int64); Yq = np.empty((T, M), np.int64)
    t = 0
    while t < T:
        cs = rng.choice(cls, N, replace=False)
        p = rng.dirichlet(np.full(N, alpha))
        cnt = rng.multinomial(M - N, p) + 1
        if any(cnt[j] + K > len(by[c]) for j, c in enumerate(cs)):
            continue
        pos = 0
        for j, c in enumerate(cs):
            ids = rng.choice(by[c], K + cnt[j], replace=False)
            S[t, j * K:(j + 1) * K] = ids[:K]
            Qi[t, pos:pos + cnt[j]] = ids[K:]; Yq[t, pos:pos + cnt[j]] = j
            pos += cnt[j]
        t += 1
    Ys = np.repeat(np.arange(N), K)[None].repeat(T, 0)
    return S, Ys, Qi, Yq


def episodes(lab, idx, N=5, K=1, Q=15, T=1000, seed=1, comp=None, cover=False):
    """Batched episodes over the images `idx` with labels `lab`.

    Returns S (T, N*K) support indices, Ys (T, N*K) labels in 0..N-1 (class-major order), Qi (T, N*Q), Yq (T, N*Q).
    Q is reduced to (median class size - K) for small classes. If comp is given and cover=True, the K supports
    of a class are drawn to cover as many distinct components as possible (round-robin over components).
    """
    rng = np.random.RandomState(seed)
    lab_i = lab[idx]
    by = {c: idx[lab_i == c] for c in np.unique(lab_i) if c >= 0}
    Q = int(max(1, min(Q, np.median([len(v) for v in by.values()]) - K)))
    cls = np.array([c for c in by if len(by[c]) >= K + Q])
    assert len(cls) >= N, f"only {len(cls)} classes with >= {K + Q} images"
    S = np.empty((T, N * K), np.int64); Qi = np.empty((T, N * Q), np.int64)
    for t in range(T):
        cs = rng.choice(cls, N, replace=False)
        for j, c in enumerate(cs):
            pool = by[c]
            if comp is not None and cover:
                cm = comp[pool]
                groups = [rng.permutation(pool[cm == u]) for u in rng.permutation(np.unique(cm))]
                order, r = [], 0
                while len(order) < len(pool):
                    for g in groups:
                        if r < len(g):
                            order.append(g[r])
                    r += 1
                sup = np.array(order[:K])
                rest = np.setdiff1d(pool, sup)
                qq = rng.choice(rest, Q, replace=False)
            else:
                ids = rng.choice(pool, K + Q, replace=False)
                sup, qq = ids[:K], ids[K:]
            S[t, j * K:(j + 1) * K] = sup
            Qi[t, j * Q:(j + 1) * Q] = qq
    Ys = np.repeat(np.arange(N), K)[None].repeat(T, 0)
    Yq = np.repeat(np.arange(N), Q)[None].repeat(T, 0)
    return S, Ys, Qi, Yq


class Feats:
    """CL2N features on the GPU: x <- (x - mu_base) / ||x - mu_base||, optionally followed by a quotient map."""

    def __init__(self, X, base_idx):
        Xt = torch.tensor(X, device=DEV)
        self.mu = Xt[base_idx].mean(0)
        Z = Xt - self.mu
        self.Z = Z / Z.norm(dim=1, keepdim=True).clamp_min(1e-8)

    def quotient(self, base_idx, base_lab, shrink=0.5):
        """Shrinkage-LDA whitening by the pooled base within-class covariance (Gaussian nuisance quotient)."""
        Zb = self.Z[base_idx]
        lb = torch.tensor(base_lab, device=DEV)
        d = Zb.shape[1]
        Sw = torch.zeros(d, d, device=DEV)
        for c in torch.unique(lb):
            D = Zb[lb == c] - Zb[lb == c].mean(0)
            Sw += D.T @ D
        Sw /= len(Zb)
        S = (1 - shrink) * Sw + shrink * Sw.trace() / d * torch.eye(d, device=DEV)
        e, V = torch.linalg.eigh(S)
        W = V @ torch.diag(e.clamp_min(1e-10) ** -0.5) @ V.T
        Z = (self.Z - Zb.mean(0)) @ W
        out = Feats.__new__(Feats)
        out.mu = self.mu
        out.Z = Z / Z.norm(dim=1, keepdim=True).clamp_min(1e-8)
        return out

    def batch(self, S, Ys, Qi, Yq):
        g = lambda a: torch.as_tensor(a, device=DEV)
        return self.Z[g(S)], g(Ys), self.Z[g(Qi)], g(Yq)
