"""Raw images of the benchmarks, in the row order of the cached features (FSL_CACHE/features/<ds>/*.npy).

Every dataset yields PIL RGB images and integer labels. Hugging Face parquet files live in FSL_CACHE/data/hf/<name>/,
torchvision datasets in FSL_CACHE/data/ (both written by download_data.py). SVHN and GTSRB are capped at 300 and 150
test images per class (fixed seed); Flowers-102 uses all three official splits; Office-Home uses all images of its four
domains; every other dataset uses its full test split.
"""
import io
import os
import glob

import numpy as np
from PIL import Image

from fsl.data import CACHE, FEAT

ROOT = os.path.join(CACHE, "data")
ALL = ["cifar100", "cub", "dtd", "eurosat", "flowers102", "gtsrb", "omniglot", "pets", "resisc45", "svhn",
       "officehome"]
DOMAINS = {"officehome": ["Real World", "Product", "Art", "Clipart"]}


def _cap_per_class(labels, cap, seed=0):
    rng = np.random.RandomState(seed)
    labels = np.asarray(labels)
    keep = []
    for c in np.unique(labels):
        ids = np.where(labels == c)[0]
        if len(ids) > cap:
            ids = rng.choice(ids, cap, replace=False)
        keep.extend(ids.tolist())
    return np.array(sorted(keep))


def _parquet(name, label_cols=("fine_label", "label", "labels")):
    import pyarrow.parquet as pq
    files = sorted(glob.glob(os.path.join(ROOT, "hf", name, "**", "*.parquet"), recursive=True))
    if not files:
        raise FileNotFoundError(f"no parquet files for {name} under {os.path.join(ROOT, 'hf', name)}; "
                                f"run download_data.py {name}")
    imgs, labels = [], []
    for f in files:
        t = pq.read_table(f)
        cols = t.column_names
        icol = [c for c in cols if c in ("img", "image")][0]
        lcol = [c for c in label_cols if c in cols][0]
        imgs.extend([d["bytes"] for d in t.column(icol).to_pylist()])
        labels.extend(t.column(lcol).to_pylist())
    return (lambda j: Image.open(io.BytesIO(imgs[j]))), labels


def _parquet_domains(name):
    import pyarrow.parquet as pq
    files = sorted(glob.glob(os.path.join(ROOT, "hf", name, "**", "*.parquet"), recursive=True))
    imgs, labels, doms = [], [], []
    for f in files:
        t = pq.read_table(f)
        imgs.extend([d["bytes"] for d in t.column("image").to_pylist()])
        labels.extend(t.column("label").to_pylist())
        doms.extend(t.column("domain").to_pylist())
    return imgs, np.asarray(labels), np.asarray(doms)


class ImageSet:
    """Indexable (PIL RGB image, label) collection in the order of the cached features."""

    def __init__(self, getter, labels, idx=None):
        self.getter = getter
        self.all_labels = np.asarray(labels)
        self.idx = np.arange(len(self.all_labels)) if idx is None else np.asarray(idx)
        self.labels = self.all_labels[self.idx]

    def __len__(self):
        return len(self.idx)

    def image(self, i):
        img = self.getter(int(self.idx[i]))
        return img.convert("RGB") if img.mode != "RGB" else img


def domains(name):
    """Domain index of every image (order of DOMAINS[name]), aligned with load(name)."""
    _, _, doms = _parquet_domains(name)
    norm = {d.lower().replace(" ", "_"): i for i, d in enumerate(DOMAINS[name])}
    return np.array([norm[d.lower().replace(" ", "_")] for d in doms])


def load(name):
    import torchvision.datasets as D
    if name in DOMAINS:
        imgs, labels, _ = _parquet_domains(name)
        return ImageSet(lambda j: Image.open(io.BytesIO(imgs[j])), labels)
    if name in ("cifar100", "eurosat", "resisc45", "dtd", "pets", "cub"):
        return ImageSet(*_parquet(name))
    if name == "svhn":
        d = D.SVHN(ROOT, split="test", download=False)
        labels = d.labels.tolist()
        return ImageSet(lambda j: Image.fromarray(np.transpose(d.data[j], (1, 2, 0))), labels,
                        _cap_per_class(labels, 300))
    if name == "gtsrb":
        d = D.GTSRB(ROOT, split="test", download=False)
        labels = [t for _, t in d._samples]
        return ImageSet(lambda j: Image.open(d._samples[j][0]), labels, _cap_per_class(labels, 150))
    if name == "omniglot":
        d = D.Omniglot(ROOT, background=False, download=False)
        labels = [t for _, t in d._flat_character_images]

        def getter(j):
            img_name, _ = d._flat_character_images[j]
            return Image.open(os.path.join(d.target_folder, d._characters[labels[j]], img_name))
        return ImageSet(getter, labels)
    if name == "flowers102":
        ds = [D.Flowers102(ROOT, split=s, download=False) for s in ("train", "val", "test")]
        files = sum([list(d._image_files) for d in ds], [])
        labels = sum([list(d._labels) for d in ds], [])
        return ImageSet(lambda j: Image.open(files[j]), labels)
    raise ValueError(f"unknown dataset {name!r}; choose from {ALL}")


def cached_labels(name):
    return np.load(os.path.join(FEAT, name, "labels.npy"))
