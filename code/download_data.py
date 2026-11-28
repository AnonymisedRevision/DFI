"""Download the eleven image datasets of the paper into FSL_CACHE/data (default ~/fsl_cache/data).

Hugging Face parquet files are fetched at the exact dataset revision used for the paper and verified by SHA-256;
torchvision datasets are fetched with torchvision's own MD5 checks.

usage:  python download_data.py                 # everything
        python download_data.py eurosat svhn    # a subset
"""
import hashlib
import os
import sys

import images as IM

# name -> (repository, revision, [(file, sha256), ...]); files are stored under FSL_CACHE/data/hf/<name>/<file>
HF = {
    "cifar100": ("uoft-cs/cifar100", "aadb3af77e9048adbea6b47c21a81e47dd092ae5",
                 [("cifar100/test-00000-of-00001.parquet",
                   "98776c529bb146a9c791229df74a5cf076be9b43d82dbbd334b6a7788d73dc68")]),
    "eurosat": ("timm/eurosat-rgb", "b4e28552cd5f3932b6abc37eb20d3e84901ad728",
                [("data/test-00000-of-00001.parquet",
                  "6e4eb099d29a06026da2272c209afc5d82af287880199dbc4a78fece7c5939d3")]),
    "resisc45": ("timm/resisc45", "fe12fc5f1b7606543b0355eda392f1ddc54625c6",
                 [("data/test-00000-of-00001.parquet",
                   "55b3bd4bb0005b31a95d53a378a5a371ad4669768fca70502aa5d6d518fe80fe")]),
    "dtd": ("tanganke/dtd", "d2afa97d9f335b1a6b3b09c637aef667f98f966e",
            [("data/test-00000-of-00001.parquet",
              "3e137d5255ddd649a004f19e6b36f170572e2d6504b047f2f4fdb616180fdce3")]),
    "pets": ("timm/oxford-iiit-pet", "089695c834a7deb60505b7cc506672db1c31a6aa",
             [("data/test-00000-of-00001.parquet",
               "0997d4744ee6740e96f17f56b40b97c70076a4e4dad565bc63d0ffd03906f754")]),
    "cub": ("bentrevett/caltech-ucsd-birds-200-2011", "1ef09e021b0b65b40337f6f285909656f407f6e0",
            [("data/test-00000-of-00002.parquet",
              "fb0c8ac3d2357353689f07444f0d29e27a36f76faaaad1a13451494816a5c608"),
             ("data/test-00001-of-00002.parquet",
              "180fe23f22750c6f9e96f4ce986be8b1268cbb3c6dba6222ac902704ae24a286")]),
    "officehome": ("flwrlabs/office-home", "d430d44779e929b335be368ab3456484e5de36bb",
                   [("data/train-00000-of-00003.parquet",
                     "a2519afebd495007309a3b8252a8f1eb8b1075c74a5e423fea54d24487e1edb1"),
                    ("data/train-00001-of-00003.parquet",
                     "8ce4a279c2fdf36ce3b84f3b00831c54ccc98dc0b4317af4891a819f6d66aab1"),
                    ("data/train-00002-of-00003.parquet",
                     "76eacc8b09fcf352e163a781c71460477462d246f842839bc977539444623330")]),
}
TORCHVISION = ["svhn", "gtsrb", "omniglot", "flowers102"]


def sha256(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def get_hf(name):
    from huggingface_hub import hf_hub_download
    repo, rev, files = HF[name]
    folder = os.path.join(IM.ROOT, "hf", name)
    for fn, digest in files:
        path = os.path.join(folder, fn)
        if not (os.path.exists(path) and sha256(path) == digest):
            hf_hub_download(repo, fn, repo_type="dataset", revision=rev, local_dir=folder)
        got = sha256(path)
        if got != digest:
            raise RuntimeError(f"{name}/{fn}: SHA-256 {got} differs from the expected {digest}")
    print(f"OK {name} ({repo}@{rev[:8]})", flush=True)


def get_torchvision(name):
    import torchvision.datasets as D
    if name == "svhn":
        D.SVHN(IM.ROOT, split="test", download=True)
    elif name == "gtsrb":
        D.GTSRB(IM.ROOT, split="test", download=True)
    elif name == "omniglot":
        D.Omniglot(IM.ROOT, background=False, download=True)      # the 20 evaluation alphabets
    elif name == "flowers102":
        D.Flowers102(IM.ROOT, split="test", download=True)        # downloads all 8,189 images and the splits
    print(f"OK {name} (torchvision)", flush=True)


def main(names):
    os.makedirs(IM.ROOT, exist_ok=True)
    for name in names:
        if name in HF:
            get_hf(name)
        elif name in TORCHVISION:
            get_torchvision(name)
        else:
            raise ValueError(f"unknown dataset {name!r}; choose from {sorted(HF) + TORCHVISION}")


if __name__ == "__main__":
    main(sys.argv[1:] or IM.ALL)
