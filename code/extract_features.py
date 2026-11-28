"""Frozen features of the five encoders for every benchmark.

Writes <out>/<dataset>/<timm name>.npy (float16, one row per image in the order of images.load), labels.npy and, for
Office-Home, domains.npy; <out> defaults to FSL_CACHE/features. Preprocessing: bicubic resize of the short side to 224,
centre crop 224, the encoder's own mean and standard deviation (timm data config); forward pass with fp16 autocast,
batch 128; pooled pre-logit embedding (class token for the ViTs, global average pooling for ResNet-50).
Existing feature files are kept.

usage: python extract_features.py [--datasets dtd,eurosat] [--backbones dinov2,clip] [--out DIR]
"""
import os
import time
import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import timm
import torchvision.transforms as T

import images as IM
from fsl.data import FEAT, BACKBONES

CLEAN = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.PILToTensor()])


def decode(ds, workers=12):
    X = np.empty((len(ds), 3, 224, 224), dtype=np.uint8)

    def work(i):
        X[i] = CLEAN(ds.image(i)).numpy()
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, range(len(ds))))
    return X


def make_model(name):
    kw = {"img_size": 224} if "dinov2" in name else {}
    m = timm.create_model(name, pretrained=True, num_classes=0, **kw)
    return m.eval(), timm.data.resolve_model_data_config(m)


@torch.no_grad()
def run(model, cfg, X, bs=128, dev="cuda"):
    mean = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)
    model = model.to(dev)
    out = []
    for s in range(0, len(X), bs):
        xb = torch.from_numpy(X[s:s + bs]).to(dev, non_blocking=True).float().div_(255.0)
        xb = (xb - mean) / std
        with torch.autocast("cuda", dtype=torch.float16):
            f = model(xb)
        out.append(f.float().cpu().numpy().astype(np.float16))
    model.cpu()
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(IM.ALL))
    ap.add_argument("--backbones", default=",".join(BACKBONES))
    ap.add_argument("--out", default=FEAT)
    a = ap.parse_args()
    names = [BACKBONES.get(b, b) for b in a.backbones.split(",")]
    for ds_name in a.datasets.split(","):
        odir = os.path.join(a.out, ds_name)
        os.makedirs(odir, exist_ok=True)
        ds = IM.load(ds_name)
        np.save(os.path.join(odir, "labels.npy"), ds.labels.astype(np.int64))
        if ds_name in IM.DOMAINS:
            np.save(os.path.join(odir, "domains.npy"), IM.domains(ds_name))
        todo = [b for b in names if not os.path.exists(os.path.join(odir, b + ".npy"))]
        if not todo:
            print(f"[{ds_name}] all features present", flush=True)
            continue
        t0 = time.time()
        X = decode(ds)
        print(f"[{ds_name}] decoded {len(X)} images, {len(np.unique(ds.labels))} classes in {time.time() - t0:.0f}s",
              flush=True)
        for b in todo:
            t1 = time.time()
            m, cfg = make_model(b)
            F = run(m, cfg, X)
            np.save(os.path.join(odir, b + ".npy"), F)
            print(f"   {b:44s} dim {F.shape[1]:4d}  {time.time() - t1:.0f}s", flush=True)
            del m
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
