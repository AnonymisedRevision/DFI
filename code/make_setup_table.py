"""Table of benchmarks (classes, images, base/novel split) -> paper/tab_data.tex"""
import os
import numpy as np
from fsl.data import load_features, split_labels, DATASETS, DS_NAMES

DOMAIN = {"cifar100": "objects (32 px)", "cub": "birds", "dtd": "textures", "eurosat": "satellite", "flowers102": "flowers",
          "gtsrb": "traffic signs", "omniglot": "characters", "pets": "cats \\& dogs", "resisc45": "aerial scenes",
          "svhn": "house numbers"}
rows = []
for ds in DATASETS:
    _, y = load_features(ds, "dinov2")
    b, n = split_labels(y, seed=0)
    c = np.bincount(y)
    c = c[c > 0]
    rows.append(f"{DS_NAMES[ds]} & {DOMAIN[ds]} & {len(c)} & {len(y)} & {len(np.unique(y[b]))}/{len(np.unique(y[n]))} & "
                f"{c.min()}--{c.max()} \\\\")
tex = "\n".join(["\\begin{table}[t]", "\\centering", "\\caption{Benchmarks (test splits). Classes are split once at random "
                 "into base and novel halves.}", "\\label{tab:data}", "\\setlength{\\tabcolsep}{3pt}\\footnotesize",
                 "\\begin{tabular}{llrrcc}", "\\toprule",
                 "Dataset & Domain & Classes & Images & Base/novel & Img./class \\\\", "\\midrule"] + rows +
                ["\\bottomrule", "\\end{tabular}", "\\end{table}"])
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper_assets", "tab_data.tex"), "w").write(tex)
print(tex)
