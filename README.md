# DFI: dequantised few-shot inference

Code, per-episode results, and every generated table, number and figure of the manuscript *"Between Probability and
Possibility: A Point-Free, Tame Theory of Few-Shot Inference"* (under review).

**This repository is anonymised for double-anonymous review.**

On the frame of observable regions of the feature space, a support set defines a *valuation* (prototypes integrate it)
and a *possibility* (the nearest exemplar is its join). Maslov's dequantisation, the temperature-controlled
log-mean-exponential `M_T(a) = T log mean_k exp(a_k / T)` of the query-to-support similarities, runs between the two: the
mean at `T = inf`, the maximum at `T = 0`. Five axioms on evidence aggregation leave exactly this curve, and a
second-order, dequantised kernel-mean discrepancy contains the Euclidean nearest centroid and the nearest exemplar
exactly. O-minimal geometry bounds the decision changes along the curve and makes it safe to calibrate the logic `T` on
base classes. The **DFI heads** put the logic into five classifiers on frozen features: DFI-I and DFI-L (inductive),
DFI-G, DFI-D and DFI-P (transductive).

## Contents

| Path | Content |
|---|---|
| `code/fsl/methods.py` | every classifier of the paper, batched on the GPU: the DFI heads, the baselines and the ablations |
| `code/fsl/data.py` | cached features, class-disjoint splits, batched episodes, compound protocols, quotient features |
| `code/` | data download, feature extraction, every experiment, offline analysis, tables and figures |
| `code/reproduce.py` | runs everything, stage by stage |
| `code/tests/test_theory.py` | data-free numerical checks of the theorems and of the implementation (CPU, seconds) |
| `results/archives/` | every per-episode result of the paper (11 zip archives, 148 MB), unpacked by `reproduce.py unpack` |
| `results/*.json` | algorithm and theory checks, the synthetic study, and `rev.json` (every summary quantity) |
| `paper_assets/` | the LaTeX tables of the paper and of its supplement, and `numbers_rev.tex` (every number quoted in the text) |
| `figures/` | every data figure of the paper and of its supplement (vector PDF and PNG) |

## Installation

Tested with Python 3.13.5 on Windows 10 (Intel i7-11800H CPU, 32 GB RAM, NVIDIA RTX 3070 Laptop GPU with 8 GB,
CUDA 11.8).

```bash
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

A CPU-only PyTorch is enough for the quick reproduction and the tests below.

## Reproducing the paper

### Every table, number and figure in a few minutes, without data or GPU

```bash
python code/reproduce.py unpack assets compare   # unpack the results, regenerate all assets, compare with the manuscript
python code/reproduce.py tests                   # data-free checks of the theory and of the implementation
python code/reproduce.py claims                  # print the quantities behind every qualitative claim of the text
```

`compare` checks the regenerated files against the SHA-256 manifests of the versions used in the manuscript and reports
`paper_assets: 18 of 18 files identical` (every table of the paper and of the supplement and the 147 number macros of
the text) and `figures: 10 of 10 files identical`. Figure bytes also depend on the matplotlib and FreeType versions; with
other versions, compare the figures visually. The setup table (Table S1) is regenerated only when the cached features
exist; otherwise the shipped version is kept.

### Everything from the raw images

Data and features are written to `FSL_CACHE` (environment variable; default `~/fsl_cache`, about 4 GB).

```bash
python code/reproduce.py                          # data features experiments assets compare claims tests
python code/reproduce.py data features            # or any subset of the stages, in the given order
python code/reproduce.py experiments --dry-run    # print the commands of a stage without running them
```

| Stage | What it does | Time on the machine above |
|---|---|---|
| `data` | downloads the eleven datasets at pinned revisions, verified by SHA-256 (`code/download_data.py`) | depends on bandwidth (3.3 GB) |
| `features` | frozen features of the five encoders for every image (`code/extract_features.py`) | about 15 minutes |
| `experiments` | every experiment of the paper (table below) | about 18 hours |
| `assets` | tables, numbers and figures from `results/` (`code/make_rev.py`, `code/make_figures2.py`) | about 2 minutes |
| `compare` | regenerated assets against the manuscript versions (SHA-256) | seconds |
| `claims` | the quantities behind every qualitative claim (`code/verify_claims.py`) | seconds |
| `tests` | data-free checks of the theory (`code/tests/test_theory.py`) | seconds |

The `experiments` stage runs, in this order:

| Command (in `code/`) | Output | Time |
|---|---|---|
| `run_grid.py main --backbones dinov2,clip,dino,vitsup,rn50` | `results/grid/main` (200 cells) | 5.1 h |
| `run_main.py --methods dsn` | `results/raw/main` (the DSN baseline on the same episodes) | 6 min |
| `run_grid.py compound --backbones dinov2,clip --shots 5,10` | `results/grid/compound` (44 cells) | 3.6 h |
| `run_grid.py imb --backbones dinov2,clip --shots 1,5` | `results/grid/imb` (38 cells) | 0.7 h |
| `run_checks2.py sinkhorn,timsched,switches,ncal,cost` | `results/checks2.json` | 0.5 h |
| `run_grid.py shots ...` (two commands, see `code/reproduce.py`) | `results/grid/shots` (108 cells) | 4.2 h |
| `run_grid.py seeds ... --seeds 1,2,3,4,5,6,7,8,9` | `results/grid/seeds` (360 cells) | 2.6 h |
| `run_extra.py fair2` | `results/raw/fair2` (equal tuning effort) | 1.0 h |
| `theory_checks.py` | `results/theory_checks.json` | 1 min |
| `synth2.py` (CPU) | `results/synth2.json` | 3 min |

`run_grid.py`, `run_main.py` and `run_extra.py` skip the cells whose result files exist; the checks and the synthetic
study are always recomputed. To recompute everything, run the stages in a fresh copy of the repository without
`unpack`, or delete `results/grid` and `results/raw` first.

Seeds are fixed everywhere: the class split of every dataset (seed 0; seeds 1 to 9 for the class-split study), the 200
calibration episodes drawn from base classes and the 1000 evaluation episodes drawn from novel classes in every cell
(identical for every method), and the random unions of the compound protocols. TF32 is disabled. On the machine above,
`extract_features.py` reproduces the cached features of the paper bit for bit (checked on DTD with all five encoders,
GTSRB and Office-Home), and rerunning the experiments reproduces the shipped results bit for bit (checked on all 200
DSN cells, on main, compound and imbalance cells, the theory checks, the synthetic study and the switch counts). On
other GPUs, drivers or library versions, half-precision features and iterative solvers can differ in the last bits; the
shipped `results/` are those reported in the paper.

## Using the DFI heads on your own features

```python
import sys; sys.path.insert(0, "code")
import torch
from fsl import methods as M

# Fs: (E, N*K, d) support features of E tasks in class-major order (rows c*K .. c*K+K-1 are class c),
# Fq: (E, Q, d) query features; both L2-normalised (the paper first centres them by the base-class mean).
N, K = 5, 5
Fs, Fq = M.l2n(torch.randn(8, N * K, 384)), M.l2n(torch.randn(8, 75, 384))
s_i = M.INDUCTIVE["dfi_i"](Fs, Fq, N, T=0.05)               # DFI-I: second-order dequantised evidence
s_g = M.TRANSDUCTIVE["dfi_g"](Fs, Fq, N, T=0.05, tau=0.1)   # DFI-G: generative transduction, balanced class masses
pred = s_g.argmax(-1)                                        # (E, Q) predicted classes
```

`T = inf` gives the Euclidean nearest centroid (DFI-I) and prototype transduction (DFI-G), `T = 0` the nearest
exemplar. The paper selects `T` and every other hyper-parameter on episodes drawn from base classes only:
`code/run_grid.py` lists the grids, and `code/analyse_grid.py` implements the selection rules (argmax, and the safe
paired rule of Proposition 12).

## Protocol in brief

- **Benchmarks**: the test splits of ten datasets (below); the classes of each are split once at random into base and
  novel halves. Office-Home (four domains) enters only the compound protocols.
- **Encoders** (frozen, `timm`): DINOv2 ViT-S/14 (`vit_small_patch14_dinov2.lvd142m`), CLIP ViT-B/16
  (`vit_base_patch16_clip_224.openai`), DINO ViT-S/16 (`vit_small_patch16_224.dino`), a supervised ViT-S/16
  (`vit_small_patch16_224.augreg_in21k_ft_in1k`) and ResNet-50 (`resnet50.a1_in1k`).
- **Features**: raw (CL2N: centred by the base-class mean and L2-normalised) and quotient (shrinkage-LDA whitening by the
  pooled within-class covariance of base classes).
- **Tasks**: 5-way K-shot (10- and 20-way in the way study) with 15 queries per class (fewer for small classes); 1000
  evaluation episodes on novel classes per cell; every hyper-parameter, the logic `T` included, is selected on 200
  episodes from base classes.
- **Compound concepts**: a class is a union of B random fine classes (B = 2, 3 on CIFAR-100, DTD, GTSRB and RESISC45),
  a CIFAR-100 superclass, an Omniglot alphabet, or an Office-Home category across its four domains.
- **Full-grid logging**: every method is evaluated at every point of its grid on every episode, and the selection rules
  (argmax on base episodes, the safe paired rule, the two ends of the curve, the oracle) are applied offline.

## Where every table, figure and number comes from

| Paper element | Script (`code/`) | Results (`results/`) |
|---|---|---|
| Every number quoted in the text (`paper_assets/numbers_rev.tex`) | `make_rev.py` | all of the below |
| Table I (axioms) | theory; checked numerically by `tests/test_theory.py` | none |
| Table II (what each DFI head adds) | `make_rev.py` | `grid/main`, `grid/compound` |
| Table III (compound concepts and topology shift) | `make_rev.py` | `grid/compound` |
| Fig. 1 (the two ends against the calibrated logic) | `make_figures2.py ends` | `grid/main`, `grid/compound` |
| Fig. 2 (no universal logic, synthetic study) | `synth2.py`, `make_figures2.py synth2` | `synth2.json` |
| Fig. 3 (finite decision path; calibrated logic against components per class) | `run_checks2.py switches`, `make_figures2.py checks2` | `checks2.json`, `grid/main`, `grid/compound` |
| Sinkhorn residuals, TIM-GD schedule, calibration size, cost | `run_checks2.py` | `checks2.json` |
| Equal tuning effort | `run_extra.py fair2` | `raw/fair2` |
| Table S1 (benchmarks) | `make_setup_table.py` | cached labels |
| Tables S2 to S7 (per benchmark; 5 and 1 shots; raw and quotient features) | `make_rev.py` | `grid/main`, `raw/main` (DSN) |
| Table S8 (curves from mean to max at equal budget) | `make_rev.py` | `grid/main`, `grid/compound` |
| Fig. S1 (convergence of DFI-G) | `theory_checks.py`, `make_figures2.py checks2` | `theory_checks.json` |
| Fig. S2 (accuracy along the logic on base and novel classes) | `make_figures2.py paths2` | `grid/main` |
| Tables S9 and S10 (compound concepts, 5 and 10 shots) | `make_rev.py` | `grid/compound` |
| Table S11 (topology shift per head) | `make_rev.py` | `grid/compound` |
| Table S12 (shots and ways) | `make_rev.py` | `grid/shots`, `grid/main` |
| Table S13 (class splits) | `make_rev.py` | `grid/seeds`, `grid/main` |
| Table S14 (class-imbalanced transduction) | `make_rev.py` | `grid/imb`, `grid/main` |
| Tables S15 to S20 (every cell with 95% confidence intervals) | `make_rev.py` | `grid/main`, `raw/main` |

Formats. `results/grid/<mode>/<tag>.npz` holds, for every method and episode set (`cal`: base classes, `ev`: novel
classes; `calfine`/`evfine`: fine classes of the compound protocols), the per-episode accuracies at every grid point
(`<method>|<set>|acc`, grid points x episodes), per-class accuracies on calibration sets (`|pc`), `N_eff/K` (`|neff`) and
Sinkhorn residuals (`|resid`); `<tag>.json` lists the grids, `<tag>_ids.npz` the classes of the calibration episodes.
Tags: `<encoder>_<dataset>_N<ways>K<shots>_<raw|quot>_s<split>` (main, shots, seeds), `<encoder>_<protocol>_K<shots>`
(compound), `<encoder>_<dataset>_K<shots>` (imb). `results/raw/main/*.npz` holds the per-episode accuracies of DSN,
`results/raw/fair2/*.npz` those of the equal-effort comparison (`tim12`, `dfid48`).

## Datasets

`code/download_data.py` fetches CIFAR-100 (`uoft-cs/cifar100`), CUB-200-2011 (`bentrevett/caltech-ucsd-birds-200-2011`),
DTD (`tanganke/dtd`), EuroSAT (`timm/eurosat-rgb`), Oxford-IIIT Pets (`timm/oxford-iiit-pet`), RESISC45
(`timm/resisc45`) and Office-Home (`flwrlabs/office-home`) from the Hugging Face Hub at fixed revisions, and SVHN, GTSRB,
Omniglot and Flowers-102 with `torchvision`. Every dataset remains subject to its own licence and terms of use.

| Dataset | Split used | Images | Classes |
|---|---|---|---|
| CIFAR-100 | test | 10,000 | 100 |
| CUB-200-2011 | test | 5,794 | 200 |
| DTD | test | 1,880 | 47 |
| EuroSAT | test | 5,400 | 10 |
| Flowers-102 | all images | 8,189 | 102 |
| GTSRB | test, at most 150 per class | 5,400 | 43 |
| Omniglot | evaluation alphabets | 13,180 | 659 |
| Oxford-IIIT Pets | test | 3,669 | 37 |
| RESISC45 | test | 6,300 | 45 |
| SVHN | test, 300 per class | 3,000 | 10 |
| Office-Home | all four domains | 15,588 | 65 |

## License

MIT (see `LICENSE`).
