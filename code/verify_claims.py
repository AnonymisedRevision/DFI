"""Print the quantities behind every qualitative claim of the experiments section (sanity check)."""
import math, glob, os
import numpy as np
from make_rev import (Cells, main_keys, load_old_dsn, parse_cmp, PAIRS, TRA_BASE, IND_BASE, best_of, friedman_holm,
                      ROOT)
from fsl.data import DATASETS

C = Cells("main", extra=load_old_dsn())
for st in ("raw", "quot"):
    ks = main_keys(C, 5, st)
    print(f"\n===== {st}, 5-shot, {len(ks)} cells")
    for h, b in PAIRS:
        cal_inf = [C.kw(k, h)["T"] for k in ks]
        frac_inf = np.mean([math.isinf(t) for t in cal_inf])
        gap_ora = C.avg(ks, h, "oracle") - C.avg(ks, h)
        fx, fkw = C.fixed(ks, h)
        worst = min(C.acc(k, h) - max(C.acc(k, h, "inf"), C.acc(k, h, "zero") if C.ep(k, h, "zero") is not None
                                      else -1) for k in ks)
        print(f"{h}: frac cells with calibrated T=inf {frac_inf:.2f}; oracle-cal {gap_ora:.2f}; fixed {fx:.2f} ({fkw}) vs "
              f"cal {C.avg(ks, h):.2f}; worst cal - better end {worst:.2f}")
    bt, bv = best_of(C, ks, TRA_BASE); bd, bdv = best_of(C, ks, ["dfi_g", "dfi_d"])
    print("best trans baseline", bt, round(bv, 2), "best DFI", bd, round(bdv, 2))
    bi, biv = best_of(C, ks, IND_BASE); bdi, bdiv = best_of(C, ks, ["dfi_i", "dfi_l"])
    print("best ind baseline", bi, round(biv, 2), "best DFI", bdi, round(bdiv, 2))
    for m in ["ncc", "ncc_euc", "nn1", "knn", "fknn", "frnn", "parzen", "dfi_i", "maslov_n", "owa2", "boltz2", "logreg",
              "dfi_l", "dsn", "imp"]:
        print(f"   {m:9s} {C.avg(ks, m):.2f}")
    for ds in DATASETS:
        kd = [k for k in ks if k[1] == ds]
        print(f"   ends {ds:10s} I: {C.diff(kd, 'dfi_i', 'zero', 'dfi_i', 'inf'):+.2f}  G: {C.diff(kd, 'dfi_g', 'zero', 'dfi_g', 'inf'):+.2f}"
              f"  cal-inf I {C.diff(kd, 'dfi_i', 'cal', 'dfi_i', 'inf'):+.2f} G {C.diff(kd, 'dfi_g', 'cal', 'dfi_g', 'inf'):+.2f}")
    p, adj = friedman_holm(C, ks, TRA_BASE + ["dfi_g", "dfi_d"], "dfi_d")
    print("Friedman p", p, "Holm DFI-D:", {m: (round(d, 2), round(q, 4)) for m, (d, q) in adj.items()})
    p, adj = friedman_holm(C, ks, TRA_BASE + ["dfi_g", "dfi_d"], "dfi_g")
    print("Holm DFI-G:", {m: (round(d, 2), round(q, 4)) for m, (d, q) in adj.items()})
    p, adj = friedman_holm(C, ks, IND_BASE + ["dfi_i", "dfi_l"], "dfi_i")
    print("Holm DFI-I:", {m: (round(d, 2), round(q, 4)) for m, (d, q) in adj.items()})
kr, kq = main_keys(C, 5, "raw"), main_keys(C, 5, "quot")
print("\nquotient gain per method:", {m: round(C.avg(kq, m) - C.avg(kr, m), 2) for m in TRA_BASE + ["dfi_g", "dfi_d"]})
if glob.glob(os.path.join(ROOT, "results", "grid", "compound", "*.npz")):
    Cc = Cells("compound", parse=parse_cmp)
    kc = [k for k in Cc.key if k[2] == 5]
    print("\n===== compound 5-shot", len(kc))
    for m in ["ncc_euc", "nn1", "logreg", "parzen", "dfi_i", "dfi_l", "ptmap", "lp", "tim", "dfi_g", "dfi_d", "dfi_p"]:
        print(f"   {m:9s} cal {Cc.avg(kc, m):.2f} inf {Cc.avg(kc, m, 'inf'):.2f} zero {Cc.avg(kc, m, 'zero'):.2f}")
