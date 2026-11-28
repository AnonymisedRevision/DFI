"""Reproduce the paper, stage by stage (run from any folder).

  python code/reproduce.py unpack       extract the shipped per-episode results (results/archives/*.zip -> results/)
  python code/reproduce.py assets       every table, number and figure of the paper from results/ (CPU, minutes)
  python code/reproduce.py compare      compare paper_assets/ and figures/ with the versions used in the manuscript
  python code/reproduce.py claims       print the quantities behind every qualitative claim (verify_claims.py)
  python code/reproduce.py tests        data-free checks of the theory and of the implementation (CPU, seconds)
  python code/reproduce.py data         download the eleven datasets into FSL_CACHE/data
  python code/reproduce.py features     frozen features of the five encoders (GPU)
  python code/reproduce.py experiments  every experiment of the paper (GPU); cells whose result files exist are skipped
  python code/reproduce.py              data features experiments assets compare claims tests, in this order

Several stages can be given at once (python code/reproduce.py unpack assets compare). --dry-run prints the commands.
"""
import hashlib
import os
import subprocess
import sys
import zipfile

CODE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CODE)
ARCH = os.path.join(ROOT, "results", "archives")
FEATURES = os.path.join(os.environ.get("FSL_CACHE", os.path.join(os.path.expanduser("~"), "fsl_cache")), "features")
SHOT_M = "ncc,ncc_euc,nn1,parzen,dfi_i,logreg,ptmap,lp,tim,dfi_g,dfi_d"
SEED_M = "ncc,ncc_euc,nn1,parzen,dfi_i,logreg,ptmap,lp,tim,dfi_g,dfi_p"

EXPERIMENTS = [   # in the order of the paper's runs; about 18 GPU hours on one laptop GPU in total
    ["run_grid.py", "main", "--backbones", "dinov2,clip,dino,vitsup,rn50"],
    ["run_main.py", "--methods", "dsn"],
    ["run_grid.py", "compound", "--backbones", "dinov2,clip", "--shots", "5,10"],
    ["run_grid.py", "imb", "--backbones", "dinov2,clip", "--shots", "1,5"],
    ["run_checks2.py", "sinkhorn,timsched,switches,ncal,cost"],
    ["run_grid.py", "shots", "--backbones", "dinov2,clip", "--shots", "2,3,10,20", "--ways", "5", "--settings", "raw",
     "--methods", SHOT_M],
    ["run_grid.py", "shots", "--backbones", "dinov2,clip", "--shots", "5", "--ways", "10,20", "--settings", "raw",
     "--methods", SHOT_M],
    ["run_grid.py", "seeds", "--backbones", "dinov2,clip", "--shots", "5", "--settings", "raw,quot",
     "--seeds", "1,2,3,4,5,6,7,8,9", "--methods", SEED_M],
    ["run_extra.py", "fair2"],
    ["theory_checks.py"],
    ["synth2.py"],
]
ASSETS = [["make_rev.py"], ["make_figures2.py", "ends", "synth2", "checks2", "paths2"]]
DRY = False


def run(args, env=None):
    print(">>", "python", " ".join(args), flush=True)
    if DRY:
        return
    r = subprocess.run([sys.executable] + [os.path.join(CODE, args[0])] + args[1:], cwd=CODE, env=env)
    if r.returncode != 0:
        sys.exit(f"stage failed: {' '.join(args)} (exit status {r.returncode})")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_sums(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            digest, name = line.split(None, 1)
            out[name.strip()] = digest
    return out


def unpack():
    sums = read_sums(os.path.join(ARCH, "SHA256SUMS"))
    for name, digest in sorted(sums.items()):
        path = os.path.join(ARCH, name)
        if sha256(path) != digest:
            sys.exit(f"{name}: SHA-256 mismatch (incomplete download?)")
        if not DRY:
            with zipfile.ZipFile(path) as z:
                z.extractall(ROOT)
        print(f"unpacked {name}", flush=True)


def assets():
    if not os.path.isdir(os.path.join(ROOT, "results", "grid", "main")):
        unpack()
    if os.path.exists(os.path.join(FEATURES, "cifar100", "labels.npy")):
        run(["make_setup_table.py"])          # Table S1 needs the cached labels; otherwise the shipped table is kept
    else:
        print("no cached features: paper_assets/tab_data.tex (Table S1) is kept as shipped", flush=True)
    env = dict(os.environ, SOURCE_DATE_EPOCH="1795824000")   # fixed PDF creation date: byte-reproducible figures
    for a in ASSETS:
        run(a, env)


def compare():
    bad = 0
    for folder, strict in (("paper_assets", True), ("figures", False)):
        sums = read_sums(os.path.join(ROOT, folder, "SHA256SUMS"))
        diff = [n for n, d in sorted(sums.items())
                if not os.path.exists(os.path.join(ROOT, folder, n)) or sha256(os.path.join(ROOT, folder, n)) != d]
        print(f"{folder}: {len(sums) - len(diff)} of {len(sums)} files identical to the manuscript version"
              + (f"; differing: {', '.join(diff)}" if diff else ""), flush=True)
        if diff and strict:
            bad += 1
        elif diff:
            print("   (figure bytes also depend on the matplotlib and FreeType versions; compare them visually)")
    if bad:
        sys.exit("tables or numbers differ from the manuscript version")


def tests():
    run(["tests/test_theory.py"])


STAGES = {
    "unpack": unpack,
    "assets": assets,
    "compare": compare,
    "claims": lambda: run(["verify_claims.py"]),
    "tests": tests,
    "data": lambda: run(["download_data.py"]),
    "features": lambda: run(["extract_features.py"]),
    "experiments": lambda: [run(e) for e in EXPERIMENTS],
}

if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--dry-run" in argv:
        DRY = True
        argv.remove("--dry-run")
    todo = argv or ["data", "features", "experiments", "assets", "compare", "claims", "tests"]
    for s in todo:
        if s not in STAGES:
            sys.exit(f"unknown stage {s!r}; choose from {', '.join(STAGES)}")
    for s in todo:
        print(f"===== {s}", flush=True)
        STAGES[s]()
