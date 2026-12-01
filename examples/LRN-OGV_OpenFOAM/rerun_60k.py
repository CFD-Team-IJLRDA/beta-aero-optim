"""Recompute stored blade outlines with a RANS standard (default openfoam_config_30k6.json: 30k mesh,
inlet Mach 0.6027 at every OP, 6000 iterations); first written for the 22k -> 60k migration. Blades = the sorted *.dat files of PROFILES (322-point outlines);
blade k (in that order) -> OUT/OPENFOAM/openfoam_g1_c<k>/; OUT/blades.csv maps k to the profile name. Resumable: blades
with a qois.csv are reloaded by run_blades. Shards split the list (k % N in SHARDS) between machines.
Usage (OpenFOAM + aero env): python rerun_60k.py PROFILES OUT SHARDS/N BUDGET
  e.g. python rerun_60k.py /mnt/Data_B/beta-aero-optim-runs/doe1000_wall2/profiles /mnt/Data_B/beta-aero-optim-runs/doe1000_60k 0,1/10 20
Another standard: RERUN_CONFIG=<config in this folder> (e.g. openfoam_config_30k_lesbc_avg.json; the 22k / 60k configs are in
beta-aero-optim-runs/archive/repo_code_2026-12.tar).
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from aero_optim.simulator.cascade_batch import run_blades  # noqa: E402
from aero_optim.simulator.openfoam import OpenFOAMSimulator  # noqa: E402

prof, out, sh, budget = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
shards, n = sh.split("/")
shards, n = {int(s) for s in shards.split(",")}, int(n)
def name(p):
    return os.path.basename(p)[:-4].removeprefix("blade_")


files = sorted(glob.glob(os.path.join(prof, "*.dat")))
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, f"blades_{os.uname().nodename.split('.')[0]}.csv"), "w") as f:
    f.write("k,name\n" + "".join(f"{k},{name(p)}\n" for k, p in enumerate(files)))
c = json.load(open(os.path.join(HERE, os.environ.get("RERUN_CONFIG", "openfoam_config_30k6.json"))))
c["study"]["file"] = os.path.join(HERE, "baseline_322.dat")
c["study"]["outdir"] = c["optim"]["outdir"] = out
c["simulator"]["ref_input"] = os.path.join(HERE, c["simulator"]["ref_input"])
blades = [(name(p), 1, k, np.loadtxt(p, comments="#")[:, :2]) for k, p in enumerate(files) if k % n in shards]
print(f"{len(blades)} of {len(files)} blades, shards {sorted(shards)} of {n}", flush=True)
print(run_blades(c, OpenFOAMSimulator(c), blades, out, budget), flush=True)
