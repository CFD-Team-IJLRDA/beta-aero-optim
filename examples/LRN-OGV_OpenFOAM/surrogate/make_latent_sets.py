"""
Training sets of the latent-space (d = 10) surrogate test: is a surrogate trained on a DoE as good as one trained on the
first blades simulated by a brute-force NSGA-II run? Every set is a data folder <data>/sets/<name>/ for train_inr.py.

  (A) doe_N<N>_s<k>: N settled blades of the latent DoE, drawn at random (seed k)
  (B) ga<g>_N<N>:    the first N settled blades of the latent NSGA-II run of seed g, in simulation order (generation,
                     candidate), i.e. what the brute-force run had after its first generations
  In both, round(0.15 N) (at least 8) of the N blades, drawn at random (seed k, or 0 for B), validate (checkpoint
  selection, so they are part of the CFD budget); the rest train.
Evaluation sets, the same for every set:
  test   = the settled blades of generations 41-60 of NSGA-II seed 1 (the region of the good blades; in no training set)
  pareto = the final Pareto blades of NSGA-II seed 1 that are in the dataset and in no training set
  baseline = [] (the baseline geometry is not a decoded latent code)
splits.json also records the CFD cost: budget_cfd_blades = blades simulated to obtain the N settled ones (B: counted in the
run's history.csv, unsettled runs included; A: N / settled fraction of the DoE, an expectation).

blades/, mp_aug/ are links to the dataset's; meta.json is copied; T_bal (balance.npz) is refitted on the training blades.

Usage (from the work folder): ~/miniconda3/envs/ipynb/bin/python make_latent_sets.py --data data_latent10 \
    --doe-seeds 0 1 2 --ga 1:<runs>/optim_latent10_s1 2:<runs>/optim_latent10_s2 --n 100 200 400
"""
import argparse
import json
import os
import re
import shutil

import numpy as np
import pandas as pd

import _repo  # noqa: E402,F401  (repository on sys.path; SRC, WORK)
from make_data_subset import write_balance

HERE = _repo.WORK
TEST_GENS = (41, 60)
GA_RE = re.compile(r"s(\d+)_g(\d+)_c(\d+)$")


def ga_order(names, seed):
    """Settled blades of NSGA-II seed `seed` in the dataset, in simulation order."""
    k = [(int(m[2]), int(m[3]), n) for n in names if (m := GA_RE.match(n)) and int(m[1]) == seed]
    return [n for *_, n in sorted(k)]


def write_set(data, name, train_val, n_val_seed, test, pareto, info):
    out = os.path.join(HERE, data, "sets", name)
    os.makedirs(out, exist_ok=True)
    n = len(train_val)
    n_val = max(8, round(0.15 * n))
    perm = np.random.default_rng(n_val_seed).permutation(n)
    val = sorted(train_val[i] for i in perm[:n_val])
    train = sorted(train_val[i] for i in perm[n_val:])
    used = set(train_val)
    sp = {"train": train, "val": val, "test": [b for b in test if b not in used],
          "pareto": [b for b in pareto if b not in used], "baseline": [], **info}
    json.dump(sp, open(os.path.join(out, "splits.json"), "w"), indent=1)
    for d in ("blades", "mp_aug"):
        link = os.path.join(out, d)
        if not os.path.lexists(link):
            os.symlink(os.path.join("..", "..", d), link)
    shutil.copy(os.path.join(HERE, data, "meta.json"), os.path.join(out, "meta.json"))
    write_balance(out, os.path.join(HERE, data, "blades"), train)
    print(f"{name}: train {len(train)} + val {len(val)} (CFD blades spent {info['budget_cfd_blades']:.0f}); "
          f"test {len(sp['test'])}, pareto {len(sp['pareto'])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_latent10")
    ap.add_argument("--n", type=int, nargs="+", default=[100, 200, 400])
    ap.add_argument("--doe-seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--doe-tag", default="dl10", help="name prefix of the DoE blades in the dataset")
    ap.add_argument("--doe-size", type=int, default=800, help="blades simulated in the DoE (settled or not)")
    ap.add_argument("--ga", nargs="*", default=[], help="seed:folder of the NSGA-II runs (their history.csv counts the cost)")
    args = ap.parse_args()
    built = sorted(f[:-4] for f in os.listdir(os.path.join(HERE, args.data, "blades")) if f.endswith(".npz"))
    doe = [b for b in built if b.startswith(args.doe_tag + "_")]
    test = [n for n in ga_order(built, 1) if TEST_GENS[0] <= int(GA_RE.match(n)[2]) <= TEST_GENS[1]]
    ga = dict(s.split(":", 1) for s in args.ga)
    p1 = pd.read_csv(os.path.join(ga["1"], "pareto.csv")) if "1" in ga else None
    pareto = [] if p1 is None else [f"s1_g{g:03d}_c{c:03d}" for g, c in zip(p1.gen, p1.cid)]
    pareto = [b for b in pareto if b in set(built)]
    for k in args.doe_seeds:
        order = list(np.random.default_rng(k).permutation(doe))
        for n in args.n:
            write_set(args.data, f"doe_N{n}_s{k}", order[:n], k, test, pareto,
                      dict(arm="doe", seed=k, budget_settled_blades=n,
                           budget_cfd_blades=n * args.doe_size / len(doe)))
    for g, folder in ga.items():
        order = ga_order(built, int(g))
        h = pd.read_csv(os.path.join(folder, "history.csv"))
        simulated = (h.run_quality.fillna("") != "not simulated").to_numpy()
        for n in args.n:
            if len(order) < n:
                print(f"ga{g}_N{n}: only {len(order)} settled blades of seed {g} in the dataset, skipped")
                continue
            m = GA_RE.match(order[n - 1])
            last = np.flatnonzero((h.gen == int(m[2])).to_numpy() & (h.cid == int(m[3])).to_numpy())[0]
            write_set(args.data, f"ga{g}_N{n}", order[:n], 0, test, pareto,
                      dict(arm="ga", seed=int(g), budget_settled_blades=n, last_blade=order[n - 1],
                           budget_cfd_blades=int(simulated[:last + 1].sum())))


if __name__ == "__main__":
    main()
