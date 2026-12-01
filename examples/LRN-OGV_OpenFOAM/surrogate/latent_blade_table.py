"""
Blade table for build_dataset.py --blades: the settled blades of latent-space runs (a latent DoE, latent NSGA-II runs), with
their latent code z1..zd as the network's shape input.

Settled = qois.csv status ok at every operating point and usable runs (cascade_foam.flow_outcome: g_run_quality <= 0, the
same test as the optimisation's run-quality constraint). Blades that were not simulated (geometric constraints) are absent.
Names: <tag>_<blade>, e.g. dl10_0000 (DoE blade 0000), s1_g003_c012 (NSGA-II run tagged s1, generation 3, candidate 12);
the GA names keep the generation order, which the training sets of make_latent_sets.py use.

--runs-out also writes every simulated blade, settled or not (training data of the convergence classifier): one row per
blade with settled_<op> = 1 if that operating point's run finished and is usable (positive loss, oscillation < 5 %, drift
< 1 %, as cascade_qoi.run_quality), 0 otherwise (unsettled or crashed), and settled = all three.

Usage (aero_venv, which has pymoo for aero_optim.optim):
  ~/miniconda3/envs/aero_venv/bin/python latent_blade_table.py --out <work>/data_latent10/blades.csv \
      --runs-out <work>/data_latent10/runs_settled.csv \
      --doe <runs>/doe_latent10:dl10 --ga <runs>/optim_latent10_s1:s1 <runs>/optim_latent10_s2:s2
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
import _repo  # noqa: E402,F401  (repository on sys.path)
from aero_optim.optim.cascade_foam import OPS, flow_outcome  # noqa: E402

TOL = {"ADP": 0.8, "OP1": 1.5, "OP2": 1.5}


def settled(o):
    """settled_<op> (0/1) of one blade from flow_outcome's (or history.csv's) <op>_w, <op>_rel_std_%, <op>_drift_%."""
    f = {}
    for op in OPS:
        w, sd, dr = (o.get(f"{op}_{k}", np.nan) for k in ("w", "rel_std_%", "drift_%"))
        f[f"settled_{op}"] = int(bool(w > 0 and sd < 5. and dr < 1.))
    f["settled"] = int(all(f[f"settled_{op}"] for op in OPS))
    return f


def doe_rows(folder, tag):
    """Every simulated DoE blade (case OPENFOAM/openfoam_g0_c<i>, latent code from doe_samples.csv); the baseline is
    skipped (its geometry is not a decoded latent code)."""
    s = pd.read_csv(os.path.join(folder, "doe_samples.csv"), index_col=0)
    zc = [c for c in s.columns if c.startswith("z")]
    rows = []
    for i, r in s.iterrows():
        case = os.path.join(folder, "OPENFOAM", f"openfoam_g0_c{i}")
        o = flow_outcome(case, {op: 0. for op in OPS}, {op: 90. for op in OPS})
        rows.append(dict(name=f"{tag}_{i:04d}", set="doe", case=case, **{c: r[c] for c in zc}, **settled(o)))
    return rows, len(s)


def ga_rows(folder, tag):
    """Every simulated blade of an NSGA-II run (history.csv; blades rejected by the geometric constraints are absent)."""
    h = pd.read_csv(os.path.join(folder, "history.csv"))
    h = h[h.run_quality.fillna("") != "not simulated"]
    zc = [c for c in h.columns if c.startswith("z") and c[1:].isdigit()]
    return [dict(name=f"{tag}_g{r['gen']:03d}_c{r['cid']:03d}", set="ga",
                 case=os.path.join(folder, "OPENFOAM", f"openfoam_g{r['gen']}_c{r['cid']}"),
                 **{c: r[c] for c in zc}, **settled(r)) for r in h.to_dict("records")], len(h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs-out", default=None, help="also write every simulated blade with its settled flags")
    ap.add_argument("--doe", nargs="*", default=[], help="folder:tag of latent DoEs")
    ap.add_argument("--ga", nargs="*", default=[], help="folder:tag of latent NSGA-II runs")
    args = ap.parse_args()
    rows = []
    for spec, fn in [(s, doe_rows) for s in args.doe] + [(s, ga_rows) for s in args.ga]:
        folder, tag = spec.rsplit(":", 1)
        r, n = fn(folder, tag)
        print(f"{tag}: {sum(x['settled'] for x in r)} settled blades of {n} simulated ({folder})")
        rows += r
    a = pd.DataFrame(rows)
    assert a.name.is_unique and np.isfinite(a.filter(regex=r"^z\d+$").to_numpy()).all()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if args.runs_out:
        a.to_csv(args.runs_out, index=False)
        print(f"{len(a)} simulated blades ({a.settled.sum()} settled) -> {args.runs_out}")
    t = a[a.settled == 1].drop(columns=[c for c in a.columns if c.startswith("settled")])
    t.to_csv(args.out, index=False)
    print(f"{len(t)} blades -> {args.out}")


if __name__ == "__main__":
    main()
