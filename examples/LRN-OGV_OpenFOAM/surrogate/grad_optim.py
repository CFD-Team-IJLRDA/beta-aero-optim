"""
Gradient-based optimisation on the INR surrogate (autodiff through aero_optim.surrogate.predict.DiffPredictor), same problem as surrogate_optim.py
(5 POD coefficients, objectives L_ADP and L_OP, all constraints active).

Front by the epsilon-constraint method: minimise L_ADP subject to L_OP <= eps and all constraints, with SLSQP, for a sweep of eps
(--swap: minimise L_OP subject to L_ADP <= eps);
plus the two anchors (min L_ADP, min L_OP). Each problem is started from the --starts best feasible CFD-known budget blades
(closest in L_OP to eps), so it uses the same information as the NSGA-II run. Objective, outflow-angle and geometric
constraints: exact gradients by autodiff (geometry: aero_optim.surrogate.torch_geometry).
--kappa > 0 optimises mean + kappa * std of the ensemble (penalises regions where the 3 models disagree).
--objectives 3: objectives w_ADP, w_OP1, w_OP2; minimise w_ADP subject to w_OP1 <= eps1 and w_OP2 <= eps2 on an --n-eps3 x
--n-eps3 grid inside the useful box (off-design losses not worse than the baseline), built from a balanced point and two
edge points; every sub-problem starts from a feasible recorded point (see run3).
pareto.csv is then non-dominated in the three objectives (and, with kappa > 0, in the objectives actually optimised).

Outputs in --out (same format as surrogate_optim.py, so verify_cfd.py and analyse_data_efficiency.py apply): history.csv (every
local optimum found), pareto.csv (feasible non-dominated, predicted), run.json (timings, evaluations).
Usage (from the work folder): ~/miniconda3/envs/ogv_torch/bin/python <this folder>/grad_optim.py --models runs/eff_N200_s0_m{0,1,2} --data data_subsets/N200_s0
         --out sopt/grad_N200_s0_o1 [--n-eps 12] [--starts 3] [--kappa 0] [--device cuda:0]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize

import _repo  # noqa: E402,F401  (repository on sys.path; SRC, WORK)
import surrogate_optim as SO
from aero_optim.optim.cascade_foam import ANGLE_TOL, CONSTRAINTS, GeometryConstraints
from aero_optim.shape.bladegen_pod import BladeGenPOD
from aero_optim.utils import from_dat
from aero_optim.surrogate.paths import DOE
from aero_optim.surrogate.predict import OPS, DiffPredictor
from aero_optim.surrogate.torch_geometry import TorchGeometry

GEOM = CONSTRAINTS[:SO.N_GEOM]


class Model:
    """Cached value + gradient of the surrogate QoIs at c (one autodiff pass per new point)."""
    def __init__(self, P, kappa, n_obj=2):
        self.P, self.kappa, self.n_obj, self.c, self.n_eval = P, kappa, n_obj, None, 0

    def at(self, c):
        if self.c is None or not np.array_equal(c, self.c):
            ct = torch.tensor(c, dtype=torch.float64, device=self.P.device, requires_grad=True)
            q = self.P.qois_torch(ct)                                     # (models, 3 OPs, [loss, angle])
            w = q[:, :, 0].mean(0) + self.kappa * q[:, :, 0].std(0)
            obj = torch.stack([w[0], 0.5 * (w[1] + w[2])]) if self.n_obj == 2 else w      # (L_ADP, L_OP) or (w_ADP, w_OP1, w_OP2)
            out = torch.cat([obj, q[:, :, 1].mean(0)])                                     # objectives, then the 3 angles
            J = torch.stack([torch.autograd.grad(o, ct, retain_graph=True)[0] for o in out])
            self.c, self.v, self.J = c.copy(), out.detach().cpu().numpy(), J.cpu().numpy()
            self.q = q.detach().cpu().numpy()
            self.n_eval += 1
        return self.v, self.J


def run3(a, known, solve, record, n_iter, M, prob, t0):
    """
    3 objectives (w_ADP, w_OP1, w_OP2), restricted to the useful box (off-design losses not worse than the baseline b):
    1. balanced point: min w_OP1/b1 + w_OP2/b2 from the --starts3 CFD-known blades best in that sum (best feasible kept);
    2. edge points, both from the balanced point: min w_OP1 s.t. w_OP2 <= b2, and min w_OP2 s.t. w_OP1 <= b1;
    3. grid: min w_ADP s.t. w_OP1 <= e1, w_OP2 <= e2, e_k from b_k down to the edge value (interior points, loosest first);
       each sub-problem starts from the recorded feasible point inside its caps with the lowest w_ADP, else from the
       feasible recorded point closest to the caps (normalised cap violation).
    Why: single-objective anchors lie far outside the box (min w_OP2 alone doubles L_ADP) and gave caps with no feasible
    point; starting SLSQP from infeasible blades then stalled on the non-smooth constraints (BladeGen family, x_tmax).
    Points outside the box add nothing to the gains or hypervolumes. Sub-problems whose caps are not met stay flagged.
    """
    W = ["ADP_w", "OP1_w", "OP2_w"]
    O = ["obj_ADP", "obj_OP1", "obj_OP2"]
    cc = [f"c{k + 1}" for k in range(5)]
    doe = pd.read_csv(os.path.join(DOE, "doe_results.csv"), dtype={"blade": str})
    base = doe[doe.blade == "baseline"].iloc[0]
    b = np.array([float(base[w]) for w in W])
    x = lambda r: np.array([r[k] for k in cc])                                # noqa: E731
    feas = lambda: [r for r in prob.history if r["source"] == "surrogate" and r["feasible"]]   # noqa: E731

    def best_of(rows, key):
        rows = [r for r in rows if r["feasible"]]
        return min(rows, key=key) if rows else None
    order = (known[W[1]] / b[1] + known[W[2]] / b[2]).sort_values().index[:a.starts3]
    rows = [record(solve([0., 1. / b[1], 1. / b[2]], known.loc[i, cc].to_numpy(float)), "balanced") for i in order]
    bal = best_of(rows, lambda r: r[O[1]] / b[1] + r[O[2]] / b[2])
    if bal is None:
        raise RuntimeError("no feasible balanced point")
    e1 = record(solve(1, x(bal), {2: b[2]}), "edge_OP1")                     # min w_OP1 s.t. w_OP2 <= b2
    e2 = record(solve(2, x(bal), {1: b[1]}), "edge_OP2")                     # min w_OP2 s.t. w_OP1 <= b1
    lo1 = e1[O[1]] if e1["feasible"] and e1[O[2]] <= b[2] * (1 + 1e-6) else bal[O[1]]
    lo2 = e2[O[2]] if e2["feasible"] and e2[O[1]] <= b[1] * (1 + 1e-6) else bal[O[2]]
    grids = [np.linspace(b[1], lo1, a.n_eps3 + 2)[1:-1] if lo1 < b[1] else np.array([]),
             np.linspace(b[2], lo2, a.n_eps3 + 2)[1:-1] if lo2 < b[2] else np.array([])]

    def start(c1, c2):
        inside = [r for r in feas() if r[O[1]] <= c1 and r[O[2]] <= c2]
        if inside:
            return x(min(inside, key=lambda r: r[O[0]])), "inside"
        return x(min(feas(), key=lambda r: max(r[O[1]] / c1, r[O[2]] / c2))), "closest_feasible"
    for i, c1 in enumerate(grids[0]):
        for c2 in (grids[1] if i % 2 == 0 else grids[1][::-1]):                # serpentine, loosest caps first
            c0, how = start(c1, c2)
            r = record(solve(0, c0, {1: c1, 2: c2}), f"eps{c1:.5f}_{c2:.5f}")
            r["cap_violation"] = float(max(r[O[1]] - c1, r[O[2]] - c2, 0.))
            r["start_from"] = how
    wall = time.time() - t0
    front = prob.save(a.out)
    h = pd.DataFrame(prob.history)
    sub = h[(h.source == "surrogate") & h.start.astype(str).str.startswith("eps")]
    json.dump({"optimiser": "SLSQP, epsilon-constraint (3 objectives, useful box)", "surrogate": "inr", "models": a.models, "data": a.data,
               "kappa": a.kappa, "objectives": 3, "n_eps3": a.n_eps3, "starts3": a.starts3,
               "balanced_point_rel": [float(bal[O[k]] / b[k]) for k in range(3)],
               "caps_OP1": [float(v) for v in grids[0]], "caps_OP2": [float(v) for v in grids[1]],
               "subproblems": len(sub), "subproblems_caps_met_and_feasible": int(((sub.cap_violation <= 1e-6) & sub.feasible).sum()) if len(sub) else 0,
               "geometric_constraints": "torch autodiff", "local_optima": int((h.source == "surrogate").sum()),
               "feasible_candidates": int(h[h.source == "surrogate"].feasible.sum()), "pareto_size": len(front),
               "surrogate_evaluations": M.n_eval, "slsqp_iterations_median": int(np.median(n_iter)), "optimisation_wall_s": round(wall, 1),
               "s_per_evaluation": round(wall / M.n_eval, 4),
               "surrogate_fit_s": sum(json.load(open(os.path.join(m, "summary.json")))["train_wall_s"] for m in a.models),
               "predictor_device": a.device, "ensemble_size": len(a.models)}, open(os.path.join(a.out, "run.json"), "w"), indent=1)
    print(f"{len(front)} Pareto blades from {int((h.source == 'surrogate').sum())} local optima, {M.n_eval} evaluations, {wall:.0f} s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-eps", type=int, default=8)
    ap.add_argument("--starts", type=int, default=1)
    ap.add_argument("--caps", default="useful", choices=["useful", "full"],
                    help="useful: caps between the lowest predicted L_OP and the baseline L_OP; full: up to the L_OP of the min-L_ADP blade")
    ap.add_argument("--kappa", type=float, default=0.0)
    ap.add_argument("--swap", action="store_true",
                    help="swap the roles: minimise L_OP subject to L_ADP <= eps (caps between the lowest predicted L_ADP and the baseline L_ADP)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--objectives", type=int, default=2, choices=[2, 3], help="2: L_ADP, L_OP; 3: w_ADP, w_OP1, w_OP2")
    ap.add_argument("--n-eps3", type=int, default=4, help="--objectives 3: caps per off-design loss (grid n x n)")
    ap.add_argument("--starts3", type=int, default=5, help="--objectives 3: starting blades for the balanced point")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pod = BladeGenPOD.load(os.path.join(SO.POD_DIR, "basis.npz"))
    ds = np.load(os.path.join(SO.POD_DIR, "dataset.npz"))
    geometry = GeometryConstraints(np.array(from_dat(SO.BASELINE_DAT, 2, 1))[:, :2], np.array([pod.project(d) for d in ds["D"][~ds["failed"]]]))
    P = DiffPredictor(a.models, pod, data=a.data, device=a.device)
    for m, *_ in P.models:
        for p in m.parameters():
            p.requires_grad_(False)
    prob = SO.SurrogateProblem(P, pod, geometry, SO.ANGLE_REF, ANGLE_TOL, kappa=a.kappa, n_obj=a.objectives)
    M = Model(P, a.kappa, a.objectives)
    NO = a.objectives                                                        # objectives come first in M.at(c)[0], then the 3 angles
    lo, hi = pod.bounds[:, 0], pod.bounds[:, 1]
    span = hi - lo
    t0 = time.time()
    prob.initial_population(a.data, 32)
    known = pd.DataFrame(prob.history)
    known = known[known.feasible]
    ref, tol = np.array([SO.ANGLE_REF[o] for o in OPS]), np.array([ANGLE_TOL[o] for o in OPS])

    TG = TorchGeometry(geometry.ref, pod, geometry)                         # geometric constraints with autodiff gradients
    gcache = {}

    def geom_all(c):
        key = c.tobytes()
        if key not in gcache:
            gcache.clear()
            ct = torch.tensor(c, dtype=torch.float64)
            gcache[key] = (TG(ct).numpy(), torch.autograd.functional.jacobian(TG, ct).numpy())
        return gcache[key]
    geom = lambda c: geom_all(c)[0]                                          # noqa: E731
    geom_jac = lambda c: geom_all(c)[1]                                      # noqa: E731
    # SLSQP works on z in [0, 1]^5 (c = lo + z span); inequality constraints are fun >= 0, with a small margin MARGIN so that
    # solutions on a constraint stay feasible; objectives scaled by 1/L0 (O(1)).
    C = lambda z: lo + z * span                                              # noqa: E731
    MARGIN, L0 = 1e-3, 0.05
    cons = [{"type": "ineq", "fun": lambda z: -geom(C(z)) - MARGIN, "jac": lambda z: -geom_jac(C(z)) * span},
            {"type": "ineq", "fun": lambda z: tol * (1 - MARGIN) - np.abs(M.at(C(z))[0][NO:] - ref),
             "jac": lambda z: -np.sign(M.at(C(z))[0][NO:] - ref)[:, None] * M.at(C(z))[1][NO:] * span}]

    def solve(obj, c0, eps=None):              # 2 objectives: cap eps on the other loss (1 - obj); 3: eps = {index: cap}
        caps = {} if eps is None else (eps if isinstance(eps, dict) else {1 - obj: eps})
        cs = cons + [{"type": "ineq", "fun": lambda z, i=i, e=e: (e - M.at(C(z))[0][i]) / L0,
                      "jac": lambda z, i=i: -M.at(C(z))[1][i] * span / L0} for i, e in caps.items()]
        wv = np.eye(M.n_obj)[obj] if np.isscalar(obj) else np.asarray(obj, float)      # objective index or weights
        r = minimize(lambda z: wv @ M.at(C(z))[0][:M.n_obj] / L0, (c0 - lo) / span, jac=lambda z: wv @ M.at(C(z))[1][:M.n_obj] * span / L0,
                     method="SLSQP", bounds=[(0, 1)] * 5, constraints=cs, options={"maxiter": 100, "ftol": 1e-6})
        n_iter.append(r.nit)
        return C(r.x)

    def record(c, tag):
        M.at(c)
        q = M.q
        w_obj = q[:, :, 0].mean(0) + (a.kappa * q[:, :, 0].std(0, ddof=1) if a.kappa else 0.)     # per-OP losses optimised
        row = prob.row(1, len(prob.history), "surrogate", c, geometry(pod.reconstruct(c), c), q[:, :, 0].mean(0), q[:, :, 1].mean(0), q[:, :, 0].std(0),
                       w_obj)
        row["start"] = tag
        prob.history.append(row)
        return row

    rng, n_iter = np.random.default_rng(a.seed), []
    if NO == 3:
        run3(a, known, solve, record, n_iter, M, prob, t0)
        return
    main, capped = (1, 0) if a.swap else (0, 1)                             # objective minimised, objective capped by eps
    QC = ["L_ADP", "L_OP"][capped]
    starts = lambda target: known.iloc[np.argsort(np.abs(known[QC].to_numpy() - target) + 1e-9 * rng.random(len(known)))[:a.starts]]  # noqa: E731
    for obj in (0, 1):                                                       # anchors: min L_ADP, min L_OP
        tgt = known[QC].min() if obj == capped else known[QC].max()
        for _, s in starts(tgt).iterrows():
            record(solve(obj, s[[f"c{k + 1}" for k in range(5)]].to_numpy(float)), f"anchor{obj}")
    h = pd.DataFrame(prob.history)
    sf = h[(h.source == "surrogate") & h.feasible]
    e_lo, e_hi = sf[QC].min(), sf.loc[sf[["L_ADP", "L_OP"][main]].idxmin(), QC]
    if a.caps == "useful":
        doe = pd.read_csv(os.path.join(DOE, "doe_results.csv"), dtype={"blade": str})
        e_hi = min(e_hi, float(doe.loc[doe.blade == "baseline", QC].iloc[0]))
    prev = None
    for eps in np.linspace(e_hi, e_lo, a.n_eps + 2)[1:-1]:                   # from the loosest cap down: warm start from the previous one
        c0s = [s[[f"c{k + 1}" for k in range(5)]].to_numpy(float) for _, s in starts(eps).iterrows()]
        if prev is not None and prev["feasible"]:
            c0s = [np.array([prev[f"c{k + 1}"] for k in range(5)])] + c0s[:a.starts - 1]
        for c0 in c0s:
            prev = record(solve(main, c0, eps), f"eps{eps:.5f}")
    wall = time.time() - t0
    front = prob.save(a.out)
    h = pd.DataFrame(prob.history)
    json.dump({"optimiser": "SLSQP, epsilon-constraint", "surrogate": "inr", "models": a.models, "data": a.data, "kappa": a.kappa, "swap": a.swap, "objectives": 2,
               "n_eps": a.n_eps, "starts": a.starts, "caps": a.caps, "geometric_constraints": "torch autodiff", "seed": a.seed, "local_optima": int((h.source == "surrogate").sum()),
               "feasible_candidates": int(h[h.source == "surrogate"].feasible.sum()), "pareto_size": len(front),
               "surrogate_evaluations": M.n_eval, "slsqp_iterations_median": int(np.median(n_iter)), "optimisation_wall_s": round(wall, 1), "s_per_evaluation": round(wall / M.n_eval, 4),
               "surrogate_fit_s": sum(json.load(open(os.path.join(m, "summary.json")))["train_wall_s"] for m in a.models),
               "predictor_device": a.device, "ensemble_size": len(a.models)}, open(os.path.join(a.out, "run.json"), "w"), indent=1)
    print(f"{len(front)} Pareto blades from {int((h.source == 'surrogate').sum())} local optima, {M.n_eval} evaluations (value + gradient), {wall:.0f} s")


if __name__ == "__main__":
    main()
