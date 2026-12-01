"""
Active infill (chapter 3, option 3: deep-ensemble lower confidence bound) in the latent space d = 10.
Starts from a training set of make_latent_sets.py (e.g. doe_N100_s0) and repeats, until the CFD budget is spent:
  1. train an ensemble of M INRs (seeds 0..M-1, the chapter-2 configuration, epochs ~ 1/sqrt(N_train)) on the current set;
  2. NSGA-II on the surrogate (surrogate_optim.py) with each loss replaced by its lower confidence bound mean - kappa * std
     (std = sample std over the M networks: optimistic where the networks disagree, so uncertain regions get explored);
  3. pick K blades among the feasible candidates: successive non-dominated fronts of the bound, evenly spread in L_ADP,
     none closer than --dmin (Euclidean, latent box scaled to [0, 1]^d) to an already simulated or picked blade;
  4. CFD of the K blades (verify_cfd.py, the brute-force set-up; cases in <runs>/cfd_sopt/<name>_rNN);
  5. the settled ones join the data (85 % train, 15 % validation, as the start set); unsettled ones cost budget only.
Budget = CFD blades simulated, start set included (its budget_cfd_blades, e.g. 183 for doe_N100, since 45 % of the latent
DoE blades do not settle). The result to compare with the brute force at the same CFD cost: the non-dominated CFD-feasible
blades among everything simulated (report_infill, later).
Everything lives in <work>/infill/<name>/ (state.json, data/ with blade links and sets/rNN, rNN/{opt, <name>_rNN, build});
networks in <work>/runs/<name>_rNN_m<k>. Every step is skipped if its output exists, so a crashed run resumes.
AERO_RANS_STD=60k (environment): CFD on the RANS standard of 23 Nov 2026 (verify_cfd.py), 60k angle reference, with
--epoch-scale ~ 22k/60k cells per blade.
Usage (OpenFOAM sourced, PATH with aero_venv for gmsh), from anywhere:
  ~/miniconda3/envs/aero_venv/bin/python infill.py --name inf_lat10_s0 --start data_latent10/sets/doe_N100_s0 \
      --latent <runs>/optim_latent10_s1/config.json [--models 5] [--k 20] [--kappa 1] [--budget-cfd 400]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

import _repo  # noqa: E402,F401  (repository on sys.path; SRC, WORK)
from aero_optim.optim.cascade_foam import ANGLE_TOL, flow_outcome  # noqa: E402
from aero_optim.shape.latent_decoder import LatentDecoder  # noqa: E402
from aero_optim.surrogate.paths import CFD_SOPT  # noqa: E402
from latent_blade_table import settled  # noqa: E402
from make_data_subset import write_balance  # noqa: E402
from verify_cfd import ANGLE_REF, STD  # noqa: E402
MESH_LABEL = {"22k": "medium template (22k)", "60k": "60k template (cascade_60k.geo), M1 = 0.6027",
              "30k": "30k template (cascade_30k.geo), M1 = 0.6027, 6000 it"}[STD]

HERE, SRC = _repo.WORK, _repo.SRC
ENVS = os.path.expanduser("~/miniconda3/envs")
PY_TORCH, PY_NB, PY_AERO = (f"{ENVS}/{e}/bin/python" for e in ("ogv_torch", "ipynb", "aero_venv"))
TRAIN_ARGS = ("--arch mlp --hidden 256 --layers 14 --no-resnet --lr 0.0015626131964616866 --batch 16384 "
              "--weight-decay 0.0012820556766714021 --max-grad-norm 0 --mp-aug 0 --activation silu --fourier-features 32 "
              "--fourier-scale 0.37130063735740343 --scheduler onecycle --mod-activation relu --coords periodic "
              "--test-every 0 --qoi-every 5")                     # chapter 2 (queues/latent10_s01.json)
EPOCHS_REF = (562, 85)                                           # 562 epochs at 85 training blades, x sqrt(85 / N)


def say(msg):
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)


def run(cmd, log):
    say(f"$ {' '.join(cmd)}  > {os.path.relpath(log, HERE)}")
    with open(log, "a") as f:
        subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT, cwd=HERE)


def write_set(data, name, train, val, ref):
    """<data>/sets/<name>/ as make_latent_sets.write_set, with the given train/val and the start set's test/pareto."""
    out = os.path.join(data, "sets", name)
    os.makedirs(out, exist_ok=True)
    used = set(train) | set(val)
    sp = {"train": sorted(train), "val": sorted(val), "test": [b for b in ref["test"] if b not in used],
          "pareto": [b for b in ref["pareto"] if b not in used], "baseline": []}
    json.dump(sp, open(os.path.join(out, "splits.json"), "w"), indent=1)
    for d in ("blades", "mp_aug"):
        if not os.path.lexists(os.path.join(out, d)):
            os.symlink(os.path.join("..", "..", d), os.path.join(out, d))
    shutil.copy(os.path.join(data, "meta.json"), os.path.join(out, "meta.json"))
    write_balance(out, os.path.join(data, "blades"), sp["train"])
    return os.path.relpath(out, HERE)


def init(a, root):
    """state.json and data/: links to every blade of the start set's dataset (train/val/test/pareto all live there)."""
    start = os.path.join(HERE, a.start)
    src_data = os.path.dirname(os.path.dirname(start))           # <dataset>/sets/<set> -> <dataset>
    sp = json.load(open(os.path.join(start, "splits.json")))
    data = os.path.join(root, "data")
    os.makedirs(os.path.join(data, "blades"), exist_ok=True)
    for f in os.listdir(os.path.join(src_data, "blades")):
        if not os.path.lexists(os.path.join(data, "blades", f)):
            os.symlink(os.path.realpath(os.path.join(src_data, "blades", f)), os.path.join(data, "blades", f))
    if not os.path.lexists(os.path.join(data, "mp_aug")):
        os.symlink(os.path.realpath(os.path.join(src_data, "mp_aug")), os.path.join(data, "mp_aug"))
    shutil.copy(os.path.join(src_data, "meta.json"), os.path.join(data, "meta.json"))
    z = {b: [float(v) for v in np.load(os.path.join(data, "blades", f"{b}.npz"))["pod"]] for b in sp["train"] + sp["val"]}
    state = dict(args=vars(a), start=a.start, ref={"test": sp["test"], "pareto": sp["pareto"]},
                 train=sp["train"], val=sp["val"], z=z, cfd_spent=float(sp["budget_cfd_blades"]),
                 cfd_start=float(sp["budget_cfd_blades"]), rounds=[])
    json.dump(state, open(os.path.join(root, "state.json"), "w"), indent=1)
    return state


def train(a, root, r, set_rel, n_train):
    if a.surrogate == "gp":                              # Kriging: fitted inside surrogate_optim.py, nothing to train here
        return [], 0
    names = [f"{a.name}_r{r:02d}_m{m}" for m in range(a.models)]
    epochs = a.epochs or max(20, round(EPOCHS_REF[0] * np.sqrt(EPOCHS_REF[1] / n_train) * a.epoch_scale))
    pf = f" --point-frac {a.point_frac}" if a.point_frac != 1 else ""
    warm = a.warm_start and r > 1 and all(os.path.isfile(os.path.join(HERE, "runs", f"{a.name}_r{r - 1:02d}_m{m}",
                                                                      "best_qoi_model.pt")) for m in range(a.models))
    if warm:                       # fine-tune member m from its own previous-round checkpoint, on all blades (old + new)
        epochs = max(20, round(epochs * a.ft_frac))
    ws = (lambda m: f" --init-from {a.name}_r{r - 1:02d}_m{m} --lr-peak-ratio {a.ft_lr}") if warm else (lambda m: "")
    jobs = [{"name": n, "args": f"--data {set_rel} --epochs {epochs} --seed {m} {TRAIN_ARGS}{pf}{ws(m)}"}
            for m, n in enumerate(names)]
    jf = os.path.join(root, f"r{r:02d}", "jobs.json")
    json.dump(jobs, open(jf, "w"), indent=1)
    cmd = [PY_TORCH, f"{SRC}/queue_runs.py", jf, "--per-gpu", str(a.per_gpu), "--gpus", a.gpus, "--min-free-gb", "30",
           "--eval-args=--qoi-only", "--log", os.path.join(root, "queue.log")]
    if a.jz and not all(os.path.isfile(os.path.join(HERE, "runs", n, "best_qoi_model.pt")) for n in names):
        from jz_race import race                         # local GPUs and Jean Zay at the same time, first to finish wins
        say(f"round {r}: training {len(names)} networks locally and on Jean Zay; won by {race(cmd, os.path.join(root, f'r{r:02d}', 'train.log'), HERE, a.name, r, jobs, say)}")
    else:
        run(cmd, os.path.join(root, f"r{r:02d}", "train.log"))
    done = [f"runs/{n}" for n in names if os.path.isfile(os.path.join(HERE, "runs", n, "best_qoi_model.pt"))]
    if len(done) < 2:
        raise RuntimeError(f"round {r}: only {len(done)} networks trained")
    return done, epochs


def pick(hist, sim_z, bounds, k, dmin):
    """K feasible candidates: successive fronts of the bound objectives, spread in L_ADP, >= dmin from simulated/picked."""
    lo, w = bounds[:, 0], bounds[:, 1] - bounds[:, 0]
    zc = [c for c in hist.columns if c.startswith("z") and c[1:].isdigit()]
    c = hist[(hist.source == "surrogate") & hist.feasible].drop_duplicates(zc).reset_index(drop=True)
    taken = [(np.asarray(v) - lo) / w for v in sim_z]
    rows = []
    while len(rows) < k and len(c):
        front = c.iloc[NonDominatedSorting().do(c[["obj_ADP", "obj_LOP"]].to_numpy(), only_non_dominated_front=True)]
        front = front.sort_values("L_ADP")
        order = np.unique(np.round(np.linspace(0, len(front) - 1, len(front))).astype(int))
        # spread: ends first, then repeatedly the middle of the largest gap (in index order)
        seq, gaps = [order[0], order[-1]], [(order[0], order[-1])]
        while gaps:
            i, j = gaps.pop(0)
            if j - i > 1:
                m = (i + j) // 2
                seq.append(m)
                gaps += [(i, m), (m, j)]
        for i in dict.fromkeys(seq):
            x = (front.iloc[i][zc].to_numpy(float) - lo) / w
            if len(rows) < k and (not taken or np.min(np.linalg.norm(np.array(taken) - x, axis=1)) >= dmin):
                rows.append(front.iloc[i])
                taken.append(x)
        c = c.drop(front.index).reset_index(drop=True)
    return pd.DataFrame(rows).reset_index(drop=True)


def one_round(a, root, state, shape):
    r = len(state["rounds"]) + 1
    rd = os.path.join(root, f"r{r:02d}")
    os.makedirs(rd, exist_ok=True)
    data = os.path.join(root, "data")
    set_rel = write_set(data, f"r{r:02d}", state["train"], state["val"], state["ref"])
    if a.warm_start and r > 1:     # warm start: the coordinate map T_bal stays the round-1 one (inputs must not shift)
        shutil.copy(os.path.join(data, "sets", "r01", "balance.npz"), os.path.join(HERE, set_rel, "balance.npz"))
    say(f"round {r}: {len(state['train'])} train + {len(state['val'])} val blades, CFD spent {state['cfd_spent']:.0f}")
    t0 = time.time()
    models, epochs = train(a, root, r, set_rel, len(state["train"]))
    t_train = time.time() - t0
    opt = os.path.join(rd, "opt")
    if not os.path.isfile(os.path.join(opt, "pareto.csv")):
        sur = ["--gp", "smt"] if a.surrogate == "gp" else ["--models", *models]
        run([PY_TORCH, f"{SRC}/surrogate_optim.py", *sur, "--out", os.path.relpath(opt, HERE), "--data", set_rel,
             "--pop", str(a.pop), "--gen", str(a.gen), "--seed", str(r), "--kappa", str(-a.kappa), "--latent", a.latent,
             "--device", a.device], os.path.join(rd, "opt.log"))
    k = int(min(a.k, np.ceil(a.budget_cfd - state["cfd_spent"])))
    pk = os.path.join(rd, f"{a.name}_r{r:02d}")
    if not os.path.isfile(os.path.join(pk, "pareto.csv")):
        os.makedirs(pk, exist_ok=True)
        sel = pick(pd.read_csv(os.path.join(opt, "history.csv")), state["z"].values(), shape.bounds, k, a.dmin)
        sel.to_csv(os.path.join(pk, "pareto.csv"), index=False)
        shutil.copy(os.path.join(opt, "run.json"), os.path.join(pk, "run.json"))
    sel = pd.read_csv(os.path.join(pk, "pareto.csv"))
    say(f"round {r}: {len(sel)} blades picked (asked {k})")
    if not os.path.isfile(os.path.join(pk, "verification_cfd.csv")):
        run([PY_AERO, f"{SRC}/verify_cfd.py", "--run", os.path.relpath(pk, HERE), "--k", str(len(sel)),
             "--budget", str(a.cfd_procs)], os.path.join(rd, "cfd.log"))
    ver = pd.read_csv(os.path.join(pk, "verification_cfd.csv"))
    cases = os.path.join(CFD_SOPT, os.path.basename(pk), "OPENFOAM")
    zc = [f"z{j + 1}" for j in range(shape.n_dim)]
    rows, new = [], []
    for i, v in ver.iterrows():
        cid = int(v.blade.split("_c")[-1])
        case = os.path.join(cases, f"openfoam_g1_c{cid}")
        o = flow_outcome(case, ANGLE_REF, ANGLE_TOL) if v.status == "ok" else {}
        name = f"{a.name}_r{r:02d}_c{cid:03d}"
        state["z"][name] = [float(v[c]) for c in zc]                # tabu even if unsettled
        if v.status == "ok" and settled(o)["settled"]:
            rows.append({"name": name, "set": "infill", "case": case, **{c: v[c] for c in zc}})
    if rows:
        tab = os.path.join(rd, "blades.csv")
        pd.DataFrame(rows).to_csv(tab, index=False)
        run([PY_NB, f"{SRC}/build_dataset.py", "--blades", tab, "--out", os.path.relpath(os.path.join(rd, "build"), HERE),
             "--fields", "mean", "--qoi-file", "qois.csv", "--jobs", "8", "--mesh", MESH_LABEL],
            os.path.join(rd, "build.log"))
        for b in (row["name"] for row in rows):
            f = os.path.join(rd, "build", "blades", f"{b}.npz")
            if os.path.isfile(f):
                if not os.path.lexists(os.path.join(data, "blades", f"{b}.npz")):
                    os.symlink(f, os.path.join(data, "blades", f"{b}.npz"))
                new.append(b)
    perm = np.random.default_rng(1000 + r).permutation(len(new))
    n_val = round(0.15 * len(new))
    state["val"] += [new[i] for i in perm[:n_val]]
    state["train"] += [new[i] for i in perm[n_val:]]
    state["cfd_spent"] += len(ver)
    ok = ver[ver.cfd_feasible.astype(bool)]
    state["rounds"].append(dict(round=r, models=models, epochs=epochs, train_wall_s=round(t_train), picked=len(sel),
                                simulated=len(ver), settled=len(new), cfd_feasible=len(ok), cfd_spent=state["cfd_spent"],
                                best_L_ADP=float(ok.cfd_L_ADP.min()) if len(ok) else None,
                                best_L_OP=float(ok.cfd_L_OP.min()) if len(ok) else None,
                                pred_err_ADP_pct=float(100 * ((ver.pred_ADP_w - ver.cfd_ADP_w).abs() / ver.cfd_ADP_w).mean()),
                                wall_s=round(time.time() - t0)))
    json.dump(state, open(os.path.join(root, "state.json"), "w"), indent=1)
    say(f"round {r} done: {state['rounds'][-1]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--start", required=True, help="start set, relative to the work folder (e.g. data_latent10/sets/doe_N100_s0)")
    ap.add_argument("--latent", required=True, help="config.json of the brute-force latent run (decoder, box, constraints)")
    ap.add_argument("--models", type=int, default=5, help="ensemble size M")
    ap.add_argument("--surrogate", default="inr", choices=["inr", "gp"],
                    help="inr: ensemble of M INRs (fields); gp: the repository's Kriging, one per OP and QoI (scalars), lower "
                         "bound mean - kappa * Kriging std; everything else (NSGA-II, pick, CFD, budget) identical")
    ap.add_argument("--point-frac", type=float, default=1.0, help="INR: per-epoch random fraction of the training points")
    ap.add_argument("--warm-start", action="store_true",
                    help="INR: from round 2, each member fine-tunes from its previous-round checkpoint (normaliser and T_bal "
                         "frozen at the parent's / round 1's) on all blades, for --ft-frac x the from-scratch epochs")
    ap.add_argument("--ft-frac", type=float, default=0.25, help="warm start: fraction of the from-scratch epochs")
    ap.add_argument("--ft-lr", type=float, default=0.3, help="warm start: peak learning rate ratio")
    ap.add_argument("--k", type=int, default=20, help="CFD blades per round")
    ap.add_argument("--kappa", type=float, default=1.0, help="lower bound: mean - kappa * std")
    ap.add_argument("--dmin", type=float, default=0.03, help="min distance to simulated blades (latent box scaled to [0, 1]^d)")
    ap.add_argument("--budget-cfd", type=float, default=400, help="total CFD blades, start set included")
    ap.add_argument("--rounds", type=int, default=1000, help="stop after this many rounds (this call)")
    ap.add_argument("--epochs", type=int, default=0, help="0: 562 x sqrt(85 / N_train) x --epoch-scale")
    ap.add_argument("--jz", action="store_true", help="also train each round on Jean Zay (jz_race.py); first to finish wins")
    ap.add_argument("--epoch-scale", type=float, default=1.0,
                    help="epoch factor; 60k standard: cells per blade 22k / 60k, so that the gradient steps (and the training "
                         "time) per round stay those of the 22k infill (one epoch = every cell of every training blade)")
    ap.add_argument("--pop", type=int, default=40)
    ap.add_argument("--gen", type=int, default=60)
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--per-gpu", type=int, default=3)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--cfd-procs", type=int, default=60, help="solver processes at once (3 per blade)")
    a = ap.parse_args()
    root = os.path.join(HERE, "infill", a.name)
    os.makedirs(root, exist_ok=True)
    sf = os.path.join(root, "state.json")
    state = json.load(open(sf)) if os.path.isfile(sf) else init(a, root)
    lat = json.load(open(a.latent))["latent"]
    shape = LatentDecoder(lat["model"], lat.get("codes"))
    for _ in range(a.rounds):
        if state["cfd_spent"] >= a.budget_cfd:
            say(f"budget spent: {state['cfd_spent']:.0f} CFD blades")
            break
        one_round(a, root, state, shape)


if __name__ == "__main__":
    sys.exit(main())
