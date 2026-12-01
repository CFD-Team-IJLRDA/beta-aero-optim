"""Design of experiments: BladeGen + POD blades evaluated with OpenFOAM at every operating point.

With config "design_vars": "bladegen" there is no POD: the samples are a Latin hypercube over the BladeGen parameters
of config["bladegen"]["param_bounds"] (config["doe"] n_samples, seed), each run through BladeGen in its own folder
(<outdir>/BLADEGEN/<name>, deleted afterwards) and resampled on the baseline's points.
With "design_vars": "latent" the samples are latent codes z1..zd given in <outdir>/doe_samples.csv (written beforehand, e.g.
the codes of chosen BladeGen blades) and each blade is the decoder's output (config["latent"]: model, codes; see
aero_optim.shape.latent_decoder): the simulated blades are exactly the blades of the latent design space.

Usage: doe -c openfoam_config_30k6.json [--pilot N] [--shard I[,J...]/N] [--budget B] [--outdir DIR]
       doe -c openfoam_config_30k6.json --merge N [--outdir DIR]

--shard I/N runs only the DoE samples whose index is I modulo N (the baseline runs in shard 0), so that one DoE can be
split over machines that share the same doe_samples.csv and POD basis; each shard writes doe_results_shard<I>of<N>.csv.
Several shards in one process (I,J/N, e.g. 0,1,2/4 for a machine three times faster than the other) write one file
per shard. --budget overrides config["doe"]["budget"] (solver processes at once on this machine).
--merge N concatenates the N shard files into doe_results.csv (after copying all shards' case folders into one outdir).

Everything is written under config["study"]["outdir"] and the run can be resumed: finished
blades are reloaded from their qois.csv, existing meshes and the POD basis are reused.
"""
import argparse
import json
import logging
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import qmc

from aero_optim.geom import self_intersects
from aero_optim.shape.bladegen_pod import BladeGenParams, BladeGenPOD, build_dataset
from aero_optim.shape.latent_decoder import LatentDecoder
from aero_optim.simulator.cascade_batch import run_blades
from aero_optim.simulator.openfoam import OpenFOAMSimulator
from aero_optim.utils import from_dat

logger = logging.getLogger("doe")
DOE_GID, BASELINE_GID = 0, 1


def load_or_build_pod(config: dict, outdir: str, baseline: np.ndarray) -> BladeGenPOD:
    pod_config, bg = config["pod"], config["bladegen"]
    pod_dir = os.path.join(outdir, "pod")
    basis_file = os.path.join(pod_dir, "basis.npz")
    if os.path.isfile(basis_file):
        logger.info(f"POD basis loaded from {basis_file}")
        return BladeGenPOD.load(basis_file)
    t0 = time.time()
    ds = build_dataset(
        bg["exe"], bg["template"], bg["param_bounds"], baseline, os.path.join(pod_dir, "bladegen"),
        pod_config.get("n_samples", 1000), pod_config.get("seed", 123),
        pod_config.get("n_jobs", max(1, (os.cpu_count() or 2) // 2)),
    )
    np.savez(os.path.join(pod_dir, "dataset.npz"), **ds)
    ok = ~ds["failed"] & np.array([np.all(np.isfinite(d)) and not self_intersects(baseline + d.reshape(-1, 2))
                                   for d in ds["D"]])
    pod = BladeGenPOD.fit(baseline, ds["D"][ok], pod_config.get("n_modes", 5))
    pod.save(basis_file)
    base_err = np.linalg.norm(pod.reconstruct(pod.project(np.zeros_like(baseline))) - baseline, axis=1)
    cum = np.cumsum(pod.energy)
    report = [
        f"BladeGen blades: {len(ds['D'])}, used for POD: {ok.sum()} "
        f"({ds['failed'].sum()} BladeGen failures, {(~ok).sum() - ds['failed'].sum()} self-intersecting)",
        "energy per mode (%): " + " ".join(f"{100 * e:.3f}" for e in pod.energy[:10]),
        "cumulative (%):      " + " ".join(f"{100 * c:.3f}" for c in cum[:10]),
        f"{pod.n_modes} modes capture {100 * cum[pod.n_modes - 1]:.3f} %",
        f"real baseline reconstructed with {pod.n_modes} modes: max error "
        f"{1e6 * np.abs(base_err).max():.0f} um, mean {1e6 * np.abs(base_err).mean():.0f} um",
        "coefficient bounds: " + "; ".join(f"[{lo:.5f}, {hi:.5f}]" for lo, hi in pod.bounds),
        f"built in {time.time() - t0:.0f} s",
    ]
    with open(os.path.join(pod_dir, "pod_report.txt"), "w") as f:
        f.write("\n".join(report) + "\n")
    logger.info("POD basis built:\n" + "\n".join(report))
    return pod


def doe_samples(config: dict, outdir: str, pod: BladeGenPOD) -> pd.DataFrame:
    """**Returns** the DoE samples: POD coefficients c1..cN, plus the BladeGen parameters of each
    blade when config["doe"]["sampling"] is "bladegen".

    - "pod_box" (default): Latin hypercube over the box of the training coefficients. Its corners
      lie outside the BladeGen cloud, so many blades there are not BladeGen blades.
    - "bladegen": the POD training blades themselves (a Latin hypercube over the BladeGen
      parameter bounds), each meshed as its N-mode reconstruction.
    """
    path = os.path.join(outdir, "doe_samples.csv")
    if os.path.isfile(path):
        return pd.read_csv(path, index_col=0)
    doe = config["doe"]
    columns = [f"c{k + 1}" for k in range(pod.n_modes)]
    if doe.get("sampling", "pod_box") == "bladegen":
        ds = np.load(os.path.join(outdir, "pod", "dataset.npz"))
        ok = ~ds["failed"] & np.all(np.isfinite(ds["D"]), axis=1)
        coeffs = np.array([pod.project(d) for d in ds["D"][ok]])
        df = pd.DataFrame(ds["params"][ok], columns=ds["keys"], index=np.flatnonzero(ok))
        df[columns] = coeffs
        df = df.iloc[:doe.get("n_samples", len(df))]
    else:
        unit = qmc.LatinHypercube(d=pod.n_modes, seed=doe.get("seed", 1)).random(doe.get("n_samples", 1000))
        df = pd.DataFrame(qmc.scale(unit, pod.bounds[:, 0], pod.bounds[:, 1]), columns=columns)
    df = df.rename_axis("sample")
    df.to_csv(path)
    return df


def bladegen_samples(config: dict, outdir: str, shape: BladeGenParams) -> pd.DataFrame:
    """**Returns** the DoE samples of design_vars "bladegen": a Latin hypercube over the BladeGen parameter bounds."""
    path = os.path.join(outdir, "doe_samples.csv")
    if os.path.isfile(path):
        return pd.read_csv(path, index_col=0)
    doe = config["doe"]
    unit = qmc.LatinHypercube(d=len(shape.keys), seed=doe.get("seed", 1)).random(doe.get("n_samples", 1000))
    df = pd.DataFrame(qmc.scale(unit, shape.bounds[:, 0], shape.bounds[:, 1]), columns=shape.keys).rename_axis("sample")
    df.to_csv(path)
    return df


def results_row(df_dict_entry: dict[str, pd.DataFrame]) -> dict:
    row = {}
    for op, df in df_dict_entry.items():
        r = df.iloc[0]
        row[f"{op}_status"] = r["status"]
        for q, short in (("MixedoutLossCoef", "w"), ("OutflowAngle", "angle"),
                         ("MPLossCoef", "w_mp"), ("InflowAngle", "inflow_angle")):
            row[f"{op}_{short}"] = r.get(q, np.nan)
            row[f"{op}_{short}_std"] = r.get(f"{q}_std", np.nan)
    if {"ADP_w", "OP1_w", "OP2_w"} <= row.keys():
        row["L_ADP"] = row["ADP_w"]
        row["L_OP"] = 0.5 * (row["OP1_w"] + row["OP2_w"])
    return row


def run(config: dict, pilot: int | None = None, shard: tuple[tuple[int, ...], int] | None = None):
    outdir = config["study"]["outdir"]
    os.makedirs(outdir, exist_ok=True)
    baseline = np.array(from_dat(config["study"]["file"], 2, 1))[:, :2]
    latent = None
    if config.get("design_vars", "pod") == "latent":
        latent = LatentDecoder(config["latent"]["model"], config["latent"].get("codes"))
        pod, shape = None, None
        samples = pd.read_csv(os.path.join(outdir, "doe_samples.csv"), index_col=0)
    elif config.get("design_vars", "pod") == "bladegen":
        bg = config["bladegen"]
        pod, shape = None, BladeGenParams(bg["exe"], bg["template"], bg["param_bounds"], baseline, bg.get("n_jobs", 16))
        samples = bladegen_samples(config, outdir, shape)
    else:
        pod = load_or_build_pod(config, outdir, baseline)
        samples = doe_samples(config, outdir, pod)
    if pilot:
        samples = samples.iloc[:pilot]
    if shard:
        samples = samples[(samples.index % shard[1]).isin(shard[0])]
    budget = config["doe"].get("budget", 96)

    sim = OpenFOAMSimulator(config)
    if pod is not None:
        coeff_cols = [f"c{k + 1}" for k in range(pod.n_modes)]
        blades = [("baseline", BASELINE_GID, 0, baseline, dict(zip(coeff_cols, pod.project(np.zeros_like(baseline)))))]
        profiles, errors = [pod.reconstruct(s[coeff_cols].to_numpy()) for _, s in samples.iterrows()], [""] * len(samples)
    elif latent is not None:
        zc = [f"z{k + 1}" for k in range(latent.n_dim)]
        blades = [("baseline", BASELINE_GID, 0, baseline, {})]
        profiles, errors = [latent.reconstruct(s[zc].to_numpy(float)) for _, s in samples.iterrows()], [""] * len(samples)
    else:
        blades = [("baseline", BASELINE_GID, 0, baseline, {})]
        profiles, errors = shape.profiles(samples[shape.keys].to_numpy(), [f"{i:04d}" for i in samples.index],
                                          os.path.join(outdir, "BLADEGEN"))
    if shard and 0 not in shard[0]:
        blades = []
    blades += [(f"{i:04d}", DOE_GID, int(i), p, s.to_dict()) for (i, s), p in zip(samples.iterrows(), profiles)]
    status = {(gid, cid): "bladegen_failed" for _, gid, cid, p, _ in blades if p is None}
    if status:
        logger.warning(f"{len(status)} BladeGen failures, e.g. {next(e for e in errors if e)}")
    status.update(run_blades(config, sim, [b[:4] for b in blades if b[3] is not None], outdir, budget))

    rows = []
    for name, gid, cid, _, inputs in blades:
        row = {"blade": name, "status": status[(gid, cid)]}
        row.update(inputs)
        if row["status"] == "ok":
            row.update(results_row(sim.df_dict[gid][cid]))
        rows.append(row)
    results = pd.DataFrame(rows)
    if shard:
        idx = results.blade.map(lambda b: 0 if b == "baseline" else int(b) % shard[1])
        for i in shard[0]:
            results[idx == i].to_csv(os.path.join(outdir, f"doe_results_shard{i}of{shard[1]}.csv"), index=False)
    else:
        results.to_csv(os.path.join(outdir, "doe_results.csv"), index=False)
    logger.info(f"{(results.status == 'ok').sum()} / {len(results)} blades simulated, results in {outdir}")
    return results


def merge(outdir: str, n: int) -> pd.DataFrame:
    """**Concatenates** the n shard result files of outdir into doe_results.csv (baseline first, then by blade)."""
    parts = [pd.read_csv(os.path.join(outdir, f"doe_results_shard{i}of{n}.csv"), dtype={"blade": str}) for i in range(n)]
    results = pd.concat(parts, ignore_index=True)
    results = pd.concat([results[results.blade == "baseline"], results[results.blade != "baseline"].sort_values("blade")])
    results.to_csv(os.path.join(outdir, "doe_results.csv"), index=False)
    logger.info(f"merged {n} shards: {len(results)} blades, {(results.status == 'ok').sum()} ok")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-c", "--config", required=True, help="path to the JSON config")
    parser.add_argument("--pilot", type=int, default=None, help="only run the first N DoE samples")
    parser.add_argument("--shard", default=None, help="I[,J...]/N: run only the samples whose index modulo N is listed")
    parser.add_argument("--budget", type=int, default=None, help="override config['doe']['budget'] on this machine")
    parser.add_argument("--merge", type=int, default=None, help="merge N shard result files into doe_results.csv")
    parser.add_argument("--outdir", default=None, help="override config['study']['outdir'] (e.g. on another machine)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config_path = os.path.abspath(args.config)
    config = json.load(open(config_path))
    os.chdir(os.path.dirname(config_path))
    if args.outdir:
        config["study"]["outdir"] = os.path.abspath(args.outdir)
    if args.merge:
        merge(config["study"]["outdir"], args.merge)
        return
    if args.budget:
        config["doe"]["budget"] = args.budget
    shard = None
    if args.shard:
        ids, n = args.shard.split("/")
        shard = (tuple(int(i) for i in ids.split(",")), int(n))
    run(config, args.pilot, shard)


if __name__ == "__main__":
    main()
