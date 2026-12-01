#!/usr/bin/env python3
"""
musicaa_laplace_morph.py -- morph a 2D multi-block MUSICAA grid onto a new blade wall by solving a
variable-stiffness Laplace problem for the displacement field over the whole multi-block domain.

Replaces MUSICAA's own morph (WARP2D, `modif_grid_interior` in mod_grid_utilities.f90, driven by
aero_optim/mesh/mesh.py MeshMusicaa), which moves the wall blocks rigidly and lets each outer block absorb the
displacement of its edges, block by block (large wall displacements -> distorted outlet block).

Method
------
Unknown: displacement d = (dx, dy) of every grid point. All blocks form one domain; d minimises
  E(d) = sum_cells k_cell [ |grad d|^2 + lam phi(j) |d_s d - g|^2 ]        (each component of d)
with
  d = x_wall_new - x_wall_old    on the blade wall (faces with BC 0 in param_blocks.ini)
  d = 0                          on inlet and outlet faces (BC < 0)
  d continuous across block interfaces, periodic across the periodic faces (same d on both twins).
* First term: variable-stiffness Laplace, div(k grad d) = 0, with k_cell = (A_med / A_cell)^p (A = cell area,
  A_med = median cell area, p = 1.5): small cells (boundary layer, wake) are stiff and move almost rigidly, large
  cells absorb the deformation.
* Second term (near-wall layer, wall blocks only, wall on Jmin): s = arc length along the wall-normal grid lines
  (j-lines), phi(j) = (1 - (j+1/2)/m)^2 for the first m cell rows (default m = 10, ~0.5 mm), lam = 1e3. It makes each
  near-wall j-line move rigidly with its wall point and rotate by theta_i, the rotation of the local wall tangent
  (g = (R(theta_i) - I) t, t = unit tangent of the j-line), so the first-cell height and the near-wall cell angles
  are kept. theta is smoothed along the wall with a Gaussian of sigma = 0.25 mm arc length: the resampled wall points
  slide around the leading/trailing-edge circles (local tangent rotations up to ~40 deg), and unsmoothed rotations
  cross neighbouring lines there. lam = 0: pure isotropic Laplace (first-cell heights then change by up to +-40 % at
  the trailing edge).
Discretisation: bilinear (Q1) finite elements on the quadrilateral cells of the structured blocks, in physical
coordinates of the reference grid (2x2 Gauss), constant k per cell. Interface and periodic twins are merged into one
unknown (union-find over the face-to-face index correspondence from param_blocks.ini, orientation and +-pitch shift
picked by the smallest gap), so point counts and topology are unchanged and interfaces stay matched (or keep their
reference offsets, if any). Optional `steps` > 1 applies the wall displacement in increments, re-assembling on the
deformed grid each time. Sparse direct solve (scipy, < 1 s for the 31,875-point grid).
Output: <out_dir>/<out_name>_bl<k>.x in the ASCII format of MUSICAA's morph (`1`, `ni nj 1`, x, y, z = 0, Fortran
order, mm), to be followed by MUSICAA's half-cell pre-processing (mode 0, `Half-cell T`).

Wall input: the 275-point profile in the order of `wall_bl` (Jmin edge of each wall block, i = 1..ni, block
corners duplicated), as written by musicaa_dlr/resample_profile.py; blocks in `periodic_bl` are stored one pitch
up (same convention as MeshMusicaa.write_deformed_mesh_edges).

Usage
-----
  python musicaa_laplace_morph.py --ref DIR NAME --blocks param_blocks.ini --profile blade_275.dat \
         --out DIR NAME [--p 1.5] [--lam 1e3] [--m 10] [--sigma 0.25] [--steps 1] [--pitch 40.39] \
         [--wall-bl 3 4 7 6] [--periodic-bl 6]
"""
import argparse
import os
import re
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

FACES = ("Imin", "Imax", "Jmin", "Jmax")


# ----------------------------------------------------------------------------- I/O
def read_x(path: str) -> np.ndarray:
    """Read a MUSICAA ASCII grid block ('1', 'ni nj nk', x, y[, z]) -> (ni, nj, 2) array [mm]."""
    t = open(path).read().split()
    ni, nj, nk = map(int, t[1:4])
    n = ni * nj * nk
    v = np.array(t[4:4 + 2 * n], dtype=float)
    return np.stack([v[:n].reshape((ni, nj), order="F"), v[n:].reshape((ni, nj), order="F")], axis=-1)


def write_x(path: str, P: np.ndarray):
    """Write a block in MUSICAA's morph output format: '1', 'ni nj 1', then x, y and z = 0 (Fortran order, 3 values per
    line), each array starting on a new line: MUSICAA reads each array with one list-directed read, which discards the
    rest of its last line."""
    ni, nj = P.shape[:2]
    with open(path, "w") as f:
        f.write(f"{1:12d}\n{ni:12d}{nj:12d}{1:12d}\n")
        for v in (P[..., 0].ravel(order="F"), P[..., 1].ravel(order="F"), np.zeros(ni * nj)):
            for k in range(0, v.size, 3):
                f.write("".join(f"{x:25.16E}" for x in v[k:k + 3]) + "\n")


def read_topology(param_blocks: str) -> dict:
    """{block: dict(ni, nj, nb=[Imin, Imax, Jmin, Jmax], per=[bool]*4)} from param_blocks.ini."""
    lines = open(param_blocks).read().splitlines()
    topo, blk = {}, None
    for k, ln in enumerate(lines):
        m = re.match(r"!\s*Block\s*#\s*(\d+)", ln)
        if m:
            blk = int(m.group(1))
            topo[blk] = {}
        if blk is None:
            continue
        if "I-direction" in ln:
            topo[blk]["ni"] = int(ln.split()[0])
        if "J-direction" in ln:
            topo[blk]["nj"] = int(ln.split()[0])
        if "Imin" in ln and "Imax" in ln and "Jmin" in ln:
            topo[blk]["nb"] = [int(v) for v in lines[k + 1].split()[:4]]
            topo[blk]["per"] = [f == "p" for f in lines[k + 2].split()[:4]]
    return topo


def read_profile(path: str) -> np.ndarray:
    return np.loadtxt(path, comments="#")[:, :2]


# ----------------------------------------------------------------------------- topology helpers
def face_ids(ni: int, nj: int, face: str) -> np.ndarray:
    """Local point ids (Fortran order, id = i + ni*j) of a face, in increasing index order."""
    i, j = np.arange(ni), np.arange(nj)
    return {"Imin": 0 + ni * j, "Imax": ni - 1 + ni * j, "Jmin": i, "Jmax": i + ni * (nj - 1)}[face]


class UnionFind:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, a):
        r = a
        while self.p[r] != r:
            r = self.p[r]
        while self.p[a] != r:
            self.p[a], a = r, self.p[a]
        return r

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


class MultiBlockGrid:
    """The 2D multi-block grid as one point cloud with merged interface/periodic twins."""

    def __init__(self, G: dict, topo: dict, pitch: float):
        self.G, self.topo, self.pitch = G, topo, pitch
        self.blocks = sorted(G)
        self.off, n = {}, 0
        for b in self.blocks:
            self.off[b] = n
            n += G[b].shape[0] * G[b].shape[1]
        self.npts = n
        self.X = np.concatenate([G[b].reshape(-1, 2, order="F") for b in self.blocks])   # (npts, 2), id order
        uf = UnionFind(n)
        self.iface_gap = {}
        for b in self.blocks:
            ni, nj = G[b].shape[:2]
            nb, per = topo[b]["nb"], topo[b]["per"]
            for k, f in enumerate(FACES):
                m = nb[k]
                if m <= 0:
                    continue
                ia = self.off[b] + face_ids(ni, nj, f)
                best = (np.inf, None)
                for k2, f2 in enumerate(FACES):
                    if topo[m]["nb"][k2] != b or topo[m]["per"][k2] != per[k]:
                        continue
                    ib = self.off[m] + face_ids(*G[m].shape[:2], f2)
                    if ib.size != ia.size:
                        continue
                    for rev in (False, True):
                        jb = ib[::-1] if rev else ib
                        for sh in ((pitch, -pitch) if per[k] else (0.0,)):
                            gap = np.max(np.linalg.norm(self.X[ia] - self.X[jb] - [0.0, sh], axis=1))
                            if gap < best[0]:
                                best = (gap, jb)
                if best[1] is None:
                    raise ValueError(f"block {b} {f}: no matching face on block {m}")
                self.iface_gap[(b, f)] = best[0]
                for a, c in zip(ia, best[1]):
                    uf.union(a, c)
        roots = np.array([uf.find(a) for a in range(n)])
        uniq, self.gid = np.unique(roots, return_inverse=True)       # point id -> global unknown
        self.nglob = uniq.size

    def faces_with_bc(self, cond):
        """Point ids on faces whose BC value satisfies cond(bc)."""
        out = []
        for b in self.blocks:
            ni, nj = self.G[b].shape[:2]
            for k, f in enumerate(FACES):
                if cond(self.topo[b]["nb"][k]):
                    out.append(self.off[b] + face_ids(ni, nj, f))
        return np.concatenate(out) if out else np.zeros(0, int)


# ----------------------------------------------------------------------------- FE assembly
_GP = np.array([-1.0, 1.0]) / np.sqrt(3.0)


def cell_areas(P: np.ndarray) -> np.ndarray:
    a, b, c, d = P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]
    return 0.5 * ((c[..., 0] - a[..., 0]) * (d[..., 1] - b[..., 1]) - (c[..., 1] - a[..., 1]) * (d[..., 0] - b[..., 0]))


def q1_matrices(P: np.ndarray, theta: np.ndarray = None):
    """Q1 element quantities of the cells of block P, local node order (i,j), (i+1,j), (i+1,j+1), (i,j+1):
      K_iso (ni-1, nj-1, 4, 4) = int grad N . grad N dA                  (isotropic Laplacian)
      K_eta (ni-1, nj-1, 4, 4) = int dN/ds dN/ds dA, s = arc length along the j-lines (t = x_eta / |x_eta|)
      F_eta (ni-1, nj-1, 4, 2) = int dN/ds g dA, g = (R(theta) - I) t     (only if theta (ni,) is given: rotation of
                                                                           each j-line, interpolated linearly in i)
    """
    xy = np.stack([P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]], axis=-2)          # (..., 4, 2)
    sx, sy = np.array([-1, 1, 1, -1.0]), np.array([-1, -1, 1, 1.0])
    K = np.zeros(xy.shape[:-2] + (4, 4))
    Ke = np.zeros_like(K)
    F = np.zeros(xy.shape[:-2] + (4, 2))
    for xi in _GP:
        for eta in _GP:
            dN = 0.25 * np.stack([sx * (1 + sy * eta), sy * (1 + sx * xi)])          # (2, 4): d/dxi, d/deta
            J = np.einsum("an,...nc->...ac", dN, xy)                                  # J[a, c] = dx_c / d(xi, eta)_a
            det = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]
            Jinv = np.stack([np.stack([J[..., 1, 1], -J[..., 0, 1]], -1),
                             np.stack([-J[..., 1, 0], J[..., 0, 0]], -1)], -2) / det[..., None, None]
            B = np.einsum("...ca,an->...cn", Jinv, dN)                                # (..., 2, 4) d/dx, d/dy
            w = np.abs(det)
            K += np.einsum("...cm,...cn->...mn", B, B) * w[..., None, None]
            xe = np.linalg.norm(J[..., 1, :], axis=-1)                                # |x_eta|
            Ke += np.einsum("m,n->mn", dN[1], dN[1]) * (w / xe ** 2)[..., None, None]
            if theta is not None:
                th = theta[:-1] * (1 - xi) / 2 + theta[1:] * (1 + xi) / 2              # (ni-1,)
                t = J[..., 1, :] / xe[..., None]                                      # (ni-1, nj-1, 2)
                c, s_ = np.cos(th)[:, None], np.sin(th)[:, None]
                g = np.stack([(c - 1) * t[..., 0] - s_ * t[..., 1], s_ * t[..., 0] + (c - 1) * t[..., 1]], -1)
                F += np.einsum("n,...c->...nc", dN[1], g) * (w / xe)[..., None, None]
    return K, Ke, F


def assemble(mb: MultiBlockGrid, G: dict, p: float, a_med: float, thetas: dict = None, lam: float = 0.0,
             m: int = 0):
    """Global matrix and right-hand side of the energy  sum_cells k [ |grad d|^2 + lam phi(j) |d_s d - g|^2 ]:
    k = (a_med/A)^p per cell; in the wall blocks (keys of thetas, wall on Jmin) the near-wall term with
    phi(j) = (1 - (j+1/2)/m)^2 for the cell rows j < m, s = arc length along the j-lines and g = (R(theta_i) - I) t
    (lam -> inf: each near-wall j-line moves rigidly with its wall point, rotated like the local wall tangent)."""
    thetas = thetas or {}
    rows, cols, vals, frow, fval = [], [], [], [], []
    for b in mb.blocks:
        P = G[b]
        ni, nj = P.shape[:2]
        k = (a_med / np.abs(cell_areas(P))) ** p
        near = b in thetas and lam > 0 and m > 0
        Kiso, Keta, Feta = q1_matrices(P, thetas[b] if near else None)
        Ke = Kiso
        i, j = np.meshgrid(np.arange(ni - 1), np.arange(nj - 1), indexing="ij")
        loc = np.stack([i + ni * j, i + 1 + ni * j, i + 1 + ni * (j + 1), i + ni * (j + 1)], -1)
        g = mb.gid[mb.off[b] + loc]                                                   # (ni-1, nj-1, 4)
        if near:
            phi = lam * np.clip(1.0 - (np.arange(nj - 1) + 0.5) / m, 0.0, None) ** 2
            Ke = Kiso + phi[None, :, None, None] * Keta
            frow.append(g.ravel())
            fval.append((Feta * (phi[None, :] * k)[..., None, None]).reshape(-1, 2))
        Ke = Ke * k[..., None, None]
        rows.append(np.repeat(g, 4, axis=-1).ravel())
        cols.append(np.tile(g, (1, 1, 4)).ravel())
        vals.append(Ke.ravel())
    n = mb.nglob
    K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    f = np.zeros((n, 2))
    if frow:
        np.add.at(f, np.concatenate(frow), np.concatenate(fval))
    return K, f


# ----------------------------------------------------------------------------- morph
def wall_targets(G: dict, topo: dict, profile: np.ndarray, wall_bl, periodic_bl, pitch):
    """{block: (ni, 2) new Jmin-wall coordinates} from the concatenated wall profile."""
    out, j = {}, 0
    for b in wall_bl:
        if topo[b]["nb"][2] != 0:
            raise ValueError(f"block {b}: wall expected on Jmin")
        ni = G[b].shape[0]
        w = profile[j:j + ni].copy()
        if b in periodic_bl:
            w[:, 1] += pitch
        out[b] = w
        j += ni
    if j != len(profile):
        raise ValueError(f"profile has {len(profile)} points, wall blocks {list(wall_bl)} need {j}")
    return out


def wall_loop(mb: MultiBlockGrid, wall_bl) -> list:
    """Closed wall as a list of (block, i) in profile order, one entry per distinct wall point."""
    loop, last = [], None
    for b in wall_bl:
        for i in range(mb.G[b].shape[0]):
            g = mb.gid[mb.off[b] + i]
            if g != last:
                loop.append((b, i, g))
            last = g
    if loop[-1][2] == loop[0][2]:
        loop.pop()
    return loop


def wall_rotation(mb: MultiBlockGrid, loop, old: dict, new: dict, periodic_bl, sigma: float = 0.0) -> dict:
    """Rotation angle [rad] old -> new of the wall tangent (central differences along the closed wall), per wall block
    and i (duplicated block corners get the angle of their distinct point); old/new = {block: (ni, 2)} wall points,
    blocks in periodic_bl stored one pitch up. sigma > 0: Gaussian smoothing along the wall arc length [mm]."""
    def pts(W):
        return np.array([W[b][i] - (np.array([0.0, mb.pitch]) if b in periodic_bl else 0.0) for b, i, _ in loop])
    po, pn = pts(old), pts(new)
    to, tn = np.roll(po, -1, 0) - np.roll(po, 1, 0), np.roll(pn, -1, 0) - np.roll(pn, 1, 0)
    th = np.arctan2(to[:, 0] * tn[:, 1] - to[:, 1] * tn[:, 0], np.sum(to * tn, 1))
    if sigma > 0:
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(po, axis=0), axis=1))])
        per = s[-1] + np.linalg.norm(po[0] - po[-1])
        ds = np.abs(s[:, None] - s[None, :])
        ds = np.minimum(ds, per - ds)
        wgt = np.exp(-0.5 * (ds / sigma) ** 2)
        th = wgt @ th / wgt.sum(1)
    by_gid = {g: th[k] for k, (_, _, g) in enumerate(loop)}
    return {b: np.array([by_gid[g] for g in mb.gid[mb.off[b] + np.arange(old[b].shape[0])]]) for b in old}


def laplace_morph(G_ref: dict, topo: dict, profile: np.ndarray, wall_bl=(3, 4, 7, 6), periodic_bl=(6,),
                  pitch: float = 40.39, p: float = 1.5, lam: float = 1e3, m: int = 10, steps: int = 1,
                  rotate: bool = True, sigma: float = 0.25, verbose: bool = True):
    """Return (morphed grid {block: (ni, nj, 2)}, info dict). lam = 0 or m = 0: pure isotropic Laplace."""
    t0 = time.time()
    mb = MultiBlockGrid(G_ref, topo, pitch)
    W = wall_targets(G_ref, topo, profile, wall_bl, periodic_bl, pitch)
    # wall displacement per global unknown (merged twins must agree)
    dw = np.full((mb.nglob, 2), np.nan)
    disc = 0.0
    for b, w in W.items():
        ids = mb.off[b] + face_ids(*G_ref[b].shape[:2], "Jmin")
        d = w - mb.X[ids]
        g = mb.gid[ids]
        prev = dw[g]
        ok = ~np.isnan(prev[:, 0])
        if ok.any():
            disc = max(disc, float(np.max(np.abs(prev[ok] - d[ok]))))
        dw[g] = d
    wall = np.where(~np.isnan(dw[:, 0]))[0]
    if not np.all(np.isin(mb.gid[mb.faces_with_bc(lambda v: v == 0)], wall)):
        raise ValueError("wall faces (BC 0) not covered by wall_bl")
    farf = np.setdiff1d(mb.gid[mb.faces_with_bc(lambda v: v < 0)], wall)
    fixed = np.concatenate([wall, farf])
    free = np.setdiff1d(np.arange(mb.nglob), fixed)
    a_med = float(np.median(np.concatenate([np.abs(cell_areas(G_ref[b])).ravel() for b in mb.blocks])))
    loop = wall_loop(mb, wall_bl)

    D = np.zeros((mb.nglob, 2))
    G = {b: G_ref[b].copy() for b in mb.blocks}
    for s in range(1, steps + 1):
        cur = {b: G[b][:, 0].copy() for b in wall_bl}
        tgt = {b: G_ref[b][:, 0] + dw[mb.gid[mb.off[b] + face_ids(*G_ref[b].shape[:2], "Jmin")]] * s / steps
               for b in wall_bl}
        thetas = wall_rotation(mb, loop, cur, tgt, periodic_bl, sigma) if lam > 0 and m > 0 else None
        if thetas is not None and not rotate:
            thetas = {b: 0.0 * v for b, v in thetas.items()}
        K, f = assemble(mb, G, p, a_med, thetas, lam, m)
        dd = np.zeros((mb.nglob, 2))
        dd[wall] = dw[wall] * s / steps - D[wall]
        Kff = K[free][:, free].tocsc()
        rhs = f[free] - K[free][:, fixed] @ dd[fixed]
        lu = spla.splu(Kff)
        dd[free] = np.column_stack([lu.solve(rhs[:, 0]), lu.solve(rhs[:, 1])])
        D += dd
        for b in mb.blocks:
            ni, nj = G_ref[b].shape[:2]
            G[b] = G_ref[b] + D[mb.gid[mb.off[b]:mb.off[b] + ni * nj]].reshape((ni, nj, 2), order="F")
    info = dict(npts=mb.npts, nglob=mb.nglob, nwall=wall.size, nfar=farf.size, wall_twin_disc=disc,
                dmax_wall=float(np.max(np.linalg.norm(dw[wall], axis=1))), p=p, lam=lam, m=m, steps=steps,
                iface_gap_ref=max(mb.iface_gap.values()), seconds=time.time() - t0)
    if verbose:
        print(f"laplace_morph: {mb.npts} points -> {mb.nglob} unknowns ({wall.size} wall, {farf.size} inlet/outlet); "
              f"wall displacement max {info['dmax_wall']:.3f} mm; twin disagreement {disc:.1e} mm; "
              f"p = {p}, lam = {lam:g}, m = {m}, steps = {steps}; {info['seconds']:.1f} s")
    return G, info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", nargs=2, required=True, metavar=("DIR", "NAME"), help="reference grid <DIR>/<NAME>_bl*.x")
    ap.add_argument("--blocks", required=True, help="param_blocks.ini (topology and sizes)")
    ap.add_argument("--profile", required=True, help="new wall, 275 points in wall_bl order [mm]")
    ap.add_argument("--out", nargs=2, required=True, metavar=("DIR", "NAME"))
    ap.add_argument("--p", type=float, default=1.5, help="stiffness exponent, k = (A_med/A)^p")
    ap.add_argument("--lam", type=float, default=1e3, help="near-wall j-line stiffening factor (0: pure Laplace)")
    ap.add_argument("--m", type=int, default=10, help="number of near-wall cell rows with the j-line term")
    ap.add_argument("--sigma", type=float, default=0.25, help="smoothing of the wall-tangent rotation [mm]")
    ap.add_argument("--steps", type=int, default=1, help="load increments (stiffness re-assembled each step)")
    ap.add_argument("--pitch", type=float, default=40.39)
    ap.add_argument("--wall-bl", type=int, nargs="+", default=[3, 4, 7, 6])
    ap.add_argument("--periodic-bl", type=int, nargs="*", default=[6])
    a = ap.parse_args(argv)
    topo = read_topology(a.blocks)
    G_ref = {b: read_x(os.path.join(a.ref[0], f"{a.ref[1]}_bl{b}.x")) for b in topo}
    G, _ = laplace_morph(G_ref, topo, read_profile(a.profile), a.wall_bl, a.periodic_bl, a.pitch, p=a.p, lam=a.lam,
                         m=a.m, sigma=a.sigma, steps=a.steps)
    os.makedirs(a.out[0], exist_ok=True)
    for b, P in G.items():
        write_x(os.path.join(a.out[0], f"{a.out[1]}_bl{b}.x"), P)
    print(f"written {a.out[0]}/{a.out[1]}_bl{{{','.join(map(str, sorted(G)))}}}.x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
