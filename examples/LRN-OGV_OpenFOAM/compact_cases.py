"""
Lossless compaction of finished OpenFOAM cascade cases (OPENFOAM/openfoam_g<gid>_c<cid>/), ~64 -> ~30 MB per blade:
  - each OP's constant/polyMesh is a copy of the case's mesh/constant/polyMesh (OpenFOAMSimulator copies it): identical
    copies are replaced by the relative link ../../mesh/constant/polyMesh (OpenFOAM and shutil.copytree follow it);
  - solver logs (log.solver*) are gzipped (zcat to read; no script parses them).
Fields, QoI histories, postProcessing and meshes are untouched. Cases with a file modified in the last hour are skipped
(possibly running). Usage: python compact_cases.py <folder with OPENFOAM/> [...] [--dry-run]
"""
import filecmp
import glob
import gzip
import os
import shutil
import sys
import time


def same_tree(a, b):
    c = filecmp.dircmp(a, b)
    if c.left_only or c.right_only or c.funny_files:
        return False
    _, mismatch, errors = filecmp.cmpfiles(a, b, c.common_files, shallow=False)
    return not mismatch and not errors and all(same_tree(os.path.join(a, d), os.path.join(b, d)) for d in c.common_dirs)


def compact(case, dry):
    newest = max((os.path.getmtime(f) for f in glob.glob(f"{case}/*/log.solver*")), default=0)
    if time.time() - newest < 3600:
        return 0, "recent"
    saved = 0
    ref = os.path.join(case, "mesh", "constant", "polyMesh")
    for pm in glob.glob(f"{case}/*/constant/polyMesh"):
        if os.path.islink(pm) or not os.path.isdir(ref) or os.path.samefile(os.path.dirname(os.path.dirname(pm)), os.path.join(case, "mesh")):
            continue
        if same_tree(pm, ref):
            saved += sum(os.path.getsize(f) for f in glob.glob(f"{pm}/**", recursive=True) if os.path.isfile(f))
            if not dry:
                shutil.rmtree(pm)
                os.symlink(os.path.join("..", "..", "mesh", "constant", "polyMesh"), pm)
    for log in glob.glob(f"{case}/*/log.solver*"):
        if log.endswith(".gz"):
            continue
        size = os.path.getsize(log)
        if not dry:
            with open(log, "rb") as f, gzip.open(log + ".gz", "wb", compresslevel=6) as g:
                shutil.copyfileobj(f, g)
            shutil.copystat(log, log + ".gz")
            saved += size - os.path.getsize(log + ".gz")
            os.remove(log)
        else:
            saved += int(0.9 * size)
    return saved, "ok"


if __name__ == "__main__":
    dry = "--dry-run" in sys.argv
    for folder in [a for a in sys.argv[1:] if a != "--dry-run"]:
        cases = sorted(glob.glob(os.path.join(folder, "OPENFOAM", "openfoam_g*_c*")))
        total, skipped = 0, 0
        for c in cases:
            s, why = compact(c, dry)
            total += s
            skipped += why == "recent"
        print(f"{folder}: {len(cases)} cases, {skipped} skipped (recent), {total / 1e9:.2f} GB {'would be ' if dry else ''}saved",
              flush=True)
