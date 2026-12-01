"""
Train one infill round's ensemble on Jean Zay AND on corrsin's GPUs at the same time; the first to finish wins, the other
is stopped (infill.py --jz). Jean Zay: one H100 node (4 GPUs, the 5th network shares GPU 0), train_inr.py only (no eval).

Layout on Jean Zay ($WORK = /lustre/fswork/projects/rech/umy/ugg72ez):
  $WORK/ogv_inr/infill/code/   repo subset (aero_optim/, examples/LRN-OGV_OpenFOAM/surrogate/), synced every round
  $WORK/ogv_inr/infill/work/   SURROGATE_WORK: infill/<name>/data/ (blade files copied, set links kept), runs/<model>/
  $WORK/ogv_inr/infill/jobs/   Slurm scripts and logs
Every remote step goes through `ssh jz` (the user's forwarded agent); if it fails, the local training simply goes on alone.
"""
import os
import shlex
import signal
import subprocess
import time

JZ = "jz"
BASE = "/lustre/fswork/projects/rech/umy/ugg72ez/ogv_inr/infill"
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ACCOUNTS = ["umy@h100", "cqt@h100"]                # both allocations of the team (the other session does the same)
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20"]


def live_agent():
    """The forwarded ssh agent that still answers (VS Code leaves dead sockets behind); sets SSH_AUTH_SOCK."""
    import glob
    socks = sorted(glob.glob("/run/user/%d/vscode-ssh-auth-sock-*" % os.getuid()) +
                   glob.glob(os.path.expanduser("~/.ssh/agent/s.*.sshd.*")), key=lambda f: os.lstat(f).st_mtime, reverse=True)
    for s in socks:
        if subprocess.run(["ssh-add", "-l"], env={**os.environ, "SSH_AUTH_SOCK": s}, capture_output=True).returncode == 0:
            os.environ["SSH_AUTH_SOCK"] = s
            return s
    raise RuntimeError("no live ssh agent (user's VS Code disconnected)")


def sh(cmd, timeout=600):
    """Remote command on Jean Zay; returns stdout (raises on failure)."""
    live_agent()
    r = subprocess.run(SSH + [JZ, cmd], capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError(f"jz: {cmd[:80]}: {r.stderr.strip()[-300:]}")
    return r.stdout


def rsync(args, timeout=3600):
    live_agent()
    r = subprocess.run(["rsync", "-e", " ".join(SSH)] + args, capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError(f"rsync {args[-2:]}: {r.stderr.strip()[-300:]}")


JOB = """#!/bin/bash
#SBATCH --job-name={jobname}
#SBATCH --account={account}
#SBATCH --constraint=h100
#SBATCH --qos=qos_gpu_h100-t3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=96
#SBATCH --hint=nomultithread
#SBATCH --time=12:00:00
#SBATCH --output={base}/jobs/{jobname}_%j.log
source /etc/profile
module purge
module load arch/h100
module load pytorch-gpu/py3/2.8.0
export SURROGATE_WORK={base}/work AERO_RUNS={base}/work OMP_NUM_THREADS=8 TORCHINDUCTOR_COMPILE_THREADS=1
export TRITON_CACHE_DIR=/tmp/triton_$USER TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_$USER MPLCONFIGDIR=/tmp/mpl_$USER
# twin jobs on the two allocations: the first to start claims the round, the other exits at once
mkdir {base}/jobs/{jobname}.claimed 2>/dev/null || {{ echo "twin already started: exit"; exit 0; }}
echo $SLURM_JOB_ID > {base}/jobs/{jobname}.claimed/id
cd {base}/code/examples/LRN-OGV_OpenFOAM/surrogate
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 60 > {base}/jobs/{jobname}_gpu.csv &
SMI=$!
{trainings}
for p in $(jobs -p); do [ "$p" = "$SMI" ] || wait "$p"; done   # a bare wait would also wait for the endless nvidia-smi
kill $SMI
exit 0
"""


class JZRound:
    def __init__(self, work, name, rnd, jobs, log):
        self.work, self.name, self.rnd, self.jobs, self.log = work, name, rnd, jobs, log
        self.jobname, self.id = f"{name}_r{rnd:02d}", None

    def say(self, msg):
        self.log(f"[jz] {msg}")

    def submit(self):
        sh(f"mkdir -p {BASE}/code {BASE}/work/runs {BASE}/jobs")
        rsync(["-a", "--delete", "--exclude", "__pycache__", "--exclude", "*.pyc", f"{REPO}/aero_optim", f"{JZ}:{BASE}/code/"])
        rsync(["-a", "--relative", "--exclude", "__pycache__", f"{REPO}/./examples/LRN-OGV_OpenFOAM/surrogate", f"{JZ}:{BASE}/code/"])
        # data: blade files copied (their links point outside the tree), the sets' internal links kept
        rsync(["-a", "--copy-unsafe-links", "--relative", f"{self.work}/./infill/{self.name}/data/", f"{JZ}:{BASE}/work/"])
        lines = []
        for k, j in enumerate(self.jobs):
            out = f"{BASE}/work/runs/{j['name']}"
            lines.append(f"rm -rf {out}; mkdir -p {out}; python train_inr.py --name {j['name']} --gpu {k % 4} {j['args']} "
                         f"> {out}/train.log 2>&1 &\nsleep 20")
        sh(f"rm -rf {BASE}/jobs/{self.jobname}.claimed")
        self.ids = []
        for acc in ACCOUNTS:                               # same job on both allocations, whichever starts first
            script = JOB.format(jobname=self.jobname, base=BASE, account=acc, trainings="\n".join(lines))
            f = f"{BASE}/jobs/{self.jobname}_{acc.split('@')[0]}.sh"
            sh(f"cat > {f} << 'EOF'\n{script}EOF")
            self.ids.append(sh(f"bash -lc 'sbatch --parsable {f}'").strip().split(";")[0])
        self.id = None                                     # the twin that claimed the round, once known
        self.say(f"submitted jobs {self.ids} on {ACCOUNTS} ({len(self.jobs)} networks, 4 H100)")

    def state(self):
        if self.id is None:
            cid = sh(f"cat {BASE}/jobs/{self.jobname}.claimed/id 2>/dev/null || true", timeout=120).strip()
            if not cid:
                st = sh(f"sacct -j {','.join(self.ids)} -n -X -o State", timeout=120).split()
                return "FAILED" if st and all(x not in ("PENDING", "RUNNING", "REQUEUED") for x in st) else "PENDING"
            self.id = cid
            others = [i for i in self.ids if i != cid]
            sh(f"scancel {' '.join(others)} || true", timeout=120)
            self.say(f"job {cid} started first; twin {others} cancelled")
        out = sh(f"sacct -j {self.id} -n -X -o State", timeout=120).split()
        return out[0] if out else "PENDING"

    def fetch(self):
        """Copy the trained networks back; True if every one has its best_qoi_model.pt."""
        names = [j["name"] for j in self.jobs]
        ok = sh(" ; ".join(f"test -f {BASE}/work/runs/{n}/best_qoi_model.pt && echo {n}" for n in names)).split()
        if len(ok) < len(names):
            self.say(f"job {self.id} ended with {len(ok)} of {len(names)} networks")
            return False
        for n in names:
            loc = os.path.join(self.work, "runs", n)
            subprocess.run(["rm", "-rf", loc])
            rsync(["-a", "--exclude", "tb", f"{JZ}:{BASE}/work/runs/{n}", os.path.join(self.work, "runs") + "/"])
        return True

    def cancel(self):
        if getattr(self, "ids", None):
            try:
                sh(f"scancel {' '.join(self.ids)}", timeout=120)
                self.say(f"jobs {self.ids} cancelled (local training finished first)")
            except Exception as e:
                self.say(f"scancel failed: {e}")


def race(queue_cmd, queue_log, work, name, rnd, jobs, log, poll=120):
    """Local queue (queue_cmd) and Jean Zay together; returns 'local' or 'jz'. The loser is stopped."""
    with open(queue_log, "a") as f:
        p = subprocess.Popen(queue_cmd, stdout=f, stderr=subprocess.STDOUT, cwd=work, start_new_session=True)
    jz = JZRound(work, name, rnd, jobs, log)
    try:
        jz.submit()
    except Exception as e:
        log(f"[jz] not used this round: {e}")
        jz = None
    while True:
        if p.poll() is not None:
            if jz:
                jz.cancel()
            return "local"
        if jz:
            try:
                st = jz.state()
            except Exception as e:                       # e.g. ssh agent gone: keep the local run
                log(f"[jz] state unknown ({e}); polling again later")
                st = "UNKNOWN"
            if st == "COMPLETED" or st in ("FAILED", "TIMEOUT", "CANCELLED", "OUT_OF_MEMORY", "NODE_FAIL"):
                won = False
                if st == "COMPLETED":
                    os.killpg(p.pid, signal.SIGTERM)          # stop the local trainings before replacing their folders
                    p.wait()
                    try:
                        won = jz.fetch()
                    except Exception as e:
                        log(f"[jz] fetch failed: {e}")
                if won:
                    log(f"[jz] job {jz.id} finished first: networks from Jean Zay")
                    return "jz"
                log(f"[jz] job {jz.id} {st}: local training only")
                jz = None
                if p.poll() is not None:                  # local was stopped for a failed fetch: restart it
                    with open(queue_log, "a") as f:
                        p = subprocess.Popen(queue_cmd, stdout=f, stderr=subprocess.STDOUT, cwd=work, start_new_session=True)
        time.sleep(poll)
