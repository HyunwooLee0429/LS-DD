"""Same-machine comparison with the original SGM / m-SGM code (Carvalho, Lodi, Pedroso 2022).

    python3 experiments/sgm_bench.py <out.csv> <msgm|sgm> <time_limit> [glob | scale:<part>]

Each instance runs in a fresh process (tools/sgm/sgm_worker.py) with SGM_TIME_LIMIT set and a hard
wall-clock kill at time_limit + 60 s, because SGM checks its limit only between iterations.
'time' is the wall time of the full call, including SGM's initial strategies (SGM's own timer,
'sgm_cpu_time', starts after them).  Every reported equilibrium is certified on the original game
with verify.certify, exactly as for PDO and ZERO.

'status' is NE, over_time, time_limit, early_stop or crash (accounting.sgm_run_status); 'returncode'
is the worker's exit code ('killed' after the hard kill), and a failed worker's stderr is kept in
<out>_raw/<instance>.stderr.txt.  Each instance starts with its raw output deleted, so a failed call
can never be read as a previous run's result."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
import csv, glob, json, subprocess, tempfile, time
import numpy as np
from ipgsolve import load_carvalho
from ipgsolve.game import MixedProfile
from ipgsolve.verify import certify
from accounting import sgm_run_status
import envinfo

out, variant, tl = sys.argv[1], sys.argv[2], float(sys.argv[3])
pattern = sys.argv[4] if len(sys.argv) > 4 else "instances/cnp70/*.npy"
if pattern.startswith("scale:"):
    from scale_instances import configs, make
    items = [(make(*c).name, "scale:" + ",".join(map(str, c)), (lambda c=c: make(*c))) for c in configs(pattern[6:])]
else:
    files = sorted(glob.glob(pattern), key=lambda f: tuple(int(t) for t in os.path.basename(f)[5:-4].split("_")))
    items = [(os.path.basename(f)[:-4], f, (lambda f=f: load_carvalho(f))) for f in files]
if os.environ.get("SGM_ONLY"):
    only = set(os.environ["SGM_ONLY"].split(","))
    items = [it for it in items if it[0] in only]
sgm_dir = os.environ.get("SGM_DIR", os.path.expanduser("~/src/IPG"))
commit = subprocess.run(["git", "-C", sgm_dir, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
envinfo.write(out, time_limit=tl, solver=f"original {'m-SGM' if variant == 'msgm' else 'SGM'} (mxmmargarida/IPG + tools/sgm/sgm.patch)",
              sgm_commit=commit, max_iter="1e9")
rawdir = out[:-4] + "_raw"; os.makedirs(rawdir, exist_ok=True)
worker = os.path.join(HERE, "..", "tools", "sgm", "sgm_worker.py")
env = dict(os.environ, SGM_TIME_LIMIT=str(tl))
with open(out, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["instance", "n", "m", "status", "time", "sgm_cpu_time", "iters", "backtracks", "certified",
                "max_regret", "welfare", "support", "returncode"])
    for name, src, mk in items:
        g = mk()
        js, errf = os.path.join(rawdir, name + ".json"), os.path.join(rawdir, name + ".stderr.txt")
        for f in (js, errf):                      # never read a previous run's output for this instance
            if os.path.exists(f):
                os.remove(f)
        t0 = time.perf_counter()
        r = rc = None
        try:
            cp = subprocess.run([sys.executable, worker, src, variant, js], env=env, timeout=tl + 60,
                                capture_output=True, text=True, errors="replace")
            rc = cp.returncode
            try:
                r = json.load(open(js))
            except (OSError, ValueError):         # no output file, or a truncated one
                r = None
            if rc != 0 or r is None:              # keep the worker's error for the record
                with open(errf, "w") as eh:
                    eh.write(f"exit code {rc}\n{cp.stderr[-4000:]}")
        except subprocess.TimeoutExpired:
            pass
        status = sgm_run_status(r, rc, tl)
        if rc is None or status == "crash":       # killed, or no usable output: harness wall time, nothing found
            r = dict(found=False, wall=time.perf_counter() - t0, sgm_cpu_time="", iterations="", backtracks="", ne=[], S=[])
        cert = reg = sw = sup = ""
        if r["found"]:
            S = [[np.array(s) for s in Sp] for Sp in r["S"]]
            off = np.cumsum([0] + [len(Sp) for Sp in S])
            probs = [np.maximum(np.array(r["ne"][off[p]:off[p + 1]]), 0) for p in range(g.n)]
            probs = [q / q.sum() for q in probs]
            prof = MixedProfile(S, probs)
            c = certify(g, prof)
            cert, reg = c["ok"], f"{c['max_regret']:.2e}"
            # expected welfare of the mixed profile, as run_bench.py reports it for PDO; the payoff at the
            # mean profile differs when a player with an own-quadratic term mixes
            sw, sup = f"{sum(g.expected_payoff(p, prof) for p in range(g.n)):.2f}", prof.support_sizes()
        row = [name, g.n, g.dim(0), status, f"{r['wall']:.4f}", r["sgm_cpu_time"], r["iterations"], r["backtracks"],
               cert, reg, sw, sup, "killed" if rc is None else rc]
        w.writerow(row); fh.flush(); print(row, flush=True)
envinfo.finish(out)
