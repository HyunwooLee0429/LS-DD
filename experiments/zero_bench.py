"""Same-machine head-to-head: ZERO's C++ Cut-and-Play on the 70 CnP instances.

    python3 experiments/zero_bench.py <out.csv> <lcp: mip|path|minlp> <obj: feas|quad> [tl] [glob]

Each instance is converted (tools/zero_convert.py), solved by tools/zero/zero_ipg (ZERO built
per tools/zero/README.md), and ZERO's mean strategies are certified on the ORIGINAL game:
decomposed into feasible pure strategies and checked with verify.certify (regret by MILP or
enumeration).  Welfare is recomputed by ipgsolve from the certified profile.

'status' is ZERO's own status, or 'crash' when the ZERO process exits non-zero or leaves no readable
output (exit code in 'returncode', stderr in <out>_raw/<instance>.json), or 'killed' after the hard
wall-clock kill at time_limit + 120 s.  Each instance starts with its output files deleted, so a
failed call can never be read as the previous instance's (or a previous run's) result."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code")); sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import csv, glob, json, subprocess, tempfile, time
import numpy as np
from ipgsolve import load_carvalho
from ipgsolve.verify import certify_means
from zero_convert import write_zero_text
import envinfo

ZERO = os.environ.get("ZERO_IPG", os.path.expanduser("~/src/ZERO/bin/zero_ipg"))
CUTS = os.environ.get("ZERO_CUTS", "1")   # cut aggressiveness; 1 = the paper's fastest CnP-PATH configuration
out, lcp, obj = sys.argv[1], sys.argv[2], sys.argv[3]
tl = float(sys.argv[4]) if len(sys.argv) > 4 else 300.0
pattern = sys.argv[5] if len(sys.argv) > 5 else "instances/cnp70/*.npy"
if pattern.startswith("scale:"):         # generated Table-2 instances, identical to scale.py's
    from scale_instances import configs, make
    games = [lambda c=c: make(*c) for c in configs(pattern[6:])]
else:
    files = sorted(glob.glob(pattern), key=lambda f: tuple(int(t) for t in os.path.basename(f)[5:-4].split("_")))
    games = [lambda f=f: load_carvalho(f) for f in files]
if os.environ.get("ZERO_ONLY"):          # comma-separated instance names, e.g. to re-run a subset
    only = set(os.environ["ZERO_ONLY"].split(","))
    games = [mk for mk in games if mk().name in only]
rawdir = out[:-4] + "_raw"               # ZERO's own output per instance, for re-certification
os.makedirs(rawdir, exist_ok=True)
envinfo.write(out, time_limit=tl, solver=f"ZERO CnP lcp={lcp} obj={obj}", zero_binary=ZERO, cut_aggressiveness=int(CUTS),
              devtol=3e-4, path_license=("courtesy, expires 31 Dec 2035" if os.environ.get("PATH_LICENSE_STRING")
                                         else "none (demo mode)") if lcp == "path" else None)
with open(out, "w", newline="") as fh, tempfile.TemporaryDirectory() as tmp:
    w = csv.writer(fh)
    w.writerow(["instance", "n", "m", "status", "time", "zero_wallclock", "iters", "certified", "max_regret",
                "decomp_residual", "welfare", "error", "raw_regret", "decomposition", "returncode"])
    for mk in games:
        g = mk()
        txt, js = os.path.join(tmp, "g.txt"), os.path.join(tmp, "o.json")
        raw = os.path.join(rawdir, g.name + ".json")
        for f in (js, raw):                       # never read the previous instance's or a previous run's output
            if os.path.exists(f):
                os.remove(f)
        write_zero_text(g, txt)
        t0 = time.perf_counter()
        rc = ""
        try:
            cp = subprocess.run([ZERO, txt, js, "--lcp", lcp, "--obj", obj, "--tl", str(tl), "--threads", "1", "--cuts", CUTS],
                                capture_output=True, text=True, timeout=tl + 120)
            rc = cp.returncode
            try:
                r = json.load(open(js)) if rc == 0 else None
            except (OSError, ValueError):         # no output file, or a truncated one
                r = None
            if r is None:                         # non-zero exit or no usable output: a crash, counted as unsolved
                r = dict(status="crash", error=f"exit code {rc}: {cp.stderr.strip()[-60:]}",
                         wall=time.perf_counter() - t0, zero_wallclock="", iterations="", x=[])
            r["stderr_tail"] = cp.stderr[-2000:]      # PATH termination codes when ZERO_PATH_DEBUG is set
            json.dump(r, open(raw, "w"))
        except subprocess.TimeoutExpired:
            r = dict(status="killed", error="", wall=time.perf_counter() - t0, zero_wallclock="", iterations="", x=[])
        cert, reg, res, sw, rawr, dec = "", "", "", "", "", ""
        if os.environ.get("ZERO_NOCERT"):
            pass                                  # certify later from <out>_raw/ (experiments/zero_recertify.py)
        elif r["status"] == "NashEqFound" and r["x"] and all(len(x) for x in r["x"]):
            c = certify_means(g, [np.array(x) for x in r["x"]])
            xs = c["profile"].means()
            cert, reg, res = c["ok"], f"{c['max_regret']:.2e}", f"{c['decomposition_residual']:.1e}"
            rawr, dec = f"{c['raw_regret']:.2e}", "|".join(c["decomposition"])
            sw = f"{sum(g.payoff(p, xs) for p in range(g.n)):.2f}"
        row = [g.name, g.n, g.dim(0), r["status"], f"{r['wall']:.4f}", r["zero_wallclock"], r["iterations"],
               cert, reg, res, sw, r.get("error", "")[:80], rawr, dec, rc]
        w.writerow(row); fh.flush(); print(row, flush=True)
envinfo.finish(out)
