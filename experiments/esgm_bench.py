"""Our implementation of eSGM-WM / eSGM (code/ipgsolve/esgm.py) on the benchmark classes.

    python3 experiments/esgm_bench.py <out.csv> <wm|all> <time_limit> <class> [<class> ...]     e.g. 2_20 3_10

'status' NE means the method stopped by its own criteria.  'welfare' is that of the best equilibrium it
holds at that point; every returned profile is certified with verify.certify."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
import csv, glob
from ipgsolve import load_carvalho
from ipgsolve.esgm import solve_esgm
from ipgsolve.verify import certify
import envinfo

out, variant, tl = sys.argv[1], sys.argv[2], float(sys.argv[3])
envinfo.write(out, time_limit=tl, solver=f"our implementation of eSGM ({variant})", classes=sys.argv[4:])
with open(out, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["instance", "n", "m", "status", "time", "welfare", "certified", "max_regret", "rounds", "candidates",
                "best_responses", "sample"])
    for c in sys.argv[4:]:
        files = glob.glob(f"instances/cnp70/Game_{c}_*.npy") or glob.glob(f"instances/knapsack_carvalho/Game_{c}_*.npy")
        for f in sorted(files, key=lambda s: int(s.split("_")[-1][:-4]))[:10]:
            g = load_carvalho(f)
            r = solve_esgm(g, time_limit=tl, welfare=(variant == "wm"))
            cr = certify(g, r.profile) if r.profile is not None else None
            row = [g.name, g.n, g.dim(0), r.status, f"{r.time:.2f}", "" if r.stats["welfare"] is None else f"{r.stats['welfare']:.2f}",
                   cr["ok"] if cr else "", f"{cr['max_regret']:.1e}" if cr else "", r.stats["rounds"], r.stats["candidates"],
                   r.stats["best_responses"], r.stats["sample_sizes"]]
            w.writerow(row); fh.flush(); print(row, flush=True)
envinfo.finish(out)
