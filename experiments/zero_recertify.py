"""Certify ZERO results from their saved raw output (<out>_raw/<instance>.json) without re-solving.

    python3 experiments/zero_recertify.py <zero_bench out.csv> <instance source: cnp70 | scale:<part>> [--force]

Rows whose 'certified' field is empty and whose status is NashEqFound are certified exactly as in
zero_bench.py (decomposition of the means into feasible pure strategies + regret check); the file
is rewritten in place with the certification columns filled.  With --force every NashEqFound row
is certified again with the current certifier (rows certified by an older decomposition are
refreshed); <out>.recert.json records the commit that did it."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
import csv, json
import numpy as np
from ipgsolve import load_carvalho
from ipgsolve.verify import certify_means

out, src = sys.argv[1], sys.argv[2]
FORCE = "--force" in sys.argv[3:]
if src.startswith("scale:"):
    from scale_instances import configs, make
    games = {g.name: g for g in (make(*c) for c in configs(src[6:]))}
else:
    games = None
rawdir = out[:-4] + "_raw"
rows = list(csv.DictReader(open(out)))
fields = list(rows[0].keys())
done = 0
for r in rows:
    if r["status"] != "NashEqFound" or (r["certified"] and not FORCE):
        continue
    if not os.path.exists(os.path.join(rawdir, r["instance"] + ".json")):
        print(r["instance"], "no raw output, kept as is", flush=True)
        continue
    g = games[r["instance"]] if games else load_carvalho(f"instances/cnp70/{r['instance']}.npy")
    x = json.load(open(os.path.join(rawdir, r["instance"] + ".json")))["x"]
    c = certify_means(g, [np.array(v) for v in x])
    xs = c["profile"].means()
    r.update(certified=c["ok"], max_regret=f"{c['max_regret']:.2e}", decomp_residual=f"{c['decomposition_residual']:.1e}",
             welfare=f"{sum(g.payoff(p, xs) for p in range(g.n)):.2f}", raw_regret=f"{c['raw_regret']:.2e}",
             decomposition="|".join(c["decomposition"]))
    done += 1
    print(r["instance"], r["certified"], r["max_regret"], r["decomposition"], flush=True)
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=fields)
    w.writeheader(); w.writerows(rows)
import envinfo
json.dump(dict(recertified_rows=done, force=FORCE, **{k: v for k, v in envinfo.collect().items()
                                                       if k in ("git_commit", "git_dirty", "git_diff_sha256", "git_untracked",
                                                                "started", "gurobi", "python")}),
          open(out + ".recert.json", "w"), indent=1)
print("certified", done, "rows")
