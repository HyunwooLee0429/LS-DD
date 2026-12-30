"""Tables that summarize_local.py does not print: the class averages of Table 5, and the tables on
eSGM-WM, the one-hour runs and the sizes of the decision diagrams in the online supplement.

    python3 experiments/summarize_supplement.py"""
import csv, glob, os, statistics as st, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))

L = "results/local/"


def rows(pattern):
    out = {}
    for f in sorted(glob.glob(L + pattern)):
        if not f.endswith("trace.csv"):
            out.update({r["instance"]: r for r in csv.DictReader(open(f))})
    return out


def cls(d, n, m):
    return {k: r for k, r in d.items() if (int(r["n"]), int(r["m"])) == (n, m)}


full, basic = rows("sd_reduced_welfare.csv"), rows("sd_exact_welfare.csv")
lsgm = rows("pdo_cnp70.csv")

print("Table 5, averages over the ten games: welfare / bound of the full setting, welfare of L-SGM")
for n, m in [(3, 10), (2, 20), (3, 20), (2, 40), (3, 40), (2, 80), (2, 100)]:
    c = cls(full, n, m)
    print(f"  {n}x{m}: {st.mean(float(r['welfare']) for r in c.values()):.1f} / "
          f"{st.mean(float(r['bound']) for r in c.values()):.1f}, "
          f"{st.mean(float(lsgm[k]['welfare']) for k in c):.1f}")

print("eSGM-WM: stops, no MNE, mean time, below a proven maximum, better than an unproven one")
for n, m in [(3, 10), (2, 20), (3, 20), (2, 40), (3, 40)]:
    e, c = rows(f"esgm_wm_{n}_{m}.csv"), cls(full, n, m)
    has = {k for k, r in e.items() if r["certified"] == "True"}
    proven = {k for k, r in c.items() if r["status"] == "NE" and r["certified"] == "True"}
    diff = {k: float(e[k]["welfare"]) - float(c[k]["welfare"]) for k in has}
    print(f"  {n}x{m}: {sum(r['status'] == 'NE' for r in e.values())}, {len(e) - len(has)}, "
          f"{st.mean(float(r['time']) for r in e.values()):.0f}, "
          f"{sum(diff[k] < -0.02 for k in has & proven)} of {len(has & proven)}, "
          f"{sum(diff[k] > 0.02 for k in has - proven)} of {len(c) - len(proven)}")

print("One hour: proven, mean time over proven, median gap of the others; the same gaps after 300 seconds")
for key, n, m in [("2_40", 2, 40), ("3_40", 3, 40), ("kp2_60", 2, 60)]:
    p = rows(f"pilot_{key}_*.csv")
    ok = [r for r in p.values() if r["status"] == "NE"]
    early = {}                                    # last record of each run within 300 seconds
    for f in glob.glob(L + f"pilot_{key}_*.trace.csv"):
        for r in csv.DictReader(open(f)):
            if float(r["seconds"]) <= 300 and r["incumbent"]:
                early[r["instance"]] = (float(r["bound"]) - float(r["incumbent"])) / float(r["bound"])
    print(f"  {n}x{m}: {len(ok)}, {st.mean(float(r['time']) for r in ok):.0f}, "
          f"{100 * st.median(float(r['gap']) for r in p.values() if r['status'] != 'NE'):.1f}%, "
          f"{100 * st.median(g for k, g in early.items() if p[k]['status'] != 'NE'):.1f}%")

try:
    from ipgsolve import load_carvalho
    from ipgsolve.reduce import iterated_dominance
except ImportError:
    sys.exit("The sizes of the diagrams need the packages in requirements.txt.")
print("Diagram sizes: items fixed, arcs before and after the reductions, arcs removed")
for n, m in [(3, 10), (2, 20), (3, 20), (2, 40), (3, 40)]:
    a, b = (sum(sum(map(int, r["arcs"].strip("[]").split(","))) for r in cls(d, n, m).values()) for d in (basic, full))
    fixed = 0
    for k in cls(full, n, m):
        lo, up, _ = iterated_dominance(load_carvalho(f"instances/cnp70/{k}.npy"))
        fixed += sum(int((u - l < 0.5).sum()) for l, u in zip(lo, up))
    print(f"  {n}x{m}: {100 * fixed / (10 * n * m):.0f}%, {a:,}, {b:,}, {100 * (1 - b / a):.0f}%")
