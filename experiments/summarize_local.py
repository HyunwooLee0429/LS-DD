"""Tables for the runs in results/local/.
    python3 experiments/summarize_local.py

A run split over several files (<name>.csv, <name>_rest.csv for instances resumed after an
interruption, <name>_recert.csv for re-runs certified with the fixed certifier) is merged by
instance; later files override earlier ones.

Counting rule, the same for every method and table (experiments/accounting.py): a run is solved only
if it reports an equilibrium within the time limit (PDO: and passes our certificate); every other run
counts at the time limit in the shifted geometric mean, whatever its actual stopping time."""
import collections, csv, json, os
import numpy as np
from accounting import counted_time, merge_reruns, pdo_solved, sgm_found, zero_found

D = "results/local"
PUB_PATH = {(3, 10): 0.03, (2, 20): 0.03, (3, 20): 0.07, (2, 40): 0.62, (3, 40): 0.79, (2, 80): 4.93, (2, 100): 14.56}
PUB_Q = {(3, 10): 812.48, (2, 20): 684.19, (3, 20): 1488.96, (2, 40): 1433.13, (3, 40): 2991.76, (2, 80): 3127.96,
         (2, 100): 3750.38}
ORDER = [(3, 10), (2, 20), (3, 20), (2, 40), (3, 40), (2, 80), (2, 100)]
TL = 300.0
CNP_TL = 120.0                                # the CnP re-implementation ran at 120 s


def sgm(t, s=10.0):
    t = np.asarray(t, float)
    return float(np.exp(np.mean(np.log(t + s))) - s) if len(t) else float("nan")


def load(name):
    rows = {}
    for suffix in ("", "_rest", "_recert"):
        p = os.path.join(D, name + suffix + ".csv")
        if os.path.exists(p):
            rows.update({r["instance"]: r for r in csv.DictReader(open(p))})
    return rows


def load_glob(prefix):
    """All files results/local/<prefix>*.csv merged by instance (split / resumed SGM runs).  A run that
    failed early (crash, early stop, or a worker that never ran)
    gives way to a rerun of the same instance, and each such row is printed; without a rerun it stays
    and counts at the time limit (accounting.merge_reruns)."""
    import glob as _g
    files = [(p, list(csv.DictReader(open(p)))) for p in sorted(_g.glob(os.path.join(D, prefix + "*.csv")))]
    return merge_reruns(files, TL, sgm_found)


def sfound(r, tl=TL):
    """SGM / m-SGM found an equilibrium within the limit."""
    return sgm_found(r, tl)


def scert(r, tl=TL):
    return sfound(r, tl) and r["certified"] == "True"


def scell(rows, tl=TL):
    if not rows:
        return "—"
    t = [counted_time(r, sfound(r, tl), tl) for r in rows]
    return f"{sum(sfound(r, tl) for r in rows)}/{len(rows)} ({sum(scert(r, tl) for r in rows)}) / {sgm(t):.2f}"


def psolved(r):
    """PDO found an equilibrium within the limit and it is certified."""
    return pdo_solved(r, TL)


def env(name):
    p = os.path.join(D, name + ".csv.env.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def cls(rows, key=lambda r: (int(r["n"]), int(r["m"]))):
    by = collections.defaultdict(list)
    for r in rows.values():
        by[key(r)].append(r)
    return by


def found(r):
    """ZERO reported an equilibrium within the limit (CnP works to its own deviation tolerance 3e-4)."""
    return zero_found(r, TL)


def cert(r):
    """... and it passes our certificate at the 1e-6 standard used for PDO."""
    return found(r) and r["certified"] == "True"


def zcell(rows):
    if not rows:
        return "—"
    t = [counted_time(r, found(r), TL) for r in rows]
    return f"{sum(map(found, rows))}/{len(rows)} ({sum(map(cert, rows))}) / {sgm(t):.2f}"


def headtohead(pdo, z, label):
    both = [(float(pdo[i]["time"]), float(z[i]["time"])) for i in pdo if i in z and found(z[i])]
    if both:
        b = np.array(both)
        print(f"PDO vs ZERO {label} on the {len(b)} instances ZERO solved: PDO sgm {sgm(b[:, 0]):.4f} s, "
              f"ZERO {sgm(b[:, 1]):.3f} s; median ratio {np.median(b[:, 1] / b[:, 0]):.1f}x; "
              f"PDO faster on {int((b[:, 0] < b[:, 1]).sum())}/{len(b)}.")


pdo, cnp = load("pdo_cnp70"), load("cnp_cnp70")
zp1, zp0, zf, zq = load("zero_cnppath_c1_cnp70"), load("zero_cnppath_cnp70"), load("zero_cnpmip_feas_cnp70"), load("zero_cnpmipq_cnp70")
zf1, zq1 = load("zero_cnpmip_feas_c1_cnp70"), load("zero_cnpmipq_c1_cnp70")      # the MIP configurations with cuts (C=1)
e = env("pdo_cnp70")
print(f"Environment: {e.get('machine')}, {e.get('os')}, Python {e.get('python')}, Gurobi {e.get('gurobi')} "
      f"({e.get('license')}), {e.get('threads_per_solve')} thread per solve.\n")
print("## Table 1L: 70 CnP instances, same machine (time limit 300 s; CnP re-impl 120 s)")
print("| n | m | PDO sgm (s) | PDO max (s) | PDO cert | ZERO CnP-PATH C=1 found (cert) / sgm | ZERO CnP-PATH C=0 found (cert) / sgm | "
      "ZERO CnP-MIP C=0 found (cert) / sgm | ZERO CnP-MIP-Q C=0 found (cert) / sgm | ZERO CnP-MIP C=1 found (cert) / sgm | "
      "ZERO CnP-MIP-Q C=1 found (cert) / sgm | CnP re-impl solved / sgm | published CnP-PATH sgm |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
P, Z1, Z0, F, Q, C = cls(pdo), cls(zp1), cls(zp0), cls(zf), cls(zq), cls(cnp)
F1, Q1 = cls(zf1), cls(zq1)
for k in ORDER:
    pk = P.get(k, [])
    tp = [counted_time(r, psolved(r), TL) for r in pk]
    cs = C.get(k, [])
    ct = [counted_time(r, sgm_found(r, CNP_TL), CNP_TL) for r in cs]
    cn = f"{sum(sgm_found(r, CNP_TL) for r in cs)}/{len(cs)} / {sgm(ct):.2f}" if cs else "—"
    print(f"| {k[0]} | {k[1]} | {sgm(tp):.4f} | {max(tp):.3f} | {sum(map(psolved, pk))}/{len(tp)} | "
          f"{zcell(Z1.get(k))} | {zcell(Z0.get(k))} | {zcell(F.get(k))} | {zcell(Q.get(k))} | {zcell(F1.get(k))} | {zcell(Q1.get(k))} | {cn} | {PUB_PATH[k]:.2f} |")
print('\n"found": ZERO reported an equilibrium; "(cert)": of those, how many pass our 1e-6 certificate. '
      "Unsolved runs count at the time limit in the sgm.\n")
for lab, z in (("CnP-PATH C=1", zp1), ("CnP-PATH C=0", zp0), ("CnP-MIP C=0", zf), ("CnP-MIP-Q C=0", zq),
               ("CnP-MIP C=1", zf1), ("CnP-MIP-Q C=1", zq1)):
    headtohead(pdo, z, lab)
    if z:
        print(f"  {lab}: found {sum(found(r) for r in z.values())}/{len(z)}, certified {sum(cert(r) for r in z.values())}, "
              f"time limit {sum(r['status'] == 'TimeLimit' for r in z.values())}.")
slow = [i for i in zp1 if not found(zp1[i]) or float(zp1[i]["time"]) >= 1.0]
print(f"CnP-PATH C=1 needs >= 1 s or fails on {len(slow)} instances (median "
      f"{np.median([float(zp1[i]['time']) if found(zp1[i]) else TL for i in slow]):.1f} s); PDO faster on "
      f"{sum(float(pdo[i]['time']) < (float(zp1[i]['time']) if found(zp1[i]) else TL) for i in slow)}/{len(slow)}; "
      f"PDO max over all 70: {max(float(r['time']) for r in pdo.values()):.3f} s.")
out_hull = [float(r["decomp_residual"]) for z in (zp1, zf, zq, zf1, zq1) for r in z.values()
            if found(r) and "outside_hull" in (r.get("decomposition") or "")]
if out_hull:
    print(f"Means outside conv(X_p) among reported equilibria (C=1 PATH and the MIP runs): {len(out_hull)}, "
          f"largest l1 distance {max(out_hull):.1e}.")

ms, ss = load_glob("sgm_msgm_cnp70"), load_glob("sgm_sgm_cnp70")
if ms:
    print("\n## Table 1S: original SGM / m-SGM on the 70 CnP instances (same machine, 1 thread, 300 s)")
    print("| n | m | PDO sgm (s) | m-SGM found (cert) / sgm | SGM found (cert) / sgm | published SGM sgm (#TL) |")
    print("|---|---|---|---|---|---|")
    MS, SS = cls(ms), cls(ss)
    PUB_SGM = {(3, 10): (2.11, 0), (2, 20): (0.01, 0), (3, 20): (0.20, 0), (2, 40): (1.26, 0), (3, 40): (27.04, 2),
               (2, 80): (14.97, 1), (2, 100): (77.13, 3)}
    for k in ORDER:
        tp = [counted_time(r, psolved(r), TL) for r in P.get(k, [])]
        print(f"| {k[0]} | {k[1]} | {sgm(tp):.4f} | {scell(MS.get(k))} | {scell(SS.get(k))} | {PUB_SGM[k][0]:.2f} ({PUB_SGM[k][1]}) |")
    for lab, R in (("m-SGM", ms), ("SGM", ss)):
        hard = [i for i in R if (float(R[i]["time"]) if sfound(R[i]) else TL) >= 1.0]
        print(f"{lab}: needs >= 1 s or fails on {len(hard)} instances; PDO max on those "
              f"{max(float(pdo[i]['time']) for i in hard):.3f} s; PDO faster on "
              f"{sum(float(pdo[i]['time']) < (float(R[i]['time']) if sfound(R[i]) else TL) for i in hard)}/{len(hard)}.")

# ------------------------------------------------------------------ scaling
def scale_rows(names):
    rows = []
    for f in names:
        p = os.path.join(D, f)
        if os.path.exists(p):
            rows += list(csv.DictReader(open(p)))
    return rows


def scale_key(name):          # KP_2_200_1_s4001 / MKP_3_50_5_1_s3501
    t = name.split("_")
    return ("kp", int(t[1]), int(t[2]), 1) if t[0] == "KP" else ("mkp", int(t[1]), int(t[2]), int(t[3]))


pdo_s = scale_rows(["scale_pdo_part1_numba.csv", "scale_pdo_part2_numba.csv"])
pdo_old = scale_rows(["scale_pdo_part1.csv", "scale_pdo_part2.csv"])
zs = {}
for f in ("zero_cnppath_c1_scale1", "zero_cnppath_c1_scale2"):
    zs.update(load(f))
if pdo_s:
    G = collections.defaultdict(list)
    for r in pdo_s:
        G[(r["family"], int(r["n"]), int(r["m"]), int(r["r"]))].append(r)
    G0 = collections.defaultdict(list)
    for r in pdo_old:
        G0[(r["family"], int(r["n"]), int(r["m"]), int(r["r"]))].append(r)
    ZS = collections.defaultdict(list)
    for r in zs.values():
        ZS[scale_key(r["instance"])].append(r)
    MSS = collections.defaultdict(list)
    for r in load_glob("sgm_msgm_scale").values():
        MSS[scale_key(r["instance"])].append(r)
    print("\n## Table 2L: scaling, same machine (PDO with compiled Lemke; 300 s for every method; "
          "every unsolved run counts 300 s in the sgm, whatever its actual stopping time)")
    print("| family | n | m | constraints | PDO solved+cert | PDO sgm (s) | PDO max over solved (s) | PDO before compiled Lemke (120 s on the last five classes, actual times): solved / sgm | "
          "ZERO CnP-PATH found (cert) / sgm | ZERO failure modes | m-SGM found (cert) / sgm |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for k, rs in G.items():
        ok = [r for r in rs if psolved(r)]
        t = [float(r["time"]) if r in ok else TL for r in rs]      # same rule as the baselines
        tmax = max([float(r["time"]) for r in ok] or [float("nan")])
        o = G0.get(k, [])
        oo = f"{sum(r['status'] == 'NE' and r['certified'] == 'True' for r in o)}/{len(o)} / {sgm([float(r['time']) for r in o]):.2f}" if o else "—"
        zr = ZS.get(k, [])
        fails = collections.Counter(r["status"] for r in zr if not found(r))
        print(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {len(ok)}/{len(rs)} | {sgm(t):.2f} | {tmax:.1f} | {oo} | "
              f"{zcell(zr)} | {', '.join(f'{v} {s}' for s, v in fails.items()) or '—'} | {scell(MSS.get(k))} |")

# ------------------------------------------------------------------ welfare
sx, sr = load("sd_exact_welfare"), load("sd_reduced_welfare")
if sx or sr:
    print("\n## Welfare: exact DD strong-duality MIQCP, plain vs reduced (dominance + ordering + pi bounds + PDO start), 300 s")
    print("| n | m | plain: proven | plain mean time | reduced: proven | reduced mean time (incl. PDO) | reduced: median gap (unproven) | "
          "reduced mean SW (proven) | ZERO CnP-MIP-Q cert / mean SW (same inst.) | PDO mean SW | published CnP-MIP-Q |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    X, R = cls(sx), cls(sr)
    for k in ORDER:
        xs, rs = X.get(k, []), R.get(k, [])
        if not rs and not xs:
            continue
        px = [r for r in xs if r["status"] == "NE" and r["certified"] == "True"]
        pr = [r for r in rs if r["status"] == "NE" and r["certified"] == "True"]
        un = [r for r in rs if r not in pr and r["welfare"] and r["bound"]]
        gap = [(float(r["bound"]) - float(r["welfare"])) / abs(float(r["bound"])) for r in un]
        names = [r["instance"] for r in pr]
        zqs = [zq[i] for i in names if i in zq and cert(zq[i])]
        pw = [float(pdo[i]["welfare"]) for i in names if i in pdo]
        print(f"| {k[0]} | {k[1]} | {len(px)}/{len(xs)} | {np.mean([float(r['time']) for r in xs]) if xs else float('nan'):.1f} | "
              f"{len(pr)}/{len(rs)} | {np.mean([float(r['time']) for r in rs]) if rs else float('nan'):.1f} | "
              f"{100 * np.median(gap) if gap else float('nan'):.1f}% | "
              f"{np.mean([float(r['welfare']) for r in pr]) if pr else float('nan'):.1f} | "
              f"{len(zqs)}/{len(names)} / {np.mean([float(r['welfare']) for r in zqs]) if zqs else float('nan'):.1f} | "
              f"{np.mean(pw) if pw else float('nan'):.1f} | {PUB_Q[k]:.1f} |")
    print("Mean SW columns are over the instances the reduced model proved optimal, so they compare like with like.")

# ------------------------------------------------------------------ lot-sizing (second family)
pl, ml, sl = load("pdo_lotsizing"), load_glob("sgm_msgm_lotsizing"), load_glob("sgm_sgm_lotsizing")
if pl:
    print("\n## Table 3L: lot-sizing games (Carvalho et al.; continuous production, own-quadratic payoffs), 300 s")
    print("| n | T | variables/player | PDO cert / sgm (max) | m-SGM found (cert) / sgm (max) | SGM found (cert) / sgm (max) | pure NE (PDO) |")
    print("|---|---|---|---|---|---|---|")
    L = cls(pl)
    for k in sorted(L, key=lambda k: (k[1], k[0])):
        ii = [r["instance"] for r in L[k]]
        tp = [counted_time(pl[i], psolved(pl[i]), TL) for i in ii]
        def sc(D):
            t = [float(D[i]["time"]) if sfound(D[i]) else TL for i in ii]
            return f"{sum(sfound(D[i]) for i in ii)}/{len(ii)} ({sum(scert(D[i]) for i in ii)}) / {sgm(t):.3f} ({max(t):.2f})"
        pure = sum(pl[i]["support"] == str([1] * k[0]) for i in ii)
        print(f"| {k[0]} | {(k[1] - 1) // 4} | {k[1]} | {sum(psolved(pl[i]) for i in ii)}/{len(ii)} / "
              f"{sgm(tp):.3f} ({max(tp):.2f}) | {sc(ml)} | {sc(sl)} | {pure}/{len(ii)} |")

    # head-to-head statements for the text
    if pdo_s and zs:
        P2 = {}
        for r in pdo_s:
            nm = (f"KP_{r['n']}_{r['m']}_{r['ins']}" if r["family"] == "kp" else f"MKP_{r['n']}_{r['m']}_{r['r']}_{r['ins']}")
            P2[nm] = r
        Z2 = {"_".join(i.split("_")[:-1]): r for i, r in zs.items()}
        psolved = lambda r: r["status"] == "NE" and r["certified"] == "True"
        zfound = [i for i in Z2 if found(Z2[i])]
        zbad = [i for i in Z2 if not found(Z2[i]) or float(Z2[i]["time"]) >= 60.0]
        pt = [float(P2[i]["time"]) for i in zbad if psolved(P2[i])]
        print(f"\nScaling: PDO solves {sum(map(psolved, P2.values()))}/{len(P2)}; ZERO CnP-PATH finds {len(zfound)} "
              f"({sum(cert(Z2[i]) for i in zfound)} certified).")
        print(f"Where CnP-PATH fails or needs >= 60 s ({len(zbad)} instances): PDO solves {len(pt)}, median {np.median(pt):.2f} s, max {max(pt):.1f} s.")
        both = [(float(P2[i]["time"]), float(Z2[i]["time"])) for i in zfound if psolved(P2[i])]
        b = np.array(both)
        print(f"On the {len(zfound)} instances CnP-PATH solves: PDO solves {len(both)}, faster on {int((b[:, 0] < b[:, 1]).sum())}; "
              f"medians {np.median(b[:, 0]):.2f} s vs {np.median(b[:, 1]):.1f} s.")
        st = collections.Counter(r["status"] for r in Z2.values())
        print("ZERO statuses:", dict(st))
        # why a run ended 'Numerical': PATH's termination code for its last LCP (1 = solved, 2 = no progress)
        # and whether ZERO then rejected the solution in its own check
        codes = collections.Counter()
        import glob as _g, re as _re
        for f in _g.glob(os.path.join(D, "zero_cnppath_c1_scale*_raw", "*.json")):
            r = json.load(open(f))
            if r.get("status") == "Numerical":
                err = r.get("stderr_tail", "")
                m = _re.findall(r"PATH termination (-?\d+)", err)
                if not m:
                    codes["no termination code recorded"] += 1
                elif m[-1] == "1":
                    codes["PATH solved the LCP; ZERO's check failed (" +
                          ("invalid payoff relation" if "Invalid payoff relation" in err else "other") + ")"] += 1
                else:
                    codes[f"PATH termination code {m[-1]}"] += 1
        print("Cause of the 'Numerical' runs:", dict(codes))
        big = [r for i, r in Z2.items() if int(i.split("_")[1]) >= 5]
        mk = [r for i, r in Z2.items() if i.startswith("MKP")]
        print(f"Games with >= 5 players: {sum(r['status'] == 'Numerical' for r in big)}/{len(big)} Numerical, {sum(map(found, big))} found; "
              f"multi-constraint games: {sum(r['status'] == 'Numerical' for r in mk)}/{len(mk)} Numerical, {sum(map(found, mk))} found.")

# ------------------------------------------------------------------ solve paths
p = os.path.join(D, "pdo_solve_paths.csv")
if os.path.exists(p):
    sp = list(csv.DictReader(open(p)))
    M = [c for c in sp[0] if c not in ("instance", "n", "m", "status", "time", "iters", "certified", "restricted_solves")]
    tot = {m: sum(int(r[m]) for r in sp) for m in M}
    fb = sum(v for k, v in tot.items() if k not in ("warm", "cold", "inexact_fo"))
    inx = [r for r in sp if int(r["inexact_fo"]) > 0]
    unsolved = [r for r in sp if r["status"] != "NE"]
    print(f"\n## Solve paths ({len(sp)} knapsack instances, {env('pdo_solve_paths').get('time_limit_s')} s)")
    print(f"{sum(tot.values())} restricted solves: {tot['warm']} warm-started Lemke, {tot.get('cold', 0)} Lemke from the identity basis, "
          f"{fb} after the perturbation/exact fallbacks, {tot['inexact_fo']} inexact first-order steps.")
    print(f"Inexact steps occur on {len(inx)} instances ({dict(collections.Counter(r['n'] + 'x' + r['m'] for r in inx))}); "
          f"{sum(r['status'] == 'NE' for r in inx)} of them still end certified. {len(sp) - len(inx)} instances never leave the exact path "
          f"(CnP-70 inexact steps: {sum(int(r['inexact_fo']) for r in sp if r['instance'].startswith('Game'))}).")
    print(f"Unsolved: {len(unsolved)} ({dict(collections.Counter(r['status'] for r in unsolved))}); of these {sum(int(r['inexact_fo']) > 0 for r in unsolved)} took inexact steps.")

# ------------------------------------------------------------------ ablation
p = os.path.join(D, "pdo_ablation.csv")
if os.path.exists(p):
    ab = list(csv.DictReader(open(p)))
    atl = float(env("pdo_ablation").get("time_limit_s") or 120)
    V = list(dict.fromkeys(r["variant"] for r in ab))
    grp = lambda r: "CnP-70" if r["instance"].startswith("Game") else f"{r['n']}x{r['m']}"
    A = collections.defaultdict(list)
    for r in ab:
        A[(grp(r), r["variant"])].append(r)
    print(f"\n## Ablation: PDO with SGM's strategy generation ({atl:.0f} s; solved / sgm / mean iterations)")
    print("| instances | " + " | ".join(V) + " |")
    print("|---|" + "---|" * len(V))
    for g_ in dict.fromkeys(grp(r) for r in ab):
        cells = []
        for v in V:
            rs = A[(g_, v)]
            t = [float(r["time"]) if r["status"] == "NE" else atl for r in rs]
            it = [int(r["iters"]) for r in rs if r["iters"]]
            cells.append(f"{sum(r['status'] == 'NE' for r in rs)}/{len(rs)} / {sgm(t):.3f} / {np.mean(it):.0f}")
        print(f"| {g_} | " + " | ".join(cells) + " |")
    if ms:
        sl = {r["instance"]: r for r in ab if r["variant"] == "sgm_like"}
        hard = [i for i in ms if (float(ms[i]["time"]) if sfound(ms[i]) else TL) >= 1.0]
        print(f"sgm_like on the {len(hard)} instances where m-SGM needs >= 1 s or fails: solved "
              f"{sum(sl[i]['status'] == 'NE' for i in hard)}, max {max(float(sl[i]['time']) for i in hard):.3f} s.")

# ------------------------------------------------------------------ small checks
for name in ("enum", "bigm", "lemke"):
    p = os.path.join(D, f"check_{name}.csv")
    if not os.path.exists(p):
        continue
    rs = list(csv.DictReader(open(p)))
    if name == "enum":
        print("\n## Check: exhaustive-strategy welfare MIP vs decision-diagram model (300 s)")
        for k, x in cls({r["instance"]: r for r in rs}).items():
            N = [int(r["strategies"]) for r in x if r["strategies"]]
            print(f"n={k[0]} m={k[1]}: enumeration proves {sum(r['enum_proven'] == 'True' for r in x)}/{len(x)} "
                  f"(mean {np.mean([float(r['enum_time']) for r in x]):.1f} s, max {max(float(r['enum_time']) for r in x):.1f} s; "
                  f"{min(N)}-{max(N)} strategies); diagram model proves {sum(r['dd_proven'] == 'True' for r in x)}/{len(x)} "
                  f"(mean {np.mean([float(r['dd_time']) for r in x]):.3f} s; {min(int(r['dd_arcs']) for r in x)}-{max(int(r['dd_arcs']) for r in x)} arcs); "
                  f"same optimum on {sum(r['agree'] == 'True' for r in x)}, different on {sum(r['agree'] == 'False' for r in x)}.")
    elif name == "bigm":
        print("\n## Check: per-arc big-M vs one strong-duality constraint (120 s)")
        for k, x in cls({r["instance"]: r for r in rs}).items():
            bt, st = np.mean([float(r["bigm_time"]) for r in x]), np.mean([float(r["sd_time"]) for r in x])
            both = [r for r in x if r["bigm_proven"] == "True" and r["sd_proven"] == "True"]
            print(f"n={k[0]} m={k[1]}: big-M proves {sum(r['bigm_proven'] == 'True' for r in x)}/{len(x)}, mean {bt:.2f} s; strong duality proves "
                  f"{sum(r['sd_proven'] == 'True' for r in x)}/{len(x)}, mean {st:.3f} s; ratio of means {bt / st:.0f}x; same optimum on "
                  f"{sum(abs(float(r['bigm_welfare']) - float(r['sd_welfare'])) < 0.011 for r in both)}/{len(both)}.")
    else:
        ok = [r for r in rs if r["identical"] == "True" and r["compiled"] == "ok" and int(r["compiled_pivots"]) >= 200]
        ra = [float(r["tableau_time"]) / float(r["compiled_time"]) for r in ok]
        print("\n## Check: compiled revised Lemke vs dense tableau on the restricted games of real PDO runs")
        print(f"{len(rs)} calls (N up to {max(int(r['N']) for r in rs)}): identical outcome, pivot count and final basis on "
              f"{sum(r['identical'] == 'True' for r in rs)}. On the {len(ok)} calls with >= 200 pivots the tableau takes "
              f"{np.quantile(ra, 0.1):.1f}-{np.quantile(ra, 0.9):.1f} times as long (10%-90% quantiles; median {np.median(ra):.1f}).")

# ------------------------------------------------------------------ m-SGM size ladder (600 s)
import glob as _gl
lad = sorted(_gl.glob(os.path.join(D, "ladder_msgm_*.csv")), key=lambda f: tuple(int(t) for t in os.path.basename(f)[12:-4].split("_")))
if lad:
    LT = 600.0
    pk = {r["instance"]: r for r in pdo.values()}
    for f in ["scale_pdo_part1_numba.csv"] + [os.path.basename(x) for x in _gl.glob(os.path.join(D, "ladder_pdo_*.csv"))]:
        for r in csv.DictReader(open(os.path.join(D, f))):
            pk[f"KP_{r['n']}_{r['m']}_{r['ins']}"] = r
    print("\n## m-SGM size ladder (same generator, 10 instances per size, 600 s; Cut-and-Play not run)")
    print("| n | m | m-SGM: < 1 s | 1-100 s | 100-600 s | time limit | m-SGM median (s) | PDO solved | PDO median (s) | PDO max (s) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    allr = []
    for f in lad:
        n_, m_ = os.path.basename(f)[12:-4].split("_")
        t, pt = [], []
        for r in csv.DictReader(open(f)):
            key = r["instance"] if r["instance"].startswith("Game") else "_".join(r["instance"].split("_")[:-1])
            p = pk[key]
            t.append(float(r["time"]) if sfound(r, LT) else float("inf"))      # the ladder has its own limit
            pt.append(float(p["time"]) if p["status"] == "NE" and p["certified"] == "True" else float("inf"))
        allr += list(zip(t, pt))
        med = np.median(t)
        print(f"| {n_} | {m_} | {sum(x < 1 for x in t)} | {sum(1 <= x < 100 for x in t)} | {sum(100 <= x < np.inf for x in t)} | "
              f"{sum(x == np.inf for x in t)} | {'> 600' if med == np.inf else f'{med:.1f}'} | {sum(x < np.inf for x in pt)}/{len(pt)} | "
              f"{np.median(pt):.3f} | {max(pt):.3f} |")
    slow = [(min(a, LT), b) for a, b in allr if a >= 100]
    print(f"m-SGM needs >= 100 s or reaches the limit on {len(slow)} of {len(allr)} instances ({sum(a == np.inf for a, _ in allr)} time limits). "
          f"PDO's slowest run on those: {max(b for _, b in slow):.3f} s; ratio m-SGM/PDO at least {min(a / b for a, b in slow):.0f} on each, "
          f"median at least {np.median([a / b for a, b in slow]):.0f}. PDO slowest over all {len(allr)}: {max(b for _, b in allr):.3f} s; "
          f"PDO faster on {sum(b < min(a, LT) for a, b in allr)}.")
