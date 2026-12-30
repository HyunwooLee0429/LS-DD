"""Our implementation of eSGM-WM (code/ipgsolve/esgm.py) against the decision-diagram optimum.

 1. Two-player games with 5 and 7 items: eSGM-WM stops by its own criteria at the welfare optimum.
 2. Game_3_7_2: a documented case where the method's stopping rule, as we read the published
    description, stops below the optimum.  The test checks, by enumeration and independently of the
    search code, that at eSGM's final sample no pure profile outside the sampled game passes the
    candidate condition (3.21), although a certified mixed equilibrium with higher welfare exists that
    uses strategies outside the sample.  If this test ever fails, the implementation's behaviour has
    changed.

Run from the family directory: python3 tests/test_esgm.py"""
import glob, itertools, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import numpy as np
from ipgsolve import load_carvalho
from ipgsolve.dd_game import solve_dd_sd
from ipgsolve.esgm import solve_esgm
from ipgsolve.verify import certify

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "instances", "knapsack_carvalho")


def test_two_player_optimum():
    n = 0
    for c in ("2_5", "2_7"):
        for f in sorted(glob.glob(os.path.join(HERE, f"Game_{c}_*.npy")))[:10]:
            g = load_carvalho(f)
            d = solve_dd_sd(g, time_limit=60)
            r = solve_esgm(g, time_limit=60, welfare=True)
            assert r.status == "NE" and certify(g, r.profile)["ok"], g.name
            assert abs(r.stats["welfare"] - d.stats["welfare_claimed"]) <= 1e-6 * max(1, abs(d.stats["welfare_claimed"])), g.name
            n += 1
    print("eSGM-WM = decision-diagram optimum on", n, "two-player games")


def test_stopping_rule_gap():
    g = load_carvalho(os.path.join(HERE, "Game_3_7_2.npy"))
    for welfare in (True, False):
        r = solve_esgm(g, time_limit=120, welfare=welfare)
        assert r.status == "NE" and certify(g, r.profile)["ok"]
        d = solve_dd_sd(g, time_limit=60)
        cd = certify(g, d.profile)
        assert d.stats["milp_status"] == 0 and cd["ok"]
        assert d.stats["welfare_claimed"] > r.stats["welfare"] + 1.0            # 372.80 against 363.79
    S = [[np.array(s) for s in sp] for sp in r.profile.support]
    keys = [set(tuple(s) for s in sp) for sp in S]
    X = [[np.array(x, float) for x in itertools.product((0, 1), repeat=g.dim(p)) if g.is_feasible(p, np.array(x, float))]
         for p in range(g.n)]
    passing = 0
    for prof in itertools.product(*X):
        if all(tuple(prof[p]) in keys[p] for p in range(g.n)):
            continue
        ok = True
        for p in range(g.n):
            base = g.payoff(p, list(prof))
            for s in S[p]:
                xs = list(prof); xs[p] = s
                if g.payoff(p, xs) > base + 1e-9:
                    ok = False; break
            if not ok:
                break
        passing += ok
    assert passing == 0
    new = sum(tuple(s) not in keys[p] for p in range(g.n) for w, s in zip(d.profile.probs[p], d.profile.support[p]) if w > 1e-9)
    assert new >= 1
    print("Game_3_7_2: eSGM stops at %.2f, optimum %.2f; no candidate profile exists at its final sample; "
          "the optimal equilibrium uses %d unsampled strategies" % (r.stats["welfare"], d.stats["welfare_claimed"], new))


if __name__ == "__main__":
    test_two_player_optimum()
    test_stopping_rule_gap()
