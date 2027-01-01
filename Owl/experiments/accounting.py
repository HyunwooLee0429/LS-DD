"""How runs are labelled by the harnesses and counted in the result tables (experiments/summarize_local.py)."""
import math, os


def sgm_run_status(raw, returncode, tl):
    """Status of one sgm_bench.py call.

    raw         the worker's JSON output, or None if the file is missing or unreadable
    returncode  the worker's exit code, or None if it was killed at the hard limit (time_limit + 60 s)

    NE          equilibrium found within the limit
    over_time   equilibrium found after the limit
    time_limit  no equilibrium and SGM stopped at its limit (SGM tests time() - start > limit, so its
                own clock, and hence the call's wall time, exceeds the limit), or killed at the hard limit
    early_stop  no equilibrium, worker exited normally, before the limit: upstream SGM / m-SGM turn
                exceptions into a 'time limit' return (Compute_NE.py), so this is not a time limit
    crash       worker exited non-zero or left no readable output
    """
    if returncode is None:
        return "time_limit"
    if returncode != 0 or raw is None:
        return "crash"
    if raw["found"]:
        return "NE" if raw["wall"] <= tl else "over_time"
    return "time_limit" if raw["wall"] > tl else "early_stop"


# ------------------------------------------------------------------ counting in the tables
# A run counts as solved only if it reports an equilibrium within the time limit; a PDO run must in
# addition pass our certificate.  Every other run (time limit, crash, early stop, numerical failure,
# over_time, an equilibrium found after the limit) counts at the time limit in the shifted geometric
# mean, whatever its actual stopping time.


def run_time(r):
    """Recorded wall time of a result row; an empty or unparseable time is +inf (never within a limit)."""
    try:
        return float(r["time"])
    except (TypeError, ValueError):
        return math.inf


def pdo_solved(r, tl):
    """PDO (run_bench.py, scale.py): equilibrium found within the limit and certified."""
    return r["status"] == "NE" and r["certified"] == "True" and run_time(r) <= tl


def sgm_found(r, tl):
    """SGM / m-SGM (sgm_bench.py) and the CnP re-implementation (run_bench.py): equilibrium within the limit."""
    return r["status"] == "NE" and run_time(r) <= tl


def zero_found(r, tl):
    """ZERO (zero_bench.py): equilibrium reported within the limit."""
    return r["status"] == "NashEqFound" and run_time(r) <= tl


def counted_time(r, solved, tl):
    """Time entering the shifted geometric mean: the actual time if solved, else the time limit."""
    return run_time(r) if solved else tl


def early_failure(r, tl, solved):
    """Not solved and stopped more than 1 s before the limit: a crash, an early stop, or a worker that
    never ran (recorded as 'time_limit' in four early files, results/local/sgm_msgm_scale2_g*.log)."""
    if solved(r, tl):
        return False
    t = run_time(r)
    return (0.0 if math.isinf(t) else t) < tl - 1.0


def merge_reruns(rows_by_file, tl, solved, report=print):
    """Merge the rows of one run split over several files, by instance.

    rows_by_file: [(path, rows), ...] in reading order.  A later row overrides an earlier one for the
    same instance, except that an early failure (see early_failure) gives way to any other row of the
    same instance (its rerun).  An early failure with no other row is kept, so it counts at the time
    limit instead of vanishing.  Every row that gives way is reported."""
    cand = {}
    for path, rows in rows_by_file:
        for r in rows:
            cand.setdefault(r["instance"], []).append((path, r))
    out = {}
    for inst, lst in cand.items():
        good = [(p, r) for p, r in lst if not early_failure(r, tl, solved)]
        keep_path, keep = good[-1] if good else lst[-1]
        for p, r in lst:
            if good and early_failure(r, tl, solved):
                report(f"Dropped early failure {inst} ({r['status']}, {r['time']} s, {os.path.basename(p)}): "
                       f"superseded by the run in {os.path.basename(keep_path)} ({keep['status']}).")
        out[inst] = keep
    return out
