"""Fast checks of the experiment harness (no solver runs).  Run from the family directory:
    python3 -m pytest tests/test_harness.py"""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
import envinfo


def _git(root, *args):
    subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "core.autocrlf=false",
                    *args], check=True, capture_output=True)


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_code_state_ignores_results_and_sees_untracked(tmp_path):
    root = tmp_path / "mixed-nash-IPG"
    for f in ("code/m.py", "experiments/e.py", "tools/t.py", "tests/x.py", "results/local/r.csv"):
        _write(root / f, "1\n")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "core.autocrlf", "false")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    clean = envinfo.code_state(str(root))
    assert clean == dict(git_dirty=False, git_untracked=[], git_diff_sha256="")

    # results are not code: modified or new result files leave the code clean
    _write(root / "results/local/r.csv", "2\n")
    _write(root / "results/local/new.csv", "3\n")
    assert envinfo.code_state(str(root)) == clean

    # an untracked file in a code directory makes the tree dirty and is listed
    _write(root / "experiments/new_harness.py", "print(1)\n")
    s = envinfo.code_state(str(root))
    assert s["git_dirty"] and s["git_untracked"] == ["experiments/new_harness.py"] and len(s["git_diff_sha256"]) == 16
    _write(root / "experiments/new_harness.py", "print(2)\n")
    assert envinfo.code_state(str(root))["git_diff_sha256"] != s["git_diff_sha256"]   # its contents enter the hash
    (root / "experiments/new_harness.py").unlink()

    # a tracked modification, staged or not, is dirty; the hash identifies the change
    _write(root / "code/m.py", "2\n")
    a = envinfo.code_state(str(root))
    assert a["git_dirty"] and a["git_untracked"] == []
    _git(tmp_path, "add", "mixed-nash-IPG/code/m.py")
    assert envinfo.code_state(str(root)) == a
    _write(root / "code/m.py", "3\n")
    assert envinfo.code_state(str(root))["git_diff_sha256"] != a["git_diff_sha256"]


# ------------------------------------------------------------------ baseline harnesses: labels, stale output
from accounting import sgm_run_status

PY = sys.executable
ROOT = os.path.join(HERE, "..")
INST = os.path.join(ROOT, "instances", "cnp70", "Game_2_20_0.npy")


def test_sgm_run_status():
    assert sgm_run_status(None, None, 300) == "time_limit"                         # hard kill
    assert sgm_run_status(None, 1, 300) == "crash"                                 # worker failed
    assert sgm_run_status(None, 0, 300) == "crash"                                 # exit 0 but no output
    assert sgm_run_status(dict(found=True, wall=5.0), 1, 300) == "crash"
    assert sgm_run_status(dict(found=True, wall=5.0), 0, 300) == "NE"
    assert sgm_run_status(dict(found=True, wall=301.0), 0, 300) == "over_time"
    assert sgm_run_status(dict(found=False, wall=300.5), 0, 300) == "time_limit"
    assert sgm_run_status(dict(found=False, wall=0.05), 0, 300) == "early_stop"    # upstream swallowed an exception


def _read_rows(path):
    import csv
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def test_sgm_bench_crash_is_not_read_from_stale_output(tmp_path):
    """A worker that cannot start (SGM_DIR without SGM) must give 'crash', even if an earlier run left a
    successful raw file for the same instance."""
    out = tmp_path / "sgm.csv"
    raw = tmp_path / "sgm_raw"
    raw.mkdir()
    (raw / "Game_2_20_0.json").write_text('{"found": true, "wall": 0.01, "ne": [1, 1], "S": [[[0]], [[0]]], '
                                          '"profits": [0, 0], "iterations": 1, "backtracks": 0, "sgm_cpu_time": 0.01}')
    env = dict(os.environ, SGM_DIR=str(tmp_path / "no_sgm_here"))
    cp = subprocess.run([PY, os.path.join(ROOT, "experiments", "sgm_bench.py"), str(out), "msgm", "300", INST],
                        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert cp.returncode == 0, cp.stderr
    (row,) = _read_rows(out)
    assert row["status"] == "crash" and row["returncode"] not in ("0", "killed") and row["certified"] == ""
    assert not (raw / "Game_2_20_0.json").exists() and (raw / "Game_2_20_0.stderr.txt").exists()


def test_zero_bench_crash_is_recorded(tmp_path):
    """A ZERO binary that fails (here: the Python interpreter given ZERO's arguments) gives 'crash' with its
    return code, and replaces any raw output left by an earlier run."""
    out = tmp_path / "zero.csv"
    raw = tmp_path / "zero_raw"
    raw.mkdir()
    (raw / "Game_2_20_0.json").write_text('{"status": "NashEqFound", "wall": 0.01, "x": [[0], [0]]}')
    env = dict(os.environ, ZERO_IPG=PY)
    cp = subprocess.run([PY, os.path.join(ROOT, "experiments", "zero_bench.py"), str(out), "path", "feas", "300", INST],
                        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert cp.returncode == 0, cp.stderr
    (row,) = _read_rows(out)
    assert row["status"] == "crash" and row["returncode"] not in ("", "0") and row["certified"] == ""
    import json
    assert json.load(open(raw / "Game_2_20_0.json"))["status"] == "crash"


# ------------------------------------------------------------------ summarizer counting (synthetic results)
import csv, math
from accounting import pdo_solved, sgm_found, zero_found, counted_time

PDO_COLS = ["instance", "n", "m", "status", "time", "iters", "certified", "max_regret", "support", "welfare"]
SGM_COLS = ["instance", "n", "m", "status", "time", "sgm_cpu_time", "iters", "backtracks", "certified", "max_regret",
            "welfare", "support", "returncode"]
SCALE_COLS = ["family", "n", "m", "r", "ins", "status", "time", "iters", "certified", "max_regret", "support", "sample"]
CLASSES = [(3, 10), (2, 20), (3, 20), (2, 40), (3, 40), (2, 80), (2, 100)]


def _csv(path, cols, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows(rows)


def _sgm10(ts):
    return math.exp(sum(math.log(t + 10) for t in ts) / len(ts)) - 10


def _pdo(inst, status="NE", time=1.0, certified="True", support="[1, 1]"):
    n, m = (int(x) for x in inst.split("_")[1:3])
    return dict(instance=inst, n=n, m=m, status=status, time=time, iters=3, certified=certified, support=support)


def _sgmrow(inst, status="NE", time=1.0, certified="True", m=None):
    n, mm = (int(x) for x in inst.split("_")[1:3])
    return dict(instance=inst, n=n, m=m or mm, status=status, time=time, certified=certified)


def _summarize(tmp_path):
    cp = subprocess.run([PY, os.path.join(ROOT, "experiments", "summarize_local.py")], cwd=tmp_path,
                        env=dict(os.environ, PYTHONIOENCODING="utf-8"),
                        capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert cp.returncode == 0, cp.stderr
    return cp.stdout


def _row(out, header, prefix):
    """Cells of the first table row starting with `prefix` after the line starting with `header`."""
    lines = out.splitlines()
    i = next(j for j, l in enumerate(lines) if l.startswith(header))
    line = next(l for l in lines[i:] if l.startswith(prefix))
    return [c.strip() for c in line.strip("|").split("|")]


def test_counting_rules():
    ok = dict(status="NE", time="12.5", certified="True")
    assert pdo_solved(ok, 300) and not pdo_solved(dict(ok, time="300.5"), 300)
    assert not pdo_solved(dict(ok, certified="False"), 300) and not pdo_solved(dict(ok, time=""), 300)
    assert sgm_found(dict(ok, certified="False"), 300) and not sgm_found(dict(ok, time="301"), 300)
    assert zero_found(dict(status="NashEqFound", time="5"), 300) and not zero_found(dict(status="NashEqFound", time="301"), 300)
    assert counted_time(ok, True, 300) == 12.5 and counted_time(dict(ok, time="0.02"), False, 300) == 300


def _fixture(root):
    """Synthetic results/local with one PDO equilibrium after the limit and one uncertified in each table."""
    D = root / "results" / "local"
    pdo = [_pdo(f"Game_{n}_{m}_0") for n, m in CLASSES]
    pdo[0]["certified"] = "False"                 # 3x10: uncertified
    pdo[1]["time"] = 305.0                        # 2x20: certified, but after the 300 s limit
    _csv(D / "pdo_cnp70.csv", PDO_COLS, pdo)
    _csv(D / "sgm_msgm_cnp70.csv", SGM_COLS, [_sgmrow("Game_2_20_0", time=400.0),            # NE after the limit
                                              _sgmrow("Game_3_10_0", status="time_limit", time=300.5)])
    _csv(D / "sgm_sgm_cnp70.csv", SGM_COLS, [_sgmrow("Game_2_20_0", status="time_limit", time=300.4)])
    _csv(D / "scale_pdo_part1_numba.csv", SCALE_COLS,
         [dict(family="kp", n=2, m=200, r=1, ins=1, status="NE", time=305.0, iters=4, certified="True"),
          dict(family="kp", n=2, m=200, r=1, ins=2, status="NE", time=10.0, iters=4, certified="True")])
    _csv(D / "pdo_lotsizing.csv", PDO_COLS, [_pdo("Game_2_10_0", time=305.0) | dict(m=41),
                                             _pdo("Game_2_10_1", time=1.0) | dict(m=41)])
    for f in ("sgm_msgm_lotsizing.csv", "sgm_sgm_lotsizing.csv"):
        _csv(D / f, SGM_COLS, [_sgmrow("Game_2_10_0", m=41), _sgmrow("Game_2_10_1", m=41)])
    return D


def test_summarizer_counts_late_pdo_equilibria_as_unsolved(tmp_path):
    _fixture(tmp_path)
    out = _summarize(tmp_path)
    t1 = "## Table 1L"
    assert _row(out, t1, "| 3 | 10 |")[2:5] == ["300.0000", "300.000", "0/1"]      # uncertified
    assert _row(out, t1, "| 2 | 20 |")[2:5] == ["300.0000", "300.000", "0/1"]      # certified after the limit
    assert _row(out, t1, "| 3 | 20 |")[2:5] == ["1.0000", "1.000", "1/1"]
    t1s = "## Table 1S"
    assert _row(out, t1s, "| 2 | 20 |")[2:5] == ["300.0000", "0/1 (0) / 300.00", "0/1 (0) / 300.00"]
    t2 = "## Table 2L"
    assert _row(out, t2, "| kp | 2 | 200 |")[4:7] == ["1/2", f"{_sgm10([10.0, 300.0]):.2f}", "10.0"]
    t3 = "## Table 3L"
    assert _row(out, t3, "| 2 | 10 |")[3] == f"1/2 / {_sgm10([300.0, 1.0]):.3f} (300.00)"


def test_summarizer_counts_sgm_crashes_and_drops_only_superseded_ones(tmp_path):
    D = _fixture(tmp_path)
    _csv(D / "sgm_msgm_cnp70.csv", SGM_COLS, [
        _sgmrow("Game_2_20_0", time=400.0),
        _sgmrow("Game_3_10_0", status="time_limit", time=300.5),
        _sgmrow("Game_3_20_0", status="time_limit", time=0.05),     # worker never ran (incident) ...
        _sgmrow("Game_2_40_0", status="crash", time=2.0),           # crash, no rerun
        _sgmrow("Game_3_40_0", status="early_stop", time=0.3),      # SGM swallowed an exception, no rerun
        _sgmrow("Game_2_80_0", status="time_limit", time=0.04)])    # old label for a crash, no rerun
    _csv(D / "sgm_msgm_cnp70_rest.csv", SGM_COLS, [_sgmrow("Game_3_20_0", time=2.0)])   # ... and its rerun
    out = _summarize(tmp_path)
    t1s = "## Table 1S"
    assert _row(out, t1s, "| 3 | 20 |")[3] == "1/1 (1) / 2.00"                 # the rerun replaces the incident row
    for k in ("| 2 | 40 |", "| 3 | 40 |", "| 2 | 80 |"):
        assert _row(out, t1s, k)[3] == "0/1 (0) / 300.00", k                   # counted at the limit, not dropped
    dropped = [l for l in out.splitlines() if l.startswith("Dropped early failure")]
    assert len(dropped) == 1 and "Game_3_20_0" in dropped[0] and "sgm_msgm_cnp70_rest.csv" in dropped[0]


def test_merge_reruns_keeps_order_and_last_valid_row():
    from accounting import merge_reruns
    a = [dict(instance="x", status="NE", time="5"), dict(instance="y", status="crash", time="1")]
    b = [dict(instance="x", status="crash", time="0.1"), dict(instance="y", status="time_limit", time="300.2")]
    msgs = []
    m = merge_reruns([("a.csv", a), ("b.csv", b)], 300.0, sgm_found, report=msgs.append)
    assert list(m) == ["x", "y"] and m["x"]["status"] == "NE" and m["y"]["status"] == "time_limit" and len(msgs) == 2
    m = merge_reruns([("a.csv", [dict(instance="z", status="crash", time="1")])], 300.0, sgm_found, report=msgs.append)
    assert m["z"]["status"] == "crash" and len(msgs) == 2
