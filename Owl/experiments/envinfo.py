"""Environment metadata written beside every results file (`<out>.env.json`),
so each number can be traced to machine, solver version, threads and budget."""
import datetime, hashlib, json, os, platform, subprocess, sys

# Directories (relative to the repository root) whose contents determine what a run computes.  results/ is
# left out on purpose: a run that rewrites results must not make its own code look modified.
CODE_DIRS = ("code", "experiments", "tools", "tests")


def _sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def _git_bytes(root, *args):
    try:
        cp = subprocess.run(["git", "-C", root, *args], capture_output=True, timeout=30)
        return cp.stdout if cp.returncode == 0 else None
    except Exception:
        return None


def code_state(root):
    """State of the code directories of `root` (a directory inside a git checkout) relative to HEAD.

    git_dirty         tracked changes (staged or not) or untracked files in CODE_DIRS
    git_untracked     untracked, not ignored files in CODE_DIRS (paths relative to root)
    git_diff_sha256   first 16 hex digits of sha256 over `git diff HEAD --binary -- CODE_DIRS`, followed by
                      the path and bytes of each untracked file; "" when the code is clean.  Two runs with
                      the same commit and the same hash ran the same code."""
    diff = _git_bytes(root, "diff", "HEAD", "--binary", "--", *CODE_DIRS)
    others = _git_bytes(root, "ls-files", "--others", "--exclude-standard", "-z", "--", *CODE_DIRS)
    if diff is None or others is None:
        return dict(git_dirty=None, git_untracked=None, git_diff_sha256=None)
    untracked = sorted(f for f in others.decode().split("\0") if f)
    h = hashlib.sha256(diff)
    for f in untracked:
        h.update(b"\0untracked\0" + f.encode() + b"\0")
        try:
            with open(os.path.join(root, f), "rb") as fh:
                h.update(fh.read())
        except OSError:
            h.update(b"<unreadable>")
    dirty = bool(diff) or bool(untracked)
    return dict(git_dirty=dirty, git_untracked=untracked, git_diff_sha256=h.hexdigest()[:16] if dirty else "")


def collect(time_limit=None, threads=1, **extra):
    import gurobipy as gp
    cpu = _sh(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor()
    mem = _sh(["sysctl", "-n", "hw.memsize"])
    here = os.path.dirname(os.path.abspath(__file__))
    return dict(
        machine=f"{cpu}, {_sh(['sysctl', '-n', 'hw.ncpu']) or os.cpu_count()} cores, "
                f"{int(mem) // 2**30 if mem else '?'} GB",
        os=f"{platform.system()} {platform.mac_ver()[0] or platform.release()}",
        python=sys.version.split()[0],
        gurobi=".".join(map(str, gp.gurobi.version())),
        license="unverified (see compute-node probe)",
        threads_per_solve=threads,
        time_limit_s=time_limit,
        concurrent_jobs=int(os.environ.get("IPG_CONCURRENCY", "1")),
        git_commit=_sh(["git", "-C", here, "rev-parse", "--short", "HEAD"]),
        **code_state(os.path.join(here, "..")),
        command=" ".join(sys.argv),
        started=datetime.datetime.now().isoformat(timespec="seconds"),
        source="ARC" if os.getenv("SLURM_JOB_ID") else "local",
        **extra)


def write(out_path, **kw):
    info = collect(**kw)
    with open(out_path + ".env.json", "w") as fh:
        json.dump(info, fh, indent=1)
    return info


def finish(out_path):
    p = out_path + ".env.json"
    info = json.load(open(p))
    info["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    json.dump(info, open(p, "w"), indent=1)
