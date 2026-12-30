# Running the original SGM / m-SGM (Carvalho, Lodi, Pedroso, EJOR 2022)

Source: github.com/mxmmargarida/IPG at commit 691b659 (MIT licence; see `instances/LICENSE_carvalho_IPG`).

```bash
git clone https://github.com/mxmmargarida/IPG.git ~/src/IPG
cd ~/src/IPG && git checkout 691b659 && git apply /path/to/this/repository/tools/sgm/sgm.patch
```

`sgm.patch` changes only the harness, not the algorithm:
1. `Threads` 2 -> 1 in the models used by the NE path (`Compute_NE.py`, `Initial_str.py`), matching our one-thread protocol.
2. The hard-coded 3600 s limit becomes `SGM_TIME_LIMIT` (environment variable).
3. Compatibility with gurobipy >= 10: the best-response model used the removed three-argument
   `addConstr(lhs, sense, rhs)`; it now calls `addLConstr(lhs, sense, rhs)`, which has the same meaning.

`experiments/sgm_bench.py` runs `sgm_worker.py` in a fresh process per instance, with `max_iter = 1e9`
(the published run files use 50), and kills it at the time limit + 60 s. SGM checks its limit only between
iterations. The reported `time` is the wall time of the whole call, including SGM's initial strategies.
SGM's own timer (`sgm_cpu_time`) starts after them. Every equilibrium is certified with `verify.certify`.
SGM's best-response MIPs use Gurobi's default relative gap (1e-4), so "found" and "certified at 1e-6" are
reported separately, as for ZERO.
