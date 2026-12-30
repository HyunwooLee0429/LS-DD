# Building ZERO (original C++ Cut-and-Play) for the head-to-head

Tested on macOS 15.5, Apple M4 Pro, Gurobi 12.0.3, Homebrew armadillo 15.2.3, boost 1.90,
coinutils/osi/cgl, CMake 4.3. ZERO commit `1edb652d` from github.com/ds4dm/ZERO.

```bash
git clone https://github.com/ds4dm/ZERO.git ~/src/ZERO
cd ~/src/ZERO && git checkout 1edb652d && git apply /path/to/this/repository/tools/zero/zero.patch
python3 /path/to/this/repository/tools/zero/set_path_license.py .
cp build/include/support/version.h include/support/version.h   # after the first cmake run
```

`zero.patch` does the following:
1. It replaces the conda dependency lookup with a `ZERO_DEPS_PREFIX` (default `/opt/homebrew`). The COIN-OR headers
   are split per package by Homebrew, so symlink them into one `lib/conda/include/coin/`
   (`ln -s /opt/homebrew/opt/{cgl,osi,coinutils,clp}/include/*/coin/* lib/conda/include/coin/`).
2. It adds `gurobi120` to the Gurobi library names.
3. **Bug fix:** `QP_Param::KKT` and `IP_Param::KKT` built the zero block of M as
   `numConstr x numConstr`, although `getB(true)` also contains the bound rows. Armadillo 15 rejects
   the mismatched `join_rows`, so even ZERO's own `examples/IPG.cpp` aborts. The block is now
   `getB(true).n_rows` square, which is what the assertion right after it
   (`M.n_cols == numVars + numConstr + B_bounds.n_rows`) requires.
4. **Bug fix:** `IPG_Player::addCuts` sized an empty cut pool with `LHSClean.size()`. In Armadillo that is
   the element count (rows x columns), not the column count. Whenever the first batch of cuts had
   more than one row, the pool got the wrong width and the run aborted with "insertion into sparse submatrix:
   incompatible matrix dimensions" (e.g. 3x30 vs 3x10). This happened with cut aggressiveness >= 1 on games with
   4+ players. The fix changes it to `LHSClean.n_cols`.
5. **Diagnostic only:** with `ZERO_PATH_DEBUG` set, `PathSolver` prints PATH's termination code to stderr.
   ZERO maps every non-solved PATH outcome to status `Numerical`: there is a missing `break` after
   `MCP_Infeasible`, which we left unchanged so behaviour stays as released. On n >= 5 knapsack games, PATH
   returns `MCP_NoProgress` (2), i.e. it stalls at a stationary point of the Cut-and-Play LCP.
6. The separate script `set_path_license.py` makes PATH read `PATH_LICENSE_STRING` from the environment when it is set. The license string hard-coded in ZERO
   expired on 31 Dec 2025. The PATH binaries (arm64) are `libpath50.silicon.dylib` and
   `liblusol.silicon.dylib` from pages.cs.wisc.edu/~ferris/path/julia, saved as `lib/path/lib/lib{path50,lusol}.dylib`.
   Without a license, PATH runs in its size-limited demo mode.

Then configure and build the driver in this directory:

```bash
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DZERO_GUROBIHINT=/Library/gurobi1203/macos_universal2 -DCXX=ON \
      -DZERO_IPG_DRIVER=/path/to/this/repository/tools/zero/zero_ipg.cpp
make -j8 zero_ipg IPGShell
```

`zero_ipg` reads the text format written by `tools/zero_convert.py`. With `--save-zero prefix`, it also
writes ZERO's native instance (`prefix.json` plus one IP_Param file per player) for use with `IPGShell`.
`experiments/zero_bench.py` runs it on every instance. It certifies ZERO's mean strategies on the
original game: each mean is decomposed into feasible pure strategies, then checked with `verify.certify`.
