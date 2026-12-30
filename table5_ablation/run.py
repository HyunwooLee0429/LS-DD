"""Run against an extracted solver revision 95a01e0. See README.md."""
from pathlib import Path
import json, hashlib, sys, platform, time
from multiprocessing import Pool
import gurobipy as gp
import numpy as np
root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root/'code'))
from ipgsolve import load_carvalho, solve_pdo
from ipgsolve.dd_game import solve_dd_sd
from ipgsolve.verify import certify
out = Path(__file__).resolve().parent/'raw'

def run(job):
    name, mode = job
    file = out/f'{name}_{mode}.json'
    if file.exists():
        return
    src = root/f'instances/cnp70/{name}.npy'
    g = load_carvalho(str(src))
    red = mode == 'reductions'
    t = time.perf_counter()
    start = None if red else solve_pdo(g,time_limit=300).profile
    init = 0 if red else time.perf_counter()-t
    r = solve_dd_sd(g,time_limit=max(1.,300-init),threads=1,reduce=red,pi_bounds=red,start=start)
    elapsed = r.time if red else time.perf_counter()-t
    row = dict(instance=name,mode=mode,seconds=elapsed,init=init,status=r.status,
               sha256=hashlib.sha256(src.read_bytes()).hexdigest(),**r.stats)
    if r.profile is not None:
        xs = r.profile.means()
        row.update(welfare=sum(g.payoff(p,xs) for p in range(g.n)),check=certify(g,r.profile),
                   support=r.profile.support,probs=r.profile.probs)
    if start is not None:
        row.update(start_welfare=sum(g.payoff(p,start.means()) for p in range(g.n)),start_check=certify(g,start))
    tmp = file.with_suffix('.tmp')
    tmp.write_text(json.dumps(row,default=lambda z:z.tolist(),allow_nan=False)+'\n')
    tmp.replace(file)
    print(name,mode,r.status,round(elapsed,3),row.get('check',{}).get('ok'),flush=True)

if __name__ == '__main__':
    out.mkdir(exist_ok=True)
    env=dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,gurobi=gp.gurobi.version(),
             revision='95a01e070888e221bede9ca3e81f5ef34384434a',threads=1,workers=6,limit=300)
    (out/'environment.json').write_text(json.dumps(env,indent=2)+'\n')
    jobs=[(f'Game_{c}_{i}',m) for c in ['3_20','2_20','3_10'] for i in range(10) for m in ['start','reductions']]
    with Pool(6) as pool:
        pool.map(run,jobs,chunksize=1)
