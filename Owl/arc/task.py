"""One record per run. All inputs to a paired comparison share the same seed."""
import os,sys,time,json,csv,platform,hashlib,subprocess
from pathlib import Path
sys.path[:0]=['code','experiments','arc/research']
import numpy as np, gurobipy as gp
from ipgsolve import solve_pdo,load_carvalho,knapsack_game
from ipgsolve.verify import certify
from ipgsolve.lemke_nb import warmup
from independent import read,replay
from endpoints import check
from plan import jobs

def gamefile(job,d):
    group,n,m,i,arm,tl=job
    seed=[20261230,['scale','ablate','compare','range','form','pilot'].index(group),n,m,i]
    g=knapsack_game(n,m,1+i%10,10,seed)
    path=d/f'Game_{n}_{m}_{i}.npy'
    with path.open('wb') as fp:
        for x in (n,[m]*n,[0]*n,[1]*n,g.c,g.Q,g.A,g.b,'Knapsack',i,10):
            np.save(fp,np.asarray(x),allow_pickle=False)
    return path

def execute(job,d):
    group,n,m,i,arm,tl=job
    path=gamefile(job,d)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    r=dict(job=job,sha256=digest,host=platform.node(),python=sys.version,
           gurobi=gp.gurobi.version(),numpy=np.__version__,threads=1,
           slurm=os.getenv('SLURM_JOB_ID'),accepted=False)
    if arm in ('msgm','sgm'):
        os.environ["IPG_CONCURRENCY"]=os.getenv("SLURM_ARRAY_TASK_COUNT","1")
        os.environ['SGM_DIR']=str(Path('arc/vendor').resolve())
        cmd=['sgm_bench.py',arm]
        out=d/'baseline.csv'
        subprocess.run([sys.executable,'experiments/'+cmd[0],str(out),*cmd[1:],str(tl),str(path)],check=True)
        with out.open() as f: row,=csv.DictReader(f)
        if row['status']=='crash':raise RuntimeError('baseline crashed')
        return dict(r,baseline=row,status=row['status'],accepted=row['certified']=='True' and float(row['time'])<=tl and row['status'] in ('NE','NashEqFound'))
    g=load_carvalho(str(path))
    warmup()
    t=time.perf_counter()
    a=solve_pdo(g,time_limit=tl if arm=="full" else min(tl,300))
    if arm=="full":
        r.update(status=a.status,elapsed=a.time,stats=a.stats,iterations=a.iters)
        if a.profile is not None:
            r.update(check(g,a.profile))
            r['accepted']=a.status=='NE' and a.time<=tl and r['check']['ok']
        return r
    start=a.profile if a.status=='NE' and certify(g,a.profile)['ok'] else None
    r['init_s']=time.perf_counter()-t
    if start is not None:r['start_welfare']=sum(g.expected_payoff(p,start) for p in range(n))
    if arm in ('SW','minSW'):
        from ipgsolve.dd_game import solve_dd_sd
        b=solve_dd_sd(g,time_limit=tl,objective=arm,reduce=True,pi_bounds=True,start=start)
        r.update(status=b.stats['solver_status'],bound=b.stats['bound'],objective=b.stats['welfare_claimed'],stats=b.stats)
        prof=b.profile
    r['elapsed']=time.perf_counter()-t
    if prof is not None:
        r.update(check(g,prof))
        sign=1 if arm=='SW' else -1
        vals=[sign*r['welfare'],sign*r.get('start_welfare',r['welfare'])]
        r['accepted']=bool(r['status'] in (2,9) and r['check']['ok'] and abs(r['welfare']-r['objective'])<=1e-5 and r['bound'] is not None and np.isfinite(r['bound']) and sign*r['bound']+1e-5>=max(vals) and (r['status']!=2 or abs(r['welfare']-r['bound'])<=1e-5))
        try:
            ties=[]
            _,_,w,prob=replay(read(path,n,m),r,ties)
            r.update(exact=str(w),rational=prob,ties=ties)
        except Exception as e:r['exact_error']=str(e)
    return r

def run(job,d):
    d.mkdir(exist_ok=True,parents=True)
    r=execute(job,d)
    tmp=d/'tmp.json'
    tmp.write_text(json.dumps(r,default=lambda v:v.tolist(),allow_nan=False))
    tmp.replace(d/'result.json')
    print(job,r['status'],r['accepted'],flush=True)
    return r
if __name__=='__main__':
    row = int(sys.argv[1])
    plan = Path('arc/plan.jsonl').read_text().splitlines()
    if not 0 <= row < len(plan):
        sys.exit("Invalid plan row")
    job = json.loads(plan[row])
    if list(jobs[row]) != job or job[0] not in ('compare', 'range') or job[4] == 'zero':
        sys.exit("Unrecognized row or outside the Owl paper sample")
    target = Path(sys.argv[2])
    target.mkdir(parents=True, exist_ok=False)
    run(job, target)
