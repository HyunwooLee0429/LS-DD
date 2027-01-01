"""Fixed paired design. Each (cohort,n,m,index) specifies one game."""
import json, random
from pathlib import Path
sizes = [(2,200),(2,400),(2,500),(2,1000),(2,2000),(3,100),(3,200),(3,300),
         (3,500),(3,1000),(5,50),(5,100),(5,200),(5,400),(10,50),(10,100),
         (20,50),(30,30),(50,20),(3,50)]
def study():
    for n,m in sizes:
        for i in range(100):
            yield ('scale',n,m,i,'full',300)
    for n,m in [(2,200),(3,100),(5,50),(10,50),(10,100)]:
        for i in range(100):
            for method in ['cold','warm','active','full','sgm_like']:
                yield ('ablate',n,m,i,method,300)
    for n,m in [(2,20),(2,40),(2,80),(3,20),(3,40)]:
        for i in range(50):
            for method in ['full','msgm','sgm','zero']:
                yield ('compare',n,m,i,method,600)
    for n,m in [(3,10),(2,20),(3,20)]:
        for i in range(100):
            for method in ['SW','minSW']:
                yield ('range',n,m,i,method,1800)
    for i in range(200):
        for method in ['control','cuts','fork']:
            yield ('form',3,20,i,method,1800)
    for i in (1,4,5,7,8,9):
        for arm in ('control','screen','cuts','fork','priority'):
            for seed in (0,1):
                yield ('hard',3,20,i,arm+str(seed),7200)
jobs=list(study())
assert len(set(jobs))==len(jobs)==6760
random.Random(20261230).shuffle(jobs)
if __name__=='__main__':
    Path('arc/plan.jsonl').write_text(''.join(json.dumps(j)+'\n' for j in jobs))
