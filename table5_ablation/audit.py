"""Check profiles and bounds, compare with both original Table 5 columns."""
import csv, json, sys, hashlib
from pathlib import Path
from statistics import mean,median
here = Path(__file__).resolve().parent
root = Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root/'experiments'))
from check_endpoints import read, replay, require

def load(filename):
    with (root/'results'/filename).open() as f:
        return {r['instance']:r for r in csv.DictReader(f)}

def write(name, rows):
    with (here/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

old = {k:load('local/sd_'+v+'_welfare.csv') for k,v in [('neither','exact'),('both','reduced')]}
ref = load('endpoints/paired.csv')
summary, rows, proofs = [], [], {}
for cls in ['3_10','2_20','3_20']:
    n,m=map(int,cls.split('_'))
    for mode in ['neither','reductions','start','both']:
        group=[]
        for i in range(10):
            name=f'Game_{cls}_{i}'
            target=float(ref[name]['max_welfare'])
            if mode in old:
                d=old[mode][name]
                t=float(d['time'])
                valid=d['certified']=='True'
                val,bound,reg=[float(d[k]) if d[k] else None for k in ['welfare','bound','max_regret']]
            else:
                d=json.loads((here/'raw'/f'{name}_{mode}.json').read_text())
                src=root/f'instances/cnp70/{name}.npy'
                require(d['instance']==name and d['mode']==mode and d['sha256']==hashlib.sha256(src.read_bytes()).hexdigest(),name)
                require(d['started']==(mode=='start') and d['arcs']==json.loads(old['neither' if mode=='start' else 'both'][name]['arcs']),name+' switches')
                if mode=='start':
                    require(d['start_check']['ok'],name+' seed')
                t=d['seconds']
                valid=d.get('check',{}).get('ok',False)
                val,bound,reg=d.get('welfare'),d['bound'],None
                if val is not None:
                    require(valid and abs(val-d['welfare_claimed'])<=1e-5,name+' incumbent')
                    val,reg,exact,w=replay(read(src,n,m),d)
                    proofs[name+'_'+mode]=dict(welfare=str(exact),probabilities=w)
                    require(val<=target+1e-5 and bound>=target-1e-5,name+' reference optimal value')
                    if d['status']=='NE':
                        require(abs(val-bound)<=1e-5,name+' gap')
            group.append(dict(instance=name,mode=mode,status=d['status'],seconds=t,verified=valid,
                              welfare=val,upper_bound=bound,regret=reg,reference=target))
        rows.extend(group)
        times=[r['seconds'] for r in group]
        summary.append(dict(game_class=cls,mode=mode,proven=sum(r['verified'] and r['status']=='NE' for r in group),
            verified=sum(r['verified'] for r in group),mean_s=round(mean(times),4),median_s=round(median(times),4),
            at_reference=sum(r['verified'] and abs(r['welfare']-r['reference']) < (0.0051 if mode in old else 1e-5) for r in group)))
write('results.csv',rows)
write('summary.csv',summary)
(here/'rational.json').write_text(json.dumps(proofs,indent=2)+'\n')
print('Exact witnesses',len(proofs))
