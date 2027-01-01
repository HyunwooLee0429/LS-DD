"""From this directory run python3 check.py with NumPy. Does not require Gurobi."""
from pathlib import Path
from fractions import Fraction as F
import json,hashlib,io,math,collections
import numpy as np
if not __debug__:
    raise RuntimeError("Verification requires Python assertions. Disable -O and PYTHONOPTIMIZE.")

def game(group,n,m,i):
    rng=np.random.default_rng([20261230,{'compare':2,'range':3}[group],n,m,i])
    c=rng.integers(-50,50,(n,m)).astype(float)
    Q=np.zeros((n,n,m,m))
    for p in range(n):
        for k in range(n):
            q=rng.integers(-100,100,m)
            if p!=k: Q[p,k]=np.diag(q)
    A=rng.integers(-100,100,(n,1,m)).astype(float)
    b=np.array([[float(int(((1+i%10)/11)*a.sum()))] for a in A])
    fp=io.BytesIO()
    for x in (n,[m]*n,[0]*n,[1]*n,c,Q,A,b,'Knapsack',i,10):
        np.save(fp,np.asarray(x),allow_pickle=False)
    return hashlib.sha256(fp.getvalue()).hexdigest(),c.astype(int).tolist(),Q.astype(int).tolist(),A[:,0].astype(int).tolist(),b[:,0].astype(int).tolist()
def verify(g,S,W,z):
    _,c,Q,A,b=g
    n,m=len(c),len(c[0])
    assert len(S)==n and sum(map(len,S))==len(W)
    means=[]
    it=iter(W)
    for p,T in enumerate(S):
        weights=[F(next(it)) for t in T]
        assert min(weights)>=0 and sum(weights)==1
        for t in T:
            assert len(t)==m and set(t)<={0,1} and sum(int(x)*y for x,y in zip(t,A[p]))<=b[p]
        means.append([sum(w*int(t[j]) for w,t in zip(weights,T)) for j in range(m)])
    total=F(0)
    for p in range(n):
        r=[F(c[p][j])+sum(means[k][j]*Q[p][k][j][j] for k in range(n)) for j in range(m)]
        scale=math.lcm(*(v.denominator for v in r))
        dp={0:0}
        for a,v in zip(A[p],r):
            value=int(v*scale)
            for x,y in list(dp.items()):
                dp[x+a]=max(dp.get(x+a,y+value),y+value)
        best=F(max(y for x,y in dp.items() if x<=b[p]),scale)
        assert best==sum(x*y for x,y in zip(means[p],r))
        total+=best
    assert total==z
games={}
counts=collections.Counter()
pairs=collections.defaultdict(dict)
for i,j in enumerate(map(json.loads,open('arc/plan.jsonl'))):
    group,n,m,k,a,t=j
    if group not in ('compare','range') or a=='zero': continue
    d=json.load(open(f'runs/{i}.json'))
    key=tuple(j[:4])
    if key not in games: games[key]=game(*key)
    g=games[key]
    assert d['job']==j and g[0]==d['sha256'] and d['threads']==1 and d['gurobi']==[12,0,3],i
    if group=='compare':
        if a=='full': ok=d['status']=='NE' and d['elapsed']<=t and d['check']['ok'] and d['check']['max_regret']<=1e-6
        else:
            r=d['baseline']
            ok=r['status']=='NE' and float(r['time'])<=t and r['certified']=='True' and float(r['max_regret'])<=1e-6
        assert ok==d['accepted']
        counts[n,m,a]+=int(ok)
    else:
        assert d['accepted']
        s=Path(f'replay/{i}.json')
        if s.exists():
            u=json.load(s.open())
            assert u['sha256']==g[0] and u['job']==j
            W,z=u['weights'],F(u['exact'])
        elif d.get('exact'): W,z=d['rational'],F(d['exact'])
        else:
            print('Unmatched',i,j)
            continue
        verify(g,d['support'],W,z)
        assert abs(float(z)-d['objective'])<=1e-5
        if d['status']==2: assert abs(float(z)-d['bound'])<=1e-5
        pairs[key][a]=z
assert len(games)==550 and len(set(v[0] for v in games.values()))==550
print('Certified within 600 seconds')
for n,m in sorted(set(k[:2] for k in counts)):print(n,m,{a:counts[n,m,a] for a in ['full','msgm','sgm']})
print('Verified profiles',sum(map(len,pairs.values())))
for n,m in [(2,20),(3,10),(3,20)]:
    D=[v for k,v in pairs.items() if k[1:3]==(n,m) and len(v)==2]
    print(n,m,'complete pairs',len(D),'distinct',sum(d['SW']!=d['minSW'] for d in D))
