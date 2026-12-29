import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[key]='1'
import argparse, time, json, hashlib, platform
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from gate1_core import Scenario,hv
from capacity import exact_ids
from surrogate import model_optimize
from sage import repair

METHODS=['EFLE','AO-shared','AO-independent','AO-fixed']

def ao(s,B,K,seed,mode):
    # Same initialization, batch size and proposal distribution across controls.
    # Coordinate/block direct search, not a literature-specific AO/SCA implementation.
    rg=np.random.default_rng(seed); d=s.dp; L=s.l; S=2**s.phase_bits
    x=np.c_[np.zeros((K,d)),rg.integers(S,size=(K,L))/S]; y=s.evaluate(x)
    bestx=x.copy(); besty=y.copy(); batch=16; step=0
    while s.evals<B:
        i=(step//2)%K; n=min(batch,B-s.evals); geom=step%2==1
        if geom and mode=='AO-shared':
            # Every trial must reevaluate every deployed state at the new geometry.
            n=min(batch//K,(B-s.evals)//K)
            if n:
                z=np.tile(x,(n,1)); p=np.clip(x[0,:d]+rg.normal(0,.15,(n,d)),-1,1)
                z[:,:d]=np.repeat(p,K,axis=0); f=s.evaluate(z).reshape(n,K,2)
                j=np.argmax([hv(a) for a in f]);
                if hv(f[j])>hv(y): x=z.reshape(n,K,-1)[j].copy(); y=f[j].copy()
                step+=1; continue
        z=np.repeat(x[i:i+1],n,axis=0)
        if geom and mode=='AO-independent': z[:,:d]=np.clip(z[:,:d]+rg.normal(0,.15,(n,d)),-1,1)
        else:
            for j in range(n):
                ids=rg.choice(L,int(rg.choice([1,2,4])),replace=False)
                z[j,d+ids]=(z[j,d+ids]+rg.integers(1,S,len(ids))/S)%1
        f=s.evaluate(z); other=np.delete(y,i,axis=0); scores=[hv(np.vstack([other,a])) for a in f]; j=int(np.argmax(scores))
        if scores[j]>hv(y): x[i]=z[j]; y[i]=f[j]
        step+=1
    return x,y

def task(job):
    tag,c,seed,method=job; s=Scenario(seed,c['channel'],m=c['M'],l_side=c['side'],k=c['U'],q=c['Q'],snr_db=c['snr'],phase_bits=c['bits']); K=c['K']; B=c['pop']*c['batches']; t=time.perf_counter()
    if method=='EFLE':
        x,y,h=model_optimize(s,c['pop'],c['batches'],K,seed+17000,'lineage',16,64); exact=h[-1]['exact_calls']; models=h[-1]['model_calls']
    else: x,y=ao(s,B,K,seed+17000,method); exact=B; models=0
    elapsed=time.perf_counter()-t; assert s.evals==B
    x=repair(x,s.dp,s.phase_bits); yy=s.evaluate(x); assert np.allclose(y,yy,rtol=1e-8,atol=1e-9)
    if method!='AO-independent': assert np.max(np.ptp(x[:,:s.dp],axis=0))<1e-10
    # Mean total antenna travel per switch, uniform ordered distinct states.
    p=s.span*x[:,:s.dp].reshape(len(x),s.m,2); dist=np.linalg.norm(p[:,None]-p[None,:],axis=-1).sum(-1); movement=dist.sum()/max(1,len(x)*(len(x)-1))
    row=dict(case=tag,seed=seed,optimizer_seed=seed+17000,method=method,hv=hv(y),max_rate=y[:,0].max(),max_illum=y[:,1].max(),movement_lambda=movement,seconds=elapsed,charged=B,exact_calls=exact,model_calls=models,states=len(y),**c)
    return row,x,y

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--profile',choices=['smoke','pilot','full','sweep'],default='pilot'); ap.add_argument('--workers',type=int,default=2); ap.add_argument('--out',default='twc_output'); a=ap.parse_args()
    base=dict(M=4,U=3,Q=2,side=8,bits=2,K=4,snr=10,channel='ris_dominant',pop=64,batches=96)
    n={'smoke':1,'pilot':8,'full':24,'sweep':12}[a.profile]; cases={'main':base}
    if a.profile in ['full','sweep']: cases['large']=dict(base,M=8,U=6,Q=4,side=16,bits=3,K=8,pop=128,batches=384)
    if a.profile=='sweep':
        cases.update({f'snr_{v}':dict(base,snr=v) for v in [0,5,15,20]}); cases.update({f'bits_{v}':dict(base,bits=v) for v in [1,3,4]}); cases.update({'users_4':dict(base,U=4),'probes_4':dict(base,Q=4),'mixed':dict(base,channel='mixed'),'direct':dict(base,channel='direct_dominant')})
    root=Path(a.out); root.mkdir(parents=True,exist_ok=True); (root/'fronts').mkdir(exist_ok=True)
    jobs=[(tag,c,610117+i,m) for tag,c in cases.items() for i in range(n) for m in METHODS]
    meta=dict(profile=a.profile,cases=cases,seeds=list(range(610117,610117+n)),methods=METHODS,python=platform.python_version(),numpy=np.__version__,source={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')})
    mp=root/'protocol.json'
    if mp.exists(): assert json.loads(mp.read_text())==meta,'Use a new output directory for changed protocol/source'
    mp.write_text(json.dumps(meta,indent=2)); rows=[]; pending=[]
    for job in jobs:
        tag,c,seed,m=job; f=root/'fronts'/f'{tag}_{seed}_{m}.npz'
        if f.exists():
            with np.load(f,allow_pickle=False) as z: rows.append(json.loads(str(z['row'])))
        else: pending.append(job)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for row,x,y in pool.map(task,pending):
            f=root/'fronts'/f"{row['case']}_{row['seed']}_{row['method']}.npz"; tmp=f.with_suffix('.tmp.npz'); np.savez_compressed(tmp,x=x,y=y,row=json.dumps(row)); tmp.replace(f); rows.append(row); print(len(rows),'/',len(jobs),row['case'],row['seed'],row['method'],round(row['seconds'],2),flush=True)
    df=pd.DataFrame(rows); df.to_csv(root/'per_seed.csv',index=False); summary=[]; rg=np.random.default_rng(20270101)
    for tag,g in df.groupby('case'):
        p=g.pivot(index='seed',columns='method',values='hv');
        for m in METHODS[1:]:
            delta=100*(p.EFLE-p[m])/p[m]; v=delta.to_numpy(); boot=np.median(rg.choice(v,(10000,len(v)),replace=True),axis=1); summary.append(dict(case=tag,baseline=m,n=len(v),median_gain_pct=np.median(v),ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975),wins=int((v>0).sum())))
    pd.DataFrame(summary).to_csv(root/'paired_summary.csv',index=False)
    df.groupby(['case','method'])[['hv','max_rate','max_illum','movement_lambda','seconds','exact_calls','model_calls']].median().to_csv(root/'system_summary.csv')
if __name__=='__main__': main()
