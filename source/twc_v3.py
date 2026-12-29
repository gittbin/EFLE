"""Final controlled study. SR is an adaptation, not a reproduction of Wu/Zhang."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
import argparse, json, time, hashlib, platform
from pathlib import Path
import numpy as np
import pandas as pd
import twc_v2 as v2
from gate1_core import hv
from gate2_core import full
from capacity import exact, update_pool
from surrogate import model_optimize

# Successive refinement: exhaustive discrete levels of one element, exact
# contextual codebook HV acceptance. Same geometry moves as lineage engine.
def sr_step(s,p,v,y,K,n,pop,r):
    S=2**s.phase_bits
    while n:
        a,ay=exact(v,y,K); i=int(r.integers(len(a))); j=int(r.integers(s.l)); z=np.repeat(a[i:i+1],min(n,S-1),axis=0)
        levels=(int(round(a[i,j]*S))+r.permutation(np.arange(1,S))[:len(z)])%S
        z[:,j]=levels/S
        f=s.evaluate(full(s,p,z)); v,y=update_pool(v,y,z,f,pop,K); n-=len(z)
    return v,y,0

def task(case,c,seed,method):
    s=v2.scenario(c,seed); start=time.perf_counter(); B=c['pop']*c['batches']; trace=[]
    if method=='EFLE-original':
        x,y,h=model_optimize(s,c['pop'],c['batches'],c['K'],seed+17000,'lineage',16,64,trace_sink=trace); models=h[-1]['model_calls']
    else:
        old=v2.gradient_step
        try:
            if method=='SR-shared': v2.gradient_step=sr_step
            x,y,models,trace=v2.engine(s,c,seed+17000,'jacobian-shared' if method=='SR-shared' else method)
        finally: v2.gradient_step=old
    elapsed=time.perf_counter()-start
    assert s.evals==B and models*16<=B
    assert np.allclose(s.evaluate(x),y,rtol=1e-7,atol=1e-8)
    assert len(y)<=c['K']
    if method!='lineage-independent': assert np.max(np.ptp(x[:,:s.dp],axis=0))<1e-10
    trace=np.asarray(trace,float).reshape(-1,3)
    trace=np.vstack([trace,[B,elapsed,hv(y)]])
    assert np.all(np.diff(trace[:,1])>=0)
    row=dict(case=case,seed=seed,method=method,hv=hv(y),seconds=elapsed,charged=B,model_calls=models,exact_calls=B-16*models,**c)
    return row,x,y,trace

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--profile',choices=['smoke','pilot','full','scaling'],default='pilot'); ap.add_argument('--out',required=True); a=ap.parse_args()
    methods=['EFLE-original','jacobian-shared','SR-shared','lineage-shared','lineage-independent']
    if a.profile=='smoke': cases={'main':dict(v2.BASE,batches=48)}; n=1
    elif a.profile=='scaling': cases={f'ris_{side**2}':dict(v2.LARGE,side=side) for side in [8,12,16,23]}; n=16
    else: cases={'main':v2.BASE,'large':v2.LARGE}; n=4 if a.profile=='pilot' else 24
    root=Path(a.out); root.mkdir(parents=True,exist_ok=True); (root/'fronts').mkdir(exist_ok=True)
    meta=dict(profile=a.profile,cases=cases,methods=methods,seeds=list(range(810117,810117+n)),python=platform.python_version(),numpy=np.__version__,platform=platform.platform(),processor=platform.processor(),source={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')},workers=1)
    meta=json.loads(json.dumps(meta)); mp=root/'protocol.json'
    if mp.exists(): assert json.loads(mp.read_text())==meta
    mp.write_text(json.dumps(meta,indent=2)); rows=[]; times=[]
    # Serial execution; rotate method order by seed to mitigate thermal/order effects.
    for case,c in cases.items():
        for seed in meta['seeds']:
            for m in np.random.default_rng(seed).permutation(methods):
                m=str(m); f=root/'fronts'/f'{case}_{seed}_{m}.npz'
                if f.exists():
                    with np.load(f,allow_pickle=False) as z: row=json.loads(str(z['row'])); trace=z['trace']
                else:
                    row,x,y,trace=task(case,c,seed,m); tmp=f.with_suffix('.tmp.npz'); np.savez_compressed(tmp,row=json.dumps(row),x=x,y=y,trace=trace); tmp.replace(f)
                rows.append(row)
                for t in [.5,1,2,5,10,20,30,60,120]:
                    eligible=trace[trace[:,1]<=t]; times.append(dict(case=case,seed=seed,method=m,deadline_s=t,hv=float(eligible[-1,2]) if len(eligible) else 0.,initialized=bool(len(eligible)),finished=row['seconds']<=t))
                print(len(rows),case,seed,m,round(row['hv'],3),round(row['seconds'],3),flush=True)
    df=pd.DataFrame(rows); df.to_csv(root/'per_seed.csv',index=False); tf=pd.DataFrame(times); tf.to_csv(root/'wallclock.csv',index=False)
    summary=[]; rng=np.random.default_rng(42)
    for case,g in df.groupby('case'):
        p=g.pivot(index='seed',columns='method',values='hv')
        for m,b in [('EFLE-original','SR-shared'),('EFLE-original','jacobian-shared'),('lineage-shared','lineage-independent')]:
            d=100*(p[m]-p[b])/p[b].replace(0,np.nan); d=d.dropna().to_numpy(); boot=np.median(rng.choice(d,(10000,len(d)),replace=True),axis=1); summary.append(dict(case=case,method=m,baseline=b,n=len(d),gain=np.median(d),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),wins=int((d>0).sum())))
    pd.DataFrame(summary).to_csv(root/'paired_summary.csv',index=False)
    tf.groupby(['case','deadline_s','method'])[['hv','initialized','finished']].median().to_csv(root/'wallclock_summary.csv')
if __name__=='__main__': main()
