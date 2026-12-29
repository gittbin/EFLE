import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[key]='1'
import argparse, json, time, copy, hashlib, platform
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from gate1_core import Scenario,hv
from gate2_core import full
from capacity import exact, exact_ids, update_pool, geom_trial, insertion_gain
from lineage import LineageEvolution
from surrogate import jacobian, objective, model_optimize, channel
from sage import repair

BASE=dict(M=4,U=3,Q=2,side=8,bits=2,K=4,snr=10,channel='ris_dominant',pop=64,batches=96,span=.35,nmse=None)
LARGE=dict(BASE,M=8,U=6,Q=4,side=16,bits=3,K=8,pop=128,batches=384)
METHODS=['lineage-shared','lineage-fixed','lineage-independent','jacobian-shared','EFLE-original']

def scenario(c,seed):
    s=Scenario(seed,c['channel'],m=c['M'],l_side=c['side'],k=c['U'],q=c['Q'],snr_db=c['snr'],phase_bits=c['bits']); s.span=c['span']; return s

def estimate(s,seed,nmse):
    e=copy.deepcopy(s); r=np.random.default_rng(seed+83001)
    for name in ['cd','br_coeff','ru']:
        a=getattr(e,name); noise=r.normal(size=a.shape)+1j*r.normal(size=a.shape); noise*=np.linalg.norm(a)/max(np.linalg.norm(noise),1e-12)*10**(nmse/20); setattr(e,name,a+noise)
    return e

def deployed(s,pools,K):
    x=np.concatenate([full(s,p,v) for p,v,y in pools]); y=np.concatenate([y for p,v,y in pools]); return exact(x,y,K)

def gradient_step(s,p,v,y,K,n,pop,r):
    # Quantized Jacobian-ranked block coordinate search, same analytic information
    # and 16-token model charge as EFLE. Exact acceptance; not published SCA.
    a,ay=exact(v,y,K); i=int(r.integers(len(a))); anchor=a[i]; other=np.delete(ay,i,axis=0); S=2**s.phase_bits
    if n<=16:
        z=np.repeat(anchor[None],n,axis=0); ids=r.integers(s.l,size=n); z[np.arange(n),ids]+=r.integers(1,S,size=n)/S
        z=repair(z,0,s.phase_bits); return (*update_pool(v,y,z,s.evaluate(full(s,p,z)),pop,K),0)
    comp,J=jacobian(s,p,anchor); s.evals+=16
    co=np.repeat(np.arange(s.l),S-1); lev=(np.rint(anchor[co]*S).astype(int)+np.tile(np.arange(1,S),s.l))%S
    dv=np.exp(2j*np.pi*lev/S)-np.exp(2j*np.pi*anchor[co]); e=dv.real[:,None]*J[co,0]+dv.imag[:,None]*J[co,1]
    scores=insertion_gain(other,objective(s,comp[None]+e)); order=np.argsort(-scores); z=[]
    for j in range(n-16):
        b=anchor.copy()
        if j<min(len(order),max(1,(n-16)//2)): ids=[order[j]]
        else: ids=r.choice(order[:min(64,len(order))],size=min(1+j%8,len(order)),replace=False)
        for h in ids: b[co[h]]=lev[h]/S
        z.append(b)
    z=repair(np.array(z),0,s.phase_bits); return (*update_pool(v,y,z,s.evaluate(full(s,p,z)),pop,K),1)

def engine(s,c,seed,method):
    K=c['K']; B=c['pop']*c['batches']; pop=c['pop']; r=np.random.default_rng(seed); start=time.perf_counter(); models=0; trace=[]
    # Common random phase initialization at the fixed array; independent uses
    # K separate pools, all initially at the same geometry. Total init cost equal.
    p=np.zeros(s.dp); z=r.integers(2**s.phase_bits,size=(pop,s.l))/2**s.phase_bits; y=s.evaluate(full(s,p,z)); pools=[(p.copy(),z,y)]
    if method=='lineage-independent': pools=[(p.copy(),z.copy(),y.copy()) for _ in range(K)]
    es=[LineageEvolution(s,seed+707+i,'lineage',16) for i in range(len(pools))]; sig=[.1]*len(pools); step=0
    def record():
        x,y=deployed(s,pools,K); trace.append([s.evals,time.perf_counter()-start,hv(y)])
    record()
    while s.evals<B:
        i=step%len(pools); p,v,y=pools[i]; rem=B-s.evals; progress=s.evals/B
        geom=(step//len(pools))%7==6 and method!='lineage-fixed' and rem>=12*K
        if geom:
            pp,vv,yy,sig[i],ok,_=geom_trial(s,p,v,y,K,pop,r,sig[i],'plain',progress)
            # Reject geometry moves that reduce global deployed HV.
            old=hv(deployed(s,pools,K)[1]); trial=pools.copy(); trial[i]=(pp,vv,yy)
            if hv(deployed(s,trial,K)[1])>=old-1e-9: pools=trial
        else:
            n=min(64,rem)
            if method=='jacobian-shared': vv,yy,m=gradient_step(s,p,v,y,K,n,pop,r); models+=m
            else: vv,yy=es[i].step(p,v,y,K,n,pop,progress)
            pools[i]=(p,vv,yy)
        step+=1
        if step%8==0 or s.evals==B: record()
    models+=sum(e.calls for e in es); x,y=deployed(s,pools,K); return x,y,models,trace

def true_eval(s,e,x):
    # Design RZF from estimated channel, evaluate SAME precoder on true channel.
    out=[]
    for a in x:
        p=a[:s.dp]; v=np.exp(2j*np.pi*a[s.dp:]); h,C=channel(s,p); he,Ce=channel(e,p); H=h+np.einsum('l,lum->um',v,C); E=he+np.einsum('l,lum->um',v,Ce); A=E[:s.k]; W=A.conj().T@np.linalg.solve(A@A.conj().T+e.alpha*np.eye(s.k),np.eye(s.k)); W/=max(np.linalg.norm(W),1e-12); power=np.abs(H[:s.k]@W)**2; sig=np.diag(power); out.append([np.min(np.log2(1+sig/np.maximum(power.sum(1)-sig+s.noise,1e-12))),np.min(np.sum(np.abs(H[s.k:]@W)**2,axis=1))])
    return np.array(out)

def task(job):
    tag,c,seed,m=job; s=scenario(c,seed); e=s if c['nmse'] is None else estimate(s,seed,c['nmse']); B=c['pop']*c['batches']; t=time.perf_counter()
    if m=='EFLE-original':
        x,y,h=model_optimize(e,c['pop'],c['batches'],c['K'],seed+17000,'lineage',16,64); models=h[-1]['model_calls']; trace=[]
    else: x,y,models,trace=engine(e,c,seed+17000,m)
    elapsed=time.perf_counter()-t; assert e.evals==B; assert models*16<=B
    x=repair(x,s.dp,s.phase_bits); assert np.allclose(y,e.evaluate(x),rtol=1e-7,atol=1e-8); actual=true_eval(s,e,x)
    if c['nmse'] is None: assert np.allclose(y,actual,rtol=1e-7,atol=1e-8)
    if m!='lineage-independent': assert np.max(np.ptp(x[:,:s.dp],axis=0))<1e-10
    p=s.span*x[:,:s.dp].reshape(len(x),s.m,2); d=np.linalg.norm(p[:,None]-p[None,:],axis=-1); denom=max(1,len(x)*(len(x)-1)); movement=d.sum()/denom; parallel=d.max(axis=2).sum()/denom
    row=dict(case=tag,seed=seed,method=m,hv=hv(actual),design_hv=hv(y),max_rate=actual[:,0].max(),max_illum=actual[:,1].max(),movement_lambda=movement,parallel_travel_lambda=parallel,seconds=elapsed,charged=B,model_calls=models,exact_calls=B-16*models,states=len(x),**c)
    return row,x,y,actual,np.array(trace).reshape(-1,3)

def plan(profile):
    if profile=='smoke': return {'main':(dict(BASE,batches=48),METHODS),'csi':(dict(BASE,batches=48,nmse=-10),['EFLE-original'])},1
    if profile=='pilot': return {'main':(BASE,METHODS),'large':(LARGE,METHODS)},4
    if profile=='full': return {'main':(BASE,METHODS),'large':(LARGE,METHODS)},24
    if profile=='robustness': return {f'csi_{n}':(dict(BASE,nmse=n),['EFLE-original','jacobian-shared']) for n in [None,-30,-20,-10,-5]},16
    if profile=='sensitivity':
        # Keep antenna spacing feasible: increase cell spacing would change aperture.
        return {**{f'K_{k}':(dict(BASE,K=k),['EFLE-original','jacobian-shared']) for k in [1,2,4,8,16]},**{f'span_{v}':(dict(BASE,span=v),['EFLE-original','jacobian-shared']) for v in [.1,.2,.35]}},16
    return {'ris_529':(dict(LARGE,side=23),METHODS)},12

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--profile',choices=['smoke','pilot','full','robustness','sensitivity','large'],default='pilot'); ap.add_argument('--workers',type=int,default=2); ap.add_argument('--out',required=True); a=ap.parse_args(); cases,n=plan(a.profile); root=Path(a.out); root.mkdir(parents=True,exist_ok=True); (root/'fronts').mkdir(exist_ok=True)
    jobs=[(tag,c,seed,m) for tag,(c,ms) in cases.items() for seed in range(710117,710117+n) for m in ms]; meta=dict(profile=a.profile,cases=cases,seeds=list(range(710117,710117+n)),source={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')},python=platform.python_version(),numpy=np.__version__); meta=json.loads(json.dumps(meta)); mp=root/'protocol.json'
    if mp.exists(): assert json.loads(mp.read_text())==meta
    mp.write_text(json.dumps(meta,indent=2)); rows=[]; pending=[]
    for j in jobs:
        tag,c,seed,m=j; f=root/'fronts'/f'{tag}_{seed}_{m}.npz'
        if f.exists():
            with np.load(f,allow_pickle=False) as z: rows.append(json.loads(str(z['row'])))
        else: pending.append(j)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for row,x,y,actual,trace in pool.map(task,pending):
            f=root/'fronts'/f"{row['case']}_{row['seed']}_{row['method']}.npz"; tmp=f.with_suffix('.tmp.npz'); np.savez_compressed(tmp,row=json.dumps(row),x=x,y=y,actual=actual,trace=trace); tmp.replace(f); rows.append(row); print(len(rows),len(jobs),row['case'],row['method'],row['seed'],round(row['hv'],3),flush=True)
    df=pd.DataFrame(rows); df.to_csv(root/'per_seed.csv',index=False); df.groupby(['case','method'])[['hv','design_hv','max_rate','max_illum','movement_lambda','parallel_travel_lambda','seconds','exact_calls','model_calls']].median().to_csv(root/'system_summary.csv'); rr=np.random.default_rng(42); summary=[]
    for tag,g in df.groupby('case'):
        p=g.pivot(index='seed',columns='method',values='hv'); pairs=[('lineage-shared',m) for m in ['lineage-fixed','lineage-independent','jacobian-shared']]+[('EFLE-original','jacobian-shared')]
        for m,b in pairs:
            if m not in p or b not in p: continue
            v=(100*(p[m]-p[b])/p[b].replace(0,np.nan)).dropna().to_numpy(); boot=np.median(rr.choice(v,(10000,len(v)),replace=True),axis=1) if len(v) else [np.nan]; summary.append(dict(case=tag,method=m,baseline=b,n=len(v),median_gain_pct=np.median(v) if len(v) else np.nan,ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975),wins=int((p[m]>p[b]).sum())))
    pd.DataFrame(summary).to_csv(root/'paired_summary.csv',index=False)
if __name__=='__main__': main()
