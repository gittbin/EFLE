"""Checkpointed experiment driver for EFLE TWC v5."""
import argparse, hashlib, json, os, platform, shutil, sys, time, zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'source'))
from twc_v5 import METHODS,run_job
from twc_v2 import LARGE
from diagnostics import finite_grid,aging,movement_selection
import numpy as np
import pandas as pd
VERSION='v5.0'
def plan(profile,charge):
    n={'full':18,'pilot':2,'smoke':1}[profile]
    c=dict(LARGE,batches=48 if profile=='smoke' else LARGE['batches'],channel_model='rician-distance')
    jobs=[]
    for seed in range(910117,910117+n):
        for i,m in enumerate(METHODS):
            jobs.append(dict(job_id=f'main_{seed}_{m}',group='core' if i<5 else 'extra',case='rician_256',seed=seed,rep=0,optimizer_seed=seed+17000,method=m,model_cost=16,config=c.copy()))
    if charge:
        for seed in range(910117,910117+min(6,n)):
            for cost in (8,32):
                for m in ('de-pg','de-lineage'):
                    jobs.append(dict(job_id=f'charge_{seed}_{m}_{cost}',group='charge',case='rician_256',seed=seed,rep=0,optimizer_seed=seed+17000,method=m,model_cost=cost,config=c.copy()))
    return jobs
def json_bytes(x):
    return (json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def fingerprint(jobs,profile):
    files={str(p.relative_to(HERE)):sha(p.read_bytes()) for p in sorted([HERE/'run_v5.py',HERE/'diagnostics.py',*HERE.glob('source/*.py')])}
    spec=dict(version=VERSION,profile=profile,jobs=jobs,files=files)
    return dict(**spec,signature=sha(json_bytes(spec)))
def atomic_write(path,b):
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_bytes(b);tmp.replace(path)
def read_row(p):
    with np.load(p,allow_pickle=False) as z:
        row=json.loads(str(z['row']))
        y=z['y']
        assert y.ndim==2 and y.shape[1]==2 and np.all(np.isfinite(y))
    return row
def resume_from(archive,root,meta):
    if not archive:return
    src=Path(archive).expanduser()
    with zipfile.ZipFile(src) as z:
        saved=json.loads(z.read('protocol.json'))
        if saved.get('signature')!=meta['signature']:
            raise ValueError('Resume ZIP belongs to another profile or source version.')
        allowed={f"runs/{job['job_id']}.npz" for job in meta['jobs']}
        for name in z.namelist():
            if name in allowed:
                target=root/name
                if not target.exists():atomic_write(target,z.read(name))
    print('Restored checkpoint ZIP',src,flush=True)
def write_result(root,row,arrays):
    target=root/'runs'/f"{row['job_id']}.npz"
    tmp=target.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,row=json.dumps(row,allow_nan=False),**arrays)
    tmp.replace(target)
def summaries(root,meta,finished):
    df=pd.DataFrame([finished[j['job_id']] for j in meta['jobs'] if j['job_id'] in finished])
    df.to_csv(root/'per_seed.csv',index=False)
    pd.DataFrame([dict(group=g,completed=sum(r['group']==g for r in finished.values()),planned=sum(j['group']==g for j in meta['jobs'])) for g in ('core','extra','charge')]).to_csv(root/'status.csv',index=False)
    if df.empty:return
    df.groupby(['method','model_cost'])[['hv','seconds','initial_charge','exact_calls','model_calls','model_cache_hits','transport_hits']].median().reset_index().to_csv(root/'system_summary.csv',index=False)
    main=df[df.model_cost==16]
    p=main.pivot(index='seed',columns='method',values='hv')
    comparisons=[('de-lineage','de-pg'),('nominal-lineage','nominal-pg'),('de-pg','nominal-pg'),('de-lineage','nominal-lineage'),('de-lineage','de-adaptive'),('de-lineage','de-no-crossover'),('de-lineage','de-no-residual'),('de-lineage','de-uniform-anchor'),('de-lineage','de-threshold')]
    rows=[]
    def compare(p,a,b,group,cost):
        if a not in p or b not in p:return
        for seed,r in p[[a,b]].dropna().iterrows():
            rows.append(dict(group=group,model_cost=cost,method=a,baseline=b,seed=seed,hv_a=r[a],hv_b=r[b],gain_pct=100*(r[a]/r[b]-1),win=int(r[a]>r[b])))
    for a,b in comparisons:compare(p,a,b,'main',16)
    for cost,g in df.groupby('model_cost'):
        if cost!=16:compare(g.pivot(index='seed',columns='method',values='hv'),'de-lineage','de-pg','charge',cost)
    if all(m in p for m in ('de-lineage','nominal-lineage','de-pg','nominal-pg')):
        for seed,r in p[['de-lineage','nominal-lineage','de-pg','nominal-pg']].dropna().iterrows():
            a=r['de-lineage']/r['de-pg'];b=r['nominal-lineage']/r['nominal-pg']
            rows.append(dict(group='factorial_interaction',model_cost=16,method='DE lineage/PG',baseline='nominal lineage/PG',seed=seed,hv_a=a,hv_b=b,gain_pct=100*(a/b-1),win=int(a>b)))
    details=pd.DataFrame(rows,columns=['group','model_cost','method','baseline','seed','hv_a','hv_b','gain_pct','win'])
    details.to_csv(root/'paired_details.csv',index=False)
    def ci(v):
        v=np.asarray(v,float);return np.quantile(np.median(np.random.default_rng(42).choice(v,(10000,len(v)),replace=True),axis=1),[.025,.975])
    sr=[]
    for key,g in details.groupby(['group','model_cost','method','baseline']):
        v=g.gain_pct.to_numpy();lo,hi=ci(v)
        sr.append(dict(zip(['group','model_cost','method','baseline'],key),n_channels=len(v),median_gain_pct=np.median(v),ci_low=lo,ci_high=hi,wins=int(sum(v>0))))
    pd.DataFrame(sr).to_csv(root/'paired_summary.csv',index=False)
    aud=[]
    for (seed,init),g in df.assign(initializer=np.where(df.method.str.startswith('nominal'),'nominal','DE')).groupby(['seed','initializer']):
        matched=g.init_signature.nunique()==1
        assert matched and g.initial_charge.nunique()==1 and np.allclose(g.initial_shared_hv,g.initial_shared_hv.iloc[0])
        expected=int(g['pop'].iloc[0]) if init=='nominal' else int(g.charged.iloc[0])//4
        assert g.initial_charge.iloc[0]==expected
        aud.append(dict(seed=seed,initializer=init,methods_completed=len(g),identical_initialization=matched,expected_charge=expected,actual_charge=g.initial_charge.iloc[0],initial_hv=g.initial_shared_hv.iloc[0],signature=g.init_signature.iloc[0]))
    pd.DataFrame(aud).to_csv(root/'initialization_audit.csv',index=False)
    assert np.all(df.exact_calls+df.model_cost*df.model_calls==df.charged)
    if 'history_shared_hv' in main:
        hist=main.dropna(subset=['history_shared_hv']).copy()
        if len(hist):
            hist['best_local_over_final_pct']=100*hist.history_shared_hv/hist.hv
            hist['best_local_over_mixed_pct']=100*hist.history_shared_hv/hist.history_mixed_hv
            hist['final_over_mixed_pct']=100*hist.hv/hist.history_mixed_hv
            cols=['seed','method','hv','history_shared_hv','history_mixed_hv','best_local_over_final_pct','best_local_over_mixed_pct','final_over_mixed_pct','history_shared_travel','history_mixed_travel','history_mixed_parallel','local_history_size']
            hist[cols].to_csv(root/'history_by_seed.csv',index=False)
            hist.groupby('method')[cols[2:]].median().reset_index().to_csv(root/'history_summary.csv',index=False)
    # Times measured only for isolated single-worker jobs on matching host and timing session.
    clock=[]
    for r in main.itertuples():
        if r.workers!=1:continue
        with np.load(root/'runs'/f'{r.job_id}.npz',allow_pickle=False) as z:a=z['trace']
        for deadline in (1,2,5,10,20,30,60):
            ids=np.flatnonzero(a[:,1]<=deadline)
            clock.append(dict(seed=r.seed,method=r.method,cpu=r.cpu,session=r.timing_session,deadline_s=deadline,hv=float(a[ids[-1],2]) if len(ids) else 0.,model_cost=16,completed=int(r.seconds<=deadline)))
    clock=pd.DataFrame(clock,columns=['seed','method','cpu','session','deadline_s','hv','model_cost','completed'])
    clock.to_csv(root/'wallclock_details.csv',index=False)
    wp=[]
    for (cpu,session,deadline),g in clock.groupby(['cpu','session','deadline_s']):
        q=g.pivot(index='seed',columns='method',values='hv')
        for a,b in comparisons:
            if a not in q or b not in q:continue
            for seed,r in q[[a,b]].dropna().iterrows():
                wp.append(dict(cpu=cpu,session=session,deadline_s=deadline,seed=seed,method=a,baseline=b,hv_a=r[a],hv_b=r[b],hv_delta=r[a]-r[b],win=int(r[a]>r[b])))
    wp=pd.DataFrame(wp,columns=['cpu','session','deadline_s','seed','method','baseline','hv_a','hv_b','hv_delta','win'])
    wp.to_csv(root/'wallclock_paired.csv',index=False)
    # Optional model-charge matched comparisons on exactly the same predeclared subset.
    cr=[]
    for seed,g in df.groupby('seed'):
        q=g.pivot(index='method',columns='model_cost',values='hv')
        if all(c in q for c in (8,16,32)) and all(m in q.index for m in ('de-lineage','de-pg')):
            for cost in (8,16,32):
                a,b=q.loc['de-lineage',cost],q.loc['de-pg',cost]
                if np.isfinite(a) and np.isfinite(b):cr.append(dict(seed=seed,model_cost=cost,hv_lineage=a,hv_pg=b,gain_pct=100*(a/b-1)))
    pd.DataFrame(cr,columns=['seed','model_cost','hv_lineage','hv_pg','gain_pct']).to_csv(root/'charge_matched_details.csv',index=False)
def package(root,out_zip,meta):
    out_zip.parent.mkdir(parents=True,exist_ok=True)
    tmp=out_zip.with_name(out_zip.name+'.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in sorted(root.rglob('*')):
            if p.is_file() and not p.name.endswith(('.tmp','.tmp.npz')) and p.suffix in ['.csv','.json','.npz','.txt']:
                z.write(p,p.relative_to(root))
        for p in sorted([HERE/'run_v5.py',HERE/'diagnostics.py',HERE/'README.md',*HERE.glob('source/*.py')]):
            z.write(p,p.relative_to(HERE))
    tmp.replace(out_zip)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--profile',choices=['smoke','pilot','full'],default='full')
    ap.add_argument('--stage',choices=['all','core','extra','charge'],default='all')
    ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--zip',type=Path,required=True)
    ap.add_argument('--resume-zip',default='')
    ap.add_argument('--checkpoint-every',type=int,default=5)
    ap.add_argument('--plan-only',action='store_true')
    ap.add_argument('--no-cost-sensitivity',action='store_true')
    args=ap.parse_args()
    if args.workers<1 or args.checkpoint_every<1:ap.error('workers and checkpoint-every must be positive')
    jobs=plan(args.profile,not args.no_cost_sensitivity);meta=fingerprint(jobs,args.profile)
    if args.profile=='full':assert len(jobs)==(162 if args.no_cost_sensitivity else 186)
    root=args.out.resolve();zp=args.zip.resolve()
    mp=root/'protocol.json'
    select=lambda j:args.stage=='all' or j['group']==args.stage
    selected=[j for j in jobs if select(j)]
    print('Plan:',args.profile,args.stage,'selected',len(selected),'total',len(jobs),'groups',dict(Counter(j['group'] for j in jobs)),flush=True)
    if args.plan_only:return
    (root/'runs').mkdir(parents=True,exist_ok=True)
    if mp.exists() and json.loads(mp.read_text())['signature']!=meta['signature']:
        raise ValueError('Output directory contains a different protocol. Use a fresh directory or matching profile.')
    elif not mp.exists():atomic_write(mp,json_bytes(meta))
    resume_from(args.resume_zip,root,meta)
    complete={}
    for job in jobs:
        p=root/'runs'/f"{job['job_id']}.npz"
        if not p.exists():continue
        row=read_row(p)
        assert row['job_id']==job['job_id'] and row['charged']==job['config']['pop']*job['config']['batches']
        complete[job['job_id']]=row
    if any(r['numpy']!=np.__version__ or r['python']!=platform.python_version() for r in complete.values()):
        print('NOTICE: Some resumed runs use different Python/NumPy versions. Versions remain in each row.',flush=True)
    pending=[j for j in selected if j['job_id'] not in complete]
    def checkpoint():
        summaries(root,meta,complete);package(root,zp,meta)
        print('Checkpoint',len(complete),'/',len(jobs),'->',zp,flush=True)
    print('Already saved',len(complete),'pending selected',len(pending),'workers',args.workers,'NumPy',np.__version__,flush=True)
    start=time.perf_counter();new=0;session=str(time.time_ns())
    try:
        # as_completed saves completed jobs immediately, avoiding head-of-line blocking.
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures={pool.submit(run_job,j):j for j in pending}
            try:
                for future in as_completed(futures):
                    row,arrays=future.result()
                    assert row['job_id']==futures[future]['job_id']
                    row['workers']=args.workers;row['timing_session']=session
                    write_result(root,row,arrays);complete[row['job_id']]=row;new+=1
                    elapsed=time.perf_counter()-start
                    eta=(len(pending)-new)*elapsed/new/60
                    print(f"{len(complete)}/{len(jobs)} | {row['group']} {row['case']} seed={row['seed']} r{row['rep']} {row['method']} | HV={row['hv']:.6g} | {row['seconds']:.1f}s | est remaining {eta:.1f}min",flush=True)
                    if new%args.checkpoint_every==0:checkpoint()
            except BaseException:
                for f in futures:f.cancel()
                checkpoint()
                raise
    finally:
        checkpoint()
    if len(complete)==len(jobs):
        print('Running deterministic postprocessing (finite lattice, CSI ageing)...',flush=True)
        finite_grid(root,args.profile);aging(root,meta,complete);movement_selection(root,meta,complete)
        checkpoint()
    print('Finished',args.stage,';', 'all plan completed' if len(complete)==len(jobs) else 'partial result ZIP (resume next stage)',flush=True)
if __name__=='__main__':main()
