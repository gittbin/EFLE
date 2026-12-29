"""Checkpointed experiment driver for EFLE TWC v4."""
import argparse, hashlib, json, os, platform, shutil, sys, time, zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'source'))
from twc_v4 import SH,AD,PG,EF,HIST,run_job
from twc_v2 import LARGE
import numpy as np
import pandas as pd
VERSION='v4.0'
def plan(profile):
    jobs=[]
    def add(group,case,c,seeds,methods,reps):
        for seed in seeds:
            for rep in reps:
                for method in methods:
                    key=f'{group}_{case}_{seed}_r{rep}_{method}'
                    jobs.append(dict(job_id=key,group=group,case=case,seed=seed,rep=rep,
                                     optimizer_seed=seed+17000+rep,method=method,config=c.copy()))
    n=24 if profile=='full' else 2 if profile=='pilot' else 1
    n2=16 if profile=='full' else 2 if profile=='pilot' else 1
    nphys=18 if profile=='full' else 2 if profile=='pilot' else 1
    nr=8 if profile=='full' else 1
    reps=[1,2,3] if profile=='full' else [1]
    for side,nn in [(16,n),(23,n2)]:
        c=dict(LARGE,side=side,batches=48 if profile=='smoke' else LARGE['batches'])
        case='ris_'+str(side**2)
        add('core',case,c,range(810117,810117+nn),[HIST,AD,PG],[0])
        add('stability',case,c,range(810117,810117+nr),[SH,AD],reps)
    c=dict(LARGE,batches=48 if profile=='smoke' else LARGE['batches'],channel_model='rician-distance')
    add('rician','rician_256',c,range(910117,910117+nphys),[EF,SH,PG,AD],[0])
    # Prioritize core, then Rician and stability. Keep all job IDs stable.
    return sorted(jobs,key=lambda j:({'core':0,'rician':1,'stability':2}[j['group']],j['case'],j['seed'],j['rep'],j['method']))
def json_bytes(x):
    return (json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def fingerprint(jobs,profile):
    files={str(p.relative_to(HERE)):sha(p.read_bytes()) for p in sorted([HERE/'run_v4.py',*HERE.glob('source/*.py')])}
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
    records=[]
    for j in meta['jobs']:
        if j['job_id'] in finished:
            row=finished[j['job_id']].copy()
            if 'physical' in row:row['physical']=json.dumps(row['physical'])
            records.append(row)
    df=pd.DataFrame(records)
    df.to_csv(root/'per_seed.csv',index=False)
    status=pd.DataFrame([dict(group=g,completed=sum(row['group']==g for row in records),planned=sum(j['group']==g for j in meta['jobs'])) for g in ['core','rician','stability']])
    status.to_csv(root/'status.csv',index=False)
    if df.empty:return
    df.groupby(['group','case','method'])[['hv','mean_travel_lambda','seconds','model_calls','exact_calls']].median().reset_index().to_csv(root/'system_summary.csv',index=False)
    # Only cross-study contrasts use the synthetic set B and scaling runs.
    full = root.parent / 'v3_full' / 'per_seed.csv'
    scaling = root.parent / 'v3_scaling' / 'per_seed.csv'
    have_reference = meta['profile']=='full' and full.is_file() and scaling.is_file()
    if have_reference:
        old=pd.concat([pd.read_csv(full).query("case == 'large'").assign(case='ris_256'),
                       pd.read_csv(scaling).query("case == 'ris_529'")],ignore_index=True)
        assert not old.duplicated(['case','seed','method']).any()
    existing=df[df.group=='core'].copy()
    # Do not compare reduced-budget smoke rows against full-budget reference.
    if have_reference:
        old=old.set_index(['case','seed','method'])
        audit=[]
        for row in existing[existing.method==HIST].itertuples():
            v=float(old.loc[(row.case,row.seed,SH),'hv'])
            audit.append(dict(case=row.case,seed=row.seed,old_shared_hv=v,replayed_shared_hv=row.hv,
                              relative_error=abs(row.hv-v)/max(v,1e-100),retained_pct=row.retained_pct))
        pd.DataFrame(audit).to_csv(root/'replay_audit.csv',index=False)
    detail=[]
    def compare(group,case,a,b,p,unit='channel'):
        if a not in p or b not in p:return
        p=p[[a,b]].dropna()
        for idx,h in p.iterrows():
            seed,rep=idx if isinstance(idx,tuple) else (idx,0)
            detail.append(dict(group=group,case=case,method=a,baseline=b,seed=seed,rep=rep,hv_a=h[a],hv_b=h[b],
                               gain_pct=100*(h[a]-h[b])/h[b] if h[b]>0 else np.nan,win=int(h[a]>h[b]),unit=unit))
    for case,g in existing.groupby('case'):
        p=g.pivot(index='seed',columns='method',values='hv')
        if have_reference:
            for m in [SH,'lineage-independent',EF,'jacobian-shared','SR-shared']:
                if m in old.loc[case].index.get_level_values('method'):
                    q=old.loc[case].xs(m,level='method').hv
                    p[m+'-v3']=q.reindex(p.index)
        for a,b in [(HIST,AD),(HIST,PG),(AD,'lineage-independent-v3'),
                    (HIST,'lineage-independent-v3'),(EF+'-v3',PG),(HIST,EF+'-v3')]:
            compare('core',case,a,b,p)
    for case,g in df[df.group=='rician'].groupby('case'):
        p=g.pivot(index='seed',columns='method',values='hv')
        for a,b in [(SH,AD),(SH,PG),(EF,PG),(EF,AD),(EF,SH)]:
            compare('rician',case,a,b,p)
    # Add rep 0 from the core block, only for channels in stability plan.
    stab=df[df.group=='stability'].copy()
    target={(j['case'],j['seed']) for j in meta['jobs'] if j['group']=='stability'}
    rep0=existing[existing.method.isin([HIST,AD])].copy()
    rep0=rep0[[ (r.case,r.seed) in target for r in rep0.itertuples() ]] if len(rep0) else rep0
    rep0['method']=rep0['method'].replace({HIST:SH})
    stab=pd.concat([stab,rep0],ignore_index=True)
    if len(stab):
        for case,g in stab.groupby('case'):
            p=g.pivot(index=['seed','rep'],columns='method',values='hv')
            compare('stability',case,SH,AD,p,unit='channel_cluster')
        stab.to_csv(root/'stability_by_optimizer_seed.csv',index=False)
    details=pd.DataFrame(detail,columns=['group','case','method','baseline','seed','rep','hv_a','hv_b','gain_pct','win','unit'])
    details.to_csv(root/'paired_details.csv',index=False)
    summary=[]
    for idx,g in details.groupby(['group','case','method','baseline'],sort=True):
        # Independent units are channel seeds, including the stability study.
        d=g.groupby('seed').gain_pct.median().dropna().to_numpy()
        if not len(d):continue
        rng=np.random.default_rng(42)
        ci=np.quantile(np.median(rng.choice(d,(10000,len(d)),replace=True),axis=1),[.025,.975])
        summary.append(dict(zip(['group','case','method','baseline'],idx),n_channels=len(d),n_pairs=len(g),
                            median_gain_pct=np.median(d),ci_low=ci[0],ci_high=ci[1],channel_wins=int(sum(d>0)),pair_wins=int(g.win.sum())))
    pd.DataFrame(summary,columns=['group','case','method','baseline','n_channels','n_pairs','median_gain_pct','ci_low','ci_high','channel_wins','pair_wins']).to_csv(root/'paired_summary.csv',index=False)
    hist=existing[existing.method==HIST]
    if len(hist):
        hist[['case','seed','hv','history_hv','retained_pct','history_travel_lambda','history_parallel_lambda','history_front_size']].to_csv(root/'historical_archive.csv',index=False)
    hist_summary=[]
    for case,g in hist.groupby('case'):
        v=g.retained_pct.to_numpy()
        ci=np.quantile(np.median(np.random.default_rng(42).choice(v,(10000,len(v)),replace=True),axis=1),[.025,.975])
        hist_summary.append(dict(case=case,n_channels=len(v),median_retained_pct=np.median(v),ci_low=ci[0],ci_high=ci[1],
                                 median_extra_travel_lambda=g.history_travel_lambda.median(),median_parallel_travel_lambda=g.history_parallel_lambda.median()))
    pd.DataFrame(hist_summary,columns=['case','n_channels','median_retained_pct','ci_low','ci_high','median_extra_travel_lambda','median_parallel_travel_lambda']).to_csv(root/'historical_summary.csv',index=False)
    # Illustrative mechanical duty factor under sequential uniform distinct requests.
    # This is a utility proxy, not measured switching latency or physical HV.
    movement=[]
    for row in hist.itertuples():
        with np.load(root/'runs'/f'{row.job_id}.npz',allow_pickle=False) as z:
            p=z['history_pair_parallel']
        for velocity in [.002,.01,.05]:  # hypothetical wavelengths/ms
            for dwell in [10.,50.,100.,500.]: # ms
                fraction=float(np.maximum(0,1-p/(velocity*dwell)).mean())
                movement.append(dict(case=row.case,seed=row.seed,velocity_lambda_ms=velocity,dwell_ms=dwell,
                                     shared_hv=row.hv,mixed_hv=row.history_hv,mixed_duty=fraction,
                                     shared_utility=row.hv,mixed_utility=row.history_hv*fraction))
    movement=pd.DataFrame(movement,columns=['case','seed','velocity_lambda_ms','dwell_ms','shared_hv','mixed_hv','mixed_duty','shared_utility','mixed_utility'])
    movement.to_csv(root/'movement_proxy.csv',index=False)
    if len(movement):
        movement['shared_wins']=(movement.shared_utility>movement.mixed_utility).astype(int)
        movement['shared_gain_pct']=100*(movement.shared_utility-movement.mixed_utility)/movement.mixed_utility.replace(0,np.nan)
        ms=movement.groupby(['case','velocity_lambda_ms','dwell_ms']).agg(
            n_channels=('seed','size'),shared_wins=('shared_wins','sum'),
            median_mixed_duty=('mixed_duty','median'),median_gain_pct=('shared_gain_pct','median')).reset_index()
        ms.to_csv(root/'movement_proxy_summary.csv',index=False)
def package(root,out_zip,meta):
    out_zip.parent.mkdir(parents=True,exist_ok=True)
    tmp=out_zip.with_name(out_zip.name+'.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in sorted(root.rglob('*')):
            if p.is_file() and not p.name.endswith(('.tmp','.tmp.npz')) and p.suffix in ['.csv','.json','.npz','.txt']:
                z.write(p,p.relative_to(root))
        for p in sorted([HERE/'run_v4.py',HERE/'README.md',*HERE.glob('source/*.py')]):
            z.write(p,p.relative_to(HERE))
    tmp.replace(out_zip)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--profile',choices=['smoke','pilot','full'],default='full')
    ap.add_argument('--stage',choices=['all','core','rician','stability'],default='all')
    ap.add_argument('--workers',type=int,default=2)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--zip',type=Path,required=True)
    ap.add_argument('--resume-zip',default='')
    ap.add_argument('--checkpoint-every',type=int,default=5)
    ap.add_argument('--plan-only',action='store_true')
    args=ap.parse_args()
    if args.workers<1 or args.checkpoint_every<1:ap.error('workers and checkpoint-every must be positive')
    jobs=plan(args.profile);meta=fingerprint(jobs,args.profile)
    if args.profile=='full':assert Counter(j['group'] for j in jobs)=={'core':120,'rician':72,'stability':96}
    root=args.out.resolve();zp=args.zip.resolve()
    mp=root/'protocol.json'
    select=lambda j:args.stage=='all' or j['group']==args.stage or (args.stage=='extra' and j['group'] in ['rician','stability'])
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
    if args.profile=='full' and not all((root.parent / d / 'per_seed.csv').is_file() for d in ('v3_full', 'v3_scaling')):
        print('Cross-study contrasts deferred. Run set B and scaling, then repeat this command.')
    def checkpoint():
        summaries(root,meta,complete);package(root,zp,meta)
        print('Checkpoint',len(complete),'/',len(jobs),'->',zp,flush=True)
    print('Already saved',len(complete),'pending selected',len(pending),'workers',args.workers,'NumPy',np.__version__,flush=True)
    start=time.perf_counter();new=0
    try:
        # as_completed saves completed jobs immediately, avoiding head-of-line blocking.
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures={pool.submit(run_job,j):j for j in pending}
            try:
                for future in as_completed(futures):
                    row,arrays=future.result()
                    assert row['job_id']==futures[future]['job_id']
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
    print('Finished',args.stage,';', 'all plan completed' if len(complete)==len(jobs) else 'partial result ZIP (resume next stage)',flush=True)
if __name__=='__main__':main()
