"""Deterministic postprocessing. No new continuous optimization runs."""
import sys,copy
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'source'))
from gate1_core import Scenario,hv,crand,nd_indices
from gate2_core import full
from capacity import exact
from twc_v4 import rician_scenario,projected_step
from twc_v5 import Recorder
from lineage import LineageEvolution
from sage import repair
from twc_v2 import LARGE,true_eval
def area(y):
 x=np.unique(np.r_[0,y[:,0]])
 return sum((b-a)*np.max(y[y[:,0]>=b,1]) for a,b in zip(x,x[1:]))
def overlap(y,z):
 x=np.unique(np.r_[0,y[:,0],z[:,0]])
 return sum((b-a)*min(np.max(y[y[:,0]>=b,1],initial=0),np.max(z[z[:,0]>=b,1],initial=0)) for a,b in zip(x,x[1:]))
def bound(s,x,y,z):
 v=np.exp(2j*np.pi*np.round(x[:,s.dp:]*2**s.phase_bits)/(2**s.phase_bits))
 p=s.centers[None,:,:]+s.span*x[:,:s.dp].reshape(-1,s.m,2)
 ad=np.exp(2j*np.pi*np.einsum('bmd,upd->bupm',p,s.ud))
 hd=np.einsum('up,bupm->bum',s.cd,ad)
 ab=np.exp(2j*np.pi*np.einsum('bmd,pd->bpm',p,s.ub))
 g=np.einsum('lp,bpm->blm',s.br_coeff,ab)
 hc=s.direct_gain*hd+s.ris_gain*np.einsum('ul,bl,blm->bum',s.ru,v,g)
 h=hc[:,:s.k];hh=h.conj().transpose(0,2,1)
 gram=h@hh+s.alpha*np.eye(s.k)[None,:,:]
 W=hh@np.linalg.solve(gram,np.broadcast_to(np.eye(s.k),gram.shape))
 beta=abs(s.direct_gain)*abs(s.cd).sum(axis=1)[None,:]+abs(s.ris_gain)*abs(np.einsum('ul,bl,lp->bup',s.ru,v,s.br_coeff)).sum(axis=2)
 A=np.sqrt(s.m)*beta;d=s.span*np.linalg.norm(z[:,:s.dp]-x[:,:s.dp],axis=1)
 delta=2*np.pi*beta*d[:,None]
 dh=np.linalg.norm(delta[:,:s.k],axis=1)
 dw=np.minimum(2,5*dh/(2*s.alpha*np.maximum(np.linalg.norm(W,axis=(1,2)),1e-12)))
 E=2*A*(delta+A*dw[:,None])
 dr=np.max(2*E[:,:s.k]/(s.noise*np.log(2)),axis=1)
 dp=np.max(E[:,s.k:],axis=1)
 strips=np.maximum(0,y[:,0]-dr-np.r_[0,y[:-1,0]])*np.maximum(0,y[:,1]-dp)
 return d,strips

def consolidation(root, study):
 df=pd.read_csv(study/'per_seed.csv')
 res=[];states=[]
 for r in df[df.method=='lineage-independent'].itertuples():
  s=Scenario(r.seed,r.channel,r.M,r.side,r.U,r.Q,snr_db=r.snr,phase_bits=r.bits)
  with np.load(study/'fronts'/f'{r.case}_{r.seed}_{r.method}.npz',allow_pickle=False) as ar:
   x=ar['x']
  y=s.evaluate(x); idx=np.argsort(y[:,0]);x=x[idx];y=y[idx];left=np.r_[0.,y[:-1,0]]
  best=None
  for p0 in np.unique(x[:,:s.dp],axis=0):
   z=x.copy();z[:,:s.dp]=p0;w=s.evaluate(z)
   h=area(w);l=np.maximum(0,np.minimum(w[:,0],y[:,0])-left)@np.minimum(w[:,1],y[:,1])
   if best is None or (h,l)>best[:2]:best=(h,l,z,w)
  h,l,z,w=best;d,terms=bound(s,x,y,z);a=area(y);o=overlap(y,w)
  assert np.isclose(a,r.hv) and terms.sum()<=o+1e-7 and l<=o+1e-7 and o<=min(a,h)+1e-7
  res.append([r.case,r.seed,*[100*x/a for x in (h,l,o,terms.sum())]])
  states.extend((r.case,r.seed,i,di,t,strip) for i,(di,t,strip) in enumerate(zip(d,terms,np.maximum(0,np.minimum(w[:,0],y[:,0])-left)*np.minimum(w[:,1],y[:,1]))))
 out=pd.DataFrame(res,columns=['case','seed','projected_pct','strip_pct','overlap_pct','analytic_pct'])
 out.to_csv(root/'consolidation_by_seed.csv',index=False)
 out.groupby('case').median(numeric_only=True).drop(columns='seed').reset_index().to_csv(root/'consolidation_summary.csv',index=False)
 z=pd.DataFrame(states,columns=['case','seed','state','moved_distance_lambda','analytic_strip','exact_strip'])
 z['moved']=z.moved_distance_lambda>1e-12
 z.to_csv(root/'consolidation_by_state.csv',index=False)
 z['distance_bin']=pd.cut(z.moved_distance_lambda,[-1e-12,1e-12,.005,.01,.025,.05,.1,.25,np.inf],include_lowest=True).astype(str)
 z.groupby(['case','distance_bin']).agg(n=('analytic_strip','size'),positive_analytic=('analytic_strip',lambda x:sum(x>1e-12)),positive_exact_strip=('exact_strip',lambda x:sum(x>1e-12)),distance_q25=('moved_distance_lambda',lambda x:x.quantile(.25)),distance_q50=('moved_distance_lambda','median'),distance_q75=('moved_distance_lambda',lambda x:x.quantile(.75)),sum_analytic=('analytic_strip','sum'),sum_exact=('exact_strip','sum')).reset_index().to_csv(root/'consolidation_distance_bins.csv',index=False)
 z.groupby(['case','moved']).agg(n=('analytic_strip','size'),positive=('analytic_strip',lambda x:sum(x>1e-12)),median_distance=('moved_distance_lambda','median')).reset_index().to_csv(root/'consolidation_state_summary.csv',index=False)

def restricted_grid(seed,p,method,B=4096):
    """Actual lineage/PG phase solver constrained to the finite placement lattice.
    Matched four-pool random discrete initialization (not continuous DE).
    Grid geometry trials replace the continuous proposals; no other access to
    the exhaustive reference. Adaptive retains all paid ND candidates.
    """
    s=Scenario(seed,'mixed',m=4,l_side=3,k=3,q=2,phase_bits=1)
    K=4;pop=32;adaptive=method=='grid-adaptive';rec=Recorder(s,adaptive)
    rng=np.random.default_rng(seed+711);ids=np.r_[0,rng.choice(np.arange(1,len(p)),3,replace=False)]
    candidates=[]
    for j in ids:
        v=((rng.choice(512,pop,replace=False)[:,None]>>np.arange(9))&1)/2
        y=s.evaluate(full(s,p[j],v));idx=nd_indices(y);candidates.append((p[j],v[idx],y[idx]))
    best=max(range(len(candidates)),key=lambda i:hv(candidates[i][2]))
    pools=[candidates[best]]+[candidates[i] for i in range(4) if adaptive and i!=best]
    e=[LineageEvolution(s,seed+707+i,'lineage',16) for i in range(len(pools))]
    g=[np.random.default_rng(seed+452+i) for i in range(len(pools))]
    pg=np.random.default_rng(seed+707);a=np.random.default_rng(seed+24691)
    last=np.full(len(pools),-384);spent=np.zeros(len(pools),int);steps=np.zeros(len(pools),int);credit=np.zeros(len(pools));charged=np.zeros(len(pools),int);models=0
    while s.evals<B:
        if adaptive:
            if np.any(steps<2):i=int(np.argmin(steps))
            elif a.random()<.15:i=int(a.integers(len(pools)))
            else:i=int(np.argmax(credit+.01*np.sqrt(np.log(2+steps.sum())/(1+charged/64))))
        else:i=0
        pp,v,y=pools[i];start=s.evals;rem=B-start;old=hv(exact(v,y,K)[1]);oldglobal=rec.area(K) if adaptive else old
        if spent[i]-last[i]>=384 and rem>=12*K:
            base,_=exact(v,y,K);probe=v[np.argsort(y[:,0])[np.rint(np.linspace(0,len(y)-1,2*K)).astype(int)]]
            z=np.concatenate([base[np.resize(np.arange(len(base)),K)],probe])
            alt=np.flatnonzero(np.any(p!=pp,axis=1));trial=g[i].choice(alt,4,replace=False)
            cand=[]
            for j in trial:
                ff=s.evaluate(full(s,p[j],z));ix=nd_indices(ff);cand.append((p[j],z[ix],ff[ix]))
            q=max(cand,key=lambda q:hv(exact(q[1],q[2],K)[1]))
            if hv(exact(q[1],q[2],K)[1])>old:pools[i]=q
            last[i]=spent[i]
        else:
            n=min(64,rem)
            if method=='grid-pg':vv,yy,m=projected_step(s,pp,v,y,K,n,pop,pg);models+=m
            else:vv,yy=e[i].step(pp,v,y,K,n,pop,(start-128)/(B-128))
            pools[i]=(pp,vv,yy);spent[i]+=n
        charge=s.evals-start;new=hv(exact(pools[i][1],pools[i][2],K)[1]);newglobal=rec.area(K) if adaptive else new
        credit[i]=.8*credit[i]+.2*min(1,64/charge*(.75*max(0,newglobal-oldglobal)/max(oldglobal,1e-12)+.25*max(0,new-old)/max(old,1e-12)))
        charged[i]+=charge;steps[i]+=1
    models+=sum(m.calls for m in e)
    assert s.evals==B and rec.count+16*models==B
    if adaptive:x,y=rec.best(K)
    else:
        pp,v,y=pools[0];v,y=exact(v,y,K);x=full(s,pp,v)
    rec.detach();assert np.allclose(s.evaluate(x),y) and all(np.any(np.all(p==q,axis=1)) for q in x[:,:s.dp])
    return hv(y),rec.count,models

def finite_grid(root,profile):
    """Exact finite lattice only (not a global bound over continuous placement).
    17 position vectors: zero and a single coordinate +/-0.5. All 512 binary RIS phases.
    A fixed random 1024 distinct state subset gives same-visited-set comparison.
    """
    rows=[];solver=[]
    n={'smoke':1,'pilot':2,'full':12}[profile]
    for seed in range(920117,920117+n):
        s=Scenario(seed,'mixed',m=4,l_side=3,k=3,q=2,phase_bits=1)
        p=np.vstack([np.zeros(s.dp),.5*np.eye(s.dp),-.5*np.eye(s.dp)])
        phases=((np.arange(512)[:,None]>>np.arange(9))&1)/2
        x=np.vstack([full(s,pp,phases) for pp in p])
        y=np.vstack([s.evaluate(xx) for xx in np.array_split(x,17)])
        for scope,ids in [('exhaustive',np.arange(len(x))),('uniform_1024',np.random.default_rng(seed+19).choice(len(x),1024,replace=False))]:
            a,b=exact(x[ids],y[ids],4);mixed=hv(b);shared=0.
            for j in range(len(p)):
                sub=ids[ids//512==j]
                if len(sub):
                    a,b=exact(x[sub],y[sub],4);shared=max(shared,hv(b))
            assert shared<=mixed+1e-10
            rows.append(dict(seed=seed,scope=scope,evaluated=len(ids),geometry_count=17,phase_count=512,K=4,shared_hv=shared,mixed_hv=mixed,retained_pct=100*shared/mixed))
            if scope=='exhaustive':star_shared,star_mixed=shared,mixed
        for method in ('grid-lineage','grid-pg','grid-adaptive'):
            achieved,calls,models=restricted_grid(seed,p,method,B=1024 if profile=='smoke' else 4096)
            star=star_mixed if method=='grid-adaptive' else star_shared
            assert achieved<=star+1e-8
            solver.append(dict(seed=seed,method=method,hv=achieved,optimum_same_lattice=star,relative_gap_pct=100*(1-achieved/star),exact_calls=calls,model_calls=models,charged=calls+16*models))
    sd=pd.DataFrame(solver);sd.to_csv(root/'finite_grid_solvers.csv',index=False)
    sd.groupby('method')[['hv','optimum_same_lattice','relative_gap_pct']].median().reset_index().to_csv(root/'finite_grid_solver_summary.csv',index=False)
    df=pd.DataFrame(rows);df.to_csv(root/'finite_grid_by_seed.csv',index=False)
    df.groupby('scope')[['shared_hv','mixed_hv','retained_pct']].median().reset_index().to_csv(root/'finite_grid_summary.csv',index=False)

def aging(root,meta,finished):
    """Illustrative normalized coefficient drift and non-oracle selector.
    Shared innovations across methods; fixed codebooks, no re-optimization.
    Initial state CSI is exact; refreshed mode estimates CSI at -30 dB.
    """
    rows=[]
    for j in meta['jobs']:
        if j['job_id'] not in finished or j['model_cost']!=16 or j['method'] not in ('de-lineage','de-pg','de-adaptive'):continue
        with np.load(root/'runs'/f"{j['job_id']}.npz",allow_pickle=False) as z:x=z['x'];y0=z['y']
        s=rician_scenario(j['config'],j['seed'])
        for drift_db in (-20,-10):
            r=np.random.default_rng(j['seed']+311000)
            attrs=('cd','br_coeff','ru');delta={a:np.zeros_like(getattr(s,a)) for a in attrs}
            def perturb(a):
                v=getattr(s,a)
                noise=crand(r,v.shape)
                return noise*np.linalg.norm(v)/max(np.sqrt(v.size),1e-12)
            for step in range(1,13):
                actual=copy.deepcopy(s);est=copy.deepcopy(s)
                for a in attrs:
                    delta[a]=.9*delta[a]+np.sqrt(1-.9**2)*perturb(a)*10**(drift_db/20)
                    setattr(actual,a,getattr(s,a)+delta[a]);setattr(est,a,getattr(actual,a)+perturb(a)*10**(-30/20))
                for mode,design,yp in [('frozen_csi',s,y0),('refreshed_estimated_csi',est,est.evaluate(x))]:
                    ya=true_eval(actual,design,x)
                    for rate in (.5,1.,1.5,2.,2.5,3.):
                        feasible=np.flatnonzero(yp[:,0]>=rate);admitted=bool(len(feasible))
                        if admitted:
                            i=feasible[np.argmax(yp[feasible,1])];success=bool(ya[i,0]>=rate);pred=float(yp[i,0]);actual_rate=float(ya[i,0]);power=float(ya[i,1])
                        else:success=False;pred=actual_rate=power=np.nan
                        rows.append(dict(seed=j['seed'],method=j['method'],drift_db=drift_db,step=step,mode=mode,request=rate,
                                         admitted=int(admitted),success=int(success),violation=int(admitted and not success),
                                         predicted_rate=pred,actual_rate=actual_rate,actual_illum=power,delivered_illum=power if success else 0.))
    if not rows:return
    df=pd.DataFrame(rows);df.to_csv(root/'aging_requests.csv',index=False)
    g=df.groupby(['seed','method','drift_db','mode','request']).agg(admission=('admitted','mean'),success=('success','mean'),admitted=('admitted','sum'),violations=('violation','sum'),delivered_illum=('delivered_illum','mean')).reset_index()
    g['violation_among_admitted']=g.violations/g.admitted.replace(0,np.nan)
    g.to_csv(root/'aging_by_seed.csv',index=False)
    g.groupby(['method','drift_db','mode','request'])[['admission','success','violation_among_admitted','delivered_illum']].median().reset_index().to_csv(root/'aging_summary.csv',index=False)

def movement_selection(root,meta,finished):
    """Cost-aware *selection* from a finite evaluated shortlist. Never claims
    global optimum. Shared is an explicit feasible candidate, as is HV-optimal
    mixed from each visited trajectory; radius-restricted DP adds alternatives.
    """
    rows=[]
    for seed in sorted({j['seed'] for j in meta['jobs']}):
        js={j['method']:j for j in meta['jobs'] if j['seed']==seed and j['model_cost']==16 and j['method'] in ('de-lineage','de-adaptive')}
        if len(js)!=2 or not all(j['job_id'] in finished for j in js.values()):continue
        s=rician_scenario(js['de-lineage']['config'],seed);K=js['de-lineage']['config']['K'];cand={}
        for method,j in js.items():
            with np.load(root/'runs'/f"{j['job_id']}.npz",allow_pickle=False) as z:
                for key in ('final','shared','mixed'):
                    a,b=(z['x'],z['y']) if key=='final' else (z[f'history_{key}_x'],z[f'history_{key}_y'])
                    cand[f'{method}/{key}']=(a,b)
        x=np.vstack([v[0] for v in cand.values()]);y=np.vstack([v[1] for v in cand.values()])
        anchors=np.unique(x[:,:s.dp],axis=0)
        for i,p in enumerate(anchors):
            d=s.span*np.linalg.norm((x[:,:s.dp]-p).reshape(-1,s.m,2),axis=2).max(1)
            for radius in (.02,.05,.1,.2,.4):
                ids=np.flatnonzero(d<=radius)
                if len(ids):cand[f'radius_{i}_{radius}']=exact(x[ids],y[ids],K)
        metrics={}
        for key,(a,b) in cand.items():
            p=s.span*a[:,:s.dp].reshape(-1,s.m,2);d=np.linalg.norm(p[:,None]-p[None,:],axis=2+1).max(2)
            mask=~np.eye(len(p),dtype=bool);d=d[mask] if mask.any() else np.zeros(1)
            metrics[key]=(hv(b),d)
        mixed=max((k for k in metrics if k.endswith('/mixed')),key=lambda k:metrics[k][0])
        shared='de-lineage/final'
        for velocity in (.002,.01,.05):
            for dwell in (10.,50.,100.,500.):
                score={k:h*float(np.maximum(0,1-d/(velocity*dwell)).mean()) for k,(h,d) in metrics.items()}
                winner=max(score,key=score.get);assert score[winner]>=score[shared]-1e-10
                rows.append(dict(seed=seed,velocity_lambda_ms=velocity,dwell_ms=dwell,shared_hv=metrics[shared][0],mixed_hv=metrics[mixed][0],shared_utility=score[shared],hv_selected_mixed_utility=score[mixed],cost_aware_utility=score[winner],selected_codebook=winner,shortlist_size=len(cand)))
    if rows:
        df=pd.DataFrame(rows);df.to_csv(root/'movement_cost_aware.csv',index=False)
        df.groupby(['velocity_lambda_ms','dwell_ms'])[['shared_utility','hv_selected_mixed_utility','cost_aware_utility']].median().reset_index().to_csv(root/'movement_cost_aware_summary.csv',index=False)
