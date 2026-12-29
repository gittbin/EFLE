"""Gate 3: Shared-variable Adaptive Geometry/recourse Evolution (SAGE).
CPU implementation; exact point-evaluation accounting for all algorithms.
"""
import argparse, csv, json, time
from pathlib import Path
import numpy as np
from gate1_core import (Scenario, nd_indices, hv, ranks_crowd, archive, metrics, selftest)
from gate2_core import (full, choose_codebook, hv_contribution, phase_step, phase_propose, discover, setcoevo, write_csv)

def repair(z,dp,bits=0):
    z=np.array(z,copy=True)
    z[:,:dp]=np.clip(z[:,:dp],-1.,1.)
    z[:,dp:]%=1.
    if bits:
        n=2**bits;z[:,dp:]=(np.round(z[:,dp:]*n)%n)/n
    return z

def diff(a,b,dp):
    d=a-b;d[...,dp:]=(d[...,dp:]+.5)%1-.5
    return d

def random_x(rng,n,dp,l,bits):
    x=rng.uniform(0,1,(n,dp+l));x[:,:dp]=2*x[:,:dp]-1
    return repair(x,dp,bits)

def de_prop(x,dp,bits,rng,neighbors=None):
    n,d=x.shape
    if neighbors is None:
        neighbors=np.broadcast_to(np.arange(n),(n,n))
    a=[]
    for i in range(n):
        pool=neighbors[i][neighbors[i]!=i]
        a.append(rng.choice(pool,3,replace=False))
    a=np.array(a)
    # DE/rand/1/bin on half the points, current-to-rand/1 on the remainder.
    r1,r2,r3=(x[a[:,k]] for k in range(3))
    f=rng.uniform(.35,.85,(n,1))
    rand=r1+f*diff(r2,r3,dp)
    cur=x+rng.uniform(.2,.8,(n,1))*diff(r1,x,dp)+f*diff(r2,r3,dp)
    mutant=np.where((rng.random(n)<.5)[:,None],rand,cur)
    mask=rng.random((n,d))<rng.choice([.2,.5,.9],(n,1))
    mask[np.arange(n),rng.integers(d,size=n)]=True
    trial=repair(np.where(mask,mutant,x),dp,bits)
    # Avoid no-op proposals; applies to every quantization-aware DE baseline.
    same=np.all(trial==x,axis=1)
    ii=np.flatnonzero(same)
    if len(ii):
        jj=rng.integers(d,size=len(ii))
        change=np.where(jj>=dp,(1/2**bits if bits else .08),.10)
        trial[ii,jj]+=rng.choice([-1,1],len(ii))*change
    return repair(trial,dp,bits)

def de_search(s,pop,batches,seed,p=None,init=None,mode='nsga'):
    """NSGA-II environmental selection with DE, or MOEA/D-DE.
    Quantized methods use exact discrete phenotype encoding and repair.
    """
    rng=np.random.default_rng(seed)
    dp=s.dp if p is None else 0
    evaluate=s.evaluate if p is None else lambda v:s.evaluate(full(s,p,v))
    x=random_x(rng,pop,dp,s.l,s.phase_bits)
    if init is not None:
        n=min(len(init),pop);x[:n]=repair(init[:n],dp,s.phase_bits)
    y=evaluate(x);ax,ay=archive(x[:0],y[:0],x,y)
    if mode=='moead':
        w=np.column_stack([np.linspace(.01,.99,pop),np.linspace(.99,.01,pop)])
        neigh=np.argsort(np.abs(w[:,0,None]-w[None,:,0]),axis=1)[:,:min(pop,12)]
        ideal=y.max(0);nadir=y.min(0)
    for _ in range(1,batches):
        child=de_prop(x,dp,s.phase_bits,rng,neigh if mode=='moead' else None)
        cf=evaluate(child);ax,ay=archive(ax,ay,child,cf)
        if mode=='nsga':
            xx=np.concatenate([x,child]);yy=np.concatenate([y,cf])
            r,c=ranks_crowd(yy);ids=np.lexsort((-c,r))[:pop];x,y=xx[ids],yy[ids]
        else:
            ideal=np.maximum(ideal,cf.max(0));nadir=np.minimum(nadir,cf.min(0))
            scale=np.maximum(ideal-nadir,1e-9)
            # Tchebycheff scalarization, at most two neighborhood replacements.
            for i in rng.permutation(pop):
                js=neigh[i]
                old=np.max(w[js]*(ideal-y[js])/scale,axis=1)
                new=np.max(w[js]*(ideal-cf[i])/scale,axis=1)
                sub=js[np.argsort(new-old)[:2]]
                good=sub[np.max(w[sub]*(ideal-cf[i])/scale,axis=1)<np.max(w[sub]*(ideal-y[sub])/scale,axis=1)]
                x[good]=child[i];y[good]=cf[i]
    return (ax,ay) if p is None else (full(s,p,ax),ay)

def common_init(s,pop,batches,seed):
    rng=np.random.default_rng(seed+30371)
    x,y=de_search(s,pop,batches//3,seed)
    order=np.argsort(y[:,0]);idx=order[np.rint(np.linspace(0,len(order)-1,4)).astype(int)]
    anchors=order[np.rint(np.linspace(0,len(order)-1,min(len(order),pop//2))).astype(int)]
    cand=[]
    for i in idx:
        p=x[i,:s.dp].copy()
        init=np.vstack([x[i,s.dp:],x[anchors,s.dp:]])
        xx,yy=de_search(s,pop,batches//24,int(rng.integers(2**31)),p,init)
        v,f=choose_codebook(xx[:,s.dp:],yy,pop);cand.append((p,v,f))
    return max(cand,key=lambda a:hv(a[2]))

def matched_gate2(s,pop,batches,seed,move=True):
    """Gate 2 alternation and phase variation, with stronger common
    quantization-aware initialization used by SAGE."""
    p,v,y=common_init(s,pop,batches,seed)
    rg=np.random.default_rng(seed+931);rp=np.random.default_rng(seed+821);sigma=.1
    for cyc in range(batches//24):
        scale=.12-(.095*cyc/max(1,batches//24-1))
        if move:
            probe=v[np.resize(np.arange(len(v)),pop)]
            d=rg.normal(size=(2,s.dp));d*=np.sqrt(s.dp)/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-10)
            ps=[np.clip(p+sign*sigma*j,-1,1) for j in d for sign in (-1,1)]
            ff=s.evaluate(np.concatenate([full(s,pp,probe) for pp in ps])).reshape(4,pop,2)
            b=np.argmax([hv(q) for q in ff])
            if hv(ff[b])>hv(y):p=ps[b];v,y=choose_codebook(probe,ff[b],pop);sigma=min(.22,sigma*1.1)
            else:sigma=max(.012,sigma*.8)
        else:
            for _ in range(4):v,y=phase_step(s,p,v,y,pop,rp,scale,pop)
        for _ in range(8):v,y=phase_step(s,p,v,y,pop,rp,scale,pop)
    return full(s,p,v),y

OPS=('sparse','block','local_de','direction_memory','gate2_mix')
class AdaptiveCodebook:
    """Mixed recourse operators. Credit from exclusive HV contributions of
    surviving new solutions, per proposal, with an exploration floor."""
    def __init__(self,seed,adaptive=True,include_mix=False):
        self.rng=np.random.default_rng(seed);self.adaptive=adaptive;self.include_mix=include_mix
        self.nop=5 if include_mix else 4
        self.credits=np.full(self.nop,1e-4);self.memory=[];self.sigmas=np.array([.055,.085,.11,.065,.08])
        self.used=np.zeros(self.nop,int);self.accept=np.zeros(self.nop,int)
    def phase(self,s,p,v,y,pop,progress=.5):
        rg=self.rng;n,l=v.shape
        probs=(.40/self.nop+.60*self.credits/max(self.credits.sum(),1e-30)) if self.adaptive else np.full(self.nop,1/self.nop)
        if self.include_mix:
            probs*=.6;probs[-1]+=.4
        labels=rg.choice(self.nop,pop,p=probs)
        order=np.argsort(y[:,0]);idx=np.rint(np.linspace(0,n-1,pop)).astype(int);rg.shuffle(idx)
        a=v[order[idx]];child=a.copy()
        mixed=phase_propose(v,y,pop,rg,s.phase_bits,.12-.095*progress) if self.include_mix else None
        for i,op in enumerate(labels):
            k=int(idx[i]);masks=np.zeros(l,bool)
            if op==4:
                child[i]=mixed[i];continue
            if op==0:
                sz=min(l,int(rg.choice([1,2,4],p=[.55,.30,.15])))
                masks[rg.choice(l,sz,replace=False)]=True
                d=rg.normal(0,self.sigmas[op],l)
            elif op==1:
                sz=min(l,max(2,int(rg.choice([np.sqrt(l),2*np.sqrt(l)]))))
                masks[rg.choice(l,sz,replace=False)]=True
                d=rg.normal(0,self.sigmas[op],l)
            elif op==2 and n>=3:
                near=np.arange(max(0,k-max(2,n//6)),min(n,k+max(2,n//6)+1))
                b,c=rg.choice(near,2,replace=False)
                d=rg.uniform(.3,.8)*diff(v[order[b]],v[order[c]],0)
                masks=rg.random(l)<rg.choice([.2,.6,.9])
                if rg.random()<.35:d+=rg.normal(0,.035,l)
            elif op==3 and self.memory:
                d=self.memory[int(rg.integers(len(self.memory)))].copy()*rg.uniform(.6,1.4)
                if rg.random()<.15:d=-d
                masks=rg.random(l)<.8
            else:
                masks[rg.choice(l,min(l,max(1,int(np.sqrt(l)))),replace=False)]=True
                d=rg.normal(0,self.sigmas[op],l)
            if not masks.any():masks[int(rg.integers(l))]=True
            if s.phase_bits:
                step=1/2**s.phase_bits
                # round signed steps, ensuring nonzero on selected sparse coordinates.
                d=np.sign(d)*np.maximum(1,np.rint(np.abs(d)/step))*step
                d[d==0]=step
            child[i]=a[i]+masks*d
        child=repair(child,0,s.phase_bits)
        f=s.evaluate(full(s,p,child));z=np.concatenate([v,child]);g=np.concatenate([y,f])
        ids=nd_indices(g)
        # Credit only new, nondominated outcomes, divided by allocated sample count.
        contribution=hv_contribution(g[ids])
        new=ids>=len(v);total=np.zeros(self.nop);counts=np.bincount(labels,minlength=self.nop)
        if np.any(new):
            jj=ids[new]-len(v);cc=np.maximum(contribution[new],0)
            for j,c in zip(jj,cc):total[labels[j]]+=c
            # retain useful actual circular variation directions for reuse.
            rank=jj[np.argsort(-cc)[:min(4,len(jj))]]
            for j in rank:
                direction=diff(child[j],a[j],0)
                if np.linalg.norm(direction)>1e-10:self.memory.append(direction)
            self.memory=self.memory[-64:]
            self.accept+=np.bincount(labels[jj],minlength=self.nop)
        self.used+=counts
        base=max(hv(y),1e-12)
        nz=counts>0
        reward=np.divide(total,base*np.maximum(counts,1))
        if self.adaptive:
            self.credits[nz]=.80*self.credits[nz]+.20*np.maximum(reward[nz],1e-12)
        vv,yy=choose_codebook(z,g,pop)
        # Greedy truncation may occasionally lose incumbent HV: retain incumbent.
        return (vv,yy) if hv(yy)>=hv(y)-1e-12 else (v,y)

def geom_step(s,p,v,y,pop,rng,sigma,sketch=True):
    """Rank antithetic shared-block mutations on a shared HV coreset.
    Validate winner on entire codebook, accept only exact full-set HV gain.
    3 batches with sketch, 4 without; all evaluations explicitly counted."""
    d=rng.normal(size=(2,s.dp));d*=np.sqrt(s.dp)/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-10)
    ps=[np.clip(p+sign*sigma*j,-1,1) for j in d for sign in (-1,1)]
    if sketch:
        assert pop%2==0
        probe,_=choose_codebook(v,y,pop//2);probe=probe[np.resize(np.arange(len(probe)),pop//2)]
        f=s.evaluate(np.concatenate([full(s,pp,probe) for pp in ps])).reshape(4,pop//2,2)
        b=int(np.argmax([hv(q) for q in f]))
        v0=v[np.resize(np.arange(len(v)),pop)];f0=s.evaluate(full(s,ps[b],v0))
        cost=3
    else:
        v0=v[np.resize(np.arange(len(v)),pop)]
        f=s.evaluate(np.concatenate([full(s,pp,v0) for pp in ps])).reshape(4,pop,2)
        b=int(np.argmax([hv(q) for q in f]));f0=f[b];cost=4
    if hv(f0)>hv(y)+1e-12:
        vv,yy=choose_codebook(v0,f0,pop)
        return ps[b],vv,yy,min(.22,sigma*1.13),True,cost
    return p,v,y,max(.012,sigma*.82),False,cost

def sage(s,pop,batches,seed,adaptive=True,sketch=True,move=True,allocate=True,track=False,old_init=False,include_mix=False):
    """SAGE: shared-variable codebook search with adaptive operator credit,
    geometry coreset/full verification and gain-per-call block scheduling."""
    start=s.evals
    p,v,y=discover(s,pop,batches,seed,np.random.default_rng(seed+30371)) if old_init else common_init(s,pop,batches,seed)
    rp=AdaptiveCodebook(seed+821,adaptive,include_mix);rg=np.random.default_rng(seed+931)
    sigma=.10;budget=batches//2;spent=0;last_geom=-10
    # smoothed relative gains per batch; prioritize recourse exploration initially.
    gain=np.array([.003,.003]);actions=np.zeros(2,int)
    h=[dict(evals=s.evals-start,hv=hv(y),stage='initial',accepted=0,**{f'credit_{n}':rp.credits[i] for i,n in enumerate(OPS[:rp.nop])})]
    while spent<budget:
        old=hv(y);costg=3 if sketch else 4
        # exploration floor and recency guard; avoid starvation of geometry.
        if allocate:
            propensity=np.clip(gain[1]/max(gain.sum(),1e-30),.10,.40)
            do_geom=move and spent+costg<=budget and (spent-last_geom>=12 or (spent-last_geom>=3 and rg.random()<propensity))
        else:
            do_geom=move and spent+costg<=budget and spent-last_geom>=12
        if do_geom:
            p,v,y,sigma,accepted,cost=geom_step(s,p,v,y,pop,rg,sigma,sketch)
            last_geom=spent;stage='geometry';a=1
        else:
            v,y=rp.phase(s,p,v,y,pop,spent/max(1,budget));cost=1;accepted=hv(y)>old+1e-12;stage='phase';a=0
        spent+=cost;actions[a]+=1
        gain[a]=.8*gain[a]+.2*max(0.,(hv(y)-old)/max(old,1e-12)/cost)
        h.append(dict(evals=s.evals-start,hv=hv(y),stage=stage,accepted=int(accepted),**{f'credit_{n}':rp.credits[i] for i,n in enumerate(OPS[:rp.nop])}))
    assert s.evals-start==pop*batches
    assert np.all(np.diff([r['hv'] for r in h])>=-1e-8)
    return (full(s,p,v),y,h) if track else (full(s,p,v),y)

class SharedBenchmark:
    """Controlled two-objective shared/recourse test. Analytically attainable
    reference, not a standard published benchmark; constructed to test mechanism.
    """
    def __init__(self,seed,profile='linked',l=36,phase_bits=0):
        rng=np.random.default_rng(seed)
        self.dp=8;self.l=l;self.phase_bits=phase_bits;self.evals=0
        self.centers=np.zeros((4,2));self.pstar=rng.uniform(-.7,.7,self.dp)
        self.bias=rng.uniform(0,1,l-1);self.freq=rng.integers(1,4,l-1)
        self.link=rng.normal(0,.25,(self.dp,l-1)) if profile=='linked' else np.zeros((self.dp,l-1))
        self.profile=profile
    def evaluate(self,x):
        self.evals+=len(x)
        p=x[:,:self.dp];v=repair(x[:,self.dp:],0,self.phase_bits);t=v[:,0]
        target=(self.bias[None,:]+t[:,None]*self.freq[None,:]+(p-self.pstar)@self.link)%1
        if self.phase_bits:
            n=2**self.phase_bits;target=np.round(target*n)%n/n
        d=diff(v[:,1:],target,0)
        geom=np.mean((p-self.pstar)**2,axis=1)
        penalty=2.5*geom+7.0*np.mean(np.sin(np.pi*d)**2,axis=1)
        quality=np.exp(-penalty)
        return quality[:,None]*np.column_stack([.10+.90*t,1.-.90*t*t])
    def true_front(self):
        t=np.arange(2**self.phase_bits)/2**self.phase_bits if self.phase_bits else np.linspace(0,1,3001,endpoint=False)
        return np.column_stack([.10+.90*t,1.-.90*t*t])

METHODS=('joint_de','moead_de','gate2_matched','frozen_matched','sage_static','sage','joint_de_ref')
def run_case(job):
    profile,seed,pop,batches,l_side,bits,ref_mult,synthetic,methods,out=job
    s=SharedBenchmark(seed,profile,l_side*l_side,bits) if synthetic else Scenario(seed,profile,phase_bits=bits,l_side=l_side)
    as_=seed+17000;res={};meta={};hist=[]
    for name in methods:
        start=s.evals;t=time.perf_counter()
        if name=='joint_nsga':
            from gate1_core import joint
            x,y=joint(s,pop,batches,as_)
        elif name=='joint_de':x,y=de_search(s,pop,batches,as_)
        elif name=='moead_de':x,y=de_search(s,pop,batches,as_,mode='moead')
        elif name=='gate2_matched':x,y=matched_gate2(s,pop,batches,as_)
        elif name=='frozen_matched':x,y=matched_gate2(s,pop,batches,as_,False)
        elif name=='gate2_original':x,y=setcoevo(s,pop,batches,as_)
        elif name=='sage_static':x,y,hh=sage(s,pop,batches,as_,adaptive=False,sketch=True,allocate=False,track=True)
        elif name=='sage_no_sketch':x,y,hh=sage(s,pop,batches,as_,sketch=False,track=True)
        elif name=='sage_no_adapt':x,y,hh=sage(s,pop,batches,as_,adaptive=False,track=True)
        elif name=='sage_frozen':x,y,hh=sage(s,pop,batches,as_,move=False,track=True)
        elif name=='sage':x,y,hh=sage(s,pop,batches,as_,track=True)
        elif name=='sage_v2':x,y,hh=sage(s,pop,batches,as_,track=True,old_init=not bool(bits),include_mix=True)
        elif name=='sage_v2_static':x,y,hh=sage(s,pop,batches,as_,adaptive=False,allocate=False,track=True,old_init=not bool(bits),include_mix=True)
        elif name=='sage_v2_full':x,y,hh=sage(s,pop,batches,as_,sketch=False,track=True,old_init=not bool(bits),include_mix=True)
        elif name=='sage_v2_frozen':x,y,hh=sage(s,pop,batches,as_,move=False,track=True,old_init=not bool(bits),include_mix=True)
        elif name.startswith('niche'):
            from niche_es import niche
            mode=('de_original' if bits else 'original') if name.startswith('niche_orig') else 'race'
            x,y,hh=niche(s,pop,batches,as_,mode,geometry=not name.endswith('frozen'),mix=not name.endswith('pure'),track=True)
        elif name=='joint_de_ref':x,y=de_search(s,pop,batches*ref_mult,as_+999)
        else:raise ValueError(name)
        if name.startswith(('sage','niche')):
            for h in hh:
                for op in OPS:h.setdefault(f'credit_{op}',0.)
                hist.append(dict(profile=profile,seed=seed,method=name,**h))
        expected=pop*batches*(ref_mult if name=='joint_de_ref' else 1)
        assert s.evals-start==expected,(name,s.evals-start,expected)
        assert len(nd_indices(y))==len(y) and np.isfinite(y).all()
        if not name.startswith(('joint','moead')):assert np.max(np.ptp(x[:,:s.dp],axis=0))<1e-12
        res[name]=(x,y);meta[name]=dict(evaluations=expected,seconds=time.perf_counter()-t)
    pooled=np.concatenate([v[1] for v in res.values()]);ref=pooled[nd_indices(pooled)]
    if synthetic:ref=s.true_front()
    rows=[]
    for name,(x,y) in res.items():
        _,capped=choose_codebook(x,y,pop)
        row=dict(profile=profile,seed=seed,method=name,**meta[name],**metrics(y,ref))
        row['hv_capped_ratio']=hv(capped)/max(hv(ref),1e-12);rows.append(row)
        np.savez_compressed(Path(out)/f'{profile}_{seed}_{name}.npz',x=x,y=y,reference=ref)
    print(profile,seed,' '.join(f"{r['method']}={r['hv_ratio']:.3f}" for r in rows),flush=True)
    return rows,hist

def run(out='results',seeds=4,pop=48,batches=120,profiles=('mixed','ris_dominant'),
        phase_bits=0,base_seed=117117,l_side=6,ref_mult=3,synthetic=False,methods=METHODS,workers=1):
    assert batches%24==0 and pop%2==0
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    cfg=dict(seeds=seeds,pop=pop,batches=batches,profiles=list(profiles),phase_bits=phase_bits,
        base_seed=base_seed,l_side=l_side,ref_mult=ref_mult,synthetic=synthetic,methods=list(methods),workers=workers)
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
    jobs=[(p,base_seed+i,pop,batches,l_side,phase_bits,ref_mult,synthetic,methods,str(out)) for p in profiles for i in range(seeds)]
    rows=[];hist=[]
    if workers>1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for a,b in pool.map(run_case,jobs):rows+=a;hist+=b;write_csv(out/'metrics.csv',rows);write_csv(out/'history.csv',hist)
    else:
        for job in jobs:
            a,b=run_case(job);rows+=a;hist+=b;write_csv(out/'metrics.csv',rows);write_csv(out/'history.csv',hist)
    sm=[];paired=[]
    for p in profiles:
      for name in methods:
        r=[x for x in rows if x['profile']==p and x['method']==name];z=np.array([x['hv_ratio'] for x in r])
        sm.append(dict(profile=p,method=name,n=len(r),hv_mean=z.mean(),hv_std=z.std(ddof=1) if len(r)>1 else 0,
            hv_median=np.median(z),hv_cap_mean=np.mean([x['hv_capped_ratio'] for x in r]),
            coverage_mean=np.mean([x['eps05_coverage'] for x in r]),epsilon_mean=np.mean([x['eps_additive'] for x in r]),evaluations=r[0]['evaluations']))
      for i in range(seeds):
        vals={r['method']:r for r in rows if r['profile']==p and r['seed']==base_seed+i}
        target='niche_orig' if 'niche_orig' in vals else ('niche_race' if 'niche_race' in vals else ('sage_v2' if 'sage_v2' in vals else 'sage'))
        if target in vals:
            paired.append(dict(profile=p,seed=base_seed+i,target=target,sage_hv_ratio=vals[target]['hv_ratio'],**{
                f'ratio_vs_{m}':vals[target]['hv']/max(vals[m]['hv'],1e-12) for m in methods if m!=target}))
    write_csv(out/'summary.csv',sm);write_csv(out/'paired.csv',paired)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,len(profiles),figsize=(6*len(profiles),4.8),squeeze=False)
    for ax,p in zip(axs[0],profiles):
        rr=[r for r in sm if r['profile']==p]
        ax.bar(np.arange(len(rr)),[r['hv_mean'] for r in rr],yerr=[r['hv_std'] for r in rr],capsize=3,color=['#167c70' if r['method'] in ('sage','sage_v2','niche_race','niche_orig') else '#8094ad' for r in rr])
        ax.set_xticks(np.arange(len(rr)),[r['method'].replace('_','\n') for r in rr],fontsize=8);ax.set_ylim(0,1.12);ax.set_title(p);ax.set_ylabel('HV / reference HV');ax.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(out/'hv.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,len(profiles),figsize=(6*len(profiles),4.5),squeeze=False)
    for ax,p in zip(axs[0],profiles):
        for m in methods:
            z=np.load(out/f'{p}_{base_seed}_{m}.npz');y=z['y'];o=np.argsort(y[:,0]);ax.plot(y[o,0],y[o,1],'.-',label=m,lw=1,ms=3)
        ax.set_title(p);ax.set_xlabel('Objective 1 (max)');ax.set_ylabel('Objective 2 (max)');ax.legend(fontsize=7);ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'fronts.png',dpi=160);plt.close(fig)
    return sm

def test():
    selftest()
    for bits in (0,2):
        for name in ('nsga','moead'):
            s=Scenario(1,phase_bits=bits);x,y=de_search(s,16,3,12,mode=name)
            assert s.evals==48
        s=Scenario(1,phase_bits=bits);x,y,h=sage(s,24,24,12,track=True)
        assert s.evals==576
        if bits:assert np.allclose(x[:,s.dp:]*2**bits,np.round(x[:,s.dp:]*2**bits))
        b=SharedBenchmark(1,'linked',l=36,phase_bits=bits)
        t=np.array([.25,.5,.75]);p=np.broadcast_to(b.pstar,(len(t),b.dp));v=(b.bias[None,:]+t[:,None]*b.freq)%1
        if bits:v=np.round(v*2**bits)%2**bits/2**bits
        x=np.concatenate([p,t[:,None],v],axis=1);y=b.evaluate(x)
        assert np.allclose(y,np.column_stack([.1+.9*t,1-.9*t*t]))
    print('Gate3 unit tests passed.',flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',default='results');a.add_argument('--seeds',type=int,default=4)
    a.add_argument('--pop',type=int,default=48);a.add_argument('--batches',type=int,default=120)
    a.add_argument('--profiles',nargs='+',default=['mixed','ris_dominant']);a.add_argument('--phase-bits',type=int,default=0)
    a.add_argument('--base-seed',type=int,default=117117);a.add_argument('--l-side',type=int,default=6)
    a.add_argument('--ref-mult',type=int,default=3);a.add_argument('--synthetic',action='store_true')
    a.add_argument('--methods',nargs='+',default=list(METHODS));a.add_argument('--workers',type=int,default=1);a.add_argument('--test-only',action='store_true')
    kw=vars(a.parse_args());t=kw.pop('test_only');test()
    if not t:run(**kw)
