"""Gate 2: Pareto-generating geometry/codebook co-evolution.
All methods use Gate 1's verified simulator. Fixed-geometry codebooks retain
a single feasible geometry; geometry changes occur only in offline search.
"""
import argparse, csv, json, time
from pathlib import Path
import numpy as np
from gate1_core import (Scenario, nd_indices, hv, ranks_crowd, archive, nsga,
    fixed, joint, freeze_joint, transfer_race, metrics, selftest)

def full(s,p,v):
    return np.concatenate((np.broadcast_to(p,(len(v),s.dp)),v),axis=1)

def hv_contribution(f):
    # exclusive 2D contribution for mutually non-dominated front.
    order=np.argsort(f[:,0]); g=f[order]
    dx=np.diff(np.r_[0.,g[:,0]])
    dy=g[:,1]-np.r_[g[1:,1],0.]
    result=np.empty(len(f)); result[order]=dx*dy
    return result

def choose_codebook(v,y,k):
    # Greedily remove smallest HV contribution, preserving useful endpoints.
    # Exact selected HV for this subset; all vectors remain actually evaluated.
    ids=nd_indices(y)
    while len(ids)>k:
        contribution=hv_contribution(y[ids])
        order=np.argsort(y[ids,0])
        if len(ids)>2:
            contribution[order[[0,-1]]]=np.inf
        ids=np.delete(ids,int(np.argmin(contribution)))
    return v[ids],y[ids]

def phase_propose(v,y,pop,rng,phase_bits=0,scale=.10):
    # Sample from the codebook in approx evenly spaced objective-order;
    # local mixing and wrapped phase perturbations.
    order=np.argsort(y[:,0])
    n=len(v); l=v.shape[1]
    idx=np.rint(np.linspace(0,n-1,pop)).astype(int);rng.shuffle(idx)
    a=v[order[idx]]
    near=np.clip(idx+rng.integers(-max(1,n//5),max(1,n//5)+1,pop),0,n-1)
    b=v[order[near]]
    delta=(b-a+.5)%1-.5
    mask=rng.random((pop,1))<.35
    child=a+mask*rng.uniform(-.25,.8,(pop,1))*delta
    # heterogeneous step sizes promote both local refinement and phase exploration
    steps=rng.choice([.35,1.,2.],size=(pop,1),p=[.3,.5,.2])*scale
    active=rng.random((pop,l))<.25
    active[np.arange(pop),rng.integers(l,size=pop)]=True
    if phase_bits:
        increment=1./2**phase_bits
        child+=active*rng.choice([-1.,1.],size=(pop,l))*increment
        child=np.round(child/increment)*increment
    else:
        child+=active*rng.normal(size=(pop,l))*steps
    # occasional larger mutation independent of crossover
    jump=rng.random(pop)<.05
    child[jump]+=rng.normal(0,.25,(int(jump.sum()),l))
    return child%1.

def phase_step(s,p,v,y,pop,rng,scale,cap):
    w=phase_propose(v,y,pop,rng,s.phase_bits,scale)
    f=s.evaluate(full(s,p,w))
    return choose_codebook(np.concatenate([v,w]),np.concatenate([y,f]),cap)

def discover(s,pop,batches,seed,rng):
    """Discovery then phase transfer screening. Exactly 1/3 + 1/6 budget."""
    assert batches%24==0
    x,y=joint(s,pop,batches//3,seed)
    order=np.argsort(y[:,0])
    idx=order[np.rint(np.linspace(0,len(order)-1,4)).astype(int)]
    anchors=order[np.rint(np.linspace(0,len(order)-1,min(len(order),pop//2))).astype(int)]
    cand=[]
    for j,i in enumerate(idx):
        p=x[i,:s.dp].copy()
        init=np.vstack([x[i,s.dp:],x[anchors,s.dp:]])
        xx,yy=fixed(s,p,pop,batches//24,int(rng.integers(2**31)),init)
        v,f=choose_codebook(xx[:,s.dp:],yy,pop)
        cand.append((p,v,f))
    return max(cand,key=lambda a:hv(a[2]))

def setcoevo(s,pop,batches,seed,move=True,track=False):
    """Codebook-conditioned geometry evolution, initialized from a joint front.
    50% initialization; remaining 50% alternates phase offspring and shared
    geometry mutation. Four candidates are evaluated per geometry round:
    antithetic perturbations on two random directions. All must evaluate the
    same codebook (padded with actual phase proposals to a complete batch).
    Accept only if full stored capped-front HV increases.
    """
    assert batches%24==0 and batches>=24
    rng=np.random.default_rng(seed+30371)
    start=s.evals
    p,v,y=discover(s,pop,batches,seed,rng)
    phase_rng=np.random.default_rng(seed+821)
    geom_rng=np.random.default_rng(seed+931)
    sigma=.10
    history=[dict(evals=s.evals-start,hv=hv(y),stage='initial',accepted=0,sigma=sigma)]
    remaining=batches//2
    # cycle: 4 geometry batches + 8 phase batches (in frozen control, 12 phase batches)
    for cycle in range(remaining//12):
        progress=cycle/max(1,remaining//12-1)
        scale=.12*(1-progress)+.025*progress
        if move:
            # All trial geometries use the same RIS phase portfolio.
            # Fill unused slots with deterministic repeats; duplicates are
            # charged to evaluation budget and collapsed in archive.
            ids=np.resize(np.arange(len(v)),pop)
            probe=v[ids]
            directions=geom_rng.normal(size=(2,s.dp));directions/=np.maximum(np.linalg.norm(directions,axis=1,keepdims=True),1e-12)
            directions*=np.sqrt(s.dp)
            proposals=[np.clip(p+sign*sigma*d,-1,1) for d in directions for sign in (-1,1)]
            f=s.evaluate(np.concatenate([full(s,pp,probe) for pp in proposals],axis=0)).reshape(4,pop,2)
            best=int(np.argmax([hv(q) for q in f]))
            moved=hv(f[best])>hv(y)+1e-12
            if moved:
                p=proposals[best];v,y=choose_codebook(probe,f[best],pop)
                sigma=min(.22,sigma*1.10)
            else:sigma=max(.012,sigma*.80)
            history.append(dict(evals=s.evals-start,hv=hv(y),stage='geometry',accepted=int(moved),sigma=sigma))
        else:
            for _ in range(4):v,y=phase_step(s,p,v,y,pop,phase_rng,scale,pop)
        for _ in range(8):v,y=phase_step(s,p,v,y,pop,phase_rng,scale,pop)
        history.append(dict(evals=s.evals-start,hv=hv(y),stage='phase',accepted=0,sigma=sigma))
    assert s.evals-start==pop*batches
    x=full(s,p,v)
    assert np.max(np.ptp(x[:,:s.dp],axis=0))==0.
    assert np.all(np.diff([h['hv'] for h in history])>=-1e-8)
    return (x,y,history) if track else (x,y)

def phase_only_center(s,pop,batches,seed):
    return fixed(s,np.zeros(s.dp),pop,batches,seed)

def write_csv(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

METHODS=('joint','freeze_joint','transfer_race','setcoevo_frozen','setcoevo','joint_reference')

def run_gate2(out='results',seeds=5,pop=48,batches=120,
              profiles=('mixed','ris_dominant'),phase_bits=0,base_seed=57117,ref_mult=3,
              l_side=4):
    assert batches%24==0 and batches>=24
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    cfg=dict(seeds=seeds,pop=pop,batches=batches,profiles=list(profiles),phase_bits=phase_bits,
             base_seed=base_seed,ref_mult=ref_mult,l_side=l_side)
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
    all_rows=[];hist=[];paired=[]; examples={}
    for profile in profiles:
      for i in range(seeds):
        seed=base_seed+i;as_=base_seed+10000+i*100
        s=Scenario(seed,profile,phase_bits=phase_bits,l_side=l_side)
        results={};wall={}
        for name in METHODS:
            before=s.evals;t=time.perf_counter()
            if name=='joint':x,y=joint(s,pop,batches,as_)
            elif name=='freeze_joint':x,y,_=freeze_joint(s,pop,batches,as_)
            elif name=='transfer_race':x,y,_=transfer_race(s,pop,batches,as_)
            elif name.startswith('setcoevo'):
                x,y,h=setcoevo(s,pop,batches,as_,name=='setcoevo',True)
                hist.extend(dict(profile=profile,seed=seed,method=name,**r) for r in h)
            else:x,y=joint(s,pop,batches*ref_mult,as_+999)
            expected=pop*batches*(ref_mult if name=='joint_reference' else 1)
            assert s.evals-before==expected,(name,s.evals-before,expected)
            assert len(nd_indices(y))==len(y)
            assert np.max(np.abs(x[:,:s.dp]))<=1+1e-10
            if name not in ('joint','joint_reference'):assert np.max(np.ptp(x[:,:s.dp],axis=0))<1e-12
            results[name]=(x,y);wall[name]=time.perf_counter()-t
        ref=np.concatenate([y for x,y in results.values()]);ref=ref[nd_indices(ref)]
        vals={}
        for name,(x,y) in results.items():
            row=dict(profile=profile,seed=seed,method=name,
                 evaluations=pop*batches*(ref_mult if name=='joint_reference' else 1),seconds=wall[name])|metrics(y,ref)
            # Fixed cap comparison to rule out HV improvements due only to more stored solutions.
            _,cap_y=choose_codebook(x,y,pop)
            row['hv_capped_ratio']=hv(cap_y)/max(hv(ref),1e-12)
            vals[name]=row;all_rows.append(row)
            np.savez_compressed(out/f'{profile}_{seed}_{name}.npz',x=x,y=y,pooled_reference=ref,centers=s.centers)
        p=dict(profile=profile,seed=seed)
        for n in ('joint','freeze_joint','transfer_race','setcoevo_frozen'):
            p[f'ratio_vs_{n}']=vals['setcoevo']['hv']/max(vals[n]['hv'],1e-12)
        p['setcoevo_hv_ref']=vals['setcoevo']['hv_ratio'];p['setcoevo_eps05_coverage']=vals['setcoevo']['eps05_coverage']
        paired.append(p)
        if i==0:examples[profile]=results
        print(profile,seed,' '.join(f'{n}={v["hv_ratio"]:.3f}' for n,v in vals.items()),flush=True)
        # incremental checkpoint after each matched case
        write_csv(out/'metrics.csv',all_rows);write_csv(out/'history.csv',hist);write_csv(out/'paired.csv',paired)
    summary=[]
    for profile in profiles:
      for name in METHODS:
        r=[v for v in all_rows if v['profile']==profile and v['method']==name]
        q=np.array([v['hv_ratio'] for v in r])
        summary.append(dict(profile=profile,method=name,n=len(r),evals=r[0]['evaluations'],
          hv_mean=q.mean(),hv_std=q.std(ddof=1) if len(q)>1 else 0.,hv_median=np.median(q),
          capped_hv_mean=np.mean([v['hv_capped_ratio'] for v in r]),
          coverage_mean=np.mean([v['eps05_coverage'] for v in r]),epsilon_mean=np.mean([v['eps_additive'] for v in r]),
          seconds_mean=np.mean([v['seconds'] for v in r])))
    write_csv(out/'summary.csv',summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=dict(joint='#24354b',freeze_joint='#a1a1aa',transfer_race='#c69231',
                setcoevo_frozen='#8b5cf6',setcoevo='#167c70',joint_reference='#d65b39')
    fig,axs=plt.subplots(1,len(profiles),figsize=(6*len(profiles),4.7),squeeze=False)
    for ax,(profile,rs) in zip(axs[0],examples.items()):
        for name,(x,y) in rs.items():
            ids=np.argsort(y[:,0]);ax.plot(y[ids,0],y[ids,1],'.-',label=name.replace('_',' '),color=colors[name],lw=1,ms=3)
        ax.set(xlabel='Worst-user rate (bit/s/Hz)',ylabel='Worst-target illumination (normalized power)',title=profile.replace('_',' '));ax.grid(alpha=.2)
    axs[0,-1].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'pareto_examples.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(1,len(profiles),figsize=(6*len(profiles),4.6),squeeze=False)
    for ax,profile in zip(axs[0],profiles):
        row=[r for r in summary if r['profile']==profile]
        ax.bar(np.arange(len(row)),[r['hv_mean'] for r in row],yerr=[r['hv_std'] for r in row],capsize=3,color=[colors[r['method']] for r in row])
        ax.set_xticks(np.arange(len(row)),[r['method'].replace('_','\n') for r in row],fontsize=8);ax.set_ylim(0,1.1);ax.grid(axis='y',alpha=.2)
        ax.set(ylabel='HV / pooled sampled reference HV',title=profile.replace('_',' '))
    fig.tight_layout();fig.savefig(out/'hv_comparison.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(1,len(profiles),figsize=(6*len(profiles),4.4),squeeze=False)
    for ax,profile in zip(axs[0],profiles):
        for name in ('setcoevo','setcoevo_frozen'):
            rows=[r for r in hist if r['profile']==profile and r['method']==name and r['seed']==base_seed]
            ax.plot([r['evals'] for r in rows],[r['hv'] for r in rows],'.-',label=name,color=colors[name])
        ax.set(xlabel='Cumulative channel evaluations',ylabel='Codebook HV',title=profile.replace('_',' '));ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(out/'codebook_progress.png',dpi=170);plt.close(fig)
    return summary

def gate2_selftest():
    selftest()
    rng=np.random.default_rng(7)
    a=np.array([[1.,3.],[2.,2.],[3.,1.]])
    assert np.allclose(hv_contribution(a),[1,1,1])
    v,f=choose_codebook(rng.random((3,4)),a,2)
    assert len(f)==2 and np.allclose(f[np.argsort(f[:,0])],a[[0,2]])
    for bits in (0,2):
        s=Scenario(4,phase_bits=bits)
        x,y,h=setcoevo(s,24,24,123,True,True)
        assert s.evals==24*24 and len(y)>0 and np.all(np.isfinite(y))
    print('Gate2 tests passed.',flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--out',default='results');a.add_argument('--seeds',type=int,default=5)
    a.add_argument('--pop',type=int,default=48);a.add_argument('--batches',type=int,default=120)
    a.add_argument('--profiles',nargs='+',default=['mixed','ris_dominant']);a.add_argument('--phase-bits',type=int,default=0)
    a.add_argument('--base-seed',type=int,default=57117);a.add_argument('--ref-mult',type=int,default=3)
    a.add_argument('--l-side',type=int,default=4);a.add_argument('--test-only',action='store_true')
    kwargs=vars(a.parse_args());test=kwargs.pop('test_only');gate2_selftest()
    if not test:run_gate2(**kwargs)
