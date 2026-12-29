"""ParetoGen-MARIS Gate 1: exploratory, CPU-vectorized channel simulation.
Requires numpy and matplotlib. All reported channel evaluations are counted.
"""
import argparse, json, csv, math, time, os
from pathlib import Path
import numpy as np

def crand(rng, shape):
    return (rng.normal(size=shape)+1j*rng.normal(size=shape))/np.sqrt(2)

def directions(rng,n):
    a=rng.uniform(0,2*np.pi,n)
    return np.stack([np.cos(a),np.sin(a)],axis=1)

class Scenario:
    """Positions measured in wavelengths; static geometric narrowband downlink.
    Direct and RIS channels use finite plane-wave paths with normalized gains.
    Targets are far-field directional power probes, NOT echo/CRB models.
    """
    def __init__(self,seed,profile='mixed',m=4,l_side=4,k=3,q=2,npath=5,snr_db=10,phase_bits=0):
        rng=np.random.default_rng(seed)
        self.m,self.l,self.k,self.q=m,l_side*l_side,k,q
        self.dp=2*m
        self.phase_bits=phase_bits
        side=math.ceil(math.sqrt(m))
        self.centers=np.array([(i//side,i%side) for i in range(m)],float)*1.25
        self.centers-=self.centers.mean(0)
        self.span=.35 # minimum inter-cell distance 1.25-2*.35=.55 lambda
        self.noise=10**(-snr_db/10)
        self.alpha=k*self.noise
        poles=np.array([(i,j) for i in range(l_side) for j in range(l_side)],float)*.5
        poles-=poles.mean(0)
        self.ud=directions(rng,(k+q)*npath).reshape(k+q,npath,2)
        self.cd=crand(rng,(k+q,npath))/np.sqrt(npath)
        # Far-field directional probes: direct term is a single steering path.
        self.cd[k:]=0
        self.cd[k:,0]=1
        self.ub=directions(rng,npath)
        self.cb=crand(rng,(npath,))/np.sqrt(npath)
        ar=np.exp(2j*np.pi*(poles@directions(rng,npath).T)) # L,P
        self.br_coeff=ar*self.cb[None,:]
        ur=directions(rng,(k+q)*npath).reshape(k+q,npath,2)
        gr=crand(rng,(k+q,npath))/np.sqrt(npath)
        gr[k:]=0
        gr[k:,0]=1
        self.ru=np.einsum('up,upl->ul',gr,np.exp(2j*np.pi*np.einsum('upd,ld->upl',ur,poles)))
        self.direct_gain={'mixed':1.,'ris_dominant':.25,'direct_dominant':2.}[profile]
        self.ris_gain=1./np.sqrt(self.l)
        self.evals=0
    def evaluate(self,x):
        x=np.asarray(x,dtype=float)
        assert x.ndim==2 and x.shape[1]==self.dp+self.l
        self.evals+=len(x)
        p=self.centers[None,:,:]+self.span*x[:,:self.dp].reshape(-1,self.m,2)
        theta=x[:,self.dp:]
        if self.phase_bits:
            s=2**self.phase_bits
            theta=np.round(theta*s)/s
        v=np.exp(2j*np.pi*theta)
        ad=np.exp(2j*np.pi*np.einsum('bmd,upd->bupm',p,self.ud))
        hd=np.einsum('up,bupm->bum',self.cd,ad)
        ab=np.exp(2j*np.pi*np.einsum('bmd,pd->bpm',p,self.ub))
        g=np.einsum('lp,bpm->blm',self.br_coeff,ab)
        hc=self.direct_gain*hd+self.ris_gain*np.einsum('ul,bl,blm->bum',self.ru,v,g)
        h=hc[:,:self.k]; ht=hc[:,self.k:]
        hh=h.conj().transpose(0,2,1)
        gram=h@hh+self.alpha*np.eye(self.k)[None,:,:]
        w=hh@np.linalg.solve(gram,np.broadcast_to(np.eye(self.k),gram.shape))
        w/=np.maximum(np.linalg.norm(w,axis=(1,2))[:,None,None],1e-12)
        a=np.abs(h@w)**2
        sig=np.diagonal(a,axis1=1,axis2=2)
        sinr=sig/np.maximum(a.sum(2)-sig+self.noise,1e-12)
        rate=np.min(np.log2(1+sinr),axis=1)
        illum=np.min(np.sum(np.abs(ht@w)**2,axis=2),axis=1)
        y=np.column_stack([rate,illum])
        assert np.all(np.isfinite(y)) and np.all(y>=-1e-10)
        return y

    def evaluate_components(self,x):
        x=np.asarray(x,dtype=float)
        assert x.ndim==2 and x.shape[1]==self.dp+self.l
        self.evals+=len(x)
        p=self.centers[None,:,:]+self.span*x[:,:self.dp].reshape(-1,self.m,2)
        theta=x[:,self.dp:]
        if self.phase_bits:
            s=2**self.phase_bits
            theta=np.round(theta*s)/s
        v=np.exp(2j*np.pi*theta)
        ad=np.exp(2j*np.pi*np.einsum('bmd,upd->bupm',p,self.ud))
        hd=np.einsum('up,bupm->bum',self.cd,ad)
        ab=np.exp(2j*np.pi*np.einsum('bmd,pd->bpm',p,self.ub))
        g=np.einsum('lp,bpm->blm',self.br_coeff,ab)
        hc=self.direct_gain*hd+self.ris_gain*np.einsum('ul,bl,blm->bum',self.ru,v,g)
        h=hc[:,:self.k]; ht=hc[:,self.k:]
        hh=h.conj().transpose(0,2,1)
        gram=h@hh+self.alpha*np.eye(self.k)[None,:,:]
        w=hh@np.linalg.solve(gram,np.broadcast_to(np.eye(self.k),gram.shape))
        w/=np.maximum(np.linalg.norm(w,axis=(1,2))[:,None,None],1e-12)
        a=np.abs(h@w)**2
        sig=np.diagonal(a,axis1=1,axis2=2)
        sinr=sig/np.maximum(a.sum(2)-sig+self.noise,1e-12)
        rate=np.log2(1+sinr)
        illum=np.sum(np.abs(ht@w)**2,axis=2)
        y=np.concatenate([rate,illum],axis=1)
        assert np.all(np.isfinite(y)) and np.all(y>=-1e-10)
        return y

def nd_indices(f):
    """Exact 2-D nondominated front, maximize; collapses exact objective ties."""
    if len(f)==0:return np.array([],int)
    order=np.lexsort((-f[:,1],-f[:,0]))
    yy=f[order,1]
    keep=np.r_[True, yy[1:]>np.maximum.accumulate(yy[:-1])]
    return order[keep]

def hv(f):
    if not len(f):return 0.
    z=f[nd_indices(f)]
    z=z[np.argsort(z[:,0])]
    return float(np.dot(np.diff(np.r_[0.,z[:,0]]),z[:,1]))

def ranks_crowd(f):
    n=len(f);rank=np.empty(n,int);crowd=np.zeros(n)
    remaining=np.arange(n);r=0
    # Compute dominance once. Front peeling is identical to recomputing
    # the nondominated mask on every remaining subset.
    dom=np.all(f[:,None,:]>=f[None,:,:],axis=2)&np.any(f[:,None,:]>f[None,:,:],axis=2)
    counts=dom.sum(axis=0)
    while len(remaining):
        mask=counts[remaining]==0
        ids=remaining[mask];rank[ids]=r
        counts-=dom[ids].sum(axis=0)
        if len(ids)<=2:crowd[ids]=np.inf
        else:
            for j in range(2):
                order=ids[np.argsort(f[ids,j],kind='stable')]
                span=f[order[-1],j]-f[order[0],j]
                if span>0:
                    crowd[order[[0,-1]]]=np.inf
                    crowd[order[1:-1]]+=(f[order[2:],j]-f[order[:-2],j])/span
        remaining=remaining[~mask];r+=1
    return rank,crowd

def archive(x,y,xx,yy):
    x=np.concatenate((x,xx));y=np.concatenate((y,yy))
    ids=nd_indices(y)
    return x[ids],y[ids]

def nsga(eval_fn, dgeom, l, pop, batches, seed, init=None):
    """Real-valued NSGA-II environmental selection, circular phase crossover
    and Gaussian mutation. Exactly pop*batches expensive evaluations."""
    rng=np.random.default_rng(seed)
    dim=dgeom+l
    x=rng.uniform(0,1,(pop,dim))
    x[:,:dgeom]=2*x[:,:dgeom]-1
    if init is not None:
        n=min(len(init),pop);x[:n]=init[:n]
    f=eval_fn(x); ax,af=archive(x[:0],f[:0],x,f)
    for _ in range(1,batches):
        rank,crowd=ranks_crowd(f)
        def tournament():
            a,b=rng.integers(0,pop,(2,pop))
            choose=(rank[a]<rank[b])|((rank[a]==rank[b])&(crowd[a]>crowd[b]))
            return x[np.where(choose,a,b)]
        a,b=tournament(),tournament()
        mix=rng.uniform(-.15,1.15,(pop,dim))
        child=a.copy()
        child[:,:dgeom]=a[:,:dgeom]+mix[:,:dgeom]*(b[:,:dgeom]-a[:,:dgeom])
        delta=(b[:,dgeom:]-a[:,dgeom:]+.5)%1-.5
        child[:,dgeom:]=(a[:,dgeom:]+mix[:,dgeom:]*delta)%1
        mut=rng.random((pop,dim))<max(1/dim,.10)
        child+=mut*rng.normal(0,.15,(pop,dim))
        child[:,:dgeom]=np.clip(child[:,:dgeom],-1,1)
        child[:,dgeom:]%=1
        cf=eval_fn(child)
        ax,af=archive(ax,af,child,cf)
        z=np.concatenate((x,child));g=np.concatenate((f,cf))
        rank,crowd=ranks_crowd(g)
        select=np.lexsort((-crowd,rank))[:pop]
        x,f=z[select],g[select]
    return ax,af

def fixed(s,p,pop,batches,seed,init=None):
    p=np.asarray(p)
    def ev(v):return s.evaluate(np.concatenate([np.broadcast_to(p,(len(v),len(p))),v],axis=1))
    v,y=nsga(ev,0,s.l,pop,batches,seed,init)
    return np.concatenate((np.broadcast_to(p,(len(v),len(p))),v),axis=1),y

def joint(s,pop,batches,seed):
    return nsga(s.evaluate,s.dp,s.l,pop,batches,seed)

def portfolio(s,pop,batches,ngeo,seed,evolve=True):
    """Select ONE geometry based on its own front, not union over geometries."""
    assert batches%ngeo==0
    rng=np.random.default_rng(seed)
    candidates=[]
    for i in range(ngeo):
        if i==0:p=np.zeros(s.dp)
        elif not evolve or i<ngeo//2:
            p=rng.uniform(-1,1,s.dp)
        else:
            best=sorted(candidates,key=lambda a:hv(a[2]),reverse=True)[:max(2,ngeo//4)]
            parent=best[rng.integers(len(best))]
            p=np.clip(parent[0]+rng.normal(0,.35,s.dp),-1,1)
        x,y=fixed(s,p,pop,batches//ngeo,int(rng.integers(2**31)))
        candidates.append((p,x,y))
    best=max(candidates,key=lambda a:hv(a[2]))
    return best[1],best[2],candidates

def freeze_joint(s,pop,batches,seed,ngeo=4):
    assert batches%2==0 and (batches//2)%ngeo==0
    x,y=joint(s,pop,batches//2,seed)
    # sample geometries evenly across nondominated communication range
    ids=np.argsort(y[:,0])
    ii=ids[np.rint(np.linspace(0,len(ids)-1,ngeo)).astype(int)]
    candidates=[]
    for j,i in enumerate(ii):
        p=x[i,:s.dp];v=x[i:i+1,s.dp:]
        xx,yy=fixed(s,p,pop,batches//(2*ngeo),seed+101+j,v)
        candidates.append((p,xx,yy))
    _,xx,yy=max(candidates,key=lambda a:hv(a[2]))
    return xx,yy,candidates

def transfer_race(s,pop,batches,seed):
    """Joint discovery, cross-geometry phase transfer, then equal-budget
    successive halving of geometry-conditioned fronts. A single fixed
    geometry is returned. All reused phases are re-evaluated and counted."""
    assert batches%24==0
    rng=np.random.default_rng(seed+549)
    # 1/3 discovery, 1/3 four candidates, 1/3 successive halving
    x,y=joint(s,pop,batches//3,seed)
    ids=np.argsort(y[:,0])
    anchors=ids[np.rint(np.linspace(0,len(ids)-1,4)).astype(int)]
    candidates=[]
    for j,i in enumerate(anchors):
        p=x[i,:s.dp].copy()
        # warm-start with a diverse subset of the joint archive; re-evaluate
        order=ids[np.rint(np.linspace(0,len(ids)-1,min(len(ids),pop//2))).astype(int)]
        init=np.vstack([x[i,s.dp:],x[order,s.dp:]])
        xx,yy=fixed(s,p,pop,batches//12,int(rng.integers(2**31)),init)
        candidates.append((p,xx,yy))
    survivors=sorted(candidates,key=lambda a:hv(a[2]),reverse=True)[:2]
    refined=[]
    for p,xx,yy in survivors:
        init=xx[np.rint(np.linspace(0,len(xx)-1,min(len(xx),pop))).astype(int),s.dp:]
        zx,zy=fixed(s,p,pop,batches//12,int(rng.integers(2**31)),init)
        zx,zy=archive(xx,yy,zx,zy);refined.append((p,zx,zy))
    p,xx,yy=max(refined,key=lambda a:hv(a[2]))
    init=xx[np.rint(np.linspace(0,len(xx)-1,min(len(xx),pop))).astype(int),s.dp:]
    zx,zy=fixed(s,p,pop,batches//6,int(rng.integers(2**31)),init)
    zx,zy=archive(xx,yy,zx,zy)
    return zx,zy,candidates+refined+[(p,zx,zy)]

def metrics(y,reference):
    scale=np.maximum(reference.max(0),1e-12)
    a=y/scale;b=reference/scale
    # epsilon coverage: reference point is covered if a feasible front sample
    # is no worse by more than 5% of EACH reference objective maximum.
    covered=np.any(np.all(a[:,None,:]>=b[None,:,:]-.05,axis=2),axis=0)
    # Coverage is point-weighted over sampled nondominated reference, not uniform arc length.
    gap=np.max(np.min(np.maximum(np.max(b[None,:,:]-a[:,None,:],axis=2),0),axis=0))
    return dict(hv=float(hv(y)),hv_ratio=hv(y)/max(hv(reference),1e-12),
        eps05_coverage=float(covered.mean()),eps_additive=float(gap),
        rate_max=float(y[:,0].max()),illum_max=float(y[:,1].max()),
        rate_min=float(y[:,0].min()),illum_min=float(y[:,1].min()),n_front=len(y))

def run(out='results',seeds=3,pop=48,batches=120,ngeo=12,profiles=('mixed','ris_dominant'),ref_mult=3,phase_bits=0,base_seed=26017):
    assert batches%ngeo==0 and batches%24==0 and pop>=8 and ngeo>=4
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    all_rows=[]; examples={}; diagnostics=[]
    for profile in profiles:
      for i in range(seeds):
        scen_seed=base_seed+i
        s=Scenario(scen_seed,profile,phase_bits=phase_bits)
        algseed=base_seed+10000+i*100
        results={}
        wall={}
        for name in ('joint','fixed_center','random_portfolio','evolved_portfolio','freeze_joint','transfer_race','joint_reference'):
            before=s.evals;t=time.perf_counter()
            sd=algseed # paired initial RNG seed where comparable
            if name=='joint':x,y=joint(s,pop,batches,sd)
            elif name=='fixed_center':x,y=fixed(s,np.zeros(s.dp),pop,batches,sd)
            elif name=='random_portfolio':
                x,y,c=portfolio(s,pop,batches,ngeo,sd,False)
            elif name=='evolved_portfolio':
                x,y,c=portfolio(s,pop,batches,ngeo,sd,True)
            elif name=='freeze_joint':
                x,y,c=freeze_joint(s,pop,batches,sd)
            elif name=='transfer_race':
                x,y,c=transfer_race(s,pop,batches,sd)
            else:x,y=joint(s,pop,batches*ref_mult,sd+999)
            expected=pop*batches*(ref_mult if name=='joint_reference' else 1)
            assert s.evals-before==expected,(name,s.evals-before,expected)
            assert len(y)==len(nd_indices(y))
            if name not in ('joint','joint_reference'):
                assert np.max(np.ptp(x[:,:s.dp],axis=0))<1e-12
            if name in ('random_portfolio','evolved_portfolio','freeze_joint','transfer_race'):
                diagnostics.extend(dict(profile=profile,seed=scen_seed,method=name,candidate=j,hv=hv(yy)) for j,(_,_,yy) in enumerate(c))
            results[name]=(x,y);wall[name]=time.perf_counter()-t
        pooled=np.concatenate([y for x,y in results.values()])
        reference=pooled[nd_indices(pooled)]
        for name,(x,y) in results.items():
            meta=dict(profile=profile,seed=scen_seed,method=name,evaluations=pop*batches*(ref_mult if name=='joint_reference' else 1),seconds=wall[name])
            all_rows.append(meta|metrics(y,reference))
            np.savez_compressed(out/f'{profile}_{scen_seed}_{name}.npz',x=x,y=y,pooled_reference=reference,centers=s.centers)
        if i==0:examples[profile]=(results,reference)
        line=' | '.join(f'{n}: {hv(y)/hv(reference):.3f}' for n,(x,y) in results.items())
        print(f'{profile} seed={scen_seed} | {line}',flush=True)
    def write_csv(path,rows):
        with open(path,'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write_csv(out/'metrics.csv',all_rows)
    write_csv(out/'candidate_hv.csv',diagnostics)
    summary=[]
    for profile in profiles:
      for name in ('joint','fixed_center','random_portfolio','evolved_portfolio','freeze_joint','transfer_race','joint_reference'):
        rows=[r for r in all_rows if r['profile']==profile and r['method']==name]
        q=[r['hv_ratio'] for r in rows]; cov=[r['eps05_coverage'] for r in rows]
        summary.append(dict(profile=profile,method=name,n=len(rows),evals=rows[0]['evaluations'],hv_mean=float(np.mean(q)),hv_std=float(np.std(q,ddof=1)) if len(q)>1 else None,coverage_mean=float(np.mean(cov)),epsilon_mean=float(np.mean([r['eps_additive'] for r in rows])),seconds_mean=float(np.mean([r['seconds'] for r in rows]))))
    write_csv(out/'summary.csv',summary)
    # Paired contrasts and attainable geometry diagnostic, no significance claims.
    paired=[]
    for profile in profiles:
        for i in range(seeds):
            rows={r['method']:r for r in all_rows if r['profile']==profile and r['seed']==base_seed+i}
            best=max(('fixed_center','random_portfolio','evolved_portfolio','freeze_joint','transfer_race'),key=lambda n:rows[n]['hv_ratio'])
            paired.append(dict(profile=profile,seed=base_seed+i,best_fixed_method=best,best_fixed_hv_ratio=rows[best]['hv_ratio'],joint_hv_ratio=rows['joint']['hv_ratio'],best_fixed_over_joint=rows[best]['hv_ratio']/max(rows['joint']['hv_ratio'],1e-12),evolved_over_joint=rows['evolved_portfolio']['hv_ratio']/max(rows['joint']['hv_ratio'],1e-12),transfer_over_joint=rows['transfer_race']['hv_ratio']/max(rows['joint']['hv_ratio'],1e-12)))
    write_csv(out/'paired.csv',paired)
    config=dict(seeds=seeds,pop=pop,batches=batches,ngeo=ngeo,profiles=list(profiles),reference_multiplier=ref_mult,phase_bits=phase_bits,base_seed=base_seed)
    (out/'config.json').write_text(json.dumps(config,indent=2))
    fig,axs=plt.subplots(1,len(examples),figsize=(6*len(examples),4.8),squeeze=False)
    colors={'joint':'#26354b','fixed_center':'#a0a0a0','random_portfolio':'#db9f35','evolved_portfolio':'#1b9e77','freeze_joint':'#7570b3','joint_reference':'#d95f02','transfer_race':'#1674ba'}
    for ax,(profile,(res,ref)) in zip(axs[0],examples.items()):
        for name,(x,y) in res.items():
            order=np.argsort(y[:,0]);ax.plot(y[order,0],y[order,1],'.-',label=name.replace('_',' '),color=colors[name],alpha=.85,lw=1,ms=3)
        ax.set(xlabel='Worst-user rate (bit/s/Hz)',ylabel='Worst-target illumination (normalized power)',title=profile.replace('_',' '));ax.grid(alpha=.18)
    axs[0,-1].legend(fontsize=8,loc='best');fig.tight_layout();fig.savefig(out/'pareto_examples.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,len(profiles),figsize=(6*len(profiles),4.5),squeeze=False)
    for ax,profile in zip(axs[0],profiles):
        row=[r for r in summary if r['profile']==profile]
        names=[r['method'] for r in row]
        ax.bar(np.arange(len(row)),[r['hv_mean'] for r in row],yerr=[r['hv_std'] or 0 for r in row],color=[colors[n] for n in names],capsize=3)
        ax.set_xticks(np.arange(len(row)),[n.replace('_','\n') for n in names],fontsize=8)
        ax.set_ylim(0,1.08);ax.set_ylabel('HV / pooled reference HV');ax.set_title(profile.replace('_',' '));ax.grid(axis='y',alpha=.18)
    fig.tight_layout();fig.savefig(out/'hv_comparison.png',dpi=180);plt.close(fig)
    return summary

def selftest():
    f=np.array([[1,3],[2,2],[3,1],[1,1],[2,2],[0,4.]])
    assert set(nd_indices(f))=={0,1,2,5}
    assert abs(hv(f)-6.)<1e-10
    s=Scenario(1)
    x=np.zeros((2,s.dp+s.l));y=s.evaluate(x)
    assert s.evals==2 and np.allclose(y[0],y[1])
    # feasible positions throughout cells
    p=s.centers
    dist=np.linalg.norm(p[:,None,:]-p[None,:,:],axis=-1)
    assert np.min(dist+100*np.eye(s.m))-2*s.span>=.5
    print('Self-tests passed.')

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--out',default='results')
    a.add_argument('--seeds',type=int,default=3)
    a.add_argument('--pop',type=int,default=48)
    a.add_argument('--batches',type=int,default=120)
    a.add_argument('--ngeo',type=int,default=12)
    a.add_argument('--profiles',nargs='+',default=['mixed','ris_dominant'])
    a.add_argument('--ref-mult',type=int,default=3)
    a.add_argument('--phase-bits',type=int,default=0)
    a.add_argument('--base-seed',type=int,default=26017)
    a.add_argument('--selftest-only',action='store_true')
    args=a.parse_args()
    selftest()
    if not args.selftest_only:
        kwargs=vars(args);kwargs.pop('selftest_only');run(**kwargs)
