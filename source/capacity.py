"""Capacity-aware Pareto set evolution.
Exact 2D cardinality-constrained HV subset optimization, phase offspring
families with context-specific replacement credit, and compensated geometry
evolution. Objective calls count every evaluated point, including probes.
"""
import numpy as np
from gate1_core import hv,nd_indices,ranks_crowd
from gate2_core import full,choose_codebook
from sage import repair,diff,de_prop
from niche_es import race_init,NicheES

def exact_ids(y,k):
    """O(K n^2) DP on nondominated, ascending-x points. No endpoint forcing."""
    ids=nd_indices(y)
    ids=ids[np.argsort(y[ids,0],kind='stable')]
    n=len(ids);k=min(k,n)
    if k==n:return ids
    f=y[ids];x=f[:,0];v=f[:,1]
    trans=(x[None,:]-x[:,None])*v[None,:]
    trans[np.arange(n)[:,None]>=np.arange(n)[None,:]]=-np.inf
    d=x*v;backs=[]
    for _ in range(1,k):
        scores=d[:,None]+trans
        idx=np.argmax(scores,axis=0);d=scores[idx,np.arange(n)];backs.append(idx)
    j=int(np.argmax(d));r=[j]
    for idx in backs[::-1]:j=int(idx[j]);r.append(j)
    return ids[np.array(r[::-1])]

def exact(v,y,k):
    z=exact_ids(y,k);return v[z],y[z]

def update_pool(v,y,z,f,pop,k):
    """Maintain exact-cap optimum even if wide archive needs truncation."""
    v=np.concatenate([v,z]);y=np.concatenate([y,f]);ids=nd_indices(y);v,y=v[ids],y[ids]
    if len(v)<=pop:return v,y
    keep=exact_ids(y,k);mask=np.ones(len(y),bool);mask[keep]=False
    extra=np.flatnonzero(mask)
    # fill using objective-order spread from remaining nondominated archive
    o=extra[np.argsort(y[extra,0])]
    sel=o[np.rint(np.linspace(0,len(o)-1,pop-len(keep))).astype(int)] if pop>len(keep) else np.array([],int)
    idx=np.r_[keep,sel];return v[idx],y[idx]

def insertion_gain(other,z):
    """Exact HV increment of z over a fixed nondominated 2D front."""
    if len(other)==0:return np.prod(z,axis=1)
    o=other[nd_indices(other)];o=o[np.argsort(o[:,0])]
    x=o[:,0];y=o[:,1];left=np.r_[0.,x[:-1]]
    return np.sum(np.maximum(0,np.minimum(z[:,0,None],x)-left)*np.maximum(0,z[:,1,None]-y),axis=1)+np.maximum(0,z[:,0]-x[-1])*z[:,1]

def sparse(a,rg,bits,progress=.5,kind='mixed'):
    l=len(a);d=np.zeros(l)
    if kind=='single':sz=1
    elif kind=='big':sz=int(rg.choice([3,5,8]))
    else:sz=int(rg.choice([1,2,3,5],p=[.46,.26,.18,.10])) if bits else int(rg.choice([1,2,4,min(l,8),l],p=[.27,.23,.22,.22,.06]))
    j=rg.choice(l,min(l,sz),replace=False)
    if bits:
        d[j]=rg.choice([-1,1],len(j))/2**bits
        if rg.random()<.12:d[j[0]]=.5
    else:d[j]=rg.normal(0,(.105-.065*progress)*rg.choice([.5,1.,1.7],p=[.2,.6,.2]),len(j))
    return a+d

def geom_trial(s,p,v,y,k,pop,rng,sigma,mode='plain',progress=.5):
    """Budget-matched 12K objective calls: 4 candidates, 3K recourse rows.
    plain: reuse a spread of existing phase vectors. compensated: evaluate
    K incumbent phases then generate 2K offspring around trial-context elites.
    The current geometry is not reevaluated; incumbent is preserved.
    """
    base,by=exact(v,y,k);n=len(base)
    # if fewer than K distinct non-dominated points, pad from evaluated archive
    a=base[np.resize(np.arange(n),k)]
    d=rng.normal(size=(2,s.dp));d*=np.sqrt(s.dp)/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-12)
    ps=[np.clip(p+sign*sigma*j,-1,1) for j in d for sign in (-1,1)]
    if mode=='plain':
        o=np.argsort(y[:,0]);extra=v[o[np.rint(np.linspace(0,len(o)-1,2*k)).astype(int)]]
        probe=np.concatenate([a,extra])
        # avoid repeated probes: use sparse offspring for duplicate entries
        seen=set()
        for j in range(len(probe)):
            key=probe[j].tobytes()
            if key in seen:probe[j]=sparse(probe[j],rng,s.phase_bits,progress)
            seen.add(probe[j].tobytes())
        probe=repair(probe,0,s.phase_bits)
        ff=s.evaluate(np.concatenate([full(s,pp,probe) for pp in ps])).reshape(4,3*k,2)
        candidates=[(pp,probe,f) for pp,f in zip(ps,ff)]
    else:
        ff=s.evaluate(np.concatenate([full(s,pp,a) for pp in ps])).reshape(4,k,2)
        # Conditional offspring generation. Relocate preference niches on
        # trial geometry (not on stale parent scores), using trial front.
        more=[]
        for f in ff:
            o=exact_ids(f,k);parents=a[o]
            children=[]
            for j in range(2*k):
                anchor=parents[j%len(parents)]
                # include a masked donor from another trial-context anchor
                if j%4==3 and len(parents)>1:
                    donor=parents[(j+1)%len(parents)]
                    z=anchor.copy();idx=rng.choice(s.l,min(3,s.l),replace=False);z[idx]=donor[idx]
                    z=sparse(z,rng,s.phase_bits,progress,'single')
                else:z=sparse(anchor,rng,s.phase_bits,progress,'single' if j%2==0 else 'mixed')
                children.append(z)
            more.append(repair(np.array(children),0,s.phase_bits))
        gg=s.evaluate(np.concatenate([full(s,pp,z) for pp,z in zip(ps,more)])).reshape(4,2*k,2)
        candidates=[(pp,np.concatenate([a,z]),np.concatenate([f,g])) for pp,z,f,g in zip(ps,more,ff,gg)]
    h0=hv(by);scores=[hv(exact(z,f,k)[1]) for pp,z,f in candidates];i=int(np.argmax(scores))
    if scores[i]>h0+1e-12:
        pp,z,f=candidates[i];ids=nd_indices(f);return pp,z[ids],f[ids],min(.20,sigma*1.10),True,12*k
    return p,v,y,max(.012,sigma*.86),False,12*k

class Family:
    """Contextual mutation families. For each selected codebook slot, test
    siblings, credit each by exact replacement HV with other slots frozen,
    then recombine nonoverlapping positively credited mutations.
    """
    def __init__(self,s,seed,mode='family'):
        self.s=s;self.rng=np.random.default_rng(seed);self.mode=mode
        self.bundles=0;self.bundle_success=0
    def step(self,p,v,y,k,n,progress,pop=64):
        s=self.s;rg=self.rng;anchors,ay=exact(v,y,k);q=len(anchors)
        if self.mode=='direct_wide':
            # Matched wide-reference-parent control: instead of parents from
            # the selected deployable set, use broad reference anchors.
            norm=np.maximum(y.max(0),1e-12);W=np.column_stack([np.linspace(.02,.98,q),np.linspace(.98,.02,q)])
            ids=np.argmax(-np.max(W[:,None,:]*(1.05-y[None,:,:]/norm),axis=2),axis=1)
            anchors=v[ids];ay=y[ids]
        # Half budget explores siblings; other half makes offspring from
        # credited siblings. A wide-archive scout can enter the next cap.
        n1=n if self.mode=='direct_onewave' else max(1,n//2);n2=n-n1
        zz=[];owner=[]
        for j in range(n1):
            i=j%q;a=anchors[i]
            # single perturbations yield composable building blocks; others
            # are independent sparse or rare multi-coordinate changes.
            if j>=q and rg.random()<.13 and len(v)>q:
                # preserve broad exploratory archive, nearby or extreme
                a=v[rg.integers(len(v))];i=-1
            z=sparse(a,rg,s.phase_bits,progress,'single' if rg.random()<.65 else 'mixed')
            zz.append(z);owner.append(i)
        z=repair(np.array(zz),0,s.phase_bits);f=s.evaluate(full(s,p,z));owner=np.array(owner)
        new=[];origin=[]
        # Per-parent exact context scores, not individual objective values.
        credits=[]
        for i in range(q):
            ids=np.flatnonzero(owner==i);other=np.delete(ay,i,axis=0)
            if self.mode in ('direct_reference','direct_wide'):
                norm=np.maximum(y.max(0),1e-12)
                gap=np.maximum(1.05-ay[i]/norm,1e-8);w=np.array([gap[1],gap[0]])/gap.sum()
                scores=-np.max(w*(1.05-f[ids]/norm),axis=1)+np.max(w*(1.05-ay[i]/norm))
            else:scores=insertion_gain(other,f[ids])-insertion_gain(other,ay[i:i+1])[0]
            order=ids[np.argsort(-scores)];good=ids[scores>1e-12]
            good=good[np.argsort(-scores[scores>1e-12])]
            credits.append((order,good))
        for j in range(n2):
            i=j%q;a=anchors[i];order,good=credits[i];tag=-1
            if self.mode in ('family','family_no_comp') and len(good)>=2 and j//q%3!=2:
                # assemble at most three nonconflicting positively credited
                # sibling edits; retain best first. Reevaluate actual child.
                chosen=[good[0]]
                if len(good)>2 and rg.random()<.65:chosen.append(rg.choice(good[1:]))
                else:chosen.append(good[1])
                if len(good)>3 and rg.random()<.35:chosen.append(rg.choice(good[1:]))
                w=a.copy();used=np.zeros(s.l,bool);count=0
                for g in chosen:
                    mask=(np.abs(diff(z[g],a,0))>1e-10)&~used
                    if mask.any():w[mask]=z[g,mask];used|=mask;count+=1
                if count>=2:
                    if j//q%3==1:w=sparse(w,rg,s.phase_bits,progress,'single')
                    tag=i;self.bundles+=1
                else:w=sparse(z[good[0]],rg,s.phase_bits,progress,'mixed')
            elif self.mode=='family_nocredit' and len(order)>=2 and j//q%3!=2:
                # random siblings instead of positive contextual credit
                selected=rg.choice(order,2,replace=False);w=a.copy();used=np.zeros(s.l,bool)
                for g in selected:
                    mask=(np.abs(diff(z[g],a,0))>1e-10)&~used;w[mask]=z[g,mask];used|=mask
                if not used.any():w=sparse(a,rg,s.phase_bits,progress)
            else:
                # both baseline and family use best evaluated positive sibling
                # for a second mutation wave; no free evaluation advantage.
                parent=z[good[0]] if len(good) and rg.random()<.7 else a
                w=sparse(parent,rg,s.phase_bits,progress,'mixed')
                if rg.random()<.12 and q>1:
                    donor=anchors[(i+rg.choice([-1,1]))%q];ix=rg.choice(s.l,min(3,s.l),replace=False);w[ix]=donor[ix]
            new.append(w);origin.append(tag)
        if n2:
            w=repair(np.array(new),0,s.phase_bits);g=s.evaluate(full(s,p,w))
            for i,j in enumerate(origin):
                if j>=0:
                    oth=np.delete(ay,j,axis=0);self.bundle_success+=int(insertion_gain(oth,g[i:i+1])[0]>insertion_gain(oth,ay[j:j+1])[0]+1e-12)
            z=np.concatenate([z,w]);f=np.concatenate([f,g])
        return update_pool(v,y,z,f,pop,k)

def optimize(s,pop,batches,k,seed,method='family',track=True):
    budget=pop*batches;start=s.evals
    # All direct-cap methods inherit identical starting geometry and archive.
    initial=batches//2
    assert initial>=24 and initial%24==0
    p,v,y=race_init(s,pop,initial,seed,'de_original' if s.phase_bits else 'original')
    rg=np.random.default_rng(seed+554);gg=np.random.default_rng(seed+452);sigma=.10
    es=Sweep(s,k,seed+707,method) if method.startswith('sweep') else ContextDE(s,pop,k,seed+707,method) if method.startswith('context') else (Micro(s,seed+707,'micro_direct' if method.startswith('set_cross') else method) if method.startswith(('micro','set_cross')) else Family(s,seed+707,method));outer=SetCrossover(s,seed+888,method) if method.startswith('set_cross') else None;ns=NicheES(pop,s.l,seed+554,s.phase_bits,learn=False,path=False)
    recpop=8 if method=='cap_moead8' else (16 if method=='cap_moead16' else (32 if method=='cap_moead32' else pop))
    W=np.column_stack([np.linspace(.01,.99,recpop),np.linspace(.99,.01,recpop)])
    neighbors=np.argsort(np.abs(W[:,0,None]-W[None,:,0]),axis=1)[:,:min(12,recpop)]
    def reset(v,y):
        if method in ('cap_moead','cap_moead8','cap_moead16','cap_moead32','cap_moead_comp','hybrid','hybrid_cap','hybrid_adapt','moead_sparse','moead_transfer','hybrid_transfer','hybrid_cap_transfer'):
            norm=np.maximum(y.max(0),1e-12);ids=np.argmin(np.max(W[:,None,:]*(1.05-y[None,:,:]/norm),axis=2),axis=1)
        else:ids=np.resize(np.arange(len(v)),recpop)
        return v[ids].copy(),y[ids].copy()
    xx,yy=reset(v,y)
    caphv=lambda v,y:hv(exact(v,y,k)[1])
    hist=[dict(evals=s.evals-start,hv=caphv(v,y),stage='initial',accepted=0,bundles=0,bundle_success=0)]
    phase_count=0;last_geom=-6;init=s.evals-start
    while s.evals-start<budget:
        rem=budget-(s.evals-start);old=caphv(v,y);progress=(s.evals-start-init)/max(1,budget-init)
        if phase_count-last_geom>=6 and rem>=12*k+(pop if method.endswith('_transfer') else 0):
            mode='compensated' if method in ('family','family_nocredit','cap_comp','cap_moead_comp','micro_transport_comp') else 'plain'
            p,v,y,sigma,ok,cost=outer.step(p,v,y,k,pop,sigma,progress) if outer else geom_trial(s,p,v,y,k,pop,gg,sigma,mode,progress)
            if ok:
                if method.endswith('_transfer'):
                    yy=s.evaluate(full(s,p,xx));v,y=update_pool(v,y,xx,yy,pop,k)
                else:xx,yy=reset(v,y)
            last_geom=phase_count;stage='geometry'
        else:
            n=min(recpop,rem);stage='phase'
            if method in ('cap_moead','cap_moead8','cap_moead16','cap_moead32','cap_moead_comp','cap_nsga','hybrid','hybrid_cap','hybrid_adapt','moead_sparse','moead_transfer','hybrid_transfer','hybrid_cap_transfer'):
                # ordinary DE with persistent reference directions or NSGA-II;
                # all offspring may enter same exact-cardinality return archive.
                is_moead=method!='cap_nsga'
                z=de_prop(xx,0,s.phase_bits,rg,neighbors if is_moead else None)[:n]
                # Parallel complement: reference-direction population provides
                # global diversity; selected capacity slots direct local mutation.
                if method in ('hybrid','hybrid_cap','hybrid_adapt','moead_sparse','hybrid_transfer','hybrid_cap_transfer'):
                    av,ay=exact(v,y,k);norm=np.maximum(y.max(0),1e-12)
                    # nearest analytic preference weight of each deployed point
                    gap=np.maximum(1.05-ay/norm,1e-8);wcap=gap[:,1]/gap.sum(1)
                    frac=.5 if method!='hybrid_adapt' else .25+.5*progress
                    ids=rg.choice(n,int(n*frac),replace=False)
                    for j in ids:
                        if method=='moead_sparse':a=xx[j]
                        elif method in ('hybrid_cap','hybrid_cap_transfer'):a=av[np.argmin(np.abs(wcap-W[j,0]))]
                        else:a=av[rg.integers(len(av))]
                        z[j]=sparse(a,rg,s.phase_bits,progress,'single' if rg.random()<.5 else 'mixed')
                    z=repair(z,0,s.phase_bits)
                f=s.evaluate(full(s,p,z));v,y=update_pool(v,y,z,f,pop,k)
                if is_moead:
                    ideal=np.maximum(yy.max(0),f.max(0));norm=np.maximum(ideal,1e-12)
                    for i in rg.permutation(n):
                        js=neighbors[i];old_s=np.max(W[js]*(1.05-yy[js]/norm),axis=1);new_s=np.max(W[js]*(1.05-f[i]/norm),axis=1)
                        idx=np.argsort(new_s-old_s)[:2];good=js[idx[new_s[idx]<old_s[idx]]];xx[good]=z[i];yy[good]=f[i]
                else:
                    a=np.concatenate([xx,z]);b=np.concatenate([yy,f]);r,c=ranks_crowd(b);ids=np.lexsort((-c,r))[:pop];xx,yy=a[ids],b[ids]
            elif method=='cap_niche':
                # original short-niche proposal kernel, with exact cap archive
                # maintenance (including geometry) for a fair control.
                ids,_=ns.choose(y);a=v[ids];z=[]
                for j in range(n):z.append(sparse(a[j%len(a)],rg,s.phase_bits,.35))
                z=repair(np.array(z),0,s.phase_bits);f=s.evaluate(full(s,p,z));v,y=update_pool(v,y,z,f,pop,k)
            elif method.startswith(('micro','set_cross','context','sweep')):v,y=es.step(p,v,y,k,n,progress,pop)
            else:v,y=es.step(p,v,y,k,n,progress,pop)
            phase_count+=n/pop;ok=caphv(v,y)>old+1e-12
        h=caphv(v,y);assert h>=old-1e-8,(method,h,old)
        hist.append(dict(evals=s.evals-start,hv=h,stage=stage,accepted=int(ok),bundles=es.bundles,bundle_success=es.bundle_success))
    assert s.evals-start==budget
    cv,cy=exact(v,y,k)
    return (full(s,p,cv),cy,hist) if track else (full(s,p,cv),cy)

def test():
    from itertools import combinations
    rg=np.random.default_rng(42)
    for _ in range(50):
        y=rg.uniform(.1,2,(8,2))
        for k in range(1,5):
            b=max(hv(y[list(ix)]) for n in range(1,k+1) for ix in combinations(range(len(y)),n))
            z=exact_ids(y,k);assert np.isclose(hv(y[z]),b)
        for n in range(5):
            o=y[:n];q=y[n:]
            assert np.allclose(insertion_gain(o,q),[hv(np.vstack([o,g]))-hv(o) for g in q])
    print('Exact subset and contextual HV verified against enumeration.',flush=True)

class Micro:
    """Capacity-conditioned micro-evolution. Smaller offspring waves expose
    accepted changes immediately; contextual building blocks are transported
    to nearby new codebook parents only after an exact objective reevaluation.
    Wide archive remains a scout population.
    """
    def __init__(self,s,seed,mode):
        self.s=s;self.rng=np.random.default_rng(seed);self.mode=mode
        self.memory=[];self.bundles=0;self.bundle_success=0;self.lastp=None
        self.t=0
    def step(self,p,v,y,k,n,progress,pop):
        s=self.s;rg=self.rng
        if self.lastp is None or not np.array_equal(self.lastp,p):self.memory=[];self.lastp=p.copy()
        # four-ish offspring per slot per wave; no padding
        used=0
        while used<n:
            a,ay=exact(v,y,k);q=len(a);m=min(n-used,max(8,4*q))
            batch=[];owner=[];tags=[]
            # Allocate some proposals to reference anchors of the wide pool.
            norm=np.maximum(y.max(0),1e-12)
            for j in range(m):
                i=j%q;parent=a[i];tag=0
                if j>=q and rg.random()<.25 and len(v)>q:
                    # Capacity-independent scouts preserve alternative
                    # evolutionary lineages beyond the selected set.
                    w=rg.uniform(.03,.97);ids=np.argmax(-np.max(np.array([w,1-w])*(1.05-y/norm),axis=1));parent=v[ids];i=-1
                if self.mode=='micro_niche':
                    w=(j+.5)/m;ids=np.argmax(-np.max(np.array([w,1-w])*(1.05-y/norm),axis=1));parent=v[ids];i=-1
                if self.mode in ('micro_transport','micro_transport_comp') and i>=0 and self.memory and j>=q and rg.random()<.50:
                    # Use siblings' previously validated coordinate edits from
                    # close parents, not raw objective score after transport.
                    origins=np.array([e[0] for e in self.memory]);dist=np.mean(np.abs(diff(origins,parent,0)),axis=1)
                    candidates=np.flatnonzero(dist<=max(.08,np.min(dist)+.02))
                    near=[self.memory[u] for u in candidates]
                    edits=[near[t][1] for t in rg.choice(len(near),min(2,len(near)),replace=False)]
                    z=parent.copy();usedmask=np.zeros(s.l,bool)
                    for ed in edits:
                        mask=(np.abs(ed)>1e-10)&~usedmask;z[mask]+=ed[mask];usedmask|=mask
                    if rg.random()<.5:z=sparse(z,rg,s.phase_bits,progress,'single')
                    tag=1;self.bundles+=1
                elif self.mode=='micro_cat' and s.phase_bits==2:
                    # categorical state exploration, includes opposite symbol
                    z=parent.copy();ix=rg.integers(s.l);z[ix]+=rg.choice([1,2,3])*.25
                    if j//q==3:z=sparse(z,rg,s.phase_bits,progress,'mixed')
                else:
                    # mixture of local one-coordinate and escape mutations;
                    # modest multi-locus mutation lets near-neutral edits link.
                    z=sparse(parent,rg,s.phase_bits,progress,'single' if rg.random()<.55 else 'mixed')
                    if j//q==3 and i>=0 and q>1 and rg.random()<.5:
                        donor=a[(i+rg.choice([-1,1]))%q];ix=rg.choice(s.l,min(3,s.l),replace=False);z[ix]=donor[ix]
                batch.append(z);owner.append(i);tags.append(tag)
            z=repair(np.array(batch),0,s.phase_bits);f=s.evaluate(full(s,p,z))
            for i,z0,f0,tag in zip(owner,z,f,tags):
                if i<0:continue
                other=np.delete(ay,i,axis=0);gain=insertion_gain(other,f0[None])[0]-insertion_gain(other,ay[i:i+1])[0]
                if gain>1e-12:
                    if tag:self.bundle_success+=1
                    ed=diff(z0,a[i],0)
                    if 0<np.count_nonzero(np.abs(ed)>1e-10)<=8:self.memory.append((a[i].copy(),ed.copy()))
            self.memory=self.memory[-max(24,6*k):]
            v,y=update_pool(v,y,z,f,pop,k);used+=m;self.t+=1
        return v,y

class SetCrossover:
    """Evolutionary outer archive of evaluated (MA, codebook) individuals.
    Align phase codebooks by objective order prior to set-level crossover.
    Re-evaluate every inherited or recombined phase on the trial geometry.
    Retain rejected geometry-set individuals as evolutionary donors.
    """
    def __init__(self,s,seed,mode='set_cross'):
        self.s=s;self.rng=np.random.default_rng(seed);self.mode=mode;self.archive=[]
    def step(self,p,v,y,k,pop,sigma,progress):
        rg=self.rng;s=self.s;cv,cy=exact(v,y,k);a=cv[np.resize(np.arange(len(cv)),k)]
        self.archive.append((p.copy(),cv.copy(),cy.copy()))
        # Keep distinct geometries; best quality and a random diversity tail.
        unique={}
        for pp,vv,ff in self.archive:
            key=pp.tobytes()
            if key not in unique or hv(ff)>hv(unique[key][2]):unique[key]=(pp,vv,ff)
        ranked=sorted(unique.values(),key=lambda g:hv(g[2]),reverse=True)
        self.archive=ranked[:5]+ranked[5:][-3:]
        d=rg.normal(size=(2,s.dp));d*=np.sqrt(s.dp)/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-12)
        ps=[np.clip(p+sign*sigma*j,-1,1) for j in d for sign in (-1,1)]
        candidates=[]
        for i in range(4):
            z=ps[i];donor=a.copy()
            if len(self.archive)>1:
                ids=rg.choice(len(self.archive),min(2,len(self.archive)),replace=False)
                g1,d1,f1=self.archive[ids[0]];g2,d2,f2=self.archive[ids[-1]]
                if self.mode!='set_cross_no_de' and i>=2:
                    z=np.clip(p+rg.uniform(.35,.85)*(g1-g2)+.25*sigma*d[i%2],-1,1)
                    if np.allclose(z,p):z=ps[i]
                g1,d1,f1=self.archive[int(rg.integers(len(self.archive)))]
                donor=d1[np.resize(np.arange(len(d1)),k)]
                if self.mode=='set_cross_unaligned':donor=donor[rg.permutation(k)]
            b=[]
            for j in range(k):
                w=a[j].copy()
                if self.mode=='set_cross_nophase':
                    w=sparse(w,rg,s.phase_bits,progress)
                else:
                    # sparse aligned donor inheritance + one fresh mutation
                    mask=rg.random(s.l)<rg.choice([.08,.20,.45]);w[mask]=donor[j,mask]
                    w=sparse(w,rg,s.phase_bits,progress,'single')
                b.append(w)
            # inherited parent and donor evaluated at new geometry, no stale scores
            probe=np.concatenate([a,donor if self.mode!='set_cross_nophase' else np.array([sparse(t,rg,s.phase_bits,progress) for t in a]),np.array(b)])
            probe=repair(probe,0,s.phase_bits)
            f=s.evaluate(full(s,z,probe));vv,ff=exact(probe,f,k)
            self.archive.append((z.copy(),vv.copy(),ff.copy()))
            candidates.append((z,probe,f,hv(ff)))
        # exact cardinality HV, not recombination-score surrogate
        pp,vv,ff,score=max(candidates,key=lambda g:g[3])
        if score>hv(cy)+1e-12:
            ids=nd_indices(ff);return pp,vv[ids],ff[ids],min(.20,sigma*1.08),True,12*k
        return p,v,y,max(.015,sigma*.88),False,12*k

class ContextDE:
    """Dynamic codebook decomposition. Each group solves exact marginal HV
    replacement of one deployed slot, conditioning on other K-1 slots.
    Retains dominated individuals as DE parents. Crossover borrows parents
    from neighboring groups; all scoring uses already evaluated objectives.
    """
    def __init__(self,s,pop,k,seed,method):
        self.s=s;self.pop=pop;self.k=k;self.rng=np.random.default_rng(seed);self.mode=method
        self.groups=[g for g in np.array_split(np.arange(pop),k) if len(g)]
        self.lastp=None;self.xx=None;self.yy=None;self.bundles=0;self.bundle_success=0
    def score(self,ay,y,i,norm):
        if 'fixed' in self.mode:
            w=(i+.5)/self.k;return -np.max(np.array([w,1-w])*(1.05-y/norm),axis=1)
        return insertion_gain(np.delete(ay,i,axis=0),y)
    def step(self,p,v,y,k,n,progress,pop):
        s=self.s;rg=self.rng
        a,ay=exact(v,y,k)
        # pad slots only if fewer than K distinct nondominated outcomes;
        # their exact context may be equivalent, still valid.
        q=len(a);idx=np.resize(np.arange(q),k);a=a[idx];ay=ay[idx]
        norm=np.maximum(y.max(0),1e-12)
        if self.lastp is None or not np.array_equal(p,self.lastp):
            self.xx=np.empty((pop,s.l));self.yy=np.empty((pop,2));self.lastp=p.copy()
            for i,js in enumerate(self.groups):
                sc=self.score(ay,y,i,norm);o=np.argsort(-sc);ids=o[np.resize(np.arange(min(len(o),len(js))),len(js))]
                self.xx[js]=v[ids];self.yy[js]=y[ids]
        z=np.empty((pop,s.l));owner=np.empty(pop,int)
        # ensure selected anchors are available as parents; inject best
        # archive alternative per subproblem every generation.
        for i,js in enumerate(self.groups):
            sc=self.score(ay,self.yy[js],i,norm)
            best=np.argmax(self.score(ay,y,i,norm))
            worst=js[np.argmin(sc)];self.xx[worst]=v[best];self.yy[worst]=y[best]
        for i,js in enumerate(self.groups):
            owner[js]=i;sc=self.score(ay,self.yy[js],i,norm);best=self.xx[js[np.argmax(sc)]]
            neigh=np.concatenate(self.groups[max(0,i-1):min(k,i+2)])
            for j in js:
                a0=self.xx[j]
                if rg.random()<.50 and 'pure' not in self.mode:
                    # positive variation diversity: occasionally focus selected
                    # deployment slot, usually preserve distinct subpopulation ancestry
                    parent=best if rg.random()<.45 else a0
                    z[j]=sparse(parent,rg,s.phase_bits,progress,'single' if rg.random()<.42 else 'mixed')
                else:
                    pool=neigh[neigh!=j] if rg.random()<.35 else js[js!=j]
                    if len(pool)<3:pool=np.delete(np.arange(pop),j)
                    r0,r1,r2=rg.choice(pool,3,replace=False)
                    d=rg.uniform(.30,.85)*diff(self.xx[r1],self.xx[r2],0)
                    mutant=a0+rg.uniform(.25,.8)*diff(best,a0,0)+d if rg.random()<.65 else self.xx[r0]+d
                    active=rg.random(s.l)<rg.choice([.12,.3,.6,.9],p=[.3,.3,.25,.15]);active[rg.integers(s.l)]=True
                    z[j]=np.where(active,mutant,a0)
        z=repair(z[:n],0,s.phase_bits)
        same=np.all(z==self.xx[:n],axis=1)
        for j in np.flatnonzero(same):z[j]=repair(sparse(z[j],rg,s.phase_bits,progress,'single')[None],0,s.phase_bits)[0]
        f=s.evaluate(full(s,p,z))
        # contextual target-to-child selection; occasional neighbor replacement
        for i,js in enumerate(self.groups):
            ids=js[js<n]
            if not len(ids):continue
            old=self.score(ay,self.yy[ids],i,norm);new=self.score(ay,f[ids],i,norm)
            good=ids[new>old+1e-12];self.xx[good]=z[good];self.yy[good]=f[good]
            # injection of the best locally evaluated offspring if it is better
            # than a poorly performing candidate, but not duplicate genotype.
            b=ids[np.argmax(new)]
            if not np.any(np.all(self.xx[js]==z[b],axis=1)):
                old2=self.score(ay,self.yy[js],i,norm);worst=js[np.argmin(old2)]
                if self.score(ay,f[b:b+1],i,norm)[0]>old2.min()+1e-12:self.xx[worst]=z[b];self.yy[worst]=f[b]
        return update_pool(v,y,z,f,pop,k)

class Sweep:
    """Discrete set-conditioned complete-symbol coordinate families.
    Visit coordinates without replacement per slot, evaluate all three
    alternative symbols, then build masked multi-coordinate offspring using
    exact contextual gain. Non-positive moves may form escape proposals.
    """
    def __init__(self,s,k,seed,mode):
        assert s.phase_bits==2
        self.s=s;self.rng=np.random.default_rng(seed);self.mode=mode;self.k=k
        self.order=np.array([self.rng.permutation(s.l) for _ in range(k)])
        self.ptr=np.zeros(k,int);self.lastp=None;self.bundles=0;self.bundle_success=0
    def coord(self,i):
        if self.mode=='sweep_random':return self.rng.integers(self.s.l)
        if self.ptr[i]==self.s.l:self.order[i]=self.rng.permutation(self.s.l);self.ptr[i]=0
        j=self.order[i,self.ptr[i]];self.ptr[i]+=1;return j
    def step(self,p,v,y,k,n,progress,pop):
        s=self.s;rg=self.rng;av,ay=exact(v,y,k);q=len(av)
        if self.lastp is None or not np.array_equal(self.lastp,p):
            self.ptr[:]=0;self.lastp=p.copy()
        # at most 3/4 batch explores categorical alternatives; rest exploits
        # the observed contextual score changes (same actual objective budget).
        n1=max(1,(n*3)//4);z=[];own=[];coords=[]
        for i in range(q):
            count=n1//q+(i<n1%q)
            for j in range(0,count,3):
                ix=self.coord(i)
                for sym in rg.permutation([1,2,3])[:min(3,count-j)]:
                    w=av[i].copy();w[ix]+=sym/4;z.append(w);own.append(i);coords.append(ix)
        z=repair(np.array(z),0,2);f=s.evaluate(full(s,p,z));own=np.array(own);coords=np.array(coords)
        rows=[];tags=[];n2=n-n1
        for i in range(q):
            ids=np.flatnonzero(own==i);oth=np.delete(ay,i,axis=0)
            gain=insertion_gain(oth,f[ids])-insertion_gain(oth,ay[i:i+1])[0]
            o=ids[np.argsort(-gain)];chosen=[];used=set()
            for t in o:
                if int(coords[t]) not in used:chosen.append(t);used.add(int(coords[t]))
            pos=sum(gain>1e-12);good=ids[gain>1e-12]
            for j in range(n2//q+(i<n2%q)):
                tag=-1
                if len(chosen)>=2 and self.mode!='sweep_no_combo' and j%3!=2:
                    # rank best phase allele per coordinate. Construct
                    # multi-coordinate child; actual set HV evaluated below.
                    count=min(len(chosen),2+j%3)
                    pick=chosen[:count]
                    if j%2==1:pick=rg.choice(chosen,min(count+1,len(chosen)),replace=False)
                    w=av[i].copy()
                    for t in pick:w[coords[t]]=z[t,coords[t]]
                    if pos==0:w=sparse(w,rg,2,progress,'mixed')
                    tag=i;self.bundles+=1
                elif len(good):
                    w=sparse(z[good[np.argmax(gain[gain>1e-12])]],rg,2,progress,'mixed')
                else:
                    w=sparse(av[i] if rg.random()<.8 else v[rg.integers(len(v))],rg,2,progress,'big')
                rows.append(w);tags.append(tag)
        if rows:
            w=repair(np.array(rows),0,2);g=s.evaluate(full(s,p,w))
            for i,tag in enumerate(tags):
                if tag>=0:
                    oth=np.delete(ay,tag,axis=0)
                    self.bundle_success+=int(insertion_gain(oth,g[i:i+1])[0]>insertion_gain(oth,ay[tag:tag+1])[0]+1e-12)
            z=np.concatenate([z,w]);f=np.concatenate([f,g])
        return update_pool(v,y,z,f,pop,k)
