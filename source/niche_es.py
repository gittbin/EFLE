"""Exploratory Gate 3 alternative: Reference-Niche Evolution with shared-variable racing.
Requires sage.py; uses identical channel/evaluation accounting.
"""
import numpy as np
from sage import (repair, full, diff, choose_codebook, geom_step, de_search,
                  hv, nd_indices, metrics, write_csv)
from gate1_core import joint, fixed, archive
from gate2_core import phase_propose, discover

class NicheES:
    """Reference-niche evolutionary search, independent self-adaptation.
    Offspring are sparse/dense mutations of reference anchors.
    The accepted displacement is inherited as an evolution direction.
    """
    def __init__(self,pop,l,seed,bits,learn=True,path=True):
        self.rng=np.random.default_rng(seed);self.k=max(4,pop//6);self.l=l;self.bits=bits;self.learn=learn;self.use_path=path
        self.scale=np.full(self.k,.08);self.path=np.zeros((self.k,l))
        self.last=None
        # objectives normalized online by observed archive maxima
        self.weights=np.column_stack([np.linspace(.02,.98,self.k),np.linspace(.98,.02,self.k)])
    def choose(self,y):
        scale=np.maximum(y.max(0),1e-12)
        yn=y/scale
        # achievement scalarization: each reference direction maximizes a
        # weighted min relative to ideal; weak sum breaks ties.
        # Weight endpoints focus on one objective.
        score=-np.max(self.weights[:,None,:]*(1.05-yn[None,:,:]),axis=2)+.05*np.sum(self.weights[:,None,:]*yn[None,:,:],axis=2)
        return np.argmax(score,axis=1),scale
    def step(self,s,p,v,y,pop):
        rg=self.rng;ids,norm=self.choose(y);anchor=v[ids];ay=y[ids]
        batch=[];owner=[]
        for i in range(self.k):
            q=pop//self.k+(i<pop%self.k)
            for j in range(q):
                if self.use_path and j==0 and np.linalg.norm(self.path[i])>0:
                    d=self.path[i]*rg.uniform(.5,1.5)
                elif self.bits:
                    k=int(rg.choice([1,2,3,5],p=[.50,.25,.15,.10]))
                    d=np.zeros(self.l);jj=rg.choice(self.l,min(k,self.l),replace=False)
                    d[jj]=rg.choice([-1,1],len(jj))/2**self.bits
                else:
                    k=int(rg.choice([1,2,4,max(4,int(np.sqrt(self.l))),self.l],p=[.22,.18,.2,.25,.15]))
                    jj=rg.choice(self.l,min(k,self.l),replace=False)
                    d=np.zeros(self.l);d[jj]=rg.normal(0,self.scale[i],len(jj))
                    if j%2==1 and i>0 and rg.random()<.3:
                        d+=.35*diff(anchor[i-1],anchor[i],0)
                batch.append(anchor[i]+d);owner.append(i)
        child=repair(np.array(batch),0,self.bits);f=s.evaluate(full(s,p,child));owner=np.array(owner)
        for i in range(self.k):
            jj=np.where(owner==i)[0]
            def utility(g):
                yn=g/norm
                return -np.max(self.weights[i]*(1.05-yn),axis=-1)+.05*np.sum(self.weights[i]*yn,axis=-1)
            score=utility(f[jj]);b=jj[np.argmax(score)];old=float(utility(ay[i]))
            if not self.learn:continue
            if utility(f[b])>old+1e-10:
                self.path[i]=.65*self.path[i]+.35*diff(child[b],anchor[i],0);
                self.scale[i]=min(.20,self.scale[i]*1.06)
            else:
                self.path[i]*=.75;self.scale[i]=max(.018,self.scale[i]*.94)
        vv,yy=choose_codebook(np.concatenate([v,child]),np.concatenate([y,f]),pop)
        return (vv,yy) if hv(yy)>=hv(y)-1e-12 else (v,y)

def race_init(s,pop,batches,seed,mode='race'):
    """Compare multiple MA groups with common codebook, not individual joint
    Pareto points. A one-stage racing screen with 8 geometry candidates and
    4 survivor budgets, using exactly the Gate2 initialization budget."""
    rg=np.random.default_rng(seed+30371)
    if mode=='original':
        return discover(s,pop,batches,seed,rg)
    if mode=='de_original':
        from sage import common_init
        return common_init(s,pop,batches,seed)
    # 1/3 joint discovery, rest of half-budget: 8 screens + 4 parallel survivor refinements.
    bd=batches//3;rem=batches//2-bd
    if rem<12:
        return race_init(s,pop,batches,seed,'de_original' if s.phase_bits else 'original')
    x,y=de_search(s,pop,bd,seed) if s.phase_bits else joint(s,pop,bd,seed)
    o=np.argsort(y[:,0]);indices=o[np.rint(np.linspace(0,len(o)-1,8)).astype(int)]
    vv,_=choose_codebook(x[:,s.dp:],y,pop)
    # common probe includes distinct phases from discovered front + random proposals.
    probe=np.concatenate([vv,rg.random((pop-len(vv),s.l))],axis=0)
    probe=repair(probe,0,s.phase_bits)
    candidates=[]
    for i in indices:
        p=x[i,:s.dp];f=s.evaluate(full(s,p,probe));v,z=choose_codebook(probe,f,pop)
        candidates.append((p.copy(),v,z))
    survivors=sorted(candidates,key=lambda a:hv(a[2]),reverse=True)[:4]
    budget=rem-8
    # phase refinement per candidate; exactly budget batches.
    out=[]
    for j,(p,v,z) in enumerate(survivors):
        q=budget//4+(j<budget%4)
        if q:
            # original NSGA-II screening for continuous; discrete DE for bits
            xx,yy=de_search(s,pop,q,int(rg.integers(2**31)),p,v) if s.phase_bits else fixed(s,p,pop,q,int(rg.integers(2**31)),v)
            v,z=choose_codebook(np.concatenate([v,xx[:,s.dp:]]),np.concatenate([z,yy]),pop)
        out.append((p,v,z))
    return max(out,key=lambda a:hv(a[2]))

def niche(s,pop,batches,seed,mode='race',geometry=True,mix=True,track=False,archive_only=False,learn=True,path=True,sparse_control=False):
    start=s.evals;p,v,y=race_init(s,pop,batches,seed,mode)
    es=NicheES(pop,s.l,seed+554,s.phase_bits,learn,path)
    rg=np.random.default_rng(seed+452);sigma=.10;rem=batches//2;used=0
    h=[dict(evals=s.evals-start,hv=hv(y),stage='initial',accepted=0)]
    while used<rem:
        old=hv(y)
        if geometry and used%12==0 and used+3<=rem:
            p,v,y,sigma,ok,cost=geom_step(s,p,v,y,pop,rg,sigma,True);stage='geometry'
        else:
            # alternate niche ES with traditional archive mutation to preserve
            # broad coverage. Ablate by setting mix=False.
            if archive_only or (mix and used%3==0):
                child=phase_propose(v,y,pop,rg,s.phase_bits,.11-.085*used/rem)
                f=s.evaluate(full(s,p,child));vv,yy=choose_codebook(np.concatenate([v,child]),np.concatenate([y,f]),pop)
                if hv(yy)>=hv(y):v,y=vv,yy
                stage='archive'
            elif sparse_control:
                order=np.argsort(y[:,0]);ids=order[np.rint(np.linspace(0,len(order)-1,pop)).astype(int)]
                rg.shuffle(ids);child=v[ids].copy()
                for j in range(pop):
                    if s.phase_bits:
                        k=int(rg.choice([1,2,3,5],p=[.50,.25,.15,.10]))
                        jj=rg.choice(s.l,min(k,s.l),replace=False);child[j,jj]+=rg.choice([-1,1],len(jj))/2**s.phase_bits
                    else:
                        k=int(rg.choice([1,2,4,max(4,int(np.sqrt(s.l))),s.l],p=[.22,.18,.2,.25,.15]))
                        jj=rg.choice(s.l,min(k,s.l),replace=False);child[j,jj]+=rg.normal(0,.08,len(jj))
                child=repair(child,0,s.phase_bits);f=s.evaluate(full(s,p,child))
                vv,yy=choose_codebook(np.concatenate([v,child]),np.concatenate([y,f]),pop)
                if hv(yy)>=hv(y):v,y=vv,yy
                stage='sparse_control'
            else:v,y=es.step(s,p,v,y,pop);stage='niche'
            ok=hv(y)>old;cost=1
        used+=cost;h.append(dict(evals=s.evals-start,hv=hv(y),stage=stage,accepted=int(ok)))
    assert s.evals-start==pop*batches and np.all(np.diff([r['hv'] for r in h])>=-1e-8)
    return (full(s,p,v),y,h) if track else (full(s,p,v),y)
