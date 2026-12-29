"""Capacity-conditioned model-assisted evolution for quantized MA-RIS.

Analytic Jacobian of individual user rates and probe illumination wrt real
and imaginary RIS phasors at a shared MA geometry. It includes derivatives
through the RZF normalization. The model is not an objective oracle at a
new RIS configuration. Every candidate returned to the archive is measured
using the original exact evaluator. Model construction is explicitly charged
8 objective-evaluation-equivalent tokens by default, with actual exact calls
and model/proxy counts reported separately. Gray-box method, not black-box.
"""
import numpy as np
from gate1_core import hv,nd_indices
from gate2_core import full
from sage import repair
from capacity import exact,update_pool,insertion_gain,geom_trial,sparse
from niche_es import race_init

def channel(s,p):
    """Physical channel components at a fixed MA geometry."""
    pos=s.centers+s.span*p.reshape(s.m,2)
    ad=np.exp(2j*np.pi*np.einsum('md,upd->upm',pos,s.ud))
    hd=s.direct_gain*np.einsum('up,upm->um',s.cd,ad)
    ab=np.exp(2j*np.pi*np.einsum('md,pd->pm',pos,s.ub))
    g=s.br_coeff@ab
    C=s.ris_gain*s.ru.T[:,:,None]*g[:,None,:] # L,U,M
    return hd,C

def components(s,Hc):
    """User rates/probe powers; same deterministic RZF as Scenario.evaluate."""
    H=Hc[:s.k];T=Hc[s.k:];HH=H.conj().T
    A=H@HH+s.alpha*np.eye(s.k)
    Ainv=np.linalg.solve(A,np.eye(s.k))
    W0=HH@Ainv;norm=max(np.linalg.norm(W0),1e-12);W=W0/norm
    Q=H@W;P=T@W
    power=np.abs(Q)**2;sig=np.diag(power);total=power.sum(1)+s.noise
    interf=np.maximum(total-sig,1e-12)
    rate=np.log2(1+sig/interf);illum=np.sum(np.abs(P)**2,axis=1)
    return np.r_[rate,illum],(H,T,Ainv,W0,norm,W,Q,P,total,interf)

def jacobian(s,p,theta,precomputed=None):
    """Exact derivative of components wrt phasor real/imag directions.
    All derivatives share one exact RZF forward state, not L new oracle calls.
    """
    hd,C=channel(s,p) if precomputed is None else precomputed
    v=np.exp(2j*np.pi*theta)
    c,st=components(s,hd+np.einsum('l,lum->um',v,C))
    H,T,Ainv,W0,norm,W,Q,P,total,interf=st
    D=np.concatenate([C,1j*C],axis=0)
    dH=D[:,:s.k];dT=D[:,s.k:];dHH=dH.conj().transpose(0,2,1)
    dA=dH@H.conj().T+H@dHH
    dW0=dHH@Ainv-(W0@dA)@Ainv
    dnorm=np.real(np.sum(W0.conj()[None]*dW0,axis=(1,2)))/norm
    dW=dW0/norm-W[None]*dnorm[:,None,None]/norm
    dQ=dH@W+H@dW;dP=dT@W+T@dW
    dpow=2*np.real(Q.conj()[None]*dQ)
    dsig=np.diagonal(dpow,axis1=1,axis2=2);dtot=dpow.sum(2)
    dr=(dtot/total[None]-(dtot-dsig)/interf[None])/np.log(2)
    di=2*np.real(np.sum(P.conj()[None]*dP,axis=2))
    J=np.concatenate([dr,di],axis=1)
    J=np.stack([J[:s.l],J[s.l:]],axis=1)
    return c,J

def objective(s,c):
    return np.column_stack([np.maximum(0,np.min(c[...,:s.k],axis=-1)),np.maximum(0,np.min(c[...,s.k:],axis=-1))])

def test_jacobian():
    from gate1_core import Scenario
    rng=np.random.default_rng(717)
    for profile in ('mixed','ris_dominant'):
        s=Scenario(42,profile,l_side=4,phase_bits=2)
        p=rng.uniform(-1,1,s.dp);theta=rng.integers(4,size=s.l)/4
        h,C=channel(s,p);v=np.exp(2j*np.pi*theta);base=h+np.einsum('l,lum->um',v,C)
        comp,J=jacobian(s,p,theta,(h,C))
        exact_y=s.evaluate(full(s,p,theta[None]))[0]
        assert np.allclose(objective(s,comp[None])[0],exact_y,rtol=1e-9,atol=1e-9)
        for j in (0,3,s.l-1):
            for d in range(2):
                eps=1e-6;dir=C[j]*(1j if d else 1)
                oracle=(components(s,base+eps*dir)[0]-components(s,base-eps*dir)[0])/(2*eps)
                assert np.allclose(J[j,d],oracle,rtol=1e-5,atol=1e-6),(J[j,d],oracle)
    print('Analytic channel/RZF Jacobian verified by finite differences.',flush=True)

class EditEvolution:
    def __init__(self,s,seed,mode='model_evo',cost=8):
        self.s=s;self.rng=np.random.default_rng(seed);self.mode=mode;self.cost=cost
        self.p=None;self.cache={};self.visited=set();self.ch=None
        self.calls=0;self.tokens=0;self.proxies=0;self.charges=0
        self.hits=0;self.proposals=0;self.pred_improved=0;self.true_improved=0;self.transport_hits=0;self.comp_cache={}
    def set_geometry(self,p):
        if self.p is None or not np.array_equal(self.p,p):
            self.p=p.copy();self.cache={};self.visited=set();self.ch=channel(self.s,p);self.comp_cache={};self.sources={}
    def cost_for(self,a):
        return 0 if a.tobytes() in self.cache else self.cost
    def get(self,p,a):
        key=a.tobytes()
        if key not in self.cache:
            c,J=jacobian(self.s,p,a,self.ch)
            # Analytic model contains one exact forward pass and derivative
            # work. Charge a conservative fixed token cost, not hidden calls.
            self.s.evals+=self.cost;self.calls+=1;self.tokens+=self.cost
            self.cache[key]=(c,J);self.comp_cache[key]=c;self.sources[key]=a.copy()
        else:self.hits+=1
        return self.cache[key]
    def score(self,y,other,parent,norm):
        if self.mode=='model_scalar':
            gap=np.maximum(1.05-parent/norm,1e-8);w=np.array([gap[1],gap[0]])/gap.sum()
            return -np.max(w*(1.05-y/norm),axis=1)
        return insertion_gain(other,y)
    def generate(self,p,a,parent,other,comp,J,n,norm,progress):
        s=self.s;rg=self.rng;L=s.l;S=2**s.phase_bits
        lv=np.rint(a*S).astype(int)%S
        coords=np.repeat(np.arange(L),S-1)
        levels=(lv[:,None]+np.arange(1,S)[None,:])%S;levels=levels.ravel()
        dv=np.exp(2j*np.pi*levels/S)-np.exp(2j*np.pi*a[coords])
        e=dv.real[:,None]*J[coords,0]+dv.imag[:,None]*J[coords,1]
        yp=objective(s,comp[None]+e);sc=self.score(yp,other,parent,norm);self.proxies+=len(e)
        rank=np.argsort(-sc,kind='stable')
        # Complete single-edit candidates; model-assisted EA additionally
        # evolves combinations of edit alleles (chromosome is a sparse mask).
        designs=[];preds=[];scores=[];kind=[]
        for j in rank[:min(len(rank),max(16,n*4))]:
            d=a.copy();d[coords[j]]=levels[j]/S
            designs.append(d);preds.append(yp[j]);scores.append(sc[j]);kind.append(1)
        if self.mode not in ('model_single','model_greedy_single'):
            # Deterministic greedy forward additive proxy is a strong
            # model-access-matched local search control.
            if self.mode=='model_greedy':
                for first in rank[:min(8,len(rank))]:
                    chosen=[int(first)];delta=e[first].copy();used={int(coords[first])}
                    for _ in range(4):
                        yy=objective(s,comp[None]+delta+e);score=self.score(yy,other,parent,norm);self.proxies+=len(e)
                        score[np.isin(coords,list(used))]=-np.inf
                        j=int(np.argmax(score))
                        if not np.isfinite(score[j]):break
                        chosen.append(j);used.add(int(coords[j]));delta+=e[j]
                        d=a.copy();d[coords[chosen]]=levels[chosen]/S
                        designs.append(d);preds.append(objective(s,(comp+delta)[None])[0]);scores.append(score[j]);kind.append(len(chosen))
            else:
                top=rank[:min(len(rank),max(24,3*n))]
                # Rank-selected alleles, bias but do not force top single
                # choices; complementary component effects can improve min.
                pool=[];delta=[];sizes=[]
                for j in range(max(80,12*n)):
                    size=int(rg.choice([2,3,4,6,8],p=[.34,.27,.20,.14,.05]))
                    # preserve alternative mutation lineages; 20% uniformly
                    # sampled allele parents, others from ranked edit pool.
                    chosen=[];seen=set()
                    for t in range(size*3):
                        ix=int(rg.choice(top)) if rg.random()<.80 else int(rg.integers(len(e)))
                        if int(coords[ix]) in seen:continue
                        chosen.append(ix);seen.add(int(coords[ix]))
                        if len(chosen)>=size:break
                    if len(chosen)<2:continue
                    d=a.copy();d[coords[chosen]]=levels[chosen]/S
                    pool.append(d);delta.append(e[chosen].sum(0));sizes.append(len(chosen))
                if pool:
                    yy=objective(s,comp[None]+np.array(delta));score=self.score(yy,other,parent,norm);self.proxies+=len(pool)
                    order=np.argsort(-score,kind='stable')[:max(16,4*n)]
                    for j in order:designs.append(pool[j]);preds.append(yy[j]);scores.append(score[j]);kind.append(sizes[j])
        # Prevent wasting exact calls on previously evaluated genotypes at
        # this geometry (within guided methods; also tested random control).
        ids=np.argsort(-np.array(scores),kind='stable');out=[];pred=[];seen=set(self.visited)
        # Select a diverse proxy-ranked pool. Each child is exactly measured.
        for t in range(n):
            valid=[int(i) for i in ids if designs[i].tobytes() not in seen]
            if not valid:break
            if self.mode=='model_greedy_single' or self.mode=='model_greedy':i=valid[0]
            elif self.mode=='model_random':i=int(rg.choice(valid))
            else:
                if t==0:
                    singles=[i for i in valid if kind[i]==1];i=singles[0] if singles else valid[0]
                elif t==1:
                    multis=[i for i in valid if kind[i]>1];i=multis[0] if multis else valid[0]
                elif t%4==3:
                    # one scout in four: not selected by model
                    x=repair(sparse(a,rg,s.phase_bits,progress,'mixed')[None],0,s.phase_bits)[0]
                    if x.tobytes() not in seen:out.append(x);pred.append(np.array([np.nan,np.nan]));seen.add(x.tobytes());continue
                    i=valid[0]
                else:
                    top=valid[:min(12,len(valid))]
                    # prefer distinct edit masks among top scored candidates
                    if out:
                        o=np.array(out)
                        # prediction rank remains primary, diversity as stochastic tie hedge
                        i=top[int(rg.choice(len(top),p=np.exp(-np.arange(len(top))/3)/np.exp(-np.arange(len(top))/3).sum()))]
                    else:i=top[0]
            out.append(designs[i]);pred.append(preds[i]);seen.add(designs[i].tobytes())
        while len(out)<n:
            z=repair(sparse(a,rg,s.phase_bits,progress,'mixed')[None],0,s.phase_bits)[0]
            if z.tobytes() in seen:
                z=repair(sparse(a,rg,s.phase_bits,progress,'big')[None],0,s.phase_bits)[0]
            out.append(z);pred.append(np.array([np.nan,np.nan]));seen.add(z.tobytes())
        return np.array(out),np.array(pred)

    def step(self,p,v,y,k,n,pop,progress):
        """Spend exactly n charged tokens, model cost subtracted before real
        offspring. Models reused only at identical phase and MA geometry."""
        s=self.s;rg=self.rng;self.set_geometry(p);start=s.evals
        a,ay=exact(v,y,k);q=len(a);norm=np.maximum(y.max(0),1e-12)
        self.visited.update(z.tobytes() for z in v)
        # Build models only with room for actual tests. Rotate slots to avoid
        # starving a preference lineage under very small leftover budget.
        order=rg.permutation(q)
        avail=n;models={}
        for i in order:
            cost=self.cost_for(a[i])
            if avail-cost>=max(1,len(models)+1):
                models[i]=self.get(p,a[i]);avail-=cost
        # Allocate actual offspring across model-enabled anchors, no free
        # objective calls. With insufficient tokens use sparse fallback.
        num=n-(s.evals-start);assert num>=1
        zs=[];ps=[];owner=[]
        if models:
            ids=list(models)
            for j,i in enumerate(ids):
                count=num//len(ids)+(j<num%len(ids))
                if count==0:continue
                z,pred=self.generate(p,a[i],ay[i],np.delete(ay,i,axis=0),*models[i],count,norm,progress)
                zs.extend(z);ps.extend(pred);owner.extend([i]*count)
        else:
            for j in range(num):
                i=j%q;zs.append(repair(sparse(a[i],rg,s.phase_bits,progress)[None],0,s.phase_bits)[0]);ps.append(np.array([np.nan,np.nan]));owner.append(i)
        z=np.array(zs);pred=np.array(ps);f=s.evaluate(full(s,p,z));self.proposals+=len(z)
        for i in range(q):
            ids=np.flatnonzero(np.array(owner)==i);other=np.delete(ay,i,axis=0)
            self.true_improved+=int(np.sum(insertion_gain(other,f[ids])>insertion_gain(other,ay[i:i+1])[0]+1e-12))
            good=ids[np.all(np.isfinite(pred[ids]),axis=1)]
            self.pred_improved+=int(np.sum(insertion_gain(other,pred[good])>insertion_gain(other,ay[i:i+1])[0]+1e-12))
        self.visited.update(w.tobytes() for w in z)
        assert s.evals-start==n
        return update_pool(v,y,z,f,pop,k)

def model_optimize(s,pop,batches,k,seed,method='model_evo',cost=8,chunk=64,diagnostics_sink=None,trace_sink=None):
    import time
    clock=time.perf_counter()
    start=s.evals;budget=pop*batches
    initial=batches//2
    assert initial>=24 and initial%24==0
    assert initial>=24
    p,v,y=race_init(s,pop,initial,seed,'de_original' if s.phase_bits else 'original')
    from lineage import LineageEvolution
    es=(LineageEvolution if method.startswith('lineage') else TransportEditEvolution if method.startswith('model_transport') else CalibratedEditEvolution if method in ('model_calibrated','model_mask_uncal') else EditEvolution)(s,seed+707,method,cost);rg=np.random.default_rng(seed+452);sigma=.10
    init=s.evals-start;phase_spent=0;last_geom=-384
    hvk=lambda y:hv(y[__import__('capacity').exact_ids(y,k)])
    def row(stage,ok):
        spent=s.evals-start
        return dict(evals=spent,hv=hvk(y),stage=stage,accepted=int(ok),bundles=0,bundle_success=0,
            model_calls=es.calls,model_tokens=es.tokens,exact_calls=spent-es.tokens,proxy_candidates=es.proxies,
            model_cache_hits=es.hits,transport_hits=es.transport_hits,proposals=es.proposals,pred_improved=es.pred_improved,true_improved=es.true_improved,repro_trials=getattr(es,'repro_trials',0),repro_success=getattr(es,'repro_success',0),round1_trials=getattr(es,'round1_trials',0),round1_success=getattr(es,'round1_success',0))
    hist=[row('initial',0)]
    if trace_sink is not None: trace_sink.append([s.evals-start,time.perf_counter()-clock,hist[-1]['hv']])
    while s.evals-start<budget:
        rem=budget-(s.evals-start);old=hvk(y);progress=(s.evals-start-init)/max(1,budget-init)
        if phase_spent-last_geom>=384 and rem>=12*k:
            p,v,y,sigma,ok,_=geom_trial(s,p,v,y,k,pop,rg,sigma,'plain',progress)
            stage='geometry';last_geom=phase_spent
        else:
            n=min(chunk,rem);v,y=es.step(p,v,y,k,n,pop,progress);phase_spent+=n;stage='phase';ok=hvk(y)>old+1e-12
        assert hvk(y)>=old-1e-8
        hist.append(row(stage,ok))
        if trace_sink is not None: trace_sink.append([s.evals-start,time.perf_counter()-clock,hist[-1]['hv']])
    assert s.evals-start==budget
    cv,cy=exact(v,y,k)
    if diagnostics_sink is not None:diagnostics_sink.extend(getattr(es,"causal_records",[]))
    return full(s,p,cv),cy,hist

class CalibratedEditEvolution(EditEvolution):
    """Surrogate-assisted edit-mask population. True single-allele probes
    optionally calibrate the local component effect vectors, then a small
    evolutionary population of sparse edit masks undergoes proxy crossover
    and mutation. Select diverse ranked offspring for exact evaluation.
    The derivative cost and all true single/composite evaluations are charged.
    """
    def alleles(self,a,comp,J):
        S=2**self.s.phase_bits;L=self.s.l;lv=np.rint(a*S).astype(int)%S
        coords=np.repeat(np.arange(L),S-1);levels=((lv[:,None]+np.arange(1,S))%S).ravel()
        dv=np.exp(2j*np.pi*levels/S)-np.exp(2j*np.pi*a[coords])
        e=dv.real[:,None]*J[coords,0]+dv.imag[:,None]*J[coords,1]
        return coords,levels,e
    def edits_to_z(self,a,coords,levels,ids):
        z=a.copy();ii=ids[ids>=0];z[coords[ii]]=levels[ii]/2**self.s.phase_bits;return z
    def edit_population(self,a,comp,e,coords,levels,parent,other,norm,n):
        """Proxy-only evolutionary mask population, 2 rounds of crossover /
        mutation. Each mask contains at most 6 distinct coordinate edits."""
        rg=self.rng;S=len(e)
        score0=self.score(objective(self.s,comp[None]+e),other,parent,norm);self.proxies+=S
        ranked=np.argsort(-score0);top=ranked[:min(36,S)];M=64;W=6
        def draw(shape):
            rn=rg.integers(S,size=shape);rt=top[rg.integers(len(top),size=shape)]
            return np.where(rg.random(shape)<.85,rt,rn)
        def fix(A):
            # Preserve first allele per coordinate, padding rejected duplicates.
            A=A.copy()
            for j in range(1,A.shape[1]):
                same=(A[:,j:j+1]>=0)&(A[:,:j]>=0)&(coords[np.maximum(A[:,j:j+1],0)]==coords[np.maximum(A[:,:j],0)])
                A[np.any(same,axis=1),j]=-1
            return A
        def eval_proxy(A):
            yy=objective(self.s,comp[None]+np.sum(e[np.maximum(A,0)]*(A>=0)[...,None],axis=1))
            self.proxies+=len(A);sc=self.score(yy,other,parent,norm)
            return yy,sc
        A=draw((M,W));sizes=rg.choice([2,3,4,5,6],M,p=[.3,.3,.2,.12,.08]);A[np.arange(W)[None]>=sizes[:,None]]=-1;A=fix(A)
        Y,F=eval_proxy(A)
        for _ in range(2):
            # Tournament selection on contextual proxy fitness.
            if self.mode=='model_transport_noevo':
                # Equal proxy evaluation count, same allele ranking and
                # survivor archive; independent random masks, no reproduction.
                children=draw((M,W))
                sz=rg.choice([2,3,4,5,6],M,p=[.3,.3,.2,.12,.08])
                children[np.arange(W)[None]>=sz[:,None]]=-1
                children=fix(children)
            else:
                t=rg.integers(len(A),size=(M,2));i=t[np.arange(M),np.argmax(F[t],axis=1)]
                t=rg.integers(len(A),size=(M,2));j=t[np.arange(M),np.argmax(F[t],axis=1)]
                children=np.where(rg.random((M,W))<.5,A[i],A[j])
                mask=rg.random((M,W))<.18;children=np.where(mask,draw((M,W)),children)
                # occasional deletion or fresh allele ensures variable mutation size
                children=np.where(rg.random((M,W))<.10,-1,children);children=fix(children)
            Y2,F2=eval_proxy(children)
            A=np.concatenate([A,children]);Y=np.concatenate([Y,Y2]);F=np.r_[F,F2]
            # Distinct genotypes in proxy archive. Sort edits (then -1 padding)
            # so mask order is irrelevant to deduplication.
            key=np.sort(A,axis=1);_,ii=np.unique(key,axis=0,return_index=True)
            keep=ii[np.argsort(-F[ii],kind='stable')[:M]]
            A,Y,F=A[keep],Y[keep],F[keep]
        # Merge top singles and optimized multi-edit proxy population.
        choices=[]
        for j in ranked[:min(32,len(ranked))]:
            z=self.edits_to_z(a,coords,levels,np.array([j]));choices.append((score0[j],z,objective(self.s,(comp+e[j])[None])[0],1))
        for ids,yp,sc in zip(A,Y,F):
            if np.sum(ids>=0)<2:continue
            z=self.edits_to_z(a,coords,levels,ids);choices.append((sc,z,yp,int(np.sum(ids>=0))))
        choices.sort(key=lambda t:-t[0])
        return choices
    def step(self,p,v,y,k,n,pop,progress):
        s=self.s;rg=self.rng;self.set_geometry(p);start=s.evals
        a,ay=exact(v,y,k);q=len(a);norm=np.maximum(y.max(0),1e-12)
        self.visited.update(z.tobytes() for z in v)
        models={};avail=n
        for i in rg.permutation(q):
            cost=self.cost_for(a[i])
            if avail-cost>=max(1,len(models)+1):
                models[i]=self.get(p,a[i]);avail-=cost
        num=n-(s.evals-start);assert num>=1
        if not models:
            z=repair(np.array([sparse(a[i%q],rg,s.phase_bits,progress) for i in range(num)]),0,s.phase_bits);f=s.evaluate(full(s,p,z))
            self.proposals+=len(z);return update_pool(v,y,z,f,pop,k)
        # Evaluate a small batch of best predicted single-allele probes; keep
        # exact component changes to calibrate the multi-allele proxy.
        tasks=[];first=[];owners=[];probe_ids=[];pred_first=[]
        for j,i in enumerate(models):
            count=num//len(models)+(j<num%len(models))
            if count==0:continue
            comp,J=models[i];co,lev,e=self.alleles(a[i],comp,J);other=np.delete(ay,i,axis=0)
            yp=objective(s,comp[None]+e);scores=self.score(yp,other,ay[i],norm);self.proxies+=len(e)
            n1=min(max(1,count//3),count) if count>=2 else 0
            # Avoid duplicate coordinate probes; validate top predicted loci.
            chosen=[];used=set()
            for j in np.argsort(-scores):
                if len(chosen)>=n1:break
                if int(co[j]) in used:continue
                z=self.edits_to_z(a[i],co,lev,np.array([j]))
                if z.tobytes() in self.visited:continue
                used.add(int(co[j]));chosen.append(j);first.append(z);owners.append(i);probe_ids.append(j);pred_first.append(yp[j]);self.visited.add(z.tobytes())
            tasks.append((i,count-len(chosen),comp,co,lev,e))
        if first:
            first=np.array(first);true_comp=s.evaluate_components(full(s,p,first));ff=objective(s,true_comp)
            self.proposals+=len(first)
            corrections={}
            for i,j,c,z0 in zip(owners,probe_ids,true_comp,first):
                corrections.setdefault(i,[]).append((j,c));self.comp_cache[z0.tobytes()]=c
        else:first=np.empty((0,s.l));ff=np.empty((0,2));corrections={}
        zs=[];ps=[];own=[]
        for i,count,comp,co,lev,e in tasks:
            if not count:continue
            if self.mode=='model_calibrated' or self.mode.startswith('model_transport'):
                e=e.copy()
                for j,c in corrections.get(i,[]):e[j]=c-comp
            other=np.delete(ay,i,axis=0)
            choices=self.edit_population(a[i],comp,e,co,lev,ay[i],other,norm,count)
            seen=set(self.visited)
            for j in range(count):
                valid=[t for t in choices if t[1].tobytes() not in seen]
                if not valid or (j%5==4 and count>=4):
                    z=repair(sparse(a[i],rg,s.phase_bits,progress,'mixed')[None],0,s.phase_bits)[0];pred=np.array([np.nan,np.nan])
                else:
                    # best multi-edit on first test; subsequent rank selection
                    # across proxy modes, plus unbiased local scout.
                    multi=[t for t in valid if t[3]>1]
                    if j==0 and multi:choice=multi[0]
                    elif j==1:choice=valid[0]
                    else:choice=valid[int(rg.integers(min(5,len(valid))))]
                    _,z,pred,_=choice
                zs.append(z);ps.append(pred);own.append(i);seen.add(z.tobytes())
            self.visited.update(seen)
        if zs:
            z=np.array(zs);cc=s.evaluate_components(full(s,p,z));f=objective(s,cc);self.proposals+=len(z)
            for z0,c0 in zip(z,cc):self.comp_cache[z0.tobytes()]=c0
        else:z=np.empty((0,s.l));f=np.empty((0,2))
        # Count true/estimated improvements in each fixed parent context.
        z=np.concatenate([first,z]);f=np.concatenate([ff,f]);pred=np.array(pred_first+ps);owner=np.array(owners+own)
        for i in range(q):
            ids=np.flatnonzero(owner==i);other=np.delete(ay,i,axis=0);base=insertion_gain(other,ay[i:i+1])[0]
            self.true_improved+=int(np.sum(insertion_gain(other,f[ids])>base+1e-12))
            good=ids[np.all(np.isfinite(pred[ids]),axis=1)]
            self.pred_improved+=int(np.sum(insertion_gain(other,pred[good])>base+1e-12))
        assert s.evals-start==n,(s.evals-start,n)
        return update_pool(v,y,z,f,pop,k)

class TransportEditEvolution(CalibratedEditEvolution):
    """Transport local derivatives across nearby, actually measured RIS
    descendants at the same MA geometry. The exact component vector at the
    descendant is reused, not estimated. A model is reused only if its
    original source is within a small Hamming trust region and the observed
    component residual is small. No recursive chaining of surrogate sources.
    """
    def __init__(self,s,seed,mode,cost):
        super().__init__(s,seed,mode,cost)
        self.radius=2 if mode!='model_transport4' else 4
        self.tol=.35
        self.chosen_source=None
    def find(self,a):
        key=a.tobytes()
        if key not in self.comp_cache or not self.sources:return None
        # vectorized Hamming distance; source is an actual analytic model
        keys=list(self.sources);orig=np.array([self.sources[k] for k in keys])
        h=np.count_nonzero(orig!=a,axis=1)
        order=np.argsort(h)
        for j in order:
            if h[j]>self.radius:break
            k=keys[j];c,J=self.cache[k];v0=np.exp(2j*np.pi*orig[j]);v1=np.exp(2j*np.pi*a);d=v1-v0
            change=np.sum(d.real[:,None]*J[:,0]+d.imag[:,None]*J[:,1],axis=0)
            actual=self.comp_cache[key]-c
            # Component-wise relative normalization removes power/rate scale.
            scale=np.maximum(np.abs(c),.1)
            err=np.linalg.norm((actual-change)/scale)
            denom=max(np.linalg.norm(actual/scale),np.linalg.norm(change/scale),.05)
            if err/denom<=self.tol:return k
        return None
    def cost_for(self,a):
        key=a.tobytes()
        return 0 if key in self.cache or self.find(a) is not None else self.cost
    def get(self,p,a):
        key=a.tobytes()
        if key in self.cache:return super().get(p,a)
        source=self.find(a)
        if source is not None:
            self.hits+=1;self.transport_hits+=1
            return self.comp_cache[key],self.cache[source][1]
        return super().get(p,a)
