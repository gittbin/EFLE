"""Matched-initialization EFLE controls. All accepted objective values are exact."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
import time, platform, hashlib
import numpy as np
from gate1_core import hv, nd_indices
from gate2_core import full, choose_codebook
from capacity import exact, exact_ids, geom_trial, sparse
from sage import de_search, repair
from surrogate import jacobian, objective
from lineage import LineageEvolution
from twc_v4 import rician_scenario, displacement, projected_step

METHODS=('nominal-pg','nominal-lineage','de-pg','de-lineage','de-adaptive',
         'de-no-crossover','de-no-residual','de-uniform-anchor','de-threshold')
AB={'de-no-crossover':'lineage_feedback','de-no-residual':'lineage_noresid',
    'de-uniform-anchor':'lineage_uniform'}

def cpu_name():
    try:
        for line in open('/proc/cpuinfo'):
            if line.startswith('model name'):return line.split(':',1)[1].strip()
    except OSError:pass
    return platform.processor() or platform.machine()

def digest_arrays(*xs):
    h=hashlib.sha256()
    for a in xs:
        a=np.ascontiguousarray(a);h.update(str(a.shape).encode());h.update(a.dtype.str.encode());h.update(a.tobytes())
    return h.hexdigest()

class Recorder:
    """Exact accounting plus raw per-geometry history. Adaptive uses global ND memory.
    Other methods do not use recorded history as a search oracle.
    """
    def __init__(self,s,adaptive=False):
        self.s=s;self.adaptive=adaptive;self.count=0;self.xs=[];self.ys=[]
        self.ax=np.empty((0,s.dp+s.l));self.ay=np.empty((0,2))
        self.ev=s.evaluate;self.ec=s.evaluate_components
        self.exact_seconds=0.;self.record_seconds=0.
        s.evaluate=self.evaluate;s.evaluate_components=self.evaluate_components
    def add(self,x,y):
        t=time.perf_counter()
        self.count+=len(y);self.xs.append(np.asarray(x).copy());self.ys.append(np.asarray(y).copy())
        if self.adaptive:
            ids=nd_indices(y)
            x=np.concatenate([self.ax,x[ids]]);y=np.concatenate([self.ay,y[ids]])
            ids=nd_indices(y);self.ax=x[ids];self.ay=y[ids]
        self.record_seconds+=time.perf_counter()-t
    def evaluate(self,x):
        t=time.perf_counter();y=self.ev(x);self.exact_seconds+=time.perf_counter()-t
        self.add(x,y);return y
    def evaluate_components(self,x):
        t=time.perf_counter();c=self.ec(x);self.exact_seconds+=time.perf_counter()-t
        self.add(x,objective(self.s,c));return c
    def detach(self):
        self.s.evaluate=self.ev;self.s.evaluate_components=self.ec
    def best(self,K):return exact(self.ax,self.ay,K)
    def area(self,K):return hv(self.ay[exact_ids(self.ay,K)])
    def history(self,K,store_local):
        x=np.concatenate(self.xs);y=np.concatenate(self.ys)
        mx,my=exact(x,y,K);p=x[:,:self.s.dp]
        ps,inv=np.unique(p,axis=0,return_inverse=True)
        order=np.argsort(inv,kind='stable');splits=np.r_[0,np.flatnonzero(np.diff(inv[order]))+1,len(order)]
        best_h=-1;bx=by=None;local=[]
        for a,b in zip(splits[:-1],splits[1:]):
            ids=order[a:b]
            if len(ids)>1:ids=ids[nd_indices(y[ids])]
            if store_local:local.append(ids)
            sub=ids[exact_ids(y[ids],K)]
            h=hv(y[sub])
            if h>best_h:best_h=h;bx=x[sub];by=y[sub]
        out=dict(history_mixed_x=mx,history_mixed_y=my,history_shared_x=bx,history_shared_y=by)
        if store_local:
            ids=np.concatenate(local)
            out.update(local_geometry=ps,local_geometry_id=inv[ids].astype(np.int32),
                       local_phase=np.rint(x[ids,self.s.dp:]*2**self.s.phase_bits).astype(np.uint8),local_y=y[ids])
        return out

def de_candidates(s,pop,batches,seed):
    """Unchanged v4 common_init except return all four paid candidate pools.
    Same order, same individual DE calls, same selection by full-pool HV.
    """
    rng=np.random.default_rng(seed+30371);start=s.evals
    assert batches%48==0
    # common_init gets batches//2, so joint B/6 and 4 x B/48.
    half=batches//2
    x,y=de_search(s,pop,half//3,seed)
    order=np.argsort(y[:,0]);idx=order[np.rint(np.linspace(0,len(order)-1,4)).astype(int)]
    anchors=order[np.rint(np.linspace(0,len(order)-1,min(len(order),pop//2))).astype(int)]
    cand=[]
    for i in idx:
        p=x[i,:s.dp].copy();init=np.vstack([x[i,s.dp:],x[anchors,s.dp:]])
        xx,yy=de_search(s,pop,half//24,int(rng.integers(2**31)),p,init)
        v,f=choose_codebook(xx[:,s.dp:],yy,pop);cand.append((p,v,f))
    assert s.evals-start==pop*batches//4
    return cand

def initialize(s,c,seed,nominal):
    if nominal:
        rng=np.random.default_rng(seed);p=np.zeros(s.dp)
        v=rng.integers(2**s.phase_bits,size=(c['pop'],s.l))/2**s.phase_bits
        y=s.evaluate(full(s,p,v))
        return [(p,v,y)]
    return de_candidates(s,c['pop'],c['batches'],seed)

def threshold_anchor(v,y,r):
    feasible=y[:,0]>=r
    if feasible.any():
        ids=np.flatnonzero(feasible);i=ids[np.lexsort((-y[ids,0],-y[ids,1]))[0]]
    else:i=np.lexsort((-y[:,1],-y[:,0]))[0]
    return v[i]

def keep_threshold(v,y,z,f,pop,floors):
    """Preference scouts, no contextual HV selection in phase updates."""
    v=np.concatenate([v,z]);y=np.concatenate([y,f]);ids=nd_indices(y);v=v[ids];y=y[ids]
    if len(y)<=pop:return v,y
    keep=[]
    for r in floors:
        valid=np.flatnonzero(y[:,0]>=r)
        i=int(valid[np.lexsort((-y[valid,0],-y[valid,1]))[0]]) if len(valid) else int(np.lexsort((-y[:,1],-y[:,0]))[0])
        if i not in keep:keep.append(i)
    extra=np.array([i for i in np.argsort(y[:,0]) if i not in keep],int)
    left=pop-len(keep)
    assert left>=0
    if left:keep.extend(extra[np.rint(np.linspace(0,len(extra)-1,left)).astype(int)].tolist())
    return v[keep],y[keep]

def threshold_step(s,p,v,y,n,pop,floors,i,rng):
    """Fixed epsilon sweep: cyclic predeclared floors, exhaustive coordinate symbols in each block.
    Candidate ranking only by feasibility then illumination. All evaluated ND states
    are archived; final deployment uses the same exact K-subset DP.
    """
    anchor=threshold_anchor(v,y,floors[i%len(floors)])
    q=2**s.phase_bits
    z=[]
    for coordinate in rng.permutation(s.l):
        for level in rng.permutation(np.arange(1,q)):
            a=anchor.copy();a[coordinate]+=level/q;z.append(a)
            if len(z)==n:break
        if len(z)==n:break
    while len(z)<n:z.append(sparse(anchor,rng,s.phase_bits))
    z=repair(np.array(z),0,s.phase_bits);f=s.evaluate(full(s,p,z))
    return keep_threshold(v,y,z,f,pop,floors)

def run_job(job):
    c=job['config'];method=job['method'];seed=job['seed'];opt=job['optimizer_seed'];cost=job.get('model_cost',16)
    s=rician_scenario(c,seed);B=c['pop']*c['batches'];K=c['K'];pop=c['pop']
    adaptive=method=='de-adaptive';nominal=method.startswith('nominal')
    is_pg=method.endswith('-pg');is_threshold=method=='de-threshold'
    assert cost==16 or (is_pg or method=='de-lineage')
    recorder=Recorder(s,adaptive)
    t0=time.perf_counter();candidates=initialize(s,c,opt,nominal)
    initial_charge=s.evals;init_seconds=time.perf_counter()-t0
    init_signature=digest_arrays(*[a for pool in candidates for a in pool])
    # Preserve original common_init selection criterion. Adaptive gets all paid pools,
    # with the strongest first; duplicate placements collapse to their union.
    best=max(range(len(candidates)),key=lambda i:hv(candidates[i][2]))
    if adaptive:
        pools=[]
        for i in [best]+[i for i in range(len(candidates)) if i!=best]:
            p,v,y=candidates[i]
            can=next((j for j,t in enumerate(pools) if np.array_equal(p,t[0])),None)
            if can is None:pools.append((p.copy(),v.copy(),y.copy()))
            else:
                pp,vv,yy=pools[can];vnew=np.vstack([vv,v]);ynew=np.vstack([yy,y]);ids=nd_indices(ynew)
                vnew,ynew=vnew[ids],ynew[ids]
                if len(ynew)>pop:
                    from capacity import update_pool
                    vnew,ynew=update_pool(vv,yy,v,y,pop,K)
                pools[can]=(pp,vnew,ynew)
    else:pools=[candidates[best]]
    initial_shared_hv=hv(exact(candidates[best][1],candidates[best][2],K)[1])
    initial_hv=recorder.area(K) if adaptive else initial_shared_hv
    floors=np.linspace(.1,1.2,2*K)*float(np.max(candidates[best][2][:,0]))
    es=[LineageEvolution(s,opt+707+i,AB.get(method,'lineage'),cost) for i in range(len(pools))] if not (is_pg or is_threshold) else []
    geom_rng=[np.random.default_rng(opt+452+i) for i in range(len(pools))]
    pg_rng=np.random.default_rng(opt+707)
    alloc_rng=np.random.default_rng(opt+24691)
    sigma=np.full(len(pools),.10);phase_spent=np.zeros(len(pools),int);last_geom=np.full(len(pools),-384,int)
    nstep=np.zeros(len(pools),int);credit=np.zeros(len(pools));spent=np.zeros(len(pools),int)
    trace=[[s.evals,time.perf_counter()-t0,initial_hv]];models=0;t=0;phase_seconds=0.;geometry_seconds=0.;phase_count=0
    while s.evals<B:
        if adaptive:
            # Each candidate receives two local updates, then EMA reward per charged block.
            if np.any(nstep<2):i=int(np.argmin(nstep))
            elif alloc_rng.random()<.15:i=int(alloc_rng.integers(len(pools)))
            else:i=int(np.argmax(credit+.01*np.sqrt(np.log(2+t)/(1+spent/64.))+alloc_rng.uniform(0,1e-10,len(pools))))
        else:i=0
        p,v,y=pools[i];rem=B-s.evals;before=s.evals;progress=(s.evals-initial_charge)/max(1,B-initial_charge)
        old_local=hv(exact(v,y,K)[1]);old=recorder.area(K) if adaptive else old_local
        tic=time.perf_counter()
        if phase_spent[i]-last_geom[i]>=384 and rem>=12*K:
            pp,vv,yy,sigma[i],_,_=geom_trial(s,p,v,y,K,pop,geom_rng[i],sigma[i],'plain',progress)
            pools[i]=(pp,vv,yy);last_geom[i]=phase_spent[i];geometry_seconds+=time.perf_counter()-tic
        else:
            n=min(64,rem)
            if is_pg:
                if cost==16:vv,yy,mm=projected_step(s,p,v,y,K,n,pop,pg_rng)
                else:vv,yy,mm=projected_step_charged(s,p,v,y,K,n,pop,pg_rng,cost)
                models+=mm
            elif is_threshold:
                vv,yy=threshold_step(s,p,v,y,n,pop,floors,phase_count,pg_rng);phase_count+=1
            else:vv,yy=es[i].step(p,v,y,K,n,pop,progress)
            pools[i]=(p,vv,yy);phase_spent[i]+=n;phase_seconds+=time.perf_counter()-tic
        new_local=hv(exact(pools[i][1],pools[i][2],K)[1]);new=recorder.area(K) if adaptive else new_local
        charge=s.evals-before;assert charge>0
        # threshold archive may lose tiny HV through preference pruning; trace is attained, not best-ever.
        if not is_threshold:assert new>=old-1e-8,(method,old,new)
        if adaptive:
            reward=64/charge*(.75*max(0,new-old)/max(old,1e-12)+.25*max(0,new_local-old_local)/max(old_local,1e-12))
            credit[i]=.8*credit[i]+.2*min(reward,1.)
        nstep[i]+=1;spent[i]+=charge;t+=1
        trace.append([s.evals,time.perf_counter()-t0,new])
    if adaptive:x,y=recorder.best(K)
    else:
        p,v,y=pools[0];v,y=exact(v,y,K);x=full(s,p,v)
    elapsed=time.perf_counter()-t0
    models+=sum(e.calls for e in es)
    assert s.evals==B and recorder.count+cost*models==B,(s.evals,recorder.count,models,cost)
    recorder.detach()
    assert 1<=len(y)<=K and np.allclose(s.evaluate(x),y,rtol=1e-7,atol=1e-9)
    q=2**s.phase_bits
    assert np.max(abs(x[:,:s.dp]))<=1+1e-12 and np.allclose(x[:,s.dp:]*q,np.round(x[:,s.dp:]*q))
    assert np.min(x[:,s.dp:])>=0 and np.max(x[:,s.dp:])<1
    if not adaptive:assert np.max(np.ptp(x[:,:s.dp],axis=0))<1e-12
    travel,parallel=displacement(s,x)
    row={**{k:v for k,v in job.items() if k!='config'},**c,
         'hv':hv(y),'seconds':elapsed,'initial_seconds':init_seconds,'phase_seconds':phase_seconds,
         'geometry_seconds':geometry_seconds,'exact_eval_seconds':recorder.exact_seconds,'record_seconds':recorder.record_seconds,
         'initial_charge':initial_charge,'initial_hv':initial_hv,'initial_shared_hv':initial_shared_hv,'init_signature':init_signature,
         'charged':B,'exact_calls':recorder.count,'model_calls':models,'model_cost':cost,
         'model_cache_hits':sum(e.hits for e in es),'transport_hits':sum(e.transport_hits for e in es),
         'proxy_candidates':sum(e.proxies for e in es),'states':len(y),'mean_travel_lambda':float(travel.mean()),
         'parallel_travel_lambda':float(parallel.mean()),'cpu':cpu_name(),'python':platform.python_version(),'numpy':np.__version__,'platform':platform.platform(),
         'max_rate':float(y[:,0].max()),'max_illum':float(y[:,1].max())}
    arrays=dict(x=x,y=y,trace=np.array(trace),allocation=spent,allocation_steps=nstep,threshold_floors=floors if is_threshold else np.array([]))
    # Preserve all geometries' local ND sets (including globally dominated points).
    # Search sees these only through the adaptive global archive, never as a new oracle.
    if method in ('de-lineage','de-adaptive') and cost==16:
        hist=recorder.history(K,store_local=True);arrays.update(hist)
        for typ in ('shared','mixed'):
            xx=hist[f'history_{typ}_x'];yy=hist[f'history_{typ}_y']
            assert np.allclose(s.evaluate(xx),yy,rtol=1e-7,atol=1e-9)
            d,a=displacement(s,xx)
            row[f'history_{typ}_hv']=hv(yy);row[f'history_{typ}_travel']=float(d.mean());row[f'history_{typ}_parallel']=float(a.mean())
        assert row['history_mixed_hv']>=max(row['history_shared_hv'],row['hv'])-1e-8
        if adaptive:assert np.isclose(row['history_mixed_hv'],row['hv'],rtol=1e-9)
        row['local_history_size']=len(hist['local_y'])
    return row,arrays

from capacity import insertion_gain, update_pool
def projected_step_charged(s,p,v,y,K,n,pop,r,cost):
    """Discrete projected-gradient AO reference, without evolutionary parenting.

    Up to two relinearized updates in a 64-token block. Each spends 16 tokens
    on the same analytic Jacobian used by EFLE. Use the smooth minimum of
    normalized components and contextual HV slopes, then quantized line
    searches and sparse projections. Exact channel HV determines acceptance.
    """
    total_models=0; S=2**s.phase_bits
    while n:
        h=min(max(32,cost+1),n)
        if n-h and n-h<=cost: h=n  # avoid a tiny model-starved remainder
        a,ay=exact(v,y,K)
        # Draw an anchor and two explicit objective profiles around the HV slope.
        i=int(r.integers(len(a))); anchor=a[i]; other=np.delete(ay,i,axis=0)
        if h<=cost:
            z=repair(np.array([sparse(anchor,r,s.phase_bits) for _ in range(h)]),0,s.phase_bits)
        else:
            c,J=jacobian(s,p,anchor);s.evals+=cost;total_models+=1
            z0=objective(s,c[None])[0]
            scale=np.maximum(np.max(ay,axis=0),np.maximum(z0,1e-10))
            phi=2*np.pi*anchor
            # d f / d angle, where the angle is in radians.
            D=-np.sin(phi)[:,None]*J[:,0]+np.cos(phi)[:,None]*J[:,1]
            gradients=[]
            for idx,sl in enumerate([slice(0,s.k),slice(s.k,s.k+s.q)]):
                q=c[sl]/scale[idx]
                w=np.exp(-16*(q-q.min()));w/=w.sum()
                gradients.append(D[:,sl]@w/scale[idx])
            gradients=np.array(gradients)
            # One-sided HV sensitivities at the anchor, in normalized coordinates.
            base=insertion_gain(other,z0[None])[0]
            slope=np.maximum(0,np.array([(insertion_gain(other,(z0+0.005*scale*np.eye(2)[j])[None])[0]-base)/.005 for j in range(2)]))
            mix=slope/(slope.sum()+1e-30) if slope.sum()>1e-20 else np.array([.5,.5])
            proposals=[]
            for t in [mix,[1.,0.],[0.,1.],[.5,.5],[.8,.2],[.2,.8]]:
                d=np.array(t)@gradients
                g=d/max(np.max(abs(d)),1e-30)
                for step in [.55,1.,2.,4.,8.]:
                    proposals.append(anchor+step*g/S)
                order=np.argsort(-abs(d),kind='stable')
                for size in [1,2,4,8,16,32,min(64,s.l)]:
                    z=anchor.copy();ids=order[:size];z[ids]+=np.sign(d[ids])/S
                    proposals.append(z)
            proposals=repair(np.array(proposals),0,s.phase_bits)
            proposals=np.unique(proposals,axis=0)
            proposals=proposals[np.any(proposals!=anchor,axis=1)]
            d=np.exp(2j*np.pi*proposals)-np.exp(2j*np.pi*anchor)
            pred=c[None]+d.real@J[:,0]+d.imag@J[:,1]
            scores=insertion_gain(other,objective(s,pred))
            order=np.argsort(-scores,kind='stable')
            take=h-cost
            # Keep a few unranked projected line-search candidates for exploration.
            elite=min(len(order),max(1,int(.8*take)))
            z=list(proposals[order[:elite]])
            remaining=order[elite:];r.shuffle(remaining)
            z.extend(proposals[remaining[:max(0,take-len(z))]])
            while len(z)<take: z.append(sparse(anchor,r,s.phase_bits))
            z=repair(np.array(z),0,s.phase_bits)
        f=s.evaluate(full(s,p,z));v,y=update_pool(v,y,z,f,pop,K)
        n-=h
    return v,y,total_models
