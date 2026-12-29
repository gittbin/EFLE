"""Final supplementary experiments for the shared-geometry codebook manuscript.

The original v3 engines are unchanged. New solvers use the same exact
two-objective channel evaluator and the same 16-token analytic Jacobian charge.
"""
import os
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[name]='1'
import time, platform, sys
import numpy as np
import twc_v2 as v2
from gate1_core import hv, nd_indices, crand, directions
from gate2_core import full
from capacity import exact, exact_ids, update_pool, geom_trial, insertion_gain, sparse
from lineage import LineageEvolution
from sage import repair
from surrogate import jacobian, objective, model_optimize

SH='lineage-shared'
AD='adaptive-independent'
PG='projected-gradient-shared'
EF='EFLE-original'
HIST='historical-shared'

class RecordedFront:
    """Unbounded nondominated archive of exact evaluations only.

    Streaming dominance filtering is lossless for the 2D cardinality-limited
    HV objective. Tie-breaking may affect mechanical travel for equal HV.
    """
    def __init__(self,s):
        self.s=s
        self.x=np.empty((0,s.dp+s.l))
        self.y=np.empty((0,2))
        self.count=0
        self.original_evaluate=s.evaluate
        self.original_components=s.evaluate_components
        s.evaluate=self.evaluate
        s.evaluate_components=self.evaluate_components
    def add(self,x,y):
        self.count+=len(y)
        ids=nd_indices(y)
        x=np.concatenate([self.x,np.asarray(x)[ids]])
        y=np.concatenate([self.y,y[ids]])
        ids=nd_indices(y)
        self.x,self.y=x[ids],y[ids]
    def evaluate(self,x):
        y=self.original_evaluate(x)
        self.add(x,y)
        return y
    def evaluate_components(self,x):
        c=self.original_components(x)
        self.add(x,objective(self.s,c))
        return c
    def detach(self):
        self.s.evaluate=self.original_evaluate
        self.s.evaluate_components=self.original_components
    def best(self,K):
        return exact(self.x,self.y,K)
    def area(self,K):
        return hv(self.y[exact_ids(self.y,K)])

def displacement(s,x):
    p=s.span*x[:,:s.dp].reshape(len(x),s.m,2)
    d=np.linalg.norm(p[:,None]-p[None,:],axis=-1)
    a=d.sum(axis=2); b=d.max(axis=2)
    mask=~np.eye(len(x),dtype=bool)
    return (a[mask],b[mask]) if mask.any() else (np.zeros(1),np.zeros(1))

def rician_scenario(c,seed):
    """LoS plus four diffuse rays per communications link, with link distances.

    2-D scalar far-field, isotropic unit antennas, no mutual coupling.
    Physical channel divided by a fixed blocked direct-link amplitude at 100 m.
    The noise is scaled consistently, so c['snr'] refers to that reference.
    RIS amplitudes are products of link amplitudes times 0.8. No L-dependent
    gain renormalization. This is an illustrative link-budget model, not a
    calibrated site-specific or 3GPP channel simulator.
    """
    s=v2.scenario(c,seed)
    r=np.random.default_rng(seed+912007)
    lam=299792458/3.5e9
    a0=lam/(4*np.pi)
    ref=a0*100**(-2.2/2)*10**(-20/20)
    bs=np.array([0.,0.]); ris=np.array([25.,0.])
    n=s.k+s.q; rays=5
    a=r.uniform(-np.pi/3,np.pi/3,n)
    rad=r.uniform(75.,120.,n)
    points=rad[:,None]*np.column_stack([np.cos(a),np.sin(a)])
    if s.q:
        angles=np.linspace(-np.pi/4,np.pi/4,s.q)
        points[s.k:]=100*np.column_stack([np.cos(angles),np.sin(angles)])
    def link(origin,end,exponent,block_db,Kdb,probe=False):
        end=np.asarray(end); d=np.linalg.norm(end-origin)
        u=(end-origin)/d
        amp=a0*d**(-exponent/2)*10**(-block_db/20)
        uall=np.vstack([u,directions(r,rays-1)])
        kl=10**(Kdb/10)
        coeff=np.r_[np.sqrt(kl/(kl+1))*np.exp(-2j*np.pi*d/lam),
                    crand(r,(rays-1,))/np.sqrt((kl+1)*(rays-1))]
        if probe: coeff=np.r_[np.exp(-2j*np.pi*d/lam),np.zeros(rays-1,complex)]
        return d,uall,amp*coeff
    poles=np.array([(i,j) for i in range(c['side']) for j in range(c['side'])],float)*.5
    poles-=poles.mean(0)
    diameter=np.linalg.norm(poles.max(0)-poles.min(0))*lam
    assert 2*diameter**2/lam < np.linalg.norm(ris-bs), 'BS-RIS link not far-field'
    s.ud=np.empty((n,rays,2)); s.cd=np.empty((n,rays),complex)
    s.ru=np.empty((n,s.l),complex)
    for i,p in enumerate(points):
        is_probe=i>=s.k
        _,u,coef=link(bs,p,2.2,20.,0.,is_probe)
        s.ud[i],s.cd[i]=u,coef
        d,u,coef=link(ris,p,2.1,0.,3.,is_probe)
        assert d>2*diameter**2/lam
        s.ru[i]=np.exp(2j*np.pi*poles@u.T)@coef
    db,s.ub,cb=link(bs,ris,2.0,0.,3.)
    # Arrival and departure LoS wavevectors have opposite signs.
    ur=np.vstack([-s.ub[0],directions(r,rays-1)])
    s.br_coeff=np.exp(2j*np.pi*poles@ur.T)*cb[None,:]
    s.direct_gain=1/ref
    s.ris_gain=.8/ref
    s.noise=10**(-c['snr']/10); s.alpha=s.k*s.noise
    s.physical=dict(carrier_hz=3.5e9,wavelength_m=lam,bs=bs.tolist(),ris=ris.tolist(),
                    endpoints=points.tolist(),reference_distance_m=100.,reference_amplitude=ref,
                    direct_blockage_db=20.,link_exponents=[2.2,2.,2.1],
                    rician_db=[0.,3.,3.],probe_single_path=True,ris_amplitude_efficiency=.8)
    return s

def scenario(c,seed):
    return rician_scenario(c,seed) if c.get('channel_model')=='rician-distance' else v2.scenario(c,seed)

def projected_step(s,p,v,y,K,n,pop,r):
    """Discrete projected-gradient AO reference, without evolutionary parenting.

    Up to two relinearized updates in a 64-token block. Each spends 16 tokens
    on the same analytic Jacobian used by EFLE. Use the smooth minimum of
    normalized components and contextual HV slopes, then quantized line
    searches and sparse projections. Exact channel HV determines acceptance.
    """
    total_models=0; S=2**s.phase_bits
    while n:
        h=min(32,n)
        if n-h and n-h<=16: h=n  # avoid a tiny model-starved remainder
        a,ay=exact(v,y,K)
        # Draw an anchor and two explicit objective profiles around the HV slope.
        i=int(r.integers(len(a))); anchor=a[i]; other=np.delete(ay,i,axis=0)
        if h<=16:
            z=repair(np.array([sparse(anchor,r,s.phase_bits) for _ in range(h)]),0,s.phase_bits)
        else:
            c,J=jacobian(s,p,anchor);s.evals+=16;total_models+=1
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
            take=h-16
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

def adaptive_engine(s,c,seed,archive):
    """K persistent local pools with adaptive token allocation and global memory.

    Score = EMA of measured relative HV progress per 64 tokens plus UCB bonus.
    Explore every pool twice, then use 15% uniform exploration. Geometry moves
    share the original local test rule; global historical archive never discards
    nondominated measured states even when their geometry trial was rejected.
    """
    K=c['K']; B=c['pop']*c['batches']; pop=c['pop'];r=np.random.default_rng(seed)
    start=time.perf_counter()
    p=np.zeros(s.dp);z=r.integers(2**s.phase_bits,size=(pop,s.l))/2**s.phase_bits
    y=s.evaluate(full(s,p,z));pools=[(p.copy(),z.copy(),y.copy()) for _ in range(K)]
    es=[LineageEvolution(s,seed+707+i,'lineage',16) for i in range(K)]
    sig=np.full(K,.1);nstep=np.zeros(K,int);spent=np.zeros(K,int);credit=np.zeros(K)
    trace=[[s.evals,time.perf_counter()-start,archive.area(K)]]
    steps=0
    while s.evals<B:
        if np.any(nstep<2):i=int(np.argmin(nstep))
        elif r.random()<.15:i=int(r.integers(K))
        else:
            score=credit+.01*np.sqrt(np.log(2+steps)/(1+spent/64.))
            i=int(np.argmax(score+r.uniform(0,1e-10,K)))
        p,v,y=pools[i];rem=B-s.evals;progress=s.evals/B
        old=archive.area(K);start_tokens=s.evals
        old_local=hv(exact(v,y,K)[1])
        if nstep[i]%7==6 and rem>=12*K:
            pp,vv,yy,sig[i],_,_=geom_trial(s,p,v,y,K,pop,r,sig[i],'plain',progress)
            pools[i]=(pp,vv,yy)
        else:
            vv,yy=es[i].step(p,v,y,K,min(64,rem),pop,progress)
            pools[i]=(p,vv,yy)
        new=archive.area(K);new_local=hv(exact(pools[i][1],pools[i][2],K)[1])
        charge=s.evals-start_tokens
        assert charge>0
        reward=64/charge*(.75*max(0,new-old)/max(old,1e-12)+.25*max(0,new_local-old_local)/max(old_local,1e-12))
        credit[i]=.8*credit[i]+.2*min(reward,1.)
        spent[i]+=charge;nstep[i]+=1;steps+=1
        if steps%8==0 or s.evals==B:trace.append([s.evals,time.perf_counter()-start,new])
    x,y=archive.best(K)
    return x,y,sum(e.calls for e in es),trace,spent,nstep

def run_job(job):
    c=job['config']; method=job['method']; seed=job['seed']; opt=job['optimizer_seed']
    s=scenario(c,seed); B=c['pop']*c['batches'];K=c['K']
    started=time.perf_counter()
    trace=[]; allocation=np.array([],int); steps=np.array([],int)
    recording=method in [HIST,AD]
    ar=RecordedFront(s) if recording else None
    if method==EF:
        x,y,h=model_optimize(s,c['pop'],c['batches'],K,opt,'lineage',16,64,trace_sink=trace)
        models=h[-1]['model_calls']
    elif method==AD:
        x,y,models,trace,allocation,steps=adaptive_engine(s,c,opt,ar)
    elif method==PG:
        old=v2.gradient_step
        try:
            v2.gradient_step=projected_step
            x,y,models,trace=v2.engine(s,c,opt,'jacobian-shared')
        finally:v2.gradient_step=old
    elif method in [HIST,SH]:
        x,y,models,trace=v2.engine(s,c,opt,SH)
    else:raise ValueError(method)
    assert s.evals==B and 0<=16*models<=B
    if ar is not None:
        assert ar.count+16*models==B,(ar.count,models,B)
        ar.detach()
        gx,gy=ar.best(K)
        assert hv(gy)>=hv(y)-1e-7
    else:
        gx,gy=np.empty((0,x.shape[1])),np.empty((0,2))
    elapsed=time.perf_counter()-started
    assert 1<=len(y)<=K
    assert np.allclose(s.evaluate(x),y,rtol=1e-7,atol=1e-9)
    levels=2**s.phase_bits
    assert np.all((x[:,s.dp:]>=0)&(x[:,s.dp:]<1))
    assert np.allclose(x[:,s.dp:]*levels,np.rint(x[:,s.dp:]*levels))
    assert np.max(abs(x[:,:s.dp]))<=1+1e-12
    if method!=AD:assert np.max(np.ptp(x[:,:s.dp],axis=0))<1e-10
    t,par=displacement(s,x)
    row=dict(**{k:v for k,v in job.items() if k!='config'},**c,hv=hv(y),seconds=elapsed,
             charged=B,model_calls=int(models),exact_calls=B-int(models)*16,
             states=len(y),mean_travel_lambda=float(t.mean()),parallel_travel_lambda=float(par.mean()),
             max_rate=float(y[:,0].max()),max_illum=float(y[:,1].max()),python=platform.python_version(),numpy=np.__version__,platform=platform.platform())
    out=dict(x=x,y=y,trace=np.asarray(trace,float).reshape(-1,3),allocation=allocation,allocation_steps=steps)
    if recording:
        assert np.allclose(s.evaluate(gx),gy,rtol=1e-7,atol=1e-9)  # verification outside search charge
        tg,pg=displacement(s,gx)
        row.update(history_hv=hv(gy),retained_pct=100*hv(y)/max(hv(gy),1e-100),
                   history_travel_lambda=float(tg.mean()),history_parallel_lambda=float(pg.mean()),
                   history_front_size=len(ar.y))
        out.update(history_x=gx,history_y=gy,history_nd_x=ar.x,history_nd_y=ar.y,
                   history_pair_parallel=pg,history_pair_total=tg,local_pair_parallel=par)
    if hasattr(s,'physical'):row['physical']=s.physical
    return row,out
