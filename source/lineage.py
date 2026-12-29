"""Gate7: real-evaluated mask lineage selection and residual-aware recombination.

Each microgeneration uses one existing deployed Pareto anchor, exact single
probes, a proxy-ranked initial mask cohort, and a second cohort formed by
recombining the actually evaluated mask cohort. No hidden objective calls.
Ablations keep the same model, single probes, cohort sizes, proxy search budget,
and exact selection. Only stage-two reproduction/feedback or lineage selection
is disabled.
"""
import numpy as np
from gate1_core import hv
from gate2_core import full
from capacity import exact, insertion_gain, update_pool, sparse
from sage import repair
from surrogate import TransportEditEvolution, objective

class LineageEvolution(TransportEditEvolution):
    def __init__(self,s,seed,mode,cost):
        super().__init__(s,seed,mode,cost)
        self.credits=np.zeros(4);self.counts=np.zeros(4);self.rounds=0
        self.repro_trials=0;self.repro_success=0;self.round1_trials=0;self.round1_success=0
        self.reward_sum=0.;self.parents_chosen=np.zeros(4,dtype=int)
        self.causal_records=[]
    def set_geometry(self,p):
        changed=self.p is None or not np.array_equal(self.p,p)
        super().set_geometry(p)
        if changed:
            self.credits*=.5;self.counts*=.5
    def choose(self,a,ay,k):
        # Credit follows the objective-ordered deployed niche, not a stale
        # genotype. Each microgeneration gives exactly one niche the budget.
        q=len(a);slot=np.rint(np.linspace(0,3,q)).astype(int)
        if 'uniform' in self.mode or self.rng.random()<.22:
            i=int(self.rng.integers(q))
        else:
            bonus=.0015*np.sqrt(np.log(2+self.rounds)/(self.counts[slot]+1))
            i=int(np.argmax(self.credits[slot]+bonus+.0004*self.rng.gumbel(size=q)))
        return i,slot[i]
    def step(self,p,v,y,k,n,pop,progress):
        s=self.s;rg=self.rng;self.set_geometry(p);start=s.evals
        a,ay=exact(v,y,k);i,slot=self.choose(a,ay,k)
        anchor=a[i];parent=ay[i];other=np.delete(ay,i,axis=0)
        norm=np.maximum(y.max(0),1e-12)
        h0=hv(ay);base=insertion_gain(other,parent[None])[0]
        self.visited.update(z.tobytes() for z in v)
        self.rounds+=1;self.parents_chosen[slot]+=1
        cost=self.cost_for(anchor)
        if n-cost<3:
            z=repair(np.array([sparse(anchor,rg,s.phase_bits,progress) for _ in range(n)]),0,s.phase_bits)
            f=s.evaluate(full(s,p,z));self.proposals+=n
            return update_pool(v,y,z,f,pop,k)
        comp,J=self.get(p,anchor);num=n-(s.evals-start)
        co,lev,e=self.alleles(anchor,comp,J);S=len(e);W=min(10,s.l);M=512
        e=e.copy()
        def gain(c):return insertion_gain(other,objective(s,c))
        def eval_exact(z):
            cc=s.evaluate_components(full(s,p,z));ff=objective(s,cc)
            self.proposals+=len(z)
            for a0,c0 in zip(z,cc):self.visited.add(a0.tobytes());self.comp_cache[a0.tobytes()]=c0
            return cc,ff
        # Exactly measured single-allele calibration is shared by all modes.
        rank=np.argsort(-gain(comp[None]+e));self.proxies+=S
        nprobe=max(1,min(6,num//5));ids=[];used=set()
        for j in rank:
            if len(ids)>=nprobe:break
            if co[j] in used:continue
            z=self.edits_to_z(anchor,co,lev,np.array([j]))
            if z.tobytes() in self.visited:continue
            ids.append(j);used.add(co[j])
        zall=[];fall=[]
        if ids:
            zz=np.array([self.edits_to_z(anchor,co,lev,np.array([j])) for j in ids])
            cc,ff=eval_exact(zz);e[ids]=cc-comp
            zall.extend(zz);fall.extend(ff)
        num-=len(ids)
        score0=gain(comp[None]+e);self.proxies+=S
        rank=np.argsort(-score0);top=rank[:min(32,S)]
        # Niche component specialists: offer alleles that help a particular
        # user/probe even when the individual move does not improve the min.
        scaled=e/np.maximum(np.abs(comp),.1)
        spec=np.argsort(-scaled,axis=0)[:min(12,S)].ravel()
        def draw(m):
            top_draw=rg.choice(top,(m,W));spec_draw=rg.choice(spec,(m,W));rnd=rg.integers(S,size=(m,W))
            u=rg.random((m,W));A=np.where(u<.70,top_draw,np.where(u<.94,spec_draw,rnd))
            sizes=rg.choice(np.arange(2,W+1),m,p=np.exp(-np.arange(W-1)/3)/np.exp(-np.arange(W-1)/3).sum())
            A[np.arange(W)[None]>=sizes[:,None]]=-1
            return A
        def fix(A):
            A=A.copy()
            for j in range(1,A.shape[1]):
                dup=(A[:,j:j+1]>=0)&(A[:,:j]>=0)&(co[np.maximum(A[:,j:j+1],0)]==co[np.maximum(A[:,:j],0)])
                A[np.any(dup,axis=1),j]=-1
            return A
        def pred(A,parents=None,resid=None):
            cp=comp[None]+np.sum(e[np.maximum(A,0)]*(A>=0)[...,None],axis=1)
            if parents is not None and 'noresid' not in self.mode:
                # Parent residual correction weighted by fraction of its
                # validated edits retained. One closest parent; no chaining.
                sim=np.sum(np.any((A[:,:,None,None]==parents[None,None,:,:]) & (A[:,:,None,None]>=0),axis=3),axis=1)
                den=np.maximum(1,np.sum(parents>=0,axis=1));sim=sim/den[None]
                best=np.argmax(sim,axis=1);wt=sim[np.arange(len(A)),best]**2
                cp+=wt[:,None]*resid[best]
            self.proxies+=len(A)
            return cp,gain(cp)
        def select(A,score,count,return_scores=False):
            z=[];mask=[];selected_scores=[];seen=set(self.visited)
            for j in np.argsort(-score,kind='stable'):
                if len(z)>=count:break
                if np.sum(A[j]>=0)==0:continue
                zz=self.edits_to_z(anchor,co,lev,A[j])
                if zz.tobytes() in seen:continue
                z.append(zz);mask.append(A[j]);selected_scores.append(float(score[j]));seen.add(zz.tobytes())
            while len(z)<count:
                A0=fix(draw(1))[0];zz=self.edits_to_z(anchor,co,lev,A0)
                # Extremely low probability of collision: bound attempts.
                z.append(zz);mask.append(A0)
                if return_scores:
                    # Rare unranked fallback: calculate its additive proxy only.
                    c0=comp+np.sum(e[np.maximum(A0,0)]*(A0>=0)[...,None],axis=0)
                    selected_scores.append(float(gain(c0[None])[0]))
                    self.proxies+=1
            return (np.array(z),np.array(mask),np.array(selected_scores)) if return_scores else (np.array(z),np.array(mask))
        # First wave: one half of non-probe budget, same independent
        # proxy distribution across full & all causal ablations.
        waves=3 if 'three' in self.mode else 4 if 'four' in self.mode else 2
        n1=(num+waves-1)//waves
        remaining=num-n1
        wave_sizes=[remaining//(waves-1)+(j<remaining%(waves-1)) for j in range(waves-1)]
        A=fix(draw(M));cp,sc=pred(A)
        # Include top single proposals, expected proxy count matched.
        B=np.full((min(24,S),W),-1,int);B[:,0]=rank[:len(B)]
        A=np.concatenate([A,B]);sc=np.r_[sc,score0[rank[:len(B)]]]
        z1,P,psc=select(A,sc,n1,return_scores=True);c1,f1=eval_exact(z1)
        zall.extend(z1);fall.extend(f1)
        fsc=insertion_gain(other,f1);self.round1_trials+=n1;self.round1_success+=int(np.sum(fsc>base+1e-12))
        for n2 in wave_sizes:
            if not n2:continue
            # Selection on true contextual fitness. Combining complementary
            # actual successes (union then randomized thinning) creates the
            # next generation. Another fraction uses new model-driven masks.
            A=fix(draw(M))
            chosen_parent_exact=None;chosen_parent_pred=None
            if 'noevo' not in self.mode and 'feedback' not in self.mode and len(P)>1:
                R=int(M*.8)
                # Same tournament draws and crossover, change only scoring.
                def pick(t):
                    if 'random_parent' in self.mode:return t[:,0]
                    scores=psc if 'predicted_parent' in self.mode else fsc
                    return t[np.arange(R),np.argmax(scores[t],axis=1)]
                t=rg.integers(len(P),size=(R,3));i1=pick(t)
                t=rg.integers(len(P),size=(R,3));i2=pick(t)
                used=np.r_[i1,i2] if 'mutation' not in self.mode else i1
                chosen_parent_exact=float(np.mean(fsc[used]))
                chosen_parent_pred=float(np.mean(psc[used]))
                pool=np.concatenate([P[i1],P[i2] if 'mutation' not in self.mode else np.full_like(P[i2],-1),A[:R]],axis=1)
                weights=rg.random(pool.shape)+np.r_[np.full(2*W,.55),np.zeros(W)][None]
                weights[pool<0]=-1
                jj=np.argsort(-weights,axis=1)[:,:W];child=np.take_along_axis(pool,jj,axis=1)
                sizes=rg.choice(np.arange(2,W+1),R)
                child[np.arange(W)[None]>=sizes[:,None]]=-1
                A[:R]=fix(child)
                r=c1-(comp[None]+np.sum(e[np.maximum(P,0)]*(P>=0)[...,None],axis=1))
                cp,sc=pred(A,P,r)
            elif 'feedback' in self.mode:
                r=c1-(comp[None]+np.sum(e[np.maximum(P,0)]*(P>=0)[...,None],axis=1))
                cp,sc=pred(A,P,r)
            else:cp,sc=pred(A)
            z2,P2=select(A,sc,n2);c2,f2=eval_exact(z2)
            zall.extend(z2);fall.extend(f2)
            fsc2=insertion_gain(other,f2)
            self.repro_trials+=n2;self.repro_success+=int(np.sum(fsc2>base+1e-12))
            # Diagnostics only: no additional physical evaluations or RNG draws.
            # Compare normalized contextual gains within the SAME anchor/geometry.
            scale=max(float(h0),1e-12)
            r1=(fsc-base)/scale;r2=(fsc2-base)/scale
            # rank correlation on the actually evaluated Wave-1 cohort only.
            def ranks(v):
                order=np.argsort(v,kind='stable')
                z=np.empty(len(v),float);i=0
                while i<len(v):
                    j=i+1
                    while j<len(v) and v[order[j]]==v[order[i]]:j+=1
                    z[order[i:j]]=.5*(i+j-1);i=j
                return z
            pr=ranks(psc);tr=ranks(fsc)
            corr=float(np.corrcoef(pr,tr)[0,1]) if np.std(pr)>0 and np.std(tr)>0 else None
            self.causal_records.append(dict(round=int(self.rounds),charged_end=int(s.evals),n1=int(len(fsc)),n2=int(n2),
                wave1_mean_gain_pct=float(100*r1.mean()),wave2_mean_gain_pct=float(100*r2.mean()),
                wave1_best_gain_pct=float(100*r1.max()),wave2_best_gain_pct=float(100*r2.max()),
                wave1_successes=int(np.sum(fsc>base+1e-12)),wave2_successes=int(np.sum(fsc2>base+1e-12)),
                wave1_pred_true_spearman=corr,parent_exact_gain_pct=None if chosen_parent_exact is None else float(100*(chosen_parent_exact-base)/scale),
                parent_pred_gain_pct=None if chosen_parent_pred is None else float(100*(chosen_parent_pred-base)/scale)))
            # Only the multiwave extensions need this next-parent update.
            # Carry the best real-evaluated masks plus new descendants.
            if waves>2:
                P=np.concatenate([P,P2]);c1=np.concatenate([c1,c2]);fsc=np.r_[fsc,insertion_gain(other,f2)]
                psc=np.r_[psc,gain(comp[None]+np.sum(e[np.maximum(P2,0)]*(P2>=0)[...,None],axis=1))]
                keep=np.argsort(-fsc,kind='stable')[:32]
                P,c1,fsc,psc=P[keep],c1[keep],fsc[keep],psc[keep]
        z=np.array(zall);f=np.array(fall)
        self.true_improved+=int(np.sum(insertion_gain(other,f)>base+1e-12))
        assert s.evals-start==n,(s.evals-start,n)
        v,y=update_pool(v,y,z,f,pop,k)
        _,yy=exact(v,y,k)
        reward=max(0,hv(yy)/max(h0,1e-12)-1)
        self.reward_sum+=reward
        self.credits[slot]=.65*self.credits[slot]+.35*reward
        self.counts[slot]+=1
        return v,y
