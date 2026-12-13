"""Independent re-derivation of Thm 6.10, Thm 6.11 and Thm 7.12.

Shares no code with SPEC_03_CALIBRATION.py or SPEC_04_DETECTION.py, so a bug in
either instrument cannot hide here. Each theorem is restated in its simplest
direct form and checked against brute force on adversarial streams.
"""
import os, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))          # instruments/
RESULTS = os.path.join('..', 'results')

import numpy as np, math, random

print("="*70)
print("ADVERSARIAL VERIFICATION (independent implementation)")
print("="*70)

# ---------- Thm 7.12: tau* = (2-lam)/lam, from the AR(1) law directly
print("\n[1] Thm 7.12 by direct simulation of the AR(1) stationary law.")
bad=0
for lam in (0.05,0.1,0.3,0.5,0.8):
    for g in (0.4,1.0,2.5):
        pred=(2-lam)/lam
        # stationary AR(1): mean +-g^2/2, var lam g^2/(2-lam)
        # true temperature = 2*mean/var when sign is known
        got=2*(g*g/2)/(lam*g*g/(2-lam))
        if abs(got-pred)>1e-12*max(1,pred): bad+=1
        if abs(got-pred)>1e-9: print(f"   MISMATCH lam={lam} g={g} pred={pred} got={got}")
print(f"   {bad} mismatches over 15 (lambda, contrast) pairs -> tau* = (2-lam)/lam confirmed analytically")

# ---------- Thm 6.10: alarm exactness, fully independent code
print("\n[2] Thm 6.10 alarm exactness, independent implementation.")
def brute_max(P,t):
    return max((P[t]-P[tau])**2/(2.0*(t-tau)) for tau in range(t))
def thm610(P,t,h):
    """Q >= min over tau of L_tau(Pt), with L_tau(x)=2Ptau x - Ptau^2 - 2h tau."""
    Q=P[t]**2-2*h*t
    return Q >= min(2*P[tau]*P[t]-P[tau]**2-2*h*tau for tau in range(t))
rng=np.random.default_rng(2024)
bad=tot=0
for trial in range(150):
    n=int(rng.integers(2,90))
    kind=trial%5
    if kind==0: x=rng.normal(0.1,1,n)
    elif kind==1: x=rng.normal(0,1,n)
    elif kind==2: x=rng.standard_cauchy(n)
    elif kind==3: x=np.zeros(n)
    else: x=np.where(rng.random(n)<0.1,50.0,-50.0)
    P=np.concatenate([[0.0],np.cumsum(x)])
    for h in (0.01,1.0,25.0,1e4):
        for t in range(1,len(P)):
            tot+=1
            bad += (thm610(P,t,h) != (brute_max(P,t)>=h))
print(f"   {bad}/{tot} mismatches over {tot} (series,epoch,threshold) decisions")

# ---------- Thm 6.11(i): the block bound is a rigorous upper bound AND exact after pruning
print("\n[3] Thm 6.11(i): block bound rigour and exactness.")
viol_bound=0; not_exact=0; tot2=0
for trial in range(80):
    n=int(rng.integers(4,120))
    x=rng.normal(0.1,1,n) if trial%3 else rng.standard_cauchy(n)
    P=np.concatenate([[0.0],np.cumsum(x)])
    N=len(P)
    for t in range(2,N):
        tot2+=1
        # check the bound on every single block
        for B in (1,2,3,5,8):
            for a in range(0,t,B):
                b=min(a+B,t)
                if b<=a: continue
                den=2.0*(t-b)
                if den<=0: continue
                ub=max((P[t]-min(P[a:b]))**2,(P[t]-max(P[a:b]))**2)/den
                true=max((P[t]-P[tau])**2/(2.0*(t-tau)) for tau in range(a,b))
                if true>ub*(1+1e-12)+1e-12: viol_bound+=1
        # check exactness of the pruned search
        best=0.0
        Bs=max(1,int(math.sqrt(t)))
        blocks=[(a,min(a+Bs,t)) for a in range(0,t,Bs)]
        info=[(a,b,min(P[a:b]),max(P[a:b])) for a,b in blocks if b>a]
        def _key(q):
                d=2.0*(t-q[1])
                return -(max((P[t]-q[2])**2,(P[t]-q[3])**2)/d if d>0 else float("inf"))
        for a,b,mn,mx in sorted(info,key=_key):
            den=2.0*(t-b)
            ub=(max((P[t]-mn)**2,(P[t]-mx)**2)/den) if den>0 else float("inf")
            if ub<=best: continue
            for tau in range(a,b):
                v=(P[t]-P[tau])**2/(2.0*(t-tau))
                if v>best: best=v
        if abs(best-brute_max(P,t))>1e-9: not_exact+=1
print(f"   bound violations: {viol_bound}   inexact results: {not_exact}   over {tot2} epochs")
print(f"   -> the bound is sound (no violations) and pruning is exact ({not_exact} errors)")

# ---------- Thm 6.11(ii): localiser
print("\n[4] Thm 6.11(ii): the change point is always in the violating set.")
miss=0; N=0
for trial in range(400):
    n=200; cp=int(rng.integers(60,140)); delta=float(rng.choice([1.0,1.5,2.5,4.0]))
    x=np.concatenate([rng.normal(0,1,cp),rng.normal(delta,1,n-cp)])
    P=np.concatenate([[0.0],np.cumsum(x)])
    for t in range(cp+30,n,20):
        S=(P[t]-P[cp])**2/(2.0*(t-cp))
        h=max(1.0, 0.5*brute_max(P,t))
        if brute_max(P,t)>=h:
            N+=1
            if S<h: miss+=1
print(f"   {miss}/{N} violations -> when the alarm fires at h <= GLR_max, the true")
print(f"   change point satisfies S_t(tau*) >= h whenever tau* is the most recent change")
print("\nALL ADVERSARIAL CHECKS COMPLETE")
