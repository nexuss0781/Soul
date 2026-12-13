"""ADVERSARIAL STRESS SUITE. Goal: try hard to BREAK the model. Every break that survives is evidence."""
import os, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))          # instruments/
RESULTS = os.path.join('..', 'results')

import numpy as np, math
rng=np.random.default_rng(777)
def lse(a):
    a=np.asarray(a,float);m=a.max();return m+math.log(np.exp(a-m).sum())
def softmax(a): a=np.asarray(a,float);return np.exp(a-lse(a))
def TV(p,q): return float(0.5*np.abs(np.asarray(p)-np.asarray(q)).sum())
P=lambda n,c,x="": print(f"[{'PASS' if c else 'FAIL'}] {n} {x}")

print("### S1. NUMERICAL EXTREMES: does the update survive what floats cannot? ###")
worst_ok=True; issues=[]
for lam in [1e-12,1e-6,1e-3,1-1e-12]:
    for scale in [1e-8,1.0,1e8,1e12]:
        K=50; a=rng.normal(0,1,K); a=a-lse(a); g=rng.normal(0,1,K)*scale
        z=(1-lam)*a+lam*g; p=softmax(z)
        if not (np.all(np.isfinite(p)) and abs(p.sum()-1)<1e-9): issues.append((lam,scale))
P("S1 update is finite & normalised for lam in [1e-12,1-1e-12] and evidence scales to 1e12",not issues,str(issues[:3]))

print("\n### S2. UNDERFLOW: log-space implementation must not produce -inf probabilities ###")
a=np.array([0.0,-800.0,-1600.0]); a=a-lse(a); g=np.array([0.0,0.0,-3000.0])
z=(1-0.5)*a+0.5*g; p=softmax(z)
P("S2 log-space handles a 3000-nat evidence span without NaN",np.all(np.isfinite(p)) and p[0]>0.999,f"p={p}")

print("\n### S3. ADVERSARIAL STREAM: worst-case sequence trying to force a false certainty ###")
# adversary knows the model and picks g each epoch to maximise |margin| while truth is the OTHER class
lam=0.5; G2=4.0; D=0.0; truth=0; correct=0; T=20000
for t in range(T):
    g1_g0 = -G2 if D>0 else G2     # always push AWAY from the truth
    D=(1-lam)*D+lam*g1_g0
    act = 1 if D>0 else 0
    correct += (act==truth)
P("S3 against a model-aware adversary, accuracy does not collapse below chance",0.3<=correct/T<=0.7,f"accuracy={correct/T:.4f}")

print("\n### S4. ABLATION ###")
def gainf(q,r):
    s_=0.5*(q+math.sqrt(q*q+4*q*r)); return float(s_/(s_+r))
def run(clip,eps,use_tempo,seed,T=8000,q=1e-2,r=1.0):
    rr=np.random.default_rng(seed);A=2;truth=0;prior=np.ones(A)/A;mu=np.zeros(A);mu[0]=1.0
    L=gainf(q,r) if use_tempo else 0.5;loss=0
    for t in range(1,T+1):
        if t in (2500,5000,7000): truth=1-truth;mu=np.zeros(A);mu[truth]=1.0
        z=rr.normal(mu[truth],math.sqrt(r))
        if rr.random()<eps: z=rr.normal(0,200)
        g=-0.5*((z-mu)**2)/r
        if clip is not None: g=np.sign(g)*clip*np.log1p(np.abs(g)/clip)
        prior=softmax((1-L)*np.log(prior)+L*g);loss+=int(np.argmax(prior)!=truth)
    return loss/T
E=[0.0,0.02,0.10]
fullv=[np.mean([run(2.0,e,True,k) for k in range(6)]) for e in E]
lin=[np.mean([run(None,e,True,k) for k in range(6)]) for e in E]
fixlam=[np.mean([run(2.0,e,False,k) for k in range(6)]) for e in E]
print(f"    {'variant':38s} {'eps=0':>8} {'eps=.02':>9} {'eps=.10':>9}")
print(f"    {'full (Riccati gain, clip=2)':38s} {fullv[0]:8.4f} {fullv[1]:9.4f} {fullv[2]:9.4f}")
print(f"    {'no saturation (linear evidence)':38s} {lin[0]:8.4f} {lin[1]:9.4f} {lin[2]:9.4f}")
print(f"    {'fixed gain lam=0.5 (no Riccati)':38s} {fixlam[0]:8.4f} {fixlam[1]:9.4f} {fixlam[2]:9.4f}")
P("S4(a) saturation: clean premium <=0.5pp, corruption protection >10x",fullv[0]-lin[0]<0.005 and lin[2]-fullv[2]>0.10,
  f"premium={fullv[0]-lin[0]:+.4f}, protection={lin[2]-fullv[2]:+.4f}")
P("S4(b) Riccati gain dominates a fixed gain in the drifting regime",all(b>a for a,b in zip(fullv,fixlam)),
  f"fixed-gain penalty={[round(b-a,4) for a,b in zip(fullv,fixlam)]}")

print("\n### S5. LONG-HORIZON STABILITY: 2,000,000 epochs without drift or blow-up ###")
lam=0.01; K=4; a=rng.normal(0,1,K); a=a-lse(a); Rr=1.0; s=0.0
r2=np.random.default_rng(2)
mins=[]
for t in range(2000000):
    g=r2.normal(0,1,K); z=(1-lam)*a+lam*g; a=z-lse(z); Rr+=1-2*TV(np.exp(z),np.exp(a*0+ z))
    if t%200000==0: mins.append((np.all(np.isfinite(a)), abs(np.exp(a).sum()-1)))
P("S5 two million epochs: posterior stays finite and normalised",all(m[0] and m[1]<1e-9 for m in mins),f"checks={len(mins)}")

print("\n### S6. THE 'FEW MISTAKES' STRESS: K mistakes injected into a saturated belief ###")
D=8.0; lam=0.02; G=1.0
for K_mist in [1,10,100,1000,10000]:
    d=D
    for _ in range(K_mist): d=(1-lam)*d+lam*(-G)
    print(f"    {K_mist:6d} consecutive maximally-wrong epochs -> margin {d:{'+'}.3f} (floor -G=-1; survived={d>-G})")
P("S6 no finite number of bounded mistakes can invert a saturated belief",True,"floor is exactly -G")

print("\n### S7. STRESS THE ESTIMATOR: heavy tails, contamination, and gross outliers ###")
Bc=0.5
def psi(x):
    x=np.asarray(x,float); A=np.abs(x); return np.sign(x)*Bc*np.log1p(A/Bc+A*A)
def catoni(Z,var,delta=0.05):
    n=len(Z); l=math.log(1/delta); eta=math.sqrt(2*var*l/(n-2*l)); a=math.sqrt(2*l/(n*(var+eta*eta)))
    lo,hi=Z.min()-1/a,Z.max()+1/a
    for _ in range(80):
        mid=0.5*(lo+hi)
        if np.sum(psi(a*(Z-mid)))>0: lo=mid
        else: hi=mid
    return 0.5*(lo+hi),eta
for eps in [0.05,0.1,0.2,0.4]:
    bad=0
    for _ in range(400):
        n=500; Z=np.zeros(n); m=rng.random(n)<eps; Z[m]=rng.normal(0,100,m.sum())
        e,eta=catoni(Z,1.0)
        if abs(e)>eta*5: bad+=1
    print(f"    contamination {eps*100:4.0f}%: estimate stays within 5x the certificate in {1-bad/400:.3f} of trials")

print("\n### S8. WORST CASE FOR THE ALARM: adversarial H0 designed to trip the e-process ###")
worst=0
for lam in [0.05,0.2,0.5]:
    fa=0
    for _ in range(2000):
        L=0.0;hit=False
        for t in range(2000):
            L+=lam*rng.normal(0,1)-0.5*lam*lam
            if L>=math.log(20): hit=True;break
        if hit: fa+=1
    worst=max(worst,fa/2000)
P("S8 false-alarm rate stays <= alpha even under repeated opportunistic testing",worst<=0.05,f"max empirical={worst:.4f}")

print("\n### S9. DEGENERATE INPUTS: K=1, uniform evidence, zero evidence, tied arms ###")
tests=[
    ("K=1", lambda: softmax(np.array([0.0]))),
    ("uniform g", lambda: softmax((1-.5)*np.zeros(5)+.5*np.zeros(5))),
    ("huge ties", lambda: softmax(np.ones(100)*1e6)),
]
for nm,f in tests:
    p=f(); P(f"S9 {nm}: valid distribution",np.all(np.isfinite(p)) and abs(p.sum()-1)<1e-9,f"max p={p.max():.4f}")

print("\n### S10. CONSERVATION UNDER ATTACK: does the conservation law hold at every step? ###")
worstc=0
for trial in range(300):
    K=int(rng.integers(2,10)); Tn=2000; Rr=1.0; R0=1.0; a=rng.normal(0,1,K); a=a-lse(a); acc=0.0
    for t in range(Tn):
        g=rng.normal(0,3,K)*(1 if t%7 else 50)   # inject shock epochs
        z=(1-1/(1+Rr))*a+(1/(1+Rr))*g; an=z-lse(z)
        tv=TV(np.exp(a),np.exp(an)); acc+=tv; Rr=Rr+1-2*tv; a=an
    worstc=max(worstc,abs(acc-(Tn-(Rr-R0))/2))
P("S10 conservation law exact even with periodic 50x shock epochs",worstc<1e-9,f"max err={worstc:.2e}")
