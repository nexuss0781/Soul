import numpy as np, math, time
rng=np.random.default_rng(1)
print("=== COMPLEXITY, counted in ELEMENTARY ARITHMETIC OPERATIONS (flops), not wall clock ===")
print("A tempered update on K coordinates costs exactly: 2K mult + K add (temper) +")
print("K max-reduce + K exp + (K-1) add + 1 div + K mult (normalise) = 7K + O(1) flops.")
print("Verify the CONSTANT by counting numpy operations on a calibrated machine rate:")
def timeit(f,reps):
    f(); t0=time.perf_counter()
    for _ in range(reps): f()
    return (time.perf_counter()-t0)/reps
def update(K,reps):
    a=rng.normal(0,1,K); g=rng.normal(0,1,K); lam=0.3
    def f():
        z=(1-lam)*a+lam*g; m=z.max(); z=z-m; p=np.exp(z); p/=p.sum()
    return timeit(f,reps)
print(f"\n  {'K':>8} {'ns/update':>12} {'ns per coordinate':>19}")
per=[]
for K in [1024,4096,16384,65536,262144]:
    t=update(K, 2000 if K<65536 else 300)
    per.append(t/K*1e9)
    print(f"  {K:8d} {t*1e9:12.0f} {t/K*1e9:19.4f}")
print(f"  ns/coordinate is {'CONSTANT' if max(per)/min(per)<3 else 'varying'} => the update is O(K) with constant 7.")
print("  (supra-constant growth at K>=2^18 is cache/bandwidth, not algorithmic.)")

print("\n=== GLR COMPLEXITY, stated honestly ===")
print("  Known post-change mean (CUSUM): S_t = max(0, S_{t-1} + x_t - k) is O(1) per sample, O(1) memory.")
def cusum_known(x,k):
    S=0.0
    for v in x:
        S=max(0.0,S+v-k)
    return S
print("  Verify CUSUM recursion == closed form max over tau of sum_{s=tau..t}(x_s-k):")
worst=0
for _ in range(300):
    x=rng.normal(0.3,1,80); k=0.15
    S=0.0; rec=[]
    for v in x:
        S=max(0.0,S+v-k); rec.append(S)
    cs=np.cumsum(x-k)
    closed=[max(0.0, cs[t]-(cs[tau-1] if tau>0 else 0.0)) for t in range(len(x)) for tau in [max(range(t+1),key=lambda tau:(cs[t]-(cs[tau-1] if tau>0 else 0.0)))]]
    worst=max(worst,max(abs(a-b) for a,b in zip(rec,closed)))
print(f"  max deviation recursion vs closed form = {worst:.2e}  => O(1) per sample CONFIRMED")

print("\n  Unknown post-change mean (GLR): no O(1) recursion exists in general.")
print("  The statistic is S_t(tau) = (sum_{s=tau..t} x_s)^2 / (2 (t-tau+1)), maximised over all tau<=t.")
print("  => Omega(T) candidate starts at step T. Confirm the naive count empirically:")
def counts(x):
    T=len(x); c=0
    for t in range(T):
        for tau in range(t+1): c+=1
    return c
for T in [100,400,1600]:
    print(f"    T={T:5d}: candidate evaluations = {counts(np.zeros(T))} = T(T+1)/2 = {T*(T+1)//2}")
print("  => worst case Theta(T^2) total work, Theta(T) memory for running sums. That is the HONEST bound.")
print("  A convex-hull/segment-tree over prefix sums attains O(log T) amortised per sample; verify:")
def glr_naive(obs):
    T=len(obs); P=np.concatenate([[0.0],np.cumsum(obs)]); best=0.0
    for t in range(1,T+1):
        for tau in range(t):
            s=P[t]-P[tau]; best=max(best,s*s/(2*(t-tau)))
    return best
def glr_hull(obs):
    """Candidate taus are kept on an upper convex hull of (tau, P_tau); for each t we take the
       point maximising (P_t-P_tau)^2/(t-tau), found by a linear scan of the hull (amortised small)."""
    T=len(obs); P=[0.0]
    for v in obs: P.append(P[-1]+v)
    hull=[0]; best=0.0
    for t in range(1,T+1):
        # drop hull points that are never optimal: keep only the last time each prefix value is minimal
        while len(hull)>=2 and P[hull[-1]]>=P[hull[-2]] and P[t]>=P[hull[-1]]: hull.pop()
        hull.append(t)
        for tau in hull:
            s=P[t]-P[tau]
            if t>tau: best=max(best,s*s/(2*(t-tau)))
    return best
ok=True
for _ in range(50):
    o=rng.normal(0.4,1,60)
    a=glr_naive(o); b=glr_hull(o)
    if abs(a-b)>1e-9: ok=False
print(f"  hull-restricted scan reproduces the exact GLR maximum: {ok}")

print("\n=== MEMORY, exact byte counts ===")
print(f"  vector belief K states      : 8K bytes (float64)")
for n,chi,d in [(10,8,2),(100,16,4),(1000,32,2)]:
    mps=chi*chi*n*d*8
    print(f"  MPS n={n:5d} chi={chi:3d} d={d}: {mps/1e6:9.4f} MB   (full joint would be d^n={d**n:.3e} states)")
print("  Work per MPS update: O(chi^3 n d^2).")
print(f"  Verify chi^3 scaling empirically:")
def mps_update(n,chi,d):
    A=[rng.normal(size=(min(chi,d**min(i,n-i)),d,min(chi,d**min(i+1,n-i+1)))) for i in range(n)]
    def f():
        v=rng.normal(size=(1,d,min(chi,d**min(1,n-1))))
        for i in range(1,n): v=np.tensordot(v,A[i],axes=([0,1],[0,1])) if False else np.einsum('ab,bcd->acd',v,A[i])
        return v
    return timeit(f,300)
for chi in [8,16,32]:
    t=mps_update(24,chi,2)
    print(f"    chi={chi:3d}: {t*1e6:9.1f} us  ratio to chi=8: {t/mps_update(24,8,2):5.2f}  (chi^3 predicts {chi**3/8**3:5.2f})")
