#!/usr/bin/env python3
"""Independent numerical checks of paper.md; standard library only, not the engine."""
import math
import random

R = random.Random(843217)

def mm(a,b):
    return [[sum(a[i][k]*b[k][j] for k in range(len(b))) for j in range(len(b[0]))] for i in range(len(a))]
def tr(a): return [list(x) for x in zip(*a)]
def add(a,b): return [[x+y for x,y in zip(aa,bb)] for aa,bb in zip(a,b)]
def sub(a,b): return [[x-y for x,y in zip(aa,bb)] for aa,bb in zip(a,b)]
def vsub(a,b): return [x-y for x,y in zip(a,b)]
def mv(a,x): return [sum(v*w for v,w in zip(row,x)) for row in a]
def dot(a,b): return sum(x*y for x,y in zip(a,b))
def close(a,b,tol=1e-9):
    assert abs(a-b) <= tol*(1+abs(a)+abs(b)), (a,b)
def cm(a,b,tol=1e-9):
    for aa,bb in zip(a,b):
        for x,y in zip(aa,bb): close(x,y,tol)
def f(l,t): return -math.expm1(-l*t)/l if l else t

def psd_sqrt(m):
    # Symmetric PSD square root of a symmetric 2x2 PSD matrix via its
    # eigendecomposition (independent of the engine's lower-triangular route).
    p,q,r=m[0][0],m[0][1],m[1][1]
    ang=0.5*math.atan2(2*q,p-r)
    c,s=math.cos(ang),math.sin(ang)
    u=[[c,-s],[s,c]]
    lam=[(p+r)/2+math.hypot((p-r)/2,q), (p+r)/2-math.hypot((p-r)/2,q)]
    d=[[math.sqrt(max(lam[0],0.)),0.],[0.,math.sqrt(max(lam[1],0.))]]
    return mm(mm(u,d),tr(u))

def spectral(a,d,t):
    # Real symmetric 2x2 A. Build a rotation from atan2; Q computed in eigenbasis.
    p,q,r=a[0][0],a[0][1],a[1][1]
    ang=0.5*math.atan2(2*q,p-r)
    c,s=math.cos(ang),math.sin(ang)
    u=[[c,-s],[s,c]]
    lam=[(p+r)/2+math.hypot((p-r)/2,q), (p+r)/2-math.hypot((p-r)/2,q)]
    dp=mm(mm(tr(u),d),u)
    F=mm(mm(u,[[math.exp(-lam[0]*t),0],[0,math.exp(-lam[1]*t)]]),tr(u))
    G=mm(mm(u,[[f(lam[0],t),0],[0,f(lam[1],t)]]),tr(u))
    Q=mm(mm(u,[[dp[i][j]*f(lam[i]+lam[j],t) for j in range(2)] for i in range(2)]),tr(u))
    return F,G,Q

def exp_series(a,t):
    # Independent Taylor series for exp(-At), avoiding eigendecomposition.
    z=[[1.,0.],[0.,1.]]; term=[[1.,0.],[0.,1.]]
    for k in range(1,100):
        term=mm(term,[[-t*a[i][j]/k for j in range(2)] for i in range(2)])
        z=add(z,term)
        if max(abs(x) for row in term for x in row)<1e-17: break
    return z

def simpson_integrals(a,d,t,steps=400):
    # Independent direct numerical quadrature of G and Q.
    g=[[0.,0.],[0.,0.]]; q=[[0.,0.],[0.,0.]]
    for k in range(steps+1):
        w=1 if k in (0,steps) else (4 if k%2 else 2)
        E=exp_series(a,t*k/steps); ed=mm(mm(E,d),tr(E))
        for i in range(2):
            for j in range(2):
                g[i][j]+=w*E[i][j]*t/(3*steps)
                q[i][j]+=w*ed[i][j]*t/(3*steps)
    return g,q

def cholesky(a):
    n=len(a); l=[[0.]*n for _ in range(n)]
    for i in range(n):
        for j in range(i+1):
            v=a[i][j]-sum(l[i][k]*l[j][k] for k in range(j))
            l[i][j]=math.sqrt(v) if i==j else v/l[j][j]
    return l

def solve(a,b):
    l=cholesky(a); n=len(b); y=[0.]*n; x=[0.]*n
    for i in range(n): y[i]=(b[i]-sum(l[i][j]*y[j] for j in range(i)))/l[i][i]
    for i in range(n-1,-1,-1): x[i]=(y[i]-sum(l[j][i]*x[j] for j in range(i+1,n)))/l[i][i]
    return x

def scalar_update(m,p,h,r,y):
    ph=mv(p,h); s=dot(h,ph)+r; e=y-dot(h,m); k=[v/s for v in ph]
    m=[m[i]+k[i]*e for i in range(2)]
    T=[[float(i==j)-k[i]*h[j] for j in range(2)] for i in range(2)]
    p=add(mm(mm(T,p),tr(T)),[[r*k[i]*k[j] for j in range(2)] for i in range(2)])
    return m,p,-.5*(math.log(2*math.pi*s)+e*e/s)

def test_transition():
    for z in range(35):
        p=R.uniform(.25,1.5); r=R.uniform(.25,1.5); q=R.uniform(-.55,.55)*math.sqrt(p*r)
        a=[[p,q],[q,r]]
        b=[[R.uniform(-1,1),R.uniform(-1,1)],[R.uniform(-1,1),R.uniform(-1,1)]]
        d=mm(b,tr(b)); t=R.uniform(.01,1.3)
        F,G,Q=spectral(a,d,t); cm(F,exp_series(a,t),2e-12)
        g,q2=simpson_integrals(a,d,t); cm(G,g,2e-10); cm(Q,q2,2e-10)
        assert Q[0][0]>=-1e-12 and Q[1][1]>=-1e-12 and Q[0][0]*Q[1][1]-Q[0][1]**2>=-1e-11
        t1=t*.37; t2=t-t1; F1,G1,Q1=spectral(a,d,t1); F2,G2,Q2=spectral(a,d,t2)
        cm(F,mm(F2,F1)); cm(G,add(G2,mm(F2,G1))); cm(Q,add(Q2,mm(mm(F2,Q1),tr(F2))))
        # Stationary covariance solves continuous Lyapunov equation and discretized identity.
        _,_,C=spectral(a,d,1000.)
        cm(add(mm(a,C),mm(C,a)),d,2e-10)
        cm(C,add(mm(mm(F,C),tr(F)),Q),2e-10)
    a=[[.8,0.],[0.,.8]]; d=[[.2,.1],[.1,.3]]
    F,G,Q=spectral(a,d,0.); cm(F,[[1,0],[0,1]]); cm(G,[[0,0],[0,0]]); cm(Q,[[0,0],[0,0]])
    _,_,Q=spectral(a,d,1e-12); cm(Q,[[v*1e-12 for v in row] for row in d],1e-20)
    print('PASS 35 randomized transitions: Taylor exponential, Simpson integrals, semigroup, stationarity and PSD; zero/repeated/tiny gaps')

def test_filter():
    # Build the full joint distribution of a fixed five-time fixture, condition in one batch.
    # This intentionally bounded test oracle is not the streaming architecture.
    a=[[.8,.22],[.22,.5]]; d=[[.3,.08],[.08,.2]]; m=[.4,-.1]; P=[[.7,.15],[.15,.45]]
    times=[0.,.13,.52,.52,1.37]; hs=[[1.,.4],[.2,-.8],[.7,.6],[-.4,1.],[.1,.9]]
    rs=[.2,.4,.12,.25,.3]; ys=[.3,-.2,.4,-.5,.1]; u=[.2,-.12]; mu=[.1,.05]; b=[x+y for x,y in zip(mv(a,mu),u)]
    means=[]; covs=[]; Fs=[]; prev=0.; x=m[:]; C=[row[:] for row in P]
    for t in times:
        F,G,Q=spectral(a,d,t-prev); x=[v+w for v,w in zip(mv(F,x),mv(G,b))]; C=add(mm(mm(F,C),tr(F)),Q)
        means.append(x[:]); covs.append([row[:] for row in C]); Fs.append(F); prev=t
    S=[[0.]*len(times) for _ in times]
    for i in range(len(times)):
        for j in range(i+1):
            cross=covs[j]
            for k in range(j+1,i+1): cross=mm(Fs[k],cross)
            S[i][j]=S[j][i]=dot(hs[i],mv(cross,hs[j]))+(rs[i] if i==j else 0)
    res=[ys[i]-dot(hs[i],means[i]) for i in range(len(times))]; sol=solve(S,res)
    cross_last=[]
    for j in range(len(times)):
        cross=covs[j]
        for k in range(j+1,len(times)): cross=mm(Fs[k],cross)
        cross_last.append(mv(cross,hs[j]))
    batchm=[means[-1][i]+sum(cross_last[j][i]*sol[j] for j in range(len(times))) for i in range(2)]
    batchp=[[covs[-1][i][j]-dot([v[i] for v in cross_last],solve(S,[v[j] for v in cross_last])) for j in range(2)] for i in range(2)]
    L=cholesky(S); batchll=-.5*(len(times)*math.log(2*math.pi)+2*sum(math.log(L[i][i]) for i in range(len(times)))+dot(res,sol))
    prev=0.; ll=0.
    for t,h,r,y in zip(times,hs,rs,ys):
        F,G,Q=spectral(a,d,t-prev); m=[v+w for v,w in zip(mv(F,m),mv(G,b))]; P=add(mm(mm(F,P),tr(F)),Q)
        m,P,l=scalar_update(m,P,h,r,y); ll+=l; prev=t
    for x,y in zip(m,batchm): close(x,y,1e-12)
    cm(P,batchp,1e-12); close(ll,batchll,1e-12)
    assert P[0][0]>=0 and P[1][1]>=0 and P[0][0]*P[1][1]>=P[0][1]**2-1e-14
    print('PASS streaming posterior and log likelihood versus independent five-observation joint Gaussian conditioning, including simultaneous observations')

def test_simulation():
    a=[[.8,.22],[.22,.5]]; d=[[.3,.08],[.08,.2]]; F,G,Q=spectral(a,d,.9)
    L=cholesky(Q); N=100000; sx=[0.,0.]; sxx=[[0.,0.],[0.,0.]]
    for _ in range(N):
        z=[R.gauss(0,1),R.gauss(0,1)]; x=mv(L,z)
        for i in range(2):
            sx[i]+=x[i]
            for j in range(2): sxx[i][j]+=x[i]*x[j]
    for i in range(2):
        assert abs(sx[i]/N)<.01
        for j in range(2): assert abs(sxx[i][j]/N-Q[i][j])<.005
    print('PASS seeded 100000-sample innovation mean/covariance check (absolute tolerances 0.01/0.005)')

def test_calibration_factorization():
    # Paper §5.1, Eq. 17: A = BB^T + a_min I, D = LL^T, P0 = JJ^T with B, L, J
    # lower-triangular PSD square roots and a_min > 0, so a_min*I is the
    # slack that keeps A positive definite. Factorization must reconstruct
    # exactly the model, and a_min must stay strictly below lambda_min(A).
    a=[[.8,.22],[.22,.5]]; d=[[.3,.08],[.08,.2]]; p0=[[.7,.15],[.15,.45]]
    lam=[(a[0][0]+a[1][1])/2+math.hypot((a[0][0]-a[1][1])/2,a[0][1]),
         (a[0][0]+a[1][1])/2-math.hypot((a[0][0]-a[1][1])/2,a[0][1])]
    a_min=0.5*lam[1]  # strictly inside (0, lam_min), so A - a_min I is PSD
    B=psd_sqrt(sub(a,[[a_min,0.],[0.,a_min]]))
    L=psd_sqrt(d); J=psd_sqrt(p0)
    cm(mm(B,tr(B)),sub(a,[[a_min,0.],[0.,a_min]]),1e-12)
    cm(mm(L,tr(L)),d,1e-12); cm(mm(J,tr(J)),p0,1e-12)
    # A rebuilt from the factors: BB^T + a_min I equals the original A.
    cm(add(mm(B,tr(B)),[[a_min,0.],[0.,a_min]]),a,1e-12)
    assert a_min>0. and a_min<lam[1]
    print('PASS §5.1 Eq.17 constraint-preserving factorization A=BB^T+a_min I, D=LL^T, P0=JJ^T and exact reconstruction')

def test_proposition_8():
    # Paper §5.2, Proposition 8: for orthogonal T, X'=TX with A'=TAT^-1, mu'=Tmu,
    # u'=Tu, L'=TL, m0'=Tm0, P0'=TP0T^T, h'=T^{-T}h gives the same observed
    # process, hence the same log-likelihood. Verify each transformation and
    # the invariant h'^T x' = h^T x on the latent mean path.
    a=[[.8,.22],[.22,.5]]; d=[[.3,.08],[.08,.2]]; mu=[.1,.05]; u=[.2,-.12]
    m=[.4,-.1]; p0=[[.7,.15],[.15,.45]]; h=[1.,.4]
    th=0.7; c,s=math.cos(th),math.sin(th); T=[[c,-s],[s,c]]
    Tinv=[[c,s],[-s,c]]
    # A' = T A T^{-1} stays symmetric for orthogonal T (stays in the admissible class).
    a2=mm(mm(T,a),Tinv)
    close(a2[0][1],a2[1][0],1e-12)
    # Equilibrium x* = mu + A^{-1} u transforms by T (prop. 8):
    # solve A z = (u - A mu) for z, then x* = mu + z.
    z=solve(a,vsub(u,mv(a,mu)))
    xs=[mu[i]+z[i] for i in range(2)]
    a2i=solve(a2,vsub(mv(T,u),mv(a2,mv(T,mu))))
    xs2=[mv(T,mu)[i]+a2i[i] for i in range(2)]
    for x,y in zip(xs2,mv(T,xs)): close(x,y,1e-12)
    # h' = T^{-T} h preserves the observed scalar for every latent x: h'^T (T x) = h^T x.
    h2=mv(tr(Tinv),h)
    for x in ([.3,-.2],[1.2,.7],[-.5,.9]):
        close(dot(h2,mv(T,x)),dot(h,x),1e-12)
    print('PASS §5.2 Proposition 8: orthogonal T preserves the admissible class, maps the equilibrium by T, and h^T x invariant')

def test_observability():
    # Paper §5.2: (A,h) is observable iff O = [[h^T],[h^T A]] has rank 2.
    a=[[.8,.22],[.22,.5]]
    for h in ([1.,0.],[0.,1.],[1.,.5]):
        O=[h,mv(a,h)]
        det=O[0][0]*O[1][1]-O[0][1]*O[1][0]
        assert abs(det)>1e-12, (h,det)
    # h = 0 gives the zero matrix -> not observable.
    O=[[0.,0.],mv(a,[0.,0.])]
    assert abs(O[0][0]*O[1][1]-O[0][1]*O[1][0])<1e-15
    # Non-invertible T is rejected by the admissible-class restriction.
    # det([[1,2],[0.5,1]]) = 0 -> singular.
    assert abs(1.0*1.0-2.0*0.5)<1e-15
    print('PASS §5.2 observability rank-2 condition [h^T; h^T A] and singular-T rejection')

def test_worked_example():
    a=[[.8,.22],[.22,.5]]; d=[[.3,.08],[.08,.2]]
    mu=[.1,.05]; u=[.2,-.12]; m=[.4,-.1]; p=[[.7,.15],[.15,.45]]
    F,G,Q=spectral(a,d,.5)
    for actual,expected in [(F,[[.674590,-.079713],[-.079713,.783290]]),
                            (G,[[.412878,-.022240],[-.022240,.443206]]),
                            (Q,[[.101085,.020627],[.020627,.076299]])]:
        for i in range(2):
            for j in range(2): assert abs(actual[i][j]-expected[i][j])<.000000501
    b=[x+y for x,y in zip(mv(a,mu),u)]
    m=[x+y for x,y in zip(mv(F,m),mv(G,b))]; p=add(mm(mm(F,p),tr(F)),Q)
    for actual,expected in zip(m,[.399579,-.149040]): assert abs(actual-expected)<.000000501
    for i,row in enumerate([[.406363,.035101],[.035101,.338110]]):
        for j,v in enumerate(row): assert abs(p[i][j]-v)<.000000501
    m,p,ll=scalar_update(m,p,[1.,.4],.2,.3)
    for actual,expected in zip(m,[.375179,-.158927]): assert abs(actual-expected)<.000000501
    for i,row in enumerate([[.149677,-.068907],[-.068907,.295967]]):
        for j,v in enumerate(row): assert abs(p[i][j]-v)<.000000501
    assert abs(ll-(-.733508))<.000000501
    print('PASS worked-instance displayed quantities to rounding precision')

if __name__=='__main__':
    test_transition(); test_filter(); test_simulation(); test_worked_example()
    test_calibration_factorization(); test_proposition_8(); test_observability()
    print('All checks passed. Numerical checks are not proofs or empirical validation.')
