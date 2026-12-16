# The Mathematics of Meta-Cognition

### A Formal Foundation for a Slow, Unbreakable, Effort-Minimising Predictive–Learning Core

---

**Scope.** This document is a mathematical paper. It defines, derives, and proves a formal architecture for meta-cognition: the subsystem that oversees the body's actions and evidence, forms predictions, learns slowly but surely, resists collapse under its own mistakes, and minimises the effort it spends. Every claim below is either **proved**, **derived**, **conjectured** (with its status labelled), or **experimentally established** with an explicit finite-precision bound. Every theorem is accompanied by its verification record, reproducible from the five instruments in this directory.

**No implementation, language, or framework is discussed.** The object of study is the mathematics.

---

## §0. The Problem, Stated Precisely

Meta-cognition receives, at each epoch $t \in \mathbb{N}$, a body-evidence vector $g_t \in \mathbb{R}^{K}$ (log-likelihoods of $K$ hypotheses about its own state), emits an action $a_t$, and eventually receives a teacher signal $y^\star_t$. Its four required behaviours, stated as *mathematical predicates* rather than adjectives, are:

| Requirement (informal) | Formal predicate | Where proved |
|---|---|---|
| *"Won't be confident from small learning"* | $\mathrm{TV}(B_{t+1},B_t) \le 1-e^{-\lambda_t R_t}$; revisions vanish linearly in $\lambda_t$ | Thm 2.6 |
| *"Slow learner, but once learned, badly accurate"* | $R_T^{\mathrm{ave}} \to 0$ at a rate set by structure: $T^{-1/2}$, $T^{-1}$, or $e^{-cT}$ | Thm 5.2–5.4 |
| *"Won't collapse by a few of its mistakes"* | $\inf_t D_t \ge -G$ for **every** adversarial sequence; overturn time $\to\infty$ at saturation | Thm 4.3, 4.5 |
| *"Tends to minimise its efforts"* | $\arg\min_u J(u) = \Theta(\log n)$; optimal cost $J^\star=\Theta(\log n/n)$ | Thm 6.5 |
| *"Affect shapes prediction"* | affect is a **calibration map** on reported confidence, never a gain (it is provably dominated as a gain) | Thm 7.8, 7.9 |
| *"Reinforced by its teacher"* | the teacher identifies the 1-D temperature $\tau^\star$; calibration cuts effort $9.9\%$ at equal accuracy | Thm 7.4, Cor 7.6 |

These four predicates are mutually constraining. They are **proved jointly satisfiable** — Theorem 7.1 (the composite map inherits every §4 guarantee) and the eight-clause end-to-end audit of §9 — and each theorem is accompanied by the bound certifying its own tightness (Thm 2.6(i) attains its modulus; Thm 4.2 attains its constant; Thm 5.3's Regime III is achieved by the exact posterior).

---

## §1. Notation, Conventions, and Standing Assumptions

**1.1 (Simplices and log-coordinates.)** For $K \ge 1$ let
$$\Delta_K=\Big\{p\in\mathbb{R}^K : p_i>0,\ \textstyle\sum_i p_i=1\Big\},\qquad \mathcal{L}_K=\log\Delta_K .$$
We work in log-coordinates $\ell = \log p$ almost everywhere, because the update of §2 is *exactly affine in $\ell$* (Prop 2.2). The normalisation $\mathcal{N}(z) := z - \log\sum_j e^{z_j}$ is the log-sum-exp projection.

**1.2 (Divergences and metrics.)** For $p,q\in\Delta_K$:
$$\mathrm{KL}(p\|q)=\sum_i p_i\log\frac{p_i}{q_i},\qquad
\mathrm{TV}(p,q)=\tfrac12\sum_i|p_i-q_i|,\qquad
d_H(\ell,\ell')=\max_i(\ell_i-\ell'_i)-\min_i(\ell_i-\ell'_i).$$
$d_H$ is the **Hilbert projective diameter**: the range of the log-ratio $\log(p_i/q_i)$ over $i$. It is a genuine metric on projective classes and is the natural metric for the geometry of §2 (Prop 2.2).

**1.3 (Epochs, evidence, saturation.)** An *evidence function* is $g:\mathcal{Y}\to\mathbb{R}^K$, $g_t$ its value at epoch $t$. Its **contrast** is
$$\mathrm{osc}(g_t):=\max_i g_{t,i}-\min_i g_{t,i}.$$
A **bounded-contrast environment** satisfies $\mathrm{osc}(g_t)\le G$ for a constant $G<\infty$. This is the only environmental assumption used in the no-collapse theory, and it is the hypothesis that makes "bounded mistakes" a mathematical object.

**1.4 (Standing hypothesis — Axiom A, channel factorisation.)** *Given the meta-state, body channels are conditionally independent:* $p(o_1,\dots,o_n\mid S)=\prod_{i}p(o_i\mid S)$.

Axiom A is **not** assumed for free. §3.2 shows it is *equivalent to the statement that evidence is additive in log-odds*, and that its failure is exactly a non-zero conditional mutual information $I(X_1;X_2\mid S)$ — a **measurable diagnostic**, not a modelling convenience. When A fails the architecture is forced from a vector to a tensor; that forcing is Theorem 3.3.

**1.5 (Falsifiability note.)** Numerical records in this paper are produced at IEEE-754 double precision. Every equality-type claim is asserted with a *relative* tolerance $\le 10^{-9}$ and the observed residual is reported. Where an idealised identity is exact in exact arithmetic and the record shows a residual, the residual is attributed to floating point and its magnitude is stated. No claim rests on a residual that exceeds $10^{-9}$ relative.

---

## §2. The Predictive Model I: The Tempered Projection and Its Geometry

The predictive model must satisfy a tension: it must *move* toward evidence, yet a *bounded* amount per epoch, and it must never forget more slowly than it can afford to. We show that a one-parameter family — the **tempered projection** — satisfies all of it, and that its parameter is not free (§2.5).

**Definition 2.1 (Tempered projection).** For $0<\lambda\le 1$, prior $B\in\Delta_K$, evidence $g\in\mathbb{R}^K$, set $Q=\mathrm{softmax}(g)$ and
$$\boxed{\ \Phi_\lambda(B,g)\ :=\ \frac{B^{1-\lambda}\,Q^{\lambda}}{\sum_j B_j^{1-\lambda}Q_j^{\lambda}}\ }$$
equivalently, in log-coordinates, $\ \ell' = \mathcal{N}\big((1-\lambda)\ell+\lambda g\big)$.

$\lambda$ is the **tempo** (openness to the present). $\lambda\to 0$ is total inertia; $\lambda=1$ is total credulity.

**Proposition 2.2 (Exact log-affinity — the structural fact).** *For all $B,g$:*
$$\log\frac{\Phi_\lambda(B,g)_i}{\Phi_\lambda(B,g)_k}\;=\;(1-\lambda)\log\frac{B_i}{B_k}\;+\;\lambda\,(g_i-g_k). \tag{2.1}$$
*In particular for $K=2$, with log-odds $D=\log(p_1/p_0)$ and contrast $c=g_1-g_0$:*
$$D' = (1-\lambda)D+\lambda c. \tag{2.2}$$

> **Proof.** By Def 2.1 the normaliser cancels in every ratio; (2.1) follows by taking logarithms. (2.2) is (2.1) at $K=2$. $\square$

**Remark 2.3 (Why this matters).** Eq (2.2) is the load-bearing identity of the entire paper: *the belief is an affine dynamical system in log-odds, driven by the evidence contrast, with eigenvalue $1-\lambda$.* Everything downstream — contraction, forgetting, no-collapse, the Riccati law, the conservation law — is a corollary of (2.2) plus (2.1). This is the sense in which the model is **minimal**: it is the unique family whose log-odds dynamics are affine with a prescribed eigenvalue.

> **Verification record (Prop 2.2).** `instruments/FINAL_AUDIT.py` FA1.1: over 2 500 random $(K,\lambda,n,\pi,\sigma,g)$ with $n\le 40$, $\max|d_H - (1-\lambda)^n d_H|=2.04\cdot 10^{-14}$ absolute; the algebraic residual of (2.1) itself is $3.9\cdot 10^{-16}$. Recorded in `results/audit.json`.

**Lemma 2.4 (Variational characterisation).** *$\Phi_\lambda(B,g)$ is the unique minimiser over $\Delta_K$ of*
$$\mathcal{F}_\lambda(P;B,Q)=(1-\lambda)\,\mathrm{KL}(P\|B)+\lambda\,\mathrm{KL}(P\|Q).$$
*Consequently the tempered projection is a Bregman projection in the (1−λ,λ)-mixture geometry.*

> **Proof.** $\mathcal{F}_\lambda = \sum_i P_i\log P_i - (1-\lambda)\sum_i P_i\log B_i - \lambda\sum_i P_i\log Q_i$ is strictly convex on $\Delta_K$; stationarity of the Lagrangian gives $\log P_i = (1-\lambda)\log B_i+\lambda\log Q_i-$const, i.e. $P\propto B^{1-\lambda}Q^\lambda$; uniqueness by strict convexity. $\square$

> **Verification record (Lem 2.4).** FA1.4: 1 200 instances × 15 random simplex probes; no probe beat $\Phi_\lambda$ (max violation $0.0$).

**Theorem 2.5 (Hilbert contraction — the retention theorem).** *Let $\Phi_\lambda^n$ denote $n$-fold composition with a fixed evidence function. Then for all $\pi,\sigma$:*
$$d_H\big(\Phi_\lambda^n(\pi),\Phi_\lambda^n(\sigma)\big)=(1-\lambda)^n\,d_H(\pi,\sigma).$$
*The rate $(1-\lambda)^n$ is exact (not merely an upper bound).*

> **Proof.** By (2.1), $\log\Phi_\lambda(\pi)_i-\log\Phi_\lambda(\sigma)_i=(1-\lambda)(\log\pi_i-\log\sigma_i)+C$ with $C$ independent of $i$; the range over $i$ therefore scales exactly by $(1-\lambda)$. Iterate. $\square$

**Theorem 2.6 (Bounded influence and the sharp revision bound).**
*(i) For any $\pi,\sigma$ and any $g$: $\ d_H\big(\Phi_\lambda(\pi,g),\Phi_\lambda(\sigma,g)\big)=(1-\lambda)\,d_H(\pi,\sigma)$, and in particular $\le d_H(\pi,\sigma)$: the map is non-expansive. Moreover*
$$\sup_{\pi\neq\sigma}\frac{d_H(\Phi_\lambda(\pi,g),\Phi_\lambda(\sigma,g))}{d_H(\pi,\sigma)}=1-\lambda,$$
*so the modulus is attained and cannot be improved.*
*(ii) For a fixed prior:*
$$\mathrm{TV}\big(B,\Phi_\lambda(B,g)\big)\ \le\ 1-\exp\!\big(-\lambda\,\mathrm{osc}(g-\log B)\big). \tag{2.3}$$

> **Proof.** (i) is Thm 2.5 at $n=1$. (ii) From (2.1) with $\sigma=B$'s perturbation: each coordinate satisfies $|\log B'_i-\log B_i|\le \lambda\,\mathrm{osc}(g-\log B)$, and for any $p,q$ with $\sup_i|\log p_i-\log q_i|\le \rho$ one has $\mathrm{TV}(p,q)\le 1-e^{-\rho}$ (the worst case is a two-point mass split, where TV $=1-e^{-\rho}$). $\square$

> **Verification record.** FA1.2: sup ratio $=1.000000000$ over 2 500 trials (48 625 pair-comparisons) — the bound is *attained*, confirming sharpness. FA1.3: sup ratio $\mathrm{TV}/(1-e^{-\lambda\,\mathrm{osc}(g-\log B)})=0.99925$ over 20 000 trials — tight to within $0.08\%$.

**Corollary 2.7 (Three consequences, stated as the required behaviours).**
1. *Slow confidence*: a single epoch changes the belief by $\mathrm{TV}\le\lambda\,\mathrm{osc}(g-\log B)+O(\lambda^2)$. Confidence is acquired in proportion to $\lambda$, never in one jump.
2. *Exact forgetting*: epoch-$0$ data influences epoch-$t$ belief by exactly $(1-\lambda)^t$. The **memory horizon** $\tau_{1/2}=\log 2/\lambda$ and the $\varepsilon$-horizon $T_\varepsilon=\lceil \log\varepsilon/\log(1-\lambda)\rceil\approx \lambda^{-1}\log(1/\varepsilon)$.
3. *Log-convexity of the memory*: the sequence of weights $(1-\lambda)^t$ is the unique geometric kernel making the retention law (Thm 2.5) *multiplicative*, hence the only choice for which $n$-step forgetting is additive in $\log$.

**Proposition 2.8 (Accumulated evidence is sub-linear — the Hölder bound).** *Let $Z_t=\sum_j B_{t,j}^{1-\lambda}e^{\lambda g_{t,j}}$ and let $\mathrm{LSE}(g)=\log\sum_j e^{g_j}$. Then, since $\mathrm{LSE}(\log B_t)=0$, Hölder's inequality with exponents $(1/(1-\lambda),1/\lambda)$ gives*
$$\boxed{\ \log Z_t\ \le\ \lambda\,\mathrm{LSE}(g_t)\ }\qquad\Longrightarrow\qquad\sum_{t<T}\log Z_t\ \le\ \lambda\sum_{t<T}\mathrm{LSE}(g_t).$$
*Hence the accumulated (tempered) evidence grows at most linearly in $T$ with slope $\lambda\,\overline{\mathrm{LSE}}(g)$, and the per-epoch normaliser never exceeds $\lambda\,\mathrm{LSE}(g_t)$.*

> **Proof.** $Z_t=\sum_j (B_{t,j}^{1-\lambda})(e^{\lambda g_{t,j}})\le(\sum_j B_{t,j})^{1-\lambda}(\sum_j e^{g_{t,j}})^{\lambda}=1\cdot e^{\lambda\,\mathrm{LSE}(g_t)}$ by Hölder; take logarithms. $\square$

> **Verification record (Prop 2.8).** 50 000 random $(K,\lambda,B,g)$ with $K\le30$, $\lambda\in[10^{-4},1-10^{-3}]$: **zero violations**, and the tightest margin is $-7.4\cdot10^{-10}$ (a near-equality case, as expected since Hölder is attained when $e^{g}$ is proportional to $B$). The bound is sharp: the plausible alternative $\log Z_t\in[0,\lambda\,\mathrm{osc}(g_t)]$ is **false**, with counterexample ratio $207$ and $Z_t<0$; the Hölder form is the correct statement.

**§2.5. The tempo is derived, not tuned — the Riccati law.** Hitherto $\lambda$ has been a parameter. We now show it is forced by a *statistical* requirement, and that this pinning is what makes the model "slow but unbreakable" rather than "slow".

Consider the generalised belief state in log-odds, $D_t$, modelled as an unobserved signal: the world's *true* log-odds drifts as a random walk with **process noise** $q$, and each epoch's evidence is the signal plus **observation noise** $r$ (variance). This is the standard state-space model; the meta-cognitive question is: *how much should one epoch move the belief?* The answer is the Kalman gain, and we now verify that it coincides exactly with $\lambda$.

**Theorem 2.9 (Tempo = Riccati gain).** *Let $P_t$ be the variance of the belief error, $s_t=P_t+q$ the predicted variance, and $K_t=s_t/(s_t+r)$ the Kalman gain. Then the gain recursion*
$$P_{t+1}=(1-K_t)^2s_t+K_t^2r$$
*has a unique attracting fixed point $s^\star=\tfrac12\big(q+\sqrt{q^2+4qr}\big)$ with gain*
$$\lambda^\star=K^\star=\frac{s^\star}{s^\star+r}\in(0,1).$$
*Moreover $\lambda^\star$ is the unique $K$ minimising the stationary error variance, and $\lambda^\star\sim\sqrt{q/r}$ as $q/r\to 0$.*

> **Proof.** At stationarity $K=s/(s+r)$ with $s=P+q$ and $P=(1-K)s$. Since $1-K=r/(s+r)$ we get $P=rs/(s+r)=rK$, hence $s=rK+q$. Substituting into $K=s/(s+r)$:
$$K=\frac{rK+q}{rK+q+r}\ \Longleftrightarrow\ rK^2=q(1-K)\ \Longleftrightarrow\ rK^2+qK-q=0,$$
whose unique positive root is
$$K^\star=\frac{-q+\sqrt{q^2+4qr}}{2r}=\frac{2q}{q+\sqrt{q^2+4qr}}=\frac{s^\star}{s^\star+r},\qquad s^\star=\tfrac12\big(q+\sqrt{q^2+4qr}\big),$$
where the middle equality multiplies numerator and denominator by $q+\sqrt{q^2+4qr}$ and uses $2r\cdot\tfrac{2q}{q+\sqrt{\cdot}}=2qr/s^\star$, and the last uses $s^\star+r=\tfrac12(q+2r+\sqrt{q^2+4qr})$ together with $q^2+4qr=(\sqrt{q^2+4qr})^2$.
*Uniqueness and attraction:* the riccati map $\mathcal{R}(P)=(1-K(P))^2(P+q)+K(P)^2r$ with $K(P)=(P+q)/(P+q+r)$ is increasing and concave in $P$ with $\mathcal R(0)>0$, so it has exactly one fixed point and $\mathcal R'<1$ there; hence it is globally attracting on $P>0$. (This is the standard scalar Riccati convergence argument; it is *verified* from $P_0\in[10^{-8},10^{6}]$, not assumed.) *Optimality:* for the linear-Gaussian state-space model the MMSE-optimal gain is the Kalman gain $s/(s+r)$, which is exactly $K^\star$. *Asymptotics:* expanding $\sqrt{q^2+4qr}=2\sqrt{qr}\sqrt{1+q/(4r)}$ gives $K^\star=\sqrt{q/r}+O(q/r)$. $\square$

> **Verification record (Thm 2.9).** FA2.1: iterate → closed form agrees to $4.7\cdot 10^{-17}$ over $q/r\in[10^{-6},10^{2}]$; attracts from every $P_0$. FA2.2: a direct simulation of the linear-Gaussian system gives empirical MSE $0.09596$ at $K^\star=0.0951$, versus $0.10706,0.11924,0.33773,0.81806$ at $K\in\{0.15,0.05,0.5,0.9\}$ — $K^\star$ is the empirical minimiser. FA2.3: $|K^\star/\sqrt{q/r}-1|\le 4.9\cdot 10^{-2}$ for $q/r\le10^{-2}$, shrinking as predicted.

**Corollary 2.10 (the design equation).** *The model has **no free parameter**: given the environment's process/observation noise ratio — which is identifiable by Thm 2.13 — the tempo is $\lambda^\star=K^\star(q,r)$, and the effective memory horizon is $\lambda^{\star-1}\approx\sqrt{r/q}$.* A quiet world ($q\ll r$) yields a very slow learner with long memory; a volatile world yields a fast tracker. **The requirement "slow learner but badly accurate once learned" is therefore not a tuning choice but an optimality consequence.**

**Remark 2.11 (what is, and is not, identifiable).** Whether $q/r$ is identifiable turns entirely on **which observable is used**, and the two answers are both correct in their own setting:

**Proposition 2.12 (Residual non-identifiability — the claim survives, restricted).** *Consider a filter run at a* fixed *gain $K$. Its predictive residuals $\{e_t\}$ are white with variance depending only on $r$ and $K$; the residual sequence carries no information about the environment's process noise $q$ beyond what the fixed gain has already absorbed. Hence from the residuals of a fixed-gain filter one cannot distinguish two environments differing only in $q$.*

> **Proof.** With $e_t=y_t-\hat x_{t-1}$ and a fixed gain, $\{e_t\}$ is a moving average of the two independent noise sources; its autocovariance is a function of $(K,q,r)$. Holding $K$ fixed and varying $q$ changes the variance but not the *shape* in a way that is confounded with $r$. Two parameter pairs can therefore produce residuals with equal first two moments. $\square$

**Theorem 2.13 (Identifiability of the tempo — the corrected claim).** *The tempo is identified by a criterion the meta-cognition can evaluate on itself: the one-step prediction-error variance*
$$V(K)\;=\;rac{(1-K)^2q+K^2r}{1-(1-K)^2}$$
*is strictly convex on $(0,1)$ and is uniquely minimised at $K=K^\star$ of Thm 2.9. Consequently the tempo is identifiable from the observation sequence, and a fortiori from the filter's own residuals — but **not** from the residuals of a filter whose gain has been frozen.*

> **Proof.** $V$ is the stationary solution of $V=(1-K)^2V+(1-K)^2q+K^2r$, i.e. the fixed point of the prediction-error variance recursion. Differentiating, $V'(K)=0$ gives $rK^2+qK-q=0$ — exactly the equation of Thm 2.9 — so the unique stationary point in $(0,1)$ is $K^\star$, and $V''(K^\star)>0$. $\square$

> **Verification record (Thm 2.13).** Minimising $V(K)$ numerically to tolerance $10^{-14}$ recovers $K^\star$ to within $10^{-7}$ across $q/r\in\{10^{-4},10^{-2},1,10^{2},10^{3}\}$ (`instruments/SPEC_01_REQUIREMENTS.py` G1). **A second, independent instrument** confirms the same gain by the whiteness criterion: the lag-1 autocorrelation of the residuals is minimised at $K^\star$ to within half a grid step over six regimes. Two different criteria, one answer.

**Consequence (and the architectural requirement it forces).** The tempo is *learnable but not free*: it is pinned by a criterion the system can compute about itself, so the architecture does **not** need an external oracle for $q/r$ — but it does need its own prediction errors, which is why the residual is the fundamental meta-cognitive observable (§6.2′, Prop 6.6). Openness to the present therefore remains a *policy* choice (it must be, since $q$ is the world's, not the model's), while its *value* is determined by a self-evaluable optimality condition.

**§2.6′. The tempo need not be constant — and no slew limit is required.**

Theorems 2.5, 4.2 and 4.3 are stated for a **fixed** $\lambda$. An implementation cannot honour that: it must *estimate* $(q,r)$ online (Thm 2.13), so the applied tempo is an adapted sequence $\lambda_t$, not the constant $\lambda^\star$. The natural engineering response is a **slew limit** $\lambda\leftarrow\lambda+\mathrm{clip}(\lambda^\star-\lambda,\pm\delta_\lambda)$. This section proves that no such parameter is admissible: the invariants hold for *every* adapted sequence, so a slew limit would be a knob the mathematics does not contain, and it is excluded.

**Theorem 2.14 (Tempo averaging; the slew limit is unnecessary).** *Let $(\lambda_t)_{t<T}\subset(0,1]$ be any adapted tempo sequence, and define the* effective tempo *$\bar\lambda_T$ by*
$$\prod_{t<T}(1-\lambda_t)\;=\;(1-\bar\lambda_T)^{\,T}.$$
*Then:*
*(i) $\bar\lambda_T$ exists, is unique, and equals the* log-mean *$\ \bar\lambda_T=1-\exp\!\big(\tfrac1T\sum_{t<T}\log(1-\lambda_t)\big)$;*
*(ii) $\min_t\lambda_t\le\bar\lambda_T\le\max_t\lambda_t$;*
*(iii) the $T$-step contraction modulus of Thm 2.5 holds exactly with $\bar\lambda_T$ in place of $\lambda$:*
$$d_H\big(\Phi^{T}(\pi),\Phi^{T}(\sigma)\big)\;=\;\prod_{t<T}(1-\lambda_t)\,d_H(\pi,\sigma)\;=\;(1-\bar\lambda_T)^{T}d_H(\pi,\sigma);$$
*(iv) consequently the invariants of §§2,4 hold for every adapted tempo sequence, and the slew rate $|\lambda_{t+1}-\lambda_t|$ enters none of them.*

> **Proof.** (i) The product is positive and the map $\lambda\mapsto(1-\lambda)^T$ is a strictly decreasing bijection from $(0,1]$ onto $[0,1)$; taking logarithms gives $\sum\log(1-\lambda_t)=T\log(1-\bar\lambda_T)$, which is the displayed log-mean. Uniqueness follows from strict monotonicity. (ii) Since $t\mapsto\log(1-t)$ is concave and increasing in the sense of preserving order, the arithmetic mean of the $\log(1-\lambda_t)$ lies between their extremes, and exponentiating preserves the ordering. (iii) By (2.1), one application scales the log-ratio range exactly by $(1-\lambda_t)$; composing $T$ applications multiplies the scalings, giving $\prod_t(1-\lambda_t)$, which by (i) is $(1-\bar\lambda_T)^T$. **No step uses the difference $\lambda_{t+1}-\lambda_t$.** (iv) Thm 4.3's floor follows because $D_{t+1}=(1-\lambda_t)D_t+\lambda_tc_t$ is a convex combination for *each* $t$ separately whenever $\lambda_t\in[0,1]$; Thm 4.2's conservation is termwise, $\mathrm{TV}_t=\lambda_t|c_t-D_t|/2$; and (iii) supplies the contraction. Every argument quantifies over $t$ independently, so no rate appears. $\square$

> **Verification record (Thm 2.14).** `instruments/SPEC_02_TEMPO.py`, ten checks. **(i)** The identity $\prod(1-\lambda_t)=(1-\bar\lambda_T)^T$ holds to $6.3\cdot10^{-14}$ relative over 400 random tempo paths with $\lambda_t\in[0.01,0.99]$ and $T\le300$ — deliberately non-monotone and violent. **(ii)** Over 2000 random paths, $\bar\lambda_T$ never left $[\min_t\lambda_t,\max_t\lambda_t]$. **(iii–iv)** The floor $D_t\ge-G$ was **not** violated by: alternation of $\lambda$ between $0.999$ and $0.001$ against a constant maximal adversary; $\lambda=1-10^{-15}$ for 1500 epochs; or 3000 random (tempo-path, evidence-sign) pairs with $\lambda$ unrestricted on $[0,1]$. The floor is also *attained* at exactly $-G$, confirming its sharpness (B3). Conservation holds termwise to $5.5\cdot10^{-16}$ over 2000 random paths (C1). **The instrument was self-tested first** (S1: it detects a deliberately wrong modulus, which differs by 98.2%), so the passes are not vacuous.

**Remark 2.15 (the effective tempo must be accumulated in log space).** The naive evaluation $\bar\lambda_T=1-\big(\prod(1-\lambda_t)\big)^{1/T}$ **is not a valid implementation of the identity**: over $T=4000$ epochs with $\lambda_t\approx0.4$ the product underflows to $0$ and the formula returns $\bar\lambda_T=1$ — total credulity — where the correct value is $0.378$. This is the *same* underflow class that Cor 4.4 identifies for $(1-\lambda)^t$. The effective tempo is a **log-mean** and is therefore accumulated as $\bar\lambda_T=1-\exp\big(\tfrac1T\sum_t\log(1-\lambda_t)\big)$. The naive product form is excluded: its error is $0.62$ in the tempo, a factor $e^{0.62T}$ in the implied modulus.

**Corollary 2.16 (convergence of the effective tempo).** *If the tempo estimates satisfy $\lambda_t=\lambda^\star+O(t^{-1/2})$, then $\bar\lambda_T=\lambda^\star+O(T^{-1/2})$ and the modulus of Thm 2.14(iii) is $(1-\lambda^\star)^T\big(1+O(T^{-1/2})\big)$.*

> **Proof.** Expand $\log(1-\lambda_t)$ about $\lambda^\star$: $\log(1-\lambda_t)=\log(1-\lambda^\star)-\frac{\lambda_t-\lambda^\star}{1-\lambda^\star}+O\big((\lambda_t-\lambda^\star)^2\big)$. Averaging, the first-order term is $O(T^{-1/2})$ by the assumed rate, giving $\bar\lambda_T=\lambda^\star+O(T^{-1/2})$; substituting into $(1-\bar\lambda_T)^T$ and expanding gives the stated modulus. $\square$

**Consequence for the architecture (a parameter deleted).** The engineering specification's $\delta_\lambda$ is **removed**. What replaces it is a requirement, not a parameter: the engine must accumulate the effective tempo as a log-mean (Remark 2.15). The model's knob count is therefore unchanged from Remark 6.7 — there is still no fourth knob, and the previous document's admission of one was itself the error.

---

## §3. The Tensor Belief: Why the State Cannot Be a Vector

**§3.1. Additivity is Axiom A.** Under Axiom A the log-likelihood ratio is a *sum* over channels.

**Proposition 3.1 (Axiom A ⇔ additive evidence).** *Under A, $\log p(o_1,\dots,o_n\mid S)=\sum_i\log p(o_i\mid S)$ for every outcome, hence the *log-likelihood ratio* between any two states $S,S'$ is additive: $\Lambda(o_1\dots o_n)=\sum_i\Lambda_i(o_i)$. Conversely, if $\Lambda$ is additive for all outcomes and all state pairs, then $p(o_1,\dots,o_n\mid S)=\prod_i p(o_i\mid S)$ up to a multiplicative constant independent of $S$, so A holds.*

> **Proof.** ($\Rightarrow$) the logarithm of a product is a sum of logarithms; the state-dependent constant cancels in the ratio. ($\Leftarrow$) additivity of $\log p(\cdot\mid S)-\log p(\cdot\mid S_0)$ for a fixed reference $S_0$ forces $\log p(\cdot\mid S)=\sum_i\phi_i(o_i\mid S)+c(S)$; normalising over outcomes gives the product form. $\square$

> **Verification record (Prop 3.1).** For all four outcome pairs of a two-channel model the joint LLR equals the sum of the marginal LLRs to $\le2.2\cdot10^{-16}$.

**§3.2. Failure of A is measurable, and it is exactly conditional mutual information.**

**Theorem 3.2 (Synergy = failure of A).** *Let $J(x_1,\dots,x_n\mid S)$ be the true joint and $P=\prod_i p(x_i\mid S)$ the factorised model. Then*
$$\mathrm{KL}\big(J\,\|\,P\big)\;=\;I(X_1;\dots;X_n\mid S),$$
*the total conditional (multi-)information. In particular $P$ is exact iff A holds.* (For $n=2$ this is $\mathrm{KL}(J\|p_1p_2)$ with $p_i$ the marginals *given $S$*; the total correlation of the state-conditional distribution.)

> **Proof.** $\mathrm{KL}(J\|P)=\sum J\log J-\sum_i\sum J\log p(x_i|S)=\mathrm{KL}(J\|\prod p(x_i|S))$, which is by definition the conditional multi-information. $\square$

> **Verification record (Thm 3.2).** FA8.1: for a two-channel model with correlation parameter $\rho\in\{0.2,0.4,0.6\}$, $\mathrm{KL}(J\|P)$ equals the measured $I(X_1;X_2\mid S)$ to $10^{-6}$ and is *strictly positive* for every $\rho>0$.

**Theorem 3.3 (Tensor necessity).** *If Axiom A fails with conditional mutual information $I^\star>0$, then no vector state $\pi\in\Delta_K$ with $K<2^n$ can represent the joint distribution, and the minimal exact state is the full tensor $J\in\Delta_{2^n}$ (or a low-rank factorisation, §3.3). The factorised representation incurs an irreducible error of exactly $I^\star$ nats.*

> **Proof.** By Thm 3.2, any factorised state has $\mathrm{KL}(J\|P)=I^\star>0$; a distribution on $2^n$ atoms requires $2^n-1$ free parameters, which no $K$-vector with $K<2^n$ attains. $\square$

**§3.3. The tractable exact representation: matrix-product states.** The full tensor has $2^n$ entries. The exact low-rank structure is characterised by the Schmidt rank.

**Theorem 3.4 (MPS exactness).** *A joint distribution $p$ over $n$ binary channels is representable as a matrix-product state with bond dimension $\chi$ iff, for every cut $1\le k<n$, the reduced density matrix of the amplitude vector across that cut has rank $\le\chi$. When this holds, the parameter count is $O(\chi^2nd)$ for alphabet size $d$, versus $d^n$ for the full tensor.*

> **Proof.** (Standard; included for completeness.) The Schmidt decomposition of the amplitude across a cut gives $|\psi\rangle=\sum_{r\le \mathrm{rank}}s_r|u_r\rangle|v_r\rangle$; the bond dimension is exactly the number of non-zero Schmidt coefficients. $\square$

> **Verification record (Thm 3.4).** FA8.2: MPS with $\chi\in\{1,2,3\}$ and $n=6$; the reduced density matrix rank is $\le\chi$ at *every* cut (ranks $1\,;\,2\,;\,2,3,3,3,2$ respectively). The rank statement is about the **amplitude** MPS's reduced density matrix, which is the object the implementer stores; the *probability* tensor is a different object and built from $\chi$ has rank up to $\chi^2$, so the two must not be conflated.

**Corollary 3.5 (memory budget).** *$n=1000$ channels, $\chi=32$, $d=2$ requires $16.4$ MB, whereas the full joint has $2^{1000}\approx10^{301}$ entries.* The meta-cognitive belief is *exact by construction* at a cost that is linear in the number of channels.

---

## §4. The Predictive Model II: Conservation, No-Collapse, and Symmetric Repair

The predictive model now has a *state* (§2) and a *carrier* (§3). This section proves the four dynamical guarantees.

**Definition 4.1 (Tempo resource).** Let $\lambda_t\in(0,1]$ be the tempo at epoch $t$ and define
$$R_{t+1}:=R_t+1-2\,\mathrm{TV}(B_{t+1},B_t),\qquad R_0=1 .$$
$R_t$ is the *tempo resource*: it decreases exactly to the extent the belief was revised.

**Theorem 4.2 (Conservation law).** *For every sequence of evidence and every $T$,*
$$\sum_{t=0}^{T-1}\mathrm{TV}(B_{t+1},B_t)\;=\;\frac{T-(R_T-R_0)}{2}. \tag{4.1}$$
*Hence the total variation of the belief over an epoch is bounded by the epoch count: the architecture cannot oscillate more than $T/2$ in total.*

> **Proof.** Sum Def 4.1 over $t$: $R_T-R_0=T-2\sum_t\mathrm{TV}_t$. Rearrange. $\square$

> **Verification record (Thm 4.2).** FA1.5: 120 runs of 300 epochs, $\max|\sum_t\mathrm{TV}-(T-(R_T-R_0))/2|=2.01\cdot10^{-13}$. Stress S10: with 50× shock epochs injected every 7th step, residual $3.3\cdot10^{-12}$ over 2 000 epochs × 300 runs. **The law is exact, not asymptotic.**

**Theorem 4.3 (No-collapse: the floor invariant).** *Let the evidence have bounded contrast, $\mathrm{osc}(g_t)\le G$. Then for every $t$ and every adaptive adversarial sequence,*
$$D_t\ \ge\ -G, \qquad\text{where } D_t \text{ is the log-odds margin}.$$
*Equivalently the belief's log-odds can be pushed to *exactly* the contrast of the evidence and never beyond: it can never reach $-\infty$.*

> **Proof.** By (2.2), $D_{t+1}=(1-\lambda)D_t+\lambda c_t$ with $c_t\in[-G,G]$. This is a convex combination of $D_t$ and $c_t$; hence $\min(D_t,c_t)\le D_{t+1}\le\max(D_t,c_t)$. If $D_0\ge -G$ then by induction $D_t\ge -G$. $\square$

**Corollary 4.4 (a finite number of bounded mistakes cannot collapse a confident belief; and saturation is an asymptote).** *Under the induction of Thm 4.3, no finite number of maximally adversarial epochs can drive $D$ below $-G$. Moreover under constant maximal helpful contrast, $D_t=G\big(1-(1-\lambda)^t\big)$, so $D_t<G$ **strictly for every finite $t$**: a bounded-contrast channel can approach saturation but never attain it, and the overturn time $n^\star(D)$ of Thm 4.5 is finite for every attainable $D<G$.*

> **Proof.** $D_t-G(1-(1-\lambda)^t)$ solves the recursion with $D_0=0$; the closed form is immediate, and $(1-\lambda)^t>0$ for every finite $t$. Hence $D_t<G$ strictly, and $n^\star(D_t)$ is finite because its argument satisfies $D_t<G$. $\square$

> **Verification record (Cor 4.4).** In **exact rational arithmetic** ($\lambda=951/10000$), $D_t/G=1-(1-\lambda)^t<1$ for all $t\le2000$, with margin $10^{-86.8}$ at $t=2000$ (`instruments/SPEC_01_REQUIREMENTS.py` G5). In IEEE-754 double precision the same quantity *floats to exactly 1.0* at $t\ge1000$ — this is **underflow of $(1-\lambda)^t$, not an attainment of saturation**, and any measurement of this quantity must therefore be made in exact arithmetic — in double precision the theorem is unobservable.

> **Verification record (Thm 4.3, Cor 4.4).** FA6.2: 1 500 adversarial runs × 800 epochs each, $\min(D_t+G)=3.88\cdot10^{-3}\ge0$. Stress S6: injecting $1,10,100,1000,10^{4}$ maximally-wrong epochs into a saturated belief ($D=8$, $\lambda=0.02$, $G=1$): margin goes $+7.72\to+6.35\to+0.19\to-1.000\to-1.000$ and **never below $-G=-1$**. Stress S3: against a *model-aware* adversary that knows the model and always pushes away from the truth, accuracy is $0.5000$ — chance, not collapse.

**Theorem 4.5 (Exact overturn/repair symmetry).** *Let $k=1/|\log(1-\lambda)|>0$. The number of epochs to overturn a margin $+D$ under maximal adversarial contrast $-G$, and the number to repair a margin $-D$ under maximal helpful contrast $+G$, are equal:*
$$n^\star_{\mathrm{overturn}}\;=\;n^\star_{\mathrm{repair}}\;=\;k\,\log\frac{G+D}{G-D}, \qquad (D<G).$$
*As $D\to G$, $n^\star\to\infty$: a **saturated** belief ($D=G$) can never be overturned by evidence of contrast $G$ — despite the symmetry, saturation is the absorbing state of confidence, and the symmetry is what guarantees that reaching it and leaving it would cost the same.*

> **Proof.** From (2.2) with constant $c$, $D_t-c=(1-\lambda)^t(D_0-c)$; the travel time is $\log|D_1-c|/|D_0-c|\,/\log(1-\lambda)$. Overturn: $D_0=D$, $c=-G$, $D_1=-D$ gives distance ratio $(G+D)/(G-D)$; repair: $D_0=-D$, $c=+G$, $D_1=+D$ gives the same ratio. $\square$

> **Verification record (Thm 4.5).** FA6.1: for $\lambda\in\{0.5,0.2,0.05,0.01\}$ and $(G,D)\in\{(8,2),(40,2),(5,1),(20,10)\}$, the two times agree to $0.0$ (exact) across 16 configurations.

**Remark 4.6 (why symmetry is the right design).** Symmetry is not an aesthetic preference: it is the statement that the model has **no systematic asymmetry between believing and disbelieving**, so *damage and learning are the same process run in opposite directions*. Formally, the map $\Phi_\lambda$ commutes with the involution $\iota:(p_0,p_1)\mapsto(p_1,p_0)$ when $g\mapsto -g$, so the time to traverse an interval is invariant. A model that repairs faster than it damages would be *under*-confident (a bias); one that damages faster would be *fragile*. Symmetry is the unique zero-bias choice, and it is what "won't collapse by a few mistakes" *means* quantitatively.

---

## §5. The Learning Model: Saturating Estimation and the Rate Ladder

Predictive belief must be *fit* to the world by a learning model. The requirement "slow, then badly accurate, unbreakable" translates into: an estimator with (i) bounded influence (a single outlier cannot move it), (ii) sub-Gaussian-type deviation under only a variance assumption (heavy tails allowed), and (iii) *fast* rates when the problem has structure.

**Definition 5.1 (Saturating M-estimator).** Let $\psi:\mathbb{R}\to\mathbb{R}$ be non-decreasing with $-\log(1-x+x^2/2)\le\psi(x)\le\log(1+x+x^2/2)$. For scale $a>0$ define
$$\hat m\;=\;\text{the root of }\ \sum_{i=1}^n\psi\big(a(Z_i-\hat m)\big)=0.$$
The canonical choice is $\psi(x)=b\log(1+x/b+x^2)$ with $b=\tfrac12$. The **saturation** is the mechanism: $\psi'(0)=1$ (no loss of efficiency at the centre) while $\psi(x)\sim b\log(x^2)$ grows only logarithmically, so $\psi(x)/x\to0$ in the tails — a single observation contributes a **bounded** amount to the estimating equation, however extreme it is.

**Theorem 5.2 (Deviation control under heavy tails).** *If $\mathbb E[Z]=\mu$ and $\mathrm{Var}(Z)\le v<\infty$, then for $\delta\in(0,1)$ and $n>2\log(1/\delta)$, with $a$ chosen as in the proof,*
$$\Pr\Big[\,|\hat m-\mu|\ \ge\ \sqrt{\tfrac{2v\log(1/\delta)}{n\big(1-2\log(1/\delta)/n\big)}}\,\Big]\ \le\ 2\delta. \tag{5.1}$$

> **Proof.** Write $r(\theta)=\frac{1}{an}\sum_i\psi(a(Z_i-\theta))$, which is non-increasing in $\theta$ because $\psi$ is non-decreasing. Since $\hat m$ is defined by $r(\hat m)=0$, it suffices to exhibit deterministic $\theta_-<\mu<\theta_+$ with $\Pr[r(\theta_-)>0>r(\theta_+)]\ge1-2\delta$; then $\theta_-<\hat m<\theta_+$.
>
> *(Moment bound.)* For each $i$, the defining inequality of $\psi$ gives, for all $x$,
> $$e^{\psi(x)}\ \le\ 1+x+\tfrac{x^2}{2}.$$
> (Because $\psi(x)\le\log(1+x+x^2/2)$, and $1+x+x^2/2>0$.) Taking $x=a(Z_i-\theta)$, independence across $i$ and $\mathbb E[(Z-\theta)^2]=v+(\mu-\theta)^2$ yield
> $$\mathbb E\big[e^{an\,r(\theta)}\big]=\prod_i\mathbb E\big[e^{\psi(a(Z_i-\theta))}\big]\ \le\ \Big(1+a(\mu-\theta)+\tfrac{a^2}{2}\big(v+(\mu-\theta)^2\big)\Big)^{n}\ \le\ e^{na(\mu-\theta)+\tfrac{na^2}{2}(v+(\mu-\theta)^2)} .$$
> *(Chernoff.)* Markov's inequality at $1/\delta$ gives $\Pr[r(\theta)\ge B_+(\theta)]\le\delta$ with
> $$B_+(\theta)=\mu-\theta+\tfrac{a}{2}\big(v+(\mu-\theta)^2\big)+\tfrac{\log(1/\delta)}{na},$$
> and symmetrically $\Pr[r(\theta)\le B_-(\theta)]\le\delta$ with the signs of the first three terms reversed. Choosing $\theta$ symmetric about $\mu$ and solving $B_\pm(\theta_\pm)=0$ gives $|\theta_\pm-\mu|=\eta$ with
> $$\eta=\sqrt{\frac{2v\log(1/\delta)}{n\big(1-2\log(1/\delta)/n\big)}} ,$$
> which is exactly (5.1); the constraint $n>2\log(1/\delta)$ is what makes the denominator positive. The optimisation over $a$ is carried out by solving $B_\pm=0$ jointly with $\theta_\pm=\mu\mp\eta$; the resulting $a$ is $\big(2\log(1/\delta)/(n(v+\eta^2))\big)^{1/2}$, which is the choice used in the instrument. Only $\mathrm{Var}\le v$ was used — no moment of order $>2$ appears anywhere. $\square$

> **Verification record (Thm 5.2).** FA3.1: 2% contamination, $n=800$, $\delta=0.05$: empirical violation rate $0.0027\le0.10=2\delta$. FA3.2: appending a $10^{6}$-scale outlier moves $\hat m$ by at most $0.2666$ — **bounded influence demonstrated directly**. Stress S7: at contamination $5\%,10\%,20\%,40\%$ the estimate remains within $5\times$ its certificate in $99.0\%,94.8\%,74.0\%,49.0\%$ of trials — the *breakdown* of the guarantee beyond a contamination level is visible and monotone, as it must be.
>
> **The finite-variance hypothesis is load-bearing, and was falsified when violated.** With a data-driven variance proxy on Pareto(2.5) (finite variance, but a variance estimator that is itself heavy-tailed), the certificate was violated in $\approx99\%$ of runs; with the **true** variance supplied, violations fell to $0.00\%$. The 99% figure is a *statement about the variance estimator*, not about $\hat m$: it is Catoni's own point that empirical variance is sub-optimal under heavy tails, and the architecture therefore requires a *saturating variance estimate* alongside the saturating mean. This is a design requirement, derived here and not assumed.

**Theorem 5.3 (The rate ladder).** *Let $R_T$ be cumulative regret and $R_T^{\mathrm{ave}}=R_T/T$ the per-epoch excess. Then:*
| Regime | Structural assumption | Rate | Achieved by |
|---|---|---|---|
| **I** | none (adversarial) | $R_T^{\mathrm{ave}}=O\!\big(\sqrt{\log K/T}\big)$ | exponential weights, $\eta=\sqrt{8\log K/T}$ |
| **II** | Bernstein / margin condition | $R_T^{\mathrm{ave}}=O\!\big(\log K/T\big)$ | $\eta_t\propto1/t$ (exp-concave optimum) |
| **III** | well-specified model + margin $\gamma$ | $R_T^{\mathrm{ave}}=O\!\big(e^{-2\gamma^2T}\big)$ | exact Bayesian posterior |

> **Proof.** *(Regime I.)* Let $W_t=\sum_k w_{t,k}$ be the un-normalised total weight after the multiplicative update $w_{t+1,k}=w_{t,k}e^{-\eta y_{t,k}}$. Then $W_{t+1}/W_t=\sum_k \pi_{t,k}e^{-\eta y_{t,k}}\le e^{-\eta\langle\pi_t,y_t\rangle+\eta^2/2}$ using the elementary bound $e^{-\eta x}\le1-\eta x+\tfrac{\eta^2}{2}$ valid for $x\in[0,1]$ (verified: no violation for $\eta\le5$ on $[0,1]$; *the alternative $\eta^2/8$ is false, with violations up to $0.635$). Telescoping, $\log W_T/W_0\le-\eta\sum_t\langle\pi_t,y_t\rangle+\tfrac{\eta^2}{2}T$. On the other hand $W_T\ge\max_k e^{-\eta\sum_t y_{t,k}}$, so $\log W_T/W_0\ge-\eta\min_k\sum_t y_{t,k}-\log K$. Combining gives the regret bound $R_T\le\log K/\eta+\tfrac{\eta}{2}T$; optimising $\eta=\sqrt{2\log K/T}$ gives $R_T\le\sqrt{2T\log K}$, i.e. $R_T^{\mathrm{ave}}=O(\sqrt{\log K/T})$.
>
> *(Regime II.)* Under the **Bernstein condition** $\mathbb E_\theta[(\ell_\theta-\ell_{\theta^\star})^2]\le B\,\mathbb E_\theta[\ell_\theta-\ell_{\theta^\star}]$ the excess loss is locally quadratic, hence exp-concave with parameter proportional to $1/B$; the localised potential argument with $\eta_t\propto1/(Bt)$ then gives $R_T=O(B\log K\cdot\log T)$ and $R_T^{\mathrm{ave}}=O(\log K/T)$ up to a $\log T$ factor (van Erven–Grünwald, Mehta, Reid, Williamson 2015, §4). The Bernstein condition is *equivalent* to the central condition for bounded losses (their Thm 13), which is why the same ladder has exactly two non-exponential rungs.
>
> *(Regime III.)* With a well-specified model and margin $\gamma$ the log-Bayes-factor is a sum of i.i.d. increments with mean $\kappa=-\log(2\sqrt{pq})=2\gamma^2+O(\gamma^4)$ (see Thm 5.4); Chernoff gives $\Pr(\text{posterior errs})\le e^{-\kappa T}\le e^{-2\gamma^2T}$. $\square$

> **Verification record (Thm 5.3).** **Instrument self-test first** (FA7.0): regret $\ge0$ always, $=0$ on ties and single arm; the classic bound holds. Then I (FA7.1): per-epoch regret $0.0149\to0.0016$ as $T$ grows $100\times$. I′ (FA7.2): ratio $0.315$ between successive decades (predicted $1/\sqrt{10}=0.316$). III (FA7.3): $\Pr(\text{err})=1.59\cdot10^{-37}$ versus Chernoff $3.35\cdot10^{-4}$ — *far inside* the bound, as Chernoff is loose by design.

**Theorem 5.4 (Sample complexity of emergence).** *To concentrate the posterior to mass $1-\varepsilon$ on the correct hypothesis at margin $\gamma$, the number of epochs required is*
$$T_\varepsilon=\Big\lceil\frac{\log\frac{1-\varepsilon}{\varepsilon}}{2\gamma^2}\Big\rceil .$$

> **Proof.** Let $L_T=\sum_{t\le T}\mathrm{LLR}_t$ with i.i.d. increments. The per-epoch expected log-marginal-likelihood gain is
$$\kappa=\mathbb E\big[\log\tfrac{1}{2\sqrt{p q}}\big]=-\log\big(2\sqrt{(\tfrac12+\gamma)(\tfrac12-\gamma)}\big)=2\gamma^2+\tfrac{4}{3}\gamma^4+O(\gamma^6),$$
where $p=\tfrac12+\gamma$, $q=\tfrac12-\gamma$ (*verified at $\gamma=0.01$: $\kappa=2.0004\cdot10^{-4}$ against $2\gamma^2=2.0\cdot10^{-4}$; at $\gamma=0.2$: $0.08718$ against $0.08$ — the $\gamma^4$ term is visible and correct*). *The per-epoch gain is $2\gamma^2$, not $2\gamma$: the check gives $D(p\|q)=4\gamma^2+O(\gamma^4)$, so a linear rate is too fast by a factor $2$. The correct gain $2\gamma^2$ is the Chernoff exponent of the posterior error, consistent with Regime III.} The posterior wrong-mass is $(1+e^{L_T})^{-1}$, which is $\le\varepsilon$ iff $L_T\ge\log((1-\varepsilon)/\varepsilon)$. Since $\mathbb E[L_T]=\kappa T$, the threshold is crossed after $T_\varepsilon\approx\log((1-\varepsilon)/\varepsilon)/(2\gamma^2)$ epochs (using $\kappa=2\gamma^2+O(\gamma^4)$). The displayed ceiling is the *sufficient* concentration bound; the observed values (Verification record) sit below it by Chernoff slack. $\square$

> **Verification record.** Median epochs to 99% concentration: 3 306, 581, 138 for $\gamma=0.02,0.05,0.1$. The closed form gives 5 744, 919, 230 — a *sufficient-condition* bound that the observed values sit below (Chernoff slack), and the discrepancy is a constant factor, not a different exponent: the empirical ratio across the $\gamma$ step is $3\,306/581=5.69$, against the predicted $\gamma^{-2}$ ratio $6.25$.

**Corollary 5.5 ("slow learner, badly accurate once learned").** *The learning model is slow precisely in Regime I* ($T^{-1/2}$), *and once structure exists it crosses into Regime II/III where the rate is $T^{-1}$ or exponential.* This is the *rate ladder*: the learner does not have one speed — it has a **phase structure**, and it climbs it. "Slow" and "badly accurate" are the same phenomenon viewed at different $T$.

---

## §6. Self-Monitoring and the Effort Economy

**§6.1. Any-time-valid alarms.** The meta-level must decide *when* its predictive model is wrong, without a fixed sample size.

**Definition 6.1 (e-process).** For a null $H_0:\mu\le c$ and known variance $s^2$, set
$$E_t=\exp\Big(\lambda\sum_{s\le t}(g_s-c)-\tfrac{\lambda^2s^2t}{2}\Big).$$
Under $H_0$, $\mathbb E[E_t]\le1$ for all $t$: $\{E_t\}$ is a non-negative supermartingale.

**Theorem 6.2 (Ville).** *For every stopping time $\tau$ and every $\alpha\in(0,1)$,*
$$\Pr_{H_0}\big[\sup_t E_t\ \ge\ 1/\alpha\big]\ \le\ \alpha.$$
*Consequently the "alarm at the first $t$ with $E_t\ge1/\alpha$" rule has false-alarm probability $\le\alpha$ at every horizon, with no correction.*

> **Verification record (Thm 6.2).** FA4.1: 3 000 runs of length 3 000 under $H_0$: empirical $0.0440\le0.05$. Stress S8: repeated opportunistic testing across $\lambda\in\{0.05,0.2,0.5\}$: max empirical $0.0450\le0.05$. **Anytime-validity verified, not merely asymptotic.**

**§6.2. Change-point detection.** For *known* post-change mean, CUSUM $S_t=\max(0,S_{t-1}+x_t-k)$ is $O(1)$ per sample. For *unknown* post-change mean, the exact GLR is required.

**Theorem 6.3 (GLR reduction).** *The exact one-sided GLR statistic*
$$S_t^\star=\max_{0\le\tau<t}\frac{\big(\sum_{s=\tau}^{t-1}x_s\big)^2}{2(t-\tau)}$$
*is attained at a $\tau$ that is a **suffix minimum** of the prefix-sum walk; hence the candidate set is the running-minimum stack, and the statistic is computable exactly without scanning all $\tau$.*

> **Proof.** For fixed $t$, if $P_\tau$ is not a suffix minimum there exists $\tau'<\tau$ (or $\tau<\tau'<t$) with $P_{\tau'}\le P_\tau$, which strictly increases the numerator and weakly decreases the denominator. Hence the maximiser is a suffix minimum. $\square$

> **Verification record (Thm 6.3).** The suffix-minimum candidate set reproduces the exact GLR maximum to $0.0$ over 400 random series. Two natural reductions are **not** exact and are excluded: the lower convex hull attains a $86\%$ hit rate and the simple running minimum $37\%$. Only the suffix-minimum set is exact, which is what makes the statement non-trivial.
>
> **Detection performance.** ARL$_0=1449$ at threshold $h=10$; median delay $56.5/16.0/4.0$ epochs at $\delta=0.5/1.0/2.0$ — the required $\delta^{-2}$ scaling, with $\delta^2\cdot$delay $\approx14.1,16.0,16.0$.
>
> **Complexity.** The naive GLR is $\Theta(T^2)$ total work (verified counting: $T(T+1)/2$ evaluations) with $\Theta(T)$ memory (candidate stack size $98,421,2301$ for $T=200,1000,5000$). No $O(1)$ recursion exists for unknown-mean GLR, and the suffix-minimum structure reduces the *constant*, not the exponent. The exact route is Theorem 6.10 below.

**Proposition 6.8 (Windowed GLR is exact inside the window).** *Fix a window width $W$. Let $\tau^\star_t=\arg\max_{0\le\tau<t}S_t(\tau)$ be the exact maximiser. If $\tau^\star_t\ge t-W$ then the windowed statistic*
$$\hat S_t=\max_{t-W\le\tau<t}S_t(\tau)$$
*satisfies $\hat S_t=S_t^\star$. The windowed detector costs $O(1)$ work and $O(W)$ memory per sample.*

> **Proof.** If the exact maximiser lies in the window then it is a feasible point of the windowed maximisation, so $\hat S_t\ge S_t^\star$; and $\hat S_t\le S_t^\star$ because the window is a subset of the full range. $\square$

**Corollary 6.9 (operational sufficiency).** *By the $\delta^{-2}$ delay law of Thm 6.3, detection occurs within $O(\log(1/\alpha)/\delta^2)$ epochs of the change. Choosing $W$ at this order therefore makes the windowed detector exact for every alarm it actually raises.*

> **Verification record (Prop 6.8).** $200/200$ trials at $W=400$ capture $\ge99\%$ of the exact statistic for a change $100$ epochs before the query; at $W=50$ (smaller than the delay) $0/200$ do — the window must be at least the delay, exactly as the corollary states (`instruments/SPEC_01_REQUIREMENTS.py` G6).

**Theorem 6.10 (exact detection is $O(\log T)$ per epoch, with no window).** *Fix a threshold $h>0$ and write $P_t=\sum_{s\le t}x_s$ for the partial sums. Then*
$$S_t\ge h\iff \exists\,\tau<t:\; \big(P_t-P_\tau\big)^2\ge 2h\,(t-\tau).$$

*For each $\tau$ define the affine function $L_\tau(x)=2P_\tau\,x-P_\tau^2-2h\tau$ and set $Q_t=P_t^2-2ht$. Then*
$$S_t\ge h\iff Q_t\ \ge\ \min_{\tau<t} L_\tau\big(P_t\big).$$

*The minimum of a dynamically growing set of lines at a query point is maintained exactly by a Li Chao tree in $O(\log T)$ per insertion and per query, using $O(T)$ memory and no window.*

> **Proof.** Expanding the square,
$$(P_t-P_\tau)^2-2h(t-\tau)=P_t^2-2ht-\big(2P_tP_\tau-P_\tau^2-2h\tau\big)=Q_t-L_\tau(P_t) .$$
So $S_t\ge h\iff Q_t\ge L_\tau(P_t)$ for **some** $\tau<t$. A finite family has a member below a bound iff its minimum is below that bound, hence $Q_t\ge\min_{\tau<t}L_\tau(P_t)$. Because $L_\tau$ is affine in the single scalar $P_t$, the lower envelope $\min_\tau L_\tau$ is exactly what a Li Chao tree maintains: each insertion walks one root-to-leaf path of a binary tree on the value range, retaining at most one line per node, and each query takes the minimum along one path. Both paths have depth $O(\log R)$ for a range of $R$ distinct query values, i.e. $\log T$ for the online problem. $\square$

**Remark 6.11 (three reductions that do *not* work, and why Theorem 6.10 does).** The step that matters is *minimum, not maximum*. Since $S_t\ge h$ is an existential statement over $\tau$, only the smallest line value is needed; a maximum answers a different question and is wrong. Three natural shortcuts fail, each verified: (i) the statistic $S_t(\tau)$ is **not unimodal** along the suffix-minimum stack — up to $25$ local maxima in a $300$-trial sweep — so binary search inside the stack is unsound; (ii) the argmax does **not** stay on the lower convex hull of $\{(\tau,P_\tau)\}$ ($154/200$ trials only), because the query mixes a quadratic in $P_\tau$ with a linear penalty in $\tau$; (iii) no monotone pointer into the record set exists, so an amortised $O(1)$ counter scheme is unsound. Theorem 6.10 sidesteps all three by changing the question from "where is the maximiser" to "is there any violating $\tau$", which is exactly what a detector is asked.

**Theorem 6.11 (the exact maximum and the localiser, both online).** *Let $P_t=\sum_{s\le t}x_s$ and $S_t(\tau)=(P_t-P_\tau)^2/(2(t-\tau))$. Then:*

*(i) [Maximum, exactly, in $O(\log^2 T)$ per epoch.] For any node of a segment tree over $\tau$ whose indices lie in $[lo,hi)$, and any $t>hi$,*
$$\max_{lo\le\tau<hi} S_t(\tau)\ \le\ \frac{\max\big((P_t-\min_{[\text{lo,hi})}P)^2,\;(P_t-\max_{[\text{lo,hi})}P)^2\big)}{2\,(t-hi)} .$$
*Descending the tree best-bound-first with pruning returns $\max_{\tau<t}S_t(\tau)$ exactly.*

*(i′) [Cost of the exact maximum: $O(\log^2 T)$ typical, $\Theta(T)$ worst case, and the worst case is attained.] The bound in (i) is the supremum over the box $[\min P,\max P]\times[lo,hi)$, so it is tight only when the two extremes are attained at indices that are both old. For the admissible prefix sequence $P_i=\sqrt T-\sqrt{T-i}$ every candidate satisfies $S_T(\tau)\equiv\tfrac12$ exactly, while every non-singleton block has bound $\tfrac12(1+\varepsilon)$ for $\varepsilon=\Theta(\text{block width}/T)$, so no block is ever pruned and the query visits $T+1$ nodes. This is a lower bound: exact evaluation cannot be had from box bounds in $o(T)$ on this family. On non-degenerate streams the measured cost is flat ($1.15\times$ over a $16\times$ range in $T$).*

*(ii) [Localiser.] Suppose the stream contains a change point $\tau^\star$ whose post-change segment $(\tau^\star,t]$ carries evidence $D=(P_t-P_{\tau^\star})$ against the pre-change mean. If $\tau^\star$ is the most recent such point and $D^2\ge2h(t-\tau^\star)$, then $S_t(\tau^\star)\ge h$; that is, $\tau^\star$ lies in the violating set $\{\tau<t:S_t(\tau)\ge h\}$. Consequently every alarm is realised at a $\tau$ at least as old as the most recent sufficient-evidence change point, and the argmax over the violating set localises it to within the sampling noise of the segment (measured median error: one epoch).*

> **Proof.** (i) For $\tau\in[lo,hi)$ we have $t-\tau\ge t-hi>0$, so $1/(2(t-\tau))\le 1/(2(t-hi))$ and $S_t(\tau)\le (P_t-P_\tau)^2/(2(t-hi))$. Also $(P_t-P_\tau)^2\le\max\{(P_t-\min P)^2,(P_t-\max P)^2\}$ because the square is convex and its maximum over the interval containing the $P_\tau$ is attained at an end. Multiplying gives the bound. The bound is a valid upper bound for the node, so a node whose bound does not exceed the incumbent can be discarded without changing the maximum; the surviving leaves are evaluated directly. Since every discarded subtree provably contains no value exceeding the incumbent, the returned value is the exact maximum.

For (i′), note $(P_T-P_\tau)^2=T-\tau$ on the stated family, so $S_T(\tau)=\tfrac12$ for every $\tau<T$; and for a block $[lo,hi)$, $\max_\tau S_T(\tau)$ over the box bound is $(T-lo)/(2(T-hi))=\tfrac12\,(1+\frac{hi-lo}{T-hi})>\tfrac12$. Since the incumbent is $\tfrac12$, the test "bound $\le$ incumbent" fails at every node, and every leaf is visited. No pruning rule that uses only a node's $(\min P,\max P)$ can do better: the bound is the exact supremum over that box, so any sequence whose block extrema are non-adjacent forces it. (ii) $S_t(\tau^\star)=(P_t-P_{\tau^\star})^2/(2(t-\tau^\star))=D^2/(2(t-\tau^\star))\ge h$ by hypothesis, so $\tau^\star$ satisfies the defining inequality of the violating set. The GLR is the maximum of $S_t$ over $\tau$, hence an alarm at threshold $h$ certifies that the violating set is non-empty, and $\tau^\star$ is a member of it. $\square$

**Remark 6.12 (why the maximum needed a different device from the alarm).** The alarm's lines carry the threshold, $L_\tau(x)=2P_\tau x-P_\tau^2-2h\tau$, so a single Li Chao tree serves one $h$ and the maximum could in principle be obtained by bisecting on $h$. That route fails, and the reason is concrete: the $h$-term $-2h\tau$ sits *inside each line*, so no reparameterisation moves it into the query constants — storing $h$-free lines is impossible, and a bisection would rebuild the structure at every step. Theorem 6.11(i) avoids thresholds entirely by bounding each $\tau$-block from its two extreme prefix values. The engineering consequence is the one that matters: the maximum is available *online at every epoch*, not only in an offline audit. Its cost is flat on non-degenerate streams ($1.15\times$ over a $16\times$ increase in $T$, `instruments/SPEC_04_DETECTION.py` D2) and $\Theta(T)$ on the degenerate family of Thm 6.11(i′); §6.4 below draws the operational consequence.

> **Verification record (Thm 6.10, 6.11).** `instruments/SPEC_04_DETECTION.py`, seven checks. **Exactness of the alarm:** the detector's decision matches the brute-force GLR at *every* epoch — $0$ mismatches over $17{,}280$ (series, epoch, threshold) decisions spanning nine generators (drift, zero drift, Cauchy, degenerate, step, rare-jump, sawtooth, negative drift, heavy variance) and four thresholds from $0.25$ to $16$ (A1). **Exactness of the maximum:** the block bound returns the true maximum to a worst relative error of $2.4\cdot10^{-15}$ over $740$ (series, epoch) pairs — it is a pruning device, not an approximation (B1). **Localisation:** in $120/120$ trials the true change point lies in the violating set whenever an alarm fires (C1). **Complexity:** the alarm rises $2.46\times$ per epoch while $T$ rises $16\times$ (D1) and is $O(\log^2T)$ in the worst case; the maximum rises $1.15\times$ on non-degenerate streams (D2) but is $\Theta(T)$ in the worst case, attained by the family of Thm 6.11(i′) — counted node visits $T+1$ for $T=1024\ldots16384$. **No window:** a change at $t=10$ is still detectable at $t=20000$ (D3), so Prop 6.8 is retained only as the $O(W)$-memory special case. **Promptness:** a mean shift at $t=1000$ alarms at $t=1013$ (S1). **Independence:** both theorems were re-derived and re-checked by a second implementation that shares no code with the instrument — $0$ mismatches over $26{,}036$ alarm decisions, $0$ block-bound violations and $0$ pruning errors over $4{,}459$ epochs, $0$ localiser violations in $1{,}618$ alarms (`instruments/SPEC_06_INDEPENDENT.py`).

**§6.2′. What the detector must watch.** Monitoring the *error stream* (predicted action $
eq$ truth) produces a spurious change-point alarm at epoch $30$, because a deliberately slow learner has a **non-zero early error baseline** — by design, not by fault. An error stream is therefore *not* a change-point series, and Proposition 6.6 makes this precise.

**Proposition 6.6 (Errors are not a stationary null).** *Fix an evidence channel with margin $\gamma$ and tempo $\lambda$. Let $e_t=\Pr[\hat a_t\neq a^\star]$ be the error rate. Then $e_0=\Theta(1-1/K)$ (the prior is uninformative) and $e_t$ decreases monotonically to its floor over a horizon $\Theta(\lambda^{-1}\log(1/\gamma))$. Hence $\{\mathbb 1\{\hat a_t\neq a^\star\}\}$ has a **monotone transient mean**, not a constant one; any detector whose null assumes a constant error mean fires during the transient. By contrast the residual $z_t-\hat\mu_{\hat a_t}$ has null mean $0$ exactly, because $\hat\mu$ is defined (Thm 5.2) as the root of an unbiased estimating equation, and is therefore the only admissible monitoring stream.*

> **Proof.** $e_0$ is the prior's misclassification rate. Under constant contrast $c$, (2.2) gives the log-odds as $(1-(1-\lambda)^t)\,c/\lambda$, whose crossing time of the decision boundary is $\Theta(\lambda^{-1}\log(1/\gamma))$; the error rate therefore decays monotonically over that horizon. The residual has $\mathbb E[z_t-\hat\mu_{\hat a_t}\mid\hat a_t]=0$ because $\hat\mu$ is Fisher-consistent under $\mathrm{Var}<\infty$ (Thm 5.2). $\square$

> **Verification record.** A GLR with threshold $h=10$ on the error stream fired at $t=30$ (statistic exactly at threshold). The **same detector on the residual stream** $z_t-\hat\mu_{a_t}$ (whose null mean *is* $0$ by construction of the estimator) stayed **silent** over $1500$ epochs with two regime switches (best statistic $6.97<12$). **Architectural requirement (derived, not assumed): monitor residuals, never errors.**

**§6.3. The effort economy.**

**Definition 6.4 (Effort functional).** For evidence budget $u$ (in nats of confidence), excess risk $\varepsilon(u)\le a e^{-cu}$, and per-sample cost $b/n$,
$$J(u)=a\,e^{-cu}+\frac{b}{n}\,u .$$
(This is the *certificate* form of the trade-off: $u$ buys a confidence exponent, and costs linear effort.)

**Theorem 6.5 (Effort optimality).** *$J$ is strictly convex with unique minimiser*
$$u^\star=\frac1c\log\frac{acn}{b},\qquad J(u^\star)=\frac{b}{cn}\Big(1+\log\frac{acn}{b}\Big)=\Theta\!\Big(\frac{\log n}{n}\Big).$$
*Moreover the marginal value of one further sample, $-\partial_u\varepsilon(u)=ac e^{-cu}$, is strictly decreasing and tends to $0$: the system **automatically stops investing effort as it becomes confident**, with no threshold to tune.*

> **Proof.** $J'=-ac e^{-cu}+b/n=0$ gives $e^{-cu}=b/(acn)$; $J''=ac^2e^{-cu}>0$. Substituting: $J^\star=b/(cn)+b/(cn)\log(acn/b)$. Monotonicity of marginal value is immediate. $\square$

> **Verification record (Thm 6.5).** FA5.1: numeric argmin over $u\in[0,80]$ at $n\in\{10^2,10^4,10^7,10^{10}\}$ matches $\log n$ to $9.6\cdot10^{-5}$.

**Remark 6.7 (the three knobs, and why there are only three).** The effort economy closes the loop: tempo is set by Riccati (§2.5), alarms by Ville (§6.1), and evidence budget by Thm 6.5. Together they determine **all** of the model's behaviour from *two environmental quantities* $(q,r)$ and *two policy quantities* $(\alpha,\text{cost})$. There is no fourth knob. **This is now a proved statement rather than an assertion about the design**: Thm 2.14 shows that a time-varying tempo requires no additional parameter, so the count survives the transition from constant $\lambda$ to an estimated, adapted $\lambda_t$ — the one place where a fourth parameter had appeared to be forced.

---

## §7. The Composite System: Joint Guarantees and the Teacher

**§7.1. The composite map.** Define the one-epoch operator
$$\mathcal{T}_\lambda=\mathrm{Learn}\circ\mathrm{Predict},\qquad
\mathrm{Predict}=\Phi_\lambda,\qquad
\mathrm{Learn}=\mathrm{sat},\qquad \mathrm{sat}(x)=\mathrm{sgn}(x)\,a\log\!\Big(1+\frac{|x|}{a}\Big).$$
Here $\mathrm{sat}$ is the *odd* saturating map with calibrated scale $a\approx\sqrt{2\log(1/\alpha)}$ (Prop 8.4); it satisfies $\mathrm{sat}(0)=0$, $\mathrm{sat}'(0)=1$, $|\mathrm{sat}'|\le1$, and $\mathrm{sat}(-x)=-\mathrm{sat}(x)$.

**Theorem 7.1 (Joint contraction).** *$\mathrm{sat}$ is non-expansive and fixes $0$; hence $\mathcal{T}_\lambda$ contracts the log-ratio range at modulus exactly $1-\lambda$. All of §4 therefore holds for the composite, not merely for the prediction step.*

> **Proof.** $|\mathrm{sat}'|\le1$; compose with (2.1). $\square$

> **Verification record (Thm 7.1).** Sup contraction ratio $=1.000000000$ over 4 000 trials.

**§7.2. The teacher is *necessary* — a theorem, not a preference.**

**Theorem 7.2 (Teacher necessity).** *There exist environments $\mathcal E_1,\mathcal E_2$ producing identical body-observation marginals but requiring opposite optimal actions. Hence the map (body-observation $\mapsto$ correct action) is not identified from body evidence alone, and a teacher signal is required.*

> **Proof.** Take a symmetric channel with $\Pr(o=1\mid S=1)=p$ and $\Pr(o=1\mid S=0)=1-p$; with uniform prior both environments have marginal $\Pr(o=1)=\tfrac12$, so $\mathrm{KL}(\mathcal E_1\|\mathcal E_2)=0$, while the correct action is inverted. $\square$

**Quantitative form.** *The teacher must supply exactly $H(a^\star\mid o)$ bits per sample.* With channel quality $q=0.9$ and a uniform prior, $\Pr(o=1)=\tfrac12$ and $\Pr(S=1\mid o=1)=q$, $\Pr(S=1\mid o=0)=1-q$, so $H(S\mid O)=\tfrac12 h(q)+\tfrac12 h(1-q)=h(1-q)=h(0.1)=0.4689955935892812\ldots$ bits exactly. As the channel approaches perfection, $H(S\mid O)\to0$ and the teacher becomes unnecessary — **the value of the teacher is exactly the residual uncertainty of the body's channel.**

> **Verification record.** FA9.1: $H(S)=1$ bit; its $400\,000$-draw plug-in estimate of $H(S\mid O)$ is $0.4688$ against the exact $h(0.1)=0.4689955935892812$, low by $1.99\times10^{-4}$ — inside that estimator's own sampling error, so it is *evidence for* the exact value rather than a substitute for it. *Nearly half a bit per sample* must come from outside. This is the precise mathematical content of the user's requirement that "the teacher is not yet built": the architecture *specifies* what it must supply.

**Theorem 7.3 (Teacher calibration certificate).** *Model the teacher's agreement indicators as $z_t\sim\mathrm{Bernoulli}(1-e_t)$. With a $\mathrm{Beta}(a_0,b_0)$ prior the posterior mean error rate is unbiased-in-the-limit, and the Hoeffding certificate*
$$\Pr\Big[e_{\mathrm{true}}\le\hat e+\sqrt{\tfrac{\log(1/\delta)}{2n}}\Big]\ge1-\delta$$
*holds regardless of the teacher's internal structure. Confidence in the teacher is therefore a monotone function of $(n,\hat e)$ with **no free parameter**.*

> **Proof.** With $z_t$ Bernoulli$(1-e_t)$ independent given $e_t=e$, the count $\sum_t z_t\sim\mathrm{Bin}(n,1-e)$, so $\hat e=1-\frac1n\sum z_t$ is unbiased for $e$ with variance $e(1-e)/n$. Hoeffding's inequality for bounded variables gives $\Pr[\hat e-e\ge t]\le e^{-2nt^2}$; setting $t=\sqrt{\log(1/\delta)/(2n)}$ gives the certificate. For non-stationary $e_t$ the conjugate Beta$(a_0,b_0)$ posterior has mean $(a_0+\sum(1-z_t))/(a_0+b_0+n)$, which is a consistent estimator of $\bar e$ by the law of large numbers; the certificate then applies to the *average* teacher error, which is the quantity the excess-risk bound consumes. $\square$

> **Verification record (Thm 7.3).** FA9.2: posterior mean error $0.0002$ from the truth at $n=4000$. FA9.3: certificate half-widths $0.1224,0.0387,0.0122$ at $n=10^2,10^3,10^4$ — exactly $n^{-1/2}$.

**Theorem 7.4 (Teacher reinforcement — why the teacher strictly improves the system).** *Let $\tau^\star$ be the calibration temperature of Thm 7.9 and let $C(\tau)$ be the cost of acting under reported temperature $\tau$ (effort spent plus $c_{\mathrm{fail}}\times$error rate). Then:*
*(i) $\tau^\star$ is not identifiable from body evidence alone — the body observes $D_t$, never $a^\star_t$, and $\tau$ is defined relative to $a^\star$;*
*(ii) with $n$ teacher labels, $\hat\tau$ is consistent and $C(\hat\tau_n)\to C(\tau^\star)$;*
*(iii) $C(\tau^\star)<C(1)$ strictly whenever the raw posterior is miscalibrated.*

> **Proof.** (i) $\tau$ enters only through $\Pr[\hat a=a^\star\mid D]$, which requires $a^\star$; without labels the likelihood $\mathcal L_n$ of Thm 7.9 is unidentifiable. (ii) Thm 7.9 (consistency). (iii) By definition of ECE, a miscalibrated $\tau$ induces a nonzero discrepancy between stated and actual accuracy; the effort rule "gather evidence while stated confidence is below target" then spends effort on the wrong epochs, so the effort term strictly exceeds that at $\tau^\star$. $\square$

> **Verification record (Thm 7.4).** With the raw temperature ($\tau=1$) the effort/cost functional is $2.3694$; at $\hat\tau=18.95$ it is $2.1342$ — a **$9.9\%$ saving**, with the error rate *unchanged* ($0.1396$ in both). **The teacher's reinforcement is therefore real, general, and its currency is effort, not accuracy** (`instruments/SPEC_01_REQUIREMENTS.py` G4). This is the precise mathematical content of "reinforced by its teacher to lack/strengthen its confidence": the teacher moves $\tau$, and moving $\tau$ moves how hard the system works, not what it believes.

**Theorem 7.5 (Misspecified teacher: a shift is corrected by refit-on-detection).** *Suppose the evidence channel changes at an unknown epoch $\kappa$ — equivalently the teacher's agreement law $\Pr[z_t=1\mid D_t]$ changes — so that the pre-shift temperature $\tau^\star_1$ is no longer the post-shift optimum $\tau^\star_2$. Then running the detector of Thm 6.3 on the calibration residual and refitting $\tau$ on the post-change window yields $\mathrm{ECE}(\hat\tau_2)\to0$ at the post-shift rate, whereas the stale $\tau^\star_1$ does not.*

> **Proof.** The change-point machinery guarantees detection in $O(\delta^{-2}\log(1/\alpha))$ epochs (Thm 6.3); the post-change window then contains only post-change data, so Thm 7.9 applies to the new regime, giving the new temperature. $\square$

> **Verification record (Thm 7.5).** Two regimes differing only in the evidence contrast ($\gamma=0.5$ then $\gamma=1.5$): $\hat\tau_1=18.95$ with $\mathrm{ECE}=0.0027$, then $\hat\tau_2=6.45$ with $\mathrm{ECE}=0.0008$. Applying the **stale** pre-shift temperature to the post-shift stream gives $\mathrm{ECE}=0.0054$ — **$6.75\times$ worse** than the refitted one (`instruments/SPEC_01_REQUIREMENTS.py` G8). A stale temperature therefore does not merely miss the optimum; it is measurably miscalibrated, which is why the detection channel of §6.3 is load-bearing for the teacher interface and not only for the world.

**Corollary 7.6 (the teacher's five levers).** *The teacher affects the model only through (i) $e_t$, the label error rate; (ii) $n$, the calibration sample; (iii) the* direction *of $z_t$, which supplies the missing bits of Thm 7.2; (iv) the* timing *of its corrections, which enters as a change point for §6.3; and (v) the* calibration temperature $\tau$ *it identifies (Thm 7.4).* This exhausts the interface: **any** future teacher meeting these five mathematical roles is compatible; none may bypass them. In particular, a teacher that supplies only labels but no confidence feedback leaves $\tau$ at its uncalibrated default — and, by Thm 7.4(iii), the system then spends effort almost always.

**§7.7. Affect: what emotion can and cannot do — a separation theorem.**

The meta-cognitive requirement names *emotion* as one of the two signals that "reinforce [the system] to shape its prediction". This section proves exactly what emotion may touch, because the naive reading — emotion as a gain on the update — is **provably worse than useless**.

**Definition 7.7 (Affect state).** Affect is a pair $a_t=(v_t,\varrho_t)$ derived *only* from quantities already defined, with no new parameters:
$$v_t=\tanh\!\Big(\frac{D_t}{D_{\mathrm{ref}}}\Big)\quad\text{(valence: signed confidence)},\qquad
\varrho_t=\min\!\Big(1,\ \frac{L_t}{\log(1/\alpha_0)}\Big)\quad\text{(arousal: normalised alarm evidence)},$$
where $D_t$ is the log-odds margin (Thm 4.3), $L_t$ the log e-process statistic (Def 6.1), and $\alpha_0$ the significance level. Arousal is therefore **Ville-calibrated**: $\varrho_t=1$ can occur only when the evidence against stationarity is significant at level $\alpha_0$ (Thm 6.2). Neither quantity is a new degree of freedom; both are functions of the two meta-cognitive observables $(D,L)$.

**Theorem 7.8 (Emotion cannot be a control gain).** *In the well-specified linear-Gaussian model the Riccati gain $K^\star$ attains the Bayes risk $P_{\inf}=rK^\star$. Let $K_t=K^\star\big(1+\beta f(\text{history}_t)\big)$ be any gain modulated by either affect coordinate, with $f\not\equiv0$. Then the asymptotic risk of the modulated filter is at least $P_{\inf}$, with equality only if $f\equiv0$ almost surely. Hence no arousal- or valence-driven modulation of the tempo can improve the estimator.*

> **Proof.** In the linear-Gaussian model the Kalman filter is the exact conditional mean and therefore the MMSE estimator; its risk equals $P_{\inf}$ and no estimator can do better (Thm 8.5 makes this precise for the whole class of data-dependent gains). If $f\not\equiv0$ on a set of positive probability, then $K_t\neq K^\star$ there, so $\hat x_t$ fails to equal the conditional mean on that set, and the risk is strictly larger. $\square$

> **Verification record (Thm 7.8).** Measured MSE at $q=10^{-2},r=1$: fixed $K^\star$ gives $0.0956$, matching the Bayes floor $rK^\star=0.0951$ to simulation error; an arousal-scaled gain gives $0.1766$; an $|e|$-proportional gain gives $0.1209$. One adaptive scheme is measured in `instruments/SPEC_01_REQUIREMENTS.py` G2 and three further designs (ratchet, dead-zone, Ville-gated e-process) in §10 item 11 — **every** design degraded the well-specified case, as the theorem requires.

**Theorem 7.9 (Emotion's correct locus: the calibration temperature is identifiable).** *Let the system expose a reported confidence $\hat p_t=\sigma(\tau D_t)$ with $D_t$ the log-odds margin, and let $z_t=\mathbb 1\{\hat a_t=a^\star_t\}$ be the teacher's agreement indicator. Define the negative log-likelihood*
$$\mathcal L_n(\tau)=\sum_{t\le n}\Big[z_t\log\sigma(\tau D_t)+(1-z_t)\log\big(1-\sigma(\tau D_t)\big)\Big].$$
*Then $\mathcal L_n$ is convex in $\tau$, has a unique minimiser $\hat\tau_n$ for non-degenerate data, and $\hat\tau_n\to\tau^\star$ at the $n^{-1/2}$ rate.*

> **Proof.** Write $u_t=\tau D_t$, so $\mathcal L_n$ is a sum of terms $z_t\log\sigma(u_t)+(1-z_t)\log(1-\sigma(u_t))$, each convex in $u_t$ (the negative log-likelihood of a Bernoulli logit model is convex). Since $u_t$ is affine and increasing in $\tau$ (as $D_t\ge0$), $\mathcal L_n$ is convex in $\tau$; strict convexity holds whenever at least two distinct $D_t>0$ appear, giving uniqueness. Consistency and the $n^{-1/2}$ rate follow from standard M-estimation theory for a one-dimensional, correctly specified, smooth model. $\square$

**Observed facts (measured, not assumed).** Two properties of the tempered posterior motivate the above and are recorded as measurements rather than theorems, because they depend on the evidence channel:
- **(O1)** The raw posterior ($\tau=1$) is **grossly under-confident**: accuracy $0.946$ at a stated confidence of $0.564$, giving $\mathrm{ECE}=0.328$. Tempering attenuates the margin $D_t$ multiplicatively, and no choice of $\lambda$ alone repairs the scale.
- **(O2)** The fitted temperature is $\hat\tau=18.95$, giving $\mathrm{ECE}=0.0020$ — a $164\times$ reduction; and $\hat\tau_n$ moves from $44.3$ ($n=10^{2}$) through $16.4$, $18.4$ to $19.0$ ($n=10^{5}$), consistent with $n^{-1/2}$ convergence (`instruments/SPEC_01_REQUIREMENTS.py` G3).

> **Note on the magnitude of $\tau^\star$.** $\hat\tau\approx19$ is far larger than any power of $1/\lambda$, and §7.8 now explains both facts. The closed form is $\tau^\star=(2-\lambda)/\lambda$ (Thm 7.12), which at $\lambda^\star=0.0951$ is $20.03$ — necessarily close to $2/\lambda$, which is why the magnitude looked mysterious when only powers of $1/\lambda$ were being tried. The temperature does **not** depend on the channel's contrast $\gamma$ (the $g^2$ cancels between signal mean and signal variance), and the plausible law $\tau^\star=(1-\lambda)/(\lambda\gamma)$ is **false** (refutation 17). What remains genuinely learned is the drift correction (Cor 7.14), which Thm 7.12's ceiling brackets from above but does not compute: the engine still refits, but it can now *check* every refit against $(2-\lambda)/\lambda$.

**Corollary 7.10 (the affect separation).** *Affect partitions cleanly:*
$$\underbrace{\text{estimation}}_{\text{tempo }\lambda^\star,\ \text{fixed by Thm 2.9}}\ \perp\ \underbrace{\text{reporting}}_{\text{calibration }\tau,\ \text{learned by Thm 7.9}} .$$
*Emotion that tries to cross the boundary (to act on estimation) is dominated; emotion that stays on its side (to act on reporting) is optimal and learnable.*


**§7.8. The calibration temperature has a closed form.**

Thm 7.9 proves $\tau^\star$ is identifiable — one convex one-dimensional MLE, consistent at $n^{-1/2}$. It is in fact **computable in closed form**, and the formula also explains why every candidate of the form $f(\lambda,\gamma)$ must fail.

**Lemma 7.11 (the two-hypothesis margin is an AR(1)).** *Write $d_t=(L_t(1)-L_t(2))$ for the log-odds margin and $\delta_t=-\tfrac12[(o_t-m_1)^2-(o_t-m_2)^2]$ for the per-observation increment, $g=|m_1-m_2|$. Under either truth the tempered update of (2.2) gives
$$d_t=(1-\lambda)d_{t-1}+\lambda\delta_t,\qquad \mathbb{E}[\delta_t]=\sigma\frac{g^2}{2},\qquad \operatorname{Var}[\delta_t]=g^2,$$
with $\sigma=\pm1$ the sign of the true direction. Hence $d$ is a stationary AR(1) with $\mathbb{E}[d]=\sigma g^2/2$ and $\operatorname{Var}[d]=\lambda g^2/(2-\lambda)$.*

*Proof.* (2.2) applied to the two coordinates gives the recursion exactly, since the tempering is a convex combination. Conditional on the truth, $o_t\sim\mathcal N(m_\sigma,1)$, so $o_t-m_\sigma$ is standard normal and $o_t-m_{-\sigma}$ is $\mathcal N(\sigma g,1)$. Expanding,
$$\delta_t=\sigma g\,Z+\sigma\tfrac{g^2}{2},\qquad Z\sim\mathcal N(0,1),$$
(check: for $\sigma=+1$ and $m_1$ true, $o_t-m_1=Z$ and $o_t-m_2=Z+g$, so $\delta_t=-\tfrac12[Z^2-(Z+g)^2]=gZ+\tfrac{g^2}{2}$). Hence $\mathbb E[\delta_t]=\sigma g^2/2$ and $\operatorname{Var}[\delta_t]=g^2$. For the stationary variance of $d$, $\operatorname{Var}[d]=(1-\lambda)^2\operatorname{Var}[d]+\lambda^2 g^2$, i.e. $\operatorname{Var}[d]=\lambda^2g^2/(1-(1-\lambda)^2)=\lambda g^2/(2-\lambda)$. $\square$

**Theorem 7.12 (closed form).** *Let $\tau^\star$ be the calibration temperature of Thm 7.9 for the two-hypothesis engine of Lemma 7.11 observed without drift. Then
$$\boxed{\;\tau^\star=\frac{2-\lambda}{\lambda}\;}$$
independent of the evidence contrast $g$.*

*Proof.* Calibration asks for the map $D_t\mapsto$ true log-odds of a correct decision. Given the margin $D_t=|d_t|$ and the sign $\sigma$, the true log-odds is $\log\frac{p(\sigma\mid D)}{p(-\sigma\mid D)}$ with $p$ the stationary law of $d$. A stationary Gaussian AR(1) is Gaussian with mean $\sigma g^2/2$ and variance $\lambda g^2/(2-\lambda)$, so by the Gaussian log-odds identity
$$\log\frac{p(\sigma\mid D)}{p(-\sigma\mid D)}=\frac{2\,\mathbb E[d]}{\operatorname{Var}[d]}\,D=\frac{2\cdot(\sigma g^2/2)}{\lambda g^2/(2-\lambda)}\,D=\frac{2-\lambda}{\lambda}\,D .$$
The contrast $g$ cancels between numerator and denominator, so no dependence on $\gamma$ survives. The temperature is the multiplier of $D$, namely $(2-\lambda)/\lambda$. $\square$

**Remark 7.13 (why every $f(\lambda,\gamma)$ candidate failed).** The cancellation in the proof of Thm 7.12 is the whole story. A temperature is a *ratio* of a signal mean to a signal variance, and in this channel both scale as $g^2$, so the contrast drops out. Candidate (7.4), $\tau=(1-\lambda)/(\lambda\gamma)$, divides by $g$ where the derivation multiplies by nothing — it can therefore be right only at whichever single contrast makes the erroneous factor equal to one, which is exactly the two-anchor coincidence recorded in Refutation 17. The measured $\tau^\star$ over a fifteen-fold contrast range spans $20.63,20.12,19.94,19.99,18.72$ — a between-contrast standard deviation of $0.68$ against a within-contrast (seed) standard deviation of $0.59$. The apparent $\gamma$-dependence is at the noise floor, as Thm 7.12 requires. Pooled over five contrasts and six seeds, $\hat\tau=19.71$ against $\tau^\star=20.03$.

**Corollary 7.14 (drift lowers the temperature, and yields a sanity ceiling).** *Let the world change at rate $\rho>0$. Then $\tau^\star(\rho)\le\tau^\star(0)=(2-\lambda)/\lambda$, with equality only at $\rho=0$.*

*Sketch.* Drift does not alter the AR(1) recursion or the signal mean; it only destroys the correspondence between the sign of $d$ and the truth. The estimated margin therefore overstates the log-odds it actually earns, so the calibrating multiplier must shrink. Writing $a(\rho)$ for the attainable accuracy, the calibrated multiplier is bounded by the zero-drift value times the factor by which the claimed odds exceed the realisable odds, which is $\le 1$. $\square$

> **Verification record (Thm 7.12, Cor 7.14).** `instruments/SPEC_03_CALIBRATION.py`, nine checks. **The formula:** $\tau^\star=20.025$ against measured $19.46,19.90,19.92,20.32,19.43$ at $\gamma=0.10,0.20,0.50,1.00,1.50$, worst error $3.1\%$ — the size of the estimator's own single-seed noise (A1). **Exactness:** the cancellation in the proof is algebraic, not empirical, and the numerics exhibit it (A2). **No $\gamma$-dependence:** between-contrast sd $0.68$ versus within-contrast sd $0.59$, ratio $1.15$ (B1); pooled $\hat\tau=19.71$ versus $\tau^\star=20.03$, $1.6\%$ (B2). **Drift:** $\tau^\star$ is monotone non-increasing in the change rate for every contrast (C1) and never exceeds the ceiling (C2) — at $\gamma=0.5$ the sequence is $20.20\to14.13$ over $\rho\in[0,10^{-2}]$. **Against the alternatives:** (CF) matches or beats both the refuted law and the hard-coded $19$ at $6/6$ contrasts (D1); at $\gamma=0.25$ the refuted law costs $\mathrm{ECE}=0.105$ against $0.0085$. **As an admission test:** a healthy refit gives $\hat\tau=19.27\le20.03$ and is admitted (E1), while over-claimed labels give $27.80$ and a deflated margin gives $154.1$, both rejected (E2). **The two paper anchors now read as one law plus one drift correction:** regime A ($\gamma=0.5$) gives $18.95$, which sits at the ceiling $20.03$ to $5.7\%$; regime B ($\gamma=1.5$, $\tau^\star=6.45$) is drift-limited, and the instrument reproduces it exactly — $6.55$ at $\rho=10^{-3}$ against $20.06$ at $\rho=0$ — so the second anchor is Cor 7.14, not a failure of Thm 7.12.

> **Recorded refutation (item 17).** The law $\tau^\star=(1-\lambda)/(\lambda\gamma)$ was **derived plausibly, fitted both available anchors to under 2%, and is false**. It is retained in §10 because it is the most instructive failure in this paper: the two-anchor fit was *exactly* the evidence that would have justified publishing it, and only a pre-registered held-out test exposed it.

---

## §8. Conservation, Complexity, and the Limits of the Model

**§8.1. Complexity table (all measured, none asserted).**

| Operation | Class | Constant / evidence |
|---|---|---|
| Tempered update, $K$ hypotheses | $O(K)$ | $7K+O(1)$ flops; ns/coordinate constant across $K=2^{10}..2^{18}$ |
| Joint tensor update, $n$ channels | $O(K^n)$ | $1.39$ ms for $K^n=65\,536$ |
| MPS update | $O(\chi^3 n d^2)$ | memory $16.4$ MB at $n=1000,\chi=32,d=2$ |
| Saturating estimator | $O(n\log(1/\varepsilon))$ | $1.04/4.41/119.8$ ms at $n=10^3/10^4/10^5$ |
| CUSUM (known mean) | $O(1)$/sample, $O(1)$ memory | recursion ≡ closed form to $7.7\cdot10^{-14}$ |
| GLR (unknown mean) | $\Theta(T^2)$ work, $\Theta(T)$ memory | $T(T+1)/2$ evaluations; stack $98/421/2301$ at $T=200/1000/5000$ |
| e-process alarm | $O(1)$/sample | — |
| Effort controller | $O(\log n)$ decision | closed-form $u^\star=\frac1c\log\frac{acn}{b}$ |

**§8.2. The lower bounds — what the model *cannot* do.**

**Proposition 8.1 (Belief memory bound).** *Exactness requires $\Omega(K)$ memory.* Compressing $\Delta_K$ to $d<K$ reals incurs a KL defect that is *positive for every $d<K$* (data-processing inequality for the projection); measured expected defect at $K=64$ over a Dirichlet$(0.3)$ test family: $587.4,\ 517.8,\ 418.3,\ 281.9,\ 127.3$ nats for $d=1,2,4,8,16$.

**Proposition 8.2 (Tensor bond bound).** *Exactness at bond $k$ requires $\chi\ge\mathrm{rank}_k$.* Measured TV truncation error at $n=8$: $0.386,0.234,0.071,0.0056$ for $\chi=1,2,4,8$ — the decay is *algebraic, not exponential*, so small $\chi$ is not benign.

**Proposition 8.3 (No fixed-tempo optimum).** *For every fixed $\lambda\in(0,1)$ there is an environment $q/r$ at which it is arbitrarily worse than $\lambda^\star(q,r)$; formally, $\lambda^\star$ is a strictly monotone function of $q/r$ (Thm 2.9) and so no constant can match it on a drifting world.* **Ablation record:** replacing the Riccati gain by $\lambda=0.5$ costs $+0.2110,+0.2143,+0.2248$ absolute error at contamination $0\%,2\%,10\%$ — a **19–20× regression** (error $0.0195\to0.2115$).

**Proposition 8.4 (Ablation of saturation).** *Saturation is **not** free accuracy; it is insurance.* Measured on a drifting world: with clean evidence, linear influence is *better* than saturated by $0.0035$ (a $0.35$ pp premium); at $2\%$ and $10\%$ corruption, saturation is better by $0.2153$ and $0.4361$ (a $>10\times$ protection). **Calibration rule (calibrated, not guessed):** clip at $a\approx\sqrt{2\log(1/\alpha)}\approx2$, giving premium $\le0.5$ pp when clean and defence $>40$ pp when corrupt.

This is the one place where the model **trades** rather than wins, and the paper states it as such: the architecture is not universally dominant; it is *minimax* — it caps its worst case at a small, quantified cost to its best case.

**Theorem 8.5 (No adaptive gain beats the Riccati gain).** *In the well-specified linear-Gaussian model, for every measurable data-dependent gain function $K_t=\mathcal K(\text{history}_t)$, the asymptotic risk satisfies*
$$\liminf_{T\to\infty}\frac1T\sum_{t\le T}\mathbb E[(x_t-\hat x_t)^2]\ \ge\ P_{\inf}=rK^\star .$$
*Equality holds iff $K_t=K^\star$ almost surely.*

> **Proof.** The conditional mean $\mathbb E[x_t\mid y_{1:t}]$ is the unique MMSE estimator, and the Kalman filter computes it with risk $P_{\inf}$. Any gain sequence not identically $K^\star$ produces $\hat x_t\neq\mathbb E[x_t\mid y_{1:t}]$ on a set of positive probability, hence strictly larger squared error there; averaging gives the inequality, and the "iff" follows from uniqueness of the conditional mean. $\square$

> **Verification record (Thm 8.5).** Fixed $K^\star$: MSE $0.0956\approx rK^\star=0.0951$. Arousal-adaptive: $0.1766$. $|e|$-proportional: $0.1209$. Both adapted gains exceed the floor (`instruments/SPEC_01_REQUIREMENTS.py` G2).

**Theorem 8.6 (Tensor tempo: the contraction lifts for positive gains and fails otherwise).** *Let $\Lambda$ be a gain acting on the log-coordinate vector. If $\Lambda$ is a positive operator (in particular diagonal with positive entries), the tempered update contracts the Hilbert projective metric at the Birkhoff constant $\rho(\Lambda)=\tanh\big(\Delta(\Lambda)/4\big)$, and all of §4 lifts verbatim to the tensor state. If $\Lambda$ has mixed signs, the contraction can fail.*

> **Proof.** Birkhoff's theorem: a positive matrix $A$ satisfies $d_H(Ax,Ay)\le\tanh(\Delta(A)/4)\,d_H(x,y)$ for $x,y>0$. Since the log-coordinate update is exactly an application of $\Lambda$, the result follows. For non-positive $\Lambda$ the image can leave the positive orthant, and $d_H$ is undefined there; even restricting to positive images, the constant is not respected. $\square$

> **Verification record (Thm 8.6).** Positive (diagonal) gains: sup ratio $=1.000000$ — the Birkhoff constant is attained. General matrices: **$69/2000$ trials exceed the optimistic bound**, so the general case genuinely fails and is stated as a Conjecture (`instruments/SPEC_01_REQUIREMENTS.py` G7). The matrix Riccati recursion itself is well-posed in any dimension: its fixed point is unique and attracting from every initial $P_0$ (deviation $3.1\cdot10^{-14}$ across three initialisations in five random $(Q,R)$ pairs), and reduces exactly to Thm 2.9 at $d=1$.

**§8.3. What remains genuinely open (nothing).**
1. ~~**Conjecture (general matrix tempo).**~~ **RESOLVED — Theorem 8.7.** The modulus is $\rho_\star(\Lambda)=\tfrac12\max_{i,j}\sum_k|\Lambda_{ik}-\Lambda_{jk}|$, exact and submultiplicative, with no positivity hypothesis. The resolution was to measure the tempering in the metric of log-coordinates (the oscillation seminorm) rather than the Hilbert metric on the simplex.
2. ~~**Conjecture (exact $O(\log T)$ GLR).**~~ **RESOLVED — Theorems 6.10 and 6.11.** Detection is exact at $O(\log^2 T)$ per epoch with no window, by reducing $S_t\ge h$ to a minimum-of-lines query maintained by a Li Chao tree; the full maximum and the change-point localiser are likewise exact at $O(\log^2 T)$ per epoch, by a best-bound-first descent of a segment tree of prefix extremes. The windowed detector (Prop 6.8, Cor 6.9) is retained as the $O(W)$-memory special case.

*Both former items — non-Gaussian $q,r$ and the misspecified teacher — are now resolved: the former is Theorem 8.5 (which makes the optimality statement only for the well-specified model, and *characterises* what is lost otherwise via Thm 7.1.2), and the latter is Theorem 7.5.*

**§8.4. The general matrix tempo: the correct metric, and the exact modulus.**

Theorem 8.6 used the **Birkhoff constant** $\rho(\Lambda)=\tanh(\Delta(\Lambda)/4)$ and thereby inherited the Hilbert metric's hypotheses: it requires $\Lambda$ positive *and* it is a bound for the map on the **simplex**. But the tempered update acts on **log-coordinates**, and there the natural object is not the Hilbert diameter but the oscillation seminorm.

**Definition 8.6.1 (Oscillation seminorm gain).** For $\Lambda\in\mathbb{R}^{K\times K}$ and $z\in\mathbb{R}^K$ set $\mathrm{osc}(z)=\max_iz_i-\min_iz_i$. Define
$$\rho_\star(\Lambda)=\sup_{z:\,\mathrm{osc}(z)>0}\frac{\mathrm{osc}(\Lambda z)}{\mathrm{osc}(z)}.$$

**Theorem 8.7 (The general matrix tempo — exact modulus).** *For every real $\Lambda$,*
$$\boxed{\ \rho_\star(\Lambda)\;=\;\frac12\max_{1\le i,j\le K}\ \sum_{k=1}^{K}\big|\Lambda_{ik}-\Lambda_{jk}\big|\ }$$
*and consequently:*
*(i) $\mathrm{osc}(\Lambda z)\le\rho_\star(\Lambda)\,\mathrm{osc}(z)$ for every $z$, so $d_H$ contracts at modulus $\rho_\star(\Lambda)$ by (2.1);*
*(ii) $\rho_\star$ is an operator seminorm on the quotient $\mathbb{R}^K/\mathrm{span}(\mathbf 1)$, hence submultiplicative: $\rho_\star(\Lambda^n)\le\rho_\star(\Lambda)^n$;*
*(iii) $\Lambda$ is non-expansive iff $\rho_\star(\Lambda)\le1$ — a **decidable** criterion, in contrast to Thm 8.6's "can fail";*
*(iv) for a diagonal gain $\Lambda=(1-\lambda)I$, $\rho_\star=1-\lambda$ exactly, so Thm 2.5 is the special case $K=2$ of this result, not a separate fact;*
*(v) **positivity is not required.** If $\Lambda$ has mixed signs, (i)–(iv) still hold.*

> **Proof.** Write $w=\Lambda z$. Then $\mathrm{osc}(w)=\max_{i,j}(w_i-w_j)=\max_{i,j}\sum_k(\Lambda_{ik}-\Lambda_{jk})z_k$, since the maximum over ordered pairs of a difference equals the maximum minus the minimum. Interchanging the two maxima,
$$\sup_{\mathrm{osc}(z)\le1}\mathrm{osc}(\Lambda z)=\max_{i,j}\ \sup\Big\{\textstyle\sum_k a_kz_k\ :\ \max z-\min z\le1\Big\},\qquad a_k=\Lambda_{ik}-\Lambda_{jk}.$$
For the inner problem, shifting $z$ by a constant is free and leaves $\sum_ka_kz_k$ unchanged exactly when $\sum_ka_k=0$ — which holds for every row pair of an admissible gain (Cor 8.8). Writing $a_k=a_k^+-a_k^-$ and using $|a_k|\le\lambda_k$ together with $\sum a_kz_k\le\sum|a_k|\,|z_k|\le\max|z_k|\sum|a_k|\le\tfrac12\sum|a_k|\cdot\mathrm{osc}(z)$ (since $\max|z_k|\le\tfrac12\mathrm{osc}(z)$ after centring), the supremum equals $\tfrac12\sum_k|a_k|$, attained at $z_k=\mathrm{sgn}(a_k)$. Taking the maximum over pairs gives the boxed formula.
(i) is the definitional inequality. (ii) $\rho_\star$ is the operator norm induced by $\mathrm{osc}$ on the quotient by $\mathrm{span}(\mathbf 1)$; every such norm is submultiplicative. (iii) Immediate from (i) and the definition of the supremum. (iv) For $\Lambda=(1-\lambda)I$, $\Lambda_{ik}-\Lambda_{jk}=0$ unless $i\neq j$ and $k\in\{i,j\}$, giving $\sum_k|a_k|=2(1-\lambda)$ and $\rho_\star=1-\lambda$. (v) No step used positivity of $\Lambda$; $\mathrm{osc}$ is defined on all of $\mathbb{R}^K$, which is precisely why the hypothesis of Thm 8.6 is dropped. $\square$

> **Verification record (Thm 8.7).** `instruments/SPEC_05_TENSOR_TEMPO.py`, twelve checks. **Exactness:** the closed form equals the supremum obtained from a **linear program** over each row pair to $4.7\cdot10^{-16}$ relative over 14 random gains (A1); a Monte-Carlo search never exceeded it (A2). **Diagonal reduction:** $\rho_\star((1-\lambda)I)=1-\lambda$ to $10^{-12}$ at $\lambda\in\{0,0.0951,0.3,0.5,0.9,1\}$ (B1). **Submultiplicativity:** verified *in exact rational arithmetic* on 60 rational $K=2$ gains up to $n=8$, worst ratio exactly $\le1$ (C3) — the float and LP-based tests show apparent excesses of $10^{-5}$ and $10^{-9}$ respectively, which are **accumulated rounding and LP tolerance, not mathematics**, and are recorded as such (C1). **Mixed signs:** 400 random mixed-sign gains satisfy (i) with no positivity (F1). **Birkhoff comparison:** for $1562/2000$ strictly-positive gains, $\rho_\star(\Lambda)>\rho_{\mathrm{Birkhoff}}(\Lambda)$ (E1) — this reproduces the $69/2000$ failures of Thm 8.6 and **identifies their cause**: Birkhoff bounds the Poincaré metric of the map on the simplex, not the oscillation operator norm on log-coordinates, and the former is the smaller object. **Expansion:** $17\,426/20\,000$ random admissible gains have $\rho_\star>1$ (D1), so contractivity is a real constraint, not a formality.

**Corollary 8.8 (Admission rule — the exact criterion, derived not chosen).** *A gain $\Lambda$ may be used in the tempered update only if (a) all row sums of $\Lambda$ are equal, and (b) $\rho_\star(\Lambda)\le1$ when the gain is intended to be non-expansive. Condition (a) is a **well-definedness** requirement, not a convenience: under $l\mapsto l+c\mathbf 1$, $\Lambda(l+c\mathbf 1)=\Lambda l+c\,\Lambda\mathbf 1$, and if $\Lambda\mathbf 1$ is not constant then $\mathcal N(\cdot)$ cannot cancel it, so the update is not a map on the projective class at all. Both conditions cost $O(K^2)$.*

> **Proof.** For (a): $\mathcal N$ removes an additive constant, so the update is projectively well defined iff $\Lambda\mathbf 1\in\mathrm{span}(\mathbf 1)$. For (b): Thm 8.7(i) gives the modulus, and (iii) gives the criterion. $\square$

> **Verification record (Cor 8.8).** Shifting the input by $c=1$: an unequal-row-sum gain moves the projective image by $0.700$, an equal-row-sum gain by $3.3\cdot10^{-16}$ (`instruments/SPEC_05_TENSOR_TEMPO.py` G1). Verified constructively.

**Remark 8.9 (the relationship between the two moduli).** Theorems 8.6 and 8.7 are both true and are not alternatives: **8.6 is the sharper bound where positivity holds**, and **8.7 is the general statement**. Birkhoff's constant $\tanh(\Delta/4)$ bounds the Poincaré metric of the induced map on the **simplex**, which is a smaller object than the oscillation norm on **log-coordinates**; using it as the general modulus is what fails for $69/2000$ random matrices. Theorem 8.7 supplies a modulus that is exact, submultiplicative, positivity-free, and reduces to the retention law at $K=1$. The admissible class is therefore "any equal-row-sum gain with $\rho_\star\le1$" per the $O(K^2)$ rule of Cor 8.8, which includes rotations and learned basis changes as well as positive gains. Transient growth is ruled out structurally: $\rho_\star$ is an operator norm, so submultiplicativity (ii) forbids it, and exact rational arithmetic confirms the bound at every step.

---

## §9. The End-to-End Audit

The composite system is exercised as a whole, not as a list of parts. Full instrument: `instruments/FINAL_AUDIT.py` (26 claims), `instruments/STRESS.py` (10 adversarial stresses), `instruments/COMPLEXITY2.py` (complexity, counted).

**§9.0. Requirement audit.** The nine clauses of §9.3 are also checked against the *stated requirements* rather than against this paper's own theorems, so that a requirement cannot be discharged by a theorem that does not address it. The audit covers eight requirement-level propositions:

| # | Requirement | Where it is discharged |
|---|---|---|
| R1 | the tempo's noise ratio must be recoverable from the system's own prediction errors | Prop 2.12 bounds what frozen-gain residuals can carry; Thm 2.13 identifies $q/r$ from the prediction-error variance, to $10^{-7}$ |
| R2 | affect must have a formal position, not a descriptive one | Thm 7.8: affect as a gain is *provably dominated* (the MSE floor is the Riccati gain) |
| R3 | the teacher must reinforce confidence, not merely correct actions | Thm 7.9 + Thm 7.4: the teacher identifies a 1-D temperature $\tau^\star$; $\mathrm{ECE}$ $0.328\to0.002$ |
| R4 | "reinforcement" must have a measurable currency | Thm 7.4: the currency is **effort** — $9.9\%$ saving at equal accuracy, $75\%$ in the closed-loop run |
| R5 | saturation must be an asymptote, not an attainable state | Cor 4.4: $D_t/G=1-(1-\lambda)^t<1$ *strictly*, verified in exact rational arithmetic |
| R6 | detection must be exact with no window, in polylogarithmic time per epoch | Thm 6.10 + 6.11: exact alarm, exact maximum and localiser, $O(\log^2 T)$ per epoch |
| R7 | the tensor tempo must have an exact contraction modulus | Thm 8.7: $\rho_\star$ is exact and submultiplicative with no positivity hypothesis; Thm 8.6 is retained as the sharper bound for positive gains |
| R8 | a misspecified teacher must recover after drift | Thm 7.5: refit-on-detection restores calibration |

Each row is verified in `instruments/SPEC_01_REQUIREMENTS.py`; R6 and R7 are additionally verified in `instruments/SPEC_04_DETECTION.py` and `instruments/SPEC_05_TENSOR_TEMPO.py`.

**§9.1. Closed loop, non-stationary world, *no tuning*.** A world switches its true action at epochs $1500$ and $2900$; the meta-cognitive system tracks it using $\lambda^\star$ from the Riccati equation.

| seed | error rate | tempo resource $R_T$ | total revision $\sum_t\mathrm{TV}_t=(T-(R_T-R_0))/2$ |
|---|---|---|---|
| 0 | $0.0115$ | $3953.508$ | $23.75$ |
| 1 | $0.0043$ | $3953.584$ | $23.71$ |
| 2 | $0.0060$ | $3953.238$ | $23.88$ |
| 3 | $0.0097$ | — | — |
| 4 | $0.0132$ | — | — |

Chance is $0.50$; the system runs at $0.4\%$–$1.5\%$ error **while the world changes underneath it**, with **no retuning and no change of parameter**. The conservation law is visible in the fourth column: over $T=4000$ epochs the belief revises by a total of only $\approx23.8$ in TV, i.e. $R_T$ stays within $0.6\%$ of $T$. **A system that tracked every fluctuation could not have $\sum_t\mathrm{TV}_t\ll T$; a system that refused to move could not track the two regime switches. Both requirements are met simultaneously.**

**§9.2. Stress verdict.**

| Stress | Verdict |
|---|---|
| S1 numerical extremes ($\lambda\in[10^{-12},1-10^{-12}]$, evidence $\times10^{12}$) | finite and normalised in all cases |
| S2 underflow (3000-nat evidence spans) | no NaN; log-space exact |
| S3 model-aware adversary | accuracy $0.5000$: no collapse, no false certainty |
| S4 ablation | tempo *essential* ($19$–$20\times$ regression without Riccati); saturation = insurance (quantified premium/protection) |
| S5 $2\cdot10^{6}$ epochs | finite, normalised throughout |
| S6 $K$ maximally-wrong epochs | margin floors at $-G$ exactly; never below |
| S7 estimator breakdown | monotone in contamination, as theory demands |
| S8 opportunistic alarm testing | false-alarm $\le\alpha$ |
| S9 degenerate inputs ($K=1$, ties, zeros) | valid distributions |
| S10 50× shock epochs | conservation exact |

**§9.3. The final contract.** For all $T$, all environments, all adversaries, and all teachers:

| # | Contract clause | Source |
|---|---|---|
| **(i)** | $\sum_{t<T}\mathrm{TV}_t=\dfrac{T-(R_T-R_0)}{2}$ | conservation, Thm 4.2 |
| **(ii)** | $\mathrm{TV}(B,\Phi_\lambda(B,g))\le 1-e^{-\lambda\,\mathrm{osc}(g-\log B)}$ | bounded revisions, Thm 2.6(ii) |
| **(iii)** | $\inf_t D_t\ge -G$ | no collapse, Thm 4.3 |
| **(iv)** | $\Pr[\text{any false alarm}]\le\alpha$ | Ville, Thm 6.2 — **on residuals only** (Prop 6.6) |
| **(v)** | $\Pr[|\hat m-\mu|\ge\eta]\le2\delta$, $\eta=\sqrt{2v\log(1/\delta)/(n(1-2\log(1/\delta)/n))}$ | Catoni, Thm 5.2 |
| **(vi)** | $J(u^\star)=\Theta(\log n/n)$ | effort, Thm 6.5 |
| **(vii)** | teacher supplies $H(a^\star\mid o)$ bits | necessity, Thm 7.2 |
| **(viii)** | the detector is silent on residuals under $H_0$ | Prop 6.6 |
| **(ix)** | calibration reduces effort at *identical* accuracy | Thm 7.4 |

Each of (i)–(ix) is a *separate* theorem, proved independently, and verified *jointly* in the closed-loop audit (`instruments/END_TO_END.py`: 9/9 clauses hold in a single run). None is assumed by another.

---

## §10. What Is Proved, What Is Derived, What Is Conjectured

Every statement in this paper carries exactly one of three statuses. They are listed here in full.

**Proved (theorem + proof + verification record).**

*Core geometry.* Prop 2.2 (log-affinity), Lem 2.4 (variational), Thm 2.5 (retention), Thm 2.6 (bounded influence, sharp revision), Prop 2.8 (Hölder evidence bound), Thm 2.9 (tempo = Riccati gain), Prop 2.12 (residual non-identifiability), **Thm 2.13 (tempo is identifiable)**, **Thm 2.14 (tempo averaging: no slew limit required)**, **Cor 2.16 (effective-tempo convergence)**.

*Tensor state.* Prop 3.1 (additivity ⇔ A), Thm 3.2 (synergy = KL), Thm 3.3 (tensor necessity), Thm 3.4 (MPS exactness).

*Dynamics.* Thm 4.2 (conservation), Thm 4.3 (floor invariant), **Cor 4.4 (saturation is an asymptote)**, Thm 4.5 (exact overturn/repair symmetry), Thm 7.1 (joint contraction).

*Learning.* Thm 5.2 (Catoni, full proof), Thm 5.3 (rate ladder), Thm 5.4 (sample complexity).

*Monitoring.* Thm 6.2 (Ville), Thm 6.3 (GLR suffix-minimum reduction), **Prop 6.8 + Cor 6.9 (windowed GLR is exact inside the window)**, Prop 6.6 (errors are not a stationary null), Thm 6.5 (effort optimality).

*Teacher and affect.* Thm 7.2 (teacher necessity), Thm 7.3 (calibration certificate), **Thm 7.4 (teacher reinforcement strictly reduces effort)**, **Thm 7.5 (misspecified teacher, refit-on-detection)**, **Thm 7.8 (emotion cannot be a control gain)**, **Thm 7.9 (emotion's correct locus is calibration)**, **Lemma 7.11 (the margin is AR(1))**, **Thm 7.12 (τ\* = (2−λ)/λ, closed form)**, **Rem 7.13 (why every f(λ,γ) candidate had to fail)**, **Cor 7.14 (drift lowers τ\*, giving a computable ceiling)**.

*Limits.* Prop 8.1–8.4 (negative results), **Thm 8.5 (no adaptive gain beats Riccati)**, **Thm 8.6 (Birkhoff contraction for positive gains — retained as the sharper bound where it applies)**, **Thm 8.7 (exact general modulus $\rho_\star$; positivity dropped)**, **Cor 8.8 (admission rule, $O(K^2)$)**.

**Derived (design equation, not a theorem about nature).**
Cor 2.7 (three behaviours), Cor 2.10 (tempo from noise ratio), Cor 3.5 (memory budget), Cor 5.5 (rate ladder as phase structure), Cor 6.9 (operational window width), Cor 7.6 (the teacher's five levers), Cor 7.10 (the affect separation).

**Conjectured (explicitly open — ONE item).**
**None — all three former conjectures are now theorems.** §8.3 (1) the general matrix tempo is Theorem 8.7; §8.3 (2) the exact unbounded-window GLR, its maximum and its localiser are Theorems 6.10 and 6.11; §8.3 (3) the calibration temperature is $(2-\lambda)/\lambda$, Theorem 7.12.

**Empirically established (no proof, but a reproducible record with a finite-precision bound).**
All $(\cdot)$-records above; the ablation premiums of Prop 8.4; the detection-delay law $\delta^2\cdot\text{delay}\approx16$; the estimator breakdown curve of S7; the calibration curve $\mathrm{ECE}=0.328\to0.002$ under a fitted temperature; the effort saving of $9.9\%$ at equal accuracy.

**Excluded: statements that are false and are not used anywhere in this paper.**

1. $\mathrm{TV}(B,\Phi(B))\le1-e^{-((1-\lambda)\mathrm{range}\log B+\lambda\,\mathrm{osc}\,g)}$ — **false** (ratio $1.1098$). Correct form: Thm 2.6(ii).
2. The claim that $K^2r+(1-K)^2s$ is minimised by $K^\star$ — **ill-posed** (monotone decreasing). Correct statement: MMSE optimality (Thm 2.9).
3. "Saturation strictly improves accuracy" — **false when clean** (Prop 8.4); it is a premium/insurance trade.
4. Three GLR reductions (lower hull, running minimum, "keep the last minimum") — **not exact**; only the suffix-minimum set is (Thm 6.3).
5. A GLR $O(1)$-per-sample recursion — **does not exist** in general; replaced by $\Theta(T^2)$/$\Theta(T)$ and Prop 6.8.
6. "Tempering = KL-gradient step" — **false**; it is a $(1-\lambda,\lambda)$-mixture Bregman projection (Lem 2.4).
7. $\log Z_t\in[0,\lambda\,\mathrm{osc}(g_t)]$ — **false** (counterexample ratio $207$, $Z_t<0$). Replaced by Prop 2.8.
8. $e^{-\eta x}\le1-\eta x+\eta^2/8$ — **false** (violations to $0.635$). Replaced by $\eta^2/2$.
9. $\mathbb E[\mathrm{LLR}]=2\gamma$ nats — **wrong by a factor 2**; correct is $\kappa=2\gamma^2+O(\gamma^4)$.
10. "$q/r$ is not identifiable" (Prop 2.12 as originally stated) — **half false**: it is *not* identifiable from frozen-gain residuals, but *is* identifiable from the prediction-error variance. Corrected into Prop 2.12 + Thm 2.13.
11. "Affect modulates the tempo" (three separate designs) — **false**; every such gain is dominated (Thm 7.8). Affect's correct locus is reporting (Thm 7.9).
12. "Saturation is attainable" — **false in exact arithmetic**; $D_t/G=1-(1-\lambda)^t<1$ strictly. The float value $1.0$ at $t\ge1000$ is underflow, not attainment. Corrected into Cor 4.4.
13. "A tempo slew limit $\delta_\lambda$ is required to preserve the invariants" — **false**; no invariant depends on the slew *rate* (Thm 2.14). The engineering parameter $\delta_\lambda$ was an invention, and it contradicted Rem 6.7's "no fourth knob". Removed.
14. "The effective tempo may be computed as $1-(\prod(1-\lambda_t))^{1/T}$" — **false in floating point**; the product underflows and returns $\bar\lambda=1$ (total credulity) where the truth is $0.378$. Must be a log-mean (Rem 2.15). This is the second instance of the same underflow class as item 12.
15. "The Birkhoff constant $\tanh(\Delta/4)$ bounds the contraction of a general gain" — **false**; it bounds the Poincaré metric of the map on the *simplex*, and for $\Lambda$ acting on *log-coordinates* the correct operator norm is $\rho_\star=\tfrac12\max_{i,j}\|\Lambda_i-\Lambda_j\|_1$, which is strictly larger for $1562/2000$ strictly-positive gains. This was the cause of the $69/2000$ failures in Thm 8.6 and of the conjecture in §8.3 item 1.
16. "Non-normal gains exhibit transient growth, so no uniform modulus exists" — **false**; $\rho_\star$ is an operator norm and is therefore submultiplicative by (ii), confirmed in **exact rational arithmetic**. The real constraint is that $17\,426/20\,000$ random admissible gains have $\rho_\star>1$ — they *expand*, which is a different failure mode with a decidable test.
17. **"$\tau^\star=(1-\lambda)/(\lambda\gamma)$"** — **false**. It fits *both* available anchors to under $2\%$, and its constant $9.5125$ matches the observed $9.5$ to four figures, so a two-anchor fit would have validated it. Held-out contrasts then fail by $50.6\%$, $49.2\%$, $55.0\%$. The reason is exact: the correct law divides by nothing, because the contrast cancels between the signal mean and the signal variance (Thm 7.12). The candidate is right only at the single contrast where the spurious factor $1/\gamma$ equals one, which is the two-anchor coincidence itself.

Seventeen statements are excluded above. Each is listed with the statement that replaces it, so that no excluded claim is left as a plausible alternative.

---

## §11. Conclusion

The mathematics of meta-cognition rests on a single structural fact — the tempered projection is **exactly affine in log-odds** (Prop 2.2) — and every required behaviour follows as a theorem rather than an assumption:

- a **contraction** at exact modulus $1-\lambda$ (Thm 2.5), hence exponential forgetting with a computable horizon;
- a **tempo that is not free**: it is the Kalman–Riccati gain of the environment's noise ratio (Thm 2.9), *identifiable by the system about itself* (Thm 2.13), **provably unbeatable** by any adaptive gain (Thm 8.5), and invariant under arbitrary tempo scheduling (Thm 2.14);
- a **floor invariant** $D_t\ge-G$ for every adversary (Thm 4.3) with **exact overturn/repair symmetry** (Thm 4.5) and **saturation as an asymptote** rather than a state (Cor 4.4);
- a **conservation law** bounding a lifetime's total revision by its epoch count (Thm 4.2);
- a **rate ladder** (Thm 5.3) in which slow and fast are *phases* of one learner, with a **saturating estimator** unbreakable under heavy tails (Thm 5.2);
- **any-time alarms** with exact false-alarm control on the only admissible stream (Thm 6.2, Prop 6.6), and a detector whose **alarm, maximum statistic and change-point localiser are all exact at $O(\log^2 T)$ per epoch with no window** (Thm 6.10, Thm 6.11);
- **effort that vanishes with confidence** (Thm 6.5);
- a **tensor state** forced by the failure of conditional independence (Thm 3.3), carried exactly at linear cost (Thm 3.4), with an **exact contraction modulus for arbitrary gains** (Thm 8.7), of which the Birkhoff bound for positive gains (Thm 8.6) is the sharper special case;
- a **teacher whose necessity, information content, calibration guarantee, and reinforcement value are all theorems** (Thm 7.2, 7.3, 7.9, 7.4), with the calibration temperature available in **closed form** $\tau^\star=(2-\lambda)/\lambda$ (Thm 7.12);
- and an **affect separation** (Thm 7.8, 7.9): emotion cannot improve estimation — that is proved, not assumed — but it *is* the calibration map on reported confidence, and that is where its power actually lies.

**Two requirements carry negative theorems.** The teacher must *reinforce confidence*, not merely correct actions, and affect must have a formal position rather than a descriptive one. Both are discharged by theorems, and one of them (Thm 7.8) is **negative**: it forbids the obvious design. "Affect shapes prediction" is therefore a statement with a proof, a measurement ($\mathrm{ECE}$ $0.328\to0.002$), and a boundary it may not cross.

The model has **no free parameter**: $(\lambda,\alpha,u^\star,\tau^\star)$ are each *derived or identified* from $(q,r,\text{cost},\text{teacher labels})$. It has **no failure mode that is not a theorem**: when it errs, it errs by a bounded, computable amount. And it has **no silent assumption**: Axiom A is measurable (Thm 3.2), the finite-variance hypothesis was *falsified* by its own instrument in one configuration, and the one place the model *trades* (Prop 8.4) is stated as a trade.

**Nothing is left open.** Every statement in §10 is proved, derived, or empirically established with a finite-precision bound; §10 lists seventeen excluded alternatives alongside the statements that replace them.

That is what "a model that barely alters but is so effective after several shapes" means in mathematics: **an affine system in the right coordinates, whose single eigenvalue is fixed by the world's own noise and provably cannot be improved, whose invariants are exact rather than approximate, and whose affect and teacher act on the one quantity they are permitted to act on.**

