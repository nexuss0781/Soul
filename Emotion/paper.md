# A Label-Free Continuous-State Engine for Affective Dynamics

## A mathematically specified, streaming state-space architecture

### Abstract

This paper develops a self-contained, continuous-state computational engine motivated by empirical research on affective dynamics. Its internal variables are real numbers, not named emotional categories, and its outputs are a conditional state distribution and predictive distributions, not categorical classifications. The construction combines a stable, coupled, continuous-time stochastic process with exact irregular-time transitions and sequential scalar Gaussian observations. Each component is derived, its assumptions stated, and its mathematical properties proved. For a fixed two-dimensional state and an ordered stream of records, the engine requires constant work and working storage per record and linear work in the number of records. A reproducible numerical verification compares independent calculations of the transitions, uncertainty propagation, posterior, and likelihood. The architecture is an explicit mathematical proposal built from established results, not a derivation of all emotion from first principles or an empirically validated account of any individual. Its linear-Gaussian structure has definite expressive limitations. The final section gives a systems-language verdict.

**Keywords:** affect dynamics; continuous-time state space; stochastic differential equation; exact transition; uncertainty; streaming estimation; computational complexity.

---

## 1. Scope, epistemic status, and research basis

The object of this paper is an implementable mathematical engine for a continuous latent process intended for affect-related applications. It contains no catalogue of emotional categories, no classifier, no category score, no category threshold, and no mapping from a coordinate to a word. The coordinates are denoted only by indices. The engine does not make decisions or act on an environment. It makes no use of active inference.

There is no established, assumption-free equation that uniquely generates all emotional phenomena. A formal model is necessarily defined through choices of state, measurement, dynamics and calibration. The model below should therefore be read as **a precise, testable candidate**, not as a claim that the chosen state exhausts emotion, reproduces subjective experience, establishes consciousness, or can infer an individual's inner state from arbitrary signals.

### 1.1 What the literature supports—and what is added here

1. Russell's circumplex research supports a dimensional organization of self-reported affective concepts and states [1]. It is not a proof that two variables capture every relevant emotional process, that two measured quantities must be statistically independent, or that a state must lie on a circle. Yik et al. [2] likewise explicitly describe core affect as central to, but not the entirety of, mood and emotion. We borrow the *possibility of continuous representation*, not a categorical dictionary, a fixed geometry, or universal coordinate meanings.
2. Oravecz et al. [3] model latent, individual-specific affect trajectories with a continuous-time Ornstein–Uhlenbeck (OU) process, measurement error, and irregular measurement times. Kuppens et al. [4] examine individual differences in related dynamical properties. We adopt a stable OU state process, while adding a particular input interface and a strictly specified streaming scalar measurement protocol. The full architecture and the engineering bounds in this paper are the present construction, not a quotation from those papers.
3. Loossens et al. [5] provide evidence that a nonlinear affect model can reproduce non-Gaussian empirical features that linear Gaussian models cannot. Their Affective Ising Model is a different model with bounded interacting units; it is **not** implemented or mathematically reproduced here. Our choice of a linear Gaussian engine is made for exact, fixed-cost filtering and clear proof obligations, not because the evidence establishes that affect is linear or Gaussian. Vanhasbroeck et al. [6] also investigate the contribution of external stimuli to apparent nonlinearity. Nonlinearity is not dismissed as unimportant.
4. Kalman's filtering framework [7] supplies the recursive estimation principle. Here its Gaussian conditioning formulas are derived explicitly for the selected model. The continuous-time identification problem for irregular sampling is itself nontrivial [8].
5. Measurements from different response systems are not interchangeable and do not constitute a universal gold standard [9]. Thus arbitrary sensor readings cannot be assigned an affective meaning merely by passing them through the equations.

The distinction between a mathematical guarantee and an empirical claim is maintained throughout: a proof below is conditional on the stated model; determining whether the model describes a real process requires appropriate data and independent validation.

---

## 2. Mathematical objects and admissible inputs

### 2.1 State and probability space

Fix a complete filtered probability space carrying a standard two-dimensional Brownian motion $W_t$. Let the latent state be

$$
X_t=\begin{bmatrix}X_{1,t}\\X_{2,t}\end{bmatrix}\in\mathbb R^2,\qquad t\geq 0.
\tag{1}
$$

The two dimensions are a minimal *design choice*, not an assertion that two dimensions are sufficient for every dataset. They have no intrinsic numerical interpretation. Coordinate meanings, if any, must be established by a separate measurement design. The state space is unbounded: it is neither a unit circle nor a bounded square. A bounded display or transform would define an additional output model and is not part of the engine.

Let $A\in\mathbb R^{2\times2}$ be symmetric positive definite, $\mu\in\mathbb R^2$, and $L\in\mathbb R^{2\times2}$. Set $D=LL^{\mathsf T}\succeq0$. The condition $A\succ0$ is a sufficient stability restriction, not a claim that all affective dynamics are symmetric or stable. It permits cross-coordinate coupling through $A_{12}=A_{21}$, and correlated stochastic variation through $D_{12}$. Positive definiteness can be checked for a symmetric two-by-two matrix by $A_{11}>0$ and $\det A>0$.

The process is defined by

$$
 dX_t=\{-A(X_t-\mu)+u_t\}\,dt+L\,dW_t.
\tag{2}
$$

Here $u_t\in\mathbb R^2$ is an externally supplied, piecewise-constant forcing rate, with finitely many changes in any finite interval. It may be zero. The prior is $X_0\sim\mathcal N(m_0,P_0)$, where $P_0\succeq0$, independent of future Brownian increments. The covariance is allowed to be singular. Time has an explicitly chosen unit; $A$ has inverse-time units, $u$ has state/time units, and $D$ has state-squared/time units.

The forcing history is either deterministic or predictable from information available strictly before the relevant interval. In the latter case all statements about the posterior and likelihood are conditional on the actually known, predictable forcing policy and past data. An unobserved, anticipatory, or contemporaneously noise-correlated input requires a different probabilistic model. An upstream adapter must not use the same datum as both an independent measurement and a forcing input without explicitly modelling the resulting dependence.

**Definition 1 (interval contract).** In an interval $[t,t+\Delta)$, $\Delta\geq0$, the forcing is a known constant $u$. Define

$$
b=A\mu+u,\qquad \phi_c(\Delta)=\begin{cases}(1-e^{-c\Delta})/c,&c>0,\\\Delta,&c=0.\end{cases}
\tag{3}
$$

A change of forcing splits the interval. At a common timestamp, first propagate from the preceding time, then process measurements in their supplied order, then install the forcing applicable to the following half-open interval. An application that chooses another ordering must specify it consistently. Measurements at the same time have $\Delta=0$.

### 2.2 Input records and measurement contract

An ordered record has a finite timestamp and is one of:

* `set_input(u)`: replace the current forcing by the supplied two-vector;
* `observe(y,h,r)`: observe a scalar $y$, with known two-vector $h$ and known variance $r>0$;
* `read`: request the present distribution without incorporating another datum.

For an observation at $t_i$,

$$
Y_i=h_i^{\mathsf T}X_{t_i}+\varepsilon_i,\qquad
\varepsilon_i\sim\mathcal N(0,r_i).
\tag{4}
$$

Conditional on the known measurement schedule and forcing policy, the errors are independent of one another, the initial state, and the process noise. The $h_i,r_i$ are known or chosen predictably before observing $Y_i$; absent observations cause no update. A finite nonzero offset in a sensor can be removed before the record is supplied. The two coordinates may mix in each measurement. Correlated simultaneous sensor errors do **not** meet (4); they require a valid whitening transformation or a different joint model, and any whitening cost must be counted outside this scalar contract. No assumption is made that the observed scalar is an emotional category.

The interface may receive inputs from many sources, but any feature extraction, normalization, sensor clock alignment and calibration are external obligations. They are not magically constant-time in the size of a raw signal. One record contains a fixed number of numbers. A $k$-channel sensor block incurs $\Theta(k)$ scalar records under the independence condition; a dense correlated $k$-channel covariance is outside this complexity guarantee.

---

## 3. Component I: existence, transition and coupling

### 3.1 Continuous-time solution

**Theorem 1 (existence and exact solution).** For a locally bounded, piecewise-constant predictable forcing and finite initial second moment, (2) has a unique nonexplosive strong solution. For a constant forcing on $[t,t+\Delta)$,

$$
X_{t+\Delta}=F_\Delta X_t+G_\Delta b+
\int_t^{t+\Delta}e^{-A(t+\Delta-s)}L\,dW_s,
\tag{5}
$$
$$
F_\Delta=e^{-A\Delta},\qquad
G_\Delta=\int_0^\Delta e^{-As}\,ds=A^{-1}(I-F_\Delta).
\tag{6}
$$

*Proof.* The drift is globally Lipschitz in the state, with at most linear growth on each finite interval, and the diffusion coefficient is constant. Standard SDE existence and uniqueness therefore apply. Apply the product rule to $e^{At}X_t$, integrate from $t$ to $t+\Delta$, and multiply by $e^{-A(t+\Delta)}$. A change of variables gives (6); invertibility follows from $A\succ0$. The explicit formula is finite on each finite interval, so no finite-time explosion occurs. $\square$

**Theorem 2 (conditional transition).** Conditional on the history up to $t$ and the known forcing over the interval,

$$
X_{t+\Delta}\mid X_t\sim\mathcal N(F_\Delta X_t+G_\Delta b,Q_\Delta),
\qquad
Q_\Delta=\int_0^\Delta e^{-As}D e^{-A^{\mathsf T}s}\,ds.
\tag{7}
$$

The new Gaussian noise is independent of the past. $Q_\Delta\succeq0$.

*Proof.* A deterministic Itô integral of Brownian increments over the future interval is zero-mean Gaussian and independent of the past. Its covariance is (7) by the Itô isometry. For every vector $v$,
$v^{\mathsf T}Q_\Delta v=\int_0^\Delta\lVert L^{\mathsf T}e^{-A^{\mathsf T}s}v\rVert^2ds\geq0$. The assertion also covers a singular $D$ and $\Delta=0$. $\square$

### 3.2 Fixed-size evaluation without numerical time stepping

Since $A=A^{\mathsf T}\succ0$, choose orthogonal $U$ and positive $\lambda_1,\lambda_2$ such that
$A=U\operatorname{diag}(\lambda_1,\lambda_2)U^{\mathsf T}$. Let $\widetilde D=U^{\mathsf T}DU$. Then

$$
\begin{aligned}
F_\Delta&=U\operatorname{diag}(e^{-\lambda_1\Delta},e^{-\lambda_2\Delta})U^{\mathsf T},\\
G_\Delta&=U\operatorname{diag}(\phi_{\lambda_1}(\Delta),\phi_{\lambda_2}(\Delta))U^{\mathsf T},\\
Q_\Delta&=U\widetilde Q_\Delta U^{\mathsf T},\qquad
(\widetilde Q_\Delta)_{ij}=\widetilde D_{ij}\,\phi_{\lambda_i+\lambda_j}(\Delta).
\end{aligned}
\tag{8}
$$

**Derivation.** Substitute the spectral decomposition into (6)–(7). In the eigenbasis the $(i,j)$ integrand of $Q$ is $\widetilde D_{ij}e^{-(\lambda_i+\lambda_j)s}$. Integrating yields (8). Repeated eigenvalues are permitted: any orthonormal basis of their eigenspace yields the same matrices. At $\Delta=0$, $F=I$, $G=Q=0$. This is exact for the mathematical model, not an Euler approximation; it introduces no time-step discretization error. Floating-point error remains.

The forcing enters both coordinates through $G$; off-diagonal entries of $A$ mix an initial perturbation into the other coordinate. Likewise, $D$ permits correlated innovations. The components are therefore genuinely interconnected even though they are not assigned semantic names.

### 3.3 Composition and external influence

**Theorem 3 (composition).** For constant forcing over two successive intervals of lengths $s,t\geq0$,

$$
F_{s+t}=F_tF_s,\quad
G_{s+t}=G_t+F_tG_s,\quad
Q_{s+t}=Q_t+F_tQ_sF_t^{\mathsf T}.
\tag{9}
$$

*Proof.* The first identity follows from the exponential semigroup. Split the integrals defining $G_{s+t}$ and $Q_{s+t}$ at $t$, then factor out $e^{-At}$. Equivalently, compose (5) and use independence of disjoint Brownian increments. If the forcing changes, apply the same $F,Q$ composition but use $F_tG_s b_s+G_t b_t$ for the forcing contribution. $\square$

The contract thus permits arbitrary irregular observation times and input changes without approximating a long interval as many smaller ones. If there are $k$ distinct input-change intervals, processing those changes costs $\Theta(k)$, not $O(1)$ for the entire history.

### 3.4 Equilibrium, stability and limits

For constant $u$, define the deterministic equilibrium
$x_* = \mu + A^{-1}u$. Then the transition mean is $x_*+F_\Delta(X_t-x_*)$.

**Theorem 4 (contraction and stationary covariance).** Let $\alpha=\lambda_{\min}(A)>0$. With two solutions driven by the same Brownian path and the same forcing,

$$
\lVert X_t-X'_t\rVert_2\le e^{-\alpha t}\lVert X_0-X'_0\rVert_2.
\tag{10}
$$

For constant $u$, the invariant distribution is $\mathcal N(x_*,C)$, where

$$
C=\int_0^\infty e^{-As}D e^{-A^{\mathsf T}s}ds,\qquad
AC+CA^{\mathsf T}=D,\qquad
C=F_\Delta CF_\Delta^{\mathsf T}+Q_\Delta.
\tag{11}
$$

It is unique among invariant probability distributions, including when $D$ is singular. In the eigenbasis $\widetilde C_{ij}=\widetilde D_{ij}/(\lambda_i+\lambda_j)$.

*Proof.* Subtract the two SDEs: their difference is $e^{-At}(X_0-X'_0)$, whose spectral norm is $e^{-\alpha t}$. The integral for $C$ converges by exponential decay. Differentiating $e^{-As}De^{-A^{\mathsf T}s}$ and integrating yields the Lyapunov identity; splitting the integral proves the discrete identity. An initial Gaussian with mean $x_*$ and covariance $C$ is therefore invariant. For uniqueness, any initial probability law has $F_t(X_0-x_*)\to0$ in probability, while the Gaussian innovation converges in distribution to $\mathcal N(0,C)$. Hence all initial laws converge to this distribution. $\square$

The constant-input stationary distribution is Gaussian and hence cannot represent genuine stationary multimodality; the stochastic trajectory is not confined to a prescribed bounded domain. Time-varying input can create more complicated *marginal* patterns without changing the conditional linear-Gaussian model. Neither phenomenon demonstrates that a particular empirical dataset is described adequately.

---

## 4. Component II: exact sequential state estimation

Let $\mathcal H$ denote the available input and observation history. The engine stores $m=\mathbb E[X_t\mid\mathcal H]$ and $P=\operatorname{Cov}(X_t\mid\mathcal H)$. These are a complete representation of the conditional state distribution under the assumptions of this paper; they are not guaranteed to be sufficient for a different physical model.

### 4.1 Prediction between records

**Theorem 5 (Gaussian prediction).** If $X_t\mid\mathcal H\sim\mathcal N(m,P)$, the conditional distribution immediately before the next record is Gaussian with

$$
m^- = F_\Delta m+G_\Delta(A\mu+u),\qquad
P^- = F_\Delta P F_\Delta^{\mathsf T}+Q_\Delta.
\tag{12}
$$

*Proof.* Substitute the Gaussian state in (7). The future increment is independent and Gaussian. An affine transform and sum of independent Gaussians is Gaussian; the displayed expressions follow from mean and covariance linearity. $\square$

At zero elapsed time, prediction leaves $m,P$ unchanged. There is no measurement update on a missing observation or a read-only record.

### 4.2 Observation and uncertainty update

For a record $(y,h,r)$, define

$$
\nu=y-h^{\mathsf T}m^-,\qquad
s=h^{\mathsf T}P^-h+r,\qquad
k=P^-h/s.
\tag{13}
$$

Because $P^-\succeq0$ and $r>0$, $s>0$, including $h=0$.

**Theorem 6 (exact posterior).** The conditional state after the observation is

$$
 m^+=m^-+k\nu,\qquad
 P^+=P^--\frac{P^-hh^{\mathsf T}P^-}{s}.
\tag{14}
$$

An algebraically equivalent covariance expression is the Joseph form

$$
P^+=(I-kh^{\mathsf T})P^-(I-kh^{\mathsf T})^{\mathsf T}+rkk^{\mathsf T}.
\tag{15}
$$

It is positive semidefinite in exact arithmetic and $P^+\preceq P^-$. The posterior mean minimizes conditional expected squared Euclidean error among all estimators measurable from the observation history.

*Proof.* Conditional on the previous history, $(X,Y)$ is jointly Gaussian with mean $(m^-,h^{\mathsf T}m^-)$, state covariance $P^-$, cross covariance $P^-h$, and observation variance $s$. Let $Z=X-k(Y-h^{\mathsf T}m^-)$. Its cross covariance with $Y$ is zero, so joint Gaussianity makes $Z$ independent of $Y$. Conditioning on $Y=y$ gives (14). Expanding (15), and using $s=h^{\mathsf T}P^-h+r$, gives (14). Both terms in (15) are positive semidefinite. The difference $P^--P^+=P^-hh^{\mathsf T}P^-/s$ is positive semidefinite. For any history-measurable $a$, the identity
$\mathbb E[\lVert X-a\rVert^2\mid\mathcal H]=\operatorname{tr}P^++\lVert m^+-a\rVert^2$
proves the minimum. $\square$

Repeated scalar updates at a timestamp are exact under the independent-error contract. Their order does not change the exact posterior, although finite-precision results can differ. A measurement may increase a particular realized posterior *mean* magnitude; the covariance reduction is the model-conditional statement, not a guarantee of smaller actual error on every realization.

### 4.3 Predictive density and diagnostics

The conditional observation density before assimilation is

$$
p(y\mid\mathcal H)=\frac{1}{\sqrt{2\pi s}}\exp\!\left(-\frac{\nu^2}{2s}\right),\qquad
\ell=-\frac12\left[\log(2\pi)+\log s+\frac{\nu^2}{s}\right].
\tag{16}
$$

**Theorem 7 (streaming likelihood and innovation).** For a fixed admissible parameter set and a predictable observation/forcing schedule, the joint conditional log likelihood of the observed scalar records, given the schedule and initial model, is the sum of their $\ell$ values computed immediately before assimilation. Under the specified model, $z_i=\nu_i/\sqrt{s_i}$ has conditional standard normal distribution given the preceding history.

*Proof.* The Gaussian prediction in (12) and observation equation (4) imply (16). The probability chain rule factors the joint conditional density into sequential predictive densities, and taking logarithms yields the sum. Normalization yields the innovation assertion. Adaptive scheduling is covered only when the schedule is predictable and its own selection mechanism is conditioned on or otherwise correctly included; informative missingness or selection depending on unobserved current values invalidates the simple likelihood. $\square$

The innovation can be saved for an external diagnostic, but it is not a named emotional output. Under model misspecification, a non-Gaussian or serially structured innovation is evidence against assumptions, not a proof of any alternative mechanism. Outputting all innovations requires storage or transmission proportional to their number; the engine's working state remains constant-size if records are streamed.

### 4.4 Output and interpretation

At any processed time the primary result is the numeric pair $(m,P)$; optionally expose the current timestamp and one-step predictive parameters $(h^{\mathsf T}m,h^{\mathsf T}Ph+r)$ for a declared future measurement at that same time. Predictions at a later time require (12) using the specified future forcing. The covariance quantifies uncertainty **conditional on fixed parameters, the prior, the observations and the model**. It excludes uncertainty in estimated parameters and error from wrong model structure. Neither $m$ nor $P$ establishes that a subject actually has a particular feeling.

---

## 5. Component III: calibration, identifiability and empirical testing

### 5.1 Parameterization and constrained calibration

The parameters are $\theta=(A,\mu,L,m_0,P_0)$, together with any parameters defining the input and observation adapters. One possible constraint-preserving parameterization is

$$
A=B B^{\mathsf T}+a_{\min}I,\quad a_{\min}>0,\qquad
D=LL^{\mathsf T},\qquad P_0=J J^{\mathsf T}.
\tag{17}
$$

Here $B,L,J$ are two-by-two real matrices; triangular factors can eliminate some redundant factor parameterizations. This construction guarantees the required positive definiteness/semidefiniteness but does not make the resulting model identifiable. The stricter lower bound $a_{\min}$ is a chosen engineering constraint. The diffusion factor itself is not uniquely identified by $D$, since different factors can give the same covariance.

For a specified calibration dataset, candidate parameters, initial distribution, and valid input/measurement model, evaluate

$$
\widehat\theta\in\arg\max_{\theta\in\Theta}\sum_i \ell_i(\theta),
\tag{18}
$$

if a maximizer exists. In practice use a declared bounded or regularized parameter domain and a documented optimizer. This is a definition of an estimation objective, not a claim that a unique maximum exists, that an optimizer finds it, or that it is unbiased. Each objective evaluation performs one streaming pass under the fixed-size assumptions. Optimization may need many passes, may not converge, and has no claimed fixed or linear total worst-case cost when the number of iterations grows. No automatic online parameter learning is part of the core engine.

### 5.2 Coordinate ambiguity and observability

**Proposition 8 (coordinate non-identifiability).** For any invertible $T$, let

$$
X'_t=TX_t,\quad A'=TAT^{-1},\quad \mu'=T\mu,\quad u'=Tu,\quad L'=TL,\quad h'=T^{-\mathsf T}h.
\tag{19}
$$

Transform the prior to $(Tm_0,TP_0T^{\mathsf T})$. The transformed model gives exactly the same distribution of the observed $Y_i$ and the same likelihood.

*Proof.* Multiplying (2) by $T$ gives the transformed dynamics. Furthermore $(h')^{\mathsf T}X'=h^{\mathsf T}X$, and transformed priors and noise generate the same observable process. $\square$

An arbitrary $T$ need not preserve the paper's symmetric-$A$ parameter restriction; orthogonal $T$ does and is already sufficient to demonstrate coordinate ambiguity within that class. Fixing a coordinate convention is not empirical validation. For fixed $A$ and a fixed scalar observation vector $h$, the deterministic pair is observable in two dimensions if the matrix with rows $h^{\mathsf T}$ and $h^{\mathsf T}A$ has rank two. This condition characterizes recoverability of an ideal deterministic initial state from a continuous noiseless output over a nonzero time interval; it does **not** alone establish statistical identifiability of all noise, input, or measurement parameters from finite noisy data. Time-varying $h_i$, sparse measurements and unknown inputs require their own analysis.

Anchor scale, orientation, measurement channels, noise assumptions, and time units using an independently justified study design. Without informative measurements and adequate variation, many parameter sets can produce nearly indistinguishable predictions. Do not assign human-interpretable significance to the latent axes by arbitrary rotation or by selecting a convenient scale after seeing results.

### 5.3 A falsifiable validation protocol

1. **Define a population and intended use.** Obtain consent, specify which observable signals and repeated reference measurements are available, and declare whether inputs are genuinely external or depend on previous outputs. Avoid treating a signal as a direct measurement of an inaccessible state without evidence [9].
2. **Collect longitudinal data.** Preserve actual timestamps, missingness indicators, sensor conditions and input changes. Avoid using the same records both to tune and to assess predictions. Account for dependence across repeated observations from the same person.
3. **Fix the measurement model before testing.** Specify numeric channels, units, $h_i$, $r_i$, prior, input construction, and coordinate anchors. Check whether independent measurement errors and piecewise-constant inputs are defensible; if not, change the model rather than silently claiming exactness.
4. **Fit on training sequences.** Estimate constrained parameters using (18), disclose optimizer, initializations, convergence and uncertainty. Test parameter recovery on simulated datasets with known parameters and the same sampling design. Good simulated recovery does not prove real-data recovery.
5. **Evaluate on held-out sequences or people**, matched to the intended deployment. Report predictive log density, continuous measurement error and uncertainty calibration, with uncertainty intervals reflecting subject-level dependence. Inspect standardized innovations and residual autocorrelation, and examine calibration across time gaps, contexts, individuals and missingness patterns. Include a simple baseline and a prespecified nonlinear competitor when justified [5, 6].
6. **Stress-test and reject when necessary.** Assess drift, distribution shift, sensor loss, unequal sampling, bias and sensitivity to measurement noise and coordinate anchors. Failure of the assumptions or predictive calibration means the conditional mathematical guarantee does not transfer to the application. No clinical, diagnostic, or high-stakes use is justified by the mathematics alone.

This protocol is an empirical program, not an experiment claimed to have been performed in this repository.

---

## 6. End-to-end execution specification

### 6.1 Initialization and transaction semantics

Supply finite $A,\mu,L,m_0,P_0,u_0,t_0$; check symmetry and the positive-definiteness/semidefiniteness constraints using a numerically appropriate tolerance. Supply valid positive observation variances. Reject non-finite quantities, timestamp regressions, inadmissible covariances and invalid parameters; do not update state partially on a rejected record. The handling of numerical overflow or a failed covariance check is a reported failure, not a fabricated result.

The maintained state consists of $t,u,m,P$, the fixed parameters (or their fixed-size precomputed spectral decomposition), and optionally a running log likelihood. Records must be ordered by time according to the contract in §2.2. If records arrive late, reject them or order them upstream; silently applying an old measurement to the present state is incorrect. Buffering and sorting are not free.

### 6.2 Algorithm

```text
initialize validated parameters, t, u, m, P, likelihood = 0
for each record (tau, kind, payload) in nondecreasing timestamp order:
    validate complete record and tau >= t
    compute F, G, Q for Delta = tau - t using (8)
    m_candidate = F m + G (A mu + u)
    P_candidate = F P F^T + Q
    if kind == observe:
        read y, h, r and require r > 0
        compute nu, s, k from (13) using candidate state
        require finite values and s > 0
        likelihood_candidate = likelihood + (16)
        m_candidate = m_candidate + k nu
        P_candidate = Joseph update (15)
    if kind == set_input:
        u_candidate = payload.u       # applies after tau
    else:
        u_candidate = u
    check finite values and covariance validity to declared tolerance
    atomically commit tau, u_candidate, m_candidate, P_candidate, likelihood_candidate
    if kind == read: emit (tau, m, P)
```

At a timestamp containing both measurements and an input change, the producer must supply the records in the §2.2 order. For equivalent simultaneous independent measurements, no prediction time elapses between updates. The supplied $h,r$ must be known or predictable as specified; the measurement error, not the observed $y$, must satisfy the independence assumptions. Estimating $h,r$ from the same current measurement can break the likelihood.

**Proposition 9 (end-to-end correctness).** With valid exact-arithmetic inputs satisfying §§2.1–2.2 and the record ordering above, after every record the stored $(m,P)$ equals the conditional mean and covariance of the model state given the processed history. The running likelihood equals the sum in Theorem 7.

*Proof.* Induction on the records. Initialization holds by the prior. Prediction follows Theorem 5 for each constant-input interval. An observation follows Theorem 6 and adds its conditional density by Theorem 7; a read or input change does not assimilate a measurement. An input change affects only the next interval. The record cases preserve the induction invariant. $\square$

### 6.3 Finite arithmetic

Use at least binary64 with a specified implementation of elementary functions. Evaluate $\phi_c(\Delta)=-\operatorname{expm1}(-c\Delta)/c$ to avoid cancellation for small $c\Delta$; handle $c=0$ by its limit, even though eigenvalues in this model are positive. Avoid explicitly forming $A^{-1}(I-F)$ for tiny gaps. A robust symmetric eigensolver must handle a repeated or nearly repeated eigenvalue, underflow of exponentials and a large time gap. Use the Joseph form to limit loss of positive semidefiniteness; it does not by itself make floating-point arithmetic exact. Check symmetry and PSD with a scale-aware tolerance, record any correction, and fail if negative eigenvalues exceed the declared tolerance. A square-root covariance implementation may improve conditioning but needs its own implementation and tests. Do not silently force a materially indefinite covariance to PSD.

The mathematical proofs use real arithmetic. Their positivity, exact likelihood and stability claims are not unconditional guarantees about finite precision, overflow, denormals, parallel reduction order, hardware libraries or arbitrary inputs. Establish operational ranges, tolerances, reproducibility policy and independent tests for a production build. No worst-case latency guarantee follows solely from asymptotic complexity or language choice.

---

## 7. Complexity theorem

Let $n$ be the total number of delivered fixed-size records, **including** measurements, input changes and reads. Assume dimension 2, fixed-size parameter and record representations, records already ordered, a fixed number of ordinary arithmetic and elementary-function operations per record, and immediate consumption of outputs. The usual real-arithmetic or fixed-word cost model is used; arbitrary-precision bit complexity is not claimed.

**Theorem 10 (streaming bounds).** The specified engine requires $\Theta(n)$ total operation count, $O(1)$ worst-case operations per record, and $O(1)$ working memory with respect to $n$. At least $\Omega(n)$ work is necessary to inspect $n$ arbitrary records, so the total bound is optimal in this model.

*Proof.* Each record executes a constant number of scalar operations on vectors of length two and matrices of size two, including a constant-size eigendecomposition if not precomputed. It saves only a constant number of scalars. There are no loops over preceding observations or all pairs of records. An algorithm required to process arbitrary input cannot generally distinguish two streams differing in an unread record; hence all records must be inspected in the worst case. $\square$

These bounds do not apply without qualification to the following:

* **Growing state dimension:** a dense $d$-dimensional covariance alone uses $\Theta(d^2)$ storage. The theorem fixes $d=2$; it does not disguise a dense arbitrary-dimensional algorithm as linear.
* **Unordered delivery:** comparison sorting $n$ records takes $O(n\log n)$ time and ordinarily needs additional storage; a bounded priority queue of size $B$ costs $O(\log B)$ per insertion and $O(B)$ memory. The core neither sorts nor promises correction of arbitrarily late records.
* **Raw feature extraction or dense correlated measurement blocks:** their cost and memory belong to the adapter. A constant-cost scalar update does not make acquisition or whitening of an arbitrary signal constant-cost.
* **Saved data and output:** retaining $n$ records or results uses $\Theta(n)$ storage; cumulative likelihood alone is constant-size. Future smoothing or retrospective replay is not supplied by this streaming engine.
* **Training:** one likelihood evaluation is $\Theta(n)$, but $K$ passes are $\Theta(Kn)$; optimization, cross-validation and model selection have additional costs. No theorem bounds $K$ independently of the problem.
* **Several subjects:** each concurrent subject has a separate constant-size state; $M$ subjects require $\Theta(M)$ memory.

---

## 8. Worked instance

This instance illustrates algebra, not psychological calibration. Set the time unit to one arbitrary unit and take

$$
A=\begin{bmatrix}0.8&0.22\\0.22&0.5\end{bmatrix},\quad
D=\begin{bmatrix}0.3&0.08\\0.08&0.2\end{bmatrix},\quad
\mu=\begin{bmatrix}0.1\\0.05\end{bmatrix},\quad
u=\begin{bmatrix}0.2\\-0.12\end{bmatrix}.
\tag{20}
$$

Both $A$ and $D$ are positive definite: their determinants are respectively $0.3516$ and $0.0536$, with positive leading entries. Any factor $L$ with $LL^{\mathsf T}=D$ is admissible. Let

$$
m_0=\begin{bmatrix}0.4\\-0.1\end{bmatrix},\quad
P_0=\begin{bmatrix}0.7&0.15\\0.15&0.45\end{bmatrix},\quad
\Delta=0.5.
\tag{21}
$$

The prior covariance is positive definite because $0.7\cdot0.45-0.15^2=0.2925>0$. Equations (8) give, to six decimal places,

$$
F=\begin{bmatrix}0.674590&-0.079713\\-0.079713&0.783290\end{bmatrix},\quad
G=\begin{bmatrix}0.412878&-0.022240\\-0.022240&0.443206\end{bmatrix},\quad
Q=\begin{bmatrix}0.101085&0.020627\\0.020627&0.076299\end{bmatrix}.
\tag{22}
$$

Thus (12) yields

$$
m^-\approx\begin{bmatrix}0.399579\\-0.149040\end{bmatrix},\quad
P^-\approx\begin{bmatrix}0.406363&0.035101\\0.035101&0.338110\end{bmatrix}.
\tag{23}
$$

For $h=(1,0.4)^{\mathsf T}$, $r=0.2$, $y=0.3$, the exact Gaussian update gives

$$
m^+\approx\begin{bmatrix}0.375179\\-0.158927\end{bmatrix},\quad
P^+\approx\begin{bmatrix}0.149677&-0.068907\\-0.068907&0.295967\end{bmatrix},\quad
\ell\approx-0.733508.
\tag{24}
$$

The displayed numbers are rounded; reproduce calculations from the unrounded inputs, not from rounded intermediate values.

---

## 9. Verification record

The derivations are validated in two distinct senses. Sections 3–7 give analytic arguments for the stated assumptions. The following executable numerical checks provide independent, finite evidence for formulas and implementation conventions; they are **not** formal verification of every real number, a proof of the SDE existence theorem, an independently peer-reviewed proof, or validation of emotional interpretation.

The accompanying `verification/verify.py` uses a fixed random seed and only a standard-library interpreter. It is a verification artifact, not the proposed implementation language or a production engine. Run from the repository root:

```sh
python3 verification/verify.py
```

The completed run produced:

```text
PASS 35 randomized transitions: Taylor exponential, Simpson integrals, semigroup, stationarity and PSD; zero/repeated/tiny gaps
PASS streaming posterior and log likelihood versus independent five-observation joint Gaussian conditioning, including simultaneous observations
PASS seeded 100000-sample innovation mean/covariance check (absolute tolerances 0.01/0.005)
PASS worked-instance displayed quantities to rounding precision
All checks passed. Numerical checks are not proofs or empirical validation.
```

**Verification in dependency order.**

1. For 35 seeded positive-definite drift matrices and positive-semidefinite diffusion matrices, the spectral $F$ is checked against an independently evaluated matrix Taylor series; $G$ and $Q$ are checked against Simpson integration of that series. The composition identities, positive semidefiniteness of $Q$, the Lyapunov identity, and stationary covariance propagation are checked numerically. Zero gap, repeated eigenvalues and a tiny gap are included.
2. A five-observation fixture, including two observations at the same timestamp and an irregular schedule, is assembled as a **joint** multivariate Gaussian. Its posterior and log density are computed with Cholesky solves and compared to the scalar streaming recursion. This finite-size batch oracle deliberately uses a small fixed test fixture; it is not part of the engine or its asymptotic claim.
3. A seeded 100,000-draw experiment checks that samples produced using the computed $Q$ have the expected innovation mean and covariance within the stated absolute tolerances. This checks the factor/sample convention; because the sampling factor is derived from the same $Q$, it is not an independent test of the transition formula or of a physical process.
4. The worked instance was evaluated using the exact equations with unrounded inputs and its displayed quantities checked to rounding precision. Source research and each formal claim have been separated above from the new architecture's assumptions and empirical obligations. The numerical checks cover selected identities and cases, **not** every line of the proofs, calibration, finite-precision range, concurrency or deployment.

Further work should add high-precision and property-based tests, adversarial near-singular cases, comparison with an independently implemented continuous-discrete filter, parameter-recovery simulations, numerical error bounds, and empirical tests under §5.3. The current repository contains no human-subject dataset and makes no claim to have performed those studies.

---

## References

[1] Russell, J. A. (1980). “A circumplex model of affect.” *Journal of Personality and Social Psychology*, 39(6), 1161–1178. [https://doi.org/10.1037/h0077714](https://doi.org/10.1037/h0077714).

[2] Yik, M., Russell, J. A., & Steiger, J. H. (2011). “A 12-point circumplex structure of core affect.” *Emotion*, 11(4), 705–731. [https://doi.org/10.1037/a0023980](https://doi.org/10.1037/a0023980).

[3] Oravecz, Z., Tuerlinckx, F., & Vandekerckhove, J. (2011). “A hierarchical latent stochastic differential equation model for affective dynamics.” *Psychological Methods*, 16(4), 468–490. [https://doi.org/10.1037/a0024375](https://doi.org/10.1037/a0024375). See also the [authors' supplementary derivation](https://supp.apa.org/psycarticles/supplemental/a0024375/met.tuerlinckx0139.supp.pdf).

[4] Kuppens, P., Oravecz, Z., & Tuerlinckx, F. (2010). “Feelings change: Accounting for individual differences in the temporal dynamics of affect.” *Journal of Personality and Social Psychology*, 99, 1042–1060. [https://doi.org/10.1037/a0020962](https://doi.org/10.1037/a0020962).

[5] Loossens, T., Mestdagh, M., Dejonckheere, E., Kuppens, P., Tuerlinckx, F., & Verdonck, S. (2020). “The Affective Ising Model: A computational account of human affect dynamics.” *PLOS Computational Biology*, 16(5), e1007860. [https://doi.org/10.1371/journal.pcbi.1007860](https://doi.org/10.1371/journal.pcbi.1007860).

[6] Vanhasbroeck, N., Loossens, T., Anarat, N., Ariens, S., Vanpaemel, W., Moors, A., & Tuerlinckx, F. (2022). “Stimulus-Driven Affective Change: Evaluating Computational Models of Affect Dynamics in Conjunction with Input.” *Affective Science*, 3(3), 559–576. [https://doi.org/10.1007/s42761-022-00118-5](https://doi.org/10.1007/s42761-022-00118-5).

[7] Kalman, R. E. (1960). “A new approach to linear filtering and prediction problems.” *Journal of Basic Engineering*, 82(1), 35–45. [https://doi.org/10.1115/1.3662552](https://doi.org/10.1115/1.3662552).

[8] Halmos, P., Pillow, J., & Knowles, D. A. (2024). “System Identification for Continuous-time Linear Dynamical Systems.” Preprint, arXiv:2308.11933, version 3. [https://arxiv.org/abs/2308.11933](https://arxiv.org/abs/2308.11933). Cited as a preprint, not as evidence of validation for the present model.

[9] Mauss, I. B., & Robinson, M. D. (2009). “Measures of emotion: A review.” *Cognition and Emotion*, 23(2), 209–237. [https://doi.org/10.1080/02699930802204677](https://doi.org/10.1080/02699930802204677).

[10] Cybersecurity and Infrastructure Security Agency, Cybersecurity Advisory Committee. (2023). *Recommendations on Memory Safety*. [https://www.cisa.gov/sites/default/files/2023-12/CSAC_TAC_Recommendations-Memory-Safety_Final_20231205_508.pdf](https://www.cisa.gov/sites/default/files/2023-12/CSAC_TAC_Recommendations-Memory-Safety_Final_20231205_508.pdf).

---

## 10. Implementation-language verdict: Rust

**Choose Rust over C++ for a new implementation of this specified engine.** The state and matrices are fixed-size, so both languages can express the same $\Theta(n)$-time, $O(1)$-working-memory algorithm without garbage collection. Neither language makes the mathematical model true, establishes floating-point correctness, or guarantees a faster implementation. Benchmark both on the actual target if latency is decisive; no benchmark has been performed here.

Rust is preferred because its safe subset provides strong memory- and data-race-safety guarantees while allowing fixed-size, allocation-free state updates. This reduces a class of implementation risks; it does not prevent logic errors, numerical instability, unsafe-code defects, or defects in foreign libraries. The practical security distinction and the need to assess exceptions and dependencies are consistent with CISA's memory-safety discussion [10]. C++ remains a legitimate choice where a validated numerical library, a toolchain, interoperability requirements or target-specific measurements outweigh that advantage. For a fresh, self-contained engine with no such demonstrated constraint, Rust is the verdict.
