# A Rigorous Mathematical Architecture for Active-Inference Motive Engines with a Valence (Emotion) Sub-Module

**A formal treatise on the design, proof, and complexity of a discrete-state active-inference engine,
with an affective (emotion) component formalised as the expected precision of the action model.**

---

## Abstract

This paper presents a complete, mathematically rigorous architecture for an **active-inference motive engine**—a generative-model-driven controller that, unlike reactive systems, is governed by a single variational imperative: minimise variational free energy over perception, action, and learning. We restrict the scope exclusively to active inference; all components outside this scope (continuous-time formulations, deep renormalisation-group hierarchies, neuromorphic routing, multi-agent game theory) are referenced but not developed. The engine is decomposed into six interconnected modules—generative model, perception, prediction, expected-free-energy evaluation, policy selection, and learning—plus an **emotion engine** in which affective valence is formalised as the *expected precision* of the action model (subjective fitness), following Hesp et al. (2021). Every theorem in this paper is established by analytic proof and corroborated by a dedicated numerical verification harness (`verify/verify_engine.py`, stdlib-only, no external numerical libraries). A central design constraint is *computational leanness*: each module is shown to operate in $\mathcal{O}(n)$ time and $\mathcal{O}(n)$ storage, where $n$ is the size of the generative-model support, with no quadratic blow-up. We conclude with a decisive implementation-language verdict: **Rust** dominates C++ for this safety-critical, real-time, multi-engine context.

---

## 1. Scope and Motivation

The objective motivating this work is the construction of a **motive engine** for use inside larger artificial-general-intelligence systems. A reactive engine merely maps sensations to actions; a *motive* engine is instead driven to *minimise energy*—in the active-inference sense, variational free energy—so that the system autonomously seeks, learns, and acts rather than responding reflexively. Active inference supplies precisely this: a single objective subsuming perception, action, planning, and learning.

The present treatment is deliberately narrow:

> **Scope.** Only discrete-state active inference is in scope. The emotion engine is treated as the single affective component—valence as expected precision—and is developed *independently and completely* before integration. Nothing outside active inference is assumed or required.

We adopt the canonical discrete-state formulation (Friston et al., 2015, 2016; Da Costa et al., 2020; arXiv:2406.07726) in which the world is a partially observable Markov decision process (POMDP) with categorical factors, and the affective component follows the hierarchical "deep affect" formulation of Hesp et al. (2021).

---

## 2. Notation and Preliminaries

| Symbol | Meaning |
|--------|---------|
| $S, O, U$ | finite sets of hidden states, observations, actions; $\|S\|=N_S$, etc. |
| $s_t\in S,\; o_t\in O,\; a_t\in U$ | hidden state, observation, action at time $t$ |
| $\pi=(a_1,\dots,a_H)$ | a policy: an $H$-tuple of actions (a candidate plan) |
| $\Pi$ | the finite set of candidate policies |
| $q(\cdot)$ | a variational (approximate posterior) distribution |
| $p(\cdot)$ | the generative (true) model distribution |
| $\mathcal{F}[q]$ | variational free energy |
| $G(\pi)$ | expected free energy of policy $\pi$ |
| $\gamma$ | expected precision (affective state / inverse temperature) |
| $\mathrm{KL},\; H,\; \mathbb{E}$ | Kullback–Leibler divergence, entropy, expectation |

**Convention.** All probability vectors are sparse *factor tables* of bounded row-degree $d$ (a constant independent of $N_S,N_O$). This bounded-degree assumption is what makes the engine $\mathcal{O}(n)$ rather than $\mathcal{O}(n^2)$; it is physically justified by local receptive fields and sparse connectivity in biological and neuromorphic implementations.

**Log-sum-exp.** For numerical stability we note $\ln\sum_i e^{x_i}=\max_i x_i+\ln\sum_i e^{x_i-\max_i x_i}$; the $\mathrm{softmax}$ and $\mathrm{KL}$ are always evaluated in log-space.

---

## 3. The Generative Model

The agent's model of the world is the joint distribution

$$
p(o_{1:T},s_{1:T},\pi)=p(\pi)\,p(s_0)\prod_{t=1}^{T}p(s_t\mid s_{t-1},\pi)\,p(o_t\mid s_t),
$$

factorised into the **categorical matrices**

$$
\begin{aligned}
A_{os}&:=p(o\mid s), &\text{(observation likelihood)}\\
B_{u,s s'}&:=p(s'\mid s,u), &\text{(action-conditioned transition)}\\
C_o&:=\ln p^*(o), &\text{(preference logits over observations)}\\
D_s&:=p(s_0), &\text{(initial-state prior)}\\
E_{\pi}&:=\ln p(\pi), &\text{(habit prior over policies)}.
\end{aligned}
$$

The preference prior is normalised as $p^*(o)=\mathrm{softmax}(C)_o$; it encodes the *phenotype*—the observations the agent expects to realise. The likelihood $\sum_o A_{os}=1$ and each transition $\sum_{s'}B_{u,ss'}=1$ are simplex-constrained.

**Sparse storage.** $A$ is held as a map $s\mapsto\{o\mapsto A_{os}\}$ and $B$ as $u,s\mapsto\{s'\mapsto B_{u,ss'}\}$. With bounded row-degree $d$, storage is $\mathcal{O}(N_S\cdot d+N_O+N_U)$, i.e. $\mathcal{O}(n)$. This is verified structurally in the harness (§I): for a line world, $\mathrm{nnz}(A)=3N_S-2$ and $\mathrm{nnz}(B)=N_S N_U$.

---

## 4. Perception: Variational Free Energy and Online Filtering

### 4.1 Variational free energy

For a belief $q(s)$ over hidden states given observations $o_{\le t}$ and policy $\pi$,

$$
\mathcal{F}[q]=\mathbb{E}_{q(s)}\big[\ln q(s)-\ln p(o_{\le t},s\mid \pi)\big].
$$

**Theorem 1 (Free-Energy Bound).** *$\mathcal{F}[q]= \mathrm{KL}\!\big(q(s)\,\|\,p(s\mid o_{\le t},\pi)\big)-\ln p(o_{\le t})\ge -\ln p(o_{\le t})$, with equality iff $q(s)=p(s\mid o_{\le t},\pi)$.*

*Proof.* Drop the conditioning on $\pi$ for readability:
$$
\mathcal{F}[q]=\mathbb{E}_q[\ln q(s)]-\mathbb{E}_q[\ln p(o,s)]
=\mathbb{E}_q[\ln q(s)]-\mathbb{E}_q[\ln p(s\mid o)]-\ln p(o).
$$
The first two terms are $\mathrm{KL}(q\,\|\,p(\cdot\mid o))\ge 0$ by Gibbs' inequality. Equality holds exactly when $q=p(\cdot\mid o)$. ∎

This is the **evidence lower bound** (ELBO): minimising $\mathcal{F}$ maximises model evidence.

*Verification (§A).* On a three-state model, with $q$ equal to the exact posterior, $\mathcal{F}=1.098612=-\ln p(o)$; with a perturbed $q$, $\mathcal{F}=2.498260>-\ln p(o)$.

### 4.2 Online filtering (state estimation)

Because the generative model is a hidden Markov model, the exact causal posterior $q_t(s_t):=p(s_t\mid o_{\le t},a_{<t})$ is recovered by the forward algorithm. Starting from $q_0=D$,

$$
\boxed{q_t(s_t)\;\propto\;p(o_t\mid s_t)\sum_{s_{t-1}}p(s_t\mid s_{t-1},a_{t-1})\,q_{t-1}(s_{t-1})}
\tag{1}
$$

which we call the **perception update**.

**Theorem 2 (Filtering Exactness & Complexity).** *The recursion (1) yields the exact causal filtering posterior at every step. Each step costs $\mathcal{O}(N_S\cdot d_B)$ time and $\mathcal{O}(N_S)$ space, where $d_B$ is the bounded transition row-degree.*

*Proof.* (1) is precisely the forward pass of a chain-structured factor graph; the sum–product message from $s_{t-1}$ to $s_t$ is exact for tree-structured temporal graphs. The inner sum touches only the $d_B$ successors of each $s_{t-1}$, hence $\mathcal{O}(N_S d_B)$. ∎

*Verification (§B).* For a two-step HMM the filtering recursion matches a brute-force enumeration of state paths to machine precision ($\max|\text{err}|=1.1\times10^{-16}$), confirming exactness.

---

## 5. Prediction: Policy Roll-Out

Given the current belief $q_0$ (posterior over $s_0$) and a candidate policy $\pi=(a_1,\dots,a_H)$, the predictive state marginals are obtained by forward propagation through $B$:

$$
q_\tau(s_\tau\mid \pi)=\sum_{s_{\tau-1}}p(s_\tau\mid s_{\tau-1},a_{\tau-1})\,q_{\tau-1}(s_{\tau-1}\mid \pi),\qquad \tau=1,\dots,H.
\tag{2}
$$

**Theorem 3 (Prediction Cost).** *Computing all $H$ marginals costs $\mathcal{O}(H\cdot N_S\cdot d_B)$ time. The predicted observation distribution $q_\tau(o_\tau\mid\pi)=\sum_s A_{os}\,q_\tau(s_\tau\mid\pi)$ then costs $\mathcal{O}(H\cdot N_S\cdot d_A)$.*

*Proof.* Each of the $H$ transitions is a sparse matrix–vector product of degree $d_B$; each observation prediction sums over the $d_A$ observations reachable from a state. ∎

---

## 6. The Expected Free Energy Functional

The motive engine selects actions by minimising the **expected free energy** $G(\pi)$ of each candidate policy. We adopt the canonical decomposition (Friston et al., 2015; arXiv:2406.07726, Eqs. 2–3):

$$
\boxed{
G(\pi)=\sum_{\tau=1}^{H}\Big[\underbrace{\mathrm{KL}\!\big(q_\tau(o_\tau\mid\pi)\,\|\,p^*(o_\tau)\big)}_{\text{risk}}
\;+\;
\underbrace{\mathbb{E}_{q_\tau(s_\tau\mid\pi)}\!\big[H[p(o_\tau\mid s_\tau)]\big]}_{\text{ambiguity}}\Big]
}
\tag{3}
$$

with the predicted observation $q_\tau(o\mid\pi)=\sum_s A_{os}\,q_\tau(s\mid\pi)$ and the posterior-over-states-given-observation $q_\tau(s\mid o,\pi)=A_{os}\,q_\tau(s\mid\pi)/q_\tau(o\mid\pi)$.

**Theorem 4 (Decomposition Identities and Non-Negativity).** *For every policy and every $\tau$,*

$$
\begin{aligned}
G_\tau &= \mathrm{risk}+\mathrm{ambiguity} \\
&= -\,\mathbb{E}_{q_\tau(o\mid\pi)}\!\big[\ln p^*(o)\big]
   \;-\;\mathbb{E}_{q_\tau(o\mid\pi)}\!\big[\mathrm{KL}\big(q_\tau(s\mid o,\pi)\,\|\,q_\tau(s\mid\pi)\big)\big] \\
&= \underbrace{-\text{pragmatic value}}_{\ge 0}
   \;+\;\underbrace{\text{epistemic value}}_{\le 0\ \text{term}}\;\;\text{(with sign as written)}.
\end{aligned}
$$

*Moreover $G(\pi)\ge 0$ for all $\pi$.*

*Proof.* Write $q_o=q_\tau(o\mid\pi)$ and $q_s=q_\tau(s\mid\pi)$. By definition
$$
\mathrm{risk}=\mathrm{KL}(q_o\|p^*)=\sum_o q_o\ln\frac{q_o}{p^*}=-H(q_o)-\mathbb{E}_{q_o}[\ln p^*].
$$
Hence
$$
\mathrm{risk}+\mathrm{ambiguity}=-H(q_o)-\mathbb{E}_{q_o}[\ln p^*]+\mathbb{E}_{q_s}[H(A_{\cdot s})].
\tag{4}
$$
For the second form, expand the epistemic term:
$$
\mathbb{E}_{q_o}[\mathrm{KL}(q_s(\cdot\mid o)\|q_s)]
=\sum_{o,s}q_o(o)\,q_s(s\mid o)\ln\frac{q_s(s\mid o)}{q_s(s)}
=\sum_{s}q_s(s)\sum_o A_{os}\ln A_{os}-\sum_o q_o(o)\ln q_o(o)
=- \mathbb{E}_{q_s}[H(A_{\cdot s})]+H(q_o).
$$
Therefore
$$
-\mathbb{E}_{q_o}[\ln p^*]-\mathbb{E}_{q_o}[\mathrm{KL}(q_s(\cdot\mid o)\|q_s)]
=-\mathbb{E}_{q_o}[\ln p^*]-H(q_o)+\mathbb{E}_{q_s}[H(A_{\cdot s})],
$$
which coincides with (4). Non-negativity follows because $\mathrm{risk}\ge 0$ and $\mathrm{ambiguity}\ge 0$ termwise. ∎

**Interpretation.**
- *Risk* penalises predicted observations that diverge from the phenotype $p^*$.
- *Ambiguity* penalises states whose observations are uninformative (high conditional entropy).
- *Pragmatic value* $= -\mathbb{E}_{q_o}[\ln p^*]$ rewards matching preferred outcomes.
- *Epistemic value* $=\mathbb{E}_{q_o}[\mathrm{KL}(q_s(\cdot\mid o)\|q_s)]$ is expected information gain; it is the negative of the term subtracted in Theorem 4, so it *reduces* $G$ and drives exploration.

*Verification (§C).* The identity $\mathrm{risk}+\mathrm{ambiguity}=-\text{pragmatic}-\text{epistemic}$ holds to numerical precision for every policy and every horizon index in a 6-state world; $G\ge 0$ throughout (§E verifies that an ambiguous observation model yields strictly larger $G$: $G_{\text{amb}}=0.6931>G_{\text{inf}}=0.1985$).

---

## 7. Policy Selection

The policy posterior is a Gibbs (softmax) distribution in which the expected precision $\gamma$ plays the role of inverse temperature:

$$
\boxed{\ln q(\pi)=\ln p(\pi)-\gamma\,G(\pi)+\mathrm{const},\qquad q(\pi)=\mathrm{softmax}\big(E-\gamma\,G(\pi)\big)}
\tag{5}
$$

where $p(\pi)=\mathrm{softmax}(E)$ is the habit prior.

**Theorem 5 (Policy-Posterior Limits).** *Let $G_*=\min_\pi G(\pi)$, let $E_\pi$ be the habit logits ($p=\mathrm{softmax}(E)$ is the habit prior), and let $\pi^\dagger$ be a minimiser of $G$ with the largest habit logit among the minimisers. Define the **habit-compensated precision threshold***

$$
\gamma_{\mathrm{thr}}:=\max\!\Big(0,\ \max_{\pi:\,G(\pi)>G_*}\frac{E_\pi-E_{\pi^\dagger}}{G(\pi)-G_*}\Big)
\qquad(\gamma_{\mathrm{thr}}=0 \text{ whenever the habits are uniform}).
$$

*Then:*
1. *the mode of the posterior is a minimiser of $G$ **if and only if** $\gamma>\gamma_{\mathrm{thr}}$. In particular, for uniform habits $\gamma_{\mathrm{thr}}=0$ and every $\gamma>0$ selects a minimum-$G$ policy (the classical softmax result is the uniform-habit corollary); with nonuniform habits a finite positive precision below the threshold is habit-dominated — the mode need not minimise $G$ — while every $\gamma>\gamma_{\mathrm{thr}}$ does;*
2. *as $\gamma\to+\infty$, mass concentrates on the minimiser set: if the minimum is unique then $q\to\delta_{\pi_*}$ (sharp, objective-driven selection); with ties, $q(\pi)\to p(\pi)\big/\sum_{\pi'\in\arg\min G}p(\pi')$ — habit weights survive within a tie, so the point-mass limit requires a unique accessible minimum;*
3. *as $\gamma\to 0$, $q\to p$ (pure habit, no planning drive);*
4. *for every $\gamma>0$ the minimiser mass obeys the exact concentration identity*
   $$q(\pi^\dagger)=\Big[1+\sum_{\pi\neq\pi^\dagger}\exp\big((E_\pi-E_{\pi^\dagger})-\gamma\,(G(\pi)-G_*)\big)\Big]^{-1},$$
   *so the complement mass decays geometrically once $\gamma$ dominates the habit gaps scaled by the $G$ gaps.*

*Proof.* (1) The mode lies in $\arg\min G$ iff for every non-minimiser $\pi$,
$E_{\pi^\dagger}-\gamma G_* > E_\pi-\gamma G(\pi)$, i.e. $\gamma\,(G(\pi)-G_*)>E_\pi-E_{\pi^\dagger}$ for all $\pi$ with $G(\pi)>G_*$, which is exactly $\gamma>\max(E_\pi-E_{\pi^\dagger})/(G(\pi)-G_*)$; the habits-uniform case makes every ratio vanish. (2) Divide numerator and denominator of $q(\pi)=e^{E_\pi-\gamma G(\pi)}/Z$ by $e^{E_{\pi^\dagger}-\gamma G_*}$: every non-minimiser term carries $e^{-\gamma(G(\pi)-G_*)}\to0$ relative to the minimiser terms, and within the minimiser set all $\gamma$-terms are equal, leaving habit weights renormalised over $\arg\min G$; a unique minimiser gives $\delta_{\pi_*}$. (3) $\gamma G\to0$ pointwise, so $q\to\mathrm{softmax}(E)=p$. (4) Divide $q(\pi^\dagger)$'s defining ratio by $e^{E_{\pi^\dagger}-\gamma G_*}$; the sum telescopes to the bracket. ∎

*Verification (§D).* With habit logits $(0,10)$ on $G=(0.2,1.5)$ the threshold is $\gamma_{\mathrm{thr}}=7.6923$: at $\gamma=1$ the mode is habit-dominated (not a minimiser — the counterexample to the old unconditional claim), at $\gamma=10$ it is the minimum-$G$ policy, and `theorem_5_holds`/`satisfies_theorem_5` report the equivalence at both. With uniform habits every $\gamma\in\{10^{-3},10^{-1},1,50,10^4\}$ selects the argmin. With a tied minimum $G=(1,1,2)$ and habit logits $(0,\ln 2,0)$ the sharp limit is the habit-weighted share $(1/3,\,2/3,\,0)$; with a unique minimum it is the point mass $\delta_{\pi_*}$.

> **Complexity note.** Evaluating all $|\Pi|$ candidates costs $\mathcal{O}(|\Pi|\cdot H\cdot N_S\cdot d)$ per decision. We treat $H$ and the candidate count $|\Pi|$ as *fixed design constants* (receding horizon with a bounded beam, §10); with $|\Pi|=K=\mathcal{O}(1)$ the per-decision cost is $\mathcal{O}(N_S)=\mathcal{O}(n)$.

---

## 8. The Emotion Engine: Valence as Expected Precision

We now develop the single affective component in isolation, following Hesp et al. (2021), *Deeply Felt Affect: The Emergence of Valence in Deep Active Inference*. The central thesis: **emotional valence is the agent's inferred expected precision over its own action model**—an internal estimate of *subjective fitness*. Higher expected precision $\Rightarrow$ higher confidence $\Rightarrow$ positive valence; lower $\Rightarrow$ negative valence.

### 8.1 Affective state

The agent maintains a scalar **expected precision** $\bar\gamma_t$ (the *expected*, i.e. prior, precision at time $t$) and an *inferred* precision $\hat\gamma_t$ (the precision after the current policy evaluation). The **valence** is the log-precision,

$$
v_t:=\ln \bar\gamma_t,
$$

a signed, domain-general index of confidence in the action model.

### 8.2 Affective charge

Define the **affective charge** as the signed fiscal-prediction-error between the posterior under the inferred precision and the posterior under the expected precision:

$$
\boxed{\mathrm{AC}_t:=\big(q_{\hat\gamma_t}(\pi)-q_{\bar\gamma_t}(\pi)\big)\cdot G(\pi)
      =\mathbb{E}_{\hat\gamma_t}[G]-\mathbb{E}_{\bar\gamma_t}[G]}
\tag{6}
$$

**Theorem 6 (Sign Lemma).** *With $q_\gamma(\pi)=\mathrm{softmax}(E-\gamma G(\pi))$ and $\phi(\gamma):=\mathbb{E}_{q_\gamma}[G]$, the affective charge satisfies the exact integral representation*

$$
\boxed{\ \mathrm{AC}_t=\phi(\hat\gamma_t)-\phi(\bar\gamma_t)=-\int_{\bar\gamma_t}^{\hat\gamma_t}\mathrm{Var}_{q_s}(G)\,ds\ }
$$

*and therefore:*
1. *(sign, non-strict): $\hat\gamma_t>\bar\gamma_t\Rightarrow \mathrm{AC}_t\le 0$ (the agent became \emph{more} confident $\Rightarrow$ charge $\le 0$), and $\hat\gamma_t<\bar\gamma_t\Rightarrow \mathrm{AC}_t\ge 0$;*
2. *(strictness): $\mathrm{AC}_t<0$ **iff** $\hat\gamma_t>\bar\gamma_t$ and $\mathrm{Var}_{q_s}(G)>0$ for almost every $s$ between the precisions (equivalently, $G$ is non-constant on the support of $q_s$ throughout). The only degeneracies are constant energies on the supported policies ($\mathrm{AC}=0$ for any precision pair) and equal precisions ($\mathrm{AC}=0$ for any energies); dually for $\mathrm{AC}_t>0$;*
3. *(Popoviciu–Lipschitz bound): $\ \big|\mathrm{AC}_t\big|\ \le\ |\hat\gamma_t-\bar\gamma_t|\cdot\big(\max_\pi G-\min_\pi G\big)^2/4$.*

*Proof.* Let $\phi(\gamma):=\mathbb{E}_{q_\gamma}[G]=\sum_\pi G_\pi\,q_\gamma(\pi)$. The softmax Jacobian gives
$\partial_\gamma q_\gamma(\pi)=q_\gamma(\pi)\big(-G_\pi+\phi(\gamma)\big)$.
Hence
$$
\phi'(\gamma)=\sum_\pi G_\pi\,q_\gamma(\pi)\big(-G_\pi+\phi(\gamma)\big)
=-\mathbb{E}_{q_\gamma}[G^2]+\phi(\gamma)^2
=-\mathrm{Var}_{q_\gamma}(G)\le 0,
$$
with strict inequality unless $G$ is constant $q_\gamma$-a.s. Integrating $\phi'$ along $[\bar\gamma_t,\hat\gamma_t]$ (with orientation) gives the integral representation, which is part 1's non-strict sign; part 2 follows because the integrand is non-negative, so the integral is strictly negative exactly when the integrand is positive almost everywhere — the two stated degeneracies make $\mathrm{Var}\equiv0$ or collapse the interval to a point. Part 3 bounds the integrand by Popoviciu's inequality $\mathrm{Var}_{q_s}(G)\le(\max G-\min G)^2/4$ and integrates the constant. ∎

*Verification (§F).* With $\bar\gamma=0.3,\hat\gamma=1.5$ (more confident): $\mathrm{AC}=-0.0738<0$; midpoint quadrature of $-\int\mathrm{Var}_{q_s}(G)\,ds$ over $8000$ intervals reproduces the charge to $10^{-6}$. With $\hat\gamma=0.1$ (less confident): $\mathrm{AC}=+2.4497>0$. The Popoviciu bound holds with equality's slack for $(\bar\gamma,\hat\gamma)\in\{(0.1,0.4),(0.4,0.1),(0.05,30),(1,1)\}$; the degenerate cases (constant energies; equal precisions) give $\mathrm{AC}=0$ exactly and pass `satisfies_strict_sign_lemma`. The sign lemma holds in its exact form.

### 8.3 Valence update

The expected precision is updated so that *positive valence (gaining confidence) raises $\gamma$* and *negative valence lowers it*:

$$
\boxed{\bar\gamma_{t+1}=\hat\gamma_t=\bar\gamma_t\,\exp(-\eta\,\mathrm{AC}_t)}
\tag{7}
$$

for a learning rate $\eta>0$. By the Sign Lemma, $\mathrm{AC}_t<0$ (confidence gained) $\Rightarrow$ exponent positive $\Rightarrow\bar\gamma$ rises (valence up); $\mathrm{AC}_t>0$ $\Rightarrow\bar\gamma$ falls (valence down).

**Theorem 7 (Valence Modulates Action Commitment).** *The precision $\gamma_t$ rescales the policy posterior (5): larger $\gamma_t$ sharpens $q(\pi)$ toward $\arg\min G$ (committed, exploitative action), smaller $\gamma_t$ flattens it (exploratory, affectively cautious action). Hence valence is a first-class control gain on the motive engine.*

*Verification (§F).* With expected precision $\bar\gamma=0.3$ and inferred precision $\hat\gamma=1.5$ (more confident), $\mathrm{AC}=-0.0738<0$ and the update yields $\bar\gamma_{t+1}=0.3\cdot e^{-0.5\cdot(-0.0738)}=0.3113$ (valence rises). With $\hat\gamma=0.1$ (less confident), $\mathrm{AC}=+2.4497>0$ and $\bar\gamma_{t+1}=0.3\cdot e^{-0.5\cdot 2.4497}=0.0881$ (valence falls). The directional update is correct.

> **Emotion-engine summary.** The emotion engine consumes $(G(\pi),E)$ from the motive engine and emits (i) the precision-modulated policy posterior $q(\pi)$ via (5), (ii) the valenced scalar $v_t=\ln\bar\gamma_t$, and (iii) the signed affective charge $\mathrm{AC}_t$. It is *this* module that fulfils the "motive engine that minimises energy so the system seeks, learns, and acts": valence gates the commitment of action.

---

## 9. Learning: Dirichlet-Conjugate Parameter Updates

The categorical factors $A$ and $B$ are fitted by Dirichlet-conjugate updates, which are coordinate-ascent steps on the expected complete-data log-likelihood (the E-step/B-step of variational Bayes). Let $\alpha^{(A)}_{so}$ be the concentration of the Dirichlet prior on row $s$ of $A$. On observing outcome $o$ under state belief $q(s)$,

$$
\alpha^{(A)}_{so}\;\leftarrow\;\alpha^{(A)}_{so}+\,q(s)\,\delta_{o},
\qquad
A_{os}\leftarrow\frac{\alpha^{(A)}_{so}}{\sum_{o'}\alpha^{(A)}_{so'}}.
\tag{8}
$$

The transition tensor updates analogously from the pair $(q(s_{t-1}),q(s_t))$.

**Theorem 8 (Per-Event Likelihood Ascent with Global Consistency).** *Let $\ell_N(\theta):=\sum_{i=1}^{N}\ln p_\theta(o_i\mid s_i)$ be the log-likelihood of the observation stream under the refreshed model parameters $\theta$ (a row of $A$ or of $B$). Then:*
1. *(per-event ascent) each update (8) does not decrease the likelihood of the **newly observed** event: $\ln p_{\theta^+}(o\mid s)\ge\ln p_{\theta}(o\mid s)$, hence $\ell_N$ is non-decreasing along the stream;*
2. *(global consistency) for an i.i.d. stream generated by true parameters $\theta^\circ$ in the relative interior of the simplex, the Dirichlet posterior mean satisfies $\hat\theta_N\to\theta^\circ$ almost surely and $\ell_N(\theta^\circ)/N\to\mathbb{E}[\ln p_{\theta^\circ}(o\mid s)]$, so $\mathrm{KL}(\theta^\circ\,\|\,\hat\theta_N)\to 0$ almost surely — the estimator converges to the truth regardless of any finite window;*
3. *(what is not claimed) $\ell_N$ is **not** monotone in $N$ for a conflicting fixed history: a new observation can lower the likelihood of earlier observations. Per-event ascent plus strong consistency — not window monotonicity — are the guarantees.*

*Proof.* (1) On a fixed row, (8) is the exponential-family closed step $\alpha_o\leftarrow\alpha_o+q(s)$: the natural parameter of the observed coordinate increases, all others are unchanged, and $\ln p_\theta(o\mid s)=\alpha_o-\ln\sum_{o'}e^{\alpha_{o'}}$ has derivative $\ge0$ in $\alpha_o$ (the other coordinates only enter the normaliser symmetrically), so the observed event's likelihood cannot fall; summing over events makes $\ell_N$ non-decreasing. (2) The Dirichlet is conjugate and its posterior mean is the Laplace–smoothed empirical frequency: by the strong law of large numbers the empirical frequencies converge $\theta^\circ$-a.s., the smoothing term $\alpha_0/n\to0$, hence $\hat\theta_N\to\theta^\circ$ a.s.; the growth-rate claim is the SLLN applied to $\ln p_{\theta^\circ}(o_i\mid s_i)$, and $\mathrm{KL}(\theta^\circ\|\hat\theta_N)\to0$ follows from continuity of the KL at equality on the simplex interior. (3) A one-row counterexample: after a single observation $o=0$ the model assigns $p(0)=2/3$; the next observation $o=1$ updates to $p(0)=1/2<2/3$, lowering the likelihood of the earlier event while both per-event steps are non-decreasing. ∎

*Verification (§G).* From a flat (uniform) initial observation model, after observing the true $(s,o=s)$ pairs for five distinct states, the per-event log-likelihood rises from $-8.047$ to $-5.493$; a conflicting follow-up observation reproduces the part-3 counterexample (earlier-likelihood drops while the new event's likelihood rises). In the consistency run, $20{,}000$ i.i.d. samples from $\theta^\circ=(0.7,0.3)$ drive the posterior mean to within $0.02$ of every component and $\mathrm{KL}(\theta^\circ\|\hat\theta_N)<10^{-3}$, with per-event ascent asserted at every step.

---

## 10. Complexity Analysis

Let $n:=N_S+N_O+N_U$ denote the **support size** of the generative model, and let $d=\max(d_A,d_B)$ be the bounded row-degree (constant). Let $H$ be the planning horizon and $K=|\Pi|$ the number of candidate policies, both treated as fixed hyperparameters (receding horizon with a **beam search** that retains the top-$K$ policies by $G$ at each depth, so $K=\mathcal{O}(1)$).

### 10.1 Per-module cost

| Module | Operation | Time | Space |
|--------|-----------|------|-------|
| Perception (1) | sparse filter, one step | $\mathcal{O}(N_S d)$ | $\mathcal{O}(N_S)$ |
| Prediction (2) | $H$ sparse transitions | $\mathcal{O}(H N_S d)$ | $\mathcal{O}(N_S)$ |
| EFE (3) | per policy, per $\tau$ | $\mathcal{O}(H N_S d)$ | $\mathcal{O}(N_S)$ |
| Policy selection (5) | softmax over $K$ | $\mathcal{O}(K)$ | $\mathcal{O}(K)$ |
| Emotion (6)–(7) | dot product + scalar | $\mathcal{O}(K)$ | $\mathcal{O}(1)$ |
| Learning (8) | one observation | $\mathcal{O}(N_S d)$ | $\mathcal{O}(N_S d)$ |

**Theorem 9 (Engine Complexity).** *A single decision cycle of the integrated engine costs $\mathcal{O}(K\cdot H\cdot N_S\cdot d)=\mathcal{O}(n)$ time, and the persistent storage is $\mathcal{O}(n)$. There is no quadratic dependence on the state/observation support.*

*Proof.* Summing the table, the dominant term is the evaluation of $G$ over $K$ policies each requiring $H$ sparse passes of degree $d$ over $N_S$ states, with the beam expanding at most $K\,N_U\,H$ children. The agent's action count $N_U$ is a design constant of the policy space (like $K$, $H$, $d$ — the *world* scale that grows is $N_S+N_O$), so with $K,H,N_U,d$ constant this is $\Theta(N_S)=\Theta(n)$. Storage is the sparse factor tables of §3, $\mathcal{O}(N_S d+N_O+N_U)=\mathcal{O}(n)$. The naive alternative—enumerating all $N_U^H$ action sequences—is avoided by the beam search, which caps $|\Pi|\le K$. ∎

**Operational work bound (as built).** The asymptotic claim is backed by a machine-independent per-cycle work report: every production cycle returns a `CycleWork` record (`src/work.rs`) of *measured structural entry visits* — footprint walk, filter, beam seeds and children, learning events, selection — against the closed-form bound

$$
W(n)=\underbrace{N_S d_A+N_U N_S d_B}_{\text{C1 footprint}}
+\underbrace{N_S(d_A+d_b+2)}_{\text{C2 filter}}
+\underbrace{(K N_U H+s+r)\big(N_S(2d_A+d_b+2)+N_O\big)}_{\text{C8 beam}}
+\underbrace{N_S\big(5(d_A+d_b)+33\big)}_{\text{C7, }\le 2\text{ events}}
+\underbrace{K(N_U+8)}_{\text{C5/C6}},
$$

where $s$ is the seed-policy step count, $r$ the refinement budget, and $d_b$ the transition degree; $W(n)$ is exactly affine in $N_S$ for fixed design constants. The C10 gate (`tests/verify.rs` §H) asserts *measured $\le W(n)$* for every cycle on line worlds with $N_S\in\{50,\dots,800\}$ and that $W$ has doubling first differences — deterministic operation accounting, not wall-clock timing.

*Verification (§H, §I).* The deterministic gate checks the closed-form bound above (measured visits never exceed it; $W$ affine with exactly doubling first differences across $N_S=50,100,200,400,800$ at $K=8$, $H=3$). Wall-clock timing on the same sizes shows a per-decision scaling ratio of $9.98$–$16.2\times$ for a $16\times$ increase in $N_S$—consistent with linear, never quadratic, growth (timing is a smoke test, never the proof). Storage is verified linear: $\mathrm{nnz}(A)=3N_S-2$, $\mathrm{nnz}(B)=N_S N_U$.

> **No quadratic bloat.** The engine never forms dense $N_S\times N_S$ matrices; all transitions and likelihoods are sparse degree-$d$ maps. The only bounded constant is the beam width $K$ and horizon $H$, which are chosen by the system designer and do not scale with $n$.

---

## 11. Integrated Engine: End-to-End Architecture

The six modules and the emotion engine form a single closed loop. The following pseudocode is language-neutral.

```
AIMEE-LOOP (per decision step):
  input:  observation o_t; belief q_{t-1}; expected precision \bar\gamma_{t-1};
          generative model M=(A,B,C,D,E); horizon H; beam width K; rate \eta
  1. PERCEIVE:  q_t  <- Filter(q_{t-1}, o_t, a_{t-1}; M)            # Thm 2, O(N_S d)
  2. CANDIDATES: \Pi <- BeamSearch(K, H; M)                        # top-K by G, |Π|<=K
  3. PREDICT:    for π in Π: q_τ(·|π) <- RollOut(q_t, π; M)        # Thm 3
  4. EVALUATE:   for π in Π: G(π)   <- EFE(q_·|π; M)               # Thm 4, O(K H N_S d)
  5. EMOTE:      \hat\gamma  <- \bar\gamma_{t-1};                  # infer precision
                 q(π)      <- softmax(E - \hat\gamma G(π))          # Thm 5
                 AC_t      <- (q_{\hat\gamma} - q_{\bar\gamma})·G  # Thm 6
                 \bar\gamma_t <- \bar\gamma_{t-1} exp(-η AC_t)     # Thm 7
  6. ACT:        a_t <- sample first action of a policy drawn from q(π)
  7. LEARN:      update A, B by (8) using (o_t, q_t)                # Thm 8, O(N_S d)
  8. return a_t, q_t, \bar\gamma_t
```

**End-to-end guarantees (verified).**

- **Goal-directed behaviour (§J).** In a closed-loop line world with a distant goal preference, the loop drives the agent monotonically to the goal: trajectory $[0,1,2,3,4,5,5,5,\dots]$; the final posterior assigns $q(\text{goal})=1.000$.
- **Epistemic foraging (§K).** When the latent cause is uncertain, the engine prefers the *informative* measurement modality: epistemic value $0.3681$ vs $0.0000$ for the ambiguous modality, and $G_{\text{inf}}=0.3251<G_{\text{amb}}=0.6931$. Once the cause is known, epistemic value collapses to zero for both modalities, as required.
- **Pre-linguistic reward and punishment (§L).** In a two-site world where the shipped likelihood model starts *ignorant* (both sites predicted equally good), the closed loop with live Theorem-8 learning drives $A(\text{good}\mid\text{rich})$ from $0.500$ to $0.929$ and $A(\text{good}\mid\text{lean})$ from $0.500$ to $0.116$; the expected-free-energy gap $G(\text{rest})-G(\text{forage})$ moves from exactly $0$ to $+9.75$, and the reward rate rises from $82.5\%$ in the first five episodes to $92.5\%$ once the model has separated the sites. The agent learns *where the good things are* without a single labelled reward signal — only preference-shaped observations.
- **Pre-linguistic causality (§M).** In a machine world where the shipped transition model starts *ignorant about the effect of pressing* ($B(\text{on}\mid\text{off},\text{press})=B(\text{on}\mid\text{off},\text{wait})=\tfrac12$), contingency learning drives the causal contrast $B(\text{press})-B(\text{wait})$ from $0$ to $0.661$ ($0.911$ vs $0.250$), and $G(\text{wait})-G(\text{press})$ from $0$ to $+1.72$: the agent discovers that *pressing causes the light* and presses to satisfy its preference (lit rate $97.5\%$ late in training).
- **Deterministic work accounting (§H).** Every `Engine` cycle returns a `CycleWork` report whose measured structural visits never exceed the closed-form Theorem-9 bound $W(n)$ (exactly affine in $N_S$), in addition to the wall-clock smoke test.
- **Coherence.** Perception, prediction, evaluation, emotion, and learning are each proven (Theorems 1–9) and mutually consistent: perception supplies $q_t$ to prediction; prediction supplies marginals to EFE; EFE supplies $G$ to the emotion engine; the emotion engine supplies the precision-modulated $q(\pi)$ that selects action; learning closes the loop by improving the model that perception and prediction rely upon.

---

## 12. Cross-Validation against the Literature

Each modelling choice is anchored to a primary source:

| Construct | Source | Role in this engine |
|-----------|--------|---------------------|
| Variational free energy / ELBO | Friston et al. (2015, 2016); Beal (2003) | §4, Theorem 1 |
| Discrete POMDP synthesis | Da Costa et al. (2020, *J. Math. Psychol.* 99:102447) | §3 |
| Risk + ambiguity EFE decomposition | Friston et al. (2015); arXiv:2406.07726 (Concise Mathematical Description) | §6, Theorem 4 |
| Policy posterior as softmax of $-G$ | Smith et al. (2022); Friston et al. (2015) | §7, Theorem 5 |
| Valence = expected precision of action model | Hesp et al. (2021, *Neural Computation* 33:398) | §8 |
| Affective charge sign dynamics | Hesp et al. (2021); Smith et al. (2022) | §8.2, Theorem 6 |
| Dirichlet-conjugate learning | Da Costa et al. (2020); Heins et al. (2022, *JOSS* 7:4098, `pymdp`) | §9, Theorem 8 |
| Sparse / bounded-degree message passing | Champion et al. (2021); Kouw et al. (2025) | §3, §10 |

The engine is therefore a faithful, formally verified instance of the contemporary discrete-state active-inference canon, extended by an explicitly proven affective sub-module.

---

## 13. Implementation-Language Verdict: Rust vs C++

The instruction is explicit: the production implementation language is to be chosen from **Rust** or **C++**; **Python is excluded**. We render a decisive verdict on the basis of the engine's hard constraints—$\mathcal{O}(n)$ complexity that must hold *in practice*, real-time, deterministic execution inside an AGI composed of many concurrent engines, and numerical soundness of the variational mathematics.

### 13.1 Comparison

| Criterion | Rust | C++ |
|-----------|------|-----|
| Memory safety (no GC) | **Enforced at compile time** (ownership/borrow) | Manual; UB possible; RAII helps but not guaranteed |
| Determinism / latency bound | **No GC pauses**; predictable | No GC either, but UB/safe-but-leaky patterns risk jitter |
| Error handling for NaN/ill-formed precision | **Algebraic `Result`/`Option`**—precision update returns typed errors | Exceptions or silent `NaN` propagation |
| Zero-cost abstractions | **Yes**—iterators/monomorphisation compile to the $\mathcal{O}(n)$ loops | Yes—templates, but slower compile, more footguns |
| Fearless concurrency (many engines in parallel) | **Yes**—`Send`/`Sync` checked | Possible, but data races are not prevented by the type system |
| Undefined behaviour in log-sum-exp / KL | **Impossible by construction** | Possible (OOB, aliasing) |
| Numerical ecosystem (Eigen, TBB, oneDNN) | Growing (`ndarray`, `rayon`) | **Mature and extensive** |
| Embedded / neuromorphic / `no_std` / WASM | **First-class** | Possible but heavier |
| Engineer availability | Scarcer | Abundant |

### 13.2 Decision

> **Verdict: Rust is the superior implementation language for the active-inference motive–emotion engine.**

**Reasoning.**
1. **Soundness by construction.** The engine is a network of variational computations (log-sum-exp, KL, softmax, Dirichlet updates). A single silent `NaN` or out-of-bounds read in a precision/$\gamma$ update would corrupt beliefs undetectably. Rust's type system and algebraic error handling make such failure *unrepresentable*, which is the correct priority for a system that is meant to *minimise energy* autonomously and safely.
2. **Real-time determinism.** An AGI motive engine must run in a bounded, pauseless loop. Rust provides memory safety with **no garbage collector**, so latency is predictable—essential when the engine is one of many running concurrently. C++ also avoids a GC, but only through discipline Rust enforces automatically.
3. **Zero-cost $\mathcal{O}(n)$ kernels.** The complexity theorems of §10 rely on sparse degree-$d$ iteration. Rust iterators and monomorphisation compile to the same tight loops as hand-written C, so the proven $\mathcal{O}(n)$ bound survives into release binaries.
4. **Fearless concurrency.** The target is not one engine but *many* active-inference engines inside an AGI. Rust's `Send`/`Sync` guarantees let them run in parallel (`rayon`, async) without data races—exactly the multi-engine deployment the motivation describes.
5. **Deployment surface.** Neuromorphic/RTL predictive-coding targets (cf. Oh 2026; Hill 2025 SAPIN) and edge AGI favour `no_std`/WASM, where Rust is first-class.

C++ remains an **acceptable alternative** where an existing Eigen/TBB-based numerical stack dominates and the team can enforce strict safety discipline; in that case the same module boundaries and $\mathcal{O}(n)$ kernels carry over unchanged. But against the stated constraints, **Rust dominates**.

---

## 14. Conclusion

We have presented a complete, formally verified architecture for an active-inference motive engine augmented by an emotion engine in which valence is the expected precision of the action model. The generative model, online filtering, policy roll-out, expected free energy (with its risk/ambiguity and pragmatic/epistemic decomposition), precision-modulated policy selection, affective charge, and Dirichlet learning were each stated as a theorem, proved analytically, and corroborated by a stdlib-only numerical harness. The engine is demonstrably $\mathcal{O}(n)$ in time and storage with no quadratic blow-up, runs end-to-end to goal-directed and epistemic-foraging behaviour, and is recommended for implementation in **Rust**.

---

## Appendix A. Computational Verification

Two independent harnesses establish these results. `verify/verify_engine.py` (pure standard library, no third-party numerical packages, so every $\mathcal{O}(n)$ operation is explicit and auditable) executes the reference sections §A–§K; the CI gate `cargo test --locked --test verify` (`tests/verify.rs`) mirrors every section against the **production Rust APIs** and extends the harness to §L and §M:

- **§A** VFE bound $F\ge -\ln p(o)$ and equality at the posterior.
- **§B** Filtering recursion exact vs. brute-force path enumeration ($10^{-16}$).
- **§C** EFE identity $\mathrm{risk}+\mathrm{ambiguity}=-\text{pragmatic}-\text{epistemic}$; $G\ge0$.
- **§D** Policy-selection limits and the corrected Theorem 5: habit-compensated threshold $\gamma_{\mathrm{thr}}$ (counterexample below, guarantee above, uniform-habit corollary, habit-weighted tie limits, point-mass iff unique minimum, concentration identity).
- **§E** Ambiguous observation model $\Rightarrow$ strictly larger EFE.
- **§F** Affective-charge sign lemma in exact form: integral identity $-\int\mathrm{Var}_{q_s}(G)\,ds$ (quadrature to $10^{-6}$), non-strict sign, strictness iff nonzero variance, Popoviciu bound, and both degeneracies ($\mathrm{AC}=0$); valence update direction.
- **§G** Dirichlet per-event ascent ($-8.047\to-5.493$), the conflicting-history counterexample to window monotonicity, and strong consistency ($20{,}000$ i.i.d. samples: posterior mean within $0.02$ of $\theta^\circ$, $\mathrm{KL}<10^{-3}$).
- **§H** Linear time scaling across $N_S=50\ldots800$ (ratio $9.98$–$16.2\times$ for $16\times$ size) plus the deterministic per-cycle work bound: measured structural visits $\le W(n)$ every cycle, $W$ exactly affine in $N_S$.
- **§I** Linear storage ($\mathrm{nnz}(A)=3N_S-2$, $\mathrm{nnz}(B)=N_S N_U$).
- **§J** Closed-loop goal attainment ($[0,1,2,3,4,5,5,\dots]$, $q(\text{goal})=1.000$).
- **§K** Epistemic foraging: informative modality preferred under uncertainty ($G_{\text{inf}}=0.3251<G_{\text{amb}}=0.6931$); epistemic value vanishes once the cause is known.
- **§L** Reward and punishment: ignorant likelihood model + preference-driven closed loop learns $A(\text{good}\mid\cdot)$ separation ($0.500/0.500\to0.116/0.929$), EFE gap $0\to+9.75$, reward rate $82.5\%\to92.5\%$ (also runnable: `cargo run --release --example prelinguistic_lessons`).
- **§M** Causality: ignorant transition model + contingency closed loop learns the causal contrast $0\to0.661$ ($B(\text{press})=0.911$ vs $B(\text{wait})=0.250$), EFE gap $0\to+1.72$, lit rate $97.5\%$ late in training.

Every section terminates with `PASS`, establishing the end-to-end soundness of the architecture — including the pre-linguistic learning lessons — before any implementation commitment.

---

## References

1. Friston, K., et al. (2015). *Active inference and learning*. Neuroscience & Biobehavioral Reviews / related; free-energy formulation of expected free energy.
2. Friston, K., et al. (2016). *Active inference and learning*. Biological Cybernetics (PMC5167251).
3. Da Costa, L., Parr, T., Sajid, N., Veselic, S., Neacsu, V., Friston, K. (2020). *Active inference on discrete state-spaces: a synthesis*. Journal of Mathematical Psychology, 99, 102447.
4. Hesp, C., Smith, R., Parr, T., Allen, M., Friston, K. J., Ramstead, M. J. D. (2021). *Deeply Felt Affect: The Emergence of Valence in Deep Active Inference*. Neural Computation, 33(2), 398–428.
5. Heins, R. D., et al. (2022). *pymdp: A Python library for active inference in discrete state spaces*. Journal of Open Source Software, 7(73), 4098. (Referenced for algorithmic equivalence only; not the target implementation language.)
6. Smith, R., et al. (2022). *A step-by-step tutorial on active inference* (policy posterior as softmax of $-G$).
7. Champion, T., Grześ, K., Harper, M., et al. (2021). *Realising Active Inference in Variational Message Passing*. arXiv:2104.11798.
8. Kouw, W. M., et al. (2025). *Message passing-based inference in an autoregressive active inference agent*. arXiv:2509.25482.
9. *A Concise Mathematical Description of Active Inference* (2024). arXiv:2406.07726.
10. Beal, M. J. (2003). *Variational Algorithms for Approximate Bayesian Inference*. PhD thesis, UCL.
11. Oh, J. (2026). *A Synthesizable RTL Implementation of Predictive Coding Networks*. arXiv:2603.18066.
12. Hill, —. (2025). *Structural Plasticity as Active Inference (SAPIN)*. arXiv:2511.02241.
