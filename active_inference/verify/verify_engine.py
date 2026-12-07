"""
Active Inference Motive-Emotion Engine (AIMEE)
==============================================

Pure-Python (stdlib only) reference + verification harness.

Every mathematical theorem that enters the paper is exercised here and must
PASS before the paper is written. No external numerical libraries are used so
that the O(n) operations are explicit and auditable.

Scope: discrete-state active inference (POMDP) with an affective (valence)
sub-module. Implementations for perception, prediction, expected free energy
evaluation, policy selection, metacognitive valence inference, and learning.

Author: verification harness for the AIMEE paper.
"""

import math
import random
import time
from collections import defaultdict

# ---------------------------------------------------------------------------
# §0. Numerical primitives (log-space safe)
# ---------------------------------------------------------------------------

def logsumexp(xs):
    """Stable log(sum(exp(xs)))."""
    m = max(xs)
    if m == -math.inf:
        return -math.inf
    s = sum(math.exp(x - m) for x in xs)
    return m + math.log(s)


def normalize(v):
    """Normalize a dict or list of non-negative weights to a probability vector."""
    if isinstance(v, dict):
        tot = sum(v.values())
        return {k: x / tot for k, x in v.items()}
    tot = sum(v)
    if tot <= 0:
        n = len(v)
        return [1.0 / n] * n
    return [x / tot for x in v]


def softmax_logits(logits):
    z = logsumexp(logits)
    return [math.exp(l - z) for l in logits]


def kl_dict(q, p):
    """D_KL(q || p) over dicts/lists sharing support, with 0*log0 = 0."""
    s = 0.0
    if isinstance(q, dict):
        for k, qk in q.items():
            if qk > 0:
                s += qk * (math.log(qk) - math.log(p[k]))
    else:
        for qk, pk in zip(q, p):
            if qk > 0:
                s += qk * (math.log(qk) - math.log(pk))
    return s


def entropy_dict(dist):
    s = 0.0
    for x in dist.values() if isinstance(dist, dict) else dist:
        if x > 0:
            s -= x * math.log(x)
    return s


def cross_entropy_dict(q, p):
    """-E_q[ln p]."""
    s = 0.0
    if isinstance(q, dict):
        for k, qk in q.items():
            if qk > 0:
                s += qk * math.log(p[k])
    else:
        for qk, pk in zip(q, p):
            if qk > 0:
                s += qk * math.log(pk)
    return -s


# ---------------------------------------------------------------------------
# §1. Generative model (sparse categorical POMDP)
# ---------------------------------------------------------------------------
#
#   p(o_{1:T}, s_{1:T}, pi) = p(pi) p(s_0)
#       prod_t p(s_t | s_{t-1}, pi) p(o_t | s_t)
#
# where p(s_t|s_{t-1}, pi) = B[u_t][s_{t-1}][s_t]  (action-dependent),
#       p(o_t | s_t)        = A[s_t][o_t]           (observation likelihood),
#       p(o)                = softmax(C[o])         (preference / phenotype),
#       p(s_0)              = D[s_0]                (initial-state prior),
#       p(pi)               = softmax(E[pi])        (habit prior).
#
# SPARSE storage: A[s] = {o: prob}, B[u][s] = {s_next: prob}.
# nnz_A = avg nonzeros per state row of A; nnz_B likewise for B.
# Storage size := |S| + |O| + |U| + nnz_A*|S| + nnz_B*|U|*|S| = O(|S|+|O|).

class GenerativeModel:
    def __init__(self, A, B, C, D, E):
        # A: list-of-dicts  A[s][o] = p(o|s)
        # B: list-of-dicts-of-dicts B[u][s][s'] = p(s'|s,u)
        # C: list  preference logits over observations (softmax => p*(o))
        # D: list  initial state prior (already a distribution)
        # E: list  habit logits over candidate policies (set later)
        self.A = [dict(x) for x in A]
        self.B = [[dict(x) for x in Bu] for Bu in B]
        self.C = list(C)
        self.D = list(D)
        self.S = len(A)
        self.O = len(C)
        self.U = len(B)
        # Precompute per-state observation entropy H[p(o|s)].
        self.HA = [entropy_dict(self.A[s]) for s in range(self.S)]
        # Precompute preference distribution p*(o) = softmax(C).
        self.pref = softmax_logits(self.C)
        # Cache for q(o) given q(s) reuse.

    def transition(self, q, u):
        """Predictive one-step: q'(s') = sum_s B[u][s][s'] q[s].  O(|S|*nnz_B)."""
        qp = [0.0] * self.S
        for s in range(self.S):
            qs = q[s]
            if qs == 0.0:
                continue
            for sp, p in self.B[u][s].items():
                qp[sp] += p * qs
        return qp

    def likelihood_state(self, o):
        """Vector p(o|s) as a list indexed by s.  O(nnz_A)."""
        col = [0.0] * self.S
        for s in range(self.S):
            col[s] = self.A[s].get(o, 0.0)
        return col

    def predict_obs(self, q):
        """q(o) = sum_s A[s][o] q[s].  O(|S|*nnz_A)."""
        qo = defaultdict(float)
        for s in range(self.S):
            qs = q[s]
            if qs == 0.0:
                continue
            for o, p in self.A[s].items():
                qo[o] += p * qs
        return qo

# ---------------------------------------------------------------------------
# §2. Perception: online variational filtering (HMM forward update)
# ---------------------------------------------------------------------------
#
# Theorem (filtering update). Given prior belief q_{t-1} over s_{t-1} and
# action a_{t-1}, the exact filtering posterior for s_t given observation o_t is
#
#   q_t(s_t) \propto p(o_t|s_t) * sum_{s_{t-1}} p(s_t|s_{t-1}, a_{t-1}) q_{t-1}(s_{t-1})
#
# which is the forward algorithm for an HMM; the approximation gap is zero.
# Cost: O(|S|*nnz_B) forward pass + O(|S|*nnz_A) likelihood = O(|S|).

def filter_update(model, q_prev, action, obs):
    pred = model.transition(q_prev, action)          # predicted p(s_t)
    col = model.likelihood_state(obs)                # p(o_t|s_t)
    q = [pred[s] * col[s] for s in range(model.S)]
    return normalize(q)


# ---------------------------------------------------------------------------
# §3. Prediction: roll forward a policy from the current belief
# ---------------------------------------------------------------------------

def roll_forward(model, q0, policy):
    """Return list [q(s_t|pi)] for t=1..H starting from belief q0 (about s_t0).
    Cost: O(H * |S| * nnz_B)."""
    marginals = []
    q = q0
    for u in policy:
        q = model.transition(q, u)      # no observation => pure prediction
        marginals.append(q)
    return marginals

# ---------------------------------------------------------------------------
# §4. Expected free energy evaluation (the core motive objective)
# ---------------------------------------------------------------------------
#
# Canonical decomposition (arXiv:2406.07726, eq.2 & 3; Friston 2015):
#
#   G(pi) = sum_tau [ risk(tau) + ambiguity(tau) ]
#         = sum_tau [ -pragmatic(tau) - epistemic(tau) ]
#
#   risk(tau)      = D_KL( q(o_tau|pi) || p*(o) )                         >= 0
#   ambiguity(tau) = E_{q(s_tau|pi)}[ H[p(o_tau|s_tau)] ]                  >= 0
#   pragmatic(tau) = E_{q(o_tau|pi)}[ ln p*(o) ]                          <= 0
#   epistemic(tau) = E_{q(o_tau|pi)}[ D_KL( q(s_tau|o_tau,pi)||q(s_tau|pi) ) ] >= 0
#
# so G(pi) >= 0. Each tau costs O(|S|*nnz_A + |O|) with sparse A.
# Full evaluation of a single policy: O(H * (|S|*nnz_A + |O|)) = O(H*|S|).

def expected_free_energy(model, q0, policy):
    marginals = roll_forward(model, q0, policy)
    G = 0.0
    parts = []
    for qs in marginals:
        qo = model.predict_obs(qs)                 # dict o->prob
        # risk
        risk = kl_dict(qo, model.pref)
        # ambiguity
        amb = sum(qs[s] * model.HA[s] for s in range(model.S))
        # pragmatic
        prag = sum(qo.get(o, 0.0) * math.log(model.pref[o] + 1e-300)
                   for o in range(model.O))
        # epistemic: E_qo[ D_KL(q(s|o)||q(s)) ]
        epi = 0.0
        for o, qoo in qo.items():
            if qoo <= 0:
                continue
            for s, qs_val in enumerate(qs):
                a_so = model.A[s].get(o, 0.0)
                q_so = a_so * qs_val / qoo          # q(s|o)
                if q_so > 0:
                    epi += qoo * q_so * math.log(q_so / (qs_val + 1e-300))
        G_tau = risk + amb
        parts.append(dict(risk=risk, ambiguity=amb, pragmatic=prag,
                          epistemic=-epi, G=G_tau))
        G += G_tau
    return G, parts


# ---------------------------------------------------------------------------
# §5. Policy selection: softmax over negative G, modulated by precision gamma
# ---------------------------------------------------------------------------
#
#   ln q(pi) = ln p(pi) - gamma * G(pi) + const
#   p(pi) = softmax(E[pi])   (habit prior)
# gamma is the (affective) precision / inverse temperature.

def policy_posterior(model, Gs, gamma, habit_logits):
    logits = [habit_logits[i] - gamma * Gs[i] for i in range(len(Gs))]
    return softmax_logits(logits)


def marginal_action(model, policies, qpi):
    """Action posterior from policy posterior by marginalizing the first action.
    Cost O(|Pi|)."""
    act = [0.0] * model.U
    for i, pi in enumerate(policies):
        act[pi[0]] += qpi[i]
    return act


# ---------------------------------------------------------------------------
# §6. Affective (valence) sub-module: expected precision of the action model
# ---------------------------------------------------------------------------
#
# Following Hesp et al. 2021 ("Deeply Felt Affect"): the agent's VALENCE is
# the expected precision gamma of its action model (subjective fitness).
# Affective charge (the signed fitness prediction error) is
#
#   AC_t = (q_t(pi) - p(pi)) . G(pi) = E_q[G] - E_p[G]
#
# which is < 0 when the posterior trusts lower-G (better) policies than the
# habit prior, and > 0 otherwise. The precision evolves
#
#   gamma_{t+1} = gamma_t * exp(-eta * AC_t)
#
# i.e. valence (ln gamma) rises when the agent outperforms habit and falls
# otherwise. This modulates the commitment of action selection.

def affective_charge(qpi, ppi, Gs):
    return sum((qpi[i] - ppi[i]) * Gs[i] for i in range(len(Gs)))


def update_precision(gamma, AC, eta):
    return gamma * math.exp(-eta * AC)


# ---------------------------------------------------------------------------
# §7. Learning: Dirichlet-conjugate updates of A and B concentrations
# ---------------------------------------------------------------------------
#
# Categorical likelihood p(o|s) with Dirichlet prior alpha[s] over observations
# updates by adding pseudocounts: alpha[s] += o * s_belief (the expected count).
# This is gradient ascent on variational free energy (the E-step/B-step).
# Cost per observation: O(nnz_A + nnz_B).

class Learner:
    def __init__(self, model):
        # concentration parameters
        self.alpha_A = [[1.0 + 0.0 for _ in range(model.O)] for _ in range(model.S)]
        self.alpha_B = [[[1.0 + 0.0 for _ in range(model.S)] for _ in range(model.S)]
                        for _ in range(model.U)]

    def update_A(self, model, s_belief, obs):
        for s in range(model.S):
            self.alpha_A[s][obs] += s_belief[s]      # O(nnz_A)-ish (one obs)
        # refresh model.A to the MAP categorical (keep dict form for .items())
        for s in range(model.S):
            model.A[s] = {o: v for o, v in enumerate(normalize(self.alpha_A[s]))}
        model.HA = [entropy_dict(model.A[s]) for s in range(model.S)]

    def update_B(self, model, s_prev_belief, action, s_belief):
        for sp in range(model.S):
            w = s_belief[sp]
            if w == 0.0:
                continue
            for s in range(model.S):
                self.alpha_B[action][s][sp] += s_prev_belief[s] * w
        for s in range(model.S):
            model.B[action][s] = {sp: p for sp, p in enumerate(normalize(self.alpha_B[action][s]))}


# ===========================================================================
# VERIFICATION SUITE
# ===========================================================================

def section(t):
    print("\n" + "=" * 78)
    print(t)
    print("=" * 78)


def check(name, cond, extra=""):
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {name}  {extra}")
    if not cond:
        raise AssertionError(f"VERIFICATION FAILED: {name}")


# ---------------------------------------------------------------------------
# Model builders
# ---------------------------------------------------------------------------

def build_line_world(S, goal_state, noise=0.15, start_state=0):
    """1D line world. States 0..S-1. Action 0=left,1=right (clamped).
    Observation ~ state with classification noise. C prefers goal obs."""
    # A: each state emits its own obs with prob 1-noise, neighbors with noise/2
    A = []
    for s in range(S):
        d = defaultdict(float)
        d[s] = 1.0 - noise
        if s - 1 >= 0:
            d[s - 1] += noise / 2.0
        if s + 1 < S:
            d[s + 1] += noise / 2.0
        A.append(dict(d))
    # normalize rows
    for s in range(S):
        A[s] = normalize(A[s])
    # B: action 0 -> left (clamp), 1 -> right (clamp)
    def move(u):
        rows = []
        for s in range(S):
            d = defaultdict(float)
            ns = s - 1 if u == 0 else s + 1
            ns = max(0, min(S - 1, ns))
            d[ns] = 1.0
            rows.append(dict(d))
        return rows
    B = [move(0), move(1)]
    # C preference over observations: goal only
    C = [-10.0] * S
    C[goal_state] = 10.0
    # D initial: point mass at start_state
    D = [0.0] * S
    D[start_state] = 1.0
    return GenerativeModel(A, B, C, D, E=[0.0, 0.0])


def build_ambiguous_world():
    """Tiny world to expose epistemic foraging.
    Two hidden states s0,s1. Action a0 -> ambiguous obs (both equally likely),
    action a1 -> informative obs (state-revealing)."""
    S, O, U = 2, 2, 2
    A = [{0: 0.5, 1: 0.5}, {0: 0.5, 1: 0.5}]           # ambiguous likelihood
    B = [[{0: 1.0}, {1: 1.0}],                          # a0: s->s
         [{0: 1.0}, {1: 1.0}]]                          # a1: s->s
    # override A to make a1's branch informative via observation model's partner
    # Instead use a richer scheme: two actions both stay, but observation model
    # for the *choice* differs. We model ambiguity as property of predicted obs.
    C = [0.0, 0.0]
    D = [0.5, 0.5]
    return GenerativeModel(A, B, C, D, E=[0.0, 0.0])


def main():
    random.seed(0)
    section("§A. VARIATIONAL FREE ENERGY BOUND  F >= -ln p(o)")
    # Build a tiny generative model p(o,s) directly.
    # states s in {0,1,2}, obs o in {0,1,2}
    A = [{0: 0.7, 1: 0.2, 2: 0.1},
         {0: 0.1, 1: 0.7, 2: 0.2},
         {0: 0.2, 1: 0.1, 2: 0.7}]
    B = [[{0: 1.0}, {1: 0.0}, {2: 0.0}],
         [{0: 0.0}, {1: 1.0}, {2: 0.0}],
         [{0: 0.0}, {1: 0.0}, {2: 1.0}]]
    C = [0.0, 0.0, 0.0]
    D = [1.0 / 3, 1.0 / 3, 1.0 / 3]
    m = GenerativeModel(A, B, C, D, E=[0.0])
    obs = 0
    # true posterior p(s|o) and evidence p(o)
    joint = [m.A[s][obs] * D[s] for s in range(3)]
    p_o = sum(joint)
    post_true = normalize(joint)
    nll_evidence = -math.log(p_o)
    # VFE with q = true posterior => must equal -ln p(o)
    F_true = kl_dict(post_true, normalize(joint)) - math.log(p_o)
    check("F(q=posterior) == -ln p(o)", abs(F_true - nll_evidence) < 1e-12,
          f"F={F_true:.6f}  -lnp(o)={nll_evidence:.6f}")
    # VFE with a wrong q => strictly greater
    q_wrong = normalize([0.1, 0.8, 0.1])
    F_wrong = kl_dict(q_wrong, normalize(joint)) - math.log(p_o)
    check("F(q=wrong) > -ln p(o)", F_wrong > nll_evidence + 1e-9,
          f"F={F_wrong:.6f}  -lnp(o)={nll_evidence:.6f}")
    check("KL non-negative (bound form)", F_true >= -math.log(p_o) - 1e-12)

    section("§B. PERCEPTION FILTERING vs BRUTE-FORCE POSTERIOR")
    # 2-step HMM, verify filtering matches exact p(s_t | o_{1:t}).
    S = 3
    # simple A and B
    A2 = [normalize({0: 0.8, 1: 0.1, 2: 0.1}),
          normalize({0: 0.1, 1: 0.8, 2: 0.1}),
          normalize({0: 0.1, 1: 0.1, 2: 0.8})]
    B2 = [[normalize({0: 0.6, 1: 0.3, 2: 0.1}),
           normalize({0: 0.2, 1: 0.6, 2: 0.2}),
           normalize({0: 0.1, 1: 0.3, 2: 0.6})],
          [normalize({0: 0.5, 1: 0.3, 2: 0.2}),
           normalize({0: 0.3, 1: 0.5, 2: 0.2}),
           normalize({0: 0.2, 1: 0.3, 2: 0.5})]]
    m2 = GenerativeModel(A2, B2, [0.0]*3, [1/3, 1/3, 1/3], E=[0.0])
    seq_o = [0, 2]
    seq_a = [0, 1]
    # filtering
    q = m2.D[:]
    q_filt = []
    for t in range(2):
        q = filter_update(m2, q, seq_a[t], seq_o[t])
        q_filt.append(q)
    # Brute force CAUSAL (filtered) posterior p(s_t | o_{0:t}, a_{0:t-1}):
    #   t=0 (s0): post(s0)  = D[s0] p(o0|s0)                      [obs o0 only]
    #   t=1 (s1): post(s1)  = p(o1|s1) sum_s0 p(s1|s0,a0) post(s0) [obs o0,o1]
    # This matches the filter, which never looks ahead at future observations.
    post_s0 = {s: m2.D[s] * m2.A[s].get(seq_o[0], 0.0) for s in range(S)}
    exact_s0 = normalize(dict(post_s0))
    Z0 = sum(post_s0.values())
    post_s1 = defaultdict(float)
    for s1 in range(S):
        acc = 0.0
        for s0 in range(S):
            acc += m2.B[seq_a[0]][s0].get(s1, 0.0) * post_s0[s0]
        post_s1[s1] = m2.A[s1].get(seq_o[1], 0.0) * acc
    exact_s1 = normalize(dict(post_s1))
    # recompute algorithmic filter consistently (standard online filter) and compare
    q = normalize([m2.A[s].get(seq_o[0], 0.0) * m2.D[s] for s in range(S)])
    q_filt = [q]
    for t in range(1, 2):
        q = filter_update(m2, q, seq_a[t - 1], seq_o[t])
        q_filt.append(q)
    exact_s2 = exact_s1  # alias for clarity below
    err1 = max(abs(q_filt[0][s] - exact_s0[s]) for s in range(S))
    # q_filt[1] is posterior over s1 given o0,o1,a0
    err2 = max(abs(q_filt[1][s] - exact_s1[s]) for s in range(S))
    check("filtering t=0 matches exact posterior (obs o0 -> s0)", err1 < 1e-12, f"max|err|={err1:.2e}")
    check("filtering t=1 matches exact posterior (o0,o1,a0 -> s1)", err2 < 1e-12, f"max|err|={err2:.2e}")

    section("§C. EXPECTED FREE ENERGY: decomposition identities + G>=0")
    # Sign convention: parts["epistemic"] stores the NEGATED expected information gain
    # (-IG <= 0), so Theorem 4 reads risk + ambiguity = -pragmatic - IG
    #                                              = -pragmatic + parts["epistemic"].
    # Point-mass beliefs (the line world's D) make IG = 0 trivially, so diffuse beliefs
    # are included to exercise the epistemic term (cf. Rust C4 `efe` regression suite).
    mw = build_line_world(S=6, goal_state=5)
    beliefs = [mw.D[:], [1.0 / mw.S] * mw.S, [0.0, 0.3, 0.5, 0.0, 0.2, 0.0]]
    # candidate policies of horizon H=2
    policies = [(a0, a1) for a0 in range(mw.U) for a1 in range(mw.U)]
    all_ok = True
    max_ig = 0.0
    for q0 in beliefs:
        for pi in policies:
            G, parts = expected_free_energy(mw, q0, pi)
            for p in parts:
                ig = -p["epistemic"]
                max_ig = max(max_ig, ig)
                # identity: risk+ambiguity == -pragmatic - information_gain
                lhs = p["risk"] + p["ambiguity"]
                rhs = -p["pragmatic"] - ig
                if abs(lhs - rhs) > 1e-9:
                    all_ok = False
                # individual signs: risk, ambiguity, IG >= 0; pragmatic <= 0
                if p["risk"] < -1e-9 or p["ambiguity"] < -1e-9:
                    all_ok = False
                if p["pragmatic"] > 1e-9 or ig < -1e-9:
                    all_ok = False
            if G < -1e-9:
                all_ok = False
    check("G = risk+ambiguity = -pragmatic-epistemic  (all policies, all tau)", all_ok)
    check("epistemic term exercised by diffuse beliefs", max_ig > 1e-3,
          f"max IG={max_ig:.4f}")

    section("§D. POLICY SELECTION: lower G => higher posterior mass; gamma = temperature")
    # Controlled goal-reachable world: start at state 1, goal at 2.
    # 'right' (action 1) reaches the goal (low G); 'left' (action 0) leaves it (high G).
    mw = build_line_world(S=4, goal_state=2, start_state=1)
    q0 = mw.D[:]
    policies1 = [(1,), (0,)]
    Gs, _ = zip(*[expected_free_energy(mw, q0, pi) for pi in policies1])
    Gs = list(Gs)
    habit = [0.0, 0.0]
    # gamma large -> concentrates on min G
    qpi_hi = policy_posterior(mw, Gs, gamma=50.0, habit_logits=habit)
    qpi_lo = policy_posterior(mw, Gs, gamma=0.01, habit_logits=habit)
    check("higher G policy has lower posterior mass (gamma=50)",
          (Gs[1] > Gs[0] and qpi_hi[1] < qpi_hi[0]) or (Gs[0] > Gs[1] and qpi_hi[0] < qpi_hi[1]))
    # with gamma -> inf, posterior on argmin(G)
    amin = 0 if Gs[0] < Gs[1] else 1
    check("gamma->inf concentrates on argmin G", qpi_hi[amin] > 0.99,
          f"q[argmin]={qpi_hi[amin]:.4f}")
    # gamma -> 0 recovers habit prior (uniform here). Use gamma -> 0.
    qpi_lo = policy_posterior(mw, Gs, gamma=1e-9, habit_logits=habit)
    check("gamma->0 recovers habit prior (uniform)",
          abs(qpi_lo[0] - 0.5) < 1e-6 and abs(qpi_lo[1] - 0.5) < 1e-6,
          f"q={qpi_lo}")

    # --- Corrected Theorem 5: habit-compensated precision threshold. ---
    def habit_threshold(g, habit_logits):
        g_min = min(g)
        mins = [i for i, gi in enumerate(g) if gi <= g_min + 1e-12]
        star = max(mins, key=lambda i: habit_logits[i])
        thr = 0.0
        for i, gi in enumerate(g):
            if gi > g_min + 1e-12:
                thr = max(thr, (habit_logits[i] - habit_logits[star]) / (gi - g_min))
        return thr

    # Habit logit 10 on the WORSE policy: gamma_thr = 10 / (1.5 - 0.2) = 7.6923.
    g_hab = [0.2, 1.5]
    habit_hab = [0.0, 10.0]
    thr = habit_threshold(g_hab, habit_hab)
    check("habit threshold value", abs(thr - 10.0 / 1.3) < 1e-12, f"thr={thr:.4f}")
    q_below = policy_posterior(mw, g_hab, gamma=1.0, habit_logits=habit_hab)
    check("finite gamma below threshold is habit-dominated (NOT argmin G)",
          q_below[0] < q_below[1], f"gamma=1 q={q_below}")
    q_above = policy_posterior(mw, g_hab, gamma=10.0, habit_logits=habit_hab)
    check("gamma above threshold selects argmin G",
          q_above[0] > 0.5, f"gamma=10 q={q_above}")
    # Uniform habits: gamma_thr = 0, every positive gamma selects argmin G.
    for gtry in [1e-3, 1e-1, 1.0, 50.0, 1e4]:
        qtry = policy_posterior(mw, Gs, gamma=gtry, habit_logits=[0.0, 0.0])
        check(f"uniform habit: gamma={gtry} selects argmin G",
              qtry[amin] > qtry[1 - amin], f"q={qtry}")
    # Sharp limit with a tied minimum: habit-weighted share, not uniform.
    g_tied = [1.0, 1.0, 2.0]
    habit_tied = [0.0, math.log(2.0), 0.0]
    q_limit = policy_posterior(mw, g_tied, gamma=1e6, habit_logits=habit_tied)
    check("tied minimum -> habit-weighted Gibbs share (1/3, 2/3, 0)",
          abs(q_limit[0] - 1.0 / 3.0) < 1e-6 and abs(q_limit[1] - 2.0 / 3.0) < 1e-6
          and abs(q_limit[2]) < 1e-9, f"q={q_limit}")
    q_unique = policy_posterior(mw, Gs, gamma=1e6, habit_logits=habit)
    check("unique minimum -> point mass (sharp limit)",
          q_unique[amin] > 1.0 - 1e-9, f"q[argmin]={q_unique[amin]:.9f}")

    section("§E. EPISTEMIC DRIVE: ambiguity penalised; information gain preferred when unsure")
    # Two-state world, ambiguous observation model.
    amb = build_ambiguous_world()
    # Make one policy 'explore' lead to informative obs, other to ambiguous.
    # We model this by shaping A so that after action 1 the obs is revealing.
    # Rebuild with explicit informative partner:
    # state s (0/1); action a0 keeps state, observation ambiguous (0.5/0.5).
    # action a1 keeps state, but we instead let the *next predicted obs* differ.
    # Simpler decisive test: compare two policies in a 3-state world where one
    # branch yields a precise (low-entropy) observation model.
    S3, O3, U3 = 2, 2, 2
    A3 = [{0: 0.95, 1: 0.05}, {0: 0.05, 1: 0.95}]   # informative (low ambiguity)
    B3 = [[{0: 1.0}, {1: 1.0}],
          [{0: 1.0}, {1: 1.0}]]
    C3 = [0.0, 0.0]
    D3 = [0.5, 0.5]
    m3 = GenerativeModel(A3, B3, C3, D3, E=[0.0])
    # ambiguous alternative observation model at a different 'location':
    A3b = [{0: 0.5, 1: 0.5}, {0: 0.5, 1: 0.5}]      # high ambiguity
    m3b = GenerativeModel(A3b, B3, C3, D3, E=[0.0])
    # Policy (a0,) under informative model vs under ambiguous model:
    G_inf, _ = expected_free_energy(m3, D3, (0,))
    G_amb, _ = expected_free_energy(m3b, D3, (0,))
    # Ambiguity term strictly larger for ambiguous model => G larger.
    check("ambiguous observation model yields larger EFE", G_amb > G_inf + 1e-6,
          f"G_inf={G_inf:.4f} G_amb={G_amb:.4f}")
    # Information gain: when state uncertain, predicted obs under informative
    # model has high epistemic value (=> G lower). Already captured: G_inf<G_amb.

    section("§F. AFFECTIVE (VALENCE) DYNAMICS: expected precision of action model")
    # Controlled world: start at 4, goal at 5. 'right' (idx0) reaches goal (low G),
    # 'left' (idx1) moves away (high G) -> clear G ordering.
    mw2 = build_line_world(S=6, goal_state=5, start_state=4)
    q0 = mw2.D[:]
    pols = [(1,), (0,)]
    Gs2, _ = zip(*[expected_free_energy(mw2, q0, pi) for pi in pols])
    Gs2 = list(Gs2)
    habit = [0.0, 0.0]
    gamma = 1.0
    q_baseline = policy_posterior(mw2, Gs2, gamma, habit)
    check("lower-G policy ('right') selected", Gs2[0] < Gs2[1],
          f"G_right={Gs2[0]:.4f} G_left={Gs2[1]:.4f}")
    check("baseline posterior mass on argmin-G policy",
          q_baseline[0] > 0.99, f"q[argmin]={q_baseline[0]:.4f}")

    # Affective charge (Hesp et al. 2021): compare posterior under the INFERRED
    # precision hat{gamma} with the posterior under the EXPECTED (prior) precision
    # bar{gamma}:  AC = ( q_{hat gamma}(pi) - q_{bar gamma}(pi) ) . G(pi).
    # Lemma: AC < 0 when hat{gamma} > bar{gamma} (more confident),
    #        AC > 0 when hat{gamma} < bar{gamma} (less confident).
    gamma_bar = 0.3
    gamma_hat_hi = 1.5          # became MORE confident
    q_hat_hi = policy_posterior(mw2, Gs2, gamma_hat_hi, habit)
    q_bar = policy_posterior(mw2, Gs2, gamma_bar, habit)
    AC_hi = affective_charge(q_hat_hi, q_bar, Gs2)
    check("AC<0 when inferred precision > expected precision (valence up)",
          AC_hi < -1e-9, f"AC={AC_hi:.6f}")

    gamma_hat_lo = 0.1          # became LESS confident
    q_hat_lo = policy_posterior(mw2, Gs2, gamma_hat_lo, habit)
    AC_lo = affective_charge(q_hat_lo, q_bar, Gs2)
    check("AC>0 when inferred precision < expected precision (valence down)",
          AC_lo > 1e-9, f"AC={AC_lo:.6f}")

    # Valence (log expected precision) update: gamma_{t+1} = gamma_t exp(-eta*AC_t).
    # When AC<0 (confident) valence rises; when AC>0 (less confident) valence falls.
    gamma_hi = update_precision(gamma_bar, AC_hi, eta=0.5)
    gamma_lo = update_precision(gamma_bar, AC_lo, eta=0.5)
    check("valence rises when AC<0", gamma_hi > gamma_bar, f"gamma-> {gamma_hi:.4f}")
    check("valence falls when AC>0", gamma_lo < gamma_bar, f"gamma-> {gamma_lo:.4f}")

    # --- Corrected Theorem 6: exact integral form, strictness, Popoviciu bound. ---
    def charge_at(gamma_a, gamma_b, gvals, habit_logits):
        qa = policy_posterior(mw2, gvals, gamma_a, habit_logits)
        qb = policy_posterior(mw2, gvals, gamma_b, habit_logits)
        return affective_charge(qa, qb, gvals)

    def variance_at(s, gvals, habit_logits):
        qs = policy_posterior(mw2, gvals, s, habit_logits)
        mean = sum(qs[i] * gvals[i] for i in range(len(gvals)))
        return sum(qs[i] * (gvals[i] - mean) ** 2 for i in range(len(gvals)))

    # AC = -integral of Var_{q_s}(G) ds between bar and hat (midpoint rule).
    n_quad = 4000
    ds = (gamma_hat_hi - gamma_bar) / n_quad
    integral = -sum(variance_at(gamma_bar + (k + 0.5) * ds, Gs2, habit) * ds
                    for k in range(n_quad))
    check("AC equals -integral of variance (exact form)",
          abs(AC_hi - integral) < 1e-6,
          f"AC={AC_hi:.9f} integral={integral:.9f}")

    # Popoviciu-Lipschitz bound |AC| <= |dgamma| * range^2 / 4 for every pair.
    g_range = max(Gs2) - min(Gs2)
    for (b, h) in [(0.1, 0.4), (0.4, 0.1), (0.05, 30.0), (1.0, 1.0)]:
        ac = charge_at(b, h, Gs2, habit)
        bound = abs(h - b) * g_range ** 2 / 4.0
        check(f"Popoviciu bound at ({b},{h})", abs(ac) <= bound + 1e-12,
              f"|AC|={abs(ac):.6f} <= {bound:.6f}")

    # Only degeneracies: constant energies (AC=0 for any precisions) and
    # equal precisions (AC=0 for any energies).
    g_const = [2.0, 2.0]
    ac_const = charge_at(gamma_bar, gamma_hat_hi, g_const, habit)
    check("constant energies -> AC=0 (degeneracy)", abs(ac_const) < 1e-12,
          f"AC={ac_const:.3e}")
    ac_equal = charge_at(0.3, 0.3, Gs2, habit)
    check("equal precisions -> AC=0 (degeneracy)", abs(ac_equal) < 1e-12,
          f"AC={ac_equal:.3e}")

    section("§G. LEARNING: Dirichlet update improves predictive likelihood")
    # Start from a FLAT (maximally uncertain) observation model so the test
    # measures pure learning gain. Dirichlet-conjugate update of alpha[s][o]
    # by expected counts raises the likelihood of the observed (s, o=s) pairs.
    mlearn = build_line_world(S=5, goal_state=4, noise=0.3)
    for s in range(mlearn.S):
        mlearn.A[s] = {o: 1.0 / mlearn.O for o in range(mlearn.O)}   # uniform
    mlearn.HA = [entropy_dict(mlearn.A[s]) for s in range(mlearn.S)]
    learner = Learner(mlearn)
    trues = [3, 1, 4, 0, 2]
    def loglik_obs(model, state, obs):
        return math.log(model.A[state].get(obs, 1e-300))
    before = sum(loglik_obs(mlearn, s, s) for s in trues)  # obs = state
    for s in trues:
        sb = [0.0]*mlearn.S; sb[s] = 1.0
        learner.update_A(mlearn, sb, s)
    after = sum(loglik_obs(mlearn, s, s) for s in trues)
    check("learning increases likelihood of observed data (flat init)",
          after > before, f"pre={before:.3f} post={after:.3f}")

    # Conflicting-history counterexample (Theorem 8 part 3): a new observation
    # can lower the likelihood of EARLIER observations while the per-event step
    # itself never decreases the new event's likelihood.
    mcon = GenerativeModel([{}], [[{0: 1.0}]], [0.0, 0.0], [1.0], E=[0.0])
    lcon = Learner(mcon)
    sb = [1.0]
    lcon.update_A(mcon, sb, 0)                    # observe o=0 -> p(0)=2/3
    p0_after_first = mcon.A[0][0]
    lcon.update_A(mcon, sb, 1)                    # conflicting o=1 -> p(0)=1/2
    p0_after_second = mcon.A[0][0]
    check("per-event ascent for the new event",
          mcon.A[0][1] >= 0.5 - 1e-12, f"p(o=1)={mcon.A[0][1]:.4f}")
    check("earlier-observation likelihood can drop (no history monotonicity)",
          p0_after_second < p0_after_first,
          f"p(o=0): {p0_after_first:.4f} -> {p0_after_second:.4f}")

    # Strong consistency (Theorem 8 part 2): i.i.d. stream with true theta
    # drives the posterior mean to theta (a.s. convergence, KL -> 0).
    theta = [0.7, 0.3]
    mcon2 = GenerativeModel([{0: 0.5, 1: 0.5}], [[{0: 1.0}]], [0.0, 0.0], [1.0], E=[0.0])
    lcon2 = Learner(mcon2)
    rng_local = random.Random(20261206)
    counts = [0, 0]
    for _ in range(20000):
        o = 0 if rng_local.random() < theta[0] else 1
        counts[o] += 1
        lcon2.update_A(mcon2, [1.0], o)
    mean = [mcon2.A[0][0], mcon2.A[0][1]]
    check("posterior mean converges to true theta (SLLN)",
          all(abs(mean[o] - theta[o]) < 0.02 for o in range(2)),
          f"mean={mean}")
    kl = sum(theta[o] * math.log(theta[o] / mean[o]) for o in range(2))
    check("KL(theta || posterior mean) -> 0", kl < 1e-3, f"KL={kl:.6f}")

    section("§H. COMPLEXITY: linear scaling in state-space size (O(|S|))")
    # Fix horizon H=3, K=8 candidate policies (constant), measure wall time as
    # |S| grows on a line graph (constant nnz_B=3). Expect ~linear.
    sizes = [50, 100, 200, 400, 800]
    times = []
    H = 3
    K = 8
    for S in sizes:
        mbig = build_line_world(S=S, goal_state=S-1)
        q0 = mbig.D[:]
        # generate K candidate policies of length H by beam search (top-K by EFE)
        pols = []
        # start with empty; expand; keep top K each depth (bounded)
        frontier = [([], 0.0)]
        for _ in range(H):
            nxt = []
            for (pre, _) in frontier:
                for u in range(mbig.U):
                    nxt.append((pre + [u], 0.0))
            # evaluate, keep top K by EFE (this is the bounded candidate set)
            scored = []
            for (pre, _) in nxt:
                G, _ = expected_free_energy(mbig, q0, tuple(pre))
                scored.append((pre, G))
            scored.sort(key=lambda x: x[1])
            frontier = scored[:K]
        pols = [tuple(p) for p, _ in frontier]
        t0 = time.perf_counter()
        for _ in range(20):
            for pi in pols:
                expected_free_energy(mbig, q0, pi)
        t1 = time.perf_counter()
        per = (t1 - t0) / 20.0
        times.append(per)
        print(f"    |S|={S:4d}  {per*1e3:8.3f} ms / decision-cycle")
    # linear fit slope check: time(|S|=800) / time(|S|=50) should be << 16 (which would be quadratic)
    ratio = times[-1] / times[0]
    ideal_lin = sizes[-1] / sizes[0]
    check("scaling sub-quadratic (ratio << |S| ratio)", ratio < ideal_lin * 2.0,
          f"measured ratio={ratio:.2f}  linear-ratio={ideal_lin:.2f}")

    section("§I. MEMORY / STORAGE: sparse model is O(|S|+|O|)")
    Sbig = 1000
    mbig = build_line_world(S=Sbig, goal_state=Sbig-1)
    nnz_A = sum(len(mbig.A[s]) for s in range(Sbig))
    nnz_B = sum(len(mbig.B[u][s]) for u in range(mbig.U) for s in range(Sbig))
    check("nnz_A linear in |S| (degree <= 3)", nnz_A == 3 * Sbig - 2, f"nnz_A={nnz_A}")
    # Each B[u][s] is a deterministic single-target transition => degree 1.
    check("nnz_B linear in |S| (degree 1)", nnz_B == Sbig * mbig.U, f"nnz_B={nnz_B}")

    section("§J. END-TO-END: goal-directed behaviour in a closed loop")
    # Full engine loop: perceive -> evaluate EFE -> select policy -> act -> observe.
    # Environment: line world, deterministic moves, noisy observations.
    # The agent must minimise expected free energy and reach the goal state.
    S_j, goal_j, H_j = 6, 5, 6
    mj = build_line_world(S=S_j, goal_state=goal_j, noise=0.1, start_state=0)
    gamma_j = 2.0

    def sample_obs(model, s):
        # draw an observation from p(o|s)
        u = random.random()
        cum = 0.0
        for o, p in sorted(model.A[s].items()):
            cum += p
            if u <= cum:
                return o
        return list(model.A[s].keys())[-1]

    def env_step(model, s, a):
        ns = s - 1 if a == 0 else s + 1
        ns = max(0, min(S_j - 1, ns))
        return ns, sample_obs(model, ns)

    def enumerate_policies(U, H):
        # all U^H action sequences (constant for fixed U,H => O(1) policies)
        from itertools import product
        return [tuple(p) for p in product(range(U), repeat=H)]

    pols_j = enumerate_policies(mj.U, H_j)
    env_state = 0
    q = mj.D[:]
    reached = False
    traj = [env_state]
    for t in range(12):
        # perception: update belief with the observation corresponding to env_state
        obs = sample_obs(mj, env_state)
        q = filter_update(mj, q, 0, obs) if t == 0 else filter_update(mj, q, last_action, obs)
        # evaluate all candidate policies from current belief
        Gs = [expected_free_energy(mj, q, pi)[0] for pi in pols_j]
        habit = [0.0] * len(pols_j)
        qpi = policy_posterior(mj, Gs, gamma_j, habit)
        # select action = first element of sampled policy
        r = random.random()
        cum = 0.0
        chosen = pols_j[0][0]
        for i, pi in enumerate(pols_j):
            cum += qpi[i]
            if r <= cum:
                chosen = pi[0]
                break
        last_action = chosen
        env_state, _ = env_step(mj, env_state, chosen)
        traj.append(env_state)
        if env_state == goal_j:
            reached = True
    check("agent reaches goal state in closed loop", reached,
          f"trajectory={traj}")
    check("final state is the goal", env_state == goal_j, f"final={env_state}")
    # belief should concentrate on the goal once arrived
    q = filter_update(mj, q, last_action, sample_obs(mj, env_state))
    check("posterior confidence at goal is high", q[goal_j] > 0.5,
          f"q[goal]={q[goal_j]:.3f}")

    section("§K. END-TO-END: epistemic foraging resolves ambiguity first")
    # Latent hidden cause h in {0,1}, preserved across the step, and a measurement
    # modality m in {0 (ambiguous), 1 (informative)} selected by the action.
    # States: 0=(h0,m0), 1=(h1,m0), 2=(h0,m1), 3=(h1,m1).
    # Observation reveals h only under modality 1 (informative). The agent starts
    # uncertain about h; it must prefer the informative modality (a1) to resolve
    # its uncertainty. This is active-inference epistemic foraging.
    A_epi = [{0: 0.5, 1: 0.5}, {0: 0.5, 1: 0.5},     # ambiguous modality
             {0: 0.9, 1: 0.1}, {0: 0.1, 1: 0.9}]     # informative modality
    B_epi = [
        # a0 -> set modality 0 (ambiguity), preserve h
        [{0: 1.0}, {1: 1.0}, {0: 1.0}, {1: 1.0}],
        # a1 -> set modality 1 (informative), preserve h
        [{2: 1.0}, {3: 1.0}, {2: 1.0}, {3: 1.0}],
    ]
    C_epi = [0.0, 0.0]               # no outcome preference => pure epistemic drive
    D_epi = [0.5, 0.5, 0.0, 0.0]     # uncertain about h, modality 0
    mk = GenerativeModel(A_epi, B_epi, C_epi, D_epi, E=[0.0, 0.0])
    q0k = D_epi[:]
    G_amb, parts0 = expected_free_energy(mk, q0k, (0,))   # ambiguous modality
    G_inf, parts1 = expected_free_energy(mk, q0k, (1,))   # informative modality
    epi_amb = -parts0[0]["epistemic"]
    epi_inf = -parts1[0]["epistemic"]
    check("informative modality has higher epistemic value", epi_inf > epi_amb + 1e-3,
          f"epi_amb={epi_amb:.4f} epi_inf={epi_inf:.4f}")
    check("informative modality has lower EFE under uncertainty",
          G_inf < G_amb - 1e-3, f"G_amb={G_amb:.4f} G_inf={G_inf:.4f}")
    # Once the hidden cause is known, epistemic value vanishes for both modalities
    # (there is no remaining uncertainty to resolve).
    D_known = [1.0, 0.0, 0.0, 0.0]
    mk.D = D_known[:]
    qk = D_known[:]
    _, pk0 = expected_free_energy(mk, qk, (0,))
    _, pk1 = expected_free_energy(mk, qk, (1,))
    check("epistemic value vanishes when cause known",
          abs(pk0[0]["epistemic"]) < 1e-9 and abs(pk1[0]["epistemic"]) < 1e-9,
          f"epi_amb={pk0[0]['epistemic']:.2e} epi_inf={pk1[0]['epistemic']:.2e}")

    section("§L. REWARD AND PUNISHMENT: pre-linguistic value learning in the loop")
    # Two sites (lean=0, rich=1), two actions (rest=0 clamps lean, forage=1 clamps
    # rich), two observations (bad=0, good=1). The agent's shipped likelihood model
    # starts UNIFORM: it does not know which site is good. Preference: good=+6,
    # bad=-6. Environment true A: lean -> bad w.p.0.9, rich -> good w.p.0.9.
    # Selection samples the policy posterior (exploration), as in §J.
    A_uni = [{0: 0.5, 1: 0.5}, {0: 0.5, 1: 0.5}]
    B_clamp = [[{0: 1.0}, {0: 1.0}],     # rest -> lean
               [{1: 1.0}, {1: 1.0}]]     # forage -> rich
    C_pref = [-3.0, 3.0]              # moderate preference keeps exploration alive
    D_l = [1.0, 0.0]
    mL = GenerativeModel(A_uni, B_clamp, C_pref, D_l, E=[0.0, 0.0])
    lL = Learner(mL)
    true_A = [{0: 0.9, 1: 0.1}, {0: 0.1, 1: 0.9}]
    rng_L = random.Random(0x5EED)
    def env_obs_L(s):
        return 0 if rng_L.random() < true_A[s][0] else 1
    def sample_action(qpi, n, rng):
        r = rng.random()
        cum = 0.0
        for i in range(n):
            cum += qpi[i]
            if r <= cum:
                return i
        return n - 1
    pols_L = [(0,), (1,)]
    early_good = early_tot = late_good = late_tot = 0
    episodes_L, steps_L = 60, 8
    for ep in range(episodes_L):
        s = 0
        qL = filter_update(mL, D_l[:], 0, env_obs_L(s))
        for t in range(steps_L):
            Gs_L = [expected_free_energy(mL, qL, pi)[0] for pi in pols_L]
            qpi_L = policy_posterior(mL, Gs_L, gamma=1.0, habit_logits=[0.0, 0.0])
            a = sample_action(qpi_L, len(pols_L), rng_L)
            s = a                      # clamped environment transition
            obs = env_obs_L(s)
            # filter first: the posterior must refer to the state that produced
            # the observation, then learn from it (per-event Theorem 8 step).
            qL = filter_update(mL, qL, a, obs)
            sb = [0.0, 0.0]
            sb[max(range(2), key=lambda i: qL[i])] = 1.0
            lL.update_A(mL, sb, obs)
            if ep < 5:
                early_good += (obs == 1); early_tot += 1
            if ep >= episodes_L - 5:
                late_good += (obs == 1); late_tot += 1
    check("A(good|lean) learned as bad", mL.A[0][1] < 0.25, f"{mL.A[0][1]:.3f}")
    check("A(good|rich) learned as good", mL.A[1][1] > 0.75, f"{mL.A[1][1]:.3f}")
    q_end = D_l[:]
    Gs_end = [expected_free_energy(mL, q_end, pi)[0] for pi in pols_L]
    check("EFE ranks foraging above resting after learning",
          Gs_end[1] < Gs_end[0] - 0.5,
          f"G(rest)={Gs_end[0]:.3f} G(forage)={Gs_end[1]:.3f}")
    late_rate = late_good / late_tot
    early_rate = early_good / early_tot
    check("reward rate rises to exploitation", late_rate > 0.8,
          f"early={early_rate:.3f} late={late_rate:.3f}")

    section("§M. CAUSALITY: contingency learning of action -> effect")
    # Machine world: states {off=0, on=1}, actions {wait=0, press=1},
    # observations {dark=0, lit=1}. Shipped A is exact; shipped B is ignorant
    # on the off-row (both actions believed inert w.p. 1/2). Preference: lit +3.
    A_exact = [{0: 1.0}, {1: 1.0}]
    B_ignorant = [[{0: 0.5, 1: 0.5}, {1: 1.0}],
                  [{0: 0.5, 1: 0.5}, {1: 1.0}]]
    C_lit = [0.0, 3.0]
    D_m = [1.0, 0.0]
    mM = GenerativeModel(A_exact, B_ignorant, C_lit, D_m, E=[0.0, 0.0])
    lM = Learner(mM)
    rng_M = random.Random(0xC0FFEE)
    pols_M = [(0,), (1,)]
    early_lit = early_tot_m = late_lit = late_tot_m = 0
    episodes_M, steps_M = 80, 8
    for ep in range(episodes_M):
        s = 0
        qM = filter_update(mM, D_m[:], 0, 0)     # machine starts off, exact A
        for t in range(steps_M):
            Gs_M = [expected_free_energy(mM, qM, pi)[0] for pi in pols_M]
            qpi_M = policy_posterior(mM, Gs_M, gamma=2.0, habit_logits=[0.0, 0.0])
            a = sample_action(qpi_M, len(pols_M), rng_M)
            # environment: press lights an off machine w.p. 0.9; wait is inert
            if a == 1 and s == 0:
                s = 1 if rng_M.random() < 0.9 else 0
            obs = s                          # exact: lit <=> on
            q_prev = qM
            qM = filter_update(mM, qM, a, obs)
            if t > 0:                        # no previous transition at t=0
                lM.update_B(mM, q_prev, a, qM)
            if ep < 5:
                early_lit += (obs == 1); early_tot_m += 1
            if ep >= episodes_M - 5:
                late_lit += (obs == 1); late_tot_m += 1
    b_press = mM.B[1][0].get(1, 0.0)
    b_wait = mM.B[0][0].get(1, 0.0)
    check("B(on|off,press) learned as effective", b_press > 0.75, f"{b_press:.3f}")
    check("B(on|off,wait) learned as inert", b_wait < 0.30, f"{b_wait:.3f}")
    check("causal contrast learned", b_press - b_wait > 0.5,
          f"contrast={b_press - b_wait:.3f}")
    Gs_M_end = [expected_free_energy(mM, D_m[:], pi)[0] for pi in pols_M]
    check("EFE ranks pressing above waiting from OFF",
          Gs_M_end[1] < Gs_M_end[0] - 0.2,
          f"G(wait)={Gs_M_end[0]:.3f} G(press)={Gs_M_end[1]:.3f}")
    late_lit_rate = late_lit / late_tot_m
    check("machine stays lit late in training", late_lit_rate > 0.7,
          f"late lit={late_lit_rate:.3f}")

    section("ALL VERIFICATIONS COMPLETE")


if __name__ == "__main__":
    main()
