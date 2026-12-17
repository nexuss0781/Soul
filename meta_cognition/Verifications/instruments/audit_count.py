#!/usr/bin/env python3
"""Replicate the split-sample estimator audit of tests/meta_cognition_stage8_acceptance.rs.

The audit count and the violation decision are functions of the acceptance RNG and
SaturatingEstimator only, so both can be re-derived without a Rust toolchain. This
script mirrors engine.rs's audit condition, the AcceptanceRng in the acceptance test,
and estimator.rs's fit() byte-for-byte in IEEE-754 double arithmetic.

Reported: the number of audits in the 5000-epoch clean run, the violations among them,
the resulting rate, and the margin of every decision (so a reader can see that no
decision sits near the threshold).
"""
import math

MASK64 = (1 << 64) - 1
LN_2 = math.log(2.0)


class AcceptanceRng:
    """SplitMix64 + Box-Muller, exactly as tests/meta_cognition_stage8_acceptance.rs."""

    def __init__(self, seed):
        self.s = seed & MASK64

    def _next(self):
        self.s = (self.s + 0x9E3779B97F4A7C15) & MASK64
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return (z ^ (z >> 31)) & MASK64

    def unit(self):
        return float(self._next() >> 11) / 9007199254740992.0

    def normal(self):
        u = max(self.unit(), 5e-324)
        v = self.unit()
        return math.sqrt(-2.0 * math.log(u)) * math.cos(math.tau * v)


B = 0.5
EPS = 1.0e-12
MAX_ITER = 200
MIN_SAMPLES = 32


def scale_for(alpha):
    return math.sqrt(2.0 * -math.log(alpha))


def log_sum_exp3(first, second, third):
    maximum = max(first, max(second, third))
    return maximum + math.log(
        math.exp(first - maximum) + math.exp(second - maximum) + math.exp(third - maximum)
    )


def psi(x, b=B):
    if x == 0.0:
        return 0.0
    magnitude = abs(x)
    if magnitude <= 1.0:
        log_term = math.log1p(magnitude / b + magnitude * magnitude)
    else:
        log_magnitude = math.log(magnitude)
        log_term = log_sum_exp3(0.0, log_magnitude - math.log(b), 2.0 * log_magnitude)
    return math.copysign(b * log_term, x)


def score_at(samples, location, root_scale, b=B):
    """Kahan-compensated summation, mirroring estimator.rs's score_at."""
    total = 0.0
    correction = 0.0
    for sample in samples:
        scaled = root_scale * (sample - location)
        adjusted = psi(scaled, b) - correction
        nxt = total + adjusted
        correction = (nxt - total) - adjusted
        total = nxt
    return total


def sample_bounds(samples):
    return min(samples), max(samples)


def bisect(samples, lower, upper, root_scale):
    iterations = 0
    while True:
        midpoint = lower * 0.5 + upper * 0.5
        half_interval = abs(upper * 0.5 - lower * 0.5)
        relative_scale = max(abs(midpoint), 1.0)
        if half_interval <= EPS * relative_scale:
            return midpoint, iterations
        if iterations >= MAX_ITER:
            raise RuntimeError("BracketFailure")
        score = score_at(samples, midpoint, root_scale)
        if score > 0.0:
            lower = midpoint
        elif score < 0.0:
            upper = midpoint
        else:
            return midpoint, iterations + 1
        iterations += 1


def fit(samples, alpha):
    n = float(len(samples))
    a = scale_for(alpha)
    a_squared = a * a
    denominator = n - a_squared
    if not math.isfinite(denominator) or denominator <= 0.0:
        raise RuntimeError("InsufficientSamples")
    lower, upper = sample_bounds(samples)
    if lower >= upper:
        raise RuntimeError("BracketFailure")
    location_scale = a / math.sqrt(n)
    if not (score_at(samples, lower, location_scale) > 0.0 and
            score_at(samples, upper, location_scale) < 0.0):
        raise RuntimeError("BracketFailure")
    ordered = sorted(samples)
    centre = ordered[len(ordered) // 2]
    squared = [(s - centre) ** 2 for s in samples]
    scale_scale = a * B / n
    variance, _ = bisect(squared, *sample_bounds(squared), scale_scale)
    half_width = math.sqrt(a_squared * variance / denominator)
    location, _ = bisect(samples, lower, upper, location_scale)
    return location, half_width


def main():
    # samples.push happens before the audit; epoch is read before epoch += 1,
    # so step t observes epoch == t and holds t+1 retained observations.
    rng = AcceptanceRng(77)
    samples = []
    for _ in range(5000):
        samples.append(1.0 + rng.normal())
        rng.normal()  # increment: rng.normal()

    alpha = 0.1 / 2.0
    decisions = []
    for t in range(100, 5000, 100):
        length = t + 1
        if length < 64:
            continue
        midpoint = length // 2
        first = fit(samples[:midpoint], alpha)
        second = fit(samples[midpoint:], alpha)
        gap = abs(first[0] - second[0])
        limit = first[1] + second[1]
        decisions.append((t, gap, limit, gap - limit))

    violations = sum(1 for _, _, _, margin in decisions if margin > 0.0)
    trials = len(decisions)
    rate = violations / trials
    print(f"split-sample estimator audit: violations={violations}, trials={trials}, "
          f"rate={rate:.6f}, limit={2.0 * 0.1:.6f}")
    tightest = min(decisions, key=lambda d: abs(d[3]))
    print(f"tightest decision: epoch={tightest[0]} gap={tightest[1]:.9f} "
          f"limit={tightest[2]:.9f} margin={tightest[3]:+.9f}")
    print(f"closest approach to the threshold: {abs(tightest[3]):.3e}")


if __name__ == "__main__":
    main()
