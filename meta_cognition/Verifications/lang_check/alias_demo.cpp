// D2: Prop 2.2 requires prior and evidence to be DISTINCT buffers.
// This is the idiomatic C++ tempering function. It emits NO diagnostic on an
// aliased call and is silently wrong -- voiding the identity (2.1).
// Compiled: g++ -O2 -Wall -Wextra -std=c++17
#include <cstdio>
#include <cmath>

static void temper(double* prior, const double* evidence, double lam, int K) {
    double m = -1e300;
    double z[8];
    for (int i = 0; i < K; ++i) {
        z[i] = (1.0 - lam) * prior[i] + lam * evidence[i];
        if (z[i] > m) m = z[i];
    }
    double s = 0.0;
    for (int i = 0; i < K; ++i) s += std::exp(z[i] - m);
    double lse = m + std::log(s);
    for (int i = 0; i < K; ++i) prior[i] = z[i] - lse;
}

int main() {
    const int K = 6;
    const double lam = 0.35;
    double prior[6] = {0.2, -0.1, 0.5, -0.4, 0.9, 0.1};
    double evid[6]  = {1.0, 0.0, -1.0, 0.5, 0.2, -0.7};
    double correct[6], aliased[6];
    for (int i = 0; i < K; ++i) correct[i] = prior[i];
    for (int i = 0; i < K; ++i) aliased[i] = prior[i];

    temper(correct, evid, lam, K);
    temper(aliased, aliased, lam, K);   /* ALIASED: same buffer twice. Compiles. */

    printf("correct = ");
    for (int i = 0; i < K; ++i) printf("%9.6f ", correct[i]);
    printf("\naliased = ");
    for (int i = 0; i < K; ++i) printf("%9.6f ", aliased[i]);
    double tv = 0.0;
    for (int i = 0; i < K; ++i) tv += 0.5 * std::fabs(correct[i] - aliased[i]);
    printf("\nL1/2 divergence = %.6f\n", tv);
    printf("=> Prop 2.2 identity VOIDED, with no compiler diagnostic.\n");
    return 0;
}
