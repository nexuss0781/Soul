// D3: Thm 4.2 (conservation) is an exact per-step identity.
// In C++, signed overflow is UB, so the optimiser may DELETE the check that
// enforces the invariant -- and it does, at -O2.
// Compile BOTH ways to see the difference:
//   g++ -O0 -std=c++17 ub_demo.cpp -o ub_O0 && ./ub_O0
//   g++ -O2 -std=c++17 ub_demo.cpp -o ub_O2 && ./ub_O2
#include <cstdio>
#include <climits>

bool conservation_holds(int a, int b) {
    int sum = a + b;   /* signed overflow = undefined behaviour */
    return sum >= a;   /* under UB the optimiser may assume this is always true */
}

int main() {
    volatile int big = INT_MAX;
    printf("conservation_holds(INT_MAX, 1) = %s\n",
           conservation_holds(big, 1) ? "true (check removed)" : "false (check intact)");
    return 0;
}
