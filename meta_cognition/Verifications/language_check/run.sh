#!/bin/sh
# Reproduce the language verdict of Engineering.md §1.2, D2 and D3.
set -e
cd "$(dirname "$0")"
echo "=== D2: aliasing is silently accepted by the C++ compiler ==="
g++ -O2 -Wall -Wextra -std=c++17 alias_demo.cpp -o /tmp/alias_demo 2>&1
echo "(any diagnostic above would be a warning; none is emitted)"
/tmp/alias_demo

echo
echo "=== D3: the conservation invariant check survives -O0 and is deleted at -O2 ==="
g++ -O0 -std=c++17 ub_demo.cpp -o /tmp/ub_O0
g++ -O2 -std=c++17 ub_demo.cpp -o /tmp/ub_O2
printf 'g++ -O0 : '; /tmp/ub_O0
printf 'g++ -O2 : '; /tmp/ub_O2
echo
echo "=> Rust rejects D2 at compile time (disjoint borrows) and makes D3 impossible"
echo "   (integer overflow is defined). Neither is a flag; both are language semantics."
