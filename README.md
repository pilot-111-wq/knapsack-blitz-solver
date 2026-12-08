# 0/1 Knapsack Blitz solver

An exact 0/1 knapsack solver in pure Python (standard library only),
built as a practice entry for a make.fun bounty.

Input: first line `T`, then per case a line `N W` followed by `N` lines
of `weight value`. Output: the maximum total value within capacity `W`,
one line per case.

The solver picks its strategy per instance shape:

- meet-in-the-middle for small `N`,
- capacity/value dynamic programming when the table is small enough,
- branch-and-bound with a fractional-knapsack upper bound for large
  instances, falling back to a sparse Pareto-frontier DP.

Run it with:

```sh
python3 main.py < input.txt
```
