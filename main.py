#!/usr/bin/env python3
"""Exact 0/1 knapsack solver.

Reads T test cases from stdin. Each case: a line "N W", then N lines
"weight value". Prints the maximum total value within capacity W,
one line per case.

Strategy is chosen per case by instance shape:
  - meet-in-the-middle for small N,
  - capacity/value DP when the table is small enough,
  - branch-and-bound (density order + fractional-knapsack bound)
    for large instances, with a sparse Pareto-frontier DP as fallback.
Only the standard library is used.
"""

import sys
from bisect import bisect_right

sys.setrecursionlimit(1000000)


def solve_mitm(items, cap):
    """Meet-in-the-middle: enumerate both halves, prune dominated states."""
    n = len(items)
    half = n // 2
    left, right = items[:half], items[half:]

    def enumerate_states(part):
        states = [(0, 0)]
        for w, v in part:
            states += [(sw + w, sv + v) for sw, sv in states if sw + w <= cap]
        # Keep only Pareto-optimal states: weight ascending, value strictly rising.
        states.sort()
        pruned = []
        best_v = -1
        for w, v in states:
            if v > best_v:
                pruned.append((w, v))
                best_v = v
        return pruned

    left_states = enumerate_states(left)
    right_states = enumerate_states(right)
    right_weights = [w for w, _ in right_states]

    best = 0
    for w, v in left_states:
        idx = bisect_right(right_weights, cap - w) - 1
        if idx >= 0:
            total = v + right_states[idx][1]
            if total > best:
                best = total
    return best


def solve_dp(items, cap):
    """DP over whichever dimension (capacity or total value) is smaller."""
    total_value = sum(v for _, v in items)
    if cap <= total_value:
        dp = [0] * (cap + 1)
        for w, v in items:
            if w > cap:
                continue
            # dp[c] = max(dp[c], dp[c - w] + v), computed right-to-left via slices.
            shifted = [x + v for x in dp[: cap + 1 - w]]
            dp[w:] = list(map(max, dp[w:], shifted))
        return dp[cap]
    # DP over value: dp[v] = minimum weight achieving value v.
    inf = cap + 1
    dp = [inf] * (total_value + 1)
    dp[0] = 0
    reached = 0
    for w, v in items:
        shifted = [x + w for x in dp[: reached + 1]]
        segment = dp[v : v + reached + 1]
        dp[v : v + reached + 1] = list(map(min, segment, shifted))
        reached += v
    best = 0
    for v in range(total_value, -1, -1):
        if dp[v] <= cap:
            best = v
            break
    return best


class _NodeLimit(Exception):
    pass


def solve_branch_and_bound(items, cap, node_limit=3_000_000):
    """DFS branch-and-bound, items in value-density order.

    The upper bound is the fractional-knapsack relaxation of the
    remaining items, computed with prefix sums + binary search.
    """
    items = sorted(items, key=lambda it: it[1] / it[0], reverse=True)
    n = len(items)
    weights = [w for w, _ in items]
    values = [v for _, v in items]

    prefix_w = [0] * (n + 1)
    prefix_v = [0] * (n + 1)
    for i in range(n):
        prefix_w[i + 1] = prefix_w[i] + weights[i]
        prefix_v[i + 1] = prefix_v[i] + values[i]

    # Greedy lower bound (density order), also consider best single item.
    best = 0
    room, gained = cap, 0
    for w, v in items:
        if w <= room:
            room -= w
            gained += v
    best = max(gained, max(values))

    nodes = 0

    def bound(idx, room):
        """Fractional-knapsack value obtainable from items[idx:] within room."""
        # Largest k such that items[idx:k] fit entirely.
        k = bisect_right(prefix_w, prefix_w[idx] + room, idx, n + 1) - 1
        total = prefix_v[k] - prefix_v[idx]
        leftover = room - (prefix_w[k] - prefix_w[idx])
        if k < n and leftover > 0:
            total += values[k] * leftover / weights[k]
        return total

    # Iterative DFS; stack entries are (idx, room, gained).
    stack = [(0, cap, 0)]
    while stack:
        idx, room, gained = stack.pop()
        nodes += 1
        if nodes > node_limit:
            raise _NodeLimit
        if gained > best:
            best = gained
        if idx >= n:
            continue
        if gained + bound(idx, room) <= best:
            continue
        w, v = weights[idx], values[idx]
        # Exclude branch pushed first so the include branch is explored first.
        stack.append((idx + 1, room, gained))
        if w <= room:
            stack.append((idx + 1, room - w, gained + v))
    return best


def solve_frontier(items, cap):
    """Sparse Pareto-frontier DP: states are (weight, value), both rising."""
    frontier_w = [0]
    frontier_v = [0]
    for w, v in items:
        # Merge frontier with frontier shifted by (w, v), pruning dominated.
        merged_w = []
        merged_v = []
        i = j = 0
        size = len(frontier_w)
        best_v = -1
        while i < size or j < size:
            if j >= size or (i < size and frontier_w[i] <= frontier_w[j] + w):
                cw, cv = frontier_w[i], frontier_v[i]
                i += 1
            else:
                cw, cv = frontier_w[j] + w, frontier_v[j] + v
                j += 1
            if cw > cap:
                # Shifted states only get heavier; plain states may still fit.
                if j <= size and cw - w > cap:
                    pass
                continue
            if cv > best_v:
                if merged_w and merged_w[-1] == cw:
                    merged_v[-1] = cv
                else:
                    merged_w.append(cw)
                    merged_v.append(cv)
                best_v = cv
        frontier_w, frontier_v = merged_w, merged_v
    return frontier_v[-1] if frontier_v else 0


def solve_case(n, cap, pairs):
    base = 0
    items = []
    for w, v in pairs:
        if v <= 0:
            continue
        if w <= 0:
            base += v
        elif w <= cap:
            items.append((w, v))
    if not items or cap <= 0:
        return base

    if sum(w for w, _ in items) <= cap:
        return base + sum(v for _, v in items)

    count = len(items)
    if count <= 36:
        return base + solve_mitm(items, cap)

    total_value = sum(v for _, v in items)
    table = count * min(cap, total_value)
    if table <= 40_000_000:
        return base + solve_dp(items, cap)

    try:
        return base + solve_branch_and_bound(items, cap)
    except _NodeLimit:
        return base + solve_frontier(items, cap)


def main():
    data = list(map(int, sys.stdin.buffer.read().split()))
    if not data:
        return
    pos = 0
    t = data[pos]
    pos += 1
    out_lines = []
    for _ in range(t):
        if pos + 1 >= len(data):
            break
        n, cap = data[pos], data[pos + 1]
        pos += 2
        pairs = []
        for _ in range(n):
            if pos + 1 >= len(data):
                break
            pairs.append((data[pos], data[pos + 1]))
            pos += 2
        out_lines.append(str(solve_case(n, cap, pairs)))
    sys.stdout.write("\n".join(out_lines) + ("\n" if out_lines else ""))


if __name__ == "__main__":
    main()
