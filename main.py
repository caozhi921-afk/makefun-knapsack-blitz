#!/usr/bin/env python3
"""Exact 0/1 knapsack solver (hybrid: bitset / meet-in-the-middle /
capacity DP / value DP / branch-and-bound).

Reads T test cases from stdin, prints the exact optimum value per case.
Standard library only.  Every strategy is exact; the choice between them
depends only on the case's size parameters (N, W, sum of values), never
on any clock, so the answers are deterministic.
"""

import sys
from bisect import bisect_right


# --------------------------------------------------------------------------
# Strategy 1: subset-sum bitset, used when value == weight for every item.
# A Python int is a bitset: bit k set <=> total weight k is achievable.
# --------------------------------------------------------------------------
def solve_subset_sum(weights, cap):
    bits = 1
    for w in weights:
        bits |= bits << w
    # Mask off bits above cap, then take the highest remaining set bit.
    bits &= (1 << (cap + 1)) - 1
    return bits.bit_length() - 1


# --------------------------------------------------------------------------
# Strategy 2: meet-in-the-middle.  Enumerate both halves, Pareto-prune the
# second half, then bisect it for every subset of the first half.
# --------------------------------------------------------------------------
def _subsets(items):
    subs = [(0, 0)]
    for w, v in items:
        subs += [(sw + w, sv + v) for sw, sv in subs]
    return subs


def solve_mitm(weights, values, cap):
    n = len(weights)
    mid = n // 2
    left = _subsets(list(zip(weights[:mid], values[:mid])))
    right = _subsets(list(zip(weights[mid:], values[mid:])))

    # Pareto-prune the right half: sorted by weight, keep only entries whose
    # value strictly exceeds every lighter entry's value.
    right.sort()
    rw = []
    rv = []
    best_v = -1
    for w, v in right:
        if v > best_v:
            rw.append(w)
            rv.append(v)
            best_v = v

    ans = 0
    for w, v in left:
        if w > cap:
            continue
        i = bisect_right(rw, cap - w) - 1
        if i >= 0:
            total = v + rv[i]
            if total > ans:
                ans = total
        elif v > ans:
            ans = v
    return ans


# --------------------------------------------------------------------------
# Strategy 3: classic DP over capacity.  dp[w] = best value with weight <= w.
# --------------------------------------------------------------------------
def solve_dp_capacity(weights, values, cap):
    dp = [0] * (cap + 1)
    for wi, vi in zip(weights, values):
        if wi > cap:
            continue
        # Walk downwards so each item is used at most once.  (An earlier
        # map(max, ...)/list-slicing variant was benchmarked and was
        # *slower*: it allocates a fresh O(cap) list per item.)
        for w in range(cap, wi - 1, -1):
            nv = dp[w - wi] + vi
            if nv > dp[w]:
                dp[w] = nv
    return dp[cap]


# --------------------------------------------------------------------------
# Strategy 4: DP over total value.  dp[v] = minimum weight achieving value v.
# --------------------------------------------------------------------------
def solve_dp_value(weights, values, cap):
    total_v = sum(values)
    inf = cap + sum(weights) + 1  # any weight above cap is "unreachable"
    dp = [inf] * (total_v + 1)
    dp[0] = 0
    for wi, vi in zip(weights, values):
        for v in range(total_v, vi - 1, -1):
            prev = dp[v - vi]
            if prev != inf:
                nv = prev + wi
                if nv < dp[v]:
                    dp[v] = nv
    ans = total_v
    while dp[ans] > cap:
        ans -= 1
    return ans


# --------------------------------------------------------------------------
# Strategy 5: branch-and-bound over items sorted by decreasing density.
# The fractional (LP) upper bound for a node is computed in O(log n) from
# prefix sums: in density order the LP relaxation greedily takes a
# contiguous run of items plus a fraction of the next one.  The bound is
# floored with exact integer arithmetic, and floor(LP) is a valid upper
# bound for the integer optimum, so pruning against it stays exact.
# --------------------------------------------------------------------------
def solve_branch_bound(weights, values, cap, node_limit=None):
    """Exact branch-and-bound.  If node_limit is given and the search
    expands more nodes than that, returns None (the caller then falls
    back to a DP strategy).  The limit counts search nodes -- a
    deterministic work measure, not a clock -- so whether the fallback
    triggers is a pure function of the input, and the fallback is itself
    exact, so answers never change."""
    n = len(weights)
    order = sorted(range(n), key=lambda i: values[i] / weights[i], reverse=True)
    ws = [weights[i] for i in order]
    vs = [values[i] for i in order]

    pref_w = [0] * (n + 1)
    pref_v = [0] * (n + 1)
    for i in range(n):
        pref_w[i + 1] = pref_w[i] + ws[i]
        pref_v[i + 1] = pref_v[i] + vs[i]

    # Incumbent: plain greedy by density, plus the best single item.
    best = 0
    rem = cap
    greedy = 0
    for i in range(n):
        if vs[i] > best and ws[i] <= cap:
            best = vs[i]
        if ws[i] <= rem:
            rem -= ws[i]
            greedy += vs[i]
    if greedy > best:
        best = greedy

    # Iterative DFS, include-branch first.  The descent along the
    # include path is done in registers (only the exclude sibling of
    # each node on the path is pushed), which visits exactly the same
    # nodes in exactly the same order as pushing both children, but
    # with one push per node instead of up to two pushes plus a pop.
    stack = [(0, cap, 0)]
    push = stack.append
    pop = stack.pop
    br = bisect_right
    pw = pref_w
    pv = pref_v
    nodes = 0
    while stack:
        i, rem, val = pop()
        while True:
            nodes += 1
            if node_limit is not None and nodes > node_limit:
                return None
            if i == n:
                if val > best:
                    best = val
                break
            # Upper bound: LP relaxation over items i..n-1, capacity rem.
            limit = pw[i] + rem
            j = br(pw, limit, i + 1) - 1  # last item fully taken by LP run
            if j >= n:
                bound = val + (pv[n] - pv[i])
            else:
                used_w = pw[j] - pw[i]
                bound = val + (pv[j] - pv[i]) + (rem - used_w) * vs[j] // ws[j]
            if bound <= best:
                break
            wi = ws[i]
            if wi > rem:
                # Item i cannot be taken: the exclude child is the only
                # child, so step to it in place instead of push + pop.
                i += 1
                continue
            # Push the exclude sibling, then take the include branch in
            # registers; it is fully explored before that sibling pops.
            push((i + 1, rem, val))
            rem -= wi
            val += vs[i]
            i += 1
    return best


# --------------------------------------------------------------------------
# Per-case dispatch.  Thresholds were tuned with the local benchmark
# harness (see REPORT.md); they depend only on sizes, never on time.
# --------------------------------------------------------------------------
DP_OPS_LIMIT = 40_000_000   # max N*W (or N*sumV) work for a DP strategy
MITM_MAX_N = 40             # meet-in-the-middle up to this many items
BB_NODE_LIMIT = 2_000_000   # deterministic B&B node budget before DP fallback


def solve_case(weights, values, cap):
    # Drop items that can never fit; short-circuit trivial cases.
    pairs = [(w, v) for w, v in zip(weights, values) if w <= cap]
    if not pairs:
        return 0
    total_w = sum(w for w, _ in pairs)
    if total_w <= cap:
        return sum(v for _, v in pairs)
    if len(pairs) == 1:
        return pairs[0][1]

    weights = [w for w, _ in pairs]
    values = [v for _, v in pairs]
    n = len(pairs)

    # Special case: value == weight everywhere -> bitset subset-sum.
    if weights == values:
        return solve_subset_sum(weights, cap)

    if n <= MITM_MAX_N:
        # MITM costs ~2^(n/2); the capacity DP costs ~n*cap.  Take the
        # cheaper estimate (cap DP wins for tiny capacities).
        if cap * n < (1 << (n // 2 + 4)):
            return solve_dp_capacity(weights, values, cap)
        return solve_mitm(weights, values, cap)

    total_v = sum(values)
    cap_ops = cap * n
    val_ops = total_v * n
    cheap_ops = min(cap_ops, val_ops)
    # Truly cheap DP (<= ~100k inner steps, a few ms at most): run the
    # cheaper DP directly, with no search setup overhead.
    if cheap_ops <= 100_000:
        if cap_ops <= val_ops:
            return solve_dp_capacity(weights, values, cap)
        return solve_dp_value(weights, values, cap)
    # Otherwise try branch-and-bound first: on typical random instances
    # it finishes in a tiny fraction of the DP time.  If the instance is
    # adversarial for search (deterministic node budget exceeded), fall
    # back to whichever DP is cheaper -- still exact.  When that DP
    # fallback is itself cheap (<= 3M steps), scale the node budget to
    # its cost: one search node costs roughly as much as ~6 DP steps,
    # so a budget of ops//6 keeps the worst case (budget burn, then the
    # DP) within ~2x of running the DP alone, while random instances
    # in this band finish in a few thousand nodes.  (Measured on the
    # medium benchmark band: B&B < 1 ms per case vs 120-300 ms for the
    # DP the old threshold dispatched to.)
    if cheap_ops <= 3_000_000:
        budget = max(20_000, cheap_ops // 6)
    else:
        budget = BB_NODE_LIMIT
    ans = solve_branch_bound(weights, values, cap, node_limit=budget)
    if ans is not None:
        return ans
    if cap_ops <= val_ops and cap_ops <= DP_OPS_LIMIT:
        return solve_dp_capacity(weights, values, cap)
    if val_ops <= DP_OPS_LIMIT:
        return solve_dp_value(weights, values, cap)
    # Both DPs are beyond the work limit and B&B blew its budget: rerun
    # B&B unbounded (exact, just potentially slow) rather than the
    # even larger DP.
    return solve_branch_bound(weights, values, cap)


def main():
    data = list(map(int, sys.stdin.buffer.read().split()))
    if not data:
        return
    t = data[0]
    pos = 1
    out = []
    for _ in range(t):
        n = data[pos]
        cap = data[pos + 1]
        pos += 2
        end = pos + 2 * n
        nums = data[pos:end]
        pos = end
        weights = nums[0::2]
        values = nums[1::2]
        out.append(str(solve_case(weights, values, cap)))
    sys.stdout.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
