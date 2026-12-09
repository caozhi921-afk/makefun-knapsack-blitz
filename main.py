#!/usr/bin/env python3
"""Exact 0/1 knapsack solver (v2, rebuilt).

Input:  T then per case "N W" and N lines "weight value".
Output: one line per case, maximum total value within capacity W.

Single file, standard library only.  Hybrid dispatch:
 - trivial / zero-weight handling
 - bitset subset-sum when value == weight for every item
 - meet-in-the-middle for small N
 - DP by capacity when W is manageable
 - DP by total value when sum(values) is manageable
 - branch-and-bound (fractional bound) otherwise
"""
import sys


def solve_subset_sum(weights, W):
    bits = 1
    for w in weights:
        bits |= bits << w
    # keep only bits <= W
    bits &= (1 << (W + 1)) - 1
    return bits.bit_length() - 1


def enumerate_subsets(items):
    # v2: parallel weight/value lists built with comprehensions
    # (faster than tuple packing/unpacking for every subset).
    ws = [0]
    vs = [0]
    for w, v in items:
        ws += [x + w for x in ws]
        vs += [x + v for x in vs]
    return list(zip(ws, vs))


def prune_pareto(pairs, W):
    # keep, for increasing weight, strictly increasing value; drop weight > W
    pairs = [(w, v) for (w, v) in pairs if w <= W]
    pairs.sort(key=lambda x: (x[0], -x[1]))
    out = []
    best_v = -1
    for w, v in pairs:
        if v > best_v:
            out.append((w, v))
            best_v = v
    return out


def solve_mitm(items, W):
    n = len(items)
    half = n // 2
    left = prune_pareto(enumerate_subsets(items[:half]), W)
    right = prune_pareto(enumerate_subsets(items[half:]), W)
    # right is pareto: weights increasing, values increasing
    import bisect
    r_weights = [w for w, _ in right]
    r_values = [v for _, v in right]
    best = 0
    for w, v in left:
        rem = W - w
        i = bisect.bisect_right(r_weights, rem) - 1
        if i >= 0:
            cand = v + r_values[i]
            if cand > best:
                best = cand
        elif v > best:
            best = v
    return best


def solve_dp_capacity(items, W):
    # v2: slice-comprehension DP.  Building the candidate list with a
    # comprehension over two slices is measurably faster in CPython than an
    # explicit indexed loop (benchmarked ~1.4x on n=200, W=10000), because
    # slice copies and zip are C-level loops.
    dp = [0] * (W + 1)
    for w, v in items:
        if w == 0:
            continue
        head = dp[:W + 1 - w]
        tail = dp[w:]
        dp[w:] = [h + v if h + v > t else t for h, t in zip(head, tail)]
    return dp[W]


def solve_sparse(items, W, frontier_limit=40000):
    """Pareto-frontier (sparse) DP.  Frontier is two parallel lists
    fw/fv, weights strictly increasing and values strictly increasing.
    Returns None if the frontier grows past frontier_limit (caller then
    falls back to branch-and-bound)."""
    fw = [0]
    fv = [0]
    for w, v in items:
        n = len(fw)
        merged_w = []
        merged_v = []
        a = 0
        b = 0
        best = -1
        # two-pointer merge of frontier and frontier shifted by (w, v);
        # both sequences are weight-sorted, so the merge is too.
        while a < n or b < n:
            if b >= n or (a < n and fw[a] < fw[b] + w):
                cw = fw[a]; cv = fv[a]; a += 1
            elif a >= n or fw[b] + w < fw[a]:
                cw = fw[b] + w; cv = fv[b] + v; b += 1
            else:
                cw = fw[a]
                sv = fv[b] + v
                cv = fv[a] if fv[a] >= sv else sv
                a += 1; b += 1
            if cw > W:
                # merge order is by weight, but the other stream may still
                # yield a weight <= W only if its next weight is smaller,
                # which cannot happen in a sorted merge; safe to stop when
                # both streams' next weights exceed W.
                if a < n and fw[a] <= W:
                    continue
                if b < n and fw[b] + w <= W:
                    continue
                # both exhausted within capacity; remaining entries exceed W
                # but we must still consume? No: all remaining weights are
                # >= cw > W, so they are irrelevant.
                break
            if cv > best:
                merged_w.append(cw); merged_v.append(cv); best = cv
        if len(merged_w) > frontier_limit:
            return None
        fw = merged_w; fv = merged_v
        if not fw:
            return 0
    return fv[-1]


def solve_dp_value(items, total_v):
    INF = 10 ** 30
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    for w, v in items:
        for val in range(total_v, v - 1, -1):
            prev = dp[val - v]
            if prev != INF:
                cand = prev + w
                if cand < dp[val]:
                    dp[val] = cand
    best = 0
    # caller passes capacity separately via closure? we need W; handled in wrapper
    return dp


def solve_branch_and_bound(items, W):
    # v2 branch-and-bound: density order, O(log n) fractional bound from
    # prefix sums, iterative stack, stronger multi-greedy lower bound.
    import bisect
    order = sorted(items, key=lambda x: x[1] / x[0] if x[0] else float('inf'), reverse=True)
    ws = [w for w, _ in order]
    vs = [v for _, v in order]
    n = len(order)
    pw = [0] * (n + 1)
    pv = [0] * (n + 1)
    for i in range(n):
        pw[i + 1] = pw[i] + ws[i]
        pv[i + 1] = pv[i] + vs[i]
    best = 0
    # density greedy
    cw = 0; cv = 0
    for i in range(n):
        if cw + ws[i] <= W:
            cw += ws[i]; cv += vs[i]
    best = cv
    for key in (lambda x: -x[1], lambda x: x[0]):
        cw = 0; cv = 0
        for w, v in sorted(items, key=key):
            if cw + w <= W:
                cw += w; cv += v
        if cv > best: best = cv
    for w, v in items:
        if w <= W and v > best: best = v

    def bound(idx, weight, value):
        rem = W - weight
        if rem <= 0 or idx >= n:
            return float(value)
        target = pw[idx] + rem
        k = bisect.bisect_right(pw, target, idx + 1, n + 1) - 1
        if k >= n:
            return float(value + (pv[n] - pv[idx]))
        full = pv[k] - pv[idx]
        rem2 = rem - (pw[k] - pw[idx])
        return value + full + vs[k] * rem2 / ws[k]

    stack = [(0, 0, 0)]
    while stack:
        idx, weight, value = stack.pop()
        if value > best: best = value
        if idx >= n: continue
        if bound(idx, weight, value) <= best: continue
        w = ws[idx]; v = vs[idx]
        stack.append((idx + 1, weight, value))
        if weight + w <= W:
            stack.append((idx + 1, weight + w, value + v))
    return best


def solve_one(items, W):
    # zero-weight positive-value items are always taken
    base = 0
    filtered = []
    total_w = 0
    total_v = 0
    for w, v in items:
        if v <= 0:
            continue
        if w == 0:
            base += v
            continue
        if w > W:
            continue
        filtered.append((w, v))
        total_w += w
        total_v += v
    if not filtered:
        return base
    if total_w <= W:
        return base + total_v

    # subset-sum special case
    if all(w == v for w, v in filtered):
        return base + solve_subset_sum([w for w, _ in filtered], W)

    n = len(filtered)
    # v2 cost-model dispatch (benchmark-driven: v1 sent every n<=40 case to
    # MITM, but DP-by-capacity is far cheaper when W is small, e.g.
    # n=30, W=1000 costs 30k DP cells vs 2^15 subset enumerations).
    dp_cap_cost = W * n
    dp_val_cost = total_v * n
    mitm_cost = (1 << (n // 2)) if n <= 60 else float('inf')

    if dp_cap_cost <= 2000000 and dp_cap_cost <= mitm_cost:
        return base + solve_dp_capacity(filtered, W)
    if dp_val_cost <= 2000000 and dp_val_cost <= mitm_cost:
        dp = solve_dp_value(filtered, total_v)
        for val in range(total_v, -1, -1):
            if dp[val] <= W:
                return base + val
    if n <= 42:
        return base + solve_mitm(filtered, W)
    if W <= 200000 and dp_cap_cost <= 30000000:
        return base + solve_dp_capacity(filtered, W)
    if total_v <= 200000 and dp_val_cost <= 30000000:
        dp = solve_dp_value(filtered, total_v)
        for val in range(total_v, -1, -1):
            if dp[val] <= W:
                return base + val
    # Sparse Pareto DP for large-capacity moderate-n instances; it returns
    # None if the frontier explodes, in which case B&B takes over.
    if n <= 400:
        sparse_ans = solve_sparse(filtered, W)
        if sparse_ans is not None:
            return base + sparse_ans
    return base + solve_branch_and_bound(filtered, W)


def solve():
    data = list(map(int, sys.stdin.buffer.read().split()))
    if not data:
        return
    it = iter(data)
    t = next(it)
    out_lines = []
    for _ in range(t):
        try:
            n = next(it)
            W = next(it)
        except StopIteration:
            break
        items = []
        for _ in range(n):
            try:
                w = next(it); v = next(it)
            except StopIteration:
                break
            items.append((w, v))
        out_lines.append(str(solve_one(items, W)))
    sys.stdout.write("\n".join(out_lines))
    if out_lines:
        sys.stdout.write("\n")


if __name__ == "__main__":
    solve()
