"""Independent test of the enhancement-graph facts used for majority dynamics on a torus.

A  at each effective flip, the new-spin graph neighbours of x are joined inside the
   3x3 box without x, and so are the old-spin ones
B  after every flip, equal-spin graph edges carry equal initial-component labels
C  at the horizon, nearest-neighbour clusters equal enhanced-graph clusters
D  a label never leaves the 1-neighbourhood of its initial component
E  the indicator of one label follows majority dynamics on its own
F  raising initial spins (same clocks, same horizon) keeps enhanced 1-connections

Mode "right" is the paper's diagonal rule; "wrong" and "none" are controls.
Pass rule, fixed before the first run: "right" has zero failures in every check,
each control has at least one.
"""
import random
import sys

NN = ((1, 0), (-1, 0), (0, 1), (0, -1))


def neighbours(N):
    return [[((x + dx) % N) * N + (y + dy) % N for dx, dy in NN]
            for x in range(N) for y in range(N)]


def unstable(nb, eta, v):
    ones = sum(eta[u] for u in nb[v])
    return ones >= 3 if eta[v] == 0 else ones <= 1


class Clock:
    """One fixed sequence of rings, shared by coupled systems."""

    def __init__(self, n, seed):
        self.n = n
        self.stream = random.Random(seed)
        self.rings = []

    def ring(self, k):
        while len(self.rings) <= k:
            self.rings.append(self.stream.randrange(self.n))
        return self.rings[k]


def run(nb, eta0, clock):
    """Flips as (ring index, site), run until no site is unstable."""
    eta = eta0[:]
    bad = {v for v in range(len(eta)) if unstable(nb, eta, v)}
    flips = []
    k = 0
    while bad:
        v = clock.ring(k)
        if v in bad:
            eta[v] ^= 1
            flips.append((k, v))
            for u in [v] + nb[v]:
                if unstable(nb, eta, u):
                    bad.add(u)
                else:
                    bad.discard(u)
        k += 1
    return flips


def graph(N, nb, eta0, flips, mode):
    adj = [set(nb[v]) for v in range(N * N)]
    if mode == "none":
        return adj
    first = {}
    for k, v in flips:
        first.setdefault(v, k)
    for x in range(N):
        for y in range(N):
            a = x * N + y
            b = ((x + 1) % N) * N + y
            c = ((x + 1) % N) * N + (y + 1) % N
            d = x * N + (y + 1) % N
            if not (eta0[a] == eta0[c] != eta0[b] == eta0[d]):
                continue
            hit = [(first[v], v) for v in (a, b, c, d) if v in first]
            if not hit:
                continue
            w = min(hit)[1]
            for u, v in ((a, c), (b, d)):
                if (eta0[u] != eta0[w]) == (mode == "right"):
                    adj[u].add(v)
                    adj[v].add(u)
    return adj


def components(adj, spin):
    lab = [-1] * len(spin)
    for s in range(len(spin)):
        if lab[s] >= 0:
            continue
        lab[s] = s
        stack = [s]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if lab[v] < 0 and spin[v] == spin[u]:
                    lab[v] = s
                    stack.append(v)
    return lab


def box_connected(N, adj, eta, x, targets):
    if len(targets) < 2:
        return True
    cx, cy = divmod(x, N)
    box = {((cx + i) % N) * N + (cy + j) % N for i in (-1, 0, 1) for j in (-1, 0, 1)} - {x}
    s = eta[targets[0]]
    seen = {targets[0]}
    stack = [targets[0]]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v in box and v not in seen and eta[v] == s:
                seen.add(v)
                stack.append(v)
    return all(t in seen for t in targets)


def torus_dist(N, u, v):
    ux, uy = divmod(u, N)
    vx, vy = divmod(v, N)
    dx, dy = abs(ux - vx), abs(uy - vy)
    return max(min(dx, N - dx), min(dy, N - dy))


def trial(N, p, rng, mode, fails):
    n = N * N
    nb = neighbours(N)
    eta0 = [1 if rng.random() < p else 0 for _ in range(n)]
    clock = Clock(n, rng.getrandbits(48))
    all_flips = run(nb, eta0, clock)
    end = all_flips[-1][0] + 1 if all_flips else 0
    horizon = None if rng.random() < 0.5 else rng.randrange(end + 1)
    flips = [f for f in all_flips if horizon is None or f[0] < horizon]
    adj = graph(N, nb, eta0, flips, mode)
    lab0 = components(adj, eta0)
    lab = lab0[:]
    eta = eta0[:]
    members = {}
    for v in range(n):
        members.setdefault(lab0[v], []).append(v)
    big = max(members, key=lambda c: len(members[c]))
    zeta = [1 if lab0[v] == big else 0 for v in range(n)]
    carried = [{lab0[v]} for v in range(n)]
    e_ok = True
    flip_at = dict(flips)
    last = horizon if horizon is not None else end
    for k in range(last):
        x = clock.ring(k)
        if k in flip_at:
            new = 1 - eta[x]
            if not box_connected(N, adj, eta, x, [v for v in adj[x] if eta[v] == new]):
                fails["A_new"] += 1
            if not box_connected(N, adj, eta, x, [v for v in adj[x] if eta[v] != new]):
                fails["A_old"] += 1
            src = next(v for v in nb[x] if eta[v] == new)
            eta[x] = new
            lab[x] = lab[src]
            carried[x].add(lab[x])
            if any(eta[v] == new and lab[v] != lab[x] for v in adj[x]):
                fails["B"] += 1
        ones = sum(zeta[u] for u in nb[x])
        if zeta[x] == 0 and ones >= 3:
            zeta[x] = 1
        elif zeta[x] == 1 and ones <= 1:
            zeta[x] = 0
        if e_ok and zeta[x] != (1 if lab[x] == big else 0):
            fails["E"] += 1
            e_ok = False
    if components([set(nb[v]) for v in range(n)], eta) != components(adj, eta):
        fails["C"] += 1
    for v in range(n):
        for c in carried[v]:
            if min(torus_dist(N, v, m) for m in members[c]) > 1:
                fails["D"] += 1
    high = [1 if eta0[v] == 1 or rng.random() < 0.15 else 0 for v in range(n)]
    flips_h = [f for f in run(nb, high, clock) if horizon is None or f[0] < horizon]
    lab_h = components(graph(N, nb, high, flips_h, mode), high)
    for ms in members.values():
        if eta0[ms[0]] == 1 and len({lab_h[m] for m in ms}) > 1:
            fails["F"] += 1
    return len(flips)


def main():
    mode, trials, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    rng = random.Random(seed)
    fails = {k: 0 for k in ("A_new", "A_old", "B", "C", "D", "E", "F")}
    used = 0
    for _ in range(trials):
        used += trial(rng.choice((6, 10, 16, 24)), rng.choice((0.2, 0.35, 0.5, 0.65, 0.8)), rng, mode, fails)
    bad = sum(fails.values())
    ok = bad == 0 if mode == "right" else bad > 0
    print(mode, "trials", trials, "flips", used, "failures", fails, "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


main()
