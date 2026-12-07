"""
Program 4: Cuckoo Search (CS)
Application - Network Optimization: Software-Defined Network Load Balancing

A corporate network has 10 routers and 20 active data flows with varying
latency tolerances. Choose a routing path for every flow so that overall
link congestion cost is minimized and end-to-end delay stays below 50 ms
for all critical flows.
"""
import math
import random

# ---------------- 1. Define the Problem ----------------
ROUTERS = 10
#        (u, v, capacity Mbps, delay ms)  - links are bidirectional
LINKS = [(0, 1, 100, 8), (0, 2, 100, 10), (1, 3, 80, 9), (2, 3, 100, 7),
         (1, 4, 60, 12), (3, 5, 100, 8), (2, 6, 80, 11), (4, 5, 80, 9),
         (5, 7, 100, 10), (6, 7, 60, 9), (4, 8, 80, 13), (7, 9, 100, 8),
         (8, 9, 80, 10), (6, 8, 60, 14), (3, 7, 60, 12), (5, 8, 60, 11)]
CAPACITY, DELAY, ADJ = {}, {}, {r: [] for r in range(ROUTERS)}
for u, v, cap, dl in LINKS:
    for a, b in ((u, v), (v, u)):
        CAPACITY[(a, b)], DELAY[(a, b)] = cap, dl
        ADJ[a].append(b)

data = random.Random(11)                    # fixed set of 20 flows
FLOWS = []                                  # (src, dst, bandwidth Mbps, critical?)
while len(FLOWS) < 20:
    s, t = data.sample(range(ROUTERS), 2)
    FLOWS.append((s, t, data.randint(5, 20), data.random() < 0.5))
MAX_DELAY = 50                              # ms, for critical flows


def path_delay(path):
    return sum(DELAY[(a, b)] for a, b in zip(path, path[1:]))


def valid_paths(src, dst, critical, max_hops=6, k=8):
    """All simple paths (DFS), keeping the k lowest-delay paths that obey the delay bound."""
    found, stack = [], [(src, [src])]
    while stack:
        node, path = stack.pop()
        if node == dst:
            found.append(path)
            continue
        if len(path) <= max_hops:
            stack.extend((n, path + [n]) for n in ADJ[node] if n not in path)
    if critical:
        found = [p for p in found if path_delay(p) < MAX_DELAY]
    return sorted(found, key=path_delay)[:k]


PATHS = [valid_paths(s, t, c) for s, t, _, c in FLOWS]      # precomputed per flow


def link_loads(nest):
    load = {}
    for f, choice in enumerate(nest):
        path = PATHS[f][choice]
        for a, b in zip(path, path[1:]):
            key = (min(a, b), max(a, b))
            load[key] = load.get(key, 0) + FLOWS[f][2]
    return load


def cost(nest):
    """Congestion cost = sum over links of (load / capacity)^2."""
    return sum((l / CAPACITY[k]) ** 2 for k, l in link_loads(nest).items())


# ---------------- 2. Initialize Parameters ----------------
NUM_NESTS = 25
PA = 0.25
ITERATIONS = 300
BETA = 1.5


def levy_flight():
    sigma = (math.gamma(1 + BETA) * math.sin(math.pi * BETA / 2) /
             (math.gamma((1 + BETA) / 2) * BETA * 2 ** ((BETA - 1) / 2))) ** (1 / BETA)
    return random.gauss(0, sigma) / abs(random.gauss(0, 1)) ** (1 / BETA)


def random_nest():
    return [random.randrange(len(p)) for p in PATHS]


def cuckoo_search():
    # ---------------- 3. Initialize Population ----------------
    nests = [random_nest() for _ in range(NUM_NESTS)]
    # ---------------- 4. Evaluate Fitness ----------------
    costs = [cost(n) for n in nests]

    print("Iteration | Best congestion cost")
    print("-" * 33)
    for it in range(1, ITERATIONS + 1):
        # ---------------- 5. Generate New Solutions via Levy flights ----------------
        i = random.randrange(NUM_NESTS)
        new_nest = nests[i][:]
        k = round(abs(levy_flight())) % len(FLOWS) + 1      # number of flows to re-route
        for f in random.sample(range(len(FLOWS)), k):
            new_nest[f] = random.randrange(len(PATHS[f]))
        j = random.randrange(NUM_NESTS)
        if cost(new_nest) < costs[j]:
            nests[j], costs[j] = new_nest, cost(new_nest)

        # ---------------- 6. Abandon Worst Nests ----------------
        order = sorted(range(NUM_NESTS), key=lambda n: costs[n])
        for n in order[-int(PA * NUM_NESTS):]:
            nests[n] = random_nest()
            costs[n] = cost(nests[n])

        # ---------------- 7. Iterate ----------------
        if it == 1 or it % 30 == 0:
            print(f"{it:9d} | {min(costs):.4f}")
    best = min(range(NUM_NESTS), key=lambda n: costs[n])
    return nests[best], costs[best]


# ---------------- 8. Output the Best Solution ----------------
if __name__ == "__main__":
    print(f"Cuckoo Search - SDN Load Balancing ({ROUTERS} routers, {len(LINKS)} links, {len(FLOWS)} flows)")
    print(f"Nests={NUM_NESTS}, pa={PA}, Iterations={ITERATIONS}, Levy beta={BETA}\n")
    nest, best_cost = cuckoo_search()

    print("\nFlow | Src->Dst | BW | Critical | Path                | Delay")
    critical_ok = 0
    for f, (s, t, bw, crit) in enumerate(FLOWS):
        path = PATHS[f][nest[f]]
        dl = path_delay(path)
        critical_ok += crit and dl < MAX_DELAY
        route = "-".join(f"R{r}" for r in path)
        print(f"{f + 1:4d} |  R{s}->R{t}  | {bw:2d} | {'yes' if crit else 'no':>8} | {route:<19} | {dl} ms")

    loads = link_loads(nest)
    max_util = max(l / CAPACITY[k] for k, l in loads.items())
    n_crit = sum(f[3] for f in FLOWS)
    print(f"\nRouting summary         : {len(FLOWS)}/{len(FLOWS)} flows routed")
    print(f"Critical flows < {MAX_DELAY} ms  : {critical_ok}/{n_crit}")
    print(f"Max delay (critical)    : {max(path_delay(PATHS[f][nest[f]]) for f in range(len(FLOWS)) if FLOWS[f][3])} ms")
    print(f"Max link utilization    : {max_util * 100:.1f}%")
    print(f"Minimized congestion cost : {best_cost:.4f}")
