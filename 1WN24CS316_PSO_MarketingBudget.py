"""
Program 2: Particle Swarm Optimization (PSO)
Application - Resource Allocation: Marketing Budget Optimization

A firm has a total budget of $100,000 to allocate across 8 digital
advertising channels, each with diminishing returns and minimum spend
thresholds. Maximize projected customer conversions without exceeding
the total budget or per-channel caps.
"""
import math
import random

# ---------------- 1. Define the Problem ----------------
BUDGET = 100_000
CHANNELS = ["Search", "Social", "Display", "Video", "Email", "Affiliate", "Influencer", "Podcast"]
#             min spend, max cap,  a (scale), b (saturation)
PARAMS = [(5000, 30000, 1500, 9000),
          (5000, 25000, 1300, 8000),
          (3000, 20000, 900, 7000),
          (4000, 25000, 1100, 10000),
          (2000, 15000, 700, 4000),
          (3000, 18000, 800, 6000),
          (3000, 20000, 1000, 9000),
          (2000, 15000, 600, 6000)]
MIN_CAP = [p[0] for p in PARAMS]
MAX_CAP = [p[1] for p in PARAMS]
N = len(CHANNELS)


def conversions(x):
    """Diminishing returns: conv_i = a_i * ln(1 + spend_i / b_i)."""
    return sum(a * math.log(1 + xi / b) for xi, (_, _, a, b) in zip(x, PARAMS))


def repair(x):
    """Clip to [min, max] caps; if over budget, scale the spend ABOVE the
    minimum thresholds down proportionally so the total equals the budget."""
    x = [min(MAX_CAP[i], max(MIN_CAP[i], x[i])) for i in range(N)]
    if sum(x) > BUDGET:
        extra = [x[i] - MIN_CAP[i] for i in range(N)]
        scale = (BUDGET - sum(MIN_CAP)) / sum(extra)
        x = [MIN_CAP[i] + extra[i] * scale for i in range(N)]
    return x


# ---------------- 2. Initialize Parameters ----------------
NUM_PARTICLES = 40
ITERATIONS = 150
W, C1, C2 = 0.7, 1.5, 1.5
V_MAX = [0.2 * (MAX_CAP[i] - MIN_CAP[i]) for i in range(N)]


def pso():
    # ---------------- 3. Initialize Particles ----------------
    X = [repair([random.uniform(MIN_CAP[i], MAX_CAP[i]) for i in range(N)])
         for _ in range(NUM_PARTICLES)]
    V = [[random.uniform(-V_MAX[i], V_MAX[i]) for i in range(N)] for _ in range(NUM_PARTICLES)]
    p_best = [x[:] for x in X]
    p_score = [conversions(x) for x in X]
    g_best = p_best[max(range(NUM_PARTICLES), key=lambda i: p_score[i])][:]

    print("Iteration | Best conversions | Budget used")
    print("-" * 44)
    for it in range(1, ITERATIONS + 1):
        for i in range(NUM_PARTICLES):
            # ---------------- 5. Update Velocities and Positions ----------------
            for d in range(N):
                V[i][d] = (W * V[i][d]
                           + C1 * random.random() * (p_best[i][d] - X[i][d])
                           + C2 * random.random() * (g_best[d] - X[i][d]))
                V[i][d] = max(-V_MAX[d], min(V_MAX[d], V[i][d]))
            X[i] = repair([X[i][d] + V[i][d] for d in range(N)])

            # ---------------- 4. Evaluate Fitness ----------------
            score = conversions(X[i])
            if score > p_score[i]:
                p_best[i], p_score[i] = X[i][:], score
                if score > conversions(g_best):
                    g_best = X[i][:]

        # ---------------- 6. Iterate ----------------
        if it == 1 or it % 15 == 0:
            print(f"{it:9d} | {conversions(g_best):16.2f} | ${sum(g_best):,.0f}")
    return g_best


# ---------------- 7. Output the Best Solution ----------------
if __name__ == "__main__":
    print("PSO - Marketing Budget Optimization")
    print(f"Budget=${BUDGET:,}, Channels={N}, Particles={NUM_PARTICLES}, "
          f"w={W}, c1={C1}, c2={C2}, Iterations={ITERATIONS}\n")
    best = pso()
    print("\nOptimal allocation:")
    print(f"  {'Channel':<15}| {'Min':>7} | {'Max':>7} | {'Spend':>8} | Conversions")
    for i, name in enumerate(CHANNELS):
        a, b = PARAMS[i][2], PARAMS[i][3]
        print(f"  Ch{i + 1} {name:<11}| {MIN_CAP[i]:7,} | {MAX_CAP[i]:7,} | "
              f"${best[i]:7,.0f} | {a * math.log(1 + best[i] / b):8.1f}")
    print(f"\nTotal Budget used          : ${sum(best):,.0f} (limit ${BUDGET:,})")
    print(f"Max projected conversions  : {conversions(best):.1f}")
