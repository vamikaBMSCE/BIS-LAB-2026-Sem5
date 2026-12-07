"""
Program 4: Cuckoo Search (CS)
Minimize the Ackley function
    f(x) = -20*exp(-0.2*sqrt(mean(x_i^2))) - exp(mean(cos(2*pi*x_i))) + 20 + e
    x_i in [-32.768, 32.768]   (Global minimum f(0, ..., 0) = 0)
"""
import math
import random

# ---------------- 1. Define the Problem ----------------
DIMENSIONS = 2
LOWER, UPPER = -32.768, 32.768


def ackley(x):
    n = len(x)
    sum_sq = sum(xi * xi for xi in x) / n
    sum_cos = sum(math.cos(2 * math.pi * xi) for xi in x) / n
    return -20 * math.exp(-0.2 * math.sqrt(sum_sq)) - math.exp(sum_cos) + 20 + math.e


# ---------------- 2. Initialize Parameters ----------------
NUM_NESTS = 25
PA = 0.25            # probability of discovering an alien egg
ITERATIONS = 200
STEP_SIZE = 0.01 * (UPPER - LOWER)   # initial Levy step scale (alpha)
DECAY = 0.97                         # alpha shrinks each iteration
BETA = 1.5           # Levy exponent


def clip(x):
    return [max(LOWER, min(UPPER, xi)) for xi in x]


def levy_step():
    """Mantegna's algorithm for a Levy-distributed step."""
    sigma = (math.gamma(1 + BETA) * math.sin(math.pi * BETA / 2) /
             (math.gamma((1 + BETA) / 2) * BETA * 2 ** ((BETA - 1) / 2))) ** (1 / BETA)
    u = random.gauss(0, sigma)
    v = random.gauss(0, 1)
    return u / abs(v) ** (1 / BETA)


def cuckoo_search():
    # ---------------- 3. Initialize Population ----------------
    nests = [[random.uniform(LOWER, UPPER) for _ in range(DIMENSIONS)]
             for _ in range(NUM_NESTS)]
    # ---------------- 4. Evaluate Fitness ----------------
    fitness = [ackley(n) for n in nests]
    best_idx = min(range(NUM_NESTS), key=lambda i: fitness[i])
    best_nest, best_fitness = nests[best_idx][:], fitness[best_idx]

    print("Iteration |        Best nest position         | Best fitness")
    print("-" * 64)
    for it in range(1, ITERATIONS + 1):
        # ---------------- 5. Generate New Solutions via Levy flights ----------------
        alpha = STEP_SIZE * DECAY ** it
        for i in range(NUM_NESTS):
            new_nest = clip([nests[i][d] + alpha * levy_step()
                             for d in range(DIMENSIONS)])
            new_fit = ackley(new_nest)
            j = random.randrange(NUM_NESTS)      # compare with a random nest
            if new_fit < fitness[j]:
                nests[j], fitness[j] = new_nest, new_fit

        # ---------------- 6. Abandon Worst Nests ----------------
        order = sorted(range(NUM_NESTS), key=lambda i: fitness[i])
        num_abandon = int(PA * NUM_NESTS)
        for i in order[-num_abandon:]:
            nests[i] = [random.uniform(LOWER, UPPER) for _ in range(DIMENSIONS)]
            fitness[i] = ackley(nests[i])

        # keep track of the best solution
        best_idx = min(range(NUM_NESTS), key=lambda i: fitness[i])
        if fitness[best_idx] < best_fitness:
            best_nest, best_fitness = nests[best_idx][:], fitness[best_idx]

        # ---------------- 7. Iterate ----------------
        if it == 1 or it % 20 == 0:
            pos = ", ".join(f"{x:13.9f}" for x in best_nest)
            print(f"{it:9d} | [{pos}] | {best_fitness:.9f}")

    return best_nest, best_fitness


# ---------------- 8. Output the Best Solution ----------------
if __name__ == "__main__":
    print(f"Cuckoo Search: minimize Ackley function in {DIMENSIONS}D, x in [{LOWER}, {UPPER}]")
    print(f"Nests={NUM_NESTS}, pa={PA}, Iterations={ITERATIONS}, Levy beta={BETA}\n")
    nest, fit = cuckoo_search()
    print("\nBest nest    :", [round(x, 8) for x in nest])
    print(f"Best fitness : {fit:.10f}")
