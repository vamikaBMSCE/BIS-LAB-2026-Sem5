"""
Program 5: Grey Wolf Optimizer (GWO)
Minimize the Sphere function  f(x) = sum(x_i^2),  x_i in [-10, 10]
(Global minimum f(0, ..., 0) = 0)
"""
import random

# ---------------- 1. Define the Problem ----------------
DIMENSIONS = 5
LOWER, UPPER = -10.0, 10.0


def sphere(x):
    return sum(xi * xi for xi in x)


# ---------------- 2. Initialize Parameters ----------------
NUM_WOLVES = 20
ITERATIONS = 100


def clip(x):
    return [max(LOWER, min(UPPER, xi)) for xi in x]


def gwo():
    # ---------------- 3. Initialize Population ----------------
    wolves = [[random.uniform(LOWER, UPPER) for _ in range(DIMENSIONS)]
              for _ in range(NUM_WOLVES)]

    print("Iteration |  Alpha score  |  Beta score   |  Delta score")
    print("-" * 58)
    for it in range(1, ITERATIONS + 1):
        # ---------------- 4. Evaluate Fitness ----------------
        ranked = sorted(wolves, key=sphere)
        alpha, beta, delta = ranked[0][:], ranked[1][:], ranked[2][:]

        if it == 1 or it % 10 == 0:
            print(f"{it:9d} | {sphere(alpha):.6e} | {sphere(beta):.6e} | {sphere(delta):.6e}")

        # 'a' decreases linearly from 2 to 0 (exploration -> exploitation)
        a = 2 - 2 * (it - 1) / (ITERATIONS - 1)

        # ---------------- 5. Update Positions ----------------
        new_wolves = []
        for wolf in wolves:
            new_pos = []
            for d in range(DIMENSIONS):
                guided = []
                for leader in (alpha, beta, delta):
                    A = 2 * a * random.random() - a
                    C = 2 * random.random()
                    D = abs(C * leader[d] - wolf[d])
                    guided.append(leader[d] - A * D)
                new_pos.append(sum(guided) / 3)       # X = (X1 + X2 + X3) / 3
            new_wolves.append(clip(new_pos))
        wolves = new_wolves
        # ---------------- 6. Iterate ----------------

    best = min(wolves + [alpha], key=sphere)
    return best, sphere(best)


# ---------------- 7. Output the Best Solution ----------------
if __name__ == "__main__":
    print(f"Grey Wolf Optimizer: minimize Sphere function in {DIMENSIONS}D, x in [{LOWER}, {UPPER}]")
    print(f"Wolves={NUM_WOLVES}, Iterations={ITERATIONS}\n")
    position, score = gwo()
    print("\nBest position (alpha wolf):")
    print([f"{x:.3e}" for x in position])
    print(f"Best fitness : {score:.6e}")
