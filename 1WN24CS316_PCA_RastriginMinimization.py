"""
Program 6: Parallel Cellular Algorithm
Application - Function Optimization: Multimodal Unconstrained Minimization

Find the global minimum of the 10-dimensional Rastrigin function
    f(x) = 10n + sum_{i=1..n} [x_i^2 - 10 cos(2*pi*x_i)],  x_i in [-5.12, 5.12]
within a tolerance of 1e-4 using at most 5,000 function evaluations.
"""
import math
import random

# ---------------- 1. Define the Problem ----------------
DIM = 10
LOWER, UPPER = -5.12, 5.12
MAX_EVALS = 5000
TOLERANCE = 1e-4
evals = 0


def rastrigin(x):
    global evals
    evals += 1
    return 10 * len(x) + sum(xi * xi - 10 * math.cos(2 * math.pi * xi) for xi in x)


# ---------------- 2. Initialize Parameters ----------------
GRID = 10                                  # 10 x 10 = 100 cells
MOORE = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
SIGMA_START, SIGMA_END = 0.5, 0.005        # step size of the perturbation (shrinks)


def clip(v):
    return max(LOWER, min(UPPER, v))


def neighbours(i, j):
    return [((i + di) % GRID, (j + dj) % GRID) for di, dj in MOORE]       # toroidal grid


def parallel_cellular_algorithm():
    # ---------------- 3. Initialize Population ----------------
    X = [[[random.uniform(LOWER, UPPER) for _ in range(DIM)] for _ in range(GRID)] for _ in range(GRID)]
    # ---------------- 4. Evaluate Fitness ----------------
    F = [[rastrigin(X[i][j]) for j in range(GRID)] for i in range(GRID)]

    gen = 0
    print("Generation | Evaluations | Best f(x)     | Avg f(x)")
    print("-" * 54)
    while evals + GRID * GRID <= MAX_EVALS and min(min(r) for r in F) > TOLERANCE:
        gen += 1
        sigma = SIGMA_START * (SIGMA_END / SIGMA_START) ** (evals / MAX_EVALS)
        # ---------------- 5. Update States (all cells in parallel) ----------------
        # new states are computed only from the OLD grid -> synchronous update
        nextX = [[row[:] for row in plane] for plane in X]
        nextF = [row[:] for row in F]
        for i in range(GRID):
            for j in range(GRID):
                bi, bj = min(neighbours(i, j), key=lambda n: F[n[0]][n[1]])
                best_nbr, cell = X[bi][bj], X[i][j]
                r = random.random()
                cand = [clip(c + r * (b - c) + random.gauss(0, sigma)) for c, b in zip(cell, best_nbr)]
                f = rastrigin(cand)
                if f < F[i][j]:
                    nextX[i][j], nextF[i][j] = cand, f
        X, F = nextX, nextF

        # ---------------- 6. Iterate ----------------
        if gen == 1 or gen % 5 == 0:
            flat = [f for row in F for f in row]
            print(f"{gen:10d} | {evals:11d} | {min(flat):.6e} | {sum(flat) / len(flat):.4f}")

    bi, bj = min(((i, j) for i in range(GRID) for j in range(GRID)), key=lambda c: F[c[0]][c[1]])
    return X[bi][bj], F[bi][bj], gen


# ---------------- 7. Output the Best Solution ----------------
if __name__ == "__main__":
    print(f"Parallel Cellular Algorithm - {DIM}-D Rastrigin minimization")
    print(f"Grid={GRID}x{GRID} cells, Neighbourhood=Moore(8), Budget={MAX_EVALS} evaluations, "
          f"Tolerance={TOLERANCE}\n")
    x, f, gens = parallel_cellular_algorithm()
    print(f"\nStopped after {gens} generations, {evals} function evaluations")
    print("Best solution x :", [round(v, 4) for v in x])
    print(f"Best f(x)       : {f:.6e}")
    print(f"Within tolerance {TOLERANCE}: {'YES' if f <= TOLERANCE else 'NO'}")
