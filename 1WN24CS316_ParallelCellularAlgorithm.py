"""
Program 6: Parallel Cellular Algorithms and Programs
Minimize Himmelblau's function
    f(x, y) = (x^2 + y - 11)^2 + (x + y^2 - 7)^2,  x, y in [-5, 5]
(Four global minima, each with f = 0, e.g. (3, 2))

Every cell of a 2D grid holds one candidate solution. In each iteration
ALL cells are updated at the same time (synchronously, as in a cellular
automaton) using only the states of their Moore neighbourhood.
"""
import random

# ---------------- 1. Define the Problem ----------------
LOWER, UPPER = -5.0, 5.0


def himmelblau(p):
    x, y = p
    return (x * x + y - 11) ** 2 + (x + y * y - 7) ** 2


# ---------------- 2. Initialize Parameters ----------------
GRID_SIZE = 10                    # 10 x 10 = 100 cells
ITERATIONS = 50
MUTATION_SCALE = 0.1
NEIGHBOURHOOD = [(-1, -1), (-1, 0), (-1, 1), (0, -1),
                 (0, 1), (1, -1), (1, 0), (1, 1)]          # Moore neighbourhood


def clip(v):
    return max(LOWER, min(UPPER, v))


def neighbours(grid, i, j):
    """Neighbours on a toroidal (wrap-around) grid."""
    return [grid[(i + di) % GRID_SIZE][(j + dj) % GRID_SIZE] for di, dj in NEIGHBOURHOOD]


def update_cell(cell, neighbour_cells):
    """Update rule: move towards the best neighbour + small random perturbation.
    The new state is kept only if it improves the cell (greedy acceptance)."""
    best_nb = min(neighbour_cells, key=himmelblau)
    r = random.random()
    candidate = tuple(clip(c + r * (b - c) + random.gauss(0, MUTATION_SCALE))
                      for c, b in zip(cell, best_nb))
    return candidate if himmelblau(candidate) < himmelblau(cell) else cell


def parallel_cellular_algorithm():
    # ---------------- 3. Initialize Population ----------------
    grid = [[(random.uniform(LOWER, UPPER), random.uniform(LOWER, UPPER))
             for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]
    best_cell = min((c for row in grid for c in row), key=himmelblau)

    print("Iteration |      Best cell (x, y)      | Best fitness | Avg fitness")
    print("-" * 70)
    for it in range(1, ITERATIONS + 1):
        # ---------------- 5. Update States (synchronous / parallel) ----------------
        # every new state is computed from the OLD grid, so all cells update together
        grid = [[update_cell(grid[i][j], neighbours(grid, i, j))
                 for j in range(GRID_SIZE)] for i in range(GRID_SIZE)]

        # ---------------- 4. Evaluate Fitness ----------------
        cells = [c for row in grid for c in row]
        fits = [himmelblau(c) for c in cells]
        gen_best = cells[fits.index(min(fits))]
        if himmelblau(gen_best) < himmelblau(best_cell):
            best_cell = gen_best

        # ---------------- 6. Iterate ----------------
        if it == 1 or it % 5 == 0:
            avg = sum(fits) / len(fits)
            print(f"{it:9d} | ({best_cell[0]:11.8f}, {best_cell[1]:11.8f}) | "
                  f"{himmelblau(best_cell):.6e} | {avg:.6f}")

    return grid, best_cell


# ---------------- 7. Output the Best Solution ----------------
if __name__ == "__main__":
    print("Parallel Cellular Algorithm: minimize Himmelblau's function, x, y in [-5, 5]")
    print(f"Grid={GRID_SIZE}x{GRID_SIZE} cells, Neighbourhood=Moore (8), Iterations={ITERATIONS}\n")
    grid, best = parallel_cellular_algorithm()
    print(f"\nBest solution : x = {best[0]:.6f}, y = {best[1]:.6f}")
    print(f"Best fitness  : {himmelblau(best):.10f}")

    # show which of the four minima the cells converged to
    minima = [(3.0, 2.0), (-2.805118, 3.131312), (-3.779310, -3.283186), (3.584428, -1.848126)]
    counts = [0] * 4
    for row in grid:
        for c in row:
            k = min(range(4), key=lambda m: (c[0] - minima[m][0]) ** 2 + (c[1] - minima[m][1]) ** 2)
            counts[k] += 1
    print("\nCells settled near each global minimum:")
    for m, cnt in zip(minima, counts):
        print(f"  ({m[0]:9.6f}, {m[1]:9.6f}) : {cnt} cells")
