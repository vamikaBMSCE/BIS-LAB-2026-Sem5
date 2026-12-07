"""
Program 3: Ant Colony Optimization for the Traveling Salesman Problem
Find the shortest closed tour that visits every city exactly once.
"""
import math
import random

# ---------------- 1. Define the Problem ----------------
CITIES = [
    (60, 200), (180, 200), (80, 180), (140, 180), (20, 160),
    (100, 160), (200, 160), (140, 140), (40, 120), (100, 120),
]
N = len(CITIES)


def distance(a, b):
    return math.dist(CITIES[a], CITIES[b])


DIST = [[distance(i, j) for j in range(N)] for i in range(N)]

# ---------------- 2. Initialize Parameters ----------------
NUM_ANTS = 20
ALPHA = 1.0          # importance of pheromone
BETA = 5.0           # importance of heuristic (1 / distance)
RHO = 0.5            # evaporation rate
Q = 100.0            # pheromone deposit constant
INITIAL_PHEROMONE = 1.0
ITERATIONS = 100

pheromone = [[INITIAL_PHEROMONE] * N for _ in range(N)]
heuristic = [[0 if i == j else 1.0 / DIST[i][j] for j in range(N)] for i in range(N)]


def tour_length(tour):
    return sum(DIST[tour[i]][tour[(i + 1) % N]] for i in range(N))


# ---------------- 3. Construct Solutions ----------------
def construct_tour():
    start = random.randrange(N)
    tour = [start]
    unvisited = set(range(N)) - {start}
    while unvisited:
        current = tour[-1]
        candidates = list(unvisited)
        weights = [(pheromone[current][j] ** ALPHA) * (heuristic[current][j] ** BETA)
                   for j in candidates]
        next_city = random.choices(candidates, weights=weights)[0]
        tour.append(next_city)
        unvisited.remove(next_city)
    return tour


# ---------------- 4. Update Pheromones ----------------
def update_pheromones(tours):
    for i in range(N):                      # evaporation
        for j in range(N):
            pheromone[i][j] *= (1 - RHO)
    for tour in tours:                      # deposit
        deposit = Q / tour_length(tour)
        for k in range(N):
            a, b = tour[k], tour[(k + 1) % N]
            pheromone[a][b] += deposit
            pheromone[b][a] += deposit


def aco():
    best_tour, best_length = None, float("inf")
    print("Iteration | Best length so far")
    print("-" * 30)
    # ---------------- 5. Iterate ----------------
    for it in range(1, ITERATIONS + 1):
        tours = [construct_tour() for _ in range(NUM_ANTS)]
        for tour in tours:
            length = tour_length(tour)
            if length < best_length:
                best_tour, best_length = tour, length
        update_pheromones(tours)
        if it == 1 or it % 10 == 0:
            print(f"{it:9d} | {best_length:.4f}")
    return best_tour, best_length


# ---------------- 6. Output the Best Solution ----------------
if __name__ == "__main__":
    print(f"ACO for TSP with {N} cities")
    print(f"Ants={NUM_ANTS}, alpha={ALPHA}, beta={BETA}, rho={RHO}, "
          f"Q={Q}, Iterations={ITERATIONS}\n")
    tour, length = aco()
    # rotate the tour so it starts at city 0
    start = tour.index(0)
    tour = tour[start:] + tour[:start]
    print("\nBest tour   :", " -> ".join(map(str, tour + [tour[0]])))
    print(f"Tour length : {length:.4f}")
