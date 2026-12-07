"""
Program 1: Genetic Algorithm
Application - Route Optimization: Drone Delivery with Battery Limits

An autonomous drone must inspect 12 agricultural zones and return to the
base station. Find the shortest tour, subject to a maximum flight distance
of 15 km before a mandatory recharge stop at a designated charging pad.
"""
import math
import random

# ---------------- 1. Define the Problem ----------------
BASE = (0.0, 0.0)
ZONES = {                       # zone id : (x km, y km)
    1: (2.0, 6.5), 2: (5.5, 9.0), 3: (1.5, 2.5), 4: (8.5, 3.0),
    5: (10.5, 8.0), 6: (7.0, 11.0), 7: (4.0, 1.0), 8: (11.0, 11.5),
    9: (6.5, 5.5), 10: (3.0, 10.5), 11: (9.5, 0.5), 12: (12.0, 4.5),
}
PADS = {"P1": (6.0, 3.0), "P2": (4.5, 8.0), "P3": (10.0, 6.0)}   # charging pads
MAX_RANGE = 15.0                # km on one full battery


def d(a, b):
    return math.dist(a, b)


def nearest_pad(point):
    return min(PADS, key=lambda p: d(point, PADS[p]))


def fly_tour(tour):
    """Fly the tour, inserting a recharge stop whenever the next zone could
    not be reached while still keeping enough battery to reach a pad."""
    route, total, flown, curr = ["Base"], 0.0, 0.0, BASE
    stops = [(z, ZONES[z]) for z in tour] + [("Base", BASE)]
    for name, pos in stops:
        reserve = 0 if name == "Base" else d(pos, PADS[nearest_pad(pos)])
        if flown + d(curr, pos) + reserve > MAX_RANGE:
            pad = nearest_pad(curr)
            total += d(curr, PADS[pad])
            route.append(pad)
            curr, flown = PADS[pad], 0.0
        total += d(curr, pos)
        flown += d(curr, pos)
        route.append(str(name))
        curr = pos
    return total, route


# ---------------- 2. Initialize Parameters ----------------
POP_SIZE = 100
GENERATIONS = 300
CROSSOVER_RATE = 0.9
MUTATION_RATE = 0.2
TOURNAMENT_SIZE = 3
ELITE = 2


# ---------------- 4. Evaluate Fitness ----------------
def fitness(tour):
    return 1.0 / fly_tour(tour)[0]


# ---------------- 5. Selection (Tournament) ----------------
def select(population, scores):
    group = random.sample(range(len(population)), TOURNAMENT_SIZE)
    return population[max(group, key=lambda i: scores[i])]


# ---------------- 6. Crossover (Order Crossover, OX) ----------------
def order_crossover(p1, p2):
    if random.random() > CROSSOVER_RATE:
        return p1[:]
    a, b = sorted(random.sample(range(len(p1)), 2))
    child = [None] * len(p1)
    child[a:b + 1] = p1[a:b + 1]
    fill = [z for z in p2 if z not in child]
    for i in range(len(child)):
        if child[i] is None:
            child[i] = fill.pop(0)
    return child


# ---------------- 7. Mutation (Swap two zones / reverse a segment) ----------------
def swap_zones(tour):
    if random.random() < MUTATION_RATE:
        i, j = sorted(random.sample(range(len(tour)), 2))
        if random.random() < 0.5:
            tour[i], tour[j] = tour[j], tour[i]              # swap mutation
        else:
            tour[i:j + 1] = reversed(tour[i:j + 1])          # inversion mutation
    return tour


def genetic_algorithm():
    # ---------------- 3. Create Initial Population ----------------
    zones = list(ZONES)
    population = [random.sample(zones, len(zones)) for _ in range(POP_SIZE)]
    best = max(population, key=fitness)

    print("Generation | Best distance (km) | Avg distance (km)")
    print("-" * 52)
    # ---------------- 8. Iteration ----------------
    for gen in range(1, GENERATIONS + 1):
        scores = [fitness(t) for t in population]
        ranked = sorted(range(POP_SIZE), key=lambda i: scores[i], reverse=True)
        if scores[ranked[0]] > fitness(best):
            best = population[ranked[0]][:]

        if gen == 1 or gen % 30 == 0:
            avg = sum(1 / s for s in scores) / POP_SIZE
            print(f"{gen:10d} | {fly_tour(best)[0]:18.2f} | {avg:17.2f}")

        offspring = [population[i][:] for i in ranked[:ELITE]]      # elitism
        while len(offspring) < POP_SIZE:
            child = order_crossover(select(population, scores), select(population, scores))
            offspring.append(swap_zones(child))
        population = offspring
    return best


# ---------------- 9. Output the Best Solution ----------------
if __name__ == "__main__":
    print("GA - Drone Delivery with Battery Limits")
    print(f"Zones={len(ZONES)}, Charging pads={len(PADS)}, Max range={MAX_RANGE} km")
    print(f"Population={POP_SIZE}, Generations={GENERATIONS}, "
          f"Crossover={CROSSOVER_RATE}, Mutation={MUTATION_RATE}\n")
    best = genetic_algorithm()
    total, route = fly_tour(best)
    print("\nOptimal Tour   :", " -> ".join(route))
    print(f"Recharge stops : {sum(r in PADS for r in route)}")
    print(f"Total Distance : {total:.2f} km")

    # check that no battery leg exceeds the 15 km limit
    legs, leg, prev = [], 0.0, BASE
    for r in route[1:]:
        pos = BASE if r == "Base" else PADS.get(r) or ZONES[int(r)]
        leg += d(prev, pos)
        if r in PADS or r == "Base":
            legs.append(leg)
            leg = 0.0
        prev = pos
    print("Battery legs   :", ", ".join(f"{l:.2f} km" for l in legs),
          f"(all <= {MAX_RANGE} km: {all(l <= MAX_RANGE for l in legs)})")
