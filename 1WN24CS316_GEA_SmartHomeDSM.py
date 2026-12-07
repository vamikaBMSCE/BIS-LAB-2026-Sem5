"""
Program 7: Gene Expression Algorithm (GEA)
Application - Energy Optimization: Smart Home Demand-Side Management

A residential building with 15 shiftable smart appliances faces time-of-use
(ToU) electricity pricing. Schedule appliance runtimes over a 24-hour horizon
to minimize the total electricity bill while keeping peak hourly load below
8 kW and respecting user comfort windows.

Genotype : 15 genes, each a real number in [0, 1]
Phenotype: gene g of appliance a is EXPRESSED as a start hour inside its
           comfort window:  start = winstart + g * (winend - duration - winstart)
"""
import random

# ---------------- 1. Define the Problem ----------------
#             name,            power kW, duration h, window start, window end
APPLIANCES = [("EV_Charger",     3.3, 4, 0, 8),
              ("Washer",         1.5, 2, 0, 12),
              ("Dryer",          2.5, 1, 0, 14),
              ("Dishwasher",     1.2, 2, 0, 8),
              ("HVAC",           2.0, 4, 10, 20),
              ("Water_Heater",   2.0, 2, 0, 9),
              ("Pool_Pump",      1.1, 3, 0, 24),
              ("Oven",           2.4, 1, 17, 21),
              ("Iron",           1.0, 1, 6, 22),
              ("Vacuum_Robot",   0.5, 2, 8, 18),
              ("Rice_Cooker",    0.7, 1, 11, 14),
              ("Microwave",      1.2, 1, 18, 22),
              ("Air_Purifier",   0.3, 6, 0, 24),
              ("Water_Pump",     0.8, 1, 5, 10),
              ("Laptop_Charger", 0.1, 3, 18, 24)]
N = len(APPLIANCES)
PEAK_LIMIT = 8.0
# ToU tariff ($/kWh): off-peak 0-6 & 22-24, mid 6-17, peak 17-22
PRICE = [0.08] * 6 + [0.15] * 11 + [0.30] * 5 + [0.08] * 2


# ---------------- 8. Gene Expression (genotype -> phenotype) ----------------
def express_schedule(chrom):
    starts = []
    for g, (_, _, dur, ws, we) in zip(chrom, APPLIANCES):
        starts.append(round(ws + g * (we - dur - ws)))
    return starts


def hourly_load(starts):
    load = [0.0] * 24
    for s, (_, kw, dur, _, _) in zip(starts, APPLIANCES):
        for h in range(s, s + dur):
            load[h] += kw
    return load


def bill(load):
    return sum(l * p for l, p in zip(load, PRICE))


# ---------------- 4. Evaluate Fitness ----------------
def express_and_eval(chrom):
    load = hourly_load(express_schedule(chrom))
    overload = sum(max(0.0, l - PEAK_LIMIT) for l in load)
    return -(bill(load) + 500 * overload)            # higher is better


# ---------------- 2. Initialize Parameters ----------------
POP_SIZE = 50
GENERATIONS = 150
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.1
ELITE = 2


# ---------------- 5. Selection (Roulette Wheel) ----------------
def roulette_select(pop, scores):
    worst = min(scores)
    weights = [s - worst + 1e-6 for s in scores]     # shift so all weights are positive
    return random.choices(pop, weights=weights)[0]


# ---------------- 6. Crossover (One-Point) ----------------
def one_point_crossover(p1, p2):
    if random.random() < CROSSOVER_RATE:
        k = random.randint(1, N - 1)
        return p1[:k] + p2[k:]
    return p1[:]


# ---------------- 7. Mutation ----------------
def mutate(chrom):
    return [random.random() if random.random() < MUTATION_RATE else g for g in chrom]


def gene_expression_algorithm():
    # ---------------- 3. Initialize Population ----------------
    pop = [[random.random() for _ in range(N)] for _ in range(POP_SIZE)]
    print("Generation | Best bill ($) | Peak load (kW) | Fitness")
    print("-" * 54)
    # ---------------- 9. Iterate ----------------
    for gen in range(1, GENERATIONS + 1):
        scores = [express_and_eval(c) for c in pop]
        ranked = sorted(range(POP_SIZE), key=lambda i: scores[i], reverse=True)
        if gen == 1 or gen % 15 == 0:
            load = hourly_load(express_schedule(pop[ranked[0]]))
            print(f"{gen:10d} | {bill(load):13.2f} | {max(load):14.2f} | {scores[ranked[0]]:.3f}")
        new_pop = [pop[i][:] for i in ranked[:ELITE]]
        while len(new_pop) < POP_SIZE:
            child = one_point_crossover(roulette_select(pop, scores), roulette_select(pop, scores))
            new_pop.append(mutate(child))
        pop = new_pop
    return max(pop, key=express_and_eval)


# ---------------- 10. Output the Best Solution ----------------
if __name__ == "__main__":
    print(f"GEA - Smart Home Demand-Side Management ({N} appliances, peak limit {PEAK_LIMIT} kW)")
    print(f"Population={POP_SIZE}, Generations={GENERATIONS}, "
          f"Crossover={CROSSOVER_RATE}, Mutation={MUTATION_RATE}\n")
    best = gene_expression_algorithm()
    starts = express_schedule(best)
    load = hourly_load(starts)

    print("\nOptimal Appliance Start Hours (0-23):")
    for (name, kw, dur, ws, we), s in zip(APPLIANCES, starts):
        print(f"  {name:<15} {s:02d}:00 - {s + dur:02d}:00  ({kw} kW, window {ws:02d}-{we:02d})")
    print("\nHourly load (kW):")
    for h in range(0, 24, 6):
        print("  " + "  ".join(f"{h + k:02d}h:{load[h + k]:4.1f}" for k in range(6)))
    print(f"\nPeak Hourly Load    : {max(load):.2f} kW (limit {PEAK_LIMIT} kW)")
    print(f"Minimized Daily Bill: ${bill(load):.2f}")
