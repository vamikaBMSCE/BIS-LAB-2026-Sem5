"""
Program 1: Genetic Algorithm for Optimization Problems
Maximize f(x) = x * sin(10*pi*x) + 1   for x in [-1, 2]
(Global maximum is approximately f(1.8505) = 2.8503)
"""
import math
import random

# ---------------- 1. Define the Problem ----------------
LOWER, UPPER = -1.0, 2.0


def fitness_function(x):
    return x * math.sin(10 * math.pi * x) + 1.0


# ---------------- 2. Initialize Parameters ----------------
POP_SIZE = 50
CHROMOSOME_LENGTH = 22          # bits used to encode x
MUTATION_RATE = 0.01            # per-bit probability
CROSSOVER_RATE = 0.8
GENERATIONS = 60
TOURNAMENT_SIZE = 3


def decode(chromosome):
    """Convert a binary chromosome to a real number in [LOWER, UPPER]."""
    value = int("".join(map(str, chromosome)), 2)
    max_value = 2 ** CHROMOSOME_LENGTH - 1
    return LOWER + (UPPER - LOWER) * value / max_value


# ---------------- 3. Create Initial Population ----------------
def create_population():
    return [[random.randint(0, 1) for _ in range(CHROMOSOME_LENGTH)]
            for _ in range(POP_SIZE)]


# ---------------- 4. Evaluate Fitness ----------------
def evaluate(population):
    return [fitness_function(decode(ind)) for ind in population]


# ---------------- 5. Selection (Tournament) ----------------
def tournament_selection(population, fitnesses):
    contestants = random.sample(range(len(population)), TOURNAMENT_SIZE)
    winner = max(contestants, key=lambda i: fitnesses[i])
    return population[winner][:]


# ---------------- 6. Crossover (Single Point) ----------------
def crossover(parent1, parent2):
    if random.random() < CROSSOVER_RATE:
        point = random.randint(1, CHROMOSOME_LENGTH - 1)
        return (parent1[:point] + parent2[point:],
                parent2[:point] + parent1[point:])
    return parent1[:], parent2[:]


# ---------------- 7. Mutation (Bit Flip) ----------------
def mutate(chromosome):
    return [1 - bit if random.random() < MUTATION_RATE else bit
            for bit in chromosome]


# ---------------- 8. Iteration ----------------
def genetic_algorithm():
    population = create_population()
    best_chromosome, best_fitness = None, float("-inf")

    print("Generation |   Best x   | Best f(x)  | Avg f(x)")
    print("-" * 50)
    for gen in range(1, GENERATIONS + 1):
        fitnesses = evaluate(population)

        # track best solution found so far
        gen_best = max(range(POP_SIZE), key=lambda i: fitnesses[i])
        if fitnesses[gen_best] > best_fitness:
            best_fitness = fitnesses[gen_best]
            best_chromosome = population[gen_best][:]

        if gen == 1 or gen % 5 == 0:
            avg = sum(fitnesses) / POP_SIZE
            print(f"{gen:10d} | {decode(best_chromosome):10.6f} | "
                  f"{best_fitness:10.6f} | {avg:8.4f}")

        # elitism: carry the best individual into the next generation
        new_population = [best_chromosome[:]]
        while len(new_population) < POP_SIZE:
            p1 = tournament_selection(population, fitnesses)
            p2 = tournament_selection(population, fitnesses)
            c1, c2 = crossover(p1, p2)
            new_population.append(mutate(c1))
            if len(new_population) < POP_SIZE:
                new_population.append(mutate(c2))
        population = new_population

    return best_chromosome, best_fitness


# ---------------- 9. Output the Best Solution ----------------
if __name__ == "__main__":
    print("Genetic Algorithm: maximize f(x) = x*sin(10*pi*x) + 1, x in [-1, 2]")
    print(f"Population={POP_SIZE}, Crossover={CROSSOVER_RATE}, "
          f"Mutation={MUTATION_RATE}, Generations={GENERATIONS}\n")
    best, best_fit = genetic_algorithm()
    print("\nBest chromosome :", "".join(map(str, best)))
    print(f"Best x          : {decode(best):.6f}")
    print(f"Best f(x)       : {best_fit:.6f}")
