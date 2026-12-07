"""
Program 2: Particle Swarm Optimization for Function Optimization
Minimize the Rastrigin function
    f(x) = 10*n + sum(x_i^2 - 10*cos(2*pi*x_i)),  x_i in [-5.12, 5.12]
(Global minimum f(0, ..., 0) = 0)
"""
import math
import random

# ---------------- 1. Define the Problem ----------------
DIMENSIONS = 2
LOWER, UPPER = -5.12, 5.12


def rastrigin(position):
    return 10 * len(position) + sum(x * x - 10 * math.cos(2 * math.pi * x)
                                    for x in position)


# ---------------- 2. Initialize Parameters ----------------
NUM_PARTICLES = 30
ITERATIONS = 100
W = 0.7          # inertia weight
C1 = 1.5         # cognitive coefficient
C2 = 1.5         # social coefficient
V_MAX = 0.2 * (UPPER - LOWER)


class Particle:
    # ---------------- 3. Initialize Particles ----------------
    def __init__(self):
        self.position = [random.uniform(LOWER, UPPER) for _ in range(DIMENSIONS)]
        self.velocity = [random.uniform(-V_MAX, V_MAX) for _ in range(DIMENSIONS)]
        self.fitness = rastrigin(self.position)
        self.best_position = self.position[:]
        self.best_fitness = self.fitness


def pso():
    swarm = [Particle() for _ in range(NUM_PARTICLES)]
    best_particle = min(swarm, key=lambda p: p.best_fitness)
    g_best_position = best_particle.best_position[:]
    g_best_fitness = best_particle.best_fitness

    print("Iteration |         Global best position         | Best fitness")
    print("-" * 66)
    for it in range(1, ITERATIONS + 1):
        for p in swarm:
            # ---------------- 5. Update Velocities and Positions ----------------
            for d in range(DIMENSIONS):
                r1, r2 = random.random(), random.random()
                cognitive = C1 * r1 * (p.best_position[d] - p.position[d])
                social = C2 * r2 * (g_best_position[d] - p.position[d])
                p.velocity[d] = W * p.velocity[d] + cognitive + social
                p.velocity[d] = max(-V_MAX, min(V_MAX, p.velocity[d]))
                p.position[d] = max(LOWER, min(UPPER, p.position[d] + p.velocity[d]))

            # ---------------- 4. Evaluate Fitness ----------------
            p.fitness = rastrigin(p.position)
            if p.fitness < p.best_fitness:
                p.best_fitness = p.fitness
                p.best_position = p.position[:]
            if p.fitness < g_best_fitness:
                g_best_fitness = p.fitness
                g_best_position = p.position[:]

        # ---------------- 6. Iterate ----------------
        if it == 1 or it % 10 == 0:
            pos = ", ".join(f"{x:12.8f}" for x in g_best_position)
            print(f"{it:9d} | [{pos}] | {g_best_fitness:.8f}")

    return g_best_position, g_best_fitness


# ---------------- 7. Output the Best Solution ----------------
if __name__ == "__main__":
    print(f"PSO: minimize Rastrigin function in {DIMENSIONS}D, x in [{LOWER}, {UPPER}]")
    print(f"Particles={NUM_PARTICLES}, w={W}, c1={C1}, c2={C2}, Iterations={ITERATIONS}\n")
    position, fitness = pso()
    print("\nBest position :", [round(x, 6) for x in position])
    print(f"Best fitness  : {fitness:.10f}")
