"""
Program 7: Optimization via Gene Expression Algorithms
Gene Expression Programming (GEP) for symbolic regression.

Problem: find a mathematical expression g(x) that best fits the target
         f(x) = x^2 + 3x + 2  on sample points x in [-5, 5].
         Fitness to maximize = 1 / (1 + mean absolute error).

Each chromosome is a linear string of symbols (the genotype). During
"gene expression" it is read in Karva notation (breadth-first) and
translated into an expression tree (the phenotype), which is evaluated.
"""
import random

# ---------------- 1. Define the Problem ----------------
def target(x):
    return x * x + 3 * x + 2


SAMPLES = [i / 2 for i in range(-10, 11)]        # x = -5.0, -4.5, ..., 5.0

FUNCTIONS = {"+": lambda a, b: a + b,
             "-": lambda a, b: a - b,
             "*": lambda a, b: a * b}
TERMINALS = ["x", "1", "2"]

# ---------------- 2. Initialize Parameters ----------------
POP_SIZE = 60
NUM_GENES = 2                  # genes per chromosome, linked by '+'
HEAD_LEN = 6
TAIL_LEN = HEAD_LEN * (2 - 1) + 1       # t = h(n-1) + 1, max arity n = 2
GENE_LEN = HEAD_LEN + TAIL_LEN
MUTATION_RATE = 0.05
CROSSOVER_RATE = 0.7
GENERATIONS = 100
TOURNAMENT_SIZE = 3


# ---------------- 3. Initialize Population ----------------
def random_gene():
    head = [random.choice(list(FUNCTIONS) + TERMINALS) for _ in range(HEAD_LEN)]
    tail = [random.choice(TERMINALS) for _ in range(TAIL_LEN)]
    return head + tail


def random_chromosome():
    return [random_gene() for _ in range(NUM_GENES)]


# ---------------- 8. Gene Expression (genotype -> phenotype) ----------------
def express_gene(gene):
    """Translate a Karva string into an expression tree (nested tuples)."""
    nodes = [[sym, []] for sym in gene]
    queue, nxt = [nodes[0]], 1
    while queue:
        node = queue.pop(0)
        if node[0] in FUNCTIONS:
            for _ in range(2):
                child = nodes[nxt]
                nxt += 1
                node[1].append(child)
                queue.append(child)
    return nodes[0]


def evaluate_tree(node, x):
    sym, children = node
    if sym == "x":
        return x
    if sym in FUNCTIONS:
        return FUNCTIONS[sym](evaluate_tree(children[0], x), evaluate_tree(children[1], x))
    return float(sym)


def tree_to_string(node):
    sym, children = node
    if sym in FUNCTIONS:
        return f"({tree_to_string(children[0])} {sym} {tree_to_string(children[1])})"
    return sym


def express(chromosome):
    return [express_gene(g) for g in chromosome]


def phenotype_string(chromosome):
    return " + ".join(tree_to_string(t) for t in express(chromosome))


# ---------------- 4. Evaluate Fitness ----------------
def fitness(chromosome):
    trees = express(chromosome)
    error = 0.0
    for x in SAMPLES:
        y = sum(evaluate_tree(t, x) for t in trees)
        error += abs(y - target(x))
    return 1.0 / (1.0 + error / len(SAMPLES))


# ---------------- 5. Selection (Tournament) ----------------
def select(population, fits):
    contestants = random.sample(range(len(population)), TOURNAMENT_SIZE)
    return [g[:] for g in population[max(contestants, key=lambda i: fits[i])]]


# ---------------- 6. Crossover (one-point, over the whole chromosome) ----------------
def crossover(p1, p2):
    if random.random() > CROSSOVER_RATE:
        return p1, p2
    flat1, flat2 = sum(p1, []), sum(p2, [])
    point = random.randint(1, len(flat1) - 1)
    c1, c2 = flat1[:point] + flat2[point:], flat2[:point] + flat1[point:]
    split = lambda f: [f[i * GENE_LEN:(i + 1) * GENE_LEN] for i in range(NUM_GENES)]
    return split(c1), split(c2)


# ---------------- 7. Mutation (keeps head/tail rules valid) ----------------
def mutate(chromosome):
    for gene in chromosome:
        for i in range(GENE_LEN):
            if random.random() < MUTATION_RATE:
                pool = list(FUNCTIONS) + TERMINALS if i < HEAD_LEN else TERMINALS
                gene[i] = random.choice(pool)
    return chromosome


def gene_expression_algorithm():
    population = [random_chromosome() for _ in range(POP_SIZE)]
    best, best_fit = None, -1.0

    print("Generation | Best fitness | Best expression")
    print("-" * 70)
    # ---------------- 9. Iterate ----------------
    for gen in range(1, GENERATIONS + 1):
        fits = [fitness(c) for c in population]
        i_best = max(range(POP_SIZE), key=lambda i: fits[i])
        if fits[i_best] > best_fit:
            best_fit, best = fits[i_best], [g[:] for g in population[i_best]]

        if gen == 1 or gen % 10 == 0 or best_fit == 1.0:
            print(f"{gen:10d} | {best_fit:12.6f} | {phenotype_string(best)}")
        if best_fit == 1.0:          # exact fit found -> converged
            print(f"Converged: exact solution found at generation {gen}")
            break

        new_population = [[g[:] for g in best]]          # elitism
        while len(new_population) < POP_SIZE:
            c1, c2 = crossover(select(population, fits), select(population, fits))
            new_population.append(mutate(c1))
            if len(new_population) < POP_SIZE:
                new_population.append(mutate(c2))
        population = new_population

    return best, best_fit


# ---------------- 10. Output the Best Solution ----------------
if __name__ == "__main__":
    print("Gene Expression Algorithm: fit target f(x) = x^2 + 3x + 2")
    print(f"Population={POP_SIZE}, Genes={NUM_GENES}, Head={HEAD_LEN}, Tail={TAIL_LEN}, "
          f"Mutation={MUTATION_RATE}, Crossover={CROSSOVER_RATE}, Generations={GENERATIONS}\n")
    best, best_fit = gene_expression_algorithm()

    print("\nBest chromosome (genotype):")
    for k, gene in enumerate(best, 1):
        print(f"  Gene {k}: {''.join(gene[:HEAD_LEN])} | {''.join(gene[HEAD_LEN:])}")
    print("Expressed solution (phenotype):", phenotype_string(best))
    print(f"Best fitness: {best_fit:.6f}")

    print("\n   x   | target f(x) | evolved g(x)")
    trees = express(best)
    for x in [-3, -1, 0, 2, 4]:
        print(f"{x:6.1f} | {target(x):11.4f} | {sum(evaluate_tree(t, x) for t in trees):11.4f}")
