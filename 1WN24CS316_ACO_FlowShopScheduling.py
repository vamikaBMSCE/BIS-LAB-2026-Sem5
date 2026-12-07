"""
Program 3: Ant Colony Optimization (ACO)
Application - Job Scheduling: Flow Shop with Setup Times

A plant must process 12 jobs across 4 sequential machines. Each job needs a
sequence-dependent setup time when switching between product types. Find
the job permutation that minimizes the total makespan (C_max).
"""
import random

# ---------------- 1. Define the Problem ----------------
NUM_JOBS, NUM_MACHINES = 12, 4
data = random.Random(7)                     # fixed problem instance
PROC_TIME = [[data.randint(2, 12) for _ in range(NUM_MACHINES)] for _ in range(NUM_JOBS)]
SETUP = [[0 if i == j else data.randint(1, 6) for j in range(NUM_JOBS)] for i in range(NUM_JOBS)]


def makespan(seq):
    """time[m] = completion time of the last job on machine m."""
    time = [0] * NUM_MACHINES
    prev = None
    for job in seq:
        for m in range(NUM_MACHINES):
            setup = SETUP[prev][job] if prev is not None else 0
            ready = time[m - 1] if m > 0 else 0          # job finished on previous machine
            start = max(time[m] + setup, ready)
            time[m] = start + PROC_TIME[job][m]
        prev = job
    return time[-1]


# ---------------- 2. Initialize Parameters ----------------
NUM_ANTS = 20
ITERATIONS = 100
ALPHA = 1.0           # pheromone importance
BETA = 2.0            # heuristic importance (1 / setup time)
RHO = 0.1             # evaporation rate
Q = 100.0
tau = [[1.0] * NUM_JOBS for _ in range(NUM_JOBS)]          # tau[prev][next]
tau_start = [1.0] * NUM_JOBS                               # pheromone for first job


# ---------------- 3. Construct Solutions ----------------
def build_permutation():
    first = random.choices(range(NUM_JOBS), weights=tau_start)[0]
    seq, remaining = [first], set(range(NUM_JOBS)) - {first}
    while remaining:
        cur = seq[-1]
        cand = list(remaining)
        weights = [(tau[cur][n] ** ALPHA) * ((1.0 / SETUP[cur][n]) ** BETA) for n in cand]
        nxt = random.choices(cand, weights=weights)[0]
        seq.append(nxt)
        remaining.remove(nxt)
    return seq


# ---------------- 4. Update Pheromones ----------------
def update_pheromone(best_seq, best_c):
    for i in range(NUM_JOBS):
        tau_start[i] *= (1 - RHO)
        for j in range(NUM_JOBS):
            tau[i][j] *= (1 - RHO)
    deposit = Q / best_c
    tau_start[best_seq[0]] += deposit
    for a, b in zip(best_seq, best_seq[1:]):
        tau[a][b] += deposit


def aco():
    best_seq, best_c = None, float("inf")
    print("Iteration | Best makespan so far")
    print("-" * 33)
    # ---------------- 5. Iterate ----------------
    for it in range(1, ITERATIONS + 1):
        for _ in range(NUM_ANTS):
            seq = build_permutation()
            c = makespan(seq)
            if c < best_c:
                best_c, best_seq = c, seq
        update_pheromone(best_seq, best_c)
        if it == 1 or it % 10 == 0:
            print(f"{it:9d} | {best_c} mins")
    return best_seq, best_c


# ---------------- 6. Output the Best Solution ----------------
if __name__ == "__main__":
    print(f"ACO - Flow Shop with Setup Times ({NUM_JOBS} jobs x {NUM_MACHINES} machines)")
    print(f"Ants={NUM_ANTS}, alpha={ALPHA}, beta={BETA}, rho={RHO}, Iterations={ITERATIONS}\n")
    seq, c = aco()
    print("\nOptimal Job Sequence :", [j + 1 for j in seq])
    print(f"Minimum Total Makespan (C_max) : {c} mins")
    print(f"Identity order 1..12 makespan  : {makespan(list(range(NUM_JOBS)))} mins (for comparison)")
