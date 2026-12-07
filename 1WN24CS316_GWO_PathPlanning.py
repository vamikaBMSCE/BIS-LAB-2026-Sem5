"""
Program 5: Grey Wolf Optimizer (GWO)
Application - Path Planning: 2D Grid with Dynamic Obstacles

An autonomous warehouse robot must navigate a 50 x 50 grid from (0,0) to
(49,49) containing 15 static shelving units and 3 moving human workers with
predictable linear paths. Compute a collision-free path that minimizes both
path length and sharp turns.

Each wolf is a list of intermediate waypoints; the robot moves one grid
cell per time step (8-connected) from waypoint to waypoint.
"""
import random

# ---------------- 1. Define the Problem ----------------
GRID = 50
START, GOAL = (0, 0), (49, 49)
SHELVES = [(5, 4, 3, 10), (12, 0, 3, 9), (4, 20, 9, 3), (18, 10, 3, 12), (24, 2, 10, 3),
           (28, 12, 3, 10), (10, 30, 12, 3), (22, 24, 10, 3), (36, 8, 3, 12), (40, 24, 9, 3),
           (34, 30, 3, 10), (16, 38, 3, 10), (26, 42, 10, 3), (42, 36, 3, 8), (2, 40, 8, 3)]
#           (x, y, width, height) of each shelving unit
STATIC = {(x + i, y + j) for x, y, w, h in SHELVES for i in range(w) for j in range(h)}
# human workers: walk back and forth between two points, one cell per step
WORKERS = [((0, 26), (14, 26)), ((24, 30), (24, 48)), ((32, 46), (48, 46))]


def worker_position(worker, t):
    (x1, y1), (x2, y2) = worker
    length = max(abs(x2 - x1), abs(y2 - y1))
    k = t % (2 * length)
    k = k if k <= length else 2 * length - k           # ping-pong motion
    return (x1 + (x2 - x1) * k // length, y1 + (y2 - y1) * k // length)


def trace_grid_steps(points):
    """Expand waypoints into unit (8-connected) moves."""
    path = [points[0]]
    for target in points[1:]:
        x, y = path[-1]
        while (x, y) != target:
            x += (target[0] > x) - (target[0] < x)
            y += (target[1] > y) - (target[1] < y)
            path.append((x, y))
    return path


def evaluate_path(path):
    static_hits = sum(p in STATIC for p in path)
    dynamic_hits = sum(1 for t, (x, y) in enumerate(path) for w in WORKERS
                       if max(abs(x - worker_position(w, t)[0]), abs(y - worker_position(w, t)[1])) <= 1)
    dirs = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:])]
    turns = sum(d1 != d2 for d1, d2 in zip(dirs, dirs[1:]))
    return len(path) - 1, turns, static_hits, dynamic_hits


def waypoints(wolf):
    """Wolves move in continuous space; waypoints are rounded to grid cells."""
    return [START] + [(round(wolf[i]), round(wolf[i + 1])) for i in range(0, len(wolf), 2)] + [GOAL]


def fitness(wolf):
    length, turns, s_hits, d_hits = evaluate_path(trace_grid_steps(waypoints(wolf)))
    return length + 2 * turns + 1000 * (s_hits + d_hits)


# ---------------- 2. Initialize Parameters ----------------
NUM_WAYPOINTS = 3
DIM = 2 * NUM_WAYPOINTS
NUM_WOLVES = 40
ITERATIONS = 200
NUM_PACKS = 4            # independent wolf packs (restarts); the best alpha is kept


def clip(v):
    return max(0.0, min(GRID - 1.0, v))


def gwo(pack):
    # ---------------- 3. Initialize Population ----------------
    wolves = [[random.uniform(0, GRID - 1) for _ in range(DIM)] for _ in range(NUM_WOLVES)]
    leaders = sorted(wolves, key=fitness)[:3]

    for it in range(1, ITERATIONS + 1):
        # ---------------- 4. Evaluate Fitness ----------------
        leaders = sorted(wolves + leaders, key=fitness)[:3]
        alpha, beta, delta = leaders
        a = 2 * (1 - it / ITERATIONS)

        if it == 1 or it % 50 == 0:
            L, T, s, d = evaluate_path(trace_grid_steps(waypoints(alpha)))
            print(f"{pack:4d} | {it:9d} | {fitness(alpha):13d} | {L:11d} | {T:5d} | {s + d:10d}")

        # ---------------- 5. Update Positions ----------------
        new_wolves = []
        for wolf in wolves:
            pos = []
            for k in range(DIM):
                x = []
                for leader in (alpha, beta, delta):
                    A = 2 * a * random.random() - a
                    C = 2 * random.random()
                    x.append(leader[k] - A * abs(C * leader[k] - wolf[k]))
                pos.append(clip(sum(x) / 3))
            new_wolves.append(pos)
        wolves = new_wolves
        # ---------------- 6. Iterate ----------------
    return leaders[0]


def draw_map(path):
    """Downscaled map: 1 character = 2 x 2 grid cells (y grows upwards)."""
    on_path = set(path)
    worker_cells = {worker_position(w, t) for w in WORKERS for t in range(200)}
    for y in range(GRID - 2, -1, -2):
        row = ""
        for x in range(0, GRID, 2):
            block = {(x + i, y + j) for i in range(2) for j in range(2)}
            if (0, 0) in block:
                row += "S"
            elif (49, 49) in block:
                row += "G"
            elif block & on_path:
                row += "*"
            elif block & STATIC:
                row += "#"
            elif block & worker_cells:
                row += "~"
            else:
                row += "."
        print("   " + row)


# ---------------- 7. Output the Best Solution ----------------
if __name__ == "__main__":
    print("GWO - Warehouse Robot Path Planning (50x50 grid, 15 shelves, 3 moving workers)")
    print(f"Wolves={NUM_WOLVES}, Waypoints={NUM_WAYPOINTS}, Iterations={ITERATIONS}, Packs={NUM_PACKS}\n")
    print("Pack | Iteration | Alpha fitness | Path length | Turns | Collisions")
    print("-" * 69)
    best = min((gwo(p) for p in range(1, NUM_PACKS + 1)), key=fitness)
    path = trace_grid_steps(waypoints(best))
    length, turns, s_hits, d_hits = evaluate_path(path)
    print("\nBest waypoints   :", " -> ".join(str(p) for p in waypoints(best)))
    print(f"Path length      : {length} steps")
    print(f"Sharp turns      : {turns}")
    print(f"Collisions       : static={s_hits}, dynamic={d_hits} "
          f"({'collision-free' if s_hits + d_hits == 0 else 'NOT collision-free'})")
    print("\nMap (S=start, G=goal, *=path, #=shelf, ~=worker lane):")
    draw_map(path)
