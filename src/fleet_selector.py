"""
fleet_selector.py — Genetic Algorithm Fleet Selection (Module 2)
================================================================
Selects optimal number of Light and Heavy drones under a configurable
budget using a Genetic Algorithm.
"""

import random
from typing import List, Tuple, Dict
from src.grid_model import GridCell, DRONE_SPECS, get_hubs, manhattan


# ── GA parameters ───────────────────────────────────────────────────
POP_SIZE = 40
GENERATIONS = 80
CROSSOVER_RATE = 0.7
MUTATION_RATE = 0.3
ELITISM = 2            # top N kept unchanged each generation


def _total_demand(grid: List[List[GridCell]]) -> float:
    return sum(c.demand for row in grid for c in row)


def _coverage(grid: List[List[GridCell]], n_light: int, n_heavy: int) -> float:
    """
    Estimate what fraction of total demand the fleet can cover.
    Each drone covers cells within its range from the nearest hub.
    Light drones handle cells with demand ≤ payload; heavy handle all.
    """
    hubs = get_hubs(grid)
    if not hubs:
        return 0.0

    total_demand = _total_demand(grid)
    if total_demand == 0:
        return 1.0

    # Sort cells by demand (descending) — greedy coverage estimate
    cells = sorted(
        [c for row in grid for c in row if c.demand > 0],
        key=lambda c: c.demand, reverse=True,
    )

    covered = 0.0
    light_left, heavy_left = n_light, n_heavy

    for cell in cells:
        nearest_hub_dist = min(manhattan(cell.pos, h) for h in hubs)
        # Try heavy first for high-demand cells
        if cell.demand > 2.0 and heavy_left > 0:
            spec = DRONE_SPECS["Heavy"]
            if nearest_hub_dist * 2 <= spec["range_cells"]:
                covered += cell.demand
                heavy_left -= 1
                continue
        # Try light
        if light_left > 0:
            spec = DRONE_SPECS["Light"]
            if nearest_hub_dist * 2 <= spec["range_cells"]:
                covered += cell.demand
                light_left -= 1
                continue
        # Fall back to heavy
        if heavy_left > 0:
            spec = DRONE_SPECS["Heavy"]
            if nearest_hub_dist * 2 <= spec["range_cells"]:
                covered += cell.demand
                heavy_left -= 1

    return min(covered / total_demand, 1.0)


def fitness(grid: List[List[GridCell]], n_light: int, n_heavy: int,
            budget: int) -> float:
    """
    Multi-objective fitness:
      0.45 × coverage   — geographic demand coverage
      0.25 × throughput — parallel delivery capacity (more drones = higher)
      0.15 × diversity  — rewards mixed fleet (both drone types)
      0.15 × efficiency — penalises wasted budget (cost/budget)

    Returns -1 if budget exceeded or fleet is empty.
    """
    cost = n_light * DRONE_SPECS["Light"]["cost"] + n_heavy * DRONE_SPECS["Heavy"]["cost"]
    if cost > budget:
        return -1.0
    total = n_light + n_heavy
    if total == 0:
        return -1.0

    cov = _coverage(grid, n_light, n_heavy)

    # Throughput: normalise fleet size against max affordable fleet
    max_affordable = budget // DRONE_SPECS["Light"]["cost"]  # cheapest drone
    throughput = min(total / max(max_affordable * 0.6, 1), 1.0)

    # Diversity bonus: reward having both types
    ratio = min(n_light, n_heavy) / total
    diversity = min(ratio / 0.3, 1.0)

    # Efficiency: reward spending budget wisely (not too little, not over)
    spend_ratio = cost / budget
    efficiency = 1.0 - abs(spend_ratio - 0.75)  # peaks at 75% budget usage

    return 0.45 * cov + 0.25 * throughput + 0.15 * diversity + 0.15 * efficiency


def _random_chromosome(budget: int) -> Tuple[int, int]:
    """Random (n_light, n_heavy) biased towards using 50-90% of budget."""
    max_light = budget // DRONE_SPECS["Light"]["cost"]
    max_heavy = budget // DRONE_SPECS["Heavy"]["cost"]
    # Sample from a range that uses 40-100% of budget
    for _ in range(20):
        nl = random.randint(0, max_light)
        nh = random.randint(0, max_heavy)
        cost = nl * DRONE_SPECS["Light"]["cost"] + nh * DRONE_SPECS["Heavy"]["cost"]
        if 0.4 * budget <= cost <= budget:
            return (nl, nh)
    return (random.randint(0, max_light), random.randint(0, max_heavy))


def _crossover(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, int]:
    if random.random() < CROSSOVER_RATE:
        return (a[0], b[1])
    return a


def _mutate(chrom: Tuple[int, int], budget: int) -> Tuple[int, int]:
    n_light, n_heavy = chrom
    max_light = budget // DRONE_SPECS["Light"]["cost"]
    max_heavy = budget // DRONE_SPECS["Heavy"]["cost"]
    # Scale mutation range with budget size
    light_delta = max(2, max_light // 4)
    heavy_delta = max(1, max_heavy // 3)
    if random.random() < MUTATION_RATE:
        n_light = max(0, min(max_light, n_light + random.randint(-light_delta, light_delta)))
    if random.random() < MUTATION_RATE:
        n_heavy = max(0, min(max_heavy, n_heavy + random.randint(-heavy_delta, heavy_delta)))
    return (n_light, n_heavy)


def select_fleet_ga(grid: List[List[GridCell]], budget: int = 10000,
                    seed: int = 42) -> Dict:
    """
    Run a Genetic Algorithm to find the best (n_light, n_heavy) fleet
    under the given budget.

    Returns
    -------
    dict with keys:
        n_light, n_heavy, total_cost, fitness_score, budget,
        coverage_pct, generation_history
    """
    random.seed(seed)

    # Initialise population
    population = [_random_chromosome(budget) for _ in range(POP_SIZE)]
    history = []       # (gen, best_fitness)

    best_ever = None
    best_fitness = -999.0

    for gen in range(GENERATIONS):
        scored = []
        for chrom in population:
            f = fitness(grid, chrom[0], chrom[1], budget)
            scored.append((f, chrom))
            if f > best_fitness:
                best_fitness = f
                best_ever = chrom

        scored.sort(key=lambda x: x[0], reverse=True)
        history.append((gen, scored[0][0]))

        # Selection: tournament of size 3
        def tournament():
            contestants = random.sample(scored, min(3, len(scored)))
            return max(contestants, key=lambda x: x[0])[1]

        new_pop = [s[1] for s in scored[:ELITISM]]  # elitism
        while len(new_pop) < POP_SIZE:
            p1, p2 = tournament(), tournament()
            child = _crossover(p1, p2)
            child = _mutate(child, budget)
            new_pop.append(child)

        population = new_pop

    n_light, n_heavy = best_ever or (0, 0)
    total_cost = n_light * DRONE_SPECS["Light"]["cost"] + n_heavy * DRONE_SPECS["Heavy"]["cost"]
    cov = _coverage(grid, n_light, n_heavy)

    return {
        "n_light": n_light,
        "n_heavy": n_heavy,
        "total_cost": total_cost,
        "fitness_score": round(best_fitness, 4),
        "budget": budget,
        "coverage_pct": round(cov * 100, 1),
        "generation_history": history,
    }


if __name__ == "__main__":
    from src.grid_model import build_default_grid
    grid = build_default_grid()
    result = select_fleet_ga(grid, budget=10000)
    print(f"Fleet: {result['n_light']} Light + {result['n_heavy']} Heavy")
    print(f"Cost: ${result['total_cost']} / ${result['budget']}")
    print(f"Coverage: {result['coverage_pct']}%")
    print(f"Fitness: {result['fitness_score']}")
