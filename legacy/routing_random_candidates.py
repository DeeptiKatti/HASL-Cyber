"""
hasl/swarm/routing.py

Route selection from a source drone to the Base Station.
(Moved from src/pso_routing.py.)

Fixes vs the old file:
  * lines 102-117 (print / plot / `return final_route`) were outdented to
    module level -> "SyntaxError: 'return' outside function". Because the
    import failed, the backend ALWAYS used its hard-coded fallback route.
    They are now back inside find_optimal_route().
  * plotting is no longer done inside the routing function; pass
    `figure_path` to save the route plot via hasl.viz.plots.
  * accepts an `rng` (random.Random) so runs are reproducible.

NOTE (honest status): this is still the ORIGINAL algorithm — 5 random
2-relay candidates, best one by fitness. It is NOT yet a real particle swarm
optimisation. Phase 2 replaces it with real PSO.
"""

import math
import random


def calculate_distance(point1, point2):
    """Euclidean distance between two (x, y) points."""
    return math.sqrt((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2)


def fitness(route, drone_positions, battery_levels, base_station):
    """
    Lower fitness = better route.
    score = total path distance (incl. last hop to Base Station) - 0.4 * mean battery of route drones
    """
    total_distance = 0.0
    for i in range(len(route) - 1):
        total_distance += calculate_distance(drone_positions[route[i]], drone_positions[route[i + 1]])
    total_distance += calculate_distance(drone_positions[route[-1]], base_station)

    battery_score = sum(battery_levels[d] for d in route) / len(route)
    return total_distance - 0.4 * battery_score


def find_optimal_route(source_drone, drone_positions, battery_levels, base_station,
                       num_candidates=5, num_relays=2, rng=None, figure_path=None, verbose=True):
    """
    Returns the chosen route as a list ending in "Base_Station",
    e.g. ["Drone_1", "Drone_4", "Drone_9", "Base_Station"].
    """
    rng = rng or random.Random()
    if verbose:
        print("\n========== ROUTING (random candidates; real PSO in Phase 2) ==========\n")

    if source_drone not in drone_positions:
        raise ValueError(f"Unknown source drone: {source_drone}")

    available = [d for d in drone_positions if d != source_drone]
    if len(available) < num_relays:
        raise ValueError(f"At least {num_relays} relay drones are required.")

    candidate_routes = [[source_drone] + rng.sample(available, num_relays) for _ in range(num_candidates)]

    best_route, best_score = None, float("inf")
    for idx, route in enumerate(candidate_routes):
        score = fitness(route, drone_positions, battery_levels, base_station)
        if verbose:
            print(f"Candidate {idx + 1}")
            print("Route :", route)
            print(f"Fitness : {score:.2f}\n")
        if score < best_score:
            best_score, best_route = score, route

    final_route = best_route + ["Base_Station"]
    if verbose:
        print("Best Route Selected")
        print(" -> ".join(final_route))

    if figure_path:
        from hasl.viz.plots import plot_pso_network
        plot_pso_network(drone_positions, final_route, base_station, figure_path)

    return final_route
