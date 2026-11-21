"""
hasl/swarm/routing.py   (Phase 2: real PSO routing)

Chooses a multi-hop relay route from a source drone to the Base Station.

1. Connectivity graph
   Nodes = drones + Base Station ("Base_Station"). Two nodes are neighbours only if they
   are within `radio.comm_range_m` metres (default 200 m, see configs/default.yaml).

2. Fitness (lower = better)
   default "report":   F = D - beta * B           (our report's equation, beta = 0.4 from config)
       D = total route distance in metres (source -> relays -> Base Station)
       B = average battery % of all TRANSMITTING drones on the route = source + relays
           (team decision after Phase 2; same as the July code; never undefined)
   optional "extended": F = w_delay*delay_s + w_energy*energy_J - w_battery*B + w_hop*hops
       delay and energy are MODELED for one smashed-data payload (see extended_terms()).

3. Particle Swarm Optimisation with RANDOM-KEY encoding
   Each particle is a vector of keys x in [0, 1], one key per node (drones + Base Station).
   Decoding (greedy, from the source): at the current node, go to the UNVISITED neighbour
   with the highest key; stop when the Base Station is reached. Because visited nodes are
   never revisited, a route can never loop. If the walk gets stuck (no unvisited neighbour)
   or exceeds max_hops, the route is INVALID and gets
       F = invalid_penalty + distance(stuck node -> Base Station)
   (the extra distance gives the swarm a direction to improve in).
   Update rule (standard PSO, inertia form):
       v <- w*v + c1*r1*(pbest - x) + c2*r2*(gbest - x)      r1, r2 ~ U(0,1) per dimension
       v <- clip(v, -v_max, v_max);   x <- clip(x + v, 0, 1)
   Stops after `iterations`, or earlier if gbest has not improved for `patience` iterations.
   "iterations to converge" = the iteration at which the final gbest was first reached.

4. Baselines (same graph, same fitness function)
   * Dijkstra: shortest total-distance route (ignores battery).
   * Exhaustive: every loop-free route enumerated -> the TRUE optimum of F (feasible here:
     at most ~9,000 routes per source for 15 drones at 200 m). Used to check PSO.

The old "5 random 2-relay candidates" code is kept only in legacy/routing_random_candidates.py.
"""

import heapq
import math
import time
from dataclasses import dataclass, field

import numpy as np

from hasl.config import load_config

BS = "Base_Station"


# ============================================================================ graph
def build_graph(positions, base_station, comm_range):
    """positions: {name: (x, y)}. Returns (nodes list, coords dict, adjacency {node: [neighbours]})."""
    coords = dict(positions)
    coords[BS] = tuple(base_station)
    nodes = list(positions) + [BS]
    adj = {a: [b for b in nodes if b != a and math.dist(coords[a], coords[b]) <= comm_range] for a in nodes}
    return nodes, coords, adj


def route_distance(route, coords):
    return sum(math.dist(coords[a], coords[b]) for a, b in zip(route[:-1], route[1:]))


# ============================================================================ fitness
def extended_terms(route, coords, cfg):
    """MODELED delay (s) and radio energy (J) for sending one payload along `route`.
    Per hop: delay = bits / bitrate + d / c ;  energy = E_tx(bits, d) + E_rx(bits)  (first-order radio model)."""
    from hasl.swarm.energy import radio_rx_energy_j, radio_tx_energy_j
    r = cfg["radio"]
    bits = cfg["routing"]["extended"]["payload_bytes"] * 8
    delay = energy = 0.0
    for a, b in zip(route[:-1], route[1:]):
        d = math.dist(coords[a], coords[b])
        delay += bits / r["bitrate_bps"] + d / 3.0e8
        energy += radio_tx_energy_j(bits, d, r) + radio_rx_energy_j(bits, r)
    return delay, energy


def transmitter_battery_avg(route, batteries):
    """B = mean battery % of the drones that transmit on this route: source + relays (not the Base Station)."""
    senders = route[:-1]
    return sum(batteries[n] for n in senders) / len(senders)


def route_fitness(route, coords, batteries, cfg):
    """Fitness of a VALID route (list of node names from source to Base_Station)."""
    rc = cfg["routing"]
    B = transmitter_battery_avg(route, batteries)
    D = route_distance(route, coords)
    if rc["fitness"] == "report":
        return D - rc["battery_weight"] * B
    if rc["fitness"] == "extended":
        w = rc["extended"]
        delay, energy = extended_terms(route, coords, cfg)
        return w["w_delay"] * delay + w["w_energy"] * energy - w["w_battery"] * B + w["w_hop"] * (len(route) - 1)
    raise ValueError(f"unknown fitness: {rc['fitness']}")


# ============================================================================ decoding
def decode_route(keys, source, nodes, adj, max_hops):
    """Random-key decoding. Returns (route, valid)."""
    key = dict(zip(nodes, keys))
    route, visited, cur = [source], {source}, source
    while cur != BS:
        options = [n for n in adj[cur] if n not in visited]
        if not options or len(route) - 1 >= max_hops:
            return route, False
        cur = max(options, key=lambda n: key[n])
        route.append(cur)
        visited.add(cur)
    return route, True


# ============================================================================ result
@dataclass
class RouteResult:
    source: str
    route: list                     # [source, relay..., "Base_Station"]  (empty if no route exists)
    feasible: bool
    relays: int
    distance_m: float
    fitness: float
    iterations_to_converge: int     # PSO only; 0 for baselines
    iterations_run: int
    time_s: float                   # MEASURED wall-clock time of the search
    history: list = field(default_factory=list)   # gbest fitness after each iteration (PSO)
    mean_history: list = field(default_factory=list)   # mean personal-best F over particles with a valid route


def _result(source, route, coords, batteries, cfg, t, it_conv=0, it_run=0, history=None):
    if not route:
        return RouteResult(source, [], False, 0, float("nan"), float("nan"), it_conv, it_run, t, history or [])
    return RouteResult(source, route, True, len(route) - 2, route_distance(route, coords),
                       route_fitness(route, coords, batteries, cfg), it_conv, it_run, t, history or [])


def reachable(source, adj):
    """True if the Base Station can be reached from source at all."""
    seen, stack = {source}, [source]
    while stack:
        u = stack.pop()
        if u == BS:
            return True
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return False


# ============================================================================ PSO
def pso_route(source, positions, batteries, base_station, cfg=None, seed=None):
    """Real PSO (random-key). Returns RouteResult."""
    cfg = cfg or load_config()
    p = cfg["routing"]["pso"]
    t0 = time.perf_counter()
    nodes, coords, adj = build_graph(positions, base_station, cfg["radio"]["comm_range_m"])
    if source not in positions:
        raise ValueError(f"unknown source drone: {source}")
    if not reachable(source, adj):
        return _result(source, [], coords, batteries, cfg, time.perf_counter() - t0)

    rng = np.random.default_rng(p["seed"] if seed is None else seed)
    n_part, dim = p["particles"], len(nodes)
    max_hops = p["max_hops"] or len(nodes)

    def evaluate(keys):
        route, ok = decode_route(keys, source, nodes, adj, max_hops)
        if ok:
            return route_fitness(route, coords, batteries, cfg), route
        return p["invalid_penalty"] + math.dist(coords[route[-1]], coords[BS]), None

    x = rng.random((n_part, dim))
    v = rng.uniform(-p["v_max"], p["v_max"], (n_part, dim))
    fit = np.empty(n_part)
    routes = [None] * n_part
    for i in range(n_part):
        fit[i], routes[i] = evaluate(x[i])
    pbest_x, pbest_f, pbest_r = x.copy(), fit.copy(), list(routes)
    g = int(np.argmin(pbest_f))
    gbest_x, gbest_f, gbest_r = pbest_x[g].copy(), float(pbest_f[g]), pbest_r[g]

    def valid_mean():
        ok = pbest_f < p["invalid_penalty"]
        return float(pbest_f[ok].mean()) if ok.any() else float("nan")

    history, mean_history, converged_at, since_improve, it = [gbest_f], [valid_mean()], 0, 0, 0
    for it in range(1, p["iterations"] + 1):
        r1, r2 = rng.random((n_part, dim)), rng.random((n_part, dim))
        v = p["w"] * v + p["c1"] * r1 * (pbest_x - x) + p["c2"] * r2 * (gbest_x - x)
        v = np.clip(v, -p["v_max"], p["v_max"])
        x = np.clip(x + v, 0.0, 1.0)
        for i in range(n_part):
            f, r = evaluate(x[i])
            if f < pbest_f[i]:
                pbest_f[i], pbest_x[i], pbest_r[i] = f, x[i].copy(), r
        g = int(np.argmin(pbest_f))
        if pbest_f[g] < gbest_f - 1e-9:
            gbest_f, gbest_x, gbest_r = float(pbest_f[g]), pbest_x[g].copy(), pbest_r[g]
            converged_at, since_improve = it, 0
        else:
            since_improve += 1
        history.append(gbest_f)
        mean_history.append(valid_mean())
        if since_improve >= p["patience"]:
            break

    res = _result(source, gbest_r or [], coords, batteries, cfg, time.perf_counter() - t0,
                  converged_at, it, history)
    res.mean_history = mean_history
    return res


# ============================================================================ baselines
def dijkstra_route(source, positions, batteries, base_station, cfg=None):
    """Shortest total-distance route on the same comm-range graph."""
    cfg = cfg or load_config()
    t0 = time.perf_counter()
    nodes, coords, adj = build_graph(positions, base_station, cfg["radio"]["comm_range_m"])
    dist, prev, heap = {source: 0.0}, {}, [(0.0, source)]
    while heap:
        d, u = heapq.heappop(heap)
        if u == BS:
            break
        if d > dist.get(u, math.inf):
            continue
        for w in adj[u]:
            nd = d + math.dist(coords[u], coords[w])
            if nd < dist.get(w, math.inf):
                dist[w], prev[w] = nd, u
                heapq.heappush(heap, (nd, w))
    route = []
    if BS in dist:
        route, n = [BS], BS
        while n != source:
            n = prev[n]
            route.append(n)
        route.reverse()
    return _result(source, route, coords, batteries, cfg, time.perf_counter() - t0)


def exhaustive_route(source, positions, batteries, base_station, cfg=None, limit=2_000_000):
    """Enumerate every loop-free route (depth-first) and return the true optimum of F.
    Raises if more than `limit` routes exist (then the check is not feasible)."""
    cfg = cfg or load_config()
    t0 = time.perf_counter()
    nodes, coords, adj = build_graph(positions, base_station, cfg["radio"]["comm_range_m"])
    max_hops = cfg["routing"]["pso"]["max_hops"] or len(nodes)
    best = {"f": math.inf, "r": None, "n": 0}

    def dfs(route, visited):
        u = route[-1]
        for w in adj[u]:
            if w == BS:
                best["n"] += 1
                if best["n"] > limit:
                    raise RuntimeError("too many routes for exhaustive search")
                r = route + [BS]
                if len(r) - 1 <= max_hops:
                    f = route_fitness(r, coords, batteries, cfg)
                    if f < best["f"] - 1e-9:
                        best["f"], best["r"] = f, r
            elif w not in visited and len(route) < max_hops:
                visited.add(w)
                route.append(w)
                dfs(route, visited)
                route.pop()
                visited.remove(w)

    dfs([source], {source})
    res = _result(source, best["r"] or [], coords, batteries, cfg, time.perf_counter() - t0)
    res.iterations_run = best["n"]          # number of routes enumerated
    return res
