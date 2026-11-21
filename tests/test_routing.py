"""Tests for Phase 2 routing (hasl/swarm/routing.py)."""

import math
import os

import matplotlib.pyplot as plt
import numpy as np
import pytest

from hasl.swarm.routing import (BS, build_graph, decode_route, dijkstra_route, exhaustive_route,
                                pso_route, route_distance, route_fitness, transmitter_battery_avg)
from hasl.swarm.swarm import build_swarm
from hasl.viz.plots import plot_pso_convergence, plot_route

BS_POS = (0, 0)


@pytest.fixture
def small(cfg):
    """Hand-made 4-drone line where a battery-rich detour beats the shortest path under F = D - 0.4 B,
    B = mean battery of the transmitting drones (source + relays). Source S has 50 %.
        S (300,0) -- A (150,0) -- BS (0,0)   straight: D = 300,    B = (50+10)/2  = 30 -> F = 300 - 12     = 288
        S (300,0) -- H (150,30) -- BS         detour:   D ~ 305.9,  B = (50+100)/2 = 75 -> F ~ 305.9 - 30   = 275.9
        F (450,0) far drone, reachable only via S.
    """
    cfg["radio"]["comm_range_m"] = 160.0
    pos = {"S": (300, 0), "A": (150, 0), "H": (150, 30), "F": (450, 0)}
    bat = {"S": 50, "A": 10, "H": 100, "F": 50}
    return cfg, pos, bat


# ---------------------------------------------------------------- graph / fitness / decoding
def test_graph_respects_comm_range(small):
    cfg, pos, bat = small
    nodes, coords, adj = build_graph(pos, BS_POS, cfg["radio"]["comm_range_m"])
    assert set(adj["S"]) == {"A", "H", "F"}               # S-F is exactly 150 m
    assert BS not in adj["S"]                              # 300 m > 160 m
    for a in adj:
        for b in adj[a]:
            assert a in adj[b]
            assert math.dist(coords[a], coords[b]) <= 160.0


def test_report_fitness_formula(small):
    cfg, pos, bat = small
    _, coords, _ = build_graph(pos, BS_POS, 160.0)
    r = ["S", "H", BS]
    D = math.dist((300, 0), (150, 30)) + math.dist((150, 30), (0, 0))
    assert route_fitness(r, coords, bat, cfg) == pytest.approx(D - 0.4 * (50 + 100) / 2)
    assert route_distance(r, coords) == pytest.approx(D)
    cfg2 = dict(cfg, routing=dict(cfg["routing"], battery_weight=0.0))
    assert route_fitness(r, coords, bat, cfg2) == pytest.approx(D)


def test_direct_route_uses_source_battery(cfg):
    """No relays: B = the source's own battery (B is never undefined)."""
    coords = {"S": (100, 0), BS: (0, 0)}
    assert route_fitness(["S", BS], coords, {"S": 90}, cfg) == pytest.approx(100.0 - 0.4 * 90)


def test_B_includes_source_and_relays_not_base_station():
    assert transmitter_battery_avg(["S", "A", "B", BS], {"S": 30, "A": 60, "B": 90}) == pytest.approx(60.0)


def test_decoder_never_loops_and_detects_dead_end(small):
    cfg, pos, bat = small
    nodes, _, adj = build_graph(pos, BS_POS, 160.0)
    rng = np.random.default_rng(0)
    for _ in range(200):
        route, ok = decode_route(rng.random(len(nodes)), "S", nodes, adj, len(nodes))
        assert len(route) == len(set(route))
        assert ok == (route[-1] == BS)
    # keys that send S -> F first: F has no other neighbour -> stuck -> invalid
    keys = [0.0 if n != "F" else 1.0 for n in nodes]
    route, ok = decode_route(keys, "S", nodes, adj, len(nodes))
    assert route == ["S", "F"] and not ok


# ---------------------------------------------------------------- algorithms
def test_pso_finds_battery_detour_and_matches_exhaustive(small):
    cfg, pos, bat = small
    pso = pso_route("S", pos, bat, BS_POS, cfg)
    opt = exhaustive_route("S", pos, bat, BS_POS, cfg)
    dij = dijkstra_route("S", pos, bat, BS_POS, cfg)
    assert dij.route == ["S", "A", BS]                     # shortest distance, F = 288
    assert dij.fitness == pytest.approx(300 - 0.4 * 30)
    assert opt.route == ["S", "H", BS]                     # best F (battery-rich relay)
    assert pso.route == opt.route and pso.fitness == pytest.approx(opt.fitness)
    assert pso.fitness < dij.fitness
    assert pso.relays == 1 and pso.distance_m == pytest.approx(route_distance(pso.route, build_graph(pos, BS_POS, 160)[1]))
    assert len(pso.history) == pso.iterations_run + 1
    assert all(b <= a for a, b in zip(pso.history, pso.history[1:]))        # gbest never gets worse
    assert pso.history[pso.iterations_to_converge] == pytest.approx(pso.fitness)


def test_pso_is_deterministic_with_seed(small):
    cfg, pos, bat = small
    a, b = pso_route("F", pos, bat, BS_POS, cfg, seed=7), pso_route("F", pos, bat, BS_POS, cfg, seed=7)
    assert a.route == b.route and a.history == b.history


def test_unreachable_source_is_infeasible(small):
    cfg, pos, bat = small
    pos = dict(pos, X=(5000, 5000))
    bat = dict(bat, X=80)
    for fn in (pso_route, dijkstra_route, exhaustive_route):
        r = fn("X", pos, bat, BS_POS, cfg)
        assert not r.feasible and r.route == []


def test_dijkstra_is_shortest_distance(cfg):
    swarm = build_swarm(15, cfg)
    pos = {n: d.pos for n, d in swarm.items()}
    bat = {n: d.start_battery_pct for n, d in swarm.items()}
    cfg0 = dict(cfg, routing=dict(cfg["routing"], battery_weight=0.0))      # F = D  -> optimum = shortest
    for src in ("Drone_5", "Drone_14", "Drone_1"):
        d = dijkstra_route(src, pos, bat, (250, 250), cfg)
        o = exhaustive_route(src, pos, bat, (250, 250), cfg0)
        assert d.distance_m == pytest.approx(o.distance_m)


def test_15_drone_swarm_pso_never_worse_than_dijkstra(cfg):
    swarm = build_swarm(15, cfg)
    pos = {n: d.pos for n, d in swarm.items()}
    bat = {n: d.start_battery_pct for n, d in swarm.items()}
    _, coords, _ = build_graph(pos, (250, 250), cfg["radio"]["comm_range_m"])
    for src in pos:
        pso = pso_route(src, pos, bat, (250, 250), cfg)
        dij = dijkstra_route(src, pos, bat, (250, 250), cfg)
        assert pso.feasible
        assert pso.fitness <= dij.fitness + 1e-6
        for a, b in zip(pso.route[:-1], pso.route[1:]):            # every hop within comm range
            assert math.dist(coords[a], coords[b]) <= cfg["radio"]["comm_range_m"]
        assert len(set(pso.route)) == len(pso.route)


def test_extended_fitness_option(small):
    cfg, pos, bat = small
    cfg["routing"]["fitness"] = "extended"
    r = pso_route("S", pos, bat, BS_POS, cfg)
    assert r.feasible and math.isfinite(r.fitness)
    assert r.fitness == pytest.approx(exhaustive_route("S", pos, bat, BS_POS, cfg).fitness)


# ---------------------------------------------------------------- figures
def test_route_and_convergence_plots(small, tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("plt.show() must not be called")
    monkeypatch.setattr(plt, "show", boom)
    cfg, pos, bat = small
    nodes, coords, adj = build_graph(pos, BS_POS, 160.0)
    res = pso_route("S", pos, bat, BS_POS, cfg)
    tiers = {n: "Weak" for n in pos}
    f1 = plot_route(coords, adj, res.route, tiers, bat, 160.0, "t", str(tmp_path / "r.png"))
    f2 = plot_pso_convergence([{"source": "S", "history": res.history, "mean_history": res.mean_history,
                                "converged_at": res.iterations_to_converge, "dijkstra_f": 288.0}],
                              str(tmp_path / "c.png"))
    assert os.path.getsize(f1) > 0 and os.path.getsize(f2) > 0
