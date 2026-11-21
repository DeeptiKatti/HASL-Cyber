"""
hasl/training/core.py

Network-free training logic (so it can be unit-tested):

  ServerCore      Base Station update rules
    async_update  one drone's batch -> tau = version - version_seen (MEASURED from real concurrency),
                  alpha = 1 / (1 + tau)^gamma, backward of alpha * loss, ONE optimizer step, version + 1.
                  Returns d(alpha*loss)/d(smashed) -> sent back to the drone.
    sync_update   one batch from EVERY drone (barrier): gradients of mean over drones of their losses are
                  accumulated, then ONE optimizer step, version + 1 (so tau = 0 by construction).

  replay_async / replay_sync   MODELED timeline: replay an experiment with MEASURED compute times per
                  update plus MODELED air delays (smashed forward + gradient back) per hop.

  stats           median / quartiles for the benchmark.
"""

import heapq
import statistics

import numpy as np
import torch
import torch.nn as nn


class ServerCore:
    def __init__(self, servers, optimizer, gamma=0.0):
        self.servers, self.opt, self.gamma = servers, optimizer, float(gamma)
        self.loss_fn = nn.BCEWithLogitsLoss()
        self.version = 0

    def alpha(self, tau):
        return 1.0 / (1.0 + tau) ** self.gamma

    def async_update(self, x, y, cut, version_seen):
        tau = self.version - int(version_seen)
        if tau < 0:
            raise ValueError("drone claims a version newer than the server")
        a = self.alpha(tau)
        x = x.detach().requires_grad_(True)
        loss = self.loss_fn(self.servers[cut](x), y)
        (a * loss).backward()
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        before = self.version
        self.version += 1
        return x.grad.detach(), {"tau": tau, "alpha": a, "loss": loss.item(), "weighted_loss": a * loss.item(),
                                 "version_before": before, "version_after": self.version}

    def sync_update(self, batches):
        """batches: list of (x, y, cut, version_seen) - one per drone. One optimizer step for all."""
        n, grads, infos = len(batches), [], []
        before = self.version
        for x, y, cut, seen in batches:
            tau = self.version - int(seen)
            x = x.detach().requires_grad_(True)
            loss = self.loss_fn(self.servers[cut](x), y)
            (loss / n).backward()                       # accumulate the mean over drones
            grads.append(x)
            infos.append({"tau": tau, "alpha": 1.0, "loss": loss.item(), "weighted_loss": loss.item() / n,
                          "version_before": before})
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.version += 1
        for i in infos:
            i["version_after"] = self.version
        return [x.grad.detach() for x in grads], infos

    def sync_update_per_batch(self, batches):
        """Barrier kept, but ONE optimizer step PER drone batch in the given (fixed) order: the fair
        control for the step-count confound (same number of server steps as async). Within a round the
        k-th batch sees k updates made after its drone's version, so tau = 0, 1, 2 (MEASURED); alpha = 1."""
        if self.gamma != 0:
            raise ValueError("sync per-batch steps use gamma = 0 (alpha = 1)")
        grads, infos = [], []
        for x, y, cut, seen in batches:
            g, info = self.async_update(x, y, cut, seen)
            grads.append(g)
            infos.append(info)
        return grads, infos


# ============================================================================ MODELED timeline
def _pick(seq, k, key):
    """k-th measured value of `key` for a drone; beyond the measured sequence use the drone's median."""
    if k < len(seq):
        return seq[k][key]
    return statistics.median(s[key] for s in seq)


def replay_async(per_drone, total_updates):
    """
    per_drone: {drone: [ {fwd, server, bwd, air_fwd, air_back} per update, in that drone's order ]}
    Each drone works independently; the single server processes requests in ARRIVAL order.
    Returns sorted list of (server_finish_time, drone).
    """
    k = {d: 0 for d in per_drone}
    heap = [(_pick(s, 0, "fwd") + _pick(s, 0, "air_fwd"), d) for d, s in per_drone.items()]
    heapq.heapify(heap)
    server_free, done = 0.0, []
    while len(done) < total_updates:
        arrival, d = heapq.heappop(heap)
        s, i = per_drone[d], k[d]
        end = max(arrival, server_free) + _pick(s, i, "server")
        server_free = end
        done.append((end, d))
        nxt = end + _pick(s, i, "air_back") + _pick(s, i, "bwd")
        k[d] = i + 1
        heapq.heappush(heap, (nxt + _pick(s, i + 1, "fwd") + _pick(s, i + 1, "air_fwd"), d))
    return done


def replay_sync(rounds):
    """
    rounds: list of {"server": round server time, "drones": {drone: {fwd, bwd, air_fwd, air_back}}}
    The server waits for the slowest drone (compute + air) each round. Returns list of round end times.
    """
    start = {d: 0.0 for d in rounds[0]["drones"]} if rounds else {}
    ends = []
    for r in rounds:
        arrive = {d: start[d] + v["fwd"] + v["air_fwd"] for d, v in r["drones"].items()}
        end = max(arrive.values()) + r["server"]
        ends.append(end)
        for d, v in r["drones"].items():
            start[d] = end + v["air_back"] + v["bwd"]
    return ends


def stats(times):
    t = np.asarray(times, dtype=float)
    q1, med, q3 = np.percentile(t, [25, 50, 75])
    return {"median": float(med), "q1": float(q1), "q3": float(q3), "iqr": float(q3 - q1),
            "min": float(t.min()), "max": float(t.max())}


def to_tensor(x):
    return x if isinstance(x, torch.Tensor) else torch.as_tensor(x)
