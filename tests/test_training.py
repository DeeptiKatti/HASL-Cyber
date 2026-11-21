"""Phase 4 tests: labels, subsets, split-gradient correctness, staleness / alpha, sync barrier,
metrics, MODELED timeline replay, benchmark statistics and the gradient message to a drone."""

import copy
import os
import random

import numpy as np
import pytest
import torch
import torch.nn as nn

from hasl.data.dota_multilabel import is_resized, make_subsets, read_multihot
from hasl.network import protocol as P
from hasl.network.node import BS, Node
from hasl.training.core import ServerCore, replay_async, replay_sync, stats
from hasl.training.metrics import multilabel_metrics
from hasl.training.model_parts import base_model, setup_drone, setup_server


# =============================================================================== data
def test_read_multihot(tmp_path):
    p = tmp_path / "x.txt"
    p.write_text("3 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2\n3 0.5 0.5 0.6 0.5 0.6 0.6 0.5 0.6\n10 0 0 0 0 0 0 0 0\n\n")
    y = read_multihot(str(p))
    assert y.tolist() == [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0]
    p.write_text("16 0 0 0 0 0 0 0 0\n")
    with pytest.raises(ValueError):
        read_multihot(str(p))


def test_subsets_deterministic_disjoint_stratified(cfg):
    a, b = make_subsets(cfg, 3), make_subsets(cfg, 3)
    assert [[x[2] for x in s] for s in a["shards"]] == [[x[2] for x in s] for s in b["shards"]]
    names = [x[2] for s in a["shards"] for x in s]
    assert len(names) == len(set(names)) == cfg["training"]["n_train"]
    assert [len(s) for s in a["shards"]] == [600, 600, 600]
    assert len(a["val"]) == cfg["training"]["n_val"]
    frac = [sum(is_resized(x[2]) for x in s) / len(s) for s in a["shards"]]
    assert max(frac) - min(frac) < 0.01 and 0.03 < frac[0] < 0.06          # ~4.5 % resized in every shard
    assert all(os.path.exists(x[0]) and os.path.exists(x[1]) for x in a["val"][:20])


# =============================================================================== split gradients
@pytest.fixture(scope="module")
def vit_copy():
    from hasl.config import load_config
    return base_model(load_config(), fresh_copy=True)


def test_split_backprop_equals_unsplit_model(cfg, vit_copy):
    """Gradients via drone -> bytes -> server -> grad bytes -> drone equal those of the unsplit model."""
    m, cut = vit_copy, 4
    torch.manual_seed(0)
    x = torch.randn(2, 3, 224, 224)
    y = (torch.rand(2, 16) < 0.3).float()
    dm, _ = setup_drone(m, cut, cfg, drop_unused=False)
    servers, _ = setup_server(m, cfg, [cut])
    loss_fn = nn.BCEWithLogitsLoss()
    watch = {"drone block": dm.block.mlp.fc1.weight, "server block 11": m.blocks[11].attn.qkv.weight,
             "head": m.head.weight}

    z = dm(x)                                                                  # split path
    data, dt, shape = P.tensor_to_bytes(z.detach().numpy())
    xs = torch.from_numpy(P.bytes_to_tensor(data, dt, shape)).requires_grad_(True)
    loss_fn(servers[cut](xs), y).backward()
    gdata, gdt, gshape = P.tensor_to_bytes(xs.grad.numpy())
    z.backward(torch.from_numpy(P.bytes_to_tensor(gdata, gdt, gshape)))
    split = {k: v.grad.clone() for k, v in watch.items()}

    for v in watch.values():                                                   # unsplit path
        v.grad = None
    loss_fn(m(x), y).backward()
    for k, v in watch.items():
        assert torch.allclose(split[k], v.grad, atol=1e-6, rtol=1e-4), k
    assert m.blocks[0].attn.qkv.weight.grad is None                             # frozen prefix stays frozen
    assert m.blocks[7].attn.qkv.weight.grad is None                             # frozen server block (8..9)
    for v in watch.values():
        v.grad = None
    for p in m.parameters():
        p.requires_grad = False


# =============================================================================== server rules
def _tiny_core(gamma, lr=0.1, opt="sgd"):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Flatten(), nn.Linear(6, 3))
    o = torch.optim.SGD(net.parameters(), lr=lr)
    return ServerCore({1: net}, o, gamma=gamma), net


def test_tau_and_versions():
    core, _ = _tiny_core(1.0)
    x, y = torch.randn(2, 2, 3), torch.ones(2, 3)
    _, a = core.async_update(x, y, 1, version_seen=0)
    _, b = core.async_update(x, y, 1, version_seen=0)          # another drone that has not seen update 1
    _, c = core.async_update(x, y, 1, version_seen=2)
    assert (a["tau"], b["tau"], c["tau"]) == (0, 1, 0)
    assert (a["alpha"], b["alpha"]) == (1.0, 0.5)
    assert core.version == 3
    with pytest.raises(ValueError):
        core.async_update(x, y, 1, version_seen=99)


def test_alpha_scales_gradient_exactly():
    x, y = torch.randn(4, 2, 3), (torch.rand(4, 3) < 0.5).float()
    c0, _ = _tiny_core(0.0)
    c1, _ = _tiny_core(1.0)
    c0.version = c1.version = 3                                  # tau = 3 for both
    g0, i0 = c0.async_update(x, y, 1, 0)
    g1, i1 = c1.async_update(x, y, 1, 0)
    assert i0["alpha"] == 1.0 and i1["alpha"] == pytest.approx(0.25)
    assert torch.allclose(g1, 0.25 * g0)


def test_sync_is_one_step_on_the_mean_loss():
    core, net = _tiny_core(0.0, lr=1.0)
    ref = copy.deepcopy(net)
    batches = [(torch.randn(2, 2, 3), (torch.rand(2, 3) < 0.5).float(), 1, 0) for _ in range(3)]
    grads, infos = core.sync_update(batches)
    assert core.version == 1 and [i["tau"] for i in infos] == [0, 0, 0] and len(grads) == 3
    loss = sum(nn.BCEWithLogitsLoss()(ref(x), y) for x, y, _, _ in batches) / 3
    loss.backward()
    with torch.no_grad():
        for p in ref.parameters():
            p -= p.grad
    for a, b in zip(net.parameters(), ref.parameters()):
        assert torch.allclose(a, b, atol=1e-6)


# =============================================================================== metrics / timeline / stats
def test_metrics_hand_example():
    y = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 0]])
    s = np.array([[0.9, 0.6, 0.1], [0.1, 0.2, 0.2], [0.8, 0.7, 0.3], [0.3, 0.1, 0.9]])
    m = multilabel_metrics(y, s, 0.5)
    assert m["excluded"] == [2]
    assert m["ap"][0] == pytest.approx(1.0) and m["ap"][1] == pytest.approx((1 + 2 / 3) / 2)
    assert m["mAP"] == pytest.approx((1 + (1 + 2 / 3) / 2) / 2)
    assert m["macro_f1"] == pytest.approx((1.0 + 0.5) / 2)
    # micro over all 3 columns: TP 3, FP 2 (class 1 row 0, class 2 row 3), FN 1
    assert m["micro_f1"] == pytest.approx(2 * 3 / (2 * 3 + 2 + 1))


def test_replay_sync_hand_example():
    rounds = [{"server": 2.0, "drones": {"a": dict(fwd=1, air_fwd=1, air_back=1, bwd=1),
                                         "b": dict(fwd=3, air_fwd=0, air_back=0, bwd=1)}}] * 2
    assert replay_sync(rounds) == [5.0, 11.0]


def test_replay_async_hand_example():
    a = [dict(fwd=1, air_fwd=0, server=1, air_back=0, bwd=1)] * 2
    b = [dict(fwd=2, air_fwd=0, server=1, air_back=0, bwd=1)] * 2
    assert replay_async({"a": a, "b": b}, 4) == [(2, "a"), (3, "b"), (5, "a"), (7, "b")]


def test_stats():
    s = stats([1, 2, 3, 4, 5])
    assert (s["median"], s["q1"], s["q3"], s["iqr"], s["min"], s["max"]) == (3, 2, 4, 2, 1, 5)


# =============================================================================== gradient message to a drone
def test_gradient_message_reaches_drone_without_ack(cfg, monkeypatch):
    cfg["network"]["base_port"] = random.randint(41000, 59000)
    cfg["channel"]["loss_p0"] = cfg["channel"]["loss_p_edge"] = 0.1
    links = []
    orig = Node._connect
    monkeypatch.setattr(Node, "_connect", lambda self, n: (links.append((self.name, n)), orig(self, n))[1])
    got = {}
    known = [BS, "Drone_1", "Drone_2"]
    nodes = {BS: Node(BS, cfg, known), "Drone_2": Node("Drone_2", cfg, known),
             "Drone_1": Node("Drone_1", cfg, known, on_deliver=lambda h, ch, r: got.update(h=h, ch=ch) or {})}
    for n in nodes.values():
        n.start()
    try:
        g = np.random.default_rng(0).standard_normal((2, 197, 768)).astype(np.float32)
        data, dt, shape = P.tensor_to_bytes(g)
        h = P.make_header(7, BS, [BS, "Drone_2", "Drone_1"], 4, data, dt, shape, 1500, "b0", [120.0, 100.0])
        h.update(kind="grad", ack=False, version=5)
        nodes[BS].originate(h, data)
        for _ in range(200):
            if "h" in got:
                break
            __import__("time").sleep(0.05)
    finally:
        for n in nodes.values():
            n.stop()
    assert got["h"]["kind"] == "grad" and got["h"]["version"] == 5
    payload, missing = P.reassemble(got["ch"], got["h"])
    assert missing == [] and payload == data
    assert links == [(BS, "Drone_2"), ("Drone_2", "Drone_1")]                 # no ACK sent back
    assert nodes["Drone_1"].records[7]["role"] == "dest"
    assert nodes["Drone_2"].records[7]["retransmissions"] > 0


# =============================================================================== Phase 4 follow-up
def test_sync_per_batch_steps_equal_sequential_async_updates():
    batches = [(torch.randn(2, 2, 3), (torch.rand(2, 3) < 0.5).float(), 1, 0) for _ in range(3)]
    c1, n1 = _tiny_core(0.0, lr=0.5)
    c2, n2 = _tiny_core(0.0, lr=0.5)
    g1, i1 = c1.sync_update_per_batch(batches)
    g2 = [c2.async_update(x, y, cut, seen)[0] for x, y, cut, seen in batches]
    assert c1.version == 3 and [i["tau"] for i in i1] == [0, 1, 2]
    assert [i["version_after"] for i in i1] == [1, 2, 3]
    for a, b in zip(g1, g2):
        assert torch.allclose(a, b)
    for a, b in zip(n1.parameters(), n2.parameters()):
        assert torch.allclose(a, b)
    c3, _ = _tiny_core(1.0)
    with pytest.raises(ValueError):
        c3.sync_update_per_batch(batches)


def test_prevalence_baseline_ap_equals_positive_rate():
    rng = np.random.default_rng(0)
    y = (rng.random((200, 3)) < [0.1, 0.4, 0.7]).astype(int)
    s = np.tile([0.1, 0.4, 0.7], (200, 1))
    m = multilabel_metrics(y, s, 0.5)
    for c in range(3):
        assert m["ap"][c] == pytest.approx(y[:, c].mean())


def test_run_tags():
    from experiments.phase4_figures import tag_of
    assert tag_of("20261121_184503_sync") == "sync"
    assert tag_of("20261121_191739_async_g0") == "async_g0"
    assert tag_of("20261122_101010_sync240") == "sync240"


# =============================================================================== straggler scenario (item 3)
def test_straggler_sleep_is_modeled_air_delay_of_its_route(cfg):
    from experiments.run_training import straggler_spec
    from hasl.network.channel import air_delay_s
    prep = {"drones": [{"name": "Drone_1", "tier": "Weak", "hops": [150.0, 120.0]},
                       {"name": "Drone_2", "tier": "Medium", "hops": [100.0]}]}
    s = straggler_spec(cfg, prep)
    nbytes = 8 * 197 * 768 * 4
    bits = P.n_packets(nbytes, 1500) * 1500 * 8
    assert s["drone"] == "Drone_1" and s["payload_bytes"] == nbytes == 4_841_472
    want = air_delay_s(bits, 150.0, 6e6) + air_delay_s(bits, 120.0, 6e6)
    assert s["sleep_fwd_s"] == pytest.approx(want) == pytest.approx(s["sleep_back_s"])
    assert 12.0 < want < 14.0                                                   # 2 hops x ~6.5 s
    assert "emulated air delay" in s["label"]


def test_sync_straggler_replay_adds_sleep_only_to_the_straggler(cfg, tmp_path):
    import csv as _csv
    from experiments.run_training import TRAIN_COLUMNS, sync_straggler_replay
    rows = []
    for rd in range(2):
        for n, fwd in (("Drone_1", 1.0), ("Drone_2", 0.5)):
            r = {c: "" for c in TRAIN_COLUMNS}
            r.update(run_id="X_sync240", round=rd, drone=n, tier="Weak" if n == "Drone_1" else "Medium",
                     t_client_fwd_s_MEASURED=fwd, t_client_bwd_s_MEASURED=1.0, t_server_s_MEASURED=2.0,
                     t_smashed_transfer_s_MEASURED=0.1, t_grad_transfer_s_MEASURED=0.1,
                     air_delay_fwd_s_MODELED=5.0, air_delay_back_s_MODELED=5.0, tau_MEASURED=0,
                     wall_clock_s_MEASURED=8.4 * (rd + 1))
            rows.append(r)
    with open(tmp_path / "training_log.csv", "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=TRAIN_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    rep = sync_straggler_replay(cfg, str(tmp_path), "X_sync240", "Drone_1", 3.0, 3.0)
    # zero sleep: round = 1.0 + 0.1 + 2.0 = 3.1, next start 3.1 + 0.1 + 1.0 -> 4.2 + 1.1 + 2 = 7.3
    assert rep["calibration"] == pytest.approx(7.3)
    # sleep 3 s each way on Drone_1 only: 1+0.1+3 +2 = 6.1; then 6.1+3.1+1 = 10.2 +4.1 +2 = 16.3
    assert rep["clock"] == pytest.approx([6.1, 16.3])
    assert rep["modeled"] == pytest.approx([8.0, 8.0 + 6.0 + 6.0 + 2.0])
    assert rep["measured"] == pytest.approx(16.8)


def test_straggler_run_tag_is_not_a_main_comparison_tag():
    from experiments.phase4_figures import TAGS, tag_of
    assert tag_of("20261121_220000_async_g1_straggler") == "async_g1_straggler"
    assert "async_g1_straggler" not in TAGS
