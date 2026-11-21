"""Phase 3 network tests: protocol safety, modeled channel, real hop-by-hop forwarding over TCP and UDP,
packet counting, emulated TCP recovery, energy accounting and persisted swarm state."""

import math
import os
import random
import socket

import numpy as np
import pytest

from hasl.network import protocol as P
from hasl.network.channel import LossChannel, air_delay_s, loss_probability
from hasl.network.node import BS, Node
from hasl.swarm.drone import Drone
from hasl.swarm.energy import radio_rx_energy_j, radio_tx_energy_j
from hasl.swarm.state import SwarmState


# =============================================================================== protocol
def test_no_pickle_in_network_code():
    """No module in hasl/network imports or calls pickle (docstrings may mention it)."""
    import re

    import hasl.network as pkg
    folder = os.path.dirname(pkg.__file__)
    use = re.compile(r"^\s*(import\s+(c?pickle|marshal|shelve)|from\s+(c?pickle|marshal|shelve)\s+import)|\bpickle\.\w+\(",
                     re.MULTILINE)
    for f in os.listdir(folder):
        if f.endswith(".py"):
            assert not use.search(open(os.path.join(folder, f), encoding="utf-8").read()), f


def test_packet_counts_for_vit_smashed_data():
    arr = np.zeros((1, 197, 768), dtype=np.float32)
    data, dt, shape = P.tensor_to_bytes(arr)
    assert len(data) == 605_184 and dt == "float32" and shape == [1, 197, 768]
    assert P.chunk_bytes(1500) == 1486
    assert P.n_packets(len(data), 1500) == 408                  # ceil(605184 / 1486)
    pk = P.make_packets(7, data, 1500)
    assert len(pk) == 408 and max(len(p) for p in pk.values()) == 1500
    assert sum(len(p) for p in pk.values()) == len(data) + 14 * 408
    data16, _, _ = P.tensor_to_bytes(arr.astype(np.float16))
    assert len(data16) == 302_592


def test_frame_roundtrip_and_rejections():
    a, b = socket.socketpair()
    try:
        n = P.send_frame(a, {"type": "X", "v": [1, 2]})
        obj, m = P.recv_frame(b)
        assert obj == {"type": "X", "v": [1, 2]} and n == m
        a.sendall(P.FRAME_LEN.pack(5) + b"[1,2]")                 # JSON but not an object
        with pytest.raises(P.ProtocolError):
            P.recv_frame(b)
        a.sendall(P.FRAME_LEN.pack(10 ** 7))                     # too large
        with pytest.raises(P.ProtocolError):
            P.recv_frame(b, max_bytes=65536)
    finally:
        a.close()
        b.close()


def test_packet_parse_and_reassemble_with_zero_fill():
    rng = np.random.default_rng(0)
    data = rng.random((1, 10, 30)).astype(np.float32).tobytes()
    h = P.make_header(1, "Drone_1", ["Drone_1", BS], 2, data, "float32", [1, 10, 30], 200, "x", [100.0])
    pk = P.make_packets(1, data, 200)
    chunks = {}
    for s, p in pk.items():
        msg, seq, tot, ch = P.parse_packet(p, 200)
        assert (msg, seq, tot) == (1, s, h["n_packets"])
        chunks[seq] = ch
    full, missing = P.reassemble(chunks, h)
    assert full == data and missing == []
    del chunks[2]
    part, missing = P.reassemble(chunks, h)
    assert missing == [2] and part[2 * 186:3 * 186] == bytes(186) and part[:372] == data[:372]
    with pytest.raises(P.ProtocolError):
        P.parse_packet(b"XX" + pk[0][2:], 200)


def test_header_validation():
    data = np.zeros((1, 4), np.float32).tobytes()
    nodes = {"Drone_1", "Drone_2", BS}
    good = P.make_header(3, "Drone_1", ["Drone_1", "Drone_2", BS], 2, data, "float32", [1, 4], 1500, "i", [1.0, 2.0])
    assert P.validate_header(dict(good), nodes, 10 ** 6)
    bad_cases = [dict(good, dtype="object"), dict(good, shape=[1, 5]), dict(good, route=["Drone_1", "Evil", BS]),
                 dict(good, route=["Drone_2", "Drone_1", BS]), dict(good, hop_distances_m=[1.0]),
                 dict(good, n_packets=99), {k: v for k, v in good.items() if k != "sha256"}]
    for h in bad_cases:
        with pytest.raises(P.ProtocolError):
            P.validate_header(h, nodes, 10 ** 6)


# =============================================================================== channel
def test_loss_model(cfg):
    R = cfg["radio"]["comm_range_m"]
    assert loss_probability(0, cfg) == pytest.approx(0.01)
    assert loss_probability(R, cfg) == pytest.approx(0.10)
    assert loss_probability(R / 2, cfg) == pytest.approx(0.01 + 0.09 * 0.25)
    ch = LossChannel(cfg)
    m1, m2 = ch.drop_mask(5, 1, 0, 50_000, R), ch.drop_mask(5, 1, 0, 50_000, R)
    assert np.array_equal(m1, m2)                                       # deterministic
    assert abs(m1.mean() - 0.10) < 0.01                                 # empirical rate ~ p
    assert not np.array_equal(m1, ch.drop_mask(5, 2, 0, 50_000, R))      # different hop -> different draws
    assert air_delay_s(6e6, 300, 6e6) == pytest.approx(1.0 + 1e-6)


# =============================================================================== live network
LINE = {"Drone_1": (450, 0), "Drone_2": (300, 0), "Drone_3": (150, 0)}     # BS at (0, 0)
ROUTE = ["Drone_1", "Drone_2", "Drone_3", BS]


def _net(cfg, transport, p0, p_edge, payload_shape=(1, 197, 768), dtype=np.float32):
    cfg["network"]["transport"] = transport
    cfg["network"]["base_port"] = random.randint(41000, 59000)
    cfg["channel"]["loss_p0"], cfg["channel"]["loss_p_edge"] = p0, p_edge
    drones = {n: Drone(n, "Weak", pos, 39_960.0, 80.0) for n, pos in LINE.items()}
    state = SwarmState(drones)
    delivered = {}

    def deliver(h, chunks, rec):
        payload, missing = P.reassemble(chunks, h)
        delivered[h["msg_id"]] = (payload, missing)
        return {"sha256_ok": P.sha256(payload) == h["sha256"], "missing_packets": len(missing)}

    known = list(LINE) + [BS]
    errors = []
    nodes = {n: Node(n, cfg, known, energy=state.consume, log=errors.append) for n in LINE}
    nodes[BS] = Node(BS, cfg, known, energy=None, on_deliver=deliver, log=errors.append)
    for n in nodes.values():
        n.start()
    rng = np.random.default_rng(1)
    data, dname, shape = P.tensor_to_bytes(rng.standard_normal(payload_shape).astype(dtype))
    hops = [150.0, 150.0, 150.0]
    h = P.make_header(1, "Drone_1", ROUTE, 2, data, dname, shape, cfg["network"]["packet_size_bytes"], "img", hops)
    return nodes, state, delivered, data, h, errors


def _run(nodes, h, data):
    try:
        nodes["Drone_1"].originate(h, data)
        ack = nodes["Drone_1"].wait_ack(1, 60)
    finally:
        for n in nodes.values():
            n.stop()
    return ack


def test_tcp_multihop_bit_exact_with_emulated_retransmissions(cfg, monkeypatch):
    links = []
    orig = Node._connect

    def spy(self, name):
        links.append((self.name, name))
        return orig(self, name)

    monkeypatch.setattr(Node, "_connect", spy)
    nodes, state, delivered, data, h, errors = _net(cfg, "tcp", 0.2, 0.2)     # heavy loss -> many NACKs
    ack = _run(nodes, h, data)
    assert not errors, errors
    assert ack["bs"]["sha256_ok"] and delivered[1][0] == data and delivered[1][1] == []
    # every node talked ONLY to its route neighbours: forward data, then the ACK on the reverse route
    assert links == [("Drone_1", "Drone_2"), ("Drone_2", "Drone_3"), ("Drone_3", BS),
                     (BS, "Drone_3"), ("Drone_3", "Drone_2"), ("Drone_2", "Drone_1")]
    recs = [nodes[n].records[1] for n in ROUTE]
    for snd, rcv in zip(recs[:-1], recs[1:]):
        assert rcv["packets_rx"] == snd["packets_tx"]                       # nothing vanishes on loopback TCP
        assert snd["packets_tx"] == h["n_packets"] + snd["retransmissions"]
        assert snd["retransmissions"] == rcv["packets_dropped_modeled"] > 0  # each modeled loss is re-sent
        assert rcv["packets_kept"] == h["n_packets"]


def test_udp_lossless_equals_tcp_and_lossy_counts_add_up(cfg):
    nodes, state, delivered, data, h, errors = _net(cfg, "udp", 0.0, 0.0)
    ack = _run(nodes, h, data)
    assert not errors and ack["bs"]["sha256_ok"] and delivered[1][0] == data

    nodes, state, delivered, data, h, errors = _net(cfg, "udp", 0.1, 0.1)
    ack = _run(nodes, h, data)
    assert not errors, errors
    recs = [nodes[n].records[1] for n in ROUTE]
    for snd, rcv in zip(recs[:-1], recs[1:]):
        assert snd["retransmissions"] == 0
        assert rcv["packets_rx"] + rcv["packets_lost_real"] == snd["packets_tx"]       # store-and-forward
        assert rcv["packets_kept"] == rcv["packets_rx"] - rcv["packets_dropped_modeled"]
    assert recs[1]["packets_tx"] == recs[1]["packets_kept"]                # a relay forwards only what it holds
    assert ack["bs"]["missing_packets"] == h["n_packets"] - recs[-1]["packets_kept"] > 0
    assert not ack["bs"]["sha256_ok"]


def test_energy_and_battery_accounting_match_first_order_model(cfg, tmp_path):
    nodes, state, delivered, data, h, errors = _net(cfg, "tcp", 0.0, 0.0, payload_shape=(1, 50, 64))
    _run(nodes, h, data)
    r = cfg["radio"]
    src, relay = nodes["Drone_1"].records[1], nodes["Drone_2"].records[1]
    assert src["energy_tx_j"] == pytest.approx(radio_tx_energy_j(src["hop_bits_tx"], 150.0, r)
                                               + radio_tx_energy_j(0, 150.0, r))
    assert src["hop_bits_tx"] == 8 * (src["bytes_tx"] + src["ctrl_bytes_tx"])
    assert src["energy_rx_j"] == pytest.approx(radio_rx_energy_j(8 * (src["ctrl_bytes_rx"] + src["ack_bytes_rx"]), r))
    expected_relay_rx = radio_rx_energy_j(8 * (relay["bytes_rx"] + relay["ctrl_bytes_rx"] + relay["ack_bytes_rx"]), r)
    assert relay["energy_rx_j"] == pytest.approx(expected_relay_rx)
    # the shared state lost exactly what the records say, and battery % follows from it
    for name in LINE:
        rec = nodes[name].records[1]
        used = rec["energy_tx_j"] + rec["energy_rx_j"] + rec["energy_compute_j"]
        assert state.drones[name].energy_used_j == pytest.approx(used)
        assert rec["battery_end_pct"] == pytest.approx(80.0 - 100 * used / 39_960.0)
    # persisted and reloaded
    p = str(tmp_path / "state.json")
    state.save(p)
    for name in LINE:
        state.drones[name].tier = "Weak"
    again = SwarmState.load(p, cfg)
    for name in LINE:
        assert again.drones[name].battery_pct == pytest.approx(state.drones[name].battery_pct)


def test_node_rejects_malformed_frames_and_keeps_working(cfg):
    nodes, state, delivered, data, h, errors = _net(cfg, "tcp", 0.0, 0.0, payload_shape=(1, 8, 8))
    port = nodes["Drone_2"].port
    with socket.create_connection(("127.0.0.1", port)) as s:              # unknown type
        P.send_frame(s, {"type": "EXEC", "cmd": "rm -rf"})
    with socket.create_connection(("127.0.0.1", port)) as s:              # header lies about size
        bad = dict(h, payload_bytes=h["payload_bytes"] + 4)
        P.send_frame(s, {"type": "DATA_TCP", "header": bad, "hop_index": 1, "count": 1})
    ack = _run(nodes, h, data)
    assert ack["bs"]["sha256_ok"]
    assert len(errors) == 2 and all("ERROR" in e for e in errors)


def test_float16_payload_roundtrip(cfg):
    nodes, state, delivered, data, h, errors = _net(cfg, "tcp", 0.0, 0.0, dtype=np.float16)
    ack = _run(nodes, h, data)
    assert h["payload_bytes"] == 302_592 and h["n_packets"] == math.ceil(302_592 / 1486)
    assert ack["bs"]["sha256_ok"]
