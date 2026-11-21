"""
hasl/network/node.py

One network node (a drone or the Base Station) with its OWN sockets:
  * a TCP listener on port_of(name)  -> control frames, TCP data, ACKs
  * a UDP socket on the same port    -> UDP data packets

Multi-hop is real: a node only ever talks to the NEXT node of the route (data) or the PREVIOUS
node (ACK). Relays genuinely receive, count, store and then forward (store-and-forward per message).

Per hop, TCP transport (emulated recovery of modeled loss):
    sender --DATA_TCP{header}--> receiver ; sender writes all packets on the TCP stream
    receiver decides per packet whether the MODELED channel lost it (channel.py), discards lost ones
    receiver --NACK{missing}--> sender ; sender really re-sends them on the socket ; repeat
    receiver --OK--> sender
  (Loopback TCP itself never loses data; the NACK rounds emulate how TCP recovers losses, so
   retransmissions are real resends on the socket, triggered by MODELED loss.)
Per hop, UDP transport:
    sender --UDP_BEGIN{header}--> receiver --READY--> ; sender sends datagrams ; sender --UDP_END{sent}-->
    receiver waits for in-flight datagrams --DONE{stats}--> sender. Lost packets stay lost; the relay
    forwards only what it holds. Real loopback drops (buffer overflow) are counted separately.
ACK: the Base Station sends a JSON ACK (with its counters and the model output) back along the
REVERSE route, hop by hop, to the source.

Every count and timestamp here is MEASURED. Loss decisions and energy are MODELED.
"""

import socket
import sys
import threading
import time

from hasl.network import protocol as P
from hasl.network.channel import LossChannel
from hasl.swarm.energy import radio_rx_energy_j, radio_tx_energy_j

BS = "Base_Station"


def known_nodes(n_drones):
    return [BS] + [f"Drone_{i}" for i in range(1, n_drones + 1)]


def port_of(name, base_port):
    if name == BS:
        return base_port
    if name.startswith("Drone_"):
        return base_port + int(name.split("_")[1])
    raise ValueError(name)


def new_record(role, hop_index):
    return {
        "role": role, "hop_index": hop_index,
        "packets_rx": 0, "packets_dropped_modeled": 0, "packets_kept": 0, "packets_lost_real": 0,
        "packets_tx": 0, "retransmissions": 0, "nack_rounds": 0,
        "bytes_rx": 0, "bytes_tx": 0, "ctrl_bytes_rx": 0, "ctrl_bytes_tx": 0,
        "ack_bytes_rx": 0, "ack_bytes_tx": 0, "hop_bits_tx": 0,
        "t_rx_first": None, "t_rx_last": None, "t_rx_done": None, "t_tx_start": None, "t_tx_done": None,
        "dist_prev_m": None, "dist_next_m": None,
        "energy_compute_j": 0.0, "energy_tx_j": 0.0, "energy_rx_j": 0.0,
        "battery_start_pct": None, "battery_end_pct": None, "error": None,
    }


class _UdpBuffer:
    def __init__(self, header, hop_index, mask, rec):
        self.header, self.hop_index, self.mask, self.rec = header, hop_index, mask, rec
        self.chunks, self.arrivals, self.expected = {}, 0, None
        self.cond = threading.Condition()


class Node:
    def __init__(self, name, cfg, known_nodes, energy=None, on_deliver=None, log=print):
        """
        energy:     callable(name, joules, kind) -> (pct_before, pct_after), or None (Base Station)
        on_deliver: Base Station only: callable(header, chunks, record) -> dict of results for the ACK
        """
        self.name, self.cfg, self.known = name, cfg, set(known_nodes)
        n = cfg["network"]
        self.host, self.base_port, self.port = n["host"], n["base_port"], port_of(name, n["base_port"])
        self.transport, self.timeout = n["transport"], n["socket_timeout_s"]
        self.max_hdr, self.max_payload = n["max_header_bytes"], n["max_payload_bytes"]
        self.radio = cfg["radio"]
        self.channel = LossChannel(cfg)
        self.energy, self.on_deliver, self.log = energy, on_deliver, log
        self.records, self.acks, self.ack_events = {}, {}, {}
        self.udp_buffers, self.unexpected_datagrams = {}, 0
        self.lock = threading.Lock()
        self.running = False
        self.threads = []

    # ------------------------------------------------------------------ lifecycle
    def start(self):
        self.tcp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.tcp.bind((self.host, self.port))
        self.tcp.listen(64)
        self.tcp.settimeout(0.3)
        self.udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, self.cfg["network"]["udp_rcvbuf_bytes"])
        if sys.platform == "win32" and hasattr(socket, "SIO_UDP_CONNRESET"):
            self.udp.ioctl(socket.SIO_UDP_CONNRESET, False)    # ignore ICMP "port unreachable" errors
        self.udp.bind((self.host, self.port))
        self.udp.settimeout(0.3)
        self.running = True
        for target in (self._accept_loop, self._udp_loop):
            t = threading.Thread(target=target, name=f"{self.name}-{target.__name__}", daemon=True)
            t.start()
            self.threads.append(t)
        return self

    def stop(self):
        self.running = False
        for t in self.threads:
            t.join(timeout=2)
        self.tcp.close()
        self.udp.close()

    # ------------------------------------------------------------------ helpers
    def record(self, msg_id, role=None, hop_index=None):
        with self.lock:
            if msg_id not in self.records:
                self.records[msg_id] = new_record(role, hop_index)
            return self.records[msg_id]

    def spend(self, rec, joules, kind):
        """MODELED energy for this node (no-op for the Base Station)."""
        rec[f"energy_{kind}_j"] += joules
        if self.energy is None or joules <= 0:
            return
        before, after = self.energy(self.name, joules, kind)
        if rec["battery_start_pct"] is None:
            rec["battery_start_pct"] = before
        rec["battery_end_pct"] = after

    def _connect(self, name):
        return socket.create_connection((self.host, port_of(name, self.base_port)), timeout=self.timeout)

    def _role(self, h):
        if self.name == BS:
            return "bs"
        return "dest" if h["route"][-1] == self.name else "relay"

    def export_records(self):
        """JSON-serialisable copy of every per-message record of this node (MEASURED counters)."""
        with self.lock:
            return {str(k): dict(v) for k, v in self.records.items()}

    def _check_header(self, frame):
        h = P.validate_header(frame.get("header"), self.known, self.max_payload)
        hop = frame.get("hop_index")
        if not isinstance(hop, int) or hop < 1 or h["route"][hop] != self.name:
            raise P.ProtocolError("this node is not route[hop_index]")
        return h, hop

    # ------------------------------------------------------------------ server side
    def _accept_loop(self):
        while self.running:
            try:
                conn, _ = self.tcp.accept()
            except (socket.timeout, OSError):
                continue
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn):
        try:
            conn.settimeout(self.timeout)
            frame, nb = P.recv_frame(conn, self.max_hdr)
            kind = frame["type"]
            if kind == "DATA_TCP":
                h, hop, chunks, rec = self._receive_tcp(conn, frame, nb)
            elif kind == "UDP_BEGIN":
                h, hop, chunks, rec = self._receive_udp(conn, frame, nb)
            elif kind == "ACK":
                conn.close()
                self._on_ack(frame, nb)
                return
            else:
                raise P.ProtocolError(f"unexpected frame type {kind!r}")
            conn.close()
            self._after_receive(h, hop, chunks, rec)
        except Exception as e:            # never hide: log and keep the node alive
            self.log(f"[{self.name}] ERROR {type(e).__name__}: {e}")
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def _receive_tcp(self, conn, frame, nb):
        h, hop = self._check_header(frame)
        msg, total, psize = h["msg_id"], h["n_packets"], h["packet_size"]
        rec = self.record(msg, self._role(h), hop)
        rec["ctrl_bytes_rx"] += nb
        rec["dist_prev_m"] = d_prev = h["hop_distances_m"][hop - 1]
        expected, round_no, chunks = int(frame["count"]), 0, {}
        while True:
            mask = self.channel.drop_mask(msg, hop, round_no, total, d_prev)
            lost = []
            for _ in range(expected):
                raw = P.recv_exact(conn, P.PACKET_HEADER_BYTES)
                magic, m, seq, tot = P.PACKET_HEADER.unpack(raw)
                if magic != P.PACKET_MAGIC or m != msg or tot != total or seq >= total:
                    raise P.ProtocolError("bad data packet on TCP stream")
                chunk = P.recv_exact(conn, P.chunk_len(seq, h["payload_bytes"], psize))
                now = time.time()
                rec["t_rx_first"] = rec["t_rx_first"] or now
                rec["t_rx_last"] = now
                rec["packets_rx"] += 1
                rec["bytes_rx"] += P.PACKET_HEADER_BYTES + len(chunk)
                if mask[seq]:
                    rec["packets_dropped_modeled"] += 1
                    lost.append(int(seq))
                else:
                    chunks[seq] = chunk
            if not lost:
                rec["ctrl_bytes_tx"] += P.send_frame(conn, {"type": "OK"})
                break
            round_no += 1
            rec["nack_rounds"] = round_no
            if round_no > self.cfg["network"]["max_nack_rounds"]:
                raise RuntimeError(f"emulated TCP gave up after {round_no - 1} NACK rounds")
            rec["ctrl_bytes_tx"] += P.send_frame(conn, {"type": "NACK", "missing": lost})
            expected = len(lost)
        rec["packets_kept"] = len(chunks)
        rec["t_rx_done"] = time.time()
        return h, hop, chunks, rec

    def _receive_udp(self, conn, frame, nb):
        h, hop = self._check_header(frame)
        msg = h["msg_id"]
        rec = self.record(msg, self._role(h), hop)
        rec["ctrl_bytes_rx"] += nb
        rec["dist_prev_m"] = d_prev = h["hop_distances_m"][hop - 1]
        buf = _UdpBuffer(h, hop, self.channel.drop_mask(msg, hop, 0, h["n_packets"], d_prev), rec)
        with self.lock:
            self.udp_buffers[msg] = buf
        rec["ctrl_bytes_tx"] += P.send_frame(conn, {"type": "READY"})
        end, nb2 = P.recv_frame(conn, self.max_hdr)
        rec["ctrl_bytes_rx"] += nb2
        if end.get("type") != "UDP_END" or not isinstance(end.get("sent"), int):
            raise P.ProtocolError("expected UDP_END")
        with buf.cond:
            buf.expected = end["sent"]
            buf.cond.wait_for(lambda: buf.arrivals >= buf.expected, timeout=self.cfg["network"]["udp_end_wait_s"])
            with self.lock:
                self.udp_buffers.pop(msg, None)
            rec["packets_lost_real"] = buf.expected - buf.arrivals
            chunks = dict(buf.chunks)
        rec["packets_kept"] = len(chunks)
        rec["t_rx_done"] = time.time()
        rec["ctrl_bytes_tx"] += P.send_frame(conn, {
            "type": "DONE", "arrived": buf.arrivals, "kept": len(chunks),
            "dropped_modeled": rec["packets_dropped_modeled"], "lost_real": rec["packets_lost_real"]})
        return h, hop, chunks, rec

    def _udp_loop(self):
        psize = self.cfg["network"]["packet_size_bytes"]
        while self.running:
            try:
                data, _ = self.udp.recvfrom(65535)
            except (socket.timeout, ConnectionResetError, OSError):
                continue
            try:
                msg, seq, total, chunk = P.parse_packet(data, psize)
            except P.ProtocolError:
                self.unexpected_datagrams += 1
                continue
            with self.lock:
                buf = self.udp_buffers.get(msg)
            if buf is None or total != buf.header["n_packets"]:
                self.unexpected_datagrams += 1
                continue
            with buf.cond:
                rec, now = buf.rec, time.time()
                rec["t_rx_first"] = rec["t_rx_first"] or now
                rec["t_rx_last"] = now
                rec["packets_rx"] += 1
                rec["bytes_rx"] += len(data)
                if buf.mask[seq]:
                    rec["packets_dropped_modeled"] += 1
                else:
                    buf.chunks[seq] = chunk
                buf.arrivals += 1
                if buf.expected is not None and buf.arrivals >= buf.expected:
                    buf.cond.notify_all()

    def _after_receive(self, h, hop, chunks, rec):
        # MODELED energy of the receive phase: radio receives data + control, sends control replies back
        self.spend(rec, radio_rx_energy_j(8 * (rec["bytes_rx"] + rec["ctrl_bytes_rx"]), self.radio), "rx")
        self.spend(rec, radio_tx_energy_j(8 * rec["ctrl_bytes_tx"], rec["dist_prev_m"], self.radio), "tx")
        if self.name == h["route"][-1]:                       # final node: deliver, then ACK back (if wanted)
            results = self.on_deliver(h, chunks, rec)
            if h.get("ack", True):
                ack = {"type": "ACK", "msg_id": h["msg_id"], "route": h["route"],
                       "hop_distances_m": h["hop_distances_m"], "bs": {**rec, **(results or {})}}
                self._send_ack(ack, rec)
        else:                                                  # relay: store-and-forward
            self.send(h, hop, chunks, rec)

    # ------------------------------------------------------------------ client side
    def originate(self, header, payload):
        """Source: send a new message to route[1]. Returns the source record."""
        c = P.chunk_bytes(header["packet_size"])
        chunks = {s: payload[s * c:(s + 1) * c] for s in range(header["n_packets"])}
        rec = self.record(header["msg_id"], "source", 0)
        with self.lock:
            self.ack_events[header["msg_id"]] = threading.Event()
        self.send(header, 0, chunks, rec)
        return rec

    def wait_ack(self, msg_id, timeout):
        ev = self.ack_events[msg_id]
        if not ev.wait(timeout):
            raise TimeoutError(f"{self.name}: no ACK for message {msg_id} within {timeout} s")
        return self.acks[msg_id]

    def send(self, h, hop, chunks, rec):
        """Send the chunks this node holds to route[hop + 1] with the configured transport."""
        nxt, d = h["route"][hop + 1], h["hop_distances_m"][hop]
        rec["dist_next_m"] = d
        packets = {s: P.PACKET_HEADER.pack(P.PACKET_MAGIC, h["msg_id"], s, h["n_packets"]) + ch
                   for s, ch in sorted(chunks.items())}
        ctrl_before, ctrl_rx_before = rec["ctrl_bytes_tx"], rec["ctrl_bytes_rx"]
        with self._connect(nxt) as s:
            s.settimeout(self.timeout)
            if self.transport == "tcp":
                self._send_tcp(s, h, hop, packets, rec)
            elif self.transport == "udp":
                self._send_udp(s, h, hop, packets, rec, nxt)
            else:
                raise ValueError(self.transport)
        rec["t_tx_done"] = time.time()
        # bits put on THIS hop by this node (data incl. retransmissions + forward control frames)
        rec["hop_bits_tx"] = 8 * (rec["bytes_tx"] + rec["ctrl_bytes_tx"] - ctrl_before)
        self.spend(rec, radio_tx_energy_j(rec["hop_bits_tx"], d, self.radio), "tx")
        # control replies (READY / NACK / OK / DONE) received from the next hop during sending
        self.spend(rec, radio_rx_energy_j(8 * (rec["ctrl_bytes_rx"] - ctrl_rx_before), self.radio), "rx")

    def _send_tcp(self, s, h, hop, packets, rec):
        rec["ctrl_bytes_tx"] += P.send_frame(s, {"type": "DATA_TCP", "header": h, "hop_index": hop + 1,
                                                 "count": len(packets)}, self.max_hdr)
        rec["t_tx_start"] = time.time()
        for pkt in packets.values():
            s.sendall(pkt)
            rec["packets_tx"] += 1
            rec["bytes_tx"] += len(pkt)
        while True:
            reply, nb = P.recv_frame(s, self.max_hdr)
            rec["ctrl_bytes_rx"] += nb
            if reply["type"] == "OK":
                break
            if reply["type"] != "NACK" or not all(m in packets for m in reply.get("missing", [])):
                raise P.ProtocolError("bad NACK")
            for m in reply["missing"]:
                s.sendall(packets[m])
                rec["packets_tx"] += 1
                rec["retransmissions"] += 1
                rec["bytes_tx"] += len(packets[m])

    def _send_udp(self, s, h, hop, packets, rec, nxt):
        rec["ctrl_bytes_tx"] += P.send_frame(s, {"type": "UDP_BEGIN", "header": h, "hop_index": hop + 1}, self.max_hdr)
        ready, nb = P.recv_frame(s, self.max_hdr)
        rec["ctrl_bytes_rx"] += nb
        if ready["type"] != "READY":
            raise P.ProtocolError("expected READY")
        addr = (self.host, port_of(nxt, self.base_port))
        rec["t_tx_start"] = time.time()
        for pkt in packets.values():
            self.udp.sendto(pkt, addr)
            rec["packets_tx"] += 1
            rec["bytes_tx"] += len(pkt)
        rec["ctrl_bytes_tx"] += P.send_frame(s, {"type": "UDP_END", "sent": len(packets)})
        done, nb = P.recv_frame(s, self.max_hdr)
        rec["ctrl_bytes_rx"] += nb
        if done["type"] != "DONE":
            raise P.ProtocolError("expected DONE")

    # ------------------------------------------------------------------ ACK (reverse route)
    def _send_ack(self, ack, rec):
        route = ack["route"]
        i = route.index(self.name)
        prev, d = route[i - 1], ack["hop_distances_m"][i - 1]
        with self._connect(prev) as s:
            nb = P.send_frame(s, ack, self.max_hdr)
        rec["ack_bytes_tx"] += nb
        self.spend(rec, radio_tx_energy_j(8 * nb, d, self.radio), "tx")

    def _on_ack(self, ack, nb):
        if not isinstance(ack.get("msg_id"), int) or not isinstance(ack.get("route"), list) or self.name not in ack["route"]:
            raise P.ProtocolError("bad ACK")
        rec = self.record(ack["msg_id"])
        rec["ack_bytes_rx"] += nb
        self.spend(rec, radio_rx_energy_j(8 * nb, self.radio), "rx")
        if ack["route"][0] == self.name:
            self.acks[ack["msg_id"]] = ack
            self.ack_events[ack["msg_id"]].set()
        else:
            self._send_ack(ack, rec)
