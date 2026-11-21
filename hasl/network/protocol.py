"""
hasl/network/protocol.py

Safe wire format for HASL (no pickle anywhere).

A smashed-data MESSAGE has two parts:
  1. a JSON HEADER (who, route, tensor dtype/shape, size, sha256, ...)
     -> sent inside a CONTROL FRAME on a TCP connection:  4-byte big-endian length + UTF-8 JSON
  2. the RAW TENSOR BYTES (numpy .tobytes(), little-endian)
     -> split into DATA PACKETS of `packet_size` bytes INCLUDING a 14-byte packet header:
            magic b"HP" (2 B) | message id (uint32) | sequence number (uint32) | total packets (uint32)
        followed by up to packet_size - 14 tensor bytes.
     The same packets are written to a TCP stream or sent as UDP datagrams.

Why JSON + raw bytes instead of pickle: unpickling data from the network can execute arbitrary
code; JSON and raw numbers cannot. Every header is validated before use (allowed dtypes, size
limits, shape x itemsize == payload size, known node names).
"""

import hashlib
import json
import math
import struct

import numpy as np

PACKET_HEADER = struct.Struct(">2sIII")
PACKET_MAGIC = b"HP"
PACKET_HEADER_BYTES = PACKET_HEADER.size          # 14
FRAME_LEN = struct.Struct(">I")
ALLOWED_DTYPES = {"float32": np.float32, "float16": np.float16,
                  "int8": np.int8,          # Phase 5: int8-quantised smashed data (+ q_scale in header)
                  "uint8": np.uint8}        # Phase 5 baselines: raw image / JPEG bytes


class ProtocolError(ValueError):
    """Raised for any malformed or unsafe frame/packet/header."""


# ============================================================================ control frames (JSON)
def encode_frame(obj, max_bytes=65536):
    data = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    if len(data) > max_bytes:
        raise ProtocolError(f"control frame too large: {len(data)} B")
    return FRAME_LEN.pack(len(data)) + data


def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError(f"connection closed after {len(buf)} of {n} bytes")
        buf.extend(chunk)
    return bytes(buf)


def send_frame(sock, obj, max_bytes=65536):
    """Send a JSON control frame. Returns the number of bytes written."""
    data = encode_frame(obj, max_bytes)
    sock.sendall(data)
    return len(data)


def recv_frame(sock, max_bytes=65536):
    """Receive a JSON control frame. Returns (dict, bytes_read)."""
    (n,) = FRAME_LEN.unpack(recv_exact(sock, FRAME_LEN.size))
    if n > max_bytes:
        raise ProtocolError(f"control frame too large: {n} B")
    try:
        obj = json.loads(recv_exact(sock, n).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ProtocolError(f"bad JSON frame: {e}") from None
    if not isinstance(obj, dict) or not isinstance(obj.get("type"), str):
        raise ProtocolError("control frame must be a JSON object with a 'type'")
    return obj, FRAME_LEN.size + n


# ============================================================================ tensors and headers
def tensor_to_bytes(arr):
    """numpy array -> (raw little-endian bytes, dtype name, shape list)."""
    name = str(arr.dtype)
    if name not in ALLOWED_DTYPES:
        raise ProtocolError(f"dtype {name} not allowed")
    arr = np.ascontiguousarray(arr, dtype=np.dtype(ALLOWED_DTYPES[name]).newbyteorder("<"))
    return arr.tobytes(), name, list(arr.shape)


def bytes_to_tensor(data, dtype, shape):
    if dtype not in ALLOWED_DTYPES:
        raise ProtocolError(f"dtype {dtype} not allowed")
    dt = np.dtype(ALLOWED_DTYPES[dtype]).newbyteorder("<")
    if len(data) != int(np.prod(shape)) * dt.itemsize:
        raise ProtocolError("payload size does not match shape")
    return np.frombuffer(data, dtype=dt).reshape(shape).astype(ALLOWED_DTYPES[dtype])


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def n_packets(payload_bytes, packet_size):
    return math.ceil(payload_bytes / (packet_size - PACKET_HEADER_BYTES))


def make_header(msg_id, source, route, cut, payload, dtype, shape, packet_size, image_id, hop_distances_m):
    return {
        "msg_id": int(msg_id), "source": source, "route": list(route), "cut": int(cut),
        "dtype": dtype, "shape": list(shape), "payload_bytes": len(payload),
        "packet_size": int(packet_size), "n_packets": n_packets(len(payload), packet_size),
        "sha256": sha256(payload), "image_id": image_id,
        "hop_distances_m": [float(d) for d in hop_distances_m],
    }


def validate_header(h, known_nodes, max_payload_bytes):
    """Raise ProtocolError unless the header is well-formed and safe."""
    need = {"msg_id": int, "source": str, "route": list, "cut": int, "dtype": str, "shape": list,
            "payload_bytes": int, "packet_size": int, "n_packets": int, "sha256": str,
            "hop_distances_m": list}
    for k, t in need.items():
        if not isinstance(h.get(k), t):
            raise ProtocolError(f"header field {k!r} missing or not {t.__name__}")
    if h["dtype"] not in ALLOWED_DTYPES:
        raise ProtocolError(f"dtype {h['dtype']!r} not allowed")
    if not all(isinstance(s, int) and s > 0 for s in h["shape"]):
        raise ProtocolError("bad shape")
    itemsize = np.dtype(ALLOWED_DTYPES[h["dtype"]]).itemsize
    if int(np.prod(h["shape"])) * itemsize != h["payload_bytes"]:
        raise ProtocolError("shape x itemsize != payload_bytes")
    if not 0 < h["payload_bytes"] <= max_payload_bytes:
        raise ProtocolError("payload size out of range")
    if not PACKET_HEADER_BYTES < h["packet_size"] <= 65507:
        raise ProtocolError("packet size out of range")
    if h["n_packets"] != n_packets(h["payload_bytes"], h["packet_size"]):
        raise ProtocolError("n_packets inconsistent")
    r = h["route"]
    if len(r) < 2 or r[0] != h["source"] or len(set(r)) != len(r) or any(n not in known_nodes for n in r):
        raise ProtocolError("bad route")
    if len(h["hop_distances_m"]) != len(r) - 1:
        raise ProtocolError("hop_distances_m length != number of hops")
    return h


# ============================================================================ data packets
def chunk_bytes(packet_size):
    return packet_size - PACKET_HEADER_BYTES


def chunk_len(seq, payload_bytes, packet_size):
    c = chunk_bytes(packet_size)
    return min(c, payload_bytes - seq * c)


def make_packets(msg_id, payload, packet_size):
    """Split payload into {seq: packet_bytes}; every packet <= packet_size bytes incl. header."""
    c = chunk_bytes(packet_size)
    total = n_packets(len(payload), packet_size)
    return {s: PACKET_HEADER.pack(PACKET_MAGIC, msg_id, s, total) + payload[s * c:(s + 1) * c] for s in range(total)}


def parse_packet(pkt, packet_size):
    """-> (msg_id, seq, total, chunk). Raises ProtocolError if malformed."""
    if not PACKET_HEADER_BYTES < len(pkt) <= packet_size:
        raise ProtocolError(f"bad packet length {len(pkt)}")
    magic, msg_id, seq, total = PACKET_HEADER.unpack_from(pkt)
    if magic != PACKET_MAGIC or seq >= total:
        raise ProtocolError("bad packet header")
    return msg_id, seq, total, pkt[PACKET_HEADER_BYTES:]


def reassemble(chunks, header):
    """Rebuild the payload from {seq: chunk}. Missing packets are filled with zero bytes.
    Returns (payload_bytes, missing_seq_list)."""
    c = chunk_bytes(header["packet_size"])
    buf = bytearray(header["payload_bytes"])
    missing = []
    for s in range(header["n_packets"]):
        if s in chunks:
            buf[s * c:s * c + len(chunks[s])] = chunks[s]
        else:
            missing.append(s)
    return bytes(buf), missing
