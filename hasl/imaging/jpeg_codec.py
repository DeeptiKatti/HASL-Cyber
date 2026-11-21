"""
hasl/imaging/jpeg_codec.py

A from-scratch BASELINE JPEG ENCODER in numpy, written so that every stage
can be timed and its output counted. The file it writes is a normal JPEG
(JFIF, SOF0, 8-bit, standard Huffman tables) that OpenCV can decode.

    RGB image (H x W x 3, uint8)                       raw size = W * H * 3 bytes
      1. colour   : RGB -> YCbCr, 4:2:0 chroma subsampling, edge padding, level shift (-128)
      2. dct      : split into 8x8 blocks, 2-D DCT-II on every block
      3. quant    : divide by the quality-scaled quantisation table, round   (the LOSSY step)
      4. rle      : zig-zag order, DC difference, run-length (run, size) symbols, ZRL, EOB
      5. huffman  : look up each symbol's code in the standard Huffman tables
      6. bitstream: pack codes + amplitude bits into bytes, byte-stuff 0xFF, add headers
                                                        -> .jpg bytes

Same structure as libjpeg (used by OpenCV) with optimisation off, so the
file sizes are directly comparable. Small differences come from libjpeg's
integer DCT and fixed-point colour conversion vs our floating point.

Reference: ITU-T T.81 (1992) "Digital compression and coding of
continuous-tone still images", sections A.3, F.1, Annex C and K.
"""

import time

import numpy as np

from hasl.imaging import jpeg_tables as T

SUBSAMPLING = {"4:2:0": (2, 2), "4:4:4": (1, 1)}   # luma sampling factors (H, V)


# =============================================================================== tables
def scale_qtable(base, quality):
    """libjpeg's quality scaling (jcparam.c): q<50 -> 5000/q %, else 200-2q %; clamp 1..255."""
    quality = int(min(max(quality, 1), 100))
    scale = 5000 // quality if quality < 50 else 200 - 2 * quality
    q = (base.astype(np.int64) * scale + 50) // 100
    return np.clip(q, 1, 255).astype(np.int32)


def build_huffman_codes(bits, vals):
    """Annex C: canonical Huffman codes from BITS/HUFFVAL. Returns {symbol: (code, length)}."""
    codes, code, k = {}, 0, 0
    for length in range(1, 17):
        for _ in range(bits[length - 1]):
            codes[vals[k]] = (code, length)
            code += 1
            k += 1
        code <<= 1
    return codes


def _lookup_arrays(codes):
    """Dense arrays code[symbol], length[symbol] (length 0 = symbol not in table)."""
    c = np.zeros(256, dtype=np.int64)
    n = np.zeros(256, dtype=np.int64)
    for sym, (code, length) in codes.items():
        c[sym], n[sym] = code, length
    return c, n


HUFF = {  # table id -> (BITS, HUFFVAL); id order: 0 DC luma, 1 AC luma, 2 DC chroma, 3 AC chroma
    0: (T.DC_LUMA_BITS, T.DC_LUMA_VALS),
    1: (T.AC_LUMA_BITS, T.AC_LUMA_VALS),
    2: (T.DC_CHROMA_BITS, T.DC_CHROMA_VALS),
    3: (T.AC_CHROMA_BITS, T.AC_CHROMA_VALS),
}
_HUFF_ARRAYS = {tid: _lookup_arrays(build_huffman_codes(*bv)) for tid, bv in HUFF.items()}


# =============================================================================== stage 1
def rgb_to_ycbcr(rgb):
    """JFIF colour conversion (float). Returns Y, Cb, Cr in 0..255 range."""
    rgb = rgb.astype(np.float64)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0
    return y, cb, cr


def stage_colour(rgb, subsampling="4:2:0"):
    """Pad to whole MCUs (edge replication), convert to YCbCr, subsample chroma, level-shift."""
    h, v = SUBSAMPLING[subsampling]
    mcu_h, mcu_w = 8 * v, 8 * h
    H, W = rgb.shape[:2]
    Hp, Wp = -(-H // mcu_h) * mcu_h, -(-W // mcu_w) * mcu_w
    padded = np.pad(rgb, ((0, Hp - H), (0, Wp - W), (0, 0)), mode="edge")
    y, cb, cr = rgb_to_ycbcr(padded)
    if (h, v) == (2, 2):   # 2x2 box average
        cb = cb.reshape(Hp // 2, 2, Wp // 2, 2).mean(axis=(1, 3))
        cr = cr.reshape(Hp // 2, 2, Wp // 2, 2).mean(axis=(1, 3))
    return [y - 128.0, cb - 128.0, cr - 128.0], (Hp, Wp)


# =============================================================================== stage 2
def dct_matrix():
    """8x8 orthonormal DCT-II matrix C, so that F = C @ f @ C.T equals the T.81 FDCT (A.3.3)."""
    k = np.arange(8)
    C = np.sqrt(2.0 / 8) * np.cos((2 * k[None, :] + 1) * k[:, None] * np.pi / 16)
    C[0, :] = np.sqrt(1.0 / 8)
    return C


_C = dct_matrix()


def to_blocks(plane):
    """(H, W) -> (H/8, W/8, 8, 8)"""
    H, W = plane.shape
    return plane.reshape(H // 8, 8, W // 8, 8).transpose(0, 2, 1, 3)


def dct2(blocks):
    """2-D DCT of every 8x8 block (vectorised): C @ B @ C.T"""
    return np.einsum("ij,...jk,lk->...il", _C, blocks, _C)


def idct2(coeffs):
    """Inverse 2-D DCT (used only for tests/figures; decoding is done by OpenCV)."""
    return np.einsum("ji,...jk,kl->...il", _C, coeffs, _C)


def stage_dct(planes):
    return [dct2(to_blocks(p)) for p in planes]


# =============================================================================== stage 3
def quantise(coeffs, qtable):
    """Round(F / Q) with round-half-away-from-zero (as libjpeg)."""
    x = coeffs / qtable
    return (np.sign(x) * np.floor(np.abs(x) + 0.5)).astype(np.int32)


def stage_quant(coeff_planes, qtables):
    return [quantise(c, qtables[0 if i == 0 else 1]) for i, c in enumerate(coeff_planes)]


# =============================================================================== stage 4
def mcu_order(q_planes, subsampling="4:2:0"):
    """
    Flatten blocks into the order they are written in the scan (interleaved MCUs).
    4:2:0 MCU = Y00 Y01 Y10 Y11 Cb Cr ; 4:4:4 MCU = Y Cb Cr.
    Returns (zigzag blocks [N, 64], component id [N]: 0=Y 1=Cb 2=Cr).
    """
    y, cb, cr = (p.reshape(p.shape[0], p.shape[1], 64)[..., T.ZIGZAG] for p in q_planes)
    if subsampling == "4:2:0":
        Hm, Wm = cb.shape[:2]
        y = y.reshape(Hm, 2, Wm, 2, 64).transpose(0, 2, 1, 3, 4).reshape(Hm * Wm, 4, 64)
        comps = [0, 0, 0, 0, 1, 2]
    else:
        Hm, Wm = y.shape[:2]
        y = y.reshape(Hm * Wm, 1, 64)
        comps = [0, 1, 2]
    allb = np.concatenate([y, cb.reshape(-1, 1, 64), cr.reshape(-1, 1, 64)], axis=1)
    n_mcu = allb.shape[0]
    return allb.reshape(-1, 64), np.tile(np.array(comps), n_mcu)


def magnitude_category(v):
    """SSSS = number of bits needed for |v| (0 for v == 0). Vectorised."""
    a = np.abs(np.asarray(v, dtype=np.int64))
    out = np.zeros_like(a)
    nz = a > 0
    out[nz] = np.floor(np.log2(a[nz])).astype(np.int64) + 1
    return out


def amplitude_bits(v, size):
    """T.81 F.1.2.1: positive v -> v ; negative v -> v + 2^size - 1 (one's complement)."""
    v = np.asarray(v, dtype=np.int64)
    return np.where(v >= 0, v, v + (np.int64(1) << size) - 1)


def rle_block_reference(zz, prev_dc):
    """Plain-Python RLE of ONE zig-zag block, for explanation and for testing the vectorised
    version. Returns list of (kind, run, size, value)."""
    out = []
    diff = int(zz[0]) - prev_dc
    out.append(("DC", 0, int(magnitude_category(diff)), diff))
    run = 0
    last_nz = max([i for i in range(1, 64) if zz[i] != 0], default=0)
    for i in range(1, last_nz + 1):
        if zz[i] == 0:
            run += 1
            continue
        while run > 15:
            out.append(("ZRL", 15, 0, 0))
            run -= 16
        out.append(("AC", run, int(magnitude_category(zz[i])), int(zz[i])))
        run = 0
    if last_nz < 63:
        out.append(("EOB", 0, 0, 0))
    return out


def stage_rle(zz_blocks, comp_ids):
    """
    Vectorised zig-zag/run-length symbol generation for all blocks.
    Returns dict of equal-length arrays, already in bitstream order:
        table (huffman table id), symbol (0..255), value (amplitude), size (amplitude bits),
    plus counts.
    """
    N = zz_blocks.shape[0]
    is_chroma = (comp_ids > 0).astype(np.int64)

    # --- DC: difference from the previous block of the SAME component
    dc = zz_blocks[:, 0].astype(np.int64)
    dc_diff = np.empty(N, dtype=np.int64)
    for c in (0, 1, 2):
        m = comp_ids == c
        d = dc[m]
        dc_diff[m] = np.diff(d, prepend=0)
    dc_size = magnitude_category(dc_diff)

    # --- AC: non-zero coefficients (positions 1..63)
    ac = zz_blocks[:, 1:]
    b_idx, pos0 = np.nonzero(ac)                     # row-major: sorted by block then position
    pos = pos0 + 1                                    # zig-zag position 1..63
    val = ac[b_idx, pos0].astype(np.int64)
    first_in_block = np.ones(len(b_idx), dtype=bool)
    first_in_block[1:] = b_idx[1:] != b_idx[:-1]
    prev_pos = np.where(first_in_block, 0, np.concatenate([[0], pos[:-1]]))
    run = pos - prev_pos - 1
    n_zrl = run // 16
    run_mod = run % 16
    ac_size = magnitude_category(val)

    # --- EOB for blocks whose last coefficient (pos 63) is zero
    has_eob = zz_blocks[:, 63] == 0

    # --- assemble items with a sort key so they come out in bitstream order
    #     key = block*1024 + position*8 + sub   (sub: ZRLs first, then the AC symbol)
    keys, table, symbol, value, size, kind = [], [], [], [], [], []

    blocks = np.arange(N)
    keys.append(blocks * 1024)                                     # DC at position 0
    table.append(2 * is_chroma)                                    # 0 DC luma / 2 DC chroma
    symbol.append(dc_size); value.append(dc_diff); size.append(dc_size)
    kind.append(np.zeros(N, dtype=np.int8))

    zrl_rep = np.repeat(np.arange(len(b_idx)), n_zrl)              # one entry per ZRL
    if len(zrl_rep):
        sub = np.arange(len(zrl_rep)) - np.repeat(np.cumsum(n_zrl) - n_zrl, n_zrl)
        keys.append(b_idx[zrl_rep] * 1024 + pos[zrl_rep] * 8 + sub)
        table.append(1 + 2 * is_chroma[b_idx[zrl_rep]])
        symbol.append(np.full(len(zrl_rep), 0xF0)); value.append(np.zeros(len(zrl_rep), dtype=np.int64))
        size.append(np.zeros(len(zrl_rep), dtype=np.int64)); kind.append(np.full(len(zrl_rep), 2, dtype=np.int8))

    keys.append(b_idx * 1024 + pos * 8 + 4)                        # AC symbol after its ZRLs (<=3)
    table.append(1 + 2 * is_chroma[b_idx])
    symbol.append(run_mod * 16 + ac_size); value.append(val); size.append(ac_size)
    kind.append(np.ones(len(b_idx), dtype=np.int8))

    eob_b = blocks[has_eob]
    keys.append(eob_b * 1024 + 64 * 8)                             # EOB after everything
    table.append(1 + 2 * is_chroma[eob_b])
    symbol.append(np.zeros(len(eob_b), dtype=np.int64)); value.append(np.zeros(len(eob_b), dtype=np.int64))
    size.append(np.zeros(len(eob_b), dtype=np.int64)); kind.append(np.full(len(eob_b), 3, dtype=np.int8))

    order = np.argsort(np.concatenate(keys), kind="stable")
    cat = lambda xs: np.concatenate(xs)[order]                     # noqa: E731
    return {
        "table": cat(table), "symbol": cat(symbol), "value": cat(value), "size": cat(size),
        "kind": cat(kind),
        "counts": {"dc": int(N), "ac": int(len(b_idx)), "zrl": int(n_zrl.sum()), "eob": int(has_eob.sum())},
    }


# =============================================================================== stage 5
def stage_huffman(sym):
    """Look up (code, length) for every symbol; return bit fields ready for packing."""
    codes = np.zeros(len(sym["symbol"]), dtype=np.int64)
    lengths = np.zeros(len(sym["symbol"]), dtype=np.int64)
    for tid, (c_arr, n_arr) in _HUFF_ARRAYS.items():
        m = sym["table"] == tid
        codes[m] = c_arr[sym["symbol"][m]]
        lengths[m] = n_arr[sym["symbol"][m]]
    if np.any(lengths == 0):
        raise ValueError("symbol not present in standard Huffman table")
    amp = amplitude_bits(sym["value"], sym["size"])
    field = (codes << sym["size"]) | amp            # Huffman code followed by amplitude bits
    field_len = lengths + sym["size"]
    return {
        "field": field, "field_len": field_len,
        "huffman_code_bits": int(lengths.sum()), "amplitude_bits": int(sym["size"].sum()),
    }


# =============================================================================== stage 6
def pack_bits(field, field_len):
    """Concatenate variable-length bit fields MSB-first, pad with 1-bits, byte-stuff 0xFF -> 0xFF 0x00.
    Returns (scan_bytes, entropy_bits, stuffed_bytes)."""
    total = int(field_len.sum())
    starts = np.cumsum(field_len) - field_len
    owner = np.repeat(np.arange(len(field)), field_len)
    offset = np.arange(total) - starts[owner]
    shift = field_len[owner] - 1 - offset
    bits = ((field[owner] >> shift) & 1).astype(np.uint8)
    pad = (-total) % 8
    bits = np.concatenate([bits, np.ones(pad, dtype=np.uint8)])
    data = np.packbits(bits)
    ff = np.nonzero(data == 0xFF)[0]
    data = np.insert(data, ff + 1, 0)               # byte stuffing
    return data.tobytes(), total, int(len(ff))


def _segment(marker, payload):
    return bytes([0xFF, marker]) + (len(payload) + 2).to_bytes(2, "big") + payload


def build_headers(width, height, qtables, subsampling="4:2:0"):
    h, v = SUBSAMPLING[subsampling]
    soi = b"\xFF\xD8"
    app0 = _segment(0xE0, b"JFIF\x00" + bytes([1, 1, 0, 0, 1, 0, 1, 0, 0]))
    dqt = _segment(0xDB, b"".join(bytes([i]) + bytes(qt.reshape(64)[T.ZIGZAG].astype(np.uint8))
                                  for i, qt in enumerate(qtables)))
    sof0 = _segment(0xC0, bytes([8]) + height.to_bytes(2, "big") + width.to_bytes(2, "big") + bytes([3])
                    + bytes([1, (h << 4) | v, 0, 2, 0x11, 1, 3, 0x11, 1]))
    dht_payload = b""
    for tc_th, tid in ((0x00, 0), (0x10, 1), (0x01, 2), (0x11, 3)):
        bits, vals = HUFF[tid]
        dht_payload += bytes([tc_th]) + bytes(bits) + bytes(vals)
    dht = _segment(0xC4, dht_payload)
    sos = _segment(0xDA, bytes([3, 1, 0x00, 2, 0x11, 3, 0x11, 0, 63, 0]))
    return soi + app0 + dqt + sof0 + dht + sos


# =============================================================================== driver
def encode_jpeg(rgb, quality=50, subsampling="4:2:0", keep_intermediates=False):
    """
    Encode an RGB uint8 image. Returns (jpeg_bytes, stats).
    stats: per-stage times (s, MEASURED with perf_counter) and per-stage outputs (MEASURED counts).
    """
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("expected H x W x 3 uint8 RGB image")
    H, W = rgb.shape[:2]
    qtables = [scale_qtable(T.LUMA_QTABLE, quality), scale_qtable(T.CHROMA_QTABLE, quality)]
    t = {}

    t0 = time.perf_counter()
    planes, (Hp, Wp) = stage_colour(rgb, subsampling)
    t["colour"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    coeffs = stage_dct(planes)
    t["dct"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    q = stage_quant(coeffs, qtables)
    t["quant"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    zz, comp_ids = mcu_order(q, subsampling)
    sym = stage_rle(zz, comp_ids)
    t["rle"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    huff = stage_huffman(sym)
    t["huffman"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    scan, entropy_bits, stuffed = pack_bits(huff["field"], huff["field_len"])
    header = build_headers(W, H, qtables, subsampling)
    jpeg = header + scan + b"\xFF\xD9"
    t["bitstream"] = time.perf_counter() - t0

    n_coeff = int(sum(c.size for c in coeffs))
    nonzero = int(sum(np.count_nonzero(x) for x in q))
    stats = {
        "width": W, "height": H, "padded_width": Wp, "padded_height": Hp,
        "quality": quality, "subsampling": subsampling,
        "raw_bytes": W * H * 3,
        "ycbcr_samples": int(sum(p.size for p in planes)),
        "dct_coefficients": n_coeff,
        "dct_nonzero": int(sum(np.count_nonzero(np.abs(c) > 1e-9) for c in coeffs)),
        "nonzero_after_quant": nonzero,
        "zero_fraction_after_quant": 1.0 - nonzero / n_coeff,
        "dc_symbols": sym["counts"]["dc"], "ac_symbols": sym["counts"]["ac"],
        "zrl_symbols": sym["counts"]["zrl"], "eob_symbols": sym["counts"]["eob"],
        "huffman_code_bits": huff["huffman_code_bits"], "amplitude_bits": huff["amplitude_bits"],
        "entropy_bits": entropy_bits, "stuffed_bytes": stuffed,
        "header_bytes": len(header) + 2,             # + EOI marker
        "scan_bytes": len(scan),
        "jpeg_bytes": len(jpeg),
        "times_s": t, "total_s": sum(t.values()),
    }
    if keep_intermediates:
        stats["intermediates"] = {"planes": planes, "coeffs": coeffs, "quantised": q, "qtables": qtables}
    return jpeg, stats


def psnr(a, b):
    """PSNR in dB between two uint8 images of equal shape."""
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)
