"""Tests for the from-scratch baseline JPEG encoder (hasl/imaging/jpeg_codec.py)."""

import os

import cv2
import numpy as np
import pytest

from hasl.config import load_config
from hasl.imaging import jpeg_codec as J
from hasl.imaging import jpeg_tables as T


def _rgb(path):
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)


def _segments(jpeg):
    """Yield (marker, payload) for header segments up to SOS."""
    i = 2
    while i < len(jpeg):
        assert jpeg[i] == 0xFF
        marker = jpeg[i + 1]
        length = int.from_bytes(jpeg[i + 2:i + 4], "big")
        yield marker, jpeg[i + 4:i + 2 + length]
        if marker == 0xDA:
            return
        i += 2 + length


def _dqt_tables(jpeg):
    tables = {}
    for m, p in _segments(jpeg):
        if m == 0xDB:
            k = 0
            while k < len(p):
                tid = p[k] & 0x0F
                zz = np.frombuffer(p[k + 1:k + 65], np.uint8).astype(np.int32)
                nat = np.zeros(64, np.int32)
                nat[T.ZIGZAG] = zz
                tables[tid] = nat.reshape(8, 8)
                k += 65
    return tables


def _smooth_image(h, w):
    y, x = np.mgrid[0:h, 0:w]
    img = np.stack([128 + 100 * np.sin(x / 7.0), 128 + 100 * np.cos(y / 9.0), (x + y) % 256], axis=-1)
    return np.clip(img, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ tables
def test_zigzag_is_standard_permutation():
    assert sorted(T.ZIGZAG.tolist()) == list(range(64))
    assert T.ZIGZAG[:10].tolist() == [0, 1, 8, 16, 9, 2, 3, 10, 17, 24]
    assert T.ZIGZAG[-1] == 63


def test_standard_huffman_tables():
    assert len(T.AC_LUMA_VALS) == sum(T.AC_LUMA_BITS) == 162
    assert len(T.AC_CHROMA_VALS) == sum(T.AC_CHROMA_BITS) == 162
    dc = J.build_huffman_codes(T.DC_LUMA_BITS, T.DC_LUMA_VALS)
    ac = J.build_huffman_codes(T.AC_LUMA_BITS, T.AC_LUMA_VALS)
    assert dc[0] == (0b00, 2)                       # T.81 Table K.3
    assert ac[0x00] == (0b1010, 4)                  # EOB, Table K.5
    assert ac[0xF0] == (0b11111111001, 11)          # ZRL
    assert ac[0x01] == (0b00, 2)


def test_quality_scaling_at_50_is_the_standard_table():
    assert np.array_equal(J.scale_qtable(T.LUMA_QTABLE, 50), T.LUMA_QTABLE)


@pytest.mark.parametrize("q", [10, 50, 90])
def test_quant_tables_match_opencv(q):
    img = cv2.cvtColor(_smooth_image(32, 32), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    cv = _dqt_tables(buf.tobytes())
    assert np.array_equal(cv[0], J.scale_qtable(T.LUMA_QTABLE, q))
    assert np.array_equal(cv[1], J.scale_qtable(T.CHROMA_QTABLE, q))


# ------------------------------------------------------------------ DCT / quant / RLE
def test_dct_roundtrip_and_dc_value():
    rng = np.random.default_rng(0)
    x = rng.uniform(-128, 127, (5, 8, 8))
    assert np.allclose(J.idct2(J.dct2(x)), x)
    const = np.full((8, 8), 10.0)
    F = J.dct2(const)
    assert F[0, 0] == pytest.approx(80.0)           # DC = 8 * mean for this normalisation
    assert np.allclose(F.reshape(64)[1:], 0)


def test_quantise_rounds_half_away_from_zero():
    assert J.quantise(np.array([2.5, -2.5, 1.49, -1.51]), 1).tolist() == [3, -3, 1, -2]


@pytest.mark.parametrize("v,size,bits", [(0, 0, 0), (1, 1, 1), (-1, 1, 0), (5, 3, 0b101),
                                         (-3, 2, 0b00), (-5, 3, 0b010), (1023, 10, 1023)])
def test_magnitude_category_and_amplitude_bits(v, size, bits):
    assert J.magnitude_category(v) == size
    assert J.amplitude_bits(v, size) == bits


def test_vectorised_rle_equals_reference():
    rng = np.random.default_rng(1)
    blocks = np.zeros((40, 64), dtype=np.int32)
    for b in range(40):
        k = rng.integers(0, 8)
        pos = rng.choice(np.arange(1, 64), size=k, replace=False)
        blocks[b, pos] = rng.choice([-5, -1, 1, 2, 7], size=k)
        blocks[b, 0] = rng.integers(-50, 50)
    blocks[3, 1:] = 0
    blocks[3, 40] = 3                                # run of 38 -> two ZRLs
    blocks[5, 63] = -2                               # last coefficient non-zero -> no EOB
    comp = np.tile(np.array([0, 0, 0, 0, 1, 2]), 40 // 6 + 1)[:40]

    sym = J.stage_rle(blocks, comp)
    ref, prev = [], {0: 0, 1: 0, 2: 0}
    for b in range(40):
        ref += J.rle_block_reference(blocks[b], prev[comp[b]])
        prev[comp[b]] = int(blocks[b, 0])
    kinds = {0: "DC", 1: "AC", 2: "ZRL", 3: "EOB"}
    got = []
    for k, s, v, z in zip(sym["kind"], sym["symbol"], sym["value"], sym["size"]):
        kind = kinds[int(k)]
        run = 0 if kind == "DC" else (15 if kind == "ZRL" else int(s) >> 4)
        got.append((kind, run, int(z), int(v)))
    assert got == ref
    assert sym["counts"]["zrl"] >= 2


# ------------------------------------------------------------------ full encoder
@pytest.mark.parametrize("subsampling", ["4:2:0", "4:4:4"])
def test_encoded_file_decodes_in_opencv_odd_size(subsampling):
    img = _smooth_image(23, 37)                      # not a multiple of 8 or 16
    jpeg, st = J.encode_jpeg(img, 90, subsampling)
    dec = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert dec is not None and dec.shape == img.shape
    assert J.psnr(img, cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)) > 30
    sof = dict(_segments(jpeg))[0xC0]
    assert sof[6 + 1] == (0x22 if subsampling == "4:2:0" else 0x11)


def test_stats_are_self_consistent():
    img = _smooth_image(64, 80)
    jpeg, st = J.encode_jpeg(img, 50)
    assert st["jpeg_bytes"] == len(jpeg) == st["header_bytes"] + st["scan_bytes"]
    assert st["entropy_bits"] == st["huffman_code_bits"] + st["amplitude_bits"]
    assert st["scan_bytes"] == -(-st["entropy_bits"] // 8) + st["stuffed_bytes"]
    assert st["raw_bytes"] == 64 * 80 * 3
    assert st["ycbcr_samples"] == 64 * 80 + 2 * 32 * 40          # 4:2:0
    assert st["dc_symbols"] == st["dct_coefficients"] // 64
    assert set(st["times_s"]) == {"colour", "dct", "quant", "rle", "huffman", "bitstream"}


def test_byte_stuffing_in_scan():
    rng = np.random.default_rng(2)
    img = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)       # noisy -> many 0xFF bytes
    jpeg, st = J.encode_jpeg(img, 95)
    scan = jpeg[st["header_bytes"] - 2:-2]
    ff = [i for i in range(len(scan) - 1) if scan[i] == 0xFF]
    assert st["stuffed_bytes"] == len(ff) > 0
    assert all(scan[i + 1] == 0x00 for i in ff)
    assert cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR) is not None


def test_deterministic():
    img = _smooth_image(40, 40)
    assert J.encode_jpeg(img, 50)[0] == J.encode_jpeg(img, 50)[0]


_CFG = load_config()
_DOTA_TILE = os.path.join(_CFG["paths"]["train_images"], _CFG["compression"]["tile"])


@pytest.mark.skipif(not os.path.isfile(_DOTA_TILE), reason=f"DOTA tile not present: {_DOTA_TILE}")
def test_real_dota_tile_close_to_opencv(cfg):
    """Same settings as OpenCV (q50, 4:2:0, standard tables) -> size within 2 %, PSNR within 0.2 dB."""
    rgb = _rgb(os.path.join(cfg["paths"]["train_images"], cfg["compression"]["tile"]))
    jpeg, st = J.encode_jpeg(rgb, 50)
    ours = cv2.cvtColor(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    ok, cvb = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 50, cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
                            cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420, cv2.IMWRITE_JPEG_OPTIMIZE, 0])
    theirs = cv2.cvtColor(cv2.imdecode(cvb, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    assert abs(len(jpeg) - len(cvb)) / len(cvb) < 0.02
    assert abs(J.psnr(rgb, ours) - J.psnr(rgb, theirs)) < 0.2


def test_experiment_row_has_all_columns(tmp_cfg):
    from experiments.run_compression import CSV_COLUMNS, run_one
    tmp_cfg["compression"]["repeats"] = 1
    row, decoded = run_one("tiny", "synthetic test image", _smooth_image(48, 64), 1234, 50, tmp_cfg)
    assert list(row) == CSV_COLUMNS
    assert row["decoded_by_opencv_MEASURED"] is True
    assert row["raw_bytes_MEASURED"] == 48 * 64 * 3
