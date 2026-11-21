"""
experiments/run_compression.py   (Phase 1: JPEG internals, MEASURED)

Encodes three images with our numpy baseline JPEG encoder (hasl/imaging/jpeg_codec.py),
times every stage, counts every stage's output, verifies the file by decoding it with
OpenCV, and compares size and PSNR with OpenCV's own JPEG encoder at the same settings
(quality, 4:2:0, standard Huffman tables).

Images (all start from LOSSLESS PNG pixels, never from a JPEG):
  frame_720x480   DOTA tile centre-cropped to 3:2 and resized to 720x480 (INTER_AREA)
                  -> a synthetic "video-frame-sized" image, NOT a real camera frame
  dota_tile_1024  the original 1024x1024 DOTA PNG tile
  stitched_map    OpenCV-stitched map of 4 overlapping DOTA PNG tiles, saved as PNG

"Before" size = raw pixels W x H x 3 bytes. PNG file size is reported alongside.

Outputs:
  outputs/logs/compression_results.csv
  outputs/figures/jpeg_block_example.png
  outputs/figures/jpeg_original_vs_compressed.png
  outputs/compression/*.png (inputs), *_ours_q*.jpg, *_opencv_q*.jpg

Run:  python -m experiments.run_compression
"""

import csv
import os
import statistics
import sys
import time

import cv2
import numpy as np

from hasl.config import ensure_output_dirs, load_config
from hasl.imaging import jpeg_codec as J
from hasl.imaging.jpeg_tables import ZIGZAG
from hasl.imaging.stitching import stitch_images
from hasl.viz.plots import plot_jpeg_block_example, plot_jpeg_comparison

STAGES = ["colour", "dct", "quant", "rle", "huffman", "bitstream"]

CSV_COLUMNS = [
    "image_id", "description", "width", "height", "quality", "subsampling",
    "raw_bytes_MEASURED", "png_bytes_MEASURED",
    "ycbcr_samples_MEASURED", "dct_coefficients_MEASURED",
    "nonzero_after_quant_MEASURED", "zero_fraction_after_quant_MEASURED",
    "dc_symbols_MEASURED", "ac_symbols_MEASURED", "zrl_symbols_MEASURED", "eob_symbols_MEASURED",
    "huffman_code_bits_MEASURED", "amplitude_bits_MEASURED", "entropy_bits_MEASURED",
    "stuffed_bytes_MEASURED", "header_bytes_MEASURED", "scan_bytes_MEASURED", "jpeg_bytes_MEASURED",
    "ratio_raw_to_jpeg_MEASURED", "ratio_png_to_jpeg_MEASURED", "bits_per_pixel_MEASURED",
    *[f"t_{s}_s_MEASURED" for s in STAGES], "t_total_s_MEASURED",
    "decoded_by_opencv_MEASURED", "psnr_db_MEASURED",
    "opencv_jpeg_bytes_MEASURED", "opencv_psnr_db_MEASURED", "opencv_encode_s_MEASURED",
    "size_diff_vs_opencv_pct_MEASURED", "psnr_diff_vs_opencv_db_MEASURED",
    "timing_repeats",
]


def read_rgb(path):
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def write_png(rgb, path):
    if not cv2.imwrite(path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise IOError(f"could not write {path}")
    return os.path.getsize(path)


def prepare_inputs(cfg):
    """Return list of (image_id, description, rgb, png_bytes, png_path)."""
    c = cfg["compression"]
    out = cfg["paths"]["compression"]
    tile_path = os.path.join(cfg["paths"]["train_images"], c["tile"])
    tile = read_rgb(tile_path)

    # 720x480 frame: centre-crop to 3:2 so nothing is stretched, then downscale
    fw, fh = c["frame_size"]
    H, W = tile.shape[:2]
    ch = int(round(W * fh / fw))
    y0 = (H - ch) // 2
    frame = cv2.resize(tile[y0:y0 + ch], (fw, fh), interpolation=cv2.INTER_AREA)
    frame_png = os.path.join(out, f"frame_{fw}x{fh}.png")
    frame_png_bytes = write_png(frame, frame_png)

    # stitched map from the lossless PNG tiles, saved as PNG
    tiles = [os.path.join(cfg["paths"]["train_images"], t) for t in cfg["mission"]["stitch_tiles"]]
    stitched_png = stitch_images(tiles, os.path.join(out, "stitched_map.png"))
    if stitched_png is None:
        raise RuntimeError("stitching failed")
    stitched = read_rgb(stitched_png)

    return [
        (f"frame_{fw}x{fh}",
         f"{c['tile']} centre-cropped to {W}x{ch} and resized to {fw}x{fh} (INTER_AREA); not a real camera frame",
         frame, frame_png_bytes, frame_png),
        ("dota_tile_1024", f"original DOTA v1.5 PNG tile {c['tile']}", tile, os.path.getsize(tile_path), tile_path),
        ("stitched_map", "OpenCV Stitcher (PANORAMA) of 4 overlapping DOTA PNG tiles, saved as PNG",
         stitched, os.path.getsize(stitched_png), stitched_png),
    ]


def opencv_encode(rgb, quality, subsampling):
    flag = cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420 if subsampling == "4:2:0" else cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444
    params = [cv2.IMWRITE_JPEG_QUALITY, quality, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, flag, cv2.IMWRITE_JPEG_OPTIMIZE, 0]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    t0 = time.perf_counter()
    ok, buf = cv2.imencode(".jpg", bgr, params)
    dt = time.perf_counter() - t0
    if not ok:
        raise RuntimeError("OpenCV JPEG encode failed")
    return buf.tobytes(), dt


def decode(jpeg_bytes):
    bgr = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
    return None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def run_one(image_id, desc, rgb, png_bytes, quality, cfg):
    c = cfg["compression"]
    reps = c["repeats"]
    runs = [J.encode_jpeg(rgb, quality, c["subsampling"]) for _ in range(reps)]
    jpeg, st = runs[0]
    assert all(r[0] == jpeg for r in runs), "encoder is not deterministic"
    times = {s: statistics.median(r[1]["times_s"][s] for r in runs) for s in STAGES}
    total = statistics.median(r[1]["total_s"] for r in runs)

    out = cfg["paths"]["compression"]
    ours_path = os.path.join(out, f"{image_id}_ours_q{quality}.jpg")
    with open(ours_path, "wb") as f:
        f.write(jpeg)
    assert os.path.getsize(ours_path) == st["jpeg_bytes"]

    decoded = decode(open(ours_path, "rb").read())        # verify the FILE decodes
    ok = decoded is not None and decoded.shape == rgb.shape
    p = J.psnr(rgb, decoded) if ok else float("nan")

    cv_runs = [opencv_encode(rgb, quality, c["subsampling"]) for _ in range(reps)]
    cv_bytes = cv_runs[0][0]
    cv_time = statistics.median(r[1] for r in cv_runs)
    with open(os.path.join(out, f"{image_id}_opencv_q{quality}.jpg"), "wb") as f:
        f.write(cv_bytes)
    cv_psnr = J.psnr(rgb, decode(cv_bytes))

    H, W = rgb.shape[:2]
    row = {
        "image_id": image_id, "description": desc, "width": W, "height": H,
        "quality": quality, "subsampling": c["subsampling"],
        "raw_bytes_MEASURED": st["raw_bytes"], "png_bytes_MEASURED": png_bytes,
        "ycbcr_samples_MEASURED": st["ycbcr_samples"], "dct_coefficients_MEASURED": st["dct_coefficients"],
        "nonzero_after_quant_MEASURED": st["nonzero_after_quant"],
        "zero_fraction_after_quant_MEASURED": f"{st['zero_fraction_after_quant']:.4f}",
        "dc_symbols_MEASURED": st["dc_symbols"], "ac_symbols_MEASURED": st["ac_symbols"],
        "zrl_symbols_MEASURED": st["zrl_symbols"], "eob_symbols_MEASURED": st["eob_symbols"],
        "huffman_code_bits_MEASURED": st["huffman_code_bits"], "amplitude_bits_MEASURED": st["amplitude_bits"],
        "entropy_bits_MEASURED": st["entropy_bits"], "stuffed_bytes_MEASURED": st["stuffed_bytes"],
        "header_bytes_MEASURED": st["header_bytes"], "scan_bytes_MEASURED": st["scan_bytes"],
        "jpeg_bytes_MEASURED": st["jpeg_bytes"],
        "ratio_raw_to_jpeg_MEASURED": f"{st['raw_bytes'] / st['jpeg_bytes']:.3f}",
        "ratio_png_to_jpeg_MEASURED": f"{png_bytes / st['jpeg_bytes']:.3f}",
        "bits_per_pixel_MEASURED": f"{8 * st['jpeg_bytes'] / (W * H):.4f}",
        **{f"t_{s}_s_MEASURED": f"{times[s]:.6f}" for s in STAGES},
        "t_total_s_MEASURED": f"{total:.6f}",
        "decoded_by_opencv_MEASURED": ok, "psnr_db_MEASURED": f"{p:.3f}",
        "opencv_jpeg_bytes_MEASURED": len(cv_bytes), "opencv_psnr_db_MEASURED": f"{cv_psnr:.3f}",
        "opencv_encode_s_MEASURED": f"{cv_time:.6f}",
        "size_diff_vs_opencv_pct_MEASURED": f"{100 * (st['jpeg_bytes'] - len(cv_bytes)) / len(cv_bytes):.3f}",
        "psnr_diff_vs_opencv_db_MEASURED": f"{p - cv_psnr:.3f}",
        "timing_repeats": reps,
    }
    return row, decoded


def block_example_figure(cfg, tile_rgb, quality, path):
    """Pick a textured luminance block (90th percentile of non-zero count) and plot its stages."""
    _, st = J.encode_jpeg(tile_rgb, quality, cfg["compression"]["subsampling"], keep_intermediates=True)
    im = st["intermediates"]
    qy = im["quantised"][0]                                  # (Hb, Wb, 8, 8)
    nz = np.count_nonzero(qy.reshape(qy.shape[0], qy.shape[1], 64), axis=2)
    # only interior blocks with real image content (DOTA tiles can have black padding at the edges)
    y_blocks = J.to_blocks(im["planes"][0] + 128.0)                 # (Hb, Wb, 8, 8) in 0..255
    valid = y_blocks.min(axis=(2, 3)) > 10
    valid[[0, -1], :] = False
    valid[:, [0, -1]] = False
    target = int(np.percentile(nz[valid], 90))
    br, bc = map(int, np.argwhere(valid & (nz == target))[0])
    pixels = im["planes"][0][br * 8:br * 8 + 8, bc * 8:bc * 8 + 8] + 128.0
    zz = qy[br, bc].reshape(64)[ZIGZAG]
    # The DC symbol codes the difference from the PREVIOUS Y block in scan (MCU) order.
    zz_all, comp = J.mcu_order(im["quantised"], cfg["compression"]["subsampling"])
    y_scan = zz_all[comp == 0]
    if cfg["compression"]["subsampling"] == "4:2:0":
        mcu_cols = qy.shape[1] // 2
        k = ((br // 2) * mcu_cols + bc // 2) * 4 + (br % 2) * 2 + (bc % 2)
    else:
        k = br * qy.shape[1] + bc
    assert np.array_equal(y_scan[k], zz)
    prev_dc = int(y_scan[k - 1, 0]) if k > 0 else 0
    symbols = J.rle_block_reference(zz, prev_dc)
    title = (f"MEASURED: one 8x8 luminance block (row {br}, col {bc}) of {cfg['compression']['tile']}, "
             f"quality {quality}\nchosen as the first interior block with the 90th-percentile non-zero count ({target}/64)")
    return plot_jpeg_block_example(pixels, im["coeffs"][0][br, bc], im["qtables"][0], qy[br, bc],
                                   symbols, zz, title, path)


def fmt_kb(b):
    return f"{b / 1024:,.1f} KB"


def main():
    cfg = load_config()
    ensure_output_dirs(cfg)
    print("=" * 70)
    print(" PHASE 1: BASELINE JPEG, STAGE BY STAGE (all values MEASURED)")
    print("=" * 70)
    inputs = prepare_inputs(cfg)

    rows, fig_rows = [], []
    for image_id, desc, rgb, png_bytes, _ in inputs:
        for q in cfg["compression"]["qualities"]:
            print(f"\n-> {image_id}  {rgb.shape[1]}x{rgb.shape[0]}  quality {q}")
            row, decoded = run_one(image_id, desc, rgb, png_bytes, q, cfg)
            rows.append(row)
            print(f"   raw {fmt_kb(row['raw_bytes_MEASURED'])} | PNG {fmt_kb(png_bytes)} | ours {fmt_kb(row['jpeg_bytes_MEASURED'])}"
                  f" | OpenCV {fmt_kb(row['opencv_jpeg_bytes_MEASURED'])} | PSNR {row['psnr_db_MEASURED']} dB"
                  f" (OpenCV {row['opencv_psnr_db_MEASURED']}) | decoded by OpenCV: {row['decoded_by_opencv_MEASURED']}")
            if q == cfg["compression"]["qualities"][0]:
                fig_rows.append({
                    "name": f"{image_id} ({rgb.shape[1]}x{rgb.shape[0]})",
                    "original": rgb, "decoded": decoded,
                    "caption_orig": f"Original | raw {fmt_kb(row['raw_bytes_MEASURED'])}, PNG {fmt_kb(png_bytes)}",
                    "caption_jpeg": (f"Our JPEG q{q} | {fmt_kb(row['jpeg_bytes_MEASURED'])}, "
                                     f"{row['ratio_raw_to_jpeg_MEASURED']}x vs raw, PSNR {row['psnr_db_MEASURED']} dB"),
                })

    csv_path = os.path.join(cfg["paths"]["logs"], "compression_results.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)

    q0 = cfg["compression"]["qualities"][0]
    f1 = block_example_figure(cfg, inputs[1][2], q0, os.path.join(cfg["paths"]["figures"], "jpeg_block_example.png"))
    f2 = plot_jpeg_comparison(fig_rows, os.path.join(cfg["paths"]["figures"], "jpeg_original_vs_compressed.png"))

    print("\nSaved:")
    for p in (csv_path, f1, f2):
        print("  ", p)
    if not all(r["decoded_by_opencv_MEASURED"] for r in rows):
        print("FAILED: at least one of our JPEG files could not be decoded by OpenCV")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
