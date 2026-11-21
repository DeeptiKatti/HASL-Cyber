import os

from hasl.imaging.compression import compress_image
from hasl.imaging.stitching import stitch_images


def _tiles(cfg):
    return [os.path.join(cfg["paths"]["train_images"], t) for t in cfg["mission"]["stitch_tiles"]]


def test_compress_returns_measured_sizes(cfg, tmp_path):
    src = _tiles(cfg)[0]
    out = tmp_path / "c.jpg"
    r = compress_image(src, str(out), quality=50)
    assert r is not None and os.path.exists(out)
    assert r["original_bytes"] == os.path.getsize(src)
    assert r["compressed_bytes"] == os.path.getsize(out)
    assert r["compression_ratio"] > 1.0


def test_compress_missing_file_returns_none(tmp_path):
    assert compress_image(str(tmp_path / "nope.png"), str(tmp_path / "x.jpg")) is None


def test_stitch_mission_tiles(cfg, tmp_path):
    out = stitch_images(_tiles(cfg), str(tmp_path / "s.jpg"))
    assert out is not None and os.path.getsize(out) > 0
