"""
experiments/run_mission.py   (replaces main_pipeline.py; original in legacy/)

One end-to-end mission:
  1. stitch 4 overlapping DOTA tiles into one map            (hasl.imaging.stitching)
  2. JPEG-compress the map                                    (hasl.imaging.compression)
  3. start the Base Station in a separate process             (hasl.network.backend, rank 0)
  4. start one drone client in a separate process             (hasl.network.backend, rank 1)
  5. wait for both to finish, with timeouts                   -> no hang

Fixes vs main_pipeline.py:
  * compress_image() returned None, so the old pipeline always stopped at step 2
  * server_process.wait() waited forever (the server loop never ended);
    the server now exits after 1 client, and every wait has a timeout
  * fixed time.sleep(3) replaced by waiting for the server's READY line
  * dataset paths and settings come from configs/default.yaml

Run from the HASL folder:
    hasl-env\\Scripts\\python -m experiments.run_mission
"""

import os
import subprocess
import sys
import threading
import time

from hasl.config import PROJECT_ROOT, ensure_output_dirs, load_config
from hasl.imaging.compression import compress_image
from hasl.imaging.stitching import stitch_images
from hasl.network.backend import READY_MARKER


def _start(args, prefix, ready_event=None):
    """Start `python -m hasl.network.backend <args>` and echo its output with a prefix."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    proc = subprocess.Popen(
        [sys.executable, "-m", "hasl.network.backend", *args],
        cwd=PROJECT_ROOT, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    )

    def pump():
        for line in proc.stdout:
            line = line.rstrip("\n")
            if ready_event is not None and line.strip() == READY_MARKER:
                ready_event.set()
            print(f"{prefix} {line}", flush=True)

    t = threading.Thread(target=pump, daemon=True)
    t.start()
    return proc, t


def _stop(proc, name, timeout):
    """Wait up to `timeout` s; kill if still running. Returns the exit code (or None if killed)."""
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        print(f"!! {name} did not finish within {timeout} s - killing it.")
        proc.kill()
        proc.wait()
        return None


def main():
    cfg = load_config()
    ensure_output_dirs(cfg)
    m = cfg["mission"]
    figures = cfg["paths"]["figures"]

    print("=" * 60)
    print("      HASL DRONE SWARM MISSION (Phase 0)")
    print("=" * 60)

    # ---- 1. stitching
    print("\n[STEP 1] Image Stitching...")
    tiles = [os.path.join(cfg["paths"]["train_images"], t) for t in m["stitch_tiles"]]
    missing = [t for t in tiles if not os.path.exists(t)]
    if missing:
        print(f"FAILED: tiles not found: {missing}")
        return 1
    t0 = time.perf_counter()
    stitched = stitch_images(tiles, os.path.join(figures, "mission_stitched_map.jpg"))
    t_stitch = time.perf_counter() - t0
    if stitched is None:
        print("FAILED: image stitching failed.")
        return 1
    print(f"Stitching time: {t_stitch:.3f} s [MEASURED]")

    # ---- 2. compression
    print("\n[STEP 2] Compressing Image...")
    t0 = time.perf_counter()
    comp = compress_image(stitched, os.path.join(figures, "mission_compressed_map.jpg"), quality=m["jpeg_quality"])
    t_comp = time.perf_counter() - t0
    if comp is None:
        print("FAILED: compression failed.")
        return 1
    print(f"Quality {comp['quality']} | ratio {comp['compression_ratio']:.2f}x | time {t_comp:.3f} s [MEASURED]")

    # ---- 3. Base Station
    print("\n[STEP 3] Starting Base Station...")
    ready = threading.Event()
    server, server_pump = _start(
        ["0", "Base_Station", "--max-clients", "1", "--idle-timeout", str(m["client_timeout_s"])],
        "[BS]   ", ready)
    if not ready.wait(m["server_start_timeout_s"]):
        print(f"FAILED: Base Station not ready after {m['server_start_timeout_s']} s.")
        _stop(server, "Base Station", 5)
        return 1
    print("Base Station is listening.")

    # ---- 4. Drone
    print(f"\n[STEP 4] Starting drone client {m['source_drone']}...")
    client, client_pump = _start(["1", m["source_drone"], "--image", comp["path"]], "[DRONE]")
    client_rc = _stop(client, "Drone client", m["client_timeout_s"])
    server_rc = _stop(server, "Base Station", 30)
    client_pump.join(5)
    server_pump.join(5)

    print("\n" + "=" * 60)
    if client_rc == 0 and server_rc == 0:
        print("   HASL MISSION COMPLETED (drone exit 0, Base Station exit 0)")
        print(f"   Log: {os.path.join(cfg['paths']['logs'], 'mission_log.csv')}")
        print("   NOTE: Phase 0 network uses the July toy model -> predicted class is meaningless.")
        rc = 0
    else:
        print(f"   HASL MISSION FAILED (drone exit {client_rc}, Base Station exit {server_rc})")
        rc = 1
    print("=" * 60)
    return rc


if __name__ == "__main__":
    sys.exit(main())
