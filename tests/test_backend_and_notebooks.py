import csv
import json
import os
import shutil
import socket
import threading

from hasl.config import PROJECT_ROOT
from hasl.network.backend import CSV_COLUMNS, run_drone_client, run_edge_server


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_server_client_roundtrip_and_clean_shutdown(tmp_cfg):
    tmp_cfg["network"]["port"] = _free_port()
    img = os.path.join(tmp_cfg["paths"]["figures"], "in.jpg")
    shutil.copy(os.path.join(tmp_cfg["paths"]["train_images"], tmp_cfg["mission"]["stitch_tiles"][0]), img)

    result = {}
    server = threading.Thread(target=lambda: result.update(n=run_edge_server(tmp_cfg, max_clients=1, idle_timeout=60)))
    server.start()
    ack = None
    for _ in range(50):                      # wait until the server is listening
        try:
            ack = run_drone_client("Drone_4", 0, image_path=img, cfg=tmp_cfg)
            break
        except ConnectionRefusedError:
            threading.Event().wait(0.1)
    server.join(timeout=60)

    assert ack is not None and ack["status"] == "SUCCESS_ACK"
    assert not server.is_alive(), "server did not shut down"
    assert result["n"] == 1
    with open(os.path.join(tmp_cfg["paths"]["logs"], "mission_log.csv")) as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0].keys()) == CSV_COLUMNS
    assert rows[0]["source_drone"] == "Drone_4"                 # no more hard-coded Drone_2
    assert rows[0]["route_path"].startswith("Drone_4->")
    assert rows[0]["route_path"].endswith("->Base_Station")
    assert int(rows[0]["payload_bytes_MEASURED"]) > 196 * 512 * 4
    assert int(rows[0]["jpeg_bytes_MEASURED"]) == os.path.getsize(img)


def test_notebook_import_cells_run():
    """Run every import line that refers to `hasl` in the notebooks (no full execution)."""
    nb_dir = os.path.join(PROJECT_ROOT, "notebooks")
    found = 0
    for name in sorted(os.listdir(nb_dir)):
        if not name.endswith(".ipynb"):
            continue
        nb = json.load(open(os.path.join(nb_dir, name), encoding="utf-8"))
        src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        assert "sys.path.append" not in src, name
        lines = [l.strip() for l in src.splitlines() if l.strip().startswith("from hasl")]
        for line in lines:
            exec(line, {})
            found += 1
    assert found >= 4
