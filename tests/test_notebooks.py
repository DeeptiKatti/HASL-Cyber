import json
import os

from hasl.config import PROJECT_ROOT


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
