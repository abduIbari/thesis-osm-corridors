"""Shared constants and the REGION_SPLIT reader of the thesis scripts. Standard library only,
so graph/add_columns.py keeps running on any Python.

The scripts import it after putting this folder on sys.path (python -I leaves the script folder out).
"""

import ast
import os
from pathlib import Path

THESIS = Path(__file__).parent  # <repo>/thesis
DATA = Path(os.environ.get("THESIS_DATA", "/home/abdulbari/thesis/data"))  # THESIS_DATA: a scratch folder for checks
SRC = Path(__file__).parents[1] / "src"  # <repo>/src, Horn's package
CONFIG = SRC / "bus_embeddings/training/config.py"

CORRIDOR_M = 100  # half width of the corridor
OSM_MARGIN_M = 200  # the OSM piece is the box around a city's corridors plus this

# Level 2 comes in four versions: top 100 or top 500 tags, from OpenJev's kept list (jev) or from all candidates (all).
L2_TOPS = (100, 500)
L2_KEPT = ("jev", "all")
# Level 3 comes in six versions: H3 res 8, 9 or 10, each with OpenJev's kept tags (jev) or all candidates (all).
L3_VERSIONS = ("res8_jev", "res8_all", "res9_jev", "res9_all", "res10_jev", "res10_all")


def region_split():
    """Horn's REGION_SPLIT (train, val, test city lists), read without importing his package."""
    for node in ast.parse(CONFIG.read_text()).body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "REGION_SPLIT":
            return ast.literal_eval(node.value)
    raise KeyError("REGION_SPLIT")
