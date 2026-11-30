"""Embed each corpus and build FAISS (flat/hnsw/ivfpq) + BM25 indexes.
Usage: python scripts/build_index.py [--datasets ...] [--set index_type=hnsw] [--force]
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gaterag.config import DATASETS, get_config, parse_overrides
from gaterag.index import build_indexes

ap = argparse.ArgumentParser()
ap.add_argument("--datasets", nargs="+", default=DATASETS)
ap.add_argument("--set", nargs="*", default=[])
ap.add_argument("--force", action="store_true")
a = ap.parse_args()
cfg = get_config(parse_overrides(a.set))
for ds in a.datasets:
    build_indexes(ds, cfg, force=a.force)
