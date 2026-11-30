"""Download datasets, sample dev/test questions and build the per-dataset corpora.
Usage: python scripts/prepare_data.py [--datasets hotpotqa 2wikimqa musique popqa] [--set n_test=100]
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gaterag.config import DATASETS, get_config, parse_overrides
from gaterag.data import prepare

ap = argparse.ArgumentParser()
ap.add_argument("--datasets", nargs="+", default=DATASETS)
ap.add_argument("--set", nargs="*", default=[])
a = ap.parse_args()
cfg = get_config(parse_overrides(a.set))
for ds in a.datasets:
    prepare(ds, cfg)
