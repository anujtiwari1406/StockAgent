"""Standalone execution script for supplementary experiments.

Runs:
1. output/extra_baselines.csv
2. output/cvar_sensitivity.csv
3. output/cost_sensitivity.csv
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import OUTPUT_DIR
from src.extra_experiments import run_all_extra_experiments

if __name__ == "__main__":
    market = "both"
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        market = sys.argv[1]
    run_all_extra_experiments(output_dir=OUTPUT_DIR, market_arg=market)
