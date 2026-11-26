"""Export the small inference bank without teachers, baselines, or KD projectors."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from trimed_mux.inference import export_bank

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results/paper")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/trimed_mux_seed7.pt")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    print(json.dumps(export_bank(args.results_dir, args.output, args.seed), indent=2))
