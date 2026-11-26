"""Compare every clean held-out prediction from a compact export to its reference CSV."""
from pathlib import Path
import argparse
import json
import sys
import torch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from trimed_mux.inference import load_bank
from trimed_mux.models import DOMAINS
from trimed_mux.data import sha256_file
from trimed_mux.training import ExperimentData


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results/paper")
    parser.add_argument("--model", type=Path, default=ROOT / "artifacts/trimed_mux_seed7.pt")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    bank, metadata = load_bank(args.model)
    data = ExperimentData(args.cache_dir)
    summary = json.loads((args.results_dir / "data_summary.json").read_text(encoding="utf-8"))
    if data.summary["manifest_sha256"] != summary["manifest_sha256"]:
        raise ValueError("Cache belongs to a different data split")
    prediction_file = args.results_dir / f"predictions-seed-{metadata['seed']}.csv.gz"
    frame = pd.read_csv(prediction_file)
    reference = frame[(frame["mode"] == "routed") & (frame.attack == "clean")].set_index("row")
    counts = [0, 0, 0]
    handles = []
    for index, expert in enumerate(bank.experts):
        def hook(module, inputs, outputs, index=index):
            counts[index] += len(inputs[0])
        handles.append(expert.register_forward_hook(hook))
    checked = {}
    with torch.inference_mode():
        for index, domain in enumerate(DOMAINS):
            samples = data.parts[domain]["test"]
            actual_domains, actual_labels = [], []
            for start in range(0, len(samples.y), 128):
                x = samples.x[start:start+128].float().div(255)
                routed, labels = bank(x)
                actual_domains.extend(routed.tolist())
                actual_labels.extend(labels.tolist())
            routed = np.asarray(actual_domains)
            labels = np.where(routed == index, actual_labels, -1)
            expected = reference.loc[samples.rows]
            if not np.array_equal(routed, expected.routed_domain.to_numpy()):
                raise ValueError(f"Export routing mismatch: {domain}")
            if not np.array_equal(labels, expected.y_pred.to_numpy()):
                raise ValueError(f"Export prediction mismatch: {domain}")
            checked[domain] = len(samples.y)
    for handle in handles:
        handle.remove()
    if sum(counts) != sum(checked.values()):
        raise ValueError("The exported bank did not execute exactly one expert per image")
    result = {"model": args.model.name, "model_sha256": sha256_file(args.model),
              "reference_predictions_sha256": sha256_file(prediction_file),
              "manifest_sha256": summary["manifest_sha256"], "threads": 4,
              "checked_by_domain": checked, "checked_images": sum(checked.values()),
              "expert_image_calls": counts, "exactly_one_expert_per_image": True,
              "all_reference_clean_predictions_matched": True}
    (args.results_dir / "inference_export_verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
