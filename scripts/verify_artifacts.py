"""Independently check the shipped data, prediction, selection, and payload artifacts.

No raw images or binary weights are required unless --checkpoints is requested.
Use --pdfs after compiling both manuscripts to enforce the 12-page limit.
"""
from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import sys
import torch  # Before pandas for compatibility with some Windows/Conda DLL stacks.
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from trimed_mux.data import sha256_file
from trimed_mux.models import DOMAINS, CLASSES
from trimed_mux.objectives import classification_metrics
from trimed_mux.training import signature


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(root, results, checkpoints=False, pdfs=False, bank_path=None):
    config = yaml.safe_load((root / "configs/paper.yaml").read_text(encoding="utf-8"))
    summary = json.loads((results / "data_summary.json").read_text(encoding="utf-8"))
    environment = json.loads((results / "environment.json").read_text(encoding="utf-8"))
    expected_signature = signature(config, SimpleNamespace(summary=summary))
    require(expected_signature == environment["signature"], "Code, configuration, or data signature changed")
    manifest = pd.read_csv(results / "data_manifest.csv")
    require(sha256_file(results / "data_manifest.csv") == summary["manifest_sha256"], "Manifest checksum mismatch")
    require(not manifest.row.duplicated().any(), "Duplicate sample identifiers")
    require(not manifest.input_sha256.duplicated().any(), "Duplicate model inputs")
    require(manifest.groupby("group").split.nunique().max() == 1, "A data group crosses splits")
    require(len(manifest) == sum(d["total"] for d in summary["domains"].values()), "Wrong sample count")
    metric_groups, model_runs = 0, 0
    partition_references = {}
    result = {"signature": expected_signature, "samples": len(manifest), "seeds": config["seeds"],
              "raw_images_required": False, "binary_weights_checked": checkpoints, "pdfs_checked": pdfs}
    for domain in DOMAINS:
        for split in ("train", "validation", "test"):
            part = manifest[(manifest.domain == domain) & (manifest.split == split)]
            require(len(part) == summary["domains"][domain]["splits"][split]["n"], "Split count mismatch")
    for seed in config["seeds"]:
        folder = results / "checkpoints" / f"seed-{seed}"
        names = [f"{d}-{m}" for d in DOMAINS for m in ("teacher", "ce", "logitkd", "fullkd", "fedkd", "fediid")]+["shared", "router"]
        for name in names:
            metadata = json.loads((folder / f"{name}.metadata.json").read_text(encoding="utf-8"))
            require(metadata["complete"] and metadata["signature"] == expected_signature, f"Incomplete or mixed run: {seed}/{name}")
            history = json.loads((folder / f"{name}.history.json").read_text(encoding="utf-8"))
            expected_length = config["router_epochs"] if name == "router" else (
                config["federation"]["rounds"] if name.endswith(("-fedkd", "-fediid")) else
                config["teacher_epochs"] if name.endswith("-teacher") else config["student_epochs"])
            require(len(history) == expected_length, f"Incomplete history: {seed}/{name}")
            scores = [h["validation_macro_f1"] for h in history]
            selected = metadata.get("round", metadata.get("epoch"))
            require(selected == int(np.argmax(scores))+1, f"Checkpoint was not selected by validation F1: {seed}/{name}")
            if checkpoints:
                path = folder / f"{name}.pt"
                require(sha256_file(path) == metadata["checkpoint_sha256"], f"Weight checksum mismatch: {path.name}")
                saved = torch.load(path, map_location="cpu", weights_only=True)
                require(saved["signature"] == expected_signature and saved["complete"], "Invalid checkpoint metadata")
                bytes_in_state = sum(t.numel()*t.element_size() for t in saved["model_state"].values())
                require(bytes_in_state == metadata["state_tensor_bytes"], "State byte count mismatch")
            if name.endswith(("-fedkd", "-fediid")):
                domain, mode = name.split("-", 1)
                part = pd.read_csv(folder / f"{name}.clients.csv")
                expected_train = manifest[(manifest.domain == domain) & (manifest.split == "train")]
                require(sorted(part.row) == sorted(expected_train.row), "Client partition omits or duplicates training images")
                require(part.groupby("group").client.nunique().max() == 1, "Client source group was divided")
                require(part.client.nunique() == config["federation"]["clients"], "Missing client")
                sizes = part.groupby("client").size().sort_index().tolist()
                require(sizes == metadata["client_sizes"], "Client sizes do not match checkpoint metadata")
                expected_bytes = 2*config["federation"]["rounds"]*len(sizes)*metadata["state_tensor_bytes"]
                require(metadata["communication_bytes"] == expected_bytes, "Federated traffic accounting mismatch")
                canonical = part.sort_values("row").reset_index(drop=True)
                key = (domain, mode)
                if key in partition_references:
                    require(canonical.equals(partition_references[key]), "Client partitions changed across optimization seeds")
                else:
                    partition_references[key] = canonical
            model_runs += 1

        evaluation = json.loads((results / f"evaluation-seed-{seed}.json").read_text(encoding="utf-8"))
        require(evaluation["signature"] == expected_signature, "Evaluation signature mismatch")
        predictions = pd.read_csv(results / f"predictions-seed-{seed}.csv.gz")
        require(not predictions.duplicated(["row", "mode", "attack"]).any(), "Duplicate predictions")
        for index, (domain, classes) in enumerate(zip(DOMAINS, CLASSES)):
            test = manifest[(manifest.domain == domain) & (manifest.split == "test")].set_index("row")
            modes = evaluation["domains"][domain]
            require(set(modes) == {"teacher", "ce", "logitkd", "fullkd", "fedkd", "fediid", "shared", "routed"}, "Missing evaluated model")
            for mode, attacks in modes.items():
                require(set(attacks) == {"clean", "fgsm", "pgd"}, "Missing attack condition")
                for attack_kind, stored in attacks.items():
                    group = predictions[(predictions.domain == domain) & (predictions["mode"] == mode) & (predictions.attack == attack_kind)]
                    require(sorted(group.row) == sorted(test.index), "Test prediction coverage mismatch")
                    require(np.array_equal(group.y_true.to_numpy(), test.loc[group.row].label.to_numpy()), "True labels changed in predictions")
                    require(group.y_pred.between(-1 if mode == "routed" else 0, classes-1).all(), "Invalid predicted class")
                    if mode == "routed":
                        wrong = group.routed_domain != index
                        require((group.loc[wrong, "y_pred"] == -1).all(), "Wrong-domain predictions were not counted as errors")
                        routing_accuracy = float((~wrong).mean())
                        require(abs(routing_accuracy-stored["routing_accuracy"]) < 1e-12, "Routing metric mismatch")
                    computed = classification_metrics(group.y_true.to_numpy(), group.y_pred.to_numpy(), classes)
                    for metric in ("accuracy", "macro_f1", "sensitivity", "specificity"):
                        require(abs(computed[metric]-stored[metric]) < 1e-12, f"Metric mismatch: {seed}/{domain}/{mode}/{attack_kind}/{metric}")
                    require(computed["confusion"] == stored["confusion"], "Confusion matrix mismatch")
                    metric_groups += 1
    require(model_runs == 60 and metric_groups == 216, "The paper protocol is incomplete")
    audit = json.loads((results / "validation_audit.json").read_text(encoding="utf-8"))
    require(audit["all_prediction_metrics_match"] and audit["condition_count"] == metric_groups, "Report audit is incomplete")
    require(audit["report_generator_sha256"] == sha256_file(root / "src/trimed_mux/reporting.py"), "Report generator changed after the measured report was generated")
    for name, digest in audit["generated_files"].items():
        require(sha256_file(root / "paper/generated" / name) == digest, f"Generated table changed manually: {name}")
    for path in (root / "paper/generated").glob("*.tex"):
        require("pending" not in path.read_text(encoding="utf-8").lower(), f"Unfilled paper values: {path.name}")
    if bank_path is not None:
        from trimed_mux.inference import load_bank
        from trimed_mux.models import parameter_count
        bank_path = Path(bank_path)
        bank_manifest = json.loads(bank_path.with_suffix(".json").read_text(encoding="utf-8"))
        require(sha256_file(bank_path) == bank_manifest["sha256"], "Compact-bank checksum mismatch")
        require(bank_manifest["protocol_signature"] == expected_signature, "Compact bank belongs to a different protocol")
        bank, bank_metadata = load_bank(bank_path)
        resources = json.loads((results / "resources.json").read_text(encoding="utf-8"))
        require(parameter_count(bank) == resources["routed_resident_parameters"], "Compact-bank parameter count mismatch")
        for name, digest in bank_metadata["source_checkpoint_sha256"].items():
            source = results / "checkpoints" / f"seed-{bank_metadata['seed']}" / f"{name}.metadata.json"
            require(json.loads(source.read_text(encoding="utf-8"))["checkpoint_sha256"] == digest, "Compact-bank source checkpoint mismatch")
        result["compact_bank"] = {"file": bank_path.name, "sha256": bank_manifest["sha256"],
                                  "parameters": parameter_count(bank), "seed": bank_metadata["seed"]}
    if pdfs:
        from pypdf import PdfReader
        result["pdf_pages"] = {}
        for name in ("main.pdf", "aina.pdf"):
            reader = PdfReader(root / "paper" / name)
            require(1 <= len(reader.pages) <= 12, f"Page limit exceeded: {name}")
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
            require("References" in text and "Babuc" in text, f"Incomplete PDF: {name}")
            require("pending" not in text.lower(), f"Unfilled PDF: {name}")
            result["pdf_pages"][name] = len(reader.pages)
    result.update(model_runs=model_runs, prediction_groups=metric_groups, passed=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results/paper")
    parser.add_argument("--checkpoints", action="store_true")
    parser.add_argument("--pdfs", action="store_true")
    parser.add_argument("--bank", type=Path, nargs="?", const=ROOT / "artifacts/trimed_mux_seed7.pt")
    args = parser.parse_args()
    result = verify(ROOT, args.results_dir, args.checkpoints, args.pdfs, args.bank)
    (args.results_dir / "artifact_verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
