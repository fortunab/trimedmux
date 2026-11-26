"""Held-out evaluation, composed attacks, sparse dispatch, and resource measurements."""
from __future__ import annotations
from pathlib import Path
import json
import time
import torch
import numpy as np
import pandas as pd
from torch import nn
from torch.nn import functional as F

from .attacks import attack
from .models import Classifier, SharedClassifier, Router, RoutedBank, DOMAINS, CLASSES, OFFSETS, parameter_count
from .objectives import classification_metrics
from .training import ClientStudent, seed_everything, signature

MODES = ("teacher", "ce", "logitkd", "fullkd", "fedkd", "fediid", "shared")


def load_seed(checkpoint_dir, config, expected_signature=None):
    root = Path(checkpoint_dir)
    experts = {mode: [] for mode in MODES if mode != "shared"}

    def read(path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not checkpoint.get("complete"):
            raise ValueError(f"Training did not finish: {path}")
        if expected_signature and checkpoint["signature"] != expected_signature:
            raise ValueError(f"Checkpoint protocol mismatch: {path}")
        return checkpoint

    for domain, classes in zip(DOMAINS, CLASSES):
        for mode in experts:
            checkpoint = read(root / f"{domain}-{mode}.pt")
            if mode in ("fedkd", "fediid"):
                wrapper = ClientStudent(classes)
                wrapper.load_state_dict(checkpoint["model_state"])
                model = wrapper.student
            else:
                model = Classifier(classes, teacher=mode == "teacher")
                model.load_state_dict(checkpoint["model_state"])
            experts[mode].append(model.to(config["device"]).eval())
    shared = SharedClassifier()
    shared.load_state_dict(read(root / "shared.pt")["model_state"])
    router = Router()
    router.load_state_dict(read(root / "router.pt")["model_state"])
    return experts, shared.to(config["device"]).eval(), router.to(config["device"]).eval()


def evaluate_model(logits_fn, samples, classes, config, seed, domain_index, attack_kind):
    predictions = []
    settings = config["attacks"]
    generator = torch.Generator(device=config["device"]).manual_seed(seed + 900000 + domain_index)
    for start in range(0, len(samples.y), settings["batch_size"]):
        x = samples.x[start:start+settings["batch_size"]].to(config["device"]).float().div_(255)
        y = samples.y[start:start+settings["batch_size"]].to(config["device"])
        if attack_kind != "clean":
            x = attack(logits_fn, x, y, settings["epsilon"],
                       1 if attack_kind == "fgsm" else settings["pgd_steps"],
                       settings["pgd_step_size"], generator)
        with torch.no_grad():
            predictions.extend(logits_fn(x).argmax(1).cpu().tolist())
    metrics = classification_metrics(samples.y.numpy(), predictions, classes)
    return metrics, predictions


def evaluate_routed(bank, samples, config, seed, domain_index, attack_kind):
    labels, domains = [], []
    settings = config["attacks"]
    generator = torch.Generator(device=config["device"]).manual_seed(seed + 1000000 + domain_index)
    for start in range(0, len(samples.y), settings["batch_size"]):
        x = samples.x[start:start+settings["batch_size"]].to(config["device"]).float().div_(255)
        y = samples.y[start:start+settings["batch_size"]].to(config["device"])
        if attack_kind != "clean":
            # Attack the router and true-domain expert jointly through a smooth joint distribution.
            x = attack(bank.joint_log_probs, x, y + OFFSETS[domain_index], settings["epsilon"],
                       1 if attack_kind == "fgsm" else settings["pgd_steps"],
                       settings["pgd_step_size"], generator)
        with torch.no_grad():
            d, label = bank(x)
            domains.extend(d.cpu().tolist())
            labels.extend(label.cpu().tolist())
    domains, labels = np.asarray(domains), np.asarray(labels)
    strict_labels = np.where(domains == domain_index, labels, -1)
    metrics = classification_metrics(samples.y.numpy(), strict_labels, CLASSES[domain_index])
    metrics["routing_accuracy"] = float((domains == domain_index).mean())
    return metrics, strict_labels.tolist(), domains.tolist()


def count_macs(model, x, *args):
    """Multiply-accumulates for Conv2d/Linear only; excludes norms, activations, dispatch."""
    total = 0
    handles = []
    def hook(layer, inputs, output):
        nonlocal total
        if isinstance(layer, nn.Conv2d):
            total += output.numel() * (layer.in_channels // layer.groups) * np.prod(layer.kernel_size)
        elif isinstance(layer, nn.Linear):
            total += output.numel() * layer.in_features
    for layer in model.modules():
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            handles.append(layer.register_forward_hook(hook))
    with torch.no_grad():
        model(x, *args)
    for handle in handles:
        handle.remove()
    return int(total)


def measure_latency(fn, samples, warmup=30, repetitions=200):
    """CPU, batch one, one Torch thread; preprocessing is excluded."""
    tensors = samples[:max(1, min(len(samples), repetitions))].float().div(255)
    with torch.inference_mode():
        for i in range(warmup):
            fn(tensors[i % len(tensors):i % len(tensors)+1])
        durations = []
        for i in range(repetitions):
            x = tensors[i % len(tensors):i % len(tensors)+1]
            start = time.perf_counter_ns()
            fn(x)
            durations.append((time.perf_counter_ns()-start)/1e6)
    return {"median_ms": float(np.median(durations)), "p95_ms": float(np.percentile(durations, 95)),
            "repetitions": repetitions, "warmup": warmup}


def resources(data, config, experts, shared, router):
    torch.set_num_threads(1)
    sample = torch.zeros(1, 3, config["image_size"], config["image_size"])
    result = {"device": "cpu", "threads": 1, "batch_size": 1,
              "latency_excludes": "image decoding, resize, storage I/O, model loading",
              "mac_scope": "Conv2d and Linear multiply-accumulates; one MAC is not two FLOPs", "domains": {}}
    bank = RoutedBank(router, experts["fullkd"])
    router_macs, router_params = count_macs(router, sample), parameter_count(router)
    student_total = sum(parameter_count(m) for m in experts["fullkd"])
    teacher_total = sum(parameter_count(m) for m in experts["teacher"])
    result.update(router_parameters=router_params, student_bank_parameters=student_total,
                  teacher_bank_parameters=teacher_total, routed_resident_parameters=student_total+router_params)
    for d, domain in enumerate(DOMAINS):
        x = data.parts[domain]["test"].x
        teacher, student = experts["teacher"][d], experts["fullkd"][d]
        row = {"teacher_parameters": parameter_count(teacher), "student_parameters": parameter_count(student),
               "routed_active_parameters": router_params+parameter_count(student),
               "teacher_macs": count_macs(teacher, sample), "student_macs": count_macs(student, sample),
               "routed_macs": router_macs+count_macs(student, sample),
               "all_experts_macs": router_macs+sum(count_macs(e, sample) for e in experts["fullkd"]),
               "shared_parameters": parameter_count(shared), "shared_macs": count_macs(shared, sample, d)}
        for name, fn in [("teacher", teacher), ("student", student), ("routed", bank),
                         ("all_experts", bank.joint_log_probs), ("shared", lambda value: shared(value, d))]:
            row[name + "_latency"] = measure_latency(fn, x)
        result["domains"][domain] = row
    torch.set_num_threads(config["threads"])
    return result


def evaluate_all(data, config, results_dir, seeds=None):
    root = Path(results_dir)
    seed_list = seeds or config["seeds"]
    sig = signature(config, data)
    for seed in seed_list:
        seed_everything(seed, config["threads"])
        destination = root / f"evaluation-seed-{seed}.json"
        if destination.exists():
            previous = json.loads(destination.read_text(encoding="utf-8"))
            if previous.get("signature") != sig:
                raise ValueError("Evaluation protocol mismatch")
            print("REUSED evaluation", seed, flush=True)
            continue
        experts, shared, router = load_seed(root / "checkpoints" / f"seed-{seed}", config, sig)
        output = {"seed": seed, "signature": sig, "domains": {}}
        prediction_rows = []
        for d, (domain, classes) in enumerate(zip(DOMAINS, CLASSES)):
            samples = data.parts[domain]["test"]
            output["domains"][domain] = {}
            for mode in MODES:
                fn = (lambda x, d=d: shared(x, d)) if mode == "shared" else experts[mode][d]
                output["domains"][domain][mode] = {}
                for kind in ("clean", "fgsm", "pgd"):
                    metrics, predictions = evaluate_model(fn, samples, classes, config, seed, d, kind)
                    output["domains"][domain][mode][kind] = metrics
                    prediction_rows.extend({"row": int(row), "domain": domain, "mode": mode,
                                            "attack": kind, "y_true": int(y), "y_pred": int(p)}
                                           for row, y, p in zip(samples.rows, samples.y, predictions))
                    print("EVAL", seed, domain, mode, kind, f"acc={metrics['accuracy']:.4f}", flush=True)
            bank = RoutedBank(router, experts["fullkd"])
            output["domains"][domain]["routed"] = {}
            for kind in ("clean", "fgsm", "pgd"):
                metrics, predictions, routed_domains = evaluate_routed(bank, samples, config, seed, d, kind)
                output["domains"][domain]["routed"][kind] = metrics
                prediction_rows.extend({"row": int(row), "domain": domain, "mode": "routed", "attack": kind,
                                        "y_true": int(y), "y_pred": int(p), "routed_domain": int(rd)}
                                       for row, y, p, rd in zip(samples.rows, samples.y, predictions, routed_domains))
                print("EVAL", seed, domain, "routed", kind, f"acc={metrics['accuracy']:.4f}", flush=True)
        # Only the first protocol seed is used for machine-dependent timing measurements.
        if seed == config["seeds"][0]:
            (root / "resources.json").write_text(json.dumps(resources(data, config, experts, shared, router), indent=2), encoding="utf-8")
        pd.DataFrame(prediction_rows).to_csv(root / f"predictions-seed-{seed}.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
        destination.write_text(json.dumps(output, indent=2), encoding="utf-8")
        print("EVALUATED SEED", seed, flush=True)
