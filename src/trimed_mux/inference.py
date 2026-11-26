"""Minimal CPU inference: load one router and three distilled students only."""
from pathlib import Path
import hashlib
import json
import torch
import numpy as np
from PIL import Image

from .models import Classifier, Router, RoutedBank, DOMAINS, CLASSES

FORMAT = "trimed-mux-routed-bank-v1"


def export_bank(results_dir, destination, seed=7):
    results, destination = Path(results_dir), Path(destination)
    environment = json.loads((results / "environment.json").read_text(encoding="utf-8"))
    summary = json.loads((results / "data_summary.json").read_text(encoding="utf-8"))
    folder = results / "checkpoints" / f"seed-{seed}"
    states, source_hashes = {}, {}
    for name in ("router",)+tuple(f"{d}-fullkd" for d in DOMAINS):
        path = folder / f"{name}.pt"
        metadata = json.loads(path.with_suffix(".metadata.json").read_text(encoding="utf-8"))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != metadata["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint checksum mismatch: {name}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not checkpoint.get("complete") or checkpoint["signature"] != environment["signature"]:
            raise ValueError("Incomplete or mixed-protocol checkpoint bank")
        states[name] = checkpoint["model_state"]
        source_hashes[name] = digest
    payload = {"format": FORMAT, "seed": seed, "image_size": environment["config"]["image_size"],
               "protocol_signature": environment["signature"], "domain_names": list(DOMAINS),
               "class_names": summary["classes"], "router_state": states["router"],
               "expert_states": [states[f"{d}-fullkd"] for d in DOMAINS],
               "source_checkpoint_sha256": source_hashes, "torch_version": str(torch.__version__),
               "intended_use": "research benchmark inspection; no clinical validation or OOD rejection"}
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, destination)
    manifest = {k: v for k, v in payload.items() if k not in ("router_state", "expert_states")}
    manifest["sha256"] = hashlib.sha256(destination.read_bytes()).hexdigest()
    manifest["bytes"] = destination.stat().st_size
    destination.with_suffix(".json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_bank(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != FORMAT or payload["domain_names"] != list(DOMAINS):
        raise ValueError("Unknown exported-bank format")
    if len(payload["expert_states"]) != len(DOMAINS):
        raise ValueError("The exported bank must contain exactly three experts")
    for domain, classes in zip(DOMAINS, CLASSES):
        if len(payload["class_names"][domain]) != classes:
            raise ValueError("Class labels do not match model heads")
    router = Router()
    router.load_state_dict(payload["router_state"])
    experts = []
    for classes, state in zip(CLASSES, payload["expert_states"]):
        model = Classifier(classes)
        model.load_state_dict(state)
        experts.append(model)
    return RoutedBank(router, experts).eval(), payload


def predict_image(path, model_path, threads=1):
    torch.set_num_threads(threads)
    bank, metadata = load_bank(model_path)
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB").resize((metadata["image_size"],)*2, Image.Resampling.BILINEAR)).copy()
    x = torch.from_numpy(array.transpose(2, 0, 1)).unsqueeze(0).float().div(255)
    with torch.inference_mode():
        routing = bank.router(x).softmax(1)
        domain = int(routing.argmax(1)[0])
        classes = bank.experts[domain](x).softmax(1)
        label = int(classes.argmax(1)[0])
    name = metadata["domain_names"][domain]
    return {"domain": name, "class": metadata["class_names"][name][label],
            "router_probability": float(routing[0, domain]), "class_probability": float(classes[0, label]),
            "seed": metadata["seed"], "use": metadata["intended_use"]}
