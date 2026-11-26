"""Deterministic CPU reference training with validation-only checkpoint selection."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from copy import deepcopy
import hashlib
import json
import math
import os
import platform
import random
import time
import torch
import numpy as np
import pandas as pd
from torch import nn
from torch.nn import functional as F

from .data import sha256_file
from .federated import dirichlet_partition, iid_partition, state_bytes, weighted_average
from .models import Classifier, SharedClassifier, Router, DOMAINS, CLASSES
from .objectives import class_weights, classification_metrics, distillation_loss, feature_loss


@dataclass
class Samples:
    x: torch.Tensor
    y: torch.Tensor
    rows: np.ndarray
    groups: np.ndarray


class ExperimentData:
    def __init__(self, cache_dir):
        root = Path(cache_dir)
        self.manifest = pd.read_csv(root / "manifest.csv")
        self.summary = json.loads((root / "data_summary.json").read_text(encoding="utf-8"))
        if sha256_file(root / "manifest.csv") != self.summary["manifest_sha256"]:
            raise ValueError("Data manifest changed after preparation")
        if sha256_file(root / "images.npy") != self.summary["images_sha256"]:
            raise ValueError("Image cache changed after preparation")
        array = np.load(root / "images.npy", mmap_mode="r")
        self.parts = {}
        for domain in DOMAINS:
            self.parts[domain] = {}
            for split in ("train", "validation", "test"):
                frame = self.manifest[(self.manifest.domain == domain) & (self.manifest.split == split)]
                rows = frame.row.to_numpy()
                self.parts[domain][split] = Samples(
                    torch.from_numpy(np.array(array[rows], copy=True)),
                    torch.tensor(frame.label.to_numpy(), dtype=torch.long), rows, frame.group.to_numpy())

    def router_samples(self, split):
        chunks = [self.parts[d][split] for d in DOMAINS]
        return Samples(torch.cat([p.x for p in chunks]),
                       torch.cat([torch.full_like(p.y, i) for i, p in enumerate(chunks)]),
                       np.concatenate([p.rows for p in chunks]), np.concatenate([p.groups for p in chunks]))


def seed_everything(seed, threads=4):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def augment(x, domain, generator):
    # MRI: left/right flips only. Microscopy: flips and right-angle rotations.
    horizontal = torch.rand(len(x), generator=generator) < 0.5
    x[horizontal] = x[horizontal].flip(-1)
    if domain not in ("mri", "router"):
        vertical = torch.rand(len(x), generator=generator) < 0.5
        x[vertical] = x[vertical].flip(-2)
        rotations = torch.randint(0, 4, (len(x),), generator=generator)
        for k in range(1, 4):
            selected = rotations == k
            x[selected] = torch.rot90(x[selected], k, (-2, -1))
    return x


def cpu_state(model):
    return {k: value.detach().cpu().clone() for k, value in model.state_dict().items()}


def write_checkpoint_metadata(path, checkpoint):
    metadata = {k: value for k, value in checkpoint.items() if k not in ("model_state", "projector_state")}
    metadata["checkpoint_sha256"] = sha256_file(path)
    metadata["state_tensor_bytes"] = state_bytes(checkpoint["model_state"])
    Path(path).with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def predict(model, samples, batch_size=256, domain=None, device="cpu"):
    model.eval()
    output = []
    with torch.no_grad():
        for start in range(0, len(samples.y), batch_size):
            x = samples.x[start:start+batch_size].to(device).float().div_(255)
            logits = model(x, domain) if domain is not None else model(x)
            output.extend(logits.argmax(1).cpu().tolist())
    return np.asarray(output)


def signature(config, data):
    source_names = ("models.py", "objectives.py", "federated.py", "training.py", "data.py", "attacks.py", "evaluation.py", "cli.py")
    source_root = Path(__file__).parent
    payload = {"config": config, "data": data.summary["manifest_sha256"],
               "images": data.summary["images_sha256"],
               "source": {name: sha256_file(source_root / name) for name in source_names}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _completed(path, expected_signature):
    if not path.exists():
        return None
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("signature") != expected_signature:
        raise ValueError(f"Refusing to reuse a checkpoint from another protocol: {path}")
    return checkpoint if checkpoint.get("complete") else None


def fit_single(model, train, validation, classes, config, path, run_seed, run_signature,
               domain, epochs, teacher=None, mode="ce"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    previous = _completed(path, run_signature)
    if previous is not None:
        model.load_state_dict(previous["model_state"])
        print("REUSED", path.name, flush=True)
        return model
    device = config["device"]
    model.to(device)
    if teacher is not None:
        teacher.to(device).eval()
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)
    projector = nn.Linear(64, 128, bias=False).to(device) if mode == "fullkd" else None
    parameters = list(model.parameters()) + (list(projector.parameters()) if projector is not None else [])
    optimizer = torch.optim.AdamW(parameters, lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    weights = class_weights(train.y, classes).to(device)
    sampler = torch.Generator().manual_seed(run_seed + 500)
    augmenter = torch.Generator().manual_seed(run_seed + 600)
    batch_size = config["batch_size"]
    history, best, start_time = [], -1.0, time.perf_counter()
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(train.y), generator=sampler)
        total_loss = 0.0
        for indices in order.split(batch_size):
            x = train.x[indices].to(device).float().div_(255)
            x = augment(x, domain, augmenter)
            y = train.y[indices].to(device)
            optimizer.zero_grad(set_to_none=True)
            if teacher is None:
                loss = F.cross_entropy(model(x), y, weight=weights)
            else:
                logits, features = model(x, return_features=True)
                with torch.no_grad():
                    teacher_logits, teacher_features = teacher(x, return_features=True)
                alpha = config["kd_alpha"]
                loss = ((1 - alpha) * F.cross_entropy(logits, y, weight=weights) +
                        alpha * distillation_loss(logits, teacher_logits, config["temperature"]))
                if projector is not None:
                    loss = loss + config["feature_beta"] * feature_loss(projector(features), teacher_features)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
        scheduler.step()
        predictions = predict(model, validation, batch_size, device=device)
        metrics = classification_metrics(validation.y.numpy(), predictions, classes)
        history.append({"epoch": epoch + 1, "loss": total_loss / len(train.y),
                        "validation_accuracy": metrics["accuracy"], "validation_macro_f1": metrics["macro_f1"]})
        if metrics["macro_f1"] > best:
            best = metrics["macro_f1"]
            checkpoint = {"model_state": cpu_state(model), "signature": run_signature,
                          "seed": run_seed, "epoch": epoch + 1, "mode": mode, "domain": domain,
                          "validation_macro_f1": best, "complete": False}
            if projector is not None:
                checkpoint["projector_state"] = cpu_state(projector)
            torch.save(checkpoint, path)
        if epoch == 0 or (epoch + 1) % 4 == 0 or epoch + 1 == epochs:
            print(path.name, f"epoch={epoch+1}/{epochs}", f"val_acc={metrics['accuracy']:.4f}",
                  f"val_f1={metrics['macro_f1']:.4f}", flush=True)
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    checkpoint.update(complete=True, train_seconds=time.perf_counter() - start_time)
    torch.save(checkpoint, path)
    write_checkpoint_metadata(path, checkpoint)
    path.with_suffix(".history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    model.load_state_dict(checkpoint["model_state"])
    return model


def fit_shared(data, config, path, seed, run_signature):
    seed_everything(seed, config["threads"])
    model = SharedClassifier().to(config["device"])
    path = Path(path)
    previous = _completed(path, run_signature)
    if previous is not None:
        model.load_state_dict(previous["model_state"])
        return model
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    epochs, batch_size = config["student_epochs"], config["batch_size"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    sampler = torch.Generator().manual_seed(seed + 500)
    augmenter = torch.Generator().manual_seed(seed + 600)
    interleaver = np.random.default_rng(seed + 700)
    weights = [class_weights(data.parts[d]["train"].y, c).to(config["device"]) for d, c in zip(DOMAINS, CLASSES)]
    history, best, start_time = [], -1., time.perf_counter()
    for epoch in range(epochs):
        batches = []
        for d, domain in enumerate(DOMAINS):
            n = len(data.parts[domain]["train"].y)
            batches.extend((d, indices) for indices in torch.randperm(n, generator=sampler).split(batch_size))
        interleaver.shuffle(batches)
        model.train()
        total_loss, total = 0., 0
        for d, indices in batches:
            part = data.parts[DOMAINS[d]]["train"]
            x = augment(part.x[indices].to(config["device"]).float().div_(255), DOMAINS[d], augmenter)
            y = part.y[indices].to(config["device"])
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x, d), y, weight=weights[d])
            loss.backward(); optimizer.step()
            total_loss += float(loss.detach()) * len(indices); total += len(indices)
        scheduler.step()
        metrics = [classification_metrics(data.parts[domain]["validation"].y.numpy(),
                   predict(model, data.parts[domain]["validation"], batch_size, d, config["device"]), c)
                   for d, (domain, c) in enumerate(zip(DOMAINS, CLASSES))]
        score = float(np.mean([m["macro_f1"] for m in metrics]))
        history.append({"epoch": epoch+1, "loss": total_loss/total, "validation_macro_f1": score,
                        "per_domain_macro_f1": [m["macro_f1"] for m in metrics]})
        if score > best:
            best = score
            torch.save({"model_state": cpu_state(model), "signature": run_signature, "seed": seed,
                        "epoch": epoch+1, "mode": "shared", "complete": False}, path)
        if epoch == 0 or (epoch + 1) % 4 == 0:
            print(path.name, f"epoch={epoch+1}/{epochs}", f"mean_val_f1={score:.4f}", flush=True)
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    checkpoint.update(complete=True, train_seconds=time.perf_counter()-start_time)
    torch.save(checkpoint, path)
    write_checkpoint_metadata(path, checkpoint)
    path.with_suffix(".history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    model.load_state_dict(checkpoint["model_state"])
    return model


class ClientStudent(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.student = Classifier(classes)
        self.projector = nn.Linear(64, 128, bias=False)

    def forward(self, x):
        return self.student(x)


def fit_federated(data, config, path, seed, domain_index, teacher, run_signature, iid=False):
    domain, classes = DOMAINS[domain_index], CLASSES[domain_index]
    train, validation = data.parts[domain]["train"], data.parts[domain]["validation"]
    seed_everything(seed + 1000 * domain_index, config["threads"])
    model = ClientStudent(classes).to(config["device"])
    previous = _completed(Path(path), run_signature)
    if previous is not None:
        model.load_state_dict(previous["model_state"])
        return model.student
    fed = config["federation"]
    if iid:
        partitions = iid_partition(train.y.numpy(), train.groups, fed["clients"], fed["partition_seed"] + domain_index)
    else:
        partitions = dirichlet_partition(train.y.numpy(), train.groups, fed["clients"],
                                         fed["dirichlet_alpha"], fed["partition_seed"] + domain_index)
    partition_table = []
    for client, indices in enumerate(partitions):
        for i in indices:
            partition_table.append({"row": int(train.rows[i]), "domain": domain, "client": client,
                                    "label": int(train.y[i]), "group": train.groups[i]})
    pd.DataFrame(partition_table).to_csv(Path(path).with_suffix(".clients.csv"), index=False)
    weights = class_weights(train.y, classes).to(config["device"])
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    history, best, total_bytes, start_time = [], -1., 0, time.perf_counter()
    for round_index in range(fed["rounds"]):
        states, sizes, losses = [], [], []
        global_state = cpu_state(model)
        lr = config["learning_rate"] * (1 + math.cos(math.pi * round_index / fed["rounds"])) / 2
        for client, indices in enumerate(partitions):
            local = deepcopy(model).train()
            local.load_state_dict(global_state)
            optimizer = torch.optim.AdamW(local.parameters(), lr=lr, weight_decay=config["weight_decay"])
            local_seed = seed + domain_index * 100000 + round_index * 100 + client
            generator = torch.Generator().manual_seed(local_seed)
            augmenter = torch.Generator().manual_seed(local_seed + 500000)
            loss_sum = 0.
            for _ in range(fed["local_epochs"]):
                order = torch.as_tensor(indices)[torch.randperm(len(indices), generator=generator)]
                for batch in order.split(config["batch_size"]):
                    x = augment(train.x[batch].to(config["device"]).float().div_(255), domain, augmenter)
                    y = train.y[batch].to(config["device"])
                    optimizer.zero_grad(set_to_none=True)
                    logits, features = local.student(x, return_features=True)
                    with torch.no_grad():
                        teacher_logits, teacher_features = teacher(x, return_features=True)
                    alpha = config["kd_alpha"]
                    loss = ((1-alpha)*F.cross_entropy(logits, y, weight=weights) +
                            alpha*distillation_loss(logits, teacher_logits, config["temperature"]) +
                            config["feature_beta"]*feature_loss(local.projector(features), teacher_features))
                    loss.backward(); optimizer.step()
                    loss_sum += float(loss.detach())*len(batch)
            state = cpu_state(local)
            states.append(state); sizes.append(len(indices)); losses.append(loss_sum/len(indices))
            total_bytes += state_bytes(global_state) + state_bytes(state)
        model.load_state_dict(weighted_average(states, sizes))
        predictions = predict(model, validation, config["batch_size"], device=config["device"])
        metrics = classification_metrics(validation.y.numpy(), predictions, classes)
        history.append({"round": round_index+1, "loss": float(np.average(losses, weights=sizes)),
                        "validation_macro_f1": metrics["macro_f1"], "validation_accuracy": metrics["accuracy"],
                        "cumulative_bytes": total_bytes})
        if metrics["macro_f1"] > best:
            best = metrics["macro_f1"]
            torch.save({"model_state": cpu_state(model), "signature": run_signature, "seed": seed,
                        "round": round_index+1, "mode": "fediid" if iid else "fedkd", "domain": domain, "complete": False}, path)
        if round_index == 0 or (round_index+1) % 4 == 0:
            print(Path(path).name, f"round={round_index+1}/{fed['rounds']}",
                  f"val_acc={metrics['accuracy']:.4f}", f"val_f1={metrics['macro_f1']:.4f}", flush=True)
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    checkpoint.update(complete=True, train_seconds=time.perf_counter()-start_time,
                      communication_bytes=total_bytes,
                      client_sizes=[len(p) for p in partitions])
    torch.save(checkpoint, path)
    write_checkpoint_metadata(path, checkpoint)
    Path(path).with_suffix(".history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    model.load_state_dict(checkpoint["model_state"])
    return model.student


def train_all(data, config, results_dir, seeds=None):
    root = Path(results_dir)
    root.mkdir(parents=True, exist_ok=True)
    sig = signature(config, data)
    environment = {"python": platform.python_version(), "platform": platform.platform(),
                   "processor": platform.processor(), "cpu_count": os.cpu_count(),
                   "torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__,
                   "device": config["device"], "threads": config["threads"], "signature": sig,
                   "config": config, "source_hashes": {p.name: sha256_file(p) for p in Path(__file__).parent.glob("*.py")}}
    (root / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    for seed in seeds or config["seeds"]:
        checkpoint_dir = root / "checkpoints" / f"seed-{seed}"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        for d, (domain, classes) in enumerate(zip(DOMAINS, CLASSES)):
            train, validation = data.parts[domain]["train"], data.parts[domain]["validation"]
            seed_everything(seed+10000+1000*d, config["threads"])
            teacher = fit_single(Classifier(classes, teacher=True), train, validation, classes, config,
                                 checkpoint_dir / f"{domain}-teacher.pt", seed+10000+1000*d, sig,
                                 domain, config["teacher_epochs"], mode="teacher")
            for mode in ("ce", "logitkd", "fullkd"):
                seed_everything(seed+1000*d, config["threads"])
                fit_single(Classifier(classes), train, validation, classes, config,
                           checkpoint_dir / f"{domain}-{mode}.pt", seed+1000*d, sig, domain,
                           config["student_epochs"], teacher if mode != "ce" else None, mode)
            fit_federated(data, config, checkpoint_dir / f"{domain}-fedkd.pt", seed, d, teacher, sig)
            fit_federated(data, config, checkpoint_dir / f"{domain}-fediid.pt", seed, d, teacher, sig, iid=True)
        fit_shared(data, config, checkpoint_dir / "shared.pt", seed, sig)
        seed_everything(seed+20000, config["threads"])
        fit_single(Router(), data.router_samples("train"), data.router_samples("validation"), 3, config,
                   checkpoint_dir / "router.pt", seed+20000, sig, "router", config["router_epochs"], mode="router")
        print("FINISHED SEED", seed, flush=True)
