"""Commands used by README and CI. No training is hidden in document generation."""
from pathlib import Path
import argparse
import json
import torch
import yaml


def main(argv=None):
    parser = argparse.ArgumentParser(prog="trimed-mux")
    parser.add_argument("command", choices=["download", "prepare", "train", "evaluate", "report", "predict"])
    parser.add_argument("--config", default="configs/paper.yaml")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--results-dir", default="results/paper")
    parser.add_argument("--lock", default="data/downloads.lock.json")
    parser.add_argument("--paper-dir", default="paper")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--image")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.command == "download":
        from .data import download_inputs
        download_inputs(args.lock, args.data_dir)
    elif args.command == "prepare":
        from .data import prepare_data
        prepare_data(args.data_dir, args.cache_dir, args.results_dir, config["image_size"], config["split_seed"])
    elif args.command in ("train", "evaluate"):
        from .training import ExperimentData, train_all
        data = ExperimentData(args.cache_dir)
        if data.summary["image_size"] != config["image_size"]:
            raise ValueError("Cache size differs from the frozen experiment configuration")
        if args.command == "train":
            train_all(data, config, args.results_dir, args.seeds)
        else:
            from .evaluation import evaluate_all
            evaluate_all(data, config, args.results_dir, args.seeds)
    elif args.command == "report":
        from .reporting import generate_report
        generate_report(args.results_dir, args.paper_dir)
    elif args.command == "predict":
        if args.image is None:
            parser.error("predict requires --image")
        from PIL import Image
        import numpy as np
        from .evaluation import load_seed
        from .models import DOMAINS, RoutedBank
        summary = json.loads((Path(args.results_dir) / "data_summary.json").read_text(encoding="utf-8"))
        experts, _, router = load_seed(Path(args.results_dir) / "checkpoints" / f"seed-{args.seed}", config)
        with Image.open(args.image) as image:
            array = np.asarray(image.convert("RGB").resize((config["image_size"],)*2, Image.Resampling.BILINEAR)).copy()
        x = torch.from_numpy(array.transpose(2, 0, 1)).unsqueeze(0).float().div(255).to(config["device"])
        with torch.inference_mode():
            domain, label = RoutedBank(router, experts["fullkd"])(x)
            d, c = int(domain[0]), int(label[0])
            router_probability = float(router(x).softmax(1)[0, d])
            class_probability = float(experts["fullkd"][d](x).softmax(1)[0, c])
        print(json.dumps({"domain": DOMAINS[d], "class": summary["classes"][DOMAINS[d]][c],
                          "router_probability": router_probability, "class_probability": class_probability,
                          "use": "research benchmark only; probabilities are not clinically calibrated"}, indent=2))


if __name__ == "__main__":
    main()
