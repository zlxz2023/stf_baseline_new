"""Dispatch YAML experiments to each project's own training script."""
import argparse
import math
from pathlib import Path
import runpy

import yaml

ROOT = Path(__file__).resolve().parent
SCRIPTS = {
    "AGCRN": "AGCRN-master/model/Run.py",
    "D2STGNN": "D2STGNN-github/main.py",
    "Graph-WaveNet": "Graph-WaveNet-master/train.py",
    "HimNet": "HimNet-main/scripts/train.py",
    "ST-Norm": "ST-Norm-master/main.py",
    "STAEformer": "STAEformer-main/model/train.py",
    "STGODE": "STGODE-main/run_stode.py"
}


DEFAULT_SEED = 2026


def seed_value(value):
    seed = int(value)
    if not 0 <= seed < 2**32:
        raise argparse.ArgumentTypeError("seed must be between 0 and 4294967295")
    return seed


def options(expected=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", help="cpu, cuda, or cuda:N (default: auto)")
    parser.add_argument("--seed", type=seed_value, default=DEFAULT_SEED,
                        help="Random seed (default: %(default)s)")
    args = parser.parse_args()
    path = args.config.resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or not isinstance(cfg.get("data"), dict):
        parser.error("YAML must contain a data mapping")
    name = cfg.setdefault("model", expected)
    if name not in SCRIPTS or (expected and expected != name):
        parser.error(f"Expected model {expected or list(SCRIPTS)}")
    cfg["seed"] = args.seed
    cfg.setdefault("model_args", {})
    cfg.setdefault("graph", {})
    if args.device is None:
        import torch
        cfg["device"] = "cuda:0" if torch.cuda.is_available() else "cpu"
    else:
        cfg["device"] = args.device
    cfg.setdefault("mode", "train")
    cfg["data"]["dataset_dir"] = str(ROOT / cfg["data"]["dataset_dir"])
    cfg["dataset"] = Path(cfg["data"]["dataset_dir"]).name
    if expected is not None:
        from baseline_reporting import start_run
        import random
        import numpy as np
        import torch

        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        start_run(cfg)
    return cfg


def load_data(data):
    from data import get_dataloader

    args = dict(data)
    args["dataset_dir"] = str(ROOT / args["dataset_dir"])
    ratios = args["train_val_test_ratio"]
    if len(ratios) != 3 or min(ratios) <= 0 or not math.isclose(sum(ratios), 1):
        raise ValueError("train_val_test_ratio requires three positive fractions summing to 1")
    for key in ("input_len", "output_len", "batch_size"):
        if args[key] < 1:
            raise ValueError(f"data.{key} must be positive")
    loaders = get_dataloader(**args)
    for split in ("train_loader", "val_loader", "test_loader"):
        if not len(loaders[split]):
            raise ValueError(f"No windows in {split}. Check ratios and lengths.")
    return loaders


if __name__ == "__main__":
    cfg = options()
    script = SCRIPTS[cfg["model"]]
    if cfg["model"] == "Graph-WaveNet" and cfg["mode"] == "test":
        script = "Graph-WaveNet-master/test.py"
    runpy.run_path(str(ROOT / script), run_name="__main__")
