"""YAML entry point shared by the STF baselines."""
import argparse
import math
from pathlib import Path
import random

import numpy as np
import torch
import yaml

from baseline_models import MODELS, build_model, forecast
from data import get_dataloader
from utils import metric

ROOT = Path(__file__).resolve().parent


def load_data(data):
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


@torch.no_grad()
def evaluate(name, model, loader, scaler, device):
    model.eval()
    preds, targets = [], []
    for x, y in loader:
        pred, target = forecast(name, model, x.to(device), y.to(device), 0)
        preds.append(pred.cpu())
        targets.append(target.cpu())
    pred = scaler.inverse_transform(torch.cat(preds))
    target = scaler.inverse_transform(torch.cat(targets))
    if not torch.isfinite(pred).all():
        raise FloatingPointError("Non-finite predictions")
    return metric(pred, target)


def run(model, data, model_args=None, graph=None, mode="train", device="cpu",
        seed=42, epochs=100, lr=0.001, weight_decay=0., patience=15,
        clip_grad=None, checkpoint=None):
    if model not in MODELS or mode not in ("train", "test"):
        raise ValueError(f"Expected model in {list(MODELS)} and mode train or test")
    if epochs < 1 or patience < 1:
        raise ValueError("epochs and patience must be positive")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    loaders = load_data(data)
    train = loaders["train_loader"]
    dataset = train.dataset
    net = build_model(model, dataset, device, model_args or {}, graph or {})
    path = ROOT / (checkpoint or f"checkpoints/{model}/{Path(dataset.dataset_dir).name}_{dataset.input_len}_{dataset.output_len}.pt")
    if mode == "train":
        path.parent.mkdir(parents=True, exist_ok=True)
        optimizer = torch.optim.Adam(net.parameters(), lr=float(lr), weight_decay=float(weight_decay))
        # Keep shuffled window order independent of network initialization and dropout.
        if isinstance(train.sampler, torch.utils.data.RandomSampler):
            train.sampler.generator = torch.Generator().manual_seed(seed)
        best = math.inf
        step = stale = 0
        for epoch in range(1, epochs + 1):
            net.train()
            for x, y in train:
                optimizer.zero_grad()
                pred, target = forecast(model, net, x.to(device), y.to(device), step)
                loss = torch.nn.functional.l1_loss(pred, target)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at step {step}")
                loss.backward()
                if clip_grad is not None:
                    torch.nn.utils.clip_grad_norm_(net.parameters(), clip_grad)
                optimizer.step()
                step += 1
            mae, _, _ = evaluate(model, net, loaders["val_loader"], loaders["scaler"], device)
            print(f"epoch={epoch} val_MAE={mae:.6f}")
            if mae < best:
                best, stale = mae, 0
                torch.save(net.state_dict(), path)
            else:
                stale += 1
                if stale >= patience:
                    break
    net.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    scores = evaluate(model, net, loaders["test_loader"], loaders["scaler"], device)
    print("test MAE=%.6f RMSE=%.6f WMAPE=%.6f" % scores)
    return scores


def main(expected_model=None, test_only=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or "data" not in cfg:
        parser.error("YAML must contain a data mapping")
    if expected_model and cfg.setdefault("model", expected_model) != expected_model:
        parser.error(f"This entry point requires model={expected_model}")
    if test_only:
        cfg["mode"] = "test"
    run(**cfg)


if __name__ == "__main__":
    main()
