"""Shared output locations and final horizon metrics for STF experiments."""
from datetime import datetime
import logging
from pathlib import Path
from statistics import fmean

import torch

from utils.logger import get_logger
from utils.metric import metric

ROOT = Path(__file__).resolve().parent / "runs"
logger = logging.getLogger("baseline")


def start_run(cfg):
    group = Path(cfg["model"]) / cfg["dataset"]
    log_dir = ROOT / "log" / group
    weights = ROOT / "checkpoints" / group
    for directory in (log_dir, weights):
        directory.mkdir(parents=True, exist_ok=True)
    cfg["log_dir"] = str(log_dir)
    cfg["checkpoint"] = str(weights / "best.pth")
    if cfg["model"] == "Graph-WaveNet":
        cfg["save"] = str(weights / "model")
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    logger.propagate = False
    filename = datetime.now().strftime("%Y%m%d_%H%M%S_%f.log")
    get_logger(log_dir, logger.name, filename)
    logger.info("Model=%s dataset=%s mode=%s device=%s seed=%s checkpoint=%s",
                cfg["model"], cfg["dataset"], cfg["mode"], cfg["device"], cfg["seed"], cfg["checkpoint"])


def print_log(*values, log=None, end="\n"):
    """Support the original multi-argument training log calls."""
    (log or logger).info(" ".join(map(str, values)))


@torch.no_grad()
def report_test(pred, real):
    """Original-scale arrays with shape [samples, horizon, nodes, ...]."""
    pred, real = torch.as_tensor(pred), torch.as_tensor(real)
    if pred.shape != real.shape or pred.ndim < 3:
        raise ValueError(f"Unexpected test shapes {pred.shape} and {real.shape}")
    scores = []
    for i in range(pred.size(1)):
        row = metric(pred[:, i], real[:, i])
        scores.append(row)
        logger.info("Final test step %02d MAE=%.6f RMSE=%.6f WMAPE=%.6f", i + 1, *row)
    means = tuple(map(fmean, zip(*scores)))
    logger.info("Final test average (%d steps) MAE=%.6f RMSE=%.6f WMAPE=%.6f",
                len(scores), *means)
    return means
