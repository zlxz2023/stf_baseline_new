"""Connect DFDGCN's BasicTS runner to the repository's CSV datasets."""

import logging
import math
import sys
import uuid
from datetime import datetime
from pathlib import Path

import torch
from easytorch.core.checkpoint import save_ckpt
from easytorch.core.data_loader import build_data_loader_ddp
from easytorch.utils import master_only
from torch.nn.parallel import DistributedDataParallel

from basicts.runners import BaseTimeSeriesForecastingRunner

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = PROJECT_ROOT / "datasets"
RUNS_DIR = PROJECT_ROOT / "runs"
sys.path.insert(0, str(PROJECT_ROOT))

from data import get_dataloader, load_adj
from utils.logger import get_logger
from utils.metric import metric


def load_supports(dataset_dir):
    _, _, transitions = load_adj(Path(dataset_dir) / "adj_mx.pkl", "doubletransition")
    # BasicTS uses the transpose of each row-normalized transition matrix.
    return [torch.as_tensor(matrix.T) for matrix in transitions]


class DFDGCNRunner(BaseTimeSeriesForecastingRunner):
    test_metric_names = ("MAE", "RMSE", "WMAPE")

    def __init__(self, cfg):
        super().__init__(cfg)
        now = datetime.now()
        self.log_dir = RUNS_DIR / "log" / self.model_name / self.dataset_name
        self.log_filename = now.strftime("info_%m%d-%H%M.log")
        self.best_path = Path(cfg.TRAIN.CKPT_SAVE_DIR) / (
            f"{self.model_name}-{self.dataset_name}-{now:%Y-%m-%d-%H-%M-%S}.pt"
        )
        self.init_logger()

    def init_training(self, cfg):
        # EasyTorch restores checkpoints found in ckpt_save_dir automatically.
        # Give each invocation an empty state directory before initialization.
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex
        self.ckpt_save_dir = str(self.best_path.parent / "training_runs" / run_id)
        Path(self.ckpt_save_dir).mkdir(parents=True, exist_ok=False)
        cfg.TRAIN.CKPT_SAVE_DIR = self.ckpt_save_dir
        self.logger.info("Starting fresh training; automatic resume disabled. State directory: %s",
                         self.ckpt_save_dir)
        super().init_training(cfg)

    @master_only
    def init_logger(self, **kwargs):
        # EasyTorch calls this again after constructing the runner.
        if self.logger.name == self.model_name:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.best_path.parent.mkdir(parents=True, exist_ok=True)
        # get_logger attaches new handlers to the named logger on every call.
        logger = logging.getLogger(self.model_name)
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
            handler.close()
        logger.propagate = False
        self.logger = get_logger(self.log_dir, self.model_name, log_filename=self.log_filename)
        self.logger.info("Best model path: %s", self.best_path)

    @master_only
    def save_best_model(self, epoch, metric_name, greater_best=True):
        score = self.meter_pool.get_avg(metric_name)
        best = self.best_metrics.get(metric_name)
        if not math.isfinite(score) or (best is not None and (score <= best if greater_best else score >= best)):
            return
        self.best_metrics[metric_name] = score
        model = self.model.module if isinstance(self.model, DistributedDataParallel) else self.model
        # Retain the checkpoint format expected by EasyTorch's load_model.
        save_ckpt({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optim_state_dict": self.optim.state_dict(),
            "best_metrics": self.best_metrics,
        }, str(self.best_path), self.logger)

    def compute_test_metrics(self, prediction, target):
        return dict(zip(
            self.test_metric_names,
            metric(prediction, target, null_val=self.null_val),
        ))

    def init_data(self, cfg):
        data = cfg.TRAIN.DATA
        self.loaders = get_dataloader(
            dataset_dir=cfg.DATASET_DIR,
            train_val_test_ratio=cfg.TRAIN_VAL_TEST_RATIO,
            input_len=cfg.DATASET_INPUT_LEN,
            output_len=cfg.DATASET_OUTPUT_LEN,
            batch_size=data.BATCH_SIZE,
            shuffle=data.SHUFFLE,
            num_workers=data.NUM_WORKERS,
        )
        self.scaler = self.loaders["scaler"]
        nodes = self.loaders["train_loader"].dataset.data.shape[1]
        if nodes != cfg.MODEL.PARAM.num_nodes or any(
            support.shape != (nodes, nodes) for support in cfg.MODEL.PARAM.supports
        ):
            raise ValueError(f"{cfg.DATASET_NAME}: graph and model must match the {nodes} CSV columns")
        self.forward_features = cfg.MODEL.FORWARD_FEATURES
        self.target_features = cfg.MODEL.TARGET_FEATURES

    def build_train_data_loader(self, cfg):
        loader = self.loaders["train_loader"]
        if torch.distributed.is_initialized():
            loader = build_data_loader_ddp(loader.dataset, cfg.TRAIN.DATA)
        self.iter_per_epoch = len(loader)
        return loader

    def build_val_data_loader(self, cfg):
        return self.loaders["val_loader"]

    def build_test_data_loader(self, cfg):
        return self.loaders["test_loader"]

    def forward(self, data, epoch=None, iter_num=None, train=True, **kwargs):
        history, future = data
        prediction = self.model(
            history_data=self.to_running_device(history[..., self.forward_features]),
            future_data=None,
            batch_seen=iter_num,
            epoch=epoch,
            train=train,
        )
        target = self.to_running_device(future[..., self.target_features])
        if prediction.shape != target.shape:
            raise ValueError(f"Prediction shape {prediction.shape} differs from target {target.shape}")
        return prediction, target

    def rescale(self, prediction, target):
        # STFDataset standardizes only the history. Targets are already in original units.
        return self.scaler.inverse_transform(prediction), target
