import argparse
import numpy as np
import os
from pathlib import Path
import torch
import torch.nn as nn
import datetime
import time
from torchinfo import summary
import yaml
import json
import sys
import copy

STAEFORMER_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = STAEFORMER_DIR.parent
sys.path[:0] = [str(PROJECT_ROOT), str(STAEFORMER_DIR)]

from data import get_dataloader
from lib.utils import (
    MaskedMAELoss,
    seed_everything,
    set_cpu_num,
    CustomJSONEncoder,
)
from lib.metrics import RMSE_MAE_MAPE
from model.STAEformer import STAEformer
from utils.logger import get_logger
from utils.metric import metric


def prepare_batch(x, y):
    # Both tensors contain value, time of day and weekday. Only predict the value.
    return x.to(DEVICE), y[..., :1].to(DEVICE)


@torch.no_grad()
def eval_model(model, valset_loader, criterion):
    model.eval()
    batch_loss_list = []
    for x_batch, y_batch in valset_loader:
        x_batch, y_batch = prepare_batch(x_batch, y_batch)

        out_batch = model(x_batch)
        out_batch = SCALER.inverse_transform(out_batch)
        loss = criterion(out_batch, y_batch)
        batch_loss_list.append(loss.item())

    return np.mean(batch_loss_list)


@torch.no_grad()
def predict(model, loader):
    model.eval()
    y = []
    out = []

    for x_batch, y_batch in loader:
        x_batch, y_batch = prepare_batch(x_batch, y_batch)

        out_batch = model(x_batch)
        out_batch = SCALER.inverse_transform(out_batch)

        out_batch = out_batch.cpu().numpy()
        y_batch = y_batch.cpu().numpy()
        out.append(out_batch)
        y.append(y_batch)

    out = np.vstack(out).squeeze(-1)  # (samples, out_steps, num_nodes)
    y = np.vstack(y).squeeze(-1)

    return y, out


def train_one_epoch(model, trainset_loader, optimizer, scheduler, criterion, clip_grad):
    model.train()
    batch_loss_list = []
    for x_batch, y_batch in trainset_loader:
        x_batch, y_batch = prepare_batch(x_batch, y_batch)
        out_batch = model(x_batch)
        out_batch = SCALER.inverse_transform(out_batch)

        loss = criterion(out_batch, y_batch)
        batch_loss_list.append(loss.item())

        optimizer.zero_grad()
        loss.backward()
        if clip_grad:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        optimizer.step()

    epoch_loss = np.mean(batch_loss_list)
    scheduler.step()

    return epoch_loss


def train(
    model,
    trainset_loader,
    valset_loader,
    optimizer,
    scheduler,
    criterion,
    logger,
    clip_grad=0,
    max_epochs=200,
    early_stop=10,
    verbose=1,
    plot=False,
    save=None,
):
    model = model.to(DEVICE)

    wait = 0
    min_val_loss = np.inf

    train_loss_list = []
    val_loss_list = []

    for epoch in range(max_epochs):
        train_loss = train_one_epoch(
            model, trainset_loader, optimizer, scheduler, criterion, clip_grad
        )
        train_loss_list.append(train_loss)

        val_loss = eval_model(model, valset_loader, criterion)
        val_loss_list.append(val_loss)

        if (epoch + 1) % verbose == 0:
            logger.info(
                "Epoch %d Train Loss = %.5f Val Loss = %.5f",
                epoch + 1,
                train_loss,
                val_loss,
            )

        if val_loss < min_val_loss:
            wait = 0
            min_val_loss = val_loss
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= early_stop:
                logger.info("Early stopping at epoch %d", epoch + 1)
                break

    model.load_state_dict(best_state_dict)
    train_rmse, train_mae, train_mape = RMSE_MAE_MAPE(*predict(model, trainset_loader))
    val_rmse, val_mae, val_mape = RMSE_MAE_MAPE(*predict(model, valset_loader))

    logger.info("Best at epoch %d", best_epoch + 1)
    logger.info(
        "Train Loss = %.5f, RMSE = %.5f, MAE = %.5f, MAPE = %.5f",
        train_loss_list[best_epoch],
        train_rmse,
        train_mae,
        train_mape,
    )
    logger.info(
        "Val Loss = %.5f, RMSE = %.5f, MAE = %.5f, MAPE = %.5f",
        val_loss_list[best_epoch],
        val_rmse,
        val_mae,
        val_mape,
    )

    if plot:
        import matplotlib.pyplot as plt

        plt.plot(range(0, epoch + 1), train_loss_list, "-", label="Train Loss")
        plt.plot(range(0, epoch + 1), val_loss_list, "-", label="Val Loss")
        plt.title("Epoch-Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.show()

    if save:
        torch.save(best_state_dict, save)
        logger.info("Saved best model to %s", save)
    return model


@torch.no_grad()
def test_model(model, testset_loader, logger, null_val=0.0):
    model.eval()
    logger.info("--------- Test ---------")

    start = time.time()
    y_true, y_pred = predict(model, testset_loader)
    end = time.time()

    y_pred = torch.from_numpy(y_pred)
    y_true = torch.from_numpy(y_true)
    mae, rmse, wmape = metric(y_pred, y_true, null_val)
    logger.info("All Steps MAE = %.5f, RMSE = %.5f, WMAPE = %.5f", mae, rmse, wmape)
    for i in range(y_pred.shape[1]):
        mae, rmse, wmape = metric(y_pred[:, i, :], y_true[:, i, :], null_val)
        logger.info("Step %d MAE = %.5f, RMSE = %.5f, WMAPE = %.5f", i + 1, mae, rmse, wmape)

    logger.info("Inference time: %.2f s", end - start)


if __name__ == "__main__":
    # -------------------------- set running environment ------------------------- #

    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--dataset", type=str, default="pems08")
    parser.add_argument("-g", "--gpu_num", type=int, default=0)
    args = parser.parse_args()

    seed = torch.randint(1000, (1,)).item()
    seed_everything(seed)
    set_cpu_num(1)

    GPU_ID = args.gpu_num
    os.environ["CUDA_VISIBLE_DEVICES"] = f"{GPU_ID}"
    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    data_name = args.dataset
    dataset = data_name.upper().replace("-", "")
    data_name = {"METRLA": "METR-LA", "PEMSBAY": "PEMS-BAY"}.get(dataset, data_name)
    data_path = PROJECT_ROOT / "datasets" / data_name
    model_name = STAEformer.__name__

    with Path(__file__).with_name(f"{model_name}.yaml").open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = cfg[dataset]

    # -------------------------------- load model -------------------------------- #

    model = STAEformer(**cfg["model_args"])

    # -------------------------- log and checkpoint paths ------------------------ #

    now = datetime.datetime.now()
    log_dir = PROJECT_ROOT / "runs" / "log" / model_name / data_name
    checkpoint_dir = PROJECT_ROOT / "runs" / "checkpoints" / model_name / data_name
    log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger(log_dir, model_name, log_filename=now.strftime("info_%m%d-%H%M.log"))
    checkpoint_path = checkpoint_dir / f"{model_name}-{data_name}-{now:%Y-%m-%d-%H-%M-%S}.pt"

    # ------------------------------- load dataset ------------------------------- #

    logger.info("Dataset: %s", data_path)
    train_ratio, val_ratio = cfg["train_size"], cfg["val_size"]
    dataloaders = get_dataloader(
        dataset_dir=str(data_path),
        train_val_test_ratio=[train_ratio, val_ratio, 1 - train_ratio - val_ratio],
        input_len=cfg["in_steps"],
        output_len=cfg["out_steps"],
        batch_size=cfg.get("batch_size", 64),
    )
    trainset_loader = dataloaders["train_loader"]
    valset_loader = dataloaders["val_loader"]
    testset_loader = dataloaders["test_loader"]
    SCALER = dataloaders["scaler"]
    for split in ("train", "val", "test"):
        logger.info("%s: %d samples", split, len(dataloaders[split + "_loader"].dataset))

    # ---------------------- set loss, optimizer, scheduler ---------------------- #

    if dataset in ("METRLA", "PEMSBAY"):
        criterion = MaskedMAELoss()
    else:
        # The shared loader exposes the same three channels for every dataset.
        # Huber is the stable default used by the traffic configurations.
        criterion = nn.HuberLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg["lr"],
        weight_decay=cfg.get("weight_decay", 0),
        eps=cfg.get("eps", 1e-8),
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=cfg["milestones"],
        gamma=cfg.get("lr_decay_rate", 0.1),
    )

    # --------------------------- print model structure -------------------------- #

    logger.info("--------- %s ---------", model_name)
    logger.info("Seed: %d", seed)
    logger.info(json.dumps(cfg, ensure_ascii=False, indent=4, cls=CustomJSONEncoder))
    logger.info(
        "%s",
        summary(
            model,
            [
                cfg["batch_size"],
                cfg["in_steps"],
                cfg["num_nodes"],
                next(iter(trainset_loader))[0].shape[-1],
            ],
            verbose=0,  # avoid print twice
        ),
    )

    # --------------------------- train and test model --------------------------- #
    null_val = 0.0 if args.dataset in ("METR-LA", "PEMS-BAY") else np.nan
    logger.info("Loss: %s", criterion._get_name())

    model = train(
        model,
        trainset_loader,
        valset_loader,
        optimizer,
        scheduler,
        criterion,
        clip_grad=cfg.get("clip_grad"),
        max_epochs=cfg.get("max_epochs", 200),
        early_stop=cfg.get("early_stop", 10),
        verbose=1,
        logger=logger,
        save=checkpoint_path,
    )

    test_model(model, testset_loader, logger, null_val)
