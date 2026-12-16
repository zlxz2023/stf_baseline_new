import sys
from pathlib import Path
from types import SimpleNamespace
from importlib import import_module

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / "STAEformer-main"))
from run_baseline import options, load_data
from baseline_reporting import logger, print_log, report_test

import numpy as np
import pandas as pd
import os
import torch
import torch.nn as nn
import datetime
import time

from torchinfo import summary
import yaml
import json
import sys
import copy


from lib.utils import (
    MaskedMAELoss,
    seed_everything,
    set_cpu_num,
    CustomJSONEncoder,
)
from lib.metrics import RMSE_MAE_MAPE

from model.STAEformer import STAEformer

# ! X shape: (B, T, N, C)


@torch.no_grad()
def eval_model(model, valset_loader, criterion):
    model.eval()
    batch_loss_list = []
    for x_batch, y_batch in valset_loader:
        x_batch = x_batch.to(DEVICE)
        y_batch = SCALER.inverse_transform(y_batch[..., :1].to(DEVICE))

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
        x_batch = x_batch.to(DEVICE)
        y_batch = SCALER.inverse_transform(y_batch[..., :1].to(DEVICE))

        out_batch = model(x_batch)
        out_batch = SCALER.inverse_transform(out_batch)

        out_batch = out_batch.cpu().numpy()
        y_batch = y_batch.cpu().numpy()
        out.append(out_batch)
        y.append(y_batch)

    out = np.vstack(out).squeeze(-1)  # (samples, out_steps, num_nodes)
    y = np.vstack(y).squeeze(-1)

    return y, out


def train_one_epoch(
    model, trainset_loader, optimizer, scheduler, criterion, clip_grad, log=None
):
    global cfg, global_iter_count, global_target_length

    model.train()
    batch_loss_list = []
    for x_batch, y_batch in trainset_loader:
        x_batch = x_batch.to(DEVICE)
        y_batch = SCALER.inverse_transform(y_batch[..., :1].to(DEVICE))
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
    clip_grad=0,
    max_epochs=200,
    early_stop=10,
    verbose=1,
    plot=False,
    log=None,
    save=None,
):
    model = model.to(DEVICE)

    wait = 0
    min_val_loss = np.inf

    train_loss_list = []
    val_loss_list = []

    for epoch in range(max_epochs):
        train_loss = train_one_epoch(
            model, trainset_loader, optimizer, scheduler, criterion, clip_grad, log=log
        )
        train_loss_list.append(train_loss)

        val_loss = eval_model(model, valset_loader, criterion)
        val_loss_list.append(val_loss)

        if (epoch + 1) % verbose == 0:
            print_log(
                datetime.datetime.now(),
                "Epoch",
                epoch + 1,
                " \tTrain Loss = %.5f" % train_loss,
                "Val Loss = %.5f" % val_loss,
                log=log,
            )

        if val_loss < min_val_loss:
            wait = 0
            min_val_loss = val_loss
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= early_stop:
                break

    model.load_state_dict(best_state_dict)
    train_rmse, train_mae, train_mape = RMSE_MAE_MAPE(*predict(model, trainset_loader))
    val_rmse, val_mae, val_mape = RMSE_MAE_MAPE(*predict(model, valset_loader))

    out_str = f"Early stopping at epoch: {epoch+1}\n"
    out_str += f"Best at epoch {best_epoch+1}:\n"
    out_str += "Train Loss = %.5f\n" % train_loss_list[best_epoch]
    out_str += "Train RMSE = %.5f, MAE = %.5f, MAPE = %.5f\n" % (
        train_rmse,
        train_mae,
        train_mape,
    )
    out_str += "Val Loss = %.5f\n" % val_loss_list[best_epoch]
    out_str += "Val RMSE = %.5f, MAE = %.5f, MAPE = %.5f" % (
        val_rmse,
        val_mae,
        val_mape,
    )
    print_log(out_str, log=log)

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
    return model


@torch.no_grad()
def test_model(model, testset_loader, log=None):
    model.eval()
    print_log("--------- Test ---------", log=log)

    start = time.time()
    y_true, y_pred = predict(model, testset_loader)
    end = time.time()

    report_test(y_pred, y_true)
    print_log("Inference time: %.2f s" % (end - start), log=log)


if __name__ == "__main__":
    # -------------------------- set running environment ------------------------- #

    model_name = "STAEformer"
    user = options(model_name)
    dataset = user["dataset"].upper().replace("-", "")
    defaults = ROOT / "STAEformer-main" / "model" / f"{model_name}.yaml"
    cfg = yaml.safe_load(defaults.read_text(encoding="utf8")).get(dataset, {})
    model_args = dict(cfg.get("model_args", {}))
    model_args.update(user["model_args"])
    cfg.update(user)
    if "epochs" in user:
        cfg["max_epochs"] = user["epochs"]
    args = SimpleNamespace(seed=cfg.get("seed", None), compile=cfg.get("compile", False))
    seed_everything(args.seed if args.seed is not None else torch.randint(1000, (1,)))
    set_cpu_num(cfg.get("cpus", 1))
    DEVICE = torch.device(cfg["device"])
    loaders = load_data(cfg["data"])
    ds = loaders["train_loader"].dataset
    cfg.update(num_nodes=ds.data.shape[1], batch_size=cfg["data"]["batch_size"],
               in_steps=ds.input_len, out_steps=ds.output_len, model_args=model_args)
    model_args.update(num_nodes=cfg["num_nodes"], out_steps=ds.output_len, input_dim=3, output_dim=1)
    model_args["in_steps"] = ds.input_len
    # -------------------------------- load model -------------------------------- #

    model = STAEformer(**cfg["model_args"])

    # ------------------------------- make log file ------------------------------ #

    log = logger

    # ------------------------------- load dataset ------------------------------- #

    print_log(dataset, log=log)
    trainset_loader = loaders["train_loader"]
    valset_loader = loaders["val_loader"]
    testset_loader = loaders["test_loader"]
    SCALER = loaders["scaler"]
    print_log(log=log)

    # --------------------------- set model saving path -------------------------- #

    save = cfg["checkpoint"]

    # ---------------------- set loss, optimizer, scheduler ---------------------- #

    loss_name = cfg.get("loss", dataset).upper()
    if loss_name in ("METRLA", "PEMSBAY", "MASKED_MAE"):
        criterion = MaskedMAELoss()
    elif loss_name in ("PEMS03", "PEMS04", "PEMS07", "PEMS08", "HUBER"):
        criterion = nn.HuberLoss()
    else:
        raise ValueError("Unsupported dataset.")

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

    print_log("---------", model_name, "---------", log=log)
    print_log(
        json.dumps(cfg, ensure_ascii=False, indent=4, cls=CustomJSONEncoder), log=log
    )
    print_log(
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
        log=log,
    )
    print_log(log=log)

    # --------------------------- train and test model --------------------------- #

    print_log(f"Loss: {criterion._get_name()}", log=log)
    print_log(log=log)

    if cfg["mode"] == "test":
        model.load_state_dict(torch.load(cfg["checkpoint"], map_location=DEVICE))
    else:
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
            log=log,
            save=save,
        )



    test_model(model, testset_loader, log=log)


