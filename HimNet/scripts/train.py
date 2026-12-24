import argparse
import logging
import numpy as np
import os
import torch
import datetime
import time
import matplotlib.pyplot as plt
import yaml
import json
import sys
import copy

sys.path.append("..")
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)
from lib.utils import (
    seed_everything,
    set_cpu_num,
    CustomJSONEncoder,
)
from lib.metrics import RMSE_MAE_MAPE
from utils.logger import get_logger
from utils.metric import metric
from data.dataloader import get_dataloader
from lib.losses import loss_select
from model.HimNet import HimNet
from model.HimNetRunner import HimNetRunner

# ! X shape: (B, T, N, C)


def train(
    model,
    runner,
    trainset_loader,
    valset_loader,
    optimizer,
    scheduler,
    criterion,
    max_epochs=200,
    early_stop=10,
    compile_model=False,
    verbose=1,
    plot=False,
    log=None,
    save=None,
):
    log = log or logging.getLogger("HimNet")
    if torch.__version__ >= "2.0.0" and compile_model:
        model = torch.compile(model)

    wait = 0
    min_val_loss = np.inf

    train_loss_list = []
    val_loss_list = []

    for epoch in range(max_epochs):
        train_loss = runner.train_one_epoch(
            model, trainset_loader, optimizer, scheduler, criterion
        )
        train_loss_list.append(train_loss)

        val_loss = runner.eval_model(model, valset_loader, criterion)
        val_loss_list.append(val_loss)

        if (epoch + 1) % verbose == 0:
            log.info(
                "Epoch %d  Train Loss = %.5f  Val Loss = %.5f",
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
                break

    model.load_state_dict(best_state_dict)
    train_rmse, train_mae, train_mape = RMSE_MAE_MAPE(
        *runner.predict(model, trainset_loader)
    )
    val_rmse, val_mae, val_mape = RMSE_MAE_MAPE(*runner.predict(model, valset_loader))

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
    log.info(out_str)

    if plot:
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
def test_model(model, runner, testset_loader, log=None, null_val=0.0):
    log = log or logging.getLogger("HimNet")
    model.eval()
    log.info("--------- Test ---------")

    start = time.time()
    y_true, y_pred = runner.predict(model, testset_loader)
    end = time.time()

    y_true = torch.from_numpy(y_true)
    y_pred = torch.from_numpy(y_pred)
    mae_all, rmse_all, wmape_all = metric(y_pred, y_true, null_val)
    out_str = "All Steps RMSE = %.5f, MAE = %.5f, WMAPE = %.5f\n" % (
        rmse_all,
        mae_all,
        wmape_all,
    )
    out_steps = y_pred.shape[1]
    for i in range(out_steps):
        mae, rmse, wmape = metric(y_pred[:, i, :], y_true[:, i, :], null_val)
        out_str += "Step %d RMSE = %.5f, MAE = %.5f, WMAPE = %.5f\n" % (
            i + 1,
            rmse,
            mae,
            wmape,
        )

    log.info(out_str.rstrip())
    log.info("Inference time: %.2f s", end - start)


if __name__ == "__main__":
    # -------------------------- set running environment ------------------------- #

    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--dataset", type=str, default="METRLA")
    parser.add_argument("-g", "--gpu_num", type=int, default=0)
    parser.add_argument("-c", "--compile", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cpus", type=int, default=1)
    args = parser.parse_args()

    if not args.seed:
        args.seed = np.random.randint(1, 10000)

    seed_everything(args.seed)
    set_cpu_num(args.cpus)

    GPU_ID = args.gpu_num
    os.environ["CUDA_VISIBLE_DEVICES"] = f"{GPU_ID}"
    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Keep the directory name exactly as it appears under datasets/, while
    # using the normalized key used by HimNet.yaml.
    data_name = args.dataset
    dataset = data_name.upper().replace("-", "")
    data_name = {"METRLA": "METR-LA", "PEMSBAY": "PEMS-BAY"}.get(dataset, data_name)
    data_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "datasets", data_name)
    )

    model_name = "HimNet"

    with open(f"../model/{model_name}.yaml", "r") as f:
        cfg = yaml.safe_load(f)
    cfg = cfg[dataset]

    # -------------------------------- load model -------------------------------- #

    # cfg.get(key, default_value=None): no need to write in the config if not used
    # cfg[key]: must be assigned in the config, else KeyError
    if cfg.get("pass_device"):
        cfg["model_args"]["device"] = DEVICE

    model = HimNet(**cfg["model_args"])
    # model = torch.nn.DataParallel(model, device_ids=[0, 1, 2, 3])
    model.to(DEVICE)

    # ------------------------------- make log file ------------------------------ #

    now = datetime.datetime.now()
    log_dir = os.path.join(PROJECT_ROOT, "runs", "log", model_name, data_name)
    os.makedirs(log_dir, exist_ok=True)
    log = get_logger(log_dir, model_name, log_filename=now.strftime("info_%m%d-%H%M.log"))

    # ------------------------------- load dataset ------------------------------- #

    log.info("Dataset: %s", data_name)
    dataloaders = get_dataloader(
        data_path,
        train_val_test_ratio=[0.7, 0.1, 0.2],
        input_len=cfg["in_steps"],
        output_len=cfg["out_steps"],
        batch_size=cfg.get("batch_size", 64),
    )
    trainset_loader = dataloaders["train_loader"]
    valset_loader = dataloaders["val_loader"]
    testset_loader = dataloaders["test_loader"]
    SCALER = dataloaders["scaler"]

    # --------------------------- set model saving path -------------------------- #

    save_path = os.path.join(PROJECT_ROOT, "runs", "checkpoints", model_name, data_name)
    os.makedirs(save_path, exist_ok=True)
    save = os.path.join(save_path, f"{model_name}-{dataset}-{now:%Y-%m-%d-%H-%M-%S}.pt")

    # ---------------------- set loss, optimizer, scheduler ---------------------- #

    criterion = loss_select(cfg.get("loss", dataset))(**cfg.get("loss_args", {}))

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.get("lr", 0.001),
        weight_decay=cfg.get("weight_decay", 0),
        eps=cfg.get("eps", 1e-8),
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=cfg.get("milestones", []),
        gamma=cfg.get("lr_decay_rate", 0.1),
        # verbose=False,
    )

    # ----------------------------- set model runner ----------------------------- #

    runner = HimNetRunner(cfg, device=DEVICE, scaler=SCALER, log=log)

    # --------------------------- log model structure ---------------------------- #

    log.info("--------- %s ---------", model_name)
    log.info("Seed = %d", args.seed)
    log.info(json.dumps(cfg, ensure_ascii=False, indent=4, cls=CustomJSONEncoder))
    log.info("%s", runner.model_summary(model, trainset_loader))

    # --------------------------- train and test model --------------------------- #
    null_val = 0.0 if args.dataset in ("METR-LA", "PEMS-BAY") else np.nan
    log.info("Loss: %s", criterion._get_name())

    model = train(
        model,
        runner,
        trainset_loader,
        valset_loader,
        optimizer,
        scheduler,
        criterion,
        max_epochs=cfg.get("max_epochs", 200),
        early_stop=cfg.get("early_stop", 10),
        compile_model=args.compile,
        verbose=1,
        log=log,
        save=save,
    )

    test_model(model, runner, testset_loader, log=log, null_val=null_val)
