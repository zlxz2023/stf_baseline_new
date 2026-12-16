import sys
from pathlib import Path
from types import SimpleNamespace
from importlib import import_module

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / "HimNet-main"))
from run_baseline import options, load_data
from baseline_reporting import logger, print_log, report_test

import numpy as np
import os
import torch
import datetime
import time

import yaml
import json
import sys
import copy


from lib.utils import (
    seed_everything,
    set_cpu_num,
    CustomJSONEncoder,
)
from lib.metrics import RMSE_MAE_MAPE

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
def test_model(model, runner, testset_loader, log=None):
    model.eval()
    print_log("--------- Test ---------", log=log)

    start = time.time()
    y_true, y_pred = runner.predict(model, testset_loader)
    end = time.time()

    report_test(y_pred, y_true)
    print_log("Inference time: %.2f s" % (end - start), log=log)


if __name__ == "__main__":
    # -------------------------- set running environment ------------------------- #

    model_name = "HimNet"
    user = options(model_name)
    dataset = user["dataset"].upper().replace("-", "")
    defaults = ROOT / "HimNet-main" / "model" / f"{model_name}.yaml"
    cfg = yaml.safe_load(defaults.read_text(encoding="utf8")).get(dataset, {})
    model_args = dict(cfg.get("model_args", {}))
    model_args.update(user["model_args"])
    cfg.update(user)
    if "epochs" in user:
        cfg["max_epochs"] = user["epochs"]
    args = SimpleNamespace(seed=cfg.get("seed", 0), compile=cfg.get("compile", False))
    if not args.seed:
        args.seed = np.random.randint(1, 10000)
    seed_everything(args.seed)
    set_cpu_num(cfg.get("cpus", 1))
    DEVICE = torch.device(cfg["device"])
    loaders = load_data(cfg["data"])
    ds = loaders["train_loader"].dataset
    cfg.update(num_nodes=ds.data.shape[1], batch_size=cfg["data"]["batch_size"],
               in_steps=ds.input_len, out_steps=ds.output_len, model_args=model_args)
    model_args.update(num_nodes=cfg["num_nodes"], out_steps=ds.output_len, input_dim=3, output_dim=1)
    model_args["ycov_dim"] = 2
    # -------------------------------- load model -------------------------------- #

    # cfg.get(key, default_value=None): no need to write in the config if not used
    # cfg[key]: must be assigned in the config, else KeyError
    if cfg.get("pass_device"):
        cfg["model_args"]["device"] = DEVICE

    model = HimNet(**cfg["model_args"])
    # model = torch.nn.DataParallel(model, device_ids=[0, 1, 2, 3])
    model.to(DEVICE)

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

    )

    # ----------------------------- set model runner ----------------------------- #

    runner = HimNetRunner(cfg, device=DEVICE, scaler=SCALER, log=log)

    # --------------------------- print model structure -------------------------- #

    print_log("---------", model_name, "---------", log=log)
    print_log(f"Seed = {args.seed}", log=log)
    print_log(
        json.dumps(cfg, ensure_ascii=False, indent=4, cls=CustomJSONEncoder), log=log
    )
    print_log(runner.model_summary(model, trainset_loader), log=log)
    print_log(log=log)

    # --------------------------- train and test model --------------------------- #

    print_log(f"Loss: {criterion._get_name()}", log=log)
    print_log(log=log)

    if cfg["mode"] == "test":
        model.load_state_dict(torch.load(cfg["checkpoint"], map_location=DEVICE))
    else:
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

    test_model(model, runner, testset_loader, log=log)


