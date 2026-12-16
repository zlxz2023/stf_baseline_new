import sys
from pathlib import Path
from types import SimpleNamespace
from importlib import import_module

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / "ST-Norm-master"))
from run_baseline import options, load_data
from baseline_reporting import logger, report_test

import os
import numpy as np
import torch
import torch.optim as optim
import torch.nn as nn
from models.Wavenet import Wavenet

model_inference = import_module("ST-Norm-master.utils.tester").model_inference


def train(model, dataset, n):
    target_model_path = cfg["checkpoint"]
    logger.info('=' * 10)
    logger.info("training model...")

    logger.info("releasing gpu memory....")
    model.train()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    torch.cuda.empty_cache()

    min_rmse = float("inf")
    min_val = min_va_val = np.array([4e1, 1e5, 1e5] * 3)
    stop = 0
    nb_epoch = cfg.get("epochs", 1000)

    for epoch in range(nb_epoch):  # loop over the dataset multiple times
        model.train()
        for x, target in dataset["train_loader"]:
            xh = x[..., :1].to(device)
            y = target[..., :1].to(device)
            model.zero_grad()
            pred = model(xh)[..., -1:]
            loss = criterion(pred, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10)
            optimizer.step()
        if epoch % 10 == 0:
            model.eval()
            min_va_val, min_val = model_inference(model, dataset)
            logger.info(f'Epoch {epoch}:')
            va, te = min_va_val, min_val
            for i in range(n_pred):
                logger.info(f'MAPE {va[i*3]:7.3%}, {te[i*3]:7.3%};'
                    f'MAE  {va[i*3+1]:4.3f}, {te[i*3+1]:4.3f};'
                    f'RMSE {va[i*3+2]:6.3f}, {te[i*3+2]:6.3f}.')

            total_rmse = np.sum([va[i*3+2] for i in range(n_pred)])
            if total_rmse < min_rmse:
                torch.save(model.state_dict(), target_model_path)
                min_rmse = total_rmse
                stop = 0
            else:
                stop += 1
            if stop == 5:
                break


@torch.no_grad()
def final_test(model, dataset):
    model.load_my_state_dict(torch.load(cfg["checkpoint"], map_location=device))
    model.eval()
    preds, labels = [], []
    for x, y in dataset["test_loader"]:
        preds.append(model(x[..., :1].to(device))[..., -1:].cpu())
        labels.append(y[..., :1])
    scaler = dataset["scaler"]
    report_test(scaler.inverse_transform(torch.cat(preds)),
                scaler.inverse_transform(torch.cat(labels)))


def main():
    # load data
    logger.info("loading data...")
    dataset = load_data(cfg["data"])
    n = dataset["train_loader"].dataset.data.shape[1]

    logger.info('=' * 10)
    logger.info("compiling model...")
    model = Wavenet(device, n, tnorm_bool=tnorm_bool, snorm_bool=snorm_bool, in_dim=1,out_dim=n_pred, channels=hidden_channels, kernel_size=2, blocks=1, layers=n_layers).to(device)


    logger.info('=' * 10)
    logger.info("init model...")
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
        else:
            nn.init.uniform_(p)

    if args.mode == 'train':
        train(model, dataset, n)
    final_test(model, dataset)

if __name__ == '__main__':
    cfg = options("ST-Norm")
    np.random.seed(cfg.get("seed", 1337))
    torch.backends.cudnn.benchmark = True
    device = torch.device(cfg["device"])
    lr = cfg.get("lr", 0.0001)
    params = cfg["model_args"]
    snorm_bool = params.get("snorm_bool", True)
    tnorm_bool = params.get("tnorm_bool", True)
    n_his, n_pred = cfg["data"]["input_len"], cfg["data"]["output_len"]
    n_layers, hidden_channels = params.get("layers", 4), params.get("channels", 16)
    version = cfg.get("version", 0)
    args = SimpleNamespace(mode=cfg["mode"], version=version, model="wavenet",
                           snorm=int(snorm_bool), tnorm=int(tnorm_bool), hidden_channels=hidden_channels)
    main()
