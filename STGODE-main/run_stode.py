import sys
from pathlib import Path
from types import SimpleNamespace
from importlib import import_module

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / "STGODE-main"))
from run_baseline import options, load_data

import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import StepLR, OneCycleLR
import time
from tqdm import tqdm
from baseline_models import spatial_graph
from baseline_reporting import logger, report_test
from eval import masked_mae_np, masked_mape_np, masked_rmse_np

ODEGCN = import_module("STGODE-main.model").ODEGCN
graph_utils = import_module("STGODE-main.utils")
get_normalized_adj = graph_utils.get_normalized_adj


def train(loader, model, optimizer, criterion, device):
    batch_loss = 0
    for idx, (inputs, targets) in enumerate(tqdm(loader)):
        model.train()
        optimizer.zero_grad()

        inputs = inputs.transpose(1, 2).to(device)
        targets = targets[..., 0].transpose(1, 2).to(device)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        batch_loss += loss.detach().cpu().item() 
    return batch_loss / (idx + 1)


@torch.no_grad()
def eval(loader, model, std, mean, device):
    batch_rmse_loss = 0  
    batch_mae_loss = 0
    batch_mape_loss = 0
    for idx, (inputs, targets) in enumerate(tqdm(loader)):
        model.eval()

        inputs = inputs.transpose(1, 2).to(device)
        targets = targets[..., 0].transpose(1, 2).to(device)
        output = model(inputs)
        
        out_unnorm = output.detach().cpu().numpy()*std + mean
        target_unnorm = targets.detach().cpu().numpy()*std + mean

        mae_loss = masked_mae_np(target_unnorm, out_unnorm, 0)
        rmse_loss = masked_rmse_np(target_unnorm, out_unnorm, 0)
        mape_loss = masked_mape_np(target_unnorm, out_unnorm, 0)
        batch_rmse_loss += rmse_loss
        batch_mae_loss += mae_loss
        batch_mape_loss += mape_loss

    return batch_rmse_loss / (idx + 1), batch_mae_loss / (idx + 1), batch_mape_loss / (idx + 1)


def main(args):
    # random seed
    seed = args.seed
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    random.seed(seed)

    device = torch.device(args.device)

    logger.info(vars(args))

    loaders = load_data(args.data)
    train_loader = loaders["train_loader"]
    valid_loader = loaders["val_loader"]
    test_loader = loaders["test_loader"]
    data = train_loader.dataset.data
    mean, std = loaders["scaler"].mean, loaders["scaler"].std
    ds = train_loader.dataset
    sp_matrix, = spatial_graph(ds, args.graph, "raw")
    if not np.array_equal(sp_matrix, sp_matrix.T):
        # Keep one-way edges at their original weight in both directions.
        sp_matrix = np.maximum(sp_matrix, sp_matrix.T)
        logger.info("Symmetrized spatial adjacency using max(A, A.T)")
    logger.info("Building DTW graph from %d training time steps", len(data))
    dtw_matrix = graph_utils.semantic_graph(data, **args.model_args)
    A_sp_wave = get_normalized_adj(sp_matrix).to(device)
    A_se_wave = get_normalized_adj(dtw_matrix).to(device)

    net = ODEGCN(num_nodes=data.shape[1], 
                num_features=data.shape[2], 
                num_timesteps_input=args.his_length, 
                num_timesteps_output=args.pred_length, 
                A_sp_hat=A_sp_wave, 
                A_se_hat=A_se_wave)
    net = net.to(device)
    lr = args.lr
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr)
    criterion = nn.SmoothL1Loss()

    best_valid_rmse = 1000 
    scheduler = StepLR(optimizer, step_size=50, gamma=0.5)

    for epoch in range(1, args.epochs+1) if args.mode == "train" else ():
        logger.info("=====Epoch {}=====".format(epoch))
        logger.info('Training...')
        loss = train(train_loader, net, optimizer, criterion, device)
        logger.info('Evaluating...')
        train_rmse, train_mae, train_mape = eval(train_loader, net, std, mean, device)
        valid_rmse, valid_mae, valid_mape = eval(valid_loader, net, std, mean, device)

        if valid_rmse < best_valid_rmse:
            best_valid_rmse = valid_rmse
            logger.info('New best results!')
            torch.save(net.state_dict(), args.checkpoint)

        logger.info("Train loss=%.6f RMSE=%.6f MAE=%.6f MAPE=%.6f", loss, train_rmse, train_mae, train_mape)
        logger.info("Validation RMSE=%.6f MAE=%.6f MAPE=%.6f", valid_rmse, valid_mae, valid_mape)
        scheduler.step()

    net.load_state_dict(torch.load(args.checkpoint, map_location=device))
    net.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x, y in test_loader:
            preds.append(net(x.transpose(1, 2).to(device)).transpose(1, 2).cpu())
            labels.append(y[..., 0])
    scaler = loaders["scaler"]
    report_test(scaler.inverse_transform(torch.cat(preds)),
                scaler.inverse_transform(torch.cat(labels)))


if __name__ == '__main__':
    cfg = options("STGODE")
    cfg.setdefault("epochs", 200)
    cfg.setdefault("lr", 0.002)

    main(SimpleNamespace(**cfg, his_length=cfg["data"]["input_len"], pred_length=cfg["data"]["output_len"]))
