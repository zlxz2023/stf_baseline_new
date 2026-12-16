import sys
from pathlib import Path
from types import SimpleNamespace
from importlib import import_module

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / "AGCRN-master"))
from run_baseline import options, load_data

import os
import sys
file_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
print(file_dir)
sys.path.append(file_dir)

import torch
import numpy as np
import torch.nn as nn
import argparse

from datetime import datetime
from model.AGCRN import AGCRN as Network
from model.BasicTrainer import Trainer
from lib.TrainInits import init_seed
from lib.TrainInits import print_model_parameters
from lib.metrics import MAE_torch
def masked_mae_loss(scaler, mask_value):
    def loss(preds, labels):
        if scaler:
            preds = scaler.inverse_transform(preds)
            labels = scaler.inverse_transform(labels)
        mae = MAE_torch(pred=preds, true=labels, mask_value=mask_value)
        return mae
    return loss


if __name__ == "__main__":
    cfg = options("AGCRN")
    loaders = load_data(cfg["data"])
    ds = loaders["train_loader"].dataset
    pems08 = cfg["dataset"].upper() in ("PEMS08", "PEMSD8")
    params = dict(debug=True, input_dim=1, default_graph=True, embed_dim=2 if pems08 else 10,
                  rnn_units=64, num_layers=2, cheb_k=2, loss_func="mae", seed=12 if pems08 else 10,
                  epochs=100, lr_init=cfg.get("lr", 0.003), lr_decay=False, lr_decay_rate=0.3,
                  lr_decay_step=[5, 20, 40, 70], early_stop=True, early_stop_patience=15,
                  grad_norm=False, max_grad_norm=5, teacher_forcing=False, tf_decay_steps=2000,
                  real_value=True, mae_thresh=None, mape_thresh=0., log_step=20, plot=False)
    params.update(cfg)
    params.update(cfg["model_args"])
    params.update(num_nodes=ds.data.shape[1], lag=ds.input_len, horizon=ds.output_len,
                  output_dim=1, batch_size=cfg["data"]["batch_size"])
    args = SimpleNamespace(**params)
    init_seed(args.seed)
    if args.device.startswith('cuda') and torch.cuda.is_available():
        torch.cuda.set_device(torch.device(args.device))
    else:
        args.device = 'cpu'

    #init model
    model = Network(args)
    model = model.to(args.device)
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
        else:
            nn.init.uniform_(p)
    print_model_parameters(model, only_num=False)

    #load dataset

    train_loader = loaders["train_loader"]
    val_loader = loaders["val_loader"]
    test_loader = loaders["test_loader"]
    scaler = loaders["scaler"]

    #init loss function, optimizer
    if args.loss_func == 'mask_mae':
        loss = masked_mae_loss(None if args.real_value else scaler, mask_value=0.0)
    elif args.loss_func == 'mae':
        loss = torch.nn.L1Loss().to(args.device)
    elif args.loss_func == 'mse':
        loss = torch.nn.MSELoss().to(args.device)
    else:
        raise ValueError

    optimizer = torch.optim.Adam(params=model.parameters(), lr=args.lr_init, eps=1.0e-8,
                                 weight_decay=0, amsgrad=False)
    #learning rate decay
    lr_scheduler = None
    if args.lr_decay:
        print('Applying learning rate decay.')
        lr_decay_steps = [int(i) for i in args.lr_decay_step]
        lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer=optimizer,
                                                            milestones=lr_decay_steps,
                                                            gamma=args.lr_decay_rate)
        #lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=64)

    #start training
    trainer = Trainer(model, loss, optimizer, train_loader, val_loader, test_loader, scaler,
                      args, lr_scheduler=lr_scheduler)
    if args.mode == 'train':
        trainer.train()
    elif args.mode == 'test':
        model.load_state_dict(torch.load(cfg['checkpoint'], map_location=args.device))
        print("Load saved model")
        trainer.test(model, trainer.args, test_loader, scaler, trainer.logger)
    else:
        raise ValueError
