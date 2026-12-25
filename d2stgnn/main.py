#!/usr/bin/env python
import argparse
from datetime import datetime
from pathlib import Path
import sys
import time

import numpy as np
import torch
import yaml

D2STGNN_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = D2STGNN_DIR.parent
sys.path[:0] = [str(PROJECT_ROOT), str(D2STGNN_DIR)]

from data import get_dataloader, load_adj
from utils.logger import get_logger
from d2stgnn.utils.train import EarlyStopping, load_model, set_config
from models import trainer
from models.model import D2STGNN


def normalize_config(config):
    """Adapt dataset YAMLs while keeping history and forecast lengths independent."""
    if 'data' not in config:
        config['model_args']['output_seq_len'] = config['optim_args']['output_seq_len']
        return config
    data = config['data']
    model_args = dict(config['model_args'])
    model_args.update(seq_length=data['input_len'], output_seq_len=data['output_len'],
                      batch_size=data['batch_size'], num_feat=1)
    if data['output_len'] % model_args['gap']:
        raise ValueError('D2STGNN output_len must be divisible by gap')
    optim_args = dict(config['optim_args'], output_seq_len=data['output_len'])
    mode = config.get('mode', 'train')
    return {
        'start_up': {'model_name': config['model'],
                     'mode': 'scratch' if mode == 'train' else mode,
                     'device': 'cuda:0', 'resume_epoch': config.get('resume_epoch', 0)},
        'data_args': {'data_dir': data['dataset_dir'],
                      'train_val_test_ratio': data['train_val_test_ratio'],
                      'adj_type': 'doubletransition'},
        'model_args': model_args,
        'optim_args': optim_args,
    }


def load_data(config):
    data_args = config['data_args']
    model_args = config['model_args']
    dataset_dir = PROJECT_ROOT / data_args['data_dir']
    loaders = get_dataloader(
        dataset_dir=str(dataset_dir),
        train_val_test_ratio=data_args['train_val_test_ratio'],
        input_len=model_args['seq_length'],
        output_len=config['optim_args']['output_seq_len'],
        batch_size=model_args['batch_size'],
    )
    adj_type = data_args['adj_type']
    _, _, supports = load_adj(str(dataset_dir / 'adj_mx.pkl'), adj_type)
    # D2STGNN propagates along transposed random-walk matrices.
    if adj_type in ('transition', 'doubletransition'):
        supports = [adj.T for adj in supports]
    num_nodes = loaders['train_loader'].dataset[0][0].shape[1]
    if any(adj.shape != (num_nodes, num_nodes) for adj in supports):
        raise ValueError(f'Expected a {num_nodes} x {num_nodes} graph for {dataset_dir}')
    return loaders, supports


def main():
    t_start = time.time()
    torch.set_num_threads(1)
    set_config(0)
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='METR-LA', help='Dataset name.')
    parser.add_argument('--checkpoint', type=Path, help='Specific weights for test or resume mode.')
    args = parser.parse_args()
    with (D2STGNN_DIR / 'configs' / f'{args.dataset}.yaml').open(encoding='utf-8') as f:
        config = normalize_config(yaml.safe_load(f))

    dataset_name = Path(config['data_args']['data_dir']).name
    model_name = config['start_up']['model_name']
    device = torch.device(config['start_up']['device'])
    if device.type == 'cuda' and not torch.cuda.is_available():
        device = torch.device('cpu')
    mode = config['start_up']['mode']
    if args.checkpoint and mode == 'scratch':
        parser.error('--checkpoint requires test or resume mode')
    now = datetime.now()
    log_dir = PROJECT_ROOT / 'runs' / 'log' / model_name / dataset_name
    checkpoint_dir = PROJECT_ROOT / 'runs' / 'checkpoints' / model_name / dataset_name
    log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger(log_dir, model_name, log_filename=now.strftime('info_%m%d-%H%M.log'))
    logger.info('Dataset %s, mode %s, device %s', dataset_name, mode, device)

    prefix = f'{model_name}-{dataset_name}'
    save_path = checkpoint_dir / f'{prefix}-{now:%Y-%m-%d-%H-%M-%S}.pt'
    save_path_resume = checkpoint_dir / f'{prefix}_resume.pt'
    if mode in ('test', 'resume'):
        source = args.checkpoint
        if source is None:
            if mode == 'test':
                source = max(checkpoint_dir.glob(f'{prefix}-????-??-??-??-??-??.pt'), default=None)
            else:
                source = save_path_resume
            if source is None or not source.is_file():
                suffix = '_resume' if mode == 'resume' else ''
                source = D2STGNN_DIR / 'output' / f'{model_name}_{dataset_name}{suffix}.pt'
        if not source.is_file():
            raise FileNotFoundError(f'No {mode} weights found in {checkpoint_dir}. Specify --checkpoint.')
        logger.info('Loading weights from %s', source)

    t1 = time.time()
    dataloader, adj_mx = load_data(config)
    scaler = dataloader['scaler']
    logger.info('Loaded %s and adjacency in %.2fs', dataset_name, time.time() - t1)

    model_args = config['model_args']
    model_args['device'] = device
    model_args['num_nodes'] = adj_mx[0].shape[0]
    model_args['adjs'] = [torch.as_tensor(a, dtype=torch.float32, device=device) for a in adj_mx]
    model_args['dataset'] = dataset_name

    # training strategy parametes
    optim_args                  = config['optim_args']
    optim_args['cl_steps']      = optim_args['cl_epochs'] * len(dataloader['train_loader'])
    optim_args['warm_steps']    = optim_args['warm_epochs'] * len(dataloader['train_loader'])
# ============================= Model and Trainer ============================= #
    logger.info('Model arguments %s', {k: v for k, v in model_args.items() if k != 'adjs'})
    logger.info('Optimization arguments %s', optim_args)

    # init the model
    model   = D2STGNN(**model_args).to(device)

    # get a trainer
    # train_null_val = np.nan if dataset_name in ('PEMS04', 'PEMS08') else 0.0
    train_null_val = 0.0 if dataset_name in ('METR-LA', 'PEMS-BAY') else np.nan
    engine = trainer(scaler, model, logger=logger, train_null_val=train_null_val, **optim_args)
    early_stopping = EarlyStopping(optim_args['patience'], save_path, logger=logger)

    # begin training:
    train_time  = []    # training time
    val_time    = []    # validate time

    logger.info('Training batches per epoch %d', len(dataloader['train_loader']))

    resume_epoch = config['start_up']['resume_epoch'] if mode == 'resume' else 0
    if mode in ('test', 'resume'):
        model = load_model(model, source)

    batch_num   = resume_epoch * len(dataloader['train_loader'])     # batch number (maybe used in schedule sampling)

    engine.set_resume_lr_and_cl(resume_epoch, batch_num)
# =============================================================== Training ================================================================= #
    if mode != 'test':
        for epoch in range(resume_epoch + 1, optim_args['epochs']):
            # train a epoch
            time_train_start    = time.time()

            train_loss = []
            train_mape = []
            train_rmse = []
            for itera, (x, y) in enumerate(dataloader['train_loader']):
                mae, mape, rmse = engine.train(x.to(device), y[..., 0].to(device), batch_num=batch_num)
                train_loss.append(mae)
                train_mape.append(mape)
                train_rmse.append(rmse)
                batch_num += 1
            time_train_end      = time.time()
            train_time.append(time_train_end - time_train_start)

            current_learning_rate = engine.optimizer.param_groups[0]['lr']

            if engine.if_lr_scheduler:
                engine.lr_scheduler.step()
            # record history loss
            mtrain_loss = np.mean(train_loss)
            mtrain_mape = np.mean(train_mape)
            mtrain_rmse = np.mean(train_rmse)
# =============================================================== Validation ================================================================= #
            time_val_start      = time.time()
            mvalid_loss, mvalid_mape, mvalid_rmse, = engine.eval(device, dataloader, model_name)
            time_val_end        = time.time()
            val_time.append(time_val_end - time_val_start)

            logger.info(
                'Epoch %03d Train Loss %.4f MAPE %.4f RMSE %.4f | '
                'Valid Loss %.4f RMSE %.4f MAPE %.4f | LR %.6f',
                epoch, mtrain_loss, mtrain_mape, mtrain_rmse,
                mvalid_loss, mvalid_rmse, mvalid_mape, current_learning_rate,
            )
            early_stopping(mvalid_loss, engine.model)
            if early_stopping.early_stop:
                logger.info('Early stopping at epoch %d', epoch)
                break
# =============================================================== Test ================================================================= #
            engine.test(model, save_path_resume, device, dataloader, scaler, model_name)

        logger.info('Average training time %.4f s/epoch', np.mean(train_time))
        logger.info('Average validation time %.4f s/epoch', np.mean(val_time))
    else:
        engine.test(model, save_path_resume, device, dataloader, scaler, model_name, save=False)

    logger.info('Total time spent %.2f s', time.time() - t_start)


if __name__ == '__main__':
    main()
