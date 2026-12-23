import argparse
from datetime import datetime
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn as nn

ST_NORM_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ST_NORM_DIR.parent
# The shared loader imports the repository's utils package.
sys.path[:0] = [str(PROJECT_ROOT), str(ST_NORM_DIR), str(ST_NORM_DIR / 'utils')]

from data import get_dataloader
from models.Wavenet import Wavenet
from tester import forecast, model_inference
from utils.logger import get_logger

MODEL_NAME = 'ST-Norm'


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='Electricity', help='Directory name under datasets/')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--train_val_test_ratio', type=float, nargs=3, default=[0.7, 0.1, 0.2])
    parser.add_argument('--version', type=int)
    parser.add_argument('--model', type=str, default='wavenet')
    parser.add_argument('--mode', choices=['train', 'eval'], default='train')
    parser.add_argument('--snorm', type=int, default=1)
    parser.add_argument('--tnorm', type=int, default=1)
    parser.add_argument('--n_his', type=int, default=16)
    parser.add_argument('--n_pred', type=int, default=3)
    parser.add_argument('--n_layers', type=int, default=4)
    parser.add_argument('--hidden_channels', type=int, default=16)
    args = parser.parse_args()
    if min(args.train_val_test_ratio) <= 0 or not np.isclose(sum(args.train_val_test_ratio), 1):
        parser.error('--train_val_test_ratio requires three positive fractions summing to 1')
    if min(args.n_his, args.n_pred, args.batch_size) < 1:
        parser.error('Window lengths and batch size must be positive')
    return args


def load_data(args):
    return get_dataloader(
        dataset_dir=str(PROJECT_ROOT / 'datasets' / args.dataset),
        train_val_test_ratio=args.train_val_test_ratio,
        input_len=args.n_his,
        output_len=args.n_pred,
        batch_size=args.batch_size,
    )


def version_key(args, version):
    name = (f'{args.model}_s{args.snorm}_t{args.tnorm}_hc{args.hidden_channels}'
            f'_l{args.n_layers}_his{args.n_his}_pred{args.n_pred}_v{version}')
    return name


def log_results(logger, val, test, test_all):
    for i, (va, te) in enumerate(zip(val, test), start=1):
        logger.info(f'Val Step {i} MAPE = {va[0]:.3%}, MAE = {va[1]:.5f}, RMSE = {va[2]:.5f}')
        logger.info('Test Step %d MAE = %.5f, RMSE = %.5f, WMAPE = %.5f', i, *te)
    mae, rmse, wmape = test_all
    logger.info('Test All Steps MAE = %.5f, RMSE = %.5f, WMAPE = %.5f', mae, rmse, wmape)


def train(model, loaders, args, device, logger, target):
    # Keep --version lookups independent of the timestamp in AGCRN-style filenames.
    index = target.parent / f'{version_key(args, args.version or 0)}.txt'
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    scaler = loaders['scaler']
    min_rmse = np.inf
    stop = 0

    for epoch in range(1000):
        model.train()
        train_loss = 0.0
        for x, y in loaders['train_loader']:
            optimizer.zero_grad()
            pred = forecast(model, x, device)
            # The loader standardizes the input value but keeps targets in raw units.
            loss = criterion(pred, scaler.transform(y[..., :1].to(device)))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10)
            optimizer.step()
            train_loss += loss.detach() * x.size(0)

        logger.info('Epoch %d Train MSE = %.5f', epoch, train_loss.item() / len(loaders['train_loader'].dataset))
        if epoch % 10 == 0:
            val, test, test_all = model_inference(model, loaders, device)
            log_results(logger, val, test, test_all)
            total_rmse = val[:, 2].sum()
            if total_rmse < min_rmse:
                torch.save(model.state_dict(), target)
                index.write_text(target.name, encoding='utf-8')
                logger.info('Saved best model to %s (epoch %d, validation RMSE sum %.5f)',
                            target, epoch, total_rmse)
                min_rmse = total_rmse
                stop = 0
            else:
                stop += 1
            if stop == 5:
                logger.info('Early stopping at epoch %d', epoch)
                break

    model.load_state_dict(torch.load(target, map_location=device))
    logger.info('Best results for %s', target)
    log_results(logger, *model_inference(model, loaders, device))


def evaluate(model, loaders, args, device, logger, checkpoint_dir):
    versions = range(6) if args.version is None else [args.version]
    results = []
    for version in versions:
        key = version_key(args, version)
        index = checkpoint_dir / f'{key}.txt'
        if index.is_file():
            target = checkpoint_dir / index.read_text(encoding='utf-8').strip()
        else:
            # Existing runs stored the configuration and version in the filename.
            target = ST_NORM_DIR / 'MODEL' / args.dataset / f'{key}.h5'
        if not target.is_file():
            continue
        logger.info('Loading version %d from %s', version, target)
        model.load_state_dict(torch.load(target, map_location=device))
        scores = model_inference(model, loaders, device)
        log_results(logger, *scores)
        results.append(scores)
    if not results:
        raise FileNotFoundError(f'No matching checkpoint for {args.dataset} in {checkpoint_dir}')
    logger.info('Overall results across %d versions', len(results))
    log_results(logger, *(np.mean(values, axis=0) for values in zip(*results)))


def main():
    args = parse_args()
    now = datetime.now()
    log_dir = PROJECT_ROOT / 'runs' / 'log' / MODEL_NAME / args.dataset
    checkpoint_dir = PROJECT_ROOT / 'runs' / 'checkpoints' / MODEL_NAME / args.dataset
    log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger(log_dir, MODEL_NAME, log_filename=now.strftime('info_%m%d-%H%M.log'))
    logger.info('Arguments: %s', vars(args))
    np.random.seed(1337)
    torch.backends.cudnn.benchmark = True
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    loaders = load_data(args)
    num_nodes = loaders['train_loader'].dataset[0][0].shape[1]
    model = Wavenet(
        device, num_nodes, tnorm_bool=bool(args.tnorm), snorm_bool=bool(args.snorm),
        in_dim=1, out_dim=args.n_pred, channels=args.hidden_channels,
        kernel_size=2, blocks=1, layers=args.n_layers,
    ).to(device)

    if args.mode == 'train':
        for p in model.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
            else:
                nn.init.uniform_(p)
        target = checkpoint_dir / f'{MODEL_NAME}-{args.dataset}-{now:%Y-%m-%d-%H-%M-%S}.pt'
        train(model, loaders, args, device, logger, target)
    else:
        evaluate(model, loaders, args, device, logger, checkpoint_dir)


if __name__ == '__main__':
    main()
