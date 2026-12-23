from datetime import datetime
from pathlib import Path
import sys
import random
import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm

# Resolve the repository's utils package before STGODE/utils.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from STGODE.args import PROJECT_ROOT, parse_args
from STGODE.model import ODEGCN
from STGODE.utils import load_data, load_graphs
from STGODE.eval import masked_mae_np, masked_mape_np, masked_rmse_np
from utils.logger import get_logger
from utils.metric import metric

MODEL_NAME = 'STGODE'


def prepare_batch(inputs, targets, device):
    # Shared loader uses [batch, time, node, feature]. Predict only the value channel.
    return inputs.transpose(1, 2).to(device), targets[..., 0].transpose(1, 2).to(device)


def train(loader, model, optimizer, criterion, scaler, device):
    batch_loss = 0
    for idx, (inputs, targets) in enumerate(tqdm(loader)):
        model.train()
        optimizer.zero_grad()

        inputs, targets = prepare_batch(inputs, targets, device)
        outputs = model(inputs)
        loss = criterion(outputs, scaler.transform(targets))
        loss.backward()
        optimizer.step()

        batch_loss += loss.detach().cpu().item() 
    return batch_loss / (idx + 1)


@torch.no_grad()
def eval(loader, model, scaler, device):
    batch_rmse_loss = 0  
    batch_mae_loss = 0
    batch_mape_loss = 0
    for idx, (inputs, targets) in enumerate(tqdm(loader)):
        model.eval()

        inputs, targets = prepare_batch(inputs, targets, device)
        out_unnorm = scaler.inverse_transform(model(inputs)).cpu().numpy()
        target_unnorm = targets.cpu().numpy()

        mae_loss = masked_mae_np(target_unnorm, out_unnorm, 0)
        rmse_loss = masked_rmse_np(target_unnorm, out_unnorm, 0)
        mape_loss = masked_mape_np(target_unnorm, out_unnorm, 0)
        batch_rmse_loss += rmse_loss
        batch_mae_loss += mae_loss
        batch_mape_loss += mape_loss

    return batch_rmse_loss / (idx + 1), batch_mae_loss / (idx + 1), batch_mape_loss / (idx + 1)


@torch.no_grad()
def test(loader, model, scaler, device):
    model.eval()
    predictions, labels = [], []
    for inputs, targets in tqdm(loader):
        inputs, targets = prepare_batch(inputs, targets, device)
        predictions.append(scaler.inverse_transform(model(inputs)).cpu())
        labels.append(targets.cpu())

    # Score the entire split in original units, with horizons on the last axis.
    pred = torch.cat(predictions, dim=0)
    real = torch.cat(labels, dim=0)
    steps = [metric(pred[..., i], real[..., i]) for i in range(pred.size(-1))]
    return steps, metric(pred, real)


def main(args):
    # random seed
    seed = 2
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    random.seed(seed)

    device = torch.device('cuda:'+str(args.num_gpu)) if torch.cuda.is_available() else torch.device('cpu')

    now = datetime.now()
    log_dir = PROJECT_ROOT / 'runs' / 'log' / MODEL_NAME / args.filename
    checkpoint_dir = PROJECT_ROOT / 'runs' / 'checkpoints' / MODEL_NAME / args.filename
    log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_path = checkpoint_dir / f'{MODEL_NAME}-{args.filename}-{now:%Y-%m-%d-%H-%M-%S}.pt'
    logger = get_logger(log_dir, MODEL_NAME, log_filename=now.strftime('info_%m%d-%H%M.log'))
    logger.info('Arguments: %s', vars(args))
    logger.info('Device: %s', device)

    loaders = load_data(args)
    train_loader = loaders['train_loader']
    valid_loader = loaders['val_loader']
    test_loader = loaders['test_loader']
    scaler = loaders['scaler']
    spatial, semantic = load_graphs(args, train_loader.dataset)
    _, num_nodes, num_features = train_loader.dataset.data.shape
    net = ODEGCN(num_nodes=num_nodes,
                 num_features=num_features,
                 num_timesteps_input=args.his_length,
                 num_timesteps_output=args.pred_length,
                 A_sp_hat=spatial.to(device),
                 A_se_hat=semantic.to(device)).to(device)
    lr = args.lr
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr)
    criterion = nn.SmoothL1Loss()

    best_valid_rmse = float('inf')
    scheduler = StepLR(optimizer, step_size=50, gamma=0.5)

    best_epoch = None
    for epoch in range(1, args.epochs + 1):
        logger.info('Epoch %d/%d', epoch, args.epochs)
        loss = train(train_loader, net, optimizer, criterion, scaler, device)
        train_rmse, train_mae, train_mape = eval(train_loader, net, scaler, device)
        valid_rmse, valid_mae, valid_mape = eval(valid_loader, net, scaler, device)
        logger.info('Train Loss = %.5f, RMSE = %.5f, MAE = %.5f, MAPE = %.5f',
                    loss, train_rmse, train_mae, train_mape)
        logger.info('Validation RMSE = %.5f, MAE = %.5f, MAPE = %.5f',
                    valid_rmse, valid_mae, valid_mape)

        if valid_rmse < best_valid_rmse:
            best_valid_rmse = valid_rmse
            best_epoch = epoch
            torch.save(net.state_dict(), best_path)
            logger.info('Saved best model to %s', best_path)
        scheduler.step()

    if best_epoch is None:
        raise RuntimeError('No best model saved. Check epochs and validation RMSE.')
    net.load_state_dict(torch.load(best_path, map_location=device))
    logger.info('Testing best model from epoch %d (validation RMSE = %.5f): %s',
                best_epoch, best_valid_rmse, best_path)
    steps, overall = test(test_loader, net, scaler, device)
    for i, (mae, rmse, wmape) in enumerate(steps, start=1):
        logger.info('Test Step %d MAE = %.5f, RMSE = %.5f, WMAPE = %.5f', i, mae, rmse, wmape)
    logger.info('Test All Steps MAE = %.5f, RMSE = %.5f, WMAPE = %.5f', *overall)


if __name__ == '__main__':
    main(parse_args())
