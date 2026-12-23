import numpy as np
import torch

from math_utils import MAE, MAPE, RMSE
from utils.metric import metric


def forecast(model, x, device):
    # WaveNet predicts one horizon per output position. Use the latest window.
    return model(x[..., :1].to(device))[..., -1:]


@torch.no_grad()
def predict_split(model, loader, scaler, device):
    targets, predictions = [], []
    for x, y in loader:
        pred = forecast(model, x, device)
        predictions.append(scaler.inverse_transform(pred).cpu())
        targets.append(y[..., :1])
    return torch.cat(predictions), torch.cat(targets)


def model_inference(model, loaders, device):
    model.eval()
    scaler = loaders['scaler']
    predicted, actual = predict_split(model, loaders['val_loader'], scaler, device)
    val = np.array([
        [MAPE(y, p), MAE(y, p), RMSE(y, p)]
        for y, p in zip(actual.numpy().swapaxes(0, 1), predicted.numpy().swapaxes(0, 1))
    ])

    predicted, actual = predict_split(model, loaders['test_loader'], scaler, device)
    test = np.array([
        metric(predicted[:, i], actual[:, i]) for i in range(predicted.size(1))
    ])
    return val, test, metric(predicted, actual)


