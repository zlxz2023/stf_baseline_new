import torch
from .math_utils import evaluation


@torch.no_grad()
def model_inference(model, inputs):
    model.eval()
    device = next(model.parameters()).device
    scaler = inputs["scaler"]
    results = []
    for split in ("val_loader", "test_loader"):
        predictions, labels = [], []
        for x, y in inputs[split]:
            predictions.append(model(x[..., :1].to(device))[..., -1:].cpu())
            labels.append(y[..., :1])
        results.append(evaluation(torch.cat(labels).numpy(), torch.cat(predictions).numpy(),
                                  {"mean": scaler.mean, "std": scaler.std}))
    return tuple(results)
