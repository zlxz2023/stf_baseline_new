"""Adapt the shared STF windows to the original forecasting networks."""
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from data import load_adj


MODELS = {
    "AGCRN": ("AGCRN-master.model.AGCRN", "AGCRN"),
    "D2STGNN": ("D2STGNN-github.models", "D2STGNN"),
    "Graph-WaveNet": ("Graph-WaveNet-master.model", "gwnet"),
    "HimNet": ("HimNet-main.model.HimNet", "HimNet"),
    "ST-Norm": ("ST-Norm-master.models.Wavenet", "Wavenet"),
    "STAEformer": ("STAEformer-main.model.STAEformer", "STAEformer"),
    "STGODE": ("STGODE-main.model", "ODEGCN"),
}


def spatial_graph(dataset, graph, kind):
    path = Path(dataset.dataset_dir) / graph.get("adj", "adj_mx.pkl")
    matrices = load_adj(str(path), kind)[2]
    n = dataset.data.shape[1]
    if any(a.shape != (n, n) for a in matrices):
        raise ValueError(f"{path} must match the {n} nodes in data.csv")
    return matrices


def build_model(name, dataset, device, model_args, graph):
    module, cls = MODELS[name]
    network = getattr(import_module(module), cls)
    n = dataset.data.shape[1]
    history, horizon = dataset.input_len, dataset.output_len
    args = dict(model_args)

    if name == "AGCRN":
        params = dict(rnn_units=64, num_layers=2, embed_dim=10, cheb_k=2,
                      default_graph=True)
        if args.keys() - params.keys():
            raise ValueError(f"Unknown AGCRN options: {args.keys() - params.keys()}")
        params.update(args)
        model = network(SimpleNamespace(num_nodes=n, input_dim=1, output_dim=1,
                                        horizon=horizon, **params))
        for p in model.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
            else:
                nn.init.uniform_(p)
    elif name == "HimNet":
        model = network(num_nodes=n, out_steps=horizon, input_dim=3,
                        output_dim=1, ycov_dim=2, **args)
    elif name == "STAEformer":
        model = network(num_nodes=n, in_steps=history, out_steps=horizon,
                        input_dim=3, output_dim=1, **args)
    elif name == "ST-Norm":
        args.setdefault("snorm_bool", True)
        args.setdefault("tnorm_bool", True)
        model = network(device, n, in_dim=1, out_dim=horizon, **args)
    elif name == "Graph-WaveNet":
        supports = None
        if args.get("gcn_bool", True) and graph.get("use_static", True):
            matrices = spatial_graph(dataset, graph, graph.get("adjtype", "doubletransition"))
            supports = [torch.as_tensor(a, device=device) for a in matrices]
        model = network(device, n, supports=supports, in_dim=2, out_dim=horizon, **args)
    elif name == "D2STGNN":
        params = dict(num_hidden=32, node_hidden=10, time_emb_dim=10, dropout=0.1,
                      k_t=3, k_s=2, gap=3, steps_per_day=288)
        if args.keys() - params.keys():
            raise ValueError(f"Unknown D2STGNN options: {args.keys() - params.keys()}")
        params.update(args)
        if params["gap"] <= 0 or horizon % params["gap"]:
            raise ValueError("D2STGNN output_len must be divisible by gap")
        if history <= 5 * (params["k_t"] - 1):
            raise ValueError("D2STGNN needs input_len > 5 * (k_t - 1)")
        matrices = spatial_graph(dataset, graph, "doubletransition")
        model = network(num_nodes=n, seq_length=history, output_len=horizon,
                        num_feat=1, adjs=[torch.as_tensor(a, device=device) for a in matrices],
                        **params)
    elif name == "STGODE":
        utils = import_module("STGODE-main.utils")
        spatial, = spatial_graph(dataset, graph, "raw")
        if "semantic" in graph:
            semantic = np.load(Path(dataset.dataset_dir) / graph["semantic"])
            if semantic.shape != (n, n):
                raise ValueError(f"STGODE semantic graph must be {n} by {n}")
        else:
            semantic = utils.semantic_graph(dataset.data, **args)
        model = network(n, 3, history, horizon, utils.get_normalized_adj(spatial).to(device),
                        utils.get_normalized_adj(semantic).to(device))
    return model.to(device)


def forecast(name, model, x, y, step):
    """Return prediction and target in standardized [batch, horizon, nodes, 1]."""
    target = y[..., :1]
    if name == "AGCRN":
        pred = model(x[..., :1], None)
    elif name == "HimNet":
        pred = model(x, y[..., 1:3], target if model.training else None, step)
    elif name == "Graph-WaveNet":
        pred = model(x[..., :2].permute(0, 3, 2, 1))[..., -1:]
    elif name == "ST-Norm":
        pred = model(x[..., :1])[..., -1:]
    elif name == "STGODE":
        pred = model(x.transpose(1, 2)).transpose(1, 2).unsqueeze(-1)
    elif name == "D2STGNN":
        pred = model(x).transpose(1, 2).unsqueeze(-1)
    else:
        pred = model(x)
    if pred.shape != target.shape:
        raise ValueError(f"{name}: prediction {pred.shape} vs target {target.shape}")
    return pred, target
