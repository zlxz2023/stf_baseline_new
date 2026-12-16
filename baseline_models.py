"""Graph inputs for the original model trainers."""
from pathlib import Path
from data import load_adj


def spatial_graph(dataset, graph, kind):
    path = Path(dataset.dataset_dir) / graph.get("adj", "adj_mx.pkl")
    matrices = load_adj(str(path), kind)[2]
    n = dataset.data.shape[1]
    if any(a.shape != (n, n) for a in matrices):
        raise ValueError(f"{path} must match the {n} nodes in data.csv")
    return matrices


