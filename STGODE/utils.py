import hashlib

import numpy as np
import torch
from tqdm import tqdm

from data import get_dataloader, load_adj


def load_data(args):
    return get_dataloader(
        dataset_dir=str(args.dataset_dir),
        train_val_test_ratio=[args.train_ratio, args.valid_ratio, 1 - (args.train_ratio + args.valid_ratio)],
        input_len=args.his_length,
        output_len=args.pred_length,
        batch_size=args.batch_size,
        shuffle=args.shuffle,
        num_workers=args.num_workers,
    )


def semantic_distances(values, steps_per_day, dataset_dir):
    """Compute FastDTW distances on daily profiles from complete training days."""
    days, nodes = len(values) // steps_per_day, values.shape[1]
    if not days:
        raise ValueError('STGODE needs at least one full training day for the semantic graph')
    profiles = values[:days * steps_per_day].reshape(days, steps_per_day, nodes).mean(axis=0).T.copy()
    # Changes in the training split or observations must invalidate the cache.
    key = hashlib.sha256(profiles.tobytes()).hexdigest()[:16]
    cache = dataset_dir / f'stgode_dtw_{steps_per_day}_{key}.npy'
    if cache.exists():
        return np.load(cache)

    from fastdtw import fastdtw

    distances = np.zeros((nodes, nodes))
    for i in tqdm(range(nodes), desc='STGODE FastDTW'):
        for j in range(i + 1, nodes):
            distances[i, j] = distances[j, i] = fastdtw(profiles[i], profiles[j], radius=6)[0]
    np.save(cache, distances)
    return distances


def load_graphs(args, train_dataset):
    _, _, supports = load_adj(str(args.dataset_dir / args.adj), 'raw')
    spatial = supports[0]
    nodes = train_dataset.x_values.shape[1]
    if spatial.shape != (nodes, nodes):
        raise ValueError(f'Expected a {nodes} x {nodes} graph for {args.dataset_dir}')
    # The shared graph already contains edge weights. STGODE uses undirected edges.
    spatial = np.maximum(spatial, spatial.T)
    distances = semantic_distances(train_dataset.x_values, args.steps_per_day, args.dataset_dir)
    z = (distances - distances.mean()) / max(distances.std(), 1e-12)
    semantic = (np.exp(-(z / args.sigma1) ** 2) > args.thres1).astype(np.float32)
    return get_normalized_adj(spatial), get_normalized_adj(semantic)


def get_normalized_adj(A):
    """
    Returns a tensor, the degree normalized adjacency matrix.
    """
    alpha = 0.8
    D = np.array(np.sum(A, axis=1)).reshape((-1,))
    D[D <= 10e-5] = 10e-5    # Prevent infs
    diag = np.reciprocal(np.sqrt(D))
    A_wave = np.multiply(np.multiply(diag.reshape((-1, 1)), A),
                         diag.reshape((1, -1)))
    A_reg = alpha / 2 * (np.eye(A.shape[0]) + A_wave)
    return torch.from_numpy(A_reg.astype(np.float32))
