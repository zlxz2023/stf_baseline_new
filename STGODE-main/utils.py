import numpy as np
import torch


def semantic_graph(train_data, steps_per_day=288, sigma1=0.1, thres1=0.6):
    try:
        from fastdtw import fastdtw
    except ImportError as exc:
        raise ImportError('STGODE requires fastdtw or graph.semantic (training-only adjacency .npy)') from exc

    nodes = train_data.shape[1]
    days = len(train_data) // steps_per_day
    if not days:
        raise ValueError("STGODE needs a complete training day")
    profiles = train_data[:days * steps_per_day, :, 0].reshape(days, steps_per_day, nodes).mean(axis=0).T
    distances = np.zeros((nodes, nodes))
    for i in range(nodes):
        for j in range(i):
            distance = fastdtw(profiles[i], profiles[j], radius=6)[0]
            distances[i, j] = distances[j, i] = distance
    z = (distances - distances.mean()) / (distances.std() or 1)
    semantic = (np.exp(-z ** 2 / sigma1 ** 2) > thres1).astype(float)

    return semantic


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


