import os
import sys
from argparse import ArgumentParser
from pathlib import Path
from types import ModuleType

# Keep the bundled BasicTS first, and expose the repository package used by
# EasyTorch when it imports root-relative configuration paths from README.
DFDGCN_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(DFDGCN_ROOT), str(PROJECT_ROOT)]
import torch

class _DisabledSummaryWriter:
    def __init__(self, *args, **kwargs):
        pass

    def __getattr__(self, name):
        return lambda *args, **kwargs: None

# EasyTorch imports SummaryWriter at startup. DFDGCN does not use TensorBoard.
tensorboard_module = ModuleType("torch.utils.tensorboard")
tensorboard_module.SummaryWriter = _DisabledSummaryWriter
sys.modules["torch.utils.tensorboard"] = tensorboard_module
torch.utils.tensorboard = tensorboard_module

from basicts import launch_training

torch.set_num_threads(1) # aviod high cpu avg usage


def parse_args():
    parser = ArgumentParser(description="Run time series forecasting model in BasicTS framework!")
    parser.add_argument("-c", "--cfg", default="examples/DFDGCN/DFDGCN_PEMS08.py", help="training config")
    parser.add_argument("--gpus", default="0", help="visible gpus")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()

    launch_training(args.cfg, args.gpus)
