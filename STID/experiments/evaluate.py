import os
import sys
from types import ModuleType
sys.path.append(os.path.abspath(__file__ + '/../..'))
from argparse import ArgumentParser

import torch


class _DisabledSummaryWriter:
    def __init__(self, *args, **kwargs):
        pass

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


# Install before importing BasicTS/EasyTorch to avoid TensorBoard/TensorFlow startup.
tensorboard_module = ModuleType("torch.utils.tensorboard")
tensorboard_module.SummaryWriter = _DisabledSummaryWriter
sys.modules["torch.utils.tensorboard"] = tensorboard_module
torch.utils.tensorboard = tensorboard_module

import basicts


def parse_args():
    parser = ArgumentParser(description="Evaluate time series forecasting model in BasicTS framework!")
    parser.add_argument("-cfg", "--config", default="examples/complete_config.py", help="training config")
    parser.add_argument("-ckpt", "--checkpoint", default="")
    parser.add_argument("-g", "--gpus", default="0")
    parser.add_argument("-d", "--device_type", default="gpu")
    parser.add_argument("-b", "--batch_size", type=int, default=None)
    
    return parser.parse_args()

if __name__ == '__main__':

    args = parse_args()

    basicts.launch_evaluation(cfg=args.config, ckpt_path=args.checkpoint, device_type=args.device_type, gpus=args.gpus, batch_size=args.batch_size)
