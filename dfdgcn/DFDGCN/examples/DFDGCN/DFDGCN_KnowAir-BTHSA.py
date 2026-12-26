import os
import sys

# TODO: remove it when basicts can be installed by pip
sys.path.append(os.path.abspath(__file__ + "/../../.."))
from easydict import EasyDict
from basicts.archs import DFDGCN
from basicts.losses import masked_mae
from dfdgcn_data import DFDGCNRunner, DATASETS_DIR, RUNS_DIR, load_supports


CFG = EasyDict()

# ================= general ================= #
CFG.DESCRIPTION = "DFDGCN model configuration"
CFG.RUNNER = DFDGCNRunner
CFG.DATASET_NAME = "KnowAir-BTHSA"
CFG.DATASET_TYPE = "Traffic flow"
CFG.DATASET_INPUT_LEN = 72
CFG.DATASET_OUTPUT_LEN = 72
CFG.DATASET_DIR = str(DATASETS_DIR / CFG.DATASET_NAME)
CFG.TRAIN_VAL_TEST_RATIO = [0.7, 0.1, 0.2]
CFG.GPU_NUM = 1

# ================= environment ================= #
CFG.ENV = EasyDict()
CFG.ENV.SEED = 1
CFG.ENV.CUDNN = EasyDict()
CFG.ENV.CUDNN.ENABLED = True

# ================= model ================= #
CFG.MODEL = EasyDict()
CFG.MODEL.NAME = "DFDGCN"
CFG.MODEL.ARCH = DFDGCN
CFG.MODEL.PARAM = {

    "num_nodes": 228,
    "supports": load_supports(CFG.DATASET_DIR),
    "dropout": 0.3,
    "gcn_bool": True,
    "addaptadj": True,
    "aptinit": None,
    "in_dim": 2,
    "out_dim": CFG.DATASET_OUTPUT_LEN,
    "residual_channels": 32,
    "dilation_channels": 32,
    "skip_channels": 256,
    "end_channels": 512,
    "kernel_size": 2,
    "blocks": 4,
    "layers": 2,
    "a": 10,
    "seq_len": CFG.DATASET_INPUT_LEN,
    "affine": False,
    "fft_emb": 10,
    "identity_emb": 10,
    "hidden_emb": 30,
    "subgraph": 20
}
CFG.MODEL.FORWARD_FEATURES = [0, 1,2]
CFG.MODEL.TARGET_FEATURES = [0]

# ================= optim ================= #
CFG.TRAIN = EasyDict()
CFG.TRAIN.LOSS = masked_mae
CFG.TRAIN.OPTIM = EasyDict()
CFG.TRAIN.OPTIM.TYPE = "Adam"
CFG.TRAIN.OPTIM.PARAM = {
    "lr": 0.002,
    "weight_decay": 1.0e-5,
    'eps':1.0e-8
}
CFG.TRAIN.LR_SCHEDULER = EasyDict()
CFG.TRAIN.LR_SCHEDULER.TYPE = "MultiStepLR"
CFG.TRAIN.LR_SCHEDULER.PARAM = {
    "milestones": [1, 50, 100, 150, 180],
    "gamma": 0.5
}

# ================= train ================= #
CFG.TRAIN.CLIP_GRAD_PARAM = {
    "max_norm": 5.0
}
CFG.TRAIN.NUM_EPOCHS = 200
CFG.TRAIN.CKPT_SAVE_DIR = str(RUNS_DIR / "checkpoints" / CFG.MODEL.NAME / CFG.DATASET_NAME)
CFG.TRAIN.NULL_VAL = float('nan')
# Shared batch size and worker count for all three splits.
CFG.TRAIN.DATA = EasyDict()
CFG.TRAIN.DATA.BATCH_SIZE = 64
CFG.TRAIN.DATA.SHUFFLE = True
CFG.TRAIN.DATA.NUM_WORKERS = 0

CFG.VAL = EasyDict()
CFG.VAL.INTERVAL = 1
CFG.TEST = EasyDict()
CFG.TEST.INTERVAL = 1
