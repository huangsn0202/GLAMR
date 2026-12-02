# -*- coding: utf-8 -*-
"""Weibo21 9:1 实验、数据和模型超参数。"""

from pathlib import Path


MODEL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(r"D:\SR_and_plos")
TABLE_PATH = PROJECT_ROOT / "Text_Image_data" / "weibo21" / "all_text_with_split_9_1.xlsx"
FEATURE_DIR = PROJECT_ROOT / "feature-ei" / "Weibo21"
OUTPUT_DIR = MODEL_DIR / "outputs"

ID_COL = 0
LABEL_COL = 5
SPLIT_COL = 6

FEATURE_DIM = 768
IMAGE_PATCH_COUNT = 196
NUM_CLASSES = 2

NUM_HEADS = 8
INIT_HIDDEN_DIM = 768
POLICY_HIDDEN_DIM = 256
VALUE_HIDDEN_DIM = 256
DROPOUT = 0.10
MAX_REASONING_STEPS = 6

ACTION_TEXT = 0
ACTION_IMAGE = 1
ACTION_CROSS = 2
ACTION_STOP = 3
NUM_ACTIONS = 4
ACTION_COSTS = (1.0, 1.0, 2.0, 0.0)

GAMMA = 1.0
LAMBDA_COST = 0.0
LAMBDA_INIT = 0.10
LAMBDA_RL = 0.50
LAMBDA_VALUE = 0.50
LAMBDA_ENTROPY = 0.02

SEED = 42
MULTI_SEEDS = tuple(range(42, 52))
EPOCHS = 30
WARMUP_EPOCHS = 2
BATCH_SIZE = 16
NUM_WORKERS = 4
LR = 1e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP_NORM = 5.0
USE_AMP = True


def model_kwargs() -> dict:
    return {
        "feature_dim": FEATURE_DIM,
        "num_classes": NUM_CLASSES,
        "num_heads": NUM_HEADS,
        "init_hidden_dim": INIT_HIDDEN_DIM,
        "policy_hidden_dim": POLICY_HIDDEN_DIM,
        "value_hidden_dim": VALUE_HIDDEN_DIM,
        "dropout": DROPOUT,
        "max_steps": MAX_REASONING_STEPS,
        "gamma": GAMMA,
        "lambda_cost": LAMBDA_COST,
        "lambda_value": LAMBDA_VALUE,
        "lambda_entropy": LAMBDA_ENTROPY,
        "action_costs": ACTION_COSTS,
    }
