# -*- coding: utf-8 -*-
"""两阶段训练和确定性测试。"""

from __future__ import annotations

import random
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from metrics import compute_metrics


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device() -> torch.device:
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def move_batch(batch: dict[str, object], device: torch.device) -> dict[str, object]:
    return {
        key: value.to(device, non_blocking=True) if isinstance(value, Tensor) else value
        for key, value in batch.items()
    }


def autocast_context(device: torch.device, enabled: bool):
    if not enabled:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=True)


def create_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except TypeError:
        return torch.cuda.amp.GradScaler(enabled=enabled)


def train_one_epoch(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    amp_enabled: bool,
    grad_clip_norm: float,
    stage: str,
    lambda_init: float,
    lambda_rl: float,
) -> dict[str, float | dict[str, float]]:
    if stage not in {"warmup", "dynamic"}:
        raise ValueError("stage 必须为 warmup/dynamic")
    model.train()
    scaler = create_scaler(amp_enabled)
    total_loss = 0.0
    total_samples = 0
    y_true: list[int] = []
    y_pred: list[int] = []

    for raw_batch in loader:
        batch = move_batch(raw_batch, device)
        labels = batch["label"].long()
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, amp_enabled):
            if stage == "warmup":
                output = model.forward_warmup(batch)
                loss = output["loss"]
                logits = output["logits"]
            else:
                output = model.forward_dynamic(batch, sample_actions=True, compute_rl=True)
                final_loss = F.cross_entropy(output["logits"], labels)
                initial_loss = F.cross_entropy(output["initial_logits"], labels)
                loss = final_loss + lambda_init * initial_loss + lambda_rl * output["rl_loss"]
                logits = output["logits"]
        if not torch.isfinite(loss):
            raise FloatingPointError(f"训练 loss 出现 NaN/Inf：stage={stage}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()

        batch_size = labels.shape[0]
        total_loss += float(loss.detach()) * batch_size
        total_samples += batch_size
        y_true.extend(labels.detach().cpu().tolist())
        y_pred.extend(torch.argmax(logits.detach(), dim=-1).cpu().tolist())

    return {"loss": total_loss / total_samples, "metrics": compute_metrics(y_true, y_pred)}


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader,
    device: torch.device,
    amp_enabled: bool,
) -> dict[str, float | dict[str, float]]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    y_true: list[int] = []
    y_pred: list[int] = []
    for raw_batch in loader:
        batch = move_batch(raw_batch, device)
        labels = batch["label"].long()
        with autocast_context(device, amp_enabled):
            logits = model(batch)
            loss = F.cross_entropy(logits, labels)
        batch_size = labels.shape[0]
        total_loss += float(loss) * batch_size
        total_samples += batch_size
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(torch.argmax(logits, dim=-1).cpu().tolist())
    return {"loss": total_loss / total_samples, "metrics": compute_metrics(y_true, y_pred)}

