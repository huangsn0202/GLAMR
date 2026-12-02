# -*- coding: utf-8 -*-
"""在 Weibo21 的 9:1 训练集上微调 ViT，随后覆盖全部图像特征。

训练阶段仅使用表格中 split=train 的样本和标签；不使用测试集选模。
完成固定 10 个 epoch 后，直接使用第 10 个 epoch 的编码器对全部样本编码。
特征文件名与 ei_2_encode_weibo21_vit.py 完全一致。
"""

from __future__ import annotations

import argparse
import gc
import random
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoModel

import ei_2_encode_weibo21_vit as base


LABEL_COL = 5
SPLIT_COL = 6
TRAIN_EPOCHS = 10
DEFAULT_TRAIN_BATCH_SIZE = 8
DEFAULT_ENCODE_BATCH_SIZE = 32
DEFAULT_WORKERS = 4
DEFAULT_LEARNING_RATE = 2e-5
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_MAX_GRAD_NORM = 1.0
DEFAULT_CLASSIFIER_DROPOUT = 0.1


@dataclass(frozen=True)
class LabeledImageSample:
    sample: base.Sample
    label: int
    split: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="用 Weibo21 9:1 训练集微调 ViT 10 epoch，再覆盖全部图像特征"
    )
    parser.add_argument("--train-batch-size", type=int, default=DEFAULT_TRAIN_BATCH_SIZE)
    parser.add_argument("--encode-batch-size", type=int, default=DEFAULT_ENCODE_BATCH_SIZE)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--max-grad-norm", type=float, default=DEFAULT_MAX_GRAD_NORM)
    parser.add_argument("--classifier-dropout", type=float, default=DEFAULT_CLASSIFIER_DROPOUT)
    parser.add_argument("--seed", type=int, default=base.DEFAULT_SEED)
    parser.add_argument("--device", type=str, default=None, help="例如 cuda、cuda:0 或 cpu")
    parser.add_argument("--no-amp", action="store_true", help="关闭 CUDA 混合精度")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="只检查表格、划分、标签和图片映射，不加载模型、不训练、不写特征",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def create_grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def parse_label(value: object, row_number: int) -> int:
    text = base.normalize_text(value).casefold()
    mapping = {
        "0": 0,
        "0.0": 0,
        "real": 0,
        "true": 0,
        "non-rumor": 0,
        "nonrumor": 0,
        "1": 1,
        "1.0": 1,
        "fake": 1,
        "false": 1,
        "rumor": 1,
    }
    if text in mapping:
        return mapping[text]
    try:
        label = int(float(text))
    except Exception as exc:
        raise ValueError(f"第 {row_number} 行 label 无法解析：{value!r}") from exc
    if label not in {0, 1}:
        raise ValueError(f"第 {row_number} 行 label 必须为 0/1：{value!r}")
    return label


def normalize_split(value: object, row_number: int) -> str:
    text = base.normalize_text(value).casefold().replace("_", "").replace("-", "")
    if text in {"train", "training", "trainset", "训练", "训练集"}:
        return "train"
    if text in {"test", "testing", "testset", "测试", "测试集"}:
        return "test"
    raise ValueError(f"第 {row_number} 行 split 无法识别：{value!r}")


def read_labeled_samples() -> list[LabeledImageSample]:
    frame = pd.read_excel(
        base.TABLE_PATH,
        sheet_name=0,
        engine="openpyxl",
        dtype=str,
        keep_default_na=False,
    )
    if frame.empty or frame.shape[1] <= SPLIT_COL:
        raise ValueError(f"9:1 划分表为空或列数不足：shape={frame.shape}")

    samples: list[LabeledImageSample] = []
    observed: set[str] = set()
    for row_number, row in enumerate(frame.itertuples(index=False, name=None), start=2):
        sample_id = base.normalize_id(row[base.ID_COL], row_number)
        if sample_id in observed:
            raise ValueError(f"重复 id：{sample_id}")
        observed.add(sample_id)
        image_name = base.normalize_text(row[base.IMAGE_COL])
        if not image_name:
            raise ValueError(f"第 {row_number} 行图片名为空")
        samples.append(
            LabeledImageSample(
                sample=base.Sample(sample_id, image_name, row_number),
                label=parse_label(row[LABEL_COL], row_number),
                split=normalize_split(row[SPLIT_COL], row_number),
            )
        )

    if not samples:
        raise ValueError("9:1 划分表没有样本")
    train_count = sum(item.split == "train" for item in samples)
    test_count = len(samples) - train_count
    if train_count == 0 or test_count == 0:
        raise ValueError(f"训练集或测试集为空：train={train_count}, test={test_count}")
    return samples


class ImageTrainDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[base.ResolvedSample],
        labels: dict[str, int],
        mean: Sequence[float],
        std: Sequence[float],
    ) -> None:
        self.feature_dataset = base.ImageFeatureDataset(samples, mean, std)
        self.labels = labels

    def __len__(self) -> int:
        return len(self.feature_dataset)

    def __getitem__(self, index: int) -> dict[str, object]:
        item = self.feature_dataset[index]
        sample_id = str(item["id"])
        item["label"] = self.labels[sample_id]
        return item


def collate_train_batch(items: Sequence[dict[str, object]]) -> dict[str, object]:
    return {
        "ids": [str(item["id"]) for item in items],
        "pixel_values": torch.stack([item["pixel_values"] for item in items]),  # type: ignore[list-item]
        "labels": torch.tensor([int(item["label"]) for item in items], dtype=torch.long),
    }


class VitBinaryClassifier(nn.Module):
    def __init__(self, encoder: nn.Module, dropout: float) -> None:
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(base.HIDDEN_SIZE, 2)

    def forward(self, pixel_values: Tensor) -> Tensor:
        tokens = base.extract_tokens(self.encoder, pixel_values)
        expected = (pixel_values.shape[0], base.PATCH_COUNT + 1, base.HIDDEN_SIZE)
        if tuple(tokens.shape) != expected:
            raise ValueError(f"ViT token shape={tuple(tokens.shape)}，期望={expected}")
        return self.classifier(self.dropout(tokens[:, 0]))


def train_encoder(
    encoder: nn.Module,
    train_samples: Sequence[base.ResolvedSample],
    labels: dict[str, int],
    mean: Sequence[float],
    std: Sequence[float],
    device: torch.device,
    batch_size: int,
    workers: int,
    learning_rate: float,
    weight_decay: float,
    max_grad_norm: float,
    classifier_dropout: float,
    seed: int,
    amp_enabled: bool,
) -> None:
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        ImageTrainDataset(train_samples, labels, mean, std),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
        worker_init_fn=seed_worker,
        drop_last=False,
        collate_fn=collate_train_batch,
    )
    module = VitBinaryClassifier(encoder, classifier_dropout).to(device)
    optimizer = torch.optim.AdamW(
        module.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    scaler = create_grad_scaler(amp_enabled)

    for epoch in range(1, TRAIN_EPOCHS + 1):
        module.train()
        loss_sum = 0.0
        correct = 0
        seen = 0
        for batch in loader:
            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            labels_tensor = batch["labels"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                logits = module(pixel_values)
                loss = F.cross_entropy(logits, labels_tensor)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(module.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()

            batch_size_now = labels_tensor.shape[0]
            loss_sum += float(loss.detach()) * batch_size_now
            correct += int((logits.detach().argmax(dim=1) == labels_tensor).sum())
            seen += batch_size_now
        print(
            f"[ViT 训练] epoch {epoch}/{TRAIN_EPOCHS} "
            f"loss={loss_sum / seen:.6f} accuracy={correct / seen:.6f}"
        )

    # encoder 与 module.encoder 是同一对象；保留最终 epoch 参数，不保存任何 checkpoint。
    encoder.eval()
    del optimizer, scaler, module, loader
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    if args.train_batch_size < 1 or args.encode_batch_size < 1 or args.workers < 0:
        raise ValueError("batch size 必须 >=1，workers 必须 >=0")
    if args.learning_rate <= 0 or args.weight_decay < 0 or args.max_grad_norm <= 0:
        raise ValueError("learning-rate/max-grad-norm 必须 >0，weight-decay 必须 >=0")
    if not 0.0 <= args.classifier_dropout < 1.0:
        raise ValueError("classifier-dropout 必须在 [0, 1) 内")
    if not base.TABLE_PATH.is_file() or not base.IMAGE_DIR.is_dir() or not base.MODEL_DIR.is_dir():
        raise FileNotFoundError(
            f"缺少 9:1 划分表、图片目录或本地模型："
            f"{base.TABLE_PATH}；{base.IMAGE_DIR}；{base.MODEL_DIR}"
        )

    set_seed(args.seed)
    labeled_samples = read_labeled_samples()
    all_samples = [item.sample for item in labeled_samples]
    resolved_samples = base.resolve_samples(all_samples)
    resolved_ids = [sample.sample_id for sample in resolved_samples]
    expected_ids = [sample.sample_id for sample in all_samples]
    if resolved_ids != expected_ids:
        raise RuntimeError("图片解析结果顺序与 9:1 划分表不一致")

    split_by_id = {item.sample.sample_id: item.split for item in labeled_samples}
    labels = {item.sample.sample_id: item.label for item in labeled_samples}
    train_samples = [sample for sample in resolved_samples if split_by_id[sample.sample_id] == "train"]
    test_count = len(resolved_samples) - len(train_samples)
    output_paths = [
        path
        for sample in resolved_samples
        for path in (base.global_path(sample.sample_id), base.local_path(sample.sample_id))
    ]
    base.assert_outputs_unlocked(output_paths)
    print(
        f"全部样本={len(resolved_samples)}，train={len(train_samples)}，test={test_count}，"
        f"训练 epoch={TRAIN_EPOCHS}，图片映射有效且目标图像特征均未被占用"
    )
    if args.validate_only:
        print("检查通过；未加载模型、未训练、未写入特征。")
        return

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 CUDA，但当前 PyTorch 无法使用 CUDA")
    amp_enabled = device.type == "cuda" and not args.no_amp

    processor = AutoImageProcessor.from_pretrained(str(base.MODEL_DIR), local_files_only=True)
    mean, std = base.processor_stats(processor)
    encoder = AutoModel.from_pretrained(str(base.MODEL_DIR), local_files_only=True).to(device)
    hidden_size, patch_size, backend = base.resolve_model_structure(encoder)
    if hidden_size != base.HIDDEN_SIZE or patch_size != base.PATCH_SIZE:
        raise ValueError(
            f"ViT 结构不符：hidden_size={hidden_size}, patch_size={patch_size}；"
            f"期望 {base.HIDDEN_SIZE}/{base.PATCH_SIZE}"
        )
    print(f"ViT backend={backend}，mean={mean}，std={std}")

    train_encoder(
        encoder=encoder,
        train_samples=train_samples,
        labels=labels,
        mean=mean,
        std=std,
        device=device,
        batch_size=args.train_batch_size,
        workers=args.workers,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        classifier_dropout=args.classifier_dropout,
        seed=args.seed,
        amp_enabled=amp_enabled,
    )

    print(
        f"使用第 {TRAIN_EPOCHS} 个 epoch 的编码器编码全部 {len(resolved_samples)} 个样本；"
        f"将覆盖 {base.OUTPUT_DIR} 中同名图像特征。"
    )
    encoder.eval()
    base.encode(
        samples=resolved_samples,
        model=encoder,
        mean=mean,
        std=std,
        device=device,
        batch_size=args.encode_batch_size,
        workers=args.workers,
        amp_enabled=amp_enabled,
    )
    base.final_check(resolved_ids)
    print("ViT 微调和全量图像特征覆盖完成；未保存模型参数。")


if __name__ == "__main__":
    main()
