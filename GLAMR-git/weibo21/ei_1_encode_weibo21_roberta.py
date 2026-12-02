# -*- coding: utf-8 -*-
"""在 Weibo21 的 9:1 训练集上微调 RoBERTa，随后覆盖全部文本特征。

训练阶段仅使用表格中 split=train 的样本和标签；不使用测试集选模。
完成固定 10 个 epoch 后，直接使用第 10 个 epoch 的编码器对全部样本编码。
特征文件名与 ei_1_encode_weibo21_roberta.py 完全一致。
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
from transformers import AutoModel, AutoTokenizer

import ei_1_encode_weibo21_roberta as base


LABEL_COL = 5
SPLIT_COL = 6
TRAIN_EPOCHS = 10
DEFAULT_TRAIN_BATCH_SIZE = 16
DEFAULT_ENCODE_BATCH_SIZE = 32
DEFAULT_LEARNING_RATE = 2e-5
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_MAX_GRAD_NORM = 1.0
DEFAULT_CLASSIFIER_DROPOUT = 0.1


@dataclass(frozen=True)
class LabeledTextSample:
    sample_id: str
    text: str
    label: int
    split: str
    row_number: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="用 Weibo21 9:1 训练集微调 RoBERTa 10 epoch，再覆盖全部文本特征"
    )
    parser.add_argument("--train-batch-size", type=int, default=DEFAULT_TRAIN_BATCH_SIZE)
    parser.add_argument("--encode-batch-size", type=int, default=DEFAULT_ENCODE_BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--max-grad-norm", type=float, default=DEFAULT_MAX_GRAD_NORM)
    parser.add_argument("--classifier-dropout", type=float, default=DEFAULT_CLASSIFIER_DROPOUT)
    parser.add_argument("--max-length", type=int, default=base.MAX_LENGTH)
    parser.add_argument("--seed", type=int, default=base.DEFAULT_SEED)
    parser.add_argument("--device", type=str, default=None, help="例如 cuda、cuda:0 或 cpu")
    parser.add_argument("--no-amp", action="store_true", help="关闭 CUDA 混合精度")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="只检查表格、划分和标签，不加载模型、不训练、不写特征",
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


def read_labeled_samples() -> list[LabeledTextSample]:
    frame = pd.read_excel(
        base.TABLE_PATH,
        sheet_name=0,
        engine="openpyxl",
        dtype=str,
        keep_default_na=False,
    )
    if frame.empty or frame.shape[1] <= SPLIT_COL:
        raise ValueError(f"9:1 划分表为空或列数不足：shape={frame.shape}")

    samples: list[LabeledTextSample] = []
    observed: set[str] = set()
    for row_number, row in enumerate(frame.itertuples(index=False, name=None), start=2):
        sample_id = base.normalize_id(row[base.ID_COL], row_number)
        if sample_id in observed:
            raise ValueError(f"重复 id：{sample_id}")
        observed.add(sample_id)
        samples.append(
            LabeledTextSample(
                sample_id=sample_id,
                text=base.normalize_text(row[base.TEXT_COL]),
                label=parse_label(row[LABEL_COL], row_number),
                split=normalize_split(row[SPLIT_COL], row_number),
                row_number=row_number,
            )
        )

    if not samples:
        raise ValueError("9:1 划分表没有样本")
    train_count = sum(sample.split == "train" for sample in samples)
    test_count = len(samples) - train_count
    if train_count == 0 or test_count == 0:
        raise ValueError(f"训练集或测试集为空：train={train_count}, test={test_count}")
    return samples


class TextTrainDataset(Dataset):
    def __init__(self, samples: Sequence[LabeledTextSample]) -> None:
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> LabeledTextSample:
        return self.samples[index]


class TextTrainCollator:
    def __init__(self, tokenizer, max_length: int) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, samples: Sequence[LabeledTextSample]) -> dict[str, Tensor]:
        empty_replacement = self.tokenizer.unk_token or "empty"
        texts = [sample.text if sample.text else empty_replacement for sample in samples]
        tokenized = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        tokenized["labels"] = torch.tensor([sample.label for sample in samples], dtype=torch.long)
        return tokenized


class RobertaBinaryClassifier(nn.Module):
    def __init__(self, encoder: nn.Module, dropout: float) -> None:
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(base.HIDDEN_SIZE, 2)

    def forward(self, model_inputs: dict[str, Tensor]) -> Tensor:
        hidden = self.encoder(**model_inputs, return_dict=True).last_hidden_state
        if hidden.ndim != 3 or hidden.shape[2] != base.HIDDEN_SIZE:
            raise ValueError(f"RoBERTa 输出 shape 非法：{tuple(hidden.shape)}")
        return self.classifier(self.dropout(hidden[:, 0]))


def train_encoder(
    encoder: nn.Module,
    tokenizer,
    train_samples: Sequence[LabeledTextSample],
    device: torch.device,
    batch_size: int,
    max_length: int,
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
        TextTrainDataset(train_samples),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
        pin_memory=device.type == "cuda",
        drop_last=False,
        collate_fn=TextTrainCollator(tokenizer, max_length),
    )
    module = RobertaBinaryClassifier(encoder, classifier_dropout).to(device)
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
            labels = batch.pop("labels").to(device, non_blocking=True)
            model_inputs = {
                name: tensor.to(device, non_blocking=True) for name, tensor in batch.items()
            }
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                logits = module(model_inputs)
                loss = F.cross_entropy(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(module.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()

            batch_size_now = labels.shape[0]
            loss_sum += float(loss.detach()) * batch_size_now
            correct += int((logits.detach().argmax(dim=1) == labels).sum())
            seen += batch_size_now
        print(
            f"[RoBERTa 训练] epoch {epoch}/{TRAIN_EPOCHS} "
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
    if args.train_batch_size < 1 or args.encode_batch_size < 1:
        raise ValueError("train-batch-size 和 encode-batch-size 必须 >=1")
    if args.max_length < 3:
        raise ValueError("max-length 必须 >=3")
    if args.learning_rate <= 0 or args.weight_decay < 0 or args.max_grad_norm <= 0:
        raise ValueError("learning-rate/max-grad-norm 必须 >0，weight-decay 必须 >=0")
    if not 0.0 <= args.classifier_dropout < 1.0:
        raise ValueError("classifier-dropout 必须在 [0, 1) 内")
    if not base.TABLE_PATH.is_file() or not base.MODEL_DIR.is_dir():
        raise FileNotFoundError(f"缺少 9:1 划分表或本地模型：{base.TABLE_PATH}；{base.MODEL_DIR}")

    set_seed(args.seed)
    samples = read_labeled_samples()
    train_samples = [sample for sample in samples if sample.split == "train"]
    test_count = len(samples) - len(train_samples)
    all_base_samples = [
        base.Sample(sample.sample_id, sample.text, sample.row_number) for sample in samples
    ]
    output_paths = [
        path
        for sample in all_base_samples
        for path in (base.global_path(sample.sample_id), base.local_path(sample.sample_id))
    ]
    base.assert_outputs_unlocked(output_paths)
    print(
        f"全部样本={len(samples)}，train={len(train_samples)}，test={test_count}，"
        f"训练 epoch={TRAIN_EPOCHS}，目标文本特征均未被占用"
    )
    if args.validate_only:
        print("检查通过；未加载模型、未训练、未写入特征。")
        return

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 CUDA，但当前 PyTorch 无法使用 CUDA")
    amp_enabled = device.type == "cuda" and not args.no_amp

    tokenizer = AutoTokenizer.from_pretrained(str(base.MODEL_DIR), local_files_only=True)
    encoder = AutoModel.from_pretrained(str(base.MODEL_DIR), local_files_only=True).to(device)
    hidden_size = getattr(encoder.config, "hidden_size", None)
    if hidden_size is None or int(hidden_size) != base.HIDDEN_SIZE:
        raise ValueError(f"RoBERTa hidden_size={hidden_size}，期望={base.HIDDEN_SIZE}")

    train_encoder(
        encoder=encoder,
        tokenizer=tokenizer,
        train_samples=train_samples,
        device=device,
        batch_size=args.train_batch_size,
        max_length=args.max_length,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        classifier_dropout=args.classifier_dropout,
        seed=args.seed,
        amp_enabled=amp_enabled,
    )

    print(
        f"使用第 {TRAIN_EPOCHS} 个 epoch 的编码器编码全部 {len(all_base_samples)} 个样本；"
        f"将覆盖 {base.OUTPUT_DIR} 中同名文本特征。"
    )
    encoder.eval()
    base.encode(
        samples=all_base_samples,
        tokenizer=tokenizer,
        model=encoder,
        device=device,
        batch_size=args.encode_batch_size,
        max_length=args.max_length,
        amp_enabled=amp_enabled,
    )
    base.final_check(all_base_samples)
    print("RoBERTa 微调和全量文本特征覆盖完成；未保存模型参数。")


if __name__ == "__main__":
    main()
