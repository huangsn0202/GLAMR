# -*- coding: utf-8 -*-
"""读取 Weibo21 9:1 Excel split，并加载四个离线特征。"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

import config


@dataclass(frozen=True)
class Record:
    sample_id: str
    label: int
    split: str
    row_number: int


def normalize_text(value: object) -> str:
    if value is None:
        return ""
    text = str(value).replace("\x00", " ").strip()
    return "" if text.casefold() in {"", "nan", "none", "null"} else text


def normalize_id(value: object, row_number: int) -> str:
    sample_id = normalize_text(value)
    if not sample_id or any(x in sample_id for x in ("/", "\\")):
        raise ValueError(f"第 {row_number} 行 id 非法：{sample_id!r}")
    return sample_id


def parse_label(value: object, row_number: int) -> int:
    text = normalize_text(value).casefold()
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
        raise ValueError(f"第 {row_number} 行 label 必须为 0/1")
    return label


def normalize_split(value: object, row_number: int) -> str:
    text = normalize_text(value).casefold().replace("_", "").replace("-", "")
    if text in {"train", "training", "trainset", "训练", "训练集"}:
        return "train"
    if text in {"test", "testing", "testset", "测试", "测试集"}:
        return "test"
    raise ValueError(f"第 {row_number} 行 split 无法识别：{value!r}")


def read_records() -> list[Record]:
    if not config.TABLE_PATH.is_file():
        raise FileNotFoundError(
            f"找不到 9:1 划分表：{config.TABLE_PATH}；请先运行 ei_0_split_weibo21_9_1.py"
        )
    frame = pd.read_excel(
        config.TABLE_PATH,
        sheet_name=0,
        engine="openpyxl",
        dtype=str,
        keep_default_na=False,
    )
    if frame.empty or frame.shape[1] <= config.SPLIT_COL:
        raise ValueError(f"主表为空或列数不足：shape={frame.shape}")
    records: list[Record] = []
    observed: set[str] = set()
    for row_number, row in enumerate(frame.itertuples(index=False, name=None), start=2):
        sample_id = normalize_id(row[config.ID_COL], row_number)
        if sample_id in observed:
            raise ValueError(f"重复 id：{sample_id}")
        observed.add(sample_id)
        records.append(
            Record(
                sample_id=sample_id,
                label=parse_label(row[config.LABEL_COL], row_number),
                split=normalize_split(row[config.SPLIT_COL], row_number),
                row_number=row_number,
            )
        )
    if not records:
        raise ValueError("主表没有样本")
    return records


def feature_path(sample_id: str, suffix: str) -> Path:
    return config.FEATURE_DIR / f"{sample_id}_{suffix}.npy"


def load_feature(path: Path, expected: tuple[int | None, ...], name: str) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"缺少 {name}：{path}")
    array = np.load(path, allow_pickle=False)
    shape_ok = array.ndim == len(expected) and all(
        wanted is None or actual == wanted for actual, wanted in zip(array.shape, expected)
    )
    if not shape_ok:
        raise ValueError(f"{name} shape={array.shape}，期望={expected}；{path}")
    array = np.asarray(array, dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} 含 NaN/Inf：{path}")
    return array


class Weibo21Dataset(Dataset):
    def __init__(self, split: str, validate_paths: bool = True) -> None:
        if split not in {"train", "test"}:
            raise ValueError("split 必须为 train/test")
        self.split = split
        self.records = [record for record in read_records() if record.split == split]
        if not self.records:
            raise ValueError(f"{split} 集为空")
        if validate_paths:
            self._validate_paths()

    def _validate_paths(self) -> None:
        missing: list[str] = []
        for record in self.records:
            for suffix in ("text_global", "text_local", "image_global", "image_local"):
                path = feature_path(record.sample_id, suffix)
                if not path.is_file():
                    missing.append(str(path))
                if len(missing) >= 50:
                    break
            if len(missing) >= 50:
                break
        if missing:
            raise FileNotFoundError("特征缺失；前 50 项：\n" + "\n".join(missing))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, object]:
        record = self.records[index]
        sample_id = record.sample_id
        text_local = load_feature(
            feature_path(sample_id, "text_local"), (None, config.FEATURE_DIM), "text_local"
        )
        if text_local.shape[0] < 1:
            raise ValueError(f"text_local 不能为空：id={sample_id}")
        return {
            "id": sample_id,
            "text_global": torch.from_numpy(
                load_feature(
                    feature_path(sample_id, "text_global"), (config.FEATURE_DIM,), "text_global"
                )
            ),
            "text_local": torch.from_numpy(text_local),
            "image_global": torch.from_numpy(
                load_feature(
                    feature_path(sample_id, "image_global"), (config.FEATURE_DIM,), "image_global"
                )
            ),
            "image_local": torch.from_numpy(
                load_feature(
                    feature_path(sample_id, "image_local"),
                    (config.IMAGE_PATCH_COUNT, config.FEATURE_DIM),
                    "image_local",
                )
            ),
            "label": torch.tensor(record.label, dtype=torch.long),
        }

    def summary(self) -> dict[str, int | str]:
        real = sum(record.label == 0 for record in self.records)
        fake = len(self.records) - real
        return {"split": self.split, "samples": len(self.records), "real_0": real, "fake_1": fake}


def collate_features(items: Sequence[dict[str, object]]) -> dict[str, object]:
    lengths = [int(item["text_local"].shape[0]) for item in items]  # type: ignore[union-attr]
    max_length = max(lengths)
    batch_size = len(items)
    text_local = torch.zeros(batch_size, max_length, config.FEATURE_DIM, dtype=torch.float32)
    text_mask = torch.zeros(batch_size, max_length, dtype=torch.bool)
    for index, item in enumerate(items):
        length = lengths[index]
        text_local[index, :length] = item["text_local"]  # type: ignore[index]
        text_mask[index, :length] = True
    return {
        "id": [str(item["id"]) for item in items],
        "text_global": torch.stack([item["text_global"] for item in items]),  # type: ignore[list-item]
        "text_local": text_local,
        "text_mask": text_mask,
        "image_global": torch.stack([item["image_global"] for item in items]),  # type: ignore[list-item]
        "image_local": torch.stack([item["image_local"] for item in items]),  # type: ignore[list-item]
        "label": torch.stack([item["label"] for item in items]),  # type: ignore[list-item]
    }


def seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def create_dataloaders(
    batch_size: int,
    num_workers: int,
    seed: int,
    pin_memory: bool,
    validate_paths: bool = True,
) -> tuple[DataLoader, DataLoader]:
    train_dataset = Weibo21Dataset("train", validate_paths=validate_paths)
    test_dataset = Weibo21Dataset("test", validate_paths=validate_paths)
    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": num_workers > 0,
        "worker_init_fn": seed_worker,
        "drop_last": False,
        "collate_fn": collate_features,
    }
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        **common,
    )
    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        generator=torch.Generator().manual_seed(seed + 1_000_003),
        **common,
    )
    return train_loader, test_loader
