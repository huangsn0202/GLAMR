# -*- coding: utf-8 -*-
"""基于标签分层、固定随机种子42，生成 Weibo21 训练/测试=9:1 划分表。"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(r"D:\SR_and_plos")
DATA_DIR = PROJECT_ROOT / "Text_Image_data" / "weibo21"
SOURCE_TABLE = DATA_DIR / "all_text_with_split_cleaned_new.xlsx"
OUTPUT_TABLE = DATA_DIR / "all_text_with_split_9_1.xlsx"

ID_COL = 0
LABEL_COL = 5
SPLIT_COL = 6
SEED = 42
TEST_RATIO = 0.10


def normalize_text(value: object) -> str:
    if value is None:
        return ""
    text = str(value).replace("\x00", " ").strip()
    return "" if text.casefold() in {"", "nan", "none", "null"} else text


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
        raise ValueError(f"第 {row_number} 行 label 必须为 0/1：{value!r}")
    return label


def main() -> None:
    if not SOURCE_TABLE.is_file():
        raise FileNotFoundError(f"找不到原始划分表：{SOURCE_TABLE}")
    frame = pd.read_excel(
        SOURCE_TABLE,
        sheet_name=0,
        engine="openpyxl",
        dtype=str,
        keep_default_na=False,
    )
    if frame.empty or frame.shape[1] <= LABEL_COL:
        raise ValueError(f"数据表为空或列数不足：shape={frame.shape}")

    ids = [normalize_text(value) for value in frame.iloc[:, ID_COL].tolist()]
    if any(not sample_id for sample_id in ids):
        raise ValueError("存在空 id")
    if len(set(ids)) != len(ids):
        raise ValueError("存在重复 id")
    labels = np.asarray(
        [parse_label(value, row_number) for row_number, value in enumerate(frame.iloc[:, LABEL_COL], start=2)],
        dtype=np.int64,
    )
    class_counts = np.bincount(labels, minlength=2)
    if np.any(class_counts < 2):
        raise ValueError(f"每个类别至少需要2个样本：{class_counts.tolist()}")

    indices = np.arange(len(frame), dtype=np.int64)
    train_indices, test_indices = train_test_split(
        indices,
        test_size=TEST_RATIO,
        random_state=SEED,
        shuffle=True,
        stratify=labels,
    )
    split_values = np.full(len(frame), "train", dtype=object)
    split_values[test_indices] = "test"

    if frame.shape[1] <= SPLIT_COL:
        frame.insert(SPLIT_COL, "split", split_values)
    else:
        frame.iloc[:, SPLIT_COL] = split_values

    if len(set(train_indices).intersection(set(test_indices))) != 0:
        raise RuntimeError("训练集和测试集索引发生重叠")
    if len(train_indices) + len(test_indices) != len(frame):
        raise RuntimeError("划分后样本数不守恒")

    temporary = OUTPUT_TABLE.with_name(OUTPUT_TABLE.stem + ".tmp.xlsx")
    try:
        frame.to_excel(temporary, index=False, engine="openpyxl")
        os.replace(temporary, OUTPUT_TABLE)
    finally:
        if temporary.exists():
            temporary.unlink()

    print(f"输出：{OUTPUT_TABLE}")
    print(f"总样本={len(frame)} | train={len(train_indices)} | test={len(test_indices)}")
    for label, name in ((0, "Real"), (1, "Fake")):
        train_count = int(np.sum(labels[train_indices] == label))
        test_count = int(np.sum(labels[test_indices] == label))
        print(f"{name}({label}) | train={train_count} | test={test_count}")


if __name__ == "__main__":
    main()
