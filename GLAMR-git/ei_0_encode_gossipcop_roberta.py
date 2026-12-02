# -*- coding: utf-8 -*-
"""使用本地 roberta-base 提取 GossipCop 文本全局/局部特征。"""

from __future__ import annotations

import argparse
import gc
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer


PROJECT_ROOT = Path(r"D:\SR_and_plos")
TABLE_PATH = PROJECT_ROOT / "Text_Image_data" / "gossipcop" / "gossipcop_all_data.xlsx"
MODEL_DIR = PROJECT_ROOT / "pretrained_models" / "roberta-base"
OUTPUT_DIR = PROJECT_ROOT / "feature-ei" / "GossipCop"

ID_COL = 0
TEXT_COL = 3
HIDDEN_SIZE = 768
MAX_LENGTH = 300
DEFAULT_BATCH_SIZE = 32
DEFAULT_SEED = 42


@dataclass(frozen=True)
class Sample:
    sample_id: str
    text: str
    row_number: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GossipCop RoBERTa 全局/局部特征编码")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--workers", type=int, default=0, help="保留统一命令行接口；文本批编码不使用 DataLoader")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_text(value: object) -> str:
    if value is None:
        return ""
    text = str(value).replace("\x00", " ").strip()
    return "" if text.casefold() in {"", "nan", "none", "null"} else text


def normalize_id(value: object, row_number: int) -> str:
    sample_id = normalize_text(value)
    if not sample_id or sample_id in {".", ".."} or any(x in sample_id for x in ("/", "\\")):
        raise ValueError(f"第 {row_number} 行 id 非法：{sample_id!r}")
    return sample_id


def read_samples(limit: Optional[int]) -> list[Sample]:
    frame = pd.read_excel(
        TABLE_PATH, sheet_name=0, engine="openpyxl", dtype=str, keep_default_na=False
    )
    if frame.empty or frame.shape[1] <= TEXT_COL:
        raise ValueError(f"主表为空或列数不足：shape={frame.shape}")
    samples: list[Sample] = []
    observed: set[str] = set()
    for row_number, row in enumerate(frame.itertuples(index=False, name=None), start=2):
        sample_id = normalize_id(row[ID_COL], row_number)
        if sample_id in observed:
            raise ValueError(f"重复 id：{sample_id}")
        observed.add(sample_id)
        samples.append(Sample(sample_id, normalize_text(row[TEXT_COL]), row_number))
        if limit is not None and len(samples) >= limit:
            break
    if not samples:
        raise ValueError("没有读取到样本")
    return samples


def chunks(items: Sequence[Sample], size: int) -> Iterable[Sequence[Sample]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def global_path(sample_id: str) -> Path:
    return OUTPUT_DIR / f"{sample_id}_text_global.npy"


def local_path(sample_id: str) -> Path:
    return OUTPUT_DIR / f"{sample_id}_text_local.npy"


def valid_feature(path: Path, kind: str) -> bool:
    if not path.is_file():
        return False
    try:
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        shape_ok = (
            tuple(array.shape) == (HIDDEN_SIZE,)
            if kind == "global"
            else array.ndim == 2 and array.shape[0] >= 1 and array.shape[1] == HIDDEN_SIZE
        )
        return bool(shape_ok and np.issubdtype(array.dtype, np.floating) and np.isfinite(array).all())
    except Exception:
        return False


def sample_complete(sample: Sample) -> bool:
    return valid_feature(global_path(sample.sample_id), "global") and valid_feature(
        local_path(sample.sample_id), "local"
    )


def atomic_save(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, np.asarray(array, dtype=np.float32), allow_pickle=False)
    os.replace(temporary, path)


@torch.inference_mode()
def encode(
    samples: Sequence[Sample],
    tokenizer,
    model: torch.nn.Module,
    device: torch.device,
    batch_size: int,
    max_length: int,
    amp_enabled: bool,
) -> None:
    total_batches = (len(samples) + batch_size - 1) // batch_size
    empty_replacement = tokenizer.unk_token or "empty"
    for batch_index, batch in enumerate(chunks(samples, batch_size), start=1):
        texts = [sample.text if sample.text else empty_replacement for sample in batch]
        tokenized = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_special_tokens_mask=True,
            return_tensors="pt",
        )
        special_tokens_mask = tokenized.pop("special_tokens_mask")
        attention_mask_cpu = tokenized["attention_mask"]
        model_inputs = {name: tensor.to(device, non_blocking=True) for name, tensor in tokenized.items()}
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=amp_enabled,
        ):
            hidden = model(**model_inputs, return_dict=True).last_hidden_state
        if hidden.ndim != 3 or hidden.shape[0] != len(batch) or hidden.shape[2] != HIDDEN_SIZE:
            raise ValueError(f"RoBERTa 输出 shape 非法：{tuple(hidden.shape)}")
        hidden_cpu = hidden.float().cpu()
        for index, sample in enumerate(batch):
            global_array = hidden_cpu[index, 0].numpy().astype(np.float32, copy=False)
            content_mask = attention_mask_cpu[index].bool() & ~special_tokens_mask[index].bool()
            local_array = hidden_cpu[index, content_mask].numpy().astype(np.float32, copy=False)
            if local_array.shape[0] < 1:
                raise ValueError(f"id={sample.sample_id} 去除特殊标记后没有文本 token")
            atomic_save(global_path(sample.sample_id), global_array)
            atomic_save(local_path(sample.sample_id), local_array)
        if batch_index % 20 == 0 or batch_index == total_batches:
            print(f"[RoBERTa] batch {batch_index}/{total_batches}")


def final_check(samples: Sequence[Sample]) -> None:
    invalid = [sample.sample_id for sample in samples if not sample_complete(sample)]
    if invalid:
        raise RuntimeError(f"存在 {len(invalid)} 个无效样本，示例：{invalid[:20]}")


def main() -> None:
    args = parse_args()
    if args.batch_size < 1 or args.max_length < 3:
        raise ValueError("batch-size 必须 >=1，max-length 必须 >=3")
    if args.limit is not None and args.limit < 1:
        raise ValueError("limit 必须 >=1")
    if not TABLE_PATH.is_file() or not MODEL_DIR.is_dir():
        raise FileNotFoundError(f"缺少主表或模型：{TABLE_PATH}；{MODEL_DIR}")
    set_seed(args.seed)
    samples = read_samples(args.limit)
    pending = samples if args.overwrite else [sample for sample in samples if not sample_complete(sample)]
    print(f"样本={len(samples)}，待编码={len(pending)}，输出={OUTPUT_DIR}")
    if args.validate_only:
        print(f"已有完整特征={len(samples) - len(pending)}/{len(samples)}")
        return
    if not pending:
        return
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"请求 {device}，但 CUDA 不可用")
    amp_enabled = device.type == "cuda" and not args.no_amp
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True, use_fast=True)
    model = AutoModel.from_pretrained(str(MODEL_DIR), local_files_only=True).to(device).eval()
    if int(model.config.hidden_size) != HIDDEN_SIZE:
        raise ValueError(f"hidden_size={model.config.hidden_size}，期望 {HIDDEN_SIZE}")
    encode(pending, tokenizer, model, device, args.batch_size, args.max_length, amp_enabled)
    final_check(samples)
    model.to("cpu")
    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
