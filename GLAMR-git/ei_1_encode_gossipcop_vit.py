# -*- coding: utf-8 -*-
"""使用本地 ViT-B/16 提取 GossipCop 图像全局/局部特征。"""

from __future__ import annotations

import argparse
import gc
import html
import os
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoModel


PROJECT_ROOT = Path(r"D:\SR_and_plos")
TABLE_PATH = PROJECT_ROOT / "Text_Image_data" / "gossipcop" / "gossipcop_all_data.xlsx"
IMAGE_DIR = PROJECT_ROOT / "Text_Image_data" / "gossipcop" / "gossipcop_images"
MODEL_DIR = PROJECT_ROOT / "pretrained_models" / "vit-base-patch16-224-in21k"
OUTPUT_DIR = PROJECT_ROOT / "feature-ei" / "GossipCop"

ID_COL = 0
IMAGE_COL = 1
IMAGE_SIZE = 224
PATCH_SIZE = 16
PATCH_COUNT = 196
HIDDEN_SIZE = 768
DEFAULT_BATCH_SIZE = 32
DEFAULT_WORKERS = 4
DEFAULT_SEED = 42


@dataclass(frozen=True)
class Sample:
    sample_id: str
    image_name: str
    row_number: int


@dataclass(frozen=True)
class ResolvedSample:
    sample_id: str
    image_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GossipCop ViT 全局/局部特征编码")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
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
    if frame.empty or frame.shape[1] <= IMAGE_COL:
        raise ValueError(f"主表为空或列数不足：shape={frame.shape}")
    result: list[Sample] = []
    observed: set[str] = set()
    for row_number, row in enumerate(frame.itertuples(index=False, name=None), start=2):
        sample_id = normalize_id(row[ID_COL], row_number)
        image_name = normalize_text(row[IMAGE_COL])
        if not image_name:
            raise ValueError(f"第 {row_number} 行图片名称为空")
        if sample_id in observed:
            raise ValueError(f"重复 id：{sample_id}")
        observed.add(sample_id)
        result.append(Sample(sample_id, image_name, row_number))
        if limit is not None and len(result) >= limit:
            break
    if not result:
        raise ValueError("没有读取到样本")
    return result


def image_name_candidates(image_name: str) -> list[str]:
    values: list[str] = []
    current = image_name
    for _ in range(4):
        for candidate in (current, PurePath(current.replace("\\", "/")).name):
            if candidate and candidate not in values:
                values.append(candidate)
        decoded = html.unescape(current)
        if decoded == current:
            break
        current = decoded
    return values


def build_image_index() -> dict[str, dict[str, list[Path]]]:
    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(f"图片目录不存在：{IMAGE_DIR}")
    by_name: dict[str, list[Path]] = defaultdict(list)
    by_folded: dict[str, list[Path]] = defaultdict(list)
    by_stem: dict[str, list[Path]] = defaultdict(list)
    for path in IMAGE_DIR.iterdir():
        if path.is_file():
            by_name[path.name].append(path)
            by_folded[path.name.casefold()].append(path)
            by_stem[path.stem.casefold()].append(path)
    if not by_name:
        raise FileNotFoundError(f"图片目录为空：{IMAGE_DIR}")
    return {"name": by_name, "folded": by_folded, "stem": by_stem}


def unique_match(paths: Sequence[Path], sample: Sample, key: str) -> Optional[Path]:
    unique = list(dict.fromkeys(paths))
    if len(unique) > 1:
        raise RuntimeError(f"id={sample.sample_id} 的图片引用 {key!r} 匹配多个文件：{unique}")
    return unique[0] if unique else None


def resolve_samples(samples: Sequence[Sample]) -> list[ResolvedSample]:
    index = build_image_index()
    resolved: list[ResolvedSample] = []
    for sample in samples:
        found: Optional[Path] = None
        for candidate in image_name_candidates(sample.image_name):
            found = unique_match(index["name"].get(candidate, []), sample, candidate)
            if found is None:
                found = unique_match(index["folded"].get(candidate.casefold(), []), sample, candidate)
            if found is None:
                found = unique_match(index["stem"].get(Path(candidate).stem.casefold(), []), sample, candidate)
            if found is not None:
                break
        if found is None:
            raise FileNotFoundError(f"id={sample.sample_id} 图片不存在：{sample.image_name!r}")
        resolved.append(ResolvedSample(sample.sample_id, found))
    return resolved


def global_path(sample_id: str) -> Path:
    return OUTPUT_DIR / f"{sample_id}_image_global.npy"


def local_path(sample_id: str) -> Path:
    return OUTPUT_DIR / f"{sample_id}_image_local.npy"


def valid_feature(path: Path, expected_shape: tuple[int, ...]) -> bool:
    if not path.is_file():
        return False
    try:
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        return bool(
            tuple(array.shape) == expected_shape
            and np.issubdtype(array.dtype, np.floating)
            and np.isfinite(array).all()
        )
    except Exception:
        return False


def sample_complete(sample_id: str) -> bool:
    return valid_feature(global_path(sample_id), (HIDDEN_SIZE,)) and valid_feature(
        local_path(sample_id), (PATCH_COUNT, HIDDEN_SIZE)
    )


def atomic_save(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, np.asarray(array, dtype=np.float32), allow_pickle=False)
    os.replace(temporary, path)


def load_letterboxed_rgb(path: Path) -> Image.Image:
    with Image.open(path) as source:
        try:
            source.seek(0)
        except EOFError:
            pass
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.load()
    width, height = image.size
    if width <= 0 or height <= 0:
        image.close()
        raise ValueError(f"图片尺寸非法：{path}，size={(width, height)}")
    scale = min(IMAGE_SIZE / width, IMAGE_SIZE / height)
    resized_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = image.resize(resized_size, resample=Image.Resampling.BICUBIC)
    image.close()
    canvas = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), color=(0, 0, 0))
    canvas.paste(resized, ((IMAGE_SIZE - resized.width) // 2, (IMAGE_SIZE - resized.height) // 2))
    resized.close()
    return canvas


def three_values(value: object, name: str) -> tuple[float, float, float]:
    if isinstance(value, (int, float)):
        result = (float(value),) * 3
    else:
        result = tuple(float(item) for item in value)  # type: ignore[arg-type]
        if len(result) == 1:
            result = result * 3
    if len(result) != 3 or not np.isfinite(result).all():
        raise ValueError(f"processor {name} 非法：{result}")
    return result  # type: ignore[return-value]


def processor_stats(processor: object) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    mean = getattr(processor, "image_mean", None)
    std = getattr(processor, "image_std", None)
    data_config = getattr(processor, "data_config", None)
    if isinstance(data_config, Mapping):
        mean = data_config.get("mean", mean)
        std = data_config.get("std", std)
    if mean is None or std is None:
        raise AttributeError("图像 processor 缺少 mean/std")
    mean_values, std_values = three_values(mean, "mean"), three_values(std, "std")
    if any(value <= 0 for value in std_values):
        raise ValueError(f"processor std 必须 >0：{std_values}")
    return mean_values, std_values


class ImageFeatureDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[ResolvedSample],
        mean: Sequence[float],
        std: Sequence[float],
    ) -> None:
        self.samples = list(samples)
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, object]:
        sample = self.samples[index]
        image = load_letterboxed_rgb(sample.image_path)
        try:
            array = np.asarray(image, dtype=np.float32).copy() / 255.0
        finally:
            image.close()
        pixel_values = torch.from_numpy(array).permute(2, 0, 1).contiguous()
        pixel_values = (pixel_values - self.mean) / self.std
        return {"id": sample.sample_id, "pixel_values": pixel_values}


def collate_batch(items: Sequence[dict[str, object]]) -> dict[str, object]:
    return {
        "ids": [str(item["id"]) for item in items],
        "pixel_values": torch.stack([item["pixel_values"] for item in items]),  # type: ignore[list-item]
    }


def scalar_size(value: object, name: str) -> int:
    if isinstance(value, (list, tuple)):
        if not value or any(int(item) != int(value[0]) for item in value):
            raise ValueError(f"ViT {name} 必须为方形：{value!r}")
        value = value[0]
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"ViT {name} 无法解析：{value!r}") from exc


def resolve_model_structure(model: nn.Module) -> tuple[int, int, str]:
    config = getattr(model, "config", None)
    hidden_size = getattr(config, "hidden_size", None)
    patch_size = getattr(config, "patch_size", None)
    backend = "transformers"

    timm_model = getattr(model, "timm_model", None)
    if timm_model is not None:
        backend = "timm-wrapper"
        if hidden_size is None:
            hidden_size = getattr(timm_model, "num_features", None)
        if hidden_size is None:
            hidden_size = getattr(timm_model, "embed_dim", None)
        patch_embed = getattr(timm_model, "patch_embed", None)
        if patch_size is None and patch_embed is not None:
            patch_size = getattr(patch_embed, "patch_size", None)

    if hidden_size is None or patch_size is None:
        raise AttributeError(
            f"无法从 {type(model).__name__} 解析 hidden_size/patch_size："
            f"hidden_size={hidden_size}, patch_size={patch_size}"
        )
    return int(hidden_size), scalar_size(patch_size, "patch_size"), backend


def extract_tokens(model: nn.Module, pixel_values: Tensor) -> Tensor:
    timm_model = getattr(model, "timm_model", None)
    if timm_model is not None:
        tokens = timm_model.forward_features(pixel_values)
    else:
        output = model(pixel_values=pixel_values, return_dict=True)
        tokens = getattr(output, "last_hidden_state", None)
        if tokens is None:
            base_model = getattr(model, "base_model", None)
            if base_model is None:
                raise TypeError(f"{type(model).__name__} 不提供 token 级输出")
            output = base_model(pixel_values=pixel_values, return_dict=True)
            tokens = getattr(output, "last_hidden_state", None)

    if isinstance(tokens, Mapping):
        tokens = tokens.get("last_hidden_state", tokens.get("x"))
    elif isinstance(tokens, (list, tuple)):
        tokens = tokens[0]
    if not isinstance(tokens, Tensor):
        raise TypeError(f"ViT forward_features 未返回 Tensor：{type(tokens).__name__}")
    return tokens


@torch.inference_mode()
def encode(
    samples: Sequence[ResolvedSample],
    model: nn.Module,
    mean: Sequence[float],
    std: Sequence[float],
    device: torch.device,
    batch_size: int,
    workers: int,
    amp_enabled: bool,
) -> None:
    loader = DataLoader(
        ImageFeatureDataset(samples, mean, std),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
        drop_last=False,
        collate_fn=collate_batch,
    )
    for batch_index, batch in enumerate(loader, start=1):
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            tokens = extract_tokens(model, pixel_values)
        expected = (pixel_values.shape[0], PATCH_COUNT + 1, HIDDEN_SIZE)
        if tuple(tokens.shape) != expected:
            raise ValueError(f"ViT token shape={tuple(tokens.shape)}，期望={expected}")
        global_arrays = tokens[:, 0].float().cpu().numpy().astype(np.float32, copy=False)
        local_arrays = tokens[:, 1:].float().cpu().numpy().astype(np.float32, copy=False)
        for sample_id, global_array, local_array in zip(batch["ids"], global_arrays, local_arrays):
            atomic_save(global_path(sample_id), global_array)
            atomic_save(local_path(sample_id), local_array)
        if batch_index % 20 == 0 or batch_index == len(loader):
            print(f"[ViT] batch {batch_index}/{len(loader)}")


def final_check(sample_ids: Sequence[str]) -> None:
    invalid = [sample_id for sample_id in sample_ids if not sample_complete(sample_id)]
    if invalid:
        raise RuntimeError(f"存在 {len(invalid)} 个无效样本，示例：{invalid[:20]}")


def main() -> None:
    args = parse_args()
    if args.batch_size < 1 or args.workers < 0:
        raise ValueError("batch-size 必须 >=1，workers 必须 >=0")
    if args.limit is not None and args.limit < 1:
        raise ValueError("limit 必须 >=1")
    if not TABLE_PATH.is_file() or not MODEL_DIR.is_dir():
        raise FileNotFoundError(f"缺少主表或模型：{TABLE_PATH}；{MODEL_DIR}")
    set_seed(args.seed)
    samples = read_samples(args.limit)
    pending = samples if args.overwrite else [sample for sample in samples if not sample_complete(sample.sample_id)]
    print(f"样本={len(samples)}，待编码={len(pending)}，输出={OUTPUT_DIR}")
    resolved = resolve_samples(pending)
    if args.validate_only:
        print(f"图片映射有效={len(resolved)}，已有完整特征={len(samples) - len(pending)}/{len(samples)}")
        return
    if not pending:
        return
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"请求 {device}，但 CUDA 不可用")
    amp_enabled = device.type == "cuda" and not args.no_amp
    processor = AutoImageProcessor.from_pretrained(str(MODEL_DIR), local_files_only=True)
    mean, std = processor_stats(processor)
    model = AutoModel.from_pretrained(str(MODEL_DIR), local_files_only=True).to(device).eval()
    hidden_size, patch_size, backend = resolve_model_structure(model)
    if hidden_size != HIDDEN_SIZE or patch_size != PATCH_SIZE:
        raise ValueError(
            f"ViT 结构不匹配：hidden={hidden_size}，patch={patch_size}，backend={backend}"
        )
    print(f"ViT backend={backend}，hidden={hidden_size}，patch={patch_size}")
    encode(resolved, model, mean, std, device, args.batch_size, args.workers, amp_enabled)
    final_check([sample.sample_id for sample in samples])
    model.to("cpu")
    del model, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
