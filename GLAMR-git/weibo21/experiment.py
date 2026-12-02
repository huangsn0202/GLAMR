# -*- coding: utf-8 -*-
"""单种子执行、十种子聚合与唯一 XLSX 结果写入。"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import config
from dataset import create_dataloaders
from engine import evaluate, resolve_device, set_seed, train_one_epoch
from metrics import METRIC_NAMES, format_metrics, is_better
from model_2_dynamic import DynamicReasoner


CHECKPOINT_CONFIG_FIELDS = (
    "FEATURE_DIM",
    "IMAGE_PATCH_COUNT",
    "NUM_CLASSES",
    "NUM_HEADS",
    "INIT_HIDDEN_DIM",
    "POLICY_HIDDEN_DIM",
    "VALUE_HIDDEN_DIM",
    "DROPOUT",
    "MAX_REASONING_STEPS",
    "ACTION_COSTS",
    "GAMMA",
    "LAMBDA_COST",
    "LAMBDA_INIT",
    "LAMBDA_RL",
    "LAMBDA_VALUE",
    "LAMBDA_ENTROPY",
    "LR",
    "WEIGHT_DECAY",
    "WARMUP_EPOCHS",
    "EPOCHS",
)


def checkpoint_config() -> dict[str, object]:
    return {name: getattr(config, name) for name in CHECKPOINT_CONFIG_FIELDS}


def atomic_save_checkpoint(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _load_checkpoint(path: Path) -> object:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_resumable_results(
    result_path: Path,
    checkpoint_dir: Path,
    seeds: tuple[int, ...],
) -> tuple[list[dict[str, object]], set[int]]:
    """保留旧表记录，但只把具有当前配置有效 checkpoint 的种子标为完成。"""
    spreadsheet_rows: dict[int, dict[str, object]] = {}
    if result_path.exists():
        frame = pd.read_excel(result_path, sheet_name="per_seed")
        required = {"seed", "best_epoch", *METRIC_NAMES}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"已有结果文件缺少列：{sorted(missing)}")
        if frame["seed"].duplicated().any():
            duplicates = frame.loc[frame["seed"].duplicated(keep=False), "seed"].tolist()
            raise ValueError(f"已有结果文件包含重复 seed：{duplicates}")
        spreadsheet_rows = {
            int(row["seed"]): row.to_dict()
            for _, row in frame.iterrows()
            if int(row["seed"]) in seeds
        }

    results: dict[int, dict[str, object]] = {
        seed: {
            "seed": seed,
            "best_epoch": int(row["best_epoch"]),
            **{metric: float(row[metric]) for metric in METRIC_NAMES},
        }
        for seed, row in spreadsheet_rows.items()
    }
    expected_config = checkpoint_config()
    completed: set[int] = set()
    for seed in seeds:
        checkpoint_path = checkpoint_dir / f"seed_{seed}.pt"
        if not checkpoint_path.is_file():
            if seed in spreadsheet_rows:
                print(f"[续跑] seed={seed} 只有 XLSX 指标、没有 checkpoint，将重新训练")
            continue
        try:
            payload = _load_checkpoint(checkpoint_path)
            if not isinstance(payload, dict):
                raise TypeError("checkpoint 不是字典")
            if int(payload.get("seed", -1)) != seed:
                raise ValueError("checkpoint seed 不匹配")
            if payload.get("config") != expected_config:
                raise ValueError("checkpoint 配置与当前 config.py 不一致")
            state_dict = payload.get("model_state_dict")
            if not isinstance(state_dict, dict) or not state_dict:
                raise ValueError("checkpoint 缺少模型参数")
            best_epoch = int(payload["best_epoch"])
            if not 1 <= best_epoch <= config.EPOCHS:
                raise ValueError("best_epoch 超出当前训练轮数")
            stored_metrics = payload.get("metrics")
            if not isinstance(stored_metrics, dict):
                raise ValueError("checkpoint 缺少指标")
            result: dict[str, object] = {"seed": seed, "best_epoch": best_epoch}
            for metric in METRIC_NAMES:
                result[metric] = float(stored_metrics[metric])
        except Exception as exc:
            print(f"[续跑] seed={seed} checkpoint 不可复用（{exc}），将重新训练")
            continue

        xlsx_row = spreadsheet_rows.get(seed)
        if xlsx_row is None:
            print(f"[续跑] seed={seed} 从 checkpoint 恢复，XLSX 记录将在启动时补回")
        else:
            mismatch = int(xlsx_row["best_epoch"]) != best_epoch or any(
                not np.isclose(
                    float(xlsx_row[metric]),
                    float(result[metric]),
                    rtol=0.0,
                    atol=1e-12,
                )
                for metric in METRIC_NAMES
            )
            if mismatch:
                print(f"[续跑] seed={seed} 的 XLSX 与 checkpoint 不一致，以 checkpoint 为准")
        results[seed] = result
        completed.add(seed)
    return [results[seed] for seed in sorted(results)], completed


def run_seed(
    seed: int,
    device: torch.device,
    checkpoint_path: Path | None = None,
) -> dict[str, object]:
    set_seed(seed)
    amp_enabled = config.USE_AMP and device.type == "cuda"
    train_loader, test_loader = create_dataloaders(
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS,
        seed=seed,
        pin_memory=device.type == "cuda",
        validate_paths=True,
    )
    print("Train:", train_loader.dataset.summary())
    print("Test :", test_loader.dataset.summary())
    model = DynamicReasoner(**config.model_kwargs()).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    best_metrics: dict[str, float] | None = None
    best_epoch = -1
    best_state_dict: dict[str, torch.Tensor] | None = None

    for epoch in range(1, config.EPOCHS + 1):
        stage = "warmup" if epoch <= config.WARMUP_EPOCHS else "dynamic"
        train_result = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            amp_enabled=amp_enabled,
            grad_clip_norm=config.GRAD_CLIP_NORM,
            stage=stage,
            lambda_init=config.LAMBDA_INIT,
            lambda_rl=config.LAMBDA_RL,
        )
        test_result = evaluate(model, test_loader, device, amp_enabled)
        test_metrics = test_result["metrics"]
        print(
            f"[seed={seed}] epoch={epoch:02d}/{config.EPOCHS} stage={stage} | "
            f"train_loss={train_result['loss']:.6f} | test_loss={test_result['loss']:.6f} | "
            f"{format_metrics(test_metrics)}"
        )
        if is_better(test_metrics, best_metrics):
            best_metrics = dict(test_metrics)
            best_epoch = epoch
            if checkpoint_path is not None:
                best_state_dict = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in model.state_dict().items()
                }

    if best_metrics is None:
        raise RuntimeError("训练结束但没有测试指标")
    result: dict[str, object] = {"seed": seed, "best_epoch": best_epoch}
    result.update(best_metrics)
    if checkpoint_path is not None:
        if best_state_dict is None:
            raise RuntimeError("需要保存 checkpoint，但没有记录到最佳模型参数")
        atomic_save_checkpoint(
            checkpoint_path,
            {
                "model_state_dict": best_state_dict,
                "seed": int(seed),
                "best_epoch": int(best_epoch),
                "config": checkpoint_config(),
                "metrics": dict(best_metrics),
            },
        )
    del model, optimizer, train_loader, test_loader
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def aggregate(results: list[dict[str, object]]) -> pd.DataFrame:
    n = len(results)
    if n < 1:
        raise ValueError("没有可聚合结果")
    try:
        from scipy.stats import t as student_t

        critical = float(student_t.ppf(0.975, df=n - 1)) if n > 1 else float("nan")
        method = "student_t"
    except Exception:
        critical = 1.96
        method = "normal_approx_1.96"
    rows: list[dict[str, object]] = []
    for metric in METRIC_NAMES:
        values = np.asarray([float(item[metric]) for item in results], dtype=np.float64)
        mean = float(values.mean())
        std = float(values.std(ddof=1)) if n > 1 else 0.0
        variance = float(values.var(ddof=1)) if n > 1 else 0.0
        sem = float(std / np.sqrt(n)) if n > 1 else 0.0
        half = float(critical * sem) if n > 1 else 0.0
        rows.append(
            {
                "metric": metric,
                "n": n,
                "mean": mean,
                "std": std,
                "variance": variance,
                "sem": sem,
                "ci95_lower": mean - half,
                "ci95_upper": mean + half,
                "ci95_half_width": half,
                "ci95_method": method,
                "population_std": float(values.std(ddof=0)),
                "population_variance": float(values.var(ddof=0)),
            }
        )
    return pd.DataFrame(rows)


def atomic_write_excel(path: Path, sheets: dict[str, pd.DataFrame]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.xlsx")
    with pd.ExcelWriter(temporary, engine="openpyxl") as writer:
        for sheet_name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=sheet_name, index=False)
    os.replace(temporary, path)


def save_single_result(result: dict[str, object], path: Path) -> None:
    atomic_write_excel(path, {"best_result": pd.DataFrame([result])})


def save_multi_results(results: list[dict[str, object]], path: Path) -> None:
    ordered = sorted(results, key=lambda item: int(item["seed"]))
    per_seed = pd.DataFrame(ordered, columns=["seed", "best_epoch", *METRIC_NAMES])
    atomic_write_excel(path, {"per_seed": per_seed, "summary": aggregate(ordered)})

