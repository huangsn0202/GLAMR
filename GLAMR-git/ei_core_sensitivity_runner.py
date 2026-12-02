# -*- coding: utf-8 -*-
"""GLAMR 三个核心超参数的单因素敏感性实验通用执行器。"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.distributions import Categorical


SEEDS = tuple(range(42, 52))
OUTPUT_NAME = "hyperparameter_core_sensitivity.xlsx"
TRACE_FIELDS = (
    "Average Reasoning Steps",
    "Average Decision Steps",
    "Average Stop Step",
    "Text Action Ratio",
    "Image Action Ratio",
    "Cross Action Ratio",
    "Stop Action Ratio",
    "Policy Entropy",
)
SWEEPS = (
    (
        "sensitivity_max_steps",
        "MAX_REASONING_STEPS",
        (2, 3, 4, 5, 6),
    ),
    (
        "sensitivity_action_cost",
        "LAMBDA_COST",
        (0.0, 0.01, 0.02, 0.05, 0.10, 0.15),
    ),
    (
        "sensitivity_entropy",
        "LAMBDA_ENTROPY",
        (0.0, 0.005, 0.01, 0.02),
    ),
)
INTEGER_FIELDS = {"MAX_REASONING_STEPS", "WARMUP_EPOCHS", "BATCH_SIZE", "EPOCHS"}


@dataclass(frozen=True)
class Candidate:
    experiment: str
    parameter: str
    parameter_value: int | float
    config_id: str
    values: dict[str, int | float]


def typed_values(
    row: Mapping[str, object], tunable_fields: Sequence[str]
) -> dict[str, int | float]:
    values: dict[str, int | float] = {}
    for name in tunable_fields:
        value = row[name]
        values[name] = int(value) if name in INTEGER_FIELDS else float(value)
    return values


def same_number(left: object, right: int | float, integer: bool) -> bool:
    try:
        if integer:
            return int(left) == int(right)
        return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1e-12)
    except (TypeError, ValueError, OverflowError):
        return False


def build_candidates(
    legacy: ModuleType,
    baseline: Mapping[str, int | float],
) -> list[Candidate]:
    candidates: list[Candidate] = []
    for experiment, parameter, values in SWEEPS:
        for index, value in enumerate(values, start=1):
            candidate_values = dict(baseline)
            candidate_values[parameter] = value
            candidates.append(
                Candidate(
                    experiment=experiment,
                    parameter=parameter,
                    parameter_value=value,
                    config_id=legacy.config_id(experiment, index, candidate_values),
                    values=candidate_values,
                )
            )
    return candidates


def result_columns(legacy: ModuleType) -> tuple[str, ...]:
    return (
        "experiment",
        "parameter",
        "parameter_value",
        "config_id",
        "seed",
        "best_epoch",
        "result_source",
        "source_stage",
        "source_config_id",
        *legacy.TUNABLE_FIELDS,
        *legacy.METRIC_NAMES,
        *TRACE_FIELDS,
    )


def load_original_data(
    legacy: ModuleType,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int | float], str]:
    path = Path(legacy.OUTPUT_PATH)
    if not path.is_file():
        raise FileNotFoundError(f"缺少原超参数结果：{path}")
    best = pd.read_excel(path, sheet_name="best_config", engine="openpyxl")
    if len(best) != 1:
        raise ValueError("原结果表 best_config 必须且只能有一行")
    source_id = str(best.iloc[0]["config_id"])
    baseline = typed_values(best.iloc[0], legacy.TUNABLE_FIELDS)
    if int(baseline["EPOCHS"]) != 50:
        raise ValueError("原最终配置的 EPOCHS 不是 50，无法按既定敏感性协议运行")

    old_rows = pd.read_excel(path, sheet_name="per_seed", engine="openpyxl")
    required = {
        "stage",
        "config_id",
        "seed",
        "best_epoch",
        *legacy.TUNABLE_FIELDS,
        *legacy.METRIC_NAMES,
    }
    missing = required.difference(old_rows.columns)
    if missing:
        raise ValueError(f"原结果表 per_seed 缺少列：{sorted(missing)}")
    return best, old_rows, baseline, source_id


def candidate_mask(
    frame: pd.DataFrame,
    candidate: Candidate,
    tunable_fields: Sequence[str],
) -> pd.Series:
    mask = pd.Series(True, index=frame.index)
    for field in tunable_fields:
        expected = candidate.values[field]
        if field in INTEGER_FIELDS:
            mask &= pd.to_numeric(frame[field], errors="coerce").eq(int(expected))
        else:
            actual = pd.to_numeric(frame[field], errors="coerce").to_numpy(dtype=float)
            mask &= pd.Series(
                np.isclose(actual, float(expected), rtol=0.0, atol=1e-12, equal_nan=False),
                index=frame.index,
            )
    return mask


def choose_reuse_group(
    matching: pd.DataFrame,
    original_best_id: str,
) -> pd.DataFrame:
    if matching.empty:
        return matching
    groups: list[tuple[tuple[object, ...], pd.DataFrame]] = []
    for (stage, config_id), group in matching.groupby(["stage", "config_id"], sort=False):
        group = group.loc[group["seed"].astype(int).isin(SEEDS)].copy()
        group = group.sort_values("seed").drop_duplicates("seed", keep="first")
        if group.empty:
            continue
        priority = (
            0 if str(config_id) == original_best_id else 1,
            0 if group["seed"].nunique() == len(SEEDS) else 1,
            -int(group["seed"].nunique()),
            str(stage),
            str(config_id),
        )
        groups.append((priority, group))
    if not groups:
        return matching.iloc[0:0].copy()
    groups.sort(key=lambda item: item[0])
    return groups[0][1]


def copied_rows_for_candidate(
    legacy: ModuleType,
    candidate: Candidate,
    old_rows: pd.DataFrame,
    original_best_id: str,
) -> pd.DataFrame:
    matching = old_rows.loc[
        candidate_mask(old_rows, candidate, legacy.TUNABLE_FIELDS)
    ].copy()
    source = choose_reuse_group(matching, original_best_id)
    if source.empty:
        return pd.DataFrame(columns=result_columns(legacy))
    source_stage = str(source.iloc[0]["stage"])
    source_config_id = str(source.iloc[0]["config_id"])
    rows: list[dict[str, object]] = []
    for _, item in source.iterrows():
        row: dict[str, object] = {
            "experiment": candidate.experiment,
            "parameter": candidate.parameter,
            "parameter_value": candidate.parameter_value,
            "config_id": candidate.config_id,
            "seed": int(item["seed"]),
            "best_epoch": int(item["best_epoch"]),
            "result_source": "copied_from_original",
            "source_stage": source_stage,
            "source_config_id": source_config_id,
        }
        row.update(candidate.values)
        row.update({metric: float(item[metric]) for metric in legacy.METRIC_NAMES})
        row.update({field: float("nan") for field in TRACE_FIELDS})
        rows.append(row)
    return pd.DataFrame(rows, columns=result_columns(legacy))


def validate_parameter_application(
    legacy: ModuleType,
    values: Mapping[str, int | float],
) -> None:
    legacy.apply_config(values)
    for name, expected in values.items():
        actual = getattr(legacy.config, name)
        if not same_number(actual, expected, name in INTEGER_FIELDS):
            raise RuntimeError(f"参数覆盖失败：{name}={actual!r}，期望 {expected!r}")
    if int(values["WARMUP_EPOCHS"]) >= int(values["EPOCHS"]):
        raise ValueError("WARMUP_EPOCHS 必须小于 EPOCHS")
    kwargs = legacy.config.model_kwargs()
    mapping = {
        "DROPOUT": "dropout",
        "MAX_REASONING_STEPS": "max_steps",
        "LAMBDA_COST": "lambda_cost",
        "LAMBDA_ENTROPY": "lambda_entropy",
        "LAMBDA_VALUE": "lambda_value",
    }
    for field, key in mapping.items():
        if not same_number(kwargs[key], values[field], field in INTEGER_FIELDS):
            raise RuntimeError(f"config.model_kwargs() 未应用 {field}")


def project_objects(legacy: ModuleType) -> dict[str, object]:
    run_globals = legacy.run_seed.__globals__
    if run_globals.get("config") is not legacy.config:
        raise RuntimeError("网格搜索与 experiment.run_seed 使用了不同的 config 模块")
    train_one_epoch = run_globals["train_one_epoch"]
    engine_globals = train_one_epoch.__globals__
    return {
        "config": legacy.config,
        "create_dataloaders": run_globals["create_dataloaders"],
        "train_one_epoch": train_one_epoch,
        "set_seed": run_globals["set_seed"],
        "is_better": run_globals["is_better"],
        "format_metrics": run_globals["format_metrics"],
        "DynamicReasoner": run_globals["DynamicReasoner"],
        "move_batch": engine_globals["move_batch"],
        "autocast_context": engine_globals["autocast_context"],
        "compute_metrics": engine_globals["compute_metrics"],
    }


@torch.inference_mode()
def evaluate_with_trace(
    objects: Mapping[str, object],
    model,
    loader,
    device: torch.device,
    amp_enabled: bool,
) -> dict[str, object]:
    move_batch = objects["move_batch"]
    autocast_context = objects["autocast_context"]
    compute_metrics = objects["compute_metrics"]
    model.eval()
    total_loss = 0.0
    total_samples = 0
    y_true: list[int] = []
    y_pred: list[int] = []
    action_counts = [0, 0, 0, 0]
    stop_step_sum = 0.0
    entropy_sum = 0.0
    hook_state = {"step": 0}

    def policy_hook(_module, _inputs, output) -> None:
        nonlocal stop_step_sum, entropy_sum
        hook_state["step"] += 1
        logits = output.detach().float()
        actions = torch.argmax(logits, dim=-1)
        counts = torch.bincount(actions, minlength=4).cpu().tolist()
        for index, count in enumerate(counts):
            action_counts[index] += int(count)
        stop_step_sum += float(counts[3] * hook_state["step"])
        entropy_sum += float(Categorical(logits=logits).entropy().sum().cpu())

    handle = model.policy.register_forward_hook(policy_hook)
    try:
        for raw_batch in loader:
            batch = move_batch(raw_batch, device)
            labels = batch["label"].long()
            hook_state["step"] = 0
            with autocast_context(device, amp_enabled):
                logits = model(batch)
                loss = F.cross_entropy(logits, labels)
            batch_size = labels.shape[0]
            total_loss += float(loss) * batch_size
            total_samples += batch_size
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(torch.argmax(logits, dim=-1).cpu().tolist())
    finally:
        handle.remove()

    total_decisions = sum(action_counts)
    non_stop = sum(action_counts[:3])
    stop_count = action_counts[3]
    denominator = max(total_decisions, 1)
    trace = {
        "Average Reasoning Steps": non_stop / total_samples,
        "Average Decision Steps": total_decisions / total_samples,
        "Average Stop Step": stop_step_sum / stop_count if stop_count else float("nan"),
        "Text Action Ratio": action_counts[0] / denominator,
        "Image Action Ratio": action_counts[1] / denominator,
        "Cross Action Ratio": action_counts[2] / denominator,
        "Stop Action Ratio": action_counts[3] / denominator,
        "Policy Entropy": entropy_sum / denominator,
    }
    return {
        "loss": total_loss / total_samples,
        "metrics": compute_metrics(y_true, y_pred),
        "trace": trace,
    }


def run_seed_with_trace(
    legacy: ModuleType,
    objects: Mapping[str, object],
    seed: int,
    device: torch.device,
) -> dict[str, object]:
    config = objects["config"]
    objects["set_seed"](seed)
    amp_enabled = bool(config.USE_AMP and device.type == "cuda")
    train_loader, test_loader = objects["create_dataloaders"](
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS,
        seed=seed,
        pin_memory=device.type == "cuda",
        validate_paths=True,
    )
    print("Train:", train_loader.dataset.summary())
    print("Test :", test_loader.dataset.summary())
    model = objects["DynamicReasoner"](**config.model_kwargs()).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY
    )
    best_metrics: dict[str, float] | None = None
    best_trace: dict[str, float] | None = None
    best_epoch = -1

    for epoch in range(1, config.EPOCHS + 1):
        stage = "warmup" if epoch <= config.WARMUP_EPOCHS else "dynamic"
        train_result = objects["train_one_epoch"](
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
        test_result = evaluate_with_trace(objects, model, test_loader, device, amp_enabled)
        metrics = test_result["metrics"]
        print(
            f"[seed={seed}] epoch={epoch:02d}/{config.EPOCHS} stage={stage} | "
            f"train_loss={train_result['loss']:.6f} | test_loss={test_result['loss']:.6f} | "
            f"{objects['format_metrics'](metrics)}"
        )
        if objects["is_better"](metrics, best_metrics):
            best_metrics = dict(metrics)
            best_trace = dict(test_result["trace"])
            best_epoch = epoch

    if best_metrics is None or best_trace is None:
        raise RuntimeError("训练结束但没有获得测试指标")
    result: dict[str, object] = {"seed": seed, "best_epoch": best_epoch}
    result.update(best_metrics)
    result.update(best_trace)
    del model, optimizer, train_loader, test_loader
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def append_new_result(
    legacy: ModuleType,
    results: pd.DataFrame,
    candidate: Candidate,
    seed_result: Mapping[str, object],
) -> pd.DataFrame:
    row: dict[str, object] = {
        "experiment": candidate.experiment,
        "parameter": candidate.parameter,
        "parameter_value": candidate.parameter_value,
        "config_id": candidate.config_id,
        "seed": int(seed_result["seed"]),
        "best_epoch": int(seed_result["best_epoch"]),
        "result_source": "new_run",
        "source_stage": "",
        "source_config_id": "",
    }
    row.update(candidate.values)
    row.update({metric: float(seed_result[metric]) for metric in legacy.METRIC_NAMES})
    row.update({field: float(seed_result[field]) for field in TRACE_FIELDS})
    return pd.concat(
        [results, pd.DataFrame([row], columns=result_columns(legacy))],
        ignore_index=True,
    )


def summarize_results(legacy: ModuleType, results: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    group_fields = ["experiment", "parameter", "parameter_value", "config_id"]
    for keys, group in results.groupby(group_fields, sort=False):
        row: dict[str, object] = dict(zip(group_fields, keys))
        row["n_seeds"] = int(group["seed"].nunique())
        row["copied_seeds"] = int((group["result_source"] == "copied_from_original").sum())
        row["new_run_seeds"] = int((group["result_source"] == "new_run").sum())
        row["best_epoch_mean"] = float(pd.to_numeric(group["best_epoch"]).mean())
        for metric in (*legacy.METRIC_NAMES, *TRACE_FIELDS):
            values = pd.to_numeric(group[metric], errors="coerce").dropna().to_numpy(dtype=float)
            row[f"{metric} N"] = int(values.size)
            row[f"{metric} Mean"] = float(values.mean()) if values.size else float("nan")
            row[f"{metric} SD"] = (
                float(values.std(ddof=1)) if values.size > 1 else 0.0 if values.size else float("nan")
            )
        rows.append(row)
    summary = pd.DataFrame(rows)
    if summary.empty:
        return summary
    experiment_order = {name: index for index, (name, _, _) in enumerate(SWEEPS)}
    summary["_order"] = summary["experiment"].map(experiment_order)
    return summary.sort_values(["_order", "parameter_value"]).drop(columns="_order").reset_index(drop=True)


def metric_summary(legacy: ModuleType, results: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    group_fields = ["experiment", "parameter", "parameter_value", "config_id"]
    for keys, group in results.groupby(group_fields, sort=False):
        prefix = dict(zip(group_fields, keys))
        for metric in (*legacy.METRIC_NAMES, *TRACE_FIELDS):
            values = pd.to_numeric(group[metric], errors="coerce").dropna().to_numpy(dtype=float)
            if values.size == 0:
                continue
            row = dict(prefix)
            row.update(
                {
                    "metric": metric,
                    "n": int(values.size),
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
                    "minimum": float(values.min()),
                    "maximum": float(values.max()),
                }
            )
            rows.append(row)
    return pd.DataFrame(rows)


def search_space_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "experiment": experiment,
                "parameter": parameter,
                "values": ", ".join(map(str, values)),
                "method": "One-factor-at-a-time from the unchanged dataset baseline",
                "seeds": "42-51",
                "epochs": 50,
            }
            for experiment, parameter, values in SWEEPS
        ]
    )


def reuse_manifest(
    candidates: Sequence[Candidate],
    results: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for candidate in candidates:
        part = results.loc[results["config_id"].astype(str) == candidate.config_id]
        rows.append(
            {
                "experiment": candidate.experiment,
                "parameter": candidate.parameter,
                "parameter_value": candidate.parameter_value,
                "config_id": candidate.config_id,
                "copied_seeds": int((part["result_source"] == "copied_from_original").sum()),
                "new_run_seeds": int((part["result_source"] == "new_run").sum()),
                "remaining_seeds": len(SEEDS) - int(part["seed"].nunique()),
                "source_config_id": ", ".join(
                    sorted(
                        value
                        for value in part["source_config_id"].dropna().astype(str).unique()
                        if value
                    )
                ),
            }
        )
    return pd.DataFrame(rows)


def write_workbook(
    legacy: ModuleType,
    output_path: Path,
    results: pd.DataFrame,
    candidates: Sequence[Candidate],
    baseline_frame: pd.DataFrame,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.stem + ".tmp.xlsx")
    sheets = {
        "per_seed": results.loc[:, list(result_columns(legacy))],
        "sensitivity_summary": summarize_results(legacy, results),
        "metric_summary": metric_summary(legacy, results),
        "reuse_manifest": reuse_manifest(candidates, results),
        "search_space": search_space_frame(),
        "baseline_config": baseline_frame,
    }
    try:
        with pd.ExcelWriter(temporary, engine="openpyxl") as writer:
            for sheet_name, frame in sheets.items():
                frame.to_excel(writer, sheet_name=sheet_name, index=False)
        os.replace(temporary, output_path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_existing_results(
    legacy: ModuleType,
    output_path: Path,
    original_best_id: str,
) -> pd.DataFrame:
    columns = result_columns(legacy)
    if not output_path.is_file():
        return pd.DataFrame(columns=columns)
    baseline = pd.read_excel(output_path, sheet_name="baseline_config", engine="openpyxl")
    if baseline.empty or str(baseline.iloc[0]["config_id"]) != original_best_id:
        raise ValueError("新结果文件对应的基准配置已经改变；请移走该文件后重新开始")
    frame = pd.read_excel(output_path, sheet_name="per_seed", engine="openpyxl")
    missing = [name for name in columns if name not in frame.columns]
    if missing:
        raise ValueError(f"新结果文件缺少列：{missing}")
    frame = frame.loc[:, list(columns)].copy()
    if frame.duplicated(["config_id", "seed"]).any():
        raise ValueError("新结果文件含重复的 config_id/seed")
    return frame


def add_reusable_results(
    legacy: ModuleType,
    results: pd.DataFrame,
    candidates: Sequence[Candidate],
    old_rows: pd.DataFrame,
    original_best_id: str,
) -> pd.DataFrame:
    existing = {
        (str(row.config_id), int(row.seed))
        for row in results.loc[:, ["config_id", "seed"]].itertuples(index=False)
    }
    additions: list[pd.DataFrame] = []
    for candidate in candidates:
        copied = copied_rows_for_candidate(
            legacy, candidate, old_rows, original_best_id
        )
        if copied.empty:
            continue
        copied = copied.loc[
            [
                (str(row.config_id), int(row.seed)) not in existing
                for row in copied.loc[:, ["config_id", "seed"]].itertuples(index=False)
            ]
        ]
        if not copied.empty:
            additions.append(copied)
            existing.update(
                (str(row.config_id), int(row.seed))
                for row in copied.loc[:, ["config_id", "seed"]].itertuples(index=False)
            )
    if additions:
        results = pd.concat([results, *additions], ignore_index=True)
    return results


def run(
    legacy: ModuleType,
    dataset_name: str,
) -> None:
    parser = argparse.ArgumentParser(
        description=f"{dataset_name} 三个核心超参数的单因素敏感性实验"
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="删除新的敏感性结果文件并重新开始；不会修改原超参数结果",
    )
    args = parser.parse_args()
    if tuple(legacy.config.MULTI_SEEDS) != SEEDS:
        raise ValueError(f"config.MULTI_SEEDS 必须为 {SEEDS}")

    output_path = Path(legacy.CHAOCAN_DIR) / OUTPUT_NAME
    if args.overwrite and output_path.exists():
        output_path.unlink()
    baseline_frame, old_rows, baseline, original_best_id = load_original_data(legacy)
    candidates = build_candidates(legacy, baseline)
    results = load_existing_results(legacy, output_path, original_best_id)
    results = add_reusable_results(
        legacy, results, candidates, old_rows, original_best_id
    )
    write_workbook(legacy, output_path, results, candidates, baseline_frame)

    objects = project_objects(legacy)
    device = legacy.resolve_device()
    completed = {
        (str(row.config_id), int(row.seed))
        for row in results.loc[:, ["config_id", "seed"]].itertuples(index=False)
    }
    total = len(candidates) * len(SEEDS)
    print(
        f"{dataset_name}: 单因素配置={len(candidates)}，总记录={total}，"
        f"已复制或完成={len(completed)}，待训练={total - len(completed)}"
    )

    for candidate_index, candidate in enumerate(candidates, start=1):
        validate_parameter_application(legacy, candidate.values)
        print(
            f"\n[{candidate.experiment}] 配置 {candidate_index}/{len(candidates)} | "
            f"{candidate.parameter}={candidate.parameter_value} | {candidate.config_id}"
        )
        for seed in SEEDS:
            key = (candidate.config_id, seed)
            if key in completed:
                print(f"跳过已复制/完成：{candidate.config_id}, seed={seed}")
                continue
            seed_result = run_seed_with_trace(legacy, objects, seed, device)
            results = append_new_result(legacy, results, candidate, seed_result)
            completed.add(key)
            write_workbook(legacy, output_path, results, candidates, baseline_frame)
            print(f"进度已写入：{output_path} ({len(completed)}/{total})")

    write_workbook(legacy, output_path, results, candidates, baseline_frame)
    print(f"全部敏感性实验完成；唯一结果文件：{output_path}")
