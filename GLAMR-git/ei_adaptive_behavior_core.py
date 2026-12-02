# -*- coding: utf-8 -*-
"""GLAMR Full Model 的只读自适应推理行为记录与 XLSX 汇总。"""

from __future__ import annotations

import argparse
import hashlib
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
from torch import Tensor


SEEDS = tuple(range(42, 52))
ACTIONS = ("T", "I", "C", "S")
ACTION_TO_INDEX = {name: index for index, name in enumerate(ACTIONS)}
REFERENCE_METRICS = ("Accuracy", "Macro F1", "Fake F1", "Real F1")
CONFIG_FIELDS = (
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

RUN_SUMMARY_COLUMNS = (
    "Dataset",
    "Seed",
    "Test_N",
    "Checkpoint_ID",
    "Tmax",
    "Accuracy",
    "Macro_F1",
    "Fake_F1",
    "Real_F1",
    "Mean_Steps",
    "SD_Steps",
    "Early_Stop_Rate",
    "Cap_Rate",
    "Budget_Use_Rate",
    "Mean_T_Count",
    "Mean_I_Count",
    "Mean_C_Count",
    "Cross_Use_Rate",
    "Distinct_Path_Count",
    "Top5_Path_Coverage",
)
SAMPLE_PATH_COLUMNS = (
    "Dataset",
    "Seed",
    "Sample_ID",
    "True_Label",
    "Initial_Pred",
    "Final_Pred",
    "Initial_Confidence",
    "Initial_Entropy",
    "Final_Confidence",
    "Steps_Used",
    "Stop_Reason",
    "Path",
    "Count_T",
    "Count_I",
    "Count_C",
    "Used_C",
    "Initial_Correct",
    "Final_Correct",
)
DECISION_TRACE_COLUMNS = (
    "Dataset",
    "Seed",
    "Sample_ID",
    "Decision_t",
    "Action",
    "Selected_Action_Prob",
    "Pred_Before",
    "Pred_After",
    "P_Fake_Before",
    "P_Real_Before",
    "P_Fake_After",
    "P_Real_After",
    "Active_Before",
)
LENGTH_DISTRIBUTION_COLUMNS = (
    "Dataset",
    "Seed",
    "Steps_Used",
    "Count",
    "Ratio",
)
ACTION_BY_STEP_COLUMNS = (
    "Dataset",
    "Seed",
    "Decision_t",
    "Active_N",
    "Action",
    "Count",
    "Ratio_Among_Active",
)
UNCERTAINTY_GROUP_COLUMNS = (
    "Dataset",
    "Seed",
    "Group",
    "Group_N",
    "Entropy_Min",
    "Entropy_Max",
    "Mean_Steps",
    "Early_Stop_Rate",
    "Cross_Use_Rate",
)
STAGEWISE_METRIC_COLUMNS = (
    "Dataset",
    "Seed",
    "Stage",
    "Test_N",
    "Accuracy",
    "Macro_F1",
    "Fake_F1",
    "Real_F1",
)


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    local_dir: Path
    expected_test_n: int
    expected_real_n: int
    expected_fake_n: int
    expected_tmax: int


@dataclass(frozen=True)
class ProjectModules:
    config: ModuleType
    dataset: ModuleType
    engine: ModuleType
    metrics: ModuleType
    model: ModuleType


@dataclass(frozen=True)
class CheckpointInfo:
    seed: int
    path: Path
    sha256: str

    @property
    def identifier(self) -> str:
        return f"{self.path.name}:{self.sha256[:12]}"


def parse_args(spec: DatasetSpec) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=f"{spec.name} GLAMR 自适应推理行为分析（只读 checkpoint 推理）"
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=spec.local_dir / "checkpoints",
    )
    parser.add_argument(
        "--checkpoint-pattern",
        default="seed_{seed}.pt",
        help="相对于 checkpoint-dir 的文件名格式，必须包含 {seed}",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=spec.local_dir / "GLAMR_Adaptive_Reasoning_Behavior.xlsx",
    )
    parser.add_argument(
        "--device",
        default="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--metric-tolerance", type=float, default=1e-5)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def locate_checkpoints(
    checkpoint_dir: Path,
    pattern: str,
) -> list[CheckpointInfo]:
    if "{seed}" not in pattern:
        raise ValueError("--checkpoint-pattern 必须包含 {seed}")
    paths = [checkpoint_dir / pattern.format(seed=seed) for seed in SEEDS]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        examples = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(
            "行为分析要求 seed=42..51 的十个不同 Full Model checkpoint。"
            f"当前缺少 {len(missing)} 个文件：\n{examples}\n"
            "不得用同一权重重复十次。"
        )
    infos = [
        CheckpointInfo(seed=seed, path=path, sha256=sha256_file(path))
        for seed, path in zip(SEEDS, paths)
    ]
    duplicated = pd.Series([item.sha256 for item in infos]).duplicated(keep=False)
    if duplicated.any():
        repeated = [infos[index].path.name for index, flag in enumerate(duplicated) if flag]
        raise ValueError(f"检测到内容完全相同的重复 checkpoint：{repeated}")
    return infos


def torch_load(path: Path) -> object:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def extract_checkpoint_payload(
    payload: object,
    expected_seed: int,
) -> tuple[Mapping[str, Tensor], Mapping[str, object], Mapping[str, float]]:
    if not isinstance(payload, Mapping):
        raise TypeError("checkpoint 必须是包含权重、seed、config 和 metrics 的字典")
    metadata = payload.get("metadata", payload)
    if not isinstance(metadata, Mapping):
        raise TypeError("checkpoint.metadata 必须为字典")
    saved_seed = payload.get("seed", metadata.get("seed"))
    if saved_seed is None or int(saved_seed) != expected_seed:
        raise ValueError(
            f"checkpoint seed={saved_seed!r}，期望 seed={expected_seed}"
        )
    state = payload.get("model_state_dict", payload.get("state_dict"))
    if not isinstance(state, Mapping) or not state:
        raise KeyError("checkpoint 缺少 model_state_dict/state_dict")
    if not all(isinstance(value, Tensor) for value in state.values()):
        raise TypeError("checkpoint 权重字典包含非 Tensor 值")
    stored_config = payload.get("config", metadata.get("config"))
    if not isinstance(stored_config, Mapping):
        raise KeyError("checkpoint 缺少可核查的 config 字典")
    stored_metrics = payload.get(
        "metrics",
        payload.get("best_metrics", metadata.get("metrics", metadata.get("best_metrics"))),
    )
    if not isinstance(stored_metrics, Mapping):
        raise KeyError("checkpoint 缺少同一权重对应的 metrics/best_metrics")
    metrics: dict[str, float] = {}
    for name in REFERENCE_METRICS:
        if name not in stored_metrics:
            raise KeyError(f"checkpoint metrics 缺少 {name}")
        metrics[name] = float(stored_metrics[name])
    return state, stored_config, metrics


def values_equal(saved: object, current: object) -> bool:
    if isinstance(current, (tuple, list)):
        if not isinstance(saved, (tuple, list)) or len(saved) != len(current):
            return False
        return all(values_equal(left, right) for left, right in zip(saved, current))
    if isinstance(current, (float, np.floating)):
        try:
            return math.isclose(float(saved), float(current), rel_tol=0.0, abs_tol=1e-12)
        except (TypeError, ValueError, OverflowError):
            return False
    if isinstance(current, (int, np.integer)):
        try:
            return int(saved) == int(current)
        except (TypeError, ValueError, OverflowError):
            return False
    return saved == current


def verify_checkpoint_config(stored: Mapping[str, object], config: ModuleType) -> None:
    missing = [name for name in CONFIG_FIELDS if name not in stored]
    if missing:
        raise KeyError(f"checkpoint config 缺少字段：{missing}")
    mismatches: list[str] = []
    for name in CONFIG_FIELDS:
        current = getattr(config, name)
        if not values_equal(stored[name], current):
            mismatches.append(f"{name}: checkpoint={stored[name]!r}, current={current!r}")
    if mismatches:
        raise ValueError("checkpoint 与当前 Full Model 配置不一致：\n" + "\n".join(mismatches))


def normalized_state_dict(state: Mapping[str, Tensor]) -> dict[str, Tensor]:
    keys = list(state)
    if keys and all(key.startswith("module.") for key in keys):
        return {key.removeprefix("module."): value for key, value in state.items()}
    return dict(state)


def ensure_trace_interface(model: object) -> None:
    required = (
        "initial_state",
        "classifier",
        "_observation",
        "policy",
        "_apply_action",
        "max_steps",
        "num_classes",
    )
    missing = [name for name in required if not hasattr(model, name)]
    if missing:
        raise AttributeError(f"当前模型缺少只读轨迹接口：{missing}")


@torch.inference_mode()
def trace_batch(
    model,
    batch: Mapping[str, object],
) -> dict[str, object]:
    model_batch = {key: value for key, value in batch.items() if key not in {"id", "label"}}
    state = model.initial_state(model_batch)
    initial_logits = model.classifier(state)
    initial_probabilities = torch.softmax(initial_logits.float(), dim=-1)
    batch_size = int(state.shape[0])
    max_steps = int(model.max_steps)
    active = torch.ones(batch_size, dtype=torch.bool, device=state.device)
    previous_action = state.new_zeros((batch_size, len(ACTIONS)))
    enhanced_text: Tensor | None = None
    enhanced_image: Tensor | None = None
    paths: list[list[str]] = [[] for _ in range(batch_size)]
    count_t = [0] * batch_size
    count_i = [0] * batch_size
    count_c = [0] * batch_size
    stop_reason: list[str | None] = [None] * batch_size
    decision_rows: list[dict[str, object]] = []
    stage_probabilities = [initial_probabilities.detach().cpu()]

    for decision_t in range(max_steps):
        active_indices = torch.nonzero(active, as_tuple=False).squeeze(1)
        if active_indices.numel() == 0:
            break
        active_state = state.index_select(0, active_indices)
        logits_before = model.classifier(active_state)
        probs_before = torch.softmax(logits_before.float(), dim=-1)
        observation = model._observation(
            active_state,
            logits_before,
            previous_action.index_select(0, active_indices),
            decision_t,
        )
        policy_logits = model.policy(observation)
        policy_probabilities = torch.softmax(policy_logits.float(), dim=-1)
        actions = torch.argmax(policy_logits, dim=-1)

        for action_index in range(3):
            positions = torch.nonzero(actions == action_index, as_tuple=False).squeeze(1)
            if positions.numel() == 0:
                continue
            selected_indices = active_indices.index_select(0, positions)
            state, enhanced_text, enhanced_image = model._apply_action(
                action_index,
                selected_indices,
                state,
                model_batch,
                enhanced_text,
                enhanced_image,
            )

        logits_after = model.classifier(state.index_select(0, active_indices))
        probs_after = torch.softmax(logits_after.float(), dim=-1)
        ids = batch["id"]
        if not isinstance(ids, Sequence) or isinstance(ids, (str, bytes)):
            raise TypeError("batch['id'] 必须是稳定 Sample_ID 序列")

        for position, global_index_tensor in enumerate(active_indices):
            global_index = int(global_index_tensor)
            action_index = int(actions[position])
            action_name = ACTIONS[action_index]
            paths[global_index].append(action_name)
            if action_name == "T":
                count_t[global_index] += 1
            elif action_name == "I":
                count_i[global_index] += 1
            elif action_name == "C":
                count_c[global_index] += 1
            elif action_name == "S":
                stop_reason[global_index] = "policy_stop"
            decision_rows.append(
                {
                    "Sample_ID": str(ids[global_index]),
                    "Decision_t": decision_t,
                    "Action": action_name,
                    "Selected_Action_Prob": float(
                        policy_probabilities[position, action_index].detach().cpu()
                    ),
                    "Pred_Before": int(torch.argmax(probs_before[position]).detach().cpu()),
                    "Pred_After": int(torch.argmax(probs_after[position]).detach().cpu()),
                    "P_Fake_Before": float(probs_before[position, 1].detach().cpu()),
                    "P_Real_Before": float(probs_before[position, 0].detach().cpu()),
                    "P_Fake_After": float(probs_after[position, 1].detach().cpu()),
                    "P_Real_After": float(probs_after[position, 0].detach().cpu()),
                    "Active_Before": 1,
                }
            )

        previous_action = previous_action.index_copy(
            0,
            active_indices,
            F.one_hot(actions, len(ACTIONS)).to(state.dtype),
        )
        stopped_positions = torch.nonzero(actions == 3, as_tuple=False).squeeze(1)
        if stopped_positions.numel() > 0:
            stopped_indices = active_indices.index_select(0, stopped_positions)
            active = active.index_fill(0, stopped_indices, False)
        current_probabilities = torch.softmax(model.classifier(state).float(), dim=-1)
        stage_probabilities.append(current_probabilities.detach().cpu())

    while len(stage_probabilities) < max_steps + 1:
        stage_probabilities.append(stage_probabilities[-1].clone())
    for index in range(batch_size):
        if stop_reason[index] is None:
            stop_reason[index] = "max_steps"
    return {
        "initial_probabilities": stage_probabilities[0],
        "final_probabilities": stage_probabilities[-1],
        "stage_probabilities": stage_probabilities,
        "paths": paths,
        "count_t": count_t,
        "count_i": count_i,
        "count_c": count_c,
        "stop_reason": stop_reason,
        "decision_rows": decision_rows,
    }


def normalized_binary_entropy(probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(probabilities.astype(np.float64), 1e-12, 1.0)
    return -(clipped * np.log(clipped)).sum(axis=1) / math.log(probabilities.shape[1])


def build_sample_rows(
    dataset_name: str,
    seed: int,
    ids: Sequence[str],
    labels: np.ndarray,
    traced: Mapping[str, object],
) -> list[dict[str, object]]:
    initial_probabilities = np.asarray(traced["initial_probabilities"], dtype=np.float64)
    final_probabilities = np.asarray(traced["final_probabilities"], dtype=np.float64)
    initial_pred = initial_probabilities.argmax(axis=1)
    final_pred = final_probabilities.argmax(axis=1)
    entropies = normalized_binary_entropy(initial_probabilities)
    paths = traced["paths"]
    count_t = traced["count_t"]
    count_i = traced["count_i"]
    count_c = traced["count_c"]
    reasons = traced["stop_reason"]
    rows: list[dict[str, object]] = []
    for index, sample_id in enumerate(ids):
        steps = int(count_t[index] + count_i[index] + count_c[index])
        rows.append(
            {
                "Dataset": dataset_name,
                "Seed": seed,
                "Sample_ID": str(sample_id),
                "True_Label": int(labels[index]),
                "Initial_Pred": int(initial_pred[index]),
                "Final_Pred": int(final_pred[index]),
                "Initial_Confidence": float(initial_probabilities[index].max()),
                "Initial_Entropy": float(entropies[index]),
                "Final_Confidence": float(final_probabilities[index].max()),
                "Steps_Used": steps,
                "Stop_Reason": str(reasons[index]),
                "Path": ">".join(paths[index]),
                "Count_T": int(count_t[index]),
                "Count_I": int(count_i[index]),
                "Count_C": int(count_c[index]),
                "Used_C": int(count_c[index] > 0),
                "Initial_Correct": int(initial_pred[index] == labels[index]),
                "Final_Correct": int(final_pred[index] == labels[index]),
            }
        )
    return rows


def classification_view(metrics: Mapping[str, float]) -> dict[str, float]:
    return {
        "Accuracy": float(metrics["Accuracy"]),
        "Macro_F1": float(metrics["Macro F1"]),
        "Fake_F1": float(metrics["Fake F1"]),
        "Real_F1": float(metrics["Real F1"]),
    }


def summarize_seed(
    spec: DatasetSpec,
    seed: int,
    checkpoint_id: str,
    sample_paths: pd.DataFrame,
    decision_trace: pd.DataFrame,
    stage_predictions: Mapping[int, Sequence[int]],
    compute_metrics,
) -> dict[str, pd.DataFrame | dict[str, object]]:
    labels = sample_paths["True_Label"].astype(int).to_numpy()
    final_pred = sample_paths["Final_Pred"].astype(int).to_numpy()
    final_metrics = classification_view(compute_metrics(labels, final_pred))
    test_n = len(sample_paths)
    steps = sample_paths["Steps_Used"].astype(int).to_numpy()
    path_counts = sample_paths["Path"].value_counts(dropna=False)
    run_summary: dict[str, object] = {
        "Dataset": spec.name,
        "Seed": seed,
        "Test_N": test_n,
        "Checkpoint_ID": checkpoint_id,
        "Tmax": spec.expected_tmax,
        **final_metrics,
        "Mean_Steps": float(steps.mean()),
        "SD_Steps": float(steps.std(ddof=1)) if test_n > 1 else 0.0,
        "Early_Stop_Rate": float((sample_paths["Stop_Reason"] == "policy_stop").mean()),
        "Cap_Rate": float((sample_paths["Stop_Reason"] == "max_steps").mean()),
        "Budget_Use_Rate": float(steps.mean() / spec.expected_tmax),
        "Mean_T_Count": float(sample_paths["Count_T"].mean()),
        "Mean_I_Count": float(sample_paths["Count_I"].mean()),
        "Mean_C_Count": float(sample_paths["Count_C"].mean()),
        "Cross_Use_Rate": float(sample_paths["Used_C"].mean()),
        "Distinct_Path_Count": int(path_counts.size),
        "Top5_Path_Coverage": float(path_counts.head(5).sum() / test_n),
    }

    length_rows: list[dict[str, object]] = []
    for value in range(spec.expected_tmax + 1):
        count = int((sample_paths["Steps_Used"] == value).sum())
        length_rows.append(
            {
                "Dataset": spec.name,
                "Seed": seed,
                "Steps_Used": value,
                "Count": count,
                "Ratio": count / test_n,
            }
        )

    action_rows: list[dict[str, object]] = []
    for decision_t in range(spec.expected_tmax):
        current = decision_trace.loc[decision_trace["Decision_t"] == decision_t]
        active_n = len(current)
        for action in ACTIONS:
            count = int((current["Action"] == action).sum())
            action_rows.append(
                {
                    "Dataset": spec.name,
                    "Seed": seed,
                    "Decision_t": decision_t,
                    "Active_N": active_n,
                    "Action": action,
                    "Count": count,
                    "Ratio_Among_Active": count / active_n if active_n else np.nan,
                }
            )

    sorted_samples = sample_paths.sort_values(
        ["Initial_Entropy", "Sample_ID"], kind="mergesort"
    ).reset_index(drop=True)
    uncertainty_rows: list[dict[str, object]] = []
    for group_name, indices in zip(
        ("Low", "Medium", "High"),
        np.array_split(np.arange(len(sorted_samples)), 3),
    ):
        group = sorted_samples.iloc[indices]
        uncertainty_rows.append(
            {
                "Dataset": spec.name,
                "Seed": seed,
                "Group": group_name,
                "Group_N": len(group),
                "Entropy_Min": float(group["Initial_Entropy"].min()),
                "Entropy_Max": float(group["Initial_Entropy"].max()),
                "Mean_Steps": float(group["Steps_Used"].mean()),
                "Early_Stop_Rate": float((group["Stop_Reason"] == "policy_stop").mean()),
                "Cross_Use_Rate": float(group["Used_C"].mean()),
            }
        )

    stage_rows: list[dict[str, object]] = []
    for stage in range(spec.expected_tmax + 1):
        predictions = np.asarray(stage_predictions[stage], dtype=np.int64)
        metrics = classification_view(compute_metrics(labels, predictions))
        stage_rows.append(
            {
                "Dataset": spec.name,
                "Seed": seed,
                "Stage": stage,
                "Test_N": test_n,
                **metrics,
            }
        )
    return {
        "run_summary": run_summary,
        "length_distribution": pd.DataFrame(length_rows, columns=LENGTH_DISTRIBUTION_COLUMNS),
        "action_by_step": pd.DataFrame(action_rows, columns=ACTION_BY_STEP_COLUMNS),
        "uncertainty_groups": pd.DataFrame(
            uncertainty_rows, columns=UNCERTAINTY_GROUP_COLUMNS
        ),
        "stagewise_metrics": pd.DataFrame(stage_rows, columns=STAGEWISE_METRIC_COLUMNS),
    }


def assert_close(left: float, right: float, tolerance: float, message: str) -> None:
    if not math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=tolerance):
        raise AssertionError(f"{message}: {left} != {right} (tol={tolerance})")


def validate_seed_result(
    spec: DatasetSpec,
    sample_paths: pd.DataFrame,
    decision_trace: pd.DataFrame,
    length_distribution: pd.DataFrame,
    action_by_step: pd.DataFrame,
    stagewise_metrics: pd.DataFrame,
    run_summary: Mapping[str, object],
    reference_metrics: Mapping[str, float],
    tolerance: float,
) -> None:
    if len(sample_paths) != spec.expected_test_n:
        raise AssertionError(
            f"{spec.name} 测试样本数={len(sample_paths)}，期望={spec.expected_test_n}"
        )
    if sample_paths["Sample_ID"].duplicated().any():
        raise AssertionError("Sample_Paths 存在重复 Sample_ID")
    real_n = int((sample_paths["True_Label"] == 0).sum())
    fake_n = int((sample_paths["True_Label"] == 1).sum())
    if (real_n, fake_n) != (spec.expected_real_n, spec.expected_fake_n):
        raise AssertionError(
            f"标签分布 real/fake={real_n}/{fake_n}，"
            f"期望={spec.expected_real_n}/{spec.expected_fake_n}"
        )
    calculated_steps = (
        sample_paths["Count_T"] + sample_paths["Count_I"] + sample_paths["Count_C"]
    )
    if not calculated_steps.equals(sample_paths["Steps_Used"]):
        raise AssertionError("Steps_Used 不等于 Count_T+Count_I+Count_C")
    if not sample_paths["Steps_Used"].between(0, spec.expected_tmax).all():
        raise AssertionError("Steps_Used 超出 [0,Tmax]")
    stopped = sample_paths["Stop_Reason"] == "policy_stop"
    capped = sample_paths["Stop_Reason"] == "max_steps"
    if not (stopped | capped).all():
        raise AssertionError("存在未知 Stop_Reason")
    if not sample_paths.loc[stopped, "Path"].str.split(">").str[-1].eq("S").all():
        raise AssertionError("policy_stop 路径没有以真实 S 动作结束")
    if not sample_paths.loc[capped, "Steps_Used"].eq(spec.expected_tmax).all():
        raise AssertionError("max_steps 样本没有执行满 Tmax 个非停止动作")
    if sample_paths.loc[capped, "Path"].str.split(">").apply(lambda x: "S" in x).any():
        raise AssertionError("max_steps 路径中出现伪造 S")
    if not decision_trace["Selected_Action_Prob"].between(0.0, 1.0).all():
        raise AssertionError("Selected_Action_Prob 超出 [0,1]")
    if not decision_trace["Active_Before"].eq(1).all():
        raise AssertionError("Decision_Trace 包含非活动样本")
    probability_columns = (
        ("P_Fake_Before", "P_Real_Before"),
        ("P_Fake_After", "P_Real_After"),
    )
    for fake_column, real_column in probability_columns:
        values = decision_trace[[fake_column, real_column]].to_numpy(dtype=float)
        if not ((values >= 0.0) & (values <= 1.0)).all():
            raise AssertionError("Decision_Trace 概率超出 [0,1]")
        if not np.allclose(values.sum(axis=1), 1.0, atol=1e-5, rtol=0.0):
            raise AssertionError("Decision_Trace 二分类概率和不为1")

    traced_paths = (
        decision_trace.sort_values(["Sample_ID", "Decision_t"], kind="mergesort")
        .groupby("Sample_ID", sort=False)["Action"]
        .agg(">".join)
    )
    expected_paths = sample_paths.set_index("Sample_ID")["Path"]
    if not expected_paths.index.isin(traced_paths.index).all():
        raise AssertionError("Decision_Trace 缺少部分样本路径")
    traced_paths = traced_paths.reindex(expected_paths.index)
    if not traced_paths.equals(expected_paths):
        mismatch = expected_paths.index[traced_paths.ne(expected_paths)][0]
        raise AssertionError(f"Sample_Paths 与 Decision_Trace 不一致：Sample_ID={mismatch}")
    for sample_id, group in decision_trace.groupby("Sample_ID", sort=False):
        decisions = group.sort_values("Decision_t")["Decision_t"].astype(int).tolist()
        if decisions != list(range(len(decisions))):
            raise AssertionError(f"Decision_t 不连续：Sample_ID={sample_id}")

    assert_close(float(length_distribution["Count"].sum()), len(sample_paths), 0.0, "长度Count和")
    assert_close(float(length_distribution["Ratio"].sum()), 1.0, 1e-12, "长度Ratio和")
    for decision_t, group in action_by_step.groupby("Decision_t", sort=False):
        active_values = group["Active_N"].unique()
        if len(active_values) != 1:
            raise AssertionError(f"Decision_t={decision_t} 的 Active_N 不一致")
        active_n = int(active_values[0])
        if int(group["Count"].sum()) != active_n:
            raise AssertionError(f"Decision_t={decision_t} 动作Count和不等于Active_N")
        ratios = group["Ratio_Among_Active"]
        if active_n:
            assert_close(float(ratios.sum()), 1.0, 1e-12, f"Decision_t={decision_t} 动作比例和")
        elif not ratios.isna().all():
            raise AssertionError("Active_N=0 时动作比例必须为 NA")
    assert_close(
        float(run_summary["Early_Stop_Rate"]) + float(run_summary["Cap_Rate"]),
        1.0,
        1e-12,
        "Early_Stop_Rate+Cap_Rate",
    )
    if not stagewise_metrics["Test_N"].eq(spec.expected_test_n).all():
        raise AssertionError("Stagewise_Metrics 的 Test_N 发生变化")
    final_stage = stagewise_metrics.loc[
        stagewise_metrics["Stage"] == spec.expected_tmax
    ].iloc[0]
    for metric in REFERENCE_METRICS:
        summary_name = metric.replace(" ", "_")
        assert_close(
            float(final_stage[summary_name]),
            float(run_summary[summary_name]),
            tolerance,
            f"最终Stage与Run_Summary的{metric}",
        )
        assert_close(
            float(run_summary[summary_name]),
            float(reference_metrics[metric]),
            tolerance,
            f"checkpoint参考结果与重新推理的{metric}",
        )


def run_one_seed(
    spec: DatasetSpec,
    modules: ProjectModules,
    checkpoint: CheckpointInfo,
    device: torch.device,
    metric_tolerance: float,
) -> dict[str, pd.DataFrame | dict[str, object]]:
    modules.engine.set_seed(checkpoint.seed)
    payload = torch_load(checkpoint.path)
    state_dict, stored_config, reference_metrics = extract_checkpoint_payload(
        payload, checkpoint.seed
    )
    verify_checkpoint_config(stored_config, modules.config)
    model = modules.model.DynamicReasoner(**modules.config.model_kwargs()).to(device)
    ensure_trace_interface(model)
    if int(model.max_steps) != spec.expected_tmax:
        raise ValueError(
            f"模型 Tmax={model.max_steps}，期望 {spec.expected_tmax}"
        )
    model.load_state_dict(normalized_state_dict(state_dict), strict=True)
    model.eval()

    train_loader, test_loader = modules.dataset.create_dataloaders(
        batch_size=modules.config.BATCH_SIZE,
        num_workers=modules.config.NUM_WORKERS,
        seed=checkpoint.seed,
        pin_memory=device.type == "cuda",
        validate_paths=True,
    )
    del train_loader
    dataset_summary = test_loader.dataset.summary()
    if int(dataset_summary["samples"]) != spec.expected_test_n:
        raise AssertionError(
            f"实际 test samples={dataset_summary['samples']}，期望={spec.expected_test_n}"
        )
    if int(dataset_summary["real_0"]) != spec.expected_real_n or int(
        dataset_summary["fake_1"]
    ) != spec.expected_fake_n:
        raise AssertionError(f"测试集标签分布异常：{dataset_summary}")

    amp_enabled = bool(modules.config.USE_AMP and device.type == "cuda")
    sample_rows: list[dict[str, object]] = []
    trace_rows: list[dict[str, object]] = []
    stage_predictions: dict[int, list[int]] = {
        stage: [] for stage in range(spec.expected_tmax + 1)
    }
    for raw_batch in test_loader:
        batch = modules.engine.move_batch(raw_batch, device)
        labels = batch["label"].long().detach().cpu().numpy()
        ids = [str(value) for value in batch["id"]]
        with modules.engine.autocast_context(device, amp_enabled):
            traced = trace_batch(model, batch)
        sample_rows.extend(build_sample_rows(spec.name, checkpoint.seed, ids, labels, traced))
        for row in traced["decision_rows"]:
            row.update({"Dataset": spec.name, "Seed": checkpoint.seed})
            trace_rows.append(row)
        for stage, probabilities in enumerate(traced["stage_probabilities"]):
            predictions = torch.argmax(probabilities, dim=-1).tolist()
            stage_predictions[stage].extend(int(value) for value in predictions)

    sample_paths = pd.DataFrame(sample_rows, columns=SAMPLE_PATH_COLUMNS)
    decision_trace = pd.DataFrame(trace_rows, columns=DECISION_TRACE_COLUMNS)
    summarized = summarize_seed(
        spec,
        checkpoint.seed,
        checkpoint.identifier,
        sample_paths,
        decision_trace,
        stage_predictions,
        modules.metrics.compute_metrics,
    )
    validate_seed_result(
        spec,
        sample_paths,
        decision_trace,
        summarized["length_distribution"],
        summarized["action_by_step"],
        summarized["stagewise_metrics"],
        summarized["run_summary"],
        reference_metrics,
        metric_tolerance,
    )
    summarized.update(
        {
            "sample_paths": sample_paths,
            "decision_trace": decision_trace,
        }
    )
    del model, test_loader, payload, state_dict
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summarized


def concatenate_frames(
    results: Sequence[dict[str, pd.DataFrame | dict[str, object]]],
    key: str,
    columns: Sequence[str],
) -> pd.DataFrame:
    frames = [item[key] for item in results]
    if not all(isinstance(frame, pd.DataFrame) for frame in frames):
        raise TypeError(f"{key} 不是 DataFrame")
    return pd.concat(frames, ignore_index=True).loc[:, list(columns)]


def validate_all_seeds(
    run_summary: pd.DataFrame,
    sample_paths: pd.DataFrame,
) -> None:
    if tuple(sorted(run_summary["Seed"].astype(int).tolist())) != SEEDS:
        raise AssertionError("Run_Summary 必须且只能包含 seed=42..51")
    if run_summary["Checkpoint_ID"].duplicated().any():
        raise AssertionError("不同 seed 使用了相同 Checkpoint_ID")
    if sample_paths.duplicated(["Dataset", "Seed", "Sample_ID"]).any():
        raise AssertionError("Sample_Paths 存在 dataset+seed+sample_id 重复")


def set_worksheet_format(writer: pd.ExcelWriter, sheet_name: str, frame: pd.DataFrame) -> None:
    worksheet = writer.book[sheet_name]
    worksheet.freeze_panes = "A2"
    worksheet.auto_filter.ref = worksheet.dimensions
    worksheet.sheet_view.showGridLines = False
    for cell in worksheet[1]:
        cell.font = cell.font.copy(bold=True, color="FFFFFF")
        cell.fill = cell.fill.copy(fill_type="solid", fgColor="1F4E78")
    for column_index, name in enumerate(frame.columns, start=1):
        values = [str(name)]
        if not frame.empty:
            values.extend(frame[name].head(1000).fillna("").astype(str).tolist())
        width = min(max(max(len(value) for value in values) + 2, 10), 36)
        worksheet.column_dimensions[worksheet.cell(1, column_index).column_letter].width = width


def write_workbook(
    output_path: Path,
    sheets: Mapping[str, pd.DataFrame],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.stem + ".tmp.xlsx")
    try:
        with pd.ExcelWriter(temporary, engine="openpyxl") as writer:
            for sheet_name, frame in sheets.items():
                frame.to_excel(writer, sheet_name=sheet_name, index=False)
                set_worksheet_format(writer, sheet_name, frame)
        os.replace(temporary, output_path)
    finally:
        if temporary.exists():
            temporary.unlink()


def run_dataset(spec: DatasetSpec, modules: ProjectModules) -> None:
    args = parse_args(spec)
    if args.metric_tolerance < 0:
        raise ValueError("--metric-tolerance 不能为负数")
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"输出已存在：{args.output}；如需覆盖请添加 --overwrite")
    if int(modules.config.MAX_REASONING_STEPS) != spec.expected_tmax:
        raise ValueError(
            f"config.MAX_REASONING_STEPS={modules.config.MAX_REASONING_STEPS}，"
            f"期望={spec.expected_tmax}"
        )
    checkpoints = locate_checkpoints(args.checkpoint_dir, args.checkpoint_pattern)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"请求 {device}，但 CUDA 不可用")

    results: list[dict[str, pd.DataFrame | dict[str, object]]] = []
    for index, checkpoint in enumerate(checkpoints, start=1):
        print(
            f"[{spec.name}] seed {index}/{len(checkpoints)}: "
            f"{checkpoint.seed} | {checkpoint.identifier}"
        )
        results.append(
            run_one_seed(
                spec,
                modules,
                checkpoint,
                device,
                args.metric_tolerance,
            )
        )

    run_summary = pd.DataFrame(
        [item["run_summary"] for item in results],
        columns=RUN_SUMMARY_COLUMNS,
    )
    sample_paths = concatenate_frames(results, "sample_paths", SAMPLE_PATH_COLUMNS)
    decision_trace = concatenate_frames(results, "decision_trace", DECISION_TRACE_COLUMNS)
    length_distribution = concatenate_frames(
        results, "length_distribution", LENGTH_DISTRIBUTION_COLUMNS
    )
    action_by_step = concatenate_frames(results, "action_by_step", ACTION_BY_STEP_COLUMNS)
    uncertainty_groups = concatenate_frames(
        results, "uncertainty_groups", UNCERTAINTY_GROUP_COLUMNS
    )
    stagewise_metrics = concatenate_frames(
        results, "stagewise_metrics", STAGEWISE_METRIC_COLUMNS
    )
    validate_all_seeds(run_summary, sample_paths)
    sheets = {
        "Run_Summary": run_summary,
        "Sample_Paths": sample_paths,
        "Decision_Trace": decision_trace,
        "Length_Distribution": length_distribution,
        "Action_By_Step": action_by_step,
        "Uncertainty_Groups": uncertainty_groups,
        "Stagewise_Metrics": stagewise_metrics,
    }
    write_workbook(args.output, sheets)
    print(f"行为分析完成；唯一结果文件：{args.output}")
