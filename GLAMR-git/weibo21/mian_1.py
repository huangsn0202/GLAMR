# -*- coding: utf-8 -*-
"""seeds=42..51；epoch 读取 config；保存指标 XLSX 和行为分析 checkpoint。"""

import config
from engine import resolve_device
from experiment import load_resumable_results, run_seed, save_multi_results


def main() -> None:
    device = resolve_device()
    output_path = config.OUTPUT_DIR / "seeds_42_51_best_metrics.xlsx"
    checkpoint_dir = config.MODEL_DIR / "zishiy" / "checkpoints"
    results, completed = load_resumable_results(
        output_path, checkpoint_dir, config.MULTI_SEEDS
    )
    if results:
        save_multi_results(results, output_path)
    print(f"[续跑] 已完成 {len(completed)}/{len(config.MULTI_SEEDS)} 个种子：{sorted(completed)}")
    for index, seed in enumerate(config.MULTI_SEEDS, start=1):
        if seed in completed:
            print(f"[续跑] 跳过 seed={seed}（指标与 checkpoint 均完整）")
            continue
        print(f"\n实验 {index}/{len(config.MULTI_SEEDS)} | seed={seed}")
        checkpoint_path = checkpoint_dir / f"seed_{seed}.pt"
        result = run_seed(seed, device, checkpoint_path=checkpoint_path)
        results = [item for item in results if int(item["seed"]) != seed]
        results.append(result)
        completed.add(seed)
        save_multi_results(results, output_path)
    print(f"指标结果文件：{output_path}")
    print(f"行为分析 checkpoint：{checkpoint_dir}")


if __name__ == "__main__":
    main()

