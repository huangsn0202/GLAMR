# -*- coding: utf-8 -*-
"""seed=42；epoch 读取 config；保存最佳指标 XLSX 和行为分析 checkpoint。"""

import config
from engine import resolve_device
from experiment import run_seed, save_single_result


def main() -> None:
    checkpoint_path = config.MODEL_DIR / "zishiy" / "checkpoints" / f"seed_{config.SEED}.pt"
    result = run_seed(config.SEED, resolve_device(), checkpoint_path=checkpoint_path)
    output_path = config.OUTPUT_DIR / "seed_42_best.xlsx"
    save_single_result(result, output_path)
    print(f"指标结果文件：{output_path}")
    print(f"行为分析 checkpoint：{checkpoint_path}")


if __name__ == "__main__":
    main()

