"""结果绘图脚本：读取已有 CSV，保存 SOC/误差曲线和训练 loss 曲线。

输入为某次实验的 test 目录；输出 PNG 保存在同一目录。
仅依赖绘图库和 CSV，不需要加载模型或启动训练，可使用 Anaconda base 环境。
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path


def main():
    """解析结果目录，按工况绘制预测/误差曲线，再绘制训练 loss。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dir", required=True, type=Path)
    args = parser.parse_args()
    import matplotlib

    # Agg 后端只保存图像，不在训练机器上弹出交互窗口。
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 一个预测 CSV 可包含多个温度/工况；分组后逐个绘图，避免曲线跨 case 连接。
    groups = defaultdict(list)
    with (args.test_dir / "predictions.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            groups[row["case"]].append(row)
    for case, rows in groups.items():
        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        index = [int(r["source_row"]) for r in rows]
        # 计算仍使用 SOC 小数；仅在显示时换成百分比刻度。
        truth = [100 * float(r["reference_soc"]) for r in rows]
        axes[0].plot(index, truth, label="Reference", color="black")
        values = [100 * float(r["predicted_soc"]) for r in rows]
        axes[0].plot(index, values, label="TGAN", alpha=0.8)
        axes[1].plot(index, [v - y for v, y in zip(values, truth)], label="TGAN")
        axes[0].set_ylabel("SOC (%)")
        axes[1].set_ylabel("Error (pp)")
        axes[1].set_xlabel("Source row index")
        axes[0].set_title(case)
        for ax in axes:
            ax.grid(alpha=0.3)
            ax.legend()
        fig.tight_layout()
        fig.savefig(args.test_dir / f"{case}.png", dpi=160)
        plt.close(fig)
    # 预测结果目录的上一级是实验目录，其中保存了训练历史。
    fig, ax = plt.subplots(figsize=(6, 4))
    path = args.test_dir.parent / "history.csv"
    if path.exists():
        with path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for column in ["train_mse", "validation_mse"]:
            ax.plot(
                [int(r["epoch"]) for r in rows],
                [float(r[column]) for r in rows],
                marker="o",
                label=column,
            )
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(args.test_dir / "training_losses.png", dpi=160)
    plt.close(fig)
    print("Plots:", args.test_dir)


if __name__ == "__main__":
    main()
