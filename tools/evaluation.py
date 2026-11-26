"""评估与结果导出工具：在测试时间网格上比较预测与参考 SOC。

输入为窗口 Dataset、模型和实验元数据；输出预测 CSV 及分工况/分时间桶/汇总指标。
SOC 内部为 0～1，误差报告单位为百分点；原始预测不进行静默裁剪。
未知初始 SOC 版本：predictions.csv 输出接入点、接入后秒数与温度/工况，
便于与主线二 A/B 做共同点/首次出值/早期误差对照。
"""
import csv
import json
from pathlib import Path
import numpy as np
import torch
from model.train_utils import loader


def metrics(reference, predicted):
    """计算样本数、MAE/有符号偏差/P95/RMSE/最大误差和超界数，误差以百分点报告。"""
    reference = np.asarray(reference, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    error = predicted - reference
    if error.size == 0:
        raise ValueError("没有可评估样本")
    return dict(
        n=int(error.size),
        mae_pp=float(np.mean(np.abs(error)) * 100),
        signed_bias_pp=float(np.mean(error) * 100),
        p95_abs_pp=float(np.percentile(np.abs(error), 95) * 100),
        rmse_pp=float(np.sqrt(np.mean(error**2)) * 100),
        max_abs_pp=float(np.max(np.abs(error)) * 100),
        outside_0_1=int(np.sum((predicted < 0) | (predicted > 1))),
    )


def _time_bin(elapsed):
    """把接入后秒数映射到“首次出值/早期/中期/长期”分桶。"""
    if elapsed < 300:
        return "first_valid_to_300s"
    if elapsed < 600:
        return "300_to_600s"
    if elapsed < 1200:
        return "600_to_1200s"
    return "1200s_plus"


def evaluate(dataset, model, cfg, device, output, metadata):
    """逐窗口推理并写出预测 CSV 与分工况/分时间桶/汇总指标。

    :param dataset: 窗口 Dataset，窗口末端为当前目标时刻。
    :param metadata: 数据版本、窗口、smoke 及边界状态等实验信息。
    :return: 同步保存到 metrics.json 的指标字典。
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    groups = {}
    time_groups = {}
    model.to(device).eval()
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "case",
                "source",
                "temperature",
                "kind",
                "access_start_row",
                "access_soc",
                "source_row",
                "elapsed_s",
                "reference_soc",
                "predicted_soc",
            ]
        )
        with torch.inference_mode():
            for x, y, seq_ids, ends in loader(dataset, cfg.batch_size, False, cfg):
                predicted = model(x.to(device)).cpu().numpy()
                reference = y.numpy()
                for i, seq_id in enumerate(seq_ids.tolist()):
                    s = dataset.sequences[seq_id]
                    end = int(ends[i])
                    elapsed = float(s.elapsed_s[end]) if s.elapsed_s is not None else float(end)
                    source_row = (
                        int(s.source_rows[end]) if s.source_rows is not None else s.offset + end
                    )
                    temperature = getattr(s, "temperature", "") or ""
                    kind = getattr(s, "kind", "") or ""
                    writer.writerow(
                        [
                            s.name,
                            s.source,
                            temperature,
                            kind,
                            getattr(s, "access_start_row", 0),
                            getattr(s, "access_soc", None),
                            source_row,
                            elapsed,
                            float(reference[i]),
                            float(predicted[i]),
                        ]
                    )
                    g = groups.setdefault(s.name, [[], []])
                    g[0].append(float(reference[i]))
                    g[1].append(float(predicted[i]))
                    bucket = _time_bin(elapsed)
                    time_key = (temperature or "unknown", bucket)
                    tg = time_groups.setdefault(time_key, [[], []])
                    tg[0].append(float(reference[i]))
                    tg[1].append(float(predicted[i]))

    # 第一步：分别计算每个工况的指标。
    per_case = {}
    for name, values in groups.items():
        per_case[name] = metrics(values[0], values[1])

    # 第二步：合并全部有效点计算加权汇总指标。
    all_refs = []
    all_preds = []
    for values in groups.values():
        all_refs.extend(values[0])
        all_preds.extend(values[1])

    by_time_bin = {}
    for (temperature, bucket), values in sorted(time_groups.items()):
        by_time_bin[f"{temperature}_{bucket}"] = dict(
            temperature=temperature, elapsed_bin=bucket, **metrics(values[0], values[1])
        )

    report = dict(
        **metadata,
        units="percentage_points",
        clipped=False,
        aggregate=metrics(all_refs, all_preds),
        episode_macro_mae_pp=float(np.mean([case["mae_pp"] for case in per_case.values()])),
        per_case=per_case,
        by_time_bin=by_time_bin,
    )
    (output / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (output / "metrics_by_case.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["case", "n", "mae_pp", "signed_bias_pp", "p95_abs_pp", "rmse_pp", "max_abs_pp", "outside_0_1"]
        )
        for name, m in per_case.items():
            writer.writerow(
                [
                    name,
                    m["n"],
                    m["mae_pp"],
                    m["signed_bias_pp"],
                    m["p95_abs_pp"],
                    m["rmse_pp"],
                    m["max_abs_pp"],
                    m["outside_0_1"],
                ]
            )
    with (output / "metrics_by_time.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["group", "n", "mae_pp", "signed_bias_pp", "p95_abs_pp", "rmse_pp"])
        for group, m in by_time_bin.items():
            writer.writerow(
                [group, m["n"], m["mae_pp"], m["signed_bias_pp"], m["p95_abs_pp"], m["rmse_pp"]]
            )
    return report
