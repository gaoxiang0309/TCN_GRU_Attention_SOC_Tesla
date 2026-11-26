"""实验间收益归因对比工具（P1 拆解 / A-B-C 对照通用）。

读取多个实验目录的 test/predictions.csv（+ metrics.json 元信息），在统一口径上对比：
- 自有网格与 elapsed>=178s 同时间域的整体 MAE/signed/P95/RMSE/max
- 分温度、分时间桶的 MAE 与 signed bias
- 以 --baseline 为基准的收益归因表（Δ = 基线 − 变体，正值为改进），
  分温度 / 分桶 / 同时间域三维度分解
可通过 --external label=path[:col] 挂入 A/B 的预测（如 E10 的
transformer_soc / collaborative_soc）做三方对照。
不依赖 torch，仅用 csv/json/numpy，可在任意环境（含本机）运行。

P1 拆解归因口径：
  基线45s − w120_only 的 ΔMAE   = 窗口（45→120）单独贡献
  基线45s − w45_regonly 的 ΔMAE = 激活/正则（linear、lr 3e-4、dropout 0.1、wd 1e-4）贡献
  P1_w120 的总收益 − 两者之和     = 交互项（通常较小，报告中如实列出）

示例：
python tools/compare_experiments.py \
    --run 基线45s=run/train/基线实验 \
    --run P1_w120=run/train/P1_w120实验 \
    --run w120_only=run/train/w120_only实验 \
    --run w45_reg=run/train/w45_reg实验 \
    --baseline 基线45s \
    --external B=<E10>/test/predictions.csv:transformer_soc \
    --external A=<E10>/test/predictions.csv:collaborative_soc \
    --out-dir run/train/P1拆解对比
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

TEMPERATURES = ("-20C", "-10C", "0C", "10C", "25C", "40C")
BINS = ("first_valid_to_300s", "300_to_600s", "600_to_1200s", "1200s_plus")


def load_predictions(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"找不到预测文件: {path}")
    return list(csv.DictReader(path.open(encoding="utf-8-sig")))


def stats(ref, pred):
    ref = np.asarray(ref, dtype=float)
    pred = np.asarray(pred, dtype=float)
    error = pred - ref
    return dict(
        n=int(len(error)),
        mae=float(np.abs(error).mean() * 100),
        signed=float(error.mean() * 100),
        p95=float(np.percentile(np.abs(error), 95) * 100),
        rmse=float(np.sqrt((error ** 2).mean()) * 100),
        max=float(np.abs(error).max() * 100),
    )


def time_bin(elapsed):
    if elapsed < 300:
        return "first_valid_to_300s"
    if elapsed < 600:
        return "300_to_600s"
    if elapsed < 1200:
        return "600_to_1200s"
    return "1200s_plus"


def collect(rows, pred_col, min_elapsed):
    out = defaultdict(lambda: [[], []])
    for r in rows:
        elapsed = float(r["elapsed_s"])
        if min_elapsed is not None and elapsed < min_elapsed:
            continue
        ref = float(r["reference_soc"])
        pred = float(r[pred_col])
        out["overall"][0].append(ref)
        out["overall"][1].append(pred)
        out[("temperature", r.get("temperature", "unknown"))][0].append(ref)
        out[("temperature", r.get("temperature", "unknown"))][1].append(pred)
        out[("bin", time_bin(elapsed))][0].append(ref)
        out[("bin", time_bin(elapsed))][1].append(pred)
    return {k: stats(v[0], v[1]) for k, v in out.items()}


def fmt(value, width=9, digits=3):
    return f"{value:>{width}.{digits}f}"


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run", action="append", default=[], metavar="LABEL=DIR",
                        help="实验目录（含 test/predictions.csv），可多次")
    parser.add_argument("--external", action="append", default=[], metavar="LABEL=PATH[:COL]",
                        help="外部预测 CSV，可多次；:后指定预测列（默认 predicted_soc）")
    parser.add_argument("--baseline", default=None, help="归因基准的实验 label")
    parser.add_argument("--min-elapsed", type=float, default=178.0,
                        help="同时间域下界秒数（默认 178，与 E10 A/B 对齐）")
    parser.add_argument("--out-dir", default=None, help="输出 attribution_summary.csv 的目录（可选）")
    args = parser.parse_args()

    entries = {}
    for spec in args.run:
        label, dirpath = spec.split("=", 1)
        entries[label] = ("run", Path(dirpath) / "test" / "predictions.csv", "predicted_soc")
    for spec in args.external:
        label, rest = spec.split("=", 1)
        if ":" in rest:
            path, col = rest.rsplit(":", 1)
        else:
            path, col = rest, "predicted_soc"
        entries[label] = ("external", Path(path), col)
    if not entries:
        raise SystemExit("至少给一个 --run 或 --external")

    data = {}
    for label, (kind, path, col) in entries.items():
        rows = load_predictions(path)
        meta = {}
        if kind == "run":
            metrics_path = path.parent / "metrics.json"
            if metrics_path.exists():
                m = json.loads(metrics_path.read_text(encoding="utf-8"))
                meta["first_valid"] = m.get("first_valid_local_target")
                meta["coverage"] = m.get("coverage_ratio")
        data[label] = dict(
            rows=rows,
            col=col,
            meta=meta,
            own=collect(rows, col, None),
            common=collect(rows, col, args.min_elapsed),
        )

    print("=" * 104)
    print(f"总览（同时间域 elapsed>={args.min_elapsed:.0f}s）")
    print(f"{'实验':<12}{'n':>8}{'MAE':>9}{'signed':>9}{'P95':>8}{'RMSE':>8}{'max':>9}  首出/覆盖")
    for label, d in data.items():
        s = d["common"]["overall"]
        fv = d["meta"].get("first_valid", "?")
        cov = d["meta"].get("coverage", "?")
        cov_s = f"{cov:.4f}" if isinstance(cov, float) else str(cov)
        print(f"{label:<12}{s['n']:>8}{fmt(s['mae'])}{fmt(s['signed'])}{fmt(s['p95'],8,2)}"
              f"{fmt(s['rmse'],8,3)}{fmt(s['max'],9,2)}  {fv}/{cov_s}")

    print("\n分温度 MAE（同时间域，pp）")
    print(f"{'实验':<12}" + "".join(f"{t:>9}" for t in TEMPERATURES))
    for label, d in data.items():
        bt = d["common"]
        line = f"{label:<12}" + "".join(
            fmt(bt[("temperature", t)]["mae"]) if ("temperature", t) in bt else f"{'—':>9}"
            for t in TEMPERATURES
        )
        print(line)

    print("\n分时间桶 MAE / signed（同时间域，pp）")
    print(f"{'实验':<12}" + "".join(f"{b:>21}" for b in BINS))
    for label, d in data.items():
        bb = d["common"]
        line = f"{label:<12}" + "".join(
            f"{bb[('bin', b)]['mae']:>11.3f}/{bb[('bin', b)]['signed']:>8.2f}"
            if ("bin", b) in bb else f"{'—':>21}"
            for b in BINS
        )
        print(line)

    if args.baseline and args.baseline in data:
        base = data[args.baseline]["common"]
        print("\n" + "=" * 104)
        print(f"收益归因（vs {args.baseline}，同时间域；Δ=基线-变体，正值=改进）")
        print(f"{'实验':<16}{'ΔMAE':>9}{'Δsigned':>10}{'ΔP95':>9}{'ΔRMSE':>9}{'Δmax':>9}")
        for label, d in data.items():
            if label == args.baseline:
                continue
            b0, s0 = base["overall"], d["common"]["overall"]
            print(f"{label:<16}{fmt(b0['mae'] - s0['mae'])}{fmt(b0['signed'] - s0['signed'],10,2)}"
                  f"{fmt(b0['p95'] - s0['p95'],9,2)}{fmt(b0['rmse'] - s0['rmse'],9,3)}"
                  f"{fmt(b0['max'] - s0['max'],9,2)}")
        print("\n分温度 ΔMAE（同时间域）")
        print(f"{'实验':<16}" + "".join(f"{t:>9}" for t in TEMPERATURES))
        for label, d in data.items():
            if label == args.baseline:
                continue
            line = f"{label:<16}" + "".join(
                fmt(base[("temperature", t)]["mae"] - d["common"][("temperature", t)]["mae"])
                if ("temperature", t) in d["common"] and ("temperature", t) in base
                else f"{'—':>9}"
                for t in TEMPERATURES
            )
            print(line)
        print("\n分桶 ΔMAE（同时间域）")
        print(f"{'实验':<16}" + "".join(f"{b:>19}" for b in BINS))
        for label, d in data.items():
            if label == args.baseline:
                continue
            line = f"{label:<16}" + "".join(
                fmt(base[("bin", b)]["mae"] - d["common"][("bin", b)]["mae"], 19, 3)
                if ("bin", b) in d["common"] and ("bin", b) in base
                else f"{'—':>19}"
                for b in BINS
            )
            print(line)
        print("\n归因口径提示：")
        print("  基线 - w120_only   = 窗口（45→120）单独贡献")
        print("  基线 - w45_regonly = 激活/正则（linear、lr 3e-4、dropout 0.1、wd 1e-4）贡献")
        print("  P1_w120 总收益 - 两者之和 = 交互项（如实报告，不强行归零）")

    if args.out_dir:
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        rows_out = []
        for label, d in data.items():
            for scope, table in (("common", d["common"]), ("own_grid", d["own"])):
                for key, s in table.items():
                    if key == "overall":
                        metric = "overall"
                    else:
                        metric = f"{key[0]}_{key[1]}"
                    rows_out.append(dict(experiment=label, scope=scope, metric=metric, **s))
        csv_path = out / "attribution_summary.csv"
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(
                f, fieldnames=["experiment", "scope", "metric", "n", "mae", "signed", "p95", "rmse", "max"]
            )
            writer.writeheader()
            writer.writerows(rows_out)
        print(f"\nWrote {csv_path}")
    return 0


if __name__ == "__main__":
    main()
