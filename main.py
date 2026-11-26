"""TGAN（TCN–GRU–Attention）SOC 估计训练入口。

运行顺序：读取配置和数据 → 训练单阶段模型。训练只读取 train/validation；
最终 test 由独立 test.py 执行。数据边界必须为 access_episode（未知初始 SOC）。
"""
import argparse
import json
import platform
from pathlib import Path
import numpy as np
import torch
from config import load_config
from model.tgan_model import make_model
from model.train_utils import get_device, seed_everything, train_model
from tools.data_loader import load_sequences, WindowDataset, sha256
from tools.create_exp_folder import create_exp_folder


def run(args):
    """按 args 指定的配置执行训练，并返回本次实验目录。

    :param args: 命令行解析得到的对象，包含 config、smoke 和 device。
    """
    cfg = load_config(args.config)
    if args.smoke:
        cfg.smoke_config()
    if args.device:
        cfg.device = args.device
    cfg.validate()
    # 检查准备好的数据。未知初始 SOC 任务必须使用 access_episode 边界。
    manifest_path = Path(cfg.processed_dir) / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError("先运行 prepare_unknown_soc.py，见 README")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["boundary_status"] != "access_episode":
        raise ValueError("未知初始 SOC 数据应为 access_episode 边界；请运行 prepare_unknown_soc.py")
    seed_everything(cfg.seed)
    device = get_device(cfg.device)
    # 新建实验目录，保存配置、环境和数据校验值。
    run_dir = create_exp_folder(cfg.run_dir)
    data_sha = sha256(manifest_path)
    cfg.save(run_dir / "config.json")
    environment = dict(
        python=platform.python_version(),
        torch=torch.__version__,
        numpy=np.__version__,
        device=str(device),
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        manifest_sha256=data_sha,
        boundary_status=manifest["boundary_status"],
        feature_set=cfg.feature_set,
        source_mode=manifest.get("source_mode"),
        information_boundary=manifest.get("information_boundary"),
        sampling_interval_s=cfg.sample_interval_s,
        window_seconds=cfg.window_seconds,
        smoke=cfg.smoke,
    )
    (run_dir / "environment.json").write_text(
        json.dumps(environment, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("RUN_DIR:", run_dir, flush=True)
    print(
        "DEVICE:",
        device,
        "| BOUNDARY:",
        manifest["boundary_status"],
        "| FEATURES:",
        cfg.feature_set,
        "| WINDOW:",
        cfg.window,
        "| SMOKE:",
        cfg.smoke,
        flush=True,
    )
    # 只加载训练和验证集。测试集由 test.py 在选模完成后读取。
    train = load_sequences(cfg, "train")
    val = load_sequences(cfg, "validation")
    model = make_model(cfg).to(device)
    train_dataset = WindowDataset(train, cfg.window, cfg.train_stride)
    validation_dataset = WindowDataset(val, cfg.window, cfg.eval_stride)
    train_model(model, train_dataset, validation_dataset, cfg, run_dir, device)
    # 训练结束后打印本次实验目录与后续命令；测试必须单独运行，不会自动执行。
    print("=" * 72, flush=True)
    print("训练阶段完成。RUN_DIR =", run_dir, flush=True)
    print("下一步（在同一 Python 环境执行）：", flush=True)
    print(f'  python test.py --run "{run_dir}"', flush=True)
    print(f'  python plot_results.py --test-dir "{run_dir}/test"', flush=True)
    print(f'  python tools/summarize_predictions.py --test-dir "{run_dir}/test"', flush=True)
    print("=" * 72, flush=True)
    return run_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--smoke", action="store_true", help="小模型/少量真实数据/1轮，非正式实验")
    parser.add_argument("--device", help="auto、cpu或cuda:0")
    args = parser.parse_args()
    run(args)
