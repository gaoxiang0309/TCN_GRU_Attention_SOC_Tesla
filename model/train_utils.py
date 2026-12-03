"""训练工具：随机种子、设备、DataLoader、单轮训练、checkpoint 与训练循环。

C 方案为单阶段模型（TGAN），与协作模型的两阶段不同：没有 make_fused_sequences、
物理锚、ΔAh 与扰动训练。train_model 只用验证 MSE 选模型并执行早停。
"""
import csv
import math
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import DataLoader


def seed_everything(seed):
    """固定 Python、NumPy 和 PyTorch 随机种子，并设置 cuDNN 以减少运行差异。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_device(value):
    """把 auto/cpu/cuda 选项转换为 torch.device；显式要求不可用 CUDA 时抛出错误。"""
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA不可用；使用 --device cpu")
    return device


def loader(dataset, batch, shuffle, cfg):
    """为窗口 Dataset 建立 DataLoader，并在没有有效窗口时给出明确错误。"""
    if len(dataset) == 0:
        raise ValueError("没有有效窗口，请检查序列长度、边界和窗口配置")
    return DataLoader(dataset, batch_size=batch, shuffle=shuffle, num_workers=cfg.num_workers)


def _sample_weights(dataset, seq_ids, ends, cfg):
    """v2 加权损失权重：早期（接入后 < 阈值）与冷端（-20/-10℃）样本加权。

    只在训练阶段调用；验证保持统一 MSE 口径。0 权重表示关闭对应加权。
    """
    weights = torch.ones(len(seq_ids), dtype=torch.float32)
    for index, seq_id in enumerate(seq_ids.tolist()):
        sequence = dataset.sequences[seq_id]
        end = int(ends[index])
        weight = 1.0
        if (
            cfg.loss_time_weight > 0
            and sequence.elapsed_s is not None
            and float(sequence.elapsed_s[end]) < cfg.loss_time_threshold_s
        ):
            weight *= cfg.loss_time_weight
        if cfg.loss_cold_weight > 0 and getattr(sequence, "temperature", "") in ("-20C", "-10C"):
            weight *= cfg.loss_cold_weight
        weights[index] = weight
    return weights


def run_epoch(batches, model, device, optimizer=None, max_batches=0, grad_clip=1.0, cfg=None):
    """完成一轮训练或验证，返回按样本数加权的 MSE 和实际样本数。

    :param optimizer: 非空时执行反向传播；为 None 时关闭梯度（验证不加权）。
    :param max_batches: 大于 0 时只处理前若干 batch，主要用于 smoke 检查。
    :param cfg: v2 加权损失配置；训练时按 时间/冷端 权重重加权 MSE。
    """
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_samples = 0
    with torch.set_grad_enabled(training):
        for i, (x, y, seq_ids, ends) in enumerate(batches):
            if max_batches and i >= max_batches:
                break
            x = x.to(device)
            y = y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            prediction = model(x)
            # 论文表述为 RMSE 反向传播；MSE 与 RMSE 最优解相同，故用 MSE。
            loss = (prediction - y) ** 2
            if training and cfg is not None:
                weights = _sample_weights(batches.dataset, seq_ids, ends, cfg)
                loss = torch.mean(loss * weights.to(device))
            else:
                loss = torch.mean(loss)
            if not torch.isfinite(loss):
                raise FloatingPointError("发现非有限loss")
            if training:
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            total_loss += loss.detach().item() * len(y)
            total_samples += len(y)
    if not total_samples:
        raise ValueError("本轮无样本")
    return total_loss / total_samples, total_samples


def save_checkpoint(path, payload):
    """先保存临时 checkpoint，再替换目标文件，降低中断导致文件不完整的风险。"""
    path = Path(path)
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def restore(model, path, device):
    """读取 checkpoint，将权重载入模型并设置推理模式，返回 checkpoint 中的其他信息。"""
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state["model"])
    model.to(device).eval()
    return state


def train_model(model, train, validation, cfg, run, device):
    """训练单阶段模型：Adam + MSE，按验证 MSE 保存 best/last 并早停，最后恢复 best。"""
    train_loader = loader(train, cfg.batch_size, True, cfg)
    val_loader = loader(validation, cfg.batch_size, False, cfg)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    best = math.inf
    bad_epochs = 0
    weights = Path(run) / "weights"
    with (Path(run) / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["epoch", "train_mse", "validation_mse", "train_samples", "validation_samples"]
        )
        for epoch in range(1, cfg.epochs + 1):
            train_loss, ntrain = run_epoch(
                train_loader, model, device, optimizer, cfg.max_train_batches, cfg.grad_clip, cfg
            )
            val_loss, nval = run_epoch(
                val_loader, model, device, None, cfg.max_eval_batches, cfg.grad_clip, cfg
            )
            # CSV 同时记录实际参与计算的点数，smoke 运行可能只处理前几个 batch。
            writer.writerow([epoch, train_loss, val_loss, ntrain, nval])
            stream.flush()
            print(
                f"epoch={epoch} train_MSE={train_loss:.7f} val_MSE={val_loss:.7f}", flush=True
            )
            state = dict(
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                epoch=epoch,
                validation_mse=val_loss,
                smoke=cfg.smoke,
            )
            save_checkpoint(weights / "last.pt", state)
            # 只依据验证损失选择 best，测试数据不参与选模。
            if val_loss < best:
                best = val_loss
                bad_epochs = 0
                save_checkpoint(weights / "best.pt", state)
            else:
                bad_epochs += 1
            if cfg.patience and bad_epochs >= cfg.patience:
                break
    restore(model, weights / "best.pt", device)
    return model
