"""TCN–GRU–Attention（TGAN）SOC 网络配置：未知初始 SOC 冷启动版本。

C 方案：单阶段因果时序模型。数据与 A/B 同边界：access_episode、局部 Ah 从接入点归零、
m80/m448-N/m1000 划分、同一批接入点（roster_seed=20261118）。窗口按物理秒定义，
点数由采样间隔换算。论文事实与实现假设见 docs/复现假设.md。
"""
from dataclasses import asdict, dataclass, field
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent


@dataclass
class Config:
    # 数据与运行位置：修改路径不会改变原始 MAT 文件。
    source_dir: str = str(
        ROOT.parent.parent / "公开数据集" / "Tesla_Model3_2170" / "解压数据与工具"
    )
    processed_dir: str = str(ROOT / "data" / "unknown_soc_vit_ah")
    # 无 SciPy 环境时的回退源：协作模型项目已清洗的 1 Hz source_file 数据。
    legacy_processed_dir: str = str(
        ROOT.parent.parent / "Transformer_LSTM_SOC_Tesla" / "data" / "processed"
    )
    run_dir: str = str(ROOT / "run" / "train")
    seed: int = 42
    device: str = "auto"

    # 划分：三个集合来自不同电芯，不共享任何原始文件。
    train_cells: list = field(default_factory=lambda: ["m80"])
    validation_cells: list = field(default_factory=lambda: ["m448-N"])
    test_cells: list = field(default_factory=lambda: ["m1000"])
    include_charges: bool = False
    max_parking_seconds: float = 1800.0
    max_gap_seconds: float = 60.0
    # 未知初始 SOC：access_episode 边界（与 A/B 同一批接入点）。
    access_fractions: list = field(default_factory=lambda: [0.2, 0.5, 0.8])
    min_episode_tail_seconds: float = 600.0
    roster_seed: int = 20261118

    # 输入特征：vit 或 vit_ah（论文只用 V/I/T；默认 vit_ah 与 A/B 对齐）。
    feature_set: str = "vit_ah"
    use_ah_feature: bool = True
    input_features: int = 3
    capacity_ah: float = 4.5
    ah_norm_low: float = -1.2
    ah_norm_high: float = 0.2
    normalization: str = "robust_minmax"
    clip_percentile: float = 0.01

    # 采样与窗口。论文窗口为 45 s（1 Hz 下 45 点）；120 s 可对齐 B 的首出时间。
    sample_interval_s: float = 1.0
    window_seconds: float = 45.0
    window: int = 45
    train_stride: int = 5
    eval_stride: int = 20

    # TCN 模块（论文 §3.2）：3 层空洞因果残差块。
    tcn_filters: int = 10
    tcn_kernel: int = 3
    tcn_dilations: list = field(default_factory=lambda: [1, 2, 4])

    # GRU 与全局注意力（论文 §3.3/§3.4；注意力 hidden 与 GRU hidden 相同）。
    gru_hidden: int = 64
    gru_layers: int = 1
    # v2 三项改进：窗口内特征增强 + 加权损失（0 权重表示关闭对应加权）。
    use_extra_features: bool = False  # 追加 ΔAh_5/ΔAh_20/I_rms_20/回馈比例_20 四个因果统计通道
    extra_feature_window: int = 20
    loss_time_weight: float = 0.0  # 接入后 < loss_time_threshold_s 的样本损失权重（0=关闭，v2 配置开启）
    loss_time_threshold_s: float = 300.0
    loss_cold_weight: float = 0.0  # -20/-10℃ 样本损失权重（0=关闭，v2 配置开启）

    # 输出与正则。
    output_activation: str = "leakyrelu"  # 论文式(8)；linear 可选
    leakyrelu_slope: float = 0.01
    dropout: float = 0.05

    # 训练设置。论文为 Adam + 固定 200 轮；lr 论文未给，此处取 1e-3。
    batch_size: int = 128
    epochs: int = 200
    lr: float = 1e-3
    weight_decay: float = 0.0
    patience: int = 20  # 早停属于本项目适配；0 表示禁用（论文固定 200 轮）
    grad_clip: float = 1.0
    num_workers: int = 0

    # 小规模检查设置：用于验证程序链路，不用于报告估计精度。
    smoke: bool = False
    smoke_points: int = 256
    smoke_sequences: int = 2
    max_train_batches: int = 0
    max_eval_batches: int = 0

    def validate(self):
        for name in ("source_dir", "processed_dir", "run_dir", "legacy_processed_dir"):
            path = Path(getattr(self, name))
            if not path.is_absolute():
                path = (ROOT / path).resolve()
            setattr(self, name, str(path))
        self.feature_set = str(self.feature_set).lower()
        if self.feature_set not in {"vit", "vit_ah"}:
            raise ValueError("feature_set 必须是 vit 或 vit_ah")
        self.use_ah_feature = self.feature_set == "vit_ah"
        self.input_features = 4 if self.use_ah_feature else 3
        if self.sample_interval_s <= 0:
            raise ValueError("sample_interval_s 必须为正")
        if self.window_seconds <= 0:
            raise ValueError("window_seconds 必须为正")
        self.window = max(1, int(round(self.window_seconds / self.sample_interval_s)))
        if self.window < 2:
            raise ValueError("window 至少 2 点")
        if self.max_parking_seconds < 0:
            raise ValueError("max_parking_seconds 不能为负")
        if self.max_gap_seconds < 0:
            raise ValueError("max_gap_seconds 不能为负")
        if self.min_episode_tail_seconds <= 0:
            raise ValueError("min_episode_tail_seconds 必须为正")
        if not self.access_fractions or not all(0 < value < 1 for value in self.access_fractions):
            raise ValueError("access_fractions 必须为 (0,1) 内的比例")
        if self.capacity_ah <= 0:
            raise ValueError("capacity_ah 必须为正")
        if self.ah_norm_high <= self.ah_norm_low:
            raise ValueError("ah_norm_high 必须大于 ah_norm_low")
        if self.normalization not in {"robust_minmax", "zscore"}:
            raise ValueError("normalization 必须是 robust_minmax 或 zscore")
        if not (0 <= self.clip_percentile < 50):
            raise ValueError("clip_percentile 必须位于 [0,50)")
        if self.tcn_filters <= 0 or self.tcn_kernel < 2:
            raise ValueError("tcn_filters 必须为正、tcn_kernel 至少为 2")
        if not self.tcn_dilations or not all(value >= 1 for value in self.tcn_dilations):
            raise ValueError("tcn_dilations 必须为非空正整数列表")
        if self.gru_hidden <= 0 or self.gru_layers < 1:
            raise ValueError("gru_hidden 必须为正、gru_layers 至少为 1")
        if self.use_extra_features and not self.use_ah_feature:
            raise ValueError("use_extra_features 需要 feature_set=vit_ah（依赖 Ah 通道）")
        if self.extra_feature_window < 1:
            raise ValueError("extra_feature_window 必须为正")
        if self.loss_time_weight < 0 or self.loss_cold_weight < 0:
            raise ValueError("损失权重不能为负（0 表示关闭）")
        if self.loss_time_threshold_s <= 0:
            raise ValueError("loss_time_threshold_s 必须为正")
        if self.output_activation not in {"leakyrelu", "linear"}:
            raise ValueError("output_activation 必须是 leakyrelu 或 linear")
        if not (0 <= self.dropout < 1):
            raise ValueError("dropout 需要位于 [0,1)")
        if self.batch_size < 1 or self.epochs < 1:
            raise ValueError("batch_size/epochs 必须为正")
        if self.lr <= 0:
            raise ValueError("lr 必须为正")
        splits = [set(self.train_cells), set(self.validation_cells), set(self.test_cells)]
        if any(not s for s in splits) or splits[0] & splits[1] or splits[0] & splits[2] or splits[1] & splits[2]:
            raise ValueError("train/validation/test 电芯必须非空且互不重叠")
        return self

    def smoke_config(self):
        """将当前配置改为少量真实数据的小规模检查设置，随后执行参数检查。"""
        self.smoke = True
        self.window_seconds = 16.0
        self.train_stride = 1
        self.eval_stride = 1
        self.tcn_filters = 4
        self.tcn_kernel = 3
        self.tcn_dilations = [1, 2]
        self.gru_hidden = 4
        self.batch_size = 8
        self.epochs = 1
        self.patience = 1
        self.max_train_batches = 1
        self.max_eval_batches = 1
        return self.validate()

    def save(self, path):
        Path(path).write_text(
            json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8"
        )


def load_config(path=None):
    if path:
        config_values = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg = Config(**config_values)
    else:
        cfg = Config()
    return cfg.validate()
