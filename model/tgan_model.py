"""TCN–GRU–Attention（TGAN）SOC 回归网络。

结构（Yang et al., J. Energy Storage 72 (2023) 108774）：
  输入 [B,L,F]（F=3 为 V/I/T，F=4 为 V/I/T/局部Ah）
  → TCN：空洞因果残差块（默认 dilations=[1,2,4]、kernel=3、filters=10、因果左填充）
  → GRU：单向、hidden=64、batch_first
  → 全局注意力：query=末位隐状态 h_T（或末多帧平均，attention_query 可配），
    S(q,h_s)=q^T·Wa·h_s，softmax 加权求和得上下文 C，S̃=tanh(Wb·[C;q])
  → y = leakyrelu(Wc·S̃ + b)
论文的 Wa/Wb 无偏置（与 Table A1 的 4096/8192 对齐）。
"""
import torch
from torch import nn
from torch.nn import functional as F


class CausalConv1d(nn.Module):
    """因果一维卷积：只在左侧补 (kernel-1)*dilation 个零，保证不读未来。"""

    def __init__(self, in_channels, out_channels, kernel_size, dilation=1):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size, dilation=dilation, padding=0
        )

    def forward(self, x):
        x = F.pad(x, (self.padding, 0))
        return self.conv(x)


class TCNResidualBlock(nn.Module):
    """论文 Fig.2 残差块：DilatedCausalConv → BN → ReLU → Dropout ×2 + 1×1 捷径 + ReLU。"""

    def __init__(self, in_channels, out_channels, kernel_size, dilation, dropout):
        super().__init__()
        self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size, dilation)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size, dilation)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.shortcut = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        h = self.dropout(self.relu(self.bn1(self.conv1(x))))
        h = self.dropout(self.relu(self.bn2(self.conv2(h))))
        return self.relu(h + self.shortcut(x))


class TCN(nn.Module):
    """堆叠空洞因果残差块；输出 [B, filters, L]。"""

    def __init__(self, input_features, filters, kernel_size, dilations, dropout):
        super().__init__()
        self.blocks = nn.ModuleList()
        in_channels = input_features
        for dilation in dilations:
            self.blocks.append(
                TCNResidualBlock(in_channels, filters, kernel_size, dilation, dropout)
            )
            in_channels = filters
        self.out_channels = filters

    def forward(self, x):
        x = x.transpose(1, 2)  # [B,L,F] -> [B,F,L]
        for block in self.blocks:
            x = block(x)
        return x.transpose(1, 2)  # [B,F,L] -> [B,L,F]


class GlobalAttention(nn.Module):
    """全局注意力：query 可取末位隐状态 h_T（last，论文假设）或最后若干帧平均（avg），
    S(q,h_s)=q^T·Wa·h_s，softmax 加权得 C=Σα_s·h_s，S̃=tanh(Wb·[C;q])。
    Wa/Wb 无偏置（对齐论文参数表）。
    """

    def __init__(self, hidden_size, query_mode="last", query_window=8):
        super().__init__()
        self.query_mode = query_mode
        self.query_window = query_window
        self.wa = nn.Linear(hidden_size, hidden_size, bias=False)
        self.wb = nn.Linear(2 * hidden_size, hidden_size, bias=False)
        self.tanh = nn.Tanh()

    def forward(self, hidden):
        # hidden: [B,L,H]
        if self.query_mode == "avg":
            window = min(self.query_window, hidden.size(1))
            query = hidden[:, -window:].mean(dim=1)  # [B,H]，末 window 帧平均
        else:
            query = hidden[:, -1]  # [B,H]
        key = torch.matmul(query, self.wa.weight)  # [B,H] = Wa^T·q（2D matmul，走 cuBLAS）
        # 分数用逐元素乘积+求和实现，与 3D bmm（hidden @ key.unsqueeze(-1)）数学等价；
        # 这样反向传播不会触发 triton 的 bmm_outer_product JIT 内核
        # （其 gcc 编译依赖系统 Python.h，缺 python3.10-dev 时训练会报错）。
        scores = (hidden * key.unsqueeze(1)).sum(dim=-1)  # [B,L] = h_s·key
        alpha = torch.softmax(scores, dim=-1)  # [B,L]
        context = torch.sum(hidden * alpha.unsqueeze(-1), dim=1)  # [B,H]
        return self.tanh(self.wb(torch.cat([context, query], dim=-1)))  # [B,H]


class TGAN(nn.Module):
    """TCN–GRU–Attention 网络，输出 [B] SOC 估计。"""

    def __init__(self, cfg):
        super().__init__()
        self.input_features = cfg.input_features
        self.tcn = TCN(
            cfg.input_features, cfg.tcn_filters, cfg.tcn_kernel, cfg.tcn_dilations, cfg.dropout
        )
        self.gru = nn.GRU(cfg.tcn_filters, cfg.gru_hidden, cfg.gru_layers, batch_first=True)
        self.dropout = nn.Dropout(cfg.dropout)
        self.attention = GlobalAttention(
            cfg.gru_hidden, cfg.attention_query, cfg.attention_query_window
        )
        self.dense = nn.Linear(cfg.gru_hidden, 1)
        self.output_activation = cfg.output_activation
        self.leakyrelu_slope = cfg.leakyrelu_slope
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x):
        if x.ndim != 3 or x.shape[-1] != self.input_features:
            raise ValueError(f"输入必须为[B,L,{self.input_features}]")
        tcn_out = self.dropout(self.tcn(x))  # 论文：每个模块后 dropout 0.05
        hidden, _ = self.gru(tcn_out)  # [B,L,H]
        hidden = self.dropout(hidden)
        context = self.attention(hidden)  # [B,H]
        raw = self.dense(context).squeeze(-1)  # [B]
        if self.output_activation == "leakyrelu":
            return F.leaky_relu(raw, self.leakyrelu_slope)
        return raw


def make_model(cfg):
    return TGAN(cfg)
