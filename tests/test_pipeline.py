"""自动检查脚本：验证时间索引、因果卷积、窗口对齐、模型形状与权重重载。

使用人工构造的小数组与小模型，不运行正式训练，也不依赖正式测试集调参。
运行方式：在项目目录执行 python -m unittest discover -s tests -v。
"""

import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from config import Config
from model.tgan_model import CausalConv1d, make_model
from model.train_utils import save_checkpoint, restore
from tools.data_loader import Sequence, WindowDataset


class PipelineTests(unittest.TestCase):
    """使用小型模型检查时序索引与训练管线的关键约束。"""

    def setUp(self):
        """每个用例开始前固定线程、随机种子和小模型配置。"""
        torch.set_num_threads(1)
        torch.manual_seed(7)
        self.cfg = Config().smoke_config()

    def sequence(self, n=40, value=0):
        """构造 N 行输入与递增 SOC 标签，方便核对窗口位置。"""
        x = np.full((n, self.cfg.input_features), value, dtype="float32")
        y = np.arange(n, dtype="float32") / n
        return Sequence("example", x, y)

    def test_windows_never_cross_sequences(self):
        """检查两个不同数值的序列不会被同一个窗口混合，且标签对应末端。"""
        a, b = self.sequence(20, 1), self.sequence(20, 2)
        ds = WindowDataset([a, b], 16)
        self.assertEqual(len(ds), 10)
        self.assertTrue(torch.all(ds[4][0] == 1))
        self.assertTrue(torch.all(ds[5][0] == 2))
        self.assertEqual(ds[0][3], 15)
        self.assertAlmostEqual(ds[0][1].item(), float(a.y[15]))

    def test_causal_conv_does_not_see_future(self):
        """修改 t>=5 的输入，确认因果卷积在 t<=4 的输出不变。"""
        conv = CausalConv1d(1, 1, kernel_size=3, dilation=1)
        with torch.no_grad():
            conv.conv.weight.fill_(1.0)
            conv.conv.bias.zero_()
        x = torch.arange(8, dtype=torch.float32).view(1, 1, 8)
        out = conv(x)
        altered = x.clone()
        altered[0, 0, 5:] += 100
        out_altered = conv(altered)
        self.assertTrue(torch.allclose(out[..., :5], out_altered[..., :5]))
        self.assertFalse(torch.allclose(out[..., 5:], out_altered[..., 5:]))

    def test_model_shapes_and_gradients(self):
        """检查输入输出形状、梯度有限性。"""
        model = make_model(self.cfg)
        out = model(torch.randn(2, self.cfg.window, self.cfg.input_features))
        self.assertEqual(tuple(out.shape), (2,))
        out.square().mean().backward()
        self.assertTrue(
            all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        )

    def test_tcn_output_length_preserved(self):
        """TCN 各层使用因果左填充，输出长度与输入一致。"""
        model = make_model(self.cfg)
        x = torch.randn(2, self.cfg.window, self.cfg.input_features)
        with torch.inference_mode():
            tcn_out = model.tcn(x)
        self.assertEqual(tuple(tcn_out.shape), (2, self.cfg.window, self.cfg.tcn_filters))

    def test_checkpoint_roundtrip(self):
        """保存并重载同一模型，要求固定输入的预测逐值一致。"""
        model = make_model(self.cfg).eval()
        x = torch.randn(2, self.cfg.window, self.cfg.input_features)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "best.pt"
            save_checkpoint(path, {"model": model.state_dict()})
            restored = make_model(self.cfg)
            restore(restored, path, torch.device("cpu"))
            torch.testing.assert_close(model(x), restored(x), rtol=0, atol=0)


    def test_feature_augment_shape_and_causal(self):
        """FeatureAugment 输出 [B,L,F+4] 且窗口末端统计值与真实历史一致。"""
        from model.tgan_model import FeatureAugment

        torch.manual_seed(0)
        aug = FeatureAugment(window=20)
        x = torch.randn(2, 45, 4)
        y = aug(x)
        self.assertEqual(tuple(y.shape), (2, 45, 8))
        # 末端 ΔAh_20（通道5）= Ah[44] - Ah[25]（窗口末端与真实 20 步历史一致）
        self.assertAlmostEqual(float(y[0, -1, 5]), float(x[0, -1, 3] - x[0, 25, 3]), places=5)
        # 末端 I_rms_20（通道6）= sqrt(mean(I[25..44]^2))
        i = x[0, -20:, 1]
        self.assertAlmostEqual(float(y[0, -1, 6]), float(torch.sqrt((i * i).mean())), places=4)


if __name__ == "__main__":
    unittest.main()
