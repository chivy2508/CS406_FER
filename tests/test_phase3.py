import unittest
import torch
from torch import nn
from models import CBAM, ChannelAttention, SpatialAttention, build_model, load_architecture

class Phase3Tests(unittest.TestCase):
    def test_cbam_mask_and_output(self):
        x = torch.randn(2, 64, 7, 7)
        m = CBAM(64)
        result, cm, sm = m.forward_with_masks(x)
        self.assertEqual(result.shape, x.shape)
        self.assertEqual(tuple(cm.shape), (2, 64, 1, 1))
        self.assertEqual(tuple(sm.shape), (2, 1, 7, 7))
        self.assertTrue(torch.all((cm >= 0) & (cm <= 1)))
        self.assertTrue(torch.all((sm >= 0) & (sm <= 1)))
        torch.testing.assert_close(result, x * cm * sm)
        torch.testing.assert_close(m(x), result)

    def test_cbam_backprop(self):
        x = torch.randn(2, 64, 7, 7, requires_grad=True)
        cbam = CBAM(64)
        cbam(x).square().mean().backward()
        self.assertIsNotNone(x.grad)
        for param in cbam.parameters():
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())

    def test_invalid_shapes(self):
        with self.assertRaises(ValueError):
            ChannelAttention(64, reduction=0)
        with self.assertRaises(ValueError):
            SpatialAttention(6)

    def test_parameter_counts(self):
        for c, expected in [(1408, 247906), (768, 73826)]:
            module = CBAM(c)
            self.assertEqual(sum(p.numel() for p in module.parameters()), expected)

    def test_config_and_baseline_identity(self):
        config = load_architecture()
        self.assertEqual(len(config["models"]), 6)
        model = build_model("M01", pretrained=False, seed=42)
        self.assertIsInstance(model.attention, nn.Identity)
        self.assertEqual(model.stage, 1)
        self.assertFalse(model.backbone.training)
        with self.assertRaises(ValueError):
            model.set_stage(4)

    def test_paired_init_and_rng_isolation(self):
        torch.manual_seed(99)
        rng = torch.random.get_rng_state().clone()
        a = build_model("M01", pretrained=False, seed=42)
        b = build_model("M02", pretrained=False, seed=42)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
        for x, y in ((a.backbone, b.backbone), (a.classifier, b.classifier)):
            for key, val in x.state_dict().items():
                torch.testing.assert_close(val, y.state_dict()[key], rtol=0, atol=0)
        self.assertEqual(b.parameter_summary()["total"] - a.parameter_summary()["total"], 247906)

if __name__ == "__main__":
    unittest.main()
