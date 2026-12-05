import importlib.util
import unittest

if importlib.util.find_spec("torch") is None:
    raise unittest.SkipTest("PyTorch is optional for lightweight checks")
import torch

from magset.attention_heads import TECHNIQUES, DualStep, GlobalContext, NonLocal, SpatialSequence


class AttentionHeadTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def batch(self, n=3):
        return {"uni_vec": torch.randn(n, 1536), "uni_tok": torch.randn(n, 8, 12, 1536),
                "conch_vec": torch.randn(n, 512), "conch_tok": torch.randn(n, 7, 7, 768),
                "conch_text": torch.nn.functional.normalize(torch.randn(n, 512), dim=-1)}

    def test_every_arm_predicts_each_photo_independently_of_its_batch(self):
        protos = torch.nn.functional.normalize(torch.randn(8, 512), dim=-1)
        for kind in ("uni", "concat", "sslvl"):
            for name in TECHNIQUES:
                model = DualStep(kind, name, protos, 50.).eval()
                batch = self.batch()
                with torch.no_grad():
                    full = model(batch)
                    single = model({k: v[1:2] for k, v in batch.items()})
                self.assertEqual((full[0].shape, full[1].shape), ((3, 2), (3, 4)))
                torch.testing.assert_close(full[0][1:2], single[0], atol=2e-4, rtol=1e-4)
                torch.testing.assert_close(full[1][1:2], single[1], atol=2e-4, rtol=1e-4)

    def test_global_context_adds_one_vector_to_every_position(self):
        x = torch.randn(2, 16, 4, 5)
        added = GlobalContext(16)(x) - x
        torch.testing.assert_close(added, added[:, :, :1, :1].expand_as(added), atol=1e-5, rtol=1e-5)

    def test_nonlocal_pooling_ignores_position_order(self):
        x, block = torch.randn(1, 16, 3, 4), NonLocal(16)
        order = torch.randperm(12)
        moved = x.flatten(2)[:, :, order].reshape_as(x)
        torch.testing.assert_close(block(x).mean((2, 3)), block(moved).mean((2, 3)), atol=1e-5, rtol=1e-5)

    def test_spatial_gate_stays_between_zero_and_twice_the_input(self):
        x = torch.randn(2, 8, 4, 4)
        ratio = SpatialSequence(8)(x) / x
        self.assertTrue(((ratio > 0) & (ratio < 2)).all())


if __name__ == "__main__":
    unittest.main()
