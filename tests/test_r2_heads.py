import importlib.util
import unittest

import numpy as np

if importlib.util.find_spec("torch") is None:
    raise unittest.SkipTest("PyTorch is optional for lightweight checks")
import torch

from magset.r2_heads import R2Head, balanced_weights, decide


class R2HeadTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_each_photo_is_scored_independently_of_its_batch(self):
        inputs = [("v", "vec", 1536), ("g", "grid", 1536), ("t", "set", 1536), ("c", "setmean", 512)]
        batch = {"v": torch.randn(4, 1536), "g": torch.randn(4, 8, 12, 1536), "t": torch.randn(4, 6, 1536),
                 "c": torch.randn(4, 2, 512)}
        for technique in ("globalctx", "none"):
            model = R2Head(inputs, technique).eval()
            with torch.no_grad():
                full = model(batch)
                single = model({k: v[2:3] for k, v in batch.items()})
            self.assertEqual((full[0].shape, full[1].shape), ((4, 2), (4, 4)))
            torch.testing.assert_close(full[0][2:3], single[0], atol=2e-4, rtol=1e-4)
            torch.testing.assert_close(full[1][2:3], single[1], atol=2e-4, rtol=1e-4)

    def test_tile_attention_ignores_tile_order(self):
        model = R2Head([("t", "set", 64)], channels=16).eval()
        x = torch.randn(2, 6, 64)
        with torch.no_grad():
            a, b = model({"t": x}), model({"t": x[:, torch.randperm(6)]})
        torch.testing.assert_close(a[1], b[1], atol=1e-5, rtol=1e-5)

    def test_decision_maps_gate_and_subtype_to_five_labels(self):
        pm = np.array([.2, .5, .9, .7, .6])
        ps = np.eye(4)[[0, 1, 2, 3, 0]] * .9 + .025
        self.assertEqual(decide(pm, ps).tolist(), [0, 2, 3, 4, 1])
        self.assertEqual(decide(pm, ps, threshold=.65).tolist(), [0, 0, 3, 4, 0])
        self.assertEqual(decide(pm, ps, bias=[0, 0, 0, 10]).tolist(), [0, 4, 4, 4, 4])

    def test_patient_weights_give_each_class_and_patient_equal_mass(self):
        labels = np.array([0, 0, 0, 0, 1, 1])
        groups = np.array(["a", "a", "a", "b", "c", "d"])
        w = balanced_weights(labels, groups, "patient")
        self.assertAlmostEqual(w[labels == 0].sum(), w[labels == 1].sum())
        self.assertAlmostEqual(w[groups == "a"].sum(), w[groups == "b"].sum())
        self.assertAlmostEqual(w.mean(), 1.0)


if __name__ == "__main__":
    unittest.main()
