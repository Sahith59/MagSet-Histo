"""Regression checks for group separation and the two distinct hybrid decision rules."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if importlib.util.find_spec("torch") is None:
    raise unittest.SkipTest("PyTorch is optional for lightweight checks")
import numpy as np
import torch

from magset.image_hybrid import balanced_folds, dual_predictions, linked_groups
from magset.native_hybrid import NativeHybrid, output_records
from magset.spatial_hybrid import fit_spatial, predict_spatial
from scripts.replay_native_hybrid import audit_batches


class ImageHybridTests(unittest.TestCase):
    def test_raw_audit_keeps_native_batch_position_and_only_opens_eligible_fields(self):
        eligible = np.array([7, 9, 31, 33, 36, 66])
        batches, positions = audit_batches(eligible, size=70)
        self.assertEqual(list(map(len, batches)), [32, 32, 6])
        self.assertTrue(set(np.concatenate(batches)).issubset(eligible))
        recovered = np.concatenate([np.array(b)[pos] for b, pos in zip(batches, positions)])
        np.testing.assert_array_equal(recovered, eligible)

    def test_final_class_follows_binary_gate_and_uses_conditional_subtype(self):
        p = np.array([.49, .50, .51])
        sub = np.array([[0., 0., 0., 1.], [.25, .25, .25, .25], [.24, .26, .25, .25]])
        records = output_records(p, sub)
        self.assertEqual([r["binary"] for r in records], ["benign", "malignant", "malignant"])
        self.assertEqual([r["five_category"] for r in records], ["benign", "ductal", "lobular"])

    def test_persisted_center_hybrid_replays_its_two_stage_predictions(self):
        rng = np.random.default_rng(10)
        labels = np.tile(np.arange(5), 8)
        uni, conch = [rng.normal(size=(len(labels), width)).astype("float32") for width in (1536, 512)]
        model = NativeHybrid.fit(uni, conch, labels, np.arange(len(labels)), np.repeat(40, len(labels)),
                                 {"role": "unit-test"})
        with TemporaryDirectory() as folder:
            path = Path(folder) / "hybrid.joblib"
            model.save(path)
            restored = NativeHybrid.load(path)
        expected = dual_predictions(model.uni.predict(uni), model.conch.predict(conch))["hybrid_linear"]
        for old, new in zip(expected, restored.predict(uni, conch)):
            np.testing.assert_array_equal(old, new)
        with self.assertRaises(ValueError):
            restored.predict(uni, conch[:-1])

    def test_decoded_duplicates_join_stems_transitively(self):
        stems = ["b","a","b","c","d"]
        pixels = ["x","x","y","y","z"]
        groups = linked_groups(stems,pixels)
        self.assertEqual(list(groups),["a","a","a","a","d"])

    def test_every_stem_stays_in_one_fold(self):
        labels = np.repeat(np.arange(5),8)
        stems = np.repeat(np.arange(20),2)
        idx = np.arange(40)
        folds = balanced_folds(idx, stems, labels, 4)
        np.testing.assert_array_equal(np.sort(np.concatenate(folds)),idx)
        for held in folds:
            fit = np.setdiff1d(idx,held)
            self.assertTrue(set(stems[fit]).isdisjoint(stems[held]))
            self.assertEqual(set(labels[fit]),set(range(5)))

    def test_fixed_blend_uses_distinct_mixes_at_each_stage(self):
        u = (np.array([0.5]),{"linear":np.array([[0.,1.,0.,0.]])})
        c = (np.array([1.0]),{"linear":np.array([[1.,0.,0.,0.]])})
        result = dual_predictions(u,c)
        np.testing.assert_allclose(result["hybrid_linear"][0],[.60])
        np.testing.assert_allclose(result["hybrid_linear"][1],[[.35,.65,0,0]])
        np.testing.assert_array_equal(result["uni_gate_hybrid_linear"][0],u[0])

    def test_joint_classifier_is_invariant_to_detail_crop_order(self):
        n = 25
        rng = np.random.default_rng(47)
        x = [rng.normal(size=(n,5,d)).astype("float32") for d in (6,3)]
        labels = np.arange(n)%5
        old_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            model = fit_spatial(x,labels,np.arange(n),device="cpu")
            original = predict_spatial(model,x,device="cpu")
            permuted = predict_spatial(model,[a[:,[0,4,3,1,2],:] for a in x],device="cpu")
        finally:
            torch.set_num_threads(old_threads)
        for p,q in zip(original,permuted):
            np.testing.assert_allclose(p,q,atol=1e-12,rtol=0)
        self.assertEqual(model["gate"]["fit"]["images"],25)
        self.assertEqual(model["subtype"]["fit"]["images"],20)


if __name__ == "__main__":
    unittest.main()
