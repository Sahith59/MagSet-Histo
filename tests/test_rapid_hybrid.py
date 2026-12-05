"""Regression checks for the fixed single-field subtype comparison."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
from scipy.special import expit, softmax
from sklearn.svm import SVC

from magset.hybrid_svm import class_stem_weights, fit_svm


class RapidSvmTests(unittest.TestCase):
    def test_each_specimen_has_equal_weight_within_its_class(self):
        labels = np.array([1, 1, 1, 2, 2, 2, 2, 2])
        groups = np.array(["a", "a", "b", "a", "a", "c", "c", "c"])
        weights = class_stem_weights(labels, groups)
        self.assertAlmostEqual(weights.mean(), 1)
        for label in np.unique(labels):
            self.assertAlmostEqual(weights[labels == label].sum(), 4)
            for stem in np.unique(groups[labels == label]):
                self.assertAlmostEqual(weights[(groups == stem) & (labels == label)].sum(), 2)

    @unittest.skipIf(importlib.util.find_spec("torch") is None, "fit_svm builds its kernel with PyTorch")
    def test_saved_supports_reproduce_native_sklearn_rbf_for_both_stages(self):
        rng = np.random.default_rng(42)
        groups = np.arange(44) % 11
        ids = np.arange(100, 144)
        arrays = tuple(rng.normal(size=(44, width)).astype("float32") for width in (7, 3))
        queries = tuple(rng.normal(size=(13, width)).astype("float32") for width in (7, 3))
        for labels in (np.arange(44) % 2, 1 + np.arange(44) % 4):
            head = fit_svm(arrays, labels, groups, ids)
            normalized = lambda blocks: np.concatenate([s.transform(x) for s, x in zip(head.normalizers, blocks)], 1) / np.float32(np.sqrt(2))
            baseline = SVC(C=10, kernel="rbf", gamma="scale", break_ties=True)
            baseline.fit(normalized(arrays), labels, sample_weight=class_stem_weights(labels, groups))
            margin = baseline.decision_function(normalized(queries))
            expected = expit(margin) if margin.ndim == 1 else softmax(margin, axis=1)
            result = head.predict_scores(queries)
            np.testing.assert_allclose(result, expected, rtol=0, atol=1e-7)
            np.testing.assert_array_equal(head.support_indices, ids[head.estimator.support_])
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "head.joblib"
                joblib.dump(head, path)
                np.testing.assert_array_equal(joblib.load(path).predict_scores(queries), result)


if __name__ == "__main__":
    unittest.main()
