import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import scripts.r2_score as score


def fake_split(n_val=4, n_test=3, rng=None):
    y = np.array([0, 1, 2, 3, 4, 1, 0])[: n_val + n_test]
    pm = rng.random(len(y))
    ps = rng.dirichlet(np.ones(4), len(y))
    return {"held": np.arange(len(y)), "n_val": n_val, "y5": y, "patient": np.array(list("aabbccd"))[: len(y)],
            "arms": {"t:a": (pm, ps), "t:b": (1 - pm, ps[:, ::-1])}}


class ScoreTests(unittest.TestCase):
    def test_validation_view_never_contains_test_rows(self):
        split = fake_split(rng=np.random.default_rng(0))
        y, preds = score.view(split, "val")
        self.assertEqual(len(y), 4)
        self.assertTrue(all(len(pm) == 4 for pm, _ in preds.values()))
        split["arms"]["t:a"][0][4:] = np.nan
        frame = score.table([split], "val", ["t:a"])
        self.assertTrue(np.isfinite(frame.five).all())

    def test_test_opening_is_logged_and_capped_per_architecture(self):
        data = [fake_split(rng=np.random.default_rng(s)) for s in range(3)]
        with tempfile.TemporaryDirectory() as tmp:
            score.OPEN_LOG = Path(tmp) / "log.json"
            score.open_test(data, "A", ["t:a"], {})
            score.open_test(data, "A", [], {"pool": ["t:a", "t:b"]})
            with self.assertRaises(PermissionError):
                score.open_test(data, "A", ["t:b"], {})
            score.open_test(data, "B", ["t:b"], {})
            log = json.loads(score.OPEN_LOG.read_text())
            self.assertEqual([e["arch"] for e in log], ["A", "A", "B"])

    def test_nested_selection_uses_only_validation_rows(self):
        rng = np.random.default_rng(1)
        split = fake_split(rng=rng)
        yv = split["y5"][:4]
        perfect = np.where(yv > 0, .9, .1), np.eye(4)[np.clip(yv - 1, 0, 3)]
        bad_test = np.zeros(3), np.full((3, 4), .25)
        split["arms"]["t:val_good"] = tuple(np.concatenate([a, b]) for a, b in zip(perfect, bad_test))
        with tempfile.TemporaryDirectory() as tmp:
            score.OPEN_LOG = Path(tmp) / "log.json"
            out = score.open_test([split], "A", [], {"p": ["t:a", "t:val_good"]})
        self.assertEqual(out["nested[p]"].chosen.tolist(), ["t:val_good"])


if __name__ == "__main__":
    unittest.main()
