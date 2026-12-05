"""Raw PNG serving contracts with deterministic CPU reader substitutes and synthetic checkpoints."""
from contextlib import redirect_stdout
from functools import partial
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if importlib.util.find_spec("torch") is None:
    raise unittest.SkipTest("PyTorch is optional for lightweight checks")
import joblib
import numpy as np
from PIL import Image

from magset.hybrid_retrieval import fit_retrieval, predict_retrieval
from magset.hybrid_svm import fit_svm
from magset.native_fields import Fields, digest
from magset.native_hybrid import LABELS, NativeHybrid
from scripts import predict_rapid_hybrid as serving


def descriptor(image, width):
    pixels = np.asarray(image.resize((4, 4), resample=Image.Resampling.NEAREST), dtype=np.float32)
    return np.resize(pixels.ravel() / 255, width)


class TestReaders:
    def __init__(self, *weights):
        self.transforms = [partial(descriptor, width=1536), partial(descriptor, width=512)]

    def encode_batches(self, paths, *, batch_size):
        fields = Fields(paths, self.transforms)
        for start in range(0, len(paths), batch_size):
            rows = [fields[i] for i in range(start, min(start + batch_size, len(paths)))]
            yield dict(zip(("uni", "conch"), map(np.stack, zip(*rows))))


class RapidServingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        rng = np.random.default_rng(713)
        cls.pixels = rng.integers(0, 256, size=(6, 9, 3), dtype=np.uint8)
        cls.image = cls.root / "masked.png"
        Image.fromarray(cls.pixels).save(cls.image)
        cls.copy = cls.root / "other.png"
        cls.copy.write_bytes(cls.image.read_bytes())
        cls.readers = TestReaders()
        n = 15
        labels, groups, indices = np.arange(n) % 5, np.arange(n).astype(str), np.arange(n)
        zooms = np.full(n, 100)
        blocks = [rng.normal(size=(n, w)).astype(np.float32) for w in [1536, 512]]
        texture = [rng.normal(size=(n, w)).astype(np.float32) for w in [1536] * 3 + [512] * 3]
        cls.native = NativeHybrid.fit(*blocks, labels, groups, zooms, {"role": "fold-2"})
        cls.native_path = cls.root / "native.joblib"
        cls.native.save(cls.native_path)
        cls.heads = {"gate_joint": fit_svm(blocks, (labels > 0).astype(int), groups, indices),
                     "retrieval_joint": fit_retrieval(*blocks, labels, groups, zooms)}
        malignant = labels > 0
        for name, feats in (("center_svm_joint", blocks), ("texture_svm_joint", texture)):
            cls.heads[name] = fit_svm(tuple(x[malignant] for x in feats), labels[malignant],
                                      groups[malignant], indices[malignant])
        artifacts = {}
        for name, model in cls.heads.items():
            path = cls.root / (name + ".joblib")
            joblib.dump(model, path)
            artifacts[path.name] = digest(path)
        cls.receipt = {"mode": "fold", "fold": 2, "selected": None,
                       "native_checkpoint_sha256": digest(cls.native_path), "artifacts": artifacts}
        (cls.root / "fit.json").write_text(json.dumps(cls.receipt))
        cls.decision = {"accepted": True, "selected": "center_svm_joint",
                        "candidates": {"center_svm_joint": {"eligible": True, "checks": {"passed": True}}},
                        "fold_evidence": [{"fold": 2, "fit_sha256": digest(cls.root / "fit.json")}]}

    def expected_texture(self):
        p = self.pixels
        # Integer centering leaves one white row above this 6x9 image and two below.
        padded = np.pad(p, ((1, 2), (0, 0), (0, 0)), constant_values=255)
        overview = Image.fromarray(padded)
        corners = [Image.fromarray(p[y:y + 5, x:x + 5]) for y in (0, 1) for x in (0, 4)]
        blocks = []
        for width in (1536, 512):
            crops = np.stack([descriptor(c, width) for c in corners], axis=0)
            blocks.extend([descriptor(overview, width)[None], crops.mean(0, dtype=np.float32)[None],
                           crops.std(0, dtype=np.float32, ddof=0)[None]])
        return tuple(blocks)

    def test_raw_texture_block_order_and_population_deviation(self):
        actual = serving.texture_blocks(self.readers, [self.image])
        self.assertEqual(len(actual), 6)
        for expected, block in zip(self.expected_texture(), actual):
            np.testing.assert_array_equal(expected, block)
            self.assertEqual(block.dtype, np.float32)

    def test_cli_on_two_unlabeled_pngs_for_all_five_routes(self):
        center = tuple(descriptor(Image.fromarray(self.pixels), w)[None] for w in (1536, 512))
        pm, ps = self.native.predict(*center)
        expected = {
            "native_h1": (pm, ps),
            "center_svm_joint": (pm, self.heads["center_svm_joint"].predict_scores(center)),
            "texture_svm_joint": (pm, self.heads["texture_svm_joint"].predict_scores(self.expected_texture())),
            "retrieval_joint": (pm, predict_retrieval(self.heads["retrieval_joint"], *center)),
            "center_full_joint": (self.heads["gate_joint"].predict_scores(center),
                                  self.heads["center_svm_joint"].predict_scores(center)),
        }
        for method, (gate, typer) in expected.items():
            with self.subTest(method=method), patch.object(serving, "FieldReaders", TestReaders):
                stdout = io.StringIO()
                with redirect_stdout(stdout):
                    serving.main(["--method", method, "--fit-dir", str(self.root), "--native-checkpoint",
                                  str(self.native_path), "--uni-weights", "fake", "--conch-weights", "fake",
                                  "--batch-size", "2", str(self.image), str(self.copy)])
                output = [json.loads(row) for row in stdout.getvalue().splitlines()]
                self.assertEqual([row.pop("file") for row in output], [str(self.image), str(self.copy)])
                self.assertEqual(output[0], output[1])
                record = output[0]
                self.assertEqual(list(record["conditional_subtype_scores"]), list(LABELS[1:]))
                self.assertAlmostEqual(record["malignancy_score"], gate[0], places=9)
                np.testing.assert_allclose(list(record["conditional_subtype_scores"].values()), typer[0], atol=1e-9)
                self.assertEqual(record["five_category"], LABELS[1 + typer[0].argmax() if gate[0] >= .5 else 0])
                self.assertEqual(record["malignancy_score_kind"].startswith("uncalibrated"), method == "center_full_joint")
                self.assertEqual(record["conditional_subtype_score_kind"].startswith("uncalibrated"), method != "native_h1")

    def test_accepted_decision_baseline_fallback_and_hash_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "decision.json"
            path.write_text(json.dumps(self.decision))
            model = serving.load_scorer(self.native_path, fit_dir=self.root, decision_path=path)
            self.assertEqual(model.method, "center_svm_joint")
            with self.assertRaisesRegex(ValueError, "differs from the accepted decision"):
                serving.load_scorer(self.native_path, "texture_svm_joint", self.root, path)
            path.write_text(json.dumps({**self.decision, "selected": None, "candidates": {}}))
            baseline = serving.load_scorer(self.native_path, fit_dir=self.root, decision_path=path)
            self.assertEqual(baseline.method, "native_h1")
            changed = dict(self.decision, fold_evidence=[{"fold": 2, "fit_sha256": "invalid"}])
            path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"), patch.object(serving.joblib, "load") as load:
                serving.load_scorer(self.native_path, fit_dir=self.root, decision_path=path)
            load.assert_not_called()

    def test_check_all_fitted_hashes_before_deserialization(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ["center_svm_joint.joblib", "gate_joint.joblib"]:
                (folder / name).write_bytes((self.root / name).read_bytes())
            (folder / "fit.json").write_text(json.dumps(self.receipt))
            with (folder / "gate_joint.joblib").open("ab") as stream:
                stream.write(b"tampered")
            with self.assertRaisesRegex(ValueError, "gate_joint.joblib"), patch.object(serving.joblib, "load") as load:
                serving.load_scorer(self.native_path, "center_full_joint", folder)
            load.assert_not_called()
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"), patch.object(serving.joblib, "load") as load:
                serving.load_scorer(folder / "gate_joint.joblib", "native_h1", folder)
            load.assert_not_called()


    def test_followup_decision_and_registry_bind_the_native_role(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            decision = folder / "decision.json"
            decision.write_text(json.dumps(self.decision))
            head = "center_svm_joint.joblib"
            (folder / head).write_bytes((self.root / head).read_bytes())
            native = NativeHybrid(self.native.uni, self.native.conch, {"role": "development-refit"})
            checkpoint = folder / "opaque.joblib"
            native.save(checkpoint)
            receipt = {**self.receipt, "mode": "followup", "selected": "center_svm_joint",
                       "native_checkpoint_sha256": digest(checkpoint), "decision_sha256": digest(decision)}
            (folder / "fit.json").write_text(json.dumps(receipt))
            scorer = serving.load_scorer(checkpoint, fit_dir=folder, decision_path=decision)
            self.assertEqual(scorer.native.training["role"], "development-refit")
            decision.write_text(json.dumps(self.decision, indent=2))
            with self.assertRaisesRegex(ValueError, "decision.json"):
                serving.load_scorer(checkpoint, fit_dir=folder, decision_path=decision)
            registry = folder / "recovery.json"
            registry.write_text(json.dumps({"models": {"development-refit": {"sha256": digest(checkpoint)}}}))
            with patch.object(serving, "RECOVERY_SHA256", digest(registry)):
                baseline = serving.load_scorer(checkpoint, "native_h1", recovery=registry)
                self.assertEqual(baseline.native.training["role"], "development-refit")
                with self.assertRaisesRegex(ValueError, "no unique role"):
                    serving.load_scorer(self.native_path, "native_h1", recovery=registry)
                registry.write_text("{}")
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    serving.load_scorer(checkpoint, "native_h1", recovery=registry)


if __name__ == "__main__":
    unittest.main()
