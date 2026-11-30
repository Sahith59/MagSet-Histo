"""The fitted two-reader BreakHis classifier and its hard, two-step decision."""
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np

from magset.image_hybrid import NativeHeads, dual_predictions


LABELS = ("benign", "ductal", "lobular", "mucinous", "papillary")
WIDTHS = (1536, 512)
FORMAT = "breakhis-native-h1-v1"


def decisions(malignancy, subtypes):
    """Return the binary route and final class. A tie at the gate goes to malignant."""
    malignant = malignancy >= 0.5
    return malignant, np.where(malignant, 1 + subtypes.argmax(axis=1), 0)


@dataclass
class NativeHybrid:
    uni: NativeHeads
    conch: NativeHeads
    training: dict

    @classmethod
    def fit(cls, uni, conch, labels, groups, zoom, training):
        heads = [NativeHeads.fit(x, labels, groups, zoom, use_landmarks=False) for x in (uni, conch)]
        return cls(*heads, training=dict(training))

    def predict(self, uni, conch):
        for matrix, width in zip((uni, conch), WIDTHS):
            if matrix.ndim != 2 or matrix.shape != (len(uni), width) or not np.isfinite(matrix).all():
                raise ValueError(f"Expected a finite batch of {width}-dimensional field descriptors")
        gate, subtypes = dual_predictions(self.uni.predict(uni), self.conch.predict(conch))["hybrid_linear"]
        if not (np.isfinite(gate).all() and np.isfinite(subtypes).all()
                and ((0 <= gate) & (gate <= 1)).all() and ((0 <= subtypes) & (subtypes <= 1)).all()
                and np.allclose(subtypes.sum(axis=1), 1, rtol=0, atol=1e-7)):
            raise ValueError("Invalid probabilities from the native readers")
        return gate, subtypes

    def save(self, path):
        path = Path(path)
        with NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False) as stream:
            temp = Path(stream.name)
        try:
            joblib.dump({"format": FORMAT, "model": self}, temp, compress=1)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        """Load a trusted project checkpoint produced by save()."""
        payload = joblib.load(path)
        if payload["format"] != FORMAT or not isinstance(payload["model"], cls):
            raise ValueError("Wrong image-hybrid checkpoint")
        model = payload["model"]
        for head, width in zip((model.uni, model.conch), WIDTHS):
            if (head.space.mean.shape != (width,) or head.space.scale.shape != (width,)
                    or head.gate.n_features_in_ != width or head.subtype.n_features_in_ != width
                    or not np.array_equal(head.gate.classes_, [0, 1])
                    or not np.array_equal(head.subtype.classes_, [0, 1, 2, 3])):
                raise ValueError("Checkpoint class order or feature dimensions changed")
        return model


def output_records(malignancy, subtypes):
    route, final = decisions(malignancy, subtypes)
    return [
        {"binary": "malignant" if is_malignant else "benign", "five_category": LABELS[index],
         "probability_malignant": float(p),
         "subtype_probabilities_if_malignant": dict(zip(LABELS[1:], map(float, conditional)))}
        for is_malignant, index, p, conditional in zip(route, final, malignancy, subtypes)
    ]
