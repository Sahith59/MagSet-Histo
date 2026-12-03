from hashlib import sha256
import json

import pytest

from breakhis_api.bundles import BundleError, discover, read_spec, resolve_weights
from helpers import png_bytes, post_photo


def test_research_bundle_is_preferred_over_interim(make_bundle, client_for):
    make_bundle("interim-uni2h-conch")
    make_bundle("uni2h-conch", name="Research UNI2-h + CONCH")
    client = client_for()
    cards = {c["id"]: c for c in client.get("/api/models").json()}
    assert cards["uni2h-conch"]["name"] == "Research UNI2-h + CONCH"
    assert "Loaded uni2h-conch " in client.get("/api/health").json()["models"][0]["detail"]


def test_broken_research_bundle_falls_back_to_interim(make_bundle, client_for):
    make_bundle("interim-uni2h-conch")
    make_bundle("uni2h-conch", mode="fail_init")
    client = client_for()
    health = client.get("/api/health").json()["models"][0]
    assert health["status"] == "ready"
    assert "interim-uni2h-conch" in health["detail"] and "simulated loading failure" in health["detail"]
    assert post_photo(client, png_bytes()).status_code == 200


def test_app_bundle_dir_points_at_a_single_bundle(make_bundle, client_for, tmp_path):
    folder = make_bundle("elsewhere", name="Pointed")
    client = client_for(bundle_dirs=(folder, tmp_path / "missing"))
    assert client.get("/api/models").json()[0]["name"] == "Pointed"


def test_discover_orders_and_reports_invalid_bundles(make_bundle):
    make_bundle("interim-uni2h-conch")
    make_bundle("uni2h-conch-v2")
    make_bundle("uni2h-conch")
    broken = make_bundle("broken")
    (broken / "bundle.json").write_text("{not json")
    found, problems = discover([make_bundle.root])
    assert list(found) == ["uni2h-conch"]
    assert [s.folder.name for s in found["uni2h-conch"]] == ["uni2h-conch", "uni2h-conch-v2", "interim-uni2h-conch"]
    assert [p[0].name for p in problems] == ["broken"]


@pytest.mark.parametrize("change, message", [
    ({"format": "other"}, "format"),
    ({"id": "resnet"}, "bundle id"),
    ({"id": "uni2h"}, "bundle id"),
    ({"python": "not a path"}, "python"),
    ({"encoders": {"uni2h": "abc", "conch": None}}, "encoders"),
    ({"encoders": {"uni2h": "a" * 64, "conch": None}}, "CONCH"),
    ({"threshold": 1.5}, "threshold"),
    ({"card": {"name": "x"}}, "card must contain"),
])
def test_invalid_bundle_json_is_rejected(make_bundle, change, message):
    folder = make_bundle("candidate")
    spec = json.loads((folder / "bundle.json").read_text())
    (folder / "bundle.json").write_text(json.dumps({**spec, **change}))
    with pytest.raises(BundleError, match=message):
        read_spec(folder)


def test_weights_resolve_to_the_original_or_a_verified_compact_copy(tmp_path):
    original = tmp_path / "uni2-h/pytorch_model.bin"
    original.parent.mkdir()
    original.write_bytes(b"original")
    expected = sha256(b"original").hexdigest()
    assert resolve_weights(original, expected, "UNI2-h") == original
    with pytest.raises(BundleError, match="SHA-256"):
        resolve_weights(original, "0" * 64, "UNI2-h")

    original.unlink()
    compact = original.parent / "pytorch_model.fp16.safetensors"
    compact.write_bytes(b"compact")
    provenance = {"source_sha256": expected, "compact_sha256": sha256(b"compact").hexdigest()}
    (original.parent / "provenance.json").write_text(json.dumps(provenance))
    assert resolve_weights(original, expected, "UNI2-h") == compact
    with pytest.raises(BundleError, match="different weights"):
        resolve_weights(original, "1" * 64, "UNI2-h")
    compact.write_bytes(b"tampered")
    with pytest.raises(BundleError, match="failed its SHA-256"):
        resolve_weights(original, expected, "UNI2-h")


def test_missing_weights_are_reported(tmp_path):
    with pytest.raises(BundleError, match="not found"):
        resolve_weights(tmp_path / "nothing.bin", "0" * 64, "CONCH")
