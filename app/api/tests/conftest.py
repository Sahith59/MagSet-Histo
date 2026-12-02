from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

import pytest
from fastapi.testclient import TestClient

API_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(API_DIR))

from breakhis_api.config import Settings  # noqa: E402
from breakhis_api.main import create_app  # noqa: E402
from helpers import card  # noqa: E402

FAKE_SOURCE = Path(__file__).parent / "fakes/fake_bundle.py"


@pytest.fixture
def weights(tmp_path):
    uni, conch = tmp_path / "weights/uni.bin", tmp_path / "weights/conch.bin"
    uni.parent.mkdir()
    uni.write_bytes(b"fake uni weights")
    conch.write_bytes(b"fake conch weights")
    return {"uni": uni, "conch": conch, "uni_sha": sha256(uni.read_bytes()).hexdigest(),
            "conch_sha": sha256(conch.read_bytes()).hexdigest()}


@pytest.fixture
def make_bundle(tmp_path, weights):
    root = tmp_path / "bundles"

    def make(folder_name, model_id="uni2h", mode="ok", uni_sha=None, conch=False, name=None, **overrides):
        folder = root / folder_name
        folder.mkdir(parents=True)
        shutil.copyfile(FAKE_SOURCE, folder / "fake_bundle.py")
        if mode != "ok":
            (folder / "mode.txt").write_text(mode)
        spec = {"format": "breakhis-app-bundle-v1", "id": model_id, "python": "fake_bundle:FakeBundle",
                "encoders": {"uni2h": uni_sha or weights["uni_sha"], "conch": weights["conch_sha"] if conch else None},
                "threshold": 0.5, "card": card(name or folder_name), **overrides}
        (folder / "bundle.json").write_text(json.dumps(spec))
        return folder

    make.root = root
    return make


@pytest.fixture
def settings_for(tmp_path, weights):
    def build(**changes):
        values = dict(bundle_dirs=(tmp_path / "bundles",), uni_weights=weights["uni"],
                      conch_weights=weights["conch"], device="cpu", keep_results=False,
                      results_dir=tmp_path / "results")
        values.update(changes)
        return Settings(**values)
    return build


@pytest.fixture
def client_for(settings_for):
    clients = []

    def build(**changes):
        app = create_app(settings_for(**changes))
        client = TestClient(app, raise_server_exceptions=False)
        client.__enter__()
        clients.append(client)
        assert app.state.registry.wait(30), "model loading did not settle"
        return client

    yield build
    for client in clients:
        client.__exit__(None, None, None)


@pytest.fixture
def ready_client(make_bundle, client_for):
    make_bundle("interim-uni2h", "uni2h")
    make_bundle("interim-uni2h-conch", "uni2h-conch", conch=True)
    return client_for()
