from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import zipfile

import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools/share_assets.py"
_spec = importlib.util.spec_from_file_location("share_assets", TOOL)
share_assets = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(share_assets)

UNI_BYTES, CONCH_BYTES = b"uni weights", b"conch weights"


def digest(data):
    return sha256(data).hexdigest()


@pytest.fixture
def source(tmp_path):
    """A .local tree like the one on the machine that trained the model."""
    local = tmp_path / "source"
    bundle = local / "bundles" / share_assets.BUNDLE_NAME
    bundle.mkdir(parents=True)
    spec = {"id": "uni2h-conch", "encoders": {"uni2h": digest(UNI_BYTES), "conch": digest(CONCH_BYTES)}}
    (bundle / "bundle.json").write_text(json.dumps(spec))
    (bundle / "heads.pt").write_bytes(b"head weights")
    (bundle / "verification.json").write_text("{}")
    samples = local / "app-samples"
    samples.mkdir()
    (samples / "sample-01.png").write_bytes(b"photo one")
    (samples / "image.png").write_bytes(b"unrelated screenshot")
    (samples / "samples.json").write_text(json.dumps([{"file": "sample-01.png", "label": "benign"}]))
    return local


@pytest.fixture
def package(source, tmp_path):
    output = tmp_path / "share/package.zip"
    share_assets.build_package(source, output)
    return output


def rewrite_zip(package, replace=None, extra=None):
    with zipfile.ZipFile(package) as old:
        entries = {name: old.read(name) for name in old.namelist()}
    entries.update(replace or {})
    entries.update(extra or {})
    with zipfile.ZipFile(package, "w") as new:
        for name, data in entries.items():
            new.writestr(name, data)


def fake_download(payloads):
    calls = []

    def download(encoder, target):
        calls.append(encoder.key)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payloads[encoder.key])
    download.calls = calls
    return download


def test_package_holds_only_the_bundle_and_listed_samples(package):
    with zipfile.ZipFile(package) as archive:
        names = set(archive.namelist())

    assert names == {
        share_assets.CHECKSUMS,
        f"bundles/{share_assets.BUNDLE_NAME}/bundle.json",
        f"bundles/{share_assets.BUNDLE_NAME}/heads.pt",
        "app-samples/samples.json",
        "app-samples/sample-01.png",
    }


def test_unpack_installs_every_file_unchanged(package, source, tmp_path):
    target = tmp_path / "friend"

    installed = share_assets.unpack_package(package, target)

    assert len(installed) == 4
    for relative in installed:
        assert (target / relative).read_bytes() == (source / relative).read_bytes()


def test_unpack_rejects_a_changed_file_and_installs_nothing(package, tmp_path):
    rewrite_zip(package, replace={f"bundles/{share_assets.BUNDLE_NAME}/heads.pt": b"tampered"})
    target = tmp_path / "friend"

    with pytest.raises(share_assets.AssetError, match="heads.pt"):
        share_assets.unpack_package(package, target)
    assert not target.exists()


@pytest.mark.parametrize("name", ["../escape.txt", "/etc/escape.txt", "bundles/unlisted.bin"])
def test_unpack_rejects_files_outside_the_checksum_list(package, tmp_path, name):
    rewrite_zip(package, extra={name: b"x"})

    with pytest.raises(share_assets.AssetError):
        share_assets.unpack_package(package, tmp_path / "friend")


def test_install_downloads_missing_encoders_and_verifies_them(package, tmp_path):
    local = tmp_path / "friend"
    download = fake_download({"uni2h": UNI_BYTES, "conch": CONCH_BYTES})

    share_assets.install(local, package, download=download, env={})

    assert download.calls == ["uni2h", "conch"]
    assert (local / "weights/uni2-h/pytorch_model.bin").read_bytes() == UNI_BYTES
    assert (local / "weights/conch/pytorch_model.bin").read_bytes() == CONCH_BYTES


def test_install_keeps_encoders_that_already_match(package, tmp_path):
    local = tmp_path / "friend"
    share_assets.install(local, package, download=fake_download({"uni2h": UNI_BYTES, "conch": CONCH_BYTES}), env={})
    again = fake_download({})

    share_assets.install(local, None, download=again, env={})

    assert again.calls == []


def test_install_deletes_a_download_with_the_wrong_hash(package, tmp_path):
    local = tmp_path / "friend"

    with pytest.raises(share_assets.AssetError, match="SHA-256"):
        share_assets.install(local, package, download=fake_download({"uni2h": b"other", "conch": CONCH_BYTES}), env={})
    assert not (local / "weights/uni2-h/pytorch_model.bin").exists()


def test_install_refuses_a_different_existing_checkpoint_without_downloading(package, tmp_path):
    local = tmp_path / "friend"
    existing = local / "weights/uni2-h/pytorch_model.bin"
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"another version")
    download = fake_download({"uni2h": UNI_BYTES, "conch": CONCH_BYTES})

    with pytest.raises(share_assets.AssetError, match="does not match"):
        share_assets.install(local, package, download=download, env={})
    assert download.calls == []
    assert existing.read_bytes() == b"another version"


def test_install_uses_weights_named_by_the_environment(package, tmp_path):
    local = tmp_path / "friend"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "uni.bin").write_bytes(UNI_BYTES)
    (elsewhere / "conch.bin").write_bytes(CONCH_BYTES)
    download = fake_download({})
    env = {"APP_UNI_WEIGHTS": str(elsewhere / "uni.bin"), "APP_CONCH_WEIGHTS": str(elsewhere / "conch.bin")}

    share_assets.install(local, package, download=download, env=env)

    assert download.calls == []
    assert not (local / "weights").exists()


def test_install_without_a_bundle_asks_for_the_package(tmp_path):
    with pytest.raises(share_assets.AssetError, match="--share"):
        share_assets.install(tmp_path / "friend", None, download=fake_download({}), env={})
