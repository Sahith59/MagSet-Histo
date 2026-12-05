"""Move the app's private model files to another computer without the cluster.

  package  On the machine that has them: zip the fitted UNI2-h + CONCH heads and the sample photos from .local/
           with a SHA-256 list. Send the zip privately; never commit or post it.
  install  On the new machine: unpack that zip into .local/, then download UNI2-h and CONCH from Hugging Face at
           the pinned revisions with your own approved access, and check every SHA-256.

The encoder weights are never packaged: their license (CC-BY-NC-ND 4.0) has every user request access themselves.
"""
from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[3]
LOCAL = REPO_ROOT / ".local"
BUNDLE_NAME = "uni2h-conch-lang"
BUNDLE_FILES = ("bundle.json", "heads.pt")
SAMPLES = "app-samples"
SAMPLE_LIST = "samples.json"
CHECKSUMS = "SHA256SUMS"
DEFAULT_PACKAGE = LOCAL / "share/breakhis-app-private.zip"
CHUNK_BYTES = 1 << 20
DISK_HEADROOM_BYTES = 1 << 30


@dataclass(frozen=True)
class Encoder:
    key: str
    repo: str
    revision: str
    env: str
    folder: str
    size: int
    filename: str = "pytorch_model.bin"

    def target(self, local, env):
        override = env.get(self.env, "").strip()
        return Path(override).expanduser() if override else local / "weights" / self.folder / self.filename


ENCODERS = (
    Encoder("uni2h", "MahmoodLab/UNI2-h", "d517a8dd47902dd7c308b3c36f63bce47e7b9a43", "APP_UNI_WEIGHTS", "uni2-h",
            2_725_669_217),
    Encoder("conch", "MahmoodLab/CONCH", "f9ca9f877171a28ade80228fb195ac5d79003357", "APP_CONCH_WEIGHTS", "conch",
            802_235_437),
)


class AssetError(Exception):
    pass


def file_sha256(path):
    digest = sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def package_members(local):
    members = [f"bundles/{BUNDLE_NAME}/{name}" for name in BUNDLE_FILES]
    listing = local / SAMPLES / SAMPLE_LIST
    if listing.is_file():
        members += [f"{SAMPLES}/{SAMPLE_LIST}"]
        members += [f"{SAMPLES}/{entry['file']}" for entry in json.loads(listing.read_text())]
    missing = [member for member in members if not (local / member).is_file()]
    if missing:
        raise AssetError(f"missing in {local}: {', '.join(missing)}")
    return members


def build_package(local, output):
    members = package_members(local)
    checksums = "".join(f"{file_sha256(local / member)}  {member}\n" for member in members)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".partial")
    with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(CHECKSUMS, checksums)
        for member in members:
            archive.write(local / member, member)
    partial.replace(output)
    return members


def parse_checksums(text):
    pairs = (line.split("  ", 1) for line in text.splitlines() if line.strip())
    return {name: digest for digest, name in pairs}


def is_safe_member(name):
    path = PurePosixPath(name)
    return not path.is_absolute() and ".." not in path.parts and path.parts[0] in ("bundles", SAMPLES)


def read_verified(archive, package):
    names = {name for name in archive.namelist() if not name.endswith("/")}
    if CHECKSUMS not in names:
        raise AssetError(f"{package} has no {CHECKSUMS}: it is not a package made by share_assets.py")
    expected = parse_checksums(archive.read(CHECKSUMS).decode())
    rejected = sorted(names - {CHECKSUMS} - set(expected)) + sorted(n for n in expected if not is_safe_member(n))
    if rejected:
        raise AssetError(f"unexpected files in {package}: {', '.join(rejected)}")
    if f"bundles/{BUNDLE_NAME}/bundle.json" not in expected:
        raise AssetError(f"{package} holds no {BUNDLE_NAME} bundle")
    contents = {}
    for name, digest in expected.items():
        if name not in names:
            raise AssetError(f"{name} is listed in {CHECKSUMS} but missing from {package}")
        data = archive.read(name)
        if sha256(data).hexdigest() != digest:
            raise AssetError(f"{name} does not match its SHA-256: the package is damaged, ask for a new copy")
        contents[name] = data
    return contents


def unpack_package(package, local):
    """Verify every file before writing any, then install them under local/."""
    with zipfile.ZipFile(package) as archive:
        contents = read_verified(archive, package)
    for name, data in contents.items():
        target = local / name
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".partial")
        partial.write_bytes(data)
        partial.replace(target)
    return sorted(contents)


def check_disk(folder, needed_bytes):
    existing = next(parent for parent in (folder, *folder.parents) if parent.exists())
    free = shutil.disk_usage(existing).free
    if free < needed_bytes + DISK_HEADROOM_BYTES:
        raise AssetError(f"not enough disk space in {existing}: {free / 1e9:.1f} GB free, "
                         f"need {(needed_bytes + DISK_HEADROOM_BYTES) / 1e9:.1f} GB")


def hf_download(encoder, target):
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError
    except ImportError as error:
        raise AssetError("huggingface_hub is missing: run app/run_api.sh --setup first") from error
    check_disk(target.parent, encoder.size)
    print(f"downloading {encoder.repo} ({encoder.size / 1e9:.2f} GB) from Hugging Face ...", flush=True)
    try:
        path = Path(hf_hub_download(encoder.repo, encoder.filename, revision=encoder.revision,
                                    local_dir=target.parent))
    except GatedRepoError as error:
        raise AssetError(
            f"Hugging Face refused {encoder.repo}. Log in, request access with the form at "
            f"https://huggingface.co/{encoder.repo}, then set HF_TOKEN to a read token of that same account "
            "(https://huggingface.co/settings/tokens).") from error
    except RepositoryNotFoundError as error:
        raise AssetError(f"{encoder.repo} was not found; set HF_TOKEN to a read token of an account approved for it"
                         ) from error
    except HfHubHTTPError as error:
        raise AssetError(f"downloading {encoder.repo} failed: {error}") from error
    if path.resolve() != target.resolve():
        shutil.move(path, target)


def ensure_encoder(encoder, expected, local, env, download):
    target = encoder.target(local, env)
    if target.is_file():
        if file_sha256(target) == expected:
            return f"ok (present, SHA-256 verified): {target}"
        raise AssetError(f"{target} does not match the {encoder.repo} checkpoint the model was trained with "
                         f"(revision {encoder.revision[:12]}). Move it away and run setup again to download it.")
    if env.get(encoder.env, "").strip():
        raise AssetError(f"{encoder.env} points to {target}, which does not exist")
    download(encoder, target)
    if not target.is_file():
        raise AssetError(f"the {encoder.repo} download did not produce {target}")
    if file_sha256(target) != expected:
        target.unlink()
        raise AssetError(f"the downloaded {encoder.repo} file does not match its SHA-256 and was deleted; "
                         "run setup again")
    return f"ok (downloaded, SHA-256 verified): {target}"


def install(local, share, download=hf_download, env=os.environ):
    if share:
        for name in unpack_package(Path(share).expanduser(), local):
            print(f"ok (installed): {local / name}")
    spec_path = local / "bundles" / BUNDLE_NAME / "bundle.json"
    if not spec_path.is_file():
        raise AssetError(f"no model bundle at {spec_path}. Get the package zip from the person who shared the app "
                         "and run: app/setup.sh --share PACKAGE.zip")
    expected = json.loads(spec_path.read_text()).get("encoders", {})
    for encoder in ENCODERS:
        if encoder.key not in expected:
            raise AssetError(f"{spec_path} gives no SHA-256 for {encoder.key}")
        print(ensure_encoder(encoder, expected[encoder.key], local, env, download), flush=True)


def main(argv=None):
    parser = ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    package = commands.add_parser("package", help="zip the private heads and sample photos from .local/")
    package.add_argument("--output", type=Path, default=DEFAULT_PACKAGE)
    setup = commands.add_parser("install", help="unpack a package, then fetch and verify the encoder weights")
    setup.add_argument("--share", type=Path, help="package zip to unpack into .local/")
    args = parser.parse_args(argv)
    os.umask(0o077)
    try:
        if args.command == "package":
            members = build_package(LOCAL, args.output)
            print(f"wrote {args.output} ({args.output.stat().st_size / 1e6:.1f} MB, {len(members)} files). "
                  "Send it privately; it holds no encoder weights.")
        else:
            install(LOCAL, args.share)
    except AssetError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
