"""Discover, verify and instantiate model bundles in the breakhis-app-bundle-v1 format."""
from dataclasses import dataclass
from hashlib import sha256
import importlib
import importlib.util
import json
import logging
from pathlib import Path
import re
import sys
import threading

from .config import MODEL_IDS, REPO_ROOT

log = logging.getLogger("breakhis_api")

FORMAT = "breakhis-app-bundle-v1"
INTERIM_PREFIX = "interim-"
SHA_PATTERN = re.compile(r"^[0-9a-f]{64}$")
PYTHON_PATTERN = re.compile(r"^[A-Za-z_][\w.]*:[A-Za-z_]\w*$")
CARD_KEYS = ("name", "encoders", "summary", "architecture", "evaluation", "limitations")
EVALUATION_KEYS = ("protocol", "unit", "splits", "five_category_accuracy", "binary_accuracy", "macro_f1",
                   "per_class_recall", "sd_five_category", "notes")
RECALL_KEYS = ("benign", "ductal", "lobular", "mucinous", "papillary")
COMPACT_NAME = "pytorch_model.fp16.safetensors"
PROVENANCE_NAME = "provenance.json"


class BundleError(Exception):
    pass


@dataclass(frozen=True)
class BundleSpec:
    folder: Path
    id: str
    python: str
    encoders: dict
    threshold: float
    card: dict

    @property
    def is_interim(self):
        return self.folder.name.startswith(INTERIM_PREFIX)


def _check_card(card):
    if not isinstance(card, dict) or any(key not in card for key in CARD_KEYS):
        raise BundleError(f"card must contain {', '.join(CARD_KEYS)}")
    evaluation = card["evaluation"]
    if not isinstance(evaluation, dict) or any(key not in evaluation for key in EVALUATION_KEYS):
        raise BundleError(f"card.evaluation must contain {', '.join(EVALUATION_KEYS)}")
    recall = evaluation["per_class_recall"]
    if not isinstance(recall, dict) or set(recall) != set(RECALL_KEYS):
        raise BundleError("card.evaluation.per_class_recall must list the five classes")


def read_spec(folder: Path) -> BundleSpec:
    try:
        raw = json.loads((folder / "bundle.json").read_text())
    except (OSError, ValueError) as exc:
        raise BundleError(f"unreadable bundle.json ({type(exc).__name__})") from None
    if not isinstance(raw, dict) or raw.get("format") != FORMAT:
        raise BundleError(f"bundle.json format must be {FORMAT}")
    if raw.get("id") not in MODEL_IDS:
        raise BundleError(f"bundle id must be one of {', '.join(MODEL_IDS)}")
    if not isinstance(raw.get("python"), str) or not PYTHON_PATTERN.match(raw["python"]):
        raise BundleError("python must look like 'module.path:ClassName'")
    encoders = raw.get("encoders")
    if not isinstance(encoders, dict) or not SHA_PATTERN.match(str(encoders.get("uni2h", ""))):
        raise BundleError("encoders must give the UNI2-h SHA-256")
    if not SHA_PATTERN.match(str(encoders.get("conch", ""))):
        raise BundleError("encoders must give the CONCH SHA-256: the served model reads UNI2-h and CONCH")
    threshold = raw.get("threshold", 0.5)
    if not isinstance(threshold, (int, float)) or not 0.0 < float(threshold) < 1.0:
        raise BundleError("threshold must be a number between 0 and 1")
    _check_card(raw.get("card"))
    return BundleSpec(folder, raw["id"], raw["python"], dict(encoders), float(threshold), raw["card"])


def _rank(spec: BundleSpec):
    """Research bundles before interim ones; within each group the folder named exactly like the id first."""
    exact = spec.folder.name in (spec.id, INTERIM_PREFIX + spec.id)
    return (spec.is_interim, not exact, spec.folder.name)


def discover(roots) -> tuple[dict, list]:
    """Return {model_id: [specs in preference order]} and a list of (folder, problem) for invalid bundles."""
    found, problems, seen = {model_id: [] for model_id in MODEL_IDS}, [], set()
    for root in roots:
        root = Path(root)
        folders = [root] if (root / "bundle.json").is_file() else (
            sorted(p for p in root.iterdir() if (p / "bundle.json").is_file()) if root.is_dir() else [])
        for folder in folders:
            key = folder.resolve()
            if key in seen:
                continue
            seen.add(key)
            try:
                spec = read_spec(folder)
            except BundleError as exc:
                problems.append((folder, str(exc)))
                continue
            found[spec.id].append(spec)
    return {model_id: sorted(specs, key=_rank) for model_id, specs in found.items()}, problems


_digests: dict = {}
_digest_lock = threading.Lock()


def file_sha256(path: Path) -> str:
    stat = path.stat()
    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    with _digest_lock:
        if key in _digests:
            return _digests[key]
    result = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    digest = result.hexdigest()
    with _digest_lock:
        _digests[key] = digest
    return digest


def resolve_weights(configured: Path, expected: str, label: str) -> Path:
    """Return a verified weights file: the original checkpoint, or a compact fp16 copy with provenance."""
    if configured.is_file():
        if file_sha256(configured) != expected:
            raise BundleError(f"{label} weights at {configured} do not match the SHA-256 the bundle expects")
        return configured
    compact = configured.parent / COMPACT_NAME
    provenance_path = configured.parent / PROVENANCE_NAME
    if compact.is_file() and provenance_path.is_file():
        provenance = json.loads(provenance_path.read_text())
        if provenance.get("source_sha256") != expected:
            raise BundleError(f"the compact {label} copy was made from different weights than the bundle expects")
        if file_sha256(compact) != provenance.get("compact_sha256"):
            raise BundleError(f"the compact {label} copy failed its SHA-256 check")
        return compact
    raise BundleError(f"{label} weights not found at {configured}")


def load_class(spec: BundleSpec):
    module_name, class_name = spec.python.split(":")
    local_file = spec.folder / (module_name.replace(".", "/") + ".py")
    if local_file.is_file() and "." not in module_name:
        unique = f"breakhis_bundle_{spec.folder.name.replace('-', '_')}_{module_name}"
        module_spec = importlib.util.spec_from_file_location(unique, local_file)
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[unique] = module
        module_spec.loader.exec_module(module)
    else:
        for path in (str(spec.folder), str(REPO_ROOT)):
            if path not in sys.path:
                sys.path.append(path)
        module = importlib.import_module(module_name)
    try:
        return getattr(module, class_name)
    except AttributeError:
        raise BundleError(f"{spec.python} does not define {class_name}") from None
