"""Service limits and environment configuration."""
from dataclasses import dataclass
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL_IDS = ("uni2h-conch",)
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 40_000_000
MIN_SIDE = 32
PREVIEW_LONG_SIDE = 1024
RESULT_TTL_SECONDS = 30 * 60
MAX_STORED_RESULTS = 64
# The web app on this machine, under either loopback name.
FRONTEND_ORIGINS = ("http://localhost:3000", "http://127.0.0.1:3000")
DISCLAIMER = "Research use only. Not a medical device."


@dataclass(frozen=True)
class Settings:
    bundle_dirs: tuple[Path, ...]
    uni_weights: Path
    conch_weights: Path
    device: str
    keep_results: bool
    results_dir: Path
    result_ttl_seconds: int = RESULT_TTL_SECONDS
    max_results: int = MAX_STORED_RESULTS

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        local = REPO_ROOT / ".local"
        default_bundles = local / "bundles"
        override = env.get("APP_BUNDLE_DIR", "").strip()
        bundle_dirs = (Path(override).expanduser(), default_bundles) if override else (default_bundles,)
        device = env.get("APP_DEVICE", "auto").strip().lower() or "auto"
        if device not in ("auto", "mps", "cpu", "cuda"):
            raise ValueError("APP_DEVICE must be auto, mps, cpu or cuda")
        return cls(
            bundle_dirs=bundle_dirs,
            uni_weights=Path(env.get("APP_UNI_WEIGHTS", local / "weights/uni2-h/pytorch_model.bin")).expanduser(),
            conch_weights=Path(env.get("APP_CONCH_WEIGHTS", local / "weights/conch/pytorch_model.bin")).expanduser(),
            device=device,
            keep_results=env.get("APP_KEEP_RESULTS", "") == "1",
            results_dir=Path(env.get("APP_RESULTS_DIR", local / "app-results")).expanduser(),
        )
