"""End to end with the licensed weights and installed bundles. Run with: pytest -m integration -s

Uses APP_BUNDLE_DIR / APP_UNI_WEIGHTS / APP_CONCH_WEIGHTS / APP_DEVICE like the server, and the private
sample photos in APP_SAMPLES_DIR (default .local/app-samples). Skips when any of them is missing.
"""
import json
import os
from pathlib import Path
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from breakhis_api.config import REPO_ROOT, Settings
from breakhis_api.main import create_app

pytestmark = pytest.mark.integration
SAMPLES = Path(os.environ.get("APP_SAMPLES_DIR", REPO_ROOT / ".local/app-samples"))
LOAD_TIMEOUT_SECONDS = 900


@pytest.fixture(scope="module")
def live():
    listing = SAMPLES / "samples.json"
    if not listing.is_file():
        pytest.skip(f"no private sample photos in {SAMPLES}")
    settings = Settings.from_env()
    app = create_app(settings)
    with TestClient(app, raise_server_exceptions=False) as client:
        started = time.perf_counter()
        assert app.state.registry.wait(LOAD_TIMEOUT_SECONDS)
        health = client.get("/api/health").json()
        print(f"\nhealth after {time.perf_counter() - started:.1f} s: {json.dumps(health)}")
        if not any(m["status"] == "ready" for m in health["models"]):
            pytest.skip("no real model loaded: " + "; ".join(str(m["detail"]) for m in health["models"]))
        yield client, health, json.loads(listing.read_text())


def test_real_photo_end_to_end(live):
    client, health, samples = live
    ready = [m["id"] for m in health["models"] if m["status"] == "ready"]
    sample = samples[0]
    data = (SAMPLES / sample["file"]).read_bytes()
    for model_id in ready:
        for method in ("gradcam", "gradcam++"):
            started = time.perf_counter()
            response = client.post("/api/predict", data={"model_id": model_id, "method": method},
                                   files={"file": (sample["file"], data, "image/png")})
            wall = time.perf_counter() - started
            assert response.status_code == 200, response.text
            body = response.json()
            assert [h["target"] for h in body["heatmaps"]][0] == "malignant" and len(body["heatmaps"]) == 2
            for heatmap in body["heatmaps"]:
                grid = np.asarray(heatmap["raw"])
                assert grid.shape == (16, 16) and 0 <= grid.min() and grid.max() <= 1 and grid.max() > 0
            print(f"{model_id} {method}: true={sample['label']} final={body['final']['label']} "
                  f"p_malignant={body['step1']['p_malignant']:.4f} timing_ms={body['timing_ms']} wall_s={wall:.2f}")
        again = client.post("/api/predict", data={"model_id": model_id, "explain": "false"},
                            files={"file": (sample["file"], data, "image/png")}).json()
        assert abs(again["step1"]["p_malignant"] - body["step1"]["p_malignant"]) < 1e-4
        assert again["final"] == body["final"]


def test_every_sample_photo_gets_a_valid_answer(live):
    client, health, samples = live
    ready = [m["id"] for m in health["models"] if m["status"] == "ready"]
    for model_id in ready:
        latencies, agreement = [], 0
        for sample in samples:
            data = (SAMPLES / sample["file"]).read_bytes()
            body = client.post("/api/predict", data={"model_id": model_id},
                               files={"file": (sample["file"], data, "image/png")}).json()
            latencies.append(body["timing_ms"]["total"])
            agreement += body["final"]["label"] == sample["label"]
        print(f"{model_id}: {len(samples)} training-set photos, median total {np.median(latencies):.0f} ms, "
              f"{agreement}/{len(samples)} match the label (these photos were in the fit; not an evaluation)")
