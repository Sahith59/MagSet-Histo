import base64
from io import BytesIO
import struct
import zlib

import numpy as np
from PIL import Image
import pytest
import torch

from breakhis_api.config import DISCLAIMER, MAX_UPLOAD_BYTES
from helpers import png_bytes, post_photo

RED, BLUE, GREEN = (220, 30, 30), (40, 40, 200), (30, 200, 30)


def decode_data_url(url, prefix):
    assert url.startswith(prefix)
    return Image.open(BytesIO(base64.b64decode(url[len(prefix):])))


def error_code(response):
    body = response.json()
    assert set(body) == {"error"} and set(body["error"]) == {"code", "message"}
    return body["error"]["code"]


def png_with_claimed_size(width, height):
    """A tiny PNG whose header claims a huge size; only the header is ever read."""
    def chunk(kind, payload):
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(b"\x00" * 10)) + chunk(b"IEND", b"")


def test_health_reports_ready_models_and_device(ready_client):
    body = ready_client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["device"] == "cpu"
    assert [(m["id"], m["status"]) for m in body["models"]] == [("uni2h-conch", "ready")]
    assert all(m["detail"] for m in body["models"])


def test_health_is_degraded_when_the_model_has_no_bundle(client_for):
    body = client_for().get("/api/health").json()
    assert body["status"] == "degraded"
    assert {m["id"]: m["status"] for m in body["models"]} == {"uni2h-conch": "unavailable"}


def test_health_reports_loading_before_the_loader_runs(make_bundle, settings_for):
    from fastapi.testclient import TestClient
    from breakhis_api.main import create_app

    make_bundle("interim-uni2h-conch")
    with TestClient(create_app(settings_for(), start_loading=False)) as client:
        body = client.get("/api/health").json()
        assert body["status"] == "degraded"
        assert {m["status"] for m in body["models"]} == {"loading"}
        response = post_photo(client, png_bytes())
        assert response.status_code == 503 and error_code(response) == "model_unavailable"


def test_models_returns_cards_with_status_and_disclaimer(ready_client):
    cards = ready_client.get("/api/models").json()
    assert [c["id"] for c in cards] == ["uni2h-conch"]
    for card in cards:
        assert card["status"] == "ready"
        assert card["limitations"][0] == DISCLAIMER
        assert set(card["evaluation"]["per_class_recall"]) == {"benign", "ductal", "lobular", "mucinous", "papillary"}


def test_models_omits_models_without_any_bundle(client_for):
    assert client_for().get("/api/models").json() == []


def test_retired_uni2h_model_is_not_served(make_bundle, client_for):
    make_bundle("uni2h-lang", "uni2h", conch=False)
    make_bundle("interim-uni2h-conch")
    client = client_for()
    assert [c["id"] for c in client.get("/api/models").json()] == ["uni2h-conch"]
    assert [m["id"] for m in client.get("/api/health").json()["models"]] == ["uni2h-conch"]
    response = post_photo(client, png_bytes(RED), model_id="uni2h")
    assert response.status_code == 404 and error_code(response) == "model_unavailable"


def test_predict_malignant_photo_returns_contract_shape(ready_client):
    response = post_photo(ready_client, png_bytes(RED), filename="../secret/dir/photo.png")
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"id", "model_id", "filename", "created_at", "image", "step1", "step2", "final",
                         "heatmaps", "timing_ms", "warnings"}
    assert body["model_id"] == "uni2h-conch" and body["filename"] == "photo.png"
    assert body["created_at"].endswith("Z")
    assert body["image"]["width"] == 700 and body["image"]["height"] == 460
    preview = decode_data_url(body["image"]["preview"], "data:image/jpeg;base64,")
    assert preview.size == (700, 460)
    assert body["step1"]["label"] == "malignant" and body["step1"]["p_malignant"] > 0.5
    assert body["step1"]["threshold"] == 0.5
    assert body["step2"]["applied"] is True and body["step2"]["label"] == "ductal"
    assert abs(sum(body["step2"]["probabilities"].values()) - 1) < 1e-6
    assert {k: body["final"][k] for k in ("label", "display")} == {"label": "ductal", "display": "Ductal carcinoma"}
    expected = body["step1"]["p_malignant"] * body["step2"]["probabilities"]["ductal"]
    assert abs(body["final"]["confidence"] - expected) < 1e-9 and 0 <= body["final"]["confidence"] <= 1
    assert [h["target"] for h in body["heatmaps"]] == ["malignant", "ductal"]
    for heatmap in body["heatmaps"]:
        assert heatmap["method"] == "gradcam"
        overlay = decode_data_url(heatmap["overlay"], "data:image/png;base64,")
        assert overlay.mode == "RGBA" and overlay.size == preview.size
        grid = np.asarray(heatmap["raw"])
        assert grid.shape == (4, 4) and grid.min() >= 0 and grid.max() <= 1
        x0, y0, x1, y1 = heatmap["region"]
        assert 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1
        alpha = np.asarray(overlay)[..., 3]
        inside = alpha[round(y0 * 460) + 1:round(y1 * 460) - 1, round(x0 * 700) + 1:round(x1 * 700) - 1]
        assert inside.min() == 255
    assert set(body["timing_ms"]) == {"total", "encode", "explain"}
    assert body["timing_ms"]["total"] >= body["timing_ms"]["encode"]
    assert DISCLAIMER in body["warnings"]
    assert response.headers["x-research-use"] == DISCLAIMER


def test_predict_benign_photo_still_returns_subtype_map_unapplied(ready_client):
    body = post_photo(ready_client, png_bytes(BLUE)).json()
    assert body["step1"]["label"] == "benign" and body["step1"]["p_malignant"] < 0.5
    assert body["step2"]["applied"] is False and body["step2"]["label"] is None
    assert set(body["step2"]["probabilities"]) == {"ductal", "lobular", "mucinous", "papillary"}
    assert {k: body["final"][k] for k in ("label", "display")} == {"label": "benign", "display": "Benign"}
    assert abs(body["final"]["confidence"] - (1 - body["step1"]["p_malignant"])) < 1e-9
    assert [h["target"] for h in body["heatmaps"]] == ["benign", "mucinous"]
    assert any("step 2 was not applied" in w for w in body["warnings"])


def test_predict_without_explanations_and_with_gradcam_plus_plus(ready_client):
    plain = post_photo(ready_client, png_bytes(RED), explain="false").json()
    assert plain["heatmaps"] == []
    plus = post_photo(ready_client, png_bytes(RED), method="gradcam++").json()
    assert {h["method"] for h in plus["heatmaps"]} == {"gradcam++"}
    assert plain["step1"]["p_malignant"] == plus["step1"]["p_malignant"]


def test_predict_uses_the_hybrid_model(ready_client):
    body = post_photo(ready_client, png_bytes(GREEN), model_id="uni2h-conch").json()
    assert body["model_id"] == "uni2h-conch" and body["final"]["label"] == "benign"


def test_prediction_is_independent_of_other_requests_and_of_batching(ready_client):
    from breakhis_api.imaging import decode_image
    from fakes.fake_bundle import batch_forward

    photo = png_bytes((180, 60, 90))
    first = post_photo(ready_client, photo).json()
    post_photo(ready_client, png_bytes(BLUE))
    post_photo(ready_client, png_bytes(GREEN), method="gradcam++")
    again = post_photo(ready_client, photo).json()
    for key in ("step1", "step2", "final"):
        assert first[key] == again[key]
    assert [h["raw"] for h in first["heatmaps"]] == [h["raw"] for h in again["heatmaps"]]

    bundle, _, _ = ready_client.app.state.registry.ready("uni2h-conch")
    images = [decode_image(png_bytes(c)).rgb for c in ((180, 60, 90), BLUE, GREEN)]
    p_batch, s_batch = batch_forward(bundle, images)
    p_single, s_single = batch_forward(bundle, images[:1])
    assert abs(float(p_batch[0]) - float(p_single[0])) < 1e-6
    assert abs(float(p_batch[0]) - first["step1"]["p_malignant"]) < 1e-6
    assert np.allclose(s_batch[0].detach().numpy(), s_single[0].detach().numpy(), atol=1e-6)


def test_results_endpoint_returns_the_same_json_and_expires(ready_client):
    body = post_photo(ready_client, png_bytes(RED)).json()
    assert ready_client.get(f"/api/results/{body['id']}").json() == body
    store = ready_client.app.state.store
    store.clock = lambda: float("inf")
    response = ready_client.get(f"/api/results/{body['id']}")
    assert response.status_code == 404 and error_code(response) == "not_found"


def test_results_unknown_or_malformed_id_is_not_found(ready_client):
    for result_id in ("00000000-0000-4000-8000-000000000000", "not-a-uuid"):
        response = ready_client.get(f"/api/results/{result_id}")
        assert response.status_code == 404 and error_code(response) == "not_found"


@pytest.mark.parametrize("payload", [b"GIF89a" + b"\x00" * 100, b"hello, not an image", b"%PDF-1.4 fake"])
def test_unsupported_media_is_rejected_by_content_not_name(ready_client, payload):
    response = post_photo(ready_client, payload, filename="photo.png")
    assert response.status_code == 415 and error_code(response) == "unsupported_media"


def test_non_multipart_request_is_unsupported_media(ready_client):
    response = ready_client.post("/api/predict", content=png_bytes(), headers={"content-type": "image/png"})
    assert response.status_code == 415 and error_code(response) == "unsupported_media"


def test_file_over_20_mb_is_too_large(ready_client):
    response = post_photo(ready_client, b"\x89PNG\r\n\x1a\n" + b"\x00" * MAX_UPLOAD_BYTES)
    assert response.status_code == 413 and error_code(response) == "too_large"


def test_photo_over_40_megapixels_is_too_large(ready_client):
    response = post_photo(ready_client, png_with_claimed_size(8000, 6000))
    assert response.status_code == 413 and error_code(response) == "too_large"


def test_decompression_bomb_beyond_pillow_limit_is_too_large(ready_client):
    response = post_photo(ready_client, png_with_claimed_size(20000, 20000))
    assert response.status_code == 413 and error_code(response) == "too_large"


@pytest.mark.parametrize("payload", [png_bytes()[:200], b"\x89PNG\r\n\x1a\n" + b"junk" * 50,
                                     b"\xff\xd8\xff\xe0" + b"\x00" * 64])
def test_corrupt_or_truncated_photo_is_invalid_image(ready_client, payload):
    response = post_photo(ready_client, payload)
    assert response.status_code == 422 and error_code(response) == "invalid_image"


def test_tiny_photo_is_invalid_image(ready_client):
    response = post_photo(ready_client, png_bytes(size=(10, 10)))
    assert response.status_code == 422 and error_code(response) == "invalid_image"


def test_missing_file_and_bad_fields_are_rejected(ready_client):
    response = ready_client.post("/api/predict", data={"model_id": "uni2h-conch"}, files={"other": ("x", b"1")})
    assert response.status_code == 400 and error_code(response) == "invalid_image"
    response = post_photo(ready_client, png_bytes(), method="lime")
    assert response.status_code == 400 and error_code(response) == "invalid_request"
    response = post_photo(ready_client, png_bytes(), explain="maybe")
    assert response.status_code == 400 and error_code(response) == "invalid_request"


def test_unknown_model_is_model_unavailable(ready_client):
    response = post_photo(ready_client, png_bytes(), model_id="resnet")
    assert response.status_code == 404 and error_code(response) == "model_unavailable"


def test_model_that_failed_to_load_is_model_unavailable(make_bundle, client_for):
    make_bundle("interim-uni2h-conch", mode="fail_init")
    client = client_for()
    health = {m["id"]: m for m in client.get("/api/health").json()["models"]}
    assert health["uni2h-conch"]["status"] == "unavailable" and "simulated loading failure" in health["uni2h-conch"]["detail"]
    response = post_photo(client, png_bytes())
    assert response.status_code == 503 and error_code(response) == "model_unavailable"
    cards = client.get("/api/models").json()
    assert cards[0]["status"] == "unavailable"


def test_wrong_encoder_weights_make_the_model_unavailable(make_bundle, client_for):
    make_bundle("interim-uni2h-conch", uni_sha="0" * 64)
    health = {m["id"]: m for m in client_for().get("/api/health").json()["models"]}
    assert health["uni2h-conch"]["status"] == "unavailable" and "SHA-256" in health["uni2h-conch"]["detail"]


def test_failure_inside_the_model_is_internal(make_bundle, client_for):
    make_bundle("interim-uni2h-conch", mode="fail_forward")
    client = client_for()
    response = post_photo(client, png_bytes())
    assert response.status_code == 500 and error_code(response) == "internal"
    assert "simulated" not in response.json()["error"]["message"]
    assert post_photo(client, png_bytes(), explain="false").status_code == 200


def test_bundle_without_gradients_returns_a_warning_instead_of_maps(make_bundle, client_for):
    make_bundle("interim-uni2h-conch", mode="no_grad")
    body = post_photo(client_for(), png_bytes()).json()
    assert body["heatmaps"] == [] and any("No gradcam map" in w for w in body["warnings"])


def test_cors_allows_only_the_frontend_origin(ready_client):
    for origin in ("http://localhost:3000", "http://127.0.0.1:3000"):
        allowed = ready_client.options("/api/predict", headers={
            "Origin": origin, "Access-Control-Request-Method": "POST"})
        assert allowed.headers.get("access-control-allow-origin") == origin
    denied = ready_client.options("/api/predict", headers={
        "Origin": "http://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in denied.headers
    simple = ready_client.get("/api/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in simple.headers


def test_unknown_route_uses_structured_error(ready_client):
    response = ready_client.get("/api/nothing")
    assert response.status_code == 404 and error_code(response) == "not_found"


def test_uploads_and_results_are_not_written_to_disk(ready_client, tmp_path):
    before = sorted(p for p in tmp_path.rglob("*"))
    post_photo(ready_client, png_bytes(RED))
    assert sorted(p for p in tmp_path.rglob("*")) == before


def test_keep_results_writes_json_only_when_enabled(make_bundle, client_for, tmp_path):
    make_bundle("interim-uni2h-conch")
    client = client_for(keep_results=True)
    body = post_photo(client, png_bytes(RED)).json()
    assert (tmp_path / "results" / f"{body['id']}.json").is_file()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple MPS")
def test_predict_on_mps(make_bundle, client_for):
    make_bundle("interim-uni2h-conch")
    client = client_for(device="mps")
    assert client.get("/api/health").json()["device"] == "mps"
    body = post_photo(client, png_bytes(RED), method="gradcam++").json()
    assert body["final"]["label"] == "ductal" and len(body["heatmaps"]) == 2


def test_malformed_multipart_body_is_invalid_request(ready_client):
    body = b"--XYZ\r\nContent-Disposition: form-data; name=\"model_id\"\r\n\r\nuni2h-conch\r\n--XYZ\r\ngarbage-without-headers"
    response = ready_client.post("/api/predict", content=body,
                                 headers={"content-type": "multipart/form-data; boundary=XYZ"})
    assert response.status_code in (400, 422) and error_code(response) in ("invalid_request", "invalid_image")
