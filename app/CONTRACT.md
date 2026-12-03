# BreakHis app: interface contract (backend <-> frontend <-> model bundles)

Research use only. Not a medical device. Every screen and response repeats this.

## Runtime
- Backend: FastAPI in `app/api`, `http://127.0.0.1:8000`. Frontend: Next.js in `app/web`, `http://localhost:3000` (also reachable as `http://127.0.0.1:3000`). CORS allows only those two frontend origins.
- One photo per prediction. Accepted: PNG, JPEG, TIFF; max 20 MB; max 40 megapixels; converted to RGB.

## HTTP API (JSON, snake_case)
`GET /api/health` -> `{ "status": "ok"|"degraded", "device": "mps"|"cpu"|"cuda", "models": [{"id": str, "status": "ready"|"loading"|"unavailable", "detail": str|null}] }`

`GET /api/models` -> list of model cards:
```
{ "id": "uni2h-conch", "name": str, "encoders": [str], "summary": str,
  "architecture": [ {"step": str, "detail": str} ],
  "evaluation": { "protocol": str, "unit": "photo", "splits": int,
                  "five_category_accuracy": float, "binary_accuracy": float, "macro_f1": float,
                  "per_class_recall": {"benign": f, "ductal": f, "lobular": f, "mucinous": f, "papillary": f},
                  "sd_five_category": float, "notes": [str],
                  "confidence_calibration": {"source": str, "definition": str,          // optional
                      "bins": [{"lower": f, "upper": f, "accuracy": f, "photos": int, "share": f}]} },
  "limitations": [str], "status": "ready"|"loading"|"unavailable" }
```

`POST /api/predict` multipart: `file` (image), `model_id`, `explain` ("true"|"false", default true), `method` ("gradcam"|"gradcam++", default "gradcam").
Response:
```
{ "id": str (uuid), "model_id": str, "filename": str, "created_at": ISO-8601,
  "image": {"width": int, "height": int, "preview": "data:image/jpeg;base64,..." (long side <= 1024)},
  "step1": {"label": "benign"|"malignant", "p_malignant": float, "threshold": float},
  "step2": {"applied": bool, "label": "ductal"|"lobular"|"mucinous"|"papillary"|null,
            "probabilities": {"ductal": f, "lobular": f, "mucinous": f, "papillary": f}},   // conditional on malignant; always returned
  "final": {"label": "benign"|"ductal"|"lobular"|"mucinous"|"papillary", "display": str,
            "confidence": float},   // P(benign) if benign, else P(malignant) x P(subtype | malignant)
  "heatmaps": [ {"target": "benign"|"malignant"|"ductal"|"lobular"|"mucinous"|"papillary", "method": str,
                 "overlay": "data:image/png;base64,..." (RGBA jet map, same size as preview, opaque over the
                            region the encoders saw and transparent elsewhere),
                 "raw": [[float]] (coarse grid, 0..1),
                 "region": [x0, y0, x1, y1] (part of the photo the model read, as fractions; the viewer crops to it) } ],
  "timing_ms": {"total": int, "encode": int, "explain": int},
  "warnings": [str] }
```
Heatmaps: one for the step-1 answer (`benign` or `malignant`) and one for the top subtype (returned even when the photo is benign, marked by `step2.applied=false`). Each explains the class the model chose, as standard Grad-CAM does, using its log-odds as the class score.
Errors: HTTP 4xx/5xx with `{ "error": {"code": str, "message": str} }`. Codes: `unsupported_media`, `too_large`, `invalid_image`, `model_unavailable`, `internal`.
No image or result is written to disk unless `APP_KEEP_RESULTS=1`; results live in memory for 30 minutes (`GET /api/results/{id}` returns the same JSON).

## Model bundle (research -> backend)
Directory with `bundle.json` and weights. `bundle.json`:
```
{ "format": "breakhis-app-bundle-v1", "id": "uni2h-conch", "python": "module.path:ClassName",
  "encoders": {"uni2h": "<sha256>", "conch": "<sha256>"}, "threshold": 0.5,
  "card": { ...model card fields above... } }
```
The class must implement:
```
class Bundle:
    def __init__(self, folder: Path, uni_weights: Path, conch_weights: Path|None, device: str): ...
    def preprocess(self, image: PIL.Image.Image) -> dict[str, torch.Tensor]   # batch of 1
    def forward(self, inputs: dict[str, torch.Tensor]) -> tuple[Tensor, Tensor]  # gate logits [1,2], subtype logits [1,4]; differentiable
    def cam_layers(self) -> dict[str, tuple[torch.nn.Module, tuple[int, int]]]  # name -> (module whose output is patch tokens, token grid h,w)
```
The backend computes probabilities, decisions and Grad-CAM through `forward` with autograd, so heads must be torch modules (no sklearn at inference).
