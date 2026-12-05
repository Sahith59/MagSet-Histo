# BreakHis research inference API

**Research use only. Not a medical device.** Private, local service: never deploy or publish it, and keep
the licensed encoder weights, bundles and sample photos under `.local/` (gitignored).

One microscope photo in, one two-step answer out: step 1 benign vs malignant, then, only if malignant,
ductal / lobular / mucinous / papillary. Grad-CAM or Grad-CAM++ maps for the malignant score and the top
subtype. One model: `uni2h-conch` (UNI2-h + CONCH). The UNI2-h-only model was retired on December 3, 2026;
a bundle with id `uni2h` is now rejected. The interface is
`app/CONTRACT.md`; the frontend in `app/web` talks to it on `http://127.0.0.1:8000`.

## Prerequisites

- Apple Silicon Mac (MPS is used when available, CPU otherwise), Homebrew Python 3.11, `uv`.
- SSH access to the cluster that holds the private assets (set `APP_CLUSTER_HOST` to your SSH alias and `MAGSET_ROOT` to the project root).
  Without cluster access, use `app/setup.sh` with the private package and your own Hugging Face access instead:
  see [../RUN_LOCALLY.md](../RUN_LOCALLY.md).
- Free disk space: about 4.5 GB with the original UNI2-h checkpoint, or 3.2 GB with the compact copy
  (`--uni compact`), including 1.5 GB of headroom the fetch script insists on. The venv clones its large
  wheels (torch) from the uv cache, so it adds only a few hundred MB.
- Model RAM: UNI2-h runs in fp32 (2.7 GB), CONCH adds 0.8 GB.

## Setup and run

```zsh
app/api/tools/fetch_private_assets.sh          # bundles, sample photos, weights; verifies every SHA-256
#   --uni compact   fp16 copy of UNI2-h (1.37 GB) instead of the 2.73 GB original
#   --with-caches   also copy the feature caches and manifest to .local/app-cache (for refits)
app/run_api.sh --setup                          # app/api/.venv with Python 3.11 + requirements.txt
app/run_api.sh --test                           # unit tests with a weight-free fake bundle
app/run_api.sh                                  # serve on http://127.0.0.1:8000
```

The run command is equivalent to

```zsh
PYTORCH_ENABLE_MPS_FALLBACK=1 app/api/.venv/bin/uvicorn breakhis_api.main:build_default_app --factory \
  --app-dir app/api --host 127.0.0.1 --port 8000 --workers 1
```

Models load in a background thread; `GET /api/health` shows `loading`, then `ready` or `unavailable` with
the reason. Loading UNI2-h takes tens of seconds (SHA-256 check plus weights).

Real end-to-end check and latency on this machine (needs weights, bundles and `.local/app-samples`):

```zsh
cd app/api && .venv/bin/python -m pytest -m integration -s
```

## Environment variables

| Variable | Default | Meaning |
| --- | --- | --- |
| `APP_BUNDLE_DIR` | unset | Extra bundle root (or one bundle folder), searched before `.local/bundles` |
| `APP_UNI_WEIGHTS` | `.local/weights/uni2-h/pytorch_model.bin` | UNI2-h checkpoint; if absent, `pytorch_model.fp16.safetensors` + `provenance.json` in the same folder |
| `APP_CONCH_WEIGHTS` | `.local/weights/conch/pytorch_model.bin` | CONCH checkpoint |
| `APP_DEVICE` | `auto` | `auto` (cuda, then mps, then cpu), `mps`, `cpu`, `cuda` |
| `APP_KEEP_RESULTS` | unset | `1` also writes each result JSON to `APP_RESULTS_DIR` |
| `APP_RESULTS_DIR` | `.local/app-results` | Where kept results go |
| `APP_PORT` | `8000` | Port used by `app/run_api.sh` |
| `APP_SAMPLES_DIR` | `.local/app-samples` | Photos for the integration test |

## API

`GET /api/health`, `GET /api/models`, `POST /api/predict` (multipart: `file`, `model_id`, `explain`,
`method`), `GET /api/results/{id}`; shapes exactly as in `app/CONTRACT.md`. Interactive docs at
`/api/docs` (the predict form is parsed by hand, so it is listed without a form schema).

- Accepted: PNG, JPEG, TIFF, detected from the file's bytes (not its name or content type); at most
  20 MiB and 40 megapixels; at least 32 px per side. Decoding happens in memory only, with Pillow's
  decompression-bomb guard, EXIF orientation applied, first frame of multi-page TIFFs, transparency put
  on white. Non-BreakHis sizes, grayscale and similar conversions are reported in `warnings`.
- Nothing is written to disk: the multipart body is parsed in memory, results live in memory for 30
  minutes (at most 64), unless `APP_KEEP_RESULTS=1`. Logs carry the result id, model, byte count,
  pixel size, label and timing, never pixels or file names.
- One prediction at a time (inference lock); requests queue.
- CORS allows only `http://localhost:3000` and `http://127.0.0.1:3000`. Every response carries `X-Research-Use` and
  `Cache-Control: no-store`; every prediction's `warnings` ends with the disclaimer.
- Evaluation numbers in the model cards are fractions (0.6854 = 68.54%).

Errors are `{"error": {"code", "message"}}`:

| Code | HTTP | When |
| --- | --- | --- |
| `unsupported_media` | 415 | Not PNG/JPEG/TIFF by content, or the body is not multipart/form-data |
| `too_large` | 413 | Over 20 MiB or 40 megapixels (also decompression bombs) |
| `invalid_image` | 422 / 400 | Corrupt, truncated or tiny photo (422); no `file` field (400) |
| `model_unavailable` | 503 / 404 | Model loading or failed (503); unknown `model_id` (404) |
| `internal` | 500 | Failure inside the model; details are logged, not returned |
| `invalid_request` | 400 | Bad `explain` or `method` value (not in the contract's list) |
| `not_found` | 404 | Unknown or expired result id, unknown route (not in the contract's list) |

## Model bundles

A bundle is a folder with `bundle.json` (format `breakhis-app-bundle-v1`, see `app/CONTRACT.md`) and its
weights. The backend searches `APP_BUNDLE_DIR` (if set) and then `.local/bundles/`. For each model id it
tries, in order: research bundles (any folder not starting with `interim-`, the one named exactly like the
id first), then `interim-<id>`. If the preferred bundle fails to load, the next one is used and
`/api/health` says why.

Before instantiating a bundle the backend checks the encoder weights against `encoders` in `bundle.json`
(SHA-256 of the original checkpoint; a compact UNI2-h copy is accepted when its `provenance.json` names
that original hash and the copy's own hash matches). It then calls
`Class(folder, uni_weights, conch_weights, device)` and runs one synthetic photo through it.

To add a research bundle:

1. Put it at `.local/bundles/uni2h-conch/` (or point `APP_BUNDLE_DIR` at it). `encoders` must give both the
   UNI2-h and the CONCH SHA-256.
2. `python` is `module.path:ClassName`. A module file inside the bundle folder (`my_bundle.py` for
   `my_bundle:Bundle`) is loaded from there; otherwise the module is imported with the bundle folder and
   the repository root on `sys.path` (so `magset.*` works).
3. Implement `preprocess`, `forward` (differentiable; returns gate logits `[1,2]` and subtype logits
   `[1,4]`, order ductal, lobular, mucinous, papillary) and `cam_layers` (module whose output holds the
   patch tokens, and the token grid). Leading CLS/register tokens are dropped automatically.
   `P(malignant)` is `softmax(gate)[1]`; the decision uses `threshold` from `bundle.json` (`>=` is malignant).
4. Optional: `cam_box(width, height) -> (x0, y0, x1, y1)`, the photo region the token grid covers
   (default: the whole photo). Without it, a center-crop encoder's map is stretched over the full photo.
5. Restart the server. The card in `/api/models` comes from `bundle.json`; the service adds `id`,
   `status` and the disclaimer.

Weights are loaded with `torch.load(weights_only=True)` / safetensors, but a bundle's Python code runs in
the server process: only install bundles you trust.

## Interim model

`.local/bundles/interim-uni2h-conch` is labeled "interim deployment model". It
reuses `magset/image_hybrid.py` `NativeHeads` (per-feature standardization, unit length, logistic
regression C=10 with class- and specimen-balanced H1 weights) on frozen UNI2-h center-crop CLS features
and CONCH native 512-d features of all 7,909 photos, exported to torch (`heads.safetensors`). It
fuses probabilities as `NativeHybrid` does (gate 0.8/0.2, subtypes 0.65/0.35). Its card's evaluation is
the closest measured equivalent on the Lang 15/15 protocol (two-step RBF SVM on the same features,
arm `joint_svm`), not this exact head; the deployment fit itself has no held-out estimate.

Rebuild (cluster job `slurm/app_assets.sbatch`, or locally after `--with-caches` and
`uv pip install pandas scikit-learn`):

```zsh
python app/api/tools/fit_interim.py --manifest .local/app-cache/manifest.csv \
  --uni-cache .local/app-cache/uni2.npz --conch-cache .local/app-cache/conch_native.npz \
  --means .local/lang-protocol-20261201/report/means.csv \
  --by-split .local/lang-protocol-20261201/report/by-split.csv --output-root .local/bundles
python app/api/tools/verify_interim.py --manifest .local/app-cache/manifest.csv --samples-in .local/app-samples \
  --uni-cache .local/app-cache/uni2.npz --conch-cache .local/app-cache/conch_native.npz
```

`verify_interim.py` loads the bundles exactly like the server and compares raw-pixel predictions with
the cached-feature path (`--samples-in` checks each sample's SHA-256 against the manifest;
`--raw-root` reads any BreakHis root). `tools/compact_uni.py` made the compact UNI2-h copy (fp16 matrices, fp32 for
norms, biases, layer scales and tokens) from the verified original.
