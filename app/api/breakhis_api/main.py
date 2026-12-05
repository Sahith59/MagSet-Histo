"""FastAPI routes implementing app/CONTRACT.md. Run: uvicorn breakhis_api.main:app --app-dir app/api."""
from contextlib import asynccontextmanager
import logging
import re

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from .config import DISCLAIMER, FRONTEND_ORIGINS, MODEL_IDS, Settings
from .errors import ApiError, install_handlers
from .imaging import decode_image
from .inference import predict
from .registry import ModelRegistry
from .store import ResultStore
from .uploads import read_form

log = logging.getLogger("breakhis_api")
UUID_PATTERN = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
BOOLEAN = {"true": True, "1": True, "false": False, "0": False}
METHODS = ("gradcam", "gradcam++")


def _option(fields, name, allowed, default):
    value = fields.get(name, "").strip().lower()
    if not value:
        return default
    if value not in allowed:
        raise ApiError("invalid_request", f"'{name}' must be one of: {', '.join(allowed)}.")
    return allowed[value] if isinstance(allowed, dict) else value


def _run_prediction(registry: ModelRegistry, model_id, data, filename, explain, method):
    bundle, spec, status = registry.ready(model_id)
    if bundle is None:
        raise ApiError("model_unavailable", f"The {model_id} model is {status}; check /api/health.")
    decoded = decode_image(data)
    with registry.inference_lock:
        try:
            return predict(bundle, spec, model_id, decoded, filename, explain=explain, method=method)
        except ApiError:
            raise
        except Exception as exc:
            log.exception("Prediction failed for model %s: %s", model_id, type(exc).__name__)
            raise ApiError("internal", "The prediction failed inside the service.") from None


def create_app(settings: Settings | None = None, start_loading=True) -> FastAPI:
    settings = settings or Settings.from_env()
    registry = ModelRegistry(settings)
    store = ResultStore(settings.result_ttl_seconds, settings.max_results,
                        settings.results_dir if settings.keep_results else None)

    @asynccontextmanager
    async def lifespan(_app):
        if start_loading:
            registry.start()
        yield

    app = FastAPI(title="BreakHis research inference", description=DISCLAIMER, lifespan=lifespan,
                  docs_url="/api/docs", openapi_url="/api/openapi.json", redoc_url=None)
    app.state.registry, app.state.store, app.state.settings = registry, store, settings
    install_handlers(app)
    app.add_middleware(CORSMiddleware, allow_origins=list(FRONTEND_ORIGINS), allow_methods=["GET", "POST"],
                       allow_headers=["*"], allow_credentials=False, max_age=600)

    @app.middleware("http")
    async def research_notice(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Research-Use"] = DISCLAIMER
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/health")
    def health():
        return registry.health()

    @app.get("/api/models")
    def models():
        return registry.cards()

    @app.post("/api/predict")
    async def predict_route(request: Request):
        form = await read_form(request)
        model_id = form.fields.get("model_id", "").strip()
        if model_id not in MODEL_IDS:
            raise ApiError("model_unavailable", f"Unknown model_id; choose {' or '.join(MODEL_IDS)}.", status=404)
        explain = _option(form.fields, "explain", BOOLEAN, True)
        method = _option(form.fields, "method", METHODS, "gradcam")
        if not form.file_bytes:
            raise ApiError("invalid_image", "Attach one photo in the 'file' field.", status=400)
        result = await run_in_threadpool(_run_prediction, registry, model_id, form.file_bytes, form.filename,
                                         explain, method)
        store.put(result)
        log.info("Prediction %s model=%s bytes=%d size=%dx%d final=%s total_ms=%d", result["id"], model_id,
                 len(form.file_bytes), result["image"]["width"], result["image"]["height"],
                 result["final"]["label"], result["timing_ms"]["total"])
        return result

    @app.get("/api/results/{result_id}")
    def result(result_id: str):
        found = store.get(result_id) if UUID_PATTERN.match(result_id) else None
        if found is None:
            raise ApiError("not_found", "No result with this id; results expire after 30 minutes.")
        return found

    return app


def build_default_app():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return create_app()
