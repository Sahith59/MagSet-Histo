"""Structured API errors: {"error": {"code": str, "message": str}}."""
import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

log = logging.getLogger("breakhis_api")

# Contract codes, plus two for cases the contract does not cover (bad form fields, unknown result id).
STATUS = {
    "unsupported_media": 415,
    "too_large": 413,
    "invalid_image": 422,
    "model_unavailable": 503,
    "internal": 500,
    "invalid_request": 400,
    "not_found": 404,
}


class ApiError(Exception):
    def __init__(self, code, message, status=None):
        super().__init__(message)
        self.code, self.message = code, message
        self.status = status if status is not None else STATUS[code]


def error_body(code, message):
    return {"error": {"code": code, "message": message}}


def install_handlers(app: FastAPI):
    @app.exception_handler(ApiError)
    async def api_error(_: Request, exc: ApiError):
        return JSONResponse(error_body(exc.code, exc.message), status_code=exc.status)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError):
        return JSONResponse(error_body("invalid_request", "The request parameters are invalid."), status_code=400)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException):
        code = "not_found" if exc.status_code == 404 else "invalid_request"
        message = "Not found." if exc.status_code == 404 else str(exc.detail)
        return JSONResponse(error_body(code, message), status_code=exc.status_code)

    @app.exception_handler(Exception)
    async def unexpected(_: Request, exc: Exception):
        log.exception("Unhandled error: %s", type(exc).__name__)
        return JSONResponse(error_body("internal", "The prediction failed inside the service."), status_code=500)
