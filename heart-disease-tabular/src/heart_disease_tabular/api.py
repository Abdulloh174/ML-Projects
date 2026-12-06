"""Thin FastAPI serving layer with startup bundle verification, size caps, and structured logs."""

from __future__ import annotations

import json
import logging
import os
import sys
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from heart_disease_tabular.predictor import HeartDiseasePredictor, PredictorProtocol
from heart_disease_tabular.schemas import (
    ErrorResponse,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
)


def _configure_structured_logger() -> logging.Logger:
    logger = logging.getLogger("heart_disease_tabular.api")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger


def _score_bucket(score: float) -> str:
    if score < 0.30:
        return "low"
    if score < 0.70:
        return "medium"
    return "high"


class BodySizeLimitMiddleware(BaseHTTPMiddleware):
    """Reject oversized HTTP request bodies before JSON parsing."""

    def __init__(self, app: Any, max_body_bytes: int, logger: logging.Logger) -> None:
        super().__init__(app)
        self.max_body_bytes = max_body_bytes
        self.logger = logger

    async def dispatch(self, request: Request, call_next: Any) -> Any:
        request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
        request.state.request_id = request_id
        start = time.perf_counter()

        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                if int(content_length) > self.max_body_bytes:
                    return self._reject_oversized(request, request_id, start)
            except ValueError:
                pass

        body = await request.body()
        if len(body) > self.max_body_bytes:
            return self._reject_oversized(request, request_id, start)

        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)

        predictor: PredictorProtocol | None = getattr(request.app.state, "predictor", None)
        model_version = predictor.model_version if predictor is not None else "unloaded"
        log_record: dict[str, Any] = {
            "request_id": request_id,
            "route": request.url.path,
            "method": request.method,
            "status": response.status_code,
            "elapsed_ms": elapsed_ms,
            "model_version": model_version,
        }
        error_category = getattr(request.state, "error_category", None)
        if error_category:
            log_record["error_category"] = error_category
        score_bucket = getattr(request.state, "score_bucket", None)
        if score_bucket:
            log_record["score_bucket"] = score_bucket

        self.logger.info(json.dumps(log_record, separators=(",", ":")))
        response.headers["x-request-id"] = request_id
        return response

    def _reject_oversized(
        self, request: Request, request_id: str, start: float
    ) -> JSONResponse:
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
        predictor: PredictorProtocol | None = getattr(request.app.state, "predictor", None)
        model_version = predictor.model_version if predictor is not None else "unloaded"
        self.logger.info(
            json.dumps(
                {
                    "request_id": request_id,
                    "route": request.url.path,
                    "method": request.method,
                    "status": 413,
                    "elapsed_ms": elapsed_ms,
                    "model_version": model_version,
                    "error_category": "payload_too_large",
                },
                separators=(",", ":"),
            )
        )
        payload = ErrorResponse(
            error="payload_too_large",
            message=f"Request body exceeds maximum allowed size of {self.max_body_bytes} bytes.",
            request_id=request_id,
            fields=[],
        )
        return JSONResponse(
            status_code=413,
            content=payload.model_dump(),
            headers={"x-request-id": request_id},
        )


def create_app(
    *,
    predictor: PredictorProtocol | None = None,
    bundle_dir: Path | None = None,
    expected_manifest_sha256: str | None = None,
    max_body_bytes: int = 8192,
) -> FastAPI:
    """Build the FastAPI service. Loads and verifies the model bundle once at startup."""
    logger = _configure_structured_logger()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if predictor is not None:
            app.state.predictor = predictor
        else:
            resolved_dir = bundle_dir or Path(
                os.environ.get("MODEL_BUNDLE_DIR", "artifacts/current")
            )
            env_sha = expected_manifest_sha256 or os.environ.get("MODEL_MANIFEST_SHA256")
            app.state.predictor = HeartDiseasePredictor.from_bundle(
                resolved_dir,
                expected_manifest_sha256=env_sha,
            )
        yield

    app = FastAPI(
        title="Heart Disease Tabular Research Demo API",
        version="0.1.0",
        description=(
            "Retrospective ML benchmark demo on UCI Cleveland pre-reference features. "
            "Accepts invented payloads only; scores have no clinical use."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(BodySizeLimitMiddleware, max_body_bytes=max_body_bytes, logger=logger)

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        is_json_decode = any(err.get("type") == "json_invalid" for err in exc.errors())
        error_code = "malformed_json" if is_json_decode else "validation_error"
        request.state.error_category = error_code

        # Collect only field names — NEVER echo raw input values into error responses.
        fields: list[str] = []
        for err in exc.errors():
            loc = [str(part) for part in err.get("loc", ()) if part != "body"]
            if loc:
                field_name = ".".join(loc)
                if field_name not in fields:
                    fields.append(field_name)

        message = (
            "Malformed JSON request body."
            if is_json_decode
            else "Request payload failed schema validation."
        )
        payload = ErrorResponse(
            error=error_code,
            message=message,
            request_id=request_id,
            fields=fields,
        )
        return JSONResponse(status_code=422, content=payload.model_dump())

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        request.state.error_category = "inference_error"
        payload = ErrorResponse(
            error="internal_error",
            message="The prediction service could not process the request.",
            request_id=request_id,
            fields=[],
        )
        return JSONResponse(status_code=500, content=payload.model_dump())

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        active: PredictorProtocol = request.app.state.predictor
        return HealthResponse(
            status="ready",
            model_version=active.model_version,
            research_demo=True,
        )

    @app.post("/predict", response_model=PredictionResponse)
    def predict(payload: PredictionRequest, request: Request) -> PredictionResponse:
        active: PredictorProtocol = request.app.state.predictor
        result = active.predict(payload)
        request.state.score_bucket = _score_bucket(result.score)
        return result

    return app


def get_app() -> FastAPI:
    """ASGI factory entrypoint used by uvicorn."""
    max_bytes = int(os.environ.get("MAX_BODY_BYTES", "8192"))
    bundle_env = os.environ.get("MODEL_BUNDLE_DIR", "artifacts/current")
    return create_app(bundle_dir=Path(bundle_env), max_body_bytes=max_bytes)


def main() -> None:
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8080"))
    uvicorn.run(
        "heart_disease_tabular.api:get_app",
        factory=True,
        host=host,
        port=port,
        access_log=False,
    )


if __name__ == "__main__":
    main()
