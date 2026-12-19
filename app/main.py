"""FastAPI application that serves the diabetes classification model."""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.model_service import service
from app.schemas import ErrorResponse, PatientData, PredictionResponse

logger = logging.getLogger("diabetes-api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    service.load()  # load model once at startup
    if not service.is_ready:
        logger.error("Model failed to load: %s", service.load_error)
    yield


app = FastAPI(
    title="Diabetes Prediction API",
    description="Serves the Random Forest model trained in Assignment 1.",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------- Error handling ----------
@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    details = [
        {
            "field": ".".join(str(p) for p in err["loc"] if p != "body"),
            "problem": err["msg"],
            "type": err["type"],
        }
        for err in exc.errors()
    ]
    return JSONResponse(
        status_code=422,
        content={"error": "Invalid input data", "details": details},
    )


@app.exception_handler(Exception)
async def unexpected_error_handler(request: Request, exc: Exception):
    logger.exception("Unexpected error")
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "details": "Something went wrong."},
    )


# ---------- Endpoints ----------
@app.get("/")
def root():
    return {
        "message": "Welcome to the Diabetes Prediction API",
        "docs": "/docs",
        "endpoints": ["GET /", "GET /health", "GET /model", "POST /predict"],
    }


@app.get("/health")
def health():
    return {
        "status": "ok" if service.is_ready else "unavailable",
        "model_loaded": service.is_ready,
    }


@app.get("/model", responses={503: {"model": ErrorResponse}})
def model_info():
    if not service.is_ready:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    return {
        **service.info,
        "model_type": type(service.model).__name__,
        "n_estimators": getattr(service.model, "n_estimators", None),
        "n_features": len(service.feature_names),
        "features": service.feature_names,
        "classes": {"0": "Non-diabetic", "1": "Diabetic"},
    }


@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
def predict(patient: PatientData):
    if not service.is_ready:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    return service.predict(patient.model_dump())


@app.exception_handler(HTTPException)
async def http_error_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail if isinstance(exc.detail, str) else "Request error",
                 "details": None if isinstance(exc.detail, str) else exc.detail},
    )
