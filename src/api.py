import math
import sys
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime

import psutil
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from src.config import SEQUENCES, WAVE_SEQ

WINDOW = SEQUENCES.get("window", 45)
WAVE_WINDOW = WAVE_SEQ.get("window", WINDOW)
BEAT_LENGTH = 187

MAX_BEATS = 5000

try:
    from src.predict import describe_model, model_artifacts_available, predict_record, warmup_model

    PREDICT_AVAILABLE = True
except ImportError as e:
    PREDICT_AVAILABLE = False

    def describe_model(*_args, **_kwargs) -> dict:
        return {
            "model_type": "WaveSeq-MF-Transformer-Med (distilled ONNX INT8)",
            "runtime": "onnxruntime",
            "window": WAVE_WINDOW,
        }

    def model_artifacts_available(*_args, **_kwargs) -> bool:
        return False

    def warmup_model(*_args, **_kwargs) -> bool:
        return False

    print(f"Warning: predict function not available. Error: {e}")


def _predict_ready() -> bool:
    return bool(PREDICT_AVAILABLE and model_artifacts_available())


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if PREDICT_AVAILABLE:
        try:
            warmup_model()
        except Exception as e:
            print(f"Warning: model warmup skipped. Error: {e}")
    yield


app = FastAPI(
    title="HeartWaveML API",
    description="API for ECG signal classification using ML models",
    version="1.0.0",
    contact={
        "name": "Jose García Mayén",
        "email": "josegarciamayen@gmail.com",
    },
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _sanitize_json_value(val):
    if isinstance(val, float) and not math.isfinite(val):
        return str(val)
    if isinstance(val, list):
        return [_sanitize_json_value(x) for x in val]
    if isinstance(val, dict):
        return {k: _sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, Exception):
        return str(val)
    return val


@app.exception_handler(RequestValidationError)
async def _validation_exception_handler(_request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"detail": _sanitize_json_value(exc.errors())},
    )


class Beat(BaseModel):
    signal: list[float] = Field(
        ..., description=f"1D array representing a single ECG beat ({BEAT_LENGTH} samples)"
    )
    r_peak_sample: int = Field(
        ...,
        ge=0,
        description="Non-negative sample index of this beat's R-peak in the recording",
    )

    @field_validator("signal")
    @classmethod
    def _check_signal_length(cls, signal: list[float]) -> list[float]:
        if len(signal) != BEAT_LENGTH:
            raise ValueError(f"Expected exactly {BEAT_LENGTH} samples, got {len(signal)}")
        if not all(math.isfinite(v) for v in signal):
            raise ValueError("Signal must contain only finite values")
        return signal


class ECGRecording(BaseModel):
    beats: list[Beat] = Field(
        ...,
        description=(
            "All ordered, already-segmented beats of one ECG recording. "
            "The API returns the class of every beat."
        ),
    )

    @field_validator("beats")
    @classmethod
    def _check_length(cls, beats: list[Beat]) -> list[Beat]:
        if len(beats) == 0:
            raise ValueError("beats must not be empty")
        if len(beats) > MAX_BEATS:
            raise ValueError(f"Too many beats. Maximum: {MAX_BEATS}, received: {len(beats)}")
        for i in range(1, len(beats)):
            if beats[i].r_peak_sample < beats[i - 1].r_peak_sample:
                raise ValueError("r_peak_sample values must be monotonically non-decreasing")
        return beats


class BeatPrediction(BaseModel):
    index: int
    r_peak_sample: int
    prediction: int


class PredictionResponse(BaseModel):
    predictions: list[BeatPrediction]
    n_beats: int
    timestamp: str
    processing_time_ms: float


class HealthResponse(BaseModel):
    status: str
    timestamp: str
    uptime_seconds: float
    predict_available: bool
    system_info: dict


class InfoResponse(BaseModel):
    api_name: str
    version: str
    description: str
    endpoints: list[str]
    model_info: dict


start_time = time.time()
prediction_count = 0
error_count = 0
_metrics_lock = threading.Lock()


def _inc_error() -> None:
    global error_count
    with _metrics_lock:
        error_count += 1


def _inc_prediction() -> None:
    global prediction_count
    with _metrics_lock:
        prediction_count += 1


@app.get("/", response_model=InfoResponse, tags=["General"])
def api_info():
    """Provides general information about the API"""
    endpoints = ["/", "/predict", "/health", "/metrics", "/docs", "/redoc"]

    desc = describe_model()
    model_window = int(desc.get("window", WAVE_WINDOW))
    model_info = {
        "model_type": desc["model_type"],
        "runtime": desc["runtime"],
        "input_shape": f"(n_beats, {model_window}, 2x187 wave + 61 patient-relative tabular)",
        "output": "Classification of every beat in the recording",
        "available": _predict_ready(),
    }
    for key in ("quantization", "n_params", "stride"):
        if desc.get(key) is not None:
            model_info[key] = desc[key]

    return InfoResponse(
        api_name="HeartWaveML API",
        version="1.0.0",
        description="API for ECG signal classification using ML models",
        endpoints=endpoints,
        model_info=model_info,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def classify_ecg(recording: ECGRecording):
    """Classifies every beat of one ECG recording"""
    global prediction_count, error_count

    start_processing = time.time()

    try:
        if not PREDICT_AVAILABLE:
            _inc_error()
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Prediction service not available",
            )

        beats = [
            {"signal": beat.signal, "r_peak_sample": beat.r_peak_sample} for beat in recording.beats
        ]

        predictions = predict_record(beats)

        _inc_prediction()
        processing_time = (time.time() - start_processing) * 1000

        return PredictionResponse(
            predictions=[
                BeatPrediction(index=i, r_peak_sample=beat.r_peak_sample, prediction=pred)
                for i, (beat, pred) in enumerate(zip(recording.beats, predictions, strict=True))
            ],
            n_beats=len(predictions),
            timestamp=datetime.now().isoformat(),
            processing_time_ms=round(processing_time, 2),
        )

    except HTTPException:
        raise
    except FileNotFoundError as e:
        _inc_error()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Prediction model artifacts not available",
        ) from e
    except ValueError as e:
        _inc_error()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e
    except Exception as e:
        _inc_error()
        print(f"Prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal prediction error",
        ) from e


@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
def health_check():
    """Endpoint for health check"""
    uptime = time.time() - start_time

    system_info = {
        "cpu_percent": psutil.cpu_percent(),
        "memory_percent": psutil.virtual_memory().percent,
        "disk_percent": psutil.disk_usage("/").percent,
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
    }

    return HealthResponse(
        status="healthy",
        timestamp=datetime.now().isoformat(),
        uptime_seconds=round(uptime, 2),
        predict_available=_predict_ready(),
        system_info=system_info,
    )


@app.get("/metrics", tags=["Monitoring"])
def get_metrics():
    """Provides basic metrics about the API usage"""
    uptime = time.time() - start_time
    with _metrics_lock:
        preds = prediction_count
        errors = error_count
    total_requests = preds + errors

    return {
        "uptime_seconds": round(uptime, 2),
        "total_predictions": preds,
        "total_errors": errors,
        "predictions_per_minute": round((preds / uptime) * 60, 2) if uptime > 0 else 0,
        "error_rate": round((errors / max(total_requests, 1)) * 100, 2),
        "last_updated": datetime.now().isoformat(),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
