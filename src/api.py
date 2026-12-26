"""A small web service that scores parts one request at a time with a saved model.

Usage:
    uv run python src/api.py      # http://127.0.0.1:8000/docs

    GET  /health     is the service up, and with which model
    GET  /v1/model   what the model was trained on, its alert rule and the columns it knows
    POST /v1/score   probability, alert and the stations that raised the score, per part

The model is the one in use at the start (src/registry.py), so restart the service after a change;
``--model <folder>`` chooses another.

A part holds only what was measured. Bad input gets status 422 and the name of the field; a column
the model does not know is refused, because a misspelled one would count as "not measured". A value
that looks wrong is scored with a warning. The answer also counts what was received, because the
service cannot know that a measurement was forgotten.

The alert here is always ``probability >= threshold``. The shift to the recent failure rate needs a
large batch, so use src/score.py for that. The service listens on this computer only and has no
login: do not open it to a network as it is.
"""

import argparse
import sys
from pathlib import Path
from typing import Annotated

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, FiniteFloat

from src.features.featurize import build_features
from src.features.parts import BadPartsError, parts_from_records, strange_values, unknown_columns
from src.model.bundle import Bundle, load_bundle
from src.model.explain import station_contributions, top_stations
from src.model.operating_point import alerts
from src.model.registry import model_folder
from src.my_dirs import MODELS

MAX_PARTS = 1_000  # per request; larger batches belong in src/score.py


def not_yes_or_no(value):
    """Python reads ``true`` as 1, which would look like a real measurement."""
    if isinstance(value, bool):
        raise ValueError("a measurement is a number, not true or false")
    return value


Measurement = Annotated[FiniteFloat, BeforeValidator(not_yes_or_no)]


class Part(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "id": 1,
                "numeric": {"L3_S32_F3850": 0.12},
                "categorical": {"L3_S32_F3854": "T2"},
            }
        },
    )
    id: int
    numeric: dict[str, Measurement] = {}
    categorical: dict[str, str] = {}


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    parts: list[Part] = Field(min_length=1, max_length=MAX_PARTS)


class Station(BaseModel):
    station: str
    contribution: float = Field(description="how much it raised the score, in log-odds")


class Received(BaseModel):
    measurements: int
    codes: int
    stations: int = Field(description="stations with at least one measurement")


class StrangeValue(BaseModel):
    column: str
    message: str


class PartScore(BaseModel):
    id: int
    probability: float
    alert: bool
    top_stations: list[Station] = Field(description="what the model used, not a cause of failure")
    received: Received = Field(description="compare it with what was measured")
    warnings: list[StrangeValue] = Field(description="values that were scored but look wrong")


class ScoreResponse(BaseModel):
    model: str
    rule: str
    parts: list[PartScore]


class Health(BaseModel):
    status: str
    model: str


class ModelInfo(BaseModel):
    model: str
    legitimacy_class: str
    commit: str
    training_window: str
    training_parts: int
    training_prevalence: float
    alert_threshold: float
    numeric_columns: list[str]
    categorical_columns: list[str]


def create_app(bundle: Bundle) -> FastAPI:
    """The service for one loaded model."""
    if not bundle.ranges:
        raise ValueError("this model was saved without value ranges; run src/train.py again")
    app = FastAPI(title="Bosch part failure scores", version="1")
    meta, spec = bundle.metadata, bundle.spec
    name = f"{meta['name']}/{meta['version']}"

    @app.exception_handler(RequestValidationError)
    async def bad_request(_: Request, error: RequestValidationError) -> JSONResponse:
        # the default answer repeats the input, which fails for NaN: that is not valid JSON
        detail = [{k: e[k] for k in ("loc", "msg", "type")} for e in error.errors()]
        return JSONResponse({"detail": detail}, status_code=422)

    @app.get("/health")
    def health() -> Health:
        return Health(status="ok", model=name)

    @app.get("/v1/model")
    def model() -> ModelInfo:
        return ModelInfo(
            model=name,
            legitimacy_class=meta["legitimacy_class"],
            commit=meta["code"]["commit"],
            training_window=meta["config"]["training"]["window"],
            training_parts=meta["training"]["parts"],
            training_prevalence=meta["training"]["prevalence"],
            alert_threshold=bundle.alert["threshold"],
            numeric_columns=spec.numeric_columns,
            categorical_columns=list(spec.category_levels),
        )

    @app.post("/v1/score")
    def score(request: ScoreRequest) -> ScoreResponse:
        unknown = [
            {"loc": ["body", "parts", i, c], "msg": "unknown column", "type": "unknown_column"}
            for i, p in enumerate(request.parts)
            for c in unknown_columns(p.numeric, p.categorical, spec)
        ]
        if unknown:
            raise HTTPException(422, unknown)
        try:
            raw = parts_from_records(
                [(p.id, p.numeric, p.categorical) for p in request.parts], spec
            )
        except BadPartsError as e:
            detail = [{"loc": ["body", "parts"], "msg": str(e), "type": "bad_parts"}]
            raise HTTPException(422, detail) from e
        x = build_features(raw, spec)
        probability, flag, rule = alerts(bundle.model.predict(x), bundle.alert["threshold"])
        reasons = top_stations(station_contributions(bundle.model, x))
        stations = (x.filter(like="cnt_L") > 0).sum(axis=1)
        return ScoreResponse(
            model=name,
            rule=rule,
            parts=[
                PartScore(
                    id=part.id,
                    probability=p,
                    alert=f,
                    top_stations=[Station(station=s, contribution=c) for s, c in why],
                    received=Received(
                        measurements=len(part.numeric), codes=len(part.categorical), stations=n
                    ),
                    warnings=[
                        StrangeValue(column=c, message=m)
                        for c, m in strange_values(
                            part.numeric, part.categorical, spec, bundle.ranges
                        )
                    ],
                )
                for part, p, f, why, n in zip(
                    request.parts, probability, flag, reasons, stations, strict=True
                )
            ],
        )

    return app


def main() -> None:
    ap = argparse.ArgumentParser(prog="python src/api.py", description=__doc__.splitlines()[0])
    ap.add_argument("--model", type=Path, help="saved model (default: the one in use)")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    try:
        app = create_app(load_bundle(model_folder(MODELS, args.model)))
    except ValueError as e:
        sys.exit(f"error: {e}")
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
