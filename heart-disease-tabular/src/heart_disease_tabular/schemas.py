"""Strict Pydantic v2 request, response, health, and error schemas."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _validate_numeric_field(
    value: Any,
    *,
    low: float,
    high: float,
    field_name: str,
) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{field_name} must be a finite number or null.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{field_name} must be finite.")
    if fval < low or fval > high:
        raise ValueError(f"{field_name} must be between {low} and {high}.")
    return fval


def _validate_category_field(
    value: Any,
    *,
    allowed: tuple[int, ...],
    field_name: str,
) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer UCI code in {list(allowed)} or null.")
    if value not in allowed:
        raise ValueError(f"{field_name} must be one of {list(allowed)}.")
    return value


class PredictionRequest(BaseModel):
    """Seven pre-reference UCI Cleveland predictors.

    All keys are required; null is accepted because the serving pipeline explicitly imputes
    numeric (median) and categorical (most-frequent) features. Extra keys are rejected.
    """

    model_config = ConfigDict(extra="forbid", strict=False)

    age: float | None = Field(..., description="Age in years (18–120) or null.")
    sex: int | None = Field(..., description="UCI recorded sex code: 0 (female) or 1 (male).")
    cp: int | None = Field(
        ...,
        description="Chest pain type: 1=typical, 2=atypical, 3=non-anginal, 4=asymptomatic.",
    )
    trestbps: float | None = Field(
        ..., description="Resting blood pressure on admission in mm Hg (50–300) or null."
    )
    chol: float | None = Field(
        ..., description="Serum cholesterol in mg/dl (50–700) or null."
    )
    fbs: int | None = Field(
        ..., description="Fasting blood sugar > 120 mg/dl flag: 0 or 1."
    )
    restecg: int | None = Field(
        ..., description="Resting ECG result: 0=normal, 1=ST-T abnormality, 2=LV hypertrophy."
    )

    @field_validator("age", mode="before")
    @classmethod
    def check_age(cls, v: Any) -> float | None:
        return _validate_numeric_field(v, low=18.0, high=120.0, field_name="age")

    @field_validator("trestbps", mode="before")
    @classmethod
    def check_trestbps(cls, v: Any) -> float | None:
        return _validate_numeric_field(v, low=50.0, high=300.0, field_name="trestbps")

    @field_validator("chol", mode="before")
    @classmethod
    def check_chol(cls, v: Any) -> float | None:
        return _validate_numeric_field(v, low=50.0, high=700.0, field_name="chol")

    @field_validator("sex", mode="before")
    @classmethod
    def check_sex(cls, v: Any) -> int | None:
        return _validate_category_field(v, allowed=(0, 1), field_name="sex")

    @field_validator("cp", mode="before")
    @classmethod
    def check_cp(cls, v: Any) -> int | None:
        return _validate_category_field(v, allowed=(1, 2, 3, 4), field_name="cp")

    @field_validator("fbs", mode="before")
    @classmethod
    def check_fbs(cls, v: Any) -> int | None:
        return _validate_category_field(v, allowed=(0, 1), field_name="fbs")

    @field_validator("restecg", mode="before")
    @classmethod
    def check_restecg(cls, v: Any) -> int | None:
        return _validate_category_field(v, allowed=(0, 1, 2), field_name="restecg")

    def to_feature_dict(self) -> dict[str, float | None]:
        """Return ordered dict matching the 7-feature pipeline schema."""
        return {
            "age": self.age,
            "trestbps": self.trestbps,
            "chol": self.chol,
            "sex": float(self.sex) if self.sex is not None else None,
            "cp": float(self.cp) if self.cp is not None else None,
            "fbs": float(self.fbs) if self.fbs is not None else None,
            "restecg": float(self.restecg) if self.restecg is not None else None,
        }


class PredictionResponse(BaseModel):
    """Versioned prediction output for the local research demo."""

    model_config = ConfigDict(extra="forbid")

    model_version: str
    score: float
    decision: bool | None
    threshold: float | None
    research_demo: Literal[True] = True


class HealthResponse(BaseModel):
    """Service readiness payload."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ready"] = "ready"
    model_version: str
    research_demo: Literal[True] = True


class ErrorResponse(BaseModel):
    """Consistent API error payload without echoing raw input values."""

    model_config = ConfigDict(extra="forbid")

    error: str
    message: str
    request_id: str
    fields: list[str] = Field(default_factory=list)
