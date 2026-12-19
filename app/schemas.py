"""Pydantic schemas used to validate incoming patient data and shape responses."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PatientData(BaseModel):
    """Patient information required for a diabetes prediction."""

    model_config = ConfigDict(
        extra="forbid",  # reject unknown fields
        json_schema_extra={
            "example": {
                "age": 36, "sex": 0, "bmi": 26.0, "systolic_bp": 124,
                "diastolic_bp": 79, "fasting_glucose": 138, "hba1c": 6.8,
                "fasting_insulin": 22.9, "total_cholesterol": 186, "hdl": 46,
                "ldl": 33, "triglycerides": 157, "smoker": 1,
                "physically_active": 1, "family_history_diabetes": 0,
            }
        },
    )

    age: int = Field(..., ge=1, le=120, description="Age in years")
    sex: Literal[0, 1] = Field(..., description="0 = female, 1 = male")
    bmi: float = Field(..., ge=10, le=70, description="Body mass index")
    systolic_bp: int = Field(..., ge=60, le=250, description="Systolic blood pressure (mmHg)")
    diastolic_bp: int = Field(..., ge=30, le=150, description="Diastolic blood pressure (mmHg)")
    fasting_glucose: int = Field(..., ge=40, le=500, description="Fasting glucose (mg/dL)")
    hba1c: float = Field(..., ge=3, le=18, description="HbA1c (%)")
    fasting_insulin: float = Field(..., ge=0, le=500, description="Fasting insulin (uIU/mL)")
    total_cholesterol: int = Field(..., ge=50, le=500, description="Total cholesterol (mg/dL)")
    hdl: int = Field(..., ge=5, le=150, description="HDL cholesterol (mg/dL)")
    ldl: int = Field(..., ge=5, le=400, description="LDL cholesterol (mg/dL)")
    triglycerides: int = Field(..., ge=10, le=2000, description="Triglycerides (mg/dL)")
    smoker: Literal[0, 1] = Field(..., description="0 = no, 1 = yes")
    physically_active: Literal[0, 1] = Field(..., description="0 = no, 1 = yes")
    family_history_diabetes: Literal[0, 1] = Field(..., description="0 = no, 1 = yes")


class PredictionResponse(BaseModel):
    model_name: str
    prediction: int = Field(..., description="0 = non-diabetic, 1 = diabetic")
    predicted_class: str
    probability_diabetic: float


class ErrorResponse(BaseModel):
    error: str
    details: list | str | None = None
