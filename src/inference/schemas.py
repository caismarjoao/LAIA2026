"""EXAMPLE API contract -- adapt field names/shapes to the official project spec.

These are the eight features from the DEMO training model in this repository.
The real trained model and official evaluator may expect a different contract.
"""
import math
from datetime import date

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ContractModel(BaseModel):
    # Extra keys often indicate leaks or a wrong payload from the evaluator.
    # Strict: strings are not silently converted to numeric values, bool != int.
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)



class FlightInput(ContractModel):
    YEAR: int = Field(ge=1900, le=2100)
    MONTH: int = Field(ge=1, le=12)
    DAY_OF_MONTH: int = Field(ge=1, le=31)
    DAY_OF_WEEK: int = Field(ge=1, le=7)
    QUARTER: int = Field(ge=1, le=4)

    CRS_DEP_TIME: int = Field(ge=0, le=2359)
    DISTANCE: float = Field(gt=0, le=50000)

    OP_UNIQUE_CARRIER: str = Field(
        min_length=2,
        max_length=3,
        pattern=r"^[A-Z0-9]{2,3}$"
    )

    OP_CARRIER_FL_NUM: int = Field(gt=0)
    TAIL_NUM: str = Field(min_length=1, max_length=20)

    ORIGIN_AIRPORT_ID: int = Field(gt=0)
    DEST_AIRPORT_ID: int = Field(gt=0, le=2147483647)

    @model_validator(mode="after")
    def check_calendar_and_schedule(self):
        try:
            flight_date = date(
                self.YEAR,
                self.MONTH,
                self.DAY_OF_MONTH
            )
        except ValueError as exc:
            raise ValueError(
                "Invalid calendar date"
            ) from exc

        if self.CRS_DEP_TIME % 100 >= 60:
            raise ValueError("Invalid departure time")

        if self.QUARTER != (self.MONTH - 1) // 3 + 1:
            raise ValueError("QUARTER does not match MONTH")

        if self.DAY_OF_WEEK != flight_date.isoweekday():
            raise ValueError(
                "DAY_OF_WEEK does not match flight date"
            )

        return self


class PredictionRequest(ContractModel):
    flights: list[FlightInput] = Field(min_length=1, max_length=1000)


class FlightPrediction(ContractModel):
    predicted_delay_class: int
    probabilities: dict[str, float] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_probabilities(self):
        if any(not math.isfinite(value) or not 0 <= value <= 1
               for value in self.probabilities.values()):
            raise ValueError("probabilities must be finite and between 0 and 1")
        if not math.isclose(sum(self.probabilities.values()), 1.0, abs_tol=1e-5):
            raise ValueError("probabilities must sum to 1")
        if str(self.predicted_delay_class) not in self.probabilities:
            raise ValueError("predicted class must be present in probabilities")
        return self


class PredictionResponse(ContractModel):
    predictions: list[FlightPrediction] = Field(min_length=1, max_length=1000)
