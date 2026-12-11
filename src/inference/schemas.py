"""API contract for /classify, following mlops_project_flight.v1.1 (section 3.B).

Request:  {"instances": [ {raw BTS pre-departure fields, e.g. "FL_DATE": "2025-05-15", ...}, ... ]}
Response: {"classifications": ["moderate_delay", "on_time", ...]}

Design decisions:
- The evaluator sends RAW BTS records with the original column names. They will
  contain more columns than our model uses, so unknown keys are IGNORED (not
  rejected). Only the allowlist (MODEL_FEATURES, plus the calendar columns of
  LEGACY_MODEL_FEATURES for pre-#51 models) ever reaches the model, which is
  what prevents leakage: a DEP_DELAY sent by mistake is simply discarded.
- FL_DATE is the source of truth for the calendar features. MONTH, DAY_OF_MONTH,
  DAY_OF_WEEK and cyclical features are derived from it inside the pipeline,
  while YEAR and QUARTER are excluded to avoid temporal drift (Issue #51).
- Non-date features may be missing or null: the trained pipeline imputes them
  (median / "UNKNOWN"), so a single incomplete record does not fail the batch.
- Values that ARE present must be valid. Wrong types or out-of-range values
  return 422 with the location of the problem (e.g. instances.3.DISTANCE).
"""

import re
from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Features the trained pipeline expects, in this order (matches input_features in src/data/clean_data.py).
MODEL_FEATURES = [
    "FL_DATE",
    "CRS_DEP_TIME",
    "DISTANCE",
    "OP_UNIQUE_CARRIER",
    "TAIL_NUM",
    "ORIGIN_AIRPORT_ID",
    "DEST_AIRPORT_ID",
    "OP_CARRIER_FL_NUM",
]

# Contract of models trained before Issue #51 (calendar columns instead of FL_DATE).
# Kept so a new API image still serves the current champion until a retrained
# model is promoted; remove once no registered champion uses it.
LEGACY_MODEL_FEATURES = [
    "YEAR",
    "QUARTER",
    "MONTH",
    "DAY_OF_MONTH",
    "DAY_OF_WEEK",
    "OP_CARRIER_FL_NUM",
    "CRS_DEP_TIME",
    "DISTANCE",
    "OP_UNIQUE_CARRIER",
    "TAIL_NUM",
    "ORIGIN_AIRPORT_ID",
    "DEST_AIRPORT_ID",
]

SUPPORTED_FEATURE_CONTRACTS = (MODEL_FEATURES, LEGACY_MODEL_FEATURES)
_ALL_FEATURES = list(dict.fromkeys(MODEL_FEATURES + LEGACY_MODEL_FEATURES))

# Model class index -> category name required by the specification.
# Thresholds (configs/datasets/bts_flights_config.yaml) match the spec:
# <15 min, 15..59 min, >=60 min.
CLASS_LABELS = {0: "on_time", 1: "moderate_delay", 2: "severe_delay"}
DelayCategory = Literal["on_time", "moderate_delay", "severe_delay"]

MAX_INSTANCES = 10_000

# Request ids are stored and logged, so only short, plain ids are accepted
# (the leaderboard sends UUIDs). Same rule for the X-Request-ID header.
REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9._-]{1,64}")
MODE_PATTERN = re.compile(r"[a-z_-]{1,32}")

# Formats seen in BTS exports: ISO ("2025-05-15") and the TranStats CSV format.
_DATE_FORMATS = ("%Y-%m-%d", "%m/%d/%Y %I:%M:%S %p", "%m/%d/%Y")


class FlightInstance(BaseModel):
    # extra="ignore": raw BTS records have many columns we do not use.
    # Lax mode: "1430" -> 1430 and 600 -> 600.0 are accepted, "abc" is not.
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    FL_DATE: date | None = None

    YEAR: int | None = Field(default=None, ge=1900, le=2100)
    QUARTER: int | None = Field(default=None, ge=1, le=4)
    MONTH: int | None = Field(default=None, ge=1, le=12)
    DAY_OF_MONTH: int | None = Field(default=None, ge=1, le=31)
    DAY_OF_WEEK: int | None = Field(default=None, ge=1, le=7)

    OP_CARRIER_FL_NUM: int | None = Field(default=None, gt=0)
    CRS_DEP_TIME: int | None = Field(default=None, ge=0, le=2359)
    DISTANCE: float | None = Field(default=None, gt=0, le=50000)

    # No whitelist of carriers/airports: unseen values are handled by the
    # encoders (handle_unknown) instead of being rejected.
    OP_UNIQUE_CARRIER: str | None = Field(default=None, min_length=1, max_length=10)
    TAIL_NUM: str | None = Field(default=None, min_length=1, max_length=20)
    ORIGIN_AIRPORT_ID: int | None = Field(default=None, gt=0)
    DEST_AIRPORT_ID: int | None = Field(default=None, gt=0)

    @model_validator(mode="before")
    @classmethod
    def blank_strings_are_missing(cls, data: Any) -> Any:
        # Empty CSV cells often arrive as "" (e.g. TAIL_NUM); treat them as null.
        if isinstance(data, dict):
            return {
                k: (None if isinstance(v, str) and not v.strip() else v)
                for k, v in data.items()
            }
        return data

    @field_validator("FL_DATE", mode="before")
    @classmethod
    def parse_bts_date(cls, value: Any) -> Any:
        if isinstance(value, str):
            text = value.strip()
            for fmt in _DATE_FORMATS:
                try:
                    return datetime.strptime(text, fmt).date()
                except ValueError:
                    continue
            raise ValueError(
                "FL_DATE must be a date such as '2025-05-15' or '5/15/2025 12:00:00 AM'"
            )
        return value

    @field_validator("OP_UNIQUE_CARRIER", "TAIL_NUM")
    @classmethod
    def normalise_codes(cls, value: str | None) -> str | None:
        return value.strip().upper() if value is not None else None

    @model_validator(mode="after")
    def derive_calendar_features(self):
        if self.FL_DATE is not None:
            flight_date = self.FL_DATE
        elif None not in (self.YEAR, self.MONTH, self.DAY_OF_MONTH):
            try:
                flight_date = date(self.YEAR, self.MONTH, self.DAY_OF_MONTH)
            except ValueError as exc:
                raise ValueError("Invalid calendar date") from exc
        else:
            raise ValueError("FL_DATE is required (or YEAR, MONTH and DAY_OF_MONTH)")

        # FL_DATE wins over any calendar columns that were also sent.
        self.FL_DATE = flight_date
        self.YEAR = flight_date.year
        self.MONTH = flight_date.month
        self.DAY_OF_MONTH = flight_date.day
        self.QUARTER = (flight_date.month - 1) // 3 + 1
        self.DAY_OF_WEEK = flight_date.isoweekday()  # Monday=1, as in BTS

        if self.CRS_DEP_TIME is not None and self.CRS_DEP_TIME % 100 >= 60:
            raise ValueError("CRS_DEP_TIME must be HHMM with minutes < 60")
        return self

    def to_model_features(self) -> dict:
        """Only the allowlisted features (all supported contracts); everything else is dropped.

        The model then selects exactly the columns in its own feature_names_in_.
        """
        values = self.model_dump(mode="json", include=set(_ALL_FEATURES))
        return {name: values[name] for name in _ALL_FEATURES}


def clean_request_id(value: Any) -> str | None:
    """The id if it is safe to store and log, otherwise None."""
    if isinstance(value, int) and not isinstance(value, bool):
        value = str(value)
    if isinstance(value, str) and REQUEST_ID_PATTERN.fullmatch(value.strip()):
        return value.strip()
    return None


def clean_mode(value: Any) -> str | None:
    """'live' / 'sandbox' as sent (lower-cased); unusable values become None."""
    if isinstance(value, str) and MODE_PATTERN.fullmatch(value.strip().lower()):
        return value.strip().lower()
    return None


class ClassifyRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    # An empty list is valid and returns an empty list (one output per input).
    instances: list[FlightInstance] = Field(max_length=MAX_INSTANCES)

    # Sent by the leaderboard with every request and repeated in the /labels
    # delivery, so predictions and labels can be joined on request_id. Both are
    # optional and never cause a 422: an unusable value is treated as missing.
    request_id: str | None = None
    mode: str | None = None

    @field_validator("request_id", mode="before")
    @classmethod
    def _request_id(cls, value: Any) -> str | None:
        return clean_request_id(value)

    @field_validator("mode", mode="before")
    @classmethod
    def _mode(cls, value: Any) -> str | None:
        return clean_mode(value)


class ClassifyResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    classifications: list[DelayCategory]


class LabelsRequest(BaseModel):
    """Delivery from the leaderboard to POST /labels, after a request is scored.

    {"request_id": "...", "mode": "live" | "sandbox",
     "labels": ["on_time", ...], "outcomes": [{"DEP_TIME": 851, ...}, ...]}

    labels and outcomes have one element per instance of the original
    /classify request, in the same order. Each outcome is kept as received;
    its fields are typed when stored (prediction_log.OUTCOME_FIELDS), so one
    odd value does not make the whole delivery invalid.
    """

    model_config = ConfigDict(extra="ignore")

    request_id: str
    mode: str | None = None
    labels: list[DelayCategory] = Field(max_length=MAX_INSTANCES)
    outcomes: list[dict[str, Any]] = Field(max_length=MAX_INSTANCES)

    @field_validator("request_id", mode="before")
    @classmethod
    def _request_id(cls, value: Any) -> str:
        # Same rule as /classify, otherwise the delivery could never be joined.
        cleaned = clean_request_id(value)
        if cleaned is None:
            raise ValueError(
                "request_id must be 1-64 characters from A-Z a-z 0-9 . _ -"
            )
        return cleaned

    @field_validator("mode", mode="before")
    @classmethod
    def _mode(cls, value: Any) -> str | None:
        return clean_mode(value)

    @model_validator(mode="after")
    def same_length(self):
        if len(self.labels) != len(self.outcomes):
            raise ValueError(
                f"labels ({len(self.labels)}) and outcomes ({len(self.outcomes)}) "
                "must have one element per instance"
            )
        return self
