"""FR-15 model registry request/response contracts."""
from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


class ModelRegistration(BaseModel):
    """Body of ``POST /models``; produced by ``python -m app.ml.registry register``."""

    name: str = Field(..., min_length=1, max_length=100, description="Model family, e.g. twin_gbm.")
    bundle_id: str = Field(..., min_length=1, max_length=200)
    artifact_uri: str = Field(..., description="Where the bundle is, e.g. file:///… or s3://….")
    artifact_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$")
    configuration: dict[str, Any] = Field(default_factory=dict)
    training: dict[str, Any] = Field(default_factory=dict, description="Dataset hashes, config, devices.")
    metrics: dict[str, Any] = Field(default_factory=dict, description="Cross-validation results; cv_tvd is the gate metric.")
    versions: dict[str, Any] = Field(default_factory=dict, description="Library versions.")
    code: dict[str, Any] = Field(default_factory=dict, description="e.g. git_commit.")
    notes: Optional[str] = None


class PublishRequest(BaseModel):
    force: bool = Field(False, description="Publish even if the quality gate refuses.")
    notes: Optional[str] = None


class ModelVersionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    version: int
    bundle_id: str
    status: str
    artifact_uri: str
    artifact_sha256: str
    configuration: dict[str, Any]
    training: dict[str, Any]
    metrics: dict[str, Any]
    versions: dict[str, Any]
    code: dict[str, Any]
    notes: Optional[str]
    created_at: datetime
    published_at: Optional[datetime]
    archived_at: Optional[datetime]


class PublishResult(BaseModel):
    published: ModelVersionOut
    archived: Optional[ModelVersionOut] = None
    gate: dict[str, Any]


class AdaptationRegistration(BaseModel):
    """Body of ``POST /models/{id}/adaptations``; produced by ``python -m app.ml.registry adapt``."""

    bundle_id: str = Field(..., min_length=1, max_length=200, description="Must be the model version's bundle.")
    device_id: str = Field(..., min_length=1, max_length=100)
    shift: list[float] = Field(..., min_length=2, max_length=2, description="[θ, φ] log-intercept shift.")
    accepted: bool = Field(..., description="Whether the held-out check confirmed the shift.")
    evidence: dict[str, Any] = Field(default_factory=dict, description="Calibration circuits, check and fit TVDs.")
    measurements_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$")


class AdaptationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    model_version_id: str
    device_id: str
    shift_theta: float
    shift_phi: float
    accepted: bool
    active: bool
    evidence: dict[str, Any]
    measurements_sha256: str
    created_at: datetime
    deactivated_at: Optional[datetime]
