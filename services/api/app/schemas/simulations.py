from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Kind = Literal["ideal", "baseline", "prediction"]


class SimulationRequest(BaseModel):
    analysis_session_id: str = Field(description="POST /circuits/validate cevabındaki oturum.")
    kinds: list[Kind] = Field(
        default=["ideal", "baseline"], min_length=1,
        description="ideal (FR-07), baseline (FR-08), prediction (ML tahmini + belirsizlik, FR-09/10).",
    )
    shots: int = Field(default=4096, ge=1, le=100_000, description="Baseline örnekleme sayısı.")
    model_version_id: Optional[str] = Field(
        default=None,
        description="Yalnızca prediction için: belirli bir model sürümü (yayımlanmış ya da "
        "arşivlenmiş). Verilmezse işin oluşturulduğu andaki yayımlanmış model kullanılır.",
    )
    seed: Optional[int] = Field(
        default=None, ge=0, lt=2**31,
        description="Verilmezse oturumdan türetilir: aynı istek → aynı sonuç (NFR-10).",
    )


class SimulationJobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    analysis_session_id: str
    kinds: list[str]
    model_version_id: Optional[str] = None
    shots: int
    seed: int
    status: str
    attempts: int
    max_attempts: int
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    metrics: Optional[dict] = None
    info: Optional[dict] = None
    created_at: datetime
    enqueued_at: Optional[datetime] = None
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None


class SimulationResult(BaseModel):
    job_id: str
    analysis_session_id: str
    device_id: str
    model_version_id: Optional[str] = None
    distributions: dict[str, dict] = Field(description="Tür → seyrek dağılım (NFR-07).")
    metrics: dict
