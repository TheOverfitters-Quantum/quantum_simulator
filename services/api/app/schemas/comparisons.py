from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field

MAX_DEVICES = 10


class ComparisonRequest(BaseModel):
    qasm: str = Field(..., description="OpenQASM 3.0 (veya 2.0) devre metni.")
    device_ids: list[str] = Field(
        ..., min_length=2, max_length=MAX_DEVICES,
        description=f"Karşılaştırılacak cihazlar (2–{MAX_DEVICES}); liste: GET /calibration/backends.",
    )
    shots: int = Field(default=4096, ge=1, le=100_000, description="Her cihazda baseline örnekleme sayısı.")
    seed: Optional[int] = Field(default=None, ge=0, lt=2**31,
                                description="Bütün cihazlarda aynı; verilmezse karşılaştırmadan türetilir.")
    model_version_id: Optional[str] = Field(default=None, description="Verilmezse yayımlanmış model.")


class ComparisonListItem(BaseModel):
    id: str
    status: str
    created_at: datetime
    device_ids: list[str]
    ranking: list[str]
    progress: dict
