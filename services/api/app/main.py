"""SS-02 API & Oturum Yönetimi — giriş noktası.

Bu modül, HLD 3.3 (SS-02) sözleşmesindeki senkron hızlı yolu barındırır:
devre doğrulama, özellik çıkarımı ve yayımlanmış model tahmini.
Uzun işler (simülasyon, eğitim, büyük rapor) job kuyruğuna devredilir,
gerçek çalışma services/worker içinde yapılır.

Şema, uygulama açılmadan önce ``alembic upgrade head`` ile kurulur (HLD 3.8.1).
"""
from fastapi import FastAPI

from app.routers import calibration, circuits, models

app = FastAPI(
    title="Kuantum Simülatör Platformu API",
    version="0.2.0",
    description="Devre girişi, doğrulama, kalibrasyon bağlamı ve tahmin orkestrasyonu.",
)


@app.get("/health", tags=["ops"])
def health() -> dict:
    """Süreç ayakta mı — bağımlılık kontrolü yapmadan hızlı cevap (HLD 3.7.5)."""
    return {"status": "ok"}


@app.get("/readiness", tags=["ops"])
def readiness() -> dict:
    """DB, model registry ve zorunlu depolar kullanılabilir mi (HLD 3.7.5).

    TODO: Postgres / Redis / nesne deposu / aktif model kontrolü eklenecek (SS-10, SS-11).
    """
    return {"status": "not_implemented"}


app.include_router(circuits.router)  # SS-04 — devre girişi & doğrulama (FR-01..FR-05)
app.include_router(calibration.router)  # SS-05 — kalibrasyon (fake backend, KD-02)
app.include_router(models.router)  # SS-11 — model registry ve yayımlama (FR-15)
# TODO(SS-06/07): app.include_router(predictions.router) — simülasyon & ML tahmini
# TODO(SS-09): app.include_router(reports.router)        — metrik & rapor
