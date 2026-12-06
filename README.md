# QuanT Dijital İkiz Platformu

Kalibrasyon tabanlı kuantum gürültü tahmini ve dijital ikiz platformu. Bir kuantum
devresinin gürültülü cihazda nasıl davranacağını, ideal simülasyon ve Qiskit Aer
baseline'ı ile karşılaştırmalı olarak makine öğrenmesiyle tahmin eder.

Proje TOBB ETÜ QuanT 5-qubit bilgisayarı için başladı; güncel kapsamda esnek qubit
sayısı ve Qiskit fake backend kalibrasyonlarıyla çalışır.

- Kapsam ve mimari kararlar: [docs/decisions.md](docs/decisions.md)
- Yol haritası: [docs/roadmap.md](docs/roadmap.md)


## Dizin yapısı

| Dizin | Sorumluluk (HLD alt sistemi) | Sorumlu ikili |
|---|---|---|
| `apps/web` | Web arayüzü — SS-01 | Ali Kağan · Ahmet Yusuf |
| `services/api` | API & oturum & güvenlik — SS-02, SS-03, SS-10, SS-11 | Ali Kağan · Ahmet Yusuf |
| `services/worker` | Devre işleme, simülasyon, ML tahmini — SS-04, SS-06, SS-07 | Furkan · Ali Kağan / Ahmet Yusuf · Yunus Emre / Yunus Emre · Aytuğ |
| `packages/quant_core` | Qiskit'e dokunan tüm kod: devre işleme, fake backend kalibrasyonu — SS-04, SS-05 | Aytuğ · Furkan |
| `data/benchmark-circuits` | ≥50 devrelik sürümlü havuz | Furkan · Ali Kağan |
| `infra` | Docker Compose, Nginx, ortam profilleri | tüm ekip |

## Şu an çalışan uçlar

| Endpoint | Ne yapar |
|---|---|
| `GET /health`, `GET /readiness` | Servis durumu |
| `POST /circuits/validate` | OpenQASM 2.0/3.0 doğrulama; seçilen cihaza (`device_id`) sığma ve eşleme kontrolü; özellik çıkarımı, fiziksel qubit eşlemesi; PostgreSQL'e kayıt. Geçersiz devrede 422 + hata kodu ve satır |
| `GET /circuits` | Kaydedilmiş devre geçmişi |
| `GET /calibration/backends` | Kullanılabilir cihazlar ve qubit sayıları (68 IBM fake backend, 1–156 qubit) |
| `GET /calibration/snapshot/{device_id}` | Cihazın kalibrasyon snapshot'ı: özet; `?include_details=true` ile qubit ve kapı bazlı değerler |

Henüz yok: ideal/baseline simülasyon (FR-07/08), ML tahmini (FR-09/10), metrikler
ve rapor (FR-11/12), web arayüzü. Sıralama için bkz. [docs/roadmap.md](docs/roadmap.md).

## Hızlı başlangıç (Profil 1 — Geliştirme)

```bash
cp .env.example .env
docker compose -f infra/docker-compose.dev.yml up --build
```

- API: http://localhost:8000/docs
- Şema açılışta `alembic upgrade head` ile kurulur. Eski (create_all) bir veritabanı
  volume'un varsa bir kez `docker compose -f infra/docker-compose.dev.yml down -v`.
- `services/api/app` ve `packages/quant_core` volume mount + `--reload` ile canlı: kod
  değiştirince container'ı yeniden build etmene gerek yok (yeni bağımlılık eklenmediyse).

## Testler

```bash
pip install -e "packages/quant_core[test]" -r services/api/requirements.txt httpx
pytest packages/quant_core
pytest services/api        # SQLite üzerinde, şema Alembic migration'larıyla kurulur
```

Şema değişikliği yapınca: `cd services/api && alembic revision --autogenerate -m "..."`.
`test_migrations_match_models` migration yazılmadıysa kırılır.

## Ortam profilleri

1. **Geliştirme** — tek makine, Docker Compose, açık kaynak fake backend.
2. **Entegrasyon/Test** — ortak lab sunucusu, gerçek Postgres/Redis/MinIO.
3. **Demo/Üretim Prototipi** — kontrollü sunucu, TLS/RBAC/secret aktif.

Ayrıntılı platform planı ve bağlantı diyagramı için proje sayfasına bakın (bkz. paylaşılan link).
