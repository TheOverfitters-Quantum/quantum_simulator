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
| `integrations/quant-adapter` | Açık kaynak kalibrasyon (fake backend) — SS-05 | Aytuğ · Furkan |
| `data/benchmark-circuits` | ≥50 devrelik sürümlü havuz | Furkan · Ali Kağan |
| `infra` | Docker Compose, Nginx, ortam profilleri | tüm ekip |

## Şu an çalışan uçlar

| Endpoint | Ne yapar |
|---|---|
| `GET /health`, `GET /readiness` | Servis durumu |
| `POST /circuits/validate` | OpenQASM 2.0/3.0 devre doğrulama, özellik çıkarımı, PostgreSQL'e kayıt |
| `GET /circuits` | Kaydedilmiş devre geçmişi |
| `GET /calibration/backends` | Kullanılabilir açık kaynak cihaz listesi (68 IBM fake backend) |
| `GET /calibration/snapshot/{device_id}` | Cihazın kalibrasyon özeti (ortalama T1/T2, gate/readout error) |

Henüz yok: ideal/baseline simülasyon (FR-07/08), ML tahmini (FR-09/10), metrikler
ve rapor (FR-11/12), web arayüzü. Sıralama için bkz. [docs/roadmap.md](docs/roadmap.md).

## Hızlı başlangıç (Profil 1 — Geliştirme)

```bash
cp .env.example .env
docker compose -f infra/docker-compose.dev.yml up --build
```

- API: http://localhost:8000/docs
- `services/api/app` volume mount + `--reload` ile canlı: kod değiştirince
  container'ı yeniden build etmene gerek yok (yeni bir bağımlılık eklenmediyse).

## Ortam profilleri

1. **Geliştirme** — tek makine, Docker Compose, açık kaynak fake backend.
2. **Entegrasyon/Test** — ortak lab sunucusu, gerçek Postgres/Redis/MinIO.
3. **Demo/Üretim Prototipi** — kontrollü sunucu, TLS/RBAC/secret aktif.

Ayrıntılı platform planı ve bağlantı diyagramı için proje sayfasına bakın (bkz. paylaşılan link).
