# QuanT Dijital İkiz Platformu

TOBB ETÜ QuanT 5-qubit kuantum bilgisayarı için kalibrasyon tabanlı gürültü tahmini ve
dijital ikiz platformu. Mimari kararlar için bkz. `docs/`.

## Karar (2026-09): açık kaynak, esnek qubit fazı

İlk fazda gerçek QuanT bağlantısı yok. Bunun yerine:
- **Kalibrasyon:** Qiskit'in resmi Fake Provider'ındaki, artık emekli gerçek IBM
  cihazlarının anonimleştirilmiş kalibrasyon verileri (`integrations/quant-adapter`).
- **Qubit sayısı:** sabit bir tavan yok; `/circuits/validate` devreyi reddetmez,
  bunun yerine simülasyon maliyetine göre bilgilendirici bir `simulation_risk`
  notu döner (low / medium / high).

QuanT erişimi geldiğinde `QUANT_ADAPTER_MODE=live` ile gerçek donanıma geçilecek;
API/worker sözleşmesi değişmeyecek.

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
| `GET /calibration/snapshot/{device_id}` | Cihazın kalibrasyon özeti (T1/T2, gate/readout error) — 24 saatlik tazelik penceresiyle önbelleklenir |

Henüz yok: ideal/baseline simülasyon (FR-07/08), ML tahmini (FR-09/10), metrikler
ve rapor (FR-11/12), web arayüzü.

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
3. **Demo/Üretim Prototipi** — kontrollü sunucu, TLS/RBAC/secret aktif, (ileride) gerçek QuanT erişimi.

Ayrıntılı platform planı ve bağlantı diyagramı için proje sayfasına bakın (bkz. paylaşılan link).
