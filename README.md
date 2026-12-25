# Kuantum Simülatör Platformu (çalışma adı)

Kalibrasyon tabanlı kuantum gürültü tahmini ve dijital ikiz platformu. Bir kuantum
devresinin gürültülü cihazda nasıl davranacağını, ideal simülasyon ve Qiskit Aer
baseline'ı ile karşılaştırmalı olarak makine öğrenmesiyle tahmin eder.

Esnek qubit sayısıyla, Qiskit fake backend kalibrasyonları üzerinde çalışır; belirli
bir fiziksel kuantum bilgisayarına bağlı değildir (KD-07).

- Kapsam ve mimari kararlar: [docs/decisions.md](docs/decisions.md)
- Yol haritası: [docs/roadmap.md](docs/roadmap.md)


## Dizin yapısı

| Dizin | Sorumluluk (HLD alt sistemi) | Sorumlu ikili |
|---|---|---|
| `apps/web` | Web arayüzü — SS-01 | Ali Kağan · Ahmet Yusuf |
| `services/api` | API & oturum & güvenlik — SS-02, SS-03, SS-10, SS-11 | Ali Kağan · Ahmet Yusuf |
| `services/worker` | Devre işleme, simülasyon, ML tahmini — SS-04, SS-06, SS-07 | Furkan · Ali Kağan / Ahmet Yusuf · Yunus Emre / Yunus Emre · Aytuğ |
| `packages/quant_core` | Qiskit'e dokunan tüm kod: devre işleme, fake backend kalibrasyonu, benchmark havuzu, ideal/baseline/referans simülasyonu, seyrek dağılım ve metrikler — SS-04, SS-05, SS-06, SS-08, SS-09 | Aytuğ · Furkan |
| `data/benchmark-circuits` | ≥50 devrelik sürümlü havuz | Furkan · Ali Kağan |
| `infra` | Docker Compose, Nginx, ortam profilleri | tüm ekip |

## Şu an çalışan uçlar

`/health` ve `/readiness` dışındaki her uç `Authorization: Bearer <token>` ister (SS-03).

| Endpoint | Ne yapar |
|---|---|
| `GET /health`, `GET /readiness` | Servis durumu; `readiness` veritabanı, kuyruk (Redis) ve nesne deposunu kontrol eder, biri yoksa 503 |
| `POST /auth/login` | E-posta + şifre → access token (varsayılan 60 dk) |
| `GET /auth/me`, `POST /auth/password` | Oturumdaki kullanıcı; şifre değiştirme (eski token'lar geçersiz olur) |
| `GET /auth/quota` | Kota kullanımı: bekleyen/çalışan işler ve son 24 saatte başlatılan işler |
| `GET /users`, `POST /users`, `PATCH /users/{id}` | Kullanıcı yönetimi (yalnızca admin): ekleme, rol, devre dışı bırakma, şifre sıfırlama |
| `POST /circuits/validate` | OpenQASM 2.0/3.0 doğrulama; seçilen cihaza (`device_id`) sığma ve eşleme kontrolü; özellik çıkarımı, fiziksel qubit eşlemesi; PostgreSQL'e kayıt. Geçersiz devrede 422 + hata kodu ve satır |
| `GET /circuits` | Kullanıcının kendi devre geçmişi |
| `GET /calibration/backends` | Kullanılabilir cihazlar ve qubit sayıları (68 IBM fake backend, 1–156 qubit) |
| `GET /calibration/snapshot/{device_id}` | Cihazın kalibrasyon snapshot'ı: özet; `?include_details=true` ile qubit ve kapı bazlı değerler |
| `POST /models`, `GET /models`, `GET /models/{id}` | Model registry: eğitilmiş paketi taslak olarak kaydet (model_manager), listele (FR-15) |
| `POST /models/{id}/publish`, `POST /models/{id}/archive` | Yayımlama akışı ve kalite kapısı; eski sürümü yeniden yayımlamak geri dönüştür |
| `GET /models/published/{name}` | Bir modelin yayımlanmış sürümü |
| `POST /simulations` | Bir analiz oturumu için iş başlatır (202): `ideal`, `baseline` ve/veya `prediction` (ML tahmini + belirsizlik, FR-09/10) |
| `GET /simulations`, `GET /simulations/{id}` | İş durumu: queued → running → succeeded / failed; metrikler. Herkes yalnızca kendi işlerini görür |
| `GET /simulations/{id}/result` | Dağılımlar (nesne deposundan, hash kontrollü) ve metrikler (FR-11); tahminde beklenen hata, %90 sınırlar, güvenilirlik |
| `GET /simulations/{id}/report` | Analiz raporu (FR-12), JSON; `?download=true` ile dosya olarak (FR-17) |
| `GET /simulations/{id}/report.pdf` | Aynı rapor PDF olarak (FR-17) |
| `POST /comparisons` | Cihaz karşılaştırması (KD-13): bir devre 2–10 cihazda tahmin edilir; devrenin sığmadığı cihazlar gerekçesiyle ayrılır |
| `GET /comparisons`, `GET /comparisons/{id}` | Durum, modelin tahminine göre sıralama, baseline sıralaması, ayırt edilemeyen cihazlar, Türkçe özet |
| `GET /comparisons/{id}/report.pdf` | Karşılaştırma raporu PDF olarak |

**Roller:** `user` kendi devre, iş ve raporlarını yönetir; `model_manager` ayrıca
registry'ye model kaydeder ve yayımlar; `admin` her şeyi görür ve kullanıcıları yönetir.
Ayrıntı: KD-12.

**Kotalar ve sınırlar** (admin muaf; değerler `.env`'den, KD-14): kullanıcı başına aynı
anda 20 bekleyen/çalışan iş, 24 saatte 300 iş (karşılaştırmada cihaz başına bir iş);
doğrulama, iş ve karşılaştırma başlatma dakikada 60 istek; giriş, adres başına 5
dakikada 30 deneme. Aşılınca 429 ve `Retry-After` döner.

Henüz yok: web arayüzü. Simülasyon ve metrikler `quant_core`'da hazır, şimdilik veri
seti üretici üzerinden kullanılıyor (aşağıda). Sıralama için bkz. [docs/roadmap.md](docs/roadmap.md).

## Hızlı başlangıç (Profil 1 — Geliştirme)

```bash
cp .env.example .env
docker compose -f infra/docker-compose.dev.yml up --build
```

- Web arayüzü: http://localhost:5173 (giriş, rol menüsü, hesap; diğer ekranlar #23–#26)
- API: http://localhost:8000/docs
- İlk admin'i oluştur (API yalnızca admin'in hesap açmasına izin verir):
  `docker compose -f infra/docker-compose.dev.yml exec api python -m app.manage create-user --email <e-posta> --role admin`
  (şifre sorulur). Sonra `POST /auth/login` ile token al; Swagger'da **Authorize**'a yapıştır.
- `API_ENV` `development` dışındaysa API zayıf `API_SECRET_KEY` ile açılmaz:
  `openssl rand -hex 32` ile üret.
- Şema açılışta `alembic upgrade head` ile kurulur. Eski (create_all) bir veritabanı
  volume'un varsa bir kez `docker compose -f infra/docker-compose.dev.yml down -v`.
- `services/api/app` ve `packages/quant_core` volume mount + `--reload` ile canlı: kod
  değiştirince container'ı yeniden build etmene gerek yok (yeni bağımlılık eklenmediyse).

## Veri seti üretimi (Faz 2)

Benchmark havuzu × cihazlar × gizli kalibrasyon sapmaları için ideal, baseline ve
sentetik referans dağılımları üretir (KD-04). Çıktı aynı ayarlarla bayt bayt aynıdır.

```bash
cd services/worker
python -m app.dataset --out ../../data/datasets/v1 \
  --devices fake_manila,fake_lima,fake_quito,fake_jakarta,fake_lagos \
  --max-qubits 5 --instances 3 --drifts 2
```

| Dosya | İçerik |
|---|---|
| `circuits.jsonl` | QASM 3, aile, parametreler, mantıksal özellikler, ideal dağılım |
| `calibrations.jsonl` | cihazların bildirilen kalibrasyonu |
| `runs.jsonl.gz` | (devre, cihaz, drift) başına transpile bilgisi, baseline ve referans dağılımı, metrikler |
| `drifts.jsonl` | gizli günlük sapmalar — **ML girdisi değil**, yalnızca analiz |
| `systematics.jsonl` | gizli kalıcı koherent hatalar — **ML girdisi değil** |
| `manifest.json` | kütüphane sürümleri, yapılandırma, cihaz checksum'ları, dosya sha256'ları |

Dağılımlar seyrektir; bitstring'in en sağdaki karakteri klasik bit 0'dır (Qiskit ile aynı).

## Model değerlendirmesi (Faz 3)

```bash
cd services/worker
python -m app.ml.evaluate --data ../../data/datasets/v1 --split device \
  --models gbm,mlp,gnn,gnn_gbm,twin --oracle --out ../../reports/device.json
```

`--split` her zaman grup bazlıdır: `device` (leave-device-out, ana sonuç), `circuit`,
`family`, `drift`.

| Yöntem | Ne |
|---|---|
| `baseline` | Qiskit Aer, bildirilen kalibrasyon |
| `readout_fix` | analitik asimetrik readout düzeltmesi (ML değil) — ML'in geçmesi gereken çizgi |
| `gbm` | gradient boosting, özet özellikler |
| `mlp` | sinir ağı, özet özellikler (graf yok) |
| `gnn` | devre DAG'ı üzerinde GNN; `gnn − mlp` = devre yapısının katkısı |
| `gnn_gbm` | hibrit: GNN, GBM'in kaçırdığını öğrenir |
| `twin` | öğrenilmiş gürültü modeli: hata parametrelerini bildirilen kalibrasyondan tahmin eder, dağılımı Qiskit Aer hesaplar |
| `twin_gbm` | **önerilen yöntem**: twin'in tahmini üstüne GBM artık düzeltmesi (KD-05, 5. deneme); `twin_gnn` aynısı GNN ile |
| `oracle` | model değil: gizli çarpan ve drift dışındaki her şeyi bilen tavan (`--oracle`) |

`floor` sütunu, referans da sonlu shot'la örneklendiği için ulaşılabilecek en düşük TVD'dir.

`--uncertainty twin_gbm` her tahmin için beklenen hata ve %90 üst sınır da hesaplar
(FR-10). Ablation: `python -m app.ml.ablation --data …`.

## Model paketi ve registry (FR-15)

```bash
cd services/worker
# eğit (çapraz doğrulama metrikleriyle) ve paketi yaz
python -m app.ml.registry train --data ../../data/datasets/v1 --store ../../data/models --cv-folds 3
# paketle tahmin: dağılım, beklenen hata, %90 sınırlar, güvenilirlik skoru
python -m app.ml.registry predict --bundle ../../data/models/<bundle_id> --qasm bell.qasm --device fake_manila
# API'deki registry'ye taslak olarak kaydet, sonra yayımla
# (--upload: paketi önce nesne deposuna yükler; worker başka makinede/konteynerdeyse gerekli)
# (model_manager hesabı; şifre API_PASSWORD'den okunur ya da sorulur; API_TOKEN da olur)
python -m app.ml.registry register --upload --bundle ../../data/models/<bundle_id> --api http://localhost:8000 \
  --email <model_manager e-postası>
curl -X POST http://localhost:8000/models/<id>/publish -H "Authorization: Bearer $TOKEN"
```

Paket = `model.pkl` (twin + GBM artığı + belirsizlik modeli) + `metadata.json`
(veri seti sha256'ları, ayarlar, kütüphane sürümleri, git commit, CV metrikleri).
Yükleme öncesinde `model.pkl`'nin sha256'sı doğrulanır. Kalite kapısı:
- metrikleri olmayan sürüm yayımlanmaz;
- aynı veri setinde yayımlanmış sürümden kötü olan sürüm yayımlanmaz.

İkisi de `force` ile aşılabilir. Ayrıntı: KD-08.

## Simülasyon işleri (SS-10)

```bash
# 0) giriş → token
TOKEN=$(curl -s -X POST localhost:8000/auth/login -H 'Content-Type: application/json' \
  -d '{"email": "<e-posta>", "password": "<şifre>"}' | python -c 'import json,sys; print(json.load(sys.stdin)["access_token"])')
AUTH="Authorization: Bearer $TOKEN"
# 1) devreyi doğrula → analysis_session_id
curl -X POST localhost:8000/circuits/validate -H "$AUTH" -H 'Content-Type: application/json' \
  -d '{"qasm": "...", "device_id": "fake_kolkata"}'
# 2) işi başlat → iş kimliği (202, status=queued); prediction yayımlanmış modeli kullanır
curl -X POST localhost:8000/simulations -H "$AUTH" -H 'Content-Type: application/json' \
  -d '{"analysis_session_id": "<id>", "kinds": ["ideal", "baseline", "prediction"], "shots": 4096}'
# 3) durumu izle, bitince sonucu ve raporu al
curl -H "$AUTH" localhost:8000/simulations/<job_id>
curl -H "$AUTH" localhost:8000/simulations/<job_id>/result
curl -H "$AUTH" -o rapor.pdf localhost:8000/simulations/<job_id>/report.pdf
```

Aynı devreyi birkaç cihazda karşılaştırmak için (KD-13):

```bash
curl -X POST localhost:8000/comparisons -H "$AUTH" -H 'Content-Type: application/json' \
  -d '{"qasm": "...", "device_ids": ["fake_manila", "fake_lima", "fake_kolkata"]}'
curl -H "$AUTH" localhost:8000/comparisons/<id>              # sıralama ve özet
curl -H "$AUTH" -o karsilastirma.pdf localhost:8000/comparisons/<id>/report.pdf
```

Worker: `cd services/worker && python -m app.main`. Ortam değişkenleri:
- `DATABASE_URL`, `REDIS_URL`;
- `OBJECT_STORE_ENDPOINT` (MinIO/S3), yoksa `OBJECT_STORE_DIR` (yerel klasör);
- `WORKER_LEASE_SECONDS` (60), `WORKER_HEARTBEAT_SECONDS` (15).

Aynı anda birden çok worker çalışabilir. Ölen worker'ın işi, kirası dolunca kuyruğa
geri döner. Ayrıntı: KD-09.

## Testler

```bash
pip install -e "packages/quant_core[test]" -r services/api/requirements.txt -r services/worker/requirements.txt httpx fakeredis moto
pytest packages/quant_core
pytest services/api        # SQLite üzerinde, şema Alembic migration'larıyla kurulur
pytest services/worker     # veri seti üretici, ML, iş kuyruğu (fakeredis)
```

Web arayüzü (Node 22):

```bash
cd apps/web && npm ci
npm test          # API istemcisi, hata mesajları, roller, oturum
npm run dev       # http://localhost:5173; /api istekleri localhost:8000'e gider (VITE_PROXY_TARGET)
```

Şema değişikliği yapınca: `cd services/api && alembic revision --autogenerate -m "..."`.
`test_migrations_match_models` migration yazılmadıysa kırılır.

## Ortam profilleri

1. **Geliştirme** — tek makine, Docker Compose, açık kaynak fake backend.
2. **Entegrasyon/Test** — ortak lab sunucusu, gerçek Postgres/Redis/MinIO.
3. **Demo/Üretim Prototipi** — kontrollü sunucu, TLS/RBAC/secret aktif.

Ayrıntılı platform planı ve bağlantı diyagramı için proje sayfasına bakın (bkz. paylaşılan link).
