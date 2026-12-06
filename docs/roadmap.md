# Yol Haritası

Kararların gerekçesi için bkz. [decisions.md](decisions.md).

## Faz 1 — Temeli düzelt

- [x] Kalibrasyon şeması qubit ve kuplör bazlı; `calibrated_at` = backend kalibrasyon tarihi (KD-02)
- [x] FR-03: backend'e bağlı qubit sınırı, transpile ve fiziksel eşleme (KD-01)
- [x] FR-04: tek-qubit / iki-qubit / CX sayısı, transpile sonrası derinlik; iki-qubit sayım hatasının düzeltilmesi
- [x] Kalibrasyon adaptörünün düzgün bir Python paketi olması (`sys.path` hilesinin kaldırılması)
- [x] Alembic migration'ları
- [x] Birim testleri ve CI'da çalıştırılması
- [ ] Docker Compose ile uçtan uca deneme (PostgreSQL üzerinde migration)

## Faz 2 — Veri üretim hattı

- [ ] Benchmark devre üreticisi: kalibrasyon, Bell, GHZ, rastgele Clifford, düşük derinlikli parametrik, küçük algoritmalar; değişken qubit sayısı
- [ ] İdeal ve baseline simülasyon (FR-07, FR-08) — worker'da, job kuyruğu ile (SS-10)
- [ ] Sentetik referans üretici: kalibrasyon sapması + sürümlü seed (KD-04)
- [ ] Seyrek dağılım formatı ve nesne deposu (NFR-07)
- [ ] Metrikler: TVD, JSD, MAE, Weighted Jaccard + testleri (FR-11)
- [ ] Sürümlü veri seti manifesti

## Faz 3 — ML

- [ ] Özellik tabanlı GBM baseline modeli
- [ ] Devre DAG'ı üzerinde GNN
- [ ] Grup bazlı split, leave-device-out değerlendirme, ablation
- [ ] Belirsizlik ve güvenilirlik skoru (FR-10)
- [ ] Model registry ve yayımlama akışı (FR-15)

## Faz 4 — Platform

- [ ] Tahmin ve rapor uçları; PDF/JSON dışa aktarma (FR-12, FR-17)
- [ ] Web arayüzü: yükleme, doğrulama, cihaz seçimi, sonuç, geçmiş
- [ ] Kimlik doğrulama ve RBAC (SS-03)
- [ ] **Öğrenme modu** (KD-06)
