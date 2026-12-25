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

- [x] Benchmark devre üreticisi: basis, süperpozisyon, Bell, GHZ, rastgele Clifford, mirror, HEA, Bernstein–Vazirani, Grover; değişken qubit sayısı, deterministik, QASM 3
- [x] İdeal ve baseline simülasyon (FR-07, FR-08) — `quant_core.simulation`
- [x] Sentetik referans üretici: kalibrasyon sapması + asimetrik readout + türetilmiş seed'ler (KD-04)
- [x] Seyrek dağılım formatı (NFR-07)
- [x] Metrikler: TVD, JSD, MAE, Weighted Jaccard + testleri (FR-11)
- [x] Sürümlü veri seti üretici ve manifest (`services/worker/app/dataset.py`), bayt bayt tekrar üretilebilir

### Faz 2b — Platforma bağlama

- [x] Simülasyonun worker'da job kuyruğu ile çalışması (SS-10, Redis): kira + heartbeat, yeniden deneme, reaper (KD-09)
- [x] Dağılımların nesne deposunda saklanması (MinIO/S3) ve veritabanında referansı (`quant_core.storage`)
- [x] API uçları: ideal/baseline simülasyon başlat, sonuç ve metrikleri getir (`/simulations`); `/readiness` gerçek kontrol
- [x] Büyük cihazlarda (127/156 qubit) gürültü modeli üretim süresinin ölçülmesi: ≤1,3 sn; asıl maliyet aktif qubit × shot (KD-09)

## Faz 3 — ML

- [x] Analitik asimetrik readout düzeltmesi (fizik-bilgili, ML olmayan karşılaştırma)
- [x] Özellik tabanlı GBM düzeltme modeli + hata seviyesi modeli (`services/worker/app/ml`)
- [x] Grup bazlı split (device / circuit / family / drift) ve değerlendirme raporu
- [x] Referansa kalıcı sistematik hatalar (CX aşırı dönmesi, ZZ crosstalk) — KD-04
- [x] Sistematik hata büyüklüklerine duyarlılık analizi (`--systematic-scale`, `--persistent-sigma`)
- [x] Twin'e doygunluk (sınır) parametresi — denendi, kazanç yok (KD-05, 8. deneme); seçenek olarak kaldı
- [x] Devre DAG'ı üzerinde GNN, graf'sız MLP karşılaştırması ve GBM üstüne hibrit
- [x] Bilinebilir tavan (kâhin) ile model–tavan farkının ölçülmesi
- [x] Öğrenilmiş gürültü modeli (simülasyon döngüde, `twin`) — model–tavan farkını kapatma
- [x] Yanlış tanımlanmış hata ailesine dayanıklılık (referans farklı bir yasayla üretilince; `--scenario`)
- [x] Twin + GBM/GNN artık düzeltmesi
- [x] Ablation: özellik grupları ve twin yasası (`python -m app.ml.ablation`, KD-05 9. deneme)
- [x] Belirsizlik ve güvenilirlik skoru (FR-10): beklenen hata + konformal %90 sınır (`--uncertainty`)
- [x] Cihaz düzeyinde (grup) konformal kapsama
- [x] Model registry ve yayımlama akışı (FR-15): model paketi, `model_versions` tablosu, `/models` uçları, kalite kapısı (KD-08)

### Faz 3b — Genelleme ve geçerlilik alanı

- [x] Yayımlanan modelin eğitim alanı dışında ölçülmesi: 27/127/156 qubitlik cihazlar, ECR/CZ kapıları, 10 qubite kadar devreler (`python -m app.ml.domain`, KD-15)
- [x] Platform koruması: alan dışı girdiyi etiketle, alan dışında GBM artığını kapat, büyük devrede cihaz düzeyi sınırı göster (KD-16)
- [ ] Hata seviyesi modelinin büyük devrelerde de beklenen hatayı izlemesi (karşılaştırmadaki ayırt edilebilirlik eşiği buna bağlı)
- [x] Az örnekle yeni cihaza uyarlama: yöntem, doğrulama kontrolü, registry komutu, API kaydı ve worker'da kullanım (KD-17)
- [x] Uyarlamanın Falcon/Eagle/Heron'da ölçümü (KD-17): Heron'da kazanç büyük, Eagle'da nötr
- [ ] Eğitim verisini genişletme: Heron (CZ), Eagle (ECR), 10 qubite kadar devreler
- [ ] Twin'i yanlış hata ailesine karşı genişletme

## Faz 4 — Platform

- [x] Tahmin ucu (FR-09, FR-10): kuyrukta `prediction` işi, iş oluşturulurken sabitlenen model sürümü (KD-10)
- [x] Rapor uçları; PDF/JSON dışa aktarma (FR-12, FR-17): `/simulations/{id}/report`, `report.pdf` (KD-11)
- [x] Cihaz karşılaştırması: bir devre, birden çok cihaz, modelin tahminine göre sıralama (KD-13)
- [x] Kullanıcı başına iş kotası ve hız sınırları (KD-14)
- [ ] Web arayüzü: yükleme, doğrulama, cihaz seçimi, sonuç, geçmiş (iskelet hazır: giriş, rol menüsü, API istemcisi, hesap — #18)
- [x] Kimlik doğrulama ve RBAC (SS-03): JWT, `user` / `model_manager` / `admin`, işlerin sahipliği (KD-12)
- [ ] **Öğrenme modu** (KD-06)
