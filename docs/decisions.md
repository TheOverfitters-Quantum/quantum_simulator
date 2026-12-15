# Kapsam ve Mimari Kararlar

Bu belge, Haziran–Ağustos 2026 proje belgelerinden (Proposal, Spesifikasyon, Analiz,
PKE-Plan, HLD) sonra alınan kapsam kararlarını kaydeder. Belgelerdeki FR/NFR/PR
maddeleri geçerliliğini korur; **çelişki olduğunda bu belge önceliklidir.**

Son güncelleme: 2026-12-15 (KD-17: büyük cihazlarda ölçüm sonuçları)

---

## KD-01 — Sabit 5-qubit sınırı kaldırıldı

**Karar:** Qubit sınırı, analiz için seçilen backend'in qubit sayısı ve coupling-map'i
ile belirlenir. Ayrıca simülasyon maliyeti için yapılandırılabilir bir tavan bulunur.

**Gerekçe:** Proje belirli bir fiziksel cihaza bağlı değil (KD-07); sabit beşli
sınırın teknik bir dayanağı kalmadı. Esnek qubit sayısı, belgelerde "ileride" denilen 20-qubit
genişlemesini (NFR-07) bugünden gerçek bir gereksinim yapar.

**Sonuç:** Devre, seçilen backend'e sığmıyorsa veya coupling-map üzerinde
eşlenemiyorsa açıklayıcı hatayla reddedilir. Sığıyor ama simülasyonu pahalıysa
reddedilmez; `simulation_risk` notu döner ve gürültülü simülasyon asenkron yürür.

## KD-02 — Kalibrasyon kaynağı: Qiskit fake backend'leri

**Karar:** Kalibrasyon verisi `qiskit_ibm_runtime.fake_provider` içindeki, emekli IBM
cihazlarından alınmış gerçek kalibrasyon anlık görüntülerinden gelir.

**Gerekçe:** Proje fiziksel bir cihazla çalışmıyor (KD-07). Fake backend verileri
uydurma değil, gerçek cihaz ölçümleridir; ~60+ farklı cihaz, cihazlar arası
genelleme testi için çeşitlilik sağlar.

**Sonuç:**
- Kalibrasyon **qubit ve kuplör bazında** saklanır (cihaz ortalaması yetmez).
- `calibrated_at`, backend'in kendi kalibrasyon tarihidir; kayıt anı değildir.
- Kalibrasyon verisi statik olduğundan "24 saat güncellik" kuralı (NFR-09) bu fazda
  anlamını yitirir; alan şemada kalır, ileride canlı kaynak için kullanılır.
- `source` alanı her zaman verinin kaynağını gösterir; fake backend verisi canlı
  cihaz verisiymiş gibi sunulmaz.

## KD-03 — Fizik yalnızca Qiskit'te

**Karar:** Gürültü modeli, simülasyon ve transpilation tamamen Qiskit / Qiskit Aer'e
bırakılır. Projede yeni bir fiziksel gürültü modeli yazılmaz. Braket eklenmez.

**Gerekçe:** Bu bir yapay zekâ / bilgisayar mühendisliği bitirme projesidir; katkı ML
ve sistem tarafındadır. Tek SDK bakım yükünü azaltır. OpenQASM 3.0 birincil giriş
formatı olduğu için giriş zaten SDK'dan bağımsızdır (Braket de OpenQASM 3 kabul eder).

**Sonuç:** Qiskit'e dokunan tüm kod tek bir pakette, `packages/quant_core`'dadır
(devre işleme SS-04, kalibrasyon SS-05, ileride simülasyon SS-06). API ve worker
kuantum kütüphanesini doğrudan import etmez, bu paketi kullanır; böylece eğitimde ve
tahminde özellikler aynı kodla hesaplanır. Başka bir SDK gerekirse yalnızca bu paket
değişir.

## KD-04 — Ground truth: kontrollü kalibrasyon sapmasıyla referans

**Karar:** Gerçek donanım çıktısı yerine "referans cihaz" çıktısı üretilir:

| | Kalibrasyon | Kullanan |
|---|---|---|
| **Baseline** | Backend'in **bildirdiği** kalibrasyon → `NoiseModel.from_backend` | Belgelerdeki Qiskit Aer baseline |
| **Referans** | Aynı kalibrasyonun **gizli, rastgele kaydırılmış** hâli + **asimetrik readout** | ML'in tahmin etmeye çalıştığı "gerçek cihaz" |

ML modeli yalnızca bildirilen kalibrasyonu ve devre yapısını görür; referansın
gizli sapmalarını görmez.

Referansı baseline'dan ayıran iki şey (uygulama: `quant_core/simulation.py`):

1. **Kalibrasyon sapması** (`DriftSpec`, varsayılanlar): qubitlerin %30'unda readout
   hatası ×0.5–3, %20'sinde tek-qubit kapı hatası ×0.7–3, kuplörlerin %30'unda
   iki-qubit kapı hatası ×0.7–3 (iki yön aynı çarpan), qubitlerin %30'unda T1/T2
   ×0.5–1 (T2 ≤ 2·T1 korunur). Çarpanlar log-uniform; hatalar 0.5'te kırpılır.
2. **Asimetrik readout:** baseline readout hatasını simetrik varsayar; referans fake
   backend'in ayrı ayrı bildirdiği `prob_meas1_prep0` / `prob_meas0_prep1`
   değerlerini kullanır (gerçek cihazlarda 1→0 hatası genelde daha büyüktür).

3. **Kalıcı sistematik hatalar** (`SystematicSpec`, 2026-12-07 eklendi): her
   iki-qubit kapıdan sonra koherent aşırı dönme `RZX(θ)`,
   `θ = min(0.5, 2·√(bildirilen CX hatası)·h)`; kapı sırasında komşu qubitlere ZZ
   crosstalk `RZZ(φ)` (komşu devrede değilse kapı qubitinde `RZ(φ)`),
   `φ = min(0.3, 0.015 / max(|Δf|, 0.02 GHz)·h)`. `h` cihaz başına gizli, log-normal
   (σ=0.3) bir çarpandır; drift'ten bağımsızdır, aynı cihazın her gününde aynıdır.
   Hatalar standart kapılar olarak transpile edilmiş devreye eklenir; Aer bunları
   gürültüsüz uygular. Baseline bunları içermez; modelin bildirilen kalibrasyon
   (CX hatası, frekanslar) ve devre yapısından öğrenebileceği asıl sinyal budur.
   Büyüklükler sentetik dünyanın bir parametresidir; Faz 3'te duyarlılık analizi
   yapılacak.

Seed'ler (drift, baseline örnekleme, referans örnekleme) `(seed, devre, cihaz, drift)`
üzerinden sha256 ile türetilir; aynı yapılandırma → aynı veri seti.

**Ölçülen etki (fake_manila, ≤4 qubit, 4096 shot):** aynı modelin iki farklı seed'le
koşulması arasında ortalama TVD ≈ 0.015 (atış gürültüsü tabanı); baseline ile referans
arasında ≈ 0.04. Sinyal tabanın ~2.5 katı; ML hedefi gürültülü olduğu için Faz 3'te
shot sayısının artırılması veya referansın kesin (density matrix) hesaplanması
değerlendirilecek.

**Gerekçe:** Gerçek cihazlarda bildirilen kalibrasyon ile cihazın o anki davranışı
arasında fark vardır; ML'in öğreneceği şey bu farktır (sim-to-real / domain
randomization). Fizik yazmadan, yalnızca Qiskit parametreleriyle üretilir. Baseline
ile referans farklı olduğu için "baseline'a göre %10 iyileşme" kriteri anlamlı kalır.

**Sonuç:**
- Referans her yerde **"sentetik referans"** olarak etiketlenir; "gerçek donanım
  sonucu" olarak sunulmaz (Spesifikasyon 3.5, dürüst raporlama).
- Sapma parametreleri ve seed'ler sürümlenir (NFR-10 tekrar üretilebilirlik).

## KD-05 — ML problem formülasyonu

**Karar:** Model, 2^n boyutlu dağılımı doğrudan değil, **baseline dağılımına
uygulanacak düzeltmeyi** ve skaler hata metriklerini tahmin eder. Karşılaştırılacak
modeller:

1. Özellik tabanlı GBM (XGBoost / LightGBM) — ana baseline model
2. Devre DAG'ı üzerinde GNN — temsil öğrenme katkısı

**Değerlendirme:** Grup bazlı bölme (aynı devre ailesi ve aynı cihaz aynı split'te),
görülmemiş cihazlarda genelleme (leave-device-out), ablation, devre ailesi bazında
hata analizi. Güvenilirlik skoru (FR-10) ensemble veya conformal prediction ile
belirsizlikten türetilir.

**Gerekçe:** Değişken qubit sayısında yoğun dağılım tahmini ölçeklenmez; düzeltme
formülasyonu her n için aynı modelle çalışır.

### Sonuçlar (2026-12-07, Faz 3)

**1. deneme — yalnızca drift + asimetrik readout** (5 cihaz, 570 run): GBM yeni
cihazda analitik readout düzeltmesini geçemedi (0.0245 → 0.0240). Sebep: drift
bağımsız rastgele, öğrenilecek kalıcı sinyal yok. Bu yüzden referansa kalıcı
sistematik hatalar eklendi (KD-04, 3. kaynak).

**2. deneme — sistematik hatalarla** (18 cihaz: 5 ve 7 qubitlik fake backend'ler,
57 devre, cihaz başına 2 drift, 4096 shot, 2052 run, 6 fold). Referansa ortalama
TVD; gürültü tabanı 0.0125.

| Split | baseline | readout_fix | GBM | GBM, readout_fix'e göre |
|---|---|---|---|---|
| device (yeni cihaz) — **ana sonuç** | 0.0960 | 0.0914 | 0.0645 | −%29 |
| drift (bilinen cihaz, yeni gün) | 0.0960 | 0.0914 | 0.0589 | −%36 |
| circuit (yeni devre) | 0.0960 | 0.0914 | 0.0753 | −%18 |

Hata seviyesi (ideal→gerçek TVD) tahmininde MAE: baseline 0.077, GBM 0.033 (device).

* Analitik readout düzeltmesi zorunlu karşılaştırma noktası olarak kalır; ML'in
  katkısı ona göre raporlanır.
* En zayıf genelleme yeni devrede (özellikle HEA, Clifford, mirror): run düzeyindeki
  özet özellikler, koherent hatanın devrenin hangi kısmında nasıl biriktiğini
  yakalayamıyor. **GNN'in gerekçesi budur.**
* Basis devrelerinde GBM readout_fix'ten biraz kötü; düzeltilmesi gereken bir zayıflık.

**3. deneme — GNN, MLP, hibrit ve bilinebilir tavan** (18 cihaz, 201 devre — aile ×
qubit sayısı başına 8 örnek —, cihaz başına 2 drift, 7236 run, leave-device-out 6 fold).

| Yöntem | TVD | readout_fix'e göre | Açığın kapanan kısmı* |
|---|---|---|---|
| baseline (Qiskit Aer) | 0.1075 | — | %0 |
| readout_fix (analitik) | 0.1034 | — | %4 |
| MLP (özet özellikler) | 0.0785 | −%24 | %31 |
| GNN (devre DAG'ı) | 0.0759 | −%27 | %33 |
| GNN + GBM önseli (hibrit) | 0.0751 | −%27 | %34 |
| **GBM** | **0.0741** | **−%28** | **%35** |
| kâhin (model değil) | 0.0365 | −%65 | %75 |
| shot gürültüsü tabanı | 0.0123 | | %100 |

\* (baseline − yöntem) / (baseline − taban)

* **GNN − MLP = devre yapısının katkısı:** 0.0785 → 0.0759 (−%3). Kazanç yapının
  belirleyici olduğu ailelerde: Clifford (0.1152 → 0.1081, GBM'den de iyi) ve mirror.
  HEA'da GNN zayıf.
* **GBM hâlâ en iyi tek model**, elle tasarlanmış koherent hata özellikleri sayesinde.
  Hibrit (GNN, GBM'in kaçırdığını öğrenir) GBM'i geçmiyor.
* **Öğrenme eğrisi düz:** eğitim devresi 50 → 201 olunca GNN 0.0745 → 0.0707 (3 cihazlık
  tek bölme). Aynı ailelerden daha çok devre büyük kazanç getirmiyor.
* **Kâhin ile en iyi model arasında 2 kat fark var.** Kâhin, referansı üreten sürecin
  formunu bilir, gizli çarpanları ve drift'i bilmez. Yani açığın büyük kısmı
  gözlenebilir bilgiyle *kapatılabilir* ama modeller onu öğrenemiyor: koherent
  hatanın girişim yoluyla çıktıyı nasıl değiştirdiğini öğrenmek, kısmen devreyi
  simüle etmeyi öğrenmek demek.
* Hata seviyesi (ideal→gerçek TVD) tahmini, GBM: MAE 0.036 (baseline 0.088).

**4. deneme — öğrenilmiş gürültü modeli (simülasyon döngüde)** (aynı veri ve fold'lar).
Model dağılımı değil, hata parametrelerini tahmin eder: kuplör başına CX aşırı dönmesi
θ ve komşu çift başına ZZ fazı φ, bildirilen kalibrasyondan log-doğrusal olarak.
Dağılımı Qiskit Aer örneklemesiz (density matrix) hesaplar; ağırlıklar eğitim
cihazlarında simülasyon ile referans arasındaki TVD en aza indirilerek bulunur
(Powell, fold başına ~250 simülasyon turu, ~3 dk).

| Yöntem | TVD | readout_fix'e göre | Açığın kapanan kısmı |
|---|---|---|---|
| GBM (önceki en iyi) | 0.0741 | −%28 | %35 |
| **öğrenilmiş gürültü modeli** | **0.0371** | **−%64** | **%74** |
| kâhin | 0.0365 | −%65 | %75 |

* Model, gizli çarpanları ve drift'i bilmeden **kâhinin seviyesine ulaştı**; bütün
  ailelerde kâhinle aynı.
* **Öğrenilen yasa:** 6 fold'da θ'nın CX hatasına göre üssü 0.46–0.54 (gerçeği 0.5);
  φ'nin 1/|Δf|'ye göre üssü 0.62–0.64 (gerçeği 1.0 — `zz_max` kırpması ve en küçük
  frekans farkı sınırı eğimi düşürüyor). Model, referansı üreten yasanın biçimini
  veriden çıkardı.
* **Önemli sınırlama:** hata ailesi (CX'ten sonra RZX, komşuya RZZ) referansı üreten
  süreçle aynı biçimde seçildi; yani model iyi tanımlanmış. Gerçek dünyada aile
  bilinmez. Sonuç "ML her şeyi çözdü" değil, "doğru varsayılan ailede parametreler
  bildirilen kalibrasyondan öğrenilebiliyor" demektir. Sıradaki deney: referans farklı
  bir yasayla (ör. farklı eksenli koherent hata, ekstra depolarizasyon) üretildiğinde
  twin ne kadar bozuluyor ve GBM/GNN artık düzeltmesi bunu telafi ediyor mu (→ 5. deneme).

**5. deneme — yanlış tanımlanmış hata ailesi** (18 cihaz, 201 devre, 7236 run,
leave-device-out 3 fold). Referans dört farklı yasayla üretildi
(`python -m app.dataset --scenario …`); twin'in varsaydığı aile her senaryoda aynı
kaldı (CX'ten sonra RZX, en yakın komşuya RZZ):

| Senaryo | Referanstaki kalıcı hata | Twin'in varsayımıyla farkı |
|---|---|---|
| `specified` | RZX + en yakın komşuya RZZ | yok (kontrol) |
| `axis` | CX'ten sonra hedefte RX | koherent hatanın ekseni yanlış |
| `incoherent` | koherent dönme yok; CX'ten sonra 2-qubit depolarizasyon | hatanın doğası yanlış |
| `nonlocal` | ZZ iki adım ötedeki qubitlere de ulaşıyor | etkileşim menzili eksik |

`twin_gbm` / `twin_gnn`: twin'in tahmini başlangıç noktası (önsel) alınır, GBM/GNN
yalnızca twin ile referans arasındaki artığı öğrenir.

Ortalama TVD (parantez içinde açığın kapanan kısmı):

| Yöntem | specified | axis | incoherent | nonlocal |
|---|---|---|---|---|
| baseline | 0.1075 | 0.1106 | 0.1029 | 0.1464 |
| GBM | 0.0745 (%35) | 0.0737 (%38) | 0.0507 (%58) | 0.0976 (%37) |
| twin | **0.0375** (%74) | 0.0754 (%36) | 0.0607 (%47) | 0.0856 (%46) |
| twin_gbm | 0.0384 (%73) | **0.0621** (%49) | **0.0340** (%76) | **0.0789** (%50) |
| twin_gnn | 0.0404 (%71) | 0.0656 (%46) | 0.0364 (%74) | 0.0802 (%50) |
| kâhin | 0.0365 (%75) | 0.0363 (%76) | 0.0272 (%84) | 0.0402 (%79) |

* **Twin yanlış ailede belirgin bozuluyor:** `axis` ve `incoherent`'te tek başına
  GBM'in gerisine düşüyor; `nonlocal`'de varsayım kısmen doğru olduğu için hâlâ GBM'den
  iyi.
* **Artık düzeltmesi (`twin_gbm`) üç yanlış senaryonun üçünde de en iyi yöntem**;
  doğru ailede twin'den yalnızca 0.0009 geride. Yani kusurlu fizik önseli + veriyle
  düzeltme, hem twin'den hem saf GBM'den daha sağlam. Varsayılan yöntem olarak
  `twin_gbm` öneriliyor. GNN artığı GBM'i geçmedi.
* **Kâhinle fark yanlış ailede açılıyor:** `incoherent`'te açığın çoğu kapanıyor
  (kâhinin %91'i), ama `axis` (%65) ve `nonlocal` (%63) senaryolarında büyük bir kısım
  kalıyor. Yanlış biçimin bıraktığı hata devre özelliklerinden tam öğrenilemiyor.
* **Öğrenilen yasa yanlışlığı ele veriyor:**
  * `incoherent`'te θ'nın sabit terimi −39…−56'ya gitti, yani twin koherent dönmeyi
    kendiliğinden kapattı (gerçekte yok).
  * `axis`'te θ yasası fold'dan fold'a tutarsız (CX hatası üssü 0.37–1.28, T1 üssü
    −2.2…+0.6).
  * `nonlocal`'de φ'nin 1/|Δf| üssü 0.62'den 0.34'e düştü: uzak çiftlerin etkisi
    zayıf bir ortalamayla emiliyor.
  * Twin'in eğitim TVD'si doğru ailede kâhinle aynı (0.036), yanlış ailelerde
    0.06–0.08.
* **Pratik teşhis (gerçek veriyle de uygulanabilir):** doğrulama kümesinde
  `twin_gbm` twin'i belirgin şekilde geçiyorsa veya öğrenilen ağırlıklar fold'lar
  arasında kararsızsa, varsayılan aile eksik demektir.

**6. deneme — tahmin başına belirsizlik ve güvenilirlik skoru (FR-10)** (5. denemenin
veri setleri, leave-device-out 3 fold, `--uncertainty twin_gbm`). Her tahmin için iki
sayı üretilir:

* **beklenen hata:** E[TVD(tahmin, gerçek)];
* **%90 üst sınır:** run'ların ~%90'ında gerçek hatanın aşmaması beklenen değer.

Eğitim:

* Hata modeli (gamma kayıplı GBM), eğitim cihazlarında **cihaz-dışı (out-of-fold)**
  hatalarla eğitilir; yani hataları hiç görmediği bir cihazdaki gibi öğrenir.
* Girdiler: run özellikleri ve "anlaşmazlık" özellikleri (tahminin twin'den ve
  analitik düzeltmeden ne kadar uzaklaştığı, shot gürültüsü tabanı, entropi).
* Üst sınır split-konformal yöntemle kalibre edilir.
* Kullanıcıya gösterilecek 0–1 güvenilirlik skoru = taban / beklenen hata.

| | specified | axis | incoherent | nonlocal |
|---|---|---|---|---|
| gerçek ortalama hata (twin_gbm) | 0.0384 | 0.0620 | 0.0340 | 0.0790 |
| beklenen hata ortalaması | 0.0337 | 0.0597 | 0.0308 | 0.0745 |
| sıralama (Spearman), öğrenilen skor | **0.77** | **0.86** | **0.74** | **0.85** |
| sıralama, en iyi basit skor | 0.70 | 0.81 | 0.69 | 0.82 |
| en güvenilir %50'nin ortalama hatası | 0.0197 | 0.0222 | 0.0183 | 0.0276 |
| aynısı, gerçek hataya göre ideal seçim | 0.0140 | 0.0165 | 0.0134 | 0.0201 |
| **run düzeyi %90 sınır:** kapsama (tüm run'lar) | %88.8 | %90.6 | %89.2 | %89.7 |
| — en kötü cihaz / hedefi tutan cihaz payı | %64 / %61 | %62 / %78 | %62 / %67 | %67 / %72 |
| — ortalama genişlik | 0.075 | 0.136 | 0.065 | 0.167 |
| **cihaz düzeyi sınır:** kapsama (tüm run'lar) | %97.9 | %98.8 | %97.6 | %98.0 |
| — en kötü cihaz / hedefi tutan cihaz payı | %89 / %100 | %94 / %100 | %92 / %100 | %89 / %100 |
| — ortalama genişlik | 0.167 | 0.301 | 0.136 | 0.359 |

Basit skorlar: shot gürültüsü tabanı, tahminin gürültü seviyesi (ideal→tahmin TVD)
ve twin ile twin_gbm arasındaki fark. Tabloda her senaryonun en iyisi verildi.

* **Skor hataları doğru sıralıyor**, her senaryoda her basit skordan iyi.
  Güvenilir bulunan yarının hatası, tümünün ortalamasının 1/2–1/3'ü; ideal seçime
  yakın. Kullanıcı "bu tahmine güvenebilir miyim" sorusuna anlamlı bir cevap alıyor.
* **Yanlış ailede de çalışıyor:** beklenen hata, senaryonun gerçek zorluğunu izliyor
  (0.031 → 0.075). Anlaşmazlık özelliği en çok axis ve nonlocal'de işe yarıyor;
  bunlar twin'in en çok yanıldığı senaryolar.
* **Run düzeyi %90 sınır, run'ların tamamında hedefi tutturuyor** (%89–91),
  yanlış ailede bile. Ama bu garanti run'lar üzerinden bir ortalama: bazı cihazlarda
  kapsama %62–67'ye düşüyor (fake_santiago her senaryoda en düşük). Bildirilen
  kalibrasyondan görünmeyen, cihaza özgü sapma, sınırı o cihazda aşıyor.
* **Cihaz düzeyi sınır** her kalibrasyon cihazının kendi %90 eşiğini hesaplar ve
  cihazlar arasındaki dağılımından üst bir değer seçer (β = 0.1; 12 kalibrasyon
  cihazıyla bu, en kötü cihazın eşiği demektir).
  * Bütün senaryolarda **her cihaz hedefi tutuyor**, en kötü cihaz %89–94.
  * Bedeli: sınır 2.1–2.2 kat genişliyor ve tüm run'larda kapsama %98'e çıkıyor
    (temkinli).
* **Hangisi ne zaman:**
  * "Ortalamada %90" yeterliyse, ör. çok cihazlı toplu analizde, run düzeyi sınır.
  * Tek bir cihaz için söz veriliyorsa, ör. kullanıcıya "bu cihazda hatan en fazla
    şu olur" deniyorsa, cihaz düzeyi sınır. Arayüzde bu gösterilmeli.
  * Daha çok kalibrasyon cihazı olunca cihaz düzeyi sınır da daralır.
* Aynı deney iki kez çalıştırıldığında Spearman ve kapsama değerleri ±0.01 içinde
  değişti; tablo ikinci çalıştırmadır.

**7. deneme — duyarlılık analizi** (doğru aile, 18 cihaz, leave-device-out 3 fold).
İki ayar değiştirildi:

* **sistematik hata büyüklüğü:** `--systematic-scale`; CX aşırı dönmesi ve ZZ
  birlikte ölçeklenir, `overrotation_max` / `zz_max` sınırları korunur;
* **cihaza özgü gizli farklılık:** `--persistent-sigma`; bildirilen kalibrasyondan
  görünmeyen kısım.

×1 / σ = 0.3, 5. denemenin `specified` çalıştırmasıdır.

| Ayar | baseline | readout_fix | GBM | twin | twin_gbm | kâhin |
|---|---|---|---|---|---|---|
| ölçek ×0 (sistematik yok) | 0.0399 | 0.0287 | 0.0292 | **0.0241** | 0.0259 | 0.0244 |
| ölçek ×0.5 | 0.0644 | 0.0580 | 0.0481 | **0.0284** | 0.0289 | 0.0283 |
| ölçek ×1 | 0.1075 | 0.1034 | 0.0745 | **0.0375** | 0.0384 | 0.0365 |
| ölçek ×2 | 0.1690 | 0.1660 | 0.1077 | **0.0505** | 0.0513 | 0.0454 |
| σ = 0 | 0.1017 | 0.0975 | 0.0698 | **0.0250** | 0.0252 | 0.0232 |
| σ = 0.3 | 0.1075 | 0.1034 | 0.0745 | **0.0375** | 0.0384 | 0.0365 |
| σ = 0.6 | 0.1212 | 0.1173 | 0.0864 | **0.0596** | 0.0609 | 0.0588 |

Açığın kapanan kısmı:

| Ayar | GBM | twin | kâhin |
|---|---|---|---|
| ×0 | %38 | %56 | %55 |
| ×0.5 | %31 | %69 | %69 |
| ×1 | %35 | %74 | %75 |
| ×2 | %39 | %76 | %79 |
| σ = 0 | %36 | %86 | %88 |
| σ = 0.6 | %32 | %57 | %57 |

* **Twin, bütün ayarlarda kâhini izliyor; GBM ise %31–39'da sabit kalıyor.** Mutlak
  TVD farkı hata büyüdükçe artıyor: ×0.5'te 0.020, ×1'de 0.037, ×2'de 0.057. Fizik
  biçimini bilmenin değeri, hata büyüdükçe büyüyor.
* **Sistematik hata yokken (×0) twin uydurma yapmıyor:**
  * θ'nın sabit terimi −40'a, φ'ninki iki fold'da −42'ye gitti; yani koherent
    terimleri kapattı.
  * Twin yine de readout_fix'ten iyi (0.024'e karşı 0.029), çünkü baseline'ın sonlu
    shot gürültüsünü taşımıyor: dağılımı kesin hesaplıyor. Bu, kâhinle aynı seviye.
  * GBM ve twin_gbm burada öğrenecek bir şey bulamayıp hafifçe gürültü ekliyor
    (GBM 0.0292, readout_fix 0.0287).
* **Büyük hatada (×2) sınırlar devreye giriyor:** gizli yasa `min(sınır, …)`
  biçiminde. Log-doğrusal twin, eğimleri düşürerek uyum sağlıyor (θ'nın hata üssü
  0.5 → 0.19–0.27, φ'nin 1.0 → 0.28–0.34). Kâhinle arayı biraz açıyor (%76'ya karşı
  %79). İyileştirme adayı: twin'e doygunluk (sınır) parametresi eklemek.
* **Cihaza özgü gizli farklılık, bilinebilecek olanı belirliyor:**
  * σ = 0'da twin kâhine çok yakın (%86'ya karşı %88); kalan tek bilinemez şey
    günlük drift.
  * σ = 0.6'da hem twin hem kâhin %57'ye iniyor. Bildirilen kalibrasyonda olmayan
    bilgi hiçbir yöntemle geri kazanılamıyor.
  * Twin–kâhin farkı her σ'da ≤ 0.002; yani kayıp yöntemden değil, verideki
    bilgiden geliyor.
* **twin_gbm doğru ailede twin'le aynı seviyede** (en fazla 0.002 geride). 5.
  denemedeki varsayılan yöntem önerisi (twin_gbm) bu ayarlarda da güvenli.

**8. deneme — twin'e öğrenilen doygunluk (olumsuz sonuç).** 7. denemede ×2 ölçekte
twin kâhinin gerisinde kaldı (0.0505'e karşı 0.0454). Gizli yasa üst sınırlarla
kırpıldığı halde twin'in yasası log-doğrusal olduğu için bu bekleniyordu.

* **Eklenen:** her yasaya genel bir yumuşak sınır, `θ = sınır · tanh(ham / sınır)`
  (`--twin-saturation`). Bu, referanstaki `min` biçiminin kopyası değil.
* **Eğitim aşamalı yapıldı:** önce ağırlıklar, sonra yalnızca sınırlar, en son hepsi.
  Bunun nedeni: 12 parametre tek seferde eğitilince Powell bütçesi sınırlara sıra
  gelmeden bitiyordu.

| Ayar | twin | doygunluklu twin | twin_gbm | doygunluklu twin_gbm | kâhin |
|---|---|---|---|---|---|
| ×0.5 | 0.0284 | 0.0282 | 0.0289 | 0.0286 | 0.0283 |
| ×1 | 0.0375 | 0.0375 | 0.0384 | 0.0382 | 0.0365 |
| ×2 | 0.0505 | 0.0505 | 0.0513 | 0.0516 | 0.0454 |
| σ = 0.6 | 0.0596 | 0.0601 | 0.0609 | 0.0606 | 0.0588 |
| axis | 0.0754 | 0.0752 | 0.0621 | 0.0618 | 0.0363 |

* **Fark yok:** bütün değişimler ≤ 0.0005, yani fold ve çalıştırma gürültüsü
  içinde.
* **Sınırlar başlangıç değerlerinden hiç ayrılmadı** (θ için 1.0, φ için 0.5).
  Yalnızca sınırları ayarlayan aşama eğitim hatasını hiç düşürmedi.
* **Yorum:** Eğim zaten düşürülmüş durumdayken (θ hata üssü ~0.25) sınırı tek başına
  indirmek hatayı artırıyor. Eğimi ve sınırı birlikte değiştirmek ise türevsiz
  arama için zor bir yön; 100 değerlendirmelik ortak ince ayar onu bulamıyor.
  ×2'deki fark gerçek ama küçük (açığın %3'ü) ve yalnızca uç ayarda.
* **Karar:** doygunluk varsayılan değil, seçenek olarak kalıyor. Gerçek veride
  büyük hatalar görülürse yeniden denenmeli; o zaman türevli optimizasyon (ör.
  diferansiyellenebilir simülasyon) daha uygun olur.

**9. deneme — ablation** (`python -m app.ml.ablation`; 18 cihaz, leave-device-out
3 fold; `specified` ve `axis` veri setleri).

*Twin yasası* (ortalama TVD):

| Özellik kümesi | θ'yı belirleyen | φ'yi belirleyen | specified | axis |
|---|---|---|---|---|
| `const` | yalnızca sabit | yalnızca sabit | 0.0481 | 0.0782 |
| `minimal` | sabit + CX hatası | sabit + 1/frekans farkı | **0.0367** | **0.0748** |
| `full` (varsayılan) | + süre, T1, T2, frekans farkı | + T1, T2 | 0.0375 | 0.0754 |
| kâhin (karşılaştırma) | | | 0.0365 | 0.0363 |

* **Kalibrasyona bağlılık şart:** sabit yasa (her kuplöre aynı θ) doğru ailede
  0.048'e çıkıyor. Kazancın büyük kısmı, hatanın kuplörden kuplöre bildirilen
  kalibrasyonla değişmesinden geliyor.
* **Asgari yasa tam yasadan biraz iyi** (−0.0008 ve −0.0006) ve doğru ailede kâhinle
  aynı (0.0367'ye karşı 0.0365). Ek özellikler gürültü katıyor, Powell'ın işini de
  zorlaştırıyor.
* **Uyarı:** sentetik referansta θ yalnızca CX hatasına, φ yalnızca frekans farkına
  bağlı; asgari kümenin avantajı kısmen bundan geliyor. Bu bağımlılıklar fiziksel
  olarak beklenenler, ama gerçek bir cihazda başka etkenler de olabilir. Varsayılan
  `full` kalıyor; `minimal` daha yorumlanabilir bir seçenek olarak duruyor.

*Düzeltme özellikleri:* her seferinde bir grup çıkarılıyor; Δ = TVD artışı.
Pozitif Δ, grubun işe yaradığı anlamına geliyor.

| Grup | GBM, specified | GBM, axis | twin_gbm, specified | twin_gbm, axis |
|---|---|---|---|---|
| (hepsi, TVD) | 0.0742 | 0.0736 | 0.0385 | 0.0620 |
| çıktı olasılıkları | **+0.0139** | **+0.0166** | −0.0003 | **+0.0094** |
| devre yapısı | +0.0019 | +0.0016 | +0.0000 | +0.0007 |
| koherent vekiller | +0.0017 | +0.0013 | −0.0001 | +0.0002 |
| önsel özeti | +0.0003 | +0.0008 | −0.0000 | −0.0000 |
| readout kalibrasyonu | +0.0004 | −0.0005 | +0.0001 | −0.0002 |
| kapı kalibrasyonu | +0.0002 | −0.0007 | −0.0006 | −0.0006 |
| çıktı-qubit kalibrasyonu | −0.0003 | −0.0007 | −0.0001 | −0.0005 |

* **En önemli bilgi, her bitstring'in mevcut olasılıkları.** Bunlar olmadan GBM
  düzeltme yapamıyor; twin_gbm de yanlış ailede twin'in hatasını düzeltemiyor.
* **Devre yapısı ve koherent vekiller** tek başına GBM'e anlamlı katkı veriyor.
  twin_gbm'de katkıları sıfıra yakın, çünkü bu bilgiyi zaten twin taşıyor.
* **Doğru ailede twin_gbm'in artığı için hiçbir grup önemli değil:** öğrenilecek
  artık yok; 5. denemedeki "twin_gbm doğru ailede twin kadar iyi" sonucuyla tutarlı.
* **Kalibrasyon özetleri (kapı, readout, çıktı-qubit) yeni cihaza katkı vermiyor;
  çıkarılınca hata biraz düşüyor** (≤ 0.0007). Leave-device-out bölmede model bu
  özelliklerle eğitim cihazlarını ezberlemeye yatkın. Kalibrasyon bilgisi zaten
  twin ve analitik readout düzeltmesi üzerinden giriyor.
* **Gürültü düzeyi:** ~0.0005'in altındaki farklar fold gürültüsü içinde. Daha
  sade bir özellik kümesinin getireceği kazanç bu düzeyde olduğu için özellik
  kümesi değiştirilmedi.

## KD-06 — Öğrenme modu (son faz)

**Karar:** Platforma son fazda bir öğrenme modu eklenir: 6–8 kısa ders, her biri
tek kavram (süperpozisyon, Bell, GHZ, ölçüm hatası, derinlik ve gürültü, topoloji);
düzenlenebilir QASM editörü; ideal / gürültülü / dijital ikiz tahmini yan yana;
gürültü oyun alanı (hata oranlarını kaydırıcıyla değiştirme); küçük görevler.

**Gerekçe:** Belgelerdeki ikincil kullanıcı grubu (öğrenciler, yeni başlayanlar) ve
"raporlar metriklerin anlamını açıklamalı" kısıtı (Spesifikasyon 3.3). Benchmark
havuzu ve karşılaştırma ekranı zaten yapılacağı için ek maliyeti düşüktür.

**Sınır:** Öğrenme modu ML çekirdeğinin vitrinidir, yerine geçmez. Faz 1–3
tamamlanmadan başlanmaz.

---


## KD-07 — Fiziksel cihaz kapsam dışı; QuanT adı kaldırıldı

**Karar:** Proje QuanT kuantum bilgisayarı ya da başka bir fiziksel cihazla
çalışmaz: cihaz adaptörü, donanımda çalıştırma (run gönderimi) ve donanım ağına
dair kurallar kapsamdan çıkarıldı. "QuanT" adı projeden kaldırıldı; yeni ad sonra
belirlenecek, o zamana kadar çalışma adı **"Kuantum Simülatör Platformu"**.

**Sonuç:** Tüm kalibrasyon Qiskit fake backend'lerinden (KD-02), tüm "gerçek cihaz"
çıktıları sentetik referanstan (KD-04) gelir. Python paketi (`quant_core`) ad
belirlenince yeniden adlandırılacak.

## KD-08 — Model registry: paket, kayıt ve yayımlama akışı (FR-15)

**Karar:** Yayımlanan model **`twin_gbm` + belirsizlik modeli**dir (KD-05 5. ve 6.
denemeler). Tek bir paket olarak saklanır ve API'deki registry'de sürümlenir.

* **Paket** (`python -m app.ml.registry train`): şu iki dosyadan oluşur:
  * `model.pkl`: twin, GBM artığı ve belirsizlik modeli; eğitim verisi içermez;
  * `metadata.json`: veri seti dosyalarının sha256'ları ve yapılandırması, model
    ayarları, öğrenilen twin yasası, kütüphane sürümleri, git commit, CV metrikleri,
    `model.pkl`'nin sha256'sı.
* **Yeni devre için tahmin:** paket, veri seti üreticisiyle aynı yolu izler:
  ayrıştırma → transpile → baseline (eğitimdeki shot sayısıyla) → twin → GBM
  artığı → belirsizlik. QASM 2 ve 3 kabul edilir; eğitimde olmayan cihazlar da
  desteklenir.
* **Kayıt** (`model_versions` tablosu, `/models` uçları):
  * Paket taslak olarak kaydedilir; sürüm numarası, aynı ad içinde bir artar.
  * Durumlar: taslak → yayımlanmış → arşivlenmiş.
  * Bir ad için tek yayımlanmış sürüm olabilir; bu kural veritabanında kısmi tekil
    indeksle de korunur. Yeni sürüm yayımlanınca eskisi arşivlenir; arşivdekini
    yeniden yayımlamak geri dönüştür.
* **Kalite kapısı** (`force` ile aşılabilir):
  * çapraz doğrulama metriği (`cv_tvd`) olmayan sürüm yayımlanmaz;
  * yayımlanmış sürümle aynı veri setinde değerlendirilmiş ve ondan kötü olan
    sürüm yayımlanmaz.
  * Farklı veri setlerinin metrikleri karşılaştırılmaz, çünkü anlamsız olur.

**Güvenlik:** `model.pkl` bir pickle dosyası; yüklemek kod çalıştırır. Bu yüzden
yüklemeden önce sha256, hem metadata'ya hem registry kaydına karşı doğrulanır.
Yalnızca bu sistemin ürettiği paketler yüklenir. Registry'ye yazmak `model_manager`
rolü ister (KD-12).

**Ertelenen:**
* paketlerin nesne deposunda (MinIO/S3, SS-11) saklanması; şimdilik yerel klasör ve
  `file://` URI;
* API'de tahmin ucu (Faz 4, FR-09/10);
* `/readiness`'in yayımlanmış modeli kontrol etmesi.

## KD-09 — Simülasyon işleri: kuyruk, kira ve nesne deposu (SS-10, SS-11)

**Karar:** Simülasyonlar API'de değil worker'da, iş kuyruğu üzerinden çalışır.

* **Doğruluk kaynağı:** Bir işin durumu PostgreSQL'deki `simulation_jobs` satırıdır.
  Redis yalnızca iş kimliğini taşır. Durumlar: queued → running → succeeded / failed.
* **En az bir kez teslim, bir kez çalıştırma:** Bir kimlik kuyruğa iki kez girebilir
  (yeniden deneme, reaper). Worker işi koşullu bir güncellemeyle sahiplenir
  (`queued` → `running`); ikinci teslimat hiçbir şey çalıştırmaz.
* **Kira ve heartbeat:** Sahiplenilen işin bir kira süresi var (60 sn). Worker bunu
  arka plandaki bir iş parçacığıyla 15 sn'de bir yeniler.
* **Reaper** (her worker'da, 30 sn'de bir):
  * Kirası dolmuş iş (worker ölmüş) kuyruğa geri döner; `max_attempts` (3) dolduysa
    `LEASE_EXPIRED` ile başarısız olur.
  * Kuyruğa hiç giremeyen iş (API kaydetti ama Redis'e yazamadı) yeniden kuyruğa
    konur. Bu yüzden Redis kısa süre çökse bile API isteği reddetmez.
  * Kirasını kaybetmiş bir worker geri dönerse sonucu kaydedemez.
* **Hatalar:**
  * Girdiden kaynaklanan hata hemen ve kodlu olarak başarısız olur: geçersiz devre,
    bilinmeyen cihaz, belleğe sığmayan simülasyon (`SIMULATION_TOO_LARGE`).
  * Diğer hatalar `max_attempts`'e kadar yeniden denenir.
* **Sonuçlar:** Dağılımlar nesne deposuna yazılır (`simulations/<iş>/<tür>.json.gz`,
  kanonik gzip JSON). Satırda yalnızca anahtar ve sha256 tutulur; API sonucu
  okurken hash'i doğrular.
* **Depo:** `quant_core.storage`, iki arka uç sağlar: MinIO/S3 ve yerel klasör (tek
  makine ve testler için). Aynı arayüzü API ve worker kullanır. İleride model
  paketleri de buraya taşınabilir (KD-08).
* **Tekrar üretilebilirlik:** Seed verilmezse oturumdan türetilir. Baseline,
  oturumun transpiler ayarlarıyla yeniden transpile edilir ve fiziksel eşlemenin
  oturumdakiyle aynı olduğu kaydedilir (`layout_matches_session`). Aynı istek bayt
  bayt aynı sonucu verir.
* **Şema:** Tablo API'nin migration'larında tanımlı. Worker tabloları veritabanından
  okur (reflection), şemayı tekrar tanımlamaz. Worker testleri veritabanını API'nin
  migration'larıyla kurar; böylece iki servis arasındaki sözleşme de test edilir.

**Uçtan uca deneme:** Yerelde ayrı süreçler olarak API, worker, sahte Redis
(fakeredis TCP) ve SQLite çalıştırıldı.
* 4 qubitlik GHZ devresi fake_kolkata'da 1,6 sn'de tamamlandı; TVD(baseline, ideal)
  = 0.054.
* 16 qubitlik GHZ, 20k shot ve fake_sherbrooke ile denendi. İşi alan worker
  `kill -9` ile öldürüldü. Kira dolunca ikinci worker işi aldı ve 2. denemede
  bitirdi.

Bu deneme iki hata ortaya çıkardı:
1. Aer'in otomatik yöntem seçimi, shot > 2ⁿ olunca yoğunluk matrisini seçiyor. 16
   qubitte bu 64 GB bellek demek. Artık 12 aktif qubitin üstünde durum vektörü
   örneklemesi zorunlu. Veri setlerindeki devreler (≤ 12 qubit) bundan etkilenmez.
2. Bellek hatası kalıcı olduğu halde boşuna yeniden deneniyordu. Artık
   `SIMULATION_TOO_LARGE` koduyla hemen başarısız oluyor.

Docker Compose ile gerçek PostgreSQL/Redis/MinIO üzerinde deneme henüz yapılmadı
(bu makinede Docker yok). S3 arka ucu `moto` ile test edildi.

**Büyük cihazlarda süre** (yeni süreç, 4 iş parçacığı, `reports/noise_model_timing.py`):

| Cihaz | Qubit | Gürültü modeli | GHZ-5, 4096 shot | GHZ-12, 4096 shot | GHZ-16, 1000 shot |
|---|---|---|---|---|---|
| fake_kolkata | 27 | 0,15 sn | 0,08 sn | 1,8 sn | 7,4 sn |
| fake_brisbane | 127 | 0,54 sn | 0,33 sn | 1,8 sn | 4,5 sn |
| fake_torino | 133 | 0,98 sn | 0,65 sn | 2,0 sn | 4,7 sn |
| fake_fez | 156 | 1,29 sn | 1,1 sn | 2,4 sn | 7,1 sn |

Gürültü modeli 156 qubitte bile 1,3 sn'de kuruluyor ve süreç başına önbellekte
tutuluyor. Asıl maliyeti aktif qubit sayısı ile shot sayısı belirliyor: durum
vektörü örneklemesi her shot için ayrı bir yörünge hesaplar ve maliyet ∝ shot ·
2ⁿ. Örneğin GHZ-16, 20k shot ile 103 sn sürdü. Bu, NFR-01'in büyük devrelerin
asenkron çalışması kararını (KD-01) doğruluyor. Kira ve heartbeat, böyle uzun işleri
canlı tutuyor.

**Ertelenen:**
* işi iptal etme;
* tahmin (ML) ve rapor işleri: aynı döngüye yeni iş türleri olarak eklenecek
  (Faz 4);
* süresi dolan sonuçların nesne deposundan temizlenmesi;
* Docker Compose ile uçtan uca deneme.

## KD-10 — Tahmin işleri (FR-09, FR-10)

**Karar:** ML tahmini ayrı bir uç değil, simülasyon işlerinin bir türüdür:
`kinds: ["prediction"]`. Aynı kuyruk, kira, yeniden deneme ve nesne deposu
kullanılır (KD-09). Bunun nedeni şu: tahmin, cihazın gürültü modeliyle bir baseline
ve twin simülasyonu içerir; büyük devrede saniyeler sürebilir.

* **Model sürümü iş oluşturulurken sabitlenir** (`model_version_id`). İstek bir
  sürüm vermezse o andaki yayımlanmış sürüm alınır; yoksa 409 `NO_PUBLISHED_MODEL`
  döner. İş beklerken başka bir sürüm yayımlansa bile iş, kendi sürümüyle çalışır.
  Böylece her sonuç hangi modelden geldiğini kaydeder ve tekrar üretilebilir.
* **Açıkça istenen sürüm:** Arşivlenmiş bir sürüm de istenebilir (karşılaştırma,
  geri dönüş öncesi kontrol). Taslak sürüm istenemez, çünkü kalite kapısından
  geçmemiştir.
* **Sonuç:**
  * tahmini dağılım nesne deposuna `prediction.json.gz` olarak yazılır;
  * metrikler: beklenen hata, iki %90 sınır, güvenilirlik skoru ve tahminin
    baseline'a ve ideal dağılıma uzaklığı (TVD vb.).
* **Model yükleme:** Worker, paketi sürüm başına bir kez yükler (en çok 2 sürüm
  bellekte). Paketin sha256'sı registry kaydına karşı doğrulanır; uyuşmazsa iş
  hemen `MODEL_BUNDLE_INVALID` ile başarısız olur.
* **Paket konumu:** `register --upload`, paketi nesne deposuna (`models/<bundle_id>/`)
  yükler. Bu, KD-08'de ertelenen maddeydi ve worker'ın başka bir makinede ya da
  konteynerde çalışması için gerekli. Yerel paketler (`file://`) de desteklenmeye
  devam ediyor.
* **`/readiness`:** Yayımlanmış modeli `prediction_model` alanında gösterir. Model
  yoksa servis yine hazır sayılır; yalnızca tahmin işleri reddedilir.

**Uçtan uca denemede bulunan hata:** `python -m app.ml.registry train` ile eğitilen
paketler `Predictor` sınıfını `__main__.Predictor` olarak kaydediyordu; worker'da bu
ad yoktu. Testler eğitimi fonksiyon olarak çağırdığı için hatayı görmemişti.
Düzeltme iki parçalı:
* komut satırı artık sınıfları `app.ml.registry` modülü üzerinden kaydediyor;
* yükleyici, eski paketlerdeki `__main__` adını doğru modüle eşliyor.

Mevcut paketin yeniden eğitilmesi gerekmedi. Bu iki durum için de test eklendi.

**Deneme sonucu:** 4 qubitlik GHZ devresi, eğitimde olmayan fake_kolkata'da
denendi; sonuç komut satırındaki tahminle aynı çıktı:
* beklenen hata 0.035, %90 sınır 0.073, güvenilirlik 0.36;
* model ilk işte 0,9 sn'de yüklendi; sonraki tahmin 0,27 sn sürdü.

**Ayrıca:** Worker uzun süre çalıştığı için tahmin, devreye özgü önbellekleri
tahminden sonra siliyor; aksi halde bellek her işte büyürdü.

## KD-11 — Analiz raporu ve dışa aktarma (FR-12, FR-17)

**Karar:** Rapor, bitmiş bir işin tek belgelik özetidir. JSON
(`/simulations/{id}/report`) ve PDF (`/simulations/{id}/report.pdf`) olarak indirilir.

* **İçerik:**
  * Türkçe özet cümleleri;
  * devre: hash, özellikler, QASM;
  * cihaz ve yalnızca **kullanılan fiziksel qubitlerin** kalibrasyonu (T1, T2,
    readout, asimetrik readout, kuplör hataları ve medyanları);
  * transpile ve eşleme;
  * dağılımlar ve metrikler (FR-11);
  * tahmin ve belirsizlik: model sürümü, modelin CV TVD'si, cihazın eğitimde olup
    olmadığı;
  * tekrar üretim bilgisi: shot, seed, kütüphane sürümleri, sonuç dosyalarının
    sha256'ları.
* **Gerçek donanım sütunu yok.** Rapor bunu açıkça yazar (`reference.available =
  false`): platform donanımda çalışmaz (KD-07); sentetik referans yalnızca veri
  setlerinde vardır (KD-04). FR-12'deki "gerçek donanım" alanının karşılığı budur.
* **Tekrar üretilebilirlik:** Rapor yalnızca saklanan veriden kurulur; tarih olarak
  işin bitiş zamanı kullanılır. Aynı iş her zaman aynı JSON'u ve bayt bayt aynı PDF'i
  verir (ReportLab `invariant` modu).
* **Senkron üretim:** Rapor bir işten üretilir ve 1 sn'nin altında hazırlanır; bu
  yüzden API'de senkron üretiliyor. HLD'deki "büyük rapor" (çok işli
  karşılaştırma) gerekirse kuyruğa yeni bir iş türü olarak eklenir.
* **PDF:** ReportLab (BSD lisansı) kullanılıyor; sistem kütüphanesi gerektirmiyor.
  * Türkçe karakterler için Unicode font gerekiyor: API imajında DejaVu Sans
    (`fonts-dejavu-core`), macOS'ta Arial; `REPORT_FONT` ile başka bir font da
    verilebilir.
  * Font bulunamazsa PDF yine üretilir; Türkçe harfler işaretsiz yazılır (ş→s).
  * PDF'in içeriği:
    * dağılım grafiği ve en olası 12 sonucun tablosu;
    * metrik tablosu;
    * belirsizlik;
    * devre, cihaz ve qubit kalibrasyon tabloları;
    * tekrar üretim bilgisi.

**Not:** FR-12 ve FR-17'nin özgün metinleri bu repoda yok. İçerik, belgelerdeki
amaçtan (devre, cihaz, metrik, tahmin ve güvenilirlik raporu; PDF/JSON dışa
aktarma) yola çıkarak belirlendi. Spesifikasyonda zorunlu bir alan varsa
`report.format_version` artırılarak eklenir.

## KD-12 — Kimlik doğrulama, roller ve sahiplik (SS-03)

**Karar:** API'de `/health` ve `/readiness` dışındaki her uç giriş ister.

* **Giriş:** E-posta ve şifreyle `POST /auth/login`; dönen kısa ömürlü JWT (HS256,
  varsayılan 60 dk) `Authorization: Bearer` başlığıyla gönderilir. Web arayüzü, betikler
  ve registry CLI aynı yolu kullanır.
* **Roller** (her rol bir öncekinin yapabildiği her şeyi yapar):

  | Rol | Yapabildiği |
  |---|---|
  | `user` | devre doğrulama, iş başlatma, kendi işlerinin sonucu ve raporu; registry ve cihaz listesini okuma |
  | `model_manager` | + registry'ye model kaydı, yayımlama, arşivleme |
  | `admin` | + herkesin işlerini görme, kullanıcı yönetimi |

* **Sahiplik:** Analiz oturumu ve iş, onu oluşturan kullanıcıya bağlanır.
  * Başkasının işine erişim **404** döner, 403 değil; böylece başka bir işin var
    olup olmadığı da sızmaz.
  * Başkasının oturumunda iş başlatılamaz.
  * Aynı devre birden çok kullanıcı tarafından gönderilebileceği için `circuits`
    tablosu paylaşılır; geçmiş listesi kullanıcının kendi oturumlarından süzülür.
  * SS-03 öncesindeki kayıtların sahibi yok (`owner_id` NULL); bunları yalnızca
    admin görür.
* **Hesap açma:** Varsayılan olarak hesapları admin açar (`POST /users`). İlk admin
  komut satırından oluşturulur (`python -m app.manage create-user --role admin`).
  `ALLOW_SIGNUP=true` ile kendi kendine kayıt açılabilir; bu yolla yalnızca `user`
  rolü verilir.
* **Güvenlik ayrıntıları:**
  * Şifreler argon2id ile saklanır; en az 10 karakter.
  * Art arda 5 hatalı girişte hesap 15 dakika kilitlenir (423). Kayıtlı olmayan
    e-postaya verilen yanıt ve süre, yanlış şifreyle aynıdır.
  * Her istekte kullanıcı veritabanından yeniden okunur: rol değişikliği ve devre
    dışı bırakma hemen etki eder.
  * Şifre değişikliği, şifre sıfırlama ve devre dışı bırakma kullanıcının
    `token_version` değerini artırır; daha önce verilen bütün token'lar geçersiz olur.
  * Son aktif admin silinemez ya da rolü düşürülemez.
  * `API_ENV` `development` dışındaysa API, zayıf ya da varsayılan `API_SECRET_KEY`
    ile açılmaz.
* **Kütüphaneler:** Bağımlılıklarda duran `python-jose` ve `passlib`, yerlerini
  `PyJWT` ve `argon2-cffi`'ye bıraktı. `python-jose`'da algoritma karışıklığı açıkları
  çıkmıştı; `passlib` artık bakım görmüyor.

**Kapsam dışı (gerekirse sonra):**
* **Refresh token:** Token süresi dolunca yeniden giriş yapılır. Web arayüzü için
  bu yeterli; gerekirse httpOnly çerezde refresh token eklenir.
* **E-postayla şifre sıfırlama:** Şifreyi admin sıfırlar, çünkü e-posta gönderen bir
  servis yok.
* **SSO / OAuth:** Okul hesabıyla giriş gerekirse OIDC eklenir.
* **Denetim kaydı (audit log):** Rol değişiklikleri ve yayımlamalar şimdilik yalnızca
  uygulama loguna düşüyor.
* **Worker:** Worker API'yi çağırmıyor, veritabanına doğrudan bağlanıyor; kimlik
  doğrulama gerekmiyor.

## KD-13 — Cihaz karşılaştırması

**Soru:** "Bu devre için hangi cihaz daha iyi?" Dijital ikizin en doğrudan kullanımı
budur: kullanıcı, devresini gerçekten çalıştırmadan cihazları karşılaştırabilir.

**Karar:** `POST /comparisons` bir devreyi 2–10 cihazda karşılaştırır.

* **Akış:**
  * Devre bir kez ayrıştırılır.
  * Her cihaz için normal doğrulama yolu (transpile, analiz oturumu) çalışır ve
    `ideal + baseline + prediction` işi kuyruğa girer.
  * Devrenin sığmadığı cihazlar (kapasite, eşleme) karşılaştırmayı bozmaz; gerekçesiyle
    ayrı listelenir. Hiçbirine sığmazsa 422 döner.
  * Shot, seed ve model sürümü bütün cihazlarda aynıdır; böylece işler arasında
    yalnızca cihaz farklıdır.
  * İşler sıradan işlerdir: her cihazın ayrıntılı raporu `/simulations/{id}/report`
    ile alınabilir.
* **Sıralama ölçütü:** Tahmin edilen dağılımın ideal dağılıma TVD'si (`predicted_tvd`),
  yani "devre bu cihazda ne kadar bozulacak" sorusunun modelin verdiği cevabı.
  Baseline'ın TVD'si ve ona göre sıralama da yanında gösterilir. Bu ikinci sıralama
  yalnızca cihazın bildirdiği kalibrasyona dayanır.
* **Ayırt edilemeyen cihazlar:** Tahmin hatası olan iki tahmini sıralamak, fark bu
  hatalardan küçükse yanıltıcı olur. Kural şu: bir cihazın birinciden farkı iki
  cihazın beklenen tahmin hatalarının toplamından küçükse cihaz "ayırt edilemiyor"
  olarak işaretlenir (PDF'te ≈). Özet de bu durumda sıralama iddia etmez.
* **Baseline ile model farklı cihazı birinci gösterdiğinde:** Özet bunu ancak
  baseline'ın birincisi modelin tahmininde **belirgin biçimde** kötüyse "model
  bildirilen kalibrasyonda görünmeyen sapmaları hesaba katıyor" diye yorumlar. Aksi
  halde yalnızca iki sıralamanın birbirinden ayırt edilemediğini söyler.
* **Görülmemiş cihaz:** Modelin eğitim verisinde olmayan cihazlar özette belirtilir.
  Ana değerlendirme leave-device-out olduğu için bu normal durumdur. Yine de eğitim
  setinden çok farklı cihazlarda (örneğin 5–7 qubitle eğitilip 27 qubitlik cihaza
  uygulandığında) belirsizlik daha yüksek olabilir.
* **Durum:** İşlerden türetilir:
  * `queued` / `running`;
  * `succeeded`: hepsi bitti;
  * `partial`: bazıları başarısız;
  * `failed`: hepsi başarısız.

  PDF yalnızca karşılaştırma bitince üretilir. Aynı karşılaştırma her zaman aynı
  PDF'i verir.

**Uçtan uca deneme:** 5 qubitlik bir devre 7 cihazda karşılaştırıldı (gerçek API,
worker ve eğitilmiş model).
* Süre: 6 cihaz 4,3 sn'de bitti; 1 qubitlik `fake_armonk` gerekçesiyle ayrıldı.
* Sonuç: Model en iyi cihaz olarak `fake_manila`'yı buldu (tahmini TVD 0.335).
  `fake_kolkata` baseline'a göre açık ara en iyi (0.090), ama modelin tahmininde
  `fake_manila`'dan ayırt edilemiyor. `fake_quito` ise iki sıralamada da açık ara
  sonuncu.

**Kapsam dışı (gerekirse sonra):**
* "Sığan bütün cihazlar" seçeneği (68 cihaz; kuyruğu doldurmaması için kota gerekir).
* Aynı cihazda farklı transpile ayarlarının (optimizasyon düzeyi, yerleşim)
  karşılaştırılması.

## KD-14 — İş kotaları ve hız sınırları

**Sorun:** Bir kullanıcı tek istekle 10 iş açabiliyor (karşılaştırma). Büyük bir
devrenin simülasyonu dakikalar sürebiliyor. Doğrulama da isteğin içinde transpile
ediyor. Sınır olmazsa tek bir kullanıcı ya da betik worker'ları ve API'yi herkes için
kilitleyebilir.

**Karar:** Biri worker'ları, diğeri API'yi koruyan iki ayrı mekanizma var. Admin
ikisinden de muaf. Değerler ortam değişkeniyle ayarlanıyor; `0` sınırı kapatıyor.

* **İş kotası** (veritabanından sayılır, çünkü doğruluk kaynağı iş tablosu):

  | Sınır | Varsayılan | Aşılınca |
  |---|---|---|
  | Aynı anda bekleyen/çalışan iş | 20 | 429 `QUOTA_ACTIVE_JOBS`, `Retry-After: 30` |
  | Son 24 saatte başlatılan iş | 300 | 429 `QUOTA_DAILY_JOBS`, `Retry-After` = en eski işin pencereden çıkmasına kalan süre |

  * Karşılaştırma cihaz başına bir iş sayılır. Kontrol, hiçbir iş yapılmadan önce
    istenen cihaz sayısıyla yapılır.
  * Kontrol ve kayıt tek işlemde değil; aynı anda gelen iki istek sınırı birkaç iş
    aşabilir. Bir kota için bu kabul edilebilir; kesin sınır, kullanıcı satırını
    kilitlemeyi gerektirir ve iş yolunu yavaşlatır.
  * `GET /auth/quota` kullanımı gösterir; arayüz bunu "3/20 iş" gibi gösterebilir.
* **Hız sınırı** (Redis'te sabit pencereli sayaç; birden çok API kopyası arasında
  paylaşılır):

  | Kapsam | Varsayılan | Neye |
  |---|---|---|
  | Kullanıcı | dakikada 60 | `POST /circuits/validate`, `POST /simulations`, `POST /comparisons` (toplam) |
  | İstemci adresi | 5 dakikada 30 | `POST /auth/login`, `POST /auth/signup` |

  * Okuma uçları sınırlanmıyor; iş yapan, yani transpile eden ya da iş açan uçlar
    sınırlanıyor.
  * Giriş sınırı, hesap kilitlemesini (KD-12) tamamlar. Kilitleme tek hesaba yönelik
    denemeyi, adres sınırı çok hesaba yayılan denemeyi durdurur.
  * **Redis kapalıysa sınırlar atlanır ve loglanır**, istek reddedilmez. Kota ve hesap
    kilitlemesi veritabanında olduğu için yine geçerlidir. `/readiness` Redis'in
    kapalı olduğunu 503 ile zaten bildirir.
* **Proxy arkasında istemci adresi:** Nginx `X-Forwarded-For` başlığını istemcinin
  gerçek adresiyle yazar; istemcinin gönderdiği başlığı ezer. Uvicorn bu başlığa
  yalnızca `FORWARDED_ALLOW_IPS`'teki proxy'den gelirse güvenir. Profil 3'te bu değer
  nginx'in adresi olmalı; yoksa bütün istekler nginx'in adresinden geliyor görünür ve
  giriş sınırı herkese birden uygulanır.

**Uçtan uca deneme** (gerçek API, worker ve Redis protokolü; düşük sınırlarla):
* Worker kapalıyken 3 cihazlı karşılaştırma kotayı (3) doldurdu; 4. iş 429 aldı.
  Worker açılınca işler bitti ve yeni iş kabul edildi.
* 5/dk sınırında 6. istek 429 ve `Retry-After` aldı; admin etkilenmedi.
* 6. giriş denemesi 429 aldı.
* Redis kapatılınca giriş ve doğrulama gecikmesiz geçti; `/readiness` 503 döndü.

**Kapsam dışı (gerekirse sonra):**
* Qubit ya da shot bütçesi (iş maliyetini daha iyi ölçer, ama iş sayısı şimdilik yeterli).
* Role göre farklı sınırlar (ör. `model_manager` için daha yüksek).
* Kota aşımlarının denetim kaydı.

## KD-15 — Modelin geçerlilik alanı

**Sorun:** Yayımlanan paket (`twin_gbm-20261208T182009Z-32a9b60b`) yalnızca 5–7
qubitlik CX cihazlarında (18 cihaz) ve en çok 5 qubitlik devrelerle eğitildi. Platform
ise 156 qubite kadar cihaz ve daha büyük devre kabul ediyor. Modelin bu aralığın
dışında ne kadar tuttuğu ölçülmemişti.

**Yöntem** (`python -m app.ml.domain`):
* Donmuş paket **yeniden eğitilmeden**, yalnızca test için üretilen veri setlerinde
  değerlendirildi. Veri setinin shot sayısı paketinkiyle (4096) aynı olmalı; değilse
  araç hata verir.
* Her run, paketin kayıtlı eğitim alanına göre etiketlenir:
  * **Cihaz:** `seen` (eğitimde var), `unseen` (görülmemiş ama aralıkta: aynı kapı,
    ≤ 7 qubit), `larger` (aynı kapı, en büyük eğitim cihazından büyük), `new_gate`
    (eğitimde olmayan 2-qubit kapısı, ör. ECR, CZ).
  * **Devre:** `in_range` (≤ 5 qubit) ya da `larger`.
* Veri setleri `--min-qubits` ile üretildi (2 örnek × 2 sapma, 4096 shot). Toplam
  3126 run, 15 cihaz; hiçbiri eğitimde yok:

  | Veri seti | Cihazlar | Devre qubit |
  |---|---|---|
  | `dom_small` | yorktown (5q), casablanca, oslo (7q) — CX | 1–7 |
  | `dom_falcon` | kolkata, mumbai, hanoi, auckland (27q) — CX | 2–10 |
  | `dom_eagle` | brisbane, sherbrooke, kyiv, osaka (127q) — ECR | 2–10 |
  | `dom_heron` | torino (133q), fez, marrakesh, kingston (156q) — CZ | 2–10 |

**Sonuçlar — alana göre** (ortalama TVD; "açık" = baseline ile shot gürültüsü tabanı
arasındaki farkın kapanan kısmı; kapsama = %90 run düzeyi sınır):

| Cihaz / devre | Run | Taban | Baseline | twin | twin_gbm | Kâhin | Açık (twin_gbm / kâhin) | Kapsama | Cihaz düzeyi kapsama |
|---|---|---|---|---|---|---|---|---|---|
| unseen / in_range | 342 | 0.0124 | 0.1142 | 0.0364 | 0.0357 | 0.0346 | %77 / %78 | %98 | %100 |
| unseen / larger | 96 | 0.0360 | 0.2316 | 0.0819 | 0.0828 | 0.0848 | %76 / %75 | %89 | %100 |
| larger / in_range | 416 | 0.0120 | 0.1061 | 0.0407 | 0.0428 | 0.0342 | %67 / %76 | %95 | %99 |
| larger / larger | 480 | 0.0584 | 0.2122 | 0.1038 | 0.1054 | 0.0934 | %69 / %77 | %69 | %97 |
| new_gate / in_range | 832 | 0.0118 | 0.0698 | 0.0296 | 0.0322 | 0.0255 | %65 / %76 | %91 | %97 |
| new_gate / larger | 960 | 0.0555 | 0.1769 | 0.0866 | 0.0896 | 0.0819 | %72 / %78 | %69 | %97 |
| **Toplam** | 3126 | 0.0332 | 0.1392 | 0.0623 | 0.0644 | 0.0572 | **%71 / %77** | **%82** | %98 |

Karşılaştırma için eğitim alanı içinde (leave-device-out CV): twin_gbm 0.0384, açığın
%73'ü (kâhin %75), kapsama %89–91.

**Cihaz grubuna göre:**

| Grup | Run | Baseline | twin | twin_gbm | Kâhin | Açık (twin_gbm / kâhin) | Kapsama |
|---|---|---|---|---|---|---|---|
| CX 5q | 114 | 0.1139 | 0.0382 | 0.0373 | 0.0298 | %76 / %84 | %100 |
| CX 7q | 324 | 0.1491 | 0.0492 | 0.0491 | 0.0511 | %77 / %75 | %94 |
| CX 27q | 896 | 0.1629 | 0.0745 | 0.0764 | 0.0659 | %69 / %77 | %81 |
| ECR 127q | 896 | 0.1712 | 0.0653 | 0.0662 | 0.0640 | %79 / %81 | %78 |
| CZ 133q | 224 | 0.0958 | 0.0640 | 0.0641 | 0.0587 | %53 / %62 | %74 |
| CZ 156q | 672 | 0.0790 | 0.0520 | 0.0583 | 0.0436 | %43 / %74 | %82 |

**Devre boyutuna göre** %90 sınırın kapsaması: 1–6 qubit %91–100, 7 qubit %85,
8 qubit %70, 9–10 qubit %48–49. twin_gbm'in baseline'a göre kazancı 2–7 qubitte
%56–63, 10 qubitte %45. Sıralama (Spearman ρ) çoğu yerde 0.7–0.9, 9–10 qubitte 0.55.

**Bulgular:**
* **Hata azaltma eğitim alanının dışına taşınıyor.** 15 görülmemiş cihazda twin_gbm
  açığın %71'ini kapatıyor (kâhin %77); alan içinde bu %73'tü. Cihaz büyüklüğü tek
  başına sorun değil: 127 qubitlik Eagle (ECR) kâhine en yakın grup (%79 / %81).
  Twin, her kuplörün hatasını o cihazın bildirdiği kalibrasyondan hesaplıyor ve
  transpile edilmiş devre cihazın yalnızca birkaç qubitine dokunuyor; bu yüzden
  cihazın toplam büyüklüğü belirleyici değil.
* **En zayıf yer Heron (CZ):** açığın %43–53'ü kapanıyor, kâhin %62–74'ünü kapatıyor.
  Baseline burada zaten daha iyi (Heron'un hataları daha küçük) ve CX'te öğrenilen
  yasalar CZ'ye tam taşınmıyor. Örneğin fake_fez'de twin_gbm baseline'ı %19 azaltıyor,
  kâhin %48. IBM'in ücretsiz planındaki cihazlar Heron olduğu için, gerçek cihaz
  denemesinden önce Heron cihazlarıyla yeniden eğitim gerekiyor.
* **GBM artığı alan dışında hafifçe zarar veriyor:** twin_gbm hemen her grupta tek
  başına twin'den biraz kötü (toplam 0.0644'e karşı 0.0623). Fark en çok CZ 156q'de
  (0.0583'e karşı 0.0520). Artık, eğitim cihazlarının özellik dağılımını öğreniyor;
  twin'in bilgisi ise kalibrasyondan geliyor ve daha iyi taşınıyor.
* **Asıl kırılan şey belirsizlik.** Run düzeyindeki %90 sınır, eğitimdeki boyuttaki
  devrelerde cihaz ne olursa olsun tutuyor (%91–98). Daha büyük devrelerde çöküyor:
  9–10 qubitte %48–49. Nedeni, beklenen hatanın devre büyüdükçe doyması: 10 qubitte
  model 0.057 bekliyor, gerçek hata 0.137. Hata seviyesi modeli en çok 5 qubitlik
  devreler görmüş; daha büyük devrelerde hatanın büyümesini tahmin edemiyor. Cihaz
  düzeyindeki sınır daha geniş olduğu için daha iyi dayanıyor: her cihaz grubunda
  %96–100, 10 qubitte %92.
* **fake_hanoi** tek belirgin CX istisnası: twin_gbm %39, kâhin %59. Nedeni
  incelenmedi.
* **Sınır:** referans sentetik (KD-04); gizli çarpanlar her cihaz için aynı şekilde
  çekiliyor. Bu ölçüm modelin yeni cihaz ve devre boyutlarına aktarılmasını ölçer,
  gerçek donanımdaki başarıyı değil.

**Sonuç — geçerli alan:**
* Tahmin (twin) 7 qubite kadar CX cihazlarında, 27 qubitlik CX ve 127 qubitlik ECR
  cihazlarda 10 qubite kadar devrelerde güvenilir. CZ cihazlarında kazanç var ama
  yarı yarıya.
* %90 sınır 6 qubite kadarki devrelerde güvenilir (7 qubitte %85); daha büyük
  devrelerde cihaz düzeyindeki sınır kullanılmalı.

**Önerilen sonraki adımlar** (her biri ayrıca onaylanacak):
1. **Platform koruması:** tahmin işinde alanı etiketlemek, alan dışında GBM artığını
   kapatıp yalnızca twin kullanmak ve büyük devrelerde cihaz düzeyindeki sınırı
   göstermek (KD-16'da yapıldı).
2. **Az örnekle cihaz uyarlaması:** yeni bir cihazda birkaç referans run ile twin
   yasasını yeniden ölçeklemek (KD-17'de yapıldı ve 12 büyük cihazda ölçüldü).
3. **Eğitim verisini genişletmek:** Heron (CZ), Eagle (ECR) ve 10 qubite kadar
   devreler.

**Yeniden üretme** (`services/worker` içinde; çıktılar `data/` ve `reports/` altında,
git'e girmez):

```bash
D=../../data/datasets
python -m app.dataset --out $D/dom_small --devices fake_yorktown,fake_casablanca,fake_oslo \
    --min-qubits 1 --max-qubits 7 --instances 2 --drifts 2
python -m app.dataset --out $D/dom_falcon --devices fake_kolkata,fake_mumbai,fake_hanoi,fake_auckland \
    --min-qubits 2 --max-qubits 10 --instances 2 --drifts 2
python -m app.dataset --out $D/dom_eagle --devices fake_brisbane,fake_sherbrooke,fake_kyiv,fake_osaka \
    --min-qubits 2 --max-qubits 10 --instances 2 --drifts 2
python -m app.dataset --out $D/dom_heron --devices fake_torino,fake_fez,fake_marrakesh,fake_kingston \
    --min-qubits 2 --max-qubits 10 --instances 2 --drifts 2
python -m app.ml.domain --bundle ../../data/models/twin_gbm-20261208T182009Z-32a9b60b \
    --oracle --out ../../reports/domain/report.json \
    --data $D/dom_small $D/dom_falcon $D/dom_eagle $D/dom_heron
```

## KD-16 — Eğitim alanı dışında tahmin koruması

**Sorun (KD-15):** Model eğitim alanının dışında da hatayı düşürüyor, ama iki yerde
bozuluyor:
* GBM artığı alan dışında hafifçe zarar veriyor.
* %90 run düzeyi sınır büyük devrelerde tutmuyor: 9–10 qubitte %48–49.

Platform bunu kullanıcıya söylemiyordu.

**Karar:**
* Her tahmin modelin eğitim alanına göre etiketlenir (`app/ml/guard.py`). Alan
  paketin metadata'sından okunur; worker modeli yüklerken bir kez hesaplar.
  Etiketlerin tanımı KD-15'teki gibidir.
* **Kural:**

  | Cihaz | Devre | Sunulan dağılım | Gösterilen üst sınır |
  |---|---|---|---|
  | `seen`, `unseen` | `in_range` | twin_gbm (değişmedi) | run düzeyi (değişmedi) |
  | `larger`, `new_gate` | `in_range` | yalnızca twin | run düzeyi |
  | herhangi | `larger` | yalnızca twin | cihaz düzeyi |

* **Beklenen hata ve güvenilirlik skoru değişmez.** Belirsizlik modeli twin_gbm'in
  çıktısı üzerinde kalibre edildi; bu yüzden hep twin_gbm'in çıktısıyla hesaplanıyor.
  Alan dışında twin'in hatası twin_gbm'inkinden biraz küçük olduğu için sınır temkinli
  tarafta kalıyor.
* **Kuralın ayarlanan bir parametresi yok:** paketin zaten hesapladığı çıktılar
  arasında seçim yapıyor.
* **İş metrikleri:** `metrics.prediction.domain` alanı eklendi:
  `{device, circuit, in_domain, correction, bound}`. Korumadan önce tamamlanmış
  işlerde bu alan yok (`null`).
* **API:**
  * Tek iş raporunun özeti, tahminin neden alan dışında olduğunu ve cihaz düzeyindeki
    sınırın neden gösterildiğini söylüyor.
  * Karşılaştırma özeti alan dışındaki cihazları nedeniyle sayıyor; JSON satırlarına
    `domain` alanı eklendi.
  * Karşılaştırma PDF'inin "Eğitimde" sütunu bu cihazlar için "alan dışı" gösteriyor.
* **Eski paketler:** Metadata'sında eğitim alanı okunamayan bir paket korumasız
  çalışır; worker bunu uyarı olarak loglar.

**Sonuç** (KD-15'in 3126 run'ı; "korumalı" = platformun yeni sunduğu):

| Alan | Run | TVD (twin_gbm → korumalı) | Açık | %90 sınır kapsaması | Ortalama sınır genişliği |
|---|---|---|---|---|---|
| unseen / in_range | 342 | 0.0357 → 0.0357 | %77 → %77 | %98 → %98 | 0.072 → 0.072 |
| unseen / larger | 96 | 0.0828 → 0.0819 | %76 → %77 | %89 → %100 | 0.118 → 0.229 |
| larger / in_range | 416 | 0.0428 → 0.0407 | %67 → %69 | %95 → %94 | 0.084 → 0.084 |
| larger / larger | 480 | 0.1054 → 0.1038 | %69 → %70 | %69 → %97 | 0.120 → 0.232 |
| new_gate / in_range | 832 | 0.0322 → 0.0296 | %65 → %69 | %91 → %91 | 0.058 → 0.058 |
| new_gate / larger | 960 | 0.0896 → 0.0866 | %72 → %74 | %69 → %97 | 0.104 → 0.201 |
| **Toplam** | 3126 | 0.0644 → **0.0623** | %71 → **%73** | %82 → **%95** | 0.088 → 0.139 |

* **Kapsama geri geldi:** 9–10 qubitlik devrelerde %48–49'dan %93–97'ye çıktı. Bedeli,
  büyük devrelerde sınırın yaklaşık iki kat genişlemesi.
* **Hata biraz düştü,** en çok CZ 156q'de: 0.0583 → 0.0520, açığın %43'ünden %56'sına.
* **Eğitim alanı içinde hiçbir şey değişmedi** (unseen / in_range satırı).
* **Uyarı:** Kural KD-15'in bulgularına göre seçildi ve aynı veride ölçüldü.
  Ayarlanmış bir parametresi olmadığı için aşırı uyum riski küçük, ama bu bağımsız bir
  doğrulama değil. Bir sonraki eğitimden sonra yeni alan dışı setlerde yeniden
  ölçülmeli.

**Bilinen sınırlar:**
* Beklenen hata büyük devrelerde hâlâ olduğundan küçük; yalnızca sınır düzeltildi.
* Karşılaştırmadaki "ayırt edilemiyor" eşiği beklenen hatayı kullanıyor. Bu yüzden
  büyük devrelerde cihazlar olduğundan kolay ayırt edilmiş görünebilir. Asıl çözüm,
  hata seviyesi modelini büyük devrelerle eğitmek (yol haritası, Faz 3b).
* 6–8 qubitte cihaz düzeyindeki sınır gereğinden temkinli: kapsama %98–99.

**Yeniden üretme:** KD-15'teki komutların son satırı. `--oracle` gerekmez; tabloda
`guarded` sütunu ve `korumalı` kapsaması yer alır.

## KD-17 — Az örnekle cihaz uyarlaması

**Sorun (KD-15):** Model en çok yeni nesil cihazlarda zayıf: Heron (CZ) cihazlarında
açığın yalnızca %43–53'ünü kapatıyor. Twin, cihazın bildirdiği kalibrasyondan hata
açılarını eğitim cihazlarında öğrenilmiş bir yasayla hesaplıyor (KD-05). Yeni bir
cihaz ailesinde yasanın *biçimi* geçerli kalsa bile *seviyesi* kayabiliyor. Gerçek
kullanımda kullanıcı, bir cihazda birkaç devre çalıştırıp sonuçlarını getirebilir
(ör. IBM'in ücretsiz dakikalarıyla).

**Karar:**
* **Yöntem** (`app/ml/adapt.py`): Cihazda ölçülmüş birkaç devreyle twin yasasının iki
  sabit terimi (log tipik aşırı dönme θ ve log tipik ZZ açısı φ) o cihaza özel bir
  kaymayla ayarlanır. Yasanın eğimleri, GBM artığı ve belirsizlik modeli yayınlandığı
  gibi kalır. Kayma, kalibrasyon devrelerindeki ortalama TVD'yi en aza indirerek
  bulunur (Powell, 40 değerlendirme, `ridge · |kayma|²` cezasıyla). İki parametre
  kalibrasyon devrelerini ezberleyemez.
* **Doğrulama:** Kalibrasyon devreleri 4 kata bölünür (devre 4'ten azsa her devre
  bir kat). Her kat, diğerleriyle bulunmuş kaymayla puanlanır. Kayma ancak ayrılan
  devrelerde uyarlamasız twin'den iyiyse kabul edilir. Reddedilirse cihaz yayınlanmış
  modelle kalır.
* **Varsayılanlar:** 4 kat, ridge 0.005. Kalibrasyon devreleri en fazla eğitimdeki
  devre boyutunda ve iki-qubit kapı içermeli, çünkü kayma yalnızca iki-qubit kapılar
  üzerinden etki ediyor. En az 8 devre önerilir.
* **Sunulan dağılım** (`guard.policy(tags, adapted)`): Uyarlanmış cihazda, eğitim
  alanı içinde de yalnızca uyarlanmış twin sunulur. GBM artığı *uyarlamasız* twin'in
  eğitim cihazlarındaki hatasını öğrendi; uyarlanmış twin'in üstünde hafifçe zarar
  veriyor (aşağıdaki tabloda "+GBM"). Üst sınır kuralı KD-16'daki gibidir.
* **Platform akışı** (eğitim ve kayıtla aynı biçimde, çevrimdışı):
  1. `python -m app.ml.registry adapt --bundle B --device D --measurements olcumler.json`
     uyarlamayı hesaplar ve kayıt gövdesini yazar.
  2. `register-adaptation` bunu `POST /models/{id}/adaptations`'a gönderir
     (`model_manager`).
  3. API kaydı `device_adaptations` tablosunda tutar. Kanıt da birlikte saklanır:
     kalibrasyon devreleri, doğrulama TVD'leri, ölçümlerin sha256'sı. Kabul edilen
     uyarlama o (model sürümü, cihaz) için etkin olur ve öncekini devre dışı bırakır.
     Veritabanı, bir cihaz için en fazla bir etkin uyarlamaya izin verir; reddedilen
     uyarlamalar yalnızca kayıt olarak durur.
  4. `GET /models/{id}/adaptations` uyarlamaları listeler;
     `POST …/adaptations/{aid}/deactivate` bir uyarlamayı devre dışı bırakır.
  5. Worker etkin uyarlamayı her tahminde okur; kayıt ya da devre dışı bırakma, paketi
     yeniden yüklemeden hemen etkili olur.
  6. İş metriklerine `metrics.prediction.adaptation` (`{id, shift}` ya da `null`) ve
     `domain.adapted` eklendi. Rapor özeti uyarlamanın kullanıldığını söylüyor.
* Uyarlama model sürümüne bağlıdır: yeni bir sürüm yeniden uyarlanmalı. Ölçümler
  saklandığı için aynı ölçümler yeniden kullanılabilir.

**Geliştirme seti sonuçları** (dom_small: fake_casablanca, fake_oslo, fake_yorktown).
Her k için cihaz başına 2 rastgele kalibrasyon seçimi yapıldı; test seti cihazın
diğer bütün run'ları. Değerler korumalı tahmin (KD-16) → uyarlanmış twin TVD'si:

| Yöntem | k=4 | k=8 | k=16 |
|---|---|---|---|
| 4 kat, her devre | 0.0468 → 0.0523 | 0.0468 → 0.0443 | 0.0474 → 0.0440 |
| 2 kat, iki-qubit kapılı | 0.0451 → 0.0466 | 0.0460 → 0.0453 | 0.0457 → 0.0420 |
| 4 kat, iki-qubit kapılı | 0.0451 → 0.0466 | 0.0460 → 0.0447 | 0.0457 → 0.0429 |
| 4 kat, iki-qubit, ridge 0.02 | 0.0451 → 0.0466 | 0.0460 → 0.0446 | 0.0457 → 0.0428 |
| **4 kat, iki-qubit, ridge 0.005** | 0.0451 → 0.0469 | 0.0460 → **0.0443** | 0.0457 → **0.0420** |
| seçilen yöntem +GBM | 0.0476 | 0.0454 | 0.0441 |

Seçilen yöntem için ek bulgular:
* **Açık:** k=8'de %77'den %78'e, k=16'da %76'dan %80'e.
* **Kabul oranı:** %33, %50, %83 (k=4, 8, 16).
* **Kapsama:** Uyarlanmış tahminin %90 sınır kapsaması %98–99.

* **İki-qubit kapı şartı en büyük farkı yaratıyor.** Kapısız devreler kaymayı
  belirlemiyor, ama doğrulamayı yanıltıyor.
* **4 devre yetmiyor:** Kabul edilen bir kayma bile testte hatayı artırabildi
  (casablanca). k≥8'de kabul edilen her kayma ya iyileştirdi ya nötr kaldı.
* **Uyarı:** Geliştirme seti küçük; k başına 6 uyarlama var. Satırlar arasındaki
  üçüncü ondalık farkları gürültü düzeyinde. Yöntem bu sette seçildiği için buradaki
  sayılar iyimserdir. Asıl ölçüm dokunulmamış büyük cihazlarda yapıldı (aşağıda).

**Ön deneme** (doğrulama kontrolü olmadan, yalnızca seviye kayması, k=8; yöntem
seçilmeden önce): Heron'da TVD düştü:

| Cihaz | Uyarlamasız twin | Uyarlanmış twin |
|---|---|---|
| fake_fez | 0.054 | 0.041 |
| fake_kingston | 0.059 | 0.052 |
| fake_marrakesh | 0.048 | 0.041 |
| fake_torino | 0.066 | 0.060 |

Bulunan φ kayması büyük ölçüde negatifti; ZZ terimi pratikte kapandı. Nedeni şu: Heron
fake backend'leri qubit frekansı bildirmiyor, bu yüzden referansta ZZ crosstalk yok.
Twin ise varsayılan bir frekans farkıyla ZZ öngörüyor. Uyarlama bunu birkaç ölçümden
buldu. Falcon ve Eagle'da kontrolsüz kayma karışık sonuç verdi; doğrulama kontrolü bu
yüzden eklendi. Bu sayılar ön denemedir, sonuç değildir.

**Büyük cihazlarda sonuç** (2026-12-15; Colab, commit `0273b31`): Seçilen yöntem
hiç değiştirilmeden, KD-15'in alan dışı setlerinde ölçüldü. Bu cihazlar yöntem
seçilirken kullanılmadı. Cihazlar:
* Falcon CX 27q: fake_hanoi, fake_kolkata, fake_mumbai, fake_auckland
* Eagle ECR 127q: fake_brisbane, fake_sherbrooke, fake_kyiv, fake_osaka
* Heron CZ 133q: fake_torino
* Heron CZ 156q: fake_fez, fake_kingston, fake_marrakesh

Kurulum geliştirme setiyle aynı: her k için cihaz başına 2 rastgele kalibrasyon
seçimi (k başına 24 uyarlama); test seti cihazın diğer bütün run'ları; devreler en
fazla 10 qubit. Değerler TVD; parantezde kapatılan açık. "Korumalı" KD-16'nın
uyarlamasız tahmini, "uyarlanmış" bu bölümdeki politika (kabul edilmezse korumalı
tahmin aynen kalır).

| Grup | k | Kabul | Korumalı | Uyarlanmış | Kâhin |
|---|---|---|---|---|---|
| **Hepsi** | 4 | %54 | 0.0659 (%72) | 0.0648 (%73) | 0.0601 (%77) |
| | 8 | %50 | 0.0672 (%72) | 0.0648 (%74) | 0.0610 (%78) |
| | 16 | %58 | 0.0693 (%72) | **0.0655 (%75)** | 0.0636 (%77) |
| CZ 156q | 4 | %100 | 0.0526 (%57) | 0.0478 (%67) | 0.0444 (%74) |
| | 16 | %100 | 0.0556 (%58) | **0.0496 (%70)** | 0.0473 (%75) |
| CZ 133q | 4 | %50 | 0.0647 (%54) | 0.0624 (%58) | 0.0599 (%62) |
| | 16 | %100 | 0.0702 (%53) | 0.0681 (%56) | 0.0646 (%61) |
| CX 27q | 4 | %25 | 0.0754 (%70) | 0.0749 (%70) | 0.0665 (%77) |
| | 16 | %62 | 0.0786 (%70) | 0.0723 (%75) | 0.0705 (%77) |
| ECR 127q | 4 | %50 | 0.0667 (%80) | 0.0681 (%79) | 0.0654 (%81) |
| | 16 | %12 | 0.0701 (%80) | 0.0701 (%80) | 0.0687 (%81) |

Cihaz düzeyinde, k=16:

| Cihaz | Kabul | Korumalı | Uyarlanmış | Kâhin |
|---|---|---|---|---|
| fake_hanoi | %100 | 0.1145 | **0.0884** | 0.0813 |
| fake_fez | %100 | 0.0560 | **0.0467** | 0.0444 |
| fake_marrakesh | %100 | 0.0500 | 0.0461 | 0.0441 |
| fake_kingston | %100 | 0.0609 | 0.0561 | 0.0535 |
| fake_torino | %100 | 0.0702 | 0.0681 | 0.0646 |
| fake_auckland | %100 | 0.0626 | 0.0618 | 0.0635 |
| fake_kyiv | %50 | 0.0643 | 0.0642 | 0.0619 |
| fake_kolkata | %50 | 0.0589 | 0.0606 | 0.0607 |
| fake_brisbane, fake_mumbai, fake_osaka, fake_sherbrooke | %0 | değişmedi | | |

Bulgular:
* **Uyarlama, twin'in seviyesinin kaydığı yerde işe yarıyor.** Heron 156q'de
  model–kâhin farkının %59–72'si kapandı (k=16: 0.0556 → 0.0496, kâhin 0.0473); KD-15'teki
  en zayıf grup en çok iyileşen oldu. Falcon'da fake_hanoi'de
  TVD %23 düştü. Bu iki cihaz grubunda kabul oranı da yüksek.
* **Twin'in zaten tavana yakın olduğu yerde kazanç yok.** Eagle'da ve Falcon'un
  çoğunda twin ile kâhin arasındaki fark 0.0025'ten az; kâhinden iyi olduğu cihazlar bile var
  (kolkata, auckland, osaka). Burada kayma ancak gürültüyü öğrenebilir.
* **Doğrulama kontrolü çoğunlukla koruyor, ama her zaman değil.** Kabul edilip testte
  hatayı artıran uyarlamalar: fake_sherbrooke k=4 (0.0658 → 0.0698), fake_kyiv k=4
  (0.0625 → 0.0646), fake_kolkata her k'da (en çok +%3). En kötü durum, en iyi
  durumdaki kazançtan (%17–23) çok küçük. Reddedilen her cihazda tahmin aynen kaldı.
* **Daha çok devre daha çok kazanç:** tüm cihazlarda k=4, 8, 16 için 0.0659 → 0.0648,
  0.0672 → 0.0648, 0.0693 → 0.0655. k=16'da kalan model–kâhin farkının yaklaşık üçte
  ikisi kapandı. "En az 8 devre" önerisi geçerli.
* **Küçük devrelerle bulunan kayma büyük devrelere aktarılıyor.** Kalibrasyon
  devreleri eğitimdeki boyutta, ama test devreleri 10 qubite kadar. Eğitimdekinden
  büyük devrelerde de TVD düştü (k=16: 0.0923 → 0.0882).
* **GBM'siz sunma kararı doğrulandı.** Uyarlanmış twin + GBM çoğu grupta yalnız
  uyarlanmış twin'den kötü (CZ 156q, k=16: 0.0529 ve 0.0496). Tek istisna CZ 133q
  (0.0005–0.0008).
* **Kapsama bozulmadı:** %90 sınırın kapsaması uyarlamasız %94–95, uyarlamalı
  %94–96. fake_kingston uyarlamadan önce de %90'ın altındaydı (%85–87) ve öyle kaldı.

**Bilinen sınırlar:**
* Gizli hata çarpanları kuplör başına değişiyor (KD-04). Cihaz düzeyindeki bir kayma
  yalnızca ortalamayı düzeltir. Kalibrasyon devreleri başka kuplörleri kullandığında
  kazanç sınırlı kalır.
* Doğrulama kontrolü az devreyle gürültülü: özellikle k=4'te, twin'in zaten tavana yakın olduğu
  cihazlarda zararlı kaymaları kabul edebiliyor (yukarıda). Kabul için bir pay şartı ya
  da k=4'te uyarlamanın kapatılması denenebilir. Bu sette ayarlanırsa, ayarlandığı
  sette ölçülmüş olur; bağımsız bir sette yeniden ölçülmeli.
* Belirsizlik modeli yeniden kalibre edilmiyor. Geliştirme setinde sınır tutuyor
  (%98–99), ama hata düştüğünde sınır gereğinden geniş kalıyor.

**Yeniden üretme** (`services/worker` içinde; ağır, büyük cihazlar için Colab:
[`notebooks/kd17_colab.ipynb`](../notebooks/kd17_colab.ipynb) bütün ölçümü koşturur):

```bash
python -m app.ml.adapt --bundle ../../data/models/<id> --data ../../data/datasets/dom_small \
    --k 4 8 16 --reps 2 --out ../../reports/adapt/dom_small.json
python -m app.ml.adapt --bundle ../../data/models/<id> --data ../../data/datasets/dom_heron \
    --devices fake_fez --k 4 8 16 --reps 2 --oracle-from ../../reports/domain/report.json \
    --out ../../reports/adapt/fake_fez.json
python -m app.ml.adapt --merge ../../reports/adapt/*.json --out ../../reports/adapt/report.json
```

Tablodaki diğer satırlar `--any-circuit`, `--folds 2` ve `--ridge` seçenekleriyle
üretilir.

## Gereksinimlere etkisi

| Madde | Durum | Not |
|---|---|---|
| FR-01, FR-02 | Aynen | |
| FR-03 | **Değişti** | KD-01: sınır backend'e bağlı |
| FR-04 | Aynen | Transpile hedefi seçilen fake backend |
| FR-05 | **Değişti** | Snapshot seçimi → cihaz (backend) seçimi |
| FR-06 | **Değişti** | Elle kayıt yerine fake provider'dan otomatik; qubit bazlı |
| FR-07, FR-08 | Aynen | Simülasyon yöntemi qubit sayısına göre seçilir |
| FR-09 | **Değişti** | KD-05: baseline'a düzeltme |
| FR-10 | **Değişti** | Güncellik bileşeni yerine eğitim verisine benzerlik + görülmemiş cihaz |
| FR-11, FR-12 | Aynen | "Gerçek donanım" alanı → "sentetik referans" |
| FR-13, FR-16 | **Değişti** | Donanım çalıştırması → referans çalıştırması (KD-04) |
| FR-14 | Genişledi | Shot bütçesi yok; ≥50 yerine yüzlerce/binlerce devre |
| FR-15, FR-17 | Aynen | |
| NFR-01 | **Değişti** | p95 < 5 sn yalnızca küçük devrelerde; büyük devrede asenkron |
| NFR-07 | Öne çıktı | Seyrek dağılım ve ≥20 qubit artık zorunlu |
| NFR-09 | Askıda | KD-02: statik kalibrasyon |
| K-01 (QPU bütçesi) | Geçersiz | Gerçek QPU yok |
