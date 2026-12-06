# Kapsam ve Mimari Kararlar

Bu belge, Haziran–Ağustos 2026 proje belgelerinden (Proposal, Spesifikasyon, Analiz,
PKE-Plan, HLD) sonra alınan kapsam kararlarını kaydeder. Belgelerdeki FR/NFR/PR
maddeleri geçerliliğini korur; **çelişki olduğunda bu belge önceliklidir.**

Son güncelleme: 2026-12-07 (Faz 1)

---

## KD-01 — Sabit 5-qubit sınırı kaldırıldı

**Karar:** Qubit sınırı, analiz için seçilen backend'in qubit sayısı ve coupling-map'i
ile belirlenir. Ayrıca simülasyon maliyeti için yapılandırılabilir bir tavan bulunur.

**Gerekçe:** Gerçek QuanT erişimi yok (bkz. KD-02); sabit beşli sınırın teknik bir
dayanağı kalmadı. Esnek qubit sayısı, belgelerde "ileride" denilen 20-qubit
genişlemesini (NFR-07) bugünden gerçek bir gereksinim yapar.

**Sonuç:** Devre, seçilen backend'e sığmıyorsa veya coupling-map üzerinde
eşlenemiyorsa açıklayıcı hatayla reddedilir. Sığıyor ama simülasyonu pahalıysa
reddedilmez; `simulation_risk` notu döner ve gürültülü simülasyon asenkron yürür.

## KD-02 — Kalibrasyon kaynağı: Qiskit fake backend'leri

**Karar:** Kalibrasyon verisi `qiskit_ibm_runtime.fake_provider` içindeki, emekli IBM
cihazlarından alınmış gerçek kalibrasyon anlık görüntülerinden gelir.

**Gerekçe:** QuanT donanımına proje süresince erişim yok. Fake backend verileri
uydurma değil, gerçek cihaz ölçümleridir; ~60+ farklı cihaz, cihazlar arası
genelleme testi için çeşitlilik sağlar.

**Sonuç:**
- Kalibrasyon **qubit ve kuplör bazında** saklanır (cihaz ortalaması yetmez).
- `calibrated_at`, backend'in kendi kalibrasyon tarihidir; kayıt anı değildir.
- Kalibrasyon verisi statik olduğundan "24 saat güncellik" kuralı (NFR-09) bu fazda
  anlamını yitirir; alan şemada kalır, ileride canlı kaynak için kullanılır.
- `source` alanı her zaman verinin kaynağını gösterir; fake backend verisi gerçek
  QuanT verisiymiş gibi sunulmaz.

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
| **Referans** | Aynı kalibrasyonun **gizli, rastgele kaydırılmış** hâli (ör. bazı qubitlerde readout ±%30, bazı kuplörlerde gate error ×2) | ML'in tahmin etmeye çalıştığı "gerçek cihaz" |

ML modeli yalnızca bildirilen kalibrasyonu ve devre yapısını görür; referansın
gizli sapmalarını görmez.

**Gerekçe:** Gerçek cihazlarda bildirilen kalibrasyon ile cihazın o anki davranışı
arasında fark vardır; ML'in öğreneceği şey bu farktır (sim-to-real / domain
randomization). Fizik yazmadan, yalnızca Qiskit parametreleriyle üretilir. Baseline
ile referans farklı olduğu için "baseline'a göre %10 iyileşme" kriteri anlamlı kalır.

**Sonuç:**
- Referans her yerde **"sentetik referans"** olarak etiketlenir; "gerçek donanım
  sonucu" olarak sunulmaz (Spesifikasyon 3.5, dürüst raporlama).
- Sapma parametreleri ve seed'ler sürümlenir (NFR-10 tekrar üretilebilirlik).
- Opsiyonel: IBM open plan ile gerçek cihazda küçük bir doğrulama seti.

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
