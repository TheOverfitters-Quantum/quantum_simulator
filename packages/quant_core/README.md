# quant_core

Kuantum kütüphanesine (Qiskit) dokunan kodun tek yeri — bkz. [KD-03](../../docs/decisions.md).
API (`services/api`) ve worker (`services/worker`) Qiskit'i doğrudan import etmez,
bu paketi kullanır. Böylece eğitimde ve tahminde devre özellikleri birebir aynı kodla
hesaplanır.

| Modül | HLD alt sistemi | İçerik |
|---|---|---|
| `quant_core.circuits` | SS-04 Devre İşleme | OpenQASM 2/3 ayrıştırma, devre hash'i, mantıksal özellikler, cihaza transpile ve fiziksel eşleme |
| `quant_core.calibration` | SS-05 Kalibrasyon | Fake backend listesi, qubit ve kuplör bazlı kalibrasyon snapshot'ı |

Kalibrasyon kaynağı şu an Qiskit'in fake backend'leridir (emekli IBM cihazlarının gerçek
kalibrasyon kayıtları, [KD-02](../../docs/decisions.md)). `source` alanı her zaman
verinin nereden geldiğini gösterir.

## Geliştirme

```bash
pip install -e "packages/quant_core[test]"
pytest packages/quant_core
```

Sorumlu: Aytuğ · Furkan
