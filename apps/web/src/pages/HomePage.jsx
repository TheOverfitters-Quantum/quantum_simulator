import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { request } from "../api/client.js";
import { useAuth } from "../auth/AuthContext.jsx";
import ErrorBox from "../components/ErrorBox.jsx";

const CHECK_LABELS = { database: "Veritabanı", queue: "İş kuyruğu", object_store: "Nesne deposu" };

function useLoad(path, options) {
  const [state, setState] = useState({ data: null, error: null });
  useEffect(() => {
    const controller = new AbortController();
    request(path, { ...options, signal: controller.signal })
      .then((data) => setState({ data, error: null }))
      .catch((error) => error.name !== "AbortError" && setState({ data: null, error }));
    return () => controller.abort();
  }, [path]);
  return state;
}

function QuotaRow({ label, value }) {
  if (!value) return null;
  const { used, limit } = value;
  const ratio = limit ? Math.min(1, used / limit) : 0;
  return (
    <div className="quota-row">
      <div className="quota-label">
        <span>{label}</span>
        <span className="muted">{limit == null ? `${used} (sınırsız)` : `${used} / ${limit}`}</span>
      </div>
      {limit != null && (
        <div className="meter" role="meter" aria-valuemin={0} aria-valuemax={limit} aria-valuenow={used}>
          <span style={{ width: `${ratio * 100}%` }} className={ratio >= 0.9 ? "high" : ""} />
        </div>
      )}
    </div>
  );
}

export default function HomePage() {
  const { user } = useAuth();
  const quota = useLoad("/auth/quota");
  const ready = useLoad("/readiness", { auth: false, okStatuses: [503] });

  return (
    <section className="page">
      <h1>Hoş geldiniz</h1>
      <p className="muted">{user?.email} olarak giriş yaptınız.</p>

      <div className="grid">
        <div className="card">
          <h2>Başlayın</h2>
          <ol className="steps">
            <li>
              <Link to="/circuits">Devre yükleyin</Link> ve bir cihazda doğrulayın.
            </li>
            <li>
              <Link to="/jobs">İş başlatın</Link>: ideal, baseline ve model tahmini.
            </li>
            <li>
              Sonuçları <Link to="/compare">cihazlar arasında karşılaştırın</Link>.
            </li>
          </ol>
        </div>

        <div className="card">
          <h2>Kotanız</h2>
          <ErrorBox error={quota.error} />
          {quota.data && (
            <>
              {quota.data.exempt && <p className="muted small">Yönetici olduğunuz için kota uygulanmıyor.</p>}
              <QuotaRow label="Bekleyen / çalışan işler" value={quota.data.active_jobs} />
              <QuotaRow label="Son 24 saatte başlatılan" value={quota.data.jobs_last_24h} />
            </>
          )}
          {!quota.data && !quota.error && <p className="muted">Yükleniyor…</p>}
        </div>

        <div className="card">
          <h2>Servis durumu</h2>
          <ErrorBox error={ready.error} />
          {ready.data && (
            <ul className="checks">
              {Object.entries(ready.data.checks || {}).map(([key, value]) => (
                <li key={key}>
                  <span className={`dot ${value === "ok" ? "ok" : "bad"}`} aria-hidden="true" />
                  {CHECK_LABELS[key] ?? key}: {value === "ok" ? "çalışıyor" : "ulaşılamıyor"}
                </li>
              ))}
              <li>
                <span className={`dot ${ready.data.prediction_model ? "ok" : "warn"}`} aria-hidden="true" />
                Tahmin modeli:{" "}
                {ready.data.prediction_model
                  ? `${ready.data.prediction_model.name} v${ready.data.prediction_model.version}`
                  : "yayımlanmış model yok"}
              </li>
            </ul>
          )}
          {!ready.data && !ready.error && <p className="muted">Yükleniyor…</p>}
        </div>
      </div>
    </section>
  );
}
