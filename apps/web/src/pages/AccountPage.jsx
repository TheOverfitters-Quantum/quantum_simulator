import { useState } from "react";
import { useAuth } from "../auth/AuthContext.jsx";
import { ROLE_LABELS } from "../auth/roles.js";
import ErrorBox from "../components/ErrorBox.jsx";
import { formatDateTime } from "../lib/format.js";

const MIN_LENGTH = 10; // the API's MIN_PASSWORD_LENGTH

export default function AccountPage() {
  const { user, changePassword } = useAuth();
  const [current, setCurrent] = useState("");
  const [next, setNext] = useState("");
  const [repeat, setRepeat] = useState("");
  const [error, setError] = useState(null);
  const [done, setDone] = useState(false);
  const [busy, setBusy] = useState(false);

  const mismatch = repeat !== "" && next !== repeat;

  const submit = async (event) => {
    event.preventDefault();
    setError(null);
    setDone(false);
    if (next.length < MIN_LENGTH) {
      setError({ message: `Yeni şifre en az ${MIN_LENGTH} karakter olmalı.` });
      return;
    }
    if (next !== repeat) {
      setError({ message: "Yeni şifreler aynı değil." });
      return;
    }
    setBusy(true);
    try {
      await changePassword(current, next);
      setCurrent("");
      setNext("");
      setRepeat("");
      setDone(true);
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="page narrow">
      <h1>Hesabım</h1>
      <dl className="facts card">
        <dt>E-posta</dt>
        <dd>{user?.email}</dd>
        <dt>Rol</dt>
        <dd>{ROLE_LABELS[user?.role] ?? user?.role}</dd>
        <dt>Hesap açılışı</dt>
        <dd>{formatDateTime(user?.created_at)}</dd>
        <dt>Son giriş</dt>
        <dd>{formatDateTime(user?.last_login_at)}</dd>
      </dl>

      <form className="card form" onSubmit={submit}>
        <h2>Şifre değiştir</h2>
        <p className="muted small">Şifre değişince diğer cihaz ve sekmelerdeki oturumlar kapanır; bu sekmede oturum devam eder.</p>
        <ErrorBox error={error} />
        {done && <p className="alert success">Şifreniz değiştirildi.</p>}
        <label>
          Mevcut şifre
          <input type="password" autoComplete="current-password" required value={current} onChange={(e) => setCurrent(e.target.value)} />
        </label>
        <label>
          Yeni şifre
          <input type="password" autoComplete="new-password" required value={next} onChange={(e) => setNext(e.target.value)} />
          <span className="hint">En az {MIN_LENGTH} karakter; boşlukla başlayıp bitmesin.</span>
        </label>
        <label>
          Yeni şifre (tekrar)
          <input
            type="password"
            autoComplete="new-password"
            required
            value={repeat}
            aria-invalid={mismatch}
            onChange={(e) => setRepeat(e.target.value)}
          />
          {mismatch && <span className="hint error-text">Şifreler aynı değil.</span>}
        </label>
        <button type="submit" disabled={busy}>
          {busy ? "Kaydediliyor…" : "Şifreyi değiştir"}
        </button>
      </form>
    </section>
  );
}
