import { useState } from "react";
import { Navigate, useLocation, useNavigate } from "react-router-dom";
import { useAuth } from "../auth/AuthContext.jsx";
import ErrorBox from "../components/ErrorBox.jsx";

export default function LoginPage() {
  const { session, notice, login } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);

  const back = location.state?.from?.pathname || "/";
  if (session) return <Navigate to={back} replace />;

  const submit = async (event) => {
    event.preventDefault();
    setError(null);
    setBusy(true);
    try {
      await login(email.trim(), password);
      navigate(back, { replace: true });
    } catch (err) {
      setError(err);
      setBusy(false);
    }
  };

  return (
    <div className="login-wrap">
      <form className="card login" onSubmit={submit}>
        <div className="login-head">
          <img src="/favicon.svg" alt="" width="36" height="36" />
          <h1>Kuantum Simülatör Platformu</h1>
          <p className="muted">Devrenizin gerçek cihazda nasıl davranacağını tahmin edin.</p>
        </div>
        {notice && !error && <p className="alert info">{notice}</p>}
        <ErrorBox error={error} />
        <label>
          E-posta
          <input type="email" autoComplete="username" required value={email} onChange={(e) => setEmail(e.target.value)} />
        </label>
        <label>
          Şifre
          <input
            type="password"
            autoComplete="current-password"
            required
            value={password}
            onChange={(e) => setPassword(e.target.value)}
          />
        </label>
        <button type="submit" disabled={busy}>
          {busy ? "Giriş yapılıyor…" : "Giriş yap"}
        </button>
        <p className="muted small">Hesabınız yoksa platform yöneticisinden isteyin.</p>
      </form>
    </div>
  );
}
