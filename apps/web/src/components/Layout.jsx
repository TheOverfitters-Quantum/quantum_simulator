import { NavLink, Outlet, useNavigate } from "react-router-dom";
import { useAuth } from "../auth/AuthContext.jsx";
import { menuFor, ROLE_LABELS } from "../auth/roles.js";

export default function Layout() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  const signOut = () => {
    logout();
    navigate("/login", { replace: true });
  };

  return (
    <div className="shell">
      <header className="topbar">
        <NavLink to="/" className="brand">
          <img src="/favicon.svg" alt="" width="22" height="22" />
          Kuantum Simülatör
        </NavLink>
        <nav className="menu" aria-label="Ana menü">
          {menuFor(user?.role).map((item) => (
            <NavLink key={item.to} to={item.to} end={item.end}>
              {item.label}
            </NavLink>
          ))}
        </nav>
        <div className="who">
          <NavLink to="/account" className="who-link" title="Hesabım">
            <span className="who-email">{user?.email}</span>
            <span className="badge">{ROLE_LABELS[user?.role] ?? user?.role}</span>
          </NavLink>
          <button type="button" className="ghost" onClick={signOut}>
            Çıkış
          </button>
        </div>
      </header>
      <main className="content">
        <Outlet />
      </main>
    </div>
  );
}
