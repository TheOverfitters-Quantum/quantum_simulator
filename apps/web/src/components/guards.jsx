import { Navigate, useLocation } from "react-router-dom";
import { useAuth } from "../auth/AuthContext.jsx";
import { hasRole, ROLE_LABELS } from "../auth/roles.js";

// Without a session, go to the login page and come back here afterwards.
export function RequireAuth({ children }) {
  const { session } = useAuth();
  const location = useLocation();
  if (!session) return <Navigate to="/login" replace state={{ from: location }} />;
  return children;
}

// The API refuses these calls anyway (403); this only keeps the screen honest.
export function RequireRole({ role, children }) {
  const { user } = useAuth();
  if (!hasRole(user?.role, role)) {
    return (
      <section className="page">
        <h1>Yetkiniz yok</h1>
        <p className="muted">Bu sayfa için en az “{ROLE_LABELS[role]}” rolü gerekiyor.</p>
      </section>
    );
  }
  return children;
}
