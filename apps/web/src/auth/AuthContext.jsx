// Session state: the access token, its expiry and the signed-in user.
//
// The session is kept in localStorage so a reload keeps the user signed in, and other
// tabs follow sign-in and sign-out. It ends when the token expires (a timer), when the
// API answers 401 to a signed-in request (revoked or expired token), or on sign-out.
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import { api, configureClient } from "../api/client.js";
import { readSession, saveSession, sessionFromToken, STORAGE_KEY } from "./session.js";

const AuthContext = createContext(null);

export const EXPIRED_NOTICE = "Oturumunuzun süresi doldu. Lütfen tekrar giriş yapın.";

export function AuthProvider({ children }) {
  const [initial] = useState(() => readSession());
  const [session, setSession] = useState(initial.session);
  const [notice, setNotice] = useState(initial.expired ? EXPIRED_NOTICE : null);
  const sessionRef = useRef(session);
  sessionRef.current = session;

  const update = useCallback((next) => {
    saveSession(next);
    setSession(next);
  }, []);

  const logout = useCallback(
    (reason = "signed_out") => {
      update(null);
      setNotice(reason === "expired" ? EXPIRED_NOTICE : null);
    },
    [update],
  );

  // The API client reads the token and reports 401s here.
  useEffect(() => {
    configureClient({
      getToken: () => sessionRef.current?.token ?? null,
      onUnauthorized: () => logout("expired"),
    });
  }, [logout]);

  // Sign out when the token expires.
  useEffect(() => {
    if (!session) return undefined;
    const timer = setTimeout(() => logout("expired"), Math.max(0, session.expiresAt - Date.now()));
    return () => clearTimeout(timer);
  }, [session, logout]);

  // Refresh the user once on load (the role may have changed since the last visit).
  useEffect(() => {
    if (!sessionRef.current) return;
    api
      .get("/auth/me")
      .then((user) => sessionRef.current && update({ ...sessionRef.current, user }))
      .catch(() => {}); // a 401 already signed the user out; other errors keep the stored user
  }, [update]);

  // Follow sign-in and sign-out in other tabs.
  useEffect(() => {
    const onStorage = (event) => {
      if (event.key === STORAGE_KEY) setSession(readSession().session);
    };
    window.addEventListener("storage", onStorage);
    return () => window.removeEventListener("storage", onStorage);
  }, []);

  const login = useCallback(
    async (email, password) => {
      const token = await api.post("/auth/login", { email, password }, { auth: false, login: true });
      setNotice(null);
      update(sessionFromToken(token));
    },
    [update],
  );

  // A password change revokes every old token; the API returns a new one.
  const changePassword = useCallback(
    async (currentPassword, newPassword) => {
      const token = await api.post("/auth/password", { current_password: currentPassword, new_password: newPassword });
      update(sessionFromToken(token));
    },
    [update],
  );

  const value = useMemo(
    () => ({ session, user: session?.user ?? null, notice, login, logout, changePassword }),
    [session, notice, login, logout, changePassword],
  );
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth() {
  const value = useContext(AuthContext);
  if (!value) throw new Error("useAuth must be used inside AuthProvider");
  return value;
}
