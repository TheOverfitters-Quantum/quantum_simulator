// SS-01 web interface: routes. Screens other than login, overview and account are
// placeholders for their own issues (#23–#26).
import { Navigate, Route, Routes } from "react-router-dom";
import Layout from "./components/Layout.jsx";
import { RequireAuth, RequireRole } from "./components/guards.jsx";
import AccountPage from "./pages/AccountPage.jsx";
import HomePage from "./pages/HomePage.jsx";
import LoginPage from "./pages/LoginPage.jsx";
import NotFoundPage from "./pages/NotFoundPage.jsx";
import PlaceholderPage from "./pages/PlaceholderPage.jsx";

export default function App() {
  return (
    <Routes>
      <Route path="/login" element={<LoginPage />} />
      <Route
        element={
          <RequireAuth>
            <Layout />
          </RequireAuth>
        }
      >
        <Route index element={<HomePage />} />
        <Route path="circuits" element={<PlaceholderPage title="Devre yükleme ve doğrulama" issue={23} />} />
        <Route path="jobs" element={<PlaceholderPage title="İşler ve sonuçlar" issue={24} />} />
        <Route path="compare" element={<PlaceholderPage title="Cihaz karşılaştırması" issue={25} />} />
        <Route path="history" element={<PlaceholderPage title="Geçmiş" issue={25} />} />
        <Route
          path="models"
          element={
            <RequireRole role="model_manager">
              <PlaceholderPage title="Model kayıt defteri ve uyarlamalar" issue={26} />
            </RequireRole>
          }
        />
        <Route
          path="admin/users"
          element={
            <RequireRole role="admin">
              <PlaceholderPage title="Kullanıcı yönetimi" issue={26} />
            </RequireRole>
          }
        />
        <Route path="account" element={<AccountPage />} />
        <Route path="home" element={<Navigate to="/" replace />} />
        <Route path="*" element={<NotFoundPage />} />
      </Route>
    </Routes>
  );
}
