import { Link } from "react-router-dom";

export default function NotFoundPage() {
  return (
    <section className="page">
      <h1>Sayfa bulunamadı</h1>
      <p className="muted">
        Aradığınız adres yok. <Link to="/">Genel bakışa dön</Link>
      </p>
    </section>
  );
}
