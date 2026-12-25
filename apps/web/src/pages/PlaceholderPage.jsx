const REPO_ISSUES = "https://github.com/TheOverfitters-Quantum/quantum_simulator/issues";

export default function PlaceholderPage({ title, issue }) {
  return (
    <section className="page">
      <h1>{title}</h1>
      <div className="card placeholder">
        <p>Bu ekran henüz yapılmadı.</p>
        <p className="muted">
          Takip: <a href={`${REPO_ISSUES}/${issue}`} target="_blank" rel="noreferrer">#{issue}</a>
        </p>
      </div>
    </section>
  );
}
