export default function ErrorBox({ error }) {
  if (!error) return null;
  return (
    <p className="alert error" role="alert">
      {error.message}
    </p>
  );
}
