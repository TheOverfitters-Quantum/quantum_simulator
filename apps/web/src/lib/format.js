// The API writes UTC datetimes; SQLite (tests, local runs) drops the zone, so a value
// without one is read as UTC rather than local time.
export function parseApiDate(value) {
  if (!value) return null;
  const hasZone = /([zZ]|[+-]\d{2}:?\d{2})$/.test(value);
  const date = new Date(hasZone ? value : `${value}Z`);
  return Number.isNaN(date.getTime()) ? null : date;
}

export function formatDateTime(value) {
  const date = parseApiDate(value);
  return date ? date.toLocaleString("tr-TR") : "—";
}
