// Stored session: {token, expiresAt (ms since epoch), user}. Pure helpers, kept apart
// from React so they can be tested.
export const STORAGE_KEY = "qs.session";

// Sign out a little before the API would reject the token.
const EXPIRY_MARGIN_MS = 5000;

export function sessionFromToken(tokenOut, now = Date.now()) {
  return {
    token: tokenOut.access_token,
    expiresAt: now + tokenOut.expires_in * 1000 - EXPIRY_MARGIN_MS,
    user: tokenOut.user,
  };
}

export function isValid(session, now = Date.now()) {
  return Boolean(session && typeof session.token === "string" && session.token && session.expiresAt > now);
}

// Returns {session, expired}: ``expired`` is true when a stored session had run out (it
// is removed, and the login page says why).
export function readSession(storage = globalThis.localStorage, now = Date.now()) {
  const raw = storage.getItem(STORAGE_KEY);
  if (!raw) return { session: null, expired: false };
  let session = null;
  try {
    session = JSON.parse(raw);
  } catch {
    session = null;
  }
  if (isValid(session, now)) return { session, expired: false };
  storage.removeItem(STORAGE_KEY);
  return { session: null, expired: Boolean(session && session.token) };
}

export function saveSession(session, storage = globalThis.localStorage) {
  if (session) storage.setItem(STORAGE_KEY, JSON.stringify(session));
  else storage.removeItem(STORAGE_KEY);
}
