import { describe, expect, it } from "vitest";
import { readSession, saveSession, sessionFromToken, STORAGE_KEY } from "./session.js";

function memoryStorage() {
  const data = new Map();
  return {
    getItem: (k) => (data.has(k) ? data.get(k) : null),
    setItem: (k, v) => data.set(k, String(v)),
    removeItem: (k) => data.delete(k),
  };
}

const token = { access_token: "abc", expires_in: 3600, user: { email: "a@b.c", role: "user" } };

describe("session", () => {
  it("expires a little before the token does", () => {
    const s = sessionFromToken(token, 1_000_000);
    expect(s.token).toBe("abc");
    expect(s.expiresAt).toBe(1_000_000 + 3_600_000 - 5000);
  });

  it("reads back a valid session", () => {
    const storage = memoryStorage();
    saveSession(sessionFromToken(token, 0), storage);
    expect(readSession(storage, 1000).session.user.email).toBe("a@b.c");
  });

  it("drops an expired session and reports it", () => {
    const storage = memoryStorage();
    saveSession(sessionFromToken(token, 0), storage);
    const { session, expired } = readSession(storage, 4_000_000);
    expect(session).toBeNull();
    expect(expired).toBe(true);
    expect(storage.getItem(STORAGE_KEY)).toBeNull();
  });

  it("ignores garbage", () => {
    const storage = memoryStorage();
    storage.setItem(STORAGE_KEY, "{not json");
    expect(readSession(storage)).toEqual({ session: null, expired: false });
  });
});
