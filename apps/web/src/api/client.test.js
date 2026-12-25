import { beforeEach, describe, expect, it, vi } from "vitest";
import { configureClient, request } from "./client.js";

function response(status, body, headers = {}) {
  const h = new Map(Object.entries({ "content-type": "application/json", ...headers }));
  return { ok: status < 400, status, headers: { get: (k) => h.get(k.toLowerCase()) ?? null }, json: async () => body };
}

describe("request", () => {
  let token;
  let unauthorized;
  beforeEach(() => {
    token = "tok";
    unauthorized = vi.fn();
    configureClient({ getToken: () => token, onUnauthorized: unauthorized });
  });

  it("sends the bearer token under /api", async () => {
    const fetchImpl = vi.fn(async () => response(200, { ok: true }));
    await request("/auth/me", { fetchImpl });
    const [url, init] = fetchImpl.mock.calls[0];
    expect(url).toBe("/api/auth/me");
    expect(init.headers.Authorization).toBe("Bearer tok");
  });

  it("signs out on a 401 to a signed-in request", async () => {
    const fetchImpl = async () => response(401, { detail: { code: "UNAUTHENTICATED", message: "Token expired" } });
    await expect(request("/auth/me", { fetchImpl })).rejects.toMatchObject({ status: 401 });
    expect(unauthorized).toHaveBeenCalledOnce();
  });

  it("does not sign out on a failed login", async () => {
    token = null;
    const fetchImpl = async () => response(401, { detail: { code: "UNAUTHENTICATED", message: "Wrong e-mail or password" } });
    await expect(request("/auth/login", { fetchImpl, method: "POST", body: {}, auth: false, login: true })).rejects.toMatchObject({
      message: "E-posta ya da şifre hatalı.",
    });
    expect(unauthorized).not.toHaveBeenCalled();
  });

  it("reports a network failure in Turkish", async () => {
    const fetchImpl = async () => {
      throw new TypeError("Failed to fetch");
    };
    await expect(request("/health", { fetchImpl, auth: false })).rejects.toMatchObject({ status: 0, code: "NETWORK" });
  });

  it("returns the body of an allowed error status", async () => {
    const fetchImpl = async () => response(503, { status: "not_ready", checks: { database: "unavailable" } });
    await expect(request("/readiness", { fetchImpl, auth: false, okStatuses: [503] })).resolves.toMatchObject({ status: "not_ready" });
  });
});
