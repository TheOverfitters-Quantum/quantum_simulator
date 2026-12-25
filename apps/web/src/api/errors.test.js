import { describe, expect, it } from "vitest";
import { ERROR_MESSAGES, formatWait, toApiError } from "./errors.js";

describe("toApiError", () => {
  it("maps an API code to its Turkish message", () => {
    const err = toApiError(403, { detail: { code: "WRONG_PASSWORD", message: "Current password is wrong" } });
    expect(err.status).toBe(403);
    expect(err.code).toBe("WRONG_PASSWORD");
    expect(err.message).toBe(ERROR_MESSAGES.WRONG_PASSWORD);
  });

  it("says wrong credentials for a 401 on login, not an expired session", () => {
    const err = toApiError(401, { detail: { code: "UNAUTHENTICATED", message: "Wrong e-mail or password" } }, null, { login: true });
    expect(err.message).toBe("E-posta ya da şifre hatalı.");
    const off = toApiError(401, { detail: { code: "UNAUTHENTICATED", message: "Account is deactivated" } }, null, { login: true });
    expect(off.message).toBe("Bu hesap devre dışı bırakılmış.");
  });

  it("adds the Retry-After wait to a 429", () => {
    const err = toApiError(429, { detail: { code: "QUOTA_ACTIVE_JOBS", message: "..." } }, "30");
    expect(err.retryAfter).toBe(30);
    expect(err.message).toBe(`${ERROR_MESSAGES.QUOTA_ACTIVE_JOBS} 30 saniye sonra tekrar deneyin.`);
    expect(toApiError(429, null, "7200").message).toContain("2 saat sonra");
  });

  it("keeps the specific Turkish message of a circuit error", () => {
    const body = { valid: false, errors: [{ code: "PARSE_ERROR", message: "Devre ayrıştırılamadı: satır 3", line: 3 }] };
    const err = toApiError(422, body);
    expect(err.code).toBe("PARSE_ERROR");
    expect(err.message).toBe("Devre ayrıştırılamadı: satır 3");
    expect(err.details.errors[0].line).toBe(3);
  });

  it("handles FastAPI request validation and unknown codes", () => {
    expect(toApiError(422, { detail: [{ loc: ["body", "email"], msg: "x" }] }).message).toBe("Girilen bilgiler geçersiz.");
    expect(toApiError(409, { detail: { code: "SOMETHING_NEW", message: "x" } }).message).toBe("İşlem mevcut durumla çakışıyor.");
    expect(toApiError(500, null).message).toBe("Beklenmeyen bir hata oluştu (HTTP 500).");
  });
});

describe("formatWait", () => {
  it("rounds up to a readable unit", () => {
    expect(formatWait(45)).toBe("45 saniye");
    expect(formatWait(61)).toBe("2 dakika");
    expect(formatWait(3601)).toBe("2 saat");
  });
});
