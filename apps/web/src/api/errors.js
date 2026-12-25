// Turns API errors into messages for the (Turkish) interface.
//
// The API answers errors as {"detail": {"code", "message", ...}} with an English message,
// except circuit validation, which answers 422 {"valid": false, "errors": [{code,
// message, line, field}]} with a Turkish message from quant_core. Codes are part of the
// API contract, so the interface keys its texts on them.

export const ERROR_MESSAGES = {
  // auth and users (SS-03)
  UNAUTHENTICATED: "Oturum açmanız gerekiyor.",
  ACCOUNT_LOCKED: "Çok fazla hatalı giriş denemesi yapıldı; hesap bir süreliğine kilitlendi. Biraz sonra tekrar deneyin.",
  FORBIDDEN: "Bu işlem için yetkiniz yok.",
  WRONG_PASSWORD: "Mevcut şifre yanlış.",
  WEAK_PASSWORD: "Şifre en az 10 karakter olmalı ve boşlukla başlayıp bitmemeli.",
  EMAIL_TAKEN: "Bu e-posta adresiyle bir hesap zaten var.",
  SIGNUP_DISABLED: "Hesapları yönetici açar.",
  USER_NOT_FOUND: "Kullanıcı bulunamadı.",
  LAST_ADMIN: "Son aktif yönetici devre dışı bırakılamaz ya da rolü düşürülemez.",
  // quotas and rate limits (KD-14)
  RATE_LIMITED: "Çok fazla istek gönderildi.",
  QUOTA_ACTIVE_JOBS: "Aynı anda bekleyen ya da çalışan iş sınırına ulaştınız. Bazı işler bitince tekrar deneyin.",
  QUOTA_DAILY_JOBS: "Son 24 saatte başlatılabilecek iş sınırına ulaştınız.",
  // devices, sessions, jobs, results
  UNKNOWN_DEVICE: "Böyle bir cihaz yok.",
  NO_DEVICE_FITS: "Devre seçilen cihazların hiçbirine sığmıyor.",
  TOO_FEW_DEVICES: "Karşılaştırma için en az 2 cihaz seçmelisiniz.",
  SESSION_NOT_FOUND: "Analiz oturumu bulunamadı.",
  JOB_NOT_FOUND: "İş bulunamadı.",
  JOB_NOT_FINISHED: "İş henüz bitmedi.",
  RESULT_MISSING: "Sonuç dosyası bulunamadı.",
  RESULT_CORRUPTED: "Sonuç dosyası bozuk (bütünlük kontrolü tutmadı).",
  COMPARISON_NOT_FOUND: "Karşılaştırma bulunamadı.",
  COMPARISON_NOT_FINISHED: "Karşılaştırma henüz bitmedi.",
  // model registry and adaptations (FR-15, KD-17)
  NO_PUBLISHED_MODEL: "Yayımlanmış bir tahmin modeli yok; tahmin işi başlatılamıyor.",
  MODEL_NOT_FOUND: "Model bulunamadı.",
  MODEL_IS_DRAFT: "Model henüz taslak.",
  MODEL_WITHOUT_PREDICTION: "Bu model paketi tahmin yapamıyor.",
  ALREADY_PUBLISHED: "Bu sürüm zaten yayımlanmış.",
  ALREADY_ARCHIVED: "Bu sürüm zaten arşivlenmiş.",
  WORSE_THAN_PUBLISHED: "Model, yayımlanmış sürümden kötü; kalite kapısından geçmedi.",
  NOT_EVALUATED: "Model değerlendirilmemiş; kalite kapısı uygulanamıyor.",
  BUNDLE_MISMATCH: "Model paketi kayıtla uyuşmuyor (hash farklı).",
  BUNDLE_ALREADY_REGISTERED: "Bu model paketi zaten kayıtlı.",
  BAD_STATUS: "Geçersiz durum filtresi.",
  ADAPTATION_NOT_FOUND: "Uyarlama bulunamadı.",
  NOT_ACTIVE: "Uyarlama zaten etkin değil.",
  CONFLICT: "Aynı anda başka bir işlem yapıldı; tekrar deneyin.",
};

// Circuit errors come with a specific Turkish message (line, device name), which is
// more useful than a generic text.
const SERVER_MESSAGE_CODES = new Set(["PARSE_ERROR", "NO_MEASUREMENT", "CAPACITY_EXCEEDED", "MAPPING_ERROR"]);

const STATUS_MESSAGES = {
  400: "İstek geçersiz.",
  401: "Oturum açmanız gerekiyor.",
  403: "Bu işlem için yetkiniz yok.",
  404: "Aranan kayıt bulunamadı.",
  409: "İşlem mevcut durumla çakışıyor.",
  422: "Girilen bilgiler geçersiz.",
  423: ERROR_MESSAGES.ACCOUNT_LOCKED,
  429: "Çok fazla istek gönderildi.",
  503: "Servis şu an kullanılamıyor; biraz sonra tekrar deneyin.",
};

export const NETWORK_ERROR_MESSAGE = "Sunucuya ulaşılamadı. Bağlantınızı ya da API'nin çalıştığını kontrol edin.";

export class ApiError extends Error {
  constructor({ status, code, message, retryAfter = null, details = null }) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.retryAfter = retryAfter;
    this.details = details;
  }
}

export function formatWait(seconds) {
  if (seconds < 60) return `${seconds} saniye`;
  const minutes = Math.ceil(seconds / 60);
  if (minutes < 60) return `${minutes} dakika`;
  return `${Math.ceil(minutes / 60)} saat`;
}

function parseRetryAfter(value) {
  if (value == null || value === "") return null;
  const seconds = Number(value);
  return Number.isFinite(seconds) && seconds >= 0 ? Math.ceil(seconds) : null;
}

// Build an ApiError from a failed response. ``body`` is the parsed JSON (or null) and
// ``retryAfterHeader`` the raw Retry-After header. ``context.login`` marks the login
// request, where 401 means wrong credentials rather than an expired session.
export function toApiError(status, body, retryAfterHeader = null, context = {}) {
  const retryAfter = parseRetryAfter(retryAfterHeader);
  let code = null;
  let serverMessage = null;
  let details = null;

  const detail = body && body.detail;
  if (detail && typeof detail === "object" && !Array.isArray(detail)) {
    code = detail.code || null;
    serverMessage = detail.message || null;
    details = detail;
  } else if (Array.isArray(detail)) {
    // FastAPI request validation: a list of {loc, msg, type}.
    code = "REQUEST_INVALID";
    details = detail;
  } else if (body && Array.isArray(body.errors) && body.errors.length) {
    code = body.errors[0].code || null;
    serverMessage = body.errors[0].message || null;
    details = body;
  }

  let message;
  if (context.login && status === 401) {
    message = serverMessage === "Account is deactivated" ? "Bu hesap devre dışı bırakılmış." : "E-posta ya da şifre hatalı.";
  } else if (code && SERVER_MESSAGE_CODES.has(code) && serverMessage) {
    message = serverMessage;
  } else if (code && ERROR_MESSAGES[code]) {
    message = ERROR_MESSAGES[code];
  } else {
    message = STATUS_MESSAGES[status] || `Beklenmeyen bir hata oluştu (HTTP ${status}).`;
  }

  if (status === 429 && retryAfter != null) {
    message += ` ${formatWait(retryAfter)} sonra tekrar deneyin.`;
  }

  return new ApiError({ status, code, message, retryAfter, details });
}
