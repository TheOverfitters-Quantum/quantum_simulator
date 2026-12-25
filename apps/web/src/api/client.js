// Thin fetch wrapper for the platform API.
//
// * Every request goes to API_BASE (default "/api"; Vite in development and nginx in
//   production strip the prefix and forward to the API).
// * A signed-in request carries "Authorization: Bearer <token>".
// * A 401 on a signed-in request means the token expired or was revoked: the auth layer
//   is told (it signs out and sends the user to the login page).
// * Failures become ApiError with a Turkish message (see errors.js); 429 includes the
//   Retry-After wait.
import { ApiError, NETWORK_ERROR_MESSAGE, toApiError } from "./errors.js";

export const API_BASE = (import.meta.env?.VITE_API_BASE || "/api").replace(/\/$/, "");

let getToken = () => null;
let onUnauthorized = () => {};

// Called once by the auth layer.
export function configureClient(options) {
  if (options.getToken) getToken = options.getToken;
  if (options.onUnauthorized) onUnauthorized = options.onUnauthorized;
}

async function parseBody(response) {
  const type = response.headers.get("content-type") || "";
  if (!type.includes("application/json")) return null;
  try {
    return await response.json();
  } catch {
    return null;
  }
}

// ``auth: false`` sends no token (login, health). ``login: true`` marks the login call.
// ``responseType: "blob"`` returns a Blob (PDF reports). ``okStatuses`` lists error
// statuses whose body is still the answer (/readiness is 503 with its checks).
// ``fetchImpl`` is for tests.
export async function request(path, options = {}) {
  const {
    method = "GET", body, auth = true, login = false, responseType = "json", okStatuses = [], signal,
    fetchImpl = globalThis.fetch,
  } = options;
  const headers = { Accept: responseType === "blob" ? "*/*" : "application/json" };
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const token = auth ? getToken() : null;
  if (token) headers.Authorization = `Bearer ${token}`;

  let response;
  try {
    response = await fetchImpl(`${API_BASE}${path}`, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
      signal,
    });
  } catch (err) {
    if (err?.name === "AbortError") throw err;
    throw new ApiError({ status: 0, code: "NETWORK", message: NETWORK_ERROR_MESSAGE });
  }

  if (!response.ok && !okStatuses.includes(response.status)) {
    const data = await parseBody(response);
    const error = toApiError(response.status, data, response.headers.get("retry-after"), { login });
    if (response.status === 401 && token && !login) onUnauthorized(error);
    throw error;
  }
  if (response.status === 204) return null;
  if (responseType === "blob") return response.blob();
  return parseBody(response);
}

export const api = {
  get: (path, options) => request(path, { ...options, method: "GET" }),
  post: (path, body, options) => request(path, { ...options, method: "POST", body }),
  patch: (path, body, options) => request(path, { ...options, method: "PATCH", body }),
};
