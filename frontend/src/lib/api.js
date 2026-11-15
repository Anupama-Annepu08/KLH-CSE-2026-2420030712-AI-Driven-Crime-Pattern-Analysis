// Thin client for the GARUDA FastAPI backend. All dashboard data flows through here.
export const API_BASE = (import.meta.env.VITE_API_BASE || "http://127.0.0.1:8000").replace(/\/$/, "");

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export function buildQuery(params = {}) {
  const search = new URLSearchParams();
  Object.entries(params).forEach(([key, value]) => {
    if (value === undefined || value === null || value === "") return;
    if (Array.isArray(value)) {
      if (value.length) search.set(key, value.join(","));
      return;
    }
    search.set(key, String(value));
  });
  const text = search.toString();
  return text ? `?${text}` : "";
}

export async function getJson(path, params, { signal } = {}) {
  let response;
  try {
    response = await fetch(`${API_BASE}${path}${buildQuery(params)}`, { signal });
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new ApiError(`Cannot reach the GARUDA API at ${API_BASE}. Is the backend running?`, 0);
  }
  if (!response.ok) throw new ApiError(`API request failed (${response.status}) for ${path}`, response.status);
  const body = await response.json();
  if (body && body.status === "error") throw new ApiError(body.message || "The API reported an error.", 200);
  return body;
}

export async function postJson(path, payload, { signal } = {}) {
  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    });
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new ApiError(`Cannot reach the GARUDA API at ${API_BASE}. Is the backend running?`, 0);
  }
  if (!response.ok) throw new ApiError(`API request failed (${response.status}) for ${path}`, response.status);
  return response.json();
}
