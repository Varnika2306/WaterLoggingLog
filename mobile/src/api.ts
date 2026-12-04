import {
  AssessQuery,
  AssessResponse,
  HealthResponse,
  MetaResponse,
  MlLiveResponse,
  MlReplayResponse,
} from "./types";

export const DEFAULT_BASE_URL = "http://192.168.1.10:8000";

function cleanUrl(base: string): string {
  return base.trim().replace(/\/+$/, "");
}

async function requestJson<T>(url: string, init?: RequestInit, timeoutMs = 15000): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, { ...init, signal: controller.signal });
    if (!res.ok) {
      let detail = res.statusText;
      try {
        const body = await res.json();
        if (body?.detail) detail = String(body.detail);
      } catch {
        // ignore non-json error bodies
      }
      throw new Error(detail || `HTTP ${res.status}`);
    }
    return (await res.json()) as T;
  } catch (err: any) {
    if (err?.name === "AbortError") {
      throw new Error("Request timed out — check that server.py is running on this IP.");
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

export function fetchHealth(baseUrl: string): Promise<HealthResponse> {
  return requestJson<HealthResponse>(`${cleanUrl(baseUrl)}/api/health`, undefined, 5000);
}

export function fetchMeta(baseUrl: string): Promise<MetaResponse> {
  return requestJson<MetaResponse>(`${cleanUrl(baseUrl)}/api/meta`);
}

export function postAssess(baseUrl: string, query: AssessQuery): Promise<AssessResponse> {
  return requestJson<AssessResponse>(`${cleanUrl(baseUrl)}/api/assess`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(query),
  });
}

export function fetchMlLive(baseUrl: string): Promise<MlLiveResponse> {
  return requestJson<MlLiveResponse>(`${cleanUrl(baseUrl)}/api/ml_live`);
}

export function fetchMlReplay(baseUrl: string, date = "2025-05-19"): Promise<MlReplayResponse> {
  return requestJson<MlReplayResponse>(
    `${cleanUrl(baseUrl)}/api/ml_replay?date=${encodeURIComponent(date)}`
  );
}

export function haversineKm(lat1: number, lon1: number, lat2: number, lon2: number): number {
  const toRad = (d: number) => (d * Math.PI) / 180;
  const R = 6371;
  const dLat = toRad(lat2 - lat1);
  const dLon = toRad(lon2 - lon1);
  const a =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
}
