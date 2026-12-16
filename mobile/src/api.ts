import { NativeModules, Platform } from "react-native";
import {
  AssessQuery,
  AssessResponse,
  GeoResult,
  HealthResponse,
  LiveTrafficResponse,
  MetaResponse,
  MlLiveResponse,
  MlReplayResponse,
  NavStepRequest,
  NavStepResponse,
} from "./types";

const ENV_API_URL =
  typeof process !== "undefined" ? process.env?.EXPO_PUBLIC_API_URL?.trim().replace(/\/+$/, "") : "";

export const FALLBACK_BASE_URL = ENV_API_URL || "http://192.168.1.10:8000";

// Ports the Expo dev server uses for the web build. There the API is on port 8000 of the same host.
const EXPO_DEV_PORTS = new Set(["8081", "8082", "19006"]);

function detectWebUrl(): string | null {
  if (Platform.OS !== "web" || typeof window === "undefined" || !window.location) return null;
  const { origin, protocol, hostname, port } = window.location;
  if (!hostname || protocol === "file:") return null;
  // Served by server.py (or a tunnel): the page and the API share one origin.
  if (!EXPO_DEV_PORTS.has(port)) return origin;
  // `npx expo start --web`: the page is on the Expo port, the API is on server.py's port.
  return `${protocol}//${hostname}:8000`;
}

function detectExpoHostUrl(): string {
  const web = detectWebUrl();
  if (web) return web;
  try {
    const scriptUrl: string | undefined = NativeModules?.SourceCode?.scriptURL;
    if (scriptUrl) {
      const match = scriptUrl.match(/^https?:\/\/([^:/]+)/i);
      const host = match?.[1];
      if (host && host !== "localhost" && host !== "127.0.0.1" && !host.endsWith(".exp.direct")) {
        return `http://${host}:8000`;
      }
    }
  } catch {
    // ignore if unavailable
  }
  return FALLBACK_BASE_URL;
}

export const DEFAULT_BASE_URL = detectExpoHostUrl();

function cleanUrl(base: string): string {
  const trimmed = base.trim().replace(/\/+$/, "");
  // People type an address without the scheme ("192.168.1.10:8000"). fetch() then reads it as a path
  // on the current site and the server answers "Not Found", which tells the user nothing. Assume http.
  if (!trimmed || /^[a-z][a-z0-9+.-]*:\/\//i.test(trimmed)) return trimmed;
  return `http://${trimmed}`;
}

async function requestJson<T>(url: string, init?: RequestInit, timeoutMs = 45000): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, {
      ...init,
      headers: {
        "bypass-tunnel-reminder": "true",
        ...(init?.headers || {}),
      },
      signal: controller.signal,
    });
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
    const body = await res.text();
    try {
      return JSON.parse(body) as T;
    } catch {
      const contentType = res.headers.get("content-type") || "unknown content type";
      if (body.trimStart().startsWith("<") || contentType.includes("text/html")) {
        throw new Error(
          `The server returned a web page instead of API data for ${url}. Set Backend Engine URL to the server.py address (for Expo web development, use http://<computer-IP>:8000).`
        );
      }
      throw new Error(`The server returned invalid JSON for ${url} (${contentType}).`);
    }
  } catch (err: any) {
    if (err?.name === "AbortError") {
      throw new Error(
        `Timed out reaching ${url}. Check that server.py is running and Windows Firewall allows port 8000.`
      );
    }
    const msg = String(err?.message || "");
    if (/failed to parse url|invalid url/i.test(msg)) {
      throw new Error(`"${url}" is not a valid server address. Use the form http://<laptop-IP>:8000.`);
    }
    // React Native says "Network request failed", browsers say "Failed to fetch" or "Load failed".
    if (/network request failed|failed to fetch|networkerror|load failed|fetch failed/i.test(msg)) {
      throw new Error(
        `Cannot reach ${url}. Check that server.py is running, that the address and port are right, and that phone & laptop are on the same Wi-Fi (or use an HTTPS tunnel URL in Settings).`
      );
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

export function fetchHealth(baseUrl: string): Promise<HealthResponse> {
  return requestJson<HealthResponse>(`${cleanUrl(baseUrl)}/api/health`, undefined, 10000);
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

export function fetchGeocode(baseUrl: string, q: string, limit = 8): Promise<{ results: GeoResult[] }> {
  return requestJson<{ results: GeoResult[] }>(
    `${cleanUrl(baseUrl)}/api/geocode?q=${encodeURIComponent(q)}&limit=${limit}`,
    undefined,
    12000
  );
}

export function fetchReverseGeocode(baseUrl: string, lat: number, lon: number): Promise<GeoResult> {
  return requestJson<GeoResult>(
    `${cleanUrl(baseUrl)}/api/reverse?lat=${encodeURIComponent(String(lat))}&lon=${encodeURIComponent(String(lon))}`,
    undefined,
    8000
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

export function fetchLiveTraffic(baseUrl: string): Promise<LiveTrafficResponse> {
  return requestJson<LiveTrafficResponse>(`${cleanUrl(baseUrl)}/api/traffic/live`, undefined, 10000);
}

export function sendTelemetryPing(
  baseUrl: string,
  payload: {
    session_id: string;
    lat: number;
    lon: number;
    speed_mps?: number;
    heading_deg?: number;
    accuracy_m?: number;
    ts?: number;
  },
): Promise<any> {
  // One anonymous GPS probe: the server snaps it to a road and fuses it into the live traffic map.
  return requestJson<any>(`${cleanUrl(baseUrl)}/api/telemetry/ping`, {
    method: "POST",
    body: JSON.stringify(payload),
  }, 8000);
}

export function controlTrafficSim(
  baseUrl: string,
  payload: {
    action: "start" | "stop" | "inject_preset" | "inject_route" | "clear";
    n_vehicles?: number;
    preset?: string;
    edges?: [number, number, number][];
    speed_kmh?: number;
    label?: string;
  },
): Promise<any> {
  return requestJson<any>(`${cleanUrl(baseUrl)}/api/traffic/sim`, {
    method: "POST",
    body: JSON.stringify(payload),
  }, 15000);
}

export function postNavigationStep(baseUrl: string, payload: NavStepRequest): Promise<NavStepResponse> {
  return requestJson<NavStepResponse>(`${cleanUrl(baseUrl)}/api/navigation/step`, {
    method: "POST",
    body: JSON.stringify(payload),
  }, 15000);
}
