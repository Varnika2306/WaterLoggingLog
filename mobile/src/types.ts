export type RiskStatus = "red" | "amber" | "green";
export type RiskLevel = "high" | "medium" | "low";
export type AssessMode = "scenario" | "live" | "replay";
export type RiskSource = "physics" | "ml";
export type TrafficPeriod = "current" | "off_peak" | "morning_peak" | "evening_peak";
export type TrafficLevel = "light" | "typical" | "heavy";

export interface Place {
  name: string;
  lat: number;
  lon: number;
}

export interface GeoResult {
  name: string;
  subtitle: string;
  lat: number;
  lon: number;
}

export interface SelectedPlace {
  name: string;
  subtitle?: string;
  lat?: number;
  lon?: number;
  isGps?: boolean;
}

export interface CulvertOption {
  id: string;
  label: string;
}

export interface ReplayDates {
  min: string;
  max: string;
  n_days: number;
  test_auc: number | null;
  test_within_day_auc: number | null;
  flood_days: { date: string; wards_reported: number }[];
}

export interface MetaResponse {
  hotspots: { id: string; name: string; lat: number; lon: number; kind: string }[];
  places: Place[];
  culverts: CulvertOption[];
  bias_factor: number;
  replay: ReplayDates | null;
}

export interface HealthResponse {
  status: string;
  service: string;
  places: number;
}

export interface AssessQuery {
  mode: AssessMode;
  risk_source?: RiskSource;
  ml_day?: number;
  ml_date?: string | null;
  demand?: number;
  traffic_period?: TrafficPeriod;
  traffic_level?: TrafficLevel;
  max_routes?: number;
  max_route_share?: number;
  rain_today?: number;
  rain_later?: number;
  later_day?: number;
  correct_bias?: boolean;
  blockage?: number;
  origin?: string;
  dest?: string;
  origin_coords?: [number, number] | null;
  dest_coords?: [number, number] | null;
  culvert?: string | null; // culvert id from /api/meta, for the what-if
  culvert_blockage?: number; // 0..1
}

export interface RoutePath {
  latlon: [number, number][];
  km: number;
  min: number; // typical traffic for the hour of day
  min_free?: number;
  min_low?: number;
  min_high?: number;
  fuel_l?: number;
  fuel_inr?: number;
  crosses: string[];
  fallback?: boolean;
  extended_detour?: boolean;
  unsafe?: boolean;
  edges?: [number, number, number][];
}

export interface RouteOption extends RoutePath {
  label: string;
  share: number;
  vehicles_per_hour: number;
  traffic_vc?: number;
  congestion_index?: number;
  traffic_status?: RiskStatus;
  min_split: number;
}

export interface RouteSplit {
  demand: number;
  min_all_first: number;
  min_split: number;
  routes_used: number;
  traffic_period?: TrafficPeriod;
  hour?: number;
  traffic_level?: TrafficLevel;
  max_routes?: number;
  max_route_share?: number;
}

export interface HotspotAssessment {
  id: string;
  name: string;
  lat: number;
  lon: number;
  kind: string;
  status: RiskStatus;
  rain: number;
  threshold: number;
  ratio: number;
  bottleneck: string;
  capacity_source: string;
  watch: number[];
  ml?: {
    ward: string;
    level: RiskLevel;
    prob: number;
    times_usual: number;
  } | null;
}

export interface StreetSpot {
  lat: number;
  lon: number;
  ward: string;
  status: "red" | "amber";
  risk?: number;
}

export interface ClearFirstItem {
  label: string;
  threshold_gain_mm_h: number;
  hotspots_helped: string;
  upstream_km2: number;
}

export interface AssessResponse {
  clear_first?: ClearFirstItem[];
  hotspots: HotspotAssessment[];
  counts: { red: number; amber: number; green: number };
  watch_count: number;
  rule_alerts: number;
  route: {
    usual: RoutePath | null;
    usual_crosses_waterlogging: boolean;
    safe: RoutePath | null;
    options: RouteOption[];
    unsafe_options: RouteOption[];
    split: RouteSplit | null;
    inside_red_zone: { start: string | null; end: string | null };
    inside_risk_zone: { start: string | null; end: string | null };
  };
  forecast: {
    factor: number;
    fetched_at: string;
    peak_raw_mm_h: number;
    peak_hotspot: string;
    peak_time: string | null;
    daily_peaks: { day: number; max_mm_h: number }[];
  } | null;
  ml: {
    source: string;
    date: string;
    label?: string;
    model: string;
    high_wards?: number;
    medium_wards?: number;
    street_spots_red?: number;
    street_spots_amber?: number;
  } | null;
  street_spots: StreetSpot[];
}

export interface WardRisk {
  ward: string;
  zone: string;
  prob_stage2: number;
  times_usual?: number;
  risk_level: RiskLevel;
  rain_mm: number;
  rain_3d_mm: number;
  actual_complaint: number | null;
}

export interface MlLiveResponse {
  model: string;
  fetched_at: string;
  days: {
    day: number;
    label: string;
    date: string;
    summary: {
      high_risk_wards: number;
      medium_risk_wards: number;
      max_rain_mm: number;
    };
    wards: WardRisk[];
  }[];
}

export interface MlReplayResponse {
  date: string;
  model: string;
  dates: ReplayDates;
  summary: {
    n_wards: number;
    high_risk_wards: number;
    medium_risk_wards: number;
    actual_flood_wards: number;
    high_wards_reported: number;
    day_auc: number | null;
    city_street_day_auc_combined: number;
  };
  wards: WardRisk[];
}

export interface LiveTrafficSegment {
  edge: [number, number, number];
  latlon: [number, number][];
  ratio: number;
  band: "green" | "amber" | "red" | "standstill";
  speed_kmh: number;
  n_veh: number;
  source: "real" | "sim" | "spillover";
}

export interface LiveTrafficResponse {
  updated_at: number;
  active_vehicles: number;
  real_vehicles: number;
  sim_vehicles: number;
  congested_edges: number;
  segments: LiveTrafficSegment[];
  show_simulate_drive?: boolean;
  simulator?: {
    running: boolean;
    n_vehicles: number;
    active_jams: { key: string; label: string; edges: number; speed_kmh: number }[];
    presets: Record<string, string>;
  };
}

export interface DynamicAlternative {
  id: string;
  label: string;
  edges: [number, number, number][];
  latlon: [number, number][];
  branch_point: [number, number];
  remaining_min: number;
  delta_min: number;
  remaining_km: number;
  avoids_flood?: boolean;
  reason: string;
}

export interface NavStepRequest {
  session_id: string;
  lat: number;
  lon: number;
  speed_mps?: number;
  heading_deg?: number;
  accuracy_m?: number;
  dest_coords: [number, number];
  active_route_edges: [number, number, number][];
  mode: AssessMode;
  risk_source?: RiskSource;
  ml_day?: number;
  ml_date?: string;
  rain_today?: number;
  blockage?: number;
  last_reroute_ts?: number;
  source?: "real" | "sim";
}

export interface SpeedProfileEntry {
  edge: [number, number, number];
  length_m: number;
  seconds: number;
  mps: number;
  km_at_end: number;
}

export interface NavStepResponse {
  status: "on_route" | "reroute_suggested" | "rerouted_off_route" | "no_route";
  on_route: boolean;
  snap_m?: number | null;
  curr_edge_idx?: number;
  remaining_min?: number;
  remaining_km?: number;
  jam_ahead_min?: number;
  flood_ahead?: boolean;
  active_route?: {
    edges: [number, number, number][];
    latlon: [number, number][];
  };
  active_live_segments?: {
    latlon: [number, number][];
    ratio: number;
    band: "amber" | "red" | "standstill";
  }[];
  speed_profile?: SpeedProfileEntry[];
  alternatives: DynamicAlternative[];
  recommended_switch: DynamicAlternative | null;
}
