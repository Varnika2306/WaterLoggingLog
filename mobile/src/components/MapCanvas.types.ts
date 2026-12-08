import type { ThemePalette } from "../theme";

export interface MapRegion {
  latitude: number;
  longitude: number;
  latitudeDelta: number;
  longitudeDelta: number;
}

export interface MapCoord {
  latitude: number;
  longitude: number;
}

export interface MapLine {
  id: string;
  coords: [number, number][]; // [lat, lon]
  color: string;
  width: number;
  dash?: number[];
  onPress?: () => void;
}

export interface MapCircle {
  id: string;
  lat: number;
  lon: number;
  radius: number; // metres
  stroke: string;
  fill: string;
  strokeWidth: number;
}

export type MapMarkerKind = "bubble" | "hotspot" | "start" | "end" | "puck";

export interface MapMarker {
  id: string;
  kind: MapMarkerKind;
  lat: number;
  lon: number;
  selected?: boolean; // bubble
  label?: string; // bubble main text
  sub?: string; // bubble second line
  status?: "red" | "amber" | "green"; // hotspot
  title?: string;
  description?: string;
  zIndex?: number;
  onPress?: () => void;
}

export interface MapCamera {
  lat: number;
  lon: number;
  heading: number;
  reduceMotion: boolean;
}

export interface MapEdgePadding {
  top: number;
  right: number;
  bottom: number;
  left: number;
}

export interface MapCanvasHandle {
  fitToCoordinates(coords: [number, number][], padding: MapEdgePadding): void;
  focusOn(cam: MapCamera): void;
  animateToRegion(region: MapRegion, durationMs: number): void;
}

/** Desktop-only data layers. The native map ignores these. */
export interface MapOverlays {
  baseUrl: string;
  drains: boolean;
  wards: boolean;
  /** ward name -> "high" | "medium" | "low" (from /api/ml_replay or /api/ml_live) */
  wardLevels: Record<string, "high" | "medium" | "low">;
  /** culvert segment ids to highlight as blocked (what-if), optional */
  blockedCulvert?: string | null;
}

export interface MapCanvasProps {
  theme: ThemePalette;
  initialRegion: MapRegion;
  lines: MapLine[];
  circles: MapCircle[];
  markers: MapMarker[];
  overlays?: MapOverlays;
  onUserPan?: () => void;
  onRegionChangeComplete?: (region: MapRegion) => void;
  onPress?: (coord: MapCoord | null) => void;
  onLongPress?: (coord: MapCoord) => void;
}
