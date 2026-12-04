export interface ThemePalette {
  bg: string;
  surface: string;
  surface2: string;
  text: string;
  muted: string;
  border: string;
  accent: string;
  accentSoft: string;
  red: string;
  amber: string;
  green: string;
  watch: string;
  routeUsual: string;
  routeA: string;
  routeB: string;
  routeC: string;
}

export const LIGHT_THEME: ThemePalette = {
  bg: "#eceff3",
  surface: "#ffffff",
  surface2: "#f4f6f8",
  text: "#111827",
  muted: "#6b7280",
  border: "#d8dee6",
  accent: "#1d4ed8",
  accentSoft: "rgba(29, 78, 216, 0.10)",
  red: "#dc2626",
  amber: "#d97706",
  green: "#15803d",
  watch: "#c2410c",
  routeUsual: "#6b7280",
  routeA: "#15803d",
  routeB: "#2563eb",
  routeC: "#7c3aed",
};

export const DARK_THEME: ThemePalette = {
  bg: "#0d1117",
  surface: "#161b22",
  surface2: "#1f2630",
  text: "#e6edf3",
  muted: "#8b949e",
  border: "#30363d",
  accent: "#58a6ff",
  accentSoft: "rgba(88, 166, 255, 0.14)",
  red: "#f85149",
  amber: "#d29922",
  green: "#3fb950",
  watch: "#f0883e",
  routeUsual: "#8b949e",
  routeA: "#3fb950",
  routeB: "#58a6ff",
  routeC: "#a371f7",
};
