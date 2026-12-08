export interface ThemePalette {
  isDark: boolean;
  bg: string;
  surface: string;
  surface2: string;
  glassBg: string;
  glassBorder: string;
  insetBg: string;
  text: string;
  muted: string;
  border: string;
  accent: string;
  accentSoft: string;
  goGreen: string;
  red: string;
  amber: string;
  green: string;
  watch: string;
  routeUsual: string;
  routeSelected: string;
  routeAlt: string;
  routeA: string;
  routeB: string;
  routeC: string;
}

export const LIGHT_THEME: ThemePalette = {
  isDark: false,
  bg: "#f2f2f7",
  surface: "#ffffff",
  surface2: "#f2f2f7",
  glassBg: "rgba(255, 255, 255, 0.88)",
  glassBorder: "rgba(0, 0, 0, 0.07)",
  insetBg: "rgba(118, 118, 128, 0.11)",
  text: "#1c1c1e",
  muted: "#6e6e73",
  border: "rgba(60, 60, 67, 0.12)",
  accent: "#007aff",
  accentSoft: "rgba(0, 122, 255, 0.12)",
  goGreen: "#34c759",
  red: "#ff3b30",
  amber: "#ff9500",
  green: "#28cd41",
  watch: "#ff6b00",
  routeUsual: "#8e8e93",
  routeSelected: "#007aff",
  routeAlt: "#7cb7ff",
  routeA: "#007aff",
  routeB: "#5ac8fa",
  routeC: "#5856d6",
};

export const DARK_THEME: ThemePalette = {
  isDark: true,
  bg: "#000000",
  surface: "#1c1c1e",
  surface2: "#2c2c2e",
  glassBg: "rgba(28, 28, 30, 0.88)",
  glassBorder: "rgba(255, 255, 255, 0.12)",
  insetBg: "rgba(118, 118, 128, 0.24)",
  text: "#f2f2f7",
  muted: "#98989d",
  border: "rgba(255, 255, 255, 0.12)",
  accent: "#0a84ff",
  accentSoft: "rgba(10, 132, 255, 0.20)",
  goGreen: "#30d158",
  red: "#ff453a",
  amber: "#ff9f0a",
  green: "#30d158",
  watch: "#ff9f0a",
  routeUsual: "#8e8e93",
  routeSelected: "#0a84ff",
  routeAlt: "#409cff",
  routeA: "#0a84ff",
  routeB: "#64d2ff",
  routeC: "#bf5af2",
};
