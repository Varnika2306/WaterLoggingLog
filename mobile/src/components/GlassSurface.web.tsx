import React, { useEffect, useState } from "react";
import { StyleProp, StyleSheet, View, ViewStyle } from "react-native";
import { ThemePalette } from "../theme";

interface Props {
  theme: ThemePalette;
  style?: StyleProp<ViewStyle>;
  intensity?: number;
  variant?: "regular" | "clear";
  children: React.ReactNode;
}

/**
 * Browser version of GlassSurface: a real CSS frosted-glass layer (backdrop-filter),
 * with an opaque fallback when the user asks for reduced transparency.
 * iOS and Android keep using GlassSurface.tsx (expo-blur).
 */
export default function GlassSurface({ theme, style, variant = "regular", children }: Props) {
  const [reduceTransparency, setReduceTransparency] = useState(
    () =>
      typeof window !== "undefined" &&
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-transparency: reduce)").matches,
  );

  useEffect(() => {
    if (typeof window === "undefined" || !window.matchMedia) return;
    const mq = window.matchMedia("(prefers-reduced-transparency: reduce)");
    const onChange = (e: MediaQueryListEvent) => setReduceTransparency(e.matches);
    mq.addEventListener?.("change", onChange);
    return () => mq.removeEventListener?.("change", onChange);
  }, []);

  if (reduceTransparency) {
    return (
      <View style={[styles.base, { backgroundColor: theme.surface, borderColor: theme.border }, style]}>
        {children}
      </View>
    );
  }

  const isClear = variant === "clear";
  const fill = theme.isDark
    ? isClear
      ? "rgba(28,28,30,0.40)"
      : "rgba(28,28,30,0.58)"
    : isClear
    ? "rgba(255,255,255,0.42)"
    : "rgba(255,255,255,0.62)";
  const edge = theme.isDark ? "rgba(255,255,255,0.16)" : "rgba(255,255,255,0.55)";
  const sheen = theme.isDark ? "rgba(255,255,255,0.22)" : "rgba(255,255,255,0.85)";
  const blur = "blur(24px) saturate(1.4)";
  // backdropFilter is a web-only style, so it is not in React Native's ViewStyle type.
  const glass = { backdropFilter: blur, WebkitBackdropFilter: blur } as unknown as ViewStyle;

  return (
    <View style={[styles.base, { backgroundColor: fill, borderColor: edge, borderTopColor: sheen }, glass, style]}>
      <View pointerEvents="none" style={[styles.topSheen, { backgroundColor: sheen }]} />
      {children}
    </View>
  );
}

const styles = StyleSheet.create({
  base: {
    overflow: "hidden",
    borderWidth: 1,
    shadowColor: "#000",
    shadowOffset: { width: 0, height: 8 },
    shadowOpacity: 0.14,
    shadowRadius: 20,
  },
  topSheen: {
    position: "absolute",
    top: 0,
    left: 16,
    right: 16,
    height: StyleSheet.hairlineWidth,
    opacity: 0.75,
  },
});
