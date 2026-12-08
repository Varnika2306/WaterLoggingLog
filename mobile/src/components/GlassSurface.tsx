import React, { useEffect, useState } from "react";
import { AccessibilityInfo, Platform, StyleProp, StyleSheet, View, ViewStyle } from "react-native";
import { BlurView } from "expo-blur";
import { ThemePalette } from "../theme";

interface Props {
  theme: ThemePalette;
  style?: StyleProp<ViewStyle>;
  intensity?: number;
  variant?: "regular" | "clear";
  children: React.ReactNode;
}

export default function GlassSurface({
  theme,
  style,
  intensity = 85,
  variant = "regular",
  children,
}: Props) {
  const [reduceTransparency, setReduceTransparency] = useState(false);

  useEffect(() => {
    let mounted = true;
    AccessibilityInfo.isReduceTransparencyEnabled()
      .then((v) => mounted && setReduceTransparency(v))
      .catch(() => {});
    const sub = AccessibilityInfo.addEventListener("reduceTransparencyChanged", setReduceTransparency);
    return () => {
      mounted = false;
      sub?.remove?.();
    };
  }, []);

  if (reduceTransparency) {
    return (
      <View
        style={[
          styles.base,
          {
            backgroundColor: theme.surface,
            borderColor: theme.border,
          },
          style,
        ]}
      >
        {children}
      </View>
    );
  }

  const isClear = variant === "clear";
  const specularTop = theme.isDark ? "rgba(255,255,255,0.22)" : "rgba(255,255,255,0.85)";
  const edgeBorder = theme.isDark ? "rgba(255,255,255,0.16)" : "rgba(255,255,255,0.55)";

  if (Platform.OS === "ios") {
    const iosTint = theme.isDark
      ? isClear
        ? "systemThinMaterialDark"
        : "systemMaterialDark"
      : isClear
      ? "systemThinMaterialLight"
      : "systemMaterialLight";
    const iosFill = theme.isDark
      ? isClear
        ? "rgba(28,28,30,0.16)"
        : "rgba(28,28,30,0.26)"
      : isClear
      ? "rgba(255,255,255,0.12)"
      : "rgba(255,255,255,0.20)";

    return (
      <BlurView
        intensity={intensity}
        tint={iosTint}
        style={[
          styles.base,
          {
            borderColor: edgeBorder,
            borderTopColor: specularTop,
            backgroundColor: iosFill,
          },
          style,
        ]}
      >
        <View pointerEvents="none" style={[styles.topSheen, { backgroundColor: specularTop }]} />
        {children}
      </BlurView>
    );
  }

  // Android 12+ (SDK 31+) uses native RenderEffect blur; older versions fall back cleanly to frosted fill.
  const androidFill = theme.isDark
    ? isClear
      ? "rgba(28,28,30,0.58)"
      : "rgba(28,28,30,0.72)"
    : isClear
    ? "rgba(255,255,255,0.56)"
    : "rgba(255,255,255,0.70)";

  return (
    <BlurView
      intensity={Math.round(intensity * 0.72)}
      blurReductionFactor={4}
      blurMethod="dimezisBlurViewSdk31Plus"
      tint={theme.isDark ? "dark" : "light"}
      style={[
        styles.base,
        {
          backgroundColor: androidFill,
          borderColor: theme.isDark ? "rgba(255,255,255,0.14)" : "rgba(255,255,255,0.65)",
          borderTopColor: specularTop,
        },
        style,
      ]}
    >
      <View pointerEvents="none" style={[styles.topSheen, { backgroundColor: specularTop }]} />
      {children}
    </BlurView>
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
    elevation: 8,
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
