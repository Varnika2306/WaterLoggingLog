import React, { useEffect, useState } from "react";
import { AccessibilityInfo, Platform, StyleProp, StyleSheet, View, ViewStyle } from "react-native";
import { BlurView } from "expo-blur";
import { ThemePalette } from "../theme";

interface Props {
  theme: ThemePalette;
  style?: StyleProp<ViewStyle>;
  intensity?: number;
  children: React.ReactNode;
}

export default function GlassSurface({ theme, style, intensity = 75, children }: Props) {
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

  if (Platform.OS === "ios") {
    return (
      <BlurView
        intensity={intensity}
        tint={theme.isDark ? "dark" : "light"}
        style={[
          styles.base,
          {
            borderColor: theme.glassBorder,
            backgroundColor: theme.isDark ? "rgba(28,28,30,0.55)" : "rgba(255,255,255,0.68)",
          },
          style,
        ]}
      >
        {children}
      </BlurView>
    );
  }
  return (
    <View
      style={[
        styles.base,
        {
          backgroundColor: theme.glassBg,
          borderColor: theme.glassBorder,
        },
        style,
      ]}
    >
      {children}
    </View>
  );
}

const styles = StyleSheet.create({
  base: {
    overflow: "hidden",
    borderWidth: StyleSheet.hairlineWidth,
    shadowColor: "#000",
    shadowOffset: { width: 0, height: 6 },
    shadowOpacity: 0.12,
    shadowRadius: 16,
    elevation: 6,
  },
});
