import React, { forwardRef, useImperativeHandle, useRef } from "react";
import { StyleSheet, Text, View } from "react-native";
import MapView, { Circle, Marker, Polyline } from "react-native-maps";
import { Ionicons } from "@expo/vector-icons";
import type { MapCanvasHandle, MapCanvasProps, MapMarker } from "./MapCanvas.types";

/**
 * iOS / Android map. This is the react-native-maps code that used to live in
 * RouteScreen.tsx, moved here unchanged in behaviour.
 */
const MapCanvas = forwardRef<MapCanvasHandle, MapCanvasProps>(function MapCanvas(props, ref) {
  const { theme, lines, circles, markers } = props;
  const mapRef = useRef<MapView>(null);

  useImperativeHandle(ref, () => ({
    fitToCoordinates(coords, padding) {
      if (!mapRef.current || coords.length < 2) return;
      mapRef.current.fitToCoordinates(
        coords.map(([latitude, longitude]) => ({ latitude, longitude })),
        { edgePadding: padding, animated: true }
      );
    },
    focusOn({ lat, lon, heading, reduceMotion }) {
      if (!mapRef.current) return;
      // iOS Apple Maps uses `altitude` (meters) for zoom level; Android Google Maps uses `zoom`.
      // Passing both guarantees proper street-level zoom on iOS and Android.
      const cam = {
        center: { latitude: lat, longitude: lon },
        altitude: 650,
        zoom: 16.5,
        pitch: reduceMotion ? 0 : 45,
        heading: !reduceMotion && heading >= 0 ? heading : 0,
      };
      if (reduceMotion) mapRef.current.setCamera(cam);
      else mapRef.current.animateCamera(cam, { duration: 600 });
    },
    animateToRegion(region, ms) {
      mapRef.current?.animateToRegion(region, ms);
    },
  }));

  const renderMarker = (m: MapMarker) => {
    const common = { coordinate: { latitude: m.lat, longitude: m.lon }, tracksViewChanges: false } as const;
    if (m.kind === "bubble") {
      return (
        <Marker key={m.id} {...common} anchor={{ x: 0.5, y: 0.5 }} onPress={m.onPress}>
          <View
            style={[
              styles.routeBubble,
              m.selected
                ? { backgroundColor: theme.routeSelected }
                : { backgroundColor: theme.surface, borderColor: theme.border, borderWidth: 1 },
            ]}
          >
            <Text style={[styles.routeBubbleMin, { color: m.selected ? "#fff" : theme.text }]}>{m.label}</Text>
            {m.selected && m.sub ? <Text style={styles.routeBubbleSub}>{m.sub}</Text> : null}
          </View>
        </Marker>
      );
    }
    if (m.kind === "hotspot") {
      const pinCol = m.status === "red" ? theme.red : m.status === "amber" ? theme.amber : theme.green;
      return (
        <Marker key={m.id} {...common} anchor={{ x: 0.5, y: 1 }} title={m.title} description={m.description}>
          <View style={styles.floatPinWrap}>
            <View style={[styles.hsPinHead, { backgroundColor: pinCol }]}>
              {m.status === "red" ? (
                <Ionicons name="alert" size={12} color="#fff" />
              ) : m.status === "amber" ? (
                <Ionicons name="warning" size={11} color="#fff" />
              ) : (
                <View style={styles.hsPinInnerDot} />
              )}
            </View>
            <View style={styles.floatPinShadow} />
          </View>
        </Marker>
      );
    }
    if (m.kind === "start" || m.kind === "end") {
      const col = m.kind === "start" ? theme.accent : "#1c1c1e";
      return (
        <Marker key={m.id} {...common} anchor={{ x: 0.5, y: 1 }} title={m.title} zIndex={m.zIndex ?? 10}>
          <View style={styles.floatPinWrap}>
            <View style={[styles.endPinHead, { backgroundColor: col }]}>
              <Text style={styles.endPinTxt}>{m.kind === "start" ? "A" : "B"}</Text>
            </View>
            <View style={[styles.endPinTip, { borderTopColor: col }]} />
            <View style={styles.floatPinShadowLg} />
          </View>
        </Marker>
      );
    }
    return (
      <Marker key={m.id} {...common} anchor={{ x: 0.5, y: 0.5 }} zIndex={m.zIndex ?? 20} title={m.title}>
        <View style={styles.livePuckHalo}>
          <View style={[styles.livePuckCore, { backgroundColor: theme.accent }]} />
        </View>
      </Marker>
    );
  };

  return (
    <MapView
      ref={mapRef}
      style={StyleSheet.absoluteFill}
      initialRegion={props.initialRegion}
      userInterfaceStyle={theme.isDark ? "dark" : "light"}
      onPanDrag={() => props.onUserPan?.()}
      onRegionChangeComplete={(reg) => props.onRegionChangeComplete?.(reg)}
      onPress={(e) => props.onPress?.(e.nativeEvent?.coordinate ?? null)}
      onLongPress={(e) => {
        if (e.nativeEvent?.coordinate) props.onLongPress?.(e.nativeEvent.coordinate);
      }}
    >
      {circles.map((c) => (
        <Circle
          key={c.id}
          center={{ latitude: c.lat, longitude: c.lon }}
          radius={c.radius}
          strokeColor={c.stroke}
          fillColor={c.fill}
          strokeWidth={c.strokeWidth}
        />
      ))}
      {lines.map((l) => (
        <Polyline
          key={l.id}
          coordinates={l.coords.map(([latitude, longitude]) => ({ latitude, longitude }))}
          strokeColor={l.color}
          strokeWidth={l.width}
          lineDashPattern={l.dash}
          tappable={Boolean(l.onPress)}
          onPress={l.onPress}
        />
      ))}
      {markers.map(renderMarker)}
    </MapView>
  );
});

export default MapCanvas;

const styles = StyleSheet.create({
  routeBubble: {
    paddingHorizontal: 10,
    paddingVertical: 5,
    borderRadius: 10,
    shadowColor: "#000",
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.18,
    shadowRadius: 4,
    elevation: 3,
  },
  routeBubbleMin: { fontSize: 13, fontWeight: "700" },
  routeBubbleSub: { fontSize: 11, color: "rgba(255,255,255,0.92)", fontWeight: "500" },
  floatPinWrap: { alignItems: "center", paddingBottom: 2 },
  hsPinHead: {
    width: 22,
    height: 22,
    borderRadius: 11,
    borderWidth: 2,
    borderColor: "#fff",
    alignItems: "center",
    justifyContent: "center",
    shadowColor: "#000",
    shadowOffset: { width: 0, height: 3 },
    shadowOpacity: 0.3,
    shadowRadius: 4,
    elevation: 5,
  },
  hsPinInnerDot: { width: 6, height: 6, borderRadius: 3, backgroundColor: "#fff" },
  floatPinShadow: {
    width: 10,
    height: 4,
    borderRadius: 5,
    backgroundColor: "rgba(0,0,0,0.28)",
    marginTop: 3,
  },
  endPinHead: {
    width: 30,
    height: 30,
    borderRadius: 15,
    borderWidth: 2.5,
    borderColor: "#fff",
    alignItems: "center",
    justifyContent: "center",
    shadowColor: "#000",
    shadowOffset: { width: 0, height: 4 },
    shadowOpacity: 0.32,
    shadowRadius: 5,
    elevation: 6,
  },
  endPinTxt: { color: "#fff", fontSize: 13, fontWeight: "800" },
  endPinTip: {
    width: 0,
    height: 0,
    borderLeftWidth: 5,
    borderRightWidth: 5,
    borderTopWidth: 6,
    borderLeftColor: "transparent",
    borderRightColor: "transparent",
    marginTop: -2,
  },
  floatPinShadowLg: {
    width: 14,
    height: 5,
    borderRadius: 7,
    backgroundColor: "rgba(0,0,0,0.3)",
    marginTop: 2,
  },
  livePuckHalo: {
    width: 34,
    height: 34,
    borderRadius: 17,
    backgroundColor: "rgba(0, 122, 255, 0.22)",
    alignItems: "center",
    justifyContent: "center",
  },
  livePuckCore: {
    width: 16,
    height: 16,
    borderRadius: 8,
    borderWidth: 3,
    borderColor: "#fff",
    shadowColor: "#000",
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.3,
    shadowRadius: 3,
    elevation: 4,
  },
});
