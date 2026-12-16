import React, { forwardRef, useImperativeHandle, useRef } from "react";
import { StyleSheet, Text, View } from "react-native";
import MapView, { Circle, Marker, Polyline } from "react-native-maps";
import type {
  MapCanvasHandle,
  MapCanvasProps,
} from "./MapCanvas.types";

function colorWithOpacity(color: string, opacity?: number): string {
  if (opacity === undefined || opacity >= 1) return color;
  const match = /^#([\da-f]{6})$/i.exec(color);
  if (!match) return color;
  const hex = match[1];
  const red = parseInt(hex.slice(0, 2), 16);
  const green = parseInt(hex.slice(2, 4), 16);
  const blue = parseInt(hex.slice(4, 6), 16);
  const alpha = Math.max(0, Math.min(1, opacity));
  return `rgba(${red}, ${green}, ${blue}, ${alpha})`;
}

const MapCanvas = forwardRef<MapCanvasHandle, MapCanvasProps>(function MapCanvas(
  props,
  ref,
) {
  const mapRef = useRef<MapView>(null);

  useImperativeHandle(ref, () => ({
    animateToRegion: (region, duration) => mapRef.current?.animateToRegion(region, duration),
    fitToCoordinates: (coordinates, options) =>
      mapRef.current?.fitToCoordinates(coordinates, options),
    setCamera: (camera) => mapRef.current?.setCamera(camera),
    animateCamera: (camera, options) => mapRef.current?.animateCamera(camera, options),
  }));

  return (
    <MapView
      ref={mapRef}
      style={[StyleSheet.absoluteFill, props.style]}
      initialRegion={props.initialRegion}
      userInterfaceStyle={props.isDark ? "dark" : "light"}
      onPanDrag={props.onPanDrag}
      onRegionChangeComplete={props.onRegionChangeComplete}
      onPress={(event) => {
        const { latitude, longitude } = event.nativeEvent.coordinate;
        props.onPress({ latitude, longitude });
      }}
      onLongPress={(event) => {
        const { latitude, longitude } = event.nativeEvent.coordinate;
        props.onLongPress({ latitude, longitude });
      }}
    >
      {props.circles.map((circle) => (
        <Circle
          key={circle.id}
          center={circle.center}
          radius={circle.radius}
          strokeColor={circle.strokeColor}
          fillColor={circle.fillColor}
          strokeWidth={circle.strokeWidth}
        />
      ))}
      {props.lines.map((line) => (
        <Polyline
          key={line.id}
          coordinates={line.coordinates}
          strokeColor={colorWithOpacity(line.color, line.opacity)}
          strokeWidth={line.width}
          lineCap="round"
          lineJoin="round"
          lineDashPattern={line.dashPattern}
          tappable={Boolean(line.onPress)}
          onPress={line.onPress}
        />
      ))}
      {props.markers.map((marker) => (
        <Marker
          key={marker.id}
          coordinate={marker.coordinate}
          title={marker.title}
          description={marker.description}
          anchor={{
            x: 0.5,
            y: marker.kind === "live" || marker.endpointRole === "start" ? 0.5 : 1,
          }}
          tracksViewChanges={false}
          zIndex={marker.kind === "live" ? 20 : marker.kind === "endpoint" ? 10 : 1}
        >
          <MapMarkerView marker={marker} />
        </Marker>
      ))}
      {props.bubbles.map((bubble) => (
        <Marker
          key={bubble.id}
          coordinate={bubble.coordinate}
          anchor={{ x: 0.5, y: 0.5 }}
          tracksViewChanges={false}
          onPress={bubble.onPress}
        >
          <View
            style={[
              styles.bubble,
              {
                backgroundColor: bubble.color,
                borderColor: bubble.borderColor,
                borderWidth: bubble.selected ? 0 : 1,
              },
            ]}
          >
            <Text style={[styles.bubbleMinutes, { color: bubble.textColor }]}>
              {bubble.minutes} min
            </Text>
            <Text style={[styles.bubbleLabel, { color: bubble.textColor }]}>{bubble.label}</Text>
          </View>
        </Marker>
      ))}
    </MapView>
  );
});

function MapMarkerView({ marker }: { marker: MapCanvasProps["markers"][number] }) {
  if (marker.kind === "live") {
    return (
      <View style={styles.liveHalo}>
        <View style={[styles.liveCore, { backgroundColor: marker.color }]} />
      </View>
    );
  }
  if (marker.kind === "endpoint") {
    if (marker.endpointRole === "start") {
      return (
        <View style={[styles.startMarker, { backgroundColor: marker.color }]}>
          <View style={styles.startMarkerCore} />
        </View>
      );
    }
    return (
      <View style={styles.endpointWrap}>
        <View style={[styles.endpointHead, { backgroundColor: marker.color }]}>
          <View style={styles.endpointCore} />
        </View>
        <View style={[styles.endpointTip, { borderTopColor: marker.color }]} />
        <View style={styles.endpointShadow} />
      </View>
    );
  }
  return (
    <View style={styles.hotspotWrap}>
      <View style={[styles.hotspotHead, { backgroundColor: marker.color }]}>
        <Text style={styles.hotspotLabel}>{marker.label}</Text>
      </View>
      <View style={styles.hotspotShadow} />
    </View>
  );
}

const styles = StyleSheet.create({
  bubble: {
    paddingHorizontal: 10,
    paddingVertical: 5,
    borderRadius: 10,
    shadowColor: "#000",
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.18,
    shadowRadius: 4,
    elevation: 3,
  },
  bubbleMinutes: { fontSize: 13, fontWeight: "700" },
  bubbleLabel: { fontSize: 11, fontWeight: "500" },
  hotspotWrap: { alignItems: "center", paddingBottom: 2 },
  hotspotHead: {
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
  hotspotLabel: { color: "#fff", fontSize: 12, fontWeight: "800" },
  hotspotShadow: {
    width: 10,
    height: 4,
    borderRadius: 5,
    backgroundColor: "rgba(0,0,0,0.28)",
    marginTop: 3,
  },
  startMarker: {
    width: 18,
    height: 18,
    borderRadius: 9,
    borderWidth: 2.5,
    borderColor: "#fff",
    alignItems: "center",
    justifyContent: "center",
    shadowColor: "#000",
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.3,
    shadowRadius: 3,
    elevation: 5,
  },
  startMarkerCore: {
    width: 5,
    height: 5,
    borderRadius: 3,
    backgroundColor: "#fff",
  },
  endpointWrap: { alignItems: "center", paddingBottom: 2 },
  endpointHead: {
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
  endpointCore: {
    width: 9,
    height: 9,
    borderRadius: 5,
    backgroundColor: "#fff",
  },
  endpointTip: {
    width: 0,
    height: 0,
    borderLeftWidth: 5,
    borderRightWidth: 5,
    borderTopWidth: 6,
    borderLeftColor: "transparent",
    borderRightColor: "transparent",
    marginTop: -2,
  },
  endpointShadow: {
    width: 14,
    height: 5,
    borderRadius: 7,
    backgroundColor: "rgba(0,0,0,0.3)",
    marginTop: 2,
  },
  liveHalo: {
    width: 48,
    height: 48,
    borderRadius: 24,
    backgroundColor: "rgba(0,122,255,0.28)",
    alignItems: "center",
    justifyContent: "center",
  },
  liveCore: {
    width: 22,
    height: 22,
    borderRadius: 11,
    borderWidth: 3.5,
    borderColor: "#fff",
    shadowColor: "#000",
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.35,
    shadowRadius: 4,
    elevation: 6,
  },
});

export default MapCanvas;
