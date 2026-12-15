import type { StyleProp, ViewStyle } from "react-native";

export interface MapPoint {
  latitude: number;
  longitude: number;
}

export interface MapRegion extends MapPoint {
  latitudeDelta: number;
  longitudeDelta: number;
}

export interface MapCamera {
  center: MapPoint;
  altitude?: number;
  zoom?: number;
  pitch?: number;
  heading?: number;
}

export interface MapCircleOverlay {
  id: string;
  center: MapPoint;
  radius: number;
  strokeColor: string;
  fillColor: string;
  strokeWidth: number;
}

export interface MapLineOverlay {
  id: string;
  coordinates: MapPoint[];
  color: string;
  width: number;
  opacity?: number;
  dashPattern?: number[];
  onPress?: () => void;
}

export interface MapMarkerOverlay {
  id: string;
  coordinate: MapPoint;
  kind: "hotspot" | "endpoint" | "live";
  endpointRole?: "start" | "destination";
  color: string;
  label: string;
  title: string;
  description?: string;
}

export interface MapBubbleOverlay {
  id: string;
  coordinate: MapPoint;
  minutes: number;
  label: string;
  selected: boolean;
  color: string;
  textColor: string;
  borderColor: string;
  onPress: () => void;
}

export interface MapCanvasHandle {
  animateToRegion(region: MapRegion, duration?: number): void;
  fitToCoordinates(
    coordinates: MapPoint[],
    options: {
      edgePadding: { top: number; right: number; bottom: number; left: number };
      animated: boolean;
    },
  ): void;
  setCamera(camera: MapCamera): void;
  animateCamera(camera: MapCamera, options?: { duration?: number }): void;
}

export interface MapCanvasProps {
  initialRegion: MapRegion;
  isDark: boolean;
  style?: StyleProp<ViewStyle>;
  circles: MapCircleOverlay[];
  lines: MapLineOverlay[];
  markers: MapMarkerOverlay[];
  bubbles: MapBubbleOverlay[];
  onPanDrag: () => void;
  onRegionChangeComplete: (region: MapRegion) => void;
  onPress: (coordinate: MapPoint) => void;
  onLongPress: (coordinate: MapPoint) => void;
}
