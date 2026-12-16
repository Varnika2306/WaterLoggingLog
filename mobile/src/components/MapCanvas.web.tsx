import React, {
  forwardRef,
  useEffect,
  useImperativeHandle,
  useRef,
} from "react";
import { StyleSheet, View } from "react-native";
import L, { type LayerGroup, type Map as LeafletMap } from "leaflet";
import "leaflet/dist/leaflet.css";
import "../web.css";
import type {
  MapCanvasHandle,
  MapCanvasProps,
  MapPoint,
  MapRegion,
} from "./MapCanvas.types";

const MapCanvas = forwardRef<MapCanvasHandle, MapCanvasProps>(function MapCanvas(
  props,
  ref,
) {
  const containerRef = useRef<HTMLDivElement>(null);
  const mapRef = useRef<LeafletMap | null>(null);
  const circlesRef = useRef<LayerGroup | null>(null);
  const linesRef = useRef<LayerGroup | null>(null);
  const markersRef = useRef<LayerGroup | null>(null);
  const bubblesRef = useRef<LayerGroup | null>(null);
  const callbacksRef = useRef(props);
  const initialRegionRef = useRef(props.initialRegion);
  callbacksRef.current = props;

  useImperativeHandle(ref, () => ({
    animateToRegion: (region, duration) => {
      mapRef.current?.setView(
        [region.latitude, region.longitude],
        zoomForDelta(region.latitudeDelta),
        { animate: true, duration: (duration ?? 300) / 1000 },
      );
    },
    fitToCoordinates: (coordinates, options) => {
      if (!mapRef.current || coordinates.length === 0) return;
      const bounds = L.latLngBounds(coordinates.map(toLatLng));
      mapRef.current.fitBounds(bounds, {
        paddingTopLeft: [options.edgePadding.left, options.edgePadding.top],
        paddingBottomRight: [options.edgePadding.right, options.edgePadding.bottom],
        animate: options.animated,
      });
    },
    setCamera: (camera) => {
      mapRef.current?.setView(
        [camera.center.latitude, camera.center.longitude],
        camera.zoom ?? 16,
        { animate: false },
      );
    },
    animateCamera: (camera, options) => {
      mapRef.current?.setView(
        [camera.center.latitude, camera.center.longitude],
        camera.zoom ?? 16,
        { animate: true, duration: (options?.duration ?? 600) / 1000 },
      );
    },
  }));

  useEffect(() => {
    if (!containerRef.current) return;
    const map = L.map(containerRef.current, {
      zoomControl: true,
      attributionControl: true,
    }).setView(
      [initialRegionRef.current.latitude, initialRegionRef.current.longitude],
      zoomForDelta(initialRegionRef.current.latitudeDelta),
    );
    mapRef.current = map;
    circlesRef.current = L.layerGroup().addTo(map);
    linesRef.current = L.layerGroup().addTo(map);
    markersRef.current = L.layerGroup().addTo(map);
    bubblesRef.current = L.layerGroup().addTo(map);
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 19,
      attribution:
        '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
    }).addTo(map);
    map.getPane("tilePane")?.classList.toggle("map-tiles-dark", callbacksRef.current.isDark);

    const onClick = (event: L.LeafletMouseEvent) => {
      callbacksRef.current.onPress(fromLatLng(event.latlng));
    };
    const onLongPress = (event: L.LeafletMouseEvent) => {
      event.originalEvent.preventDefault();
      callbacksRef.current.onLongPress(fromLatLng(event.latlng));
    };
    const onMoveEnd = () => {
      callbacksRef.current.onRegionChangeComplete(getRegion(map));
    };
    const onDragStart = () => callbacksRef.current.onPanDrag();
    map.on("click", onClick);
    map.on("contextmenu", onLongPress);
    map.on("moveend", onMoveEnd);
    map.on("dragstart", onDragStart);
    const resizeObserver = new ResizeObserver(() => map.invalidateSize());
    resizeObserver.observe(containerRef.current);

    return () => {
      resizeObserver.disconnect();
      map.remove();
      mapRef.current = null;
    };
  }, []);

  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    map.invalidateSize();
    map.getPane("tilePane")?.classList.toggle("map-tiles-dark", props.isDark);
  }, [props.isDark]);

  useEffect(() => {
    const layer = circlesRef.current;
    if (!layer) return;
    layer.clearLayers();
    props.circles.forEach((circle) => {
      L.circle(toLatLng(circle.center), {
        radius: circle.radius,
        color: circle.strokeColor,
        fillColor: circle.fillColor,
        fillOpacity: 1,
        weight: circle.strokeWidth,
        interactive: false,
      }).addTo(layer);
    });
  }, [props.circles]);

  useEffect(() => {
    const layer = linesRef.current;
    if (!layer) return;
    layer.clearLayers();
    props.lines.forEach((line) => {
      const polyline = L.polyline(line.coordinates.map(toLatLng), {
        color: line.color,
        weight: line.width,
        opacity: line.opacity ?? 1,
        dashArray: line.dashPattern?.join(" "),
        lineCap: "round",
      }).addTo(layer);
      if (line.onPress) polyline.on("click", line.onPress);
    });
  }, [props.lines]);

  useEffect(() => {
    const layer = markersRef.current;
    if (!layer) return;
    layer.clearLayers();
    props.markers.forEach((marker) => {
      L.marker(toLatLng(marker.coordinate), {
        icon: markerIcon(marker),
        title: marker.title,
        keyboard: false,
      }).addTo(layer);
    });
  }, [props.markers]);

  useEffect(() => {
    const layer = bubblesRef.current;
    if (!layer) return;
    layer.clearLayers();
    props.bubbles.forEach((bubble) => {
      const content = document.createElement("div");
      content.className = "route-map-bubble";
      content.style.backgroundColor = bubble.color;
      content.style.color = bubble.textColor;
      content.style.borderColor = bubble.borderColor;
      content.style.borderWidth = bubble.selected ? "0" : "1px";

      const minutes = document.createElement("span");
      minutes.textContent = `${bubble.minutes} min`;
      content.appendChild(minutes);
      const label = document.createElement("small");
      label.textContent = bubble.label;
      label.style.color = bubble.textColor;
      content.appendChild(label);

      L.marker(toLatLng(bubble.coordinate), {
        icon: L.divIcon({
          className: "route-map-bubble-icon",
          html: content,
          iconAnchor: [40, 18],
        }),
        keyboard: false,
      })
        .on("click", bubble.onPress)
        .addTo(layer);
    });
  }, [props.bubbles]);

  return (
    <View style={[StyleSheet.absoluteFill, props.style]}>
      <div
        ref={containerRef}
        className="map-canvas-leaflet"
        role="application"
        aria-label="Flood and route map"
      />
    </View>
  );
});

function toLatLng(point: MapPoint): L.LatLngExpression {
  return [point.latitude, point.longitude];
}

function fromLatLng(point: L.LatLng): MapPoint {
  return { latitude: point.lat, longitude: point.lng };
}

function getRegion(map: LeafletMap): MapRegion {
  const bounds = map.getBounds();
  return {
    latitude: map.getCenter().lat,
    longitude: map.getCenter().lng,
    latitudeDelta: bounds.getNorth() - bounds.getSouth(),
    longitudeDelta: bounds.getEast() - bounds.getWest(),
  };
}

function zoomForDelta(latitudeDelta: number): number {
  return Math.max(4, Math.min(18, Math.log2(360 / Math.max(latitudeDelta, 0.0001))));
}

function markerIcon(marker: MapCanvasProps["markers"][number]): L.DivIcon {
  const root = document.createElement("div");
  if (marker.kind === "live") {
    root.className = "live-map-pin";
    const core = document.createElement("span");
    core.style.backgroundColor = marker.color;
    root.appendChild(core);
  } else if (marker.kind === "endpoint") {
    root.className =
      marker.endpointRole === "start" ? "start-map-marker" : "destination-map-pin";
    root.style.backgroundColor = marker.color;
    root.appendChild(document.createElement("span"));
  } else {
    root.className = "hotspot-map-pin";
    root.style.backgroundColor = marker.color;
    root.textContent = marker.label;
  }
  const isStart = marker.kind === "endpoint" && marker.endpointRole === "start";
  const size: [number, number] = isStart
    ? [20, 20]
    : marker.kind === "endpoint"
    ? [32, 40]
    : marker.kind === "live"
    ? [28, 28]
    : [24, 28];
  return L.divIcon({
    className: "map-pin-icon",
    html: root,
    iconSize: size,
    iconAnchor: [size[0] / 2, isStart ? size[1] / 2 : size[1]],
  });
}

export default MapCanvas;
