import React, { forwardRef, useEffect, useImperativeHandle, useRef } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import type {
  MapCanvasHandle,
  MapCanvasProps,
  MapMarker,
  MapRegion,
} from "./MapCanvas.types";

/**
 * Browser map (Leaflet + OpenStreetMap tiles). Same props as the native map, so
 * RouteScreen does not care which one it got. Data layers (drains, wards) are
 * added in a later commit.
 */

const TILE_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png";
const STYLE_ID = "wl-map-style";

function esc(s: string | undefined): string {
  return (s ?? "").replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
}

function ensureStyle() {
  if (typeof document === "undefined" || document.getElementById(STYLE_ID)) return;
  const el = document.createElement("style");
  el.id = STYLE_ID;
  el.textContent = `
    .wl-map .leaflet-container { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #e8e8ed; }
    .wl-map.wl-dark .leaflet-tile-pane { filter: invert(1) hue-rotate(180deg) brightness(0.95) contrast(0.9); }
    .wl-map.wl-dark .leaflet-container { background: #1c1c1e; }
    .wl-divicon { background: transparent; border: 0; }
    .wl-bubble { display: inline-block; transform: translate(-50%, -50%); padding: 5px 10px; border-radius: 10px; font-weight: 700; font-size: 13px; white-space: nowrap; text-align: left; box-shadow: 0 2px 6px rgba(0,0,0,.22); cursor: pointer; line-height: 1.2; }
    .wl-bubble small { display: block; font-size: 11px; font-weight: 500; opacity: .92; }
    .wl-pin { position: absolute; transform: translate(-50%, -100%); display: flex; flex-direction: column; align-items: center; cursor: pointer; }
    .wl-pin .head { display: flex; align-items: center; justify-content: center; color: #fff; font-weight: 800; border: 2px solid #fff; border-radius: 50%; box-shadow: 0 3px 6px rgba(0,0,0,.32); }
    .wl-pin .tip { width: 0; height: 0; border-left: 5px solid transparent; border-right: 5px solid transparent; border-top: 6px solid; margin-top: -2px; }
    .wl-pin .shadow { width: 12px; height: 4px; border-radius: 6px; background: rgba(0,0,0,.3); margin-top: 2px; }
    .wl-puck { position: absolute; transform: translate(-50%, -50%); width: 34px; height: 34px; border-radius: 50%; background: rgba(0,122,255,.22); display: flex; align-items: center; justify-content: center; }
    .wl-puck i { width: 16px; height: 16px; border-radius: 50%; border: 3px solid #fff; box-shadow: 0 2px 4px rgba(0,0,0,.3); }
  `;
  document.head.appendChild(el);
}

function markerHtml(m: MapMarker, theme: MapCanvasProps["theme"]): string {
  if (m.kind === "bubble") {
    const bg = m.selected ? theme.routeSelected : theme.surface;
    const fg = m.selected ? "#fff" : theme.text;
    const border = m.selected ? "none" : `1px solid ${theme.border}`;
    const sub = m.selected && m.sub ? `<small>${esc(m.sub)}</small>` : "";
    return `<div class="wl-bubble" style="background:${bg};color:${fg};border:${border}">${esc(m.label)}${sub}</div>`;
  }
  if (m.kind === "hotspot") {
    const col = m.status === "red" ? theme.red : m.status === "amber" ? theme.amber : theme.green;
    // Colour-blind safe: shape differs per status (! / triangle / dot)
    const glyph = m.status === "red" ? "!" : m.status === "amber" ? "&#9650;" : "&#9679;";
    const size = m.status === "green" ? 9 : 12;
    return `<div class="wl-pin"><div class="head" style="width:22px;height:22px;background:${col};font-size:${size}px">${glyph}</div><div class="shadow"></div></div>`;
  }
  if (m.kind === "start" || m.kind === "end") {
    const col = m.kind === "start" ? theme.accent : "#1c1c1e";
    return `<div class="wl-pin"><div class="head" style="width:30px;height:30px;background:${col};font-size:13px;border-width:2.5px">${m.kind === "start" ? "A" : "B"}</div><div class="tip" style="border-top-color:${col}"></div><div class="shadow"></div></div>`;
  }
  return `<div class="wl-puck"><i style="background:${theme.accent}"></i></div>`;
}

const MapCanvas = forwardRef<MapCanvasHandle, MapCanvasProps>(function MapCanvas(props, ref) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const dataRef = useRef<L.LayerGroup | null>(null);
  const overlayRef = useRef<L.LayerGroup | null>(null);
  const propsRef = useRef(props);
  propsRef.current = props;

  useImperativeHandle(ref, () => ({
    fitToCoordinates(coords, pad) {
      const map = mapRef.current;
      if (!map || coords.length < 2) return;
      map.fitBounds(L.latLngBounds(coords.map(([a, b]) => L.latLng(a, b))), {
        paddingTopLeft: [pad.left, pad.top],
        paddingBottomRight: [pad.right, pad.bottom],
        animate: true,
        maxZoom: 17,
      });
    },
    focusOn({ lat, lon, reduceMotion }) {
      const map = mapRef.current;
      if (!map) return;
      if (reduceMotion) map.setView([lat, lon], 16, { animate: false });
      else map.flyTo([lat, lon], 16, { duration: 0.6 });
    },
    animateToRegion(region, ms) {
      const map = mapRef.current;
      if (!map) return;
      const b = L.latLngBounds(
        [region.latitude - region.latitudeDelta / 2, region.longitude - region.longitudeDelta / 2],
        [region.latitude + region.latitudeDelta / 2, region.longitude + region.longitudeDelta / 2]
      );
      map.flyToBounds(b, { duration: ms / 1000, animate: true });
    },
  }));

  // Create the map once.
  useEffect(() => {
    ensureStyle();
    const host = hostRef.current;
    if (!host || mapRef.current) return;
    const r = propsRef.current.initialRegion;
    const map = L.map(host, { zoomControl: false, attributionControl: false, preferCanvas: true }).setView(
      [r.latitude, r.longitude],
      11
    );
    map.fitBounds([
      [r.latitude - r.latitudeDelta / 2, r.longitude - r.longitudeDelta / 2],
      [r.latitude + r.latitudeDelta / 2, r.longitude + r.longitudeDelta / 2],
    ]);
    L.tileLayer(TILE_URL, {
      maxZoom: 19,
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
    }).addTo(map);
    L.control.attribution({ position: "bottomright", prefix: false }).addTo(map);
    overlayRef.current = L.layerGroup().addTo(map); // under routes and pins
    dataRef.current = L.layerGroup().addTo(map);
    mapRef.current = map;

    const region = (): MapRegion => {
      const b = map.getBounds();
      const c = map.getCenter();
      return {
        latitude: c.lat,
        longitude: c.lng,
        latitudeDelta: b.getNorth() - b.getSouth(),
        longitudeDelta: b.getEast() - b.getWest(),
      };
    };
    map.on("dragstart", () => propsRef.current.onUserPan?.());
    map.on("moveend", () => propsRef.current.onRegionChangeComplete?.(region()));
    map.on("click", (e: L.LeafletMouseEvent) =>
      propsRef.current.onPress?.({ latitude: e.latlng.lat, longitude: e.latlng.lng })
    );
    // Right-click on desktop, long-press on touch screens.
    map.on("contextmenu", (e: L.LeafletMouseEvent) =>
      propsRef.current.onLongPress?.({ latitude: e.latlng.lat, longitude: e.latlng.lng })
    );

    const ro = new ResizeObserver(() => map.invalidateSize());
    ro.observe(host);
    return () => {
      ro.disconnect();
      map.remove();
      mapRef.current = null;
      dataRef.current = null;
      overlayRef.current = null;
    };
  }, []);

  // Desktop data layers: drain network and ward risk polygons.
  const ov = props.overlays;
  useEffect(() => {
    const group = overlayRef.current;
    if (!group || !ov) return;
    let cancelled = false;
    group.clearLayers();
    const base = ov.baseUrl.replace(/\/+$/, "");
    const headers = { "bypass-tunnel-reminder": "true" };
    const get = async (path: string) => {
      const r = await fetch(`${base}${path}`, { headers });
      if (!r.ok) throw new Error(path);
      return r.json();
    };
    (async () => {
      try {
        if (ov.wards) {
          const url = ov.wardMode === "live" ? "/api/ml_live" : "/api/ml_replay?date=2025-05-19";
          const [shapes, ml] = await Promise.all([get("/api/wards"), get(url)]);
          const wardList = ov.wardMode === "live" ? ml.days?.[ov.mlDay]?.wards ?? [] : ml.wards ?? [];
          const level: Record<string, string> = {};
          for (const w of wardList) level[w.ward] = w.risk_level;
          const color: Record<string, string> = { high: "#ff3b30", medium: "#ff9500", low: "#28cd41" };
          if (cancelled) return;
          L.geoJSON(shapes, {
            style: (f) => {
              const c = color[level[f?.properties?.ward]] ?? "#8e8e93";
              return { color: c, weight: 1, fillColor: c, fillOpacity: 0.22 };
            },
            onEachFeature: (f, l) => {
              const lv = level[f.properties?.ward];
              l.bindTooltip(`${esc(String(f.properties?.ward))}${lv ? `: ${lv} risk` : ""}`, { sticky: true });
            },
          }).addTo(group);
        }
        if (ov.drains) {
          const gj = await get("/api/drains");
          if (cancelled) return;
          L.geoJSON(gj, {
            style: (f) => ({
              color: "#007aff",
              weight: 1 + Math.min(Number(f?.properties?.area_km2 || 0), 60) / 16,
              opacity: 0.6,
            }),
            onEachFeature: (f, l) => {
              const area = Number(f.properties?.area_km2 || 0).toFixed(1);
              const culv = f.properties?.culverts ? `<br>Crosses: ${esc(String(f.properties.culverts))}` : "";
              l.bindTooltip(`Upstream ${area} km&sup2;${culv}`, { sticky: true });
            },
          }).addTo(group);
        }
      } catch {
        // Layer data is optional: if the server cannot supply it, the map still works.
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [ov?.baseUrl, ov?.drains, ov?.wards, ov?.wardMode, ov?.mlDay]);

  // Redraw circles, lines and markers whenever they change (small data sets).
  useEffect(() => {
    const group = dataRef.current;
    if (!group) return;
    group.clearLayers();
    const { theme, circles, lines, markers } = props;
    for (const c of circles) {
      L.circle([c.lat, c.lon], {
        radius: c.radius,
        color: c.stroke,
        weight: c.strokeWidth,
        fillColor: c.fill,
        fillOpacity: 1,
        fill: true,
      }).addTo(group);
    }
    for (const l of lines) {
      const pl = L.polyline(l.coords, {
        color: l.color,
        weight: l.width,
        opacity: 0.95,
        dashArray: l.dash ? l.dash.join(" ") : undefined,
        lineCap: "round",
        lineJoin: "round",
      }).addTo(group);
      if (l.onPress) pl.on("click", (e) => { L.DomEvent.stopPropagation(e); l.onPress?.(); });
    }
    for (const m of markers) {
      const mk = L.marker([m.lat, m.lon], {
        icon: L.divIcon({ className: "wl-divicon", html: markerHtml(m, theme), iconSize: [0, 0] }),
        zIndexOffset: (m.zIndex ?? 0) * 100 + (m.kind === "bubble" && m.selected ? 500 : 0),
        keyboard: false,
      }).addTo(group);
      const tip = m.title ? `${esc(m.title)}${m.description ? `<br>${esc(m.description)}` : ""}` : "";
      if (tip) mk.bindTooltip(tip, { direction: "top", offset: [0, -24] });
      if (m.onPress) mk.on("click", (e) => { L.DomEvent.stopPropagation(e); m.onPress?.(); });
    }
  }, [props.lines, props.circles, props.markers, props.theme]);

  return (
    <div
      className={`wl-map${props.theme.isDark ? " wl-dark" : ""}`}
      style={{ position: "absolute", top: 0, right: 0, bottom: 0, left: 0, zIndex: 0 }}
    >
      <div ref={hostRef} style={{ position: "absolute", top: 0, right: 0, bottom: 0, left: 0 }} />
    </div>
  );
});

export default MapCanvas;
