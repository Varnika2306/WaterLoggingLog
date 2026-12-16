import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  AccessibilityInfo,
  ActivityIndicator,
  Animated,
  KeyboardAvoidingView,
  Modal,
  PanResponder,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  useWindowDimensions,
  Switch,
  Text,
  TextInput,
  View,
} from "react-native";
import * as Location from "expo-location";
import { Ionicons } from "@expo/vector-icons";
import GlassSurface from "../components/GlassSurface";
import MapCanvas from "../components/MapCanvas";
import type {
  MapBubbleOverlay,
  MapCanvasHandle,
  MapCircleOverlay,
  MapLineOverlay,
  MapMarkerOverlay,
  MapPoint,
  MapRegion,
} from "../components/MapCanvas.types";
import {
  controlTrafficSim,
  fetchGeocode,
  fetchLiveTraffic,
  fetchReverseGeocode,
  haversineKm,
  postNavigationStep,
} from "../api";
import {
  AssessMode,
  AssessResponse,
  CulvertOption,
  DynamicAlternative,
  GeoResult,
  LiveTrafficResponse,
  NavStepResponse,
  Place,
  RiskStatus,
  RouteOption,
  SelectedPlace,
  TrafficLevel,
  TrafficPeriod,
} from "../types";
import { ThemePalette } from "../theme";

interface Props {
  theme: ThemePalette;
  baseUrl: string;
  places: Place[];
  culverts: CulvertOption[];
  culvert: string | null;
  onChangeCulvert: (id: string | null) => void;
  blockage: number;
  onChangeBlockage: (v: number) => void;
  culvertBlockage: number;
  onChangeCulvertBlockage: (v: number) => void;
  recentPlaces: GeoResult[];
  assess: AssessResponse | null;
  loading: boolean;
  error: string | null;
  mode: AssessMode;
  onChangeMode: (m: AssessMode) => void;
  mlDay: number;
  onChangeMlDay: (d: number) => void;
  rainToday: number;
  onChangeRainToday: (mm: number) => void;
  demand: number;
  onChangeDemand: (v: number) => void;
  trafficPeriod: TrafficPeriod;
  onChangeTrafficPeriod: (v: TrafficPeriod) => void;
  trafficLevel: TrafficLevel;
  onChangeTrafficLevel: (v: TrafficLevel) => void;
  maxRoutes: number;
  onChangeMaxRoutes: (v: number) => void;
  maxRouteShare: number;
  onChangeMaxRouteShare: (v: number) => void;
  originPlace: SelectedPlace;
  destPlace: SelectedPlace;
  gpsCoords: [number, number] | null;
  onNavigationLocation: (location: { latitude: number; longitude: number }) => void;
  onSelectOrigin: (p: SelectedPlace) => void;
  onSelectDest: (p: SelectedPlace) => void;
  onSwap: () => void;
  onRequestGps: () => void;
  onRetry: () => void;
  showZones: boolean;
  onToggleZones: (v: boolean) => void;
  showStreetSpots: boolean;
  onToggleStreetSpots: (v: boolean) => void;
  darkMode: boolean;
  onToggleDarkMode: (v: boolean) => void;
  onOpenAlerts: () => void;
  onOpenSettings: () => void;
}
const BENGALURU_REGION: MapRegion = {
  latitude: 12.95,
  longitude: 77.62,
  latitudeDelta: 0.16,
  longitudeDelta: 0.16,
};

const DEMAND_LEVELS = [
  { label: "Light", value: 400 },
  { label: "Normal", value: 1200 },
  { label: "Rush", value: 2400 },
];

const RAIN_LEVELS = [0, 30, 50, 75];
const DAY_LABELS = ["Today", "Tomorrow", "+2 days", "+3 days"];
const TRAFFIC_PERIODS: { value: TrafficPeriod; label: string }[] = [
  { value: "current", label: "Current" },
  { value: "off_peak", label: "Off-peak" },
  { value: "morning_peak", label: "AM peak" },
  { value: "evening_peak", label: "PM peak" },
];
const TRAFFIC_LEVELS: { value: TrafficLevel; label: string }[] = [
  { value: "light", label: "Light" },
  { value: "typical", label: "Typical" },
  { value: "heavy", label: "Heavy" },
];
const TRAFFIC_STATUS_LABEL: Record<RiskStatus, string> = {
  green: "Flowing",
  amber: "Busy",
  red: "Congested",
};
const MAX_ROUTE_SHARES = [0.5, 0.7, 0.8, 1];

// Longest gap drawn as a straight dashed line between a chosen point and the route's main road.
const ACCESS_LINE_MAX_KM = 0.15;

function midpoint(latlon: [number, number][]): { latitude: number; longitude: number } | null {
  if (!latlon || latlon.length === 0) return null;
  const pt = latlon[Math.floor(latlon.length / 2)];
  return { latitude: pt[0], longitude: pt[1] };
}

function bearingDeg(lat1: number, lon1: number, lat2: number, lon2: number): number {
  const dLon = ((lon2 - lon1) * Math.PI) / 180;
  const p1 = (lat1 * Math.PI) / 180;
  const p2 = (lat2 * Math.PI) / 180;
  const y = Math.sin(dLon) * Math.cos(p2);
  const x = Math.cos(p1) * Math.sin(p2) - Math.sin(p1) * Math.cos(p2) * Math.cos(dLon);
  return ((Math.atan2(y, x) * 180) / Math.PI + 360) % 360;
}

/** Smoothly interpolate between two compass bearings (degrees 0..360) along the shortest arc. */
function lerpAngle(fromDeg: number, toDeg: number, t: number): number {
  const diff = ((toDeg - fromDeg + 540) % 360) - 180;
  return (fromDeg + diff * t + 360) % 360;
}

/** Shift a point forward by `meters` along `headingDeg` so the navigation camera looks ahead of the dot. */
function offsetPointAlongHeading(
  lat: number,
  lon: number,
  headingDeg: number,
  meters: number,
): { latitude: number; longitude: number } {
  const rad = (headingDeg * Math.PI) / 180;
  const dLat = (meters * Math.cos(rad)) / 111320;
  const dLon = (meters * Math.sin(rad)) / (111320 * Math.max(0.2, Math.cos((lat * Math.PI) / 180)));
  return { latitude: lat + dLat, longitude: lon + dLon };
}

/**
 * Remaining distance (km) along the route polyline from the user's live GPS
 * position to the destination. Returns null if the user is > 0.5 km away from
 * the route (e.g. previewing a remote route) so the UI keeps the full route ETA.
 */
function remainingRouteKm(
  latlon: [number, number][],
  pos: { latitude: number; longitude: number },
): number | null {
  if (!latlon || latlon.length < 2) return null;
  let bestIdx = 0;
  let bestDist = Infinity;
  for (let i = 0; i < latlon.length; i++) {
    const d = haversineKm(pos.latitude, pos.longitude, latlon[i][0], latlon[i][1]);
    if (d < bestDist) {
      bestDist = d;
      bestIdx = i;
    }
  }
  if (bestDist > 0.5) return null;
  const lastIdx = latlon.length - 1;
  if (bestIdx >= lastIdx) {
    return haversineKm(pos.latitude, pos.longitude, latlon[lastIdx][0], latlon[lastIdx][1]);
  }
  let rem = haversineKm(pos.latitude, pos.longitude, latlon[bestIdx + 1][0], latlon[bestIdx + 1][1]);
  for (let i = bestIdx + 1; i < lastIdx; i++) {
    rem += haversineKm(latlon[i][0], latlon[i][1], latlon[i + 1][0], latlon[i + 1][1]);
  }
  return rem;
}

function Stepper({
  theme,
  label,
  value,
  onChange,
}: {
  theme: ThemePalette;
  label: string;
  value: number;
  onChange: (v: number) => void;
}) {
  const step = (d: number) => onChange(Math.round(Math.min(1, Math.max(0, value + d)) * 100) / 100);
  return (
    <View style={{ flexDirection: "row", alignItems: "center", justifyContent: "space-between" }}>
      <Text style={{ color: theme.text, fontSize: 13, fontWeight: "500" }}>{label}</Text>
      <View style={{ flexDirection: "row", alignItems: "center", gap: 10 }}>
        <Pressable
          accessibilityRole="button"
          accessibilityLabel={`Lower ${label}`}
          onPress={() => step(-0.1)}
          style={{ width: 32, height: 32, borderRadius: 16, alignItems: "center", justifyContent: "center", backgroundColor: theme.surface }}
        >
          <Ionicons name="remove" size={16} color={theme.text} />
        </Pressable>
        <Text style={{ color: theme.text, fontSize: 14, fontWeight: "700", minWidth: 40, textAlign: "center" }}>
          {Math.round(value * 100)}%
        </Text>
        <Pressable
          accessibilityRole="button"
          accessibilityLabel={`Raise ${label}`}
          onPress={() => step(0.1)}
          style={{ width: 32, height: 32, borderRadius: 16, alignItems: "center", justifyContent: "center", backgroundColor: theme.surface }}
        >
          <Ionicons name="add" size={16} color={theme.text} />
        </Pressable>
      </View>
    </View>
  );
}

export default function RouteScreen(props: Props) {
  const { theme, places, recentPlaces, assess, loading, error } = props;
  const mapRef = useRef<MapCanvasHandle>(null);
  const currentRegionRef = useRef<MapRegion>(BENGALURU_REGION);
  const { width: screenWidth, height: screenHeight } = useWindowDimensions();
  const wideLayout = screenWidth >= 900;

  const [pickerFor, setPickerFor] = useState<"origin" | "dest" | null>(null);
  const [sheetCollapsed, setSheetCollapsed] = useState(false);
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [activeGo, setActiveGo] = useState(false);
  const activeGoRef = useRef(false);
  const [followUser, setFollowUser] = useState(true);
  const [livePos, setLivePos] = useState<{
    latitude: number;
    longitude: number;
    heading: number;
    speedMps?: number;
  } | null>(null);
  const [showLiveTraffic, setShowLiveTraffic] = useState(true);
  const [liveTraffic, setLiveTraffic] = useState<LiveTrafficResponse | null>(null);
  const [simRunning, setSimRunning] = useState(false);
  const [activeNavRoute, setActiveNavRoute] = useState<{
    latlon: [number, number][];
    edges: [number, number, number][];
  } | null>(null);
  const [navStep, setNavStep] = useState<NavStepResponse | null>(null);
  const [dismissedSwitchId, setDismissedSwitchId] = useState<string | null>(null);
  const [lastRerouteTs, setLastRerouteTs] = useState(0);
  const [simDriving, setSimDriving] = useState(false);
  const [simSpeedKmh, setSimSpeedKmh] = useState(0);
  const [jamHighlightLines, setJamHighlightLines] = useState<[number, number][][]>([]);
  const navSessionIdRef = useRef("");  // set in beginNavigation, one id per trip
  const lastCameraUpdateRef = useRef(0);
  const simCursorRef = useRef<{ segIdx: number; segProgressKm: number; speedMps: number; heading: number }>({
    segIdx: 0,
    segProgressKm: 0,
    speedMps: 10.5,
    heading: 0,
  });
  const livePosRef = useRef(livePos);
  const activeNavRouteRef = useRef(activeNavRoute);
  const navStepRef = useRef(navStep);
  const liveTrafficRef = useRef(liveTraffic);
  // The GPS callback is created once per trip: it reads simDriving through a ref, or turning on the
  // simulated drive mid-trip would not stop real GPS fixes from moving the car back.
  const simDrivingRef = useRef(simDriving);
  useEffect(() => {
    livePosRef.current = livePos;
    activeNavRouteRef.current = activeNavRoute;
    navStepRef.current = navStep;
    liveTrafficRef.current = liveTraffic;
    simDrivingRef.current = simDriving;
  }, [livePos, activeNavRoute, navStep, liveTraffic, simDriving]);
  const lastReroutePosition = useRef<{ latitude: number; longitude: number } | null>(null);

  useEffect(() => {
    activeGoRef.current = activeGo;
  }, [activeGo]);
  const [reduceMotion, setReduceMotion] = useState(() => {
    if (
      Platform.OS !== "web" ||
      typeof window === "undefined" ||
      typeof window.matchMedia !== "function"
    )
      return false;
    return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  });
  const [reduceTransparency, setReduceTransparency] = useState(() => {
    if (
      Platform.OS !== "web" ||
      typeof window === "undefined" ||
      typeof window.matchMedia !== "function"
    )
      return false;
    return window.matchMedia("(prefers-reduced-transparency: reduce)").matches;
  });
  const [layersOpen, setLayersOpen] = useState(false);
  const [drainsOpen, setDrainsOpen] = useState(false);
  const [trafficOpen, setTrafficOpen] = useState(false);

  useEffect(() => {
    if (Platform.OS === "web") {
      if (typeof window === "undefined" || typeof window.matchMedia !== "function") return;
      const motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
      const transparencyQuery = window.matchMedia("(prefers-reduced-transparency: reduce)");
      const onMotionChange = (event: MediaQueryListEvent) => setReduceMotion(event.matches);
      const onTransparencyChange = (event: MediaQueryListEvent) =>
        setReduceTransparency(event.matches);
      motionQuery.addEventListener("change", onMotionChange);
      transparencyQuery.addEventListener("change", onTransparencyChange);
      return () => {
        motionQuery.removeEventListener("change", onMotionChange);
        transparencyQuery.removeEventListener("change", onTransparencyChange);
      };
    }

    let mounted = true;
    if (typeof AccessibilityInfo.isReduceMotionEnabled === "function") {
      AccessibilityInfo.isReduceMotionEnabled()
        .then((v) => mounted && setReduceMotion(v))
        .catch(() => {});
    }
    if (typeof AccessibilityInfo.isReduceTransparencyEnabled === "function") {
      AccessibilityInfo.isReduceTransparencyEnabled()
        .then((v) => mounted && setReduceTransparency(v))
        .catch(() => {});
    }
    const subMotion = AccessibilityInfo.addEventListener("reduceMotionChanged", setReduceMotion);
    const subTrans = AccessibilityInfo.addEventListener("reduceTransparencyChanged", setReduceTransparency);
    return () => {
      mounted = false;
      subMotion?.remove?.();
      subTrans?.remove?.();
    };
  }, []);

  // Single 0..1 spring-driven animation for the directions sheet (1 = expanded, 0 = collapsed).
  const [sheetAnim] = useState(() => new Animated.Value(1));
  const [bodyHeight, setBodyHeight] = useState(360);
  const [isSheetAnimating, setIsSheetAnimating] = useState(false);
  const [sheetGesture] = useState(() => {
    let measuredBodyHeight = 360;
    let isDragging = false;
    let dragStartValue = 1;
    let isCollapsed = false;
    let shouldReduceMotion = reduceMotion;

    const animateTo = (collapse: boolean, velocity = 0) => {
      isCollapsed = collapse;
      setSheetCollapsed(collapse);
      const target = collapse ? 0 : 1;
      if (shouldReduceMotion) {
        sheetAnim.setValue(target);
        setIsSheetAnimating(false);
        return;
      }
      setIsSheetAnimating(true);
      Animated.spring(sheetAnim, {
        toValue: target,
        tension: 68,
        friction: 12,
        velocity,
        useNativeDriver: false,
      }).start(({ finished }) => {
        if (finished) setIsSheetAnimating(false);
      });
    };

    const panResponder = PanResponder.create({
      onStartShouldSetPanResponder: () => false,
      onMoveShouldSetPanResponder: (_, gesture) =>
        Math.abs(gesture.dy) > 5 && Math.abs(gesture.dy) > Math.abs(gesture.dx) * 1.25,
      onMoveShouldSetPanResponderCapture: (_, gesture) =>
        Math.abs(gesture.dy) > 6 && Math.abs(gesture.dy) > Math.abs(gesture.dx) * 1.25,
      onPanResponderTerminationRequest: () => false,
      onPanResponderGrant: () => {
        isDragging = true;
        setIsSheetAnimating(true);
        sheetAnim.stopAnimation((value) => {
          dragStartValue = typeof value === "number" ? value : isCollapsed ? 0 : 1;
        });
      },
      onPanResponderMove: (_, gesture) => {
        const span = Math.max(180, measuredBodyHeight);
        const next = Math.max(0, Math.min(1, dragStartValue - gesture.dy / span));
        sheetAnim.setValue(next);
      },
      onPanResponderRelease: (_, gesture) => {
        isDragging = false;
        const span = Math.max(180, measuredBodyHeight);
        const currentValue = Math.max(0, Math.min(1, dragStartValue - gesture.dy / span));
        const collapse =
          gesture.vy > 0.35
            ? true
            : gesture.vy < -0.35
            ? false
            : currentValue < 0.5;
        animateTo(collapse, -gesture.vy / 120);
      },
      onPanResponderTerminate: () => {
        isDragging = false;
        animateTo(isCollapsed);
      },
    });

    return {
      panResponder,
      toggleCollapsed: (next?: boolean) =>
        animateTo(typeof next === "boolean" ? next : !isCollapsed),
      setReduceMotion: (value: boolean) => {
        shouldReduceMotion = value;
      },
      updateBodyHeight: (height: number) => {
        if (!isDragging && !isCollapsed && height > 40 && Math.abs(height - measuredBodyHeight) > 2) {
          measuredBodyHeight = height;
          setBodyHeight(height);
        }
      },
    };
  });
  const sheetPan = sheetGesture.panResponder;
  const toggleCollapsed = sheetGesture.toggleCollapsed;
  useEffect(() => {
    sheetGesture.setReduceMotion(reduceMotion);
  }, [reduceMotion, sheetGesture]);

  // Live address search state
  const [query, setQuery] = useState("");
  const [searching, setSearching] = useState(false);
  const [searchResults, setSearchResults] = useState<GeoResult[]>([]);
  const [searchErr, setSearchErr] = useState<string | null>(null);
  const openPicker = useCallback((target: "origin" | "dest") => {
    setQuery("");
    setSearchResults([]);
    setSearchErr(null);
    setSearching(false);
    setPickerFor(target);
  }, []);
  const closePicker = useCallback(() => {
    setPickerFor(null);
    setQuery("");
    setSearchResults([]);
    setSearchErr(null);
    setSearching(false);
  }, []);
  const handleSearchQueryChange = (nextQuery: string) => {
    setQuery(nextQuery);
    setSearchErr(null);
    if (nextQuery.trim().length < 2) {
      setSearchResults([]);
      setSearching(false);
    } else {
      setSearching(true);
    }
  };

  // Pin-drop ("Choose on map") state
  const [pinTarget, setPinTarget] = useState<"origin" | "dest" | null>(null);
  const [pinCoords, setPinCoords] = useState({
    latitude: BENGALURU_REGION.latitude,
    longitude: BENGALURU_REGION.longitude,
  });
  const [pinLabel, setPinLabel] = useState("Move map to place pin");
  const [pinSub, setPinSub] = useState("");
  const [reversingPin, setReversingPin] = useState(false);

  useEffect(() => {
    if (Platform.OS !== "web") return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      if (!pickerFor && !pinTarget && !layersOpen) return;
      event.preventDefault();
      event.stopPropagation();
      if (pinTarget) setPinTarget(null);
      else if (pickerFor) closePicker();
      else setLayersOpen(false);
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [closePicker, layersOpen, pickerFor, pinTarget]);

  const usual = assess?.route?.usual ?? null;
  const safe = assess?.route?.safe ?? null;
  const options = assess?.route?.options ?? [];
  const unsafeOptions = assess?.route?.unsafe_options ?? [];
  const displayOptions = options.length > 0 ? options : unsafeOptions;
  const showingUnsafeRoutes = options.length === 0 && unsafeOptions.length > 0;
  const selectedRouteIdx = Math.min(selectedIdx, Math.max(0, displayOptions.length - 1));
  const split = assess?.route?.split ?? null;
  const insideRiskZone = assess?.route?.inside_risk_zone;
  const hasDetour = Boolean(usual && safe && usual.crosses.length > 0);
  const usualCrossesWaterlogging = Boolean(
    assess?.route?.usual_crosses_waterlogging ||
      usual?.crosses.some((crossing) => /\((red|amber)\)/i.test(crossing))
  );
  const activeOption: RouteOption | null = displayOptions[selectedRouteIdx] ?? null;

  useEffect(() => {
    if (!activeGoRef.current) setSelectedIdx(0);
  }, [
    props.originPlace.name,
    props.originPlace.lat,
    props.originPlace.lon,
    props.destPlace.name,
    props.destPlace.lat,
    props.destPlace.lon,
    props.mode,
    props.rainToday,
    props.mlDay,
  ]);

  useEffect(() => {
    if (pickerFor === null) return;
    const q = query.trim();
    if (q.length < 2) return;
    let cancelled = false;
    const t = setTimeout(async () => {
      try {
        const res = await fetchGeocode(props.baseUrl, q, 10);
        if (!cancelled) setSearchResults(res.results);
      } catch (e: any) {
        if (!cancelled) setSearchErr(e?.message || "Search failed");
      } finally {
        if (!cancelled) setSearching(false);
      }
    }, 300);
    return () => {
      cancelled = true;
      clearTimeout(t);
    };
  }, [query, pickerFor, props.baseUrl]);

  const fitRouteOnMap = useCallback((coords: [number, number][], bottomPad: number) => {
    if (!mapRef.current || coords.length < 2) return;
    mapRef.current.fitToCoordinates(
      coords.map(([lat, lon]) => ({ latitude: lat, longitude: lon })),
      {
        edgePadding: wideLayout
          ? { top: 96, right: 96, bottom: 80, left: 430 }
          : { top: 96, right: 44, bottom: bottomPad, left: 44 },
        animated: true,
      },
    );
  }, [wideLayout]);

  const focusCameraOnPoint = useCallback(
    (lat: number, lon: number, heading = 0, durationMs = 500) => {
      // Apple Maps / Google Maps style: shift camera center ~140m ahead along heading
      // so the blue puck sits cleanly in the lower third above the GO bar, facing down the road.
      const center = offsetPointAlongHeading(lat, lon, heading, 140);
      mapRef.current?.animateCamera(
        {
          center,
          ...(Platform.OS === "ios"
            ? { altitude: 780, pitch: 50 }
            : { zoom: 17.2, pitch: 50 }),
          heading,
        },
        { duration: reduceMotion ? 0 : durationMs },
      );
    },
    [reduceMotion],
  );

  const navigationInputsRef = useRef({
    originPlace: props.originPlace,
    safe,
    onNavigationLocation: props.onNavigationLocation,
  });
  useEffect(() => {
    navigationInputsRef.current = {
      originPlace: props.originPlace,
      safe,
      onNavigationLocation: props.onNavigationLocation,
    };
  }, [props.onNavigationLocation, props.originPlace, safe]);

  // Poll live crowdsourced traffic segments every 8s when layer is active
  const refreshLiveTraffic = async () => {
    try {
      const snap = await fetchLiveTraffic(props.baseUrl);
      setLiveTraffic(snap);
      if (snap.simulator) setSimRunning(snap.simulator.running);
    } catch {
      // Ignore transient offline polls
    }
  };

  useEffect(() => {
    if (!showLiveTraffic) return;
    let cancelled = false;
    const poll = async () => {
      try {
        const snap = await fetchLiveTraffic(props.baseUrl);
        if (cancelled) return;
        setLiveTraffic(snap);
        if (snap.simulator) setSimRunning(snap.simulator.running);
      } catch {
        // Ignore transient offline polls
      }
    };
    const first = setTimeout(poll, 0);
    const id = setInterval(poll, 8000);
    return () => {
      cancelled = true;
      clearTimeout(first);
      clearInterval(id);
    };
  }, [showLiveTraffic, props.baseUrl]);

  // Switch active route seamlessly to a dynamic branch-ahead alternative
  const handleSwitchToAlternative = useCallback((alt: DynamicAlternative) => {
    const pos = livePosRef.current;
    let bestIdx = 0;
    if (pos && alt.latlon.length > 1) {
      let bestD = Infinity;
      for (let i = 0; i < alt.latlon.length; i++) {
        const d = haversineKm(pos.latitude, pos.longitude, alt.latlon[i][0], alt.latlon[i][1]);
        if (d < bestD) {
          bestD = d;
          bestIdx = i;
        }
      }
    }
    simCursorRef.current = {
      segIdx: Math.min(bestIdx, Math.max(0, alt.latlon.length - 2)),
      segProgressKm: 0,
      speedMps: simCursorRef.current.speedMps,
      heading: simCursorRef.current.heading,
    };
    setActiveNavRoute({ latlon: alt.latlon, edges: alt.edges });
    setLastRerouteTs(Date.now() / 1000);
    setDismissedSwitchId(null);
    setNavStep((prev) => (prev ? { ...prev, recommended_switch: null, alternatives: [] } : prev));
    refreshLiveTraffic();
  }, []);

  // Start / stop real-time GPS tracking when GO navigation is active
  useEffect(() => {
    if (!activeGo) return;

    const navigationInputs = navigationInputsRef.current;
    // Resolve the trip's true source point (prefer exact GPS/origin coords over arterial snap)
    const srcCoord =
      navigationInputs.originPlace.lat !== undefined && navigationInputs.originPlace.lon !== undefined
        ? { latitude: navigationInputs.originPlace.lat, longitude: navigationInputs.originPlace.lon }
        : navigationInputs.safe && navigationInputs.safe.latlon.length > 0
        ? { latitude: navigationInputs.safe.latlon[0][0], longitude: navigationInputs.safe.latlon[0][1] }
        : null;

    // One anonymous id per trip for the live-traffic engine (start position and camera are set by
    // beginNavigation).
    navSessionIdRef.current = `nav-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;

    let sub: Location.LocationSubscription | null = null;
    let cancelled = false;
    let trackingStarted = Boolean(navigationInputs.originPlace.isGps);
    (async () => {
      try {
        const { status } = await Location.requestForegroundPermissionsAsync();
        if (status !== "granted" || cancelled) return;
        sub = await Location.watchPositionAsync(
          {
            accuracy: Location.Accuracy.BestForNavigation,
            timeInterval: 2000,
            distanceInterval: 5,
          },
          (loc) => {
            if (cancelled || simDrivingRef.current) return;
            const next = {
              latitude: loc.coords.latitude,
              longitude: loc.coords.longitude,
              heading: loc.coords.heading ?? 0,
              speedMps: loc.coords.speed !== null && loc.coords.speed >= 0 ? loc.coords.speed : undefined,
            };
            const nearSource =
              !srcCoord ||
              haversineKm(next.latitude, next.longitude, srcCoord.latitude, srcCoord.longitude) <= 2.0;
            if (trackingStarted || nearSource) {
              trackingStarted = true;
              setLivePos(next);
              // In-trip re-planning is done by the server rerouter (/api/navigation/step, below), which
              // keeps this route and offers Switch / Keep; it is not re-planned from scratch every 150 m.
            }
          }
        );
      } catch {
        // Keep zoomed on source if GPS watch is unavailable
      }
    })();

    return () => {
      cancelled = true;
      sub?.remove();
    };
  }, [activeGo]);

  // Simulated drive along the active route, at the speed the road itself allows.
  // The server sends a per-segment profile for the route (Router.route_profile: the road class's
  // speed cap, the hour's congestion, junction delay, rain, flood and live-traffic penalties), so a
  // highway reads as a highway and a minor road as a minor road. Movement is integrated from real
  // elapsed time with rate-limited acceleration and braking, so the marker neither steps nor stalls.
  const simGeomRef = useRef<{ pts: [number, number][]; segKm: number[]; cumKm: number[] } | null>(null);
  const simLastTickRef = useRef(0);
  useEffect(() => {
    if (!activeGo || !simDriving) return;
    const tickMs = 80;
    const id = setInterval(() => {
      const route = activeNavRouteRef.current;
      const pts = route?.latlon as [number, number][] | undefined;
      if (!pts || pts.length < 2) return;

      if (!simGeomRef.current || simGeomRef.current.pts !== pts) {
        const segKm = pts
          .slice(0, -1)
          .map((p, i) => Math.max(0.001, haversineKm(p[0], p[1], pts[i + 1][0], pts[i + 1][1])));
        const cumKm = [0];
        segKm.forEach((km) => cumKm.push(cumKm[cumKm.length - 1] + km));
        simGeomRef.current = { pts, segKm, cumKm };
      }
      const geom = simGeomRef.current;
      const cur = simCursorRef.current;
      if (cur.segIdx >= pts.length - 1) {
        setSimDriving(false);
        setSimSpeedKmh(0);
        return;
      }

      const nowMs = Date.now();
      const lastMs = simLastTickRef.current || nowMs - tickMs;
      const dt = Math.min(0.5, Math.max(0.02, (nowMs - lastMs) / 1000));
      simLastTickRef.current = nowMs;

      // Speed for the distance already covered on this route, from the server's road profile.
      const alongKm = geom.cumKm[Math.min(cur.segIdx, geom.cumKm.length - 1)] + cur.segProgressKm;
      const step = navStepRef.current;
      const profile = step?.speed_profile;
      let targetMps: number;
      if (profile && profile.length > 0) {
        targetMps = profile[profile.length - 1].mps;
        for (const seg of profile) {
          if (alongKm <= seg.km_at_end + 1e-6) {
            targetMps = seg.mps;
            break;
          }
        }
      } else if (step?.remaining_km && step.remaining_min && step.remaining_min > 0) {
        targetMps = (step.remaining_km * 1000) / (step.remaining_min * 60);
      } else {
        targetMps = 10.8;
      }
      targetMps = Math.max(0.5, targetMps);

      // Slow for genuinely sharp turns, so the car does not take a corner at highway speed.
      if (cur.segIdx + 2 < pts.length) {
        const pA = pts[cur.segIdx];
        const pB = pts[cur.segIdx + 1];
        const b1 = bearingDeg(pA[0], pA[1], pB[0], pB[1]);
        const b2 = bearingDeg(pB[0], pB[1], pts[cur.segIdx + 2][0], pts[cur.segIdx + 2][1]);
        const turnDeg = Math.abs(((b2 - b1 + 540) % 360) - 180);
        if (turnDeg > 55) targetMps = Math.min(targetMps, 7.5);
      }

      // Rate-limited acceleration and braking instead of a per-tick fraction of the gap.
      const dv = targetMps - cur.speedMps;
      const rate = dv >= 0 ? 2.0 : 3.5; // m/s^2
      cur.speedMps = Math.max(0.8, cur.speedMps + Math.max(-rate * dt, Math.min(rate * dt, dv)));

      cur.segProgressKm += (cur.speedMps * dt) / 1000;
      while (cur.segIdx < geom.segKm.length && cur.segProgressKm >= geom.segKm[cur.segIdx]) {
        cur.segProgressKm -= geom.segKm[cur.segIdx];
        cur.segIdx += 1;
      }
      if (cur.segIdx >= pts.length - 1) {
        const endPt = pts[pts.length - 1];
        setLivePos({ latitude: endPt[0], longitude: endPt[1], heading: cur.heading, speedMps: 0 });
        setSimDriving(false);
        setSimSpeedKmh(0);
        return;
      }

      const nA = pts[cur.segIdx];
      const nB = pts[Math.min(cur.segIdx + 1, pts.length - 1)];
      const nSegKm = Math.max(0.001, haversineKm(nA[0], nA[1], nB[0], nB[1]));
      const frac = Math.min(1, cur.segProgressKm / nSegKm);
      const lat = nA[0] + (nB[0] - nA[0]) * frac;
      const lon = nA[1] + (nB[1] - nA[1]) * frac;
      const rawHeading = bearingDeg(nA[0], nA[1], nB[0], nB[1]);
      cur.heading = lerpAngle(cur.heading, rawHeading, 0.22);
      setSimSpeedKmh(Math.round(cur.speedMps * 3.6));
      setLivePos({ latitude: lat, longitude: lon, heading: cur.heading, speedMps: cur.speedMps });
    }, tickMs);

    return () => clearInterval(id);
  }, [activeGo, simDriving]);

  // Step-by-step rolling-horizon dynamic rerouter (polls /api/navigation/step every 4s in GO mode)
  useEffect(() => {
    if (!activeGo) return;
    let cancelled = false;

    const runStep = async () => {
      const pos = livePosRef.current;
      const navRoute = activeNavRouteRef.current;
      const destLat = props.destPlace.lat ?? navRoute?.latlon[navRoute.latlon.length - 1]?.[0];
      const destLon = props.destPlace.lon ?? navRoute?.latlon[navRoute.latlon.length - 1]?.[1];
      if (!pos || !navRoute || destLat === undefined || destLon === undefined) return;
      try {
        const res = await postNavigationStep(props.baseUrl, {
          session_id: navSessionIdRef.current,
          lat: pos.latitude,
          lon: pos.longitude,
          speed_mps: pos.speedMps,
          heading_deg: pos.heading,
          accuracy_m: 8,
          dest_coords: [destLat, destLon],
          active_route_edges: navRoute.edges,
          mode: props.mode,
          risk_source: "ml",
          ml_day: props.mlDay,
          rain_today: props.rainToday,
          blockage: props.blockage,
          last_reroute_ts: lastRerouteTs,
          source: simDriving ? "sim" : "real",
        });
        if (cancelled) return;
        setNavStep(res);
        if (res.status === "rerouted_off_route" && res.active_route) {
          setActiveNavRoute(res.active_route);
          setLastRerouteTs(Date.now() / 1000);
        }
      } catch {
        // Keep last good navigation step on transient network errors
      }
    };

    runStep();
    const id = setInterval(runStep, 4000);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, [
    activeGo, props.baseUrl, props.mode, props.mlDay, props.rainToday, props.blockage, props.destPlace.lat,
    props.destPlace.lon, lastRerouteTs, simDriving,
  ]);

  // Smoothly follow livePos while followUser is enabled (throttled to 350ms so camera glides instead of jittering)
  useEffect(() => {
    if (!activeGo || !followUser || !livePos) return;
    const now = Date.now();
    if (now - lastCameraUpdateRef.current < 350) return;
    lastCameraUpdateRef.current = now;
    focusCameraOnPoint(livePos.latitude, livePos.longitude, livePos.heading, 420);
  }, [activeGo, focusCameraOnPoint, followUser, livePos]);

  useEffect(() => {
    if (pinTarget || activeGo || !usual || !mapRef.current) return;
    const allPts: [number, number][] = [...usual.latlon];
    if (activeOption) allPts.push(...activeOption.latlon);
    fitRouteOnMap(allPts, sheetCollapsed ? 180 : 380);
  }, [
    activeOption,
    activeGo,
    fitRouteOnMap,
    pinTarget,
    props.originPlace.name,
    props.originPlace.lat,
    props.destPlace.name,
    props.destPlace.lat,
    sheetCollapsed,
    usual,
  ]);

  const reversePinAt = (lat: number, lon: number) => {
    setReversingPin(true);
    fetchReverseGeocode(props.baseUrl, lat, lon)
      .then((res) => {
        setPinLabel(res.name || "Dropped Pin");
        setPinSub(res.subtitle || `${lat.toFixed(4)}, ${lon.toFixed(4)}`);
      })
      .catch(() => {
        setPinLabel("Dropped Pin");
        setPinSub(`${lat.toFixed(4)}, ${lon.toFixed(4)}`);
      })
      .finally(() => setReversingPin(false));
  };

  const enterPinMode = (target: "origin" | "dest", coord?: { latitude: number; longitude: number }) => {
    const startPt = coord ?? {
      latitude: currentRegionRef.current.latitude,
      longitude: currentRegionRef.current.longitude,
    };
    closePicker();
    setLayersOpen(false);
    setPinTarget(target);
    setPinCoords(startPt);
    if (coord && mapRef.current) {
      mapRef.current.animateToRegion(
        {
          latitude: coord.latitude,
          longitude: coord.longitude,
          latitudeDelta: Math.min(currentRegionRef.current.latitudeDelta, 0.04),
          longitudeDelta: Math.min(currentRegionRef.current.longitudeDelta, 0.04),
        },
        250
      );
    }
    reversePinAt(startPt.latitude, startPt.longitude);
  };

  const confirmPin = () => {
    if (!pinTarget) return;
    const picked: SelectedPlace = {
      name: pinLabel || "Dropped Pin",
      subtitle: pinSub || "Bengaluru",
      lat: pinCoords.latitude,
      lon: pinCoords.longitude,
      isGps: false,
    };
    if (pinTarget === "origin") props.onSelectOrigin(picked);
    else props.onSelectDest(picked);
    setPinTarget(null);
  };

  const handlePickResult = (item: GeoResult) => {
    const picked: SelectedPlace = {
      name: item.name,
      subtitle: item.subtitle,
      lat: item.lat,
      lon: item.lon,
      isGps: false,
    };
    if (pickerFor === "origin") props.onSelectOrigin(picked);
    else props.onSelectDest(picked);
    closePicker();
  };

  const cycleDemand = () => {
    const idx = DEMAND_LEVELS.findIndex((d) => d.value === props.demand);
    const next = DEMAND_LEVELS[(idx + 1) % DEMAND_LEVELS.length];
    props.onChangeDemand(next.value);
  };

  const cycleModeParam = () => {
    if (props.mode === "live") {
      props.onChangeMlDay((props.mlDay + 1) % 4);
    } else if (props.mode === "scenario") {
      const idx = RAIN_LEVELS.indexOf(props.rainToday);
      props.onChangeRainToday(RAIN_LEVELS[(idx + 1) % RAIN_LEVELS.length]);
    }
  };

  const endNavigation = () => {
    setActiveGo(false);
    setLivePos(null);
    setFollowUser(true);
    setActiveNavRoute(null);
    setNavStep(null);
    setDismissedSwitchId(null);
    setSimDriving(false);
    setSimSpeedKmh(0);
    lastReroutePosition.current = null;
  };

  const beginNavigation = (route: { idx: number; latlon: [number, number][]; edges?: [number, number, number][] }) => {
    const routeIndex = route.idx;
    const initHeading =
      route.latlon.length >= 2
        ? bearingDeg(route.latlon[0][0], route.latlon[0][1], route.latlon[1][0], route.latlon[1][1])
        : 0;
    simCursorRef.current = { segIdx: 0, segProgressKm: 0, speedMps: 10.5, heading: initHeading };
    setActiveNavRoute({ latlon: route.latlon, edges: route.edges ?? [] });
    setNavStep(null);
    setDismissedSwitchId(null);
    setJamHighlightLines([]);
    const source =
      route.latlon.length > 0
        ? { latitude: route.latlon[0][0], longitude: route.latlon[0][1] }
        : props.originPlace.lat !== undefined && props.originPlace.lon !== undefined
        ? { latitude: props.originPlace.lat, longitude: props.originPlace.lon }
        : null;
    setSelectedIdx(routeIndex);
    setFollowUser(true);
    setLivePos(source ? { ...source, heading: initHeading, speedMps: 0 } : null);
    lastReroutePosition.current = source;
    lastCameraUpdateRef.current = Date.now();
    if (source) focusCameraOnPoint(source.latitude, source.longitude, initHeading, 650);
    setActiveGo(true);
  };

  const demandLabel = DEMAND_LEVELS.find((d) => d.value === props.demand)?.label ?? "Normal";
  const redCount = assess?.counts.red ?? 0;
  const amberCount = assess?.counts.amber ?? 0;

  // Show safe options when available; otherwise clearly identify unsafe fallbacks.
  const routeCards: {
    key: string;
    idx: number;
    min: number;
    km: number;
    fuelInr?: number;
    share?: number;
    vehiclesPerHour?: number;
    congestionIndex?: number;
    trafficStatus?: RiskStatus;
    subtitle: string;
    badge?: string;
    unsafe?: boolean;
    latlon: [number, number][];
    edges?: [number, number, number][];
  }[] =
    displayOptions.length > 0
      ? displayOptions.map((opt, idx) => {
          const timeSaved =
            !showingUnsafeRoutes && hasDetour && split && split.min_all_first - opt.min_split >= 2
              ? ` · saves ${Math.round(split.min_all_first - opt.min_split)}m vs jam`
              : "";
          const range = opt.min_low && opt.min_high ? ` · usually ${opt.min_low}-${opt.min_high} min` : "";
          const crossingSummary = opt.crosses.length
            ? `: ${opt.crosses.slice(0, 2).join(", ")}${opt.crosses.length > 2 ? `, +${opt.crosses.length - 2} more` : ""}`
            : "";
          const floodNote = opt.extended_detour
            ? `Long safe detour · avoids all waterlogging zones${range}`
            : showingUnsafeRoutes
            ? `UNSAFE ROUTE · waterlogging risk${crossingSummary}`
            : opt.fallback
            ? `Low-risk practical route${timeSaved}${range}`
            : usual?.crosses.length
            ? `Avoids ${usual.crosses.length} waterlogging zone${usual.crosses.length > 1 ? "s" : ""}${timeSaved}${range}`
            : `${idx === 0 ? "Recommended route" : "Alternative route"}${range}`;
          return {
            key: opt.label,
            idx,
            min: Math.round(opt.min_split || opt.min),
            km: opt.km,
            fuelInr: opt.fuel_inr,
            share: opt.share,
            vehiclesPerHour: showingUnsafeRoutes ? undefined : opt.vehicles_per_hour,
            congestionIndex: opt.congestion_index,
            trafficStatus: opt.traffic_status,
            subtitle: floodNote,
            unsafe: showingUnsafeRoutes || Boolean(opt.unsafe),
            badge: showingUnsafeRoutes
              ? `Unsafe route ${idx + 1}`
              : options.length > 1
              ? `Route ${idx + 1} · ${Math.round(opt.share * 100)}%`
              : opt.extended_detour
              ? "Extended safe detour"
              : "Safest route",
            latlon: opt.latlon,
            edges: opt.edges,
          };
        })
      : usual && !usualCrossesWaterlogging
      ? (() => {
          const clearOpt = options[0];
          const clearMin = Math.round(clearOpt?.min_split || usual.min);
          const minLow = clearOpt?.min_low ?? usual.min_low;
          const minHigh = clearOpt?.min_high ?? usual.min_high;
          return [
            {
              key: "usual",
              idx: 0,
              min: clearMin,
              km: usual.km,
              fuelInr: usual.fuel_inr,
              vehiclesPerHour: clearOpt?.vehicles_per_hour,
              share: clearOpt?.share,
              congestionIndex: clearOpt?.congestion_index,
              trafficStatus: clearOpt?.traffic_status,
              subtitle: `Clear of flagged flood hotspots${
                minLow && minHigh ? ` · usually ${minLow}-${minHigh} min` : ""
              }`,
              badge: "Your preferred route",
              latlon: usual.latlon,
              edges: clearOpt?.edges ?? usual.edges,
            },
          ];
        })()
      : [];

  const activeCard = routeCards[selectedRouteIdx] ?? routeCards[0] ?? null;

  const mapCircles: MapCircleOverlay[] = [
    ...(props.showZones
      ? (assess?.hotspots ?? [])
          .filter((hotspot) => hotspot.status === "red" || hotspot.status === "amber")
          .map((hotspot) => ({
            id: `zone-${hotspot.id}`,
            center: { latitude: hotspot.lat, longitude: hotspot.lon },
            radius: hotspot.status === "red" ? 180 : 140,
            strokeColor: hotspot.status === "red" ? theme.red : theme.amber,
            fillColor:
              hotspot.status === "red"
                ? "rgba(255,59,48,0.14)"
                : "rgba(255,149,0,0.14)",
            strokeWidth: 1.2,
          }))
      : []),
    ...(props.showStreetSpots
      ? (assess?.street_spots ?? []).slice(0, 100).map((spot, index) => ({
          id: `street-spot-${index}`,
          center: { latitude: spot.lat, longitude: spot.lon },
          radius: 55,
          strokeColor: spot.status === "red" ? theme.red : theme.amber,
          fillColor:
            spot.status === "red"
              ? "rgba(255,59,48,0.26)"
              : "rgba(255,149,0,0.20)",
          strokeWidth: 1,
        }))
      : []),
  ];

  const toMapPoint = ([latitude, longitude]: [number, number]): MapPoint => ({
    latitude,
    longitude,
  });
  // Apple Maps HIG: selected route is always System Blue with a darker-blue casing;
  // alternative routes use soft translucent blue (dashed if unsafe/unassigned).
  const selectedRouteColor = theme.routeSelected;
  const selectedCasingColor = theme.isDark ? "#0040a8" : "#0051d5";
  const mapLines: MapLineOverlay[] = [];
  if (!activeGo && usual && hasDetour && !usualCrossesWaterlogging) {
    mapLines.push({
      id: "usual-route",
      coordinates: usual.latlon.map(toMapPoint),
      color: theme.routeUsual,
      width: 3,
      opacity: 0.85,
      dashPattern: [6, 6],
    });
  }
  // Render unselected alternatives first so the selected Apple Blue route sits cleanly on top
  routeCards.forEach((route) => {
    const selected = route.idx === selectedRouteIdx;
    if (selected) return;
    if (activeGo) return;
    const assigned = (route.vehiclesPerHour ?? 0) > 0 && !route.unsafe;
    mapLines.push({
      id: `alternative-${route.key}`,
      coordinates: route.latlon.map(toMapPoint),
      color: route.unsafe ? theme.routeUsual : theme.routeAlt,
      width: 5,
      opacity: assigned ? 0.72 : 0.45,
      dashPattern: assigned ? undefined : [5, 6],
      onPress: () => setSelectedIdx(route.idx),
    });
  });
  // Selected route in preview mode: Apple Maps signature two-layer blue trail (dark casing + System Blue core)
  if (!activeGo && activeCard) {
    const coords = activeCard.latlon.map(toMapPoint);
    mapLines.push({
      id: `selected-casing-${activeCard.key}`,
      coordinates: coords,
      color: selectedCasingColor,
      width: 9,
      opacity: 0.9,
    });
    mapLines.push({
      id: `selected-${activeCard.key}`,
      coordinates: coords,
      color: selectedRouteColor,
      width: 6,
      opacity: 1,
    });
  }
  // Routes run on main roads only. The gap from the chosen point to where the route joins a main
  // road is drawn as a short dashed line only when it is short: a long straight line would cut across
  // whatever lies between (buildings, a lake, an airport) instead of following streets.
  const lastPt = activeCard?.latlon.length ? activeCard.latlon[activeCard.latlon.length - 1] : null;
  const originGapKm =
    activeCard?.latlon.length && props.originPlace.lat !== undefined && props.originPlace.lon !== undefined
      ? haversineKm(props.originPlace.lat, props.originPlace.lon, activeCard.latlon[0][0], activeCard.latlon[0][1])
      : 0;
  const destGapKm =
    lastPt && props.destPlace.lat !== undefined && props.destPlace.lon !== undefined
      ? haversineKm(props.destPlace.lat, props.destPlace.lon, lastPt[0], lastPt[1])
      : 0;
  const accessNote = [
    originGapKm > ACCESS_LINE_MAX_KM ? `${originGapKm.toFixed(1)} km from your start` : "",
    destGapKm > ACCESS_LINE_MAX_KM ? `${destGapKm.toFixed(1)} km from your destination` : "",
  ].filter(Boolean).join(" and ");
  if (
    activeCard &&
    props.originPlace.lat !== undefined &&
    props.originPlace.lon !== undefined &&
    originGapKm > 0.03 &&
    originGapKm <= ACCESS_LINE_MAX_KM
  ) {
    mapLines.push({
      id: "origin-access",
      coordinates: [
        { latitude: props.originPlace.lat, longitude: props.originPlace.lon },
        toMapPoint(activeCard.latlon[0]),
      ],
      color: selectedRouteColor,
      width: 4,
      dashPattern: [4, 6],
    });
  }
  if (showLiveTraffic && liveTraffic?.segments?.length) {
    liveTraffic.segments.forEach((seg, idx) => {
      const segColor =
        seg.band === "standstill"
          ? "#991b1b"
          : seg.band === "red"
          ? theme.red
          : theme.amber;
      mapLines.push({
        id: `live-traffic-${idx}`,
        coordinates: seg.latlon.map(toMapPoint),
        color: segColor,
        width: 6,
        opacity: 0.9,
      });
    });
  }
  if (activeGo && jamHighlightLines.length > 0) {
    jamHighlightLines.forEach((coords, idx) => {
      mapLines.push({
        id: `injected-jam-persist-${idx}`,
        coordinates: coords.map(toMapPoint),
        color: theme.red,
        width: 6.5,
        opacity: 0.92,
      });
    });
  }
  const displayActiveLatlon = activeGo && activeNavRoute ? activeNavRoute.latlon : activeCard?.latlon;
  // In GO mode, only show alternative routes when a jam/flood is ahead or a switch is recommended
  const showDynAlts =
    activeGo &&
    Boolean(
      navStep?.recommended_switch ||
        (navStep?.jam_ahead_min ?? 0) >= 2 ||
        navStep?.flood_ahead,
    );
  const visibleDynAlts = showDynAlts
    ? navStep?.recommended_switch
      ? [navStep.recommended_switch]
      : (navStep?.alternatives ?? []).slice(0, 1)
    : [];
  if (visibleDynAlts.length > 0) {
    // eslint-disable-next-line react-hooks/refs -- onPress runs only when the line is tapped, never during render
    visibleDynAlts.forEach((alt) => {
      mapLines.push({
        id: `dyn-alt-${alt.id}`,
        coordinates: alt.latlon.map(toMapPoint),
        color: theme.routeAlt,
        width: 5,
        opacity: 0.78,
        onPress: () => handleSwitchToAlternative(alt),
      });
    });
  }
  if (activeGo && activeCard && displayActiveLatlon) {
    const activeCoords = displayActiveLatlon.map(toMapPoint);
    mapLines.push({
      id: `selected-casing-${activeCard.key}`,
      coordinates: activeCoords,
      color: selectedCasingColor,
      width: 10,
      opacity: 0.92,
    });
    mapLines.push({
      id: `selected-${activeCard.key}`,
      coordinates: activeCoords,
      color: theme.routeSelected,
      width: 7,
      opacity: 1,
    });
  }
  if (activeGo && navStep?.active_live_segments?.length) {
    navStep.active_live_segments.forEach((seg, idx) => {
      mapLines.push({
        id: `active-jam-${idx}`,
        coordinates: seg.latlon.map(toMapPoint),
        color: seg.band === "standstill" ? "#991b1b" : seg.band === "red" ? theme.red : theme.amber,
        width: 7,
        opacity: 0.95,
      });
    });
  }
  if (
    activeCard &&
    lastPt &&
    props.destPlace.lat !== undefined &&
    props.destPlace.lon !== undefined &&
    destGapKm > 0.03 &&
    destGapKm <= ACCESS_LINE_MAX_KM
  ) {
    mapLines.push({
      id: "destination-access",
      coordinates: [
        toMapPoint(activeCard.latlon[activeCard.latlon.length - 1]),
        { latitude: props.destPlace.lat, longitude: props.destPlace.lon },
      ],
      color: selectedRouteColor,
      width: 4,
      dashPattern: [4, 6],
    });
  }

  const mapBubbles: MapBubbleOverlay[] =
    !pinTarget && !activeGo
      ? routeCards.flatMap((route) => {
          const point = midpoint(route.latlon);
          if (!point) return [];
          const selected = route.idx === selectedRouteIdx;
          return [
            {
              id: `route-bubble-${route.key}`,
              coordinate: point,
              minutes: route.min,
              label: route.unsafe
                ? `Unsafe · avoid`
                : routeCards.length > 1 && route.share !== undefined && route.share > 0
                ? `Route ${route.idx + 1} · ${Math.round(route.share * 100)}%`
                : hasDetour
                ? `Route ${route.idx + 1}`
                : "Fastest",
              selected,
              color: selected ? theme.routeSelected : theme.surface,
              textColor: selected ? "#fff" : theme.text,
              borderColor: selected ? selectedCasingColor : theme.border,
              onPress: () => setSelectedIdx(route.idx),
            },
          ];
        })
      : !pinTarget && activeGo && visibleDynAlts.length > 0
      ? visibleDynAlts.flatMap((alt) => {
          const point = midpoint(alt.latlon);
          if (!point) return [];
          const faster = alt.delta_min < -0.5;
          const deltaLabel =
            Math.abs(alt.delta_min) < 1
              ? "Similar"
              : `${alt.delta_min > 0 ? "+" : ""}${Math.round(alt.delta_min)} min`;
          return [
            {
              id: `dyn-bubble-${alt.id}`,
              coordinate: point,
              minutes: Math.max(1, Math.round(alt.remaining_min)),
              label: alt.avoids_flood ? "Dry detour" : deltaLabel,
              selected: faster || Boolean(alt.avoids_flood),
              color: faster || alt.avoids_flood ? theme.goGreen : theme.surface,
              textColor: faster || alt.avoids_flood ? "#fff" : theme.text,
              borderColor: theme.border,
              onPress: () => handleSwitchToAlternative(alt),
            },
          ];
        })
      : [];

  const startPoint =
    props.originPlace.lat !== undefined && props.originPlace.lon !== undefined
      ? { latitude: props.originPlace.lat, longitude: props.originPlace.lon }
      : usual && usual.latlon.length > 0
      ? toMapPoint(usual.latlon[0])
      : null;
  const endPoint =
    props.destPlace.lat !== undefined && props.destPlace.lon !== undefined
      ? { latitude: props.destPlace.lat, longitude: props.destPlace.lon }
      : usual && usual.latlon.length > 0
      ? toMapPoint(usual.latlon[usual.latlon.length - 1])
      : null;
  const mapMarkers: MapMarkerOverlay[] = [
    ...(assess?.hotspots ?? []).map((hotspot) => ({
      id: `hotspot-${hotspot.id}-${hotspot.status}`,
      coordinate: { latitude: hotspot.lat, longitude: hotspot.lon },
      kind: "hotspot" as const,
      color:
        hotspot.status === "red"
          ? theme.red
          : hotspot.status === "amber"
          ? theme.amber
          : theme.green,
      label: hotspot.status === "red" ? "!" : hotspot.status === "amber" ? "▲" : "•",
      title: hotspot.name,
      description: hotspot.ml
        ? `Ward: ${hotspot.ml.ward} (${hotspot.ml.level}, ${hotspot.ml.times_usual}× usual)`
        : `Rain ${hotspot.rain} / ${hotspot.threshold} mm/h · ${hotspot.status.toUpperCase()}`,
    })),
    ...(startPoint
      ? [
          {
            id: `start-${startPoint.latitude.toFixed(4)}-${startPoint.longitude.toFixed(4)}`,
            coordinate: startPoint,
            kind: "endpoint" as const,
            endpointRole: "start" as const,
            color: theme.accent,
            label: "",
            title: `Start: ${props.originPlace.name}`,
          },
        ]
      : []),
    ...(endPoint
      ? [
          {
            id: `end-${endPoint.latitude.toFixed(4)}-${endPoint.longitude.toFixed(4)}`,
            coordinate: endPoint,
            kind: "endpoint" as const,
            endpointRole: "destination" as const,
            color: theme.red,
            label: "",
            title: `Destination: ${props.destPlace.name}`,
          },
        ]
      : []),
    ...(activeGo && livePos
      ? [
          {
            id: "live-position",
            coordinate: { latitude: livePos.latitude, longitude: livePos.longitude },
            kind: "live" as const,
            color: theme.accent,
            label: "",
            title: "Your live position",
          },
        ]
      : []),
  ];

  return (
    <View style={[styles.container, { backgroundColor: theme.bg }]}>
      <MapCanvas
        ref={mapRef}
        style={StyleSheet.absoluteFill}
        initialRegion={BENGALURU_REGION}
        isDark={theme.isDark}
        circles={mapCircles}
        lines={mapLines}
        markers={mapMarkers}
        bubbles={mapBubbles}
        onPanDrag={() => {
          if (activeGo && followUser) setFollowUser(false);
        }}
        onRegionChangeComplete={(region) => {
          const reg = region;
          currentRegionRef.current = reg;
          if (pinTarget) {
            setPinCoords({ latitude: reg.latitude, longitude: reg.longitude });
            reversePinAt(reg.latitude, reg.longitude);
          }
        }}
        onPress={(coordinate) => {
          if (layersOpen) setLayersOpen(false);
          if (pinTarget) {
            const c = coordinate;
            setPinCoords(c);
            mapRef.current?.animateToRegion(
              {
                latitude: c.latitude,
                longitude: c.longitude,
                latitudeDelta: currentRegionRef.current.latitudeDelta,
                longitudeDelta: currentRegionRef.current.longitudeDelta,
              },
              200
            );
            reversePinAt(c.latitude, c.longitude);
          }
        }}
        onLongPress={(coordinate) => {
          enterPinMode(pinTarget ?? "dest", coordinate);
        }}
      />

      {/* Top-Left Floating Weather & Risk Pill (Apple Maps style) */}
      {!pinTarget && (
        <Pressable
          accessibilityRole="button"
          accessibilityLabel="Flood weather summary and alerts"
          hitSlop={6}
          onPress={props.onOpenAlerts}
          style={[styles.topLeftAnchor, wideLayout && { left: 56 }]}
        >
          <GlassSurface theme={theme} style={styles.weatherPill}>
            <View style={styles.weatherTop}>
              <Ionicons
                name={redCount > 0 ? "rainy" : "partly-sunny"}
                size={15}
                color={redCount > 0 ? theme.accent : theme.amber}
              />
              <Text style={[styles.weatherVal, { color: theme.text }]}>
                {props.mode === "scenario"
                  ? props.rainToday === 0
                    ? "Dry"
                    : `${props.rainToday} mm/h`
                  : props.mode === "replay"
                  ? "19 May"
                  : DAY_LABELS[props.mlDay]}
              </Text>
            </View>
            <View style={styles.weatherBottom}>
              <Text style={[styles.weatherSub, { color: theme.muted }]}>
                {redCount > 0 ? `${redCount} Red` : amberCount > 0 ? `${amberCount} Amber` : "Clear"}
              </Text>
              <View
                style={[
                  styles.statusDot,
                  { backgroundColor: redCount > 0 ? theme.red : amberCount > 0 ? theme.amber : theme.green },
                ]}
              />
            </View>
          </GlassSurface>
        </Pressable>
      )}

      {/* Top-Right Floating Map Controls Pill (Layers + GPS Recenter, 44x44 pt targets) */}
      {!pinTarget && (
        <View style={styles.rightToolsAnchor}>
          <GlassSurface theme={theme} style={styles.toolsPill}>
            <Pressable
              accessibilityRole="button"
              accessibilityLabel="Toggle map layers"
              onPress={() => setLayersOpen((v) => !v)}
              style={styles.toolBtn}
            >
              <Ionicons
                name="layers-outline"
                size={20}
                color={layersOpen ? theme.accent : theme.text}
              />
            </Pressable>
            <View style={[styles.toolDivider, { backgroundColor: theme.border }]} />
            <Pressable
              accessibilityRole="button"
              accessibilityLabel="Center map on your location"
              onPress={() => {
                props.onRequestGps();
                if (props.gpsCoords && mapRef.current) {
                  mapRef.current.animateToRegion(
                    {
                      latitude: props.gpsCoords[0],
                      longitude: props.gpsCoords[1],
                      latitudeDelta: 0.04,
                      longitudeDelta: 0.04,
                    },
                    300
                  );
                }
              }}
              style={styles.toolBtn}
            >
              <Ionicons name="navigate" size={18} color={theme.accent} />
            </Pressable>
          </GlassSurface>

          {/* Compact Layers Popover */}
          {layersOpen && (
            <GlassSurface theme={theme} style={styles.layersPopover}>
              <View style={styles.layerRow}>
                <Text style={[styles.layerTxt, { color: theme.text }]}>Flood zones</Text>
                <Switch value={props.showZones} onValueChange={props.onToggleZones} />
              </View>
              <View style={[styles.hairline, { backgroundColor: theme.border }]} />
              <View style={styles.layerRow}>
                <Text style={[styles.layerTxt, { color: theme.text }]}>Street spots</Text>
                <Switch value={props.showStreetSpots} onValueChange={props.onToggleStreetSpots} />
              </View>
              <View style={[styles.hairline, { backgroundColor: theme.border }]} />
              <View style={styles.layerRow}>
                <Text style={[styles.layerTxt, { color: theme.text }]}>Live traffic</Text>
                <Switch value={showLiveTraffic} onValueChange={setShowLiveTraffic} />
              </View>
              <View style={[styles.hairline, { backgroundColor: theme.border }]} />
              <View style={styles.layerRow}>
                <Text style={[styles.layerTxt, { color: theme.text }]}>Fleet simulator</Text>
                <Switch
                  value={simRunning}
                  onValueChange={async (v) => {
                    setSimRunning(v);
                    try {
                      await controlTrafficSim(props.baseUrl, { action: v ? "start" : "stop", n_vehicles: 80 });
                      await refreshLiveTraffic();
                    } catch {
                      setSimRunning(!v);
                    }
                  }}
                />
              </View>
              <View style={[styles.hairline, { backgroundColor: theme.border }]} />
              <View style={styles.layerRow}>
                <Text style={[styles.layerTxt, { color: theme.text }]}>Dark map</Text>
                <Switch value={props.darkMode} onValueChange={props.onToggleDarkMode} />
              </View>
            </GlassSurface>
          )}
        </View>
      )}

      {/* Fixed Center Crosshair Pin (Pin Drop Mode) */}
      {pinTarget && (
        <View pointerEvents="none" style={styles.centerPinWrap}>
          <Ionicons
            name="location"
            size={42}
            color={pinTarget === "origin" ? theme.accent : theme.red}
          />
          <View style={styles.centerPinDot} />
        </View>
      )}

      {/* Pin-Drop Confirmation Glass Sheet */}
      {pinTarget && (
        <View style={[styles.sheetAnchor, wideLayout && styles.wideDirectionsAnchor]}>
          <GlassSurface theme={theme} style={styles.sheet}>
            <View style={styles.grabHandle} />
            <View style={styles.pinBarTop}>
              <View style={[styles.modeTrack, { flex: 1, backgroundColor: theme.insetBg }]}>
                <Pressable
                  onPress={() => setPinTarget("origin")}
                  style={[styles.modeBtn, pinTarget === "origin" && { backgroundColor: theme.surface }]}
                >
                  <Text style={[styles.modeTxt, { color: pinTarget === "origin" ? theme.accent : theme.muted }]}>
                    Start (A)
                  </Text>
                </Pressable>
                <Pressable
                  onPress={() => setPinTarget("dest")}
                  style={[styles.modeBtn, pinTarget === "dest" && { backgroundColor: theme.surface }]}
                >
                  <Text style={[styles.modeTxt, { color: pinTarget === "dest" ? theme.red : theme.muted }]}>
                    Destination (B)
                  </Text>
                </Pressable>
              </View>
              <Pressable
                accessibilityRole="button"
                accessibilityLabel="Cancel pin selection"
                hitSlop={8}
                onPress={() => setPinTarget(null)}
                style={[styles.circleBtn, { backgroundColor: theme.insetBg }]}
              >
                <Ionicons name="close" size={18} color={theme.text} />
              </Pressable>
            </View>

            <View style={[styles.insetCard, { backgroundColor: theme.insetBg, padding: 12 }]}>
              <View style={styles.pinInfoRow}>
                <Ionicons
                  name="location"
                  size={20}
                  color={pinTarget === "origin" ? theme.accent : theme.red}
                />
                <View style={{ flex: 1 }}>
                  <Text numberOfLines={1} style={[styles.resultName, { color: theme.text }]}>
                    {pinLabel}
                  </Text>
                  <Text numberOfLines={1} style={[styles.resultSub, { color: theme.muted }]}>
                    {pinSub || `${pinCoords.latitude.toFixed(4)}, ${pinCoords.longitude.toFixed(4)}`}
                  </Text>
                </View>
                {reversingPin && <ActivityIndicator size="small" color={theme.accent} />}
              </View>
            </View>

            <Pressable
              onPress={confirmPin}
              style={[styles.primaryCta, { backgroundColor: theme.accent }]}
            >
              <Text style={styles.primaryCtaTxt}>
                Set {pinTarget === "origin" ? "Start Point" : "Destination"}
              </Text>
            </Pressable>
          </GlassSurface>
        </View>
      )}

      {/* Active Navigation Mini-Bar (Apple HIG: ≥44pt touch targets, single prominent End CTA, Re-center when panned) */}
      {!pinTarget && activeGo && !activeCard && (
        <View style={[styles.sheetAnchor, wideLayout && styles.wideDirectionsAnchor]}>
          <GlassSurface theme={theme} style={styles.goBar}>
            <View style={{ flex: 1 }}>
              <Text style={[styles.goMin, { color: theme.red }]}>Safe route unavailable</Text>
              <Text style={[styles.goSub, { color: theme.muted }]}>
                {props.error
                  ? `Could not refresh the route: ${props.error}`
                  : "No practical route avoids all waterlogging zones."}
              </Text>
            </View>
            <Pressable
              accessibilityRole="button"
              accessibilityLabel="End trip navigation"
              onPress={endNavigation}
              style={[styles.endBtn, { backgroundColor: theme.red }]}
            >
              <Text style={styles.endBtnTxt}>End</Text>
            </Pressable>
          </GlassSurface>
        </View>
      )}
      {/* Active Navigation Mini-Bar (Apple HIG: ≥44pt touch targets, Switch/Keep reroute banner, Realistic Sim Drive) */}
      {!pinTarget && activeGo && activeCard && (
        <View style={[styles.sheetAnchor, wideLayout && styles.wideDirectionsAnchor]}>
          {/* Non-blocking Frosted-Glass Switch / Keep Reroute Banner */}
          {navStep?.recommended_switch &&
            navStep.recommended_switch.id !== dismissedSwitchId && (
              <GlassSurface theme={theme} style={styles.rerouteBanner}>
                <View style={{ flex: 1 }}>
                  <Text style={[styles.rerouteTitle, { color: theme.text }]}>
                    {navStep.recommended_switch.avoids_flood
                      ? "Flooded road ahead · Detour ready"
                      : `Faster route · Save ${Math.max(1, Math.round(Math.abs(navStep.recommended_switch.delta_min)))} min`}
                  </Text>
                  <Text numberOfLines={1} style={[styles.rerouteSub, { color: theme.muted }]}>
                    {navStep.recommended_switch.reason} · {navStep.recommended_switch.remaining_km.toFixed(1)} km
                  </Text>
                </View>
                <View style={styles.rerouteActions}>
                  <Pressable
                    accessibilityRole="button"
                    accessibilityLabel="Keep current route"
                    onPress={() => {
                      setDismissedSwitchId(navStep.recommended_switch?.id ?? null);
                      setLastRerouteTs(Date.now() / 1000);
                    }}
                    style={[styles.keepBtn, { backgroundColor: theme.insetBg }]}
                  >
                    <Text style={[styles.keepBtnTxt, { color: theme.text }]}>Keep</Text>
                  </Pressable>
                  <Pressable
                    accessibilityRole="button"
                    accessibilityLabel="Switch to faster alternative route"
                    onPress={() =>
                      navStep.recommended_switch &&
                      handleSwitchToAlternative(navStep.recommended_switch)
                    }
                    style={[styles.switchBtn, { backgroundColor: theme.goGreen }]}
                  >
                    <Text style={styles.switchBtnTxt}>Switch</Text>
                  </Pressable>
                </View>
              </GlassSurface>
            )}

          {/* Quick GO Action Pills: Re-center, Realistic Simulated Drive, Inject Jam Ahead */}
          <View style={styles.goPillsRow}>
            {!followUser && livePos && (
              <Pressable
                accessibilityRole="button"
                accessibilityLabel="Re-center map on live location"
                onPress={() => {
                  setFollowUser(true);
                  lastCameraUpdateRef.current = Date.now();
                  focusCameraOnPoint(livePos.latitude, livePos.longitude, livePos.heading, 450);
                }}
              >
                <GlassSurface theme={theme} style={styles.recenterPill}>
                  <Ionicons name="navigate" size={16} color={theme.accent} />
                  <Text style={[styles.recenterTxt, { color: theme.accent }]}>Re-center</Text>
                </GlassSurface>
              </Pressable>
            )}

            {liveTraffic?.show_simulate_drive !== false && (
              <Pressable
                accessibilityRole="button"
                accessibilityLabel={simDriving ? "Pause simulated drive" : "Start realistic simulated drive"}
                onPress={() => setSimDriving((v) => !v)}
              >
                <GlassSurface theme={theme} style={styles.recenterPill}>
                  <Ionicons
                    name={simDriving ? "pause" : "car-sport-outline"}
                    size={16}
                    color={simDriving ? theme.amber : theme.accent}
                  />
                  <Text style={[styles.recenterTxt, { color: simDriving ? theme.amber : theme.accent }]}>
                    {simDriving ? `Sim ${simSpeedKmh} km/h` : "Simulate drive"}
                  </Text>
                </GlassSurface>
              </Pressable>
            )}

            <Pressable
              accessibilityRole="button"
              accessibilityLabel="Inject simulated live jam ahead on current route"
              onPress={async () => {
                const edges = activeNavRoute?.edges ?? activeCard.edges ?? [];
                const pts = activeNavRoute?.latlon ?? activeCard.latlon;
                if (edges.length < 4) return;
                const start = Math.max(1, Math.floor(edges.length * 0.25));
                const end = Math.min(edges.length, Math.max(start + 3, Math.floor(edges.length * 0.6)));
                if (pts.length >= 4) {
                  const pStart = Math.max(1, Math.floor(pts.length * 0.25));
                  const pEnd = Math.min(pts.length, Math.max(pStart + 2, Math.floor(pts.length * 0.6)));
                  setJamHighlightLines((prev) => [...prev, pts.slice(pStart, pEnd)]);
                }
                try {
                  await controlTrafficSim(props.baseUrl, {
                    action: "inject_route",
                    edges: edges.slice(start, end),
                    speed_kmh: 5.0,
                    label: "Live Jam Ahead",
                  });
                  await refreshLiveTraffic();
                  setLastRerouteTs(0); // Allow immediate reroute suggestion for the newly injected jam
                } catch {
                  // Ignore errors
                }
              }}
            >
              <GlassSurface theme={theme} style={styles.recenterPill}>
                <Ionicons name="warning-outline" size={16} color={theme.red} />
                <Text style={[styles.recenterTxt, { color: theme.red }]}>Jam ahead</Text>
              </GlassSurface>
            </Pressable>
          </View>

          <GlassSurface theme={theme} style={styles.goBar}>
            {(() => {
              const activeLatlon = activeNavRoute?.latlon ?? activeCard.latlon;
              const remKmFallback = livePos ? remainingRouteKm(activeLatlon, livePos) : null;
              const remKm =
                navStep?.remaining_km !== undefined
                  ? navStep.remaining_km
                  : remKmFallback !== null
                  ? remKmFallback
                  : activeCard.km;
              const liveMin =
                navStep?.remaining_min !== undefined
                  ? remKm < 0.08
                    ? 0
                    : Math.max(1, Math.round(navStep.remaining_min))
                  : remKmFallback !== null && activeCard.km > 0
                  ? remKmFallback < 0.08
                    ? 0
                    : Math.max(1, Math.round(activeCard.min * Math.min(1, remKmFallback / activeCard.km)))
                  : activeCard.min;
              const altCount = navStep?.alternatives?.length ?? 0;
              return (
                <View style={{ flex: 1 }}>
                  <Text style={[styles.goMin, { color: activeCard.unsafe ? theme.red : theme.text }]}>
                    {activeCard.unsafe ? "UNSAFE ROUTE · " : ""}
                    {liveMin === 0 ? "Arrived" : `${liveMin} min`}
                  </Text>
                  <Text numberOfLines={1} style={[styles.goMeta, { color: theme.muted }]}>
                    {`${remKm.toFixed(1)} km left`}
                    {activeCard.fuelInr ? ` · ~₹${activeCard.fuelInr} fuel` : ""}
                    {altCount > 0 ? ` · ${altCount} live alt${altCount > 1 ? "s" : ""}` : ""}
                  </Text>
                  <Text numberOfLines={1} style={[styles.goSub, { color: activeCard.unsafe ? theme.red : theme.muted }]}>
                    {navStep?.jam_ahead_min && navStep.jam_ahead_min >= 2
                      ? `Live jam ahead (+${Math.round(navStep.jam_ahead_min)} min)`
                      : activeCard.subtitle}
                  </Text>
                </View>
              );
            })()}
            <Pressable
              accessibilityRole="button"
              accessibilityLabel="End trip navigation"
              onPress={() => {
                endNavigation();
                if (usual) fitRouteOnMap(usual.latlon, 380);
              }}
              style={[styles.endBtn, { backgroundColor: theme.red }]}
            >
              <Text style={styles.endBtnTxt}>End</Text>
            </Pressable>
          </GlassSurface>
        </View>
      )}

      {/* Main Unified Frosted-Glass Directions Sheet (Apple Maps style, 1:1 swipeable) */}
      {!pinTarget && !activeGo && (
        <View
          style={[
            styles.sheetAnchor,
            wideLayout && styles.wideDirectionsAnchor,
          ]}
        >
          <GlassSurface
            theme={theme}
            intensity={90}
            style={[
              styles.sheet,
              { maxHeight: Math.max(220, screenHeight - 100) },
              wideLayout && { maxHeight: Math.max(300, screenHeight - 100) },
            ]}
          >
            {/* Drag Handle + Header Row respond to vertical swipe down/up */}
            <View {...sheetPan.panHandlers}>
              <Pressable
                accessibilityRole="button"
                accessibilityLabel={sheetCollapsed ? "Expand directions sheet" : "Collapse directions sheet"}
                accessibilityHint="Double tap or swipe vertically to resize"
                onPress={() => toggleCollapsed()}
                style={styles.grabArea}
              >
                <View style={[styles.grabHandle, { backgroundColor: theme.muted, opacity: 0.42 }]} />
              </Pressable>

              <View style={styles.sheetHeaderRow}>
                <Pressable
                  accessibilityRole="button"
                  accessibilityLabel={sheetCollapsed ? "Expand directions" : "Collapse directions"}
                  onPress={() => toggleCollapsed()}
                  style={{ flex: 1, paddingVertical: 2 }}
                >
                  <Text style={[styles.directionsTitle, { color: theme.text }]}>Directions</Text>
                </Pressable>
                <View style={styles.headerActions}>
                  {loading && <ActivityIndicator size="small" color={theme.accent} />}
                  <Pressable
                    accessibilityRole="button"
                    accessibilityLabel="Open settings"
                    hitSlop={6}
                    onPress={props.onOpenSettings}
                    style={[styles.circleBtn, { backgroundColor: theme.insetBg }]}
                  >
                    <Ionicons name="settings-outline" size={17} color={theme.text} />
                  </Pressable>
                  <Pressable
                    accessibilityRole="button"
                    accessibilityLabel={sheetCollapsed ? "Expand directions" : "Collapse directions"}
                    hitSlop={6}
                    onPress={() => toggleCollapsed()}
                    style={[styles.circleBtn, { backgroundColor: theme.insetBg }]}
                  >
                    <Ionicons
                      name={sheetCollapsed ? "chevron-up" : "chevron-down"}
                      size={18}
                      color={theme.text}
                    />
                  </Pressable>
                </View>
              </View>
            </View>

            <Animated.View
              pointerEvents={sheetCollapsed ? "none" : "auto"}
              style={[
                {
                  overflow: "hidden",
                  opacity: sheetAnim.interpolate({
                    inputRange: [0, 0.25, 1],
                    outputRange: [0, 0.15, 1],
                  }),
                },
                (isSheetAnimating || sheetCollapsed) && {
                  maxHeight: sheetAnim.interpolate({
                    inputRange: [0, 1],
                    outputRange: [0, bodyHeight],
                  }),
                },
              ]}
            >
              <View
                style={styles.sheetBody}
                onLayout={(e) => {
                  const h = Math.ceil(e.nativeEvent.layout.height);
                  sheetGesture.updateBodyHeight(h);
                }}
              >
                {/* Mode Segmented Pill Bar + From/To Card (swipeable) */}
                <View {...sheetPan.panHandlers} style={{ gap: 10 }}>
                  <View style={[styles.modeTrack, { backgroundColor: theme.insetBg }]}>
                    {(
                      [
                        ["live", "Live ML", "cloud-outline"],
                        ["replay", "19 May", "rainy-outline"],
                        ["scenario", "Scenario", "options-outline"],
                      ] as [AssessMode, string, keyof typeof Ionicons.glyphMap][]
                    ).map(([m, label, icon]) => {
                      const active = props.mode === m;
                      const activePillBg = reduceTransparency
                        ? theme.surface
                        : theme.isDark
                        ? "rgba(58,58,60,0.82)"
                        : "rgba(255,255,255,0.84)";
                      return (
                        <Pressable
                          key={m}
                          onPress={() => props.onChangeMode(m)}
                          style={[
                            styles.modeBtn,
                            active && [styles.modeBtnActive, { backgroundColor: activePillBg }],
                          ]}
                        >
                          <Ionicons
                            name={icon}
                            size={15}
                            color={active ? theme.text : theme.muted}
                          />
                          <Text style={[styles.modeTxt, { color: active ? theme.text : theme.muted }]}>
                            {label}
                          </Text>
                        </Pressable>
                      );
                    })}
                  </View>

                  {/* Grouped Inset From / To Card */}
                  <View style={[styles.insetCard, { backgroundColor: theme.insetBg }]}>
                    <View style={styles.fromToWrap}>
                      <View style={{ flex: 1 }}>
                        <Pressable onPress={() => openPicker("origin")} style={styles.fromToRow}>
                          <View style={[styles.fromDot, { backgroundColor: theme.accent }]} />
                          <Text numberOfLines={1} style={[styles.fromToTxt, { color: theme.text }]}>
                            {props.originPlace.isGps
                              ? `Your Location (${props.originPlace.name})`
                              : props.originPlace.name}
                          </Text>
                        </Pressable>
                        <View style={[styles.fromToDivider, { backgroundColor: theme.border }]} />
                        <Pressable onPress={() => openPicker("dest")} style={styles.fromToRow}>
                          <View style={[styles.toSquare, { backgroundColor: theme.red }]} />
                          <Text numberOfLines={1} style={[styles.fromToTxt, { color: theme.text }]}>
                            {props.destPlace.name}
                          </Text>
                        </Pressable>
                      </View>
                      <Pressable
                        accessibilityRole="button"
                        accessibilityLabel="Swap start and destination"
                        hitSlop={8}
                        onPress={props.onSwap}
                        style={styles.inlineSwap}
                      >
                        <Ionicons name="swap-vertical" size={18} color={theme.muted} />
                      </Pressable>
                    </View>
                  </View>
                </View>

                {/* Inline Filter Pills (Now / Traffic / Alerts) */}
                <ScrollView
                  horizontal
                  showsHorizontalScrollIndicator={false}
                  contentContainerStyle={styles.filterPillsRow}
                >
                  {props.mode !== "replay" && (
                    <Pressable
                      onPress={cycleModeParam}
                      style={[styles.filterPill, { backgroundColor: theme.insetBg }]}
                    >
                      <Text style={[styles.filterPillTxt, { color: theme.text }]}>
                        {props.mode === "live"
                          ? DAY_LABELS[props.mlDay]
                          : props.rainToday === 0
                          ? "Dry (0 mm/h)"
                          : `${props.rainToday} mm/h`}
                      </Text>
                      <Ionicons name="chevron-down" size={13} color={theme.muted} />
                    </Pressable>
                  )}

                  <Pressable
                    onPress={cycleDemand}
                    style={[styles.filterPill, { backgroundColor: theme.insetBg }]}
                  >
                    <Text style={[styles.filterPillTxt, { color: theme.text }]}>
                      Traffic: {demandLabel}
                    </Text>
                    <Ionicons name="chevron-down" size={13} color={theme.muted} />
                  </Pressable>

                  <Pressable
                    accessibilityRole="button"
                    accessibilityLabel="Traffic simulation settings"
                    accessibilityState={{ expanded: trafficOpen }}
                    onPress={() => setTrafficOpen((v) => !v)}
                    style={[
                      styles.filterPill,
                      { backgroundColor: trafficOpen ? theme.accentSoft : theme.insetBg },
                    ]}
                  >
                    <Text style={[styles.filterPillTxt, { color: trafficOpen ? theme.accent : theme.text }]}>
                      Simulation
                    </Text>
                    <Ionicons
                      name={trafficOpen ? "chevron-up" : "chevron-down"}
                      size={13}
                      color={theme.muted}
                    />
                  </Pressable>

                  {props.mode === "scenario" && (
                    <Pressable
                      onPress={() => setDrainsOpen((v) => !v)}
                      style={[styles.filterPill, { backgroundColor: drainsOpen ? theme.accentSoft : theme.insetBg }]}
                    >
                      <Text style={[styles.filterPillTxt, { color: drainsOpen ? theme.accent : theme.text }]}>
                        Drains &amp; Culverts{props.culvert ? " (1)" : ""}
                      </Text>
                      <Ionicons name={drainsOpen ? "chevron-up" : "chevron-down"} size={13} color={theme.muted} />
                    </Pressable>
                  )}

                  <Pressable
                    onPress={props.onOpenAlerts}
                    style={[styles.filterPill, { backgroundColor: theme.insetBg }]}
                  >
                    <Text style={[styles.filterPillTxt, { color: theme.text }]}>
                      Alerts ({redCount + amberCount})
                    </Text>
                    <Ionicons name="chevron-forward" size={13} color={theme.muted} />
                  </Pressable>
                </ScrollView>

                {trafficOpen && (
                  <View
                    accessibilityLabel="Traffic simulation conditions"
                    style={[styles.insetCard, { backgroundColor: theme.insetBg, padding: 12, gap: 10 }]}
                  >
                    <Text style={[styles.layerTxt, { color: theme.text }]}>Traffic period</Text>
                    <ScrollView horizontal showsHorizontalScrollIndicator={false} contentContainerStyle={{ gap: 6 }}>
                      {TRAFFIC_PERIODS.map((period) => {
                        const selected = props.trafficPeriod === period.value;
                        return (
                          <Pressable
                            key={period.value}
                            accessibilityRole="button"
                            accessibilityState={{ selected }}
                            onPress={() => props.onChangeTrafficPeriod(period.value)}
                            style={[styles.filterPill, { backgroundColor: selected ? theme.accent : theme.surface }]}
                          >
                            <Text style={[styles.filterPillTxt, { color: selected ? "#fff" : theme.text }]}>
                              {period.label}
                            </Text>
                          </Pressable>
                        );
                      })}
                    </ScrollView>
                    <Text style={[styles.layerTxt, { color: theme.text }]}>Road congestion</Text>
                    <View style={{ flexDirection: "row", gap: 6 }}>
                      {TRAFFIC_LEVELS.map((level) => {
                        const selected = props.trafficLevel === level.value;
                        return (
                          <Pressable
                            key={level.value}
                            accessibilityRole="button"
                            accessibilityState={{ selected }}
                            onPress={() => props.onChangeTrafficLevel(level.value)}
                            style={[styles.filterPill, { flex: 1, justifyContent: "center", backgroundColor: selected ? theme.accent : theme.surface }]}
                          >
                            <Text style={[styles.filterPillTxt, { color: selected ? "#fff" : theme.text }]}>
                              {level.label}
                            </Text>
                          </Pressable>
                        );
                      })}
                    </View>
                    <Text style={[styles.layerTxt, { color: theme.text }]}>Offer up to this many distinct dry routes</Text>
                    <View style={{ flexDirection: "row", gap: 6 }}>
                      {[1, 2, 3].map((count) => {
                        const selected = props.maxRoutes === count;
                        return (
                          <Pressable
                            key={count}
                            accessibilityRole="button"
                            accessibilityLabel={`Offer up to ${count} alternate routes`}
                            accessibilityState={{ selected }}
                            onPress={() => props.onChangeMaxRoutes(count)}
                            style={[styles.filterPill, { flex: 1, justifyContent: "center", backgroundColor: selected ? theme.accent : theme.surface }]}
                          >
                            <Text style={[styles.filterPillTxt, { color: selected ? "#fff" : theme.text }]}>
                              {count} {count === 1 ? "route" : "routes"}
                            </Text>
                          </Pressable>
                        );
                      })}
                    </View>
                    <Text style={[styles.layerTxt, { color: theme.text }]}>Maximum demand on one route</Text>
                    <View style={{ flexDirection: "row", gap: 6 }}>
                      {MAX_ROUTE_SHARES.map((share) => {
                        const selected = props.maxRouteShare === share;
                        return (
                          <Pressable
                            key={share}
                            accessibilityRole="button"
                            accessibilityLabel={`Limit each route to ${Math.round(share * 100)} percent of demand`}
                            accessibilityState={{ selected }}
                            onPress={() => props.onChangeMaxRouteShare(share)}
                            style={[
                              styles.filterPill,
                              {
                                flex: 1,
                                justifyContent: "center",
                                backgroundColor: selected ? theme.accent : theme.surface,
                              },
                            ]}
                          >
                            <Text style={[styles.filterPillTxt, { color: selected ? "#fff" : theme.text }]}>
                              {Math.round(share * 100)}%
                            </Text>
                          </Pressable>
                        );
                      })}
                    </View>
                    <Text style={[styles.routeCardNote, { color: theme.muted }]}>
                      Demand: {props.demand.toLocaleString("en-IN")} drivers/hour. Traffic level changes congestion
                      in the route-split model. With multiple safe routes, the share cap prevents one route receiving
                      all demand. Map lines are green (flowing), amber (busy), or red (congested); labels show assigned
                      vehicles/hour. Color reflects the highest estimated segment load on each route.
                    </Text>
                    <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 12 }}>
                      {(["green", "amber", "red"] as RiskStatus[]).map((status) => (
                        <View key={status} style={{ flexDirection: "row", alignItems: "center", gap: 5 }}>
                          <View style={{ width: 8, height: 8, borderRadius: 4, backgroundColor: theme[status] }} />
                          <Text style={[styles.routeCardNote, { color: theme.text }]}>
                            {TRAFFIC_STATUS_LABEL[status]}
                          </Text>
                        </View>
                      ))}
                    </View>
                  </View>
                )}

                {/* Scenario only: drain blockage, culvert what-if and the BBMP "Clear first" list */}
                {props.mode === "scenario" && drainsOpen && (
                  <View style={[styles.insetCard, { backgroundColor: theme.insetBg, padding: 12, gap: 10 }]}>
                    <Stepper
                      theme={theme}
                      label="Typical drain blockage"
                      value={props.blockage}
                      onChange={props.onChangeBlockage}
                    />
                    <Text style={[styles.layerTxt, { color: theme.text }]}>Block one culvert (what-if)</Text>
                    <ScrollView horizontal showsHorizontalScrollIndicator={false} contentContainerStyle={{ gap: 6 }}>
                      {[{ id: "", label: "None" }, ...props.culverts].map((c) => {
                        const on = (props.culvert ?? "") === c.id;
                        return (
                          <Pressable
                            key={c.id || "none"}
                            onPress={() => props.onChangeCulvert(c.id || null)}
                            style={[styles.filterPill, { backgroundColor: on ? theme.accent : theme.surface }]}
                          >
                            <Text style={[styles.filterPillTxt, { color: on ? "#fff" : theme.text }]}>{c.label}</Text>
                          </Pressable>
                        );
                      })}
                    </ScrollView>
                    {props.culvert ? (
                      <Stepper
                        theme={theme}
                        label="Culvert blockage"
                        value={props.culvertBlockage}
                        onChange={props.onChangeCulvertBlockage}
                      />
                    ) : null}
                    <Text style={[styles.layerTxt, { color: theme.text }]}>Clear first (BBMP maintenance)</Text>
                    {(assess?.clear_first ?? []).length === 0 ? (
                      <Text style={[styles.routeCardNote, { color: theme.muted }]}>
                        No blockage is limiting any hotspot right now. Raise the typical blockage to see where clearing helps.
                      </Text>
                    ) : (
                      (assess?.clear_first ?? []).map((c, i) => (
                        <View key={`${c.label}-${i}`} style={{ gap: 2 }}>
                          <Text style={[styles.layerTxt, { color: theme.text }]}>
                            {i + 1}. {c.label}  +{c.threshold_gain_mm_h} mm/h
                          </Text>
                          <Text style={[styles.routeCardNote, { color: theme.muted }]}>
                            Helps {c.hotspots_helped} · drains {c.upstream_km2} km²
                          </Text>
                        </View>
                      ))
                    )}
                  </View>
                )}

                {error && (
                  <Pressable
                    onPress={props.onRetry}
                    style={[styles.errBanner, { backgroundColor: theme.insetBg }]}
                  >
                    <Text style={[styles.errTxt, { color: theme.red }]}>{error} (Tap to retry)</Text>
                  </Pressable>
                )}

                {assess && options.length === 0 && (usualCrossesWaterlogging || unsafeOptions.length > 0 || !usual) && (
                  <View style={[styles.errBanner, { backgroundColor: theme.insetBg }]}>
                    <Text style={[styles.errTxt, { color: theme.red }]}>
                      {insideRiskZone?.start
                        ? `Start is inside ${insideRiskZone.start}. `
                        : insideRiskZone?.end
                        ? `Destination is inside ${insideRiskZone.end}. `
                        : ""}
                      {unsafeOptions.length > 0
                        ? "No safe route is available. The routes below are unsafe and may cross waterlogging zones."
                        : usualCrossesWaterlogging
                        ? "No safe route is available, and no unsafe fallback route could be found."
                        : "No drivable route was found in the mapped network."}
                    </Text>
                  </View>
                )}

                {/* Route Option Cards with Apple-green GO button */}
                <ScrollView
                  style={{ maxHeight: 220, flexShrink: 1 }}
                  showsVerticalScrollIndicator={false}
                  contentContainerStyle={{ gap: 8 }}
                >
                  {routeCards.map((rc) => {
                    const isSel = rc.idx === selectedRouteIdx;
                    const cardBg = reduceTransparency
                      ? theme.surface
                      : theme.isDark
                      ? "rgba(44,44,46,0.62)"
                      : "rgba(255,255,255,0.62)";
                    return (
                      <Pressable
                        key={rc.key}
                        onPress={() => setSelectedIdx(rc.idx)}
                        style={[
                          styles.routeCard,
                          {
                            backgroundColor: cardBg,
                            borderColor: isSel ? (rc.unsafe ? theme.red : theme.accent) : theme.border,
                            borderWidth: isSel ? 1.5 : StyleSheet.hairlineWidth,
                          },
                        ]}
                      >
                        <View style={{ flex: 1 }}>
                          <Text style={[styles.routeCardMin, { color: theme.text }]}>
                            {rc.min} min
                          </Text>
                          <Text style={[styles.routeCardMeta, { color: theme.muted }]}>
                            {rc.km} km{rc.fuelInr ? ` · ₹${rc.fuelInr} fuel` : ""}
                            {rc.badge ? ` · ${rc.badge}` : ""}
                          </Text>
                          <Text numberOfLines={2} style={[styles.routeCardNote, { color: rc.unsafe ? theme.red : theme.muted }]}>
                            {rc.subtitle}
                          </Text>
                          {isSel && accessNote ? (
                            <Text numberOfLines={2} style={[styles.routeCardNote, { color: theme.muted }]}>
                              {`Route starts and ends on main roads: ${accessNote}. Use local streets for that part.`}
                            </Text>
                          ) : null}
                          {!rc.unsafe && rc.trafficStatus && (
                            <Text
                              style={[
                                styles.routeCardNote,
                                {
                                  color: theme[rc.trafficStatus],
                                  fontWeight: "600",
                                },
                              ]}
                            >
                              {rc.trafficStatus === "red"
                                ? "Heavy traffic"
                                : rc.trafficStatus === "amber"
                                ? "Moderate traffic"
                                : "Smooth traffic"}
                              {routeCards.length > 1 && rc.share !== undefined && rc.share > 0
                                ? ` · ${Math.round(rc.share * 100)}% load-balanced`
                                : ""}
                            </Text>
                          )}
                        </View>
                        <Pressable
                          accessibilityRole="button"
                          accessibilityLabel={rc.unsafe
                            ? `Proceed on unsafe route taking ${rc.min} minutes`
                            : `Start navigation on route taking ${rc.min} minutes`}
                          onPress={() => beginNavigation(rc)}
                          style={[
                            styles.goBtn,
                            rc.unsafe && { width: 88 },
                            { backgroundColor: rc.unsafe ? theme.red : theme.goGreen },
                          ]}
                        >
                          <Text style={[styles.goBtnTxt, rc.unsafe && { fontSize: 12 }]}>
                            {rc.unsafe ? "GO ANYWAY" : "GO"}
                          </Text>
                        </Pressable>
                      </Pressable>
                    );
                  })}
                </ScrollView>
              </View>
            </Animated.View>
          </GlassSurface>
        </View>
      )}

      {/* Address Search Modal (Clean Light/Dark Glass Style) */}
      <Modal
        visible={pickerFor !== null}
        animationType="slide"
        presentationStyle="pageSheet"
        onRequestClose={Platform.OS === "web" ? undefined : closePicker}
      >
        <KeyboardAvoidingView
          behavior={Platform.OS === "ios" ? "padding" : undefined}
          style={[styles.searchScreen, { backgroundColor: theme.bg }]}
        >
          <View
            style={[
              styles.searchHeader,
              { backgroundColor: theme.surface, borderBottomColor: theme.border },
            ]}
          >
            <Pressable
              accessibilityRole="button"
              accessibilityLabel="Close search"
              hitSlop={8}
              onPress={closePicker}
              style={styles.backBtn}
            >
              <Ionicons name="chevron-back" size={24} color={theme.accent} />
            </Pressable>
            <View style={[styles.searchInputWrap, { backgroundColor: theme.insetBg }]}>
              <Ionicons name="search" size={16} color={theme.muted} />
              <TextInput
                autoFocus
                value={query}
                onChangeText={handleSearchQueryChange}
                placeholder={
                  pickerFor === "origin"
                    ? "Search start in Bengaluru"
                    : "Search destination in Bengaluru"
                }
                placeholderTextColor={theme.muted}
                style={[styles.searchInput, { color: theme.text }]}
                returnKeyType="search"
              />
              {searching ? (
                <ActivityIndicator size="small" color={theme.accent} />
              ) : query.length > 0 ? (
                <Pressable onPress={() => handleSearchQueryChange("")}>
                  <Ionicons name="close-circle" size={18} color={theme.muted} />
                </Pressable>
              ) : null}
            </View>
          </View>

          <ScrollView keyboardShouldPersistTaps="handled" contentContainerStyle={styles.searchList}>
            {pickerFor === "origin" && query.trim().length < 2 && (
              <Pressable
                onPress={() => {
                  props.onRequestGps();
                  props.onSelectOrigin({ name: "Locating...", isGps: true });
                  closePicker();
                }}
                style={[styles.resultRow, { backgroundColor: theme.surface, borderColor: theme.border }]}
              >
                <Ionicons name="navigate" size={18} color={theme.accent} />
                <View style={{ flex: 1 }}>
                  <Text style={[styles.resultName, { color: theme.accent }]}>Your Location</Text>
                  <Text style={[styles.resultSub, { color: theme.muted }]}>Live GPS coordinates</Text>
                </View>
              </Pressable>
            )}

            {query.trim().length < 2 && pickerFor && (
              <Pressable
                onPress={() => enterPinMode(pickerFor)}
                style={[styles.resultRow, { backgroundColor: theme.surface, borderColor: theme.border }]}
              >
                <Ionicons name="map-outline" size={18} color={theme.red} />
                <View style={{ flex: 1 }}>
                  <Text style={[styles.resultName, { color: theme.text }]}>Choose on Map</Text>
                  <Text style={[styles.resultSub, { color: theme.muted }]}>
                    Pan or tap anywhere in Bengaluru
                  </Text>
                </View>
              </Pressable>
            )}

            {query.trim().length >= 2 && (
              <>
                {searchErr && (
                  <Text style={[styles.sectionNote, { color: theme.red }]}>{searchErr}</Text>
                )}
                {!searching && !searchErr && searchResults.length === 0 && (
                  <Text style={[styles.sectionNote, { color: theme.muted }]}>
                    No results found for &quot;{query.trim()}&quot;.
                  </Text>
                )}
                {searchResults.map((item, idx) => (
                  <Pressable
                    key={`${item.name}-${idx}`}
                    onPress={() => handlePickResult(item)}
                    style={[
                      styles.resultRow,
                      { backgroundColor: theme.surface, borderColor: theme.border },
                    ]}
                  >
                    <Ionicons name="location-outline" size={18} color={theme.muted} />
                    <View style={{ flex: 1 }}>
                      <Text style={[styles.resultName, { color: theme.text }]}>{item.name}</Text>
                      <Text numberOfLines={1} style={[styles.resultSub, { color: theme.muted }]}>
                        {item.subtitle}
                      </Text>
                    </View>
                  </Pressable>
                ))}
              </>
            )}

            {query.trim().length < 2 && recentPlaces.length > 0 && (
              <>
                <Text style={[styles.sectionHdr, { color: theme.muted }]}>RECENTS</Text>
                {recentPlaces.map((item, idx) => (
                  <Pressable
                    key={`rec-${item.name}-${idx}`}
                    onPress={() => handlePickResult(item)}
                    style={[
                      styles.resultRow,
                      { backgroundColor: theme.surface, borderColor: theme.border },
                    ]}
                  >
                    <Ionicons name="time-outline" size={18} color={theme.muted} />
                    <View style={{ flex: 1 }}>
                      <Text style={[styles.resultName, { color: theme.text }]}>{item.name}</Text>
                      <Text numberOfLines={1} style={[styles.resultSub, { color: theme.muted }]}>
                        {item.subtitle}
                      </Text>
                    </View>
                  </Pressable>
                ))}
              </>
            )}

            {query.trim().length < 2 && (
              <>
                <Text style={[styles.sectionHdr, { color: theme.muted }]}>BENGALURU LANDMARKS</Text>
                {places.map((p) => (
                  <Pressable
                    key={p.name}
                    onPress={() =>
                      handlePickResult({
                        name: p.name,
                        subtitle: "Bengaluru",
                        lat: p.lat,
                        lon: p.lon,
                      })
                    }
                    style={[
                      styles.resultRow,
                      { backgroundColor: theme.surface, borderColor: theme.border },
                    ]}
                  >
                    <Ionicons name="bookmark-outline" size={16} color={theme.muted} />
                    <Text style={[styles.resultName, { color: theme.text }]}>{p.name}</Text>
                  </Pressable>
                ))}
              </>
            )}
          </ScrollView>
        </KeyboardAvoidingView>
      </Modal>
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1 },
  topLeftAnchor: { position: "absolute", top: 12, left: 14 },
  weatherPill: { borderRadius: 16, paddingHorizontal: 11, paddingVertical: 7, gap: 2 },
  weatherTop: { flexDirection: "row", alignItems: "center", gap: 5 },
  weatherVal: { fontSize: 13, fontWeight: "700" },
  weatherBottom: { flexDirection: "row", alignItems: "center", gap: 5 },
  weatherSub: { fontSize: 11, fontWeight: "600" },
  statusDot: { width: 7, height: 7, borderRadius: 4 },

  rightToolsAnchor: {
    position: "absolute",
    top: 12,
    right: 14,
    zIndex: 30,
    elevation: 20,
    alignItems: "flex-end",
    gap: 8,
  },
  toolsPill: { borderRadius: 22, width: 44, alignItems: "center", paddingVertical: 4 },
  toolBtn: { width: 44, height: 44, alignItems: "center", justifyContent: "center" },
  toolDivider: { width: 26, height: StyleSheet.hairlineWidth },
  layersPopover: { borderRadius: 16, width: 196, paddingHorizontal: 14, paddingVertical: 6 },
  layerRow: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    paddingVertical: 6,
  },
  layerTxt: { fontSize: 13, fontWeight: "500" },
  hairline: { height: StyleSheet.hairlineWidth },
  legacyToolsLink: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    gap: 8,
    minHeight: 40,
  },

  sheetAnchor: { position: "absolute", left: 10, right: 10, bottom: 10 },
  wideDirectionsAnchor: {
    top: undefined,
    left: 16,
    right: undefined,
    bottom: 16,
    width: 390,
  },
  sheet: { borderRadius: 26, paddingHorizontal: 16, paddingBottom: 14, paddingTop: 6, gap: 10 },
  sheetBody: { gap: 10, flexShrink: 1 },
  grabArea: { alignItems: "center", paddingTop: 6, paddingBottom: 10 },
  grabHandle: { width: 42, height: 5, borderRadius: 3, alignSelf: "center" },
  sheetHeaderRow: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
  },
  directionsTitle: { fontSize: 22, fontWeight: "700", letterSpacing: -0.4 },
  headerActions: { flexDirection: "row", alignItems: "center", gap: 8 },
  circleBtn: {
    width: 38,
    height: 38,
    borderRadius: 19,
    alignItems: "center",
    justifyContent: "center",
  },

  modeTrack: { flexDirection: "row", borderRadius: 18, padding: 3 },
  modeBtn: {
    flex: 1,
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    gap: 5,
    paddingVertical: 7,
    borderRadius: 15,
  },
  modeBtnActive: {
    shadowColor: "#000",
    shadowOffset: { width: 0, height: 1 },
    shadowOpacity: 0.1,
    shadowRadius: 3,
    elevation: 2,
  },
  modeTxt: { fontSize: 12, fontWeight: "600" },

  insetCard: { borderRadius: 16, paddingHorizontal: 12, paddingVertical: 4 },
  fromToWrap: { flexDirection: "row", alignItems: "center" },
  fromToRow: { flexDirection: "row", alignItems: "center", gap: 10, paddingVertical: 10 },
  fromDot: { width: 10, height: 10, borderRadius: 5 },
  toSquare: { width: 10, height: 10, borderRadius: 3 },
  fromToTxt: { fontSize: 15, fontWeight: "500", flex: 1 },
  fromToDivider: { height: StyleSheet.hairlineWidth, marginLeft: 20 },
  inlineSwap: { paddingLeft: 10, paddingVertical: 12 },

  filterPillsRow: { gap: 8, paddingVertical: 2 },
  filterPill: {
    flexDirection: "row",
    alignItems: "center",
    gap: 4,
    paddingHorizontal: 12,
    paddingVertical: 7,
    borderRadius: 16,
  },
  filterPillTxt: { fontSize: 13, fontWeight: "600" },

  errBanner: { borderRadius: 12, paddingHorizontal: 12, paddingVertical: 8 },
  errTxt: { fontSize: 12, fontWeight: "600" },

  routeCard: {
    flexDirection: "row",
    alignItems: "center",
    borderRadius: 16,
    padding: 13,
    gap: 12,
    shadowColor: "#000",
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.06,
    shadowRadius: 6,
    elevation: 2,
  },
  routeCardMin: { fontSize: 20, fontWeight: "700", letterSpacing: -0.3 },
  routeCardMeta: { fontSize: 12, fontWeight: "500", marginTop: 1 },
  routeCardNote: { fontSize: 12, marginTop: 2 },
  goBtn: {
    width: 60,
    height: 46,
    borderRadius: 14,
    alignItems: "center",
    justifyContent: "center",
  },
  goBtnTxt: { color: "#fff", fontSize: 16, fontWeight: "800", letterSpacing: 0.4 },

  goBar: {
    borderRadius: 22,
    padding: 16,
    flexDirection: "row",
    alignItems: "center",
    gap: 12,
  },
  navRouteChip: {
    minHeight: 34,
    paddingHorizontal: 10,
    borderRadius: 17,
    borderWidth: StyleSheet.hairlineWidth,
    alignItems: "center",
    justifyContent: "center",
  },
  goMin: { fontSize: 24, fontWeight: "800", letterSpacing: -0.4 },
  goMeta: { fontSize: 13, fontWeight: "600", marginTop: 2 },
  goSub: { fontSize: 12, marginTop: 2 },
  endBtn: {
    minWidth: 68,
    minHeight: 44,
    borderRadius: 14,
    paddingHorizontal: 20,
    alignItems: "center",
    justifyContent: "center",
  },
  endBtnTxt: { color: "#fff", fontSize: 15, fontWeight: "700" },
  recenterAnchor: { alignSelf: "flex-start", marginBottom: 8 },
  goPillsRow: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: 8,
    marginBottom: 8,
  },
  rerouteBanner: {
    borderRadius: 20,
    paddingHorizontal: 14,
    paddingVertical: 12,
    marginBottom: 8,
    gap: 10,
  },
  rerouteTitle: { fontSize: 15, fontWeight: "700", letterSpacing: -0.2 },
  rerouteSub: { fontSize: 12, marginTop: 2 },
  rerouteActions: { flexDirection: "row", gap: 8 },
  keepBtn: {
    flex: 1,
    minHeight: 44,
    borderRadius: 12,
    alignItems: "center",
    justifyContent: "center",
  },
  keepBtnTxt: { fontSize: 14, fontWeight: "600" },
  switchBtn: {
    flex: 1,
    minHeight: 44,
    borderRadius: 12,
    alignItems: "center",
    justifyContent: "center",
  },
  switchBtnTxt: { color: "#fff", fontSize: 14, fontWeight: "700" },
  recenterPill: {
    flexDirection: "row",
    alignItems: "center",
    gap: 6,
    minHeight: 44,
    paddingHorizontal: 14,
    borderRadius: 22,
  },
  recenterTxt: { fontSize: 14, fontWeight: "700" },

  centerPinWrap: {
    position: "absolute",
    top: "50%",
    left: "50%",
    marginLeft: -21,
    marginTop: -40,
    alignItems: "center",
  },
  centerPinDot: {
    width: 6,
    height: 6,
    borderRadius: 3,
    backgroundColor: "rgba(0,0,0,0.4)",
    marginTop: -4,
  },
  pinBarTop: { flexDirection: "row", alignItems: "center", gap: 8 },
  pinInfoRow: { flexDirection: "row", alignItems: "center", gap: 10 },
  primaryCta: { borderRadius: 14, paddingVertical: 13, alignItems: "center" },
  primaryCtaTxt: { color: "#fff", fontSize: 15, fontWeight: "700" },

  searchScreen: { flex: 1, paddingTop: Platform.OS === "ios" ? 14 : 12 },
  searchHeader: {
    flexDirection: "row",
    alignItems: "center",
    paddingHorizontal: 12,
    paddingVertical: 10,
    borderBottomWidth: StyleSheet.hairlineWidth,
    gap: 8,
  },
  backBtn: { padding: 4 },
  searchInputWrap: {
    flex: 1,
    flexDirection: "row",
    alignItems: "center",
    borderRadius: 12,
    paddingHorizontal: 10,
    paddingVertical: 8,
    gap: 8,
  },
  searchInput: { flex: 1, fontSize: 15, padding: 0 },
  searchList: { padding: 14, gap: 8 },
  sectionHdr: { fontSize: 11, fontWeight: "700", letterSpacing: 0.6, marginTop: 8, marginBottom: 2 },
  sectionNote: { fontSize: 13, paddingVertical: 8 },
  resultRow: {
    flexDirection: "row",
    alignItems: "center",
    borderWidth: StyleSheet.hairlineWidth,
    borderRadius: 14,
    padding: 13,
    gap: 12,
  },
  resultName: { fontSize: 15, fontWeight: "600" },
  resultSub: { fontSize: 12, marginTop: 2 },
});
