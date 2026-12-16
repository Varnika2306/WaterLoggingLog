import React, { useCallback, useEffect, useRef, useState } from "react";
import { Modal, Platform, Pressable, StatusBar, StyleSheet, Text, useColorScheme, View } from "react-native";
import AsyncStorage from "@react-native-async-storage/async-storage";
import * as Location from "expo-location";
import { SafeAreaProvider, SafeAreaView } from "react-native-safe-area-context";
import { Ionicons } from "@expo/vector-icons";
import ErrorBoundary from "./src/components/ErrorBoundary";

import {
  DEFAULT_BASE_URL,
  FALLBACK_BASE_URL,
  fetchMeta,
  fetchMlLive,
  fetchMlReplay,
  fetchReverseGeocode,
  postAssess,
  setDemoKey,
} from "./src/api";
import { DARK_THEME, LIGHT_THEME } from "./src/theme";
import {
  AssessMode,
  AssessResponse,
  GeoResult,
  MetaResponse,
  MlLiveResponse,
  MlReplayResponse,
  SelectedPlace,
  TrafficLevel,
  TrafficPeriod,
} from "./src/types";
import RouteScreen from "./src/screens/RouteScreen";
import AlertsScreen from "./src/screens/AlertsScreen";
import SettingsScreen from "./src/screens/SettingsScreen";

const STORAGE_URL = "wl_base_url";
const STORAGE_DARK = "wl_dark_mode";
const STORAGE_RECENT = "wl_recent_places";
const STORAGE_DEMO_KEY = "wl_demo_key";

function MainApp() {
  const systemScheme = useColorScheme();
  const [alertsOpen, setAlertsOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);

  const [baseUrl, setBaseUrl] = useState(DEFAULT_BASE_URL);
  const [demoKey, setDemoKeyState] = useState("");
  const [darkMode, setDarkMode] = useState(systemScheme === "dark"); // Follow system appearance by default
  const [showZones, setShowZones] = useState(true);
  const [showStreetSpots, setShowStreetSpots] = useState(true);

  const [mode, setMode] = useState<AssessMode>("replay");
  const [mlDay, setMlDay] = useState(0);
  const [rainToday, setRainToday] = useState(30);
  const [demand, setDemand] = useState(1200);
  const [trafficPeriod, setTrafficPeriod] = useState<TrafficPeriod>("current");
  const [trafficLevel, setTrafficLevel] = useState<TrafficLevel>("typical");
  const [maxRoutes, setMaxRoutes] = useState(3);
  const [maxRouteShare, setMaxRouteShare] = useState(0.8);

  const [originPlace, setOriginPlace] = useState<SelectedPlace>({
    name: "Koramangala (Forum)",
    lat: 12.9346,
    lon: 77.6115,
  });
  const [destPlace, setDestPlace] = useState<SelectedPlace>({
    name: "Marathahalli",
    lat: 12.9592,
    lon: 77.6974,
  });
  const [recentPlaces, setRecentPlaces] = useState<GeoResult[]>([]);
  const [gpsCoords, setGpsCoords] = useState<[number, number] | null>(null);

  const [meta, setMeta] = useState<MetaResponse | null>(null);
  // Scenario what-if: block one culvert and see the effect on routes and the Clear first list
  const [culvert, setCulvert] = useState<string | null>(null);
  const [culvertBlockage, setCulvertBlockage] = useState(0.9);
  const [blockage, setBlockage] = useState(0.2);
  const [assess, setAssess] = useState<AssessResponse | null>(null);
  const [mlLive, setMlLive] = useState<MlLiveResponse | null>(null);
  const [mlReplay, setMlReplay] = useState<MlReplayResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const assessRequestId = useRef(0);

  const theme = darkMode ? DARK_THEME : LIGHT_THEME;

  useEffect(() => {
    if (Platform.OS !== "web") return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || (!settingsOpen && !alertsOpen)) return;
      event.preventDefault();
      event.stopPropagation();
      if (settingsOpen) setSettingsOpen(false);
      else setAlertsOpen(false);
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [alertsOpen, settingsOpen]);

  useEffect(() => {
    (async () => {
      try {
        const savedUrl = await AsyncStorage.getItem(STORAGE_URL);
        if (savedUrl && !(savedUrl === FALLBACK_BASE_URL && DEFAULT_BASE_URL !== FALLBACK_BASE_URL)) {
          setBaseUrl(savedUrl);
        }
        const savedDark = await AsyncStorage.getItem(STORAGE_DARK);
        if (savedDark !== null) setDarkMode(savedDark === "1");
        const savedRecent = await AsyncStorage.getItem(STORAGE_RECENT);
        if (savedRecent) setRecentPlaces(JSON.parse(savedRecent));
        const savedKey = await AsyncStorage.getItem(STORAGE_DEMO_KEY);
        if (savedKey) {
          setDemoKeyState(savedKey);
          setDemoKey(savedKey);
        }
      } catch {
        // ignore storage errors
      }
    })();
  }, []);

  const handleSaveBaseUrl = useCallback((url: string) => {
    setBaseUrl(url);
    AsyncStorage.setItem(STORAGE_URL, url).catch(() => {});
  }, []);

  const handleSaveDemoKey = useCallback((key: string) => {
    setDemoKeyState(key);
    setDemoKey(key);
    AsyncStorage.setItem(STORAGE_DEMO_KEY, key).catch(() => {});
  }, []);

  const handleToggleDarkMode = useCallback((v: boolean) => {
    setDarkMode(v);
    AsyncStorage.setItem(STORAGE_DARK, v ? "1" : "0").catch(() => {});
  }, []);

  const pushRecent = useCallback((p: SelectedPlace) => {
    if (p.isGps || p.lat === undefined || p.lon === undefined) return;
    const item: GeoResult = {
      name: p.name,
      subtitle: p.subtitle || "Bengaluru",
      lat: p.lat,
      lon: p.lon,
    };
    setRecentPlaces((prev) => {
      const next = [item, ...prev.filter((x) => x.name !== item.name)].slice(0, 6);
      AsyncStorage.setItem(STORAGE_RECENT, JSON.stringify(next)).catch(() => {});
      return next;
    });
  }, []);

  const requestGps = useCallback(async () => {
    try {
      const { status } = await Location.requestForegroundPermissionsAsync();
      if (status !== "granted") {
        setError("Location permission denied — using preset start point.");
        return;
      }
      const pos = await Location.getCurrentPositionAsync({
        accuracy: Location.Accuracy.Balanced,
      });
      const coords: [number, number] = [pos.coords.latitude, pos.coords.longitude];
      setGpsCoords(coords);
      let label = "My Location";
      try {
        const rev = await fetchReverseGeocode(baseUrl, coords[0], coords[1]);
        if (rev?.name) label = rev.name;
      } catch {
        // ignore reverse geocode failures
      }
      setOriginPlace({ name: label, lat: coords[0], lon: coords[1], isGps: true });
    } catch {
      setError("Could not get GPS fix — using preset start point.");
    }
  }, [baseUrl]);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const m = await fetchMeta(baseUrl);
        if (!cancelled) setMeta(m);
      } catch {
        // handled by assess error banner
      }
      fetchMlReplay(baseUrl)
        .then((r) => !cancelled && setMlReplay(r))
        .catch(() => {});
      fetchMlLive(baseUrl)
        .then((r) => !cancelled && setMlLive(r))
        .catch(() => {});
    })();
    return () => {
      cancelled = true;
    };
  }, [baseUrl]);

  const runAssess = useCallback(async () => {
    const requestId = ++assessRequestId.current;
    if (originPlace.isGps && (originPlace.lat === undefined || originPlace.lon === undefined)) {
      setLoading(false);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await postAssess(baseUrl, {
        mode,
        risk_source: "ml",
        ml_day: mlDay,
        ml_date: mode === "replay" ? "2025-05-19" : null,
        rain_today: rainToday,
        demand,
        traffic_period: trafficPeriod,
        traffic_level: trafficLevel,
        max_routes: maxRoutes,
        max_route_share: maxRouteShare,
        ...(mode === "scenario"
          ? { blockage, culvert, culvert_blockage: culvertBlockage }
          : {}),
        origin: originPlace.name,
        dest: destPlace.name,
        origin_coords:
          originPlace.lat !== undefined && originPlace.lon !== undefined
            ? [originPlace.lat, originPlace.lon]
            : null,
        dest_coords:
          destPlace.lat !== undefined && destPlace.lon !== undefined
            ? [destPlace.lat, destPlace.lon]
            : null,
      });
      if (requestId === assessRequestId.current) setAssess(res);
    } catch (e: any) {
      if (requestId === assessRequestId.current) {
        setAssess(null);
        setError(e?.message || "Cannot reach backend — tap ⚙ to set server URL.");
      }
    } finally {
      if (requestId === assessRequestId.current) setLoading(false);
    }
  }, [
    baseUrl, mode, mlDay, rainToday, demand, trafficPeriod, trafficLevel, maxRoutes, maxRouteShare,
    originPlace, destPlace, blockage, culvert, culvertBlockage,
  ]);

  const handleNavigationLocation = useCallback(
    (location: { latitude: number; longitude: number }) => {
      setOriginPlace((current) => ({
        ...current,
        name: current.isGps ? current.name : "Current location",
        lat: location.latitude,
        lon: location.longitude,
        isGps: true,
      }));
    },
    [],
  );

  useEffect(() => {
    runAssess();
  }, [runAssess]);

  return (
    <SafeAreaView style={[styles.safe, { backgroundColor: theme.bg }]} edges={["top", "bottom"]}>
      <StatusBar barStyle={darkMode ? "light-content" : "dark-content"} />
      <RouteScreen
        theme={theme}
        baseUrl={baseUrl}
        places={meta?.places ?? []}
        culverts={meta?.culverts ?? []}
        culvert={culvert}
        onChangeCulvert={setCulvert}
        blockage={blockage}
        onChangeBlockage={setBlockage}
        culvertBlockage={culvertBlockage}
        onChangeCulvertBlockage={setCulvertBlockage}
        recentPlaces={recentPlaces}
        assess={assess}
        loading={loading}
        error={error}
        mode={mode}
        onChangeMode={setMode}
        mlDay={mlDay}
        onChangeMlDay={setMlDay}
        rainToday={rainToday}
        onChangeRainToday={setRainToday}
        demand={demand}
        onChangeDemand={setDemand}
        trafficPeriod={trafficPeriod}
        onChangeTrafficPeriod={setTrafficPeriod}
        trafficLevel={trafficLevel}
        onChangeTrafficLevel={setTrafficLevel}
        maxRoutes={maxRoutes}
        onChangeMaxRoutes={setMaxRoutes}
        maxRouteShare={maxRouteShare}
        onChangeMaxRouteShare={setMaxRouteShare}
        originPlace={originPlace}
        destPlace={destPlace}
        gpsCoords={gpsCoords}
        onNavigationLocation={handleNavigationLocation}
        onSelectOrigin={(p) => {
          setOriginPlace(p);
          pushRecent(p);
        }}
        onSelectDest={(p) => {
          setDestPlace(p);
          pushRecent(p);
        }}
        onSwap={() => {
          const prevO = originPlace;
          const prevD = destPlace;
          setOriginPlace({ ...prevD, isGps: false });
          setDestPlace({ ...prevO, isGps: false });
        }}
        onRequestGps={requestGps}
        onRetry={runAssess}
        showZones={showZones}
        onToggleZones={setShowZones}
        showStreetSpots={showStreetSpots}
        onToggleStreetSpots={setShowStreetSpots}
        darkMode={darkMode}
        onToggleDarkMode={handleToggleDarkMode}
        onOpenAlerts={() => setAlertsOpen(true)}
        onOpenSettings={() => setSettingsOpen(true)}
      />

      {/* Alerts & Forecast Sheet */}
      <Modal
        visible={alertsOpen}
        animationType="slide"
        presentationStyle="pageSheet"
        onRequestClose={() => setAlertsOpen(false)}
      >
        <View style={[styles.modalWrap, { backgroundColor: theme.bg }]}>
          <View style={[styles.modalBar, { backgroundColor: theme.surface, borderBottomColor: theme.border }]}>
            <Text style={[styles.modalBarTitle, { color: theme.text }]}>Flood Alerts</Text>
            <Pressable
              accessibilityRole="button"
              accessibilityLabel="Close flood alerts"
              hitSlop={8}
              onPress={() => setAlertsOpen(false)}
              style={[styles.closePill, { backgroundColor: theme.insetBg }]}
            >
              <Ionicons name="close" size={18} color={theme.text} />
            </Pressable>
          </View>
          <AlertsScreen
            theme={theme}
            mode={mode}
            mlDay={mlDay}
            onChangeMlDay={setMlDay}
            assess={assess}
            mlLive={mlLive}
            mlReplay={mlReplay}
            gpsCoords={gpsCoords}
          />
        </View>
      </Modal>

      {/* Settings Sheet */}
      <Modal
        visible={settingsOpen}
        animationType="slide"
        presentationStyle="pageSheet"
        onRequestClose={() => setSettingsOpen(false)}
      >
        <View style={[styles.modalWrap, { backgroundColor: theme.bg }]}>
          <View style={[styles.modalBar, { backgroundColor: theme.surface, borderBottomColor: theme.border }]}>
            <Text style={[styles.modalBarTitle, { color: theme.text }]}>Settings</Text>
            <Pressable
              accessibilityRole="button"
              accessibilityLabel="Close settings"
              hitSlop={8}
              onPress={() => setSettingsOpen(false)}
              style={[styles.closePill, { backgroundColor: theme.insetBg }]}
            >
              <Ionicons name="close" size={18} color={theme.text} />
            </Pressable>
          </View>
          {settingsOpen && (
            <SettingsScreen
              theme={theme}
              baseUrl={baseUrl}
              onSaveBaseUrl={handleSaveBaseUrl}
              demoKey={demoKey}
              onSaveDemoKey={handleSaveDemoKey}
              darkMode={darkMode}
              onToggleDarkMode={handleToggleDarkMode}
              showZones={showZones}
              onToggleZones={setShowZones}
              showStreetSpots={showStreetSpots}
              onToggleStreetSpots={setShowStreetSpots}
            />
          )}
        </View>
      </Modal>
    </SafeAreaView>
  );
}

export default function App() {
  return (
    <ErrorBoundary>
      <SafeAreaProvider>
        <MainApp />
      </SafeAreaProvider>
    </ErrorBoundary>
  );
}

const styles = StyleSheet.create({
  safe: { flex: 1 },
  modalWrap: { flex: 1, paddingTop: Platform.OS === "ios" ? 8 : 0 },
  modalBar: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    paddingHorizontal: 16,
    paddingVertical: 12,
    borderBottomWidth: StyleSheet.hairlineWidth,
  },
  modalBarTitle: { fontSize: 17, fontWeight: "700" },
  closePill: {
    width: 30,
    height: 30,
    borderRadius: 15,
    alignItems: "center",
    justifyContent: "center",
  },
});
