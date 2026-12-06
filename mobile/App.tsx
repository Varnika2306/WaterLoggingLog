import React, { useCallback, useEffect, useState } from "react";
import { Pressable, StatusBar, StyleSheet, Text, View } from "react-native";
import AsyncStorage from "@react-native-async-storage/async-storage";
import * as Location from "expo-location";
import { SafeAreaProvider, SafeAreaView } from "react-native-safe-area-context";
import { Ionicons } from "@expo/vector-icons";

import {
  DEFAULT_BASE_URL,
  FALLBACK_BASE_URL,
  fetchMeta,
  fetchMlLive,
  fetchMlReplay,
  fetchReverseGeocode,
  postAssess,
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
} from "./src/types";
import RouteScreen from "./src/screens/RouteScreen";
import AlertsScreen from "./src/screens/AlertsScreen";
import SettingsScreen from "./src/screens/SettingsScreen";

type TabKey = "route" | "alerts" | "settings";

const STORAGE_URL = "wl_base_url";
const STORAGE_DARK = "wl_dark_mode";
const STORAGE_RECENT = "wl_recent_places";

function MainApp() {
  const [tab, setTab] = useState<TabKey>("route");
  const [baseUrl, setBaseUrl] = useState(DEFAULT_BASE_URL);
  const [darkMode, setDarkMode] = useState(true);
  const [showZones, setShowZones] = useState(true);
  const [showStreetSpots, setShowStreetSpots] = useState(true);

  const [mode, setMode] = useState<AssessMode>("replay");
  const [mlDay, setMlDay] = useState(0);
  const [rainToday, setRainToday] = useState(30);
  const [demand, setDemand] = useState(2500);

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
  const [assess, setAssess] = useState<AssessResponse | null>(null);
  const [mlLive, setMlLive] = useState<MlLiveResponse | null>(null);
  const [mlReplay, setMlReplay] = useState<MlReplayResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const theme = darkMode ? DARK_THEME : LIGHT_THEME;

  // Load persisted settings & recent searches on boot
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
      } catch {
        // ignore storage errors
      }
    })();
  }, []);

  const handleSaveBaseUrl = useCallback((url: string) => {
    setBaseUrl(url);
    AsyncStorage.setItem(STORAGE_URL, url).catch(() => {});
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
        setError("Location permission denied — using previous start point.");
        setOriginPlace({ name: "Koramangala (Forum)", lat: 12.9346, lon: 77.6115 });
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
        // fall back to generic GPS label
      }
      setOriginPlace({ name: label, lat: coords[0], lon: coords[1], isGps: true });
    } catch {
      setError("Could not get GPS fix — using preset start point.");
      setOriginPlace({ name: "Koramangala (Forum)", lat: 12.9346, lon: 77.6115 });
    }
  }, [baseUrl]);

  // Load meta + ML ward summaries whenever baseUrl changes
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

  // Run /api/assess whenever route/mode/demand parameters change
  const runAssess = useCallback(async () => {
    if (originPlace.isGps && (originPlace.lat === undefined || originPlace.lon === undefined)) {
      return; // wait for GPS fix before routing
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
      setAssess(res);
    } catch (e: any) {
      setError(e?.message || "Cannot reach backend — check Settings.");
    } finally {
      setLoading(false);
    }
  }, [baseUrl, mode, mlDay, rainToday, demand, originPlace, destPlace]);

  useEffect(() => {
    runAssess();
  }, [runAssess]);

  return (
    <SafeAreaView style={[styles.safe, { backgroundColor: theme.surface }]} edges={["top", "bottom"]}>
      <StatusBar barStyle={darkMode ? "light-content" : "dark-content"} />
      <View style={styles.content}>
        {tab === "route" && (
          <RouteScreen
            theme={theme}
            baseUrl={baseUrl}
            places={meta?.places ?? []}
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
            originPlace={originPlace}
            destPlace={destPlace}
            gpsCoords={gpsCoords}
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
            showStreetSpots={showStreetSpots}
          />
        )}

        {tab === "alerts" && (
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
        )}

        {tab === "settings" && (
          <SettingsScreen
            theme={theme}
            baseUrl={baseUrl}
            onSaveBaseUrl={handleSaveBaseUrl}
            darkMode={darkMode}
            onToggleDarkMode={handleToggleDarkMode}
            showZones={showZones}
            onToggleZones={setShowZones}
            showStreetSpots={showStreetSpots}
            onToggleStreetSpots={setShowStreetSpots}
          />
        )}
      </View>

      {/* Bottom Tab Bar */}
      <View style={[styles.tabBar, { backgroundColor: theme.surface, borderTopColor: theme.border }]}>
        {(
          [
            ["route", "Route", "navigate-outline"],
            ["alerts", "Alerts", "warning-outline"],
            ["settings", "Settings", "settings-outline"],
          ] as [TabKey, string, keyof typeof Ionicons.glyphMap][]
        ).map(([key, label, icon]) => {
          const active = tab === key;
          return (
            <Pressable key={key} onPress={() => setTab(key)} style={styles.tabBtn}>
              <Ionicons name={icon} size={20} color={active ? theme.accent : theme.muted} />
              <Text style={[styles.tabLbl, { color: active ? theme.accent : theme.muted }]}>
                {label}
              </Text>
            </Pressable>
          );
        })}
      </View>
    </SafeAreaView>
  );
}

export default function App() {
  return (
    <SafeAreaProvider>
      <MainApp />
    </SafeAreaProvider>
  );
}

const styles = StyleSheet.create({
  safe: { flex: 1 },
  content: { flex: 1 },
  tabBar: {
    flexDirection: "row",
    borderTopWidth: 1,
    paddingVertical: 6,
  },
  tabBtn: {
    flex: 1,
    alignItems: "center",
    justifyContent: "center",
    gap: 2,
  },
  tabLbl: { fontSize: 11, fontWeight: "600" },
});
