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
  postAssess,
} from "./src/api";
import { DARK_THEME, LIGHT_THEME } from "./src/theme";
import {
  AssessMode,
  AssessResponse,
  MetaResponse,
  MlLiveResponse,
  MlReplayResponse,
} from "./src/types";
import RouteScreen from "./src/screens/RouteScreen";
import AlertsScreen from "./src/screens/AlertsScreen";
import SettingsScreen from "./src/screens/SettingsScreen";

type TabKey = "route" | "alerts" | "settings";

const STORAGE_URL = "wl_base_url";
const STORAGE_DARK = "wl_dark_mode";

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
  const [origin, setOrigin] = useState("Koramangala (Forum)");
  const [dest, setDest] = useState("Marathahalli");
  const [useGps, setUseGps] = useState(false);
  const [gpsCoords, setGpsCoords] = useState<[number, number] | null>(null);

  const [meta, setMeta] = useState<MetaResponse | null>(null);
  const [assess, setAssess] = useState<AssessResponse | null>(null);
  const [mlLive, setMlLive] = useState<MlLiveResponse | null>(null);
  const [mlReplay, setMlReplay] = useState<MlReplayResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const theme = darkMode ? DARK_THEME : LIGHT_THEME;

  // Load persisted settings on boot (ignore old placeholder if we auto-detected a real LAN IP)
  useEffect(() => {
    (async () => {
      try {
        const savedUrl = await AsyncStorage.getItem(STORAGE_URL);
        if (savedUrl && !(savedUrl === FALLBACK_BASE_URL && DEFAULT_BASE_URL !== FALLBACK_BASE_URL)) {
          setBaseUrl(savedUrl);
        }
        const savedDark = await AsyncStorage.getItem(STORAGE_DARK);
        if (savedDark !== null) setDarkMode(savedDark === "1");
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

  const requestGps = useCallback(async () => {
    try {
      const { status } = await Location.requestForegroundPermissionsAsync();
      if (status !== "granted") {
        setError("Location permission denied — using preset start point.");
        setUseGps(false);
        return;
      }
      const pos = await Location.getCurrentPositionAsync({
        accuracy: Location.Accuracy.Balanced,
      });
      setGpsCoords([pos.coords.latitude, pos.coords.longitude]);
    } catch {
      setError("Could not get GPS fix — using preset start point.");
      setUseGps(false);
    }
  }, []);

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
        origin,
        dest,
        origin_coords: useGps && gpsCoords ? gpsCoords : null,
      });
      setAssess(res);
    } catch (e: any) {
      setError(e?.message || "Cannot reach backend — check Settings.");
    } finally {
      setLoading(false);
    }
  }, [baseUrl, mode, mlDay, rainToday, demand, origin, dest, useGps, gpsCoords]);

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
            places={meta?.places ?? []}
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
            origin={origin}
            dest={dest}
            useGps={useGps}
            gpsCoords={gpsCoords}
            onSelectOrigin={(name, gps) => {
              setUseGps(gps);
              if (!gps) setOrigin(name);
            }}
            onSelectDest={setDest}
            onSwap={() => {
              setUseGps(false);
              setOrigin(dest);
              setDest(origin);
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
