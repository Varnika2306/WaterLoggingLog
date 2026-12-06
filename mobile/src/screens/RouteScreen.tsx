import React, { useEffect, useRef, useState } from "react";
import {
  ActivityIndicator,
  KeyboardAvoidingView,
  Modal,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
} from "react-native";
import MapView, { Circle, Marker, Polyline } from "react-native-maps";
import { Ionicons } from "@expo/vector-icons";
import { fetchGeocode } from "../api";
import { AssessMode, AssessResponse, GeoResult, Place, SelectedPlace } from "../types";
import { ThemePalette } from "../theme";

interface Props {
  theme: ThemePalette;
  baseUrl: string;
  places: Place[];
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
  originPlace: SelectedPlace;
  destPlace: SelectedPlace;
  gpsCoords: [number, number] | null;
  onSelectOrigin: (p: SelectedPlace) => void;
  onSelectDest: (p: SelectedPlace) => void;
  onSwap: () => void;
  onRequestGps: () => void;
  onRetry: () => void;
  showZones: boolean;
  showStreetSpots: boolean;
}

const BENGALURU_REGION = {
  latitude: 12.95,
  longitude: 77.62,
  latitudeDelta: 0.17,
  longitudeDelta: 0.17,
};

const DEMAND_PRESETS = [
  { label: "Light", value: 500 },
  { label: "Normal", value: 2500 },
  { label: "Rush", value: 4500 },
];

export default function RouteScreen(props: Props) {
  const { theme, places, recentPlaces, assess, loading, error } = props;
  const mapRef = useRef<MapView>(null);
  const [pickerFor, setPickerFor] = useState<"origin" | "dest" | null>(null);
  const [sheetExpanded, setSheetExpanded] = useState(true);

  // Google Maps-style live search state
  const [query, setQuery] = useState("");
  const [searching, setSearching] = useState(false);
  const [searchResults, setSearchResults] = useState<GeoResult[]>([]);
  const [searchErr, setSearchErr] = useState<string | null>(null);

  useEffect(() => {
    if (pickerFor === null) {
      setQuery("");
      setSearchResults([]);
      setSearchErr(null);
      return;
    }
    const q = query.trim();
    if (q.length < 2) {
      setSearchResults([]);
      setSearchErr(null);
      setSearching(false);
      return;
    }
    let cancelled = false;
    setSearching(true);
    setSearchErr(null);
    const t = setTimeout(async () => {
      try {
        const res = await fetchGeocode(props.baseUrl, q, 10);
        if (!cancelled) setSearchResults(res.results);
      } catch (e: any) {
        if (!cancelled) setSearchErr(e?.message || "Search failed");
      } finally {
        if (!cancelled) setSearching(false);
      }
    }, 320);
    return () => {
      cancelled = true;
      clearTimeout(t);
    };
  }, [query, pickerFor, props.baseUrl]);

  useEffect(() => {
    if (!assess?.route?.usual || !mapRef.current) return;
    const pts = assess.route.usual.latlon.map(([lat, lon]) => ({
      latitude: lat,
      longitude: lon,
    }));
    if (assess.route.safe) {
      assess.route.safe.latlon.forEach(([lat, lon]) =>
        pts.push({ latitude: lat, longitude: lon })
      );
    }
    if (pts.length >= 2) {
      mapRef.current.fitToCoordinates(pts, {
        edgePadding: { top: 155, right: 32, bottom: 220, left: 32 },
        animated: true,
      });
    }
  }, [
    assess?.route?.usual?.km,
    assess?.route?.safe?.km,
    props.originPlace.name,
    props.originPlace.lat,
    props.destPlace.name,
    props.destPlace.lat,
  ]);

  const routeColors = [theme.routeA, theme.routeB, theme.routeC];
  const usual = assess?.route?.usual ?? null;
  const safe = assess?.route?.safe ?? null;
  const options = assess?.route?.options ?? [];
  const split = assess?.route?.split ?? null;
  const hasDetour = Boolean(usual && safe && usual.crosses.length > 0);

  const statusBanner = (() => {
    if (!usual) return { color: theme.red, text: "No road route found between these points." };
    if (!usual.crosses.length) {
      return {
        color: theme.green,
        text: `Usual route is clear · ${usual.km} km · ${usual.min} min${usual.fuel_inr ? ` · ~₹${usual.fuel_inr} fuel` : ""}`,
      };
    }
    if (!safe) return { color: theme.red, text: "No dry detour available — consider delaying trip." };
    const extraMin = safe.min - usual.min;
    const extraFuel =
      safe.fuel_inr !== undefined && usual.fuel_inr !== undefined
        ? safe.fuel_inr - usual.fuel_inr
        : null;
    const fuelPart = extraFuel !== null ? ` · ${extraFuel >= 0 ? "+" : ""}₹${extraFuel} fuel` : "";
    if (safe.fallback) {
      return {
        color: theme.amber,
        text: `Practical low-risk route (${safe.km} km, ${extraMin >= 0 ? "+" : ""}${extraMin} min${fuelPart}) — avoids major detours`,
      };
    }
    return {
      color: theme.green,
      text: `Detour avoids ${usual.crosses.length} flood spot${usual.crosses.length > 1 ? "s" : ""} (${safe.km} km, ${extraMin >= 0 ? "+" : ""}${extraMin} min${fuelPart})`,
    };
  })();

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
    setPickerFor(null);
  };

  return (
    <View style={[styles.container, { backgroundColor: theme.bg }]}>
      <MapView ref={mapRef} style={StyleSheet.absoluteFill} initialRegion={BENGALURU_REGION}>
        {/* Hotspot flood zones */}
        {props.showZones &&
          assess?.hotspots
            .filter((h) => h.status === "red" || h.status === "amber")
            .map((h) => (
              <Circle
                key={`z-${h.id}`}
                center={{ latitude: h.lat, longitude: h.lon }}
                radius={h.status === "red" ? 180 : 140}
                strokeColor={h.status === "red" ? theme.red : theme.amber}
                fillColor={h.status === "red" ? "rgba(220,38,38,0.16)" : "rgba(217,119,6,0.16)"}
                strokeWidth={1.2}
              />
            ))}

        {/* Stage 1 street spots on ML/replay days */}
        {props.showStreetSpots &&
          assess?.street_spots.slice(0, 120).map((sp, i) => (
            <Circle
              key={`sp-${i}`}
              center={{ latitude: sp.lat, longitude: sp.lon }}
              radius={60}
              strokeColor={sp.status === "red" ? theme.red : theme.amber}
              fillColor={sp.status === "red" ? "rgba(220,38,38,0.28)" : "rgba(217,119,6,0.22)"}
              strokeWidth={1}
            />
          ))}

        {/* Usual route */}
        {usual && (
          <Polyline
            coordinates={usual.latlon.map(([lat, lon]) => ({ latitude: lat, longitude: lon }))}
            strokeColor={theme.routeUsual}
            strokeWidth={hasDetour ? 3 : 5}
            lineDashPattern={hasDetour ? [6, 6] : undefined}
          />
        )}

        {/* Safe alternative routes A, B, C */}
        {hasDetour &&
          options.map((opt, idx) => (
            <Polyline
              key={`opt-${opt.label}`}
              coordinates={opt.latlon.map(([lat, lon]) => ({ latitude: lat, longitude: lon }))}
              strokeColor={routeColors[idx % routeColors.length]}
              strokeWidth={idx === 0 ? 5 : 3.5}
            />
          ))}

        {/* Hotspot markers */}
        {assess?.hotspots.map((h) => (
          <Marker
            key={`m-${h.id}`}
            coordinate={{ latitude: h.lat, longitude: h.lon }}
            title={h.name}
            description={
              h.ml
                ? `Ward: ${h.ml.ward} (${h.ml.level}, ${h.ml.times_usual}x usual)`
                : `Rain ${h.rain} / ${h.threshold} mm/h · ${h.status.toUpperCase()}`
            }
            pinColor={h.status === "red" ? theme.red : h.status === "amber" ? theme.amber : theme.green}
          />
        ))}

        {/* Start (A) & Destination (B) pins */}
        {usual && usual.latlon.length > 0 && (
          <>
            <Marker
              coordinate={{ latitude: usual.latlon[0][0], longitude: usual.latlon[0][1] }}
              title={`Start: ${props.originPlace.name}`}
              pinColor={theme.accent}
            />
            <Marker
              coordinate={{
                latitude: usual.latlon[usual.latlon.length - 1][0],
                longitude: usual.latlon[usual.latlon.length - 1][1],
              }}
              title={`Destination: ${props.destPlace.name}`}
              pinColor={theme.routeC}
            />
          </>
        )}
      </MapView>

      {/* Top Floating Controls */}
      <View style={[styles.topCard, { backgroundColor: theme.surface, borderColor: theme.border }]}>
        <View style={[styles.segmented, { borderColor: theme.border, backgroundColor: theme.surface2 }]}>
          {(
            [
              ["live", "Live ML"],
              ["replay", "19 May Replay"],
              ["scenario", "Scenario"],
            ] as [AssessMode, string][]
          ).map(([m, label]) => {
            const active = props.mode === m;
            return (
              <Pressable
                key={m}
                onPress={() => props.onChangeMode(m)}
                style={[
                  styles.segBtn,
                  active && { backgroundColor: theme.surface, borderColor: theme.border },
                ]}
              >
                <Text style={[styles.segText, { color: active ? theme.text : theme.muted }]}>
                  {label}
                </Text>
              </Pressable>
            );
          })}
        </View>

        <View style={styles.routeRow}>
          <View style={styles.routeInputs}>
            <Pressable
              onPress={() => setPickerFor("origin")}
              style={[styles.placeBtn, { backgroundColor: theme.surface2, borderColor: theme.border }]}
            >
              <Text style={[styles.badgeA, { backgroundColor: theme.accent }]}>A</Text>
              <Text numberOfLines={1} style={[styles.placeText, { color: theme.text }]}>
                {props.originPlace.isGps
                  ? `GPS · ${props.originPlace.name}`
                  : props.originPlace.name}
              </Text>
              <Ionicons name="search" size={14} color={theme.muted} />
            </Pressable>
            <Pressable
              onPress={() => setPickerFor("dest")}
              style={[styles.placeBtn, { backgroundColor: theme.surface2, borderColor: theme.border }]}
            >
              <Text style={[styles.badgeB, { backgroundColor: theme.text, color: theme.surface }]}>B</Text>
              <Text numberOfLines={1} style={[styles.placeText, { color: theme.text }]}>
                {props.destPlace.name}
              </Text>
              <Ionicons name="search" size={14} color={theme.muted} />
            </Pressable>
          </View>
          <Pressable
            onPress={props.onSwap}
            style={[styles.swapBtn, { backgroundColor: theme.surface2, borderColor: theme.border }]}
          >
            <Ionicons name="swap-vertical" size={18} color={theme.text} />
          </Pressable>
        </View>

        {props.mode === "scenario" && (
          <View style={styles.chipRow}>
            {[0, 30, 50, 75].map((mm) => {
              const active = props.rainToday === mm;
              return (
                <Pressable
                  key={mm}
                  onPress={() => props.onChangeRainToday(mm)}
                  style={[
                    styles.chip,
                    {
                      borderColor: active ? theme.accent : theme.border,
                      backgroundColor: active ? theme.accentSoft : theme.surface2,
                    },
                  ]}
                >
                  <Text style={[styles.chipText, { color: active ? theme.accent : theme.muted }]}>
                    {mm === 0 ? "Dry" : `${mm} mm/h`}
                  </Text>
                </Pressable>
              );
            })}
          </View>
        )}

        {props.mode === "live" && (
          <View style={styles.chipRow}>
            {["Today", "+1d", "+2d", "+3d"].map((lbl, d) => {
              const active = props.mlDay === d;
              return (
                <Pressable
                  key={lbl}
                  onPress={() => props.onChangeMlDay(d)}
                  style={[
                    styles.chip,
                    {
                      borderColor: active ? theme.accent : theme.border,
                      backgroundColor: active ? theme.accentSoft : theme.surface2,
                    },
                  ]}
                >
                  <Text style={[styles.chipText, { color: active ? theme.accent : theme.muted }]}>
                    {lbl}
                  </Text>
                </Pressable>
              );
            })}
          </View>
        )}
      </View>

      {/* Bottom Summary & Congestion Control Sheet */}
      <View style={[styles.bottomCard, { backgroundColor: theme.surface, borderColor: theme.border }]}>
        <Pressable onPress={() => setSheetExpanded((v) => !v)} style={styles.sheetHeader}>
          <View style={styles.countsRow}>
            <Text style={[styles.countPill, { color: theme.red }]}>
              ● {assess?.counts.red ?? "–"} Red
            </Text>
            <Text style={[styles.countPill, { color: theme.amber }]}>
              ● {assess?.counts.amber ?? "–"} Amber
            </Text>
            <Text style={[styles.countPill, { color: theme.green }]}>
              ● {assess?.counts.green ?? "–"} Clear
            </Text>
          </View>
          {loading ? (
            <ActivityIndicator size="small" color={theme.accent} />
          ) : (
            <Ionicons
              name={sheetExpanded ? "chevron-down" : "chevron-up"}
              size={18}
              color={theme.muted}
            />
          )}
        </Pressable>

        {error && (
          <Pressable
            onPress={props.onRetry}
            style={[styles.banner, { borderLeftColor: theme.red, backgroundColor: theme.surface2 }]}
          >
            <Text style={[styles.bannerText, { color: theme.red }]}>{error} (Tap to retry)</Text>
          </Pressable>
        )}

        {sheetExpanded && assess && (
          <View style={styles.sheetBody}>
            <View
              style={[
                styles.banner,
                { borderLeftColor: statusBanner.color, backgroundColor: theme.surface2 },
              ]}
            >
              <Text style={[styles.bannerText, { color: theme.text }]}>{statusBanner.text}</Text>
            </View>

            {split && options.length > 0 && (
              <View
                style={[
                  styles.congestionBox,
                  { borderColor: theme.border, backgroundColor: theme.surface2 },
                ]}
              >
                <View style={styles.congHead}>
                  <Text style={[styles.congTitle, { color: theme.text }]}>
                    Traffic Split ({split.routes_used} route{split.routes_used > 1 ? "s" : ""})
                  </Text>
                  <Text style={[styles.congTime, { color: theme.green }]}>
                    {split.min_split} min vs {split.min_all_first} min single
                  </Text>
                </View>

                <View style={styles.chipRow}>
                  {DEMAND_PRESETS.map((dp) => {
                    const active = props.demand === dp.value;
                    return (
                      <Pressable
                        key={dp.label}
                        onPress={() => props.onChangeDemand(dp.value)}
                        style={[
                          styles.chip,
                          {
                            borderColor: active ? theme.accent : theme.border,
                            backgroundColor: active ? theme.accentSoft : theme.surface,
                          },
                        ]}
                      >
                        <Text
                          style={[styles.chipText, { color: active ? theme.accent : theme.muted }]}
                        >
                          {dp.label}
                        </Text>
                      </Pressable>
                    );
                  })}
                </View>

                <View style={styles.optRow}>
                  {options.map((opt, idx) => (
                    <View
                      key={opt.label}
                      style={[
                        styles.optBadge,
                        {
                          borderColor: routeColors[idx % routeColors.length],
                          backgroundColor: theme.surface,
                        },
                      ]}
                    >
                      <Text
                        style={[styles.optLbl, { color: routeColors[idx % routeColors.length] }]}
                      >
                        Route {opt.label} · {Math.round(opt.share * 100)}%
                      </Text>
                      <Text style={[styles.optVal, { color: theme.text }]}>
                        {opt.km}km · {opt.min_split}m{opt.fuel_inr ? ` · ₹${opt.fuel_inr}` : ""}
                      </Text>
                    </View>
                  ))}
                </View>
              </View>
            )}
          </View>
        )}
      </View>

      {/* Google Maps-Style Address Search Modal */}
      <Modal visible={pickerFor !== null} animationType="slide" onRequestClose={() => setPickerFor(null)}>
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
            <Pressable onPress={() => setPickerFor(null)} style={styles.backBtn}>
              <Ionicons name="arrow-back" size={22} color={theme.text} />
            </Pressable>
            <View
              style={[
                styles.searchInputWrap,
                { backgroundColor: theme.surface2, borderColor: theme.border },
              ]}
            >
              <Ionicons name="search" size={16} color={theme.muted} />
              <TextInput
                autoFocus
                value={query}
                onChangeText={setQuery}
                placeholder={
                  pickerFor === "origin"
                    ? "Search start address in Bengaluru..."
                    : "Search destination in Bengaluru..."
                }
                placeholderTextColor={theme.muted}
                style={[styles.searchInput, { color: theme.text }]}
                returnKeyType="search"
              />
              {searching ? (
                <ActivityIndicator size="small" color={theme.accent} />
              ) : query.length > 0 ? (
                <Pressable onPress={() => setQuery("")}>
                  <Ionicons name="close-circle" size={18} color={theme.muted} />
                </Pressable>
              ) : null}
            </View>
          </View>

          <ScrollView keyboardShouldPersistTaps="handled" contentContainerStyle={styles.searchList}>
            {/* GPS option when selecting start point */}
            {pickerFor === "origin" && query.trim().length < 2 && (
              <Pressable
                onPress={() => {
                  props.onRequestGps();
                  props.onSelectOrigin({ name: "Locating...", isGps: true });
                  setPickerFor(null);
                }}
                style={[styles.resultRow, { backgroundColor: theme.surface, borderColor: theme.border }]}
              >
                <Ionicons name="locate" size={18} color={theme.accent} />
                <View style={{ flex: 1 }}>
                  <Text style={[styles.resultName, { color: theme.accent }]}>
                    My Location (Live GPS)
                  </Text>
                  <Text style={[styles.resultSub, { color: theme.muted }]}>
                    Use your phone&apos;s current coordinates
                  </Text>
                </View>
              </Pressable>
            )}

            {/* Live Search Results */}
            {query.trim().length >= 2 && (
              <>
                {searchErr && (
                  <Text style={[styles.sectionNote, { color: theme.red }]}>{searchErr}</Text>
                )}
                {!searching && !searchErr && searchResults.length === 0 && (
                  <Text style={[styles.sectionNote, { color: theme.muted }]}>
                    No matching Bengaluru addresses found for &quot;{query.trim()}&quot;.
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

            {/* Recent Searches (when search input is empty) */}
            {query.trim().length < 2 && recentPlaces.length > 0 && (
              <>
                <Text style={[styles.sectionHdr, { color: theme.muted }]}>RECENT SEARCHES</Text>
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

            {/* Popular Bengaluru Landmarks (when search input is empty) */}
            {query.trim().length < 2 && (
              <>
                <Text style={[styles.sectionHdr, { color: theme.muted }]}>POPULAR BENGALURU SPOTS</Text>
                {places.map((p) => (
                  <Pressable
                    key={p.name}
                    onPress={() =>
                      handlePickResult({
                        name: p.name,
                        subtitle: "Bengaluru landmark",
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
                    <View style={{ flex: 1 }}>
                      <Text style={[styles.resultName, { color: theme.text }]}>{p.name}</Text>
                    </View>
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
  topCard: {
    position: "absolute",
    top: 10,
    left: 10,
    right: 10,
    borderRadius: 6,
    borderWidth: 1,
    padding: 8,
    gap: 6,
  },
  segmented: {
    flexDirection: "row",
    borderWidth: 1,
    borderRadius: 4,
    padding: 2,
  },
  segBtn: {
    flex: 1,
    paddingVertical: 5,
    alignItems: "center",
    borderRadius: 3,
  },
  segText: { fontSize: 12, fontWeight: "600" },
  routeRow: { flexDirection: "row", alignItems: "center", gap: 6 },
  routeInputs: { flex: 1, gap: 4 },
  placeBtn: {
    flexDirection: "row",
    alignItems: "center",
    borderWidth: 1,
    borderRadius: 4,
    paddingHorizontal: 8,
    paddingVertical: 6,
    gap: 8,
  },
  badgeA: {
    color: "#fff",
    fontSize: 10,
    fontWeight: "700",
    width: 16,
    height: 16,
    textAlign: "center",
    lineHeight: 16,
    borderRadius: 2,
    overflow: "hidden",
  },
  badgeB: {
    fontSize: 10,
    fontWeight: "700",
    width: 16,
    height: 16,
    textAlign: "center",
    lineHeight: 16,
    borderRadius: 2,
    overflow: "hidden",
  },
  placeText: { fontSize: 12, fontWeight: "500", flex: 1 },
  swapBtn: {
    width: 34,
    height: 34,
    borderRadius: 4,
    borderWidth: 1,
    alignItems: "center",
    justifyContent: "center",
  },
  chipRow: { flexDirection: "row", gap: 4 },
  chip: {
    flex: 1,
    borderWidth: 1,
    borderRadius: 4,
    paddingVertical: 4,
    alignItems: "center",
  },
  chipText: { fontSize: 11, fontWeight: "600" },
  bottomCard: {
    position: "absolute",
    bottom: 10,
    left: 10,
    right: 10,
    borderRadius: 6,
    borderWidth: 1,
    padding: 10,
  },
  sheetHeader: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
  },
  countsRow: { flexDirection: "row", gap: 12 },
  countPill: { fontSize: 12, fontWeight: "700" },
  sheetBody: { marginTop: 8, gap: 8 },
  banner: {
    borderLeftWidth: 3,
    paddingHorizontal: 10,
    paddingVertical: 7,
    borderRadius: 3,
  },
  bannerText: { fontSize: 12, fontWeight: "500" },
  congestionBox: {
    borderWidth: 1,
    borderRadius: 4,
    padding: 8,
    gap: 6,
  },
  congHead: { flexDirection: "row", justifyContent: "space-between", alignItems: "center" },
  congTitle: { fontSize: 12, fontWeight: "700" },
  congTime: { fontSize: 11, fontWeight: "600" },
  optRow: { flexDirection: "row", gap: 6 },
  optBadge: {
    flex: 1,
    borderWidth: 1,
    borderRadius: 4,
    paddingVertical: 5,
    paddingHorizontal: 4,
    alignItems: "center",
  },
  optLbl: { fontSize: 10, fontWeight: "700" },
  optVal: { fontSize: 10, fontWeight: "500", marginTop: 1 },
  searchScreen: { flex: 1, paddingTop: Platform.OS === "ios" ? 48 : 12 },
  searchHeader: {
    flexDirection: "row",
    alignItems: "center",
    paddingHorizontal: 10,
    paddingVertical: 10,
    borderBottomWidth: 1,
    gap: 8,
  },
  backBtn: { padding: 4 },
  searchInputWrap: {
    flex: 1,
    flexDirection: "row",
    alignItems: "center",
    borderWidth: 1,
    borderRadius: 6,
    paddingHorizontal: 10,
    paddingVertical: 7,
    gap: 8,
  },
  searchInput: { flex: 1, fontSize: 14, padding: 0 },
  searchList: { padding: 12, gap: 6 },
  sectionHdr: { fontSize: 11, fontWeight: "700", letterSpacing: 0.6, marginTop: 8, marginBottom: 2 },
  sectionNote: { fontSize: 12, paddingVertical: 8 },
  resultRow: {
    flexDirection: "row",
    alignItems: "center",
    borderWidth: 1,
    borderRadius: 5,
    padding: 11,
    gap: 10,
  },
  resultName: { fontSize: 14, fontWeight: "600" },
  resultSub: { fontSize: 11, marginTop: 2 },
});
