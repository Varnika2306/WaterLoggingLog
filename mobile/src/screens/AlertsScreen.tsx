import React, { useMemo, useState } from "react";
import { Pressable, ScrollView, StyleSheet, Text, View } from "react-native";
import { AssessMode, AssessResponse, MlLiveResponse, MlReplayResponse } from "../types";
import { ThemePalette } from "../theme";
import { haversineKm } from "../api";

interface Props {
  theme: ThemePalette;
  mode: AssessMode;
  mlDay: number;
  onChangeMlDay: (d: number) => void;
  assess: AssessResponse | null;
  mlLive: MlLiveResponse | null;
  mlReplay: MlReplayResponse | null;
  gpsCoords: [number, number] | null;
}

export default function AlertsScreen(props: Props) {
  const { theme, mode, mlDay, assess, mlLive, mlReplay, gpsCoords } = props;
  const [subTab, setSubTab] = useState<"hotspots" | "wards">("hotspots");

  const activeLiveDay = mlLive?.days.find((d) => d.day === mlDay) ?? mlLive?.days[0] ?? null;
  const wards = mode === "replay" ? (mlReplay?.wards ?? []) : (activeLiveDay?.wards ?? []);

  const hotspotsSorted = useMemo(() => {
    const list = [...(assess?.hotspots ?? [])];
    if (gpsCoords) {
      return list
        .map((h) => ({ ...h, distKm: haversineKm(gpsCoords[0], gpsCoords[1], h.lat, h.lon) }))
        .sort((a, b) => a.distKm - b.distKm);
    }
    return list.map((h) => ({ ...h, distKm: null as number | null }));
  }, [assess?.hotspots, gpsCoords]);

  const statusColor = (s: string) =>
    s === "red" || s === "high" ? theme.red : s === "amber" || s === "medium" ? theme.amber : theme.green;

  return (
    <View style={[styles.container, { backgroundColor: theme.bg }]}>
      <View style={[styles.header, { backgroundColor: theme.surface, borderBottomColor: theme.border }]}>
        <Text style={[styles.title, { color: theme.text }]}>
          {mode === "replay" ? `Storm Replay · ${mlReplay?.date ?? "2025-05-19"}` : "Flood Alerts & ML Outlook"}
        </Text>
        <Text style={[styles.subtitle, { color: theme.muted }]}>
          {mode === "replay"
            ? "Leak-free Stage 2 LightGBM + Stage 1 GraphSAGE"
            : activeLiveDay
            ? `${activeLiveDay.label} (${activeLiveDay.date}) · updated ${mlLive?.fetched_at ?? ""}`
            : "Connect to server.py to load live ML forecast"}
        </Text>

        {mode !== "replay" && mlLive && (
          <View style={styles.chipRow}>
            {mlLive.days.map((d) => {
              const active = d.day === mlDay;
              return (
                <Pressable
                  key={d.day}
                  onPress={() => props.onChangeMlDay(d.day)}
                  style={[
                    styles.chip,
                    {
                      borderColor: active ? theme.accent : theme.border,
                      backgroundColor: active ? theme.accentSoft : theme.surface2,
                    },
                  ]}
                >
                  <Text style={[styles.chipText, { color: active ? theme.accent : theme.muted }]}>
                    {d.label}
                  </Text>
                </Pressable>
              );
            })}
          </View>
        )}

        {/* Summary Tiles */}
        <View style={styles.statRow}>
          <View style={[styles.statTile, { backgroundColor: theme.surface2, borderColor: theme.border }]}>
            <Text style={[styles.statVal, { color: theme.red }]}>
              {mode === "replay"
                ? mlReplay?.summary.high_risk_wards ?? "–"
                : activeLiveDay?.summary.high_risk_wards ?? "–"}
            </Text>
            <Text style={[styles.statLbl, { color: theme.muted }]}>High-risk wards</Text>
          </View>
          <View style={[styles.statTile, { backgroundColor: theme.surface2, borderColor: theme.border }]}>
            <Text style={[styles.statVal, { color: theme.amber }]}>
              {mode === "replay"
                ? mlReplay?.summary.medium_risk_wards ?? "–"
                : activeLiveDay?.summary.medium_risk_wards ?? "–"}
            </Text>
            <Text style={[styles.statLbl, { color: theme.muted }]}>Medium wards</Text>
          </View>
          <View style={[styles.statTile, { backgroundColor: theme.surface2, borderColor: theme.border }]}>
            <Text style={[styles.statVal, { color: theme.text }]}>
              {mode === "replay"
                ? mlReplay?.summary.actual_flood_wards ?? "–"
                : `${activeLiveDay?.summary.max_rain_mm ?? "–"} mm`}
            </Text>
            <Text style={[styles.statLbl, { color: theme.muted }]}>
              {mode === "replay" ? "Reported wards" : "Peak rain"}
            </Text>
          </View>
        </View>

        <View style={[styles.segmented, { borderColor: theme.border, backgroundColor: theme.surface2 }]}>
          <Pressable
            onPress={() => setSubTab("hotspots")}
            style={[styles.segBtn, subTab === "hotspots" && { backgroundColor: theme.surface }]}
          >
            <Text style={[styles.segText, { color: subTab === "hotspots" ? theme.text : theme.muted }]}>
              Hotspots ({hotspotsSorted.length})
            </Text>
          </Pressable>
          <Pressable
            onPress={() => setSubTab("wards")}
            style={[styles.segBtn, subTab === "wards" && { backgroundColor: theme.surface }]}
          >
            <Text style={[styles.segText, { color: subTab === "wards" ? theme.text : theme.muted }]}>
              Top Wards ({wards.length})
            </Text>
          </Pressable>
        </View>
      </View>

      <ScrollView contentContainerStyle={styles.list}>
        {subTab === "hotspots"
          ? hotspotsSorted.map((h) => (
              <View
                key={h.id}
                style={[styles.row, { backgroundColor: theme.surface, borderColor: theme.border }]}
              >
                <View style={[styles.dot, { backgroundColor: statusColor(h.status) }]} />
                <View style={{ flex: 1 }}>
                  <Text style={[styles.rowTitle, { color: theme.text }]}>{h.name}</Text>
                  <Text style={[styles.rowSub, { color: theme.muted }]}>
                    {h.ml
                      ? `${h.ml.ward} · ${h.ml.times_usual}× usual day`
                      : `Rain ${h.rain} / ${h.threshold} mm/h · ${h.kind}`}
                    {h.distKm !== null ? ` · ${h.distKm.toFixed(1)} km away` : ""}
                  </Text>
                </View>
                <Text style={[styles.badge, { color: statusColor(h.status), borderColor: theme.border }]}>
                  {h.status.toUpperCase()}
                </Text>
              </View>
            ))
          : wards.slice(0, 50).map((w, idx) => (
              <View
                key={w.ward}
                style={[styles.row, { backgroundColor: theme.surface, borderColor: theme.border }]}
              >
                <View style={[styles.dot, { backgroundColor: statusColor(w.risk_level) }]} />
                <View style={{ flex: 1 }}>
                  <Text style={[styles.rowTitle, { color: theme.text }]}>
                    {idx + 1}. {w.ward}
                  </Text>
                  <Text style={[styles.rowSub, { color: theme.muted }]}>
                    {w.zone} · 3d rain {w.rain_3d_mm} mm
                    {w.actual_complaint ? " · Reported" : ""}
                  </Text>
                </View>
                <Text style={[styles.badge, { color: statusColor(w.risk_level), borderColor: theme.border }]}>
                  {w.times_usual !== undefined
                    ? `${w.times_usual}×`
                    : `${(w.prob_stage2 * 100).toFixed(1)}%`}
                </Text>
              </View>
            ))}
      </ScrollView>
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1 },
  header: { padding: 14, borderBottomWidth: 1, gap: 8 },
  title: { fontSize: 16, fontWeight: "700" },
  subtitle: { fontSize: 12 },
  chipRow: { flexDirection: "row", gap: 6 },
  chip: { flex: 1, borderWidth: 1, borderRadius: 4, paddingVertical: 5, alignItems: "center" },
  chipText: { fontSize: 11, fontWeight: "600" },
  statRow: { flexDirection: "row", gap: 6 },
  statTile: { flex: 1, borderWidth: 1, borderRadius: 4, padding: 8 },
  statVal: { fontSize: 18, fontWeight: "700" },
  statLbl: { fontSize: 11, marginTop: 2 },
  segmented: { flexDirection: "row", borderWidth: 1, borderRadius: 4, padding: 2 },
  segBtn: { flex: 1, paddingVertical: 6, alignItems: "center", borderRadius: 3 },
  segText: { fontSize: 12, fontWeight: "600" },
  list: { padding: 12, gap: 6 },
  row: {
    flexDirection: "row",
    alignItems: "center",
    borderWidth: 1,
    borderRadius: 5,
    padding: 10,
    gap: 10,
  },
  dot: { width: 9, height: 9, borderRadius: 2 },
  rowTitle: { fontSize: 13, fontWeight: "600" },
  rowSub: { fontSize: 11, marginTop: 2 },
  badge: {
    fontSize: 11,
    fontWeight: "700",
    paddingHorizontal: 7,
    paddingVertical: 3,
    borderWidth: 1,
    borderRadius: 3,
  },
});
