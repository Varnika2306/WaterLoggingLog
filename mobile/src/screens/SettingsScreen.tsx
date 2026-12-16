import React, { useState } from "react";
import {
  ActivityIndicator,
  Pressable,
  ScrollView,
  StyleSheet,
  Switch,
  Text,
  TextInput,
  View,
} from "react-native";
import { fetchHealth } from "../api";
import { ThemePalette } from "../theme";

interface Props {
  theme: ThemePalette;
  baseUrl: string;
  onSaveBaseUrl: (url: string) => void;
  demoKey: string;
  onSaveDemoKey: (key: string) => void;
  darkMode: boolean;
  onToggleDarkMode: (v: boolean) => void;
  showZones: boolean;
  onToggleZones: (v: boolean) => void;
  showStreetSpots: boolean;
  onToggleStreetSpots: (v: boolean) => void;
}

export default function SettingsScreen(props: Props) {
  const { theme } = props;
  const [draftUrl, setDraftUrl] = useState(props.baseUrl);
  const [draftKey, setDraftKey] = useState(props.demoKey);
  const [testing, setTesting] = useState(false);
  const [statusMsg, setStatusMsg] = useState<{ ok: boolean; text: string } | null>(null);

  const handleSaveAndTest = async () => {
    const cleaned = draftUrl.trim().replace(/\/+$/, "");
    props.onSaveBaseUrl(cleaned);
    setTesting(true);
    setStatusMsg(null);
    try {
      const h = await fetchHealth(cleaned);
      setStatusMsg({
        ok: true,
        text: `Connected to ${h.service} (${h.places} places ready)`,
      });
    } catch (e: any) {
      setStatusMsg({
        ok: false,
        text: e?.message || "Could not reach server.py",
      });
    } finally {
      setTesting(false);
    }
  };

  return (
    <ScrollView
      style={[styles.container, { backgroundColor: theme.bg }]}
      contentContainerStyle={styles.content}
    >
      <Text style={[styles.pageTitle, { color: theme.text }]}>Settings & Server Connection</Text>

      <View style={[styles.card, { backgroundColor: theme.surface, borderColor: theme.border }]}>
        <Text style={[styles.sectionTitle, { color: theme.muted }]}>BACKEND ENGINE URL</Text>
        <TextInput
          value={draftUrl}
          onChangeText={setDraftUrl}
          autoCapitalize="none"
          autoCorrect={false}
          keyboardType="url"
          placeholder="http://192.168.1.10:8000"
          placeholderTextColor={theme.muted}
          style={[
            styles.input,
            { backgroundColor: theme.surface2, borderColor: theme.border, color: theme.text },
          ]}
        />
        <Pressable
          onPress={handleSaveAndTest}
          disabled={testing}
          style={[styles.btn, { backgroundColor: theme.accent }]}
        >
          {testing ? (
            <ActivityIndicator size="small" color="#fff" />
          ) : (
            <Text style={styles.btnText}>Save & Test Connection</Text>
          )}
        </Pressable>

        {statusMsg && (
          <Text
            style={[
              styles.statusText,
              { color: statusMsg.ok ? theme.green : theme.red },
            ]}
          >
            {statusMsg.text}
          </Text>
        )}

        <Text style={[styles.hint, { color: theme.muted }]}>
          Run <Text style={{ fontWeight: "700" }}>venv\Scripts\python.exe server.py</Text> on your
          laptop, check your Wi-Fi IPv4 address with <Text style={{ fontWeight: "700" }}>ipconfig</Text>,
          and enter <Text style={{ fontWeight: "700" }}>http://&lt;IP&gt;:8000</Text> (or a tunnel URL).
        </Text>
      </View>

      <View style={[styles.card, { backgroundColor: theme.surface, borderColor: theme.border }]}>
        <Text style={[styles.sectionTitle, { color: theme.muted }]}>DEMO KEY (HOSTED SERVERS ONLY)</Text>
        <TextInput
          value={draftKey}
          onChangeText={setDraftKey}
          onEndEditing={() => props.onSaveDemoKey(draftKey)}
          autoCapitalize="none"
          autoCorrect={false}
          secureTextEntry
          placeholder="Leave empty on your own laptop"
          placeholderTextColor={theme.muted}
          accessibilityLabel="Demo key for the traffic simulator"
          style={[
            styles.input,
            { backgroundColor: theme.surface2, borderColor: theme.border, color: theme.text },
          ]}
        />
        <Text style={[styles.hint, { color: theme.muted }]}>
          A hosted server started with WL_DEMO_KEY only lets someone with that key start the traffic simulator
          or inject jams. On your own laptop the controls are open.
        </Text>
      </View>

      <View style={[styles.card, { backgroundColor: theme.surface, borderColor: theme.border }]}>
        <Text style={[styles.sectionTitle, { color: theme.muted }]}>MAP LAYERS & APPEARANCE</Text>

        <View style={[styles.toggleRow, { borderBottomColor: theme.border }]}>
          <Text style={[styles.toggleLabel, { color: theme.text }]}>Show flood zones</Text>
          <Switch value={props.showZones} onValueChange={props.onToggleZones} />
        </View>

        <View style={[styles.toggleRow, { borderBottomColor: theme.border }]}>
          <Text style={[styles.toggleLabel, { color: theme.text }]}>Show Stage 1 street spots</Text>
          <Switch value={props.showStreetSpots} onValueChange={props.onToggleStreetSpots} />
        </View>

        <View style={styles.toggleRow}>
          <Text style={[styles.toggleLabel, { color: theme.text }]}>Dark theme</Text>
          <Switch value={props.darkMode} onValueChange={props.onToggleDarkMode} />
        </View>
      </View>
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1 },
  content: { padding: 14, gap: 12 },
  pageTitle: { fontSize: 17, fontWeight: "700" },
  card: { borderWidth: 1, borderRadius: 6, padding: 14, gap: 10 },
  sectionTitle: { fontSize: 11, fontWeight: "700", letterSpacing: 0.6 },
  input: {
    borderWidth: 1,
    borderRadius: 4,
    paddingHorizontal: 10,
    paddingVertical: 9,
    fontSize: 14,
  },
  btn: {
    borderRadius: 4,
    paddingVertical: 10,
    alignItems: "center",
  },
  btnText: { color: "#fff", fontSize: 13, fontWeight: "700" },
  statusText: { fontSize: 12, fontWeight: "600" },
  hint: { fontSize: 11, lineHeight: 16 },
  toggleRow: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    paddingVertical: 6,
    borderBottomWidth: 1,
  },
  toggleLabel: { fontSize: 14, fontWeight: "500" },
});
