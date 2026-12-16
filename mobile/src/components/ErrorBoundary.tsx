import React from "react";
import { Platform, Pressable, StyleSheet, Text, View } from "react-native";

interface State {
  hasError: boolean;
  message: string;
}

export default class ErrorBoundary extends React.Component<{ children: React.ReactNode }, State> {
  state: State = { hasError: false, message: "" };

  static getDerivedStateFromError(error: Error): State {
    return { hasError: true, message: error?.message || "Unexpected application error" };
  }

  handleReset = () => {
    this.setState({ hasError: false, message: "" });
    if (Platform.OS === "web" && typeof window !== "undefined") {
      window.location.reload();
    }
  };

  render() {
    if (!this.state.hasError) return this.props.children;
    return (
      <View style={styles.wrap}>
        <View style={styles.card}>
          <Text style={styles.title}>Something went wrong</Text>
          <Text style={styles.sub}>{this.state.message}</Text>
          <Pressable
            accessibilityRole="button"
            accessibilityLabel="Reload application"
            onPress={this.handleReset}
            style={styles.btn}
          >
            <Text style={styles.btnTxt}>Reload</Text>
          </Pressable>
        </View>
      </View>
    );
  }
}

const styles = StyleSheet.create({
  wrap: {
    flex: 1,
    backgroundColor: "#f2f2f7",
    alignItems: "center",
    justifyContent: "center",
    padding: 24,
  },
  card: {
    width: "100%",
    maxWidth: 360,
    backgroundColor: "#ffffff",
    borderRadius: 20,
    padding: 22,
    gap: 10,
    shadowColor: "#000",
    shadowOffset: { width: 0, height: 6 },
    shadowOpacity: 0.1,
    shadowRadius: 16,
    elevation: 6,
  },
  title: { fontSize: 19, fontWeight: "700", color: "#1c1c1e" },
  sub: { fontSize: 13, color: "#6e6e73", lineHeight: 18 },
  btn: {
    marginTop: 6,
    minHeight: 44,
    borderRadius: 12,
    backgroundColor: "#007aff",
    alignItems: "center",
    justifyContent: "center",
  },
  btnTxt: { color: "#fff", fontSize: 15, fontWeight: "700" },
});
