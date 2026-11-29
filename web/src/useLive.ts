import { useEffect, useState } from "react";
import type { LiveState } from "./types";

const WS_URL = `${location.protocol === "https:" ? "wss" : "ws"}://${location.hostname}:8765/ws`;

/** Subscribe to the Python live WebSocket and keep the latest state. */
export function useLive(): { state: LiveState; connected: boolean } {
  const [state, setState] = useState<LiveState>({ stage: "idle", message: "conectando…" });
  const [connected, setConnected] = useState(false);

  useEffect(() => {
    let ws: WebSocket | null = null;
    let closed = false;
    let timer = 0;

    const connect = () => {
      if (closed) return;
      ws = new WebSocket(WS_URL);
      ws.onopen = () => setConnected(true);
      ws.onclose = () => {
        setConnected(false);
        timer = window.setTimeout(connect, 1200);
      };
      ws.onerror = () => ws?.close();
      ws.onmessage = (ev) => {
        try {
          setState(JSON.parse(ev.data) as LiveState);
        } catch {
          /* ignore bad frames */
        }
      };
    };

    connect();
    return () => {
      closed = true;
      window.clearTimeout(timer);
      ws?.close();
    };
  }, []);

  return { state, connected };
}
