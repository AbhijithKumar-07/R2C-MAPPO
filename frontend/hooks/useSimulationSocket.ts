"use client";

import { useEffect, useRef } from "react";
import { useSimulationStore } from "@/store/simulationStore";
import { SimulationFrame } from "@/types";

export function useSimulationSocket() {
  const socketRef = useRef<WebSocket | null>(null);
  const setLatestFrame = useSimulationStore((s) => s.setLatestFrame);
  const setIsConnected = useSimulationStore((s) => s.setIsConnected);

  useEffect(() => {
    let timeoutId: NodeJS.Timeout;
    let isUnmounted = false;

    function getWsUrl() {
      if (typeof window === "undefined") return "ws://localhost:8000/ws/simulation";
      const host = window.location.hostname || "localhost";
      return process.env.NEXT_PUBLIC_SIM_WS_URL || `ws://${host}:8000/ws/simulation`;
    }

    function connect() {
      if (isUnmounted) return;
      const wsUrl = getWsUrl();
      const ws = new WebSocket(wsUrl);
      socketRef.current = ws;

      ws.onopen = () => {
        setIsConnected(true);
      };

      ws.onmessage = (event) => {
        try {
          const frame: SimulationFrame = JSON.parse(event.data);
          setLatestFrame(frame);
        } catch {
          // ignore corrupted frame
        }
      };

      ws.onclose = () => {
        setIsConnected(false);
        if (!isUnmounted) {
          timeoutId = setTimeout(connect, 2000);
        }
      };

      ws.onerror = () => {
        setIsConnected(false);
        ws.close();
      };
    }

    connect();

    return () => {
      isUnmounted = true;
      clearTimeout(timeoutId);
      if (socketRef.current) {
        socketRef.current.close();
      }
    };
  }, [setLatestFrame, setIsConnected]);
}
