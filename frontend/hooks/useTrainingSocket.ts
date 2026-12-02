"use client";

import { useEffect, useRef } from "react";
import { useTrainingStore } from "@/store/trainingStore";
import { MetricPoint } from "@/types";

export function useTrainingSocket() {
  const socketRef = useRef<WebSocket | null>(null);
  const appendMetric = useTrainingStore((s) => s.appendMetric);
  const setIsConnected = useTrainingStore((s) => s.setIsConnected);

  useEffect(() => {
    let timeoutId: NodeJS.Timeout;
    let isUnmounted = false;

    function getWsUrl() {
      if (typeof window === "undefined") return "ws://localhost:8000/ws/training";
      const host = window.location.hostname || "localhost";
      return process.env.NEXT_PUBLIC_TRAIN_WS_URL || `ws://${host}:8000/ws/training`;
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
          const metric: MetricPoint = JSON.parse(event.data);
          appendMetric(metric);
        } catch {
          // ignore parsing error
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
  }, [appendMetric, setIsConnected]);
}
