import { create } from "zustand";
import { TrainingStatus, MetricPoint } from "@/types";

interface TrainingStoreState {
  status: TrainingStatus | null;
  metricHistory: MetricPoint[];
  isConnected: boolean;
  setStatus: (status: TrainingStatus) => void;
  appendMetric: (metric: MetricPoint) => void;
  setIsConnected: (connected: boolean) => void;
  clearHistory: () => void;
}

export const useTrainingStore = create<TrainingStoreState>((set) => ({
  status: null,
  metricHistory: [],
  isConnected: false,
  setStatus: (status) => set({ status }),
  appendMetric: (metric) =>
    set((prev) => ({
      metricHistory: [...prev.metricHistory, metric],
    })),
  setIsConnected: (isConnected) => set({ isConnected }),
  clearHistory: () => set({ metricHistory: [] }),
}));
