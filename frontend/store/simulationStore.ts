import { create } from "zustand";
import { SimulationFrame, SimulationState } from "@/types";

interface SimulationStoreState {
  state: SimulationState | null;
  latestFrame: SimulationFrame | null;
  frameHistory: SimulationFrame[];
  isConnected: boolean;
  activeAlgorithm: string;
  speed: number;
  setState: (state: SimulationState) => void;
  setLatestFrame: (frame: SimulationFrame) => void;
  setIsConnected: (connected: boolean) => void;
  setActiveAlgorithm: (algo: string) => void;
  setSpeed: (speed: number) => void;
  reset: () => void;
}

export const useSimulationStore = create<SimulationStoreState>((set) => ({
  state: null,
  latestFrame: null,
  frameHistory: [],
  isConnected: false,
  activeAlgorithm: "r2c_mappo_v3_1",
  speed: 1.0,
  setState: (state) => set({ state }),
  setLatestFrame: (frame) =>
    set((prev) => ({
      latestFrame: frame,
      frameHistory: [...prev.frameHistory.slice(-50), frame],
    })),
  setIsConnected: (isConnected) => set({ isConnected }),
  setActiveAlgorithm: (activeAlgorithm) => set({ activeAlgorithm }),
  setSpeed: (speed) => set({ speed }),
  reset: () =>
    set({
      state: null,
      latestFrame: null,
      frameHistory: [],
    }),
}));
