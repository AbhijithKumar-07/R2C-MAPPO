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
    set((prev) => {
      const p = prev.latestFrame;
      const merged: SimulationFrame = {
        ...frame,
        racks: frame.racks && frame.racks.length > 0 ? frame.racks : p?.racks,
        aisles: frame.aisles && frame.aisles.length > 0 ? frame.aisles : p?.aisles,
        stations: frame.stations && frame.stations.length > 0 ? frame.stations : p?.stations,
        targets: frame.targets && frame.targets.length > 0 ? frame.targets : (p?.targets ?? []),
        floor_bounds: frame.floor_bounds ?? p?.floor_bounds,
      };
      return { latestFrame: merged, isConnected: true };
    }),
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
