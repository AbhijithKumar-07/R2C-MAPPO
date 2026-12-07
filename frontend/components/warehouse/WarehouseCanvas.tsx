"use client";

import { useEffect, useRef, useState } from "react";
import { WarehouseRenderer, RenderOptions } from "./WarehouseRenderer";
import { CameraMode } from "./IsometricMath";
import { AgentData, TargetData, ObstacleData, CommLinkData, RackData, AisleData, FloorBoundsData } from "@/types";
import { ZoomIn, ZoomOut, Maximize2 } from "lucide-react";

interface WarehouseCanvasProps {
  agents?: AgentData[];
  targets?: TargetData[];
  obstacles?: ObstacleData[];
  commLinks?: CommLinkData[];
  racks?: RackData[];
  aisles?: AisleData[];
  floorBounds?: FloorBoundsData;
  viewMode: CameraMode;
  onSetViewMode?: (mode: CameraMode) => void;
  showRays: boolean;
  showRF: boolean;
  showWaypoints: boolean;
  showBounds: boolean;
  visibilityState: Record<string, boolean>;
  selectedRobotId: string;
  onSelectRobot: (id: string) => void;
}

export function WarehouseCanvas({
  agents = [],
  targets = [],
  obstacles = [],
  commLinks = [],
  racks = [],
  aisles = [],
  floorBounds,
  viewMode,
  onSetViewMode,
  showRays,
  showRF,
  showWaypoints,
  showBounds,
  visibilityState,
  selectedRobotId,
  onSelectRobot,
}: WarehouseCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const rendererRef = useRef<WarehouseRenderer | null>(null);

  const [zoomLevel, setZoomLevel] = useState(100);
  const isDraggingRef = useRef(false);
  const lastMousePosRef = useRef({ x: 0, y: 0 });
  const hasDraggedRef = useRef(false);

  // Initialize renderer
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const renderer = new WarehouseRenderer(canvas);
    rendererRef.current = renderer;

    const handleResize = () => {
      if (containerRef.current && canvasRef.current) {
        const { clientWidth, clientHeight } = containerRef.current;
        if (clientWidth > 0 && clientHeight > 0) {
          renderer.resize(clientWidth, clientHeight);
        }
      }
    };

    handleResize();

    const resizeObserver = new ResizeObserver(handleResize);
    if (containerRef.current) {
      resizeObserver.observe(containerRef.current);
    }

    return () => {
      resizeObserver.disconnect();
    };
  }, []);

  // Sync Camera Mode
  useEffect(() => {
    if (rendererRef.current) {
      rendererRef.current.setCameraMode(viewMode);
      setZoomLevel(100);
    }
  }, [viewMode]);

  // Keep latest render data in a ref to avoid recreating RAF loop on every 20Hz state tick
  const renderDataRef = useRef({
    agents,
    targets,
    obstacles,
    commLinks,
    racks,
    aisles,
    floorBounds,
    options: {
      showRays,
      showRF,
      showWaypoints,
      showBounds,
      visibilityState,
      selectedRobotId,
      onSelectRobot,
    } as RenderOptions,
  });

  useEffect(() => {
    renderDataRef.current = {
      agents,
      targets,
      obstacles,
      commLinks,
      racks,
      aisles,
      floorBounds,
      options: {
        showRays,
        showRF,
        showWaypoints,
        showBounds,
        visibilityState,
        selectedRobotId,
        onSelectRobot,
      },
    };
  }, [
    agents,
    targets,
    obstacles,
    commLinks,
    racks,
    aisles,
    floorBounds,
    showRays,
    showRF,
    showWaypoints,
    showBounds,
    visibilityState,
    selectedRobotId,
    onSelectRobot,
  ]);

  // Persistent 60 FPS animation loop with zero GC jitter
  useEffect(() => {
    let animId: number;

    const loop = () => {
      if (rendererRef.current) {
        const d = renderDataRef.current;
        rendererRef.current.render(
          d.agents,
          d.targets,
          d.obstacles,
          d.commLinks,
          d.options,
          d.racks,
          d.aisles,
          d.floorBounds
        );
      }
      animId = requestAnimationFrame(loop);
    };

    animId = requestAnimationFrame(loop);

    return () => {
      cancelAnimationFrame(animId);
    };
  }, []);

  // Pan and drag event handlers
  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    isDraggingRef.current = true;
    hasDraggedRef.current = false;
    lastMousePosRef.current = { x: e.clientX, y: e.clientY };
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!isDraggingRef.current || !rendererRef.current) return;
    const dx = e.clientX - lastMousePosRef.current.x;
    const dy = e.clientY - lastMousePosRef.current.y;
    if (Math.abs(dx) > 3 || Math.abs(dy) > 3) {
      hasDraggedRef.current = true;
      rendererRef.current.panBy(dx, dy);
      lastMousePosRef.current = { x: e.clientX, y: e.clientY };
    }
  };

  const handleMouseUp = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!hasDraggedRef.current && rendererRef.current) {
      rendererRef.current.handleCanvasClick(
        e.clientX,
        e.clientY,
        agents,
        onSelectRobot,
        onSetViewMode
      );
    }
    isDraggingRef.current = false;
    hasDraggedRef.current = false;
  };

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    if (!rendererRef.current) return;
    // Normalized smooth scroll delta: gentle step preventing uncontrollable zooms
    const zoomDelta = -Math.sign(e.deltaY) * 0.05;
    rendererRef.current.zoomBy(zoomDelta);
    const curZoom = rendererRef.current.getCamera().userZoom || 1.0;
    setZoomLevel(Math.round(curZoom * 100));
  };

  const handleZoomIn = () => {
    if (!rendererRef.current) return;
    rendererRef.current.zoomBy(0.2);
    const curZoom = rendererRef.current.getCamera().userZoom || 1.0;
    setZoomLevel(Math.round(curZoom * 100));
  };

  const handleZoomOut = () => {
    if (!rendererRef.current) return;
    rendererRef.current.zoomBy(-0.2);
    const curZoom = rendererRef.current.getCamera().userZoom || 1.0;
    setZoomLevel(Math.round(curZoom * 100));
  };

  const handleResetView = () => {
    if (!rendererRef.current) return;
    rendererRef.current.resetView();
    setZoomLevel(100);
  };

  return (
    <div
      ref={containerRef}
      className="w-full h-full relative overflow-hidden bg-ink-canvas flex items-center justify-center select-none"
    >
      <canvas
        ref={canvasRef}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onWheel={handleWheel}
        className="w-full h-full cursor-grab active:cursor-grabbing outline-none"
      />

      {/* Floating Canvas Navigation & Zoom Controller */}
      <div
        className="absolute top-3 right-3 bg-ink-surface rounded-[6px] p-1 flex items-center gap-1 z-20 text-ink-secondary shadow-[0_1px_2px_rgba(17,24,39,0.06)]"
        style={{ border: "1px solid var(--border-hairline)" }}
      >
        <span className="text-[11px] font-mono tabular-nums px-1.5 text-ink-primary font-medium min-w-[42px] text-center">
          {zoomLevel}%
        </span>

        <button
          onClick={handleZoomIn}
          className="p-1 rounded-[4px] hover:bg-ink-raised hover:text-ink-accent transition-colors"
          title="Zoom in"
        >
          <ZoomIn className="w-3.5 h-3.5" strokeWidth={1.5} />
        </button>

        <button
          onClick={handleZoomOut}
          className="p-1 rounded-[4px] hover:bg-ink-raised hover:text-ink-accent transition-colors"
          title="Zoom out"
        >
          <ZoomOut className="w-3.5 h-3.5" strokeWidth={1.5} />
        </button>

        <div className="w-px h-3.5 bg-[rgba(17,24,39,0.12)]" />

        <button
          onClick={handleResetView}
          className="p-1 rounded-[4px] hover:bg-ink-raised hover:text-ink-accent transition-colors flex items-center gap-1 text-[11px] font-medium px-1.5 text-ink-primary"
          title="Fit facility"
        >
          <Maximize2 className="w-3.5 h-3.5" strokeWidth={1.5} />
          <span>Fit</span>
        </button>
      </div>
    </div>
  );
}
