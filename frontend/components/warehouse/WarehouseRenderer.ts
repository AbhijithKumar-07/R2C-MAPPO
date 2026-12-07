/**
 * Industrial Autonomous Mega-Warehouse Digital Twin Renderer.
 * High-fidelity rendering engine replicating Image 1 (Amazon Robotics Facility) & Image 2 (NVIDIA Isaac Sim Digital Twin):
 * - Razor-sharp High-DPI / Retina text & line scaling (window.devicePixelRatio).
 * - True enclosed warehouse with tall solid perimeter concrete walls, panel seams, roll-up shutter bay doors, and yellow safety baseboards.
 * - Perimeter storage racks along walls and spacious interior picking aisles (NO random blue pillars!).
 * - Proportional AMR 3D models (Image 1): Cylindrical curved graphite base with glowing cyan LED ring, pure white aerodynamic body, top metal lift cage, concentric cyan floor radar rings, and directional green heading chevron.
 * - Professional warehouse technician workers in high-vis safety vests, reflective cross-stripes, navy cargo pants, and safety helmets.
 * - High-speed Amazon robotics inductive fast-charging bay with hazard chevron borders, recessed gold contact plates, and 48V Rapid Dock kiosk.
 * - Smooth, gentle, controllable zooming and panning.
 * - 100% crash-proof cross-browser rounded rectangle helper (safeRoundRect).
 * - TRUE NVIDIA ISAAC SIM 3RD-PERSON CHASE CAMERA VIEW (Image 2) on selecting an AMR or choosing Agent-POV.
 * - Dedicated clean 2D CAD architectural blueprint view for Top-Down mode.
 */

import {
  CameraConfig,
  CameraMode,
  Point3D,
  projectPoint,
  drawIsoBox,
} from "./IsometricMath";
import { AgentData, TargetData, ObstacleData, CommLinkData, RackData, AisleData, FloorBoundsData } from "@/types";

export interface RenderOptions {
  showRays: boolean;
  showRF: boolean;
  showWaypoints: boolean;
  showBounds: boolean;
  visibilityState: Record<string, boolean>;
  selectedRobotId: string;
  onSelectRobot: (id: string) => void;
}

export const AGENT_THEMES = [
  {
    name: "AMR-01",
    primary: "#06b6d4", // Bright Cyan
    glow: "rgba(6, 182, 212, 0.35)",
    ring: "#22d3ee",
    accent: "#0891b2",
    text: "#0e7490",
    badgeBg: "#ffffff",
    badgeBorder: "#06b6d4",
  },
  {
    name: "AMR-02",
    primary: "#10b981", // Bright Emerald
    glow: "rgba(16, 185, 129, 0.35)",
    ring: "#34d399",
    accent: "#059669",
    text: "#047857",
    badgeBg: "#ffffff",
    badgeBorder: "#10b981",
  },
  {
    name: "AMR-03",
    primary: "#8b5cf6", // Pleasant Bright Violet
    glow: "rgba(139, 92, 246, 0.35)",
    ring: "#a78bfa",
    accent: "#7c3aed",
    text: "#6d28d9",
    badgeBg: "#ffffff",
    badgeBorder: "#8b5cf6",
  },
  {
    name: "AMR-04",
    primary: "#f97316", // Warm Vibrant Tangerine / Coral
    glow: "rgba(249, 115, 22, 0.35)",
    ring: "#fb923c",
    accent: "#ea580c",
    text: "#c2410c",
    badgeBg: "#ffffff",
    badgeBorder: "#f97316",
  },
];

/**
 * Safe cross-browser rounded rectangle helper preventing runtime crashes
 */
function safeRoundRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number = 4
) {
  ctx.beginPath();
  if (typeof (ctx as any).roundRect === "function") {
    try {
      (ctx as any).roundRect(x, y, w, h, r);
      return;
    } catch {}
  }
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

export class WarehouseRenderer {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private camera: CameraConfig;
  private width: number = 1000;
  private height: number = 600;
  private dpr: number = 1;

  // Smooth position interpolation cache for fluid 60 FPS motion
  private smoothPositions: Record<
    string,
    { x: number; y: number; heading: number; speed: number }
  > = {};
  private agentPacketState: Record<
    string,
    { rawX: number; rawY: number; vx: number; vy: number; arrivalMs: number }
  > = {};
  private smoothObstacles: Record<string, { x: number; y: number; heading: number }> = {};
  private followFocus: { x: number; y: number } | null = null;
  private lastRafTimeMs: number = 0;

  // Global animation tick counter
  private animTick: number = 0;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("Could not obtain 2D canvas context");
    this.ctx = ctx;

    this.camera = {
      mode: "Isometric",
      originX: canvas.width / 2,
      originY: canvas.height * 0.48,
      scale: canvas.width * 0.22,
      panX: 0,
      panY: 0,
      userZoom: 1.0,
    };
  }

  public resize(width: number, height: number) {
    const dpr = typeof window !== "undefined" ? window.devicePixelRatio || 1 : 1;
    this.dpr = dpr;
    this.width = width;
    this.height = height;

    // Retina / High-DPI buffer scaling: ensures text and lines are razor-sharp!
    this.canvas.width = Math.round(width * dpr);
    this.canvas.height = Math.round(height * dpr);
    this.canvas.style.width = `${width}px`;
    this.canvas.style.height = `${height}px`;

    const panX = this.camera.panX || 0;
    const panY = this.camera.panY || 0;
    const userZoom = this.camera.userZoom || 1.0;

    if (this.camera.mode === "Isometric") {
      this.camera.originX = width / 2;
      this.camera.originY = height * 0.49;
      this.camera.scale = Math.min(width * 0.23, height * 0.40);
      this.camera.targetX = 0.5;
      this.camera.targetY = 0.5;
    } else if (this.camera.mode === "Top-Down") {
      // Top-Down CAD mode
      this.camera.originX = width / 2;
      this.camera.originY = height * 0.50;
      this.camera.scale = Math.min(width * 0.38, height * 0.52);
      this.camera.targetX = 0.5;
      this.camera.targetY = 0.5;
    } else {
      // Industry Follow-Cam: zoomed 3D isometric focus locked smoothly onto selected AMR
      this.camera.originX = width / 2;
      this.camera.originY = height * 0.50;
      this.camera.scale = Math.min(width * 0.23, height * 0.40) * 2.2;
    }

    this.camera.panX = panX;
    this.camera.panY = panY;
    this.camera.userZoom = userZoom;
  }

  public setCameraMode(mode: CameraMode) {
    this.camera.mode = mode;
    this.camera.panX = 0;
    this.camera.panY = 0;
    this.camera.userZoom = 1.0;
    this.followFocus = null;
    this.resize(this.width, this.height);
  }

  public zoomBy(delta: number) {
    const curZoom = this.camera.userZoom || 1.0;
    // Controlled, comfortable zoom clamping: prevents wild jumping
    const nextZoom = Math.max(0.65, Math.min(2.4, curZoom + delta));
    this.camera.userZoom = nextZoom;
  }

  public panBy(dx: number, dy: number) {
    this.camera.panX = (this.camera.panX || 0) + dx;
    this.camera.panY = (this.camera.panY || 0) + dy;
  }

  public resetView() {
    this.camera.panX = 0;
    this.camera.panY = 0;
    this.camera.userZoom = 1.0;
    this.resize(this.width, this.height);
  }

  public getCamera(): CameraConfig {
    return this.camera;
  }

  /**
   * Main render loop frame
   */
  public render(
    agents: AgentData[] = [],
    targets: TargetData[] = [],
    obstacles: ObstacleData[] = [],
    commLinks: CommLinkData[] = [],
    options: RenderOptions,
    racks: RackData[] = [],
    aisles: AisleData[] = [],
    floorBounds?: FloorBoundsData
  ) {
    const bounds: FloorBoundsData = floorBounds ?? { min_x: 0.05, max_x: 0.95, min_y: 0.05, max_y: 0.95 };
    const ctx = this.ctx;
    const w = this.width;
    const h = this.height;
    const cam = this.camera;
    this.animTick++;

    // Strictly render live backend entities (zero synthetic/dummy fallback fleets)
    const activeAgents = agents ?? [];
    const activeTargets = targets ?? [];
    const activeObstacles = obstacles ?? [];

    if (activeAgents.length === 0) {
      ctx.save();
      ctx.scale(this.dpr, this.dpr);
      ctx.fillStyle = "#f5f7fa";
      ctx.fillRect(0, 0, w, h);
      ctx.fillStyle = "#4b5565";
      ctx.font = "500 13px 'IBM Plex Sans', sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Connecting to live simulation stream...", w / 2, h / 2);
      ctx.restore();
      return;
    }

    // Time-based exponential smoothing + shortest-arc heading slerp (independent of monitor Hz)
    const nowMs = typeof performance !== "undefined" ? performance.now() : Date.now();
    const dtSec = this.lastRafTimeMs > 0 ? Math.min(0.05, Math.max(0.004, (nowMs - this.lastRafTimeMs) / 1000)) : 0.016;
    this.lastRafTimeMs = nowMs;
    const posAlpha = 1 - Math.exp(-6.5 * dtSec);
    const rotAlpha = 1 - Math.exp(-10 * dtSec);
    const wrapAngleDiff = (target: number, current: number) => Math.atan2(Math.sin(target - current), Math.cos(target - current));

    const activeAgentKeys = new Set(activeAgents.map((a) => a.id));
    Object.keys(this.smoothPositions).forEach((k) => {
      if (!activeAgentKeys.has(k)) {
        delete this.smoothPositions[k];
        delete this.agentPacketState[k];
      }
    });
    activeAgents.forEach((ag) => {
      const cur = this.smoothPositions[ag.id];
      const tgtHeading = ag.heading ?? 0;
      const pkt = this.agentPacketState[ag.id];

      if (!pkt || Math.hypot(ag.position.x - pkt.rawX, ag.position.y - pkt.rawY) > 0.25) {
        this.agentPacketState[ag.id] = {
          rawX: ag.position.x,
          rawY: ag.position.y,
          vx: 0,
          vy: 0,
          arrivalMs: nowMs,
        };
      } else if (ag.position.x !== pkt.rawX || ag.position.y !== pkt.rawY) {
        const dtPkt = Math.max(0.02, Math.min(0.25, (nowMs - pkt.arrivalMs) / 1000));
        const instVx = (ag.position.x - pkt.rawX) / dtPkt;
        const instVy = (ag.position.y - pkt.rawY) / dtPkt;
        pkt.vx = pkt.vx * 0.4 + instVx * 0.6;
        pkt.vy = pkt.vy * 0.4 + instVy * 0.6;
        pkt.rawX = ag.position.x;
        pkt.rawY = ag.position.y;
        pkt.arrivalMs = nowMs;
      }

      const activePkt = this.agentPacketState[ag.id];
      const sincePktSec = Math.min(0.24, Math.max(0, (nowMs - activePkt.arrivalMs) / 1000));
      const clampedVx = Math.max(-0.5, Math.min(0.5, activePkt.vx));
      const clampedVy = Math.max(-0.5, Math.min(0.5, activePkt.vy));
      const tgtX = ag.position.x + clampedVx * sincePktSec;
      const tgtY = ag.position.y + clampedVy * sincePktSec;

      if (!cur || Math.hypot(tgtX - cur.x, tgtY - cur.y) > 0.25) {
        this.smoothPositions[ag.id] = {
          x: ag.position.x,
          y: ag.position.y,
          heading: tgtHeading,
          speed: ag.speed ?? 0,
        };
      } else {
        cur.x += (tgtX - cur.x) * posAlpha;
        cur.y += (tgtY - cur.y) * posAlpha;
        cur.heading += wrapAngleDiff(tgtHeading, cur.heading) * rotAlpha;
        cur.speed += ((ag.speed ?? 0) - cur.speed) * posAlpha;
      }
    });

    const activeObsKeys = new Set(activeObstacles.map((o) => String(o.id)));
    Object.keys(this.smoothObstacles).forEach((k) => {
      if (!activeObsKeys.has(k)) delete this.smoothObstacles[k];
    });
    activeObstacles.forEach((obs) => {
      const key = String(obs.id);
      const rawHeading = obs.heading ?? 0;
      const cur = this.smoothObstacles[key];
      if (!cur || Math.hypot(obs.position.x - cur.x, obs.position.y - cur.y) > 0.25) {
        this.smoothObstacles[key] = { x: obs.position.x, y: obs.position.y, heading: rawHeading };
      } else {
        cur.x += (obs.position.x - cur.x) * posAlpha;
        cur.y += (obs.position.y - cur.y) * posAlpha;
        cur.heading += wrapAngleDiff(rawHeading, cur.heading) * rotAlpha;
      }
    });

    // Clamp interpolated visual coordinates strictly outside racks and inside floor walls
    const clampVisPoint = (pt: { x: number; y: number }, rNorm: number) => {
      const pad = Math.max(0.01, rNorm);
      pt.x = Math.max(bounds.min_x + pad, Math.min(bounds.max_x - pad, pt.x));
      pt.y = Math.max(bounds.min_y + pad, Math.min(bounds.max_y - pad, pt.y));
      for (const rk of racks) {
        const minX = rk.cx_norm - rk.w_norm * 0.5;
        const maxX = rk.cx_norm + rk.w_norm * 0.5;
        const minY = rk.cy_norm - rk.h_norm * 0.5;
        const maxY = rk.cy_norm + rk.h_norm * 0.5;
        const cx = Math.max(minX, Math.min(maxX, pt.x));
        const cy = Math.max(minY, Math.min(maxY, pt.y));
        const dx = pt.x - cx;
        const dy = pt.y - cy;
        const d2 = dx * dx + dy * dy;
        if (d2 < pad * pad) {
          if (d2 > 1e-10) {
            const d = Math.sqrt(d2);
            pt.x += (dx / d) * (pad - d);
            pt.y += (dy / d) * (pad - d);
          } else {
            const pL = Math.abs(pt.x - minX);
            const pR = Math.abs(maxX - pt.x);
            const pT = Math.abs(pt.y - minY);
            const pB = Math.abs(maxY - pt.y);
            const m = Math.min(pL, pR, pT, pB);
            if (m === pL) pt.x = minX - pad;
            else if (m === pR) pt.x = maxX + pad;
            else if (m === pT) pt.y = minY - pad;
            else pt.y = maxY + pad;
          }
        }
      }
      pt.x = Math.max(bounds.min_x + pad, Math.min(bounds.max_x - pad, pt.x));
      pt.y = Math.max(bounds.min_y + pad, Math.min(bounds.max_y - pad, pt.y));
    };

    activeAgents.forEach((ag) => {
      const s = this.smoothPositions[ag.id];
      if (s && racks.length > 0) clampVisPoint(s, ag.radius ?? 0.013);
    });
    activeObstacles.forEach((obs) => {
      const s = this.smoothObstacles[String(obs.id)];
      if (s && racks.length > 0) clampVisPoint(s, obs.radius ?? 0.015);
    });

    // High-DPI context scaling: guarantees pixel-perfect clarity
    ctx.save();
    ctx.scale(this.dpr, this.dpr);

    // CAMERA MODE 1: CLEAN 2D CAD ARCHITECTURAL BLUEPRINT (Top-Down)
    if (cam.mode === "Top-Down") {
      cam.targetX = 0.5;
      cam.targetY = 0.5;
      this.renderArchitecturalTopDown(activeAgents, activeTargets, activeObstacles, commLinks, options, racks, aisles, bounds);
      ctx.restore();
      return;
    }

    // Update smooth cinema-gimbal focus anchor for Follow-Cam
    if (cam.mode === "Follow-Cam") {
      const ego = activeAgents.find((a) => a.id === options.selectedRobotId) || activeAgents[0];
      const egoPos = ego ? (this.smoothPositions[ego.id] || { x: ego.position.x, y: ego.position.y, heading: ego.heading ?? 0 }) : { x: 0.5, y: 0.5, heading: 0 };
      const aimX = egoPos.x + Math.cos(egoPos.heading) * 0.022;
      const aimY = egoPos.y + Math.sin(egoPos.heading) * 0.022;
      if (!this.followFocus) {
        this.followFocus = { x: aimX, y: aimY };
      } else {
        const camAlpha = 1 - Math.exp(-8 * dtSec);
        this.followFocus.x += (aimX - this.followFocus.x) * camAlpha;
        this.followFocus.y += (aimY - this.followFocus.y) * camAlpha;
      }
      cam.targetX = this.followFocus.x;
      cam.targetY = this.followFocus.y;
    } else {
      cam.targetX = 0.5;
      cam.targetY = 0.5;
    }

    // CAMERA MODE 2 & 3: 2.5D ISOMETRIC FACILITY / FOLLOW-CAM DIGITAL TWIN
    // Crisp Industrial Architectural Studio Background (Exact Reference Image Style)
    const bgGrad = ctx.createLinearGradient(0, 0, w, h);
    bgGrad.addColorStop(0, "#eef2f6");
    bgGrad.addColorStop(0.50, "#e2e8f0");
    bgGrad.addColorStop(1, "#cbd5e1");
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, w, h);

    // 1. Enclosed Warehouse Floor & Solid Tall Perimeter Walls
    this.renderIsometricFloorAndWalls(options, bounds);

    // 2. Road Highway Guidance Network (Procedural aisles from backend when available)
    if (options.showWaypoints && options.visibilityState.agv_lanes !== false) {
      this.renderGuidanceHighways(cam, aisles);
    }

    // 3. Floor Markings Pass (Station floor zones & AMR floor rings/routes at z = 0)
    const hasProceduralStations = activeTargets.some((t) => Boolean(t.station_type));
    if (!hasProceduralStations) {
      this.renderChargingStation(cam);
    }
    if (options.visibilityState.targets_all !== false) {
      this.renderStationFloorZones(cam, activeTargets);
    }
    this.renderRobotFloorOverlays(cam, activeAgents, activeTargets, options, aisles);
    if (options.showRays) {
      this.renderLidarRays(cam, activeAgents, options, false);
    }

    // Fallback demo racks if backend procedural racks aren't supplied
    if (options.visibilityState.racks_all !== false && (!racks || racks.length === 0)) {
      this.renderMultiAisleStorageRacks(cam, options);
    }

    // 4. Unified Depth-Sorted 3D Solid Objects (Painter's Order across Racks, Stations, AMRs, Obstacles)
    const sceneItems: Array<{
      id: string;
      minX: number;
      maxX: number;
      minY: number;
      maxY: number;
      centerDepth: number;
      drawGeometry: () => void;
      drawOverlay?: () => void;
    }> = [];

    if (options.visibilityState.racks_all !== false && racks && racks.length > 0) {
      const isFollowCam = cam.mode === "Follow-Cam";
      const rackBaseH = isFollowCam ? 0.030 : 0.08;
      const palletH = isFollowCam ? 0.010 : 0.025;
      racks.forEach((rk, i) => {
        const hw = rk.w_norm * 0.5;
        const hh = rk.h_norm * 0.5;
        sceneItems.push({
          id: `rack_${rk.id}`,
          minX: rk.cx_norm - hw,
          maxX: rk.cx_norm + hw,
          minY: rk.cy_norm - hh,
          maxY: rk.cy_norm + hh,
          centerDepth: projectPoint({ x: rk.cx_norm, y: rk.cy_norm, z: 0 }, cam).depth,
          drawGeometry: () => {
            if (isFollowCam) {
              ctx.save();
              ctx.globalAlpha = 0.72;
            }
            drawIsoBox(
              ctx,
              { x: rk.cx_norm, y: rk.cy_norm, z: 0 },
              { width: rk.w_norm, length: rk.h_norm, height: rackBaseH },
              {
                top: "#64748b",
                left: i % 2 === 0 ? "#475569" : "#334155",
                right: "#334155",
                stroke: "#1e293b",
              },
              cam
            );
            drawIsoBox(
              ctx,
              { x: rk.cx_norm, y: rk.cy_norm, z: rackBaseH },
              { width: rk.w_norm * 0.72, length: rk.h_norm * 0.72, height: palletH },
              { top: "#d97706", left: "#92400e", right: "#b45309", stroke: "#78350f" },
              cam
            );
            if (isFollowCam) {
              ctx.restore();
            }
          },
        });
      });
    }

    if (options.visibilityState.targets_all !== false) {
      this.collectStation3DItems(cam, activeTargets, sceneItems);
    }
    this.collectRobot3DItems(cam, activeAgents, options, sceneItems);
    this.collectObstacle3DItems(cam, activeObstacles, sceneItems);

    const orderedItems = this.sortIsoSceneItems(sceneItems);
    orderedItems.forEach((item) => item.drawGeometry());

    // 5. Cybernetic RF Links & Crisp Top-Layer Floating Labels
    if (options.showRF) {
      this.renderCommunicationLinks(cam, activeAgents, commLinks, options, false);
    }
    orderedItems.forEach((item) => item.drawOverlay?.());

    if (cam.mode === "Follow-Cam") {
      this.renderFollowCamHud(activeAgents, activeTargets, racks, commLinks, options);
    }

    ctx.restore();
  }

  /**
   * Renders the authentic warehouse with clean industrial walls & polished grey concrete floor (Reference Image Recreated)
   */
  private renderIsometricFloorAndWalls(options: RenderOptions, bounds: FloorBoundsData) {
    const ctx = this.ctx;
    const cam = this.camera;

    const minX = bounds.min_x;
    const maxX = bounds.max_x;
    const minY = bounds.min_y;
    const maxY = bounds.max_y;
    const spanX = maxX - minX;
    const spanY = maxY - minY;

    // Floor 4 corner vertices matching exact metric aspect ratio
    const pTop = projectPoint({ x: minX, y: minY, z: 0 }, cam);
    const pRight = projectPoint({ x: maxX, y: minY, z: 0 }, cam);
    const pBottom = projectPoint({ x: maxX, y: maxY, z: 0 }, cam);
    const pLeft = projectPoint({ x: minX, y: maxY, z: 0 }, cam);

    // Outer Foundation Deep Drop Shadow
    ctx.beginPath();
    ctx.moveTo(pTop.x, pTop.y + 16);
    ctx.lineTo(pRight.x + 10, pRight.y + 16);
    ctx.lineTo(pBottom.x, pBottom.y + 22);
    ctx.lineTo(pLeft.x - 10, pLeft.y + 16);
    ctx.closePath();
    ctx.fillStyle = "rgba(15, 23, 42, 0.28)";
    ctx.fill();

    // Neutral Grey Concrete Floor Slab
    ctx.beginPath();
    ctx.moveTo(pTop.x, pTop.y);
    ctx.lineTo(pRight.x, pRight.y);
    ctx.lineTo(pBottom.x, pBottom.y);
    ctx.lineTo(pLeft.x, pLeft.y);
    ctx.closePath();

    const floorGrad = ctx.createLinearGradient(pTop.x, pTop.y, pBottom.x, pBottom.y);
    floorGrad.addColorStop(0, "#b8c0cc");
    floorGrad.addColorStop(0.35, "#a8b3c0");
    floorGrad.addColorStop(0.70, "#9aa5b5");
    floorGrad.addColorStop(1, "#8f9aa9");
    ctx.fillStyle = floorGrad;
    ctx.fill();
    ctx.strokeStyle = "#7d8999";
    ctx.lineWidth = 1.6;
    ctx.stroke();

    // Specular Overhead Lighting Sheen Across Polished Concrete Floor
    const sheenGrad = ctx.createRadialGradient(
      (pTop.x + pBottom.x) / 2,
      (pTop.y + pBottom.y) / 2,
      40,
      (pTop.x + pBottom.x) / 2,
      (pTop.y + pBottom.y) / 2,
      Math.abs(pRight.x - pLeft.x) * 0.45
    );
    sheenGrad.addColorStop(0, "rgba(255, 255, 255, 0.16)");
    sheenGrad.addColorStop(0.55, "rgba(255, 255, 255, 0.05)");
    sheenGrad.addColorStop(1, "rgba(255, 255, 255, 0.0)");
    ctx.fillStyle = sheenGrad;
    ctx.beginPath();
    ctx.moveTo(pTop.x, pTop.y);
    ctx.lineTo(pRight.x, pRight.y);
    ctx.lineTo(pBottom.x, pBottom.y);
    ctx.lineTo(pLeft.x, pLeft.y);
    ctx.closePath();
    ctx.fill();

    // Fine Concrete Expansion Seams
    if (options.visibilityState.floor_grid !== false) {
      ctx.strokeStyle = "rgba(255, 255, 255, 0.14)";
      ctx.lineWidth = 1;
      const divisions = 14;
      for (let i = 1; i < divisions; i++) {
        const t = i / divisions;
        const a1 = projectPoint({ x: minX + t * spanX, y: minY, z: 0 }, cam);
        const a2 = projectPoint({ x: minX + t * spanX, y: maxY, z: 0 }, cam);
        ctx.beginPath();
        ctx.moveTo(a1.x, a1.y);
        ctx.lineTo(a2.x, a2.y);
        ctx.stroke();

        const b1 = projectPoint({ x: minX, y: minY + t * spanY, z: 0 }, cam);
        const b2 = projectPoint({ x: maxX, y: minY + t * spanY, z: 0 }, cam);
        ctx.beginPath();
        ctx.moveTo(b1.x, b1.y);
        ctx.lineTo(b2.x, b2.y);
        ctx.stroke();
      }
    }

    // ─────────────────────────────────────────────────────────────
    // SOLID INDUSTRIAL WAREHOUSE WALLS (Skipped in Follow-Cam for clear unobstructed view)
    // ─────────────────────────────────────────────────────────────
    if (cam.mode === "Follow-Cam") {
      ctx.beginPath();
      ctx.moveTo(pTop.x, pTop.y);
      ctx.lineTo(pRight.x, pRight.y);
      ctx.lineTo(pBottom.x, pBottom.y);
      ctx.lineTo(pLeft.x, pLeft.y);
      ctx.closePath();
      ctx.strokeStyle = "#d97706";
      ctx.lineWidth = 2.0;
      ctx.stroke();
      return;
    }

    const wallHeight = 0.22;

    // 1. Back-Left North-West Wall (from pTop to pLeft)
    const pTopTop = projectPoint({ x: minX, y: minY, z: wallHeight }, cam);
    const pLeftTop = projectPoint({ x: minX, y: maxY, z: wallHeight }, cam);

    ctx.beginPath();
    ctx.moveTo(pTop.x, pTop.y);
    ctx.lineTo(pTopTop.x, pTopTop.y);
    ctx.lineTo(pLeftTop.x, pLeftTop.y);
    ctx.lineTo(pLeft.x, pLeft.y);
    ctx.closePath();
    ctx.fillStyle = "#8a96a7";
    ctx.fill();
    ctx.strokeStyle = "#64748b";
    ctx.lineWidth = 1.2;
    ctx.stroke();

    // Wall Panel Expansion Seams (Left Wall)
    for (let i = 1; i < 7; i++) {
      const t = i / 7;
      const wBase = projectPoint({ x: minX, y: minY + t * spanY, z: 0 }, cam);
      const wTop = projectPoint({ x: minX, y: minY + t * spanY, z: wallHeight }, cam);
      ctx.beginPath();
      ctx.moveTo(wBase.x, wBase.y);
      ctx.lineTo(wTop.x, wTop.y);
      ctx.strokeStyle = "rgba(255, 255, 255, 0.20)";
      ctx.lineWidth = 1;
      ctx.stroke();
    }

    // Top Coping Cap (Left Wall)
    const pTopCap0 = projectPoint({ x: minX - 0.005, y: minY - 0.005, z: wallHeight + 0.010 }, cam);
    const pLeftCap0 = projectPoint({ x: minX - 0.005, y: maxY + 0.005, z: wallHeight + 0.010 }, cam);
    ctx.beginPath();
    ctx.moveTo(pTopTop.x, pTopTop.y);
    ctx.lineTo(pTopCap0.x, pTopCap0.y);
    ctx.lineTo(pLeftCap0.x, pLeftCap0.y);
    ctx.lineTo(pLeftTop.x, pLeftTop.y);
    ctx.closePath();
    ctx.fillStyle = "#e2e8f0";
    ctx.fill();

    // Safety Baseboard (Left Wall)
    const pTopKick = projectPoint({ x: minX, y: minY, z: 0.012 }, cam);
    const pLeftKick = projectPoint({ x: minX, y: maxY, z: 0.012 }, cam);
    ctx.beginPath();
    ctx.moveTo(pTop.x, pTop.y);
    ctx.lineTo(pTopKick.x, pTopKick.y);
    ctx.lineTo(pLeftKick.x, pLeftKick.y);
    ctx.lineTo(pLeft.x, pLeft.y);
    ctx.closePath();
    ctx.fillStyle = "#475569";
    ctx.fill();

    // 2. Back-Right North-East Wall (from pTop to pRight - Illuminated Side)
    const pRightTop = projectPoint({ x: maxX, y: minY, z: wallHeight }, cam);
    ctx.beginPath();
    ctx.moveTo(pTop.x, pTop.y);
    ctx.lineTo(pTopTop.x, pTopTop.y);
    ctx.lineTo(pRightTop.x, pRightTop.y);
    ctx.lineTo(pRight.x, pRight.y);
    ctx.closePath();
    ctx.fillStyle = "#b8c4d2";
    ctx.fill();
    ctx.strokeStyle = "#78889b";
    ctx.lineWidth = 1.2;
    ctx.stroke();

    // Top Coping Cap (Right Wall)
    const pRightCap0 = projectPoint({ x: maxX + 0.005, y: minY - 0.005, z: wallHeight + 0.010 }, cam);
    ctx.beginPath();
    ctx.moveTo(pTopTop.x, pTopTop.y);
    ctx.lineTo(pTopCap0.x, pTopCap0.y);
    ctx.lineTo(pRightCap0.x, pRightCap0.y);
    ctx.lineTo(pRightTop.x, pRightTop.y);
    ctx.closePath();
    ctx.fillStyle = "#f1f5f9";
    ctx.fill();

    // Safety Baseboard (Right Wall)
    const pRightKick = projectPoint({ x: maxX, y: minY, z: 0.012 }, cam);
    ctx.beginPath();
    ctx.moveTo(pTop.x, pTop.y);
    ctx.lineTo(pTopKick.x, pTopKick.y);
    ctx.lineTo(pRightKick.x, pRightKick.y);
    ctx.lineTo(pRight.x, pRight.y);
    ctx.closePath();
    ctx.fillStyle = "#475569";
    ctx.fill();

    // Bright Yellow Safety Portal Doorway flush on North-East wall
    const doorX1 = minX + spanX * 0.76;
    const doorX2 = minX + spanX * 0.89;
    const doorH = 0.16;

    const pd0 = projectPoint({ x: doorX1, y: minY, z: 0 }, cam);
    const pd1 = projectPoint({ x: doorX2, y: minY, z: 0 }, cam);
    const pd2 = projectPoint({ x: doorX2, y: minY, z: doorH }, cam);
    const pd3 = projectPoint({ x: doorX1, y: minY, z: doorH }, cam);

    ctx.beginPath();
    ctx.moveTo(pd0.x, pd0.y);
    ctx.lineTo(pd1.x, pd1.y);
    ctx.lineTo(pd2.x, pd2.y);
    ctx.lineTo(pd3.x, pd3.y);
    ctx.closePath();
    ctx.fillStyle = "#cbd5e1";
    ctx.fill();
    ctx.strokeStyle = "#94a3b8";
    ctx.lineWidth = 1;
    ctx.stroke();

    const postW = 0.014;
    drawIsoBox(
      ctx,
      { x: doorX1 - 0.008, y: minY, z: 0 },
      { width: postW, length: postW, height: doorH + 0.02 },
      { top: "#facc15", left: "#ca8a04", right: "#eab308", stroke: "#854d0e" },
      cam
    );
    drawIsoBox(
      ctx,
      { x: (doorX1 + doorX2) / 2, y: minY, z: doorH },
      { width: doorX2 - doorX1 + 0.02, length: postW, height: 0.014 },
      { top: "#facc15", left: "#ca8a04", right: "#eab308", stroke: "#854d0e" },
      cam
    );
    drawIsoBox(
      ctx,
      { x: doorX2 + 0.008, y: minY, z: 0 },
      { width: postW, length: postW, height: doorH + 0.02 },
      { top: "#facc15", left: "#ca8a04", right: "#eab308", stroke: "#854d0e" },
      cam
    );

    const pt0 = projectPoint({ x: doorX1 - 0.02, y: minY + 0.01, z: 0 }, cam);
    const pt1 = projectPoint({ x: doorX2 + 0.02, y: minY + 0.01, z: 0 }, cam);
    const pt2 = projectPoint({ x: doorX2 + 0.02, y: minY + 0.06, z: 0 }, cam);
    ctx.strokeStyle = "#eab308";
    ctx.lineWidth = 2.0;
    ctx.beginPath();
    ctx.moveTo(pt0.x, pt0.y);
    ctx.lineTo(pt1.x, pt1.y);
    ctx.lineTo(pt2.x, pt2.y);
    ctx.stroke();
  }

  /**
   * Renders the Industrial Painted Yellow Navigation Highways, Turntable Nodes & Directional Chevrons (Exact Reference Image Recreated)
   */
  private renderGuidanceHighways(cam: CameraConfig, aisles: AisleData[] = []) {
    const ctx = this.ctx;

    if (aisles && aisles.length > 0) {
      ctx.strokeStyle = "rgba(234, 179, 8, 0.80)";
      ctx.lineWidth = 2.4;
      aisles.forEach((a) => {
        const pStart = projectPoint({ x: a.p1.x, y: a.p1.y }, cam);
        const pEnd = projectPoint({ x: a.p2.x, y: a.p2.y }, cam);
        ctx.beginPath();
        ctx.moveTo(pStart.x, pStart.y);
        ctx.lineTo(pEnd.x, pEnd.y);
        ctx.stroke();
      });
      return;
    }

    // Fallback static grid when no procedural layout is active
    const xLanes = [0.22, 0.42, 0.62, 0.82];
    const yHighways = [0.22, 0.42, 0.62, 0.82];

    // Painted Industrial Safety Yellow Lines Across Floor (Reference Image Style)
    ctx.strokeStyle = "#eab308";
    ctx.lineWidth = 2.8;

    // 1. East-West Highways (Parallel to X-Axis)
    yHighways.forEach((y) => {
      const pStart = projectPoint({ x: 0.12, y }, cam);
      const pEnd = projectPoint({ x: 0.90, y }, cam);
      ctx.beginPath();
      ctx.moveTo(pStart.x, pStart.y);
      ctx.lineTo(pEnd.x, pEnd.y);
      ctx.stroke();
    });

    // 2. North-South Highways (Parallel to Y-Axis)
    xLanes.forEach((x) => {
      const pStart = projectPoint({ x, y: 0.12 }, cam);
      const pEnd = projectPoint({ x, y: 0.90 }, cam);
      ctx.beginPath();
      ctx.moveTo(pStart.x, pStart.y);
      ctx.lineTo(pEnd.x, pEnd.y);
      ctx.stroke();
    });

    // 3. Floor Pallet Staging Outlines [ ] (Clean Industrial Layout)
    const stagingOutlines = [
      { x: 0.52, y: 0.32, w: 0.045, h: 0.055 },
      { x: 0.32, y: 0.52, w: 0.045, h: 0.055 },
      { x: 0.52, y: 0.72, w: 0.065, h: 0.065 },
    ];

    stagingOutlines.forEach((st) => {
      const s0 = projectPoint({ x: st.x - st.w / 2, y: st.y - st.h / 2, z: 0 }, cam);
      const s1 = projectPoint({ x: st.x + st.w / 2, y: st.y - st.h / 2, z: 0 }, cam);
      const s2 = projectPoint({ x: st.x + st.w / 2, y: st.y + st.h / 2, z: 0 }, cam);
      const s3 = projectPoint({ x: st.x - st.w / 2, y: st.y + st.h / 2, z: 0 }, cam);

      ctx.strokeStyle = "rgba(255, 255, 255, 0.65)";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(s0.x, s0.y);
      ctx.lineTo(s1.x, s1.y);
      ctx.lineTo(s2.x, s2.y);
      ctx.lineTo(s3.x, s3.y);
      ctx.closePath();
      ctx.stroke();

      // Yellow outer staging corner brackets
      ctx.strokeStyle = "#eab308";
      ctx.lineWidth = 2.0;
      const bracketArm = 6;
      ctx.beginPath();
      ctx.moveTo(s0.x + bracketArm, s0.y); ctx.lineTo(s0.x, s0.y); ctx.lineTo(s0.x, s0.y + bracketArm);
      ctx.moveTo(s1.x - bracketArm, s1.y); ctx.lineTo(s1.x, s1.y); ctx.lineTo(s1.x, s1.y + bracketArm);
      ctx.moveTo(s2.x - bracketArm, s2.y); ctx.lineTo(s2.x, s2.y); ctx.lineTo(s2.x, s2.y - bracketArm);
      ctx.moveTo(s3.x + bracketArm, s3.y); ctx.lineTo(s3.x, s3.y); ctx.lineTo(s3.x, s3.y - bracketArm);
      ctx.stroke();
    });
  }

  /**
   * Renders Dense Industrial High-Bay Storage Racks Along Warehouse Boundaries (Exact Reference Image Recreated)
   */
  private renderMultiAisleStorageRacks(cam: CameraConfig, options: RenderOptions) {
    const ctx = this.ctx;

    const drawPalletBay = (
      cx: number,
      cy: number,
      cargoType: "cartons" | "crates",
      levels: number = 3
    ) => {
      const postW = 0.005;
      const rackW = 0.038;
      const rackL = 0.038;
      const rackH = 0.026;

      // Vertical Upright Metal Frames
      drawIsoBox(ctx, { x: cx - rackW / 2, y: cy - rackL / 2, z: 0 }, { width: postW, length: postW, height: rackH * levels }, { top: "#64748b", left: "#334155", right: "#475569", stroke: "#1e293b" }, cam);
      drawIsoBox(ctx, { x: cx + rackW / 2, y: cy - rackL / 2, z: 0 }, { width: postW, length: postW, height: rackH * levels }, { top: "#64748b", left: "#334155", right: "#475569", stroke: "#1e293b" }, cam);
      drawIsoBox(ctx, { x: cx + rackW / 2, y: cy + rackL / 2, z: 0 }, { width: postW, length: postW, height: rackH * levels }, { top: "#64748b", left: "#334155", right: "#475569", stroke: "#1e293b" }, cam);
      drawIsoBox(ctx, { x: cx - rackW / 2, y: cy + rackL / 2, z: 0 }, { width: postW, length: postW, height: rackH * levels }, { top: "#64748b", left: "#334155", right: "#475569", stroke: "#1e293b" }, cam);

      // Multi-Tier Shelves with Wooden Pallets & Cardboard Boxes (Reference Image)
      for (let lvl = 0; lvl < levels; lvl++) {
        const curZ = lvl * rackH;

        // Orange Horizontal Load Beam
        drawIsoBox(
          ctx,
          { x: cx, y: cy, z: curZ },
          { width: rackW + 0.002, length: rackL + 0.002, height: 0.003 },
          { top: "#ea580c", left: "#c2410c", right: "#9a3412", stroke: "#7c2d12" },
          cam
        );

        // Wooden Pine Pallet Base
        drawIsoBox(
          ctx,
          { x: cx, y: cy, z: curZ + 0.003 },
          { width: rackW - 0.004, length: rackL - 0.004, height: 0.004 },
          { top: "#d4a373", left: "#a97142", right: "#bc8a5f", stroke: "#8b5a2b" },
          cam
        );

        // Warm Cardboard Shipping Boxes (Pure Natural Brown Cardboard, Bright & Pleasant)
        const cargoZ = curZ + 0.007;
        const boxCombo = (lvl + Math.round(cx * 10)) % 3;

        if (boxCombo === 0) {
          // Single Large Master Carton
          drawIsoBox(
            ctx,
            { x: cx, y: cy, z: cargoZ },
            { width: 0.028, length: 0.028, height: 0.016 },
            { top: "#e2a567", left: "#b87c42", right: "#c88b48", stroke: "#8d5924" },
            cam
          );
        } else if (boxCombo === 1) {
          // Pair of Stacked Cartons
          drawIsoBox(
            ctx,
            { x: cx - 0.006, y: cy, z: cargoZ },
            { width: 0.014, length: 0.026, height: 0.015 },
            { top: "#deb887", left: "#af8254", right: "#c29767", stroke: "#8d5924" },
            cam
          );
          drawIsoBox(
            ctx,
            { x: cx + 0.006, y: cy, z: cargoZ },
            { width: 0.014, length: 0.026, height: 0.015 },
            { top: "#e2a567", left: "#b87c42", right: "#c88b48", stroke: "#8d5924" },
            cam
          );
        } else {
          // Three Compact Cartons
          drawIsoBox(
            ctx,
            { x: cx, y: cy - 0.006, z: cargoZ },
            { width: 0.026, length: 0.012, height: 0.014 },
            { top: "#d49b5c", left: "#a86e37", right: "#be834a", stroke: "#7c4e20" },
            cam
          );
          drawIsoBox(
            ctx,
            { x: cx, y: cy + 0.006, z: cargoZ },
            { width: 0.026, length: 0.012, height: 0.014 },
            { top: "#e2a567", left: "#b87c42", right: "#c88b48", stroke: "#8d5924" },
            cam
          );
        }
      }
    };

    // ─────────────────────────────────────────────────────────────
    // PERIMETER STORAGE ARRANGEMENT (Leaving Central Aisles Open)
    // ─────────────────────────────────────────────────────────────
    // 1. Continuous High-Bay Pallet Racking Along North-West Wall (Back-Left Wall)
    const nwRacksX = [0.10, 0.16, 0.22, 0.28, 0.34, 0.40, 0.46, 0.52];
    nwRacksX.forEach((x, i) => {
      drawPalletBay(x, 0.08, i % 2 === 0 ? "cartons" : "crates", 3);
    });

    // 2. Continuous Pallet Racking Along North-East Wall (Back-Right Wall)
    // Flanking the bright yellow safety portal
    const neRacksX1 = [0.58, 0.64, 0.70];
    neRacksX1.forEach((x, i) => {
      drawPalletBay(x, 0.08, "cartons", 3);
    });
    const neRacksX2 = [0.88, 0.94];
    neRacksX2.forEach((x, i) => {
      drawPalletBay(x, 0.08, "crates", 3);
    });

    // 3. West Perimeter Storage Columns (Left Boundary)
    const westRacksY = [0.20, 0.28, 0.36, 0.68, 0.76];
    westRacksY.forEach((y, i) => {
      drawPalletBay(0.08, y, i % 2 === 0 ? "cartons" : "crates", 3);
    });

    // 4. East Perimeter Storage Columns (Right Boundary)
    const eastRacksY = [0.20, 0.28, 0.36, 0.44, 0.52, 0.60, 0.68];
    eastRacksY.forEach((y, i) => {
      drawPalletBay(0.94, y, i % 2 === 0 ? "cartons" : "crates", 3);
    });

    // 5. South-West Perimeter Storage Racks (Bottom-Left Boundary)
    const swRacksX = [0.12, 0.18, 0.24, 0.30];
    swRacksX.forEach((x, i) => {
      drawPalletBay(x, 0.92, "cartons", 2);
    });

    // 6. Interior Center Picking Aisle Storage Racks (Filling Warehouse Center with Goods)
    // North-Center Storage Pods (between Y=0.22 and Y=0.52 highways)
    const midRacksNorth = [
      { x: 0.32, y: 0.32 },
      { x: 0.52, y: 0.32 },
      { x: 0.72, y: 0.32 },
    ];
    midRacksNorth.forEach((r, i) => {
      drawPalletBay(r.x, r.y, i % 2 === 0 ? "cartons" : "crates", 3);
    });

    // South-Center Storage Pods (between Y=0.52 and Y=0.82 highways)
    const midRacksSouth = [
      { x: 0.32, y: 0.72 },
      { x: 0.52, y: 0.72 },
      { x: 0.72, y: 0.72 },
    ];
    midRacksSouth.forEach((r, i) => {
      drawPalletBay(r.x, r.y, i % 2 === 0 ? "crates" : "cartons", 3);
    });

    // 7. Mobile Rolling Maintenance Safety Ladder Near Bottom-Right (Reference Image)
    const ladderX = 0.73;
    const ladderY = 0.88;
    drawIsoBox(
      ctx,
      { x: ladderX, y: ladderY, z: 0 },
      { width: 0.024, length: 0.024, height: 0.035 },
      { top: "#94a3b8", left: "#64748b", right: "#475569", stroke: "#334155" },
      cam
    );
    // Ladder Top Safety Rail
    drawIsoBox(
      ctx,
      { x: ladderX, y: ladderY, z: 0.035 },
      { width: 0.022, length: 0.022, height: 0.012 },
      { top: "#cbd5e1", left: "#94a3b8", right: "#64748b", stroke: "#334155" },
      cam
    );
  }

  /**
   * Renders Automated High-Speed Inductive AMR Charging Station (Aligned with West AGV Highway)
   */
  private renderChargingStation(cam: CameraConfig) {
    const ctx = this.ctx;

    // Dedicated AGV Docking Bay Aligned with West Highway at X = 0.11, Y = 0.52
    const zX = 0.11;
    const zY = 0.52;
    const zW = 0.055;
    const zL = 0.090;

    const pz0 = projectPoint({ x: zX - zW / 2, y: zY - zL / 2, z: 0 }, cam);
    const pz1 = projectPoint({ x: zX + zW / 2, y: zY - zL / 2, z: 0 }, cam);
    const pz2 = projectPoint({ x: zX + zW / 2, y: zY + zL / 2, z: 0 }, cam);
    const pz3 = projectPoint({ x: zX - zW / 2, y: zY + zL / 2, z: 0 }, cam);

    // Clean Light-Themed Safety Boundary Floor Area
    ctx.beginPath();
    ctx.moveTo(pz0.x, pz0.y);
    ctx.lineTo(pz1.x, pz1.y);
    ctx.lineTo(pz2.x, pz2.y);
    ctx.lineTo(pz3.x, pz3.y);
    ctx.closePath();
    ctx.fillStyle = "rgba(248, 250, 252, 0.70)";
    ctx.fill();
    ctx.strokeStyle = "#eab308";
    ctx.lineWidth = 1.4;
    ctx.setLineDash([4, 3]);
    ctx.stroke();
    ctx.setLineDash([]);

    // Dual Inductive Charging Floor Contact Plates (Light Stainless Steel with Gold Terminals)
    const pads = [{ x: 0.11, y: 0.49 }, { x: 0.11, y: 0.55 }];
    pads.forEach((pad, pIdx) => {
      drawIsoBox(
        ctx,
        { x: pad.x, y: pad.y, z: 0 },
        { width: 0.024, length: 0.024, height: 0.003 },
        { top: "#f8fafc", left: "#cbd5e1", right: "#e2e8f0", stroke: "#94a3b8" },
        cam
      );

      drawIsoBox(
        ctx,
        { x: pad.x, y: pad.y, z: 0.003 },
        { width: 0.016, length: 0.016, height: 0.002 },
        { top: "#fef08a", left: "#fde047", right: "#eab308", stroke: "#ca8a04" },
        cam
      );

      // Subtle cyan energy ring
      const p = projectPoint({ x: pad.x, y: pad.y, z: 0.006 }, cam);
      const pulse = 6 + ((this.animTick * 0.8 + pIdx * 15) % 20) * 0.30;
      ctx.beginPath();
      ctx.ellipse(p.x, p.y, pulse, pulse * 0.55, 0, 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(14, 165, 233, 0.45)";
      ctx.lineWidth = 1.0;
      ctx.stroke();
    });

    // Sleek White/Light-Industrial Rapid Charging Station Kiosk
    drawIsoBox(
      ctx,
      { x: 0.076, y: 0.52, z: 0 },
      { width: 0.014, length: 0.030, height: 0.048 },
      { top: "#ffffff", left: "#e2e8f0", right: "#cbd5e1", stroke: "#94a3b8" },
      cam
    );

    // Kiosk Top Emerald LED Indicator Strip
    drawIsoBox(
      ctx,
      { x: 0.076, y: 0.52, z: 0.048 },
      { width: 0.012, length: 0.026, height: 0.005 },
      { top: "#34d399", left: "#10b981", right: "#059669", stroke: "#047857" },
      cam
    );

    // Clean, Floating Light-Themed Station Header Badge (No Emoji, No Collisions)
    const pKioskRoof = projectPoint({ x: 0.076, y: 0.52, z: 0.053 }, cam);
    ctx.font = "bold 7px 'JetBrains Mono', monospace";
    const headerText = "CHARGE BAY";
    const hMetrics = ctx.measureText(headerText);
    const hBoxW = hMetrics.width + 12;
    const hBoxH = 13;
    const badgeY = pKioskRoof.y - 18;

    // Elegant vertical mounting stem from kiosk roof to floating badge
    ctx.beginPath();
    ctx.moveTo(pKioskRoof.x, pKioskRoof.y);
    ctx.lineTo(pKioskRoof.x, badgeY + hBoxH);
    ctx.strokeStyle = "rgba(2, 132, 199, 0.40)";
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = "#ffffff";
    safeRoundRect(ctx, pKioskRoof.x - hBoxW / 2, badgeY, hBoxW, hBoxH, 3);
    ctx.fill();
    ctx.strokeStyle = "#0284c7";
    ctx.lineWidth = 0.9;
    ctx.stroke();

    ctx.fillStyle = "#0369a1";
    ctx.textAlign = "center";
    ctx.fillText(headerText, pKioskRoof.x, badgeY + 9.5);
  }

  /**
   * Topological back-to-front Painter's Sort for axis-aligned 3D footprints in isometric/perspective view.
   * Ensures objects behind a tall rack or vehicle are always occluded rather than rendering above it.
   */
  private sortIsoSceneItems<
    T extends {
      id: string;
      minX: number;
      maxX: number;
      minY: number;
      maxY: number;
      centerDepth: number;
    }
  >(items: T[]): T[] {
    const n = items.length;
    if (n <= 1) return items;

    const eps = 1e-4;
    const adj: number[][] = Array.from({ length: n }, () => []);
    const indeg = new Array<number>(n).fill(0);

    for (let i = 0; i < n; i++) {
      const a = items[i];
      for (let j = i + 1; j < n; j++) {
        const b = items[j];
        const bBehindX = b.maxX <= a.minX + eps;
        const aBehindX = a.maxX <= b.minX + eps;
        const bBehindY = b.maxY <= a.minY + eps;
        const aBehindY = a.maxY <= b.minY + eps;

        if ((bBehindX || bBehindY) && !(aBehindX || aBehindY)) {
          adj[j].push(i);
          indeg[i]++;
        } else if ((aBehindX || aBehindY) && !(bBehindX || bBehindY)) {
          adj[i].push(j);
          indeg[j]++;
        }
      }
    }

    const done = new Array<boolean>(n).fill(false);
    const result: T[] = [];

    for (let step = 0; step < n; step++) {
      let bestIdx = -1;
      for (let i = 0; i < n; i++) {
        if (!done[i] && indeg[i] === 0) {
          if (bestIdx === -1 || items[i].centerDepth < items[bestIdx].centerDepth) {
            bestIdx = i;
          }
        }
      }
      if (bestIdx === -1) {
        // Fallback cycle-breaker using geometric centerDepth
        for (let i = 0; i < n; i++) {
          if (!done[i]) {
            if (bestIdx === -1 || items[i].centerDepth < items[bestIdx].centerDepth) {
              bestIdx = i;
            }
          }
        }
      }
      done[bestIdx] = true;
      result.push(items[bestIdx]);
      for (const nxt of adj[bestIdx]) {
        indeg[nxt]--;
      }
    }

    return result;
  }

  /**
   * Renders ground-level flush station bays (driveable pickup staging pads, delivery roller aprons,
   * and inductive charging plates) so AMRs pull onto stations without ever passing through 3D blocks.
   */
  private renderStationFloorZones(cam: CameraConfig, targets: TargetData[]) {
    const ctx = this.ctx;
    targets.forEach((target, idx) => {
      const sType = target.station_type ?? (idx < 3 ? "pickup" : "delivery");
      const isPickup = sType === "pickup";
      const isCharging = sType === "charging";
      const sx = target.position.x;
      const sy = target.position.y;
      const halfSize = Math.max(0.018, Math.min(target.radius ?? 0.018, 0.024));

      const b0 = projectPoint({ x: sx - halfSize, y: sy - halfSize, z: 0 }, cam);
      const b1 = projectPoint({ x: sx + halfSize, y: sy - halfSize, z: 0 }, cam);
      const b2 = projectPoint({ x: sx + halfSize, y: sy + halfSize, z: 0 }, cam);
      const b3 = projectPoint({ x: sx - halfSize, y: sy + halfSize, z: 0 }, cam);

      ctx.beginPath();
      ctx.moveTo(b0.x, b0.y);
      ctx.lineTo(b1.x, b1.y);
      ctx.lineTo(b2.x, b2.y);
      ctx.lineTo(b3.x, b3.y);
      ctx.closePath();
      ctx.fillStyle = isCharging ? "rgba(234, 179, 8, 0.18)" : isPickup ? "rgba(14, 165, 233, 0.14)" : "rgba(16, 185, 129, 0.16)";
      ctx.fill();
      ctx.strokeStyle = isCharging ? "#eab308" : isPickup ? "#0284c7" : "#10b981";
      ctx.lineWidth = 1.4;
      ctx.stroke();

      // Inner flush metallic loading plate / roller stripes at ground level (non-obstructing)
      if (!isCharging && !isPickup) {
        for (let r = -1; r <= 1; r++) {
          const ry = sy + r * halfSize * 0.45;
          const r1 = projectPoint({ x: sx - halfSize * 0.65, y: ry, z: 0.001 }, cam);
          const r2 = projectPoint({ x: sx + halfSize * 0.65, y: ry, z: 0.001 }, cam);
          ctx.beginPath();
          ctx.moveTo(r1.x, r1.y);
          ctx.lineTo(r2.x, r2.y);
          ctx.strokeStyle = "rgba(16, 185, 129, 0.55)";
          ctx.lineWidth = 1.2;
          ctx.stroke();
        }
      } else {
        const inner = halfSize * 0.60;
        const i0 = projectPoint({ x: sx - inner, y: sy - inner, z: 0.001 }, cam);
        const i1 = projectPoint({ x: sx + inner, y: sy - inner, z: 0.001 }, cam);
        const i2 = projectPoint({ x: sx + inner, y: sy + inner, z: 0.001 }, cam);
        const i3 = projectPoint({ x: sx - inner, y: sy + inner, z: 0.001 }, cam);
        ctx.beginPath();
        ctx.moveTo(i0.x, i0.y);
        ctx.lineTo(i1.x, i1.y);
        ctx.lineTo(i2.x, i2.y);
        ctx.lineTo(i3.x, i3.y);
        ctx.closePath();
        ctx.fillStyle = isCharging ? "rgba(254, 240, 138, 0.55)" : "rgba(186, 230, 253, 0.45)";
        ctx.fill();
      }
    });
  }

  /**
   * Registers station labels in the overlay pipeline without placing solid 3D boxes inside drivable bay centers.
   */
  private collectStation3DItems(
    cam: CameraConfig,
    targets: TargetData[],
    sceneItems: Array<{
      id: string;
      minX: number;
      maxX: number;
      minY: number;
      maxY: number;
      centerDepth: number;
      drawGeometry: () => void;
      drawOverlay?: () => void;
    }>
  ) {
    const ctx = this.ctx;

    targets.forEach((target, idx) => {
      const sType = target.station_type ?? (idx < 3 ? "pickup" : "delivery");
      const isPickup = sType === "pickup";
      const isCharging = sType === "charging";
      const sx = target.position.x;
      const sy = target.position.y;

      sceneItems.push({
        id: `station_${target.id ?? idx}`,
        minX: sx - 0.004,
        maxX: sx + 0.004,
        minY: sy - 0.004,
        maxY: sy + 0.004,
        centerDepth: projectPoint({ x: sx, y: sy, z: 0 }, cam).depth - 0.05,
        drawGeometry: () => {
          // Thin flush floor pad plate (z <= 0.002) so docking AMRs sit cleanly on top of the pad
          if (isCharging) {
            drawIsoBox(
              ctx,
              { x: sx, y: sy, z: 0 },
              { width: 0.020, length: 0.020, height: 0.002 },
              { top: "#fef08a", left: "#eab308", right: "#ca8a04", stroke: "#854d0e" },
              cam
            );
          }
        },
        drawOverlay: () => {
          const bayName = target.label ?? (isCharging ? `CHG` : isPickup ? `RACK ${idx + 1}` : `DOCK ${idx + 1}`);
          ctx.font = "bold 7px 'JetBrains Mono', monospace";
          const textMetrics = ctx.measureText(bayName);
          const badgeW = textMetrics.width + 12;
          const badgeH = 13;

          const pStationApex = projectPoint({ x: sx, y: sy, z: 0.006 }, cam);
          const badgeY = pStationApex.y - 22;

          ctx.beginPath();
          ctx.moveTo(pStationApex.x, pStationApex.y);
          ctx.lineTo(pStationApex.x, badgeY + badgeH);
          ctx.strokeStyle = isCharging ? "rgba(234, 179, 8, 0.45)" : isPickup ? "rgba(2, 132, 199, 0.40)" : "rgba(16, 185, 129, 0.40)";
          ctx.lineWidth = 1;
          ctx.stroke();

          ctx.fillStyle = "#ffffff";
          safeRoundRect(ctx, pStationApex.x - badgeW / 2, badgeY, badgeW, badgeH, 3);
          ctx.fill();
          ctx.strokeStyle = isCharging ? "#eab308" : isPickup ? "#0284c7" : "#10b981";
          ctx.lineWidth = 0.9;
          ctx.stroke();

          ctx.fillStyle = isCharging ? "#a16207" : isPickup ? "#0369a1" : "#047857";
          ctx.textAlign = "center";
          ctx.fillText(bayName, pStationApex.x, badgeY + 9.5);
        },
      });
    });
  }

  /**
   * Computes an orthogonal multi-segment AGV corridor highway route
   */
  private computeCorridorWaypoints(
    pStart: { x: number; y: number },
    pGoal: { x: number; y: number },
    aisles: AisleData[] = []
  ): Array<{ x: number; y: number }> {
    const dx = pGoal.x - pStart.x;
    const dy = pGoal.y - pStart.y;
    if (Math.abs(dx) < 0.06 || Math.hypot(dx, dy) < 0.12) {
      return [pStart, pGoal];
    }

    const horizAisles = aisles.filter((a) => a.orientation === "horizontal").map((a) => a.p1.y);
    const crossways = horizAisles.length > 0 ? horizAisles : [0.22, 0.42, 0.62, 0.82];
    const bestY = crossways.reduce((prev, curr) =>
      Math.abs(pStart.y - curr) + Math.abs(pGoal.y - curr) * 0.4 <
      Math.abs(pStart.y - prev) + Math.abs(pGoal.y - prev) * 0.4
        ? curr
        : prev
    );

    return [
      pStart,
      { x: pStart.x, y: bestY },
      { x: pGoal.x, y: bestY },
      pGoal,
    ];
  }

  /**
   * Resolves the live mission destination station for an AMR (pickup rack vs delivery dock).
   */
  private resolveAgentTarget(ag: AgentData, targets: TargetData[]): TargetData | undefined {
    if (!targets || targets.length === 0) return undefined;
    const mission: any = ag.mission;
    if (mission) {
      const targetStationId = mission.cargo_loaded
        ? mission.delivery_station_id
        : mission.pickup_station_id;
      if (targetStationId) {
        const matched = targets.find((t) => t.station_id === targetStationId);
        if (matched) return matched;
      }
    }
    if (ag.assigned_target !== undefined) {
      return targets[ag.assigned_target % targets.length];
    }
    return undefined;
  }

  private formatAmrLabel(id: string | undefined, idx: number): string {
    const parsed = id && id.startsWith("agent_") ? parseInt(id.replace("agent_", ""), 10) : idx;
    const oneBased = Number.isFinite(parsed) ? parsed + 1 : idx + 1;
    return `AMR-${String(oneBased).padStart(2, "0")}`;
  }

  /**
   * Returns true backend rack-free A* navigation waypoints when provided, otherwise safe corridor fallback.
   */
  private getAgentPath(
    ag: AgentData,
    pos: { x: number; y: number },
    targets: TargetData[],
    aisles: AisleData[] = []
  ): Array<{ x: number; y: number }> {
    if (ag.planned_path && ag.planned_path.length > 0) {
      return [{ x: pos.x, y: pos.y }, ...ag.planned_path];
    }
    const destTarget = this.resolveAgentTarget(ag, targets);
    if (!destTarget) return [];
    return this.computeCorridorWaypoints(pos, destTarget.position, aisles);
  }

  /**
   * Renders AMR floor corridors, safety footprint rings, and heading arrows at ground level (z = 0).
   */
  private renderRobotFloorOverlays(
    cam: CameraConfig,
    agents: AgentData[],
    targets: TargetData[],
    options: RenderOptions,
    aisles: AisleData[] = []
  ) {
    const ctx = this.ctx;

    agents.forEach((ag, idx) => {
      if (options.visibilityState && options.visibilityState[ag.id] === false) return;

      const pos = this.smoothPositions[ag.id] || {
        x: ag.position?.x ?? 0.5,
        y: ag.position?.y ?? 0.5,
        heading: ag.heading ?? 0,
        speed: ag.speed ?? 0,
      };
      const theme = AGENT_THEMES[idx % AGENT_THEMES.length];
      const isSelected = ag.id === options.selectedRobotId;
      const pScreen = projectPoint({ x: pos.x, y: pos.y, z: 0 }, cam);

      const waypoints = this.getAgentPath(ag, pos, targets, aisles);
      if (waypoints.length > 1) {
        const screenPoints = waypoints.map((wp) => projectPoint({ x: wp.x, y: wp.y, z: 0 }, cam));

        ctx.save();
        ctx.lineJoin = "round";
        ctx.lineCap = "round";
        if (isSelected) {
          // Soft guide glow under selected unit's active rack-free route
          ctx.beginPath();
          ctx.moveTo(screenPoints[0].x, screenPoints[0].y);
          for (let i = 1; i < screenPoints.length; i++) ctx.lineTo(screenPoints[i].x, screenPoints[i].y);
          ctx.strokeStyle = "rgba(29, 78, 216, 0.22)";
          ctx.lineWidth = 6.0;
          ctx.stroke();

          ctx.beginPath();
          ctx.moveTo(screenPoints[0].x, screenPoints[0].y);
          for (let i = 1; i < screenPoints.length; i++) ctx.lineTo(screenPoints[i].x, screenPoints[i].y);
          ctx.strokeStyle = "#1d4ed8";
          ctx.lineWidth = 2.4;
          ctx.stroke();

          // Directional flow chevrons along path segments
          for (let i = 0; i < screenPoints.length - 1; i++) {
            const a = screenPoints[i];
            const b = screenPoints[i + 1];
            const segLen = Math.hypot(b.x - a.x, b.y - a.y);
            if (segLen > 24) {
              const mx = (a.x + b.x) * 0.5;
              const my = (a.y + b.y) * 0.5;
              const ang = Math.atan2(b.y - a.y, b.x - a.x);
              ctx.beginPath();
              ctx.moveTo(mx + Math.cos(ang) * 4, my + Math.sin(ang) * 4);
              ctx.lineTo(mx - Math.cos(ang - 0.55) * 4.5, my - Math.sin(ang - 0.55) * 4.5);
              ctx.lineTo(mx - Math.cos(ang + 0.55) * 4.5, my - Math.sin(ang + 0.55) * 4.5);
              ctx.closePath();
              ctx.fillStyle = "#1d4ed8";
              ctx.fill();
            }
          }

          // Clean intermediate turn markers + final destination beacon ring
          for (let i = 1; i < screenPoints.length; i++) {
            const wp = screenPoints[i];
            const isGoal = i === screenPoints.length - 1;
            ctx.beginPath();
            ctx.arc(wp.x, wp.y, isGoal ? 4.5 : 2.2, 0, Math.PI * 2);
            ctx.fillStyle = isGoal ? "#16a34a" : "#ffffff";
            ctx.fill();
            ctx.strokeStyle = isGoal ? "#ffffff" : "#1d4ed8";
            ctx.lineWidth = 1.4;
            ctx.stroke();
          }
        } else {
          // Unobtrusive muted path trace for unselected AMRs
          ctx.beginPath();
          ctx.moveTo(screenPoints[0].x, screenPoints[0].y);
          for (let i = 1; i < screenPoints.length; i++) ctx.lineTo(screenPoints[i].x, screenPoints[i].y);
          ctx.strokeStyle = theme.glow;
          ctx.lineWidth = 1.25;
          ctx.setLineDash([4, 4]);
          ctx.stroke();
          ctx.setLineDash([]);
        }
        ctx.restore();
      }

      const rInner = 14;
      const rOuter = 26;
      ctx.beginPath();
      ctx.ellipse(pScreen.x, pScreen.y, rInner, rInner * 0.55, 0, 0, Math.PI * 2);
      ctx.strokeStyle = isSelected ? theme.primary : theme.glow;
      ctx.lineWidth = 1.1;
      ctx.stroke();

      ctx.beginPath();
      ctx.ellipse(pScreen.x, pScreen.y, rOuter, rOuter * 0.55, 0, 0, Math.PI * 2);
      ctx.strokeStyle = isSelected ? theme.ring : theme.glow;
      ctx.lineWidth = 0.9;
      ctx.stroke();

      if (isSelected && cam.mode === "Follow-Cam") {
        ctx.beginPath();
        ctx.ellipse(pScreen.x, pScreen.y, 32, 17.5, 0, 0, Math.PI * 2);
        ctx.strokeStyle = "rgba(29, 78, 216, 0.55)";
        ctx.lineWidth = 1.6;
        ctx.setLineDash([4, 3]);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      const fwd1 = 0.020;
      const fwd2 = 0.040;
      const pFwd1 = projectPoint({
        x: pos.x + Math.cos(pos.heading) * fwd1,
        y: pos.y + Math.sin(pos.heading) * fwd1,
        z: 0,
      }, cam);
      const pFwd2 = projectPoint({
        x: pos.x + Math.cos(pos.heading) * fwd2,
        y: pos.y + Math.sin(pos.heading) * fwd2,
        z: 0,
      }, cam);

      ctx.beginPath();
      ctx.moveTo(pScreen.x, pScreen.y);
      ctx.lineTo(pFwd1.x, pFwd1.y);
      ctx.lineTo(pFwd2.x, pFwd2.y);
      ctx.strokeStyle = theme.primary;
      ctx.lineWidth = isSelected ? 2.2 : 1.5;
      ctx.setLineDash([3, 2]);
      ctx.stroke();
      ctx.setLineDash([]);

      const headAngle = Math.atan2(pFwd2.y - pFwd1.y, pFwd2.x - pFwd1.x);
      ctx.beginPath();
      ctx.moveTo(pFwd2.x, pFwd2.y);
      ctx.lineTo(pFwd2.x - 4.0 * Math.cos(headAngle - 0.45), pFwd2.y - 4.0 * Math.sin(headAngle - 0.45));
      ctx.moveTo(pFwd2.x, pFwd2.y);
      ctx.lineTo(pFwd2.x - 4.0 * Math.cos(headAngle + 0.45), pFwd2.y - 4.0 * Math.sin(headAngle + 0.45));
      ctx.strokeStyle = theme.primary;
      ctx.lineWidth = 1.3;
      ctx.stroke();
    });
  }

  /**
   * Collects proportionally sized AMR 3D chassis models & labels for depth-sorted drawing.
   */
  private collectRobot3DItems(
    cam: CameraConfig,
    agents: AgentData[],
    options: RenderOptions,
    sceneItems: Array<{
      id: string;
      minX: number;
      maxX: number;
      minY: number;
      maxY: number;
      centerDepth: number;
      drawGeometry: () => void;
      drawOverlay?: () => void;
    }>
  ) {
    const ctx = this.ctx;

    agents.forEach((ag, idx) => {
      if (options.visibilityState && options.visibilityState[ag.id] === false) return;

      const pos = this.smoothPositions[ag.id] || {
        x: ag.position?.x ?? 0.5,
        y: ag.position?.y ?? 0.5,
        heading: ag.heading ?? 0,
        speed: ag.speed ?? 0,
      };
      const theme = AGENT_THEMES[idx % AGENT_THEMES.length];
      const isSelected = ag.id === options.selectedRobotId;
      const r = Math.max(0.010, Math.min(ag.radius ?? 0.014, 0.017));
      const baseSize = r * 1.48;
      const halfExtent = baseSize * 0.5;
      const pScreen = projectPoint({ x: pos.x, y: pos.y, z: 0 }, cam);

      sceneItems.push({
        id: `robot_${ag.id}`,
        minX: pos.x - halfExtent,
        maxX: pos.x + halfExtent,
        minY: pos.y - halfExtent,
        maxY: pos.y + halfExtent,
        centerDepth: pScreen.depth,
        drawGeometry: () => {
          ctx.beginPath();
          ctx.ellipse(pScreen.x, pScreen.y + 1, 11, 6, 0, 0, Math.PI * 2);
          ctx.fillStyle = "rgba(0, 0, 0, 0.35)";
          ctx.fill();

          drawIsoBox(
            ctx,
            { x: pos.x, y: pos.y, z: 0 },
            { width: baseSize, length: baseSize, height: 0.008 },
            { top: theme.primary, left: "#0f172a", right: "#1e293b", stroke: theme.primary },
            cam
          );
          drawIsoBox(
            ctx,
            { x: pos.x, y: pos.y, z: 0.008 },
            { width: baseSize * 0.86, length: baseSize * 0.86, height: 0.013 },
            {
              top: isSelected ? "#f0fdf4" : "#ffffff",
              left: "#94a3b8",
              right: "#cbd5e1",
              stroke: isSelected ? theme.primary : "#64748b",
            },
            cam
          );
          drawIsoBox(
            ctx,
            { x: pos.x, y: pos.y, z: 0.021 },
            { width: baseSize * 0.72, length: baseSize * 0.72, height: 0.005 },
            { top: "#334155", left: "#1e293b", right: "#475569", stroke: "#0f172a" },
            cam
          );

          const pLidar = projectPoint({ x: pos.x, y: pos.y, z: 0.026 }, cam);
          ctx.beginPath();
          ctx.arc(pLidar.x, pLidar.y, 2.2, 0, Math.PI * 2);
          ctx.fillStyle = "#0f172a";
          ctx.fill();

          if (ag.cargo_loaded) {
            drawIsoBox(
              ctx,
              { x: pos.x, y: pos.y, z: 0.026 },
              { width: baseSize * 0.68, length: baseSize * 0.68, height: 0.016 },
              { top: "#e2a567", left: "#b87c42", right: "#c88b48", stroke: "#8d5924" },
              cam
            );
          }
        },
        drawOverlay: () => {
          const botLabel = this.formatAmrLabel(ag.id, idx);
          ctx.font = "bold 7px 'JetBrains Mono', monospace";
          const tagMetrics = ctx.measureText(botLabel);
          const tagW = Math.max(38, tagMetrics.width + 10);
          const tagH = 13;

          const pApex = projectPoint(
            { x: pos.x, y: pos.y, z: ag.cargo_loaded ? 0.045 : 0.031 },
            cam
          );
          const botBadgeY = pApex.y - 14;

          ctx.beginPath();
          ctx.moveTo(pApex.x, pApex.y);
          ctx.lineTo(pApex.x, botBadgeY + tagH);
          ctx.strokeStyle = theme.glow;
          ctx.lineWidth = 1;
          ctx.stroke();

          ctx.fillStyle = "#ffffff";
          safeRoundRect(ctx, pApex.x - tagW / 2, botBadgeY, tagW, tagH, 3);
          ctx.fill();
          ctx.strokeStyle = theme.primary;
          ctx.lineWidth = 0.9;
          ctx.stroke();

          ctx.fillStyle = theme.text;
          ctx.textAlign = "center";
          ctx.fillText(botLabel, pApex.x, botBadgeY + 9.5);

          if (isSelected) {
            ctx.strokeStyle = theme.primary;
            ctx.lineWidth = 1.8;
            safeRoundRect(ctx, pApex.x - tagW / 2 - 1, botBadgeY - 1, tagW + 2, tagH + 2, 4);
            ctx.stroke();
          }
        },
      });
    });
  }

  /**
   * Collects proportionally sized Forklifts, Pallet Stacks & Closure Barriers for depth-sorted drawing.
   */
  private collectObstacle3DItems(
    cam: CameraConfig,
    obstacles: ObstacleData[],
    sceneItems: Array<{
      id: string;
      minX: number;
      maxX: number;
      minY: number;
      maxY: number;
      centerDepth: number;
      drawGeometry: () => void;
      drawOverlay?: () => void;
    }>
  ) {
    const ctx = this.ctx;

    obstacles.forEach((obs) => {
      const cached = this.smoothObstacles[String(obs.id)];
      const obsPos = cached || { x: obs.position.x, y: obs.position.y, heading: obs.heading ?? 0 };
      const r = Math.max(0.011, Math.min(obs.radius ?? 0.016, 0.020));
      const p = projectPoint({ x: obsPos.x, y: obsPos.y, z: 0 }, cam);

      if (obs.type === "forklift") {
        const heading = cached?.heading ?? obs.heading ?? 0;
        const horizontal = Math.abs(Math.cos(heading)) >= Math.abs(Math.sin(heading));
        const signX = Math.cos(heading) >= 0 ? 1 : -1;
        const signY = Math.sin(heading) >= 0 ? 1 : -1;

        const bodyW = horizontal ? r * 1.65 : r * 1.35;
        const bodyL = horizontal ? r * 1.35 : r * 1.65;
        const mastOffX = horizontal ? signX * r * 0.65 : 0;
        const mastOffY = horizontal ? 0 : signY * r * 0.65;
        const cabOffX = horizontal ? -signX * r * 0.28 : 0;
        const cabOffY = horizontal ? 0 : -signY * r * 0.28;

        sceneItems.push({
          id: `obs_${obs.id}`,
          minX: obsPos.x - bodyW * 0.5,
          maxX: obsPos.x + bodyW * 0.5,
          minY: obsPos.y - bodyL * 0.5,
          maxY: obsPos.y + bodyL * 0.5,
          centerDepth: p.depth,
          drawGeometry: () => {
            ctx.beginPath();
            ctx.ellipse(p.x, p.y + 1.5, 16, 9, 0, 0, Math.PI * 2);
            ctx.fillStyle = "rgba(0, 0, 0, 0.36)";
            ctx.fill();

            drawIsoBox(
              ctx,
              { x: obsPos.x, y: obsPos.y, z: 0 },
              { width: bodyW, length: bodyL, height: 0.022 },
              { top: "#eab308", left: "#a16207", right: "#ca8a04", stroke: "#713f12" },
              cam
            );

            drawIsoBox(
              ctx,
              { x: obsPos.x + cabOffX, y: obsPos.y + cabOffY, z: 0.008 },
              { width: bodyW * 0.55, length: bodyL * 0.55, height: 0.020 },
              { top: "#1e293b", left: "#0f172a", right: "#334155", stroke: "#020617" },
              cam
            );

            drawIsoBox(
              ctx,
              { x: obsPos.x + mastOffX, y: obsPos.y + mastOffY, z: 0 },
              { width: horizontal ? 0.006 : bodyW * 0.72, length: horizontal ? bodyL * 0.72 : 0.006, height: 0.044 },
              { top: "#475569", left: "#1e293b", right: "#334155", stroke: "#0f172a" },
              cam
            );
          },
          drawOverlay: () => {
            const pMastTop = projectPoint({ x: obsPos.x, y: obsPos.y, z: 0.046 }, cam);
            const fLabel = obs.name || String(obs.id).toUpperCase();
            ctx.font = "bold 7px 'JetBrains Mono', monospace";
            const fMetrics = ctx.measureText(fLabel);
            const fBoxW = fMetrics.width + 12;
            const fBoxH = 13;
            const fBadgeY = pMastTop.y - 14;

            ctx.beginPath();
            ctx.moveTo(pMastTop.x, pMastTop.y);
            ctx.lineTo(pMastTop.x, fBadgeY + fBoxH);
            ctx.strokeStyle = "rgba(234, 179, 8, 0.45)";
            ctx.lineWidth = 1;
            ctx.stroke();

            ctx.fillStyle = "#ffffff";
            safeRoundRect(ctx, pMastTop.x - fBoxW / 2, fBadgeY, fBoxW, fBoxH, 3);
            ctx.fill();
            ctx.strokeStyle = "#eab308";
            ctx.lineWidth = 0.9;
            ctx.stroke();

            ctx.fillStyle = "#a16207";
            ctx.textAlign = "center";
            ctx.fillText(fLabel, pMastTop.x, fBadgeY + 9.5);
          },
        });
      } else if (obs.type === "pallet_stack") {
        const palSize = r * 1.48;
        const halfP = palSize * 0.5;
        const subOff = palSize * 0.22;
        const boxSize = palSize * 0.40;
        sceneItems.push({
          id: `obs_${obs.id}`,
          minX: obsPos.x - halfP,
          maxX: obsPos.x + halfP,
          minY: obsPos.y - halfP,
          maxY: obsPos.y + halfP,
          centerDepth: p.depth,
          drawGeometry: () => {
            ctx.beginPath();
            ctx.ellipse(p.x, p.y + 1.5, 13, 7, 0, 0, Math.PI * 2);
            ctx.fillStyle = "rgba(0, 0, 0, 0.30)";
            ctx.fill();

            drawIsoBox(
              ctx,
              { x: obsPos.x, y: obsPos.y, z: 0 },
              { width: palSize, length: palSize, height: 0.005 },
              { top: "#1d4ed8", left: "#1e40af", right: "#2563eb", stroke: "#172554" },
              cam
            );

            [
              { dx: -subOff, dy: -subOff },
              { dx: subOff, dy: -subOff },
              { dx: -subOff, dy: subOff },
              { dx: subOff, dy: subOff },
            ].forEach((bOff) => {
              drawIsoBox(
                ctx,
                { x: obsPos.x + bOff.dx, y: obsPos.y + bOff.dy, z: 0.005 },
                { width: boxSize, length: boxSize, height: 0.017 },
                { top: "#e2a567", left: "#b87c42", right: "#c88b48", stroke: "#8d5924" },
                cam
              );
            });
          },
        });
      } else if (obs.type === "dropped_box") {
        const s = r * 1.30;
        sceneItems.push({
          id: `obs_${obs.id}`,
          minX: obsPos.x - s * 0.5,
          maxX: obsPos.x + s * 0.5,
          minY: obsPos.y - s * 0.5,
          maxY: obsPos.y + s * 0.5,
          centerDepth: p.depth,
          drawGeometry: () => {
            ctx.beginPath();
            ctx.ellipse(p.x, p.y + 1, 9, 5, 0, 0, Math.PI * 2);
            ctx.fillStyle = "rgba(0, 0, 0, 0.28)";
            ctx.fill();

            drawIsoBox(
              ctx,
              { x: obsPos.x, y: obsPos.y, z: 0 },
              { width: s, length: s, height: 0.015 },
              { top: "#e2a567", left: "#b87c42", right: "#c88b48", stroke: "#8d5924" },
              cam
            );
            const pLabel = projectPoint({ x: obsPos.x, y: obsPos.y, z: 0.0155 }, cam);
            ctx.fillStyle = "rgba(255, 255, 255, 0.92)";
            ctx.fillRect(pLabel.x - 3, pLabel.y - 1.5, 6, 3);
          },
        });
      } else if (obs.type === "hazard_cone") {
        const s = r * 1.25;
        sceneItems.push({
          id: `obs_${obs.id}`,
          minX: obsPos.x - s * 0.5,
          maxX: obsPos.x + s * 0.5,
          minY: obsPos.y - s * 0.5,
          maxY: obsPos.y + s * 0.5,
          centerDepth: p.depth,
          drawGeometry: () => {
            drawIsoBox(
              ctx,
              { x: obsPos.x, y: obsPos.y, z: 0 },
              { width: s, length: s, height: 0.022 },
              { top: "#f97316", left: "#ea580c", right: "#c2410c", stroke: "#7c2d12" },
              cam
            );
          },
        });
      }
    });
  }

  /**
   * Renders geometric 360-deg LiDAR rays around each AMR from live backend obstacle distances.
   */
  private renderLidarRays(
    cam: CameraConfig,
    agents: AgentData[],
    options: RenderOptions,
    isTopDown: boolean = false
  ) {
    if (!options.showRays) return;
    const ctx = this.ctx;
    const zPlane = isTopDown ? 0 : 0.018;

    agents.forEach((ag) => {
      if (options.visibilityState && options.visibilityState[ag.id] === false) return;
      const smooth = this.smoothPositions[ag.id];
      const ox = smooth ? smooth.x : ag.position.x;
      const oy = smooth ? smooth.y : ag.position.y;
      const heading = smooth?.heading ?? ag.heading ?? 0;
      const rays = ag.lidar && ag.lidar.length > 0 ? ag.lidar : [1, 1, 1, 1, 1, 1, 1, 1];
      const maxRangeNorm = ag.lidar_range_norm ?? 0.14;
      const isSelected = ag.id === options.selectedRobotId;

      const pOrigin = projectPoint({ x: ox, y: oy, z: zPlane }, cam);
      const endpoints: Array<{ x: number; y: number; frac: number }> = [];

      for (let i = 0; i < rays.length; i++) {
        const angle = heading + (i * Math.PI * 2) / rays.length;
        const frac = Math.max(0.08, Math.min(1.0, rays[i]));
        const dist = frac * maxRangeNorm;
        const ex = ox + Math.cos(angle) * dist;
        const ey = oy + Math.sin(angle) * dist;
        const pEnd = projectPoint({ x: ex, y: ey, z: zPlane }, cam);
        endpoints.push({ x: pEnd.x, y: pEnd.y, frac });
      }

      if (endpoints.length > 2) {
        ctx.beginPath();
        ctx.moveTo(endpoints[0].x, endpoints[0].y);
        for (let i = 1; i < endpoints.length; i++) {
          ctx.lineTo(endpoints[i].x, endpoints[i].y);
        }
        ctx.closePath();
        ctx.fillStyle = isSelected
          ? "rgba(29, 78, 216, 0.12)"
          : isTopDown
          ? "rgba(56, 189, 248, 0.10)"
          : "rgba(2, 132, 199, 0.07)";
        ctx.fill();
      }

      endpoints.forEach((ep) => {
        const isHit = ep.frac < 0.88;
        const isClose = ep.frac < 0.45;
        ctx.beginPath();
        ctx.moveTo(pOrigin.x, pOrigin.y);
        ctx.lineTo(ep.x, ep.y);
        ctx.strokeStyle = isClose
          ? "rgba(220, 38, 38, 0.72)"
          : isHit
          ? "rgba(217, 119, 6, 0.65)"
          : isTopDown
          ? "rgba(56, 189, 248, 0.45)"
          : "rgba(2, 132, 199, 0.42)";
        ctx.lineWidth = isSelected ? 1.5 : 1.0;
        ctx.stroke();

        if (isHit) {
          ctx.beginPath();
          ctx.arc(ep.x, ep.y, isSelected ? 2.8 : 2.1, 0, Math.PI * 2);
          ctx.fillStyle = isClose ? "#dc2626" : "#d97706";
          ctx.fill();
        }
      });
    });
  }

  /**
   * Renders crisp, event-driven inter-agent RF packet transmissions.
   * Idle frames keep zero visual clutter; active TX renders Cobalt/Cyan directed arcs + sender halo,
   * while channel drops render only a brief midpoint X tick instead of lingering red lines.
   */
  private renderCommunicationLinks(
    cam: CameraConfig,
    agents: AgentData[],
    commLinks: CommLinkData[],
    options: RenderOptions,
    isTopDown: boolean = false
  ) {
    if (!options.showRF) return;
    const ctx = this.ctx;
    const zPlane = isTopDown ? 0 : 0.028;

    const getPos = (id: string): { x: number; y: number } | null => {
      const s = this.smoothPositions[id];
      if (s) return { x: s.x, y: s.y };
      const ag = agents.find((a) => a.id === id);
      return ag ? ag.position : null;
    };

    const drawDirectedArc = (
      pS: { x: number; y: number },
      pR: { x: number; y: number },
      fade: number,
      callout?: string
    ) => {
      const dx = pR.x - pS.x;
      const dy = pR.y - pS.y;
      const len = Math.hypot(dx, dy);
      if (len < 2) return;
      const lift = Math.min(28, len * 0.18);
      const cx = (pS.x + pR.x) * 0.5;
      const cy = (pS.y + pR.y) * 0.5 - (isTopDown ? 0 : lift);

      // Soft Cobalt outer glow
      ctx.beginPath();
      ctx.moveTo(pS.x, pS.y);
      ctx.quadraticCurveTo(cx, cy, pR.x, pR.y);
      ctx.strokeStyle = isTopDown
        ? `rgba(56, 189, 248, ${(0.28 * fade).toFixed(2)})`
        : `rgba(29, 78, 216, ${(0.24 * fade).toFixed(2)})`;
      ctx.lineWidth = 4.0;
      ctx.lineCap = "round";
      ctx.stroke();

      // Core gradient beam (Cobalt -> Cyan)
      const grad = ctx.createLinearGradient(pS.x, pS.y, pR.x, pR.y);
      grad.addColorStop(0, `rgba(29, 78, 216, ${(0.95 * fade).toFixed(2)})`);
      grad.addColorStop(1, `rgba(6, 182, 212, ${(0.95 * fade).toFixed(2)})`);
      ctx.beginPath();
      ctx.moveTo(pS.x, pS.y);
      ctx.quadraticCurveTo(cx, cy, pR.x, pR.y);
      ctx.strokeStyle = grad;
      ctx.lineWidth = 1.9;
      ctx.stroke();

      // Directional arrowhead near recipient
      const ang = Math.atan2(pR.y - cy, pR.x - cx);
      ctx.beginPath();
      ctx.moveTo(pR.x, pR.y);
      ctx.lineTo(pR.x - Math.cos(ang - 0.4) * 7, pR.y - Math.sin(ang - 0.4) * 7);
      ctx.lineTo(pR.x - Math.cos(ang + 0.4) * 7, pR.y - Math.sin(ang + 0.4) * 7);
      ctx.closePath();
      ctx.fillStyle = `rgba(6, 182, 212, ${fade.toFixed(2)})`;
      ctx.fill();

      // Single smooth traveling telemetry pulse along quadratic arc
      const t = (this.animTick * 0.06) % 1.0;
      const inv = 1 - t;
      const px = inv * inv * pS.x + 2 * inv * t * cx + t * t * pR.x;
      const py = inv * inv * pS.y + 2 * inv * t * cy + t * t * pR.y;
      ctx.beginPath();
      ctx.arc(px, py, 3.0, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(255, 255, 255, ${fade.toFixed(2)})`;
      ctx.fill();
      ctx.strokeStyle = `rgba(29, 78, 216, ${fade.toFixed(2)})`;
      ctx.lineWidth = 1.1;
      ctx.stroke();

      // Receiver ping ring
      ctx.beginPath();
      ctx.arc(pR.x, pR.y, 6.5, 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(6, 182, 212, ${(0.75 * fade).toFixed(2)})`;
      ctx.lineWidth = 1.3;
      ctx.stroke();

      // Optional clear TX callout pill at arc apex
      if (callout) {
        const apexX = 0.25 * pS.x + 0.5 * cx + 0.25 * pR.x;
        const apexY = 0.25 * pS.y + 0.5 * cy + 0.25 * pR.y - 10;
        ctx.font = "600 8px 'JetBrains Mono', monospace";
        const cw = ctx.measureText(callout).width + 10;
        ctx.save();
        ctx.globalAlpha = Math.max(0.55, fade);
        ctx.fillStyle = isTopDown ? "rgba(15, 23, 42, 0.92)" : "rgba(255, 255, 255, 0.94)";
        safeRoundRect(ctx, apexX - cw * 0.5, apexY - 7, cw, 14, 4);
        ctx.fill();
        ctx.strokeStyle = "#1d4ed8";
        ctx.lineWidth = 0.9;
        ctx.stroke();
        ctx.fillStyle = isTopDown ? "#e2e8f0" : "#111827";
        ctx.textAlign = "center";
        ctx.fillText(callout, apexX, apexY + 2.8);
        ctx.restore();
      }
    };

    const drawnPairs = new Set<string>();
    const activeSenders = new Set<string>();

    // 1. Live active & recent packet events from StochasticChannelSimulator
    commLinks.forEach((lk) => {
      const p1w = getPos(lk.sender) ?? lk.from;
      const p2w = getPos(lk.receiver) ?? lk.to;
      if (!p1w || !p2w) return;
      drawnPairs.add(`${lk.sender}->${lk.receiver}`);

      const pSender = projectPoint({ x: p1w.x, y: p1w.y, z: zPlane }, cam);
      const pRec = projectPoint({ x: p2w.x, y: p2w.y, z: zPlane }, cam);
      const age = lk.age_steps ?? 0;
      const dropped = Boolean(lk.status && lk.status !== "delivered");

      if (dropped) {
        // Brief minimal diagnostic drop indicator (fades in 1 step, no long messy red web)
        const fade = Math.max(0.2, 0.75 - age * 0.45);
        const mx = pSender.x + (pRec.x - pSender.x) * 0.42;
        const my = pSender.y + (pRec.y - pSender.y) * 0.42;
        ctx.beginPath();
        ctx.setLineDash([3, 3]);
        ctx.moveTo(pSender.x, pSender.y);
        ctx.lineTo(mx, my);
        ctx.strokeStyle = `rgba(217, 119, 6, ${(0.55 * fade).toFixed(2)})`;
        ctx.lineWidth = 1.2;
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.beginPath();
        ctx.moveTo(mx - 3, my - 3);
        ctx.lineTo(mx + 3, my + 3);
        ctx.moveTo(mx + 3, my - 3);
        ctx.lineTo(mx - 3, my + 3);
        ctx.strokeStyle = `rgba(220, 38, 38, ${(0.85 * fade).toFixed(2)})`;
        ctx.lineWidth = 1.4;
        ctx.stroke();
      } else {
        activeSenders.add(lk.sender);
        const fade = Math.max(0.28, 1.0 - age * 0.11);
        const involvesSelected = lk.sender === options.selectedRobotId || lk.receiver === options.selectedRobotId;
        const showLabel = cam.mode === "Follow-Cam" || involvesSelected;
        const sTag = this.formatAmrLabel(lk.sender, 0);
        const rTag = this.formatAmrLabel(lk.receiver, 0);
        const callout = showLabel ? `${sTag}→${rTag} · ${lk.bytes ?? 80}B` : undefined;
        drawDirectedArc(pSender, pRec, fade, callout);
      }
    });

    // 2. Immediate same-step transmission burst animation & sender TX pulse halo
    agents.forEach((sender) => {
      const isSent = sender.communication?.sent ?? false;
      const senderPos = getPos(sender.id);
      if (!senderPos) return;
      const pSender = projectPoint({ x: senderPos.x, y: senderPos.y, z: zPlane }, cam);

      if (isSent || activeSenders.has(sender.id)) {
        const pulse = 9 + (this.animTick * 0.9) % 14;
        ctx.beginPath();
        ctx.ellipse(
          pSender.x,
          pSender.y,
          pulse,
          isTopDown ? pulse : pulse * 0.55,
          0,
          0,
          Math.PI * 2
        );
        ctx.strokeStyle = `rgba(29, 78, 216, ${Math.max(0.18, 0.72 - pulse / 26).toFixed(2)})`;
        ctx.lineWidth = 1.4;
        ctx.stroke();
      }

      if (isSent) {
        const recipients = sender.communication?.recipients || [];
        recipients.forEach((recId) => {
          if (drawnPairs.has(`${sender.id}->${recId}`)) return;
          const recPos = getPos(recId);
          if (!recPos) return;
          const pRec = projectPoint({ x: recPos.x, y: recPos.y, z: zPlane }, cam);
          const involvesSelected = sender.id === options.selectedRobotId || recId === options.selectedRobotId;
          const callout = (cam.mode === "Follow-Cam" || involvesSelected)
            ? `${this.formatAmrLabel(sender.id, 0)}→${this.formatAmrLabel(recId, 0)} · ${sender.communication?.bytes ?? 80}B`
            : undefined;
          drawDirectedArc(pSender, pRec, 1.0, callout);
        });
      }
    });
  }

  /**
   * CAMERA MODE 2: CLEAN 2D CAD ARCHITECTURAL BLUEPRINT (Top-Down Mode)
   * Completely replaces twisted 3D boxes with clean, professional 2D CAD floorplan graphics
   */
  private renderArchitecturalTopDown(
    agents: AgentData[],
    targets: TargetData[],
    obstacles: ObstacleData[],
    commLinks: CommLinkData[],
    options: RenderOptions,
    racks: RackData[] = [],
    aisles: AisleData[] = [],
    bounds: FloorBoundsData = { min_x: 0.04, max_x: 0.96, min_y: 0.04, max_y: 0.96 }
  ) {
    const ctx = this.ctx;
    const w = this.width;
    const h = this.height;
    const cam = this.camera;

    // Blueprint Dark Background
    ctx.fillStyle = "#0c1017";
    ctx.fillRect(0, 0, w, h);

    // Facility Boundary
    const p0 = projectPoint({ x: bounds.min_x, y: bounds.min_y }, cam);
    const p1 = projectPoint({ x: bounds.max_x, y: bounds.min_y }, cam);
    const p2 = projectPoint({ x: bounds.max_x, y: bounds.max_y }, cam);
    const p3 = projectPoint({ x: bounds.min_x, y: bounds.max_y }, cam);

    ctx.beginPath();
    ctx.moveTo(p0.x, p0.y);
    ctx.lineTo(p1.x, p1.y);
    ctx.lineTo(p2.x, p2.y);
    ctx.lineTo(p3.x, p3.y);
    ctx.closePath();
    ctx.fillStyle = "#111622";
    ctx.fill();
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2.0;
    ctx.stroke();

    // 2D AGV Highway Grid Lines (Procedural aisles when supplied)
    if (aisles && aisles.length > 0) {
      ctx.strokeStyle = "rgba(234, 179, 8, 0.70)";
      ctx.lineWidth = 2.2;
      aisles.forEach((a) => {
        const s = projectPoint({ x: a.p1.x, y: a.p1.y }, cam);
        const e = projectPoint({ x: a.p2.x, y: a.p2.y }, cam);
        ctx.beginPath();
        ctx.moveTo(s.x, s.y);
        ctx.lineTo(e.x, e.y);
        ctx.stroke();
      });
    } else {
      const xLanes = [0.18, 0.34, 0.50, 0.66, 0.82];
      const yHighways = [0.18, 0.50, 0.82];

      ctx.strokeStyle = "rgba(234, 179, 8, 0.65)";
      ctx.lineWidth = 2.5;
      yHighways.forEach((y) => {
        const s = projectPoint({ x: 0.12, y }, cam);
        const e = projectPoint({ x: 0.88, y }, cam);
        ctx.beginPath();
        ctx.moveTo(s.x, s.y);
        ctx.lineTo(e.x, e.y);
        ctx.stroke();
      });

      xLanes.forEach((x) => {
        const s = projectPoint({ x, y: 0.14 }, cam);
        const e = projectPoint({ x, y: 0.86 }, cam);
        ctx.beginPath();
        ctx.moveTo(s.x, s.y);
        ctx.lineTo(e.x, e.y);
        ctx.stroke();
      });

      // Circular Turntables
      xLanes.forEach((x) => {
        yHighways.forEach((y) => {
          const p = projectPoint({ x, y }, cam);
          ctx.beginPath();
          ctx.arc(p.x, p.y, 4.0, 0, Math.PI * 2);
          ctx.fillStyle = "#fef08a";
          ctx.fill();
        });
      });
    }

    // 2D Storage Rack Blocks (Procedural when supplied, fallback to default grid)
    if (racks && racks.length > 0) {
      racks.forEach((rk) => {
        const p0 = projectPoint({ x: rk.cx_norm - rk.w_norm * 0.5, y: rk.cy_norm - rk.h_norm * 0.5 }, cam);
        const p1 = projectPoint({ x: rk.cx_norm + rk.w_norm * 0.5, y: rk.cy_norm + rk.h_norm * 0.5 }, cam);
        ctx.fillStyle = "#1e293b";
        ctx.fillRect(p0.x, p0.y, p1.x - p0.x, p1.y - p0.y);
        ctx.strokeStyle = "#ea580c";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(p0.x, p0.y, p1.x - p0.x, p1.y - p0.y);
      });
    } else {
      const rackCols = [0.26, 0.42, 0.58, 0.74];
      rackCols.forEach((x, colIdx) => {
        // North Racks
        const nTop = projectPoint({ x: x - 0.03, y: 0.28 - 0.06 }, cam);
        const nBot = projectPoint({ x: x + 0.03, y: 0.28 + 0.06 }, cam);
        ctx.fillStyle = "#1e293b";
        ctx.fillRect(nTop.x, nTop.y, nBot.x - nTop.x, nBot.y - nTop.y);
        ctx.strokeStyle = "#ea580c";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(nTop.x, nTop.y, nBot.x - nTop.x, nBot.y - nTop.y);

        // South Racks
        const sTop = projectPoint({ x: x - 0.03, y: 0.68 - 0.06 }, cam);
        const sBot = projectPoint({ x: x + 0.03, y: 0.68 + 0.06 }, cam);
        ctx.fillStyle = "#1e293b";
        ctx.fillRect(sTop.x, sTop.y, sBot.x - sTop.x, sBot.y - sTop.y);
        ctx.strokeStyle = "#ea580c";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(sTop.x, sTop.y, sBot.x - sTop.x, sBot.y - sTop.y);

        // Aisle Text
        const aisleP = projectPoint({ x, y: 0.48 }, cam);
        ctx.fillStyle = "#94a3b8";
        ctx.font = "bold 9px 'JetBrains Mono', monospace";
        ctx.textAlign = "center";
        ctx.fillText(`AISLE ${String.fromCharCode(65 + colIdx)}`, aisleP.x, aisleP.y);
      });
    }

    // 2D Station Pads (Pickup, Delivery, Charging) with non-overlapping label placement
    targets.forEach((st, idx) => {
      const sType = st.station_type ?? (idx < 3 ? "pickup" : "delivery");
      const p = projectPoint({ x: st.position.x, y: st.position.y }, cam);
      const half = Math.max(0.015, st.radius ?? 0.018);
      const q0 = projectPoint({ x: st.position.x - half, y: st.position.y - half }, cam);
      const q1 = projectPoint({ x: st.position.x + half, y: st.position.y + half }, cam);
      const color = sType === "charging" ? "#eab308" : sType === "pickup" ? "#38bdf8" : "#10b981";
      ctx.fillStyle = sType === "charging" ? "rgba(234, 179, 8, 0.16)" : sType === "pickup" ? "rgba(56, 189, 248, 0.16)" : "rgba(16, 185, 129, 0.16)";
      ctx.fillRect(q0.x, q0.y, q1.x - q0.x, q1.y - q0.y);
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.2;
      ctx.strokeRect(q0.x, q0.y, q1.x - q0.x, q1.y - q0.y);
      ctx.fillStyle = color;
      ctx.font = "bold 7px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      const labelY = sType === "delivery" ? q1.y + 9 : q0.y - 4;
      ctx.fillText(st.label || sType.toUpperCase(), p.x, labelY);
    });

    // 2D Forklifts & Obstacles (world-radius proportional)
    obstacles.forEach((obs) => {
      const obsPos = this.smoothObstacles[String(obs.id)] || obs.position;
      const p = projectPoint({ x: obsPos.x, y: obsPos.y }, cam);
      const rWorld = Math.max(0.010, obs.radius ?? (obs.type === "forklift" ? 0.016 : 0.013));
      const pxRad = Math.max(5, Math.abs(projectPoint({ x: obsPos.x + rWorld, y: obsPos.y }, cam).x - p.x));
      ctx.beginPath();
      ctx.arc(p.x, p.y, pxRad, 0, Math.PI * 2);
      ctx.fillStyle = obs.type === "forklift" ? "#eab308" : "#f97316";
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.5;
      ctx.stroke();
      if (obs.type === "forklift") {
        ctx.fillStyle = "#fde047";
        ctx.font = "bold 8px 'JetBrains Mono', monospace";
        ctx.textAlign = "center";
        ctx.fillText(obs.name || "FL", p.x, p.y - pxRad - 4);
      }
    });

    // 2D Planned Corridor Routes (true rack-free backend A* waypoints, clean hierarchy)
    agents.forEach((ag, idx) => {
      const pos = this.smoothPositions[ag.id] || ag.position;
      const waypoints = this.getAgentPath(ag, pos, targets, aisles);
      if (waypoints.length < 2) return;
      const isSelected = ag.id === options.selectedRobotId;
      const theme = AGENT_THEMES[idx % AGENT_THEMES.length];
      const pts = waypoints.map((wp) => projectPoint({ x: wp.x, y: wp.y }, cam));

      ctx.save();
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      if (isSelected) {
        ctx.beginPath();
        ctx.moveTo(pts[0].x, pts[0].y);
        for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x, pts[i].y);
        ctx.strokeStyle = "rgba(52, 211, 153, 0.25)";
        ctx.lineWidth = 6.0;
        ctx.stroke();

        ctx.beginPath();
        ctx.moveTo(pts[0].x, pts[0].y);
        for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x, pts[i].y);
        ctx.strokeStyle = "#34d399";
        ctx.lineWidth = 2.2;
        ctx.stroke();

        for (let i = 1; i < pts.length; i++) {
          const isGoal = i === pts.length - 1;
          ctx.beginPath();
          ctx.arc(pts[i].x, pts[i].y, isGoal ? 4.2 : 2.0, 0, Math.PI * 2);
          ctx.fillStyle = isGoal ? "#34d399" : "#ffffff";
          ctx.fill();
        }
      } else {
        ctx.beginPath();
        ctx.moveTo(pts[0].x, pts[0].y);
        for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x, pts[i].y);
        ctx.strokeStyle = theme.glow;
        ctx.lineWidth = 1.1;
        ctx.setLineDash([3, 4]);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      ctx.restore();
    });

    // 2D LiDAR Rays & RF Communication Links
    if (options.showRays) {
      this.renderLidarRays(cam, agents, options, true);
    }
    if (options.showRF) {
      this.renderCommunicationLinks(cam, agents, commLinks, options, true);
    }

    // 2D AMRs (world-radius proportional)
    agents.forEach((ag, idx) => {
      const pos = this.smoothPositions[ag.id] || ag.position;
      const p = projectPoint({ x: pos.x, y: pos.y }, cam);
      const theme = AGENT_THEMES[idx % AGENT_THEMES.length];
      const isSelected = ag.id === options.selectedRobotId;
      const rWorld = Math.max(0.010, ag.radius ?? 0.014);
      const pxRad = Math.max(5, Math.abs(projectPoint({ x: pos.x + rWorld, y: pos.y }, cam).x - p.x));

      ctx.beginPath();
      ctx.arc(p.x, p.y, isSelected ? pxRad + 1.5 : pxRad, 0, Math.PI * 2);
      ctx.fillStyle = "#ffffff";
      ctx.fill();
      ctx.strokeStyle = theme.primary;
      ctx.lineWidth = isSelected ? 2.8 : 2.0;
      ctx.stroke();

      // Heading pointer needle
      const heading = (pos as any).heading ?? 0;
      ctx.beginPath();
      ctx.moveTo(p.x, p.y);
      ctx.lineTo(p.x + Math.cos(heading) * (pxRad + 5), p.y + Math.sin(heading) * (pxRad + 5));
      ctx.strokeStyle = "#10b981";
      ctx.lineWidth = 2.0;
      ctx.stroke();

      ctx.fillStyle = "#ffffff";
      ctx.font = "bold 8px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      ctx.fillText(this.formatAmrLabel(ag.id, idx), p.x, p.y - pxRad - 5);
    });

    // Bottom-Right Badge in CAD Mode (unobstructed by top-left switcher)
    const bannerX = Math.max(16, w - 256);
    const bannerY = Math.max(16, h - 44);
    ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
    ctx.fillRect(bannerX, bannerY, 240, 28);
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 1;
    ctx.strokeRect(bannerX, bannerY, 240, 28);

    ctx.fillStyle = "#38bdf8";
    ctx.font = "bold 10px 'JetBrains Mono', monospace";
    ctx.textAlign = "left";
    ctx.fillText("2D CAD FLOORPLAN VIEW", bannerX + 12, bannerY + 18);
  }

  /**
   * Industry-style Follow-Cam Telemetry Strip & Facility Radar Minimap
   */
  private renderFollowCamHud(
    agents: AgentData[],
    targets: TargetData[],
    racks: RackData[],
    commLinks: CommLinkData[],
    options: RenderOptions
  ) {
    const ctx = this.ctx;
    const w = this.width;
    const h = this.height;

    const ego = agents.find((a) => a.id === options.selectedRobotId) || agents[0];
    if (!ego) return;

    const egoPos = this.smoothPositions[ego.id] || {
      x: ego.position.x,
      y: ego.position.y,
      heading: ego.heading ?? 0,
      speed: ego.speed ?? 0,
    };
    const egoIdx = Math.max(0, agents.findIndex((a) => a.id === ego.id));
    const robotLabel = this.formatAmrLabel(ego.id, egoIdx);
    const destTarget = this.resolveAgentTarget(ego, targets);

    // Active / recent RF communication summary for this unit
    const activeEgoLink = commLinks.find(
      (lk) => lk.status === "delivered" && (lk.sender === ego.id || lk.receiver === ego.id)
    );
    const rfSummary = ego.communication?.sent && ego.communication.recipients?.length
      ? `TX→${this.formatAmrLabel(ego.communication.recipients[0], 0)} (${ego.communication.bytes}B)`
      : activeEgoLink
      ? `${activeEgoLink.sender === ego.id ? "TX→" : "RX←"}${this.formatAmrLabel(
          activeEgoLink.sender === ego.id ? activeEgoLink.receiver : activeEgoLink.sender,
          0
        )} (${activeEgoLink.bytes}B)`
      : "RF Idle (Cached)";

    // 1. Crisp Ink Light Telemetry Bar (Bottom-Center)
    const goalDist = destTarget
      ? Math.hypot(destTarget.position.x - egoPos.x, destTarget.position.y - egoPos.y).toFixed(2)
      : "--";
    const goalName = destTarget?.label || "--";
    const phase = ego.mission?.phase || "ACTIVE";
    const hudText = `${robotLabel}  ·  ${egoPos.speed.toFixed(3)} u/step  ·  ${phase}  ·  Goal: ${goalName} (${goalDist}u)  ·  ${rfSummary}`;

    ctx.font = "500 11px 'JetBrains Mono', monospace";
    const pillW = Math.min(w - 340, Math.max(360, ctx.measureText(hudText).width + 36));
    const pillX = w * 0.5 - pillW * 0.5;
    const pillY = h - 40;

    ctx.fillStyle = "rgba(255, 255, 255, 0.96)";
    safeRoundRect(ctx, pillX, pillY, pillW, 26, 8);
    ctx.fill();
    ctx.strokeStyle = "rgba(17, 24, 39, 0.12)";
    ctx.lineWidth = 1;
    ctx.stroke();

    // Cobalt status dot inside HUD pill
    ctx.beginPath();
    ctx.arc(pillX + 14, pillY + 13, 3.2, 0, Math.PI * 2);
    ctx.fillStyle = "#1d4ed8";
    ctx.fill();

    ctx.fillStyle = "#111827";
    ctx.textAlign = "left";
    ctx.fillText(hudText, pillX + 24, pillY + 16.5);

    // 2. Facility Overview Minimap (Bottom-Right)
    const mmW = 148;
    const mmH = 102;
    const mmX = w - mmW - 16;
    const mmY = h - mmH - 16;

    ctx.fillStyle = "rgba(255, 255, 255, 0.96)";
    safeRoundRect(ctx, mmX, mmY, mmW, mmH, 8);
    ctx.fill();
    ctx.strokeStyle = "rgba(17, 24, 39, 0.12)";
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = "#4b5565";
    ctx.font = "600 9px 'IBM Plex Sans', sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(`Facility radar · ${robotLabel}`, mmX + 9, mmY + 14);

    const padX = mmX + 9;
    const padY = mmY + 20;
    const mapW = mmW - 18;
    const mapH = mmH - 28;
    ctx.fillStyle = "#f5f7fa";
    ctx.fillRect(padX, padY, mapW, mapH);
    ctx.strokeStyle = "rgba(17, 24, 39, 0.08)";
    ctx.strokeRect(padX, padY, mapW, mapH);

    const toMm = (px: number, py: number) => ({
      x: padX + Math.max(0, Math.min(1, px)) * mapW,
      y: padY + Math.max(0, Math.min(1, py)) * mapH,
    });

    racks.forEach((rk) => {
      const tl = toMm(rk.cx_norm - rk.w_norm * 0.5, rk.cy_norm - rk.h_norm * 0.5);
      const br = toMm(rk.cx_norm + rk.w_norm * 0.5, rk.cy_norm + rk.h_norm * 0.5);
      ctx.fillStyle = "#cbd5e1";
      ctx.fillRect(tl.x, tl.y, Math.max(2, br.x - tl.x), Math.max(2, br.y - tl.y));
    });

    if (destTarget) {
      const gPt = toMm(destTarget.position.x, destTarget.position.y);
      ctx.beginPath();
      ctx.arc(gPt.x, gPt.y, 3.2, 0, Math.PI * 2);
      ctx.fillStyle = "#16a34a";
      ctx.fill();
    }

    agents.forEach((a, idx) => {
      const ap = this.smoothPositions[a.id] || a.position;
      const mPt = toMm(ap.x, ap.y);
      ctx.beginPath();
      ctx.arc(mPt.x, mPt.y, a.id === ego.id ? 3.8 : 2.3, 0, Math.PI * 2);
      ctx.fillStyle = a.id === ego.id ? "#1d4ed8" : AGENT_THEMES[idx % AGENT_THEMES.length].primary;
      ctx.fill();
    });

    const egoMm = toMm(egoPos.x, egoPos.y);
    ctx.beginPath();
    ctx.moveTo(egoMm.x, egoMm.y);
    ctx.lineTo(egoMm.x + Math.cos(egoPos.heading) * 10, egoMm.y + Math.sin(egoPos.heading) * 10);
    ctx.strokeStyle = "#1d4ed8";
    ctx.lineWidth = 1.6;
    ctx.stroke();
  }

  /**
   * Handles user click on canvas to select an AMR
   */
  public handleCanvasClick(
    clientX: number,
    clientY: number,
    agents: AgentData[],
    onSelectRobot: (id: string) => void,
    _onSetCameraMode?: (mode: CameraMode) => void
  ) {
    const rect = this.canvas.getBoundingClientRect();
    const x = clientX - rect.left;
    const y = clientY - rect.top;

    for (const ag of agents) {
      const pos = this.smoothPositions[ag.id] || { x: ag.position.x, y: ag.position.y };
      const p = projectPoint({ x: pos.x, y: pos.y, z: 0 }, this.camera);
      const dist = Math.hypot(x - p.x, y - p.y);
      if (dist < 32) {
        onSelectRobot(ag.id);
        break;
      }
    }
  }
}
