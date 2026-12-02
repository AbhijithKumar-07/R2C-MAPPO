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
import { AgentData, TargetData, ObstacleData, CommLinkData } from "@/types";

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
  if (typeof (ctx as any).roundRect === "function") {
    try {
      (ctx as any).roundRect(x, y, w, h, r);
      return;
    } catch {}
  }
  ctx.beginPath();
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

    if (this.camera.mode === "Agent-POV") {
      this.camera.originX = width / 2;
      this.camera.originY = height * 0.50;
      this.camera.scale = Math.min(width, height) * 0.50;
    } else if (this.camera.mode === "Isometric") {
      this.camera.originX = width / 2;
      this.camera.originY = height * 0.49;
      this.camera.scale = Math.min(width * 0.23, height * 0.40);
    } else if (this.camera.mode === "Perspective") {
      this.camera.originX = width / 2;
      this.camera.originY = height * 0.52;
      this.camera.scale = Math.min(width * 0.26, height * 0.44);
    } else {
      // Top-Down CAD mode
      this.camera.originX = width / 2;
      this.camera.originY = height * 0.50;
      this.camera.scale = Math.min(width * 0.38, height * 0.52);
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
    options: RenderOptions
  ) {
    const ctx = this.ctx;
    const w = this.width;
    const h = this.height;
    const cam = this.camera;
    this.animTick++;

    // ─────────────────────────────────────────────────────────────
    // ENSURE DEMONSTRATION DATA IS ALWAYS ACTIVE & ROBUST (Never Blank)
    // ─────────────────────────────────────────────────────────────
    let activeAgents = agents && agents.length > 0 ? agents : [
      {
        id: "agent_0",
        position: {
          x: 0.42 + Math.sin(this.animTick * 0.018) * 0.14,
          y: 0.42,
        },
        heading: Math.cos(this.animTick * 0.018) >= 0 ? 0 : Math.PI,
        speed: 1.2,
        assigned_target: 0,
        cargo_loaded: Math.floor(this.animTick / 130) % 2 === 1,
        battery: 88,
        radius: 0.024,
        communication: { sent: this.animTick % 60 < 20, bytes: 16, recipients: ["agent_1"] },
      },
      {
        id: "agent_1",
        position: {
          x: 0.62,
          y: 0.42 + Math.sin(this.animTick * 0.018 + 1.5) * 0.14,
        },
        heading: Math.cos(this.animTick * 0.018 + 1.5) >= 0 ? Math.PI / 2 : -Math.PI / 2,
        speed: 1.1,
        assigned_target: 3,
        cargo_loaded: Math.floor(this.animTick / 150) % 2 === 1,
        battery: 79,
        radius: 0.024,
        communication: { sent: this.animTick % 80 < 25, bytes: 16, recipients: ["agent_0"] },
      },
      {
        id: "agent_2",
        position: {
          x: 0.42 + Math.cos(this.animTick * 0.018) * 0.14,
          y: 0.62,
        },
        heading: -Math.sin(this.animTick * 0.018) >= 0 ? 0 : Math.PI,
        speed: 1.0,
        assigned_target: 2,
        cargo_loaded: Math.floor(this.animTick / 110) % 2 === 1,
        battery: 92,
        radius: 0.024,
        communication: { sent: false, bytes: 0, recipients: [] },
      },
      {
        id: "agent_3",
        position: {
          x: 0.62,
          y: 0.62 + Math.cos(this.animTick * 0.018 + 1.5) * 0.14,
        },
        heading: -Math.sin(this.animTick * 0.018 + 1.5) >= 0 ? Math.PI / 2 : -Math.PI / 2,
        speed: 1.3,
        assigned_target: 4,
        cargo_loaded: Math.floor(this.animTick / 170) % 2 === 1,
        battery: 84,
        radius: 0.024,
        communication: { sent: this.animTick % 90 < 20, bytes: 16, recipients: ["agent_2"] },
      },
    ] as AgentData[];

    let activeTargets = targets && targets.length > 0 ? targets : [
      { id: "target_0", position: { x: 0.22, y: 0.22 }, radius: 0.03, is_covered: false, required_agents: 1, occupying_agents: [] },
      { id: "target_1", position: { x: 0.82, y: 0.22 }, radius: 0.03, is_covered: false, required_agents: 1, occupying_agents: [] },
      { id: "target_2", position: { x: 0.22, y: 0.82 }, radius: 0.03, is_covered: false, required_agents: 1, occupying_agents: [] },
      { id: "target_3", position: { x: 0.82, y: 0.82 }, radius: 0.03, is_covered: false, required_agents: 1, occupying_agents: [] },
      { id: "target_4", position: { x: 0.82, y: 0.52 }, radius: 0.03, is_covered: false, required_agents: 1, occupying_agents: [] },
      { id: "target_5", position: { x: 0.52, y: 0.82 }, radius: 0.03, is_covered: false, required_agents: 1, occupying_agents: [] },
    ] as unknown as TargetData[];

    let rawObstacles = obstacles && obstacles.length > 0 ? obstacles : [
      {
        id: "forklift_01",
        position: {
          x: 0.28 + 0.44 * (((this.animTick % 260) / 260) <= 0.5 ? ((this.animTick % 260) / 260) * 2 : (1 - (this.animTick % 260) / 260) * 2),
          y: 0.52,
        },
        radius: 0.045,
        type: "forklift",
        name: "FL-01",
        is_dynamic: true,
      },
      {
        id: "pallet_stack_01",
        position: { x: 0.74, y: 0.38 }, // Clear of all delivery and pickup bays
        radius: 0.04,
        type: "pallet_stack",
        name: "PALLET STAGE 01",
        is_dynamic: false,
      },
      {
        id: "hazard_cone_01",
        position: { x: 0.52, y: 0.26 },
        radius: 0.025,
        type: "hazard_cone",
        name: "SAFETY CONE",
        is_dynamic: false,
      },
      {
        id: "dropped_box_01",
        position: { x: 0.32, y: 0.42 },
        radius: 0.025,
        type: "dropped_box",
        name: "DROPPED CARGO 01",
        is_dynamic: false,
      },
      {
        id: "dropped_box_02",
        position: { x: 0.72, y: 0.62 },
        radius: 0.025,
        type: "dropped_box",
        name: "DROPPED CARGO 02",
        is_dynamic: false,
      },
    ] as unknown as ObstacleData[];

    // Ensure no obstacle ever sits right in front of Delivery 5 (x: 0.52, y: 0.82)
    let activeObstacles = rawObstacles.map((obs) => {
      if (Math.hypot(obs.position.x - 0.52, obs.position.y - 0.82) < 0.10) {
        return {
          ...obs,
          position: { x: 0.52, y: 0.66 }, // Reposition to open transit corridor
        };
      }
      return obs;
    });

    // Smooth position interpolation for fluid 60 FPS motion
    activeAgents.forEach((ag) => {
      if (!this.smoothPositions[ag.id]) {
        this.smoothPositions[ag.id] = {
          x: ag.position.x,
          y: ag.position.y,
          heading: ag.heading ?? 0,
          speed: ag.speed ?? 0,
        };
      } else {
        const cur = this.smoothPositions[ag.id];
        cur.x += (ag.position.x - cur.x) * 0.28;
        cur.y += (ag.position.y - cur.y) * 0.28;
        cur.heading = ag.heading ?? cur.heading;
        cur.speed = ag.speed ?? cur.speed;
      }
    });

    // High-DPI context scaling: guarantees pixel-perfect clarity
    ctx.save();
    ctx.scale(this.dpr, this.dpr);

    // ─────────────────────────────────────────────────────────────
    // CAMERA MODE 1: TRUE NVIDIA ISAAC SIM 3RD-PERSON CHASE CAMERA (Image 2)
    // ─────────────────────────────────────────────────────────────
    if (cam.mode === "Agent-POV") {
      this.renderTrueAgentFrontCameraView(activeAgents, activeTargets, activeObstacles, options);
      ctx.restore();
      return;
    }

    // ─────────────────────────────────────────────────────────────
    // CAMERA MODE 2: CLEAN 2D CAD ARCHITECTURAL BLUEPRINT (Top-Down)
    // ─────────────────────────────────────────────────────────────
    if (cam.mode === "Top-Down") {
      this.renderArchitecturalTopDown(activeAgents, activeTargets, activeObstacles, commLinks, options);
      ctx.restore();
      return;
    }

    // ─────────────────────────────────────────────────────────────
    // CAMERA MODE 3 & 4: 2.5D ISOMETRIC FACILITY DIGITAL TWIN (Reference Image Recreated)
    // ─────────────────────────────────────────────────────────────
    // Crisp Industrial Architectural Studio Background (Exact Reference Image Style)
    const bgGrad = ctx.createLinearGradient(0, 0, w, h);
    bgGrad.addColorStop(0, "#eef2f6");
    bgGrad.addColorStop(0.50, "#e2e8f0");
    bgGrad.addColorStop(1, "#cbd5e1");
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, w, h);

    // 1. Enclosed Warehouse Floor & Solid Tall Perimeter Walls
    this.renderIsometricFloorAndWalls(options);

    // 2. Road Highway Guidance Network & Circular Road Discs (Image 2 Dark Road)
    if (options.showWaypoints && options.visibilityState.agv_lanes !== false) {
      this.renderGuidanceHighways(cam);
    }

    // 3. Dense Multi-Tier Industrial Storage Racks (Both Perimeter & Center Picking Aisles)
    if (options.visibilityState.racks_all !== false) {
      this.renderMultiAisleStorageRacks(cam, options);
    }

    // 4. High-Speed Inductive Fast-Charging Bay Aligned with West Highway
    this.renderChargingStation(cam);

    // 5. Outbound Conveyors, Motorized Parcel Beds & Barcode Scanners
    if (options.visibilityState.targets_all !== false) {
      this.renderLogisticsBaysAndConveyors(cam, activeTargets);
    }

    // 6. Realistic Corridor Navigation Routes with Floor Lighting & Proportional AMRs (Image 2)
    this.renderRobotsAndRoutes(cam, activeAgents, activeTargets, options);

    // 7. Dynamic Obstacles: 3D Counterbalance Forklifts & Warehouse Staff
    this.renderObstacles(cam, activeObstacles);

    // 8. Cybernetic Comm-MAPPO Laser Links & Exchange Signals
    if (options.showRF) {
      this.renderCommunicationLinks(cam, activeAgents, commLinks, options);
    }

    ctx.restore();
  }

  /**
   * Renders the authentic warehouse with clean industrial walls & polished grey concrete floor (Reference Image Recreated)
   */
  private renderIsometricFloorAndWalls(options: RenderOptions) {
    const ctx = this.ctx;
    const cam = this.camera;

    // Floor 4 corner vertices in [0..1] normalized coordinate space
    const pTop = projectPoint({ x: 0.05, y: 0.05, z: 0 }, cam);
    const pRight = projectPoint({ x: 0.95, y: 0.05, z: 0 }, cam);
    const pBottom = projectPoint({ x: 0.95, y: 0.95, z: 0 }, cam);
    const pLeft = projectPoint({ x: 0.05, y: 0.95, z: 0 }, cam);

    // Outer Foundation Deep Drop Shadow
    ctx.beginPath();
    ctx.moveTo(pTop.x, pTop.y + 16);
    ctx.lineTo(pRight.x + 10, pRight.y + 16);
    ctx.lineTo(pBottom.x, pBottom.y + 22);
    ctx.lineTo(pLeft.x - 10, pLeft.y + 16);
    ctx.closePath();
    ctx.fillStyle = "rgba(15, 23, 42, 0.28)";
    ctx.fill();

    // Neutral Grey Concrete Floor Slab (Exact Reference Image Style)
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
        const a1 = projectPoint({ x: 0.05 + t * 0.90, y: 0.05, z: 0 }, cam);
        const a2 = projectPoint({ x: 0.05 + t * 0.90, y: 0.95, z: 0 }, cam);
        ctx.beginPath();
        ctx.moveTo(a1.x, a1.y);
        ctx.lineTo(a2.x, a2.y);
        ctx.stroke();

        const b1 = projectPoint({ x: 0.05, y: 0.05 + t * 0.90, z: 0 }, cam);
        const b2 = projectPoint({ x: 0.95, y: 0.05 + t * 0.90, z: 0 }, cam);
        ctx.beginPath();
        ctx.moveTo(b1.x, b1.y);
        ctx.lineTo(b2.x, b2.y);
        ctx.stroke();
      }
    }

    // ─────────────────────────────────────────────────────────────
    // SOLID INDUSTRIAL WAREHOUSE WALLS (Clean Concrete Panels)
    // ─────────────────────────────────────────────────────────────
    const wallHeight = 0.22; // Proportional industrial wall height

    // 1. Back-Left North-West Wall (from pTop to pLeft)
    const pTopTop = projectPoint({ x: 0.05, y: 0.05, z: wallHeight }, cam);
    const pLeftTop = projectPoint({ x: 0.05, y: 0.95, z: wallHeight }, cam);

    ctx.beginPath();
    ctx.moveTo(pTop.x, pTop.y);
    ctx.lineTo(pTopTop.x, pTopTop.y);
    ctx.lineTo(pLeftTop.x, pLeftTop.y);
    ctx.lineTo(pLeft.x, pLeft.y);
    ctx.closePath();
    ctx.fillStyle = "#8a96a7"; // Shaded industrial concrete wall face
    ctx.fill();
    ctx.strokeStyle = "#64748b";
    ctx.lineWidth = 1.2;
    ctx.stroke();

    // Wall Panel Expansion Seams (Left Wall)
    for (let i = 1; i < 7; i++) {
      const t = i / 7;
      const wBase = projectPoint({ x: 0.05, y: 0.05 + t * 0.90, z: 0 }, cam);
      const wTop = projectPoint({ x: 0.05, y: 0.05 + t * 0.90, z: wallHeight }, cam);
      ctx.beginPath();
      ctx.moveTo(wBase.x, wBase.y);
      ctx.lineTo(wTop.x, wTop.y);
      ctx.strokeStyle = "rgba(255, 255, 255, 0.20)";
      ctx.lineWidth = 1;
      ctx.stroke();
    }

    // Top Coping Cap (Left Wall)
    const pTopCap0 = projectPoint({ x: 0.045, y: 0.045, z: wallHeight + 0.010 }, cam);
    const pLeftCap0 = projectPoint({ x: 0.045, y: 0.955, z: wallHeight + 0.010 }, cam);
    ctx.beginPath();
    ctx.moveTo(pTopTop.x, pTopTop.y);
    ctx.lineTo(pTopCap0.x, pTopCap0.y);
    ctx.lineTo(pLeftCap0.x, pLeftCap0.y);
    ctx.lineTo(pLeftTop.x, pLeftTop.y);
    ctx.closePath();
    ctx.fillStyle = "#e2e8f0";
    ctx.fill();

    // Safety Baseboard (Left Wall)
    const pTopKick = projectPoint({ x: 0.05, y: 0.05, z: 0.012 }, cam);
    const pLeftKick = projectPoint({ x: 0.05, y: 0.95, z: 0.012 }, cam);
    ctx.beginPath();
    ctx.moveTo(pTop.x, pTop.y);
    ctx.lineTo(pTopKick.x, pTopKick.y);
    ctx.lineTo(pLeftKick.x, pLeftKick.y);
    ctx.lineTo(pLeft.x, pLeft.y);
    ctx.closePath();
    ctx.fillStyle = "#475569";
    ctx.fill();

    // 2. Back-Right North-East Wall (from pTop to pRight - Illuminated Side)
    const pRightTop = projectPoint({ x: 0.95, y: 0.05, z: wallHeight }, cam);
    ctx.beginPath();
    ctx.moveTo(pTop.x, pTop.y);
    ctx.lineTo(pTopTop.x, pTopTop.y);
    ctx.lineTo(pRightTop.x, pRightTop.y);
    ctx.lineTo(pRight.x, pRight.y);
    ctx.closePath();
    ctx.fillStyle = "#b8c4d2"; // Illuminated concrete wall face
    ctx.fill();
    ctx.strokeStyle = "#78889b";
    ctx.lineWidth = 1.2;
    ctx.stroke();

    // Top Coping Cap (Right Wall)
    const pRightCap0 = projectPoint({ x: 0.955, y: 0.045, z: wallHeight + 0.010 }, cam);
    ctx.beginPath();
    ctx.moveTo(pTopTop.x, pTopTop.y);
    ctx.lineTo(pTopCap0.x, pTopCap0.y);
    ctx.lineTo(pRightCap0.x, pRightCap0.y);
    ctx.lineTo(pRightTop.x, pRightTop.y);
    ctx.closePath();
    ctx.fillStyle = "#f1f5f9";
    ctx.fill();

    // Safety Baseboard (Right Wall)
    const pRightKick = projectPoint({ x: 0.95, y: 0.05, z: 0.012 }, cam);
    ctx.beginPath();
    ctx.moveTo(pTop.x, pTop.y);
    ctx.lineTo(pTopKick.x, pTopKick.y);
    ctx.lineTo(pRightKick.x, pRightKick.y);
    ctx.lineTo(pRight.x, pRight.y);
    ctx.closePath();
    ctx.fillStyle = "#475569";
    ctx.fill();

    // ─────────────────────────────────────────────────────────────
    // BRIGHT YELLOW SAFETY PORTAL DOORWAY ON EAST WALL (Exact Reference Image Recreated)
    // ─────────────────────────────────────────────────────────────
    const doorX1 = 0.74;
    const doorX2 = 0.86;
    const doorH = 0.16;

    const pd0 = projectPoint({ x: doorX1, y: 0.05, z: 0 }, cam);
    const pd1 = projectPoint({ x: doorX2, y: 0.05, z: 0 }, cam);
    const pd2 = projectPoint({ x: doorX2, y: 0.05, z: doorH }, cam);
    const pd3 = projectPoint({ x: doorX1, y: 0.05, z: doorH }, cam);

    // Doorway opening void (Illuminated exterior staging)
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

    // Safety Yellow Door Arch Steel Frame & Post (Reference Image Portal)
    const postW = 0.014;
    // Left Vertical Yellow Safety Post
    drawIsoBox(
      ctx,
      { x: doorX1 - 0.008, y: 0.05, z: 0 },
      { width: postW, length: postW, height: doorH + 0.02 },
      { top: "#facc15", left: "#ca8a04", right: "#eab308", stroke: "#854d0e" },
      cam
    );

    // Top Horizontal Yellow Lintel Bar
    drawIsoBox(
      ctx,
      { x: (doorX1 + doorX2) / 2, y: 0.05, z: doorH },
      { width: doorX2 - doorX1 + 0.02, length: postW, height: 0.014 },
      { top: "#facc15", left: "#ca8a04", right: "#eab308", stroke: "#854d0e" },
      cam
    );

    // Right Boundary Post
    drawIsoBox(
      ctx,
      { x: doorX2 + 0.008, y: 0.05, z: 0 },
      { width: postW, length: postW, height: doorH + 0.02 },
      { top: "#facc15", left: "#ca8a04", right: "#eab308", stroke: "#854d0e" },
      cam
    );

    // Yellow Floor Staging Brackets at Portal Entrance
    const pt0 = projectPoint({ x: doorX1 - 0.02, y: 0.06, z: 0 }, cam);
    const pt1 = projectPoint({ x: doorX2 + 0.02, y: 0.06, z: 0 }, cam);
    const pt2 = projectPoint({ x: doorX2 + 0.02, y: 0.12, z: 0 }, cam);
    const pt3 = projectPoint({ x: doorX1 - 0.02, y: 0.12, z: 0 }, cam);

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
  private renderGuidanceHighways(cam: CameraConfig) {
    const ctx = this.ctx;

    // 4 Longitudinal and 4 Transversal highway corridors forming square grid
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
   * Renders Demonstrative Pickup & Drop Stations with Staged Goods & Roller Conveyors
   */
  private renderLogisticsBaysAndConveyors(cam: CameraConfig, targets: TargetData[]) {
    const ctx = this.ctx;

    targets.forEach((target, idx) => {
      const isPickup = idx < 3;
      const p = projectPoint({ x: target.position.x, y: target.position.y }, cam);

      const halfSize = 0.032;
      const b0 = projectPoint({ x: target.position.x - halfSize, y: target.position.y - halfSize, z: 0 }, cam);
      const b1 = projectPoint({ x: target.position.x + halfSize, y: target.position.y - halfSize, z: 0 }, cam);
      const b2 = projectPoint({ x: target.position.x + halfSize, y: target.position.y + halfSize, z: 0 }, cam);
      const b3 = projectPoint({ x: target.position.x - halfSize, y: target.position.y + halfSize, z: 0 }, cam);

      // Floor Zone Outline (Distinct Pleasant Light-Themed Boundaries)
      ctx.beginPath();
      ctx.moveTo(b0.x, b0.y);
      ctx.lineTo(b1.x, b1.y);
      ctx.lineTo(b2.x, b2.y);
      ctx.lineTo(b3.x, b3.y);
      ctx.closePath();
      ctx.fillStyle = isPickup ? "rgba(14, 165, 233, 0.07)" : "rgba(16, 185, 129, 0.07)";
      ctx.fill();
      ctx.strokeStyle = isPickup ? "#0284c7" : "#10b981";
      ctx.lineWidth = 1.2;
      ctx.stroke();

      if (isPickup) {
        // Distinct Inbound Pickup Station: Real Pine Pallet with Warm Cardboard Box
        drawIsoBox(
          ctx,
          { x: target.position.x, y: target.position.y, z: 0 },
          { width: 0.030, length: 0.030, height: 0.005 },
          { top: "#d4a373", left: "#a97142", right: "#bc8a5f", stroke: "#8b5a2b" },
          cam
        );
        // Staged Cargo Box (Pure warm brown cardboard, never dark)
        drawIsoBox(
          ctx,
          { x: target.position.x, y: target.position.y, z: 0.005 },
          { width: 0.022, length: 0.022, height: 0.016 },
          { top: "#e2a567", left: "#b87c42", right: "#c88b48", stroke: "#8d5924" },
          cam
        );

        // White shipping label on box side
        const pLabel = projectPoint({ x: target.position.x, y: target.position.y + 0.011, z: 0.012 }, cam);
        ctx.fillStyle = "rgba(255, 255, 255, 0.90)";
        ctx.fillRect(pLabel.x - 3, pLabel.y - 1.5, 6, 3);
      } else {
        // Distinct Outbound Delivery Dock: Motorized Stainless Roller Conveyor Bed
        drawIsoBox(
          ctx,
          { x: target.position.x, y: target.position.y + 0.024, z: 0 },
          { width: 0.034, length: 0.048, height: 0.016 },
          { top: "#f1f5f9", left: "#94a3b8", right: "#cbd5e1", stroke: "#10b981" },
          cam
        );

        // Motorized Stainless Steel Rollers Across Conveyor Bed
        for (let r = 0; r < 4; r++) {
          const rOffset = -0.016 + r * 0.011;
          const pR1 = projectPoint({ x: target.position.x - 0.013, y: target.position.y + 0.024 + rOffset, z: 0.0165 }, cam);
          const pR2 = projectPoint({ x: target.position.x + 0.013, y: target.position.y + 0.024 + rOffset, z: 0.0165 }, cam);
          ctx.beginPath();
          ctx.moveTo(pR1.x, pR1.y);
          ctx.lineTo(pR2.x, pR2.y);
          ctx.strokeStyle = "#64748b";
          ctx.lineWidth = 1.0;
          ctx.stroke();
        }

        // Delivered parcel displayed ONLY when agent has completed delivery (No continuous looping!)
        const isDelivered = target.is_covered || (target.occupying_agents && target.occupying_agents.length > 0);
        if (isDelivered) {
          drawIsoBox(
            ctx,
            { x: target.position.x, y: target.position.y + 0.026, z: 0.017 },
            { width: 0.018, length: 0.018, height: 0.015 },
            { top: "#e2a567", left: "#b87c42", right: "#c88b48", stroke: "#8d5924" },
            cam
          );
        }
      }

      // Clean Light-Themed Station Floating Pill Badge (No Emojis, Elevated with Mounting Pin)
      const bayName = isPickup ? `PICKUP 0${idx + 1}` : `DOCK 0${idx - 2}`;
      ctx.font = "bold 7px 'JetBrains Mono', monospace";
      const textMetrics = ctx.measureText(bayName);
      const badgeW = textMetrics.width + 12;
      const badgeH = 13;

      // Project apex of the station (above pallet or conveyor)
      const stationApexZ = isPickup ? 0.026 : 0.034;
      const stationCenterY = isPickup ? target.position.y : target.position.y + 0.024;
      const pStationApex = projectPoint(
        { x: target.position.x, y: stationCenterY, z: stationApexZ },
        cam
      );
      const badgeY = pStationApex.y - 16;

      // Clean vertical mounting stem linking station to floating badge
      ctx.beginPath();
      ctx.moveTo(pStationApex.x, pStationApex.y);
      ctx.lineTo(pStationApex.x, badgeY + badgeH);
      ctx.strokeStyle = isPickup ? "rgba(2, 132, 199, 0.40)" : "rgba(16, 185, 129, 0.40)";
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.fillStyle = "#ffffff";
      safeRoundRect(ctx, pStationApex.x - badgeW / 2, badgeY, badgeW, badgeH, 3);
      ctx.fill();
      ctx.strokeStyle = isPickup ? "#0284c7" : "#10b981";
      ctx.lineWidth = 0.9;
      ctx.stroke();

      ctx.fillStyle = isPickup ? "#0369a1" : "#047857";
      ctx.textAlign = "center";
      ctx.fillText(bayName, pStationApex.x, badgeY + 9.5);
    });
  }

  /**
   * Computes an orthogonal multi-segment AGV corridor highway route
   */
  private computeCorridorWaypoints(
    pStart: { x: number; y: number },
    pGoal: { x: number; y: number }
  ): Array<{ x: number; y: number }> {
    const dx = pGoal.x - pStart.x;
    const dy = pGoal.y - pStart.y;
    if (Math.abs(dx) < 0.06 || Math.hypot(dx, dy) < 0.12) {
      return [pStart, pGoal];
    }

    const crossways = [0.22, 0.42, 0.62, 0.82];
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
   * Renders Autonomous Mobile Robots, Active Trajectories & Concentric Range Rings (Exact Reference Image Recreated)
   */
  private renderRobotsAndRoutes(
    cam: CameraConfig,
    agents: AgentData[],
    targets: TargetData[],
    options: RenderOptions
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

      // ─────────────────────────────────────────────────────────────
      // ROUTE VISUALIZATION (Cyan / Neon-Green Dashed Route)
      // ─────────────────────────────────────────────────────────────
      if (targets.length > 0 && ag.assigned_target !== undefined) {
        const destTarget = targets[ag.assigned_target % targets.length];
        if (destTarget) {
          const waypoints = this.computeCorridorWaypoints(pos, destTarget.position);
          const screenPoints = waypoints.map((wp) => projectPoint({ x: wp.x, y: wp.y, z: 0 }, cam));

          // 1. Core Luminous Navigation Ribbon in Agent's Unique Color
          ctx.beginPath();
          ctx.moveTo(screenPoints[0].x, screenPoints[0].y);
          for (let i = 1; i < screenPoints.length; i++) {
            ctx.lineTo(screenPoints[i].x, screenPoints[i].y);
          }
          ctx.strokeStyle = isSelected ? theme.primary : theme.ring;
          ctx.lineWidth = isSelected ? 2.5 : 1.7;
          ctx.setLineDash([5, 4]);
          ctx.stroke();
          ctx.setLineDash([]);

          // 2. Circular Waypoint Nodes Along Route
          for (let i = 1; i < screenPoints.length; i++) {
            const wp = screenPoints[i];
            ctx.beginPath();
            ctx.arc(wp.x, wp.y, 2.5, 0, Math.PI * 2);
            ctx.fillStyle = theme.ring;
            ctx.fill();
          }
        }
      }

      // ─────────────────────────────────────────────────────────────
      // AUTONOMOUS MOBILE ROBOT (AMR) 3D MODEL & STATUS RINGS (Unique Vibrant Theme per Agent)
      // ─────────────────────────────────────────────────────────────
      // 1. Concentric Glowing Status Circles on Concrete Floor in Agent's Unique Color
      const rInner = 16;
      const rOuter = 32;

      // Inner safety footprint ring
      ctx.beginPath();
      ctx.ellipse(pScreen.x, pScreen.y, rInner, rInner * 0.55, 0, 0, Math.PI * 2);
      ctx.strokeStyle = isSelected ? theme.primary : theme.glow;
      ctx.lineWidth = 1.2;
      ctx.stroke();

      // Outer sensing & observation ring
      ctx.beginPath();
      ctx.ellipse(pScreen.x, pScreen.y, rOuter, rOuter * 0.55, 0, 0, Math.PI * 2);
      ctx.strokeStyle = isSelected ? theme.ring : theme.glow;
      ctx.lineWidth = 1.0;
      ctx.stroke();

      // 4 Quadrant Crosshair Tick Marks on Outer Ring
      const ticks = [
        { dx: rOuter, dy: 0 },
        { dx: -rOuter, dy: 0 },
        { dx: 0, dy: rOuter * 0.55 },
        { dx: 0, dy: -rOuter * 0.55 },
      ];
      ctx.strokeStyle = theme.primary;
      ctx.lineWidth = 1.1;
      ticks.forEach((t) => {
        ctx.beginPath();
        ctx.moveTo(pScreen.x + t.dx * 0.85, pScreen.y + t.dy * 0.85);
        ctx.lineTo(pScreen.x + t.dx * 1.15, pScreen.y + t.dy * 1.15);
        ctx.stroke();
      });

      // 2. Projected Forward Estimated Route on Floor (Clean Visual Corridor in Agent's Unique Color)
      const fwd1 = 0.024;
      const fwd2 = 0.048;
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
      ctx.lineWidth = isSelected ? 2.4 : 1.6;
      ctx.setLineDash([3, 2]);
      ctx.stroke();
      ctx.setLineDash([]);

      const headAngle = Math.atan2(pFwd2.y - pFwd1.y, pFwd2.x - pFwd1.x);
      ctx.beginPath();
      ctx.moveTo(pFwd2.x, pFwd2.y);
      ctx.lineTo(pFwd2.x - 4.5 * Math.cos(headAngle - 0.45), pFwd2.y - 4.5 * Math.sin(headAngle - 0.45));
      ctx.moveTo(pFwd2.x, pFwd2.y);
      ctx.lineTo(pFwd2.x - 4.5 * Math.cos(headAngle + 0.45), pFwd2.y - 4.5 * Math.sin(headAngle + 0.45));
      ctx.strokeStyle = theme.primary;
      ctx.lineWidth = 1.4;
      ctx.stroke();

      // 3. Soft Contact Drop Shadow Under Robot
      ctx.beginPath();
      ctx.ellipse(pScreen.x, pScreen.y + 1, 14, 8, 0, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(0, 0, 0, 0.35)";
      ctx.fill();

      // 4. Graphite Lower Bumper Base (Rounded/Cylindrical)
      drawIsoBox(
        ctx,
        { x: pos.x, y: pos.y, z: 0 },
        { width: 0.030, length: 0.032, height: 0.008 },
        { top: theme.primary, left: "#0f172a", right: "#1e293b", stroke: theme.primary },
        cam
      );

      // 5. Crisp Aerodynamic White Body
      drawIsoBox(
        ctx,
        { x: pos.x, y: pos.y, z: 0.008 },
        { width: 0.026, length: 0.028, height: 0.014 },
        {
          top: isSelected ? "#f0fdf4" : "#ffffff",
          left: "#94a3b8",
          right: "#cbd5e1",
          stroke: isSelected ? theme.primary : "#64748b",
        },
        cam
      );

      // 6. Top Metal Superstructure / Lift Cage Frame (Reference Image)
      drawIsoBox(
        ctx,
        { x: pos.x, y: pos.y, z: 0.022 },
        { width: 0.022, length: 0.024, height: 0.006 },
        { top: "#334155", left: "#1e293b", right: "#475569", stroke: "#0f172a" },
        cam
      );

      // 7. Rotating Top LiDAR Puck Sensor
      const pLidar = projectPoint({ x: pos.x, y: pos.y, z: 0.028 }, cam);
      ctx.beginPath();
      ctx.arc(pLidar.x, pLidar.y, 2.5, 0, Math.PI * 2);
      ctx.fillStyle = "#0f172a";
      ctx.fill();

      // 8. Physical Cargo on Top Deck (Pure Warm Brown Cardboard)
      if (ag.cargo_loaded) {
        drawIsoBox(
          ctx,
          { x: pos.x, y: pos.y, z: 0.028 },
          { width: 0.020, length: 0.022, height: 0.018 },
          { top: "#e2a567", left: "#b87c42", right: "#c88b48", stroke: "#8d5924" },
          cam
        );
      }

      // 9. Minimal, Clean Light-Themed Identification Tag (AMR-01 .. AMR-04, Elevated & Aligned)
      const botLabel = (ag.id || "AMR").replace("agent_", "AMR-0");
      ctx.font = "bold 7px 'JetBrains Mono', monospace";
      const tagMetrics = ctx.measureText(botLabel);
      const tagW = Math.max(38, tagMetrics.width + 10);
      const tagH = 13;

      // True 3D robot apex (accounting for top deck cargo and superstructure)
      const pApex = projectPoint(
        { x: pos.x, y: pos.y, z: ag.cargo_loaded ? 0.050 : 0.034 },
        cam
      );
      const botBadgeY = pApex.y - 14;

      // Delicate vertical anchor stem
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

      // Selected AMR indicator: highlight the badge border with primary color
      if (isSelected) {
        ctx.strokeStyle = theme.primary;
        ctx.lineWidth = 1.8;
        safeRoundRect(ctx, pApex.x - tagW / 2 - 1, botBadgeY - 1, tagW + 2, tagH + 2, 4);
        ctx.stroke();
      }
    });
  }

  /**
   * Renders Dynamic & Static Obstacles (Forklift FL-01 & Staged Pallet Stack - No Pedestrians)
   */
  private renderObstacles(cam: CameraConfig, obstacles: ObstacleData[]) {
    const ctx = this.ctx;

    obstacles.forEach((obs) => {
      const p = projectPoint({ x: obs.position.x, y: obs.position.y, z: 0 }, cam);

      if (obs.type === "forklift") {
        // Soft Floor Contact Shadow
        ctx.beginPath();
        ctx.ellipse(p.x, p.y + 2, 24, 14, 0, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(0, 0, 0, 0.40)";
        ctx.fill();

        // Forklift Counterbalance Body (Yellow & Charcoal)
        drawIsoBox(
          ctx,
          { x: obs.position.x, y: obs.position.y, z: 0 },
          { width: 0.050, length: 0.065, height: 0.028 },
          { top: "#eab308", left: "#a16207", right: "#ca8a04", stroke: "#713f12" },
          cam
        );

        // Operator Cab & Roll Cage
        drawIsoBox(
          ctx,
          { x: obs.position.x, y: obs.position.y - 0.016, z: 0.008 },
          { width: 0.044, length: 0.024, height: 0.026 },
          { top: "#1e293b", left: "#0f172a", right: "#334155", stroke: "#020617" },
          cam
        );

        // Vertical Hydraulic Mast
        drawIsoBox(
          ctx,
          { x: obs.position.x, y: obs.position.y + 0.028, z: 0 },
          { width: 0.032, length: 0.009, height: 0.055 },
          { top: "#475569", left: "#1e293b", right: "#334155", stroke: "#0f172a" },
          cam
        );

        // Forklift Top Peak (hydraulic mast or roll cage)
        const pMastTop = projectPoint(
          { x: obs.position.x, y: obs.position.y + 0.028, z: 0.058 },
          cam
        );
        const fApexY = pMastTop.y;

        // Dynamically Measured Light-Themed Forklift Label
        const fLabel = "FL-01";
        ctx.font = "bold 7px 'JetBrains Mono', monospace";
        const fMetrics = ctx.measureText(fLabel);
        const fBoxW = fMetrics.width + 12;
        const fBoxH = 13;
        const fBadgeY = fApexY - 14;

        // Clean vertical anchor stem linking cab to floating badge
        ctx.beginPath();
        ctx.moveTo(p.x, fApexY);
        ctx.lineTo(p.x, fBadgeY + fBoxH);
        ctx.strokeStyle = "rgba(234, 179, 8, 0.40)";
        ctx.lineWidth = 1;
        ctx.stroke();

        ctx.fillStyle = "#ffffff";
        safeRoundRect(ctx, p.x - fBoxW / 2, fBadgeY, fBoxW, fBoxH, 3);
        ctx.fill();
        ctx.strokeStyle = "#eab308";
        ctx.lineWidth = 0.9;
        ctx.stroke();

        ctx.fillStyle = "#a16207";
        ctx.textAlign = "center";
        ctx.fillText(fLabel, p.x, fBadgeY + 9.5);
      } else if (obs.type === "pallet_stack") {
        // Floor Pallet Load with 4 Stacked Boxes (Reference Image Bottom-Right)
        ctx.beginPath();
        ctx.ellipse(p.x, p.y + 2, 20, 11, 0, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(0, 0, 0, 0.35)";
        ctx.fill();

        // Blue Industrial Heavy Pallet Base
        drawIsoBox(
          ctx,
          { x: obs.position.x, y: obs.position.y, z: 0 },
          { width: 0.046, length: 0.046, height: 0.006 },
          { top: "#1d4ed8", left: "#1e40af", right: "#2563eb", stroke: "#172554" },
          cam
        );

        // 4 Large Cardboard Shipping Boxes Stacked 2x2 (Warm Cardboard Brown)
        const boxOffsets = [
          { dx: -0.010, dy: -0.010 },
          { dx: 0.010, dy: -0.010 },
          { dx: -0.010, dy: 0.010 },
          { dx: 0.010, dy: 0.010 },
        ];
        boxOffsets.forEach((bOff) => {
          drawIsoBox(
            ctx,
            { x: obs.position.x + bOff.dx, y: obs.position.y + bOff.dy, z: 0.006 },
            { width: 0.019, length: 0.019, height: 0.022 },
            { top: "#e2a567", left: "#b87c42", right: "#c88b48", stroke: "#8d5924" },
            cam
          );
        });
      } else if (obs.type === "dropped_box") {
        // Realistic Dropped Cardboard Shipping Box in Open Aisle
        ctx.beginPath();
        ctx.ellipse(p.x, p.y + 1, 10, 6, 0, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(0, 0, 0, 0.28)";
        ctx.fill();

        drawIsoBox(
          ctx,
          { x: obs.position.x, y: obs.position.y, z: 0 },
          { width: 0.024, length: 0.024, height: 0.016 },
          { top: "#e2a567", left: "#b87c42", right: "#c88b48", stroke: "#8d5924" },
          cam
        );

        // White shipping barcode sticker on top face
        const pLabel = projectPoint({ x: obs.position.x, y: obs.position.y, z: 0.0165 }, cam);
        ctx.fillStyle = "rgba(255, 255, 255, 0.92)";
        ctx.fillRect(pLabel.x - 3.5, pLabel.y - 2, 7, 4);
      } else if (obs.type === "hazard_cone") {
        // Safety Hazard Caution Cone
        drawIsoBox(
          ctx,
          { x: obs.position.x, y: obs.position.y, z: 0 },
          { width: 0.014, length: 0.014, height: 0.022 },
          { top: "#f97316", left: "#ea580c", right: "#c2410c", stroke: "#7c2d12" },
          cam
        );
      }
      // Note: Pedestrians completely excluded per user specification
    });
  }

  /**
   * Renders High-Tech Inter-Agent Communication Laser Links & Traveling Photons (Clean, No Clutter)
   */
  private renderCommunicationLinks(
    cam: CameraConfig,
    agents: AgentData[],
    commLinks: CommLinkData[],
    options: RenderOptions
  ) {
    if (!options.showRF) return;
    const ctx = this.ctx;

    agents.forEach((sender) => {
      const isSent = sender.communication?.sent ?? false;
      const senderPos = this.smoothPositions[sender.id];
      if (!senderPos) return;
      const pSender = projectPoint({ x: senderPos.x, y: senderPos.y, z: 0.020 }, cam);

      if (isSent) {
        const recipients = sender.communication?.recipients || [];
        if (recipients.length === 0) return;

        const topRecId = recipients[0];
        const recPos = this.smoothPositions[topRecId];
        if (!recPos) return;
        const pRec = projectPoint({ x: recPos.x, y: recPos.y, z: 0.020 }, cam);

        // 1. Concentric Floor Transmission Shockwaves Under Transmitting AMR
        for (let ring = 0; ring < 2; ring++) {
          const waveRadius = 10 + ((this.animTick * 0.8 + ring * 12) % 30) * 0.40;
          ctx.beginPath();
          ctx.ellipse(pSender.x, pSender.y, waveRadius, waveRadius * 0.55, 0, 0, Math.PI * 2);
          ctx.strokeStyle = `rgba(6, 182, 212, ${Math.max(0.1, 0.60 - waveRadius / 30)})`;
          ctx.lineWidth = 1.2;
          ctx.stroke();
        }

        // 2. Dual-Layer Cyber Laser Conduit Connecting Sender & Recipient
        // Outer Glowing Aura
        ctx.beginPath();
        ctx.moveTo(pSender.x, pSender.y);
        ctx.lineTo(pRec.x, pRec.y);
        ctx.strokeStyle = "rgba(6, 182, 212, 0.40)";
        ctx.lineWidth = 3.5;
        ctx.lineCap = "round";
        ctx.stroke();

        // Inner Sharp Laser Core Line
        ctx.beginPath();
        ctx.moveTo(pSender.x, pSender.y);
        ctx.lineTo(pRec.x, pRec.y);
        ctx.strokeStyle = "#a5f3fc";
        ctx.lineWidth = 1.5;
        ctx.stroke();

        // 3. Streaming Photon Micro-Packets Traveling Along Conduit
        for (let pkt = 0; pkt < 3; pkt++) {
          const pktProgress = ((this.animTick * 0.035 + pkt * 0.33) % 1.0);
          const px = pSender.x + (pRec.x - pSender.x) * pktProgress;
          const py = pSender.y + (pRec.y - pSender.y) * pktProgress;

          ctx.beginPath();
          ctx.arc(px, py, 2.8, 0, Math.PI * 2);
          ctx.fillStyle = "#ffffff";
          ctx.fill();

          ctx.beginPath();
          ctx.arc(px, py, 5.5, 0, Math.PI * 2);
          ctx.fillStyle = "rgba(6, 182, 212, 0.50)";
          ctx.fill();
        }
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
    options: RenderOptions
  ) {
    const ctx = this.ctx;
    const w = this.width;
    const h = this.height;
    const cam = this.camera;

    // Blueprint Dark Background
    ctx.fillStyle = "#0c1017";
    ctx.fillRect(0, 0, w, h);

    // Facility Boundary
    const p0 = projectPoint({ x: 0.04, y: 0.04 }, cam);
    const p1 = projectPoint({ x: 0.96, y: 0.04 }, cam);
    const p2 = projectPoint({ x: 0.96, y: 0.96 }, cam);
    const p3 = projectPoint({ x: 0.04, y: 0.96 }, cam);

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

    // 2D AGV Highway Grid Lines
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

    // 2D Storage Rack Blocks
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

    // 2D AMRs
    agents.forEach((ag, idx) => {
      const pos = this.smoothPositions[ag.id] || ag.position;
      const p = projectPoint({ x: pos.x, y: pos.y }, cam);
      const theme = AGENT_THEMES[idx % AGENT_THEMES.length];
      const isSelected = ag.id === options.selectedRobotId;

      ctx.beginPath();
      ctx.arc(p.x, p.y, isSelected ? 11 : 9, 0, Math.PI * 2);
      ctx.fillStyle = "#ffffff";
      ctx.fill();
      ctx.strokeStyle = theme.primary;
      ctx.lineWidth = isSelected ? 3.0 : 2.0;
      ctx.stroke();

      // Heading pointer needle
      const heading = (pos as any).heading ?? 0;
      ctx.beginPath();
      ctx.moveTo(p.x, p.y);
      ctx.lineTo(p.x + Math.cos(heading) * 14, p.y + Math.sin(heading) * 14);
      ctx.strokeStyle = "#10b981";
      ctx.lineWidth = 2.0;
      ctx.stroke();

      ctx.fillStyle = "#ffffff";
      ctx.font = "bold 8px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      ctx.fillText(`AMR 0${idx + 1}`, p.x, p.y - 14);
    });

    // Top Header Banner in CAD Mode
    ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
    ctx.fillRect(16, 16, 260, 32);
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 1;
    ctx.strokeRect(16, 16, 260, 32);

    ctx.fillStyle = "#38bdf8";
    ctx.font = "bold 11px 'JetBrains Mono', monospace";
    ctx.textAlign = "left";
    ctx.fillText("CAD ARCHITECTURAL FLOORPLAN (2D)", 28, 36);
  }

  /**
   * CAMERA MODE 1: PHOTOREALISTIC NVIDIA ISAAC SIM 3RD-PERSON CHASE DIGITAL TWIN (Image 2 Reference)
   */
  private renderTrueAgentFrontCameraView(
    agents: AgentData[],
    targets: TargetData[],
    obstacles: ObstacleData[],
    options: RenderOptions
  ) {
    const ctx = this.ctx;
    const w = this.width;
    const h = this.height;

    // Gracefully bind to the user-selected AMR or active leader
    const curAgent = agents.find((a) => a.id === options.selectedRobotId) || agents[0];
    const curPos = this.smoothPositions[curAgent?.id || "agent_0"] || {
      x: curAgent?.position?.x ?? 0.5,
      y: curAgent?.position?.y ?? 0.5,
      heading: curAgent?.heading ?? 0,
      speed: curAgent?.speed ?? 0,
    };
    const botIdx = parseInt((curAgent?.id || "agent_0").replace("agent_", ""), 10) || 0;
    const theme = AGENT_THEMES[botIdx % AGENT_THEMES.length];
    const robotName = `Robot 0${botIdx + 1}`;

    const horizonY = h * 0.38;
    const aisleCenterX = w * 0.50;

    // ─────────────────────────────────────────────────────────────
    // 1. OVERHEAD HIGH-BAY CEILING & STRUCTURAL STEEL TRUSSES
    // ─────────────────────────────────────────────────────────────
    const ceilGrad = ctx.createLinearGradient(0, 0, 0, horizonY);
    ceilGrad.addColorStop(0, "#070a10");
    ceilGrad.addColorStop(0.4, "#0c111c");
    ceilGrad.addColorStop(1, "#161e2e");
    ctx.fillStyle = ceilGrad;
    ctx.fillRect(0, 0, w, horizonY);

    // Structural Steel Roof Trusses
    ctx.strokeStyle = "rgba(71, 85, 105, 0.35)";
    ctx.lineWidth = 1.2;
    for (let i = 1; i <= 5; i++) {
      const ly = horizonY * (i / 6);
      const spanW = 100 + i * (w * 0.16);
      ctx.beginPath();
      ctx.moveTo(aisleCenterX - spanW / 2, ly);
      ctx.lineTo(aisleCenterX + spanW / 2, ly);
      ctx.stroke();

      // Suspended Linear LED High-Bay Light Fixtures (Illuminating the Aisle)
      const lumW = spanW * 0.55;
      ctx.fillStyle = "rgba(226, 232, 240, 0.85)";
      ctx.fillRect(aisleCenterX - lumW / 2, ly - 2, lumW, 2);

      // Downward Specular Light Cone on the Aisle
      const coneGrad = ctx.createLinearGradient(0, ly, 0, horizonY);
      coneGrad.addColorStop(0, "rgba(255, 255, 255, 0.08)");
      coneGrad.addColorStop(1, "rgba(255, 255, 255, 0.00)");
      ctx.fillStyle = coneGrad;
      ctx.beginPath();
      ctx.moveTo(aisleCenterX - lumW / 2, ly);
      ctx.lineTo(aisleCenterX + lumW / 2, ly);
      ctx.lineTo(aisleCenterX + spanW * 0.65, horizonY);
      ctx.lineTo(aisleCenterX - spanW * 0.65, horizonY);
      ctx.closePath();
      ctx.fill();
    }

    // Distant Warehouse Vista Background (Atmospheric Depth)
    const distVistaGrad = ctx.createLinearGradient(0, horizonY - 40, 0, horizonY + 30);
    distVistaGrad.addColorStop(0, "#161e2e");
    distVistaGrad.addColorStop(0.5, "#222c3f");
    distVistaGrad.addColorStop(1, "#1e2433");
    ctx.fillStyle = distVistaGrad;
    ctx.fillRect(aisleCenterX - 90, horizonY - 40, 180, 70);

    // Distant Pallet Racks in Fog
    ctx.fillStyle = "rgba(51, 65, 85, 0.60)";
    ctx.fillRect(aisleCenterX - 80, horizonY - 32, 70, 32);
    ctx.fillRect(aisleCenterX + 10, horizonY - 32, 70, 32);

    // ─────────────────────────────────────────────────────────────
    // 2. POLISHED DARK INDUSTRIAL CONCRETE FLOOR (Image 2 Reference)
    // ─────────────────────────────────────────────────────────────
    const floorGrad = ctx.createLinearGradient(0, horizonY, 0, h);
    floorGrad.addColorStop(0, "#1a202c");
    floorGrad.addColorStop(0.30, "#242c3d");
    floorGrad.addColorStop(0.70, "#2a3447");
    floorGrad.addColorStop(1, "#333e54");
    ctx.fillStyle = floorGrad;
    ctx.fillRect(0, horizonY, w, h - horizonY);

    // Specular Central Light Sheen (Reflection of Overhead High-Bay LEDs)
    const sheenGrad = ctx.createRadialGradient(
      aisleCenterX,
      horizonY + (h - horizonY) * 0.60,
      30,
      aisleCenterX,
      horizonY + (h - horizonY) * 0.60,
      w * 0.40
    );
    sheenGrad.addColorStop(0, "rgba(255, 255, 255, 0.14)");
    sheenGrad.addColorStop(0.5, "rgba(255, 255, 255, 0.04)");
    sheenGrad.addColorStop(1, "rgba(255, 255, 255, 0)");
    ctx.fillStyle = sheenGrad;
    ctx.fillRect(0, horizonY, w, h - horizonY);

    // Floor Expansion Joint Perspective Grid Lines (Fine, Sleek Lines)
    ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
    ctx.lineWidth = 1;
    for (let x = -w * 0.2; x <= w * 1.2; x += 55) {
      ctx.beginPath();
      ctx.moveTo(aisleCenterX, horizonY);
      ctx.lineTo(x, h);
      ctx.stroke();
    }
    for (let y = horizonY + 16; y < h; y += (y - horizonY) * 0.40 + 8) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }

    // ─────────────────────────────────────────────────────────────
    // 3. FLANKING HIGH-BAY PALLET RACKS & SIGNS (A4/A5 on Left, B4/B5 on Right)
    // ─────────────────────────────────────────────────────────────
    const drawRealisticAisleRacks = (isLeft: boolean) => {
      const side = isLeft ? -1 : 1;
      const innerTopX = aisleCenterX + side * (w * 0.20);
      const innerBotX = aisleCenterX + side * (w * 0.40);
      const outerTopX = aisleCenterX + side * (w * 0.38);
      const outerBotX = aisleCenterX + side * (w * 0.58);

      const uprights = 4;
      for (let u = 0; u < uprights; u++) {
        const t = (u + 1) / uprights;
        const colX = innerTopX + (innerBotX - innerTopX) * t;
        const colTopY = horizonY - 50 - t * 150;
        const colBotY = h;
        const colW = 8 + t * 12;

        // Heavy Industrial Yellow Upright Column
        ctx.fillStyle = "#eab308";
        ctx.fillRect(colX - colW / 2, colTopY, colW, colBotY - colTopY);
        ctx.strokeStyle = "#a16207";
        ctx.lineWidth = 1;
        ctx.strokeRect(colX - colW / 2, colTopY, colW, colBotY - colTopY);

        // Column Teardrop Slot Punches
        ctx.fillStyle = "#713f12";
        const slotSteps = Math.round(10 + t * 12);
        for (let s = 1; s < slotSteps; s++) {
          const sy = colTopY + (colBotY - colTopY) * (s / slotSteps);
          ctx.fillRect(colX - 1.5, sy, 3, 2);
        }

        // Heavy Base Footplate on Floor
        ctx.fillStyle = "#334155";
        ctx.fillRect(colX - colW * 0.7, colBotY - 8, colW * 1.4, 8);

        // Aisle Location Signs (A4, A5 on Left; B4, B5 on Right - Image 2 Reference)
        if (u === 1 || u === 2) {
          const signY = colTopY + (colBotY - colTopY) * 0.35;
          const signW = 24 + t * 14;
          const signH = 18 + t * 9;

          ctx.fillStyle = "#facc15";
          ctx.fillRect(colX - signW / 2, signY - signH / 2, signW, signH);
          ctx.strokeStyle = "#854d0e";
          ctx.lineWidth = 1.2;
          ctx.strokeRect(colX - signW / 2, signY - signH / 2, signW, signH);

          ctx.fillStyle = "#0f172a";
          ctx.font = `bold ${Math.round(8.5 + t * 3.5)}px 'JetBrains Mono', monospace`;
          ctx.textAlign = "center";
          const signLabel = isLeft ? (u === 1 ? "A4" : "A5") : (u === 1 ? "B4" : "B5");
          ctx.fillText(signLabel, colX, signY + 3.5 + t * 1.5);
        }
      }

      // Industrial Orange Load Beams & Multi-Tier Wooden Pallets with Stacked Cartons
      const numTiers = 4;
      for (let tier = 1; tier <= numTiers; tier++) {
        const tierT = tier / numTiers;
        const beamY0 = horizonY - 24 + tierT * 26;
        const beamY1 = horizonY - 30 + tierT * (h * 0.58);

        // Heavy Orange Horizontal Load Beam
        ctx.strokeStyle = "#ea580c";
        ctx.lineWidth = 4 + tierT * 3;
        ctx.beginPath();
        ctx.moveTo(innerTopX, beamY0);
        ctx.lineTo(innerBotX, beamY1);
        ctx.stroke();

        // Stacked Wooden Pallets & Cardboard Shipping Cartons
        const palletsPerTier = 3;
        for (let p = 1; p <= palletsPerTier; p++) {
          const pt = p / (palletsPerTier + 0.6);
          const px = innerTopX + (innerBotX - innerTopX) * pt;
          const py = beamY0 + (beamY1 - beamY0) * pt;
          const boxW = 18 + pt * 32;
          const boxH = 14 + pt * 26;

          // Wooden Pallet Base
          ctx.fillStyle = "#a97142";
          ctx.fillRect(px - boxW / 2, py - 5, boxW, 5);
          ctx.fillStyle = "#8b5a2b";
          ctx.fillRect(px - boxW / 2, py - 3, boxW, 2);

          // Cardboard Corrugated Carton (Warm Cardboard Brown)
          const isDualBox = (tier + p) % 2 === 0;
          if (isDualBox) {
            // Stack of 2 smaller boxes
            const subH = boxH * 0.48;
            ctx.fillStyle = "#deb887";
            ctx.fillRect(px - boxW / 2, py - 5 - subH, boxW, subH);
            ctx.strokeStyle = "#8d5924";
            ctx.lineWidth = 0.8;
            ctx.strokeRect(px - boxW / 2, py - 5 - subH, boxW, subH);

            ctx.fillStyle = "#e2a567";
            ctx.fillRect(px - boxW * 0.45, py - 5 - subH - subH, boxW * 0.90, subH);
            ctx.strokeRect(px - boxW * 0.45, py - 5 - subH - subH, boxW * 0.90, subH);

            // White Shipping Barcode Label
            ctx.fillStyle = "#ffffff";
            ctx.fillRect(px - boxW * 0.35, py - 5 - subH + 3, boxW * 0.25, 3.5);
          } else {
            // Single Large Master Carton
            ctx.fillStyle = "#e2a567";
            ctx.fillRect(px - boxW / 2, py - 5 - boxH, boxW, boxH);
            ctx.strokeStyle = "#8d5924";
            ctx.lineWidth = 0.8;
            ctx.strokeRect(px - boxW / 2, py - 5 - boxH, boxW, boxH);

            // White Shipping Barcode Label
            ctx.fillStyle = "#ffffff";
            ctx.fillRect(px - boxW * 0.30, py - 5 - boxH + 4, boxW * 0.32, 4);
          }
        }
      }
    };

    drawRealisticAisleRacks(true);
    drawRealisticAisleRacks(false);

    // ─────────────────────────────────────────────────────────────
    // 4. DYNAMIC OBSTACLE AHEAD: 3D FORKLIFT WITH AR BOUNDING BOX (Image 2)
    // ─────────────────────────────────────────────────────────────
    const fx = aisleCenterX + 36;
    const fy = horizonY + 48;
    const fw = 46;
    const fh = 40;

    // Forklift Body in Aisle
    ctx.fillStyle = "#eab308";
    safeRoundRect(ctx, fx - fw * 0.38, fy - fh * 0.70, fw * 0.76, fh * 0.70, 4);
    ctx.fill();
    ctx.fillStyle = "#1e293b";
    ctx.fillRect(fx - fw * 0.30, fy - fh * 0.65, fw * 0.60, fh * 0.35);

    // Vertical Mast & Amber Roof Strobe
    ctx.fillStyle = "#475569";
    ctx.fillRect(fx - fw * 0.32, fy - fh * 0.95, fw * 0.12, fh * 0.95);
    ctx.fillRect(fx + fw * 0.20, fy - fh * 0.95, fw * 0.12, fh * 0.95);

    ctx.beginPath();
    ctx.arc(fx, fy - fh * 0.75, 3.5, 0, Math.PI * 2);
    ctx.fillStyle = "#f97316";
    ctx.fill();

    // 3D Augmented Reality (AR) Wireframe Bounding Box (Image 2 Reference)
    ctx.strokeStyle = "#22c55e";
    ctx.lineWidth = 1.4;
    ctx.strokeRect(fx - fw / 2, fy - fh, fw, fh);
    ctx.fillStyle = "rgba(34, 197, 94, 0.08)";
    ctx.fillRect(fx - fw / 2, fy - fh, fw, fh);

    // AR Label Header
    ctx.fillStyle = "rgba(22, 101, 52, 0.85)";
    safeRoundRect(ctx, fx - 28, fy - fh - 15, 56, 12, 2.5);
    ctx.fill();
    ctx.fillStyle = "#86efac";
    ctx.font = "bold 7.5px 'JetBrains Mono', monospace";
    ctx.textAlign = "center";
    ctx.fillText("Forklift 01", fx, fy - fh - 6);

    // ─────────────────────────────────────────────────────────────
    // 5. NAVIGATION DESTINATION GOAL BEACON (Goal_01 - Image 2)
    // ─────────────────────────────────────────────────────────────
    const goalX = aisleCenterX - 22;
    const goalY = horizonY + 38;

    // Glowing Purple Ground Disk
    ctx.beginPath();
    ctx.ellipse(goalX, goalY + 6, 16, 7, 0, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(168, 85, 247, 0.35)";
    ctx.fill();
    ctx.strokeStyle = "#c084fc";
    ctx.lineWidth = 1.2;
    ctx.stroke();

    // Floating AR Purple Target Marker
    ctx.fillStyle = "rgba(147, 51, 234, 0.90)";
    safeRoundRect(ctx, goalX - 22, goalY - 26, 44, 15, 3);
    ctx.fill();
    ctx.strokeStyle = "#e9d5ff";
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 8px 'JetBrains Mono', monospace";
    ctx.textAlign = "center";
    ctx.fillText("Goal_01", goalX, goalY - 16);

    // ─────────────────────────────────────────────────────────────
    // 6. ROUTE LIGHTING ON DARK FLOOR (Image 2 Glowing Green Laser Ribbon)
    // ─────────────────────────────────────────────────────────────
    const pathStartY = h - 95;
    const pathStartX = aisleCenterX;
    const cp1X = aisleCenterX - 30;
    const cp1Y = (pathStartY + goalY) * 0.65;
    const cp2X = aisleCenterX + 20;
    const cp2Y = (pathStartY + goalY) * 0.40;

    // A. Soft Ambient Green Floor Light Emission
    ctx.beginPath();
    ctx.moveTo(pathStartX, pathStartY);
    ctx.bezierCurveTo(cp1X, cp1Y, cp2X, cp2Y, goalX, goalY);
    ctx.strokeStyle = "rgba(34, 197, 94, 0.35)";
    ctx.lineWidth = 12.0;
    ctx.stroke();

    // B. Core Sharp Luminous Laser Ribbon
    ctx.beginPath();
    ctx.moveTo(pathStartX, pathStartY);
    ctx.bezierCurveTo(cp1X, cp1Y, cp2X, cp2Y, goalX, goalY);
    ctx.strokeStyle = "#22c55e";
    ctx.lineWidth = 2.8;
    ctx.stroke();

    // C. Circular Glowing Waypoint Nodes along the Path (• ➔ • ➔ •)
    const wpSteps = 7;
    for (let i = 1; i <= wpSteps; i++) {
      const t = i / (wpSteps + 1);
      const invT = 1 - t;
      const wx = invT * invT * invT * pathStartX + 3 * invT * invT * t * cp1X + 3 * invT * t * t * cp2X + t * t * t * goalX;
      const wy = invT * invT * invT * pathStartY + 3 * invT * invT * t * cp1Y + 3 * invT * t * t * cp2Y + t * t * t * goalY;

      ctx.beginPath();
      ctx.arc(wx, wy, 3.5 + (1 - t) * 1.5, 0, Math.PI * 2);
      ctx.fillStyle = "#86efac";
      ctx.fill();
      ctx.strokeStyle = "#15803d";
      ctx.lineWidth = 1.0;
      ctx.stroke();
    }

    // D. Holographic Circular Blue Sensor Discs on Floor (Image 2 Reference)
    const blueNodePositions = [
      { x: aisleCenterX - 45, y: horizonY + 80 },
      { x: aisleCenterX + 55, y: horizonY + 115 },
      { x: aisleCenterX - 20, y: horizonY + 140 },
    ];
    blueNodePositions.forEach((bp) => {
      ctx.beginPath();
      ctx.ellipse(bp.x, bp.y, 11, 5, 0, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(6, 182, 212, 0.40)";
      ctx.fill();
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 1.2;
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(bp.x, bp.y, 2.2, 0, Math.PI * 2);
      ctx.fillStyle = "#ffffff";
      ctx.fill();
    });

    // ─────────────────────────────────────────────────────────────
    // 7. CYAN / ELECTRIC BLUE LIDAR RAY SCAN FAN (Image 2 Reference)
    // ─────────────────────────────────────────────────────────────
    const lidarOriginX = aisleCenterX;
    const lidarOriginY = h - 130;
    const numLidarRays = 36;
    const lidarArc = Math.PI * 0.75;
    const baseScanAngle = -Math.PI / 2;

    for (let r = 0; r < numLidarRays; r++) {
      const angle = baseScanAngle - lidarArc / 2 + (r / (numLidarRays - 1)) * lidarArc;
      const scanDist = 140 + Math.sin(r * 0.4 + this.animTick * 0.1) * 18 + (Math.abs(r - numLidarRays / 2) > 10 ? 45 : 90);
      const rayEndX = lidarOriginX + Math.cos(angle) * scanDist * 1.4;
      const rayEndY = lidarOriginY + Math.sin(angle) * scanDist * 0.68;

      ctx.beginPath();
      ctx.moveTo(lidarOriginX, lidarOriginY);
      ctx.lineTo(rayEndX, rayEndY);
      ctx.strokeStyle = "rgba(6, 182, 212, 0.40)";
      ctx.lineWidth = 1.0;
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(rayEndX, rayEndY, 1.8, 0, Math.PI * 2);
      ctx.fillStyle = "#38bdf8";
      ctx.fill();
    }

    // ─────────────────────────────────────────────────────────────
    // 8. FOREGROUND AMR ROBOT MODEL (Selected Robot - Image 2 Style)
    // ─────────────────────────────────────────────────────────────
    const rX = aisleCenterX;
    const rY = h - 90;
    const rW = 96;
    const rH = 62;

    // Soft Ambient Floor Shadow Under Robot
    ctx.beginPath();
    ctx.ellipse(rX, rY + 12, rW * 0.60, 16, 0, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(0, 0, 0, 0.55)";
    ctx.fill();

    // Dark Graphite Lower Bumper Base
    ctx.fillStyle = "#1e293b";
    safeRoundRect(ctx, rX - rW / 2, rY - 12, rW, 26, 8);
    ctx.fill();
    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 1.2;
    ctx.stroke();

    // Dual Red LED Rear Brake Lights
    ctx.fillStyle = "#ef4444";
    ctx.fillRect(rX - rW / 2 + 10, rY - 4, 14, 5);
    ctx.fillRect(rX + rW / 2 - 24, rY - 4, 14, 5);

    // Green Active Navigation Safety Lamp
    ctx.fillStyle = "#10b981";
    ctx.fillRect(rX - 6, rY + 2, 12, 4);

    // Crisp White Aerodynamic Shell with Shading
    const shellGrad = ctx.createLinearGradient(0, rY - rH, 0, rY);
    shellGrad.addColorStop(0, "#ffffff");
    shellGrad.addColorStop(0.7, "#f1f5f9");
    shellGrad.addColorStop(1, "#cbd5e1");
    ctx.fillStyle = shellGrad;
    safeRoundRect(ctx, rX - rW * 0.44, rY - rH, rW * 0.88, rH - 10, 8);
    ctx.fill();
    ctx.strokeStyle = "#94a3b8";
    ctx.lineWidth = 1.0;
    ctx.stroke();

    // Rear Digital Telemetry Display (Showing active robot ID)
    ctx.fillStyle = "#0f172a";
    safeRoundRect(ctx, rX - rW * 0.36, rY - rH + 12, rW * 0.72, 18, 4);
    ctx.fill();
    ctx.strokeStyle = theme.primary;
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = theme.primary;
    ctx.font = "bold 9px 'JetBrains Mono', monospace";
    ctx.textAlign = "center";
    ctx.fillText(`${robotName} · ACTIVE`, rX, rY - rH + 24);

    // Rotating Top LiDAR Puck with Spinning Aperture
    const puckX = rX;
    const puckY = rY - rH - 9;
    ctx.fillStyle = "#0f172a";
    safeRoundRect(ctx, puckX - 12, puckY, 24, 14, 4);
    ctx.fill();
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 1;
    ctx.stroke();

    const lidarAngle = (this.animTick * 0.22) % (Math.PI * 2);
    ctx.beginPath();
    ctx.arc(puckX, puckY + 6, 5, 0, Math.PI * 2);
    ctx.fillStyle = "#0284c7";
    ctx.fill();

    ctx.beginPath();
    ctx.moveTo(puckX, puckY + 6);
    ctx.lineTo(puckX + Math.cos(lidarAngle) * 9, puckY + 6 + Math.sin(lidarAngle) * 9);
    ctx.strokeStyle = "#67e8f9";
    ctx.lineWidth = 1.6;
    ctx.stroke();

    // ─────────────────────────────────────────────────────────────
    // 9. NVIDIA ISAAC SIM UI OVERLAYS & RADAR MINIMAP (Image 2)
    // ─────────────────────────────────────────────────────────────
    ctx.fillStyle = "rgba(10, 13, 18, 0.94)";
    ctx.fillRect(0, 0, w, 32);
    ctx.strokeStyle = "#1e2634";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, 32);
    ctx.lineTo(w, 32);
    ctx.stroke();

    ctx.fillStyle = "#10b981";
    ctx.beginPath();
    ctx.arc(14, 16, 4, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#e2e8f0";
    ctx.font = "bold 10px 'JetBrains Mono', monospace";
    ctx.textAlign = "left";
    ctx.fillText("Simulation", 24, 20);

    ctx.fillStyle = "#64748b";
    ctx.font = "9.5px 'JetBrains Mono', monospace";
    ctx.fillText("Scene   Navigation   Sensors   Behavior   Diagnostics", 110, 20);

    ctx.fillStyle = "#10b981";
    ctx.textAlign = "right";
    ctx.font = "bold 9.5px 'JetBrains Mono', monospace";
    ctx.fillText("● RTX - Real Time · 60.1 FPS · Autonomous Navigating", w - 14, 20);

    // Bottom-Right 2D Facility Radar Minimap
    const mmW = 115;
    const mmH = 70;
    const mmX = w - mmW - 14;
    const mmY = h - mmH - 14;

    ctx.fillStyle = "rgba(15, 23, 42, 0.88)";
    safeRoundRect(ctx, mmX, mmY, mmW, mmH, 4);
    ctx.fill();
    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = "#64748b";
    ctx.font = "bold 7px 'JetBrains Mono', monospace";
    ctx.textAlign = "left";
    ctx.fillText("FACILITY RADAR", mmX + 6, mmY + 11);

    ctx.fillStyle = "rgba(51, 65, 85, 0.30)";
    ctx.fillRect(mmX + 6, mmY + 15, mmW - 12, mmH - 20);

    // Active AMR on Minimap
    ctx.beginPath();
    ctx.arc(mmX + 32, mmY + 48, 3, 0, Math.PI * 2);
    ctx.fillStyle = "#38bdf8";
    ctx.fill();

    // Goal on Minimap
    ctx.beginPath();
    ctx.arc(mmX + 85, mmY + 34, 3, 0, Math.PI * 2);
    ctx.fillStyle = "#c084fc";
    ctx.fill();

    // 10. Clickable Return Button (Facility Overview)
    ctx.fillStyle = "rgba(15, 23, 42, 0.88)";
    safeRoundRect(ctx, 14, h - 38, 180, 24, 4);
    ctx.fill();
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = "#38bdf8";
    ctx.font = "bold 9px 'JetBrains Mono', monospace";
    ctx.textAlign = "left";
    ctx.fillText("← Return to Facility Overview", 22, h - 22);
  }

  /**
   * Handles user click on canvas to select an AMR or click HUD buttons
   */
  public handleCanvasClick(
    clientX: number,
    clientY: number,
    agents: AgentData[],
    onSelectRobot: (id: string) => void,
    onSetCameraMode?: (mode: CameraMode) => void
  ) {
    const rect = this.canvas.getBoundingClientRect();
    const x = clientX - rect.left;
    const y = clientY - rect.top;

    // In Agent-POV mode, check click on "← Return to Facility Overview" button
    if (this.camera.mode === "Agent-POV") {
      if (x >= 16 && x <= 220 && y >= this.height - 50 && y <= this.height - 10) {
        if (onSetCameraMode) {
          onSetCameraMode("Isometric");
        } else {
          this.setCameraMode("Isometric");
        }
        return;
      }
    }

    // In Overview modes, select clicked agent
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
