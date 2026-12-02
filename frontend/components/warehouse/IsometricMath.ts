/**
 * Isometric & Camera Mathematics for 2.5D Autonomous Warehouse Simulation.
 * Provides projection transformations between 3D world coordinates and 2D canvas coordinates.
 */

export interface Point3D {
  x: number;
  y: number;
  z?: number;
}

export interface ScreenPoint {
  x: number;
  y: number;
  depth: number;
}

export type CameraMode = "Isometric" | "Perspective" | "Top-Down" | "Agent-POV";

export interface CameraConfig {
  mode: CameraMode;
  originX: number;
  originY: number;
  scale: number;
  panX?: number;
  panY?: number;
  userZoom?: number;
  rotation?: number; // radians
  tilt?: number;     // for perspective mode
  targetX?: number;  // for Agent-POV tracking
  targetY?: number;  // for Agent-POV tracking
  targetHeading?: number;
}

// 30 degree isometric angle
const ISO_ANGLE = Math.PI / 6; // 30 deg
const COS_ISO = Math.cos(ISO_ANGLE); // ~0.866
const SIN_ISO = Math.sin(ISO_ANGLE); // 0.5

/**
 * Projects a 3D coordinate (x: [0..1], y: [0..1], z: height in meters) to canvas coordinates.
 */
export function projectPoint(p: Point3D, cam: CameraConfig): ScreenPoint {
  const z = p.z || 0;
  const panX = cam.panX || 0;
  const panY = cam.panY || 0;
  const zoom = cam.userZoom || 1.0;
  const effScale = cam.scale * zoom;
  const ox = cam.originX + panX;
  const oy = cam.originY + panY;

  if (cam.mode === "Top-Down") {
    // 2D orthographic top-down architectural projection
    return {
      x: ox + (p.x - 0.5) * effScale * 1.8,
      y: oy + (p.y - 0.5) * effScale * 1.8,
      depth: p.y,
    };
  }

  if (cam.mode === "Perspective") {
    // High-angle 3D facility perspective with depth foreshortening
    const normX = (p.x - 0.5) * 2.0;
    const normY = (p.y - 0.5) * 2.0;
    const fov = 2.8;
    const depth = fov + normY * 0.75;
    const depthFactor = fov / Math.max(0.8, depth);

    return {
      x: ox + (normX - normY * 0.35) * COS_ISO * effScale * depthFactor,
      y: oy + (normX * 0.35 + normY) * SIN_ISO * effScale * depthFactor * 1.1 - z * effScale * depthFactor * 0.85,
      depth: normY,
    };
  }

  if (cam.mode === "Agent-POV") {
    const tx = cam.targetX ?? 0.5;
    const ty = cam.targetY ?? 0.5;
    const heading = cam.targetHeading ?? 0;

    // Translate relative to robot
    const dx = p.x - tx;
    const dy = p.y - ty;

    // Rotate so robot's forward heading is UP
    const angle = heading - Math.PI / 2;
    const cosA = Math.cos(-angle);
    const sinA = Math.sin(-angle);

    const rotX = dx * cosA - dy * sinA;
    const rotY = dx * sinA + dy * cosA;

    // 3D perspective foreshortening from robot camera
    const camHeight = 0.20;
    const fov = 1.8;
    const depthY = rotY + 0.35;
    const depthFactor = depthY > 0.05 ? fov / (fov + depthY * 2.2) : 0.4;

    const screenX = ox + rotX * effScale * depthFactor * 3.5;
    const screenY = oy + (rotY * 2.2 - (z - camHeight) * 1.5) * effScale * depthFactor * 1.8;

    return {
      x: screenX,
      y: screenY,
      depth: rotY,
    };
  }

  // Standard True 2.5D Isometric (Reference Image 1)
  // Maps unit grid [0..1] x [0..1] to diamond isometric floor
  const normX = (p.x - 0.5) * 2.0; // [-1..1]
  const normY = (p.y - 0.5) * 2.0; // [-1..1]

  const screenX = ox + (normX - normY) * COS_ISO * effScale;
  const screenY = oy + (normX + normY) * SIN_ISO * effScale * 0.9 - z * effScale * 0.8;
  const depth = normX + normY;

  return {
    x: screenX,
    y: screenY,
    depth,
  };
}

/**
 * Draws an isometric 3D cuboid (racks, cardboard boxes, cargo pallets, AMRs)
 */
export function drawIsoBox(
  ctx: CanvasRenderingContext2D,
  center: Point3D,
  size: { width: number; length: number; height: number },
  colors: { top: string; left: string; right: string; stroke?: string },
  cam: CameraConfig
) {
  const halfW = size.width / 2;
  const halfL = size.length / 2;
  const h = size.height;
  const z = center.z || 0;

  // 8 vertices in 3D world space
  // Base 4 vertices (z)
  const p0 = projectPoint({ x: center.x - halfW, y: center.y - halfL, z }, cam); // Top/back
  const p1 = projectPoint({ x: center.x + halfW, y: center.y - halfL, z }, cam); // Right
  const p2 = projectPoint({ x: center.x + halfW, y: center.y + halfL, z }, cam); // Bottom/front
  const p3 = projectPoint({ x: center.x - halfW, y: center.y + halfL, z }, cam); // Left

  // Top 4 vertices (z + h)
  const t0 = projectPoint({ x: center.x - halfW, y: center.y - halfL, z: z + h }, cam);
  const t1 = projectPoint({ x: center.x + halfW, y: center.y - halfL, z: z + h }, cam);
  const t2 = projectPoint({ x: center.x + halfW, y: center.y + halfL, z: z + h }, cam);
  const t3 = projectPoint({ x: center.x - halfW, y: center.y + halfL, z: z + h }, cam);

  // 1. Left Vertical Face (p3 -> p2 -> t2 -> t3)
  ctx.beginPath();
  ctx.moveTo(p3.x, p3.y);
  ctx.lineTo(p2.x, p2.y);
  ctx.lineTo(t2.x, t2.y);
  ctx.lineTo(t3.x, t3.y);
  ctx.closePath();
  ctx.fillStyle = colors.left;
  ctx.fill();
  if (colors.stroke) {
    ctx.strokeStyle = colors.stroke;
    ctx.lineWidth = 1;
    ctx.stroke();
  }

  // 2. Right Vertical Face (p2 -> p1 -> t1 -> t2)
  ctx.beginPath();
  ctx.moveTo(p2.x, p2.y);
  ctx.lineTo(p1.x, p1.y);
  ctx.lineTo(t1.x, t1.y);
  ctx.lineTo(t2.x, t2.y);
  ctx.closePath();
  ctx.fillStyle = colors.right;
  ctx.fill();
  if (colors.stroke) {
    ctx.strokeStyle = colors.stroke;
    ctx.lineWidth = 1;
    ctx.stroke();
  }

  // 3. Top Horizontal Face (t0 -> t1 -> t2 -> t3)
  ctx.beginPath();
  ctx.moveTo(t0.x, t0.y);
  ctx.lineTo(t1.x, t1.y);
  ctx.lineTo(t2.x, t2.y);
  ctx.lineTo(t3.x, t3.y);
  ctx.closePath();
  ctx.fillStyle = colors.top;
  ctx.fill();
  if (colors.stroke) {
    ctx.strokeStyle = colors.stroke;
    ctx.lineWidth = 1;
    ctx.stroke();
  }
}
