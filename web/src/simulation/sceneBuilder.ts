// Builds Three.js objects from the MuJoCo scene description. Every mesh corresponds to a geom
// in the compiled MuJoCo model; geoms are parented to per-body groups whose world poses are
// streamed from the physics engine. Coordinates stay in MuJoCo's Z-up frame.
import * as THREE from "three";
import type { GeomDescription, SceneDescription } from "../types/messages";

/** MuJoCo quaternion (w, x, y, z) → Three.js quaternion. */
export function toQuaternion(q: number[]): THREE.Quaternion {
  return new THREE.Quaternion(q[1] ?? 0, q[2] ?? 0, q[3] ?? 0, q[0] ?? 1);
}

/** Geometry for a MuJoCo geom (sizes are MuJoCo half-extents). Null for unsupported types. */
export function geometryFor(g: GeomDescription, bounds: number[]): THREE.BufferGeometry | null {
  const [a = 0, b = 0, c = 0] = g.size;
  switch (g.type) {
    case "box":
      return new THREE.BoxGeometry(2 * a, 2 * b, 2 * c);
    case "sphere":
      return new THREE.SphereGeometry(a, 32, 16);
    case "ellipsoid": {
      const geo = new THREE.SphereGeometry(1, 32, 16);
      geo.scale(a, b, c);
      return geo;
    }
    case "cylinder": {
      // Three.js cylinders run along +Y; MuJoCo's along +Z.
      const geo = new THREE.CylinderGeometry(a, a, 2 * b, 40);
      geo.rotateX(Math.PI / 2);
      return geo;
    }
    case "capsule": {
      const geo = new THREE.CapsuleGeometry(a, 2 * b, 8, 24);
      geo.rotateX(Math.PI / 2);
      return geo;
    }
    case "plane": {
      const w = a > 0 ? 2 * a : (bounds[1] ?? 10) - (bounds[0] ?? -10);
      const h = b > 0 ? 2 * b : (bounds[3] ?? 10) - (bounds[2] ?? -10);
      return new THREE.PlaneGeometry(w, h);
    }
    default:
      return null;
  }
}

function floorTexture(size: number): THREE.CanvasTexture {
  const px = 64;
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = px * 4;
  const ctx = canvas.getContext("2d")!;
  ctx.fillStyle = "#8d939b";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = "rgba(40,44,52,0.35)";
  ctx.lineWidth = 2;
  for (let i = 0; i <= 4; i++) {
    ctx.beginPath();
    ctx.moveTo(i * px, 0);
    ctx.lineTo(i * px, canvas.height);
    ctx.moveTo(0, i * px);
    ctx.lineTo(canvas.width, i * px);
    ctx.stroke();
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(size / 4, size / 4); // one canvas = 4 m, so grid lines every metre
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;
  return tex;
}

function materialFor(g: GeomDescription): THREE.Material {
  const [r = 1, gg = 1, b = 1, alpha = 1] = g.rgba;
  const color = new THREE.Color().setRGB(r, gg, b, THREE.SRGBColorSpace);
  if (g.role === "floor") {
    return new THREE.MeshStandardMaterial({
      map: floorTexture(2 * (g.size[0] ?? 10)),
      roughness: 0.92,
      metalness: 0.0,
    });
  }
  if (g.role === "target") {
    return new THREE.MeshStandardMaterial({
      color,
      transparent: true,
      opacity: Math.max(alpha, 0.35),
      emissive: color,
      emissiveIntensity: 0.35,
      depthWrite: false,
    });
  }
  return new THREE.MeshStandardMaterial({
    color,
    transparent: alpha < 1,
    opacity: alpha,
    roughness: g.role === "robot" ? 0.45 : g.role === "static" ? 0.85 : 0.6,
    metalness: g.role === "robot" ? 0.25 : 0.05,
  });
}

export interface BuiltScene {
  root: THREE.Group;
  bodies: THREE.Group[]; // index = MuJoCo body id (0 = world)
  targets: Map<string, THREE.Mesh>;
  robotMeshes: THREE.Mesh[];
}

export function buildScene(scene: SceneDescription): BuiltScene {
  const root = new THREE.Group();
  root.name = scene.model_name;
  const bodies = scene.bodies.map((name) => {
    const g = new THREE.Group();
    g.name = name;
    root.add(g);
    return g;
  });
  const targets = new Map<string, THREE.Mesh>();
  const robotMeshes: THREE.Mesh[] = [];
  for (const g of scene.geoms) {
    const geometry = geometryFor(g, scene.bounds);
    const parent = bodies[g.body];
    if (!geometry || !parent) continue;
    const mesh = new THREE.Mesh(geometry, materialFor(g));
    mesh.name = g.name;
    mesh.position.set(g.pos[0] ?? 0, g.pos[1] ?? 0, g.pos[2] ?? 0);
    mesh.quaternion.copy(toQuaternion(g.quat));
    mesh.castShadow = g.role !== "floor" && g.role !== "target";
    mesh.receiveShadow = g.role !== "target";
    mesh.userData.role = g.role;
    if (g.role === "target") {
      targets.set(g.name, mesh);
      mesh.renderOrder = 1;
    }
    if (g.role === "robot") robotMeshes.push(mesh);
    if (g.type !== "plane" && g.role !== "target") {
      const edges = new THREE.LineSegments(
        new THREE.EdgesGeometry(geometry, 30),
        new THREE.LineBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.18 }),
      );
      mesh.add(edges);
    }
    // A marker on each wheel makes wheel rotation (joint state) visible.
    if (g.role === "robot" && g.type === "cylinder" && g.name.includes("wheel")) {
      const marker = new THREE.Mesh(
        new THREE.BoxGeometry((g.size[0] ?? 0.05) * 1.2, 0.012, 0.02),
        new THREE.MeshStandardMaterial({ color: 0xf2f2f2 }),
      );
      marker.position.set(0, 0, (g.size[1] ?? 0.02) + 0.001);
      mesh.add(marker);
    }
    parent.add(mesh);
  }
  return { root, bodies, targets, robotMeshes };
}

/** Apply streamed body poses ([x,y,z,qw,qx,qy,qz] per body from body 1). */
export function applyBodyPoses(bodies: THREE.Group[], flat: number[]): void {
  for (let b = 1; b < bodies.length; b++) {
    const o = (b - 1) * 7;
    const group = bodies[b];
    if (!group || o + 6 >= flat.length) continue;
    group.position.set(flat[o]!, flat[o + 1]!, flat[o + 2]!);
    group.quaternion.set(flat[o + 4]!, flat[o + 5]!, flat[o + 6]!, flat[o + 3]!);
  }
}
