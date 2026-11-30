// Imperative Three.js renderer for the lab. React owns the DOM element; this class owns the
// WebGL scene and is updated directly from streamed frames (no React re-render per frame).
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import type { SceneDescription, StateMessage } from "../types/messages";
import { applyBodyPoses, buildScene, type BuiltScene } from "./sceneBuilder";

export type CameraMode = "orbit" | "follow" | "top";

export interface Overlays {
  rays: boolean;
  trajectory: boolean;
  path: boolean;
  memory: boolean;
}

const MAX_TRAJ = 20000;
const MAX_MAP_CELLS = 12000;

export class LabRenderer {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene = new THREE.Scene();
  readonly camera = new THREE.PerspectiveCamera(45, 1, 0.05, 200);
  readonly controls: OrbitControls;
  cameraMode: CameraMode = "orbit";
  overlays: Overlays = { rays: true, trajectory: true, path: true, memory: false };

  private built: BuiltScene | null = null;
  private sceneDesc: SceneDescription | null = null;
  private frame: StateMessage | null = null;
  private raf = 0;
  private readonly resizeObserver: ResizeObserver;

  private readonly rays: THREE.LineSegments;
  private readonly rayHits: THREE.InstancedMesh;
  private readonly trajectory: THREE.Line;
  private readonly pathLine: THREE.Line;
  private readonly memory: THREE.InstancedMesh;
  private readonly goal = new THREE.Group();
  private readonly goalBeam: THREE.Mesh;
  private readonly goalRing: THREE.Mesh;
  private readonly sun: THREE.DirectionalLight;
  private readonly tmpMatrix = new THREE.Matrix4();
  private readonly lastRobot = new THREE.Vector3();
  private trajectoryCount = 0;

  constructor(private readonly container: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    container.appendChild(this.renderer.domElement);

    this.scene.background = new THREE.Color(0x0e1117);
    this.scene.fog = new THREE.Fog(0x0e1117, 40, 90);
    this.camera.up.set(0, 0, 1); // MuJoCo is Z-up
    this.camera.position.set(-13, -17, 17);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.maxPolarAngle = Math.PI * 0.495;
    this.controls.minDistance = 1;
    this.controls.maxDistance = 70;
    this.controls.target.set(0, 0, 0);

    // Lighting: sky/ground fill + a shadow-casting key light + soft ambient.
    this.scene.add(new THREE.HemisphereLight(0xdde6ff, 0x3a3326, 1.2));
    this.scene.add(new THREE.AmbientLight(0xffffff, 0.25));
    this.sun = new THREE.DirectionalLight(0xffffff, 2.2);
    this.sun.position.set(8, 6, 22);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(4096, 4096);
    const sc = this.sun.shadow.camera;
    sc.left = sc.bottom = -15;
    sc.right = sc.top = 15;
    sc.near = 1;
    sc.far = 60;
    this.sun.shadow.bias = -0.0004;
    this.sun.shadow.normalBias = 0.02;
    this.scene.add(this.sun);

    // Sensor rays (one segment per rangefinder) and hit markers.
    const rayGeo = new THREE.BufferGeometry();
    rayGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(64 * 6), 3));
    rayGeo.setAttribute("color", new THREE.BufferAttribute(new Float32Array(64 * 6), 3));
    this.rays = new THREE.LineSegments(
      rayGeo,
      new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.9 }),
    );
    this.rays.frustumCulled = false;
    this.scene.add(this.rays);
    this.rayHits = new THREE.InstancedMesh(
      new THREE.SphereGeometry(0.045, 12, 8),
      new THREE.MeshBasicMaterial({ color: 0xff5050 }),
      64,
    );
    this.rayHits.count = 0;
    this.rayHits.frustumCulled = false;
    this.scene.add(this.rayHits);

    // Trajectory of the robot (accumulates for the current episode).
    const trajGeo = new THREE.BufferGeometry();
    trajGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(MAX_TRAJ * 3), 3));
    trajGeo.setDrawRange(0, 0);
    this.trajectory = new THREE.Line(trajGeo, new THREE.LineBasicMaterial({ color: 0xa78bfa }));
    this.trajectory.frustumCulled = false;
    this.scene.add(this.trajectory);

    // Planned path (MemoryExplorerAgent).
    const pathGeo = new THREE.BufferGeometry();
    pathGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(4000 * 3), 3));
    pathGeo.setDrawRange(0, 0);
    this.pathLine = new THREE.Line(
      pathGeo,
      new THREE.LineDashedMaterial({ color: 0xffd23f, dashSize: 0.25, gapSize: 0.15 }),
    );
    this.pathLine.frustumCulled = false;
    this.scene.add(this.pathLine);

    // Agent memory: occupied cells of its occupancy grid.
    this.memory = new THREE.InstancedMesh(
      new THREE.BoxGeometry(0.18, 0.18, 0.04),
      new THREE.MeshBasicMaterial({ color: 0xff3fa4, transparent: true, opacity: 0.55 }),
      MAX_MAP_CELLS,
    );
    this.memory.count = 0;
    this.memory.frustumCulled = false;
    this.scene.add(this.memory);

    // Goal marker: pulsing ring + light beam.
    this.goalRing = new THREE.Mesh(
      new THREE.RingGeometry(0.55, 0.68, 48),
      new THREE.MeshBasicMaterial({ color: 0x3dff8c, transparent: true, opacity: 0.9, side: THREE.DoubleSide }),
    );
    this.goalRing.position.z = 0.01;
    this.goalBeam = new THREE.Mesh(
      new THREE.CylinderGeometry(0.08, 0.08, 3, 16, 1, true).rotateX(Math.PI / 2),
      new THREE.MeshBasicMaterial({ color: 0x3dff8c, transparent: true, opacity: 0.35, depthWrite: false }),
    );
    this.goalBeam.position.z = 1.5;
    this.goal.add(this.goalRing, this.goalBeam);
    this.scene.add(this.goal);

    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(container);
    this.resize();
    this.loop();
  }

  setScene(desc: SceneDescription): void {
    if (this.built) {
      this.scene.remove(this.built.root);
      this.built.root.traverse((o) => {
        if (o instanceof THREE.Mesh || o instanceof THREE.LineSegments) {
          o.geometry.dispose();
          const mats = Array.isArray(o.material) ? o.material : [o.material];
          mats.forEach((m: THREE.Material) => m.dispose());
        }
      });
    }
    this.sceneDesc = desc;
    this.built = buildScene(desc);
    this.scene.add(this.built.root);
    this.resetTrajectory();
    this.frame = null;
  }

  resetTrajectory(): void {
    this.trajectoryCount = 0;
    this.trajectory.geometry.setDrawRange(0, 0);
  }

  /** Sync the trajectory line with the store (incremental while the episode grows). */
  setTrajectory(points: [number, number][]): void {
    const pos = this.trajectory.geometry.getAttribute("position") as THREE.BufferAttribute;
    const n = Math.min(points.length, MAX_TRAJ);
    const start = points.length - n;
    const from = n >= this.trajectoryCount && n < MAX_TRAJ ? this.trajectoryCount : 0;
    for (let i = from; i < n; i++) {
      const p = points[start + i]!;
      pos.setXYZ(i, p[0], p[1], 0.015);
    }
    if (from < n || n === 0) pos.needsUpdate = true;
    this.trajectoryCount = n;
    this.trajectory.geometry.setDrawRange(0, n);
  }

  setPath(points: [number, number][]): void {
    const pos = this.pathLine.geometry.getAttribute("position") as THREE.BufferAttribute;
    const n = Math.min(points.length, pos.count);
    for (let i = 0; i < n; i++) pos.setXYZ(i, points[i]![0], points[i]![1], 0.03);
    pos.needsUpdate = true;
    this.pathLine.geometry.setDrawRange(0, n);
    this.pathLine.computeLineDistances();
  }

  setMemory(cells: [number, number][]): void {
    const n = Math.min(cells.length, MAX_MAP_CELLS);
    for (let i = 0; i < n; i++) {
      this.tmpMatrix.makeTranslation(cells[i]![0], cells[i]![1], 0.02);
      this.memory.setMatrixAt(i, this.tmpMatrix);
    }
    this.memory.count = n;
    this.memory.instanceMatrix.needsUpdate = true;
  }

  setFrame(frame: StateMessage): void {
    this.frame = frame;
  }

  setCameraMode(mode: CameraMode): void {
    this.cameraMode = mode;
    if (mode === "top") {
      this.controls.target.set(0, 0, 0);
      this.camera.position.set(0, -0.01, 30);
    } else if (mode === "orbit") {
      this.controls.target.set(0, 0, 0);
      this.camera.position.set(-13, -17, 17);
    } else if (this.frame) {
      const r = this.frame.robot;
      this.controls.target.set(r.x, r.y, 0.2);
      this.camera.position.set(r.x - 3.5 * Math.cos(r.yaw), r.y - 3.5 * Math.sin(r.yaw), 2.6);
    }
  }

  private applyFrame(): void {
    const f = this.frame;
    const desc = this.sceneDesc;
    if (!f || !desc || !this.built) return;
    applyBodyPoses(this.built.bodies, f.bodies);

    // Collision feedback: chassis glows red while in contact.
    for (const m of this.built.robotMeshes) {
      const mat = m.material as THREE.MeshStandardMaterial;
      if (m.name === "robot_chassis") {
        mat.emissive.setHex(f.collision.in_contact ? 0xff1a1a : 0x000000);
        mat.emissiveIntensity = f.collision.in_contact ? 0.9 : 0;
      }
    }

    // Goal: highlight the active target zone.
    for (const [name, mesh] of this.built.targets) {
      const mat = mesh.material as THREE.MeshStandardMaterial;
      const active = name === f.episode.goal;
      mat.opacity = active ? 0.75 : 0.18;
      mat.emissiveIntensity = active ? 0.9 : 0.1;
    }
    this.goal.position.set(f.episode.goal_x, f.episode.goal_y, 0);
    const s = 1 + 0.08 * Math.sin(performance.now() / 250);
    this.goalRing.scale.set(s, s, 1);
    const success = f.episode.status === "success";
    (this.goalRing.material as THREE.MeshBasicMaterial).color.setHex(success ? 0xffffff : 0x3dff8c);

    // Sensor rays from the sensor origin, in the robot's frame.
    const r = f.robot;
    const z = r.z + desc.sensors.origin_height;
    const pos = this.rays.geometry.getAttribute("position") as THREE.BufferAttribute;
    const col = this.rays.geometry.getAttribute("color") as THREE.BufferAttribute;
    let hits = 0;
    const max = desc.sensors.max_range;
    desc.sensors.angles.forEach((a, i) => {
      const d = f.ranges[i] ?? max;
      const h = r.yaw + a;
      pos.setXYZ(2 * i, r.x, r.y, z);
      pos.setXYZ(2 * i + 1, r.x + d * Math.cos(h), r.y + d * Math.sin(h), z);
      const t = Math.min(1, d / max);
      const near = new THREE.Color().setHSL(0.0 + 0.5 * t, 0.95, 0.55);
      col.setXYZ(2 * i, near.r, near.g, near.b);
      col.setXYZ(2 * i + 1, near.r, near.g, near.b);
      if (d < max * 0.999) {
        this.tmpMatrix.makeTranslation(r.x + d * Math.cos(h), r.y + d * Math.sin(h), z);
        this.rayHits.setMatrixAt(hits++, this.tmpMatrix);
      }
    });
    this.rays.geometry.setDrawRange(0, desc.sensors.angles.length * 2);
    pos.needsUpdate = col.needsUpdate = true;
    this.rayHits.count = hits;
    this.rayHits.instanceMatrix.needsUpdate = true;

    // Follow camera keeps its offset relative to the robot.
    if (this.cameraMode === "follow") {
      const delta = new THREE.Vector3(r.x, r.y, 0.2).sub(this.lastRobot);
      this.camera.position.add(delta);
      this.controls.target.add(delta);
    }
    this.lastRobot.set(r.x, r.y, 0.2);
  }

  private loop = (): void => {
    this.raf = requestAnimationFrame(this.loop);
    this.applyFrame();
    this.rays.visible = this.rayHits.visible = this.overlays.rays;
    this.trajectory.visible = this.overlays.trajectory;
    this.pathLine.visible = this.overlays.path;
    this.memory.visible = this.overlays.memory;
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  };

  private resize(): void {
    const w = this.container.clientWidth || 1;
    const h = this.container.clientHeight || 1;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  get trajectoryLength(): number {
    return this.trajectoryCount;
  }

  dispose(): void {
    cancelAnimationFrame(this.raf);
    this.resizeObserver.disconnect();
    this.controls.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}
