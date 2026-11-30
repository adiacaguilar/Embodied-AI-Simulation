import * as THREE from "three";
import { describe, expect, it } from "vitest";
import type { GeomDescription } from "../types/messages";
import { applyBodyPoses, geometryFor, toQuaternion } from "./sceneBuilder";

const geom = (type: GeomDescription["type"], size: number[]): GeomDescription => ({
  name: "g", body: 0, type, size, pos: [0, 0, 0], quat: [1, 0, 0, 0], rgba: [1, 1, 1, 1], role: "static",
});

const extent = (g: THREE.BufferGeometry) => {
  g.computeBoundingBox();
  const v = new THREE.Vector3();
  g.boundingBox!.getSize(v);
  return [v.x, v.y, v.z].map((n) => Number(n.toFixed(4)));
};

describe("geometryFor", () => {
  it("uses MuJoCo half-sizes for boxes", () => {
    expect(extent(geometryFor(geom("box", [1, 2, 3]), [])!)).toEqual([2, 4, 6]);
  });

  it("aligns cylinders with MuJoCo's z axis", () => {
    expect(extent(geometryFor(geom("cylinder", [0.5, 1]), [])!)).toEqual([1, 1, 2]);
  });

  it("sizes infinite planes from the scene bounds", () => {
    expect(extent(geometryFor(geom("plane", [0, 0, 1]), [-10, 10, -5, 5])!)).toEqual([20, 10, 0]);
  });

  it("returns null for unsupported geoms", () => {
    expect(geometryFor(geom("other", [1]), [])).toBeNull();
  });
});

describe("poses", () => {
  it("converts (w, x, y, z) quaternions", () => {
    const q = toQuaternion([Math.SQRT1_2, 0, 0, Math.SQRT1_2]); // 90 deg about z
    const v = new THREE.Vector3(1, 0, 0).applyQuaternion(q);
    expect(v.x).toBeCloseTo(0);
    expect(v.y).toBeCloseTo(1);
  });

  it("applies streamed body poses starting at body 1", () => {
    const bodies = [new THREE.Group(), new THREE.Group()];
    applyBodyPoses(bodies, [1, 2, 3, 1, 0, 0, 0]);
    expect(bodies[1]!.position.toArray()).toEqual([1, 2, 3]);
    expect(bodies[0]!.position.toArray()).toEqual([0, 0, 0]);
  });
});
