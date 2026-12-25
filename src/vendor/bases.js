// Bip01 skeleton definitions and bind-pose builder (extracted from character-generator/bases.js).
import * as THREE from 'three';
import { BONE_INDEX, HUMAN3D_BONES } from './human3dMath.js';

export const BONES = HUMAN3D_BONES;
export const BONE = BONE_INDEX;

// Build the Bip01 skeleton for a set of (already reshaped) joint positions.
// All bones keep identity rest rotations, so local axes equal world axes in the bind pose.
export function buildSkeleton(joints) {
  const root = new THREE.Group();
  const bones = BONES.map((def) => {
    const b = new THREE.Bone();
    b.name = def.name;
    return b;
  });
  BONES.forEach((def, i) => {
    const j = joints[i];
    if (def.parent < 0) {
      bones[i].position.set(j[0], j[1], j[2]);
      root.add(bones[i]);
    } else {
      const p = joints[def.parent];
      bones[i].position.set(j[0] - p[0], j[1] - p[1], j[2] - p[2]);
      bones[def.parent].add(bones[i]);
    }
  });
  root.updateMatrixWorld(true);
  const skeleton = new THREE.Skeleton(bones);
  skeleton.calculateInverses();
  return { root, bones, skeleton };
}
