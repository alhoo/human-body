// What the controller needs to know about an actor, as plain arrays: its joints, its skin and the shoes on it, what each part weighs.
// Everything is in the world frame of the actor standing as it was built, metres. measure.js takes it from there.

import * as THREE from 'three';
import { weighBody } from '../bodyMass.js';
import { BONE, BONES } from '../vendor/bases.js';

/** The one of the 22 moving bones that a helper or finger bone of the rig goes with. */
function coarseBone(name) {
  if (BONE[name] !== undefined) return BONE[name];
  const side = /left/.test(name) ? 'L' : 'R';
  const on = /_hand_/.test(name) ? 'Hand' : /_elbow/.test(name) ? 'Forearm' : /_arm_twist/.test(name) ? 'UpperArm' : /_leg_twist/.test(name) ? 'Thigh' : /_knee_twist/.test(name) ? 'Calf' : null;
  return on ? BONE[`Bip01_${side}_${on}`] : BONE.Bip01_Head;
}

/** Places the actor at its true size, stands it as built and reads it. */
export function readBody(actor) {
  const { character, root } = actor, { human, host, rest, meshes, group } = character;
  root.scale.setScalar(1 / actor.scaleFactor);
  group.position.set(0, 0, 0);
  group.quaternion.identity();
  for (const b of Object.values(human.byName)) b.quaternion.identity();
  human.byName.Bip01_Pelvis.position.set(...human.joints[0]);
  human.solve();
  // not updateWorldMatrix: a skinned mesh, such as the shoes, only keeps its binding right through this one
  root.updateWorldMatrix(true, false);
  root.updateMatrixWorld(true);
  const toWorld = human.root.matrixWorld, v = new THREE.Vector3();
  const joints = human.joints.map((j) => v.set(...j).applyMatrix4(toWorld).toArray());

  const shoes = (character.garments ?? []).find((m) => m.name === 'shoes');
  const nSkin = rest.positions.length / 3, nShoe = shoes ? shoes.geometry.getAttribute('position').count : 0, n = nSkin + nShoe;
  const verts = new Float32Array(n * 3), vbones = new Uint8Array(n * 4).fill(BONE.Bip01_Head), vweights = new Float32Array(n * 4), tris = [];
  for (let i = 0; i < nSkin; i++) {
    v.fromArray(rest.positions, i * 3).applyMatrix4(toWorld).toArray(verts, i * 3);
    vweights[i * 4] = 1;
  }
  // the skin as the wardrobe and the scales see it, with its 22-bone weights, put back where each point came from
  const faceSource = meshes.head.userData.source;
  for (const [part, source] of [[host.body, character._trunkSource], [host.head, faceSource]]) {
    for (let i = 0; i < source.length; i++) {
      const to = source[i] * 4;
      for (let k = 0; k < 4; k++) { vbones[to + k] = part.skinIndex[i * 4 + k]; vweights[to + k] = part.skinWeight[i * 4 + k]; }
    }
    const I = part.indices;
    for (let t = 0; t < I.length; t += 3) if (I[t] < source.length && I[t + 1] < source.length && I[t + 2] < source.length) tris.push(source[I[t]], source[I[t + 1]], source[I[t + 2]]);
  }
  if (shoes) {
    const g = shoes.geometry, si = g.getAttribute('skinIndex'), sw = g.getAttribute('skinWeight'), bones = shoes.skeleton.bones;
    for (let i = 0; i < nShoe; i++) {
      const o = nSkin + i;
      shoes.getVertexPosition(i, v).applyMatrix4(shoes.matrixWorld).toArray(verts, o * 3);
      for (let k = 0; k < 4; k++) { vbones[o * 4 + k] = coarseBone(bones[si.getComponent(i, k)].name); vweights[o * 4 + k] = sw.getComponent(i, k); }
    }
    const I = g.index?.array ?? [...Array(nShoe).keys()];
    for (const i of I) tris.push(nSkin + i);
  }

  // which way the palms face: across the knuckles from where the fingers go
  const hands = {};
  for (const [s, side, g] of [['l', 'left', 1], ['r', 'right', -1]]) {
    const at = (name) => human.byName[name].getWorldPosition(new THREE.Vector3());
    const wrist = at(`Bip01_${s.toUpperCase()}_Hand`), from = (finger) => at(`${side}_hand_${finger}_1`).sub(wrist);
    const along = from('middle').normalize(), normal = from('index').cross(from('pinky')).multiplyScalar(-g);
    normal.addScaledVector(along, -normal.dot(along)).normalize();
    hands[s] = { along: along.toArray(), normal: normal.toArray() };
  }

  // weighBody works in the frame of the rest pose
  const mass = weighBody(character).parts.map((p) => ({ bone: p.bone, mass: p.mass, centre: v.set(...p.centre).applyMatrix4(toWorld).toArray() }));
  const { age, bmi, height, weight, sex, kind } = character.person;
  return { person: { age, bmi, height, weight, sex, kind }, limits: actor.limits, joints, parents: BONES.map((b) => b.parent), verts, vbones, vweights, tris: Uint32Array.from(tris), nSkin, hands, mass };
}
