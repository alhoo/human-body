// Moves the anatomy with the skeleton of a generated body.
//
//   const move = rigAnatomy(people.rig, inside, built);   // inside: fitAnatomy(...), built: buildRig(rig, inside.rest.joints)
//   // pose the 22 Bip01 bones, built.solve(), then
//   move.solve();                                         // move.skeleton drives a THREE.SkinnedMesh with move.attributes
//
// Bones of the body that the animation skeleton does not have get their movement here:
//   ulna and radius   the ulna only bends; when the palm turns, the radius rolls with the hand while its head spins at the elbow
//   kneecap           goes round the end of the thigh bone, as far as its tendon to the shin asks
//   shoulder blade    turns up by a third of the arm's lift beyond 30 degrees (scapulohumeral rhythm, 2 : 1), about the socket
//   24 vertebrae      each turns a little: the bend between two animation bones is spread over the vertebrae between them
//   ribs              hang from their vertebra behind and from the breastbone in front
//   long bones        turn about the middle of their own joint heads, found from the bone's surface; the animation joints lie up to
//                     2 cm beside them, which would pull the thigh bone out of its socket when sitting
// Soft tissue follows the bones close to it and the skin, whichever is nearer.

import * as THREE from 'three';
import { clamp } from './vendor/geometry.js';
import { twistOf } from './rig.js';

const DEG = Math.PI / 180, V = (a) => new THREE.Vector3(a[0], a[1], a[2]);
const BLADE = 1 / 3, SET = 30 * DEG;

/**
 * Middle of the ball (or, with `axis`, of the cylinder) that the points lie on: least squares, three times, each time without the
 * points that fit worst.
 */
function ball(points, axis = null) {
  let q = points; if (q.length < 8) return null;
  const c0 = q.reduce((t, p) => t.add(p), new THREE.Vector3()).multiplyScalar(1 / q.length); let c = null;
  for (let round = 0; round < 4; round++) {
    // |p|^2 = 2 p.c + (r^2 - |c|^2), p and c relative to c0 and without their part along the axis
    const A = Array.from({ length: 4 }, () => new Float64Array(5)), row = (p) => { const d = p.clone().sub(c0); if (axis) d.addScaledVector(axis, -d.dot(axis)); return d; };
    for (const p of q) { const d = row(p), x = [2 * d.x, 2 * d.y, 2 * d.z, 1, d.lengthSq()]; for (let i = 0; i < 4; i++) for (let j = 0; j < 5; j++) A[i][j] += x[i] * x[j]; }
    if (axis) { const g = [axis.x, axis.y, axis.z]; for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) A[i][j] += g[i] * g[j]; } else for (let i = 0; i < 3; i++) A[i][i] += 1e-9;
    for (let i = 0; i < 4; i++) { let p = i; for (let k = i + 1; k < 4; k++) if (Math.abs(A[k][i]) > Math.abs(A[p][i])) p = k; [A[i], A[p]] = [A[p], A[i]]; if (Math.abs(A[i][i]) < 1e-14) return null; for (let k = 0; k < 4; k++) if (k !== i) { const f = A[k][i] / A[i][i]; for (let j = i; j < 5; j++) A[k][j] -= f * A[i][j]; } }
    c = new THREE.Vector3(A[0][4] / A[0][0], A[1][4] / A[1][1], A[2][4] / A[2][2]); const r = Math.sqrt(Math.max(1e-9, A[3][4] / A[3][3] + c.lengthSq())), off = q.map((p) => Math.abs(row(p).distanceTo(c) - r)), limit = [...off].sort((x, y) => x - y)[Math.floor(q.length * 0.8)];
    c.radius = r; c.error = limit; if (q.length > 24) q = q.filter((_, i) => off[i] <= limit);
  }
  const out = c.clone().add(c0); out.radius = c.radius; out.error = c.error; return out;
}

export function rigAnatomy(rig, inside, built) {
  const { anatomy: a, positions } = inside, J = inside.rest.joints, at = (j) => V(J[rig.joints.indexOf(j)]), n = a.controls + a.bones.length, extra = (name) => a.controls + a.bones.indexOf(name);
  // animation bone of each control of the skin
  const slot = new Int32Array(a.controls).fill(-1); for (let i = 0; i < rig.from.length; i++) if (slot[rig.from[i]] < 0 && rig.skinWeight[i] > 0) slot[rig.from[i]] = rig.skinIndex[i];
  const bones = Array.from({ length: n }, (_, i) => { const b = new THREE.Bone(); b.name = i < a.controls ? `#${i}` : a.bones[i - a.controls]; b.matrixAutoUpdate = b.matrixWorldAutoUpdate = false; return b; });
  const skeleton = new THREE.Skeleton(bones, bones.map(() => new THREE.Matrix4())), M = bones.map((b) => b.matrixWorld), byName = built.byName, inverse = built.skeleton.boneInverses, index = Object.fromEntries(rig.names.map((x, i) => [x, i]));
  /** Movement of an animation bone from its place at rest, in the frame of the character. */
  const root = new THREE.Matrix4(), moved = (name, out) => out.multiplyMatrices(root, byName[name].matrixWorld).multiply(inverse[index[name]]);
  /** Mean of the points of one bone of the anatomy for which `far` (a coordinate along the bone) is within `depth` of its end. */
  const end = (bone, dir, depth) => {
    const k = extra(bone), pts = []; let top = -Infinity;
    for (let v = 0; v < a.count; v++) if (a.boneIndex[v * 4] === k && a.boneShare[v * 4] === 255) { const p = V([positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2]]), d = p.dot(dir); pts.push([d, p]); top = Math.max(top, d); }
    const c = new THREE.Vector3(); let m = 0; for (const [d, p] of pts) if (d > top - depth) { c.add(p); m++; } return c.multiplyScalar(1 / Math.max(1, m));
  };
  // rigid points of each bone of the anatomy, for finding joints
  const points = new Map(); for (let v = 0; v < a.count; v++) if (a.boneShare[v * 4] === 255 && a.fixed[v]) { const k = a.boneIndex[v * 4]; if (!points.has(k)) points.set(k, []); points.get(k).push(V([positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2]])); }
  const near = (bone, other, reach) => { // points of `bone` within reach of `other`
    const q = points.get(extra(other)), box = new THREE.Box3().setFromPoints(q).expandByScalar(reach); return points.get(extra(bone)).filter((p) => box.containsPoint(p) && q.some((o) => o.distanceToSquared(p) < reach * reach));
  };
  const sides = ['left', 'right'].map((side) => {
    const S = side === 'left' ? 'L' : 'R', s = side === 'left' ? 1 : -1, elbow = at(`${side}_elbow`), wrist = at(`${side}_hand`), along = wrist.clone().sub(elbow).normalize(), back = along.clone().negate(), axis = V(rig.axes[rig.joints.indexOf(`${side}_elbow`)]);
    const b = (x) => `${side}_${x}`, down = at(b('foot')).sub(at(b('knee'))).normalize(), across = new THREE.Vector3(1, 0, 0);
    const distal = (bone, dir, depth) => { const q = points.get(extra(b(bone))), e = Math.max(...q.map((p) => p.dot(dir))); return q.filter((p) => p.dot(dir) > e - depth); };
    // hip: the head of the thigh bone in its socket. Shoulder: the head of the humerus above and inwards of the shaft
    const hip = ball(near(b('femur'), 'hips', 0.006)), upper = elbow.clone().sub(at(b('arm'))).normalize(), touch = near(b('humerus'), b('scapula'), 0.008), spot = touch.reduce((t, p) => t.add(p), new THREE.Vector3()).multiplyScalar(1 / Math.max(1, touch.length));
    const shoulder = ball(points.get(extra(b('humerus'))).filter((p) => p.distanceTo(spot) < 0.024));
    // knee: the rounded back of the condyles, about the axis across the body; the kneecap goes round the same axis. Elbow: the
    // pulley at the end of the humerus, where ulna and radius touch it
    const condyles = distal('femur', down, 0.045), mid = condyles.reduce((t, p) => t + p.z, 0) / condyles.length, knee = ball(condyles.filter((p) => p.z < mid + 0.004 && p.dot(down) > Math.max(...condyles.map((x) => x.dot(down))) - 0.034), across), bend = ball([...near(b('humerus'), b('ulna'), 0.005), ...near(b('humerus'), b('radius'), 0.006)], new THREE.Vector3(0, 0, 1).cross(upper).normalize());
    if (knee) knee.x = at(b('knee')).x;
    const apex = distal('patella', down, 0.004).reduce((t, p, _, q) => t.addScaledVector(p, 1 / q.length), new THREE.Vector3()), shins = points.get(extra(b('tibia'))).filter((p) => { const d = p.clone().sub(apex); return Math.abs(d.x) < 0.015 && d.dot(down) > 0.03 && d.dot(down) < 0.055; }), tubercle = shins.length ? shins.reduce((t, p) => (p.z > t.z ? p : t)) : apex.clone().addScaledVector(down, 0.045);
    const sane = (c, joint, far) => (c && c.distanceTo(at(b(joint))) < far ? c : at(b(joint)));
    return { side, S, elbow, wrist, axis, hip: sane(hip, 'leg', 0.04), shoulder: sane(shoulder, 'arm', 0.04), kneeAt: sane(knee, 'knee', 0.04), apex, tubercle, bend: sane(bend, 'elbow', 0.03), ankle: at(b('foot')),  radiusHead: end(`${side}_radius`, back, 0.012), radiusEnd: end(`${side}_radius`, along, 0.012), ulnaEnd: end(`${side}_ulna`, along, 0.010),
      upper, blade: new THREE.Vector3(-Math.sin(35 * DEG), 0, s * Math.cos(35 * DEG)) };
  });
  // vertebrae: middle of each at rest, and the turn it takes from the animation bones
  const names = a.bones.filter((x) => /^[CTL]\d+$/.test(x)).reverse(), sum = new Map(names.map((x) => [extra(x), [new THREE.Vector3(), 0]]));
  for (let v = 0; v < a.count; v++) { const e = sum.get(a.boneIndex[v * 4]); if (e && a.boneShare[v * 4] === 255) { e[0].add(V([positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2]])); e[1]++; } }
  // the bodies of the vertebrae lie in front of their middle; the bend is taken about points a little forward of it
  const middle = names.map((x) => { const [c, m] = sum.get(extra(x)); return c.multiplyScalar(1 / Math.max(1, m)).add(new THREE.Vector3(0, 0, 0.012)); });
  const y = (j) => at(j).y, H = Object.fromEntries(names.map((x, i) => [x, middle[i].y])), keys = [
    [H.L5 - 0.03, 'Bip01_Pelvis'], [(y('spine_1') + y('spine_2')) / 2, 'Bip01_Spine'], [(y('spine_2') + y('spine_3')) / 2, 'Bip01_Spine1'], [H.T9, 'Bip01_Spine2'], [H.T1, 'Bip01_Spine2'], [H.C4, 'Bip01_Neck'], [H.C1, 'Bip01_Head'],
  ].sort((p, q) => p[0] - q[0]);
  const share = middle.map((c) => { let i = 0; while (i < keys.length - 2 && keys[i + 1][0] < c.y) i++; return [keys[i][1], keys[i + 1][1], clamp((c.y - keys[i][0]) / (keys[i + 1][0] - keys[i][0]), 0, 1)]; });
  const base = middle[0].clone().add(new THREE.Vector3(0, -0.02, -0.005)), hold = names.indexOf('T5'), topAt = middle[middle.length - 1];

  const q = new THREE.Quaternion(), r = new THREE.Quaternion(), t = new THREE.Vector3(), u = new THREE.Vector3(), w = new THREE.Vector3(), one = new THREE.Vector3(1, 1, 1), A = new THREE.Matrix4(), B = new THREE.Matrix4(), turn = new Map();
  /** Turn by `q` about the point `p`, as a matrix. */
  const about = (p, rot, out) => { t.copy(p).applyQuaternion(rot).negate().add(p); return out.compose(t, rot, one); };
  /** Carry the bone from where `N` puts it so that its point p goes to P and the direction to its point q becomes that to Q. */
  const strut = (N, p, P, q_, Q, out) => {
    const x = p.clone().applyMatrix4(N), y1 = q_.clone().applyMatrix4(N).sub(x).normalize(), y2 = Q.clone().sub(P).normalize(), g = new THREE.Quaternion().setFromUnitVectors(y1, y2);
    return out.multiplyMatrices(new THREE.Matrix4().compose(x.negate().applyQuaternion(g).add(P), g, one), N);
  };
  /** `s` times the turn of `rot`; s may be above 1. */
  const bent = (rot, s, out) => { const g = rot.w < 0 ? -1 : 1, l = Math.hypot(rot.x, rot.y, rot.z) * g, h = Math.atan2(Math.abs(l), rot.w * g) * s; if (Math.abs(l) < 1e-9) return out.identity(); const f = Math.sin(h) / l; return out.set(rot.x * f, rot.y * f, rot.z * f, Math.cos(h)); };
  const rotation = (name) => { if (!turn.has(name)) turn.set(name, new THREE.Quaternion()); return turn.get(name); };

  /** Put the skeleton back into the pose it was built in. */
  function rest() {
    for (const bone of built.skeleton.bones) { const k = built.skeleton.bones.indexOf(bone), up = built.skeleton.bones.indexOf(bone.parent); A.copy(inverse[k]).invert(); if (up >= 0) A.premultiply(inverse[up]); A.decompose(bone.position, bone.quaternion, bone.scale); }
  }

  function solve() {
    built.root.updateWorldMatrix(true, true);
    root.copy(built.root.parent ? built.root.parent.matrixWorld : new THREE.Matrix4()).invert(); // positions are given in the frame of the character
    for (let d = 0; d < a.controls; d++) if (slot[d] >= 0) moved(rig.names[slot[d]], M[d]);
    for (const c of sides) {
      const m = (x) => M[extra(`${c.side}_${x}`)];
      moved(`Bip01_${c.S}_Hand`, m('hand')); moved(`Bip01_${c.S}_Clavicle`, m('clavicle')); moved('Bip01_Pelvis', M[extra('hips')]);
      const arm = moved(`Bip01_${c.S}_UpperArm`, new THREE.Matrix4()), thigh = moved(`Bip01_${c.S}_Thigh`, new THREE.Matrix4()), shin = moved(`Bip01_${c.S}_Calf`, new THREE.Matrix4()), to = (p, N) => p.clone().applyMatrix4(N);
      strut(arm, c.shoulder, to(c.shoulder, m('clavicle')), c.bend, to(c.bend, arm), m('humerus'));
      strut(thigh, c.hip, to(c.hip, M[extra('hips')]), c.kneeAt, to(c.kneeAt, thigh), m('femur'));
      strut(shin, c.kneeAt, to(c.kneeAt, m('femur')), c.ankle, to(c.ankle, shin), m('tibia'));
      // forearm: as seen from the bending elbow, the hand is turned by `roll` about the forearm; both bones' far ends go with it
      const hinge = byName[`${c.side}_elbow`], hand = byName[`Bip01_${c.S}_Hand`]; hinge.getWorldQuaternion(q).invert().multiply(hand.getWorldQuaternion(r)); const roll = twistOf(q, c.axis);
      const hingeM = moved(`${c.side}_elbow`, new THREE.Matrix4()), joint = to(c.bend, m('humerus')); r.setFromAxisAngle(c.axis, roll);
      const orbit = (p) => w.copy(p).sub(c.wrist).applyQuaternion(r).add(c.wrist);
      strut(hingeM, c.bend, joint, c.ulnaEnd, orbit(c.ulnaEnd).applyMatrix4(hingeM), m('ulna'));
      A.multiplyMatrices(hingeM, about(c.radiusHead, r, B)); strut(A, c.radiusHead, to(c.radiusHead, m('ulna')), c.radiusEnd, orbit(c.radiusEnd).applyMatrix4(hingeM), m('radius'));
      // kneecap
      const calf = byName[`Bip01_${c.S}_Calf`].quaternion, held = to(c.tubercle, m('tibia')), tendon = c.apex.distanceTo(c.tubercle); let least = 0, most = 1.6;
      for (let i = 0; i < 12; i++) { const s = (least + most) / 2; m('patella').multiplyMatrices(m('femur'), about(c.kneeAt, bent(calf, s, q), B)); if (to(c.apex, m('patella')).distanceTo(held) > tendon) least = s; else most = s; }
      // shoulder blade: lift of the arm as seen from the chest
      moved('Bip01_Spine2', A); q.setFromRotationMatrix(A).invert(); r.setFromRotationMatrix(m('humerus')); u.copy(c.upper).applyQuaternion(r).applyQuaternion(q); const lift = (d) => Math.max(0, Math.acos(clamp(-d.y, -1, 1)) - SET) * BLADE;
      q.setFromAxisAngle(c.blade, lift(u) - lift(c.upper)); m('scapula').multiplyMatrices(m('clavicle'), about(c.shoulder, q, B));
    }
    moved('Bip01_Head', M[extra('head')]); moved('Bip01_Spine2', M[extra('sternum')]);
    // the column: vertebra on vertebra from the sacrum up, each turned by its share. What it then lacks to the chest and to the skull is
    // spread over it
    for (const [, b] of keys) rotation(b).setFromRotationMatrix(moved(b, A));
    const turns = share.map(([p, k, s]) => new THREE.Quaternion().slerpQuaternions(rotation(p), rotation(k), s)), where = [], from = base.clone().applyMatrix4(M[extra('hips')]);
    let last = base, lastTurn = rotation('Bip01_Pelvis');
    middle.forEach((c, i) => { q.slerpQuaternions(lastTurn, turns[i], 0.5); from.add(t.copy(c).sub(last).applyQuaternion(q)); where.push(from.clone()); last = c; lastTurn = turns[i]; });
    const chest = middle[hold].clone().applyMatrix4(M[extra('sternum')]).sub(where[hold]), skull = topAt.clone().applyMatrix4(M[extra('head')]).sub(where[where.length - 1]);
    middle.forEach((c, i) => { const k = i <= hold ? (i + 1) / (hold + 1) : 1, g = i <= hold ? 0 : (i - hold) / (middle.length - 1 - hold); where[i].addScaledVector(chest, k * (1 - g)).addScaledVector(skull, g); A.compose(t.copy(c).applyQuaternion(turns[i]).negate().add(where[i]), turns[i], one); M[extra(names[i])].copy(A); });
    solve.error = { chest: chest.length(), skull: skull.length() };
  }

  const attributes = { skinIndex: new THREE.Uint16BufferAttribute(Uint16Array.from(a.boneIndex), 4), skinWeight: new THREE.BufferAttribute(Float32Array.from(a.boneShare, (x) => x / 255), 4) };
  /** The network where the skeleton has it now, computed here instead of on the graphics card. */
  function posed(P = positions, out = new Float32Array(P.length)) {
    const E = M.map((m) => m.elements);
    for (let v = 0; v < a.count; v++) {
      const x = P[v * 3], y_ = P[v * 3 + 1], z = P[v * 3 + 2]; let p = 0, s = 0, o = 0;
      for (let k = v * 4; k < v * 4 + 4; k++) { const g = a.boneShare[k] / 255; if (!g) continue; const e = E[a.boneIndex[k]]; p += g * (e[0] * x + e[4] * y_ + e[8] * z + e[12]); s += g * (e[1] * x + e[5] * y_ + e[9] * z + e[13]); o += g * (e[2] * x + e[6] * y_ + e[10] * z + e[14]); }
      out[v * 3] = p; out[v * 3 + 1] = s; out[v * 3 + 2] = o;
    }
    return out;
  }
  /** The same for points of the skin. */
  function posedSkin(P, out = new Float32Array(P.length)) {
    const E = rig.names.map((x) => (byName[x] ? moved(x, new THREE.Matrix4()).elements : null));
    for (let v = 0; v < rig.vertices; v++) {
      const x = P[v * 3], y_ = P[v * 3 + 1], z = P[v * 3 + 2]; let p = 0, s = 0, o = 0;
      for (let k = v * 4; k < v * 4 + 4; k++) { const g = rig.skinWeight[k]; if (!g) continue; const e = E[rig.skinIndex[k]]; p += g * (e[0] * x + e[4] * y_ + e[8] * z + e[12]); s += g * (e[1] * x + e[5] * y_ + e[9] * z + e[13]); o += g * (e[2] * x + e[6] * y_ + e[10] * z + e[14]); }
      out[v * 3] = p; out[v * 3 + 1] = s; out[v * 3 + 2] = o;
    }
    return out;
  }
  solve();
  return { bones, skeleton, attributes, joints: sides, solve, rest, posed, posedSkin, names: a.bones, matrixOf: (name) => M[extra(name)] };
}
