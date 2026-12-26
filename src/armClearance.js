// Keeps arms and hands outside the body, by this body's own shape.
//
// The trunk is a stack of outlines cut from the skin, each following the spine; thighs are tapered tubes; the arm is a chain of
// points with the thickness it has there. All sizes are measured on the mesh, so a heavy person's arms hang further out. An arm
// that is clear is never moved. Same interface as `createBodyVolume` in character-generator/jointLimits.js.

import * as THREE from 'three';
import { BONE, BONES } from './vendor/bases.js';
import { limitShoulder, makeArmModel, softMagnitude } from './vendor/jointLimits.js';
import { clamp } from './vendor/geometry.js';

const DEG = Math.PI / 180, ANGLES = 32, STEP = 0.03, GIVE = 0.008, CENTRE = 0.4; // flesh gives way by 8 mm
const TRUNK = ['Pelvis', 'Spine', 'Spine1', 'Spine2'].map((n) => BONE[`Bip01_${n}`]);
const DOWN = new THREE.Vector3(0, -1, 0);
const _n = new THREE.Vector3(), _a = new THREE.Vector3(), _b = new THREE.Vector3(), _p = new THREE.Vector3(), _q = new THREE.Quaternion(), _r = new THREE.Quaternion();

/** Outlines of the trunk, tubes for the thighs, thickness along the arms; metres in the rest pose. */
function measure({ host }) {
  const { positions: P, skinIndex: SI, skinWeight: SW, crotchY } = host.body, n = P.length / 3, J = (name) => host.joints[BONE[`Bip01_${name}`]];
  const maskOf = (re) => {
    const m = new Uint8Array(64);
    for (let i = 0; i < BONES.length; i++) if (re.test(BONES[i].name)) m[i] = 1;
    return m;
  };
  const armMask = maskOf(/UpperArm|Forearm|Hand/), thighMask = maskOf(/Thigh/), upperMask = maskOf(/UpperArm|Forearm/), foreMask = maskOf(/Forearm|Hand/);
  const trunkMask = new Uint8Array(64), trunkSlot = new Int8Array(64).fill(-1);
  for (let t = 0; t < TRUNK.length; t++) { trunkMask[TRUNK[t]] = 1; trunkSlot[TRUNK[t]] = t; }
  const y0 = crotchY - 0.02, y1 = J('L_UpperArm')[1] - 0.02, count = Math.max(4, Math.round((y1 - y0) / STEP) + 1), dy = (y1 - y0) / (count - 1);
  const rows = Array.from({ length: count }, (_, k) => ({ y: y0 + k * dy, front: -1, back: 1, r: new Float32Array(ANGLES), w: new Float32Array(TRUNK.length) })), near = [];
  const thighVerts = [], upperVerts = [], foreVerts = [];
  for (let i = 0; i < n; i++) {
    const i4 = i * 4;
    let wArm = 0, wTrunk = 0, wThigh = 0, wUpper = 0, wFore = 0;
    for (let q = 0; q < 4; q++) {
      const b = SI[i4 + q], w = SW[i4 + q];
      if (!w) continue;
      if (armMask[b]) wArm += w;
      if (trunkMask[b]) wTrunk += w;
      if (thighMask[b]) wThigh += w;
      if (upperMask[b]) wUpper += w;
      if (foreMask[b]) wFore += w;
    }
    if (wThigh >= 0.5) thighVerts.push(i);
    if (wUpper >= 0.5) upperVerts.push(i);
    if (wFore >= 0.5) foreVerts.push(i);
    const y = P[i * 3 + 1], k = Math.round((y - y0) / dy);
    if (k < 0 || k >= count || wArm > 0.35 || wTrunk + wThigh < 0.6) continue;
    near.push([i, k]);
    const row = rows[k];
    if (Math.abs(P[i * 3]) < 0.03) { row.front = Math.max(row.front, P[i * 3 + 2]); row.back = Math.min(row.back, P[i * 3 + 2]); }
    for (let q = 0; q < 4; q++) {
      const s = trunkSlot[SI[i4 + q]];
      if (s >= 0) row.w[s] += SW[i4 + q];
    }
  }
  // A slice that met the skin on the front or on the back only (few vertices near the crotch) would sit off the line of the others
  // and tilt the space around it: such a slice takes its outline from the nearest whole ones.
  const thick = rows.map((r) => r.front - r.back), usual = [...thick].sort((a, b) => a - b)[Math.floor(count / 2)], whole = thick.map((d) => d > 0.55 * usual);
  for (const [k, row] of rows.entries()) {
    if (!whole[k]) {
      let a = k, b = k; while (a >= 0 && !whole[a]) a--; while (b < count && !whole[b]) b++;
      const A = rows[a] ?? rows[b], B = rows[b] ?? rows[a], u = a < 0 || b >= count ? 0 : (k - a) / (b - a);
      if (A) { row.front = A.front + (B.front - A.front) * u; row.back = A.back + (B.back - A.back) * u; }
    }
    row.z = row.back + CENTRE * (row.front - row.back); // a little behind the middle, so the way out leads forward
    const s = row.w.reduce((a, b) => a + b, 0); if (s) row.w = row.w.map((x) => x / s); else row.w[0] = 1;
  }
  for (const [i, k] of near) {
    const row = rows[k], x = P[i * 3], z = P[i * 3 + 2] - row.z, at = Math.round((Math.atan2(x, z) / (2 * Math.PI) + 1) * ANGLES) % ANGLES;
    row.r[at] = Math.max(row.r[at], Math.hypot(x, z));
  }
  for (const row of rows) for (let k = 0; k < ANGLES; k++) if (!row.r[k]) { // no vertex in this direction: between its neighbours
    let a = 1, b = 1;
    while (a < ANGLES && !row.r[(k - a + ANGLES) % ANGLES]) a++;
    while (b < ANGLES && !row.r[(k + b) % ANGLES]) b++;
    row.r[k] = (row.r[(k - a + ANGLES) % ANGLES] * b + row.r[(k + b) % ANGLES] * a) / (a + b);
  }
  // mean distance of the skin from the line between two joints, at `stations` along it
  const along = (from, to, verts, stations, side = null) => {
    const f = J(from), toJ = J(to), d0 = toJ[0] - f[0], d1 = toJ[1] - f[1], d2 = toJ[2] - f[2], L2 = d0 * d0 + d1 * d1 + d2 * d2;
    const ns = stations.length, sumD = new Float64Array(ns), sumN = new Int32Array(ns);
    for (let m = 0; m < verts.length; m++) {
      const i3 = verts[m] * 3;
      const v0 = P[i3] - f[0], v1 = P[i3 + 1] - f[1], v2 = P[i3 + 2] - f[2];
      if (side && v0 * side < 0) continue; // the outer half, where an arm hangs
      const t = (v0 * d0 + v1 * d1 + v2 * d2) / L2;
      for (let k = 0; k < ns; k++) {
        if (Math.abs(t - stations[k]) < 0.07) {
          sumD[k] += Math.hypot(v0 - t * d0, v1 - t * d1, v2 - t * d2);
          sumN[k]++;
        }
      }
    }
    return stations.map((s, k) => (sumN[k] ? sumD[k] / sumN[k] : 0.05 - 0.02 * s));
  };
  const sides = ['L', 'R'].map((s) => ({
    thigh: along(`${s}_Thigh`, `${s}_Calf`, thighVerts, [0.08, 0.3, 0.55, 0.8, 1], s === 'L' ? 1 : -1),
    upper: along(`${s}_UpperArm`, `${s}_Forearm`, upperVerts, [0.7, 1]),
    fore: along(`${s}_Forearm`, `${s}_Hand`, foreVerts, [0.35, 0.7, 1]),
  }));
  return { rows, sides };
}

export function createArmClearance(character, scale) {
  const { rows, sides } = measure(character), bones = character.bones, J = character.host.joints, bone = (n) => bones[BONE[`Bip01_${n}`]];
  const frame = TRUNK.map(() => ({ p: new THREE.Vector3(), q: new THREE.Quaternion() }));
  const slices = rows.map((r) => ({ ...r, r: r.r.map((x) => x * scale), at: TRUNK.map((b) => new THREE.Vector3(0 - J[b][0], r.y - J[b][1], r.z - J[b][2]).multiplyScalar(scale)), pos: new THREE.Vector3(), quat: new THREE.Quaternion() }));
  const caps = ['L', 'R'].map((s, k) => ({ hip: bone(`${s}_Thigh`), knee: bone(`${s}_Calf`), r: sides[k].thigh.map((x) => x * scale), a: new THREE.Vector3(), b: new THREE.Vector3() }));
  const give = GIVE * scale;

  const volume = {
    slices, caps,
    /** Read the bones, in the frame that `invMat` / `invQuat` map the world to. */
    refresh(invMat, invQuat) {
      TRUNK.forEach((b, t) => { bones[b].getWorldPosition(frame[t].p).applyMatrix4(invMat); bones[b].getWorldQuaternion(frame[t].q).premultiply(invQuat); });
      for (const s of slices) {
        s.pos.set(0, 0, 0); s.quat.set(0, 0, 0, 0);
        s.w.forEach((w, t) => {
          if (w < 0.01) return;
          s.pos.addScaledVector(_a.copy(s.at[t]).applyQuaternion(frame[t].q).add(frame[t].p), w);
          const q = frame[t].q, k = s.quat.dot(q) < 0 ? -w : w;
          s.quat.set(s.quat.x + k * q.x, s.quat.y + k * q.y, s.quat.z + k * q.z, s.quat.w + k * q.w);
        });
        s.quat.normalize();
      }
      for (const c of caps) { c.hip.getWorldPosition(c.a).applyMatrix4(invMat); c.knee.getWorldPosition(c.b).applyMatrix4(invMat); }
    },
    /** How far a ball of radius `-clearance` around `p` is inside the body, and the way out. */
    depth(p, normal, clearance = 0, thighClearance = clearance) {
      let best = 0;
      for (let k = 0; k + 1 < slices.length; k++) {
        const A = slices[k], B = slices[k + 1], ab = _a.subVectors(B.pos, A.pos), t = _p.subVectors(p, A.pos).dot(ab) / ab.lengthSq();
        if (t < 0 || t > 1) continue;
        _p.addScaledVector(ab, -t);
        _q.copy(A.quat).slerp(B.quat, t);
        _p.applyQuaternion(_r.copy(_q).invert());
        const d = Math.hypot(_p.x, _p.z), f = (Math.atan2(_p.x, _p.z) / (2 * Math.PI) + 1) * ANGLES, i = Math.floor(f) % ANGLES, u = f - Math.floor(f), j = (i + 1) % ANGLES;
        const R = (A.r[i] * (1 - u) + A.r[j] * u) * (1 - t) + (B.r[i] * (1 - u) + B.r[j] * u) * t - give - clearance;
        if (R - d > best) { best = R - d; (d > 1e-6 ? normal.set(_p.x / d, 0, _p.z / d) : normal.set(0, 0, 1)).applyQuaternion(_q); }
      }
      for (const c of caps) {
        const ab = _a.subVectors(c.b, c.a), t = clamp(_p.subVectors(p, c.a).dot(ab) / ab.lengthSq(), 0, 1), f = t * (c.r.length - 1), i = Math.min(c.r.length - 2, Math.floor(f));
        _p.addScaledVector(ab, -t);
        const d = _p.length(), R = c.r[i] + (c.r[i + 1] - c.r[i]) * (f - i) - give - thighClearance;
        if (R - d > best) { best = R - d; if (d > 1e-6) normal.copy(_p).divideScalar(d); else normal.set(c.a.x >= 0 ? 1 : -1, 0, 0); }
      }
      return best;
    },
  };

  const arms = ['L', 'R'].map((s, k) => {
    const at = (n) => new THREE.Vector3(...J[BONE[`Bip01_${s}_${n}`]]), upper = at('Forearm').sub(at('UpperArm')), fore = at('Hand').sub(at('Forearm')), chest = J[BONE.Bip01_Spine2];
    const byName = character.human.byName, side = s === 'L' ? 'left' : 'right', knuckle = byName[`${side}_hand_middle_1`], mid = byName[`${side}_hand_middle_3`];
    const u = sides[k].upper, f = sides[k].fore, points = [];
    const add = (r, place) => points.push({ r: r * scale, place, p: new THREE.Vector3() });
    const between = (a, b, t) => (out) => a.getWorldPosition(out).lerp(b.getWorldPosition(_b), t);
    const shoulder = bone(`${s}_UpperArm`), elbow = bone(`${s}_Forearm`), wrist = bone(`${s}_Hand`);
    add(u[0], between(shoulder, elbow, 0.7)); add(u[1] * 0.9, between(shoulder, elbow, 1));
    add(f[0], between(elbow, wrist, 0.35)); add(f[1], between(elbow, wrist, 0.7)); add(f[2], between(elbow, wrist, 1));
    add(0.016, between(wrist, knuckle, 0.55)); add(0.013, between(wrist, knuckle, 1)); add(0.009, between(knuckle, mid, 1));
    // fingertips and the thumb, which stands off the palm
    const tip = (f) => between(byName[`${side}_hand_${f}_2`], byName[`${side}_hand_${f}_3`], 1.9);
    for (const f of ['thumb', 'index', 'middle', 'pinky']) add(0.009, tip(f));
    return { side: s === 'L' ? 1 : -1, clavicle: bone(`${s}_Clavicle`), shoulder, points, rest: new THREE.Quaternion().setFromUnitVectors(upper.clone().normalize(), DOWN),
      model: makeArmModel({ shoulderX: Math.abs(at('UpperArm').x - chest[0]) * scale, shoulderZ: (at('UpperArm').z - chest[2]) * scale, upperLen: upper.length() * scale }), hand: fore.normalize() };
  });
  volume.arms = arms;
  /** Deepest point of the arms' skin inside the body now, after `refresh`. */
  volume.armDepth = (invMat) => Math.max(...arms.flatMap((arm) => arm.points.map((x) => volume.depth(x.place(x.p).applyMatrix4(invMat), _n, -x.r))));

  const invMat = new THREE.Matrix4(), invQuat = new THREE.Quaternion(), start = new THREE.Quaternion(), now = new THREE.Quaternion(), swing = new THREE.Quaternion(), step = new THREE.Quaternion(), rel = new THREE.Quaternion(), torso = new THREE.Quaternion();
  const from = new THREE.Vector3(), out = new THREE.Vector3(), way = new THREE.Vector3(), hub = new THREE.Vector3();
  /** Swing each arm about its shoulder until it is outside. Call after posing, with the matrices of `parent` up to date. */
  volume.clear = (parent, limits) => {
    invMat.copy(parent.matrixWorld).invert(); parent.getWorldQuaternion(invQuat).invert();
    volume.refresh(invMat, invQuat);
    bone('Spine2').getWorldQuaternion(torso).premultiply(invQuat).invert();
    for (const arm of arms) {
      arm.shoulder.getWorldPosition(hub).applyMatrix4(invMat);
      for (const x of arm.points) x.place(x.p).applyMatrix4(invMat);
      // the arm as its driver sees it: hanging straight down is no rotation
      arm.shoulder.getWorldQuaternion(start).premultiply(invQuat).multiply(step.copy(arm.rest).invert());
      now.copy(start);
      const turn = (q) => { for (const x of arm.points) x.p.sub(hub).applyQuaternion(q).add(hub); };
      // Out of the body, then back inside the shoulder's own range, until both hold.
      for (let round = 0; round < 12; round++) {
        let moved = false;
        for (let it = 0; it < 20; it++) {
          let worst = 0, which = null;
          for (const x of arm.points) { const d = volume.depth(x.p, way, -x.r); if (d > worst) { worst = d; which = x; out.copy(way); } }
          if (!which || worst < 0.002) break;
          from.subVectors(which.p, hub);
          const r = from.length();
          if (r < 0.05) break;
          step.setFromUnitVectors(from.divideScalar(r), out.multiplyScalar(worst * 0.6).add(which.p).sub(hub).normalize());
          turn(step); now.premultiply(step); moved = true;
        }
        if (!moved) break;
        // never further than the limit, and easing into it
        swing.copy(start).invert().premultiply(now);
        if (swing.w < 0) swing.set(-swing.x, -swing.y, -swing.z, -swing.w);
        const angle = 2 * Math.acos(Math.min(1, swing.w)), eased = softMagnitude(angle, limits.body.maxSwing * DEG);
        rel.copy(now);
        if (eased < angle) rel.copy(start).premultiply(step.identity().slerp(swing, eased / angle));
        rel.premultiply(torso);
        if (rel.w < 0) rel.set(-rel.x, -rel.y, -rel.z, -rel.w);
        limitShoulder(rel, arm.side, arm.model, limits.shoulder);
        rel.premultiply(step.copy(torso).invert());
        turn(step.copy(now).invert().premultiply(rel));
        now.copy(rel);
      }
      if (now.angleTo(start) < 1e-5) continue;
      rel.copy(now).multiply(arm.rest);
      arm.shoulder.quaternion.copy(arm.clavicle.getWorldQuaternion(step).premultiply(invQuat).invert()).multiply(rel);
      arm.shoulder.updateMatrixWorld(true);
    }
  };
  return volume;
}
