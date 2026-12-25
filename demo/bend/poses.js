// Poses for measuring and learning how a body bends. Angles in degrees; the skeleton is that of `buildRig` (no rotation at rest).
//
//   arm    { up, plane, twist }   direction of the upper arm seen from the chest: 0 hanging, 180 overhead; plane 0 sideways, 90 forward, negative behind
//   girdle { lift, reach }        collarbone, added to its normal share of the arm's lift (the coupling of character-generator/runtime.js)
//   elbow  { flex, twist }        angle between upper arm and forearm (0 straight; at rest about 17); twist turns the palm
//   hip    { flex, abd, twist }, knee { flex }, ankle { flex }, wrist { flex, side }
//   spine and neck { flex, side, twist }   spread evenly over their joints
import * as THREE from 'three';

const D = Math.PI / 180, Q = THREE.Quaternion, V = THREE.Vector3, X = new V(1, 0, 0), Y = new V(0, 1, 0), Z = new V(0, 0, 1), turn = (a, d) => new Q().setFromAxisAngle(a, d * D), clamp = THREE.MathUtils.clamp;
export const SIDES = ['left', 'right'];

/** What `poseOf` needs of a skeleton: directions of the limbs at rest. */
export function frameOf(built, joints, rig) {
  const at = (n) => new V(...joints[rig.joints.indexOf(n)]), out = {};
  for (const side of SIDES) { const s = side === 'left' ? 1 : -1, arm = at(`${side}_elbow`).sub(at(`${side}_arm`)).normalize(), fore = at(`${side}_hand`).sub(at(`${side}_elbow`)).normalize(), clav = new V(s, 0, 0); out[side] = { s, arm, fore, clav, hinge: new V().crossVectors(fore, Z).normalize(), bent: arm.angleTo(fore) / D }; }
  return out;
}
/** How far the upper arm is turned about itself, beyond the shortest way from hanging, when it is held without effort: an arm raised in front
 *  turns outwards, one raised sideways inwards of that way, so that overhead both end up the same. Degrees; 0 at rest. A shoulder reaches about 60 to either side of it. */
export const easyTwist = (up, plane) => ((plane - 45) * Math.max(0, 0.7071 - Math.cos(up * D))) / 0.8535;
/** Local turn of each moved bone, by name. */
export function poseOf(frame, p) {
  const q = {};
  for (const side of SIDES) {
    const f = frame[side], S = side === 'left' ? 'L' : 'R', o = p[side] ?? {}, s = f.s;
    if (o.arm || o.girdle) {
      const { up = Math.acos(-f.arm.y) / D, plane = 0, twist = 0 } = o.arm ?? {}, { lift = 0, reach = 0 } = o.girdle ?? {};
      const dir = new V(s * Math.sin(up * D) * Math.cos(plane * D), -Math.cos(up * D), Math.sin(up * D) * Math.sin(plane * D)), down = new V(0, -1, 0);
      const rel = o.arm ? new Q().setFromAxisAngle(dir, twist * D * s).multiply(new Q().setFromUnitVectors(down, dir)).multiply(new Q().setFromUnitVectors(f.arm, down)) : new Q();
      const l = clamp(0.38 * (Math.asin(clamp(dir.y, -1, 1)) - Math.asin(f.arm.y)), -0.13, 0.58) + lift * D, r = clamp(0.28 * (dir.z - f.arm.z), -0.22, 0.22) + reach * D;
      const clav = new Q().setFromUnitVectors(new V(s, 0, 0), new V(s * Math.cos(l), Math.sin(l), r).normalize());
      q[`Bip01_${S}_Clavicle`] = clav; q[`Bip01_${S}_UpperArm`] = clav.clone().invert().multiply(rel);
    }
    if (o.elbow) q[`Bip01_${S}_Forearm`] = turn(f.hinge, (o.elbow.flex ?? f.bent) - f.bent).multiply(turn(f.fore, (o.elbow.twist ?? 0) * s));
    if (o.wrist) q[`Bip01_${S}_Hand`] = turn(f.hinge, o.wrist.flex ?? 0).multiply(turn(Z, (o.wrist.side ?? 0) * s));
    if (o.hip) q[`Bip01_${S}_Thigh`] = turn(X, -(o.hip.flex ?? 0)).multiply(turn(Z, (o.hip.abd ?? 0) * s)).multiply(turn(Y, (o.hip.twist ?? 0) * s));
    if (o.knee) q[`Bip01_${S}_Calf`] = turn(X, o.knee.flex ?? 0);
    if (o.ankle) q[`Bip01_${S}_Foot`] = turn(X, -(o.ankle.flex ?? 0));
  }
  const spread = (bones, a) => { if (a) for (const b of bones) q[`Bip01_${b}`] = turn(Y, (a.twist ?? 0) / bones.length).multiply(turn(X, (a.flex ?? 0) / bones.length)).multiply(turn(Z, (a.side ?? 0) / bones.length)); };
  spread(['Spine', 'Spine1', 'Spine2'], p.spine); spread(['Neck', 'Head'], p.neck);
  return q;
}
/** Put the skeleton `share` of the way from rest into the pose. */
export function setPose(built, q, share = 1) {
  for (const b of built.bones) if (b?.name.startsWith('Bip01_')) b.quaternion.identity();
  for (const [n, r] of Object.entries(q)) built.byName[n].quaternion.identity().slerp(r, share);
  built.solve(); built.root.updateMatrixWorld(true);
}
/** Movement of each bone from rest, 3 x 4, row by row. */
export function matrices(rig, built, out = new Float32Array(rig.names.length * 12)) {
  const M = new THREE.Matrix4();
  rig.names.forEach((n, i) => { const b = built.byName[n]; if (b) M.multiplyMatrices(b.matrixWorld, built.skeleton.boneInverses[i]); else M.identity(); const e = M.elements; for (let r = 0; r < 3; r++) for (let k = 0; k < 4; k++) out[i * 12 + r * 4 + k] = e[k * 4 + r]; });
  return out;
}
/** Skin carried by those matrices. */
export function skinned(rig, P, M, out = new Float32Array(P.length)) {
  for (let v = 0; v < rig.vertices; v++) { const x = P[v * 3], y = P[v * 3 + 1], z = P[v * 3 + 2]; let a = 0, b = 0, c = 0; for (let k = v * 4; k < v * 4 + 4; k++) { const w = rig.skinWeight[k]; if (!w) continue; const o = rig.skinIndex[k] * 12; a += w * (M[o] * x + M[o + 1] * y + M[o + 2] * z + M[o + 3]); b += w * (M[o + 4] * x + M[o + 5] * y + M[o + 6] * z + M[o + 7]); c += w * (M[o + 8] * x + M[o + 9] * y + M[o + 10] * z + M[o + 11]); } out[v * 3] = a; out[v * 3 + 1] = b; out[v * 3 + 2] = c; }
  return out;
}

/** One joint at a time through its range, for the gate. `limits`: personLimits(person). */
export function sweeps(limits) {
  const steps = (to, n = 4) => Array.from({ length: n }, (_, i) => (to * (i + 1)) / n), out = [], add = (joint, list, f) => list.forEach((x) => out.push({ name: `${joint} ${Math.round(x)}`, joint, at: x, pose: f(x) })), both = (o) => ({ left: o, right: o });
  add('elbow', [0, 45, 90, 120, limits.elbow.flex - 5], (x) => both({ elbow: { flex: x } }));
  add('palm', [-80, 80], (x) => both({ elbow: { twist: x } }));
  add('arm sideways', [15, 90, 130, 170], (x) => both({ arm: { up: x, plane: 5, twist: easyTwist(x, 5) } }));
  add('arm forward', [20, 90, 130, 170], (x) => both({ arm: { up: x, plane: 85, twist: easyTwist(x, 85) } }));
  add('arm across', [60, 90], (x) => ({ left: { arm: { up: x, plane: 118, twist: easyTwist(x, 118) } } }));
  add('arm back', [30, 55], (x) => both({ arm: { up: x, plane: -85 } }));
  add('knee', steps(limits.knee.flex, 5), (x) => both({ knee: { flex: x } }));
  add('hip', steps(limits.hip.flex, 4), (x) => both({ hip: { flex: x }, knee: { flex: Math.min(limits.knee.flex, x) } }));
  add('leg back', [limits.hip.ext], (x) => both({ hip: { flex: -x } }));
  add('legs apart', [limits.hip.abd], (x) => both({ hip: { abd: x } }));
  add('legs turned', [-limits.hip.intRot, limits.hip.extRot], (x) => both({ hip: { twist: x } }));
  add('back forward', [limits.spine.flex], (x) => ({ spine: { flex: x } })); add('back arched', [limits.spine.ext], (x) => ({ spine: { flex: -x } }));
  add('back sideways', [limits.spine.lat], (x) => ({ spine: { side: x } })); add('back turned', [limits.spine.twist], (x) => ({ spine: { twist: x } }));
  add('squat', [limits.hip.flex], (x) => ({ ...both({ hip: { flex: x * 0.92, abd: 14, twist: 15 }, knee: { flex: limits.knee.flex * 0.92 }, ankle: { flex: 20 }, arm: { up: 80, plane: 80, twist: easyTwist(80, 80) }, elbow: { flex: 30 } }), spine: { flex: 25 } }));
  return out;
}

/** A pose drawn evenly from what the person can do; both sides differ. `random`: a function that gives 0 to 1. */
export function spreadPose(random, limits) {
  const u = (a, b) => a + (b - a) * random(), L = limits, o = {};
  for (const side of SIDES) {
    const up = u(4, 172), behind = up < 60 ? -80 * Math.min(1, (60 - up) / 20 + 0.4) : up < 100 ? -25 : 0, k = u(0, 1), knee = L.knee.flex * (1 - (1 - k) ** 1.15), hip = u(-L.hip.ext, L.hip.flex), room = Math.min(hip, 60 + knee * 0.9);
    const plane = u(behind, up > 45 ? 118 : 85), reach = 62 - up / 7;
    o[side] = { arm: { up, plane, twist: easyTwist(up, plane) + u(-reach, reach) }, girdle: { lift: u(-5, 8), reach: u(-6, 6) }, elbow: { flex: L.elbow.flex * u(0, 0.97), twist: u(-80, 80) }, hip: { flex: room, abd: u(-8, L.hip.abd * (room > 0 ? 1 : 0.6)), twist: u(-0.8 * L.hip.intRot, 0.8 * L.hip.extRot) }, knee: { flex: knee }, ankle: { flex: u(-L.ankle.plantar, L.ankle.dorsi) * 0.9 }, wrist: { flex: u(-60, 60), side: u(-15, 15) } };
  }
  const slack = u(0, 1); o.spine = { flex: u(-L.spine.ext, L.spine.flex) * slack, side: u(-L.spine.lat, L.spine.lat) * slack, twist: u(-L.spine.twist, L.spine.twist) * u(0, 1) }; o.neck = { flex: u(-60, 50), side: u(-35, 35), twist: u(-65, 65) };
  return o;
}
