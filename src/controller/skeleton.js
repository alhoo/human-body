// The body as the solver moves it: 46 numbers for 22 bones, their ranges, where every bone and skin point then is, and how fast each
// point goes when a number changes. Angles are radians. Every hinge and socket is measured from a neutral limb hanging straight down,
// so that the same numbers mean the same thing on every body.

import { hipFlexionLimit } from '../limits.js';
import { clamp, cross, DEG, dot, IDENTITY, qaxis, qbetween, qconj, qexp, qframe, qlog, qmul, qnorm, qrotate, qx, qy, qz, smooth, sub, unit } from './math.js';

export const B = {
  pelvis: 0, spine: 1, spine1: 2, chest: 3, neck: 4, head: 5,
  l: { clavicle: 6, arm: 7, forearm: 8, hand: 9, thigh: 14, calf: 15, foot: 16, toe: 17 },
  r: { clavicle: 10, arm: 11, forearm: 12, hand: 13, thigh: 18, calf: 19, foot: 20, toe: 21 },
};
const BONES = 22, SIDES = ['l', 'r'], SIGN = { l: 1, r: -1 };

/** Where each number sits. `dof.knee_l`, `dof.lean` and so on. */
export const dof = {};
const ORDER = ['x', 'y', 'z', 'rx', 'ry', 'rz', 'spineFlex', 'spineTwist', 'spineSide', 'nod', 'turn', 'tilt'];
const LIMB = ['shrug', 'reach', 'swingA', 'swingB', 'armTwist', 'elbow', 'pronate', 'wrist', 'deviate', 'hip', 'spread', 'hipTurn', 'knee', 'point', 'roll', 'footTurn', 'toe'];
ORDER.forEach((n, i) => { dof[n] = i; });
SIDES.forEach((s, k) => LIMB.forEach((n, i) => { dof[`${n}_${s}`] = ORDER.length + k * LIMB.length + i; }));
export const DOFS = ORDER.length + 2 * LIMB.length;
const DOWN = [0, -1, 0];

// Zero-allocation in-place quaternion helpers (identical IEEE-754 evaluation order to math.js)
function qxInto(out, a) { const h = a / 2; out[0] = Math.sin(h); out[1] = 0; out[2] = 0; out[3] = Math.cos(h); return out; }
function qyInto(out, a) { const h = a / 2; out[0] = 0; out[1] = Math.sin(h); out[2] = 0; out[3] = Math.cos(h); return out; }
function qzInto(out, a) { const h = a / 2; out[0] = 0; out[1] = 0; out[2] = Math.sin(h); out[3] = Math.cos(h); return out; }
function qexp3Into(out, vx, vy, vz) {
  const a = Math.hypot(vx, vy, vz);
  if (a < 1e-12) { out[0] = vx / 2; out[1] = vy / 2; out[2] = vz / 2; out[3] = 1; return out; }
  const s = Math.sin(a / 2);
  out[0] = (vx / a) * s; out[1] = (vy / a) * s; out[2] = (vz / a) * s; out[3] = Math.cos(a / 2);
  return out;
}
function qmul2Into(out, a, b) {
  const ax = a[0], ay = a[1], az = a[2], aw = a[3], bx = b[0], by = b[1], bz = b[2], bw = b[3];
  out[0] = aw * bx + ax * bw + ay * bz - az * by;
  out[1] = aw * by - ax * bz + ay * bw + az * bx;
  out[2] = aw * bz + ax * by - ay * bx + az * bw;
  out[3] = aw * bw - ax * bx - ay * by - az * bz;
  return out;
}
const _qmA = [0, 0, 0, 1], _qmB = [0, 0, 0, 1], _qmC = [0, 0, 0, 1], _qmT1 = [0, 0, 0, 1], _qmT2 = [0, 0, 0, 1];
function qmul3Into(out, a, b, c) { qmul2Into(_qmT1, a, b); return qmul2Into(out, _qmT1, c); }
function qmul4Into(out, a, b, c, d) { qmul2Into(_qmT1, a, b); qmul2Into(_qmT2, _qmT1, c); return qmul2Into(out, _qmT2, d); }
function qnormInto(out, q) {
  const q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3], l = Math.hypot(q0, q1, q2, q3) || 1;
  out[0] = q0 / l; out[1] = q1 / l; out[2] = q2 / l; out[3] = q3 / l;
  return out;
}
function qrotateInto(out, q, v) {
  const x = q[0], y = q[1], z = q[2], w = q[3], v0 = v[0], v1 = v[1], v2 = v[2];
  const tx = 2 * (y * v2 - z * v1), ty = 2 * (z * v0 - x * v2), tz = 2 * (x * v1 - y * v0);
  out[0] = v0 + w * tx + y * tz - z * ty;
  out[1] = v1 + w * ty + z * tx - x * tz;
  out[2] = v2 + w * tz + x * ty - y * tx;
  return out;
}
function qlogInto(out, q) {
  const s = Math.hypot(q[0], q[1], q[2]);
  if (s < 1e-12) { out[0] = 0; out[1] = 0; out[2] = 0; return out; }
  const angle = 2 * Math.atan2(s, Math.abs(q[3])), k = (q[3] < 0 ? -angle : angle) / s;
  out[0] = q[0] * k; out[1] = q[1] * k; out[2] = q[2] * k;
  return out;
}

export function createSkeleton(model) {
  const J = model.joints, parents = model.parents, limits = model.limits;
  const offset = J.map((j, i) => (parents[i] < 0 ? j : sub(j, J[parents[i]])));
  const mask = new Int32Array(BONES);
  for (let i = BONES - 1; i >= 0; i--) { mask[i] |= 1 << i; if (parents[i] >= 0) mask[parents[i]] |= mask[i]; }

  // what turns each limb of this body, as built, to hang straight down
  const side = {};
  for (const s of SIDES) {
    const g = SIGN[s], b = B[s], along = (a, c) => unit(sub(J[c], J[a]));
    const hand = model.hands[s];
    const home = unit([g * 0.5, -0.5, 0.7]), across = unit(cross(home, [0, 1, 0]));
    const armQ = qbetween(along(b.arm, b.forearm), DOWN);
    const forearmQ = qbetween(along(b.forearm, b.hand), DOWN);
    const thighQ = qbetween(along(b.thigh, b.calf), DOWN);
    const calfQ = qbetween(along(b.calf, b.foot), DOWN);
    side[s] = {
      g,
      arm: armQ, armConj: qconj(armQ),
      forearm: forearmQ, forearmConj: qconj(forearmQ),
      // fingers down and palm to the body: a hand hanging at ease
      hand: qframe(hand.along, hand.normal, DOWN, [-g, 0, 0]),
      thigh: thighQ, thighConj: qconj(thighQ),
      calf: calfQ, calfConj: qconj(calfQ),
      home, toHome: qbetween(DOWN, home), e1: across, e2: unit(cross(home, across)),
      dShrug: dof[`shrug_${s}`], dReach: dof[`reach_${s}`],
      dSwingA: dof[`swingA_${s}`], dSwingB: dof[`swingB_${s}`], dArmTwist: dof[`armTwist_${s}`],
      dElbow: dof[`elbow_${s}`], dPronate: dof[`pronate_${s}`],
      dWrist: dof[`wrist_${s}`], dDeviate: dof[`deviate_${s}`],
      dHip: dof[`hip_${s}`], dSpread: dof[`spread_${s}`], dHipTurn: dof[`hipTurn_${s}`],
      dKnee: dof[`knee_${s}`],
      dPoint: dof[`point_${s}`], dRoll: dof[`roll_${s}`], dFootTurn: dof[`footTurn_${s}`],
      dToe: dof[`toe_${s}`],
    };
  }

  const lo = new Float64Array(DOFS).fill(-Infinity), hi = new Float64Array(DOFS).fill(Infinity);
  const range = (i, a, c) => { lo[i] = a * DEG; hi[i] = c * DEG; };
  range(dof.spineFlex, -limits.spine.ext, limits.spine.flex);
  range(dof.spineTwist, -limits.spine.twist, limits.spine.twist);
  range(dof.spineSide, -limits.spine.lat, limits.spine.lat);
  range(dof.nod, -(limits.neck.ext + limits.head.ext), limits.neck.flex + limits.head.flex);
  range(dof.turn, -(limits.neck.twist + limits.head.twist), limits.neck.twist + limits.head.twist);
  range(dof.tilt, -(limits.neck.lat + limits.head.lat), limits.neck.lat + limits.head.lat);
  for (const s of SIDES) {
    const r = (n, a, c) => range(dof[`${n}_${s}`], a, c);
    r('shrug', -8, 35); r('reach', -20, 30);
    r('swingA', -170, 170); r('swingB', -170, 170); r('armTwist', -110, 110);
    r('elbow', 0, limits.elbow.flex); r('pronate', -95, 95);
    r('wrist', -limits.wrist.ext, limits.wrist.flex); r('deviate', -30, 30);
    r('hip', -limits.hip.ext, limits.hip.flex); r('spread', -limits.hip.add, limits.hip.abd + 20); r('hipTurn', -limits.hip.intRot, limits.hip.extRot);
    r('knee', 0, limits.knee.flex);
    r('point', -limits.ankle.dorsi, limits.ankle.plantar); r('roll', -35, 35); r('footTurn', -limits.ankle.torsion, limits.ankle.torsion);
    r('toe', -30, 60);
  }

  const third = 1 / 3;
  const dSpineFlex = dof.spineFlex, dSpineTwist = dof.spineTwist, dSpineSide = dof.spineSide;
  const dNod = dof.nod, dTurn = dof.turn, dTilt = dof.tilt;
  /** The turn of one bone relative to its parent. */
  function local(x, base, bone, out = [0, 0, 0, 1]) {
    if (bone === B.pelvis) return qmul2Into(out, qexp3Into(_qmA, x[3], x[4], x[5]), base);
    if (bone <= B.chest) return qmul3Into(out, qyInto(_qmA, x[dSpineTwist] * third), qzInto(_qmB, x[dSpineSide] * third), qxInto(_qmC, x[dSpineFlex] * third));
    if (bone <= B.head) return qmul3Into(out, qyInto(_qmA, x[dTurn] / 2), qzInto(_qmB, x[dTilt] / 2), qxInto(_qmC, x[dNod] / 2));
    const isL = bone <= B.l.hand || (bone >= B.l.thigh && bone <= B.l.toe);
    const S = isL ? side.l : side.r, g = S.g, b = isL ? B.l : B.r;
    switch (bone) {
      case b.clavicle: return qmul2Into(out, qyInto(_qmA, -g * x[S.dReach]), qzInto(_qmB, g * x[S.dShrug]));
      case b.arm: {
        const a = x[S.dSwingA], c = x[S.dSwingB];
        return qmul4Into(out, qexp3Into(_qmA, S.e1[0] * a + S.e2[0] * c, S.e1[1] * a + S.e2[1] * c, S.e1[2] * a + S.e2[2] * c), S.toHome, qyInto(_qmB, g * x[S.dArmTwist]), S.arm);
      }
      case b.forearm: return qmul4Into(out, S.armConj, qxInto(_qmA, -x[S.dElbow]), qyInto(_qmB, -g * x[S.dPronate]), S.forearm);
      case b.hand: return qmul4Into(out, S.forearmConj, qzInto(_qmA, -g * x[S.dWrist]), qxInto(_qmB, x[S.dDeviate]), S.hand);
      case b.thigh: return qmul4Into(out, qxInto(_qmA, -x[S.dHip]), qzInto(_qmB, g * x[S.dSpread]), qyInto(_qmC, g * x[S.dHipTurn]), S.thigh);
      case b.calf: return qmul3Into(out, S.thighConj, qxInto(_qmA, x[S.dKnee]), S.calf);
      case b.foot: return qmul4Into(out, S.calfConj, qyInto(_qmA, g * x[S.dFootTurn]), qxInto(_qmB, x[S.dPoint]), qzInto(_qmC, g * x[S.dRoll]));
      default: return qxInto(out, -x[S.dToe]);
    }
  }

  // which bones each number turns
  const drives = Array.from({ length: DOFS }, () => []);
  const drive = (name, ...bones) => { drives[dof[name]] = bones; };
  for (const n of ['spineFlex', 'spineTwist', 'spineSide']) drive(n, B.spine, B.spine1, B.chest);
  for (const n of ['nod', 'turn', 'tilt']) drive(n, B.neck, B.head);
  for (const s of SIDES) {
    const b = B[s];
    for (const [bone, names] of [[b.clavicle, ['shrug', 'reach']], [b.arm, ['swingA', 'swingB', 'armTwist']], [b.forearm, ['elbow', 'pronate']], [b.hand, ['wrist', 'deviate']], [b.thigh, ['hip', 'spread', 'hipTurn']], [b.calf, ['knee']], [b.foot, ['point', 'roll', 'footTurn']], [b.toe, ['toe']]]) {
      for (const n of names) drive(`${n}_${s}`, bone);
    }
  }

  /** Numbers at rest in a relaxed stand: arms hanging, the rest as built. */
  function neutral() {
    const x = new Float64Array(DOFS);
    [x[0], x[1], x[2]] = J[B.pelvis];
    for (const s of SIDES) {
      const [a, c] = swingOf(s, [SIGN[s] * 0.16, -1, 0.02]);
      x[dof[`swingA_${s}`]] = a; x[dof[`swingB_${s}`]] = c; x[dof[`elbow_${s}`]] = 12 * DEG;
    }
    return x;
  }
  /** The two swing numbers that point an upper arm along `direction`, as the chest sees it. */
  function swingOf(s, direction) {
    const S = side[s], v = qlog(qbetween(S.home, unit(direction)));
    return [dot(v, S.e1), dot(v, S.e2)];
  }

  function makeState(x = neutral(), base = IDENTITY) {
    return { x: Float64Array.from(x), base: [...base], rot: new Float64Array(BONES * 9), quat: Array.from({ length: BONES }, () => [0, 0, 0, 1]), pos: new Float64Array(BONES * 3) };
  }

  const _fwdL = [0, 0, 0, 1], _fwdQ = [0, 0, 0, 1], _fwdO = [0, 0, 0];
  /** Where every bone is. */
  function forward(state) {
    const { x, base, quat, pos, rot } = state;
    for (let i = 0; i < BONES; i++) {
      const p = parents[i], qi = quat[i];
      local(x, base, i, _fwdL);
      if (p < 0) {
        qnormInto(qi, _fwdL);
        pos[0] = x[0]; pos[1] = x[1]; pos[2] = x[2];
      } else {
        const qp = quat[p];
        qmul2Into(_fwdQ, qp, _fwdL);
        qrotateInto(_fwdO, qp, offset[i]);
        const p3 = p * 3, i3 = i * 3;
        pos[i3] = pos[p3] + _fwdO[0]; pos[i3 + 1] = pos[p3 + 1] + _fwdO[1]; pos[i3 + 2] = pos[p3 + 2] + _fwdO[2];
        qnormInto(qi, _fwdQ);
      }
      const a = qi[0], b = qi[1], c = qi[2], w = qi[3], m = i * 9;
      rot[m] = 1 - 2 * (b * b + c * c); rot[m + 1] = 2 * (a * b - c * w); rot[m + 2] = 2 * (a * c + b * w);
      rot[m + 3] = 2 * (a * b + c * w); rot[m + 4] = 1 - 2 * (a * a + c * c); rot[m + 5] = 2 * (b * c - a * w);
      rot[m + 6] = 2 * (a * c - b * w); rot[m + 7] = 2 * (b * c + a * w); rot[m + 8] = 1 - 2 * (a * a + b * b);
    }
    return state;
  }

  const dofMasks = new Uint32Array(DOFS);
  for (let k = 0; k < 3; k++) dofMasks[3 + k] = mask[0];
  for (let d = 6; d < DOFS; d++) {
    let m = 0;
    for (const bone of drives[d]) m |= mask[bone];
    dofMasks[d] = m;
  }

  function makeRatesCache() {
    const out = Array.from({ length: DOFS }, () => []);
    out.masks = dofMasks;
    for (let k = 0; k < 3; k++) out[3 + k].push({ bone: 0, mask: mask[0], w: [+(k === 0), +(k === 1), +(k === 2)], at: [0, 0, 0] });
    for (let d = 6; d < DOFS; d++) {
      for (const bone of drives[d]) out[d].push({ bone, mask: mask[bone], w: [0, 0, 0], at: [0, 0, 0] });
    }
    return out;
  }

  const _rLoc = [0, 0, 0, 1], _rConj = [0, 0, 0, 1], _rProd = [0, 0, 0, 1], _rTurn = [0, 0, 0], _rW = [0, 0, 0];
  /**
   * For each number, what turns when it changes: [{ bone, mask, w: angular velocity in the world, at: pivot }]. Call after `forward`.
   * The first three move the whole body instead.
   */
  function rates(state) {
    const { x, base, quat, pos } = state, h = 1e-6, invH = 1 / h;
    const out = (state._rates ??= makeRatesCache());
    const now = (state._now ??= Array.from({ length: BONES }, () => [0, 0, 0, 1]));
    for (let i = 0; i < BONES; i++) local(x, base, i, now[i]);
    const p0x = pos[0], p0y = pos[1], p0z = pos[2];
    for (let k = 0; k < 3; k++) {
      const a = out[3 + k][0].at;
      a[0] = p0x; a[1] = p0y; a[2] = p0z;
    }
    for (let d = 6; d < DOFS; d++) {
      const keep = x[d];
      x[d] = keep + h;
      const list = out[d], dr = drives[d];
      for (let e = 0; e < dr.length; e++) {
        const bone = dr[e], entry = list[e], nb = now[bone];
        local(x, base, bone, _rLoc);
        _rConj[0] = -nb[0]; _rConj[1] = -nb[1]; _rConj[2] = -nb[2]; _rConj[3] = nb[3];
        qmul2Into(_rProd, _rLoc, _rConj);
        qlogInto(_rTurn, _rProd);
        qrotateInto(_rW, quat[parents[bone]], _rTurn);
        const ew = entry.w, ea = entry.at, b3 = bone * 3;
        ew[0] = _rW[0] * invH; ew[1] = _rW[1] * invH; ew[2] = _rW[2] * invH;
        ea[0] = pos[b3]; ea[1] = pos[b3 + 1]; ea[2] = pos[b3 + 2];
      }
      x[d] = keep;
    }
    return out;
  }

  /** Brings every number back inside what the body can do. */
  function limit(state) {
    const x = state.x;
    state.base = qnorm(qmul(qexp([x[3], x[4], x[5]]), state.base));
    x[3] = x[4] = x[5] = 0;
    for (let d = 6; d < DOFS; d++) x[d] = clamp(x[d], lo[d], hi[d]);
    for (const s of SIDES) {
      const S = side[s], a = x[dof[`swingA_${s}`]], c = x[dof[`swingB_${s}`]];
      // an upper arm goes only so far behind the back and across the chest
      const d = qrotate(qexp([S.e1[0] * a + S.e2[0] * c, S.e1[1] * a + S.e2[1] * c, S.e1[2] * a + S.e2[2] * c]), S.home);
      const back = -Math.sin(limits.shoulder.extension * DEG), in_ = -0.8;
      if (d[2] < back || S.g * d[0] < in_) {
        const [a2, c2] = swingOf(s, [S.g * Math.max(in_, S.g * d[0]), d[1], Math.max(back, d[2])]);
        x[dof[`swingA_${s}`]] = a2; x[dof[`swingB_${s}`]] = c2;
      }
      // a flexed hip opens further to the side
      const hip = dof[`hip_${s}`], spread = dof[`spread_${s}`], knee = dof[`knee_${s}`];
      x[spread] = Math.min(x[spread], (abductionLimit(x[hip] / DEG, limits) + 4) * DEG);
      // and the hamstrings hold it back while the knee is straight: the solver presses at their length, this is the backstop
      x[hip] = Math.min(x[hip], (hipFlexionLimit(x[knee] / DEG, limits) + 4) * DEG);
    }
    return state;
  }

  /** Sets the bones of `human` (the actor's rig). `toRig`: a function from a world point to the frame of the rig's root bone. */
  function apply(state, human, names, toRig) {
    for (let i = 0; i < BONES; i++) human.byName[names[i]].quaternion.set(...local(state.x, state.base, i));
    human.byName[names[0]].position.set(...toRig([state.x[0], state.x[1], state.x[2]]));
  }

  return { joints: J, parents, offset, mask, lo, hi, side, limits, neutral, swingOf, makeState, forward, rates, limit, apply, local };
}

/** How far out a thigh goes, in degrees: further the more the hip is flexed. */
export const abductionLimit = (flex, limits) => limits.hip.abd + 20 * smooth(flex / 90);

let _nextSkinPointId = 0;

/**
 * A point of the skin, carried by up to four bones as the renderer carries it.
 * `at`: where it is on the body as built.
 */
export function skinPoint(joints, at, bones, weights) {
  const b = [], w = [], o = [];
  let total = 0, mask = 0;
  for (let k = 0; k < bones.length; k++) {
    if (!(weights[k] > 1e-3)) continue;
    const bk = bones[k];
    b.push(bk); w.push(weights[k]); o.push(sub(at, joints[bk]));
    total += weights[k];
    mask |= 1 << bk;
  }
  const wn = w.map((x) => x / total);
  const o0 = o[0];
  return {
    _id: _nextSkinPointId++,
    _pinStamp: 0,
    n: b.length,
    mask,
    b0: b[0] ?? 0,
    ox0: o0 ? o0[0] : 0,
    oy0: o0 ? o0[1] : 0,
    oz0: o0 ? o0[2] : 0,
    b,
    w: wn,
    o,
    rest: at,
  };
}

/** Where a skin point is, and where each of its bones alone would have it: -> [x, y, z, [per bone...]]. */
export function place(state, p, into) {
  const { rot, pos } = state;
  const out = into ?? { at: [0, 0, 0], part: p.b.map(() => [0, 0, 0]) };
  if (p.n === 1) {
    const i = p.b0, i3 = i * 3, m = i * 9, ox = p.ox0, oy = p.oy0, oz = p.oz0;
    const px = pos[i3] + rot[m] * ox + rot[m + 1] * oy + rot[m + 2] * oz;
    const py = pos[i3 + 1] + rot[m + 3] * ox + rot[m + 4] * oy + rot[m + 5] * oz;
    const pz = pos[i3 + 2] + rot[m + 6] * ox + rot[m + 7] * oy + rot[m + 8] * oz;
    const q = out.part[0], a = out.at;
    q[0] = a[0] = px; q[1] = a[1] = py; q[2] = a[2] = pz;
    return out;
  }
  const part = out.part, pb = p.b, pw = p.w, po = p.o, nb = pb.length;
  let x = 0, y = 0, z = 0;
  for (let k = 0; k < nb; k++) {
    const i = pb[k], i3 = i * 3, m = i * 9, o = po[k], ox = o[0], oy = o[1], oz = o[2];
    const px = pos[i3] + rot[m] * ox + rot[m + 1] * oy + rot[m + 2] * oz;
    const py = pos[i3 + 1] + rot[m + 3] * ox + rot[m + 4] * oy + rot[m + 5] * oz;
    const pz = pos[i3 + 2] + rot[m + 6] * ox + rot[m + 7] * oy + rot[m + 8] * oz;
    const q = part[k], wk = pw[k];
    q[0] = px; q[1] = py; q[2] = pz;
    x += wk * px; y += wk * py; z += wk * pz;
  }
  out.at[0] = x; out.at[1] = y; out.at[2] = z;
  return out;
}

/** How fast a placed skin point goes for each number: calls `give(dof, vx, vy, vz)` for those that move it. */
export function velocity(rates, p, placed, give) {
  give(0, 1, 0, 0); give(1, 0, 1, 0); give(2, 0, 0, 1);
  let bones = p.mask;
  if (bones === undefined) {
    bones = 0;
    for (let k = 0; k < p.b.length; k++) bones |= 1 << p.b[k];
  }
  const dofMasks = rates.masks;
  const rLen = rates.length;
  if (p.n === 1 || p.b.length === 1) {
    const q = placed.part[0], q0 = q[0], q1 = q[1], q2 = q[2];
    for (let d = 3; d < rLen; d++) {
      if (dofMasks && !(dofMasks[d] & bones)) continue;
      const list = rates[d];
      let vx = 0, vy = 0, vz = 0, moved = false;
      for (let e = 0; e < list.length; e++) {
        const r = list[e];
        if (!(r.mask & bones)) continue;
        const ra = r.at, rw = r.w, dx = q0 - ra[0], dy = q1 - ra[1], dz = q2 - ra[2];
        vx += rw[1] * dz - rw[2] * dy; vy += rw[2] * dx - rw[0] * dz; vz += rw[0] * dy - rw[1] * dx;
        moved = true;
      }
      if (moved) give(d, vx, vy, vz);
    }
    return;
  }
  const pb = p.b, pw = p.w, nb = pb.length, part = placed.part;
  for (let d = 3; d < rLen; d++) {
    if (dofMasks && !(dofMasks[d] & bones)) continue;
    const list = rates[d];
    let vx = 0, vy = 0, vz = 0, moved = false;
    for (let e = 0; e < list.length; e++) {
      const r = list[e];
      if (!(r.mask & bones)) continue;
      const ra = r.at, rw = r.w, ra0 = ra[0], ra1 = ra[1], ra2 = ra[2], rw0 = rw[0], rw1 = rw[1], rw2 = rw[2];
      for (let k = 0; k < nb; k++) {
        if (!(r.mask & (1 << pb[k]))) continue;
        const q = part[k], dx = q[0] - ra0, dy = q[1] - ra1, dz = q[2] - ra2, w = pw[k];
        vx += w * (rw1 * dz - rw2 * dy); vy += w * (rw2 * dx - rw0 * dz); vz += w * (rw0 * dy - rw1 * dx);
        moved = true;
      }
    }
    if (moved) give(d, vx, vy, vz);
  }
}
