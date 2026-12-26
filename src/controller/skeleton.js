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
    side[s] = {
      g,
      arm: qbetween(along(b.arm, b.forearm), DOWN),
      forearm: qbetween(along(b.forearm, b.hand), DOWN),
      // fingers down and palm to the body: a hand hanging at ease
      hand: qframe(hand.along, hand.normal, DOWN, [-g, 0, 0]),
      thigh: qbetween(along(b.thigh, b.calf), DOWN),
      calf: qbetween(along(b.calf, b.foot), DOWN),
      home, toHome: qbetween(DOWN, home), e1: across, e2: unit(cross(home, across)),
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
  /** The turn of one bone relative to its parent. */
  function local(x, base, bone) {
    if (bone === B.pelvis) return qmul(qexp([x[3], x[4], x[5]]), base);
    if (bone <= B.chest) return qmul(qy(x[dof.spineTwist] * third), qz(x[dof.spineSide] * third), qx(x[dof.spineFlex] * third));
    if (bone <= B.head) return qmul(qy(x[dof.turn] / 2), qz(x[dof.tilt] / 2), qx(x[dof.nod] / 2));
    const s = bone <= B.l.hand || (bone >= B.l.thigh && bone <= B.l.toe) ? 'l' : 'r', S = side[s], g = S.g, b = B[s];
    const v = (n) => x[dof[`${n}_${s}`]];
    switch (bone) {
      case b.clavicle: return qmul(qy(-g * v('reach')), qz(g * v('shrug')));
      case b.arm: {
        const a = v('swingA'), c = v('swingB');
        return qmul(qexp([S.e1[0] * a + S.e2[0] * c, S.e1[1] * a + S.e2[1] * c, S.e1[2] * a + S.e2[2] * c]), S.toHome, qy(g * v('armTwist')), S.arm);
      }
      case b.forearm: return qmul(qconj(S.arm), qx(-v('elbow')), qy(-g * v('pronate')), S.forearm);
      case b.hand: return qmul(qconj(S.forearm), qz(-g * v('wrist')), qx(v('deviate')), S.hand);
      case b.thigh: return qmul(qx(-v('hip')), qz(g * v('spread')), qy(g * v('hipTurn')), S.thigh);
      case b.calf: return qmul(qconj(S.thigh), qx(v('knee')), S.calf);
      case b.foot: return qmul(qconj(S.calf), qy(g * v('footTurn')), qx(v('point')), qz(g * v('roll')));
      default: return qx(-v('toe'));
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

  /** Where every bone is. */
  function forward(state) {
    const { x, base, quat, pos, rot } = state;
    for (let i = 0; i < BONES; i++) {
      const p = parents[i], l = local(x, base, i);
      let q;
      if (p < 0) { q = l; pos[0] = x[0]; pos[1] = x[1]; pos[2] = x[2]; } else {
        q = qmul(quat[p], l);
        const o = qrotate(quat[p], offset[i]);
        pos[i * 3] = pos[p * 3] + o[0]; pos[i * 3 + 1] = pos[p * 3 + 1] + o[1]; pos[i * 3 + 2] = pos[p * 3 + 2] + o[2];
      }
      quat[i] = qnorm(q);
      const [a, b, c, w] = quat[i], m = i * 9;
      rot[m] = 1 - 2 * (b * b + c * c); rot[m + 1] = 2 * (a * b - c * w); rot[m + 2] = 2 * (a * c + b * w);
      rot[m + 3] = 2 * (a * b + c * w); rot[m + 4] = 1 - 2 * (a * a + c * c); rot[m + 5] = 2 * (b * c - a * w);
      rot[m + 6] = 2 * (a * c - b * w); rot[m + 7] = 2 * (b * c + a * w); rot[m + 8] = 1 - 2 * (a * a + b * b);
    }
    return state;
  }

  /**
   * For each number, what turns when it changes: [{ bone, mask, w: angular velocity in the world, at: pivot }]. Call after `forward`.
   * The first three move the whole body instead.
   */
  function rates(state) {
    const { x, base, quat, pos } = state, out = Array.from({ length: DOFS }, () => []), h = 1e-6;
    const now = Array.from({ length: BONES }, (_, i) => local(x, base, i));
    const at = (i) => [pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]];
    for (let k = 0; k < 3; k++) out[3 + k].push({ bone: 0, mask: mask[0], w: [+(k === 0), +(k === 1), +(k === 2)], at: at(0) });
    for (let d = 6; d < DOFS; d++) {
      const keep = x[d];
      x[d] = keep + h;
      for (const bone of drives[d]) {
        const turned = qlog(qmul(local(x, base, bone), qconj(now[bone]))), w = qrotate(quat[parents[bone]], turned);
        out[d].push({ bone, mask: mask[bone], w: [w[0] / h, w[1] / h, w[2] / h], at: at(bone) });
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

/**
 * A point of the skin, carried by up to four bones as the renderer carries it.
 * `at`: where it is on the body as built.
 */
export function skinPoint(joints, at, bones, weights) {
  const b = [], w = [], o = [];
  let total = 0;
  for (let k = 0; k < bones.length; k++) {
    if (!(weights[k] > 1e-3)) continue;
    b.push(bones[k]); w.push(weights[k]); o.push(sub(at, joints[bones[k]])); total += weights[k];
  }
  return { b, w: w.map((x) => x / total), o, rest: at };
}

/** Where a skin point is, and where each of its bones alone would have it: -> [x, y, z, [per bone...]]. */
export function place(state, p, into) {
  const { rot, pos } = state, out = into ?? { at: [0, 0, 0], part: p.b.map(() => [0, 0, 0]) }, part = out.part;
  let x = 0, y = 0, z = 0;
  for (let k = 0; k < p.b.length; k++) {
    const i = p.b[k], m = i * 9, o = p.o[k];
    const px = pos[i * 3] + rot[m] * o[0] + rot[m + 1] * o[1] + rot[m + 2] * o[2];
    const py = pos[i * 3 + 1] + rot[m + 3] * o[0] + rot[m + 4] * o[1] + rot[m + 5] * o[2];
    const pz = pos[i * 3 + 2] + rot[m + 6] * o[0] + rot[m + 7] * o[1] + rot[m + 8] * o[2];
    const q = part[k];
    q[0] = px; q[1] = py; q[2] = pz;
    x += p.w[k] * px; y += p.w[k] * py; z += p.w[k] * pz;
  }
  out.at[0] = x; out.at[1] = y; out.at[2] = z;
  return out;
}

/** How fast a placed skin point goes for each number: calls `give(dof, vx, vy, vz)` for those that move it. */
export function velocity(rates, p, placed, give) {
  give(0, 1, 0, 0); give(1, 0, 1, 0); give(2, 0, 0, 1);
  let bones = 0;
  for (let k = 0; k < p.b.length; k++) bones |= 1 << p.b[k];
  for (let d = 3; d < rates.length; d++) {
    const list = rates[d];
    let vx = 0, vy = 0, vz = 0, moved = false;
    for (let e = 0; e < list.length; e++) {
      const r = list[e];
      if (!(r.mask & bones)) continue;
      for (let k = 0; k < p.b.length; k++) {
        if (!(r.mask & (1 << p.b[k]))) continue;
        const q = placed.part[k], dx = q[0] - r.at[0], dy = q[1] - r.at[1], dz = q[2] - r.at[2], w = p.w[k];
        vx += w * (r.w[1] * dz - r.w[2] * dy); vy += w * (r.w[2] * dx - r.w[0] * dz); vz += w * (r.w[0] * dy - r.w[1] * dx);
        moved = true;
      }
    }
    if (moved) give(d, vx, vy, vz);
  }
}
