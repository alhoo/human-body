// Push-ups on hands and toes, for any body: straight from the heels to the shoulders, hands wider than those.
//
//   const push = createPushUp(actor);  push.pose(t);  push.palms;   // where the hands bear on the floor, for jointLoads
//
// Toes and hands stay where they are. How far the elbows bend says how high the shoulders are, and that how steep the body is. Whose chest
// or belly would touch the floor goes less deep.

import * as THREE from 'three';
import { DEG, SIDES, X, Y, Z, createPoser, curve, id, thereAndBack } from './poser.js';

const STEPS = 24, HEADING = 8 * DEG, FREE = 0.03, WIDE = 0.13;

/** `elbow`: degrees it bends at the bottom. `seconds`: down, wait, up, wait. */
export function createPushUp(actor, { elbow: most = 90, seconds = [1.4, 0.2, 1.2, 0.5], mass } = {}) {
  const body = createPoser(actor, { mass }), { V, at, q, palms } = body, period = seconds.reduce((a, b) => a + b, 0), down = thereAndBack(seconds), size = body.arms[0][0] + body.arms[0][1];
  const hip = new THREE.Vector3(), ankle = new THREE.Vector3(), foot = new THREE.Quaternion(), flat = new THREE.Quaternion(), front = new THREE.Vector3(), elbows = new THREE.Vector3(), tmp = new THREE.Vector3(), wrists = SIDES.map(() => new THREE.Vector3()), hands = SIDES.map((_, k) => body.flatHand(k, HEADING));
  let toeUp = 0;

  /** Everything but the arms, with the trunk `lean` radians from upright; toes stand at z = 0. `low`: how deep, 0 to 1, for the shoulder blades. */
  function set(lean, low) {
    front.set(0, 0, 1).applyAxisAngle(X, lean); foot.setFromAxisAngle(X, lean - (18 - 10 * low) * DEG);
    const l = SIDES[0], [upper, lower] = body.legs[0]; ankle.copy(body.offset[l.toe]).applyQuaternion(foot).negate(); ankle.y += V(l.toe).y - body.floor + toeUp;
    hip.set(0, (upper + lower) * 0.998, 0).applyAxisAngle(X, lean).add(tmp.set(0, ankle.y, ankle.z));
    body.trunk([['Pelvis', lean], ['Spine', lean], ['Spine1', lean], ['Spine2', lean], ['Neck', lean - 10 * DEG], ['Head', lean - 24 * DEG]], hip);
    SIDES.forEach(({ m }, k) => { ankle.x = m * body.hipHalf; body.leg(k, ankle, foot, flat, front); body.shoulder(k, (10 - 20 * low) * DEG); });
  }
  const reachAt = (elbow) => { const [a, b] = body.arms[0]; return Math.sqrt(a * a + b * b + 2 * a * b * Math.cos(elbow)); };
  const START = 8 * DEG, bend = (low) => START + (most * DEG - START) * low;
  /** The lean at which the shoulders are as far from the wrists as the elbows allow. */
  function leanFor(low) { const want = reachAt(bend(low)); let lo = 45 * DEG, hi = 100 * DEG; for (let k = 0; k < 26; k++) { const mid = (lo + hi) / 2; set(mid, low); if ((at[SIDES[0].arm].distanceTo(wrists[0]) + at[SIDES[1].arm].distanceTo(wrists[1])) / 2 > want) lo = mid; else hi = mid; } return (lo + hi) / 2; }
  function arms() { SIDES.forEach(({ m }, k) => body.fixedArm(k, wrists[k], hands[k], elbows.set(m * 0.75, 0.15, -0.7))); }
  const fingers = SIDES.map(() => [-1, -0.5, -0.5, -0.5, -0.5]), thumbs = SIDES.map(() => 0.6), show = () => body.show(0, middle, fingers, 0.5, thumbs); let middle = 0;

  // the hands stand under the shoulders and wider, so that the forearms are nearly upright at the bottom, and as high as the flesh of the palm holds the wrist
  let high = 0.04; const place = () => { for (let k = 0; k < 2; k++) SIDES.forEach(({ m, arm }, i) => { set(leanFor(0), 0); wrists[i].set(at[arm].x + m * WIDE, high, at[arm].z); }); };
  set(62 * DEG, 0); SIDES.forEach(({ m, arm }, i) => wrists[i].set(at[arm].x + m * WIDE, high, at[arm].z)); place();
  const handSkin = body.skinOf((n) => /_Hand$|_hand_/.test(n)), toeSkin = body.skinOf((n) => /_(Toe0|Foot)$/.test(n)), trunkSkin = body.skinOf((n) => /_(Pelvis|Spine\d?|Thigh|Neck)$/.test(n)).filter((_, i) => i % 2 === 0), lowest = (which) => body.skinAt(which).reduce((l, p) => Math.min(l, p[1]), Infinity);
  // fingers and thumbs lie as low as the palm, whatever the shape of the hand
  { const of = (s, part) => body.skinOf((n) => new RegExp(part).test(n) && (n.includes(`_${s[0].toUpperCase()}_`) || n.startsWith(s))), parts = SIDES.map(({ side }) => ['_Hand$', 'thumb', 'index', 'middle', 'ring', 'pinky'].map((p) => of(side, p))), from = SIDES.map(() => [0, -1, -1, -1, -1]), to = SIDES.map(() => [1.2, 0.4, 0.4, 0.4, 0.4]); // the thumb rises with its turn, the fingers sink with their curl
    set(leanFor(0), 0); arms(); for (let round = 0; round < 7; round++) { SIDES.forEach((_, k) => from[k].forEach((a, f) => { const mid = (a + to[k][f]) / 2; if (f) fingers[k][f] = mid; else thumbs[k] = mid; })); show(); parts.forEach(([palm, ...rest], k) => { const level = lowest(palm); rest.forEach((skin, f) => { const above = lowest(skin) > level + 0.001; if (above === (f > 0)) from[k][f] = f ? fingers[k][f] : thumbs[k]; else to[k][f] = f ? fingers[k][f] : thumbs[k]; }); }); } }
  for (let k = 0; k < 2; k++) { set(leanFor(0), 0); arms(); show(); high -= lowest(handSkin); toeUp -= lowest(toeSkin); for (const w of wrists) w.y = high; place(); }
  while (most > 40) { set(leanFor(1), 1); arms(); show(); if (lowest(trunkSkin) > FREE) break; most -= 5; }
  const table = Array.from({ length: STEPS + 1 }, (_, i) => leanFor(i / STEPS)), leanAt = curve(table), rise = [];
  // the toes roll a little as the body sinks: the skin of the foot stays on the floor
  for (let i = 0; i <= 4; i++) { set(leanAt(i / 4), i / 4); arms(); show(); rise.push(lowest(toeSkin)); } const riseAt = curve(rise), base = toeUp;
  middle = (wrists[0].z) / 2;

  // the palm bears on its heel most, for the forearm stands on that, and less on the knuckles
  set(leanAt(0), 0); arms(); const spots = SIDES.flatMap(({ s, m, hand }, k) => [[0.012, 1], [0.075, 0.4]].flatMap(([ahead, may]) => [-0.022, 0.022].map((aside) => ({ side: s, may, at: tmp.set(wrists[k].x + m * Math.sin(HEADING) * ahead + aside, 0, wrists[k].z + ahead).sub(at[hand]).applyQuaternion(q[hand].clone().invert()).add(V(hand)).toArray() }))));

  return {
    mode: 'pushUp', period, elbow: most, palms: spots, down, incline: [90 - table[0] / DEG, 90 - table[STEPS] / DEG],
    stands: () => true, phase: (t) => ((t / period) % 1 + 1) % 1,
    pose(t) { const d = down(t); toeUp = base - riseAt(d); set(leanAt(d), d); arms(); show(); return 0; },
  };
}
