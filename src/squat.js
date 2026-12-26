// Squats, for any body: feet planted, arms rising in front, and always in balance.
//
//   const squat = createSquat(actor);  squat.pose(t);   // the same calls as a walk of createGait: period, stands, pose
//
// How far the knees bend is given. How far the trunk leans follows from it: just so far that the weight stays over the middle of the feet,
// which is why people with long thighs lean further. Who would have to lean too far lets the knees come further forward, and who runs out
// of that as well does not go as deep.

import * as THREE from 'three';
import { DEG, SIDES, X, Y, Z, createPoser, curve, thereAndBack } from './poser.js';
import { smoothstep } from './vendor/geometry.js';

const TRUNK = [['Pelvis', 1], ['Spine', 0.98], ['Spine1', 0.95], ['Spine2', 0.9], ['Neck', 0.5], ['Head', 0.2]]; // how much of the lean each takes: the back stays straight, the eyes ahead
const OUT = 9 * DEG, STEPS = 48;

/** `knees`: degrees they bend at the bottom. `lean`: the most the trunk may lean, in degrees. `seconds`: down, wait, up, wait. */
export function createSquat(actor, { knees = 105, lean: mostLean = 45, seconds = [1.7, 0.3, 1.4, 0.6], mass } = {}) {
  const body = createPoser(actor, { mass }), { V, heel, tip } = body, period = seconds.reduce((a, b) => a + b, 0), depth = thereAndBack(seconds), half = body.hipHalf + 0.035;
  const over = heel + 0.46 * (tip - heel) - V(SIDES[0].foot).z; // where the weight belongs, from the ankles forward
  const hip = new THREE.Vector3(), ankle = new THREE.Vector3(), foot = new THREE.Quaternion(), out = new THREE.Quaternion(), _q = new THREE.Quaternion(), ahead = new THREE.Vector3(), balance = [0, 0, 0];
  let ankles = 26, aside = 0, stand = 3 * DEG;

  /** All bones for a depth of 0 to 1 and a lean of the trunk (radians). -> where the balance point is */
  function set(depth, lean) {
    const D = stand + (ankles * DEG - stand) * depth, K = (6 + (knees - 6) * depth) * DEG, [upper, lower] = body.legs[0], raise = smoothstep(0, 0.8, depth);
    body.trunk(TRUNK.map(([n, k]) => [n, lean * k]), hip.set(aside, body.ankle + lower * Math.cos(D) + upper * Math.cos(K - D), (lower * Math.sin(D) - upper * Math.sin(K - D)) * Math.cos(OUT)));
    SIDES.forEach(({ m, foot: f }, k) => {
      foot.setFromAxisAngle(Y, m * OUT); body.leg(k, ankle.set(m * half, V(f).y - body.floor, 0), foot, foot, ahead.set(m * Math.sin(OUT), 0, Math.cos(OUT)));
      // arms: from beside the body to straight ahead, whatever the trunk does; the collarbone follows a little
      body.shoulder(k, 6 * DEG * raise); out.setFromAxisAngle(X, -(4 + 84 * raise) * DEG).multiply(_q.setFromAxisAngle(Z, m * (7 - 5 * raise) * DEG));
      body.freeArm(k, out, (12 - 6 * raise) * DEG, m * 70 * DEG * raise);
    });
    return body.balance(balance);
  }

  // bodies are not quite the same left and right: the hips stand where both feet carry the same
  for (let k = 0; k < 4; k++) aside -= set(0, 0.03)[0];
  { let lo = 0, hi = 9 * DEG; for (let k = 0; k < 20; k++) { stand = (lo + hi) / 2; if (set(0, 0.03)[2] < over) lo = stand; else hi = stand; } } // who stands leans from the ankles, not from the hips
  /** The lean that keeps the balance at a depth; the further it is, the further forward the weight. */
  const steady = (depth) => { let lo = -0.15, hi = 1.4; for (let k = 0; k < 26; k++) { const mid = (lo + hi) / 2; if (set(depth, mid)[2] < over) lo = mid; else hi = mid; } return (lo + hi) / 2; };
  while (steady(1) > mostLean * DEG) { if (ankles < 36) ankles++; else if (knees > 60) knees -= 3; else break; }
  const leans = Array.from({ length: STEPS + 1 }, (_, i) => steady(i / STEPS)), leanAt = curve(leans);

  return {
    mode: 'squat', period, depth, knees, ankles, lean: leans[STEPS] / DEG,
    stands: () => true, phase: (t) => ((t / period) % 1 + 1) % 1,
    pose(t) { const d = depth(t); set(d, leanAt(d)); body.show(0, over, [0.12, 0.12, 0.14, 0.16, 0.18]); return 0; }, // the middle of the feet stays under the root
  };
}
