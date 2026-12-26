// Curls with a dumbbell in each hand: elbows at the sides, the palms turning up on the way, and the trunk giving way to the weight.
//
//   const curl = createCurl(actor, { kg: 8 });  curl.pose(t);  curl.held;   // [{ side, kg, at, axis, radius, thick, grip }], for createDumbbells
//
// The arms hang as far from the body, and bend as far, as the dumbbells need to pass by it. The trunk leans back a little against the
// weight, which stays well over the feet.

import * as THREE from 'three';
import { DEG, SIDES, X, Y, Z, createPoser, curve, thereAndBack } from './poser.js';
import { smoothstep } from './vendor/geometry.js';

const TRUNK = [['Pelvis', 0.4], ['Spine', 0.7], ['Spine1', 0.9], ['Spine2', 1], ['Neck', 0.5], ['Head', 0.2]], OUT = 7 * DEG, STEPS = 24, FIST = [0.75, 0.8, 0.8, 0.8, 0.8];
const GIVES = 0.4; // how much of the weight's pull the trunk leans against; the rest moves the pressure towards the toes
const GRIP = 0.128, DENSE = 5200; // length of the handle between the heads; heads of iron in rubber, kg per cubic metre

/** A dumbbell for a set of ten: about a tenth of a woman's weight without fat, a seventh of a man's, less for the old. */
export function usualDumbbell({ weight, age, fat, kind }) { return Math.max(2, Math.round(weight * (1 - fat) * (kind === 'man' ? 0.145 : 0.095) * (1 - 0.008 * Math.max(0, age - 40)))); }

/** `kg`: weight of one dumbbell. `elbow`: degrees it bends at the top. `seconds`: up, wait, down, wait. */
export function createCurl(actor, { kg = usualDumbbell(actor.character.person), elbow: most = 128, seconds = [1.3, 0.25, 1.7, 0.45], mass } = {}) {
  const radius = Math.cbrt((kg / 2 / DENSE) / (Math.PI * 1.25)), thick = radius * 1.25, bare = createPoser(actor, { mass });
  // the handle lies in the fist: under the knuckles, across the palm
  const held = SIDES.map(({ s, hand }, k) => { const p = bare.palms[k]; return { side: s, kg, at: bare.V(hand).addScaledVector(p.ahead, 0.98).addScaledVector(p.out, 0.03).toArray(), axis: p.across.toArray(), radius, thick, grip: GRIP }; });
  const body = createPoser(actor, { mass: bare.mass, held }), { V, heel, tip, at, q } = body, period = seconds.reduce((a, b) => a + b, 0), up = thereAndBack(seconds), half = body.hipHalf + 0.02, over = heel + 0.46 * (tip - heel) - V(SIDES[0].foot).z;
  const hip = new THREE.Vector3(), ankle = new THREE.Vector3(), foot = new THREE.Quaternion(), out = new THREE.Quaternion(), _q = new THREE.Quaternion(), ahead = new THREE.Vector3(), balance = [0, 0, 0]; let aside = 0, wide = 10, ankles = 3 * DEG;

  /** All bones with the arms bent by a share of 0 to 1 and a lean of the trunk (radians, forwards). */
  function set(bent, lean) {
    const K = 5 * DEG, D = ankles, [upper, lower] = body.legs[0];
    body.trunk(TRUNK.map(([n, k]) => [n, lean * k]), hip.set(aside, body.ankle + lower * Math.cos(D) + upper * Math.cos(K - D), lower * Math.sin(D) - upper * Math.sin(K - D)));
    SIDES.forEach(({ m, foot: f }, k) => {
      foot.setFromAxisAngle(Y, m * OUT); body.leg(k, ankle.set(m * half, V(f).y - body.floor, 0), foot, foot, ahead.set(m * Math.sin(OUT), 0, Math.cos(OUT)));
      body.shoulder(k, 0); out.setFromAxisAngle(X, -(12 * bent * bent) * DEG).multiply(_q.setFromAxisAngle(Z, m * wide * DEG));
      body.freeArm(k, out, (10 + (most - 10) * bent) * DEG, -m * 82 * DEG * smoothstep(0.08, 0.62, bent));
    });
    return body.balance(balance);
  }
  for (let k = 0; k < 4; k++) aside -= set(0, 0)[0];
  { let lo = 0, hi = 9 * DEG; for (let k = 0; k < 20; k++) { ankles = (lo + hi) / 2; if (set(0, 0)[2] < over) lo = ankles; else hi = ankles; } } // leaning from the ankles, so that the trunk is upright while the arms hang
  const steady = (bent) => { let lo = -0.6, hi = 0.6; for (let k = 0; k < 24; k++) { const mid = (lo + hi) / 2; if (set(bent, mid)[2] < over) lo = mid; else hi = mid; } return (lo + hi) / 2; };
  const show = () => body.show(0, over, FIST, -0.6);

  // how close the heads come to the body on their way: metres between their surface and the skin, below 0 inside it
  const near = body.skinOf((n) => /_(Pelvis|Spine\d?|Thigh|Neck|Head)$/.test(n)).filter((_, i) => i % 5 === 0), head = new THREE.Vector3(), axis = new THREE.Vector3(), turn = new THREE.Quaternion();
  function room(bent) {
    set(bent, steady(bent) * GIVES); show(); const skin = body.skinAt(near); let least = Infinity;
    SIDES.forEach(({ hand }, k) => { turn.copy(q[hand]); axis.fromArray(held[k].axis).applyQuaternion(turn); for (const e of [-1, 1]) {
      head.fromArray(held[k].at).sub(V(hand)).applyQuaternion(turn).add(at[hand]).addScaledVector(axis, e * (GRIP + thick) / 2); head.z -= over;
      for (const p of skin) { const x = p[0] - head.x, y = p[1] - head.y, z = p[2] - head.z, a = x * axis.x + y * axis.y + z * axis.z, r = Math.sqrt(Math.max(0, x * x + y * y + z * z - a * a)) - radius, l = Math.abs(a) - thick / 2; least = Math.min(least, r > 0 && l > 0 ? Math.hypot(r, l) : Math.max(r, l)); }
    } });
    return least;
  }
  const FREE = 0.008, way = (from, to) => Math.min(...[0, 0.2, 0.4, 0.6, 0.8].map((u) => room(from + (to - from) * u)));
  while (wide < 30 && way(0, 0.9) < FREE) wide += 2;
  while (most > 90 && room(1) < FREE) most -= 4;
  aside = 0; for (let k = 0; k < 4; k++) aside -= set(0, 0)[0];
  const leans = Array.from({ length: STEPS + 1 }, (_, i) => steady(i / STEPS) * GIVES), leanAt = curve(leans);

  return {
    mode: 'curl', period, kg, held, elbow: most, wide, lean: leans[STEPS] / DEG, bent: up,
    stands: () => true, phase: (t) => ((t / period) % 1 + 1) % 1,
    pose(t) { const b = up(t); set(b, leanAt(b)); show(); return 0; },
  };
}
