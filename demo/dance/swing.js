// A second, short dance for the satin shot of the film (act 6): step, sway and turn on the beat with floating arms, her face to the camera all the time.
// `node bake.mjs scene swing` bakes it into out/swing, apart from the long dance.
// She does not turn all the way round, so that her eyes never leave the camera.
import * as THREE from 'three';
import { handles, WHO } from './choreography.js';

export { WHO };
/** Her arms are up here. */
export const LOOK = { axillaHair: 'shaved' };
/** `breast`: share of the firmness that the long dance gives the breasts. 0.3 is some 0.8 kPa, as measured on women who move (0.5-1 kPa); samples in a laboratory are firmer. */
export const FLESH = { breast: 0.3 };
export const LEAD = 1.8, BEAT = 0.4, START = 0.75, LENGTH = 3.4; // seconds; START is the first beat that is seen
const DEG = Math.PI / 180, V = (x, y, z) => new THREE.Vector3(x, y, z), Y = V(0, 1, 0), yaw = (a) => new THREE.Quaternion().setFromAxisAngle(Y, a), about = (x, y, z) => new THREE.Quaternion().setFromEuler(new THREE.Euler(x, y, z, 'YXZ'));
const ease = (t) => { const x = Math.min(1, Math.max(0, t)); return x * x * x * (x * (6 * x - 15) + 10); };

/** A curve through [beat, value] that flows on through its points. */
function flow(keys) {
  const slope = keys.map((k, i) => (i && i < keys.length - 1 ? (keys[i + 1][1] - keys[i - 1][1]) / (keys[i + 1][0] - keys[i - 1][0]) : 0));
  return (u) => {
    if (u <= keys[0][0]) return keys[0][1]; if (u >= keys.at(-1)[0]) return keys.at(-1)[1]; const i = keys.findLastIndex((k) => k[0] <= u), h = keys[i + 1][0] - keys[i][0], x = (u - keys[i][0]) / h, x2 = x * x, x3 = x2 * x;
    return (2 * x3 - 3 * x2 + 1) * keys[i][1] + (x3 - 2 * x2 + x) * h * slope[i] + (3 * x2 - 2 * x3) * keys[i + 1][1] + (x3 - x2) * h * slope[i + 1];
  };
}
/** Several curves at once: rows of [beat, a, b, ...]. */
const flows = (names, rows) => { const f = names.map((_, i) => flow(rows.map((r) => [r[0], r[i + 1]]))); return (u) => Object.fromEntries(names.map((n, i) => [n, f[i](u)])); };

// Everything below counts in beats from START. Left and right are hers; the camera is in front (+z), her left is +x.
const TURN = flow([[-3, -12], [-1, -26], [0.2, -34], [1.6, 24], [2.6, 46], [3.6, 6], [4.7, -40], [5.8, -24], [7, -10]]); // degrees
const WEIGHT = flow([[-3, 0.3], [-1.2, 1], [0.35, -1], [1.45, 1], [2.45, -1], [3.45, 1], [4.4, -1], [5.4, 0.9], [6.6, -0.6]]); // on the left foot (1) or the right (-1)
const TRAVEL = flow([[-3, 0], [-1, 0.01], [0.4, -0.055], [1.5, -0.03], [2.5, -0.01], [3.5, 0.045], [4.5, 0.05], [6, 0.03]]);
// where each foot is: [beat it leaves, beat it lands, x, z (m), toes out to her left (degrees), height of the step]; between two steps it stands, but turns on its ball with the body
const STEPS = {
  L: [[0.62, 1.08, 0.03, -0.055, 12, 0.05], [2.66, 3.12, 0.155, 0.0, 34, 0.055], [4.62, 5.06, 0.10, 0.085, -14, 0.05]],
  R: [[-0.42, 0.06, -0.185, 0.02, -34, 0.055], [1.66, 2.1, -0.075, 0.10, 22, 0.05], [3.62, 4.08, -0.055, -0.03, -30, 0.055]],
};
// the heel comes up under the free leg, and before each step
const HEEL = {
  L: flow([[-3, 0], [-0.3, 4], [0.3, 30], [0.62, 38], [1.02, 24], [1.35, 4], [1.9, 2], [2.35, 26], [2.7, 36], [3.1, 14], [3.4, 2], [4.0, 8], [4.6, 34], [5.0, 26], [5.6, 20], [7, 12]]),
  R: flow([[-3, 8], [-0.9, 22], [-0.4, 36], [0.02, 16], [0.3, 2], [1.0, 8], [1.6, 36], [2.05, 20], [2.4, 3], [3.0, 14], [3.6, 38], [4.04, 18], [4.35, 2], [5.4, 10], [7, 4]]),
};
// arms: `out` from the side, `fwd` to the front, `elbow`, `roll` turns the bent forearm up; each arm comes up from below past the side, floats over and sinks again
const ARM = ['fwd', 'out', 'yaw', 'elbow', 'roll', 'palmTurn'], ARMS = {
  R: flows(ARM, [[-3, 10, 12, -4, 26, 0, -8], [-1, 26, 14, -10, 56, 0, -10], [0, 32, 28, -8, 74, 14, -12], [1, 26, 68, -2, 86, 44, -16], [2, 16, 100, 2, 90, 64, -18], [2.9, 10, 98, 4, 62, 58, -20], [3.8, 8, 62, 2, 38, 30, -18], [4.7, 14, 28, -6, 42, 8, -12], [5.6, 28, 18, -10, 66, 4, -10], [7, 32, 26, -8, 74, 12, -12]]),
  L: flows(ARM, [[-3, 6, 14, -4, 22, 0, -8], [-1, 2, 30, 0, 24, 8, -14], [0, 6, 38, 0, 28, 12, -16], [1, 24, 24, -8, 52, 6, -12], [2, 36, 18, -12, 80, 4, -10], [3, 32, 40, -6, 88, 26, -14], [4, 20, 84, 0, 90, 56, -18], [4.9, 14, 102, 2, 84, 64, -20], [5.8, 10, 94, 4, 58, 54, -20], [7, 8, 60, 2, 38, 28, -18]]),
};

/** Calls that put `actor` where it is at time t; every bone of its skeleton is set. */
export function choreograph(actor, rest) {
  const { character: c } = actor, bones = c.human.skeleton.bones, group = c.group, scale = actor.scaleFactor;
  const take = () => ({ p: group.position.clone(), q: group.quaternion.clone(), b: bones.map((b) => [b.position.clone(), b.quaternion.clone()]) });
  const put = (s) => { group.position.copy(s.p); group.quaternion.copy(s.q); bones.forEach((b, i) => { b.position.copy(s.b[i][0]); b.quaternion.copy(s.b[i][1]); }); };
  const mix = (a, b, k) => ({ p: a.p.clone().lerp(b.p, k), q: a.q.clone().slerp(b.q, k), b: a.b.map(([p, q], i) => [p.clone().lerp(b.b[i][0], k), q.clone().slerp(b.b[i][1], k)]) });
  actor.sync(); rest(); group.position.set(0, 0, 0); group.quaternion.identity(); const stand = take(), tool = handles(actor); tool.update();
  const feet = Object.fromEntries(['L', 'R'].map((s) => { const [f, t] = [`Bip01_${s}_Foot`, `Bip01_${s}_Toe0`], ankle = tool.at(f), ball = tool.at(t); return [s, { ankle, hold: tool.facing(f), toes: tool.facing(t), ball, up: ankle.clone().sub(ball) }]; })), headUp = tool.facing('Bip01_Head'), neckUp = tool.facing('Bip01_Neck');

  /** Ball of the foot, its direction and the height of the step. */
  const footAt = (s, u) => {
    const base = feet[s].ball, side = s === 'L' ? 1 : -1; let now = { x: base.x + side * 0.012, z: base.z + (s === 'L' ? -0.01 : 0.03), a: side * 9 }, lift = 0;
    for (const [from, to, x, z, a, high] of STEPS[s]) { if (u < from) break; const k = ease((u - from) / (to - from)), go = { x, z: base.z + z, a }; now = { x: now.x + (go.x - now.x) * k, z: now.z + (go.z - now.z) * k, a: now.a + (go.a - now.a) * k }; lift = k > 0 && k < 1 ? high * Math.sin(Math.PI * k) ** 1.4 : 0; }
    return { ...now, lift };
  };

  const pose = (t) => {
    const u = (t - START) / BEAT, w = WEIGHT(u), a = TURN(u) * DEG, late = TURN(u - 0.22) * DEG, early = TURN(u + 0.18) * DEG, bounce = 0.5 - 0.5 * Math.cos(2 * Math.PI * (u - 0.18)), up = (ARMS.L(u).out + ARMS.R(u).out) / 200;
    put(stand); tool.update(); group.quaternion.copy(yaw(a)); group.position.set(TRAVEL(u) + 0.047 * w, -0.030 - 0.036 * bounce, 0.012 * Math.sin(Math.PI * u)).multiplyScalar(scale); tool.update();
    // the hips lead, the ribs answer, the head stays with the camera
    const turned = (n, x, y, z) => tool.turn(n, yaw(a).multiply(about(x, y, z)).multiply(yaw(-a)));
    turned('Bip01_Pelvis', 0.05 + 0.03 * bounce, 0.10 * w, 0.135 * w); turned('Bip01_Spine', -0.02, late - a - 0.05 * w, -0.075 * w); turned('Bip01_Spine1', -0.03 * up, -0.05 * w, -0.065 * w); turned('Bip01_Spine2', -0.05 * up + 0.02 * bounce, (early - a) * 0.5 - 0.03 * w, -0.05 * w);
    for (const [s, m] of [['L', 1], ['R', -1]]) {
      const f = footAt(s, u), F = feet[s], heel = HEEL[s](u) * DEG, dir = yaw(f.a * DEG + 0.12 * a), tip = dir.clone().multiply(about(heel, 0, 0)), goal = V(f.x, F.ball.y + f.lift, f.z).add(F.up.clone().applyQuaternion(tip));
      tool.leg(s, goal, tip.clone().multiply(F.hold), V(m * 0.25, 0, 1).applyQuaternion(dir)); tool.face(`Bip01_${s}_Toe0`, dir.clone().multiply(about(f.lift * 3, 0, 0)).multiply(F.toes));
    }
    // a relaxed hand trails behind its arm: it hangs while the arm rises and floats up while the arm sinks
    for (const [s, side] of [['L', 'left'], ['R', 'right']]) {
      const now = ARMS[s](u), was = ARMS[s](u - 0.3), rise = (now.out - was.out) / 14, bend = (now.elbow - was.elbow) / 14, wave = Math.max(-1, Math.min(1, -0.55 * rise + 0.3 * bend)), lifted = Math.max(0, now.out - 40) / 80;
      tool.arm(s, { ...now, clavLift: -4 + 5 * lifted, clavReach: -1.2, palmShare: 0.72, wristExt: 2 - 17 * rise * (0.4 + 0.6 * lifted) - 10 * lifted, wristUlnar: 5 + 5 * bend });
      c.human.setHand(side, { curl: [0.10 + 0.03 * wave, 0.10 + 0.09 * wave, 0.19 + 0.10 * wave, 0.27 + 0.11 * wave, 0.33 + 0.12 * wave], spread: -0.02 + 0.03 * lifted });
    }
    tool.clearArms();
    // her face stays with the camera, a little down to it, and tilts with the sway
    { const at = tool.at('Bip01_Head'), chest = tool.facing('Bip01_Spine2'), to = Math.atan2(-at.x * 0.8, 3.4), look = about(0.09, to + 0.10 * a, -0.075 * WEIGHT(u - 0.25)).multiply(headUp); void chest; tool.face('Bip01_Neck', tool.facing('Bip01_Neck').slerp(look.clone().multiply(headUp.clone().invert()).multiply(neckUp), 0.5)); tool.face('Bip01_Head', look); }
    c.human.solve(); return take();
  };

  const step = 1 / 60, W = 0.02, cache = new Map(), raw = (k) => { const t = k * step, w = ease((t + 1.6) / 1.1); return w <= 0 ? stand : w < 1 ? mix(stand, pose(t), w) : pose(t); }, sample = (k) => { if (!cache.has(k)) cache.set(k, raw(k)); return cache.get(k); };
  return (t) => {
    const from = Math.ceil((t - 0.06) / step), to = Math.floor((t + 0.06) / step); for (const k of cache.keys()) if (k < from - 2) cache.delete(k);
    let s = null, sum = 0; for (let k = from; k <= to; k++) { const w = Math.exp(-0.5 * ((k * step - t) / W) ** 2); sum += w; s = s ? mix(s, sample(k), w / sum) : sample(k); }
    put(s); group.updateWorldMatrix(true, true); return s;
  };
}

/** Her face at time t: she looks into the camera and smiles a little; `usual` is the face of the long dance, of which the calm look at the camera is kept. */
export function faceAt(t, usual) {
  const u = (t - START) / BEAT, blink = [-1.4, 2.35, 5.3].reduce((s, b) => Math.max(s, 1 - Math.min(1, Math.abs(u - b) / (u < b ? 0.16 : 0.27))), 0) ** 0.8, e = usual(7.05), glow = 0.5 + 0.5 * Math.sin(u * 1.1);
  return { ...e, smileL: 0.98 + 0.12 * glow, smileR: 0.92 + 0.12 * glow, cheekRaiseL: 0.66 + 0.1 * glow, cheekRaiseR: 0.62 + 0.1 * glow, lidTightenL: 0.14, lidTightenR: 0.14, blinkL: blink, blinkR: blink, lidOpenL: 0.1 * (1 - blink), lidOpenR: 0.1 * (1 - blink), jawOpen: 0.07 + 0.04 * glow, lipPart: 0.36 + 0.1 * glow, upperLipRaiseL: 0.14, upperLipRaiseR: 0.13, lowerLipDepressL: 0.04, lowerLipDepressR: 0.04,
    innerBrowL: 0.12, innerBrowR: 0.10, outerBrowL: 0.20 + 0.08 * glow, outerBrowR: 0.16 + 0.08 * glow, headRoll: 0, headPitch: 0, headYaw: 0, eyeContact: 1, shyAmount: 0, shyYaw: 0, shyPitch: 0, saccadeYaw: 0.006 * Math.sin(u * 2.3), saccadePitch: 0.004 * Math.sin(u * 3.1 + 1) };
}
