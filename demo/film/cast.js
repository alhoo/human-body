// Actors who can act: hands that reach, heads and eyes that follow, lids that blink, mouths that sing the song.
import * as THREE from 'three';
import { createHuman } from '../../src/character.js';
import { bendCharacter } from '../../src/correctives.js';
import { createFaceExpression } from '../../src/faceExpression.js';
import { blendSpeechWithExpression } from '../../src/lipSync.js';
import { poseIdle } from '../../src/motion.js';
import { mouthAt } from './lyrics.js';

/** Steps for hair over a stretch of time, all about as long as each other: long steps after short ones, or very short ones, throw it about. */
export const evenly = (time) => Math.max(1, Math.round(time * 90));
/** Hair put back in place on a head that keeps still: it leaves the skin slowly before anything moves. */
export const rested = (hair) => { hair.reset(); for (let i = 0; i < 40; i++) hair.update(1 / 50); };
export const DEG = Math.PI / 180, clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x)), lerp = (a, b, t) => a + (b - a) * t;
export const ease = (a, b, x) => { const u = clamp((x - a) / (b - a)); return u * u * (3 - 2 * u); };
/** Overshoots and settles: for gags and pops. */
export const spring = (x, f = 3.2, d = 5.5) => (x <= 0 ? 0 : 1 - Math.exp(-d * x) * Math.cos(2 * Math.PI * f * x));
export const bump = (x, at, w) => Math.exp(-(((x - at) / w) ** 2));
export const V = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z);
const Z = V(0, 0, 1), q1 = new THREE.Quaternion(), q2 = new THREE.Quaternion(), e1 = new THREE.Euler(0, 0, 0, 'YXZ'), m1 = new THREE.Matrix4(), m2 = new THREE.Matrix4();
/** What the camera needs of a performer. `hold`: another moment of the same frame, in which only the bones move on: flesh and face are the ones just worked out; `sees(p)`: is this one near the picture? */
export const economy = { hold: false, sees: () => true };
const NOSHADOW = /nail|eyes|cornea|lidshadow|meniscus|caruncle|brow|lash|teeth|tongue/i;
export function shadows(root) { root.traverse((o) => { if (!o.isMesh) return; const no = NOSHADOW.test(o.name); o.castShadow = !no; o.receiveShadow = !no; o.frustumCulled = false; }); }

export function performer(people, learned, { bend = true, blink = 1, parent, ...who }) {
  const actor = createHuman(people, { parent, ...who }), { character: c, root } = actor, by = c.human.byName; root.scale.setScalar(1 / actor.scaleFactor); shadows(root);
  const face = createFaceExpression(people, c), flesh = bend && learned ? bendCharacter(people, learned, c) : null; shadows(root); // teeth and tongue came with the face
  const bone = (n) => by[`Bip01_${n}`] ?? by[n], at = (n) => bone(n).getWorldPosition(V()), seed = who.seed ?? 1;
  const spots = new Map(), fingers = {}, lifted = { L: 0, R: 0 };
  const p = {
    actor, c, root, by, bone, at, flesh, who,
    place(x, z, yaw = 0, y = 0) { root.position.set(x, y, z); root.rotation.set(0, yaw, 0); root.updateMatrixWorld(true); return p; },
    /** Take up a pose: standing at ease unless another is given. */
    begin(t, pose = null) { p.brow = null; lifted.L = lifted.R = 0; for (const s of ['L', 'R']) fingers[s] = { curl: [0.02, -0.06, 0.0, 0.06, 0.12], spread: -0.06 }; (pose ?? ((s) => poseIdle(actor, s + seed * 1.7)))(t); root.updateMatrixWorld(true); return p; },
    /** Turn a bone by degrees, on top of its pose. */
    turn(name, x = 0, y = 0, z = 0, w = 1) { bone(name).quaternion.premultiply(q1.setFromEuler(e1.set(x * w * DEG, y * w * DEG, z * w * DEG, 'YXZ'))); return p; },
    set(name, x, y, z, w = 1) { q1.setFromEuler(e1.set(x * DEG, y * DEG, z * DEG, 'YXZ')); bone(name).quaternion.slerp(q1, w); return p; },
    /** Roll the hand about the forearm: 90 and more turns the palm up. */
    twist(side, deg, w = 1) { const b = bone(`${side}_Hand`); b.quaternion.premultiply(q1.setFromAxisAngle(V().copy(b.position).normalize(), (side === 'L' ? 1 : -1) * deg * w * DEG)); return p; },
    /** Turn a hand so that its fingers point along `up` and its palm looks along `face` (directions of the world). */
    palm(side, up, face, w = 1) {
      p.update(); const h = bone(`${side}_Hand`), n = (f) => by[`${side === 'L' ? 'left' : 'right'}_hand_${f}_1`].position, f = n('middle').clone().normalize(), z = n('index').clone().sub(n('pinky')).cross(f).multiplyScalar(side === 'L' ? -1 : 1), basis = (m, y, q) => { const Y = y.clone().normalize(), Zz = q.clone().addScaledVector(Y, -q.dot(Y)).normalize(); return m.makeBasis(V().crossVectors(Y, Zz), Y, Zz); };
      q1.setFromRotationMatrix(basis(m1, up, face).multiply(basis(m2, f, z).transpose())); h.parent.getWorldQuaternion(q2); h.quaternion.slerp(q2.invert().multiply(q1), w); return p.update();
    },
    /** A point fixed to the head: x to her left, y up, z out of the face, metres from the head joint. */
    face(x, y, z) { const h = bone('Head'); return V(x, y, z).applyQuaternion(h.getWorldQuaternion(q2)).add(h.getWorldPosition(V())); },
    /** Fingers: curl and spread, by `w` of the way from what they were last told in this pose. */
    hand(side, curl, spread = 0.1, w = 1) { const was = fingers[side], to = [0, 1, 2, 3, 4].map((i) => lerp(was.curl[i], Array.isArray(curl) ? curl[i] : curl, w)); fingers[side] = { curl: to, spread: lerp(was.spread, spread, w) }; c.human.setHand(side === 'L' ? 'left' : 'right', fingers[side]); return p; },
    update() { root.updateMatrixWorld(true); return p; },
    /** Between the eyes, for the camera to focus on. */
    eyes() { const h = bone('Head'); return V(0, 0.075, 0.095).applyQuaternion(h.getWorldQuaternion(q2)).add(h.getWorldPosition(V())); },
    /** Where a spot of the resting skin is now, with its normal: for callouts and macro cameras. */
    skin(restPos, restNorm = [0, 0, 1]) {
      const key = restPos.map((x) => x.toFixed(4)).join(); let s = spots.get(key);
      if (!s) { s = { d: Infinity }; for (const m of [c.meshes.head, c.meshes.body]) { const r = m.geometry.getAttribute('restPos'); if (r) for (let i = 0; i < r.count; i++) { const d = (r.getX(i) - restPos[0]) ** 2 + (r.getY(i) - restPos[1]) ** 2 + (r.getZ(i) - restPos[2]) ** 2; if (d < s.d) { s.d = d; s.m = m; s.i = i; } } } spots.set(key, s); }
      root.updateMatrixWorld(true); s.m.skeleton.update(); const point = s.m.getVertexPosition(s.i, V()).applyMatrix4(s.m.matrixWorld), b = s.m.skeleton.bones[s.m.geometry.getAttribute('skinIndex').getX(s.i)]; return { point, normal: V(...restNorm).normalize().transformDirection(b.matrixWorld) };
    },
    /** Bring a wrist to a point of the world, the elbow towards `pole` (a direction). `via`: a turn of the upper arm that a half-done reach swings past; without it an arm that starts nearly opposite may change its way from one frame to the next. */
    reach(side, goal, pole, w = 1, via = null) {
      if (w <= 0) return p; p.update(); const up = bone(`${side}_UpperArm`), fore = bone(`${side}_Forearm`), hand = bone(`${side}_Hand`), a = at(`${side}_UpperArm`).distanceTo(at(`${side}_Forearm`)), b = at(`${side}_Forearm`).distanceTo(at(`${side}_Hand`)), u0 = up.quaternion.clone(), f0 = fore.quaternion.clone();
      const plan = () => { // shoulder, elbow and wrist. An arm nears its full length softly: a locked elbow snaps
        const S = at(`${side}_UpperArm`), to = goal.clone().sub(S), far = (a + b) * 0.93, give = (a + b) * 0.065, want = Math.max(to.length(), Math.abs(a - b) + 0.02), d = want < far ? want : far + give * (1 - Math.exp((far - want) / give)); to.normalize();
        const x = (d * d + a * a - b * b) / (2 * d), out = pole.clone().addScaledVector(to, -pole.dot(to)).normalize(); return { S, T: S.clone().addScaledVector(to, d), E: S.clone().addScaledVector(to, x).addScaledVector(out, Math.sqrt(Math.max(0, a * a - x * x))) };
      };
      // the collarbone goes up with the arm, about a fifth of the way
      { const { S, E } = plan(), high = E.sub(S).angleTo(V(0, -1, 0).applyQuaternion(bone('Spine2').getWorldQuaternion(q2))) / DEG, to = lerp(lifted[side], Math.max(0, high - 45) * 0.22, w); bone(`${side}_Clavicle`).quaternion.premultiply(q1.setFromAxisAngle(Z, (side === 'L' ? 1 : -1) * (to - lifted[side]) * DEG)); lifted[side] = to; p.update(); }
      const { S, T, E } = plan();
      // the elbow is a hinge: the forearm folds towards the front of the arm as it was built
      const basis = (m, d0, f0_) => { const y = d0.clone().normalize(), z = f0_.clone().addScaledVector(y, -f0_.dot(y)).normalize(); return m.makeBasis(V().crossVectors(y, z), y, z); };
      const rest = fore.position.clone(), restFore = hand.position.clone(), arm = E.clone().sub(S), lower = T.clone().sub(E), R = basis(m1, arm, lower).multiply(basis(m2, rest, Z).transpose()); q1.setFromRotationMatrix(R);
      up.parent.getWorldQuaternion(q2); up.quaternion.copy(q2.invert().multiply(q1)); up.updateMatrixWorld(true);
      const now = restFore.normalize().applyQuaternion(up.getWorldQuaternion(new THREE.Quaternion())); q1.setFromUnitVectors(now, lower.normalize()); up.getWorldQuaternion(q2); fore.quaternion.copy(q2.clone().invert().multiply(q1).multiply(q2));
      if (w < 1) { const to = up.quaternion.clone(); up.quaternion.copy(via ? u0.slerp(via, w).slerp(via.clone().slerp(to, w), w) : u0.slerp(to, w)); fore.quaternion.copy(f0.slerp(fore.quaternion, w)); } return p.update();
    },
    /** Head and eyes to a point of the world; `head` is the head's share of the way. */
    look(goal, w = 1, { head = 0.75, roll = 0, pitch = 0, yaw = 0 } = {}) {
      p.update(); const chest = bone('Spine2').getWorldQuaternion(q2).invert(), eyes = at('Head').add(V(0, 0.07, 0.06)), d = goal.clone().sub(eyes).normalize().applyQuaternion(chest), Y = clamp(Math.atan2(d.x, d.z), -1.25, 1.25), X = clamp(-Math.asin(clamp(d.y, -1, 1)), -0.62, 0.72);
      const hy = Y * head + yaw * DEG, hx = X * head + pitch * DEG; for (const [n, s] of [['Neck', 0.42], ['Head', 0.58]]) { q1.setFromEuler(e1.set(hx * s, hy * s, roll * DEG * s, 'YXZ')); bone(n).quaternion.slerp(q1, w); }
      p.gaze = [clamp(Y - hy, -0.5, 0.5) * w, clamp(-(X - hx), -0.35, 0.35) * w]; return p.update();
    },
    /** Face and flesh. `sing`: how much of the song's words come from this mouth. */
    end(t, mood = {}, { sing = 0, gaze = null, blinks = blink } = {}) {
      let w = { ...mood }; if (sing > 0) { const m = mouthAt(t); if (m) { w = blendSpeechWithExpression(mood, m.weights, { speechAmount: sing }); w.jawOpen = clamp((w.jawOpen ?? 0) * 1.55); w.lipPart = clamp((w.lipPart ?? 0) * 1.15); } }
      if (blinks) { const every = 3.1 + (seed % 5) * 0.37, s = (t + seed * 0.83) % every; const b = s < 0.17 ? (s < 0.065 ? s / 0.065 : 1 - (s - 0.065) / 0.105) : 0; w.blinkL = Math.max(w.blinkL ?? w.blink ?? 0, b); w.blinkR = Math.max(w.blinkR ?? w.blink ?? 0, b); delete w.blink; }
      const g = gaze ?? p.gaze ?? [0, 0]; c.human.setGaze(g[0] + 0.012 * Math.sin(t * 2.1 + seed), g[1]); c.human.solve(); root.updateMatrixWorld(true); p.gaze = null; if (!economy.sees(p)) return p;
      if (economy.hold) return p;
      flesh?.update(); face.update({ ...w, gazePitch: clamp(-g[1], -0.28, 0.28) * -1 }); return p;
    },
  };
  return p;
}

// ---- things people do with their arms
/** Hands on the hips; `w` can be [left, right]. */
export function akimbo(p, w = 1) { const [l, r] = Array.isArray(w) ? w : [w, w], q = p.bone('Pelvis').getWorldQuaternion(new THREE.Quaternion()); for (const [s, k, v] of [['L', 1, l], ['R', -1, r]]) if (v > 0) { const hip = p.at(`${s}_Thigh`); p.reach(s, hip.add(V(k * p.hipOut, 0.11, 0.035).applyQuaternion(q)), V(k, -0.05, -0.62).applyQuaternion(q), v); p.set(`${s}_Hand`, 12, k * 8, k * -48, v); p.hand(s, [0.1, 0.35, 0.4, 0.45, 0.5], 0.1, v); } return p; }
/** Forearms up, fists by the head: the strongman. */
export function flex(p, w = 1, pump = 0) { const q = p.bone('Spine2').getWorldQuaternion(new THREE.Quaternion()); for (const [s, k] of [['L', 1], ['R', -1]]) { const S = p.at(`${s}_UpperArm`); p.reach(s, S.clone().add(V(k * 0.235, 0.235 + pump * 0.02, 0.05).applyQuaternion(q)), V(k * 0.9, -0.25, 0.02).applyQuaternion(q), w); p.hand(s, 0.95, 0, w); } return p; }
/** An arm up and a wave of the hand. */
export function wave(p, side, t, w = 1, [out, up] = [0.26, 0.34]) { const k = side === 'L' ? 1 : -1, q = p.root.getWorldQuaternion(new THREE.Quaternion()), S = p.at(`${side}_UpperArm`), s = Math.sin(t * 13); p.reach(side, S.add(V(k * (out + 0.07 * s), up, 0.16).applyQuaternion(q)), V(k, -0.7, -0.1).applyQuaternion(q), w); p.set(`${side}_Hand`, -8, 0, k * -14 * s, w); return p.hand(side, 0.04, 0.55, w); }
/** Both arms thrown up. */
export function hurray(p, w = 1, wide = 0.3) { const q = p.root.getWorldQuaternion(new THREE.Quaternion()); for (const [s, k] of [['L', 1], ['R', -1]]) { const S = p.at(`${s}_UpperArm`); p.reach(s, S.add(V(k * wide, 0.46, 0.09).applyQuaternion(q)), V(k, -0.2, 0.1).applyQuaternion(q), w, new THREE.Quaternion().setFromAxisAngle(V(0, 0, 1), k * 0.7)); p.hand(s, 0.05, 0.7, w); } return p; }
