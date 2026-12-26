// Fifteen seconds of dance: a stance with one hand at the hip and the other raised, original procedural routines
// (or an optional user-supplied motion JSON clip via `createMotionClip`), quick turns to both sides, and the stance again.
import * as THREE from 'three';
import { GENE, sampleDNA } from '../../src/dna.js';
import { createMotionClip } from '../../src/motion.js';

/** Slender athletic young woman (~1.715 m, 24 yr, BMI 18.5, ~7.9 heads tall, long lean legs & slim arms). */
const DANCER_DNA = (() => {
  const d = sampleDNA(55).slice();
  for (let i = 1; i <= 12; i++) d[GENE[`r${i}`]] = 0;
  Object.assign(d, {
    [GENE.strength]: 0.60,
    [GENE.frame]: -1.05,
    [GENE.leg]: 1.55,
    [GENE.reach]: 0.35,
    [GENE.hand]: -0.50,
    [GENE.foot]: -0.35,
    [GENE.breast]: 1.15,
    [GENE.waistHip]: -0.85,
    [GENE.visceral]: -1.25,
    [GENE.upperLower]: -0.75,
    [GENE.torso]: 0.25,
    [GENE.shoulderHip]: 0.15,
    [GENE.ribcage]: -0.80,
    [GENE.head]: -0.10,
    [GENE.asymmetry]: -0.35,
    [GENE.pigment]: 1.15,
  });
  return d;
})();
export const WHO = {
  kind: 'woman',
  seed: 55,
  age: 24,
  height: 1.715,
  bmi: 18.5,
  dna: DANCER_DNA,
  // Localized 100-300 cc subcutaneous adipose pads in key soft-tissue jiggle depots (toned flat tummy: bellyCc = 0)
  fatPads: { breastCc: 460, gluteCc: 285, thighCc: 240, bellyCc: 0 },
};
export const LENGTH = 15, LEAD = 1.8; // seconds; the lead is not shown: the dress settles on the body while it takes up the stance
// routine, the time at which it takes over, where in its loop it starts, seconds of the fade into it
export const PARTS = [
  { stance: true, from: -1.6, fade: 0.9 },
  { custom: 'shimmyBounce', from: 0.55, at: 0, fade: 0.35 },
  { custom: 'hipShakeWhip', from: 3.85, at: 0, fade: 0.30 },
  { custom: 'freezePose', from: 6.65, at: 0, fade: 0.20 }, // sharp stop: watch flesh, hair & mini-dress jiggle & swing!
  { custom: 'stepTouchBounce', from: 7.85, at: 0, fade: 0.42 },
  { custom: 'pivotSway', from: 10.45, at: 0, fade: 0.40 },
  { custom: 'finalPop', from: 13.15, at: 0, fade: 0.22 },
  { stance: true, from: 13.72, fade: 0.22 }, // snappy final freeze into poised stance so everything rebounds cleanly
];
export const TURN = { from: 10.6, to: 13.15, by: [[10.6, 11.35, 1.15], [11.35, 12.40, -2.3], [12.40, 13.15, 1.15]] }; // from, to, radians: to one side, across to the other, back
const ease = (t) => { const x = Math.min(1, Math.max(0, t)); return x * x * x * (x * (6 * x - 15) + 10); }, V = (x, y, z) => new THREE.Vector3(x, y, z);

/** How far she has turned, in radians. */
export const spin = (t) => TURN.by.reduce((a, [from, to, by]) => a + by * ease((t - from) / (to - from)), 0);

/** Turning bones and reaching with limbs, in metres of the world. */
function handles(c) {
  const b = c.human.byName, q = new THREE.Quaternion(), r = new THREE.Quaternion(), update = () => c.group.updateWorldMatrix(true, true), at = (n) => b[n].getWorldPosition(V()), facing = (n) => b[n].getWorldQuaternion(new THREE.Quaternion());
  const face = (n, to) => { b[n].quaternion.copy(b[n].parent.getWorldQuaternion(r).invert().multiply(to)); update(); }, turn = (n, by) => face(n, b[n].getWorldQuaternion(q).premultiply(by)), aim = (n, from, to) => turn(n, new THREE.Quaternion().setFromUnitVectors(from.normalize(), to.normalize()));
  const reach = (upper, lower, end, goal, pole) => { const A = at(upper), K = at(lower), E = at(end), l1 = A.distanceTo(K), l2 = K.distanceTo(E), d = Math.min(A.distanceTo(goal), l1 + l2 - 1e-4), dir = goal.clone().sub(A).normalize(), x = (d * d + l1 * l1 - l2 * l2) / (2 * d), side = pole.clone().addScaledVector(dir, -pole.dot(dir)).normalize(), knee = A.clone().addScaledVector(dir, x).addScaledVector(side, Math.sqrt(Math.max(0, l1 * l1 - x * x))); aim(upper, K.clone().sub(A), knee.clone().sub(A)); const K2 = at(lower); aim(lower, at(end).sub(K2), goal.clone().sub(K2)); };
  // the front of thigh and shin, as each bone sees it where the skeleton was built: turned towards `front` by the share `w`, so that the knee points over the toes
  const ahead = Object.fromEntries(['L', 'R'].flatMap((s) => ['Thigh', 'Calf', 'Foot'].map((n) => [`Bip01_${s}_${n}`, V(0, 0, 1).applyQuaternion(facing(`Bip01_${s}_${n}`).invert())])));
  const swivel = (n, end, front, w) => { const axis = at(end).sub(at(n)).normalize(), flat = (v) => v.addScaledVector(axis, -v.dot(axis)), f = flat(ahead[n].clone().applyQuaternion(facing(n))), g = flat(front.clone()); if (g.length() < 0.1 || f.length() < 0.1) return; turn(n, new THREE.Quaternion().setFromAxisAngle(axis, w * Math.atan2(f.clone().cross(g).dot(axis), f.dot(g)))); };
  const leg = (s, goal, hold, front, w = 1) => { const [t, k, f] = ['Thigh', 'Calf', 'Foot'].map((n) => `Bip01_${s}_${n}`); reach(t, k, f, goal, front); swivel(t, k, front, w); reach(t, k, f, goal, front); swivel(k, f, front, w); face(f, hold); };
  return { update, at, facing, face, turn, aim, reach, leg };
}

/**
 * The stance of the reference picture. The skeleton stands in the pose it was built in; `gap(side)` gives the clearance in metres between
 * that hand and the trunk.
 */
function takeStance(c, joints, gap, scale) {
  const { solve, setHand } = c.human, J = (n) => V(...joints(n)), { update, at, facing, face, turn, reach, leg } = handles(c), q = new THREE.Quaternion(), about = (x, y, z) => new THREE.Quaternion().setFromEuler(new THREE.Euler(x, y, z, 'YXZ')); update();
  // weight on her left leg: the pelvis tips and moves over it, the chest leans back the other way, both feet stay where they are
  const feet = ['L', 'R'].map((s) => [s, at(`Bip01_${s}_Foot`), facing(`Bip01_${s}_Foot`)]); feet[1][1].add(V(-0.025, 0, 0.05));
  c.group.position.add(V(0.028, -0.012, 0).multiplyScalar(scale)); update(); turn('Bip01_Pelvis', about(0, 0, 0.06)); turn('Bip01_Spine', about(0, 0, -0.05)); turn('Bip01_Spine2', about(0, 0.05, -0.05)); turn('Bip01_Head', about(0.03, 0.12, 0.06));
  for (const [s, goal, hold] of feet) leg(s, goal, hold, V(0, 0, 1));
  // hands: where the fingers point and where the palm looks
  const hand = (side, fingers, palm) => {
    const n = `Bip01_${side === 'left' ? 'L' : 'R'}_Hand`, w = J(`${side}_hand`), f = J(`${side}_hand_middle_1`).sub(w).normalize(), p = J(`${side}_hand_index_1`).sub(J(`${side}_hand_pinky_1`)).cross(f).multiplyScalar(side === 'left' ? -1 : 1).normalize(), basis = (y, z) => { const z2 = z.clone().addScaledVector(y, -z.dot(y)).normalize(); return new THREE.Matrix4().makeBasis(y.clone().cross(z2), y, z2); };
    q.setFromRotationMatrix(basis(fingers.clone().normalize(), palm).multiply(basis(f, p).transpose())); face(n, q);
  };
  const waist = J('spine_1'), shoulder = J('left_arm'); let out = 0.2;
  setHand('left', { curl: [0, 0.05, 0.08, 0.12, 0.16], spread: 0.2 }); setHand('right', { curl: [0, 0.1, 0.2, 0.3, 0.35], spread: 0.1 });
  for (let i = 0; i < 30; i++) { reach('Bip01_L_UpperArm', 'Bip01_L_Forearm', 'Bip01_L_Hand', V(out + 0.028, waist.y - 0.01, 0.0), V(0.8, 0.15, -0.75)); hand('left', V(-0.66, -0.28, 0.70), V(-0.75, 0.05, -0.66)); solve(); update(); const g = gap('left'); if (globalThis.process?.env.WATCH) console.log('hand', i, out.toFixed(3), g.toFixed(4)); if (g > 0.010 && g < 0.014) break; out += Math.max(-0.02, Math.min(0.02, 0.012 - g)); }
  reach('Bip01_R_UpperArm', 'Bip01_R_Forearm', 'Bip01_R_Hand', V(-shoulder.x - 0.075, shoulder.y + 0.03, 0.2), V(-0.35, -1, 0.1)); hand('right', V(0.28, 0.92, 0.12), V(0.45, -0.1, -0.9)); solve(); update();
}

/** Calls that put `actor` where it is at time t; every bone of its skeleton is set. */
export function choreograph(actor, rest, joints, gap, { clip = null } = {}) {
  const { character: c, root, rig } = actor, bones = c.human.skeleton.bones, group = c.group, take = () => ({ p: group.position.clone(), q: group.quaternion.clone(), b: bones.map((b) => [b.position.clone(), b.quaternion.clone()]) });
  const put = (s) => { group.position.copy(s.p); group.quaternion.copy(s.q); bones.forEach((b, i) => { b.position.copy(s.b[i][0]); b.quaternion.copy(s.b[i][1]); }); };
  const mix = (a, b, k) => ({ p: a.p.clone().lerp(b.p, k), q: a.q.clone().slerp(b.q, k), b: a.b.map(([p, q], i) => [p.clone().lerp(b.b[i][0], k), q.clone().slerp(b.b[i][1], k)]) });
  actor.sync(); rest(); group.position.set(0, 0, 0); group.quaternion.identity(); const stand = take(); const tool = handles(c), ankles = ['L', 'R'].map((s) => [s, tool.at(`Bip01_${s}_Foot`), tool.facing(`Bip01_${s}_Foot`)]); takeStance(c, joints, gap, actor.scaleFactor); const stance = take();
  const about = (x, y, z) => new THREE.Quaternion().setFromEuler(new THREE.Euler(x, y, z, 'YXZ'));
  const scale = actor.scaleFactor, shRest = V(...joints('left_arm')), wstRest = V(...joints('spine_1'));

  // Procedural athletic jiggle-shake routines (grounded IK feet + crisp bounces, shimmies, hip-pops, hair whips & freeze holds)
  const customPose = (name, u) => {
    put(stand); tool.update();
    let px = 0, py = -0.025, pz = 0;
    let pelX = 0, pelY = 0, pelZ = 0;
    let spX = 0, spY = 0, spZ = 0;
    let chX = 0, chY = 0, chZ = 0;
    let nkX = 0, nkY = 0, nkZ = 0;
    let hdX = 0, hdY = 0, hdZ = 0;
    let spread = 0.055, footLiftL = 0, footLiftR = 0;
    let handL = V(shRest.x + 0.14, wstRest.y + 0.12, 0.16), handR = V(-shRest.x - 0.14, wstRest.y + 0.12, 0.16);
    let poleL = V(0.75, -0.55, -0.35), poleR = V(-0.75, -0.55, -0.35);

    if (name === 'shimmyBounce') {
      // Snappy bouncy knee-pulses (~2.3 Hz) + quick alternating ribcage/shoulder shimmies (~4.6 Hz) + playful head bob
      const ph = u * Math.PI * 2 * 2.3;
      const bounce = Math.sin(ph);
      const sharpDrop = Math.pow(Math.max(0, -bounce), 1.65); // sharp cushioned catch at bottom -> strong vertical jiggle!
      const hop = Math.pow(Math.max(0, bounce), 2.2) * (u > 0.7 && u < 2.9 ? 1 : 0.35);
      py = -0.020 - 0.064 * sharpDrop + 0.032 * hop;
      px = 0.030 * Math.sin(ph * 0.5);
      pz = 0.014 * Math.sin(ph);
      footLiftL = 0.024 * hop;
      footLiftR = 0.024 * hop;

      const shim = Math.sin(u * Math.PI * 2 * 4.6) * (0.65 + 0.35 * Math.sin(u * 2.2));
      pelX = 0.055 * sharpDrop;
      pelY = -0.085 * shim;
      pelZ = 0.060 * Math.sin(ph * 0.5);
      spX = 0.045 * bounce;
      spY = 0.13 * shim;
      spZ = -0.045 * Math.sin(ph * 0.5);
      chX = 0.085 * bounce;
      chY = 0.25 * shim; // brisk ribcage/shoulder shimmy -> excites bust, upper arms, hair & dress neckline!
      chZ = 0.075 * Math.cos(u * Math.PI * 2 * 4.6);
      nkY = -0.10 * shim + 0.18 * Math.sin(ph * 0.5);
      hdX = 0.12 * Math.sin(ph - 0.45);
      hdY = -0.14 * shim + 0.28 * Math.sin(ph * 0.5);
      hdZ = 0.10 * Math.cos(ph * 0.5);

      const armPh = u * Math.PI * 2 * 2.3;
      // Keep arms out to the sides so close-up front & 3/4 bust/midriff shots remain 100% unobstructed
      handL = V(shRest.x + 0.21 + 0.04 * Math.sin(armPh), shRest.y - 0.12 + 0.07 * shim, 0.09 + 0.04 * Math.cos(armPh));
      handR = V(-shRest.x - 0.21 - 0.04 * Math.cos(armPh), shRest.y - 0.12 - 0.07 * shim, 0.09 + 0.04 * Math.sin(armPh));
      poleL = V(0.85, -0.45, -0.45);
      poleR = V(-0.85, -0.45, -0.45);
    } else if (name === 'hipShakeWhip') {
      // High-energy lateral + anteroposterior hip-shake pops (~2.45 Hz) + pelvic drops + two dramatic head-toss hair whips!
      const hPh = u * Math.PI * 2 * 2.45;
      const sway = Math.sin(hPh);
      const sharpSway = Math.tanh(1.45 * sway) / Math.tanh(1.45); // smooth, punchy lateral reversals without C0 acceleration spikes
      const drop = 0.5 - 0.5 * Math.cos(2 * hPh);
      const popBack = Math.sin(2 * hPh);
      spread = 0.084;
      px = 0.056 * sharpSway;
      py = -0.046 - 0.036 * drop;
      pz = -0.022 * popBack;

      pelX = 0.085 + 0.075 * popBack;
      pelY = 0.16 * sharpSway;
      pelZ = 0.19 * sharpSway;
      spX = -0.045 - 0.035 * drop;
      spY = -0.13 * sharpSway;
      spZ = -0.13 * sharpSway;
      chX = -0.025;
      chY = -0.11 * sharpSway + 0.14 * Math.sin(u * Math.PI * 2 * 4.9) * (u > 1.7 ? 1 : 0.35);
      chZ = -0.075 * sharpSway;

      // Two crisp hair-whip head tosses at u ~ 0.75 s and u ~ 1.85 s
      const whip1 = Math.exp(-(((u - 0.75) / 0.24) ** 2)) * Math.sin((u - 0.75) * 9.5);
      const whip2 = Math.exp(-(((u - 1.85) / 0.24) ** 2)) * -Math.sin((u - 1.85) * 9.5);
      const whip = whip1 + whip2;
      nkY = 0.32 * whip;
      nkZ = 0.14 * whip;
      hdX = 0.11 * Math.abs(whip) + 0.07 * Math.sin(hPh);
      hdY = 0.76 * whip - 0.10 * sharpSway;
      hdZ = 0.22 * whip;

      // Raised athletic dance arms well clear of torso so hips & mini-dress shake freely
      handL = V(shRest.x + 0.22, shRest.y + 0.06 + 0.04 * sharpSway, 0.16);
      handR = V(-shRest.x - 0.22, shRest.y + 0.06 - 0.04 * sharpSway, 0.16);
      poleL = V(0.85, -0.35, -0.35);
      poleR = V(-0.85, -0.35, -0.35);
    } else if (name === 'freezePose') {
      // Crisp completely still athletic pose right after the hip-shake drop -> pure soft-tissue & hair & dress rebound!
      spread = 0.075;
      px = 0.036;
      py = -0.046;
      pelX = 0.05; pelY = 0.08; pelZ = 0.10;
      spY = -0.05; spZ = -0.07;
      chY = -0.06; chZ = -0.06;
      hdX = 0.04; hdY = 0.14; hdZ = 0.08;
      handL = V(shRest.x + 0.19, wstRest.y + 0.10, 0.14);
      handR = V(-shRest.x - 0.20, shRest.y + 0.05, 0.18);
    } else if (name === 'finalPop') {
      // Snappy double-bounce + shoulder shimmy right before the final stance freeze
      const ph = u * Math.PI * 2 * 2.65;
      const bounce = Math.sin(ph);
      py = -0.028 - 0.040 * Math.pow(Math.max(0, -bounce), 1.5);
      px = 0.036 * Math.sin(ph);
      pelZ = 0.12 * Math.sin(ph);
      spZ = -0.09 * Math.sin(ph);
      chY = 0.22 * Math.sin(ph * 1.5);
      hdY = 0.38 * Math.sin(ph);
      hdZ = 0.14 * Math.cos(ph);
      handL = V(shRest.x + 0.20, shRest.y - 0.05, 0.17);
      handR = V(-shRest.x - 0.20, shRest.y + 0.02, 0.19);
    } else if (name === 'stepTouchBounce') {
      // Original procedural step-touch bounce with grounded alternating weight shifts and pumping arms
      const ph = u * Math.PI * 2 * 1.9;
      const sway = Math.sin(ph);
      const stepWave = Math.sin(ph * 0.5);
      const dip = 0.5 - 0.5 * Math.cos(2 * ph);
      spread = 0.072;
      px = 0.072 * stepWave;
      py = -0.024 - 0.044 * dip;
      pz = 0.018 * Math.sin(ph);
      footLiftL = 0.036 * Math.max(0, Math.sin(ph));
      footLiftR = 0.036 * Math.max(0, -Math.sin(ph));
      pelX = 0.055 * dip;
      pelY = 0.14 * stepWave;
      pelZ = 0.11 * stepWave;
      spX = -0.025 * dip;
      spY = -0.11 * stepWave;
      spZ = -0.08 * stepWave;
      chX = 0.04 * dip;
      chY = -0.14 * stepWave + 0.08 * sway;
      chZ = -0.05 * stepWave;
      nkY = 0.06 * stepWave;
      hdX = 0.06 * dip;
      hdY = 0.11 * stepWave;
      hdZ = -0.05 * sway;
      handL = V(shRest.x + 0.18 + 0.04 * sway, wstRest.y + 0.16 + 0.08 * Math.sin(ph), 0.17 + 0.05 * Math.cos(ph));
      handR = V(-shRest.x - 0.18 + 0.04 * sway, wstRest.y + 0.16 - 0.08 * Math.sin(ph), 0.17 - 0.05 * Math.cos(ph));
      poleL = V(0.82, -0.42, -0.35);
      poleR = V(-0.82, -0.42, -0.35);
    } else if (name === 'pivotSway') {
      // Original procedural sweeping torso/hip sway designed to drive dress flare during the double-spin
      const ph = u * Math.PI * 2 * 1.4;
      const sway = Math.sin(ph);
      const lift = Math.cos(ph);
      spread = 0.080;
      px = 0.052 * sway;
      py = -0.028 - 0.032 * (0.5 - 0.5 * Math.cos(2 * ph));
      pz = 0.020 * lift;
      pelX = 0.05 * lift;
      pelY = 0.18 * sway;
      pelZ = 0.14 * sway;
      spX = -0.03 * lift;
      spY = -0.14 * sway;
      spZ = -0.09 * sway;
      chY = -0.18 * sway;
      chZ = -0.08 * sway;
      hdX = 0.04 * lift;
      hdY = 0.16 * sway;
      hdZ = 0.07 * lift;
      handL = V(shRest.x + 0.23, shRest.y - 0.04 + 0.09 * lift, 0.15 + 0.04 * sway);
      handR = V(-shRest.x - 0.23, shRest.y + 0.04 - 0.09 * lift, 0.15 - 0.04 * sway);
      poleL = V(0.85, -0.38, -0.32);
      poleR = V(-0.85, -0.38, -0.32);
    }

    group.position.add(V(px, py, pz).multiplyScalar(scale));
    tool.update();
    tool.turn('Bip01_Pelvis', about(pelX, pelY, pelZ));
    tool.turn('Bip01_Spine', about(spX, spY, spZ));
    tool.turn('Bip01_Spine2', about(chX, chY, chZ));
    tool.turn('Bip01_Neck', about(nkX, nkY, nkZ));
    tool.turn('Bip01_Head', about(hdX, hdY, hdZ));

    for (const [side, base, hold] of ankles) {
      const s = side === 'L' ? 1 : -1;
      const goal = base.clone().add(V(s * spread, side === 'L' ? footLiftL : footLiftR, side === 'R' ? 0.03 : -0.01));
      tool.leg(side, goal, hold, V(s * 0.12, 0, 1));
    }
    tool.reach('Bip01_L_UpperArm', 'Bip01_L_Forearm', 'Bip01_L_Hand', handL, poleL);
    tool.reach('Bip01_R_UpperArm', 'Bip01_R_Forearm', 'Bip01_R_Hand', handR, poleR);
    c.human.setHand('left', { curl: [0, 0.15, 0.22, 0.28, 0.32], spread: 0.18 });
    c.human.setHand('right', { curl: [0, 0.15, 0.22, 0.28, 0.32], spread: 0.18 });
    c.human.solve();
    return take();
  };

  const clipPlayer = clip ? createMotionClip(clip, actor) : null;
  const pose = (i, t) => {
    if (i < 0) return stand;
    if (PARTS[i].stance) return stance;
    if (clipPlayer && PARTS[i].custom) {
      root.position.set(0, 0, 0);
      root.rotation.set(0, 0, 0);
      group.quaternion.identity();
      clipPlayer.apply(t - PARTS[i].from + (PARTS[i].at ?? 0));
      return take();
    }
    return customPose(PARTS[i].custom, t - PARTS[i].from);
  };
  // the turns: small quick steps on the spot. Each foot stands still while the body turns over it, then is lifted and set down ahead
  const step = 1 / 60, up = V(0, 1, 0), BEAT = 0.36, AIR = 0.16, yaw = (a) => new THREE.Quaternion().setFromAxisAngle(up, a);
  const footfall = (i, t) => { const u = (t - TURN.from) / BEAT + (i ? 0.5 : 0), n = Math.floor(u), begin = TURN.from + (n - (i ? 0.5 : 0)) * BEAT, stand = BEAT - AIR, held = (m) => spin(begin + m * BEAT + stand / 2), v = (t - begin - stand) / AIR, k = v > 0 ? ease(v) : 0; return { a: held(0) + (held(1) - held(0)) * k, lift: v > 0 ? 0.03 * Math.sin(Math.PI * v) ** 2 : 0 }; };
  const raw = (k) => {
    const t = k * step; let i = -1; while (i + 1 < PARTS.length && t >= PARTS[i + 1].from) i++;
    let s = pose(i, t); if (i >= 0) { const w = ease((t - PARTS[i].from) / PARTS[i].fade); if (w < 1) s = mix(pose(i - 1, t), s, w); }
    if (t <= TURN.from || t >= TURN.to + 0.15) return s; const a = spin(t), w = ease((t - TURN.from) / 0.35) * ease((TURN.to + 0.1 - t) / 0.35);
    const o = { p: s.p.clone().applyQuaternion(yaw(a)), q: yaw(a).multiply(s.q), b: s.b }; if (w <= 0) return o;
    put(o); tool.update(); ankles.forEach(([side, base, hold], j) => { const f = footfall(j, t), n = `Bip01_${side}_Foot`, goal = base.clone().multiply(V(1.05, 1, 1)).applyAxisAngle(up, f.a); goal.y += f.lift; tool.leg(side, tool.at(n).lerp(goal, w), tool.facing(n).slerp(yaw(f.a).multiply(hold), w), V(0, 0, 1).applyAxisAngle(up, f.a), w); }); c.human.solve(); return take();
  };
  // Running mean over ~0.055 s smooths C0 corners while preserving snappy 3-5 Hz shimmy/jiggle impulses
  const cache = new Map(), sample = (k) => { if (!cache.has(k)) cache.set(k, raw(k)); return cache.get(k); }, W = 0.018;
  return (t) => {
    const from = Math.ceil((t - 0.055) / step), to = Math.floor((t + 0.055) / step); for (const k of cache.keys()) if (k < from - 2) cache.delete(k);
    let s = null, sum = 0; for (let k = from; k <= to; k++) { const w = Math.exp(-0.5 * ((k * step - t) / W) ** 2); sum += w; s = s ? mix(s, sample(k), w / sum) : sample(k); }
    put(s); group.updateWorldMatrix(true, true); return s;
  };
}
