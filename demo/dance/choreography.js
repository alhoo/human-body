// Fifteen seconds of dance: a poised contrapposto stance, original procedural routines (or an optional
// user-supplied motion JSON clip via `createMotionClip`), quick turns to both sides, and the stance again.
import * as THREE from 'three';
import { createArmClearance } from '../../src/armClearance.js';
import { GENE, sampleDNA } from '../../src/dna.js';
import { hanging } from '../../src/gaitAngles.js';
import { personLimits } from '../../src/limits.js';
import { createMotionClip } from '../../src/motion.js';
import { BONE } from '../../src/vendor/bases.js';
import { clamp } from '../../src/vendor/geometry.js';

const DEG = Math.PI / 180;
const X_AXIS = new THREE.Vector3(1, 0, 0), Y_AXIS = new THREE.Vector3(0, 1, 0);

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
  { custom: 'shimmyBounce', from: 0.55, at: 0, fade: 0.38 },
  { custom: 'hipShakeWhip', from: 3.85, at: 0, fade: 0.32 },
  { custom: 'freezePose', from: 6.65, at: 0, fade: 0.22 }, // sharp stop: watch flesh, hair & mini-dress jiggle & swing!
  { custom: 'stepTouchBounce', from: 7.85, at: 0, fade: 0.42 },
  { custom: 'pivotSway', from: 10.45, at: 0, fade: 0.40 },
  { custom: 'finalPop', from: 13.15, at: 0, fade: 0.24 },
  { stance: true, from: 13.72, fade: 0.26 }, // snappy final freeze into poised stance so everything rebounds cleanly
];
export const TURN = { from: 10.6, to: 13.15, by: [[10.6, 11.35, 1.15], [11.35, 12.40, -2.3], [12.40, 13.15, 1.15]] }; // from, to, radians: to one side, across to the other, back
const ease = (t) => { const x = Math.min(1, Math.max(0, t)); return x * x * x * (x * (6 * x - 15) + 10); }, V = (x, y, z) => new THREE.Vector3(x, y, z);

/** How far she has turned, in radians. */
export const spin = (t) => TURN.by.reduce((a, [from, to, by]) => a + by * ease((t - from) / (to - from)), 0);

/**
 * Anatomical limb & upper-body controller:
 *   - 2-bone swivel-aligned leg IK for grounded footwork
 *   - Scapulohumeral clavicle poise + body-close humerus/elbow/forearm/wrist articulation measured from
 *     vertical hang (`hangUpper`, `hangFore`) and palm-facing-thigh (`palmToThigh`), so shoulders stay low,
 *     elbows hang naturally near the waist, forearm twist rolls smoothly across the radius/ulna helpers,
 *     wrists trail with musical follow-through, and fingers form soft, living lyrical cascades.
 */
export function handles(actor) {
  const c = actor.character;
  const b = c.human.byName, q = new THREE.Quaternion(), r = new THREE.Quaternion();
  const update = () => c.group.updateWorldMatrix(true, true);
  const at = (n) => b[n].getWorldPosition(V());
  const facing = (n) => b[n].getWorldQuaternion(new THREE.Quaternion());
  const face = (n, to) => { b[n].quaternion.copy(b[n].parent.getWorldQuaternion(r).invert().multiply(to)); update(); };
  const turn = (n, by) => face(n, b[n].getWorldQuaternion(q).premultiply(by));
  const aim = (n, from, to) => turn(n, new THREE.Quaternion().setFromUnitVectors(from.normalize(), to.normalize()));
  const reach = (upper, lower, end, goal, pole) => {
    const A = at(upper), K = at(lower), E = at(end), l1 = A.distanceTo(K), l2 = K.distanceTo(E);
    const d = Math.min(A.distanceTo(goal), l1 + l2 - 1e-4), dir = goal.clone().sub(A).normalize();
    const x = (d * d + l1 * l1 - l2 * l2) / (2 * d);
    const side = pole.clone().addScaledVector(dir, -pole.dot(dir)).normalize();
    const knee = A.clone().addScaledVector(dir, x).addScaledVector(side, Math.sqrt(Math.max(0, l1 * l1 - x * x)));
    aim(upper, K.clone().sub(A), knee.clone().sub(A));
    const K2 = at(lower);
    aim(lower, at(end).sub(K2), goal.clone().sub(K2));
  };
  const ahead = Object.fromEntries(['L', 'R'].flatMap((s) => ['Thigh', 'Calf', 'Foot'].map((n) => [`Bip01_${s}_${n}`, V(0, 0, 1).applyQuaternion(facing(`Bip01_${s}_${n}`).invert())])));
  const swivel = (n, end, front, w) => {
    const axis = at(end).sub(at(n)).normalize(), flat = (v) => v.addScaledVector(axis, -v.dot(axis));
    const f = flat(ahead[n].clone().applyQuaternion(facing(n))), g = flat(front.clone());
    if (g.length() < 0.1 || f.length() < 0.1) return;
    turn(n, new THREE.Quaternion().setFromAxisAngle(axis, w * Math.atan2(f.clone().cross(g).dot(axis), f.dot(g))));
  };
  const leg = (s, goal, hold, front, w = 1) => {
    const [t, k, f] = ['Thigh', 'Calf', 'Foot'].map((n) => `Bip01_${s}_${n}`);
    reach(t, k, f, goal, front); swivel(t, k, front, w);
    reach(t, k, f, goal, front); swivel(k, f, front, w);
    face(f, hold);
  };

  // Precompute body-specific vertical hang & palm-to-thigh axes in rest pose
  const J = c.host.joints;
  const hang = hanging(J);
  const JV = (idx) => new THREE.Vector3(...J[idx]);
  const armSides = [['L', 1, 'left'], ['R', -1, 'right']].map(([s, m, side]) => {
    const along = JV(BONE[`Bip01_${s}_Hand`]).sub(JV(BONE[`Bip01_${s}_Forearm`])).normalize();
    const knIdx = b[`${side}_hand_index_1`].position;
    const knPnk = b[`${side}_hand_pinky_1`].position;
    const out = new THREE.Vector3().crossVectors(knIdx, knPnk).multiplyScalar(-m).normalize();
    const across = new THREE.Vector3().subVectors(knPnk, knIdx).normalize();
    const hung = out.clone().applyQuaternion(hang[`${s}_Forearm`]);
    const palmToThigh = Math.atan2(hung.z, -m * hung.x) * m;
    return { s, m, side, hangUpper: hang[`${s}_UpperArm`], hangFore: hang[`${s}_Forearm`], along, out, across, palmToThigh };
  });
  const clearance = createArmClearance(c, actor.scaleFactor || 1);
  const limits = personLimits(c.person);

  const _e = new THREE.Euler(0, 0, 0, 'YXZ');
  const _qChest = new THREE.Quaternion(), _qClav = new THREE.Quaternion(), _qSwing = new THREE.Quaternion();
  const _qArm = new THREE.Quaternion(), _qElbow = new THREE.Quaternion(), _qForeBase = new THREE.Quaternion();
  const _qFore = new THREE.Quaternion(), _qHand = new THREE.Quaternion(), _qTmp = new THREE.Quaternion();

  /**
   * Pose one arm relative to the chest (`Bip01_Spine2`) in degrees:
   *   - `out`: abduction away from vertical down (6-20° keeps arms naturally close to the body)
   *   - `fwd`: forward swing (+ forward, - back)
   *   - `yaw`: humerus axial rotation (+ turns forearm across front, - opens forearm slightly outward)
   *   - `elbow`: elbow hinge bend in degrees
   *   - `roll`: turn of the upper arm about itself; with the arm out to the side, + lifts the bent forearm
   *   - `palmTurn`: additional forearm supination (+) / pronation (-) from facing the thigh
   *   - `wristExt`: dorsal extension (+) / volar flexion (-) continuing the forearm curve
   *   - `wristUlnar`: ulnar (+) / radial (-) poise
   */
  const arm = (sideKey, {
    clavLift = -4.2,
    clavReach = -1.2,
    fwd = 4,
    out = 9,
    yaw = -4,
    elbow = 18,
    roll = 0,
    palmShare = 0.85,
    palmTurn = -8,
    wristExt = 5,
    wristUlnar = 4,
  } = {}) => {
    const info = armSides[sideKey === 'L' || sideKey === 0 ? 0 : 1];
    const { s, m, hangUpper, hangFore, along, out: palmOut, across, palmToThigh } = info;

    _qChest.copy(b.Bip01_Pelvis.quaternion)
      .multiply(b.Bip01_Spine.quaternion)
      .multiply(b.Bip01_Spine1.quaternion)
      .multiply(b.Bip01_Spine2.quaternion);

    // Scapulohumeral coupling: shoulders sit low & open at rest, rising smoothly only if the arm lifts high
    const elev = Math.hypot(fwd, out);
    const autoLift = Math.max(0, elev - 38) * 0.22;
    _e.set(-m * clavReach * DEG, 0, m * (clavLift + autoLift) * DEG, 'YXZ');
    b[`Bip01_${s}_Clavicle`].quaternion.setFromEuler(_e);
    _qClav.copy(_qChest).multiply(b[`Bip01_${s}_Clavicle`].quaternion);

    _e.set(-fwd * DEG, m * yaw * DEG, m * out * DEG, 'YXZ');
    _qSwing.setFromEuler(_e);
    if (roll) _qSwing.multiply(_qTmp.setFromAxisAngle(Y_AXIS, m * roll * DEG));
    _qArm.copy(_qChest).multiply(_qSwing).multiply(hangUpper);
    b[`Bip01_${s}_UpperArm`].quaternion.copy(_qClav).invert().multiply(_qArm);

    _qElbow.setFromAxisAngle(X_AXIS, -elbow * DEG);
    _qForeBase.copy(_qChest).multiply(_qSwing).multiply(_qElbow).multiply(hangFore);
    const totalTurn = palmToThigh * palmShare + m * palmTurn * DEG;
    _qTmp.setFromAxisAngle(along, totalTurn * 0.5);
    _qFore.copy(_qForeBase).multiply(_qTmp);
    b[`Bip01_${s}_Forearm`].quaternion.copy(_qArm).invert().multiply(_qFore);

    _qTmp.setFromAxisAngle(along, totalTurn);
    _qHand.copy(_qForeBase).multiply(_qTmp);
    if (wristExt) _qHand.multiply(_qTmp.setFromAxisAngle(across, -m * wristExt * DEG));
    if (wristUlnar) _qHand.multiply(_qTmp.setFromAxisAngle(palmOut, m * wristUlnar * DEG));
    b[`Bip01_${s}_Hand`].quaternion.copy(_qFore).invert().multiply(_qHand);
  };

  /**
   * Expressive lyrical dancer hand: soft elongated index-to-pinky cascade, naturally settled thumb,
   * and subtle musical ripple (`wave` in [-1, 1], `lyrical` in [0, 1] elongates fingers in flowing lines).
   */
  const dancerHand = (side, { lyrical = 0.45, wave = 0, spread = -0.05 } = {}) => {
    const open = 0.20 * lyrical;
    c.human.setHand(side, {
      curl: [
        0.08 - 0.03 * lyrical + 0.025 * wave,
        -0.06 - open + 0.055 * wave,
        0.00 - 0.82 * open + 0.048 * Math.sin(wave * 1.4 - 0.35),
        0.06 - 0.58 * open + 0.042 * Math.sin(wave * 1.4 - 0.70),
        0.12 - 0.36 * open + 0.038 * Math.sin(wave * 1.4 - 1.05),
      ],
      spread: spread + 0.06 * lyrical + 0.025 * wave,
    });
  };

  const clearArms = () => {
    c.human.solve();
    actor.root.updateMatrixWorld(true);
    clearance.clear(actor.root, limits);
    c.human.solve();
    update();
  };

  return { update, at, facing, face, turn, aim, reach, leg, arm, dancerHand, clearArms };
}

/**
 * Poised contrapposto dance stance: weight settled over her left leg, subtle feminine S-curve through
 * pelvis and ribcage, low open shoulders, right arm draped softly down her side, left forearm gently
 * poised low beside her left hip with soft lyrical hands.
 */
function takeStance(actor, tool, gap, scale) {
  const c = actor.character;
  const { update, at, facing, turn, leg, arm, dancerHand, clearArms } = tool;
  const about = (x, y, z) => new THREE.Quaternion().setFromEuler(new THREE.Euler(x, y, z, 'YXZ'));
  update();

  // Weight settled over her left supporting leg; right foot lightly poised slightly ahead with soft turnout
  const feet = ['L', 'R'].map((s) => [s, at(`Bip01_${s}_Foot`), facing(`Bip01_${s}_Foot`)]);
  feet[0][1].add(V(-0.010, 0, -0.008));
  feet[1][1].add(V(-0.018, 0, 0.052));
  c.group.position.add(V(0.026, -0.014, 0.004).multiplyScalar(scale));
  update();
  turn('Bip01_Pelvis', about(0.02, -0.045, 0.068));
  turn('Bip01_Spine', about(0.01, 0.020, -0.042));
  turn('Bip01_Spine1', about(-0.015, 0.025, -0.025));
  turn('Bip01_Spine2', about(-0.022, 0.035, -0.035));
  turn('Bip01_Neck', about(0.01, 0.045, 0.020));
  turn('Bip01_Head', about(0.025, 0.085, 0.045));
  for (const [s, goal, hold] of feet) {
    const out = s === 'R' ? -0.18 : 0.08;
    leg(s, goal, hold, V(out, 0, 1));
  }

  dancerHand('left', { lyrical: 0.38, wave: 0.15, spread: -0.04 });
  dancerHand('right', { lyrical: 0.32, wave: -0.10, spread: -0.06 });

  // Tune left low-hip arm drape so the hand clears the satin dress at the hip cleanly (~16-24 mm)
  let leftOut = 10.5;
  for (let i = 0; i < 16; i++) {
    arm('L', { clavLift: -4.4, clavReach: -1.4, fwd: 11, out: leftOut, yaw: -7, elbow: 36, palmShare: 0.86, palmTurn: -10, wristExt: 7, wristUlnar: 5 });
    arm('R', { clavLift: -4.2, clavReach: -1.2, fwd: 3.5, out: 7.2, yaw: -3, elbow: 14, palmShare: 0.88, palmTurn: -6, wristExt: 4.5, wristUlnar: 4 });
    c.human.solve();
    update();
    const g = gap('left');
    if (g > 0.016 && g < 0.026) break;
    leftOut = clamp(leftOut + clamp((0.020 - g) * 95, -2.0, 2.0), 7.5, 22);
  }
  clearArms();
}

/** Calls that put `actor` where it is at time t; every bone of its skeleton is set. */
export function choreograph(actor, rest, joints, gap, { clip = null } = {}) {
  void joints;
  const { character: c, root } = actor, bones = c.human.skeleton.bones, group = c.group;
  const take = () => ({ p: group.position.clone(), q: group.quaternion.clone(), b: bones.map((b) => [b.position.clone(), b.quaternion.clone()]) });
  const put = (s) => { group.position.copy(s.p); group.quaternion.copy(s.q); bones.forEach((b, i) => { b.position.copy(s.b[i][0]); b.quaternion.copy(s.b[i][1]); }); };
  const mix = (a, b, k) => ({ p: a.p.clone().lerp(b.p, k), q: a.q.clone().slerp(b.q, k), b: a.b.map(([p, q], i) => [p.clone().lerp(b.b[i][0], k), q.clone().slerp(b.b[i][1], k)]) });
  actor.sync(); rest(); group.position.set(0, 0, 0); group.quaternion.identity();
  const stand = take();
  const tool = handles(actor);
  const ankles = ['L', 'R'].map((s) => [s, tool.at(`Bip01_${s}_Foot`), tool.facing(`Bip01_${s}_Foot`)]);
  takeStance(actor, tool, gap, actor.scaleFactor);
  const stance = take();
  const about = (x, y, z) => new THREE.Quaternion().setFromEuler(new THREE.Euler(x, y, z, 'YXZ'));
  const scale = actor.scaleFactor;

  // Procedural dance routines: grounded contrapposto footwork, crisp soft-tissue/dress impulses,
  // low relaxed shoulders, arms moving naturally close to the body, supple wrists & lyrical hands.
  const customPose = (name, u) => {
    put(stand); tool.update();
    let px = 0, py = -0.022, pz = 0;
    let pelX = 0, pelY = 0, pelZ = 0;
    let spX = 0, spY = 0, spZ = 0;
    let chX = 0, chY = 0, chZ = 0;
    let nkX = 0, nkY = 0, nkZ = 0;
    let hdX = 0, hdY = 0, hdZ = 0;
    let spreadL = 0.018, spreadR = 0.018, footFwdL = -0.008, footFwdR = 0.024, footLiftL = 0, footLiftR = 0;
    let kneeTurnL = 0.10, kneeTurnR = -0.14;
    let armL = {}, armR = {};
    let handL = { lyrical: 0.42, wave: 0, spread: -0.04 };
    let handR = { lyrical: 0.42, wave: 0, spread: -0.04 };

    if (name === 'shimmyBounce') {
      // Snappy bouncy knee-pulses (~2.3 Hz) + brisk ribcage/shoulder shimmies (~4.6 Hz);
      // elbows stay low and close beside the waist so silhouette stays sleek and bust remains completely clear
      const ph = u * Math.PI * 2 * 2.3;
      const bounce = Math.sin(ph);
      const sharpDrop = Math.pow(Math.max(0, -bounce), 1.65);
      const hop = Math.pow(Math.max(0, bounce), 2.2) * (u > 0.7 && u < 2.9 ? 1 : 0.35);
      const halfSin = Math.sin(ph * 0.5), halfCos = Math.cos(ph * 0.5);
      py = -0.018 - 0.062 * sharpDrop + 0.030 * hop;
      px = 0.028 * halfSin;
      pz = 0.013 * bounce;
      spreadL = 0.016; spreadR = 0.018;
      footLiftL = 0.022 * hop;
      footLiftR = 0.022 * hop;

      const shim = Math.sin(u * Math.PI * 2 * 4.6) * (0.65 + 0.35 * Math.sin(u * 2.2));
      pelX = 0.050 * sharpDrop;
      pelY = -0.082 * shim;
      pelZ = 0.062 * halfSin;
      spX = 0.038 * bounce;
      spY = 0.12 * shim;
      spZ = -0.044 * halfSin;
      chX = -0.018 + 0.075 * bounce;
      chY = 0.24 * shim;
      chZ = 0.065 * Math.cos(u * Math.PI * 2 * 4.6);
      nkY = -0.10 * shim + 0.16 * halfSin;
      hdX = 0.10 * Math.sin(ph - 0.45);
      hdY = -0.14 * shim + 0.24 * halfSin;
      hdZ = 0.09 * halfCos;

      // Arms drape naturally beside the ribs (out ~10-15°), alternating subtle low forearm rhythm
      const armWave = Math.sin(ph - 0.4), wrTrail = Math.cos(ph - 0.4);
      armL = {
        clavLift: -4.2 - 0.9 * shim,
        clavReach: -1.4,
        fwd: 11 + 8 * halfSin + 3 * shim,
        out: 10.5 + 3.2 * (0.5 + 0.5 * armWave),
        yaw: -9 - 4 * halfSin,
        elbow: 34 + 10 * sharpDrop + 5 * halfSin,
        palmShare: 0.85,
        palmTurn: -10 + 6 * wrTrail,
        wristExt: 7 + 5.5 * wrTrail,
        wristUlnar: 4.5,
      };
      armR = {
        clavLift: -4.2 + 0.9 * shim,
        clavReach: -1.4,
        fwd: 11 - 8 * halfSin - 3 * shim,
        out: 10.5 + 3.2 * (0.5 - 0.5 * armWave),
        yaw: -9 + 4 * halfSin,
        elbow: 34 + 10 * sharpDrop - 5 * halfSin,
        palmShare: 0.85,
        palmTurn: -10 - 6 * wrTrail,
        wristExt: 7 - 5.5 * wrTrail,
        wristUlnar: 4.5,
      };
      handL = { lyrical: 0.46, wave: wrTrail, spread: -0.03 };
      handR = { lyrical: 0.46, wave: -wrTrail, spread: -0.03 };
    } else if (name === 'hipShakeWhip') {
      // Lateral + anteroposterior hip-shake pops (~2.45 Hz) + two dramatic head-toss hair whips;
      // elbows stay low along the sides so rear back/waist/glute hourglass contour stays clean & natural
      const hPh = u * Math.PI * 2 * 2.45;
      const sway = Math.sin(hPh), swayCos = Math.cos(hPh);
      const sharpSway = Math.tanh(1.45 * sway) / Math.tanh(1.45);
      const drop = 0.5 - 0.5 * Math.cos(2 * hPh);
      const popBack = Math.sin(2 * hPh);
      spreadL = 0.028; spreadR = 0.028;
      px = 0.052 * sharpSway;
      py = -0.042 - 0.034 * drop;
      pz = -0.020 * popBack;

      pelX = 0.082 + 0.072 * popBack;
      pelY = 0.16 * sharpSway;
      pelZ = 0.185 * sharpSway;
      spX = -0.042 - 0.032 * drop;
      spY = -0.125 * sharpSway;
      spZ = -0.125 * sharpSway;
      chX = -0.026;
      chY = -0.105 * sharpSway + 0.13 * Math.sin(u * Math.PI * 2 * 4.9) * (u > 1.7 ? 1 : 0.35);
      chZ = -0.070 * sharpSway;

      // Two crisp hair-whip head tosses at u ~ 0.75 s and u ~ 1.85 s
      const whip1Env = Math.exp(-(((u - 0.75) / 0.32) ** 2));
      const whip2Env = Math.exp(-(((u - 1.85) / 0.32) ** 2));
      const whip1 = Math.exp(-(((u - 0.75) / 0.24) ** 2)) * Math.sin((u - 0.75) * 9.5);
      const whip2 = Math.exp(-(((u - 1.85) / 0.24) ** 2)) * -Math.sin((u - 1.85) * 9.5);
      const whip = whip1 + whip2;
      nkY = 0.32 * whip;
      nkZ = 0.14 * whip;
      hdX = 0.11 * Math.abs(whip) + 0.07 * sway;
      hdY = 0.76 * whip - 0.10 * sharpSway;
      hdZ = 0.22 * whip;

      // Counter-swaying low Latin arms close to the ribs, with a soft lyrical forearm accent on each whip
      armL = {
        clavLift: -4.1,
        clavReach: -1.3,
        fwd: 13 - 9 * sharpSway + 14 * whip1Env,
        out: 11.5 + 5.0 * Math.max(0, -sharpSway) + 4 * whip1Env,
        yaw: -10 + 6 * whip1Env,
        elbow: 36 + 10 * drop + 14 * whip1Env,
        palmShare: 0.84,
        palmTurn: -12 + 12 * swayCos,
        wristExt: 8 + 6 * swayCos,
        wristUlnar: 4.5,
      };
      armR = {
        clavLift: -4.1,
        clavReach: -1.3,
        fwd: 13 + 9 * sharpSway + 14 * whip2Env,
        out: 11.5 + 5.0 * Math.max(0, sharpSway) + 4 * whip2Env,
        yaw: -10 + 6 * whip2Env,
        elbow: 36 + 10 * drop + 14 * whip2Env,
        palmShare: 0.84,
        palmTurn: -12 - 12 * swayCos,
        wristExt: 8 - 6 * swayCos,
        wristUlnar: 4.5,
      };
      handL = { lyrical: 0.50 + 0.18 * whip1Env, wave: swayCos, spread: -0.02 };
      handR = { lyrical: 0.50 + 0.18 * whip2Env, wave: -swayCos, spread: -0.02 };
    } else if (name === 'freezePose') {
      // Poised contrapposto still freeze right after the hip-shake drop -> pure soft-tissue, hair & dress rebound!
      spreadL = -0.008; spreadR = 0.022;
      footFwdL = -0.012; footFwdR = 0.054;
      footLiftR = 0.014;
      kneeTurnL = 0.06; kneeTurnR = 0.05;
      px = 0.032;
      py = -0.032;
      pelX = 0.040; pelY = 0.075; pelZ = 0.098;
      spX = -0.015; spY = -0.046; spZ = -0.064;
      chX = -0.026; chY = -0.056; chZ = -0.052;
      hdX = 0.030; hdY = 0.125; hdZ = 0.062;

      // Left arm draped softly down her side; right forearm gently poised low near her waist/hip with inward palm
      armL = {
        clavLift: -4.4,
        clavReach: -1.4,
        fwd: 6.0,
        out: 8.8,
        yaw: -3,
        elbow: 18,
        palmShare: 0.88,
        palmTurn: -4,
        wristExt: 5.5,
        wristUlnar: 3.5,
      };
      armR = {
        clavLift: -4.0,
        clavReach: -1.2,
        fwd: 16,
        out: 12.5,
        yaw: -7,
        elbow: 42,
        palmShare: 0.86,
        palmTurn: -4,
        wristExt: 8.5,
        wristUlnar: 3.5,
      };
      handL = { lyrical: 0.38, wave: -0.15, spread: -0.06 };
      handR = { lyrical: 0.48, wave: 0.20, spread: -0.04 };
    } else if (name === 'finalPop') {
      // Snappy double-bounce + shoulder shimmy settling arms down smoothly into the final stance
      const ph = u * Math.PI * 2 * 2.65;
      const bounce = Math.sin(ph), bCos = Math.cos(ph);
      const drop = Math.pow(Math.max(0, -bounce), 1.5);
      spreadL = 0.018; spreadR = 0.020;
      py = -0.024 - 0.038 * drop;
      px = 0.032 * bounce;
      pelZ = 0.105 * bounce;
      spZ = -0.078 * bounce;
      chX = -0.020;
      chY = 0.19 * Math.sin(ph * 1.5);
      hdY = 0.32 * bounce;
      hdZ = 0.12 * bCos;

      armL = {
        clavLift: -4.2,
        clavReach: -1.3,
        fwd: 12 + 5 * bounce,
        out: 11.5 + 3 * drop,
        yaw: -8,
        elbow: 34 + 8 * drop,
        palmShare: 0.85,
        palmTurn: -10 + 5 * bCos,
        wristExt: 7 + 4 * bCos,
        wristUlnar: 4.5,
      };
      armR = {
        clavLift: -4.2,
        clavReach: -1.3,
        fwd: 8 - 5 * bounce,
        out: 9.5 + 3 * drop,
        yaw: -6,
        elbow: 22 + 8 * drop,
        palmShare: 0.86,
        palmTurn: -8 - 5 * bCos,
        wristExt: 6 - 4 * bCos,
        wristUlnar: 4.5,
      };
      handL = { lyrical: 0.45, wave: bCos, spread: -0.03 };
      handR = { lyrical: 0.40, wave: -bCos, spread: -0.04 };
    } else if (name === 'stepTouchBounce') {
      // Grounded alternating step-touch weight shifts with natural opposing Cuban/groove arm swing close to ribs
      const ph = u * Math.PI * 2 * 1.9;
      const sway = Math.sin(ph), swayCos = Math.cos(ph);
      const stepWave = Math.sin(ph * 0.5), stepCos = Math.cos(ph * 0.5);
      const dip = 0.5 - 0.5 * Math.cos(2 * ph);
      spreadL = 0.024 + 0.014 * Math.max(0, stepWave);
      spreadR = 0.024 + 0.014 * Math.max(0, -stepWave);
      px = 0.066 * stepWave;
      py = -0.022 - 0.042 * dip;
      pz = 0.016 * sway;
      footLiftL = 0.034 * Math.max(0, sway);
      footLiftR = 0.034 * Math.max(0, -sway);
      pelX = 0.050 * dip;
      pelY = 0.135 * stepWave;
      pelZ = 0.105 * stepWave;
      spX = -0.022 * dip;
      spY = -0.105 * stepWave;
      spZ = -0.075 * stepWave;
      chX = -0.018 + 0.035 * dip;
      chY = -0.135 * stepWave + 0.075 * sway;
      chZ = -0.048 * stepWave;
      nkY = 0.055 * stepWave;
      hdX = 0.055 * dip;
      hdY = 0.105 * stepWave;
      hdZ = -0.048 * sway;

      armL = {
        clavLift: -4.0,
        clavReach: -1.2,
        fwd: 15 - 14 * sway,
        out: 10.5 + 4.5 * Math.max(0, -stepWave) + 2.5 * dip,
        yaw: -8 - 5 * sway,
        elbow: 38 + 14 * Math.max(0, -sway) + 6 * dip,
        palmShare: 0.84,
        palmTurn: -12 + 9 * swayCos,
        wristExt: 7.5 + 6.5 * swayCos,
        wristUlnar: 4,
      };
      armR = {
        clavLift: -4.0,
        clavReach: -1.2,
        fwd: 15 + 14 * sway,
        out: 10.5 + 4.5 * Math.max(0, stepWave) + 2.5 * dip,
        yaw: -8 + 5 * sway,
        elbow: 38 + 14 * Math.max(0, sway) + 6 * dip,
        palmShare: 0.84,
        palmTurn: -12 - 9 * swayCos,
        wristExt: 7.5 - 6.5 * swayCos,
        wristUlnar: 4,
      };
      handL = { lyrical: 0.48, wave: swayCos + 0.3 * stepCos, spread: -0.02 };
      handR = { lyrical: 0.48, wave: -swayCos - 0.3 * stepCos, spread: -0.02 };
    } else if (name === 'pivotSway') {
      // Sweeping torso/hip sway during the double-spin: low lyrical port-de-bras (shoulders down, elbows
      // low below the chest, soft centrifugal breath ~17-24° clear of the flaring satin hem, trailing wrists)
      const ph = u * Math.PI * 2 * 1.4;
      const sway = Math.sin(ph);
      const lift = Math.cos(ph);
      spreadL = 0.026; spreadR = 0.026;
      px = 0.048 * sway;
      py = -0.026 - 0.030 * (0.5 - 0.5 * Math.cos(2 * ph));
      pz = 0.018 * lift;
      pelX = 0.045 * lift;
      pelY = 0.175 * sway;
      pelZ = 0.135 * sway;
      spX = -0.026 * lift;
      spY = -0.135 * sway;
      spZ = -0.088 * sway;
      chX = -0.028;
      chY = -0.175 * sway;
      chZ = -0.075 * sway;
      hdX = 0.036 * lift;
      hdY = 0.155 * sway;
      hdZ = 0.065 * lift;

      armL = {
        clavLift: -3.8,
        clavReach: -1.5,
        fwd: 13 + 9 * lift,
        out: 18.5 + 5.5 * (0.5 + 0.5 * sway),
        yaw: -12 + 5 * sway,
        elbow: 28 + 8 * (0.5 - 0.5 * lift),
        palmShare: 0.74,
        palmTurn: -22 + 10 * lift,
        wristExt: 10.5 + 5.5 * sway,
        wristUlnar: 5.5,
      };
      armR = {
        clavLift: -3.8,
        clavReach: -1.5,
        fwd: 13 - 9 * lift,
        out: 18.5 + 5.5 * (0.5 - 0.5 * sway),
        yaw: -12 - 5 * sway,
        elbow: 28 + 8 * (0.5 + 0.5 * lift),
        palmShare: 0.74,
        palmTurn: -22 - 10 * lift,
        wristExt: 10.5 - 5.5 * sway,
        wristUlnar: 5.5,
      };
      handL = { lyrical: 0.68, wave: sway, spread: 0.01 };
      handR = { lyrical: 0.68, wave: -sway, spread: 0.01 };
    }

    group.position.add(V(px, py, pz).multiplyScalar(scale));
    tool.update();
    tool.turn('Bip01_Pelvis', about(pelX, pelY, pelZ));
    tool.turn('Bip01_Spine', about(spX * 0.55, spY * 0.55, spZ * 0.55));
    tool.turn('Bip01_Spine1', about(spX * 0.45, spY * 0.45, spZ * 0.45));
    tool.turn('Bip01_Spine2', about(chX, chY, chZ));
    tool.turn('Bip01_Neck', about(nkX, nkY, nkZ));
    tool.turn('Bip01_Head', about(hdX, hdY, hdZ));

    for (const [side, base, hold] of ankles) {
      const isL = side === 'L';
      const s = isL ? 1 : -1;
      const goal = base.clone().add(V(
        s * (isL ? spreadL : spreadR),
        isL ? footLiftL : footLiftR,
        isL ? footFwdL : footFwdR,
      ));
      tool.leg(side, goal, hold, V(isL ? kneeTurnL : kneeTurnR, 0, 1));
    }

    tool.arm('L', armL);
    tool.arm('R', armR);
    tool.dancerHand('left', handL);
    tool.dancerHand('right', handR);
    tool.clearArms();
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
  const footfall = (i, t) => {
    const u = (t - TURN.from) / BEAT + (i ? 0.5 : 0), n = Math.floor(u), begin = TURN.from + (n - (i ? 0.5 : 0)) * BEAT, standT = BEAT - AIR;
    const held = (m) => spin(begin + m * BEAT + standT / 2), v = (t - begin - standT) / AIR, k = v > 0 ? ease(v) : 0;
    return { a: held(0) + (held(1) - held(0)) * k, lift: v > 0 ? 0.028 * Math.sin(Math.PI * v) ** 2 : 0 };
  };
  const raw = (k) => {
    const t = k * step; let i = -1; while (i + 1 < PARTS.length && t >= PARTS[i + 1].from) i++;
    let s = pose(i, t); if (i >= 0) { const w = ease((t - PARTS[i].from) / PARTS[i].fade); if (w < 1) s = mix(pose(i - 1, t), s, w); }
    if (t <= TURN.from || t >= TURN.to + 0.15) return s; const a = spin(t), w = ease((t - TURN.from) / 0.35) * ease((TURN.to + 0.1 - t) / 0.35);
    const o = { p: s.p.clone().applyQuaternion(yaw(a)), q: yaw(a).multiply(s.q), b: s.b }; if (w <= 0) return o;
    put(o); tool.update(); ankles.forEach(([side, base, hold], j) => {
      const f = footfall(j, t), n = `Bip01_${side}_Foot`, goal = base.clone().multiply(V(1.04, 1, 1)).applyAxisAngle(up, f.a);
      goal.y += f.lift;
      tool.leg(side, tool.at(n).lerp(goal, w), tool.facing(n).slerp(yaw(f.a).multiply(hold), w), V(0, 0, 1).applyAxisAngle(up, f.a), w);
    });
    c.human.solve(); return take();
  };
  // Running mean over ~0.055 s smooths C0 corners while preserving snappy 3-5 Hz shimmy/jiggle impulses
  const cache = new Map(), sample = (k) => { if (!cache.has(k)) cache.set(k, raw(k)); return cache.get(k); }, W = 0.018;
  return (t) => {
    const from = Math.ceil((t - 0.055) / step), to = Math.floor((t + 0.055) / step); for (const k of cache.keys()) if (k < from - 2) cache.delete(k);
    let s = null, sum = 0; for (let k = from; k <= to; k++) { const w = Math.exp(-0.5 * ((k * step - t) / W) ** 2); sum += w; s = s ? mix(s, sample(k), w / sum) : sample(k); }
    put(s); group.updateWorldMatrix(true, true); return s;
  };
}
