// Standalone procedural motion helpers and motion JSON clip player.
//
// All Bip01_* bones keep identity rest rotations in bind pose (+X left, +Y up, +Z forward):
//   - X rotation: negative swings legs/arms forward & bends elbows; positive bends knees & leans spine forward.
//   - Y rotation: positive turns +Z toward +X (actor's left).
//   - Z rotation: positive raises left arm out (+X); negative raises right arm out (-X).
import * as THREE from 'three';
import { createArmClearance } from './armClearance.js';
import { hanging } from './gaitAngles.js';
import { personLimits } from './limits.js';
import { BONE } from './vendor/bases.js';
import { clamp } from './vendor/geometry.js';

const TAU = Math.PI * 2;
const DEG = Math.PI / 180;
const X_AXIS = new THREE.Vector3(1, 0, 0);
const Y_AXIS = new THREE.Vector3(0, 1, 0);
const Z_AXIS = new THREE.Vector3(0, 0, 1);

const _q = new THREE.Quaternion();
const _e = new THREE.Euler(0, 0, 0, 'YXZ');
const _qa = new THREE.Quaternion();
const _qb = new THREE.Quaternion();
const _qc = new THREE.Quaternion();
const _qd = new THREE.Quaternion();
const _qChest = new THREE.Quaternion();
const _qClav = new THREE.Quaternion();
const _qArm = new THREE.Quaternion();
const _qForeBase = new THREE.Quaternion();
const _qFore = new THREE.Quaternion();
const _qHand = new THREE.Quaternion();
const _v = new THREE.Vector3();

/** Original analytical dance loop definitions (zero external mocap datasets). */
export const PROCEDURAL_DANCES = Object.freeze({
  stepBounce: Object.freeze({ label: 'Step bounce', seconds: 3.2 }),
  swayTurn: Object.freeze({ label: 'Sway turn', seconds: 4.0 }),
  athleticGroove: Object.freeze({ label: 'Athletic groove', seconds: 2.8 }),
});

/** Bundled Shuffle & Salsa motion loops shipped under `model/clips/` (physics-optimized + `createPace`-smoothed). */
export const MOCAP_DANCES = Object.freeze({
  shuffle: Object.freeze({
    file: 'shuffle.json',
    style: 'shuffling',
    label: 'Melbourne Shuffle (T-Step & Cutting Shapes)',
    bpm: 123,
    beats: 16,
  }),
  shuffleRunningMan: Object.freeze({
    file: 'shuffle-running-man.json',
    style: 'shuffling',
    label: 'Running Man Shuffle',
    bpm: 106,
    beats: 16,
  }),
  shuffleGroove: Object.freeze({
    file: 'shuffle-pressure.json',
    style: 'shuffling',
    label: 'Street Shuffle Groove & Cross-Steps',
    bpm: 126,
    beats: 18,
  }),
  salsa: Object.freeze({
    file: 'salsa.json',
    style: 'salsa',
    label: 'Salsa Basic, Cuban Hip Action & Spin',
    bpm: 180,
    beats: 32,
  }),
  salsaMaleShines: Object.freeze({
    file: 'salsa-male-shines.json',
    style: 'salsa',
    label: 'Salsa Shines, Level Drop & Hook Turn',
    bpm: 175,
    beats: 28,
  }),
  salsaFemaleShines: Object.freeze({
    file: 'salsa-female-shines.json',
    style: 'salsa',
    label: 'Salsa Shines & Syncopated Tap',
    bpm: 175,
    beats: 28,
  }),
});

const _armCtxCache = new WeakMap();

/**
 * Per-character anatomical arm-drape calibration: exact rest-to-vertical hang rotations, forearm
 * axial turn bringing each palm to face the lateral thigh, and body-contour arm clearance volume.
 */
function getArmContext(actor) {
  const character = actor?.character;
  if (!character) return null;
  let ctx = _armCtxCache.get(character);
  if (ctx !== undefined) return ctx;
  const joints = character.host?.joints;
  const byName = character.human?.byName;
  if (!Array.isArray(joints) || !byName?.left_hand_index_1 || !byName?.right_hand_index_1) {
    _armCtxCache.set(character, null);
    return null;
  }
  const hang = hanging(joints);
  const V = (idx) => new THREE.Vector3(...joints[idx]);
  const sides = [
    ['L', 1, 'left'],
    ['R', -1, 'right'],
  ].map(([s, m, side]) => {
    const foreIdx = BONE[`Bip01_${s}_Forearm`];
    const handIdx = BONE[`Bip01_${s}_Hand`];
    const along = V(handIdx).sub(V(foreIdx)).normalize();
    const knIdx = byName[`${side}_hand_index_1`].position;
    const knPnk = byName[`${side}_hand_pinky_1`].position;
    const out = new THREE.Vector3().crossVectors(knIdx, knPnk).multiplyScalar(-m).normalize();
    const across = new THREE.Vector3().subVectors(knPnk, knIdx).normalize();
    const hung = out.clone().applyQuaternion(hang[`${s}_Forearm`]);
    const palmToThigh = Math.atan2(hung.z, -m * hung.x) * m;
    return {
      s,
      m,
      side,
      hangUpper: hang[`${s}_UpperArm`],
      hangFore: hang[`${s}_Forearm`],
      along,
      out,
      across,
      palmToThigh,
    };
  });
  let clearance = null;
  if (character.host?.body?.positions && character.bones) {
    try {
      clearance = createArmClearance(character, actor.scaleFactor || 1);
    } catch {
      clearance = null;
    }
  }
  const limits = personLimits(character.person ?? {});
  ctx = { sides, clearance, limits };
  _armCtxCache.set(character, ctx);
  return ctx;
}

/**
 * Pose one arm in anatomical coordinates relative to the posed chest (`Bip01_Spine2`), measuring
 * `armOut` & `armFwd` from hanging straight vertically down and `palmTurn` from facing the thigh.
 */
function poseAnatomicalArm(byName, ctx, sideIdx, {
  clavLift = -3.5 * DEG,
  clavReach = 1.5 * DEG,
  armFwd = 2 * DEG,
  armOut = 6 * DEG,
  armYaw = 0,
  elbowFlex = 12 * DEG,
  palmTurn = 0,
  palmShare = 0.85,
  wristExt = 3 * DEG,
  wristUlnar = 3 * DEG,
}) {
  const info = ctx.sides[sideIdx];
  const { s, m, hangUpper, hangFore, along, out, across, palmToThigh } = info;

  _qChest.copy(byName.Bip01_Pelvis.quaternion)
    .multiply(byName.Bip01_Spine.quaternion)
    .multiply(byName.Bip01_Spine1.quaternion)
    .multiply(byName.Bip01_Spine2.quaternion);

  // Clavicle relative to Spine2
  _e.set(-m * clavReach, 0, m * clavLift, 'YXZ');
  byName[`Bip01_${s}_Clavicle`].quaternion.setFromEuler(_e);
  _qClav.copy(_qChest).multiply(byName[`Bip01_${s}_Clavicle`].quaternion);

  // Upper arm swing from vertical down in chest frame
  _e.set(-armFwd, m * armYaw, m * armOut, 'YXZ');
  _qa.setFromEuler(_e);
  _qArm.copy(_qChest).multiply(_qa).multiply(hangUpper);
  byName[`Bip01_${s}_UpperArm`].quaternion.copy(_qClav).invert().multiply(_qArm);

  // Forearm elbow hinge flexion + 50% of axial pronation/supination (remaining 50% on Hand)
  _qb.setFromAxisAngle(X_AXIS, -elbowFlex);
  _qForeBase.copy(_qChest).multiply(_qa).multiply(_qb).multiply(hangFore);
  const totalTurn = palmToThigh * palmShare + m * palmTurn;
  _qc.setFromAxisAngle(along, totalTurn * 0.5);
  _qFore.copy(_qForeBase).multiply(_qc);
  byName[`Bip01_${s}_Forearm`].quaternion.copy(_qArm).invert().multiply(_qFore);

  // Wrist continues forearm line with soft dorsal extension & slight gravity ulnar drape
  _qc.setFromAxisAngle(along, totalTurn);
  _qHand.copy(_qForeBase).multiply(_qc);
  if (wristExt) {
    _qd.setFromAxisAngle(across, -m * wristExt);
    _qHand.multiply(_qd);
  }
  if (wristUlnar) {
    _qd.setFromAxisAngle(out, m * wristUlnar);
    _qHand.multiply(_qd);
  }
  byName[`Bip01_${s}_Hand`].quaternion.copy(_qFore).invert().multiply(_qHand);
}

function finalizeActorPose(actor, ctx) {
  actor.character.human.solve();
  actor.root.updateMatrixWorld(true);
  if (ctx?.clearance) {
    ctx.clearance.clear(actor.root, ctx.limits);
    actor.character.human.solve();
    actor.root.updateMatrixWorld(true);
  }
}

function setEuler(byName, name, x, y, z) {
  const b = byName[name];
  if (!b) return;
  _e.set(x, y, z, 'YXZ');
  b.quaternion.setFromEuler(_e);
}

function resetRig(actor) {
  const { character } = actor;
  character.group.position.set(0, 0, 0);
  character.group.quaternion.identity();
  const byName = character.human.byName;
  for (const name of Object.keys(byName)) {
    byName[name].quaternion.identity();
  }
  return byName;
}

/**
 * Natural relaxed standing idle with subtle breathing, low shoulders, arms draped close to the body
 * (clearing each body's actual contour), palms facing softly inward toward the thighs, and relaxed fingers.
 */
export function poseIdle(actor, t = 0) {
  const byName = resetRig(actor);
  const breath = Math.sin(t * 1.45);
  const sway = Math.sin(t * 0.62);
  const nod = Math.sin(t * 0.95 + 0.4);

  const scale = actor.scaleFactor || 1;
  actor.character.group.position.x = 0.011 * sway * scale;
  actor.character.group.position.y = 0.002 * breath * scale;

  setEuler(byName, 'Bip01_Pelvis', 1.2 * DEG, 1.8 * DEG * sway, 1.8 * DEG * sway);
  setEuler(byName, 'Bip01_Spine', (1.1 + 0.7 * breath) * DEG, -1.3 * DEG * sway, -1.1 * DEG * sway);
  setEuler(byName, 'Bip01_Spine1', (0.6 + 0.9 * breath) * DEG, -0.9 * DEG * sway, -0.8 * DEG * sway);
  setEuler(byName, 'Bip01_Spine2', (-0.8 - 1.1 * breath) * DEG, 0.5 * DEG * sway, -0.4 * DEG * sway);
  setEuler(byName, 'Bip01_Neck', -0.5 * DEG * breath, -1.1 * DEG * sway, 0);
  setEuler(byName, 'Bip01_Head', (1.3 * nod - 0.5 * breath) * DEG, 2.4 * DEG * Math.sin(t * 0.37), 0.7 * DEG * sway);

  // Relaxed legs with subtle natural stance toe-out
  setEuler(byName, 'Bip01_L_Thigh', -1.8 * DEG, 4 * DEG, 1.8 * DEG);
  setEuler(byName, 'Bip01_R_Thigh', -1.0 * DEG, -4 * DEG, -1.8 * DEG);
  setEuler(byName, 'Bip01_L_Calf', 2.8 * DEG, 0, 0);
  setEuler(byName, 'Bip01_R_Calf', 2.0 * DEG, 0, 0);
  setEuler(byName, 'Bip01_L_Foot', -1.0 * DEG, 0, -1.2 * DEG);
  setEuler(byName, 'Bip01_R_Foot', -1.0 * DEG, 0, 1.2 * DEG);

  const ctx = getArmContext(actor);
  if (ctx) {
    poseAnatomicalArm(byName, ctx, 0, {
      clavLift: (-3.8 + 0.5 * breath) * DEG,
      clavReach: 1.4 * DEG,
      armFwd: (2.2 + 0.9 * sway) * DEG,
      armOut: (5.2 + 0.5 * breath) * DEG,
      elbowFlex: (11.5 + 1.0 * breath) * DEG,
      palmShare: 0.86,
      palmTurn: -4 * DEG,
      wristExt: 3.5 * DEG,
      wristUlnar: 3.5 * DEG,
    });
    poseAnatomicalArm(byName, ctx, 1, {
      clavLift: (-3.8 + 0.5 * breath) * DEG,
      clavReach: 1.4 * DEG,
      armFwd: (1.8 - 0.9 * sway) * DEG,
      armOut: (5.2 + 0.5 * breath) * DEG,
      elbowFlex: (10.8 + 1.0 * breath) * DEG,
      palmShare: 0.86,
      palmTurn: -4 * DEG,
      wristExt: 3.5 * DEG,
      wristUlnar: 3.5 * DEG,
    });
  } else {
    setEuler(byName, 'Bip01_L_Clavicle', 0, 0, (-3.8 + 0.5 * breath) * DEG);
    setEuler(byName, 'Bip01_R_Clavicle', 0, 0, (3.8 - 0.5 * breath) * DEG);
    setEuler(byName, 'Bip01_L_UpperArm', (2.2 - 0.9 * sway) * DEG, 0, (-36 + 0.6 * breath) * DEG);
    setEuler(byName, 'Bip01_R_UpperArm', (1.8 + 0.9 * sway) * DEG, 0, (36 - 0.6 * breath) * DEG);
    setEuler(byName, 'Bip01_L_Forearm', (-11.5 - 1.0 * breath) * DEG, 0, -2 * DEG);
    setEuler(byName, 'Bip01_R_Forearm', (-10.8 - 1.0 * breath) * DEG, 0, 2 * DEG);
    setEuler(byName, 'Bip01_L_Hand', 0, -6 * DEG, -2 * DEG);
    setEuler(byName, 'Bip01_R_Hand', 0, 6 * DEG, 2 * DEG);
  }

  const fb = 0.018 * breath;
  actor.character.human.setHand('left', { curl: [0.02 + fb, -0.06 + fb, 0.0 + fb, 0.06 + fb, 0.12 + fb], spread: -0.08 });
  actor.character.human.setHand('right', { curl: [0.02 + fb, -0.06 + fb, 0.0 + fb, 0.06 + fb, 0.12 + fb], spread: -0.08 });
  finalizeActorPose(actor, ctx);
}

/**
 * Clean anatomical seated posture with gentle breathing, elbows close to the ribs, and soft hands over thighs.
 */
export function poseSitIdle(actor, t = 0) {
  const byName = resetRig(actor);
  const breath = Math.sin(t * 1.35);
  const sway = Math.sin(t * 0.55);

  const joints = actor.character.host?.joints;
  const hipY = joints ? (joints[actor.character.bones.indexOf(byName.Bip01_L_Thigh)]?.[1] ?? 0.92) : 0.92;
  const kneeY = joints ? (joints[actor.character.bones.indexOf(byName.Bip01_L_Calf)]?.[1] ?? 0.50) : 0.50;
  actor.character.group.position.y = -(hipY - kneeY) * 0.94 * (actor.character.group.scale.y || 1) / (actor.root.scale.y || 1);

  setEuler(byName, 'Bip01_Pelvis', -6 * DEG, 0, 0.8 * DEG * sway);
  setEuler(byName, 'Bip01_Spine', (6 + 0.8 * breath) * DEG, 0, -0.6 * DEG * sway);
  setEuler(byName, 'Bip01_Spine1', (3 + 1.0 * breath) * DEG, 0, -0.4 * DEG * sway);
  setEuler(byName, 'Bip01_Spine2', (-2 - 1.0 * breath) * DEG, 1.2 * DEG * sway, 0);
  setEuler(byName, 'Bip01_Neck', 1.5 * DEG, -0.8 * DEG * sway, 0);
  setEuler(byName, 'Bip01_Head', (2.0 + 0.8 * Math.sin(t * 0.8)) * DEG, 3.0 * DEG * Math.sin(t * 0.33), 0);

  setEuler(byName, 'Bip01_L_Thigh', -84 * DEG, 5 * DEG, 6 * DEG);
  setEuler(byName, 'Bip01_R_Thigh', -84 * DEG, -5 * DEG, -6 * DEG);
  setEuler(byName, 'Bip01_L_Calf', 88 * DEG, 0, -2 * DEG);
  setEuler(byName, 'Bip01_R_Calf', 88 * DEG, 0, 2 * DEG);
  setEuler(byName, 'Bip01_L_Foot', -4 * DEG, 0, 0);
  setEuler(byName, 'Bip01_R_Foot', -4 * DEG, 0, 0);

  const ctx = getArmContext(actor);
  if (ctx) {
    for (const [idx, sign] of [[0, 1], [1, -1]]) {
      poseAnatomicalArm(byName, ctx, idx, {
        clavLift: (-3.2 + 0.4 * breath) * DEG,
        clavReach: 3.5 * DEG,
        armFwd: (22 - 0.8 * breath) * DEG,
        armOut: 9.5 * DEG,
        armYaw: -10 * DEG,
        elbowFlex: (54 + 1.0 * breath) * DEG,
        palmShare: 0.85,
        palmTurn: -52 * DEG,
        wristExt: (4 + 0.4 * sign * sway) * DEG,
        wristUlnar: 2 * DEG,
      });
    }
  } else {
    setEuler(byName, 'Bip01_L_Clavicle', 0, 0, (-3 + 0.5 * breath) * DEG);
    setEuler(byName, 'Bip01_R_Clavicle', 0, 0, (3 - 0.5 * breath) * DEG);
    setEuler(byName, 'Bip01_L_UpperArm', (-24 + 1.0 * breath) * DEG, -8 * DEG, -33 * DEG);
    setEuler(byName, 'Bip01_R_UpperArm', (-24 + 1.0 * breath) * DEG, 8 * DEG, 33 * DEG);
    setEuler(byName, 'Bip01_L_Forearm', (-50 - 1.0 * breath) * DEG, -16 * DEG, -6 * DEG);
    setEuler(byName, 'Bip01_R_Forearm', (-50 - 1.0 * breath) * DEG, 16 * DEG, 6 * DEG);
    setEuler(byName, 'Bip01_L_Hand', 5 * DEG, -8 * DEG, -3 * DEG);
    setEuler(byName, 'Bip01_R_Hand', 5 * DEG, 8 * DEG, 3 * DEG);
  }

  actor.character.human.setHand('left', { curl: [0.0, -0.06, 0.0, 0.05, 0.10], spread: -0.06 });
  actor.character.human.setHand('right', { curl: [0.0, -0.06, 0.0, 0.05, 0.10], spread: -0.06 });
  actor.character.human.solve();
  actor.root.updateMatrixWorld(true);
}

/**
 * Original analytical/harmonic procedural dance loops (no external mocap datasets).
 * Keeps elbows and arms composed close to the torso with fluid wrist follow-through and soft lyrical hands.
 */
export function poseDanceProcedural(actor, name = 'stepBounce', t = 0) {
  const spec = PROCEDURAL_DANCES[name] ?? PROCEDURAL_DANCES.stepBounce;
  const phase = (((t % spec.seconds) + spec.seconds) % spec.seconds) / spec.seconds;
  const a = phase * TAU;
  const byName = resetRig(actor);

  const scale = actor.scaleFactor || 1;
  let px = 0, py = 0, pz = 0;
  let pelX = 0, pelY = 0, pelZ = 0;
  let spX = 0, spY = 0, spZ = 0;
  let chX = 0, chY = 0, chZ = 0;
  let hdX = 0, hdY = 0, hdZ = 0;
  let lHip = -6, rHip = -6, lKnee = 12, rKnee = 12, lHipZ = 3, rHipZ = -3;
  let lFwd = 16, rFwd = 16, lOut = 11, rOut = 11, lElb = 42, rElb = 42;
  let lWrExt = 6, rWrExt = 6, lPalmTurn = -14, rPalmTurn = -14, handBreath = 0;

  if (name === 'swayTurn') {
    const s = Math.sin(a), c = Math.cos(a), s2 = Math.sin(2 * a), c2 = Math.cos(2 * a);
    px = 0.052 * s;
    py = -0.022 * (0.5 - 0.5 * c2);
    pz = 0.016 * s2;
    pelX = 4.5 * c2;
    pelY = 15 * s;
    pelZ = 7.5 * s;
    spY = -9.5 * s;
    spZ = -4.8 * s;
    chX = -2.5 * c2;
    chY = -13 * s + 4.5 * c;
    chZ = -3.8 * s;
    hdX = 3.5 * c2;
    hdY = 11 * s;
    hdZ = -4.5 * c;
    lHip = -9 - 11 * Math.max(0, s);
    rHip = -9 - 11 * Math.max(0, -s);
    lKnee = 16 + 19 * Math.max(0, s);
    rKnee = 16 + 19 * Math.max(0, -s);
    lHipZ = 4 + 3 * Math.max(0, s);
    rHipZ = -4 - 3 * Math.max(0, -s);
    lFwd = 18 - 16 * s;
    rFwd = 18 + 16 * s;
    lOut = 11 + 6 * (0.5 + 0.5 * c);
    rOut = 11 + 6 * (0.5 - 0.5 * c);
    lElb = 40 + 18 * Math.max(0, c);
    rElb = 40 + 18 * Math.max(0, -c);
    lWrExt = 7 + 7 * s;
    rWrExt = 7 - 7 * s;
    lPalmTurn = -14 + 10 * c;
    rPalmTurn = -14 - 10 * c;
    handBreath = 0.06 * c;
  } else if (name === 'athleticGroove') {
    const s = Math.sin(a), c = Math.cos(a), s2 = Math.sin(2 * a), c2 = Math.cos(2 * a);
    const pulse = Math.pow(0.5 - 0.5 * c2, 1.3);
    px = 0.045 * s;
    py = -0.040 * pulse;
    pz = 0.020 * s;
    pelX = 7.5 * pulse;
    pelY = -13 * s;
    pelZ = 6.5 * s;
    spX = 4.5 * pulse;
    spY = 11 * s;
    spZ = -4.5 * s;
    chX = 3.5 * s2;
    chY = 16 * s;
    chZ = -5.5 * s;
    hdX = 8 * pulse - 2.5;
    hdY = -9 * s;
    hdZ = 5 * s2;
    lHip = -13 - 15 * pulse - 9 * Math.max(0, s);
    rHip = -13 - 15 * pulse - 9 * Math.max(0, -s);
    lKnee = 24 + 25 * pulse + 15 * Math.max(0, s);
    rKnee = 24 + 25 * pulse + 15 * Math.max(0, -s);
    lHipZ = 4.5;
    rHipZ = -4.5;
    lFwd = 22 - 16 * s2;
    rFwd = 22 + 16 * s2;
    lOut = 10 + 6 * pulse;
    rOut = 10 + 6 * pulse;
    lElb = 52 + 15 * Math.max(0, s2);
    rElb = 52 + 15 * Math.max(0, -s2);
    lWrExt = 6 + 7 * c2;
    rWrExt = 6 - 7 * c2;
    lPalmTurn = -16 + 8 * c;
    rPalmTurn = -16 - 8 * c;
    handBreath = 0.05 * c2;
  } else {
    // stepBounce
    const s = Math.sin(a), c = Math.cos(a), c2 = Math.cos(2 * a), s2 = Math.sin(2 * a);
    const dip = 0.5 - 0.5 * c2;
    px = 0.040 * s;
    py = -0.030 * dip;
    pz = 0.012 * s2;
    pelX = 4 * dip;
    pelY = 10 * s;
    pelZ = 6 * s;
    spX = 2.8 * dip;
    spY = -7.5 * s;
    spZ = -3.8 * s;
    chX = 2 * s2;
    chY = -10.5 * s;
    chZ = -3.2 * s;
    hdX = 4.5 * dip;
    hdY = 7.5 * s;
    hdZ = -2.8 * s;
    lHip = -8 - 13 * dip - 5.5 * Math.max(0, -s);
    rHip = -8 - 13 * dip - 5.5 * Math.max(0, s);
    lKnee = 15 + 21 * dip + 9 * Math.max(0, -s);
    rKnee = 15 + 21 * dip + 9 * Math.max(0, s);
    lHipZ = 3.8;
    rHipZ = -3.8;
    lFwd = 15 - 14 * s;
    rFwd = 15 + 14 * s;
    lOut = 9.5 + 5 * dip;
    rOut = 9.5 + 5 * dip;
    lElb = 38 + 14 * dip;
    rElb = 38 + 14 * dip;
    lWrExt = 6 + 6 * c;
    rWrExt = 6 - 6 * c;
    lPalmTurn = -12 + 8 * s;
    rPalmTurn = -12 - 8 * s;
    handBreath = 0.05 * s2;
  }

  actor.character.group.position.set(px * scale, py * scale, pz * scale);
  setEuler(byName, 'Bip01_Pelvis', pelX * DEG, pelY * DEG, pelZ * DEG);
  setEuler(byName, 'Bip01_Spine', spX * DEG * 0.5, spY * DEG * 0.5, spZ * DEG * 0.5);
  setEuler(byName, 'Bip01_Spine1', spX * DEG * 0.5, spY * DEG * 0.5, spZ * DEG * 0.5);
  setEuler(byName, 'Bip01_Spine2', chX * DEG, chY * DEG, chZ * DEG);
  setEuler(byName, 'Bip01_Neck', hdX * DEG * 0.3, hdY * DEG * 0.3, hdZ * DEG * 0.3);
  setEuler(byName, 'Bip01_Head', hdX * DEG * 0.7, hdY * DEG * 0.7, hdZ * DEG * 0.7);

  setEuler(byName, 'Bip01_L_Thigh', lHip * DEG, 4 * DEG, lHipZ * DEG);
  setEuler(byName, 'Bip01_R_Thigh', rHip * DEG, -4 * DEG, rHipZ * DEG);
  setEuler(byName, 'Bip01_L_Calf', lKnee * DEG, 0, 0);
  setEuler(byName, 'Bip01_R_Calf', rKnee * DEG, 0, 0);
  setEuler(byName, 'Bip01_L_Foot', -(lHip + lKnee) * DEG * 0.65, 0, -lHipZ * DEG * 0.4);
  setEuler(byName, 'Bip01_R_Foot', -(rHip + rKnee) * DEG * 0.65, 0, -rHipZ * DEG * 0.4);

  const ctx = getArmContext(actor);
  if (ctx) {
    poseAnatomicalArm(byName, ctx, 0, {
      clavLift: -3.2 * DEG,
      clavReach: 2.2 * DEG,
      armFwd: lFwd * DEG,
      armOut: lOut * DEG,
      armYaw: -5 * DEG,
      elbowFlex: lElb * DEG,
      palmShare: 0.82,
      palmTurn: lPalmTurn * DEG,
      wristExt: lWrExt * DEG,
      wristUlnar: 3 * DEG,
    });
    poseAnatomicalArm(byName, ctx, 1, {
      clavLift: -3.2 * DEG,
      clavReach: 2.2 * DEG,
      armFwd: rFwd * DEG,
      armOut: rOut * DEG,
      armYaw: -5 * DEG,
      elbowFlex: rElb * DEG,
      palmShare: 0.82,
      palmTurn: rPalmTurn * DEG,
      wristExt: rWrExt * DEG,
      wristUlnar: 3 * DEG,
    });
  } else {
    setEuler(byName, 'Bip01_L_Clavicle', 0, 0, -3 * DEG);
    setEuler(byName, 'Bip01_R_Clavicle', 0, 0, 3 * DEG);
    setEuler(byName, 'Bip01_L_UpperArm', -lFwd * DEG, 0, (-35 + lOut) * DEG);
    setEuler(byName, 'Bip01_R_UpperArm', -rFwd * DEG, 0, (35 - rOut) * DEG);
    setEuler(byName, 'Bip01_L_Forearm', -lElb * DEG, -8 * DEG, -3 * DEG);
    setEuler(byName, 'Bip01_R_Forearm', -rElb * DEG, 8 * DEG, 3 * DEG);
    setEuler(byName, 'Bip01_L_Hand', 0, -6 * DEG, 0);
    setEuler(byName, 'Bip01_R_Hand', 0, 6 * DEG, 0);
  }

  actor.character.human.setHand('left', {
    curl: [-0.02 + handBreath, -0.20 + handBreath, -0.12 + handBreath, -0.04 + handBreath, 0.04 + handBreath],
    spread: 0.02 + 0.35 * handBreath,
  });
  actor.character.human.setHand('right', {
    curl: [-0.02 - handBreath, -0.20 - handBreath, -0.12 - handBreath, -0.04 - handBreath, 0.04 - handBreath],
    spread: 0.02 - 0.35 * handBreath,
  });
  finalizeActorPose(actor, ctx);
  return phase;
}

/**
 * Validate and play back a retargeted or baked motion JSON clip on an actor.
 */
export function createMotionClip(clip, actor) {
  if (!clip || typeof clip !== 'object') {
    throw new Error('createMotionClip: clip object is required');
  }
  const fps = Number(clip.fps) > 0 ? Number(clip.fps) : 30;
  const boneEntries = Object.entries(clip.bones ?? {}).filter(([, frames]) => Array.isArray(frames) && frames.length > 0);
  const frameCount = Math.max(
    Array.isArray(clip.rootPosition) ? clip.rootPosition.length : 0,
    ...boneEntries.map(([, frames]) => frames.length),
    0,
  );
  if (frameCount === 0) {
    throw new Error('createMotionClip: clip contains no keyframes');
  }
  const loop = clip.loop !== false;
  const duration = Number(clip.duration) > 0
    ? Number(clip.duration)
    : (frameCount > 1 ? (loop ? frameCount / fps : (frameCount - 1) / fps) : 1 / fps);
  const byName = actor.character.human.byName;
  const tracks = [];
  for (const [name, frames] of boneEntries) {
    const bone = byName[name];
    if (!bone) continue;
    tracks.push({ name, bone, frames });
  }
  const rootPos = Array.isArray(clip.rootPosition) && clip.rootPosition.length > 0 ? clip.rootPosition : null;
  const scale = actor.scaleFactor || 1;
  const charJoints = actor.character.host?.joints;
  const dist3 = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  const hasProportions = Number(clip.refLegLen) > 0 && Array.isArray(charJoints);
  const actorLegLen = hasProportions
    ? dist3(charJoints[BONE.Bip01_L_Thigh], charJoints[BONE.Bip01_L_Calf])
      + dist3(charJoints[BONE.Bip01_L_Calf], charJoints[BONE.Bip01_L_Foot])
    : 0;
  const legRatio = hasProportions ? actorLegLen / Number(clip.refLegLen) : 1;
  const actorPelvisY = hasProportions ? charJoints[BONE.Bip01_Pelvis][1] : 0;
  const actorLift = hasProportions ? (actor.character.lift || 0) : 0;
  const refPelvisY = hasProportions ? (Number.isFinite(clip.refPelvisY) ? Number(clip.refPelvisY) : actorPelvisY) : 0;
  const refLift = hasProportions ? (Number.isFinite(clip.refLift) ? Number(clip.refLift) : 0) : 0;
  const hasHandTracks = tracks.some((t) => /hand_(thumb|index|middle|ring|pinky)/i.test(t.name));
  const ctx = clip.source === 'mocap' ? getArmContext(actor) : null;

  function sampleTrack(frames, f0, f1, frac, out) {
    const a = frames[f0];
    const b = frames[f1];
    _qa.set(a[0], a[1], a[2], a[3]).normalize();
    _qb.set(b[0], b[1], b[2], b[3]).normalize();
    if (_qa.dot(_qb) < 0) {
      _qb.set(-_qb.x, -_qb.y, -_qb.z, -_qb.w);
    }
    return out.copy(_qa).slerp(_qb, frac);
  }

  return {
    fps,
    duration,
    loop,
    source: clip.source ?? 'mocap',
    frameCount,
    bones: tracks.map((t) => t.name),
    apply(t = 0) {
      const clampedT = loop
        ? ((t % duration) + duration) % duration
        : Math.max(0, Math.min(duration, t));
      const phase = duration > 0 ? clampedT / duration : 0;
      const cursor = loop ? phase * frameCount : phase * Math.max(0, frameCount - 1);
      const i0 = Math.floor(cursor) % frameCount;
      const i1 = loop ? (i0 + 1) % frameCount : Math.min(frameCount - 1, i0 + 1);
      const frac = cursor - Math.floor(cursor);

      actor.character.group.quaternion.identity();
      if (rootPos) {
        const r0 = rootPos[i0 % rootPos.length];
        const r1 = rootPos[i1 % rootPos.length];
        const rx = r0[0] + (r1[0] - r0[0]) * frac;
        const ry = r0[1] + (r1[1] - r0[1]) * frac;
        const rz = r0[2] + (r1[2] - r0[2]) * frac;
        actor.character.group.position.set(
          rx * legRatio * scale,
          hasProportions
            ? (((ry + refPelvisY + refLift) * legRatio) - actorPelvisY - actorLift) * scale
            : ry * scale,
          rz * legRatio * scale,
        );
      }
      for (const track of tracks) {
        const len = track.frames.length;
        const f0 = i0 % len;
        const f1 = loop ? (f0 + 1) % len : Math.min(len - 1, f0 + 1);
        track.bone.quaternion.copy(sampleTrack(track.frames, f0, f1, frac, _q));
      }
      if (!hasHandTracks && typeof actor.character.human.setHand === 'function') {
        // Subtle, periodic lyrical finger articulation coupled to arm elevation so dance hands breathe naturally
        const w = phase * TAU;
        for (const [side, boneName, phOff] of [['left', 'Bip01_L_UpperArm', 0], ['right', 'Bip01_R_UpperArm', 1.7]]) {
          const uBone = byName[boneName];
          const lift = uBone ? clamp(0.5 + 0.8 * Math.abs(uBone.quaternion.x) + 0.6 * Math.abs(uBone.quaternion.z), 0, 1) : 0.4;
          const wave = 0.045 * Math.sin(w * 2 + phOff);
          const open = 0.14 * lift;
          actor.character.human.setHand(side, {
            curl: [
              0.08 - 0.04 * lift + 0.4 * wave,
              -0.08 - open + wave,
              -0.02 - 0.85 * open + 0.8 * wave,
              0.04 - 0.65 * open + 0.6 * wave,
              0.10 - 0.45 * open + 0.5 * wave,
            ],
            spread: -0.05 + 0.07 * lift + 0.3 * wave,
          });
        }
      }
      finalizeActorPose(actor, ctx);
      return phase;
    },
  };
}

/**
 * Fetch and parse a motion JSON clip from a URL.
 */
export async function loadMotionClip(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`loadMotionClip: ${url} returned ${res.status}`);
  return res.json();
}

/**
 * Load one of the bundled Shuffle or Salsa dance clips from `model/clips/`.
 * Accepts either a base URL string or a custom `read(file)` function returning a JSON object, string, or ArrayBuffer.
 */
export async function loadDanceClip(name, readOrBaseUrl = new URL('../model/clips/', import.meta.url).href) {
  const entry = MOCAP_DANCES[name];
  if (!entry) {
    throw new RangeError(`loadDanceClip: unknown dance "${name}". Available: ${Object.keys(MOCAP_DANCES).join(', ')}`);
  }
  const raw = typeof readOrBaseUrl === 'function'
    ? await readOrBaseUrl(entry.file)
    : await loadMotionClip(`${String(readOrBaseUrl).endsWith('/') ? readOrBaseUrl : `${readOrBaseUrl}/`}${entry.file}`);
  if (typeof raw === 'string') return JSON.parse(raw);
  if (raw instanceof ArrayBuffer || ArrayBuffer.isView(raw)) {
    const view = raw instanceof ArrayBuffer ? new Uint8Array(raw) : new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);
    return JSON.parse(new TextDecoder().decode(view));
  }
  return raw;
}

/**
 * Sample any poser callback into the portable motion JSON clip format.
 */
export function sampleClipFromPoser(actor, { seconds, fps = 30, poseAt, source = 'procedural', loop = true, bones = null }) {
  const count = Math.max(2, Math.round(seconds * fps));
  const byName = actor.character.human.byName;
  const boneNames = bones ?? Object.keys(byName).filter((n) => n.startsWith('Bip01_'));
  const tracks = Object.fromEntries(boneNames.map((n) => [n, []]));
  const rootPosition = [];
  const invScale = 1 / (actor.scaleFactor || 1);

  for (let i = 0; i < count; i++) {
    const t = loop ? (i / count) * seconds : (i / (count - 1)) * seconds;
    poseAt(t);
    const p = actor.character.group.position;
    rootPosition.push([+(p.x * invScale).toFixed(5), +(p.y * invScale).toFixed(5), +(p.z * invScale).toFixed(5)]);
    for (const n of boneNames) {
      const q = byName[n]?.quaternion;
      if (!q) continue;
      tracks[n].push([+q.x.toFixed(6), +q.y.toFixed(6), +q.z.toFixed(6), +q.w.toFixed(6)]);
    }
  }
  return { fps, duration: seconds, source, loop, rootPosition, bones: tracks };
}
