// Standalone procedural motion helpers and motion JSON clip player.
//
// All Bip01_* bones keep identity rest rotations in bind pose (+X left, +Y up, +Z forward):
//   - X rotation: negative swings legs/arms forward & bends elbows; positive bends knees & leans spine forward.
//   - Y rotation: positive turns +Z toward +X (actor's left).
//   - Z rotation: positive raises left arm out (+X); negative raises right arm out (-X).
import * as THREE from 'three';
import { BONE } from './vendor/bases.js';

const TAU = Math.PI * 2;
const DEG = Math.PI / 180;

const _q = new THREE.Quaternion();
const _e = new THREE.Euler(0, 0, 0, 'YXZ');
const _qa = new THREE.Quaternion();
const _qb = new THREE.Quaternion();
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
 * Ground the actor so the lowest vertex of its feet/shoes sits cleanly on y = 0 in root space.
 */
function groundActor(actor) {
  const { character, root } = actor;
  character.group.position.y = 0;
  root.updateMatrixWorld(true);
  const byName = character.human.byName;
  const footL = byName.Bip01_L_Foot;
  const footR = byName.Bip01_R_Foot;
  const toeL = byName.Bip01_L_Toe0;
  const toeR = byName.Bip01_R_Toe0;
  if (!footL || !footR) return;
  const points = [footL, footR, toeL, toeR].filter(Boolean);
  let restMinY = Infinity;
  const mesh = character.garments?.find((m) => m.name === 'shoes') ?? character.meshes?.body;
  const restFootY = character.host?.joints?.[character.bones.indexOf(footL)]?.[1] ?? 0.08;
  // Measure from the lowest rest foot/toe bone world position minus sole clearance estimate.
  for (const b of points) {
    b.getWorldPosition(_v);
    root.worldToLocal(_v);
    restMinY = Math.min(restMinY, _v.y);
  }
  let soleDrop = restFootY;
  if (mesh?.geometry?.attributes?.position) {
    const P = mesh.geometry.attributes.position;
    let minMeshY = Infinity;
    for (let i = 0; i < P.count; i++) minMeshY = Math.min(minMeshY, P.getY(i));
    soleDrop = Math.max(0.03, (character.host?.joints?.[character.bones.indexOf(toeL)]?.[1] ?? 0.035) - minMeshY);
  }
  const shiftWorld = -Math.min(0, restMinY - soleDrop);
  if (Number.isFinite(shiftWorld)) {
    const invScale = 1 / (character.group.scale.y || 1);
    const rootScale = root.scale.y || 1;
    // Keep pelvis grounded cleanly when bent without introducing huge jumps.
    character.group.position.y = Math.max(-0.55, Math.min(0.25, (soleDrop - restMinY) / (rootScale * invScale || 1)));
  }
  void shiftWorld;
  void invCheck;
}
function invCheck() {}

/**
 * Natural relaxed standing idle with subtle breathing and weight shift.
 */
export function poseIdle(actor, t = 0) {
  const byName = resetRig(actor);
  const breath = Math.sin(t * 1.45);
  const sway = Math.sin(t * 0.62);
  const nod = Math.sin(t * 0.95 + 0.4);

  // Pelvis subtle counter-shift and slight tilt
  const pelvis = byName.Bip01_Pelvis;
  const scale = actor.scaleFactor || 1;
  actor.character.group.position.x = 0.012 * sway * scale;
  actor.character.group.position.y = 0.002 * breath * scale;

  setEuler(byName, 'Bip01_Pelvis', 1.5 * DEG, 2.0 * DEG * sway, 1.8 * DEG * sway);
  setEuler(byName, 'Bip01_Spine', (1.2 + 0.8 * breath) * DEG, -1.5 * DEG * sway, -1.2 * DEG * sway);
  setEuler(byName, 'Bip01_Spine1', (0.6 + 1.0 * breath) * DEG, -1.0 * DEG * sway, -0.8 * DEG * sway);
  setEuler(byName, 'Bip01_Spine2', (-0.8 - 1.2 * breath) * DEG, 0.5 * DEG * sway, -0.4 * DEG * sway);
  setEuler(byName, 'Bip01_Neck', -0.5 * DEG * breath, -1.2 * DEG * sway, 0);
  setEuler(byName, 'Bip01_Head', (1.4 * nod - 0.5 * breath) * DEG, 2.6 * DEG * Math.sin(t * 0.37), 0.8 * DEG * sway);

  // Relaxed legs with slight stance toe-out
  setEuler(byName, 'Bip01_L_Thigh', -1.8 * DEG, 4 * DEG, 2.2 * DEG);
  setEuler(byName, 'Bip01_R_Thigh', -1.0 * DEG, -4 * DEG, -2.2 * DEG);
  setEuler(byName, 'Bip01_L_Calf', 2.8 * DEG, 0, 0);
  setEuler(byName, 'Bip01_R_Calf', 2.0 * DEG, 0, 0);
  setEuler(byName, 'Bip01_L_Foot', -1.0 * DEG, 0, -1.5 * DEG);
  setEuler(byName, 'Bip01_R_Foot', -1.0 * DEG, 0, 1.5 * DEG);

  // Relaxed arms lowered cleanly from A-pose bind (~44 deg abducted) to hang beside hips (~11 deg clearance)
  setEuler(byName, 'Bip01_L_Clavicle', 0, 0, (-2.5 + 0.6 * breath) * DEG);
  setEuler(byName, 'Bip01_R_Clavicle', 0, 0, (2.5 - 0.6 * breath) * DEG);
  setEuler(byName, 'Bip01_L_UpperArm', (2.5 - 1.0 * sway) * DEG, 0, (-33 + 0.8 * breath) * DEG);
  setEuler(byName, 'Bip01_R_UpperArm', (2.0 + 1.0 * sway) * DEG, 0, (33 - 0.8 * breath) * DEG);
  setEuler(byName, 'Bip01_L_Forearm', (-12 - 1.5 * breath) * DEG, 0, -2 * DEG);
  setEuler(byName, 'Bip01_R_Forearm', (-11 - 1.5 * breath) * DEG, 0, 2 * DEG);
  setEuler(byName, 'Bip01_L_Hand', 0, -8 * DEG, -2 * DEG);
  setEuler(byName, 'Bip01_R_Hand', 0, 8 * DEG, 2 * DEG);

  actor.character.human.setHand('left', { curl: [0.18, 0.22, 0.28, 0.34, 0.4], spread: 0.08 });
  actor.character.human.setHand('right', { curl: [0.18, 0.22, 0.28, 0.34, 0.4], spread: 0.08 });
  actor.character.human.solve();
  actor.root.updateMatrixWorld(true);
  void pelvis;
}

/**
 * Clean anatomical seated posture with gentle breathing and relaxed hands resting over thighs.
 */
export function poseSitIdle(actor, t = 0) {
  const byName = resetRig(actor);
  const breath = Math.sin(t * 1.35);
  const sway = Math.sin(t * 0.55);

  const scale = actor.scaleFactor || 1;
  const joints = actor.character.host?.joints;
  const hipY = joints ? (joints[actor.character.bones.indexOf(byName.Bip01_L_Thigh)]?.[1] ?? 0.92) : 0.92;
  const kneeY = joints ? (joints[actor.character.bones.indexOf(byName.Bip01_L_Calf)]?.[1] ?? 0.50) : 0.50;
  // Drop pelvis so thighs become near-horizontal and feet rest right on y = 0.
  actor.character.group.position.y = -(hipY - kneeY) * 0.94 * (actor.character.group.scale.y || 1) / (actor.root.scale.y || 1);
  void scale;

  setEuler(byName, 'Bip01_Pelvis', -6 * DEG, 0, 0.8 * DEG * sway);
  setEuler(byName, 'Bip01_Spine', (6 + 0.8 * breath) * DEG, 0, -0.6 * DEG * sway);
  setEuler(byName, 'Bip01_Spine1', (3 + 1.0 * breath) * DEG, 0, -0.4 * DEG * sway);
  setEuler(byName, 'Bip01_Spine2', (-2 - 1.0 * breath) * DEG, 1.2 * DEG * sway, 0);
  setEuler(byName, 'Bip01_Neck', 1.5 * DEG, -0.8 * DEG * sway, 0);
  setEuler(byName, 'Bip01_Head', (2.0 + 0.8 * Math.sin(t * 0.8)) * DEG, 3.0 * DEG * Math.sin(t * 0.33), 0);

  // Hips flexed ~84 deg forward, knees flexed ~88 deg back, slight natural abduction
  setEuler(byName, 'Bip01_L_Thigh', -84 * DEG, 6 * DEG, 7 * DEG);
  setEuler(byName, 'Bip01_R_Thigh', -84 * DEG, -6 * DEG, -7 * DEG);
  setEuler(byName, 'Bip01_L_Calf', 88 * DEG, 0, -2 * DEG);
  setEuler(byName, 'Bip01_R_Calf', 88 * DEG, 0, 2 * DEG);
  setEuler(byName, 'Bip01_L_Foot', -4 * DEG, 0, 0);
  setEuler(byName, 'Bip01_R_Foot', -4 * DEG, 0, 0);

  // Arms forward with elbows bent over thighs (compensating A-pose bind angle)
  setEuler(byName, 'Bip01_L_Clavicle', 0, 0, (-2 + 0.5 * breath) * DEG);
  setEuler(byName, 'Bip01_R_Clavicle', 0, 0, (2 - 0.5 * breath) * DEG);
  setEuler(byName, 'Bip01_L_UpperArm', (-28 + 1.0 * breath) * DEG, -8 * DEG, -22 * DEG);
  setEuler(byName, 'Bip01_R_UpperArm', (-28 + 1.0 * breath) * DEG, 8 * DEG, 22 * DEG);
  setEuler(byName, 'Bip01_L_Forearm', (-46 - 1.0 * breath) * DEG, -18 * DEG, -8 * DEG);
  setEuler(byName, 'Bip01_R_Forearm', (-46 - 1.0 * breath) * DEG, 18 * DEG, 8 * DEG);
  setEuler(byName, 'Bip01_L_Hand', 6 * DEG, -10 * DEG, -4 * DEG);
  setEuler(byName, 'Bip01_R_Hand', 6 * DEG, 10 * DEG, 4 * DEG);

  actor.character.human.setHand('left', { curl: [0.15, 0.2, 0.24, 0.28, 0.34], spread: 0.12 });
  actor.character.human.setHand('right', { curl: [0.15, 0.2, 0.24, 0.28, 0.34], spread: 0.12 });
  actor.character.human.solve();
  actor.root.updateMatrixWorld(true);
}

/**
 * Original analytical/harmonic procedural dance loops (no external mocap datasets).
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
  let lHip = -6, rHip = -6, lKnee = 12, rKnee = 12, lHipZ = 4, rHipZ = -4;
  let lArmX = -18, rArmX = -18, lArmZ = 22, rArmZ = -22, lElb = -48, rElb = -48;

  if (name === 'swayTurn') {
    const s = Math.sin(a), c = Math.cos(a), s2 = Math.sin(2 * a), c2 = Math.cos(2 * a);
    px = 0.055 * s;
    py = -0.022 * (0.5 - 0.5 * c2);
    pz = 0.018 * s2;
    pelX = 5 * c2;
    pelY = 16 * s;
    pelZ = 8 * s;
    spY = -10 * s;
    spZ = -5 * s;
    chX = -3 * c2;
    chY = -14 * s + 5 * c;
    chZ = -4 * s;
    hdX = 4 * c2;
    hdY = 12 * s;
    hdZ = -5 * c;
    lHip = -10 - 12 * Math.max(0, s);
    rHip = -10 - 12 * Math.max(0, -s);
    lKnee = 18 + 20 * Math.max(0, s);
    rKnee = 18 + 20 * Math.max(0, -s);
    lHipZ = 6 + 4 * Math.max(0, s);
    rHipZ = -6 - 4 * Math.max(0, -s);
    lArmX = -24 + 28 * s;
    rArmX = -24 - 28 * s;
    lArmZ = -12 + 12 * c;
    rArmZ = 12 - 12 * c;
    lElb = -52 - 18 * Math.max(0, c);
    rElb = -52 - 18 * Math.max(0, -c);
  } else if (name === 'athleticGroove') {
    const s = Math.sin(a), s2 = Math.sin(2 * a), c2 = Math.cos(2 * a);
    const pulse = Math.pow(0.5 - 0.5 * c2, 1.3);
    px = 0.048 * s;
    py = -0.042 * pulse;
    pz = 0.022 * Math.sin(a);
    pelX = 8 * pulse;
    pelY = -14 * s;
    pelZ = 7 * s;
    spX = 5 * pulse;
    spY = 12 * s;
    spZ = -5 * s;
    chX = 4 * Math.sin(2 * a);
    chY = 18 * s;
    chZ = -6 * s;
    hdX = 9 * pulse - 3;
    hdY = -10 * s;
    hdZ = 6 * s2;
    lHip = -14 - 16 * pulse - 10 * Math.max(0, s);
    rHip = -14 - 16 * pulse - 10 * Math.max(0, -s);
    lKnee = 26 + 26 * pulse + 16 * Math.max(0, s);
    rKnee = 26 + 26 * pulse + 16 * Math.max(0, -s);
    lHipZ = 7;
    rHipZ = -7;
    lArmX = -32 + 24 * s2;
    rArmX = -32 - 24 * s2;
    lArmZ = -16 + 10 * pulse;
    rArmZ = 16 - 10 * pulse;
    lElb = -68 - 16 * Math.max(0, s2);
    rElb = -68 - 16 * Math.max(0, -s2);
  } else {
    // stepBounce
    const s = Math.sin(a), c2 = Math.cos(2 * a), s2 = Math.sin(2 * a);
    const dip = 0.5 - 0.5 * c2;
    px = 0.042 * s;
    py = -0.032 * dip;
    pz = 0.012 * s2;
    pelX = 4 * dip;
    pelY = 10 * s;
    pelZ = 6.5 * s;
    spX = 3 * dip;
    spY = -8 * s;
    spZ = -4 * s;
    chX = 2 * s2;
    chY = -11 * s;
    chZ = -3.5 * s;
    hdX = 5 * dip;
    hdY = 8 * s;
    hdZ = -3 * s;
    lHip = -8 - 14 * dip - 6 * Math.max(0, -s);
    rHip = -8 - 14 * dip - 6 * Math.max(0, s);
    lKnee = 16 + 22 * dip + 10 * Math.max(0, -s);
    rKnee = 16 + 22 * dip + 10 * Math.max(0, s);
    lHipZ = 5;
    rHipZ = -5;
    lArmX = -20 + 18 * s;
    rArmX = -20 - 18 * s;
    lArmZ = -20 + 8 * dip;
    rArmZ = 20 - 8 * dip;
    lElb = -46 - 14 * dip;
    rElb = -46 - 14 * dip;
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

  setEuler(byName, 'Bip01_L_Clavicle', 0, 0, -1 * DEG);
  setEuler(byName, 'Bip01_R_Clavicle', 0, 0, 1 * DEG);
  setEuler(byName, 'Bip01_L_UpperArm', lArmX * DEG, 0, lArmZ * DEG);
  setEuler(byName, 'Bip01_R_UpperArm', rArmX * DEG, 0, rArmZ * DEG);
  setEuler(byName, 'Bip01_L_Forearm', lElb * DEG, -10 * DEG, -4 * DEG);
  setEuler(byName, 'Bip01_R_Forearm', rElb * DEG, 10 * DEG, 4 * DEG);
  setEuler(byName, 'Bip01_L_Hand', 0, -8 * DEG, 0);
  setEuler(byName, 'Bip01_R_Hand', 0, 8 * DEG, 0);

  actor.character.human.setHand('left', { curl: [0.2, 0.25, 0.3, 0.35, 0.4], spread: 0.14 });
  actor.character.human.setHand('right', { curl: [0.2, 0.25, 0.3, 0.35, 0.4], spread: 0.14 });
  actor.character.human.solve();
  actor.root.updateMatrixWorld(true);
  void groundActor;
  return phase;
}

/**
 * Validate and play back a retargeted or baked motion JSON clip on an actor.
 *
 * Expected JSON format:
 * {
 *   "fps": 30,
 *   "duration": 4.0,
 *   "source": "mocap",
 *   "loop": true,
 *   "rootPosition": [[x, y, z], ...],
 *   "bones": {
 *     "Bip01_Pelvis": [[qx, qy, qz, qw], ...],
 *     "Bip01_Spine": [[qx, qy, qz, qw], ...]
 *   }
 * }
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
        actor.character.human.setHand('left', { curl: [0.18, 0.22, 0.28, 0.34, 0.4], spread: 0.08 });
        actor.character.human.setHand('right', { curl: [0.18, 0.22, 0.28, 0.34, 0.4], spread: 0.08 });
      }
      actor.character.human.solve();
      actor.root.updateMatrixWorld(true);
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
