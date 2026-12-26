// "The look and the shy beat" — gaze/head eye-leads-head tracking, slightly guarded posture,
// FACS shy facial expression (with automatic posture/head/shoulder fallback when face channels
// are absent or disabled), and the choreographed 7-stage shy beat.
//
// Coordinate & sign conventions (matching `src/motion.js`, `src/rig.js`, `src/vendor/jointLimits.js`):
//   Rest pose faces +Z, +X = actor's left, +Y = up. All bone Eulers use 'YXZ'.
//   - Spine / Spine1 / Spine2: +X leans/hunches forward.
//   - Clavicle lift UP (+Y): Bip01_L_Clavicle +Z, Bip01_R_Clavicle -Z.
//   - Clavicle protract forward (+Z): Bip01_L_Clavicle -Y, Bip01_R_Clavicle +Y.
//     Child UpperArm Z compensates ~0.82 * clavicleLiftZ so arms stay beside the torso.
//   - Neck (42%) & Head (58%): +Y turns LEFT (+X); +X pitches chin DOWN (-Y), so +UP pitch maps to -X;
//     bashful roll toward awaySide (+1 left, -1 right) uses -awaySide * rollMag around +Z.
//   - Eyes (`setGaze(yaw, pitch)`): +yaw LEFT (+X), +pitch UP (+Y), -pitch DOWN (-Y).

import * as THREE from 'three';
import { clamp, smoothstep } from './vendor/geometry.js';
import { softRange } from './vendor/jointLimits.js';
import { createFaceExpression } from './faceExpression.js';
import { EYE_LIMITS, personLimits } from './limits.js';

const DEG = Math.PI / 180;
const CANON_DURATION = 7.6;

/** Default duration of the 7-stage shy beat, in seconds. */
export const SHY_BEAT_DURATION = CANON_DURATION;

/** The 7 choreographed stages of the shy beat (times in seconds for default 7.6 s duration). */
export const SHY_BEAT_STAGES = Object.freeze([
  Object.freeze({ index: 1, id: 'snap', label: 'Eyes snap & brow lift', start: 0.00, end: 0.70 }),
  Object.freeze({ index: 2, id: 'hold', label: 'Hold eye contact & smile builds', start: 0.70, end: 1.95 }),
  Object.freeze({ index: 3, id: 'avert', label: 'Break contact, head tilt, shoulders & blush', start: 1.95, end: 3.15 }),
  Object.freeze({ index: 4, id: 'shySmile', label: 'Smile dip, shy smile & lowered lids', start: 3.15, end: 4.15 }),
  Object.freeze({ index: 5, id: 'peek', label: 'Sneak a glance with blink & look away', start: 4.15, end: 5.05 }),
  Object.freeze({ index: 6, id: 'settle', label: 'Hold look away, settle & warmest smile', start: 5.05, end: 6.45 }),
  Object.freeze({ index: 7, id: 'relax', label: 'Relax back to neutral', start: 6.45, end: 7.60 }),
]);

const _e = new THREE.Euler(0, 0, 0, 'YXZ');
const _qSpineInv = new THREE.Quaternion();
const _vEyes = new THREE.Vector3();
const _vRightEye = new THREE.Vector3();
const _vTarget = new THREE.Vector3();
const _vDir = new THREE.Vector3();

const mix = (a, b, t) => a + (b - a) * t;
const gauss = (x, s) => Math.exp(-0.5 * (x / s) ** 2);

/** Asymmetric physiological blink (~165 ms: fast closing sweep, smooth opening). */
function asymmetricBlink(t, start, dur = 0.165, amp = 1.0) {
  const u = (t - start) / dur;
  if (u <= 0 || u >= 1) return 0;
  if (u < 0.38) {
    const k = u / 0.38;
    return amp * k * k * (3 - 2 * k);
  }
  const k = (u - 0.38) / 0.62;
  return amp * ((1 - k) ** 1.65);
}

function setEuler(byName, name, x, y, z) {
  const b = byName?.[name];
  if (!b) return;
  _e.set(x, y, z, 'YXZ');
  b.quaternion.setFromEuler(_e);
}

function resolveTarget(target) {
  const character = target?.character ?? target;
  const root = target?.root ?? character?.group;
  const scaleFactor = target?.scaleFactor ?? 1;
  return { character, root, scaleFactor };
}

function stageForCanonicalTime(u) {
  for (let i = SHY_BEAT_STAGES.length - 1; i >= 0; i--) {
    if (u >= SHY_BEAT_STAGES[i].start) return SHY_BEAT_STAGES[i];
  }
  return SHY_BEAT_STAGES[0];
}

function worldEyesPoint(character, byName, out) {
  const lEye = byName?.left_eye;
  const rEye = byName?.right_eye;
  if (lEye && rEye) {
    lEye.getWorldPosition(out);
    rEye.getWorldPosition(_vRightEye);
    return out.add(_vRightEye).multiplyScalar(0.5);
  }
  const head = byName?.Bip01_Head;
  if (head) {
    head.getWorldPosition(out);
    out.y += 0.075;
    return out;
  }
  return out.set(0, 1.55, 0);
}

function computeTorsoTargetAngles(character, byName, targetWorldPos) {
  const spine2 = byName?.Bip01_Spine2 ?? byName?.Bip01_Spine1 ?? byName?.Bip01_Pelvis;
  if (!spine2) return { yaw: 0, pitch: 0, rawYaw: 0, valid: false };
  spine2.getWorldQuaternion(_qSpineInv).invert();
  worldEyesPoint(character, byName, _vEyes);
  _vDir.copy(targetWorldPos).sub(_vEyes);
  if (_vDir.lengthSq() < 1e-6) return { yaw: 0, pitch: 0, rawYaw: 0, valid: false };
  _vDir.normalize().applyQuaternion(_qSpineInv);
  const rawYaw = Math.atan2(_vDir.x, _vDir.z);
  const horiz = Math.hypot(_vDir.x, _vDir.z);
  const pitch = Math.atan2(_vDir.y, Math.max(1e-5, horiz)); // +UP, -DOWN
  return { yaw: rawYaw, pitch, rawYaw, valid: true };
}

function readViewerPosition(viewerTarget, out) {
  if (!viewerTarget) return false;
  if (typeof viewerTarget.getWorldPosition === 'function') {
    viewerTarget.updateMatrixWorld?.(true);
    viewerTarget.getWorldPosition(out);
    return true;
  }
  if (viewerTarget.isVector3) {
    out.copy(viewerTarget);
    return true;
  }
  if (Array.isArray(viewerTarget) && viewerTarget.length >= 3) {
    out.set(viewerTarget[0], viewerTarget[1], viewerTarget[2]);
    return true;
  }
  if (typeof viewerTarget.x === 'number' && typeof viewerTarget.y === 'number' && typeof viewerTarget.z === 'number') {
    out.set(viewerTarget.x, viewerTarget.y, viewerTarget.z);
    return true;
  }
  return false;
}

/**
 * Neutral, slightly guarded standing stance with controlled shoulder lift and torso hunch.
 * Accepts either an `actor` from `createHuman()` or a raw `character` from `buildHuman()`.
 */
export function poseGuardedStance(target, t = 0, {
  guard = 0.35,
  shoulderLift = 0,
  torsoHunch = 0,
  side = -1,
} = {}) {
  const { character, root, scaleFactor } = resolveTarget(target);
  const byName = character?.human?.byName;
  if (!byName) return;

  const g = clamp(guard, 0, 1);
  const sl = clamp(shoulderLift, 0, 1);
  const th = clamp(torsoHunch, 0, 1);
  const s = side >= 0 ? 1 : -1;

  character.group.position.set(0, 0, 0);
  character.group.quaternion.identity();
  for (const name of Object.keys(byName)) {
    byName[name].quaternion.identity();
  }

  const breath = Math.sin(t * 1.45);
  const sway = Math.sin(t * 0.62);

  // Subtle weight shift away from `side` and slight drop when hunching so the person looks smaller
  character.group.position.x = (-0.014 * s * g + 0.008 * sway) * scaleFactor;
  character.group.position.y = (-0.011 * th + 0.0018 * breath) * scaleFactor;

  setEuler(byName, 'Bip01_Pelvis', (1.2 + 0.8 * th) * DEG, -2.2 * s * g * DEG + 1.2 * sway * DEG, (1.2 * sway - 0.8 * s * g) * DEG);
  setEuler(byName, 'Bip01_Spine', (1.2 + 3.2 * th + 0.6 * breath) * DEG, (-0.8 * sway - 1.0 * s * g) * DEG, -0.8 * sway * DEG);
  setEuler(byName, 'Bip01_Spine1', (1.0 + 4.4 * th + 0.8 * breath) * DEG, (-0.6 * sway - 0.8 * s * g) * DEG, -0.5 * sway * DEG);
  setEuler(byName, 'Bip01_Spine2', (0.4 + 5.8 * th - 0.8 * breath) * DEG, (0.4 * sway - 0.7 * s * g) * DEG, -0.3 * sway * DEG);
  setEuler(byName, 'Bip01_Neck', 0, 0, 0);
  setEuler(byName, 'Bip01_Head', 0, 0, 0);

  // Soft guarded knees with flat compensatory feet
  const kneeFlex = 3.5 + 6.0 * th;
  const hipFlex = -(2.0 + 3.0 * th);
  const footComp = -(hipFlex + kneeFlex);
  setEuler(byName, 'Bip01_L_Thigh', hipFlex * DEG, 4.0 * DEG, 2.0 * DEG);
  setEuler(byName, 'Bip01_R_Thigh', (hipFlex + 0.4) * DEG, -4.0 * DEG, -2.0 * DEG);
  setEuler(byName, 'Bip01_L_Calf', kneeFlex * DEG, 0, 0);
  setEuler(byName, 'Bip01_R_Calf', (kneeFlex - 0.4) * DEG, 0, 0);
  setEuler(byName, 'Bip01_L_Foot', footComp * DEG, 0, -1.5 * DEG);
  setEuler(byName, 'Bip01_R_Foot', footComp * DEG, 0, 1.5 * DEG);

  // Clavicle lift (+Z on L, -Z on R) & forward protraction (-Y on L, +Y on R).
  // UpperArm Z compensates ~82% of clavicle lift so arms stay neatly tucked beside the ribs.
  const liftDeg = 1.5 * g + 8.0 * sl;
  const protractDeg = 1.8 * g + 5.5 * sl;
  setEuler(byName, 'Bip01_L_Clavicle', 0, -protractDeg * DEG, (-2.0 + liftDeg + 0.5 * breath) * DEG);
  setEuler(byName, 'Bip01_R_Clavicle', 0, protractDeg * DEG, (2.0 - liftDeg - 0.5 * breath) * DEG);
  setEuler(byName, 'Bip01_L_UpperArm', (2.0 - 4.5 * g - 5.5 * th) * DEG, -3.0 * g * DEG, (-32.5 - 0.82 * liftDeg + 0.7 * breath) * DEG);
  setEuler(byName, 'Bip01_R_UpperArm', (2.0 - 4.5 * g - 5.5 * th) * DEG, 3.0 * g * DEG, (32.5 + 0.82 * liftDeg - 0.7 * breath) * DEG);
  setEuler(byName, 'Bip01_L_Forearm', (-14.0 - 6.0 * g - 6.0 * th - 1.2 * breath) * DEG, -4.0 * g * DEG, -2.0 * DEG);
  setEuler(byName, 'Bip01_R_Forearm', (-14.0 - 6.0 * g - 6.0 * th - 1.2 * breath) * DEG, 4.0 * g * DEG, 2.0 * DEG);
  setEuler(byName, 'Bip01_L_Hand', 0, -8.0 * DEG, -2.0 * DEG);
  setEuler(byName, 'Bip01_R_Hand', 0, 8.0 * DEG, 2.0 * DEG);

  if (typeof character.human.setHand === 'function') {
    const curl = [0.22, 0.28, 0.34, 0.40, 0.46];
    character.human.setHand('left', { curl, spread: 0.03 });
    character.human.setHand('right', { curl, spread: 0.03 });
  }
  character.human.solve?.();
  root?.updateMatrixWorld?.(true);
}

/**
 * Pure analytical evaluation of the 7-stage shy beat at `time` seconds.
 * All channels are smooth across stage boundaries and relax strictly to 0 by `duration`.
 */
export function evaluateShyBeat(time = 0, { side = -1, duration = SHY_BEAT_DURATION } = {}) {
  const dur = Math.max(0.1, Number(duration) || SHY_BEAT_DURATION);
  const s = side >= 0 ? 1 : -1;
  const clampedTime = clamp(Number(time) || 0, 0, dur);
  const u = clampedTime * (CANON_DURATION / dur);
  const stage = stageForCanonicalTime(u);

  // Stage 7 relaxation multiplier (reaches exact 0 at u >= 7.52)
  const relaxEnv = 1 - smoothstep(6.45, 7.52, u);
  const enterEnv = smoothstep(0.0, 0.14, u);

  // 1. Eye contact vs averted floor gaze
  const snapIn = smoothstep(0.0, 0.12, u);
  const breakOut = smoothstep(1.95, 2.14, u);
  const peekEye = 0.96 * smoothstep(4.18, 4.32, u) * (1 - smoothstep(4.60, 4.96, u));
  const eyeContactRaw = Math.max(snapIn * (1 - breakOut), peekEye);
  const eyeContact = clamp(eyeContactRaw * (1 - smoothstep(6.45, 7.45, u)), 0, 1);

  const eyeAwayBuild = smoothstep(1.95, 2.16, u);
  const eyeAway = clamp(eyeAwayBuild * (1 - peekEye) * relaxEnv, 0, 1);

  // 2. Head contact (lags eyes!) vs bashful head turn/tuck/tilt
  const headSnapIn = smoothstep(0.16, 0.56, u);
  const headBreakOut = smoothstep(2.12, 2.65, u);
  const peekHead = 0.16 * smoothstep(4.20, 4.44, u) * (1 - smoothstep(4.62, 4.98, u));
  const headContact = clamp(Math.max(headSnapIn * (1 - headBreakOut), peekHead) * (1 - smoothstep(6.45, 7.45, u)), 0, 1);

  // Head settles slowly in Stage 6 (0.94 -> 0.35), then relaxes to 0 in Stage 7
  const headAwayBuild = smoothstep(2.12, 2.72, u);
  const headSettle = mix(1.0, 0.36, smoothstep(5.05, 6.45, u));
  const headAway = clamp(headAwayBuild * (1 - 0.18 * peekHead / 0.16) * headSettle * relaxEnv, 0, 1);

  // Soft floor pitch eases gently during Stage 6 while still clearly looking down
  const awayPitchBase = mix(-0.27, -0.19, smoothstep(5.05, 6.45, u));
  const eyeAwayYaw = (s * 0.31 * eyeAway) || 0;
  const eyeAwayPitch = (awayPitchBase * eyeAway) || 0;
  const headYawOffset = (s * 0.21 * headAway) || 0;
  const headPitchOffset = (-0.18 * headAway) || 0; // -pitch = chin down
  const headRoll = (-s * 0.16 * headAway) || 0;

  // 3. Single brow lift in Stage 1, subtle inner brow soften during Stage 5 peek
  const browLift = clamp(
    0.55 * gauss(u - 0.19, 0.11) * smoothstep(0.0, 0.08, u) * (1 - smoothstep(0.42, 0.60, u)) * relaxEnv,
    0,
    1,
  );
  const peekInnerBrow = 0.16 * smoothstep(4.18, 4.36, u) * (1 - smoothstep(4.68, 5.02, u)) * relaxEnv;
  const innerBrow = clamp(browLift + peekInnerBrow, 0, 1);
  const outerBrow = clamp(browLift * 0.92, 0, 1);

  // 4. Blink during Stage 5 sneak glance
  const blink = asymmetricBlink(u, 4.40, 0.165, 0.98) * relaxEnv;

  // 5. Shoulders lift & torso hunches in Stage 3, hold through 4-5, settle slowly in 6, relax in 7
  const postLiftBuild = smoothstep(2.05, 2.95, u);
  const postSettle = mix(1.0, 0.36, smoothstep(5.05, 6.45, u));
  const shoulderLift = clamp(
    (0.22 * enterEnv + (0.96 - 0.22) * postLiftBuild) * postSettle * relaxEnv,
    0,
    1,
  );
  const torsoHunch = clamp(
    (0.20 * enterEnv + (0.92 - 0.20) * postLiftBuild) * postSettle * relaxEnv,
    0,
    1,
  );

  // 6. Blush: faint on notice, warms in Stage 2, deepens strongly in Stage 3, lingers warmly in 6, relaxes in 7
  const blushRaw = 0.14 * enterEnv
    + 0.20 * smoothstep(0.65, 1.95, u)
    + 0.58 * smoothstep(2.05, 3.05, u)
    + 0.03 * smoothstep(3.15, 4.30, u)
    - 0.23 * smoothstep(5.05, 6.45, u);
  const blush = clamp(blushRaw * relaxEnv, 0, 1);

  // 7. Smile arc:
  //    Stage 2: builds smoothly 0.04 -> 0.56
  //    Stage 4: dips sharply down to ~0.20 around u = 3.45, returns as shy asymmetric smile (~0.48 / 0.40)
  //    Stage 6: warmest peak around u = 5.75..6.15 (~0.74 / 0.68 -> mean 0.71)
  //    Stage 7: relaxes to 0
  const s2Build = 0.04 * enterEnv + 0.52 * smoothstep(0.65, 1.90, u);
  const s4Dip = 0.36 * smoothstep(3.05, 3.42, u) * (1 - smoothstep(3.52, 4.00, u));
  const s4DropToShy = 0.12 * smoothstep(3.05, 3.55, u) * (1 - smoothstep(5.05, 5.55, u));
  const s6Warm = 0.18 * smoothstep(5.05, 5.82, u);
  const smileBase = clamp(s2Build - s4Dip - s4DropToShy + s6Warm, 0, 1);

  // Subtle bashful asymmetry during the Stage 4 shy smile & Stage 6 warm smile
  const shyAsym = 0.04 * smoothstep(3.45, 3.95, u) * (1 - smoothstep(6.25, 6.90, u));
  const smileL = clamp((smileBase + (s >= 0 ? shyAsym : -shyAsym * 0.6)) * relaxEnv, 0, 1);
  const smileR = clamp((smileBase + (s < 0 ? shyAsym : -shyAsym * 0.6)) * relaxEnv, 0, 1);
  const smile = 0.5 * (smileL + smileR);

  const cheekRaise = clamp(
    (smile * 0.66 + 0.06 * smoothstep(5.15, 5.90, u)) * relaxEnv,
    0,
    1,
  );
  const dimpler = clamp(
    (0.14 * smoothstep(0.95, 1.90, u)
      + 0.14 * smoothstep(3.45, 4.05, u)
      - 0.02 * smoothstep(5.20, 6.00, u)) * relaxEnv,
    0,
    1,
  );
  const lipDipEnv = smoothstep(3.15, 3.45, u) * (1 - smoothstep(3.85, 4.25, u));
  const lipPress = clamp(0.24 * lipDipEnv * relaxEnv, 0, 1);
  const chinRaise = clamp(0.20 * lipDipEnv * relaxEnv, 0, 1);
  const lipPart = clamp(
    (0.04 * smoothstep(1.10, 1.90, u) * (1 - smoothstep(2.90, 3.25, u))
      + 0.08 * smoothstep(5.25, 5.95, u)) * relaxEnv,
    0,
    1,
  );

  // 8. Eyelids: slight brief open on brow lift, gentle lower during Look/hold,
  //    noticeably lowered further during Stage 4-5, softly easing in Stage 6, neutral in Stage 7
  const lidLower = clamp(
    smoothstep(2.95, 3.65, u) * mix(1.0, 0.45, smoothstep(5.05, 6.45, u)) * relaxEnv,
    0,
    1,
  );
  const lidOpen = clamp(
    (0.07 * (browLift / 0.55) - 0.12 * smoothstep(0.85, 1.85, u) - 0.23 * lidLower) * relaxEnv,
    -0.4,
    0.4,
  );
  const lidDroop = clamp((0.06 * smoothstep(1.95, 2.75, u) + 0.18 * lidLower) * relaxEnv, 0, 0.35);
  const lidTighten = clamp(
    (0.08 * smoothstep(1.15, 1.90, u) + 0.12 * lidLower - 0.02 * smoothstep(5.15, 6.00, u)) * relaxEnv,
    0,
    1,
  );

  return {
    time: clampedTime,
    canonicalTime: u,
    duration: dur,
    stage: stage.index,
    stageId: stage.id,
    stageLabel: stage.label,
    side: s,
    eyeContact,
    headContact,
    eyeAway,
    headAway,
    eyeAwayYaw,
    eyeAwayPitch,
    headYawOffset,
    headPitchOffset,
    headRoll,
    shoulderLift,
    torsoHunch,
    browLift,
    innerBrow,
    outerBrow,
    blink,
    smile,
    smileL,
    smileR,
    cheekRaise,
    dimpler,
    lipPress,
    lipPart,
    chinRaise,
    lidLower,
    lidOpen,
    lidDroop,
    lidTighten,
    blush,
    done: clampedTime >= dur || u >= 7.58,
  };
}

/**
 * Create a live controller for "The look and the shy beat" on a `human-body` actor/character.
 * Gracefully degrades to head, eyes, shoulders, and torso posture when face channels are absent or disabled.
 */
export function createShyLook(people, target, {
  side = -1,
  mode = 'look',
  faceChannels = 'auto',
  faceExpression = null,
  eyeLag = 0.055,
  headLag = 0.24,
  maxHeadYaw = 38 * DEG,
  maxHeadUp = 20 * DEG,
  maxHeadDown = 26 * DEG,
  beatDuration = SHY_BEAT_DURATION,
  loopBeat = false,
  autoNotice = true,
  guard = 0.35,
  bend = undefined,
} = {}) {
  const { character } = resolveTarget(target);
  const byName = character?.human?.byName;

  const hasFaceSupport = Boolean(
    faceExpression
    || character?._faceExpression
    || (people?.rig && character?.meshes?.head && character?.eyeApertures && character?.rest?.positions),
  );

  let face = faceExpression ?? character?._faceExpression ?? null;
  let faceEnabled = faceChannels === true
    ? hasFaceSupport
    : (faceChannels === false ? false : hasFaceSupport);
  if (faceEnabled && !face && people?.rig) {
    face = createFaceExpression(people, character);
  }
  if (!face) faceEnabled = false;

  // Plausible conversational head turn limits intersected with person's anatomical ROM
  const lim = personLimits(character?.person);
  const clampHeadYaw = Math.min(maxHeadYaw, (lim.neck.twist + lim.head.twist) * 0.55 * DEG);
  const clampHeadUp = Math.min(maxHeadUp, (lim.neck.ext + lim.head.ext) * 0.45 * DEG);
  const clampHeadDown = Math.min(maxHeadDown, (lim.neck.flex + lim.head.flex) * 0.55 * DEG);

  let curSide = side >= 0 ? 1 : -1;
  let curMode = mode === 'beat' ? 'beat' : (mode === 'idle' ? 'idle' : 'look');
  let curLoop = Boolean(loopBeat);
  let viewerTarget = null;
  let clock = 0;

  // Soft-focus resting gaze slightly to the side
  const restYaw = () => curSide * 0.24;
  const restPitch = -0.04;

  // Continuous eye-leads-head tracking state (torso-relative angles, +yaw = LEFT, +pitch = UP)
  let eyeWorldYaw = restYaw();
  let eyeWorldPitch = restPitch;
  let headStage1Yaw = restYaw() * 0.55;
  let headStage1Pitch = restPitch * 0.55;
  let headYaw = restYaw() * 0.55;
  let headPitch = restPitch * 0.55;
  let headRoll = 0;
  let localEyeYaw = restYaw() * 0.45;
  let localEyePitch = restPitch * 0.45;

  // Smooth posture state
  let curShoulderLift = 0;
  let curTorsoHunch = 0;

  // First-notice brow lift + blink sequence in Look mode
  let noticed = false;
  let noticeTime = -1;
  let engagement = 0;

  // Shy beat playback state
  let beatTime = 0;
  let beatPaused = false;
  let beatBlendFrom = null;
  let beatBlendElapsed = 0;
  let curBeatSide = curSide;

  const state = {
    mode: curMode,
    stage: 0,
    stageId: 'idle',
    stageLabel: 'Soft-focus guarded stance',
    beatTime: 0,
    beatDuration,
    noticed: false,
    engagement: 0,
    hasFaceChannels: faceEnabled,
    hasFaceSupport,
    headYaw,
    headPitch,
    headRoll,
    eyeYaw: localEyeYaw,
    eyePitch: localEyePitch,
    shoulderLift: 0,
    torsoHunch: 0,
    blush: 0,
    smile: 0,
    blink: 0,
    browLift: 0,
    lidOpen: 0,
    weights: {},
  };

  function clampHead(y, p) {
    return {
      yaw: softRange(y, clampHeadYaw, clampHeadYaw),
      pitch: softRange(p, clampHeadDown, clampHeadUp),
    };
  }

  function applyPoseAndFace(dt, wShoulderLift, wTorsoHunch, nextHeadYaw, nextHeadPitch, nextHeadRoll, nextEyeWorldYaw, nextEyeWorldPitch, faceWeights) {
    const hClamped = clampHead(nextHeadYaw, nextHeadPitch);
    headYaw = hClamped.yaw;
    headPitch = hClamped.pitch;
    headRoll = nextHeadRoll;

    poseGuardedStance(target, clock, {
      guard,
      shoulderLift: wShoulderLift,
      torsoHunch: wTorsoHunch,
      side: curSide,
    });

    // Split head rotation across Neck (42%) and Head (58%).
    // Note: +X Euler pitches chin DOWN, so +UP pitch negates X.
    for (const [boneName, share] of [['Bip01_Neck', 0.42], ['Bip01_Head', 0.58]]) {
      setEuler(
        byName,
        boneName,
        -headPitch * share,
        headYaw * share,
        headRoll * share,
      );
    }

    // Local eye rotation relative to head (eye-leads-head + VOR counter-rotation)
    localEyeYaw = clamp(nextEyeWorldYaw - headYaw, -EYE_LIMITS.side * DEG, EYE_LIMITS.side * DEG) || 0;
    localEyePitch = clamp(nextEyeWorldPitch - headPitch, -EYE_LIMITS.down * DEG, EYE_LIMITS.up * DEG) || 0;

    character?.human?.setGaze?.(localEyeYaw, localEyePitch);
    character?.human?.solve?.();
    resolveTarget(target).root?.updateMatrixWorld?.(true);

    const resolvedBend = bend !== undefined ? bend : character?._bend;
    if (faceEnabled && face) {
      face.update({ ...faceWeights, gazePitch: localEyePitch }, { bend: resolvedBend, gazePitch: localEyePitch });
    }

    state.mode = curMode;
    state.hasFaceChannels = faceEnabled;
    state.noticed = noticed;
    state.engagement = engagement;
    state.headYaw = headYaw;
    state.headPitch = headPitch;
    state.headRoll = headRoll;
    state.eyeYaw = localEyeYaw;
    state.eyePitch = localEyePitch;
    state.shoulderLift = wShoulderLift;
    state.torsoHunch = wTorsoHunch;
    state.blush = faceEnabled ? (faceWeights.blush ?? 0) : 0;
    state.smile = faceEnabled ? (0.5 * ((faceWeights.smileL ?? faceWeights.smile ?? 0) + (faceWeights.smileR ?? faceWeights.smile ?? 0))) : 0;
    state.blink = faceEnabled ? (faceWeights.blink ?? Math.max(faceWeights.blinkL ?? 0, faceWeights.blinkR ?? 0)) : 0;
    state.browLift = faceEnabled ? (0.5 * ((faceWeights.innerBrowL ?? faceWeights.innerBrow ?? 0) + (faceWeights.innerBrowR ?? faceWeights.innerBrow ?? 0))) : 0;
    state.lidOpen = faceEnabled
      ? (0.5 * ((faceWeights.lidOpenL ?? faceWeights.lidOpen ?? 0) + (faceWeights.lidOpenR ?? faceWeights.lidOpen ?? 0)))
      : 0;
    state.weights = faceEnabled ? { ...faceWeights, gazePitch: localEyePitch } : {};
    void dt;
    return state;
  }

  function evalViewerAngles(fallbackYaw, fallbackPitch) {
    if (!readViewerPosition(viewerTarget, _vTarget)) {
      return { yaw: fallbackYaw, pitch: fallbackPitch, rawYaw: fallbackYaw, inCone: false, valid: false };
    }
    const res = computeTorsoTargetAngles(character, byName, _vTarget);
    if (!res.valid) {
      return { yaw: fallbackYaw, pitch: fallbackPitch, rawYaw: 0, inCone: false, valid: false };
    }
    const inCone = Math.abs(res.rawYaw) < 105 * DEG;
    const maxEyeHeadYaw = clampHeadYaw + EYE_LIMITS.side * DEG * 0.6;
    return {
      yaw: clamp(res.yaw, -maxEyeHeadYaw, maxEyeHeadYaw),
      pitch: clamp(res.pitch, -(clampHeadDown + EYE_LIMITS.down * DEG * 0.5), clampHeadUp + EYE_LIMITS.up * DEG * 0.5),
      rawYaw: res.rawYaw,
      inCone,
      valid: true,
    };
  }

  function applyBeatFrame(bTime, dt, instant = false) {
    const b = evaluateShyBeat(bTime, { side: curBeatSide, duration: beatDuration });
    const vAng = evalViewerAngles(0, 0);
    const tYaw = vAng.valid ? clamp(vAng.yaw, -clampHeadYaw, clampHeadYaw) : 0;
    const tPitch = vAng.valid ? clamp(vAng.pitch, -clampHeadDown, clampHeadUp) : 0;

    // Eye world target: blend between viewer contact and floor-side averted gaze
    let desiredEyeYaw = mix(tYaw, b.eyeAwayYaw, b.eyeAway);
    let desiredEyePitch = mix(tPitch, b.eyeAwayPitch, b.eyeAway);
    if (b.eyeContact > 0.01) {
      const contactMix = b.eyeContact / Math.max(b.eyeContact, b.eyeContact + b.eyeAway);
      desiredEyeYaw = mix(b.eyeAwayYaw, tYaw, contactMix);
      desiredEyePitch = mix(b.eyeAwayPitch, tPitch, contactMix);
    }
    const activeEyeW = clamp(b.eyeContact + b.eyeAway, 0, 1);
    desiredEyeYaw = (desiredEyeYaw * activeEyeW) || 0;
    desiredEyePitch = (desiredEyePitch * activeEyeW) || 0;

    // Head target: blend between viewer contact and bashful tucked/tilted away pose
    let targetHeadYaw = b.headAway > 0.001 || b.headContact > 0.001
      ? (tYaw * b.headContact + b.headYawOffset * b.headAway) / Math.max(1, b.headContact + b.headAway)
      : 0;
    let targetHeadPitch = b.headAway > 0.001 || b.headContact > 0.001
      ? (tPitch * b.headContact + b.headPitchOffset * b.headAway) / Math.max(1, b.headContact + b.headAway)
      : 0;
    // In Stage 7 as headContact & headAway both relax toward 0, smoothly return to neutral 0
    const activeHeadW = clamp(b.headContact + b.headAway, 0, 1);
    targetHeadYaw *= activeHeadW;
    targetHeadPitch *= activeHeadW;

    let finalHeadYaw = targetHeadYaw;
    let finalHeadPitch = targetHeadPitch;
    let finalHeadRoll = b.headRoll;
    let finalEyeYaw = desiredEyeYaw;
    let finalEyePitch = desiredEyePitch;

    if (!instant && beatBlendFrom && beatBlendElapsed < 0.14) {
      const w = smoothstep(0, 0.14, beatBlendElapsed);
      finalHeadYaw = mix(beatBlendFrom.headYaw, targetHeadYaw, w);
      finalHeadPitch = mix(beatBlendFrom.headPitch, targetHeadPitch, w);
      finalHeadRoll = mix(beatBlendFrom.headRoll, b.headRoll, w);
      finalEyeYaw = mix(beatBlendFrom.eyeWorldYaw, desiredEyeYaw, w);
      finalEyePitch = mix(beatBlendFrom.eyeWorldPitch, desiredEyePitch, w);
    }

    eyeWorldYaw = finalEyeYaw;
    eyeWorldPitch = finalEyePitch;
    headStage1Yaw = finalHeadYaw;
    headStage1Pitch = finalHeadPitch;
    curShoulderLift = b.shoulderLift;
    curTorsoHunch = b.torsoHunch;

    const effBlink = clamp(Math.max(b.lidDroop, b.blink), 0, 1);
    const faceWeights = {
      smileL: b.smileL,
      smileR: b.smileR,
      cheekRaiseL: b.cheekRaise,
      cheekRaiseR: b.cheekRaise,
      dimplerL: b.dimpler,
      dimplerR: b.dimpler,
      lipPress: b.lipPress,
      lipPart: b.lipPart,
      chinRaise: b.chinRaise,
      innerBrowL: b.innerBrow,
      innerBrowR: b.innerBrow,
      outerBrowL: b.outerBrow,
      outerBrowR: b.outerBrow,
      lidOpenL: b.lidOpen,
      lidOpenR: b.lidOpen,
      lidTightenL: b.lidTighten,
      lidTightenR: b.lidTighten,
      blinkL: effBlink,
      blinkR: effBlink,
      blush: b.blush,
    };

    state.stage = b.stage;
    state.stageId = b.stageId;
    state.stageLabel = b.stageLabel;
    state.beatTime = b.time;

    return applyPoseAndFace(
      dt,
      b.shoulderLift,
      b.torsoHunch,
      finalHeadYaw,
      finalHeadPitch,
      finalHeadRoll,
      finalEyeYaw,
      finalEyePitch,
      faceWeights,
    );
  }

  function update(dt = 1 / 60) {
    const safeDt = Math.max(0, Number(dt) || 0);
    clock += safeDt;

    if (curMode === 'beat') {
      if (!beatPaused) {
        beatTime += safeDt;
        beatBlendElapsed += safeDt;
        if (beatTime >= beatDuration) {
          if (curLoop) {
            beatTime %= beatDuration;
          } else {
            beatTime = beatDuration;
          }
        }
      }
      return applyBeatFrame(beatTime, safeDt, false);
    }

    // Continuous Look / Idle mode
    const vAng = evalViewerAngles(restYaw(), restPitch);
    const trackingActive = curMode === 'look' && vAng.valid && vAng.inCone;

    if (trackingActive) {
      if (!noticed && autoNotice) {
        noticed = true;
        noticeTime = 0;
      } else if (noticeTime >= 0) {
        noticeTime += safeDt;
      }
    } else if (curMode === 'idle') {
      engagement = Math.max(0, engagement - safeDt * 1.8);
    }

    const goalYaw = trackingActive ? vAng.yaw : restYaw();
    const goalPitch = trackingActive ? vAng.pitch : restPitch;
    const headGoal = clampHead(
      trackingActive ? goalYaw : restYaw() * 0.55,
      trackingActive ? goalPitch : restPitch * 0.55,
    );

    // Eyes track rapidly; head follows via two-stage critically-damped lag
    if (safeDt > 0) {
      const aEye = 1 - Math.exp(-safeDt / Math.max(0.01, eyeLag));
      eyeWorldYaw = mix(eyeWorldYaw, goalYaw, aEye);
      eyeWorldPitch = mix(eyeWorldPitch, goalPitch, aEye);

      const tauH = Math.max(0.02, headLag * 0.65);
      const aHead = 1 - Math.exp(-safeDt / tauH);
      headStage1Yaw = mix(headStage1Yaw, headGoal.yaw, aHead);
      headStage1Pitch = mix(headStage1Pitch, headGoal.pitch, aHead);
      headYaw = mix(headYaw, headStage1Yaw, aHead);
      headPitch = mix(headPitch, headStage1Pitch, aHead);
    }

    // Engagement eases smoothly once noticed
    if (trackingActive && noticed) {
      const aEng = safeDt > 0 ? (1 - Math.exp(-safeDt / 0.42)) : 0;
      engagement = mix(engagement, 1, aEng);
    }

    // First-notice brow lift (~0.17 s peak, fades by 0.52 s) then blink (~0.40..0.565 s, peak ~0.46 s)
    let browLift = 0;
    let noticeBlink = 0;
    if (noticeTime >= 0) {
      browLift = clamp(
        0.38 * gauss(noticeTime - 0.17, 0.105) * smoothstep(0.0, 0.07, noticeTime) * (1 - smoothstep(0.36, 0.52, noticeTime)),
        0,
        1,
      );
      noticeBlink = asymmetricBlink(noticeTime, 0.40, 0.165, 1.0);
    }

    // Steady Look posture & shy facial channels
    const targetShoulder = 0.32 * engagement;
    const targetHunch = 0.28 * engagement;
    if (safeDt > 0) {
      const aPost = 1 - Math.exp(-safeDt / 0.30);
      curShoulderLift = mix(curShoulderLift, targetShoulder, aPost);
      curTorsoHunch = mix(curTorsoHunch, targetHunch, aPost);
      headRoll = mix(headRoll, -curSide * 0.04 * engagement, aPost);
    } else {
      curShoulderLift = targetShoulder;
      curTorsoHunch = targetHunch;
    }

    const lidDroop = 0.09 * engagement;
    const effBlink = clamp(Math.max(lidDroop, noticeBlink), 0, 1);
    const faceWeights = {
      smileL: 0.36 * engagement,
      smileR: 0.32 * engagement,
      cheekRaiseL: 0.20 * engagement,
      cheekRaiseR: 0.18 * engagement,
      dimplerL: 0.15 * engagement,
      dimplerR: 0.14 * engagement,
      lipPress: 0.14 * engagement,
      lipPart: 0,
      chinRaise: 0.10 * engagement,
      innerBrowL: browLift,
      innerBrowR: browLift,
      outerBrowL: browLift * 0.9,
      outerBrowR: browLift * 0.9,
      lidOpenL: -0.18 * engagement + 0.06 * (browLift / 0.38),
      lidOpenR: -0.18 * engagement + 0.06 * (browLift / 0.38),
      lidTightenL: 0.12 * engagement,
      lidTightenR: 0.12 * engagement,
      blinkL: effBlink,
      blinkR: effBlink,
      blush: 0.28 * engagement,
    };

    state.stage = 0;
    state.stageId = trackingActive ? 'look' : 'idle';
    state.stageLabel = trackingActive ? 'The look' : 'Soft-focus guarded stance';
    state.beatTime = 0;

    return applyPoseAndFace(
      safeDt,
      curShoulderLift,
      curTorsoHunch,
      headYaw,
      headPitch,
      headRoll,
      eyeWorldYaw,
      eyeWorldPitch,
      faceWeights,
    );
  }

  return {
    state,
    face,
    stages: SHY_BEAT_STAGES,
    duration: beatDuration,
    get hasFaceChannels() { return faceEnabled; },
    get hasFaceSupport() { return hasFaceSupport; },
    get maxHeadYaw() { return clampHeadYaw; },
    get maxHeadUp() { return clampHeadUp; },
    get maxHeadDown() { return clampHeadDown; },

    setTarget(nextTarget) {
      viewerTarget = nextTarget ?? null;
      return this;
    },

    setSide(nextSide) {
      curSide = nextSide >= 0 ? 1 : -1;
      curBeatSide = curSide;
      return this;
    },

    setMode(nextMode) {
      if (nextMode === 'beat') {
        curMode = 'beat';
      } else if (nextMode === 'idle') {
        curMode = 'idle';
      } else {
        curMode = 'look';
      }
      state.mode = curMode;
      return this;
    },

    setFaceChannels(enabled) {
      const next = Boolean(enabled) && hasFaceSupport;
      if (next && !face && people?.rig) {
        face = createFaceExpression(people, character);
      }
      if (!next && face) {
        const resolvedBend = bend !== undefined ? bend : character?._bend;
        face.update({}, { bend: resolvedBend, gazePitch: 0 });
      }
      faceEnabled = Boolean(next && face);
      state.hasFaceChannels = faceEnabled;
      return this;
    },

    setLoop(enabled) {
      curLoop = Boolean(enabled);
      return this;
    },

    noticeNow() {
      noticed = true;
      noticeTime = 0;
      if (curMode !== 'look') curMode = 'look';
      return this;
    },

    triggerShyBeat({ side: overrideSide = null, loop: overrideLoop = null } = {}) {
      beatBlendFrom = { headYaw, headPitch, headRoll, eyeWorldYaw, eyeWorldPitch };
      beatBlendElapsed = 0;
      if (overrideSide != null) curBeatSide = overrideSide >= 0 ? 1 : -1;
      else curBeatSide = curSide;
      if (overrideLoop != null) curLoop = Boolean(overrideLoop);
      beatTime = 0;
      beatPaused = false;
      curMode = 'beat';
      state.mode = 'beat';
      return this;
    },

    pauseBeat() {
      beatPaused = true;
      return this;
    },

    resumeBeat() {
      beatPaused = false;
      return this;
    },

    seekBeat(t) {
      curMode = 'beat';
      beatTime = clamp(Number(t) || 0, 0, beatDuration);
      beatBlendFrom = null;
      beatBlendElapsed = 1;
      return applyBeatFrame(beatTime, 0, true);
    },

    resetNeutral() {
      curMode = 'idle';
      noticed = false;
      noticeTime = -1;
      engagement = 0;
      beatTime = 0;
      beatPaused = false;
      beatBlendFrom = null;
      eyeWorldYaw = restYaw();
      eyeWorldPitch = restPitch;
      headStage1Yaw = restYaw() * 0.55;
      headStage1Pitch = restPitch * 0.55;
      headYaw = restYaw() * 0.55;
      headPitch = restPitch * 0.55;
      headRoll = 0;
      curShoulderLift = 0;
      curTorsoHunch = 0;
      state.stage = 0;
      state.stageId = 'idle';
      state.stageLabel = 'Soft-focus guarded stance';
      state.beatTime = 0;
      return applyPoseAndFace(0, 0, 0, headYaw, headPitch, 0, eyeWorldYaw, eyeWorldPitch, {});
    },

    update,

    dispose() {
      if (face && faceEnabled) {
        const resolvedBend = bend !== undefined ? bend : character?._bend;
        face.update({}, { bend: resolvedBend, gazePitch: 0 });
      }
    },
  };
}
