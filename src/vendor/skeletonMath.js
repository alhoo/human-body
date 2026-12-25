// Pure-Math Anatomical Skeleton Solver (dependency-free for browser & Node tests)
//
// Models real skeletal joint mechanics for bipedal rigs (Rocketbox Bip01 / generic humanoids):
// 1. Orthonormal anatomical bone-frame alignment (eliminates rest-pose turnout bias and
//    setFromUnitVectors axial twist artifacts on femur, tibia, foot, and arms).
// 2. Closed-chain 2-bone leg IK with soft physiological knee-extension cushion, patellar
//    knee-over-foot tracking, and strict 1-DOF medial-lateral epicondylar knee hinge axis
//    shared between femur and tibia (with bounded physiological tibial torsion).
// 3. Multi-segment vertebral column distribution across lumbar (Spine), thoracolumbar (Spine1),
//    and thoracic (Spine2) segments, paired with acetabular hip-socket locking to Pelvis.
// 4. Metatarsophalangeal (MTP / Toe0) ground-contact hinge: toes stay flat on the floor
//    during ball-of-foot heel release instead of penetrating the stage.
// 5. Hill-inspired lower-limb & core muscle activation estimator driven by real joint angles,
//    joint angular velocities, and leg weight distribution.

const clamp = (x, lo, hi) => (x < lo ? lo : x > hi ? hi : x);
const clamp01 = (x) => (x < 0 ? 0 : x > 1 ? 1 : x);

export function vec3Sub(a, b) {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

export function vec3Dot(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function vec3Cross(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

export function vec3Len(a) {
  return Math.hypot(a[0], a[1], a[2]);
}

export function vec3Norm(a, fallback = [0, 1, 0]) {
  const l = Math.hypot(a[0], a[1], a[2]);
  if (l < 1e-9) return [fallback[0], fallback[1], fallback[2]];
  return [a[0] / l, a[1] / l, a[2] / l];
}

// Rotate vector v around unit axis k by angle rad (Rodrigues' formula).
export function rotateAroundAxis(v, k, angle) {
  if (Math.abs(angle) < 1e-8) return [v[0], v[1], v[2]];
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const kv = vec3Dot(k, v);
  const kxv = vec3Cross(k, v);
  return [
    v[0] * c + kxv[0] * s + k[0] * kv * (1 - c),
    v[1] * c + kxv[1] * s + k[1] * kv * (1 - c),
    v[2] * c + kxv[2] * s + k[2] * kv * (1 - c),
  ];
}

// Convert a 3x3 proper rotation matrix given as column vectors [u, v, w] (det = +1)
// into a unit quaternion [x, y, z, w].
export function basisToQuat(u, v, w) {
  const m00 = u[0], m01 = v[0], m02 = w[0];
  const m10 = u[1], m11 = v[1], m12 = w[1];
  const m20 = u[2], m21 = v[2], m22 = w[2];
  const trace = m00 + m11 + m22;
  let qx, qy, qz, qw;
  if (trace > 0) {
    const s = 0.5 / Math.sqrt(trace + 1.0);
    qw = 0.25 / s;
    qx = (m21 - m12) * s;
    qy = (m02 - m20) * s;
    qz = (m10 - m01) * s;
  } else if (m00 > m11 && m00 > m22) {
    const s = 2.0 * Math.sqrt(1.0 + m00 - m11 - m22);
    qw = (m21 - m12) / s;
    qx = 0.25 * s;
    qy = (m01 + m10) / s;
    qz = (m02 + m20) / s;
  } else if (m11 > m22) {
    const s = 2.0 * Math.sqrt(1.0 + m11 - m00 - m22);
    qw = (m02 - m20) / s;
    qx = (m01 + m10) / s;
    qy = 0.25 * s;
    qz = (m12 + m21) / s;
  } else {
    const s = 2.0 * Math.sqrt(1.0 + m22 - m00 - m11);
    qw = (m10 - m01) / s;
    qx = (m02 + m20) / s;
    qy = (m12 + m21) / s;
    qz = 0.25 * s;
  }
  const len = Math.hypot(qx, qy, qz, qw) || 1;
  return [qx / len, qy / len, qz / len, qw / len];
}

// Build a guaranteed right-handed orthonormal frame [u, v, w] from primary axis `axis`
// and reference anterior direction `anteriorHint` (so w = normalize(u x anteriorHint), v = w x u).
export function buildAnatomicalFrame(axis, anteriorHint) {
  const u = vec3Norm(axis, [0, -1, 0]);
  // Project anteriorHint perpendicular to u
  const d = vec3Dot(anteriorHint, u);
  let ant = [
    anteriorHint[0] - d * u[0],
    anteriorHint[1] - d * u[1],
    anteriorHint[2] - d * u[2],
  ];
  if (vec3Len(ant) < 1e-6) {
    // Fallback perpendicular to u
    ant = Math.abs(u[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
    const d2 = vec3Dot(ant, u);
    ant = [ant[0] - d2 * u[0], ant[1] - d2 * u[1], ant[2] - d2 * u[2]];
  }
  const v = vec3Norm(ant, [0, 0, 1]);
  const w = vec3Norm(vec3Cross(u, v), [-1, 0, 0]);
  const vOrtho = vec3Norm(vec3Cross(w, u), v);
  return { u, v: vOrtho, w };
}

// Compute the world-space delta quaternion R_delta = R_target * R_rest^T
// mapping rest anatomical frame `restFrame` onto `targetFrame`.
export function computeFrameDeltaQuat(restFrame, targetFrame) {
  // Columns of R_target * R_rest^T:
  // row i, col j = sum_k target_k[i] * rest_k[j]
  const ru = restFrame.u, rv = restFrame.v, rw = restFrame.w;
  const tu = targetFrame.u, tv = targetFrame.v, tw = targetFrame.w;
  const col0 = [
    tu[0] * ru[0] + tv[0] * rv[0] + tw[0] * rw[0],
    tu[1] * ru[0] + tv[1] * rv[0] + tw[1] * rw[0],
    tu[2] * ru[0] + tv[2] * rv[0] + tw[2] * rw[0],
  ];
  const col1 = [
    tu[0] * ru[1] + tv[0] * rv[1] + tw[0] * rw[1],
    tu[1] * ru[1] + tv[1] * rv[1] + tw[1] * rw[1],
    tu[2] * ru[1] + tv[2] * rv[1] + tw[2] * rw[1],
  ];
  const col2 = [
    tu[0] * ru[2] + tv[0] * rv[2] + tw[0] * rw[2],
    tu[1] * ru[2] + tv[1] * rv[2] + tw[1] * rw[2],
    tu[2] * ru[2] + tv[2] * rv[2] + tw[2] * rw[2],
  ];
  return basisToQuat(col0, col1, col2);
}

// Spine vertebral distribution fractions (cumulative from Pelvis to Spine2 = 1.0):
//   Spine  (L4-L5 lower lumbar):     18% of torso-relative rotation (hip sockets remain locked to Pelvis!)
//   Spine1 (L1-T10 thoracolumbar):   60% cumulative (+42%)
//   Spine2 (T1-T9 upper thoracic):  100% cumulative (+40%)
export const SPINE_FRACTIONS = Object.freeze([0.18, 0.60, 1.00]);

// Solve exact anatomical 2-bone leg (femur + tibia) with:
// - Soft physiological knee-extension cushion (zero singular snap at full extension)
// - Patellar knee-over-foot tracking coupled gently to pelvis heading (zero bow-legged splay)
// - Shared medial-lateral epicondylar knee hinge axis between femur & tibia (1-DOF knee joint)
// - Bounded physiological tibial torsion (max ±7 deg) near the ankle
export function solveAnatomicalLeg({
  hipPos,
  anklePos,
  upperLen,
  lowerLen,
  footYaw = 0,
  kneeTurn = 0,
  kneeTarget,
  pelvisForward = [0, 0, 1],
  side = 1,
}) {
  const span = vec3Sub(anklePos, hipPos);
  const rawDist = vec3Len(span);
  const totalLen = upperLen + lowerLen;
  const minDist = Math.max(0.08, Math.abs(upperLen - lowerLen) + 0.04);

  // Smooth C1 soft cushion only in the top 5 mm so near-straight legs never pop or invert the knee hinge.
  const cushion = 0.005;
  const softStart = totalLen - cushion;
  let dist = rawDist;
  if (dist > softStart) {
    const excess = dist - softStart;
    dist = softStart + (cushion - 0.0005) * Math.tanh(excess / cushion);
  }
  dist = clamp(dist, minDist, totalLen - 0.0005);

  const chord = vec3Norm(span, [0, -1, 0]);

  // Anatomical knee pole direction:
  // Blend foot heading + choreographed kneeTurn with pelvis heading so the femur tracks
  // physiologically inside the acetabulum (while preserving wide choreographed turnouts like Ballet passé).
  const pelvisYaw = Math.atan2(pelvisForward[0], pelvisForward[2]);
  const rawPoleYaw = footYaw + kneeTurn;
  let yawDiff = rawPoleYaw - pelvisYaw;
  yawDiff = Math.atan2(Math.sin(yawDiff), Math.cos(yawDiff));
  // Preserve explicit large dance turnouts (|kneeTurn| > 0.35 rad, e.g., Ballet passé),
  // while pulling normal walking/salsa steps gently toward natural hip-to-2nd-toe tracking.
  const pelvisPull = 0.20 * Math.exp(-((kneeTurn / 0.42) ** 2));
  const poleYaw = rawPoleYaw - pelvisPull * yawDiff;

  // Build knee-plane anterior vector orthogonal to the hip->ankle chord
  const poleHint = kneeTarget ? vec3Sub(kneeTarget, hipPos) : [Math.sin(poleYaw), 0, Math.cos(poleYaw)];
  const dot = vec3Dot(poleHint, chord);
  const kneeAnt = vec3Norm([
    poleHint[0] - dot * chord[0],
    poleHint[1] - dot * chord[1],
    poleHint[2] - dot * chord[2],
  ], [0, 0, 1]);

  // Shared medial-lateral epicondylar knee hinge axis (points character's right / -X when facing +Z)
  const kneeHinge = vec3Norm(vec3Cross(chord, kneeAnt), [-1, 0, 0]);

  // Exact Law of Cosines knee position
  const along = (upperLen * upperLen - lowerLen * lowerLen + dist * dist) / (2 * dist);
  const kneeOff = Math.sqrt(Math.max(0, upperLen * upperLen - along * along));
  const kneePos = [
    hipPos[0] + chord[0] * along + kneeAnt[0] * kneeOff,
    hipPos[1] + chord[1] * along + kneeAnt[1] * kneeOff,
    hipPos[2] + chord[2] * along + kneeAnt[2] * kneeOff,
  ];

  // Exact femur orthonormal frame [shaftDown, anteriorQuad, epicondylarHinge]
  const femurAxis = vec3Norm(vec3Sub(kneePos, hipPos), [0, -1, 0]);
  const femurAnt = vec3Norm(vec3Cross(kneeHinge, femurAxis), kneeAnt);
  const femurFrame = { u: femurAxis, v: femurAnt, w: kneeHinge };

  // Exact tibia orthonormal frame: locked to the femur's 1-DOF knee hinge axis!
  // Allow only tiny physiological distal tibial torsion (<= 6 deg) toward foot yaw so the
  // knee never twists illegally while the ankle still blends cleanly into the boot/shoe.
  const tibiaAxis = vec3Norm(vec3Sub(anklePos, kneePos), [0, -1, 0]);
  let footRelYaw = footYaw - poleYaw;
  footRelYaw = Math.atan2(Math.sin(footRelYaw), Math.cos(footRelYaw));
  const tibialTorsion = clamp(footRelYaw * 0.22, -0.105, 0.105);
  const tibiaHinge = vec3Norm(rotateAroundAxis(kneeHinge, tibiaAxis, tibialTorsion), kneeHinge);
  const tibiaAnt = vec3Norm(vec3Cross(tibiaHinge, tibiaAxis), kneeAnt);
  const tibiaFrame = { u: tibiaAxis, v: tibiaAnt, w: tibiaHinge };

  // Biomechanical joint angles (radians)
  const kneeFlex = Math.acos(clamp(vec3Dot(femurAxis, tibiaAxis), -1, 1));
  const hipForward = vec3Norm([pelvisForward[0], 0, pelvisForward[2]], [0, 0, 1]);
  const hipLeft = vec3Norm([hipForward[2], 0, -hipForward[0]], [1, 0, 0]);
  // Hip flexion > 0 when thigh swings forward (+anterior), hip abduction > 0 when thigh moves outward
  const hipFlex = Math.atan2(vec3Dot(femurAxis, hipForward), -femurAxis[1]);
  const hipAbd = Math.atan2(side * vec3Dot(femurAxis, hipLeft), -femurAxis[1]);
  const hipExtRot = side * yawDiff;

  return {
    kneePos,
    kneeHinge,
    femurFrame,
    tibiaFrame,
    kneeFlex,
    hipFlex,
    hipAbd,
    hipExtRot,
    poleYaw,
    reachRatio: rawDist / totalLen,
  };
}

// Solve anatomical foot (talocrural/subtalar) and forefoot MTP (Toe0) frames.
// When grounded with heel lifting (footPitch > 0), the foot pivots around the metatarsal ball
// while Toe0 counter-dorsiflexes so the toes stay flat on the stage floor!
export function solveAnatomicalFoot({
  footYaw = 0,
  footPitch = 0,
  footLift = 0,
  ballOffset = 0.145,
  heelOffset = 0.048,
  ankleDrop = 0.122,
  // Pitch range in radians. The default suits a foot on the floor; a lifted foot may need more
  // (a heel kick points the toes well past 53 degrees from horizontal).
  pitchRange = [-0.55, 0.92],
}) {
  // Exact rigid-body rocker rise around the metatarsal ball (pitch > 0) or heel (pitch < 0)
  // so the floor contact point stays flush with y = 0 without sinking or hovering!
  const clampedPitch = clamp(footPitch, pitchRange[0], pitchRange[1]);
  const cp = Math.cos(clampedPitch);
  const sp = Math.sin(clampedPitch);
  const ankleRockerRise = clampedPitch > 0
    ? Math.max(0, ballOffset * sp - ankleDrop * (1 - cp))
    : Math.max(0, heelOffset * (-sp) - ankleDrop * (1 - cp));

  // Horizontal forward and right-lateral axes for this foot's yaw
  const fwdHoriz = [Math.sin(footYaw), 0, Math.cos(footYaw)];
  const latAxis = [-Math.cos(footYaw), 0, Math.sin(footYaw)]; // matches rest Z (character's right)

  // Pitch foot forward axis around latAxis:
  // Positive footPitch tilts the heel UP and ball-direction DOWN (-Y) around the ankle.
  const footFwd = [fwdHoriz[0] * cp, -sp, fwdHoriz[2] * cp];
  const footUp = [fwdHoriz[0] * sp, cp, fwdHoriz[2] * sp];
  const footDown = [-footUp[0], -footUp[1], -footUp[2]];

  // Foot frame matches Bip01 Foot axes: u = down, v = forward, w = lateral (u x v = latAxis)
  const footFrame = buildAnatomicalFrame(footDown, footFwd);

  // Metatarsophalangeal (MTP / Toe0) floor-conformance:
  // When on the floor and heel is raised (clampedPitch > 0), keep toes flat (world pitch = 0)
  // up to physiological MTP dorsiflexion limit (~52 deg = 0.90 rad).
  const groundContact = 1 - clamp01((footLift - 0.004) / 0.028);
  const mtpDorsiflex = clampedPitch > 0
    ? Math.min(clampedPitch, 0.90) * groundContact
    : 0;
  const toeWorldPitch = clampedPitch - mtpDorsiflex;
  const ct = Math.cos(toeWorldPitch);
  const st = Math.sin(toeWorldPitch);
  const toeFwd = [fwdHoriz[0] * ct, -st, fwdHoriz[2] * ct];
  const toeUp = [fwdHoriz[0] * st, ct, fwdHoriz[2] * st];
  // Toe0 frame matches Bip01 Toe0 axes: u = forward, v = up, w = lateral (u x v = latAxis)
  const toeFrame = buildAnatomicalFrame(toeFwd, toeUp);

  return {
    ankleRockerRise,
    footFrame,
    toeFrame,
    mtpDorsiflex,
    latAxis,
  };
}

// Compute Hill-inspired physiological muscle activations a_m in [0, 1] for one leg
// from its solved skeleton state, vertical/angular loading, and stance weight.
export function estimateLegMuscleActivations({
  kneeFlex = 0.3,
  kneeVel = 0,
  hipFlex = 0,
  hipAbd = 0,
  hipExtRot = 0,
  footPitch = 0,
  footLift = 0,
  load = 0.5,
  pelvisRoll = 0,
  side = 1,
}) {
  const grounded = 1 - clamp01(footLift / 0.025);
  const stanceLoad = clamp01(load) * (0.25 + 0.75 * grounded);

  // 1. Quadriceps (rectus femoris + vasti): eccentric weight support during knee flexion
  //    AND concentric drive when straightening the stance knee (kneeVel < 0 under load!)
  const quadEcc = stanceLoad * clamp01((kneeFlex - 0.12) / 0.75);
  const quadExtDrive = stanceLoad * clamp01(-kneeVel / 2.8) * 0.55;
  const quadBase = stanceLoad * 0.24 + (1 - stanceLoad) * clamp01(hipFlex / 0.75) * 0.28;
  const quadriceps = clamp01(quadBase + quadEcc * 0.65 + quadExtDrive);

  // 2. Hamstrings (biceps femoris, semitendinosus): hip extension under load + active knee bend in swing
  const hamHipExt = stanceLoad * clamp01((-hipFlex + 0.12) / 0.48) * 0.55;
  const hamKneeBend = clamp01(kneeVel / 3.0) * 0.45 + (1 - stanceLoad) * clamp01((kneeFlex - 0.25) / 0.9) * 0.48;
  const hamstrings = clamp01(0.10 + hamHipExt + hamKneeBend);

  // 3. Gluteus maximus: hip extension & stance pelvic stabilization (keeps gluteal contour firm & full!)
  const gluteMax = clamp01(0.14 + stanceLoad * (0.48 + 0.42 * clamp01((-hipFlex + 0.18) / 0.50)));

  // 4. Gluteus medius: frontal-plane pelvic obliquity stabilizer on single-leg stance
  const hipLiftDir = side * pelvisRoll; // > 0 when this side's iliac crest is elevated on stance
  const gluteMed = clamp01(0.10 + stanceLoad * (0.45 + 0.45 * clamp01((hipLiftDir + 0.04) / 0.16) + 0.25 * clamp01(hipAbd / 0.35)));

  // 5. Hip adductors (gracilis, adductor longus/magnus): medial control during narrow Cuban steps & hip twist
  const adductors = clamp01(0.12 + stanceLoad * 0.28 + clamp01((-hipAbd + 0.06) / 0.28) * 0.42 + Math.abs(hipExtRot) * 0.35);

  // 6. Gastrocnemius & soleus (triceps surae): plantarflexion on ball of foot / push-off
  const plantar = clamp01(footPitch / 0.32);
  const calf = clamp01(0.10 + stanceLoad * 0.32 + plantar * (0.35 + 0.45 * grounded));

  // 7. Tibialis anterior: dorsiflexion on heel-strike or swing toe clearance
  const tibialis = clamp01(0.08 + clamp01(-footPitch / 0.28) * 0.72 + (1 - grounded) * 0.25);

  return {
    quadriceps,
    hamstrings,
    gluteMax,
    gluteMed,
    adductors,
    calf,
    tibialis,
  };
}
