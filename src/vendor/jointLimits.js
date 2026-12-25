// Anatomical joint limits for the Character Generator skeleton.
//
// Choreography (dance loops, gaits, sit poses, bystander reactions, ragdolls) drives the rig
// with raw rotations, and nothing in those drivers knows what a human joint can do. Left alone,
// a salsa spin twists a thigh through 230 degrees and an arm crosses through the chest.
// `bindCharacterToDanceRig` (runtime.js) routes every pose through this module, so the limits
// hold for any animation, not only the ones authored so far.
//
// Each limit is a range of motion in degrees, taken from clinical goniometry (AAOS / Kapandji /
// ISB joint coordinate conventions) and widened where trained dancers legitimately exceed the
// textbook figure (turnout, back bends, deep squats). Poses inside a limit pass through
// untouched. Past 85% of a limit the angle is squeezed smoothly (tanh) so it approaches the
// limit with a continuous velocity instead of hitting a wall, and it can never exceed it.
//
// Conventions (rig / character space: +X character left, +Y up, +Z anterior):
//   spine, neck, head   swing-twist about the segment's long axis (Y). flex > 0 leans forward.
//   shoulder            arm direction in the torso frame, twist about the arm's own axis.
//   elbow               hinge about X; flexion > 0 bends the forearm forward.
//   hip                 Cardan X-Z-Y of the thigh relative to the pelvis: flexion, abduction,
//                       axial rotation (external > 0, i.e. toes out).
import * as THREE from 'three';
import { computeFrameDeltaQuat, rotateAroundAxis, solveAnatomicalLeg } from './skeletonMath.js';

const DEG = Math.PI / 180;

/** Range of motion in degrees. Frozen so callers cannot loosen the limits by accident. */
export const JOINT_LIMITS = Object.freeze({
  // Pelvis -> Spine2 (lumbar + thoracic combined).
  spine: Object.freeze({ flex: 60, ext: 30, lat: 32, twist: 45 }),
  // Spine2 -> Neck, then Neck -> Head. Sum is the head against the torso:
  // flexion 70, extension 85, lateral 55, rotation 90.
  neck: Object.freeze({ flex: 40, ext: 45, lat: 35, twist: 50 }),
  head: Object.freeze({ flex: 30, ext: 40, lat: 20, twist: 40 }),
  shoulder: Object.freeze({
    // How far the humerus can swing behind the coronal plane (extension / horizontal abduction).
    extension: 55,
    // Humeral axial rotation, measured from the shortest swing out of the hanging pose.
    twist: 110,
  }),
  // The elbow is a hinge. `hyper` is the few degrees of extension past straight, `carry` the
  // carrying angle (forearm out of the sagittal plane), `twist` pronation / supination.
  elbow: Object.freeze({ flex: 150, hyper: 5, carry: 12, twist: 95 }),
  wrist: Object.freeze({ flex: 75, ext: 75 }),
  hip: Object.freeze({ flex: 125, ext: 25, abd: 50, add: 35, extRot: 65, intRot: 45 }),
  knee: Object.freeze({ flex: 150 }),
  // Dorsiflexion / plantarflexion of the foot against the shank, and how far the foot can yaw
  // against the knee plane (tibial torsion plus subtalar motion).
  ankle: Object.freeze({ dorsi: 28, plantar: 55, torsion: 30 }),
  // Hands and forearms may not pass into the pelvis, belly, chest or thighs. `clearance` (m) is how
  // far inside the body's outline the centre of an arm may be before it is pushed out; negative,
  // because a forearm is ~3.5 cm thick, so its centre has to stay that far outside the skin.
  // `thighClearance` is the same for the thigh capsules, which are sized as an inner core (an arm
  // hanging at the hip is already beside the leg, not in it). `maxSwing` (deg) caps how far the
  // whole arm is swung about the shoulder to get clear.
  body: Object.freeze({ clearance: -0.03, thighClearance: 0, maxSwing: 85 }),
});

const KNEE = 0.85; // fraction of a limit where the soft squeeze begins

/** Squeeze a non-negative magnitude into [0, limit): identity up to `knee * limit`, then tanh. */
export function softMagnitude(x, limit, knee = KNEE) {
  const k = limit * knee;
  if (x <= k) return x;
  const room = limit - k;
  return k + room * Math.tanh((x - k) / room);
}

/** Squeeze a signed value into (-negLimit, posLimit). Limits are positive magnitudes. */
export function softRange(x, negLimit, posLimit, knee = KNEE) {
  return x >= 0 ? softMagnitude(x, posLimit, knee) : -softMagnitude(-x, negLimit, knee);
}

const TURN_BLEND = 60 * DEG;

/**
 * `softRange` for an angle that wraps (axial twist, foot yaw). A rotation of half a turn away from
 * neutral is as near one end of the range as the other, so a plain clamp snaps from one limit to
 * the other as the wrapped angle crosses +/-pi: a spinning pelvis would make a planted foot pop
 * across the whole range in one frame. Within `TURN_BLEND` of the wrap the result is eased to the
 * middle of the range instead, so it is continuous around the whole circle. `wrapWeight` (0..1)
 * scales that easing, for callers whose twist stops being defined in part of its domain.
 */
export function softTurn(x, negLimit, posLimit, wrapWeight = 1, knee = KNEE) {
  const a = Math.atan2(Math.sin(x), Math.cos(x));
  const s = softRange(a, negLimit, posLimit, knee);
  const w = wrapWeight * smoothstepWrap(Math.abs(a));
  return w === 0 ? s : s + ((posLimit - negLimit) / 2 - s) * w;
}
const smoothstepWrap = (x) => {
  const t = Math.min(1, Math.max(0, (x - (Math.PI - TURN_BLEND)) / TURN_BLEND));
  return t * t * (3 - 2 * t);
};

/** Smoothly keep `v` above `floor`: identity from `floor + margin` up, strictly above below it. */
export function softFloor(v, floor, margin) {
  if (v >= floor + margin) return v;
  return floor + margin * Math.exp((v - floor - margin) / margin);
}

const wrapPi = (a) => Math.atan2(Math.sin(a), Math.cos(a));
const smoothstep = (lo, hi, x) => {
  const t = Math.min(1, Math.max(0, (x - lo) / (hi - lo)));
  return t * t * (3 - 2 * t);
};

const _tw = new THREE.Quaternion();
const _sw = new THREE.Quaternion();
const _fix = new THREE.Quaternion();
const _d = new THREE.Vector3();
const _d2 = new THREE.Vector3();
const _axis = new THREE.Vector3();

function positiveW(q) {
  if (q.w < 0) q.set(-q.x, -q.y, -q.z, -q.w);
  return q;
}

/** Twist of `q` (w >= 0) about +Y, in (-pi, pi]. */
function twistAboutY(q) {
  return Math.hypot(q.y, q.w) < 1e-9 ? 0 : 2 * Math.atan2(q.y, q.w);
}

/**
 * Split `q` into swing * twist about +Y. Fills `_sw` (swing) and returns the twist angle plus the
 * swing as a rotation vector (sx about X, sz about Z; the Y part is zero by construction).
 */
function splitSwingTwist(q, out) {
  const twist = twistAboutY(q);
  _tw.set(0, -Math.sin(twist / 2), 0, Math.cos(twist / 2)); // twist inverse
  _sw.copy(q).multiply(_tw);
  positiveW(_sw);
  const s = Math.hypot(_sw.x, _sw.y, _sw.z);
  const k = s > 1e-9 ? (2 * Math.atan2(s, _sw.w)) / s : 2;
  out.twist = twist;
  out.sx = _sw.x * k;
  out.sz = _sw.z * k;
  return out;
}

function composeSwingTwist(q, sx, sz, twist) {
  const angle = Math.hypot(sx, sz);
  if (angle > 1e-9) _sw.setFromAxisAngle(_axis.set(sx / angle, 0, sz / angle), angle);
  else _sw.identity();
  _tw.set(0, Math.sin(twist / 2), 0, Math.cos(twist / 2));
  return q.copy(_sw).multiply(_tw);
}

const _split = { twist: 0, sx: 0, sz: 0 };

/**
 * Limit a spine / neck / head segment given as its rotation relative to its parent, in place.
 * `lim` is one of JOINT_LIMITS.spine / neck / head (degrees). The swing (lean and side bend) is
 * confined to an ellipse with separate forward and backward reach; twist is a symmetric range.
 * Returns true if the rotation had to change.
 */
export function limitSegment(q, lim) {
  positiveW(q);
  splitSwingTwist(q, _split);
  const { twist, sx, sz } = _split;
  const lx = (sx >= 0 ? lim.flex : lim.ext) * DEG;
  const lz = lim.lat * DEG;
  const r = Math.hypot(sx / lx, sz / lz);
  const rSoft = softMagnitude(r, 1);
  const tSoft = softTurn(twist, lim.twist * DEG, lim.twist * DEG);
  if (rSoft === r && tSoft === twist) return false;
  const k = r > 1e-9 ? rSoft / r : 1;
  composeSwingTwist(q, sx * k, sz * k, tSoft);
  return true;
}

/**
 * Where the arm may go relative to the torso. Built once per arm from the bind pose.
 *   shoulderX / shoulderZ  shoulder joint offset from the torso origin (mirrored: X > 0)
 *   upperLen               shoulder to elbow
 * The chest is modelled as an ellipse around the spine; the elbow may not enter it.
 */
export function makeArmModel({ shoulderX, shoulderZ = 0, upperLen }) {
  return {
    shoulderX,
    shoulderZ,
    upperLen,
    torsoA: 0.72 * shoulderX, // half width of the chest
    torsoB: 0.52 * shoulderX, // half depth of the chest
    torsoZ: shoulderZ + 0.1 * shoulderX, // the chest sits slightly ahead of the shoulder line
  };
}

/**
 * Push the unit arm direction `d` (torso frame, hanging = -Y) into the reachable set, in place:
 * not far behind the back, and with the elbow outside the chest ellipse.
 */
function constrainArmDirection(d, side, model, lim) {
  const zMin = -Math.sin(lim.extension * DEG);
  if (d.z < zMin + 0.12) {
    const z = softFloor(d.z, zMin, 0.12);
    const n = d.x * d.x + d.y * d.y;
    const k = n > 1e-12 ? Math.sqrt(Math.max(0, 1 - z * z) / n) : 0;
    d.set(d.x * k, n > 1e-12 ? d.y * k : -Math.sqrt(Math.max(0, 1 - z * z)), z);
  }
  const { shoulderX, shoulderZ, upperLen, torsoA, torsoB, torsoZ } = model;
  // The chest ends at the shoulders: an elbow raised well above them cannot be inside it.
  const w = 1 - smoothstep(0, 0.4 * upperLen, upperLen * d.y);
  if (w < 0.02) return;
  const a = torsoA * w;
  const b = torsoB * w;
  const want = Math.sqrt(Math.max(0, 1 - d.y * d.y)); // horizontal share of the unit arm
  // Elbow metric at azimuth psi about the shoulder (mirrored so the shoulder is at +X): the
  // elbow is outside the chest when this is >= 1. The arm's height, hence `want`, is fixed.
  const clear = (psi) => {
    const ex = shoulderX + upperLen * want * Math.cos(psi);
    const ez = shoulderZ + upperLen * want * Math.sin(psi);
    return (ex / a) ** 2 + ((ez - torsoZ) / b) ** 2;
  };
  const ok = (psi) => clear(psi) >= 1 && want * Math.sin(psi) >= zMin;
  const psi0 = Math.atan2(d.z, side * d.x);
  if (clear(psi0) >= 1) return;
  // Nearest azimuth, either way round, that leaves the chest: scan, then bisect to the edge.
  // An arm that was at the side or in front goes round the front of the chest (hand to the
  // opposite hip); one already clearly behind the body stays behind it.
  const step = 3 * DEG;
  const behindBias = Math.sin(psi0) < -0.35 ? 1 : 1.6;
  let best = null;
  for (const dir of [1, -1]) {
    let prev = psi0;
    for (let k = 1; k <= 60; k++) {
      const psi = psi0 + dir * k * step;
      if (ok(psi)) {
        let lo = prev, hi = psi;
        for (let i = 0; i < 8; i++) {
          const mid = 0.5 * (lo + hi);
          if (ok(mid)) hi = mid; else lo = mid;
        }
        const found = hi + dir * 0.002;
        const cost = k * step * (Math.sin(found) < 0 ? behindBias : 1);
        if (!best || cost < best.dist) best = { psi: found, dist: cost };
        break;
      }
      prev = psi;
    }
  }
  if (best) d.set(side * want * Math.cos(best.psi), d.y, want * Math.sin(best.psi));
}

/**
 * Limit an upper arm given as its rotation relative to the torso (hanging straight = identity),
 * in place. Returns true if it changed.
 */
export function limitShoulder(q, side, model, lim = JOINT_LIMITS.shoulder) {
  positiveW(q);
  _d.set(0, -1, 0).applyQuaternion(q);
  _d2.copy(_d);
  constrainArmDirection(_d2, side, model, lim);
  let changed = false;
  if (_d2.distanceToSquared(_d) > 1e-12) {
    _fix.setFromUnitVectors(_d, _d2.normalize());
    q.premultiply(_fix);
    positiveW(q);
    changed = true;
  }
  // Twist is undefined with the arm straight up (the swing flips), so stop limiting it there.
  const elevation = Math.acos(Math.min(1, Math.max(-1, -_d2.y)));
  const open = smoothstep(150 * DEG, 172 * DEG, elevation);
  const limit = lim.twist * DEG + (Math.PI - lim.twist * DEG) * open;
  const twist = twistAboutY(q);
  const tSoft = softTurn(twist, limit, limit, 1 - open);
  if (tSoft !== twist) {
    _fix.set(0, Math.sin((tSoft - twist) / 2), 0, Math.cos((tSoft - twist) / 2));
    q.multiply(_fix); // about the arm's own axis, so only the twist changes
    changed = true;
  }
  return changed;
}

/**
 * Limit a forearm given as its rotation relative to the upper arm (straight = identity), in place.
 * Flexion is bounded, hyperextension is a few degrees, sideways swing is the carrying angle,
 * and twist is pronation / supination. Returns true if it changed.
 */
export function limitElbow(q, lim = JOINT_LIMITS.elbow) {
  positiveW(q);
  _d.set(0, -1, 0).applyQuaternion(q);
  const lat = Math.asin(Math.min(1, Math.max(-1, _d.x)));
  const flex = Math.atan2(_d.z, -_d.y);
  const latSoft = softRange(lat, lim.carry * DEG, lim.carry * DEG);
  const flexSoft = softRange(flex, lim.hyper * DEG, lim.flex * DEG);
  let changed = false;
  if (latSoft !== lat || flexSoft !== flex) {
    _d2.set(Math.sin(latSoft), -Math.cos(latSoft) * Math.cos(flexSoft), Math.cos(latSoft) * Math.sin(flexSoft));
    _fix.setFromUnitVectors(_d, _d2);
    q.premultiply(_fix);
    positiveW(q);
    changed = true;
  }
  const twist = twistAboutY(q);
  const tSoft = softTurn(twist, lim.twist * DEG, lim.twist * DEG);
  if (tSoft !== twist) {
    _fix.set(0, Math.sin((tSoft - twist) / 2), 0, Math.cos((tSoft - twist) / 2));
    q.multiply(_fix);
    changed = true;
  }
  return changed;
}

/** Wrist flexion / extension about X, radians in and out. */
export function limitWrist(x, lim = JOINT_LIMITS.wrist) {
  return softRange(x, lim.ext * DEG, lim.flex * DEG);
}

// ---------------------------------------------------------------------------
// Legs
// ---------------------------------------------------------------------------

const _qPelInv = new THREE.Quaternion();
const _qThigh = new THREE.Quaternion();
const _euler = new THREE.Euler(0, 0, 0, 'XZY');
const _uP = new THREE.Vector3();
const _uW = new THREE.Vector3();
const _rot = new THREE.Quaternion();
const _rv = new THREE.Vector3();
const _hip = { flex: 0, abd: 0, rot: 0 };

const _down = new THREE.Vector3(0, -1, 0);
const _splay = new WeakMap();

// The bind thigh is a few degrees off vertical. Measuring against a bone axis that points
// exactly down makes flexion and abduction (where the femur points) agree with the Cardan
// angles, so one decomposition serves for both measuring and rebuilding a limited leg.
function bindSplay(thighRestFrame) {
  let s = _splay.get(thighRestFrame);
  if (!s) {
    const u = thighRestFrame.u;
    s = new THREE.Quaternion().setFromUnitVectors(_down, _uP.set(u[0], u[1], u[2]).normalize());
    _splay.set(thighRestFrame, s);
  }
  return s;
}

/**
 * Hip flexion, abduction and axial rotation (radians) of a solved femur frame, in the pelvis
 * frame: the Cardan X-Z-Y angles of the thigh relative to the pelvis. Flexion > 0 swings the
 * knee forward, abduction > 0 outward, rotation > 0 turns the toes out. `qPelvisInv` is the
 * inverse pelvis rotation; `thighRestFrame` the bind femur frame.
 */
export function hipAngles(femurFrame, thighRestFrame, qPelvisInv, side, out = {}) {
  const dq = computeFrameDeltaQuat(thighRestFrame, femurFrame);
  _qThigh.set(dq[0], dq[1], dq[2], dq[3]).premultiply(qPelvisInv).multiply(bindSplay(thighRestFrame));
  _euler.setFromQuaternion(_qThigh, 'XZY');
  out.flex = -_euler.x;
  out.abd = side * _euler.z;
  out.rot = side * _euler.y;
  return out;
}

const _bx = new THREE.Vector3();
const _qb = new THREE.Quaternion();

/**
 * Build a leg directly from hip angles and knee flexion, with no IK: the closed-form answer
 * used when the iterative correction has not landed inside the range. Returns the same fields
 * `solveAnatomicalLeg` does that the retargeter reads (femurFrame, tibiaFrame, kneePos, kneeFlex),
 * plus `anklePos`.
 */
export function legFromHipAngles({ hipPos, qPelvis, thighRestFrame, side, flex, abd, rot, kneeFlex, upperLen, lowerLen }) {
  _euler.set(-flex, side * rot, side * abd, 'XZY'); // x flexion, y axial rotation, z abduction
  _qb.setFromEuler(_euler).premultiply(qPelvis);
  _qb.multiply(_qThigh.copy(bindSplay(thighRestFrame)).invert()); // delta = omega * splay^-1
  const col = (c) => _bx.set(c[0], c[1], c[2]).applyQuaternion(_qb).toArray();
  const u = col(thighRestFrame.u);
  const v = col(thighRestFrame.v);
  const w = col(thighRestFrame.w);
  const ck = Math.cos(kneeFlex);
  const sk = Math.sin(kneeFlex);
  const shin = [u[0] * ck - v[0] * sk, u[1] * ck - v[1] * sk, u[2] * ck - v[2] * sk];
  const sl = Math.hypot(shin[0], shin[1], shin[2]) || 1;
  shin[0] /= sl; shin[1] /= sl; shin[2] /= sl;
  const tv = [w[1] * shin[2] - w[2] * shin[1], w[2] * shin[0] - w[0] * shin[2], w[0] * shin[1] - w[1] * shin[0]];
  const tl = Math.hypot(tv[0], tv[1], tv[2]) || 1;
  const kneePos = [hipPos[0] + u[0] * upperLen, hipPos[1] + u[1] * upperLen, hipPos[2] + u[2] * upperLen];
  return {
    femurFrame: { u, v, w },
    tibiaFrame: { u: shin, v: [tv[0] / tl, tv[1] / tl, tv[2] / tl], w },
    kneePos,
    kneeHinge: w,
    kneeFlex,
    anklePos: [kneePos[0] + shin[0] * lowerLen, kneePos[1] + shin[1] * lowerLen, kneePos[2] + shin[2] * lowerLen],
  };
}

const tol = 0.4 * DEG;

/**
 * `solveAnatomicalLeg` with human limits on top. The leg is solved as before, then
 *   - the knee never folds past `knee.flex` (the ankle is held off the hip instead),
 *   - the knee plane is turned until the hip's axial rotation is inside its range,
 *   - the whole leg is swung about the hip until flexion and abduction are inside theirs,
 *   - the foot may yaw only so far from the knee plane, and pitch only so far from the shank.
 * A foot the choreography wants outside these ranges ends up where the leg can really reach, so
 * it can float or pivot; it never twists. Returns the solver's result plus `footYaw` and
 * `footPitch` to use for the foot, and the ankle the leg was actually solved to.
 *
 * `ctx`: { qPelvis: THREE.Quaternion, thighRestFrame, limits?: JOINT_LIMITS-shaped | null }.
 */
export function solveLimitedLeg(input, ctx) {
  const lim = ctx.limits === undefined ? JOINT_LIMITS : ctx.limits;
  const solve = (extra) => solveAnatomicalLeg({ ...input, ...extra });
  if (!lim) {
    const res = solve({});
    res.footYaw = input.footYaw ?? 0;
    res.footPitch = input.footPitch ?? 0;
    return res;
  }

  const { hipPos, upperLen, lowerLen, side = 1 } = input;
  const footYaw = input.footYaw ?? 0;
  const footPitch = input.footPitch ?? 0;
  const pf = input.pelvisForward ?? [0, 0, 1];
  _qPelInv.copy(ctx.qPelvis).invert();

  // The knee cannot fold past its limit: keep the ankle a minimum chord away from the hip.
  let ankle = input.anklePos;
  {
    const sx = ankle[0] - hipPos[0];
    const sy = ankle[1] - hipPos[1];
    const sz = ankle[2] - hipPos[2];
    const dist = Math.hypot(sx, sy, sz);
    const closed = Math.PI - lim.knee.flex * DEG; // interior knee angle at full flexion
    const dMin = Math.sqrt(upperLen * upperLen + lowerLen * lowerLen - 2 * upperLen * lowerLen * Math.cos(closed));
    if (dist < dMin) {
      const k = dist > 1e-6 ? dMin / dist : 0;
      ankle = dist > 1e-6
        ? [hipPos[0] + sx * k, hipPos[1] + sy * k, hipPos[2] + sz * k]
        : [hipPos[0], hipPos[1] - dMin, hipPos[2]];
    }
  }

  // First pass: aim the knee plane inside the hip's rotation range from the pelvis heading.
  let kneeTurn = input.kneeTurn ?? 0;
  if (!input.kneeTarget) {
    const pelvisYaw = Math.atan2(pf[0], pf[2]);
    const rel = wrapPi(footYaw + kneeTurn - pelvisYaw);
    const ext = side * rel;
    const extSoft = softTurn(ext, lim.hip.intRot * DEG, lim.hip.extRot * DEG);
    if (extSoft !== ext) kneeTurn = wrapPi(pelvisYaw + side * extSoft - footYaw);
  }
  let res = solve({ anklePos: ankle, kneeTurn });

  // Targets are fixed from the first solve so repeated squeezing cannot compound.
  hipAngles(res.femurFrame, ctx.thighRestFrame, _qPelInv, side, _hip);
  const target = {
    flex: softRange(_hip.flex, lim.hip.ext * DEG, lim.hip.flex * DEG),
    abd: softRange(_hip.abd, lim.hip.add * DEG, lim.hip.abd * DEG),
    rot: softTurn(_hip.rot, lim.hip.intRot * DEG, lim.hip.extRot * DEG),
  };
  let cur = { flex: _hip.flex, abd: _hip.abd, rot: _hip.rot };
  let kneeTarget = null;

  for (let it = 0; it < 4; it++) {
    const eFlex = target.flex - cur.flex;
    const eAbd = target.abd - cur.abd;
    const eRot = target.rot - cur.rot;
    if (Math.abs(eFlex) < tol && Math.abs(eAbd) < tol && Math.abs(eRot) < tol) break;

    if (Math.abs(eFlex) >= tol || Math.abs(eAbd) >= tol) {
      // Swing the whole leg about the hip so the femur lands on the clamped direction.
      _uW.set(res.femurFrame.u[0], res.femurFrame.u[1], res.femurFrame.u[2]);
      const b = side * target.abd;
      _uP.set(Math.sin(b), -Math.cos(b) * Math.cos(target.flex), Math.cos(b) * Math.sin(target.flex));
      _uP.applyQuaternion(ctx.qPelvis);
      _rot.setFromUnitVectors(_uW, _uP);
      const turn = (p) => {
        _rv.set(p[0] - hipPos[0], p[1] - hipPos[1], p[2] - hipPos[2]).applyQuaternion(_rot);
        return [hipPos[0] + _rv.x, hipPos[1] + _rv.y, hipPos[2] + _rv.z];
      };
      kneeTarget = turn(res.kneePos);
      ankle = turn(ankle);
      res = solve({ anklePos: ankle, kneeTarget, kneeTurn });
      hipAngles(res.femurFrame, ctx.thighRestFrame, _qPelInv, side, _hip);
      cur = { flex: _hip.flex, abd: _hip.abd, rot: _hip.rot };
    }

    const eRot2 = target.rot - cur.rot;
    if (Math.abs(eRot2) >= tol) {
      // Turn the knee plane about the hip-ankle chord: that spins the femur about its own axis.
      const c = [ankle[0] - hipPos[0], ankle[1] - hipPos[1], ankle[2] - hipPos[2]];
      const cl = Math.hypot(c[0], c[1], c[2]) || 1;
      const axis = [c[0] / cl, c[1] / cl, c[2] / cl];
      const kv = [res.kneePos[0] - hipPos[0], res.kneePos[1] - hipPos[1], res.kneePos[2] - hipPos[2]];
      const turned = rotateAroundAxis(kv, axis, -side * eRot2);
      kneeTarget = [hipPos[0] + turned[0], hipPos[1] + turned[1], hipPos[2] + turned[2]];
      res = solve({ anklePos: ankle, kneeTarget, kneeTurn });
      hipAngles(res.femurFrame, ctx.thighRestFrame, _qPelInv, side, _hip);
      cur = { flex: _hip.flex, abd: _hip.abd, rot: _hip.rot };
    }
  }

  // The iteration is a fixed-point scheme and can stall on extreme poses (a leg flung well past
  // its range couples rotation and swing strongly). If it has not landed, build the leg from the
  // limited angles directly: the foot gives up its target, the joint never leaves its range.
  const residual = Math.max(Math.abs(target.flex - cur.flex), Math.abs(target.abd - cur.abd), Math.abs(target.rot - cur.rot));
  if (residual > 1.0 * DEG) {
    const built = legFromHipAngles({
      hipPos, qPelvis: ctx.qPelvis, thighRestFrame: ctx.thighRestFrame, side,
      flex: target.flex, abd: target.abd, rot: target.rot,
      kneeFlex: Math.min(res.kneeFlex, lim.knee.flex * DEG), upperLen, lowerLen,
    });
    res = { ...res, ...built };
    ankle = built.anklePos;
    cur = { flex: target.flex, abd: target.abd, rot: target.rot };
  }

  // Foot: yaw is bounded against the knee plane, pitch against the shank.
  const tv = res.tibiaFrame.v;
  const tu = res.tibiaFrame.u;
  const kneeYaw = Math.atan2(tv[0], tv[2]);
  const yaw = kneeYaw + softTurn(footYaw - kneeYaw, lim.ankle.torsion * DEG, lim.ankle.torsion * DEG);
  // Shank lean in the foot's heading: positive when the knee is ahead of the ankle.
  const lean = Math.atan2(-(tu[0] * Math.sin(yaw) + tu[2] * Math.cos(yaw)), -tu[1]);
  const pitch = lean + softRange(footPitch - lean, lim.ankle.dorsi * DEG, lim.ankle.plantar * DEG);

  res.footYaw = yaw;
  res.footPitch = pitch;
  res.anklePos = ankle;
  res.hip = { flex: cur.flex, abd: cur.abd, rot: cur.rot };
  return res;
}

// ---------------------------------------------------------------------------------------------
// Arms against the body
// ---------------------------------------------------------------------------------------------
//
// The joint ranges above say nothing about the arm meeting the trunk: a salsa cross-body lead
// folds a forearm through the belly because every joint on the way there is inside its range.
// The body is approximated by stacked elliptical slices from the crotch to the base of the neck
// (each hung on its own spine bone, so the volume bends and twists with the back) and a tapered
// capsule per thigh. Sizes scale with the shoulder width and thigh length, calibrated to the
// character meshes and kept a little inside the real outline, so only an arm that is really in the
// body is touched and an arm hanging at the side, or swinging past the hip in a walk, never is.

const _bAB = new THREE.Vector3();
const _bAP = new THREE.Vector3();
const _bLat = new THREE.Vector3();
const _bQ = new THREE.Quaternion();
const _bQi = new THREE.Quaternion();
const _bBest = new THREE.Vector3();

// Where the push-out starts from, as a fraction of the slice's depth behind its centre: a point
// near the middle of the body leaves through the front, where an arm crossing the belly came from.
const FRONT_BIAS = 0.4;

/**
 * Body volume hung on the live skeleton. `nodes` are the bones (THREE.Object3D):
 * { pelvis, spine, spine1, spine2, neck, thighs: [[hip, knee], ...] }. Call `refresh` once per
 * pose, after the torso and legs are placed, then query `depth`.
 */
export function createBodyVolume({ pelvis, spine, spine1, spine2, neck, thighs, shoulderX, hipX, thighLen }) {
  const S = shoulderX;
  const H = hipX;
  // Slices are given as half width, front and back reach (all relative to the bone and in shoulder
  // half-widths): the spine bones run close to the back, so the front reaches about 0.9 S ahead
  // of them and the back only 0.2-0.5 S behind. Measured on both bodies and kept ~10% inside.
  // The hips flare well past the waist, so the lower slices take their width from the hip-joint
  // spacing `H` (half) instead: pass `wide` as a multiple of it.
  const slice = (node, a, front, back, drop = 0, up = 0, wide = 0) => ({
    node, a: wide ? wide * H : a * S, b: ((front - back) / 2) * S, c: ((front + back) / 2) * S, drop: drop * S, up,
    pos: new THREE.Vector3(), quat: new THREE.Quaternion(),
  });
  const slices = [
    slice(pelvis, 0, 0.50, -0.35, 0.40, 0, 1.25), // crotch
    slice(pelvis, 0, 0.45, -0.60, 0, 0, 1.35),
    slice(spine, 0, 0.85, -0.55, 0, 0, 1.2),
    slice(spine1, 0.75, 0.85, -0.20), // waist
    slice(spine2, 0.72, 0.88, -0.50), // chest
    slice(spine2, 0.55, 0.60, -0.45, 0, 0.6), // base of the neck: 0.6 of the way to the neck bone
  ];
  // Thigh radius (fraction of thigh length) at 0, 1/4, 1/2, 3/4 and the knee: the bulge sits just
  // below the hip.
  const thighProfile = [0.14, 0.164, 0.115, 0.084, 0.06];
  const caps = thighs.map(([hip, knee]) => ({
    hip, knee, r: thighProfile.map((f) => f * thighLen),
    a: new THREE.Vector3(), b: new THREE.Vector3(),
  }));
  const _w = new THREE.Vector3();
  const _nw = new THREE.Vector3();

  return {
    slices,
    caps,
    /** Read the current bone poses into the frame `invMat` / `invQuat` map to (the retargeter's parent). */
    refresh(invMat, invQuat) {
      for (const sl of slices) {
        sl.node.getWorldPosition(sl.pos);
        sl.node.getWorldQuaternion(sl.quat);
        if (sl.drop) sl.pos.add(_w.set(0, -sl.drop, 0).applyQuaternion(sl.quat));
        if (sl.up) {
          neck.getWorldPosition(_nw);
          sl.pos.lerp(_nw, sl.up);
        }
        sl.pos.applyMatrix4(invMat);
        sl.quat.premultiply(invQuat);
      }
      for (const cap of caps) {
        cap.hip.getWorldPosition(cap.a).applyMatrix4(invMat);
        cap.knee.getWorldPosition(cap.b).applyMatrix4(invMat);
      }
    },
    /**
     * How far `p` is inside the body (metres, 0 when outside) and the way out, written to `normal`.
     * `clearance` shrinks the body so a point on the skin does not count.
     */
    depth(p, normal, clearance = JOINT_LIMITS.body.clearance, thighClearance = JOINT_LIMITS.body.thighClearance) {
      let best = 0;
      for (let k = 0; k + 1 < slices.length; k++) {
        const A = slices[k];
        const B = slices[k + 1];
        _bAB.subVectors(B.pos, A.pos);
        const len2 = _bAB.lengthSq();
        if (len2 < 1e-12) continue;
        _bAP.subVectors(p, A.pos);
        const t = _bAP.dot(_bAB) / len2;
        if (t < 0 || t > 1) continue;
        _bLat.copy(_bAP).addScaledVector(_bAB, -t);
        _bQ.copy(A.quat).slerp(B.quat, t);
        _bLat.applyQuaternion(_bQi.copy(_bQ).invert()); // into the slice frame
        const a = A.a + (B.a - A.a) * t - clearance;
        const b = A.b + (B.b - A.b) * t - clearance;
        const c = A.c + (B.c - A.c) * t;
        if (a <= 0 || b <= 0) continue;
        const x = _bLat.x;
        const z = _bLat.z - c;
        if ((x / a) ** 2 + (z / b) ** 2 >= 1) continue;
        // Leave from a centre pulled towards the back so the way out is the front.
        const zc = -FRONT_BIAS * b;
        const dx = x;
        const dz = z - zc;
        const dl = Math.hypot(dx, dz);
        const ux = dl > 1e-6 ? dx / dl : 0;
        const uz = dl > 1e-6 ? dz / dl : 1;
        const qa = (ux / a) ** 2 + (uz / b) ** 2;
        const qb = (-2 * FRONT_BIAS * uz) / b;
        const qc = FRONT_BIAS * FRONT_BIAS - 1;
        const u = (-qb + Math.sqrt(qb * qb - 4 * qa * qc)) / (2 * qa);
        const push = u - dl;
        if (push > best) {
          best = push;
          _bBest.set(ux, 0, uz).applyQuaternion(_bQ);
        }
      }
      for (const cap of caps) {
        _bAB.subVectors(cap.b, cap.a);
        const len2 = _bAB.lengthSq();
        if (len2 < 1e-12) continue;
        _bAP.subVectors(p, cap.a);
        const t = Math.min(1, Math.max(0, _bAP.dot(_bAB) / len2));
        _bLat.copy(_bAP).addScaledVector(_bAB, -t);
        const d = _bLat.length();
        const rf = t * (cap.r.length - 1);
        const ri = Math.min(cap.r.length - 2, Math.floor(rf));
        const r = cap.r[ri] + (cap.r[ri + 1] - cap.r[ri]) * (rf - ri) - thighClearance;
        if (d < r && r - d > best) {
          best = r - d;
          if (d > 1e-6) _bBest.copy(_bLat).divideScalar(d);
          else _bBest.set(cap.a.x >= 0 ? 1 : -1, 0, 0);
        }
      }
      if (best > 0) normal.copy(_bBest);
      return best;
    },
  };
}

const _sp = [];
const _sRot = new THREE.Quaternion();
const _sV0 = new THREE.Vector3();
const _sV1 = new THREE.Vector3();
const _sN = new THREE.Vector3();
const _sBest = new THREE.Vector3();

/**
 * Swing a whole arm about its shoulder until none of `points` (elbow, forearm, wrist and hand, in
 * the body volume's frame) is inside the body. The swing is the smallest rotation that moves the
 * deepest point to the surface, repeated for whichever point is deepest next, so an arm that is
 * clear is not touched at all and one that barely dips in moves by about as much as it dipped.
 * Writes the rotation to `out` (premultiply it onto the upper arm and forearm) and returns its
 * angle in radians (0 when nothing was in the body).
 */
export function swingArmClear(body, shoulder, points, out, lim = JOINT_LIMITS.body) {
  out.identity();
  while (_sp.length < points.length) _sp.push(new THREE.Vector3());
  for (let i = 0; i < points.length; i++) _sp[i].copy(points[i]);
  const n = points.length;
  for (let it = 0; it < 6; it++) {
    let worst = 0;
    let wi = -1;
    for (let i = 0; i < n; i++) {
      const d = body.depth(_sp[i], _sN, lim.clearance, lim.thighClearance);
      if (d > worst) {
        worst = d;
        wi = i;
        _sBest.copy(_sN);
      }
    }
    if (wi < 0 || worst < 0.002) break;
    _sV0.subVectors(_sp[wi], shoulder);
    const r = _sV0.length();
    if (r < 0.05) break;
    _sV1.copy(_sp[wi]).addScaledVector(_sBest, worst * 1.1).sub(shoulder);
    _sRot.setFromUnitVectors(_sV0.divideScalar(r), _sV1.normalize());
    for (let i = 0; i < n; i++) _sp[i].sub(shoulder).applyQuaternion(_sRot).add(shoulder);
    out.premultiply(_sRot);
  }
  if (out.w < 0) out.set(-out.x, -out.y, -out.z, -out.w);
  const angle = 2 * Math.acos(Math.min(1, out.w));
  if (angle < 1e-5) {
    out.identity();
    return 0;
  }
  // Never swing further than the limit, and ease into it.
  const cap = lim.maxSwing * DEG;
  const eased = softMagnitude(angle, cap);
  if (eased < angle) {
    _sRot.copy(out);
    out.identity().slerp(_sRot, eased / angle);
  }
  return Math.min(angle, eased);
}
