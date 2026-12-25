// What walking and running people do, as numbers: how each joint bends over a stride for a person of this sex, age, build and speed,
// and how far people differ. The generated gaits (gait.js) aim for the middle of these bands and gaitCheck.mjs measures any gait against them.
//
// Walking hip, knee and ankle: Moissenet, Leboeuf & Armand 2019 (Scientific Reports 9:9510, CC BY 4.0), 54 adults of 19-67 years,
// BMI 17-31, at five speeds: angle and moment of the turning points as linear functions of speed, age, sex and BMI, with the error left over.
// Walking cadence: Mikos et al. 2018 (PLoS ONE 13(6):e0199215, CC BY 4.0), 87 adults of 21-83 years.
// Running hip, knee and ankle, cadence and duty factor: Novacheck 1998 (Gait & Posture 7:77-95), Munro, Miller & Fuglevand 1987,
// Mercer et al. 2002, and Fukuchi, Fukuchi & Duarte 2017 (PeerJ 5:e3298, CC BY 4.0, 28-42 adults at 2.5-4.5 m/s).
// Pelvis, trunk, head, arms, sideways hip, personal manner and turning lean/lead: learned from the CMU motion capture set
// (tools/human-body/gait), free for any use.
//
// Speed is v / sqrt(g * leg), the leg from the front of the pelvis to the ankle. Phase 0 is the foot strike of the leg in question.

import * as THREE from 'three';
import { BONE } from './vendor/bases.js';
import { clamp } from './vendor/geometry.js';

export const G = 9.81;
const DEG = Math.PI / 180;
// [percent of the stride: 1, speed, age, man, BMI], [degrees: the same], error of the degrees
const KEYS = {
  hip: [[[1], [9.1713, 20.4474, -0.0393, -4.8, 0.4698], 5.48], [[37.0166, -10.9165, 0, -0.2067], [-5.7088, 7.0238, -0.0345, -4.7659, 0.3042], 5.75], [[58.4489, -14.7747, 0, 0.7288, 0.0829], [-11.947, -17.096, -0.0655, -6.4275, 0.4643], 5.56],
    [[73.4992, -21.823, 0, -0.4234], [2.7327, -29.6207, -0.0383, -5.9665, 0.35], 5.93], [[90.0414, -3.1646, 0, 1.0861], [17.7667, 13.8347, -0.0619, -5.4664, 0.2803], 5.1]],
  knee: [[[1], [-4.8743, 1.4053, 0.0702, -1.3015], 4.22], [[12.0826, 6.6111, -0.0234], [-8.6072, 31.3556, 0.1093, 0, 0.1168], 4.96], [[34.9333, 4.5361, 0.0395, 1.2407], [-3.1995, -2.5919, 0.0183, -1.2237, 0.1868], 4.13],
    [[56.0112, -16.3459, 0, -0.3331], [5.0083, -5.4871, 0, -2.3842, 0.1132], 3.91], [[73.4992, -21.823, 0, -0.4234], [35.5374, -12.2774, 0.0301, -2.5634, 0.198], 5.87],
    [[77.0733, -7.4887, 0, -0.5444], [41.6388, 21.6639, 0, -1.7741, 0.1663], 4.99], [[94.2815, -5.5495, 0, -0.0796], [3.4933, 16.9053, 0, 0, -0.1651], 5.98]],
  ankle: [[[1], [-1.2223, 0, 0, 1.0414], 2.96], [[7.2097], [-4.6017, 4.0205, 0, 0.7755, -0.0965], 2.92], [[37.0166, -10.9165, 0, -0.2067], [7.0096, 1.0447, -0.0086, 0, 0.0789], 2.54],
    [[51.8442, -14.371, 0.058], [13.448, -2.3965, 0.0298, -0.4831, 0.0765], 2.91], [[72.0845, -15.6556, 0.0197, -0.2129], [-9.3038, -15.558, 0, 1.428], 6.31], [[84.7634, 0, 0.016, 0.7208, -0.0472], [7.4315, -2.8563, -0.033], 2.91]],
};
/**
 * The clinic measures the hip from a plane through the pelvic bones; ours starts from the standing pelvis. What lies between the two is
 * not published. It is set here so that people who keep their balance (gait.js) land their feet as far ahead of the hips as in the recordings.
 */
export const PELVIC_PLANE = { female: 2, male: -3 };
const FOOT_OFF = [73.4992, -21.823, 0, -0.4234];
const equation = (c, x) => c.reduce((s, k, i) => s + k * x[i], 0);
const wrap = (x) => x - Math.floor(x);

/** Length from the front of the pelvis to the ankle, from the length hip joint to ankle. */
export const clinicLeg = (leg) => leg / 0.9;
export const relativeSpeed = (speed, leg) => speed / Math.sqrt(G * clinicLeg(leg));
/** Speed (m/s) near Froude number Fr = v^2 / (g * L) ~ 0.48 where people switch from walking to running. */
export const walkRunTransition = (leg, person = { age: 30, bmi: 23 }) =>
  0.69 * Math.sqrt(G * clinicLeg(leg)) * (1 - 0.0025 * Math.max(0, (person.age ?? 30) - 50)) * (1 - 0.004 * Math.max(0, (person.bmi ?? 23) - 27));
/** Steps per minute people choose when walking at this speed (m/s) and height (m). Below 0.83 m/s, where nobody was measured, a power law goes on. */
export function cadence(speed, height) {
  const at = (v) => 159.2 + 39.833 * v - 56.7 * height;
  return speed >= 0.83 ? at(speed) : at(0.83) * (speed / 0.83) ** 0.52;
}
/** Steps per minute runners choose at this speed (m/s) and effective stature (m). */
export function runCadence(speed, height) {
  return (128 + 12.2 * clamp(speed, 1.6, 5.4)) * Math.sqrt(1.72 / clamp(height, 1.35, 2.15));
}
const facts = ({ sex, age, bmi }, s) => [1, clamp(s, 0.08, 0.72), clamp(age, 19, 80), sex === 'male' ? 1 : 0, clamp(bmi, 17, 38)];
/** Share of the walking stride that a foot is on the ground (> 0.5: double support). */
export const stanceShare = (person, s) => clamp((equation(FOOT_OFF, facts(person, s)) - 1) / 100, 0.56, 0.74);
/** Share of the running stride that a foot is on the ground (< 0.5: two aerial flight intervals per stride). */
export const runStanceShare = ({ age = 30, bmi = 23 }, s) =>
  clamp(0.35 * (clamp(s, 0.52, 1.8) / 0.98) ** -0.5 + 0.0014 * (clamp(bmi, 17, 42) - 23) + 0.0004 * Math.max(0, clamp(age, 19, 85) - 40), 0.24, 0.43);

/** Periodic curve through points [phase, value] without overshoot (monotone cubic), at `n` phases. */
export function throughPoints(points, n) {
  const p = points.map(([t, y]) => [wrap(t), y]).sort((a, b) => a[0] - b[0]), m = p.length, out = new Float64Array(n);
  const h = p.map((q, i) => (i + 1 < m ? p[i + 1][0] - q[0] : p[0][0] + 1 - q[0])), d = p.map((q, i) => (p[(i + 1) % m][1] - q[1]) / h[i]);
  const slope = p.map((_, i) => { const a = d[(i + m - 1) % m], b = d[i], ha = h[(i + m - 1) % m], hb = h[i]; return a * b <= 0 ? 0 : (3 * (ha + hb)) / ((2 * hb + ha) / a + (hb + 2 * ha) / b); });
  for (let k = 0; k < n; k++) {
    let t = k / n; if (t < p[0][0]) t += 1;
    let i = m - 1; while (i > 0 && p[i][0] > t) i--;
    const u = (t - p[i][0]) / h[i], a = p[i][1], b = p[(i + 1) % m][1], u2 = u * u, u3 = u2 * u;
    out[k] = a * (2 * u3 - 3 * u2 + 1) + b * (3 * u2 - 2 * u3) + h[i] * (slope[i] * (u3 - 2 * u2 + u) + slope[(i + 1) % m] * (u3 - u2));
  }
  return out;
}
/** Fourier row [mean, cos, sin, cos 2, sin 2, ...] at a phase. */
export function wave(row, phase) {
  let y = row[0];
  for (let h = 1; h * 2 < row.length; h++) y += row[2 * h - 1] * Math.cos(2 * Math.PI * h * phase) + row[2 * h] * Math.sin(2 * Math.PI * h * phase);
  return y;
}
/** Learned rotation vector [x, y, z] of a joint of the right side at relative speed `s` (works for walking and running sub-models). */
export function learned(model, joint, s, phase, out = [0, 0, 0]) {
  const j = model.joints[joint], [lo, hi] = model.speed0 > 0.7 ? [0.55, 1.7] : [0.12, 0.72], ds = clamp(s, lo, hi) - model.speed0;
  for (let c = 0; c < 3; c++) out[c] = wave(j.mean[c], phase) + ds * wave(j.speed[c], phase);
  return out;
}

/** Bending of hip, knee and ankle of this walking person at relative speed `s`, in degrees at `n` phases, and how far people are from it. */
export function legBending(person, s, n = 64) {
  const x = facts(person, s), out = {};
  for (const [joint, keys] of Object.entries(KEYS)) {
    const when = (k) => (equation(k[0], x) - 1) / 100;
    out[joint] = { mean: throughPoints(keys.map((k) => [when(k), equation(k[1], x)]), n), sd: throughPoints(keys.map((k) => [when(k), k[2]]), n) };
  }
  for (let i = 0; i < n; i++) out.hip.mean[i] -= PELVIC_PLANE[person.sex];
  return out;
}

/** Bending of hip, knee and ankle of this running person at relative speed `s`, in degrees at `n` phases, and how far runners differ. */
export function runLegBending(person, s, n = 64) {
  const down = runStanceShare(person, s), air = 1 - down, ds = clamp(s, 0.55, 1.75) - 1;
  const old = Math.max(0, clamp(person.age, 19, 85) - 40), heavy = Math.max(0, clamp(person.bmi, 17, 42) - 24), man = person.sex === 'male' ? 1 : 0;
  const spec = {
    hip: [
      [0, 31 + 8.5 * ds + 0.22 * heavy - 2.2 * man, 6.2],
      [0.32 * down, 24 + 5.5 * ds + 0.2 * heavy - 2 * man, 5.8],
      [down + 0.04 * air, -13.5 - 8.5 * ds + 0.07 * old - 2 * man, 6],
      [down + 0.66 * air, 40.5 + 14.5 * ds - 0.1 * old + 0.2 * heavy - 2.2 * man, 6.5],
      [down + 0.9 * air, 34 + 10 * ds + 0.22 * heavy - 2.2 * man, 6.2],
    ],
    knee: [
      [0, 16.5 + 2.5 * ds + 0.06 * old, 5.8],
      [0.42 * down, 41.5 + 3.5 * ds - 0.15 * heavy + 0.04 * old, 5.8],
      [down, 17 - 2 * ds + 0.05 * old, 5.8],
      [down + 0.44 * air, 90 + 25 * ds - 0.18 * old - 0.45 * heavy, 7.8],
      [down + 0.88 * air, 15 + 2 * ds + 0.06 * old, 6.2],
    ],
    ankle: [
      [0, 7 - 4 * Math.max(0, ds), 5.2],
      [0.46 * down, 21.5 + 2 * ds, 4.8],
      [down + 0.05 * air, -22.5 - 5 * ds + 0.06 * old, 6.5],
      [down + 0.52 * air, 6, 5.2],
      [down + 0.88 * air, 9 - 3 * Math.max(0, ds), 5.2],
    ],
  };
  const out = {};
  for (const [joint, keys] of Object.entries(spec)) {
    out[joint] = { mean: throughPoints(keys.map(([p, y]) => [p, y]), n), sd: throughPoints(keys.map(([p, , e]) => [p, e]), n) };
  }
  for (let i = 0; i < n; i++) out.hip.mean[i] -= PELVIC_PLANE[person.sex];
  return out;
}

export const ANGLES = ['hip bend', 'knee bend', 'ankle bend', 'hip out', 'pelvis tilt', 'pelvis drop', 'pelvis turn', 'trunk lean', 'trunk side', 'trunk turn', 'arm swing', 'arm out', 'elbow bend'];
/** Mean and spread of `ANGLES` for this person, in degrees, at `n` phases of the right leg. `leg`: hip joint to ankle, metres. */
export function gaitBand(model, person, leg, speed, n = 64, { run = false } = {}) {
  const sub = run && model.run ? model.run : model, s = relativeSpeed(speed, leg), legs = run ? runLegBending(person, s, n) : legBending(person, s, n), v = [0, 0, 0];
  const list = [['hip', 2, -1], ['pelvis', 0, 1], ['pelvis', 2, 1], ['pelvis', 1, 1], ['spine', 0, 1], ['spine', 2, 1], ['spine', 1, 1], ['arm', 0, -1], ['arm', 2, -1], ['elbow', 0, -1]];
  const band = [legs.hip, legs.knee, legs.ankle];
  for (const [joint, axis, sign] of list) {
    const mean = new Float64Array(n), sd = new Float64Array(n), S = sub.joints[joint].sd[axis];
    for (let i = 0; i < n; i++) {
      mean[i] = (sign * learned(sub, joint, s, i / n, v)[axis]) / DEG;
      const f = (i / n) * S.length, k = Math.floor(f); sd[i] = (S[k] + (S[(k + 1) % S.length] - S[k]) * (f - k)) / DEG;
    }
    band.push({ mean, sd });
  }
  return band;
}

const DOWN = new THREE.Vector3(0, -1, 0), _q = new THREE.Quaternion(), _p = new THREE.Quaternion(), _r = new THREE.Quaternion();
/** Rotation from the rest direction of each limb bone to straight down, the pose all angles count from. */
export function hanging(joints) {
  const at = (n) => new THREE.Vector3(...joints[BONE[`Bip01_${n}`]]), out = {};
  for (const s of ['L', 'R']) for (const [a, b] of [['Thigh', 'Calf'], ['Calf', 'Foot'], ['UpperArm', 'Forearm'], ['Forearm', 'Hand']]) out[`${s}_${a}`] = new THREE.Quaternion().setFromUnitVectors(at(`${s}_${b}`).sub(at(`${s}_${a}`)).normalize(), DOWN);
  return out;
}
export function rotationVector(q, out = [0, 0, 0]) {
  const s = q.w < 0 ? -1 : 1, l = Math.hypot(q.x, q.y, q.z), k = l < 1e-9 ? 2 : (2 * Math.atan2(l, q.w * s)) / l;
  out[0] = q.x * s * k; out[1] = q.y * s * k; out[2] = q.z * s * k;
  return out;
}
/** `ANGLES` of a posed character for the leg and arm on `side` ('L' or 'R'), degrees. `parent`: the frame that faces the walking direction. */
export function readAngles(character, parent, hang, side) {
  const m = side === 'L' ? -1 : 1, up = parent.getWorldQuaternion(new THREE.Quaternion()).invert();
  const world = (name, out) => { character.bones[BONE[`Bip01_${name}`]].getWorldQuaternion(out).premultiply(up); const h = hang[name]; return h ? out.multiply(_r.copy(h).invert()) : out; };
  const between = (a, b) => { world(a, _p).invert(); return rotationVector(_p.multiply(world(b, _q))).map((x) => x / DEG); };
  const pelvis = rotationVector(world('Pelvis', _q)).map((x) => x / DEG), trunk = between('Pelvis', 'Spine2'), hip = between('Pelvis', `${side}_Thigh`), knee = between(`${side}_Thigh`, `${side}_Calf`), ankle = between(`${side}_Calf`, `${side}_Foot`), arm = between('Spine2', `${side}_UpperArm`), elbow = between(`${side}_UpperArm`, `${side}_Forearm`);
  return [-hip[0], knee[0], -ankle[0], -hip[2] * m, pelvis[0], pelvis[2] * m, pelvis[1] * m, trunk[0], trunk[2] * m, trunk[1] * m, -arm[0], -arm[2] * m, -elbow[0]];
}
