// Articulated 17-segment ragdoll, multi-collider vehicle impact engine, and tissue failure solver.
//
// Reads a generated person's segment weights/inertias (`src/bodyMass.js`), age/BMI-adjusted joint
// limits (`src/limits.js`), subsurface tissue depths (`src/damage.js`), and maximum surviving forces
// for skin, tendons, muscles, and bones (`src/tissueStrength.js`).
//
// Supports:
//   - Floor falls & tripping (`simulateFall`, `createRagdoll`) — exact backward-compatible behavior
//   - Moving 3D vehicles (`createVehicleCollider`: sedan, suv, compact, truck/van) and primitive
//     colliders (`createBoxCollider`, `createCapsuleCollider`, `createSphereCollider`)
//   - Dynamic breaking during impact: fractured bones lose bracing and yield at adjacent stops,
//     ruptured tendons widen joint limits and drop active torque, torn/crushed muscles lose strength
//   - Live game stepping (`createImpactWorld`) with `step(dt)`, `applyImpulse(...)`, `poseActor(...)`
//   - Crash-test telemetry (`headPeakG`, `hic15`, per-bone/tendon/muscle/skin peak forces in N)
import * as THREE from 'three';
import { weighBody } from './bodyMass.js';
import { computeInnerCavityMask, querySubsurfaceAt } from './damage.js';
import { personLimits } from './limits.js';
import { classifyRestPointTissues, measureTissueStrengths } from './tissueStrength.js';
import { BONE } from './vendor/bases.js';
import { computeNormals } from './vendor/geometry.js';

const DEG = Math.PI / 180, G = 9.81;
const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
const ease = (a, b, x) => { const u = clamp((x - a) / (b - a), 0, 1); return u * u * (3 - 2 * u); };

/** [segment, the one it hangs from, other bones that go along with it] */
const SEGMENTS = [
  ['Pelvis', null], ['Spine', 'Pelvis'], ['Spine1', 'Spine'], ['Spine2', 'Spine1', 'L_Clavicle', 'R_Clavicle'], ['Neck', 'Spine2'], ['Head', 'Neck'],
  ...['L', 'R'].flatMap((s) => [
    [`${s}_UpperArm`, 'Spine2'], [`${s}_Forearm`, `${s}_UpperArm`], [`${s}_Hand`, `${s}_Forearm`],
    [`${s}_Thigh`, 'Pelvis'], [`${s}_Calf`, `${s}_Thigh`], [`${s}_Foot`, `${s}_Calf`, `${s}_Toe0`],
  ]),
];
const INDEX = Object.fromEntries(SEGMENTS.map(([n], i) => [n, i]));
const kind = (name) => name.replace(/^[LR]_/, '');

// How stiffly tissue resists being squeezed (Pa), and how much of the blow it swallows (s/m). The floor of a running track gives a little too.
const TISSUE = 7e4, SWALLOW = 2.6, TRACK = 0.004, FULL = 0.9;
/** Flesh is no spring: it never leaves the floor faster than this (m/s). */
const REBOUND = 0.25;
/** How many times stiffer the last bit is, when the tissue is squeezed flat. */
const BONE_ = 8;
const GRIP = { skin: 0.5, cloth: 0.36, shoe: 0.75 };
/** Muscle that gives way before the bone is felt, on top of skin and fat (m). */
const MUSCLE = 0.009;
/** A nose bends before it breaks: how far cartilage gives (m). */
const CARTILAGE = 0.013;

/** Resistance of a joint to being moved while its muscles are at ease (N m s/rad), and the strength of the reflex (N m/rad, at most N m). */
const EASE = { Spine: [2.6, 60, 45], Spine1: [2.4, 60, 45], Spine2: [2.2, 60, 45], Neck: [0.35, 9, 6], Head: [0.3, 9, 6], UpperArm: [0.55, 26, 20], Forearm: [0.22, 14, 10], Hand: [0.05, 2.5, 2], Thigh: [1.5, 70, 60], Calf: [0.35, 40, 35], Foot: [0.12, 12, 10] };

/**
 * Limits of a joint in degrees: [flexion from, to], [sideways from, to], [twist from, to]. Flexion turns about x, square to the limb;
 * sideways is square to both; twist is about the limb. Rest pose: arms at 45 degrees, legs straight.
 */
function rangeOf(name, L) {
  const m = name[0] === 'R' && name[1] === '_' ? -1 : 1, side = (a, b) => (m > 0 ? [a, b] : [-b, -a]), part = (r, k) => [[-r.ext * k, r.flex * k], [-r.lat * k, r.lat * k], [-r.twist * k, r.twist * k]];
  switch (kind(name)) {
    case 'Spine': case 'Spine1': case 'Spine2': return part(L.spine, 1 / 3);
    case 'Neck': return part(L.neck, 1);
    case 'Head': return part(L.head, 1);
    case 'UpperArm': return [[-140, L.shoulder.extension], side(-75, 95), side(-0.6 * L.shoulder.twist, 0.6 * L.shoulder.twist)];
    case 'Forearm': return [[-L.elbow.flex, 0], [-L.elbow.carry, L.elbow.carry], [-0.6 * L.elbow.twist, 0.6 * L.elbow.twist]];
    case 'Hand': return [[-25, 25], side(-L.wrist.flex, L.wrist.ext), [-12, 12]];
    case 'Thigh': return [[-L.hip.flex, L.hip.ext], side(-L.hip.add, L.hip.abd), side(-L.hip.extRot, L.hip.intRot)];
    case 'Calf': return [[0, L.knee.flex], [-4, 4], [-10, 10]];
    case 'Foot': return [[-L.ankle.dorsi, L.ankle.plantar], [-20, 20], [-15, 15]];
    default: return null;
  }
}

/** Tissue shares a blow with what lies around it: depth and hardness of every point, averaged with its neighbours. */
export function evened(points, reach = 0.013) {
  return points.map((p) => { let n = 0, soft = 0, bony = 0; for (const q of points) if (q.seg === p.seg && q.cover === p.cover && Math.abs(q.at[0] - p.at[0]) < reach && Math.abs(q.at[1] - p.at[1]) < reach && Math.abs(q.at[2] - p.at[2]) < reach) { n++; soft += q.soft; bony += q.bony; } return { ...p, soft: soft / n, bony: bony / n }; });
}

/**
 * Weights, joints, skin, subsurface tissue depths, and surviving tissue forces of a person in the
 * rest pose (m, kg, N). Needs the `people` they were made from for tissue depth.
 */
export function measureBody(people, character, strengthOptions = {}) {
  const garmentKey = (character.garments ?? []).map((g) => g.uuid).join(',');
  let cache = character._measuredBodyCache;
  if (!cache || cache.garmentKey !== garmentKey) {
    const J = character.host.joints, limits = personLimits(character.person), parts = new Map(weighBody(character).parts.map((p) => [p.bone, p]));
    const segments = SEGMENTS.map(([name, parent, ...also]) => {
      const own = [name, ...also].map((n) => parts.get(BONE[`Bip01_${n}`])).filter(Boolean), mass = own.reduce((s, p) => s + p.mass, 0), com = [0, 0, 0], I = new Array(9).fill(0);
      for (const p of own) for (let c = 0; c < 3; c++) com[c] += (p.mass * p.centre[c]) / mass;
      for (const p of own) for (const [x, y, z, m] of p.points) { const d = [x - com[0], y - com[1], z - com[2]], r2 = d[0] ** 2 + d[1] ** 2 + d[2] ** 2; for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) I[r * 3 + c] += m * ((r === c ? r2 : 0) - d[r] * d[c]); }
      for (let c = 0; c < 3; c++) I[c * 4] += 4e-4; // hands and feet are light: keeps their spin calm
      const joint = [...J[BONE[`Bip01_${name}`]]], end = { UpperArm: 'Forearm', Forearm: 'Hand', Thigh: 'Calf', Calf: 'Foot' }[kind(name)], tip = end ? J[BONE[`Bip01_${name[0]}_${end}`]] : com;
      const axis = tip.map((x, c) => x - joint[c]), l = Math.hypot(...axis);
      return { name, parent: parent === null ? -1 : INDEX[parent], mass, com, I, joint, tip: [...tip], axis: /Spine|Neck|Head/.test(name) ? [0, 1, 0] : axis.map((x) => x / l), range: rangeOf(name, limits) };
    });

    // skin: one point for every little patch, small ones where the body is finely shaped
    const P = character.damageBasePositions ?? character.rest.positions, { faces, paint, rig } = people, N = character.damageBaseNormals ?? character.rest.normals ?? computeNormals(P, faces), hidden = computeInnerCavityMask(P, faces, paint, rig), V = P.length / 3;
    const segmentOf = new Int8Array(64).fill(-1); SEGMENTS.forEach(([name, , ...also], i) => { for (const n of [name, ...also]) segmentOf[BONE[`Bip01_${n}`]] = i; });
    const share = new Float64Array(V); for (let t = 0; t < faces.length; t += 3) { const [a, b, c] = [faces[t] * 3, faces[t + 1] * 3, faces[t + 2] * 3], u = [0, 1, 2].map((k) => P[b + k] - P[a + k]), v = [0, 1, 2].map((k) => P[c + k] - P[a + k]), s = Math.hypot(u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]) / 6; for (const k of [a, b, c]) share[k / 3] += s; }
    const cover = new Map(), CELL = 0.016, cellOf = (x, y, z) => `${Math.floor(x / CELL)},${Math.floor(y / CELL)},${Math.floor(z / CELL)}`;
    const shoes = character.garments?.find((g) => g.name === 'shoes');
    for (const g of character.garments ?? []) { const a = g.geometry.getAttribute('position'); for (let i = 0; i < a.count; i++) { const k = cellOf(a.getX(i), a.getY(i), a.getZ(i)); if (!cover.has(k)) cover.set(k, []); cover.get(k).push([a.getX(i), a.getY(i), a.getZ(i)]); } }
    const clothed = (x, y, z) => { for (let i = -1; i < 2; i++) for (let j = -1; j < 2; j++) for (let k = -1; k < 2; k++) for (const q of cover.get(cellOf(x + i * CELL, y + j * CELL, z + k * CELL)) ?? []) if ((q[0] - x) ** 2 + (q[1] - y) ** 2 + (q[2] - z) ** 2 < CELL * CELL) return true; return false; };
    const patches = new Map(), rawPoints = [], headZ = segments[INDEX.Head].com[2];
    for (let v = 0; v < V; v++) {
      if (paint[v * 3 + 2] > 0 || hidden[v] > 0.5) continue;
      let most = 0, bone = -1; for (let k = 0; k < 4; k++) if (rig.coarseWeight[v * 4 + k] > most) { most = rig.coarseWeight[v * 4 + k]; bone = rig.coarseIndex[v * 4 + k]; }
      const seg = segmentOf[bone], [x, y, z] = [P[v * 3], P[v * 3 + 1], P[v * 3 + 2]], what = kind(SEGMENTS[seg]?.[0] ?? ''); if (seg < 0 || (what === 'Foot' && shoes)) continue;
      const cell = what === 'Head' && z > headZ ? 0.009 : what === 'Hand' ? 0.014 : 0.026, key = `${seg}|${Math.round(x / cell)},${Math.round(y / cell)},${Math.round(z / cell)}`;
      if (!patches.has(key)) patches.set(key, { seg, area: 0, all: [] }); const p = patches.get(key); p.area += share[v]; p.all.push(v);
    }
    const depths = new Map(), depthAt = (at, seg, cell) => { const k = `${seg}|${at.map((c) => Math.round(c / cell))}`; if (!depths.has(k)) depths.set(k, querySubsurfaceAt(people, character, at)); return depths.get(k); }; // slow to look up, and much the same a finger's breadth away
    for (const { seg, area, all } of patches.values()) {
      const mid = [0, 1, 2].map((c) => all.reduce((s, v) => s + P[v * 3 + c], 0) / all.length), v = all.reduce((a, b) => ([0, 1, 2].reduce((s, c) => s + (P[b * 3 + c] - mid[c]) ** 2, 0) < [0, 1, 2].reduce((s, c) => s + (P[a * 3 + c] - mid[c]) ** 2, 0) ? b : a)), at = [P[v * 3], P[v * 3 + 1], P[v * 3 + 2]], under = depthAt(at, seg, seg === INDEX.Head ? 0.009 : 0.03), gristle = under.deepCode === 3, bony = gristle ? 0.3 : under.deepCode === 4 ? 0 : clamp(under.deepCode, 0, 1);
      const normal = [N[v * 3], N[v * 3 + 1], N[v * 3 + 2]];
      const cov = clothed(...at) ? 'cloth' : 'skin';
      const { boneId, muscleId, tendonId } = classifyRestPointTissues(SEGMENTS[seg][0], at, normal, segments[seg], under);
      rawPoints.push({
        seg, at, normal, area,
        soft: under.dermisM + under.fatM + (gristle ? CARTILAGE : MUSCLE * (1 - bony)),
        bony, cover: cov,
        dermis: under.dermisM,
        fat: under.fatM,
        deepCode: under.deepCode,
        deepTissueType: under.deepTissueType,
        boneId, muscleId, tendonId,
      });
    }
    if (shoes) {
      const g = shoes.geometry, a = g.getAttribute('position'), si = g.getAttribute('skinIndex'), seen = new Set();
      for (let i = 0; i < a.count; i++) {
        const seg = segmentOf[rig.coarse[si.getX(i)]] ?? -1, at = [a.getX(i), a.getY(i), a.getZ(i)], key = `${seg}|${at.map((x) => Math.round(x / 0.022))}`;
        if (seg < 0 || seen.has(key)) continue;
        seen.add(key);
        const normal = [0, -1, 0];
        const { boneId, muscleId, tendonId } = classifyRestPointTissues(SEGMENTS[seg][0], at, normal, segments[seg], null);
        rawPoints.push({
          seg, at, normal, area: 0.022 ** 2, soft: 0.012, bony: 0, cover: 'shoe',
          dermis: 0.0022, fat: 0.006, deepCode: 0, deepTissueType: 'fibro_adipose',
          boneId, muscleId, tendonId,
        });
      }
    }

    const basePoints = evened(rawPoints);

    // solid shapes, so that limbs do not pass through the body: a rod for each limb, a lying one for each part of the trunk
    const rods = segments.map((s, i) => {
      const own = basePoints.filter((p) => p.seg === i && p.cover !== 'shoe'), what = kind(s.name), spread = (c) => { const q = own.map((p) => Math.abs(p.at[c] - s.com[c])).sort((a, b) => a - b); return q[Math.floor(q.length * 0.8)] ?? 0.04; };
      if (/Pelvis|Spine/.test(what)) { const r = spread(2) * 0.92, w = Math.max(0.01, spread(0) - r); return { a: [s.com[0] - w, s.com[1], s.com[2]], b: [s.com[0] + w, s.com[1], s.com[2]], r }; }
      if (what === 'Head') return { a: [...s.com], b: [s.com[0], s.com[1] + 0.035, s.com[2]], r: 0.082 };
      const from = s.joint, to = what === 'Hand' ? s.com.map((x, c) => 2 * x - s.joint[c]) : what === 'Foot' || what === 'Neck' ? s.com : s.tip, u = to.map((x, c) => x - from[c]), l2 = u.reduce((t, x) => t + x * x, 0), d = own.map((p) => { const k = clamp(p.at.reduce((t, x, c) => t + (x - from[c]) * u[c], 0) / l2, 0, 1); return Math.hypot(...p.at.map((x, c) => x - from[c] - k * u[c])); }).sort((a, b) => a - b);
      return { a: [...from], b: [...to], r: (d[Math.floor(d.length / 2)] ?? 0.035) * 0.85 };
    });
    cache = { garmentKey, segments, basePoints, rods, weight: segments.reduce((s, b) => s + b.mass, 0) };
    character._measuredBodyCache = cache;
  }

  const strengths = measureTissueStrengths(character, strengthOptions);
  const segments = cache.segments.map((s) => ({
    ...s,
    range: s.range ? s.range.map((r) => [...r]) : null,
  }));
  const points = cache.basePoints.map((p) => ({
    ...p,
    maxSkinForceN: strengths.skin.maxForceAt({
      area: p.area,
      dermisM: p.dermis,
      fatM: p.fat,
      bony: p.bony,
      cover: p.cover,
      fine: /Head|Hand/.test(SEGMENTS[p.seg][0]),
    }),
  }));
  return { segments, points, rods: cache.rods, weight: cache.weight, strengths };
}

// ---- arithmetic on quaternions [x, y, z, w] and vectors ---------------------------------------------------------------------------------

const mulQ = (a, b) => [a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0], a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];
const conj = (q) => [-q[0], -q[1], -q[2], q[3]];
const turn = (q, v) => { const tx = 2 * (q[1] * v[2] - q[2] * v[1]), ty = 2 * (q[2] * v[0] - q[0] * v[2]), tz = 2 * (q[0] * v[1] - q[1] * v[0]); return [v[0] + q[3] * tx + q[1] * tz - q[2] * ty, v[1] + q[3] * ty + q[2] * tx - q[0] * tz, v[2] + q[3] * tz + q[0] * ty - q[1] * tx]; };
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (v) => { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l]; };
/** Turn as a vector: axis times angle. */
const logQ = (q) => { const s = q[3] < 0 ? -1 : 1, l = Math.hypot(q[0], q[1], q[2]); if (l < 1e-9) return [2 * s * q[0], 2 * s * q[1], 2 * s * q[2]]; const k = (2 * s * Math.atan2(l, s * q[3])) / l; return [q[0] * k, q[1] * k, q[2] * k]; };
const expQ = (v) => { const a = Math.hypot(v[0], v[1], v[2]); if (a < 1e-9) return [v[0] / 2, v[1] / 2, v[2] / 2, 1]; const s = Math.sin(a / 2) / a; return [v[0] * s, v[1] * s, v[2] * s, Math.cos(a / 2)]; };
function invert3(m) { const [a, b, c, d, e, f, g, h, i] = m, A = e * i - f * h, B = f * g - d * i, C = d * h - e * g, k = 1 / (a * A + b * B + c * C); return [A * k, (c * h - b * i) * k, (b * f - c * e) * k, B * k, (a * i - c * g) * k, (c * d - a * f) * k, C * k, (b * g - a * h) * k, (a * e - b * d) * k]; }

/** The floor, and a low ramp lying across the way at `x`: height and slope (dy/dx) at a place. */
export const flatFloor = () => [0, 0];
export const rampAt = (x0, { half = 0.2, top = 0.075, high = 0.08 } = {}) => (x) => { const u = x - x0, a = Math.abs(u); return a >= half ? [0, 0] : a <= top ? [high, 0] : [(high * (half - a)) / (half - top), (-Math.sign(u) * high) / (half - top)]; };

// ---- Moving 3D colliders & parametric vehicles -------------------------------------------------------------------------------------------

/**
 * Vehicle exterior presets in local space where:
 *   `+X` = travel direction (front bumper leading face at `x = 0`, car extends backwards into `x < 0`),
 *   `+Y` = up (`y = 0` is ground),
 *   `Z`  = lateral width centered at `0`.
 * All oriented boxes keep thick slab half-height `hy >= 0.18 m` so penetrating points never snap to the underside.
 */
export const VEHICLE_PRESETS = Object.freeze({
  sedan: {
    mass: 1480,
    width: 1.82,
    length: 4.52,
    wheelRadius: 0.33,
    wheelbase: 2.72,
    frontOverhang: 0.86,
    parts: [
      { name: 'bumper_lower', cx: -0.24, cy: 0.36, cz: 0, hx: 0.22, hy: 0.15, hz: 0.86, pitch: 0, r: 0.045, compliance: 0.092, friction: 0.32 },
      { name: 'bumper', cx: -0.24, cy: 0.45, cz: 0, hx: 0.22, hy: 0.18, hz: 0.88, pitch: 0, r: 0.06, compliance: 0.095, friction: 0.34 },
      { name: 'hood_edge', cx: -0.34, cy: 0.62, cz: 0, hx: 0.26, hy: 0.18, hz: 0.86, pitch: -0.26, r: 0.065, compliance: 0.088, friction: 0.30 },
      { name: 'hood', cx: -0.94, cy: 0.68, cz: 0, hx: 0.60, hy: 0.22, hz: 0.86, pitch: -0.13, r: 0.05, compliance: 0.082, friction: 0.26 },
      { name: 'windshield', cx: -1.78, cy: 0.99, cz: 0, hx: 0.44, hy: 0.22, hz: 0.78, pitch: -0.60, r: 0.05, compliance: 0.058, friction: 0.24 },
      { name: 'roof', cx: -2.86, cy: 1.24, cz: 0, hx: 0.86, hy: 0.20, hz: 0.76, pitch: 0, r: 0.05, compliance: 0.042, friction: 0.30 },
      { name: 'body', cx: -2.56, cy: 0.66, cz: 0, hx: 1.88, hy: 0.42, hz: 0.88, pitch: 0, r: 0.05, compliance: 0.068, friction: 0.30 },
    ],
  },
  compact: {
    mass: 1180,
    width: 1.72,
    length: 3.92,
    wheelRadius: 0.30,
    wheelbase: 2.50,
    frontOverhang: 0.74,
    parts: [
      { name: 'bumper_lower', cx: -0.22, cy: 0.35, cz: 0, hx: 0.20, hy: 0.145, hz: 0.80, pitch: 0, r: 0.045, compliance: 0.044, friction: 0.32 },
      { name: 'bumper', cx: -0.22, cy: 0.43, cz: 0, hx: 0.20, hy: 0.18, hz: 0.83, pitch: 0, r: 0.06, compliance: 0.046, friction: 0.34 },
      { name: 'hood_edge', cx: -0.32, cy: 0.59, cz: 0, hx: 0.24, hy: 0.18, hz: 0.81, pitch: -0.28, r: 0.06, compliance: 0.036, friction: 0.30 },
      { name: 'hood', cx: -0.78, cy: 0.66, cz: 0, hx: 0.48, hy: 0.22, hz: 0.81, pitch: -0.17, r: 0.05, compliance: 0.032, friction: 0.26 },
      { name: 'windshield', cx: -1.48, cy: 1.00, cz: 0, hx: 0.46, hy: 0.22, hz: 0.74, pitch: -0.66, r: 0.05, compliance: 0.022, friction: 0.24 },
      { name: 'roof', cx: -2.62, cy: 1.26, cz: 0, hx: 0.94, hy: 0.20, hz: 0.72, pitch: 0, r: 0.05, compliance: 0.015, friction: 0.30 },
      { name: 'body', cx: -2.26, cy: 0.64, cz: 0, hx: 1.62, hy: 0.42, hz: 0.83, pitch: 0, r: 0.05, compliance: 0.028, friction: 0.30 },
    ],
  },
  suv: {
    mass: 2150,
    width: 1.96,
    length: 4.76,
    wheelRadius: 0.39,
    wheelbase: 2.86,
    frontOverhang: 0.90,
    parts: [
      { name: 'bumper_lower', cx: -0.24, cy: 0.42, cz: 0, hx: 0.22, hy: 0.16, hz: 0.92, pitch: 0, r: 0.05, compliance: 0.040, friction: 0.34 },
      { name: 'bumper', cx: -0.24, cy: 0.58, cz: 0, hx: 0.22, hy: 0.22, hz: 0.95, pitch: 0, r: 0.06, compliance: 0.042, friction: 0.35 },
      { name: 'hood_edge', cx: -0.28, cy: 0.86, cz: 0, hx: 0.24, hy: 0.20, hz: 0.94, pitch: -0.10, r: 0.065, compliance: 0.034, friction: 0.32 },
      { name: 'hood', cx: -0.88, cy: 0.92, cz: 0, hx: 0.60, hy: 0.24, hz: 0.93, pitch: -0.07, r: 0.05, compliance: 0.030, friction: 0.28 },
      { name: 'windshield', cx: -1.70, cy: 1.26, cz: 0, hx: 0.46, hy: 0.22, hz: 0.86, pitch: -0.68, r: 0.05, compliance: 0.020, friction: 0.25 },
      { name: 'roof', cx: -3.12, cy: 1.54, cz: 0, hx: 1.28, hy: 0.22, hz: 0.84, pitch: 0, r: 0.05, compliance: 0.015, friction: 0.30 },
      { name: 'body', cx: -2.62, cy: 0.84, cz: 0, hx: 2.02, hy: 0.52, hz: 0.95, pitch: 0, r: 0.05, compliance: 0.026, friction: 0.30 },
    ],
  },
  truck: {
    mass: 2800,
    width: 2.10,
    length: 5.20,
    wheelRadius: 0.42,
    wheelbase: 3.10,
    frontOverhang: 0.96,
    parts: [
      { name: 'bumper_lower', cx: -0.24, cy: 0.48, cz: 0, hx: 0.22, hy: 0.18, hz: 0.98, pitch: 0, r: 0.05, compliance: 0.032, friction: 0.36 },
      { name: 'bumper', cx: -0.24, cy: 0.82, cz: 0, hx: 0.22, hy: 0.28, hz: 1.01, pitch: 0, r: 0.06, compliance: 0.034, friction: 0.36 },
      { name: 'hood_edge', cx: -0.26, cy: 1.24, cz: 0, hx: 0.24, hy: 0.24, hz: 1.00, pitch: -0.10, r: 0.06, compliance: 0.028, friction: 0.34 },
      { name: 'windshield', cx: -0.58, cy: 1.62, cz: 0, hx: 0.32, hy: 0.26, hz: 0.96, pitch: -0.92, r: 0.05, compliance: 0.020, friction: 0.28 },
      { name: 'roof', cx: -2.72, cy: 1.98, cz: 0, hx: 2.12, hy: 0.24, hz: 0.98, pitch: 0, r: 0.05, compliance: 0.014, friction: 0.32 },
      { name: 'body', cx: -2.74, cy: 1.08, cz: 0, hx: 2.34, hy: 0.82, hz: 1.01, pitch: 0, r: 0.05, compliance: 0.024, friction: 0.32 },
    ],
  },
});

function computeCompoundBounds(parts) {
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (const p of parts) {
    const extX = Math.abs(Math.cos(p.pitch || 0)) * p.hx + Math.abs(Math.sin(p.pitch || 0)) * p.hy + (p.r || 0);
    const extY = Math.abs(Math.sin(p.pitch || 0)) * p.hx + Math.abs(Math.cos(p.pitch || 0)) * p.hy + (p.r || 0);
    const extZ = p.hz + (p.r || 0);
    minX = Math.min(minX, p.cx - extX); maxX = Math.max(maxX, p.cx + extX);
    minY = Math.min(minY, p.cy - extY); maxY = Math.max(maxY, p.cy + extY);
    minZ = Math.min(minZ, p.cz - extZ); maxZ = Math.max(maxZ, p.cz + extZ);
  }
  const lc = [(minX + maxX) * 0.5, (minY + maxY) * 0.5, (minZ + maxZ) * 0.5];
  const r = Math.hypot(maxX - lc[0], maxY - lc[1], maxZ - lc[2]);
  return { localCenter: lc, boundRadius: r };
}

function yawFromDirection(dir) {
  return Math.atan2(-(dir[2] ?? 0), dir[0] ?? 1);
}

/**
 * Create a moving 3D vehicle collider composed of oriented rounded boxes (`bumper_lower`, `bumper`,
 * `hood_edge`, `hood`, `windshield`, `roof`, `body`). `position` is the ground point right beneath
 * the leading edge of the front bumper (`x = 0` in vehicle-local space).
 */
export function createVehicleCollider({
  id = 'vehicle',
  kind: vehicleKind = 'sedan',
  speedKmh = 40,
  speed = null,
  position = [-1.6, 0, 0],
  direction = [1, 0, 0],
  yaw = null,
  mass = null,
  brakeDecel = 7.5,
  brakeOnHit = true,
  friction = null,
  grounded = true,
} = {}) {
  const key = vehicleKind === 'van' ? 'truck' : vehicleKind;
  const preset = VEHICLE_PRESETS[key];
  if (!preset) throw new RangeError(`Unknown vehicle kind "${vehicleKind}"`);
  const d = unit([direction[0] ?? 1, 0, direction[2] ?? 0]);
  const heading = yaw != null ? yaw : yawFromDirection(d);
  const vMag = speed != null ? speed : speedKmh / 3.6;
  const parts = preset.parts.map((p) => ({
    ...p,
    friction: friction != null ? friction : p.friction,
  }));
  const bounds = computeCompoundBounds(parts);
  const m = mass != null ? mass : preset.mass;
  return {
    id,
    kind: 'compound',
    vehicleKind: key,
    position: [position[0], position[1], position[2]],
    velocity: [d[0] * vMag, 0, d[2] * vMag],
    yaw: heading,
    mass: m,
    invMass: m > 0 && Number.isFinite(m) ? 1 / m : 0,
    brakeDecel: Math.max(0, brakeDecel),
    brakeOnHit: Boolean(brakeOnHit),
    grounded: Boolean(grounded),
    hit: false,
    width: preset.width,
    length: preset.length,
    wheelRadius: preset.wheelRadius,
    wheelbase: preset.wheelbase,
    frontOverhang: preset.frontOverhang,
    parts,
    localCenter: bounds.localCenter,
    boundRadius: bounds.boundRadius,
  };
}

/** Create a rounded oriented box collider (walls, barriers, sleds, pendulum blocks). */
export function createBoxCollider({
  id = 'box',
  position = [0, 0.5, 0],
  half = [0.25, 0.25, 0.25],
  velocity = [0, 0, 0],
  yaw = 0,
  pitch = 0,
  radius = 0.02,
  mass = Infinity,
  compliance = 0.012,
  friction = 0.45,
  brakeDecel = 0,
  brakeOnHit = false,
} = {}) {
  const part = {
    name: id,
    cx: 0, cy: 0, cz: 0,
    hx: Math.max(0.02, half[0]),
    hy: Math.max(0.02, half[1]),
    hz: Math.max(0.02, half[2]),
    pitch,
    r: Math.max(0, radius),
    compliance: Math.max(0.001, compliance),
    friction,
  };
  const invMass = mass > 0 && Number.isFinite(mass) ? 1 / mass : 0;
  return {
    id,
    kind: 'compound',
    position: [...position],
    velocity: [...velocity],
    yaw,
    mass,
    invMass,
    brakeDecel: Math.max(0, brakeDecel),
    brakeOnHit: Boolean(brakeOnHit),
    hit: false,
    parts: [part],
    localCenter: [0, 0, 0],
    boundRadius: Math.hypot(part.hx, part.hy, part.hz) + part.r,
  };
}

/** Create a moving or static capsule collider (poles, rails, limbs, baseball bats). */
export function createCapsuleCollider({
  id = 'capsule',
  a = [0, 0, 0],
  b = [0, 1.8, 0],
  radius = 0.06,
  velocity = [0, 0, 0],
  mass = Infinity,
  compliance = 0.008,
  friction = 0.45,
} = {}) {
  const mid = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5];
  const halfLen = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]) * 0.5;
  const invMass = mass > 0 && Number.isFinite(mass) ? 1 / mass : 0;
  return {
    id,
    kind: 'capsule',
    position: [...mid],
    localA: [a[0] - mid[0], a[1] - mid[1], a[2] - mid[2]],
    localB: [b[0] - mid[0], b[1] - mid[1], b[2] - mid[2]],
    radius: Math.max(0.005, radius),
    velocity: [...velocity],
    mass,
    invMass,
    compliance: Math.max(0.001, compliance),
    friction,
    hit: false,
    localCenter: [0, 0, 0],
    boundRadius: halfLen + radius,
  };
}

/** Create a moving or static sphere collider (crash-test pendulums, projectiles, boulders). */
export function createSphereCollider({
  id = 'sphere',
  position = [-1, 1.0, 0],
  radius = 0.16,
  velocity = [0, 0, 0],
  mass = 25,
  compliance = 0.015,
  friction = 0.35,
  brakeDecel = 0,
  brakeOnHit = false,
} = {}) {
  const invMass = mass > 0 && Number.isFinite(mass) ? 1 / mass : 0;
  return {
    id,
    kind: 'sphere',
    position: [...position],
    radius: Math.max(0.01, radius),
    velocity: [...velocity],
    mass,
    invMass,
    compliance: Math.max(0.001, compliance),
    friction,
    brakeDecel: Math.max(0, brakeDecel),
    brakeOnHit: Boolean(brakeOnHit),
    hit: false,
    localCenter: [0, 0, 0],
    boundRadius: radius,
  };
}

function cloneCollider(c) {
  return {
    ...c,
    position: [...c.position],
    velocity: [...c.velocity],
    localCenter: c.localCenter ? [...c.localCenter] : [0, 0, 0],
    parts: c.parts ? c.parts.map((p) => ({ ...p })) : undefined,
    localA: c.localA ? [...c.localA] : undefined,
    localB: c.localB ? [...c.localB] : undefined,
  };
}

/**
 * Evaluate exact signed penetration and outward normal for a world point `(wx, wy, wz)` against a
 * collider. Returns `{ deep, nx, ny, nz, compliance, friction, partName }` if penetrating, else `null`.
 */
export function evaluateColliderSdf(collider, wx, wy, wz) {
  const dx = wx - collider.position[0];
  const dy = wy - collider.position[1];
  const dz = wz - collider.position[2];

  if (collider.kind === 'sphere') {
    const d = Math.hypot(dx, dy, dz);
    if (d >= collider.radius) return null;
    if (d < 1e-6) return { deep: collider.radius, nx: 1, ny: 0, nz: 0, compliance: collider.compliance, friction: collider.friction, partName: collider.id };
    return { deep: collider.radius - d, nx: dx / d, ny: dy / d, nz: dz / d, compliance: collider.compliance, friction: collider.friction, partName: collider.id };
  }

  if (collider.kind === 'capsule') {
    const ax = collider.localA[0], ay = collider.localA[1], az = collider.localA[2];
    const ux = collider.localB[0] - ax, uy = collider.localB[1] - ay, uz = collider.localB[2] - az;
    const l2 = ux * ux + uy * uy + uz * uz || 1;
    const t = clamp(((dx - ax) * ux + (dy - ay) * uy + (dz - az) * uz) / l2, 0, 1);
    const ox = dx - (ax + t * ux), oy = dy - (ay + t * uy), oz = dz - (az + t * uz);
    const d = Math.hypot(ox, oy, oz);
    if (d >= collider.radius) return null;
    if (d < 1e-6) return { deep: collider.radius, nx: 0, ny: 1, nz: 0, compliance: collider.compliance, friction: collider.friction, partName: collider.id };
    return { deep: collider.radius - d, nx: ox / d, ny: oy / d, nz: oz / d, compliance: collider.compliance, friction: collider.friction, partName: collider.id };
  }

  // Compound rounded oriented boxes
  const cy = Math.cos(collider.yaw || 0), sy = Math.sin(collider.yaw || 0);
  // Rotate world offset by -yaw into collider-local space (matches Three.js Y-rotation convention:
  // x_world = cos(y)*x + sin(y)*z, z_world = -sin(y)*x + cos(y)*z)
  const lx = cy * dx - sy * dz;
  const ly = dy;
  const lz = sy * dx + cy * dz;

  let best = null;
  for (let i = 0; i < collider.parts.length; i++) {
    const p = collider.parts[i];
    const px = lx - p.cx, py = ly - p.cy, pz = lz - p.cz;
    const cp = Math.cos(p.pitch || 0), sp = Math.sin(p.pitch || 0);
    // Rotate by -pitch around local Z (matches Three.js Z-rotation: x_w = cp*x - sp*y, y_w = sp*x + cp*y)
    const bx = cp * px + sp * py;
    const by = -sp * px + cp * py;
    const bz = pz;

    const qx = Math.abs(bx) - p.hx;
    const qy = Math.abs(by) - p.hy;
    const qz = Math.abs(bz) - p.hz;
    const ox = qx > 0 ? qx : 0;
    const oy = qy > 0 ? qy : 0;
    const oz = qz > 0 ? qz : 0;
    const outDist = Math.hypot(ox, oy, oz);
    const inDist = Math.min(Math.max(qx, qy, qz), 0);
    const signed = outDist + inDist - (p.r || 0);
    const deep = -signed;
    if (deep <= 0) continue;

    let nbx = 0, nby = 0, nbz = 0;
    if (outDist > 1e-6) {
      nbx = (bx >= 0 ? ox : -ox) / outDist;
      nby = (by >= 0 ? oy : -oy) / outDist;
      nbz = (bz >= 0 ? oz : -oz) / outDist;
    } else if (qx >= qy && qx >= qz) {
      nbx = bx >= 0 ? 1 : -1;
    } else if (qy >= qz) {
      nby = by >= 0 ? 1 : -1;
    } else {
      nbz = bz >= 0 ? 1 : -1;
    }

    // Rotate normal back by +pitch around Z, then +yaw around Y
    const nlx = cp * nbx - sp * nby;
    const nly = sp * nbx + cp * nby;
    const nlz = nbz;
    const nx = cy * nlx + sy * nlz;
    const ny = nly;
    const nz = -sy * nlx + cy * nlz;

    if (!best || deep > best.deep) {
      best = {
        deep, nx, ny, nz,
        compliance: p.compliance,
        friction: p.friction,
        partName: p.name === collider.id ? collider.id : `${collider.id}:${p.name}`,
      };
    }
  }
  return best;
}

// ---- HIC-15 calculation ------------------------------------------------------------------------------------------------------------------

function computeHic15(samples) {
  const n = samples.length;
  if (n < 2) return 0;
  // Prefix sum of acceleration (in g) over evenly spaced samples (dt = 0.001 s)
  const prefix = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) prefix[i + 1] = prefix[i] + samples[i];
  const sampleDt = 0.001;
  const maxWin = 15; // 15 ms at 1000 Hz
  let best = 0;
  for (let i = 0; i < n; i++) {
    const endMax = Math.min(n, i + maxWin);
    for (let j = i + 1; j <= endMax; j++) {
      const dt = (j - i) * sampleDt;
      const avg = (prefix[j] - prefix[i]) / (j - i);
      const hic = dt * Math.pow(avg, 2.5);
      if (hic > best) best = hic;
    }
  }
  return best;
}

// ---- Unified Live / Batch Impact Simulation World ----------------------------------------------------------------------------------------

/**
 * Create a live steppable ragdoll + multi-collider physics world with real-time tissue breaking.
 * Used directly by games (`step(dt)`, `applyImpulse`, `poseActor`, `trauma()`) and by
 * `simulateImpact` / `simulateFall`.
 */
export function createImpactWorld(body, start, {
  rate = 2000,
  saveRate = 240,
  ground = flatFloor,
  snag = null,
  colliders = null,
  reflex = 1,
  brace = 0.4,
  grit = 4,
  lift = 30,
  recordFrames = true,
} = {}) {
  const { segments: S, points, rods } = body;
  const strengths = body.strengths ?? measureTissueStrengths({ person: { weight: body.weight } });
  const n = S.length;
  const F64 = Float64Array, flat = (list) => F64.from(list.flat());
  const activeColliders = (colliders ?? []).map(cloneCollider);
  const hasColliders = activeColliders.length > 0;

  // Estimate peak relative speed to choose safe substep rate automatically
  let maxRelSpeed = 0;
  for (let b = 0; b < n; b++) maxRelSpeed = Math.max(maxRelSpeed, Math.hypot(...start.v[b]));
  for (const c of activeColliders) {
    const cv = Math.hypot(...c.velocity);
    maxRelSpeed = Math.max(maxRelSpeed, cv);
    for (let b = 0; b < n; b++) {
      maxRelSpeed = Math.max(maxRelSpeed, Math.hypot(start.v[b][0] - c.velocity[0], start.v[b][1] - c.velocity[1], start.v[b][2] - c.velocity[2]));
    }
  }
  const effectiveRate = hasColliders || maxRelSpeed > 14
    ? Math.max(rate, Math.min(6000, Math.ceil(maxRelSpeed * 240)))
    : rate;
  const dt = 1 / effectiveRate;

  // Segment state
  const x = flat(start.x), q = flat(start.q), v = flat(start.v), w = flat(start.w);
  const x0 = new F64(n * 3), q0 = new F64(n * 4);
  const im = F64.from(S, (s) => 1 / s.mass);
  const Ib = flat(S.map((s) => invert3(s.I)));
  const R = new F64(n * 9), M = new F64(n * 9);
  const A = new F64(3), B = new F64(3), C = new F64(3), D = new F64(3), K = new F64(9), Q1 = new F64(4), at = new F64(3);

  const spin = () => { for (let b = 0; b < n; b++) {
    const o = b * 9, i = b * 4, a = q[i], c = q[i + 1], d = q[i + 2], e = q[i + 3], r0 = 1 - 2 * (c * c + d * d), r1 = 2 * (a * c - d * e), r2 = 2 * (a * d + c * e), r3 = 2 * (a * c + d * e), r4 = 1 - 2 * (a * a + d * d), r5 = 2 * (c * d - a * e), r6 = 2 * (a * d - c * e), r7 = 2 * (c * d + a * e), r8 = 1 - 2 * (a * a + c * c);
    R[o] = r0; R[o + 1] = r1; R[o + 2] = r2; R[o + 3] = r3; R[o + 4] = r4; R[o + 5] = r5; R[o + 6] = r6; R[o + 7] = r7; R[o + 8] = r8;
    const m0 = Ib[o], m1 = Ib[o + 1], m2 = Ib[o + 2], m4 = Ib[o + 4], m5 = Ib[o + 5], m8 = Ib[o + 8], t0 = r0 * m0 + r1 * m1 + r2 * m2, t1 = r0 * m1 + r1 * m4 + r2 * m5, t2 = r0 * m2 + r1 * m5 + r2 * m8, t3 = r3 * m0 + r4 * m1 + r5 * m2, t4 = r3 * m1 + r4 * m4 + r5 * m5, t5 = r3 * m2 + r4 * m5 + r5 * m8, t6 = r6 * m0 + r7 * m1 + r8 * m2, t7 = r6 * m1 + r7 * m4 + r8 * m5, t8 = r6 * m2 + r7 * m5 + r8 * m8;
    M[o] = t0 * r0 + t1 * r1 + t2 * r2; M[o + 1] = M[o + 3] = t0 * r3 + t1 * r4 + t2 * r5; M[o + 2] = M[o + 6] = t0 * r6 + t1 * r7 + t2 * r8; M[o + 4] = t3 * r3 + t4 * r4 + t5 * r5; M[o + 5] = M[o + 7] = t3 * r6 + t4 * r7 + t5 * r8; M[o + 8] = t6 * r6 + t7 * r7 + t8 * r8;
  } };
  const spinOne = (b) => { const o = b * 9, i = b * 4, a = q[i], c = q[i + 1], d = q[i + 2], e = q[i + 3]; R[o] = 1 - 2 * (c * c + d * d); R[o + 1] = 2 * (a * c - d * e); R[o + 2] = 2 * (a * d + c * e); R[o + 3] = 2 * (a * c + d * e); R[o + 4] = 1 - 2 * (a * a + d * d); R[o + 5] = 2 * (c * d - a * e); R[o + 6] = 2 * (a * d - c * e); R[o + 7] = 2 * (c * d + a * e); R[o + 8] = 1 - 2 * (a * a + c * c); };
  const swing = (b, a, i, out) => { const o = b * 9, p = a[i], r = a[i + 1], s = a[i + 2]; out[0] = R[o] * p + R[o + 1] * r + R[o + 2] * s; out[1] = R[o + 3] * p + R[o + 4] * r + R[o + 5] * s; out[2] = R[o + 6] * p + R[o + 7] * r + R[o + 8] * s; };
  const ease_ = (b, X, Y, Z) => { const o = b * 9; return X * (M[o] * X + M[o + 1] * Y + M[o + 2] * Z) + Y * (M[o + 3] * X + M[o + 4] * Y + M[o + 5] * Z) + Z * (M[o + 6] * X + M[o + 7] * Y + M[o + 8] * Z); };
  const push = (b, k, X, Y, Z) => { const s = k * im[b]; x[b * 3] += s * X; x[b * 3 + 1] += s * Y; x[b * 3 + 2] += s * Z; };
  const twirl = (b, k, X, Y, Z) => { const o = b * 9, i = b * 4, h = 0.5 * k, p = h * (M[o] * X + M[o + 1] * Y + M[o + 2] * Z), r = h * (M[o + 3] * X + M[o + 4] * Y + M[o + 5] * Z), s = h * (M[o + 6] * X + M[o + 7] * Y + M[o + 8] * Z), a = q[i], c = q[i + 1], e = q[i + 2], f = q[i + 3], a1 = a + p * f + r * e - s * c, c1 = c + r * f + s * a - p * e, e1 = e + s * f + p * c - r * a, f1 = f - p * a - r * c - s * e, l = 1 / Math.sqrt(a1 * a1 + c1 * c1 + e1 * e1 + f1 * f1); q[i] = a1 * l; q[i + 1] = c1 * l; q[i + 2] = e1 * l; q[i + 3] = f1 * l; };
  const kick = (b, k, X, Y, Z) => { const o = b * 9, i = b * 3; w[i] += k * (M[o] * X + M[o + 1] * Y + M[o + 2] * Z); w[i + 1] += k * (M[o + 3] * X + M[o + 4] * Y + M[o + 5] * Z); w[i + 2] += k * (M[o + 6] * X + M[o + 7] * Y + M[o + 8] * Z); };
  const between = (a, b, out) => { const i = a * 4, j = b * 4, X = -q[i], Y = -q[i + 1], Z = -q[i + 2], W = q[i + 3], a1 = q[j], b1 = q[j + 1], c1 = q[j + 2], d1 = q[j + 3]; out[0] = W * a1 + X * d1 + Y * c1 - Z * b1; out[1] = W * b1 - X * c1 + Y * d1 + Z * a1; out[2] = W * c1 + X * b1 - Y * a1 + Z * d1; out[3] = W * d1 - X * a1 - Y * b1 - Z * c1; };

  // Joints & active muscle goals
  const joints = S.map((s, i) => {
    if (s.parent < 0) return null;
    const a = s.axis, e1 = unit([1 - a[0] * a[0], -a[0] * a[1], -a[0] * a[2]]), e2 = cross(a, e1), [give, k, most] = EASE[kind(s.name)], side = s.name.slice(0, 2), arm = /Arm|arm|Hand/.test(s.name), leg = /Thigh|Calf|Foot/.test(s.name);
    between(s.parent, i, Q1);
    return {
      b: i, a: s.parent, name: s.name,
      ra: F64.from(start.anchor[i]), rb: F64.from(s.joint, (c, j) => c - s.com[j]),
      axis: a, e1, e2, axes: [F64.from(e1), F64.from(e2), F64.from(a)],
      range: s.range.map((r) => r.map((d) => d * DEG)),
      baseGive: give, give, k, most,
      activeMul: 1,
      hinge: { Forearm: -1, Calf: 1 }[kind(s.name)] ?? 0,
      arm, leg, hand: INDEX[`${side}Hand`], fore: INDEX[`${side}Forearm`],
      ran: [...Q1], wants: null,
      pullTorque: 0,
      pullAxis: [0, 0, 0],
    };
  }).filter(Boolean);
  const jointBySeg = new Array(n).fill(null);
  for (const j of joints) jointBySeg[j.b] = j;
  const chain = [...joints, ...[...joints].reverse()];
  const pose = (j, f, s, t) => mulQ(expQ([0, 1, 2].map((c) => (f * j.e1[c] + s * j.e2[c]) * DEG)), expQ(j.axis.map((c) => c * t * DEG)));
  for (const j of joints) {
    const name = S[j.b].name, m = name[0] === 'R' ? -1 : 1;
    j.wants = { UpperArm: () => (j.aim = (lean) => pose(j, -clamp(28 + lean, 30, 135), m * -30, 0))(10), Forearm: () => pose(j, -38, 0, 0), Hand: () => pose(j, 0, m * 50, 0), Neck: () => pose(j, -0.53 * lift, 0, 0), Head: () => pose(j, -0.47 * lift, 0, 0) }[kind(name)]?.() ?? null;
  }

  // Tissue failure state tables (bones, tendons, muscles)
  const boneState = {};
  const boneList = [];
  const bonesBySeg = Array.from({ length: n }, () => []);
  const bonesByJointSeg = Array.from({ length: n }, () => []);
  for (const spec of Object.values(strengths.bones)) {
    const st = {
      id: spec.id,
      label: spec.label,
      side: spec.side,
      segments: spec.segments,
      anatomyTissues: spec.anatomyTissues,
      maxForceN: spec.maxForceN,
      axialWeight: spec.axialWeight,
      fx: 0, fy: 0, fz: 0, sumMag: 0,
      smoothContactF: 0,
      smoothJointF: 0,
      peakContactF: 0,
      peakJointF: 0,
      peakForceN: 0,
      loadRatio: 0,
      broken: false,
      brokenAt: null,
      mechanism: null,
      position: null,
      normal: null,
      collider: null,
      peakPatchForce: 0,
    };
    boneState[spec.id] = st;
    boneList.push(st);
    for (const segName of spec.segments) if (INDEX[segName] != null) bonesBySeg[INDEX[segName]].push(st);
    for (const jName of spec.joints ?? []) if (INDEX[jName] != null) bonesByJointSeg[INDEX[jName]].push(st);
  }

  const tendonState = {};
  const tendonList = [];
  const tendonsByJointSeg = Array.from({ length: n }, () => []);
  for (const spec of Object.values(strengths.tendons)) {
    const st = {
      id: spec.id,
      label: spec.label,
      side: spec.side,
      joints: spec.joints,
      axes: spec.axes,
      axisSide: spec.axisSide ?? null,
      axis0Side: spec.axis0Side ?? null,
      momentArmM: spec.momentArmM,
      widenDeg: spec.widenDeg,
      anatomyTissues: spec.anatomyTissues,
      maxForceN: spec.maxForceN,
      substepTorque: 0,
      fx: 0, fy: 0, fz: 0, sumMag: 0,
      smoothTensileF: 0,
      smoothCrushF: 0,
      peakForceN: 0,
      loadRatio: 0,
      broken: false,
      brokenAt: null,
      mechanism: null,
      position: null,
      normal: null,
      collider: null,
      peakPatchForce: 0,
      widened: false,
    };
    tendonState[spec.id] = st;
    tendonList.push(st);
    for (const jName of spec.joints) if (INDEX[jName] != null) tendonsByJointSeg[INDEX[jName]].push(st);
  }

  const muscleState = {};
  const muscleList = [];
  const musclesByJointSeg = Array.from({ length: n }, () => []);
  for (const spec of Object.values(strengths.muscles)) {
    const st = {
      id: spec.id,
      label: spec.label,
      side: spec.side,
      segments: spec.segments,
      joints: spec.joints,
      momentArmM: spec.momentArmM,
      anatomyTissues: spec.anatomyTissues,
      maxForceN: spec.maxForceN,
      fx: 0, fy: 0, fz: 0, sumMag: 0, fatSum: 0, fatWeight: 0,
      substepTensileF: 0,
      smoothCrushF: 0,
      smoothTensileF: 0,
      peakForceN: 0,
      loadRatio: 0,
      broken: false,
      brokenAt: null,
      mechanism: null,
      position: null,
      normal: null,
      collider: null,
      peakPatchForce: 0,
    };
    muscleState[spec.id] = st;
    muscleList.push(st);
    for (const jName of spec.joints) if (INDEX[jName] != null) musclesByJointSeg[INDEX[jName]].push(st);
  }

  const segBoneYielded = new Uint8Array(n);
  const segMuscleDamaged = new Uint8Array(n);

  const now = new F64(3);
  const bend = (j) => {
    between(j.a, j.b, Q1);
    if (j.hinge) {
      const [ax, ay, az] = j.axis, [ex, ey, ez] = j.e1, X = Q1[0], Y = Q1[1], Z = Q1[2], W = Q1[3], tx = 2 * (Y * az - Z * ay), ty = 2 * (Z * ax - X * az), tz = 2 * (X * ay - Y * ax), dx = ax + W * tx + Y * tz - Z * ty, dy = ay + W * ty + Z * tx - X * tz, dz = az + W * tz + X * ty - Y * tx, px = ey * az - ez * ay, py = ez * ax - ex * az, pz = ex * ay - ey * ax;
      let f = Math.atan2(dx * px + dy * py + dz * pz, dx * ax + dy * ay + dz * az); if (f * j.hinge < -1.2) f += 2 * Math.PI * j.hinge; const c = Math.cos(f / 2), g = -Math.sin(f / 2), rx = g * ex, ry = g * ey, rz = g * ez, x1 = c * X + rx * W + ry * Z - rz * Y, y1 = c * Y - rx * Z + ry * W + rz * X, z1 = c * Z + rx * Y - ry * X + rz * W, w1 = c * W - rx * X - ry * Y - rz * Z, h = w1 < 0 ? -2 : 2;
      now[0] = f; now[1] = h * (x1 * j.e2[0] + y1 * j.e2[1] + z1 * j.e2[2]); now[2] = h * (x1 * ax + y1 * ay + z1 * az); return;
    }
    const [ax, ay, az] = j.axis, X = Q1[0], Y = Q1[1], Z = Q1[2], W = Q1[3], c = X * ax + Y * ay + Z * az, l = Math.hypot(c, W) || 1, tw = W / l, k = c / l, tx = -ax * k, ty = -ay * k, tz = -az * k;
    let sx = W * tx + X * tw + Y * tz - Z * ty, sy = W * ty - X * tz + Y * tw + Z * tx, sz = W * tz + X * ty - Y * tx + Z * tw; const sw = W * tw - X * tx - Y * ty - Z * tz, sl = Math.hypot(sx, sy, sz), g = sl < 1e-9 ? 2 : (2 * Math.atan2(sl, Math.abs(sw))) / sl, h = sw < 0 ? -g : g; sx *= h; sy *= h; sz *= h;
    now[0] = sx * j.e1[0] + sy * j.e1[1] + sz * j.e1[2]; now[1] = sx * j.e2[0] + sy * j.e2[1] + sz * j.e2[2]; now[2] = 2 * Math.atan2(tw < 0 ? -k : k, Math.abs(tw));
  };

  const beyond = new F64(3);
  const past = (j) => {
    for (let k = 0; k < 3; k++) { const lo = j.range[k][0], hi = j.range[k][1]; beyond[k] = now[k] < lo ? now[k] - lo : now[k] > hi ? now[k] - hi : 0; } if (j.hinge) return;
    const m = Math.hypot(now[0] / (now[0] < 0 ? j.range[0][0] : j.range[0][1]), now[1] / (now[1] < 0 ? j.range[1][0] : j.range[1][1])); beyond[0] = m > 1 ? now[0] * (1 - 1 / m) : 0; beyond[1] = m > 1 ? now[1] * (1 - 1 / m) : 0;
  };

  // Skin points sorted by segment
  const own = S.map(() => []); points.forEach((p, i) => own[p.seg].push(i));
  const reach = own.map((o, b) => o.reduce((m, i) => Math.max(m, Math.hypot(...points[i].at.map((c, k) => c - S[b].com[k]))), 0));
  const skin = own.map((o, b) => F64.from(o.flatMap((i) => [...points[i].at.map((c, k) => c - S[b].com[k]), points[i].area, points[i].soft + TRACK, GRIP[points[i].cover]])));
  const pointBone = points.map((p) => (p.boneId ? boneState[p.boneId] : null));
  const pointMuscle = points.map((p) => (p.muscleId ? muscleState[p.muscleId] : null));
  const pointTendon = points.map((p) => (p.tendonId ? tendonState[p.tendonId] : null));
  const pointMaxSkinF = F64.from(points, (p) => p.maxSkinForceN ?? strengths.skin.maxForceAt({ area: p.area, dermisM: p.dermis, fatM: p.fat, bony: p.bony, cover: p.cover, fine: /Head|Hand/.test(S[p.seg].name) }));
  const pointShearW = F64.from(points, (p) => strengths.skin.shearWeightFor(p.cover));
  const ANAT_CUSHION_M = { Thigh: 0.042, Pelvis: 0.032, Spine: 0.026, Spine1: 0.026, UpperArm: 0.022, Spine2: 0.018, Neck: 0.016 };
  const pointAnatDepth = F64.from(points, (p) => (p.boneId?.includes('clavicle') ? 0.007 : (ANAT_CUSHION_M[kind(S[p.seg].name)] ?? 0.006)));

  const NP = points.length;
  const squeeze = new F64(NP), pressure = new F64(NP), felt = new F64(NP), impulse = new F64(NP), worked = new F64(NP), slid = new F64(NP), first = new F64(NP).fill(Infinity), drag = new F64(NP * 3);
  const fnSmooth = new F64(NP), ftSmooth = new F64(NP), peakNormalF = new F64(NP), peakShearF = new F64(NP), peakEffSkinF = new F64(NP), skinBrokenAt = new F64(NP).fill(Infinity), patchCollider = new Array(NP).fill(null);
  const sunk = new F64(n * 3), sunk3D = new F64(n * 4), touched = new F64(n).fill(Infinity);
  const jointSmoothF = new F64(n);

  const shapes = rods.map((r, i) => ({ a: F64.from(r.a, (c, k) => c - S[i].com[k]), b: F64.from(r.b, (c, k) => c - S[i].com[k]), r: r.r, far: Math.max(...[r.a, r.b].map((e) => Math.hypot(...e.map((c, k) => c - S[i].com[k])))) + r.r })), pairs = [], trunk = /Pelvis|Spine|Neck|Head/;
  for (let a = 0; a < n; a++) for (let b = a + 1; b < n; b++) { const p = S[a].name, r = S[b].name; if (S[b].parent === a || S[a].parent === b || S[a].parent === S[b].parent || (trunk.test(p) && trunk.test(r)) || (/UpperArm|Thigh/.test(r) && trunk.test(p) && p !== 'Head')) continue; pairs.push({ a, b, P: shapes[a], Q: shapes[b], slack: -1 }); }
  for (const arm of ['L_UpperArm', 'R_UpperArm']) { const b = INDEX[arm], s = shapes[b], low = { ...s, a: s.a.map((c, k) => c + 0.55 * (s.b[k] - c)) }; for (const part of ['Spine2', 'Spine1', 'Spine', 'Pelvis']) pairs.push({ a: INDEX[part], b, P: shapes[INDEX[part]], Q: low, slack: -1 }); }

  const frames = [], colliderFrames = [], first_ = ['L_Hand', 'R_Hand', 'L_Forearm', 'R_Forearm', 'Spine2'].map((k) => INDEX[k]);
  const hold_ = snag && { b: INDEX[snag.segment], r: F64.from(snag.at, (c, k) => c - S[INDEX[snag.segment]].com[k]) };
  const every = Math.max(1, Math.round(effectiveRate / saveRate));
  const saved = effectiveRate / every;
  const headIdx = INDEX.Head;
  const headPrevV = [v[headIdx * 3], v[headIdx * 3 + 1], v[headIdx * 3 + 2]];
  const headSmoothA = [0, 0, 0];
  let headPeakG = 0;
  let headSampleAccum = 0;
  const headAccelSamples = [];
  let anyContact = false;
  let simTime = 0;
  let stepCount = 0;
  let peakSystemForceN = 0;

  const saveFrame = () => {
    if (!recordFrames) return;
    const o = S[0].joint.map((c, k) => c - S[0].com[k]); swing(0, o, 0, A);
    frames.push({ p: [x[0] + A[0], x[1] + A[1], x[2] + A[2]], q: S.map((_, b) => [...q.subarray(b * 4, b * 4 + 4)]) });
    if (hasColliders) {
      colliderFrames.push(activeColliders.map((c) => ({
        id: c.id,
        position: [...c.position],
        velocity: [...c.velocity],
        yaw: c.yaw ?? 0,
        hit: c.hit,
      })));
    }
  };
  spin();
  saveFrame();

  const alphaSkin = Math.min(1, dt / 0.0020);
  const alphaBone = Math.min(1, dt / 0.0060);
  const alphaJoint = Math.min(1, dt / 0.0060);
  const alphaHead = Math.min(1, dt / 0.0025);
  const tmpDir = new F64(3);

  const recordPatchForce = (id, fn, ft, nx, ny, nz, t, sourceTag, softEff = Infinity) => {
    const anat = pointAnatDepth[id];
    const deepScale = softEff >= anat ? 1 : Math.max(0.15, softEff / anat);
    const fnDeep = fn * deepScale;
    const fnSkin = (points[id].deepTissueType === 'bone' || softEff >= anat) ? fn : fnDeep;

    fnSmooth[id] += (fnSkin - fnSmooth[id]) * alphaSkin;
    ftSmooth[id] += (ft - ftSmooth[id]) * alphaSkin;
    const eff = fnSmooth[id] + pointShearW[id] * ftSmooth[id];
    if (fnSmooth[id] > peakNormalF[id]) peakNormalF[id] = fnSmooth[id];
    if (ftSmooth[id] > peakShearF[id]) peakShearF[id] = ftSmooth[id];
    if (eff > peakEffSkinF[id]) {
      peakEffSkinF[id] = eff;
      patchCollider[id] = sourceTag;
    }
    if (eff >= pointMaxSkinF[id] && t < skinBrokenAt[id]) skinBrokenAt[id] = t;

    const bs = pointBone[id];
    if (bs) {
      bs.fx += fnDeep * nx; bs.fy += fnDeep * ny; bs.fz += fnDeep * nz; bs.sumMag += fnDeep;
      if (fnDeep > bs.peakPatchForce) {
        bs.peakPatchForce = fnDeep;
        bs.position = [...points[id].at];
        bs.normal = [...points[id].normal];
        bs.collider = sourceTag;
      }
    }
    const ms = pointMuscle[id];
    if (ms) {
      const fMag = Math.hypot(fnDeep, ft * 0.35);
      ms.fx += fnDeep * nx; ms.fy += fnDeep * ny; ms.fz += fnDeep * nz; ms.sumMag += fMag;
      ms.fatSum += points[id].fat * fMag;
      ms.fatWeight += fMag;
      if (fMag > ms.peakPatchForce) {
        ms.peakPatchForce = fMag;
        ms.position = [...points[id].at];
        ms.normal = [...points[id].normal];
        ms.collider = sourceTag;
      }
    }
    const ts = pointTendon[id];
    if (ts) {
      const fMag = Math.hypot(fnDeep, ft * 0.5);
      ts.fx += fnDeep * nx; ts.fy += fnDeep * ny; ts.fz += fnDeep * nz; ts.sumMag += fMag;
      if (fMag > ts.peakPatchForce) {
        ts.peakPatchForce = fMag;
        ts.position = [...points[id].at];
        ts.normal = [...points[id].normal];
        ts.collider = sourceTag;
      }
    }
  };

  /** Muscles of a joint pull towards the turn `goal`, with `k` of their strength. */
  const pull = (j, goal, k) => {
    const active = k * j.activeMul;
    if (active <= 1e-4) return;
    between(j.a, j.b, Q1);
    const X = -Q1[0], Y = -Q1[1], Z = -Q1[2], W = Q1[3], [a, b, c, d] = goal;
    let ex = d * X + a * W + b * Z - c * Y, ey = d * Y - a * Z + b * W + c * X, ez = d * Z + a * Y - b * X + c * W;
    const ew = d * W - a * X - b * Y - c * Z, l = Math.hypot(ex, ey, ez), h = l < 1e-9 ? 0 : (2 * Math.atan2(l, Math.abs(ew))) / l, s = ew < 0 ? -h : h;
    ex *= s; ey *= s; ez *= s;
    const size = Math.hypot(ex, ey, ez);
    const torqueMag = active * (j.leg ? grit : 1) * (size * j.k > j.most ? j.most : size * j.k);
    const f = torqueMag * dt / (size || 1);
    at[0] = ex * f; at[1] = ey * f; at[2] = ez * f;
    swing(j.a, at, 0, A); kick(j.b, 1, A[0], A[1], A[2]); kick(j.a, -1, A[0], A[1], A[2]);
    j.pullTorque += torqueMag;
    if (size > 1e-6) {
      tmpDir[0] = ex / size; tmpDir[1] = ey / size; tmpDir[2] = ez / size;
      swing(j.a, tmpDir, 0, D);
      j.pullAxis[0] = D[0]; j.pullAxis[1] = D[1]; j.pullAxis[2] = D[2];
    }
  };

  /** Skin of segment `b` against the floor. */
  const press = (b, t) => {
    const P = skin[b], ids = own[b], o = b * 9, i3 = b * 3, X = x[i3], Y = x[i3 + 1], Z = x[i3 + 2], r0 = R[o], r1 = R[o + 1], r2 = R[o + 2], r3 = R[o + 3], r4 = R[o + 4], r5 = R[o + 5], r6 = R[o + 6], r7 = R[o + 7], r8 = R[o + 8], m0 = M[o], m1 = M[o + 1], m2 = M[o + 2], m4 = M[o + 4], m5 = M[o + 5], m8 = M[o + 8], mass = im[b], bears = Math.max(1, 9 * mass);
    for (let k = 0, e = 0; k < ids.length; k++, e += 6) {
      const a = P[e], c = P[e + 1], d = P[e + 2], ry = r3 * a + r4 * c + r5 * d; if (Y + ry > 0.1) continue;
      const rx = r0 * a + r1 * c + r2 * d, rz = r6 * a + r7 * c + r8 * d, g = ground(X + rx, Z + rz), slope = g[1], ny = 1 / Math.sqrt(1 + slope * slope), nx = -slope * ny, deep = (g[0] - Y - ry) * ny;
      if (deep <= 0) continue;
      anyContact = true;
      if (deep - P[e + 4] > sunk[i3]) { sunk[i3] = deep - P[e + 4]; sunk[i3 + 1] = nx; sunk[i3 + 2] = ny; }
      const area = P[e + 3], soft = P[e + 4], sq = deep / soft, k0 = (TISSUE * area) / soft, lin = sq < FULL, F = lin ? (TISSUE * area * sq) / (1 - sq) : (TISSUE * area * FULL) / (1 - FULL) + (BONE_ / (1 - FULL) ** 2) * k0 * (deep - FULL * soft), stiff = (k0 * (lin ? 1 : BONE_)) / (lin ? (1 - sq) ** 2 : (1 - FULL) ** 2);
      let cx = -rz * ny, cy = rz * nx, cz = rx * ny - ry * nx, ux = m0 * cx + m1 * cy + m2 * cz, uy = m1 * cx + m4 * cy + m5 * cz, uz = m2 * cx + m5 * cy + m8 * cz, vx = v[i3] + w[i3 + 1] * rz - w[i3 + 2] * ry, vy = v[i3 + 1] + w[i3 + 2] * rx - w[i3] * rz, vz = v[i3 + 2] + w[i3] * ry - w[i3 + 1] * rx;
      const wn = mass + cx * ux + cy * uy + cz * uz, vn = vx * nx + vy * ny, jn = Math.min((dt * (F - stiff * dt * vn - F * SWALLOW * vn)) / (1 + wn * dt * (stiff * dt + F * SWALLOW)), (REBOUND * bears - vn) / wn); if (jn <= 0) continue;
      v[i3] += jn * mass * nx; v[i3 + 1] += jn * mass * ny; w[i3] += jn * ux; w[i3 + 1] += jn * uy; w[i3 + 2] += jn * uz;
      vx = v[i3] + w[i3 + 1] * rz - w[i3 + 2] * ry; vy = v[i3 + 1] + w[i3 + 2] * rx - w[i3] * rz; vz = v[i3 + 2] + w[i3] * ry - w[i3 + 1] * rx; const vn1 = vx * nx + vy * ny, id = ids[k]; let tx = vx - vn1 * nx, ty = vy - vn1 * ny, tz = vz; const vt = Math.sqrt(tx * tx + ty * ty + tz * tz);
      let jt = 0;
      if (vt > 1e-6) {
        tx /= vt; ty /= vt; tz /= vt; cx = ry * tz - rz * ty; cy = rz * tx - rx * tz; cz = rx * ty - ry * tx; ux = m0 * cx + m1 * cy + m2 * cz; uy = m1 * cx + m4 * cy + m5 * cz; uz = m2 * cx + m5 * cy + m8 * cz; const wt = mass + cx * ux + cy * uy + cz * uz; jt = Math.min(P[e + 5] * jn, vt / wt); v[i3] -= jt * mass * tx; v[i3 + 1] -= jt * mass * ty; v[i3 + 2] -= jt * mass * tz; w[i3] -= jt * ux; w[i3 + 1] -= jt * uy; w[i3 + 2] -= jt * uz;
        const work = (jt * (vt - 0.5 * jt * wt)) / area; worked[id] += work; if (vt > 0.03) slid[id] += vt * dt; drag[id * 3] += work * (r0 * tx + r3 * ty + r6 * tz); drag[id * 3 + 1] += work * (r1 * tx + r4 * ty + r7 * tz); drag[id * 3 + 2] += work * (r2 * tx + r5 * ty + r8 * tz);
      }
      const fn = jn / dt, ft = jt / dt;
      recordPatchForce(id, fn, ft, nx, ny, 0, t, 'floor', soft);
      squeeze[id] = Math.max(squeeze[id], Math.min(sq, 1)); felt[id] += (fn / area - felt[id]) * Math.min(1, dt / 0.002); pressure[id] = Math.max(pressure[id], felt[id]); impulse[id] += jn / area; if (t < first[id]) first[id] = t; if (t < touched[b]) touched[b] = t;
    }
  };

  /** Skin of segment `b` against moving/static 3D collider `col`. */
  const pressCollider = (b, col, t) => {
    const i3 = b * 3, X = x[i3], Y = x[i3 + 1], Z = x[i3 + 2];
    // Broadphase bounding sphere check
    const cy = Math.cos(col.yaw || 0), sy = Math.sin(col.yaw || 0);
    const lcx = col.localCenter[0], lcy = col.localCenter[1], lcz = col.localCenter[2];
    const bcx = col.position[0] + cy * lcx + sy * lcz;
    const bcy = col.position[1] + lcy;
    const bcz = col.position[2] - sy * lcx + cy * lcz;
    const maxD = reach[b] + col.boundRadius + 0.02;
    const bdx = X - bcx, bdy = Y - bcy, bdz = Z - bcz;
    if (bdx * bdx + bdy * bdy + bdz * bdz > maxD * maxD) return;

    const P = skin[b], ids = own[b], o = b * 9;
    const r0 = R[o], r1 = R[o + 1], r2 = R[o + 2], r3 = R[o + 3], r4 = R[o + 4], r5 = R[o + 5], r6 = R[o + 6], r7 = R[o + 7], r8 = R[o + 8];
    const m0 = M[o], m1 = M[o + 1], m2 = M[o + 2], m4 = M[o + 4], m5 = M[o + 5], m8 = M[o + 8];
    const mass = im[b], cInvM = col.invMass, isGrounded = Boolean(col.grounded), bears = Math.max(1, 9 * mass);
    const cvx = col.velocity[0], cvy = col.velocity[1], cvz = col.velocity[2];

    for (let k = 0, e = 0; k < ids.length; k++, e += 6) {
      const a = P[e], c = P[e + 1], d = P[e + 2];
      const rx = r0 * a + r1 * c + r2 * d, ry = r3 * a + r4 * c + r5 * d, rz = r6 * a + r7 * c + r8 * d;
      const hit = evaluateColliderSdf(col, X + rx, Y + ry, Z + rz);
      if (!hit) continue;
      anyContact = true;
      col.hit = true;
      const { deep, nx, ny, nz, compliance, friction, partName } = hit;
      const area = P[e + 3];
      const softSkin = P[e + 4] - TRACK;
      const softEff = softSkin + compliance;
      if (deep - softEff > sunk3D[b * 4]) {
        sunk3D[b * 4] = deep - softEff;
        sunk3D[b * 4 + 1] = nx;
        sunk3D[b * 4 + 2] = ny;
        sunk3D[b * 4 + 3] = nz;
      }

      const sq = deep / softEff;
      const sqSkin = Math.min(1, deep / Math.max(0.004, softSkin + compliance * 0.55));
      // Vehicle bumpers & hoods crumple progressively rather than slamming into a rigid wall
      const TISSUE_COLL = 2.6e4;
      const k0 = (TISSUE_COLL * area) / softEff;
      const BONE_COLL = 1.6;
      const lin = sq < FULL;
      const F = lin ? (TISSUE_COLL * area * sq) / (1 - sq) : (TISSUE_COLL * area * FULL) / (1 - FULL) + (BONE_COLL / (1 - FULL) ** 2) * k0 * (deep - FULL * softEff);
      const stiff = (k0 * (lin ? 1 : BONE_COLL)) / (lin ? (1 - sq) ** 2 : (1 - FULL) ** 2);

      const cx = ry * nz - rz * ny, cy_ = rz * nx - rx * nz, cz = rx * ny - ry * nx;
      const ux = m0 * cx + m1 * cy_ + m2 * cz, uy = m1 * cx + m4 * cy_ + m5 * cz, uz = m2 * cx + m5 * cy_ + m8 * cz;
      const rvx = v[i3] + w[i3 + 1] * rz - w[i3 + 2] * ry - cvx;
      const rvy = v[i3 + 1] + w[i3 + 2] * rx - w[i3] * rz - cvy;
      const rvz = v[i3 + 2] + w[i3] * ry - w[i3 + 1] * rx - cvz;
      const cInvMn = isGrounded ? cInvM * (nx * nx + nz * nz) : cInvM;
      const wn = mass + cInvMn + cx * ux + cy_ * uy + cz * uz;
      const vn = rvx * nx + rvy * ny + rvz * nz;
      const jn = Math.min((dt * (F - stiff * dt * vn - F * SWALLOW * vn)) / (1 + wn * dt * (stiff * dt + F * SWALLOW)), (REBOUND * bears - vn) / wn);
      if (jn <= 0) continue;

      v[i3] += jn * mass * nx; v[i3 + 1] += jn * mass * ny; v[i3 + 2] += jn * mass * nz;
      w[i3] += jn * ux; w[i3 + 1] += jn * uy; w[i3 + 2] += jn * uz;
      if (cInvM > 0) {
        col.velocity[0] -= jn * cInvM * nx;
        if (!isGrounded) col.velocity[1] -= jn * cInvM * ny;
        col.velocity[2] -= jn * cInvM * nz;
      }

      // Friction against collider surface
      const rvx1 = v[i3] + w[i3 + 1] * rz - w[i3 + 2] * ry - col.velocity[0];
      const rvy1 = v[i3 + 1] + w[i3 + 2] * rx - w[i3] * rz - col.velocity[1];
      const rvz1 = v[i3 + 2] + w[i3] * ry - w[i3 + 1] * rx - col.velocity[2];
      const vn1 = rvx1 * nx + rvy1 * ny + rvz1 * nz;
      let tx = rvx1 - vn1 * nx, ty = rvy1 - vn1 * ny, tz = rvz1 - vn1 * nz;
      const vt = Math.hypot(tx, ty, tz), id = ids[k];
      let jt = 0;
      if (vt > 1e-6) {
        tx /= vt; ty /= vt; tz /= vt;
        const tcx = ry * tz - rz * ty, tcy = rz * tx - rx * tz, tcz = rx * ty - ry * tx;
        const tux = m0 * tcx + m1 * tcy + m2 * tcz, tuy = m1 * tcx + m4 * tcy + m5 * tcz, tuz = m2 * tcx + m5 * tcy + m8 * tcz;
        const cInvMt = isGrounded ? cInvM * (tx * tx + tz * tz) : cInvM;
        const wt = mass + cInvMt + tcx * tux + tcy * tuy + tcz * tuz;
        const mu = Math.min(P[e + 5], friction ?? P[e + 5]);
        jt = Math.min(mu * jn, vt / wt);
        v[i3] -= jt * mass * tx; v[i3 + 1] -= jt * mass * ty; v[i3 + 2] -= jt * mass * tz;
        w[i3] -= jt * tux; w[i3 + 1] -= jt * tuy; w[i3 + 2] -= jt * tuz;
        if (cInvM > 0) {
          col.velocity[0] += jt * cInvM * tx;
          if (!isGrounded) col.velocity[1] += jt * cInvM * ty;
          col.velocity[2] += jt * cInvM * tz;
        }
        const work = (jt * (vt - 0.5 * jt * wt)) / area;
        worked[id] += work;
        if (vt > 0.03) slid[id] += vt * dt;
        drag[id * 3] += work * (r0 * tx + r3 * ty + r6 * tz);
        drag[id * 3 + 1] += work * (r1 * tx + r4 * ty + r7 * tz);
        drag[id * 3 + 2] += work * (r2 * tx + r5 * ty + r8 * tz);
      }

      const fn = jn / dt, ft = jt / dt;
      recordPatchForce(id, fn, ft, nx, ny, nz, t, partName, softEff);
      squeeze[id] = Math.max(squeeze[id], sqSkin);
      felt[id] += (fn / area - felt[id]) * Math.min(1, dt / 0.002);
      pressure[id] = Math.max(pressure[id], felt[id]);
      impulse[id] += jn / area;
      if (t < first[id]) first[id] = t;
      if (t < touched[b]) touched[b] = t;
    }
  };

  /** Both halves of a joint back together. Returns reaction impulse magnitude if requested. */
  const attach = (j, measure = false) => {
    const { a, b } = j; spinOne(a); spinOne(b); swing(a, j.ra, 0, A); swing(b, j.rb, 0, B);
    const gx = x[a * 3] + A[0] - x[b * 3] - B[0], gy = x[a * 3 + 1] + A[1] - x[b * 3 + 1] - B[1], gz = x[a * 3 + 2] + A[2] - x[b * 3 + 2] - B[2], m = im[a] + im[b];
    K.fill(0); K[0] = K[4] = K[8] = m;
    for (let e = 0; e < 2; e++) {
      const s = e ? b : a, r = e ? B : A, o = s * 9, X = r[0], Y = r[1], Z = r[2], m0 = M[o], m1 = M[o + 1], m2 = M[o + 2], m4 = M[o + 4], m5 = M[o + 5], m8 = M[o + 8];
      const a0 = m1 * Z - m2 * Y, a1 = m4 * Z - m5 * Y, a2 = m5 * Z - m8 * Y, b0 = m2 * X - m0 * Z, b1 = m5 * X - m1 * Z, b2 = m8 * X - m2 * Z, c0 = m0 * Y - m1 * X, c1 = m1 * Y - m4 * X, c2 = m2 * Y - m5 * X;
      K[0] += Z * a1 - Y * a2; K[1] += X * a2 - Z * a0; K[2] += Y * a0 - X * a1; K[3] += Z * b1 - Y * b2; K[4] += X * b2 - Z * b0; K[5] += Y * b0 - X * b1; K[6] += Z * c1 - Y * c2; K[7] += X * c2 - Z * c0; K[8] += Y * c0 - X * c1;
    }
    const k0 = K[0], k1 = K[1], k2 = K[2], k3 = K[3], k4 = K[4], k5 = K[5], k6 = K[6], k7 = K[7], k8 = K[8];
    const c0 = k4 * k8 - k5 * k7, c1 = k5 * k6 - k3 * k8, c2 = k3 * k7 - k4 * k6, d = 1 / (k0 * c0 + k1 * c1 + k2 * c2);
    const px = d * (c0 * gx + (k2 * k7 - k1 * k8) * gy + (k1 * k5 - k2 * k4) * gz);
    const py = d * (c1 * gx + (k0 * k8 - k2 * k6) * gy + (k2 * k3 - k0 * k5) * gz);
    const pz = d * (c2 * gx + (k1 * k6 - k0 * k7) * gy + (k0 * k4 - k1 * k3) * gz);
    push(b, 1, px, py, pz); twirl(b, 1, B[1] * pz - B[2] * py, B[2] * px - B[0] * pz, B[0] * py - B[1] * px);
    push(a, -1, px, py, pz); twirl(a, -1, A[1] * pz - A[2] * py, A[2] * px - A[0] * pz, A[0] * py - A[1] * px);
    if (measure && (anyContact || simTime > 0.015)) {
      const f = Math.hypot(px, py, pz) / (dt * dt);
      jointSmoothF[b] += (f - jointSmoothF[b]) * alphaJoint;
    }
  };

  /** Two limbs, or a limb and the body, out of each other. */
  const part = (c) => {
    const { a, b, P, Q: S_ } = c, dx = x[a * 3] - x[b * 3], dy = x[a * 3 + 1] - x[b * 3 + 1], dz = x[a * 3 + 2] - x[b * 3 + 2], far = P.far + S_.far; if (dx * dx + dy * dy + dz * dz > far * far) { if (c.slack < 0) c.slack = 0; return; }
    swing(a, P.a, 0, A); swing(a, P.b, 0, B); swing(b, S_.a, 0, C); swing(b, S_.b, 0, D); const ux = B[0] - A[0], uy = B[1] - A[1], uz = B[2] - A[2], sx = D[0] - C[0], sy = D[1] - C[1], sz = D[2] - C[2], rx = dx + A[0] - C[0], ry = dy + A[1] - C[1], rz = dz + A[2] - C[2], aa = ux * ux + uy * uy + uz * uz, ee = sx * sx + sy * sy + sz * sz, f = sx * rx + sy * ry + sz * rz, g = ux * rx + uy * ry + uz * rz, h = ux * sx + uy * sy + uz * sz, den = aa * ee - h * h;
    let s = den > 1e-9 ? clamp((h * f - g * ee) / den, 0, 1) : 0.5; const u = clamp((h * s + f) / ee, 0, 1); s = clamp((h * u - g) / aa, 0, 1); const ax = A[0] + ux * s, ay = A[1] + uy * s, az = A[2] + uz * s, bx = C[0] + sx * u, by = C[1] + sy * u, bz = C[2] + sz * u, ox = bx - dx - ax, oy = by - dy - ay, oz = bz - dz - az, dist = Math.sqrt(ox * ox + oy * oy + oz * oz);
    if (c.slack < 0) c.slack = Math.max(0, P.r + S_.r - dist); c.slack = Math.max(0, c.slack - 0.1 * dt); const over = P.r + S_.r - c.slack - dist; if (over <= 0 || dist < 1e-6) return;
    const nx = ox / dist, ny = oy / dist, nz = oz / dist, a1 = ay * nz - az * ny, a2 = az * nx - ax * nz, a3 = ax * ny - ay * nx, b1 = by * nz - bz * ny, b2 = bz * nx - bx * nz, b3 = bx * ny - by * nx, weigh = 1 / (im[a] + im[b] + ease_(a, a1, a2, a3) + ease_(b, b1, b2, b3)), l = weigh * Math.min(0.15 * over, 0.001), i = a * 3, k = b * 3; push(b, l, nx, ny, nz); twirl(b, l, b1, b2, b3); push(a, -l, nx, ny, nz); twirl(a, -l, a1, a2, a3);
    const on = (v[k] - v[i]) * nx + (v[k + 1] - v[i + 1]) * ny + (v[k + 2] - v[i + 2]) * nz + w[k] * b1 + w[k + 1] * b2 + w[k + 2] * b3 - w[i] * a1 - w[i + 1] * a2 - w[i + 2] * a3; if (on < 0) { const hit = -on * weigh; v[k] += hit * im[b] * nx; v[k + 1] += hit * im[b] * ny; v[k + 2] += hit * im[b] * nz; kick(b, hit, b1, b2, b3); v[i] -= hit * im[a] * nx; v[i + 1] -= hit * im[a] * ny; v[i + 2] -= hit * im[a] * nz; kick(a, -hit, a1, a2, a3); }
  };

  /** Apply tissue failure checks and dynamic ragdoll mechanical consequences at the end of a substep. */
  const evaluateTissueFailures = (t) => {
    const canMeasureLoad = anyContact || t > 0.015;

    // 1. Bones: max of smoothed net vector contact force and axialWeight * smoothed joint reaction force
    for (let i = 0; i < boneList.length; i++) {
      const bs = boneList[i];
      const rawContactF = Math.hypot(bs.fx, bs.fy, bs.fz);
      bs.smoothContactF += (rawContactF - bs.smoothContactF) * alphaBone;
      bs.fx = bs.fy = bs.fz = bs.sumMag = 0;

      let maxJointF = 0;
      if (canMeasureLoad) {
        for (const segName of bs.segments) {
          const idx = INDEX[segName];
          if (idx != null && jointSmoothF[idx] > maxJointF) maxJointF = jointSmoothF[idx];
        }
        // Shoulder girdle / clavicle also receives axial impact from the upper arm joint
        if (bs.id === 'left_clavicle') maxJointF = Math.max(maxJointF, jointSmoothF[INDEX.L_UpperArm]);
        if (bs.id === 'right_clavicle') maxJointF = Math.max(maxJointF, jointSmoothF[INDEX.R_UpperArm]);
      }
      bs.smoothJointF = maxJointF;

      if (bs.smoothContactF > bs.peakContactF) bs.peakContactF = bs.smoothContactF;
      if (bs.smoothJointF > bs.peakJointF) bs.peakJointF = bs.smoothJointF;

      const effBoneF = Math.max(bs.smoothContactF, bs.axialWeight * bs.smoothJointF);
      if (effBoneF > bs.peakForceN) {
        bs.peakForceN = effBoneF;
        if (effBoneF > peakSystemForceN) peakSystemForceN = effBoneF;
      }
      bs.loadRatio = bs.peakForceN / bs.maxForceN;

      if (!bs.broken && effBoneF >= bs.maxForceN) {
        bs.broken = true;
        bs.brokenAt = t;
        bs.mechanism = bs.smoothContactF >= bs.axialWeight * bs.smoothJointF ? 'direct_impact' : 'axial_overload';
        if (!bs.position) {
          const primary = S[INDEX[bs.segments[0]]];
          bs.position = [...primary.com];
          bs.normal = [0, 0, 1];
        }
        // Mechanical consequence: fractured limb loses muscle bracing and yields slightly at adjacent joint stop
        for (const segName of bs.segments) {
          const idx = INDEX[segName];
          if (idx == null) continue;
          if (!segBoneYielded[idx]) {
            segBoneYielded[idx] = 1;
            const j = jointBySeg[idx];
            if (j) {
              j.activeMul = 0;
              j.give *= 0.45;
              const widen = 14 * DEG;
              j.range = j.range.map(([lo, hi]) => [lo - widen, hi + widen]);
            }
          }
        }
      }
    }

    // 2. Tendons: joint restraint torque / momentArmM combined with superficial tendon crush force
    for (let i = 0; i < tendonList.length; i++) {
      const ts = tendonList[i];
      const rawTensileF = canMeasureLoad ? ts.substepTorque / ts.momentArmM : 0;
      const rawCrushF = Math.hypot(ts.fx, ts.fy, ts.fz);
      ts.substepTorque = 0;
      ts.fx = ts.fy = ts.fz = ts.sumMag = 0;

      ts.smoothTensileF += (rawTensileF - ts.smoothTensileF) * alphaJoint;
      ts.smoothCrushF += (rawCrushF - ts.smoothCrushF) * alphaBone;
      const effTendonF = Math.max(ts.smoothTensileF, ts.smoothCrushF);
      if (effTendonF > ts.peakForceN) {
        ts.peakForceN = effTendonF;
        if (effTendonF > peakSystemForceN) peakSystemForceN = effTendonF;
      }
      ts.loadRatio = ts.peakForceN / ts.maxForceN;

      if (!ts.broken && effTendonF >= ts.maxForceN) {
        ts.broken = true;
        ts.brokenAt = t;
        ts.mechanism = ts.smoothTensileF >= ts.smoothCrushF ? 'overextension_rupture' : 'blunt_crush';
        if (!ts.position) {
          const jIdx = INDEX[ts.joints[0]];
          ts.position = [...S[jIdx].joint];
          ts.normal = [0, 0, 1];
        }
        // Mechanical consequence: widen joint limits on the overloaded axes, drop active pull & 65% passive give
        if (!ts.widened) {
          ts.widened = true;
          const widen = ts.widenDeg * DEG;
          for (const jName of ts.joints) {
            const j = jointBySeg[INDEX[jName]];
            if (!j) continue;
            j.activeMul = 0;
            j.give = Math.min(j.give, j.baseGive * 0.35);
            for (const ax of ts.axes) {
              if (ax === 0 && ts.axisSide === 'hi') j.range[0][1] += widen;
              else if (ax === 0 && ts.axis0Side === 'lo') j.range[0][0] -= widen;
              else {
                j.range[ax][0] -= widen;
                j.range[ax][1] += widen;
              }
            }
          }
        }
      }
    }

    // 3. Muscles: blunt crush attenuated by subcutaneous fat vs eccentric tensile tear
    for (let i = 0; i < muscleList.length; i++) {
      const ms = muscleList[i];
      const avgFat = ms.fatWeight > 0 ? ms.fatSum / ms.fatWeight : 0.005;
      const rawCrushF = Math.hypot(ms.fx, ms.fy, ms.fz) / (1 + 10 * avgFat);
      const rawTensileF = ms.substepTensileF;
      ms.fx = ms.fy = ms.fz = ms.sumMag = 0;
      ms.fatSum = ms.fatWeight = 0;
      ms.substepTensileF = 0;

      ms.smoothCrushF += (rawCrushF - ms.smoothCrushF) * alphaBone;
      ms.smoothTensileF += (rawTensileF - ms.smoothTensileF) * alphaJoint;
      const effMuscleF = Math.max(ms.smoothCrushF, ms.smoothTensileF);
      if (effMuscleF > ms.peakForceN) {
        ms.peakForceN = effMuscleF;
        if (effMuscleF > peakSystemForceN) peakSystemForceN = effMuscleF;
      }
      ms.loadRatio = ms.peakForceN / ms.maxForceN;

      if (!ms.broken && effMuscleF >= ms.maxForceN) {
        ms.broken = true;
        ms.brokenAt = t;
        ms.mechanism = ms.smoothCrushF >= ms.smoothTensileF ? 'blunt_crush' : 'eccentric_tear';
        if (!ms.position) {
          const sIdx = INDEX[ms.segments[0]];
          ms.position = [...S[sIdx].com];
          ms.normal = [0, 0, 1];
        }
        // Mechanical consequence: torn/crushed muscle loses active strength & 40% passive resistance
        for (const jName of ms.joints) {
          const idx = INDEX[jName];
          const j = jointBySeg[idx];
          if (j && !segMuscleDamaged[idx]) {
            segMuscleDamaged[idx] = 1;
            j.activeMul = 0;
            j.give = Math.min(j.give, j.baseGive * 0.60);
          }
        }
      }
    }
  };

  /** Advance one internal substep `dt`. */
  const substep = () => {
    stepCount++;
    const t = stepCount * dt;
    simTime = t;

    // Move colliders (with braking deceleration after impact if configured)
    for (let c = 0; c < activeColliders.length; c++) {
      const col = activeColliders[c];
      if (col.brakeOnHit && col.hit && col.brakeDecel > 0) {
        const sp = Math.hypot(col.velocity[0], col.velocity[2]);
        if (sp > 1e-4) {
          const next = Math.max(0, sp - col.brakeDecel * dt);
          const scale = next / sp;
          col.velocity[0] *= scale;
          col.velocity[2] *= scale;
        }
      }
      col.position[0] += col.velocity[0] * dt;
      col.position[1] += col.velocity[1] * dt;
      col.position[2] += col.velocity[2] * dt;
      if (col.grounded) {
        const gY = ground(col.position[0], col.position[2])[0];
        if (col.position[1] < gY) col.position[1] = gY;
        if (col.velocity[1] < 0) col.velocity[1] = 0;
      }
    }

    for (let b = 0; b < n; b++) v[b * 3 + 1] -= G * dt;

    // Muscles: hold starting pose briefly, throw arms forward, relax whatever touches
    const hold = 1 - ease(0.02, 0.13, t), legs = 1 - ease(brace * 0.5, brace, t), throwing = reflex * ease(0.05, 0.16, t);
    if (stepCount % 12 === 0) {
      const lean = Math.acos(clamp(R[INDEX.Spine2 * 9 + 4], -1, 1)) / DEG;
      for (const j of joints) if (j.aim) j.wants = j.aim(lean);
    }
    let down = Infinity; for (const b of first_) down = Math.min(down, touched[b]);
    for (const j of joints) {
      j.pullTorque = 0;
      const hit = j.arm ? Math.min(touched[j.hand], touched[j.fore]) : Math.min(down, touched[j.b]);
      const tense = 1 - ease(0, 0.05, t - hit);
      const h = (j.leg ? legs : hold) * (j.leg ? 1 : tense);
      if (h > 1e-3) pull(j, j.ran, h);
      if (j.wants && throwing * tense > 1e-3) pull(j, j.wants, throwing * tense);
      if (j.pullTorque > 0) {
        const a3 = j.a * 3, b3 = j.b * 3;
        const relW = (w[b3] - w[a3]) * j.pullAxis[0] + (w[b3 + 1] - w[a3 + 1]) * j.pullAxis[1] + (w[b3 + 2] - w[a3 + 2]) * j.pullAxis[2];
        const eccentric = relW < 0 ? clamp(1 + (-relW) * 0.10, 1, 1.35) : 1;
        for (const ms of musclesByJointSeg[j.b]) {
          ms.substepTensileF = Math.max(ms.substepTensileF, (j.pullTorque * eccentric) / ms.momentArmM);
        }
        for (const ts of tendonsByJointSeg[j.b]) {
          if (ts.axis0Side === 'lo') continue;
          ts.substepTorque += j.pullTorque * 0.65;
        }
      }
    }

    // Tripping snag force
    if (hold_ && t < snag.until) {
      const { b, r } = hold_, i = b * 3, [dx, dy, dz] = snag.dir; swing(b, r, 0, A);
      const cx = A[1] * dz - A[2] * dy, cy = A[2] * dx - A[0] * dz, cz = A[0] * dy - A[1] * dx;
      const speed = v[i] * dx + v[i + 1] * dy + v[i + 2] * dz + w[i] * cx + w[i + 1] * cy + w[i + 2] * cz;
      const p = -clamp(speed / (im[b] + ease_(b, cx, cy, cz)), 0, snag.force * dt);
      v[i] += p * im[b] * dx; v[i + 1] += p * im[b] * dy; v[i + 2] += p * im[b] * dz; kick(b, p, cx, cy, cz);
    }

    sunk.fill(0);
    if (hasColliders) sunk3D.fill(0);
    for (let b = 0; b < n; b++) {
      if (x[b * 3 + 1] - reach[b] < 0.1) press(b, t);
      if (hasColliders) {
        for (let c = 0; c < activeColliders.length; c++) pressCollider(b, activeColliders[c], t);
      }
    }

    // Integrate positions & orientations, then solve ball-socket joint attachments
    x0.set(x); q0.set(q);
    for (let i = 0; i < n * 3; i++) x[i] += v[i] * dt;
    for (let b = 0; b < n; b++) {
      const i = b * 3, o = b * 4, h = 0.5 * dt, X = w[i] * h, Y = w[i + 1] * h, Z = w[i + 2] * h;
      const a = q[o], c = q[o + 1], e = q[o + 2], f = q[o + 3];
      const a1 = a + X * f + Y * e - Z * c, c1 = c + Y * f + Z * a - X * e, e1 = e + Z * f + X * c - Y * a, f1 = f - X * a - Y * c - Z * e;
      const l = 1 / Math.sqrt(a1 * a1 + c1 * c1 + e1 * e1 + f1 * f1);
      q[o] = a1 * l; q[o + 1] = c1 * l; q[o + 2] = e1 * l; q[o + 3] = f1 * l;
    }
    spin();
    for (let k = 0; k < chain.length; k++) attach(chain[k], k < joints.length);
    for (let i = 0; i < n * 3; i++) v[i] = (x[i] - x0[i]) / dt;
    for (let b = 0; b < n; b++) {
      const o = b * 4, i = b * 3, X = -q0[o], Y = -q0[o + 1], Z = -q0[o + 2], W = q0[o + 3];
      const a = q[o], c = q[o + 1], e = q[o + 2], f = q[o + 3], h = (f * W - a * X - c * Y - e * Z < 0 ? -2 : 2) / dt;
      w[i] = h * (f * X + a * W + c * Z - e * Y); w[i + 1] = h * (f * Y - a * Z + c * W + e * X); w[i + 2] = h * (f * Z + a * Y - c * X + e * W);
    }

    // Clamp extreme velocities only for high-energy safety (never reached in normal falls)
    if (hasColliders || maxRelSpeed > 10) {
      for (let b = 0; b < n; b++) {
        const i = b * 3;
        const vLen = Math.hypot(v[i], v[i + 1], v[i + 2]);
        if (vLen > 60) { const s = 60 / vLen; v[i] *= s; v[i + 1] *= s; v[i + 2] *= s; }
        const wLen = Math.hypot(w[i], w[i + 1], w[i + 2]);
        if (wLen > 120) { const s = 120 / wLen; w[i] *= s; w[i + 1] *= s; w[i + 2] *= s; }
      }
    }

    spin();
    // Joint range limits, self-collision, and anti-sink positional projection
    for (let again = 0; again < 2; again++) {
      for (const j of joints) {
        bend(j); past(j);
        for (let k = 0; k < 3; k++) {
          const over = beyond[k]; if (!over) continue;
          swing(k === 2 || (k && j.hinge) ? j.b : j.a, j.axes[k], 0, A);
          const X = A[0], Y = A[1], Z = A[2], a = j.a * 3, b = j.b * 3;
          const g = 1 / (ease_(j.a, X, Y, Z) + ease_(j.b, X, Y, Z));
          const on = (w[b] - w[a]) * X + (w[b + 1] - w[a + 1]) * Y + (w[b + 2] - w[a + 2]) * Z;
          const l = -g * clamp(0.4 * over, -0.05, 0.05);
          twirl(j.b, l, X, Y, Z); twirl(j.a, -l, X, Y, Z);
          if (on * over > 0) {
            kick(j.b, -on * g, X, Y, Z); kick(j.a, on * g, X, Y, Z);
            if (!again && (anyContact || t > 0.015)) {
              const torqueImp = 0.55 * Math.abs(on) * g / dt;
              for (const ts of tendonsByJointSeg[j.b]) {
                if (!ts.axes.includes(k)) continue;
                if (k === 0 && ts.axisSide === 'hi' && over <= 0) continue;
                if (k === 0 && ts.axis0Side === 'lo' && over >= 0) continue;
                ts.substepTorque += torqueImp;
              }
            }
          }
        }
      }
      if (!again) {
        for (const c of pairs) part(c);
        for (let b = 0; b < n; b++) {
          const d = Math.min(0.6 * sunk[b * 3], 0.004);
          if (d > 0) { x[b * 3] += d * sunk[b * 3 + 1]; x[b * 3 + 1] += d * sunk[b * 3 + 2]; }
          if (hasColliders) {
            const d3 = Math.min(0.6 * sunk3D[b * 4], 0.006);
            if (d3 > 0) {
              x[b * 3] += d3 * sunk3D[b * 4 + 1];
              x[b * 3 + 1] += d3 * sunk3D[b * 4 + 2];
              x[b * 3 + 2] += d3 * sunk3D[b * 4 + 3];
            }
          }
        }
      }
      spin();
      for (const j of chain) attach(j, false);
      spin();
    }

    // Passive joint damping
    for (const j of joints) {
      const a = j.a * 3, b = j.b * 3, dx = w[b] - w[a], dy = w[b + 1] - w[a + 1], dz = w[b + 2] - w[a + 2], s = Math.sqrt(dx * dx + dy * dy + dz * dz);
      if (s < 1e-6) continue;
      const nx = dx / s, ny = dy / s, nz = dz / s, k = j.give * dt * (ease_(j.a, nx, ny, nz) + ease_(j.b, nx, ny, nz)), l = (-s * j.give * dt) / (1 + k);
      kick(j.b, l, nx, ny, nz); kick(j.a, -l, nx, ny, nz);
    }

    // Proper head linear acceleration (dv/dt - g) smoothed at 1.5 ms for Peak g & HIC-15
    const hi3 = headIdx * 3;
    const ax = (v[hi3] - headPrevV[0]) / dt;
    const ay = (v[hi3 + 1] - headPrevV[1]) / dt + G;
    const az = (v[hi3 + 2] - headPrevV[2]) / dt;
    headPrevV[0] = v[hi3]; headPrevV[1] = v[hi3 + 1]; headPrevV[2] = v[hi3 + 2];
    headSmoothA[0] += (ax - headSmoothA[0]) * alphaHead;
    headSmoothA[1] += (ay - headSmoothA[1]) * alphaHead;
    headSmoothA[2] += (az - headSmoothA[2]) * alphaHead;
    const gMag = Math.hypot(headSmoothA[0], headSmoothA[1], headSmoothA[2]) / G;
    if (gMag > headPeakG) headPeakG = gMag;
    headSampleAccum += dt;
    if (headSampleAccum >= 0.001) {
      headSampleAccum -= 0.001;
      headAccelSamples.push(gMag);
    }

    evaluateTissueFailures(t);
    if (stepCount % every === 0) saveFrame();
  };

  const buildImpacts = () => points.map((p, i) => ({
    segment: S[p.seg].name,
    position: p.at,
    normal: p.normal,
    area: p.area,
    soft: p.soft,
    bony: p.bony,
    dermis: p.dermis,
    fat: p.fat,
    deepCode: p.deepCode,
    deepTissueType: p.deepTissueType,
    boneId: p.boneId,
    muscleId: p.muscleId,
    tendonId: p.tendonId,
    cover: p.cover,
    squeeze: squeeze[i],
    pressure: pressure[i],
    impulse: impulse[i],
    work: worked[i],
    slide: slid[i],
    first: first[i],
    drag: [...drag.subarray(i * 3, i * 3 + 3)],
    forceN: peakEffSkinF[i],
    normalForceN: peakNormalF[i],
    shearForceN: peakShearF[i],
    maxForceN: pointMaxSkinF[i],
    loadRatio: peakEffSkinF[i] / pointMaxSkinF[i],
    broken: skinBrokenAt[i] < Infinity,
    brokenAt: skinBrokenAt[i] < Infinity ? skinBrokenAt[i] : null,
    collider: patchCollider[i],
  })).filter((p) => p.first < Infinity);

  const buildTrauma = () => {
    const bones = Object.fromEntries(boneList.map((b) => [b.id, {
      id: b.id,
      label: b.label,
      side: b.side,
      anatomyTissues: b.anatomyTissues,
      maxForceN: b.maxForceN,
      peakForceN: b.peakForceN,
      peakContactForceN: b.peakContactF,
      peakJointForceN: b.peakJointF,
      loadRatio: b.loadRatio,
      broken: b.broken,
      brokenAt: b.brokenAt,
      mechanism: b.mechanism,
      position: b.position ? [...b.position] : null,
      normal: b.normal ? [...b.normal] : null,
      collider: b.collider,
    }]));

    const tendons = Object.fromEntries(tendonList.map((t) => [t.id, {
      id: t.id,
      label: t.label,
      side: t.side,
      anatomyTissues: t.anatomyTissues,
      maxForceN: t.maxForceN,
      peakForceN: t.peakForceN,
      loadRatio: t.loadRatio,
      broken: t.broken,
      brokenAt: t.brokenAt,
      mechanism: t.mechanism,
      position: t.position ? [...t.position] : null,
      normal: t.normal ? [...t.normal] : null,
      collider: t.collider,
    }]));

    const muscles = Object.fromEntries(muscleList.map((m) => [m.id, {
      id: m.id,
      label: m.label,
      side: m.side,
      anatomyTissues: m.anatomyTissues,
      maxForceN: m.maxForceN,
      peakForceN: m.peakForceN,
      loadRatio: m.loadRatio,
      broken: m.broken,
      brokenAt: m.brokenAt,
      mechanism: m.mechanism,
      position: m.position ? [...m.position] : null,
      normal: m.normal ? [...m.normal] : null,
      collider: m.collider,
    }]));

    let brokenSkinPatchCount = 0;
    for (let i = 0; i < NP; i++) if (skinBrokenAt[i] < Infinity) brokenSkinPatchCount++;
    const brokenBoneIds = boneList.filter((b) => b.broken).map((b) => b.id);
    const brokenTendonIds = tendonList.filter((t) => t.broken).map((t) => t.id);
    const brokenMuscleIds = muscleList.filter((m) => m.broken).map((m) => m.id);
    const legBoneBroken = ['left_femur', 'right_femur', 'left_tibia_fibula', 'right_tibia_fibula', 'left_foot_bones', 'right_foot_bones', 'pelvis'].some((id) => boneState[id]?.broken);
    const legTendonBroken = ['left_patellar_quad', 'right_patellar_quad', 'left_knee_stabilizers', 'right_knee_stabilizers', 'left_achilles', 'right_achilles', 'left_hamstring_tendon', 'right_hamstring_tendon'].some((id) => tendonState[id]?.broken);
    const armBroken = ['left_humerus', 'left_radius_ulna', 'right_humerus', 'right_radius_ulna', 'left_clavicle', 'right_clavicle'].some((id) => boneState[id]?.broken);

    const events = [];
    for (const b of boneList) if (b.broken) events.push({ time: b.brokenAt, category: 'bone', id: b.id, label: b.label, forceN: b.peakForceN, maxForceN: b.maxForceN, loadRatio: b.loadRatio, position: b.position ? [...b.position] : null, collider: b.collider });
    for (const t of tendonList) if (t.broken) events.push({ time: t.brokenAt, category: 'tendon', id: t.id, label: t.label, forceN: t.peakForceN, maxForceN: t.maxForceN, loadRatio: t.loadRatio, position: t.position ? [...t.position] : null, collider: t.collider });
    for (const m of muscleList) if (m.broken) events.push({ time: m.brokenAt, category: 'muscle', id: m.id, label: m.label, forceN: m.peakForceN, maxForceN: m.maxForceN, loadRatio: m.loadRatio, position: m.position ? [...m.position] : null, collider: m.collider });
    const peakSkinBySeg = new Map();
    for (let i = 0; i < NP; i++) {
      if (skinBrokenAt[i] < Infinity) {
        const segName = S[points[i].seg].name;
        const lr = peakEffSkinF[i] / pointMaxSkinF[i];
        const prev = peakSkinBySeg.get(segName);
        if (!prev || lr > prev.loadRatio) {
          peakSkinBySeg.set(segName, {
            time: skinBrokenAt[i],
            category: 'skin',
            id: `skin_${segName}`,
            label: `Skin: ${segName.replaceAll('_', ' ')}`,
            forceN: peakEffSkinF[i],
            maxForceN: pointMaxSkinF[i],
            loadRatio: lr,
            position: [...points[i].at],
            collider: patchCollider[i],
          });
        }
      }
    }
    for (const ev of peakSkinBySeg.values()) events.push(ev);
    events.sort((a, b) => a.time - b.time);

    return {
      bones,
      tendons,
      muscles,
      events,
      summary: {
        peakForceN: peakSystemForceN,
        headPeakG,
        hic15: computeHic15(headAccelSamples),
        brokenBoneCount: brokenBoneIds.length,
        brokenTendonCount: brokenTendonIds.length,
        brokenMuscleCount: brokenMuscleIds.length,
        brokenSkinPatchCount,
        brokenBoneIds,
        brokenTendonIds,
        brokenMuscleIds,
        functional: {
          canWalk: !legBoneBroken && !legTendonBroken,
          leftArmOk: !['left_humerus', 'left_radius_ulna', 'left_clavicle'].some((id) => boneState[id]?.broken) && !tendonState.left_shoulder_rotator?.broken,
          rightArmOk: !['right_humerus', 'right_radius_ulna', 'right_clavicle'].some((id) => boneState[id]?.broken) && !tendonState.right_shoulder_rotator?.broken,
          armsOk: !armBroken,
          conscious: headPeakG < 120 && !boneState.skull?.broken && !boneState.cervical_spine?.broken,
        },
      },
    };
  };

  return {
    body,
    rate: effectiveRate,
    saveRate: saved,
    get time() { return simTime; },
    get frames() { return frames; },
    get colliderFrames() { return colliderFrames; },
    step(seconds) {
      const steps = Math.max(0, Math.round(seconds * effectiveRate));
      for (let i = 0; i < steps; i++) substep();
      return simTime;
    },
    stepCount(count) {
      for (let i = 0; i < count; i++) substep();
      return simTime;
    },
    applyImpulse(segmentName, impulseNs, worldPoint = null) {
      const b = INDEX[segmentName];
      if (b == null) throw new RangeError(`Unknown segment "${segmentName}"`);
      const i3 = b * 3;
      const [ix, iy, iz] = impulseNs;
      v[i3] += ix * im[b];
      v[i3 + 1] += iy * im[b];
      v[i3 + 2] += iz * im[b];
      if (worldPoint) {
        const rx = worldPoint[0] - x[i3], ry = worldPoint[1] - x[i3 + 1], rz = worldPoint[2] - x[i3 + 2];
        kick(b, 1, ry * iz - rz * iy, rz * ix - rx * iz, rx * iy - ry * ix);
      }
      anyContact = true;
    },
    getColliderState(id) {
      const c = activeColliders.find((item) => item.id === id);
      return c ? { id: c.id, position: [...c.position], velocity: [...c.velocity], yaw: c.yaw ?? 0, hit: c.hit } : null;
    },
    getCurrentPose() {
      const o = S[0].joint.map((c, k) => c - S[0].com[k]);
      swing(0, o, 0, A);
      return { p: [x[0] + A[0], x[1] + A[1], x[2] + A[2]], q: S.map((_, b) => [...q.subarray(b * 4, b * 4 + 4)]) };
    },
    touched: () => Object.fromEntries(S.map((s, i) => [s.name, touched[i]])),
    impacts: buildImpacts,
    trauma: buildTrauma,
    /** Flexion, sideways and twist of every joint in one of the `frames`, with its limits (degrees). */
    bends(f) {
      const savedQ = q.slice();
      f.q.forEach((a, i) => q.set(a, i * 4));
      const out = joints.map((j) => {
        bend(j); past(j);
        return { name: S[j.b].name, now: [...now].map((a) => a / DEG), beyond: Math.max(...[...beyond].map(Math.abs)) / DEG, range: j.range.map((r) => r.map((a) => a / DEG)) };
      });
      q.set(savedQ);
      return out;
    },
    poseActor(actor) {
      const { character, root } = actor, by = character.human.byName, bone = (nm) => by[`Bip01_${nm}`];
      const collar = { L: bone('L_Clavicle').quaternion.toArray(), R: bone('R_Clavicle').quaternion.toArray() };
      const cur = this.getCurrentPose(), pelvis = new THREE.Vector3();
      character.group.position.set(0, 0, 0); character.group.quaternion.identity();
      bone('Pelvis').quaternion.identity();
      root.quaternion.fromArray(cur.q[0]); root.position.set(0, 0, 0); root.updateMatrixWorld(true);
      bone('Pelvis').getWorldPosition(pelvis);
      root.position.set(cur.p[0] - pelvis.x, cur.p[1] - pelvis.y, cur.p[2] - pelvis.z);
      S.forEach((s, idx) => {
        if (s.parent < 0) return;
        let up = cur.q[s.parent];
        if (kind(s.name) === 'UpperArm') up = mulQ(up, collar[s.name[0]]);
        bone(s.name).quaternion.fromArray(mulQ(conj(up), cur.q[idx])).normalize();
      });
      character.human.solve();
      root.updateMatrixWorld(true);
    },
  };
}

/**
 * Run a batch impact simulation (floor falls, car collisions, pendulums, drops).
 * Gives `{ frames, colliderFrames, saveRate, duration, touched, impacts, trauma, bends }`.
 */
export function simulateImpact(body, start, { duration = 3.4, ...options } = {}) {
  const world = createImpactWorld(body, start, options);
  const steps = Math.round(duration * world.rate);
  world.stepCount(steps);
  return {
    frames: world.frames,
    colliderFrames: world.colliderFrames,
    saveRate: world.saveRate,
    duration,
    touched: world.touched(),
    impacts: world.impacts(),
    trauma: world.trauma(),
    bends: world.bends,
  };
}

/** Backward-compatible alias for `simulateImpact`. */
export const simulateFall = simulateImpact;

/** Where every segment is and how it moves, `sample(d)` being asked to pose the actor `d` seconds from the start. */
export function startOf(actor, body, sample) {
  const by = actor.character.human.byName, bone = (n) => by[`Bip01_${n}`], h = 1 / 240, P = new THREE.Vector3(), Q = new THREE.Quaternion(), Z = new THREE.Vector3();
  const read = (d) => { sample(d); actor.root.updateMatrixWorld(true); return body.segments.map((s) => { bone(s.name).matrixWorld.decompose(P, Q, Z); const q = Q.toArray(), o = turn(q, s.com.map((c, k) => c - s.joint[k])), p = P.toArray(); return { p, q, x: p.map((c, k) => c + o[k]) }; }); };
  const was = read(-h), is = read(0);
  return { x: is.map((s) => s.x), q: is.map((s) => s.q), v: is.map((s, i) => s.x.map((c, k) => (c - was[i].x[k]) / h)), w: is.map((s, i) => logQ(mulQ(s.q, conj(was[i].q))).map((c) => c / h)), anchor: is.map((s, i) => { const a = body.segments[i].parent; return a < 0 ? null : turn(conj(is[a].q), s.p.map((c, k) => c - is[a].x[k])); }) };
}

/**
 * A fall or collision simulation bound directly to an actor.
 * `sampleBeforeTrip(d)` (or `sampleBefore`) poses the actor `d` seconds from the start (d <= 0).
 * Exposes `poseAt(seconds)`, `colliderAt(id, seconds)`, `impacts`, `trauma`, `touched`, and `body`.
 */
export function createRagdoll(actor, { people, sampleBeforeTrip, sampleBefore, strengthOptions = {}, ...options }) {
  const { character, root } = actor, by = character.human.byName, bone = (n) => by[`Bip01_${n}`];
  const body = measureBody(people, character, strengthOptions);
  const start = startOf(actor, body, sampleBeforeTrip ?? sampleBefore ?? (() => {}));
  const sim = simulateImpact(body, start, options);
  const loose = ['L_Clavicle', 'R_Clavicle', 'L_Toe0', 'R_Toe0'].map((n) => [bone(n), bone(n).quaternion.clone()]);
  const collar = { L: bone('L_Clavicle').quaternion.toArray(), R: bone('R_Clavicle').quaternion.toArray() };
  const pelvis = new THREE.Vector3(), a = new THREE.Quaternion(), b = new THREE.Quaternion();
  const { frames, colliderFrames, saveRate, touched } = sim;
  const duration = (frames.length - 1) / saveRate;
  return {
    ...sim,
    body,
    poseAt(seconds) {
      const f = clamp(seconds, 0, duration) * saveRate, i = Math.min(frames.length - 1, Math.floor(f)), k = Math.min(frames.length - 1, i + 1), u = f - i, A = frames[i], B = frames[k];
      const world = A.q.map((c, s) => a.fromArray(c).slerp(b.fromArray(B.q[s]), u).toArray());
      character.group.position.set(0, 0, 0); character.group.quaternion.identity(); bone('Pelvis').quaternion.identity(); root.quaternion.fromArray(world[0]); root.position.set(0, 0, 0); root.updateMatrixWorld(true);
      bone('Pelvis').getWorldPosition(pelvis); root.position.set(A.p[0] + (B.p[0] - A.p[0]) * u - pelvis.x, A.p[1] + (B.p[1] - A.p[1]) * u - pelvis.y, A.p[2] + (B.p[2] - A.p[2]) * u - pelvis.z);
      for (const [o, rest] of loose) o.quaternion.copy(rest);
      body.segments.forEach((s, n) => { if (s.parent < 0) return; let up = world[s.parent]; if (kind(s.name) === 'UpperArm') up = mulQ(up, collar[s.name[0]]); bone(s.name).quaternion.fromArray(mulQ(conj(up), world[n])).normalize(); });
      for (const [side, s] of [['left', 'L'], ['right', 'R']]) {
        const met = ease(-0.01, 0.12, seconds - touched[`${s}_Hand`]), out = ease(0.04, 0.2, seconds) * (1 - met), curl = 0.6 - 0.3 * ease(0, 0.15, seconds) - 0.22 * out;
        character.human.setHand(side, { curl: [curl * 0.8, curl, curl + 0.03, curl + 0.06, curl + 0.1], spread: 0.12 + 0.25 * out });
      }
      character.human.solve(); root.updateMatrixWorld(true);
    },
    colliderAt(id, seconds) {
      if (!colliderFrames.length) return null;
      const f = clamp(seconds, 0, duration) * saveRate, i = Math.min(colliderFrames.length - 1, Math.floor(f)), k = Math.min(colliderFrames.length - 1, i + 1), u = f - i;
      const ca = colliderFrames[i].find((c) => c.id === id);
      const cb = colliderFrames[k].find((c) => c.id === id) ?? ca;
      if (!ca) return null;
      return {
        id: ca.id,
        position: [0, 1, 2].map((c) => ca.position[c] + (cb.position[c] - ca.position[c]) * u),
        velocity: [0, 1, 2].map((c) => ca.velocity[c] + (cb.velocity[c] - ca.velocity[c]) * u),
        yaw: ca.yaw + (cb.yaw - ca.yaw) * u,
        hit: ca.hit || (u > 0.5 && cb.hit),
      };
    },
  };
}
