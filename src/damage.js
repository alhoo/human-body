// Hyper-realistic anatomical & dermatological skin damage system for generative `human-body` actors.
//
// Supports six distinct physiological lesion families in stationary 3D rest space (`vRestP` / `vRestN`)
// across both `head` and `body` meshes (crossing neck/collarbone seams with zero discontinuity) and
// portable to WebGPU TSL (`apps/game-client/src/render/cast/characterMaterials.ts`):
//
//   1. `bruise`        — Subcutaneous hematoma/ecchymosis: intact overlying epidermal pores, 3D soft-tissue
//                        swelling, irregular fascial capillary mottling, and 4-phase biochemical chromophore
//                        progression (oxy/deoxy-Hb crimson -> Tyndall purple-blue -> green biliverdin ->
//                        golden-yellow bilirubin outer ring) calibrated to epidermal melanin luminance.
//   2. `rash`          — Erythematous maculopapular / contact dermatitis: blotchy multi-island capillary
//                        flush with spared skin islands, 3D raised ~1.8 mm cellular papules/wheals, and
//                        dry flaky stratum-corneum micro-desquamation.
//   3. `mosquito_bite` — Triple Response of Lewis: microscopic ruby-crimson proboscis pinpoint inside a
//                        soft apical salivary blush, continuously convex lobulated edematous wheal dome
//                        (~4-9 mm, with stretched pores & translucent capillary blanching maturing into
//                        an erythematous urticarial papule), and blotchy axon-reflex flare.
//   4. `scratch`       — Multi-track (1-4 tracks) tapered curved dermal excoriations: sub-millimetre incised
//                        furrow, raised inflamed epidermal micro-lips with pale stratum-corneum micro-flakes,
//                        and wet arterial crimson blood progressing to beaded dark oxidized fibrin scab.
//   5. `light_wound`   — Superficial abrasion / graze: anisotropic directional scrape striations exposing
//                        unpigmented raw coral-crimson papillary dermis, ragged torn epidermal cuff, pinpoint
//                        petechial capillary bleeding droplets, and glistening serous exudate or eschar crust.
//   6. `flesh_wound`   — Deep parted fusiform laceration / open gash: dual-scale 3D recessed mesh cavity +
//                        sub-millimetre cut dermal cliff walls, swollen rolled wound margins, exposed dark-
//                        crimson vascularized subdermal fascicles, deep maroon venous clot pooling, cavity AO,
//                        and ultra-glossy wet blood/serous specular film.

import * as THREE from 'three';
import { clamp, computeNormals, noise3, rng, smoothstep } from './vendor/geometry.js';

export const MAX_DAMAGES = 32;
export const DAMAGE_TEX_WIDTH = 5;
export const DAMAGE_TEX_HEIGHT = MAX_DAMAGES;

export const DAMAGE_TYPE_IDS = Object.freeze({
  bruise: 1,
  rash: 2,
  mosquito_bite: 3,
  scratch: 4,
  light_wound: 5,
  flesh_wound: 6,
});

const TYPE_ALIASES = Object.freeze({
  bruise: 'bruise',
  bruises: 'bruise',
  contusion: 'bruise',
  hematoma: 'bruise',
  rash: 'rash',
  hives: 'rash',
  dermatitis: 'rash',
  mosquito_bite: 'mosquito_bite',
  mosquito_bites: 'mosquito_bite',
  mosquito: 'mosquito_bite',
  bite: 'mosquito_bite',
  scratch: 'scratch',
  scratches: 'scratch',
  claw: 'scratch',
  excoriation: 'scratch',
  light_wound: 'light_wound',
  light_wounds: 'light_wound',
  abrasion: 'light_wound',
  graze: 'light_wound',
  cut: 'light_wound',
  flesh_wound: 'flesh_wound',
  flesh_wounds: 'flesh_wound',
  laceration: 'flesh_wound',
  gash: 'flesh_wound',
  wound: 'flesh_wound',
});

export const DAMAGE_TYPES = Object.freeze({
  bruise: {
    id: 1,
    key: 'bruise',
    label: 'Bruise',
    radiusU: 0.030,
    radiusV: 0.022,
    severity: 0.80,
    healingHours: 240, // ~10 days full Hb -> biliverdin -> bilirubin cycle
    breachesEpidermis: false,
  },
  rash: {
    id: 2,
    key: 'rash',
    label: 'Rash',
    radiusU: 0.044,
    radiusV: 0.034,
    severity: 0.78,
    healingHours: 96,
    breachesEpidermis: false,
  },
  mosquito_bite: {
    id: 3,
    key: 'mosquito_bite',
    label: 'Mosquito bite',
    radiusU: 0.0135, // outer axon-reflex flare radius (~13.5 mm)
    radiusV: 0.0044, // raised blanched wheal radius (~4.4 mm)
    severity: 0.85,
    healingHours: 60,
    breachesEpidermis: false,
  },
  scratch: {
    id: 4,
    key: 'scratch',
    label: 'Scratch',
    radiusU: 0.032, // half-length (~64 mm total stroke)
    radiusV: 0.00062, // single-furrow half-width (~1.24 mm full furrow)
    severity: 0.85,
    tracks: 2,
    healingHours: 132,
    breachesEpidermis: true,
  },
  light_wound: {
    id: 5,
    key: 'light_wound',
    label: 'Light wound',
    radiusU: 0.021,
    radiusV: 0.014,
    severity: 0.82,
    healingHours: 156,
    breachesEpidermis: true,
  },
  flesh_wound: {
    id: 6,
    key: 'flesh_wound',
    label: 'Flesh wound',
    radiusU: 0.026, // half-length (~52 mm open laceration)
    radiusV: 0.0052, // half-gape (~10.4 mm parted dermal gash)
    severity: 0.90,
    healingHours: 360,
    breachesEpidermis: true,
  },
});

export function normalizeDamageType(type) {
  const key = String(type ?? 'bruise').trim().toLowerCase().replace(/[\s-]+/g, '_');
  const mapped = TYPE_ALIASES[key];
  if (!mapped) throw new RangeError(`Unknown damage type "${type}"`);
  return mapped;
}

// ---------------------------------------------------------------------------
// Deterministic JS Noise Helpers (matching NOISE_GLSL cgHash / cgNoise / cgFbm)
// ---------------------------------------------------------------------------

const fract = (x) => x - Math.floor(x);
const mix = (a, b, t) => a + (b - a) * t;

function cgHash3(px, py, pz) {
  let x = fract(px * 0.1031);
  let y = fract(py * 0.1030);
  let z = fract(pz * 0.0973);
  const d = x * (y + 33.33) + y * (z + 33.33) + z * (x + 33.33);
  x += d; y += d; z += d;
  return fract((x + y) * z);
}

function cgNoise3(px, py, pz) {
  const ix = Math.floor(px), iy = Math.floor(py), iz = Math.floor(pz);
  let fx = px - ix, fy = py - iy, fz = pz - iz;
  fx = fx * fx * (3 - 2 * fx);
  fy = fy * fy * (3 - 2 * fy);
  fz = fz * fz * (3 - 2 * fz);
  const h = (dx, dy, dz) => cgHash3(ix + dx, iy + dy, iz + dz);
  const z0 = mix(mix(h(0, 0, 0), h(1, 0, 0), fx), mix(h(0, 1, 0), h(1, 1, 0), fx), fy);
  const z1 = mix(mix(h(0, 0, 1), h(1, 0, 1), fx), mix(h(0, 1, 1), h(1, 1, 1), fx), fy);
  return mix(z0, z1, fz);
}

function cgFbm3(px, py, pz) {
  let v = 0, a = 0.5;
  let x = px, y = py, z = pz;
  for (let i = 0; i < 4; i++) {
    v += a * cgNoise3(x, y, z);
    x = x * 2.03 + 17.1;
    y = y * 2.03 + 17.1;
    z = z * 2.03 + 17.1;
    a *= 0.5;
  }
  return v;
}

function cellularPores3(px, py, pz) {
  const ix = Math.floor(px), iy = Math.floor(py), iz = Math.floor(pz);
  const fx = px - ix, fy = py - iy, fz = pz - iz;
  let dMin = 1.0;
  for (let dz = -1; dz <= 1; dz++) {
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const cx = ix + dx, cy = iy + dy, cz = iz + dz;
        const jx = cgHash3(cx, cy, cz);
        const jy = cgHash3(cx + 17.3, cy + 5.1, cz + 9.7);
        const jz = cgHash3(cx + 3.9, cy + 23.7, cz + 13.1);
        const rx = dx + 0.15 + 0.70 * jx - fx;
        const ry = dy + 0.15 + 0.70 * jy - fy;
        const rz = dz + 0.15 + 0.70 * jz - fz;
        const d2 = rx * rx + ry * ry + rz * rz;
        if (d2 < dMin) dMin = d2;
      }
    }
  }
  return Math.max(0.0, 1.0 - Math.sqrt(dMin) / 0.48) ** 1.70;
}

// ---------------------------------------------------------------------------
// Shared Empty Texture & Per-Character RGBA32F Lesion Table Texture
// ---------------------------------------------------------------------------

let _sharedEmptyDamageTex = null;

export function createDamageTexture(data = new Float32Array(DAMAGE_TEX_WIDTH * DAMAGE_TEX_HEIGHT * 4)) {
  const tex = new THREE.DataTexture(
    data,
    DAMAGE_TEX_WIDTH,
    DAMAGE_TEX_HEIGHT,
    THREE.RGBAFormat,
    THREE.FloatType,
  );
  tex.minFilter = THREE.NearestFilter;
  tex.magFilter = THREE.NearestFilter;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return tex;
}

export function getEmptyDamageTexture() {
  if (!_sharedEmptyDamageTex) {
    _sharedEmptyDamageTex = createDamageTexture();
    _sharedEmptyDamageTex.userData = { shared: true };
  }
  return _sharedEmptyDamageTex;
}

/**
 * Detect hidden internal face cavities (`mouth_sock` behind the lips/cheeks and deep orbital
 * conjunctival pockets) on the 32,520-vertex rest mesh so outer facial bruises, rashes, or wounds
 * never bleed onto internal oral or conjunctival triangles.
 */
export function computeInnerCavityMask(positions, faces, paint, rig) {
  const n = positions.length / 3;
  const mask = new Float32Array(n);
  const L = rig.landmarks;
  const mouthY = positions[L.mouth * 3 + 1];
  const chinY = positions[L.chin * 3 + 1];
  const topY = positions[L.top * 3 + 1];
  const H = topY - chinY;
  const s = H / 0.223 || 1;

  // Build front outer-face skin triangle set around mouth & eyes for +Z depth occlusion check
  const yLo = mouthY - 0.048 * s;
  const yHi = topY;
  const frontTris = [];
  for (let t = 0; t < faces.length; t += 3) {
    const a = faces[t], b = faces[t + 1], c = faces[t + 2];
    if (paint[a * 3 + 2] > 0 || paint[b * 3 + 2] > 0 || paint[c * 3 + 2] > 0) continue;
    const ay = positions[a * 3 + 1], by = positions[b * 3 + 1], cy = positions[c * 3 + 1];
    if (Math.max(ay, by, cy) < yLo || Math.min(ay, by, cy) > yHi) continue;
    const az = positions[a * 3 + 2], bz = positions[b * 3 + 2], cz = positions[c * 3 + 2];
    if (Math.max(az, bz, cz) < 0.03) continue;
    const ax = positions[a * 3], bx = positions[b * 3], cx = positions[c * 3];
    if (Math.min(Math.abs(ax), Math.abs(bx), Math.abs(cx)) > 0.068 * s) continue;
    frontTris.push([
      ax, ay, az, bx, by, bz, cx, cy, cz,
      Math.min(ax, bx, cx), Math.max(ax, bx, cx),
      Math.min(ay, by, cy), Math.max(ay, by, cy),
    ]);
  }

  const lipsSet = new Set(rig.lips);
  for (let v = 0; v < n; v++) {
    if (paint[v * 3 + 2] > 0) continue;
    const x = positions[v * 3], y = positions[v * 3 + 1], z = positions[v * 3 + 2];
    if (y < yLo || y > yHi || Math.abs(x) > 0.056 * s || z < 0.01) continue;
    if (lipsSet.has(v)) continue; // keep exposed vermilion lip skin outer-eligible
    let bestZ = -9;
    for (let i = 0; i < frontTris.length; i++) {
      const tr = frontTris[i];
      if (x < tr[9] || x > tr[10] || y < tr[11] || y > tr[12]) continue;
      const det = (tr[3] - tr[0]) * (tr[7] - tr[1]) - (tr[6] - tr[0]) * (tr[4] - tr[1]);
      if (Math.abs(det) < 1e-12) continue;
      const u = ((x - tr[0]) * (tr[7] - tr[1]) - (tr[6] - tr[0]) * (y - tr[1])) / det;
      if (u < -1e-5) continue;
      const w = ((tr[3] - tr[0]) * (y - tr[1]) - (x - tr[0]) * (tr[4] - tr[1])) / det;
      if (w < -1e-5 || u + w > 1 + 1e-5) continue;
      const tz = tr[2] + u * (tr[5] - tr[2]) + w * (tr[8] - tr[2]);
      if (tz > bestZ) bestZ = tz;
    }
    if (bestZ > -1 && bestZ - z > 0.0026 * s) {
      mask[v] = 1.0;
    }
  }
  return mask;
}

// ---------------------------------------------------------------------------
// Semantic Anatomical Regions (adapts automatically to any DNA stature/BMI/sex)
// ---------------------------------------------------------------------------

/**
 * Named anatomical placement descriptors:
 *   `seg`: [jointA, jointB, t] or landmark getter
 *   `dir`: outward ray direction [x, y, z] in rest pose (arms at 45 deg, +Z anterior, +X left)
 *   `axis`: default tangent orientation vector before applying user `angle`
 */
export const DAMAGE_REGIONS = Object.freeze({
  // Head & Neck
  forehead: { landmark: 'forehead', dir: [0.0, 0.22, 0.97], axis: [1, 0, 0] },
  left_temple: { landmark: 'left_temple', dir: [0.78, 0.14, 0.61], axis: [0, 1, -0.3] },
  right_temple: { landmark: 'right_temple', dir: [-0.78, 0.14, 0.61], axis: [0, 1, -0.3] },
  left_cheek: { landmark: 'left_cheek', dir: [0.56, -0.05, 0.83], axis: [0.55, -0.45, -0.35] },
  right_cheek: { landmark: 'right_cheek', dir: [-0.56, -0.05, 0.83], axis: [-0.55, -0.45, -0.35] },
  nose_bridge: { landmark: 'nose_bridge', dir: [0.0, 0.25, 0.97], axis: [1, 0, 0] },
  chin: { landmark: 'chin', dir: [0.0, -0.22, 0.97], axis: [1, 0, 0] },
  left_jaw: { landmark: 'left_jaw', dir: [0.74, -0.24, 0.63], axis: [0.35, 0.45, 0.82] },
  right_jaw: { landmark: 'right_jaw', dir: [-0.74, -0.24, 0.63], axis: [-0.35, 0.45, 0.82] },
  neck: { seg: ['neck', 'head', 0.34], dir: [0.38, 0.0, 0.92], axis: [0.25, 0.96, 0] },
  left_neck: { seg: ['neck', 'head', 0.36], dir: [0.84, 0.0, 0.54], axis: [0, 1, 0.15] },
  right_neck: { seg: ['neck', 'head', 0.36], dir: [-0.84, 0.0, 0.54], axis: [0, 1, 0.15] },
  nape: { seg: ['neck', 'head', 0.32], dir: [0.0, 0.05, -0.99], axis: [1, 0, 0] },

  // Torso
  chest: { seg: ['spine_2', 'spine_3', 0.68], dir: [0.0, 0.10, 0.99], axis: [1, 0.2, 0] },
  left_clavicle: { seg: ['spine_3', 'left_shoulder', 0.72], dir: [0.22, 0.42, 0.88], axis: [0.92, 0.18, -0.2] },
  right_clavicle: { seg: ['spine_3', 'right_shoulder', 0.72], dir: [-0.22, 0.42, 0.88], axis: [-0.92, 0.18, -0.2] },
  left_pectoral: { seg: ['spine_2', 'left_arm', 0.46], dir: [0.24, 0.08, 0.97], axis: [0.85, 0.35, -0.2] },
  right_pectoral: { seg: ['spine_2', 'right_arm', 0.46], dir: [-0.24, 0.08, 0.97], axis: [-0.85, 0.35, -0.2] },
  abdomen: { seg: ['hips', 'spine_2', 0.58], dir: [0.0, 0.0, 1.0], axis: [1, 0.15, 0] },
  left_flank: { seg: ['hips', 'spine_2', 0.62], dir: [0.86, 0.0, 0.51], axis: [0, 1, 0.25] },
  right_flank: { seg: ['hips', 'spine_2', 0.62], dir: [-0.86, 0.0, 0.51], axis: [0, 1, 0.25] },
  left_ribs: { seg: ['spine_1', 'spine_3', 0.52], dir: [0.78, 0.0, 0.62], axis: [-0.35, 0.35, 0.86] },
  right_ribs: { seg: ['spine_1', 'spine_3', 0.52], dir: [-0.78, 0.0, 0.62], axis: [0.35, 0.35, 0.86] },
  upper_back: { seg: ['spine_2', 'spine_3', 0.55], dir: [0.0, 0.12, -0.99], axis: [0.85, 0.52, 0] },
  lower_back: { seg: ['hips', 'spine_2', 0.52], dir: [0.0, 0.05, -1.0], axis: [1, 0.15, 0] },

  // Arms & Hands (rest pose arms hang outward & downward at ~45 deg)
  left_shoulder: { seg: ['left_shoulder', 'left_arm', 0.92], dir: [0.68, 0.60, 0.42], axis: [0.65, -0.68, 0.2] },
  right_shoulder: { seg: ['right_shoulder', 'right_arm', 0.92], dir: [-0.68, 0.60, 0.42], axis: [-0.65, -0.68, 0.2] },
  left_upper_arm: { seg: ['left_arm', 'left_elbow', 0.48], dir: [0.58, 0.46, 0.67], axis: 'bone' },
  right_upper_arm: { seg: ['right_arm', 'right_elbow', 0.48], dir: [-0.58, 0.46, 0.67], axis: 'bone' },
  left_elbow: { seg: ['left_arm', 'left_elbow', 0.98], dir: [0.42, -0.35, -0.84], axis: 'bone' },
  right_elbow: { seg: ['right_arm', 'right_elbow', 0.98], dir: [-0.42, -0.35, -0.84], axis: 'bone' },
  left_forearm: { seg: ['left_elbow', 'left_hand', 0.48], dir: [0.44, 0.52, 0.73], axis: 'bone' },
  right_forearm: { seg: ['right_elbow', 'right_hand', 0.48], dir: [-0.44, 0.52, 0.73], axis: 'bone' },
  left_inner_forearm: { seg: ['left_elbow', 'left_hand', 0.50], dir: [-0.38, -0.55, 0.74], axis: 'bone' },
  right_inner_forearm: { seg: ['right_elbow', 'right_hand', 0.50], dir: [0.38, -0.55, 0.74], axis: 'bone' },
  left_wrist: { seg: ['left_elbow', 'left_hand', 0.78], dir: [0.35, 0.62, 0.70], axis: 'bone' },
  right_wrist: { seg: ['right_elbow', 'right_hand', 0.78], dir: [-0.35, 0.62, 0.70], axis: 'bone' },
  left_hand: { seg: ['left_hand', 'left_hand_middle_1', 0.56], dir: [0.48, 0.78, 0.40], axis: 'bone', maxSpan: 0.022 },
  right_hand: { seg: ['right_hand', 'right_hand_middle_1', 0.56], dir: [-0.48, 0.78, 0.40], axis: 'bone', maxSpan: 0.022 },
  left_knuckles: { seg: ['left_hand', 'left_hand_middle_1', 0.95], dir: [0.50, 0.78, 0.36], axis: [0, 0, 1], maxSpan: 0.018 },
  right_knuckles: { seg: ['right_hand', 'right_hand_middle_1', 0.95], dir: [-0.50, 0.78, 0.36], axis: [0, 0, 1], maxSpan: 0.018 },

  // Legs & Feet
  left_thigh: { seg: ['left_leg', 'left_knee', 0.48], dir: [0.36, 0.05, 0.93], axis: 'bone' },
  right_thigh: { seg: ['right_leg', 'right_knee', 0.48], dir: [-0.36, 0.05, 0.93], axis: 'bone' },
  left_outer_thigh: { seg: ['left_leg', 'left_knee', 0.46], dir: [0.95, 0.0, 0.30], axis: 'bone' },
  right_outer_thigh: { seg: ['right_leg', 'right_knee', 0.46], dir: [-0.95, 0.0, 0.30], axis: 'bone' },
  left_knee: { seg: ['left_leg', 'left_knee', 0.98], dir: [0.10, 0.04, 0.99], axis: 'bone' },
  right_knee: { seg: ['right_leg', 'right_knee', 0.98], dir: [-0.10, 0.04, 0.99], axis: 'bone' },
  left_shin: { seg: ['left_knee', 'left_foot', 0.45], dir: [0.14, 0.05, 0.99], axis: 'bone' },
  right_shin: { seg: ['right_knee', 'right_foot', 0.45], dir: [-0.14, 0.05, 0.99], axis: 'bone' },
  left_calf: { seg: ['left_knee', 'left_foot', 0.42], dir: [0.12, 0.0, -0.99], axis: 'bone' },
  right_calf: { seg: ['right_knee', 'right_foot', 0.42], dir: [-0.12, 0.0, -0.99], axis: 'bone' },
  left_achilles: { seg: ['left_knee', 'left_foot', 0.88], dir: [0.02, 0.0, -1.0], axis: 'bone', maxSpan: 0.024 },
  right_achilles: { seg: ['right_knee', 'right_foot', 0.88], dir: [-0.02, 0.0, -1.0], axis: 'bone', maxSpan: 0.024 },
  left_ankle: { seg: ['left_knee', 'left_foot', 0.88], dir: [0.85, 0.05, 0.52], axis: 'bone', maxSpan: 0.022 },
  right_ankle: { seg: ['right_knee', 'right_foot', 0.88], dir: [-0.85, 0.05, 0.52], axis: 'bone', maxSpan: 0.022 },
  left_foot: { seg: ['left_foot', 'left_toe_base', 0.55], dir: [0.15, 0.86, 0.48], axis: 'bone', maxSpan: 0.022 },
  right_foot: { seg: ['right_foot', 'right_toe_base', 0.55], dir: [-0.15, 0.86, 0.48], axis: 'bone', maxSpan: 0.022 },
});

function buildTangentFrame(normal, hintAxis = [0, 1, 0], angleRad = 0) {
  let nx = normal[0], ny = normal[1], nz = normal[2];
  const nl = Math.hypot(nx, ny, nz) || 1;
  nx /= nl; ny /= nl; nz /= nl;

  let ax = hintAxis[0], ay = hintAxis[1], az = hintAxis[2];
  // Project hintAxis onto tangent plane perpendicular to n
  const dotNA = nx * ax + ny * ay + nz * az;
  ax -= dotNA * nx;
  ay -= dotNA * ny;
  az -= dotNA * nz;
  let al = Math.hypot(ax, ay, az);
  if (al < 1e-5) {
    // Fallback orthogonal axis
    const up = Math.abs(ny) < 0.9 ? [0, 1, 0] : [1, 0, 0];
    const d2 = nx * up[0] + ny * up[1] + nz * up[2];
    ax = up[0] - d2 * nx;
    ay = up[1] - d2 * ny;
    az = up[2] - d2 * nz;
    al = Math.hypot(ax, ay, az) || 1;
  }
  ax /= al; ay /= al; az /= al;

  // Bitangent b0 = n x a
  const bx0 = ny * az - nz * ay;
  const by0 = nz * ax - nx * az;
  const bz0 = nx * ay - ny * ax;

  const c = Math.cos(angleRad), s = Math.sin(angleRad);
  const tx = ax * c + bx0 * s;
  const ty = ay * c + by0 * s;
  const tz = az * c + bz0 * s;
  const bx = ny * tz - nz * ty;
  const by = nz * tx - nx * tz;
  const bz = nx * ty - ny * tx;

  return {
    normal: [nx, ny, nz],
    tangent: [tx, ty, tz],
    bitangent: [bx, by, bz],
  };
}

function rayTriangleHit(ox, oy, oz, dx, dy, dz, ax, ay, az, bx, by, bz, cx, cy, cz) {
  const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
  const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
  const px = dy * e2z - dz * e2y;
  const py = dz * e2x - dx * e2z;
  const pz = dx * e2y - dy * e2x;
  const det = e1x * px + e1y * py + e1z * pz;
  if (Math.abs(det) < 1e-11) return null;
  const inv = 1 / det;
  const tx = ox - ax, ty = oy - ay, tz = oz - az;
  const u = (tx * px + ty * py + tz * pz) * inv;
  if (u < -1e-5 || u > 1 + 1e-5) return null;
  const qx = ty * e1z - tz * e1y;
  const qy = tz * e1x - tx * e1z;
  const qz = tx * e1y - ty * e1x;
  const v = (dx * qx + dy * qy + dz * qz) * inv;
  if (v < -1e-5 || u + v > 1 + 1e-5) return null;
  const t = (e2x * qx + e2y * qy + e2z * qz) * inv;
  if (t < -0.005 || t > 0.34) return null;
  const nx = e1y * e2z - e1z * e2y;
  const ny = e1z * e2x - e1x * e2z;
  const nz = e1x * e2y - e1y * e2x;
  const nl = Math.hypot(nx, ny, nz) || 1;
  return {
    t,
    u: clamp(u, 0, 1),
    v: clamp(v, 0, 1),
    normal: [nx / nl, ny / nl, nz / nl],
  };
}

/**
 * Resolve a named anatomical region (`'left_forearm'`, `'right_cheek'`, `'left_knee'`, ...)
 * onto the exact outer skin surface of `character` in stationary rest space.
 */
export function resolveDamageRegion(people, character, regionName, {
  offsetAlong = 0,
  offsetAround = 0,
  angle = 0,
  innerMask = null,
} = {}) {
  const key = String(regionName ?? 'left_forearm').trim().toLowerCase().replace(/[\s-]+/g, '_');
  const spec = DAMAGE_REGIONS[key];
  if (!spec) throw new RangeError(`Unknown damage region "${regionName}"`);

  const { rig, faces, paint } = people;
  const P = character.damageBasePositions ?? character.rest.positions;
  const N = character.damageBaseNormals ?? character.rest.normals;
  const joints = character.rest.joints;
  const L = character.host.landmarks;
  const atJoint = (name) => joints[rig.joints.indexOf(name)];

  let ox = 0, oy = 1, oz = 0;
  let boneAxis = spec.axis === 'bone' ? [0, 1, 0] : [...(spec.axis ?? [0, 1, 0])];

  if (spec.seg) {
    const [jA, jB, tBase] = spec.seg;
    const a = atJoint(jA), b = atJoint(jB);
    const t = clamp(tBase + offsetAlong, 0.04, 0.96);
    ox = mix(a[0], b[0], t);
    oy = mix(a[1], b[1], t);
    oz = mix(a[2], b[2], t);
    const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
    const ul = Math.hypot(ux, uy, uz) || 1;
    if (spec.axis === 'bone') boneAxis = [ux / ul, uy / ul, uz / ul];
  } else if (spec.landmark) {
    const H = L.H || 0.223;
    const headC = L.center;
    if (spec.landmark === 'forehead') {
      ox = headC[0] + offsetAround * 0.025;
      oy = L.eyeY + 0.17 * H + offsetAlong * 0.016;
      oz = headC[2];
    } else if (spec.landmark === 'left_temple' || spec.landmark === 'right_temple') {
      const side = spec.landmark.startsWith('left') ? 1 : -1;
      ox = side * 0.022 * (H / 0.223);
      oy = L.eyeY + 0.07 * H + offsetAlong * 0.014;
      oz = headC[2] + 0.015;
    } else if (spec.landmark === 'left_cheek' || spec.landmark === 'right_cheek') {
      const side = spec.landmark.startsWith('left') ? 1 : -1;
      ox = side * 0.018 * (H / 0.223);
      oy = mix(L.mouthY, L.eyeY, 0.48) + offsetAlong * 0.014;
      oz = headC[2] + 0.025 + offsetAround * 0.012;
    } else if (spec.landmark === 'nose_bridge') {
      ox = L.nose[0] + offsetAround * 0.004;
      oy = mix(L.nose[1], L.eyeY, 0.46) + offsetAlong * 0.008;
      oz = headC[2] + 0.02;
    } else if (spec.landmark === 'chin') {
      ox = 0 + offsetAround * 0.010;
      oy = L.chinY + 0.055 * H + offsetAlong * 0.008;
      oz = headC[2] + 0.02;
    } else if (spec.landmark === 'left_jaw' || spec.landmark === 'right_jaw') {
      const side = spec.landmark.startsWith('left') ? 1 : -1;
      ox = side * 0.020 * (H / 0.223);
      oy = L.chinY + 0.11 * H + offsetAlong * 0.012;
      oz = headC[2] + 0.008 + offsetAround * 0.014;
    }
  }

  // Rotate outward ray direction slightly around boneAxis by `offsetAround` radians
  let [dx, dy, dz] = spec.dir;
  const dl = Math.hypot(dx, dy, dz) || 1;
  dx /= dl; dy /= dl; dz /= dl;
  if (Math.abs(offsetAround) > 1e-5 && spec.seg) {
    const [kx, ky, kz] = boneAxis;
    const c = Math.cos(offsetAround), s = Math.sin(offsetAround);
    const kDot = kx * dx + ky * dy + kz * dz;
    const cx = ky * dz - kz * dy, cy = kz * dx - kx * dz, cz = kx * dy - ky * dx;
    dx = dx * c + cx * s + kx * kDot * (1 - c);
    dy = dy * c + cy * s + ky * kDot * (1 - c);
    dz = dz * c + cz * s + kz * kDot * (1 - c);
  }

  // Cast ray outward from skeleton interior and choose outermost front-facing skin triangle hit
  // within the local limb/segment cylinder (max T = 0.24 m for torso, 0.14 m for limbs/head).
  const maxRayT = /^(chest|abdomen|left_flank|right_flank|left_ribs|right_ribs|upper_back|lower_back|left_pectoral|right_pectoral)$/.test(key)
    ? 0.25
    : 0.145;

  let bestHit = null;
  for (let t = 0; t < faces.length; t += 3) {
    const ia = faces[t], ib = faces[t + 1], ic = faces[t + 2];
    if (paint[ia * 3 + 2] > 0 || paint[ib * 3 + 2] > 0 || paint[ic * 3 + 2] > 0) continue;
    if (innerMask && (innerMask[ia] > 0.5 || innerMask[ib] > 0.5 || innerMask[ic] > 0.5)) continue;
    const ax = P[ia * 3], ay = P[ia * 3 + 1], az = P[ia * 3 + 2];
    if (Math.abs(ax - ox) > maxRayT + 0.05 || Math.abs(ay - oy) > maxRayT + 0.05 || Math.abs(az - oz) > maxRayT + 0.05) continue;
    const bx = P[ib * 3], by = P[ib * 3 + 1], bz = P[ib * 3 + 2];
    const cx = P[ic * 3], cy = P[ic * 3 + 1], cz = P[ic * 3 + 2];
    const hit = rayTriangleHit(ox, oy, oz, dx, dy, dz, ax, ay, az, bx, by, bz, cx, cy, cz);
    if (!hit || hit.t > maxRayT) continue;
    const facing = hit.normal[0] * dx + hit.normal[1] * dy + hit.normal[2] * dz;
    if (facing < 0.05) continue;
    if (!bestHit || hit.t > bestHit.t) {
      const w0 = 1 - hit.u - hit.v;
      const nx = w0 * N[ia * 3] + hit.u * N[ib * 3] + hit.v * N[ic * 3];
      const ny = w0 * N[ia * 3 + 1] + hit.u * N[ib * 3 + 1] + hit.v * N[ic * 3 + 1];
      const nz = w0 * N[ia * 3 + 2] + hit.u * N[ib * 3 + 2] + hit.v * N[ic * 3 + 2];
      bestHit = {
        t: hit.t,
        position: [ox + dx * hit.t, oy + dy * hit.t, oz + dz * hit.t],
        normal: [nx, ny, nz],
      };
    }
  }

  if (!bestHit) {
    // Fallback: closest outer-facing skin vertex along ray direction
    let bestScore = -1e9, bestV = 0;
    for (let v = 0; v < P.length / 3; v++) {
      if (paint[v * 3 + 2] > 0 || (innerMask && innerMask[v] > 0.5)) continue;
      const vx = P[v * 3] - ox, vy = P[v * 3 + 1] - oy, vz = P[v * 3 + 2] - oz;
      const dist = Math.hypot(vx, vy, vz);
      if (dist > maxRayT + 0.04) continue;
      const align = (vx * dx + vy * dy + vz * dz) / (dist || 1);
      const nAlign = N[v * 3] * dx + N[v * 3 + 1] * dy + N[v * 3 + 2] * dz;
      const score = align * 2.0 + nAlign - dist * 4.0;
      if (score > bestScore) { bestScore = score; bestV = v; }
    }
    bestHit = {
      position: [P[bestV * 3], P[bestV * 3 + 1], P[bestV * 3 + 2]],
      normal: [N[bestV * 3], N[bestV * 3 + 1], N[bestV * 3 + 2]],
    };
  }

  const frame = buildTangentFrame(bestHit.normal, boneAxis, angle);
  return {
    region: key,
    position: bestHit.position,
    ...frame,
    maxSpan: spec.maxSpan ?? null,
  };
}

// ---------------------------------------------------------------------------
// World-Space / Skinned Raycast Hit -> Stationary Rest-Space Solver
// ---------------------------------------------------------------------------

const _wA = new THREE.Vector3(), _wB = new THREE.Vector3(), _wC = new THREE.Vector3();
const _wP = new THREE.Vector3(), _bary = new THREE.Vector3();
const _e1 = new THREE.Vector3(), _e2 = new THREE.Vector3(), _tri = new THREE.Triangle();

function skinnedWorldVertex(mesh, idx, out) {
  if (typeof mesh.getVertexPosition === 'function') {
    mesh.getVertexPosition(idx, out);
  } else {
    out.fromBufferAttribute(mesh.geometry.getAttribute('position'), idx);
  }
  return out.applyMatrix4(mesh.matrixWorld);
}

/**
 * Map a Three.js `Raycaster` intersection (`{ object, face, point }`) or an arbitrary world-space
 * point (`{ point: [x, y, z], worldDirection?: [dx, dy, dz] }`) on a posed/moving `human-body`
 * character back into exact stationary rest-space `{ position, normal, tangent, bitangent }`.
 */
export function hitToRestSpace(character, hit, { angle = 0, worldDirection = null } = {}) {
  character.group.updateMatrixWorld(true);
  const candidates = [character.meshes?.head, character.meshes?.body].filter(Boolean);

  let mesh = hit?.object && candidates.includes(hit.object) ? hit.object : null;
  let face = hit?.face ?? null;
  const pt = hit?.point
    ? (Array.isArray(hit.point) ? _wP.fromArray(hit.point) : _wP.copy(hit.point))
    : _wP.set(0, 1, 0);

  if (!mesh || !face) {
    // Search closest posed skin triangle across head & body
    let bestD2 = Infinity;
    const closestTmp = new THREE.Vector3();
    for (const m of candidates) {
      const restNAttr = m.geometry.getAttribute('restNorm');
      const posAttr = m.geometry.getAttribute('position');
      const stride = Math.max(1, Math.floor(posAttr.count / 900));
      let nearV = 0, nearVD2 = Infinity;
      for (let v = 0; v < posAttr.count; v += stride) {
        if (restNAttr && restNAttr.getW(v) > 0.5) continue;
        skinnedWorldVertex(m, v, _wA);
        const d2 = _wA.distanceToSquared(pt);
        if (d2 < nearVD2) { nearVD2 = d2; nearV = v; }
      }
      // Refine over triangles near `nearV` in rest space
      const rp = m.geometry.getAttribute('restPos');
      const rx0 = rp.getX(nearV), ry0 = rp.getY(nearV), rz0 = rp.getZ(nearV);
      const idx = m.geometry.index.array;
      for (let t = 0; t < idx.length; t += 3) {
        const ia = idx[t], ib = idx[t + 1], ic = idx[t + 2];
        if (restNAttr && (restNAttr.getW(ia) > 0.5 || restNAttr.getW(ib) > 0.5 || restNAttr.getW(ic) > 0.5)) continue;
        if (
          Math.abs(rp.getX(ia) - rx0) > 0.14 ||
          Math.abs(rp.getY(ia) - ry0) > 0.14 ||
          Math.abs(rp.getZ(ia) - rz0) > 0.14
        ) continue;
        skinnedWorldVertex(m, ia, _wA);
        skinnedWorldVertex(m, ib, _wB);
        skinnedWorldVertex(m, ic, _wC);
        _tri.set(_wA, _wB, _wC);
        _tri.closestPointToPoint(pt, closestTmp);
        const d2 = closestTmp.distanceToSquared(pt);
        if (d2 < bestD2) {
          bestD2 = d2;
          mesh = m;
          face = { a: ia, b: ib, c: ic };
        }
      }
    }
  }

  if (!mesh || !face) throw new Error('Could not resolve hit onto character skin mesh');

  const { a, b, c } = face;
  skinnedWorldVertex(mesh, a, _wA);
  skinnedWorldVertex(mesh, b, _wB);
  skinnedWorldVertex(mesh, c, _wC);
  _tri.set(_wA, _wB, _wC);
  const clampedWorld = new THREE.Vector3();
  _tri.closestPointToPoint(pt, clampedWorld);
  THREE.Triangle.getBarycoord(clampedWorld, _wA, _wB, _wC, _bary);
  // Guard degenerate triangles
  if (!Number.isFinite(_bary.x + _bary.y + _bary.z)) _bary.set(1, 0, 0);
  const ba = clamp(_bary.x, 0, 1), bb = clamp(_bary.y, 0, 1), bc = clamp(_bary.z, 0, 1);
  const bSum = ba + bb + bc || 1;
  const wa = ba / bSum, wb = bb / bSum, wc = bc / bSum;

  const restPos = mesh.geometry.getAttribute('restPos');
  const restNorm = mesh.geometry.getAttribute('restNorm') ?? mesh.geometry.getAttribute('normal');
  const px = wa * restPos.getX(a) + wb * restPos.getX(b) + wc * restPos.getX(c);
  const py = wa * restPos.getY(a) + wb * restPos.getY(b) + wc * restPos.getY(c);
  const pz = wa * restPos.getZ(a) + wb * restPos.getZ(b) + wc * restPos.getZ(c);
  const nx = wa * restNorm.getX(a) + wb * restNorm.getX(b) + wc * restNorm.getX(c);
  const ny = wa * restNorm.getY(a) + wb * restNorm.getY(b) + wc * restNorm.getY(c);
  const nz = wa * restNorm.getZ(a) + wb * restNorm.getZ(b) + wc * restNorm.getZ(c);

  let hintAxis = [0, 1, 0];
  const dirSrc = worldDirection ?? hit?.worldDirection ?? null;
  if (dirSrc) {
    const wx = Array.isArray(dirSrc) ? dirSrc[0] : dirSrc.x;
    const wy = Array.isArray(dirSrc) ? dirSrc[1] : dirSrc.y;
    const wz = Array.isArray(dirSrc) ? dirSrc[2] : dirSrc.z;
    // Express worldDirection in the posed triangle edge basis (_e1, _e2) and map to rest edges!
    _e1.subVectors(_wB, _wA);
    _e2.subVectors(_wC, _wA);
    const g11 = _e1.dot(_e1), g12 = _e1.dot(_e2), g22 = _e2.dot(_e2);
    const b1 = _e1.x * wx + _e1.y * wy + _e1.z * wz;
    const b2 = _e2.x * wx + _e2.y * wy + _e2.z * wz;
    const det = g11 * g22 - g12 * g12;
    if (Math.abs(det) > 1e-12) {
      const s1 = (g22 * b1 - g12 * b2) / det;
      const s2 = (g11 * b2 - g12 * b1) / det;
      const r1x = restPos.getX(b) - restPos.getX(a), r1y = restPos.getY(b) - restPos.getY(a), r1z = restPos.getZ(b) - restPos.getZ(a);
      const r2x = restPos.getX(c) - restPos.getX(a), r2y = restPos.getY(c) - restPos.getY(a), r2z = restPos.getZ(c) - restPos.getZ(a);
      hintAxis = [s1 * r1x + s2 * r2x, s1 * r1y + s2 * r2y, s1 * r1z + s2 * r2z];
    }
  }

  return {
    mesh: mesh.name,
    position: [px, py, pz],
    ...buildTangentFrame([nx, ny, nz], hintAxis, angle),
  };
}

// ---------------------------------------------------------------------------
// Phase 3 Subsurface Anatomy Lookup (`model/subsurface.bin` -> dermis, fat, deep tissue, 3D fibre axis)
// ---------------------------------------------------------------------------

const DEEP_TISSUE_LABELS = Object.freeze({
  dermis: 'reticular dermis',
  subcutaneous_fat: 'subcutaneous adipose',
  muscle: 'skeletal muscle',
  aponeurosis: 'myotendinous fascia',
  tendon: 'tendon',
  bone: 'cortical bone',
  cartilage: 'articular cartilage',
  fibro_adipose: 'fibro-adipose tissue',
});

/**
 * Sample the Phase 3 BodyParts3D + GNM subsurface stratigraphy at a 3D rest-space skin location:
 *   - regional `dermisM` (metres)
 *   - BMI-scaled `fatM` (calibrated physical subcutaneous fat panniculus thickness in metres)
 *   - `deepCode`: `0..1` = skeletal muscle -> tendon blend, `2` = cortical bone, `3` = cartilage, `4` = fibro-adipose
 *   - `fibreAngleRad`: 3D anatomical muscle/tendon PCA fibre vector projected onto `(tangent, bitangent)`
 */
export function querySubsurfaceAt(people, character, position, tangent = [1, 0, 0], bitangent = [0, 1, 0]) {
  const bmi = character?.person?.bmi ?? character?.params?.bmi ?? 22.5;
  const bmiT = clamp((bmi - 20.5) / (32.5 - 20.5), -0.20, 1.65);
  const sub = people?.subsurface;
  const P = character?.damageBasePositions ?? character?.rest?.positions;
  const paint = people?.paint;

  if (sub && sub.byteLength >= 16 && P) {
    const dv = new DataView(sub.buffer, sub.byteOffset, sub.byteLength);
    const magic = String.fromCharCode(sub[0], sub[1], sub[2], sub[3]);
    const V = dv.getUint32(4, true);
    if (magic === 'HBS1' && V > 0 && P.length >= V * 3) {
      const isMale = (character?.params?.sex ?? character?.person?.sex) === 'male';
      const blockOffset = 8 + (isMale ? V * 8 : 0);

      let v0 = -1, v1 = -1, v2 = -1;
      let d0 = Infinity, d1 = Infinity, d2 = Infinity;
      const px = position[0], py = position[1], pz = position[2];
      for (let v = 0; v < V; v++) {
        if (paint && paint[v * 3 + 2] > 0) continue;
        const dx = P[v * 3] - px, dy = P[v * 3 + 1] - py, dz = P[v * 3 + 2] - pz;
        const d2v = dx * dx + dy * dy + dz * dz;
        if (d2v < d0) {
          d2 = d1; v2 = v1;
          d1 = d0; v1 = v0;
          d0 = d2v; v0 = v;
        } else if (d2v < d1) {
          d2 = d1; v2 = v1;
          d1 = d2v; v1 = v;
        } else if (d2v < d2) {
          d2 = d2v; v2 = v;
        }
      }

      if (v0 >= 0) {
        const verts = [v0, v1 >= 0 ? v1 : v0, v2 >= 0 ? v2 : v0];
        const dists = [Math.sqrt(d0), Math.sqrt(d1), Math.sqrt(d2)];
        const weights = dists.map((d) => 1 / (d + 0.0015));
        const wSum = weights[0] + weights[1] + weights[2];

        let dermisMm = 0, rawGapMm = 0;
        let maxTendonCode = -1, tendonVert = v0;
        for (let k = 0; k < 3; k++) {
          const w = weights[k] / wSum;
          const o = blockOffset + verts[k] * 8;
          dermisMm += w * (sub[o] * 0.1);
          const fatLeanMm = sub[o + 1] * 0.5;
          const fatGainMm = sub[o + 2] * 0.5;
          rawGapMm += w * Math.max(0.3, fatLeanMm + bmiT * fatGainMm);
          const c = sub[o + 3];
          if (c <= 100 && c > maxTendonCode && dists[k] < 0.022) {
            maxTendonCode = c;
            tendonVert = verts[k];
          }
        }

        const o0 = blockOffset + v0 * 8;
        let rawCode = sub[o0 + 3];
        let oFibre = o0;
        if (rawCode <= 100 && maxTendonCode > rawCode) {
          // Blend local tendon insertion smoothly across adjacent vertices at wrist/ankle junctions
          rawCode = Math.round(0.55 * rawCode + 0.45 * maxTendonCode);
          oFibre = blockOffset + tendonVert * 8;
        }
        const fx = ((sub[oFibre + 4] << 24) >> 24) / 127;
        const fy = ((sub[oFibre + 5] << 24) >> 24) / 127;
        const fz = ((sub[oFibre + 6] << 24) >> 24) / 127;
        const tissueId = sub[o0 + 7];

        // Torso/abdominal panniculus adiposus thickens strongly with BMI even as abdominal wall co-expands
        const isTorsoPanniculus = dermisMm >= 1.95 && Math.abs(px) < 0.22 && py > 0.78 && py < 1.38;
        if (isTorsoPanniculus && bmi > 20.5) {
          rawGapMm += (bmi - 20.5) * 1.45;
        }

        let deepCode = 0.0;
        let deepTissueType = 'muscle';
        if (rawCode === 200) {
          deepCode = 2.0;
          deepTissueType = 'bone';
        } else if (rawCode === 210) {
          deepCode = 3.0;
          deepTissueType = 'cartilage';
        } else if (rawCode === 220) {
          deepCode = 4.0;
          deepTissueType = 'fibro_adipose';
        } else {
          deepCode = clamp(rawCode / 100, 0, 1);
          deepTissueType = deepCode >= 0.48 ? 'tendon' : deepCode >= 0.20 ? 'aponeurosis' : 'muscle';
        }

        // Convert Phase 3 BodyParts3D shell clearance to physical subcutaneous adipose thickness (mm)
        let fatMm = rawGapMm <= 2.0
          ? rawGapMm * 0.45
          : 0.90 + Math.max(0, rawGapMm - 8.2) * 0.62;
        if (rawCode === 200) {
          fatMm *= 0.42; // thin cranial / pre-tibial / metacarpal periosteal subcutis
        } else if (rawCode === 210) {
          fatMm *= 0.50;
        } else if (rawCode <= 100 && deepCode > 0.15) {
          fatMm *= mix(1.0, 0.48, deepCode); // thin paratenon sheath over wrist & Achilles tendons
        }
        fatMm = clamp(fatMm, 0.25, 45.0);
        dermisMm = clamp(dermisMm, 0.8, 3.2);

        const fDotT = fx * tangent[0] + fy * tangent[1] + fz * tangent[2];
        const fDotB = fx * bitangent[0] + fy * bitangent[1] + fz * bitangent[2];
        const fibreAngleRad = (Math.abs(fDotT) + Math.abs(fDotB) > 1e-4)
          ? Math.atan2(fDotB, fDotT)
          : 0.0;

        return {
          dermisMm: +dermisMm.toFixed(3),
          fatMm: +fatMm.toFixed(3),
          dermisM: dermisMm * 0.001,
          fatM: fatMm * 0.001,
          deepCode,
          deepTissueType,
          deepTissueLabel: DEEP_TISSUE_LABELS[deepTissueType] ?? deepTissueType,
          rawCode,
          tissueId,
          fibre3D: [fx, fy, fz],
          fibreAngleRad,
        };
      }
    }
  }

  const fallbackFatMm = clamp(3.4 + Math.max(0, bmi - 21) * 0.5, 0.5, 32);
  return {
    dermisMm: 1.5,
    fatMm: +fallbackFatMm.toFixed(3),
    dermisM: 0.0015,
    fatM: fallbackFatMm * 0.001,
    deepCode: 0.0,
    deepTissueType: 'muscle',
    deepTissueLabel: 'skeletal muscle',
    rawCode: 0,
    tissueId: 0,
    fibre3D: [...tangent],
    fibreAngleRad: 0.0,
  };
}

function classifyExposedWoundTissue(entry) {
  if (entry.typeId !== 6 || !entry.subsurface) return null;
  const W = Math.max(0.0018, entry.radiusV);
  const contract = 1.0 - 0.58 * smoothstep(0.55, 1.0, entry.stage);
  const maxDepthM = (0.0022 + 0.0105 * (clamp(entry.severity, 0.05, 1.0) ** 1.15))
    * clamp(W / 0.0048, 0.65, 1.45) * contract;
  const { dermisM, fatM, deepTissueType } = entry.subsurface;
  let layer = deepTissueType;
  if (maxDepthM <= dermisM * 1.05) layer = 'dermis';
  else if (maxDepthM <= dermisM + fatM * 0.92) layer = 'subcutaneous_fat';
  return {
    layer,
    label: DEEP_TISSUE_LABELS[layer] ?? layer,
    maxDepthMm: +(maxDepthM * 1000).toFixed(2),
  };
}

// ---------------------------------------------------------------------------
// Lesion Bounding Radius & 3D Macro Soft-Tissue Vertex Deformation
// ---------------------------------------------------------------------------

export function computeLesionBoundRadius(lesion) {
  const { typeId, radiusU, radiusV } = lesion;
  if (typeId === 1) return Math.max(radiusU, radiusV) * 1.48; // bruise diffused bilirubin margin
  if (typeId === 2) return Math.max(radiusU, radiusV) * 1.45; // rash satellite papules
  if (typeId === 3) return Math.max(radiusU, radiusV * 2.8) * 1.38; // mosquito axon-reflex flare
  if (typeId === 4) {
    const tracks = Math.max(1, Math.min(4, Math.floor(lesion.seedAux)));
    const spanV = radiusV * 6.5 + (tracks - 1) * Math.max(radiusV * 5.2, 0.0036);
    return Math.hypot(radiusU * 1.22, spanV + 0.006);
  }
  if (typeId === 5) return Math.max(radiusU, radiusV) * 1.62; // light wound erythema halo
  return Math.hypot(radiusU * 1.48, Math.max(radiusV * 4.4, 0.016)); // flesh wound contusion halo
}

/**
 * Macro 3D vertex displacement (in metres along rest normal & lateral gape bitangent) for meshes:
 *   - `flesh_wound`: actual 3D parted dermal trough (-1.4 to -3.5 mm) + rolled swollen wound lips (+0.5 to +1.2 mm)
 *   - `bruise`: soft subcutaneous hematoma swelling (+0.4 to +1.5 mm when fresh, subsiding with stage)
 *   - `mosquito_bite`: tense intradermal edematous wheal dome (+0.32 to +0.68 mm)
 *   - `light_wound`: shallow abraded dermal bed (-0.22 mm) + mild peripheral edema
 *   - `rash` / `scratch`: subtle inflammatory dermal turgor (+0.08 to +0.20 mm)
 */
export function macroVertexDisplacement(lesions, px, py, pz, nx, ny, nz, innerMaskVal = 0) {
  if (innerMaskVal > 0.45 || !lesions.length) return [0, 0, 0];
  let dx = 0, dy = 0, dz = 0;

  for (let i = 0; i < lesions.length; i++) {
    const L = lesions[i];
    const rx = px - L.center[0], ry = py - L.center[1], rz = pz - L.center[2];
    const r2 = rx * rx + ry * ry + rz * rz;
    if (r2 > L.boundR * L.boundR) continue;

    const facing = smoothstep(-0.12, 0.28, nx * L.normal[0] + ny * L.normal[1] + nz * L.normal[2]);
    if (facing <= 1e-4) continue;

    const wN = rx * L.normal[0] + ry * L.normal[1] + rz * L.normal[2];
    const slabLim = clamp(L.boundR * 0.72, 0.0055, 0.036);
    const slab = 1.0 - smoothstep(slabLim * 0.65, slabLim, Math.abs(wN));
    const gate = facing * slab;
    if (gate <= 1e-4) continue;

    const u = rx * L.tangent[0] + ry * L.tangent[1] + rz * L.tangent[2];
    const v = rx * L.bitangent[0] + ry * L.bitangent[1] + rz * L.bitangent[2];
    const sev = L.severity;
    const stage = L.stage;

    if (L.typeId === 6) {
      // Flesh wound: asymmetric scalloped 3D recessed laceration cavity + buckled rolled dermal margins
      const s = u / Math.max(1e-4, L.radiusU);
      if (Math.abs(s) < 1.30) {
        const spindle = Math.max(0, 1 - s * s);
        const seed = fract(L.seedAux) * 100.0;
        const W = Math.max(0.0020, L.radiusV);
        const warpV = (cgFbm3(px * 38 + seed * 1.73, py * 38 + seed * 3.11, pz * 38 + seed * 5.37) - 0.47) * Math.min(W * 1.15, 0.0058);
        const vRel = v - warpV;
        const tearPos = 0.76 + 0.34 * cgFbm3(s * 3.4 + seed * 1.7, 1.7, seed) + 0.18 * cgNoise3(s * 9.2 + seed * 3.1, 4.3, seed);
        const tearNeg = 0.76 + 0.34 * cgFbm3(s * 3.1 + seed * 3.1 + 11.3, 8.2, seed) + 0.18 * cgNoise3(s * 8.7 + seed * 1.7 + 19.1, 2.9, seed);
        const flapCenter = (fract(seed * 0.417) - 0.5) * 0.75;
        const flapNotch = 0.24 * Math.exp(-(((s - flapCenter) / 0.23) ** 2));
        const sideMix = smoothstep(-W * 0.45, W * 0.45, vRel);
        const asymTear = mix(tearNeg, Math.max(0.38, tearPos - flapNotch), sideMix);
        const contract = 1.0 - 0.65 * smoothstep(0.55, 1.0, stage);
        const halfGape = W * (spindle ** 0.70) * asymTear * contract;
        const adLat = Math.abs(vRel);
        const cavity = halfGape > 1e-5
          ? Math.max(0, 1 - (adLat / (halfGape * 1.16)) ** 2) * spindle
          : 0;
        const buckle = 0.78 + 0.44 * cgNoise3(px * 185 + seed, py * 185 + seed * 2.1, pz * 185 + seed * 3.3);
        const lipPeak = halfGape * 1.28 + 0.0020;
        const lipRoll = Math.exp(-0.5 * ((adLat - lipPeak) / 0.0034) ** 2) * smoothstep(1.18, 0.12, Math.abs(s)) * buckle;
        const edema = Math.exp(-0.5 * (adLat / (halfGape * 2.6 + 0.007)) ** 2) * smoothstep(1.24, 0.18, Math.abs(s)) * (1 - 0.7 * stage);
        // Subtle bone-floor clamp so tibial/cranial wounds flatten against cortical bone
        const sub = L.subsurface;
        const maxVertDepthM = sub && sub.deepCode >= 1.5 && sub.deepCode < 2.5
          ? Math.min(0.0029, sub.dermisM + sub.fatM + 0.0005)
          : 0.0029;
        const h = (-maxVertDepthM * (cavity ** 0.78) * contract + (0.00095 * lipRoll + 0.00034 * edema) * (1 - 0.45 * stage)) * sev * gate;
        const gapePush = Math.sign(vRel || 1) * 0.00060 * lipRoll * sev * contract * gate;
        dx += L.normal[0] * h + L.bitangent[0] * gapePush;
        dy += L.normal[1] * h + L.bitangent[1] * gapePush;
        dz += L.normal[2] * h + L.bitangent[2] * gapePush;
      }
    } else if (L.typeId === 1) {
      // Bruise: subtle subcutaneous hematoma swelling when fresh
      const rn = Math.hypot(u / Math.max(1e-4, L.radiusU), v / Math.max(1e-4, L.radiusV));
      const swell = (1 - smoothstep(0.0, 1.05, rn)) * (1 - 0.82 * stage) * sev * gate;
      const h = 0.00125 * swell;
      dx += L.normal[0] * h; dy += L.normal[1] * h; dz += L.normal[2] * h;
    } else if (L.typeId === 3) {
      // Mosquito bite: broad gentle dermal edema pillow across neighboring vertices (sub-mm convex wheal dome is shaded per-pixel)
      const rWheal = Math.max(0.0022, Math.min(L.radiusU, L.radiusV)) * mix(1.0, 0.62, smoothstep(0.16, 0.68, stage));
      const q = Math.hypot(u, v) / (rWheal * 1.75);
      const dome = (Math.max(0, 1 - q * q) ** 1.8) * (1 - 0.62 * stage) * sev * gate;
      const h = 0.00032 * dome;
      dx += L.normal[0] * h; dy += L.normal[1] * h; dz += L.normal[2] * h;
    } else if (L.typeId === 5) {
      // Light wound: slight abraded recession
      const rn = Math.hypot(u / Math.max(1e-4, L.radiusU), v / Math.max(1e-4, L.radiusV));
      const bed = (1 - smoothstep(0.35, 1.0, rn)) * (1 - 0.5 * stage) * sev * gate;
      const h = -0.00022 * bed;
      dx += L.normal[0] * h; dy += L.normal[1] * h; dz += L.normal[2] * h;
    } else if (L.typeId === 2) {
      // Rash: mild inflammatory dermal turgor
      const rn = Math.hypot(u / Math.max(1e-4, L.radiusU), v / Math.max(1e-4, L.radiusV));
      const h = 0.00018 * (1 - smoothstep(0.25, 1.05, rn)) * (1 - 0.5 * stage) * sev * gate;
      dx += L.normal[0] * h; dy += L.normal[1] * h; dz += L.normal[2] * h;
    }
  }
  return [dx, dy, dz];
}

// ---------------------------------------------------------------------------
// Exact CPU Reference Evaluator (mirrors DAMAGE_SKIN_GLSL for queries & tests)
// ---------------------------------------------------------------------------

export function evaluateDamageAt(
  lesions,
  restP,
  restN,
  baseColorLinear = [0.52, 0.34, 0.25],
  baseSkinParam = [0.58, 0.22, 0.14, 0.30],
  { innerCavity = 0, pixFoot = 0.00015 } = {},
) {
  let r = baseColorLinear[0], g = baseColorLinear[1], b = baseColorLinear[2];
  let rough = baseSkinParam[0];
  let trans = baseSkinParam[1];
  let oil = baseSkinParam[2];
  let heightM = 0;
  let breach = 0;
  let specOcc = 1;
  let poreKeep = 1;

  if (innerCavity > 0.45 || !lesions.length) {
    return { color: [r, g, b], rough, trans, oil, heightM, breach, specOcc, poreKeep };
  }

  const px = restP[0], py = restP[1], pz = restP[2];
  const nl = Math.hypot(restN[0], restN[1], restN[2]) || 1;
  const nx = restN[0] / nl, ny = restN[1] / nl, nz = restN[2] / nl;
  const skinLum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  const melanin = 1.0 - smoothstep(0.04, 0.48, skinLum);

  for (let i = 0; i < lesions.length; i++) {
    const L = lesions[i];
    const dx = px - L.center[0], dy = py - L.center[1], dz = pz - L.center[2];
    if (dx * dx + dy * dy + dz * dz > L.boundR * L.boundR) continue;

    const facing = smoothstep(-0.12, 0.28, nx * L.normal[0] + ny * L.normal[1] + nz * L.normal[2]);
    const wN = dx * L.normal[0] + dy * L.normal[1] + dz * L.normal[2];
    const slabLim = clamp(L.boundR * 0.72, 0.0055, 0.036);
    const gate = facing * (1.0 - smoothstep(slabLim * 0.65, slabLim, Math.abs(wN))) * (1.0 - smoothstep(0.08, 0.45, innerCavity));
    if (gate <= 1e-4) continue;

    const u = dx * L.tangent[0] + dy * L.tangent[1] + dz * L.tangent[2];
    const v = dx * L.bitangent[0] + dy * L.bitangent[1] + dz * L.bitangent[2];
    const rU = Math.max(1e-4, L.radiusU);
    const rV = Math.max(1e-4, L.radiusV);
    const sev = clamp(L.severity, 0, 1) * gate;
    const stage = clamp(L.stage, 0, 1);
    const seed = fract(L.seedAux) * 100.0;
    const sx = seed * 1.73, sy = seed * 3.11, sz = seed * 5.37;

    const wbX = cgFbm3(px * 38 + sx, py * 38 + sy, pz * 38 + sz) - 0.47;
    const wbY = cgFbm3(px * 38 + sx + 19.3, py * 38 + sy + 19.3, pz * 38 + sz + 19.3) - 0.47;
    const wmX = cgNoise3(px * 115 + sx + 7.1, py * 115 + sy + 7.1, pz * 115 + sz + 7.1) - 0.5;
    const wmY = cgNoise3(px * 115 + sx + 29.7, py * 115 + sy + 29.7, pz * 115 + sz + 29.7) - 0.5;
    const wfX = cgNoise3(px * 310 + sx + 41.9, py * 310 + sy + 41.9, pz * 310 + sz + 41.9) - 0.5;
    const wfY = cgNoise3(px * 310 + sx + 53.3, py * 310 + sy + 53.3, pz * 310 + sz + 53.3) - 0.5;

    if (L.typeId === 1) {
      // 1. BRUISE: 4-phase oxy/deoxy-Hb -> biliverdin -> bilirubin subcutaneous chromophore absorption
      const qx = u / rU + wbX * 0.50 + wmX * 0.19 + wfX * 0.07;
      const qy = v / rV + wbY * 0.50 + wmY * 0.19 + wfY * 0.07;
      const rNorm = Math.hypot(qx, qy);
      const blotch = cgFbm3(px * 82 + sx * 2.1, py * 82 + sy * 2.1, pz * 82 + sz * 2.1);
      const speck = cgNoise3(px * 240 + sx + 11, py * 240 + sy + 11, pz * 240 + sz + 11);
      const mottle = 0.60 + 0.40 * smoothstep(0.20, 0.78, 0.65 * blotch + 0.35 * speck);
      const coreRad = mix(0.76, 0.36, stage);
      const core = smoothstep(coreRad, 0.04, rNorm + 0.16 * (blotch - 0.47)) * mottle;
      const mid = smoothstep(1.08, 0.25, rNorm - 0.20 * (blotch - 0.47)) * mottle;
      const ring = smoothstep(1.36, 0.52, rNorm - 0.16 * (blotch - 0.47)) * smoothstep(0.14, 0.62, rNorm);

      const wFresh = 1.0 - smoothstep(0.0, 0.28, stage);
      const wDeoxy = smoothstep(0.05, 0.26, stage) * (1.0 - smoothstep(0.42, 0.66, stage));
      const wGreen = smoothstep(0.34, 0.54, stage) * (1.0 - smoothstep(0.72, 0.94, stage));
      const wYellow = smoothstep(0.60, 0.84, stage);
      const resFade = 1.0 - 0.52 * smoothstep(0.84, 1.0, stage);

      const cFresh = [mix(0.52, 0.50, melanin), mix(0.20, 0.26, melanin), mix(0.27, 0.32, melanin)];
      const cDeoxy = [mix(0.32, 0.34, melanin), mix(0.21, 0.24, melanin), mix(0.54, 0.42, melanin)];
      const cGreen = [mix(0.56, 0.64, melanin), mix(0.76, 0.74, melanin), mix(0.34, 0.42, melanin)];
      const cYellow = [mix(0.96, 0.92, melanin), mix(0.82, 0.80, melanin), mix(0.38, 0.46, melanin)];

      const wCore = clamp((wFresh * 0.95 + wDeoxy * 1.0 + wGreen * 0.42) * core * sev * resFade, 0, 0.95);
      const coreTint = [
        (wFresh * cFresh[0] + (wDeoxy + 0.42 * wGreen + 1e-4) * cDeoxy[0]) / (wFresh + wDeoxy + 0.42 * wGreen + 1e-4),
        (wFresh * cFresh[1] + (wDeoxy + 0.42 * wGreen + 1e-4) * cDeoxy[1]) / (wFresh + wDeoxy + 0.42 * wGreen + 1e-4),
        (wFresh * cFresh[2] + (wDeoxy + 0.42 * wGreen + 1e-4) * cDeoxy[2]) / (wFresh + wDeoxy + 0.42 * wGreen + 1e-4),
      ];
      r *= mix(1, coreTint[0], wCore);
      g *= mix(1, coreTint[1], wCore);
      b *= mix(1, coreTint[2], wCore);

      const periphW = clamp((wFresh * 0.45 * mid + wDeoxy * 0.48 * mid + wGreen * 0.78 * Math.max(ring, mid * 0.6) + wYellow * 0.82 * Math.max(ring, mid * 0.75)) * sev * resFade, 0, 0.92);
      const pSum = wFresh * 0.45 + wDeoxy * 0.48 + wGreen * 0.85 + wYellow * 0.95 + 1e-4;
      const periphTint = [
        (wFresh * 0.45 * 0.84 + wDeoxy * 0.48 * 0.56 + wGreen * 0.85 * cGreen[0] + wYellow * 0.95 * cYellow[0]) / pSum,
        (wFresh * 0.45 * 0.48 + wDeoxy * 0.48 * 0.44 + wGreen * 0.85 * cGreen[1] + wYellow * 0.95 * cYellow[1]) / pSum,
        (wFresh * 0.45 * 0.50 + wDeoxy * 0.48 * 0.64 + wGreen * 0.85 * cGreen[2] + wYellow * 0.95 * cYellow[2]) / pSum,
      ];
      r *= mix(1, periphTint[0], periphW * (1 - 0.55 * core));
      g *= mix(1, periphTint[1], periphW * (1 - 0.55 * core));
      b *= mix(1, periphTint[2], periphW * (1 - 0.55 * core));

      const swell = smoothstep(0.98, 0.0, rNorm) * (1 - 0.80 * stage) * sev;
      heightM += 0.00048 * swell;
      rough = clamp(rough - 0.035 * swell, 0.14, 0.95);
      trans *= 1.0 - 0.38 * Math.max(wCore, periphW * 0.5);
    } else if (L.typeId === 2) {
      // 2. RASH: blotchy erythematous macules + 3D raised cellular papules + dry micro-desquamation
      const qx = u / rU + wbX * 0.62 + wmX * 0.26;
      const qy = v / rV + wbY * 0.62 + wmY * 0.26;
      const rNorm = Math.hypot(qx, qy);
      const env = 1.0 - smoothstep(0.38, 1.15, rNorm);
      const patchField = 0.54 * cgFbm3(px * 76 + sx, py * 76 + sy, pz * 76 + sz)
        + 0.46 * cgNoise3(px * 168 + sx + 8.4, py * 168 + sy + 8.4, pz * 168 + sz + 8.4);
      const macule = smoothstep(0.52 - 0.34 * env * sev, 0.68 - 0.22 * env * sev, patchField)
        * (1.0 - smoothstep(0.76, 1.34, rNorm));
      const pWx = px + wfX * 0.00055, pWy = py + wfY * 0.00055, pWz = pz + wmX * 0.00055;
      const papBroad = cellularPores3(pWx * 330 + sx, pWy * 330 + sy, pWz * 330 + sz) ** 1.65;
      const papFine = cellularPores3(pWx * 680 + sx + 4.2, pWy * 680 + sy + 4.2, pWz * 680 + sz + 4.2) ** 1.75;
      const papule = 0.62 * papBroad + 0.52 * papFine;
      const papuleAA = 1.0 - smoothstep(0.0008, 0.0024, pixFoot);
      const papuleMask = papule * smoothstep(0.34, 0.80, patchField) * (1.0 - smoothstep(0.35, 1.18, rNorm)) * sev;

      const eryR = mix(0.86, 0.72, melanin), eryG = mix(0.31, 0.34, melanin), eryB = mix(0.34, 0.38, melanin);
      const flush = clamp((macule * 0.80 + papuleMask * 0.50) * sev * (1 - 0.45 * stage), 0, 0.94);
      r *= mix(1, eryR, flush);
      g *= mix(1, eryG, flush);
      b *= mix(1, eryB, flush);

      // Subtle dry flaky stratum-corneum micro-scales (skin-relative so never chalky white in linear RGB)
      const flake = smoothstep(0.78, 0.92, cgNoise3(px * 1150 + sx, py * 1150 + sy, pz * 1150 + sz))
        * macule * (0.20 + 0.80 * stage) * papuleAA * sev;
      r = mix(r, Math.min(0.85, r * 1.22 + 0.025), flake * 0.30);
      g = mix(g, Math.min(0.80, g * 1.24 + 0.022), flake * 0.30);
      b = mix(b, Math.min(0.78, b * 1.24 + 0.022), flake * 0.30);

      heightM += (0.00046 * papuleMask + 0.00018 * macule * sev) * papuleAA;
      rough = clamp(rough + (0.12 * macule + 0.14 * flake) * sev, 0.14, 0.95);
      oil *= 1.0 - 0.55 * macule * sev;
    } else if (L.typeId === 3) {
      // 3. MOSQUITO BITE: blotchy axon-reflex flare + lobulated C^2 convex edematous wheal dome
      //    (acute translucent capillary blanching -> day-2 pink urticarial papule) + microscopic proboscis pinpoint
      const rWhealBase = Math.max(0.0022, Math.min(rU, rV));
      const papulePhase = smoothstep(0.16, 0.68, stage);
      const rWheal = rWhealBase * mix(1.0, 0.62, papulePhase);
      const rFlare = Math.max(rU, rWhealBase * 2.75) * mix(1.0, 0.68, papulePhase);

      // Subtle anatomical Langer-line oval anisotropy + zero-anchored urticarial pseudopod lobulation
      const anis = 0.83 + 0.13 * fract(seed * 0.371);
      const rEll = Math.hypot(u, v / anis);
      const invW = 1.0 / Math.max(0.0020, rWhealBase);
      const lobeMacro = cgFbm3(px * invW * 1.18 + sx, py * invW * 1.18 + sy, pz * invW * 1.18 + sz) - 0.47;
      const lobeMed = cgNoise3(px * invW * 2.55 + sx * 1.7 + 11.3, py * invW * 2.55 + sy * 1.7 + 11.3, pz * invW * 2.55 + sz * 1.7 + 11.3) - 0.5;
      const lobeFine = cgNoise3(px * invW * 5.10 + sx * 2.3 + 27.1, py * invW * 5.10 + sy * 2.3 + 27.1, pz * invW * 5.10 + sz * 2.3 + 27.1) - 0.5;
      const radialAnchor = smoothstep(0.0, rWheal * 0.55, rEll);
      const pseudoAmp = mix(1.0, 0.52, papulePhase);
      const qWheal = Math.max(0.0, rEll / rWheal + radialAnchor * pseudoAmp * (0.36 * lobeMacro + 0.19 * lobeMed + 0.07 * lobeFine));

      // Strictly convex C^2 dual-scale edematous dome (zero flat donut plateau!)
      const dBroad = clamp(1.0 - (qWheal / 1.26) ** 2, 0.0, 1.0);
      const dCrown = clamp(1.0 - (qWheal / 0.86) ** 2, 0.0, 1.0);
      const whealTime = 1.0 - 0.60 * smoothstep(0.10, 0.96, stage);
      const whealDome = (0.66 * (dBroad ** 1.55) + 0.34 * (dCrown ** 1.45)) * whealTime;

      // Cutaneous axon-reflex flare: continuous rosy halo near wheal, breaking into vascular blotches at outer edge
      const flareAnis = 0.88 + 0.10 * fract(seed * 0.613);
      const dFlareX = u + wbX * rFlare * 0.28 + wmX * rFlare * 0.14;
      const dFlareY = v * flareAnis + wbY * rFlare * 0.28 + wmY * rFlare * 0.14;
      const qFlare = Math.hypot(dFlareX, dFlareY) / Math.max(0.003, rFlare);
      const flareEnv = clamp(1.0 - smoothstep(0.14, 1.12, qFlare), 0.0, 1.0) ** 1.18;
      const vascPatch = 0.56 * cgFbm3(px * 135 + sx * 1.3, py * 135 + sy * 1.3, pz * 135 + sz * 1.3)
        + 0.44 * cgNoise3(px * 290 + sx + 6.7, py * 290 + sy + 6.7, pz * 290 + sz + 6.7);
      const outerBreakup = smoothstep(0.46, 1.02, qFlare);
      const mottFlare = mix(0.80 + 0.20 * vascPatch, 0.22 + 0.78 * smoothstep(0.26, 0.76, vascPatch), outerBreakup);
      const flareTime = (1.0 - 0.68 * smoothstep(0.12, 0.70, stage)) * (1.0 - 0.30 * stage);
      const flare = flareEnv * mottFlare * flareTime;

      // Acute intradermal fluid-pressure capillary blanching physically compresses dermal capillaries
      const blanchProf = clamp(1.0 - (qWheal / 1.02) ** 2, 0.0, 1.0) ** 1.18;
      const acuteBlanch = 1.0 - smoothstep(0.06, 0.48, stage);
      const wBlanch = clamp(blanchProf * acuteBlanch * sev, 0, 1);

      // Inflamed wheal-base collar + persistent subacute papular erythema (suppressed where edema compresses capillaries)
      const rimEry = smoothstep(0.32, 0.82, qWheal) * (1.0 - smoothstep(0.92, 1.40, qWheal));
      const bodyEry = (1.0 - smoothstep(0.35, 1.18, qWheal)) * mix(0.24, 0.90, papulePhase) * (1.0 - 0.55 * smoothstep(0.65, 1.0, stage));
      const rawEry = (flare * 0.92 + rimEry * 0.48 * whealTime + bodyEry * 0.72) * (1.0 - 0.86 * wBlanch);
      const eryTotal = clamp(rawEry * sev, 0, 1.15);
      const hemeStr = eryTotal * (1.0 - 0.46 * melanin);
      r *= Math.exp(-hemeStr * 0.09);
      g *= Math.exp(-hemeStr * 0.76);
      b *= Math.exp(-hemeStr * 0.70);

      const blanchR = Math.min(0.94, baseColorLinear[0] * mix(1.03, 1.06, melanin) + mix(0.015, 0.005, melanin));
      const blanchG = Math.min(0.88, baseColorLinear[1] * mix(1.06, 1.03, melanin) + mix(0.016, 0.002, melanin));
      const blanchB = Math.min(0.82, baseColorLinear[2] * mix(1.06, 1.01, melanin) + mix(0.014, 0.002, melanin));
      const blanchMix = wBlanch * mix(0.76, 0.38, melanin);
      r = mix(r, blanchR, blanchMix);
      g = mix(g, blanchG, blanchMix);
      b = mix(b, blanchB, blanchMix);

      // Soft apical salivary hyperemia blush (~0.80 mm) + microscopic feathered proboscis pinpoint (~0.22 mm)
      const punctR = Math.max(0.00022, pixFoot * 1.15);
      const punctAA = 1.0 - smoothstep(0.00055, 0.0020, pixFoot);
      const rPunct = Math.hypot(u + wfX * punctR * 0.30, v + wfY * punctR * 0.30);
      const rBlush = Math.max(0.00076, rWheal * 0.18);
      const apicalBlush = Math.exp(-((rPunct / rBlush) ** 2)) * (1.0 - 0.38 * stage) * sev;
      const blushHeme = apicalBlush * (0.42 - 0.18 * melanin);
      r *= Math.exp(-blushHeme * 0.08);
      g *= Math.exp(-blushHeme * 0.76);
      b *= Math.exp(-blushHeme * 0.72);

      const punctum = Math.exp(-((rPunct / punctR) ** 2)) * punctAA * (1.0 - 0.45 * smoothstep(0.72, 1.0, stage));
      const pW = clamp(punctum * sev, 0, 1);
      const punctHeme = pW * (0.86 - 0.30 * melanin);
      r *= Math.exp(-punctHeme * 0.56);
      g *= Math.exp(-punctHeme * 1.48);
      b *= Math.exp(-punctHeme * 1.42);
      breach = Math.max(breach, pW * 0.72);

      const rDimple = Math.max(0.00038, punctR * 1.65);
      const punctDimple = Math.exp(-((rPunct / rDimple) ** 2)) * punctAA * (1.0 - 0.50 * stage);
      const wDome = clamp(whealDome * sev, 0, 1);
      heightM += (0.00076 * whealDome - 0.000034 * punctDimple) * sev;
      rough = clamp(rough - 0.105 * wDome + 0.12 * pW, 0.14, 0.95);
      oil = clamp(oil + 0.052 * wDome * (1 - pW), 0.02, 0.65);
      trans = clamp(trans + 0.12 * wDome, 0.04, 1.0);
      poreKeep = Math.min(poreKeep, 1.0 - 0.78 * wDome);
    } else if (L.typeId === 4) {
      // 4. SCRATCH: C-infinity summed multi-track excoriation furrows (zero Voronoi midpoint kink!)
      const tracks = Math.max(1, Math.min(4, Math.floor(L.seedAux)));
      const hw = clamp(rV, 0.00028, 0.0018);
      const pitch = Math.max(hw * 5.2, 0.0036);
      const s = u / rU;
      if (Math.abs(s) < 1.24) {
        const bend = (wbY * 0.22 + 0.08 * Math.sin(s * 2.6 + seed)) * Math.min(rU * 0.18, 0.0075) + wfY * 0.00042;
        const wEff = Math.max(hw, pixFoot * 1.12);
        const aa = 1.0 - smoothstep(hw * 1.1, hw * 7.2, pixFoot);
        const pNoise = 0.72 + 0.28 * cgNoise3(px * 95 + sx, py * 95 + sy, pz * 95 + sz);
        let core = 0, lip = 0, flare = 0;
        for (let k = 0; k < 4; k++) {
          if (k >= tracks) break;
          const offIdx = k - 0.5 * (tracks - 1);
          const splay = 1.0 + 0.14 * s * Math.sin(seed + k * 1.7);
          const vTrack = offIdx * pitch * splay;
          const lenJit = 1.0 - 0.12 * Math.abs(offIdx);
          const sEff = Math.abs(s / lenJit);
          if (sEff > 1.14) continue;
          const dv = (v + bend) - vTrack;
          const dv2 = dv * dv;
          const pressure = smoothstep(1.04, 0.62, sEff) * pNoise;
          const trCore = Math.exp(-dv2 / (wEff * wEff)) * pressure;
          // Smooth Mexican-hat / difference-of-Gaussians inflamed lip (C-infinity everywhere, zero abs kink!)
          const trLip = Math.max(0, Math.exp(-dv2 / ((wEff * 2.35) ** 2)) - Math.exp(-dv2 / ((wEff * 1.25) ** 2))) * 1.65 * pressure;
          const trFlare = Math.exp(-dv2 / (Math.max(wEff * 6.0, 0.0030) ** 2)) * smoothstep(1.10, 0.48, sEff);
          core = Math.min(1.0, core + trCore);
          lip = Math.min(1.0, lip + trLip);
          flare = Math.max(flare, trFlare);
        }
        if (flare > 1e-4 || core > 1e-4) {
          const fW = clamp(flare * sev * (1 - 0.5 * stage) * 0.68, 0, 0.85);
          r *= mix(1, mix(0.88, 0.74, melanin), fW);
          g *= mix(1, mix(0.38, 0.40, melanin), fW);
          b *= mix(1, mix(0.40, 0.43, melanin), fW);

          // Subtle disrupted stratum-corneum micro-desquamation right on the torn lip
          const flake = smoothstep(0.76, 0.93, cgNoise3(px * 1450 + sx, py * 1450 + sy, pz * 1450 + sz)) * lip * aa * sev;
          r = mix(r, Math.min(0.82, r * 1.16 + 0.015), flake * 0.24);
          g = mix(g, Math.min(0.76, g * 1.16 + 0.012), flake * 0.24);
          b = mix(b, Math.min(0.74, b * 1.16 + 0.012), flake * 0.24);

          const bead = 0.64 + 0.36 * cgNoise3(px * 580 + sx, py * 580 + sy, pz * 580 + sz);
          const cutMask = clamp(core * sev * (0.78 + 0.42 * aa), 0, 1);
          const wWet = 1.0 - smoothstep(0.08, 0.38, stage);
          const wScab = smoothstep(0.18, 0.45, stage) * (1.0 - smoothstep(0.76, 0.96, stage));
          const wScar = smoothstep(0.74, 0.98, stage);

          const furrowR = wWet * 0.28 + wScab * 0.12 * (0.7 + 0.6 * bead) + wScar * 0.60;
          const furrowG = wWet * 0.020 + wScab * 0.022 * (0.7 + 0.5 * bead) + wScar * 0.31;
          const furrowB = wWet * 0.024 + wScab * 0.018 * (0.7 + 0.5 * bead) + wScar * 0.33;
          r = mix(r, furrowR, cutMask);
          g = mix(g, furrowG, cutMask);
          b = mix(b, furrowB, cutMask);
          breach = Math.max(breach, cutMask);

          heightM += (-0.00030 * core * aa * (1 - 0.55 * wScar) + 0.000095 * lip * aa * (1 - 0.6 * stage)) * sev;
          const targetRough = wWet * 0.19 + wScab * 0.80 + wScar * 0.52;
          const targetOil = wWet * 0.50 + wScab * 0.04 + wScar * 0.16;
          rough = clamp(mix(rough, targetRough, cutMask), 0.14, 0.95);
          oil = clamp(mix(oil, targetOil, cutMask), 0.02, 0.65);
        }
      }
    } else if (L.typeId === 5) {
      // 5. LIGHT WOUND: directional epidermal abrasion / graze + raw papillary dermis + petechiae
      const qx = u / rU + wbX * 0.40 + wmX * 0.22 + wfX * 0.10;
      const qy = v / rV + wbY * 0.40 + wmY * 0.22 + wfY * 0.10;
      const rPatch = Math.hypot(qx, qy);
      const vStri = v + wmY * 0.0009;
      const stri = 0.55 * cgNoise3(u * 65 + sx, vStri * 1250 + sy, seed * 3.1)
        + 0.45 * cgNoise3(u * 110 + sx + 5, vStri * 2400 + sy + 5, seed * 7.7);
      const aa = 1.0 - smoothstep(0.00035, 0.0018, pixFoot);

      const halo = (1.0 - smoothstep(0.65, 1.52, rPatch)) * (1.0 - 0.55 * stage);
      r *= mix(1, mix(0.90, 0.72, melanin), halo * sev * 0.65);
      g *= mix(1, mix(0.46, 0.42, melanin), halo * sev * 0.65);
      b *= mix(1, mix(0.48, 0.46, melanin), halo * sev * 0.65);

      const denude = smoothstep(1.04, 0.46, rPatch - 0.34 * (stri - 0.5));
      const rawMask = clamp(denude * sev, 0, 1);
      const cuff = denude * (1.0 - denude) * 4.0 * smoothstep(0.36, 0.76, cgNoise3(px * 820 + sx, py * 820 + sy, pz * 820 + sz));

      const petechiae = cellularPores3(px * 860 + sx, py * 860 + sy, pz * 860 + sz) * smoothstep(0.42, 0.84, stri);
      const gougeBlood = smoothstep(0.58, 0.86, stri);
      const wWet = 1.0 - smoothstep(0.10, 0.42, stage);
      const wCrust = smoothstep(0.22, 0.55, stage) * (1.0 - smoothstep(0.80, 0.98, stage));
      const wHeal = smoothstep(0.76, 1.0, stage);

      // Unpigmented raw coral-crimson papillary dermis + petechial capillary droplets + crust plates
      let bedR = mix(0.52, 0.20, clamp(gougeBlood * 0.65 + petechiae * 0.80, 0, 1));
      let bedG = mix(0.135, 0.020, clamp(gougeBlood * 0.65 + petechiae * 0.80, 0, 1));
      let bedB = mix(0.145, 0.024, clamp(gougeBlood * 0.65 + petechiae * 0.80, 0, 1));
      const crustPlate = smoothstep(0.34, 0.68, 0.6 * stri + 0.4 * cgFbm3(px * 220 + sx, py * 220 + sy, pz * 220 + sz));
      bedR = bedR * wWet + mix(0.34, 0.14, crustPlate) * wCrust + 0.64 * wHeal;
      bedG = bedG * wWet + mix(0.085, 0.026, crustPlate) * wCrust + 0.36 * wHeal;
      bedB = bedB * wWet + mix(0.075, 0.020, crustPlate) * wCrust + 0.38 * wHeal;

      r = mix(r, bedR, rawMask);
      g = mix(g, bedG, rawMask);
      b = mix(b, bedB, rawMask);

      // Ragged torn epidermal cuff (skin-relative desquamation, never chalky white!)
      const cuffW = clamp(cuff * sev * (1 - 0.6 * wHeal) * aa, 0, 0.45);
      r = mix(r, Math.min(0.82, baseColorLinear[0] * 1.14 + 0.02), cuffW * 0.32);
      g = mix(g, Math.min(0.76, baseColorLinear[1] * 1.08 + 0.015), cuffW * 0.32);
      b = mix(b, Math.min(0.74, baseColorLinear[2] * 1.06 + 0.015), cuffW * 0.32);
      breach = Math.max(breach, rawMask);

      heightM += (-0.00026 * denude - 0.00014 * denude * (stri - 0.5) * aa) * sev * (1 - 0.6 * wHeal);
      const targetRough = wWet * 0.20 + wCrust * 0.82 + wHeal * 0.54;
      const targetOil = wWet * 0.50 + wCrust * 0.04 + wHeal * 0.16;
      rough = clamp(mix(rough, targetRough, rawMask), 0.14, 0.95);
      oil = clamp(mix(oil, targetOil, rawMask), 0.02, 0.65);
    } else if (L.typeId === 6) {
      // 6. FLESH WOUND: deep parted fusiform laceration + rolled margins + wet vascular flesh & clot
      const s = u / rU;
      if (Math.abs(s) < 1.44) {
        const W = Math.max(0.0018, rV);
        const vCenter = (wbY * 0.28 + wmY * 0.15) * Math.min(W * 1.35, 0.0068) + wfY * 0.00048;
        const dLat = Math.abs(v - vCenter);
        const spindle = Math.max(0, 1.0 - s * s);
        const contract = 1.0 - 0.58 * smoothstep(0.55, 1.0, stage);
        const jag = 0.82 + 0.32 * cgNoise3(px * 145 + sx, py * 145 + sy, pz * 145 + sz);
        const halfGape = W * (spindle ** 0.72) * jag * contract;

        // 1. Surrounding traumatic contusion & inflammatory erythema halo
        const haloNorm = Math.hypot(s * 0.82, (v - vCenter) / Math.max(W * 3.8, 0.014));
        const contusion = (1.0 - smoothstep(0.22, 1.05, haloNorm + 0.18 * wbX)) * (1.0 - 0.5 * stage);
        r *= mix(1, mix(0.70, 0.56, melanin), contusion * sev * 0.72);
        g *= mix(1, mix(0.32, 0.30, melanin), contusion * sev * 0.72);
        b *= mix(1, mix(0.42, 0.38, melanin), contusion * sev * 0.72);

        // 2. Swollen rolled dermal wound margins & wet blood smear
        const edgeBand = Math.max(0.00042, pixFoot * 1.15);
        const inGash = halfGape > 1e-5 && Math.abs(s) < 1.02
          ? smoothstep(halfGape + edgeBand, halfGape - edgeBand, dLat)
          : 0;
        const depthFrac = halfGape > 1e-5
          ? clamp(1.0 - ((dLat / (halfGape + 1e-5)) ** 2), 0, 1) * (spindle ** 0.45)
          : 0;
        const marginDist = Math.max(0, dLat - halfGape);
        const lipCenter = halfGape + 0.0017;
        const marginRoll = Math.exp(-0.5 * (((dLat - lipCenter) / 0.0017) ** 2)) * smoothstep(1.12, 0.08, Math.abs(s));

        // Inflamed tense rolled lip + subtle asymmetric wet blood smear
        r *= mix(1, 0.82, marginRoll * sev * 0.55);
        g *= mix(1, 0.30, marginRoll * sev * 0.55);
        b *= mix(1, 0.34, marginRoll * sev * 0.55);

        const smearNoise = cgFbm3(px * 190 + sx + 4, py * 190 + sy + 4, pz * 190 + sz + 4);
        const wWet = 1.0 - smoothstep(0.12, 0.48, stage);
        const wClot = smoothstep(0.24, 0.58, stage) * (1.0 - smoothstep(0.78, 0.98, stage));
        const wScar = smoothstep(0.76, 1.0, stage);
        const smear = (v > vCenter ? 1 : 0.35)
          * Math.exp(-marginDist / Math.max(W * 1.4, 0.004))
          * smoothstep(0.46, 0.78, smearNoise) * smoothstep(0.95, 0.2, Math.abs(s)) * (1 - inGash) * (1 - wScar);
        const smearW = clamp(smear * sev * 0.72, 0, 0.82);
        r = mix(r, mix(0.16, 0.28, wWet), smearW);
        g = mix(g, 0.018, smearW);
        b = mix(b, 0.020, smearW);

        // 3. Open subdermal vascularized flesh bed, cut dermal cliff wall & deep maroon clot trough
        const gashW = clamp(inGash * sev, 0, 1);
        if (gashW > 1e-4) {
          const fascicle = cgFbm3(u * 240 + sx, v * 520 + sy, seed * 5.0);
          const lobule = cellularPores3(px * 620 + sx, py * 620 + sy, pz * 620 + sz);
          const cutWall = 1.0 - smoothstep(0.0, 0.34, depthFrac);
          const deepPool = smoothstep(0.38, 0.88, depthFrac + 0.16 * (fascicle - 0.47));
          const cavityAO = 1.0 - 0.62 * (depthFrac ** 0.75) * sev * (1 - 0.65 * wScar);

          // Cut dermal wall (blanched pink-coral dermis) -> vivid crimson muscle/fascia -> dark maroon venous clot
          let fleshR = mix(0.38 + 0.12 * lobule, 0.085, deepPool);
          let fleshG = mix(0.032 + 0.018 * lobule, 0.008, deepPool);
          let fleshB = mix(0.038 + 0.018 * lobule, 0.011, deepPool);
          fleshR = mix(fleshR, 0.56, cutWall * 0.48);
          fleshG = mix(fleshG, 0.15, cutWall * 0.48);
          fleshB = mix(fleshB, 0.16, cutWall * 0.48);

          const clotR = 0.095 + 0.05 * fascicle, clotG = 0.014, clotB = 0.014;
          const scarR = 0.58, scarG = 0.30, scarB = 0.34;
          const outR = (fleshR * wWet + clotR * wClot + scarR * wScar) * cavityAO;
          const outG = (fleshG * wWet + clotG * wClot + scarG * wScar) * cavityAO;
          const outB = (fleshB * wWet + clotB * wClot + scarB * wScar) * cavityAO;

          r = mix(r, outR, gashW);
          g = mix(g, outG, gashW);
          b = mix(b, outB, gashW);
          breach = Math.max(breach, gashW);

          const wetRough = wWet * 0.145 + wClot * 0.74 + wScar * 0.48;
          const wetOil = wWet * 0.60 + wClot * 0.06 + wScar * 0.18;
          rough = clamp(mix(rough, wetRough, gashW), 0.13, 0.95);
          oil = clamp(mix(oil, wetOil, gashW), 0.02, 0.65);
          trans *= 1.0 - 0.65 * gashW * (1 - wScar);
          specOcc = Math.min(specOcc, 1.0 - 0.42 * deepPool * gashW * wClot);
        }

        if (smearW > 0.02) {
          rough = clamp(mix(rough, mix(0.68, 0.18, wWet), smearW), 0.14, 0.95);
          oil = clamp(mix(oil, mix(0.06, 0.52, wWet), smearW), 0.02, 0.65);
        }
        const fascH = cgFbm3(u * 240 + sx, v * 520 + sy, seed * 5.0) - 0.47;
        heightM += (-0.00145 * (depthFrac ** 0.65) * inGash * (1 - 0.65 * wScar)
          + 0.00038 * marginRoll * (1 - 0.5 * stage)
          + 0.00014 * fascH * inGash * (1 - wScar)) * sev;
      }
    }
  }

  return {
    color: [Math.max(0, r), Math.max(0, g), Math.max(0, b)],
    rough,
    trans,
    oil,
    heightM,
    breach: clamp(breach, 0, 1),
    specOcc,
    poreKeep: clamp(poreKeep, 0.12, 1),
  };
}

// ---------------------------------------------------------------------------
// GLSL ES 3.0 Fragment Evaluator for `createRealisticSkinMaterial`
// (Zero derivatives inside non-uniform branches; uses hoisted `pixFoot`!)
// ---------------------------------------------------------------------------

export const DAMAGE_SKIN_GLSL = /* glsl */`
uniform int uDamageCount;
uniform sampler2D uDamageTex;

struct HbDamageOut {
  vec3 color;
  float rough;
  float trans;
  float oil;
  float heightM;
  float breach;
  float specOcc;
  float poreKeep;
  vec3 skinPull;
};

HbDamageOut hbEvaluateDamages(
  vec3 restP,
  vec4 restNormCavity,
  vec3 baseCol,
  float inRough,
  float inTrans,
  float inOil,
  float pixFoot
) {
  HbDamageOut res;
  res.color = baseCol;
  res.rough = inRough;
  res.trans = inTrans;
  res.oil = inOil;
  res.heightM = 0.0;
  res.breach = 0.0;
  res.specOcc = 1.0;
  res.poreKeep = 1.0;
  res.skinPull = vec3( 0.0 );

  if ( uDamageCount <= 0 || restNormCavity.w > 0.45 ) return res;

  vec3 nRest = normalize( restNormCavity.xyz + vec3( 0.0, 0.0, 1e-8 ) );
  float innerGate = 1.0 - smoothstep( 0.08, 0.45, restNormCavity.w );
  float skinLum = dot( baseCol, vec3( 0.2126, 0.7152, 0.0722 ) );
  float melanin = 1.0 - smoothstep( 0.04, 0.48, skinLum );

  for ( int i = 0; i < 32; i++ ) {
    if ( i >= uDamageCount ) break;
    float rowV = ( float( i ) + 0.5 ) / 32.0;
    vec4 row0 = texture2D( uDamageTex, vec2( 0.125, rowV ) );
    vec3 d = restP - row0.xyz;
    float boundR = row0.w;
    if ( dot( d, d ) > boundR * boundR ) continue;

    vec4 row1 = texture2D( uDamageTex, vec2( 0.375, rowV ) );
    vec3 n0 = row1.xyz;
    float facing = smoothstep( -0.12, 0.28, dot( nRest, n0 ) );
    float wN = dot( d, n0 );
    float slabLim = clamp( boundR * 0.72, 0.0055, 0.036 );
    float gate = facing * ( 1.0 - smoothstep( slabLim * 0.65, slabLim, abs( wN ) ) ) * innerGate;
    if ( gate <= 0.0001 ) continue;

    vec4 row2 = texture2D( uDamageTex, vec2( 0.625, rowV ) );
    vec4 row3 = texture2D( uDamageTex, vec2( 0.875, rowV ) );
    vec3 t0 = row2.xyz;
    vec3 b0 = normalize( cross( n0, t0 ) );
    float u = dot( d, t0 );
    float v = dot( d, b0 );
    float rU = max( 0.0001, row2.w );
    float rV = max( 0.0001, row3.x );
    float sev = clamp( row3.y, 0.0, 1.0 ) * gate;
    float stage = clamp( row3.z, 0.0, 1.0 );
    float seedAux = row3.w;
    float seed = fract( seedAux ) * 100.0;
    vec3 sVec = vec3( seed * 1.73, seed * 3.11, seed * 5.37 );

    vec2 wBroad = vec2(
      cgFbm( restP * 38.0 + sVec ) - 0.47,
      cgFbm( restP * 38.0 + sVec + 19.3 ) - 0.47
    );
    vec2 wMed = vec2(
      cgNoise( restP * 115.0 + sVec + 7.1 ) - 0.5,
      cgNoise( restP * 115.0 + sVec + 29.7 ) - 0.5
    );
    vec2 wFine = vec2(
      cgNoise( restP * 310.0 + sVec + 41.9 ) - 0.5,
      cgNoise( restP * 310.0 + sVec + 53.3 ) - 0.5
    );

    float typeId = row1.w;

    if ( typeId < 1.5 ) {
      // 1. BRUISE: 4-phase oxy/deoxy-Hb -> biliverdin -> bilirubin subcutaneous chromophore absorption
      vec2 q = vec2( u / rU, v / rV ) + wBroad * 0.50 + wMed * 0.19 + wFine * 0.07;
      float rNorm = length( q );
      float blotch = cgFbm( restP * 82.0 + sVec * 2.1 );
      float speck = cgNoise( restP * 240.0 + sVec + 11.0 );
      float mottle = 0.60 + 0.40 * smoothstep( 0.20, 0.78, 0.65 * blotch + 0.35 * speck );
      float coreRad = mix( 0.76, 0.36, stage );
      float core = smoothstep( coreRad, 0.04, rNorm + 0.16 * ( blotch - 0.47 ) ) * mottle;
      float mid = smoothstep( 1.08, 0.25, rNorm - 0.20 * ( blotch - 0.47 ) ) * mottle;
      float ring = smoothstep( 1.36, 0.52, rNorm - 0.16 * ( blotch - 0.47 ) ) * smoothstep( 0.14, 0.62, rNorm );

      float wFresh = 1.0 - smoothstep( 0.0, 0.28, stage );
      float wDeoxy = smoothstep( 0.05, 0.26, stage ) * ( 1.0 - smoothstep( 0.42, 0.66, stage ) );
      float wGreen = smoothstep( 0.34, 0.54, stage ) * ( 1.0 - smoothstep( 0.72, 0.94, stage ) );
      float wYellow = smoothstep( 0.60, 0.84, stage );
      float resFade = 1.0 - 0.52 * smoothstep( 0.84, 1.0, stage );

      vec3 cFresh = mix( vec3( 0.52, 0.20, 0.27 ), vec3( 0.50, 0.26, 0.32 ), melanin );
      vec3 cDeoxy = mix( vec3( 0.32, 0.21, 0.54 ), vec3( 0.34, 0.24, 0.42 ), melanin );
      vec3 cGreen = mix( vec3( 0.56, 0.76, 0.34 ), vec3( 0.64, 0.74, 0.42 ), melanin );
      vec3 cYellow = mix( vec3( 0.96, 0.82, 0.38 ), vec3( 0.92, 0.80, 0.46 ), melanin );

      float wCore = clamp( ( wFresh * 0.95 + wDeoxy + wGreen * 0.42 ) * core * sev * resFade, 0.0, 0.95 );
      vec3 coreTint = ( wFresh * cFresh + ( wDeoxy + 0.42 * wGreen + 0.0001 ) * cDeoxy )
        / ( wFresh + wDeoxy + 0.42 * wGreen + 0.0001 );
      res.color *= mix( vec3( 1.0 ), coreTint, wCore );

      float periphW = clamp( ( wFresh * 0.45 * mid + wDeoxy * 0.48 * mid
        + wGreen * 0.78 * max( ring, mid * 0.6 )
        + wYellow * 0.82 * max( ring, mid * 0.75 ) ) * sev * resFade, 0.0, 0.92 );
      float pSum = wFresh * 0.45 + wDeoxy * 0.48 + wGreen * 0.85 + wYellow * 0.95 + 0.0001;
      vec3 periphTint = ( wFresh * 0.45 * vec3( 0.84, 0.48, 0.50 )
        + wDeoxy * 0.48 * vec3( 0.56, 0.44, 0.64 )
        + wGreen * 0.85 * cGreen
        + wYellow * 0.95 * cYellow ) / pSum;
      res.color *= mix( vec3( 1.0 ), periphTint, periphW * ( 1.0 - 0.55 * core ) );

      float swell = smoothstep( 0.98, 0.0, rNorm ) * ( 1.0 - 0.80 * stage ) * sev;
      res.heightM += 0.00048 * swell;
      res.rough = clamp( res.rough - 0.035 * swell, 0.14, 0.95 );
      res.trans *= 1.0 - 0.38 * max( wCore, periphW * 0.5 );

    } else if ( typeId < 2.5 ) {
      // 2. RASH: blotchy erythematous macules + 3D raised cellular papules + dry micro-desquamation
      vec2 q = vec2( u / rU, v / rV ) + wBroad * 0.62 + wMed * 0.26;
      float rNorm = length( q );
      float env = 1.0 - smoothstep( 0.38, 1.15, rNorm );
      float patchField = 0.54 * cgFbm( restP * 76.0 + sVec ) + 0.46 * cgNoise( restP * 168.0 + sVec + 8.4 );
      float macule = smoothstep( 0.52 - 0.34 * env * sev, 0.68 - 0.22 * env * sev, patchField )
        * ( 1.0 - smoothstep( 0.76, 1.34, rNorm ) );
      float papuleAA = 1.0 - smoothstep( 0.0008, 0.0024, pixFoot );
      vec3 pWarp = restP + vec3( wFine.x, wFine.y, wMed.x ) * 0.00055;
      float papule = papuleAA > 0.01
        ? 0.62 * pow( hbCellularPores( pWarp * 330.0 + sVec ), 1.65 )
          + 0.52 * pow( hbCellularPores( pWarp * 680.0 + sVec + 4.2 ), 1.75 )
        : 0.0;
      float papuleMask = papule * smoothstep( 0.34, 0.80, patchField ) * ( 1.0 - smoothstep( 0.35, 1.18, rNorm ) ) * sev;

      vec3 ery = mix( vec3( 0.86, 0.31, 0.34 ), vec3( 0.72, 0.34, 0.38 ), melanin );
      float flush = clamp( ( macule * 0.80 + papuleMask * 0.50 ) * sev * ( 1.0 - 0.45 * stage ), 0.0, 0.94 );
      res.color *= mix( vec3( 1.0 ), ery, flush );

      float flake = smoothstep( 0.78, 0.92, cgNoise( restP * 1150.0 + sVec ) )
        * macule * ( 0.20 + 0.80 * stage ) * papuleAA * sev;
      res.color = mix( res.color, min( vec3( 0.85, 0.80, 0.78 ), res.color * vec3( 1.22, 1.24, 1.24 ) + vec3( 0.025, 0.022, 0.022 ) ), flake * 0.30 );

      res.heightM += ( 0.00046 * papuleMask + 0.00018 * macule * sev ) * papuleAA;
      res.rough = clamp( res.rough + ( 0.12 * macule + 0.14 * flake ) * sev, 0.14, 0.95 );
      res.oil *= 1.0 - 0.55 * macule * sev;

    } else if ( typeId < 3.5 ) {
      // 3. MOSQUITO BITE: blotchy axon-reflex flare + lobulated C^2 convex edematous wheal dome
      //    (acute translucent capillary blanching -> day-2 pink urticarial papule) + microscopic proboscis pinpoint
      float rWhealBase = max( 0.0022, min( rU, rV ) );
      float papulePhase = smoothstep( 0.16, 0.68, stage );
      float rWheal = rWhealBase * mix( 1.0, 0.62, papulePhase );
      float rFlare = max( rU, rWhealBase * 2.75 ) * mix( 1.0, 0.68, papulePhase );

      float anis = 0.83 + 0.13 * fract( seed * 0.371 );
      float rEll = length( vec2( u, v / anis ) );
      float invW = 1.0 / max( 0.0020, rWhealBase );
      float lobeMacro = cgFbm( restP * ( invW * 1.18 ) + sVec ) - 0.47;
      float lobeMed = cgNoise( restP * ( invW * 2.55 ) + sVec * 1.7 + 11.3 ) - 0.5;
      float lobeFine = cgNoise( restP * ( invW * 5.10 ) + sVec * 2.3 + 27.1 ) - 0.5;
      float radialAnchor = smoothstep( 0.0, rWheal * 0.55, rEll );
      float pseudoAmp = mix( 1.0, 0.52, papulePhase );
      float qWheal = max( 0.0, ( rEll / rWheal ) + radialAnchor * pseudoAmp * ( 0.36 * lobeMacro + 0.19 * lobeMed + 0.07 * lobeFine ) );

      float dBroad = clamp( 1.0 - pow( qWheal / 1.26, 2.0 ), 0.0, 1.0 );
      float dCrown = clamp( 1.0 - pow( qWheal / 0.86, 2.0 ), 0.0, 1.0 );
      float whealTime = 1.0 - 0.60 * smoothstep( 0.10, 0.96, stage );
      float whealDome = ( 0.66 * pow( dBroad, 1.55 ) + 0.34 * pow( dCrown, 1.45 ) ) * whealTime;

      float flareAnis = 0.88 + 0.10 * fract( seed * 0.613 );
      vec2 dFlare = vec2( u, v * flareAnis ) + wBroad * ( rFlare * 0.28 ) + wMed * ( rFlare * 0.14 );
      float qFlare = length( dFlare ) / max( 0.003, rFlare );
      float flareEnv = pow( clamp( 1.0 - smoothstep( 0.14, 1.12, qFlare ), 0.0, 1.0 ), 1.18 );
      float vascPatch = 0.56 * cgFbm( restP * 135.0 + sVec * 1.3 ) + 0.44 * cgNoise( restP * 290.0 + sVec + 6.7 );
      float outerBreakup = smoothstep( 0.46, 1.02, qFlare );
      float mottFlare = mix( 0.80 + 0.20 * vascPatch, 0.22 + 0.78 * smoothstep( 0.26, 0.76, vascPatch ), outerBreakup );
      float flareTime = ( 1.0 - 0.68 * smoothstep( 0.12, 0.70, stage ) ) * ( 1.0 - 0.30 * stage );
      float flare = flareEnv * mottFlare * flareTime;

      float blanchProf = pow( clamp( 1.0 - pow( qWheal / 1.02, 2.0 ), 0.0, 1.0 ), 1.18 );
      float acuteBlanch = 1.0 - smoothstep( 0.06, 0.48, stage );
      float wBlanch = clamp( blanchProf * acuteBlanch * sev, 0.0, 1.0 );

      float rimEry = smoothstep( 0.32, 0.82, qWheal ) * ( 1.0 - smoothstep( 0.92, 1.40, qWheal ) );
      float bodyEry = ( 1.0 - smoothstep( 0.35, 1.18, qWheal ) ) * mix( 0.24, 0.90, papulePhase ) * ( 1.0 - 0.55 * smoothstep( 0.65, 1.0, stage ) );
      float rawEry = ( flare * 0.92 + rimEry * 0.48 * whealTime + bodyEry * 0.72 ) * ( 1.0 - 0.86 * wBlanch );
      float eryTotal = clamp( rawEry * sev, 0.0, 1.15 );
      float hemeStr = eryTotal * ( 1.0 - 0.46 * melanin );
      res.color *= exp( -hemeStr * vec3( 0.09, 0.76, 0.70 ) );

      vec3 blanch = min(
        vec3( 0.94, 0.88, 0.82 ),
        baseCol * mix( vec3( 1.03, 1.06, 1.06 ), vec3( 1.06, 1.03, 1.01 ), melanin )
          + mix( vec3( 0.015, 0.016, 0.014 ), vec3( 0.005, 0.002, 0.002 ), melanin )
      );
      res.color = mix( res.color, blanch, wBlanch * mix( 0.76, 0.38, melanin ) );

      float punctR = max( 0.00022, pixFoot * 1.15 );
      float punctAA = 1.0 - smoothstep( 0.00055, 0.0020, pixFoot );
      float rPunct = length( vec2( u, v ) + wFine * ( punctR * 0.30 ) );
      float rBlush = max( 0.00076, rWheal * 0.18 );
      float apicalBlush = exp( -pow( rPunct / rBlush, 2.0 ) ) * ( 1.0 - 0.38 * stage ) * sev;
      float blushHeme = apicalBlush * ( 0.42 - 0.18 * melanin );
      res.color *= exp( -blushHeme * vec3( 0.08, 0.76, 0.72 ) );

      float punctum = exp( -pow( rPunct / punctR, 2.0 ) ) * punctAA * ( 1.0 - 0.45 * smoothstep( 0.72, 1.0, stage ) );
      float pW = clamp( punctum * sev, 0.0, 1.0 );
      float punctHeme = pW * ( 0.86 - 0.30 * melanin );
      res.color *= exp( -punctHeme * vec3( 0.56, 1.48, 1.42 ) );
      res.breach = max( res.breach, pW * 0.72 );

      float rDimple = max( 0.00038, punctR * 1.65 );
      float punctDimple = exp( -pow( rPunct / rDimple, 2.0 ) ) * punctAA * ( 1.0 - 0.50 * stage );
      float wDome = clamp( whealDome * sev, 0.0, 1.0 );
      res.heightM += ( 0.00076 * whealDome - 0.000034 * punctDimple ) * sev;
      res.rough = clamp( res.rough - 0.105 * wDome + 0.12 * pW, 0.14, 0.95 );
      res.oil = clamp( res.oil + 0.052 * wDome * ( 1.0 - pW ), 0.02, 0.65 );
      res.trans = clamp( res.trans + 0.12 * wDome, 0.04, 1.0 );
      res.poreKeep = min( res.poreKeep, 1.0 - 0.78 * wDome );
      res.skinPull -= ( t0 * u + b0 * v ) * ( 0.12 * wDome );

    } else if ( typeId < 4.5 ) {
      // 4. SCRATCH: C-infinity summed multi-track excoriation furrows (zero Voronoi midpoint kink!)
      int tracks = int( clamp( floor( seedAux ), 1.0, 4.0 ) );
      float fTracks = float( tracks );
      float hw = clamp( rV, 0.00028, 0.0018 );
      float pitch = max( hw * 5.2, 0.0036 );
      float s = u / rU;
      if ( abs( s ) < 1.24 ) {
        float bend = ( wBroad.y * 0.22 + 0.08 * sin( s * 2.6 + seed ) ) * min( rU * 0.18, 0.0075 ) + wFine.y * 0.00042;
        float wEff = max( hw, pixFoot * 1.12 );
        float aa = 1.0 - smoothstep( hw * 1.1, hw * 7.2, pixFoot );
        float pNoise = 0.72 + 0.28 * cgNoise( restP * 95.0 + sVec );
        float core = 0.0;
        float lip = 0.0;
        float flare = 0.0;
        for ( int k = 0; k < 4; k++ ) {
          if ( k >= tracks ) break;
          float offIdx = float( k ) - 0.5 * ( fTracks - 1.0 );
          float splay = 1.0 + 0.14 * s * sin( seed + float( k ) * 1.7 );
          float vTrack = offIdx * pitch * splay;
          float lenJit = 1.0 - 0.12 * abs( offIdx );
          float sEff = abs( s / lenJit );
          if ( sEff > 1.14 ) continue;
          float dv = ( v + bend ) - vTrack;
          float dv2 = dv * dv;
          float pressure = smoothstep( 1.04, 0.62, sEff ) * pNoise;
          float trCore = exp( -dv2 / ( wEff * wEff ) ) * pressure;
          float trLip = max( 0.0, exp( -dv2 / pow( wEff * 2.35, 2.0 ) ) - exp( -dv2 / pow( wEff * 1.25, 2.0 ) ) ) * 1.65 * pressure;
          float trFlare = exp( -dv2 / pow( max( wEff * 6.0, 0.0030 ), 2.0 ) ) * smoothstep( 1.10, 0.48, sEff );
          core = min( 1.0, core + trCore );
          lip = min( 1.0, lip + trLip );
          flare = max( flare, trFlare );
        }
        if ( flare > 0.0001 || core > 0.0001 ) {
          float fW = clamp( flare * sev * ( 1.0 - 0.5 * stage ) * 0.68, 0.0, 0.85 );
          res.color *= mix( vec3( 1.0 ), mix( vec3( 0.88, 0.38, 0.40 ), vec3( 0.74, 0.40, 0.43 ), melanin ), fW );

          float flake = smoothstep( 0.76, 0.93, cgNoise( restP * 1450.0 + sVec ) ) * lip * aa * sev;
          res.color = mix( res.color, min( vec3( 0.82, 0.76, 0.74 ), res.color * 1.16 + vec3( 0.015, 0.012, 0.012 ) ), flake * 0.24 );

          float bead = 0.64 + 0.36 * cgNoise( restP * 580.0 + sVec );
          float cutMask = clamp( core * sev * ( 0.78 + 0.42 * aa ), 0.0, 1.0 );
          float wWet = 1.0 - smoothstep( 0.08, 0.38, stage );
          float wScab = smoothstep( 0.18, 0.45, stage ) * ( 1.0 - smoothstep( 0.76, 0.96, stage ) );
          float wScar = smoothstep( 0.74, 0.98, stage );

          vec3 furrowCol = wWet * vec3( 0.28, 0.020, 0.024 )
            + wScab * vec3( 0.12 * ( 0.7 + 0.6 * bead ), 0.022 * ( 0.7 + 0.5 * bead ), 0.018 * ( 0.7 + 0.5 * bead ) )
            + wScar * vec3( 0.60, 0.31, 0.33 );
          res.color = mix( res.color, furrowCol, cutMask );
          res.breach = max( res.breach, cutMask );

          res.heightM += ( -0.00030 * core * aa * ( 1.0 - 0.55 * wScar ) + 0.000095 * lip * aa * ( 1.0 - 0.6 * stage ) ) * sev;
          res.rough = clamp( mix( res.rough, wWet * 0.19 + wScab * 0.80 + wScar * 0.52, cutMask ), 0.14, 0.95 );
          res.oil = clamp( mix( res.oil, wWet * 0.50 + wScab * 0.04 + wScar * 0.16, cutMask ), 0.02, 0.65 );
        }
      }

    } else if ( typeId < 5.5 ) {
      // 5. LIGHT WOUND: directional epidermal abrasion / graze + raw papillary dermis + petechiae
      vec2 q = vec2( u / rU, v / rV ) + wBroad * 0.40 + wMed * 0.22 + wFine * 0.10;
      float rPatch = length( q );
      float vStri = v + wMed.y * 0.0009;
      float stri = 0.55 * cgNoise( vec3( u * 65.0 + sVec.x, vStri * 1250.0 + sVec.y, seed * 3.1 ) )
        + 0.45 * cgNoise( vec3( u * 110.0 + sVec.x + 5.0, vStri * 2400.0 + sVec.y + 5.0, seed * 7.7 ) );
      float aa = 1.0 - smoothstep( 0.00035, 0.0018, pixFoot );

      float halo = ( 1.0 - smoothstep( 0.65, 1.52, rPatch ) ) * ( 1.0 - 0.55 * stage );
      res.color *= mix( vec3( 1.0 ), mix( vec3( 0.90, 0.46, 0.48 ), vec3( 0.72, 0.42, 0.46 ), melanin ), halo * sev * 0.65 );

      float denude = smoothstep( 1.04, 0.46, rPatch - 0.34 * ( stri - 0.5 ) );
      float rawMask = clamp( denude * sev, 0.0, 1.0 );
      float cuff = denude * ( 1.0 - denude ) * 4.0 * smoothstep( 0.36, 0.76, cgNoise( restP * 820.0 + sVec ) );

      float petechiae = aa > 0.01 ? hbCellularPores( restP * 860.0 + sVec ) * smoothstep( 0.42, 0.84, stri ) : 0.0;
      float gougeBlood = smoothstep( 0.58, 0.86, stri );
      float wWet = 1.0 - smoothstep( 0.10, 0.42, stage );
      float wCrust = smoothstep( 0.22, 0.55, stage ) * ( 1.0 - smoothstep( 0.80, 0.98, stage ) );
      float wHeal = smoothstep( 0.76, 1.0, stage );

      float bleedMix = clamp( gougeBlood * 0.65 + petechiae * 0.80, 0.0, 1.0 );
      vec3 wetBed = mix( vec3( 0.52, 0.135, 0.145 ), vec3( 0.20, 0.020, 0.024 ), bleedMix );
      float crustPlate = smoothstep( 0.34, 0.68, 0.6 * stri + 0.4 * cgFbm( restP * 220.0 + sVec ) );
      vec3 crustBed = mix( vec3( 0.34, 0.085, 0.075 ), vec3( 0.14, 0.026, 0.020 ), crustPlate );
      vec3 bedCol = wetBed * wWet + crustBed * wCrust + vec3( 0.64, 0.36, 0.38 ) * wHeal;

      res.color = mix( res.color, bedCol, rawMask );
      float cuffW = clamp( cuff * sev * ( 1.0 - 0.6 * wHeal ) * aa, 0.0, 0.45 );
      res.color = mix( res.color, min( vec3( 0.82, 0.76, 0.74 ), baseCol * vec3( 1.14, 1.08, 1.06 ) + vec3( 0.02, 0.015, 0.015 ) ), cuffW * 0.32 );
      res.breach = max( res.breach, rawMask );

      res.heightM += ( -0.00026 * denude - 0.00014 * denude * ( stri - 0.5 ) * aa ) * sev * ( 1.0 - 0.6 * wHeal );
      res.rough = clamp( mix( res.rough, wWet * 0.20 + wCrust * 0.82 + wHeal * 0.54, rawMask ), 0.14, 0.95 );
      res.oil = clamp( mix( res.oil, wWet * 0.50 + wCrust * 0.04 + wHeal * 0.16, rawMask ), 0.02, 0.65 );

    } else {
      // 6. FLESH WOUND: deep parted fusiform laceration + rolled margins + wet vascular flesh & clot
      float s = u / rU;
      if ( abs( s ) < 1.44 ) {
        float W = max( 0.0018, rV );
        float vCenter = ( wBroad.y * 0.28 + wMed.y * 0.15 ) * min( W * 1.35, 0.0068 ) + wFine.y * 0.00048;
        float dLat = abs( v - vCenter );
        float spindle = max( 0.0, 1.0 - s * s );
        float contract = 1.0 - 0.58 * smoothstep( 0.55, 1.0, stage );
        float jag = 0.82 + 0.32 * cgNoise( restP * 145.0 + sVec );
        float halfGape = W * pow( spindle, 0.72 ) * jag * contract;

        float haloNorm = length( vec2( s * 0.82, ( v - vCenter ) / max( W * 3.8, 0.014 ) ) );
        float contusion = ( 1.0 - smoothstep( 0.22, 1.05, haloNorm + 0.18 * wBroad.x ) ) * ( 1.0 - 0.5 * stage );
        res.color *= mix( vec3( 1.0 ), mix( vec3( 0.70, 0.32, 0.42 ), vec3( 0.56, 0.30, 0.38 ), melanin ), contusion * sev * 0.72 );

        float edgeBand = max( 0.00042, pixFoot * 1.15 );
        float inGash = ( halfGape > 0.00001 && abs( s ) < 1.02 )
          ? smoothstep( halfGape + edgeBand, halfGape - edgeBand, dLat )
          : 0.0;
        float depthFrac = halfGape > 0.00001
          ? clamp( 1.0 - pow( dLat / ( halfGape + 0.00001 ), 2.0 ), 0.0, 1.0 ) * pow( spindle, 0.45 )
          : 0.0;
        float marginDist = max( 0.0, dLat - halfGape );
        float lipCenter = halfGape + 0.0017;
        float marginRoll = exp( -0.5 * pow( ( dLat - lipCenter ) / 0.0017, 2.0 ) ) * smoothstep( 1.12, 0.08, abs( s ) );

        res.color *= mix( vec3( 1.0 ), vec3( 0.82, 0.30, 0.34 ), marginRoll * sev * 0.55 );

        float smearNoise = cgFbm( restP * 190.0 + sVec + 4.0 );
        float wWet = 1.0 - smoothstep( 0.12, 0.48, stage );
        float wClot = smoothstep( 0.24, 0.58, stage ) * ( 1.0 - smoothstep( 0.78, 0.98, stage ) );
        float wScar = smoothstep( 0.76, 1.0, stage );
        float smearSide = v > vCenter ? 1.0 : 0.35;
        float smear = smearSide * exp( -marginDist / max( W * 1.4, 0.004 ) )
          * smoothstep( 0.46, 0.78, smearNoise ) * smoothstep( 0.95, 0.20, abs( s ) ) * ( 1.0 - inGash ) * ( 1.0 - wScar );
        float smearW = clamp( smear * sev * 0.72, 0.0, 0.82 );
        res.color = mix( res.color, vec3( mix( 0.16, 0.28, wWet ), 0.018, 0.020 ), smearW );

        float gashW = clamp( inGash * sev, 0.0, 1.0 );
        float fascicle = cgFbm( vec3( u * 240.0 + sVec.x, v * 520.0 + sVec.y, seed * 5.0 ) );
        if ( gashW > 0.0001 ) {
          float lobule = pixFoot < 0.0022 ? hbCellularPores( restP * 620.0 + sVec ) : 0.25;
          float cutWall = 1.0 - smoothstep( 0.0, 0.34, depthFrac );
          float deepPool = smoothstep( 0.38, 0.88, depthFrac + 0.16 * ( fascicle - 0.47 ) );
          float cavityAO = 1.0 - 0.62 * pow( depthFrac, 0.75 ) * sev * ( 1.0 - 0.65 * wScar );

          vec3 fleshCol = mix(
            vec3( 0.38 + 0.12 * lobule, 0.032 + 0.018 * lobule, 0.038 + 0.018 * lobule ),
            vec3( 0.085, 0.008, 0.011 ),
            deepPool
          );
          fleshCol = mix( fleshCol, vec3( 0.56, 0.15, 0.16 ), cutWall * 0.48 );
          vec3 clotCol = vec3( 0.095 + 0.05 * fascicle, 0.014, 0.014 );
          vec3 scarCol = vec3( 0.58, 0.30, 0.34 );
          vec3 gashCol = ( fleshCol * wWet + clotCol * wClot + scarCol * wScar ) * cavityAO;

          res.color = mix( res.color, gashCol, gashW );
          res.breach = max( res.breach, gashW );
          res.rough = clamp( mix( res.rough, wWet * 0.145 + wClot * 0.74 + wScar * 0.48, gashW ), 0.13, 0.95 );
          res.oil = clamp( mix( res.oil, wWet * 0.60 + wClot * 0.06 + wScar * 0.18, gashW ), 0.02, 0.65 );
          res.trans *= 1.0 - 0.65 * gashW * ( 1.0 - wScar );
          res.specOcc = min( res.specOcc, 1.0 - 0.42 * deepPool * gashW * wClot );
        }
        if ( smearW > 0.02 ) {
          res.rough = clamp( mix( res.rough, mix( 0.68, 0.18, wWet ), smearW ), 0.14, 0.95 );
          res.oil = clamp( mix( res.oil, mix( 0.06, 0.52, wWet ), smearW ), 0.02, 0.65 );
        }
        res.heightM += ( -0.00145 * pow( depthFrac, 0.65 ) * inGash * ( 1.0 - 0.65 * wScar )
          + 0.00038 * marginRoll * ( 1.0 - 0.5 * stage )
          + 0.00014 * ( fascicle - 0.47 ) * inGash * ( 1.0 - wScar ) ) * sev;
      }
    }
  }
  return res;
}
`;

// ---------------------------------------------------------------------------
// Curated Game & Clinical Presets
// ---------------------------------------------------------------------------

export const DAMAGE_PRESETS = Object.freeze({
  showcase_all: {
    label: 'All six damage types',
    items: [
      { type: 'bruise', region: 'left_cheek', radiusU: 0.023, radiusV: 0.017, severity: 0.82, stage: 0.28, angle: -0.25 },
      { type: 'scratch', region: 'right_forearm', tracks: 3, length: 0.072, width: 0.0013, severity: 0.90, stage: 0.14, angle: 0.38 },
      { type: 'mosquito_bite', region: 'left_forearm', count: 3, severity: 0.88, stage: 0.08 },
      { type: 'rash', region: 'chest', radiusU: 0.052, radiusV: 0.038, severity: 0.82, stage: 0.22 },
      { type: 'light_wound', region: 'right_knee', radiusU: 0.025, radiusV: 0.018, severity: 0.88, stage: 0.12, angle: 0.15 },
      { type: 'flesh_wound', region: 'left_shoulder', length: 0.058, width: 0.011, severity: 0.92, stage: 0.10, angle: 0.42 },
    ],
  },
  bruise_lifecycle: {
    label: 'Bruise stages (fresh to resolving)',
    items: [
      { type: 'bruise', region: 'left_shoulder', radiusU: 0.032, radiusV: 0.024, severity: 0.88, stage: 0.05 },
      { type: 'bruise', region: 'left_upper_arm', radiusU: 0.032, radiusV: 0.024, severity: 0.88, stage: 0.30 },
      { type: 'bruise', region: 'left_forearm', radiusU: 0.028, radiusV: 0.020, severity: 0.88, stage: 0.56 },
      { type: 'bruise', region: 'right_forearm', radiusU: 0.030, radiusV: 0.022, severity: 0.85, stage: 0.80 },
    ],
  },
  mosquito_evening: {
    label: 'Summer mosquito bites',
    items: [
      { type: 'mosquito_bite', region: 'left_forearm', count: 3, severity: 0.88, stage: 0.06 },
      { type: 'mosquito_bite', region: 'right_neck', count: 2, severity: 0.82, stage: 0.12 },
      { type: 'mosquito_bite', region: 'right_shin', count: 3, severity: 0.86, stage: 0.18 },
      { type: 'mosquito_bite', region: 'left_ankle', count: 2, severity: 0.90, stage: 0.05 },
    ],
  },
  contact_rash: {
    label: 'Contact dermatitis & hives',
    items: [
      { type: 'rash', region: 'neck', radiusU: 0.038, radiusV: 0.028, severity: 0.84, stage: 0.18 },
      { type: 'rash', region: 'chest', radiusU: 0.058, radiusV: 0.042, severity: 0.80, stage: 0.25 },
      { type: 'rash', region: 'left_inner_forearm', radiusU: 0.046, radiusV: 0.024, severity: 0.85, stage: 0.30 },
      { type: 'rash', region: 'right_inner_forearm', radiusU: 0.042, radiusV: 0.022, severity: 0.78, stage: 0.20 },
    ],
  },
  bramble_scratches: {
    label: 'Bramble & claw scratches',
    items: [
      { type: 'scratch', region: 'left_forearm', tracks: 3, length: 0.078, severity: 0.90, stage: 0.12, angle: 0.48 },
      { type: 'scratch', region: 'right_forearm', tracks: 2, length: 0.064, severity: 0.84, stage: 0.38, angle: -0.35 },
      { type: 'scratch', region: 'right_cheek', tracks: 2, length: 0.036, severity: 0.82, stage: 0.16, angle: 0.22 },
      { type: 'scratch', region: 'left_shin', tracks: 4, length: 0.086, severity: 0.88, stage: 0.24, angle: 0.32 },
    ],
  },
  asphalt_graze: {
    label: 'Skater / street fall grazes',
    items: [
      { type: 'light_wound', region: 'right_knee', radiusU: 0.028, radiusV: 0.020, severity: 0.90, stage: 0.10, angle: 0.08 },
      { type: 'light_wound', region: 'left_elbow', radiusU: 0.022, radiusV: 0.016, severity: 0.86, stage: 0.15, angle: 0.12 },
      { type: 'light_wound', region: 'right_hand', radiusU: 0.015, radiusV: 0.012, severity: 0.82, stage: 0.12, angle: 0.0 },
      { type: 'bruise', region: 'right_outer_thigh', radiusU: 0.042, radiusV: 0.030, severity: 0.78, stage: 0.22 },
      { type: 'scratch', region: 'right_shin', tracks: 2, length: 0.065, severity: 0.80, stage: 0.15, angle: 0.14 },
    ],
  },
  flesh_trauma: {
    label: 'Deep lacerations & alley brawl',
    items: [
      { type: 'flesh_wound', region: 'left_shoulder', length: 0.060, width: 0.012, severity: 0.94, stage: 0.08, angle: 0.38 },
      { type: 'flesh_wound', region: 'right_ribs', length: 0.054, width: 0.010, severity: 0.90, stage: 0.14, angle: 0.22 },
      { type: 'flesh_wound', region: 'left_forearm', length: 0.048, width: 0.0085, severity: 0.88, stage: 0.10, angle: 0.30 },
      { type: 'bruise', region: 'right_cheek', radiusU: 0.022, radiusV: 0.016, severity: 0.85, stage: 0.26 },
      { type: 'light_wound', region: 'right_knuckles', radiusU: 0.012, radiusV: 0.008, severity: 0.86, stage: 0.12 },
    ],
  },
});

// ---------------------------------------------------------------------------
// Live Per-Character Damage Controller (`character.damages`)
// ---------------------------------------------------------------------------

/**
 * Create a live hyper-realistic damage controller bound to a `human-body` character's
 * `body` and `head` meshes, sharing one `4 x 32` RGBA32F GPU lesion table and driving
 * 3D macro soft-tissue vertex sculpting alongside sub-millimetre shader relief.
 */
export function createDamageController(people, character, { innerMask = null } = {}) {
  const bodyMesh = character.meshes?.body;
  const headMesh = character.meshes?.head;
  if (!bodyMesh || !headMesh) throw new Error('Character lacks body/head skin meshes');

  const cavityMask = innerMask ?? computeInnerCavityMask(
    character.rest.positions,
    people.faces,
    people.paint,
    people.rig,
  );

  // Immutable clean rest-space baselines for exact bit-identical restoration on clear()
  character.damageBasePositions = new Float32Array(character.rest.positions);
  character.damageBaseNormals = new Float32Array(character.rest.normals);

  const meshSnapshots = [bodyMesh, headMesh].map((mesh) => ({
    mesh,
    basePos: new Float32Array(mesh.geometry.getAttribute('position').array),
    baseNorm: new Float32Array(mesh.geometry.getAttribute('normal').array),
    restNorm: mesh.geometry.getAttribute('restNorm'),
    indices: mesh.geometry.index.array,
  }));

  const texData = new Float32Array(DAMAGE_TEX_WIDTH * DAMAGE_TEX_HEIGHT * 4);
  const damageTex = createDamageTexture(texData);
  const countBox = { value: 0 };

  // Bind shared uniform/reference boxes onto both head & body materials (WebGL2 + WebGPU TSL)
  for (const { mesh } of meshSnapshots) {
    const mat = mesh.material;
    mat.userData.damageState = { countBox, damageTex };
    if (mat.userData.uniforms) {
      mat.userData.uniforms.uDamageCount = countBox;
      mat.userData.uniforms.uDamageTex = { value: damageTex };
    }
    if (mat.userData.cg) {
      Object.defineProperty(mat.userData.cg, 'damageCount', {
        get: () => countBox.value,
        enumerable: true,
        configurable: true,
      });
      mat.userData.cg.damageTex = damageTex;
      mat.userData.cg.damageBuf = texData;
    }
  }

  let nextId = 1;
  let lesions = [];
  let deformed = false;

  function syncGpuAndGeometry() {
    if (lesions.length > MAX_DAMAGES) {
      // Keep highest-severity / most recent lesions within GPU cap
      lesions = lesions.slice(lesions.length - MAX_DAMAGES);
    }
    texData.fill(0);
    for (let i = 0; i < lesions.length; i++) {
      const L = lesions[i];
      const base = i * 16;
      texData[base + 0] = L.center[0];
      texData[base + 1] = L.center[1];
      texData[base + 2] = L.center[2];
      texData[base + 3] = L.boundR;

      texData[base + 4] = L.normal[0];
      texData[base + 5] = L.normal[1];
      texData[base + 6] = L.normal[2];
      texData[base + 7] = L.typeId;

      texData[base + 8] = L.tangent[0];
      texData[base + 9] = L.tangent[1];
      texData[base + 10] = L.tangent[2];
      texData[base + 11] = L.radiusU;

      texData[base + 12] = L.radiusV;
      texData[base + 13] = L.severity;
      texData[base + 14] = L.stage;
      texData[base + 15] = L.seedAux;
    }
    damageTex.needsUpdate = true;
    countBox.value = lesions.length;

    for (const { mesh } of meshSnapshots) {
      for (const mat of [].concat(mesh.material)) {
        if (mat.userData?.cg) {
          mat.userData.cg.damageTex = damageTex;
          mat.userData.cg.damageBuf = texData;
        }
        if (mat.userData?.uniforms) {
          if (mat.userData.uniforms.uDamageCount) mat.userData.uniforms.uDamageCount.value = lesions.length;
          if (mat.userData.uniforms.uDamageTex) mat.userData.uniforms.uDamageTex.value = damageTex;
        }
      }
    }

    if (lesions.length === 0) {
      if (deformed) {
        character.rest.positions.set(character.damageBasePositions);
        character.rest.normals.set(character.damageBaseNormals);
        for (const snap of meshSnapshots) {
          const pos = snap.mesh.geometry.getAttribute('position');
          const norm = snap.mesh.geometry.getAttribute('normal');
          pos.array.set(snap.basePos);
          norm.array.set(snap.baseNorm);
          pos.needsUpdate = true;
          norm.needsUpdate = true;
        }
        deformed = false;
      }
      return;
    }

    // Apply 3D macro soft-tissue deformation to affected vertices and recompute smooth normals
    for (const snap of meshSnapshots) {
      const pos = snap.mesh.geometry.getAttribute('position');
      const norm = snap.mesh.geometry.getAttribute('normal');
      const P = pos.array;
      const B = snap.basePos;
      const BN = snap.baseNorm;
      const RN = snap.restNorm?.array;
      let anyMoved = false;

      for (let v = 0; v < pos.count; v++) {
        const o = v * 3;
        const px = B[o], py = B[o + 1], pz = B[o + 2];
        const inner = RN ? RN[v * 4 + 3] : 0;
        const disp = macroVertexDisplacement(lesions, px, py, pz, BN[o], BN[o + 1], BN[o + 2], inner);
        P[o] = px + disp[0];
        P[o + 1] = py + disp[1];
        P[o + 2] = pz + disp[2];
        if (Math.abs(disp[0]) + Math.abs(disp[1]) + Math.abs(disp[2]) > 1e-7) anyMoved = true;
      }

      if (anyMoved) {
        const newN = computeNormals(P, snap.indices);
        norm.array.set(newN);
      } else {
        norm.array.set(snap.baseNorm);
      }
      pos.needsUpdate = true;
      norm.needsUpdate = true;
    }
    deformed = true;
  }

  function projectClusterOffsetToRestSkin(baseFrame, du, dv, angle) {
    const P = character.damageBasePositions ?? character.rest.positions;
    const N = character.damageBaseNormals ?? character.rest.normals;
    const { faces, paint } = people;
    const [nx0, ny0, nz0] = baseFrame.normal;
    const qx = baseFrame.position[0] + baseFrame.tangent[0] * du + baseFrame.bitangent[0] * dv;
    const qy = baseFrame.position[1] + baseFrame.tangent[1] * du + baseFrame.bitangent[1] * dv;
    const qz = baseFrame.position[2] + baseFrame.tangent[2] * du + baseFrame.bitangent[2] * dv;
    const ox = qx + nx0 * 0.036, oy = qy + ny0 * 0.036, oz = qz + nz0 * 0.036;
    const dx = -nx0, dy = -ny0, dz = -nz0;

    let bestHit = null;
    for (let t = 0; t < faces.length; t += 3) {
      const ia = faces[t], ib = faces[t + 1], ic = faces[t + 2];
      if (paint[ia * 3 + 2] > 0 || paint[ib * 3 + 2] > 0 || paint[ic * 3 + 2] > 0) continue;
      if (cavityMask && (cavityMask[ia] > 0.5 || cavityMask[ib] > 0.5 || cavityMask[ic] > 0.5)) continue;
      const ax = P[ia * 3], ay = P[ia * 3 + 1], az = P[ia * 3 + 2];
      if (Math.abs(ax - qx) > 0.055 || Math.abs(ay - qy) > 0.055 || Math.abs(az - qz) > 0.055) continue;
      const bx = P[ib * 3], by = P[ib * 3 + 1], bz = P[ib * 3 + 2];
      const cx = P[ic * 3], cy = P[ic * 3 + 1], cz = P[ic * 3 + 2];
      const hit = rayTriangleHit(ox, oy, oz, dx, dy, dz, ax, ay, az, bx, by, bz, cx, cy, cz);
      if (!hit || hit.t < 0.002 || hit.t > 0.085) continue;
      const facing = hit.normal[0] * nx0 + hit.normal[1] * ny0 + hit.normal[2] * nz0;
      if (facing < 0.20) continue;
      if (!bestHit || hit.t < bestHit.t) {
        const w0 = 1 - hit.u - hit.v;
        bestHit = {
          t: hit.t,
          position: [ox + dx * hit.t, oy + dy * hit.t, oz + dz * hit.t],
          normal: [
            w0 * N[ia * 3] + hit.u * N[ib * 3] + hit.v * N[ic * 3],
            w0 * N[ia * 3 + 1] + hit.u * N[ib * 3 + 1] + hit.v * N[ic * 3 + 1],
            w0 * N[ia * 3 + 2] + hit.u * N[ib * 3 + 2] + hit.v * N[ic * 3 + 2],
          ],
        };
      }
    }

    if (!bestHit) {
      let bestD2 = Infinity, bestV = -1;
      for (let v = 0; v < P.length / 3; v++) {
        if (paint[v * 3 + 2] > 0 || (cavityMask && cavityMask[v] > 0.5)) continue;
        const vx = P[v * 3] - qx, vy = P[v * 3 + 1] - qy, vz = P[v * 3 + 2] - qz;
        const d2 = vx * vx + vy * vy + vz * vz;
        if (d2 > 0.055 * 0.055) continue;
        if (N[v * 3] * nx0 + N[v * 3 + 1] * ny0 + N[v * 3 + 2] * nz0 < 0.15) continue;
        if (d2 < bestD2) { bestD2 = d2; bestV = v; }
      }
      if (bestV >= 0) {
        bestHit = {
          position: [P[bestV * 3], P[bestV * 3 + 1], P[bestV * 3 + 2]],
          normal: [N[bestV * 3], N[bestV * 3 + 1], N[bestV * 3 + 2]],
        };
      } else {
        bestHit = { position: [qx, qy, qz], normal: [...baseFrame.normal] };
      }
    }

    return {
      region: baseFrame.region ?? 'custom',
      mesh: baseFrame.mesh,
      position: bestHit.position,
      ...buildTangentFrame(bestHit.normal, baseFrame.tangent, angle),
      maxSpan: baseFrame.maxSpan ?? null,
    };
  }

  function buildLesionEntry(spec, subIndex = 0, rand = null, baseHitFrame = null) {
    const typeKey = normalizeDamageType(spec.type);
    const meta = DAMAGE_TYPES[typeKey];
    const seedNum = ((spec.seed ?? (character.params?.seed ?? 7) * 131 + nextId * 37 + subIndex * 19) >>> 0);
    const r = rand ?? rng(seedNum);
    const angle = spec.angle ?? ((r() - 0.5) * 0.7);

    let frame;
    if (spec.hit || spec.space === 'world') {
      const anchor = baseHitFrame ?? hitToRestSpace(character, spec.hit ?? { point: spec.position ?? spec.point }, {
        angle,
        worldDirection: spec.worldDirection ?? spec.direction ?? null,
      });
      if (subIndex > 0) {
        const theta = subIndex * 2.399963 + r() * 0.85;
        const dist = (0.017 + 0.020 * r()) * Math.sqrt(1 + (subIndex - 1) * 0.35) * (spec.scale ?? 1.0);
        frame = projectClusterOffsetToRestSkin(anchor, Math.cos(theta) * dist, Math.sin(theta) * dist, angle);
      } else {
        frame = anchor;
      }
    } else if (Array.isArray(spec.position)) {
      const n = spec.normal ?? [0, 0, 1];
      const anchor = baseHitFrame ?? {
        region: spec.region ?? 'custom',
        position: [...spec.position],
        ...buildTangentFrame(n, spec.tangent ?? [0, 1, 0], angle),
        maxSpan: null,
      };
      if (subIndex > 0) {
        const theta = subIndex * 2.399963 + r() * 0.85;
        const dist = (0.017 + 0.020 * r()) * Math.sqrt(1 + (subIndex - 1) * 0.35) * (spec.scale ?? 1.0);
        frame = projectClusterOffsetToRestSkin(anchor, Math.cos(theta) * dist, Math.sin(theta) * dist, angle);
      } else {
        frame = anchor;
      }
    } else {
      const theta = subIndex * 2.399963 + r() * 0.65;
      const rad = 0.52 + 0.48 * r();
      const jitterAlong = (spec.offsetAlong ?? 0) + (subIndex > 0 ? Math.cos(theta) * 0.075 * rad : 0);
      const jitterAround = (spec.offsetAround ?? 0) + (subIndex > 0 ? Math.sin(theta) * 0.32 * rad : 0);
      frame = resolveDamageRegion(people, character, spec.region ?? 'left_forearm', {
        offsetAlong: jitterAlong,
        offsetAround: jitterAround,
        angle,
        innerMask: cavityMask,
      });
    }

    const scale = spec.scale ?? 1.0;
    let radiusU = (spec.length != null ? spec.length * 0.5 : (spec.radiusU ?? spec.radius ?? meta.radiusU)) * scale;
    let radiusV = (spec.width != null ? spec.width * 0.5 : (spec.radiusV ?? (spec.radius != null && typeKey !== 'scratch' && typeKey !== 'mosquito_bite' ? spec.radius * 0.75 : meta.radiusV))) * scale;
    if (typeKey === 'mosquito_bite' && spec.whealRadius != null) radiusV = spec.whealRadius * scale;
    if (frame.maxSpan) {
      radiusU = Math.min(radiusU, frame.maxSpan);
      if (typeKey !== 'scratch') radiusV = Math.min(radiusV, frame.maxSpan * 0.85);
    }

    const severity = clamp(spec.severity ?? meta.severity, 0.05, 1.0);
    const healingHours = spec.healingHours ?? meta.healingHours;
    const ageHours = Math.max(0, spec.ageHours ?? (spec.stage != null ? spec.stage * healingHours : 0));
    const stage = clamp(spec.stage ?? (ageHours / healingHours), 0, 1);
    const tracks = clamp(Math.round(spec.tracks ?? meta.tracks ?? 1), 1, 4);
    const phaseFrac = clamp(0.01 + 0.98 * fract(seedNum * 0.00731 + r() * 0.5), 0.01, 0.99);
    const seedAux = tracks + phaseFrac;

    const entry = {
      id: `dmg_${nextId++}`,
      type: typeKey,
      typeId: meta.id,
      region: frame.region ?? spec.region ?? 'custom',
      center: frame.position,
      normal: frame.normal,
      tangent: frame.tangent,
      bitangent: frame.bitangent,
      radiusU,
      radiusV,
      severity,
      stage,
      ageHours,
      healingHours,
      tracks,
      seed: seedNum,
      seedAux,
      boundR: 0,
    };
    entry.boundR = computeLesionBoundRadius(entry);
    return entry;
  }

  const controller = {
    texture: damageTex,
    get count() { return lesions.length; },
    list() { return lesions.map((l) => ({ ...l, center: [...l.center], normal: [...l.normal], tangent: [...l.tangent], bitangent: [...l.bitangent] })); },

    /** Add one lesion (or a multi-lesion cluster when `spec.count > 1`) and update GPU + 3D skin. */
    add(spec) {
      if (Array.isArray(spec)) return spec.flatMap((s) => controller.add(s));
      const count = clamp(Math.round(spec.count ?? 1), 1, 8);
      const rand = rng((spec.seed ?? (nextId * 97 + 13)) >>> 0);
      const ids = [];
      let baseHitFrame = null;
      for (let k = 0; k < count; k++) {
        const entry = buildLesionEntry(spec, k, rand, baseHitFrame);
        if (k === 0 && (spec.hit || spec.space === 'world' || Array.isArray(spec.position))) {
          baseHitFrame = {
            region: entry.region,
            position: [...entry.center],
            normal: [...entry.normal],
            tangent: [...entry.tangent],
            bitangent: [...entry.bitangent],
            maxSpan: null,
          };
        }
        lesions.push(entry);
        ids.push(entry.id);
      }
      syncGpuAndGeometry();
      return count === 1 ? ids[0] : ids;
    },

    /** Convenience alias for 3D raycast / world-space collision impacts on posed characters. */
    addHit(hit, spec = {}) {
      return controller.add({ ...spec, hit, space: 'world' });
    },

    /** Update an existing lesion's `stage`, `severity`, `radiusU`, `radiusV`, or `ageHours`. */
    update(id, patch = {}) {
      const entry = lesions.find((l) => l.id === id);
      if (!entry) return false;
      if (patch.severity != null) entry.severity = clamp(patch.severity, 0.05, 1.0);
      if (patch.ageHours != null) {
        entry.ageHours = Math.max(0, patch.ageHours);
        if (patch.stage == null) entry.stage = clamp(entry.ageHours / entry.healingHours, 0, 1);
      }
      if (patch.stage != null) {
        entry.stage = clamp(patch.stage, 0, 1);
        if (patch.ageHours == null) entry.ageHours = entry.stage * entry.healingHours;
      }
      if (patch.radiusU != null) entry.radiusU = Math.max(0.0002, patch.radiusU);
      if (patch.radiusV != null) entry.radiusV = Math.max(0.0002, patch.radiusV);
      if (patch.length != null) entry.radiusU = Math.max(0.0005, patch.length * 0.5);
      if (patch.width != null) entry.radiusV = Math.max(0.0002, patch.width * 0.5);
      if (patch.tracks != null) {
        entry.tracks = clamp(Math.round(patch.tracks), 1, 4);
        entry.seedAux = entry.tracks + fract(entry.seedAux);
      }
      entry.boundR = computeLesionBoundRadius(entry);
      syncGpuAndGeometry();
      return true;
    },

    /** Advance biological healing time across all active lesions (`pruneResolved` drops healed ones). */
    advanceTime(hours, { pruneResolved = false } = {}) {
      const dt = Number(hours) || 0;
      for (const l of lesions) {
        l.ageHours = Math.max(0, l.ageHours + dt);
        l.stage = clamp(l.ageHours / l.healingHours, 0, 1);
      }
      if (pruneResolved) {
        lesions = lesions.filter((l) => l.ageHours < l.healingHours * 1.08);
      }
      syncGpuAndGeometry();
      return controller.list();
    },

    /** Set uniform healing `stage` [0..1] across all active lesions (handy for look-dev scrubbing). */
    setStageAll(stage) {
      const s = clamp(stage, 0, 1);
      for (const l of lesions) {
        l.stage = s;
        l.ageHours = s * l.healingHours;
      }
      syncGpuAndGeometry();
    },

    remove(id) {
      const before = lesions.length;
      lesions = lesions.filter((l) => l.id !== id);
      if (lesions.length !== before) syncGpuAndGeometry();
      return lesions.length !== before;
    },

    clear() {
      lesions = [];
      syncGpuAndGeometry();
    },

    applyPreset(presetName, { clear = true, seed = null } = {}) {
      const preset = DAMAGE_PRESETS[presetName];
      if (!preset) throw new RangeError(`Unknown damage preset "${presetName}"`);
      if (clear) lesions = [];
      const baseSeed = seed ?? character.params?.seed ?? 17;
      const ids = [];
      preset.items.forEach((item, idx) => {
        const added = controller.add({ ...item, seed: baseSeed + idx * 41 });
        ids.push(...[].concat(added));
      });
      return ids;
    },

    /** Evaluate exact sub-millimetre surface damage response at a 3D rest-space point. */
    evaluateAt(restP, restN = [0, 0, 1], baseColor = character.host?.skinColor ?? [0.52, 0.34, 0.25], baseSkinParam = [0.58, 0.22, 0.14, 0.30], opts = {}) {
      return evaluateDamageAt(lesions, restP, restN, baseColor, baseSkinParam, opts);
    },

    serialize() {
      return lesions.map((l) => ({
        type: l.type,
        region: l.region,
        position: [...l.center],
        normal: [...l.normal],
        tangent: [...l.tangent],
        radiusU: l.radiusU,
        radiusV: l.radiusV,
        severity: l.severity,
        stage: l.stage,
        ageHours: l.ageHours,
        healingHours: l.healingHours,
        tracks: l.tracks,
        seed: l.seed,
      }));
    },

    restore(serialized) {
      lesions = [];
      if (Array.isArray(serialized)) {
        for (const item of serialized) {
          lesions.push(buildLesionEntry({ ...item, angle: 0 }));
        }
      }
      syncGpuAndGeometry();
    },

    dispose() {
      damageTex.dispose();
    },
  };

  return controller;
}
