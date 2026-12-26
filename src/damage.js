// Hyper-realistic anatomical & dermatological skin damage system for generative `human-body` actors.
//
// Supports six distinct physiological lesion families in stationary 3D rest space (`vRestP` / `vRestN`)
// across both `head` and `body` meshes (crossing neck/collarbone seams with zero discontinuity) and
// portable to WebGPU TSL shader pipelines:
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

import { cellSearch } from './cellNoise.js';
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
    radiusU: 0.0115, // outer axon-reflex flare radius (~11.5 mm)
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

// Domain-warped 3D organic cellular cushion field (rounded biological lobes, zero straight polygon walls)
function voronoiLobule3(px, py, pz) {
  const wx = (cgNoise3(px * 0.52 + 3.1, py * 0.52 + 7.4, pz * 0.52 + 1.9) - 0.5) * 0.68;
  const wy = (cgNoise3(px * 0.52 + 14.3, py * 0.52 + 2.8, pz * 0.52 + 9.2) - 0.5) * 0.68;
  const wz = (cgNoise3(px * 0.52 + 6.7, py * 0.52 + 19.1, pz * 0.52 + 4.5) - 0.5) * 0.68;
  const qx = px + wx, qy = py + wy, qz = pz + wz;
  const ix = Math.floor(qx), iy = Math.floor(qy), iz = Math.floor(qz);
  const fx = qx - ix, fy = qy - iy, fz = qz - iz;
  let d1 = 8.0, d2 = 8.0;
  for (let dz = -1; dz <= 1; dz++) {
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const cx = ix + dx, cy = iy + dy, cz = iz + dz;
        const jx = cgHash3(cx, cy, cz);
        const jy = cgHash3(cx + 17.3, cy + 5.1, cz + 9.7);
        const jz = cgHash3(cx + 3.9, cy + 23.7, cz + 13.1);
        const rx = dx + 0.14 + 0.72 * jx - fx;
        const ry = dy + 0.14 + 0.72 * jy - fy;
        const rz = dz + 0.14 + 0.72 * jz - fz;
        const dist2 = rx * rx + ry * ry + rz * rz;
        if (dist2 < d1) {
          d2 = d1;
          d1 = dist2;
        } else if (dist2 < d2) {
          d2 = dist2;
        }
      }
    }
  }
  const r1 = Math.sqrt(d1);
  const r2 = Math.sqrt(d2);
  const edge = r2 - r1;
  const cleft = smoothstep(0.0, 0.38, edge);
  const crown = 1.0 - 0.48 * clamp(d1 / 0.52, 0.0, 1.0);
  const dome = cleft * cleft * (3.0 - 2.0 * cleft) * crown;
  return [dome, edge];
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
  let fxMin = Infinity, fxMax = -Infinity, fyMin = Infinity, fyMax = -Infinity;
  for (let t = 0; t < faces.length; t += 3) {
    const a = faces[t], b = faces[t + 1], c = faces[t + 2];
    if (paint[a * 3 + 2] > 0 || paint[b * 3 + 2] > 0 || paint[c * 3 + 2] > 0) continue;
    const ay = positions[a * 3 + 1], by = positions[b * 3 + 1], cy = positions[c * 3 + 1];
    if (Math.max(ay, by, cy) < yLo || Math.min(ay, by, cy) > yHi) continue;
    const az = positions[a * 3 + 2], bz = positions[b * 3 + 2], cz = positions[c * 3 + 2];
    if (Math.max(az, bz, cz) < 0.03) continue;
    const ax = positions[a * 3], bx = positions[b * 3], cx = positions[c * 3];
    if (Math.min(Math.abs(ax), Math.abs(bx), Math.abs(cx)) > 0.068 * s) continue;
    const lx = Math.min(ax, bx, cx), hx = Math.max(ax, bx, cx);
    const ly = Math.min(ay, by, cy), hy = Math.max(ay, by, cy);
    if (lx < fxMin) fxMin = lx;
    if (hx > fxMax) fxMax = hx;
    if (ly < fyMin) fyMin = ly;
    if (hy > fyMax) fyMax = hy;
    frontTris.push([ax, ay, az, bx, by, bz, cx, cy, cz, lx, hx, ly, hy]);
  }
  if (!frontTris.length) return mask;

  const inv = 1 / 0.0025;
  const gw = Math.max(1, Math.floor((fxMax - fxMin) * inv) + 1);
  const gh = Math.max(1, Math.floor((fyMax - fyMin) * inv) + 1);
  const grid = new Array(gw * gh);
  for (let i = 0; i < frontTris.length; i++) {
    const tr = frontTris[i];
    const gx0 = Math.max(0, Math.floor((tr[9] - fxMin) * inv));
    const gx1 = Math.min(gw - 1, Math.floor((tr[10] - fxMin) * inv));
    const gy0 = Math.max(0, Math.floor((tr[11] - fyMin) * inv));
    const gy1 = Math.min(gh - 1, Math.floor((tr[12] - fyMin) * inv));
    for (let gy = gy0; gy <= gy1; gy++) {
      const row = gy * gw;
      for (let gx = gx0; gx <= gx1; gx++) {
        const idx = row + gx;
        if (grid[idx]) grid[idx].push(tr);
        else grid[idx] = [tr];
      }
    }
  }

  const isLip = new Uint8Array(n);
  for (let i = 0; i < rig.lips.length; i++) isLip[rig.lips[i]] = 1;
  for (let v = 0; v < n; v++) {
    if (paint[v * 3 + 2] > 0 || isLip[v]) continue; // keep exposed vermilion lip skin outer-eligible
    const x = positions[v * 3], y = positions[v * 3 + 1], z = positions[v * 3 + 2];
    if (y < yLo || y > yHi || Math.abs(x) > 0.056 * s || z < 0.01) continue;
    const gx = Math.floor((x - fxMin) * inv), gy = Math.floor((y - fyMin) * inv);
    if (gx < 0 || gx >= gw || gy < 0 || gy >= gh) continue;
    const bucket = grid[gy * gw + gx];
    if (!bucket) continue;
    let bestZ = -9;
    for (let i = 0; i < bucket.length; i++) {
      const tr = bucket[i];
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
  if (typeId === 3) return Math.max(radiusU, radiusV * 2.75) * 1.72; // mosquito axon-reflex flare + warp margin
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
  let pullX = 0, pullY = 0, pullZ = 0;
  const tissueWeights = { dermis: 0, fat: 0, muscle: 0, tendon: 0, bone: 0, cartilage: 0, fibro: 0 };

  if (innerCavity > 0.45 || !lesions.length) {
    return { color: [r, g, b], rough, trans, oil, heightM, breach, specOcc, poreKeep, skinPull: [0, 0, 0], tissueWeights };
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
    const boundFade = 1.0 - smoothstep(L.boundR * 0.76, L.boundR * 0.98, Math.hypot(dx, dy, dz));
    const gate = facing * boundFade * (1.0 - smoothstep(slabLim * 0.65, slabLim, Math.abs(wN))) * (1.0 - smoothstep(0.08, 0.45, innerCavity));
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

      const petechAA = 1.0 - smoothstep(0.0005, 0.0018, pixFoot);
      const petech = cellularPores3(px * 820 + sx, py * 820 + sy, pz * 820 + sz)
        * smoothstep(0.08, 0.42, rNorm) * core * wFresh * petechAA * sev * (0.28 - 0.12 * melanin);
      r *= Math.exp(-petech * 0.18);
      g *= Math.exp(-petech * 0.78);
      b *= Math.exp(-petech * 0.78);

      const swell = smoothstep(0.98, 0.0, rNorm) * (1 - 0.80 * stage) * sev;
      heightM += 0.00048 * swell;
      rough = clamp(rough - 0.035 * swell, 0.14, 0.95);
      trans *= 1.0 - 0.38 * Math.max(wCore, periphW * 0.5);
    } else if (L.typeId === 2) {
      // 2. RASH: multi-island erythematous macules + distinct raised inflammatory papules + dry micro-desquamation
      const qx = u / rU + wbX * 0.62 + wmX * 0.26;
      const qy = v / rV + wbY * 0.62 + wmY * 0.26;
      const rNorm = Math.hypot(qx, qy);
      const env = 1.0 - smoothstep(0.38, 1.15, rNorm);
      const patchField = 0.44 * cgFbm3(px * 76 + sx, py * 76 + sy, pz * 76 + sz)
        + 0.34 * cgNoise3(px * 195 + sx + 8.4, py * 195 + sy + 8.4, pz * 195 + sz + 8.4)
        + 0.22 * cgNoise3(px * 440 + sx + 19.1, py * 440 + sy + 19.1, pz * 440 + sz + 19.1);
      const macule = smoothstep(0.50 - 0.22 * env * sev, 0.70 - 0.14 * env * sev, patchField)
        * (1.0 - smoothstep(0.76, 1.34, rNorm));
      const pWx = px + wfX * 0.00055, pWy = py + wfY * 0.00055, pWz = pz + wmX * 0.00055;
      const papBroad = cellularPores3(pWx * 260 + sx, pWy * 260 + sy, pWz * 260 + sz) ** 1.45;
      const papFine = cellularPores3(pWx * 590 + sx + 4.2, pWy * 590 + sy + 4.2, pWz * 590 + sz + 4.2) ** 1.55;
      const papule = clamp(0.66 * papBroad + 0.56 * papFine, 0, 1.2);
      const papuleAA = 1.0 - smoothstep(0.0008, 0.0024, pixFoot);
      const papuleMask = papule * smoothstep(0.28, 0.72, patchField) * (1.0 - smoothstep(0.35, 1.18, rNorm)) * sev;

      const heme = clamp((macule * 0.42 + papuleMask * 0.78) * sev * (1.0 - 0.45 * stage), 0.0, 1.05) * (1.0 - 0.44 * melanin);
      r *= Math.exp(-heme * 0.09);
      g *= Math.exp(-heme * 0.76);
      b *= Math.exp(-heme * 0.70);

      // Subtle dry flaky stratum-corneum micro-scales (skin-relative so never chalky white in linear RGB)
      const flake = smoothstep(0.78, 0.92, cgNoise3(px * 1350 + sx, py * 1350 + sy, pz * 1350 + sz))
        * macule * (0.20 + 0.80 * stage) * papuleAA * sev;
      r = mix(r, Math.min(0.85, r * 1.22 + 0.025), flake * 0.30);
      g = mix(g, Math.min(0.80, g * 1.24 + 0.022), flake * 0.30);
      b = mix(b, Math.min(0.78, b * 1.24 + 0.022), flake * 0.30);

      heightM += (0.00058 * papuleMask + 0.00014 * macule * sev) * papuleAA;
      rough = clamp(rough + (0.14 * macule + 0.16 * flake) * sev, 0.14, 0.95);
      oil *= 1.0 - 0.62 * macule * sev;
    } else if (L.typeId === 3) {
      // 3. MOSQUITO BITE: blotchy axon-reflex flare + organic lobulated C^2 Gaussian-paraboloid wheal dome
      //    (acute translucent capillary blanching -> day-2 pink urticarial papule) + microscopic proboscis pinpoint
      const rWhealBase = Math.max(0.0022, Math.min(rU, rV));
      const papulePhase = smoothstep(0.16, 0.68, stage);
      const rWheal = rWhealBase * mix(1.0, 0.62, papulePhase);
      const rFlare = Math.max(rU, rWhealBase * 2.75) * mix(1.0, 0.68, papulePhase);

      // Langer-line oval anisotropy + zero-anchored multi-lobe urticarial pseudopod irregularity
      const anis = 0.74 + 0.16 * fract(seed * 0.371);
      const dAnisX = u, dAnisY = v / anis;
      const rEll = Math.hypot(dAnisX, dAnisY);
      const invW = 1.0 / Math.max(0.0020, rWhealBase);
      const radialAnchor = smoothstep(0.0, rWheal * 0.45, rEll);
      const pseudoAmp = mix(1.0, 0.48, papulePhase);
      const urtX = cgNoise3(px * invW * 1.55 + sx, py * invW * 1.55 + sy, pz * invW * 1.55 + sz) - 0.5;
      const urtY = cgNoise3(px * invW * 1.55 + sx + 17.3, py * invW * 1.55 + sy + 17.3, pz * invW * 1.55 + sz + 17.3) - 0.5;
      const rWarped = Math.hypot(
        dAnisX + urtX * rWheal * 0.38 * radialAnchor * pseudoAmp,
        dAnisY + urtY * rWheal * 0.38 * radialAnchor * pseudoAmp,
      );
      const lobeMed = cgNoise3(px * invW * 3.10 + sx * 1.7 + 11.3, py * invW * 3.10 + sy * 1.7 + 11.3, pz * invW * 3.10 + sz * 1.7 + 11.3) - 0.5;
      const lobeFine = cgNoise3(px * invW * 5.80 + sx * 2.3 + 27.1, py * invW * 5.80 + sy * 2.3 + 27.1, pz * invW * 5.80 + sz * 2.3 + 27.1) - 0.5;
      const qDome = Math.max(0.0, rWarped / rWheal + radialAnchor * pseudoAmp * (0.12 * lobeMed));
      const qWheal = Math.max(0.0, qDome + radialAnchor * pseudoAmp * (0.18 * lobeMed + 0.10 * lobeFine));

      // Pure C-infinity dual-Gaussian dermal edema swelling: taut smooth 3D dome (qDome) + organic pseudopod margin (qWheal)
      const domeCore = Math.exp(-((qDome / 0.68) ** 1.90));
      const domeSkirt = Math.exp(-((qDome / 1.14) ** 1.80));
      const whealTime = 1.0 - 0.24 * smoothstep(0.08, 0.55, stage) - 0.52 * smoothstep(0.55, 1.0, stage);
      const whealDome = (0.64 * domeCore + 0.36 * domeSkirt) * whealTime * (1.0 - smoothstep(1.60, 2.20, qDome));

      // Soft diffuse rosy axon-reflex flare breaking organically into blotchy arteriolar islands
      const flareAnis = 0.84 + 0.12 * fract(seed * 0.613);
      const dFlareX = u + wbX * rFlare * 0.26 + wmX * rFlare * 0.13;
      const dFlareY = (v / flareAnis) + wbY * rFlare * 0.26 + wmY * rFlare * 0.13;
      const qFlare = Math.hypot(dFlareX, dFlareY) / Math.max(0.003, rFlare);
      const flareEnv = Math.exp(-((qFlare / 0.58) ** 1.55)) * (1.0 - smoothstep(0.70, 1.04, qFlare));
      const vascPatch = 0.54 * cgFbm3(px * 155 + sx * 1.3, py * 155 + sy * 1.3, pz * 155 + sz * 1.3)
        + 0.46 * cgNoise3(px * 330 + sx + 6.7, py * 330 + sy + 6.7, pz * 330 + sz + 6.7);
      const outerBreakup = smoothstep(0.30, 0.84, qFlare);
      const mottFlare = mix(0.76 + 0.24 * vascPatch, smoothstep(0.30, 0.78, vascPatch), outerBreakup);
      const flareTime = (1.0 - 0.66 * smoothstep(0.12, 0.68, stage)) * (1.0 - 0.32 * stage);
      const flare = flareEnv * mottFlare * flareTime;

      // Soft Gaussian capillary-compression blanching over acute wheal crown (no sharp ring outline!)
      const blanchProf = Math.exp(-((qWheal / 0.76) ** 1.68)) * (1.0 - smoothstep(1.05, 1.48, qWheal));
      const acuteBlanch = 1.0 - smoothstep(0.06, 0.46, stage);
      const wBlanch = clamp(blanchProf * acuteBlanch * sev, 0, 1);

      const bodyEry = Math.exp(-((qWheal / 0.92) ** 1.65)) * mix(0.30, 0.92, papulePhase) * (1.0 - 0.60 * smoothstep(0.68, 1.0, stage));
      const rawEry = (flare * 0.92 + bodyEry * 0.76) * (1.0 - 0.92 * wBlanch);
      const eryTotal = clamp(rawEry * sev, 0, 1.05);
      const hemeStr = eryTotal * (1.0 - 0.46 * melanin);
      r *= Math.exp(-hemeStr * 0.08);
      g *= Math.exp(-hemeStr * 0.72);
      b *= Math.exp(-hemeStr * 0.66);

      const blanchR = Math.min(0.95, baseColorLinear[0] * mix(1.04, 1.055, melanin) + mix(0.020, 0.005, melanin));
      const blanchG = Math.min(0.90, baseColorLinear[1] * mix(1.07, 1.032, melanin) + mix(0.019, 0.003, melanin));
      const blanchB = Math.min(0.84, baseColorLinear[2] * mix(1.065, 1.015, melanin) + mix(0.016, 0.002, melanin));
      const blanchMix = wBlanch * mix(0.82, 0.38, melanin);
      r = mix(r, blanchR, blanchMix);
      g = mix(g, blanchG, blanchMix);
      b = mix(b, blanchB, blanchMix);

      // Soft apical salivary hyperemia micro-blush (~0.68 mm) + microscopic feathered proboscis pinpoint (~0.18 mm)
      const punctR = Math.max(0.00018, pixFoot * 1.08);
      const punctAA = 1.0 - smoothstep(0.00055, 0.0020, pixFoot);
      const rPunct = Math.hypot(u + wfX * punctR * 0.34, v + wfY * punctR * 0.34);
      const rBlush = Math.max(0.00068, rWheal * 0.16);
      const apicalBlush = Math.exp(-((rPunct / rBlush) ** 2)) * (1.0 - 0.35 * stage) * sev;
      const blushHeme = apicalBlush * (0.34 - 0.14 * melanin);
      r *= Math.exp(-blushHeme * 0.08);
      g *= Math.exp(-blushHeme * 0.72);
      b *= Math.exp(-blushHeme * 0.68);

      const punctum = Math.exp(-((rPunct / punctR) ** 2)) * punctAA * (1.0 - 0.45 * smoothstep(0.74, 1.0, stage));
      const pW = clamp(punctum * sev, 0, 1);
      const punctHeme = pW * (0.72 - 0.25 * melanin);
      r *= Math.exp(-punctHeme * 0.50);
      g *= Math.exp(-punctHeme * 1.38);
      b *= Math.exp(-punctHeme * 1.32);
      breach = Math.max(breach, pW * 0.72);

      const rDimple = Math.max(0.00034, punctR * 1.65);
      const punctDimple = Math.exp(-((rPunct / rDimple) ** 2)) * punctAA * (1.0 - 0.50 * stage);
      const wDome = clamp(whealDome * sev, 0, 1);
      heightM += (0.00108 * whealDome - 0.000022 * punctDimple) * sev;
      rough = clamp(rough - 0.095 * wDome + 0.10 * pW, 0.14, 0.95);
      oil = clamp(oil + 0.048 * wDome * (1 - pW), 0.02, 0.65);
      trans = clamp(trans + 0.14 * wDome, 0.04, 1.0);
      poreKeep = Math.min(poreKeep, 1.0 - 0.75 * wDome);
      pullX -= (L.tangent[0] * u + L.bitangent[0] * v) * (0.10 * wDome);
      pullY -= (L.tangent[1] * u + L.bitangent[1] * v) * (0.10 * wDome);
      pullZ -= (L.tangent[2] * u + L.bitangent[2] * v) * (0.10 * wDome);
    } else if (L.typeId === 4) {
      // 4. SCRATCH: ragged torn excoriation + tight peeled matte keratin flaps -> craggy Voronoi charcoal-mahogany eschar
      const tracks = Math.max(1, Math.min(4, Math.floor(L.seedAux)));
      const hw = clamp(rV, 0.00028, 0.0028);
      const pitch = Math.max(hw * 5.4, 0.0038);
      const s = u / rU;
      if (Math.abs(s) < 1.26) {
        const bend = (wbY * 0.24 + 0.09 * Math.sin(s * 2.8 + seed)) * Math.min(rU * 0.19, 0.0080) + wfY * 0.00048;
        const aa = 1.0 - smoothstep(hw * 1.1, hw * 7.2, pixFoot);
        const pNoise = 0.74 + 0.26 * cgNoise3(px * 95 + sx, py * 95 + sy, pz * 95 + sz);
        let core = 0, lip = 0, flare = 0, nearestDv = 0, pullW = 0;
        for (let k = 0; k < 4; k++) {
          if (k >= tracks) break;
          const offIdx = k - 0.5 * (tracks - 1);
          const splay = 1.0 + 0.15 * s * Math.sin(seed + k * 1.7);
          const vTrack = offIdx * pitch * splay;
          const lenJit = 1.0 - 0.12 * Math.abs(offIdx);
          const sEff = Math.abs(s / lenJit);
          if (sEff > 1.14) continue;
          const chatter = 0.76 + 0.42 * cgNoise3(s * 14.0 + sx + k * 5.3, k * 3.1, seed)
            + 0.22 * (cgNoise3(s * 42.0 + sy, k * 7.7, seed) - 0.5);
          const wEff = Math.max(hw * clamp(chatter, 0.58, 1.42), pixFoot * 1.15);
          const dv = (v + bend) - vTrack;
          const dv2 = dv * dv;
          const rawQ = Math.abs(dv) / wEff;
          const edgeTear = ((cgNoise3(px * 760 + sx + k * 11.0, py * 760 + sy + k * 11.0, pz * 760 + sz + k * 11.0) - 0.5) * 0.34
            + (cgNoise3(px * 1950 + sy + k * 7.0, py * 1950 + sz + k * 7.0, pz * 1950 + sx + k * 7.0) - 0.5) * 0.20)
            * smoothstep(0.0, 0.45, rawQ);
          const qLat = Math.max(0.0, rawQ + edgeTear);
          const pressure = smoothstep(1.04, 0.58, sEff) * pNoise;
          const trCore = smoothstep(1.14, 0.52, qLat) * pressure;
          const trLip = smoothstep(1.56, 1.04, qLat) * smoothstep(0.58, 1.02, qLat) * pressure;
          const trFlare = Math.exp(-dv2 / (Math.max(wEff * 5.2, 0.0028) ** 2)) * smoothstep(1.10, 0.45, sEff);
          const trPull = Math.exp(-dv2 / (Math.max(wEff * 4.8, 0.0036) ** 2)) * pressure;
          if (trPull > pullW) { pullW = trPull; nearestDv = dv; }
          core = Math.min(1.0, core + trCore);
          lip = Math.min(1.0, lip + trLip);
          flare = Math.max(flare, trFlare);
        }
        if (flare > 1e-4 || core > 1e-4) {
          const wWet = 1.0 - smoothstep(0.08, 0.36, stage);
          const wScab = smoothstep(0.20, 0.44, stage) * (1.0 - smoothstep(0.76, 0.96, stage));
          const wScar = smoothstep(0.74, 0.98, stage);

          const fW = clamp(flare * sev * (1 - 0.52 * stage) * 0.68, 0, 0.85);
          r *= mix(1, mix(0.88, 0.74, melanin), fW);
          g *= mix(1, mix(0.38, 0.40, melanin), fW);
          b *= mix(1, mix(0.40, 0.43, melanin), fW);

          // Faint yellowish-tan perilesional resolving bruise stain around mature eschar (Ref 3)
          const escharHalo = flare * (1 - core) * wScab * sev * 0.38 * (1 - 0.45 * melanin);
          r *= mix(1, 0.92, escharHalo);
          g *= mix(1, 0.78, escharHalo);
          b *= mix(1, 0.56, escharHalo);

          // Tight ragged matte off-white peeled stratum-corneum flaps hugging the fresh torn rim (Ref 2)
          const flapNoise = 0.52 * cgNoise3(px * 1550 + sx, py * 1550 + sy, pz * 1550 + sz)
            + 0.48 * cgNoise3(px * 3400 + sy, py * 3400 + sz, pz * 3400 + sx);
          const keratinFlap = smoothstep(0.50, 0.74, flapNoise) * lip * (1 - 0.88 * wScab) * (1 - wScar) * aa * sev;
          r = mix(r, mix(0.80, 0.58, melanin), keratinFlap * 0.82);
          g = mix(g, mix(0.74, 0.51, melanin), keratinFlap * 0.82);
          b = mix(b, mix(0.69, 0.46, melanin), keratinFlap * 0.82);

          const bead = cgNoise3(px * 520 + sx, py * 520 + sy, pz * 520 + sz);
          const transFiss = smoothstep(0.70, 0.91, cgNoise3(u * 460 + sx, v * 110 + sy, seed * 2.3));
          const crustFbm = 0.60 * cgFbm3(px * 560 + sx * 1.4, py * 560 + sy * 1.4, pz * 560 + sz * 1.4)
            + 0.40 * cgNoise3(px * 1450 + sy, py * 1450 + sz, pz * 1450 + sx);
          const crustCrack = smoothstep(0.76, 0.92, cgNoise3(u * 520 + crustFbm * 2.4 + sx, v * 150 + sy, seed * 3.1));
          const cutMask = clamp(core * sev * (0.84 + 0.36 * aa), 0, 1);

          // Wet amber-coral serous/fibrin trough + crimson micro-fissures (Ref 2) -> craggy charcoal-mahogany eschar (Ref 3)
          const wetMix = clamp(0.45 * bead + 0.55 * transFiss, 0, 1);
          const wetR = mix(0.42, 0.12, wetMix), wetG = mix(0.068, 0.008, wetMix), wetB = mix(0.052, 0.010, wetMix);
          const scabEdge = 1.0 - smoothstep(0.22, 0.68, core);
          const plateShade = 1.0 - 0.65 * crustCrack;
          const scabR = mix((0.008 + 0.030 * crustFbm) * plateShade, 0.12, scabEdge);
          const scabG = mix((0.003 + 0.008 * crustFbm) * plateShade, 0.015, scabEdge);
          const scabB = mix((0.004 + 0.008 * crustFbm) * plateShade, 0.019, scabEdge);

          r = mix(r, wWet * wetR + wScab * scabR + wScar * 0.62, cutMask);
          g = mix(g, wWet * wetG + wScab * scabG + wScar * 0.34, cutMask);
          b = mix(b, wWet * wetB + wScab * scabB + wScar * 0.35, cutMask);
          breach = Math.max(breach, cutMask);

          // Radial skin tension puckering pleats pulling surrounding Langer lines inward toward contracted eschar (Ref 3)
          const puck = pullW * (1 - core * 0.75) * wScab * sev;
          const pleatWave = (0.65 * Math.sin(u * 460 + wmX * 3.2 + seed) + 0.35 * Math.sin(u * 940 + wfX * 2.5)) * puck * aa;
          pullX -= (L.tangent[0] * (u * 0.18) + L.bitangent[0] * nearestDv) * (0.52 * puck);
          pullY -= (L.tangent[1] * (u * 0.18) + L.bitangent[1] * nearestDv) * (0.52 * puck);
          pullZ -= (L.tangent[2] * (u * 0.18) + L.bitangent[2] * nearestDv) * (0.52 * puck);

          const furrowH = -0.00032 * wWet + (0.00040 * (0.42 + 0.85 * crustFbm) - 0.00015 * crustCrack) * wScab - 0.00008 * wScar;
          heightM += (core * furrowH + 0.00012 * lip * (1 - 0.55 * stage) + 0.000065 * keratinFlap + 0.000095 * pleatWave) * aa * sev;
          const targetRough = wWet * 0.082 + wScab * clamp(0.62 + 0.28 * (1 - crustFbm) + 0.10 * crustCrack, 0.62, 0.94) + wScar * 0.50;
          const targetOil = wWet * 0.64 + wScab * 0.06 + wScar * 0.16;
          rough = clamp(mix(rough, targetRough, cutMask) + 0.24 * keratinFlap, 0.05, 0.95);
          oil = clamp(mix(oil, targetOil, cutMask) * (1 - 0.72 * keratinFlap), 0.01, 0.78);
        }
      }
    } else if (L.typeId === 5) {
      // 5. LIGHT WOUND: diffuse hyperemia + crisp ragged discontinuous skid tracks + vivid raised dark-ruby clot pockets
      const rEll = Math.hypot(u / rU, v / rV);
      const qx = u / rU + wbX * 0.36 + wmX * 0.18 + wfX * 0.08;
      const qy = v / rV + wbY * 0.36 + wmY * 0.18 + wfY * 0.08;
      const rPatch = Math.hypot(qx, qy);
      const aa = 1.0 - smoothstep(0.00035, 0.0018, pixFoot);

      const wWet = 1.0 - smoothstep(0.10, 0.42, stage);
      const wCrust = smoothstep(0.22, 0.55, stage) * (1.0 - smoothstep(0.80, 0.98, stage));
      const wHeal = smoothstep(0.76, 1.0, stage);

      // Broad diffuse warm erythematous hyperemia over intact surrounding Langer skin (Ref 1)
      const halo = (1.0 - smoothstep(0.32, 1.56, rPatch)) * (1.0 - 0.55 * stage);
      const haloHeme = halo * sev * 0.46 * (1.0 - 0.45 * melanin);
      r *= Math.exp(-haloHeme * 0.10);
      g *= Math.exp(-haloHeme * 0.72);
      b *= Math.exp(-haloHeme * 0.68);

      // Crisp high-frequency ragged discontinuous directional skid striations leaving spared skin slivers (Ref 1)
      const vTrack = v + wbY * 0.0011 + wmY * 0.00045 + wfY * 0.00016;
      const trCoarse = cgNoise3(u * 95 + sx, vTrack * 1450 + sy, seed * 2.7);
      const trSharp = cgNoise3(u * 210 + sx + 9.2, vTrack * 3300 + sy + 4.1, seed * 6.3);
      const trStutter = cgNoise3(u * 145 + sy + 3.4, vTrack * 380 + sx, seed * 1.9);
      const skidScore = (0.48 * trCoarse + 0.52 * trSharp) * (0.52 + 0.68 * trStutter);
      const envPatch = 1.0 - smoothstep(0.42, 1.16, rPatch);

      const gougeWarp = (trCoarse - 0.5) * 0.42 * smoothstep(0.0, 0.22, rEll);
      const rGouge = Math.hypot(u / (rU * 0.46), v / (rV * 0.11)) + gougeWarp;
      const impactCore = 1.0 - smoothstep(0.24, 0.88, rGouge);
      const trackMask = smoothstep(0.66 - 0.24 * envPatch, 0.79 - 0.18 * envPatch, skidScore)
        * (1.0 - smoothstep(0.32, 1.20, rPatch));
      const denude = clamp(Math.max(trackMask, impactCore * (0.90 + 0.10 * trSharp)), 0, 1);
      const rawMask = clamp(denude * sev, 0, 1);

      // 2-3 vivid, ragged, lumpy, mirror-wet dark-ruby coagulated blood clot pockets (Ref 1)
      const signU = fract(seed * 0.73) > 0.5 ? 1 : -1;
      const signV = fract(seed * 0.19) > 0.5 ? 1 : -1;
      const p1u = (0.22 + 0.55 * fract(seed * 0.31)) * rU * signU;
      const p1v = (0.18 + 0.50 * fract(seed * 0.47)) * rV * signV;
      const p2u = -0.78 * p1u + wbX * rU * 0.25;
      const p2v = -0.85 * p1v + wbY * rV * 0.25;
      const clotLobe = 0.58 * cgFbm3(px * 480 + sx, py * 480 + sy, pz * 480 + sz)
        + 0.42 * cgNoise3(px * 1150 + sy, py * 1150 + sz, pz * 1150 + sx);
      const g1 = Math.exp(-(((u - p1u) / (rU * 0.30)) ** 2 + ((v - p1v) / (rV * 0.15)) ** 2));
      const g2 = Math.exp(-(((u - p2u) / (rU * 0.26)) ** 2 + ((v - p2v) / (rV * 0.13)) ** 2));
      const clotPocket = clamp(smoothstep(0.45, 0.60, Math.max(g1, g2) * (0.52 + 0.88 * clotLobe)) * (1.0 - smoothstep(0.82, 1.28, rPatch)) * smoothstep(0.08, 0.18, rEll), 0, 1);

      const gritNoise = 0.54 * cgNoise3(px * 1350 + sx + 3, py * 1350 + sy + 3, pz * 1350 + sz + 3)
        + 0.46 * cgNoise3(px * 2600 + sy + 7, py * 2600 + sz + 7, pz * 2600 + sx + 7);
      const gritDots = smoothstep(0.68, 0.82, gritNoise)
        * smoothstep(0.38, 0.78, skidScore) * (1.0 - smoothstep(0.20, 1.18, rPatch)) * (1.0 - 0.85 * impactCore) * aa;

      const deepTrack = clamp(smoothstep(0.56, 0.86, skidScore) * 0.75 + impactCore * 0.85, 0, 1);
      const clotW = clamp(clotPocket * 0.98 + gritDots * 0.85, 0, 1);
      const shallowR = mix(0.32, 0.34, deepTrack), shallowG = mix(0.092, 0.028, deepTrack), shallowB = mix(0.052, 0.028, deepTrack);
      const clotT = smoothstep(0.35, 0.85, clotLobe);
      const wetR = mix(shallowR, mix(0.20, 0.055, clotT), clotW);
      const wetG = mix(shallowG, mix(0.008, 0.002, clotT), clotW);
      const wetB = mix(shallowB, mix(0.011, 0.004, clotT), clotW);

      const crustPlate = smoothstep(0.34, 0.70, 0.58 * skidScore + 0.42 * clotLobe);
      const cMix = Math.max(crustPlate, clotW);
      const bedR = wetR * wWet + mix(0.30, 0.09, cMix) * wCrust + 0.64 * wHeal;
      const bedG = wetG * wWet + mix(0.075, 0.016, cMix) * wCrust + 0.36 * wHeal;
      const bedB = wetB * wWet + mix(0.062, 0.014, cMix) * wCrust + 0.38 * wHeal;

      const effMask = clamp(Math.max(rawMask, (clotPocket + gritDots * 0.85) * sev), 0, 1);
      r = mix(r, bedR, effMask);
      g = mix(g, bedG, effMask);
      b = mix(b, bedB, effMask);

      // Delicate ragged micro-scale keratin edge hugging tracks (no large white polka-dots)
      const cuff = denude * (1.0 - denude) * 4.0 * smoothstep(0.58, 0.84, cgNoise3(px * 2200 + sx, py * 2200 + sy, pz * 2200 + sz));
      const cuffW = clamp(cuff * sev * (1 - 0.7 * wHeal) * aa * (1 - clotPocket), 0, 0.55);
      r = mix(r, mix(0.76, 0.54, melanin), cuffW * 0.22);
      g = mix(g, mix(0.70, 0.48, melanin), cuffW * 0.22);
      b = mix(b, mix(0.64, 0.44, melanin), cuffW * 0.22);
      breach = Math.max(breach, effMask);

      heightM += ((-0.00024 * denude * (0.65 + 0.72 * deepTrack) + 0.00042 * clotPocket * (0.35 + 0.95 * clotLobe)) * (1 - 0.6 * wHeal) + 0.00003 * cuffW) * sev;
      const wetTrackRough = mix(0.32, 0.10, deepTrack) * (1 - 0.60 * clotPocket) + 0.048 * clotPocket;
      const targetRough = wWet * wetTrackRough + wCrust * 0.82 + wHeal * 0.54;
      const targetOil = wWet * mix(0.34, 0.86, Math.max(deepTrack * 0.65, clotPocket)) + wCrust * 0.04 + wHeal * 0.16;
      rough = clamp(mix(rough, targetRough, effMask) + 0.16 * cuffW, 0.048, 0.95);
      oil = clamp(mix(oil, targetOil, effMask), 0.02, 0.88);
    } else if (L.typeId === 6) {
      // 6. FLESH WOUND: thick scalloped rolled lips + dense dried-blood crumbs + Phase 3 subsurface anatomy
      const s = u / rU;
      if (Math.abs(s) < 1.46) {
        const sub = L.subsurface;
        const dermisM = Math.max(0.0008, sub?.dermisM > 0.0001 ? sub.dermisM : 0.0015);
        const fatM = Math.max(0.00025, sub?.fatM > 0.00005 ? sub.fatM : 0.0038);
        const deepCode = sub?.deepCode ?? 0.0;
        const fibreAngle = sub?.fibreAngleRad ?? 0.0;

        const W = Math.max(0.0018, rV);
        const vCenter = (wbY * 0.28 + wmY * 0.16) * Math.min(W * 1.25, 0.0062) + wfY * 0.00042;
        const vRel = v - vCenter;
        const dLat = Math.abs(vRel);
        const spindle = Math.max(0, 1.0 - s * s);
        const contract = 1.0 - 0.58 * smoothstep(0.55, 1.0, stage);

        // Independent left/right torn walls + inward dermal flap tab (Refs 4 & 5)
        const tearPos = 0.76 + 0.34 * cgFbm3(s * 3.4 + seed * 1.7, 1.7, seed) + 0.18 * cgNoise3(s * 9.2 + seed * 3.1, 4.3, seed);
        const tearNeg = 0.76 + 0.34 * cgFbm3(s * 3.1 + seed * 3.1 + 11.3, 8.2, seed) + 0.18 * cgNoise3(s * 8.7 + seed * 1.7 + 19.1, 2.9, seed);
        const flapCenter = (fract(seed * 0.417) - 0.5) * 0.75;
        const flapNotch = 0.24 * Math.exp(-(((s - flapCenter) / 0.23) ** 2));
        const sideMix = smoothstep(-W * 0.45, W * 0.45, vRel);
        const asymTear = mix(tearNeg, Math.max(0.38, tearPos - flapNotch), sideMix);
        const halfGape = W * (spindle ** 0.70) * asymTear * contract;

        const wWet = 1.0 - smoothstep(0.12, 0.48, stage);
        const wClot = smoothstep(0.24, 0.58, stage) * (1.0 - smoothstep(0.78, 0.98, stage));
        const wScar = smoothstep(0.76, 1.0, stage);

        const haloNorm = Math.hypot(s * 0.86, vRel / Math.max(W * 2.9, 0.011));
        const contusion = (1.0 - smoothstep(0.20, 0.98, haloNorm + 0.18 * wbX)) * (1.0 - 0.55 * stage);
        const contHeme = contusion * sev * 0.42 * (1.0 - 0.42 * melanin);
        r *= Math.exp(-contHeme * 0.18);
        g *= Math.exp(-contHeme * 0.72);
        b *= Math.exp(-contHeme * 0.58);

        const edgeBand = Math.max(0.00040, pixFoot * 1.25);
        const edgeBandH = Math.max(0.00090, pixFoot * 2.4);
        const inGash = halfGape > 1e-5 && Math.abs(s) < 1.02
          ? smoothstep(halfGape + edgeBand, Math.max(0, halfGape - edgeBand), dLat)
          : 0;
        const inGashH = halfGape > 1e-5 && Math.abs(s) < 1.02
          ? smoothstep(halfGape + edgeBandH, Math.max(0, halfGape - edgeBandH), dLat)
          : 0;
        const depthFrac = halfGape > 1e-5
          ? clamp(1.0 - ((dLat / (halfGape + 1e-5)) ** 2), 0, 1) * (spindle ** 0.42)
          : 0;
        const marginDist = Math.max(0, dLat - halfGape);

        // Thick, fleshy, bulbous scalloped 3D rolled lips (Ref 5) + moist everted inner rim + blanched dermal tab (Ref 4)
        const lipWidth = clamp(W * 0.56, 0.0022, 0.0046);
        const buckle = clamp(
          0.62 + 0.52 * cgFbm3(px * 155 + sx, py * 155 + sy, pz * 155 + sz)
            + 0.34 * (cgNoise3(px * 430 + sy, py * 430 + sz, pz * 430 + sx) - 0.5),
          0.30,
          1.45,
        );
        const lipDist = dLat - (halfGape + lipWidth * 0.42);
        const marginRoll = Math.exp(-0.5 * ((lipDist / (lipWidth * 0.55)) ** 2)) * smoothstep(1.12, 0.05, Math.abs(s)) * buckle;
        r *= mix(1, 0.78, marginRoll * sev * 0.52);
        g *= mix(1, 0.25, marginRoll * sev * 0.52);
        b *= mix(1, 0.28, marginRoll * sev * 0.52);

        const evertedLip = Math.exp(-0.5 * (((dLat - (halfGape + 0.00055)) / 0.00105) ** 2))
          * smoothstep(1.06, 0.06, Math.abs(s)) * buckle * (1 - 0.55 * inGash) * (1 - wScar * 0.7);
        const evW = clamp(evertedLip * sev * 0.62, 0, 0.78);
        r = mix(r, 0.44, evW);
        g = mix(g, 0.11, evW);
        b = mix(b, 0.12, evW);

        const tabWeight = smoothstep(0.82, 1.15, buckle);
        const ischemicRim = Math.exp(-0.5 * (((dLat - (halfGape + 0.00042)) / 0.00042) ** 2))
          * smoothstep(1.02, 0.10, Math.abs(s)) * tabWeight * (1 - inGash) * (1 - 0.65 * wScar);
        const blanchW = clamp(ischemicRim * sev * 0.56, 0, 0.64);
        r = mix(r, Math.min(0.86, baseColorLinear[0] * 1.12 + 0.065), blanchW);
        g = mix(g, Math.min(0.72, baseColorLinear[1] * 0.96 + 0.042), blanchW);
        b = mix(b, Math.min(0.68, baseColorLinear[2] * 0.94 + 0.038), blanchW);

        // Dense granular dried-blood crumbs, crusty dark-mahogany rim clots & Langer-ridge smears (Refs 4 & 5)
        const splatEnv = Math.exp(-marginDist / Math.max(W * 2.3, 0.010)) * smoothstep(1.16, 0.04, Math.abs(s))
          * (0.45 + 0.85 * cgFbm3(px * 135 + sx + 6.1, py * 135 + sy + 6.1, pz * 135 + sz + 6.1));
        const grainCoarse = cgNoise3(px * 680 + sx + 2.3, py * 680 + sy + 2.3, pz * 680 + sz + 2.3);
        const grainFine = cgNoise3(px * 1750 + sy + 5.7, py * 1750 + sz + 5.7, pz * 1750 + sx + 5.7);
        const grainMicro = cgNoise3(px * 3400 + sz, py * 3400 + sx, pz * 3400 + sy);
        const wipeStreak = cgFbm3(u * 130 + sx + 4, v * 320 + sy + 4, seed * 2.1);
        const asymSide = vRel > 0 ? 1.0 : 0.66;
        const rimClot = Math.exp(-0.5 * (((dLat - (halfGape + 0.00085)) / 0.0011) ** 2))
          * smoothstep(0.46, 0.74, 0.55 * wipeStreak + 0.45 * grainCoarse) * smoothstep(1.08, 0.04, Math.abs(s));
        const specks = smoothstep(0.63, 0.75, (0.52 * grainCoarse + 0.48 * grainFine) * (0.65 + 0.55 * splatEnv))
          * smoothstep(0.18, 0.55, splatEnv) * (0.55 + 0.45 * grainMicro);
        const smudge = asymSide * Math.exp(-marginDist / Math.max(W * 1.45, 0.0052))
          * smoothstep(0.56, 0.84, 0.70 * wipeStreak + 0.30 * grainCoarse) * smoothstep(1.04, 0.12, Math.abs(s));
        const crustResidue = clamp((Math.max(rimClot * 0.96, specks * 0.94) + smudge * 0.48) * (1 - inGash) * (1 - wScar) * sev, 0, 0.95);
        const resDark = 0.40 + 0.60 * grainFine;
        r = mix(r, (0.028 + 0.088 * resDark) * mix(0.8, 1.15, wWet), crustResidue);
        g = mix(g, 0.004 + 0.010 * resDark, crustResidue);
        b = mix(b, 0.005 + 0.009 * resDark, crustResidue);

        const lipPull = Math.exp(-marginDist / Math.max(W * 1.8, 0.0055)) * (1 - inGash) * sev * (0.35 + 0.65 * stage);
        const sgnV = vRel >= 0 ? 1 : -1;
        pullX += L.bitangent[0] * sgnV * 0.00055 * lipPull;
        pullY += L.bitangent[1] * sgnV * 0.00055 * lipPull;
        pullZ += L.bitangent[2] * sgnV * 0.00055 * lipPull;

        const clotWarpX = (cgFbm3(px * 145 + sx, py * 145 + sy, pz * 145 + sz) - 0.47) * 0.0032;
        const clotWarpY = (cgFbm3(px * 145 + sx + 13.7, py * 145 + sy + 13.7, pz * 145 + sz + 13.7) - 0.47) * 0.0032;
        const clotWarpZ = (cgFbm3(px * 145 + sx + 29.1, py * 145 + sy + 29.1, pz * 145 + sz + 29.1) - 0.47) * 0.0032;
        const wcx = px + clotWarpX, wcy = py + clotWarpY, wcz = pz + clotWarpZ;
        const clotBroad = cgFbm3(wcx * 235 + sx * 1.7, wcy * 235 + sy * 1.7, wcz * 235 + sz * 1.7) - 0.47;
        const clotFbm = cgFbm3(wcx * 510 + sx * 2.3, wcy * 510 + sy * 2.3, wcz * 510 + sz * 2.3) - 0.47;
        const clotFine = cgNoise3(wcx * 1020 + sy, wcy * 1020 + sz, wcz * 1020 + sx) - 0.5;
        const clotMounds = clotBroad * 0.95 + clotFbm * 0.58 + clotFine * 0.22;
        let floorRelief = clotMounds;
        const gashW = clamp(inGash * sev, 0, 1);
        if (gashW > 1e-4) {
          const rawSev = clamp(L.severity, 0.05, 1.0);
          const maxDepthM = (0.0022 + 0.0105 * (rawSev ** 1.15)) * clamp(W / 0.0048, 0.65, 1.45) * contract;
          const cutDepthM = maxDepthM * (Math.max(0, depthFrac) ** 0.72);
          const transBand = 0.00055;

          const wDermis = 1.0 - smoothstep(Math.max(0, dermisM - transBand * 0.6), dermisM + transBand * 0.6, cutDepthM);
          const wDeep = smoothstep(Math.max(0, dermisM + fatM - transBand), dermisM + fatM + transBand, cutDepthM);
          const wFat = Math.max(0, 1.0 - wDermis - wDeep);

          tissueWeights.dermis = Math.max(tissueWeights.dermis, wDermis * gashW);
          tissueWeights.fat = Math.max(tissueWeights.fat, wFat * gashW);

          // Layer 1: Moist pink-coral cut reticular dermis shelf + severed arterioles
          const arteriole = cellularPores3(px * 960 + sx, py * 960 + sy, pz * 960 + sz);
          const dermR = mix(0.56, 0.22, arteriole), dermG = mix(0.21, 0.016, arteriole), dermB = mix(0.19, 0.018, arteriole);

          // Layer 2: Domain-warped plump golden-yellow subcutaneous adipose cushions + wavy crimson septa
          const lobA = voronoiLobule3(px * 290 + sx * 1.3, py * 290 + sy * 1.3, pz * 290 + sz * 1.3);
          const lobB = voronoiLobule3(px * 660 + sx * 2.1, py * 660 + sy * 2.1, pz * 660 + sz * 2.1);
          const fatDome = clamp(lobA[0] * (0.76 + 0.28 * lobB[0]), 0, 1);
          const fatSepta = clamp(
            (1.0 - smoothstep(0.03, 0.22, lobA[1])) * (0.55 + 0.45 * cgNoise3(px * 880 + sx, py * 880 + sy, pz * 880 + sz)) * 0.92
              + (1.0 - smoothstep(0.02, 0.16, lobB[1])) * 0.28,
            0,
            1,
          );
          const fatR = mix(0.76, 0.20, fatSepta * 0.88);
          const fatG = mix(0.50, 0.018, fatSepta * 0.88);
          const fatB = mix(0.105, 0.020, fatSepta * 0.88);
          const fatBlood = 0.03 + 0.10 * (1.0 - fatDome) + 0.68 * fatSepta;

          // Layer 3: Deep anatomical structure (aperiodic warped muscle / silvery collagen cords / ivory Haversian bone / cartilage)
          const ca = Math.cos(fibreAngle), sa = Math.sin(fibreAngle);
          const uFib = u * ca + v * sa;
          const vFib = -u * sa + v * ca;
          const fibWarpX = cgFbm3(uFib * 95 + sx, vFib * 240 + sy, seed * 3.7) - 0.47;
          const fibWarpY = cgFbm3(uFib * 110 + sy + 7.1, vFib * 260 + sx + 4.3, seed * 5.1) - 0.47;
          const uW = uFib + fibWarpX * 0.0042;
          const vW = vFib + fibWarpY * 0.0020;

          let deepR = 0.22, deepG = 0.016, deepB = 0.018;
          let deepBump = clotMounds;
          let deepBlood = clamp(0.48 - 0.58 * clotMounds + 0.24 * smoothstep(0.32, 0.92, depthFrac), 0.10, 0.96);

          if (deepCode < 1.5) {
            const tendonMix = clamp(deepCode, 0, 1);
            tissueWeights.muscle = Math.max(tissueWeights.muscle, wDeep * (1 - tendonMix) * gashW);
            tissueWeights.tendon = Math.max(tissueWeights.tendon, wDeep * tendonMix * gashW);

            // Aperiodic domain-warped skeletal muscle myofibrils + chaotic wet clot mounds (zero polygons / zero stripes)
            const fascA = cgFbm3(uW * 125 + sx, vW * 680 + sy, seed * 2.3);
            const fascB = cgNoise3(uW * 270 + sy, vW * 1550 + sx, seed * 6.7);
            const fascGrain = clamp(0.56 * fascA + 0.44 * fascB, 0, 1);
            const perimysium = smoothstep(0.75, 0.93, cgNoise3(uW * 150 + sz, vW * 860 + sx, seed * 4.9));
            const musR = mix(mix(0.085, 0.30, fascGrain), 0.46, perimysium * 0.36);
            const musG = mix(mix(0.005, 0.022, fascGrain), 0.18, perimysium * 0.36);
            const musB = mix(mix(0.007, 0.024, fascGrain), 0.18, perimysium * 0.36);
            const musBump = clamp((fascGrain - 0.48) * 0.48 + clotMounds * 0.85, -0.75, 0.75);
            const musBlood = clamp(0.48 - 0.58 * clotMounds + 0.24 * smoothstep(0.32, 0.92, depthFrac), 0.10, 0.96);

            // Pearlescent silvery-ivory rounded collagen tendon macro-cords + paratenon vessels
            const cordCleft = Math.abs(cgNoise3(uW * 70 + sy, vW * 380 + sx, seed * 1.7) - 0.5) * 2.0;
            const cordCrown = smoothstep(0.04, 0.42, cordCleft);
            const fibril = cgNoise3(uW * 220, vW * 2400, seed * 4.4);
            const tenR = mix(0.30, 0.68 + 0.10 * fibril, cordCrown);
            const tenG = mix(0.032, 0.63 + 0.09 * fibril, cordCrown);
            const tenB = mix(0.034, 0.54 + 0.08 * fibril, cordCrown);
            const tenBump = (cordCrown - 0.42) * 0.58 + (fibril - 0.5) * 0.14;
            const tenBlood = mix(0.72, 0.045, cordCrown);

            deepR = mix(musR, tenR, tendonMix);
            deepG = mix(musG, tenG, tendonMix);
            deepB = mix(musB, tenB, tendonMix);
            deepBump = mix(musBump, tenBump, tendonMix);
            deepBlood = mix(musBlood, tenBlood, tendonMix);
          } else if (deepCode < 2.5) {
            tissueWeights.bone = Math.max(tissueWeights.bone, wDeep * gashW);
            const boneGrain = 0.60 * cgNoise3(u * 130 + sx, v * 820 + sy, seed * 2.9)
              + 0.40 * cgNoise3(u * 280 + sy, v * 1750 + sx, seed * 5.3);
            const periosteum = 1.0 - smoothstep(0.0, 0.50, wDeep);
            const rivulet = smoothstep(0.74, 0.88, cgFbm3(px * 220 + sx, py * 220 + sy, pz * 220 + sz))
              * smoothstep(0.0025, 0.0070, Math.hypot(u, v));
            deepR = mix(0.74 + 0.06 * boneGrain, 0.38, periosteum * 0.65);
            deepG = mix(0.67 + 0.05 * boneGrain, 0.048, periosteum * 0.65);
            deepB = mix(0.54 + 0.04 * boneGrain, 0.045, periosteum * 0.65);
            deepBump = (boneGrain - 0.5) * 0.14;
            deepBlood = mix(0.035 + 0.035 * (1.0 - boneGrain), 0.78, clamp(periosteum * 0.85 + rivulet * 0.90, 0, 1));
          } else if (deepCode < 3.5) {
            tissueWeights.cartilage = Math.max(tissueWeights.cartilage, wDeep * gashW);
            const chondral = cgNoise3(px * 380 + sx, py * 380 + sy, pz * 380 + sz);
            deepR = 0.64 + 0.05 * chondral;
            deepG = 0.68 + 0.05 * chondral;
            deepB = 0.67 + 0.05 * chondral;
            deepBump = (chondral - 0.5) * 0.12;
            deepBlood = 0.05 + 0.04 * (1.0 - chondral);
          } else {
            tissueWeights.fibro = Math.max(tissueWeights.fibro, wDeep * gashW);
            const stroma = smoothstep(0.58, 0.84, cgFbm3(px * 340 + sx, py * 340 + sy, pz * 340 + sz));
            deepR = mix(0.64, 0.58, stroma);
            deepG = mix(0.45, 0.44, stroma);
            deepB = mix(0.14, 0.40, stroma);
            deepBump = (fatDome - 0.42) * 0.72;
            deepBlood = fatBlood;
          }

          floorRelief = clamp(
            wDermis * (clotFbm * 0.48)
              + wFat * ((fatDome - 0.45) * 0.90 - fatSepta * 0.25)
              + wDeep * deepBump,
            -0.75,
            0.75,
          );
          const dermBlood = 0.14 + 0.22 * smoothstep(0.0, 0.35, depthFrac);
          const tisR = dermR * Math.exp(-dermBlood * 1.05) * wDermis
            + fatR * Math.exp(-fatBlood * 1.05) * wFat
            + deepR * Math.exp(-deepBlood * 1.05) * wDeep;
          const tisG = dermG * Math.exp(-dermBlood * 5.80) * wDermis
            + fatG * Math.exp(-fatBlood * 5.80) * wFat
            + deepG * Math.exp(-deepBlood * 5.80) * wDeep;
          const tisB = dermB * Math.exp(-dermBlood * 6.10) * wDermis
            + fatB * Math.exp(-fatBlood * 6.10) * wFat
            + deepB * Math.exp(-deepBlood * 6.10) * wDeep;

          const undercut = smoothstep(0.01, 0.12, depthFrac) * (1.0 - smoothstep(0.14, 0.38, depthFrac));
          const cavityAO = (1.0 - 0.48 * (Math.max(0, depthFrac) ** 0.80) * sev * (1 - 0.65 * wScar))
            * (1.0 - 0.52 * undercut * (1 - wScar));

          const clotR = 0.068 + 0.055 * (clotFbm + 0.5), clotG = 0.009, clotB = 0.010;
          const scarR = 0.58, scarG = 0.31, scarB = 0.34;
          r = mix(r, (tisR * wWet + clotR * wClot + scarR * wScar) * cavityAO, gashW);
          g = mix(g, (tisG * wWet + clotG * wClot + scarG * wScar) * cavityAO, gashW);
          b = mix(b, (tisB * wWet + clotB * wClot + scarB * wScar) * cavityAO, gashW);
          breach = Math.max(breach, gashW);

          const wetRough = wWet * 0.050 + wClot * 0.76 + wScar * 0.48;
          const wetOil = wWet * 0.84 + wClot * 0.05 + wScar * 0.18;
          rough = clamp(mix(rough, wetRough, gashW), 0.045, 0.95);
          oil = clamp(mix(oil, wetOil, gashW), 0.02, 0.90);
          trans *= 1.0 - 0.70 * gashW * (1 - wScar);
          specOcc = Math.min(specOcc, 1.0 - 0.45 * deepBlood * gashW * wClot);
        }

        if (evW > 0.02) {
          rough = clamp(mix(rough, 0.17, evW), 0.05, 0.95);
          oil = clamp(mix(oil, 0.55, evW), 0.02, 0.90);
        }
        if (crustResidue > 0.02) {
          rough = clamp(mix(rough, mix(0.66, 0.22, rimClot * wWet), crustResidue), 0.05, 0.95);
          oil = clamp(mix(oil, mix(0.05, 0.48, rimClot * wWet), crustResidue), 0.02, 0.85);
        }
        const aaFloor = 1.0 - smoothstep(0.00055, 0.0022, pixFoot);
        heightM += (-0.00195 * (depthFrac ** 0.65) * inGashH * (1 - 0.65 * wScar)
          + 0.00125 * marginRoll * (1 - 0.5 * stage)
          + 0.00072 * floorRelief * aaFloor * inGashH * (1 - wScar)
          + 0.00024 * rimClot * (1 - inGash) * (1 - wScar)) * sev;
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
    skinPull: [pullX, pullY, pullZ],
    tissueWeights,
  };
}

// ---------------------------------------------------------------------------
// GLSL ES 3.0 Fragment Evaluator for `createRealisticSkinMaterial`
// (Zero derivatives inside non-uniform branches; uses hoisted `pixFoot`!)
// ---------------------------------------------------------------------------

const LOBULE_CELLS = cellSearch({ lo: '0.14', span: '0.72', reach: 1, hit: 'if ( dist2 < d1 ) { d2 = d1; d1 = dist2; } else if ( dist2 < d2 ) d2 = dist2;' });

// Only in shaders with HB_DAMAGE defined: it doubles the skin shader, which DirectX is slow to compile. See `prepare` below.
export const DAMAGE_SKIN_GLSL = /* glsl */`
#ifdef HB_DAMAGE
uniform int uDamageCount;
uniform sampler2D uDamageTex;

// Domain-warped 3D organic cellular cushion field (rounded biological lobes, zero straight polygon walls)
vec2 hbVoronoiLobule( vec3 p ) {
  vec3 warp = vec3(
    cgNoise( p * 0.52 + vec3( 3.1, 7.4, 1.9 ) ) - 0.5,
    cgNoise( p * 0.52 + vec3( 14.3, 2.8, 9.2 ) ) - 0.5,
    cgNoise( p * 0.52 + vec3( 6.7, 19.1, 4.5 ) ) - 0.5
  ) * 0.68;
  p += warp;
  float d1 = 8.0;
  float d2 = 8.0;
  ${LOBULE_CELLS}
  float r1 = sqrt( d1 );
  float r2 = sqrt( d2 );
  float edge = r2 - r1;
  float cleft = smoothstep( 0.0, 0.38, edge );
  float crown = 1.0 - 0.48 * clamp( d1 / 0.52, 0.0, 1.0 );
  float dome = cleft * cleft * ( 3.0 - 2.0 * cleft ) * crown;
  return vec2( dome, edge );
}

#endif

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

#ifdef HB_DAMAGE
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
    vec4 row0 = texelFetch( uDamageTex, ivec2( 0, i ), 0 );
    vec3 d = restP - row0.xyz;
    float boundR = row0.w;
    if ( dot( d, d ) > boundR * boundR ) continue;

    vec4 row1 = texelFetch( uDamageTex, ivec2( 1, i ), 0 );
    vec3 n0 = row1.xyz;
    float facing = smoothstep( -0.12, 0.28, dot( nRest, n0 ) );
    float wN = dot( d, n0 );
    float slabLim = clamp( boundR * 0.72, 0.0055, 0.036 );
    float boundFade = 1.0 - smoothstep( boundR * 0.76, boundR * 0.98, length( d ) );
    float gate = facing * boundFade * ( 1.0 - smoothstep( slabLim * 0.65, slabLim, abs( wN ) ) ) * innerGate;
    if ( gate <= 0.0001 ) continue;

    vec4 row2 = texelFetch( uDamageTex, ivec2( 2, i ), 0 );
    vec4 row3 = texelFetch( uDamageTex, ivec2( 3, i ), 0 );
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

      float petechAA = 1.0 - smoothstep( 0.0005, 0.0018, pixFoot );
      float petech = petechAA > 0.01
        ? hbCellularPores( restP * 820.0 + sVec ) * smoothstep( 0.08, 0.42, rNorm ) * core * wFresh * petechAA * sev * ( 0.28 - 0.12 * melanin )
        : 0.0;
      res.color *= exp( -petech * vec3( 0.18, 0.78, 0.78 ) );

      float swell = smoothstep( 0.98, 0.0, rNorm ) * ( 1.0 - 0.80 * stage ) * sev;
      res.heightM += 0.00048 * swell;
      res.rough = clamp( res.rough - 0.035 * swell, 0.14, 0.95 );
      res.trans *= 1.0 - 0.38 * max( wCore, periphW * 0.5 );

    } else if ( typeId < 2.5 ) {
      // 2. RASH: multi-island erythematous macules + distinct raised inflammatory papules + dry micro-desquamation
      vec2 q = vec2( u / rU, v / rV ) + wBroad * 0.62 + wMed * 0.26;
      float rNorm = length( q );
      float env = 1.0 - smoothstep( 0.38, 1.15, rNorm );
      float patchField = 0.44 * cgFbm( restP * 76.0 + sVec )
        + 0.34 * cgNoise( restP * 195.0 + sVec + 8.4 )
        + 0.22 * cgNoise( restP * 440.0 + sVec + 19.1 );
      float macule = smoothstep( 0.50 - 0.22 * env * sev, 0.70 - 0.14 * env * sev, patchField )
        * ( 1.0 - smoothstep( 0.76, 1.34, rNorm ) );
      float papuleAA = 1.0 - smoothstep( 0.0008, 0.0024, pixFoot );
      vec3 pWarp = restP + vec3( wFine.x, wFine.y, wMed.x ) * 0.00055;
      float papule = papuleAA > 0.01
        ? clamp(
            0.66 * pow( hbCellularPores( pWarp * 260.0 + sVec ), 1.45 )
              + 0.56 * pow( hbCellularPores( pWarp * 590.0 + sVec + 4.2 ), 1.55 ),
            0.0,
            1.2
          )
        : 0.0;
      float papuleMask = papule * smoothstep( 0.28, 0.72, patchField ) * ( 1.0 - smoothstep( 0.35, 1.18, rNorm ) ) * sev;

      float heme = clamp( ( macule * 0.42 + papuleMask * 0.78 ) * sev * ( 1.0 - 0.45 * stage ), 0.0, 1.05 ) * ( 1.0 - 0.44 * melanin );
      res.color *= exp( -heme * vec3( 0.09, 0.76, 0.70 ) );

      float flake = smoothstep( 0.78, 0.92, cgNoise( restP * 1350.0 + sVec ) )
        * macule * ( 0.20 + 0.80 * stage ) * papuleAA * sev;
      res.color = mix( res.color, min( vec3( 0.85, 0.80, 0.78 ), res.color * vec3( 1.22, 1.24, 1.24 ) + vec3( 0.025, 0.022, 0.022 ) ), flake * 0.30 );

      res.heightM += ( 0.00058 * papuleMask + 0.00014 * macule * sev ) * papuleAA;
      res.rough = clamp( res.rough + ( 0.14 * macule + 0.16 * flake ) * sev, 0.14, 0.95 );
      res.oil *= 1.0 - 0.62 * macule * sev;

    } else if ( typeId < 3.5 ) {
      // 3. MOSQUITO BITE: blotchy axon-reflex flare + organic lobulated C^2 Gaussian-paraboloid wheal dome
      //    (acute translucent capillary blanching -> day-2 pink urticarial papule) + microscopic proboscis pinpoint
      float rWhealBase = max( 0.0022, min( rU, rV ) );
      float papulePhase = smoothstep( 0.16, 0.68, stage );
      float rWheal = rWhealBase * mix( 1.0, 0.62, papulePhase );
      float rFlare = max( rU, rWhealBase * 2.75 ) * mix( 1.0, 0.68, papulePhase );

      float anis = 0.74 + 0.16 * fract( seed * 0.371 );
      vec2 dAnis = vec2( u, v / anis );
      float rEll = length( dAnis );
      float invW = 1.0 / max( 0.0020, rWhealBase );
      float radialAnchor = smoothstep( 0.0, rWheal * 0.45, rEll );
      float pseudoAmp = mix( 1.0, 0.48, papulePhase );
      vec2 wUrt = vec2(
        cgNoise( restP * ( invW * 1.55 ) + sVec ) - 0.5,
        cgNoise( restP * ( invW * 1.55 ) + sVec + 17.3 ) - 0.5
      );
      float rWarped = length( dAnis + wUrt * ( rWheal * 0.38 * radialAnchor * pseudoAmp ) );
      float lobeMed = cgNoise( restP * ( invW * 3.10 ) + sVec * 1.7 + 11.3 ) - 0.5;
      float lobeFine = cgNoise( restP * ( invW * 5.80 ) + sVec * 2.3 + 27.1 ) - 0.5;
      float qDome = max( 0.0, ( rWarped / rWheal ) + radialAnchor * pseudoAmp * ( 0.12 * lobeMed ) );
      float qWheal = max( 0.0, qDome + radialAnchor * pseudoAmp * ( 0.18 * lobeMed + 0.10 * lobeFine ) );

      float domeCore = exp( -pow( qDome / 0.68, 1.90 ) );
      float domeSkirt = exp( -pow( qDome / 1.14, 1.80 ) );
      float whealTime = 1.0 - 0.24 * smoothstep( 0.08, 0.55, stage ) - 0.52 * smoothstep( 0.55, 1.0, stage );
      float whealDome = ( 0.64 * domeCore + 0.36 * domeSkirt ) * whealTime * ( 1.0 - smoothstep( 1.60, 2.20, qDome ) );

      float flareAnis = 0.84 + 0.12 * fract( seed * 0.613 );
      vec2 dFlare = vec2( u, v / flareAnis ) + wBroad * ( rFlare * 0.26 ) + wMed * ( rFlare * 0.13 );
      float qFlare = length( dFlare ) / max( 0.003, rFlare );
      float flareEnv = exp( -pow( qFlare / 0.58, 1.55 ) ) * ( 1.0 - smoothstep( 0.70, 1.04, qFlare ) );
      float vascPatch = 0.54 * cgFbm( restP * 155.0 + sVec * 1.3 ) + 0.46 * cgNoise( restP * 330.0 + sVec + 6.7 );
      float outerBreakup = smoothstep( 0.30, 0.84, qFlare );
      float mottFlare = mix( 0.76 + 0.24 * vascPatch, smoothstep( 0.30, 0.78, vascPatch ), outerBreakup );
      float flareTime = ( 1.0 - 0.66 * smoothstep( 0.12, 0.68, stage ) ) * ( 1.0 - 0.32 * stage );
      float flare = flareEnv * mottFlare * flareTime;

      float blanchProf = exp( -pow( qWheal / 0.76, 1.68 ) ) * ( 1.0 - smoothstep( 1.05, 1.48, qWheal ) );
      float acuteBlanch = 1.0 - smoothstep( 0.06, 0.46, stage );
      float wBlanch = clamp( blanchProf * acuteBlanch * sev, 0.0, 1.0 );

      float bodyEry = exp( -pow( qWheal / 0.92, 1.65 ) ) * mix( 0.30, 0.92, papulePhase ) * ( 1.0 - 0.60 * smoothstep( 0.68, 1.0, stage ) );
      float rawEry = ( flare * 0.92 + bodyEry * 0.76 ) * ( 1.0 - 0.92 * wBlanch );
      float eryTotal = clamp( rawEry * sev, 0.0, 1.05 );
      float hemeStr = eryTotal * ( 1.0 - 0.46 * melanin );
      res.color *= exp( -hemeStr * vec3( 0.08, 0.72, 0.66 ) );

      vec3 blanch = min(
        vec3( 0.95, 0.90, 0.84 ),
        baseCol * mix( vec3( 1.04, 1.07, 1.065 ), vec3( 1.055, 1.032, 1.015 ), melanin )
          + mix( vec3( 0.020, 0.019, 0.016 ), vec3( 0.005, 0.003, 0.002 ), melanin )
      );
      res.color = mix( res.color, blanch, wBlanch * mix( 0.82, 0.38, melanin ) );

      float punctR = max( 0.00018, pixFoot * 1.08 );
      float punctAA = 1.0 - smoothstep( 0.00055, 0.0020, pixFoot );
      float rPunct = length( vec2( u, v ) + wFine * ( punctR * 0.34 ) );
      float rBlush = max( 0.00068, rWheal * 0.16 );
      float apicalBlush = exp( -pow( rPunct / rBlush, 2.0 ) ) * ( 1.0 - 0.35 * stage ) * sev;
      float blushHeme = apicalBlush * ( 0.34 - 0.14 * melanin );
      res.color *= exp( -blushHeme * vec3( 0.08, 0.72, 0.68 ) );

      float punctum = exp( -pow( rPunct / punctR, 2.0 ) ) * punctAA * ( 1.0 - 0.45 * smoothstep( 0.74, 1.0, stage ) );
      float pW = clamp( punctum * sev, 0.0, 1.0 );
      float punctHeme = pW * ( 0.72 - 0.25 * melanin );
      res.color *= exp( -punctHeme * vec3( 0.50, 1.38, 1.32 ) );
      res.breach = max( res.breach, pW * 0.72 );

      float rDimple = max( 0.00034, punctR * 1.65 );
      float punctDimple = exp( -pow( rPunct / rDimple, 2.0 ) ) * punctAA * ( 1.0 - 0.50 * stage );
      float wDome = clamp( whealDome * sev, 0.0, 1.0 );
      res.heightM += ( 0.00108 * whealDome - 0.000022 * punctDimple ) * sev;
      res.rough = clamp( res.rough - 0.095 * wDome + 0.10 * pW, 0.14, 0.95 );
      res.oil = clamp( res.oil + 0.048 * wDome * ( 1.0 - pW ), 0.02, 0.65 );
      res.trans = clamp( res.trans + 0.14 * wDome, 0.04, 1.0 );
      res.poreKeep = min( res.poreKeep, 1.0 - 0.75 * wDome );
      res.skinPull -= ( t0 * u + b0 * v ) * ( 0.10 * wDome );

    } else if ( typeId < 4.5 ) {
      // 4. SCRATCH (Refs 2 & 3: ragged torn excoriation + tight peeled matte keratin flaps -> craggy Voronoi charcoal-mahogany eschar)
      int tracks = int( clamp( floor( seedAux ), 1.0, 4.0 ) );
      float fTracks = float( tracks );
      float hw = clamp( rV, 0.00028, 0.0028 );
      float pitch = max( hw * 5.4, 0.0038 );
      float s = u / rU;
      if ( abs( s ) < 1.26 ) {
        float bend = ( wBroad.y * 0.24 + 0.09 * sin( s * 2.8 + seed ) ) * min( rU * 0.19, 0.0080 ) + wFine.y * 0.00048;
        float aa = 1.0 - smoothstep( hw * 1.1, hw * 7.2, pixFoot );
        float pNoise = 0.74 + 0.26 * cgNoise( restP * 95.0 + sVec );
        float core = 0.0;
        float lip = 0.0;
        float flare = 0.0;
        float nearestDv = 0.0;
        float pullW = 0.0;
        for ( int k = 0; k < 4; k++ ) {
          if ( k >= tracks ) break;
          float offIdx = float( k ) - 0.5 * ( fTracks - 1.0 );
          float splay = 1.0 + 0.15 * s * sin( seed + float( k ) * 1.7 );
          float vTrack = offIdx * pitch * splay;
          float lenJit = 1.0 - 0.12 * abs( offIdx );
          float sEff = abs( s / lenJit );
          if ( sEff > 1.14 ) continue;
          float chatter = 0.76 + 0.42 * cgNoise( vec3( s * 14.0 + sVec.x + float( k ) * 5.3, float( k ) * 3.1, seed ) )
            + 0.22 * ( cgNoise( vec3( s * 42.0 + sVec.y, float( k ) * 7.7, seed ) ) - 0.5 );
          float wEff = max( hw * clamp( chatter, 0.58, 1.42 ), pixFoot * 1.15 );
          float dv = ( v + bend ) - vTrack;
          float dv2 = dv * dv;
          float rawQ = abs( dv ) / wEff;
          float edgeTear = ( ( cgNoise( restP * 760.0 + sVec + float( k ) * 11.0 ) - 0.5 ) * 0.34
            + ( cgNoise( restP * 1950.0 + sVec.yzx + float( k ) * 7.0 ) - 0.5 ) * 0.20 )
            * smoothstep( 0.0, 0.45, rawQ );
          float qLat = max( 0.0, rawQ + edgeTear );
          float pressure = smoothstep( 1.04, 0.58, sEff ) * pNoise;
          float trCore = smoothstep( 1.14, 0.52, qLat ) * pressure;
          float trLip = smoothstep( 1.56, 1.04, qLat ) * smoothstep( 0.58, 1.02, qLat ) * pressure;
          float trFlare = exp( -dv2 / pow( max( wEff * 5.2, 0.0028 ), 2.0 ) ) * smoothstep( 1.10, 0.45, sEff );
          float trPull = exp( -dv2 / pow( max( wEff * 4.8, 0.0036 ), 2.0 ) ) * pressure;
          if ( trPull > pullW ) {
            pullW = trPull;
            nearestDv = dv;
          }
          core = min( 1.0, core + trCore );
          lip = min( 1.0, lip + trLip );
          flare = max( flare, trFlare );
        }
        if ( flare > 0.0001 || core > 0.0001 ) {
          float wWet = 1.0 - smoothstep( 0.08, 0.36, stage );
          float wScab = smoothstep( 0.20, 0.44, stage ) * ( 1.0 - smoothstep( 0.76, 0.96, stage ) );
          float wScar = smoothstep( 0.74, 0.98, stage );

          float fW = clamp( flare * sev * ( 1.0 - 0.52 * stage ) * 0.68, 0.0, 0.85 );
          res.color *= mix( vec3( 1.0 ), mix( vec3( 0.88, 0.38, 0.40 ), vec3( 0.74, 0.40, 0.43 ), melanin ), fW );

          float escharHalo = flare * ( 1.0 - core ) * wScab * sev * 0.38 * ( 1.0 - 0.45 * melanin );
          res.color *= mix( vec3( 1.0 ), vec3( 0.92, 0.78, 0.56 ), escharHalo );

          float flapNoise = 0.52 * cgNoise( restP * 1550.0 + sVec ) + 0.48 * cgNoise( restP * 3400.0 + sVec.yzx );
          float keratinFlap = smoothstep( 0.50, 0.74, flapNoise ) * lip * ( 1.0 - 0.88 * wScab ) * ( 1.0 - wScar ) * aa * sev;
          res.color = mix( res.color, mix( vec3( 0.80, 0.74, 0.69 ), vec3( 0.58, 0.51, 0.46 ), melanin ), keratinFlap * 0.82 );

          float bead = cgNoise( restP * 520.0 + sVec );
          float transFiss = smoothstep( 0.70, 0.91, cgNoise( vec3( u * 460.0 + sVec.x, v * 110.0 + sVec.y, seed * 2.3 ) ) );
          float crustFbm = 0.60 * cgFbm( restP * 560.0 + sVec * 1.4 ) + 0.40 * cgNoise( restP * 1450.0 + sVec.yzx );
          float crustCrack = smoothstep( 0.76, 0.92, cgNoise( vec3( u * 520.0 + crustFbm * 2.4 + sVec.x, v * 150.0 + sVec.y, seed * 3.1 ) ) );
          float cutMask = clamp( core * sev * ( 0.84 + 0.36 * aa ), 0.0, 1.0 );

          vec3 wetCol = mix( vec3( 0.42, 0.068, 0.052 ), vec3( 0.12, 0.008, 0.010 ), clamp( 0.45 * bead + 0.55 * transFiss, 0.0, 1.0 ) );
          float scabEdge = 1.0 - smoothstep( 0.22, 0.68, core );
          float plateShade = 1.0 - 0.65 * crustCrack;
          vec3 scabCol = mix(
            vec3( 0.008 + 0.030 * crustFbm, 0.003 + 0.008 * crustFbm, 0.004 + 0.008 * crustFbm ) * plateShade,
            vec3( 0.12, 0.015, 0.019 ),
            scabEdge
          );
          vec3 furrowCol = wetCol * wWet + scabCol * wScab + vec3( 0.62, 0.34, 0.35 ) * wScar;
          res.color = mix( res.color, furrowCol, cutMask );
          res.breach = max( res.breach, cutMask );

          float puck = pullW * ( 1.0 - core * 0.75 ) * wScab * sev;
          float pleatWave = ( 0.65 * sin( u * 460.0 + wMed.x * 3.2 + seed ) + 0.35 * sin( u * 940.0 + wFine.x * 2.5 ) ) * puck * aa;
          res.skinPull -= ( t0 * ( u * 0.18 ) + b0 * nearestDv ) * ( 0.52 * puck );

          float furrowH = -0.00032 * wWet + ( 0.00040 * ( 0.42 + 0.85 * crustFbm ) - 0.00015 * crustCrack ) * wScab - 0.00008 * wScar;
          res.heightM += ( core * furrowH + 0.00012 * lip * ( 1.0 - 0.55 * stage ) + 0.000065 * keratinFlap + 0.000095 * pleatWave ) * aa * sev;
          float targetRough = wWet * 0.082 + wScab * clamp( 0.62 + 0.28 * ( 1.0 - crustFbm ) + 0.10 * crustCrack, 0.62, 0.94 ) + wScar * 0.50;
          float targetOil = wWet * 0.64 + wScab * 0.06 + wScar * 0.16;
          res.rough = clamp( mix( res.rough, targetRough, cutMask ) + 0.24 * keratinFlap, 0.05, 0.95 );
          res.oil = clamp( mix( res.oil, targetOil, cutMask ) * ( 1.0 - 0.72 * keratinFlap ), 0.01, 0.78 );
        }
      }

    } else if ( typeId < 5.5 ) {
      // 5. LIGHT WOUND (Ref 1: diffuse hyperemia + crisp ragged skid tracks + vivid raised dark-ruby clot pockets)
      float rEll = length( vec2( u / rU, v / rV ) );
      vec2 q = vec2( u / rU, v / rV ) + wBroad * 0.36 + wMed * 0.18 + wFine * 0.08;
      float rPatch = length( q );
      float aa = 1.0 - smoothstep( 0.00035, 0.0018, pixFoot );

      float wWet = 1.0 - smoothstep( 0.10, 0.42, stage );
      float wCrust = smoothstep( 0.22, 0.55, stage ) * ( 1.0 - smoothstep( 0.80, 0.98, stage ) );
      float wHeal = smoothstep( 0.76, 1.0, stage );

      float halo = ( 1.0 - smoothstep( 0.32, 1.56, rPatch ) ) * ( 1.0 - 0.55 * stage );
      float haloHeme = halo * sev * 0.46 * ( 1.0 - 0.45 * melanin );
      res.color *= exp( -haloHeme * vec3( 0.10, 0.72, 0.68 ) );

      float vTrack = v + wBroad.y * 0.0011 + wMed.y * 0.00045 + wFine.y * 0.00016;
      float trCoarse = cgNoise( vec3( u * 95.0 + sVec.x, vTrack * 1450.0 + sVec.y, seed * 2.7 ) );
      float trSharp = cgNoise( vec3( u * 210.0 + sVec.x + 9.2, vTrack * 3300.0 + sVec.y + 4.1, seed * 6.3 ) );
      float trStutter = cgNoise( vec3( u * 145.0 + sVec.y + 3.4, vTrack * 380.0 + sVec.x, seed * 1.9 ) );
      float skidScore = ( 0.48 * trCoarse + 0.52 * trSharp ) * ( 0.52 + 0.68 * trStutter );
      float envPatch = 1.0 - smoothstep( 0.42, 1.16, rPatch );

      float gougeWarp = ( trCoarse - 0.5 ) * 0.42 * smoothstep( 0.0, 0.22, rEll );
      float rGouge = length( vec2( u / ( rU * 0.46 ), v / ( rV * 0.11 ) ) ) + gougeWarp;
      float impactCore = 1.0 - smoothstep( 0.24, 0.88, rGouge );
      float trackMask = smoothstep( 0.66 - 0.24 * envPatch, 0.79 - 0.18 * envPatch, skidScore )
        * ( 1.0 - smoothstep( 0.32, 1.20, rPatch ) );
      float denude = clamp( max( trackMask, impactCore * ( 0.90 + 0.10 * trSharp ) ), 0.0, 1.0 );
      float rawMask = clamp( denude * sev, 0.0, 1.0 );

      float signU = fract( seed * 0.73 ) > 0.5 ? 1.0 : -1.0;
      float signV = fract( seed * 0.19 ) > 0.5 ? 1.0 : -1.0;
      float p1u = ( 0.22 + 0.55 * fract( seed * 0.31 ) ) * rU * signU;
      float p1v = ( 0.18 + 0.50 * fract( seed * 0.47 ) ) * rV * signV;
      float p2u = -0.78 * p1u + wBroad.x * rU * 0.25;
      float p2v = -0.85 * p1v + wBroad.y * rV * 0.25;
      float clotLobe = 0.58 * cgFbm( restP * 480.0 + sVec ) + 0.42 * cgNoise( restP * 1150.0 + sVec.yzx );
      float g1 = exp( -( pow( ( u - p1u ) / ( rU * 0.30 ), 2.0 ) + pow( ( v - p1v ) / ( rV * 0.15 ), 2.0 ) ) );
      float g2 = exp( -( pow( ( u - p2u ) / ( rU * 0.26 ), 2.0 ) + pow( ( v - p2v ) / ( rV * 0.13 ), 2.0 ) ) );
      float clotPocket = clamp( smoothstep( 0.45, 0.60, max( g1, g2 ) * ( 0.52 + 0.88 * clotLobe ) ) * ( 1.0 - smoothstep( 0.82, 1.28, rPatch ) ) * smoothstep( 0.08, 0.18, rEll ), 0.0, 1.0 );

      float gritNoise = 0.54 * cgNoise( restP * 1350.0 + sVec + 3.0 ) + 0.46 * cgNoise( restP * 2600.0 + sVec.yzx + 7.0 );
      float gritDots = smoothstep( 0.68, 0.82, gritNoise )
        * smoothstep( 0.38, 0.78, skidScore ) * ( 1.0 - smoothstep( 0.20, 1.18, rPatch ) ) * ( 1.0 - 0.85 * impactCore ) * aa;

      float deepTrack = clamp( smoothstep( 0.56, 0.86, skidScore ) * 0.75 + impactCore * 0.85, 0.0, 1.0 );
      float clotW = clamp( clotPocket * 0.98 + gritDots * 0.85, 0.0, 1.0 );
      float clotT = smoothstep( 0.35, 0.85, clotLobe );
      vec3 wetBed = mix(
        mix( vec3( 0.32, 0.092, 0.052 ), vec3( 0.34, 0.028, 0.028 ), deepTrack ),
        mix( vec3( 0.20, 0.008, 0.011 ), vec3( 0.055, 0.002, 0.004 ), clotT ),
        clotW
      );
      float crustPlate = smoothstep( 0.34, 0.70, 0.58 * skidScore + 0.42 * clotLobe );
      vec3 crustBed = mix( vec3( 0.30, 0.075, 0.062 ), vec3( 0.09, 0.016, 0.014 ), max( crustPlate, clotW ) );
      vec3 bedCol = wetBed * wWet + crustBed * wCrust + vec3( 0.64, 0.36, 0.38 ) * wHeal;
      float effMask = clamp( max( rawMask, ( clotPocket + gritDots * 0.85 ) * sev ), 0.0, 1.0 );
      res.color = mix( res.color, bedCol, effMask );

      float cuff = denude * ( 1.0 - denude ) * 4.0 * smoothstep( 0.58, 0.84, cgNoise( restP * 2200.0 + sVec ) );
      float cuffW = clamp( cuff * sev * ( 1.0 - 0.7 * wHeal ) * aa * ( 1.0 - clotPocket ), 0.0, 0.55 );
      res.color = mix( res.color, mix( vec3( 0.76, 0.70, 0.64 ), vec3( 0.54, 0.48, 0.44 ), melanin ), cuffW * 0.22 );
      res.breach = max( res.breach, effMask );

      res.heightM += ( ( -0.00024 * denude * ( 0.65 + 0.72 * deepTrack ) + 0.00042 * clotPocket * ( 0.35 + 0.95 * clotLobe ) ) * ( 1.0 - 0.6 * wHeal ) + 0.00003 * cuffW ) * sev;
      float wetTrackRough = mix( 0.32, 0.10, deepTrack ) * ( 1.0 - 0.60 * clotPocket ) + 0.048 * clotPocket;
      float targetRough = wWet * wetTrackRough + wCrust * 0.82 + wHeal * 0.54;
      float targetOil = wWet * mix( 0.34, 0.86, max( deepTrack * 0.65, clotPocket ) ) + wCrust * 0.04 + wHeal * 0.16;
      res.rough = clamp( mix( res.rough, targetRough, effMask ) + 0.16 * cuffW, 0.048, 0.95 );
      res.oil = clamp( mix( res.oil, targetOil, effMask ), 0.02, 0.88 );

    } else {
      // 6. FLESH WOUND (Refs 4 & 5 + Phase 3 Anatomy: thick rolled lips, dense crumbs, Voronoi fat, aperiodic muscle/tendon/bone)
      float s = u / rU;
      if ( abs( s ) < 1.46 ) {
        vec4 row4 = texelFetch( uDamageTex, ivec2( 4, i ), 0 );
        float dermisM = max( 0.0008, row4.x > 0.0001 ? row4.x : 0.0015 );
        float fatM = max( 0.00025, row4.y > 0.00005 ? row4.y : 0.0038 );
        float deepCode = row4.z;
        float fibreAngle = row4.w;

        float W = max( 0.0018, rV );
        float vCenter = ( wBroad.y * 0.28 + wMed.y * 0.16 ) * min( W * 1.25, 0.0062 ) + wFine.y * 0.00042;
        float vRel = v - vCenter;
        float dLat = abs( vRel );
        float spindle = max( 0.0, 1.0 - s * s );
        float contract = 1.0 - 0.58 * smoothstep( 0.55, 1.0, stage );

        float tearPos = 0.76 + 0.34 * cgFbm( vec3( s * 3.4 + seed * 1.7, 1.7, seed ) )
          + 0.18 * cgNoise( vec3( s * 9.2 + seed * 3.1, 4.3, seed ) );
        float tearNeg = 0.76 + 0.34 * cgFbm( vec3( s * 3.1 + seed * 3.1 + 11.3, 8.2, seed ) )
          + 0.18 * cgNoise( vec3( s * 8.7 + seed * 1.7 + 19.1, 2.9, seed ) );
        float flapCenter = ( fract( seed * 0.417 ) - 0.5 ) * 0.75;
        float flapNotch = 0.24 * exp( -pow( ( s - flapCenter ) / 0.23, 2.0 ) );
        float sideMix = smoothstep( -W * 0.45, W * 0.45, vRel );
        float asymTear = mix( tearNeg, max( 0.38, tearPos - flapNotch ), sideMix );
        float halfGape = W * pow( spindle, 0.70 ) * asymTear * contract;

        float wWet = 1.0 - smoothstep( 0.12, 0.48, stage );
        float wClot = smoothstep( 0.24, 0.58, stage ) * ( 1.0 - smoothstep( 0.78, 0.98, stage ) );
        float wScar = smoothstep( 0.76, 1.0, stage );

        float haloNorm = length( vec2( s * 0.86, vRel / max( W * 2.9, 0.011 ) ) );
        float contusion = ( 1.0 - smoothstep( 0.20, 0.98, haloNorm + 0.18 * wBroad.x ) ) * ( 1.0 - 0.55 * stage );
        float contHeme = contusion * sev * 0.42 * ( 1.0 - 0.42 * melanin );
        res.color *= exp( -contHeme * vec3( 0.18, 0.72, 0.58 ) );

        float edgeBand = max( 0.00040, pixFoot * 1.25 );
        float edgeBandH = max( 0.00090, pixFoot * 2.4 );
        float inGash = ( halfGape > 0.00001 && abs( s ) < 1.02 )
          ? smoothstep( halfGape + edgeBand, max( 0.0, halfGape - edgeBand ), dLat )
          : 0.0;
        float inGashH = ( halfGape > 0.00001 && abs( s ) < 1.02 )
          ? smoothstep( halfGape + edgeBandH, max( 0.0, halfGape - edgeBandH ), dLat )
          : 0.0;
        float depthFrac = halfGape > 0.00001
          ? clamp( 1.0 - pow( dLat / ( halfGape + 0.00001 ), 2.0 ), 0.0, 1.0 ) * pow( spindle, 0.42 )
          : 0.0;
        float marginDist = max( 0.0, dLat - halfGape );

        float lipWidth = clamp( W * 0.56, 0.0022, 0.0046 );
        float buckle = clamp(
          0.62 + 0.52 * cgFbm( restP * 155.0 + sVec ) + 0.34 * ( cgNoise( restP * 430.0 + sVec.yzx ) - 0.5 ),
          0.30,
          1.45
        );
        float lipDist = dLat - ( halfGape + lipWidth * 0.42 );
        float marginRoll = exp( -0.5 * pow( lipDist / ( lipWidth * 0.55 ), 2.0 ) ) * smoothstep( 1.12, 0.05, abs( s ) ) * buckle;
        res.color *= mix( vec3( 1.0 ), vec3( 0.78, 0.25, 0.28 ), marginRoll * sev * 0.52 );

        float evertedLip = exp( -0.5 * pow( ( dLat - ( halfGape + 0.00055 ) ) / 0.00105, 2.0 ) )
          * smoothstep( 1.06, 0.06, abs( s ) ) * buckle * ( 1.0 - 0.55 * inGash ) * ( 1.0 - wScar * 0.7 );
        float evW = clamp( evertedLip * sev * 0.62, 0.0, 0.78 );
        res.color = mix( res.color, vec3( 0.44, 0.11, 0.12 ), evW );

        float tabWeight = smoothstep( 0.82, 1.15, buckle );
        float ischemicRim = exp( -0.5 * pow( ( dLat - ( halfGape + 0.00042 ) ) / 0.00042, 2.0 ) )
          * smoothstep( 1.02, 0.10, abs( s ) ) * tabWeight * ( 1.0 - inGash ) * ( 1.0 - 0.65 * wScar );
        vec3 blanchedCol = min( vec3( 0.86, 0.72, 0.68 ), baseCol * vec3( 1.12, 0.96, 0.94 ) + vec3( 0.065, 0.042, 0.038 ) );
        res.color = mix( res.color, blanchedCol, clamp( ischemicRim * sev * 0.56, 0.0, 0.64 ) );

        float splatEnv = exp( -marginDist / max( W * 2.3, 0.010 ) ) * smoothstep( 1.16, 0.04, abs( s ) )
          * ( 0.45 + 0.85 * cgFbm( restP * 135.0 + sVec + 6.1 ) );
        float grainCoarse = cgNoise( restP * 680.0 + sVec + 2.3 );
        float grainFine = cgNoise( restP * 1750.0 + sVec.yzx + 5.7 );
        float grainMicro = cgNoise( restP * 3400.0 + sVec.zxy );
        float wipeStreak = cgFbm( vec3( u * 130.0 + sVec.x + 4.0, v * 320.0 + sVec.y + 4.0, seed * 2.1 ) );
        float asymSide = vRel > 0.0 ? 1.0 : 0.66;
        float rimClot = exp( -0.5 * pow( ( dLat - ( halfGape + 0.00085 ) ) / 0.0011, 2.0 ) )
          * smoothstep( 0.46, 0.74, 0.55 * wipeStreak + 0.45 * grainCoarse ) * smoothstep( 1.08, 0.04, abs( s ) );
        float specks = smoothstep( 0.63, 0.75, ( 0.52 * grainCoarse + 0.48 * grainFine ) * ( 0.65 + 0.55 * splatEnv ) )
          * smoothstep( 0.18, 0.55, splatEnv ) * ( 0.55 + 0.45 * grainMicro );
        float smudge = asymSide * exp( -marginDist / max( W * 1.45, 0.0052 ) )
          * smoothstep( 0.56, 0.84, 0.70 * wipeStreak + 0.30 * grainCoarse ) * smoothstep( 1.04, 0.12, abs( s ) );
        float crustResidue = clamp( ( max( rimClot * 0.96, specks * 0.94 ) + smudge * 0.48 ) * ( 1.0 - inGash ) * ( 1.0 - wScar ) * sev, 0.0, 0.95 );
        float resDark = 0.40 + 0.60 * grainFine;
        res.color = mix(
          res.color,
          vec3( ( 0.028 + 0.088 * resDark ) * mix( 0.8, 1.15, wWet ), 0.004 + 0.010 * resDark, 0.005 + 0.009 * resDark ),
          crustResidue
        );

        float lipPull = exp( -marginDist / max( W * 1.8, 0.0055 ) ) * ( 1.0 - inGash ) * sev * ( 0.35 + 0.65 * stage );
        float sgnV = vRel >= 0.0 ? 1.0 : -1.0;
        res.skinPull += b0 * ( sgnV * 0.00055 * lipPull );

        vec3 clotWarp = vec3(
          cgFbm( restP * 145.0 + sVec ) - 0.47,
          cgFbm( restP * 145.0 + sVec + 13.7 ) - 0.47,
          cgFbm( restP * 145.0 + sVec + 29.1 ) - 0.47
        ) * 0.0032;
        vec3 wClotP = restP + clotWarp;
        float clotBroad = cgFbm( wClotP * 235.0 + sVec * 1.7 ) - 0.47;
        float clotFbm = cgFbm( wClotP * 510.0 + sVec * 2.3 ) - 0.47;
        float clotFine = cgNoise( wClotP * 1020.0 + sVec.yzx ) - 0.5;
        float clotMounds = clotBroad * 0.95 + clotFbm * 0.58 + clotFine * 0.22;
        float floorRelief = clotMounds;
        float gashW = clamp( inGash * sev, 0.0, 1.0 );
        if ( gashW > 0.0001 ) {
          float rawSev = clamp( row3.y, 0.05, 1.0 );
          float maxDepthM = ( 0.0022 + 0.0105 * pow( rawSev, 1.15 ) ) * clamp( W / 0.0048, 0.65, 1.45 ) * contract;
          float cutDepthM = maxDepthM * pow( max( 0.0, depthFrac ), 0.72 );
          float transBand = 0.00055;

          float wDermis = 1.0 - smoothstep( max( 0.0, dermisM - transBand * 0.6 ), dermisM + transBand * 0.6, cutDepthM );
          float wDeep = smoothstep( max( 0.0, dermisM + fatM - transBand ), dermisM + fatM + transBand, cutDepthM );
          float wFat = max( 0.0, 1.0 - wDermis - wDeep );

          float arteriole = pixFoot < 0.0022 ? hbCellularPores( restP * 960.0 + sVec ) : 0.20;
          vec3 dermCol = mix( vec3( 0.56, 0.21, 0.19 ), vec3( 0.22, 0.016, 0.018 ), arteriole );

          vec2 lobA = ( wFat > 0.01 || deepCode >= 3.5 ) && pixFoot < 0.0028 ? hbVoronoiLobule( restP * 290.0 + sVec * 1.3 ) : vec2( 0.5, 0.25 );
          vec2 lobB = ( wFat > 0.01 || deepCode >= 3.5 ) && pixFoot < 0.0018 ? hbVoronoiLobule( restP * 660.0 + sVec * 2.1 ) : vec2( 0.5, 0.25 );
          float fatDome = clamp( lobA.x * ( 0.76 + 0.28 * lobB.x ), 0.0, 1.0 );
          float fatSepta = clamp(
            ( 1.0 - smoothstep( 0.03, 0.22, lobA.y ) ) * ( 0.55 + 0.45 * cgNoise( restP * 880.0 + sVec ) ) * 0.92
              + ( 1.0 - smoothstep( 0.02, 0.16, lobB.y ) ) * 0.28,
            0.0,
            1.0
          );
          vec3 fatCol = mix( vec3( 0.76, 0.50, 0.105 ), vec3( 0.20, 0.018, 0.020 ), fatSepta * 0.88 );
          float fatBlood = 0.03 + 0.10 * ( 1.0 - fatDome ) + 0.68 * fatSepta;

          float ca = cos( fibreAngle );
          float sa = sin( fibreAngle );
          float uFib = u * ca + v * sa;
          float vFib = -u * sa + v * ca;
          float fibWarpX = cgFbm( vec3( uFib * 95.0 + sVec.x, vFib * 240.0 + sVec.y, seed * 3.7 ) ) - 0.47;
          float fibWarpY = cgFbm( vec3( uFib * 110.0 + sVec.y + 7.1, vFib * 260.0 + sVec.x + 4.3, seed * 5.1 ) ) - 0.47;
          float uW = uFib + fibWarpX * 0.0042;
          float vW = vFib + fibWarpY * 0.0020;

          vec3 deepCol = vec3( 0.22, 0.016, 0.018 );
          float deepBump = clotMounds;
          float deepBlood = clamp( 0.48 - 0.58 * clotMounds + 0.24 * smoothstep( 0.32, 0.92, depthFrac ), 0.10, 0.96 );

          if ( deepCode < 1.5 ) {
            float tendonMix = clamp( deepCode, 0.0, 1.0 );
            float fascA = cgFbm( vec3( uW * 125.0 + sVec.x, vW * 680.0 + sVec.y, seed * 2.3 ) );
            float fascB = cgNoise( vec3( uW * 270.0 + sVec.y, vW * 1550.0 + sVec.x, seed * 6.7 ) );
            float fascGrain = clamp( 0.56 * fascA + 0.44 * fascB, 0.0, 1.0 );
            float perimysium = smoothstep( 0.75, 0.93, cgNoise( vec3( uW * 150.0 + sVec.z, vW * 860.0 + sVec.x, seed * 4.9 ) ) );
            vec3 musCol = mix(
              mix( vec3( 0.085, 0.005, 0.007 ), vec3( 0.30, 0.022, 0.024 ), fascGrain ),
              vec3( 0.46, 0.18, 0.18 ),
              perimysium * 0.36
            );
            float musBump = clamp( ( fascGrain - 0.48 ) * 0.48 + clotMounds * 0.85, -0.75, 0.75 );
            float musBlood = clamp( 0.48 - 0.58 * clotMounds + 0.24 * smoothstep( 0.32, 0.92, depthFrac ), 0.10, 0.96 );

            float cordCleft = abs( cgNoise( vec3( uW * 70.0 + sVec.y, vW * 380.0 + sVec.x, seed * 1.7 ) ) - 0.5 ) * 2.0;
            float cordCrown = smoothstep( 0.04, 0.42, cordCleft );
            float fibril = cgNoise( vec3( uW * 220.0, vW * 2400.0, seed * 4.4 ) );
            vec3 tenCol = mix(
              vec3( 0.30, 0.032, 0.034 ),
              vec3( 0.68 + 0.10 * fibril, 0.63 + 0.09 * fibril, 0.54 + 0.08 * fibril ),
              cordCrown
            );
            float tenBump = ( cordCrown - 0.42 ) * 0.58 + ( fibril - 0.5 ) * 0.14;
            float tenBlood = mix( 0.72, 0.045, cordCrown );

            deepCol = mix( musCol, tenCol, tendonMix );
            deepBump = mix( musBump, tenBump, tendonMix );
            deepBlood = mix( musBlood, tenBlood, tendonMix );
          } else if ( deepCode < 2.5 ) {
            float boneGrain = 0.60 * cgNoise( vec3( u * 130.0 + sVec.x, v * 820.0 + sVec.y, seed * 2.9 ) )
              + 0.40 * cgNoise( vec3( u * 280.0 + sVec.y, v * 1750.0 + sVec.x, seed * 5.3 ) );
            float periosteum = 1.0 - smoothstep( 0.0, 0.50, wDeep );
            float rivulet = smoothstep( 0.74, 0.88, cgFbm( restP * 220.0 + sVec ) )
              * smoothstep( 0.0025, 0.0070, length( vec2( u, v ) ) );
            deepCol = mix(
              vec3( 0.74 + 0.06 * boneGrain, 0.67 + 0.05 * boneGrain, 0.54 + 0.04 * boneGrain ),
              vec3( 0.38, 0.048, 0.045 ),
              periosteum * 0.65
            );
            deepBump = ( boneGrain - 0.5 ) * 0.14;
            deepBlood = mix( 0.035 + 0.035 * ( 1.0 - boneGrain ), 0.78, clamp( periosteum * 0.85 + rivulet * 0.90, 0.0, 1.0 ) );
          } else if ( deepCode < 3.5 ) {
            float chondral = cgNoise( restP * 380.0 + sVec );
            deepCol = vec3( 0.64, 0.68, 0.67 ) + vec3( chondral * 0.05 );
            deepBump = ( chondral - 0.5 ) * 0.12;
            deepBlood = 0.05 + 0.04 * ( 1.0 - chondral );
          } else {
            float stroma = smoothstep( 0.58, 0.84, cgFbm( restP * 340.0 + sVec ) );
            deepCol = mix( vec3( 0.64, 0.45, 0.14 ), vec3( 0.58, 0.44, 0.40 ), stroma );
            deepBump = ( fatDome - 0.42 ) * 0.72;
            deepBlood = fatBlood;
          }

          floorRelief = clamp(
            wDermis * ( clotFbm * 0.48 )
              + wFat * ( ( fatDome - 0.45 ) * 0.90 - fatSepta * 0.25 )
              + wDeep * deepBump,
            -0.75,
            0.75
          );
          float dermBlood = 0.14 + 0.22 * smoothstep( 0.0, 0.35, depthFrac );
          vec3 tissueCol = dermCol * exp( -dermBlood * vec3( 1.05, 5.80, 6.10 ) ) * wDermis
            + fatCol * exp( -fatBlood * vec3( 1.05, 5.80, 6.10 ) ) * wFat
            + deepCol * exp( -deepBlood * vec3( 1.05, 5.80, 6.10 ) ) * wDeep;

          float undercut = smoothstep( 0.01, 0.12, depthFrac ) * ( 1.0 - smoothstep( 0.14, 0.38, depthFrac ) );
          float cavityAO = ( 1.0 - 0.48 * pow( max( 0.0, depthFrac ), 0.80 ) * sev * ( 1.0 - 0.65 * wScar ) )
            * ( 1.0 - 0.52 * undercut * ( 1.0 - wScar ) );
          vec3 clotCol = vec3( 0.068 + 0.055 * ( clotFbm + 0.5 ), 0.009, 0.010 );
          vec3 scarCol = vec3( 0.58, 0.31, 0.34 );
          vec3 gashCol = ( tissueCol * wWet + clotCol * wClot + scarCol * wScar ) * cavityAO;

          res.color = mix( res.color, gashCol, gashW );
          res.breach = max( res.breach, gashW );
          res.rough = clamp( mix( res.rough, wWet * 0.050 + wClot * 0.76 + wScar * 0.48, gashW ), 0.045, 0.95 );
          res.oil = clamp( mix( res.oil, wWet * 0.84 + wClot * 0.05 + wScar * 0.18, gashW ), 0.02, 0.90 );
          res.trans *= 1.0 - 0.70 * gashW * ( 1.0 - wScar );
          res.specOcc = min( res.specOcc, 1.0 - 0.45 * deepBlood * gashW * wClot );
        }
        if ( evW > 0.02 ) {
          res.rough = clamp( mix( res.rough, 0.17, evW ), 0.05, 0.95 );
          res.oil = clamp( mix( res.oil, 0.55, evW ), 0.02, 0.90 );
        }
        if ( crustResidue > 0.02 ) {
          res.rough = clamp( mix( res.rough, mix( 0.66, 0.22, rimClot * wWet ), crustResidue ), 0.05, 0.95 );
          res.oil = clamp( mix( res.oil, mix( 0.05, 0.48, rimClot * wWet ), crustResidue ), 0.02, 0.85 );
        }
        float aaFloor = 1.0 - smoothstep( 0.00055, 0.0022, pixFoot );
        res.heightM += ( -0.00195 * pow( depthFrac, 0.65 ) * inGashH * ( 1.0 - 0.65 * wScar )
          + 0.00125 * marginRoll * ( 1.0 - 0.5 * stage )
          + 0.00072 * floorRelief * aaFloor * inGashH * ( 1.0 - wScar )
          + 0.00024 * rimClot * ( 1.0 - inGash ) * ( 1.0 - wScar ) ) * sev;
      }
    }
  }
  return res;
}
#endif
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
 * `body` and `head` meshes, sharing one `5 x 32` RGBA32F GPU lesion table (including per-lesion
 * Phase 3 subsurface anatomy stratigraphy) and driving 3D macro soft-tissue vertex sculpting
 * alongside sub-millimetre shader relief.
 */
export function createDamageController(people, character, { innerMask = null } = {}) {
  const bodyMesh = character.meshes?.body;
  const headMesh = character.meshes?.head;
  if (!bodyMesh || !headMesh) throw new Error('Character lacks body/head skin meshes');

  let cavityMask = innerMask;
  const getCavityMask = () => (cavityMask ??= computeInnerCavityMask(
    character.damageBasePositions ?? character.rest.positions,
    people.faces,
    people.paint,
    people.rig,
  ));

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

  /** Put the wounds into the skin shader. It stays there, so that healing and hurting do not compile it again. */
  function prepare() {
    for (const { mesh } of meshSnapshots) {
      const mat = mesh.material;
      if (!mat.userData.uniforms?.uDamageCount || mat.defines?.HB_DAMAGE) continue;
      mat.defines = { ...mat.defines, HB_DAMAGE: 1 };
      mat.needsUpdate = true;
    }
  }

  function syncGpuAndGeometry() {
    if (lesions.length > MAX_DAMAGES) {
      // Keep highest-severity / most recent lesions within GPU cap
      lesions = lesions.slice(lesions.length - MAX_DAMAGES);
    }
    texData.fill(0);
    for (let i = 0; i < lesions.length; i++) {
      const L = lesions[i];
      const base = i * 20;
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

      const sub = L.subsurface;
      texData[base + 16] = sub ? sub.dermisM : 0.0015;
      texData[base + 17] = sub ? sub.fatM : 0.0038;
      texData[base + 18] = sub ? sub.deepCode : 0.0;
      texData[base + 19] = sub ? sub.fibreAngleRad : 0.0;
    }
    damageTex.needsUpdate = true;
    countBox.value = lesions.length;
    if (lesions.length) prepare();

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

    const cm = getCavityMask();
    let bestHit = null;
    for (let t = 0; t < faces.length; t += 3) {
      const ia = faces[t], ib = faces[t + 1], ic = faces[t + 2];
      if (paint[ia * 3 + 2] > 0 || paint[ib * 3 + 2] > 0 || paint[ic * 3 + 2] > 0) continue;
      if (cm && (cm[ia] > 0.5 || cm[ib] > 0.5 || cm[ic] > 0.5)) continue;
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
        if (paint[v * 3 + 2] > 0 || (cm && cm[v] > 0.5)) continue;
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
        innerMask: getCavityMask(),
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

    const subsurface = querySubsurfaceAt(people, character, frame.position, frame.tangent, frame.bitangent);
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
      subsurface,
      exposedTissue: null,
    };
    entry.exposedTissue = classifyExposedWoundTissue(entry);
    entry.boundR = computeLesionBoundRadius(entry);
    return entry;
  }

  const controller = {
    texture: damageTex,
    /** Compile the skin with wounds from the start, where they are sure to come, rather than at the first one. */
    prepare,
    get count() { return lesions.length; },
    list() {
      return lesions.map((l) => ({
        ...l,
        center: [...l.center],
        normal: [...l.normal],
        tangent: [...l.tangent],
        bitangent: [...l.bitangent],
        subsurface: l.subsurface ? { ...l.subsurface, fibre3D: [...l.subsurface.fibre3D] } : null,
        exposedTissue: l.exposedTissue ? { ...l.exposedTissue } : null,
      }));
    },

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
      entry.exposedTissue = classifyExposedWoundTissue(entry);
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
        l.exposedTissue = classifyExposedWoundTissue(l);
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
        l.exposedTissue = classifyExposedWoundTissue(l);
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
