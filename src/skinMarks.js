// Procedural dermatological mole (melanocytic nevus) and congenital birthmark generator
// for the 32,520-vertex adult human-body model.
//
// Features are anchored topologically to (triangle, barycentric, tangentAngle) on the canonical
// skin mesh so they:
//   1. Respect strict anatomical exclusions (eyes, inner lids, lip vermilion & oral pocket,
//      nostrils, deep ear canals, glabrous palms/soles, nail beds, and hair-covered scalp)
//   2. Follow published epidemiological regional & sex densities (highest on upper back,
//      shoulders, neck, lateral arms, chest; higher lower-limb share in women, trunk in men),
//      triangle-area weighted so dense facial/hand meshes are never over-sampled
//   3. Adapt chromophore optical depth (eumelanin, dermal hemoglobin, hypopigmentation) across
//      Fitzpatrick I-VI complexions and age, with blue-noise spacing + natural constellations
//   4. Render at sub-millimetre resolution in 3D rest space (zero UV seams, zero neck-split
//      discontinuity, 100% invariant to skeletal posing, joint correctives & soft-tissue motion)
//      with real 3D physical dome micro-relief (metres) via a compact 64x65 RGBA32F Y-band table.

import * as THREE from 'three';
import { SKIN_TONES } from './vendor/params.js';
import { skinAlbedo } from './vendor/skinColor.js';
import { clamp, rng, smoothstep } from './vendor/geometry.js';

export const MOLE_KINDS = ['junctional', 'compound', 'intradermal', 'lentigo'];
export const BIRTHMARK_KINDS = ['cafeAuLait', 'portWine', 'melanocytic', 'hypopigmented'];
const BIRTHMARK_CODE = { cafeAuLait: 0, portWine: 1, melanocytic: 2, hypopigmented: 3 };

export const SKIN_MARK_REGIONS = [
  'face',
  'ear',
  'neck',
  'chest',
  'abdomen',
  'flank',
  'upper_back',
  'lower_back',
  'glute',
  'shoulder',
  'upper_arm',
  'forearm',
  'hand_dorsal',
  'thigh',
  'calf',
  'foot_dorsal',
  'scalp',
];
const REGION_INDEX = Object.fromEntries(SKIN_MARK_REGIONS.map((r, i) => [r, i]));

export const SKIN_MARK_TEX_W = 64;
export const SKIN_MARK_TEX_H = 65; // rows 0..63: 64 horizontal Y-bands; row 64: congenital birthmarks
export const SKIN_MARK_Y_MIN = -0.05;
export const SKIN_MARK_Y_MAX = 2.19;
export const SKIN_MARK_BINS = 64;
const BIN_H = (SKIN_MARK_Y_MAX - SKIN_MARK_Y_MIN) / SKIN_MARK_BINS; // 0.035 m (3.5 cm per band)
const MAX_MOLES_PER_BIN = 15; // 1 header + 15 * 4 = 61 <= 64 texels
const MAX_BIRTHMARKS = 8; // 1 header + 8 * 6 = 49 <= 64 texels

const mix = (a, b, t) => a + (b - a) * t;
const fract = (x) => x - Math.floor(x);
const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub3 = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross3 = (a, b) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const norm3 = (a) => {
  const l = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
};

// Exact CPU port of NOISE_GLSL (cgHash / cgNoise / cgFbm) so CPU evalSkinMarkAt matches GLSL 1:1
export function cgHash3(px, py, pz) {
  let x = fract(px * 0.3183099 + 0.1) * 17.0;
  let y = fract(py * 0.3183099 + 0.1) * 17.0;
  let z = fract(pz * 0.3183099 + 0.1) * 17.0;
  return fract(x * y * z * (x + y + z));
}

export function cgNoise3(px, py, pz) {
  const ix = Math.floor(px), iy = Math.floor(py), iz = Math.floor(pz);
  let fx = px - ix, fy = py - iy, fz = pz - iz;
  fx = fx * fx * (3 - 2 * fx);
  fy = fy * fy * (3 - 2 * fy);
  fz = fz * fz * (3 - 2 * fz);
  const n000 = cgHash3(ix, iy, iz), n100 = cgHash3(ix + 1, iy, iz);
  const n010 = cgHash3(ix, iy + 1, iz), n110 = cgHash3(ix + 1, iy + 1, iz);
  const n001 = cgHash3(ix, iy, iz + 1), n101 = cgHash3(ix + 1, iy, iz + 1);
  const n011 = cgHash3(ix, iy + 1, iz + 1), n111 = cgHash3(ix + 1, iy + 1, iz + 1);
  return mix(
    mix(mix(n000, n100, fx), mix(n010, n110, fx), fy),
    mix(mix(n001, n101, fx), mix(n011, n111, fx), fy),
    fz,
  );
}

export function cgFbm3(px, py, pz) {
  let s = 0, a = 0.5, x = px, y = py, z = pz;
  for (let i = 0; i < 4; i++) {
    s += a * cgNoise3(x, y, z);
    x *= 2.03; y *= 2.03; z *= 2.03;
    a *= 0.5;
  }
  return s;
}

function segProj(px, py, pz, A, B) {
  const ux = B[0] - A[0], uy = B[1] - A[1], uz = B[2] - A[2];
  const l2 = ux * ux + uy * uy + uz * uz || 1e-12;
  const t = clamp(((px - A[0]) * ux + (py - A[1]) * uy + (pz - A[2]) * uz) / l2, 0, 1);
  const dx = px - (A[0] + ux * t), dy = py - (A[1] + uy * t), dz = pz - (A[2] + uz * t);
  return { d: Math.hypot(dx, dy, dz), t };
}

function hashDNA(dna, fallbackSeed = 1) {
  if (!Array.isArray(dna) && !(dna instanceof Float32Array) && !(dna instanceof Float64Array)) {
    return (fallbackSeed * 2654435761) >>> 0 || 1;
  }
  let h = (2166136261 ^ Math.imul(fallbackSeed | 0, 16777619)) >>> 0;
  for (let i = 0; i < dna.length; i++) {
    h = Math.imul(h ^ Math.round((dna[i] || 0) * 65536), 16777619) >>> 0;
  }
  return h || 1;
}

// ---------------------------------------------------------------------------
// 1. Canonical Anatomical Surface Atlas (cached once per model)
// ---------------------------------------------------------------------------

const _atlasCache = new WeakMap();

/**
 * Build & cache per-triangle anatomical region labels, physical surface areas (m^2), solar-exposure
 * weights, beauty-mark eligibility, and Langer cleavage directions on `bodies.female.base`.
 */
export function getSkinAtlas(source) {
  const { model, faces, paint, bodies, rig } = source;
  if (_atlasCache.has(model)) return _atlasCache.get(model);

  const P = bodies.female.base;
  const J = Object.fromEntries(model.joints.map((n, i) => [n, model.sexes.female.joints[i]]));
  const lipsSet = rig?.lips ? new Set(rig.lips) : null;

  // Canonical landmarks on female.base (stature ~ 1.611 m)
  const pt = (v) => [P[v * 3], P[v * 3 + 1], P[v * 3 + 2]];
  const L = rig?.landmarks ?? {
    crotch: 19317, top: 26015, nose: 26035, chin: 23228,
    earL: 21798, earR: 28441, back: 22536, mouth: 24010,
  };
  const nose = pt(L.nose);
  const chin = pt(L.chin);
  const earL = pt(L.earL);
  const earR = pt(L.earR);
  const mouth = pt(L.mouth);
  const crotchY = P[L.crotch * 3 + 1];
  const eyeL = J.left_eye;
  const eyeR = J.right_eye;
  const eyeY = 0.5 * (eyeL[1] + eyeR[1]);
  const eyeZ = 0.5 * (eyeL[2] + eyeR[2]);
  const earZ = 0.5 * (earL[2] + earR[2]);

  // Hand frames on standing female.base for dorsal vs glabrous-palm separation
  const handFrames = {};
  for (const side of ['left', 'right']) {
    const sign = side === 'left' ? 1 : -1;
    const wrist = J[`${side}_hand`];
    const m1 = J[`${side}_hand_middle_1`];
    const i1 = J[`${side}_hand_index_1`];
    const p1 = J[`${side}_hand_pinky_1`];
    const along = norm3(sub3(m1, wrist));
    const rawRad = sub3(i1, p1);
    const rd = dot3(rawRad, along);
    const radial = norm3([rawRad[0] - rd * along[0], rawRad[1] - rd * along[1], rawRad[2] - rd * along[2]]);
    const rawDor = cross3(radial, along);
    const dorsal = norm3([rawDor[0] * sign, rawDor[1] * sign, rawDor[2] * sign]);
    const tips = ['thumb', 'index', 'middle', 'ring', 'pinky'].map((f) => [
      J[`${side}_hand_${f}_3`],
      J[`${side}_hand_${f}_4`],
    ]);
    handFrames[side] = { wrist, elbow: J[`${side}_elbow`], shoulder: J[`${side}_arm`], dorsal, along, tips };
  }

  const nTris = faces.length / 3;
  const triRegion = new Int8Array(nTris).fill(-1);
  const triArea = new Float32Array(nTris);
  const triSun = new Float32Array(nTris);
  const triBeauty = new Float32Array(nTris); // classic facial/collarbone beauty-mark weight
  const triLanger = new Float32Array(nTris); // local Langer cleavage inclination angle (radians)
  const regionTris = Array.from({ length: SKIN_MARK_REGIONS.length }, () => []);

  for (let t = 0; t < nTris; t++) {
    const a = faces[t * 3], b = faces[t * 3 + 1], c = faces[t * 3 + 2];
    // 1. Exclude eyeballs (sclera/iris)
    if (paint[a * 3 + 2] > 0 || paint[b * 3 + 2] > 0 || paint[c * 3 + 2] > 0) continue;
    // 2. Exclude lip vermilion vertices directly
    if (lipsSet && (lipsSet.has(a) || lipsSet.has(b) || lipsSet.has(c))) continue;

    const ax = P[a * 3], ay = P[a * 3 + 1], az = P[a * 3 + 2];
    const bx = P[b * 3], by = P[b * 3 + 1], bz = P[b * 3 + 2];
    const cx = P[c * 3], cy = P[c * 3 + 1], cz = P[c * 3 + 2];

    const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
    const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
    const crx = e1y * e2z - e1z * e2y;
    const cry = e1z * e2x - e1x * e2z;
    const crz = e1x * e2y - e1y * e2x;
    const dblArea = Math.hypot(crx, cry, crz);
    if (dblArea < 1e-10) continue;

    const area = 0.5 * dblArea;
    const nx = crx / dblArea, ny = cry / dblArea, nz = crz / dblArea;
    const x = (ax + bx + cx) / 3;
    const y = (ay + by + cy) / 3;
    const z = (az + bz + cz) / 3;
    const absX = Math.abs(x);
    const sideKey = x >= 0 ? 'left' : 'right';

    // 3. Head, Face, Ears, Scalp & Neck classification + delicate exclusions
    if (y > J.neck[1] - 0.035 && absX < 0.135) {
      // Periorbital / eyelid / inner conjunctival pocket exclusion
      const dEyeL = Math.hypot(x - eyeL[0], y - eyeL[1], (z - eyeL[2]) * 0.75);
      const dEyeR = Math.hypot(x - eyeR[0], y - eyeR[1], (z - eyeR[2]) * 0.75);
      if (Math.min(dEyeL, dEyeR) < 0.0175) continue;
      const dEye2D = Math.min(Math.hypot(x - eyeL[0], y - eyeL[1]), Math.hypot(x - eyeR[0], y - eyeR[1]));
      if (dEye2D < 0.023 && z < eyeZ + 0.014) continue;

      // Oral pocket (mouth_sock behind lips) & lip vermilion margin exclusion
      const mouthEll = Math.hypot((x - mouth[0]) / 0.0265, (y - 1.4374) / 0.0120);
      if (mouthEll < 1.0 && z > 0.065) continue;
      const barrelZ = 0.134 - 0.014 * Math.min(1.8, (absX / 0.023) ** 2);
      if (absX < 0.033 && Math.abs(y - 1.4374) < 0.020 && z > 0.055 && z < barrelZ) continue;

      // Nostril cavities, alar rim floor, dead-center nose tip, and central philtrum groove exclusion
      if (Math.hypot(x / 0.0175, (y - 1.4655) / 0.0095, (z - 0.142) / 0.015) < 1.0) continue;
      if (Math.hypot(x - nose[0], y - nose[1], z - nose[2]) < 0.0105) continue;
      if (absX < 0.0048 && y > 1.444 && y < 1.468 && z > 0.126) continue;

      // Ear vs deep concha / canal
      const earRef = x >= 0 ? earL : earR;
      const dEar = Math.hypot((absX - Math.abs(earRef[0])) / 0.018, (y - earRef[1]) / 0.032, (z - earRef[2]) / 0.021);
      if (dEar < 1.05 && absX > 0.070) {
        // Exclude inward-facing deep concha bowl / ear canal
        const dCanal = Math.hypot(y - (earRef[1] - 0.002), z - (earRef[2] + 0.002));
        if (dCanal < 0.0125 || absX * Math.sign(x) * nx < 0.15) continue;
        triRegion[t] = REGION_INDEX.ear;
        triArea[t] = area;
        triSun[t] = 0.65;
        triLanger[t] = 1.25;
        regionTris[REGION_INDEX.ear].push(t);
        continue;
      }

      // Neck vs Head border (throat / jawline)
      const jawLineY = chin[1] - 0.008 + 0.036 * smoothstep(0.02, 0.075, absX) - 0.022 * smoothstep(0.08, -0.04, z);
      if (y < jawLineY) {
        triRegion[t] = REGION_INDEX.neck;
        triArea[t] = area;
        triSun[t] = 0.55 + 0.40 * clamp(-nz * 0.5 + 0.5, 0, 1);
        // Lateral neck & collarbone transition is a classic beauty-mark zone
        triBeauty[t] = smoothstep(-0.02, 0.05, z) * smoothstep(0.012, 0.042, absX) * 0.75;
        triLanger[t] = 0.12;
        regionTris[REGION_INDEX.neck].push(t);
        continue;
      }

      // Scalp vs Face (forehead hairline & temples/occiput)
      const foreheadTop = eyeY + 0.050 - 0.016 * smoothstep(0.035, 0.072, absX);
      const isScalp = y > foreheadTop || (z < earZ + 0.016 && y > chin[1] + 0.030) || (absX > 0.064 && z < earZ + 0.040 && y > eyeY - 0.005);
      if (isScalp) {
        triRegion[t] = REGION_INDEX.scalp;
        triArea[t] = area;
        triSun[t] = 0.45 + 0.55 * Math.max(0, ny);
        triLanger[t] = 0.0;
        regionTris[REGION_INDEX.scalp].push(t);
        continue;
      }

      // Clean facial skin
      triRegion[t] = REGION_INDEX.face;
      triArea[t] = area;
      triSun[t] = 0.78 + 0.22 * Math.max(0, nz);
      // Classic beauty-mark zones: malar cheekbone, lateral upper-lip / cheek above oral corner, lateral chin/jaw
      const dUpperLipBeauty = Math.hypot((absX - 0.026) / 0.011, (y - 1.448) / 0.0085);
      const dCheekBeauty = Math.hypot((absX - 0.043) / 0.016, (y - (eyeY - 0.024)) / 0.014);
      const dJawBeauty = Math.hypot((absX - 0.036) / 0.015, (y - (chin[1] + 0.014)) / 0.011);
      triBeauty[t] = Math.max(
        Math.exp(-0.5 * dUpperLipBeauty * dUpperLipBeauty) * 1.25,
        Math.exp(-0.5 * dCheekBeauty * dCheekBeauty) * 1.15,
        Math.exp(-0.5 * dJawBeauty * dJawBeauty) * 0.85,
      ) * smoothstep(0.04, 0.10, z);
      triLanger[t] = -0.28 * Math.sign(x);
      regionTris[REGION_INDEX.face].push(t);
      continue;
    }

    // 4. Feet & Soles exclusion (y < ankle)
    if (y < 0.095) {
      // Exclude weight-bearing plantar sole, heel pad underside, and distal toenail beds
      if (y < 0.024 || ny < -0.18) continue;
      const toeJ = J[`${sideKey}_toe_base`];
      if (z > toeJ[2] + 0.018 && y < 0.038) continue;
      triRegion[t] = REGION_INDEX.foot_dorsal;
      triArea[t] = area;
      triSun[t] = 0.50 + 0.40 * Math.max(0, ny);
      triLanger[t] = 0.45;
      regionTris[REGION_INDEX.foot_dorsal].push(t);
      continue;
    }

    // 5. Upper limb vs Trunk/Lower limb separation on standing female.base
    const HF = handFrames[sideKey];
    const segFore = segProj(x, y, z, HF.elbow, HF.wrist);
    const segUpper = segProj(x, y, z, HF.shoulder, HF.elbow);
    const dWristToHand = dot3([x - HF.wrist[0], y - HF.wrist[1], z - HF.wrist[2]], HF.along);

    // Hand & fingers: laterally outside thigh (absX > 0.195) and below wrist plane
    if (absX > 0.192 && y < HF.wrist[1] + 0.016 && dWristToHand > -0.012) {
      // Exclude distal phalanges / fingernail beds & fingertips
      let nearTip = false;
      for (const [j3, j4] of HF.tips) {
        if (segProj(x, y, z, j3, j4).d < 0.016 || Math.hypot(x - j4[0], y - j4[1], z - j4[2]) < 0.020) {
          nearTip = true;
          break;
        }
      }
      if (nearTip) continue;
      // Exclude glabrous palm, volar fingers, and interdigital webs (keep clean dorsal back of hand only)
      const dorsalDot = nx * HF.dorsal[0] + ny * HF.dorsal[1] + nz * HF.dorsal[2];
      if (dorsalDot < 0.42 || dWristToHand > 0.088) continue;
      triRegion[t] = REGION_INDEX.hand_dorsal;
      triArea[t] = area;
      triSun[t] = 0.78;
      triLanger[t] = 0.35;
      regionTris[REGION_INDEX.hand_dorsal].push(t);
      continue;
    }

    // Forearm
    if (absX > 0.165 && segFore.d < 0.062 && y >= HF.wrist[1] - 0.005 && y < HF.elbow[1] + 0.015) {
      // Exclude deep antecubital / inner wrist crease extremes minimally, weight extensor side higher in sun
      const extensor = clamp(0.5 + 0.5 * (absX * Math.sign(x) * nx * 0.7 - nz * 0.5), 0, 1);
      triRegion[t] = REGION_INDEX.forearm;
      triArea[t] = area;
      triSun[t] = 0.35 + 0.65 * extensor;
      triLanger[t] = 1.05 * Math.sign(x);
      regionTris[REGION_INDEX.forearm].push(t);
      continue;
    }

    // Shoulder (deltoid cap) & Upper Arm
    if (absX > 0.142 && segUpper.d < 0.078 && y >= HF.elbow[1] - 0.005) {
      // Exclude deep axillary vault (armpit crease facing sharply downward/medially)
      if (y < HF.shoulder[1] - 0.015 && absX < 0.168 && ny < -0.35) continue;
      const lateralOut = clamp(0.5 + 0.5 * (Math.sign(x) * nx), 0, 1);
      if (y > HF.shoulder[1] - 0.032) {
        triRegion[t] = REGION_INDEX.shoulder;
        triArea[t] = area;
        triSun[t] = 0.65 + 0.35 * Math.max(0, ny + 0.5 * lateralOut);
        triLanger[t] = 0.35 * Math.sign(x);
        regionTris[REGION_INDEX.shoulder].push(t);
      } else {
        triRegion[t] = REGION_INDEX.upper_arm;
        triArea[t] = area;
        triSun[t] = 0.30 + 0.70 * lateralOut;
        triLanger[t] = 1.12 * Math.sign(x);
        regionTris[REGION_INDEX.upper_arm].push(t);
      }
      continue;
    }

    // 6. Lower Limbs (Calf & Thigh)
    const kneeY = J.left_knee[1];
    if (y < crotchY + 0.015) {
      // Exclude deep perineal / inner-crotch crease
      if (y > crotchY - 0.035 && absX < 0.030) continue;
      if (y < kneeY + 0.015) {
        triRegion[t] = REGION_INDEX.calf;
        triArea[t] = area;
        triSun[t] = 0.48 + 0.35 * Math.max(0, Math.abs(nx));
        triLanger[t] = 1.18 * Math.sign(x);
        regionTris[REGION_INDEX.calf].push(t);
      } else {
        triRegion[t] = REGION_INDEX.thigh;
        triArea[t] = area;
        // Outer lateral & anterior thigh receive more sun than deep medial inner thigh
        const medial = Math.max(0, -Math.sign(x) * nx);
        triSun[t] = clamp(0.55 - 0.32 * medial + 0.25 * Math.max(0, nz), 0.15, 0.90);
        triLanger[t] = 0.95 * Math.sign(x);
        regionTris[REGION_INDEX.thigh].push(t);
      }
      continue;
    }

    // 7. Trunk (Glutes, Lower/Upper Back, Flank, Abdomen, Chest, Upper Shoulder/Clavicle)
    // Exclude deep intergluteal cleft floor & perineum
    if (y < 0.88 && absX < 0.022 && z < 0.04) continue;
    // Exclude umbilical pit center so a mole never blocks the navel depression
    if (absX < 0.012 && Math.abs(y - 0.965) < 0.012 && z > 0.09) continue;

    // Superior trapezius / clavicle ridge
    if (y > J.neck[1] - 0.055 && absX >= 0.065 && ny > 0.48) {
      triRegion[t] = REGION_INDEX.shoulder;
      triArea[t] = area;
      triSun[t] = 0.92;
      triBeauty[t] = smoothstep(-0.01, 0.06, z) * 0.65;
      triLanger[t] = 0.22 * Math.sign(x);
      regionTris[REGION_INDEX.shoulder].push(t);
      continue;
    }

    const isBack = z < -0.015 || nz < -0.38;
    const isFlank = Math.abs(nx) > 0.68 && Math.abs(nz) < 0.62 && y < 1.13 && y > 0.85;

    if (y < 0.885 && isBack) {
      triRegion[t] = REGION_INDEX.glute;
      triArea[t] = area;
      triSun[t] = 0.18;
      triLanger[t] = -0.32 * Math.sign(x);
      regionTris[REGION_INDEX.glute].push(t);
    } else if (isFlank) {
      triRegion[t] = REGION_INDEX.flank;
      triArea[t] = area;
      triSun[t] = 0.45;
      triLanger[t] = -0.38 * Math.sign(x);
      regionTris[REGION_INDEX.flank].push(t);
    } else if (isBack) {
      if (y >= 1.07) {
        triRegion[t] = REGION_INDEX.upper_back;
        triArea[t] = area;
        triSun[t] = 0.88 + 0.12 * Math.max(0, ny);
        triLanger[t] = -0.30 * Math.sign(x);
        regionTris[REGION_INDEX.upper_back].push(t);
      } else {
        triRegion[t] = REGION_INDEX.lower_back;
        triArea[t] = area;
        triSun[t] = 0.56;
        triLanger[t] = -0.24 * Math.sign(x);
        regionTris[REGION_INDEX.lower_back].push(t);
      }
    } else if (y >= 1.075) {
      triRegion[t] = REGION_INDEX.chest;
      triArea[t] = area;
      // Upper chest / clavicle V-zone gets higher solar exposure and beauty-mark eligibility
      const upperDecc = smoothstep(1.18, 1.28, y);
      triSun[t] = 0.48 + 0.45 * upperDecc;
      triBeauty[t] = upperDecc * smoothstep(0.015, 0.065, absX) * 0.55;
      triLanger[t] = 0.18 * Math.sign(x);
      regionTris[REGION_INDEX.chest].push(t);
    } else {
      triRegion[t] = REGION_INDEX.abdomen;
      triArea[t] = area;
      triSun[t] = 0.42;
      triLanger[t] = 0.16 * Math.sign(x);
      regionTris[REGION_INDEX.abdomen].push(t);
    }
  }

  // Precompute beauty-mark candidate triangles (face + clavicle/neck) weighted by area * triBeauty
  const beautyTris = [];
  const beautyCdf = [];
  let beautySum = 0;
  for (let t = 0; t < nTris; t++) {
    if (triBeauty[t] > 0.08 && triArea[t] > 0) {
      beautySum += triArea[t] * triBeauty[t];
      beautyTris.push(t);
      beautyCdf.push(beautySum);
    }
  }

  // Precompute per-region area CDFs for direct targeted sampling
  const regionCdfs = regionTris.map((list) => {
    const cdf = new Float64Array(list.length);
    let acc = 0;
    for (let i = 0; i < list.length; i++) {
      acc += triArea[list[i]];
      cdf[i] = acc;
    }
    return { list, cdf, totalArea: acc };
  });

  // Precompute 1-ring neighboring skin triangles per vertex for constellation companion placement
  const vertTris = Array.from({ length: model.vertices }, () => []);
  for (let t = 0; t < nTris; t++) {
    if (triRegion[t] < 0) continue;
    vertTris[faces[t * 3]].push(t);
    vertTris[faces[t * 3 + 1]].push(t);
    vertTris[faces[t * 3 + 2]].push(t);
  }

  const atlas = {
    nTris,
    triRegion,
    triArea,
    triSun,
    triBeauty,
    triLanger,
    regionCdfs,
    beautyTris,
    beautyCdf,
    beautySum,
    vertTris,
  };
  _atlasCache.set(model, atlas);
  return atlas;
}

// Epidemiological regional nevus density per unit skin area (sex-modulated: Nicholls 1973, Gallagher 1990)
const REGIONAL_MOLE_DENSITY = {
  female: {
    face: 1.55,
    ear: 0.35,
    neck: 1.85,
    chest: 1.32,
    abdomen: 0.92,
    flank: 1.18,
    upper_back: 2.15,
    lower_back: 1.28,
    glute: 0.48,
    shoulder: 2.20,
    upper_arm: 1.85,
    forearm: 1.65,
    hand_dorsal: 0.42,
    thigh: 1.42,
    calf: 1.35,
    foot_dorsal: 0.32,
    scalp: 0.80,
  },
  male: {
    face: 1.50,
    ear: 0.45,
    neck: 1.95,
    chest: 1.68,
    abdomen: 1.15,
    flank: 1.38,
    upper_back: 2.65,
    lower_back: 1.55,
    glute: 0.48,
    shoulder: 2.30,
    upper_arm: 1.72,
    forearm: 1.70,
    hand_dorsal: 0.48,
    thigh: 0.96,
    calf: 0.86,
    foot_dorsal: 0.32,
    scalp: 0.95,
  },
};

// Congenital birthmark regional distribution (avoids central face in 'auto' mode)
const AUTO_BIRTHMARK_WEIGHTS = {
  upper_back: 1.65,
  lower_back: 1.55,
  flank: 1.60,
  shoulder: 1.45,
  chest: 1.15,
  abdomen: 1.25,
  glute: 1.35,
  thigh: 1.45,
  upper_arm: 1.35,
  forearm: 1.15,
  calf: 1.10,
  neck: 0.85,
};

function binarySearchCdf(cdf, target) {
  let lo = 0, hi = cdf.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (cdf[mid] < target) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function sampleBarycentric(rand) {
  const s = Math.sqrt(rand());
  const v = rand();
  const b0 = 1 - s;
  const b1 = s * (1 - v);
  const b2 = s * v;
  return [b0, b1, b2];
}

/**
 * Evaluate exact 3D surface position and orthonormal Langer-aligned tangent frame `(T, B, N)`
 * at `(triangle, bary, angle)` on a 32,520-vertex `positions` buffer.
 */
function evalAnchorFrame(positions, faces, tri, bary, angle = 0) {
  const a = faces[tri * 3] * 3, b = faces[tri * 3 + 1] * 3, c = faces[tri * 3 + 2] * 3;
  const [b0, b1, b2] = bary;
  const pos = [
    b0 * positions[a] + b1 * positions[b] + b2 * positions[c],
    b0 * positions[a + 1] + b1 * positions[b + 1] + b2 * positions[c + 1],
    b0 * positions[a + 2] + b1 * positions[b + 2] + b2 * positions[c + 2],
  ];
  const e1 = [positions[b] - positions[a], positions[b + 1] - positions[a + 1], positions[b + 2] - positions[a + 2]];
  const e2 = [positions[c] - positions[a], positions[c + 1] - positions[a + 1], positions[c + 2] - positions[a + 2]];
  const N = norm3(cross3(e1, e2));

  // Build stable anatomical horizontal/circumferential reference tangent orthogonal to N
  const up = Math.abs(N[1]) > 0.92 ? [0, 0, 1] : [0, 1, 0];
  const horiz = norm3(cross3(up, N));
  const vert = norm3(cross3(N, horiz));
  const ca = Math.cos(angle), sa = Math.sin(angle);
  const T = norm3([
    horiz[0] * ca + vert[0] * sa,
    horiz[1] * ca + vert[1] * sa,
    horiz[2] * ca + vert[2] * sa,
  ]);
  const B = norm3(cross3(N, T));
  const nearestVert = b0 >= b1 && b0 >= b2 ? a / 3 : b1 >= b2 ? b / 3 : c / 3;
  return { position: pos, normal: N, tangent: T, bitangent: B, vertex: nearestVert };
}

// ---------------------------------------------------------------------------
// 2. Shared Empty Fallback Texture & GPU Y-Band Packing
// ---------------------------------------------------------------------------

const _emptyTexCache = { tex: null };
export const TSL_MAX_MOLES = 24;
export const TSL_MAX_BIRTHMARKS = 4;
export const TSL_SKIN_MARK_VEC4S = TSL_MAX_MOLES * 4 + TSL_MAX_BIRTHMARKS * 6;

export function emptySkinMarksTexture() {
  if (_emptyTexCache.tex) return _emptyTexCache.tex;
  const data = new Float32Array(SKIN_MARK_TEX_W * SKIN_MARK_TEX_H * 4);
  const tex = new THREE.DataTexture(data, SKIN_MARK_TEX_W, SKIN_MARK_TEX_H, THREE.RGBAFormat, THREE.FloatType);
  tex.minFilter = THREE.NearestFilter;
  tex.magFilter = THREE.NearestFilter;
  tex.generateMipmaps = false;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.colorSpace = THREE.NoColorSpace;
  tex.flipY = false;
  tex.userData.shared = true;
  tex.needsUpdate = true;
  _emptyTexCache.tex = tex;
  return tex;
}

/**
 * Pack `marks.moles` into 64 overlapping Y-band rows (`0..63`) and `marks.birthmarks` into row `64`
 * of a `64 x 65` `RGBA32F` `DataTexture` for O(1) sub-pixel shader evaluation.
 */
export function packSkinMarksTexture(marks, existingTexture = null) {
  const W = SKIN_MARK_TEX_W, H = SKIN_MARK_TEX_H;
  const data = existingTexture?.image?.data instanceof Float32Array
    && existingTexture.image.width === W && existingTexture.image.height === H
    ? existingTexture.image.data
    : new Float32Array(W * H * 4);
  data.fill(0);

  const moles = marks?.enabled === false ? [] : (marks?.moles ?? []);
  const birthmarks = marks?.enabled === false ? [] : (marks?.birthmarks ?? []).slice(0, MAX_BIRTHMARKS);
  const strength = clamp(marks?.strength ?? 1.0, 0, 2.5);

  // 1. Pack up to 8 birthmarks into row 64
  const bRowOff = 64 * W * 4;
  data[bRowOff] = birthmarks.length;
  data[bRowOff + 1] = strength;
  for (let j = 0; j < birthmarks.length; j++) {
    const bm = birthmarks[j];
    const rMaj = Math.max(0.004, bm.radiusMajor);
    const rMin = Math.max(0.003, bm.radiusMinor);
    const rBound = Math.max(rMaj, rMin) * 1.65;
    const invDepthR = 1 / Math.max(0.009, rMaj * 0.80);
    const o = bRowOff + (1 + j * 6) * 4;

    // Texel 0: center.xyz, rBound^2
    data[o] = bm.position[0];
    data[o + 1] = bm.position[1];
    data[o + 2] = bm.position[2];
    data[o + 3] = rBound * rBound;
    // Texel 1: (T / rMajor).xyz, rMajor
    data[o + 4] = bm.tangent[0] / rMaj;
    data[o + 5] = bm.tangent[1] / rMaj;
    data[o + 6] = bm.tangent[2] / rMaj;
    data[o + 7] = rMaj;
    // Texel 2: (B / rMinor).xyz, rMinor
    data[o + 8] = bm.bitangent[0] / rMin;
    data[o + 9] = bm.bitangent[1] / rMin;
    data[o + 10] = bm.bitangent[2] / rMin;
    data[o + 11] = rMin;
    // Texel 3: N.xyz, invDepthR
    data[o + 12] = bm.normal[0];
    data[o + 13] = bm.normal[1];
    data[o + 14] = bm.normal[2];
    data[o + 15] = invDepthR;
    // Texel 4: kindCode, strength, borderJaggedness, borderSoftness
    data[o + 16] = BIRTHMARK_CODE[bm.kind] ?? 0;
    data[o + 17] = bm.strength * strength;
    data[o + 18] = bm.borderJaggedness;
    data[o + 19] = bm.borderSoftness;
    // Texel 5: elevationMeters, internalMottle, phase, satelliteAmt
    data[o + 20] = bm.elevation;
    data[o + 21] = bm.internalMottle;
    data[o + 22] = bm.phase;
    data[o + 23] = bm.satelliteAmt;
  }

  // 2. Bucket moles into every Y-bin overlapping [cy - rBound - 3mm, cy + rBound + 3mm]
  const bins = Array.from({ length: SKIN_MARK_BINS }, () => []);
  // Sort larger/more prominent moles first so even extreme densities prioritize primary nevi
  const sortedMoles = moles.slice().sort((a, b) => (b.radiusMajor * b.melanin) - (a.radiusMajor * a.melanin));

  for (let i = 0; i < sortedMoles.length; i++) {
    const m = sortedMoles[i];
    const rMaj = Math.max(0.0004, m.radiusMajor);
    const rBound = rMaj * 1.70;
    const pad = rBound + 0.003; // +3 mm margin guarantees zero discontinuity across Y-bin edges
    const bLo = clamp(Math.floor((m.position[1] - pad - SKIN_MARK_Y_MIN) / BIN_H), 0, SKIN_MARK_BINS - 1);
    const bHi = clamp(Math.floor((m.position[1] + pad - SKIN_MARK_Y_MIN) / BIN_H), 0, SKIN_MARK_BINS - 1);
    for (let b = bLo; b <= bHi; b++) {
      if (bins[b].length < MAX_MOLES_PER_BIN) bins[b].push(m);
    }
  }

  for (let b = 0; b < SKIN_MARK_BINS; b++) {
    const list = bins[b];
    const rowOff = b * W * 4;
    data[rowOff] = list.length;
    data[rowOff + 1] = birthmarks.length;
    data[rowOff + 2] = strength;
    data[rowOff + 3] = marks?.seed ? (marks.seed % 997) + 1 : 1;

    for (let k = 0; k < list.length; k++) {
      const m = list[k];
      const rMaj = Math.max(0.0004, m.radiusMajor);
      const rMin = Math.max(0.00035, m.radiusMinor);
      const rBound = rMaj * 1.70;
      const invDepthR = 1 / Math.max(0.0028, rMaj * 1.95);
      const o = rowOff + (1 + k * 4) * 4;

      // Texel 0: center.xyz, rBound^2
      data[o] = m.position[0];
      data[o + 1] = m.position[1];
      data[o + 2] = m.position[2];
      data[o + 3] = rBound * rBound;
      // Texel 1: (T / rMajor).xyz, invDepthR
      data[o + 4] = m.tangent[0] / rMaj;
      data[o + 5] = m.tangent[1] / rMaj;
      data[o + 6] = m.tangent[2] / rMaj;
      data[o + 7] = invDepthR;
      // Texel 2: (B / rMinor).xyz, elevationMeters
      data[o + 8] = m.bitangent[0] / rMin;
      data[o + 9] = m.bitangent[1] / rMin;
      data[o + 10] = m.bitangent[2] / rMin;
      data[o + 11] = m.elevation * Math.min(1.3, strength);
      // Texel 3: melanin, dermalWarmth, edgeSoftness, packed(phaseInt + fractIrregularity)
      const phaseInt = Math.max(1, Math.min(999, Math.round(m.phase)));
      const irregFrac = clamp(m.irregularity, 0.02, 0.88);
      data[o + 12] = m.melanin * strength;
      data[o + 13] = m.redness * strength;
      data[o + 14] = m.softness;
      data[o + 15] = phaseInt + irregFrac;
    }
  }

  let tex = existingTexture;
  if (!tex || tex.userData?.shared || tex.image.width !== W || tex.image.height !== H) {
    tex = new THREE.DataTexture(data, W, H, THREE.RGBAFormat, THREE.FloatType);
    tex.minFilter = THREE.NearestFilter;
    tex.magFilter = THREE.NearestFilter;
    tex.generateMipmaps = false;
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.colorSpace = THREE.NoColorSpace;
    tex.flipY = false;
  }
  tex.needsUpdate = true;

  // 3. Also pack compact 120-vec4 UBO buffer (24 prioritized moles x 4 + 4 birthmarks x 6)
  //    for zero-sampler-slot WebGPU TSL evaluation.
  const tslBuf = marks?.tslBuf instanceof Float32Array && marks.tslBuf.length === TSL_SKIN_MARK_VEC4S * 4
    ? marks.tslBuf
    : new Float32Array(TSL_SKIN_MARK_VEC4S * 4);
  tslBuf.fill(0);
  const tslPriority = (m) => {
    const vis = m.isBeautyMark ? 12 : /^(face|neck|ear|hand_dorsal|forearm|shoulder)$/.test(m.region) ? 3.2 : 1;
    return vis * m.radiusMajor * m.melanin;
  };
  const tslMoles = moles.slice().sort((a, b) => tslPriority(b) - tslPriority(a)).slice(0, TSL_MAX_MOLES);
  for (let k = 0; k < tslMoles.length; k++) {
    const m = tslMoles[k];
    const rMaj = Math.max(0.0004, m.radiusMajor);
    const rMin = Math.max(0.00035, m.radiusMinor);
    const rBound = rMaj * 1.70;
    const invDepthR = 1 / Math.max(0.0028, rMaj * 1.95);
    const o = k * 16;
    tslBuf[o] = m.position[0];
    tslBuf[o + 1] = m.position[1];
    tslBuf[o + 2] = m.position[2];
    tslBuf[o + 3] = rBound * rBound;
    tslBuf[o + 4] = m.tangent[0] / rMaj;
    tslBuf[o + 5] = m.tangent[1] / rMaj;
    tslBuf[o + 6] = m.tangent[2] / rMaj;
    tslBuf[o + 7] = invDepthR;
    tslBuf[o + 8] = m.bitangent[0] / rMin;
    tslBuf[o + 9] = m.bitangent[1] / rMin;
    tslBuf[o + 10] = m.bitangent[2] / rMin;
    tslBuf[o + 11] = m.elevation * Math.min(1.3, strength);
    const phaseInt = Math.max(1, Math.min(999, Math.round(m.phase)));
    const irregFrac = clamp(m.irregularity, 0.02, 0.88);
    tslBuf[o + 12] = m.melanin * strength;
    tslBuf[o + 13] = m.redness * strength;
    tslBuf[o + 14] = m.softness;
    tslBuf[o + 15] = phaseInt + irregFrac;
  }
  const tslBirths = birthmarks.slice(0, TSL_MAX_BIRTHMARKS);
  const bBase = TSL_MAX_MOLES * 16;
  for (let j = 0; j < tslBirths.length; j++) {
    const bm = tslBirths[j];
    const rMaj = Math.max(0.004, bm.radiusMajor);
    const rMin = Math.max(0.003, bm.radiusMinor);
    const rBound = Math.max(rMaj, rMin) * 1.65;
    const invDepthR = 1 / Math.max(0.009, rMaj * 0.80);
    const o = bBase + j * 24;
    tslBuf[o] = bm.position[0];
    tslBuf[o + 1] = bm.position[1];
    tslBuf[o + 2] = bm.position[2];
    tslBuf[o + 3] = rBound * rBound;
    tslBuf[o + 4] = bm.tangent[0] / rMaj;
    tslBuf[o + 5] = bm.tangent[1] / rMaj;
    tslBuf[o + 6] = bm.tangent[2] / rMaj;
    tslBuf[o + 7] = rMaj;
    tslBuf[o + 8] = bm.bitangent[0] / rMin;
    tslBuf[o + 9] = bm.bitangent[1] / rMin;
    tslBuf[o + 10] = bm.bitangent[2] / rMin;
    tslBuf[o + 11] = rMin;
    tslBuf[o + 12] = bm.normal[0];
    tslBuf[o + 13] = bm.normal[1];
    tslBuf[o + 14] = bm.normal[2];
    tslBuf[o + 15] = invDepthR;
    tslBuf[o + 16] = BIRTHMARK_CODE[bm.kind] ?? 0;
    tslBuf[o + 17] = bm.strength * strength;
    tslBuf[o + 18] = bm.borderJaggedness;
    tslBuf[o + 19] = bm.borderSoftness;
    tslBuf[o + 20] = bm.elevation;
    tslBuf[o + 21] = bm.internalMottle;
    tslBuf[o + 22] = bm.phase;
    tslBuf[o + 23] = bm.satelliteAmt;
  }

  if (marks) {
    marks.data = data;
    marks.texture = tex;
    marks.tslBuf = tslBuf;
    marks.tslMoleCount = tslMoles.length;
    marks.tslBirthCount = tslBirths.length;
  }
  return tex;
}

// ---------------------------------------------------------------------------
// 3. Procedural Dermatological Mole & Birthmark Generator
// ---------------------------------------------------------------------------

/**
 * Generate anatomically anchored moles (junctional, compound, intradermal, lentigo, beauty marks)
 * and congenital birthmarks (cafe-au-lait, port-wine, congenital melanocytic, hypopigmented)
 * for an adult human body.
 */
export function generateSkinMarks(source, person = {}, positions, options = {}) {
  if (options === false || options?.enabled === false) {
    const empty = {
      enabled: false,
      seed: 0,
      strength: 0,
      moles: [],
      birthmarks: [],
      summary: { moleCount: 0, birthmarkCount: 0, beautyMarks: 0, birthmarkKinds: [] },
    };
    packSkinMarksTexture(empty, options?.texture ?? null);
    return empty;
  }

  const opts = typeof options === 'object' && options !== null ? options : {};
  const atlas = getSkinAtlas(source);
  const { faces } = source;
  const sex = person.sex === 'male' ? 'male' : 'female';
  const age = clamp(person.age ?? 34, 18, 95);
  const toneIdx = clamp(person.tone ?? 3, 0, SKIN_TONES.length - 1);
  const skinLin = opts.skinColor ?? skinAlbedo(SKIN_TONES[toneIdx]);
  const skinLuma = 0.2126 * skinLin[0] + 0.7152 * skinLin[1] + 0.0722 * skinLin[2];
  const ageT = smoothstep(28, 76, age);

  const seed = (opts.seed !== undefined && opts.seed !== null)
    ? ((opts.seed * 2654435761) >>> 0 || 1)
    : hashDNA(opts.dna, person.tone ?? 17);
  const rand = rng(seed ^ 0x9e3779b9);

  const bald = Boolean(opts.bald);
  const strength = clamp(opts.strength ?? 1.0, 0, 2.5);
  const moleDensity = Math.max(0, opts.moleDensity ?? 1.0);

  // Build (or reuse cached) weighted triangle sampling CDF for this person's sex and hair coverage
  const cdfKey = `${sex}:${bald ? 1 : 0}`;
  const moleCdfs = (atlas._moleCdfs ??= {});
  let molePool = moleCdfs[cdfKey];
  if (!molePool) {
    const regWeights = REGIONAL_MOLE_DENSITY[sex];
    const trisList = [], cdfList = [];
    let wSum = 0;
    for (let t = 0; t < atlas.nTris; t++) {
      const rId = atlas.triRegion[t];
      if (rId < 0) continue;
      const rName = SKIN_MARK_REGIONS[rId];
      if (rName === 'scalp' && !bald) continue;
      const rw = regWeights[rName] ?? 1.0;
      const sunBoost = 0.76 + 0.48 * atlas.triSun[t];
      const w = atlas.triArea[t] * rw * sunBoost;
      if (w <= 0) continue;
      wSum += w;
      trisList.push(t);
      cdfList.push(wSum);
    }
    molePool = { activeTris: Int32Array.from(trisList), activeCdf: Float64Array.from(cdfList), totalWeight: wSum };
    moleCdfs[cdfKey] = molePool;
  }
  const { activeTris, activeCdf, totalWeight } = molePool;

  // Epidemiological adult nevus count: higher on fair/medium Fitzpatrick I-IV, lower on deep V-VI,
  // peaking in mid-adulthood with log-normal inter-individual genetic variance
  const lightSkinFactor = mix(0.42, 1.15, smoothstep(0.03, 0.36, skinLuma));
  const ageCurve = 0.80 + 0.28 * smoothstep(18, 42, age) - 0.08 * smoothstep(55, 85, age) + 0.14 * ageT;
  const geneticSpread = Math.exp(0.30 * clamp(rand.normal(), -1.75, 1.75));
  const targetMoleCount = opts.moleCount !== undefined
    ? clamp(Math.round(opts.moleCount), 0, 96)
    : moleDensity <= 0
      ? 0
      : clamp(Math.round(28 * lightSkinFactor * ageCurve * geneticSpread * moleDensity), 1, 96);

  const moles = [];
  const maxFacialMoles = opts.moleCount !== undefined
    ? Math.max(2, Math.ceil(targetMoleCount * 0.16))
    : Math.min(6, Math.max(1, Math.round(2.4 * Math.sqrt(Math.max(0.25, moleDensity)))));
  let facialCount = 0;

  const tooCloseToExisting = (pos, minDist) => {
    const md2 = minDist * minDist;
    for (let i = 0; i < moles.length; i++) {
      const q = moles[i].position;
      const d2 = (pos[0] - q[0]) ** 2 + (pos[1] - q[1]) ** 2 + (pos[2] - q[2]) ** 2;
      if (d2 < md2) return true;
    }
    return false;
  };

  const makeMoleAt = (tri, bary, { isBeautyMark = false, forceKind = null, scaleMul = 1.0 } = {}) => {
    const rId = atlas.triRegion[tri];
    const region = SKIN_MARK_REGIONS[rId] ?? 'chest';
    const sun = atlas.triSun[tri];
    const angle = atlas.triLanger[tri] + (rand() - 0.5) * 0.65;
    const frame = evalAnchorFrame(positions, faces, tri, bary, angle);

    // Choose dermatological nevus subtype
    let kind = forceKind;
    if (!kind) {
      if (isBeautyMark) {
        kind = rand() < 0.68 ? 'compound' : 'junctional';
      } else if (region === 'hand_dorsal' || region === 'foot_dorsal' || region === 'ear') {
        kind = rand() < 0.35 + 0.40 * ageT ? 'lentigo' : 'junctional';
      } else {
        const pLentigo = clamp(0.05 + 0.22 * ageT * sun, 0.04, 0.32);
        const pIntra = region === 'face' ? (0.04 + 0.10 * ageT) : (0.08 + 0.14 * ageT);
        const pComp = 0.30;
        const u = rand();
        if (u < pLentigo) kind = 'lentigo';
        else if (u < pLentigo + pIntra) kind = 'intradermal';
        else if (u < pLentigo + pIntra + pComp) kind = 'compound';
        else kind = 'junctional';
      }
    }

    // Physical semi-axes (metres): sub-millimetre pinpoint nevi (0.75 mm) up to 3.8 mm compound/dermal nevi
    const regionCap = region === 'face' ? (isBeautyMark ? 0.00185 : 0.00165)
      : (region === 'ear' || region === 'hand_dorsal' || region === 'foot_dorsal') ? 0.00155
      : region === 'neck' ? 0.00240
      : 0.00380;

    let baseR;
    if (isBeautyMark) {
      baseR = mix(0.00095, 0.00175, rand() ** 1.15);
    } else if (kind === 'junctional') {
      baseR = mix(0.00072, 0.00235, rand() ** 1.45);
    } else if (kind === 'compound') {
      baseR = mix(0.00115, 0.00315, rand() ** 1.30);
    } else if (kind === 'intradermal') {
      baseR = mix(0.00150, 0.00350, rand() ** 1.25);
    } else {
      // lentigo
      baseR = mix(0.00110, 0.00340, rand() ** 1.35);
    }
    baseR = clamp(baseR * scaleMul, 0.00060, regionCap);

    const eccentricity = kind === 'lentigo'
      ? mix(1.12, 1.52, rand())
      : isBeautyMark
        ? mix(1.00, 1.18, rand())
        : mix(1.02, 1.34, rand());
    const radiusMajor = baseR * Math.sqrt(eccentricity);
    const radiusMinor = baseR / Math.sqrt(eccentricity);

    // Physical 3D papular dome height in metres (0 for flat macules, 0.16-0.58 mm for raised nevi)
    let elevation = 0;
    if (kind === 'compound') {
      elevation = mix(0.00016, isBeautyMark ? 0.00032 : 0.00042, rand()) * (baseR / 0.0020) ** 0.45;
    } else if (kind === 'intradermal') {
      elevation = mix(0.00030, 0.00058, rand()) * (baseR / 0.0024) ** 0.50;
    } else if (kind === 'junctional' && rand() < 0.25) {
      elevation = mix(0.00003, 0.00008, rand());
    }

    // Eumelanin & dermal hemoglobin optical depth (complexion-adaptive so dark skin gets deep
    // rich espresso-ebony nevi and fair skin gets natural warm sepia-umber nevi, never grey)
    const darkSkinBoost = mix(1.22, 0.96, smoothstep(0.04, 0.35, skinLuma));
    let melanin, redness, softness, irregularity;
    if (kind === 'junctional') {
      melanin = mix(0.72, 1.48, rand()) * darkSkinBoost;
      redness = mix(0.05, 0.18, rand());
      softness = isBeautyMark ? mix(0.15, 0.24, rand()) : mix(0.18, 0.32, rand());
      irregularity = isBeautyMark ? mix(0.07, 0.14, rand()) : mix(0.10, 0.24, rand());
    } else if (kind === 'compound') {
      melanin = mix(0.88, 1.68, rand()) * darkSkinBoost;
      redness = mix(0.10, 0.26, rand());
      softness = isBeautyMark ? mix(0.16, 0.25, rand()) : mix(0.20, 0.36, rand());
      irregularity = isBeautyMark ? mix(0.06, 0.13, rand()) : mix(0.11, 0.25, rand());
    } else if (kind === 'intradermal') {
      // Deeper dermal melanocytes: warmer flesh-tan to medium umber with higher dermal vascular warmth
      melanin = mix(0.32, 0.82, rand()) * darkSkinBoost;
      redness = mix(0.18, 0.40, rand());
      softness = mix(0.24, 0.40, rand());
      irregularity = mix(0.08, 0.18, rand());
    } else {
      // Solar / simple lentigo: flat amber-tan scalloped epidermal macule
      melanin = mix(0.36, 0.78, rand()) * darkSkinBoost;
      redness = mix(0.04, 0.14, rand());
      softness = mix(0.22, 0.38, rand());
      irregularity = mix(0.28, 0.54, rand());
    }
    if (isBeautyMark) melanin = Math.max(melanin, 1.05 * darkSkinBoost);

    return {
      id: moles.length,
      kind,
      region,
      isBeautyMark,
      triangle: tri,
      bary,
      angle,
      vertex: frame.vertex,
      position: frame.position,
      normal: frame.normal,
      tangent: frame.tangent,
      bitangent: frame.bitangent,
      radius: baseR,
      radiusMajor,
      radiusMinor,
      eccentricity,
      elevation,
      melanin,
      redness,
      softness,
      irregularity,
      phase: 1 + Math.floor(rand() * 980),
    };
  };

  // Optional beauty mark placement (~52% in 'auto', 100% if beautyMark === true, 0% if false)
  const wantBeauty = opts.beautyMark === true
    || (opts.beautyMark !== false && targetMoleCount >= 4 && moleDensity >= 0.4 && rand() < 0.52);
  if (wantBeauty && atlas.beautyTris.length > 0 && moles.length < targetMoleCount) {
    for (let attempt = 0; attempt < 24; attempt++) {
      const idx = binarySearchCdf(atlas.beautyCdf, rand() * atlas.beautySum);
      const tri = atlas.beautyTris[idx];
      const bary = sampleBarycentric(rand);
      const cand = makeMoleAt(tri, bary, { isBeautyMark: true });
      if (!tooCloseToExisting(cand.position, 0.018)) {
        moles.push(cand);
        if (cand.region === 'face') facialCount++;
        break;
      }
    }
  }

  // Custom user-specified moles (by region or triangle)
  if (Array.isArray(opts.moles)) {
    for (const spec of opts.moles) {
      if (moles.length >= 96) break;
      let tri = spec.triangle;
      if (tri === undefined || tri < 0 || atlas.triRegion[tri] < 0) {
        const rIdx = REGION_INDEX[spec.region ?? 'upper_back'] ?? REGION_INDEX.upper_back;
        const rc = atlas.regionCdfs[rIdx];
        if (!rc || !rc.list.length) continue;
        tri = rc.list[binarySearchCdf(rc.cdf, rand() * rc.totalArea)];
      }
      const bary = spec.bary ?? sampleBarycentric(rand);
      const m = makeMoleAt(tri, bary, {
        isBeautyMark: Boolean(spec.isBeautyMark),
        forceKind: MOLE_KINDS.includes(spec.kind) ? spec.kind : null,
      });
      if (spec.radius) {
        m.radius = clamp(spec.radius, 0.0005, 0.008);
        m.radiusMajor = m.radius * Math.sqrt(m.eccentricity);
        m.radiusMinor = m.radius / Math.sqrt(m.eccentricity);
      }
      if (spec.elevation !== undefined) m.elevation = clamp(spec.elevation, 0, 0.0012);
      if (spec.melanin !== undefined) m.melanin = clamp(spec.melanin, 0.05, 2.5);
      moles.push(m);
    }
  }

  // Main epidemiological mole sampling + natural constellation pairs (~22% of trunk/limb nevi)
  for (let attempt = 0; attempt < targetMoleCount * 16 && moles.length < targetMoleCount && activeTris.length > 0; attempt++) {
    const idx = binarySearchCdf(activeCdf, rand() * totalWeight);
    const tri = activeTris[idx];
    const rName = SKIN_MARK_REGIONS[atlas.triRegion[tri]];
    if (rName === 'face' && facialCount >= maxFacialMoles) continue;
    if (rName === 'face' && opts.beautyMark === false && facialCount >= 1) continue;

    const bary = sampleBarycentric(rand);
    const cand = makeMoleAt(tri, bary);
    const minSep = rName === 'face' ? 0.020 : Math.max(0.013, (cand.radiusMajor * 4.5));
    if (tooCloseToExisting(cand.position, minSep)) continue;

    moles.push(cand);
    if (rName === 'face') facialCount++;

    // ~22% chance on trunk/limbs to form a natural 2-mole constellation 1.6 - 3.8 cm apart
    if (
      moles.length < targetMoleCount
      && rName !== 'face' && rName !== 'ear' && rName !== 'hand_dorsal' && rName !== 'foot_dorsal'
      && rand() < 0.22
    ) {
      // Walk 2-3 triangle hops on the skin graph to pick a nearby anatomical neighbor
      let curTri = tri;
      for (let hop = 0; hop < 3; hop++) {
        const corner = faces[curTri * 3 + Math.floor(rand() * 3)];
        const ring = atlas.vertTris[corner];
        if (ring && ring.length) curTri = ring[Math.floor(rand() * ring.length)];
      }
      if (atlas.triRegion[curTri] >= 0 && SKIN_MARK_REGIONS[atlas.triRegion[curTri]] !== 'face') {
        const sat = makeMoleAt(curTri, sampleBarycentric(rand), {
          forceKind: 'junctional',
          scaleMul: mix(0.58, 0.85, rand()),
        });
        const dist = Math.hypot(
          sat.position[0] - cand.position[0],
          sat.position[1] - cand.position[1],
          sat.position[2] - cand.position[2],
        );
        if (dist > 0.012 && dist < 0.052 && !tooCloseToExisting(sat.position, 0.011)) {
          moles.push(sat);
        }
      }
    }
  }

  // -------------------------------------------------------------------------
  // Congenital Birthmarks
  // -------------------------------------------------------------------------
  const birthmarks = [];
  const bmOpt = opts.birthmarks ?? 'auto';

  // Build (or reuse cached) weighted triangle pool for automatic birthmark placement
  let bmPool = atlas._bmPool;
  if (!bmPool) {
    const trisList = [], cdfList = [];
    let wSum = 0;
    for (const [rName, rw] of Object.entries(AUTO_BIRTHMARK_WEIGHTS)) {
      const rc = atlas.regionCdfs[REGION_INDEX[rName]];
      if (!rc) continue;
      for (let i = 0; i < rc.list.length; i++) {
        const t = rc.list[i];
        wSum += atlas.triArea[t] * rw;
        trisList.push(t);
        cdfList.push(wSum);
      }
    }
    bmPool = { bmTris: Int32Array.from(trisList), bmCdf: Float64Array.from(cdfList), bmWeightSum: wSum };
    atlas._bmPool = bmPool;
  }
  const { bmTris, bmCdf, bmWeightSum } = bmPool;

  const sampleAutoBirthmarkKind = () => {
    const u = rand();
    if (u < 0.50) return 'cafeAuLait';
    if (u < 0.72) return 'portWine';
    if (u < 0.88) return 'melanocytic';
    return 'hypopigmented';
  };

  const makeBirthmark = (spec = {}) => {
    const kind = BIRTHMARK_KINDS.includes(spec.kind) ? spec.kind : sampleAutoBirthmarkKind();
    let tri = spec.triangle;
    if (tri === undefined || tri < 0 || atlas.triRegion[tri] < 0) {
      if (spec.region && REGION_INDEX[spec.region] !== undefined) {
        const rc = atlas.regionCdfs[REGION_INDEX[spec.region]];
        if (rc && rc.list.length) {
          tri = rc.list[binarySearchCdf(rc.cdf, rand() * rc.totalArea)];
        }
      }
      if (tri === undefined && bmTris.length) {
        tri = bmTris[binarySearchCdf(bmCdf, rand() * bmWeightSum)];
      }
    }
    if (tri === undefined) return null;

    const rId = atlas.triRegion[tri];
    const region = SKIN_MARK_REGIONS[rId] ?? 'flank';
    const bary = spec.bary ?? sampleBarycentric(rand);
    // Align major axis gently with local Langer skin-tension cleavage lines
    const angle = spec.angle ?? (atlas.triLanger[tri] + (rand() - 0.5) * 0.52);
    const frame = evalAnchorFrame(positions, faces, tri, bary, angle);

    const isNarrowRegion = region === 'neck' || region === 'forearm' || region === 'face' || region === 'hand_dorsal' || region === 'foot_dorsal';
    const sizeCap = region === 'face' ? 0.022 : isNarrowRegion ? 0.028 : 0.062;

    let baseRadius, aspect, bmStrength, borderJaggedness, borderSoftness, elevation, internalMottle, satelliteAmt;
    if (kind === 'cafeAuLait') {
      baseRadius = mix(0.012, Math.min(sizeCap, 0.046), rand() ** 1.15);
      aspect = mix(1.30, 2.20, rand());
      // Warm epidermal melanin increase ("coffee with milk" contrast adapted to base tone)
      bmStrength = mix(0.28, 0.56, rand()) * mix(1.18, 0.92, smoothstep(0.04, 0.35, skinLuma));
      borderJaggedness = mix(0.28, 0.52, rand()); // signature "coast of Maine" serrated edge
      borderSoftness = mix(0.045, 0.095, rand()); // crisp macular border
      elevation = 0.0;
      internalMottle = mix(0.06, 0.16, rand());
      satelliteAmt = mix(0.05, 0.22, rand());
    } else if (kind === 'portWine') {
      baseRadius = mix(0.015, Math.min(sizeCap, 0.054), rand() ** 1.10);
      aspect = mix(1.20, 1.95, rand());
      bmStrength = mix(0.34, 0.68, rand());
      borderJaggedness = mix(0.34, 0.58, rand()); // multi-lobular geographic capillary bed
      borderSoftness = mix(0.09, 0.19, rand());
      elevation = 0.0;
      internalMottle = mix(0.24, 0.48, rand());
      satelliteAmt = mix(0.22, 0.50, rand());
    } else if (kind === 'melanocytic') {
      // Congenital melanocytic nevus: slightly smaller, richer umber velvety plaque with micro-speckling
      baseRadius = mix(0.0075, Math.min(sizeCap * 0.85, 0.028), rand() ** 1.25);
      aspect = mix(1.12, 1.68, rand());
      bmStrength = mix(0.62, 1.08, rand()) * mix(1.16, 0.94, smoothstep(0.04, 0.35, skinLuma));
      borderJaggedness = mix(0.20, 0.38, rand());
      borderSoftness = mix(0.07, 0.14, rand());
      elevation = mix(0.00012, 0.00026, rand());
      internalMottle = mix(0.22, 0.45, rand());
      satelliteAmt = mix(0.18, 0.44, rand());
    } else {
      // Hypopigmented macule (nevus depigmentosus): splashed / ash-leaf partial melanin reduction
      baseRadius = mix(0.013, Math.min(sizeCap, 0.044), rand() ** 1.15);
      aspect = mix(1.35, 2.35, rand());
      bmStrength = mix(0.36, 0.66, rand());
      borderJaggedness = mix(0.32, 0.56, rand());
      borderSoftness = mix(0.10, 0.22, rand());
      elevation = 0.0;
      internalMottle = mix(0.12, 0.28, rand());
      satelliteAmt = mix(0.16, 0.40, rand());
    }

    if (spec.radius) baseRadius = clamp(spec.radius, 0.005, 0.090);
    const radiusMajor = spec.radiusMajor ?? (baseRadius * Math.sqrt(aspect));
    const radiusMinor = spec.radiusMinor ?? (baseRadius / Math.sqrt(aspect));
    if (spec.strength !== undefined) bmStrength = clamp(spec.strength, 0.05, 1.8);
    if (spec.elevation !== undefined) elevation = clamp(spec.elevation, 0, 0.0008);

    return {
      id: birthmarks.length,
      kind,
      region,
      triangle: tri,
      bary,
      angle,
      vertex: frame.vertex,
      position: frame.position,
      normal: frame.normal,
      tangent: frame.tangent,
      bitangent: frame.bitangent,
      radiusMajor,
      radiusMinor,
      strength: bmStrength,
      borderJaggedness,
      borderSoftness,
      elevation,
      internalMottle,
      satelliteAmt,
      phase: 3.7 + rand() * 420.0,
    };
  };

  const bmSpecifications = [];
  if (bmOpt === 'auto') {
    const roll = rand();
    const nAuto = roll < 0.32 ? 1 : roll < 0.37 ? 2 : 0;
    for (let i = 0; i < nAuto; i++) bmSpecifications.push({});
  } else if (typeof bmOpt === 'string' && BIRTHMARK_KINDS.includes(bmOpt)) {
    bmSpecifications.push({ kind: bmOpt });
  } else if (typeof bmOpt === 'number' && bmOpt > 0) {
    const nReq = clamp(Math.round(bmOpt), 0, MAX_BIRTHMARKS);
    for (let i = 0; i < nReq; i++) bmSpecifications.push({});
  } else if (bmOpt === true) {
    bmSpecifications.push({});
  } else if (Array.isArray(bmOpt)) {
    for (const s of bmOpt.slice(0, MAX_BIRTHMARKS)) bmSpecifications.push(s || {});
  }

  for (const spec of bmSpecifications) {
    if (birthmarks.length >= MAX_BIRTHMARKS) break;
    for (let attempt = 0; attempt < 16; attempt++) {
      const cand = makeBirthmark(spec);
      if (!cand) break;
      const clash = birthmarks.some((other) => {
        const d = Math.hypot(
          cand.position[0] - other.position[0],
          cand.position[1] - other.position[1],
          cand.position[2] - other.position[2],
        );
        return d < (cand.radiusMajor + other.radiusMajor) * 1.25;
      });
      if (!clash || spec.triangle !== undefined || attempt === 15) {
        cand.id = birthmarks.length;
        birthmarks.push(cand);
        break;
      }
    }
  }

  const marks = {
    enabled: true,
    seed,
    strength,
    moleDensity,
    skinLuma,
    moles,
    birthmarks,
    texture: null,
    data: null,
    summary: {
      moleCount: moles.length,
      birthmarkCount: birthmarks.length,
      beautyMarks: moles.filter((m) => m.isBeautyMark).length,
      birthmarkKinds: birthmarks.map((b) => b.kind),
    },
  };
  packSkinMarksTexture(marks, opts.texture ?? null);
  return marks;
}

/**
 * Re-project existing anchored `marks` onto updated 32,520-vertex `positions` (e.g. live body
 * morph sliders in `index.html`) so every mole & birthmark rides smoothly on its exact skin point.
 */
export function projectSkinMarks(marks, positions, faces) {
  if (!marks || !marks.enabled) return marks;
  for (const m of marks.moles) {
    const f = evalAnchorFrame(positions, faces, m.triangle, m.bary, m.angle);
    m.position = f.position;
    m.normal = f.normal;
    m.tangent = f.tangent;
    m.bitangent = f.bitangent;
  }
  for (const bm of marks.birthmarks) {
    const f = evalAnchorFrame(positions, faces, bm.triangle, bm.bary, bm.angle);
    bm.position = f.position;
    bm.normal = f.normal;
    bm.tangent = f.tangent;
    bm.bitangent = f.bitangent;
  }
  packSkinMarksTexture(marks, marks.texture);
  return marks;
}

// ---------------------------------------------------------------------------
// 4. Pure CPU Evaluator (1:1 Mathematical Parity with SKIN_MARK_GLSL)
// ---------------------------------------------------------------------------

/**
 * Evaluate the procedural mole and birthmark field at any 3D rest-space point `p = [x, y, z]`
 * against linear RGB `baseSkinLinear`. Matches `SKIN_MARK_GLSL` for quantitative testing & baking.
 */
export function evalSkinMarkAt(marks, p, baseSkinLinear = [0.45, 0.28, 0.20], pixFoot = 0.00015) {
  let r = baseSkinLinear[0], g = baseSkinLinear[1], b = baseSkinLinear[2];
  if (!marks || marks.enabled === false) {
    return {
      color: [r, g, b],
      heightMeters: 0,
      roughDelta: 0,
      oilMul: 1,
      poreMul: 1,
      transBoost: 0,
      moleCoverage: 0,
      birthmarkCoverage: 0,
    };
  }

  const strength = clamp(marks.strength ?? 1.0, 0, 2.5);
  let heightMeters = 0;
  let roughDelta = 0;
  let oilMul = 1.0;
  let poreMul = 1.0;
  let transBoost = 0.0;
  let moleCoverage = 0.0;
  let birthmarkCoverage = 0.0;

  // 1. Evaluate Congenital Birthmarks first (epidermal/dermal background layer beneath discrete nevi)
  const skinLum = Math.max(0.015, 0.2126 * r + 0.7152 * g + 0.0722 * b);
  for (let j = 0; j < marks.birthmarks.length; j++) {
    const bm = marks.birthmarks[j];
    const dx = p[0] - bm.position[0], dy = p[1] - bm.position[1], dz = p[2] - bm.position[2];
    const rMaj = Math.max(0.004, bm.radiusMajor);
    const rMin = Math.max(0.003, bm.radiusMinor);
    const rBound = Math.max(rMaj, rMin) * 1.65;
    if (dx * dx + dy * dy + dz * dz >= rBound * rBound) continue;

    const u = (dx * bm.tangent[0] + dy * bm.tangent[1] + dz * bm.tangent[2]) / rMaj;
    const v = (dx * bm.bitangent[0] + dy * bm.bitangent[1] + dz * bm.bitangent[2]) / rMin;
    const dn = dx * bm.normal[0] + dy * bm.normal[1] + dz * bm.normal[2];
    const w = dn / Math.max(0.009, rMaj * 0.80);
    const depthGuard = 1 - smoothstep(0.65, 1.12, Math.abs(w));
    if (depthGuard <= 0.001) continue;

    const ph = bm.phase;
    const invScale = 1 / Math.max(0.010, Math.sqrt(rMaj * rMin));
    const macroLobe = (cgFbm3(p[0] * invScale * 1.35 + ph, p[1] * invScale * 1.35 + ph * 0.7, p[2] * invScale * 1.35) - 0.5) * 1.15;
    const midGeo = (cgFbm3(p[0] * invScale * 3.8 - ph * 0.4, p[1] * invScale * 3.8 + ph, p[2] * invScale * 3.8) - 0.5) * 0.62;
    const fineCoast = (cgNoise3(p[0] * 380.0 + ph, p[1] * 380.0, p[2] * 380.0 + ph * 0.5) - 0.5) * 0.28
      * (1 - smoothstep(0.0008, 0.0028, pixFoot));

    const rBase = Math.hypot(u, v);
    const warp = bm.borderJaggedness * (macroLobe + midGeo + fineCoast);
    const rWarped = rBase + warp;
    const aa = Math.max(bm.borderSoftness, (pixFoot / Math.min(rMaj, rMin)) * 1.35);
    let mask = (1 - smoothstep(1.0 - aa, 1.0 + aa, rWarped)) * depthGuard;

    // Subtle peripheral satellite micro-islands right outside the jagged border
    if (bm.satelliteAmt > 0.02 && rBase < 1.38 && mask < 0.92) {
      const satN = cgNoise3(p[0] * invScale * 7.5 + ph * 1.3, p[1] * invScale * 7.5, p[2] * invScale * 7.5 + 4.1);
      const satRing = smoothstep(0.82, 1.02, rWarped) * (1 - smoothstep(1.08, 1.30, rWarped));
      const sat = smoothstep(0.70, 0.86, satN) * satRing * bm.satelliteAmt * depthGuard;
      mask = Math.max(mask, sat * 0.82);
    }
    if (mask <= 0.001) continue;

    birthmarkCoverage = Math.max(birthmarkCoverage, mask);
    const mottleN = cgFbm3(p[0] * invScale * 4.5 + ph * 0.3, p[1] * invScale * 4.5 + 9.2, p[2] * invScale * 4.5);
    const internalMod = 1.0 + bm.internalMottle * (mottleN - 0.48) * 1.15;
    const effStr = bm.strength * strength * clamp(internalMod, 0.45, 1.55) * mask;

    if (bm.kind === 'cafeAuLait') {
      // Beer-Lambert epidermal melanin hyperpigmentation (warm coffee-tan across all skin tones)
      r *= Math.exp(-effStr * 0.62);
      g *= Math.exp(-effStr * 0.94);
      b *= Math.exp(-effStr * 1.32);
    } else if (bm.kind === 'portWine') {
      // Dermal capillary ectasia (oxy/deoxy-hemoglobin absorption filtered by epidermal melanin)
      const melShield = 0.44 + 0.56 * smoothstep(0.03, 0.30, skinLum);
      const hStr = effStr * melShield;
      r *= Math.exp(-hStr * 0.14) * (1 + 0.04 * mask);
      g *= Math.exp(-hStr * 0.86);
      b *= Math.exp(-hStr * 0.72);
      transBoost = Math.max(transBoost, 0.38 * mask);
    } else if (bm.kind === 'melanocytic') {
      // Congenital melanocytic plaque: deeper umber + micro-nest speckles + velvety dermal elevation
      const speck = smoothstep(0.60, 0.82, cgNoise3(p[0] * 520.0 + ph, p[1] * 520.0, p[2] * 520.0));
      const mStr = effStr * (1.0 + 0.28 * speck);
      r *= Math.exp(-mStr * 0.72);
      g *= Math.exp(-mStr * 1.04);
      b *= Math.exp(-mStr * 1.42);
      const pebble = 0.78 + 0.44 * cgNoise3(p[0] * 720.0 + ph, p[1] * 720.0, p[2] * 720.0);
      const domeAA = 1 - smoothstep(0.0006, 0.0022, pixFoot);
      heightMeters += bm.elevation * pebble * mask * domeAA;
      roughDelta += 0.065 * mask;
      oilMul *= 1 - 0.36 * mask;
      poreMul *= 1 - 0.30 * mask;
    } else {
      // Hypopigmented macule (nevus depigmentosus): partial localized melanin reduction
      const liftT = clamp(effStr * 0.82, 0, 0.72);
      const lr = Math.min(0.76, (r ** 0.74) * 1.22 + 0.020);
      const lg = Math.min(0.66, (g ** 0.76) * 1.19 + 0.014);
      const lb = Math.min(0.58, (b ** 0.78) * 1.16 + 0.011);
      r = mix(r, lr, liftT);
      g = mix(g, lg, liftT);
      b = mix(b, lb, liftT);
    }
  }

  // 2. Evaluate Discrete Melanocytic Nevi (Moles)
  for (let i = 0; i < marks.moles.length; i++) {
    const m = marks.moles[i];
    const dx = p[0] - m.position[0], dy = p[1] - m.position[1], dz = p[2] - m.position[2];
    const rMaj = Math.max(0.0004, m.radiusMajor);
    const rMin = Math.max(0.00035, m.radiusMinor);
    const rBound = rMaj * 1.70;
    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 >= rBound * rBound) continue;

    const u = (dx * m.tangent[0] + dy * m.tangent[1] + dz * m.tangent[2]) / rMaj;
    const v = (dx * m.bitangent[0] + dy * m.bitangent[1] + dz * m.bitangent[2]) / rMin;
    const dn = dx * m.normal[0] + dy * m.normal[1] + dz * m.normal[2];
    const w = dn / Math.max(0.0028, rMaj * 1.95);
    const rNorm = Math.hypot(u, v, w);
    if (rNorm > 1.65) continue;

    const ph = Math.round(m.phase);
    const rMean = 0.5 * (rMaj + rMin);
    const n1 = cgNoise3(p[0] * (1.8 / rMean) + ph * 1.7, p[1] * (1.8 / rMean) + ph * 0.9, p[2] * (1.8 / rMean)) - 0.5;
    const n2 = cgNoise3(p[0] * (4.2 / rMean) + ph * 0.5, p[1] * (4.2 / rMean), p[2] * (4.2 / rMean) + ph * 1.3) - 0.5;
    const rWarped = rNorm + m.irregularity * (0.72 * n1 + 0.28 * n2);

    // Energy-conserving analytical footprint pre-filtering prevents distant sub-pixel mole shimmer
    const footRatio = pixFoot / Math.max(1e-5, rMean);
    const aaSoft = Math.max(m.softness, footRatio * 0.95);
    const areaScale = clamp(1 / Math.max(1, footRatio * 0.82), 0, 1) ** 2;
    const outerCov = (1 - smoothstep(1.0 - aaSoft, 1.0 + aaSoft * 0.85, rWarped)) * areaScale;
    if (outerCov <= 0.001) continue;

    // Darker central melanocyte nest core + softer junctional shoulder
    const coreCov = (1 - smoothstep(0.15, 0.78, rWarped)) * outerCov;
    const melDepth = m.melanin * strength * (0.68 * outerCov + 0.42 * coreCov);
    const hemeDepth = m.redness * strength * outerCov;

    r *= Math.exp(-melDepth * 0.70 - hemeDepth * 0.12);
    g *= Math.exp(-melDepth * 1.02 - hemeDepth * 0.68);
    b *= Math.exp(-melDepth * 1.40 - hemeDepth * 0.62);

    moleCoverage = Math.max(moleCoverage, outerCov);

    if (m.elevation > 1e-6) {
      // Smooth C-infinity papular dome profile, Nyquist band-limited when sub-pixel
      const domeR = clamp(rNorm * (1 + 0.25 * m.irregularity * n1), 0, 1.08);
      const dome = Math.max(0, 1 - (domeR / 1.08) ** 2) ** 1.65;
      const domeAA = 1 - smoothstep(0.32, 0.85, footRatio);
      heightMeters += m.elevation * Math.min(1.3, strength) * dome * domeAA;
      const raisedW = clamp(m.elevation / 0.00035, 0, 1) * outerCov;
      roughDelta += 0.03 * outerCov - 0.04 * raisedW;
      oilMul *= 1 - 0.28 * outerCov;
      poreMul *= 1 - 0.68 * raisedW;
    } else {
      roughDelta += 0.025 * outerCov;
      oilMul *= 1 - 0.22 * outerCov;
    }
  }

  return {
    color: [r, g, b],
    heightMeters,
    roughDelta: clamp(roughDelta, -0.12, 0.22),
    oilMul: clamp(oilMul, 0.15, 1.0),
    poreMul: clamp(poreMul, 0.10, 1.0),
    transBoost: clamp(transBoost, 0.0, 0.65),
    moleCoverage: clamp(moleCoverage, 0, 1),
    birthmarkCoverage: clamp(birthmarkCoverage, 0, 1),
  };
}

// ---------------------------------------------------------------------------
// 5. Sub-Millimetre GLSL Evaluator (Strictly Balanced Delimiters, Uniform Derivatives)
// ---------------------------------------------------------------------------

export const SKIN_MARK_GLSL = /* glsl */`
uniform sampler2D uSkinMarkTex;

vec4 hbSkinMarkTexel( float col, float row ) {
  return texture2D( uSkinMarkTex, vec2( ( col + 0.5 ) / 64.0, ( row + 0.5 ) / 65.0 ) );
}

// Evaluate congenital birthmarks and discrete melanocytic nevi in stationary 3D rest space.
// Outputs:
//   colorRgb    : modified linear diffuse albedo
//   markOut.x   : physical height displacement in metres [added to hMeters]
//   markOut.y   : roughness delta
//   markOut.z   : specular oil & pore retention multiplier [0..1]
//   markOut.w   : thin-tissue vascular SSS translucency boost
vec4 hbEvalSkinMarks( vec3 restP, float pixFoot, inout vec3 colorRgb, out float poreKeep ) {
  poreKeep = 1.0;
  float binF = clamp( floor( ( restP.y - ( -0.05 ) ) / 0.035 ), 0.0, 63.0 );
  vec4 hdr = hbSkinMarkTexel( 0.0, binF );
  float moleCount = hdr.x;
  float birthCount = hdr.y;
  if ( moleCount < 0.5 && birthCount < 0.5 ) {
    return vec4( 0.0, 0.0, 1.0, 0.0 );
  }

  float heightM = 0.0;
  float roughAdd = 0.0;
  float oilKeep = 1.0;
  float transBoost = 0.0;
  float skinLum = max( 0.015, dot( colorRgb, vec3( 0.2126, 0.7152, 0.0722 ) ) );

  // 1. Congenital Birthmarks [row 64, up to 8 geographic/serrated dermal & epidermal patches]
  if ( birthCount > 0.5 ) {
    for ( int j = 0; j < 8; j++ ) {
      if ( float( j ) >= birthCount ) break;
      float bx = 1.0 + float( j ) * 6.0;
      vec4 b0 = hbSkinMarkTexel( bx, 64.0 );
      vec3 d = restP - b0.xyz;
      if ( dot( d, d ) >= b0.w ) continue;

      vec4 b1 = hbSkinMarkTexel( bx + 1.0, 64.0 );
      vec4 b2 = hbSkinMarkTexel( bx + 2.0, 64.0 );
      vec4 b3 = hbSkinMarkTexel( bx + 3.0, 64.0 );
      float w = dot( d, b3.xyz ) * b3.w;
      float depthGuard = 1.0 - smoothstep( 0.65, 1.12, abs( w ) );
      if ( depthGuard <= 0.001 ) continue;

      vec4 b4 = hbSkinMarkTexel( bx + 4.0, 64.0 );
      vec4 b5 = hbSkinMarkTexel( bx + 5.0, 64.0 );
      float u = dot( d, b1.xyz );
      float v = dot( d, b2.xyz );
      float rMaj = b1.w;
      float rMin = b2.w;
      float ph = b5.z;
      float invScale = 1.0 / max( 0.010, sqrt( rMaj * rMin ) );

      float macroLobe = ( cgFbm( restP * ( invScale * 1.35 ) + vec3( ph, ph * 0.7, 0.0 ) ) - 0.5 ) * 1.15;
      float midGeo = ( cgFbm( restP * ( invScale * 3.8 ) + vec3( -ph * 0.4, ph, 0.0 ) ) - 0.5 ) * 0.62;
      float fineCoast = ( cgNoise( vec3( restP.x * 380.0 + ph, restP.y * 380.0, restP.z * 380.0 + ph * 0.5 ) ) - 0.5 ) * 0.28
        * ( 1.0 - smoothstep( 0.0008, 0.0028, pixFoot ) );

      float rBase = length( vec2( u, v ) );
      float rWarped = rBase + b4.z * ( macroLobe + midGeo + fineCoast );
      float aa = max( b4.w, ( pixFoot / min( rMaj, rMin ) ) * 1.35 );
      float mask = ( 1.0 - smoothstep( 1.0 - aa, 1.0 + aa, rWarped ) ) * depthGuard;

      if ( b5.w > 0.02 && rBase < 1.38 && mask < 0.92 ) {
        float satN = cgNoise( vec3( restP.x * invScale * 7.5 + ph * 1.3, restP.y * invScale * 7.5, restP.z * invScale * 7.5 + 4.1 ) );
        float satRing = smoothstep( 0.82, 1.02, rWarped ) * ( 1.0 - smoothstep( 1.08, 1.30, rWarped ) );
        float sat = smoothstep( 0.70, 0.86, satN ) * satRing * b5.w * depthGuard;
        mask = max( mask, sat * 0.82 );
      }
      if ( mask <= 0.001 ) continue;

      float mottleN = cgFbm( restP * ( invScale * 4.5 ) + vec3( ph * 0.3, 9.2, 0.0 ) );
      float internalMod = clamp( 1.0 + b5.y * ( mottleN - 0.48 ) * 1.15, 0.45, 1.55 );
      float effStr = b4.y * internalMod * mask;
      float kind = b4.x;

      if ( kind < 0.5 ) {
        // Cafe-au-lait macule: pure epidermal melanin increase
        colorRgb *= exp( -effStr * vec3( 0.62, 0.94, 1.32 ) );
      } else if ( kind < 1.5 ) {
        // Port-wine vascular stain: dermal capillary hemoglobin absorption
        float melShield = 0.44 + 0.56 * smoothstep( 0.03, 0.30, skinLum );
        float hStr = effStr * melShield;
        colorRgb *= exp( -hStr * vec3( 0.14, 0.86, 0.72 ) );
        colorRgb.r *= 1.0 + 0.04 * mask;
        transBoost = max( transBoost, 0.38 * mask );
      } else if ( kind < 2.5 ) {
        // Congenital melanocytic nevus: umber plaque + micro-speckles + velvety dermal relief
        float speck = smoothstep( 0.60, 0.82, cgNoise( vec3( restP.x * 520.0 + ph, restP.y * 520.0, restP.z * 520.0 ) ) );
        float mStr = effStr * ( 1.0 + 0.28 * speck );
        colorRgb *= exp( -mStr * vec3( 0.72, 1.04, 1.42 ) );
        float pebble = 0.78 + 0.44 * cgNoise( vec3( restP.x * 720.0 + ph, restP.y * 720.0, restP.z * 720.0 ) );
        float domeAA = 1.0 - smoothstep( 0.0006, 0.0022, pixFoot );
        heightM += b5.x * pebble * mask * domeAA;
        roughAdd += 0.065 * mask;
        oilKeep *= 1.0 - 0.36 * mask;
        poreKeep *= 1.0 - 0.30 * mask;
      } else {
        // Hypopigmented macule [nevus depigmentosus]: localized partial melanin reduction
        float liftT = clamp( effStr * 0.82, 0.0, 0.72 );
        vec3 lifted = min(
          vec3( 0.76, 0.66, 0.58 ),
          pow( max( colorRgb, vec3( 0.001 ) ), vec3( 0.74, 0.76, 0.78 ) ) * vec3( 1.22, 1.19, 1.16 ) + vec3( 0.020, 0.014, 0.011 )
        );
        colorRgb = mix( colorRgb, lifted, liftT );
      }
    }
  }

  // 2. Discrete Melanocytic Nevi [Y-bin row, up to 15 candidate moles per 3.5 cm band]
  if ( moleCount > 0.5 ) {
    for ( int k = 0; k < 15; k++ ) {
      if ( float( k ) >= moleCount ) break;
      float mx = 1.0 + float( k ) * 4.0;
      vec4 m0 = hbSkinMarkTexel( mx, binF );
      vec3 d = restP - m0.xyz;
      if ( dot( d, d ) >= m0.w ) continue;

      vec4 m1 = hbSkinMarkTexel( mx + 1.0, binF );
      vec4 m2 = hbSkinMarkTexel( mx + 2.0, binF );
      vec4 m3 = hbSkinMarkTexel( mx + 3.0, binF );

      float u = dot( d, m1.xyz );
      float v = dot( d, m2.xyz );
      vec3 nApprox = normalize( cross( m1.xyz, m2.xyz ) );
      float w = dot( d, nApprox ) * m1.w;
      float rNorm = length( vec3( u, v, w ) );
      if ( rNorm > 1.65 ) continue;

      float rMaj = 1.0 / max( 1e-5, length( m1.xyz ) );
      float rMin = 1.0 / max( 1e-5, length( m2.xyz ) );
      float rMean = 0.5 * ( rMaj + rMin );
      float ph = floor( m3.w );
      float irreg = fract( m3.w );

      float n1 = cgNoise( vec3( restP.x * ( 1.8 / rMean ) + ph * 1.7, restP.y * ( 1.8 / rMean ) + ph * 0.9, restP.z * ( 1.8 / rMean ) ) ) - 0.5;
      float n2 = cgNoise( vec3( restP.x * ( 4.2 / rMean ) + ph * 0.5, restP.y * ( 4.2 / rMean ), restP.z * ( 4.2 / rMean ) + ph * 1.3 ) ) - 0.5;
      float rWarped = rNorm + irreg * ( 0.72 * n1 + 0.28 * n2 );

      float footRatio = pixFoot / max( 1e-5, rMean );
      float aaSoft = max( m3.z, footRatio * 0.95 );
      float areaLin = clamp( 1.0 / max( 1.0, footRatio * 0.82 ), 0.0, 1.0 );
      float outerCov = ( 1.0 - smoothstep( 1.0 - aaSoft, 1.0 + aaSoft * 0.85, rWarped ) ) * ( areaLin * areaLin );
      if ( outerCov <= 0.001 ) continue;

      float coreCov = ( 1.0 - smoothstep( 0.15, 0.78, rWarped ) ) * outerCov;
      float melDepth = m3.x * ( 0.68 * outerCov + 0.42 * coreCov );
      float hemeDepth = m3.y * outerCov;
      colorRgb *= exp( -melDepth * vec3( 0.70, 1.02, 1.40 ) - hemeDepth * vec3( 0.12, 0.68, 0.62 ) );

      if ( m2.w > 1e-6 ) {
        float domeR = clamp( rNorm * ( 1.0 + 0.25 * irreg * n1 ), 0.0, 1.08 );
        float dome = pow( max( 0.0, 1.0 - pow( domeR / 1.08, 2.0 ) ), 1.65 );
        float domeAA = 1.0 - smoothstep( 0.32, 0.85, footRatio );
        heightM += m2.w * dome * domeAA;
        float raisedW = clamp( m2.w / 0.00035, 0.0, 1.0 ) * outerCov;
        roughAdd += 0.03 * outerCov - 0.04 * raisedW;
        oilKeep *= 1.0 - 0.28 * outerCov;
        poreKeep *= 1.0 - 0.68 * raisedW;
      } else {
        roughAdd += 0.025 * outerCov;
        oilKeep *= 1.0 - 0.22 * outerCov;
      }
    }
  }

  return vec4( heightM, clamp( roughAdd, -0.12, 0.22 ), clamp( oilKeep, 0.15, 1.0 ), clamp( transBoost, 0.0, 0.65 ) );
}
`;
