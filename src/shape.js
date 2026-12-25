// Mesh of a decoded body: average + 39 shapes, straight from model/<sex>.bin. Metres, +y up, +z front, standing, soles near y = 0.

import {
  BELLY_BUTTON_TYPES,
  OMPHALION_VERTEX,
  bellyButtonFrame,
  bellyButtonOcclusion,
  decodeBellyButton,
  sculptBellyButton,
} from './bellyButton.js';

export {
  BELLY_BUTTON_TYPES,
  OMPHALION_VERTEX,
  bellyButtonFrame,
  bellyButtonOcclusion,
  decodeBellyButton,
  sculptBellyButton,
};

export function parseBody(model, buffer) {
  const n = model.vertices * 3, k = buffer.byteLength - n * 4, shapes = k / (4 + n * 2);
  if (!Number.isInteger(shapes)) throw new RangeError('Body file does not match model.json');
  return { base: new Float32Array(buffer, 0, n), scale: new Float32Array(buffer, n * 4, shapes), shapes: new Int16Array(buffer, n * 4 + shapes * 4, n * shapes), count: shapes };
}

export function parseFaces(model, buffer) {
  return model.indexBytes === 2 ? new Uint16Array(buffer) : new Uint32Array(buffer);
}

const GNM_VERTICES = 32520;
// Rear midline chain on the GNM skin mesh from perineum edge up through the buttocks to upper sacrum.
const GLUTE_MIDLINE = [19313, 19312, 3382, 3380, 3378, 3376, 3374, 3372, 3370, 3368, 3366, 3364];
const _midX = new Float32Array(GLUTE_MIDLINE.length);
const _midY = new Float32Array(GLUTE_MIDLINE.length);
// Front sternum midline chain from below xiphoid up to upper manubrium.
const STERNUM_MIDLINE = [3418, 3420, 3422, 3424, 3426, 2606, 2607, 3428, 3429, 3432, 3434, 3436, 3438, 3440, 3442, 3444, 3446, 3448, 2242, 2243, 2443, 2445];
const _stX = new Float32Array(STERNUM_MIDLINE.length);
const _stY = new Float32Array(STERNUM_MIDLINE.length);
const _stZ = new Float32Array(STERNUM_MIDLINE.length);
const _stRecess = new Float32Array(STERNUM_MIDLINE.length);

function smoothstep(a, b, x) {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
}

function interpTable(xs, ys, y) {
  const n = xs.length;
  if (y <= xs[0]) return ys[0];
  if (y >= xs[n - 1]) return ys[n - 1];
  for (let i = 1; i < n; i++) {
    if (y <= xs[i]) {
      const dy = xs[i] - xs[i - 1];
      return dy > 1e-9 ? ys[i - 1] + ((ys[i] - ys[i - 1]) * (y - xs[i - 1])) / dy : ys[i];
    }
  }
  return ys[n - 1];
}

function interpMidX(y) {
  return interpTable(_midY, _midX, y);
}

function glutealFrame(positions) {
  for (let i = 0; i < GLUTE_MIDLINE.length; i++) {
    const v = GLUTE_MIDLINE[i] * 3;
    _midX[i] = positions[v];
    _midY[i] = positions[v + 1];
  }
  const yBot = positions[19312 * 3 + 1]; // bottom of intergluteal cleft (infragluteal midline)
  const yTop = positions[3368 * 3 + 1]; // sacral triangle apex
  const ySpan = Math.max(0.08, yTop - yBot);

  const zCrotch = positions[19317 * 3 + 2];
  const zLumbar = positions[3356 * 3 + 2];
  const zCheek = Math.min(
    positions[3550 * 3 + 2], positions[3547 * 3 + 2], positions[3544 * 3 + 2],
    positions[13164 * 3 + 2], positions[13160 * 3 + 2], positions[13156 * 3 + 2],
  );
  const zMidPeak = Math.min(positions[3380 * 3 + 2], positions[3378 * 3 + 2], positions[3376 * 3 + 2]);

  const pelvisDepth = Math.max(0.08, zCrotch - zCheek);
  const shelf = Math.max(0.03, zLumbar - zCheek);
  const col1X = 0.5 * (Math.abs(positions[3377 * 3] - positions[3376 * 3]) + Math.abs(positions[13028 * 3] - positions[3376 * 3]));
  const existing = Math.max(0, zMidPeak - zCheek);
  const targetDepth = 0.024 * ySpan + 0.07 * pelvisDepth + 0.175 * shelf;

  // Dimensionless gluteal fullness in [0, 1]: controls upper-sacral cleft reach and medial cheek proximity
  const full = smoothstep(0.84, 1.36, pelvisDepth / ySpan);
  const shelfT = smoothstep(0.35, 0.58, shelf / ySpan);
  const upperFull = 0.65 * full + 0.35 * shelfT;

  return { yBot, yTop, ySpan, zCrotch, zCheek, pelvisDepth, col1X, existing, targetDepth, upperFull };
}

/**
 * Restore the anatomical intergluteal cleft (groove between the left and right gluteus maximus)
 * flattened by GNM's clothed training scans. Operates in place in standing or rest space (+y up, +z front),
 * scales with pelvic depth and gluteal projection, stays safely posterior to the sacrum, preserves total
 * volume within ~0.05 %, guarantees strictly monotonic lateral mapping (no triangle inversion), and is idempotent.
 */
export function sculptGlutealCleft(positions) {
  if (positions.length !== GNM_VERTICES * 3) return positions;
  const f = glutealFrame(positions);
  if (f.existing >= f.targetDepth * 0.85) return positions;
  const { yBot, yTop, ySpan, zCrotch, pelvisDepth, col1X, existing, targetDepth, upperFull } = f;
  const addDepth = Math.min(0.26 * pelvisDepth, Math.max(0.075 * ySpan, targetDepth - existing * 0.65));

  const sxZ = Math.max(0.095 * ySpan, 1.05 * col1X);
  const sxX = Math.max(0.155 * ySpan, 1.75 * col1X);
  const pull = Math.min(0.67, 0.48 + 0.19 * upperFull);
  const uShoulder = 0.38 + 0.18 * upperFull;
  const uFadeEnd = 1.08 + 0.18 * upperFull;
  const invFade = 1 / (uFadeEnd - uShoulder);

  const yLo = yBot - 0.14 * ySpan;
  const yHi = yTop + 0.35 * ySpan;
  const zCut = zCrotch - 0.32 * pelvisDepth;
  const zRearFade = 0.27 * ySpan;

  for (let i = 0; i < positions.length; i += 3) {
    const y = positions[i + 1];
    if (y <= yLo || y >= yHi) continue;
    const z = positions[i + 2];
    if (z >= zCut) continue;

    const xm = interpMidX(y);
    const dx = positions[i] - xm;
    const adx = Math.abs(dx);
    if (adx > 5.5 * col1X) continue;

    const wRear = smoothstep(zCut, zCut - zRearFade, z);
    const u = (y - yBot) / ySpan;
    const wBot = smoothstep(-0.05, 0.22, u);
    const tTop = Math.min(1, Math.max(0, (u - uShoulder) * invFade));
    const sTop = tTop * tTop * tTop * (10 + tTop * (-15 + 6 * tTop));
    const wTop = (1 - sTop) ** 1.18;
    const wy = wBot * wTop * wRear;

    const widthU = 1 + 0.38 * smoothstep(0.52 + 0.1 * upperFull, 1.1 + 0.1 * upperFull, u);
    const tz = adx / (sxZ * widthU);
    let dz = addDepth * wy * Math.exp(-1.22 * tz * tz);

    const wyCheek = smoothstep(0.04, 0.26, u) * (1 - smoothstep(0.55 + 0.12 * upperFull, 0.88 + 0.1 * upperFull, u)) * wRear;
    const tc = (adx - 2.4 * col1X) / (1.2 * col1X);
    dz -= 0.12 * addDepth * wyCheek * Math.exp(-0.5 * tc * tc);

    const wyX = smoothstep(-0.02, 0.2, u) * (1 - smoothstep(0.4 + 0.18 * upperFull, 0.92 + 0.16 * upperFull, u)) * wRear;
    const tx = adx / sxX;
    positions[i] = xm + dx * (1 - pull * wyX * Math.exp(-tx * tx));
    positions[i + 2] = z + dz;
  }
  return positions;
}

/**
 * Per-vertex crevice ambient occlusion in [0, 1] inside the sculpted intergluteal cleft.
 * Prevents smooth-averaged midline normals from catching direct rear/hemisphere light inside the groove.
 */
export function glutealCleftOcclusion(positions, out = new Float32Array(positions.length / 3)) {
  out.fill(0);
  if (positions.length !== GNM_VERTICES * 3) return out;
  const { yBot, yTop, ySpan, zCrotch, pelvisDepth, existing, upperFull } = glutealFrame(positions);
  if (existing < 0.008) return out;

  // Use sculpted col1 spacing directly (already narrowed by medial pull) for crisp wall occlusion
  const col1Now = Math.max(0.006, 0.5 * (Math.abs(positions[3377 * 3] - positions[3376 * 3]) + Math.abs(positions[13028 * 3] - positions[3376 * 3])));
  const depthFac = Math.min(1.15, Math.max(0.5, existing / (0.19 * ySpan)));
  const uShoulder = 0.38 + 0.18 * upperFull;
  const uFadeEnd = 1.08 + 0.18 * upperFull;
  const invFade = 1 / (uFadeEnd - uShoulder);
  const yLo = yBot - 0.14 * ySpan;
  const yHi = yTop + 0.35 * ySpan;
  const zCut = zCrotch - 0.32 * pelvisDepth;
  const zRearFade = 0.27 * ySpan;

  for (let v = 0; v < out.length; v++) {
    const i = v * 3, y = positions[i + 1];
    if (y <= yLo || y >= yHi) continue;
    const z = positions[i + 2];
    if (z >= zCut) continue;

    const adx = Math.abs(positions[i] - interpMidX(y));
    if (adx > 4.5 * col1Now) continue;

    const wRear = smoothstep(zCut, zCut - zRearFade, z);
    const u = (y - yBot) / ySpan;
    const wBot = smoothstep(-0.05, 0.22, u);
    const tTop = Math.min(1, Math.max(0, (u - uShoulder) * invFade));
    const sTop = tTop * tTop * tTop * (10 + tTop * (-15 + 6 * tTop));
    const wy = wBot * ((1 - sTop) ** 1.18) * wRear;

    const widthU = 1 + 0.45 * smoothstep(0.52 + 0.1 * upperFull, 1.1 + 0.1 * upperFull, u);
    const tAo = adx / (1.0 * col1Now * widthU);
    out[v] = Math.min(1, wy * Math.exp(-1.55 * tAo * tAo) * depthFac);
  }
  return out;
}

function breastFrame(positions) {
  for (let i = 0; i < STERNUM_MIDLINE.length; i++) {
    const v = STERNUM_MIDLINE[i] * 3;
    _stX[i] = positions[v];
    _stY[i] = positions[v + 1];
    _stZ[i] = positions[v + 2];
  }
  const yLo = positions[3422 * 3 + 1]; // lower chest wall below breasts
  const yHi = positions[2242 * 3 + 1]; // upper sternum above cleavage
  const ySpan = Math.max(0.08, yHi - yLo);
  const zLo = positions[3422 * 3 + 2];
  const zHi = positions[2242 * 3 + 2];

  const zRib = 0.5 * (positions[2651 * 3 + 2] + positions[12332 * 3 + 2]);
  const yRib = 0.5 * (positions[2651 * 3 + 1] + positions[12332 * 3 + 1]);
  const yCreaseRow = 0.5 * (positions[2644 * 3 + 1] + positions[12325 * 3 + 1]);
  const yFoldTop = 0.5 * (positions[2645 * 3 + 1] + positions[12326 * 3 + 1]);

  // Locate actual left (+x) and right (-x) breast peaks so sculpting tracks busty, heavy, and ptotic builds
  let lx = 0.07, ly = yLo + 0.5 * ySpan, lz = -Infinity;
  let rx = -0.07, ry = ly, rz = -Infinity;
  const yMinAp = yLo - 0.3 * ySpan, zMinAp = zHi - 0.02;
  for (let i = 0; i < positions.length; i += 3) {
    const y = positions[i + 1];
    if (y <= yMinAp || y >= yHi) continue;
    const z = positions[i + 2];
    if (z <= zMinAp) continue;
    const x = positions[i], ax = Math.abs(x);
    if (ax <= 0.04 || ax >= 0.19) continue;
    if (x > 0 && z > lz) { lx = x; ly = y; lz = z; }
    else if (x < 0 && z > rz) { rx = x; ry = y; rz = z; }
  }
  if (!Number.isFinite(lz) || !Number.isFinite(rz)) return null;

  const zApex = 0.5 * (lz + rz);
  const yApex = 0.5 * (ly + ry);
  const xApex = Math.max(0.055, 0.5 * (Math.abs(lx - interpTable(_stY, _stX, ly)) + Math.abs(rx - interpTable(_stY, _stX, ry))));

  // Natural sternal bony arch above the (yLo -> yHi) chord: ~13 mm on lean builds, ~4 mm on fuller ribcages
  const padT = smoothstep(0.08, 0.25, (zLo - zHi) / ySpan);
  const arch = ySpan * (0.095 - 0.068 * padT);

  let peakExcess = 0;
  for (let i = 0; i < STERNUM_MIDLINE.length; i++) {
    const yi = _stY[i];
    if (yi < yLo || yi > yHi) { _stRecess[i] = 0; continue; }
    const u = Math.min(1, Math.max(0, (yi - yLo) / ySpan));
    const zWall = zLo + u * (zHi - zLo) + arch * (Math.sin(Math.PI * u) ** 1.35);
    const ex = Math.max(0, _stZ[i] - zWall);
    _stRecess[i] = ex;
    if (ex > peakExcess) peakExcess = ex;
  }

  const tAp = Math.min(1, Math.max(0, (yApex - yLo) / ySpan));
  const zWallAp = zLo + tAp * (zHi - zLo) + arch * (Math.sin(Math.PI * tAp) ** 1.35);
  const breastProj = Math.max(0, zApex - zWallAp);
  const hasBust = smoothstep(0.008, 0.022, breastProj);
  const zMidAtAp = interpTable(_stY, _stZ, yApex);
  const curCleft = Math.max(0, zApex - zMidAtAp);

  const bustFull = smoothstep(0.02, 0.075, breastProj);
  const wCleft = (0.43 - 0.07 * bustFull) * xApex;
  const foldGap = Math.max(0, yFoldTop - yRib);
  const needsImf = smoothstep(0.002, 0.012, foldGap);
  const yImfCenter = yRib + 0.55 * needsImf * (yCreaseRow - yRib);
  const imfArcRise = Math.max(0.009, yLo - yImfCenter + 0.006);
  const sigY = Math.max(0.008, 0.062 * ySpan);

  return {
    yLo, yHi, ySpan, zLo, zHi, zRib, yRib, zApex, yApex, xApex,
    peakExcess, breastProj, hasBust, curCleft, wCleft, needsImf, yImfCenter, imfArcRise, sigY,
  };
}

/**
 * Restore the female intermammary cleft (between the breasts over the sternum) and inframammary fold
 * (under each breast) flattened by GNM's sports-bra training scans. Operates in place in standing or
 * rest space (+y up, +z front), leaves men and flat chests untouched, stays safely anterior to the
 * sternum bone on lean builds, preserves total volume within ~0.1 %, and is strictly idempotent.
 */
/**
 * Add calibrated localized subcutaneous adipose pads (100-300 cc per depot) to the key soft-tissue jiggle regions
 * (breasts, glutes, upper thighs/hips, and lower abdomen) in rest space (+y up, +z front) before cleft sculpting.
 * Opt-in via `person.fatPads` ({ breastCc, gluteCc, thighCc, bellyCc }) so standard population/NHANES bodies stay untouched.
 */
export function sculptSoftFatPads(positions, person = {}) {
  const pads = person?.fatPads;
  if (!pads || positions.length !== GNM_VERTICES * 3) return positions;
  const isFemale = (person.sex ?? 'female') === 'female';
  const breastCc = isFemale ? (pads.breastCc ?? 0) : 0;
  const gluteCc = pads.gluteCc ?? 0;
  const thighCc = pads.thighCc ?? 0;
  const bellyCc = pads.bellyCc ?? 0;
  if (breastCc <= 0 && gluteCc <= 0 && thighCc <= 0 && bellyCc <= 0) return positions;

  // 1. Mammary adipose pad (breastCc per breast): teardrop anterior + lower-pole fullness, recessed at sternum midline
  if (breastCc > 0) {
    const bf = breastFrame(positions);
    if (bf) {
      const { yLo, yHi, ySpan, zHi, xApex, yApex } = bf;
      // Calibrated so breastCc = 260 yields ~260 cc per breast (~520 cc pair)
      const amp = 0.0244 * (breastCc / 260);
      const yCenter = yApex - 0.08 * ySpan;
      const sigYUp = 0.44 * ySpan, sigYDn = 0.33 * ySpan;
      const sigX = 0.64 * xApex;
      const zCut = zHi - 0.038;
      for (let i = 0; i < positions.length; i += 3) {
        const y = positions[i + 1];
        if (y <= yLo - 0.32 * ySpan || y >= yHi + 0.10 * ySpan) continue;
        const z = positions[i + 2];
        if (z <= zCut) continue;
        const xm = interpTable(_stY, _stX, y);
        const dx = positions[i] - xm, adx = Math.abs(dx);
        if (adx <= 0.08 * xApex || adx >= 2.15 * xApex) continue;

        const wFront = smoothstep(zCut, zCut + 0.042, z);
        const wMedial = smoothstep(0.10 * xApex, 0.46 * xApex, adx);
        const tx = (adx - 0.98 * xApex) / sigX;
        const dy = y - yCenter;
        const ty = dy >= 0 ? dy / sigYUp : dy / sigYDn;
        const tear = 1 + 0.18 * Math.max(-1, Math.min(1, -dy / (0.30 * ySpan)));
        const w = wFront * wMedial * tear * Math.exp(-0.5 * (tx * tx + ty * ty));
        if (w < 1e-4) continue;
        const d = amp * w;
        positions[i] += Math.sign(dx) * 0.24 * d;
        positions[i + 1] -= 0.15 * d;
        positions[i + 2] += d;
      }
    }
  }

  // 2. Gluteal subcutaneous fat pad (gluteCc per buttock): posterior + lower-pole gluteus maximus cushion, preserving midline cleft
  const gf = glutealFrame(positions);
  if (gluteCc > 0 && gf) {
    const { yBot, yTop, ySpan, zCrotch, pelvisDepth } = gf;
    // Calibrated so gluteCc = 285 yields ~285 cc per buttock (~570 cc pair)
    const amp = 0.0200 * (gluteCc / 285);
    const yCenter = yBot + 0.40 * ySpan;
    const sigYUp = 0.46 * ySpan, sigYDn = 0.30 * ySpan;
    const zCut = zCrotch - 0.18 * pelvisDepth;
    for (let i = 0; i < positions.length; i += 3) {
      const y = positions[i + 1];
      if (y <= yBot - 0.22 * ySpan || y >= yTop + 0.28 * ySpan) continue;
      const z = positions[i + 2];
      if (z >= zCut) continue;
      const xm = interpMidX(y);
      const dx = positions[i] - xm, adx = Math.abs(dx);
      if (adx <= 0.008 || adx >= 0.185) continue;

      const wRear = smoothstep(zCut, zCut - 0.34 * pelvisDepth, z);
      const wCleftKeep = smoothstep(0.010, 0.048, adx);
      const tx = (adx - 0.074) / 0.048;
      const dy = y - yCenter;
      const ty = dy >= 0 ? dy / sigYUp : dy / sigYDn;
      const shelf = 1 + 0.16 * Math.max(-1, Math.min(1, -dy / (0.28 * ySpan)));
      const w = wRear * wCleftKeep * shelf * Math.exp(-0.5 * (tx * tx + ty * ty));
      if (w < 1e-4) continue;
      const d = amp * w;
      positions[i] += Math.sign(dx) * 0.26 * d;
      positions[i + 1] -= 0.10 * d;
      positions[i + 2] -= d;
    }
  }

  // 3. Focused upper-thigh & hip subcutaneous fat pads (thighCc per leg): concentrated in soft medial & posterolateral upper thigh
  if (thighCc > 0 && gf) {
    const crotchY = positions[19317 * 3 + 1];
    const yHi = crotchY + 0.055, yLo = crotchY - 0.225;
    const ySpanT = yHi - yLo;
    // Calibrated so thighCc = 240 yields ~240 cc per thigh (~480 cc pair) concentrated in soft upper-thigh cushions
    const amp = 0.00298 * (thighCc / 240);
    for (let i = 0; i < positions.length; i += 3) {
      const y = positions[i + 1];
      if (y <= yLo || y >= yHi) continue;
      const x = positions[i], ax = Math.abs(x);
      if (ax < 0.015 || ax > 0.24) continue;
      const u = (yHi - y) / ySpanT;
      const axisX = Math.sign(x) * (0.092 + 0.028 * u);
      const axisZ = -0.004 - 0.006 * u;
      const rx = x - axisX, rz = positions[i + 2] - axisZ;
      const r = Math.hypot(rx, rz);
      if (r < 0.015 || r > 0.135) continue;
      const nx = rx / r, nz = rz / r;
      const inward = -Math.sign(x) * nx; // +1 medial inner thigh, -1 lateral outer hip/thigh
      // Concentrate pad on soft medial inner thigh + posterior/posterolateral upper thigh (minimal over anterior quad tendon)
      const dirBias = 1.05 + 0.45 * Math.max(0, -nz) + 0.30 * Math.max(0, inward) - 0.50 * Math.max(0, nz);
      const wy = Math.sin(Math.PI * Math.min(1, Math.max(0, u))) ** 1.35;
      const wPerineum = y > crotchY - 0.025 ? smoothstep(0.018, 0.048, ax) : 1.0;
      const d = amp * wy * Math.max(0, dirBias) * wPerineum;
      positions[i] += nx * d;
      positions[i + 2] += nz * d;
    }
  }

  // 4. Lower-abdomen / periumbilical subcutaneous fat pad (bellyCc total)
  if (bellyCc > 0 && gf) {
    const crotchY = positions[19317 * 3 + 1];
    const yLoB = crotchY + 0.055, yHiB = crotchY + 0.295;
    const yMidB = crotchY + 0.160;
    // Calibrated so bellyCc = 165 yields ~165 cc focused lower-belly cushion (~9.6 mm peak thickness)
    const amp = 0.0096 * (bellyCc / 165);
    for (let i = 0; i < positions.length; i += 3) {
      const y = positions[i + 1];
      if (y <= yLoB || y >= yHiB) continue;
      const z = positions[i + 2];
      if (z <= 0.035) continue;
      const x = positions[i], ax = Math.abs(x);
      if (ax >= 0.125) continue;
      const wFront = smoothstep(0.035, 0.085, z);
      const tx = ax / 0.056;
      const ty = (y - yMidB) / 0.050;
      const w = wFront * Math.exp(-0.5 * (tx * tx + ty * ty));
      if (w < 1e-4) continue;
      positions[i + 2] += amp * w;
      positions[i] += Math.sign(x) * 0.14 * amp * w;
    }
  }

  return sculptGlutealCleft(positions);
}

export function sculptBreastCleft(positions, { sex = 'female' } = {}) {
  if (sex !== 'female' || positions.length !== GNM_VERTICES * 3) return positions;
  const f = breastFrame(positions);
  if (!f || f.hasBust < 0.01 || f.peakExcess < 0.0025) return positions;
  if (f.curCleft >= 0.7 * f.breastProj) return positions;

  const { yLo, yHi, ySpan, zLo, zHi, zRib, yRib, zApex, yApex, xApex, peakExcess, breastProj, hasBust, wCleft, needsImf, yImfCenter, imfArcRise, sigY } = f;

  // Remove ~85 % of the sports-bra sternal bridge, capped conservatively on lean builds for sternum bone clearance
  const removeFrac = 0.85 * hasBust;
  const leanCap = 0.0055 + 0.085 * smoothstep(0.122, 0.165, zLo);
  const capScale = Math.min(1, leanCap / Math.max(1e-6, removeFrac * peakExcess));
  const scale = removeFrac * capScale;
  let peakRecess = 0;
  for (let i = 0; i < STERNUM_MIDLINE.length; i++) {
    _stRecess[i] *= scale;
    if (_stRecess[i] > peakRecess) peakRecess = _stRecess[i];
  }
  if (peakRecess < 0.002) return positions;

  const pullSt = 0.24 * smoothstep(0.024, 0.075, breastProj);
  const imfDepth = needsImf > 0.02
    ? Math.min(hasBust * needsImf * (0.0038 + 0.17 * Math.min(0.05, Math.max(0, zApex - zRib))), 0.004 + 0.0085 * smoothstep(0.122, 0.165, zLo))
    : 0;

  const uApex = (yApex - yLo) / ySpan;
  const zCut = zHi - 0.045;
  const yMin = Math.min(yLo, yRib) - 0.28 * ySpan;
  const yMax = yHi + 0.15 * ySpan;
  const xMax = 2.2 * xApex;

  for (let i = 0; i < positions.length; i += 3) {
    const y = positions[i + 1];
    if (y <= yMin || y >= yMax) continue;
    const z = positions[i + 2];
    if (z <= zCut) continue;

    const xm = interpTable(_stY, _stX, y);
    const dx = positions[i] - xm;
    const adx = Math.abs(dx);
    if (adx >= xMax) continue;

    const wFront = smoothstep(zCut, zCut + 0.04, z);
    const recY = interpTable(_stY, _stRecess, y);
    let dz = 0, dy = 0, dxNew = dx;

    if (recY > 1e-5) {
      const uSt = (y - yLo) / ySpan;
      const wU = wCleft * (0.88 + 0.26 * smoothstep(uApex, 0.92, uSt));
      const ts = adx / wU;
      dz -= recY * Math.exp(-1.12 * (ts ** 2.2)) * wFront;

      const tm = (adx - 0.9 * xApex) / (0.36 * xApex);
      dz += 0.14 * recY * Math.exp(-0.5 * tm * tm) * wFront;

      if (pullSt > 0.01) {
        const tx = adx / (0.62 * xApex);
        const wyPx = Math.min(1, recY / Math.max(0.008, peakRecess)) * wFront;
        dxNew = dx * (1 - pullSt * wyPx * Math.exp(-tx * tx));
      }
    }

    if (imfDepth > 1e-4) {
      const wxImf = smoothstep(0.16 * xApex, 0.42 * xApex, adx) * (1 - smoothstep(1.3 * xApex, 1.72 * xApex, adx));
      if (wxImf > 1e-4) {
        const rx = (adx - 0.95 * xApex) / (0.68 * xApex);
        const yArc = yImfCenter + imfArcRise * rx * rx;
        const dyImf = (y - yArc) / sigY;
        const wImf = wxImf * Math.exp(-0.5 * dyImf * dyImf) * wFront;
        dz -= imfDepth * wImf;
        dy += 0.22 * imfDepth * wImf;

        const dyPole = (y - (yArc + 1.65 * sigY)) / (1.3 * sigY);
        const wPole = wxImf * Math.exp(-0.5 * dyPole * dyPole) * wFront;
        dz += 0.34 * imfDepth * wPole;
        dy -= 0.12 * imfDepth * wPole;
      }
    }

    positions[i] = xm + dxNew;
    positions[i + 1] = y + dy;
    positions[i + 2] = z + dz;
  }
  return positions;
}

/**
 * Per-vertex crevice ambient occlusion in [0, 1] inside the female intermammary sulcus and inframammary fold.
 */
export function breastCleftOcclusion(positions, { sex = 'female' } = {}, out = new Float32Array(positions.length / 3)) {
  out.fill(0);
  if (sex !== 'female' || positions.length !== GNM_VERTICES * 3) return out;
  const f = breastFrame(positions);
  if (!f || f.hasBust < 0.01) return out;

  const { yLo, yHi, ySpan, zHi, zRib, yRib, zApex, yApex, xApex, hasBust, curCleft, wCleft, needsImf, yImfCenter, imfArcRise, sigY } = f;
  const cleftAoStr = smoothstep(0.012, 0.055, curCleft);
  const imfAoStr = hasBust * smoothstep(0.016, 0.055, zApex - zRib);
  if (cleftAoStr < 0.01 && imfAoStr < 0.01) return out;

  const uApex = (yApex - yLo) / ySpan;
  const zCut = zHi - 0.045;
  const yMin = Math.min(yLo, yRib) - 0.28 * ySpan;
  const yMax = yHi + 0.15 * ySpan;
  const xMax = 1.8 * xApex;

  for (let v = 0; v < out.length; v++) {
    const i = v * 3, y = positions[i + 1];
    if (y <= yMin || y >= yMax) continue;
    const z = positions[i + 2];
    if (z <= zCut) continue;

    const adx = Math.abs(positions[i] - interpTable(_stY, _stX, y));
    if (adx >= xMax) continue;

    const wFront = smoothstep(zCut, zCut + 0.04, z);
    let ao = 0;

    if (cleftAoStr > 0.01 && y > yLo && y < yHi) {
      const uSt = (y - yLo) / ySpan;
      const wySt = smoothstep(0.02, 0.24, uSt) * (1 - smoothstep(uApex + 0.12, 0.94, uSt));
      if (wySt > 1e-4) {
        const wU = wCleft * (0.88 + 0.26 * smoothstep(uApex, 0.92, uSt));
        const tAo = adx / (0.72 * wU);
        ao = 0.78 * cleftAoStr * wySt * Math.exp(-1.4 * tAo * tAo) * wFront;
      }
    }

    if (imfAoStr > 0.01) {
      const wxImf = smoothstep(0.16 * xApex, 0.42 * xApex, adx) * (1 - smoothstep(1.3 * xApex, 1.72 * xApex, adx));
      if (wxImf > 1e-4) {
        const rx = (adx - 0.95 * xApex) / (0.68 * xApex);
        const yArc = yImfCenter + imfArcRise * rx * rx;
        const dyImf = (y - yArc) / sigY;
        const zPocket = needsImf < 0.5 ? smoothstep(zRib + 0.055, zRib + 0.012, z) : 1;
        const aoImf = 0.72 * imfAoStr * wxImf * Math.exp(-0.75 * dyImf * dyImf) * wFront * zPocket;
        if (aoImf > ao) ao = aoImf;
      }
    }

    out[v] = Math.min(1, ao);
  }
  return out;
}

/** Vertex positions, written into `out` when given. */
export function shapeVertices(body, coefficients, out = new Float32Array(body.base.length)) {
  if (coefficients.length !== body.count) throw new RangeError(`Expected ${body.count} coefficients`);
  out.set(body.base);
  const n = out.length;
  for (let k = 0; k < body.count; k++) {
    const w = coefficients[k] * body.scale[k];
    if (!w) continue;
    const s = body.shapes.subarray(k * n, (k + 1) * n);
    for (let i = 0; i < n; i++) out[i] += w * s[i];
  }
  return sculptGlutealCleft(out);
}

/**
 * Mesh of a decoded person: soles at y = 0 and exactly as tall as the DNA says. The last correction is a uniform scale of well
 * under 1 %, mostly for uneven legs. `scale` and `floor` place joints the same way: (p - [0, floor, 0]) * scale.
 */
export function buildBody(body, person, out) {
  const positions = shapeVertices(body, person.shape, out);
  let floor = Infinity, top = -Infinity;
  for (let i = 1; i < positions.length; i += 3) { const y = positions[i]; if (y < floor) floor = y; if (y > top) top = y; }
  const scale = person.height / (top - floor);
  for (let i = 0; i < positions.length; i += 3) { positions[i] *= scale; positions[i + 1] = (positions[i + 1] - floor) * scale; positions[i + 2] *= scale; }
  sculptBellyButton(positions, person);
  return { positions, scale, floor };
}

/** Joint centres of the same body, [x, y, z] per joint of model.joints. Left-right differences are ignored. */
export function shapeJoints(model, sex, coefficients) {
  const { joints, jointShapes } = model.sexes[sex];
  return joints.map((p, j) => p.map((x, c) => jointShapes.reduce((t, s, k) => t + coefficients[k] * s[j][c], x)));
}

/** Litres inside the skin. */
export function volume(positions, faces) {
  let v = 0;
  for (let i = 0; i < faces.length; i += 3) {
    const [a, b, c] = [faces[i] * 3, faces[i + 1] * 3, faces[i + 2] * 3], p = positions;
    v += p[a] * (p[b + 1] * p[c + 2] - p[b + 2] * p[c + 1]) + p[a + 1] * (p[b + 2] * p[c] - p[b] * p[c + 2]) + p[a + 2] * (p[b] * p[c + 1] - p[b + 1] * p[c]);
  }
  return (v / 6) * 1000;
}
