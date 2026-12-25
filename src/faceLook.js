// Realistic facial anatomy, physiological skin shading (SSS + roughness zones + dual-lobe specular
// + 3D pores/creases), multi-layer eyes (concave fibrous iris, veined/corner-yellowed sclera,
// separate convex cornea, wet meniscus, caruncle, upper-lid contact shadow), individual directional
// 3D eyebrows, and clumped 3D eyelashes for adult human-body characters.

import * as THREE from 'three';
import { BONE } from './vendor/bases.js';
import { NOISE_GLSL, skinned } from './vendor/meshUtils.js';
import { clamp, computeNormals, noise3, rng, smoothstep } from './vendor/geometry.js';
import { HAIR_STYLES } from './vendor/hair.js';
import { calmHair } from './vendor/hairline.js';
import { partLineAt, realisticHairlineField } from './hairLook.js';
import { HAND_SKIN_GLSL } from './handLook.js';
import { BELLY_BUTTON_SKIN_GLSL } from './bellyButton.js';
import { DAMAGE_SKIN_GLSL, getEmptyDamageTexture } from './damage.js';
import { SKIN_MARK_GLSL, emptySkinMarksTexture } from './skinMarks.js';

const gauss = (x, s) => Math.exp(-0.5 * (x / s) ** 2);
const mix = (a, b, t) => a + (b - a) * t;

function segDist3(px, py, pz, ax, ay, az, bx, by, bz) {
  const ux = bx - ax, uy = by - ay, uz = bz - az;
  const len2 = ux * ux + uy * uy + uz * uz || 1e-12;
  const t = clamp(((px - ax) * ux + (py - ay) * uy + (pz - az) * uz) / len2, 0, 1);
  const dx = px - (ax + ux * t), dy = py - (ay + uy * t), dz = pz - (az + uz * t);
  return { d: Math.hypot(dx, dy, dz), t };
}

function measureEyeballs(positions, paint, joints, rig) {
  const out = [];
  for (const side of [1, -1]) {
    let ix = 0, iy = 0, iz = 0, inCount = 0;
    const ballPts = [], irisPts = [];
    for (let v = 0; v < positions.length / 3; v++) {
      const c = paint[v * 3 + 2];
      if (c > 0 && Math.sign(positions[v * 3]) === side) {
        const p = [positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2]];
        ballPts.push(p);
        if (c === 2) {
          ix += p[0]; iy += p[1]; iz += p[2]; inCount++;
          irisPts.push(p);
        }
      }
    }
    if (inCount > 0 && ballPts.length > 10) {
      let xLo = 9, xHi = -9, yLo = 9, yHi = -9, zHi = -9;
      for (const p of ballPts) {
        if (p[0] < xLo) xLo = p[0];
        if (p[0] > xHi) xHi = p[0];
        if (p[1] < yLo) yLo = p[1];
        if (p[1] > yHi) yHi = p[1];
        if (p[2] > zHi) zHi = p[2];
      }
      const r = 0.25 * ((xHi - xLo) + (yHi - yLo));
      let ixLo = 9, ixHi = -9;
      for (const p of irisPts) {
        if (p[0] < ixLo) ixLo = p[0];
        if (p[0] > ixHi) ixHi = p[0];
      }
      const irisR = Math.max(0.0053, 0.5 * (ixHi - ixLo) * 1.07);
      const cx = 0.5 * (xLo + xHi);
      const cy = 0.5 * (yLo + yHi);
      // Sclera cap front sits at zHi; true eyeball sphere center is r behind the sclera apex
      const czSphere = zHi - r * 0.985;
      out.push({
        side,
        center: [ix / inCount, iy / inCount, iz / inCount],
        sphereCenter: [cx, cy, czSphere],
        radius: r,
        irisR,
        frontZ: zHi,
      });
    } else {
      const name = side > 0 ? 'left_eye' : 'right_eye';
      const j = joints[rig.joints.indexOf(name)];
      out.push({
        side,
        center: [j[0], j[1], j[2] + 0.0125],
        sphereCenter: [j[0], j[1], j[2]],
        radius: 0.0144,
        irisR: 0.0056,
        frontZ: j[2] + 0.0144,
      });
    }
  }
  return out;
}

function maxZ(tris, x, y) {
  let z = -9;
  for (let i = 0; i < tris.length; i++) {
    const [a, b, c] = tris[i];
    const A = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
    if (Math.abs(A) < 1e-12) continue;
    const u = ((x - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (y - a[1])) / A;
    if (u < -1e-6) continue;
    const v = ((b[0] - a[0]) * (y - a[1]) - (x - a[0]) * (b[1] - a[1])) / A;
    if (v < -1e-6 || u + v > 1 + 1e-6) continue;
    const tz = a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2]);
    if (tz > z) z = tz;
  }
  return z;
}

function smoothCurve(pts, passes = 2) {
  const n = pts.length;
  if (n < 3) return pts;
  for (let p = 0; p < passes; p++) {
    const prev = pts.map((q) => [q[0], q[1], q[2]]);
    for (let i = 1; i < n - 1; i++) {
      pts[i][1] = 0.25 * prev[i - 1][1] + 0.5 * prev[i][1] + 0.25 * prev[i + 1][1];
      pts[i][2] = 0.25 * prev[i - 1][2] + 0.5 * prev[i][2] + 0.25 * prev[i + 1][2];
    }
  }
  return pts;
}

function sampleCurve(pts, u) {
  const f = clamp(u, 0, 1) * (pts.length - 1);
  const i = Math.min(pts.length - 2, Math.floor(f));
  const t = f - i;
  const a = pts[i], b = pts[i + 1];
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

/**
 * Trace exact upper and lower eyelid opening curves ordered from inner corner (u = 0)
 * to outer corner (u = 1) for both eyes, plus fitted eyeball sphere centers and radii.
 */
export function eyeApertures(positions, faces, paint, joints, rig) {
  const balls = measureEyeballs(positions, paint, joints, rig);
  const pt = (v) => [positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2]];
  const result = [];

  for (const ball of balls) {
    const { side, center, sphereCenter, radius, irisR, frontZ } = ball;
    const [cx, cy, cz] = center;
    const skinTris = [], eyeTris = [];
    for (let t = 0; t < faces.length; t += 3) {
      const a = faces[t], b = faces[t + 1], c = faces[t + 2];
      const pa = pt(a), pb = pt(b), pc = pt(c);
      const mx = (pa[0] + pb[0] + pc[0]) / 3;
      const my = (pa[1] + pb[1] + pc[1]) / 3;
      const mz = (pa[2] + pb[2] + pc[2]) / 3;
      if (Math.hypot(mx - cx, my - cy, mz - cz) > 0.033) continue;
      if (paint[a * 3 + 2] > 0) eyeTris.push([pa, pb, pc]);
      else if (paint[a * 3 + 2] === 0 && paint[b * 3 + 2] === 0 && paint[c * 3 + 2] === 0) {
        skinTris.push([pa, pb, pc]);
      }
    }

    const upper = [], lower = [];
    const xStep = 0.0005, yStep = 0.00015;
    for (let ox = -0.018; ox <= 0.018 + 1e-9; ox += xStep) {
      const x = cx + side * ox;
      let yLo = 9, yHi = -9, zLo = 0, zHi = 0;
      for (let oy = -0.014; oy <= 0.014 + 1e-9; oy += yStep) {
        const y = cy + oy;
        const ez = maxZ(eyeTris, x, y);
        if (ez < -1) continue;
        const sz = maxZ(skinTris, x, y);
        if (ez > sz) {
          if (y < yLo) { yLo = y; zLo = ez; }
          if (y > yHi) { yHi = y; zHi = ez; }
        }
      }
      if (yHi > yLo) {
        const upSkinZ = maxZ(skinTris, x, yHi + 0.0006);
        const loSkinZ = maxZ(skinTris, x, yLo - 0.0005);
        upper.push([x, yHi + 0.00015, upSkinZ > zHi ? upSkinZ : zHi]);
        lower.push([x, yLo - 0.0001, loSkinZ > zLo ? loSkinZ : zLo]);
      }
    }

    smoothCurve(upper, 2);
    smoothCurve(lower, 2);
    const width = upper.length > 1 ? Math.abs(upper[upper.length - 1][0] - upper[0][0]) : 0.021;
    const midX = upper.length > 1 ? 0.5 * (upper[0][0] + upper[upper.length - 1][0]) : cx;
    const midY = (upper.length > 2 && lower.length > 2)
      ? 0.5 * (upper[upper.length >> 1][1] + lower[lower.length >> 1][1])
      : cy;
    result.push({
      side,
      center: [cx, cy, cz],
      apertureMid: [midX, midY],
      sphereCenter,
      radius,
      irisR,
      frontZ,
      upper,
      lower,
      width,
    });
  }
  return result;
}

/**
 * Comprehensive anatomical & asymmetrical sculpting on rest-space `positions`:
 *   1. Narrow excessive mid-face/temple width & project central nasal/maxillary wedge in 3D
 *   2. Seat eyes deeper under a sculpted brow ridge + natural upper-lid supratarsal fold, tarsal
 *      rim thickness, subtle lower-lid engagement ("squinch"), and orbicularis lower-lid bulge
 *   3. Crisp lip vermilion border roll, tucked oral corners (commissures), philtrum dimple & ridges
 *   4. Deliberate natural asymmetries & living micro-expression (eye/brow/nostril/mouth corner)
 *   5. Ear helix, scapha, antihelix, concha & tragus relief
 *   6. Neck sternocleidomastoid (SCM) muscle bellies, suprasternal notch & supraclavicular hollow
 */
export function sculptRealisticFace(positions, rig, joints, paint, params = {}) {
  const L = rig.landmarks;
  const pt = (v) => [positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2]];
  const balls = measureEyeballs(positions, paint, joints, rig);
  const eyeL = balls.find((e) => e.side > 0);
  const eyeR = balls.find((e) => e.side < 0);
  const top = pt(L.top), nose = pt(L.nose), mouth = pt(L.mouth), chin = pt(L.chin);
  const earLPt = pt(L.earL), earRPt = pt(L.earR);

  const eyeY = 0.5 * (eyeL.center[1] + eyeR.center[1]);
  const eyeZ = 0.5 * (eyeL.center[2] + eyeR.center[2]);
  const earZ = 0.5 * (earLPt[2] + earRPt[2]);
  const mouthY = mouth[1], mouthZ = mouth[2];
  const noseY = nose[1], noseZ = nose[2];
  const chinY = chin[1], chinZ = chin[2];
  const H = top[1] - chinY;
  const s = H / 0.223;
  const xMid = Number.isFinite(eyeL.center[0] + eyeR.center[0])
    ? 0.5 * (eyeL.center[0] + eyeR.center[0])
    : nose[0];

  const female = (params.sex ?? 'female') === 'female';
  const seed = params.seed ?? 55;
  const asym = seed % 2 === 0 ? -1 : 1; // +1 for WHO seed 55

  // Identify lip vertices & outer lip boundary ring for crisp vermilion border roll
  const lipsSet = new Set(rig.lips);
  let lipMinX = 9, lipMaxX = -9;
  for (const v of rig.lips) {
    if (positions[v * 3] < lipMinX) lipMinX = positions[v * 3];
    if (positions[v * 3] > lipMaxX) lipMaxX = positions[v * 3];
  }
  const mouthMidX = 0.5 * (lipMinX + lipMaxX);
  const mouthHalfW = Math.max(0.019 * s, 0.5 * (lipMaxX - lipMinX));

  const nVerts = positions.length / 3;
  const yNeckLo = chinY - 0.135 * s;
  const yTopHi = top[1] + 0.01 * s;

  for (let v = 0; v < nVerts; v++) {
    const isEye = paint[v * 3 + 2] > 0;
    let x = positions[v * 3];
    let y = positions[v * 3 + 1];
    let z = positions[v * 3 + 2];
    if (y < yNeckLo || y > yTopHi) continue;

    const dx = x - xMid;
    const adx = Math.abs(dx);
    const side = dx >= 0 ? 1 : -1;

    // -----------------------------------------------------------------------
    // 1. EYEBALLS: deeper socket seating + subtle natural vertical asymmetry
    // -----------------------------------------------------------------------
    if (isEye) {
      const eSide = Math.sign(x - xMid) || 1;
      const eAsymY = 0.00085 * s * (eSide * asym);
      // Seat eyes 1.65 mm deeper into the orbital cavity and slightly inward (-0.45 mm)
      positions[v * 3] = x - eSide * 0.00045 * s;
      positions[v * 3 + 1] = y + eAsymY;
      positions[v * 3 + 2] = z - 0.00165 * s;
      continue;
    }

    // -----------------------------------------------------------------------
    // 2. MID-FACE PROPORTIONS: narrow wide/flat head & project central facial wedge
    // -----------------------------------------------------------------------
    if (y > chinY - 0.015 * s && z > earZ - 0.025 * s) {
      // Narrow excessive lateral bitemporal / bizygomatic / lateral-mandible width (~4.4 mm/side)
      const latMask = smoothstep(0.032 * s, 0.068 * s, adx)
        * smoothstep(chinY - 0.01 * s, chinY + 0.035 * s, y)
        * (1 - 0.45 * smoothstep(eyeY + 0.048 * s, top[1], y))
        * smoothstep(earZ + 0.005 * s, earZ + 0.024 * s, z);
      const earProtect = 1 - smoothstep(0.072 * s, 0.079 * s, adx) * (1 - smoothstep(earZ + 0.014 * s, earZ + 0.021 * s, z));
      x -= side * (female ? 0.0046 : 0.0030) * s * latMask * earProtect;

      // Project central mid-face (nasal bridge, paranasal maxilla, mouth cylinder) forward in 3D
      const wedgeY = smoothstep(chinY + 0.008 * s, mouthY + 0.008 * s, y)
        * (1 - smoothstep(eyeY + 0.012 * s, eyeY + 0.048 * s, y));
      const wedgeX = gauss(dx, 0.034 * s);
      const wedgeZ = smoothstep(eyeZ - 0.035 * s, eyeZ - 0.004 * s, z);
      const eyeSocketHold = Math.min(
        smoothstep(0.013 * s, 0.025 * s, Math.hypot(x - eyeL.center[0], y - eyeL.center[1])),
        smoothstep(0.013 * s, 0.025 * s, Math.hypot(x - eyeR.center[0], y - eyeR.center[1])),
      );
      z += 0.0023 * s * wedgeX * wedgeY * wedgeZ * (0.35 + 0.65 * eyeSocketHold);

      // Supraorbital brow bone projection (frames the deeper-set eyes!)
      const browBoneY = gauss(y - (eyeY + 0.0175 * s), 0.0085 * s);
      const browBoneX = smoothstep(0.004 * s, 0.018 * s, adx) * (1 - smoothstep(0.046 * s, 0.066 * s, adx));
      const browFront = smoothstep(eyeZ - 0.020 * s, eyeZ + 0.004 * s, z);
      z += 0.00145 * s * browBoneY * browBoneX * browFront;
    }

    // -----------------------------------------------------------------------
    // 3. EYELIDS & SOCKETS: supratarsal fold, tarsal rim, lower-lid bulge & squinch
    // -----------------------------------------------------------------------
    for (const eb of [eyeL, eyeR]) {
      const ex = x - eb.center[0];
      const ey = y - eb.center[1];
      const ez = z - eb.center[2];
      if (Math.abs(ex) > 0.026 * s || Math.abs(ey) > 0.022 * s || ez < -0.014 * s) continue;

      const eAsymY = 0.00085 * s * (eb.side * asym);
      const rEye = Math.hypot(ex, ey);
      const socketMask = (1 - smoothstep(0.012 * s, 0.024 * s, rEye)) * smoothstep(-0.010 * s, -0.001 * s, ez);

      // Carry the entire socket & lids into the deeper-set orbital plane + asymmetrical eye height
      z -= 0.00165 * s * socketMask;
      y += eAsymY * (1 - smoothstep(0.015 * s, 0.025 * s, rEye));
      x -= eb.side * 0.00045 * s * socketMask;

      // Strictly outer eyelid skin only (do not touch inner conjunctival pocket behind z ~ eb.frontZ - 2.6mm)
      const outerSkin = smoothstep(eb.frontZ - 0.0032 * s, eb.frontZ - 0.0006 * s, z);
      if (outerSkin <= 0.001) continue;

      // Normalized horizontal coordinate across eye opening (-1 inner corner .. +1 outer corner)
      const uSigned = clamp((ex * eb.side) / (0.0135 * s), -1.2, 1.25);
      const lidSpan = Math.max(0, 1 - (uSigned / 1.12) ** 2);
      if (lidSpan <= 0) continue;

      // Approximate upper and lower lid curves relative to eye center
      const upArc = (0.0040 - 0.0026 * (uSigned - 0.05) ** 2) * s;
      const loArc = (-0.0053 + 0.0022 * (uSigned - 0.06) ** 2) * s;

      // Subtle feminine almond lateral canthal tilt (gently lifts & elongates outer corner)
      if (female) {
        const almondU = smoothstep(0.10, 1.02, uSigned);
        const almondEnv = gauss(ey - 0.5 * (upArc + loArc), 0.0085 * s) * almondU * outerSkin;
        y += 0.00105 * s * almondEnv;
        x += eb.side * 0.00105 * s * almondEnv;
      }

      // A. Upper eyelid: pretarsal plate thickness + sharp supratarsal crease + preseptal fold overhang
      const dyUp = ey - upArc;
      if (dyUp > -0.0015 * s && dyUp < 0.017 * s) {
        // Gently veil top ~15-20% of iris without making female eyes overly narrow/squinty
        const marginMask = gauss(dyUp - 0.0004 * s, 0.0016 * s) * lidSpan;
        y -= (female ? 0.00024 : 0.00052) * s * marginMask * outerSkin;
        // Visible tarsal rim & pretarsal convexity (0.2..3.6 mm above margin)
        const tarsal = gauss(dyUp - 0.0016 * s, 0.0014 * s) * (lidSpan ** 0.60);
        z += 0.00095 * s * tarsal * outerSkin;

        // Distinct supratarsal eyelid crease / fold (~5.0 mm above upper lid margin, arcing with lid)
        const creaseH = (0.0049 + 0.0004 * uSigned) * s;
        const wCrease = gauss(dyUp - creaseH, 0.00135 * s) * (lidSpan ** 0.52);
        z -= 0.00235 * s * wCrease * outerSkin;
        y -= 0.00048 * s * wCrease * outerSkin;

        // Soft preseptal hooding fold right above the crease (~7.8 mm above margin)
        const wFold = gauss(dyUp - (creaseH + 0.0029 * s), 0.0020 * s) * (lidSpan ** 0.55);
        z += 0.00135 * s * wFold * outerSkin;
        y -= 0.00042 * s * wFold * outerSkin;
      }

      // B. Lower eyelid: engaged micro-squinch + visible rim + orbicularis bulge + infraorbital sulcus
      const dyLo = loArc - ey; // positive downward below lower lid rim
      if (dyLo > -0.0015 * s && dyLo < 0.014 * s) {
        // Gentle lower-lid lift (subtle in center for wider expressive female almond eye, stronger laterally)
        const squinch = gauss(dyLo - 0.0006 * s, 0.0019 * s) * lidSpan * (0.55 + 0.55 * clamp(uSigned + 0.3, 0, 1));
        y += (female ? 0.00048 : 0.00082) * s * squinch * outerSkin;
        // Lower lid rim shelf
        const loRim = gauss(dyLo - 0.0005 * s, 0.0010 * s) * (lidSpan ** 0.62);
        z += 0.00068 * s * loRim * outerSkin;
        // Subtle lower-lid tarsal / orbicularis oculi bulge (~2.8 mm below lower lid rim)
        const wBulge = gauss(dyLo - 0.0028 * s, 0.00155 * s) * (lidSpan ** 0.62);
        z += 0.00118 * s * wBulge * outerSkin;
        // Palpebromalar / tear-trough sulcus (~6.5 mm below lower lid rim, stronger medially)
        const medialBias = 0.55 + 0.55 * clamp(0.6 - uSigned, 0, 1);
        const wSulcus = gauss(dyLo - 0.0065 * s, 0.0019 * s) * (lidSpan ** 0.5) * medialBias;
        z -= 0.00095 * s * wSulcus * outerSkin;
      }
    }

    // -----------------------------------------------------------------------
    // 4. CHEEKBONES, JAW, CHIN, SUBMENTAL CONTOUR & BROW MICRO-EXPRESSION ASYMMETRY
    // -----------------------------------------------------------------------
    if (y > chinY - 0.032 * s && y < eyeY + 0.042 * s && z > eyeZ - 0.075 * s) {
      const zMask = smoothstep(eyeZ - 0.070 * s, eyeZ - 0.016 * s, z);
      const dEyeMin = Math.min(
        Math.hypot(x - eyeL.center[0], y - eyeL.center[1], z - eyeL.center[2]),
        Math.hypot(x - eyeR.center[0], y - eyeR.center[1], z - eyeR.center[2]),
      );
      const eyeProt = smoothstep(0.020 * s, 0.028 * s, dEyeMin);
      const mouthProt = smoothstep(1.0, 1.45, Math.hypot((x - mouthMidX) / (0.025 * s), (y - mouthY) / (0.014 * s)));
      const mask = zMask * eyeProt * mouthProt;

      if (female && mask > 0) {
        const malarZ = smoothstep(eyeZ - 0.045 * s, eyeZ - 0.004 * s, z);
        // Youthful softly sculpted high cheekbones & gentle heart-oval jaw (never gaunt or sharp)
        const wMalar = gauss(adx - 0.043 * s, 0.0175 * s) * gauss(y - (eyeY - 0.022 * s), 0.0145 * s) * malarZ;
        const wHollow = gauss(adx - 0.047 * s, 0.019 * s) * gauss(y - (mouthY - 0.003 * s), 0.020 * s);
        const wJaw = gauss(adx - 0.036 * s, 0.018 * s) * gauss(y - (chinY + 0.016 * s), 0.017 * s);
        const cheekAsym = 1 + 0.08 * side * asym;

        x += side * (0.0020 * wMalar * cheekAsym - 0.0014 * wHollow - 0.0019 * wJaw) * s * mask;
        y += (0.0009 * wMalar * cheekAsym + 0.0010 * wJaw) * s * mask;
        z += (0.0022 * wMalar * cheekAsym - 0.00045 * wHollow - 0.00035 * wJaw) * s * mask;

        // Soft petite rounded-oval feminine chin (optional vertical shortening via params.face.petiteChin so default landmark H stays unchanged)
        const wChinTip = gauss(adx, 0.022 * s) * gauss(y - (chinY + 0.005 * s), 0.011 * s)
          * smoothstep(chinZ - 0.026 * s, chinZ - 0.002 * s, z);
        x -= side * 0.0006 * s * smoothstep(0.006 * s, 0.022 * s, adx) * wChinTip;
        if (params.face?.petiteChin) y += 0.0014 * s * gauss(adx, 0.014 * s) * wChinTip;
        z += 0.00045 * s * gauss(adx, 0.011 * s) * wChinTip;
      }

      // Crisp tucked submental / under-jawline contour for female profile (eliminates soft double-chin puff)
      if (female && y < chinY + 0.010 * s && y > chinY - 0.032 * s && z < chinZ - 0.001 * s && z > earZ - 0.005 * s) {
        const wSubX = gauss(adx, 0.036 * s);
        const wSubY = gauss(y - (chinY - 0.008 * s), 0.012 * s);
        const wSubZ = smoothstep(earZ + 0.002 * s, chinZ - 0.022 * s, z) * (1 - smoothstep(chinZ - 0.009 * s, chinZ + 0.002 * s, z));
        const wSub = wSubX * wSubY * wSubZ;
        y += 0.0024 * s * wSub;
        z -= 0.0020 * s * wSub;
      }

      // Brow asymmetry & slight living brow tension (one arch +1.75 mm higher, slight inner brow poise)
      if (y > eyeY + 0.008 * s && y < eyeY + 0.038 * s && z > eyeZ - 0.018 * s) {
        const wBrowBand = gauss(y - (eyeY + 0.020 * s), 0.0085 * s) * smoothstep(eyeZ - 0.015 * s, eyeZ + 0.005 * s, z);
        const wArch = gauss(adx - 0.031 * s, 0.013 * s);
        const wInner = gauss(adx - 0.014 * s, 0.008 * s);
        y += (0.00165 * (side * asym) * wArch + 0.00085 * wInner) * s * wBrowBand;
        // Faint corrugator/glabellar tension pull inward
        x -= side * 0.00045 * s * wInner * wBrowBand;
      }
    }

    // -----------------------------------------------------------------------
    // 5. NOSTRIL ASYMMETRY, NASAL ALAR DEFINITION & REFINED FEMININE NOSE
    // -----------------------------------------------------------------------
    if (y > noseY - 0.018 * s && y < eyeY + 0.006 * s && adx < 0.026 * s && z > mouthZ - 0.014 * s) {
      const nFront = smoothstep(mouthZ - 0.008 * s, mouthZ + 0.004 * s, z);
      // Alar crease tuck where nostril wing meets cheek/upper lip
      const wAlarCrease = gauss(adx - 0.0165 * s, 0.0032 * s) * gauss(y - (noseY - 0.0035 * s), 0.0055 * s) * nFront;
      z -= 0.00095 * s * wAlarCrease;
      // Subtle nostril wing height & flare asymmetry
      const wWing = gauss(adx - 0.0125 * s, 0.0045 * s) * gauss(y - (noseY - 0.004 * s), 0.005 * s) * nFront;
      y += 0.00085 * s * (side * asym) * wWing;
      x += 0.00055 * s * asym * wWing;

      if (female) {
        // Slimmer nasal bridge, tucked alar wings & petite softly rounded feminine tip
        const bridgeY = smoothstep(noseY + 0.003 * s, noseY + 0.012 * s, y) * (1 - smoothstep(eyeY - 0.006 * s, eyeY + 0.004 * s, y));
        const wBridge = gauss(adx - 0.0075 * s, 0.0055 * s) * bridgeY * smoothstep(eyeZ - 0.005 * s, noseZ - 0.012 * s, z);
        x -= side * 0.0010 * s * smoothstep(0.002 * s, 0.008 * s, adx) * wBridge;

        const wAlarSlim = gauss(adx - 0.0135 * s, 0.0052 * s) * gauss(y - (noseY - 0.0032 * s), 0.0062 * s) * nFront;
        x -= side * 0.00145 * s * wAlarSlim;

        const wTip = gauss(adx, 0.0095 * s) * gauss(y - (noseY + 0.0008 * s), 0.0068 * s) * smoothstep(noseZ - 0.014 * s, noseZ - 0.002 * s, z);
        x -= side * 0.00095 * s * smoothstep(0.0015 * s, 0.009 * s, adx) * wTip;
        y += 0.00045 * s * wTip;
        z -= 0.00065 * s * gauss(adx, 0.0065 * s) * wTip;
      }
    }

    // -----------------------------------------------------------------------
    // 6. LIPS, PHILTRUM, VERMILION ROLL & ORAL CORNERS (+ MICRO-EXPRESSION)
    // -----------------------------------------------------------------------
    if (y > chinY + 0.016 * s && y < noseY - 0.002 * s && Math.abs(x - mouthMidX) < 0.036 * s && z > mouthZ - 0.022 * s) {
      const mx = x - mouthMidX;
      const amx = Math.abs(mx);
      const mSide = mx >= 0 ? 1 : -1;
      // Follow cylindrical curvature of the maxilla/mandible out to the lateral oral commissures
      const barrelZ = mouthZ - 0.014 * s * Math.min(1.6, (amx / mouthHalfW) ** 2);
      const outerMouth = smoothstep(barrelZ - 0.0055 * s, barrelZ - 0.0008 * s, z);

      // A. Philtrum central groove & twin philtral columns + Cupid's bow peaks (tracks Cupid's bow -> columella)
      if (y > mouthY + 0.0055 * s && y < noseY - 0.0035 * s) {
        const uPhil = clamp((y - (mouthY + 0.0065 * s)) / Math.max(0.008 * s, noseY - 0.004 * s - (mouthY + 0.0065 * s)), 0, 1);
        const philX = Math.abs(x - mix(mouthMidX, nose[0], uPhil));
        const envPhil = Math.sin(Math.PI * clamp(uPhil * 0.92 + 0.06, 0, 1)) ** 0.75 * outerMouth;
        const colX = mix(0.0048, 0.0033, uPhil) * s;
        const groove = gauss(philX, 0.0020 * s) * envPhil;
        const column = gauss(philX - colX, 0.00155 * s) * envPhil;
        z += (-0.00155 * groove + 0.00128 * column) * s;
      }

      // B. Crisp vermilion border ridge ("white roll") along upper Cupid's bow & lower lip edge
      const lipSpan = clamp(1 - (amx / (mouthHalfW * 1.02)) ** 2, 0, 1);
      if (lipSpan > 0) {
        const cupidDip = 0.0011 * s * gauss(amx, 0.0024 * s);
        const upBorderY = mouthY + (0.0074 * (lipSpan ** 0.45)) * s - cupidDip;
        const loBorderY = mouthY - (0.0078 * (lipSpan ** 0.55)) * s;
        const wUpRoll = gauss(y - upBorderY, 0.00095 * s) * (lipSpan ** 0.4) * outerMouth;
        const wLoRoll = gauss(y - loBorderY, 0.00105 * s) * (lipSpan ** 0.4) * outerMouth;
        z += (0.00062 * wUpRoll + 0.00052 * wLoRoll) * s;
        y += (0.00022 * wUpRoll - 0.00018 * wLoRoll) * s;

        // Pillowed fuller feminine lips + tucked parting seam so upper lip overhangs
        if (lipsSet.has(v)) {
          const wUpperBody = gauss(y - (mouthY + 0.0034 * s), 0.0024 * s) * (lipSpan ** 0.45) * outerMouth;
          const wLowerPillow = gauss(y - (mouthY - 0.0040 * s), 0.0025 * s)
            * gauss(amx - 0.0052 * s, 0.0068 * s) * outerMouth;
          const wSeam = gauss(y - mouthY, 0.0009 * s) * outerMouth;
          if (female) {
            z += (0.00055 * wUpperBody + 0.00095 * wLowerPillow - 0.00055 * wSeam) * s;
            y += (0.00040 * wUpperBody - 0.00038 * wLowerPillow) * s;
            x += mSide * 0.00095 * s * smoothstep(0.004 * s, mouthHalfW * 0.92, amx) * (lipSpan ** 0.35) * outerMouth;
          } else {
            z += (0.00072 * wLowerPillow - 0.00055 * wSeam) * s;
          }
        }
      }

      // C. Defined oral corners (commissures) + subtle asymmetrical half-smile micro-expression
      const dCorner = Math.hypot((amx - mouthHalfW * 0.96) / (0.0042 * s), (y - mouthY) / (0.0034 * s));
      const wCorner = Math.exp(-0.5 * dCorner * dCorner) * outerMouth;
      z -= 0.00185 * s * wCorner;
      // Lateral commissure pillar/node right outside the corner pocket
      const wNode = gauss(amx - (mouthHalfW + 0.0036 * s), 0.0026 * s) * gauss(y - mouthY, 0.0042 * s) * outerMouth;
      z += 0.00045 * s * wNode;

      // Asymmetrical corner height & poised micro-expression (+1.45 mm on one side)
      const wCornerZone = smoothstep(0.006 * s, mouthHalfW * 1.15, amx) * gauss(y - mouthY, 0.0095 * s) * outerMouth;
      if (mSide === asym) {
        y += 0.00145 * s * wCornerZone;
        z -= 0.00065 * s * wCornerZone * smoothstep(mouthHalfW * 0.7, mouthHalfW * 1.1, amx);
      } else {
        y -= 0.00035 * s * wCornerZone;
      }
    }

    // -----------------------------------------------------------------------
    // 7. EARS: Helix rim roll, scapha groove, antihelix ridge, concha hollow & tragus
    // -----------------------------------------------------------------------
    if (adx > 0.066 * s && Math.abs(y - earLPt[1]) < 0.036 * s && Math.abs(z - earZ) < 0.028 * s) {
      const earRef = side > 0 ? earLPt : earRPt;
      const ey = (y - earRef[1]) / (0.029 * s); // -1 lobe .. +1 helix top
      const ez = (z - earRef[2]) / (0.017 * s); // -1 posterior rim .. +1 anterior attachment
      const rEar = Math.hypot(ey * 0.88, ez);
      const outerFace = smoothstep(Math.abs(earRef[0]) - 0.015 * s, Math.abs(earRef[0]) - 0.004 * s, adx);
      if (outerFace > 0 && rEar < 1.28) {
        // Outer C-shaped helix rim (posterior & superior edge, ez < 0.45)
        const cShape = smoothstep(0.55, -0.15, ez) + smoothstep(0.45, 0.85, ey) * 0.65;
        const wHelix = gauss(rEar - 0.92, 0.14) * clamp(cShape, 0, 1);
        // Scapha groove right inside helix
        const wScapha = gauss(rEar - 0.72, 0.11) * clamp(cShape, 0, 1);
        // Antihelix curved ridge
        const wAntihelix = gauss(rEar - 0.50, 0.12) * smoothstep(0.55, -0.25, ez) * smoothstep(-0.65, -0.2, ey);
        // Deep central concha bowl
        const wConcha = gauss(ey + 0.06, 0.28) * gauss(ez - 0.05, 0.28);
        // Anterior tragus prominence
        const wTragus = gauss(ey + 0.14, 0.15) * gauss(ez - 0.58, 0.16);

        const earRelief = (0.00145 * wHelix - 0.00095 * wScapha + 0.00125 * wAntihelix - 0.00215 * wConcha + 0.00105 * wTragus) * s * outerFace;
        x += side * earRelief;
        z += (-0.0005 * wHelix + 0.0004 * wAntihelix - 0.0006 * wTragus) * s * outerFace;
      }
    }

    // -----------------------------------------------------------------------
    // 8. NECK: Sternocleidomastoid (SCM) muscle ridges, jugular notch & collarbone hollow
    // -----------------------------------------------------------------------
    if (y > chinY - 0.125 * s && y < chinY + 0.065 * s && adx < 0.088 * s && z > earZ - 0.015 * s) {
      const mastX = side * 0.054 * s, mastY = chinY + 0.052 * s, mastZ = earZ + 0.011 * s;
      const sternX = side * 0.0085 * s, sternY = chinY - 0.094 * s, sternZ = chinZ - 0.048 * s;
      const clavX = side * 0.031 * s, clavY = chinY - 0.090 * s, clavZ = chinZ - 0.054 * s;

      const sSeg = segDist3(x, y, z, sternX, sternY, sternZ, mastX, mastY, mastZ);
      const cSeg = segDist3(x, y, z, clavX, clavY, clavZ, mastX, mastY, mastZ);

      // Muscle belly & sternal tendon ridge (subtly stronger on one side for natural turn tension)
      const scmAmp = (side === -asym ? 0.00385 : 0.00310) * s;
      const sternW = gauss(sSeg.d, mix(0.0062, 0.0102, sSeg.t) * s)
        * smoothstep(0.0, 0.04, sSeg.t) * (1 - smoothstep(0.78, 0.98, sSeg.t));
      const clavW = gauss(cSeg.d, 0.0090 * s)
        * smoothstep(0.02, 0.14, cSeg.t) * (1 - smoothstep(0.48, 0.75, cSeg.t));
      const wScm = Math.max(sternW, clavW * 0.76);
      if (wScm > 0.005) {
        const outLen = Math.hypot(dx, Math.max(0.01, z - earZ)) || 1;
        x += (dx / outLen) * scmAmp * wScm * 0.68;
        z += ((z - earZ) / outLen) * scmAmp * wScm * 1.02;
      }

      // Suprasternal (jugular) notch hollow between the two sternal SCM tendons
      const dNotch = Math.hypot(dx / (0.0090 * s), (y - (chinY - 0.090 * s)) / (0.014 * s));
      if (dNotch < 2.6 && z > chinZ - 0.068 * s) {
        z -= 0.00345 * s * Math.exp(-0.5 * dNotch * dNotch);
      }

      // Supraclavicular fossa (delicate feminine hollow right above the collarbone lateral to SCM)
      const dFossa = Math.hypot((adx - 0.050 * s) / (0.017 * s), (y - (chinY - 0.082 * s)) / (0.011 * s));
      if (dFossa < 2.5 && z > chinZ - 0.085 * s) {
        const wFossa = Math.exp(-0.5 * dFossa * dFossa);
        y -= 0.0014 * s * wFossa;
        z -= 0.0018 * s * wFossa;
      }
    }

    positions[v * 3] = x;
    positions[v * 3 + 1] = y;
    positions[v * 3 + 2] = z;
  }
}

// Backward-compatible export alias used by dance/page.js and character.js
export const sculptFeminineFace = sculptRealisticFace;

// ---------------------------------------------------------------------------
// Realistic Skin Shader: SSS + Red Terminator Bleed + Back-Lit Translucency +
// Anatomical Roughness Zones + Tight/Wide Dual-Lobe Specular + 3D Cellular Pores
// ---------------------------------------------------------------------------

const REALISTIC_SKIN_GLSL = /* glsl */`
vec3 hbMacroN;
float hbTranslucency;
float hbOilWeight;
float hbPoreVal;
float hbHandMask;
float hbHandAO;
float hbHandDorsal;
float hbDamageWet;
float hbDamageSpecOcc;
float hbSulciVal;

// Dimensionally exact view-space surface-tangent normal perturbation from physical height h (metres)
vec3 hbPerturbPhysicalHeight( vec3 surfPos, vec3 surfNorm, float h, float faceDir ) {
  vec3 vSigmaX = dFdx( surfPos );
  vec3 vSigmaY = dFdy( surfPos );
  vec3 R1 = cross( vSigmaY, surfNorm );
  vec3 R2 = cross( surfNorm, vSigmaX );
  float fDet = dot( vSigmaX, R1 ) * faceDir;
  vec2 dHdxy = vec2( dFdx( h ), dFdy( h ) );
  vec3 vGrad = sign( fDet ) * ( dHdxy.x * R1 + dHdxy.y * R2 );
  return normalize( max( 1e-11, abs( fDet ) ) * surfNorm - vGrad );
}

// Fast 3D cellular pore pit field in stationary rest space (zero UV stretching!)
float hbCellularPores( vec3 p ) {
  vec3 ip = floor( p );
  vec3 fp = fract( p );
  float dMin = 1.0;
  for ( int z = -1; z <= 1; z++ ) {
    for ( int y = -1; y <= 1; y++ ) {
      for ( int x = -1; x <= 1; x++ ) {
        vec3 nb = vec3( float(x), float(y), float(z) );
        vec3 cell = ip + nb;
        vec3 jit = vec3(
          cgHash( cell ),
          cgHash( cell + vec3( 17.3, 5.1, 9.7 ) ),
          cgHash( cell + vec3( 3.9, 23.7, 13.1 ) )
        );
        vec3 r = nb + 0.15 + 0.70 * jit - fp;
        dMin = min( dMin, dot( r, r ) );
      }
    }
  }
  float rPore = sqrt( dMin );
  return pow( max( 0.0, 1.0 - rPore / 0.48 ), 1.70 );
}

// Macro C^2 polygonal cristae & sulci cutis (~0.58 mm Langer skin micro-furrow network, zero UV seam)
float hbLangerSulci( vec3 p ) {
  vec3 warp = vec3(
    cgNoise( p * 310.0 + vec3( 4.2, 9.1, 1.7 ) ) - 0.5,
    cgNoise( p * 310.0 + vec3( 13.5, 2.8, 7.4 ) ) - 0.5,
    cgNoise( p * 310.0 + vec3( 8.9, 17.2, 5.3 ) ) - 0.5
  ) * 0.00052;
  vec3 q = ( p + warp ) * 1680.0;
  float s1 = 1.0 - smoothstep( 0.0, 0.34, abs( sin( dot( q, vec3( 0.866, 0.354, 0.354 ) ) * 3.14159265 ) ) );
  float s2 = 1.0 - smoothstep( 0.0, 0.36, abs( sin( dot( q, vec3( -0.500, 0.780, 0.376 ) ) * 3.14159265 + 1.1 ) ) );
  float s3 = 1.0 - smoothstep( 0.0, 0.40, abs( sin( dot( q, vec3( 0.120, -0.580, 0.806 ) ) * 3.14159265 + 2.3 ) ) );
  float u12 = s1 + s2 - 0.55 * s1 * s2;
  return clamp( u12 * 0.68 + s3 * 0.42 * ( 1.0 - 0.45 * u12 ), 0.0, 1.0 );
}

void RE_Direct_RealisticSkin( const in IncidentLight directLight, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in PhysicalMaterial material, inout ReflectedLight reflectedLight ) {
  vec3 L = directLight.direction;
  vec3 V = geometryViewDir;
  float rawNdl = dot( geometryNormal, L );
  float flatNdl = dot( hbMacroN, L );

  // 1. Energy-conserving pre-integrated subsurface scattering wrap (red scatters furthest into dermis)
  vec3 wrap = mix(
    vec3( 0.34, 0.16, 0.07 ) * ( 0.72 + 0.42 * hbTranslucency ),
    vec3( 0.26, 0.13, 0.06 ) * ( 0.80 + 0.32 * hbTranslucency ),
    hbHandMask
  );
  vec3 mixedNdl = mix( vec3( flatNdl ), vec3( rawNdl ), vec3( 0.34, 0.68, 0.90 ) );
  vec3 sssDiff = clamp( ( mixedNdl + wrap ) / ( 1.0 + wrap ), 0.0, 1.0 );
  sssDiff = pow( sssDiff, vec3( 0.90, 0.98, 1.03 ) );

  // Subtle hemoglobin shadow-terminator warmth (gated to front/side illumination so unshadowed
  // rear hair-rim lights never paint an artificial red stripe across the front cheek!)
  float frontKeyGate = smoothstep( -0.25, 0.25, dot( V, L ) + 0.35 );
  float penumbra = exp( -pow( ( flatNdl + 0.04 ) / 0.22, 2.0 ) ) * ( 1.0 - 0.65 * saturate( flatNdl ) );
  vec3 terminatorBleed = vec3( 0.046, 0.011, 0.004 ) * penumbra * frontKeyGate
    * ( 0.65 + 0.55 * hbTranslucency ) * mix( 1.0, 0.45, hbHandMask );

  // 2. Thin-tissue forward/back-scattering transmission (ears, nostril wings, lips, fingers)
  vec3 transDir = normalize( -L + hbMacroN * 0.38 );
  float backLight = pow( saturate( dot( V, transDir ) ), 2.8 ) * smoothstep( 0.25, -0.55, flatNdl );
  float edgeRim = pow( 1.0 - saturate( dot( hbMacroN, V ) ), 3.2 ) * pow( saturate( dot( -V, L ) ), 1.6 );
  vec3 thinScatter = vec3( 0.42, 0.078, 0.020 ) * ( backLight * 0.58 + edgeRim * 0.24 )
    * ( hbTranslucency * hbTranslucency ) * mix( 1.0, 0.42, hbHandMask );

  vec3 halfDir = normalize( L + V );
  vec3 F = F_Schlick( material.specularColor, material.specularF90, saturate( dot( V, halfDir ) ) );
  reflectedLight.directDiffuse += ( sssDiff + terminatorBleed + thinScatter )
    * directLight.color * BRDF_Lambert( material.diffuseContribution ) * ( 1.0 - F );

  // 3. Calibrated physical dual-lobe skin specular (Jimenez/Donner):
  //    dorsal hands retain a velvety dry-satin dielectric sheen (revealing dark-skin tendons,
  //    knuckles & micro-skin without greasy plastic glare), while palms stay softly matte-velvet
  float ndlSpec = saturate( rawNdl );
  PhysicalMaterial wideMat = material;
  wideMat.roughness = clamp( material.roughness * mix( 1.26, 1.15, hbHandMask ), 0.50, 0.95 );
  PhysicalMaterial tightMat = material;
  tightMat.roughness = clamp( material.roughness * mix( 0.52, mix( 0.74, 0.64, hbHandDorsal ), hbHandMask ), 0.34, 0.58 );
  if ( hbDamageWet > 0.005 ) {
    wideMat.roughness = mix( wideMat.roughness, clamp( material.roughness * 2.35, 0.15, 0.46 ), hbDamageWet * 0.78 );
    tightMat.roughness = mix( tightMat.roughness, clamp( material.roughness, 0.045, 0.22 ), hbDamageWet );
  }

  vec3 specWide = BRDF_GGX( L, V, geometryNormal, wideMat );
  vec3 specTight = BRDF_GGX( L, V, geometryNormal, tightMat );
  float handOilMix = mix( clamp( hbOilWeight * 1.2, 0.020, 0.055 ), clamp( hbOilWeight * 2.1, 0.048, 0.085 ), hbHandDorsal );
  float oilMix = mix( clamp( hbOilWeight * 0.56, 0.02, 0.34 ), handOilMix, hbHandMask );
  if ( hbDamageWet > 0.005 ) {
    oilMix = mix( oilMix, clamp( hbOilWeight * 1.38, 0.56, 0.94 ), hbDamageWet );
  }
  vec3 dualSpec = mix( specWide, specTight, oilMix ) * ( 1.0 + 0.32 * hbDamageWet );
  float specOcc = ( 1.0 - 0.52 * hbHandAO ) * hbDamageSpecOcc;
  reflectedLight.directSpecular += ndlSpec * directLight.color * dualSpec * material.multiScatteringCompensation * specOcc;
  // Soft stratum-corneum grazing dielectric Fresnel micro-sheen on hands (velvety satin on dorsum)
  if ( hbHandMask > 0.01 ) {
    float handFres = pow( 1.0 - saturate( dot( geometryNormal, V ) ), 3.4 );
    float microTilt = 0.68 + 0.32 * saturate( dot( geometryNormal, halfDir ) );
    float fresAmt = mix( 0.010, 0.025, hbHandDorsal );
    reflectedLight.directSpecular += directLight.color * ( fresAmt * handFres * microTilt ) * ndlSpec * hbHandMask * specOcc;
  }
}

void RE_IndirectDiffuse_RealisticSkin( const in vec3 irradiance, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in PhysicalMaterial material, inout ReflectedLight reflectedLight ) {
  RE_IndirectDiffuse_Physical( irradiance, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );
  // Subtle warm dermal scatter in ambient/shadow fill so skin never turns dead slate-grey in shadow
  float grazing = pow( 1.0 - saturate( dot( hbMacroN, geometryViewDir ) ), 2.0 );
  reflectedLight.indirectDiffuse *= mix( vec3( 1.04, 0.985, 0.96 ), vec3( 1.12, 0.95, 0.91 ), 0.35 * hbTranslucency + 0.25 * grazing );
}

#undef RE_Direct
#define RE_Direct RE_Direct_RealisticSkin
#undef RE_IndirectDiffuse
#define RE_IndirectDiffuse RE_IndirectDiffuse_RealisticSkin
`;

/**
 * Physical skin material with SSS, thin-tissue translucency, per-vertex anatomical roughness &
 * oil maps (`skinParam`), dual-lobe specular, chromophore mottling, and 3D cellular pores/creases.
 */
export function createRealisticSkinMaterial(colorLinear, { age = 0, isHead = false, skinMarkTex = null } = {}) {
  const baseColor = new THREE.Color().setRGB(...colorLinear, THREE.LinearSRGBColorSpace);
  const mat = new THREE.MeshPhysicalMaterial({
    color: baseColor,
    vertexColors: true,
    roughness: 1.0, // driven directly by vSkinParam.x
    metalness: 0,
    ior: 1.40, // true stratum corneum F0 ~ 0.028
    specularIntensity: 0.92,
  });

  const uAge = { value: age };
  const uIsHead = { value: isHead ? 1.0 : 0.0 };
  const uDamageCount = { value: 0 };
  const uDamageTex = { value: getEmptyDamageTexture() };
  const uSkinMarkTex = { value: skinMarkTex ?? emptySkinMarksTexture() };
  const uSkinMarkMoles = { value: 0 };
  const uSkinMarkBirths = { value: 0 };
  const skinMarkBuf = new Float32Array(120 * 4);
  mat.userData.uniforms = { uAge, uIsHead, uDamageCount, uDamageTex, uSkinMarkTex, uSkinMarkMoles, uSkinMarkBirths };
  mat.userData.cg = {
    kind: isHead ? 'hb-head' : 'hb-body',
    get age() { return Number(uAge.value ?? 0); },
    isHead: isHead ? 1 : 0,
    baseColor: baseColor.clone(),
    get damageCount() { return Number(uDamageCount.value ?? 0); },
    damageTex: uDamageTex.value,
    damageBuf: uDamageTex.value.image.data,
    get skinMarkTex() { return uSkinMarkTex.value; },
    get skinMarkMoleCount() { return Number(uSkinMarkMoles.value ?? 0); },
    get skinMarkBirthCount() { return Number(uSkinMarkBirths.value ?? 0); },
    skinMarkBuf,
  };

  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uAge = mat.userData.uniforms.uAge;
    shader.uniforms.uIsHead = mat.userData.uniforms.uIsHead;
    shader.uniforms.uDamageCount = mat.userData.damageState?.countBox ?? mat.userData.uniforms.uDamageCount;
    shader.uniforms.uDamageTex = mat.userData.uniforms.uDamageTex;
    shader.uniforms.uSkinMarkTex = mat.userData.uniforms.uSkinMarkTex;

    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', `#include <common>\nattribute vec3 restPos;\nattribute vec4 restNorm;\nattribute vec4 skinParam;\nvarying vec3 vRestP;\nvarying vec4 vRestN;\nvarying vec4 vSkinP;${isHead ? '\nattribute vec4 creaseCoord;\nvarying vec4 vCreaseC;' : '\nattribute vec4 handCoord;\nattribute vec4 fingerCoord;\nattribute vec4 navelCoord;\nattribute vec4 navelMorph;\nvarying vec4 vHandC;\nvarying vec4 vFingerC;\nvarying vec4 vNavelC;\nvarying vec4 vNavelM;'}`)
      .replace('#include <begin_vertex>', `#include <begin_vertex>\nvRestP = restPos;\nvRestN = restNorm;\nvSkinP = skinParam;${isHead ? '\nvCreaseC = creaseCoord;' : '\nvHandC = handCoord;\nvFingerC = fingerCoord;\nvNavelC = navelCoord;\nvNavelM = navelMorph;'}`);

    const handDecl = isHead ? '\nvarying vec4 vCreaseC;\nfloat hbHeadCreaseAO;' : `\nvarying vec4 vHandC;\nvarying vec4 vFingerC;\nvarying vec4 vNavelC;\nvarying vec4 vNavelM;\nvec4 hbHandVal;\nvec4 hbNavelVal;\n${HAND_SKIN_GLSL}\n${BELLY_BUTTON_SKIN_GLSL}`;
    const handColor = isHead ? `
        hbHandMask = 0.0;
        hbHandAO = 0.0;
        hbHandDorsal = 0.0;
        hbHeadCreaseAO = 0.0;
        if ( vCreaseC.y > 0.01 ) {
          float wUpFold = exp( -0.5 * vCreaseC.x * vCreaseC.x ) * vCreaseC.y;
          diffuseColor.rgb *= mix( vec3( 1.0 ), vec3( 0.72, 0.62, 0.60 ), wUpFold * 0.68 );
          hbHeadCreaseAO = max( hbHeadCreaseAO, wUpFold * 0.75 );
        }
        if ( vCreaseC.w > 0.01 ) {
          float wMouthFiss = exp( -0.5 * vCreaseC.z * vCreaseC.z ) * vCreaseC.w;
          diffuseColor.rgb *= mix( vec3( 1.0 ), vec3( 0.58, 0.44, 0.44 ), wMouthFiss * 0.72 );
          hbHeadCreaseAO = max( hbHeadCreaseAO, wMouthFiss * 0.85 );
        }` : `
        hbHandMask = vHandC.w;
        hbHandDorsal = smoothstep( -0.25, 0.35, vHandC.z );
        float bodyViewDist = length( vViewPosition );
        hbHandVal = hbEvalHandDetail( vHandC, vFingerC, vRestP, uAge, bodyViewDist );
        hbNavelVal = hbEvalNavelDetail( vNavelC, vNavelM, vRestP, uAge, bodyViewDist );
        hbHandAO = max( hbHandVal.y, hbNavelVal.y );
        if ( vNavelC.w > 0.005 ) {
          diffuseColor.rgb *= mix( vec3( 1.0 ), vec3( 0.75, 0.62, 0.59 ), hbNavelVal.y );
          diffuseColor.rgb *= mix( vec3( 1.0 ), vec3( 0.96, 0.91, 0.89 ), hbNavelVal.z * 0.45 );
        }
        if ( vHandC.w > 0.005 ) {
          // Warm rosy-taupe dermal occlusion inside palmar flexion lines & dorsal knuckle folds
          diffuseColor.rgb *= mix( vec3( 1.0 ), vec3( 0.76, 0.63, 0.61 ), hbHandVal.y );
          // Delicate subcutaneous cool blue-teal hint along dorsal hand & volar wrist veins (scaled by skin luminance)
          float handLum = dot( diffuseColor.rgb, vec3( 0.2126, 0.7152, 0.0722 ) );
          float veinVis = smoothstep( 0.025, 0.24, handLum );
          diffuseColor.rgb *= mix( vec3( 1.0 ), vec3( 0.70, 0.88, 0.96 ), hbHandVal.z * 0.52 * veinVis );
          // Authentic palmar & volar-finger capillary mottling (delicate rosy capillary reticulation
          // with complementary 3-6 mm pale-ivory Bier spots across palm & volar finger pads — Image 2)
          float palmMottW = smoothstep( 0.26, -0.18, vHandC.z ) * vHandC.w;
          if ( palmMottW > 0.01 ) {
            float mottVis = 0.48 + 0.52 * smoothstep( 0.02, 0.20, handLum );
            float pCapBroad = cgFbm( vRestP * 72.0 + 4.1 );
            float pCapMed = cgNoise( vRestP * 150.0 + 13.7 );
            float pCapFine = cgNoise( vRestP * 270.0 + 7.2 );
            float pBier1 = smoothstep( 0.56, 0.78, cgNoise( vRestP * 185.0 + 21.3 ) );
            float pBier2 = smoothstep( 0.58, 0.80, cgNoise( vRestP * 320.0 + 9.4 ) );
            float bierSpots = clamp( pBier1 * 0.75 + pBier2 * 0.50, 0.0, 1.0 );
            float pRosy = smoothstep( 0.34, 0.66, 0.42 * pCapBroad + 0.38 * pCapMed + 0.20 * pCapFine )
              * ( 1.0 - 0.82 * bierSpots );
            diffuseColor.rgb *= mix( vec3( 1.0 ), vec3( 1.115, 0.855, 0.890 ), pRosy * 0.72 * palmMottW * mottVis );
            diffuseColor.rgb *= mix( vec3( 1.0 ), vec3( 1.110, 1.095, 1.072 ), bierSpots * 0.68 * palmMottW * mottVis );
          }
        }`;
    const handRough = isHead ? `
        if ( hbHeadCreaseAO > 0.01 ) {
          roughnessFactor = clamp( roughnessFactor + hbHeadCreaseAO * 0.22, 0.16, 0.92 );
          hbOilWeight *= ( 1.0 - 0.82 * hbHeadCreaseAO );
          hbHandAO = hbHeadCreaseAO * 0.65;
        }` : `
        if ( vHandC.w > 0.005 ) {
          roughnessFactor = clamp( vSkinP.x + microRough * ( 1.0 - 0.65 * vHandC.w ) + uAge * 0.04 + hbHandVal.w, 0.16, 0.94 );
          hbOilWeight = clamp( hbOilWeight * ( 1.0 - 0.75 * hbHandVal.y ), 0.004, 0.65 );
        }
        if ( vNavelC.w > 0.005 ) {
          roughnessFactor = clamp( roughnessFactor + hbNavelVal.w, 0.16, 0.94 );
          hbOilWeight = clamp( hbOilWeight * ( 1.0 - 0.82 * hbNavelVal.y ), 0.004, 0.65 );
        }`;
    const handNormal = isHead ? `
        if ( vCreaseC.y > 0.01 ) {
          float wUpFold = exp( -0.5 * vCreaseC.x * vCreaseC.x ) * vCreaseC.y;
          float wHood = exp( -0.5 * pow( ( vCreaseC.x - 1.55 ) / 1.15, 2.0 ) ) * vCreaseC.y;
          float wTarsal = exp( -0.5 * pow( ( vCreaseC.x + 1.65 ) / 1.10, 2.0 ) ) * vCreaseC.y;
          hMeters += -0.00058 * wUpFold + 0.00032 * wHood + 0.00024 * wTarsal;
        }
        if ( vCreaseC.w > 0.01 ) {
          float wMouthFiss = exp( -0.5 * vCreaseC.z * vCreaseC.z ) * vCreaseC.w;
          hMeters -= 0.00046 * wMouthFiss;
        }` : `
        if ( vHandC.w > 0.005 ) {
          hMeters += hbHandVal.x;
        }
        if ( vNavelC.w > 0.005 ) {
          hMeters += hbNavelVal.x;
        }`;

    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>\nuniform float uAge;\nuniform float uIsHead;\nvarying vec3 vRestP;\nvarying vec4 vRestN;\nvarying vec4 vSkinP;\n${NOISE_GLSL}\nfloat hbCellularPores( vec3 p );\n${handDecl}`)
      .replace('#include <lights_physical_pars_fragment>', `#include <lights_physical_pars_fragment>\n${REALISTIC_SKIN_GLSL}\n${SKIN_MARK_GLSL}\nvec4 hbMarkVal;\nfloat hbMarkPoreKeep;\n${DAMAGE_SKIN_GLSL}\nHbDamageOut hbDmg;`)
      .replace('#include <color_fragment>', `#include <color_fragment>
        // Multi-scale physiological skin mottling (hemoglobin capillary blotches + melanin micro-speckles)
        float capMott = cgFbm( vRestP * 26.0 + 3.1 );
        float fineMott = cgFbm( vRestP * 92.0 + 11.7 );
        float freckle = smoothstep( 0.63, 0.78, cgFbm( vRestP * 145.0 + 5.4 ) );
        diffuseColor.rgb *= 0.962 + 0.075 * capMott + 0.032 * ( fineMott - 0.5 );
        diffuseColor.rgb *= mix( vec3( 1.0 ), vec3( 1.045, 0.968, 0.955 ), smoothstep( 0.44, 0.72, capMott ) * 0.55 );
        diffuseColor.rgb *= mix( vec3( 1.0 ), vec3( 0.91, 0.84, 0.78 ), freckle * ( 0.22 + 0.28 * uAge ) * ( 1.0 - step( vSkinP.w, -0.05 ) ) );${handColor}`)
      .replace('#include <roughnessmap_fragment>', `#include <roughnessmap_fragment>
        float microRough = ( cgNoise( vRestP * 480.0 ) - 0.5 ) * 0.075;
        // Anti-aliased Nyquist band-limiting on cellular pores & sub-millimetre moles/birthmarks
        float pixFoot = length( fwidth( vRestP ) );
        float hbMarkGate = ${isHead ? '( smoothstep( -0.32, -0.05, vSkinP.w ) * ( 1.0 - smoothstep( 0.08, 0.45, vRestN.w ) ) )' : '( ( 1.0 - ( 1.0 - smoothstep( -0.30, 0.05, vHandC.z ) ) * vHandC.w ) * ( 1.0 - vFingerC.w ) * ( 1.0 - ( 1.0 - smoothstep( 0.72, 1.25, length( vNavelC.xy ) ) ) * vNavelC.w ) )'};
        vec3 hbPreMarkCol = diffuseColor.rgb;
        hbMarkVal = hbEvalSkinMarks( vRestP, pixFoot, diffuseColor.rgb, hbMarkPoreKeep );
        diffuseColor.rgb = mix( hbPreMarkCol, diffuseColor.rgb, hbMarkGate );
        hbMarkVal *= hbMarkGate;
        hbMarkPoreKeep = mix( 1.0, hbMarkPoreKeep, hbMarkGate );
        float poreMaskR = max( 0.0, vSkinP.w ) * hbMarkPoreKeep;
        float nyquistFade = 1.0 - smoothstep( 0.00018, 0.00046, pixFoot );
        float nearCam = ( 1.0 - smoothstep( 0.85, 2.4, length( vViewPosition ) ) ) * nyquistFade;
        hbPoreVal = poreMaskR > 0.02 && nearCam > 0.01 ? hbCellularPores( vRestP * 1750.0 ) : 0.0;
        float porePit = hbPoreVal * poreMaskR * nearCam;
        // Pore pits are slightly darker & rougher inside, suppressing specular oil inside pore cavities
        diffuseColor.rgb *= 1.0 - 0.085 * porePit;
        roughnessFactor = clamp( vSkinP.x + microRough * nyquistFade + porePit * 0.20 + uAge * 0.05, 0.16, 0.92 );
        hbTranslucency = clamp( vSkinP.y, 0.0, 1.0 );
        hbOilWeight = clamp( vSkinP.z * ( 1.0 - 0.65 * porePit ), 0.02, 0.65 );${handRough}
        roughnessFactor = clamp( roughnessFactor + hbMarkVal.y, 0.16, 0.94 );
        hbTranslucency = clamp( hbTranslucency + hbMarkVal.w, 0.0, 1.0 );
        hbOilWeight = clamp( hbOilWeight * hbMarkVal.z, 0.004, 0.65 );
        hbDamageWet = 0.0;
        hbDamageSpecOcc = 1.0;
        hbSulciVal = 0.0;
        hbDmg.heightM = 0.0;
        hbDmg.breach = 0.0;
        hbDmg.poreKeep = 1.0;
        hbDmg.skinPull = vec3( 0.0 );
        if ( uDamageCount > 0 ) {
          hbDmg = hbEvaluateDamages( vRestP, vRestN, diffuseColor.rgb, roughnessFactor, hbTranslucency, hbOilWeight, pixFoot );
          diffuseColor.rgb = hbDmg.color;
          roughnessFactor = hbDmg.rough;
          hbTranslucency = hbDmg.trans;
          hbOilWeight = hbDmg.oil;
          hbDamageSpecOcc = hbDmg.specOcc;
          hbDamageWet = hbDmg.breach * ( 1.0 - smoothstep( 0.048, 0.26, hbDmg.rough ) );
        }
        // Macro polygonal Langer skin lines (cristae & sulci cutis), radially pulled around scabs/wounds
        float macroSulciFade = ( 1.0 - smoothstep( 0.55, 1.15, length( vViewPosition ) ) )
          * ( 1.0 - smoothstep( 0.00016, 0.00032, pixFoot ) );
        float sulciKeep = poreMaskR * ( 1.0 - 0.85 * hbHandMask ) * ( 1.0 - 0.92 * hbDmg.breach ) * hbDmg.poreKeep;
        if ( macroSulciFade > 0.01 && sulciKeep > 0.02 ) {
          hbSulciVal = hbLangerSulci( vRestP + hbDmg.skinPull ) * macroSulciFade * sulciKeep;
          diffuseColor.rgb *= 1.0 - 0.042 * hbSulciVal;
          roughnessFactor = clamp( roughnessFactor + 0.055 * hbSulciVal, 0.042, 0.95 );
        }`)
      .replace('#include <normal_fragment_maps>', `hbMacroN = nonPerturbedNormal;
        #include <normal_fragment_maps>
        float pixFootN = length( fwidth( vRestP ) );
        float nearN = ( 1.0 - smoothstep( 0.85, 2.4, length( vViewPosition ) ) ) * ( 1.0 - smoothstep( 0.00018, 0.00050, pixFootN ) );
        float hMeters = 0.0;
        vec3 pulledRestP = vRestP + hbDmg.skinPull;
        if ( nearN > 0.01 ) {
          float pMode = vSkinP.w;
          if ( pMode < -0.05 ) {
            // Fine vertical vermilion lip sulci + secondary cross-creases (~75 microns physical relief)
            float lipAmt = clamp( -pMode, 0.0, 1.0 ) * nearN;
            float sulci = cgFbm( vec3( pulledRestP.x * 1450.0, pulledRestP.y * 260.0, pulledRestP.z * 420.0 ) ) - 0.5;
            float fineLip = cgNoise( vec3( pulledRestP.x * 2600.0, pulledRestP.y * 540.0, pulledRestP.z * 780.0 ) ) - 0.5;
            hMeters = ( sulci * 0.000078 + fineLip * 0.000022 ) * lipAmt;
          } else {
            // Anti-aliased physical pore cavities (~44 microns) + polygonal Langer sulci (~28 microns) + micro-grain
            float pStr = pMode * nearN;
            float bodyGrainW = 1.0 - hbHandMask;
            float poreRelief = dot( hbDmg.skinPull, hbDmg.skinPull ) > 1e-10
              ? hbCellularPores( pulledRestP * 1750.0 )
              : hbPoreVal;
            float langer = cgNoise( pulledRestP * 960.0 ) - 0.5;
            float fineCrease = ( cgFbm( vec3( pulledRestP.x * 360.0, pulledRestP.y * 860.0, pulledRestP.z * 480.0 ) ) - 0.5 ) * uAge;
            hMeters = -poreRelief * 0.000044 * pStr - hbSulciVal * 0.000028 + ( langer * ( 0.000018 + 0.000018 * uAge ) + fineCrease * 0.000042 ) * nearN * bodyGrainW;
          }
        }${handNormal}
        hMeters += hbMarkVal.x;
        if ( uDamageCount > 0 ) {
          // Breached epidermis removes intact skin pores while taut edematous wheals stretch & smooth pores.
          hMeters = hMeters * ( 1.0 - 0.85 * hbDmg.breach ) * hbDmg.poreKeep + hbDmg.heightM;
        }
        normal = hbPerturbPhysicalHeight( -vViewPosition, normal, hMeters, faceDirection );`);
  };
  mat.customProgramCacheKey = () => (isHead ? 'hb-realistic-head' : 'hb-realistic-body');
  return mat;
}

/** Attach stationary `restPos`, `restNorm`, and anatomical `skinParam` attributes to the body mesh. */
export function applyBodySkinAttributes(geometry, handBones) {
  const pos = geometry.getAttribute('position');
  const norm = geometry.getAttribute('normal');
  const si = geometry.getAttribute('skinIndex');
  const sw = geometry.getAttribute('skinWeight');
  const n = pos.count;
  const restPos = new Float32Array(pos.array);
  const restNorm = new Float32Array(n * 4);
  const skinParam = new Float32Array(n * 4);

  for (let i = 0; i < n; i++) {
    const x = pos.getX(i), y = pos.getY(i);
    if (norm) {
      restNorm[i * 4] = norm.getX(i);
      restNorm[i * 4 + 1] = norm.getY(i);
      restNorm[i * 4 + 2] = norm.getZ(i);
    } else {
      restNorm[i * 4 + 2] = 1;
    }
    restNorm[i * 4 + 3] = 0;
    let hand = 0;
    if (si && sw) {
      for (let k = 0; k < 4; k++) {
        if (handBones.includes(si.array[i * 4 + k])) hand += sw.array[i * 4 + k];
      }
    }
    // Slight sheen over clavicles / shoulders & hands; higher translucency in fingers
    const shoulderSheen = smoothstep(1.24, 1.38, y) * (1 - smoothstep(0.18, 0.26, Math.abs(x)));
    const rough = 0.61 - 0.07 * shoulderSheen + 0.04 * hand;
    const trans = 0.16 + 0.26 * hand + 0.05 * shoulderSheen;
    const oil = 0.11 + 0.08 * shoulderSheen;
    const pores = 0.22 + 0.15 * shoulderSheen + 0.18 * hand;
    skinParam[i * 4] = rough;
    skinParam[i * 4 + 1] = trans;
    skinParam[i * 4 + 2] = oil;
    skinParam[i * 4 + 3] = pores;
  }
  geometry.setAttribute('restPos', new THREE.BufferAttribute(restPos, 3));
  geometry.setAttribute('restNorm', new THREE.BufferAttribute(restNorm, 4));
  geometry.setAttribute('skinParam', new THREE.BufferAttribute(skinParam, 4));
}

function minDistToCurve(px, py, pz, curve) {
  let best = Infinity;
  for (let i = 0; i < curve.length; i++) {
    const q = curve[i];
    const d = (px - q[0]) ** 2 + (py - q[1]) ** 2 + (pz - q[2]) ** 2;
    if (d < best) best = d;
  }
  return Math.sqrt(best);
}

/**
 * Paint physiological facial color zones (redder cheeks/nose/ears, cooler jaw, darker eye sockets,
 * golden forehead, philtrum & commissure shadows, darker satin-matte upper lip vs glossy lower lip,
 * brow under-arch shadow, scalp follicle roots & skin-toned part line) AND build `restPos` +
 * `skinParam` (roughness, translucency, dual-lobe oil, pore/lip-crease weights) on the head mesh.
 */
export function paintFace(people, facePart, geometry, params, skinColor, apertures, landmarks = null) {
  const colour = geometry.getAttribute('color');
  const pos = geometry.getAttribute('position');
  const idx = facePart.indices;
  const source = facePart.source;
  const n = source.length;
  const lipsSet = (people.lips ??= new Set(people.rig.lips));
  const female = params.sex === 'female';

  const restPos = new Float32Array(pos.array);
  const normAttr = geometry.getAttribute('normal');
  const restNorm = new Float32Array(n * 4);
  const skinParam = new Float32Array(n * 4);
  const creaseCoord = new Float32Array(n * 4);

  // 1-ring crisp vermilion border detection (no blurry multi-ring bleed)
  const isLip = new Uint8Array(n);
  for (let i = 0; i < n; i++) if (lipsSet.has(source[i])) isLip[i] = 1;
  const hasNonLipNb = new Uint8Array(n);
  for (let t = 0; t < idx.length; t += 3) {
    const a = idx[t], b = idx[t + 1], c = idx[t + 2];
    const la = isLip[a], lb = isLip[b], lc = isLip[c];
    if ((la || lb || lc) && !(la && lb && lc)) {
      if (la) hasNonLipNb[a] = 1;
      if (lb) hasNonLipNb[b] = 1;
      if (lc) hasNonLipNb[c] = 1;
    }
  }

  let mouthX = 0, mouthY = 0, lipPeakZ = -9, lipMinX = 9, lipMaxX = -9, lipCount = 0;
  for (let i = 0; i < n; i++) {
    if (!isLip[i]) continue;
    const lx = pos.getX(i), ly = pos.getY(i), lz = pos.getZ(i);
    mouthX += lx; mouthY += ly;
    if (lz > lipPeakZ) lipPeakZ = lz;
    if (lx < lipMinX) lipMinX = lx;
    if (lx > lipMaxX) lipMaxX = lx;
    lipCount++;
  }
  if (lipCount > 0) { mouthX /= lipCount; mouthY /= lipCount; }
  const mouthHalfW = Math.max(0.019, 0.5 * (lipMaxX - lipMinX));

  const tintLin = params.lipTint ? new THREE.Color(params.lipTint).toArray() : [0.46, 0.125, 0.14];
  const baseLipStr = params.lipTint ? 0.68 : (female ? 0.42 : 0.25);
  const sr = Math.max(0.02, skinColor[0]);
  const sg = Math.max(0.02, skinColor[1]);
  const sb = Math.max(0.02, skinColor[2]);

  const eyeL = apertures.find((e) => e.side > 0);
  const eyeR = apertures.find((e) => e.side < 0);
  const eyeY = eyeL && eyeR ? 0.5 * (eyeL.center[1] + eyeR.center[1]) : mouthY + 0.070;
  const eyeZ = eyeL && eyeR ? 0.5 * (eyeL.center[2] + eyeR.center[2]) : lipPeakZ - 0.02;
  const xMid = eyeL && eyeR ? 0.5 * (eyeL.center[0] + eyeR.center[0]) : mouthX;
  const s = (eyeY - mouthY) / 0.070 || 1;

  const PAll = people.lastRestPositions;
  const nosePt = landmarks?.nose ?? [xMid, mouthY + 0.036 * s, lipPeakZ + 0.011 * s];
  const chinY = landmarks?.chinY ?? (mouthY - 0.044 * s);
  const chinZ = landmarks?.chinZ ?? (lipPeakZ - 0.016 * s);
  const earL = landmarks?.earL ?? [xMid + 0.082 * s, eyeY - 0.011 * s, eyeZ - 0.105 * s];
  const earR = landmarks?.earR ?? [xMid - 0.082 * s, eyeY - 0.011 * s, eyeZ - 0.105 * s];
  const earZ = 0.5 * (earL[2] + earR[2]);
  const H = landmarks?.H ?? (0.223 * s);
  const kHead = H / 0.235;
  void PAll;

  const styleKey = params.hair?.style ?? 'long';
  const style = HAIR_STYLES[styleKey] || HAIR_STYLES.crop;
  const hairCol = calmHair(new THREE.Color(params.hair?.rootColor || params.hair?.color || '#1d1512').toArray());
  const browCol = calmHair(new THREE.Color(params.hair?.browColor || params.hair?.rootColor || params.hair?.color || '#241a15').toArray());
  const seed = params.seed ?? 55;
  const asym = seed % 2 === 0 ? -1 : 1;

  for (let i = 0; i < n; i++) {
    const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
    let r = colour.getX(i), g = colour.getY(i), b = colour.getZ(i);
    const dx = x - xMid, adx = Math.abs(dx), side = dx >= 0 ? 1 : -1;

    // Default facial skin parameters: matte-velvet cheek baseline
    let rough = 0.63;
    let trans = 0.22;
    let oil = 0.10;
    let micro = 0.45; // pore relief strength
    let lidSD = 16.0, lidMask = 0.0;
    let mouthSD = 16.0, mouthMask = 0.0;
    // Continuous signed distances for sub-pixel eyelid fold & oral fissure (evaluated everywhere so
    // adjacent vertices never jump from -16 to +16 across a bounding-box boundary!)
    const nearEye = apertures.find((e) => Math.sign(x - xMid) === e.side) ?? apertures[0];
    if (nearEye && nearEye.upper.length) {
      const u = clamp(((x - nearEye.upper[0][0]) * nearEye.side) / Math.max(1e-4, nearEye.width), 0, 1);
      const upPt = sampleCurve(nearEye.upper, u);
      const dyCrease = y - (upPt[1] + 0.0050 * s);
      lidSD = clamp(dyCrease / (0.00095 * s), -16.0, 16.0);
      lidMask = Math.sin(Math.PI * clamp(u, 0, 1))
        * smoothstep(0.0, 0.12, u)
        * gauss(dyCrease, 0.0038 * s)
        * smoothstep(nearEye.frontZ - 0.0045 * s, nearEye.frontZ - 0.0008 * s, z);
    }
    {
      const mx0 = x - mouthX, amx0 = Math.abs(mx0);
      const cornerLift0 = (mx0 >= 0 ? 1 : -1) === asym
        ? 0.00145 * s * smoothstep(0.006 * s, mouthHalfW * 1.15, amx0)
        : -0.00035 * s * smoothstep(0.006 * s, mouthHalfW * 1.15, amx0);
      const seamY0 = mouthY + cornerLift0;
      const dyMouth = y - seamY0;
      const barrelZ0 = lipPeakZ - 0.014 * s * Math.min(1.6, (amx0 / mouthHalfW) ** 2);
      mouthSD = clamp(dyMouth / (0.00062 * s), -16.0, 16.0);
      mouthMask = smoothstep(barrelZ0 - 0.0055 * s, barrelZ0 - 0.0008 * s, z)
        * (1 - smoothstep(mouthHalfW * 0.94, mouthHalfW * 1.14, amx0))
        * gauss(dyMouth, 0.0032 * s);
    }

    const frontMask = smoothstep(earZ + 0.015 * s, eyeZ - 0.010 * s, z);

    // -----------------------------------------------------------------------
    // 1. PHYSIOLOGICAL FACIAL COLOR ZONES & ROUGHNESS / TRANSLUCENCY MAPS
    // -----------------------------------------------------------------------
    // A. Upper Forehead Zone: slightly golden-warm & oilier T-zone sheen
    const wForehead = smoothstep(eyeY + 0.018 * s, eyeY + 0.045 * s, y)
      * (1 - smoothstep(eyeY + 0.056 * s, eyeY + 0.072 * s, y))
      * gauss(dx, 0.046 * s) * frontMask;
    if (wForehead > 0.005) {
      r *= 1 + 0.024 * wForehead;
      g *= 1 + 0.010 * wForehead;
      b *= 1 - 0.026 * wForehead;
      const tZoneF = wForehead * gauss(dx, 0.032 * s);
      rough -= 0.21 * tZoneF;
      oil += 0.18 * tZoneF;
      micro = Math.max(micro, 0.72 * tZoneF);
    }

    // B. Nose Zone (bridge, tip, alar wings & nostrils): redder vascularity, oily tip, high SSS!
    const dNoseTip = Math.hypot(dx / (0.018 * s), (y - nosePt[1]) / (0.015 * s), (z - nosePt[2]) / (0.022 * s));
    const wNoseTip = Math.exp(-0.5 * dNoseTip * dNoseTip);
    const wNoseBridge = gauss(dx, 0.010 * s)
      * smoothstep(nosePt[1] - 0.004 * s, nosePt[1] + 0.010 * s, y)
      * (1 - smoothstep(eyeY - 0.004 * s, eyeY + 0.014 * s, y)) * frontMask;
    if (wNoseTip > 0.005 || wNoseBridge > 0.005) {
      const wRed = wNoseTip + 0.45 * wNoseBridge;
      r *= 1 + 0.052 * wRed;
      g *= 1 - 0.068 * wRed;
      b *= 1 - 0.062 * wRed;
      const wOil = Math.max(wNoseTip, 0.85 * wNoseBridge);
      rough -= 0.26 * wOil;
      oil += 0.25 * wOil;
      trans = Math.max(trans, 0.22 + 0.64 * wNoseTip);
      micro = Math.max(micro, 0.95 * wOil);
    }
    // Alar crease shadow & vascular redness around nostrils
    const wAlar = gauss(adx - 0.016 * s, 0.0045 * s) * gauss(y - (nosePt[1] - 0.004 * s), 0.006 * s) * frontMask;
    if (wAlar > 0.005) {
      r *= 1 - 0.03 * wAlar;
      g *= 1 - 0.13 * wAlar;
      b *= 1 - 0.14 * wAlar;
      rough -= 0.14 * wAlar;
      oil += 0.14 * wAlar;
      trans = Math.max(trans, 0.72 * wAlar);
    }

    // C. Malar / Cheek Vascular Zone: warm rosy flush & matte-velvet cheek roughness + pores
    const blushY = eyeY - (0.026 - 0.006 * clamp((adx - 0.034 * s) / (0.020 * s), 0, 1)) * s;
    const wCheek = gauss(adx - 0.041 * s, 0.016 * s) * gauss(y - blushY, 0.0125 * s) * frontMask;
    if (wCheek > 0.005) {
      const str = female ? 1.0 : 0.62;
      r *= 1 + 0.050 * str * wCheek;
      g *= 1 - 0.088 * str * wCheek;
      b *= 1 - 0.078 * str * wCheek;
      // Cheeks are drier / more matte than forehead & nose, with clear medial cheek pores
      rough = mix(rough, 0.68, 0.65 * wCheek);
      oil = mix(oil, 0.07, 0.65 * wCheek);
    }
    // Medial paranasal cheek pores
    const wMedialPore = gauss(adx - 0.024 * s, 0.012 * s) * gauss(y - (eyeY - 0.022 * s), 0.014 * s) * frontMask;
    micro = Math.max(micro, 0.88 * wMedialPore);

    // D. Cooler Lower Face / Jaw / Perioral Zone (olive-cool desaturation breaks mannequin uniformity)
    const wJawCool = smoothstep(chinY - 0.015 * s, chinY + 0.008 * s, y)
      * (1 - smoothstep(mouthY + 0.004 * s, mouthY + 0.028 * s, y))
      * frontMask;
    const wChinWarm = gauss(dx, 0.013 * s) * gauss(y - (chinY + 0.011 * s), 0.009 * s) * frontMask;
    if (wJawCool > 0.005) {
      const cool = wJawCool * (1 - 0.65 * wChinWarm);
      r *= 1 - 0.036 * cool;
      g *= 1 - 0.008 * cool;
      b *= 1 + 0.024 * cool;
      rough = mix(rough, 0.66, 0.45 * cool);
    }
    if (wChinWarm > 0.005) {
      r *= 1 + 0.028 * wChinWarm;
      g *= 1 - 0.038 * wChinWarm;
      b *= 1 - 0.032 * wChinWarm;
      rough -= 0.12 * wChinWarm;
      oil += 0.10 * wChinWarm;
      micro = Math.max(micro, 0.68 * wChinWarm);
    }

    // Sub-malar contour & subtle nasolabial / mentolabial depth
    const wContour = gauss(adx - 0.050 * s, 0.015 * s) * gauss(y - (mouthY + 0.005 * s), 0.014 * s) * frontMask;
    if (wContour > 0.005) {
      r *= 1 - 0.035 * wContour;
      g *= 1 - 0.055 * wContour;
      b *= 1 - 0.060 * wContour;
    }

    // E. Ears: redder vascularity, concha occlusion & strong back-lit SSS translucency
    if (adx > 0.064 * s && Math.abs(y - earL[1]) < 0.038 * s && Math.abs(z - earZ) < 0.030 * s) {
      const earRef = side > 0 ? earL : earR;
      const dEar = Math.hypot((y - earRef[1]) / (0.030 * s), (z - earRef[2]) / (0.019 * s));
      const wEar = clamp(1.25 - dEar * 0.75, 0, 1) * smoothstep(0.064 * s, 0.072 * s, adx);
      const wConcha = gauss(y - (earRef[1] - 0.002 * s), 0.009 * s) * gauss(z - (earRef[2] + 0.001 * s), 0.006 * s);
      r *= (1 + 0.065 * wEar) * (1 - 0.18 * wConcha);
      g *= (1 - 0.085 * wEar) * (1 - 0.24 * wConcha);
      b *= (1 - 0.080 * wEar) * (1 - 0.25 * wConcha);
      trans = Math.max(trans, 0.96 * wEar);
      rough = mix(rough, 0.48, 0.5 * wEar);
    }

    // F. Darker Periorbital Eye Sockets, Tear Trough, Lid Crease & Moist Lid Rims
    for (const eye of apertures) {
      const ex = x - eye.center[0], ey = y - eye.center[1], ez = z - eye.center[2];
      if (Math.abs(ex) > 0.028 * s || Math.abs(ey) > 0.022 * s || ez < -0.014 * s) continue;

      // Thin vascular orbital socket shading (slightly darker warm plum-taupe, stronger medially)
      const dOrb = Math.hypot(ex / (0.0175 * s), (ey - 0.001 * s) / (0.0125 * s));
      const medial = 0.65 + 0.55 * smoothstep(0.004 * s, -0.013 * s, ex * eye.side);
      const wSocket = Math.exp(-0.5 * dOrb * dOrb) * medial * smoothstep(-0.012 * s, -0.001 * s, ez);
      if (wSocket > 0.005) {
        r *= 1 - 0.085 * wSocket;
        g *= 1 - 0.135 * wSocket;
        b *= 1 - 0.118 * wSocket;
        trans = Math.max(trans, 0.44 * wSocket);
        micro = Math.min(micro, mix(micro, 0.18, wSocket));
      }

      if (!eye.upper.length) continue;
      const dUp = minDistToCurve(x, y, z, eye.upper);
      const wRoot = (1 - smoothstep(0.0009 * s, 0.0034 * s, dUp))
        * smoothstep(eye.center[1] - 0.003 * s, eye.center[1] + 0.0006 * s, y);
      if (wRoot > 0.005) {
        r *= 1 - 0.19 * wRoot;
        g *= 1 - 0.24 * wRoot;
        b *= 1 - 0.26 * wRoot;
        rough = mix(rough, 0.28, wRoot);
        oil = Math.max(oil, 0.26 * wRoot);
      }

      // Supratarsal eyelid fold crease shadow (~5.0 mm above upper lid margin)
      const u = clamp(((x - eye.upper[0][0]) * eye.side) / Math.max(1e-4, eye.width), 0, 1);
      const upPt = sampleCurve(eye.upper, u);
      const dyCrease = y - (upPt[1] + 0.0050 * s);
      const spanMask = Math.sin(Math.PI * clamp(u, 0, 1)) * smoothstep(0.0, 0.12, u)
        * smoothstep(eye.frontZ - 0.0045 * s, eye.frontZ - 0.0008 * s, z);
      const wCrease = gauss(dyCrease, 0.00145 * s) * spanMask;
      if (wCrease > 0.005) {
        r *= 1 - 0.18 * wCrease;
        g *= 1 - 0.23 * wCrease;
        b *= 1 - 0.24 * wCrease;
      }

      // Lower lid waterline sheen & subtle outer lashline + infraorbital crease under-shadow
      if (eye.lower.length) {
        const dLo = minDistToCurve(x, y, z, eye.lower);
        const uLo = clamp(((x - eye.lower[0][0]) * eye.side) / Math.max(1e-4, eye.width), 0, 1);
        const loPt = sampleCurve(eye.lower, uLo);
        const wRim = 1 - smoothstep(0.0005 * s, 0.0022 * s, dLo);
        if (wRim > 0.005) {
          // Moist pinkish waterline rim + outer lash definition
          const outer = smoothstep(0.32, 0.88, uLo);
          r *= (1 + 0.04 * (1 - outer) * wRim) * (1 - 0.11 * outer * wRim);
          g *= 1 - 0.12 * wRim;
          b *= 1 - 0.12 * wRim;
          rough = mix(rough, 0.26, wRim);
          oil = Math.max(oil, 0.28 * wRim);
        }
        // Subtle shadow crease under the lower-lid tarsal bulge (~5.8 mm below lower lid)
        const wAegyo = gauss(y - (loPt[1] - 0.0058 * s), 0.0016 * s) * Math.sin(Math.PI * uLo) * 0.82;
        if (wAegyo > 0.005) {
          r *= 1 - 0.075 * wAegyo;
          g *= 1 - 0.105 * wAegyo;
          b *= 1 - 0.098 * wAegyo;
        }
      }
    }

    // -----------------------------------------------------------------------
    // 2. PHILTRUM SHADOW, ORAL CORNERS & ANATOMICAL LIPS
    // -----------------------------------------------------------------------
    const mx = x - mouthX, amx = Math.abs(mx);
    if (y > mouthY - 0.016 * s && y < nosePt[1] && amx < 0.036 * s && z > lipPeakZ - 0.024 * s) {
      const cornerLiftAtX = (mx >= 0 ? 1 : -1) === asym
        ? 0.00145 * s * smoothstep(0.006 * s, mouthHalfW * 1.15, amx)
        : -0.00035 * s * smoothstep(0.006 * s, mouthHalfW * 1.15, amx);
      const seamYHere = mouthY + cornerLiftAtX;

      // Philtrum central dimple shadow + subnasale base shadow (tracks Cupid's bow -> columella)
      if (y > mouthY + 0.0055 * s && y < nosePt[1] - 0.002 * s) {
        const uP = clamp((y - (mouthY + 0.006 * s)) / Math.max(0.008 * s, nosePt[1] - 0.004 * s - (mouthY + 0.006 * s)), 0, 1);
        const philDx = Math.abs(x - mix(mouthX, nosePt[0], uP));
        const wPhil = gauss(philDx, 0.0024 * s) * smoothstep(mouthY + 0.0055 * s, mouthY + 0.0105 * s, y)
          * (1 - smoothstep(nosePt[1] - 0.006 * s, nosePt[1] - 0.001 * s, y));
        const wSubNasal = gauss(Math.abs(x - nosePt[0]), 0.0095 * s) * gauss(y - (nosePt[1] - 0.005 * s), 0.0034 * s);
        const sh = 0.135 * wPhil + 0.165 * wSubNasal;
        r *= 1 - 0.82 * sh;
        g *= 1 - 1.06 * sh;
        b *= 1 - 1.12 * sh;
        // Philtrum groove below subnasale is a matte micro-cavity (never sweaty white glints, while preserving nose-tip oil!)
        const wMattePhil = wPhil * (1 - smoothstep(nosePt[1] - 0.009 * s, nosePt[1] - 0.005 * s, y));
        rough = mix(rough, 0.72, 0.65 * wMattePhil);
        oil *= 1 - 0.75 * wMattePhil;
      }
      // Defined dark oral corner (commissure) pockets
      const dComm = Math.hypot((amx - mouthHalfW * 0.96) / (0.0038 * s), (y - seamYHere) / (0.0030 * s));
      const wComm = Math.exp(-0.5 * dComm * dComm);
      if (wComm > 0.005) {
        r *= 1 - 0.25 * wComm;
        g *= 1 - 0.33 * wComm;
        b *= 1 - 0.34 * wComm;
        rough = mix(rough, 0.74, 0.7 * wComm);
        oil *= 1 - 0.8 * wComm;
      }
      // Mentolabial hollow shadow beneath lower lip
      const wMento = gauss(amx, 0.0125 * s) * gauss(y - (mouthY - 0.0115 * s), 0.0036 * s);
      if (wMento > 0.005) {
        r *= 1 - 0.075 * wMento;
        g *= 1 - 0.095 * wMento;
        b *= 1 - 0.098 * wMento;
      }
    }

    // Crisp vermilion lip color + upper-lip darker/less-glossy vs lower-lip brighter/glossy
    if (isLip[i]) {
      // Sharp vermilion border (0.88 at border vertex, 1.0 inside — crisp, never airbrushed)
      const lipW = hasNonLipNb[i] ? 0.88 : 1.0;
      const k = baseLipStr * lipW;
      const tr = skinColor[0] * (1 - k) + tintLin[0] * k;
      const tg = skinColor[1] * (1 - k) + tintLin[1] * k;
      const tb = skinColor[2] * (1 - k) + tintLin[2] * k;
      let mr = tr / sr, mg = tg / sg, mb = tb / sb;

      const isUpper = smoothstep(mouthY - 0.0002 * s, mouthY + 0.0020 * s, y);
      // Upper lip distinctly darker (~18% darker overhang)
      const upperShade = 1 - 0.18 * isUpper;
      // Recessed parting seam shadow
      const nearSeam = 1 - smoothstep(0.0006 * s, 0.0022 * s, Math.abs(y - mouthY));
      const recessed = smoothstep(lipPeakZ - 0.0006 * s, lipPeakZ - 0.0038 * s, z);
      const seamShade = 1 - 0.26 * nearSeam * (0.45 + 0.55 * recessed);
      // Lower lip center fuller & catches the light
      const lowerCenter = (1 - isUpper) * (1 - nearSeam)
        * (1 - smoothstep(0.005 * s, 0.014 * s, amx));
      const lipShade = upperShade * seamShade * (1 + 0.085 * lowerCenter);

      mr *= lipShade; mg *= lipShade; mb *= lipShade;
      r *= mr; g *= mg; b *= mb;

      // Upper lip satin-matte (roughness ~0.50, low oil); lower lip glossy & moist (roughness ~0.24, higher oil)
      rough = mix(0.24, 0.50, isUpper) + (hasNonLipNb[i] ? 0.06 : 0);
      oil = mix(0.44, 0.14, isUpper);
      trans = 0.58;
      // Negative skinParam.w triggers directional vertical lip sulcus wrinkles in shader
      micro = hasNonLipNb[i] ? -0.35 : -0.85;
    }

    // -----------------------------------------------------------------------
    // 3. EYEBROW UNDER-ARCH DERMAL SHADOW (soft at inner edge, darker underneath arch)
    // -----------------------------------------------------------------------
    for (const eye of apertures) {
      const ex = (x - eye.center[0]) * eye.side;
      const uB = (ex + 0.0155 * s) / (0.046 * s);
      if (uB > -0.02 && uB < 1.04 && z > eye.center[2] - 0.008 * s) {
        const asymLift = 0.00165 * s * (eye.side * asym) * gauss(uB - 0.62, 0.25) + 0.00085 * s * gauss(uB - 0.12, 0.15);
        const archY = eye.center[1] + (0.0150 + 0.0054 * Math.sin(Math.PI * Math.min(1, Math.max(0, uB) * 0.80))
          - 0.0026 * Math.max(0, (uB - 0.64) / 0.36) ** 1.3) * s + asymLift;
        // Soft natural follicle transition at inner edge, peaking through the lower arch ("darker underneath")
        const densityU = (0.24 + 0.76 * smoothstep(0.02, 0.40, uB)) * (1 - 0.32 * smoothstep(0.76, 1.04, uB));
        const wUnderBrow = gauss(y - (archY - 0.0008 * s), 0.0029 * s) * densityU;
        if (wUnderBrow > 0.005) {
          const c = 0.28 * wUnderBrow;
          r = mix(r, (browCol[0] * 0.78) / sr, c);
          g = mix(g, (browCol[1] * 0.74) / sg, c);
          b = mix(b, (browCol[2] * 0.70) / sb, c);
        }
      }
    }

    // -----------------------------------------------------------------------
    // 4. SCALP FOLLICLE ROOT SHADING + NATURAL SKIN-TONED PART LINE
    // -----------------------------------------------------------------------
    if (landmarks && style.scalp && !style.scalp.bald && y > eyeY - 0.06 * s) {
      const hl = realisticHairlineField(style.scalp, x, y, z, landmarks, kHead, female);
      if (hl > 0.05) {
        const partX = partLineAt(landmarks, kHead, seed, z, style.groom?.part);
        const distPart = Math.abs(x - partX);
        const inPartArea = y > eyeY + 0.042 * s && z > landmarks.center[2] - 0.045 * kHead;
        // Delicate ~1.9 mm natural scalp part line (subtle skin peek, never a wide glowing bald stripe!)
        const partKeepSkin = inPartArea ? (1 - smoothstep(0.0006 * kHead, 0.0022 * kHead, distPart)) : 0;
        const n1 = noise3(x * 160, y * 160, z * 160);
        // Smooth forehead-hairline feathering (avoids coarse jagged vertex-color stair-steps on the forehead)
        const rootCov = smoothstep(0.28, 1.35, hl + (n1 - 0.5) * 0.14)
          * (1 - 0.84 * partKeepSkin);
        if (rootCov > 0.005) {
          const rootTone = 0.26 + 0.14 * n1;
          r = mix(r, (hairCol[0] * rootTone) / sr, rootCov * 0.90);
          g = mix(g, (hairCol[1] * rootTone) / sg, rootCov * 0.90);
          b = mix(b, (hairCol[2] * rootTone) / sb, rootCov * 0.90);
          rough = mix(rough, 0.84, rootCov);
          oil *= 1 - 0.85 * rootCov;
        }
      }
    }

    // -----------------------------------------------------------------------
    // 5. NECK SUPRASTERNAL NOTCH, SCM CONTOUR & JAW UNDER-SHADOW
    // -----------------------------------------------------------------------
    if (y < chinY + 0.005 * s && z > earZ) {
      const wUnderChin = gauss(y - (chinY - 0.010 * s), 0.008 * s) * gauss(dx, 0.028 * s)
        * smoothstep(chinZ - 0.045 * s, chinZ - 0.012 * s, z);
      const dNotchAO = Math.hypot(dx / (0.009 * s), (y - (chinY - 0.090 * s)) / (0.014 * s));
      const wNotchAO = dNotchAO < 2.5 ? Math.exp(-0.5 * dNotchAO * dNotchAO) : 0;
      const shNeck = 0.055 * wUnderChin + 0.085 * wNotchAO;
      if (shNeck > 0.003) {
        r *= 1 - 0.85 * shNeck;
        g *= 1 - 1.05 * shNeck;
        b *= 1 - 1.08 * shNeck;
      }
    }

    colour.setXYZ(i, r, g, b);
    skinParam[i * 4] = clamp(rough, 0.16, 0.90);
    skinParam[i * 4 + 1] = clamp(trans, 0.05, 1.0);
    skinParam[i * 4 + 2] = clamp(oil, 0.03, 0.60);
    skinParam[i * 4 + 3] = micro;
    creaseCoord[i * 4] = lidSD;
    creaseCoord[i * 4 + 1] = lidMask;
    creaseCoord[i * 4 + 2] = mouthSD;
    creaseCoord[i * 4 + 3] = mouthMask;
  }

  // Build +Z outer-face triangle table so `restNorm.w` marks hidden inner oral/conjunctival pockets
  const yMouthLo = mouthY - 0.048 * s;
  const yFaceHi = eyeY + 0.08 * s;
  const outerFaceTris = [];
  for (let t = 0; t < idx.length; t += 3) {
    const a = idx[t], b = idx[t + 1], c = idx[t + 2];
    const ay = pos.getY(a), by = pos.getY(b), cy = pos.getY(c);
    if (Math.max(ay, by, cy) < yMouthLo || Math.min(ay, by, cy) > yFaceHi) continue;
    const az = pos.getZ(a), bz = pos.getZ(b), cz = pos.getZ(c);
    if (Math.max(az, bz, cz) < eyeZ - 0.025) continue;
    const ax = pos.getX(a), bx = pos.getX(b), cx = pos.getX(c);
    if (Math.min(Math.abs(ax - xMid), Math.abs(bx - xMid), Math.abs(cx - xMid)) > 0.066 * s) continue;
    outerFaceTris.push([
      ax, ay, az, bx, by, bz, cx, cy, cz,
      Math.min(ax, bx, cx), Math.max(ax, bx, cx),
      Math.min(ay, by, cy), Math.max(ay, by, cy),
    ]);
  }
  for (let i = 0; i < n; i++) {
    if (normAttr) {
      restNorm[i * 4] = normAttr.getX(i);
      restNorm[i * 4 + 1] = normAttr.getY(i);
      restNorm[i * 4 + 2] = normAttr.getZ(i);
    } else {
      restNorm[i * 4 + 2] = 1;
    }
    let innerCavity = 0;
    if (!isLip[i]) {
      const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
      if (y >= yMouthLo && y <= yFaceHi && Math.abs(x - xMid) <= 0.056 * s && z > eyeZ - 0.04) {
        let bestZ = -9;
        for (let k = 0; k < outerFaceTris.length; k++) {
          const tr = outerFaceTris[k];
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
        if (bestZ > -1 && bestZ - z > 0.0026 * s) innerCavity = 1;
      }
    }
    restNorm[i * 4 + 3] = innerCavity;
  }

  colour.needsUpdate = true;
  geometry.setAttribute('restPos', new THREE.BufferAttribute(restPos, 3));
  geometry.setAttribute('restNorm', new THREE.BufferAttribute(restNorm, 4));
  geometry.setAttribute('skinParam', new THREE.BufferAttribute(skinParam, 4));
  geometry.setAttribute('creaseCoord', new THREE.BufferAttribute(creaseCoord, 4));
}

// ---------------------------------------------------------------------------
// Multi-Layer Realistic Eyes:
//   1. Sclera + Concave Fibrous Iris (radial fibers, crypts, collarette, limbus,
//      branching episcleral veins, slight medial/lateral corner yellowing)
//   2. Separate Glossy Convex Cornea Dome (ior 1.376, crisp scene catchlight)
//   3. Upper-Lid Contact Shadow Shell + Wet Lower-Lid Tear Meniscus + Pink Caruncle
// ---------------------------------------------------------------------------

const EYE_TEX_SIZE = 512;
const EYE_LIMBUS_UV = 0.30;
const _eyeTextures = new Map();
let _sharedEyeField = null;

const SRGB_LUT = Uint8Array.from({ length: 4097 }, (_, i) => {
  const x = i / 4096;
  return Math.round((x <= 0.0031308 ? x * 12.92 : 1.055 * (x ** (1 / 2.4)) - 0.055) * 255);
});
const linToSrgbByte = (v) => SRGB_LUT[(clamp(v, 0, 1) * 4096 + 0.5) | 0];

function getEyeField() {
  if (_sharedEyeField) return _sharedEyeField;
  const S = EYE_TEX_SIZE, n = S * S;
  const f = {
    t: new Float32Array(n),
    cosA: new Float32Array(n),
    sinA: new Float32Array(n),
    fiber: new Float32Array(n),
    crypt: new Float32Array(n),
    ringJit: new Float32Array(n),
    vein: new Float32Array(n),
    mottle: new Float32Array(n),
  };
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      const u = (x + 0.5) / S - 0.5;
      const v = (y + 0.5) / S - 0.5;
      const o = y * S + x;
      const r = Math.hypot(u, v);
      const ca = u / (r || 1), sa = v / (r || 1);
      const t = r / EYE_LIMBUS_UV;
      f.t[o] = t;
      f.cosA[o] = ca;
      f.sinA[o] = sa;
      if (t < 1.15) {
        // Wavy multi-frequency radial iris stroma collagen fibers + crypt lacunae
        const warp = 0.32 * (noise3(ca * 3.4, sa * 3.4, t * 2.8) - 0.5);
        const cw = ca - sa * warp, sw = sa + ca * warp;
        const f1 = noise3(cw * 28, sw * 28, t * 2.0);
        const f2 = noise3(cw * 64 + 7.3, sw * 64, t * 3.4);
        const f3 = noise3(cw * 112 + 19.1, sw * 112, t * 4.5);
        const cr = smoothstep(0.60, 0.82, noise3(cw * 10 + 3.1, sw * 10, t * 6.5))
          * smoothstep(0.34, 0.52, t) * (1 - smoothstep(0.80, 0.96, t));
        f.fiber[o] = clamp(0.28 + 0.72 * f1 + 0.48 * (f2 - 0.5) + 0.26 * (f3 - 0.5), 0.05, 1.5);
        f.crypt[o] = cr;
        f.ringJit[o] = (noise3(ca * 6 + 11.2, sa * 6, 2.1) - 0.5) * 0.14;
      }
      if (t > 0.92) {
        // Branching fine red episcleral veins concentrated toward medial & lateral horizontal corners
        const q1 = Math.abs(noise3(ca * 7.5 + t * 0.85, sa * 7.5, t * 1.9) - 0.5) * 2;
        const q2 = Math.abs(noise3(ca * 17.0 - t * 1.1, sa * 17.0 + 5.2, t * 2.9) - 0.5) * 2;
        const cornerBias = 0.20 + 0.80 * (ca * ca);
        f.vein[o] = ((1 - smoothstep(0, 0.058, q1)) * 0.78 + (1 - smoothstep(0, 0.068, q2)) * 0.45)
          * smoothstep(1.06, 1.52, t) * cornerBias;
        f.mottle[o] = noise3(u * 14 + 3.3, v * 14, 1.7);
      }
    }
  }
  return (_sharedEyeField = f);
}

export function createRealisticEyeTexture(hex, pupilRatio = 0.31) {
  const key = `${hex}:${pupilRatio.toFixed(2)}`.toLowerCase();
  if (_eyeTextures.has(key)) return _eyeTextures.get(key);

  const F = getEyeField(), S = EYE_TEX_SIZE;
  const data = new Uint8Array(S * S * 4);
  const c = new THREE.Color(hex);
  const lum = 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;
  // Preserve authentic deep espresso-brown eyes when a dark hex is requested, while still lifting
  // mid/light brown irises so stroma fibers read clearly under directional lighting.
  const darkT = smoothstep(0.007, 0.045, lum);
  const targetLum = mix(0.030, 0.115, darkT);
  const gain = clamp(targetLum / Math.max(0.008, lum), 1.25, 3.0);
  const base = [c.r * gain, c.g * gain, c.b * gain];
  const collWarm = mix(0.18, 1.0, darkT);
  const collaretteCol = [
    base[0] * mix(1.32, 1.48, darkT) + 0.065 * collWarm,
    base[1] * mix(1.06, 1.12, darkT) + 0.028 * collWarm,
    base[2] * mix(0.68, 0.62, darkT) + 0.006 * collWarm,
  ];

  const out = [0, 0, 0], scl = [0, 0, 0];
  for (let o = 0; o < S * S; o++) {
    const t = F.t[o], ca = F.cosA[o];
    const far = smoothstep(1.02, 1.65, t);
    // Slight physiological yellowing / warm ivory pinguecula tint near horizontal medial/lateral corners
    const cornerYellow = smoothstep(1.04, 1.48, t) * (ca * ca) * (0.65 + 0.35 * F.mottle[o]);
    const vein = F.vein[o] * 0.42;

    scl[0] = (0.70 - 0.04 * far + 0.035 * cornerYellow) * (1 - vein * 0.12);
    scl[1] = (0.665 - 0.09 * far + 0.018 * cornerYellow) * (1 - vein * 0.74);
    scl[2] = (0.635 - 0.12 * far - 0.058 * cornerYellow) * (1 - vein * 0.80);

    if (t < 1.10) {
      const k = clamp((t - pupilRatio) / (1 - pupilRatio), 0, 1);
      const colRing = Math.exp(-(((k - 0.24 - F.ringJit[o]) / 0.16) ** 2));
      const limbalDark = (1 - 0.76 * smoothstep(0.74, 0.99, t)) * (0.65 + 0.35 * smoothstep(0, 0.08, k));
      const pupilOpen = smoothstep(pupilRatio - 0.022, pupilRatio + 0.028, t);
      const limbusBlend = smoothstep(0.93, 1.07, t);
      const fib = (0.36 + 0.98 * F.fiber[o]) * (1 - 0.52 * F.crypt[o]);

      for (let cIdx = 0; cIdx < 3; cIdx++) {
        const stroma = (base[cIdx] * (1 - 0.58 * colRing) + collaretteCol[cIdx] * 0.58 * colRing) * fib * limbalDark;
        const irisPix = stroma * pupilOpen + 0.0025 * (1 - pupilOpen);
        out[cIdx] = irisPix * (1 - limbusBlend) + scl[cIdx] * limbusBlend;
      }
    } else {
      out[0] = scl[0]; out[1] = scl[1]; out[2] = scl[2];
    }

    data[o * 4] = linToSrgbByte(out[0]);
    data[o * 4 + 1] = linToSrgbByte(out[1]);
    data[o * 4 + 2] = linToSrgbByte(out[2]);
    data[o * 4 + 3] = 255;
  }

  const tex = new THREE.DataTexture(data, S, S, THREE.RGBAFormat);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.anisotropy = 8;
  tex.userData.shared = true;
  tex.needsUpdate = true;
  _eyeTextures.set(key, tex);
  return tex;
}

/**
 * Build realistic multi-layer eye meshes:
 *   - `eyes`: high-res sclera + concave iris bowl bound to `left_eye` / `right_eye` bones
 *   - `cornea`: separate convex glossy cornea layer catching realistic scene catchlights
 *   - `eyeOverlay`: upper-lid contact shadow + wet lower-lid meniscus + inner caruncles (on `Bip01_Head`)
 */
export function buildRealisticEyes(people, apertures, params, skeleton) {
  const leftBoneIdx = Math.max(0, people.rig.names.indexOf('left_eye'));
  const rightBoneIdx = Math.max(0, people.rig.names.indexOf('right_eye'));

  const pupilRatio = 0.30 + 0.05 * (((params.seed ?? 55) % 13) / 12);
  const eyeTex = createRealisticEyeTexture(params.eyes ?? '#5b3a22', pupilRatio);

  // 1. Sclera + Concave Iris Bowl (both eyes in one SkinnedMesh weighted to left_eye / right_eye)
  const EP = [], EN = [], EUV = [], EC = [], EI = [], ESI = [], ESW = [];
  // 2. Convex Glossy Cornea Dome (both eyes in one SkinnedMesh weighted to left_eye / right_eye)
  const CP = [], CN = [], CI = [], CSI = [], CSW = [];
  // 3. Lid Contact Shadow + Wet Lower-Lid Meniscus + Caruncles (on Bip01_Head)
  const SP = [], SN = [], SC = [], SI_IDX = []; // shadow shell
  const MP = [], MN = [], MI = []; // wet tear meniscus
  const KP = [], KN = [], KI = []; // pink caruncles

  const SEG = 52, OUT_ROWS = 14;
  const IRIS_STEPS = [0, 0.16, 0.30, 0.45, 0.60, 0.74, 0.87, 0.96, 1.0];

  for (const eye of apertures) {
    const boneIdx = eye.side > 0 ? leftBoneIdx : rightBoneIdx;
    const sc = eye.sphereCenter;
    const R = eye.radius;
    const irisR = eye.irisR;
    // Center optical axis horizontally on the eyelid aperture and slightly lower so upper lid veils top ~20% of iris
    const optX = mix(sc[0], eye.apertureMid[0], 0.52);
    const optY = eye.apertureMid[1] + 0.00055 * (R / 0.0144);
    const center = [optX, optY, sc[2]];

    const edgeAng = Math.asin(clamp(irisR / R, 0.22, 0.56));
    const zLimbus = R * Math.cos(edgeAng);
    const maxAng = 1.25;

    const rows = [];
    // Concave iris bowl: dips -0.68 mm inward toward pupil, normals tilt inward for opposite-key caustic glow
    for (const t of IRIS_STEPS) {
      const rr = irisR * t;
      const bowlDepth = 0.115 * irisR * (1 - t * t);
      const z = zLimbus - 0.02 * irisR - bowlDepth;
      const tilt = -0.46 * t * (1 - 0.25 * t * t);
      rows.push([rr, z, EYE_LIMBUS_UV * t, tilt, true]);
    }
    for (let j = 1; j <= OUT_ROWS; j++) {
      const a = edgeAng + (maxAng - edgeAng) * ((j / OUT_ROWS) ** 1.12);
      rows.push([
        R * Math.sin(a),
        R * Math.cos(a),
        EYE_LIMBUS_UV + (0.5 - EYE_LIMBUS_UV) * ((a - edgeAng) / (maxAng - edgeAng)),
        Math.tan(Math.min(a, 1.28)),
        false,
      ]);
    }

    const baseV = EP.length / 3;
    rows.forEach(([rr, zOff, uvR, tilt, isIris], j) => {
      for (let i = 0; i <= SEG; i++) {
        const th = (i / SEG) * Math.PI * 2;
        const cs = Math.cos(th), sn = Math.sin(th);
        const nl = Math.hypot(tilt, 1);
        EP.push(center[0] + cs * rr, center[1] + sn * rr, center[2] + zOff);
        EN.push((cs * tilt) / nl, (sn * tilt) / nl, 1 / nl);
        EUV.push(0.5 + cs * uvR, 0.5 + sn * uvR);
        // Subtle ambient darkening at upper iris & outer sclera periphery
        const sh = isIris ? (1 - 0.14 * smoothstep(-0.2, 0.95, sn) * (rr / irisR)) : (1 - 0.12 * smoothstep(irisR, R * 0.95, rr));
        EC.push(sh, sh ** 1.08, sh ** 1.12);
        ESI.push(boneIdx, 0, 0, 0);
        ESW.push(1, 0, 0, 0);
        if (j > 0 && i < SEG) {
          const a = baseV + (j - 1) * (SEG + 1) + i;
          const b = a + SEG + 1;
          EI.push(a, b, a + 1, a + 1, b, b + 1);
        }
      }
    });

    // Separate Convex Cornea Dome protruding +0.78 mm smoothly over the anterior chamber
    const CSEG = 44, CROWS = 18;
    const cBase = CP.length / 3;
    const Rc = R + 0.00024;
    const bulgeAng = edgeAng * 1.08;
    const cEndAng = 1.08;
    const cProf = (a) => Rc + 0.056 * R * (Math.max(0, 1 - (a / bulgeAng) ** 2) ** 1.65);
    for (let j = 0; j <= CROWS; j++) {
      const a = cEndAng * (j / CROWS);
      const q = cProf(a);
      const da = 1e-3;
      const slope = (cProf(a + da) - cProf(Math.max(0, a - da))) / (a > da ? 2 * da : da + a);
      const nr = q * Math.sin(a) - slope * Math.cos(a);
      const nz = q * Math.cos(a) + slope * Math.sin(a);
      const nl = Math.hypot(nr, nz) || 1;
      for (let i = 0; i <= CSEG; i++) {
        const th = (i / CSEG) * Math.PI * 2;
        const cs = Math.cos(th), sn = Math.sin(th);
        CP.push(center[0] + cs * q * Math.sin(a), center[1] + sn * q * Math.sin(a), center[2] + q * Math.cos(a));
        CN.push((cs * nr) / nl, (sn * nr) / nl, nz / nl);
        CSI.push(boneIdx, 0, 0, 0);
        CSW.push(1, 0, 0, 0);
        if (j > 0 && i < CSEG) {
          const p0 = cBase + (j - 1) * (CSEG + 1) + i;
          const b0 = p0 + CSEG + 1;
          CI.push(p0, b0, p0 + 1, p0 + 1, b0, b0 + 1);
        }
      }
    }

    // Upper-Lid Contact Shadow Ribbon (anchored to Bip01_Head so lid shadow stays under lid as eyes move!)
    if (eye.upper.length >= 6) {
      const sSteps = 28, sRows = 4;
      const sBase = SP.length / 3;
      const dropMax = 0.0034 * (R / 0.0144);
      for (let i = 0; i <= sSteps; i++) {
        const u = i / sSteps;
        const upPt = sampleCurve(eye.upper, u);
        for (let j = 0; j <= sRows; j++) {
          const f = j / sRows; // 0 at upper lid margin -> 1 faded out on eyeball
          const px = upPt[0];
          const py = upPt[1] + 0.0003 - f * dropMax;
          const dx = px - center[0], dy = py - center[1];
          const rProj = cProf(Math.asin(clamp(Math.hypot(dx, dy) / Rc, 0, 0.98))) + 0.00012;
          const pz = center[2] + Math.sqrt(Math.max(1e-6, rProj * rProj - dx * dx - dy * dy));
          const nrm = [dx / rProj, dy / rProj, (pz - center[2]) / rProj];
          SP.push(px, py, pz);
          SN.push(nrm[0], nrm[1], nrm[2]);
          // Alpha stored in color attribute via custom transparent shadow material (1 = dark warm lid shadow, 0 = clear)
          const cornerBoost = 1 - 0.12 * Math.sin(Math.PI * u);
          const alpha = ((1 - f) ** 1.55) * 0.76 * cornerBoost;
          SC.push(0.08, 0.040, 0.034, alpha);
          if (i > 0 && j > 0) {
            const a = sBase + (i - 1) * (sRows + 1) + (j - 1);
            const b = a + sRows + 1;
            SI_IDX.push(a, b, a + 1, a + 1, b, b + 1);
          }
        }
      }
    }

    // Wet Lower-Lid Tear Meniscus Strip (catches delicate wet specular sparkle along lower lid line)
    if (eye.lower.length >= 6) {
      const mSteps = 30;
      const mBase = MP.length / 3;
      const mh = 0.00072 * (R / 0.0144);
      for (let i = 0; i <= mSteps; i++) {
        const u = 0.02 + 0.96 * (i / mSteps);
        const loPt = sampleCurve(eye.lower, u);
        const dx = loPt[0] - center[0], dy = (loPt[1] + mh * 0.85) - center[1];
        const rBall = cProf(Math.asin(clamp(Math.hypot(dx, dy) / Rc, 0, 0.98))) + 0.00008;
        const zBall = center[2] + Math.sqrt(Math.max(1e-6, rBall * rBall - dx * dx - dy * dy));
        const zLid = Math.max(loPt[2] + 0.00012, zBall + 0.00028);

        // Concave wet meniscus bridge from outer lower-lid rim up onto the cornea/sclera
        MP.push(loPt[0], loPt[1] - 0.0001, zLid);
        MN.push(0, 0.52, 0.854);
        MP.push(loPt[0], loPt[1] + mh * 0.42, 0.5 * (zLid + zBall) + 0.00006);
        MN.push(0, 0.68, 0.733);
        MP.push(loPt[0], loPt[1] + mh, zBall);
        MN.push(dx / rBall, 0.45, 0.89);

        if (i > 0) {
          const a = mBase + (i - 1) * 3;
          MI.push(a, a + 3, a + 1, a + 1, a + 3, a + 4, a + 1, a + 4, a + 2, a + 2, a + 4, a + 5);
        }
      }
    }

    // Pink Moist Lacrimal Caruncle nestled in medial eye corner (u = 0)
    if (eye.upper.length >= 2 && eye.lower.length >= 2) {
      const k = R / 0.0144;
      const a = eye.upper[0], b = eye.lower[0];
      const cxC = 0.5 * (a[0] + b[0]) + eye.side * 0.0009 * k;
      const cyC = 0.5 * (a[1] + b[1]) - 0.00015 * k;
      const qx = cxC - center[0], qy = cyC - center[1];
      const czC = center[2] + Math.sqrt(Math.max(1e-6, R * R - qx * qx - qy * qy)) - 0.0003 * k;
      const kBase = KP.length / 3;
      const U = 10, V = 7;
      for (let j = 0; j <= V; j++) {
        for (let i = 0; i <= U; i++) {
          const th = (i / U) * Math.PI * 2, ph = (j / V) * Math.PI;
          const d = [Math.sin(ph) * Math.cos(th), Math.cos(ph), Math.sin(ph) * Math.sin(th)];
          const bmp = 1 + 0.14 * (noise3(d[0] * 3 + 5, d[1] * 3, d[2] * 3) - 0.5);
          KP.push(cxC + d[0] * 0.0021 * k * bmp, cyC + d[1] * 0.0013 * k * bmp, czC + d[2] * 0.0011 * k * bmp);
          KN.push(d[0], d[1], d[2]);
          if (j > 0 && i < U) {
            const p0 = kBase + (j - 1) * (U + 1) + i;
            const s0 = p0 + U + 1;
            KI.push(p0, p0 + 1, s0, p0 + 1, s0 + 1, s0);
          }
        }
      }
    }
  }

  const headSkinned = (P, N, I, mat, name, extra = {}) => {
    const g = new THREE.BufferGeometry();
    const nv = P.length / 3;
    g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3));
    g.setAttribute('normal', new THREE.Float32BufferAttribute(N, 3));
    if (extra.uv) g.setAttribute('uv', new THREE.Float32BufferAttribute(extra.uv, 2));
    if (extra.color4) g.setAttribute('color', new THREE.Float32BufferAttribute(extra.color4, 4));
    else if (extra.color3) g.setAttribute('color', new THREE.Float32BufferAttribute(extra.color3, 3));
    const si = extra.si ? new Uint16Array(extra.si) : new Uint16Array(nv * 4);
    const sw = extra.sw ? new Float32Array(extra.sw) : new Float32Array(nv * 4);
    if (!extra.si) {
      for (let i = 0; i < nv; i++) { si[i * 4] = BONE.Bip01_Head; sw[i * 4] = 1; }
    }
    g.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(si, 4));
    g.setAttribute('skinWeight', new THREE.Float32BufferAttribute(sw, 4));
    g.setIndex(I);
    const m = skinned(g, mat, skeleton, name);
    m.castShadow = false;
    m.receiveShadow = true;
    return m;
  };

  // Guard depth material so transparent eye overlays NEVER cast opaque black shadows if a caller
  // traverses the character and sets `o.castShadow = true` (e.g. motion.html & anatomy.html)
  const makeNoShadowDepth = () => {
    const dm = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking });
    dm.onBeforeCompile = (shader) => {
      shader.fragmentShader = shader.fragmentShader.replace('void main() {', 'void main() {\n  discard;');
    };
    dm.customProgramCacheKey = () => 'hb-no-shadow-depth';
    return dm;
  };

  // Matte-satin fibrous iris & sclera underneath the glossy cornea
  const eyeMat = new THREE.MeshPhysicalMaterial({
    map: eyeTex,
    vertexColors: true,
    roughness: 0.48,
    metalness: 0,
    specularIntensity: 0.18,
    name: 'eyes',
  });
  const eyesMesh = headSkinned(EP, EN, EI, eyeMat, 'eyes', { uv: EUV, color3: EC, si: ESI, sw: ESW });

  // Separate convex glossy cornea layer: additive specular reflection & crisp studio softbox catchlight
  const corneaMat = new THREE.MeshPhysicalMaterial({
    color: 0x000000,
    roughness: 0.038,
    metalness: 0,
    ior: 1.48,
    specularIntensity: 1.0,
    envMapIntensity: 4.2,
    transparent: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    fog: false,
    name: 'eyeCornea',
  });
  const corneaMesh = headSkinned(CP, CN, CI, corneaMat, 'eyeCornea', { si: CSI, sw: CSW });
  corneaMesh.customDepthMaterial = makeNoShadowDepth();
  corneaMesh.receiveShadow = false;
  corneaMesh.renderOrder = 2;

  // Upper-lid contact shadow band (warm translucent shadow right under upper eyelid margin)
  const lidShadowMat = new THREE.MeshBasicMaterial({
    vertexColors: true,
    transparent: true,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    name: 'eyeLidShadow',
  });
  const lidShadowMesh = headSkinned(SP, SN, SI_IDX, lidShadowMat, 'eyeLidShadow', { color4: SC });
  lidShadowMesh.customDepthMaterial = makeNoShadowDepth();
  lidShadowMesh.receiveShadow = false;
  lidShadowMesh.renderOrder = 1;

  // Wet tear meniscus along lower lid margin
  const meniscusMat = new THREE.MeshPhysicalMaterial({
    color: 0x000000,
    roughness: 0.034,
    metalness: 0,
    ior: 1.44,
    specularIntensity: 1.0,
    envMapIntensity: 3.4,
    transparent: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    fog: false,
    side: THREE.DoubleSide,
    name: 'eyeMeniscus',
  });
  const meniscusMesh = headSkinned(MP, MN, MI, meniscusMat, 'eyeMeniscus');
  meniscusMesh.customDepthMaterial = makeNoShadowDepth();
  meniscusMesh.receiveShadow = false;
  meniscusMesh.renderOrder = 3;

  // Pink moist lacrimal caruncles at inner corners
  const caruncleMat = new THREE.MeshPhysicalMaterial({
    color: 0xa8554e,
    roughness: 0.20,
    metalness: 0,
    ior: 1.38,
    clearcoat: 0.85,
    clearcoatRoughness: 0.08,
    name: 'eyeCaruncle',
  });
  const caruncleMesh = headSkinned(KP, KN, KI, caruncleMat, 'eyeCaruncle');

  return {
    eyes: eyesMesh,
    cornea: corneaMesh,
    eyeLidShadow: lidShadowMesh,
    eyeMeniscus: meniscusMesh,
    eyeCaruncle: caruncleMesh,
  };
}

// ---------------------------------------------------------------------------
// 3D Individual Directional Eyebrows:
//   Sparse & upright at inner edge, herringbone denser at arch, tapered tail,
//   darker underneath, per-hair tone variation, natural asymmetry.
// ---------------------------------------------------------------------------

export function buildBrows(positions, faces, paint, apertures, params, skeleton) {
  const seed = params.seed ?? 55;
  const asym = seed % 2 === 0 ? -1 : 1;
  const rand = rng(seed * 131 + 29);
  const female = (params.sex ?? 'female') === 'female';

  const y0 = Math.min(...apertures.map((e) => e.center[1])) - 0.005;
  const z0 = apertures[0]?.center[2] ?? 0.11;
  const nearTris = [];
  for (let t = 0; t < faces.length; t += 3) {
    const a = faces[t], b = faces[t + 1], c = faces[t + 2];
    if (paint[a * 3 + 2] > 0) continue;
    const pa = [positions[a * 3], positions[a * 3 + 1], positions[a * 3 + 2]];
    const pb = [positions[b * 3], positions[b * 3 + 1], positions[b * 3 + 2]];
    const pc = [positions[c * 3], positions[c * 3 + 1], positions[c * 3 + 2]];
    if (pa[1] > y0 && pa[1] < y0 + 0.060 && Math.abs(pa[0]) < 0.092 && pa[2] > z0 - 0.032) {
      nearTris.push([pa, pb, pc]);
    }
  }

  const P = [], N = [], C = [], I = [];
  const rawBrow = calmHair(new THREE.Color(params.hair?.browColor || params.hair?.rootColor || params.hair?.color || '#241a15').toArray());
  // Natural soft keratin brow pigment (respects warm ash-brown / espresso hues without jet-black harshness)
  const baseCol = new THREE.Color().fromArray(rawBrow).lerp(new THREE.Color(0x5c4637), 0.38);
  const darkCol = baseCol.clone().multiplyScalar(0.56);
  const midCol = baseCol.clone().multiplyScalar(1.38);

  for (const eye of apertures) {
    const { side } = eye;
    const E = eye.center;
    const s = (eye.width / 0.0215) || 1;
    let placed = 0;
    for (let attempt = 0; attempt < 2800 && placed < 760; attempt++) {
      const u = rand();
      const v = rand() * 2 - 1; // -1 bottom edge .. +1 top edge

      // Softly feathered inner head, full natural body & gentle arch, cleanly tapered tail
      const innerSparse = smoothstep(-0.04, 0.30, u) ** 1.20;
      const archDense = 0.42 + 0.58 * innerSparse * (1 - 0.26 * smoothstep(0.78, 1.0, u));
      const spineDense = Math.exp(-0.92 * (v * v));
      // Denser along lower half ("darker underneath")
      const lowerBias = v < 0 ? 1.16 : 0.86;
      if (rand() > archDense * spineDense * lowerBias) continue;
      placed++;

      const asymLift = (0.00165 * (side * asym) * gauss(u - 0.62, 0.25)
        + 0.00085 * gauss(u - 0.12, 0.15)) * s;
      // Sleeker, slightly lower straight-to-gently-arched brow profile closer to the supraorbital ridge
      const archCurve = (0.0054 * Math.sin(Math.PI * Math.min(1, u * 0.80))
        - 0.0026 * Math.max(0, (u - 0.64) / 0.36) ** 1.25) * s + asymLift;
      // Fuller soft natural brow thickness tapering delicately at tail
      const halfThick = (u < 0.20
        ? mix(0.0034, 0.0038, u / 0.20)
        : u < 0.66
          ? mix(0.0038, 0.0030, (u - 0.20) / 0.46)
          : mix(0.0030, 0.00115, (u - 0.66) / 0.34)) * (female ? 1.0 : 1.24) * s;

      const x0 = E[0] + side * mix(-0.0154, 0.0312, u) * s;
      const y0Hair = E[1] + 0.0148 * s + archCurve + v * halfThick;

      // Natural directional brow hair slant: softly brushed upward-outward at head, sleek horizontal sweep across arch
      const baseAngle = mix(0.64, 1.44, smoothstep(0.0, 0.52, u)) + 0.22 * smoothstep(0.60, 1.0, u);
      const herringbone = v > 0
        ? 0.24 * v * smoothstep(0.14, 0.48, u)
        : 0.20 * v * smoothstep(0.10, 0.55, u);
      const ang = side * (baseAngle + herringbone + (rand() - 0.5) * 0.15);

      const hairLen = mix(0.0044, 0.0064, Math.sin(Math.PI * Math.min(1, u * 0.85 + 0.12)))
        * (1 - 0.32 * smoothstep(0.74, 1.0, u))
        * (0.78 + 0.38 * rand()) * s;
      const w0 = (0.000165 + 0.000065 * rand()) * s;

      // Clearly darker underneath (v < 0), softer/lighter on upper feathered hairs & inner head
      const innerSoft = 0.86 + 0.20 * (1 - smoothstep(0.0, 0.26, u));
      const underDark = mix(0.50, 1.24, clamp(0.5 * (v + 1), 0, 1)) * (0.84 + 0.30 * rand()) * innerSoft;
      const col = darkCol.clone().lerp(midCol, clamp(underDark - 0.34, 0, 1));
      // Sub-pixel fiber translucency: rich cohesive body underneath, feathery at inner head, upper edge & tip
      const baseOp = (0.34 + 0.44 * smoothstep(0.0, 0.32, u))
        * (1 - 0.22 * smoothstep(0.82, 1.0, u))
        * (v < 0 ? 1.14 : 0.78)
        * (0.78 + 0.22 * Math.exp(-0.8 * v * v));

      const segs = 4;
      let prevIdx = null;
      const bend = side * (0.14 + 0.18 * rand()) * smoothstep(0.15, 0.72, u);
      for (let k = 0; k <= segs; k++) {
        const f = k / segs;
        const aNow = ang + bend * f;
        const px = x0 + Math.sin(aNow) * hairLen * f;
        const py = y0Hair + Math.cos(aNow) * hairLen * f;
        const zSkin = maxZ(nearTris, px, py);
        if (zSkin < -1) break;

        const lift = (0.00012 + 0.00046 * Math.sin(Math.PI * Math.min(1, f * 0.92 + 0.06))
          + (v < 0 ? 0.00005 : 0.00018) * f) * s;
        const pz = zSkin + lift;
        const hw = w0 * (1 - 0.85 * (f ** 1.15));
        const perpX = -Math.cos(aNow), perpY = Math.sin(aNow);

        const bIdx = P.length / 3;
        P.push(px + perpX * hw, py + perpY * hw, pz, px - perpX * hw, py - perpY * hw, pz);
        N.push(perpX * 0.3, perpY * 0.3, 0.95, -perpX * 0.3, -perpY * 0.3, 0.95);
        const shadeF = (0.74 + 0.32 * f) * underDark;
        const hairAlpha = clamp(baseOp * smoothstep(0.0, 0.18, f + 0.08) * (1 - smoothstep(0.55, 1.0, f)), 0.02, 0.78);
        C.push(
          col.r * shadeF, col.g * shadeF, col.b * shadeF, hairAlpha,
          col.r * shadeF, col.g * shadeF, col.b * shadeF, hairAlpha,
        );
        if (prevIdx !== null) {
          I.push(prevIdx, prevIdx + 1, bIdx, prevIdx + 1, bIdx + 1, bIdx);
        }
        prevIdx = bIdx;
      }
    }
  }

  const g = new THREE.BufferGeometry();
  const nv = P.length / 3;
  g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(N, 3));
  g.setAttribute('color', new THREE.Float32BufferAttribute(C, 4));
  g.setIndex(I);
  const si = new Uint16Array(nv * 4), sw = new Float32Array(nv * 4);
  for (let i = 0; i < nv; i++) { si[i * 4] = BONE.Bip01_Head; sw[i * 4] = 1; }
  g.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(si, 4));
  g.setAttribute('skinWeight', new THREE.Float32BufferAttribute(sw, 4));

  const mat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    transparent: true,
    depthWrite: false,
    roughness: 0.50,
    metalness: 0,
    side: THREE.DoubleSide,
    name: 'brows',
  });
  const mesh = skinned(g, mat, skeleton, 'brows');
  const dm = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking });
  dm.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace('void main() {', 'void main() {\n  discard;');
  };
  dm.customProgramCacheKey = () => 'hb-no-shadow-depth';
  mesh.customDepthMaterial = dm;
  mesh.castShadow = false;
  mesh.receiveShadow = true;
  mesh.renderOrder = 2;
  return mesh;
}

// ---------------------------------------------------------------------------
// 3D Curved, Tapered, Clumped Eyelashes + Slim Upper Tightline
// ---------------------------------------------------------------------------

export function buildLashes(apertures, params, skeleton) {
  const rand = rng((params.seed ?? 1) * 97 + 13);
  const female = (params.sex ?? 'female') === 'female';
  const P = [], I = [];

  const pushRibbon = (pts, widths, sideVec) => {
    const base = P.length / 3;
    for (let k = 0; k < pts.length; k++) {
      const [px, py, pz] = pts[k];
      const hw = widths[k] * 0.5;
      P.push(px - sideVec[0] * hw, py - sideVec[1] * hw, pz - sideVec[2] * hw);
      P.push(px + sideVec[0] * hw, py + sideVec[1] * hw, pz + sideVec[2] * hw);
      if (k > 0) {
        const a = base + (k - 1) * 2;
        I.push(a, a + 1, a + 2, a + 1, a + 3, a + 2);
      }
    }
  };

  for (const eye of apertures) {
    const { side, upper, lower, width } = eye;
    if (upper.length < 4 || lower.length < 4) continue;
    const scale = width / 0.020 || 1;

    // 1. Slim cohesive upper tightline / lash-root band seated along the sculpted tarsal rim
    const bandSteps = 36;
    const bandBase = P.length / 3;
    for (let i = 0; i <= bandSteps; i++) {
      const u = 0.04 + (0.99 - 0.04) * (i / bandSteps);
      const [px, py, pz] = sampleCurve(upper, u);
      const outerBoost = smoothstep(0.32, 0.86, u) * (1 - 0.22 * smoothstep(0.94, 1.0, u));
      const innerTaper = smoothstep(0.03, 0.15, u);
      const hUp = (0.00028 + (0.00024 + 0.00032 * outerBoost) * innerTaper) * scale * (female ? 1.0 : 0.65);
      const hDn = (0.00018 + 0.00014 * innerTaper) * scale;
      const zOff = pz + 0.00020 * scale;
      P.push(px, py - hDn, zOff);
      P.push(px, py + hUp, zOff);
      if (i > 0) {
        const a = bandBase + (i - 1) * 2;
        I.push(a, a + 1, a + 2, a + 1, a + 3, a + 2);
      }
    }

    // 2. ~124 individual curved, tapered, softly fanned upper lashes (subtle winged outer lift for female)
    const upperCount = female ? 124 : 68;
    const clumpCount = Math.ceil(upperCount / 3);
    const clumpTargets = [];
    for (let c = 0; c < clumpCount; c++) {
      clumpTargets.push(0.05 + (0.985 - 0.05) * ((c + 0.5) / clumpCount) + (rand() - 0.5) * 0.018);
    }
    for (let k = 0; k < upperCount; k++) {
      const uBase = 0.05 + (0.985 - 0.05) * (k / (upperCount - 1));
      const u = clamp(uBase + (rand() - 0.5) * 0.010, 0.04, 0.99);
      const [px, py, pz] = sampleCurve(upper, u);

      let lenMm;
      if (u < 0.48) {
        const t = (u - 0.05) / 0.43;
        lenMm = 3.0 + 3.6 * Math.sin((Math.PI * 0.5) * clamp(t, 0, 1));
      } else if (u < 0.84) {
        const t = (u - 0.48) / 0.36;
        lenMm = 6.6 + 2.4 * Math.sin((Math.PI * 0.5) * clamp(t, 0, 1));
      } else {
        const t = (u - 0.84) / 0.15;
        lenMm = 9.0 - 2.6 * smoothstep(0, 1, t);
      }
      const len = lenMm * (female ? 1.0 : 0.74) * 0.001 * scale * (0.80 + 0.36 * rand());

      const clumpU = clumpTargets[Math.floor(k / 3)];
      const clumpPull = (clumpU - u) * side * 0.036 * scale;
      const fanX = side * (u - 0.22) * (female ? 0.82 : 0.70) + (rand() - 0.5) * 0.09;
      const liftVar = 0.84 + 0.26 * rand();

      const segs = 4;
      const pts = [], widths = [];
      const w0 = (0.00031 + 0.00009 * rand()) * scale;
      const wTip = 0.000060 * scale;
      for (let j = 0; j <= segs; j++) {
        const f = j / segs;
        const x = px + fanX * len * (0.65 * f + 0.35 * f * f) + clumpPull * f * f;
        const y = py - 0.00008 * scale + len * (0.04 * f + 0.60 * f * f) * liftVar;
        const z = pz + 0.00020 * scale + len * (0.70 * f - 0.16 * f * f);
        pts.push([x, y, z]);
        widths.push(w0 + (wTip - w0) * (f ** 0.78));
      }
      pushRibbon(pts, widths, [1, 0, 0.26 * side]);
    }

    // 3. ~36 delicate lower lashes growing from the outer lower tarsal rim
    const lowerCount = female ? 36 : 26;
    for (let k = 0; k < lowerCount; k++) {
      const uBase = 0.18 + (0.94 - 0.18) * (k / (lowerCount - 1));
      const u = clamp(uBase + (rand() - 0.5) * 0.018, 0.16, 0.96);
      const [px, py, pz] = sampleCurve(lower, u);

      const arch = Math.sin(Math.PI * clamp((u - 0.14) / 0.86, 0, 1));
      const len = (0.0014 + 0.0013 * (0.35 + 0.65 * u) * arch) * scale * (0.76 + 0.44 * rand());
      const fanX = side * (u - 0.35) * 0.58 + (rand() - 0.5) * 0.10;
      const segs = 3;
      const pts = [], widths = [];
      const w0 = (0.00016 + 0.00005 * rand()) * scale;
      const wTip = 0.000050 * scale;
      for (let j = 0; j <= segs; j++) {
        const f = j / segs;
        const x = px + fanX * len * f;
        const y = py - 0.00012 * scale + len * (-0.42 * f - 0.24 * f * f);
        const z = pz + 0.00018 * scale + len * (0.66 * f - 0.14 * f * f);
        pts.push([x, y, z]);
        widths.push(w0 + (wTip - w0) * f);
      }
      pushRibbon(pts, widths, [1, 0, 0.20 * side]);
    }
  }

  const g = new THREE.BufferGeometry();
  const n = P.length / 3;
  g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3));
  g.setIndex(I);
  const si = new Uint16Array(n * 4), sw = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) { si[i * 4] = BONE.Bip01_Head; sw[i * 4] = 1; }
  g.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(si, 4));
  g.setAttribute('skinWeight', new THREE.Float32BufferAttribute(sw, 4));
  g.computeVertexNormals();

  const hair = new THREE.Color(params.hair?.browColor || params.hair?.color || '#1d1512');
  const lashColor = hair.multiplyScalar(0.50).lerp(new THREE.Color('#120c09'), 0.58);
  const mat = new THREE.MeshStandardMaterial({
    color: lashColor,
    roughness: 0.50,
    metalness: 0,
    side: THREE.DoubleSide,
    name: 'lashes',
  });
  const mesh = skinned(g, mat, skeleton, 'lashes');
  mesh.castShadow = false;
  mesh.receiveShadow = false;
  return mesh;
}
