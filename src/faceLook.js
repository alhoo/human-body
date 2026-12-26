// Realistic facial anatomy, physiological skin shading (SSS + roughness zones + dual-lobe specular
// + 3D pores/creases), multi-layer eyes (concave fibrous iris, veined/corner-yellowed sclera,
// separate convex cornea, wet meniscus, caruncle, upper-lid contact shadow), individual directional
// 3D eyebrows, and clumped 3D eyelashes for adult human-body characters.

import * as THREE from 'three';
import { BONE } from './vendor/bases.js';
import { CELL_GLSL, cellSearch } from './cellNoise.js';
import { NOISE_GLSL, skinned } from './vendor/meshUtils.js';
import { clamp, computeNormals, noise3, rng, smoothstep } from './vendor/geometry.js';
import { HAIR_STYLES } from './vendor/hair.js';
import { calmHair } from './vendor/hairline.js';
import {
  evaluateScalpCoverage,
  partLineAt,
  realisticHairlineField,
  resolveHairStyleSpec,
} from './hairLook.js';
import { HAND_SKIN_GLSL } from './handLook.js';
import { BELLY_BUTTON_SKIN_GLSL } from './bellyButton.js';
import { AXILLA_SKIN_GLSL } from './axillaHair.js';
import { DAMAGE_SKIN_GLSL, getEmptyDamageTexture } from './damage.js';
import { SKIN_MARK_GLSL, emptySkinMarksTexture } from './skinMarks.js';
import { skinChromophoreProfile } from './vendor/skinColor.js';

const gauss = (x, s) => Math.exp(-0.5 * (x / s) ** 2);
const mix = (a, b, t) => a + (b - a) * t;

const GNM_HEAD_VERTICES = 32520;

// Exact 9 x 58 structured topological perioral & lip manifold on the canonical 32,520-vertex GNM mesh.
// Each 58-vertex simple closed cycle starts at 12 o'clock (col 0 = upper Cupid's bow midline), walks
// clockwise through left Cupid's bow peak (col 2), left oral commissure (col 14..15), 6 o'clock lower
// midline (col 29), right oral commissure (col 43..44), and right Cupid's bow peak (col 56):
//   - Rings -3..-1 : outer cutaneous philtrum, perioral & mentolabial skin rings
//   - Ring   0     : exact mucocutaneous vermilion border (cutaneous white-roll crest)
//   - Ring   1     : outer/mid dry vermilion dome & lower-lip bilobed pillows
//   - Ring   2     : inner vermilion crest & Klein's wet-dry junction (Red Line)
//   - Ring   3     : stomion contact free margin & wet mucosal rim
//   - Ring   4     : inner vestibular mucosa
//   - Ring   5     : anterior inner oral-cavity (mouth_sock) boundary
const CANONICAL_LIP_RINGS = [
  [-3, [23934, 23931, 23940, 23925, 23922, 23921, 23928, 23927, 23941, 20950, 20951, 23953, 23951, 23947, 23948, 24591, 23962, 23960, 23946, 23944, 23938, 23936, 23916, 23913, 23917, 23920, 23912, 23909, 23958, 23955, 30531, 30486, 30489, 30497, 30494, 30490, 30493, 30511, 30513, 30519, 30521, 30533, 30535, 31152, 30523, 30522, 30526, 30528, 27600, 27599, 30516, 30504, 30505, 30498, 30499, 30502, 30515, 30508]],
  [-2, [23933, 23932, 23939, 23926, 23924, 23923, 23930, 23929, 23942, 20916, 20917, 23954, 23952, 23950, 23949, 24592, 23961, 23959, 23945, 23943, 23937, 23935, 23915, 23914, 23918, 23919, 23911, 23910, 23957, 23956, 30530, 30487, 30488, 30496, 30495, 30491, 30492, 30510, 30512, 30518, 30520, 30532, 30534, 31153, 30524, 30525, 30527, 30529, 27568, 27567, 30517, 30506, 30507, 30500, 30501, 30503, 30514, 30509]],
  [-1, [26024, 23974, 23977, 23971, 23970, 23969, 23973, 23972, 23978, 20915, 20914, 23984, 23983, 23982, 23981, 24593, 23988, 23987, 23980, 23979, 23976, 23975, 23966, 23965, 23967, 23968, 23964, 23963, 23986, 23985, 30558, 30536, 30537, 30541, 30540, 30538, 30539, 30548, 30549, 30552, 30553, 30559, 30560, 31154, 30554, 30555, 30556, 30557, 27565, 27566, 30551, 30545, 30546, 30542, 30543, 30544, 30550, 30547]],
  [0, [24018, 24017, 24041, 24038, 24039, 24040, 24025, 24026, 24027, 24024, 24023, 24022, 24021, 24000, 24001, 24594, 24037, 24032, 24031, 24036, 24035, 24034, 24033, 24030, 24029, 24028, 24020, 24019, 24002, 24003, 30574, 30584, 30585, 30593, 30594, 30595, 30598, 30599, 30600, 30601, 30596, 30597, 30602, 31155, 30573, 30572, 30586, 30587, 30588, 30589, 30592, 30591, 30590, 30605, 30604, 30603, 30606, 30583]],
  [1, [24016, 24015, 24085, 24086, 24114, 24113, 24108, 24107, 24106, 24098, 24097, 24099, 24100, 23998, 23999, 24595, 24134, 24131, 24130, 24132, 24117, 24118, 24120, 24122, 24125, 24126, 24078, 24077, 24004, 24005, 30575, 30642, 30643, 30691, 30690, 30687, 30685, 30683, 30682, 30697, 30695, 30696, 30699, 31156, 30571, 30570, 30665, 30664, 30662, 30663, 30671, 30672, 30673, 30678, 30679, 30651, 30650, 30582]],
  [2, [24014, 24013, 24083, 24084, 24111, 24112, 24110, 24109, 24105, 24104, 24103, 24102, 24101, 23996, 23997, 24596, 24128, 24129, 24133, 24115, 24116, 24119, 24121, 24123, 24124, 24127, 24080, 24079, 24006, 24007, 30576, 30644, 30645, 30692, 30689, 30688, 30686, 30684, 30681, 30680, 30698, 30694, 30693, 31157, 30569, 30568, 30666, 30667, 30668, 30669, 30670, 30674, 30675, 30677, 30676, 30649, 30648, 30581]],
  [3, [26027, 24012, 24062, 24059, 24065, 24069, 24072, 24074, 24057, 24053, 24051, 24047, 24045, 23993, 23994, 24597, 24088, 24087, 24089, 24090, 24091, 24092, 24093, 24094, 24095, 24096, 24082, 24081, 24008, 26025, 30577, 30646, 30647, 30661, 30660, 30659, 30658, 30657, 30656, 30655, 30654, 30652, 30653, 31158, 30566, 30565, 30610, 30612, 30616, 30618, 30622, 30639, 30637, 30634, 30630, 30624, 30627, 30580]],
  [4, [24011, 24010, 24061, 24060, 24066, 24068, 24071, 24075, 24056, 24054, 24050, 24048, 24044, 23992, 23995, 24043, 24042, 24046, 24049, 24052, 24055, 24058, 24076, 24073, 24070, 24067, 24063, 24064, 24009, 26026, 30578, 30629, 30628, 30632, 30635, 30638, 30641, 30623, 30620, 30617, 30614, 30611, 30607, 30608, 30567, 30564, 30609, 30613, 30615, 30619, 30621, 30640, 30636, 30633, 30631, 30625, 30626, 30579]],
  [5, [25188, 25189, 25206, 25207, 25210, 25212, 25214, 25216, 25204, 25202, 25200, 25198, 25197, 25195, 25194, 25192, 25193, 25196, 25199, 25201, 25203, 25205, 25217, 25215, 25213, 25211, 25208, 25209, 25190, 25191, 31321, 31339, 31338, 31341, 31343, 31345, 31347, 31335, 31333, 31331, 31329, 31326, 31323, 31322, 31324, 31325, 31327, 31328, 31330, 31332, 31334, 31346, 31344, 31342, 31340, 31337, 31336, 31320]],
];

const LIP_RING_VVERM = {
  '-3': -1.15,
  '-2': -0.82,
  '-1': -0.44,
  '0': 0.00,
  '1': 0.34,
  '2': 0.68,
  '3': 1.00,
  '4': 1.28,
  '5': 1.58,
};

let _canonicalLipTable = null;
function getCanonicalLipTable() {
  if (_canonicalLipTable) return _canonicalLipTable;
  const ringOf = new Int8Array(GNM_HEAD_VERTICES).fill(-9);
  const colOf = new Int8Array(GNM_HEAD_VERTICES).fill(-1);
  const uArch = new Float32Array(58);
  const archSign = new Float32Array(58);
  for (let k = 0; k < 58; k++) {
    if (k <= 14) {
      uArch[k] = k / 14.5;
      archSign[k] = smoothstep(14.5, 12.6, k);
    } else if (k <= 29) {
      uArch[k] = (29 - k) / 14.5;
      archSign[k] = -smoothstep(14.5, 16.4, k);
    } else if (k <= 43) {
      uArch[k] = -(k - 29) / 14.5;
      archSign[k] = -smoothstep(43.5, 41.6, k);
    } else {
      uArch[k] = -(58 - k) / 14.5;
      archSign[k] = smoothstep(43.5, 45.4, k);
    }
  }
  for (const [r, verts] of CANONICAL_LIP_RINGS) {
    for (let k = 0; k < verts.length; k++) {
      const v = verts[k];
      ringOf[v] = r;
      colOf[v] = k;
    }
  }
  _canonicalLipTable = { ringOf, colOf, uArch, archSign };
  return _canonicalLipTable;
}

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

function createMaxZGrid(tris, eps = 1e-6, cell = 0.0025) {
  const n = tris.length;
  if (!n) return () => -9;
  const flat = new Float64Array(n * 10);
  let count = 0;
  let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
  const pad = 2e-5;
  const bounds = new Float64Array(n * 4);
  for (let i = 0; i < n; i++) {
    const [a, b, c] = tris[i];
    const ux = b[0] - a[0], uy = b[1] - a[1], vx = c[0] - a[0], vy = c[1] - a[1];
    const A = ux * vy - vx * uy;
    if (Math.abs(A) < 1e-12) continue;
    const o = count * 10, bo = count * 4;
    flat[o] = a[0]; flat[o + 1] = a[1]; flat[o + 2] = a[2];
    flat[o + 3] = ux; flat[o + 4] = uy; flat[o + 5] = b[2] - a[2];
    flat[o + 6] = vx; flat[o + 7] = vy; flat[o + 8] = c[2] - a[2];
    flat[o + 9] = A;
    const lx = Math.min(a[0], b[0], c[0]) - pad, hx = Math.max(a[0], b[0], c[0]) + pad;
    const ly = Math.min(a[1], b[1], c[1]) - pad, hy = Math.max(a[1], b[1], c[1]) + pad;
    bounds[bo] = lx; bounds[bo + 1] = hx; bounds[bo + 2] = ly; bounds[bo + 3] = hy;
    if (lx < xMin) xMin = lx;
    if (hx > xMax) xMax = hx;
    if (ly < yMin) yMin = ly;
    if (hy > yMax) yMax = hy;
    count++;
  }
  if (!count) return () => -9;
  const inv = 1 / cell;
  const gw = Math.max(1, Math.floor((xMax - xMin) * inv) + 1);
  const gh = Math.max(1, Math.floor((yMax - yMin) * inv) + 1);
  const buckets = new Array(gw * gh);
  for (let t = 0; t < count; t++) {
    const bo = t * 4;
    const x0 = Math.max(0, Math.floor((bounds[bo] - xMin) * inv));
    const x1 = Math.min(gw - 1, Math.floor((bounds[bo + 1] - xMin) * inv));
    const y0 = Math.max(0, Math.floor((bounds[bo + 2] - yMin) * inv));
    const y1 = Math.min(gh - 1, Math.floor((bounds[bo + 3] - yMin) * inv));
    const o = t * 10;
    for (let gy = y0; gy <= y1; gy++) {
      const row = gy * gw;
      for (let gx = x0; gx <= x1; gx++) {
        const idx = row + gx;
        if (buckets[idx]) buckets[idx].push(o);
        else buckets[idx] = [o];
      }
    }
  }
  return (x, y) => {
    const gx = Math.floor((x - xMin) * inv), gy = Math.floor((y - yMin) * inv);
    if (gx < 0 || gx >= gw || gy < 0 || gy >= gh) return -9;
    const list = buckets[gy * gw + gx];
    if (!list) return -9;
    let z = -9;
    for (let k = 0; k < list.length; k++) {
      const o = list[k];
      const dx = x - flat[o], dy = y - flat[o + 1], A = flat[o + 9];
      const u = (dx * flat[o + 7] - flat[o + 6] * dy) / A;
      if (u < -eps) continue;
      const v = (flat[o + 3] * dy - dx * flat[o + 4]) / A;
      if (v < -eps || u + v > 1 + eps) continue;
      const tz = flat[o + 2] + u * flat[o + 5] + v * flat[o + 8];
      if (tz > z) z = tz;
    }
    return z;
  };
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

    const eyeZAt = createMaxZGrid(eyeTris, 1e-6, 0.0015);
    const skinZAt = createMaxZGrid(skinTris, 1e-6, 0.0015);
    const upper = [], lower = [];
    const xStep = 0.0005, yStep = 0.00015;
    for (let ox = -0.018; ox <= 0.018 + 1e-9; ox += xStep) {
      const x = cx + side * ox;
      let yLo = 9, yHi = -9, zLo = 0, zHi = 0;
      for (let oy = -0.014; oy <= 0.014 + 1e-9; oy += yStep) {
        const y = cy + oy;
        const ez = eyeZAt(x, y);
        if (ez < -1) continue;
        const sz = skinZAt(x, y);
        if (ez > sz) {
          if (y < yLo) { yLo = y; zLo = ez; }
          if (y > yHi) { yHi = y; zHi = ez; }
        }
      }
      if (yHi > yLo) {
        const upSkinZ = skinZAt(x, yHi + 0.0006);
        const loSkinZ = skinZAt(x, yLo - 0.0005);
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

  // Identify lip vertices & canonical 9x58 lip manifold for anatomical vermilion sculpting
  const lipsSet = new Set(rig.lips);
  let lipMinX = 9, lipMaxX = -9;
  for (const v of rig.lips) {
    if (positions[v * 3] < lipMinX) lipMinX = positions[v * 3];
    if (positions[v * 3] > lipMaxX) lipMaxX = positions[v * 3];
  }
  const mouthMidX = 0.5 * (lipMinX + lipMaxX);
  const mouthHalfW = Math.max(0.019 * s, 0.5 * (lipMaxX - lipMinX));
  const lipFullGene = clamp(params.face?.lips ?? 0, -1, 1);
  const lipAgeThin = smoothstep(44, 82, params.age ?? 34) * 0.20;
  const lipFullMul = clamp(1.0 + 0.36 * lipFullGene - lipAgeThin, 0.65, 1.40);

  const nVerts = positions.length / 3;
  const lipTable = nVerts === GNM_HEAD_VERTICES ? getCanonicalLipTable() : null;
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
    // 6. LIPS, PHILTRUM, VERMILION ROLL, TUBERCLE, BILOBED PILLOWS & ORAL CORNERS
    // -----------------------------------------------------------------------
    if (y > chinY + 0.014 * s && y < noseY - 0.002 * s && Math.abs(x - mouthMidX) < 0.038 * s && z > mouthZ - 0.024 * s) {
      const mx = x - mouthMidX;
      const amx = Math.abs(mx);
      const mSide = mx >= 0 ? 1 : -1;
      // Follow cylindrical curvature of the maxilla/mandible out to the lateral oral commissures
      const barrelZ = mouthZ - 0.014 * s * Math.min(1.6, (amx / mouthHalfW) ** 2);
      const outerMouth = smoothstep(barrelZ - 0.0058 * s, barrelZ - 0.0008 * s, z);

      // A. Philtrum central dimple & twin philtral columns landing directly onto Cupid's bow peaks
      if (y > mouthY + 0.0052 * s && y < noseY - 0.0032 * s) {
        const uPhil = clamp((y - (mouthY + 0.0062 * s)) / Math.max(0.008 * s, noseY - 0.004 * s - (mouthY + 0.0062 * s)), 0, 1);
        const philX = Math.abs(x - mix(mouthMidX, nose[0], uPhil));
        const envPhil = Math.sin(Math.PI * clamp(uPhil * 0.92 + 0.06, 0, 1)) ** 0.72 * outerMouth;
        const colX = mix(0.0055, 0.0033, uPhil) * s;
        const groove = gauss(philX, 0.0021 * s) * envPhil;
        const column = gauss(philX - colX, 0.00155 * s) * envPhil;
        z += (-0.00162 * groove + 0.00136 * column) * s;
      }

      // B. Concave mentolabial sulcus beneath lower lip cushion so lower vermilion rolls cleanly above chin
      if (y > chinY + 0.015 * s && y < mouthY - 0.006 * s) {
        const wMento = gauss(amx, 0.0135 * s) * gauss(y - (mouthY - 0.0112 * s), 0.0028 * s) * outerMouth;
        z -= 0.00062 * s * wMento;
        y += 0.00014 * s * wMento;
      }

      // C. Structured 9x58 topological lip sculpting (Cupid's bow, white roll, median tubercle, bilobed pillows & stomion seal)
      const lipRing = lipTable ? lipTable.ringOf[v] : -9;
      if (lipTable && lipRing >= -1 && lipRing <= 4) {
        const kCol = lipTable.colOf[v];
        const u = lipTable.uArch[kCol];
        const au = Math.abs(u);
        const arch = lipTable.archSign[kCol];
        const span = Math.max(0, 1 - u * u);
        const isUp = clamp(0.5 + 0.5 * arch, 0, 1);
        const isLo = 1 - isUp;

        // 1. Cutaneous white-roll ridge & M-shaped Cupid's bow along exact mucocutaneous border (Ring 0 & Ring -1)
        const wRollRing = lipRing === 0 ? 1.0 : (lipRing === -1 ? 0.34 : 0.0);
        if (wRollRing > 0) {
          const cupidPeak = gauss(au - 0.145, 0.072);
          const cupidNotch = gauss(u, 0.056);
          const latSlopeTuck = gauss(au - 0.58, 0.21);
          const loCornerTuck = gauss(au - 0.80, 0.13);

          // Upper M-arch Cupid's bow peaks, central philtral dip & graceful concave-to-convex lateral wing
          y += isUp * wRollRing * (0.00054 * cupidPeak - 0.00056 * cupidNotch - 0.00034 * latSlopeTuck + 0.00022 * (span ** 0.45) * lipFullMul) * s;
          z += isUp * wRollRing * (0.00062 * (span ** 0.40) + 0.00040 * cupidPeak - 0.00018 * cupidNotch) * s;

          // Lower white roll + natural medial taper before oral commissures
          y += isLo * wRollRing * (-0.00026 * (span ** 0.55) * lipFullMul + 0.00052 * loCornerTuck) * s;
          z += isLo * wRollRing * (0.00050 * (span ** 0.50) - 0.00030 * loCornerTuck) * s;
        }

        // 2. Upper vermilion dome, median tubercle (tuberculum), central raphe cleft & M-wave free margin
        if (isUp > 0.02 && lipRing >= 1 && lipRing <= 3) {
          const wDomeU = lipRing === 1 ? 0.92 : (lipRing === 2 ? 1.0 : 0.48);
          const wMarginU = lipRing === 2 ? 0.72 : (lipRing === 3 ? 1.0 : 0.24);
          const wTubercle = gauss(u, 0.165);
          const wMidRaphe = gauss(u, 0.036);
          const wParaArch = gauss(au - 0.34, 0.145);
          const femGainU = female ? 1.0 : 0.72;

          z += isUp * wDomeU * ((0.00046 + 0.00026 * femGainU) * (span ** 0.46) + 0.00062 * wTubercle - 0.00018 * wMidRaphe) * lipFullMul * s;
          y += isUp * (wDomeU * 0.00028 * (lipFullMul - 0.85) - wMarginU * 0.00046 * wTubercle * lipFullMul + wMarginU * 0.00032 * wParaArch) * s;
        }

        // 3. Fuller bilobed lower-lip pillows separated by a subtle median vertical groove
        if (isLo > 0.02 && lipRing >= 1 && lipRing <= 2) {
          const wDomeL = lipRing === 1 ? 1.0 : 0.82;
          const wBilobe = gauss(au - 0.22, 0.235) * (1 - 0.24 * gauss(u, 0.052));
          const wLoBody = (span ** 0.56) * (1 - 0.35 * smoothstep(0.66, 0.96, au));
          const femGainL = female ? 1.0 : 0.76;

          z += isLo * wDomeL * ((0.00052 * wLoBody + 0.00068 * wBilobe) * femGainL * lipFullMul) * s;
          y -= isLo * (lipRing === 1 ? 1.0 : 0.45) * (0.00034 * wBilobe + 0.00016 * wLoBody) * femGainL * lipFullMul * s;
        }

        // 4. Clean stomion overhang & anti-underbite mucosal seating (tucks lower wet rim behind upper tubercle)
        if (lipRing >= 3) {
          const wContact = lipRing === 3 ? 1.0 : 0.78;
          y -= isLo * wContact * 0.00056 * (span ** 0.42) * s;
          z -= isLo * wContact * 0.00048 * (span ** 0.38) * s;
          if (lipRing === 4) z -= isUp * 0.00042 * (span ** 0.40) * s;
        }

        if (female && lipRing >= 0 && lipRing <= 2) {
          x += mSide * 0.00088 * s * smoothstep(0.16, 0.90, au) * (span ** 0.35) * outerMouth;
        }
      } else {
        // Analytic fallback for non-canonical vertex counts
        const lipSpan = clamp(1 - (amx / (mouthHalfW * 1.02)) ** 2, 0, 1);
        if (lipSpan > 0) {
          const cupidDip = 0.0011 * s * gauss(amx, 0.0024 * s);
          const upBorderY = mouthY + (0.0086 * (lipSpan ** 0.45)) * s - cupidDip;
          const loBorderY = mouthY - (0.0078 * (lipSpan ** 0.55)) * s;
          const wUpRoll = gauss(y - upBorderY, 0.00095 * s) * (lipSpan ** 0.4) * outerMouth;
          const wLoRoll = gauss(y - loBorderY, 0.00105 * s) * (lipSpan ** 0.4) * outerMouth;
          z += (0.00062 * wUpRoll + 0.00052 * wLoRoll) * s;
          y += (0.00022 * wUpRoll - 0.00018 * wLoRoll) * s;
          if (lipsSet.has(v)) {
            const wUpperBody = gauss(y - (mouthY + 0.0038 * s), 0.0024 * s) * (lipSpan ** 0.45) * outerMouth;
            const wLowerPillow = gauss(y - (mouthY - 0.0042 * s), 0.0025 * s) * gauss(amx - 0.0052 * s, 0.0068 * s) * outerMouth;
            const wSeam = gauss(y - mouthY, 0.0009 * s) * outerMouth;
            z += ((female ? 0.00055 : 0.00025) * wUpperBody + (female ? 0.00095 : 0.00072) * wLowerPillow - 0.00055 * wSeam) * lipFullMul * s;
          }
        }
      }

      // D. Defined oral corners (commissures) + subtle asymmetrical half-smile micro-expression
      const dCorner = Math.hypot((amx - mouthHalfW * 0.96) / (0.0040 * s), (y - mouthY) / (0.0032 * s));
      const wCorner = Math.exp(-0.5 * dCorner * dCorner) * outerMouth;
      z -= 0.00192 * s * wCorner;
      // Lateral commissure modiolus pillar/node right outside the corner pocket
      const wNode = gauss(amx - (mouthHalfW + 0.0036 * s), 0.0026 * s) * gauss(y - mouthY, 0.0042 * s) * outerMouth;
      z += 0.00048 * s * wNode;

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

// ---------------------------------------------------------------------------
// Realistic Skin Shader: Five-Scale Procedural Relief (Macro Chromophores,
// Freckles, Veins, Striae & Stubble -> Meso Wrinkles -> Two-Scale Langer-Aligned
// Voronoi Glyphic Network + Furrow-Seated Raised-Lip Pores -> Cavity AO &
// Normal-Variance-to-Roughness -> Curvature-Scaled Chromatic SSS + Dual-Lobe
// Stratum-Corneum/Dermal Specular BRDF)
// ---------------------------------------------------------------------------

// Exact JS mirrors of NOISE_GLSL (cgHash / cgNoise / cgFbm) for CPU skin evaluation & unit tests.
const _fract = (x) => x - Math.floor(x);
const _cgHash = (x, y, z) => {
  const px = _fract(x * 0.3183099 + 0.1) * 17.0;
  const py = _fract(y * 0.3183099 + 0.1) * 17.0;
  const pz = _fract(z * 0.3183099 + 0.1) * 17.0;
  return _fract(px * py * pz * (px + py + pz));
};
const _cgNoise = (x, y, z) => {
  const ix = Math.floor(x), iy = Math.floor(y), iz = Math.floor(z);
  let fx = x - ix, fy = y - iy, fz = z - iz;
  fx = fx * fx * (3 - 2 * fx);
  fy = fy * fy * (3 - 2 * fy);
  fz = fz * fz * (3 - 2 * fz);
  const n000 = _cgHash(ix, iy, iz), n100 = _cgHash(ix + 1, iy, iz);
  const n010 = _cgHash(ix, iy + 1, iz), n110 = _cgHash(ix + 1, iy + 1, iz);
  const n001 = _cgHash(ix, iy, iz + 1), n101 = _cgHash(ix + 1, iy, iz + 1);
  const n011 = _cgHash(ix, iy + 1, iz + 1), n111 = _cgHash(ix + 1, iy + 1, iz + 1);
  const nx00 = mix(n000, n100, fx), nx10 = mix(n010, n110, fx);
  const nx01 = mix(n001, n101, fx), nx11 = mix(n011, n111, fx);
  return mix(mix(nx00, nx10, fy), mix(nx01, nx11, fy), fz);
};
const _cgFbm = (x, y, z) => {
  let s = 0, a = 0.5;
  for (let i = 0; i < 4; i++) {
    s += a * _cgNoise(x, y, z);
    x *= 2.03; y *= 2.03; z *= 2.03;
    a *= 0.5;
  }
  return s;
};
const _normVec3 = (x, y, z) => {
  const l = Math.hypot(x, y, z) || 1;
  return [x / l, y / l, z / l];
};
const _cross3 = (a, b) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const _dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/**
 * Pure CPU mirror of `hbLangerDir` in `REALISTIC_SKIN_GLSL`.
 * Returns an orthonormal tangent triad `{ T, B, N }` aligned with anatomical Langer cleavage lines.
 */
function _langerFrame(restP, restN, isHead = false) {
  const N = _normVec3(restN[0], restN[1], restN[2]);
  let dir = [1, 0, 0];
  if (isHead) {
    const side = restP[0] >= 0 ? 1 : -1;
    dir = [1.0, 0.28 * side * Math.sin((restP[1] - 1.46) * 26.0), 0.14 * side];
  } else if (Math.abs(restP[0]) > 0.155 && restP[1] > 0.72) {
    dir = [0.18 * Math.sign(restP[0] || 1), 1.0, 0.22];
  } else if (restP[1] < 0.84) {
    dir = [0.16 * Math.sign(restP[0] || 1), 1.0, 0.18];
  } else {
    dir = [1.0, 0.24 * Math.sign(restP[0] || 1) * (restP[2] >= 0 ? 1 : -1), 0.15];
  }
  const d = _dot3(dir, N);
  const T = _normVec3(dir[0] - N[0] * d, dir[1] - N[1] * d, dir[2] - N[2] * d);
  const B = _normVec3(..._cross3(N, T));
  return { T, B, N };
}

function _voronoi3(px, py, pz) {
  const ix = Math.floor(px), iy = Math.floor(py), iz = Math.floor(pz);
  const fx = px - ix, fy = py - iy, fz = pz - iz;
  let d1 = 9, d2 = 9, d3 = 9;
  let h1 = 0, h2 = 0, h3 = 0;
  let r1x = 0, r1y = 0, r1z = 0;
  let r2x = 0, r2y = 0, r2z = 0;
  let r3x = 0, r3y = 0, r3z = 0;
  for (let oz = -1; oz <= 1; oz++) {
    for (let oy = -1; oy <= 1; oy++) {
      for (let ox = -1; ox <= 1; ox++) {
        const cx = ix + ox, cy = iy + oy, cz = iz + oz;
        const jx = 0.16 + 0.68 * _cgHash(cx, cy, cz);
        const jy = 0.16 + 0.68 * _cgHash(cx + 17.3, cy + 5.1, cz + 9.7);
        const jz = 0.16 + 0.68 * _cgHash(cx + 3.9, cy + 23.7, cz + 13.1);
        const rx = ox + jx - fx, ry = oy + jy - fy, rz = oz + jz - fz;
        const dist2 = rx * rx + ry * ry + rz * rz;
        if (dist2 < d1) {
          d3 = d2; h3 = h2; r3x = r2x; r3y = r2y; r3z = r2z;
          d2 = d1; h2 = h1; r2x = r1x; r2y = r1y; r2z = r1z;
          d1 = dist2; h1 = jx; r1x = rx; r1y = ry; r1z = rz;
        } else if (dist2 < d2) {
          d3 = d2; h3 = h2; r3x = r2x; r3y = r2y; r3z = r2z;
          d2 = dist2; h2 = jx; r2x = rx; r2y = ry; r2z = rz;
        } else if (dist2 < d3) {
          d3 = dist2; h3 = jx; r3x = rx; r3y = ry; r3z = rz;
        }
      }
    }
  }
  const r1 = Math.sqrt(d1), r2 = Math.sqrt(d2), r3 = Math.sqrt(d3);
  const i1 = 1 / Math.max(r1, 1e-5), i2 = 1 / Math.max(r2, 1e-5), i3 = 1 / Math.max(r3, 1e-5);
  return {
    r1, r2, r3, edge: r2 - r1, h1, h2, h3,
    g1: [-r1x * i1, -r1y * i1, -r1z * i1],
    g2: [-r2x * i2, -r2y * i2, -r2z * i2],
    g3: [-r3x * i3, -r3y * i3, -r3z * i3],
  };
}

function _dss(a, b, x) {
  const t = clamp((x - a) / (b - a), 0, 1);
  return (6 * t * (1 - t)) / (b - a);
}

/**
 * Pure CPU mirror of the two-scale Langer-aligned domain-warped Voronoi glyphic micro-relief,
 * furrow-junction raised-lip pores, Nyquist passband, and normal-variance-to-roughness step.
 */
export function evalSkinGlyphicAt(restP, {
  restN = [0, 0, 1],
  isHead = false,
  poreSize = 0.65,
  poreMask = 0.85,
  age = 0,
  pixFoot = 0.00015,
  viewDist = 0.55,
  baseRoughness = 0.56,
  seed = 55,
} = {}) {
  const skinSeed = ((Math.abs(seed | 0) * 1.6180339) % 97) + 1.13;
  // Nyquist passbands calibrated so 75 cm portrait close-ups (pixFoot ~ 0.48 mm) stay crisp.
  const aaPrimary = (1 - smoothstep(0.00030, 0.00120, pixFoot)) * (1 - smoothstep(1.1, 2.8, viewDist));
  const aaSecondary = (1 - smoothstep(0.00018, 0.00062, pixFoot)) * (1 - smoothstep(0.75, 1.8, viewDist));
  const aaPore = (1 - smoothstep(0.00028, 0.00110, pixFoot)) * (1 - smoothstep(1.0, 2.6, viewDist));

  // Stable constant orthonormal frame avoids restP * dT/dy distortion on tall regions (e.g. y ~ 1.5 m).
  const T = [1, 0, 0];
  const B = [0, 1, 0];
  const N = [0, 0, 1];
  const anisoX = isHead ? 1.24 : 1.12;
  const u = restP[0];
  const v = restP[1];
  const w = restP[2];
  const sx = u / anisoX;
  const sy = v;
  const sz = w;

  // Low-amplitude 3D fBm domain warp breaks Voronoi regularity without creating spaghetti.
  const warpScale = 920.0;
  const warpAmp = 0.00019;
  const wx = (_cgFbm(restP[0] * warpScale + skinSeed, restP[1] * warpScale, restP[2] * warpScale) - 0.5) * warpAmp;
  const wy = (_cgFbm(restP[0] * warpScale, restP[1] * warpScale + skinSeed * 1.7, restP[2] * warpScale + 4.3) - 0.5) * warpAmp;
  const wz = (_cgNoise(restP[0] * warpScale + 7.1, restP[1] * warpScale, restP[2] * warpScale + skinSeed) - 0.5) * warpAmp;

  const p1Freq = 1580.0; // ~0.63 mm primary cristae pitch
  const q1 = _voronoi3((sx + wx) * p1Freq, (sy + wy) * p1Freq, (sz + wz) * p1Freq);
  const furrow1 = (1 - smoothstep(0.02, 0.19, q1.edge)) * aaPrimary;
  const plateau1 = smoothstep(0.08, 0.34, q1.edge) * (1 - 0.35 * q1.r1 * q1.r1) * aaPrimary;

  // Secondary rotated (~32 deg) finer cross-network (~0.34 mm pitch).
  const ca = 0.848, sa = 0.530;
  const u2 = (u * ca - v * sa) * 1.08;
  const v2 = u * sa + v * ca;
  const p2Freq = 2940.0;
  const q2 = _voronoi3((u2 + wx * 1.1) * p2Freq, (v2 + wy * 1.1) * p2Freq, (w + wz) * p2Freq);
  const furrow2 = (1 - smoothstep(0.02, 0.21, q2.edge)) * aaSecondary;

  // Exact isotropic Voronoi triple-junction distance for furrow-seated raised-lip pores.
  const rhoJ = Math.sqrt((2 / 9) * ((q1.r2 - q1.r1) ** 2 + (q1.r3 - q1.r2) ** 2 + (q1.r3 - q1.r1) ** 2));
  const jKeyA = _fract((q1.h1 + q1.h2 + q1.h3) * 13.37 + skinSeed * 0.37);
  const jKeyB = _fract((q1.h1 * q1.h2 + q1.h2 * q1.h3 + q1.h3 * q1.h1) * 41.91 + skinSeed * 0.71);
  const poreCluster = 0.38 + 0.62 * smoothstep(0.32, 0.72, _cgFbm(restP[0] * 34.0 + skinSeed, restP[1] * 34.0, restP[2] * 34.0));
  const effPoreSize = clamp(poreSize, 0, 1);
  const pRad = (0.095 + 0.145 * effPoreSize) * (0.78 + 0.44 * jKeyA);
  const pPresent = smoothstep(0.18, 0.32, jKeyB + 0.52 * effPoreSize + 0.28 * poreCluster - 0.15);

  const uP = rhoJ / Math.max(0.04, pRad);
  const uP2 = uP * uP;
  // Crisp pit depression (-1.0) surrounded by a raised follicular ostium lip (+0.27).
  const poreProfile = 0.27 * Math.exp(-0.30 * uP2) - Math.exp(-uP2);
  const porePit = Math.exp(-uP2);
  const poreLip = Math.max(0, poreProfile);
  const poreDepthScale = (0.000032 + 0.000028 * effPoreSize) * (0.76 + 0.48 * jKeyA) * pPresent * poreMask;

  // High-sebum nose/cheek intra-cell ostia add natural clustering where poreSize > 0.58.
  let cellOstia = 0;
  if (effPoreSize > 0.58 && poreMask > 0.05) {
    const intraR = q1.r1 / Math.max(0.05, 0.075 + 0.11 * (effPoreSize - 0.50));
    const intraOn = smoothstep(0.58, 0.85, effPoreSize) * smoothstep(0.35, 0.65, q1.h1);
    const i2 = intraR * intraR;
    cellOstia = (0.24 * Math.exp(-0.32 * i2) - Math.exp(-i2)) * intraOn * 0.68 * poreMask;
  }

  const hGlyphic =
    (0.0000085 * plateau1) -
    ((0.000028 + 0.000014 * age) * furrow1) -
    ((0.000011 + 0.000006 * age) * furrow2);
  const hPore = (poreProfile * poreDepthScale + cellOstia * 0.000038) * aaPore || 0;
  const heightMeters = (hGlyphic + hPore) || 0;
  const cavityAO = clamp((furrow1 * 0.42 + furrow2 * 0.22 + porePit * pPresent * poreMask * aaPore * 0.62) * (0.78 + 0.35 * age), 0, 0.85);

  // Analytical 3D rest-space gradient of hGlyphic + hPore (ignoring negligible warp Jacobian).
  const gEdge1 = [q1.g2[0] - q1.g1[0], q1.g2[1] - q1.g1[1], q1.g2[2] - q1.g1[2]];
  const dF1 = -_dss(0.02, 0.19, q1.edge) * aaPrimary;
  const dP1 = (_dss(0.08, 0.34, q1.edge) * (1 - 0.35 * q1.r1 * q1.r1)) * aaPrimary;
  const dP1r = (-0.70 * q1.r1 * smoothstep(0.08, 0.34, q1.edge)) * aaPrimary;
  const gH1c = [
    (0.0000085 * dP1 - (0.000028 + 0.000014 * age) * dF1) * gEdge1[0] + 0.0000085 * dP1r * q1.g1[0],
    (0.0000085 * dP1 - (0.000028 + 0.000014 * age) * dF1) * gEdge1[1] + 0.0000085 * dP1r * q1.g1[1],
    (0.0000085 * dP1 - (0.000028 + 0.000014 * age) * dF1) * gEdge1[2] + 0.0000085 * dP1r * q1.g1[2],
  ];

  // Triple-junction pore + intra-cell ostia gradient in q1 coordinate space.
  const d12 = q1.r2 - q1.r1, d23 = q1.r3 - q1.r2, d31 = q1.r3 - q1.r1;
  const invRho = 1 / Math.max(rhoJ, 1e-4);
  const gRho = [0, 1, 2].map((k) => (2 / 9) * invRho * (
    d12 * (q1.g2[k] - q1.g1[k]) +
    d23 * (q1.g3[k] - q1.g2[k]) +
    d31 * (q1.g3[k] - q1.g1[k])
  ));
  const dProfDU = (2 * uP) * (Math.exp(-uP2) - 0.27 * 0.30 * Math.exp(-0.30 * uP2));
  const dPoreDRho = dProfDU * (poreDepthScale / Math.max(0.04, pRad)) * aaPore;
  let gPoreC = [gRho[0] * dPoreDRho, gRho[1] * dPoreDRho, gRho[2] * dPoreDRho];
  if (effPoreSize > 0.58 && poreMask > 0.05) {
    const intraScale = Math.max(0.05, 0.075 + 0.11 * (effPoreSize - 0.50));
    const intraR = q1.r1 / intraScale;
    const intraOn = smoothstep(0.58, 0.85, effPoreSize) * smoothstep(0.35, 0.65, q1.h1);
    const i2 = intraR * intraR;
    const dIntra = (2 * intraR) * (Math.exp(-i2) - 0.24 * 0.32 * Math.exp(-0.32 * i2))
      * (0.68 * poreMask * intraOn * 0.000038 / intraScale) * aaPore;
    gPoreC = [gPoreC[0] + q1.g1[0] * dIntra, gPoreC[1] + q1.g1[1] * dIntra, gPoreC[2] + q1.g1[2] * dIntra];
  }

  const s1x = p1Freq / anisoX, s1y = p1Freq, s1z = p1Freq;
  const gx1 = gH1c[0] + gPoreC[0], gy1 = gH1c[1] + gPoreC[1], gz1 = gH1c[2] + gPoreC[2];
  let gradX = gx1 * s1x * T[0] + gy1 * s1y * B[0] + gz1 * s1z * N[0];
  let gradY = gx1 * s1x * T[1] + gy1 * s1y * B[1] + gz1 * s1z * N[1];
  let gradZ = gx1 * s1x * T[2] + gy1 * s1y * B[2] + gz1 * s1z * N[2];

  if (aaSecondary > 0.008) {
    const dF2 = -_dss(0.02, 0.21, q2.edge) * aaSecondary * -(0.000011 + 0.000006 * age);
    const gH2x = dF2 * (q2.g2[0] - q2.g1[0]);
    const gH2y = dF2 * (q2.g2[1] - q2.g1[1]);
    const gH2z = dF2 * (q2.g2[2] - q2.g1[2]);
    const t2x = (ca * T[0] - sa * B[0]) * 1.08, t2y = (ca * T[1] - sa * B[1]) * 1.08, t2z = (ca * T[2] - sa * B[2]) * 1.08;
    const b2x = sa * T[0] + ca * B[0], b2y = sa * T[1] + ca * B[1], b2z = sa * T[2] + ca * B[2];
    gradX += (gH2x * t2x + gH2y * b2x + gH2z * N[0]) * p2Freq;
    gradY += (gH2x * t2y + gH2y * b2y + gH2z * N[1]) * p2Freq;
    gradZ += (gH2x * t2z + gH2y * b2z + gH2z * N[2]) * p2Freq;
  }

  // Unresolved micro-normal slope variance folds into microfacet roughness (Toksvig / LEAN).
  const unresolvedVar =
    0.0115 * (1 - aaPrimary * aaPrimary) +
    0.0038 * (1 - aaSecondary * aaSecondary) +
    (0.0085 * effPoreSize * poreMask) * (1 - aaPore * aaPore);
  const effectiveRoughness = clamp(Math.sqrt(baseRoughness * baseRoughness + unresolvedVar), 0.16, 0.94);

  return {
    heightMeters,
    gradRest: [gradX || 0, gradY || 0, gradZ || 0],
    hGlyphic,
    hPore,
    furrow1,
    furrow2,
    plateau1,
    rhoJ,
    poreProfile,
    porePit: porePit * pPresent * poreMask * aaPore,
    poreLip: poreLip * pPresent * poreMask * aaPore,
    porePresent: pPresent,
    cavityAO,
    aaPrimary,
    aaSecondary,
    aaPore,
    unresolvedVar,
    effectiveRoughness,
  };
}

/**
 * Pure CPU mirror of the macro chromophore pass in `createRealisticSkinMaterial`:
 * Beer-Lambert eumelanin/hemoglobin mottling, solar-convexity clustered cellular freckles,
 * subcutaneous blue-green venous mottling, striae cutis, and male follicular beard shadow.
 */
export function evalSkinMacroChromophoresAt(restP, baseSkinLinear, skinAnat = [0.5, 0.0, 0.0, 0.5], {
  age = 0,
  seed = 55,
  freckles = null,
  stubble = 0,
  pixFoot = 0.0002,
} = {}) {
  const skinSeed = ((Math.abs(seed | 0) * 1.6180339) % 97) + 1.13;
  const prof = skinChromophoreProfile(baseSkinLinear);
  const solarConvexity = clamp(skinAnat[0] ?? 0, 0, 1);
  const veinMask = clamp(skinAnat[1] ?? 0, 0, 1);
  const fibrousAniso = clamp(skinAnat[2] ?? 0, -1, 1);
  const isBeardZone = (skinAnat[3] ?? 0) < -0.01 ? 1 : 0;

  const freckleAmt = freckles != null
    ? clamp(freckles, 0, 1.5)
    : (0.18 + 0.62 * _cgHash(skinSeed, 3.7, 9.1)) * prof.freckleBase;

  // 1. Low-frequency warped Beer-Lambert melanin & hemoglobin mottling (never flat grey clouds).
  const warpX = (_cgNoise(restP[0] * 14 + skinSeed, restP[1] * 14, restP[2] * 14) - 0.5) * 0.06;
  const warpZ = (_cgNoise(restP[0] * 14, restP[1] * 14 + 9.2, restP[2] * 14 + skinSeed) - 0.5) * 0.06;
  const mBroad = _cgFbm((restP[0] + warpX) * 11 + skinSeed, restP[1] * 11, (restP[2] + warpZ) * 11) - 0.5;
  const mMid = _cgFbm(restP[0] * 28 + 5.1, restP[1] * 28 + skinSeed, restP[2] * 28) - 0.5;
  const capFine = _cgFbm(restP[0] * 82 + 11.7, restP[1] * 82, restP[2] * 82 + 4.3) - 0.5;

  const dMel = mBroad * 0.095 + mMid * 0.045 + 0.045 * solarConvexity * (0.4 + 0.6 * prof.melaninShield);
  const dHeme = (mBroad * 0.055 + capFine * 0.065) * prof.melaninShield;

  let r = baseSkinLinear[0] * Math.exp(-dMel * 0.58 - dHeme * 0.08);
  let g = baseSkinLinear[1] * Math.exp(-dMel * 0.96 - dHeme * 0.80);
  let b = baseSkinLinear[2] * Math.exp(-dMel * 1.40 - dHeme * 0.68);

  // 2. Solar-convexity clustered organic "Coast-of-Maine" freckles (3 scales + fine edge warp).
  let freckleMask = 0;
  if (freckleAmt > 0.01 && solarConvexity > 0.02) {
    const rawCluster = smoothstep(0.34, 0.64, _cgFbm(restP[0] * 23 + skinSeed, restP[1] * 23, restP[2] * 23));
    const shelfBoost = 0.45 * smoothstep(0.68, 0.96, solarConvexity);
    const cluster = mix(rawCluster, 1.0, shelfBoost);
    const wf = _cgFbm(restP[0] * 340 + skinSeed * 1.3, restP[1] * 340, restP[2] * 340) - 0.5;
    const wx = restP[0] + wf * 0.00075;
    const wy = restP[1] + wf * 0.00055;
    const wz = restP[2] - wf * 0.00060;
    const evalLayer = (freq, thresh, rMin, salt) => {
      const v = _voronoi3(wx * freq + salt, wy * freq + salt * 0.7, wz * freq);
      const present = smoothstep(thresh, thresh + 0.14, v.h1);
      const rad = rMin + 0.26 * _fract(v.h1 * 17.3);
      const aa = Math.max(0.05, pixFoot * freq * 0.85);
      return (1 - smoothstep(rad - aa, rad + aa, v.r1)) * present;
    };
    const f0 = evalLayer(155, 0.58, 0.16, skinSeed + 7.7) * 0.52;
    const f1 = evalLayer(260, 0.32, 0.22, skinSeed);
    const f2 = evalLayer(430, 0.40, 0.20, skinSeed + 19.3) * 0.75;
    const f3 = evalLayer(680, 0.38, 0.18, skinSeed + 31.1) * 0.36;
    freckleMask = clamp((f0 + f1 + f2 + f3) * cluster * solarConvexity * (0.72 + 0.28 * age), 0, 1);
    const freckleOD = freckleMask * freckleAmt * 0.42;
    r *= Math.exp(-freckleOD * 0.54);
    g *= Math.exp(-freckleOD * 0.96);
    b *= Math.exp(-freckleOD * 1.45);
  }

  // 3. Faint blue-green subcutaneous venous mottling (low-contrast warped ridged noise band).
  let veinNet = 0;
  if (veinMask > 0.01) {
    const vwx = (_cgFbm(restP[0] * 18 + 3.1, restP[1] * 18, restP[2] * 18) - 0.5) * 0.08;
    const vwy = (_cgFbm(restP[0] * 18, restP[1] * 18 + 8.7, restP[2] * 18) - 0.5) * 0.08;
    const n1 = 1 - Math.abs(_cgNoise((restP[0] + vwx) * 32 + skinSeed, (restP[1] + vwy) * 32, restP[2] * 32) * 2 - 1);
    const n2 = 1 - Math.abs(_cgNoise((restP[0] - vwy) * 64, (restP[1] + vwx) * 64 + 7.2, restP[2] * 64) * 2 - 1);
    veinNet = clamp((Math.pow(n1, 5.2) * 0.72 + Math.pow(n2, 6.0) * 0.42) * veinMask * prof.melaninShield, 0, 1);
    r = mix(r, r * 0.84, veinNet * 0.26);
    g = mix(g, g * 0.94, veinNet * 0.26);
    b = mix(b, b * 0.985, veinNet * 0.26);
  }

  // 4. Striae cutis (stretch marks: low-contrast, slightly lighter & shinier, smoothed micro-normal).
  let striaeMask = 0;
  let roughDelta = 0;
  let microSmooth = 1;
  if (fibrousAniso < -0.01) {
    const strZone = -fibrousAniso;
    const sWarp = (_cgFbm(restP[0] * 26 + skinSeed, restP[1] * 16, restP[2] * 26) - 0.5) * 0.85;
    const ridge = 1 - Math.abs(Math.sin((restP[0] * 135 + restP[2] * 135 + sWarp * 4.5 + _cgNoise(restP[0] * 22, restP[1] * 22, restP[2] * 22) * 2.1) * Math.PI));
    striaeMask = smoothstep(0.76, 0.96, ridge) * strZone * smoothstep(0.35, 0.72, _cgNoise(restP[0] * 19 + 4.1, restP[1] * 19, restP[2] * 19));
    r *= 1 + 0.036 * striaeMask;
    g *= 1 + 0.033 * striaeMask;
    b *= 1 + 0.038 * striaeMask;
    roughDelta -= 0.055 * striaeMask;
    microSmooth = 1 - 0.65 * striaeMask;
  }

  // 5. Male lower-face sub-epidermal follicular beard shadow.
  let stubbleMask = 0;
  if (isBeardZone && stubble > 0.01) {
    stubbleMask = clamp(stubble, 0, 1);
    r = mix(r, r * 0.88, stubbleMask * 0.18);
    g = mix(g, g * 0.92, stubbleMask * 0.18);
    b = mix(b, b * 0.94, stubbleMask * 0.18);
  }

  return {
    color: [r, g, b],
    dMel,
    dHeme,
    freckleMask,
    veinNet,
    striaeMask,
    stubbleMask,
    roughDelta,
    microSmooth,
  };
}

const NEAREST = cellSearch({ lo: '0.16', span: '0.68', reach: 0, hit: 'if ( dist2 < d1 ) { d1 = dist2; h = jit.x; }' });
const NEAREST_3 = cellSearch({ lo: '0.16', span: '0.68', reach: 1, hit: `if ( dist2 < d1 ) {
    d3 = d2; h3 = h2; r3v = r2v; d2 = d1; h2 = h1; r2v = r1v; d1 = dist2; h1 = jit.x; r1v = r;
  } else if ( dist2 < d2 ) {
    d3 = d2; h3 = h2; r3v = r2v; d2 = dist2; h2 = jit.x; r2v = r;
  } else if ( dist2 < d3 ) {
    d3 = dist2; h3 = jit.x; r3v = r;
  }` });

const REALISTIC_SKIN_GLSL = /* glsl */`
vec3 hbMacroN;
vec3 hbMesoN;
vec3 hbLangerVec;
float hbCurvM;
float hbTranslucency;
float hbOilWeight;
float hbPoreVal;
float hbPoreLip;
float hbHandMask;
float hbHandAO;
float hbHandDorsal;
float hbDamageWet;
float hbDamageSpecOcc;
float hbMucosalWet;
float hbLipSulcusOcc;
float hbSulciVal;
float hbMicroCavityAO;
float hbFibrous;
float hbStriaeSmooth;
float hbCavitySpecOcc;
vec3 hbMicroGradRest;

// Exact derivative of smoothstep on [a, b].
float hbDss( float a, float b, float x ) {
  float t = clamp( ( x - a ) / ( b - a ), 0.0, 1.0 );
  return ( 6.0 * t * ( 1.0 - t ) ) / ( b - a );
}

// Energy-normalized C1 pre-integrated dual-Gaussian wrap diffuse ramp.
vec3 hbPreIntegratedRamp( float ndl, vec3 w ) {
  vec3 cw = max( w, vec3( 0.001 ) );
  vec3 u = clamp( ( ndl + cw ) / ( 1.0 + cw ), 0.0, 1.0 );
  return u * u * ( 3.0 - 2.0 * u );
}

// Dimensionally exact dual view-space normal perturbation separating meso-scale relief
// [wrinkles, moles, damages] from analytical micro-scale gradients [glyphic Voronoi, pores].
void hbPerturbMesoMicroGrad( vec3 surfPos, vec3 surfNorm, float hMeso, vec2 dMicro, float faceDir, out vec3 outMesoN, out vec3 outMicroN ) {
  vec3 vSigmaX = dFdx( surfPos );
  vec3 vSigmaY = dFdy( surfPos );
  vec3 R1 = cross( vSigmaY, surfNorm );
  vec3 R2 = cross( surfNorm, vSigmaX );
  float fDet = dot( vSigmaX, R1 ) * faceDir;
  float denom = max( 1e-11, abs( fDet ) );
  float sDet = sign( fDet );
  vec2 dMeso = vec2( dFdx( hMeso ), dFdy( hMeso ) );
  vec3 gMeso = sDet * ( dMeso.x * R1 + dMeso.y * R2 );
  vec3 gTotal = sDet * ( ( dMeso.x + dMicro.x ) * R1 + ( dMeso.y + dMicro.y ) * R2 );
  outMesoN = normalize( denom * surfNorm - gMeso );
  outMicroN = normalize( denom * surfNorm - gTotal );
}

// Smooth wrapper retained for external diagnostics and compatibility.
void hbPerturbMesoMicroHeight( vec3 surfPos, vec3 surfNorm, float hMeso, float hMicro, float faceDir, out vec3 outMesoN, out vec3 outMicroN ) {
  hbPerturbMesoMicroGrad( surfPos, surfNorm, hMeso, vec2( dFdx( hMicro ), dFdy( hMicro ) ), faceDir, outMesoN, outMicroN );
}

// Smooth anatomical Langer tension cleavage direction tangent to the skin surface.
vec3 hbLangerDir( vec3 restP, vec3 restN, float isHead ) {
  vec3 n = normalize( restN + vec3( 0.0, 0.0, 1e-7 ) );
  vec3 dir;
  if ( isHead > 0.5 ) {
    float side = restP.x >= 0.0 ? 1.0 : -1.0;
    dir = vec3( 1.0, 0.28 * side * sin( ( restP.y - 1.46 ) * 26.0 ), 0.14 * side );
  } else if ( abs( restP.x ) > 0.155 && restP.y > 0.72 ) {
    dir = vec3( 0.18 * sign( restP.x + 1e-5 ), 1.0, 0.22 );
  } else if ( restP.y < 0.84 ) {
    dir = vec3( 0.16 * sign( restP.x + 1e-5 ), 1.0, 0.18 );
  } else {
    dir = vec3( 1.0, 0.24 * sign( restP.x + 1e-5 ) * ( restP.z >= 0.0 ? 1.0 : -1.0 ), 0.15 );
  }
  return normalize( dir - n * dot( dir, n ) + vec3( 1e-6, 0.0, 0.0 ) );
}

${CELL_GLSL}
// 3D Voronoi returning sorted distances r1 <= r2 <= r3, cell hashes, and unit direction gradients.
void hbVoronoi3Grad( vec3 p, out vec3 r123, out vec3 h123, out vec3 g1, out vec3 g2, out vec3 g3 ) {
  float d1 = 9.0, d2 = 9.0, d3 = 9.0;
  float h1 = 0.0, h2 = 0.0, h3 = 0.0;
  vec3 r1v = vec3( 0.0 ), r2v = vec3( 0.0 ), r3v = vec3( 0.0 );
  ${NEAREST_3}
  r123 = sqrt( vec3( d1, d2, d3 ) );
  h123 = vec3( h1, h2, h3 );
  g1 = -r1v / max( r123.x, 1e-4 );
  g2 = -r2v / max( r123.y, 1e-4 );
  g3 = -r3v / max( r123.z, 1e-4 );
}

// 3D Voronoi returning sorted distances r1 <= r2 <= r3 and cell hashes h1, h2, h3.
void hbVoronoi3( vec3 p, out vec3 r123, out vec3 h123 ) {
  vec3 g1, g2, g3;
  hbVoronoi3Grad( p, r123, h123, g1, g2, g3 );
}

// One size of freckles: a spot around the nearest feature point, unless that is further away than a spot can reach.
float hbFreckleLayer( vec3 p, float presLo, float presHi, float radius, float aa ) {
  float reach = radius + 0.26 + aa;
  float d1 = reach * reach;
  float h = 0.0;
  ${NEAREST}
  float rad = radius + 0.26 * fract( h * 17.3 );
  return ( 1.0 - smoothstep( rad - aa, rad + aa, sqrt( d1 ) ) ) * smoothstep( presLo, presHi, h );
}

// Clustered organic Coast-of-Maine 3D freckles masked by solar exposure & convexity.
float hbEvalFreckles( vec3 restP, float pixFoot, float skinSeed, float solarConv ) {
  float rawCluster = smoothstep( 0.34, 0.64, cgFbm( restP * 23.0 + skinSeed ) );
  float cluster = mix( rawCluster, 1.0, 0.45 * smoothstep( 0.68, 0.96, solarConv ) );
  if ( cluster < 0.01 ) return 0.0;
  float wf = cgFbm( restP * 340.0 + skinSeed * 1.3 ) - 0.5;
  vec3 wp = restP + vec3( wf * 0.00075, wf * 0.00055, -wf * 0.00060 );
  float total = 0.0;
  total += hbFreckleLayer( wp * 155.0 + skinSeed + 7.7, 0.58, 0.72, 0.16, max( 0.05, pixFoot * 131.75 ) ) * 0.52;
  total += hbFreckleLayer( wp * 260.0 + skinSeed, 0.32, 0.46, 0.22, max( 0.05, pixFoot * 221.0 ) );
  total += hbFreckleLayer( wp * 430.0 + skinSeed + 19.3, 0.40, 0.54, 0.20, max( 0.05, pixFoot * 365.5 ) ) * 0.75;
  total += hbFreckleLayer( wp * 680.0 + skinSeed + 31.1, 0.38, 0.52, 0.18, max( 0.05, pixFoot * 578.0 ) ) * 0.36;
  return clamp( total * cluster, 0.0, 1.0 );
}

// Two-scale domain-warped Voronoi glyphic micro-relief + furrow-junction raised-lip pores.
// Returns vec4: x = hGlyphic [m], y = hPore [m], z = furrowSum [0..1], w = porePit [0..1].
// Also outputs exact analytical 3D rest-space gradient outGradRest [m/m] for stipple-free normals.
vec4 hbEvalGlyphicAndPores(
  vec3 restP,
  vec3 restN,
  float isHead,
  float poreSize,
  float poreMask,
  float ageT,
  float skinSeed,
  float aaPrimary,
  float aaSecondary,
  float aaPore,
  out float outLip,
  out float outFollicle,
  out vec3 outGradRest
) {
  outLip = 0.0;
  outFollicle = 0.0;
  outGradRest = vec3( 0.0 );
  if ( aaPrimary < 0.004 && aaSecondary < 0.004 && aaPore < 0.004 ) return vec4( 0.0 );

  // Stable constant orthonormal frame avoids restP * dT/dy distortion on tall regions [y ~ 1.5 m].
  float anisoX = isHead > 0.5 ? 1.24 : 1.12;
  float u = restP.x;
  float v = restP.y;
  float w = restP.z;

  // Low-amplitude 3D fBm domain warp breaks pure Voronoi regularity.
  vec3 wp = restP * 920.0;
  vec3 warp = vec3(
    cgFbm( wp + skinSeed ) - 0.5,
    cgFbm( wp + vec3( 0.0, skinSeed * 1.7, 4.3 ) ) - 0.5,
    cgNoise( wp + vec3( 7.1, 0.0, skinSeed ) ) - 0.5
  ) * 0.00019;

  vec3 p1Coord = vec3( ( u / anisoX ) + warp.x, v + warp.y, w + warp.z ) * 1580.0;
  vec3 r123, h123, g1, g2, g3;
  hbVoronoi3Grad( p1Coord, r123, h123, g1, g2, g3 );
  float edge1 = r123.y - r123.x;
  float furrow1 = ( 1.0 - smoothstep( 0.02, 0.19, edge1 ) ) * aaPrimary;
  float plateau1 = smoothstep( 0.08, 0.34, edge1 ) * ( 1.0 - 0.35 * r123.x * r123.x ) * aaPrimary;

  float f1Amp = 0.000028 + 0.000014 * ageT;
  float dF1 = -hbDss( 0.02, 0.19, edge1 ) * aaPrimary;
  float dP1 = hbDss( 0.08, 0.34, edge1 ) * ( 1.0 - 0.35 * r123.x * r123.x ) * aaPrimary;
  float dP1r = -0.70 * r123.x * smoothstep( 0.08, 0.34, edge1 ) * aaPrimary;
  vec3 gC1 = ( 0.0000085 * dP1 - f1Amp * dF1 ) * ( g2 - g1 ) + ( 0.0000085 * dP1r ) * g1;

  float furrow2 = 0.0;
  vec3 gRest2 = vec3( 0.0 );
  if ( aaSecondary > 0.008 ) {
    float ca = 0.848, sa = 0.530;
    vec3 p2Coord = vec3( ( u * ca - v * sa ) * 1.08 + warp.x * 1.1, u * sa + v * ca + warp.y * 1.1, w + warp.z ) * 2940.0;
    vec3 r2, h2, g21, g22, g23;
    hbVoronoi3Grad( p2Coord, r2, h2, g21, g22, g23 );
    float edge2 = r2.y - r2.x;
    furrow2 = ( 1.0 - smoothstep( 0.02, 0.21, edge2 ) ) * aaSecondary;
    float f2Amp = 0.000011 + 0.000006 * ageT;
    vec3 gC2 = ( f2Amp * hbDss( 0.02, 0.21, edge2 ) * aaSecondary ) * ( g22 - g21 );
    gRest2 = vec3(
      gC2.x * ca * 1.08 + gC2.y * sa,
      -gC2.x * sa * 1.08 + gC2.y * ca,
      gC2.z
    ) * 2940.0;
  }

  float hPore = 0.0;
  float porePit = 0.0;
  vec3 gPoreC = vec3( 0.0 );
  if ( aaPore > 0.008 && poreMask > 0.01 ) {
    float d12 = r123.y - r123.x;
    float d23 = r123.z - r123.y;
    float d31 = r123.z - r123.x;
    float rhoJ = sqrt( ( 2.0 / 9.0 ) * ( d12 * d12 + d23 * d23 + d31 * d31 ) );
    vec3 gRho = ( 2.0 / 9.0 / max( rhoJ, 1e-4 ) ) * ( d12 * ( g2 - g1 ) + d23 * ( g3 - g2 ) + d31 * ( g3 - g1 ) );
    float jKeyA = fract( ( h123.x + h123.y + h123.z ) * 13.37 + skinSeed * 0.37 );
    float jKeyB = fract( ( h123.x * h123.y + h123.y * h123.z + h123.z * h123.x ) * 41.91 + skinSeed * 0.71 );
    float pCluster = 0.38 + 0.62 * smoothstep( 0.32, 0.72, cgFbm( restP * 34.0 + skinSeed ) );
    float effSize = clamp( poreSize, 0.0, 1.0 );
    float pRad = ( 0.095 + 0.145 * effSize ) * ( 0.78 + 0.44 * jKeyA );
    float pPresent = smoothstep( 0.18, 0.32, jKeyB + 0.52 * effSize + 0.28 * pCluster - 0.15 );

    float pRadSafe = max( 0.04, pRad );
    float uP = rhoJ / pRadSafe;
    float uP2 = uP * uP;
    float pProf = 0.27 * exp( -0.30 * uP2 ) - exp( -uP2 );
    float dProfDU = ( 2.0 * uP ) * ( exp( -uP2 ) - 0.081 * exp( -0.30 * uP2 ) );
    float pitJ = exp( -uP2 ) * pPresent;
    float lipJ = max( 0.0, pProf ) * pPresent;
    float depthSc = ( 0.000032 + 0.000028 * effSize ) * ( 0.76 + 0.48 * jKeyA ) * pPresent * poreMask;

    gPoreC = gRho * ( dProfDU * depthSc / pRadSafe * aaPore );

    float cellOstia = 0.0;
    if ( effSize > 0.58 ) {
      float intraScale = max( 0.05, 0.075 + 0.11 * ( effSize - 0.50 ) );
      float intraR = r123.x / intraScale;
      float intraOn = smoothstep( 0.58, 0.85, effSize ) * smoothstep( 0.35, 0.65, h123.x );
      float i2 = intraR * intraR;
      cellOstia = ( 0.24 * exp( -0.32 * i2 ) - exp( -i2 ) ) * intraOn * 0.68 * poreMask;
      float dIntra = ( 2.0 * intraR ) * ( exp( -i2 ) - 0.0768 * exp( -0.32 * i2 ) )
        * ( intraOn * 0.68 * poreMask * 0.000038 / intraScale * aaPore );
      gPoreC += g1 * dIntra;
      pitJ = max( pitJ, exp( -i2 ) * intraOn * 0.72 );
    }

    hPore = ( pProf * depthSc + cellOstia * 0.000038 ) * aaPore;
    porePit = pitJ * poreMask * aaPore;
    outLip = lipJ * poreMask * aaPore;
    outFollicle = smoothstep( 0.35, 0.85, pitJ ) * aaPore * step( 0.32, jKeyA );
  }

  vec3 gSum1 = gC1 + gPoreC;
  vec3 gRest1 = vec3( gSum1.x * ( 1580.0 / anisoX ), gSum1.y * 1580.0, gSum1.z * 1580.0 );
  outGradRest = gRest1 + gRest2;

  float hGlyphic = ( 0.0000085 * plateau1 )
    - ( f1Amp * furrow1 )
    - ( ( 0.000011 + 0.000006 * ageT ) * furrow2 );
  float furrowSum = clamp( furrow1 * 0.76 + furrow2 * 0.40, 0.0, 1.0 );
  return vec4( hGlyphic, hPore, furrowSum, porePit );
}

// Fast fallback cellular pores (kept for wound-pulled pore evaluation compatibility).
float hbCellularPores( vec3 p ) {
  vec3 r123, h123;
  hbVoronoi3( p, r123, h123 );
  return pow( max( 0.0, 1.0 - r123.x / 0.48 ), 1.70 );
}

void RE_Direct_RealisticSkin( const in IncidentLight directLight, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in PhysicalMaterial material, inout ReflectedLight reflectedLight ) {
  vec3 L = directLight.direction;
  vec3 V = geometryViewDir;
  float rawNdl = dot( geometryNormal, L );
  float mesoNdl = dot( hbMesoN, L );
  float flatNdl = dot( hbMacroN, L );

  // 1. Pre-integrated dual-Gaussian chromatic subsurface scattering [dipole radii red > green > blue].
  //    Active across face, body, and high-curvature fingers, palms, ears, nostrils, and lips.
  vec3 mfpM = vec3( 0.00285, 0.00138, 0.00066 ) * ( 0.68 + 0.62 * hbTranslucency );
  vec3 theta = clamp(
    hbCurvM * mfpM + vec3( 0.16, 0.082, 0.038 ) * ( 0.72 + 0.45 * hbTranslucency ),
    vec3( 0.06, 0.03, 0.015 ),
    vec3( 0.92, 0.50, 0.26 )
  );
  if ( hbFibrous > 0.01 ) {
    float langDot = abs( dot( hbLangerVec, L ) );
    theta *= mix( 1.0, 0.82 + 0.42 * langDot, hbFibrous * 0.65 );
  }
  vec3 sssMeso = hbPreIntegratedRamp( mesoNdl, theta * 0.30 );
  vec3 sssMacro = hbPreIntegratedRamp( flatNdl, theta );
  vec3 sssDiff = 0.32 * sssMeso + 0.68 * sssMacro;
  sssDiff.b = mix( sssDiff.b, saturate( rawNdl ), 0.16 );
  sssDiff = pow( max( sssDiff, vec3( 0.0 ) ), vec3( 0.92, 0.985, 1.02 ) );

  // Melanin-filtered hemoglobin shadow-terminator warmth [gated to front/side illumination].
  float frontKeyGate = smoothstep( -0.25, 0.25, dot( V, L ) + 0.35 );
  float penumbra = exp( -pow( ( flatNdl + 0.04 ) / 0.24, 2.0 ) ) * ( 1.0 - 0.65 * saturate( flatNdl ) );
  vec3 terminatorBleed = vec3( 0.052, 0.012, 0.004 ) * penumbra * frontKeyGate
    * ( 0.55 + 0.55 * hbTranslucency ) * ( 0.42 + 0.58 * uMelShield );

  // 2. Thin-tissue forward/back-scattering transmission [ears, nostrils, lips, fingers, webs].
  vec3 transDir = normalize( -L + hbMacroN * 0.38 );
  float backLight = pow( saturate( dot( V, transDir ) ), 2.6 ) * smoothstep( 0.28, -0.52, flatNdl );
  float edgeRim = pow( 1.0 - saturate( dot( hbMacroN, V ) ), 3.0 ) * pow( saturate( dot( -V, L ) ), 1.5 );
  vec3 thinScatter = vec3( 0.44, 0.082, 0.022 ) * ( backLight * 0.62 + edgeRim * 0.26 )
    * ( hbTranslucency * hbTranslucency );

  vec3 halfDir = normalize( L + V );
  float voh = saturate( dot( V, halfDir ) );
  // Non-plain-dielectric skin Fresnel: tight stratum-corneum n ~ 1.55 (F0 ~ 0.046) with damped grazing.
  vec3 tightF0 = vec3( 0.046 );
  float tightF90 = clamp( 0.88 - 0.35 * hbMicroCavityAO, 0.45, 0.90 );
  vec3 broadF0 = vec3( 0.024 );
  float broadRough = clamp( material.roughness * mix( 1.32, 1.18, hbHandMask ), 0.56, 0.92 );
  float broadF90 = clamp( 0.46 - 0.24 * broadRough, 0.18, 0.45 );

  vec3 Fdiff = F_Schlick( mix( broadF0, tightF0, clamp( hbOilWeight * 0.85, 0.0, 1.0 ) ), mix( broadF90, tightF90, 0.45 ), voh );
  reflectedLight.directDiffuse += ( sssDiff + terminatorBleed + thinScatter )
    * directLight.color * BRDF_Lambert( material.diffuseContribution ) * ( 1.0 - Fdiff );

  // 3. Cooperating two-lobe skin specular on distinct normals:
  //    - Tight stratum-corneum / sebum lobe evaluated on full micro-normal (geometryNormal).
  //    - Broad dermal-interface lobe evaluated on smoother meso-normal so micro-normals never tilt it.
  vec3 wideN = normalize( mix( hbMesoN, geometryNormal, 0.28 ) );
  float ndlWide = saturate( dot( wideN, L ) );
  float ndlTight = saturate( rawNdl );

  PhysicalMaterial wideMat = material;
  wideMat.roughness = broadRough;
  wideMat.specularColor = broadF0;
  wideMat.specularF90 = broadF90;

  PhysicalMaterial tightMat = material;
  float minTightR = mix( mix( 0.37, 0.27, uIsHead ), 0.22, hbHandMask );
  float bodyTightScale = mix( 0.68, 0.48, uIsHead );
  tightMat.roughness = clamp( material.roughness * mix( bodyTightScale, mix( 0.72, 0.62, hbHandDorsal ), hbHandMask ) - 0.03 * hbPoreLip, minTightR, 0.58 );
  tightMat.specularColor = tightF0;
  tightMat.specularF90 = tightF90;

  if ( hbMucosalWet > 0.005 ) {
    wideMat.roughness = mix( wideMat.roughness, clamp( material.roughness * 1.15, 0.34, 0.62 ), hbMucosalWet * 0.65 );
    tightMat.roughness = mix( tightMat.roughness, clamp( 0.115 + 0.08 * material.roughness, 0.125, 0.215 ), hbMucosalWet );
    tightMat.specularF90 = mix( tightMat.specularF90, 0.96, hbMucosalWet * 0.75 );
  }
  if ( hbDamageWet > 0.005 ) {
    wideMat.roughness = mix( wideMat.roughness, clamp( material.roughness * 2.35, 0.15, 0.46 ), hbDamageWet * 0.78 );
    tightMat.roughness = mix( tightMat.roughness, clamp( material.roughness, 0.045, 0.22 ), hbDamageWet );
    tightMat.specularF90 = mix( tightMat.specularF90, 1.0, hbDamageWet );
  }

  vec3 specWide = BRDF_GGX( L, V, wideN, wideMat ) * ndlWide;
  vec3 specTight = BRDF_GGX( L, V, geometryNormal, tightMat ) * ndlTight;
  float handOilMix = mix( clamp( hbOilWeight * 1.2, 0.020, 0.055 ), clamp( hbOilWeight * 2.1, 0.048, 0.085 ), hbHandDorsal );
  float skinOilGain = mix( 0.40, 0.60, uIsHead );
  float oilMix = mix( clamp( hbOilWeight * skinOilGain, 0.025, 0.36 ), handOilMix, hbHandMask );
  if ( hbMucosalWet > 0.005 ) {
    oilMix = mix( oilMix, 0.56, hbMucosalWet );
  }
  if ( hbDamageWet > 0.005 ) {
    oilMix = mix( oilMix, clamp( hbOilWeight * 1.38, 0.56, 0.94 ), hbDamageWet );
  }
  vec3 dualSpec = mix( specWide, specTight, oilMix ) * ( 1.0 + 0.18 * hbMucosalWet + 0.32 * hbDamageWet );
  float specOcc = ( 1.0 - 0.72 * hbHandAO ) * ( 1.0 - hbLipSulcusOcc ) * hbDamageSpecOcc * hbCavitySpecOcc;
  reflectedLight.directSpecular += directLight.color * dualSpec * material.multiScatteringCompensation * specOcc;

  // Corneocyte / vellus asperity grazing micro-sheen occluded inside creases and pores.
  float asperity = pow( 1.0 - saturate( dot( hbMesoN, V ) ), 3.6 ) * saturate( mesoNdl + 0.22 );
  float aspAmt = mix( 0.012, mix( 0.014, 0.026, hbHandDorsal ), hbHandMask );
  reflectedLight.directSpecular += directLight.color * ( aspAmt * asperity ) * specOcc;
}

void RE_IndirectDiffuse_RealisticSkin( const in vec3 irradiance, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in PhysicalMaterial material, inout ReflectedLight reflectedLight ) {
  RE_IndirectDiffuse_Physical( irradiance, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );
  // Subtle warm dermal scatter in ambient/shadow fill so skin never turns dead slate-grey in shadow.
  float grazing = pow( 1.0 - saturate( dot( hbMacroN, geometryViewDir ) ), 2.0 );
  reflectedLight.indirectDiffuse *= mix( vec3( 1.04, 0.985, 0.96 ), vec3( 1.12, 0.95, 0.91 ), 0.35 * hbTranslucency + 0.25 * grazing );
}

#undef RE_Direct
#define RE_Direct RE_Direct_RealisticSkin
#undef RE_IndirectDiffuse
#define RE_IndirectDiffuse RE_IndirectDiffuse_RealisticSkin
`;

/**
 * Physical skin material with five-scale procedural relief (chromophore mottling, freckles,
 * veins, striae, Langer-aligned two-scale Voronoi glyphic network, furrow-junction raised-lip
 * pores, cavity AO, normal-variance roughness), curvature-scaled chromatic SSS, and dual-lobe
 * stratum-corneum / dermal-interface specular.
 */
export function createRealisticSkinMaterial(colorLinear, {
  age = 0,
  isHead = false,
  skinMarkTex = null,
  seed = 55,
  sex = 'female',
  beard = 'none',
  freckles = null,
} = {}) {
  const baseColor = new THREE.Color().setRGB(...colorLinear, THREE.LinearSRGBColorSpace);
  const prof = skinChromophoreProfile(colorLinear);
  const skinSeedVal = ((Math.abs(seed | 0) * 1.6180339) % 97) + 1.13;
  const freckleAmtVal = freckles != null
    ? clamp(freckles, 0, 1.5)
    : (0.28 + 0.64 * _cgHash(skinSeedVal, 3.7, 9.1)) * prof.freckleBase;
  const stubbleAmtVal = sex === 'male'
    ? (beard === 'stubble' ? 0.82 : /^(full|goatee|moustache)$/.test(beard ?? '') ? 0.50 : 0.28)
    : 0.0;

  const mat = new THREE.MeshPhysicalMaterial({
    color: baseColor,
    vertexColors: true,
    roughness: 1.0, // driven directly by vSkinParam.x
    metalness: 0,
    ior: 1.55, // stratum corneum refractive index (F0 ~ 0.046)
    specularIntensity: 0.92,
  });

  const uAge = { value: age };
  const uIsHead = { value: isHead ? 1.0 : 0.0 };
  const uSkinSeed = { value: skinSeedVal };
  const uFreckleAmt = { value: freckleAmtVal };
  const uStubbleAmt = { value: stubbleAmtVal };
  const uMelShield = { value: prof.melaninShield };
  const uDamageCount = { value: 0 };
  const uDamageTex = { value: getEmptyDamageTexture() };
  const uSkinMarkTex = { value: skinMarkTex ?? emptySkinMarksTexture() };
  const uSkinMarkMoles = { value: 0 };
  const uSkinMarkBirths = { value: 0 };
  const uAxillaStyle = { value: new THREE.Vector4(0, 0, 0, 0) };
  const uAxillaColor = { value: new THREE.Color(0x1f1712) };
  const uHeadEyeL = { value: new THREE.Vector4(0.0315, 1.542, 0.112, 0.026) };
  const uHeadEyeR = { value: new THREE.Vector4(-0.0315, 1.542, 0.112, 0.026) };
  const uHeadMouth = { value: new THREE.Vector4(0.0, 1.472, 0.125, 0.0235) };
  const uHeadNose = { value: new THREE.Vector4(0.0, 1.508, 0.136, 1.0) };
  const uHeadLipTint = { value: new THREE.Vector4(0.0, 0.0, 0.0, 0.0) };
  const uHeadBaseSkin = { value: new THREE.Vector4(colorLinear[0], colorLinear[1], colorLinear[2], sex === 'female' ? 1.0 : 0.0) };
  const skinMarkBuf = new Float32Array(120 * 4);
  mat.userData.uniforms = {
    uAge,
    uIsHead,
    uSkinSeed,
    uFreckleAmt,
    uStubbleAmt,
    uMelShield,
    uDamageCount,
    uDamageTex,
    uSkinMarkTex,
    uSkinMarkMoles,
    uSkinMarkBirths,
    uAxillaStyle,
    uAxillaColor,
    uHeadEyeL,
    uHeadEyeR,
    uHeadMouth,
    uHeadNose,
    uHeadLipTint,
    uHeadBaseSkin,
  };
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
    shader.uniforms.uSkinSeed = mat.userData.uniforms.uSkinSeed;
    shader.uniforms.uFreckleAmt = mat.userData.uniforms.uFreckleAmt;
    shader.uniforms.uStubbleAmt = mat.userData.uniforms.uStubbleAmt;
    shader.uniforms.uMelShield = mat.userData.uniforms.uMelShield;
    shader.uniforms.uDamageCount = mat.userData.damageState?.countBox ?? mat.userData.uniforms.uDamageCount;
    shader.uniforms.uDamageTex = mat.userData.uniforms.uDamageTex;
    shader.uniforms.uSkinMarkTex = mat.userData.uniforms.uSkinMarkTex;
    if (!isHead) {
      shader.uniforms.uAxillaStyle = mat.userData.uniforms.uAxillaStyle;
      shader.uniforms.uAxillaColor = mat.userData.uniforms.uAxillaColor;
    } else {
      shader.uniforms.uHeadEyeL = mat.userData.uniforms.uHeadEyeL;
      shader.uniforms.uHeadEyeR = mat.userData.uniforms.uHeadEyeR;
      shader.uniforms.uHeadMouth = mat.userData.uniforms.uHeadMouth;
      shader.uniforms.uHeadNose = mat.userData.uniforms.uHeadNose;
      shader.uniforms.uHeadLipTint = mat.userData.uniforms.uHeadLipTint;
      shader.uniforms.uHeadBaseSkin = mat.userData.uniforms.uHeadBaseSkin;
    }

    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', `#include <common>\nattribute vec3 restPos;\nattribute vec4 restNorm;\nattribute vec4 skinParam;\nattribute vec4 skinAnat;\nvarying vec3 vRestP;\nvarying vec4 vRestN;\nvarying vec4 vSkinP;\nvarying vec4 vSkinAnat;${isHead ? '\nattribute vec4 creaseCoord;\nattribute vec4 lipCoord;\nvarying vec4 vCreaseC;\nvarying vec4 vLipC;' : '\nattribute vec4 handCoord;\nattribute vec4 fingerCoord;\nattribute vec4 navelCoord;\nattribute vec4 navelMorph;\nattribute vec4 axillaCoord;\nvarying vec4 vHandC;\nvarying vec4 vFingerC;\nvarying vec4 vNavelC;\nvarying vec4 vNavelM;\nvarying vec4 vAxillaC;'}`)
      .replace('#include <begin_vertex>', `#include <begin_vertex>\nvRestP = restPos;\nvRestN = restNorm;\nvSkinP = skinParam;\nvSkinAnat = skinAnat;${isHead ? '\nvCreaseC = creaseCoord;\nvLipC = lipCoord;' : '\nvHandC = handCoord;\nvFingerC = fingerCoord;\nvNavelC = navelCoord;\nvNavelM = navelMorph;\nvAxillaC = axillaCoord;'}`);

    const handDecl = isHead ? `
uniform vec4 uHeadEyeL;
uniform vec4 uHeadEyeR;
uniform vec4 uHeadMouth;
uniform vec4 uHeadNose;
uniform vec4 uHeadLipTint;
uniform vec4 uHeadBaseSkin;
varying vec4 vCreaseC;
varying vec4 vLipC;
float hbHeadCreaseAO;
vec4 hbFaceVal;
float hbFaceWhiteRoll;
float hbFaceWaterline;
float hbFaceLashLine;
float hbFaceLipSulcus;
float hbFaceVermilion;
float hbFaceLipMoisture;
float hbFaceLipRefV;

// Per-pixel facial micro-anatomy: infraorbital creases, wet waterline, lower lash tightline,
// lateral canthal laugh lines, eyelid micro-pleats, alar-facial groove, nasolabial fold with
// superolateral cheek pillow, oral parentheses dimples, sub-pixel mucocutaneous white roll,
// and multi-scale cheiloscopic radial lip sulci with convex pillowed lobules.
vec4 hbEvalFaceDetail( vec3 restP, vec4 creaseC, vec4 lipC, float ageT, float skinSeed, float pixFoot, float nonInner, float pMode, out float outWhiteRoll, out float outWaterlineWet, out float outLashLine, out float outLipSulcus, out float outVermilion, out float outLipMoisture, out float outLipRefV ) {
  float fwP = max( 1e-5, length( fwidth( restP ) ) );
  outWhiteRoll = 0.0;
  outWaterlineWet = 0.0;
  outLashLine = 0.0;
  outLipSulcus = 0.0;
  outVermilion = 0.0;
  outLipMoisture = 0.0;
  outLipRefV = -1.35;
  if ( nonInner < 0.02 || restP.z < uHeadEyeL.z - 0.042 ) return vec4( 0.0 );

  float hMeso = 0.0;
  float cavDark = 0.0;
  float rDelta = 0.0;
  float cheekLift = 0.0;

  float sHead = max( 0.72, abs( uHeadNose.w ) );
  float asym = uHeadNose.w >= 0.0 ? 1.0 : -1.0;
  float aaFine = 1.0 - smoothstep( 0.00028, 0.00110, fwP );
  float aaLine = 1.0 - smoothstep( 0.00045, 0.00220, fwP );
  float aaAge = 1.0 - smoothstep( 0.00085, 0.00420, fwP );
  float nA = cgNoise( restP * 110.0 + skinSeed ) - 0.5;
  float nB = cgNoise( restP * 240.0 + skinSeed * 1.4 ) - 0.5;

  // 1. Periorbital architecture around both eyes [lower waterline, tightline, infraorbital creases, crow-feet].
  for ( int e = 0; e < 2; e++ ) {
    vec4 eye = e == 0 ? uHeadEyeL : uHeadEyeR;
    float side = e == 0 ? 1.0 : -1.0;
    float ex = ( restP.x - eye.x ) * side;
    float ey = restP.y - eye.y;
    float ez = restP.z - eye.z;
    if ( abs( ex ) > 0.032 * sHead || abs( ey ) > 0.024 * sHead || ez < -0.022 * sHead ) continue;
    float halfW = max( 0.0095, eye.w * 0.5 );
    float uEye = ex / halfW;
    float spanMask = clamp( 1.0 - uEye * uEye * 0.92, 0.0, 1.0 );
    float u01 = clamp( 0.5 + 0.5 * uEye, 0.0, 1.0 );
    float frontGate = smoothstep( -0.016 * sHead, -0.002 * sHead, ez );
    float loArcY = ( -0.0044 + 0.0022 * pow( uEye - 0.05, 2.0 ) ) * sHead;
    float dyLo = loArcY - ey; // positive downward below lower lid rim

    // Wet mucosal lower waterline shelf.
    float wWater = exp( -pow( ( dyLo - 0.00032 * sHead ) / ( 0.00052 * sHead ), 2.0 ) )
      * smoothstep( 0.02, 0.14, u01 ) * ( 1.0 - smoothstep( 0.90, 1.0, u01 ) ) * frontGate;
    outWaterlineWet = max( outWaterlineWet, wWater );

    // Soft follicular lower lash-root tightline fading out near the inner tear duct.
    float wLash = exp( -pow( ( dyLo - 0.00145 * sHead ) / ( 0.00062 * sHead ), 2.0 ) )
      * smoothstep( 0.12, 0.28, u01 ) * ( 1.0 - smoothstep( 0.92, 1.0, u01 ) ) * frontGate;
    outLashLine = max( outLashLine, wLash );

    // 3 delicate curved infraorbital creases [~2.4, ~5.0, ~7.8 mm below lower lid rim] + age malar bag fold.
    float loFade = pow( spanMask, 0.65 ) * frontGate * mix( aaLine, aaAge, ageT * 0.75 );
    float warpE = nA * 0.00055 * sHead;
    float ageEye = 0.56 * ( 1.0 + 1.85 * ageT );
    float c1 = exp( -pow( ( dyLo + warpE - 0.0024 * sHead ) / ( 0.00055 * sHead ), 2.0 ) ) * 0.78;
    float c2 = exp( -pow( ( dyLo - warpE - 0.0052 * sHead ) / ( 0.00075 * sHead ), 2.0 ) ) * 0.96;
    float c3 = exp( -pow( ( dyLo + warpE * 0.8 - 0.0084 * sHead ) / ( 0.00095 * sHead ), 2.0 ) ) * 0.72;
    float infra = ( c1 + c2 + c3 ) * loFade * ageEye;
    hMeso -= infra * ( 0.000118 + 0.000115 * ageT );
    cavDark += infra * ( 0.28 + 0.16 * ageT );
    rDelta += infra * 0.07;
    if ( ageT > 0.05 ) {
      // Tear-trough, lower-eyelid bag festoon & upper-eyelid age hooding that deepen visibly on older faces.
      float bagCrease = exp( -pow( ( dyLo - 0.0116 * sHead - warpE * 0.6 ) / ( 0.0021 * sHead ), 2.0 ) ) * pow( spanMask, 0.50 ) * frontGate * aaAge * ageT;
      float bagPuff = exp( -pow( ( dyLo - 0.0068 * sHead ) / ( 0.0028 * sHead ), 2.0 ) ) * pow( spanMask, 0.50 ) * frontGate * aaAge * ageT;
      float malarFest = exp( -pow( ( dyLo - 0.0185 * sHead - warpE * 0.8 ) / ( 0.0024 * sHead ), 2.0 ) ) * smoothstep( 0.22, 0.78, u01 ) * ( 1.0 - smoothstep( 0.88, 1.05, u01 ) ) * frontGate * aaAge * ageT;
      hMeso += bagPuff * 0.00055 - bagCrease * 0.00072 - malarFest * 0.00048;
      cavDark += bagCrease * 0.44 + malarFest * 0.28;
      rDelta += ( bagCrease + malarFest ) * 0.09;
    }

    // 4 fanned lateral canthal laugh-line crinkles outside outer corner.
    float latX = ( ex - halfW * 0.92 );
    if ( latX > -0.001 * sHead && latX < 0.028 * sHead ) {
      vec2 rel = vec2( latX, ey + 0.0008 * sHead );
      float rRad = length( rel );
      float ang = atan( rel.y, max( 0.0001, rel.x ) );
      float rEnv = smoothstep( 0.0012 * sHead, 0.0038 * sHead, rRad ) * ( 1.0 - smoothstep( ( 0.0110 + 0.0090 * ageT ) * sHead, ( 0.0170 + 0.0105 * ageT ) * sHead, rRad ) );
      float fan = 0.0;
      fan += exp( -pow( ( ang - ( -0.44 + nA * 0.08 ) ) / 0.075, 2.0 ) ) * 0.78;
      fan += exp( -pow( ( ang - ( -0.15 - nA * 0.07 ) ) / 0.068, 2.0 ) ) * 0.98;
      fan += exp( -pow( ( ang - ( 0.12 + nA * 0.06 ) ) / 0.070, 2.0 ) ) * 0.92;
      fan += exp( -pow( ( ang - ( 0.36 - nA * 0.08 ) ) / 0.075, 2.0 ) ) * 0.68;
      float crow = fan * rEnv * frontGate * mix( aaLine, aaAge, ageT * 0.90 ) * ( 0.44 + 1.85 * ageT );
      hMeso -= crow * ( 0.000112 + 0.00034 * ageT );
      cavDark += crow * ( 0.24 + 0.26 * ageT );
      rDelta += crow * 0.09;
    }

    // Silky thin-skin mobile eyelid horizontal-oblique micro-pleats.
    float lidSkinMask = exp( -pow( ex / ( halfW * 1.05 ), 2.0 ) )
      * exp( -pow( ( ey - 0.001 * sHead ) / ( 0.0105 * sHead ), 2.0 ) ) * frontGate * aaFine;
    float pleat = sin( ( ey * 2900.0 + nB * 2.2 ) * 3.14159 );
    hMeso += pleat * 0.000018 * lidSkinMask;
  }

  // 2. Alar-facial nostril groove, quadratic nasolabial smile fold + cheek pillow, and mouth parentheses.
  float adx = abs( restP.x - uHeadNose.x );
  float sideFace = restP.x >= uHeadNose.x ? 1.0 : -1.0;
  float noseY = uHeadNose.y;
  float mouthX = uHeadMouth.x;
  float mouthY = uHeadMouth.y;
  float mouthHW = max( 0.016, uHeadMouth.w );
  float faceZGate = smoothstep( uHeadEyeL.z - 0.022 * sHead, uHeadEyeL.z + 0.006 * sHead, restP.z );

  // Crisp C-shaped alar-facial groove wrapping around nostril wing.
  vec2 alarP = vec2( adx - 0.0158 * sHead, restP.y - ( noseY - 0.0036 * sHead ) );
  float alarDist = abs( length( alarP * vec2( 1.25, 0.82 ) ) - 0.0046 * sHead );
  float alarGate = smoothstep( 0.011 * sHead, 0.0145 * sHead, adx ) * ( 1.0 - smoothstep( 0.020 * sHead, 0.024 * sHead, adx ) );
  float wAlarG = exp( -pow( alarDist / ( 0.00125 * sHead ), 2.0 ) ) * alarGate * faceZGate * aaLine;
  hMeso -= wAlarG * 0.000145;
  cavDark += wAlarG * 0.30;
  rDelta += wAlarG * 0.09;

  // Quadratic nasolabial fold descending from alar wing past oral corner + superolateral cheek pillow.
  float nlX0 = 0.0155 * sHead;
  float nlY0 = noseY - 0.0035 * sHead;
  float nlX1 = mouthHW + 0.0068 * sHead;
  float nlY1 = mouthY - 0.0025 * sHead;
  float tNL = clamp( ( nlY0 - restP.y ) / max( 0.010, nlY0 - nlY1 ), -0.08, 1.12 );
  float nlCurveX = mix( nlX0, nlX1, clamp( tNL, 0.0, 1.0 ) ) + 0.0038 * sHead * sin( 3.14159 * clamp( tNL, 0.0, 1.0 ) );
  float nlSpan = smoothstep( 0.0, 0.14, tNL ) * ( 1.0 - smoothstep( 0.84, 1.12, tNL ) );
  float dNL = adx - nlCurveX;
  float asymNL = sideFace * asym > 0.0 ? 1.18 : 0.94;
  float nlStrength = ( 0.58 + 1.70 * ageT ) * asymNL * nlSpan * faceZGate * mix( aaLine, aaAge, ageT * 0.85 );
  float wNL = exp( -pow( dNL / ( ( 0.0018 + 0.0008 * ageT ) * sHead ), 2.0 ) ) * nlStrength;
  float wNLPillow = exp( -pow( ( dNL - 0.0072 * sHead ) / ( 0.0058 * sHead ), 2.0 ) ) * nlStrength;
  hMeso -= wNL * ( 0.000155 + 0.00052 * ageT );
  cheekLift += wNLPillow * ( 0.000095 + 0.00028 * ageT );
  cavDark += wNL * ( 0.28 + 0.28 * ageT );
  rDelta += wNL * 0.09 - wNLPillow * 0.025;

  // Deep age-driven forehead frontalis furrows, glabellar "11" frown lines, cheek laxity creases, and marionette lines.
  if ( ageT > 0.05 ) {
    float eyeYAvg = 0.5 * ( uHeadEyeL.y + uHeadEyeR.y );
    float fGate = smoothstep( uHeadEyeL.z - 0.028 * sHead, uHeadEyeL.z + 0.004 * sHead, restP.z ) * aaAge;
    // A. Horizontal frontalis forehead furrows with soft inter-furrow ridge pillows so directional light sculpts real folds.
    float dyF = ( restP.y - ( eyeYAvg + 0.025 * sHead ) ) / ( 0.046 * sHead );
    float xF = ( restP.x - uHeadNose.x ) / ( 0.048 * sHead );
    float fEnv = smoothstep( 0.0, 0.18, dyF ) * ( 1.0 - smoothstep( 0.78, 1.06, dyF ) ) * exp( -xF * xF * 0.90 ) * fGate;
    if ( fEnv > 0.005 ) {
      float archF = 0.068 * cos( clamp( xF, -1.3, 1.3 ) * 2.2 ) + nA * 0.075;
      float fLines = 0.0;
      float fRidges = 0.0;
      float fPos[4]; fPos[0] = 0.18; fPos[1] = 0.40; fPos[2] = 0.62; fPos[3] = 0.83;
      float fWts[4]; fWts[0] = 0.88; fWts[1] = 1.00; fWts[2] = 0.92; fWts[3] = 0.66;
      for ( int fi = 0; fi < 4; fi++ ) {
        float df = dyF + archF - fPos[fi];
        fLines += exp( -pow( df / 0.040, 2.0 ) ) * fWts[fi];
        fRidges += exp( -pow( ( abs( df ) - 0.085 ) / 0.048, 2.0 ) ) * fWts[fi];
      }
      float frontalis = fLines * fEnv * ageT;
      hMeso += fRidges * fEnv * ageT * 0.00022 - frontalis * 0.00082;
      cavDark += frontalis * 0.44;
      rDelta += frontalis * 0.10;
    }
    // B. Twin vertical glabellar "11" frown creases between the inner brows + horizontal procerus bridge crease.
    float gY = ( restP.y - ( eyeYAvg + 0.012 * sHead ) ) / ( 0.021 * sHead );
    float gEnv = smoothstep( 0.0, 0.22, gY ) * ( 1.0 - smoothstep( 0.76, 1.05, gY ) ) * fGate;
    if ( gEnv > 0.005 ) {
      float gCrease = exp( -pow( ( adx - ( 0.0066 + 0.0006 * nA ) * sHead ) / ( 0.00155 * sHead ), 2.0 ) ) * gEnv * ageT;
      float gBridge = exp( -pow( ( restP.y - ( eyeYAvg + 0.006 * sHead ) ) / ( 0.0016 * sHead ), 2.0 ) ) * exp( -pow( adx / ( 0.011 * sHead ), 2.0 ) ) * fGate * ageT;
      hMeso -= ( gCrease * 0.00072 + gBridge * 0.00048 );
      cavDark += gCrease * 0.44 + gBridge * 0.30;
      rDelta += ( gCrease + gBridge ) * 0.09;
    }
    // C. Subtle lateral cheek dermal laxity creases descending softly across mid-cheek.
    float ckY = ( restP.y - ( mouthY + 0.008 * sHead ) ) / ( 0.044 * sHead );
    float ckEnv = smoothstep( 0.0, 0.25, ckY ) * ( 1.0 - smoothstep( 0.72, 1.02, ckY ) )
      * smoothstep( 0.034 * sHead, 0.048 * sHead, adx ) * ( 1.0 - smoothstep( 0.062 * sHead, 0.074 * sHead, adx ) ) * faceZGate * aaAge;
    if ( ckEnv > 0.005 ) {
      float ckPhase = ( adx - 0.038 * sHead - 0.010 * sHead * ckY ) / ( 0.0062 * sHead ) + nA * 1.35;
      float ckCrease = pow( 0.5 + 0.5 * cos( ckPhase * 3.14159 ), 2.4 ) * ckEnv * ageT;
      hMeso -= ckCrease * 0.00018;
      cavDark += ckCrease * 0.11;
      rDelta += ckCrease * 0.06;
    }
    // D. Marionette / labiomental lines dropping from the oral corners toward the jawline.
    float mT = clamp( ( mouthY - restP.y ) / ( 0.034 * sHead ), -0.05, 1.05 );
    float mSpan = smoothstep( 0.0, 0.16, mT ) * ( 1.0 - smoothstep( 0.78, 1.05, mT ) );
    if ( mSpan > 0.005 ) {
      float mCurveX = mouthHW + ( 0.0015 + 0.0048 * mT ) * sHead;
      float wMar = exp( -pow( ( adx - mCurveX ) / ( 0.0020 * sHead ), 2.0 ) ) * mSpan * faceZGate * aaAge * ageT;
      hMeso -= wMar * 0.00058;
      cavDark += wMar * 0.36;
      rDelta += wMar * 0.08;
    }
  }

  // Delicate oral-commissure parentheses smile arcs lateral to each mouth corner.
  float parX = abs( restP.x - mouthX ) - ( mouthHW + 0.0038 * sHead );
  float parY = restP.y - mouthY;
  float parCurveX = parX + 0.0018 * sHead * pow( parY / ( 0.009 * sHead ), 2.0 );
  float wPar = exp( -pow( parCurveX / ( 0.0011 * sHead ), 2.0 ) )
    * exp( -pow( parY / ( 0.0068 * sHead ), 2.0 ) ) * faceZGate * aaLine * ( 0.45 + 0.55 * ageT );
  hMeso -= wPar * 0.000085;
  cavDark += wPar * 0.18;

  // 3. Sub-pixel mucocutaneous white-roll ridge, vermilion contour & multi-scale cheiloscopic lip sulci.
  if ( lipC.w > 0.01 && lipC.x > -0.68 ) {
    float vVerm = lipC.x;
    float archSign = lipC.y;
    float uArch = lipC.z;
    float auArch = abs( uArch );
    float isUp = smoothstep( -0.18, 0.22, archSign );
    float cellEdge = ( cgNoise( restP * 420.0 + skinSeed * 1.1 ) - 0.5 ) * 0.024;
    float cupidRef = isUp * ( 0.028 * exp( -pow( ( auArch - 0.145 ) / 0.058, 2.0 ) ) - 0.034 * exp( -pow( uArch / 0.045, 2.0 ) ) );
    float loCornerRef = ( 1.0 - isUp ) * ( -0.055 * smoothstep( 0.64, 0.98, auArch ) );
    float vRef = vVerm + cupidRef + loCornerRef + cellEdge;
    outLipRefV = vRef;

    // Cutaneous white roll sits strictly outside vermilion [prominent on upper Cupid bow, subtle form roll on lower lip].
    float rollStr = mix( 0.26, 0.96, isUp ) * ( 1.0 - 0.78 * smoothstep( 0.62, 0.96, auArch ) );
    float wWhite = exp( -pow( ( vRef + 0.095 ) / 0.082, 2.0 ) ) * rollStr * lipC.w * faceZGate;
    outWhiteRoll = wWhite;
    hMeso += wWhite * 0.000064;
    rDelta -= wWhite * 0.052;

    // Asymmetric dermatological mucocutaneous border: crisp ~0.8 mm on upper Cupid bow, soft ~1.4 mm feather on lower lip.
    float bLo = mix( -0.115, -0.048, isUp );
    float bHi = mix( 0.185, 0.105, isUp );
    float wVerm = smoothstep( bLo, bHi, vRef ) * ( 1.0 - smoothstep( 1.24, 1.54, vVerm ) ) * lipC.w;
    outVermilion = wVerm;

    if ( wVerm > 0.005 ) {
      float sulcEnv = smoothstep( -0.02, 0.18, vRef )
        * ( 1.0 - smoothstep( 0.96, 1.26, vRef ) )
        * ( 1.0 - 0.56 * smoothstep( 0.72, 1.00, auArch ) );
      float fanSlope = mix( 0.34, -0.15, isUp );
      float uFan = uArch * ( 1.0 + fanSlope * ( 0.82 - clamp( vRef, 0.0, 1.0 ) ) );
      float meander = ( cgFbm( vec3( uArch * 5.8 + skinSeed, vRef * 1.4, archSign * 1.7 ) ) - 0.5 ) * 0.042;

      // Scale A: Median sagittal raphe sulcus [central tubercle cleft & subtle lower bilobe crease].
      float uMed = uArch + ( cgNoise( vec3( vRef * 3.4, archSign * 3.1, skinSeed ) ) - 0.5 ) * 0.014;
      float medSulc = exp( -pow( uMed / 0.023, 2.0 ) )
        * smoothstep( 0.12, 0.42, vRef )
        * ( 1.0 - smoothstep( 0.92, 1.20, vRef ) )
        * mix( 0.56, 0.94, isUp );

      // Scale B: True 11:1 physical-aspect anisotropic Voronoi radial-vertical sulci + sleek vertical pillowed lobules.
      vec3 r1P, h1P;
      hbVoronoi3( vec3( ( uFan + meander ) * 9.6 + skinSeed * 0.4, vRef * 0.28 + archSign * 4.7, skinSeed * 0.13 ), r1P, h1P );
      float edgeP = r1P.y - r1P.x;
      float primSulc = pow( 1.0 - smoothstep( 0.0, 0.155, edgeP ), 1.75 ) * ( 0.48 + 0.52 * h1P.x );
      float primPillow = smoothstep( 0.05, 0.34, edgeP ) * ( 1.0 - 0.22 * r1P.x * r1P.x );

      // Scale C: Secondary finer continuous radial micro-sulci [~1.1 mm pitch, 12:1 vertical elongation].
      vec3 r1S, h1S;
      hbVoronoi3( vec3( ( uFan - meander * 0.6 ) * 21.0 + 13.7, vRef * 0.68 + archSign * 9.1, skinSeed * 0.29 ), r1S, h1S );
      float edgeS = r1S.y - r1S.x;
      float secSulc = pow( 1.0 - smoothstep( 0.0, 0.175, edgeS ), 1.85 ) * ( 0.42 + 0.58 * h1S.x ) * 0.42 * aaFine;

      // Scale D: Subtle velvety epidermal micro-facets on dry upper vermilion [never scaly].
      float dryZone = ( 1.0 - smoothstep( 0.38, 0.78, vRef ) ) * mix( 0.38, 0.85, isUp ) * aaFine;
      float obA = 1.0 - abs( cgNoise( vec3( ( uArch * 26.0 + vRef * 6.5 ) + skinSeed, vRef * 11.0, archSign * 2.3 ) ) * 2.0 - 1.0 );
      float obB = 1.0 - abs( cgNoise( vec3( ( uArch * 26.0 - vRef * 6.5 ) + 7.9, vRef * 11.0 + skinSeed, archSign * 3.7 ) ) * 2.0 - 1.0 );
      float rhombSulc = ( pow( obA, 4.6 ) + pow( obB, 4.6 ) ) * 0.11 * dryZone;

      float rawSulc = clamp( max( medSulc * 0.86, primSulc * mix( 1.06, 0.64, isUp ) ) + secSulc * mix( 1.0, 0.76, isUp ) + rhombSulc, 0.0, 1.10 );
      float totalSulc = rawSulc * sulcEnv * aaLine;
      float pillowArch = primPillow * ( 1.0 - 0.60 * medSulc ) * sulcEnv * aaLine;

      outLipSulcus = clamp( totalSulc, 0.0, 1.0 ) * wVerm;
      hMeso += ( pillowArch * 0.000068 - totalSulc * 0.000132 ) * mix( 1.12, 0.68, isUp ) * wVerm;
      rDelta += ( outLipSulcus * 0.15 - pillowArch * 0.045 * wVerm );

      // Hydrated lower-lip crest & Klein wet-dry mucosal moisture [occluded inside sulci].
      float moistZone = ( ( 1.0 - isUp ) * smoothstep( 0.06, 0.44, vRef ) * ( 0.66 + 0.34 * smoothstep( 0.32, 0.78, vRef ) )
        + isUp * 0.42 * smoothstep( 0.56, 0.94, vRef ) )
        * ( 1.0 - smoothstep( 1.06, 1.36, vRef ) )
        * ( 1.0 - 0.50 * smoothstep( 0.70, 1.0, auArch ) );
      outLipMoisture = clamp( moistZone * wVerm * ( 1.0 - 0.84 * clamp( totalSulc, 0.0, 1.0 ) ), 0.0, 1.0 );
    }
  } else {
    float amxLip = abs( restP.x - mouthX );
    float lipSpanX = clamp( 1.0 - pow( amxLip / ( mouthHW * 1.03 ), 2.0 ), 0.0, 1.0 );
    if ( lipSpanX > 0.01 && abs( restP.y - mouthY ) < 0.016 * sHead && restP.z > uHeadMouth.z - 0.022 * sHead ) {
      float cupid = 0.00105 * sHead * exp( -pow( amxLip / ( 0.0023 * sHead ), 2.0 ) );
      float upB = mouthY + 0.0086 * pow( lipSpanX, 0.45 ) * sHead - cupid;
      float loB = mouthY - 0.0078 * pow( lipSpanX, 0.55 ) * sHead;
      float dWhite = min( abs( restP.y - upB ), abs( restP.y - loB ) );
      float wWhite = exp( -pow( dWhite / ( 0.00078 * sHead ), 2.0 ) ) * pow( lipSpanX, 0.35 ) * faceZGate;
      outWhiteRoll = wWhite;
      hMeso += wWhite * 0.000056;
      rDelta -= wWhite * 0.05;
      if ( pMode < -0.05 ) {
        float lipAmt = clamp( -pMode, 0.0, 1.0 ) * aaFine;
        float uLip = ( restP.x - mouthX ) / max( 0.014, mouthHW );
        float dyLip = restP.y - mouthY;
        float uFan = uLip * ( 1.0 + 11.0 * abs( dyLip ) );
        vec3 r1F, h1F;
        hbVoronoi3( vec3( uFan * 9.4 + skinSeed * 0.4, dyLip * 115.0, restP.z * 35.0 ), r1F, h1F );
        float sulcus = pow( 1.0 - smoothstep( 0.0, 0.17, r1F.y - r1F.x ), 1.65 );
        float pillow = smoothstep( 0.06, 0.34, r1F.y - r1F.x );
        outLipSulcus = clamp( sulcus, 0.0, 1.0 ) * lipAmt;
        hMeso += ( pillow * 0.000058 - sulcus * 0.000125 ) * lipAmt;
        rDelta += outLipSulcus * 0.14 - pillow * 0.05;
      }
    }
  }

  return vec4( hMeso + cheekLift, clamp( cavDark, 0.0, 0.72 ), clamp( rDelta, -0.10, 0.32 ), cheekLift );
}` : `\nuniform vec4 uAxillaStyle;\nuniform vec3 uAxillaColor;\nvarying vec4 vHandC;\nvarying vec4 vFingerC;\nvarying vec4 vNavelC;\nvarying vec4 vNavelM;\nvarying vec4 vAxillaC;\nvec4 hbHandVal;\nvec4 hbNavelVal;\nvec4 hbAxillaVal;\n${HAND_SKIN_GLSL}\n${BELLY_BUTTON_SKIN_GLSL}\n${AXILLA_SKIN_GLSL}`;
    const handColor = isHead ? `
        hbHandMask = 0.0;
        hbHandAO = 0.0;
        hbHandDorsal = 0.0;
        hbHeadCreaseAO = 0.0;
        hbFaceWhiteRoll = 0.0;
        hbFaceWaterline = 0.0;
        hbFaceLashLine = 0.0;
        hbFaceLipSulcus = 0.0;
        hbFaceVermilion = 0.0;
        hbFaceLipMoisture = 0.0;
        hbFaceLipRefV = -1.35;
        float hbFacePixFoot = length( fwidth( vRestP ) );
        hbFaceVal = hbEvalFaceDetail( vRestP, vCreaseC, vLipC, uAge, uSkinSeed, hbFacePixFoot, 1.0 - smoothstep( 0.08, 0.45, vRestN.w ), vSkinP.w, hbFaceWhiteRoll, hbFaceWaterline, hbFaceLashLine, hbFaceLipSulcus, hbFaceVermilion, hbFaceLipMoisture, hbFaceLipRefV );
        if ( vCreaseC.y > 0.01 ) {
          float wUpFold = exp( -0.5 * vCreaseC.x * vCreaseC.x ) * vCreaseC.y;
          diffuseColor.rgb *= mix( vec3( 1.0 ), vec3( 0.72, 0.62, 0.60 ), wUpFold * 0.72 );
          hbHeadCreaseAO = max( hbHeadCreaseAO, wUpFold * 0.78 );
        }
        // Sub-pixel physiological & cosmetic vermilion lip chromophores [zero outer triangle bleed].
        if ( hbFaceVermilion > 0.005 ) {
          vec3 hbBaseSk = max( uHeadBaseSkin.rgb, vec3( 0.015, 0.010, 0.008 ) );
          float hbIsFem = uHeadBaseSkin.w;
          float hbSkLum = dot( hbBaseSk, vec3( 0.2126, 0.7152, 0.0722 ) );
          float hbDarkT = 1.0 - smoothstep( 0.038, 0.24, hbSkLum );
          float hbIsUpLip = smoothstep( -0.18, 0.22, vLipC.y );
          float hbWetZone = smoothstep( 0.32, 0.88, hbFaceLipRefV ) * ( 1.0 - 0.30 * smoothstep( 1.08, 1.40, hbFaceLipRefV ) );
          float hbCapMott = 0.88 + 0.24 * cgFbm( vRestP * 195.0 + uSkinSeed );

          // 1. Oxyhemoglobin [HbO2] Q-band absorption [absorbs green > blue >> red for true living rose-pink hue].
          float hbFairBoost = smoothstep( 0.22, 0.56, hbSkLum );
          float hbLoFair = ( 1.0 - hbIsUpLip ) * ( 0.16 + 0.18 * hbFairBoost );
          float hbHemeOD = ( mix( 0.32, 0.66, hbIsFem ) + 0.24 * hbFairBoost + hbLoFair + 0.38 * hbWetZone ) * ( 1.0 - 0.68 * hbDarkT ) * hbCapMott;
          vec3 hbLipRgb = diffuseColor.rgb * exp( -hbHemeOD * vec3( 0.26, 0.84, 0.58 ) );
          // Oxygenated papillary dermal rose scatter [gives fair/light lower lips rich rosy-pink body so wet specular highlights pop].
          vec3 hbRoseScale = mix( vec3( 0.73, 0.35, 0.42 ), vec3( 0.82, 0.40, 0.47 ), hbIsUpLip );
          vec3 hbRoseTarget = hbBaseSk * hbRoseScale + vec3( 0.032, 0.007, 0.012 ) * ( 1.0 - hbDarkT );
          hbLipRgb = mix( hbLipRgb, hbRoseTarget, ( mix( 0.12, 0.40, hbIsFem ) + 0.16 * hbWetZone ) * ( 1.0 - 0.85 * hbDarkT ) );

          // 2. Fitzpatrick V-VI physiological two-toned vermilion [melanotic cocoa-plum border -> rose-mauve inner mucosa].
          if ( hbDarkT > 0.01 ) {
            float hbOuterMel = smoothstep( -0.02, 0.16, hbFaceLipRefV )
              * ( 1.0 - smoothstep( 0.34, 0.78, hbFaceLipRefV ) )
              * ( 0.52 + 0.48 * hbIsUpLip );
            hbLipRgb *= exp( -hbDarkT * hbOuterMel * vec3( 0.30, 0.48, 0.44 ) );
            vec3 hbDarkMucosa = hbBaseSk * vec3( 1.24, 0.72, 0.84 ) + vec3( 0.028, 0.0065, 0.0095 );
            float hbInnerMuc = smoothstep( 0.22, 0.84, hbFaceLipRefV );
            hbLipRgb = mix( hbLipRgb, hbDarkMucosa, hbDarkT * hbInnerMuc * 0.66 );
          }

          // 3. Optional cosmetic lip tint / satin lipstick [fades naturally into inner wet mucosa].
          if ( uHeadLipTint.w > 0.01 ) {
            float hbCosmW = uHeadLipTint.w * ( 1.0 - 0.48 * smoothstep( 0.86, 1.20, hbFaceLipRefV ) );
            float hbShadeRel = dot( diffuseColor.rgb, vec3( 0.3333 ) ) / max( 0.02, dot( hbBaseSk, vec3( 0.3333 ) ) );
            vec3 hbTintCol = uHeadLipTint.rgb * clamp( hbShadeRel, 0.52, 1.18 );
            hbLipRgb = mix( hbLipRgb, hbTintCol, clamp( hbCosmW, 0.0, 0.90 ) );
          }

          diffuseColor.rgb = mix( diffuseColor.rgb, hbLipRgb, hbFaceVermilion );
        }
        if ( vCreaseC.w > 0.01 ) {
          float wMouthFiss = exp( -0.5 * vCreaseC.z * vCreaseC.z ) * vCreaseC.w;
          diffuseColor.rgb *= mix( vec3( 1.0 ), vec3( 0.46, 0.26, 0.26 ), wMouthFiss * 0.78 );
          hbHeadCreaseAO = max( hbHeadCreaseAO, wMouthFiss * 0.88 );
        }
        // Periorbital, alar, nasolabial & age-wrinkle neutral-warm optical cavity occlusion (never orange-brown ink).
        diffuseColor.rgb *= exp( -hbFaceVal.y * vec3( 0.60, 0.74, 0.82 ) );
        diffuseColor.rgb *= mix( vec3( 1.0 ), vec3( 1.045, 0.80, 0.82 ), hbFaceWaterline * 0.68 );
        diffuseColor.rgb *= exp( -hbFaceLashLine * vec3( 0.32, 0.42, 0.50 ) * 0.42 );
        // Blanched taut-collagen cutaneous white-roll highlight right outside upper Cupid bow.
        diffuseColor.rgb *= 1.0 + vec3( 0.024, 0.026, 0.036 ) * hbFaceWhiteRoll;
        if ( hbFaceLipSulcus > 0.005 ) {
          diffuseColor.rgb *= exp( -hbFaceLipSulcus * vec3( 0.18, 0.48, 0.44 ) * 0.44 );
        }
        hbHeadCreaseAO = max( hbHeadCreaseAO, hbFaceVal.y * 0.82 );` : `
        hbHandMask = vHandC.w;
        hbHandDorsal = smoothstep( -0.25, 0.35, vHandC.z );
        float bodyViewDist = length( vViewPosition );
        hbHandVal = hbEvalHandDetail( vHandC, vFingerC, vRestP, uAge, bodyViewDist );
        hbNavelVal = hbEvalNavelDetail( vNavelC, vNavelM, vRestP, uAge, bodyViewDist );
        hbAxillaVal = hbEvalAxillaDetail( vAxillaC, vRestP, uAxillaStyle, uAge, bodyViewDist );
        hbHandAO = max( max( hbHandVal.y, hbNavelVal.y ), hbAxillaVal.z );
        if ( vAxillaC.w > 0.005 ) {
          diffuseColor.rgb = mix( diffuseColor.rgb, uAxillaColor, hbAxillaVal.y * ( 0.42 + 0.58 * uAxillaStyle.w ) );
          diffuseColor.rgb *= mix( vec3( 1.0 ), vec3( 0.78, 0.67, 0.64 ), hbAxillaVal.z );
        }
        if ( vNavelC.w > 0.005 ) {
          diffuseColor.rgb *= mix( vec3( 1.0 ), vec3( 0.75, 0.62, 0.59 ), hbNavelVal.y );
          diffuseColor.rgb *= mix( vec3( 1.0 ), vec3( 0.96, 0.91, 0.89 ), hbNavelVal.z * 0.45 );
        }
        if ( vHandC.w > 0.005 ) {
          diffuseColor.rgb = hbApplyHandChromophores( diffuseColor.rgb, vHandC, vFingerC, hbHandVal, hbHandCreaseLip, vRestP, uMelShield );
        }`;
    const handRough = isHead ? `
        if ( hbFaceVermilion > 0.01 ) {
          float hbIsUpR = smoothstep( -0.18, 0.22, vLipC.y );
          float hbWetR = smoothstep( 0.30, 0.88, hbFaceLipRefV ) * ( 1.0 - 0.30 * smoothstep( 1.08, 1.38, hbFaceLipRefV ) );
          float hbTargetLipR = mix( mix( 0.26, 0.17, hbWetR ), mix( 0.46, 0.33, hbWetR ), hbIsUpR );
          float hbTargetLipO = mix( mix( 0.36, 0.52, hbWetR ), mix( 0.15, 0.28, hbWetR ), hbIsUpR );
          roughnessFactor = mix( roughnessFactor, hbTargetLipR, hbFaceVermilion );
          hbOilWeight = mix( hbOilWeight, hbTargetLipO, hbFaceVermilion );
          hbTranslucency = mix( hbTranslucency, 0.64, hbFaceVermilion );
        }
        roughnessFactor = clamp( roughnessFactor + hbFaceVal.z, 0.16, 0.92 );
        if ( hbFaceWaterline > 0.02 ) {
          roughnessFactor = mix( roughnessFactor, 0.18, hbFaceWaterline * 0.82 );
          hbOilWeight = mix( hbOilWeight, 0.42, hbFaceWaterline * 0.82 );
        }
        if ( hbFaceLashLine > 0.02 ) {
          roughnessFactor = clamp( roughnessFactor + hbFaceLashLine * 0.14, 0.16, 0.92 );
        }
        hbMucosalWet = max( hbFaceLipMoisture * ( 1.0 - 0.85 * hbHeadCreaseAO ), hbFaceWaterline * 0.62 );
        hbLipSulcusOcc = clamp( hbFaceLipSulcus * 0.62, 0.0, 0.68 );
        if ( hbHeadCreaseAO > 0.01 ) {
          roughnessFactor = clamp( roughnessFactor + hbHeadCreaseAO * 0.22, 0.16, 0.92 );
          hbOilWeight *= ( 1.0 - 0.82 * hbHeadCreaseAO );
          hbHandAO = hbHeadCreaseAO * 0.65;
        }` : `
        if ( vHandC.w > 0.005 ) {
          roughnessFactor = clamp( vSkinP.x + microRough * ( 1.0 - 0.65 * vHandC.w ) + uAge * 0.04 + hbHandVal.w - 0.035 * hbHandCreaseLip, 0.16, 0.94 );
          hbOilWeight = clamp( hbOilWeight * ( 1.0 - 0.78 * hbHandVal.y ), 0.004, 0.65 );
        }
        if ( vNavelC.w > 0.005 ) {
          roughnessFactor = clamp( roughnessFactor + hbNavelVal.w, 0.16, 0.94 );
          hbOilWeight = clamp( hbOilWeight * ( 1.0 - 0.82 * hbNavelVal.y ), 0.004, 0.65 );
        }
        if ( vAxillaC.w > 0.005 ) {
          roughnessFactor = clamp( roughnessFactor + hbAxillaVal.w, 0.16, 0.94 );
          hbOilWeight = clamp( hbOilWeight * ( 1.0 - 0.42 * hbAxillaVal.z - 0.28 * hbAxillaVal.y ), 0.004, 0.65 );
        }`;
    const handNormal = isHead ? `
        if ( vCreaseC.y > 0.01 ) {
          float wUpFold = exp( -0.5 * vCreaseC.x * vCreaseC.x ) * vCreaseC.y;
          float wHood = exp( -0.5 * pow( ( vCreaseC.x - 1.55 ) / 1.15, 2.0 ) ) * vCreaseC.y;
          float wTarsal = exp( -0.5 * pow( ( vCreaseC.x + 1.65 ) / 1.10, 2.0 ) ) * vCreaseC.y;
          hMeso += -0.00064 * wUpFold + 0.00026 * wHood + 0.00034 * wTarsal;
        }
        if ( vCreaseC.w > 0.01 ) {
          float wMouthFiss = exp( -0.5 * vCreaseC.z * vCreaseC.z ) * vCreaseC.w;
          hMeso -= 0.00048 * wMouthFiss;
        }
        hMeso += hbFaceVal.x;
        // Subtle frontalis micro-lines & cervical necklace creases [head-landmark relative, deepen with age].
        if ( vSkinP.w > -0.05 && vRestN.w < 0.25 ) {
          float sHNorm = max( 0.72, abs( uHeadNose.w ) );
          float eyeYNorm = 0.5 * ( uHeadEyeL.y + uHeadEyeR.y );
          float fLineEnv = smoothstep( eyeYNorm + 0.022 * sHNorm, eyeYNorm + 0.038 * sHNorm, vRestP.y )
            * ( 1.0 - smoothstep( eyeYNorm + 0.064 * sHNorm, eyeYNorm + 0.082 * sHNorm, vRestP.y ) )
            * exp( -pow( ( vRestP.x - uHeadNose.x ) / ( 0.046 * sHNorm ), 2.0 ) ) * smoothstep( uHeadEyeL.z - 0.04 * sHNorm, uHeadEyeL.z, vRestP.z );
          float fWave = sin( ( ( vRestP.y - eyeYNorm ) * 280.0 / sHNorm ) + cgNoise( vRestP * 42.0 + uSkinSeed ) * 1.4 );
          hMeso -= pow( max( 0.0, fWave ), 6.0 ) * fLineEnv * ( 0.000018 + 0.000085 * uAge );
          float neckEnv = ( 1.0 - smoothstep( uHeadMouth.y - 0.072 * sHNorm, uHeadMouth.y - 0.045 * sHNorm, vRestP.y ) )
            * smoothstep( uHeadMouth.y - 0.155 * sHNorm, uHeadMouth.y - 0.120 * sHNorm, vRestP.y )
            * smoothstep( uHeadEyeL.z - 0.08 * sHNorm, uHeadEyeL.z - 0.02 * sHNorm, vRestP.z );
          float nWave = sin( ( vRestP.y - uHeadMouth.y ) * 220.0 / sHNorm + cgNoise( vRestP * 38.0 ) * 1.1 );
          hMeso -= pow( max( 0.0, nWave ), 8.0 ) * neckEnv * ( 0.000022 + 0.00012 * uAge );
        }` : `
        if ( vHandC.w > 0.005 ) {
          hMeso += hbHandVal.x;
        }
        if ( vNavelC.w > 0.005 ) {
          hMeso += hbNavelVal.x;
        }
        if ( vAxillaC.w > 0.005 ) {
          hMeso += hbAxillaVal.x;
        }
        // Continuous cervical necklace creases on upper neck mesh.
        if ( vRestP.y > 1.295 && vRestP.y < 1.415 && abs( vRestP.x ) < 0.085 && vRestP.z > -0.015 ) {
          float neckBodyEnv = smoothstep( 1.295, 1.335, vRestP.y ) * smoothstep( -0.015, 0.045, vRestP.z );
          float nWaveB = sin( vRestP.y * 225.0 + cgNoise( vRestP * 38.0 ) * 1.1 );
          hMeso -= pow( max( 0.0, nWaveB ), 8.0 ) * neckBodyEnv * ( 0.000020 + 0.000070 * uAge );
        }`;

    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>\nuniform float uAge;\nuniform float uIsHead;\nuniform float uSkinSeed;\nuniform float uFreckleAmt;\nuniform float uStubbleAmt;\nuniform float uMelShield;\nvarying vec3 vRestP;\nvarying vec4 vRestN;\nvarying vec4 vSkinP;\nvarying vec4 vSkinAnat;\n${NOISE_GLSL}\nfloat hbCellularPores( vec3 p );\nvoid hbVoronoi3( vec3 p, out vec3 r123, out vec3 h123 );\n${handDecl}`)
      .replace('#include <lights_physical_pars_fragment>', `#include <lights_physical_pars_fragment>\n${REALISTIC_SKIN_GLSL}\n${SKIN_MARK_GLSL}\nvec4 hbMarkVal;\nfloat hbMarkPoreKeep;\n${DAMAGE_SKIN_GLSL}\nHbDamageOut hbDmg;`)
      .replace('#include <color_fragment>', `#include <color_fragment>
        // Scale 1 [Macro + Medium]: Beer-Lambert eumelanin/hemoglobin mottling visible from close-up through medium shots.
        float hbMacroPixFoot = length( fwidth( vRestP ) );
        vec2 mWarp = vec2(
          cgNoise( vRestP * 14.0 + uSkinSeed ) - 0.5,
          cgNoise( vRestP * 14.0 + vec3( 0.0, 9.2, uSkinSeed ) ) - 0.5
        ) * 0.06;
        float mBroad = cgFbm( vec3( vRestP.x + mWarp.x, vRestP.y, vRestP.z + mWarp.y ) * 11.0 + uSkinSeed ) - 0.5;
        float mMid = cgFbm( vRestP * 26.0 + vec3( 5.1, uSkinSeed, 0.0 ) ) - 0.5;
        float capFine = cgFbm( vRestP * 76.0 + vec3( 11.7, 0.0, 4.3 ) ) - 0.5;
        float hbNonLipMacro = ${isHead ? '( ( 1.0 - smoothstep( -0.16, 0.02, vLipC.x ) ) * smoothstep( -0.35, -0.02, vSkinP.w ) * ( 1.0 - smoothstep( 0.08, 0.45, vRestN.w ) ) )' : '( smoothstep( -0.25, -0.02, vSkinP.w ) * ( 1.0 - smoothstep( 0.08, 0.45, vRestN.w ) ) )'};
        float dMel = mBroad * 0.145 + mMid * 0.082 + 0.052 * clamp( vSkinAnat.x, 0.0, 1.0 ) * ( 0.4 + 0.6 * uMelShield );
        float dHeme = ( mBroad * 0.088 + mMid * 0.048 + capFine * 0.075 ) * uMelShield;
        diffuseColor.rgb *= exp( -dMel * vec3( 0.58, 0.96, 1.40 ) - dHeme * vec3( 0.08, 0.80, 0.68 ) );
        // Age-driven senile dyschromia, weathered blotchiness & solar lentigines (age spots on sun-exposed skin & bald crown).
        if ( uAge > 0.15 && hbNonLipMacro > 0.05 ) {
          float ageW = smoothstep( 0.15, 0.90, uAge );
          float dys = cgFbm( vRestP * 18.0 + uSkinSeed * 1.3 ) - 0.5;
          float dysRed = ( cgFbm( vRestP * 38.0 + vec3( 7.3, uSkinSeed, 2.1 ) ) - 0.5 ) * uMelShield;
          diffuseColor.rgb *= exp( -( dys * 0.16 * ageW ) * vec3( 0.45, 0.85, 1.32 ) - ( dysRed * 0.12 * ageW ) * vec3( 0.06, 0.72, 0.62 ) );
          float spotSun = max( vSkinAnat.x, uIsHead > 0.5 ? smoothstep( 0.0, 0.65, vRestN.y ) * 0.82 : 0.0 );
          if ( spotSun > 0.08 ) {
            vec3 lR1, lH1;
            hbVoronoi3( vRestP * 52.0 + uSkinSeed * 0.8, lR1, lH1 );
            float lMask = smoothstep( 0.34, 0.10, lR1.x ) * smoothstep( 0.56, 0.86, lH1.x ) * spotSun * ageW;
            float lSoft = smoothstep( 0.54, 0.78, cgFbm( vRestP * 44.0 + vec3( 3.2, 8.1, uSkinSeed ) ) ) * spotSun * ageW * 0.48;
            diffuseColor.rgb *= exp( -( ( lMask * 0.42 + lSoft * 0.24 ) * ( 0.45 + 0.55 * uMelShield ) ) * vec3( 0.52, 0.98, 1.52 ) );
          }
        }
        // Solar-convexity clustered organic Coast-of-Maine freckles [ephelides & solar lentigines].
        if ( uFreckleAmt > 0.01 && vSkinAnat.x > 0.02 && hbNonLipMacro > 0.05 ) {
          float frMask = hbEvalFreckles( vRestP, hbMacroPixFoot, uSkinSeed, vSkinAnat.x ) * vSkinAnat.x * hbNonLipMacro * ( 0.72 + 0.28 * uAge );
          diffuseColor.rgb *= exp( -( frMask * uFreckleAmt * 0.42 ) * vec3( 0.54, 0.96, 1.45 ) );
        }
        // Subtle 1.4-3.8 mm facial dermal capillary & ivory island micro-reticulation.
        if ( uIsHead > 0.5 && hbNonLipMacro > 0.05 ) {
          float fCap = cgFbm( vRestP * 260.0 + uSkinSeed * 0.9 );
          float fIsl = smoothstep( 0.58, 0.80, cgNoise( vRestP * 340.0 + vec3( 4.3, 1.7, 9.1 ) ) );
          float fRosy = smoothstep( 0.34, 0.66, fCap ) * ( 1.0 - 0.75 * fIsl ) * uMelShield;
          diffuseColor.rgb *= mix( vec3( 1.0 ), vec3( 1.055, 0.925, 0.945 ), fRosy * 0.45 * hbNonLipMacro );
          diffuseColor.rgb *= mix( vec3( 1.0 ), vec3( 1.038, 1.036, 1.028 ), fIsl * 0.42 * hbNonLipMacro );
        }
        // Subtle blue-green subcutaneous venous mottling.
        if ( vSkinAnat.y > 0.01 && hbNonLipMacro > 0.05 ) {
          float vwx = ( cgFbm( vRestP * 18.0 + vec3( 3.1, 0.0, 0.0 ) ) - 0.5 ) * 0.08;
          float vwy = ( cgFbm( vRestP * 18.0 + vec3( 0.0, 8.7, 0.0 ) ) - 0.5 ) * 0.08;
          float vn1 = 1.0 - abs( cgNoise( vec3( vRestP.x + vwx, vRestP.y + vwy, vRestP.z ) * 32.0 + uSkinSeed ) * 2.0 - 1.0 );
          float vn2 = 1.0 - abs( cgNoise( vec3( vRestP.x - vwy, vRestP.y + vwx, vRestP.z ) * 64.0 + vec3( 0.0, 7.2, 0.0 ) ) * 2.0 - 1.0 );
          float veinNet = clamp( ( pow( vn1, 5.2 ) * 0.72 + pow( vn2, 6.0 ) * 0.42 ) * vSkinAnat.y * uMelShield, 0.0, 1.0 ) * hbNonLipMacro;
          diffuseColor.rgb *= mix( vec3( 1.0 ), vec3( 0.84, 0.94, 0.985 ), veinNet * 0.26 );
        }
        // Subtle striae cutis [stretch marks] encoded as negative vSkinAnat.z.
        hbStriaeSmooth = 1.0;
        float hbStriaeMask = 0.0;
        if ( vSkinAnat.z < -0.01 ) {
          float strZone = -vSkinAnat.z;
          float sWarp = ( cgFbm( vRestP * vec3( 26.0, 16.0, 26.0 ) + uSkinSeed ) - 0.5 ) * 0.85;
          float sRidge = 1.0 - abs( sin( ( vRestP.x * 135.0 + vRestP.z * 135.0 + sWarp * 4.5 + cgNoise( vRestP * 22.0 ) * 2.1 ) * 3.14159 ) );
          hbStriaeMask = smoothstep( 0.76, 0.96, sRidge ) * strZone * smoothstep( 0.35, 0.72, cgNoise( vRestP * 19.0 + vec3( 4.1, 0.0, 0.0 ) ) );
          diffuseColor.rgb *= 1.0 + vec3( 0.036, 0.033, 0.038 ) * hbStriaeMask;
          hbStriaeSmooth = 1.0 - 0.65 * hbStriaeMask;
        }
        // Male lower-face sub-epidermal follicular beard shadow.
        if ( vSkinAnat.w < -0.01 && uStubbleAmt > 0.01 && hbNonLipMacro > 0.05 ) {
          diffuseColor.rgb *= mix( vec3( 1.0 ), vec3( 0.88, 0.92, 0.94 ), uStubbleAmt * 0.18 * hbNonLipMacro );
        }${handColor}`)
      .replace('#include <roughnessmap_fragment>', `#include <roughnessmap_fragment>
        // Hoist screen-space derivatives into uniform control flow before any conditional branch.
        float pixFoot = length( fwidth( vRestP ) );
        float viewDistSkin = length( vViewPosition );
        float hbMarkGate = ${isHead ? '( ( 1.0 - smoothstep( -0.18, 0.01, vLipC.x ) ) * smoothstep( -0.32, -0.05, vSkinP.w ) * ( 1.0 - smoothstep( 0.08, 0.45, vRestN.w ) ) )' : '( ( 1.0 - ( 1.0 - smoothstep( -0.30, 0.05, vHandC.z ) ) * vHandC.w ) * ( 1.0 - vFingerC.w ) * ( 1.0 - ( 1.0 - smoothstep( 0.72, 1.25, length( vNavelC.xy ) ) ) * vNavelC.w ) )'};
        vec3 hbPreMarkCol = diffuseColor.rgb;
        hbMarkVal = hbEvalSkinMarks( vRestP, pixFoot, diffuseColor.rgb, hbMarkPoreKeep );
        diffuseColor.rgb = mix( hbPreMarkCol, diffuseColor.rgb, hbMarkGate );
        hbMarkVal *= hbMarkGate;
        hbMarkPoreKeep = mix( 1.0, hbMarkPoreKeep, hbMarkGate );

        // Physically calibrated Nyquist passbands so portrait close-ups retain crisp glyphic & pore detail.
        float aaPrimary = ( 1.0 - smoothstep( 0.00030, 0.00120, pixFoot ) ) * ( 1.0 - smoothstep( 1.1, 2.8, viewDistSkin ) );
        float aaSecondary = ( 1.0 - smoothstep( 0.00018, 0.00062, pixFoot ) ) * ( 1.0 - smoothstep( 0.75, 1.8, viewDistSkin ) );
        float aaPore = ( 1.0 - smoothstep( 0.00028, 0.00110, pixFoot ) ) * ( 1.0 - smoothstep( 1.0, 2.6, viewDistSkin ) );

        // Scale 4 [Sub-pixel + Medium]: Spatial sebum & specular breakup + high-frequency micro-roughness.
        float hbCutaneousKeep = ${isHead ? 'clamp( 1.0 - smoothstep( -0.18, -0.01, vLipC.x ), 0.0, 1.0 )' : '1.0'};
        float sebumBreak = ( ( cgFbm( vRestP * 19.0 + uSkinSeed * 0.7 ) - 0.5 ) * 0.135 + ( cgNoise( vRestP * 54.0 + uSkinSeed ) - 0.5 ) * 0.045 ) * hbCutaneousKeep;
        float microRough = ( ( cgNoise( vRestP * 580.0 ) - 0.5 ) * 0.055 + ( cgNoise( vRestP * 1720.0 ) - 0.5 ) * 0.035 );
        float poreMaskR = max( 0.0, vSkinP.w ) * hbCutaneousKeep * hbMarkPoreKeep * hbStriaeSmooth;
        float poreSizeR = abs( vSkinAnat.w );

        hbPoreLip = 0.0;
        float hbGlyphFollicle = 0.0;
        vec3 hbRawMicroGrad = vec3( 0.0 );
        vec4 hbGlyph = hbEvalGlyphicAndPores(
          vRestP,
          vRestN.xyz,
          uIsHead,
          poreSizeR,
          poreMaskR,
          uAge,
          uSkinSeed,
          aaPrimary,
          aaSecondary,
          aaPore,
          hbPoreLip,
          hbGlyphFollicle,
          hbRawMicroGrad
        );
        float nonLipGlyph = hbCutaneousKeep * smoothstep( -0.25, 0.05, vSkinP.w ) * ( 1.0 - 0.55 * hbHandMask * ( 1.0 - hbHandDorsal ) );
        hbMicroGradRest = hbRawMicroGrad * hbCutaneousKeep * ( 1.0 - hbHandMask ) * hbStriaeSmooth * smoothstep( -0.25, 0.05, vSkinP.w );
        float porePit = hbGlyph.w * nonLipGlyph;
        hbPoreVal = porePit;
        hbSulciVal = hbGlyph.z * nonLipGlyph * hbStriaeSmooth;
        hbMicroCavityAO = clamp( ( hbSulciVal * 0.42 + porePit * 0.62 ) * ( 0.78 + 0.35 * uAge ), 0.0, 0.85 );

        // Height-field cavity AO darkens furrows & pores with warm dermal self-scattering.
        diffuseColor.rgb *= mix( vec3( 1.0 ), vec3( 0.80, 0.71, 0.68 ), hbMicroCavityAO * 0.68 );
        // Male stubble follicle hair cores inside active furrow-junction pores.
        if ( vSkinAnat.w < -0.01 && uStubbleAmt > 0.05 ) {
          diffuseColor.rgb *= 1.0 - 0.38 * hbGlyphFollicle * uStubbleAmt * nonLipGlyph;
        }
        // Normal-variance-to-roughness folding [Toksvig / LEAN] + sebum-modulated base roughness.
        float unresolvedVar = 0.0115 * ( 1.0 - aaPrimary * aaPrimary )
          + 0.0038 * ( 1.0 - aaSecondary * aaSecondary )
          + ( 0.0085 * poreSizeR * poreMaskR ) * ( 1.0 - aaPore * aaPore );
        float baseR = clamp( vSkinP.x + sebumBreak + microRough * ( 0.55 + 0.45 * aaPrimary ) + hbMicroCavityAO * 0.16 + uAge * 0.11 - 0.055 * hbStriaeMask, 0.16, 0.94 );
        roughnessFactor = clamp( sqrt( baseR * baseR + unresolvedVar ), 0.16, 0.94 );
        hbTranslucency = clamp( vSkinP.y, 0.0, 1.0 );
        hbFibrous = clamp( max( vSkinAnat.z, 0.0 ), 0.0, 1.0 );
        hbOilWeight = clamp( vSkinP.z * ( 1.0 - 0.50 * uAge ) * ( 1.0 - sebumBreak * 2.2 ) * ( 1.0 - 0.62 * hbMicroCavityAO ) * ( 1.0 + 0.25 * hbStriaeMask ), 0.02, 0.65 );
        hbMucosalWet = 0.0;
        hbLipSulcusOcc = 0.0;
        hbCavitySpecOcc = clamp( 1.0 - 0.42 * hbMicroCavityAO, 0.48, 1.0 );${handRough}
        roughnessFactor = clamp( roughnessFactor + hbMarkVal.y, 0.16, 0.94 );
        hbTranslucency = clamp( hbTranslucency + hbMarkVal.w, 0.0, 1.0 );
        hbOilWeight = clamp( hbOilWeight * hbMarkVal.z, 0.004, 0.65 );
        hbDamageWet = 0.0;
        hbDamageSpecOcc = 1.0;
        hbDmg.heightM = 0.0;
        hbDmg.breach = 0.0;
        hbDmg.poreKeep = 1.0;
        hbDmg.skinPull = vec3( 0.0 );
        #ifdef HB_DAMAGE
        if ( uDamageCount > 0 ) {
          hbDmg = hbEvaluateDamages( vRestP, vRestN, diffuseColor.rgb, roughnessFactor, hbTranslucency, hbOilWeight, pixFoot );
          diffuseColor.rgb = hbDmg.color;
          roughnessFactor = hbDmg.rough;
          hbTranslucency = hbDmg.trans;
          hbOilWeight = hbDmg.oil;
          hbDamageSpecOcc = hbDmg.specOcc;
          hbDamageWet = hbDmg.breach * ( 1.0 - smoothstep( 0.048, 0.26, hbDmg.rough ) );
          hbSulciVal *= ( 1.0 - 0.94 * hbDmg.breach ) * hbDmg.poreKeep;
        }
        #endif`)
      .replace('#include <normal_fragment_maps>', `hbMacroN = nonPerturbedNormal;
        #include <normal_fragment_maps>
        // Hoist curvature & triangle-constant linear derivatives in uniform control flow.
        vec3 dRestX = dFdx( vRestP );
        vec3 dRestY = dFdy( vRestP );
        float pixFootN = max( length( dRestX ), length( dRestY ) );
        float dPosView = max( 1e-4, length( fwidth( vViewPosition ) ) );
        hbCurvM = clamp( length( fwidth( nonPerturbedNormal ) ) / dPosView, 0.0, 140.0 );
        hbLangerVec = hbLangerDir( vRestP, vRestN.xyz, uIsHead );
        float viewDistN = length( vViewPosition );
        float aaPrimN = ( 1.0 - smoothstep( 0.00030, 0.00120, pixFootN ) ) * ( 1.0 - smoothstep( 1.1, 2.8, viewDistN ) );
        float hMeso = 0.0;
        float hMicroExtra = 0.0;
        vec2 dMicroGrad = vec2( dot( hbMicroGradRest, dRestX ), dot( hbMicroGradRest, dRestY ) );
        vec3 pulledRestP = vRestP + hbDmg.skinPull;
        float pMode = vSkinP.w;
        float hbIsLipMicro = ${isHead ? 'max( step( pMode, -0.05 ), step( -0.06, vLipC.x ) * vLipC.w )' : 'step( pMode, -0.05 )'};
        if ( hbIsLipMicro > 0.5 ) {
          // Multi-scale radial & rhomboid vermilion lip sulci handled analytically in hbEvalFaceDetail.
          dMicroGrad = vec2( 0.0 );
        } else {
          float bodyGrainW = 1.0 - hbHandMask;
          float creaseW = uAge * aaPrimN * bodyGrainW;
          if ( creaseW > 0.0 ) hMeso += ( cgFbm( vec3( pulledRestP.x * 360.0, pulledRestP.y * 860.0, pulledRestP.z * 480.0 ) ) - 0.5 ) * 0.000038 * creaseW;
        }${handNormal}
        hMeso += hbMarkVal.x;
        #ifdef HB_DAMAGE
        if ( uDamageCount > 0 ) {
          // Breached epidermis removes intact skin pores while taut edematous wheals stretch & smooth pores.
          float dmgKeep = ( 1.0 - 0.85 * hbDmg.breach ) * hbDmg.poreKeep;
          dMicroGrad *= dmgKeep;
          hMicroExtra *= dmgKeep;
          hMeso = hMeso * ( 1.0 - 0.72 * hbDmg.breach ) + hbDmg.heightM;
        }
        #endif
        dMicroGrad += vec2( dFdx( hMicroExtra ), dFdy( hMicroExtra ) );
        vec3 hbOutMesoN;
        vec3 hbOutMicroN;
        hbPerturbMesoMicroGrad( -vViewPosition, normal, hMeso, dMicroGrad, faceDirection, hbOutMesoN, hbOutMicroN );
        hbMesoN = hbOutMesoN;
        normal = hbOutMicroN;`);
  };
  mat.customProgramCacheKey = () => (isHead ? 'hb-realistic-head-v5' : 'hb-realistic-body-v5');
  return mat;
}

/**
 * Single O(V + F) pass computing discrete mean-curvature convexity & concavity proxies across
 * the canonical skin mesh so freckles, solar tanning, and cavity AO align with 3D anatomy.
 */
export function computeSkinCurvature(positions, normals, faces) {
  const nVerts = positions.length / 3;
  const sumX = new Float32Array(nVerts);
  const sumY = new Float32Array(nVerts);
  const sumZ = new Float32Array(nVerts);
  const edgeLenSum = new Float32Array(nVerts);
  const deg = new Uint16Array(nVerts);

  const addEdge = (a, b) => {
    const ax = positions[a * 3], ay = positions[a * 3 + 1], az = positions[a * 3 + 2];
    const bx = positions[b * 3], by = positions[b * 3 + 1], bz = positions[b * 3 + 2];
    const len = Math.hypot(bx - ax, by - ay, bz - az);
    sumX[a] += bx; sumY[a] += by; sumZ[a] += bz; edgeLenSum[a] += len; deg[a]++;
    sumX[b] += ax; sumY[b] += ay; sumZ[b] += az; edgeLenSum[b] += len; deg[b]++;
  };

  for (let t = 0; t < faces.length; t += 3) {
    const a = faces[t], b = faces[t + 1], c = faces[t + 2];
    addEdge(a, b);
    addEdge(b, c);
    addEdge(c, a);
  }

  const convexity = new Float32Array(nVerts);
  const concavity = new Float32Array(nVerts);
  for (let v = 0; v < nVerts; v++) {
    const d = deg[v];
    if (!d) continue;
    const inv = 1 / d;
    const dx = positions[v * 3] - sumX[v] * inv;
    const dy = positions[v * 3 + 1] - sumY[v] * inv;
    const dz = positions[v * 3 + 2] - sumZ[v] * inv;
    const avgEdge = Math.max(0.0015, edgeLenSum[v] * inv);
    const k = (dx * normals[v * 3] + dy * normals[v * 3 + 1] + dz * normals[v * 3 + 2]) / avgEdge;
    convexity[v] = smoothstep(0.015, 0.22, k);
    concavity[v] = smoothstep(0.015, 0.22, -k);
  }
  return { convexity, concavity };
}

/**
 * Parse a single vertex record from `people.subsurface` (`HBS1` binary format: 8-byte header
 * followed by `[female, male]` blocks of `32520 * 8` bytes). Falls back gracefully if absent.
 */
export function readSubsurfaceVertex(subsurface, sex, v, bmi = 22.5) {
  if (!subsurface || subsurface.length < 16) {
    return { dermisMm: 1.6, fatMm: 6.0, tendonWeight: 0, isBone: false, isCartilage: false, fibreDir: [0, 1, 0] };
  }
  const nVerts = (subsurface[4] | (subsurface[5] << 8) | (subsurface[6] << 16) | (subsurface[7] << 24)) >>> 0;
  if (v < 0 || v >= nVerts) {
    return { dermisMm: 1.6, fatMm: 6.0, tendonWeight: 0, isBone: false, isCartilage: false, fibreDir: [0, 1, 0] };
  }
  const sexOff = sex === 'male' ? nVerts * 8 : 0;
  const rec = 8 + sexOff + v * 8;
  if (rec + 7 >= subsurface.length) {
    return { dermisMm: 1.6, fatMm: 6.0, tendonWeight: 0, isBone: false, isCartilage: false, fibreDir: [0, 1, 0] };
  }
  const dermisMm = subsurface[rec] * 0.1;
  const fatLeanMm = subsurface[rec + 1] * 0.5;
  const fatGainMm = subsurface[rec + 2] * 0.5;
  const bmiT = clamp((bmi - 20.5) / 12.0, 0, 1.4);
  const fatMm = Math.max(0.25, fatLeanMm + fatGainMm * bmiT);
  const code = subsurface[rec + 3];
  const tendonWeight = code <= 100 ? code / 100 : 0;
  const isBone = code === 200;
  const isCartilage = code === 210;
  const toSigned = (b) => (b > 127 ? b - 256 : b) / 127;
  const fibreDir = _normVec3(toSigned(subsurface[rec + 4]), toSigned(subsurface[rec + 5]), toSigned(subsurface[rec + 6]));
  return { dermisMm, fatMm, tendonWeight, isBone, isCartilage, fibreDir };
}

/**
 * Attach stationary `restPos`, `restNorm`, anatomical `skinParam` (roughness, translucency,
 * dual-lobe oil, pore mask), and `skinAnat` (solarConvexity, veinMask, fibrousAniso, poreSize)
 * attributes to the body mesh, plus regional physiological vertex color variation (before
 * `paintHands` and `buildBellyButtonSkinData` apply hand/navel overrides).
 */
export function applyBodySkinAttributes(geometry, handBones, options = {}) {
  const {
    people = null,
    trunkSource = null,
    person = null,
    params = null,
    skinColor = null,
    curvature = null,
  } = options;
  const pos = geometry.getAttribute('position');
  const norm = geometry.getAttribute('normal');
  const col = geometry.getAttribute('color');
  const si = geometry.getAttribute('skinIndex');
  const sw = geometry.getAttribute('skinWeight');
  const n = pos.count;
  const restPos = new Float32Array(pos.array);
  const restNorm = new Float32Array(n * 4);
  const skinParam = new Float32Array(n * 4);
  const skinAnat = new Float32Array(n * 4);

  const sex = person?.sex ?? params?.sex ?? 'female';
  const bmi = person?.bmi ?? params?.bmi ?? 22.5;
  const age = person?.age ?? params?.age ?? 34;
  const subsurface = people?.subsurface ?? null;
  const striaeBase = clamp(smoothstep(20, 32, bmi) * 0.65 + 0.35 * smoothstep(24, 55, age), 0, 1);

  const sr = Math.max(0.015, skinColor?.[0] ?? 0.45);
  const sgC = Math.max(0.010, skinColor?.[1] ?? 0.28);
  const sb = Math.max(0.008, skinColor?.[2] ?? 0.20);
  const skinLuma = 0.2126 * sr + 0.7152 * sgC + 0.0722 * sb;
  const darkTone = 1 - smoothstep(0.04, 0.30, skinLuma);
  const soleTargetMul = [
    mix(1.10, Math.min(3.1, (sr + 0.125) / sr), darkTone),
    mix(1.07, Math.min(3.2, (sgC + 0.072) / sgC), darkTone),
    mix(1.08, Math.min(3.3, (sb + 0.052) / sb), darkTone),
  ];

  for (let i = 0; i < n; i++) {
    const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
    const ax = Math.abs(x);
    const nx = norm ? norm.getX(i) : 0;
    const ny = norm ? norm.getY(i) : 0;
    const nz = norm ? norm.getZ(i) : 1;
    restNorm[i * 4] = nx;
    restNorm[i * 4 + 1] = ny;
    restNorm[i * 4 + 2] = nz;
    restNorm[i * 4 + 3] = 0;

    let hand = 0;
    if (si && sw) {
      for (let k = 0; k < 4; k++) {
        if (handBones.includes(si.array[i * 4 + k])) hand += sw.array[i * 4 + k];
      }
    }

    const srcV = trunkSource ? trunkSource[i] : -1;
    const sub = srcV >= 0 ? readSubsurfaceVertex(subsurface, sex, srcV, bmi) : null;
    const conv = (curvature && srcV >= 0) ? curvature.convexity[srcV] : 0.45;
    const conc = (curvature && srcV >= 0) ? curvature.concavity[srcV] : 0.0;

    // 1. Seborrheic zones (chest V-zone, shoulders/clavicles, upper back, lower neck).
    const shoulderZone = smoothstep(1.24, 1.38, y) * (1 - smoothstep(0.18, 0.27, ax));
    const chestV = smoothstep(1.16, 1.29, y) * (1 - smoothstep(1.36, 1.41, y)) * (1 - smoothstep(0.06, 0.12, ax)) * smoothstep(0.02, 0.08, z);
    const upperBack = smoothstep(1.14, 1.28, y) * (1 - smoothstep(1.37, 1.42, y)) * (1 - smoothstep(0.09, 0.16, ax)) * smoothstep(-0.02, -0.08, z);
    const sebum = clamp(Math.max(shoulderZone, chestV * 0.92, upperBack * 0.80), 0, 1);

    // 2. Dry extensor zones (forearms, elbows, knees, shins, outer calves).
    const forearm = smoothstep(0.16, 0.24, ax) * smoothstep(0.75, 0.92, y) * (1 - smoothstep(1.12, 1.24, y)) * (1 - hand);
    const elbow = smoothstep(0.16, 0.22, ax) * gauss(y - 1.07, 0.065) * smoothstep(0.1, -0.45, nz);
    const knee = (1 - smoothstep(0.12, 0.18, ax)) * gauss(y - 0.46, 0.065) * smoothstep(0.15, 0.72, nz);
    const shin = (1 - smoothstep(0.11, 0.17, ax)) * smoothstep(0.12, 0.22, y) * (1 - smoothstep(0.38, 0.45, y)) * smoothstep(0.25, 0.80, nz);
    const dryZone = clamp(Math.max(forearm * 0.65, elbow * 0.95, knee * 0.90, shin * 0.82), 0, 1);

    // 3. Plantar sole detection (hypopigmented, pore-free, slightly rougher weight-bearing skin).
    const isSole = clamp(
      Math.max(1 - smoothstep(0.018, 0.032, y), smoothstep(0.082, 0.040, y) * smoothstep(-0.22, -0.58, ny)),
      0,
      1,
    );

    // 4. Baseline calibrated so lateral abdomen/flank stays near rough ~ 0.60–0.62, oil ~ 0.10–0.12
    //    (preserves umbilical scar contrast assertions in test/belly-button.test.mjs).
    let rough = 0.61 - 0.085 * sebum + 0.085 * dryZone + 0.04 * hand + 0.06 * isSole;
    let oil = 0.11 + 0.105 * sebum - 0.055 * dryZone - 0.06 * isSole;
    let pores = 0.22 + 0.20 * sebum - 0.10 * dryZone + 0.16 * hand;
    let poreSize = 0.34 + 0.30 * sebum - 0.12 * dryZone;
    if (isSole > 0.02) {
      pores *= 1 - isSole;
      poreSize *= 1 - isSole;
    }

    // 5. Subsurface translucency coupled to thin dermis + fat from subsurface.bin.
    let trans = 0.16 + 0.24 * hand + 0.06 * shoulderZone;
    let fibrousAniso = 0.0;
    let thinFatBoost = 0.5;
    if (sub) {
      const totalDepthMm = sub.dermisMm + sub.fatMm;
      thinFatBoost = 1 - smoothstep(2.0, 14.0, totalDepthMm);
      trans = clamp(0.12 + 0.26 * hand + 0.18 * thinFatBoost, 0.08, 0.92);
      if (sub.tendonWeight > 0.08) {
        fibrousAniso = clamp(sub.tendonWeight * (0.45 + 0.55 * thinFatBoost), 0, 0.92);
      }
    }
    // Striae-susceptible zones (outer hips/glutes, upper outer thighs, lower flanks) encode negative fibrousAniso.
    if (fibrousAniso < 0.15 && striaeBase > 0.05) {
      const hipStriae = smoothstep(0.78, 0.86, y) * (1 - smoothstep(0.95, 1.03, y)) * smoothstep(0.10, 0.16, ax);
      const thighStriae = smoothstep(0.60, 0.68, y) * (1 - smoothstep(0.80, 0.86, y)) * smoothstep(0.11, 0.16, ax);
      const sZone = Math.max(hipStriae, thighStriae * 0.82);
      if (sZone > 0.04) {
        const asymPatch = smoothstep(0.32, 0.72, noise3(x * 11 + 2.3, y * 11, z * 11));
        fibrousAniso = -clamp(sZone * striaeBase * (0.55 + 0.45 * asymPatch), 0, 0.85);
      }
    }

    // 6. Subcutaneous venous visibility mask (forearms/volar wrists, clavicles, dorsal feet, inner calves).
    const volarWrist = smoothstep(0.18, 0.25, ax) * smoothstep(0.75, 0.88, y) * (1 - smoothstep(1.06, 1.15, y)) * smoothstep(-0.1, 0.45, nz);
    const dorsalFoot = smoothstep(0.032, 0.055, y) * (1 - smoothstep(0.095, 0.14, y)) * smoothstep(0.25, 0.75, ny);
    const innerCalf = (1 - smoothstep(0.12, 0.18, ax)) * smoothstep(0.12, 0.20, y) * (1 - smoothstep(0.36, 0.44, y)) * smoothstep(0.0, 0.6, -Math.sign(x || 1) * nx);
    const latNeck = smoothstep(1.33, 1.40, y) * smoothstep(0.025, 0.065, ax) * (1 - smoothstep(0.09, 0.13, ax));
    const veinMask = clamp(
      Math.max(volarWrist * 0.72, chestV * 0.45, dorsalFoot * 0.76, innerCalf * 0.42, latNeck * 0.56) * (0.45 + 0.55 * thinFatBoost) * (1 - isSole),
      0,
      0.85,
    );

    // 7. Solar exposure & convexity mask (guides freckles & subtle sun-warmed melanin shift).
    const shadedCrease = Math.max(
      gauss(y - 1.24, 0.08) * (1 - smoothstep(0.06, 0.14, ax)) * (1 - smoothstep(-0.2, 0.4, Math.abs(nx))),
      (1 - smoothstep(0.03, 0.075, ax)) * smoothstep(0.45, 0.75, y) * (1 - smoothstep(0.82, 0.90, y)),
    );
    const exposure = clamp(
      Math.max(shoulderZone * 0.92, upperBack * 0.76, chestV * 0.68, forearm * 0.85, shin * 0.52, dorsalFoot * 0.65, hand * 0.70) * (1 - 0.75 * shadedCrease) * (1 - isSole),
      0,
      1,
    );
    const solarConvexity = clamp(exposure * (0.48 + 0.52 * conv), 0, 1);

    // 8. Regional physiological body color multipliers (hands & navel override later in buildHuman).
    if (col && hand < 0.05) {
      let tr = 1.0, tg = 1.0, tb = 1.0;
      tr *= 1 - 0.015 * solarConvexity;
      tg *= 1 - 0.024 * solarConvexity;
      tb *= 1 - 0.036 * solarConvexity;
      const jointWarm = clamp(Math.max(elbow, knee, shoulderZone * 0.42), 0, 1);
      tr *= 1 + 0.024 * jointWarm;
      tg *= 1 - 0.026 * jointWarm;
      tb *= 1 - 0.028 * jointWarm;
      tr *= 1 - 0.08 * conc;
      tg *= 1 - 0.12 * conc;
      tb *= 1 - 0.13 * conc;
      if (isSole > 0.01) {
        tr *= mix(1.0, soleTargetMul[0], isSole);
        tg *= mix(1.0, soleTargetMul[1], isSole);
        tb *= mix(1.0, soleTargetMul[2], isSole);
      }
      col.setXYZ(i, col.getX(i) * tr, col.getY(i) * tg, col.getZ(i) * tb);
    }

    skinParam[i * 4] = clamp(rough, 0.16, 0.92);
    skinParam[i * 4 + 1] = clamp(trans, 0.04, 1.0);
    skinParam[i * 4 + 2] = clamp(oil, 0.02, 0.65);
    skinParam[i * 4 + 3] = clamp(pores, 0.0, 1.0);
    skinAnat[i * 4] = solarConvexity;
    skinAnat[i * 4 + 1] = veinMask;
    skinAnat[i * 4 + 2] = fibrousAniso;
    skinAnat[i * 4 + 3] = clamp(poreSize, 0.0, 1.0);
  }
  if (col) col.needsUpdate = true;
  geometry.setAttribute('restPos', new THREE.BufferAttribute(restPos, 3));
  geometry.setAttribute('restNorm', new THREE.BufferAttribute(restNorm, 4));
  geometry.setAttribute('skinParam', new THREE.BufferAttribute(skinParam, 4));
  geometry.setAttribute('skinAnat', new THREE.BufferAttribute(skinAnat, 4));
  if (!geometry.getAttribute('axillaCoord')) {
    geometry.setAttribute('axillaCoord', new THREE.BufferAttribute(new Float32Array(n * 4), 4));
  }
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
export function paintFace(people, facePart, geometry, params, skinColor, apertures, landmarks = null, curvature = null) {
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
  const skinAnat = new Float32Array(n * 4);
  const creaseCoord = new Float32Array(n * 4);
  const lipCoord = new Float32Array(n * 4);
  const lipTable = people.rig.vertices === GNM_HEAD_VERTICES ? getCanonicalLipTable() : null;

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

  const tintLin = params.lipTint ? new THREE.Color(params.lipTint).toArray() : [0, 0, 0];
  const cosmeticLipStr = params.lipTint ? 0.50 : 0.0;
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
  const hairSpec = resolveHairStyleSpec(styleKey, params.hair?.groomSpec ?? null);
  const hairCol = calmHair(new THREE.Color(params.hair?.rootColor || params.hair?.color || '#1d1512').toArray());
  const browCol = calmHair(new THREE.Color(params.hair?.browColor || params.hair?.rootColor || params.hair?.color || '#241a15').toArray());
  const seed = params.seed ?? 55;
  const asym = seed % 2 === 0 ? -1 : 1;
  const ageT = smoothstep(45, 78, params.age ?? 34);
  const brow = browTraits(seed, (params.sex ?? 'female') === 'female');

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
      const uM0 = amx0 / Math.max(0.014, mouthHalfW);
      const cornerLift0 = (mx0 >= 0 ? 1 : -1) === asym
        ? 0.00145 * s * smoothstep(0.006 * s, mouthHalfW * 1.15, amx0)
        : -0.00035 * s * smoothstep(0.006 * s, mouthHalfW * 1.15, amx0);
      const tubercleWave0 = (-0.00042 * gauss(uM0, 0.17) + 0.00028 * gauss(uM0 - 0.35, 0.15)) * s;
      const seamY0 = mouthY + 0.00028 * s * (1 - smoothstep(0.35, 0.95, uM0)) + tubercleWave0 + cornerLift0;
      const dyMouth = y - seamY0;
      const barrelZ0 = lipPeakZ - 0.014 * s * Math.min(1.6, (amx0 / mouthHalfW) ** 2);
      mouthSD = clamp(dyMouth / (0.00045 * s), -16.0, 16.0);
      mouthMask = smoothstep(barrelZ0 - 0.0055 * s, barrelZ0 - 0.0008 * s, z)
        * (1 - smoothstep(mouthHalfW * 0.94, mouthHalfW * 1.14, amx0))
        * gauss(dyMouth, 0.0028 * s);
    }

    const frontMask = smoothstep(earZ + 0.015 * s, eyeZ - 0.010 * s, z);

    // -----------------------------------------------------------------------
    // 1. PHYSIOLOGICAL FACIAL COLOR ZONES & ROUGHNESS / TRANSLUCENCY MAPS
    // -----------------------------------------------------------------------
    // A. Upper Forehead Zone: slightly golden-warm & oilier T-zone sheen (dries & weathers with age)
    const wForehead = smoothstep(eyeY + 0.018 * s, eyeY + 0.045 * s, y)
      * (1 - smoothstep(eyeY + 0.056 * s, eyeY + 0.072 * s, y))
      * gauss(dx, 0.046 * s) * frontMask;
    if (wForehead > 0.005) {
      r *= 1 + 0.024 * wForehead;
      g *= 1 + 0.010 * wForehead;
      b *= 1 - 0.026 * wForehead;
      const tZoneF = wForehead * gauss(dx, 0.032 * s);
      rough -= 0.21 * (1 - 0.48 * ageT) * tZoneF;
      oil += 0.18 * (1 - 0.55 * ageT) * tZoneF;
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

    // Sub-malar contour, temple hollowing & age-deepened orbital/cheek volume loss
    const wContour = gauss(adx - 0.050 * s, 0.015 * s) * gauss(y - (mouthY + 0.005 * s), 0.014 * s) * frontMask;
    if (wContour > 0.005) {
      const cAge = 1 + 1.15 * ageT;
      r *= 1 - 0.035 * cAge * wContour;
      g *= 1 - 0.055 * cAge * wContour;
      b *= 1 - 0.060 * cAge * wContour;
    }
    if (ageT > 0.02) {
      const wTemple = gauss(adx - 0.062 * s, 0.014 * s) * gauss(y - (eyeY + 0.024 * s), 0.018 * s) * frontMask * ageT;
      if (wTemple > 0.005) {
        r *= 1 - 0.095 * wTemple;
        g *= 1 - 0.115 * wTemple;
        b *= 1 - 0.110 * wTemple;
      }
      // Subtle cool-sallow epidermal thinning across mature face (breaks doll-like rosy smoothness on seniors)
      const faceLum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      const desat = 0.12 * ageT * frontMask;
      r = mix(r, faceLum * 1.01, desat);
      g = mix(g, faceLum * 0.99, desat);
      b = mix(b, faceLum * 0.97, desat);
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

      // Thin vascular orbital socket shading (deeper hollow & tear-trough darkness on seniors)
      const dOrb = Math.hypot(ex / (0.0175 * s), (ey - 0.001 * s) / (0.0125 * s));
      const medial = 0.65 + 0.55 * smoothstep(0.004 * s, -0.013 * s, ex * eye.side);
      const wSocket = Math.exp(-0.5 * dOrb * dOrb) * medial * smoothstep(-0.012 * s, -0.001 * s, ez);
      if (wSocket > 0.005) {
        const ageOrb = 1 + 0.78 * ageT;
        r *= 1 - 0.085 * ageOrb * wSocket;
        g *= 1 - 0.135 * ageOrb * wSocket;
        b *= 1 - 0.118 * ageOrb * wSocket;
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
      // Mentolabial hollow shadow tucked seamlessly beneath lower lip cushion
      const wMento = gauss(amx, 0.0120 * s) * gauss(y - (mouthY - 0.0108 * s), 0.0044 * s);
      if (wMento > 0.005) {
        r *= 1 - 0.042 * wMento;
        g *= 1 - 0.056 * wMento;
        b *= 1 - 0.058 * wMento;
      }
    }

    // Anatomical lip shading + upper-lip satin-matte overhang vs lower-lip glossy pillows
    // (Vermilion chromophore pigment is evaluated per-pixel from `lipCoord` to prevent outer triangle bleed!)
    const lipRingHere = lipTable ? lipTable.ringOf[source[i]] : -9;
    if (isLip[i]) {
      const kCol = lipTable ? lipTable.colOf[source[i]] : -1;
      const archHere = kCol >= 0 ? lipTable.archSign[kCol] : (y >= mouthY ? 1 : -1);
      const isOuterBorder = lipRingHere === 0 || (lipRingHere < -5 && hasNonLipNb[i]);
      const isUpper = lipTable ? smoothstep(-0.18, 0.22, archHere) : smoothstep(mouthY - 0.0002 * s, mouthY + 0.0020 * s, y);

      if (!isOuterBorder) {
        // Upper lip distinctly darker (~16% downward-angled overhang); lower lip relies on physical wet specular sheen
        const upperShade = 1 - 0.16 * isUpper;
        const nearSeam = lipRingHere >= 3
          ? (lipRingHere === 3 ? 0.50 : 0.75)
          : (1 - smoothstep(0.0006 * s, 0.0022 * s, Math.abs(y - mouthY))) * 0.45;
        const recessed = smoothstep(lipPeakZ - 0.0006 * s, lipPeakZ - 0.0038 * s, z);
        const seamShade = 1 - 0.20 * nearSeam * (0.45 + 0.55 * recessed);
        const lipShade = upperShade * seamShade;
        r *= lipShade; g *= lipShade; b *= lipShade;
      }

      // Upper lip satin-matte (roughness ~0.47, low oil); lower lip glossy & moist (roughness ~0.21, higher oil)
      rough = mix(0.21, 0.47, isUpper) + (isOuterBorder ? 0.08 : 0);
      oil = mix(0.46, 0.14, isUpper) * (isOuterBorder ? 0.75 : 1.0);
      trans = isOuterBorder ? 0.52 : 0.62;
      // Negative skinParam.w marks interior lip body (<-0.5) vs outer mucocutaneous border (-0.35)
      micro = isOuterBorder ? -0.35 : -0.85;
    }

    // -----------------------------------------------------------------------
    // 3. EYEBROW UNDER-ARCH DERMAL SHADOW (soft at inner edge, darker underneath arch)
    // -----------------------------------------------------------------------
    for (const eye of apertures) {
      const ex = (x - eye.center[0]) * eye.side;
      const uB = (ex - brow.from * s) / ((brow.to - brow.from) * s);
      if (uB > -0.02 && uB < 1.04 && z > eye.center[2] - 0.008 * s) {
        const archY = eye.center[1] + browHeight(brow, clamp(uB, 0, 1), eye.side * asym) * s;
        // Soft natural follicle transition at inner edge, peaking through the lower arch ("darker underneath")
        const densityU = (0.24 + 0.76 * smoothstep(0.02, 0.40, uB)) * (1 - 0.32 * smoothstep(0.76, 1.04, uB));
        const wUnderBrow = gauss(y - (archY - 0.0008 * s), 0.0029 * s) * densityU;
        if (wUnderBrow > 0.005) {
          // Under-brow dermal shadow must only gently shade the skin beneath hairs — never paint a lighter grey stripe on dark or senior skin.
          const browLum = 0.2126 * browCol[0] + 0.7152 * browCol[1] + 0.0722 * browCol[2];
          const greyAtten = 1 - 0.65 * smoothstep(0.14, 0.36, browLum);
          const c = 0.20 * brow.dense * wUnderBrow * greyAtten;
          r = mix(r, Math.min(r * 0.90, (browCol[0] * 0.78) / sr), c);
          g = mix(g, Math.min(g * 0.88, (browCol[1] * 0.74) / sg), c);
          b = mix(b, Math.min(b * 0.86, (browCol[2] * 0.70) / sb), c);
        }
      }
    }

    // -----------------------------------------------------------------------
    // 4. SCALP FOLLICLE ROOT SHADING + NATURAL SKIN-TONED PART LINE
    // -----------------------------------------------------------------------
    if (landmarks && hairSpec.scalp && !hairSpec.scalp.bald && y > eyeY - 0.06 * s) {
      const cov = evaluateScalpCoverage(hairSpec, x, y, z, landmarks, kHead, female, seed);
      if (cov.rootCov > 0.005) {
        const rootTone = 0.26 + 0.14 * (cov.noise ?? 0.5);
        r = mix(r, (hairCol[0] * rootTone) / sr, cov.rootCov * 0.90);
        g = mix(g, (hairCol[1] * rootTone) / sg, cov.rootCov * 0.90);
        b = mix(b, (hairCol[2] * rootTone) / sb, cov.rootCov * 0.90);
        rough = mix(rough, 0.84, cov.rootCov);
        oil *= 1 - 0.85 * cov.rootCov;
      }
    }
    void partLineAt; void realisticHairlineField; void style;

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

    // Build per-vertex anatomical skin channel: (solarConvexity, veinMask, fibrousAniso, poreSizeAndStubble).
    const srcV = source[i];
    const conv = curvature ? curvature.convexity[srcV] : 0.45;
    const conc = curvature ? curvature.concavity[srcV] : 0.0;
    const dAlarGroove = gauss(adx - 0.016 * s, 0.005 * s) * gauss(y - (nosePt[1] - 0.004 * s), 0.006 * s) * frontMask;
    const dPostEar = smoothstep(0.056 * s, 0.072 * s, adx) * gauss(z - (earZ - 0.012 * s), 0.012 * s);
    const localConcAO = conc * (0.45 * dAlarGroove + 0.55 * dPostEar);
    if (localConcAO > 0.01 && !isLip[i]) {
      r *= 1 - 0.08 * localConcAO;
      g *= 1 - 0.12 * localConcAO;
      b *= 1 - 0.13 * localConcAO;
    }

    const dEarSolar = smoothstep(0.064 * s, 0.074 * s, adx) * gauss(y - earL[1], 0.024 * s) * smoothstep(earZ - 0.022 * s, earZ + 0.008 * s, z);
    let solarConvexity = clamp(
      Math.max(
        wNoseTip * 0.98 + wNoseBridge * 0.88,
        wCheek * 0.90,
        wForehead * 0.78,
        dEarSolar * 0.60,
        frontMask * smoothstep(0.25, 0.85, conv) * 0.45,
      ),
      0,
      1,
    );
    if (isLip[i]) solarConvexity = 0;

    // Subtle venous mask on temples, thin infraorbital skin, lateral neck, and posterior ear.
    const wTemple = gauss(adx - 0.056 * s, 0.014 * s) * gauss(y - (eyeY + 0.022 * s), 0.016 * s) * smoothstep(earZ + 0.010 * s, eyeZ - 0.008 * s, z);
    let wTearTrough = 0;
    for (const eye of apertures) {
      const ex = x - eye.center[0], ey = y - eye.center[1];
      wTearTrough = Math.max(wTearTrough, gauss(ex, 0.014 * s) * gauss(ey + 0.007 * s, 0.006 * s));
    }
    const wLatNeckVein = (1 - smoothstep(chinY - 0.01 * s, chinY + 0.015 * s, y)) * smoothstep(0.025 * s, 0.055 * s, adx);
    let veinMask = clamp(Math.max(wTemple * 0.76, wTearTrough * 0.68, wLatNeckVein * 0.56, dPostEar * 0.45), 0, 0.85);
    if (isLip[i] || wNoseTip > 0.45) veinMask *= 0.05;

    // Fibrous anisotropy over SCM neck tendons & nasal bridge fascia (coupled to subsurface.bin when present).
    const subHead = people?.subsurface ? readSubsurfaceVertex(people.subsurface, params.sex ?? 'female', srcV, params.bmi ?? 22.5) : null;
    const scmTendon = (1 - smoothstep(chinY - 0.01 * s, chinY + 0.025 * s, y)) * gauss(adx - 0.036 * s, 0.018 * s) * smoothstep(earZ + 0.01 * s, chinZ - 0.02 * s, z);
    const fibrousAniso = clamp(Math.max(scmTendon * 0.58, wNoseBridge * 0.30, (subHead?.tendonWeight ?? 0) * 0.55), 0, 0.85);

    // Regional pore size: largest on nose/medial cheeks, moderate forehead/chin, fine lateral cheeks/neck.
    let poreSize = 0.30;
    poreSize = mix(poreSize, 0.95, clamp(wNoseTip + 0.8 * wNoseBridge + 0.7 * wAlar, 0, 1));
    poreSize = Math.max(poreSize, 0.86 * wMedialPore);
    poreSize = Math.max(poreSize, 0.62 * Math.max(wForehead, wChinWarm));
    for (const eye of apertures) {
      const dLid = Math.hypot((x - eye.center[0]) / (0.016 * s), (y - eye.center[1]) / (0.011 * s));
      poreSize = mix(poreSize, 0.04, Math.exp(-0.5 * dLid * dLid) * 0.92);
    }
    if (isLip[i]) poreSize = 0.0;
    if (landmarks && style.scalp && !style.scalp.bald && y > eyeY + 0.035 * s) {
      const hlCheck = realisticHairlineField(style.scalp, x, y, z, landmarks, kHead, female);
      if (hlCheck > 0.35) {
        const scalpFade = smoothstep(0.35, 0.75, hlCheck);
        solarConvexity *= 1 - scalpFade;
        veinMask *= 1 - scalpFade;
        poreSize *= 1 - scalpFade;
      }
    }
    // Negate poreSize inside the male beard/moustache/jaw follicle zone to drive stubble shadow & cores.
    if (!female && !isLip[i]) {
      const inMoustache = gauss(dx, 0.024 * s) * gauss(y - (mouthY + 0.010 * s), 0.008 * s) * frontMask;
      const inJawBeard = (1 - smoothstep(mouthY - 0.004 * s, eyeY - 0.020 * s, y))
        * smoothstep(chinY - 0.038 * s, chinY - 0.008 * s, y)
        * smoothstep(earZ + 0.012 * s, chinZ - 0.045 * s, z);
      const beardZone = clamp(Math.max(inMoustache, inJawBeard), 0, 1);
      if (beardZone > 0.35) poreSize = -Math.max(0.28, poreSize);
    }

    colour.setXYZ(i, r, g, b);
    skinParam[i * 4] = clamp(rough, 0.16, 0.90);
    skinParam[i * 4 + 1] = clamp(trans, 0.05, 1.0);
    skinParam[i * 4 + 2] = clamp(oil, 0.03, 0.60);
    skinParam[i * 4 + 3] = micro;
    skinAnat[i * 4] = solarConvexity;
    skinAnat[i * 4 + 1] = veinMask;
    skinAnat[i * 4 + 2] = fibrousAniso;
    skinAnat[i * 4 + 3] = clamp(poreSize, -1.0, 1.0);
    creaseCoord[i * 4] = lidSD;
    creaseCoord[i * 4 + 1] = lidMask;
    creaseCoord[i * 4 + 2] = mouthSD;
    creaseCoord[i * 4 + 3] = mouthMask;
    if (lipTable && lipRingHere >= -3 && lipRingHere <= 5) {
      const kCol = lipTable.colOf[srcV];
      lipCoord[i * 4] = LIP_RING_VVERM[String(lipRingHere)];
      lipCoord[i * 4 + 1] = lipTable.archSign[kCol];
      lipCoord[i * 4 + 2] = lipTable.uArch[kCol];
      lipCoord[i * 4 + 3] = lipRingHere === -3 ? 0.25 : (lipRingHere === 5 ? 0.60 : 1.0);
    } else {
      lipCoord[i * 4] = -1.35;
      lipCoord[i * 4 + 1] = 0.0;
      lipCoord[i * 4 + 2] = 0.0;
      lipCoord[i * 4 + 3] = 0.0;
    }
  }

  // Build +Z outer-face triangle table so `restNorm.w` marks hidden inner oral/conjunctival pockets
  const yMouthLo = mouthY - 0.048 * s;
  const yFaceHi = eyeY + 0.08 * s;
  const outerFaceTris = [];
  let oxMin = Infinity, oxMax = -Infinity, oyMin = Infinity, oyMax = -Infinity;
  for (let t = 0; t < idx.length; t += 3) {
    const a = idx[t], b = idx[t + 1], c = idx[t + 2];
    const ay = pos.getY(a), by = pos.getY(b), cy = pos.getY(c);
    if (Math.max(ay, by, cy) < yMouthLo || Math.min(ay, by, cy) > yFaceHi) continue;
    const az = pos.getZ(a), bz = pos.getZ(b), cz = pos.getZ(c);
    if (Math.max(az, bz, cz) < eyeZ - 0.025) continue;
    const ax = pos.getX(a), bx = pos.getX(b), cx = pos.getX(c);
    if (Math.min(Math.abs(ax - xMid), Math.abs(bx - xMid), Math.abs(cx - xMid)) > 0.066 * s) continue;
    const lx = Math.min(ax, bx, cx), hx = Math.max(ax, bx, cx);
    const ly = Math.min(ay, by, cy), hy = Math.max(ay, by, cy);
    if (lx < oxMin) oxMin = lx;
    if (hx > oxMax) oxMax = hx;
    if (ly < oyMin) oyMin = ly;
    if (hy > oyMax) oyMax = hy;
    outerFaceTris.push([ax, ay, az, bx, by, bz, cx, cy, cz, lx, hx, ly, hy]);
  }
  const oInv = 1 / 0.0025;
  const oGw = outerFaceTris.length ? Math.max(1, Math.floor((oxMax - oxMin) * oInv) + 1) : 0;
  const oGh = outerFaceTris.length ? Math.max(1, Math.floor((oyMax - oyMin) * oInv) + 1) : 0;
  const oGrid = oGw ? new Array(oGw * oGh) : null;
  if (oGrid) {
    for (let k = 0; k < outerFaceTris.length; k++) {
      const tr = outerFaceTris[k];
      const gx0 = Math.max(0, Math.floor((tr[9] - oxMin) * oInv));
      const gx1 = Math.min(oGw - 1, Math.floor((tr[10] - oxMin) * oInv));
      const gy0 = Math.max(0, Math.floor((tr[11] - oyMin) * oInv));
      const gy1 = Math.min(oGh - 1, Math.floor((tr[12] - oyMin) * oInv));
      for (let gy = gy0; gy <= gy1; gy++) {
        const row = gy * oGw;
        for (let gx = gx0; gx <= gx1; gx++) {
          const cellIdx = row + gx;
          if (oGrid[cellIdx]) oGrid[cellIdx].push(tr);
          else oGrid[cellIdx] = [tr];
        }
      }
    }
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
    if (!isLip[i] && oGrid) {
      const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
      if (y >= yMouthLo && y <= yFaceHi && Math.abs(x - xMid) <= 0.056 * s && z > eyeZ - 0.04) {
        const gx = Math.floor((x - oxMin) * oInv), gy = Math.floor((y - oyMin) * oInv);
        const bucket = (gx >= 0 && gx < oGw && gy >= 0 && gy < oGh) ? oGrid[gy * oGw + gx] : null;
        let bestZ = -9;
        if (bucket) {
          for (let k = 0; k < bucket.length; k++) {
            const tr = bucket[k];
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
        }
        if (bestZ > -1 && bestZ - z > 0.0026 * s) innerCavity = 1;
      }
    }
    restNorm[i * 4 + 3] = innerCavity;
    if (innerCavity > 0.5 && lipCoord[i * 4 + 3] === 0) {
      lipCoord[i * 4] = 1.75;
    }
  }

  colour.needsUpdate = true;
  geometry.setAttribute('restPos', new THREE.BufferAttribute(restPos, 3));
  geometry.setAttribute('restNorm', new THREE.BufferAttribute(restNorm, 4));
  geometry.setAttribute('skinParam', new THREE.BufferAttribute(skinParam, 4));
  geometry.setAttribute('skinAnat', new THREE.BufferAttribute(skinAnat, 4));
  geometry.setAttribute('creaseCoord', new THREE.BufferAttribute(creaseCoord, 4));
  geometry.setAttribute('lipCoord', new THREE.BufferAttribute(lipCoord, 4));
  geometry.userData.headLandmarks = {
    eyeL: [eyeL?.center[0] ?? 0.0315, eyeL?.center[1] ?? 1.542, eyeL?.frontZ ?? 0.112, eyeL?.width ?? 0.026],
    eyeR: [eyeR?.center[0] ?? -0.0315, eyeR?.center[1] ?? 1.542, eyeR?.frontZ ?? 0.112, eyeR?.width ?? 0.026],
    mouth: [mouthX, mouthY, lipPeakZ, mouthHalfW],
    nose: [nosePt[0], nosePt[1], nosePt[2], s * asym],
    lipTint: [tintLin[0], tintLin[1], tintLin[2], cosmeticLipStr],
    baseSkin: [sr, sg, sb, female ? 1.0 : 0.0],
  };
}

/**
 * Copy exact sculpted head landmarks from `paintFace`'s `geometry.userData.headLandmarks`
 * into the head material's `uHeadEyeL` / `uHeadEyeR` / `uHeadMouth` / `uHeadNose` / `uHeadLipTint` uniforms.
 */
export function syncHeadMaterialLandmarks(material, geometry) {
  const lm = geometry?.userData?.headLandmarks;
  const u = material?.userData?.uniforms;
  if (!lm || !u) return false;
  u.uHeadEyeL?.value?.set?.(...lm.eyeL);
  u.uHeadEyeR?.value?.set?.(...lm.eyeR);
  u.uHeadMouth?.value?.set?.(...lm.mouth);
  u.uHeadNose?.value?.set?.(...lm.nose);
  if (lm.lipTint) u.uHeadLipTint?.value?.set?.(...lm.lipTint);
  if (lm.baseSkin) u.uHeadBaseSkin?.value?.set?.(...lm.baseSkin);
  return true;
}

/**
 * Pure CPU mirror of `hbEvalFaceDetail` for quantitative testing of lower-lid infraorbital
 * creases, wet waterline, lateral canthal laugh lines, alar/nasolabial fold + cheek pillow,
 * oral parentheses dimples, cutaneous white roll, and radially-fanned vermilion lip sulci.
 */
export function evalFaceMicroAnatomyAt(restP, headLandmarks, {
  age = 0,
  seed = 55,
  pMode = 0.5,
  lipCoord = null,
} = {}) {
  const eyeL = headLandmarks?.eyeL ?? [0.0315, 1.542, 0.112, 0.026];
  const eyeR = headLandmarks?.eyeR ?? [-0.0315, 1.542, 0.112, 0.026];
  const mouth = headLandmarks?.mouth ?? [0.0, 1.472, 0.125, 0.0235];
  const nose = headLandmarks?.nose ?? [0.0, 1.508, 0.136, 1.0];
  const skinSeed = ((Math.abs(seed | 0) * 1.6180339) % 97) + 1.13;
  const sHead = Math.max(0.72, Math.abs(nose[3]));
  const asym = nose[3] >= 0 ? 1 : -1;
  const nA = _cgNoise(restP[0] * 110 + skinSeed, restP[1] * 110, restP[2] * 110) - 0.5;
  const nB = _cgNoise(restP[0] * 240 + skinSeed * 1.4, restP[1] * 240, restP[2] * 240) - 0.5;

  let hMeso = 0, cavDark = 0, waterlineWet = 0, lashLine = 0, infraCrease = 0, crowFeet = 0;
  for (let e = 0; e < 2; e++) {
    const eye = e === 0 ? eyeL : eyeR;
    const side = e === 0 ? 1 : -1;
    const ex = (restP[0] - eye[0]) * side;
    const ey = restP[1] - eye[1];
    const ez = restP[2] - eye[2];
    if (Math.abs(ex) > 0.032 * sHead || Math.abs(ey) > 0.024 * sHead || ez < -0.022 * sHead) continue;
    const halfW = Math.max(0.0095, eye[3] * 0.5);
    const uEye = ex / halfW;
    const spanMask = clamp(1 - uEye * uEye * 0.92, 0, 1);
    const u01 = clamp(0.5 + 0.5 * uEye, 0, 1);
    const frontGate = smoothstep(-0.016 * sHead, -0.002 * sHead, ez);
    const loArcY = (-0.0044 + 0.0022 * ((uEye - 0.05) ** 2)) * sHead;
    const dyLo = loArcY - ey;

    waterlineWet = Math.max(waterlineWet, Math.exp(-(((dyLo - 0.00032 * sHead) / (0.00052 * sHead)) ** 2)) * smoothstep(0.02, 0.14, u01) * (1 - smoothstep(0.90, 1.0, u01)) * frontGate);
    lashLine = Math.max(lashLine, Math.exp(-(((dyLo - 0.00145 * sHead) / (0.00062 * sHead)) ** 2)) * smoothstep(0.12, 0.28, u01) * (1 - smoothstep(0.92, 1.0, u01)) * frontGate);
    const warpE = nA * 0.00055 * sHead;
    const ageEye = 0.46 * (1 + 1.35 * age);
    const c1 = Math.exp(-(((dyLo + warpE - 0.0024 * sHead) / (0.00055 * sHead)) ** 2)) * 0.72;
    const c2 = Math.exp(-(((dyLo - warpE - 0.0050 * sHead) / (0.00072 * sHead)) ** 2)) * 0.92;
    const c3 = Math.exp(-(((dyLo + warpE * 0.8 - 0.0078 * sHead) / (0.00088 * sHead)) ** 2)) * 0.56;
    const inf = (c1 + c2 + c3) * (spanMask ** 0.65) * frontGate * ageEye;
    infraCrease += inf;
    hMeso -= inf * 0.000095;
    cavDark += inf * 0.22;

    const latX = ex - halfW * 0.94;
    if (latX > -0.001 * sHead && latX < 0.017 * sHead) {
      const rRad = Math.hypot(latX, ey + 0.0008 * sHead);
      const ang = Math.atan2(ey + 0.0008 * sHead, Math.max(0.0001, latX));
      const rEnv = smoothstep(0.0015 * sHead, 0.0040 * sHead, rRad) * (1 - smoothstep(0.0105 * sHead, 0.0165 * sHead, rRad));
      const fan = Math.exp(-(((ang - (-0.40 + nA * 0.08)) / 0.068) ** 2)) * 0.70
        + Math.exp(-(((ang - (-0.14 - nA * 0.07)) / 0.062) ** 2)) * 0.92
        + Math.exp(-(((ang - (0.11 + nA * 0.06)) / 0.065) ** 2)) * 0.86
        + Math.exp(-(((ang - (0.34 - nA * 0.08)) / 0.070) ** 2)) * 0.58;
      const crow = fan * rEnv * frontGate * (0.34 + 0.88 * age);
      crowFeet += crow;
      hMeso -= crow * 0.000092;
      cavDark += crow * 0.20;
    }
  }

  const adx = Math.abs(restP[0] - nose[0]);
  const sideFace = restP[0] >= nose[0] ? 1 : -1;
  const mouthHW = Math.max(0.016, mouth[3]);
  const faceZGate = smoothstep(eyeL[2] - 0.022 * sHead, eyeL[2] + 0.006 * sHead, restP[2]);
  const alarDist = Math.abs(Math.hypot((adx - 0.0158 * sHead) * 1.25, (restP[1] - (nose[1] - 0.0036 * sHead)) * 0.82) - 0.0046 * sHead);
  const alarGate = smoothstep(0.011 * sHead, 0.0145 * sHead, adx) * (1 - smoothstep(0.020 * sHead, 0.024 * sHead, adx));
  const alarGroove = Math.exp(-((alarDist / (0.00125 * sHead)) ** 2)) * alarGate * faceZGate;
  hMeso -= alarGroove * 0.000145;
  cavDark += alarGroove * 0.30;

  const nlX0 = 0.0155 * sHead, nlY0 = nose[1] - 0.0035 * sHead;
  const nlX1 = mouthHW + 0.0068 * sHead, nlY1 = mouth[1] - 0.0025 * sHead;
  const tNL = clamp((nlY0 - restP[1]) / Math.max(0.010, nlY0 - nlY1), -0.08, 1.12);
  const nlCurveX = mix(nlX0, nlX1, clamp(tNL, 0, 1)) + 0.0038 * sHead * Math.sin(Math.PI * clamp(tNL, 0, 1));
  const dNL = adx - nlCurveX;
  const nlStrength = (0.58 + 0.85 * age) * (sideFace * asym > 0 ? 1.18 : 0.94) * smoothstep(0, 0.14, tNL) * (1 - smoothstep(0.84, 1.12, tNL)) * faceZGate;
  const nasolabial = Math.exp(-((dNL / (0.0018 * sHead)) ** 2)) * nlStrength;
  const cheekPillow = Math.exp(-(((dNL - 0.0068 * sHead) / (0.0052 * sHead)) ** 2)) * nlStrength * 0.000085;
  hMeso += cheekPillow - nasolabial * 0.000135;
  cavDark += nasolabial * 0.24;

  let whiteRoll = 0, lipSulcus = 0, vermilion = 0, lipMoisture = 0, lipPillow = 0;
  if (lipCoord && lipCoord[3] > 0.01 && lipCoord[0] > -0.68) {
    const vVerm = lipCoord[0], archSign = lipCoord[1], uArch = lipCoord[2], lipGate = lipCoord[3];
    const auArch = Math.abs(uArch);
    const isUp = smoothstep(-0.18, 0.22, archSign);
    const cellEdge = (_cgNoise(restP[0] * 420 + skinSeed * 1.1, restP[1] * 420, restP[2] * 420) - 0.5) * 0.024;
    const cupidRef = isUp * (0.028 * Math.exp(-(((auArch - 0.145) / 0.058) ** 2)) - 0.034 * Math.exp(-((uArch / 0.045) ** 2)));
    const loCornerRef = (1 - isUp) * (-0.055 * smoothstep(0.64, 0.98, auArch));
    const vRef = vVerm + cupidRef + loCornerRef + cellEdge;

    const rollStr = mix(0.26, 0.96, isUp) * (1 - 0.78 * smoothstep(0.62, 0.96, auArch));
    whiteRoll = Math.exp(-(((vRef + 0.095) / 0.082) ** 2)) * rollStr * lipGate * faceZGate;
    hMeso += whiteRoll * 0.000064;

    const bLo = mix(-0.115, -0.048, isUp);
    const bHi = mix(0.185, 0.105, isUp);
    vermilion = smoothstep(bLo, bHi, vRef) * (1 - smoothstep(1.24, 1.54, vVerm)) * lipGate;
    if (vermilion > 0.005) {
      const sulcEnv = smoothstep(-0.02, 0.18, vRef) * (1 - smoothstep(0.96, 1.26, vRef)) * (1 - 0.56 * smoothstep(0.72, 1.00, auArch));
      const fanSlope = mix(0.34, -0.15, isUp);
      const uFan = uArch * (1 + fanSlope * (0.82 - clamp(vRef, 0, 1)));
      const meander = (_cgFbm(uArch * 5.8 + skinSeed, vRef * 1.4, archSign * 1.7) - 0.5) * 0.042;
      const uMed = uArch + (_cgNoise(vRef * 3.4, archSign * 3.1, skinSeed) - 0.5) * 0.014;
      const medSulc = Math.exp(-((uMed / 0.023) ** 2)) * smoothstep(0.12, 0.42, vRef) * (1 - smoothstep(0.92, 1.20, vRef)) * mix(0.56, 0.94, isUp);

      const qP = _voronoi3((uFan + meander) * 9.6 + skinSeed * 0.4, vRef * 0.28 + archSign * 4.7, skinSeed * 0.13);
      const primSulc = ((1 - smoothstep(0, 0.155, qP.edge)) ** 1.75) * (0.48 + 0.52 * qP.h1);
      const primPillow = smoothstep(0.05, 0.34, qP.edge) * (1 - 0.22 * qP.r1 * qP.r1);

      const qS = _voronoi3((uFan - meander * 0.6) * 21.0 + 13.7, vRef * 0.68 + archSign * 9.1, skinSeed * 0.29);
      const secSulc = ((1 - smoothstep(0, 0.175, qS.edge)) ** 1.85) * (0.42 + 0.58 * qS.h1) * 0.42;

      const dryZone = (1 - smoothstep(0.38, 0.78, vRef)) * mix(0.38, 0.85, isUp);
      const obA = 1 - Math.abs(_cgNoise(uArch * 26 + vRef * 6.5 + skinSeed, vRef * 11, archSign * 2.3) * 2 - 1);
      const obB = 1 - Math.abs(_cgNoise(uArch * 26 - vRef * 6.5 + 7.9, vRef * 11 + skinSeed, archSign * 3.7) * 2 - 1);
      const rhombSulc = ((obA ** 4.6) + (obB ** 4.6)) * 0.11 * dryZone;

      const totalSulc = clamp(Math.max(medSulc * 0.86, primSulc * mix(1.06, 0.64, isUp)) + secSulc * mix(1.0, 0.76, isUp) + rhombSulc, 0, 1.10) * sulcEnv;
      lipPillow = primPillow * (1 - 0.60 * medSulc) * sulcEnv;
      lipSulcus = clamp(totalSulc, 0, 1) * vermilion;
      hMeso += (lipPillow * 0.000068 - totalSulc * 0.000132) * mix(1.12, 0.68, isUp) * vermilion;

      const moistZone = ((1 - isUp) * smoothstep(0.06, 0.44, vRef) * (0.66 + 0.34 * smoothstep(0.32, 0.78, vRef))
        + isUp * 0.42 * smoothstep(0.56, 0.94, vRef))
        * (1 - smoothstep(1.06, 1.36, vRef))
        * (1 - 0.50 * smoothstep(0.70, 1.0, auArch));
      lipMoisture = clamp(moistZone * vermilion * (1 - 0.84 * clamp(totalSulc, 0, 1)), 0, 1);
    }
  } else {
    const amxLip = Math.abs(restP[0] - mouth[0]);
    const lipSpanX = clamp(1 - ((amxLip / (mouthHW * 1.03)) ** 2), 0, 1);
    if (lipSpanX > 0.01 && Math.abs(restP[1] - mouth[1]) < 0.016 * sHead && restP[2] > mouth[2] - 0.022 * sHead) {
      const cupid = 0.00105 * sHead * Math.exp(-((amxLip / (0.0023 * sHead)) ** 2));
      const upB = mouth[1] + 0.0074 * (lipSpanX ** 0.45) * sHead - cupid;
      const loB = mouth[1] - 0.0078 * (lipSpanX ** 0.55) * sHead;
      whiteRoll = Math.exp(-((Math.min(Math.abs(restP[1] - upB), Math.abs(restP[1] - loB)) / (0.00082 * sHead)) ** 2)) * (lipSpanX ** 0.35) * faceZGate;
      hMeso += whiteRoll * 0.000052;
      if (pMode < -0.05) {
        const lipAmt = clamp(-pMode, 0, 1);
        const uLip = (restP[0] - mouth[0]) / Math.max(0.014, mouthHW);
        const dyLip = restP[1] - mouth[1];
        const uFan = uLip * (1 + 11 * Math.abs(dyLip));
        const qF = _voronoi3(uFan * 9.4 + skinSeed * 0.4, dyLip * 115, restP[2] * 35);
        const sulcus = (1 - smoothstep(0, 0.17, qF.edge)) ** 1.65;
        lipPillow = smoothstep(0.06, 0.34, qF.edge) * lipAmt;
        lipSulcus = clamp(sulcus, 0, 1) * lipAmt;
        hMeso += (lipPillow * 0.000058 - lipSulcus * 0.000125);
      }
    }
  }

  return { hMeso, cavDark, waterlineWet, lashLine, infraCrease, crowFeet, alarGroove, nasolabial, cheekPillow, whiteRoll, lipSulcus, vermilion, lipMoisture, lipPillow };
}

/**
 * Pure CPU mirror of the per-pixel physiological & cosmetic vermilion lip chromophore pass
 * (`HbO2` Q-band green>blue absorption on fair-to-tan skin, Fitzpatrick V-VI melanotic outer
 * border -> rose-mauve inner Klein's mucosa, and optional cosmetic lipTint).
 */
export function evalLipChromophoresAt(baseSkinLinear, {
  diffuseLinear = baseSkinLinear,
  vRef = 0.45,
  archSign = -1.0,
  sex = 'female',
  lipTintLinear = null,
  lipTintStrength = 0.0,
  capMott = 1.0,
} = {}) {
  const bx = Math.max(0.015, baseSkinLinear[0]);
  const by = Math.max(0.010, baseSkinLinear[1]);
  const bz = Math.max(0.008, baseSkinLinear[2]);
  const isFem = sex === 'female' ? 1.0 : 0.0;
  const skLum = 0.2126 * bx + 0.7152 * by + 0.0722 * bz;
  const darkT = 1.0 - smoothstep(0.038, 0.24, skLum);
  const isUpLip = smoothstep(-0.18, 0.22, archSign);
  const wetZone = smoothstep(0.32, 0.88, vRef) * (1.0 - 0.30 * smoothstep(1.08, 1.40, vRef));
  const fairBoost = smoothstep(0.22, 0.56, skLum);
  const loFair = (1.0 - isUpLip) * (0.16 + 0.18 * fairBoost);
  const hemeOD = (mix(0.32, 0.66, isFem) + 0.24 * fairBoost + loFair + 0.38 * wetZone) * (1.0 - 0.68 * darkT) * capMott;

  let r = diffuseLinear[0] * Math.exp(-hemeOD * 0.26);
  let g = diffuseLinear[1] * Math.exp(-hemeOD * 0.84);
  let b = diffuseLinear[2] * Math.exp(-hemeOD * 0.58);

  const roseScR = mix(0.73, 0.82, isUpLip);
  const roseScG = mix(0.35, 0.40, isUpLip);
  const roseScB = mix(0.42, 0.47, isUpLip);
  const roseMix = (mix(0.12, 0.40, isFem) + 0.16 * wetZone) * (1.0 - 0.85 * darkT);
  r = mix(r, bx * roseScR + 0.032 * (1 - darkT), roseMix);
  g = mix(g, by * roseScG + 0.007 * (1 - darkT), roseMix);
  b = mix(b, bz * roseScB + 0.012 * (1 - darkT), roseMix);

  if (darkT > 0.01) {
    const outerMel = smoothstep(-0.02, 0.16, vRef) * (1.0 - smoothstep(0.34, 0.78, vRef)) * (0.52 + 0.48 * isUpLip);
    r *= Math.exp(-darkT * outerMel * 0.30);
    g *= Math.exp(-darkT * outerMel * 0.48);
    b *= Math.exp(-darkT * outerMel * 0.44);
    const innerMuc = smoothstep(0.22, 0.84, vRef);
    const dmMix = darkT * innerMuc * 0.66;
    r = mix(r, bx * 1.24 + 0.028, dmMix);
    g = mix(g, by * 1.0 * 0.72 + 0.0065, dmMix);
    b = mix(b, bz * 0.84 + 0.0095, dmMix);
  }

  if (lipTintLinear && lipTintStrength > 0.01) {
    const cosmW = clamp(lipTintStrength * (1.0 - 0.48 * smoothstep(0.86, 1.20, vRef)), 0, 0.90);
    const shadeRel = clamp(((diffuseLinear[0] + diffuseLinear[1] + diffuseLinear[2]) / 3) / Math.max(0.02, (bx + by + bz) / 3), 0.52, 1.18);
    r = mix(r, lipTintLinear[0] * shadeRel, cosmW);
    g = mix(g, lipTintLinear[1] * shadeRel, cosmW);
    b = mix(b, lipTintLinear[2] * shadeRel, cosmW);
  }

  const bLo = mix(-0.115, -0.048, isUpLip);
  const bHi = mix(0.185, 0.105, isUpLip);
  const vermilion = smoothstep(bLo, bHi, vRef);
  return {
    color: [mix(diffuseLinear[0], r, vermilion), mix(diffuseLinear[1], g, vermilion), mix(diffuseLinear[2], b, vermilion)],
    vermilion,
    hemeOD,
    darkT,
  };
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
  // Preserve authentic deep espresso-brown eyes and natural muted green/hazel/blue stroma without neon glow.
  const darkT = smoothstep(0.007, 0.045, lum);
  const targetLum = mix(0.020, 0.044, darkT);
  const gain = clamp(targetLum / Math.max(0.008, lum), 1.0, 1.28);
  const rawBase = [c.r * gain, c.g * gain, c.b * gain];
  const rawLum = 0.2126 * rawBase[0] + 0.7152 * rawBase[1] + 0.0722 * rawBase[2];
  const base = rawBase.map((v) => mix(rawLum, v, 0.72));
  const collWarm = mix(0.16, 0.78, darkT);
  const collaretteCol = [
    base[0] * mix(1.24, 1.38, darkT) + 0.048 * collWarm,
    base[1] * mix(1.04, 1.08, darkT) + 0.020 * collWarm,
    base[2] * mix(0.66, 0.60, darkT) + 0.005 * collWarm,
  ];

  const out = [0, 0, 0], scl = [0, 0, 0];
  for (let o = 0; o < S * S; o++) {
    const t = F.t[o], ca = F.cosA[o];
    const far = smoothstep(1.02, 1.65, t);
    // Slight physiological yellowing / warm ivory pinguecula tint near horizontal medial/lateral corners
    const cornerYellow = smoothstep(1.04, 1.48, t) * (ca * ca) * (0.65 + 0.35 * F.mottle[o]);
    const vein = F.vein[o] * 0.44;

    scl[0] = (0.50 - 0.07 * far + 0.036 * cornerYellow) * (1 - vein * 0.14);
    scl[1] = (0.472 - 0.112 * far + 0.018 * cornerYellow) * (1 - vein * 0.76);
    scl[2] = (0.448 - 0.132 * far - 0.054 * cornerYellow) * (1 - vein * 0.82);

    if (t < 1.10) {
      const k = clamp((t - pupilRatio) / (1 - pupilRatio), 0, 1);
      const colRing = Math.exp(-(((k - 0.24 - F.ringJit[o]) / 0.16) ** 2));
      const limbalDark = (1 - 0.86 * smoothstep(0.72, 0.99, t)) * (0.62 + 0.38 * smoothstep(0, 0.08, k));
      const pupilOpen = smoothstep(pupilRatio - 0.020, pupilRatio + 0.024, t);
      const limbusBlend = smoothstep(0.94, 1.06, t);
      const fib = (0.30 + 1.08 * F.fiber[o]) * (1 - 0.58 * F.crypt[o]);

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
        // Natural upper-eyelid ambient darkening across upper iris & outer sclera periphery
        const sh = isIris ? (1 - 0.30 * smoothstep(-0.18, 0.90, sn) * (0.35 + 0.65 * (rr / irisR))) : (1 - 0.16 * smoothstep(irisR, R * 0.95, rr));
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
      const dropMax = 0.0039 * (R / 0.0144);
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
          const cornerBoost = 1 - 0.10 * Math.sin(Math.PI * u);
          const alpha = ((1 - f) ** 1.48) * 0.84 * cornerBoost;
          SC.push(0.07, 0.036, 0.030, alpha);
          if (i > 0 && j > 0) {
            const a = sBase + (i - 1) * (sRows + 1) + (j - 1);
            const b = a + sRows + 1;
            SI_IDX.push(a, b, a + 1, a + 1, b, b + 1);
          }
        }
      }
    }

    // Conformal Lower-Lid & Canthus Contact Shadow Ribbon (prevents glowing white lower sclera!)
    if (eye.lower.length >= 6) {
      const sSteps = 28, sRows = 4;
      const sBase = SP.length / 3;
      const riseMax = 0.00215 * (R / 0.0144);
      for (let i = 0; i <= sSteps; i++) {
        const u = i / sSteps;
        const loPt = sampleCurve(eye.lower, u);
        for (let j = 0; j <= sRows; j++) {
          const f = j / sRows; // 0 at lower lid margin -> 1 faded upward onto sclera
          const px = loPt[0];
          const py = loPt[1] - 0.00045 + f * riseMax;
          const dx = px - center[0], dy = py - center[1];
          const rProj = cProf(Math.asin(clamp(Math.hypot(dx, dy) / Rc, 0, 0.98))) + 0.00012;
          const pz = center[2] + Math.sqrt(Math.max(1e-6, rProj * rProj - dx * dx - dy * dy));
          const nrm = [dx / rProj, dy / rProj, (pz - center[2]) / rProj];
          SP.push(px, py, pz);
          SN.push(nrm[0], nrm[1], nrm[2]);
          const cornerBoost = 1 - 0.65 * Math.sin(Math.PI * u);
          const alpha = ((1 - f) ** 1.55) * (0.64 + 0.22 * cornerBoost);
          SC.push(0.10, 0.048, 0.042, alpha);
          if (i > 0 && j > 0) {
            const a = sBase + (i - 1) * (sRows + 1) + (j - 1);
            const b = a + sRows + 1;
            SI_IDX.push(a, a + 1, b, a + 1, b + 1, b);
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
        MN.push(0, 0.26, 0.966);
        MP.push(loPt[0], loPt[1] + mh * 0.42, 0.5 * (zLid + zBall) + 0.00006);
        MN.push(0, 0.34, 0.940);
        MP.push(loPt[0], loPt[1] + mh, zBall);
        MN.push(dx / rBall, 0.24, 0.94);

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
    specularIntensity: 0.85,
    envMapIntensity: 2.1,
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

  // Wet tear meniscus along lower lid margin (calibrated to prevent blinding HDR softbox white stripe!)
  const meniscusMat = new THREE.MeshPhysicalMaterial({
    color: 0x000000,
    roughness: 0.14,
    metalness: 0,
    ior: 1.38,
    specularIntensity: 0.26,
    envMapIntensity: 0.18,
    transparent: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    fog: false,
    side: THREE.FrontSide,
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

/** What sets one person's eyebrows apart. Lengths in metres on an eye 21.5 mm wide, from the middle of the eye outward. */
export function browTraits(seed = 55, female = true) {
  const r = rng(((seed || 1) * 7907 + 131) >>> 0 || 9), n = () => r() * 2 - 1;
  return {
    from: -0.0146 + 0.0012 * n(), // inner end
    to: 0.0292 + 0.0014 * n(), // tip of the tail
    height: (female ? 0.0182 : 0.0160) + 0.0010 * n(),
    arch: (female ? 0.0032 : 0.0020) + 0.0012 * n(), // how far the brow climbs from the inner end
    peak: 0.62 + 0.07 * n(), // where along the brow
    drop: (female ? 0.0054 : 0.0046) + 0.0012 * n(), // from the peak down to the tip
    thick: (female ? 0.94 : 1.24) * (1 + 0.20 * n()),
    dense: (female ? 0.94 : 1.0) * (1 + 0.16 * n()),
    uneven: 0.6 + 0.6 * r(),
  };
}

/** Height of the middle of the brow above the eye at `u`, 0 at the inner end and 1 at the tip. */
function browHeight(b, u, higher = 1) {
  const up = smoothstep(-0.12, b.peak, u), down = Math.max(0, (u - b.peak) / (1 - b.peak));
  return b.height + b.arch * up - b.drop * down ** 1.55 + b.uneven * (0.0011 * higher * gauss(u - 0.62, 0.25) + 0.0005 * gauss(u - 0.12, 0.15));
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
  const brow = browTraits(seed, female);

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
  const nearMaxZ = createMaxZGrid(nearTris, 1e-6, 0.0025);

  const P = [], N = [], C = [], I = [];
  const rawBrow = calmHair(new THREE.Color(params.hair?.browColor || params.hair?.rootColor || params.hair?.color || '#241a15').toArray());
  const rawBrowLum = 0.2126 * rawBrow[0] + 0.7152 * rawBrow[1] + 0.0722 * rawBrow[2];
  const ageBrowT = smoothstep(50, 80, params.age ?? 34);
  // Complexion-faithful keratin brow pigment: keep mature/grey brows naturally salt-and-pepper rather than flat pale grey plastic.
  const baseCol = new THREE.Color().fromArray(rawBrow).lerp(new THREE.Color(0x3a2c22), rawBrowLum > 0.18 ? 0.42 : 0.08);
  const darkCol = baseCol.clone().multiplyScalar(0.58);
  const midCol = baseCol.clone().multiplyScalar(1.42);
  const silverCol = new THREE.Color(0.36, 0.35, 0.33);
  const most = Math.round(1050 * brow.dense * Math.sqrt(brow.thick));

  for (const eye of apertures) {
    const { side } = eye;
    const E = eye.center;
    const s = (eye.width / 0.0215) || 1;
    let placed = 0;
    for (let attempt = 0; attempt < 6800 && placed < most; attempt++) {
      const u = rand();
      // Sample wider than [-1, 1] with a steep Gaussian falloff so brow margins feather organically into fine hairs with zero hard edge.
      const v = (rand() * 2 - 1) * 1.42;

      // Fuller soft natural brow thickness tapering delicately at tail
      const thickBase = u < 0.20
        ? mix(0.0034, 0.0038, u / 0.20)
        : u < 0.64
          ? mix(0.0038, 0.0028, (u - 0.20) / 0.44)
          : mix(0.0028, 0.00105, (u - 0.64) / 0.36);

      // Scale tail density with thickness so narrowing toward the tip thins out into wispy hairs instead of piling into a solid wedge.
      const innerSparse = smoothstep(-0.06, 0.34, u) ** 1.20;
      const tailFade = 1 - 0.56 * smoothstep(0.58, 1.0, u);
      const archDense = (0.20 + 0.80 * innerSparse) * (thickBase / 0.0038) * tailFade;
      const spineDense = Math.exp(-2.35 * (v * v));
      // Denser along lower half ("darker underneath"), with gentle softness along the lower margin
      const lowerBias = v < 0 ? 1.14 : 0.86;
      if (rand() > archDense * spineDense * lowerBias) continue;
      placed++;

      const halfThick = thickBase * brow.thick * 1.10 * s;

      const x0 = E[0] + side * mix(brow.from, brow.to, u) * s;
      const y0Hair = E[1] + browHeight(brow, u, side * asym) * s + v * halfThick;

      // Natural directional brow hair slant: softly brushed upward-outward at head, sleek sweep across arch, organic micro-scatter at edges
      const baseAngle = mix(0.64, 1.44, smoothstep(0.0, 0.52, u)) + 0.20 * smoothstep(0.60, 1.0, u);
      const herringbone = v > 0
        ? 0.24 * clamp(v, -1, 1) * smoothstep(0.14, 0.48, u)
        : 0.20 * clamp(v, -1, 1) * smoothstep(0.10, 0.55, u);
      const scatter = 0.34 + 0.14 * Math.min(1, Math.abs(v));
      const ang = side * (baseAngle + herringbone + (rand() - 0.5) * scatter);

      const hairLen = mix(0.0044, 0.0064, Math.sin(Math.PI * Math.min(1, u * 0.85 + 0.12)))
        * (1 - 0.38 * smoothstep(0.68, 1.0, u))
        * (0.78 + 0.38 * rand()) * (1 + 0.22 * ageBrowT) * s;
      const w0 = (0.000160 + 0.000078 * rand()) * (1 - 0.22 * smoothstep(0.65, 1.0, u)) * s;

      // Clearly darker underneath (v < 0), softer/lighter on upper feathered hairs & inner head; salt-and-pepper hairs on seniors
      const innerSoft = 0.86 + 0.20 * (1 - smoothstep(0.0, 0.26, u));
      const underDark = mix(0.50, 1.24, clamp(0.5 * (v + 1), 0, 1)) * (0.82 + 0.34 * rand()) * innerSoft;
      const isSilverHair = (ageBrowT > 0.1 || rawBrowLum > 0.18) && rand() < Math.max(ageBrowT * 0.58, rawBrowLum > 0.18 ? 0.50 : 0);
      const col = isSilverHair
        ? silverCol.clone().multiplyScalar(0.78 + 0.42 * rand())
        : darkCol.clone().lerp(midCol, clamp(underDark - 0.34, 0, 1));
      // Sub-pixel fiber translucency: rich cohesive body underneath, wispy & feathered at inner head, margins & tail
      const edgeSoft = 0.24 + 0.76 * Math.exp(-1.15 * v * v);
      const baseOp = (0.34 + 0.44 * smoothstep(0.0, 0.32, u))
        * (1 - 0.54 * smoothstep(0.62, 1.0, u))
        * (v < 0 ? 1.12 : 0.78)
        * edgeSoft
        * 1.18;

      const segs = 4;
      let prevIdx = null;
      const bend = side * (0.14 + 0.18 * rand()) * smoothstep(0.15, 0.72, u);
      const nEps = 0.0025 * s;
      for (let k = 0; k <= segs; k++) {
        const f = k / segs;
        const aNow = ang + bend * f;
        const px = x0 + Math.sin(aNow) * hairLen * f;
        const py = y0Hair + Math.cos(aNow) * hairLen * f;
        const zSkin = nearMaxZ(px, py);
        if (zSkin < -1) break;

        // Follow the curving supraorbital & temple surface normal so side-profile brows shade with the skin beneath.
        const zL = nearMaxZ(px - nEps, py), zR = nearMaxZ(px + nEps, py);
        const zD = nearMaxZ(px, py - nEps), zU = nearMaxZ(px, py + nEps);
        const sx = clamp((zL > -1 && zR > -1) ? (zL - zR) / (2 * nEps) : side * 0.38 * smoothstep(0.25, 1.0, u), -0.85, 0.85);
        const sy = clamp((zD > -1 && zU > -1) ? (zD - zU) / (2 * nEps) : 0.10, -0.55, 0.55);
        const sLen = Math.hypot(sx, sy, 1);
        const snx = sx / sLen, sny = sy / sLen, snz = 1 / sLen;

        const lift = (0.00012 + 0.00044 * Math.sin(Math.PI * Math.min(1, f * 0.92 + 0.06))
          + (v < 0 ? 0.00005 : 0.00016) * f) * s;
        const hx = px + snx * lift, hy = py + sny * lift, pz = zSkin + snz * lift;
        const hw = w0 * (1 - 0.85 * (f ** 1.15));
        const perpX = -Math.cos(aNow), perpY = Math.sin(aNow);

        const n1x = snx + perpX * 0.24, n1y = sny + perpY * 0.24, n1z = snz;
        const n1l = Math.hypot(n1x, n1y, n1z) || 1;
        const n2x = snx - perpX * 0.24, n2y = sny - perpY * 0.24, n2z = snz;
        const n2l = Math.hypot(n2x, n2y, n2z) || 1;

        const bIdx = P.length / 3;
        P.push(hx + perpX * hw, hy + perpY * hw, pz, hx - perpX * hw, hy - perpY * hw, pz);
        N.push(n1x / n1l, n1y / n1l, n1z / n1l, n2x / n2l, n2y / n2l, n2z / n2l);
        const shadeF = (0.74 + 0.32 * f) * underDark;
        const hairAlpha = clamp(baseOp * smoothstep(0.0, 0.18, f + 0.08) * (1 - smoothstep(0.55, 1.0, f)), 0.03, 0.86);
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

  // Suppress grazing dielectric F0/F90 Fresnel glare so dark eyebrows stay matte keratin hairs even in profile on dark skin.
  const specTint = baseCol.clone().lerp(new THREE.Color(0x9a8878), 0.28);
  const mat = new THREE.MeshPhysicalMaterial({
    vertexColors: true,
    transparent: true,
    depthWrite: false,
    roughness: 0.90,
    metalness: 0,
    ior: 1.50,
    specularIntensity: 0.06,
    specularColor: specTint,
    envMapIntensity: 0.04,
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

    // 2. Individual curved, tapered, micro-clumped upper lashes staggered across 2 subtle tarsal rows
    const upperCount = female ? 136 : 76;
    const clumpCount = Math.ceil(upperCount / 3.5);
    const clumpTargets = [];
    for (let c = 0; c < clumpCount; c++) {
      clumpTargets.push(0.05 + (0.985 - 0.05) * ((c + 0.5) / clumpCount) + (rand() - 0.5) * 0.018);
    }
    for (let k = 0; k < upperCount; k++) {
      const uBase = 0.05 + (0.985 - 0.05) * (k / (upperCount - 1));
      const u = clamp(uBase + (rand() - 0.5) * 0.010, 0.04, 0.99);
      const [px, py, pz] = sampleCurve(upper, u);
      const rowOff = (k % 2 === 0 ? 1 : -1) * 0.00011 * scale;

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

      const clumpU = clumpTargets[Math.min(clumpCount - 1, Math.floor(k / 3.5))];
      const clumpPull = (clumpU - u) * side * 0.065 * scale;
      const fanX = side * (u - 0.22) * (female ? 0.82 : 0.70) + (rand() - 0.5) * 0.09;
      const liftVar = 0.84 + 0.26 * rand();

      const segs = 4;
      const pts = [], widths = [];
      const w0 = (0.00031 + 0.00009 * rand()) * scale;
      const wTip = 0.000058 * scale;
      for (let j = 0; j <= segs; j++) {
        const f = j / segs;
        const x = px + fanX * len * (0.65 * f + 0.35 * f * f) + clumpPull * f * f;
        const y = py + rowOff - 0.00008 * scale + len * (0.04 * f + 0.60 * f * f) * liftVar;
        const z = pz + rowOff * 0.5 + 0.00020 * scale + len * (0.70 * f - 0.16 * f * f);
        pts.push([x, y, z]);
        widths.push(w0 + (wTip - w0) * (f ** 0.78));
      }
      pushRibbon(pts, widths, [1, 0, 0.26 * side]);
    }

    // 3. Delicate micro-clumped lower lashes growing from the outer lower tarsal rim
    const lowerCount = female ? 54 : 36;
    const lowerClumpCount = Math.ceil(lowerCount / 2.5);
    const lowerClumpTargets = [];
    for (let c = 0; c < lowerClumpCount; c++) {
      lowerClumpTargets.push(0.14 + (0.95 - 0.14) * ((c + 0.5) / lowerClumpCount) + (rand() - 0.5) * 0.016);
    }
    for (let k = 0; k < lowerCount; k++) {
      const uBase = 0.14 + (0.95 - 0.14) * (k / (lowerCount - 1));
      const u = clamp(uBase + (rand() - 0.5) * 0.016, 0.13, 0.96);
      const [px, py, pz] = sampleCurve(lower, u);

      const arch = Math.sin(Math.PI * clamp((u - 0.12) / 0.88, 0, 1));
      const len = (0.0016 + 0.0015 * (0.35 + 0.65 * u) * arch) * scale * (0.78 + 0.42 * rand());
      const lClumpU = lowerClumpTargets[Math.min(lowerClumpCount - 1, Math.floor(k / 2.5))];
      const lClumpPull = (lClumpU - u) * side * 0.042 * scale;
      const fanX = side * (u - 0.35) * 0.58 + (rand() - 0.5) * 0.10;
      const segs = 3;
      const pts = [], widths = [];
      const w0 = (0.000185 + 0.00005 * rand()) * scale;
      const wTip = 0.000048 * scale;
      for (let j = 0; j <= segs; j++) {
        const f = j / segs;
        const x = px + fanX * len * f + lClumpPull * f * f;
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
    roughness: 0.36,
    metalness: 0,
    side: THREE.DoubleSide,
    name: 'lashes',
  });
  const mesh = skinned(g, mat, skeleton, 'lashes');
  mesh.castShadow = false;
  mesh.receiveShadow = false;
  return mesh;
}
