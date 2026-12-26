// Anatomical FACS facial expression rig, inner oral-cavity shading, procedural upper & lower
// dental arches, and coherent dynamic deformation of head skin, 3D eyebrows, 3D eyelashes,
// upper-lid contact shadow, and wet lower-lid tear meniscus for adult human-body characters.
//
// Works directly in rest space on the 32,520-vertex GNM-derived body mesh using surface
// geodesic separation across the oral cavity (mouth_sock) and conjunctival eyelid pockets,
// TMJ condyle mandible rotation, spherical cornea-safe eyelid sliding, and physiological
// vertical lid-gaze coupling.

import * as THREE from 'three';
import { BONE } from './vendor/bases.js';
import { skinned } from './vendor/meshUtils.js';
import { clamp, smoothstep } from './vendor/geometry.js';
import { syncBeardExpression } from './beardLook.js';

const gauss = (x, s) => Math.exp(-0.5 * (x / s) ** 2);
const mix = (a, b, t) => a + (b - a) * t;

function sampleCurve(pts, u) {
  const f = clamp(u, 0, 1) * (pts.length - 1);
  const i = Math.min(pts.length - 2, Math.floor(f));
  const t = f - i;
  const a = pts[i], b = pts[i + 1];
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

function signedLineDist2D(px, py, ax, ay, bx, by, outwardSign) {
  const ux = bx - ax, uy = by - ay;
  const len = Math.hypot(ux, uy) || 1e-9;
  const t = clamp(((px - ax) * ux + (py - ay) * uy) / (len * len), 0, 1);
  const cx = ax + ux * t, cy = ay + uy * t;
  const dx = px - cx, dy = py - cy;
  // Normal pointing laterally outward (+X for left side +1, -X for right side -1) and upward (+Y)
  const nx = (-uy / len) * outwardSign < 0 ? (uy / len) : (-uy / len);
  const ny = (-uy / len) * outwardSign < 0 ? (-ux / len) : (ux / len);
  return { signed: dx * nx + dy * ny, dist: Math.hypot(dx, dy), t };
}

function runBoundedDijkstra(adj, seeds, maxDist) {
  const dist = new Float32Array(adj.length).fill(1e9);
  const queue = [];
  for (let i = 0; i < seeds.length; i++) {
    const s = seeds[i];
    dist[s] = 0;
    queue.push(s);
  }
  while (queue.length > 0) {
    let bestIdx = 0;
    for (let i = 1; i < queue.length; i++) {
      if (dist[queue[i]] < dist[queue[bestIdx]]) bestIdx = i;
    }
    const u = queue[bestIdx];
    queue[bestIdx] = queue[queue.length - 1];
    queue.pop();
    const du = dist[u];
    if (du > maxDist) continue;
    const list = adj[u];
    for (let i = 0; i < list.length; i += 2) {
      const v = list[i], w = list[i + 1];
      const nd = du + w;
      if (nd < dist[v] && nd <= maxDist) {
        if (dist[v] > 1e8) queue.push(v);
        dist[v] = nd;
      }
    }
  }
  return dist;
}

function maxTriZAtXY(tris, x, y) {
  let best = -9;
  for (let i = 0; i < tris.length; i++) {
    const t = tris[i];
    if (x < t[9] || x > t[10] || y < t[11] || y > t[12]) continue;
    const ax = t[0], ay = t[1], az = t[2];
    const bx = t[3], by = t[4], bz = t[5];
    const cx = t[6], cy = t[7], cz = t[8];
    const det = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
    if (Math.abs(det) < 1e-12) continue;
    const u = ((x - ax) * (cy - ay) - (cx - ax) * (y - ay)) / det;
    if (u < -1e-5) continue;
    const v = ((bx - ax) * (y - ay) - (x - ax) * (by - ay)) / det;
    if (v < -1e-5 || u + v > 1 + 1e-5) continue;
    const z = ax * 0 + az + u * (bz - az) + v * (cz - az);
    if (z > best) best = z;
  }
  return best;
}

/**
 * Build realistic upper & lower dental arches + scalloped gingival margins seated inside
 * the oral vestibule behind the inner lip mucosal walls. Skinned to `Bip01_Head`, with the
 * lower mandibular arch rotating around the TMJ condyle when the jaw opens.
 */
export function buildDentalArches(landmarks, mouthMidX, mouthHalfW, s, skeleton) {
  const my = landmarks.mouthY;
  const mz = landmarks.nose[2] - 0.0162 * s;
  // True human maxillary arch width (~37 mm across premolars, curving inward & deeply backward at molars
  // so posterior teeth & buccal corridor stay >10 mm inside outer cheek skin under every smirk/jaw shift)
  const archW = Math.min(0.0202 * s, mouthHalfW * 0.94);
  const archDepth = 0.0225 * s;

  const P = [], N = [], C = [], I = [];
  const lowerVertexStart = { idx: 0 };

  // 6 teeth per quadrant in normalized arch parameter u in [-1, 1] (broad central incisor, tucked lateral, canine, PM1, PM2, M1)
  const BOUNDARIES = [0.0, 0.222, 0.372, 0.515, 0.675, 0.838, 1.0];

  const toothProfile = (au, isUpper) => {
    let toothIdx = 5, localU = 0.5;
    for (let k = 0; k < 6; k++) {
      if (au <= BOUNDARIES[k + 1] + 1e-6) {
        toothIdx = k;
        localU = clamp((au - BOUNDARIES[k]) / (BOUNDARIES[k + 1] - BOUNDARIES[k]), 0, 1);
        break;
      }
    }
    const embrasure = 1 - Math.sin(Math.PI * localU); // 1 at interproximal gap, 0 at tooth center
    // Subtle rounded mesial/distal incisal corners (delicate on broad central incisors, never sawtooth)
    const cornerScale = toothIdx === 0 ? 0.00028 : 0.00042;
    const cornerNotch = cornerScale * s * (embrasure ** 2.6);
    let incisalLift = cornerNotch;
    if (toothIdx === 1) incisalLift += (isUpper ? 0.00082 : 0.00035) * s; // maxillary lateral incisor sits naturally higher
    else if (toothIdx === 2) incisalLift += (isUpper ? 0.00045 : 0.00015) * s - 0.00018 * s * Math.sin(Math.PI * localU) + 0.00022 * s * embrasure;
    else if (toothIdx >= 3) incisalLift += (0.00075 + 0.00024 * (toothIdx - 3)) * s;
    return { toothIdx, localU, embrasure, incisalLift };
  };

  const buildArch = (isUpper) => {
    if (!isUpper) lowerVertexStart.idx = P.length / 3;
    const cols = 60, rows = 6;
    const baseV = P.length / 3;
    // Natural ~1.4 mm maxillary central incisor display at rest with normal overjet & overbite occlusion
    const zFront = isUpper ? (mz - 0.0028 * s) : (mz - 0.0043 * s);
    const yEdgeBase = isUpper ? (my - 0.00062 * s) : (my - 0.00090 * s);
    const crownH = (isUpper ? 0.0068 : 0.0054) * s;
    const gumH = 0.0044 * s;
    const dirY = isUpper ? 1 : -1;

    for (let r = 0; r <= rows; r++) {
      const fr = r / rows; // 0 = incisal edge .. 0.64 = cervical gumline .. 1.0 = alveolar gingiva
      for (let c = 0; c <= cols; c++) {
        const u = (c / cols) * 2 - 1; // -1 right posterior .. +1 left posterior
        const au = Math.abs(u);
        const { toothIdx, localU, embrasure, incisalLift } = toothProfile(au, isUpper);

        const gumArch = 0.56 + 0.44 * Math.sin(Math.PI * localU);
        const gumStart = 0.58 + 0.09 * gumArch;
        const isGum = smoothstep(gumStart - 0.055, gumStart + 0.055, fr);

        const x = mouthMidX + u * archW * (1 - 0.18 * (au ** 2.4));
        const yOff = fr <= 0.64
          ? (fr / 0.64) * crownH + (1 - fr / 0.64) * incisalLift
          : crownH + ((fr - 0.64) / 0.36) * gumH;
        const y = yEdgeBase + dirY * yOff;

        const archZ = zFront - archDepth * (au ** 1.72);
        const crownBulge = (1 - isGum) * (0.00068 * Math.sin(Math.PI * clamp(fr / 0.64, 0, 1)) - 0.00064 * (embrasure ** 1.9) * (1 - 0.28 * fr)) * s;
        const incisalTuck = fr < 0.12 ? -0.00024 * s * (1 - fr / 0.12) : 0;
        const gumBulge = isGum * 0.00034 * s * Math.sin(Math.PI * clamp((fr - 0.64) / 0.36, 0, 1));
        const z = archZ + crownBulge + incisalTuck + gumBulge;

        // Per-tooth 3D cylindrical labial normal roll so individual incisors & canines catch distinct highlights
        const toothRollX = Math.sign(u || 1) * (localU - 0.5) * 0.46 * (1 - isGum);
        const nxRaw = 1.80 * archDepth * Math.sign(u) * (au ** 0.80) / archW + toothRollX;
        const nyRaw = dirY * (isGum ? 0.18 : -0.08 + 0.24 * fr);
        const nzRaw = 1.0;
        const nl = Math.hypot(nxRaw, nyRaw, nzRaw) || 1;

        P.push(x, y, z);
        N.push(nxRaw / nl, nyRaw / nl, nzRaw / nl);

        // Warm natural shaded pearl-ivory enamel + translucent grey-ivory incisal edge + upper-lip overhang shadow + buccal corridor
        const corridor = Math.max(0.04, (1 - 0.92 * (au ** 1.32))) * (isUpper ? 0.66 : 0.48);
        const lipShadow = 1 - 0.56 * smoothstep(0.02, 0.66, fr);
        const embrasureAO = 1 - 0.36 * (embrasure ** 2.2) * (1 - isGum);
        const canineWarm = toothIdx === 2 ? 0.055 : (toothIdx >= 3 ? 0.042 : 0);
        const cervical = smoothstep(0.24, 0.64, fr) * (1 - isGum);
        const incisalHalo = (1 - smoothstep(0.0, 0.24, fr)) * (1 - isGum) * (toothIdx <= 1 ? 1.0 : 0.45);

        const bodyR = 0.74, bodyG = 0.665 - 0.032 * cervical - canineWarm * 0.45, bodyB = 0.585 - 0.068 * cervical - canineWarm;
        const enamelR = mix(bodyR, 0.50, incisalHalo * 0.46);
        const enamelG = mix(bodyG, 0.485, incisalHalo * 0.46);
        const enamelB = mix(bodyB, 0.480, incisalHalo * 0.40);
        const gumR = 0.40, gumG = 0.130, gumB = 0.140;
        const shade = corridor * lipShadow * embrasureAO;

        C.push(
          mix(enamelR, gumR, isGum) * shade,
          mix(enamelG, gumG, isGum) * shade,
          mix(enamelB, gumB, isGum) * shade,
        );

        if (r > 0 && c > 0) {
          const a = baseV + (r - 1) * (cols + 1) + (c - 1);
          const b = a + cols + 1;
          if (isUpper) I.push(a, a + 1, b, a + 1, b + 1, b);
          else I.push(a, b, a + 1, a + 1, b, b + 1);
        }
      }
    }
  };

  buildArch(true);
  buildArch(false);

  // Compact dark lingual oral-cavity backdrop curtain recessed toward the pharynx so the 3D tongue
  // sits cleanly inside the dental horseshoe with full oral cavity clearance.
  const curtainStart = P.length / 3;
  const cCols = 20, cRows = 4;
  for (let r = 0; r <= cRows; r++) {
    const fr = r / cRows;
    const y = my + mix(0.0066, -0.0066, fr) * s;
    for (let c = 0; c <= cCols; c++) {
      const u = (c / cCols) * 2 - 1;
      const au = Math.abs(u);
      const x = mouthMidX + u * archW * 0.76 * (1 - 0.24 * (au ** 2.2));
      const z = (mz - 0.0215 * s) - archDepth * 0.44 * (au ** 1.6);
      P.push(x, y, z);
      N.push(0, 0, 1);
      C.push(0.012, 0.0035, 0.0045);
      if (r > 0 && c > 0) {
        const a = curtainStart + (r - 1) * (cCols + 1) + (c - 1);
        const b = a + cCols + 1;
        I.push(a, b, a + 1, a + 1, b, b + 1);
      }
    }
  }
  const curtainLowerStart = curtainStart + 2 * (cCols + 1);

  const nv = P.length / 3;
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(N, 3));
  g.setAttribute('color', new THREE.Float32BufferAttribute(C, 3));
  g.setIndex(I);
  const si = new Uint16Array(nv * 4), sw = new Float32Array(nv * 4);
  for (let i = 0; i < nv; i++) { si[i * 4] = BONE.Bip01_Head; sw[i * 4] = 1; }
  g.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(si, 4));
  g.setAttribute('skinWeight', new THREE.Float32BufferAttribute(sw, 4));

  const mat = new THREE.MeshPhysicalMaterial({
    vertexColors: true,
    roughness: 0.24,
    metalness: 0,
    ior: 1.46,
    clearcoat: 0.62,
    clearcoatRoughness: 0.16,
    envMapIntensity: 0.55,
    side: THREE.DoubleSide,
    name: 'teeth',
  });
  const mesh = skinned(g, mat, skeleton, 'teeth');
  mesh.castShadow = false;
  mesh.receiveShadow = true;
  mesh.frustumCulled = false;
  return {
    mesh,
    rest: new Float32Array(P),
    restNormals: new Float32Array(N),
    lowerStart: lowerVertexStart.idx,
    lowerEnd: curtainStart,
    curtainLowerStart,
  };
}

/**
 * Build a smooth closed 3D anatomical tongue seated inside the mandibular dental horseshoe with
 * dorsal median lingual sulcus, moist rose-pink mucosa shading, and longitudinal articulation
 * metadata (`vParam`: 0 = apex/tip .. 1 = posterior root). Skinned to `Bip01_Head`.
 */
export function buildTongue(landmarks, mouthMidX, mouthHalfW, s, skeleton) {
  const my = landmarks.mouthY;
  const mz = landmarks.nose[2] - 0.0162 * s;
  const archW = Math.min(0.0202 * s, mouthHalfW * 0.94);

  const rows = 14;
  const cols = 18;
  const zTip = mz - 0.0076 * s;
  const zRoot = mz - 0.0210 * s;

  const P = [];
  const C = [];
  const I = [];
  const vParamList = [];

  for (let r = 0; r <= rows; r++) {
    const v = r / rows; // 0 = apex/tip .. 1 = posterior root
    const z0 = mix(zTip, zRoot, v);
    const hw = archW * (0.18 + 0.45 * smoothstep(0.0, 0.38, v)) * (1 - 0.12 * v);
    // Seated inside the mandibular floor so gentle lip parting shows upper incisors against oral shadow
    const yMid = my - 0.0040 * s + 0.0020 * s * Math.sin(Math.PI * (v ** 0.78)) - 0.0011 * s * v;
    const ht = (0.0012 + 0.0017 * smoothstep(0.0, 0.45, v)) * s * (1 - 0.18 * v);

    for (let c = 0; c <= cols; c++) {
      const theta = ((c % cols) / cols) * Math.PI * 2;
      const u = Math.cos(theta); // -1..1 lateral
      const up = Math.sin(theta); // +1 dorsum, -1 ventral
      const sulcus = up > 0
        ? -0.00048 * s * up * gauss(u, 0.24) * smoothstep(0.08, 0.75, v)
        : 0;
      const x = mouthMidX + u * hw;
      const y = yMid + up * ht * (0.85 + 0.15 * (1 - u * u)) + sulcus;
      const z = z0 + (1 - Math.abs(u)) * 0.0005 * s * (1 - v);

      P.push(x, y, z);
      vParamList.push(v);

      // Moist warm rose-pink mucosa: slightly paler filiform center dorsum, smooth oral-cavity AO posteriorly & ventrally
      const tipWarm = 1 - smoothstep(0.0, 0.55, v);
      const dorsalLight = smoothstep(-0.35, 0.85, up);
      const filiform = Math.max(0, up) * gauss(u, 0.52) * smoothstep(0.10, 0.72, v) * (1 - 0.35 * v);
      const sulcusAO = up > 0 ? 1 - 0.26 * up * gauss(u, 0.22) * smoothstep(0.08, 0.75, v) : 1;
      const postFade = smoothstep(0.32, 0.98, v);
      const floorAO = mix(0.28, 1.0, dorsalLight);

      let colR = mix(0.42, 0.48, tipWarm) + 0.06 * filiform;
      let colG = mix(0.145, 0.18, tipWarm) + 0.055 * filiform;
      let colB = mix(0.16, 0.19, tipWarm) + 0.048 * filiform;
      const shade = floorAO * sulcusAO * 0.72;
      colR = mix(colR * shade, 0.025, postFade * 0.94);
      colG = mix(colG * shade, 0.008, postFade * 0.94);
      colB = mix(colB * shade, 0.010, postFade * 0.94);
      C.push(colR, colG, colB);

      if (r > 0 && c > 0) {
        const a = (r - 1) * (cols + 1) + (c - 1);
        const b = r * (cols + 1) + (c - 1);
        I.push(a, b, a + 1, a + 1, b, b + 1);
      }
    }
  }

  // Tiny apex cap closing the rounded tongue tip cleanly
  const apexIdx = P.length / 3;
  const apexY = my - 0.0040 * s;
  P.push(mouthMidX, apexY, zTip + 0.00075 * s);
  C.push(0.32, 0.11, 0.12);
  vParamList.push(0);
  for (let c = 0; c < cols; c++) {
    I.push(apexIdx, c, c + 1);
  }

  const nv = P.length / 3;
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3));
  g.setAttribute('color', new THREE.Float32BufferAttribute(C, 3));
  g.setIndex(I);
  g.computeVertexNormals();
  const si = new Uint16Array(nv * 4), sw = new Float32Array(nv * 4);
  for (let i = 0; i < nv; i++) { si[i * 4] = BONE.Bip01_Head; sw[i * 4] = 1; }
  g.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(si, 4));
  g.setAttribute('skinWeight', new THREE.Float32BufferAttribute(sw, 4));

  const mat = new THREE.MeshPhysicalMaterial({
    vertexColors: true,
    roughness: 0.34,
    metalness: 0,
    ior: 1.40,
    clearcoat: 0.48,
    clearcoatRoughness: 0.24,
    envMapIntensity: 0.45,
    name: 'tongue',
  });
  const mesh = skinned(g, mat, skeleton, 'tongue');
  mesh.castShadow = false;
  mesh.receiveShadow = true;
  mesh.frustumCulled = false;

  return {
    mesh,
    rest: new Float32Array(P),
    restNormals: new Float32Array(g.getAttribute('normal').array),
    vParam: new Float32Array(vParamList),
    mouthMidX,
    mouthY: my,
    mouthZ: mz,
  };
}

/**
 * Create a live rest-space FACS facial expression controller for a `human-body` character.
 *
 * @param {object} people - Loaded humans pack (`rig`, `faces`, `paint`)
 * @param {object} character - Character built by `buildHuman` / `createHuman`
 * @param {Float32Array} [baseSkinRest=character.rest.positions] - Sculpted rest skin buffer (32,520 * 3 floats, immutable reference)
 * @param {object} [options]
 * @param {object} [options.headMesh] - Taken head mesh (if `dance/page.js` replaced `character.meshes.head`)
 * @param {Int32Array} [options.headFrom] - Mapping from `headMesh` vertex index -> `baseSkinRest` vertex index
 * @param {boolean} [options.addTeeth=true] - Add upper/lower dental arches inside the oral cavity
 * @param {boolean} [options.addTongue=addTeeth] - Add articulated 3D tongue inside the oral cavity
 */
export function createFaceExpression(people, character, baseSkinRest = character.rest.positions, {
  headMesh = character.meshes.head,
  headFrom = null,
  addTeeth = true,
  addTongue = addTeeth,
} = {}) {
  const { rig, faces, paint } = people;
  const P0 = new Float32Array(baseSkinRest);
  const nv = P0.length / 3;
  const landmarks = character.host.landmarks;
  const apertures = character.eyeApertures;

  const mapMeshToRest = (mesh) => {
    const geo = mesh?.geometry;
    const attr = geo?.getAttribute('restPos') ?? geo?.getAttribute('position');
    if (!attr) return null;
    const lookup = new Map();
    for (let v = 0; v < nv; v++) {
      lookup.set(`${Math.fround(P0[v * 3])},${Math.fround(P0[v * 3 + 1])},${Math.fround(P0[v * 3 + 2])}`, v);
    }
    const arr = attr.array;
    const out = new Int32Array(attr.count);
    for (let i = 0; i < attr.count; i++) {
      out[i] = lookup.get(`${Math.fround(arr[i * 3])},${Math.fround(arr[i * 3 + 1])},${Math.fround(arr[i * 3 + 2])}`) ?? -1;
    }
    return out;
  };
  const resolvedHeadFrom = headFrom ?? mapMeshToRest(headMesh);
  const bodyMesh = character.meshes.body;
  const resolvedBodyFrom = bodyMesh ? mapMeshToRest(bodyMesh) : null;

  const eyeL = apertures.find((e) => e.side > 0);
  const eyeR = apertures.find((e) => e.side < 0);
  const eyeY = 0.5 * (eyeL.center[1] + eyeR.center[1]);
  const eyeZ = 0.5 * (eyeL.center[2] + eyeR.center[2]);
  const xMid = 0.5 * (eyeL.center[0] + eyeR.center[0]);
  const earY = 0.5 * (landmarks.earL[1] + landmarks.earR[1]);
  const earZ = 0.5 * (landmarks.earL[2] + landmarks.earR[2]);
  const chinY = landmarks.chinY, chinZ = landmarks.chinZ;
  const nose = landmarks.nose;
  const s = landmarks.H / 0.223;

  // Measure mouth bounds on sculpted rest positions
  let lipMinX = 9, lipMaxX = -9, mouthY = 0, lipPeakZ = -9;
  for (const v of rig.lips) {
    const lx = P0[v * 3], ly = P0[v * 3 + 1], lz = P0[v * 3 + 2];
    if (lx < lipMinX) lipMinX = lx;
    if (lx > lipMaxX) lipMaxX = lx;
    if (lz > lipPeakZ) lipPeakZ = lz;
    mouthY += ly;
  }
  mouthY /= Math.max(1, rig.lips.length);
  const mouthMidX = 0.5 * (lipMinX + lipMaxX);
  const mouthHalfW = Math.max(0.019 * s, 0.5 * (lipMaxX - lipMinX));
  const mouthZ = P0[rig.landmarks.mouth * 3 + 2];

  // TMJ condyle pivot (just anterior to ear tragus)
  const tmjY = earY + 0.004 * s;
  const tmjZ = earZ + 0.018 * s;

  // ---------------------------------------------------------------------------
  // 1. Geodesic surface partition across oral cavity & conjunctival eye sockets
  // ---------------------------------------------------------------------------
  const yCut = chinY - 0.065 * s;
  const adj = Array.from({ length: nv }, () => []);
  for (let t = 0; t < faces.length; t += 3) {
    const a = faces[t], b = faces[t + 1], c = faces[t + 2];
    if (paint[a * 3 + 2] > 0 || paint[b * 3 + 2] > 0 || paint[c * 3 + 2] > 0) continue;
    if (P0[a * 3 + 1] < yCut && P0[b * 3 + 1] < yCut && P0[c * 3 + 1] < yCut) continue;
    const ab = Math.hypot(P0[a * 3] - P0[b * 3], P0[a * 3 + 1] - P0[b * 3 + 1], P0[a * 3 + 2] - P0[b * 3 + 2]);
    const bc = Math.hypot(P0[b * 3] - P0[c * 3], P0[b * 3 + 1] - P0[c * 3 + 1], P0[b * 3 + 2] - P0[c * 3 + 2]);
    const ca = Math.hypot(P0[c * 3] - P0[a * 3], P0[c * 3 + 1] - P0[a * 3 + 1], P0[c * 3 + 2] - P0[a * 3 + 2]);
    adj[a].push(b, ab, c, ca);
    adj[b].push(a, ab, c, bc);
    adj[c].push(a, ca, b, bc);
  }

  const upMouthSeeds = [], loMouthSeeds = [];
  const upEyeLSeeds = [], loEyeLSeeds = [], upEyeRSeeds = [], loEyeRSeeds = [];
  for (let v = 0; v < nv; v++) {
    if (paint[v * 3 + 2] > 0 || P0[v * 3 + 1] < yCut) continue;
    const x = P0[v * 3], y = P0[v * 3 + 1], z = P0[v * 3 + 2];
    if (Math.abs(x - mouthMidX) < mouthHalfW * 0.98 && z > mouthZ - 0.014 * s) {
      const dy = y - mouthY;
      if (dy > 0.011 * s && dy < 0.017 * s) upMouthSeeds.push(v);
      else if (dy < -0.011 * s && dy > -0.017 * s) loMouthSeeds.push(v);
    }
    for (const [ap, upS, loS] of [[eyeL, upEyeLSeeds, loEyeLSeeds], [eyeR, upEyeRSeeds, loEyeRSeeds]]) {
      if (Math.abs(x - ap.center[0]) < 0.0085 * s && z > ap.frontZ - 0.006 * s) {
        const dy = y - ap.center[1];
        if (dy > 0.008 * s && dy < 0.0135 * s) upS.push(v);
        else if (dy < -0.009 * s && dy > -0.0145 * s) loS.push(v);
      }
    }
  }

  const dMouthUp = runBoundedDijkstra(adj, upMouthSeeds, 0.095 * s);
  const dMouthLo = runBoundedDijkstra(adj, loMouthSeeds, 0.095 * s);
  const dEyeLUp = runBoundedDijkstra(adj, upEyeLSeeds, 0.055 * s);
  const dEyeLLo = runBoundedDijkstra(adj, loEyeLSeeds, 0.055 * s);
  const dEyeRUp = runBoundedDijkstra(adj, upEyeRSeeds, 0.055 * s);
  const dEyeRLo = runBoundedDijkstra(adj, loEyeRLoSeedsFix(loEyeRSeeds), 0.055 * s);
  function loEyeRLoSeedsFix(arr) { return arr; }

  // Active facial vertex list (only ~3,600 vertices above neck rim & forward of back skull)
  const activeVerts = [];
  const mouthSplit = new Float32Array(nv); // +1 upper lip/maxilla .. -1 lower lip/mandible
  const lidSplitL = new Float32Array(nv);  // +1 upper lid .. -1 lower lid
  const lidSplitR = new Float32Array(nv);
  const jawWeight = new Float32Array(nv);
  const innerOralDepth = new Float32Array(nv); // > 0 strictly on interior `mouth_sock` vertices occluded behind front skin

  // Exact point-in-triangle +Z ray occlusion over the perioral box: an outer skin vertex (even on a
  // steep 45-deg chin slope) has zOuterExact(x, y) === z (behind = 0), whereas every interior
  // `mouth_sock` vertex is occluded by the outer lip/cheek/chin triangles in front of it!
  const mouthBoxX = mouthHalfW + 0.018 * s, mouthBoxY = 0.030 * s;
  const perioralTris = [];
  for (let t = 0; t < faces.length; t += 3) {
    const a = faces[t], b = faces[t + 1], c = faces[t + 2];
    if (paint[a * 3 + 2] > 0 || paint[b * 3 + 2] > 0 || paint[c * 3 + 2] > 0) continue;
    const ax = P0[a * 3], ay = P0[a * 3 + 1], az = P0[a * 3 + 2];
    const bx = P0[b * 3], by = P0[b * 3 + 1], bz = P0[b * 3 + 2];
    const cx = P0[c * 3], cy = P0[c * 3 + 1], cz = P0[c * 3 + 2];
    if (az < earZ + 0.030 * s && bz < earZ + 0.030 * s && cz < earZ + 0.030 * s) continue;
    const xLo = Math.min(ax, bx, cx), xHi = Math.max(ax, bx, cx);
    const yLo = Math.min(ay, by, cy), yHi = Math.max(ay, by, cy);
    if (xHi < mouthMidX - mouthBoxX || xLo > mouthMidX + mouthBoxX) continue;
    if (yHi < mouthY - mouthBoxY || yLo > mouthY + mouthBoxY) continue;
    perioralTris.push([ax, ay, az, bx, by, bz, cx, cy, cz, xLo - 1e-5, xHi + 1e-5, yLo - 1e-5, yHi + 1e-5]);
  }

  for (let v = 0; v < nv; v++) {
    if (paint[v * 3 + 2] > 0) continue; // eyeballs turn via eye bones
    const x = P0[v * 3], y = P0[v * 3 + 1], z = P0[v * 3 + 2];
    if (y < chinY - 0.048 * s || y > landmarks.top - 0.018 * s || z < earZ - 0.012 * s) continue;
    activeVerts.push(v);

    // Exact +Z occlusion check at (x, y): outer skin has behind === 0; inner `mouth_sock` has behind > 2.2 mm
    const amx0 = Math.abs(x - mouthMidX), amy0 = Math.abs(y - mouthY);
    if (amx0 < mouthHalfW + 0.014 * s && amy0 < 0.026 * s && z > earZ + 0.020 * s) {
      const zOuter = maxTriZAtXY(perioralTris, x, y);
      const behind = zOuter - z;
      if (behind > 0.0022 * s && Math.min(dMouthUp[v], dMouthLo[v]) > 0.0138 * s) {
        innerOralDepth[v] = behind;
      }
    }

    // Mouth upper/lower split: geodesic inside the lip fold pocket, smoothly blending to Euclidean outside
    // so chin & cheek skin below the mouth corners have zero C1 slope kinks!
    const mu = dMouthUp[v], ml = dMouthLo[v];
    const euclidSp = clamp((y - mouthY) / (0.0055 * s), -1, 1);
    const inLipPocket = (innerOralDepth[v] > 0 ? 1 : (1 - smoothstep(0.0085 * s, 0.0145 * s, amy0)))
      * (1 - smoothstep(mouthHalfW * 0.96, mouthHalfW * 1.22, amx0));
    let geoSp = euclidSp;
    if (mu < 0.09 * s || ml < 0.09 * s) {
      geoSp = clamp((ml - mu) / (0.0038 * s), -1, 1);
    }
    const mSp = mix(euclidSp, geoSp, inLipPocket);
    mouthSplit[v] = mSp;

    // Mandible / TMJ weight: 1 on lower lip, lower oral mucosa & chin; 0 on upper lip, nose & skull
    const nearMouth = smoothstep(0.088 * s, 0.032 * s, Math.min(mu, ml));
    const geoLower = 0.5 * (1 - mSp);
    const euclidLower = (1 - smoothstep(mouthY - 0.006 * s, eyeY - 0.018 * s, y));
    const lowerMix = mix(euclidLower, geoLower, nearMouth);
    const neckFade = smoothstep(chinY - 0.044 * s, chinY - 0.004 * s, y);
    const ramusFade = smoothstep(earZ + 0.002 * s, earZ + 0.040 * s, z)
      * (1 - 0.55 * smoothstep(0.056 * s, 0.078 * s, Math.abs(x - xMid)));
    jawWeight[v] = clamp(lowerMix * neckFade * ramusFade, 0, 1);

    // Left & right eyelid upper/lower split
    if (dEyeLUp[v] < 0.05 * s || dEyeLLo[v] < 0.05 * s) {
      lidSplitL[v] = clamp((dEyeLLo[v] - dEyeLUp[v]) / (0.0028 * s), -1, 1);
    } else {
      lidSplitL[v] = y >= eyeL.center[1] ? 1 : -1;
    }
    if (dEyeRUp[v] < 0.05 * s || dEyeRLo[v] < 0.05 * s) {
      lidSplitR[v] = clamp((dEyeRLo[v] - dEyeRUp[v]) / (0.0028 * s), -1, 1);
    } else {
      lidSplitR[v] = y >= eyeR.center[1] ? 1 : -1;
    }
  }

  // ---------------------------------------------------------------------------
  // 2. Shade inner oral cavity (mouth_sock) & prepare dynamic head crease/blush buffers
  // ---------------------------------------------------------------------------
  const headGeo = headMesh?.geometry ?? null;
  const headColAttr = headGeo?.getAttribute('color') ?? null;
  const headSkinAttr = headGeo?.getAttribute('skinParam') ?? null;
  const headCreaseAttr = headGeo?.getAttribute('creaseCoord') ?? null;
  const sourceMap = resolvedHeadFrom ?? null;

  let baseHeadCol = null;
  let baseCrease = null;
  const headExpressiveIdx = []; // [headVertIdx, bodyVertIdx, nlWeightL, nlWeightR, malarFlush]

  if (headGeo && headColAttr) {
    const hCount = headColAttr.count;
    for (let hi = 0; hi < hCount; hi++) {
      const bv = sourceMap ? sourceMap[hi] : -1;
      if (bv < 0) continue;
      const behindSkin = innerOralDepth[bv];
      if (behindSkin <= 0) continue;
      const dMin = Math.min(dMouthUp[bv], dMouthLo[bv]);

      const inwardMask = smoothstep(0.0028 * s, 0.0060 * s, behindSkin);
      const wetMargin = smoothstep(0.0142 * s, 0.0185 * s, dMin)
        * (1 - smoothstep(0.021 * s, 0.029 * s, dMin)) * inwardMask;
      const deepCavity = smoothstep(0.0185 * s, 0.0280 * s, dMin)
        * smoothstep(0.0042 * s, 0.0090 * s, behindSkin);
      let r = headColAttr.getX(hi), g = headColAttr.getY(hi), b = headColAttr.getZ(hi);
      if (wetMargin > 0.005) {
        r = mix(r, 0.24, wetMargin * 0.68);
        g = mix(g, 0.070, wetMargin * 0.68);
        b = mix(b, 0.076, wetMargin * 0.68);
        if (headSkinAttr) {
          headSkinAttr.setX(hi, mix(headSkinAttr.getX(hi), 0.20, wetMargin));
          headSkinAttr.setZ(hi, Math.max(headSkinAttr.getZ(hi), 0.40 * wetMargin));
        }
      }
      if (deepCavity > 0.005) {
        r = mix(r, 0.012, deepCavity * 0.985);
        g = mix(g, 0.003, deepCavity * 0.985);
        b = mix(b, 0.005, deepCavity * 0.985);
        if (headSkinAttr) {
          headSkinAttr.setX(hi, mix(headSkinAttr.getX(hi), 0.88, deepCavity));
          headSkinAttr.setZ(hi, headSkinAttr.getZ(hi) * (1 - 0.94 * deepCavity));
        }
      }
      headColAttr.setXYZ(hi, r, g, b);
    }
    headColAttr.needsUpdate = true;
    if (headSkinAttr) headSkinAttr.needsUpdate = true;

    baseHeadCol = new Float32Array(headColAttr.array);
    if (headCreaseAttr) baseCrease = new Float32Array(headCreaseAttr.array);

    if (sourceMap) {
      for (let hi = 0; hi < hCount; hi++) {
        const bv = sourceMap[hi];
        const x = P0[bv * 3], y = P0[bv * 3 + 1], z = P0[bv * 3 + 2];
        if (y < chinY - 0.02 * s || y > eyeY + 0.03 * s || z < earZ + 0.02 * s) continue;
        const side = x >= xMid ? 1 : -1;
        const nl = signedLineDist2D(
          x, y,
          xMid + side * 0.0168 * s, nose[1] - 0.0030 * s,
          mouthMidX + side * (mouthHalfW + 0.0058 * s), mouthY - 0.0045 * s,
          side,
        );
        const nlSpan = Math.sin(Math.PI * clamp(nl.t * 0.92 + 0.04, 0, 1)) ** 0.65
          * smoothstep(mouthZ - 0.026 * s, mouthZ - 0.006 * s, z);
        const nlCreaseAO = gauss(nl.signed + 0.0004 * s, 0.0022 * s) * nlSpan;
        const dimpleD = Math.hypot(
          (Math.abs(x - mouthMidX) - (mouthHalfW + 0.0045 * s)) / (0.0038 * s),
          (y - (mouthY + 0.001 * s)) / (0.0048 * s),
        );
        const dimpleAO = Math.exp(-0.5 * dimpleD * dimpleD) * smoothstep(mouthZ - 0.024 * s, mouthZ - 0.006 * s, z);
        const crowD = Math.hypot(
          (Math.abs(x - xMid) - 0.046 * s) / (0.0065 * s),
          (y - (eyeY - 0.002 * s)) / (0.0055 * s),
        );
        const crowAO = Math.exp(-0.5 * crowD * crowD) * smoothstep(eyeZ - 0.014 * s, eyeZ - 0.002 * s, z) * 0.45;
        const totalCrease = clamp(nlCreaseAO * 0.85 + dimpleAO * 0.70 + crowAO, 0, 1);

        const blushY = eyeY - 0.023 * s;
        const malarFlush = gauss(Math.abs(x - xMid) - 0.039 * s, 0.015 * s)
          * gauss(y - blushY, 0.012 * s)
          * smoothstep(eyeZ - 0.022 * s, eyeZ + 0.002 * s, z);

        const hasCreaseAttr = baseCrease && (baseCrease[hi * 4 + 1] > 0.005 || baseCrease[hi * 4 + 3] > 0.005);
        if (totalCrease > 0.01 || malarFlush > 0.02 || hasCreaseAttr) {
          headExpressiveIdx.push([
            hi,
            side > 0 ? totalCrease : 0,
            side < 0 ? totalCrease : 0,
            malarFlush,
          ]);
        }
      }
    }
  }

  // ---------------------------------------------------------------------------
  // 3. Dental arches, 3D tongue + secondary head SkinnedMeshes (brows, lashes, lid shadow, meniscus)
  // ---------------------------------------------------------------------------
  const teeth = addTeeth
    ? buildDentalArches(landmarks, mouthMidX, mouthHalfW, s, character.human.skeleton)
    : null;
  if (teeth) {
    character.meshes.teeth = teeth.mesh;
    character.rig.add(teeth.mesh);
  }
  const tongue = addTongue
    ? buildTongue(landmarks, mouthMidX, mouthHalfW, s, character.human.skeleton)
    : null;
  if (tongue) {
    character.meshes.tongue = tongue.mesh;
    character.rig.add(tongue.mesh);
  }

  // Decompose 3D eyebrow ribbons into exact follicle roots via index buffer
  const browMesh = character.meshes.brows;
  const browData = (() => {
    if (!browMesh) return null;
    const pos = browMesh.geometry.getAttribute('position');
    const rest = new Float32Array(pos.array);
    const nPairs = pos.count >> 1;
    const parentPair = new Int32Array(nPairs).fill(-1);
    const idx = browMesh.geometry.index.array;
    for (let t = 0; t < idx.length; t += 6) parentPair[idx[t + 2] >> 1] = idx[t] >> 1;
    const rootOf = new Int32Array(nPairs);
    for (let p = 0; p < nPairs; p++) {
      let r = p, guard = 0;
      while (parentPair[r] >= 0 && guard++ < 16) r = parentPair[r];
      rootOf[p] = r;
    }
    return { pos, rest, nPairs, rootOf };
  })();

  // Decompose 3D eyelash ribbons into tightline band (37 pairs), upper lashes (5 pairs), lower lashes (4 pairs)
  const lashMesh = character.meshes.lashes;
  const lashData = (() => {
    if (!lashMesh) return null;
    const pos = lashMesh.geometry.getAttribute('position');
    const rest = new Float32Array(pos.array);
    const nPairs = pos.count >> 1;
    const parentPair = new Int32Array(nPairs).fill(-1);
    const childCount = new Uint8Array(nPairs);
    const idx = lashMesh.geometry.index.array;
    for (let t = 0; t < idx.length; t += 6) {
      const p0 = idx[t] >> 1, p1 = idx[t + 2] >> 1;
      parentPair[p1] = p0;
      childCount[p0] = 1;
    }
    // Measure strip length from each root pair
    const rootOf = new Int32Array(nPairs);
    const stripLen = new Uint8Array(nPairs);
    for (let p = 0; p < nPairs; p++) {
      let r = p, guard = 0;
      while (parentPair[r] >= 0 && guard++ < 64) r = parentPair[r];
      rootOf[p] = r;
    }
    const counts = new Uint8Array(nPairs);
    for (let p = 0; p < nPairs; p++) counts[rootOf[p]]++;
    for (let p = 0; p < nPairs; p++) stripLen[p] = counts[rootOf[p]];
    return { pos, rest, nPairs, rootOf, stripLen };
  })();

  const shadowMesh = character.meshes.eyeLidShadow;
  const shadowRest = shadowMesh ? new Float32Array(shadowMesh.geometry.getAttribute('position').array) : null;
  const meniscusMesh = character.meshes.eyeMeniscus;
  const meniscusRest = meniscusMesh ? new Float32Array(meniscusMesh.geometry.getAttribute('position').array) : null;

  // Precompute optical centers for eye overlays (identical to buildRealisticEyes)
  const eyeOptCenter = new Map();
  for (const ap of apertures) {
    eyeOptCenter.set(ap.side, [
      mix(ap.sphereCenter[0], ap.apertureMid[0], 0.52),
      ap.apertureMid[1] + 0.00055 * (ap.radius / 0.0144),
      ap.sphereCenter[2],
    ]);
  }

  // ---------------------------------------------------------------------------
  // 4. Spatial Evaluation Helpers (shared across skin, brows, lashes & overlays)
  // ---------------------------------------------------------------------------
  function evalBrowDelta(x, y, z, st, out) {
    out[0] = 0; out[1] = 0; out[2] = 0;
    if (y < eyeY + 0.004 * s || y > landmarks.top - 0.020 * s || z < eyeZ - 0.025 * s) return out;
    const side = x >= xMid ? 1 : -1;
    const ap = side > 0 ? eyeL : eyeR;
    const inner = side > 0 ? st.innerBrowL : st.innerBrowR;
    const outer = side > 0 ? st.outerBrowL : st.outerBrowR;
    const lower = side > 0 ? st.browLowerL : st.browLowerR;
    if (Math.abs(inner) + Math.abs(outer) + Math.abs(lower) < 1e-4) return out;

    const uB = ((x - ap.center[0]) * side + 0.0155 * s) / (0.046 * s);
    if (uB < -0.22 || uB > 1.30) return out;

    const frontW = smoothstep(eyeZ - 0.022 * s, eyeZ - 0.002 * s, z);
    const hairlineFade = 1 - smoothstep(eyeY + 0.046 * s, landmarks.top - 0.026 * s, y);
    const lidClearFade = smoothstep(ap.center[1] + 0.0055 * s, ap.center[1] + 0.0135 * s, y);
    const envY = frontW * hairlineFade * lidClearFade;
    if (envY <= 1e-4) return out;

    const wInner = gauss(uB - 0.14, 0.27) * envY;
    const wOuter = smoothstep(0.12, 0.56, uB) * (1 - 0.30 * smoothstep(0.88, 1.24, uB)) * envY;
    const wLower = gauss(uB - 0.25, 0.33) * envY;

    out[0] = side * (0.00095 * outer * wOuter - 0.00310 * lower * wLower) * s;
    out[1] = (0.00520 * inner * wInner + 0.00540 * outer * wOuter - 0.00390 * lower * wLower) * s;
    out[2] = (0.00055 * inner * wInner + 0.00045 * outer * wOuter + 0.00175 * lower * wLower) * s;
    return out;
  }

  function evalEyelidMargin(ap, uRaw, st) {
    const u = clamp(uRaw, 0, 1);
    const isL = ap.side > 0;
    const cheek = isL ? st.cheekRaiseL : st.cheekRaiseR;
    const tight = isL ? st.lidTightenL : st.lidTightenR;
    const blink = isL ? st.blinkL : st.blinkR;
    const wide = isL ? st.lidOpenL : st.lidOpenR;
    const browArch = isL ? (0.35 * st.innerBrowL + 0.65 * st.outerBrowL - 0.45 * st.browLowerL)
      : (0.35 * st.innerBrowR + 0.65 * st.outerBrowR - 0.45 * st.browLowerR);

    const upPt = sampleCurve(ap.upper, u);
    const loPt = sampleCurve(ap.lower, u);
    const span = Math.sin(Math.PI * u) ** 0.54;
    const crescent = span * (0.65 + 0.48 * smoothstep(0.14, 0.78, u));
    const R = ap.radius;

    // Physiological lid-gaze tracking: upper & lower lids follow vertical eye pitch
    // (0.76 gain on upper lid so shy downward glances drape upper lids & lashes demurely)
    const pitch = clamp(st.gazePitch, -0.26, 0.24);
    const dyGazeUp = pitch * R * 0.76 * span;
    const dyGazeLo = pitch * R * 0.46 * span;

    // Duchenne smile lower-lid crescent + outer upper-lid warmth + wide/brow coupling
    const dyOpenUp = (0.00185 * wide + 0.00085 * browArch) * s * span
      - (0.00060 * cheek + 0.00078 * tight) * s * span * smoothstep(0.24, 0.90, u);
    const dyOpenLo = (0.00185 * cheek + 0.00140 * tight) * s * crescent;

    const yUpOpen = upPt[1] + dyGazeUp + dyOpenUp;
    const yLoOpen = Math.min(yUpOpen - 0.00045 * s, loPt[1] + dyGazeLo + dyOpenLo);
    const remGap = Math.max(0, yUpOpen - yLoOpen);
    const yMeet = yLoOpen + 0.14 * remGap;

    const yUp = mix(yUpOpen, yMeet, blink);
    const yLo = mix(yLoOpen, yMeet, blink);
    return {
      upPt,
      loPt,
      dyUp: yUp - upPt[1],
      dyLo: yLo - loPt[1],
      closureAngle: remGap > 1e-5 ? ((yUpOpen - yUp) / R) : 0,
      blink,
    };
  }

  const _bOut = [0, 0, 0];
  let internalScratch = null;
  let lastWeights = null;
  let lastOut = null;

  /**
   * Apply expression weights to `outPositions` (length = `baseSkinRest.length`) and update
   * secondary facial meshes (`teeth`, `brows`, `lashes`, `eyeLidShadow`, `eyeMeniscus`) + dynamic shading.
   */
  function apply(rawWeights = {}, outPositions = null) {
    lastWeights = rawWeights;
    lastOut = outPositions;
    const hasBeardMeshes = (character.hairMeshes ?? []).some((m) => m.userData?.isBeard);
    const targetPositions = outPositions ?? ((hasBeardMeshes || character.adornmentMeshes?.length)
      ? (internalScratch ??= new Float32Array(P0.length))
      : null);
    const smileL = clamp(rawWeights.smileL ?? rawWeights.smile ?? 0, 0, 1.15);
    const smileR = clamp(rawWeights.smileR ?? rawWeights.smile ?? 0, 0, 1.15);
    // Genuine Duchenne smile automatically recruits orbicularis oculi cheek raise unless explicitly suppressed
    const autoCheekL = smileL * 0.56;
    const autoCheekR = smileR * 0.56;
    const st = {
      smileL,
      smileR,
      cheekRaiseL: clamp(rawWeights.cheekRaiseL ?? rawWeights.cheekRaise ?? autoCheekL, 0, 1.1),
      cheekRaiseR: clamp(rawWeights.cheekRaiseR ?? rawWeights.cheekRaise ?? autoCheekR, 0, 1.1),
      lidTightenL: clamp(rawWeights.lidTightenL ?? rawWeights.lidTighten ?? 0, 0, 1),
      lidTightenR: clamp(rawWeights.lidTightenR ?? rawWeights.lidTighten ?? 0, 0, 1),
      blinkL: clamp(rawWeights.blinkL ?? rawWeights.blink ?? 0, 0, 1),
      blinkR: clamp(rawWeights.blinkR ?? rawWeights.blink ?? 0, 0, 1),
      lidOpenL: clamp(rawWeights.lidOpenL ?? rawWeights.lidOpen ?? 0, -0.4, 1),
      lidOpenR: clamp(rawWeights.lidOpenR ?? rawWeights.lidOpen ?? 0, -0.4, 1),
      jawOpen: clamp(rawWeights.jawOpen ?? 0, 0, 1),
      jawSide: clamp(rawWeights.jawSide ?? 0, -1, 1),
      jawForward: clamp(rawWeights.jawForward ?? 0, 0, 1),
      lipPart: clamp(rawWeights.lipPart ?? 0, 0, 1),
      upperLipRaiseL: clamp(rawWeights.upperLipRaiseL ?? rawWeights.upperLipRaise ?? 0, 0, 1),
      upperLipRaiseR: clamp(rawWeights.upperLipRaiseR ?? rawWeights.upperLipRaise ?? 0, 0, 1),
      lowerLipDepressL: clamp(rawWeights.lowerLipDepressL ?? rawWeights.lowerLipDepress ?? 0, 0, 1),
      lowerLipDepressR: clamp(rawWeights.lowerLipDepressR ?? rawWeights.lowerLipDepress ?? 0, 0, 1),
      lipPucker: clamp(rawWeights.lipPucker ?? 0, 0, 1),
      lipFunnel: clamp(rawWeights.lipFunnel ?? 0, 0, 1),
      lipStretchL: clamp(rawWeights.lipStretchL ?? rawWeights.lipStretch ?? 0, 0, 1),
      lipStretchR: clamp(rawWeights.lipStretchR ?? rawWeights.lipStretch ?? 0, 0, 1),
      lipPress: clamp(rawWeights.lipPress ?? 0, 0, 1),
      lowerLipTuck: clamp(rawWeights.lowerLipTuck ?? 0, 0, 1),
      tongueUp: clamp(rawWeights.tongueUp ?? 0, 0, 1),
      tongueOut: clamp(rawWeights.tongueOut ?? 0, 0, 1),
      tongueBack: clamp(rawWeights.tongueBack ?? 0, 0, 1),
      dimplerL: clamp(rawWeights.dimplerL ?? rawWeights.dimpler ?? 0, 0, 1),
      dimplerR: clamp(rawWeights.dimplerR ?? rawWeights.dimpler ?? 0, 0, 1),
      chinRaise: clamp(rawWeights.chinRaise ?? 0, 0, 1),
      noseWrinkle: clamp(rawWeights.noseWrinkle ?? 0, 0, 1),
      nostrilFlare: clamp(rawWeights.nostrilFlare ?? 0, 0, 1),
      blush: clamp(rawWeights.blush ?? 0, 0, 1),
      innerBrowL: clamp(rawWeights.innerBrowL ?? rawWeights.innerBrow ?? 0, -0.5, 1.1),
      innerBrowR: clamp(rawWeights.innerBrowR ?? rawWeights.innerBrow ?? 0, -0.5, 1.1),
      outerBrowL: clamp(rawWeights.outerBrowL ?? rawWeights.outerBrow ?? 0, -0.5, 1.1),
      outerBrowR: clamp(rawWeights.outerBrowR ?? rawWeights.outerBrow ?? 0, -0.5, 1.1),
      browLowerL: clamp(rawWeights.browLowerL ?? rawWeights.browLower ?? 0, 0, 1.1),
      browLowerR: clamp(rawWeights.browLowerR ?? rawWeights.browLower ?? 0, 0, 1.1),
      gazePitch: clamp(rawWeights.gazePitch ?? 0, -0.28, 0.28),
    };

    const thetaJaw = st.jawOpen * 0.24; // 1.0 -> ~13.8 deg full open; 0.22 -> ~3.0 deg joyful parted smile/laugh
    const cosJaw = Math.cos(thetaJaw), sinJaw = Math.sin(thetaJaw);
    const effLipPart = st.lipPart * (1 - 0.94 * st.lipPress);
    const jawDropAtMouth = (mouthY - tmjY) * (1 - cosJaw) + (mouthZ - tmjZ) * sinJaw;
    const meanSmile = 0.5 * (st.smileL + st.smileR);

    if (targetPositions) {
      if (targetPositions !== P0) targetPositions.set(P0);

      for (let idx = 0; idx < activeVerts.length; idx++) {
        const v = activeVerts[idx];
        const x0 = P0[v * 3], y0 = P0[v * 3 + 1], z0 = P0[v * 3 + 2];
        let dx = 0, dy = 0, dz = 0;

        const side = x0 >= xMid ? 1 : -1;
        const mSp = mouthSplit[v]; // +1 upper, -1 lower
        const wUpLip = 0.5 * (1 + mSp);
        const wLoLip = 0.5 * (1 - mSp);

        // 1. TMJ Mandible rotation & anterior translation (jawOpen + jawSide + jawForward)
        const wJ = jawWeight[v];
        if (wJ > 1e-4 && (thetaJaw > 1e-5 || Math.abs(st.jawSide) > 1e-5 || st.jawForward > 1e-5)) {
          const ry = y0 - tmjY, rz = z0 - tmjZ;
          const rotDy = (ry * cosJaw - rz * sinJaw) - ry;
          const rotDz = (ry * sinJaw + rz * cosJaw) - rz;
          dx += st.jawSide * 0.0042 * s * wJ;
          dy += rotDy * wJ;
          dz += (rotDz + st.jawForward * 0.0016 * s) * wJ;
        }

        // 2. Perioral, Lip Corner Puller (Smile), Nasolabial Fold, Cheek Apple & Lip Articulation
        const mx = x0 - mouthMidX, amx = Math.abs(mx);
        const mSide = mx >= 0 ? 1 : -1;
        const smileSide = mSide > 0 ? st.smileL : st.smileR;
        const cheekSide = mSide > 0 ? st.cheekRaiseL : st.cheekRaiseR;
        const stretchSide = mSide > 0 ? st.lipStretchL : st.lipStretchR;
        const dimpSide = mSide > 0 ? st.dimplerL : st.dimplerR;
        const upRaiseSide = mSide > 0 ? st.upperLipRaiseL : st.upperLipRaiseR;
        const loDepSide = mSide > 0 ? st.lowerLipDepressL : st.lowerLipDepressR;

        if (y0 > chinY - 0.012 * s && y0 < eyeY - 0.004 * s && z0 > earZ + 0.018 * s) {
          // Uniform front-face mask from mid-cheek forward so inner `mouth_sock` pocket moves backward
          // at least as far as outer cheek/chin skin (preventing inner mouth wall from ever poking through!)
          const frontMouth = smoothstep(earZ + 0.022 * s, mouthZ - 0.036 * s, z0);
          const cavityTuck = innerOralDepth[v] > 0 ? smoothstep(0.0028 * s, 0.0070 * s, innerOralDepth[v]) : 0;

          // A. Zygomaticus Major (AU12): graceful parabolic smile arc + corner wrap & dimpled cheek apple
          if (smileSide > 1e-4 || meanSmile > 1e-4) {
            const dComm = Math.hypot(
              (amx - mouthHalfW * 0.98) / (0.0175 * s),
              (y0 - (mouthY - 0.001 * s)) / (0.0150 * s),
            );
            const wComm = Math.exp(-0.5 * dComm * dComm) * frontMouth;
            const latBias = smoothstep(0.002 * s, mouthHalfW * 0.88, amx);

            // Continuous parabolic smile curve so upper lip arches smoothly instead of squaring off laterally
            const lipEnv = gauss(y0 - mouthY, 0.0135 * s) * (1 - smoothstep(mouthHalfW * 1.0, mouthHalfW * 1.48, amx)) * frontMouth;
            const uSmileCurve = Math.min(1.3, (amx / mouthHalfW) ** 1.32);
            const effSmile = mix(meanSmile, smileSide, latBias);

            dx += mSide * 0.0056 * s * smileSide * wComm * (1 - 0.35 * st.lipPucker) * (1 - 0.35 * cavityTuck);
            dy += (0.0074 * smileSide * wComm * (0.55 + 0.45 * wLoLip)
              + 0.0022 * effSmile * lipEnv * (0.38 * wUpLip + 0.82 * uSmileCurve)) * s;
            dz += (-0.0068 * smileSide * wComm * smoothstep(mouthHalfW * 0.32, mouthHalfW * 1.12, amx) * (1 + 0.28 * cavityTuck)
              - 0.00080 * effSmile * lipEnv * (1 - latBias)) * s;

            // Nasolabial crease indentation + malar/cheek apple cushion lift above the fold
            const nl = signedLineDist2D(
              x0, y0,
              xMid + mSide * 0.0168 * s, nose[1] - 0.0030 * s,
              mouthMidX + mSide * (mouthHalfW + 0.0058 * s), mouthY - 0.0045 * s,
              mSide,
            );
            const nlSpan = Math.sin(Math.PI * clamp(nl.t * 0.92 + 0.04, 0, 1)) ** 0.65 * frontMouth;
            const wCrease = gauss(nl.signed + 0.0004 * s, 0.0024 * s) * nlSpan;
            const wApple = gauss(nl.signed - 0.0105 * s, 0.0095 * s)
              * smoothstep(-0.001 * s, 0.004 * s, nl.signed) * nlSpan;

            dx += mSide * 0.00145 * s * smileSide * wApple;
            dy += (0.00385 * wApple - 0.00045 * wCrease) * s * smileSide;
            dz += (0.00275 * wApple - 0.00135 * wCrease) * s * smileSide;
          }

          // B. Malar & Infraorbital Cheek Raise (AU6)
          if (cheekSide > 1e-4) {
            const wMalar = gauss(Math.abs(x0 - xMid) - 0.036 * s, 0.018 * s)
              * gauss(y0 - (eyeY - 0.021 * s), 0.0145 * s)
              * smoothstep(eyeZ - 0.028 * s, eyeZ - 0.003 * s, z0);
            dx -= mSide * 0.00095 * s * cheekSide * wMalar;
            dy += 0.00380 * s * cheekSide * wMalar;
            dz += 0.00225 * s * cheekSide * wMalar;
          }

          // C. Lips Part (AU25), Upper Lip Raiser (AU10), Lower Lip Depressor (AU16), Pucker (AU18),
          //    Lip Funneler (AU22), Lip Stretcher (AU20), Bilabial Press (AU23/24), Lower-Lip Tuck, Dimpler (AU14), Chin Raiser (AU17)
          const lipSpan = Math.max(0, 1 - (amx / (mouthHalfW * 1.02)) ** 2);
          const nearVermilion = gauss(y0 - mouthY, 0.0115 * s) * smoothstep(mouthZ - 0.012 * s, mouthZ - 0.001 * s, z0);

          if (effLipPart > 1e-4 && lipSpan > 0 && nearVermilion > 1e-3) {
            const partBell = (lipSpan ** 0.72) * nearVermilion;
            dy += (0.00215 * wUpLip - 0.00245 * wLoLip) * s * effLipPart * partBell;
            dz += (0.00055 * wUpLip + 0.00065 * wLoLip) * s * effLipPart * partBell;
          }

          if (upRaiseSide > 1e-4 && wUpLip > 0.05) {
            const wLev = gauss(amx - 0.0085 * s, 0.0075 * s) * gauss(y0 - (mouthY + 0.0065 * s), 0.0075 * s) * frontMouth * wUpLip;
            dy += 0.00385 * s * upRaiseSide * wLev;
            dz += 0.00055 * s * upRaiseSide * wLev;
          }

          if (loDepSide > 1e-4 && wLoLip > 0.05) {
            const wDep = gauss(amx - 0.0080 * s, 0.0085 * s) * gauss(y0 - (mouthY - 0.0065 * s), 0.0075 * s) * frontMouth * wLoLip;
            dy -= 0.00365 * s * loDepSide * wDep;
            dz += 0.00085 * s * loDepSide * wDep;
          }

          if (stretchSide > 1e-4) {
            const dComm = Math.hypot(
              (amx - mouthHalfW * 0.98) / (0.0175 * s),
              (y0 - (mouthY - 0.0005 * s)) / (0.0150 * s),
            );
            const wComm = Math.exp(-0.5 * dComm * dComm) * frontMouth;
            dx += mSide * 0.0046 * s * stretchSide * wComm * (1 - 0.35 * st.lipPucker) * (1 - 0.35 * cavityTuck);
            dy += 0.00045 * s * stretchSide * wComm;
            dz -= 0.0038 * s * stretchSide * wComm * smoothstep(mouthHalfW * 0.32, mouthHalfW * 1.12, amx) * (1 + 0.28 * cavityTuck);
          }

          if (st.lipPucker > 1e-4) {
            const wPuckCorner = gauss(amx - mouthHalfW * 0.88, 0.0095 * s) * gauss(y0 - mouthY, 0.011 * s) * frontMouth;
            const wPuckCenter = (lipSpan ** 0.65) * nearVermilion;
            dx -= mSide * 0.0044 * s * st.lipPucker * wPuckCorner;
            dz += 0.0046 * s * st.lipPucker * wPuckCenter;
            dy += (0.00085 * wUpLip - 0.00085 * wLoLip) * s * st.lipPucker * wPuckCenter;
          }

          if (st.lipFunnel > 1e-4) {
            const wFunnelCorner = gauss(amx - mouthHalfW * 0.88, 0.0095 * s) * gauss(y0 - mouthY, 0.0115 * s) * frontMouth;
            const wFunnelBell = (lipSpan ** 0.62) * nearVermilion;
            dx -= mSide * 0.0034 * s * st.lipFunnel * wFunnelCorner * (1 - 0.35 * cavityTuck);
            dz += 0.0038 * s * st.lipFunnel * wFunnelBell * (1 - 0.55 * cavityTuck);
            dy += (0.0026 * wUpLip - 0.0028 * wLoLip) * s * st.lipFunnel * wFunnelBell * (1 - 0.85 * st.lipPress);
          }

          if (st.lipPress > 1e-4 && lipSpan > 0) {
            const pressBell = (lipSpan ** 0.58) * gauss(y0 - mouthY, 0.0105 * s) * smoothstep(mouthZ - 0.013 * s, mouthZ - 0.001 * s, z0);
            dy += (wLoLip * (jawDropAtMouth * 0.92 + 0.00085 * s) - wUpLip * 0.00095 * s) * st.lipPress * pressBell;
            dz -= 0.00115 * s * st.lipPress * pressBell * (1 + 0.20 * cavityTuck);
          }

          if (st.lowerLipTuck > 1e-4 && lipSpan > 0) {
            const wTuckLo = (lipSpan ** 0.70) * gauss(y0 - (mouthY - 0.0038 * s), 0.0058 * s) * smoothstep(mouthZ - 0.012 * s, mouthZ - 0.0005 * s, z0) * wLoLip;
            const wTuckUp = (lipSpan ** 0.72) * gauss(y0 - (mouthY + 0.0042 * s), 0.0055 * s) * frontMouth * wUpLip;
            dy += (0.0021 * wTuckLo + 0.0012 * wTuckUp) * s * st.lowerLipTuck;
            dz += (-0.0031 * wTuckLo * (1 + 0.25 * cavityTuck) + 0.00045 * wTuckUp) * s * st.lowerLipTuck;
          }

          if (dimpSide > 1e-4) {
            const dDimp = Math.hypot((amx - (mouthHalfW + 0.0042 * s)) / (0.0052 * s), (y0 - (mouthY + 0.001 * s)) / (0.0062 * s));
            const wDimp = Math.exp(-0.5 * dDimp * dDimp) * frontMouth;
            dx += mSide * 0.0016 * s * dimpSide * wDimp * (1 - 0.4 * cavityTuck);
            dy += 0.0008 * s * dimpSide * wDimp;
            dz -= 0.0020 * s * dimpSide * wDimp * (1 + 0.35 * cavityTuck);
          }

          if (st.chinRaise > 1e-4 && y0 < mouthY + 0.003 * s) {
            const wChin = gauss(amx, 0.016 * s) * gauss(y0 - (chinY + 0.012 * s), 0.012 * s) * frontMouth * wLoLip;
            dy += 0.0028 * s * st.chinRaise * wChin;
            dz += 0.0011 * s * st.chinRaise * wChin;
          }
        }

        // 3. Nose Wrinkler (AU9) & Nostril Flare (AU38)
        if ((st.noseWrinkle > 1e-4 || st.nostrilFlare > 1e-4) && y0 > mouthY + 0.012 * s && y0 < eyeY + 0.008 * s && Math.abs(x0 - xMid) < 0.026 * s) {
          const adx = Math.abs(x0 - xMid);
          const nFront = smoothstep(mouthZ - 0.010 * s, mouthZ + 0.004 * s, z0);
          const wWing = gauss(adx - 0.0135 * s, 0.0052 * s) * gauss(y0 - (nose[1] - 0.0032 * s), 0.0062 * s) * nFront;
          const wBridgeWrinkle = gauss(adx - 0.0085 * s, 0.0065 * s) * gauss(y0 - (nose[1] + 0.014 * s), 0.0085 * s) * nFront;
          dx += side * (0.00145 * st.nostrilFlare + 0.00075 * st.noseWrinkle) * s * wWing;
          dy += (0.00245 * st.noseWrinkle * (wWing * 0.75 + wBridgeWrinkle) + 0.00065 * st.nostrilFlare * wWing) * s;
          dz += 0.00065 * s * st.noseWrinkle * wBridgeWrinkle;
        }

        // 4. Spherical Cornea-Safe Eyelid Motion (Blink, Gaze-Lid Tracking, Duchenne Crescent & Squinch)
        const ap = side > 0 ? eyeL : eyeR;
        const ex = x0 - ap.center[0], ey = y0 - ap.center[1];
        const sc = ap.sphereCenter;
        if (Math.abs(ex) < 0.024 * s && Math.abs(ey) < 0.019 * s && z0 > sc[2] + 0.25 * ap.radius) {
          const rRest = Math.hypot(x0 - sc[0], y0 - sc[1], z0 - sc[2]);
          // Spherical outer-lid test (works all the way out to the curved lateral canthus, while excluding inner socket!)
          const outerLid = smoothstep(ap.radius - 0.0012 * s, ap.radius + 0.0004 * s, rRest);
          if (outerLid > 1e-3 && ap.upper.length > 2 && ap.lower.length > 2) {
            const u = ((x0 - ap.upper[0][0]) * ap.side) / Math.max(1e-4, ap.width);
            if (u > -0.12 && u < 1.12) {
              const m = evalEyelidMargin(ap, u, st);
              const lSp = side > 0 ? lidSplitL[v] : lidSplitR[v]; // +1 upper lid, -1 lower lid
              const wUp = 0.5 * (1 + lSp), wLo = 0.5 * (1 - lSp);

              const distUp = Math.max(0, y0 - m.upPt[1]);
              const distLo = Math.max(0, m.loPt[1] - y0);
              const falloffUp = gauss(distUp, (m.dyUp < 0 ? 0.0082 : 0.0068) * s);
              const falloffLo = gauss(distLo, 0.0056 * s);

              const lidDy = (wUp * m.dyUp * falloffUp + wLo * m.dyLo * falloffLo) * outerLid;
              if (Math.abs(lidDy) > 1e-6) {
                // Keep descending upper lid outside convex cornea dome (+0.8mm anterior chamber bulge + safety margin)
                const minCorneaR = ap.radius + (0.00135 + 0.00045 * m.blink) * s;
                const rSafe = Math.max(rRest, minCorneaR);
                const yTarget = y0 + lidDy;
                const xy2 = (x0 + dx - sc[0]) ** 2 + (yTarget - sc[1]) ** 2;
                const zSphere = sc[2] + Math.sqrt(Math.max(1e-6, rSafe * rSafe - xy2));
                const sphereBlend = clamp(Math.max(wUp * falloffUp, wLo * falloffLo) * outerLid, 0, 1);

                dy += lidDy;
                dz += (zSphere - z0) * sphereBlend * (0.55 + 0.45 * m.blink);
              }
            }
          }
        }

        // 5. 3D Brow & Frontalis / Corrugator Displacement
        evalBrowDelta(x0, y0, z0, st, _bOut);
        dx += _bOut[0];
        dy += _bOut[1];
        dz += _bOut[2];

        targetPositions[v * 3] = x0 + dx;
        targetPositions[v * 3 + 1] = y0 + dy;
        targetPositions[v * 3 + 2] = z0 + dz;
      }
    }

    // -------------------------------------------------------------------------
    // Update Lower Mandibular Dental Arch around exact same TMJ Condyle Pivot
    // -------------------------------------------------------------------------
    if (teeth) {
      const tp = teeth.mesh.geometry.getAttribute('position');
      const tn = teeth.mesh.geometry.getAttribute('normal');
      const R = teeth.rest, RN = teeth.restNormals;
      const rotRange = (from, to) => {
        for (let i = from; i < to; i++) {
          const x0 = R[i * 3], y0 = R[i * 3 + 1], z0 = R[i * 3 + 2];
          const ry = y0 - tmjY, rz = z0 - tmjZ;
          tp.array[i * 3] = x0 + st.jawSide * 0.0042 * s;
          tp.array[i * 3 + 1] = tmjY + (ry * cosJaw - rz * sinJaw);
          tp.array[i * 3 + 2] = tmjZ + (ry * sinJaw + rz * cosJaw) + st.jawForward * 0.0016 * s;

          const ny0 = RN[i * 3 + 1], nz0 = RN[i * 3 + 2];
          tn.array[i * 3 + 1] = ny0 * cosJaw - nz0 * sinJaw;
          tn.array[i * 3 + 2] = ny0 * sinJaw + nz0 * cosJaw;
        }
      };
      rotRange(teeth.lowerStart, teeth.lowerEnd);
      rotRange(teeth.curtainLowerStart, tp.count);
      tp.needsUpdate = true;
      tn.needsUpdate = true;
    }

    // -------------------------------------------------------------------------
    // Update 3D Anatomical Tongue (TMJ-coupled + alveolar lift, interdental protrusion & velar bunch)
    // -------------------------------------------------------------------------
    if (tongue) {
      const tp = tongue.mesh.geometry.getAttribute('position');
      const tn = tongue.mesh.geometry.getAttribute('normal');
      const R = tongue.rest, RN = tongue.restNormals, VP = tongue.vParam;
      const mzTongue = tongue.mouthZ;
      const openGate = smoothstep(0.025, 0.14, st.jawOpen + 0.22 * effLipPart + 0.20 * st.lipFunnel) * (1 - 0.95 * st.lipPress);
      const liftAmt = st.tongueUp * openGate;
      const outAmt = st.tongueOut * openGate;
      const backAmt = st.tongueBack;
      const tipPitch = liftAmt * 0.28;
      const jawPitch = thetaJaw - tipPitch;
      const cTP = Math.cos(jawPitch), sTP = Math.sin(jawPitch);

      for (let i = 0; i < tp.count; i++) {
        const x0 = R[i * 3], y0 = R[i * 3 + 1], z0 = R[i * 3 + 2];
        const v = VP[i];
        const tipW = 1 - smoothstep(0.0, 0.62, v);
        const dorsumW = smoothstep(0.20, 0.85, v);

        const ry = y0 - tmjY, rz = z0 - tmjZ;
        const xM = x0 + st.jawSide * 0.0036 * s;
        let yM = tmjY + (ry * cosJaw - rz * sinJaw);
        let zM = tmjZ + (ry * sinJaw + rz * cosJaw) + st.jawForward * 0.0014 * s;

        // Velar retraction/bunching (/k, g, ŋ, o, u, ɑ/)
        if (backAmt > 1e-4) {
          zM -= 0.0022 * s * backAmt * (0.65 * tipW + 0.35);
          yM += 0.0018 * s * backAmt * dorsumW * openGate;
        }

        // Alveolar elevation (/t, d, n, l, s, z, ɹ/) — lifts tip toward upper alveolar ridge inside incisors
        if (liftAmt > 1e-4 && tipW > 1e-4) {
          const yTarget = y0 + 0.0044 * s;
          yM = mix(yM, yTarget, liftAmt * tipW);
          zM = Math.min(zM, mzTongue - 0.0046 * s);
        }

        // Interdental protrusion (/θ, ð/) — advances tip gently into the skull-space incisal gap
        if (outAmt > 1e-4 && tipW > 1e-4) {
          const zInterdental = z0 + 0.0035 * s;
          zM = mix(zM, zInterdental, outAmt * tipW);
          yM = mix(yM, y0 + 0.0022 * s, 0.65 * outAmt * tipW);
        }

        tp.array[i * 3] = xM;
        tp.array[i * 3 + 1] = yM;
        tp.array[i * 3 + 2] = zM;

        const ny0 = RN[i * 3 + 1], nz0 = RN[i * 3 + 2];
        const nCos = tipW > 0.25 ? cTP : cosJaw;
        const nSin = tipW > 0.25 ? sTP : sinJaw;
        tn.array[i * 3] = RN[i * 3];
        tn.array[i * 3 + 1] = ny0 * nCos - nz0 * nSin;
        tn.array[i * 3 + 2] = ny0 * nSin + nz0 * nCos;
      }
      tp.needsUpdate = true;
      tn.needsUpdate = true;
    }

    // -------------------------------------------------------------------------
    // Update 3D Eyebrow Hair Ribbons (root-anchored so individual hairs never stretch)
    // -------------------------------------------------------------------------
    if (browData) {
      const { pos, rest, nPairs, rootOf } = browData;
      const arr = pos.array;
      for (let p = 0; p < nPairs; p++) {
        const r = rootOf[p];
        const rx = 0.5 * (rest[r * 6] + rest[r * 6 + 3]);
        const ry = 0.5 * (rest[r * 6 + 1] + rest[r * 6 + 4]);
        const rz = 0.5 * (rest[r * 6 + 2] + rest[r * 6 + 5]);
        evalBrowDelta(rx, ry, rz, st, _bOut);
        const o = p * 6;
        arr[o] = rest[o] + _bOut[0];
        arr[o + 1] = rest[o + 1] + _bOut[1];
        arr[o + 2] = rest[o + 2] + _bOut[2];
        arr[o + 3] = rest[o + 3] + _bOut[0];
        arr[o + 4] = rest[o + 4] + _bOut[1];
        arr[o + 5] = rest[o + 5] + _bOut[2];
      }
      pos.needsUpdate = true;
    }

    // -------------------------------------------------------------------------
    // Update 3D Eyelash Ribbons & Tightline Band (sweeping downward naturally on blink!)
    // -------------------------------------------------------------------------
    if (lashData) {
      const { pos, rest, nPairs, rootOf, stripLen } = lashData;
      const arr = pos.array;
      for (let p = 0; p < nPairs; p++) {
        const len = stripLen[p];
        const refP = len > 10 ? p : rootOf[p]; // tightline band moves per-pair; individual lashes pivot about root
        const rx = 0.5 * (rest[refP * 6] + rest[refP * 6 + 3]);
        const ry = 0.5 * (rest[refP * 6 + 1] + rest[refP * 6 + 4]);
        const rz = 0.5 * (rest[refP * 6 + 2] + rest[refP * 6 + 5]);

        const ap = rx >= xMid ? eyeL : eyeR;
        const isUpper = len >= 5; // 37 = upper tightline, 5 = upper lash, 4 = lower lash
        const curve = isUpper ? ap.upper : ap.lower;
        const u = ((rx - curve[0][0]) * ap.side) / Math.max(1e-4, ap.width);
        const m = evalEyelidMargin(ap, u, st);
        const lidDy = isUpper ? m.dyUp : m.dyLo;

        const sc = ap.sphereCenter;
        const rRest = Math.hypot(rx - sc[0], ry - sc[1], rz - sc[2]);
        const rSafe = Math.max(rRest, ap.radius + (0.00135 + 0.00035 * m.blink) * s);
        const ryNew = ry + lidDy;
        const rzNew = sc[2] + Math.sqrt(Math.max(1e-6, rSafe * rSafe - (rx - sc[0]) ** 2 - (ryNew - sc[1]) ** 2));
        const rootDz = rzNew - rz;

        // Upper lashes curl/sweep downward around their root as the upper lid closes!
        const lashPitch = (!isUpper || len > 10) ? 0 : (0.95 * m.closureAngle);
        const cp = Math.cos(lashPitch), sp = Math.sin(lashPitch);

        const o = p * 6;
        for (let k = 0; k < 2; k++) {
          const vo = o + k * 3;
          const lx = rest[vo] - rx;
          const ly = rest[vo + 1] - ry;
          const lz = rest[vo + 2] - rz;
          arr[vo] = rx + lx;
          arr[vo + 1] = ryNew + (ly * cp - lz * sp);
          arr[vo + 2] = rz + rootDz + (ly * sp + lz * cp);
        }
      }
      pos.needsUpdate = true;
    }

    // -------------------------------------------------------------------------
    // Update Upper-Lid Contact Shadow & Wet Lower-Lid Tear Meniscus
    // -------------------------------------------------------------------------
    if (shadowMesh && shadowRest) {
      const pos = shadowMesh.geometry.getAttribute('position');
      const arr = pos.array;
      for (let i = 0; i < pos.count; i++) {
        const x0 = shadowRest[i * 3], y0 = shadowRest[i * 3 + 1], z0 = shadowRest[i * 3 + 2];
        const ap = x0 >= xMid ? eyeL : eyeR;
        const opt = eyeOptCenter.get(ap.side);
        const u = ((x0 - ap.upper[0][0]) * ap.side) / Math.max(1e-4, ap.width);
        const m = evalEyelidMargin(ap, u, st);
        const rRest = Math.hypot(x0 - opt[0], y0 - opt[1], z0 - opt[2]);
        const yNew = y0 + m.dyUp;
        const zNew = opt[2] + Math.sqrt(Math.max(1e-6, rRest * rRest - (x0 - opt[0]) ** 2 - (yNew - opt[1]) ** 2));
        arr[i * 3] = x0;
        arr[i * 3 + 1] = yNew;
        arr[i * 3 + 2] = zNew;
      }
      pos.needsUpdate = true;
    }

    if (meniscusMesh && meniscusRest) {
      const pos = meniscusMesh.geometry.getAttribute('position');
      const arr = pos.array;
      for (let i = 0; i < pos.count; i++) {
        const x0 = meniscusRest[i * 3], y0 = meniscusRest[i * 3 + 1], z0 = meniscusRest[i * 3 + 2];
        const ap = x0 >= xMid ? eyeL : eyeR;
        const opt = eyeOptCenter.get(ap.side);
        const u = ((x0 - ap.lower[0][0]) * ap.side) / Math.max(1e-4, ap.width);
        const m = evalEyelidMargin(ap, u, st);
        const rRest = Math.hypot(x0 - opt[0], y0 - opt[1], z0 - opt[2]);
        const yNew = y0 + m.dyLo;
        const zNew = opt[2] + Math.sqrt(Math.max(1e-6, rRest * rSafeMeniscus(rRest, ap.radius, s) - (x0 - opt[0]) ** 2 - (yNew - opt[1]) ** 2));
        arr[i * 3] = x0;
        arr[i * 3 + 1] = yNew;
        arr[i * 3 + 2] = zNew;
      }
      pos.needsUpdate = true;
    }

    if (hasBeardMeshes && targetPositions) {
      syncBeardExpression(character, st, targetPositions, P0, {
        tmjY,
        tmjZ,
        cosJaw,
        sinJaw,
        jawWeight,
        mouthMidX,
        mouthY,
        mouthZ,
        mouthHalfW,
        s,
      });
    }

    if (targetPositions && character.adornments?.syncExpression) {
      character.adornments.syncExpression(targetPositions, P0);
    }

    // -------------------------------------------------------------------------
    // Dynamic Expression Shading: fade closed-mouth fissure on lip separation,
    // unfold supratarsal crease on blink, and deepen nasolabial / warm malar flush on smile
    // -------------------------------------------------------------------------
    if (headColAttr && baseHeadCol && headExpressiveIdx.length > 0) {
      const colArr = headColAttr.array;
      const creaseArr = headCreaseAttr?.array ?? null;
      const mouthOpenMm = (st.jawOpen * 24 + effLipPart * 4.5 + st.lipFunnel * 5.2 + st.lowerLipTuck * 2.0) * (1 - 0.88 * st.lipPress);
      const fissureKeep = 1 - smoothstep(0.6, 3.0, mouthOpenMm);
      const meanBlink = 0.5 * (st.blinkL + st.blinkR);
      const meanBrow = 0.25 * (st.innerBrowL + st.innerBrowR + st.outerBrowL + st.outerBrowR);
      const lidFoldScale = clamp((1 - 0.82 * meanBlink) * (1 + 0.16 * Math.max(0, meanBrow)), 0.12, 1.25);

      for (let k = 0; k < headExpressiveIdx.length; k++) {
        const [hi, crL, crR, flush] = headExpressiveIdx[k];
        if (creaseArr && baseCrease) {
          creaseArr[hi * 4 + 1] = baseCrease[hi * 4 + 1] * lidFoldScale;
          creaseArr[hi * 4 + 3] = baseCrease[hi * 4 + 3] * fissureKeep;
        }
        const crAmt = crL * (st.smileL + 0.5 * st.dimplerL) + crR * (st.smileR + 0.5 * st.dimplerR);
        const smileFlush = flush * (0.55 * meanSmile + 0.30 * 0.5 * (st.cheekRaiseL + st.cheekRaiseR));
        const blushFlush = flush * st.blush;
        const r0 = baseHeadCol[hi * 3], g0 = baseHeadCol[hi * 3 + 1], b0 = baseHeadCol[hi * 3 + 2];
        colArr[hi * 3] = r0 * (1 - 0.13 * crAmt) * (1 + 0.044 * smileFlush + 0.085 * blushFlush);
        colArr[hi * 3 + 1] = g0 * (1 - 0.18 * crAmt) * (1 - 0.050 * smileFlush - 0.135 * blushFlush);
        colArr[hi * 3 + 2] = b0 * (1 - 0.19 * crAmt) * (1 - 0.045 * smileFlush - 0.120 * blushFlush);
      }
      headColAttr.needsUpdate = true;
      if (headCreaseAttr) headCreaseAttr.needsUpdate = true;
    }

    return st;
  }

  const workBuf = new Float32Array(P0.length);
  const activeFlags = new Uint8Array(nv);
  for (let i = 0; i < activeVerts.length; i++) activeFlags[activeVerts[i]] = 1;

  /**
   * High-level update helper: evaluates `weights`, writes head & upper-neck vertices with
   * drift-free additive composition against `bendCharacter` (if active), recomputes head normals,
   * and optionally updates eye gaze.
   */
  function update(weights = {}, {
    bend = character._bend,
    gazeYaw = null,
    gazePitch = null,
    recomputeNormals = true,
  } = {}) {
    const useGazePitch = gazePitch != null ? gazePitch : weights.gazePitch;
    const st = apply(gazePitch != null ? { ...weights, gazePitch } : weights, workBuf);
    const hasBend = Boolean(bend && !bend.idle && bend.isUsed && bend.core?.before);
    const bendBefore = hasBend ? bend.core.before : null;
    const bendUsed = hasBend ? bend.isUsed : null;

    if (headMesh && resolvedHeadFrom) {
      const hPos = headMesh.geometry.getAttribute('position');
      const hArr = hPos.array;
      for (let hi = 0; hi < resolvedHeadFrom.length; hi++) {
        const bv = resolvedHeadFrom[hi];
        if (bv < 0 || !activeFlags[bv]) continue;
        const o = bv * 3, ho = hi * 3;
        if (hasBend && bendUsed[bv]) {
          hArr[ho] = bendBefore[o] + (workBuf[o] - P0[o]);
          hArr[ho + 1] = bendBefore[o + 1] + (workBuf[o + 1] - P0[o + 1]);
          hArr[ho + 2] = bendBefore[o + 2] + (workBuf[o + 2] - P0[o + 2]);
        } else {
          hArr[ho] = workBuf[o];
          hArr[ho + 1] = workBuf[o + 1];
          hArr[ho + 2] = workBuf[o + 2];
        }
      }
      hPos.needsUpdate = true;
      if (recomputeNormals) headMesh.geometry.computeVertexNormals();
    }

    if (bodyMesh && resolvedBodyFrom) {
      const bPos = bodyMesh.geometry.getAttribute('position');
      const bArr = bPos.array;
      let bodyDirty = false;
      for (let bi = 0; bi < resolvedBodyFrom.length; bi++) {
        const bv = resolvedBodyFrom[bi];
        if (bv < 0 || !activeFlags[bv]) continue;
        const o = bv * 3, bo = bi * 3;
        if (hasBend && bendUsed[bv]) {
          bArr[bo] = bendBefore[o] + (workBuf[o] - P0[o]);
          bArr[bo + 1] = bendBefore[o + 1] + (workBuf[o + 1] - P0[o + 1]);
          bArr[bo + 2] = bendBefore[o + 2] + (workBuf[o + 2] - P0[o + 2]);
        } else {
          bArr[bo] = workBuf[o];
          bArr[bo + 1] = workBuf[o + 1];
          bArr[bo + 2] = workBuf[o + 2];
        }
        bodyDirty = true;
      }
      if (bodyDirty) bPos.needsUpdate = true;
    }

    if (gazeYaw != null || gazePitch != null) {
      (character.human.setGaze ?? character.human.setEyes)?.(gazeYaw ?? 0, useGazePitch ?? 0);
    }
    return st;
  }

  const controller = {
    apply,
    update,
    teeth,
    tongue,
    landmarks,
    mouthMidX,
    mouthY,
    mouthZ,
    mouthHalfW,
    tmj: [0, tmjY, tmjZ],
    activeCount: activeVerts.length,
  };
  character._faceExpression = controller;
  character._syncLastExpression = () => { if (lastWeights) apply(lastWeights, lastOut); };
  return controller;
}

function rSafeMeniscus(rRest, radius, s) {
  return Math.max(rRest, radius + 0.00095 * s);
}
