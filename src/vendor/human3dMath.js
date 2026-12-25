// Pure-Math Geometry, Subdivision & Geodesic Auto-Rigging Engine for Human3D Base Meshes
// (Dependency-free for browser execution and Node unit testing)
//
// Converts unrigged anatomical base meshes (MaleCharBaseMesh.glb, FemaleCharBaseMesh.obj)
// into watertight, smoothly-skinned Bip01 skeletons compatible with human.js's anatomical
// leg IK, Dual-Quaternion Skinning, muscle volume, body-shape sliders, and anatomy overlay.

const clamp = (x, lo, hi) => (x < lo ? lo : x > hi ? hi : x);

export const HUMAN3D_BONES = Object.freeze([
  { name: 'Bip01_Pelvis', parent: -1, branch: 'core', side: 0 },
  { name: 'Bip01_Spine', parent: 0, branch: 'core', side: 0 },
  { name: 'Bip01_Spine1', parent: 1, branch: 'core', side: 0 },
  { name: 'Bip01_Spine2', parent: 2, branch: 'core', side: 0 },
  { name: 'Bip01_Neck', parent: 3, branch: 'core', side: 0 },
  { name: 'Bip01_Head', parent: 4, branch: 'core', side: 0 },
  { name: 'Bip01_L_Clavicle', parent: 3, branch: 'L_arm', side: 1 },
  { name: 'Bip01_L_UpperArm', parent: 6, branch: 'L_arm', side: 1 },
  { name: 'Bip01_L_Forearm', parent: 7, branch: 'L_arm', side: 1 },
  { name: 'Bip01_L_Hand', parent: 8, branch: 'L_arm', side: 1 },
  { name: 'Bip01_R_Clavicle', parent: 3, branch: 'R_arm', side: -1 },
  { name: 'Bip01_R_UpperArm', parent: 10, branch: 'R_arm', side: -1 },
  { name: 'Bip01_R_Forearm', parent: 11, branch: 'R_arm', side: -1 },
  { name: 'Bip01_R_Hand', parent: 12, branch: 'R_arm', side: -1 },
  { name: 'Bip01_L_Thigh', parent: 0, branch: 'L_leg', side: 1 },
  { name: 'Bip01_L_Calf', parent: 14, branch: 'L_leg', side: 1 },
  { name: 'Bip01_L_Foot', parent: 15, branch: 'L_leg', side: 1 },
  { name: 'Bip01_L_Toe0', parent: 16, branch: 'L_leg', side: 1 },
  { name: 'Bip01_R_Thigh', parent: 0, branch: 'R_leg', side: -1 },
  { name: 'Bip01_R_Calf', parent: 18, branch: 'R_leg', side: -1 },
  { name: 'Bip01_R_Foot', parent: 19, branch: 'R_leg', side: -1 },
  { name: 'Bip01_R_Toe0', parent: 20, branch: 'R_leg', side: -1 },
]);

export const BONE_INDEX = Object.freeze(
  Object.fromEntries(HUMAN3D_BONES.map((b, i) => [b.name, i])),
);

function buildSymmetricJoints(spec) {
  const joints = new Array(HUMAN3D_BONES.length);
  joints[BONE_INDEX.Bip01_Pelvis] = spec.pelvis;
  joints[BONE_INDEX.Bip01_Spine] = spec.spine;
  joints[BONE_INDEX.Bip01_Spine1] = spec.spine1;
  joints[BONE_INDEX.Bip01_Spine2] = spec.spine2;
  joints[BONE_INDEX.Bip01_Neck] = spec.neck;
  joints[BONE_INDEX.Bip01_Head] = spec.head;

  for (const side of [1, -1]) {
    const p = side > 0 ? 'Bip01_L_' : 'Bip01_R_';
    const mirror = ([x, y, z]) => [side * x, y, z];
    joints[BONE_INDEX[p + 'Clavicle']] = mirror(spec.clavicle);
    joints[BONE_INDEX[p + 'UpperArm']] = mirror(spec.upperArm);
    joints[BONE_INDEX[p + 'Forearm']] = mirror(spec.forearm);
    joints[BONE_INDEX[p + 'Hand']] = mirror(spec.hand);
    joints[BONE_INDEX[p + 'Thigh']] = mirror(spec.thigh);
    joints[BONE_INDEX[p + 'Calf']] = mirror(spec.calf);
    joints[BONE_INDEX[p + 'Foot']] = mirror(spec.foot);
    joints[BONE_INDEX[p + 'Toe0']] = mirror(spec.toe0);
  }
  return joints;
}

// Measured bind-pose joint coordinates in unscaled model meters (+Y up, +Z forward, +X character left).
export const HUMAN3D_PRESETS = Object.freeze({
  'human3d-male': {
    file: 'MaleCharBaseMesh.glb',
    format: 'glb',
    meshNodeName: 'Char_Mlp',
    isFemale: false,
    anatomicalShoulders: true,
    joints: buildSymmetricJoints({
      pelvis: [0, 1.00, -0.010],
      spine: [0, 1.12, -0.010],
      spine1: [0, 1.28, -0.010],
      spine2: [0, 1.46, -0.010],
      neck: [0, 1.68, -0.020],
      head: [0, 1.80, 0.000],
      clavicle: [0.060, 1.54, -0.020],
      upperArm: [0.205, 1.54, -0.032],
      forearm: [0.365, 1.32, -0.035],
      hand: [0.495, 1.09, 0.025],
      thigh: [0.112, 0.96, 0.000],
      calf: [0.125, 0.54, -0.020],
      foot: [0.155, 0.115, -0.045],
      toe0: [0.168, 0.025, 0.095],
    }),
    crotchY: 0.894,
    armpitY: 1.430,
  },
  'human3d-female': {
    file: 'FemaleCharBaseMesh.obj',
    format: 'obj',
    isFemale: true,
    normalizeScale: 0.122,
    subdivideLevels: 1,
    smoothPasses: 14,
    hingeBlendWidths: { elbow: 0.055, knee: 0.075 },
    headGraft: {
      sourceFile: 'marta.glb',
      headMaterialName: 'head',
      opacityMaterialName: 'opacity',
      // Clean oblique plane across Marta's lower neck cylinder (trims V-neck chest collar below y≈1.47)
      cutY0: 1.482,
      cutRefZ: -0.060,
      cutSlopeZ: -0.18,
      // Anatomical scale & alignment onto FemaleCharBaseMesh's neck rim
      headScale: 0.98,
      verticalOffset: 0.004,
      forwardOffset: 0.002,
      // Smooth C1 conformance band along the lower neck (stays strictly below Marta's chin/jawline)
      blendHeight: 0.032,
      bodyRimExpand: 1.10,
      headPivotInMarta: [0, 1.5224, -0.0561],
      fallbackSkinColor: '#c48f77',
      fallbackSkinRoughness: 0.78,
    },
    joints: buildSymmetricJoints({
      pelvis: [0, 0.955, -0.010],
      spine: [0, 1.080, -0.014],
      spine1: [0, 1.250, -0.016],
      spine2: [0, 1.432, -0.018],
      neck: [0, 1.580, -0.015],
      head: [0, 1.658, -0.008],
      clavicle: [0.046, 1.535, -0.014],
      upperArm: [0.156, 1.515, -0.046],
      forearm: [0.198, 1.265, -0.106],
      hand: [0.256, 1.045, -0.100],
      thigh: [0.114, 0.935, -0.006],
      calf: [0.168, 0.560, -0.032],
      foot: [0.205, 0.110, -0.075],
      toe0: [0.205, 0.020, 0.022],
    }),
    crotchY: 0.895,
    armpitY: 1.380,
  },
});

// ---------------------------------------------------------------------------
// 1. OBJ Polygon Parser, Normalization, Catmull-Clark Subdivision & Neck Cap
// ---------------------------------------------------------------------------

export function parseObjPolygons(objText) {
  const positions = [];
  const faces = [];
  const lines = objText.split(/\r?\n/);
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line || line.startsWith('#')) continue;
    if (line.startsWith('v ')) {
      const parts = line.split(/\s+/);
      if (parts.length >= 4) {
        positions.push(Number(parts[1]), Number(parts[2]), Number(parts[3]));
      }
    } else if (line.startsWith('f ')) {
      const parts = line.split(/\s+/);
      const vertCount = positions.length / 3;
      const face = [];
      for (let k = 1; k < parts.length; k++) {
        const rawIdx = parseInt(parts[k].split('/')[0], 10);
        if (!Number.isFinite(rawIdx)) continue;
        face.push(rawIdx < 0 ? vertCount + rawIdx : rawIdx - 1);
      }
      if (face.length >= 3) faces.push(face);
    }
  }
  return { positions: new Float32Array(positions), faces };
}

export function normalizeObjToMeters(positions, scale = 0.122) {
  const count = positions.length / 3;
  let minX = Infinity, maxX = -Infinity;
  let minY = Infinity, maxY = -Infinity;
  for (let i = 0; i < count; i++) {
    const x = positions[i * 3];
    const y = positions[i * 3 + 1];
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  const cx = 0.5 * (minX + maxX);
  const height = maxY - minY || 1;
  // Center Z on torso/pelvis core (52%..86% of mesh height) so pelvis sits cleanly on Z = 0
  let sumZ = 0;
  let nZ = 0;
  for (let i = 0; i < count; i++) {
    const x = positions[i * 3] - cx;
    const hFrac = (positions[i * 3 + 1] - minY) / height;
    if (hFrac > 0.52 && hFrac < 0.86 && Math.abs(x) < height * 0.11) {
      sumZ += positions[i * 3 + 2];
      nZ += 1;
    }
  }
  const cz = nZ > 0 ? sumZ / nZ : 0;

  const out = new Float32Array(positions.length);
  for (let i = 0; i < count; i++) {
    out[i * 3] = (positions[i * 3] - cx) * scale;
    out[i * 3 + 1] = (positions[i * 3 + 1] - minY) * scale;
    out[i * 3 + 2] = (positions[i * 3 + 2] - cz) * scale;
  }
  return out;
}

export function catmullClarkSubdivide(positions, faces) {
  const nV = positions.length / 3;
  const nF = faces.length;

  // 1. Face centroids
  const facePts = new Float32Array(nF * 3);
  const edgeMap = new Map();
  const edgeA = [];
  const edgeB = [];
  const edgeFaces = [];
  const vFaces = Array.from({ length: nV }, () => []);
  const vEdges = Array.from({ length: nV }, () => []);
  const vEdgeSeen = Array.from({ length: nV }, () => new Set());

  const getEdge = (a, b) => {
    const lo = a < b ? a : b;
    const hi = a < b ? b : a;
    const key = lo * nV + hi;
    let id = edgeMap.get(key);
    if (id === undefined) {
      id = edgeA.length;
      edgeMap.set(key, id);
      edgeA.push(lo);
      edgeB.push(hi);
      edgeFaces.push([]);
    }
    return id;
  };

  for (let fi = 0; fi < nF; fi++) {
    const f = faces[fi];
    const k = f.length;
    let fx = 0, fy = 0, fz = 0;
    for (let i = 0; i < k; i++) {
      const vi = f[i];
      fx += positions[vi * 3];
      fy += positions[vi * 3 + 1];
      fz += positions[vi * 3 + 2];
      vFaces[vi].push(fi);

      const vj = f[(i + 1) % k];
      const eid = getEdge(vi, vj);
      edgeFaces[eid].push(fi);
      if (!vEdgeSeen[vi].has(eid)) { vEdgeSeen[vi].add(eid); vEdges[vi].push(eid); }
      if (!vEdgeSeen[vj].has(eid)) { vEdgeSeen[vj].add(eid); vEdges[vj].push(eid); }
    }
    facePts[fi * 3] = fx / k;
    facePts[fi * 3 + 1] = fy / k;
    facePts[fi * 3 + 2] = fz / k;
  }

  // 2. Edge points
  const nE = edgeA.length;
  const edgePts = new Float32Array(nE * 3);
  for (let e = 0; e < nE; e++) {
    const a3 = edgeA[e] * 3;
    const b3 = edgeB[e] * 3;
    const adj = edgeFaces[e];
    if (adj.length === 2) {
      const f0 = adj[0] * 3;
      const f1 = adj[1] * 3;
      edgePts[e * 3] = 0.25 * (positions[a3] + positions[b3] + facePts[f0] + facePts[f1]);
      edgePts[e * 3 + 1] = 0.25 * (positions[a3 + 1] + positions[b3 + 1] + facePts[f0 + 1] + facePts[f1 + 1]);
      edgePts[e * 3 + 2] = 0.25 * (positions[a3 + 2] + positions[b3 + 2] + facePts[f0 + 2] + facePts[f1 + 2]);
    } else {
      edgePts[e * 3] = 0.5 * (positions[a3] + positions[b3]);
      edgePts[e * 3 + 1] = 0.5 * (positions[a3 + 1] + positions[b3 + 1]);
      edgePts[e * 3 + 2] = 0.5 * (positions[a3 + 2] + positions[b3 + 2]);
    }
  }

  // 3. Updated original vertices
  const outPos = new Float32Array((nV + nF + nE) * 3);
  for (let v = 0; v < nV; v++) {
    const v3 = v * 3;
    const px = positions[v3], py = positions[v3 + 1], pz = positions[v3 + 2];
    const incEdges = vEdges[v];
    const boundaryNeighbors = [];
    for (let i = 0; i < incEdges.length; i++) {
      const e = incEdges[i];
      if (edgeFaces[e].length === 1) {
        boundaryNeighbors.push(edgeA[e] === v ? edgeB[e] : edgeA[e]);
      }
    }
    if (boundaryNeighbors.length > 0) {
      let sx = 6 * px, sy = 6 * py, sz = 6 * pz;
      for (let i = 0; i < boundaryNeighbors.length; i++) {
        const nb3 = boundaryNeighbors[i] * 3;
        sx += positions[nb3];
        sy += positions[nb3 + 1];
        sz += positions[nb3 + 2];
      }
      const denom = 6 + boundaryNeighbors.length;
      outPos[v3] = sx / denom;
      outPos[v3 + 1] = sy / denom;
      outPos[v3 + 2] = sz / denom;
    } else {
      const incFaces = vFaces[v];
      const n = incEdges.length;
      if (n < 3 || incFaces.length === 0) {
        outPos[v3] = px; outPos[v3 + 1] = py; outPos[v3 + 2] = pz;
        continue;
      }
      let fx = 0, fy = 0, fz = 0;
      for (let i = 0; i < incFaces.length; i++) {
        const f3 = incFaces[i] * 3;
        fx += facePts[f3]; fy += facePts[f3 + 1]; fz += facePts[f3 + 2];
      }
      fx /= incFaces.length; fy /= incFaces.length; fz /= incFaces.length;

      let rx = 0, ry = 0, rz = 0;
      for (let i = 0; i < n; i++) {
        const e = incEdges[i];
        const a3 = edgeA[e] * 3, b3 = edgeB[e] * 3;
        rx += 0.5 * (positions[a3] + positions[b3]);
        ry += 0.5 * (positions[a3 + 1] + positions[b3 + 1]);
        rz += 0.5 * (positions[a3 + 2] + positions[b3 + 2]);
      }
      rx /= n; ry /= n; rz /= n;

      outPos[v3] = (fx + 2 * rx + (n - 3) * px) / n;
      outPos[v3 + 1] = (fy + 2 * ry + (n - 3) * py) / n;
      outPos[v3 + 2] = (fz + 2 * rz + (n - 3) * pz) / n;
    }
  }
  outPos.set(facePts, nV * 3);
  outPos.set(edgePts, (nV + nF) * 3);

  // 4. Emit subdivided quads
  const fOff = nV;
  const eOff = nV + nF;
  const quads = [];
  for (let fi = 0; fi < nF; fi++) {
    const f = faces[fi];
    const k = f.length;
    const fp = fOff + fi;
    for (let i = 0; i < k; i++) {
      const v = f[i];
      const vNext = f[(i + 1) % k];
      const vPrev = f[(i - 1 + k) % k];
      const e1 = eOff + getEdge(v, vNext);
      const e2 = eOff + getEdge(vPrev, v);
      quads.push([v, e1, fp, e2]);
    }
  }
  return { positions: outPos, faces: quads };
}

// Smoothly close small open boundary loops (e.g. neck rim on headless FemaleCharBaseMesh.obj)
// so viewing from elevated camera angles never reveals hollow backfaces.
export function capOpenBoundaryLoops(positions, faces, domeLift = 0.009) {
  const nV = positions.length / 3;
  const directed = new Set();
  for (let fi = 0; fi < faces.length; fi++) {
    const f = faces[fi];
    for (let i = 0; i < f.length; i++) {
      const a = f[i];
      const b = f[(i + 1) % f.length];
      directed.add(`${a},${b}`);
    }
  }

  const nextBoundary = new Map();
  for (const key of directed) {
    const [aStr, bStr] = key.split(',');
    const a = Number(aStr), b = Number(bStr);
    if (!directed.has(`${b},${a}`)) {
      nextBoundary.set(a, b);
    }
  }
  if (nextBoundary.size === 0) return { positions, faces };

  const extraPositions = [];
  const capFaces = [];
  const visited = new Set();

  for (const start of nextBoundary.keys()) {
    if (visited.has(start)) continue;
    const loop = [];
    let cur = start;
    while (cur !== undefined && !visited.has(cur)) {
      visited.add(cur);
      loop.push(cur);
      cur = nextBoundary.get(cur);
    }
    if (loop.length < 3) continue;

    let cx = 0, cy = 0, cz = 0;
    for (const vi of loop) {
      cx += positions[vi * 3];
      cy += positions[vi * 3 + 1];
      cz += positions[vi * 3 + 2];
    }
    cx /= loop.length;
    cy = cy / loop.length + domeLift;
    cz /= loop.length;

    const centerIdx = nV + extraPositions.length / 3;
    extraPositions.push(cx, cy, cz);

    for (let i = 0; i < loop.length; i++) {
      const a = loop[i];
      const b = loop[(i + 1) % loop.length];
      // Opposite edge direction (b -> a -> center) matches outward winding of adjacent faces
      capFaces.push([b, a, centerIdx]);
    }
  }

  if (extraPositions.length === 0) return { positions, faces };
  const mergedPos = new Float32Array(positions.length + extraPositions.length);
  mergedPos.set(positions);
  mergedPos.set(extraPositions, positions.length);
  return { positions: mergedPos, faces: [...faces, ...capFaces] };
}

export function triangulatePolygons(faces) {
  let triCount = 0;
  for (let i = 0; i < faces.length; i++) {
    triCount += Math.max(0, faces[i].length - 2);
  }
  const indices = new Uint32Array(triCount * 3);
  let cursor = 0;
  for (let i = 0; i < faces.length; i++) {
    const f = faces[i];
    for (let k = 1; k + 1 < f.length; k++) {
      indices[cursor++] = f[0];
      indices[cursor++] = f[k];
      indices[cursor++] = f[k + 1];
    }
  }
  return indices;
}

// ---------------------------------------------------------------------------
// 2. Geodesic Multi-Source Dijkstra + Branch-Safe Laplacian Auto-Skinning
// ---------------------------------------------------------------------------

function distPointToSegment(px, py, pz, a, b) {
  const abx = b[0] - a[0], aby = b[1] - a[1], abz = b[2] - a[2];
  const apx = px - a[0], apy = py - a[1], apz = pz - a[2];
  const abLenSq = abx * abx + aby * aby + abz * abz;
  const t = abLenSq > 1e-10 ? clamp((apx * abx + apy * aby + apz * abz) / abLenSq, 0, 1) : 0;
  const dx = px - (a[0] + abx * t);
  const dy = py - (a[1] + aby * t);
  const dz = pz - (a[2] + abz * t);
  return Math.hypot(dx, dy, dz);
}

function buildBoneSegments(joints) {
  const segs = new Array(HUMAN3D_BONES.length);
  const j = (name) => joints[BONE_INDEX[name]];
  const ext = (from, to, factor) => [
    to[0] + (to[0] - from[0]) * factor,
    to[1] + (to[1] - from[1]) * factor,
    to[2] + (to[2] - from[2]) * factor,
  ];

  const pelvis = j('Bip01_Pelvis');
  segs[BONE_INDEX.Bip01_Pelvis] = [[pelvis[0], pelvis[1] - 0.065, pelvis[2]], j('Bip01_Spine')];
  segs[BONE_INDEX.Bip01_Spine] = [j('Bip01_Spine'), j('Bip01_Spine1')];
  segs[BONE_INDEX.Bip01_Spine1] = [j('Bip01_Spine1'), j('Bip01_Spine2')];
  segs[BONE_INDEX.Bip01_Spine2] = [j('Bip01_Spine2'), j('Bip01_Neck')];
  segs[BONE_INDEX.Bip01_Neck] = [j('Bip01_Neck'), j('Bip01_Head')];
  const head = j('Bip01_Head');
  segs[BONE_INDEX.Bip01_Head] = [head, [head[0], head[1] + 0.22, head[2]]];

  for (const side of [1, -1]) {
    const p = side > 0 ? 'Bip01_L_' : 'Bip01_R_';
    const clav = j(p + 'Clavicle');
    const sh = j(p + 'UpperArm');
    const el = j(p + 'Forearm');
    const hand = j(p + 'Hand');
    const thigh = j(p + 'Thigh');
    const calf = j(p + 'Calf');
    const foot = j(p + 'Foot');
    const toe = j(p + 'Toe0');

    segs[BONE_INDEX[p + 'Clavicle']] = [clav, sh];
    segs[BONE_INDEX[p + 'UpperArm']] = [sh, el];
    segs[BONE_INDEX[p + 'Forearm']] = [el, hand];
    segs[BONE_INDEX[p + 'Hand']] = [hand, ext(el, hand, 0.60)];
    segs[BONE_INDEX[p + 'Thigh']] = [thigh, calf];
    segs[BONE_INDEX[p + 'Calf']] = [calf, foot];
    segs[BONE_INDEX[p + 'Foot']] = [[foot[0], foot[1] * 0.55, foot[2] - 0.04], toe];
    segs[BONE_INDEX[p + 'Toe0']] = [toe, [toe[0], toe[1], toe[2] + 0.09]];
  }
  return segs;
}

class MinHeap {
  constructor() {
    this.keys = [];
    this.vals = [];
  }
  get size() { return this.keys.length; }
  push(key, val) {
    const { keys, vals } = this;
    let i = keys.length;
    keys.push(key);
    vals.push(val);
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (keys[p] <= keys[i]) break;
      [keys[p], keys[i]] = [keys[i], keys[p]];
      [vals[p], vals[i]] = [vals[i], vals[p]];
      i = p;
    }
  }
  pop() {
    const { keys, vals } = this;
    const topKey = keys[0];
    const topVal = vals[0];
    const lastKey = keys.pop();
    const lastVal = vals.pop();
    if (keys.length > 0) {
      keys[0] = lastKey;
      vals[0] = lastVal;
      let i = 0;
      const n = keys.length;
      while (true) {
        const l = i * 2 + 1;
        const r = l + 1;
        let s = i;
        if (l < n && keys[l] < keys[s]) s = l;
        if (r < n && keys[r] < keys[s]) s = r;
        if (s === i) break;
        [keys[i], keys[s]] = [keys[s], keys[i]];
        [vals[i], vals[s]] = [vals[s], vals[i]];
        i = s;
      }
    }
    return [topKey, topVal];
  }
}

// Compute smooth, seam-free, branch-isolated 4-bone skin weights for an unrigged base mesh.
// Returns `{ skinIndex: Uint16Array(rawCount*4), skinWeight: Float32Array(rawCount*4), owner: Int16Array }`.
export function computeAutoSkinWeights(rawPos, triIndices, joints, options = {}) {
  const rawCount = rawPos.length / 3;
  const quant = 2000;
  const keyToUnique = new Map();
  const rawToUnique = new Int32Array(rawCount);
  const uniquePosList = [];

  for (let i = 0; i < rawCount; i++) {
    const x = rawPos[i * 3];
    const y = rawPos[i * 3 + 1];
    const z = rawPos[i * 3 + 2];
    const key = `${Math.round(x * quant)},${Math.round(y * quant)},${Math.round(z * quant)}`;
    let u = keyToUnique.get(key);
    if (u === undefined) {
      u = uniquePosList.length / 3;
      keyToUnique.set(key, u);
      uniquePosList.push(x, y, z);
    }
    rawToUnique[i] = u;
  }

  const uniqueCount = uniquePosList.length / 3;
  const pos = new Float32Array(uniquePosList);

  // Build welded adjacency graph with edge lengths
  const neighbors = Array.from({ length: uniqueCount }, () => []);
  const edgeLenList = Array.from({ length: uniqueCount }, () => []);
  const edgeSeen = new Set();
  let edgeLenSum = 0;
  let edgeCount = 0;

  const link = (a, b) => {
    if (a === b) return;
    const lo = a < b ? a : b;
    const hi = a < b ? b : a;
    const ek = lo * uniqueCount + hi;
    if (edgeSeen.has(ek)) return;
    edgeSeen.add(ek);
    const len = Math.hypot(
      pos[hi * 3] - pos[lo * 3],
      pos[hi * 3 + 1] - pos[lo * 3 + 1],
      pos[hi * 3 + 2] - pos[lo * 3 + 2],
    );
    neighbors[lo].push(hi);
    edgeLenList[lo].push(len);
    neighbors[hi].push(lo);
    edgeLenList[hi].push(len);
    edgeLenSum += len;
    edgeCount += 1;
  };

  for (let t = 0; t < triIndices.length; t += 3) {
    const a = rawToUnique[triIndices[t]];
    const b = rawToUnique[triIndices[t + 1]];
    const c = rawToUnique[triIndices[t + 2]];
    link(a, b);
    link(b, c);
    link(c, a);
  }

  const segs = buildBoneSegments(joints);
  const pelvisY = joints[BONE_INDEX.Bip01_Pelvis][1];
  const spine2Y = joints[BONE_INDEX.Bip01_Spine2][1];
  const neckY = joints[BONE_INDEX.Bip01_Neck][1];
  const shoulderX = Math.abs(joints[BONE_INDEX.Bip01_L_UpperArm][0]);
  const elbowX = Math.abs(joints[BONE_INDEX.Bip01_L_Forearm][0]);
  const kneeY = joints[BONE_INDEX.Bip01_L_Calf][1];
  const ankleY = joints[BONE_INDEX.Bip01_L_Foot][1];
  const toeZ = joints[BONE_INDEX.Bip01_L_Toe0][2];
  const crotchY = options.crotchY ?? (pelvisY - 0.08);

  const lHandIdx = BONE_INDEX.Bip01_L_Hand;
  const rHandIdx = BONE_INDEX.Bip01_R_Hand;
  const lForeIdx = BONE_INDEX.Bip01_L_Forearm;
  const rForeIdx = BONE_INDEX.Bip01_R_Forearm;

  // Step 1: Multi-source geodesic Dijkstra from strict high-confidence per-bone seed sets.
  // Because geodesic shortest paths follow the mesh surface, arms never bleed into hips/thighs
  // and left/right legs never bleed across the inner-thigh air gap!
  const bestDist = new Float32Array(uniqueCount).fill(Infinity);
  const owner = new Int16Array(uniqueCount).fill(-1);
  const heap = new MinHeap();

  const trySeed = (u, boneId, dist) => {
    if (dist < bestDist[u]) {
      bestDist[u] = dist;
      owner[u] = boneId;
      heap.push(dist, u);
    }
  };

  for (let u = 0; u < uniqueCount; u++) {
    const x = pos[u * 3];
    const y = pos[u * 3 + 1];
    const z = pos[u * 3 + 2];
    const ax = Math.abs(x);

    const dHand = x >= 0
      ? distPointToSegment(x, y, z, segs[lHandIdx][0], segs[lHandIdx][1])
      : distPointToSegment(x, y, z, segs[rHandIdx][0], segs[rHandIdx][1]);
    const dFore = x >= 0
      ? distPointToSegment(x, y, z, segs[lForeIdx][0], segs[lForeIdx][1])
      : distPointToSegment(x, y, z, segs[rForeIdx][0], segs[rForeIdx][1]);
    const armDist = Math.min(dHand, dFore);

    for (let b = 0; b < HUMAN3D_BONES.length; b++) {
      const def = HUMAN3D_BONES[b];
      if (def.side !== 0 && x * def.side < 0.008) continue;

      const d = distPointToSegment(x, y, z, segs[b][0], segs[b][1]);
      let eligible = false;

      if (def.branch === 'core') {
        if (b === BONE_INDEX.Bip01_Head) {
          eligible = y > neckY + 0.04 && ax < 0.14 && d < 0.14;
        } else if (b === BONE_INDEX.Bip01_Neck) {
          eligible = y > spine2Y + 0.10 && y <= neckY + 0.06 && ax < 0.095 && d < 0.095;
        } else if (b === BONE_INDEX.Bip01_Pelvis) {
          eligible = y >= crotchY - 0.015 && y < pelvisY + 0.14 && ax < shoulderX * 0.92 && d < 0.17 && d < armDist * 1.15;
        } else {
          // Spine, Spine1, Spine2
          eligible = y > pelvisY + 0.04 && y < neckY + 0.02 && ax < shoulderX * 0.85 && d < 0.18 && d < armDist;
        }
      } else if (def.branch === 'L_arm' || def.branch === 'R_arm') {
        if (b === BONE_INDEX.Bip01_L_Clavicle || b === BONE_INDEX.Bip01_R_Clavicle) {
          eligible = ax > 0.035 && ax < shoulderX * 0.98 && y > spine2Y - 0.02 && y < neckY + 0.04 && d < 0.09;
        } else if (b === BONE_INDEX.Bip01_L_UpperArm || b === BONE_INDEX.Bip01_R_UpperArm) {
          eligible = ax > shoulderX * 0.92 && y > joints[BONE_INDEX.Bip01_L_Forearm][1] - 0.04 && d < 0.095;
        } else if (b === BONE_INDEX.Bip01_L_Forearm || b === BONE_INDEX.Bip01_R_Forearm) {
          eligible = ax > shoulderX * 0.98 && y > joints[BONE_INDEX.Bip01_L_Hand][1] - 0.04 && d < 0.085;
        } else {
          // Hand
          eligible = ax > elbowX * 0.88 && y > pelvisY - 0.18 && d < 0.095;
        }
      } else {
        // L_leg / R_leg
        if (b === BONE_INDEX.Bip01_L_Thigh || b === BONE_INDEX.Bip01_R_Thigh) {
          eligible = y < pelvisY - 0.015 && y > kneeY + 0.025 && d < 0.125 && d < armDist;
        } else if (b === BONE_INDEX.Bip01_L_Calf || b === BONE_INDEX.Bip01_R_Calf) {
          eligible = y < kneeY - 0.015 && y > ankleY + 0.02 && d < 0.105;
        } else if (b === BONE_INDEX.Bip01_L_Foot || b === BONE_INDEX.Bip01_R_Foot) {
          eligible = y < ankleY + 0.04 && z < toeZ - 0.008 && d < 0.10;
        } else {
          // Toe0
          eligible = y < ankleY + 0.015 && z >= toeZ - 0.008 && d < 0.095;
        }
      }

      if (eligible) {
        trySeed(u, b, d);
      }
    }
  }

  // Propagate geodesic ownership along the welded surface mesh
  while (heap.size > 0) {
    const [curD, u] = heap.pop();
    if (curD > bestDist[u] + 1e-7) continue;
    const b = owner[u];
    const nbs = neighbors[u];
    const lens = edgeLenList[u];
    for (let i = 0; i < nbs.length; i++) {
      const nb = nbs[i];
      const nextD = curD + lens[i];
      if (nextD < bestDist[nb]) {
        bestDist[nb] = nextD;
        owner[nb] = b;
        heap.push(nextD, nb);
      }
    }
  }

  // Fallback for any isolated/disconnected vertex (e.g. stray floating mesh islands)
  for (let u = 0; u < uniqueCount; u++) {
    if (owner[u] >= 0) continue;
    const x = pos[u * 3], y = pos[u * 3 + 1], z = pos[u * 3 + 2];
    let bestB = 0;
    let bestD = Infinity;
    for (let b = 0; b < HUMAN3D_BONES.length; b++) {
      const def = HUMAN3D_BONES[b];
      if (def.side !== 0 && x * def.side < 0) continue;
      const d = distPointToSegment(x, y, z, segs[b][0], segs[b][1]);
      if (d < bestD) { bestD = d; bestB = b; }
    }
    owner[u] = bestB;
  }

  // Step 2: Geodesic Laplacian weight smoothing across the welded mesh graph.
  // Scale pass count to mean edge length so both ~3k and ~11k meshes get ~6 cm joint blends.
  const meanEdge = edgeCount > 0 ? edgeLenSum / edgeCount : 0.018;
  const smoothPasses = options.smoothPasses ?? Math.round(clamp(0.19 / Math.max(0.006, meanEdge), 7, 16));

  let curIdx = new Uint16Array(uniqueCount * 4);
  let curWt = new Float32Array(uniqueCount * 4);
  for (let u = 0; u < uniqueCount; u++) {
    curIdx[u * 4] = owner[u];
    curWt[u * 4] = 1;
  }

  const nextIdx = new Uint16Array(uniqueCount * 4);
  const nextWt = new Float32Array(uniqueCount * 4);
  const boneCount = HUMAN3D_BONES.length;
  const boneAccum = new Float32Array(boneCount);
  const touched = new Uint8Array(boneCount);
  const pelvisId = BONE_INDEX.Bip01_Pelvis;

  for (let pass = 0; pass < smoothPasses; pass++) {
    const alpha = 0.56;
    for (let u = 0; u < uniqueCount; u++) {
      const nbs = neighbors[u];
      const u4 = u * 4;
      if (nbs.length === 0) {
        nextIdx[u4] = curIdx[u4];
        nextIdx[u4 + 1] = curIdx[u4 + 1];
        nextIdx[u4 + 2] = curIdx[u4 + 2];
        nextIdx[u4 + 3] = curIdx[u4 + 3];
        nextWt[u4] = curWt[u4];
        nextWt[u4 + 1] = curWt[u4 + 1];
        nextWt[u4 + 2] = curWt[u4 + 2];
        nextWt[u4 + 3] = curWt[u4 + 3];
        continue;
      }

      const selfBranch = HUMAN3D_BONES[owner[u]].branch;
      let touchedCount = 0;

      for (let k = 0; k < 4; k++) {
        const w = curWt[u4 + k];
        if (w > 1e-6) {
          const b = curIdx[u4 + k];
          if (boneAccum[b] === 0) touched[touchedCount++] = b;
          boneAccum[b] += w * (1 - alpha);
        }
      }

      const nbShare = alpha / nbs.length;
      for (let i = 0; i < nbs.length; i++) {
        const nb4 = nbs[i] * 4;
        for (let k = 0; k < 4; k++) {
          const w = curWt[nb4 + k];
          if (w <= 1e-6) continue;
          let b = curIdx[nb4 + k];
          const bBranch = HUMAN3D_BONES[b].branch;
          // Prevent direct L_leg <-> R_leg cross-contamination across the perineum:
          // redirect opposite-leg spillover cleanly into Pelvis!
          if ((selfBranch === 'L_leg' && bBranch === 'R_leg') || (selfBranch === 'R_leg' && bBranch === 'L_leg')) {
            b = pelvisId;
          }
          if (boneAccum[b] === 0) touched[touchedCount++] = b;
          boneAccum[b] += w * nbShare;
        }
      }

      // Extract top-4 bone weights without heap allocations
      let b0 = owner[u], b1 = 0, b2 = 0, b3 = 0;
      let w0 = 0, w1 = 0, w2 = 0, w3 = 0;
      for (let t = 0; t < touchedCount; t++) {
        const b = touched[t];
        const w = boneAccum[b];
        boneAccum[b] = 0;
        if (w > w0) {
          w3 = w2; b3 = b2; w2 = w1; b2 = b1; w1 = w0; b1 = b0; w0 = w; b0 = b;
        } else if (w > w1) {
          w3 = w2; b3 = b2; w2 = w1; b2 = b1; w1 = w; b1 = b;
        } else if (w > w2) {
          w3 = w2; b3 = b2; w2 = w; b2 = b;
        } else if (w > w3) {
          w3 = w; b3 = b;
        }
      }

      const sum = w0 + w1 + w2 + w3;
      const invSum = sum > 1e-9 ? 1 / sum : 1;
      nextIdx[u4] = b0;
      nextIdx[u4 + 1] = w1 > 0 ? b1 : b0;
      nextIdx[u4 + 2] = w2 > 0 ? b2 : b0;
      nextIdx[u4 + 3] = w3 > 0 ? b3 : b0;
      nextWt[u4] = w0 * invSum;
      nextWt[u4 + 1] = w1 * invSum;
      nextWt[u4 + 2] = w2 * invSum;
      nextWt[u4 + 3] = w3 * invSum;
    }
    curIdx.set(nextIdx);
    curWt.set(nextWt);
  }

  // Center hinge transitions on the anatomical joint even where the sculpt has
  // uneven edge density. Keep mixed shoulder, hip, wrist and ankle weights intact.
  if (options.hingeBlendWidths) {
    for (const side of ['L', 'R']) {
      const jointId = name => BONE_INDEX['Bip01_' + side + '_' + name];
      for (const [upper, lower, tip, width] of [
        ['UpperArm', 'Forearm', 'Hand', options.hingeBlendWidths.elbow],
        ['Thigh', 'Calf', 'Foot', options.hingeBlendWidths.knee],
      ]) {
        const a = jointId(upper), b = jointId(lower);
        const pivot = joints[b];
        const axis = joints[jointId(tip)].map((v, k) => v - joints[a][k]);
        const length = Math.hypot(...axis);
        for (let u = 0; u < uniqueCount; u++) {
          if (owner[u] !== a && owner[u] !== b) continue;
          const i = u * 4;
          let pairWeight = 0, distal = 0;
          for (let k = i; k < i + 4; k++) {
            if (curIdx[k] === a || curIdx[k] === b) pairWeight += curWt[k];
            if (curIdx[k] === b) distal += curWt[k];
          }
          if (pairWeight < 0.99999) continue;
          const distance = axis.reduce((sum, v, k) => sum + v * (pos[u*3+k] - pivot[k]), 0) / length;
          const influence = clamp(2 - Math.abs(distance) / width, 0, 1);
          if (!influence) continue;
          const t = clamp(0.5 + distance / (2 * width), 0, 1);
          distal += influence * (t*t*(3-2*t) - distal);
          curIdx[i] = a;
          curIdx[i+1] = b;
          curWt[i] = 1 - distal;
          curWt[i+1] = distal;
          curWt[i+2] = curWt[i+3] = 0;
        }
      }
    }
  }

  if (options.anatomicalShoulders) {
    regularizeMaleShoulderWeights(pos, curIdx, curWt, boneAccum);
  }

  // Scatter welded weights back onto raw (UV-split) mesh vertices
  const skinIndex = new Uint16Array(rawCount * 4);
  const skinWeight = new Float32Array(rawCount * 4);
  for (let i = 0; i < rawCount; i++) {
    const u4 = rawToUnique[i] * 4;
    const r4 = i * 4;
    skinIndex[r4] = curIdx[u4];
    skinIndex[r4 + 1] = curIdx[u4 + 1];
    skinIndex[r4 + 2] = curIdx[u4 + 2];
    skinIndex[r4 + 3] = curIdx[u4 + 3];
    skinWeight[r4] = curWt[u4];
    skinWeight[r4 + 1] = curWt[u4 + 1];
    skinWeight[r4 + 2] = curWt[u4 + 2];
    skinWeight[r4 + 3] = curWt[u4 + 3];
  }

  return {
    skinIndex,
    skinWeight,
    owner,
    uniqueCount,
    smoothPasses,
    meanEdge,
  };
}

function smoothstep01(t) {
  const x = clamp(t, 0, 1);
  return x * x * (3 - 2 * x);
}

function smoothRange(a, b, value) {
  return smoothstep01((value - a) / (b - a));
}

// The male sculpt has a narrow axilla and wide pecs/lats. A surface-distance blend
// alone weights much of the ribcage to the humerus through the axillary folds.
function regularizeMaleShoulderWeights(positions, indices, weights, blend) {
  const ribs = BONE_INDEX.Bip01_Spine1;
  const chest = BONE_INDEX.Bip01_Spine2;
  for (let i = 0; i < positions.length / 3; i++) {
    const x = positions[i * 3];
    const y = positions[i * 3 + 1];
    const ax = Math.abs(x);
    const armFade = 0.176 + 0.055 * smoothRange(1.42, 1.56, y);
    const influence = smoothRange(1.19, 1.30, y) * (1 - smoothRange(1.625, 1.70, y))
      * smoothRange(0.020, 0.065, ax) * (1 - smoothRange(armFade, armFade + 0.040, ax));
    if (!influence) continue;

    const clavicle = x > 0 ? BONE_INDEX.Bip01_L_Clavicle : BONE_INDEX.Bip01_R_Clavicle;
    const arm = x > 0 ? BONE_INDEX.Bip01_L_UpperArm : BONE_INDEX.Bip01_R_UpperArm;
    blend.fill(0);
    const offset = i * 4;
    for (let k = offset; k < offset + 4; k++) {
      blend[indices[k]] += weights[k];
    }

    const armAttachment = smoothRange(0.150, 0.230, ax);
    const shoulderCap = smoothRange(1.46, 1.57, y);
    const axilla = smoothRange(1.39, 1.49, y);
    const humerus = blend[arm];
    const retained = Math.max(
      smoothRange(0.60, 0.89, humerus),
      armAttachment * (0.62 + 0.38 * shoulderCap),
    );
    const released = humerus * (1 - retained) * influence;
    const girdle = smoothRange(0.037, 0.178, ax) * axilla;
    const ribcage = released * (1 - girdle);
    const upperChest = smoothRange(1.34, 1.56, y);
    blend[arm] -= released;
    blend[clavicle] += released * girdle;
    blend[chest] += ribcage * upperChest;
    blend[ribs] += ribcage * (1 - upperChest);
    let total = 0;
    for (let k = offset; k < offset + 4; k++) {
      let strongest = 0;
      for (let bone = 1; bone < blend.length; bone++) {
        if (blend[bone] > blend[strongest]) strongest = bone;
      }
      indices[k] = strongest;
      weights[k] = blend[strongest];
      total += blend[strongest];
      blend[strongest] = 0;
    }
    for (let k = offset; k < offset + 4; k++) weights[k] /= total;
  }
}

// Sculpt in bind space so the folds follow the ribs, shoulder girdle and arm
// through the same skinning pass as the rest of the mesh.
export function createMaleUpperBodyCorrective({ restPos, restNorm }) {
  const surface = [];
  const lobe = (x, y) => Math.max(0, 1 - x * x - y * y) ** 2;
  for (let i = 0; i < restPos.length; i += 3) {
    const x = restPos[i];
    const ax = Math.abs(x);
    const y = restPos[i + 1];
    const z = restPos[i + 2];
    if (y < 1.29 || y > 1.67 || ax > 0.31) continue;

    const anterior = smoothRange(0.035, 0.105, z);
    const posterior = 1 - smoothRange(-0.100, -0.055, z);
    const pec = anterior * lobe((ax - 0.106) / 0.092, (y - 1.482 - 0.30 * (ax - 0.106)) / 0.061);
    const scapula = posterior * lobe((ax - 0.114) / 0.088, (y - 1.514 - 0.32 * (ax - 0.114)) / 0.075);
    const trapezius = posterior * lobe((ax - 0.089) / 0.080, (y - 1.606 + 0.57 * (ax - 0.089)) / 0.049);
    const latFold = posterior * lobe((ax - 0.154) / 0.054, (y - 1.440 - 0.80 * (ax - 0.154)) / 0.077);
    const deltoid = lobe((ax - 0.231) / 0.070, (y - 1.566 + 0.50 * (ax - 0.231)) / 0.090);
    const depth = 0.004 * pec + 0.003 * scapula + 0.004 * trapezius + 0.003 * deltoid;
    const raised = 0.004 * pec + 0.003 * scapula + 0.005 * latFold + 0.004 * deltoid;
    if (depth || raised) surface.push({ i, depth, raised, left: x > 0 });
  }

  return (positions, leftDirectionY, rightDirectionY) => {
    const leftLift = smoothRange(-0.72, 0.60, leftDirectionY);
    const rightLift = smoothRange(-0.72, 0.60, rightDirectionY);
    for (const { i, depth, raised, left } of surface) {
      const offset = depth + raised * (left ? leftLift : rightLift);
      positions[i] += offset * restNorm[i];
      positions[i + 1] += offset * restNorm[i + 1];
      positions[i + 2] += offset * restNorm[i + 2];
    }
  };
}

// ---------------------------------------------------------------------------
// 3. Surgical Neck-Seam Grafting (Combine Marta Head + Human3D Female Body)
// ---------------------------------------------------------------------------

// Extract the highest open boundary loop (the neck opening on headless FemaleCharBaseMesh),
// optionally gently normalizing its top 2.5 cm taper so it meets a real head cleanly without pinching.
export function extractNeckRimContour(positions, faces, expandFactor = 1.0) {
  const directed = new Set();
  for (let fi = 0; fi < faces.length; fi++) {
    const f = faces[fi];
    for (let i = 0; i < f.length; i++) {
      directed.add(`${f[i]},${f[(i + 1) % f.length]}`);
    }
  }

  const nextBoundary = new Map();
  for (const key of directed) {
    const [aStr, bStr] = key.split(',');
    const a = Number(aStr), b = Number(bStr);
    if (!directed.has(`${b},${a}`)) {
      nextBoundary.set(a, b);
    }
  }

  const loops = [];
  const visited = new Set();
  for (const start of nextBoundary.keys()) {
    if (visited.has(start)) continue;
    const loop = [];
    let cur = start;
    while (cur !== undefined && !visited.has(cur)) {
      visited.add(cur);
      loop.push(cur);
      cur = nextBoundary.get(cur);
    }
    if (loop.length >= 3) loops.push(loop);
  }
  if (loops.length === 0) return null;

  // Pick the highest loop by mean Y (the neck opening)
  let bestLoop = loops[0];
  let bestY = -Infinity;
  for (const loop of loops) {
    let sy = 0;
    for (const vi of loop) sy += positions[vi * 3 + 1];
    const my = sy / loop.length;
    if (my > bestY) {
      bestY = my;
      bestLoop = loop;
    }
  }

  let minX = Infinity, maxX = -Infinity;
  let minZ = Infinity, maxZ = -Infinity;
  let sumY = 0;
  for (const vi of bestLoop) {
    const x = positions[vi * 3];
    const y = positions[vi * 3 + 1];
    const z = positions[vi * 3 + 2];
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
    sumY += y;
  }
  const cx = 0.5 * (minX + maxX);
  const cy = sumY / bestLoop.length;
  const cz = 0.5 * (minZ + maxZ);

  // Gently widen the narrow upper-neck taper on the body stub so the combined neck silhouette
  // stays graceful and anatomical rather than pinched below the jawline.
  const outPos = expandFactor !== 1.0 ? new Float32Array(positions) : positions;
  if (expandFactor !== 1.0) {
    const count = outPos.length / 3;
    const bandLo = cy - 0.028;
    for (let i = 0; i < count; i++) {
      const x = outPos[i * 3];
      const y = outPos[i * 3 + 1];
      const z = outPos[i * 3 + 2];
      if (y <= bandLo) continue;
      const dx = x - cx;
      const dz = z - cz;
      const r = Math.hypot(dx, dz);
      if (r > 0.085) continue;
      const tY = smoothstep01((y - bandLo) / (cy - bandLo + 0.008));
      const tR = 1 - smoothstep01((r - 0.048) / 0.036);
      const scale = 1 + (expandFactor - 1) * tY * tR;
      outPos[i * 3] = cx + dx * scale;
      outPos[i * 3 + 2] = cz + dz * scale;
    }
  }

  const samples = bestLoop.map((vi) => {
    const x = outPos[vi * 3];
    const y = outPos[vi * 3 + 1];
    const z = outPos[vi * 3 + 2];
    const dx = x - cx;
    const dz = z - cz;
    return {
      vi,
      theta: Math.atan2(dx, dz),
      r: Math.hypot(dx, dz),
      y,
    };
  });
  samples.sort((a, b) => a.theta - b.theta);

  // Periodic piecewise-linear sampler around the neck axis
  function sampleAtAngle(theta) {
    const n = samples.length;
    if (n === 0) return { r: 0.04, y: cy };
    // Wrap theta into [-PI, PI]
    let a = theta;
    while (a > Math.PI) a -= Math.PI * 2;
    while (a < -Math.PI) a += Math.PI * 2;

    for (let i = 0; i < n; i++) {
      const s0 = samples[i];
      const s1 = samples[(i + 1) % n];
      let t0 = s0.theta;
      let t1 = s1.theta;
      if (i === n - 1) t1 += Math.PI * 2;
      let qa = a;
      if (qa < t0 && i === n - 1) qa += Math.PI * 2;
      if (qa >= t0 && qa <= t1) {
        const u = t1 > t0 + 1e-8 ? (qa - t0) / (t1 - t0) : 0;
        return {
          r: s0.r + (s1.r - s0.r) * u,
          y: s0.y + (s1.y - s0.y) * u,
        };
      }
    }
    return { r: samples[0].r, y: samples[0].y };
  }

  let rx = 0, rz = 0;
  for (const vi of bestLoop) {
    rx = Math.max(rx, Math.abs(outPos[vi * 3] - cx));
    rz = Math.max(rz, Math.abs(outPos[vi * 3 + 2] - cz));
  }

  return {
    positions: outPos,
    loopIndices: bestLoop,
    center: [cx, cy, cz],
    rx,
    rz,
    samples,
    sampleAtAngle,
  };
}

// Clip a triangulated mesh cleanly along an oblique plane `y >= cutY0 + cutSlopeZ * (z - cutRefZ)`.
// Splits straddling triangles along exact intersection points with interpolated normals & UVs,
// producing a razor-sharp circular neck boundary with zero chest/collar remnants.
export function clipMeshAboveNeckPlane(positions, normals, uvs, indices, cutY0, cutRefZ, cutSlopeZ) {
  const nV = positions.length / 3;
  const signedDist = (x, y, z) => y - (cutY0 + cutSlopeZ * (z - cutRefZ));

  const outPos = [];
  const outNorm = [];
  const outUv = [];
  const outIdx = [];
  const isCutRim = [];

  const oldToNew = new Int32Array(nV).fill(-1);
  const edgeMidCache = new Map();

  const copyVert = (v) => {
    let nv = oldToNew[v];
    if (nv >= 0) return nv;
    nv = outPos.length / 3;
    oldToNew[v] = nv;
    outPos.push(positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2]);
    if (normals) {
      outNorm.push(normals[v * 3], normals[v * 3 + 1], normals[v * 3 + 2]);
    } else {
      outNorm.push(0, 1, 0);
    }
    if (uvs) {
      outUv.push(uvs[v * 2], uvs[v * 2 + 1]);
    } else {
      outUv.push(0, 0);
    }
    const d = signedDist(positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2]);
    isCutRim.push(d <= 1e-4 ? 1 : 0);
    return nv;
  };

  const interpEdge = (a, b, da, db) => {
    const lo = a < b ? a : b;
    const hi = a < b ? b : a;
    const key = `${lo}_${hi}`;
    const cached = edgeMidCache.get(key);
    if (cached !== undefined) return cached;

    const denom = da - db;
    const t = Math.abs(denom) > 1e-9 ? clamp(da / denom, 0, 1) : 0.5;
    const nv = outPos.length / 3;
    outPos.push(
      positions[a * 3] + (positions[b * 3] - positions[a * 3]) * t,
      positions[a * 3 + 1] + (positions[b * 3 + 1] - positions[a * 3 + 1]) * t,
      positions[a * 3 + 2] + (positions[b * 3 + 2] - positions[a * 3 + 2]) * t,
    );
    if (normals) {
      let nx = normals[a * 3] + (normals[b * 3] - normals[a * 3]) * t;
      let ny = normals[a * 3 + 1] + (normals[b * 3 + 1] - normals[a * 3 + 1]) * t;
      let nz = normals[a * 3 + 2] + (normals[b * 3 + 2] - normals[a * 3 + 2]) * t;
      const len = Math.hypot(nx, ny, nz) || 1;
      outNorm.push(nx / len, ny / len, nz / len);
    } else {
      outNorm.push(0, 1, 0);
    }
    if (uvs) {
      outUv.push(
        uvs[a * 2] + (uvs[b * 2] - uvs[a * 2]) * t,
        uvs[a * 2 + 1] + (uvs[b * 2 + 1] - uvs[a * 2 + 1]) * t,
      );
    } else {
      outUv.push(0, 0);
    }
    isCutRim.push(1);
    edgeMidCache.set(key, nv);
    return nv;
  };

  const triCount = indices ? indices.length : nV;
  for (let i = 0; i < triCount; i += 3) {
    const i0 = indices ? indices[i] : i;
    const i1 = indices ? indices[i + 1] : i + 1;
    const i2 = indices ? indices[i + 2] : i + 2;

    const d0 = signedDist(positions[i0 * 3], positions[i0 * 3 + 1], positions[i0 * 3 + 2]);
    const d1 = signedDist(positions[i1 * 3], positions[i1 * 3 + 1], positions[i1 * 3 + 2]);
    const d2 = signedDist(positions[i2 * 3], positions[i2 * 3 + 1], positions[i2 * 3 + 2]);

    const in0 = d0 >= 0;
    const in1 = d1 >= 0;
    const in2 = d2 >= 0;
    const insideCount = (in0 ? 1 : 0) + (in1 ? 1 : 0) + (in2 ? 1 : 0);

    if (insideCount === 0) continue;
    if (insideCount === 3) {
      outIdx.push(copyVert(i0), copyVert(i1), copyVert(i2));
    } else if (insideCount === 1) {
      // Rotate so vertex a is the sole inside vertex
      let a = i0, b = i1, c = i2, da = d0, db = d1, dc = d2;
      if (in1) { a = i1; b = i2; c = i0; da = d1; db = d2; dc = d0; }
      else if (in2) { a = i2; b = i0; c = i1; da = d2; db = d0; dc = d1; }
      const na = copyVert(a);
      const ab = interpEdge(a, b, da, db);
      const ac = interpEdge(a, c, da, dc);
      outIdx.push(na, ab, ac);
    } else {
      // Rotate so vertex c is the sole outside vertex (a, b are inside)
      let a = i0, b = i1, c = i2, da = d0, db = d1, dc = d2;
      if (!in0) { a = i1; b = i2; c = i0; da = d1; db = d2; dc = d0; }
      else if (!in1) { a = i2; b = i0; c = i1; da = d2; db = d0; dc = d1; }
      const na = copyVert(a);
      const nb = copyVert(b);
      const ac = interpEdge(a, c, da, dc);
      const bc = interpEdge(b, c, db, dc);
      outIdx.push(na, nb, bc, na, bc, ac);
    }
  }

  return {
    positions: new Float32Array(outPos),
    normals: new Float32Array(outNorm),
    uvs: new Float32Array(outUv),
    indices: new Uint32Array(outIdx),
    isCutRim: new Uint8Array(isCutRim),
  };
}

// Compute rigid scale + offset that aligns Marta's clipped neck base onto the body's neck rim,
// then smoothly conforms Marta's lower neck cylinder onto the body's exact rim contour while
// leaving her jaw, face, eyes, and hair 100% undistorted, and generates seam-locked Bip01 skin weights.
export function graftHeadMeshOntoNeck(clippedHead, rimContour, graftConfig, neckJointY, headJointY) {
  const { positions, normals, uvs, indices, isCutRim } = clippedHead;
  const nV = positions.length / 3;

  // 1. Measure Marta's clipped bottom neck loop center
  let minX = Infinity, maxX = -Infinity;
  let minZ = Infinity, maxZ = -Infinity;
  let sumY = 0, rimN = 0;
  for (let i = 0; i < nV; i++) {
    if (!isCutRim[i]) continue;
    const x = positions[i * 3];
    const y = positions[i * 3 + 1];
    const z = positions[i * 3 + 2];
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
    sumY += y;
    rimN += 1;
  }
  const mCx = rimN > 0 ? 0.5 * (minX + maxX) : 0;
  const mCy = rimN > 0 ? sumY / rimN : graftConfig.cutY0;
  const mCz = rimN > 0 ? 0.5 * (minZ + maxZ) : graftConfig.cutRefZ;

  const s = graftConfig.headScale ?? 0.98;
  const [bCx, bCy, bCz] = rimContour.center;
  const offset = [
    bCx - mCx * s,
    bCy + (graftConfig.verticalOffset ?? 0.004) - mCy * s,
    bCz + (graftConfig.forwardOffset ?? 0.002) - mCz * s,
  ];

  const outPos = new Float32Array(nV * 3);
  const outNorm = new Float32Array(normals);
  const blendHeight = graftConfig.blendHeight ?? 0.032;

  const neckIdx = BONE_INDEX.Bip01_Neck;
  const headIdx = BONE_INDEX.Bip01_Head;
  const skinIndex = new Uint16Array(nV * 4);
  const skinWeight = new Float32Array(nV * 4);

  const rimYMin = rimContour.center[1] - 0.02;
  const headBlendSpan = Math.max(0.035, (headJointY ?? (bCy + 0.048)) - bCy);

  for (let i = 0; i < nV; i++) {
    let x = positions[i * 3] * s + offset[0];
    let y = positions[i * 3 + 1] * s + offset[1];
    let z = positions[i * 3 + 2] * s + offset[2];

    const dx = x - bCx;
    const dz = z - bCz;
    const theta = Math.atan2(dx, dz);
    const rim = rimContour.sampleAtAngle(theta);
    const heightAboveRim = y - rim.y;

    // Smooth C1 conformance strictly in the lower neck column (below chin/jawline).
    // Guard against pulling forward chin vertices by fading out when z projects past the anterior neck wall.
    if (isCutRim[i] || (heightAboveRim < blendHeight && y > rimYMin - 0.02)) {
      const chinGuard = 1 - smoothstep01((dz - (rim.r + 0.012)) / 0.018);
      const t = isCutRim[i] ? 0 : clamp(heightAboveRim / blendHeight, 0, 1);
      const w = (isCutRim[i] ? 1 : (1 - smoothstep01(t)) * chinGuard);
      if (w > 1e-6) {
        const rCur = Math.hypot(dx, dz);
        const rTarget = rim.r + 0.0004;
        if (rCur > 1e-5) {
          const rNew = rCur + (rTarget - rCur) * w;
          const k = rNew / rCur;
          x = bCx + dx * k;
          z = bCz + dz * k;
        }
        // Tuck the bottom rim by ~1 mm flush onto the body's sloped rim so no gap ever appears
        const yTarget = rim.y - 0.0012;
        y = y + (yTarget - y) * w;
      }
    }

    outPos[i * 3] = x;
    outPos[i * 3 + 1] = y;
    outPos[i * 3 + 2] = z;

    // Seam-locked Bip01 skinning:
    // At the exact cut rim (heightAboveRim <= 0.002), pin 100% to Bip01_Neck so DQS (body)
    // and LBS (head) evaluate the EXACT same rigid bone matrix -> zero seam cracking under any pose!
    // Transition smoothly to 100% Bip01_Head up through the neck column to the skull/jaw pivot.
    let wHead = 1;
    if (isCutRim[i] || heightAboveRim <= 0.002) {
      wHead = 0;
    } else if (heightAboveRim < headBlendSpan) {
      wHead = smoothstep01((heightAboveRim - 0.002) / (headBlendSpan - 0.002));
    }
    const wNeck = 1 - wHead;

    const i4 = i * 4;
    if (wHead >= 0.999) {
      skinIndex[i4] = headIdx;
      skinWeight[i4] = 1;
    } else if (wNeck >= 0.999) {
      skinIndex[i4] = neckIdx;
      skinWeight[i4] = 1;
    } else {
      skinIndex[i4] = headIdx;
      skinIndex[i4 + 1] = neckIdx;
      skinWeight[i4] = wHead;
      skinWeight[i4 + 1] = wNeck;
    }
  }

  return {
    positions: outPos,
    normals: outNorm,
    uvs,
    indices,
    skinIndex,
    skinWeight,
    transform: { scale: s, offset },
  };
}

// Transform rigid head attachments (e.g. Marta's opacity hair/eyelash mesh) using the exact
// same rigid scale + offset returned by `graftHeadMeshOntoNeck`, skinned 100% to Bip01_Head.
export function transformHeadAttachment(positions, transform) {
  const { scale, offset } = transform;
  const out = new Float32Array(positions.length);
  for (let i = 0; i < positions.length; i += 3) {
    out[i] = positions[i] * scale + offset[0];
    out[i + 1] = positions[i + 1] * scale + offset[1];
    out[i + 2] = positions[i + 2] * scale + offset[2];
  }
  return out;
}

// Pin the body's neck rim vertices 100% to Bip01_Neck so body (DQS) and grafted head (LBS)
// share an identical single-bone rigid transform right on the seam ring.
export function lockNeckRimSkinWeights(skinIndex, skinWeight, rimLoopIndices) {
  const neckIdx = BONE_INDEX.Bip01_Neck;
  for (let k = 0; k < rimLoopIndices.length; k++) {
    const i4 = rimLoopIndices[k] * 4;
    skinIndex[i4] = neckIdx;
    skinIndex[i4 + 1] = neckIdx;
    skinIndex[i4 + 2] = neckIdx;
    skinIndex[i4 + 3] = neckIdx;
    skinWeight[i4] = 1;
    skinWeight[i4 + 1] = 0;
    skinWeight[i4 + 2] = 0;
    skinWeight[i4 + 3] = 0;
  }
}
