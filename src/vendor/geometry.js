// Dependency-free mesh helpers shared by the body, hair and wardrobe generators.
// Meshes are plain objects: { positions: Float32Array, indices: Uint32Array, ... }.

export const clamp = (x, lo, hi) => (x < lo ? lo : x > hi ? hi : x);
export const smoothstep = (a, b, x) => {
  const t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};
export const lerp = (a, b, t) => a + (b - a) * t;

// Seeded PRNG (mulberry32) so a seed always rebuilds the same character.
export function rng(seed) {
  let s = (seed >>> 0) || 1;
  const next = () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  next.range = (a, b) => a + (b - a) * next();
  next.pick = (list) => list[Math.floor(next() * list.length) % list.length];
  next.normal = () => {
    const u = Math.max(1e-9, next());
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * next());
  };
  next.chance = (p) => next() < p;
  return next;
}

// Cheap deterministic 3D value noise used for texture and shape detail.
function hash3(x, y, z) {
  let h = Math.imul(x, 374761393) ^ Math.imul(y, 668265263) ^ Math.imul(z, 2147483647);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}
export function noise3(x, y, z) {
  const xi = Math.floor(x), yi = Math.floor(y), zi = Math.floor(z);
  const xf = x - xi, yf = y - yi, zf = z - zi;
  const u = xf * xf * (3 - 2 * xf), v = yf * yf * (3 - 2 * yf), w = zf * zf * (3 - 2 * zf);
  const c = (dx, dy, dz) => hash3(xi + dx, yi + dy, zi + dz);
  const x00 = lerp(c(0, 0, 0), c(1, 0, 0), u), x10 = lerp(c(0, 1, 0), c(1, 1, 0), u);
  const x01 = lerp(c(0, 0, 1), c(1, 0, 1), u), x11 = lerp(c(0, 1, 1), c(1, 1, 1), u);
  return lerp(lerp(x00, x10, v), lerp(x01, x11, v), w);
}
export function fbm3(x, y, z, octaves = 4) {
  let sum = 0, amp = 0.5, f = 1, norm = 0;
  for (let i = 0; i < octaves; i++) {
    sum += amp * noise3(x * f, y * f, z * f);
    norm += amp;
    amp *= 0.5;
    f *= 2.03;
  }
  return sum / norm;
}

// Merge vertices that share a position. Returns new arrays plus old->new map.
export function weld(positions, indices, quant = 1e5) {
  const n = positions.length / 3;
  const map = new Int32Array(n);
  const keys = new Map();
  const out = [];
  for (let i = 0; i < n; i++) {
    const k = `${Math.round(positions[i * 3] * quant)},${Math.round(positions[i * 3 + 1] * quant)},${Math.round(positions[i * 3 + 2] * quant)}`;
    let id = keys.get(k);
    if (id === undefined) {
      id = out.length / 3;
      keys.set(k, id);
      out.push(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]);
    }
    map[i] = id;
  }
  const idx = new Uint32Array(indices.length);
  let m = 0;
  for (let t = 0; t < indices.length; t += 3) {
    const a = map[indices[t]], b = map[indices[t + 1]], c = map[indices[t + 2]];
    if (a === b || b === c || a === c) continue;
    idx[m++] = a; idx[m++] = b; idx[m++] = c;
  }
  return { positions: new Float32Array(out), indices: idx.slice(0, m), map };
}

// Compressed vertex adjacency (zero Set allocations, identical insertion order).
export function adjacency(nV, indices) {
  const rawOff = new Int32Array(nV + 1);
  for (let t = 0; t < indices.length; t += 3) {
    rawOff[indices[t] + 1] += 2;
    rawOff[indices[t + 1] + 1] += 2;
    rawOff[indices[t + 2] + 1] += 2;
  }
  for (let i = 0; i < nV; i++) rawOff[i + 1] += rawOff[i];
  const fill = rawOff.slice();
  const rawList = new Int32Array(rawOff[nV]);
  for (let t = 0; t < indices.length; t += 3) {
    const a = indices[t], b = indices[t + 1], c = indices[t + 2];
    let ka = fill[a]; rawList[ka] = b; rawList[ka + 1] = c; fill[a] = ka + 2;
    let kb = fill[b]; rawList[kb] = a; rawList[kb + 1] = c; fill[b] = kb + 2;
    let kc = fill[c]; rawList[kc] = a; rawList[kc + 1] = b; fill[c] = kc + 2;
  }
  const stamp = new Int32Array(nV);
  const offsets = new Int32Array(nV + 1);
  let write = 0;
  for (let i = 0; i < nV; i++) {
    offsets[i] = write;
    const mark = i + 1, end = rawOff[i + 1];
    for (let k = rawOff[i]; k < end; k++) {
      const j = rawList[k];
      if (stamp[j] !== mark) {
        stamp[j] = mark;
        rawList[write++] = j;
      }
    }
  }
  offsets[nV] = write;
  return { offsets, list: rawList.subarray(0, write) };
}

export function computeNormals(positions, indices, out = null) {
  const n = out || new Float32Array(positions.length);
  n.fill(0);
  for (let t = 0; t < indices.length; t += 3) {
    const a = indices[t] * 3, b = indices[t + 1] * 3, c = indices[t + 2] * 3;
    const ax = positions[a], ay = positions[a + 1], az = positions[a + 2];
    const e1x = positions[b] - ax, e1y = positions[b + 1] - ay, e1z = positions[b + 2] - az;
    const e2x = positions[c] - ax, e2y = positions[c + 1] - ay, e2z = positions[c + 2] - az;
    const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
    n[a] += nx; n[a + 1] += ny; n[a + 2] += nz;
    n[b] += nx; n[b + 1] += ny; n[b + 2] += nz;
    n[c] += nx; n[c + 1] += ny; n[c + 2] += nz;
  }
  for (let i = 0; i < n.length; i += 3) {
    const x = n[i], y = n[i + 1], z = n[i + 2];
    const l = Math.sqrt(x * x + y * y + z * z) || 1;
    n[i] = x / l; n[i + 1] = y / l; n[i + 2] = z / l;
  }
  return n;
}

export function smoothScalar(values, adj, iterations = 4, lambda = 0.5) {
  let a = values, b = new Float32Array(values.length);
  for (let it = 0; it < iterations; it++) {
    for (let i = 0; i < a.length; i++) {
      const s = adj.offsets[i], e = adj.offsets[i + 1];
      if (e === s) { b[i] = a[i]; continue; }
      let sum = 0;
      for (let k = s; k < e; k++) sum += a[adj.list[k]];
      b[i] = a[i] + lambda * (sum / (e - s) - a[i]);
    }
    [a, b] = [b, a];
  }
  if (a !== values) values.set(a);
  return values;
}

// Laplacian smoothing of positions; `weight` (optional per-vertex 0..1) scales the step.
export function smoothPositions(pos, adj, iterations, lambda = 0.5, weight = null) {
  const tmp = new Float32Array(pos.length);
  for (let it = 0; it < iterations; it++) {
    for (let i = 0; i < pos.length / 3; i++) {
      const s = adj.offsets[i], e = adj.offsets[i + 1];
      const w = (weight ? weight[i] : 1) * lambda;
      if (e === s || w === 0) {
        tmp[i * 3] = pos[i * 3]; tmp[i * 3 + 1] = pos[i * 3 + 1]; tmp[i * 3 + 2] = pos[i * 3 + 2];
        continue;
      }
      let x = 0, y = 0, z = 0;
      for (let k = s; k < e; k++) {
        const j = adj.list[k] * 3;
        x += pos[j]; y += pos[j + 1]; z += pos[j + 2];
      }
      const inv = 1 / (e - s);
      tmp[i * 3] = pos[i * 3] + w * (x * inv - pos[i * 3]);
      tmp[i * 3 + 1] = pos[i * 3 + 1] + w * (y * inv - pos[i * 3 + 1]);
      tmp[i * 3 + 2] = pos[i * 3 + 2] + w * (z * inv - pos[i * 3 + 2]);
    }
    pos.set(tmp);
  }
  return pos;
}

export function connectedComponents(nV, adj) {
  const comp = new Int32Array(nV).fill(-1);
  let count = 0;
  const stack = [];
  for (let i = 0; i < nV; i++) {
    if (comp[i] >= 0) continue;
    comp[i] = count;
    stack.push(i);
    while (stack.length) {
      const v = stack.pop();
      for (let k = adj.offsets[v]; k < adj.offsets[v + 1]; k++) {
        const u = adj.list[k];
        if (comp[u] < 0) { comp[u] = count; stack.push(u); }
      }
    }
    count++;
  }
  return { comp, count };
}

// Vertices on open boundary edges.
export function boundaryVertices(nV, indices) {
  const edges = new Map();
  const key = (a, b) => (a < b ? a * nV + b : b * nV + a);
  for (let t = 0; t < indices.length; t += 3) {
    for (let k = 0; k < 3; k++) {
      const a = indices[t + k], b = indices[t + (k + 1) % 3];
      const kk = key(a, b);
      edges.set(kk, (edges.get(kk) || 0) + 1);
    }
  }
  const flag = new Uint8Array(nV);
  for (const [kk, c] of edges) {
    if (c !== 1) continue;
    flag[Math.floor(kk / nV)] = 1;
    flag[kk % nV] = 1;
  }
  return flag;
}

// Geodesic-ish distance from a set of seed vertices (multi-source Dijkstra on edges).
export function edgeDistance(positions, adj, seeds, maxDist = Infinity) {
  const n = positions.length / 3;
  const dist = new Float32Array(n).fill(Infinity);
  const heap = [];
  const push = (d, v) => {
    heap.push([d, v]);
    let i = heap.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (heap[p][0] <= heap[i][0]) break;
      [heap[p], heap[i]] = [heap[i], heap[p]];
      i = p;
    }
  };
  const pop = () => {
    const top = heap[0];
    const last = heap.pop();
    if (heap.length) {
      heap[0] = last;
      let i = 0;
      for (;;) {
        const l = i * 2 + 1, r = l + 1;
        let m = i;
        if (l < heap.length && heap[l][0] < heap[m][0]) m = l;
        if (r < heap.length && heap[r][0] < heap[m][0]) m = r;
        if (m === i) break;
        [heap[m], heap[i]] = [heap[i], heap[m]];
        i = m;
      }
    }
    return top;
  };
  for (let i = 0; i < n; i++) if (seeds[i]) { dist[i] = 0; push(0, i); }
  while (heap.length) {
    const [d, v] = pop();
    if (d > dist[v] || d > maxDist) continue;
    for (let k = adj.offsets[v]; k < adj.offsets[v + 1]; k++) {
      const u = adj.list[k];
      const l = Math.hypot(positions[u * 3] - positions[v * 3], positions[u * 3 + 1] - positions[v * 3 + 1], positions[u * 3 + 2] - positions[v * 3 + 2]);
      if (d + l < dist[u]) { dist[u] = d + l; push(dist[u], u); } // as stored: the sum itself may be a hair more, and would pass for outdated
    }
  }
  return dist;
}

// Blend two 4-bone skin sets into the strongest four influences.
function mixSkin(si, sw, a, b, t, outI, outW, o) {
  const acc = new Map();
  for (let k = 0; k < 4; k++) {
    const wa = sw[a * 4 + k] * (1 - t), wb = sw[b * 4 + k] * t;
    if (wa > 0) acc.set(si[a * 4 + k], (acc.get(si[a * 4 + k]) || 0) + wa);
    if (wb > 0) acc.set(si[b * 4 + k], (acc.get(si[b * 4 + k]) || 0) + wb);
  }
  const top = [...acc.entries()].sort((x, y) => y[1] - x[1]).slice(0, 4);
  const sum = top.reduce((s, e) => s + e[1], 0) || 1;
  for (let k = 0; k < 4; k++) {
    outI[o * 4 + k] = top[k] ? top[k][0] : 0;
    outW[o * 4 + k] = top[k] ? top[k][1] / sum : 0;
  }
}

// Keep the part of a skinned mesh where field >= 0, splitting triangles exactly on the
// zero crossing so garments and hairlines get clean, smooth hems.
// mesh: { positions, normals, indices, skinIndex, skinWeight, extra?: {name: {array, size}} }
// Returns the clipped mesh with `source` (host vertex or -1) and `rim` (1 on the cut edge).
export function clipByField(mesh, field) {
  const { positions, normals, indices, skinIndex, skinWeight } = mesh;
  const extra = mesh.extra || {};
  const nV = positions.length / 3;
  const remap = new Int32Array(nV).fill(-1);
  const P = [], N = [], SI = [], SW = [], SRC = [], RIM = [], F = [];
  const X = Object.fromEntries(Object.keys(extra).map((k) => [k, []]));
  const outIdx = [];
  const edgeCache = new Map();
  const tmpI = new Uint16Array(4), tmpW = new Float32Array(4);

  const copy = (v) => {
    if (remap[v] >= 0) return remap[v];
    const id = SRC.length;
    remap[v] = id;
    P.push(positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2]);
    N.push(normals[v * 3], normals[v * 3 + 1], normals[v * 3 + 2]);
    for (let k = 0; k < 4; k++) { SI.push(skinIndex[v * 4 + k]); SW.push(skinWeight[v * 4 + k]); }
    for (const [k, { array, size }] of Object.entries(extra)) for (let c = 0; c < size; c++) X[k].push(array[v * size + c]);
    SRC.push(v);
    RIM.push(field[v] <= 1e-6 ? 1 : 0);
    F.push(field[v]);
    return id;
  };
  const cut = (a, b) => {
    const key = a < b ? a * nV + b : b * nV + a;
    const hit = edgeCache.get(key);
    if (hit !== undefined) return hit;
    const fa = field[a], fb = field[b];
    const t = clamp(fa / (fa - fb), 0, 1);
    const id = SRC.length;
    for (let c = 0; c < 3; c++) {
      P.push(lerp(positions[a * 3 + c], positions[b * 3 + c], t));
      N.push(lerp(normals[a * 3 + c], normals[b * 3 + c], t));
    }
    mixSkin(skinIndex, skinWeight, a, b, t, tmpI, tmpW, 0);
    for (let k = 0; k < 4; k++) { SI.push(tmpI[k]); SW.push(tmpW[k]); }
    for (const [k, { array, size }] of Object.entries(extra)) for (let c = 0; c < size; c++) X[k].push(lerp(array[a * size + c], array[b * size + c], t));
    SRC.push(t < 0.5 ? a : b);
    RIM.push(1);
    F.push(0);
    edgeCache.set(key, id);
    return id;
  };

  for (let t = 0; t < indices.length; t += 3) {
    const v = [indices[t], indices[t + 1], indices[t + 2]];
    const inside = v.map((i) => field[i] >= 0);
    const count = inside[0] + inside[1] + inside[2];
    if (count === 0) continue;
    if (count === 3) { outIdx.push(copy(v[0]), copy(v[1]), copy(v[2])); continue; }
    let r = 0;
    if (count === 1) {
      r = inside.indexOf(true);
      const a = v[r], b = v[(r + 1) % 3], c = v[(r + 2) % 3];
      outIdx.push(copy(a), cut(a, b), cut(a, c));
    } else {
      r = inside.indexOf(false);
      const c = v[r], a = v[(r + 1) % 3], b = v[(r + 2) % 3];
      const na = copy(a), nb = copy(b), bc = cut(b, c), ca = cut(c, a);
      outIdx.push(na, nb, bc, na, bc, ca);
    }
  }
  const extraOut = {};
  for (const [k, { size }] of Object.entries(extra)) extraOut[k] = { array: new Float32Array(X[k]), size };
  return {
    positions: new Float32Array(P),
    normals: new Float32Array(N),
    indices: new Uint32Array(outIdx),
    skinIndex: new Uint16Array(SI),
    skinWeight: new Float32Array(SW),
    source: new Int32Array(SRC),
    rim: new Uint8Array(RIM),
    field: new Float32Array(F),
    extra: extraOut,
  };
}

// Normalize a list of [boneIndex, weight] into Uint16/Float32 skin arrays at offset o.
export function writeSkin(skinIndex, skinWeight, o, pairs) {
  const top = pairs.filter((p) => p[1] > 0).sort((a, b) => b[1] - a[1]).slice(0, 4);
  const sum = top.reduce((s, p) => s + p[1], 0) || 1;
  for (let k = 0; k < 4; k++) {
    skinIndex[o * 4 + k] = top[k] ? top[k][0] : 0;
    skinWeight[o * 4 + k] = top[k] ? top[k][1] / sum : (k === 0 ? 1 : 0);
  }
}
