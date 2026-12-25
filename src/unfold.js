// Keeps a network of surfaces from folding over itself when its vertices are moved.
//
// `links(...)` lists, once per network, what must not pass through what: every edge, and every vertex with the triangle that faces it on
// either side of each surface it lies on. `unfold(...)` compares moved positions with the unmoved ones, which have no folds: points that
// came too close or passed each other are parted along the line that joined them, and where a vertex still lies on the wrong side of
// its triangle, or a triangle is turned over, the movement is averaged with that of the neighbourhood.

const APART = 0.15; // two points that are close stay at least this share of their distance apart
const REACH = 0.025, CELL = 0.008; // how far facing triangles are looked for; size of the cells of the search, m

export function links(P, index, sides, fixed) {
  const n = P.length / 3, m = index.length / 3, lo = [9, 9, 9], hi = [-9, -9, -9]; for (let i = 0; i < P.length; i++) { const c = i % 3; if (P[i] < lo[c]) lo[c] = P[i]; if (P[i] > hi[c]) hi[c] = P[i]; }
  const d = lo.map((x, c) => Math.floor((hi[c] - x) / CELL) + 1), cell = (x, c) => { const i = Math.floor((x - lo[c]) / CELL); return i < 0 ? 0 : i >= d[c] ? d[c] - 1 : i; };
  // triangles in cells
  const start = new Uint32Array(d[0] * d[1] * d[2] + 1); let list = null, at = null;
  for (const pass of [0, 1]) {
    for (let t = 0; t < m; t++) {
      const p = index[t * 3] * 3, q = index[t * 3 + 1] * 3, r = index[t * 3 + 2] * 3, x0 = cell(Math.min(P[p], P[q], P[r]), 0), x1 = cell(Math.max(P[p], P[q], P[r]), 0), y0 = cell(Math.min(P[p + 1], P[q + 1], P[r + 1]), 1), y1 = cell(Math.max(P[p + 1], P[q + 1], P[r + 1]), 1), z0 = cell(Math.min(P[p + 2], P[q + 2], P[r + 2]), 2), z1 = cell(Math.max(P[p + 2], P[q + 2], P[r + 2]), 2);
      for (let x = x0; x <= x1; x++) for (let y = y0; y <= y1; y++) for (let z = z0; z <= z1; z++) { const c = (x * d[1] + y) * d[2] + z; if (pass) list[at[c]++] = t; else start[c + 1]++; }
    }
    if (!pass) { for (let i = 1; i < start.length; i++) start[i] += start[i - 1]; at = start.slice(); list = new Uint32Array(start[start.length - 1]); }
  }
  // corners of triangles by vertex, and by surface within the vertex
  const from = new Uint32Array(n + 1); for (const v of index) from[v + 1]++; for (let v = 0; v < n; v++) from[v + 1] += from[v]; const fill = from.slice(), triangles = new Uint32Array(index.length), N = new Float64Array(m * 3), kind = new Uint16Array(m);
  for (let t = 0; t < m; t++) {
    const p = index[t * 3] * 3, q = index[t * 3 + 1] * 3, r = index[t * 3 + 2] * 3, ux = P[q] - P[p], uy = P[q + 1] - P[p + 1], uz = P[q + 2] - P[p + 2], vx = P[r] - P[p], vy = P[r + 1] - P[p + 1], vz = P[r + 2] - P[p + 2];
    N[t * 3] = uy * vz - uz * vy; N[t * 3 + 1] = uz * vx - ux * vz; N[t * 3 + 2] = ux * vy - uy * vx; kind[t] = sides[t * 2] * 256 + sides[t * 2 + 1]; for (const v of [p / 3, q / 3, r / 3]) triangles[fill[v]++] = t;
  }
  let count = 0, size = m * 2 + n * 4, vertex = new Uint32Array(size), corner = new Uint32Array(size * 3), bary = new Float32Array(size * 3);
  const add = (v, a, b, c, x, y) => {
    if (fixed[v] && fixed[a] && fixed[b] && fixed[c]) return;
    if (count === size) { size *= 2; const g = (A, s) => { const B = new A.constructor(s); B.set(A); return B; }; vertex = g(vertex, size); corner = g(corner, size * 3); bary = g(bary, size * 3); }
    vertex[count] = v; corner[count * 3] = a; corner[count * 3 + 1] = b; corner[count * 3 + 2] = c; bary[count * 3] = 1 - x - y; bary[count * 3 + 1] = x; bary[count * 3 + 2] = y; count++;
  };
  for (let t = 0; t < m; t++) for (let k = 0; k < 3; k++) { const v = index[t * 3 + k], w = index[t * 3 + ((k + 1) % 3)]; if (v < w) add(v, w, w, w, 0, 0); } // closed: the triangle on the other side has the edge the other way round
  const mark = new Uint32Array(m), kinds = new Uint16Array(64), sum = new Float64Array(64 * 3); let stamp = 0;
  for (let v = 0; v < n; v++) {
    let g = 0;
    for (let i = from[v]; i < from[v + 1]; i++) { const t = triangles[i]; let k = 0; while (k < g && kinds[k] !== kind[t]) k++; if (k === g) { if (g === 64) continue; kinds[g] = kind[t]; sum[g * 3] = sum[g * 3 + 1] = sum[g * 3 + 2] = 0; g++; } sum[k * 3] += N[t * 3]; sum[k * 3 + 1] += N[t * 3 + 1]; sum[k * 3 + 2] += N[t * 3 + 2]; }
    const ox = P[v * 3], oy = P[v * 3 + 1], oz = P[v * 3 + 2];
    for (let k = 0; k < g; k++) {
      const l = Math.hypot(sum[k * 3], sum[k * 3 + 1], sum[k * 3 + 2]); if (l < 1e-12) continue;
      for (const s of [1 / l, -1 / l]) {
        const dx = s * sum[k * 3], dy = s * sum[k * 3 + 1], dz = s * sum[k * 3 + 2]; let best = REACH, hit = -1, hx = 0, hy = 0; stamp++;
        for (let far = 0, last = -1; far <= best + CELL; far += CELL / 2) {
          const c = (cell(ox + dx * far, 0) * d[1] + cell(oy + dy * far, 1)) * d[2] + cell(oz + dz * far, 2); if (c === last) continue; last = c;
          for (let q = start[c]; q < start[c + 1]; q++) {
            const t = list[q]; if (mark[t] === stamp) continue; mark[t] = stamp;
            const det = -(N[t * 3] * dx + N[t * 3 + 1] * dy + N[t * 3 + 2] * dz); if (Math.abs(det) < 1e-14) continue;
            const ia = index[t * 3], ib = index[t * 3 + 1], ic = index[t * 3 + 2]; if (ia === v || ib === v || ic === v) continue;
            const i = ia * 3, tx = ox - P[i], ty = oy - P[i + 1], tz = oz - P[i + 2], w = (tx * N[t * 3] + ty * N[t * 3 + 1] + tz * N[t * 3 + 2]) / det; if (w < 1e-7 || w >= best) continue;
            const j = ib * 3, h = ic * 3, ax = P[j] - P[i], ay = P[j + 1] - P[i + 1], az = P[j + 2] - P[i + 2], bx = P[h] - P[i], by = P[h + 1] - P[i + 1], bz = P[h + 2] - P[i + 2], mx = ty * dz - tz * dy, my = tz * dx - tx * dz, mz = tx * dy - ty * dx, u = (bx * mx + by * my + bz * mz) / det, y = -(ax * mx + ay * my + az * mz) / det;
            if (u < -1e-6 || y < -1e-6 || u + y > 1 + 1e-6) continue; best = w; hit = t; hx = u; hy = y;
          }
        }
        if (hit >= 0) add(v, index[hit * 3], index[hit * 3 + 1], index[hit * 3 + 2], hx, hy);
      }
    }
  }
  vertex = vertex.slice(0, count); corner = corner.slice(0, count * 3); bary = bary.slice(0, count * 3);
  // links by vertex: number * 4 + place (0 the vertex, 1-3 a corner)
  const of = new Uint32Array(n + 1), each = (f) => { for (let k = 0; k < count; k++) { f(vertex[k], k * 4); const a = corner[k * 3], b = corner[k * 3 + 1]; f(a, k * 4 + 1); if (b !== a) { f(b, k * 4 + 2); f(corner[k * 3 + 2], k * 4 + 3); } } };
  each((v) => of[v + 1]++); for (let v = 0; v < n; v++) of[v + 1] += of[v]; const next = of.slice(), ends = new Uint32Array(of[n]); each((v, e) => { ends[next[v]++] = e; });
  return { count, vertex, corner, bary, of, ends, from, triangles };
}

/** Moves `X` until nothing is folded compared with `F`. Vertices marked in `fixed` stay. A generator, so that a page can breathe in between; returns the number of folds left. */
export function* unfold(net, index, fixed, F, X, rounds = 40) {
  const { count, vertex, corner, bary, of, ends, from, triangles } = net, n = fixed.length, m = index.length / 3;
  // the line of each link in F, its length squared, and the volume between vertex and triangle; normals of the triangles
  const L = new Float32Array(count * 4), V = new Float64Array(count), N = new Float32Array(m * 3);
  for (let k = 0; k < count; k++) {
    const v = vertex[k] * 3, a = corner[k * 3] * 3, b = corner[k * 3 + 1] * 3, c = corner[k * 3 + 2] * 3, p = bary[k * 3], q = bary[k * 3 + 1], r = bary[k * 3 + 2]; let l = 0;
    for (let i = 0; i < 3; i++) { const x = p * F[a + i] + q * F[b + i] + r * F[c + i] - F[v + i]; L[k * 4 + i] = x; l += x * x; } L[k * 4 + 3] = l; V[k] = a === b ? 0 : volume(F, a, b, c, v);
  }
  for (let t = 0; t < m; t++) normal(F, index[t * 3] * 3, index[t * 3 + 1] * 3, index[t * 3 + 2] * 3, N, t * 3);
  /** Part the points of the links given (all if null); returns how many were clearly too close. */
  const part = (list) => {
    let many = 0; const e = list ? list.length : count;
    for (let i = 0; i < e; i++) {
      const k = list ? list[i] : i, l = L[k * 4 + 3]; if (l < 1e-14) continue;
      const v = vertex[k] * 3, a = corner[k * 3] * 3, b = corner[k * 3 + 1] * 3, c = corner[k * 3 + 2] * 3, p = bary[k * 3], q = bary[k * 3 + 1], r = bary[k * 3 + 2], x = L[k * 4], y = L[k * 4 + 1], z = L[k * 4 + 2];
      const d = APART * l - ((p * X[a] + q * X[b] + r * X[c] - X[v]) * x + (p * X[a + 1] + q * X[b + 1] + r * X[c + 1] - X[v + 1]) * y + (p * X[a + 2] + q * X[b + 2] + r * X[c + 2] - X[v + 2]) * z); if (d <= 0) continue;
      if (d > 0.05 * l) many++;
      const fv = fixed[v / 3] ? 0 : 1, fa = fixed[a / 3] ? 0 : p, fb = fixed[b / 3] ? 0 : q, fc = fixed[c / 3] ? 0 : r, w = fv + fa * p + fb * q + fc * r; if (w < 1e-3) continue;
      const g = (1.1 * d) / l / w, gx = g * x, gy = g * y, gz = g * z;
      X[v] -= fv * gx; X[v + 1] -= fv * gy; X[v + 2] -= fv * gz; X[a] += fa * gx; X[a + 1] += fa * gy; X[a + 2] += fa * gz; X[b] += fb * gx; X[b + 1] += fb * gy; X[b + 2] += fb * gz; X[c] += fc * gx; X[c + 1] += fc * gy; X[c + 2] += fc * gz;
    }
    return many;
  };
  const M = new Float32Array(3), badLink = (k) => {
    if (Math.abs(V[k]) < 1e-13) return false; const a = corner[k * 3] * 3, b = corner[k * 3 + 1] * 3, c = corner[k * 3 + 2] * 3, v = vertex[k] * 3;
    return volume(X, a, b, c, v) / V[k] < 0.02 && over(X, a, b, c, v);
  }, badTriangle = (t) => { const o = t * 3; normal(X, index[o] * 3, index[o + 1] * 3, index[o + 2] * 3, M, 0); return M[0] * N[o] + M[1] * N[o + 1] + M[2] * N[o + 2] < 0.02 * (N[o] * N[o] + N[o + 1] * N[o + 1] + N[o + 2] * N[o + 2]); };
  const mark = new Uint32Array(n), once = new Uint32Array(count); let stamp = 0, stampL = 0;
  const linksOf = (region) => { const out = []; stampL++; for (const v of region) for (let i = of[v]; i < of[v + 1]; i++) { const k = ends[i] >> 2; if (once[k] !== stampL) { once[k] = stampL; out.push(k); } } return out; };
  const grow = (seeds, rings) => {
    const all = []; stamp++; for (const v of seeds) if (mark[v] !== stamp) { mark[v] = stamp; all.push(v); }
    for (let r = 0, a = 0; r < rings; r++) { const e = all.length; for (; a < e; a++) for (let i = of[all[a]]; i < of[all[a] + 1]; i++) { const k = ends[i] >> 2; for (const v of [vertex[k], corner[k * 3], corner[k * 3 + 1], corner[k * 3 + 2]]) if (mark[v] !== stamp) { mark[v] = stamp; all.push(v); } } }
    return all;
  };
  const find = (region) => { // folded places, everywhere or near `region`
    const bad = []; let c = 0; const l = (k) => { if (badLink(k)) { c++; bad.push(vertex[k], corner[k * 3], corner[k * 3 + 1], corner[k * 3 + 2]); } }, t3 = (t) => { if (badTriangle(t)) { c++; bad.push(index[t * 3], index[t * 3 + 1], index[t * 3 + 2]); } };
    if (!region) { for (let k = 0; k < count; k++) l(k); for (let t = 0; t < m; t++) t3(t); }
    else { linksOf(region).forEach(l); const seen = new Set(); for (const v of region) for (let i = from[v]; i < from[v + 1]; i++) if (!seen.has(triangles[i])) { seen.add(triangles[i]); t3(triangles[i]); } }
    bad.count = c; return bad;
  };
  for (let r = 0; r < 25 && part(null); r++) if (r % 8 === 7) yield;
  let bad = find(null), whole = true, best = bad.count, since = 0;
  for (let r = 0; r < rounds; r++) {
    if (!bad.length) { if (whole) break; bad = find(null); whole = true; if (!bad.length) break; }
    if (bad.count < 0.8 * best) { best = bad.count; since = 0; } else if (++since > 7) break; // what is left cannot be moved, being held by bones
    yield;
    const region = grow(bad, since > 3 ? 2 : 1);
    for (let g = 0; g < 4; g++) for (const v of region) {
      if (fixed[v]) continue; let x = 0, y = 0, z = 0, w = 0;
      for (let i = of[v]; i < of[v + 1]; i++) {
        const k = ends[i] >> 2, e = ends[i] & 3, s = 1 / (Math.sqrt(L[k * 4 + 3]) + 0.001);
        if (e) { const u = corner[k * 3] === corner[k * 3 + 1] ? s : s * bary[k * 3 + e - 1], o = vertex[k] * 3; x += u * (X[o] - F[o]); y += u * (X[o + 1] - F[o + 1]); z += u * (X[o + 2] - F[o + 2]); w += u; }
        else for (let q = 0; q < 3; q++) { const u = s * bary[k * 3 + q], o = corner[k * 3 + q] * 3; if (!u) continue; x += u * (X[o] - F[o]); y += u * (X[o + 1] - F[o + 1]); z += u * (X[o + 2] - F[o + 2]); w += u; }
      }
      if (!w) continue; const o = v * 3; X[o] = F[o] + 0.4 * (X[o] - F[o]) + (0.6 * x) / w; X[o + 1] = F[o + 1] + 0.4 * (X[o + 1] - F[o + 1]) + (0.6 * y) / w; X[o + 2] = F[o + 2] + 0.4 * (X[o + 2] - F[o + 2]) + (0.6 * z) / w;
    }
    const wide = grow(region, 1), near = linksOf(wide); for (let q = 0; q < 6 && part(near); q++); bad = find(wide); whole = false;
  }
  return whole ? bad.count : find(null).count;
}
function normal(P, i, j, k, out, o) {
  const ax = P[j] - P[i], ay = P[j + 1] - P[i + 1], az = P[j + 2] - P[i + 2], bx = P[k] - P[i], by = P[k + 1] - P[i + 1], bz = P[k + 2] - P[i + 2];
  out[o] = ay * bz - az * by; out[o + 1] = az * bx - ax * bz; out[o + 2] = ax * by - ay * bx;
}
function volume(P, i, j, k, v) {
  const ax = P[j] - P[i], ay = P[j + 1] - P[i + 1], az = P[j + 2] - P[i + 2], bx = P[k] - P[i], by = P[k + 1] - P[i + 1], bz = P[k + 2] - P[i + 2];
  return (ay * bz - az * by) * (P[v] - P[i]) + (az * bx - ax * bz) * (P[v + 1] - P[i + 1]) + (ax * by - ay * bx) * (P[v + 2] - P[i + 2]);
}
/** Does v lie above or below the triangle, give or take a little? */
function over(P, i, j, k, v) {
  let a = 0, b = 0, c = 0, d = 0, e = 0; for (let q = 0; q < 3; q++) { const x = P[j + q] - P[i + q], y = P[k + q] - P[i + q], z = P[v + q] - P[i + q]; a += x * x; b += x * y; c += y * y; d += z * x; e += z * y; }
  const f = a * c - b * b || 1e-30, s = (c * d - b * e) / f, t = (a * e - b * d) / f; return s > -0.2 && t > -0.2 && s + t < 1.2;
}
