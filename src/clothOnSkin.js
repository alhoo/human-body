// Clothes on bent skin.
//
// Clothes are skinned like the body, so where the body is corrected (correctives.js) they have to go along. Each point of the cloth is tied to the
// place on the skin right under it, not to points of the skin nearby: then a straight hem stays straight however the skin below it is stretched. It
// keeps its distance to the bent skin there. What is worked out is where the point is in the end; it is handed back as a point of the clothes at
// rest which plain skinning takes there, like the skin itself, and its normals likewise.
import { createEvenHems } from './hems.js';
import { adjacency, clamp, computeNormals, smoothstep } from './vendor/geometry.js';

const CELL = 0.03;            // metres
const TIED = [0.018, 0.048];  // cloth this near the skin goes along with it in full, and not at all from the second distance on
const UPRIGHT = [0.02, 0.008]; // from the second distance down it stands off along the normal of the bent skin; from the first on its bones turn it instead
const CLEAR = 0.003;          // stiff cloth stays this far off bent skin, or as far as it is at rest if that is less
const OFF = 0.0022;           // tailored cloth never lies nearer to the skin than this, also where it did at rest: in the fold of an armpit
const APART = [0.0035, 0.007]; // tailored cloth stays this far off the tailored cloth under it, and off the large triangles of a shell, or as far as it is at rest if that is less
const PASSES = 12;            // of evening out what the skin does to stiff cloth

/** Nearest point of a triangle to `p`: its shares of the corners go to `w`. Returns the squared distance. (Ericson, Real-Time Collision Detection) */
function nearestOn(P, a, b, c, x, y, z, w) {
  const ax = P[a], ay = P[a + 1], az = P[a + 2], ux = P[b] - ax, uy = P[b + 1] - ay, uz = P[b + 2] - az, vx = P[c] - ax, vy = P[c + 1] - ay, vz = P[c + 2] - az;
  const px = x - ax, py = y - ay, pz = z - az, d1 = ux * px + uy * py + uz * pz, d2 = vx * px + vy * py + vz * pz, uu = ux * ux + uy * uy + uz * uz, uv = ux * vx + uy * vy + uz * vz, vv = vx * vx + vy * vy + vz * vz;
  const d3 = d1 - uu, d4 = d2 - uv, d5 = d1 - uv, d6 = d2 - vv, va = d3 * d6 - d5 * d4, vb = d5 * d2 - d1 * d6, vc = d1 * d4 - d3 * d2; let s, t; // shares of b and c
  if (d1 <= 0 && d2 <= 0) s = t = 0; else if (d3 >= 0 && d4 <= d3) { s = 1; t = 0; } else if (vc <= 0 && d1 >= 0 && d3 <= 0) { s = d1 / (d1 - d3); t = 0; } else if (d6 >= 0 && d5 <= d6) { s = 0; t = 1; }
  else if (vb <= 0 && d2 >= 0 && d6 <= 0) { s = 0; t = d2 / (d2 - d6); } else if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) { t = (d4 - d3) / (d4 - d3 + d5 - d6); s = 1 - t; } else { const i = 1 / (va + vb + vc); s = vb * i; t = vc * i; }
  w[0] = 1 - s - t; w[1] = s; w[2] = t; return (ux * s + vx * t - px) ** 2 + (uy * s + vy * t - py) ** 2 + (uz * s + vz * t - pz) ** 2;
}

/** `faces`, `rest`: skin at rest; `used`: 1 for the points of it that are corrected; `meshes`: the clothes; `origin(v)`: the point
 *  of `rest` that point `v` of the body the clothes were cut from is. Returns `{ mesh, update(M, skin, normals), off() }` for each. */
export function createClothOnSkin(faces, rest, used, meshes, origin) {
  const cells = new Map(), key = (i, j, k) => ((i + 200) * 400 + j + 200) * 400 + k + 200, at = (x) => Math.floor(x / CELL), N0 = computeNormals(rest, faces), round = new Map();
  for (let f = 0; f < faces.length; f += 3) {
    const c = [faces[f], faces[f + 1], faces[f + 2]]; if (!c.every((v) => used[v])) continue; for (const v of c) if (round.has(v)) round.get(v).push(f); else round.set(v, [f]);
    const lo = [0, 1, 2].map((k) => at(Math.min(...c.map((v) => rest[v * 3 + k])))), hi = [0, 1, 2].map((k) => at(Math.max(...c.map((v) => rest[v * 3 + k]))));
    for (let i = lo[0]; i <= hi[0]; i++) for (let j = lo[1]; j <= hi[1]; j++) for (let k = lo[2]; k <= hi[2]; k++) { const q = key(i, j, k); if (cells.has(q)) cells.get(q).push(f); else cells.set(q, [f]); }
  }
  const w = [0, 0, 0], below = []; // `below`: the clothes so far, from the skin outwards
  /** Keeps the knots of a garment outside those it lies on, when legs and arms push one of them more than the other. `X`, `D`: points and what was added to them, `A`: what is added to the knots. */
  function stayOver(sewn, p0) {
    const { count, first, offsets, list } = sewn, layers = below.map((b) => {
      const near = new Int32Array(count).fill(-1), clear = new Float32Array(count), grid = new Map(), F = b.sewn.first, apart = APART[b.shell ? 1 : 0]; for (let j = 0; j < b.sewn.count; j++) { const o = F[j] * 3, q = key(at(b.p0[o]), at(b.p0[o + 1]), at(b.p0[o + 2])); if (grid.has(q)) grid.get(q).push(j); else grid.set(q, [j]); }
      for (let k = 0; k < count; k++) {
        const o = first[k] * 3, x = p0[o], y = p0[o + 1], z = p0[o + 2]; let best = 0.04 ** 2; for (let a = -1; a <= 1; a++) for (let c = -1; c <= 1; c++) for (let e = -1; e <= 1; e++) for (const j of grid.get(key(at(x) + a, at(y) + c, at(z) + e)) ?? []) { const v = F[j] * 3, dx = x - b.p0[v], dy = y - b.p0[v + 1], dz = z - b.p0[v + 2], d = dx * dx + dy * dy + dz * dz, h = dx * b.n[v] + dy * b.n[v + 1] + dz * b.n[v + 2]; if (d < best && h > -0.002) { best = d; near[k] = j; clear[k] = Math.min(apart, Math.max(0.001, h)); } }
      }
      return { b, near, clear };
    }).filter((l) => l.near.some((j) => j >= 0)), push = new Float32Array(count * 3), more = new Float32Array(count * 3);
    return !layers.length ? null : (X, D, A) => {
      let any = false; push.fill(0);
      for (const { b, near, clear } of layers) {
        const { X: Y, N, sewn: s } = b, F = s.first; for (let k = 0; k < count; k++) {
          let j = near[k]; if (j < 0) continue; const o = first[k] * 3, q = k * 3, x = X[o] - D[o] + A[q], y = X[o + 1] - D[o + 1] + A[q + 1], z = X[o + 2] - D[o + 2] + A[q + 2], far = (i) => { const v = F[i] * 3; return (x - Y[v]) ** 2 + (y - Y[v + 1]) ** 2 + (z - Y[v + 2]) ** 2; };
          for (let d = far(j), n = 0; n < 8; n++) { let to = -1; for (let i = s.offsets[j]; i < s.offsets[j + 1]; i++) { const e = far(s.list[i]); if (e < d) { d = e; to = s.list[i]; } } if (to < 0) break; j = to; } near[k] = j; // cloth slides: on to the nearest knot now
          const v = F[j] * 3, h = clear[k] - (x - Y[v]) * N[v] - (y - Y[v + 1]) * N[v + 1] - (z - Y[v + 2]) * N[v + 2]; if (h <= 0 || h > 0.06) continue; any = true; const e = Math.max(0, h - push[q] * N[v] - push[q + 1] * N[v + 1] - push[q + 2] * N[v + 2]); push[q] += e * N[v]; push[q + 1] += e * N[v + 1]; push[q + 2] += e * N[v + 2];
        }
      }
      if (!any) return;
      for (let pass = 0; pass < 3; pass++) { for (let k = 0; k < count; k++) { let x = 0, y = 0, z = 0; const a = offsets[k], b = offsets[k + 1], o = k * 3, f = 0.85 / (b - a || 1); for (let i = a; i < b; i++) { const q = list[i] * 3; x += push[q]; y += push[q + 1]; z += push[q + 2]; } x *= f; y *= f; z *= f; const big = x * x + y * y + z * z > push[o] ** 2 + push[o + 1] ** 2 + push[o + 2] ** 2; more[o] = big ? x : push[o]; more[o + 1] = big ? y : push[o + 1]; more[o + 2] = big ? z : push[o + 2]; } push.set(more); } // the cloth round it goes along
      for (let i = 0; i < push.length; i++) A[i] += push[i];
    };
  }
  return meshes.map((mesh) => {
    const g = mesh.geometry, p = g.getAttribute('position'), p0 = (mesh.userData.atRest ??= p.array.slice()), normal = g.getAttribute('normal'), n = (mesh.userData.atRestNormals ??= normal.array.slice()), I = g.index.array, source = g.userData.source?.length === p.count ? g.userData.source : null, K = g.getAttribute('skinIndex').array, W = g.getAttribute('skinWeight').array;
    const sewn = g.userData.knots ?? null, weld = g.userData.weld ?? null; // tailored cloth (tailor/wear.js) is a net of knots; its points hang on them
    const corner = [], share = [], along = [], off = [], much = [], low = [], out = [], none = () => { corner.push(0, 0, 0); share.push(0, 0, 0); along.push(0); off.push(0, 0, 0); much.push(0); low.push(0); out.push(0, 0, 0); };
    for (let i = 0; i < p.count; i++) {
      if (sewn && sewn.first[sewn.of[i * 3]] !== i) { none(); continue; }
      const x = p0[i * 3], y = p0[i * 3 + 1], z = p0[i * 3 + 2]; let best = TIED[1] ** 2, on = null;
      const v = source?.[i] >= 0 ? origin(source[i]) : undefined; // what was cut from the skin belongs to the skin it was cut from, also in the folds of an armpit
      if (round.has(v)) {
        const about = new Set(); for (const f of round.get(v)) for (let k = 0; k < 3; k++) for (const e of round.get(faces[f + k])) about.add(e);
        best = Infinity; for (const f of about) { const A = faces[f] * 3, B = faces[f + 1] * 3, C = faces[f + 2] * 3, d = nearestOn(rest, A, B, C, x, y, z, w); if (d < best) { best = d; on = [A, B, C, ...w]; } }
      } else for (const r of [1, 2]) { // skin that looks the other way belongs to another limb: the arm beside the ribs
        for (let a = -r; a <= r; a++) for (let b = -r; b <= r; b++) for (let c = -r; c <= r; c++) for (const f of cells.get(key(at(x) + a, at(y) + b, at(z) + c)) ?? []) {
          const A = faces[f] * 3, B = faces[f + 1] * 3, C = faces[f + 2] * 3, d = nearestOn(rest, A, B, C, x, y, z, w); if (d >= best) continue;
          if ([0, 1, 2].reduce((s, k) => s + n[i * 3 + k] * (w[0] * N0[A + k] + w[1] * N0[B + k] + w[2] * N0[C + k]), 0) < 0.1) continue; best = d; on = [A, B, C, ...w];
        }
        if (on && best < CELL * CELL) break;
      }
      if (!on) { none(); continue; }
      const d = Math.sqrt(best), side = [0, 1, 2].map((k) => p0[i * 3 + k] - on[3] * rest[on[0] + k] - on[4] * rest[on[1] + k] - on[5] * rest[on[2] + k]), up = [0, 1, 2].map((k) => on[3] * N0[on[0] + k] + on[4] * N0[on[1] + k] + on[5] * N0[on[2] + k]);
      const high = side[0] * up[0] + side[1] * up[1] + side[2] * up[2], h = smoothstep(...UPRIGHT, d) * high; low.push(sewn ? Math.max(OFF, Math.min(CLEAR, high)) : Math.min(CLEAR, high)); out.push(...up); // the part of the distance that stands on the skin; the bones turn the rest
      corner.push(on[0], on[1], on[2]); share.push(on[3], on[4], on[5]); along.push(h); off.push(...side.map((e, k) => e - h * up[k])); much.push(clamp((TIED[1] - d) / (TIED[1] - TIED[0]), 0, 1));
    }
    const Q = Int32Array.from(corner), S = Float32Array.from(share), H = Float32Array.from(along), O = Float32Array.from(off), L = Float32Array.from(much), Z = Float32Array.from(low), B = new Float64Array(p.count * 12), N = new Float32Array(p0.length), U = new Float32Array(p0.length);
    const even = g.userData.evenHems ? createEvenHems(g.index.array, p0, g.userData.evenHems) : null, up = new Float32Array(p0.length), X = p0.slice(); even?.keep(p0, out);
    const next = adjacency(p.count, I), F = g.userData.stiff ?? new Float32Array(p.count), over = Int32Array.from(F.keys()).filter((i) => F[i] > 0), D = new Float32Array(p0.length), E = new Float32Array(p0.length), G = new Float32Array(p0.length);
    /** Stiff cloth, a collar or a hood (`userData.stiff`), does not go into the folds of the skin below: it takes over what the skin does to it, on top of what its bones do (`D`), evened out over the cloth around it. */
    function passOver() {
      for (let pass = 0; pass < PASSES; pass++) {
        for (const i of over) { let x = 0, y = 0, z = 0; const a = next.offsets[i], b = next.offsets[i + 1], w = (0.6 * F[i]) / (b - a || 1), o = i * 3; for (let k = a; k < b; k++) { const j = next.list[k] * 3; x += D[j] - D[o]; y += D[j + 1] - D[o + 1]; z += D[j + 2] - D[o + 2]; } E[o] = D[o] + w * x; E[o + 1] = D[o + 1] + w * y; E[o + 2] = D[o + 2] + w * z; }
        for (const i of over) { const o = i * 3; D[o] = E[o]; D[o + 1] = E[o + 1]; D[o + 2] = E[o + 2]; }
      }
      for (const i of over) {
        const o = i * 3; if (!L[i]) continue; for (let r = o; r < o + 3; r++) X[r] += D[r] - G[r];
        const high = (X[o] - U[o]) * up[o] + (X[o + 1] - U[o + 1]) * up[o + 1] + (X[o + 2] - U[o + 2]) * up[o + 2], lift = Math.max(0, Z[i] - high) * L[i]; X[o] += lift * up[o]; X[o + 1] += lift * up[o + 1]; X[o + 2] += lift * up[o + 2]; // but not into it
      }
    }
    const outside = sewn ? stayOver(sewn, p0) : null; below.push({ shell: !sewn, sewn: sewn ?? { count: p.count, first: Int32Array.from({ length: p.count }, (_, i) => i), offsets: next.offsets, list: next.list }, p0, n, X, N });
    const E1 = sewn ? new Float32Array(sewn.count * 3) : null, E2 = sewn ? new Float32Array(sewn.count * 3) : null, W0 = weld ? new Float32Array((weld.reduce((m, w) => Math.max(m, w), 0) + 1) * 3) : null;
    /** What the skin does to the knots of tailored cloth, evened out along it, goes to everything that hangs on them: seams stay shut and pockets on. */
    function passKnots() {
      const { count, of, share: part, first, offsets, list, lead } = sewn; let A = E1, C = E2;
      for (let k = 0; k < count; k++) { const o = first[k] * 3; A[k * 3] = D[o]; A[k * 3 + 1] = D[o + 1]; A[k * 3 + 2] = D[o + 2]; }
      for (let pass = 0; pass < 4; pass++) { for (let k = 0; k < count; k++) { let x = 0, y = 0, z = 0; const a = offsets[k], b = offsets[k + 1], o = k * 3, w = 0.6 / (b - a || 1); for (let j = a; j < b; j++) { const q = list[j] * 3; x += A[q]; y += A[q + 1]; z += A[q + 2]; } C[o] = 0.4 * A[o] + w * x; C[o + 1] = 0.4 * A[o + 1] + w * y; C[o + 2] = 0.4 * A[o + 2] + w * z; } [A, C] = [C, A]; }
      for (let k = 0; k < count; k++) { // but not into the skin
        const i = first[k], o = i * 3, q = k * 3; if (!L[i]) continue; const high = (X[o] - D[o] + A[q] - U[o]) * up[o] + (X[o + 1] - D[o + 1] + A[q + 1] - U[o + 1]) * up[o + 1] + (X[o + 2] - D[o + 2] + A[q + 2] - U[o + 2]) * up[o + 2], lift = Math.max(0, Z[i] - high) * L[i]; A[q] += lift * up[o]; A[q + 1] += lift * up[o + 1]; A[q + 2] += lift * up[o + 2];
      }
      outside?.(X, D, A);
      if (lead) for (let k = 0; k < count; k++) if (lead[k] >= 0) { const a = k * 3, b = lead[k] * 3; A[a] = A[b]; A[a + 1] = A[b + 1]; A[a + 2] = A[b + 2]; }
      for (let i = 0; i < p.count; i++) { const o = i * 3, a = of[o] * 3, b = of[o + 1] * 3, c = of[o + 2] * 3, u = part[o], v = part[o + 1], t = part[o + 2]; for (let r = 0; r < 3; r++) X[o + r] += u * A[a + r] + v * A[b + r] + t * A[c + r] - D[o + r]; }
    }
    /** Points of a seam that belong together look the same way. */
    function smoothSeams() {
      W0.fill(0); for (let i = 0; i < weld.length; i++) { const w = weld[i] * 3, o = i * 3; W0[w] += N[o]; W0[w + 1] += N[o + 1]; W0[w + 2] += N[o + 2]; }
      for (let i = 0; i < weld.length; i++) { const w = weld[i] * 3, o = i * 3, l = 1 / (Math.hypot(W0[w], W0[w + 1], W0[w + 2]) || 1); N[o] = W0[w] * l; N[o + 1] = W0[w + 1] * l; N[o + 2] = W0[w + 2] * l; }
    }
    /** `M`: movement of the bones, 3 x 4 row by row; `skin`, `normals`: the bent skin. */
    function update(M, skin, normals) {
      const A = p.array;
      for (let i = 0; i < p.count; i++) {
        const o = i * 3, h = H[i], l = L[i], m = i * 12; B.fill(0, m, m + 12); for (let k = i * 4; k < i * 4 + 4; k++) { const q = W[k], b = K[k] * 12; if (q) for (let r = 0; r < 12; r++) B[m + r] += q * M[b + r]; }
        for (let r = 0; r < 3; r++) {
          const c = m + r * 4, a = B[c], b = B[c + 1], e = B[c + 2]; const plain = a * p0[o] + b * p0[o + 1] + e * p0[o + 2] + B[c + 3]; let x = a * O[o] + b * O[o + 1] + e * O[o + 2], n = 0, u = 0; // where it belongs
          for (let k = o; k < o + 3; k++) { const v = Q[k] + r, q = S[k]; x += q * (skin[v] + h * normals[v]); n += q * normals[v]; u += q * skin[v]; }
          X[o + r] = l * x + (1 - l) * plain; up[o + r] = n; U[o + r] = u; D[o + r] = G[o + r] = X[o + r] - plain;
        }
      }
      if (sewn) passKnots(); else if (over.length) passOver();
      even?.(X, up); computeNormals(X, I, N); if (weld) smoothSeams(); const T = normal.array;
      for (let i = 0; i < p.count; i++) { // back to rest, from where skinning alone takes it: least squares, as the blended matrix may be flat
        const o = i * 3, m = i * 12, x = p0[o], y = p0[o + 1], z = p0[o + 2], a0 = B[m], b0 = B[m + 1], c0 = B[m + 2], a1 = B[m + 4], b1 = B[m + 5], c1 = B[m + 6], a2 = B[m + 8], b2 = B[m + 9], c2 = B[m + 10];
        const dx = X[o] - a0 * x - b0 * y - c0 * z - B[m + 3], dy = X[o + 1] - a1 * x - b1 * y - c1 * z - B[m + 7], dz = X[o + 2] - a2 * x - b2 * y - c2 * z - B[m + 11];
        const e = 1e-3, xx = a0 * a0 + a1 * a1 + a2 * a2 + e, yy = b0 * b0 + b1 * b1 + b2 * b2 + e, zz = c0 * c0 + c1 * c1 + c2 * c2 + e, xy = a0 * b0 + a1 * b1 + a2 * b2, xz = a0 * c0 + a1 * c1 + a2 * c2, yz = b0 * c0 + b1 * c1 + b2 * c2;
        const gx = a0 * dx + a1 * dy + a2 * dz, gy = b0 * dx + b1 * dy + b2 * dz, gz = c0 * dx + c1 * dy + c2 * dz, p1 = yy * zz - yz * yz, p2 = xz * yz - xy * zz, p3 = xy * yz - xz * yy, p4 = xx * zz - xz * xz, p5 = xy * xz - xx * yz, p6 = xx * yy - xy * xy, l = 1 / (xx * p1 + xy * p2 + xz * p3);
        A[o] = x + l * (p1 * gx + p2 * gy + p3 * gz); A[o + 1] = y + l * (p2 * gx + p4 * gy + p5 * gz); A[o + 2] = z + l * (p3 * gx + p5 * gy + p6 * gz);
        const q0 = b1 * c2 - b2 * c1, q1 = b2 * c0 - b0 * c2, q2 = b0 * c1 - b1 * c0, s = a0 * q0 + a1 * q1 + a2 * q2 < 0 ? -1 : 1, nx = N[o], ny = N[o + 1], nz = N[o + 2]; // normals go back by the inverse, but for its size
        const u = q0 * nx + q1 * ny + q2 * nz, v = (c1 * a2 - c2 * a1) * nx + (c2 * a0 - c0 * a2) * ny + (c0 * a1 - c1 * a0) * nz, w = (a1 * b2 - a2 * b1) * nx + (a2 * b0 - a0 * b2) * ny + (a0 * b1 - a1 * b0) * nz, f = s / (Math.hypot(u, v, w) || 1);
        T[o] = u * f; T[o + 1] = v * f; T[o + 2] = w * f;
      }
      p.needsUpdate = normal.needsUpdate = true;
    }
    return { mesh, update, off() { p.array.set(p0); normal.array.set(n); p.needsUpdate = normal.needsUpdate = true; } };
  });
}
