// Draping: cloth that hangs on a body and comes to rest.
//
// The cloth is a net of knots. Its sides keep the lengths they were cut with, each pair of neighbouring triangles resists being bent (the quadratic
// bending of Bergou et al. 2006, so a fabric is described by its weight and stiffness as measured in a laboratory), and the body is a set of planes
// it slides on. Many small steps with one pass down and up each (Macklin et al. 2019) settle faster than few long ones.

const { sqrt, floor, imul } = Math;

/** What cloth lies on: points with normals. `pad`: how far cloth stays off them. `use(i)`: whether a point counts. */
export function createSurface(P, N, pad = 0, cell = 0.024, use = null) {
  const n = P.length / 3, size = 1 << 14, start = new Int32Array(size + 1), item = new Int32Array(n), key = (i, j, k) => (imul(i, 73856093) ^ imul(j, 19349663) ^ imul(k, 83492791)) & (size - 1), c = 1 / cell, keys = new Int32Array(n);
  for (let i = 0; i < n; i++) if (use && !use(i)) keys[i] = -1; else start[(keys[i] = key(floor(P[i * 3] * c), floor(P[i * 3 + 1] * c), floor(P[i * 3 + 2] * c)))]++;
  for (let i = 0, s = 0; i <= size; i++) { const t = start[i]; start[i] = s; s += t; } const fillAt = start.slice(); for (let i = 0; i < n; i++) if (keys[i] >= 0) item[fillAt[keys[i]]++] = i;
  const B = new Int32Array(4), D = new Float64Array(4);
  /** The plane of the surface nearest to a point goes to `out` at `o`: a direction, how far along it cloth may begin, and 1 if there is one. */
  function plane(x, y, z, out, o) {
    const a = floor(x * c), b = floor(y * c), d = floor(z * c); D.fill(cell * cell * 2.2); B.fill(-1);
    for (let i = a - 1; i <= a + 1; i++) for (let j = b - 1; j <= b + 1; j++) for (let k = d - 1; k <= d + 1; k++) { const q = key(i, j, k); for (let s = start[q], e = start[q + 1]; s < e; s++) {
      const v = item[s], u = v * 3, l = (P[u] - x) ** 2 + (P[u + 1] - y) ** 2 + (P[u + 2] - z) ** 2; if (l >= D[3]) continue;
      if (B[0] === v || B[1] === v || B[2] === v) continue; let m = 3; while (m > 0 && D[m - 1] > l) { D[m] = D[m - 1]; B[m] = B[m - 1]; m--; } D[m] = l; B[m] = v;
    } }
    if (B[0] < 0) { out[o + 4] = 0; return; }
    let px = 0, py = 0, pz = 0, nx = 0, ny = 0, nz = 0, sum = 0; const f = B[0] * 3;
    for (let m = 0; m < 4; m++) { const v = B[m]; if (v < 0) break; const u = v * 3; if (N[u] * N[f] + N[u + 1] * N[f + 1] + N[u + 2] * N[f + 2] < 0.3) continue; const w = 1 / (D[m] + 1e-6); sum += w; px += w * P[u]; py += w * P[u + 1]; pz += w * P[u + 2]; nx += w * N[u]; ny += w * N[u + 1]; nz += w * N[u + 2]; }
    const l = 1 / (sqrt(nx * nx + ny * ny + nz * nz) || 1); nx *= l; ny *= l; nz *= l; out[o] = nx; out[o + 1] = ny; out[o + 2] = nz; out[o + 3] = (nx * px + ny * py + nz * pz) / sum + pad; out[o + 4] = 1;
  }
  /** The nearest of its points that `may` allows, within `far`; -1 if none. */
  function nearest(x, y, z, far, may = null) {
    const r = Math.ceil(far * c), a = floor(x * c), b = floor(y * c), d = floor(z * c); let best = far * far, at = -1;
    for (let i = a - r; i <= a + r; i++) for (let j = b - r; j <= b + r; j++) for (let k = d - r; k <= d + r; k++) { const q = key(i, j, k); for (let s = start[q], e = start[q + 1]; s < e; s++) { const v = item[s], u = v * 3, l = (P[u] - x) ** 2 + (P[u + 1] - y) ** 2 + (P[u + 2] - z) ** 2; if (l < best && (!may || may(v))) { best = l; at = v; } } }
    return at;
  }
  return { plane, nearest, count: n, P, N };
}

/** Everything that holds a cut garment in shape. `stiff(i)`, `weight(i)`: bending stiffness (N m) and weight (kg/m²) at point `i` of the cut; `size(piece)`: how much smaller than cut it wants to be; `hinge(a, b)`: whether the cloth is creased along the side between two knots, and bends freely there. */
export function createNet(garment, { stiff, weight, size = () => 1, hinge = null }) {
  const { flat, faces, sewn, knots, piece } = garment, m = new Float64Array(knots), sides = new Map(), pairs = [], half = new Map();
  for (let t = 0; t < faces.length; t += 3) {
    const v = [faces[t], faces[t + 1], faces[t + 2]], p = v.map((i) => [flat[i * 2], flat[i * 2 + 1]]), area = Math.abs((p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[1][1] - p[0][1]) * (p[2][0] - p[0][0])) / 2, k = size(piece[v[0]]);
    for (let i = 0; i < 3; i++) {
      const a = v[i], b = v[(i + 1) % 3], c = v[(i + 2) % 3], A = sewn[a], B = sewn[b], key = A < B ? A * knots + B : B * knots + A; m[A] += (area * weight(a)) / 3;
      const l = hypot2(p[i], p[(i + 1) % 3]) * k; if (sides.has(key)) { const s = sides.get(key); s[0] += l; s[1]++; } else sides.set(key, [l, 1, piece[a]]);
      if (half.has(key)) { const [c0, l0, e0, area0, a0] = half.get(key); pairs.push([A, B, sewn[c0], sewn[c], l0, e0, area0, a, c0, c, area, a0]); } else half.set(key, [c, null, null, area, a]);
    }
  }
  // sides, from top to bottom later: [knot, knot, length]
  const count = sides.size, S = new Int32Array(count * 2), L = new Float64Array(count); let i = 0; for (const [key, [l, n]] of sides) { S[i * 2] = floor(key / knots); S[i * 2 + 1] = key % knots; L[i++] = l / n; }
  // bends: over the common side of two triangles, from the flat lengths of all their sides
  const len = (a, b) => { const s = sides.get(a < b ? a * knots + b : b * knots + a); return s[0] / s[1]; }, H = [], K = [], C = [];
  for (const [A, B, c0, c1, , , , a] of pairs) {
    if (c0 === c1 || hinge?.(A, B)) continue; const e = len(A, B), a0 = len(A, c0), b0 = len(B, c0), a1 = len(A, c1), b1 = len(B, c1), cot = (o, x, y, area) => (x * x + y * y - o * o) / (4 * area); // of the corner between sides x and y, opposite o
    const s0 = heron(e, a0, b0), s1 = heron(e, a1, b1), cA0 = cot(b0, e, a0, s0), cB0 = cot(a0, e, b0, s0), cA1 = cot(b1, e, a1, s1), cB1 = cot(a1, e, b1, s1);
    const B_ = stiff(a); if (!(B_ > 0)) continue; H.push(A, B, c0, c1); K.push(cB0 + cB1, cA0 + cA1, -cA0 - cB0, -cA1 - cB1); C.push((s0 + s1) / (3 * B_));
  }
  return { knots, m, S, L, H: Int32Array.from(H), K: Float64Array.from(K), C: Float64Array.from(C) };
}
const hypot2 = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const heron = (a, b, c) => { const s = (a + b + c) / 2; return sqrt(Math.max(1e-12, s * (s - a) * (s - b) * (s - c))); };

/**
 * Lets the net hang. `X`: where its knots are, changed in place. `held(i)`: 0 for a knot that stays where it is.
 * `ease`: gravity and stiffness are both scaled by it, which leaves the shape alone and makes cloth that cannot stretch easier to compute.
 * `give`: how much longer a side may get under tension (knits). `grip`: friction.
 */
export function settle(net, X, surface, { steps = 200, dt = 1 / 300, ease = 0.3, gravity = 9.81, damping = 0.02, grip = 0.35, give = 0, held = null, pull = null, every = 4, shrink = 0 } = {}) {
  const { knots, m, S, L, H, K, C } = net, V = new Float64Array(X.length), Q = new Float64Array(X.length), W = new Float64Array(knots), plane = new Float64Array(knots * 5), at = new Float64Array(X.length).fill(1e3), ns = L.length, nh = C.length, order = Int32Array.from(L.keys());
  for (let i = 0; i < knots; i++) W[i] = held && !held(i) ? 0 : 1 / m[i];
  const top = Float64Array.from(order, (i) => Math.max(X[S[i * 2] * 3 + 1], X[S[i * 2 + 1] * 3 + 1])); order.sort((a, b) => top[b] - top[a]);
  const S2 = new Int32Array(ns * 2), WS = new Float64Array(ns * 2), L2 = new Float64Array(ns); order.forEach((k, i) => { S2[i * 2] = S[k * 2] * 3; S2[i * 2 + 1] = S[k * 2 + 1] * 3; L2[i] = L[k]; WS[i * 2] = W[S[k * 2]]; WS[i * 2 + 1] = W[S[k * 2 + 1]]; });
  const inv = 1 / (dt * dt), soft = (give * inv) / ease, G = gravity * ease * dt * dt, keep = 1 - damping, Cb = Float64Array.from(C, (c) => (c * inv) / ease), D = new Float64Array(nh); for (let i = 0; i < nh; i++) { let s = Cb[i]; for (let k = 0; k < 4; k++) s += W[H[i * 4 + k]] * K[i * 4 + k] ** 2; D[i] = 1 / s; }
  for (let step = 0; step < steps; step++) {
    const calm = shrink ? 1 - shrink * Math.max(0, 1 - (2 * step) / steps) : 1;
    for (let i = 0; i < knots; i++) { const o = i * 3; Q[o] = X[o]; Q[o + 1] = X[o + 1]; Q[o + 2] = X[o + 2]; if (!W[i]) continue; X[o] += V[o] * keep; X[o + 1] += V[o + 1] * keep - G; X[o + 2] += V[o + 2] * keep; }
    if (step % every === 0) for (let i = 0, o = 0; i < knots; i++, o += 3) if ((X[o] - at[o]) ** 2 + (X[o + 1] - at[o + 1]) ** 2 + (X[o + 2] - at[o + 2]) ** 2 > 4e-6) { surface.plane(X[o], X[o + 1], X[o + 2], plane, i * 5); at[o] = X[o]; at[o + 1] = X[o + 1]; at[o + 2] = X[o + 2]; } // looked up again only after a move of 2 mm
    pull?.(X, step);
    for (let i = 0; i < nh; i++) {
      const h = i * 4, a = H[h], b = H[h + 1], c = H[h + 2], d = H[h + 3], p = K[h], q = K[h + 1], r = K[h + 2], s = K[h + 3], A = a * 3, B = b * 3, E = c * 3, F = d * 3, f = D[i];
      const x = f * (p * X[A] + q * X[B] + r * X[E] + s * X[F]), y = f * (p * X[A + 1] + q * X[B + 1] + r * X[E + 1] + s * X[F + 1]), z = f * (p * X[A + 2] + q * X[B + 2] + r * X[E + 2] + s * X[F + 2]), wa = W[a] * p, wb = W[b] * q, wc = W[c] * r, wd = W[d] * s;
      X[A] -= wa * x; X[A + 1] -= wa * y; X[A + 2] -= wa * z; X[B] -= wb * x; X[B + 1] -= wb * y; X[B + 2] -= wb * z; X[E] -= wc * x; X[E + 1] -= wc * y; X[E + 2] -= wc * z; X[F] -= wd * x; X[F + 1] -= wd * y; X[F + 2] -= wd * z;
    }
    // down and up again: one way only, the errors of a step would push the next one further and further
    for (let pass = 0; pass < 2; pass++) for (let k = 0; k < ns; k++) {
      const i = pass ? ns - 1 - k : k, a = S2[i * 2], b = S2[i * 2 + 1], x = X[b] - X[a], y = X[b + 1] - X[a + 1], z = X[b + 2] - X[a + 2], l = sqrt(x * x + y * y + z * z), wa = WS[i * 2], wb = WS[i * 2 + 1], w = wa + wb; if (!w || !l) continue;
      const f = (l - L2[i] * calm) / (l * (w + (l > L2[i] ? soft : 0))), fa = f * wa, fb = f * wb; X[a] += fa * x; X[a + 1] += fa * y; X[a + 2] += fa * z; X[b] -= fb * x; X[b + 1] -= fb * y; X[b + 2] -= fb * z;
    }
    for (let i = 0; i < knots; i++) {
      const o = i * 3; if (!W[i]) continue; const p = i * 5; if (plane[p + 4]) {
        const nx = plane[p], ny = plane[p + 1], nz = plane[p + 2], d = plane[p + 3] - nx * X[o] - ny * X[o + 1] - nz * X[o + 2];
        if (d > 0) { X[o] += d * nx; X[o + 1] += d * ny; X[o + 2] += d * nz; let x = X[o] - Q[o], y = X[o + 1] - Q[o + 1], z = X[o + 2] - Q[o + 2]; const u = x * nx + y * ny + z * nz; x -= u * nx; y -= u * ny; z -= u * nz; const s = Math.min(1, (grip * d) / (sqrt(x * x + y * y + z * z) || 1e-9)); X[o] -= s * x; X[o + 1] -= s * y; X[o + 2] -= s * z; }
      }
      let x = X[o] - Q[o], y = X[o + 1] - Q[o + 1], z = X[o + 2] - Q[o + 2]; const l = x * x + y * y + z * z; if (l > 9e-6) { const s = 0.003 / sqrt(l); x *= s; y *= s; z *= s; } V[o] = x; V[o + 1] = y; V[o + 2] = z;
    }
  }
  return X;
}

/** Stretch cloth lies smooth: small folds are pulled flat, in and out only, as seams would wander otherwise. `normals(X)`: of the knots. The surface is not entered. */
export function smoothOut(net, X, surface, passes, normals) {
  const { knots, S, H } = net, next = Array.from({ length: knots }, () => []), rim = new Uint8Array(knots).fill(1), plane = new Float64Array(5), Y = new Float64Array(X.length), inner = new Map(), key = (a, b) => (a < b ? a * knots + b : b * knots + a);
  for (let i = 0; i < S.length; i += 2) { next[S[i]].push(S[i + 1]); next[S[i + 1]].push(S[i]); } for (let i = 0; i < H.length; i += 4) inner.set(key(H[i], H[i + 1]), 1);
  for (let k = 0; k < knots; k++) rim[k] = next[k].some((q) => !inner.has(key(k, q))) ? 1 : 0;
  const by = new Float64Array(knots);
  for (let pass = 0; pass < passes; pass++) {
    const N = normals(X); for (let k = 0; k < knots; k++) { const o = k * 3, q = next[k]; by[k] = 0; if (rim[k] || !q.length) continue; for (let j = 0; j < 3; j++) { let s = 0; for (const v of q) s += X[v * 3 + j]; by[k] += 0.55 * (s / q.length - X[o + j]) * N[o + j]; } }
    for (let k = 0; k < knots; k++) if (rim[k]) { let s = 0, n = 0; for (const v of next[k]) if (!rim[v]) { s += by[v]; n++; } by[k] = n ? s / n : 0; } // an edge goes along with the cloth beside it
    for (let k = 0; k < knots; k++) for (let j = k * 3; j < k * 3 + 3; j++) Y[j] = X[j] + by[k] * N[j];
    for (let k = 0; k < knots; k++) { const o = k * 3; surface.plane(Y[o], Y[o + 1], Y[o + 2], plane, 0); if (!plane[4]) continue; const d = plane[3] - plane[0] * Y[o] - plane[1] * Y[o + 1] - plane[2] * Y[o + 2]; if (d > 0) for (let j = 0; j < 3; j++) Y[o + j] += d * plane[j]; }
    X.set(Y);
  }
  return X;
}

/** How far the sides are from the lengths they were cut with: mean and largest share. */
export function strain(net, X) { let sum = 0, most = 0; const { S, L } = net; for (let i = 0; i < L.length; i++) { const a = S[i * 2] * 3, b = S[i * 2 + 1] * 3, e = Math.hypot(X[a] - X[b], X[a + 1] - X[b + 1], X[a + 2] - X[b + 2]) / L[i] - 1; sum += Math.abs(e); most = Math.max(most, Math.abs(e)); } return { mean: sum / L.length, most }; }

/** The same garment cut finer: `from` hangs as `X`; returns where the knots of `to` are then. */
export function refine(from, X, to) {
  const out = new Float64Array(to.knots * 3), count = new Float64Array(to.knots), cell = 0.03, F = from.flat, grids = from.pieces.map(() => new Map()), key = (a, b) => (a + 500) * 1000 + b + 500;
  for (let t = 0; t < from.faces.length; t += 3) { const v = [0, 1, 2].map((k) => from.faces[t + k] * 2), g = grids[from.piece[v[0] / 2]], x = v.map((i) => F[i]), y = v.map((i) => F[i + 1]); for (let a = floor(Math.min(...x) / cell); a <= floor(Math.max(...x) / cell); a++) for (let b = floor(Math.min(...y) / cell); b <= floor(Math.max(...y) / cell); b++) { const q = key(a, b); if (g.has(q)) g.get(q).push(t); else g.set(q, [t]); } }
  for (let i = 0; i < to.piece.length; i++) {
    const x = to.flat[i * 2], y = to.flat[i * 2 + 1], g = grids[to.piece[i]], a = floor(x / cell), b = floor(y / cell); let best = -Infinity, w = null, face = 0;
    for (let r = 0; r <= 1 && best < -0.05; r++) for (let c = a - r; c <= a + r; c++) for (let d = b - r; d <= b + r; d++) for (const t of g.get(key(c, d)) ?? []) {
      const [A, B, C] = [0, 1, 2].map((k) => from.faces[t + k] * 2), ux = F[B] - F[A], uy = F[B + 1] - F[A + 1], vx = F[C] - F[A], vy = F[C + 1] - F[A + 1], px = x - F[A], py = y - F[A + 1], D = ux * vy - uy * vx, s = (px * vy - py * vx) / D, u = (ux * py - uy * px) / D, m = Math.min(s, u, 1 - s - u); if (m > best) { best = m; w = [1 - s - u, s, u]; face = t; }
    }
    if (!w) continue; const k = to.sewn[i]; count[k]++; for (let q = 0; q < 3; q++) { const v = from.sewn[from.faces[face + q]] * 3; for (let j = 0; j < 3; j++) out[k * 3 + j] += w[q] * X[v + j]; }
  }
  for (let k = 0; k < to.knots; k++) for (let j = 0; j < 3; j++) out[k * 3 + j] /= count[k] || 1; return out;
}
