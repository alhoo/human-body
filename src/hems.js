// Even hems.
//
// Clothes are cut from the skin, so their edges have the corners of its triangles, and where skin that lay folded is stretched, as in an armpit under
// a raised arm, each of them grows. The edge of real cloth is sewn and lies under tension: it runs evenly. Here an edge is evened out along itself,
// without drawing it together: long bends stay, bumps shorter than a few centimetres go. The cloth beside it goes along.
import { smoothstep } from './vendor/geometry.js';

const EVEN = 0.018;   // metres along the edge over which it is evened out
const STEP = 0.004;   // of the points it is measured at
const MOST = 0.012;   // an edge moves no further than this: the skin below is drawn only a little way under the cloth
const BESIDE = 0.028; // cloth this near the edge goes along

/** The sides of triangles no other triangle shares, as pairs of points in the order they are run through. */
export function edgesOf(indices, count) {
  const sides = new Set(), out = []; for (let t = 0; t < indices.length; t++) sides.add(indices[t] * count + indices[t % 3 === 2 ? t - 2 : t + 1]);
  for (const s of sides) { const b = s % count, a = (s - b) / count; if (!sides.has(b * count + a)) out.push([a, b]); } return out;
}

/** `indices`, `rest`: the cloth; `much`: 0 to 1 for each of its points, how much its edge is evened out there; everywhere if left out. Returns `even(X, up)`, which evens out its edges in place: `X` its points as they lie, `up` the direction out of the skin at each.
 *  `even.keep(X, up)`: this is how its edges should lie. From then on only what bending adds to them is evened out. */
export function createEvenHems(indices, rest, much = null) {
  const count = rest.length / 3, next = new Map(edgesOf(indices, count)), loops = [], seen = new Set();
  for (const s of next.keys()) { const l = []; let v = s; while (v !== undefined && !seen.has(v)) { seen.add(v); l.push(v); v = next.get(v); } if (l.length > 12 && v === s && (!much || l.some((e) => much[e] > 0))) loops.push(Int32Array.from(l)); }
  const edge = Int32Array.from(loops.flatMap((l) => [...l])), place = new Map([...edge].map((v, i) => [v, i])), move = new Float32Array(edge.length * 3);
  // what lies beside the edge: up to three points of the edge it goes along with, and how far
  const beside = [], along = [], share = [];
  for (let v = 0; v < count; v++) {
    if (place.has(v) || (much && !much[v])) continue; const near = [];
    for (let i = 0; i < edge.length; i++) { const e = edge[i] * 3, x = rest[e] - rest[v * 3], y = rest[e + 1] - rest[v * 3 + 1], z = rest[e + 2] - rest[v * 3 + 2], d = x * x + y * y + z * z; if (d < BESIDE * BESIDE) near.push([Math.sqrt(d), i]); }
    if (!near.length) continue; near.sort((a, b) => a[0] - b[0]); const w = [0, 1, 2].map((k) => (near[k] ? 1 / (near[k][0] + 1e-4) ** 2 : 0)), all = smoothstep(BESIDE, 0, near[0][0]) / (w[0] + w[1] + w[2]);
    beside.push(v); for (let k = 0; k < 3; k++) { along.push((near[k]?.[1] ?? 0) * 3); share.push(w[k] * all); }
  }
  const most = 1500, line = new Float32Array(most * 3), reach = Math.ceil((3 * EVEN) / STEP);

  const F = new Float32Array(9); let kept = null;
  /** Three directions that turn with the edge at point `i` of loop `l`: along it, out of the skin, and across. */
  function frame(X, up, l, i) {
    const n = l.length, a = l[(i + n - 1) % n] * 3, b = l[(i + 1) % n] * 3, o = l[i] * 3; let x = X[b] - X[a], y = X[b + 1] - X[a + 1], z = X[b + 2] - X[a + 2], d = Math.hypot(x, y, z) || 1; x /= d; y /= d; z /= d;
    let u = up[o], v = up[o + 1], w = up[o + 2]; if (u * u + v * v + w * w < 0.01) { u = Math.abs(x) < 0.6 ? 1 : 0; v = 1 - u; w = 0; }
    d = u * x + v * y + w * z; u -= d * x; v -= d * y; w -= d * z; d = Math.hypot(u, v, w) || 1; u /= d; v /= d; w /= d;
    F[0] = x; F[1] = y; F[2] = z; F[3] = u; F[4] = v; F[5] = w; F[6] = y * w - z * v; F[7] = z * u - x * w; F[8] = x * v - y * u;
  }
  /** Works out how far each point of the edges has to go. */
  function measure(X, up) {
    let first = 0;
    for (const l of loops) {
      const n = l.length, at = new Float32Array(n + 1);
      for (let i = 0; i < n; i++) { const a = l[i] * 3, b = l[(i + 1) % n] * 3; at[i + 1] = at[i] + Math.hypot(X[b] - X[a], X[b + 1] - X[a + 1], X[b + 2] - X[a + 2]); }
      const m = Math.min(most, Math.max(8, Math.round(at[n] / STEP))), step = at[n] / m;
      for (let j = 0, i = 0; j < m; j++) { while (i < n - 1 && at[i + 1] < j * step) i++; const a = l[i] * 3, b = l[(i + 1) % n] * 3, t = (j * step - at[i]) / (at[i + 1] - at[i] || 1); for (let k = 0; k < 3; k++) line[j * 3 + k] = X[a + k] + t * (X[b + k] - X[a + k]); }
      for (let i = 0; i < n; i++) {
        const c = Math.round(at[i] / step); let x = 0, y = 0, z = 0, sum = 0;
        for (let j = c - reach; j <= c + reach; j++) {
          const d = ((j * step - at[i]) / EVEN) ** 2, w = 2 * Math.exp(-d / 2) - Math.SQRT1_2 * Math.exp(-d / 4), q = (((j % m) + m) % m) * 3; // the second bell takes back what the first draws together
          sum += w; x += w * line[q]; y += w * line[q + 1]; z += w * line[q + 2];
        }
        const o = l[i] * 3; x = x / sum - X[o]; y = y / sum - X[o + 1]; z = z / sum - X[o + 2];
        const u = Math.min(0, x * up[o] + y * up[o + 1] + z * up[o + 2]); x -= u * up[o]; y -= u * up[o + 1]; z -= u * up[o + 2]; // never into the skin
        const f = (much ? much[l[i]] : 1) / Math.hypot(1, Math.hypot(x, y, z) / MOST), e = (first + i) * 3; move[e] = f * x; move[e + 1] = f * y; move[e + 2] = f * z;
      }
      first += n;
    }
  }
  function even(X, up) {
    measure(X, up);
    if (kept) { let e = 0; for (const l of loops) for (let i = 0; i < l.length; i++, e += 3) { frame(X, up, l, i); for (let k = 0; k < 3; k++) move[e + k] -= kept[e] * F[k] + kept[e + 1] * F[3 + k] + kept[e + 2] * F[6 + k]; } }
    for (let i = 0; i < edge.length; i++) { const o = edge[i] * 3; X[o] += move[i * 3]; X[o + 1] += move[i * 3 + 1]; X[o + 2] += move[i * 3 + 2]; }
    for (let i = 0; i < beside.length; i++) { const o = beside[i] * 3; for (let k = i * 3; k < i * 3 + 3; k++) { const e = along[k], w = share[k]; X[o] += w * move[e]; X[o + 1] += w * move[e + 1]; X[o + 2] += w * move[e + 2]; } }
  }
  even.keep = (X, up) => { measure(X, up); kept = new Float32Array(move.length); let e = 0; for (const l of loops) for (let i = 0; i < l.length; i++, e += 3) { frame(X, up, l, i); for (let r = 0; r < 3; r++) kept[e + r] = move[e] * F[r * 3] + move[e + 1] * F[r * 3 + 1] + move[e + 2] * F[r * 3 + 2]; } };
  return even;
}
