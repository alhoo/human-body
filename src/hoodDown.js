// A hood lying down.
//
// Its edge, which frames the face when it is up, runs around the neck from the throat to the nape and stands a little off it; from there the hood
// hangs as a flat bag down the upper back. It is built as a grid: around the neck, and at each angle along a profile that starts at the neckline,
// goes into the bag, up to the edge, over it, and down on the outside to where the bag ends on the back. The profiles are laid out on the body itself,
// along the line in which an upright half-plane through the neck cuts it, so the hood lies on any body.
import { clamp, computeNormals, noise3, smoothstep, writeSkin } from './vendor/geometry.js';

// From the throat (0) over the side of the neck (0.5) to the nape (1), in metres for a body of usual size: how far down the hood reaches, how far
// from the neckline its edge runs, how high that stands, and how thick the bag is.
const SHAPE = [
  { at: 0, reach: 0.026, edge: 0.006, high: 0.009, thick: 0.007 },
  { at: 0.22, reach: 0.04, edge: 0.013, high: 0.018, thick: 0.014 },
  { at: 0.45, reach: 0.058, edge: 0.023, high: 0.028, thick: 0.023 },
  { at: 0.62, reach: 0.096, edge: 0.031, high: 0.031, thick: 0.031 },
  { at: 0.78, reach: 0.158, edge: 0.036, high: 0.032, thick: 0.038 },
  { at: 0.9, reach: 0.19, edge: 0.039, high: 0.03, thick: 0.041 },
  { at: 1, reach: 0.2, edge: 0.04, high: 0.029, thick: 0.042 },
];
const COLUMNS = 64, STEP = 0.0025, BENT = 0.03; // the body's normal is taken over so many metres to each side, as the cloth bridges the hollow at the neck
const ROWS = [0, 0.3, 0.55, 0.75, 0.88, 1, 1.12, 1.25, 1.45, 1.7, 2, 2.3, 2.6, 2.9, 3.2, 3.5, 3.75, 3.9, 4, 4.2]; // along the profile: 0 neckline, 1 edge, 4 end of the bag

function shapeAt(a) {
  let i = 0; while (i < SHAPE.length - 2 && a > SHAPE[i + 1].at) i++;
  const p = SHAPE[i], q = SHAPE[i + 1], t = smoothstep(p.at, q.at, a) * 0.4 + clamp((a - p.at) / (q.at - p.at), 0, 1) * 0.6;
  return { reach: p.reach + t * (q.reach - p.reach), edge: p.edge + t * (q.edge - p.edge), high: p.high + t * (q.high - p.high), thick: p.thick + t * (q.thick - p.thick) };
}

/** The line in which the upright half-plane at angle `th` about the neck cuts the body, from the neck outward and down, at even steps. */
function profile(body, near, neckZ, th, long) {
  const { positions: P } = body, sin = Math.sin(th), cos = Math.cos(th), nodes = new Map(), links = new Map();
  const off = (v) => P[v * 3] * cos - (P[v * 3 + 2] - neckZ) * sin || 1e-9;
  for (let f = 0; f < near.length; f += 3) {
    const cut = [];
    for (let k = 0; k < 3; k++) {
      const a = Math.min(near[f + k], near[f + ((k + 1) % 3)]), b = Math.max(near[f + k], near[f + ((k + 1) % 3)]), da = off(a), db = off(b); if (da > 0 === db > 0) continue;
      const key = `${a},${b}`, t = da / (da - db); cut.push(key);
      if (!nodes.has(key)) { const p = [0, 1, 2].map((q) => P[a * 3 + q] + t * (P[b * 3 + q] - P[a * 3 + q])); nodes.set(key, { r: p[0] * sin + (p[2] - neckZ) * cos, y: p[1], a, b, t }); links.set(key, []); }
    }
    if (cut.length === 2 && nodes.get(cut[0]).r > 0 && nodes.get(cut[1]).r > 0) { links.get(cut[0]).push(cut[1]); links.get(cut[1]).push(cut[0]); }
  }
  let at = null; for (const [k, n] of nodes) if (n.r > 0 && links.get(k).length && (!at || n.y > nodes.get(at).y)) at = k;
  const line = [], seen = new Set(), s = [0]; while (at && !seen.has(at)) { seen.add(at); line.push(nodes.get(at)); at = links.get(at).find((k) => !seen.has(k)); }
  if (line.length < 4) return null; for (let i = 1; i < line.length; i++) s.push(s[i - 1] + Math.hypot(line[i].r - line[i - 1].r, line[i].y - line[i - 1].y));
  const out = []; for (let d = 0, i = 0; d < Math.min(long, s.at(-1)); d += STEP) { while (s[i + 1] < d) i++; const t = (d - s[i]) / (s[i + 1] - s[i] || 1), p = line[i], q = line[i + 1]; out.push({ r: p.r + t * (q.r - p.r), y: p.y + t * (q.y - p.y), from: t < 0.5 ? p : q }); }
  return out;
}

/** `body`: `{ positions, indices, skinIndex, skinWeight }`; `s`: size of the body, `neckZ`: where its neck stands, `top`: height on the neck above all clothes; `layers`: the clothes the hood lies on, its own
 *  first, each `{ field(x, y, z), offset, collar }`; `front`: angle at which it begins beside the throat; below 0 its ends lie across each other there. `bones`: `{ head, neck }`. Returns a part like the others in wardrobe.js. */
export function hoodDown(body, { s, neckZ, top, layers, front = 0.14, bones }) {
  const { positions: P, indices: I, skinIndex: K, skinWeight: W } = body, near = [], rows = ROWS.length, V = [], from = [], hem = [], source = [];
  for (let t = 0; t < I.length; t += 3) if ([0, 1, 2].every((k) => P[I[t + k] * 3 + 1] < top && P[I[t + k] * 3 + 1] > top - 0.42 * s && Math.abs(P[I[t + k] * 3]) < 0.26 * s)) near.push(I[t], I[t + 1], I[t + 2]);
  for (let c = 0; c < COLUMNS; c++) {
    const th = front + ((2 * Math.PI - 2 * front) * c) / (COLUMNS - 1), a = clamp(1 - Math.abs(th - Math.PI) / Math.PI, 0, 1), form = shapeAt(clamp((a * Math.PI - front) / (Math.PI - Math.max(0, front)), 0, 1)), line = profile(body, near, neckZ, th, 0.42 * s); if (!line) return null;
    const sin = Math.sin(th), cos = Math.cos(th), starts = layers.map((l) => { let i = 0; while (i < line.length - 1 && l.field(line[i].r * sin, line[i].y, neckZ + line[i].r * cos) < 0) i++; return i; }), first = starts[0], end = line.length - 1, bent = Math.round(BENT / STEP);
    const place = (d, h) => { // `d` metres along the body from the neckline, `h` off it
      const i = clamp(first + d / STEP, 0, end), j = Math.min(end - 1, Math.floor(i)), t = i - j, p = line[j], q = line[j + 1], u = line[Math.max(0, j - bent)], v = line[Math.min(end, j + bent)], l = Math.hypot(v.r - u.r, v.y - u.y) || 1;
      return { r: p.r + t * (q.r - p.r) - ((v.y - u.y) / l) * h, y: p.y + t * (q.y - p.y) + ((v.r - u.r) / l) * h, from: p.from };
    };
    const cloth = (d) => layers.reduce((m, l, k) => { const e = d - (starts[k] - first) * STEP; return Math.max(m, (l.offset + (k ? l.collar ?? 0 : 0) * clamp(1 - e / 0.035, 0, 1)) * smoothstep(-0.006, -0.001, e)); }, layers[0].offset); // height of the clothes there
    const upper = layers.length > 1 ? Math.min(0, (starts[1] - first) * STEP) - 0.01 : 0, across = front < 0 ? 0.004 * smoothstep(Math.PI * 2 - 0.5, Math.PI * 2 - 0.1, th) : 0;
    for (const q of ROWS) {
      const L = form.reach * s, e = form.edge * s, over = clamp((q - 1) / 3, 0, 1); let d, h;
      if (q <= 1) { d = upper + (e - upper) * q ** (layers.length > 1 ? 1.4 : 0.8); h = layers[0].offset - 0.002 + (form.high * s + cloth(e) - layers[0].offset) * q ** 1.7; if (layers.length > 1 && q) h = Math.max(h, cloth(Math.max(d, upper + 0.012)) + 0.004); } // inside: down between the neck and the bag
      else { // outside: from the edge over the back of the bag to its end
        d = e + (L - e) * Math.min(1, over); const drop = Math.sqrt(Math.max(0, 1 - over ** 3)), thick = form.high * (1 - smoothstep(0, 0.45, over)) + form.thick * smoothstep(0, 0.45, over);
        h = cloth(d) + (q > 4 ? -0.004 : thick * s * drop); if (q > 4) d -= 0.006 * s;
      }
      const soft = Math.sin(Math.PI * over) * (0.0035 * Math.sin(th * 7 + over * 5) * smoothstep(0.3, 0.6, a) + 0.004 * (noise3(sin * 3 + 5, over * 2.5, cos * 3) - 0.5)); // it lies in soft folds
      const p = place(d, h + soft * s + (q > 4 ? 0 : across)); V.push(p.r * sin, p.y, neckZ + p.r * cos); from.push(p.from); source.push(p.from.t < 0.5 ? p.from.a : p.from.b); hem.push(q <= 1 ? 0.35 + 0.65 * (1 - q) : clamp(1 - (q - 1) / 0.45, 0, 1));
    }
  }
  const X = new Float32Array(V), n = X.length / 3, idx = [], skinIndex = new Uint16Array(n * 4), skinWeight = new Float32Array(n * 4);
  for (let pass = 0; pass < 10; pass++) { const Y = X.slice(); for (let c = 1; c < COLUMNS - 1; c++) for (let r = 0; r < rows; r++) for (let k = 0; k < 3; k++) { const o = (c * rows + r) * 3 + k; X[o] = 0.5 * Y[o] + 0.25 * (Y[o - rows * 3] + Y[o + rows * 3]); } }
  for (let c = 0; c < COLUMNS - 1; c++) for (let r = 0; r < rows - 1; r++) { const a = c * rows + r, b = a + 1, d = a + rows, e = d + 1; idx.push(a, b, d, b, e, d); }
  const N = computeNormals(X, idx), mid = ((COLUMNS >> 1) * rows + 11) * 3; if (N[mid + 2] > 0) for (let t = 0; t < idx.length; t += 3) [idx[t + 1], idx[t + 2]] = [idx[t + 2], idx[t + 1]]; // the back of the bag faces back
  for (let i = 0; i < n; i++) { // it moves with the skin it lies on, evened out over its neighbours; the head turns without it
    const sum = new Map(), c = Math.floor(i / rows), r = i % rows; for (let e = -2; e <= 2; e++) { const q = from[clamp(c + e, 0, COLUMNS - 1) * rows + r]; for (const [v, w] of [[q.a, 1 - q.t], [q.b, q.t]]) for (let k = v * 4; k < v * 4 + 4; k++) if (W[k]) { const b = K[k] === bones.head ? bones.neck : K[k]; sum.set(b, (sum.get(b) ?? 0) + w * W[k]); } }
    writeSkin(skinIndex, skinWeight, i, [...sum]);
  }
  return { positions: X, indices: new Uint32Array(idx), skinIndex, skinWeight, hem: new Float32Array(hem), part: new Float32Array(n), source: Int32Array.from(source), stiff: new Float32Array(n).fill(1) };
}
