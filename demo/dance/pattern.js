// A loose satin nightdress on two thin straps, with a V at the front and a wavy hem, drawn on the body in its rest pose. Every row of the
// pattern runs round the body, from the top edge to the hem.
const lerp = (a, b, t) => a + (b - a) * t, smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

/** Convex outline of points [[x, z], ...], anticlockwise seen from above with z to the front. */
function hull(points) {
  const q = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1]), turn = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]), half = (list) => { const h = []; for (const p of list) { while (h.length > 1 && turn(h.at(-2), h.at(-1), p) <= 0) h.pop(); h.push(p); } h.pop(); return h; };
  return [...half(q), ...half(q.reverse())];
}
const girth = (loop) => loop.reduce((t, p, i) => t + Math.hypot(p[0] - loop[(i + 1) % loop.length][0], p[1] - loop[(i + 1) % loop.length][1]), 0);
/** `n` points at even distances, the first in the middle of the back. */
function even(loop, n) {
  let k = 0; loop.forEach((p, i) => { const q = loop[(i + 1) % loop.length]; if (p[0] * q[0] <= 0 && p[1] + q[1] < loop[k][1] + loop[(k + 1) % loop.length][1]) k = i; });
  const a = loop[k], b = loop[(k + 1) % loop.length], t = Math.abs(b[0] - a[0]) > 1e-9 ? a[0] / (a[0] - b[0]) : 0, path = [[0, lerp(a[1], b[1], t)], ...loop.slice(k + 1), ...loop.slice(0, k + 1)], total = girth(path), out = []; let i = 0, at = 0;
  for (let j = 0; j < n; j++) { const want = (total * j) / n; for (;;) { const p = path[i], q = path[(i + 1) % path.length], l = Math.hypot(q[0] - p[0], q[1] - p[1]); if (at + l >= want || i === path.length - 1) { const s = l ? (want - at) / l : 0; out.push([lerp(p[0], q[0], s), lerp(p[1], q[1], s)]); break; } at += l; i++; } }
  return out;
}

/**
 * `skin`: positions; `use(v)`: whether a point belongs to trunk or legs. `marks`: heights in metres { shoulder, bust, waist, hip, knee }.
 * Returns { positions, faces, held, columns, rows }: metres, in the frame of the body; `held`: the points of the top edge and the straps.
 */
export function nightdress(skin, use, marks, { columns = 160, step = 0.0115, ease = 0.014, sweep = 1.62, strapX = 0.085, below = -0.19, waves = 32 } = {}) {
  const pts = []; for (let v = 0; v < skin.length / 3; v++) if (use(v)) pts.push([skin[v * 3], skin[v * 3 + 1], skin[v * 3 + 2]]); const all = []; for (let v = 0; v < skin.length / 3; v++) if (Math.abs(skin[v * 3]) < strapX + 0.02) all.push([skin[v * 3], skin[v * 3 + 1], skin[v * 3 + 2]]); // the straps lie on the top of the shoulders, which the arms carry too
  const grow = (loop, d) => { const c = loop.reduce((t, p) => [t[0] + p[0] / loop.length, t[1] + p[1] / loop.length], [0, 0]); return loop.map((p) => { const l = Math.hypot(p[0] - c[0], p[1] - c[1]); return [p[0] + ((p[0] - c[0]) * d) / l, p[1] + ((p[1] - c[1]) * d) / l]; }); };
  const cuts = new Map(), body = (y) => { const k = Math.round(y / 0.005); if (!cuts.has(k)) { const q = pts.filter((p) => Math.abs(p[1] - k * 0.005) < 0.009).flatMap((p) => [[p[0], p[2]], [-p[0], p[2]]]); cuts.set(k, grow(hull(q), ease)); } return cuts.get(k); };
  const { shoulder, bust, knee } = marks, hem = knee - below, top = bust + 0.112, chest = even(body(bust - 0.01), columns), round = girth(chest), middle = chest.reduce((t, p) => t + p[1] / columns, 0);
  const ring = (y) => { // the widest of the body and of a cloth that falls from the bust to the hem, wider and wider
    let loop = body(y); if (y < bust - 0.01) { const g = lerp(1, sweep / round, (bust - 0.01 - y) / (bust - 0.01 - hem)); loop = hull([...loop, ...chest.map((p) => [p[0] * g, middle + (p[1] - middle) * g])]); }
    const e = even(loop, columns); return e.map((p, i) => { const q = e[(columns - i) % columns]; return [(p[0] - q[0]) / 2, (p[1] + q[1]) / 2]; }); // the same left and right
  };
  const rows = Math.round((top - hem) / step), table = new Map(), at = (y) => { const k = Math.floor(y / 0.01), t = y / 0.01 - k, get = (j) => { if (!table.has(j)) table.set(j, ring(j * 0.01)); return table.get(j); }; const a = get(k), b = get(k + 1); return a.map((p, i) => [lerp(p[0], b[i][0], t), lerp(p[1], b[i][1], t)]); };
  // top edge: highest where the straps begin, down to a V at the front, lower under the arms and straight across the back
  const edge = at(bust + 0.05), wide = Math.max(...edge.map((q) => q[0])), depth = edge.map((p, c) => { const x = Math.abs(p[0]), front = c > columns / 4 && c < (columns * 3) / 4; if (!front) return 0.085; return x < strapX ? 0.066 * (1 - x / strapX) : 0.085 * smooth(strapX, wide * 0.93, x); }), positions = [], faces = [], id = (r, c) => r * columns + ((c + columns) % columns);
  for (let r = 0; r <= rows; r++) for (let c = 0; c < columns; c++) { const y = lerp(top - depth[c], hem, r / rows), p = at(y)[c], l = Math.hypot(p[0], p[1] - middle), w = 1 + (0.011 * [1, 0.5, 0.2][rows - r] * Math.sin((2 * Math.PI * waves * c) / columns) || 0) / l; positions.push([p[0] * w, y, middle + (p[1] - middle) * w]); } // the hem is sewn longer than it needs to be, so it waves
  for (let r = 0; r < rows; r++) for (let c = 0; c < columns; c++) { const a = id(r, c), b = id(r, c + 1), d = id(r + 1, c), e = id(r + 1, c + 1); (r + c) & 1 ? faces.push([a, d, b], [b, d, e]) : faces.push([a, d, e], [a, e, b]); }
  // straps: over the shoulder in the plane of their two ends
  for (const side of [1, -1]) {
    const nearest = (front) => { let k = 0, best = 9; for (let c = 0; c < columns; c++) { const p = positions[c]; if (p[2] > 0.02 !== front && Math.abs(p[0]) < 0.12) { if (front) continue; } const isFront = c > columns / 4 && c < (columns * 3) / 4; if (isFront !== front) continue; const d = Math.abs(p[0] - side * strapX); if (d < best) { best = d; k = c; } } return k; };
    const f = nearest(true), b = nearest(false), order = side, F = [-1, 0, 1].map((o) => id(0, f + o * order)), B = [-1, 0, 1].map((o) => id(0, b - o * order)), from = positions[F[1]], to = positions[B[1]];
    const over = all.filter((p) => Math.abs(p[0] - side * strapX) < 0.013 && p[1] > top - 0.01 && p[1] < shoulder + 0.12).map((p) => [p[2], p[1]]), chain = [[from[2], from[1]]];
    { const all = [[from[2], from[1]], ...over.map(([z, y]) => [z, y + 0.004]), [to[2], to[1]]].sort((p, q) => q[0] - p[0]), up = []; for (const p of all) { if (p[0] > from[2] + 1e-6 || p[0] < to[2] - 1e-6) continue; while (up.length > 1 && (up.at(-1)[0] - up.at(-2)[0]) * (p[1] - up.at(-2)[1]) - (up.at(-1)[1] - up.at(-2)[1]) * (p[0] - up.at(-2)[0]) <= 0) up.pop(); up.push(p); } chain.splice(0, 1, ...up); }
    const along = [0]; for (let i = 1; i < chain.length; i++) along.push(along[i - 1] + Math.hypot(chain[i][0] - chain[i - 1][0], chain[i][1] - chain[i - 1][1])); const total = along.at(-1), n = Math.round(total / 0.0105); let last = F;
    for (let j = 1; j <= n; j++) {
      let line; if (j === n) line = B; else { const s = (total * j) / n; let i = 1; while (along[i] < s) i++; const t = (s - along[i - 1]) / (along[i] - along[i - 1]), z = lerp(chain[i - 1][0], chain[i][0], t), y = lerp(chain[i - 1][1], chain[i][1], t); line = [0, 1, 2].map((o) => { positions.push([lerp(positions[F[o]][0], positions[B[o]][0], j / n), y, z]); return positions.length - 1; }); }
      for (let o = 0; o < 2; o++) { const quad = [last[o], last[o + 1], line[o], line[o + 1]], add = (...t) => faces.push(side > 0 ? t : [t[0], t[2], t[1]]); (j + o) & 1 ? (add(quad[0], quad[1], quad[2]), add(quad[1], quad[3], quad[2])) : (add(quad[0], quad[1], quad[3]), add(quad[0], quad[3], quad[2])); } last = line;
    }
  }
  return { positions: Float32Array.from(positions.flat()), faces: Int32Array.from(faces.flat()), held: Int32Array.from([...Array(columns).keys(), ...Array(positions.length - (rows + 1) * columns).keys()].map((v, i) => (i < columns ? v : v + (rows + 1) * columns))), columns, rows };
}

/** Edges, pairs of triangles that share an edge, and the neighbours of every vertex with itself. */
export function clothTopology(faces, count) {
  const seen = new Map(); for (let t = 0; t < faces.length; t += 3) for (let k = 0; k < 3; k++) { const a = faces[t + k], b = faces[t + ((k + 1) % 3)], key = Math.min(a, b) * count + Math.max(a, b); if (!seen.has(key)) seen.set(key, []); seen.get(key).push(faces[t + ((k + 2) % 3)]); }
  const edges = [], hinges = [], list = Array.from({ length: count }, (_, i) => [i]);
  for (const [key, opposite] of seen) { const a = Math.floor(key / count), b = key % count; edges.push(a, b); list[a].push(b); list[b].push(a); if (opposite.length > 2) throw new Error('three triangles at one edge'); if (opposite.length === 2) hinges.push(opposite[0], opposite[1], a, b); }
  const start = new Int32Array(count + 1); list.forEach((l, i) => { start[i + 1] = start[i] + l.length; }); return { edges: Int32Array.from(edges), hinges: Int32Array.from(hinges), start, next: Int32Array.from(list.flat()) };
}

/** Where points lie on the skin: the nearest triangle that `may(i, triangle)` allows, the place in it, and what is left as seen from that triangle. */
export function onSkin(points, held, skin, faces, may = () => true) {
  const corner = new Int32Array(held.length * 3), place = new Float32Array(held.length * 6), T = faces.length / 3, sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], unit = (a) => { const l = Math.hypot(...a); return a.map((x) => x / l); }, P = (v) => [skin[v * 3], skin[v * 3 + 1], skin[v * 3 + 2]];
  held.forEach((v, i) => {
    const p = [points[v * 3], points[v * 3 + 1], points[v * 3 + 2]]; let best = 9, t = 0; for (let f = 0; f < T; f++) { if (!may(i, f)) continue; let x = 0, y = 0, z = 0; for (let k = 0; k < 3; k++) { const o = faces[f * 3 + k] * 3; x += skin[o] / 3; y += skin[o + 1] / 3; z += skin[o + 2] / 3; } const d = (x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2; if (d < best) { best = d; t = f; } }
    const [a, b, c] = [0, 1, 2].map((k) => P(faces[t * 3 + k])), u = sub(b, a), w = sub(c, a), n = cross(u, w), A = dot(n, n), e = sub(p, a), s = dot(cross(e, w), n) / A, r = dot(cross(u, e), n) / A, x = unit(u), z = unit(n), y = cross(z, x), q = [1 - s - r, s, r].map((k) => Math.min(1, Math.max(0, k))), l = q[0] + q[1] + q[2], g = q.map((k) => k / l), rest = sub(p, [0, 1, 2].map((k) => g[0] * a[k] + g[1] * b[k] + g[2] * c[k]));
    corner.set([faces[t * 3], faces[t * 3 + 1], faces[t * 3 + 2]], i * 3); place.set([...g, dot(rest, x), dot(rest, y), dot(rest, z)], i * 6);
  });
  return { corner, place };
}
