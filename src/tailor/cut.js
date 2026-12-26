// Cutting: flat pieces of cloth, and which of their edges are sewn together.
//
// A piece is an outline in metres, given as named edges in the order one walks round it with the cloth on the left. It is drawn the way it is seen
// from outside on the wearer's left half, or front; `mirror` turns it over for the other side. `cut` fills the outlines with triangles; two edges of
// a seam get the same number of points, whatever their lengths, so the longer one is eased in. `sew` joins them.

const hypot = Math.hypot;
export const lengthOf = (pts) => { let l = 0; for (let i = 1; i < pts.length; i++) l += hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]); return l; };

/** `n + 1` points at even distances along a line of points. */
export function along(pts, n) {
  const total = lengthOf(pts), out = [pts[0].slice()]; let i = 1, at = 0;
  for (let k = 1; k < n; k++) {
    const want = (total * k) / n; let l = hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
    while (at + l < want && i < pts.length - 1) { at += l; i++; l = hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]); }
    const t = l ? (want - at) / l : 0; out.push([pts[i - 1][0] + t * (pts[i][0] - pts[i - 1][0]), pts[i - 1][1] + t * (pts[i][1] - pts[i - 1][1])]);
  }
  out.push(pts.at(-1).slice()); return out;
}
/** A cubic curve from `a` to `d` that leaves towards `b` and arrives from `c`. */
export function curve(a, b, c, d, n = 24) {
  return Array.from({ length: n + 1 }, (_, i) => { const t = i / n, s = 1 - t, p = s * s * s, q = 3 * s * s * t, r = 3 * s * t * t, u = t * t * t; return [p * a[0] + q * b[0] + r * c[0] + u * d[0], p * a[1] + q * b[1] + r * c[1] + u * d[1]]; });
}
export const line = (a, b) => [a, b];

/** Triangles between points of the plane (Delaunay, by sweeping from left to right). */
export function triangulate(pts) {
  const n = pts.length, order = [...pts.keys()].sort((a, b) => pts[a][0] - pts[b][0] || pts[a][1] - pts[b][1]);
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity; for (const [x, y] of pts) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  const d = Math.max(x1 - x0, y1 - y0) || 1, mx = (x0 + x1) / 2, my = (y0 + y1) / 2, all = [...pts, [mx - 20 * d, my - d], [mx, my + 20 * d], [mx + 20 * d, my - d]];
  const round = (a, b, c) => {
    const [ax, ay] = all[a], bx = all[b][0] - ax, by = all[b][1] - ay, cx = all[c][0] - ax, cy = all[c][1] - ay, k = 2 * (bx * cy - by * cx), bb = bx * bx + by * by, cc = cx * cx + cy * cy, ux = (cy * bb - by * cc) / k, uy = (bx * cc - cx * bb) / k;
    return [a, b, c, ax + ux, ay + uy, ux * ux + uy * uy];
  };
  let open = [round(n, n + 1, n + 2)]; const done = [];
  for (const i of order) {
    const [x, y] = all[i], sides = new Map(), keep = [];
    for (const t of open) {
      const dx = x - t[3]; if (dx > 0 && dx * dx > t[5]) { done.push(t); continue; }
      const dy = y - t[4]; if (dx * dx + dy * dy - t[5] > 1e-13) { keep.push(t); continue; }
      for (let k = 0; k < 3; k++) { const a = t[k], b = t[(k + 1) % 3], back = b * (n + 3) + a; if (sides.has(back)) sides.delete(back); else sides.set(a * (n + 3) + b, [a, b]); }
    }
    for (const [a, b] of sides.values()) { const t = round(a, b, i); if (Number.isFinite(t[5])) keep.push(t); }
    open = keep;
  }
  const out = [];
  for (const [a, b, c] of [...done, ...open]) if (a < n && b < n && c < n) { const s = (pts[b][0] - pts[a][0]) * (pts[c][1] - pts[a][1]) - (pts[b][1] - pts[a][1]) * (pts[c][0] - pts[a][0]); if (Math.abs(s) > 1e-10) out.push(s > 0 ? [a, b, c] : [a, c, b]); }
  return out;
}

export function inside(loop, x, y) { let c = false; for (let i = 0, j = loop.length - 1; i < loop.length; j = i++) { const [ax, ay] = loop[i], [bx, by] = loop[j]; if (ay > y !== by > y && x < ((bx - ax) * (y - ay)) / (by - ay) + ax) c = !c; } return c; }
function near(loop, x, y) { let best = Infinity; for (let i = 0, j = loop.length - 1; i < loop.length; j = i++) { const [ax, ay] = loop[j], ux = loop[i][0] - ax, uy = loop[i][1] - ay, t = Math.min(1, Math.max(0, ((x - ax) * ux + (y - ay) * uy) / (ux * ux + uy * uy || 1))); best = Math.min(best, (ax + t * ux - x) ** 2 + (ay + t * uy - y) ** 2); } return Math.sqrt(best); }

/** Fill one piece. `counts[edge]`: how many sides each of its edges gets. */
function fill(piece, h, counts) {
  const pts = [], edges = {}; for (const [name, line] of piece.edges) { const p = along(line, counts[name]), ids = []; for (let i = 0; i < p.length - 1; i++) { ids.push(pts.length); pts.push(p[i]); } edges[name] = ids; }
  const border = pts.length, loop = pts.slice(), names = piece.edges.map(([n]) => n); names.forEach((n, i) => edges[n].push(edges[names[(i + 1) % names.length]][0]));
  const xs = loop.map((p) => p[0]), ys = loop.map((p) => p[1]), x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys), dy = (h * Math.sqrt(3)) / 2, rows = Math.max(1, Math.round((y1 - y0) / dy)), mid = (x0 + x1) / 2;
  for (let r = 0; r <= rows; r++) { const y = y0 + ((y1 - y0) * r) / rows, half = Math.ceil((x1 - x0) / 2 / h) + 1; for (let k = -half; k <= half; k++) { const x = mid + (k + (r & 1 ? 0.5 : 0)) * h + 1e-6 * Math.sin(r * 12.9 + k * 78.2); if (inside(loop, x, y) && near(loop, x, y) > 0.58 * h) pts.push([x, y]); } }
  const tris = triangulate(pts).filter(([a, b, c]) => !(a < border && b < border && c < border) || inside(loop, (pts[a][0] + pts[b][0] + pts[c][0]) / 3, (pts[a][1] + pts[b][1] + pts[c][1]) / 3));
  return { pts, tris, edges, border };
}

/**
 * `pieces`: { name, edges: [[name, points], ...], mirror, h }. `seams`: [[piece, edge], [piece, edge], turned]; `turned` if the two run in opposite
 * directions. Returns the garment: `flat` (two numbers for each point, as cut), `faces`, `sewn[i]` (the knot point `i` belongs to), `knots` (how
 * many), `piece[i]`, and `edge(piece, name)`: the points of an edge.
 */
export function cut(pieces, seams, h) {
  const counts = new Map(pieces.map((p) => [p.name, {}])), byName = new Map(pieces.map((p) => [p.name, p])), length = (p, e) => { const f = byName.get(p)?.edges.find(([n]) => n === e); if (!f) throw new Error(`no edge ${p}.${e}`); return lengthOf(f[1]); };
  const groups = new Map(), find = (k) => { while (groups.get(k) !== k) k = groups.get(k); return k; };
  for (const p of pieces) for (const [e] of p.edges) groups.set(`${p.name}|${e}`, `${p.name}|${e}`); for (const [a, b] of seams) groups.set(find(a.join('|')), find(b.join('|')));
  const need = new Map(); for (const p of pieces) for (const [e] of p.edges) { const g = find(`${p.name}|${e}`); need.set(g, Math.max(need.get(g) ?? 1, Math.round(length(p.name, e) / (p.h ?? h)))); }
  for (const p of pieces) for (const [e] of p.edges) counts.get(p.name)[e] = need.get(find(`${p.name}|${e}`));
  const flat = [], faces = [], piece = [], start = [], meshes = pieces.map((p) => fill(p, p.h ?? h, counts.get(p.name)));
  meshes.forEach((m, k) => { const o = flat.length / 2; start.push(o); for (const [x, y] of m.pts) { flat.push(x, y); piece.push(k); } for (const [a, b, c] of m.tris) pieces[k].mirror ? faces.push(o + a, o + c, o + b) : faces.push(o + a, o + b, o + c); });
  const n = piece.length, to = Int32Array.from({ length: n }, (_, i) => i), root = (i) => { while (to[i] !== i) i = to[i]; return i; };
  const edge = (p, e) => { const k = pieces.findIndex((q) => q.name === p); return meshes[k].edges[e].map((i) => i + start[k]); };
  for (const [a, b, turned] of seams) { const p = edge(...a), q = edge(...b); if (turned) q.reverse(); p.forEach((v, i) => { const x = root(v), y = root(q[i]); if (x !== y) to[Math.max(x, y)] = Math.min(x, y); }); }
  const sewn = new Int32Array(n), id = new Map(); for (let i = 0; i < n; i++) { const r = root(i); if (!id.has(r)) id.set(r, id.size); sewn[i] = id.get(r); }
  return { pieces, seams, flat: Float32Array.from(flat), faces: Uint32Array.from(faces), piece: Int32Array.from(piece), sewn, knots: id.size, edge, start: [...start, n] };
}
