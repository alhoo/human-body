// Trim: what is sewn onto a garment after it is made. Pockets, flaps, cuffs, belt loops and belts are pieces of cloth of their own, drawn in the
// coordinates of the piece they lie on; they follow its folds and stand a little off it, with a rounded edge. Buttons, rivets and buckles are metal.
import { cut, curve } from './cut.js';

const { floor, hypot } = Math;

/** Finds the triangle of a piece under a point of its cut. */
export function finder(g) {
  const cell = 0.02, F = g.flat, grids = g.pieces.map(() => new Map()), key = (a, b) => (a + 500) * 1000 + b + 500;
  for (let t = 0; t < g.faces.length; t += 3) { const v = [0, 1, 2].map((k) => g.faces[t + k] * 2), m = grids[g.piece[v[0] / 2]], x = v.map((i) => F[i]), y = v.map((i) => F[i + 1]); for (let a = floor(Math.min(...x) / cell); a <= floor(Math.max(...x) / cell); a++) for (let b = floor(Math.min(...y) / cell); b <= floor(Math.max(...y) / cell); b++) { const q = key(a, b); if (m.has(q)) m.get(q).push(t); else m.set(q, [t]); } }
  /** Knots under point (x, y) of piece number `p`, and their shares. */
  return (p, x, y) => {
    let best = -Infinity, w = null, face = 0; const a = floor(x / cell), b = floor(y / cell);
    for (let r = 0; r <= 2 && best < -0.02; r++) for (let c = a - r; c <= a + r; c++) for (let d = b - r; d <= b + r; d++) for (const t of grids[p].get(key(c, d)) ?? []) { const [A, B, C] = [0, 1, 2].map((k) => g.faces[t + k] * 2), ux = F[B] - F[A], uy = F[B + 1] - F[A + 1], vx = F[C] - F[A], vy = F[C + 1] - F[A + 1], px = x - F[A], py = y - F[A + 1], D = ux * vy - uy * vx, s = (px * vy - py * vx) / D, u = (ux * py - uy * px) / D, m = Math.min(s, u, 1 - s - u); if (m > best) { best = m; w = [1 - s - u, s, u]; face = t; } }
    if (!w) return null; const q = w.map((e) => Math.min(1.5, Math.max(-0.5, e))), l = q[0] + q[1] + q[2]; return { knots: [0, 1, 2].map((k) => g.sewn[g.faces[face + k]]), share: q.map((e) => e / l) };
  };
}

/** A rectangle with rounded corners, or cut-off ones, as an outline: `r` at the bottom, `top` at the top. */
export function plate(x0, y0, x1, y1, { r = 0.008, top = 0, cutoff = false } = {}) {
  const corner = (ax, ay, bx, by, cx, cy) => (cutoff ? [[ax, ay], [cx, cy]] : curve([ax, ay], [ax + (bx - ax) * 0.55, ay + (by - ay) * 0.55], [cx + (bx - cx) * 0.55, cy + (by - cy) * 0.55], [cx, cy], 6)), pts = [];
  if (r) pts.push(...corner(x0, y0 + r, x0, y0, x0 + r, y0)); else pts.push([x0, y0]); if (r) pts.push(...corner(x1 - r, y0, x1, y0, x1, y0 + r)); else pts.push([x1, y0]);
  if (top) pts.push(...corner(x1, y1 - top, x1, y1, x1 - top, y1)); else pts.push([x1, y1]); if (top) pts.push(...corner(x0 + top, y1, x0, y1, x0, y1 - top)); else pts.push([x0, y1]); return pts;
}

/**
 * `patches`: { on: piece, outline, high: metres it stands off, lift(x, y): more of that, open: whether a side of the outline has an edge, `at(x, y)`: [piece, x, y] if it reaches over a seam }.
 * They become pieces of the garment sheet. Returns them cut, to be laid on by `layPatches`.
 */
export function cutPatches(patches, h = 0.006) {
  return patches.map((p, i) => { const ring = [...p.outline, p.outline[0]], n = p.sides ?? 1, edges = n === 1 ? [['a', ring.slice(0, Math.ceil(ring.length / 2) + 1)], ['b', ring.slice(Math.ceil(ring.length / 2))]] : null; const name = `patch${i}`, piece = { name, mirror: p.mirror, h: p.h ?? h, edges }; return { ...p, piece, g: cut([piece], [], p.h ?? h) }; });
}
const RIM = [[0, 0], [0.4, -0.16], [0.55, -0.5], [0.45, -1.25]]; // out from the edge and down, in thicknesses

/** Points of a patch on the cloth: calls `add(knots, share, off, out, tilt, u, v)` for each and returns its triangles as numbers of those calls. */
export function layPatch(patch, find, numberOf, add) {
  const { g, on, high, lift, at } = patch, F = [], ids = [], place = (x, y) => { const [p, a, b] = at ? at(x, y) : [on, x, y]; return find(numberOf(p), a, b); }, loop = [...g.edge(patch.piece.name, 'a').slice(0, -1), ...g.edge(patch.piece.name, 'b').slice(0, -1)];
  for (let i = 0; i < g.piece.length; i++) { const x = g.flat[i * 2], y = g.flat[i * 2 + 1], w = place(x, y); ids.push(w ? add(w, high + (lift?.(x, y) ?? 0), 0, 0, x, y) : -1); }
  for (let t = 0; t < g.faces.length; t += 3) { const f = [0, 1, 2].map((k) => ids[g.faces[t + k]]); if (f.every((v) => v >= 0)) F.push(...f); }
  // the edge goes round and down to the cloth
  const n = loop.length, P = loop.map((i) => [g.flat[i * 2], g.flat[i * 2 + 1]]), rows = P.map(([x, y], i) => { const a = P[(i + n - 1) % n], b = P[(i + 1) % n]; let ox = b[1] - a[1], oy = a[0] - b[0]; const l = hypot(ox, oy) || 1; ox /= l; oy /= l; const t = Math.min(high, 0.0026); return RIM.map(([out, down], r) => { if (!r) return ids[loop[i]]; const d = out * t, w = place(x + ox * d, y + oy * d); return w ? add(w, (high + (lift?.(x, y) ?? 0)) * (r === RIM.length - 1 ? 0 : 1) + (r === RIM.length - 1 ? -0.0002 : down * t), [0, 0.7, 1, 1][r], [ox, oy], x, y) : -1; }); });
  const turn = patch.piece.mirror; for (let i = 0; i < n; i++) for (let r = 1; r < RIM.length; r++) { const j = (i + 1) % n, q = [rows[i][r - 1], rows[j][r - 1], rows[i][r], rows[j][r]]; if (q.some((v) => v < 0)) continue; const [a, b, c, d] = q; if (turn) F.push(a, b, c, b, d, c); else F.push(a, c, b, b, c, d); }
  return F;
}

/** Metal parts, in metres: turned ones as profiles [radius, height], bent ones as a wire along a path. */
const TURNED = {
  button: { profile: [[0, 0.0030], [0.0030, 0.0031], [0.0052, 0.0029], [0.0062, 0.0036], [0.0078, 0.0037], [0.0086, 0.0028], [0.0088, 0.0014], [0.0084, 0]], round: 28 },
  big: { profile: [[0, 0.0034], [0.0055, 0.0034], [0.0092, 0.0031], [0.0104, 0.0042], [0.0132, 0.0043], [0.0143, 0.0033], [0.0146, 0.0016], [0.0140, 0]], round: 36 },
  rivet: { profile: [[0, 0.0019], [0.0011, 0.0020], [0.0017, 0.0013], [0.0026, 0.0013], [0.0036, 0.0016], [0.0043, 0.0009], [0.0044, 0]], round: 18 },
  eyelet: { profile: [[0.0026, 0.0002], [0.0027, 0.0012], [0.0034, 0.0017], [0.0045, 0.0014], [0.0052, 0.0004], [0.0052, -0.0004]], round: 24 },
};
const BENT = {
  buckle: [{ path: plate(-0.017, -0.0235, 0.017, 0.0235, { r: 0.004, top: 0.004 }).map(([x, y]) => [x, y, 0.0024]), closed: true, w: 0.0030, h: 0.0017 }, { path: [[-0.017, 0, 0.0036], [-0.006, 0, 0.0052], [0.008, 0, 0.0050], [0.019, 0, 0.0046]], w: 0.0014, h: 0.0012 }],
};
/** Points, directions and triangles of a metal part: x along the cloth, y up along it, z out of it. */
export function metal(kind) {
  const V = [], N = [], F = [];
  if (TURNED[kind]) {
    const { profile, round } = TURNED[kind];
    profile.forEach(([r, h], i) => { const [rp, hp] = profile[Math.max(0, i - 1)], [rn, hn] = profile[Math.min(profile.length - 1, i + 1)], l = hypot(rn - rp, hn - hp) || 1; for (let c = 0; c < round; c++) { const a = (c / round) * 2 * Math.PI, x = Math.cos(a), y = Math.sin(a); V.push([r * x, r * y, h]); N.push([(-(hn - hp) / l) * x, (-(hn - hp) / l) * y, (rn - rp) / l]); } });
    for (let r = 1; r < profile.length; r++) for (let c = 0; c < round; c++) { const a = (r - 1) * round + c, b = (r - 1) * round + ((c + 1) % round); F.push([a, a + round, b], [b, a + round, b + round]); }
    return { V, N, F };
  }
  for (const { path, closed = false, w, h } of BENT[kind]) {
    const n = path.length, first = V.length, sides = 10; for (let i = 0; i < n; i++) { const a = closed ? path[(i + n - 1) % n] : path[Math.max(0, i - 1)], b = closed ? path[(i + 1) % n] : path[Math.min(n - 1, i + 1)], dx = b[0] - a[0], dy = b[1] - a[1], l = hypot(dx, dy) || 1, end = !closed && (i === 0 || i === n - 1) ? 0.3 : 1; for (let c = 0; c < sides; c++) { const t = (c / sides) * 2 * Math.PI, u = Math.sign(Math.cos(t)) * Math.abs(Math.cos(t)) ** 0.6, v = Math.sign(Math.sin(t)) * Math.abs(Math.sin(t)) ** 0.6, e = [u * w * end, v * h * end]; V.push([path[i][0] + (dy / l) * e[0], path[i][1] - (dx / l) * e[0], path[i][2] + e[1]]); const m = hypot(Math.cos(t), Math.sin(t)); N.push([(dy / l) * Math.cos(t) / m, (-dx / l) * Math.cos(t) / m, Math.sin(t) / m]); } }
    for (let i = 0; i < (closed ? n : n - 1); i++) for (let c = 0; c < sides; c++) { const a = first + i * sides + c, b = first + i * sides + ((c + 1) % sides), j = first + ((i + 1) % n) * sides, d = j + c, e = j + ((c + 1) % sides); F.push([a, d, b], [b, d, e]); }
  }
  return { V, N, F };
}
