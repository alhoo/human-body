// A short pleated skirt: a shaped yoke round the hips and, below it, a strip laid in knife pleats. Every pleat is cut as two panels that meet at its
// folds, so the folds are sharp; they are held shut under the yoke and swing open towards the hem.
import { along, line } from './cut.js';
import { around } from './figure.js';
import { finder } from './trim.js';

const { PI, sin, cos, hypot, asin, min, max, floor } = Math, smooth = (a, b, x) => { const t = min(1, max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
const arc = (r, a, b, n = 40) => Array.from({ length: n + 1 }, (_, i) => { const t = a + ((b - a) * i) / n; return [r * sin(t), -r * cos(t)]; });

/** `d`: { top: height of the upper edge on the figure, waist, hip: girths of the yoke above and below, yoke: its height, length: of the pleats, pleats: how many, under: how deep they are folded, dip: how much lower the front is } */
export function pleatPattern(d) {
  const { waist, hip, yoke, length, pleats, under, dip } = d, angle = (hip - waist) / yoke, R2 = hip / angle, R1 = R2 - yoke, q = angle / 4, show = hip / pleats, wide = show + 2 * under, pieces = [], seams = [];
  const piece = (name, low) => ({ name, edges: [['bottom', arc(R2, -q, q)], ['sideL', line(arc(R2, q, q, 1)[0], arc(R1, q, q, 1)[0])], ['top', Array.from({ length: 41 }, (_, i) => { const t = q - (2 * q * i) / 40, r = R1 + low * cos((t / q) * (PI / 2)) ** 2; return [r * sin(t), -r * cos(t)]; })], ['sideR', line(arc(R1, -q, -q, 1)[0], arc(R2, -q, -q, 1)[0])]] });
  pieces.push(piece('yokeF', dip), piece('yokeB', 0)); seams.push([['yokeF', 'sideL'], ['yokeB', 'sideR'], true], [['yokeF', 'sideR'], ['yokeB', 'sideL'], true]);
  for (let i = 0; i < pleats; i++) for (const [k, a, b] of [['over', 0, show + under], ['back', show + under, wide]]) { const x = i * wide, c = (a + b) / 2, w = ((b - a) / 2) * (1 + d.flare); pieces.push({ name: `${k}${i}`, edges: [['hem', line([x + c - w, -length], [x + c + w, -length])], ['next', line([x + c + w, -length], [x + b, 0])], ['pleated', line([x + b, 0], [x + a, 0])], ['prev', line([x + a, 0], [x + c - w, -length])]] }); }
  for (let i = 0; i < pleats; i++) seams.push([[`over${i}`, 'next'], [`back${i}`, 'prev'], true, 'fold'], [[`back${i}`, 'next'], [`over${(i + 1) % pleats}`, 'prev'], true, 'fold']);
  return { pieces, seams, size: d, marks: { angle, R1, R2, q, show, wide } };
}

/** Across the pleat a point of a panel belongs to: how far along it would be at the top, where panels are not flared yet. */
function across(d, m, name, x, y) { const L = m.show + d.under, i = +name.slice(4), over = name.startsWith('over'), c = i * m.wide + (over ? L / 2 : L + d.under / 2); return [i, c - i * m.wide + (x - c) / (1 + (d.flare * -y) / d.length)]; }
/** Where a point of the pleated strip lies: { round: share of the way round, out: how far out }, at `t` of the way down. */
function fold(d, m, [i, u], t) {
  const L = m.show + d.under, b = 0.06 + (d.open - 0.06) * smooth(-0.05, 0.9, t), a = asin((d.under * sin(b)) / L), step = L * cos(a) - d.under * cos(b);
  return { round: (i * step + (u <= L ? u * cos(a) : L * cos(a) - (u - L) * cos(b))) / (d.pleats * step), out: u <= L ? u * sin(a) : L * sin(a) - (u - L) * sin(b), girth: d.pleats * step };
}
/** A closed line round the hips as a function of the share of the way round, from the middle of the front towards the left: [x, z, outwards x, z]. */
function track(loop, off) {
  const n = loop.length, front = loop.reduce((b, p, i) => { const q = loop[(i + 1) % n]; if ((p[0] <= 0) === (q[0] <= 0)) return b; const t = p[0] / (p[0] - q[0]), z = p[1] + t * (q[1] - p[1]); return z > b.z ? { z, i } : b; }, { z: -Infinity, i: 0 }), pts = [[0, front.z]]; let l = [...loop.slice(front.i + 1), ...loop.slice(0, front.i + 1)]; if (l[0][0] < 0) l = l.reverse(); pts.push(...l, [0, front.z]);
  const even = along(pts, 240); return (s) => { const f = (((s % 1) + 1) % 1) * 240, i = floor(f), t = f - i, p = even[i], q = even[i + 1] ?? even[1], a = even[(i + 238) % 240], b = even[(i + 3) % 240]; let nx = -(b[1] - a[1]), nz = b[0] - a[0]; const k = hypot(nx, nz) || 1; nx /= k; nz /= k; const x = p[0] + t * (q[0] - p[0]), z = p[1] + t * (q[1] - p[1]); return [x + off * nx, z + off * nz, nx, nz]; };
}

export function placePleats(fig, g, d, m) {
  const X = new Float64Array(g.knots * 3), count = new Float64Array(g.knots), put = (i, x, y, z) => { const k = g.sewn[i] * 3; X[k] += x; X[k + 1] += y; X[k + 2] += z; count[g.sewn[i]]++; }, rounds = new Map(), at = (y) => { const id = Math.round(y * 200); if (!rounds.has(id)) rounds.set(id, track(fig.outline(id / 200), 0.006)); return rounds.get(id); }, low = d.top - d.yoke, base = track(fig.outline(low), 0.008), girth = around(fig.outline(low)) + 2 * PI * 0.008;
  for (let i = 0; i < g.piece.length; i++) {
    const { name } = g.pieces[g.piece[i]], x = g.flat[i * 2], y = g.flat[i * 2 + 1];
    if (name.startsWith('yoke')) { const r = hypot(x, y), t = Math.atan2(x, -y), h = low + (m.R2 - r), [px, pz] = at(h)((name === 'yokeB' ? 0.5 : 0) + t / m.angle); put(i, px, h, pz); }
    else { const t = -y / d.length, f = fold(d, m, across(d, m, name, x, y), t), [px, pz, nx, nz] = base(f.round + d.turn), far = max(0, f.girth - girth) / (2 * PI) + f.out; put(i, px + nx * far, low + y * 0.94, pz + nz * far); }
  }
  for (let k = 0; k < g.knots; k++) for (let j = 0; j < 3; j++) X[k * 3 + j] /= count[k]; return X;
}

/** The yoke stays on the hips, and the pleats stay folded where they are sewn to it. */
export function holdPleats(g, d, m) {
  const low = d.top - d.yoke, high = new Map(), pinned = new Map(), F = g.edge('yokeF', 'bottom').map((i) => g.sewn[i]), B = g.edge('yokeB', 'bottom').map((i) => g.sewn[i]), ring = [...F.slice(0, -1), ...B.slice(0, -1)], n = ring.length, start = (F.length - 1) / 2;
  g.piece.forEach((p, i) => { const { name } = g.pieces[p]; if (name.startsWith('yoke')) high.set(g.sewn[i], low + m.R2 - hypot(g.flat[i * 2], g.flat[i * 2 + 1])); else if (g.flat[i * 2 + 1] > -1e-6) pinned.set(g.sewn[i], fold(d, m, across(d, m, name, g.flat[i * 2], 0), 0)); });
  const pins = [...pinned].map(([k, f]) => { const s = ((((f.round + d.turn) % 1) + 1) % 1) * n + start, i = floor(s); return [k * 3, ring[i % n] * 3, ring[(i + 1) % n] * 3, s - i, f.out]; });
  // three layers: what is folded under stays under. Each point is held inside the one it was folded onto, and the pressed fold springs open a little.
  const find = finder(g), number = new Map(g.pieces.map((p, i) => [p.name, i])), L = m.show + d.under, layers = [], seen = new Set(), gap = 0.0015;
  const flat = (name, i, u, y) => { const over = name === 'over', c = i * m.wide + (over ? L / 2 : L + d.under / 2); return find(number.get(`${name}${i}`), c + (u - c + i * m.wide) * (1 + (d.flare * -y) / d.length), y); };
  g.piece.forEach((p, i) => {
    const { name } = g.pieces[p], k = g.sewn[i], y = g.flat[i * 2 + 1]; if (name.startsWith('yoke') || y > -1e-6 || seen.has(k)) return; const [c, u] = across(d, m, name, g.flat[i * 2], y), t = -y / d.length, b = d.open * smooth(0, 0.9, t) * (0.85 + 0.3 * Math.sin(c * 2.4 + 1) * Math.sin(c * 1.1)), wedge = (e) => e * (1 + d.flare * t) * sin(b) * (1 - d.under / L), hold = (w, open, gap) => { if (w) layers.push([k * 3, w.knots.map((q) => q * 3), w.share, open, gap]); };
    if (name.startsWith('back') && u > L + 0.001) { seen.add(k); hold(flat('over', c, 2 * L - u, y), wedge(u - L), gap); }
    if (name.startsWith('over') && u < d.under + 0.001) { seen.add(k); const o = (c + d.pleats - 1) % d.pleats; if (u < d.under - 0.001) hold(flat('back', o, m.wide - u, y), wedge(u), gap); hold(flat('over', o, min(L, m.show + u), y), 0, 2 * gap); }
  });
  let cx = 0, cz = 0;
  return { pull: (X) => {
    cx = cz = 0; for (const k of ring) { cx += X[k * 3] / n; cz += X[k * 3 + 2] / n; }
    for (const [k, [a, b, c], [p, q, r], open, gap] of layers) {
      let nx = X[k] - cx, nz = X[k + 2] - cz; const l = hypot(nx, nz) || 1; nx /= l; nz /= l; const over = (X[k] - p * X[a] - q * X[b] - r * X[c]) * nx + (X[k + 2] - p * X[a + 2] - q * X[b + 2] - r * X[c + 2]) * nz; if (over + open + gap <= 0) continue; const f = (min(0.002, max(0, over + gap)) + d.press * min(0.004, max(0, open + min(0, over + gap)))) / (1 + p * p + q * q + r * r); // as much out as in, or the skirt would start to fly
      X[k] -= f * nx; X[k + 2] -= f * nz; X[a] += f * p * nx; X[a + 2] += f * p * nz; X[b] += f * q * nx; X[b + 2] += f * q * nz; X[c] += f * r * nx; X[c + 2] += f * r * nz;
    }
    for (const [k, h] of high) { const o = k * 3 + 1; if (X[o] < h) X[o] = min(h, X[o] + 0.002); }
    for (const [k, a, b, t, out] of pins) { const dx = X[b] - X[a], dz = X[b + 2] - X[a + 2], l = hypot(dx, dz) || 1; X[k] = X[a] + t * dx - (dz / l) * (out + 0.0004); X[k + 1] = X[a + 1] + t * (X[b + 1] - X[a + 1]) + 0.001; X[k + 2] = X[a + 2] + t * dz + (dx / l) * (out + 0.0004); }
  } };
}

/** For each knot of the pleats the one of the yoke right above it, -1 for the yoke itself: whatever moves the yoke moves the pleats as one, or their layers would come through each other. */
export function leadPleats(g, d, m) {
  const out = new Int32Array(g.knots).fill(-1), F = g.edge('yokeF', 'bottom').map((i) => g.sewn[i]), B = g.edge('yokeB', 'bottom').map((i) => g.sewn[i]), ring = [...F.slice(0, -1), ...B.slice(0, -1)], n = ring.length, start = (F.length - 1) / 2;
  g.piece.forEach((p, i) => { const { name } = g.pieces[p]; if (name.startsWith('yoke')) return; const y = g.flat[i * 2 + 1], s = (fold(d, m, across(d, m, name, g.flat[i * 2], y), -y / d.length).round + d.turn) * n + start; out[g.sewn[i]] = ring[(Math.round(s) + n) % n]; });
  return out;
}

export function miniSize(fig) {
  const s = fig.s, top = fig.yT(0.315), yoke = 0.105 * s, low = top - yoke; let hip = 0; for (let y = low - 0.01; y < low + 0.04; y += 0.01) hip = max(hip, fig.girth(y));
  const waist = min(fig.girth(top) + 0.014, hip - 0.012); return { top, waist, hip: hip + 0.034, yoke, length: 0.178 * s, pleats: 2 * Math.round(hip / 0.104), under: 0.027 * s, open: 1.2, press: 0.3, flare: 0.3, turn: 0.012, dip: 0.014 * s };
}
