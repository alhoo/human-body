// Hoods and collars. A hood that is not up: it stands around the neck, turns over and lies on the shoulders and the back. It is sewn to the neckline of a garment that is
// already draped, so it is draped after it, on top of it. Each half is cut as part of a ring; one that is bent more
// would not lie down on the shoulders but stand off like a ruff.
import { line } from './cut.js';

const PI = Math.PI, clamp = (x, a, b) => Math.min(b, Math.max(a, x)), smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };

/** The neckline of a draped garment, from the middle of the front, or the left end if that is open, round the back to the right one: `at(t)` with t from 0 to 1, and its length. */
function neckline({ g, X }) {
  const whole = g.pieces.some((p) => p.name === 'front') ? g.edge('front', 'neck') : null, half = whole && whole.length >> 1, ids = [...(whole ? whole.slice(0, half + 1) : g.edge('frontL', 'neckL').slice()).reverse(), ...g.edge('back', 'neck').slice(1), ...(whole ? whole.slice(half) : g.edge('frontR', 'neckR').slice()).reverse().slice(1)].map((i) => g.sewn[i] * 3), P = ids.map((o) => [X[o], X[o + 1], X[o + 2]]), far = [0]; for (let i = 1; i < P.length; i++) far.push(far[i - 1] + Math.hypot(...P[i].map((v, j) => v - P[i - 1][j])));
  const length = far.at(-1); return { length, at: (t) => { const s = clamp(t, 0, 1) * length; let i = 1; while (i < far.length - 1 && far[i] < s) i++; const q = (s - far[i - 1]) / (far[i] - far[i - 1] || 1); return P[i].map((v, j) => P[i - 1][j] + q * (v - P[i - 1][j])); } };
}

/** `base`: the garment it is sewn to, { g, X }. Sizes in metres for a figure of size `s`: `stand` up from the neckline, `fall` from there on, by `u`: 0 at the front ends, 1 at the middle of the back. */
export function hoodPattern(fig, base, _, { bend = 0.3, high = 0.043, falls = null, air = 0.01 } = {}) {
  const { s } = fig, ring = neckline(base), l = ring.length / 2, R = bend * s, turn = l / R, stand = (u) => high * s * smooth(0, 0.45, u), fall = (u) => (falls ? s * falls(u) : s * (0.03 + 0.07 * smooth(0.02, 0.45, u) + 0.11 * smooth(0.55, 0.95, u))), n = 48;
  const spot = (u, v) => { const a = -turn * (1 - u); return [(R + v) * Math.sin(a), (R + v) * Math.cos(a)]; }, whole = (u) => stand(u) + fall(u), row = (f, from, to) => Array.from({ length: n + 1 }, (_, i) => { const u = from + ((to - from) * i) / n; return spot(u, f(u)); });
  const edges = [['outer', row(whole, 1, 0)], ['end', line(spot(0, whole(0)), spot(0, 0))], ['neck', row(() => 0, 0, 1)], ['middle', line(spot(1, 0), spot(1, whole(1)))]], pieces = [{ name: 'hoodL', mirror: true, edges }, { name: 'hoodR', edges }], seams = [[['hoodL', 'middle'], ['hoodR', 'middle']]];
  const where = (g, i) => { const x = g.flat[i * 2], y = g.flat[i * 2 + 1], u = clamp(1 + Math.atan2(x, y) / turn, 0, 1), left = g.pieces[g.piece[i]].name === 'hoodL'; return { u, v: Math.hypot(x, y) - R, left, P: ring.at(left ? u / 2 : 1 - u / 2) }; };
  const mid = [0, 1, 2].map((j) => (ring.at(0.25)[j] + ring.at(0.75)[j]) / 2), out = (P) => { const x = P[0], z = (P[2] - mid[2]) * (P[2] > mid[2] ? 0.3 : 1), q = Math.hypot(x, z) || 1; return [x / q, z / q]; };
  return {
    pieces, seams, size: { R, turn, spot, whole, s },
    place(_, g) {
      const X = new Float64Array(g.knots * 3), count = new Float64Array(g.knots);
      for (let i = 0; i < g.piece.length; i++) { const { u, v, P } = where(g, i), [ox, oz] = out(P), h = stand(u), over = Math.max(0, v - h), steep = 0.35 + 0.5 * smooth(0.6, 1, u), away = 0.012 * Math.min(1, v / 0.03) + over * Math.sqrt(1 - steep * steep), o = g.sewn[i] * 3; X[o] += P[0] + ox * away; X[o + 1] += P[1] + Math.min(v, h) + 0.012 * Math.min(1, v / 0.02) - over * steep; X[o + 2] += P[2] + oz * away; count[o / 3]++; }
      for (let k = 0; k < g.knots; k++) for (let j = 0; j < 3; j++) X[k * 3 + j] /= count[k]; return X;
    },
    /** It stays on the neckline, and what stands up is thick enough to stay up. */
    hold(_, g, X) {
      const on = new Map(), up = new Map(); for (let i = 0; i < g.piece.length; i++) { const { u, v, P } = where(g, i), k = g.sewn[i]; if (v < 1e-4) on.set(k, P); else if (v < stand(u) + 0.01) { const [ox, oz] = out(P), h = Math.min(v, stand(u)), o = 0.006 + 0.16 * h; up.set(k, [P[0] + ox * o, P[1] + h * 0.92, P[2] + oz * o]); } } for (const [k, P] of on) X.set(P, k * 3);
      return { held: (k) => !on.has(k), pull: (Y) => { for (const [k, to] of up) for (let j = 0; j < 3; j++) { const o = k * 3 + j, by = to[j] - Y[o]; if (j === 1 ? by > 0 : Math.abs(by) > 0.004) Y[o] += Math.sign(by) * Math.min(0.002, Math.abs(by)); } } };
    },
    /** Two layers of cloth with air between them: how far each point stands off. */
    puff: (g, i) => { const { u, v } = where(g, i), h = stand(u), t = clamp((v - h) / (whole(u) - h), 0, 1); return 0.002 + Math.sin(PI * t) ** 0.6 * (v > h ? 0.002 + air * smooth(0.55, 0.95, u) : 0); },
  };
}
/** The collar of a jacket, turned down: as wide in front as behind, with points. */
export const collarPattern = (fig, base) => hoodPattern(fig, base, null, { high: 0.045, falls: (u) => 0.088 - 0.012 * smooth(0.1, 0.4, u), air: 0.003 });
/** The collar of a shirt that is buttoned up: a band that stands round the neck, and on it the collar proper, folded down, with two points in front. */
export function shirtCollar(fig, base) {
  const { s } = fig, ring = neckline(base), l = ring.length / 2, R = 0.165 * s, q = l / R, high = (u) => s * (0.034 - 0.012 * smooth(0.6, 1, Math.abs(u))), fall = (u) => s * (0.047 + 0.027 * smooth(0.62, 1, Math.abs(u))), n = 48, row = (f, from) => Array.from({ length: n + 1 }, (_, i) => f(from * (1 - (2 * i) / n))), low = (u) => [(R + fall(u)) * Math.sin(u * q), -(R + fall(u)) * Math.cos(u * q)], fold = (u) => [R * Math.sin(u * q), -R * Math.cos(u * q)], up = (u) => [u * l, high(u)];
  const pieces = [{ name: 'stand', h: 0.0095, edges: [['neck', line([-l, 0], [l, 0])], ['endR', line([l, 0], up(1))], ['top', row(up, 1)], ['endL', line(up(-1), [-l, 0])]] }, { name: 'fall', h: 0.0095, edges: [['outer', row(low, -1)], ['endR', line(low(1), fold(1))], ['fold', row(fold, 1)], ['endL', line(fold(-1), low(-1))]] }];
  const mid = [0, 1, 2].map((j) => (ring.at(0.25)[j] + ring.at(0.75)[j]) / 2), out = (P) => { const x = P[0], z = P[2] - mid[2], d = Math.hypot(x, z) || 1; return [x / d, z / d]; };
  const where = (g, i) => { const x = g.flat[i * 2], y = g.flat[i * 2 + 1], band = g.pieces[g.piece[i]].name === 'stand', u = clamp(band ? x / l : Math.atan2(x, -y) / q, -1, 1), h = high(u), v = band ? y : h + Math.hypot(x, y) - R; return { u, v, h, band, P: ring.at(0.5 + u / 2) }; };
  const at = ({ v, h, P }) => { const [x, z] = out(P), up = Math.min(v, h), down = Math.max(0, v - h), o = 0.002 - 0.1 * up + 0.004 * Math.min(1, down / 0.008) + 0.42 * down; return [P[0] + x * o, P[1] + up - 0.88 * down, P[2] + z * o]; };
  return {
    pieces, seams: [[['stand', 'top'], ['fall', 'fold'], false, 'fold']], size: { s },
    place(_, g) { const X = new Float64Array(g.knots * 3), count = new Float64Array(g.knots); for (let i = 0; i < g.piece.length; i++) { const k = g.sewn[i]; at(where(g, i)).forEach((e, j) => { X[k * 3 + j] += e; }); count[k]++; } for (let k = 0; k < g.knots; k++) for (let j = 0; j < 3; j++) X[k * 3 + j] /= count[k]; return X; },
    /** The band is starched: it stays where it stands. */
    hold(_, g, X) { const on = new Map(), up = new Map(); for (let i = 0; i < g.piece.length; i++) { const w = where(g, i), k = g.sewn[i]; if (w.band) (w.v < 1e-4 ? on : up).set(k, at(w)); } for (const [k, P] of on) X.set(P, k * 3); return { held: (k) => !on.has(k), pull: (Y) => { for (const [k, to] of up) for (let j = 0; j < 3; j++) { const o = k * 3 + j, by = to[j] - Y[o]; Y[o] += Math.sign(by) * Math.min(0.002, Math.abs(by)); } } }; },
    puff: (g, i) => (where(g, i).band ? 0 : 0.0015),
  };
}
/** The broad collar of a coat. */
export const coatCollar = (fig, base) => hoodPattern(fig, base, null, { high: 0.042, falls: (u) => 0.096 - 0.012 * smooth(0.1, 0.4, u), air: 0.003 });
