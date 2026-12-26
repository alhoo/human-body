// The tailor: clothes that are cut, sewn and draped, instead of skin that is painted.
//
//   const { meshes, covered } = tailor(character, 'boxytee', { color: '#17171a' });      (wear.js)
//
// A garment is described by its pattern (tops.js, legs.js, skirts.js), its cloth (fabric.js) and what is sewn on it. It is cut coarsely, put on the
// figure with raised arms, let hang while the arms come down, cut again finely and let settle.
import { along, cut } from './cut.js';
import { createNet, refine, settle, smoothOut, strain } from './drape.js';
import { CLOTHS } from './fabric.js';
import { LOWERED } from './figure.js';
import { finish, knotNet, knotNormals } from './finish.js';
import { layOut } from './sheet.js';
import { cutPatches } from './trim.js';

const COARSE = 0.022, FINE = 0.011;

/** `spec.pattern(fig)`: { pieces, seams, place(fig, garment) }. Returns the finished arrays, the cut garment and how it lies. */
export function drapeGarment(fig, spec, { worn = [], under = null, fine = FINE, still = 150, base = null, inside = false, pad = spec.arms ? 0.003 : 0.005, opts = undefined } = {}) {
  const cloth = CLOTHS[spec.cloth], pattern = opts ? spec.pattern(fig, base, inside, opts) : spec.pattern(fig, base, inside), props = (g) => ({ stiff: spec.stiffAt ? (i) => cloth.stiff * spec.stiffAt(g, i) : () => cloth.stiff, weight: () => cloth.weight, hinge: folds(g) }), rules = { give: cloth.give ?? 0, grip: spec.grip ?? 0.35 };
  const lay = (a) => fig.pose(a, worn, pad, !!spec.arms, under); lay(spec.arms ? -18 : LOWERED);
  const touching = (gar) => { if (!spec.arms) return fig.surface; const own = new Uint8Array(gar.knots), { surface, around } = fig; gar.piece.forEach((p, i) => { if (/^[LR]$/.test(spec.side(gar.pieces[p].name))) own[gar.sewn[i]] = 1; }); return { plane: (x, y, z, out, o) => (own[o / 5] ? surface : around).plane(x, y, z, out, o) }; }; // sleeves touch everything
  let g = cut(pattern.pieces, pattern.seams, COARSE), X = pattern.place(fig, g), net = createNet(g, props(g)); const hold = (gar, Y) => pattern.hold?.(fig, gar, Y) ?? {};
  settle(net, X, touching(g), { steps: 60, ...rules, ...hold(g, X) });
  if (spec.arms) { // the arms come down, and the sleeves with them
    const kind = new Int8Array(g.knots); g.piece.forEach((p, i) => { const s = spec.side(g.pieces[p].name); if (/^[LR]$/.test(s)) kind[g.sewn[i]] = s === 'L' ? 1 : -1; }); const share = fig.shares(X, knotNet(g), (k) => kind[k]);
    for (let a = -18, n = 6; n > 0; n--) { const by = (LOWERED - a) / n; fig.swing(X, share, by); a += by; lay(a); settle(net, X, touching(g), { steps: 24, ...rules, ...hold(g, X) }); }
  }
  settle(net, X, touching(g), { steps: 120, ...rules, ...hold(g, X) });
  const f = cut(pattern.pieces, pattern.seams, fine); X = refine(g, X, f); g = f; net = createNet(g, props(g)); settle(net, X, touching(g), { steps: still, ...rules, ...hold(g, X) }); if (spec.taut) smoothOut(net, X, touching(g), spec.taut, (Y) => knotNormals(g, Y));
  if (pattern.puff) { const N = knotNormals(g, X), by = new Float64Array(g.knots); for (let i = 0; i < g.piece.length; i++) by[g.sewn[i]] = pattern.puff(g, i); for (let o = 0; o < X.length; o++) X[o] += by[Math.floor(o / 3)] * N[o]; }
  const trim = spec.trim?.(pattern) ?? {}, patches = cutPatches(trim.patches ?? []), sheet = layOut([...g.pieces, ...patches.map((p) => p.piece)]);
  return { g, X, net, sheet, pattern, patches, studs: trim.studs ?? [], lead: pattern.lead?.(g) ?? null, drawn: trim.lines ?? [], strain: strain(net, X) };
}

/** Whether the side between two knots is a crease: both lie on the same seam that is marked 'fold'. */
function folds(g) {
  const on = new Map(); g.seams.forEach(([a, , , kind], i) => { if (kind === 'fold') for (const v of g.edge(...a)) { const k = g.sewn[v]; if (on.has(k)) on.get(k).push(i); else on.set(k, [i]); } });
  return on.size ? (a, b) => on.get(a)?.some((i) => on.get(b)?.includes(i)) ?? false : null;
}

/** Lines of the pattern: seams along every sewn edge, and what `rule(piece, edge)` adds: [{ by, kind, pitch }], metres into the cloth. */
export function linesOf({ g, patches, drawn }, rule) {
  const sewn = new Set(g.seams.filter((s) => s[3] !== 'fold').flatMap(([a, b]) => [a.join('|'), b.join('|')])), out = [];
  g.pieces.forEach((p, i) => { for (const [e, pts] of p.edges) { const q = along(pts, Math.max(2, Math.min(90, g.edge(p.name, e).length * 2))); if (sewn.has(`${p.name}|${e}`)) out.push({ piece: i, pts: q, kind: 'seam' }); for (const l of rule(p.name, e) ?? []) out.push({ piece: i, pts: l.by ? shift(q, l.by) : q, kind: l.kind ?? 'stitch', pitch: l.pitch }); } });
  for (const l of drawn) out.push({ kind: 'stitch', ...l, piece: g.pieces.findIndex((p) => p.name === l.on) });
  patches.forEach((p, i) => { const ring = along([...p.outline, p.outline[0]], 120); out.push({ piece: g.pieces.length + i, pts: ring, kind: 'seam' }); for (const by of p.stitch ?? [0.0018]) out.push({ piece: g.pieces.length + i, pts: closed(ring, by), kind: 'stitch', pitch: p.pitch }); for (const l of p.lines ?? []) out.push({ kind: 'stitch', ...l, piece: g.pieces.length + i }); });
  return out;
}
/** A closed line drawn in by `by`; where corners overlap it is cut short. */
function closed(ring, by) { const q = shift(ring, by), far = by * 0.985; const keep = q.filter(([x, y]) => { for (let i = 1; i < ring.length; i++) { const [ax, ay] = ring[i - 1], ux = ring[i][0] - ax, uy = ring[i][1] - ay, t = Math.min(1, Math.max(0, ((x - ax) * ux + (y - ay) * uy) / (ux * ux + uy * uy || 1))); if (Math.hypot(ax + t * ux - x, ay + t * uy - y) < far) return false; } return true; }); return [...keep, keep[0]]; }
const shift = (pts, by) => pts.map((p, i) => { const a = pts[Math.max(0, i - 1)], b = pts[Math.min(pts.length - 1, i + 1)], x = b[0] - a[0], y = b[1] - a[1], l = Math.hypot(x, y) || 1; return [p[0] - (y / l) * by, p[1] + (x / l) * by]; });

export { finish };
