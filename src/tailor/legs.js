// Shorts and trousers: the classic block of two fronts and two backs, joined at the fork. 0 is the waist seam at the middle of the front, x runs
// outwards to the side seam. Fronts and backs are drawn the same way round, so a left front and a right back are cut as drawn, the others turned over.
import { curve, lengthOf, line } from './cut.js';
import { reach } from './figure.js';

const PI = Math.PI, clamp = (x, a, b) => Math.min(b, Math.max(a, x)), smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
/** x of a line that runs down or up, at height `y`. */
export function across(pts, y) { let best = pts[0][0], d = Infinity; for (let i = 1; i < pts.length; i++) { const [ax, ay] = pts[i - 1], [bx, by] = pts[i]; if ((ay - y) * (by - y) <= 0 && ay !== by) return ax + ((y - ay) / (by - ay)) * (bx - ax); for (const [x, v] of [pts[i - 1], pts[i]]) if (Math.abs(v - y) < d) { d = Math.abs(v - y); best = x; } } return best; }
export const edgeOf = (piece, name) => piece.edges.find(([n]) => n === name)[1];

/**
 * `d`: { top: height of the waist seam on the figure, waist, hip: girths of the cloth, rise: down to the fork, inseam, hem: girth, knee: girth and
 * how far down the inseam, if long, band: height of the waistband, thigh: girth at the fork }.
 */
export function legPattern(d) {
  const { waist, hip, rise, inseam, hem, band } = d, ff = d.fork ?? hip * 0.052, fb = hip * 0.108, wf = hip / 4 - 0.004, wb = hip / 4 + 0.004, piece = (name, back, mirror) => {
    const w = back ? wb : wf, f = back ? fb : ff, lean = back ? 0.03 : 0.008, up = back ? 0.022 : 0, ws = lean + waist / 4 + (back ? 0.006 : -0.006), mid = (w - f) / 2 + 0.004, h = (hem / 4) * (back ? 1.06 : 0.94), bottom = -rise - inseam, side0 = [ws, 0.004], hipY = -rise * 0.62;
    const leg = d.knee ? (() => { const k = (d.knee[0] / 4) * (back ? 1.05 : 0.95), y = -rise - d.knee[1]; return [curve([mid + h, bottom], [mid + h, bottom + 0.12], [mid + k, y - 0.1], [mid + k, y]), curve([mid + k, y], [mid + k, y + 0.12], [w, hipY - 0.16], [w, hipY])].flatMap((c, i) => (i ? c.slice(1) : c)); })() : curve([mid + h, bottom], [mid + h + 0.004, bottom + inseam * 0.6], [w, hipY - 0.08], [w, hipY]);
    const side = [...leg, ...curve([w, hipY], [w, hipY * 0.55], [ws + 0.004, hipY * 0.35], side0).slice(1)], top = curve(side0, [ws * 0.7, 0.001], [lean + 0.03, up], [lean, up], 10);
    const fork = [...curve([lean, up], [lean * 0.6, up - rise * 0.25], [0.001, -rise * 0.4], [0, -rise * (back ? 0.5 : 0.6)], 12), ...curve([0, -rise * (back ? 0.5 : 0.6)], [-0.002, -rise * (back ? 0.86 : 0.88)], [-f * 0.35, -rise * 0.985], [-f, -rise], 16).slice(1)];
    const inner = d.knee ? (() => { const k = (d.knee[0] / 4) * (back ? 1.05 : 0.95), y = -rise - d.knee[1]; return [...curve([-f, -rise], [-f * 0.6, -rise - 0.07], [mid - k, y + 0.14], [mid - k, y]), ...curve([mid - k, y], [mid - k, y - 0.1], [mid - h, bottom + 0.12], [mid - h, bottom]).slice(1)]; })() : curve([-f, -rise], [-f * 0.75, -rise - inseam * 0.35], [mid - h, bottom + inseam * 0.4], [mid - h, bottom]);
    return { name, mirror, edges: [['hem', line([mid - h, bottom], [mid + h, bottom])], ['side', side], ['waist', top], ['fork', fork], ['inseam', inner]] };
  };
  const pieces = [piece('frontL', false, false), piece('frontR', false, true), piece('backL', true, true), piece('backR', true, false)], seams = [];
  for (const s of ['L', 'R']) seams.push([[`front${s}`, 'side'], [`back${s}`, 'side']], [[`front${s}`, 'inseam'], [`back${s}`, 'inseam']]);
  if (d.cuff) for (const s of ['L', 'R']) { // a knitted cuff the leg is gathered into
    const [g, h] = d.cuff; pieces.push({ name: `cuff${s}`, h: Math.min(0.011, h / 4), mirror: s === 'R', edges: [['hem', line([0, 0], [g, 0])], ['end', line([g, 0], [g, h])], ['back', line([g, h], [g / 2, h])], ['front', line([g / 2, h], [0, h])], ['start', line([0, h], [0, 0])]] });
    seams.push([[`cuff${s}`, 'front'], [`front${s}`, 'hem'], true], [[`cuff${s}`, 'back'], [`back${s}`, 'hem'], false], [[`cuff${s}`, 'start'], [`cuff${s}`, 'end'], true]);
  }
  seams.push([['frontL', 'fork'], ['frontR', 'fork']], [['backL', 'fork'], ['backR', 'fork']]);
  const lf = lengthOf(edgeOf(pieces[0], 'waist')), lb = lengthOf(edgeOf(pieces[2], 'waist')), k = d.pinch ?? 0.985, a = [0, lb * k, (lb + lf) * k, (lb + 2 * lf) * k, 2 * (lb + lf) * k];
  pieces.push({ name: 'band', h: Math.min(0.011, band / 3), edges: [...['backR', 'frontR', 'frontL', 'backL'].map((e, i) => [e, line([a[i], 0], [a[i + 1], 0])]), ['endB', line([a[4], 0], [a[4], band])], ['top', line([a[4], band], [0, band])], ['endA', line([0, band], [0, 0])]] });
  seams.push([['band', 'backR'], ['backR', 'waist'], true], [['band', 'frontR'], ['frontR', 'waist'], false], [['band', 'frontL'], ['frontL', 'waist'], true], [['band', 'backL'], ['backL', 'waist'], false], [['band', 'endA'], ['band', 'endB'], true]);
  return { pieces, seams, size: d, marks: { band: a, lf, lb } };
}

export function placeLegs(fig, garment, d) {
  const { pieces, flat, piece, sewn, knots } = garment, X = new Float64Array(knots * 3), count = new Float64Array(knots), cz = fig.joints[0][2], put = (i, p) => { const k = sewn[i] * 3; for (let j = 0; j < 3; j++) X[k + j] += p[j]; count[sewn[i]]++; }, one = new Map();
  const leg = (y) => { const id = Math.round(y * 200); if (!one.has(id)) { const o = fig.outline(id / 200, (v) => fig.P[v * 3] > 0.004 && Math.abs(fig.arm[v]) < 0.1, 'leg'), xs = o.map((p) => p[0]), zs = o.map((p) => p[1]); one.set(id, { o, c: [(Math.min(...xs) + Math.max(...xs)) / 2, (Math.min(...zs) + Math.max(...zs)) / 2] }); } return one.get(id); };
  const trunk = (y, th, off) => { const r = reach(fig.outline(y), th, 0, cz) + off; return [r * Math.sin(th), y, cz + r * Math.cos(th)]; }, crotch = fig.crotch - 0.012, a = garment.pieces.find((p) => p.name === 'band').edges, total = a[4][1][0][0];
  for (let i = 0; i < piece.length; i++) {
    const p = pieces[piece[i]], x = flat[i * 2], y = flat[i * 2 + 1], at = d.top + y; if (p.name === 'band') { put(i, trunk(at, PI + (2 * PI * x) / total, 0.008)); continue; }
    if (p.name.startsWith('cuff')) { const [g, h] = d.cuff, m = p.name.endsWith('L') ? 1 : -1, yy = d.top - d.rise - d.inseam - h + y, L = leg(yy), th = -PI / 2 + (2 * PI * x) / g, r = Math.max(reach(L.o, th, ...L.c) + 0.008, g / (2 * PI)); put(i, [m * (L.c[0] + r * Math.sin(th)), yy, L.c[1] + r * Math.cos(th)]); continue; }
    const back = p.name.startsWith('back'), m = p.name.endsWith('L') ? 1 : -1, x1 = across(edgeOf(p, 'side'), y), low = smooth(-d.rise * 0.72, -d.rise * 1.0, y), up = trunk(at, back ? PI - (PI / 2) * clamp((x - across(edgeOf(p, 'fork'), y)) / (x1 - across(edgeOf(p, 'fork'), y)), 0, 1) : (PI / 2) * clamp((x - across(edgeOf(p, 'fork'), y)) / (x1 - across(edgeOf(p, 'fork'), y)), 0, 1), 0.012); let q = up;
    if (low > 0) { const yy = Math.min(at, crotch), L = leg(yy - 0.012), x0 = y < -d.rise ? across(edgeOf(p, 'inseam'), y) : Math.min(...edgeOf(p, 'fork').map((e) => e[0])), t = clamp((x - x0) / (x1 - x0), 0, 1), th = back ? -PI / 2 - PI * t : -PI / 2 + PI * t, wide = (d.hem / (2 * PI)) * 0.98, r = Math.max(reach(L.o, th, ...L.c) + 0.01, wide * smooth(0, 0.1, crotch - yy)), v = [Math.max(0.003, L.c[0] + r * Math.sin(th)), at, L.c[1] + r * Math.cos(th)]; q = up.map((e, j) => e + low * (v[j] - e)); }
    put(i, [m * q[0], q[1], q[2]]);
  }
  for (let k = 0; k < knots; k++) for (let j = 0; j < 3; j++) X[k * 3 + j] /= count[k]; return X;
}

/** A fastened waistband does not slide down: its knots stay at the height they were put on at, a little lower in front than behind. */
export function holdBand(garment, d) {
  const b = garment.pieces.findIndex((p) => p.name === 'band'), y = new Map(), total = garment.pieces[b].edges[4][1][0][0]; garment.piece.forEach((p, i) => { if (p === b) y.set(garment.sewn[i], d.top + garment.flat[i * 2 + 1] + 0.009 * Math.cos((2 * PI * garment.flat[i * 2]) / total)); });
  return { pull: (X) => { for (const [k, h] of y) { const o = k * 3 + 1; if (X[o] < h) X[o] = Math.min(h, X[o] + 0.002); } } };
}

/** What a figure measures where trousers sit. `at`: height of the waist seam, as a share of the way from the fork to the neck. */
function measures(fig, at) { const top = fig.yT(at); let hip = 0; for (let y = fig.crotch + 0.01; y < top; y += 0.015) hip = Math.max(hip, fig.girth(y)); return { top, waist: Math.max(fig.girth(top + 0.006), fig.girth(top + 0.034)), hip, rise: top - fig.crotch + 0.03 * fig.s }; }
export function shortsSize(fig, tape, opts = null) { const s = fig.s, m = measures(fig, opts?.at ?? 0.362), thigh = tape.thigh_girth; return { ...m, waist: m.waist + 0.006, hip: m.hip + 0.05 * s, inseam: 0.115 * s, hem: thigh * 0.97 + 0.028 * s, band: 0.04, thigh }; }
export function trouserSize(fig, tape, { hem = 0.42, ease = 0.055, inseam = null, band = 0.04, at = 0.35, cuff = 0, short = 0.075, knee = 0.5, gather = 0 } = {}) { const s = fig.s, m = measures(fig, at), ankle = fig.joints.at(-1) ? fig.crotch - 0.022 * s : 0; const waist = m.waist + 0.006, full = Math.max(waist, Math.min(waist * (1 + gather), m.hip + ease * s - 0.01)); return { ...m, waist: full, pinch: (0.985 * waist) / full, hip: m.hip + ease * s, inseam: inseam ?? ankle - short * s - cuff, cuff: cuff ? [Math.max(tape.ankle_girth ?? 0, 0.225 * s) + 0.02, cuff] : null, hem: hem * s, knee: [tape.thigh_girth * 0.52 + hem * knee * s, 0.33 * s], band, thigh: tape.thigh_girth }; }
