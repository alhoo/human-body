// The clothes the tailor can make.
import { holdBand, legPattern, placeLegs, shortsSize, trouserSize } from './legs.js';
import { curve, line } from './cut.js';
import { across, edgeOf } from './legs.js';
import { holdPleats, leadPleats, miniSize, placePleats, pleatPattern } from './skirts.js';
import { plate } from './trim.js';
import { below, gownPattern, leadGown, summerDress } from './gown.js';
import { runningShorts, runningSinglet, runningTights, runningTop, tankTop } from './sport.js';
import { coatCollar, collarPattern, hoodPattern, shirtCollar } from './hood.js';
import { boxyTee, fieldJacket, fittedCrop, flannelShirt, holdOpen, placeTop, scrubTop, topPattern, trenchCoat, underneath, woolJacket } from './tops.js';

const top = (measures) => (fig, base, inside) => { const d = measures(fig, fig.tape); if (inside) underneath(fig, d); return { ...topPattern(d), place: (f, g) => placeTop(f, g, d), ...(d.apart && { hold: (f, g) => holdOpen(g, d) }) }; }, arm = (n) => (n.startsWith('sleeve') ? n.at(-1) : null);
const legs = (measures) => (fig, _b, _i, opts) => { const d = measures(fig, fig.tape, opts); return { ...legPattern(d), place: (f, g) => placeLegs(f, g, d), hold: (f, g) => holdBand(g, d) }; };
const mix = (a, b, t) => `#${[1, 3, 5].map((i) => Math.round(parseInt(a.slice(i, i + 2), 16) * (1 - t) + parseInt(b.slice(i, i + 2), 16) * t).toString(16).padStart(2, '0')).join('')}`, hex = (c) => (/^#[0-9a-f]{6}$/i.test(c) ? c : '#808080');
const darker = { thread: (c) => mix(hex(c), '#140c08', 0.6) }, washed = { fade: (c) => mix(hex(c), '#cfe0ee', 0.5), thread: () => '#b98d58' }, faded = { fade: (c) => mix(hex(c), '#cfc8b4', 0.36), weft: (c) => mix(hex(c), '#b8b09c', 0.12), thread: (c) => mix(hex(c), '#100e0a', 0.25) };
const twin = (by, pitch = 0.003) => [{ by, pitch }, { by: by + 0.0055, pitch }];

/** Fly, pockets, belt loops, cuffs and a cargo pocket over each side seam. */
function cargoTrim({ pieces, size: d, marks }) {
  const lines = [], patches = [], studs = [], P = Object.fromEntries(pieces.map((p) => [p.name, p])), side = edgeOf(P.frontL, 'side'), wx = edgeOf(P.frontL, 'waist')[0][0];
  const twice = (on, pts, gap = 0.0055) => { for (const by of [0, gap]) lines.push({ on, pts: by ? beside(pts, by) : pts }); };
  const held = bandTrim(d, marks); patches.push(...held.patches); studs.push(...held.studs); lines.push(...held.lines, ...flyLines(P, d));
  for (const s of ['L', 'R']) {
    const f = `front${s}`, m = s === 'L', x1 = across(side, -0.092);
    // curved pocket mouth
    const mouth = curve([wx * 0.62, 0.002], [wx * 0.64, -0.05], [wx * 0.8, -0.088], [x1, -0.092], 20); lines.push({ on: f, pts: mouth, kind: 'seam' }); twice(f, mouth.map(([x, y]) => [x - 0.0015, y - 0.0015]).reverse(), 0.0055); studs.push({ on: f, x: wx * 0.62 - 0.004, y: -0.008, kind: 'rivet' }, { on: f, x: x1 - 0.008, y: -0.099, kind: 'rivet' });
    // panel seam from the waist down the thigh and out to the side
    const y2 = -d.rise * 0.86, panel = curve([wx * 0.42, 0.001], [wx * 0.40, -d.rise * 0.5], [wx * 0.46, y2 - 0.012], [across(side, y2), y2], 28); twice(f, panel, -0.005); lines.push({ on: f, pts: panel.map(([x, y]) => [x - 0.0025, y - 0.0025]), kind: 'seam' });
    // a pocket with flap and tab over the side seam
    const cx = across(side, y2 - 0.02), w = 0.062, y0 = -d.rise - d.inseam + 0.036, yt = Math.min(y0 + 0.135, -d.rise * 0.58), [pocket, flap] = pocketOver(P, s, { x: cx, y0, y1: yt, w }); patches.push(pocket, flap, { ...flap, outline: plate(cx - w - 0.018, yt - 0.001, cx + w + 0.014, yt + 0.017, { r: 0 }), high: 0.0036, stitch: [0.002] });
    // turned-up cuffs
    for (const [on, turn] of [[f, !m], [`back${s}`, m]]) { const e = edgeOf(P[on], 'side'), i = edgeOf(P[on], 'inseam'), b = -d.rise - d.inseam, xa = i.at(-1)[0], xb = e[0][0]; patches.push({ on, mirror: turn, outline: [[xa, b - 0.0006], [xb, b - 0.0006], [across(e, b + 0.026), b + 0.026], [across(i, b + 0.026), b + 0.026]], high: 0.0026, stitch: [], h: 0.007 }); }
  }
  return { lines, patches, studs };
}
const seamed = (hem) => (p, e) => (p === 'band' ? (e === 'endA' || e === 'endB' ? null : [{ by: 0.0022 }]) : e === 'side' ? [{ by: 0.002 }, { by: 0.0075 }] : e === 'fork' ? (p.endsWith('L') ? [{ by: 0.002 }, { by: 0.0075 }] : null) : e === 'hem' ? [{ by: hem }] : null);
/** What holds up trousers: loops along the waistband and a button. */
function bandTrim(d, { band: a, lf, lb }) {
  const xs = [a[1] - lb * 0.35, a[1] + lf * 0.52, a[3] - lf * 0.52, a[3] + lb * 0.35, a[4] * 0.9995];
  return { patches: xs.map((x) => ({ on: 'band', outline: plate(x - 0.0055, -0.003, Math.min(a[4] - 0.0005, x + 0.0055), d.band + 0.001, { r: 0 }), high: 0.0042, stitch: [0.0016], h: 0.0055 })), studs: [{ on: 'band', x: a[2] + 0.017, y: d.band / 2, kind: 'button', off: 0.0004 }], lines: [{ on: 'band', pts: line([a[2] - 0.001, 0], [a[2] - 0.001, d.band]), kind: 'seam' }] };
}
const beside = (pts, by) => pts.map((p, i) => { const a = pts[Math.max(0, i - 1)], b = pts[Math.min(pts.length - 1, i + 1)], x = b[0] - a[0], y = b[1] - a[1], l = Math.hypot(x, y); return [p[0] - (y / l) * by, p[1] + (x / l) * by]; });
/** The fly: closed left over right, sewn down in a J. */
function flyLines(P, d) { const fly = d.rise * 0.6, x = across(edgeOf(P.frontL, 'fork'), -fly), pts = [...curve([x + 0.002, -fly], [0.026, -fly + 0.004], [0.034, -fly + 0.02], [0.036, -fly + 0.045], 14), [0.038, 0.002]]; return [0, 0.0055].map((by) => ({ on: 'frontL', pts: by ? beside(pts, by) : pts })); }
/** A pocket with a flap over the side seam: beyond the edge of the front it lies on the back. */
function pocketOver(P, s, { x, y0, y1, w, puff = 0.0035 }) {
  const f = `front${s}`, side = edgeOf(P.frontL, 'side'), back = edgeOf(P.backL, 'side'), at = (u, y) => { const a = across(side, y); return u <= a ? [f, u, y] : [`back${s}`, across(back, y) - (u - a), y]; }, more = { at, on: f, mirror: s === 'R' };
  return [{ ...more, outline: plate(x - w, y0, x + w, y1 - 0.012, { r: 0.012 }), high: 0.0022, lift: (u, y) => puff * Math.sin(Math.PI * Math.min(1, Math.max(0, (u - x + w) / (2 * w)))) ** 0.6 * Math.min(1, (y - y0) / 0.03), stitch: [0.002, 0.0075], lines: [-0.31, 0.31].map((o) => ({ pts: line([x + o * w, y0], [x + o * w, y1]) })) },
    { ...more, outline: plate(x - w - 0.003, y1 - 0.05, x + w + 0.003, y1, { r: 0.011, cutoff: true }), high: 0.004 + puff, stitch: [0.002, 0.0075] }];
}
/** Slanted pockets, fly, and a large pocket on each thigh. */
function trouserTrim({ pieces, size: d, marks }) {
  const P = Object.fromEntries(pieces.map((p) => [p.name, p])), { patches, studs, lines } = bandTrim(d, marks), side = edgeOf(P.frontL, 'side'), wx = edgeOf(P.frontL, 'waist')[0][0]; lines.push(...flyLines(P, d));
  for (const s of ['L', 'R']) {
    const f = `front${s}`, mouth = [[across(side, -0.165), -0.165], [wx * 0.66, 0.002]]; lines.push({ on: f, pts: mouth, kind: 'seam' }); for (const by of [0.002, 0.0085]) lines.push({ on: f, pts: beside(mouth, by) });
    const top = -d.rise - 0.06, x = across(side, top - 0.08); patches.push(...pocketOver(P, s, { x, y0: top - 0.2, y1: top, w: 0.085, puff: 0.006 }));
  }
  return { patches, studs, lines };
}
/** A drawstring: two ends of cord that come out of eyelets in the waistband and hang down in front, each with a knot. */
function cordTrim({ pieces, size: d, marks: { band: a } }) {
  const mid = a[2], fork = edgeOf(pieces.find((p) => p.name === 'frontL'), 'fork'), at = (x, y) => (y > 0 ? ['band', x, y] : [x > mid ? 'frontL' : 'frontR', across(fork, y) + Math.abs(x - mid), y]), patches = [], studs = [], y1 = d.band * 0.5;
  for (const [m, long] of [[1, 0.135], [-1, 0.118]]) {
    const x0 = mid + m * 0.017, mitte = (y) => x0 + m * (0.004 * Math.sin((y1 - y) * 21) - 0.03 * (y1 - y)), knot = (y) => Math.exp(-(((y + long - 0.013) / 0.0042) ** 2)), half = (y) => 0.0027 + 0.0021 * knot(y), n = 36, side = (s) => Array.from({ length: n + 1 }, (_, i) => { const y = -long + ((y1 + long) * i) / n; return [mitte(y) + s * half(y) * (i === 0 || i === n ? 0.6 : 1), y]; });
    patches.push({ on: 'band', at, h: 0.0021, outline: [...side(1), ...side(-1).reverse()], high: 0.0016, stitch: [], second: 1, lift: (x, y) => (0.0021 + 0.0028 * knot(y)) * Math.sqrt(Math.max(0, 1 - ((x - mitte(y)) / half(y)) ** 2)) }); studs.push({ on: 'band', x: x0, y: y1, kind: 'eyelet', off: 0.0004 });
  }
  return { patches, studs };
}
/** A field jacket: a placket over the zip, two pockets on the chest, two flaps at the hips, straps on the shoulders and bands round the cuffs. */
function fieldTrim({ size: d }) {
  const patches = [], studs = [], lines = [], L = d.length, { neck, shoulder, slope, sleeve: sl, short: e } = d, wide = e + 0.046;
  for (const [s, m] of [['L', 1], ['R', -1]]) {
    const on = `front${s}`, box = (x0, y0, x1, y1, o) => plate(Math.min(m * x0, m * x1), y0, Math.max(m * x0, m * x1), y1, o), edge = (x, y) => [x * m < e ? `facing${s}` : on, x, y];
    patches.push({ on: `facing${s}`, second: 1, metal: true, h: 0.0035, outline: box(e - 0.0125, -L + 0.02, e - 0.0055, -d.front - 0.012, { r: 0 }), high: 0.0022, stitch: [] }); // the zip
    patches.push({ on, at: edge, h: 0.0075, outline: box(e - 0.0035, -L - 0.0004, wide, -d.front - 0.006, { r: 0 }), high: 0.0030, stitch: [0.0018, 0.0085] });
    const x0 = wide + 0.012, x1 = Math.min(x0 + 0.128, shoulder - (d.hollow ?? 0) - 0.02), y1 = -0.165 * (L / 0.72), flap = (a, b, y, h, c) => [[a, y], [a, y - h * 0.62], [a + (b - a) * c, y - h], [b - (b - a) * c, y - h], [b, y - h * 0.62], [b, y]].map(([x, v]) => [m * x, v]), way = (o) => (m > 0 ? o : o.reverse());
    patches.push({ on, outline: box(x0, y1 - 0.158, x1, y1 - 0.012, { r: 0.01 }), high: 0.0022, lift: (x, y) => 0.0055 * Math.sin(Math.PI * Math.min(1, Math.max(0, (m * x - x0) / (x1 - x0)))) ** 0.6 * Math.min(1, (y - y1 + 0.158) / 0.03), stitch: [0.002, 0.0085] });
    patches.push({ on, outline: way(flap(x0 - 0.003, x1 + 0.003, y1, 0.06, 0.24)), high: 0.0088, stitch: [0.002, 0.0085] });
    const a = wide + 0.022, b = Math.min(a + 0.15, d.half / 2 - 0.03), y2 = -L + 0.245 * (L / 0.72); patches.push({ on, outline: way(flap(a, b, y2, 0.068, 0.2)), high: 0.0042, stitch: [0.002, 0.0085] }); lines.push({ on, pts: line([m * (a + 0.004), y2 + 0.004], [m * (b - 0.004), y2 + 0.004]), kind: 'seam' });
    // the strap lies over the shoulder seam: v over 0 on the front, under 0 on the back
    const dx = neck - shoulder, len = Math.hypot(dx, slope), t = [m * dx / len, slope / len], p = [-m * t[1], -Math.abs(t[0])], strap = (u, v) => [v >= 0 ? on : 'back', m * shoulder + u * t[0] + Math.abs(v) * p[0], -slope + u * t[1] + Math.abs(v) * p[1]], end = Math.min(0.118, len - 0.03);
    patches.push({ on, at: strap, mirror: m < 0, h: 0.0065, outline: [[0.0015, -0.025], [end - 0.018, -0.022], [end, 0], [end - 0.018, 0.022], [0.0015, 0.025]], high: 0.0048, stitch: [0.002, 0.0075] }); { const [q, x, y] = strap(end - 0.02, 0.0005); studs.push({ on: q, x, y, kind: 'rivet', off: 0.0046 }); }
    const c = 0.052, w = (y) => sl.hem + (sl.elbow - sl.hem) * 0.06 * ((y + sl.length) / c), n = `sleeve${s}`; patches.push({ on: n, mirror: m < 0, h: 0.0075, outline: [[-w(-sl.length) + 0.0004, -sl.length - 0.0004], [w(-sl.length) - 0.0004, -sl.length - 0.0004], [w(-sl.length + c) - 0.0004, -sl.length + c], [-w(-sl.length + c) + 0.0004, -sl.length + c]], high: 0.0026, stitch: [0.0018, 0.008] });
  }
  return { patches, studs, lines };
}
/** A wool jacket: a buttoned front, two pockets on the chest whose flaps have a button, slanted pockets at the hips, bands round the cuffs. */
function woolTrim({ size: d }) {
  const patches = [], studs = [], lines = [], L = d.length, { shoulder, sleeve: sl, short: e } = d, wide = e + 0.052;
  for (const [s, m] of [['L', 1], ['R', -1]]) {
    const on = `front${s}`, box = (x0, y0, x1, y1, o) => plate(Math.min(m * x0, m * x1), y0, Math.max(m * x0, m * x1), y1, o);
    patches.push({ on, at: (x, y) => [x * m < e ? `facing${s}` : on, x, y], h: 0.0075, outline: box(e - 0.003, -L - 0.0004, wide, -d.front - 0.006, { r: 0 }), high: 0.0036, stitch: [0.0075] });
    for (let y = -d.front - 0.085; y > -L + 0.05; y -= 0.098) studs.push({ on, x: m * (e + 0.021), y, kind: 'button', off: 0.0036 });
    const x0 = wide + 0.014, x1 = Math.min(x0 + 0.13, shoulder - (d.hollow ?? 0) - 0.018), y1 = -0.182 * (L / 0.64), mid = (x0 + x1) / 2, flap = [[x0 - 0.004, y1], [x0 - 0.004, y1 - 0.038], [mid - 0.014, y1 - 0.06], [mid + 0.014, y1 - 0.06], [x1 + 0.004, y1 - 0.038], [x1 + 0.004, y1]].map(([x, y]) => [m * x, y]);
    patches.push({ on, outline: box(x0, y1 - 0.158, x1, y1 - 0.012, { r: 0.016 }), high: 0.0032, stitch: [0.0075] }, { on, outline: m > 0 ? flap : flap.reverse(), high: 0.0076, stitch: [0.0075] }); studs.push({ on, x: m * mid, y: y1 - 0.043, kind: 'button', off: 0.0074 });
    const a = [m * (wide + 0.092), -L + 0.075], b = [m * (wide + 0.056), -L + 0.215], n = [(b[1] - a[1]) * 0.2, -(b[0] - a[0]) * 0.2], welt = [a, [a[0] + m * n[0], a[1] + m * n[1]], [b[0] + m * n[0], b[1] + m * n[1]], b]; patches.push({ on, outline: m > 0 ? welt : welt.reverse(), high: 0.0026, stitch: [0.006] });
    const c = 0.058, hem = -sl.length; patches.push({ on: `sleeve${s}`, mirror: m < 0, h: 0.0075, outline: [[-sl.hem + 0.0004, hem - 0.0004], [sl.hem - 0.0004, hem - 0.0004], [sl.hem - 0.0004, hem + c], [-sl.hem + 0.0004, hem + c]], high: 0.0034, stitch: [0.0075] });
  }
  return { patches, studs, lines };
}
/** An eyelet at each end of the hood, where its cord comes out. */
function hoodTrim({ size: { spot, whole } }) { return { studs: ['hoodL', 'hoodR'].map((on) => { const [x, y] = spot(0.05, whole(0.05) - 0.012); return { on, x, y, kind: 'eyelet', off: 0.0005 }; }) }; }
/** The V-neck's facing, closed right over left at the point, and two pockets on the front. */
function scrubTrim({ pieces, size: d }) {
  const f = pieces.find((p) => p.name === 'front'), left = f.edges.find(([n]) => n === 'neckL')[1], lines = [], patches = [], w = 0.016, to = (by) => { const q = beside(left, by).filter(([x]) => x > 0), [a, b] = q.slice(-2), t = b[0] / (a[0] - b[0]); return [...q, [0, b[1] - t * (a[1] - b[1])]]; };
  for (const [by, kind] of [[w, 'seam'], [w + 0.002, 'stitch'], [0.002, 'stitch']]) { const q = to(by); lines.push({ on: 'front', pts: q, kind }, { on: 'front', pts: q.map(([x, y]) => [-x, y]).reverse(), kind }); }
  lines.push({ on: 'front', pts: [[0, -d.front], to(w).at(-1)], kind: 'seam' });
  const x0 = 0.024, x1 = Math.min(x0 + 0.155, d.half / 2 - 0.028), y0 = -d.length + 0.045, y1 = y0 + 0.17; for (const m of [1, -1]) patches.push({ on: 'front', h: 0.0065, outline: plate(Math.min(m * x0, m * x1), y0, Math.max(m * x0, m * x1), y1, { r: 0.018, cutoff: true }), high: 0.0017, stitch: [0.002, 0.0075], lines: [{ pts: line([Math.min(m * x0, m * x1), y1 - 0.024], [Math.max(m * x0, m * x1), y1 - 0.024]) }] });
  return { patches, lines };
}

/** Blue jeans: curved pockets with rivets in front, a yoke and two patch pockets behind, all sewn with two rows of thread. */
function jeansTrim({ pieces, size: d, marks }) {
  const P = Object.fromEntries(pieces.map((p) => [p.name, p])), { patches, studs, lines } = bandTrim(d, marks), side = edgeOf(P.frontL, 'side'), wx = edgeOf(P.frontL, 'waist')[0][0], twice = (on, pts) => { for (const by of [0, 0.0055]) lines.push({ on, pts: by ? beside(pts, by) : pts }); }; lines.push(...flyLines(P, d));
  const back = edgeOf(P.backL, 'side'), fork = edgeOf(P.backL, 'fork'), yoke = [[across(back, -0.034), -0.034], [across(fork, -0.066), -0.066]], mid = (across(back, -0.12) + across(fork, -0.12)) / 2 - 0.004, w = 0.071;
  for (const s of ['L', 'R']) {
    const f = `front${s}`, b = `back${s}`, x1 = across(side, -0.078), mouth = curve([wx * 0.52, 0.002], [wx * 0.55, -0.048], [wx * 0.72, -0.078], [x1, -0.078], 20); lines.push({ on: f, pts: mouth, kind: 'seam' }); twice(f, mouth.map(([x, y]) => [x - 0.0015, y - 0.0015]).reverse());
    studs.push({ on: f, x: wx * 0.52 - 0.004, y: -0.008, kind: 'rivet' }, { on: f, x: x1 - 0.008, y: -0.086, kind: 'rivet' }); lines.push({ on: b, pts: yoke, kind: 'seam' }); twice(b, yoke.map(([x, y]) => [x, y - 0.0018]).reverse());
    const top = -0.082, low = -0.222, out = [[mid - w * 0.9, low + 0.024], [mid, low], [mid + w * 0.9, low + 0.024], [mid + w, top - 0.006], [mid - w, top + 0.006]]; patches.push({ on: b, mirror: s === 'L', outline: out, high: 0.0021, stitch: [0.002, 0.0075], lines: [{ pts: [[mid - w, top - 0.010], [mid + w, top - 0.022]] }, { pts: curve([mid - w * 0.94, top - 0.066], [mid - w * 0.4, top - 0.044], [mid - w * 0.2, top - 0.05], [mid, top - 0.076], 14) }, { pts: curve([mid, top - 0.076], [mid + w * 0.2, top - 0.05], [mid + w * 0.4, top - 0.044], [mid + w * 0.94, top - 0.066], 14) }] });
  }
  return { patches, studs, lines };
}
/** A flannel shirt: a band with buttons down the front, two pockets with pointed flaps on the chest, a yoke, and cuffs. */
function shirtTrim({ pieces, size: d }) {
  const patches = [], studs = [], lines = [], L = d.length, { sleeve: sl } = d, arm = edgeOf(pieces.find((p) => p.name === 'back'), 'armL');
  patches.push({ on: 'front', h: 0.0065, outline: plate(-0.0175, -L + 0.0012, 0.0175, -d.front - 0.0015, { r: 0 }), high: 0.0021, stitch: [0.0055] }); for (let y = -d.front - 0.045; y > -L + 0.07; y -= 0.088) studs.push({ on: 'front', x: 0, y, kind: 'button', off: 0.0019 });
  for (const [s, m] of [['L', 1], ['R', -1]]) {
    const x0 = 0.042, x1 = Math.min(x0 + 0.112, d.shoulder - 0.032), y1 = -0.168 * (L / 0.7), mid = (x0 + x1) / 2, way = (o) => { const q = o.map(([x, y]) => [m * x, y]); return m > 0 ? q : q.reverse(); };
    patches.push({ on: 'front', outline: way([[x0, y1 - 0.118], [mid, y1 - 0.134], [x1, y1 - 0.118], [x1, y1 - 0.01], [x0, y1 - 0.01]]), high: 0.0018, stitch: [0.002] }, { on: 'front', outline: way([[x0 - 0.003, y1 - 0.034], [mid, y1 - 0.05], [x1 + 0.003, y1 - 0.034], [x1 + 0.003, y1], [x0 - 0.003, y1]]), high: 0.0038, stitch: [0.002] }); studs.push({ on: 'front', x: m * mid, y: y1 - 0.036, kind: 'button', off: 0.0036 });
    const a = [m * d.neck, -0.03], b = [m * d.shoulder, -d.slope - 0.03]; for (const [by, kind] of [[0, 'seam'], [-0.0025, 'stitch']]) lines.push({ on: 'front', pts: [[a[0], a[1] + by], [b[0], b[1] + by]], kind });
    const c = 0.062, hem = -sl.length; patches.push({ on: `sleeve${s}`, mirror: m < 0, h: 0.0075, outline: [[-sl.hem + 0.0004, hem - 0.0004], [sl.hem - 0.0004, hem - 0.0004], [sl.hem + 0.0002, hem + c], [-sl.hem - 0.0002, hem + c]], high: 0.0023, stitch: [0.0045] }); studs.push({ on: `sleeve${s}`, x: -sl.hem * 0.5, y: hem + c / 2, kind: 'button', off: 0.0021 });
  }
  const y = -0.108, x = across(arm, y); for (const [by, kind] of [[0, 'seam'], [0.0025, 'stitch']]) lines.push({ on: 'back', pts: line([-x, y + by], [x, y + by]), kind });
  return { patches, studs, lines };
}
/** A trench coat: turned-back lapels, two rows of buttons, a flap for the rifle, straps on shoulders and cuffs, and a belt that hangs open. */
function trenchTrim({ pieces, size: d }) {
  const patches = [], studs = [], lines = [], L = d.length, { neck, shoulder, slope, sleeve: sl, short: e, front } = d, w = d.half / 2, folds = -front - 0.29, back = pieces.find((p) => p.name === 'back');
  for (const [s, m] of [['L', 1], ['R', -1]]) {
    const on = `front${s}`, way = (o) => { const q = o.map(([x, y]) => [m * x, y]); return m > 0 ? q : q.reverse(); }, edge = (x, y) => [x * m < e ? `facing${s}` : on, x, y];
    if (m < 0) patches.push({ on, outline: way([[e + 0.045, -front - 0.17], ...curve([e + 0.045, -front - 0.17], [e + 0.1, -front - 0.185], [w * 0.8, -front - 0.17], [across(edgeOf(back, 'sideL'), -front - 0.15) - 0.012, -front - 0.145], 10).slice(1), [shoulder - (d.hollow ?? 0) - 0.006, -slope - 0.07], [shoulder - 0.012, -slope - 0.012], [neck + 0.02, -0.016]]), high: 0.0036, stitch: [0.002, 0.0085] });
    const f = e - d.facing - 0.0006, lapel = [...curve([f, folds], [f + 0.035, folds + 0.05], [e + 0.075, folds + 0.17], [e + 0.098, -front - 0.050], 14), [e + 0.048, -front - 0.026], [e + 0.038, -front + 0.016], [e + 0.002, -front - 0.002], [f, -front - 0.0145]]; patches.push({ on, at: edge, outline: way(lapel), high: 0.0082, stitch: [0.0055] });
    for (const y of [folds - 0.022, folds - 0.142, folds - 0.262]) for (const x of m > 0 ? [e + 0.028, e + 0.128] : [e + 0.128]) if (y > -L + 0.1) studs.push({ on, x: m * x, y, kind: 'big', off: 0.0004 });
    const yb = d.belt - 0.16, a = [e + 0.17, yb - 0.105], b = [e + 0.128, yb + 0.06], n = [(b[1] - a[1]) * 0.19, -(b[0] - a[0]) * 0.19]; patches.push({ on, outline: way([a, [a[0] + n[0], a[1] + n[1]], [b[0] + n[0], b[1] + n[1]], b]), high: 0.0028, stitch: [0.002, 0.0085] });
    const dx = neck - shoulder, len = Math.hypot(dx, slope), t = [m * dx / len, slope / len], p = [-m * t[1], -Math.abs(t[0])], strap = (u, v) => [v >= 0 ? on : 'back', m * shoulder + u * t[0] + Math.abs(v) * p[0], -slope + u * t[1] + Math.abs(v) * p[1]], end = Math.min(0.118, len - 0.03);
    patches.push({ on, at: strap, mirror: m < 0, h: 0.0065, outline: [[0.0015, -0.023], [end - 0.018, -0.02], [end, 0], [end - 0.018, 0.02], [0.0015, 0.023]], high: 0.0056, stitch: [0.002] }); { const [q, x, y] = strap(end - 0.02, 0.0005); studs.push({ on: q, x, y, kind: 'button', off: 0.0054 }); }
    const c = -sl.length + 0.07, half = (y) => sl.hem + (sl.elbow - sl.hem) * 0.06 * ((y + sl.length) / 0.1); patches.push({ on: `sleeve${s}`, mirror: m < 0, h: 0.0075, outline: [[-half(c) + 0.0004, c], [half(c) - 0.0004, c], [half(c + 0.032) - 0.0004, c + 0.032], [-half(c + 0.032) + 0.0004, c + 0.032]], high: 0.0034, stitch: [0.002] }); studs.push({ on: `sleeve${s}`, x: sl.hem * 0.5, y: c + 0.016, kind: 'buckle', off: 0.0036 });
    // the belt hangs down from its loop in front
    const xh = w * 0.80, long = m > 0 ? 0.30 : 0.36; patches.push({ on, outline: way([[xh - 0.019, d.belt - long], [xh + 0.004, d.belt - long - (m > 0 ? 0 : 0.016)], [xh + 0.023, d.belt - long], [xh + 0.019, d.belt + 0.018], [xh - 0.019, d.belt + 0.018]]), high: 0.0052, stitch: [0.002, 0.0085] }); if (m > 0) studs.push({ on, x: m * (xh + 0.002), y: d.belt - long + 0.006, kind: 'buckle', off: 0.0052 });
  }
  const side = edgeOf(back, 'sideL'), wide = across(side, d.belt), round = (u, y) => (Math.abs(u) <= wide ? ['back', u, y] : [u > 0 ? 'frontL' : 'frontR', Math.sign(u) * (wide - (Math.abs(u) - wide)), y]), far = wide + (wide - w * 0.80) + 0.012, y0 = d.belt - 0.02, y1 = d.belt + 0.02;
  patches.push({ on: 'back', at: round, mirror: true, h: 0.0075, outline: plate(-far, y0, far, y1, { r: 0 }), high: 0.0044, stitch: [0.002, 0.0085] }); for (const x of [-wide, wide]) patches.push({ on: 'back', at: round, mirror: true, h: 0.0055, outline: plate(x - 0.0065, y0 - 0.012, x + 0.0065, y1 + 0.012, { r: 0 }), high: 0.0072, stitch: [0.0018] });
  const arm = edgeOf(back, 'armL'), yc = -0.2, xc = across(arm, yc), cape = [...curve([-xc, yc], [-xc * 0.5, yc - 0.045], [-0.02, yc - 0.05], [0, yc - 0.05], 14), ...curve([0, yc - 0.05], [0.02, yc - 0.05], [xc * 0.5, yc - 0.045], [xc, yc], 14).slice(1)]; for (const [by, kind] of [[0, 'seam'], [0.0025, 'stitch'], [0.0085, 'stitch']]) lines.push({ on: 'back', pts: cape.map(([x, y]) => [x, y + by]), kind });
  lines.push({ on: 'back', pts: line([0, -L], [0, yc - 0.05]), kind: 'seam' }, { on: 'back', pts: line([0.0025, -L], [0.0025, yc - 0.05]) });
  return { patches, studs, lines };
}
/** A belt over the seam between yoke and pleats, with loops at the sides, a buckle in front and a pointed end with an eyelet. */
function beltTrim({ size: d, marks: { angle, R2 } }) {
  const patches = [], total = angle * R2, high = 0.037, xb = 0.052, at = (x, y) => { let t = x / R2; t -= angle * Math.floor((t + angle / 4) / angle); const back = t > angle / 4, a = back ? t - angle / 2 : t, r = R2 - y; return [back ? 'yokeB' : 'yokeF', r * Math.sin(a), -r * Math.cos(a)]; }, more = { at, on: 'yokeF', h: 0.0075 };
  const cuts = [xb, xb + total * 0.215, xb + total * 0.5, xb + total * 0.76, xb + total]; for (let i = 1; i < cuts.length; i++) patches.push({ ...more, outline: plate(cuts[i - 1], -0.002, cuts[i], high, { r: 0 }), high: 0.005, stitch: [0.0026] });
  for (const x of cuts.slice(1, -1)) patches.push({ ...more, h: 0.006, outline: plate(x - 0.0065, -0.005, x + 0.0065, high + 0.006, { r: 0 }), high: 0.0076, stitch: [0.0018] });
  patches.push({ ...more, h: 0.006, outline: [[xb - 0.004, -0.0015], [xb + 0.066, -0.0015], [xb + 0.080, 0.0085], [xb + 0.080, 0.0265], [xb + 0.066, high - 0.0005], [xb - 0.004, high - 0.0005]], high: 0.0072, stitch: [0.0026] });
  const [on, x, y] = at(xb, high / 2 - 0.001), [on2, x2, y2] = at(xb + 0.046, high / 2 - 0.001); return { patches, studs: [{ on, x, y, kind: 'buckle', off: 0.0072 }, { on: on2, x: x2, y: y2, kind: 'eyelet', off: 0.0072 }], lines: [] };
}
const gown = (measures) => (fig) => { const d = measures(fig, fig.tape), p = gownPattern(d); d.below = below(fig, d, p.marks); return { ...p, place: (f, g) => placeTop(f, g, d), lead: (g) => leadGown(g, p.marks) }; };
const pleats = (measures) => (fig) => { const d = measures(fig), p = pleatPattern(d); return { ...p, place: (f, g) => placePleats(f, g, d, p.marks), hold: (f, g) => holdPleats(g, d, p.marks), lead: (g) => leadPleats(g, d, p.marks) }; };

const FLANNEL = { color: '#a02c20', plaid: ['#1d2126', '#17191d', '#d9cdb8'], sett: [0.094, 0.1, 1], thread: '#5d1d17', metal: '#e6dfd0', shine: 0 }, TRENCH = { color: '#c9a877', thread: '#ab8c5e', lining: '#c0a070', second: 'twill', metal: '#4b3425', shine: 0 };
export const GARMENTS = {
  boxytee: { cloth: 'heavyJersey', look: { color: '#1b1b1e' }, arms: true, pattern: top(boxyTee), side: arm, second: (n) => (n === 'collar' ? 1 : 0), thick: 0.0017,
    lines: (p, e) => (p === 'collar' ? null : e === 'hem' ? twin(p.startsWith('sleeve') ? 0.022 : 0.024) : e === 'neck' ? [{ by: 0.0035, pitch: 0.003 }] : null) },
  croptop: { cloth: 'stretchJersey', look: { color: '#c4c1ba' }, arms: true, pattern: top(fittedCrop), side: arm, thick: 0.0011, grip: 0.5,
    lines: (p, e) => (p === 'collar' ? null : e === 'hem' ? twin(0.013, 0.0026) : null) },
  scrubtop: { cloth: 'poplin', look: { color: '#3f83c9' }, arms: true, pattern: top(scrubTop), side: arm, thick: 0.0013, trim: scrubTrim,
    lines: (p, e) => (e === 'hem' ? [{ by: 0.025 }] : e.startsWith('vent') ? [{ by: 0.009 }] : e === 'neck' ? [{ by: 0.016, kind: 'seam' }, { by: 0.018 }, { by: 0.002 }] : e.startsWith('cap') ? null : e.startsWith('arm') || (e.startsWith('shoulder') && p === 'back') ? [{ by: 0.0065 }] : null) },
  fieldjacket: { cloth: 'washed', look: { color: '#565040', fade: '#8b8370', weft: '#625b4a', thread: '#454031', lining: '#232c40', second: 'jersey', metal: '#5a5850' }, tones: faded, arms: true, pattern: top(fieldJacket), side: arm, push: 0.6, second: (n) => (n.startsWith('facing') ? 1 : 0), thick: 0.0026, trim: fieldTrim,
    lines: (p, e) => (p.startsWith('facing') ? null : e === 'hem' ? (p.startsWith('sleeve') ? null : [{ by: 0.028 }, { by: 0.0025 }]) : e.startsWith('arm') || e.startsWith('side') || e === 'seamB' ? [{ by: 0.0018 }, { by: 0.0085 }] : e.startsWith('shoulder') && p === 'back' ? [{ by: 0.0018 }, { by: 0.0085 }] : null),
    over: { name: 'hood', tint: 'lining', cloth: 'fleece', look: { color: '#232c40', metal: '#8d8a82' }, pattern: hoodPattern, side: () => null, thick: 0.0052, inner: 0.016, trim: hoodTrim, lines: (p, e) => (e === 'outer' ? [{ by: 0.004 }, { by: 0.026 }] : e === 'middle' ? [{ by: 0.004 }] : e === 'end' ? [{ by: 0.004 }] : null) } },
  wooljacket: { cloth: 'wool', look: { color: '#c3b9a5', plaid: ['#4d1318', '#1b1e29', '#77736e'], thread: '#3a2a28', lining: '#ddd2bd', second: 'sherpa', metal: '#4a3a30', shine: 0 }, arms: true, pattern: top(woolJacket), side: arm, push: 0.6, second: (n) => (n.startsWith('facing') ? 1 : 0), thick: 0.0036, trim: woolTrim,
    lines: (p, e) => (p.startsWith('facing') ? null : e === 'hem' ? (p.startsWith('sleeve') ? null : [{ by: 0.03 }]) : e.startsWith('arm') || (e.startsWith('shoulder') && p === 'back') ? [{ by: 0.0075 }] : null),
    over: { name: 'collar', tint: 'lining', cloth: 'shearling', look: { color: '#ddd2bd', lining: '#5e2127', second: 'wool' }, pattern: collarPattern, side: () => null, thick: 0.0062, inner: 0.02, lines: () => null } },
  plaidshirt: { cloth: 'flannel', look: FLANNEL, arms: true, pattern: top(flannelShirt), side: arm, thick: 0.0014, trim: shirtTrim,
    lines: (p, e) => (e === 'hem' ? (p.startsWith('sleeve') ? null : [{ by: 0.0065 }]) : e.startsWith('arm') || (e.startsWith('shoulder') && p === 'back') ? [{ by: 0.0065 }] : null),
    over: { name: 'collar', cloth: 'flannel', look: FLANNEL, pattern: shirtCollar, side: () => null, thick: 0.002, inner: 0.02, lines: (p, e) => (p === 'fall' && e !== 'fold' ? [{ by: 0.0055 }] : null) } },
  trench: { cloth: 'gabardine', look: TRENCH, tones: darker, arms: true, pattern: top(trenchCoat), side: arm, push: 0.6, second: (n) => (n.startsWith('facing') ? 1 : 0), thick: 0.0024, trim: trenchTrim,
    lines: (p, e) => (p.startsWith('facing') ? null : e === 'hem' ? [{ by: 0.03 }] : e.startsWith('arm') || (e.startsWith('shoulder') && p === 'back') ? [{ by: 0.002 }, { by: 0.0085 }] : null),
    over: { name: 'collar', cloth: 'gabardine', look: TRENCH, tones: darker, pattern: coatCollar, side: () => null, thick: 0.0034, inner: 0.02, lines: (p, e) => (e === 'outer' || e === 'end' ? [{ by: 0.0055 }] : null) } },
  floraldress: { cloth: 'crepe', look: { color: '#1f5a5c', flowers: ['#ffd9a0', '#e0785a', '#7fae93'] }, arms: true, pattern: gown(summerDress), side: (n) => (n.startsWith('skirt') ? 'hips' : arm(n)), thick: 0.0011,
    lines: (p, e) => (e === 'hem' && !/^(front|back)$/.test(p) ? [{ by: p.startsWith('skirt') ? 0.018 : 0.01 }] : e.startsWith('neck') ? [{ by: 0.005 }] : null) },
  runtop: { cloth: 'sport', look: { color: '#d95832' }, arms: true, pattern: top(runningTop), side: arm, thick: 0.0016, grip: 0.5, taut: 6,
    lines: (p, e) => (e === 'hem' ? [{ by: 0.0025 }, { by: 0.024, pitch: 0.0026 }, { by: 0.027, pitch: 0.0026 }] : e.startsWith('neck') || e.startsWith('arm') ? [{ by: 0.0085, pitch: 0.0026 }, { by: 0.0085, kind: 'seam' }] : e.startsWith('side') ? [{ by: 0.0025, pitch: 0.0024 }] : null) },
  singlet: { cloth: 'mesh', look: { color: '#d95832' }, arms: true, pattern: top(runningSinglet), side: arm, thick: 0.0013,
    lines: (p, e) => (e === 'hem' ? twin(0.016, 0.0026) : e.startsWith('neck') || e.startsWith('arm') ? [{ by: 0.0085, kind: 'seam' }, { by: 0.0095, pitch: 0.0026 }] : e.startsWith('side') ? [{ by: 0.0025, pitch: 0.0026 }] : null) },
  tanktop: { cloth: 'ribbed', look: { color: '#efece6' }, arms: true, pattern: top(tankTop), side: arm, thick: 0.0015, grip: 0.4,
    lines: (p, e) => (e === 'hem' ? twin(0.02, 0.0028) : e.startsWith('neck') || e.startsWith('arm') ? [{ by: 0.0095, kind: 'seam' }, { by: 0.0105, pitch: 0.0026 }] : null) },
  runshorts: { cloth: 'nylon', look: { color: '#212e3d' }, pattern: legs((f, t, o) => runningShorts(f, t, o)), side: () => 'legs', thick: 0.0013, trim: cordTrim,
    lines: (p, e) => (p === 'band' ? (e === 'top' ? [{ by: 0.002 }, { by: 0.011 }, { by: 0.022 }] : null) : e === 'waist' ? [{ by: 0.002 }] : e === 'hem' ? [{ by: 0.009 }] : e === 'side' ? [{ by: 0.0055 }] : null) },
  tights: { cloth: 'sport', look: { color: '#1b343c' }, pattern: legs(runningTights), side: () => 'legs', thick: 0.0014, taut: 14, grip: 0.15,
    lines: (p, e) => (p === 'band' ? (e === 'top' ? [{ by: 0.003 }] : null) : e === 'waist' ? [{ by: 0.0025, pitch: 0.0024 }] : e === 'side' || e === 'inseam' || (e === 'fork' && p.endsWith('L')) ? [{ by: 0.0025, pitch: 0.0024 }] : e === 'hem' ? twin(0.016, 0.0026) : null) },
  shorttights: { cloth: 'sport', look: { color: '#1d2126' }, pattern: legs((f, t) => runningTights(f, t, { short: true })), side: () => 'legs', thick: 0.0014, taut: 14, grip: 0.15,
    lines: (p, e) => (p === 'band' ? (e === 'top' ? [{ by: 0.003 }] : null) : e === 'waist' ? [{ by: 0.0025, pitch: 0.0024 }] : e === 'side' || e === 'inseam' || (e === 'fork' && p.endsWith('L')) ? [{ by: 0.0025, pitch: 0.0024 }] : e === 'hem' ? twin(0.02, 0.0026) : null) },
  bluejeans: { cloth: 'denim', look: { color: '#26426b', fade: '#6d92b8', weft: '#d5dde2', thread: '#b98d58' }, tones: washed, pattern: legs((f, t) => trouserSize(f, t, { hem: 0.36, ease: 0.034, at: 0.345, short: 0.052, knee: 0.4 })), side: () => 'legs', thick: 0.0022, trim: jeansTrim,
    lines: (p, e) => (p === 'band' ? (e === 'endA' || e === 'endB' ? null : [{ by: 0.0022 }]) : e === 'fork' && p.endsWith('L') ? [{ by: 0.002 }, { by: 0.0075 }] : e === 'inseam' && p.startsWith('back') ? [{ by: 0.002 }, { by: 0.0075 }] : e === 'hem' ? [{ by: 0.012 }] : null) },
  cargoshorts: { cloth: 'twill', look: { color: '#8a2326', thread: '#3a0c0e' }, tones: darker, pattern: legs((f, t, o) => shortsSize(f, t, o)), side: () => 'legs', thick: 0.0024, trim: cargoTrim,
    lines: (p, e) => (p === 'band' ? (e === 'endA' || e === 'endB' ? null : [{ by: 0.0022 }]) : e === 'side' ? [{ by: 0.002 }, { by: 0.0075 }] : e === 'waist' ? [] : e === 'fork' ? (p === 'frontL' || p === 'backL' ? [{ by: 0.002 }, { by: 0.0075 }] : null) : null) },
  cargotrousers: { cloth: 'twill', look: { color: '#cdbf9c' }, camo: ['#87835f', '#625c43', '#454132'], pattern: legs((f, t, o) => trouserSize(f, t, { hem: 0.46, ease: 0.06, at: o?.at ?? 0.33, short: 0.078 })), side: () => 'legs', thick: 0.0022, trim: trouserTrim, lines: seamed(0.024) },
  sweatpants: { cloth: 'sweat', look: { color: '#a3a4a7', weft: '#6a6b70' }, pattern: legs((f, t) => trouserSize(f, t, { hem: 0.4, ease: 0.11, at: 0.31, cuff: 0.06, short: 0.055, knee: 0.62 })), side: () => 'legs', thick: 0.0024, second: (n) => (n === 'band' || n.startsWith('cuff') ? 1 : 0), trim: cordTrim,
    lines: (p, e) => (p === 'band' ? (e === 'top' ? [{ by: 0.012 }, { by: 0.024 }] : null) : e === 'waist' ? [{ by: 0.004 }] : e === 'hem' && !p.startsWith('cuff') ? [{ by: 0.004 }] : e === 'fork' && p.endsWith('L') ? [{ by: 0.003 }] : null) },
  scrubpants: { cloth: 'poplin', look: { color: '#3f83c9' }, pattern: legs((f, t) => trouserSize(f, t, { hem: 0.44, ease: 0.1, at: 0.33, short: 0.062, knee: 0.56, band: 0.036, gather: 0.13 })), side: () => 'legs', thick: 0.0014, second: () => 0, trim: cordTrim,
    lines: (p, e) => (p === 'band' ? (e === 'top' ? [{ by: 0.002 }] : null) : e === 'waist' ? [{ by: 0.002 }] : e === 'hem' ? [{ by: 0.025 }] : e === 'side' ? [{ by: 0.0065 }] : null) },
  pleatedmini: { cloth: 'denim', look: { color: '#1b3a62', fade: '#5f88b3', weft: '#d5dde2', thread: '#b98d58' }, tones: washed, pattern: pleats(miniSize), side: () => 'hips', thick: 0.0018, inner: 0.006, trim: beltTrim, keep: (p, e) => e !== 'pleated', stiffAt: (g, i) => { const n = g.pieces[g.piece[i]].name; return n.startsWith('yoke') ? 1 : 0.8; },
    lines: (p, e) => (e === 'top' ? [{ by: 0.0024 }, { by: 0.0085 }] : e === 'sideL' ? [{ by: 0.0022 }] : e === 'hem' ? [{ by: 0.0085 }] : null) },
};
