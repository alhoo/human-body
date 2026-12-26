// Tops: T-shaped patterns with set-in sleeves and a ribbed collar.
import { curve, lengthOf, line } from './cut.js';
import { reach } from './figure.js';

const PI = Math.PI, clamp = (x, a, b) => Math.min(b, Math.max(a, x)), smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
const mirrored = (pts) => pts.map(([x, y]) => [-x, y]).reverse();

/**
 * The pattern of a top. Lengths in metres, with 0 at the side of the neck: `half`: width laid flat; `length`; `neck`: half the width of the
 * neckline, `front`, `back`: how deep it is cut; `shoulder`: half the width across, `slope`: how much lower it is there; `armhole`: depth;
 * `apart`: the front is cut in two and worn open, this far from the middle, with a facing of width `facing` inside each edge, and `short` of the middle by so much, as the cloth to close it would only hang in folds; `vee`: the front is cut to a point; `vent`: how far the side seams are left open above the hem; `tail`: how much higher the hem is at the sides, for a shirt whose tails are round; `waist`: flat width at height `waistAt`, if it is shaped; `sleeve`: { length, top, hem } with half widths; `rib`: height of the collar.
 */
export function topPattern(d) {
  const { half, length, neck, front, back, shoulder, slope, armhole, sleeve, rib } = d, w = half / 2, under = -slope - armhole, hemW = (d.hem ?? half) / 2;
  const body = (name, deep, mirror) => {
    const rise = d.tail ?? 0, side = d.waist ? curve([hemW, -length], [d.waist / 2 - 0.004, -length + 0.06], [d.waist / 2, d.waistAt - 0.02], [w, under]) : line([hemW, -length + rise], [w, under]), half = rise ? curve([0, -length], [hemW * 0.5, -length], [hemW * 0.66, -length + rise], [hemW, -length + rise]) : null;
    const arm = curve([w, under], [w - (w - shoulder) * 0.75 - 0.004, under + armhole * 0.06], [shoulder - (d.hollow ?? 0.012), under + armhole * 0.45], [shoulder, -slope]);
    const vee = d.vee && !mirror, neckline = vee ? curve([neck, 0], [neck - 0.006, -deep * 0.36], [neck * 0.36, -deep * 0.74], [0, -deep]) : curve([neck, 0], [neck - 0.004, -deep * 0.62], [neck * 0.62, -deep], [0, -deep]);
    const v = d.vent ?? 0, open = [w + (hemW - w) * (1 - v / (length + under)), -length + v], sides = v ? [['ventL', line([hemW, -length], open)], ['sideL', line(open, [w, under])]] : [['sideL', side]], flip = ([n, e]) => [n.replace(/L$/, 'R'), mirrored(e)];
    const necks = vee ? [['neckL', neckline], ['neckR', mirrored(neckline)]] : [['neck', [...neckline, ...mirrored(neckline).slice(1)]]];
    return { name, mirror, edges: [['hem', half ? [...mirrored(half), ...half.slice(1)] : line([-hemW, -length], [hemW, -length])], ...sides, ['armL', arm], ['shoulderL', line([shoulder, -slope], [neck, 0])], ...necks, ['shoulderR', line([-neck, 0], [-shoulder, -slope])], ['armR', mirrored(arm)], ...sides.map(flip).reverse()] };
  };
  const back_ = body('back', back, true), pieces = [], seams = [], F = (s) => (d.apart ? `front${s}` : 'front'), flip = ([n, e]) => [n.replace(/L$/, 'R'), mirrored(e)], turned = ([first, ...rest]) => [flip(first), ...rest.map(flip).reverse()];
  if (d.apart) {
    const all = body('front', front).edges, of = (n) => all.find(([e]) => e === n), e = d.short ?? 0, neckL = curve([neck, 0], [neck - 0.004, -front * 0.62], [e + (neck - e) * 0.62, -front], [e, -front]), half = [['hem', line([e, -length], [hemW, -length])], ...(d.vent ? [of('ventL')] : []), of('sideL'), of('armL'), of('shoulderL'), ['neckL', neckL], ['cfL', line([e, -front], [e, -length])]];
    const f = e - d.facing, facing = [['hem', line([f, -length + 0.012], [e, -length])], ['cf', line([e, -length], [e, -front])], ['top', line([e, -front], [f, -front - 0.014])], ['free', line([f, -front - 0.014], [f, -length + 0.012])]];
    pieces.push({ name: 'frontL', edges: half }, { name: 'frontR', edges: turned(half) }, back_, { name: 'facingL', edges: facing }, { name: 'facingR', edges: turned(facing) }); for (const s of ['L', 'R']) seams.push([[`facing${s}`, 'cf'], [`front${s}`, `cf${s}`], true]);
  } else pieces.push(body('front', front), back_);
  for (const s of ['L', 'R']) seams.push([[F(s), `side${s}`], ['back', `side${s}`]], [[F(s), `shoulder${s}`], ['back', `shoulder${s}`]]);
  if (sleeve) {
    // the cap is as long as the armhole it is sewn into: its height follows from that
    const hole = lengthOf(pieces[0].edges.find(([n]) => n === 'armL')[1]); let lo = 0, hi = sleeve.top * 1.4, cap; const rise = (h) => curve([-sleeve.top, -h], [-sleeve.top * 0.55, -h], [-sleeve.top * 0.5, 0], [0, 0]);
    for (let i = 0; i < 30; i++) { const h = (lo + hi) / 2; cap = rise(h); if (lengthOf(cap) < hole) lo = h; else hi = h; } const h = (lo + hi) / 2; sleeve.cap = h;
    const seam = sleeve.elbow ? curve([sleeve.hem, -sleeve.length], [sleeve.hem, -sleeve.length + 0.1], [sleeve.elbow, -h - 0.12], [sleeve.top, -h]) : line([sleeve.hem, -sleeve.length], [sleeve.top, -h]);
    for (const s of ['L', 'R']) {
      pieces.push({ name: `sleeve${s}`, mirror: s === 'R', edges: [['hem', line([-sleeve.hem, -sleeve.length], [sleeve.hem, -sleeve.length])], ['seamB', seam], ['capB', cap.map(([x, y]) => [-x, y])], ['capF', cap.slice().reverse()], ['seamF', mirrored(seam)]] });
      seams.push([[`sleeve${s}`, 'seamF'], [`sleeve${s}`, 'seamB'], true], [[`sleeve${s}`, 'capF'], [F(s), `arm${s}`], s === 'L'], [[`sleeve${s}`, 'capB'], ['back', `arm${s}`], s === 'R']);
    }
  }
  if (rib) {
    const f = lengthOf(pieces[0].edges.find(([n]) => n === 'neck')[1]), b = lengthOf(pieces[1].edges.find(([n]) => n === 'neck')[1]), k = d.ribStretch ?? 0.88, lf = f * k, l = (f + b) * k;
    pieces.push({ name: 'collar', h: Math.min(0.0085, rib / 2.4), edges: [['front', line([0, 0], [lf, 0])], ['back', line([lf, 0], [l, 0])], ['endB', line([l, 0], [l, rib])], ['top', line([l, rib], [0, rib])], ['endA', line([0, rib], [0, 0])]] });
    seams.push([['collar', 'front'], ['front', 'neck'], true], [['collar', 'back'], ['back', 'neck'], false], [['collar', 'endA'], ['collar', 'endB'], true]);
  }
  return { pieces, seams, size: d };
}

/** Where the pieces are held around the figure before they are let go. `slack`: how far off the arm a sleeve starts. */
export function placeTop(fig, garment, d) {
  const { pieces, flat, piece, sewn, knots } = garment, X = new Float64Array(knots * 3), count = new Float64Array(knots), under = -d.slope - d.armhole, [yn, zn] = fig.ridge(d.neck), y0 = yn + 0.012, w = d.half / 2;
  // round the body with room to spare: an ellipse as long as the cloth, or the body itself where that is wider
  const chest = fig.outline(y0 + under), zs = chest.map((p) => p[1]), deep = (Math.max(...zs) - Math.min(...zs)) / 2, zc = (Math.max(...zs) + Math.min(...zs)) / 2, a = w * 0.93, front = Math.max(deep + 0.02, w * 0.55);
  const apart = d.apart ? d.apart - (d.short ?? 0) : 0, beside = (name, x) => (apart && name !== 'back' ? x + (name.endsWith('L') ? 1 : -1) * apart * Math.max(0, 1 - Math.abs(x) / w) : x); // the halves of an open front start where they will hang
  const put = (i, x, y, z) => { const k = sewn[i] * 3; X[k] += x; X[k + 1] += y; X[k + 2] += z; count[sewn[i]]++; };
  const collar = pieces.findIndex((p) => p.name === 'collar'), l = collar >= 0 ? lengthOf(pieces[collar].edges[0][1]) + lengthOf(pieces[collar].edges[1][1]) : 0, lf = collar >= 0 ? lengthOf(pieces[collar].edges[0][1]) : 0;
  for (let i = 0; i < piece.length; i++) {
    const { name } = pieces[piece[i]], x = flat[i * 2], y = flat[i * 2 + 1];
    if (/^(front|facing|back)/.test(name)) {
      const t = clamp((beside(name, x) / w) * (PI / 2), -PI / 2, PI / 2), up = smooth(under - 0.04, -d.slope * Math.min(1, Math.abs(x) / d.shoulder), y), f = name === 'back' ? -1 : 1, half = front * Math.sqrt(Math.max(0, 1 - up ** 1.6));
      let ex = a * Math.sin(t), ez = f * front * Math.cos(t); const r = Math.hypot(ex, ez), need = reach(fig.outline(Math.min(y0 + y, y0 + under)), Math.atan2(ex, ez), 0, zc) + 0.012; if (need > r) { ex *= need / r; ez *= need / r; }
      put(i, ex * (1 - up) + x * up, y0 + y, (zc * (1 - up) + zn * up) + ez * (1 - up) * Math.sqrt(Math.max(0, 1 - up ** 1.6)) + f * half * up);
    } else if (d.below && name.startsWith('skirt')) put(i, ...d.below(name, x, y));
    else if (name === 'collar') {
      const t = x < lf ? -PI / 2 + (PI * x) / lf : PI / 2 + (PI * (x - lf)) / (l - lf), r = d.neck + 0.004; put(i, r * Math.sin(t), y0 - (x < lf ? d.front * Math.cos(t) ** 2 * 0.8 : -0) + y, zn + 0.01 + r * 1.05 * Math.cos(t));
    } else {
      const m = name.endsWith('L') ? 1 : -1, arm = fig.arms[name.at(-1)], S = [m * d.shoulder, y0 - d.slope, arm.shoulder[2]], dir = [0, 1, 2].map((k) => arm.wrist[k] - arm.shoulder[k]), q = Math.hypot(...dir); for (let k = 0; k < 3; k++) dir[k] /= q;
      // along the arm, bent at the elbow
      const upper = Math.hypot(...[0, 1, 2].map((k) => arm.elbow[k] - arm.shoulder[k])), out = [-m * dir[1] * m, m * dir[0] * m, 0], half = d.sleeve.top + (d.sleeve.hem - d.sleeve.top) * clamp((-y - d.sleeve.cap) / (d.sleeve.length - d.sleeve.cap), 0, 1), r = half / PI, th = (x / half) * PI; if (out[0] * m < 0) { out[0] *= -1; out[1] *= -1; }
      const from = arm.shoulder, along = -y + Math.hypot(S[0] - from[0], S[1] - from[1]) * 0.55, e = along <= upper ? [from, arm.elbow, along / upper] : [arm.elbow, arm.wrist, (along - upper) / Math.hypot(...[0, 1, 2].map((k) => arm.wrist[k] - arm.elbow[k]))], c = [0, 1, 2].map((k) => e[0][k] + e[2] * (e[1][k] - e[0][k])), R = Math.max(r, (d.arm[0] + (d.arm[1] - d.arm[0]) * clamp(along / 0.5, 0, 1)) / (2 * PI) * 1.12 + 0.006);
      put(i, c[0] + R * Math.cos(th) * out[0] + (S[0] - from[0]) * 0.2 * (1 - smooth(0, 0.2, -y)), c[1] + R * Math.cos(th) * out[1] + 0.01, c[2] - R * Math.sin(th));
    }
  }
  for (let k = 0; k < knots; k++) for (let j = 0; j < 3; j++) X[k * 3 + j] /= count[k];
  return X;
}

/** An oversized T-shirt of heavy cotton with dropped shoulders. */
export function boxyTee(fig, tape) {
  const s = fig.s, half = tape.chest_girth / 2 + 0.125 * s, shoulder = half / 2 - 0.018 * s;
  return { half, length: 0.695 * s, neck: fig.coords.neckR + 0.024 * s, front: 0.09 * s, back: 0.02 * s, shoulder, slope: 0.055 * s, armhole: 0.255 * s, hollow: 0.004, rib: 0.025, ribStretch: 0.9, arm: [tape.arm_girth, tape.wrist_girth], sleeve: { length: 0.262 * s, top: 0.24 * s, hem: 0.215 * s } };
}
/** Who wears a jacket open holds its edges apart: they do not swing back to the middle. */
export function holdOpen(g, d) {
  const want = new Map(); for (const [s, m] of [['L', 1], ['R', -1]]) for (const i of g.edge(`front${s}`, `cf${s}`)) { const y = -g.flat[i * 2 + 1]; want.set(g.sewn[i], m * d.apart * (0.62 + 0.38 * smooth(d.front, d.front + 0.16, y))); }
  return { pull: (X) => { for (const [k, x] of want) { const o = k * 3, by = (x - X[o]) * Math.sign(x); if (by > 0) X[o] += Math.sign(x) * Math.min(0.0015, by); } } };
}
/** Changes the measures of a top that is worn inside another one: an ordinary fit, however wide it is when it is worn alone. */
export function underneath(fig, d) {
  const { s, tape } = { s: fig.s, tape: fig.host.tape }, arm = tape.arm_girth / 2; let hip = 0; for (let y = fig.crotch + 0.02; y < fig.yT(0.34); y += 0.02) hip = Math.max(hip, fig.girth(y));
  d.half = Math.min(d.half, tape.chest_girth / 2 + 0.04 * s); d.hem = Math.min(d.hem ?? Infinity, Math.max(d.half, hip / 2 + 0.022 * s)); d.shoulder = Math.min(d.shoulder, tape.biacromial_breadth / 2 + 0.008 * s); d.armhole = Math.min(d.armhole, 0.212 * s + (arm - 0.14) * 0.3); if (d.sleeve) { d.sleeve.top = Math.min(d.sleeve.top, arm + 0.036 * s); d.sleeve.hem = Math.min(d.sleeve.hem, arm + 0.026 * s); }
}
/** A field jacket: wide enough to go over a shirt, to below the hips, with long sleeves. */
export function fieldJacket(fig, tape) {
  const s = fig.s, neck = fig.coords.neckR + 0.02 * s, [y0] = fig.ridge(neck), hemY = fig.crotch - 0.045 * s, arm = tape.arm_girth / 2, reachOf = (a, b) => Math.hypot(...[0, 1, 2].map((k) => a[k] - b[k])), long = reachOf(fig.arms.L.shoulder, fig.arms.L.elbow) + reachOf(fig.arms.L.elbow, fig.arms.L.wrist); let hip = 0; for (let y = fig.crotch + 0.02; y < fig.yT(0.34); y += 0.02) hip = Math.max(hip, fig.girth(y));
  const half = Math.max(tape.chest_girth / 2 + 0.085 * s, hip / 2 + 0.05 * s);
  return { half, hem: Math.max(half - 0.02 * s, hip / 2 + 0.05 * s), length: y0 - hemY + 0.02, neck, front: 0.082 * s, back: 0.02 * s, apart: 0.105 * s, short: 0.055 * s, facing: 0.034 * s, shoulder: tape.biacromial_breadth / 2 + 0.034 * s, slope: 0.046 * s, armhole: 0.232 * s + (arm - 0.14) * 0.3, hollow: 0.014 * s, arm: [tape.arm_girth, tape.wrist_girth], sleeve: { length: long - 0.004 * s, top: arm + 0.066 * s, elbow: arm + 0.05 * s, hem: tape.wrist_girth / 2 + 0.056 * s } };
}
/** A jacket of thick wool, to the hips. */
export function woolJacket(fig, tape) { const d = fieldJacket(fig, tape), { s } = fig; return { ...d, half: d.half + 0.012 * s, hem: d.half - 0.012 * s, length: d.length - 0.085 * s, apart: 0.088 * s, short: 0.045 * s, facing: 0.04 * s }; }
/** A flannel shirt: woven, so it is cut with room, buttoned up in front, with long sleeves gathered into cuffs and round tails. */
export function flannelShirt(fig, tape) {
  const s = fig.s, neck = fig.coords.neckR + 0.012 * s, [y0] = fig.ridge(neck), arm = tape.arm_girth / 2, dist = (a, b) => Math.hypot(...[0, 1, 2].map((k) => a[k] - b[k])), long = dist(fig.arms.L.shoulder, fig.arms.L.elbow) + dist(fig.arms.L.elbow, fig.arms.L.wrist); let hip = 0; for (let y = fig.crotch + 0.02; y < fig.yT(0.34); y += 0.02) hip = Math.max(hip, fig.girth(y));
  const half = Math.max(tape.chest_girth / 2 + 0.058 * s, hip / 2 + 0.024 * s);
  return { half, hem: Math.max(half - 0.012 * s, hip / 2 + 0.03 * s), length: y0 - fig.crotch + 0.03 * s, tail: 0.052 * s, neck, front: 0.078 * s, back: 0.018 * s, shoulder: tape.biacromial_breadth / 2 + 0.014 * s, slope: 0.046 * s, armhole: 0.208 * s + (arm - 0.14) * 0.3, hollow: 0.014 * s, arm: [tape.arm_girth, tape.wrist_girth], sleeve: { length: long + 0.022 * s, top: arm + 0.05 * s, elbow: arm + 0.04 * s, hem: tape.wrist_girth / 2 + 0.024 * s } };
}
/** A trench coat to the knees, worn open. */
export function trenchCoat(fig, tape) {
  const d = fieldJacket(fig, tape), { s } = fig, [y0] = fig.ridge(d.neck), arm = tape.arm_girth / 2; let waist = Infinity, at = 0; for (let y = fig.yT(0.34); y < fig.yT(0.6); y += 0.01) { const g = fig.girth(y); if (g < waist) { waist = g; at = y; } }
  return { ...d, half: d.half - 0.006 * s, hem: d.half + 0.034 * s, length: y0 - fig.crotch + 0.33 * s, belt: at - y0, front: 0.084 * s, apart: 0.112 * s, short: 0.05 * s, facing: 0.045 * s, shoulder: tape.biacromial_breadth / 2 + 0.026 * s, armhole: 0.224 * s + (arm - 0.14) * 0.3, sleeve: { ...d.sleeve, top: arm + 0.058 * s, elbow: arm + 0.043 * s, hem: tape.wrist_girth / 2 + 0.052 * s } };
}
/** The top of a set of scrubs: woven cotton that does not stretch, so it is cut wide, with a V-neck to get the head through, short set-in sleeves and vents at the sides. */
export function scrubTop(fig, tape) {
  const s = fig.s, [y0] = fig.ridge(fig.coords.neckR + 0.022 * s), hemY = fig.crotch - 0.005 * s; let hip = 0; for (let y = fig.crotch + 0.02; y < fig.yT(0.34); y += 0.02) hip = Math.max(hip, fig.girth(y));
  const half = Math.max(tape.chest_girth / 2 + 0.062 * s, hip / 2 + 0.028 * s), arm = tape.arm_girth / 2;
  return { half, hem: Math.max(half, hip / 2 + 0.036 * s), length: y0 - hemY + 0.012, neck: fig.coords.neckR + 0.022 * s, vee: true, front: 0.158 * s, back: 0.022 * s, shoulder: tape.biacromial_breadth / 2 + 0.018 * s, slope: 0.046 * s, armhole: 0.205 * s + (arm - 0.14) * 0.3, hollow: 0.014 * s, vent: 0.055 * s, arm: [tape.arm_girth, tape.wrist_girth], sleeve: { length: 0.225 * s, top: arm + 0.046 * s, hem: arm + 0.034 * s } };
}
/** A thin, close-fitting long sleeve that ends below the bust, with sleeves down over the wrists. Smaller than the body: it is the stretch that makes it fit. */
export function fittedCrop(fig, tape) {
  const s = fig.s, [y0] = fig.ridge(fig.coords.neckR + 0.02 * s), hemY = fig.yT(0.47), arm = fig.arms.L, reachOf = (a, b) => Math.hypot(...[0, 1, 2].map((k) => a[k] - b[k])), long = reachOf(arm.shoulder, arm.elbow) + reachOf(arm.elbow, arm.wrist), shoulder = tape.biacromial_breadth / 2 + 0.002 * s, under = y0 - 0.215 * s;
  return { half: tape.chest_girth / 2 * 0.95, hem: fig.girth(hemY) / 2 * 0.965, length: y0 - hemY, neck: fig.coords.neckR + 0.02 * s, front: 0.072 * s, back: 0.018 * s, shoulder, slope: 0.04 * s, armhole: (y0 - 0.04 * s - under) * 0.98, hollow: 0.022 * s, rib: 0.012, ribStretch: 0.93, arm: [tape.arm_girth, tape.wrist_girth],
    sleeve: { length: long - 0.026 * s, top: tape.arm_girth / 2 * 1.04, elbow: tape.arm_girth / 2 * 0.86, hem: tape.wrist_girth / 2 * 1.06 } };
}
