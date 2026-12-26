// Hair quality metrics, computed in Node without a browser. Phase 0 of the production plan.
//
//   node tools/hair-check/metrics.mjs                         all default cases, JSON to stdout
//   node tools/hair-check/metrics.mjs --sim                   also simulate a head shake (slower)
//   node tools/hair-check/metrics.mjs --write base.json       save as baseline
//   node tools/hair-check/metrics.mjs --check base.json       exit 1 if a metric got worse beyond its tolerance
//   node tools/hair-check/metrics.mjs --case long:24:woman    only this case (style:seed:kind), may repeat
//
// Shape metrics (no alpha: a card counts as opaque, so gaps found here are gaps in the geometry):
//   bare       fraction of the scalp inside the hairline (field > 0.6 cm) that is seen uncovered, per view
//   partMm     median width of the uncovered part, seen from above (styles with a part)
//   kinked     fraction of ribbons with a turn of more than 60 degrees between two rows
//   inside     fraction of ribbon points more than 1 mm inside the head (above the chin)
// Simulation metrics (--sim): deepest penetration and largest stretch during a head shake, sim and draw ms per frame.
import fs from 'node:fs';
import { people } from '../../test/node.mjs';
import { createHuman } from '../../src/character.js';
import { hairlineTraits } from '../../src/hairGroom.js';
import { buildRealisticHair, partLineAt, realisticHairlineField } from '../../src/hairLook.js';
import { createHairMotion } from '../../src/hairMotion.js';
import { HAIR_STYLES } from '../../src/vendor/hair.js';

const args = process.argv.slice(2), flag = (f) => args.includes(f), opt = (f) => { const i = args.indexOf(f); return i >= 0 ? args[i + 1] : null; };
const DEFAULT_CASES = ['long:24:woman', 'long:55:woman', 'bob:44:woman', 'sidepart:31:man', 'crop:58:man', 'ponytail:17:woman', 'bun:9:woman'];
const cases = args.flatMap((a, i) => (args[i - 1] === '--case' ? [a] : []));
const COLOR = { long: '#5b3a24', bob: '#1b1614', sidepart: '#231914', crop: '#5c5852' };

/** Larger is worse for every metric; `tol` is the allowed absolute increase before --check fails. */
export const TOLERANCE = { bareMean: 0.01, bareMax: 0.02, partMm: 0.6, kinked: 0.004, inside: 0.002, deepestMm: 0.5, stretchPct: 0.1 };

// ------------------------------------------------------------------------------------------------ software z-buffer
function makeView(toCam, up, center, size, W) {
  const n = norm(toCam), u = norm(cross(up, n)), v = cross(n, u);
  return { n, u, v, center, size, W, px: size / W };
}
function project(view, x, y, z) {
  const dx = x - view.center[0], dy = y - view.center[1], dz = z - view.center[2];
  return [((dx * view.u[0] + dy * view.u[1] + dz * view.u[2]) / view.size + 0.5) * view.W,
    (0.5 - (dx * view.v[0] + dy * view.v[1] + dz * view.v[2]) / view.size) * view.W,
    dx * view.n[0] + dy * view.n[1] + dz * view.n[2]];
}
/** Rasterise triangles; keeps the depth nearest the camera, and optionally one interpolated attribute of that surface. */
function raster(view, P, I, attr = null) {
  const W = view.W, depth = new Float32Array(W * W).fill(-Infinity), val = attr ? new Float32Array(W * W).fill(-99) : null;
  const S = new Float32Array((P.length / 3) * 3);
  for (let i = 0; i < P.length / 3; i++) S.set(project(view, P[i * 3], P[i * 3 + 1], P[i * 3 + 2]), i * 3);
  for (let t = 0; t < I.length; t += 3) {
    const a = I[t] * 3, b = I[t + 1] * 3, c = I[t + 2] * 3;
    const x0 = S[a], y0 = S[a + 1], x1 = S[b], y1 = S[b + 1], x2 = S[c], y2 = S[c + 1];
    const area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0); if (Math.abs(area) < 1e-12) continue;
    const xa = Math.max(0, Math.floor(Math.min(x0, x1, x2))), xb = Math.min(W - 1, Math.ceil(Math.max(x0, x1, x2)));
    const ya = Math.max(0, Math.floor(Math.min(y0, y1, y2))), yb = Math.min(W - 1, Math.ceil(Math.max(y0, y1, y2)));
    for (let y = ya; y <= yb; y++) for (let x = xa; x <= xb; x++) {
      const px = x + 0.5, py = y + 0.5;
      const w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) / area, w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) / area, w2 = 1 - w0 - w1;
      if (w0 < 0 || w1 < 0 || w2 < 0) continue;
      const d = w0 * S[a + 2] + w1 * S[b + 2] + w2 * S[c + 2], o = y * W + x;
      if (d > depth[o]) { depth[o] = d; if (val) val[o] = w0 * attr[I[t]] + w1 * attr[I[t + 1]] + w2 * attr[I[t + 2]]; }
    }
  }
  return { depth, val };
}
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => { const l = Math.hypot(...a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const median = (a) => { if (!a.length) return null; const s = [...a].sort((x, y) => x - y); return s[s.length >> 1]; };

// ------------------------------------------------------------------------------------------------ per case
function ribbonsOf(mesh) {
  const uv = mesh.geometry.getAttribute('uv').array, P = mesh.geometry.getAttribute('position').array, n = uv.length / 4, out = [];
  let start = 0;
  for (let i = 1; i <= n; i++) {
    if (i < n && uv[i * 4 + 1] > uv[i * 4 - 3]) continue;
    const C = []; for (let r = start; r < i; r++) { const o = r * 6; C.push([(P[o] + P[o + 3]) / 2, (P[o + 1] + P[o + 4]) / 2, (P[o + 2] + P[o + 5]) / 2]); }
    out.push(C); start = i;
  }
  return out;
}

export function measure({ style, seed, kind, sim = false }) {
  const actor = createHuman(people, {
    kind, seed, age: 30, height: kind === 'man' ? 1.8 : 1.7, bmi: 22,
    params: { hair: { style, color: COLOR[style] ?? '#3b281c' } },
    outfit: { top: { type: 'tank' }, bottom: { type: 'shorts' }, shoes: { type: 'none' } },
  });
  const c = actor.character, L = c.host.landmarks, k = L.H / 0.235, scalp = HAIR_STYLES[style]?.scalp, female = kind === 'woman';
  const t0 = performance.now(); const fresh = buildRealisticHair(c); const buildMs = performance.now() - t0;
  for (const m of fresh) m.geometry.dispose();
  const hair = c.hairMeshes.filter((m) => m.geometry.getAttribute('hairTang'));
  const out = { case: `${style}:${seed}:${kind}`, buildMs: +buildMs.toFixed(0), tris: hair.reduce((s, m) => s + m.geometry.index.count / 3, 0) };

  // kinks and points inside the head
  const head = c.meshes.head.geometry, HP = head.getAttribute('position').array, HN = head.getAttribute('normal').array, HI = head.index.array;
  const cell = 0.006, grid = new Map(), key = (x, y, z) => `${Math.floor(x / cell)},${Math.floor(y / cell)},${Math.floor(z / cell)}`;
  for (let i = 0; i < HP.length / 3; i++) { const kk = key(HP[i * 3], HP[i * 3 + 1], HP[i * 3 + 2]); if (!grid.has(kk)) grid.set(kk, []); grid.get(kk).push(i); }
  const signedToHead = (p) => {
    let best = -1, bd = Infinity; const cx = Math.floor(p[0] / cell), cy = Math.floor(p[1] / cell), cz = Math.floor(p[2] / cell);
    for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (let e = -1; e <= 1; e++) for (const i of grid.get(`${cx + a},${cy + b},${cz + e}`) ?? []) {
      const d = (HP[i * 3] - p[0]) ** 2 + (HP[i * 3 + 1] - p[1]) ** 2 + (HP[i * 3 + 2] - p[2]) ** 2; if (d < bd) { bd = d; best = i; }
    }
    return best < 0 ? Infinity : (p[0] - HP[best * 3]) * HN[best * 3] + (p[1] - HP[best * 3 + 1]) * HN[best * 3 + 1] + (p[2] - HP[best * 3 + 2]) * HN[best * 3 + 2];
  };
  let ribbons = 0, kinked = 0, pts = 0, inside = 0;
  for (const m of hair) for (const C of ribbonsOf(m)) {
    ribbons++; let bad = false;
    for (let r = 1; r < C.length - 1; r++) {
      const a = C[r].map((x, d) => x - C[r - 1][d]), b = C[r + 1].map((x, d) => x - C[r][d]), la = Math.hypot(...a), lb = Math.hypot(...b);
      if (la > 1e-6 && lb > 1e-6 && (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / la / lb < 0.5) bad = true;
    }
    if (bad) kinked++;
    for (let r = 1; r < C.length; r++) { if (C[r][1] < L.chinY) continue; pts++; if (signedToHead(C[r]) < -0.001) inside++; }
  }
  out.kinked = +(kinked / Math.max(1, ribbons)).toFixed(4); out.inside = +(inside / Math.max(1, pts)).toFixed(4);

  // coverage from five sides
  const hl = new Float32Array(HP.length / 3);
  for (let i = 0; i < hl.length; i++) hl[i] = realisticHairlineField(scalp, HP[i * 3], HP[i * 3 + 1], HP[i * 3 + 2], L, k, female, hairlineTraits(+seed, female));
  const center = [L.nose[0] * 0.4, L.eyeY + 0.03 * k, L.center[2]], size = 0.3 * k, W = 400;
  const views = { front: [[0, 0.15, 1], [0, 1, 0]], top: [[0, 1, 0], [0, 0, -1]], back: [[0, 0.15, -1], [0, 1, 0]], left: [[1, 0.1, 0], [0, 1, 0]], right: [[-1, 0.1, 0], [0, 1, 0]] };
  const HPall = [], HIall = []; let base = 0;
  for (const m of hair) { const P = m.geometry.getAttribute('position').array, I = m.geometry.index.array; HPall.push(P); HIall.push(I.map((i) => i + base)); base += P.length / 3; }
  const hairP = new Float32Array(base * 3); { let o = 0; for (const P of HPall) { hairP.set(P, o); o += P.length; } }
  const hairI = new Uint32Array(HIall.reduce((s, I) => s + I.length, 0)); { let o = 0; for (const I of HIall) { hairI.set(I, o); o += I.length; } }
  out.bare = {};
  for (const [name, [toCam, up]] of Object.entries(views)) {
    const view = makeView(toCam, up, center, size, W), headR = raster(view, HP, HI, hl), hairR = raster(view, hairP, hairI);
    let scalpPix = 0, bare = 0;
    const bareMap = new Uint8Array(W * W);
    for (let o = 0; o < W * W; o++) {
      if (!(headR.val[o] > 0.6)) continue; scalpPix++;
      if (hairR.depth[o] < headR.depth[o] + 0.0003) { bare++; bareMap[o] = 1; }
    }
    out.bare[name] = scalpPix ? +(bare / scalpPix).toFixed(4) : null;
    if (name === 'top' && HAIR_STYLES[style]?.groom?.part !== undefined) {
      const widths = [];
      for (let s = 0; s <= 12; s++) {
        const z = L.center[2] - 0.03 * k + (0.1 * k * s) / 12, xp = partLineAt(L, k, seed, z, HAIR_STYLES[style].groom.part);
        const [pxf, pyf] = project(view, xp, L.top, z), py = Math.round(pyf), px = Math.round(pxf); if (py < 0 || py >= W) continue;
        if (!(headR.val[py * W + px] > 0.6)) continue;
        let lo = px, hi = px, reach = Math.round(0.01 / view.px);
        // the part may not run exactly where the formula says: start from the nearest bare pixel within 3 mm
        if (!bareMap[py * W + px]) { const r3 = Math.round(0.003 / view.px); let f = -1; for (let d = 1; d <= r3 && f < 0; d++) { if (bareMap[py * W + px + d]) f = px + d; else if (bareMap[py * W + px - d]) f = px - d; } if (f < 0) { widths.push(0); continue; } lo = hi = f; }
        while (lo > 0 && px - lo < reach && bareMap[py * W + lo - 1]) lo--;
        while (hi < W - 1 && hi - px < reach && bareMap[py * W + hi + 1]) hi++;
        widths.push((hi - lo + 1) * view.px * 1000);
      }
      out.partMm = widths.length ? +median(widths).toFixed(2) : null;
    }
  }
  const b = Object.values(out.bare).filter((x) => x !== null);
  out.bareMean = +(b.reduce((s, x) => s + x, 0) / Math.max(1, b.length)).toFixed(4); out.bareMax = Math.max(0, ...b);

  if (sim) {
    actor.root.scale.setScalar(1 / actor.scaleFactor); actor.root.updateMatrixWorld(true);
    const motion = createHairMotion(people, c, { guides: 160, rate: 180 });
    if (motion) {
      motion.settle(0.5); let deepest = 0, stretch = 0, ms = 0, drawMs = 0; const headBone = c.human.byName.Bip01_Head, q0 = headBone.quaternion.clone();
      for (let i = 0; i < 90; i++) {
        headBone.quaternion.copy(q0); headBone.rotateY(0.6 * Math.sin(i / 9)); headBone.rotateX(0.2 * Math.sin(i / 14));
        actor.root.updateMatrixWorld(true); motion.update(1 / 60);
        deepest = Math.max(deepest, motion.stats.deepest); stretch = Math.max(stretch, motion.stats.strain); ms += motion.stats.ms; drawMs += motion.stats.drawMs;
      }
      Object.assign(out, { deepestMm: +deepest.toFixed(2), stretchPct: +(stretch * 100).toFixed(3), simMs: +(ms / 90).toFixed(2), drawMs: +(drawMs / 90).toFixed(2) });
      motion.dispose();
    }
  }
  actor.dispose?.();
  return out;
}

// ------------------------------------------------------------------------------------------------ main
if (import.meta.url === `file://${process.argv[1]}`) {
  const results = [];
  for (const cs of cases.length ? cases : DEFAULT_CASES) {
    const [style, seed, kind] = cs.split(':');
    const r = measure({ style, seed: +seed, kind: kind ?? 'woman', sim: flag('--sim') }); results.push(r);
    console.error(JSON.stringify(r));
  }
  const write = opt('--write'), check = opt('--check');
  if (write) fs.writeFileSync(write, `${JSON.stringify(results, null, 1)}\n`);
  if (!write && !check) console.log(JSON.stringify(results, null, 1));
  if (check) {
    const base = JSON.parse(fs.readFileSync(check, 'utf8')), worse = [];
    for (const r of results) {
      const b = base.find((x) => x.case === r.case); if (!b) continue;
      for (const [m, tol] of Object.entries(TOLERANCE)) if (typeof r[m] === 'number' && typeof b[m] === 'number' && r[m] > b[m] + tol) worse.push(`${r.case} ${m}: ${b[m]} -> ${r[m]} (tolerance ${tol})`);
    }
    if (worse.length) { console.error(`hair-check: ${worse.length} regression(s)\n  ${worse.join('\n  ')}`); process.exit(1); }
    console.error('hair-check: no regressions');
  }
}
