// Clothes on bent skin: even edges, also where an armpit opens, and cloth that keeps its place on the body.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import { people } from './node.mjs';
import { createHuman, wear } from '../src/character.js';
import { bendCharacter, loadCorrectives } from '../src/correctives.js';
import { poseIdle } from '../src/motion.js';
import { adjacency, edgeDistance } from '../src/vendor/geometry.js';
import { bodyCoords } from '../src/vendor/wardrobe.js';
import { easyTwist, frameOf, poseOf, setPose } from '../demo/bend/poses.js';
import { STAR } from '../demo/film/acts/wardrobe.js';

const learned = await loadCorrectives(async (f) => { const b = fs.readFileSync(new URL(`../model/${f}`, import.meta.url)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); });

function dressed(sex, top, inner) {
  const actor = createHuman(people, { seed: 17, sex, kind: sex === 'female' ? 'woman' : 'man', age: 30, bmi: sex === 'female' ? 21.8 : 24.5, outfit: { top: { type: top, color: '#888888' }, ...(inner && { inner: { type: inner, color: '#aaaaaa' } }), bottom: { type: 'shorts', color: '#333333' }, shoes: { type: 'none' } } }), c = actor.character;
  actor.root.scale.setScalar(1 / actor.scaleFactor); poseIdle(actor, 0);
  const frame = frameOf(c.human, c.rest.joints, people.rig), mesh = c.garments.find((m) => m.name === 'top'), g = mesh.geometry, P = g.getAttribute('position'), K = g.getAttribute('skinIndex').array, W = g.getAttribute('skinWeight').array, rest = P.array.slice(), restNormals = g.getAttribute('normal').array.slice(), bend = bendCharacter(people, learned, c);
  return { c, frame, actor, g, P, rest, restNormals, bend,
    /** Points of the top with the arms so far up. */
    raise(up, plane = 15) {
      const o = { arm: { up, plane, twist: easyTwist(up, plane) } }; setPose(c.human, poseOf(frame, { left: o, right: o })); actor.root.updateMatrixWorld(true); bend.update({ rounds: 4 });
      const M = bend.bones, X = new Float32Array(rest.length); for (let i = 0; i < P.count; i++) for (let k = i * 4; k < i * 4 + 4; k++) for (let r = 0, m = K[k] * 12; r < 3 && W[k]; r++) X[i * 3 + r] += W[k] * (M[m + r * 4] * P.array[i * 3] + M[m + r * 4 + 1] * P.array[i * 3 + 1] + M[m + r * 4 + 2] * P.array[i * 3 + 2] + M[m + r * 4 + 3]); return X;
    } };
}

/** The closed edges of a mesh, each as a list of points. */
function edges(I, least = 15) {
  const all = new Set(), next = new Map(), seen = new Set(), loops = []; for (let t = 0; t < I.length; t++) all.add(I[t] * 1e6 + I[t % 3 === 2 ? t - 2 : t + 1]);
  for (const e of all) { const a = Math.floor(e / 1e6), b = e % 1e6; if (!all.has(b * 1e6 + a)) next.set(a, b); }
  for (const s of next.keys()) { const l = []; for (let v = s; v !== undefined && !seen.has(v); v = next.get(v)) { seen.add(v); l.push(v); } if (l.length > least) loops.push(l); } return loops;
}
/** How far an edge strays from itself evened out over 40 mm, in mm: more than this of it nowhere but on 2 % of its length. */
function strays(X, l) {
  const n = 400, at = [0], line = []; l.forEach((v, i) => { const w = l[(i + 1) % l.length]; at.push(at[i] + Math.hypot(X[v * 3] - X[w * 3], X[v * 3 + 1] - X[w * 3 + 1], X[v * 3 + 2] - X[w * 3 + 2])); });
  for (let k = 0, i = 0; k < n; k++) { const s = (k / n) * at[l.length]; while (at[i + 1] < s) i++; const v = l[i], w = l[(i + 1) % l.length], t = (s - at[i]) / (at[i + 1] - at[i] || 1); line.push([0, 1, 2].map((q) => X[v * 3 + q] + t * (X[w * 3 + q] - X[v * 3 + q]))); }
  const h = Math.round((0.02 / at[l.length]) * n); return line.map((p, k) => { const m = [0, 0, 0]; for (let j = -h; j <= h; j++) for (let q = 0; q < 3; q++) m[q] += (h + 1 - Math.abs(j)) * line[(k + j + n) % n][q]; return Math.hypot(...m.map((x, q) => x / (h + 1) ** 2 - p[q])) * 1000; }).sort((a, b) => a - b)[Math.floor(n * 0.98)];
}

test('armholes and neckline of a tank top run evenly, however far the arms are up', () => {
  for (const sex of ['female', 'male']) {
    const { g, rest, raise } = dressed(sex, 'tank'), loops = edges(g.index.array).filter((l) => l.reduce((s, v) => s + rest[v * 3 + 1], 0) / l.length > 1.05); assert.equal(loops.length, 3, 'two armholes and a neckline');
    for (const up of [20, 90, 130, 155]) { const X = raise(up); for (const l of loops) assert.ok(strays(X, l) < 2.6, `${sex}, arms at ${up}: an edge strays by ${strays(X, l).toFixed(1)} mm`); }
  }
});
test('a sleeveless top leaves both shoulders equally bare', () => {
  // the woman of the film: at the top of one of her armholes a single point of skin lies 2 cm higher than its twin
  const { params, ...who } = STAR, c = createHuman(people, { ...who, outfit: { top: { type: 'sundress', color: '#888888' }, bottom: { type: 'none' }, shoes: { type: 'none' } } }).character, g = c.garments.find((m) => m.name === 'top').geometry, P = g.getAttribute('position');
  const holes = edges(g.index.array).map((l) => ({ mid: l.reduce((s, v) => s + P.getX(v), 0) / l.length, out: Math.max(...l.map((v) => Math.abs(P.getX(v)))), up: Math.max(...l.map((v) => P.getY(v))) })).filter((h) => Math.abs(h.mid) > 0.06).sort((a, b) => a.mid - b.mid);
  assert.equal(holes.length, 2); for (const k of ['out', 'up']) assert.ok(Math.abs(holes[0][k] - holes[1][k]) < 0.01, `${k}: right ${(holes[0][k] * 100).toFixed(1)} cm, left ${(holes[1][k] * 100).toFixed(1)} cm`);
});

test('cloth stays outside the skin it was cut from and is given back unchanged', () => {
  const { c, g, P, rest, restNormals, bend, raise } = dressed('male', 'tee'), source = g.userData.source, B = c.host.body.positions, S = c.rest.positions, same = new Map(); for (let v = 0; v < S.length / 3; v++) same.set(`${Math.fround(S[v * 3])},${Math.fround(S[v * 3 + 1])},${Math.fround(S[v * 3 + 2])}`, v);
  assert.equal(source.length, P.count);
  for (const up of [20, 90, 130, 155]) {
    const X = raise(up), skin = bend.core.moved.slice(), N = bend.core.normals(true); let under = 0, count = 0;
    for (let i = 0; i < P.count; i++) { const v = same.get(`${B[source[i] * 3]},${B[source[i] * 3 + 1]},${B[source[i] * 3 + 2]}`) * 3; if (!(bend.isUsed[v / 3])) continue; count++; if ((X[i * 3] - skin[v]) * N[v] + (X[i * 3 + 1] - skin[v + 1]) * N[v + 1] + (X[i * 3 + 2] - skin[v + 2]) * N[v + 2] < -0.001) under++; }
    assert.ok(count > 3000 && under / count < 0.004, `arms at ${up}: ${under} of ${count} points of the cloth lie under the skin`);
  }
  bend.off(); assert.deepEqual(P.array, rest); assert.deepEqual(g.getAttribute('normal').array, restNormals);
});

test('distance to an edge is the shortest way along the mesh', () => {
  const n = 40, P = new Float32Array(n * n * 3), I = [], seeds = new Uint8Array(n * n), near = (i) => { const x = Math.sin(i * 12.9898) * 43758.5453; return (x - Math.floor(x) - 0.5) * 0.005; }; for (let i = 0; i < n * n; i++) { P[i * 3] = (i % n) * 0.007 + near(i); P[i * 3 + 1] = Math.floor(i / n) * 0.007 + near(i + 0.3); if (i % n === 0) seeds[i] = 1; }
  for (let y = 0; y < n - 1; y++) for (let x = 0; x < n - 1; x++) { const a = y * n + x; I.push(a, a + 1, a + n, a + 1, a + n + 1, a + n); }
  const adj = adjacency(n * n, I), d = edgeDistance(P, adj, seeds), way = Array.from(seeds, (s) => (s ? 0 : Infinity)); // the plain way to work it out: until nothing gets shorter
  for (let more = true; more;) { more = false; for (let i = 0; i < n * n; i++) for (let k = adj.offsets[i]; k < adj.offsets[i + 1]; k++) { const j = adj.list[k], l = way[j] + Math.hypot(P[i * 3] - P[j * 3], P[i * 3 + 1] - P[j * 3 + 1]); if (l < way[i] - 1e-12) { way[i] = l; more = true; } } }
  for (let i = 0; i < n * n; i++) assert.ok(Math.abs(d[i] - way[i]) < 1e-5, `point ${i} is ${(way[i] * 1000).toFixed(1)} mm from the edge, not ${(d[i] * 1000).toFixed(1)}`);
});
test('necklines and collars run evenly, and no scraps of cloth are left on the neck', () => {
  for (const [sex, top, down, raised] of [['male', 'tee', 1.5, 2], ['female', 'coat', 2.2, 2.9], ['male', 'shirt', 2, 2.7]]) { // the tip of a V strays by itself, and with the arms up the opening gets narrower
    const { c, g, rest, raise } = dressed(sex, top), k = bodyCoords(c.host), high = (l) => Math.max(...l.map((v) => rest[v * 3 + 1])), all = edges(g.index.array, 2).filter((l) => high(l) > k.collarY - 0.02); assert.equal(all.length, 1, `${top}: one neckline, not ${all.length} edges`);
    for (const up of [20, 130]) { const s = strays(raise(up), all[0]); assert.ok(s < (up > 90 ? raised : down), `${top}, arms at ${up}: the neckline strays by ${s.toFixed(1)} mm`); }
  }
});
test('under a collar that stands off the neck there is skin, not a hole', () => {
  const { c, g, P } = dressed('female', 'coat'), { positions: B, indices: I } = c.host.body, k = bodyCoords(c.host), key = (a, b, d) => [a, b, d].sort((x, y) => x - y).join(), J = c.meshes.body.geometry.index.array, shown = new Set(); for (let t = 0; t < J.length; t += 3) shown.add(key(J[t], J[t + 1], J[t + 2]));
  const rim = edges(g.index.array).filter((l) => l.some((v) => P.array[v * 3 + 1] > k.collarY)).flat(), source = g.userData.source; let missing = 0, near = 0;
  for (let t = 0; t < I.length; t += 3) { const v = I[t] * 3; if (B[v + 1] < k.collarY - 0.1 || k.arm[I[t]] > 0.3) continue; if (!rim.some((e) => { const q = source[e] * 3; return Math.hypot(B[v] - B[q], B[v + 1] - B[q + 1], B[v + 2] - B[q + 2]) < 0.03; })) continue; near++; if (!shown.has(key(I[t], I[t + 1], I[t + 2]))) missing++; }
  assert.ok(near > 800); assert.equal(missing, 0, `${missing} of ${near} triangles within 30 mm of the collar's edge are missing`);
});
test('a hood lies on the back around the neck, outside of what is worn, and goes along with the shoulders', () => {
  for (const [sex, top, inner] of [['female', 'hoodie'], ['male', 'leather', 'hoodie']]) {
    const { c, bend, raise } = dressed(sex, top, inner), k = bodyCoords(c.host), mesh = c.garments.find((m) => m.name === (inner ? 'inner' : 'top')), { stiff, source } = mesh.geometry.userData, rest = mesh.userData.atRest, part = mesh.geometry.getAttribute('part').array, hood = [...stiff.keys()].filter((i) => stiff[i] === 1 && part[i] === 0), box = [0, 1, 2].map((q) => { const x = hood.map((i) => rest[i * 3 + q]); return [Math.min(...x), Math.max(...x)]; });
    assert.ok(hood.length > 1000); assert.ok(Math.abs(box[0][0] + box[0][1]) < 0.02, 'as wide to both sides'); assert.ok(box[1][1] < k.collarY + 0.09 && box[1][0] > k.collarY - 0.3 && box[1][0] < k.collarY - 0.12, `it reaches from ${((box[1][1] - k.collarY) * 1000).toFixed(0)} to ${((box[1][0] - k.collarY) * 1000).toFixed(0)} mm about the collar`); assert.ok(box[2][0] < k.neckZ - 0.1 && box[2][1] > k.neckZ + 0.04, 'around the neck');
    for (const up of [20, 130]) { raise(up); const M = bend.bones, S = bend.core.moved, N = bend.core.normals(true), B = c.host.body.positions, R = c.rest.positions, A = mesh.geometry.getAttribute('position').array, K = mesh.geometry.getAttribute('skinIndex').array, W = mesh.geometry.getAttribute('skinWeight').array, same = new Map(); for (let v = 0; v < R.length / 3; v++) same.set(`${Math.fround(R[v * 3])},${Math.fround(R[v * 3 + 1])},${Math.fround(R[v * 3 + 2])}`, v * 3);
      let under = 0; for (const i of hood) { const v = same.get(`${B[source[i] * 3]},${B[source[i] * 3 + 1]},${B[source[i] * 3 + 2]}`), x = [0, 1, 2].map((r) => { let s = 0; for (let q = i * 4; q < i * 4 + 4; q++) { const m = K[q] * 12 + r * 4; s += W[q] * (M[m] * A[i * 3] + M[m + 1] * A[i * 3 + 1] + M[m + 2] * A[i * 3 + 2] + M[m + 3]); } return s; }); assert.ok(x.every(Number.isFinite)); if ([0, 1, 2].reduce((s, r) => s + (x[r] - S[v + r]) * N[v + r], 0) < -0.002) under++; }
      assert.ok(under / hood.length < 0.02, `arms at ${up}: ${under} of ${hood.length} points of the hood lie under the skin`); }
  }
});

test('a thick hoodie stays under the thin shirt worn over it', () => {
  const { c } = dressed('male', 'flannel', 'hoodie'), { positions: B, normals: N } = c.host.body, [inner, outer] = ['inner', 'top'].map((n) => c.garments.find((m) => m.name === n));
  const high = (m, i, v) => [0, 1, 2].reduce((s, k) => s + (m.userData.atRest[i * 3 + k] - B[v * 3 + k]) * N[v * 3 + k], 0), over = new Map(); outer.geometry.userData.source.forEach((v, i) => { if (v >= 0) over.set(v, Math.min(over.get(v) ?? Infinity, high(outer, i, v))); });
  const { source, stiff } = inner.geometry.userData; let out = 0, both = 0; for (const i of new Set(inner.geometry.index.array)) { const v = source[i]; if (v < 0 || stiff?.[i] === 1 || !over.has(v)) continue; both++; if (high(inner, i, v) > over.get(v)) out++; }
  assert.ok(both > 100, `${both} points lie under the shirt`); assert.equal(out, 0, `${out} of ${both} points stick out through the shirt`);
});
test('on a body at rest clothes lie as they were made', () => {
  for (const [sex, top, inner] of [['female', 'coat'], ['male', 'leather', 'hoodie']]) {
    const { c, frame, actor, bend } = dressed(sex, top, inner); setPose(c.human, poseOf(frame, { left: {}, right: {} })); actor.root.updateMatrixWorld(true); bend.update({ rounds: 2 });
    for (const m of c.garments.filter((g) => ['top', 'inner'].includes(g.name))) { const X = m.geometry.getAttribute('position').array, far = m.userData.atRest.reduce((d, x, i) => Math.max(d, Math.abs(x - X[i])), 0) * 1000; assert.ok(far < 1.5, `${top}, ${m.name}: moved by ${far.toFixed(1)} mm`); }
  }
});
test('clothes changed later go along with the skin like those worn from the start', () => {
  const start = dressed('male', 'tee'), later = dressed('male', 'tank'), top = () => later.c.garments.find((m) => m.name === 'top').geometry.getAttribute('position').array; start.raise(130); later.raise(130);
  wear(people, later.c, start.c.outfit); const made = top().slice(); later.raise(130); assert.equal(top().length, start.P.array.length);
  const far = (X, Y) => X.reduce((d, x, i) => Math.max(d, Math.abs(x - Y[i])), 0) * 1000; assert.ok(far(top(), made) > 5, 'the bent skin moves the new shirt'); assert.ok(far(top(), start.P.array) < 0.01, `${far(top(), start.P.array).toFixed(2)} mm from the shirt worn from the start`);
});
