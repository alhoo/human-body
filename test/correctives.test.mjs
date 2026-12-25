// node --test correctives.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { people } from './node.mjs';
import { createCorrective, loadCorrectives } from '../src/correctives.js';
import { makePerson } from '../demo/bend/person.js';
import { matrices, poseOf, setPose, skinned } from '../demo/bend/poses.js';

const read = async (f) => { const b = fs.readFileSync(new URL(`../model/${f}`, import.meta.url)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const learned = await loadCorrectives(read), me = await makePerson({ seed: 55, sex: 'female', age: 34, bmi: 24, lattice: false }), fix = createCorrective(people, learned, me.person, me.S, me.joints);
const posed = (p) => { setPose(me.built, poseOf(me.frame, p)); return matrices(people.rig, me.built); }, most = (A, B, list) => list.reduce((m, v) => Math.max(m, Math.hypot(A[v * 3] - B[v * 3], A[v * 3 + 1] - B[v * 3 + 1], A[v * 3 + 2] - B[v * 3 + 2])), 0), all = [...fix.used];
const both = (o) => ({ left: o, right: o });

test('a body at rest is left as it is', () => { fix.update(posed({}), { rounds: 0 }); assert.ok(most(fix.moved, me.S, all) < 1e-3, `${most(fix.moved, me.S, all)}`); });
test('plain skinning of the shifted body gives the corrected one', () => {
  for (const p of [both({ elbow: { flex: 120 }, knee: { flex: 110 }, hip: { flex: 90 } }), both({ arm: { up: 120, plane: 40 } })]) { const M = posed(p); fix.update(M); const P = skinned(people.rig, fix.before, M); assert.ok(most(P, fix.moved, all) < 0.002, `${most(P, fix.moved, all)}`); }
});
test('left and right are mirror images of each other', () => {
  const run = (p) => { fix.update(posed(p), { rounds: 0 }); return fix.moved.slice(); }, bend = { arm: { up: 90, plane: 30, twist: 10 }, elbow: { flex: 100 }, hip: { flex: 70, abd: 15 }, knee: { flex: 80 } }, A = run({ left: bend }), B = run({ right: bend }), cell = new Map(), k = (x, y, z) => `${Math.round(x / 0.004)},${Math.round(y / 0.004)},${Math.round(z / 0.004)}`; for (const v of all) cell.set(k(me.S[v * 3], me.S[v * 3 + 1], me.S[v * 3 + 2]), v);
  let n = 0, sum = 0; for (const v of all) { const w = cell.get(k(-me.S[v * 3], me.S[v * 3 + 1], me.S[v * 3 + 2])); if (w === undefined || Math.hypot(me.S[v * 3] + me.S[w * 3], me.S[v * 3 + 1] - me.S[w * 3 + 1], me.S[v * 3 + 2] - me.S[w * 3 + 2]) > 0.0008) continue; n++; sum += Math.hypot(A[v * 3] + B[w * 3], A[v * 3 + 1] - B[w * 3 + 1], A[v * 3 + 2] - B[w * 3 + 2]); }
  assert.ok(n > 150 && sum / n < 0.002, `${n} points, ${(sum / n) * 1000} mm`);
});
test('same numbers as the fitting program', { skip: !fs.existsSync(new URL('bend/out/learn/expect.json', import.meta.url)) }, async () => {
  const want = JSON.parse(fs.readFileSync(new URL('bend/out/learn/expect.json', import.meta.url))), j = JSON.parse(fs.readFileSync(new URL(`bend/out/learn/${want.person}.json`, import.meta.url))), raw = fs.readFileSync(new URL(`bend/out/learn/${want.person}.bin`, import.meta.url)), nv = people.rig.vertices, nb = people.rig.names.length, S = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + nv * 12));
  const c = createCorrective(people, learned, j.person, S, j.joints); want.poses.forEach((p, i) => { const at = raw.byteOffset + nv * 12 + p * nb * 48, M = new Float32Array(raw.buffer.slice(at, at + nb * 48)); c.update(M, { rounds: 0 }); let far = 0; [...c.used].forEach((v, u) => { far = Math.max(far, Math.hypot(...[0, 1, 2].map((d) => c.moved[v * 3 + d] - want.points[i][u][d]))); }); assert.ok(far < 2e-4, `pose ${p}: ${far * 1000} mm apart`); });
});
test('cheap enough for every picture', () => { const M = posed(both({ elbow: { flex: 90 } })); const time = (rounds) => { for (let i = 0; i < 10; i++) fix.update(M, { rounds }); const t = performance.now(); for (let i = 0; i < 20; i++) fix.update(M, { rounds }); return (performance.now() - t) / 20; }, bare = time(0), full = time(12); console.log(`${bare.toFixed(1)} ms a pose, ${full.toFixed(1)} ms with contact and volume (${fix.report.rounds} rounds)`); assert.ok(bare < 20); });
