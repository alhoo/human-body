// node --test correctives.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { people } from './node.mjs';
import { createCorrective, loadCorrectives } from '../src/correctives.js';
import { makePerson } from '../demo/bend/person.js';
import { easyTwist, matrices, poseOf, setPose, skinned } from '../demo/bend/poses.js';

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
const raise = (up, plane = 10) => both({ arm: { up, plane, twist: easyTwist(up, plane) } }), F = people.faces, near = (r) => { const c = me.joints[people.rig.joints.indexOf('left_arm')]; return all.filter((v) => Math.hypot(me.S[v * 3] - c[0], me.S[v * 3 + 1] - c[1], me.S[v * 3 + 2] - c[2]) < r); };
/** Normals of the triangles as they lie, one after the other. */
const facing = (X) => { const N = new Float32Array(F.length); for (let f = 0; f < F.length; f += 3) { const [a, b, c] = [F[f] * 3, F[f + 1] * 3, F[f + 2] * 3], p = [0, 1, 2].map((k) => X[b + k] - X[a + k]), q = [0, 1, 2].map((k) => X[c + k] - X[a + k]), n = [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]]; N.set(n, f); } return N; };
test('skinned normals are those of the bent skin, also in an armpit that opens', () => {
  const { skinIndex: K, skinWeight: W } = people.rig;
  for (const up of [90, 130, 155, 172]) {
    const M = posed(raise(up)); fix.update(M, { rounds: 4 }); const N = fix.normals().slice(), T = facing(fix.moved), S = new Float32Array(me.S.length); F.forEach((v, i) => { const f = i - (i % 3); for (let k = 0; k < 3; k++) S[v * 3 + k] += T[f + k]; });
    let least = 1; for (const v of near(0.2)) { const n = [0, 0, 0]; for (let k = v * 4; k < v * 4 + 4; k++) for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) n[r] += W[k] * M[K[k] * 12 + r * 4 + c] * N[v * 3 + c]; least = Math.min(least, (n[0] * S[v * 3] + n[1] * S[v * 3 + 1] + n[2] * S[v * 3 + 2]) / Math.hypot(...n) / Math.hypot(S[v * 3], S[v * 3 + 1], S[v * 3 + 2])); }
    assert.ok(least > 0.99, `arms at ${up}: ${least}`);
  }
});
test('a raised arm runs smoothly into the body and keeps its flesh', () => {
  const litres = (X) => { let s = 0; for (let f = 0; f < F.length; f += 3) { const [a, b, c] = [F[f] * 3, F[f + 1] * 3, F[f + 2] * 3]; s += X[a] * (X[b + 1] * X[c + 2] - X[b + 2] * X[c + 1]) + X[a + 1] * (X[b + 2] * X[c] - X[b] * X[c + 2]) + X[a + 2] * (X[b] * X[c + 1] - X[b + 1] * X[c]); } return (s * 1000) / 6; }, by = new Set(near(0.17));
  for (const [up, plane, creased] of [[130, 10, 4], [155, 10, 4], [172, 10, 25], [140, 85, 30]]) { // straight up, the shoulder is pressed to the neck; in front, the arm creases the skin beside the chest
    fix.update(posed(raise(up, plane)), { rounds: 16 }); const T = facing(fix.moved), other = new Map(); let sharp = 0;
    for (let f = 0; f < F.length; f += 3) { if (!by.has(F[f]) || !by.has(F[f + 1]) || !by.has(F[f + 2])) continue; for (let k = 0; k < 3; k++) { const a = F[f + k], b = F[f + ((k + 1) % 3)], e = a < b ? a * 1e5 + b : b * 1e5 + a, g = other.get(e); if (g === undefined) other.set(e, f); else if ((T[f] * T[g] + T[f + 1] * T[g + 1] + T[f + 2] * T[g + 2]) / Math.hypot(T[f], T[f + 1], T[f + 2]) / Math.hypot(T[g], T[g + 1], T[g + 2]) < 0.5) sharp++; } }
    assert.ok(sharp <= creased, `arms at ${up}, ${plane}: ${sharp} edges folded by more than 60 degrees`); assert.ok(Math.abs(litres(fix.moved) - litres(me.S)) < 0.05, `arms at ${up}, ${plane}: ${litres(fix.moved) - litres(me.S)} l`);
  }
});
test('the deltoid stays on top of a raised shoulder, on both sides alike', () => {
  const flesh = (X, M, side) => { // mean distance of the skin from the arm bone, on the side of the deltoid, over the first half of the bone
    const o = side ? -1 : 1, name = side ? 'right' : 'left', a = me.joints[people.rig.joints.indexOf(`${name}_arm`)], e = me.joints[people.rig.joints.indexOf(`${name}_elbow`)], b = people.rig.names.indexOf(`Bip01_${side ? 'R' : 'L'}_UpperArm`) * 12, go = (p) => (M ? [0, 4, 8].map((r) => M[b + r] * p[0] + M[b + r + 1] * p[1] + M[b + r + 2] * p[2] + M[b + r + 3]) : p);
    const A = go(a), E = go(e), long = Math.hypot(...E.map((x, k) => x - A[k])), u = E.map((x, k) => (x - A[k]) / long); let sum = 0, n = 0;
    for (const v of all) { // the same points in every pose: those outside of the arm at rest
      const r = [0, 1, 2].map((k) => me.S[v * 3 + k] - a[k]), l = Math.hypot(...e.map((x, k) => x - a[k])), t = r.reduce((s, x, k) => s + (x * (e[k] - a[k])) / l, 0); if (t < 0.1 * l || t > 0.45 * l) continue;
      const w = r.map((x, k) => x - (t * (e[k] - a[k])) / l); if (o * w[0] < 0.6 * Math.hypot(...w)) continue; const p = [0, 1, 2].map((k) => X[v * 3 + k] - A[k]), s = p.reduce((q, x, k) => q + x * u[k], 0); sum += Math.hypot(...p.map((x, k) => x - s * u[k])); n++;
    }
    return (sum / n) * 1000;
  };
  const rest = [0, 1].map((side) => flesh(me.S, null, side));
  for (const up of [95, 115, 135]) { const M = posed(raise(up)); fix.update(M, { rounds: 16 }); const now = [0, 1].map((side) => flesh(fix.moved, M, side)); now.forEach((x, side) => assert.ok(x > 0.95 * rest[side], `arms at ${up}: ${x} mm of flesh, ${rest[side]} at rest`)); assert.ok(Math.abs(now[0] - now[1]) < 2.5, `arms at ${up}: ${now[0]} and ${now[1]} mm`); }
});
test('live goes on from the picture before, and stays with the answer found from scratch', () => {
  const how = (t) => both({ arm: { up: 40 - 32 * t, plane: 20 }, elbow: { flex: 30 + 95 * t }, hip: { flex: 85 * t }, knee: { flex: 110 * t } }), live = createCorrective(people, learned, me.person, me.S, me.joints), fresh = createCorrective(people, learned, me.person, me.S, me.joints);
  const far = () => { const d = all.map((v) => Math.hypot(...[0, 1, 2].map((k) => live.moved[v * 3 + k] - fresh.moved[v * 3 + k])) * 1000).sort((x, y) => x - y); return d[Math.floor(d.length * 0.99)]; };
  for (let i = 0; i <= 60; i++) { live.update(posed(how(i / 60)), { live: true }); assert.ok(i < 2 || live.report.rounds === 1, `${live.report.rounds} rounds in picture ${i}`); }
  const M = posed(how(1)); fresh.update(M); const hold = (n) => { for (let i = 0; i < n; i++) live.update(M, { live: true }); return live.moved.slice(); };
  const soon = hold(60), d = far(), late = hold(60); assert.ok(d < 4, `${d} mm from scratch at the 99th percentile`); fresh.update(M, { rounds: 2 }); assert.ok(live.report.deepest < Math.min(5, fresh.report.deepest), `${live.report.deepest} mm of overlap, ${fresh.report.deepest} in 2 rounds from scratch`);
  assert.ok(most(soon, late, all) < 0.005, `crept on by ${most(soon, late, all) * 1000} mm while nothing moved`);
  const A = posed(how(0)); live.update(A, { live: true }); const jumped = live.moved.slice(); fresh.update(A, { rounds: 2 }); assert.ok(most(jumped, fresh.moved, all) < 1e-6, 'a jump starts afresh');
});
test('same numbers as the fitting program', { skip: !fs.existsSync(new URL('bend/out/learn/expect.json', import.meta.url)) }, async () => {
  const want = JSON.parse(fs.readFileSync(new URL('bend/out/learn/expect.json', import.meta.url))), j = JSON.parse(fs.readFileSync(new URL(`bend/out/learn/${want.person}.json`, import.meta.url))), raw = fs.readFileSync(new URL(`bend/out/learn/${want.person}.bin`, import.meta.url)), nv = people.rig.vertices, nb = people.rig.names.length, S = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + nv * 12));
  const c = createCorrective(people, learned, j.person, S, j.joints); want.poses.forEach((p, i) => { const at = raw.byteOffset + nv * 12 + p * nb * 48, M = new Float32Array(raw.buffer.slice(at, at + nb * 48)); c.update(M, { rounds: 0 }); let far = 0; [...c.used].forEach((v, u) => { far = Math.max(far, Math.hypot(...[0, 1, 2].map((d) => c.moved[v * 3 + d] - want.points[i][u][d]))); }); assert.ok(far < 2e-4, `pose ${p}: ${far * 1000} mm apart`); });
});
test('cheap enough for every picture', () => { const M = posed(both({ elbow: { flex: 90 } })); const time = (rounds) => { for (let i = 0; i < 10; i++) fix.update(M, { rounds }); const t = performance.now(); for (let i = 0; i < 20; i++) fix.update(M, { rounds }); return (performance.now() - t) / 20; }, bare = time(0), full = time(12); console.log(`${bare.toFixed(1)} ms a pose, ${full.toFixed(1)} ms with contact and volume (${fix.report.rounds} rounds)`); assert.ok(bare < 20); });
