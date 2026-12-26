// The gate of phase 4: volume and overlap of skins bent by the learned correctives, every joint through its range.
//   node gate.mjs 100 101 ...      people the correctives were not learned from. SOLVE=1: also how far from the solver (slow). DETAIL=1: every pose
import fs from 'node:fs';
import { checkSkins, makePerson, people, regionLitres, solvePoses } from './person.js';
import { matrices, poseOf, setPose, skinned, sweeps } from './poses.js';
import { whoIs } from './train.mjs';
import { createCorrective, loadCorrectives } from '../../src/correctives.js';
const learned = await loadCorrectives(async (f) => { const b = fs.readFileSync(new URL(`../model/${f}`, import.meta.url)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); }), of = { elbow: 1, palm: 1, arm: 0, knee: 4, hip: 3, leg: 3, legs: 3, back: 12, squat: 3 };
for (const who of process.argv.slice(2).map(Number)) {
  const t0 = performance.now(), me = await makePerson(whoIs(who)), list = sweeps(me.limits).filter((s) => !process.env.ONLY || new RegExp(process.env.ONLY).test(s.name)), n = me.S.length, A = new Float32Array(n * (list.length + 1)), B = A.slice(), fix = createCorrective(people, learned, me.person, me.S, me.joints); A.set(me.S); B.set(me.S);
  list.forEach((s, i) => { setPose(me.built, poseOf(me.frame, s.pose)); const M = matrices(people.rig, me.built); skinned(people.rig, me.S, M, A.subarray((i + 1) * n, (i + 2) * n)); fix.update(M, { rounds: +(process.env.ROUNDS ?? 40) }); B.set(fix.moved, (i + 1) * n); (me.log ??= []).push({ ...fix.report }); });
  const a = checkSkins(me, A, { tag: `a${who}` }), b = checkSkins(me, B, { tag: `b${who}` }), litres = regionLitres(me); let solved = null; if (process.env.SOLVE) solved = solvePoses(me, list.map((s) => s.pose), { tag: `g${who}` }).skins;
  const rows = list.map((s, i) => {
    const k = of[s.name.split(' ')[0]], v = k < 6 && !/arm across/.test(s.name) ? litres[k] + litres[k + 6] : litres[k], r = (x) => ({ volume: ((x[i + 1].litres - x[0].litres) / v) * 100, deep: x[i + 1].deepest, points: x[i + 1].over2mm, at: x[i + 1].at }); let far = null;
    if (solved) { const q = [], w = []; for (const u of fix.used) { const d = (X, o) => Math.hypot(X[o + u * 3] - solved[i * n + u * 3], X[o + u * 3 + 1] - solved[i * n + u * 3 + 1], X[o + u * 3 + 2] - solved[i * n + u * 3 + 2]) * 1000; q.push(d(A, (i + 1) * n)); w.push(d(B, (i + 1) * n)); } const p = (x) => Math.sqrt(x.reduce((c, e) => c + e * e, 0) / x.length); far = [p(q), p(w)]; }
    return { name: s.name, joint: s.joint, plain: r(a), learned: r(b), far };
  });
  fs.writeFileSync(new URL(`out/gate-${who}.json`, import.meta.url), JSON.stringify({ who, person: { sex: me.person.sex, age: me.person.age, bmi: me.person.bmi }, rest: b[0], rows })); const worst = (f) => rows.reduce((m, r) => (Math.abs(f(r)) > Math.abs(f(m)) ? r : m)), show = (r, k) => `${r[k].volume.toFixed(1)} % ${r[k].deep.toFixed(1)} mm (${r[k].points})`;
  console.log(who, me.person.sex, me.person.age.toFixed(0), 'y, BMI', me.person.bmi.toFixed(1), `| at rest ${b[0].deepest} mm | worst volume ${worst((r) => r.plain.volume).plain.volume.toFixed(1)} -> ${worst((r) => r.learned.volume).learned.volume.toFixed(1)} % (${worst((r) => r.learned.volume).name}) | deepest ${worst((r) => r.plain.deep).plain.deep} -> ${worst((r) => r.learned.deep).learned.deep} mm (${worst((r) => r.learned.deep).name}) | poses in the gate ${rows.filter((r) => Math.abs(r.plain.volume) <= 3 && r.plain.deep <= 2).length} -> ${rows.filter((r) => Math.abs(r.learned.volume) <= 3 && r.learned.deep <= 2).length} of ${rows.length}`, `${((performance.now() - t0) / 1000).toFixed(0)} s`);
  const free = new Map([...fix.used].map((v, u) => [v, learned.a.free[u]])), spot = (v) => `at ${[0, 1, 2].map((d) => me.S[v * 3 + d].toFixed(3)).join(' ')} free ${free.get(v)?.toFixed(2)}`;
  if (process.env.DETAIL) for (const r of rows) console.log(' ', r.name.padEnd(18), show(r, 'plain').padEnd(26), '->', show(r, 'learned').padEnd(26), r.learned.deep > 2 ? `${spot(r.learned.at)} ${JSON.stringify(me.log[rows.indexOf(r)])}` : '', r.far ? `${JSON.stringify(me.log[rows.indexOf(r)])} from the solver ${r.far[0].toFixed(1)} -> ${r.far[1].toFixed(1)} mm` : '');
}
