// Is a point that the gate calls "inside" really inside? Counts how often the skin goes round it by solid angles, which needs no rays.   node verify.mjs 100 'hip 90' ...
import fs from 'node:fs';
import { checkSkins, makePerson, people } from './person.js';
import { matrices, poseOf, setPose, sweeps } from './poses.js';
import { whoIs } from './train.mjs';
import { createCorrective, loadCorrectives } from '../../src/correctives.js';
const learned = await loadCorrectives(async (f) => { const b = fs.readFileSync(new URL(`../model/${f}`, import.meta.url)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); }), [who, ...names] = process.argv.slice(2), me = await makePerson(whoIs(+who)), fix = createCorrective(people, learned, me.person, me.S, me.joints), F = people.faces;
for (const s of sweeps(me.limits).filter((x) => names.includes(x.name))) {
  setPose(me.built, poseOf(me.frame, s.pose)); fix.update(matrices(people.rig, me.built)); const X = fix.moved.slice(), c = checkSkins(me, X, { tag: `v${who}` })[0], v = c.at, n = [0, 0, 0]; for (let f = 0; f < F.length; f += 3) if (F[f] === v || F[f + 1] === v || F[f + 2] === v) { const p = (i) => [0, 1, 2].map((d) => X[F[f + i] * 3 + d]), [a, b, d] = [p(0), p(1), p(2)], u = b.map((x, i) => x - a[i]), w = d.map((x, i) => x - a[i]); n[0] += u[1] * w[2] - u[2] * w[1]; n[1] += u[2] * w[0] - u[0] * w[2]; n[2] += u[0] * w[1] - u[1] * w[0]; }
  const l = Math.hypot(...n), P = [0, 1, 2].map((d) => X[v * 3 + d] + (n[d] / l) * 1e-4); let sum = 0; for (let f = 0; f < F.length; f += 3) { const [a, b, d] = [0, 1, 2].map((i) => [0, 1, 2].map((k) => X[F[f + i] * 3 + k] - P[k])), la = Math.hypot(...a), lb = Math.hypot(...b), ld = Math.hypot(...d), dot = (p, q) => p[0] * q[0] + p[1] * q[1] + p[2] * q[2], det = a[0] * (b[1] * d[2] - b[2] * d[1]) + a[1] * (b[2] * d[0] - b[0] * d[2]) + a[2] * (b[0] * d[1] - b[1] * d[0]); sum += 2 * Math.atan2(det, la * lb * ld + dot(a, b) * ld + dot(b, d) * la + dot(d, a) * lb); }
  console.log(who, s.name, `gate: ${c.deepest} mm deep, ${c.over2mm} points; the skin goes round that point ${(sum / 4 / Math.PI).toFixed(3)} times`);
}
