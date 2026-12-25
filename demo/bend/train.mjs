// Examples to learn from: how the flesh of many different people sits in many poses. node train.mjs first last [step]
//   out/learn/<n>.json, .bin: person, turns of the bones, and what the solver adds to plain skinning (int16, 0.02 mm)
import fs from 'node:fs';
import { makePerson, people, solvePoses } from './person.js';
import { matrices, poseOf, setPose, skinned, spreadPose, sweeps } from './poses.js';

const [first, last, step = 1] = process.argv.slice(2).map(Number), POSES = 24, frac = (x) => x - Math.floor(x), UNIT = 2e-5;
/** People 0-39 to learn from, evenly over sex, build and age; from 100 on, for tests: as drawn from the population. */
export const whoIs = (n) => (n < 100 ? { seed: 5000 + n, sex: n % 2 ? 'male' : 'female', age: 19 + 64 * frac(n * 0.6180339 + 0.21), bmi: 17 + 27 * frac(n * 0.7548777 + 0.37) ** 1.25 } : { seed: 7000 + n, sex: n % 2 ? 'male' : 'female' });

/** Whether arms and shins keep out of the rest of the body (bones do: flesh may press on flesh). */
export function isClear(me, q) {
  const { S, built } = me, { rig, faces } = people; setPose(built, q); const P = skinned(rig, S, matrices(rig, built)), n = P.length / 3;
  me.partOf ??= Int8Array.from({ length: n }, (_, v) => { let k = v * 4; for (let i = 1; i < 4; i++) if (rig.skinWeight[v * 4 + i] > rig.skinWeight[k]) k = v * 4 + i; const b = rig.names[rig.skinIndex[k]], s = /left|_L_/.test(b) ? 0 : 1; return /hand|Hand|elbow|Forearm/.test(b) ? 1 + s : /arm|UpperArm/.test(b) ? 3 + s : /knee|Calf|foot|toe|Foot|Toe/.test(b) ? 5 + s : /leg|Thigh/.test(b) ? 7 + s : 0; });
  const N = new Float32Array(n * 3); for (let f = 0; f < faces.length; f += 3) { const [a, b, c] = [faces[f] * 3, faces[f + 1] * 3, faces[f + 2] * 3], u = [0, 1, 2].map((d) => P[b + d] - P[a + d]), v = [0, 1, 2].map((d) => P[c + d] - P[a + d]), m = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]; for (const x of [a, b, c]) for (let d = 0; d < 3; d++) N[x + d] += m[d]; }
  const at = (b) => built.byName[`Bip01_${b}`].matrixWorld.elements.slice(12, 15), mix = (a, b, t) => a.map((x, i) => x + (b[i] - x) * t), points = [];
  ['L', 'R'].forEach((s, i) => { const sh = at(`${s}_UpperArm`), el = at(`${s}_Forearm`), ha = at(`${s}_Hand`), tip = mix(el, ha, 1.45), kn = at(`${s}_Calf`), an = at(`${s}_Foot`), hi = at(`${s}_Thigh`); for (const t of [0.6, 0.8, 1]) points.push([mix(sh, el, t), 0.03, [1 + i, 3 + i]]); for (const t of [0.25, 0.5, 0.75, 1]) points.push([mix(el, ha, t), 0.024, [1 + i, 3 + i]]); for (const t of [0.5, 1]) points.push([mix(ha, tip, t), 0.02, [1 + i, 3 + i]]); for (const t of [0.3, 0.6, 1]) points.push([mix(kn, an, t), 0.03, [5 + i, 7 + i]]); points.push([kn, 0.045, [5 + i, 7 + i]], [mix(hi, kn, 0.6), 0.045, [5 + i, 7 + i, 0]]); });
  return points.every(([p, room, own]) => { let best = 9, at_ = -1; for (let v = 0; v < n; v++) { if (own.includes(me.partOf[v])) continue; const d = (P[v * 3] - p[0]) ** 2 + (P[v * 3 + 1] - p[1]) ** 2 + (P[v * 3 + 2] - p[2]) ** 2; if (d < best) { best = d; at_ = v * 3; } } const side = (p[0] - P[at_]) * N[at_] + (p[1] - P[at_ + 1]) * N[at_ + 1] + (p[2] - P[at_ + 2]) * N[at_ + 2]; return side > 0 && Math.sqrt(best) > room; });
}

if (process.argv[1]?.endsWith("train.mjs") && Number.isFinite(first)) for (let n = first; n < last; n += step) {
  const file = new URL(`out/learn/${n}`, import.meta.url).pathname; if (fs.existsSync(`${file}.json`)) continue; const t0 = performance.now(), me = await makePerson(whoIs(n)), single = sweeps(me.limits), poses = []; let tries = 0;
  for (let i = 0; i < 4; i++) poses.push(single[(n * 4 + i) % single.length].pose);
  let state = ((n + 1) * 2654435761) >>> 0; const random = () => { state = (state + 0x6d2b79f5) >>> 0; let t = Math.imul(state ^ (state >>> 15), state | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  for (; poses.length < POSES; tries++) { const p = spreadPose(random, me.limits); if (tries > 400 || isClear(me, poseOf(me.frame, p))) poses.push(p); }
  const { skins, plain, bones, notes } = solvePoses(me, poses, { tag: `t${n}` }), use = []; me.part.forEach((x, v) => { if (x) use.push(v); });
  const E = new Int16Array(poses.length * use.length * 3); for (let p = 0, o = 0; p < poses.length; p++) for (const v of use) for (let d = 0; d < 3; d++) E[o++] = Math.max(-32767, Math.min(32767, Math.round((skins[(p * me.S.length) + v * 3 + d] - plain[p * me.S.length + v * 3 + d]) / UNIT)));
  const B = Float32Array.from(bones.flatMap((b) => [...b])), buf = Buffer.concat([Buffer.from(me.S.buffer), Buffer.from(B.buffer), Buffer.from(E.buffer)]); fs.writeFileSync(`${file}.bin`, buf);
  const { shape, ...person } = me.person; fs.writeFileSync(`${file}.json`, JSON.stringify({ n, person, shape: [...shape], frame: Object.fromEntries(['left', 'right'].map((s) => [s, { arm: me.frame[s].arm.toArray(), fore: me.frame[s].fore.toArray() }])), joints: me.joints, poses, turns: poses.map((p) => Object.fromEntries(Object.entries(poseOf(me.frame, p)).map(([k, q]) => [k, q.toArray().map((x) => +x.toFixed(6))]))), used: use.length, notes }));
  console.log(n, me.person.sex, me.person.age.toFixed(0), me.person.bmi.toFixed(1), 'tries', tries, `${((performance.now() - t0) / 1000).toFixed(0)} s, worst movement left`, Math.max(...notes.map((x) => x.moved)), 'mm, rounds', Math.max(...notes.map((x) => x.rounds)));
}
