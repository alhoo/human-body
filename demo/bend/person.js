// One body made ready for bending: skin, skeleton, lattice of flesh, muscles with their direction, and a file for the solver.
import fs from 'node:fs';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { people } from '../../test/node.mjs';
import { decodePerson, sampleDNA } from '../../src/dna.js';
import { buildRig } from '../../src/rig.js';
import { personLimits } from '../../src/limits.js';
import { fitAnatomy, loadAnatomy } from '../../src/anatomy.js';
import { rigAnatomy } from '../../src/anatomyRig.js';
import { buildLattice } from '../dance/lattice.js';
import { frameOf, matrices, poseOf, setPose, skinned } from './poses.js';

export { people };
const here = new URL('./', import.meta.url), atlases = {}, read = async (f) => { const b = fs.readFileSync(new URL(`../../model/${f}`, import.meta.url)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
export const CELL = +(process.env.CELL ?? 0.014), SOLVE = { steps: +(process.env.STEPS ?? 14), holds: 3, poisson: +(process.env.NU ?? 0.49), dt: +(process.env.DT ?? 0.03), contactRadius: 0.001, contactStiffness: +(process.env.KC ?? 800), tolerance: 5e-3, even: +(process.env.EVEN ?? 2), untangle: 60 };
/** Joints that the reports are split over, with the reach of flesh that belongs to each. */
export const REGIONS = [...['left', 'right'].flatMap((s) => [[`${s}_arm`, 0.15], [`${s}_elbow`, 0.11], [`${s}_hand`, 0.06], [`${s}_leg`, 0.2], [`${s}_knee`, 0.15], [`${s}_foot`, 0.09]]), ['spine_1', 0.2], ['spine_3', 0.2], ['neck', 0.12]];
const LEFT_OUT = new Set([1, 4, 7, 10, 13]); // head, hands and feet keep their shape here

export async function makePerson({ seed = 1, dna = sampleDNA(seed), lattice = true, ...who } = {}) {
  let person = decodePerson(people.model, dna, who); if (!person.shape) person = decodePerson(people.model, dna, { ...who, kind: who.sex === 'male' ? 'man' : 'woman', age: Math.max(18, person.age) }); // seeds of children and robots: an adult instead
  const a = (atlases[person.sex] ??= await loadAnatomy(person.sex, read)), inside = fitAnatomy(people, a, person, { quick: true });
  const S = Float32Array.from(inside.rest.positions), built = buildRig(people.rig, inside.rest.joints), move = rigAnatomy(people.rig, inside, built), frame = frameOf(built, inside.rest.joints, people.rig), limits = personLimits(person), part = Int32Array.from(a.skinRegion, (r) => (LEFT_OUT.has(r) ? 0 : 1));
  const me = { person, a, inside, S, built, move, frame, limits, part, joints: inside.rest.joints };
  if (lattice) { me.L = buildLattice(people, inside, { size: CELL, joint: +(process.env.JOINT ?? 2000), shift: +(process.env.SHIFT ?? 0) }); me.muscles = musclesOf(me); }
  return me;
}

const CROSSING = /^(adductor|biceps|brachialis|brachioradialis|coracobrachialis|deltoid|gluteus|gracilis|gastrocnemius|soleus|tibialis|rectus femoris|sartorius|semi|vastus|triceps|teres|infraspinatus|pectoralis major|latissimus|erector|rectus abdominis|sternocleidomastoid|tensor|flexor|extensor|wrist|palmaris|pronator teres|fibularis|calf deep|toe ext)/;
/** Long muscles: the way their fibres run, and the two ends whose distance says how short they are. */
function musclesOf({ L, a }) {
  const groups = new Map(), n = L.cellTissue.length, mid = (c) => [0, 1, 2].map((d) => { let s = 0; for (let o = 0; o < 8; o++) s += L.rest[L.cellNodes[c * 8 + o] * 3 + d]; return s / 8; });
  for (let c = 0; c < n; c++) { const t = L.cellTissue[c]; if (t < 0 || !CROSSING.test(a.tissues[t].name)) continue; const m = mid(c), key = `${a.tissues[t].name}|${m[0] < 0 ? 'right' : 'left'}`; if (!groups.has(key)) groups.set(key, []); groups.get(key).push([c, m]); }
  const list = [], ofCell = new Int32Array(n).fill(-1), axis = new Float32Array(n * 3);
  for (const [name, cells] of groups) {
    if (cells.length < 8) continue; const c0 = [0, 1, 2].map((d) => cells.reduce((s, [, m]) => s + m[d], 0) / cells.length), K = [0, 1, 2].map((i) => [0, 1, 2].map((j) => cells.reduce((s, [, m]) => s + (m[i] - c0[i]) * (m[j] - c0[j]), 0) / cells.length));
    let u = [0.3, 1, 0.2]; for (let i = 0; i < 60; i++) { u = K.map((r) => r[0] * u[0] + r[1] * u[1] + r[2] * u[2]); const l = Math.hypot(...u); u = u.map((x) => x / l); } const long = K[0][0] + K[1][1] + K[2][2], first = u.reduce((s, x, i) => s + x * (K[i][0] * u[0] + K[i][1] * u[1] + K[i][2] * u[2]), 0); if (first < 0.6 * long) continue; // a sheet, not a bundle
    const along = cells.map(([c, m]) => [m.reduce((s, x, d) => s + (x - c0[d]) * u[d], 0), c]).sort((p, q) => p[0] - q[0]), k = Math.max(2, Math.round(cells.length * 0.1)), id = list.length; for (const [c] of cells) { ofCell[c] = id; axis.set(u, c * 3); }
    list.push({ name, ends: [along.slice(0, k).map((x) => x[1]), along.slice(-k).map((x) => x[1])] });
  }
  return { list, ofCell, axis };
}
/** Length of every muscle over its length at rest, where the bones are now. Working muscle follows the shortening closely; a stretched one gives half by itself. */
function lengths({ L, muscles }, M) {
  const at = (cells, moved) => { const s = [0, 0, 0]; let n = 0; for (const c of cells) for (let o = 0; o < 8; o++) { const v = L.cellNodes[c * 8 + o], x = L.rest[v * 3], y = L.rest[v * 3 + 1], z = L.rest[v * 3 + 2]; n++; if (!moved) { s[0] += x; s[1] += y; s[2] += z; continue; } for (let k = v * L.per; k < (v + 1) * L.per; k++) { const w = L.nodeWeight[k]; if (!w) continue; const q = L.nodeBone[k] * 12; for (let r = 0; r < 3; r++) s[r] += w * (M[q + r * 4] * x + M[q + r * 4 + 1] * y + M[q + r * 4 + 2] * z + M[q + r * 4 + 3]); } } return s.map((x) => x / n); };
  return muscles.list.map((m) => { m.rest ??= Math.hypot(...at(m.ends[0]).map((x, d) => x - at(m.ends[1])[d])); const p = at(m.ends[0], true), q = at(m.ends[1], true), l = Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]) / m.rest; return Math.min(1.35, Math.max(0.6, 1 + (l < 1 ? 0.8 : 0.5) * (l - 1))); });
}
/** Bone matrices for the solver: those of the anatomy, then those of the skin. */
function allBones(me, out) {
  const { move, built, L } = me, put = (e, o) => { for (let r = 0; r < 3; r++) for (let k = 0; k < 4; k++) out[o + r * 4 + k] = e[k * 4 + r]; };
  move.solve(); move.bones.forEach((b, i) => put(b.matrixWorld.elements, i * 12)); matrices(people.rig, built, out.subarray(L.bones * 12)); return out;
}

export function openScene(path) {
  const f = fs.openSync(path, 'w'), write = (name, data) => { const d = typeof data === 'number' ? Float32Array.of(data) : data, h = Buffer.alloc(36); h.write(name, 0, 23); h.writeInt32LE(d instanceof Float32Array ? 0 : 1, 24); h.writeBigInt64LE(BigInt(d.length), 28); fs.writeSync(f, h); fs.writeSync(f, new Uint8Array(d.buffer, d.byteOffset, d.byteLength)); };
  return { write, close: () => fs.closeSync(f) };
}
const program = fileURLToPath(new URL('bend', here)), facesOf = () => Int32Array.from(people.faces);
const run = (args, env = {}) => { const r = spawnSync(program, args, { encoding: 'utf8', maxBuffer: 1 << 28, env: { ...process.env, ...env }, stdio: ['ignore', 'pipe', 'inherit'] }); if (r.status) throw new Error(`bend ${args[0]} stopped: ${r.status ?? r.signal}`); return r.stdout.trim().split('\n').filter(Boolean).map((x) => JSON.parse(x)); };

/** Skin of a person in many poses, by balance of forces. Returns { skins: Float32Array (poses x vertices x 3), bones: skin matrices of each pose, notes }. */
export function solvePoses(me, poses, { scratch = fileURLToPath(new URL('out/', here)), tag = process.pid, contact = true, muscles = true, ...set } = {}) {
  const { L, S } = me, o = { ...SOLVE, ...set }, nb = L.bones + people.rig.names.length, m = me.muscles.list.length, keys = new Float32Array(poses.length * o.steps * nb * 12), len = new Float32Array(poses.length * o.steps * m).fill(1), bones = [];
  poses.forEach((p, i) => { const q = poseOf(me.frame, p); for (let s = 0; s < o.steps; s++) { setPose(me.built, q, 1 - (1 - (s + 1) / o.steps) ** 1.6); const M = allBones(me, keys.subarray((i * o.steps + s) * nb * 12, (i * o.steps + s + 1) * nb * 12)); if (muscles) len.set(lengths(me, M), (i * o.steps + s) * m); } bones.push(keys.slice(((i + 1) * o.steps * nb - people.rig.names.length) * 12, (i + 1) * o.steps * nb * 12)); });
  const plain = new Float32Array(poses.length * S.length); bones.forEach((M, i) => skinned(people.rig, S, M, plain.subarray(i * S.length, (i + 1) * S.length)));
  const scene = `${scratch}scene-${tag}.bin`, out = `${scratch}skin-${tag}.bin`, { write, close } = openScene(scene), at = L.locate(S), T = L.tets.length / 4, tm = new Int32Array(T), fibre = new Float32Array(T * 3); for (let t = 0; t < T; t++) { const c = Math.floor(t / 5); tm[t] = me.muscles.ofCell[c]; fibre.set(me.muscles.axis.subarray(c * 3, c * 3 + 3), t * 3); }
  const tie = L.hold.map((x) => x * (CELL / 0.018) ** 3); // springs per cube of bone: the cubes are smaller here
  for (const [k, v] of Object.entries({ bones: nb, nodePer: L.per, muscles: m, ...o, contactStiffness: contact ? o.contactStiffness : 0, nodeRest: L.rest, nodeMass: L.mass, nodePin: L.pinned, nodeHold: tie, nodeBone: L.nodeBone, nodeWeight: L.nodeWeight, tets: L.tets, tetE: L.tetE, tetVol: L.tetVol, tetMuscle: tm, tetFibre: fibre, keys, muscleLength: len, plain, regions: REGIONS.length, regionAt: Float32Array.from(REGIONS.flatMap(([j]) => me.joints[people.rig.joints.indexOf(j)])), regionReach: Float32Array.from(REGIONS, (r) => r[1] * 1.15), skinRest: S, skinFaces: facesOf(), skinPart: me.part, skinCell: at.cell, skinShare: at.share })) write(k, v);
  close(); const notes = run(['solve', scene, out]), b = fs.readFileSync(out), skins = new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)); fs.rmSync(scene); fs.rmSync(out);
  return { skins, plain, bones, notes };
}
/** Volume and overlap of posed skins. */
export function checkSkins(me, skins, { scratch = fileURLToPath(new URL('out/', here)), tag = process.pid } = {}) {
  const { S } = me, n = S.length / 3, share = new Float32Array(n * REGIONS.length), J = REGIONS.map(([j]) => me.joints[people.rig.joints.indexOf(j)]);
  for (let v = 0; v < n; v++) { let best = 0, d = 9; J.forEach((q, k) => { const e = Math.hypot(S[v * 3] - q[0], S[v * 3 + 1] - q[1], S[v * 3 + 2] - q[2]) / REGIONS[k][1]; if (e < d) { d = e; best = k; } }); share[v * REGIONS.length + best] = 1; }
  const path = `${scratch}check-${tag}.bin`, { write, close } = openScene(path); for (const [k, v] of Object.entries({ skinRest: S, skinFaces: facesOf(), skinPart: me.part, regions: REGIONS.length, regionShare: share, poses: skins })) write(k, v); close();
  const out = run(['check', path]); fs.rmSync(path); return out;
}
/** Litres of flesh that belong to each joint. */
export function regionLitres(me) {
  if (me.litres) return me.litres; const { L } = me, out = REGIONS.map(() => 0); REGIONS.forEach(([j, r], k) => { const q = me.joints[people.rig.joints.indexOf(j)]; for (let t = 0; t < L.tetVol.length; t++) { const v = L.tets[t * 4]; if (Math.hypot(L.rest[v * 3] - q[0], L.rest[v * 3 + 1] - q[1], L.rest[v * 3 + 2] - q[2]) < r) out[k] += L.tetVol[t] * 1000; } }); return (me.litres = out);
}
