// Bakes the dance: body, tissue lattice, dress and motion go into out/scene.bin, the solver (nedo.c) does the rest.
//
// `npm run bake` (tools/bake.mjs) runs all of it in order.
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import * as THREE from 'three';
import { people } from '../../test/node.mjs';
import { createHuman } from '../../src/character.js';
import { fitAnatomy, loadAnatomy } from '../../src/anatomy.js';
import { rigAnatomy } from '../../src/anatomyRig.js';
import { section } from '../../src/section.js';
import { buildLattice } from './lattice.js';
import { clothTopology, nightdress, onSkin } from './pattern.js';
import { createHairMotion } from '../../src/hairMotion.js';

// `node bake.mjs scene swing`: the short dance of swing.js, into out/swing
const dance = process.argv[2] === 'scene' && process.argv[3] ? process.argv[3] : null, { choreograph, FLESH = {}, LEAD, LENGTH, WHO } = await import(dance ? `./${dance}.js` : './choreography.js');
export const KEY_RATE = 120;
export const CLOTH = { density: 0.12, tri_ke: 12, tri_ka: 25, edge_ke: 1.2e-5, friction: 0.28, cloth_friction: 0.3, body_contact_radius: 0.005, body_contact_stiffness: 2000, cloth_contact_radius: 0.002, cloth_contact_stiffness: 1000, iterations: 5 }; // satin of 120 g per square metre; the rest as in the reference's jump.yaml and rumba.yaml
const none = { type: 'none' }, here = new URL('./', import.meta.url), to = new URL(dance ? `out/${dance}/` : 'out/', here), size = +(process.env.CELL ?? 0.018);
const read = async (f) => { const b = fs.readFileSync(new URL(`../../model/${f}`, import.meta.url)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };

export async function build() {
  const actor = createHuman(people, { ...WHO, outfit: { top: none, bottom: none, shoes: none } }), c = actor.character; actor.root.scale.setScalar(1 / actor.scaleFactor); actor.root.updateMatrixWorld(true);
  const a = await loadAnatomy(c.person.sex, read), inside = fitAnatomy(people, a, c.person), move = rigAnatomy(people.rig, inside, c.human);
  return { actor, inside, move, a };
}

/** Write hair guide blocks for `character` using `write(name, typedArray)` and `one(name, scalar)`. */
export function appendHairBlocks(character, headBoneIndex, write, one) {
  const hm = createHairMotion(people, character, { guides: 260, useSdf: false });
  if (!hm) return null;
  const hs = hm.strands;
  one('hairCount', hs.count);
  one('hairPoints', hs.n);
  one('hairHeadBone', headBoneIndex);
  write('hairRest', Float32Array.from(hs.rest));
  write('hairRestF', Float32Array.from(hs.restFrames));
  write('hairNatural', Float32Array.from(hs.natural));
  write('hairH', Float32Array.from(hs.h));
  write('hairStiff', Float32Array.from(hs.stiff));
  write('hairHeld', Float32Array.from(hs.held));
  write('hairClear', Float32Array.from(hs.clear));
  hm.dispose();
  return { count: hs.count, points: hs.n };
}

if (process.argv[2] === 'scene') { // `still`: only the stance and pictures of the body, in out/stance.json
  const clock = (t0 = performance.now()) => () => `${((performance.now() - t0) / 1000).toFixed(1)} s`, t = clock(); fs.mkdirSync(to, { recursive: true });
  const { actor, inside, move, a } = await build(), { rig, faces } = people, c = actor.character, S = inside.rest.positions; console.log('body', c.person.height.toFixed(2), 'm', c.person.weight.toFixed(1), 'kg', t());
  const L = buildLattice(people, inside, { size, ...FLESH }); console.log('lattice', L.cells, 'cells', L.rest.length / 3, 'nodes', L.tets.length / 4, 'tets', L.pinned.reduce((s, x) => s + x, 0), 'held,', L.hold.reduce((s, x) => s + (x > 0), 0), 'tied', L.mass.reduce((s, x) => s + x, 0).toFixed(1), 'kg', t());
  const J = (n) => inside.rest.joints[rig.joints.indexOf(n)], region = a.skinRegion, trunk = new Set(), near = (j) => { const q = J(j); return (v) => Math.hypot(S[v * 3] - q[0], S[v * 3 + 1] - q[1], S[v * 3 + 2] - q[2]); };
  // the dress is cut round trunk and legs: points that an arm carries are left out
  const armBones = new Set(rig.names.map((n, i) => (/UpperArm|Forearm|Hand|elbow|arm|finger|thumb|index|middle|ring|pinky/i.test(n) ? i : -1))); const use = (v) => { let s = 0; for (let k = v * 4; k < v * 4 + 4; k++) if (armBones.has(rig.skinIndex[k])) s += rig.skinWeight[k]; return s < 0.35 && S[v * 3 + 1] < J('neck')[1] + 0.03; }; void region; void trunk; void near;
  // fullest height of the bust: where the front of the trunk reaches farthest between waist and shoulders
  const waist = J('spine_2')[1], shoulder = J('left_arm')[1]; let bust = 0, far = -9; for (let v = 0; v < S.length / 3; v++) if (use(v) && S[v * 3 + 1] > waist + 0.08 && S[v * 3 + 1] < shoulder - 0.04 && Math.abs(S[v * 3]) > 0.04 && S[v * 3 + 2] > far) { far = S[v * 3 + 2]; bust = S[v * 3 + 1]; }
  const marks = { shoulder, bust, waist, hip: (J('left_leg')[1] * 0.75 + S[rig.landmarks.crotch * 3 + 1] * 0.25), knee: J('left_knee')[1] }, dress = nightdress(S, use, marks), N = dress.positions.length / 3, top = clothTopology(dress.faces, N);
  console.log('dress', N, 'vertices', dress.faces.length / 3, 'triangles', dress.rows, 'rows; marks', Object.entries(marks).map(([k, v]) => `${k} ${v.toFixed(3)}`).join(' '), t());
  // motion
  const hands = { left: [], right: [] }, body = []; for (let v = 0; v < S.length / 3; v++) { const k = v * 4, w = [0, 1, 2, 3].reduce((m, q) => (rig.skinWeight[k + q] > rig.skinWeight[k + m] ? q : m), 0), n = rig.names[rig.skinIndex[k + w]]; if (/^left_hand|Bip01_L_Hand/.test(n)) hands.left.push(v); else if (/^right_hand|Bip01_R_Hand/.test(n)) hands.right.push(v); else if (use(v)) body.push(v); }
  /** Least distance of a hand to the trunk, negative where it is inside. */
  const gap = (side) => { move.solve(); const P = move.posedSkin(S); let least = 9; for (const h of hands[side]) { let d = 9, b = 0; for (const v of body) { const e = (P[h * 3] - P[v * 3]) ** 2 + (P[h * 3 + 1] - P[v * 3 + 1]) ** 2 + (P[h * 3 + 2] - P[v * 3 + 2]) ** 2; if (e < d) { d = e; b = v; } } const s = Math.sign(P[b * 3]) || 1, out = (P[h * 3] - P[b * 3]) * s * 0.9 + (P[h * 3 + 2] - P[b * 3 + 2]) * Math.sign(P[b * 3 + 2]) * 0.4; least = Math.min(least, out < 0 ? -Math.sqrt(d) : Math.sqrt(d)); } return least; };
  const pose = choreograph(actor, move.rest, J, gap), names = rig.names, keys = [], frames = Math.round((LENGTH + LEAD) * KEY_RATE) + 1, M = new THREE.Matrix4(), W = new THREE.Matrix4(), nb = L.bones + names.length, frame = () => { const p = c.human.root.parent; p.updateWorldMatrix(true, false); return p.matrixWorld; }; let low = [9, -9], away = 0; const track = [];
  const floats = new Float32Array(frames * nb * 12), put = (m, o) => { const e = m.elements; for (let r = 0; r < 3; r++) for (let k = 0; k < 4; k++) floats[o + r * 4 + k] = e[k * 4 + r]; };
  for (let f = 0; f < frames; f++) {
    pose(-LEAD + f / KEY_RATE); move.solve(); W.copy(frame()); const o = f * nb * 12;
    move.bones.forEach((b, i) => put(M.multiplyMatrices(W, b.matrixWorld), o + i * 12)); names.forEach((n, i) => { const b = c.human.byName[n]; put(b ? M.multiplyMatrices(b.matrixWorld, c.human.skeleton.boneInverses[i]) : M.identity(), o + (L.bones + i) * 12); });
    if (f % 6 === 0) { const P = move.posedSkin(S); let y = 9; const v = new THREE.Vector3(); for (let i = 0; i < P.length; i += 9) { v.set(P[i], P[i + 1], P[i + 2]).applyMatrix4(W); y = Math.min(y, v.y); } low = [Math.min(low[0], y), Math.max(low[1], y)]; }
    const p = c.human.byName.Bip01_Pelvis.matrixWorld.elements; away = Math.max(away, Math.hypot(p[12], p[14])); track.push([p[12], p[13], p[14]]);
  }
  console.log('motion', frames, 'keys', nb, 'bones; scale of the frame', new THREE.Vector3().setFromMatrixScale(W).x.toFixed(5), 'lowest skin', low.map((x) => (x * 1000).toFixed(0)).join('..'), 'mm; hips go', away.toFixed(2), 'm', t());
  { const acc = track.map((p, i) => { const a = track[Math.max(0, i - 3)], b = track[Math.min(frames - 1, i + 3)]; return Math.hypot(...[0, 1, 2].map((k) => a[k] - 2 * p[k] + b[k])) * (KEY_RATE / 3) ** 2; }), out = []; for (let s = -LEAD; s < LENGTH; s += 0.5) out.push(`${s.toFixed(1)}:${Math.max(...acc.slice(Math.round((s + LEAD) * KEY_RATE), Math.round((s + LEAD + 0.5) * KEY_RATE))).toFixed(0)}`); console.log('hardest pull at the hips in m/s2, every half second:', out.join(' ')); }
  // file
  const skinWeight = Float32Array.from(rig.skinWeight), at = L.locate(S), f = fs.openSync(new URL('scene.bin', to), 'w'), write = (name, data) => { const h = Buffer.alloc(36); h.write(name, 0, 23); h.writeInt32LE(data instanceof Float32Array ? 0 : 1, 24); h.writeBigInt64LE(BigInt(data.length), 28); fs.writeSync(f, h); fs.writeSync(f, new Uint8Array(data.buffer, data.byteOffset, data.byteLength)); }, one = (name, x) => write(name, Float32Array.of(x));
  one('bones', nb); one('keyRate', KEY_RATE); one('keyStart', -LEAD); one('start', -LEAD); one('end', LENGTH); one('fps', 100); one('dt', 1 / 300); one('tissueDt', 1 / 200); one('poisson', 0.45); one('tissueDamping', 2.45); one('tissueTolerance', 4e-3); for (const [k, v] of Object.entries(CLOTH)) one(k, v);
  write('keys', floats); write('nodeRest', L.rest); write('nodeMass', L.mass); write('nodePin', L.pinned); write('nodeHold', L.hold); one('nodePer', L.per); write('nodeBone', L.nodeBone); write('nodeWeight', L.nodeWeight); write('tets', L.tets); write('tetE', L.tetE); write('tetVol', L.tetVol);
  write('skinRest', Float32Array.from(S)); write('skinBone', Int32Array.from(rig.skinIndex, (x) => x + L.bones)); write('skinWeight', skinWeight); write('skinCell', at.cell); write('skinShare', at.share); write('bodyFaces', Int32Array.from(Array.from(a.skinFace).flatMap((q) => [faces[q * 3], faces[q * 3 + 1], faces[q * 3 + 2]])));
  write('skinArm', Int32Array.from({ length: S.length / 3 }, (_, v) => { let q = 0; for (let k = v * 4; k < v * 4 + 4; k++) if (armBones.has(rig.skinIndex[k])) q += rig.skinWeight[k]; return q > 0.6 ? 1 : 0; })); write('clothRest', dress.positions); write('clothFlat', dress.positions); { const carried = (v) => { let q = 0; for (let k = v * 4; k < v * 4 + 4; k++) if (armBones.has(rig.skinIndex[k])) q += rig.skinWeight[k]; return q; }, q = onSkin(dress.positions, dress.held, S, faces, (i, f) => i >= dress.columns || [0, 1, 2].every((k) => carried(faces[f * 3 + k]) < 0.05)); /* the top edge hangs on the trunk, never on the arm beside it */ write('held', dress.held); write('heldCorner', q.corner); write('heldPlace', q.place); } write('clothFaces', dress.faces); write('clothEdges', top.edges); write('clothHinges', top.hinges); write('graphStart', top.start); write('graphNext', top.next);
  const weightsDir = process.env.NEDO_WEIGHTS_DIR ?? fileURLToPath(new URL('weights', here));
  const nedo = JSON.parse(fs.readFileSync(`${weightsDir}/nedo-weights.json`, 'utf8')), raw = fs.readFileSync(`${weightsDir}/nedo-weights.bin`), short = { 'input_encoder.0': 'in0', 'input_encoder.2': 'in2', 'blocks.0.norm1': 'norm1', 'blocks.0.projection': 'proj', 'blocks.0.norm2': 'norm2', 'blocks.0.mlp.0': 'mlp0', 'blocks.0.mlp.2': 'mlp2', output_norm: 'normo', 'direction_head.0': 'dir0', 'direction_head.2': 'dir2', 'scale_head.0': 'sc0', 'scale_head.2': 'sc2' };
  for (const [k, v] of Object.entries(nedo.tensors)) { const i = k.lastIndexOf('.'); write(`${short[k.slice(0, i)]}.${k[i + 1]}`, new Float32Array(raw.buffer.slice(raw.byteOffset + v.offset, raw.byteOffset + v.offset + v.length * 4))); }
  // for the pictures: plain shirt and shorts under the dress, and a cut from side to side through the resting body
  c.garments.forEach((g, i) => { const P = g.geometry.getAttribute('position').array, q = L.locate(P); write(`g${i}Cell`, q.cell); write(`g${i}Share`, q.share); });
  { const at = (J('left_leg')[2] + J('left_knee')[2] + J('left_arm')[2]) / 3 + 0.004, p = 0.0008, lo = [9, 0], hi = [-9, 0]; for (let v = 0; v < S.length; v += 3) { lo[0] = Math.min(lo[0], S[v]); hi[0] = Math.max(hi[0], S[v]); hi[1] = Math.max(hi[1], S[v + 1]); } const box = [lo[0] - 0.004, -0.004, hi[0] + 0.004, hi[1] + 0.004], s = section(inside, faces, { axis: 2, at, pitch: p, box }), step = 8, w = Math.ceil(s.width / step), h = Math.ceil(s.rows / step), P = new Float32Array((w + 1) * (h + 1) * 3);
    for (let j = 0; j <= h; j++) for (let i = 0; i <= w; i++) P.set([box[0] + i * step * p, box[1] + j * step * p, at], (j * (w + 1) + i) * 3); const q = L.locate(P); write('cutSize', Int32Array.of(s.width, s.rows, step, w, h)); write('cutAt', Float32Array.of(at)); write('cutLabels', Int32Array.from(s.labels)); write('cutCell', q.cell); write('cutShare', q.share);
    // Parasagittal cut (axis: 0, x = +0.074 m) slicing front-to-back through left breast mound, belly fat, gluteus maximus/fat pad, and thigh
    const sx = 0.074, zLo = [9], zHi = [-9]; for (let v = 0; v < S.length; v += 3) { zLo[0] = Math.min(zLo[0], S[v + 2]); zHi[0] = Math.max(zHi[0], S[v + 2]); }
    const sBox = [zLo[0] - 0.008, -0.004, zHi[0] + 0.008, hi[1] + 0.004], ss = section(inside, faces, { axis: 0, at: sx, pitch: p, box: sBox }), sw = Math.ceil(ss.width / step), sh = Math.ceil(ss.rows / step), SP = new Float32Array((sw + 1) * (sh + 1) * 3);
    for (let j = 0; j <= sh; j++) for (let i = 0; i <= sw; i++) SP.set([sx, sBox[1] + j * step * p, sBox[0] + i * step * p], (j * (sw + 1) + i) * 3);
    const sq = L.locate(SP); write('sagSize', Int32Array.of(ss.width, ss.rows, step, sw, sh)); write('sagAt', Float32Array.of(sx)); write('sagLabels', Int32Array.from(ss.labels)); write('sagCell', sq.cell); write('sagShare', sq.share);
    fs.writeFileSync(new URL('tissues.json', to), JSON.stringify(a.tissues.map((x) => [x.name, x.layer]))); }
  appendHairBlocks(c, L.bones + rig.names.indexOf('Bip01_Head'), write, one);
  fs.closeSync(f); console.log('written', (fs.statSync(new URL('scene.bin', to)).size / 1e6).toFixed(0), 'MB', t());
}
