// node --test experiments/human-body/rig.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as THREE from 'three';
import { BONES } from '../src/vendor/bases.js';
import { decodePerson, sampleDNA, shapeCoefficients } from '../src/dna.js';
import { DEGREES_OF_FREEDOM } from '../src/limits.js';
import { bipName, buildRig, parseRig, restBody } from '../src/rig.js';
import { buildBody, parseBody } from '../src/shape.js';

const read = (f) => readFileSync(new URL(f, import.meta.url));
const buffer = (f) => { const b = read(f); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const model = JSON.parse(read('../model/model.json')), rig = parseRig(JSON.parse(read('../model/rig.json')), buffer('../model/rig.bin'), model.vertices);
const bodies = Object.fromEntries(['female', 'male'].map((s) => [s, parseBody(model, buffer(`../model/${s}.bin`))]));
const rotation = (v) => { const a = Math.hypot(...v); return new THREE.Quaternion().setFromAxisAngle(a ? new THREE.Vector3(...v).divideScalar(a) : new THREE.Vector3(1, 0, 0), a); };

/** Vertices moved by the skeleton, the way the graphics card does it. */
function skin(built, rest, vertices) {
  built.root.updateMatrixWorld(true);
  const M = built.bones.map((b, i) => new THREE.Matrix4().multiplyMatrices(b.matrixWorld, built.skeleton.boneInverses[i]));
  return vertices.map((v) => {
    const p = new THREE.Vector3().fromArray(rest.positions, v * 3), out = new THREE.Vector3(), t = new THREE.Vector3();
    for (let k = 0; k < 4; k++) out.addScaledVector(t.copy(p).applyMatrix4(M[rig.skinIndex[v * 4 + k]]), rig.skinWeight[v * 4 + k]);
    return out;
  });
}

test('the skeleton starts with the 22 bones of the old characters', () => {
  const { bones, byName } = buildRig(rig, restBody(rig, bodies.male, decodePerson(model, sampleDNA(1), { kind: 'man' })).joints);
  BONES.forEach((b, i) => { assert.equal(bones[i].name, b.name); if (b.parent >= 0) assert.equal(bones[i].parent, bones[b.parent]); });
  assert.equal(new Set(bones.map((b) => b.name)).size, bones.length);
  assert.equal(bones.length, 22 + 30 + 2 + 2 + 28); // fingers, eyes, elbows, twist helpers
  assert.ok(byName.left_hand_index_3.parent === byName.left_hand_index_2);
  assert.equal(Object.values(DEGREES_OF_FREEDOM).reduce((a, b) => a + b), 96);
});

test('weights add up, and the 22-bone version is the same sum', () => {
  for (let v = 0; v < model.vertices; v++) {
    let a = 0, b = 0;
    for (let k = 0; k < 4; k++) { a += rig.skinWeight[v * 4 + k]; b += rig.coarseWeight[v * 4 + k]; }
    assert.ok(Math.abs(a - 1) < 1e-4 && Math.abs(b - 1) < 1e-4);
  }
});

test('poses match GNM computed in Python with all its weights', () => {
  const errors = [];
  for (const f of JSON.parse(read('rig-fixtures.json'))) {
    const person = { sex: f.sex, height: f.body.height, shape: shapeCoefficients(model, f.sex, f.body, f.axes) };
    const rest = restBody(rig, bodies[f.sex], person), built = buildRig(rig, rest.joints);
    for (const b of built.bones) b.quaternion.identity();
    for (const [j, v] of Object.entries(f.pose)) {
      const q = rotation(v), side = j.split('_')[0];
      if (j.endsWith('_hand')) { // the palm's turn enters at the forearm, as in every motion for the old characters
        const a = new THREE.Vector3(...rig.axes[rig.joints.indexOf(`${side}_elbow`)]);
        const turn = rotation(a.clone().multiplyScalar(0.3).toArray());
        built.byName[bipName(`${side}_elbow`)].quaternion.multiply(turn);
        built.byName[bipName(j)].quaternion.copy(turn.clone().invert().multiply(q));
      } else if (j.endsWith('_elbow')) built.byName[bipName(j)].quaternion.premultiply(q);
      else built.boneOf(j).quaternion.copy(q);
    }
    built.solve();
    const P = skin(built, rest, f.vertices), hips = built.byName.Bip01_Pelvis.getWorldPosition(new THREE.Vector3());
    P.forEach((p, i) => errors.push(p.sub(hips).divideScalar(rest.scale).distanceTo(new THREE.Vector3(...f.positions[i].map((x, c) => x - f.joints[0][c])))));
  }
  errors.sort((a, b) => a - b);
  const at = (q) => errors[Math.floor(q * (errors.length - 1))] * 1000;
  console.log(`   browser against Python: median ${at(0.5).toFixed(3)} mm, 99 % ${at(0.99).toFixed(3)} mm, worst ${at(1).toFixed(2)} mm of ${errors.length}`);
  assert.ok(at(0.5) < 0.1 && at(0.99) < 1 && at(1) < 3);
});

test('standing up from the rest pose gives back the measured body', () => {
  let worst = 0;
  for (let seed = 1; seed <= 8; seed++) {
    const person = decodePerson(model, sampleDNA(seed), { kind: seed % 2 ? 'woman' : 'man' }), rest = restBody(rig, bodies[person.sex], person), want = buildBody(bodies[person.sex], person).positions;
    const built = buildRig(rig, rest.joints), D = rig.standing, m = new THREE.Matrix4();
    const world = (d) => new THREE.Quaternion().setFromRotationMatrix(m.set(...D[d][0], 0, ...D[d][1], 0, ...D[d][2], 0, 0, 0, 0, 1));
    for (const b of built.bones) b.quaternion.identity();
    rig.joints.forEach((j, i) => { const p = rig.parents[i], b = built.byName[bipName(j)] ?? built.byName[j]; if (b && p >= 0) b.quaternion.copy(world(p).invert().multiply(world(i))); });
    built.solve();
    const all = [...Array(model.vertices / 5 | 0).keys()].map((i) => i * 5), P = skin(built, rest, all);
    let floor = Infinity; for (const p of P) floor = Math.min(floor, p.y);
    let low = Infinity; for (const v of all) low = Math.min(low, want[v * 3 + 1]);
    all.forEach((v, i) => { worst = Math.max(worst, Math.hypot(P[i].x - want[v * 3], P[i].y - floor - want[v * 3 + 1] + low, P[i].z - want[v * 3 + 2])); });
  }
  console.log(`   standing body: worst ${(worst * 1000).toFixed(3)} mm`);
  assert.ok(worst < 5e-4, `${worst * 1000} mm`);
});
