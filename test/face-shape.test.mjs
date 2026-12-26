// node --test face-shape.test.mjs      The face genes reach the mesh: people look different, and no face folds
import test from 'node:test';
import assert from 'node:assert/strict';
import { people } from './node.mjs';
import { decodePerson, sampleDNA } from '../src/dna.js';
import { restBody } from '../src/rig.js';
import { sculptRealisticFace } from '../src/faceLook.js';
import { faceFromDNA, faceOf, shapeFace } from '../src/faceShape.js';

const { rig, paint, faces } = people, keys = Object.keys(faceFromDNA(sampleDNA(1)));
const base = {}; for (const sex of ['female', 'male']) {
  const p = decodePerson(people.model, sampleDNA(55), { kind: sex === 'female' ? 'woman' : 'man', age: 34, height: 1.72, bmi: 23 }), r = restBody(rig, people.bodies[sex], p);
  sculptRealisticFace(r.positions, rig, r.joints, paint, { sex, seed: 55, age: 34 }); base[sex] = r.positions;
}
const shaped = (sex, face) => shapeFace(base[sex].slice(), rig, paint, { sex, age: 34, face });
const cross = (P, t) => { const [a, b, c] = [0, 1, 2].map((i) => faces[t + i] * 3), u = [0, 1, 2].map((i) => P[b + i] - P[a + i]), w = [0, 1, 2].map((i) => P[c + i] - P[a + i]); return [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]]; };
const folds = (A, B) => { let n = 0; for (let t = 0; t < faces.length; t += 3) { const a = cross(A, t), b = cross(B, t); if (Math.hypot(...a) > 1e-9 && a[0] * b[0] + a[1] * b[1] + a[2] * b[2] < 0) n++; } return n; };

test('an average or unnamed face stays as it was, and the same DNA gives the same face', () => {
  for (const face of [undefined, {}, { petiteChin: true }, faceOf({ jaw: 0 })]) assert.deepEqual(shaped('female', face), base.female);
  assert.deepEqual(faceFromDNA(sampleDNA(7)), faceFromDNA(sampleDNA(7))); assert.notDeepEqual(faceFromDNA(sampleDNA(7)), faceFromDNA(sampleDNA(8)));
  assert.ok(keys.length >= 18 && Object.values(faceFromDNA(sampleDNA(7))).every((v) => v > -1 && v < 1));
});

test('every feature moves the skin by millimetres, only on the head, and never folds it', () => {
  for (const sex of ['female', 'male']) for (const k of keys) for (const z of [-2.4, 2.4]) {
    const A = base[sex], B = shaped(sex, faceOf({ [k]: z })), chin = A[rig.landmarks.chin * 3 + 1]; let most = 0, below = 0;
    for (let v = 0; v < A.length; v += 3) { const d = Math.hypot(B[v] - A[v], B[v + 1] - A[v + 1], B[v + 2] - A[v + 2]); most = Math.max(most, d); if (A[v + 1] < chin - 0.09) below = Math.max(below, d); }
    assert.ok(most > 0.0008 && most < 0.012, `${sex} ${k} ${z}: ${(most * 1000).toFixed(2)} mm`); assert.equal(below, 0, `${k} leaves the body alone`); assert.equal(folds(A, B), 0, `${sex} ${k} ${z} folds`);
  }
});

test('two people differ by millimetres in the face, and an eyeball keeps its round shape', () => {
  const near = []; for (let v = 0; v < base.female.length / 3; v++) if (base.female[v * 3 + 1] > base.female[rig.landmarks.chin * 3 + 1] && base.female[v * 3 + 2] > base.female[rig.landmarks.mouth * 3 + 2] - 0.05) near.push(v);
  for (let i = 1; i < 12; i++) {
    const A = shaped('female', faceFromDNA(sampleDNA(i))), B = shaped('female', faceFromDNA(sampleDNA(i + 1))); let sum = 0;
    for (const v of near) sum += Math.hypot(A[v * 3] - B[v * 3], A[v * 3 + 1] - B[v * 3 + 1], A[v * 3 + 2] - B[v * 3 + 2]);
    assert.ok(sum / near.length > 0.0010, `${i} and ${i + 1} differ by ${((1000 * sum) / near.length).toFixed(2)} mm`); assert.equal(folds(base.female, A), 0);
    let x0 = 9, x1 = -9, y0 = 9, y1 = -9; for (let v = 0; v < A.length / 3; v++) if (paint[v * 3 + 2] > 0 && base.female[v * 3] > 0) { x0 = Math.min(x0, A[v * 3]); x1 = Math.max(x1, A[v * 3]); y0 = Math.min(y0, A[v * 3 + 1]); y1 = Math.max(y1, A[v * 3 + 1]); }
    let u0 = 9, u1 = -9, w0 = 9, w1 = -9; for (let v = 0; v < A.length / 3; v++) if (paint[v * 3 + 2] > 0 && base.female[v * 3] > 0) { const P = base.female; u0 = Math.min(u0, P[v * 3]); u1 = Math.max(u1, P[v * 3]); w0 = Math.min(w0, P[v * 3 + 1]); w1 = Math.max(w1, P[v * 3 + 1]); }
    assert.ok(Math.abs((x1 - x0) / (y1 - y0) / ((u1 - u0) / (w1 - w0)) - 1) < 0.02, 'round');
  }
});
