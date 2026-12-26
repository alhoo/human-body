// node --no-warnings --test test/muscle-tone.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { people } from './node.mjs';
import { DNA_DIMENSIONS, GENE, decodePerson, sampleDNA } from '../src/dna.js';
import { BUILDS, MUSCLE_STEP, muscleToneOcclusion, sculptMuscleTone, withBuild } from '../src/muscleTone.js';
import { buildHuman } from '../src/character.js';
import { restBody } from '../src/rig.js';
import { volume } from '../src/shape.js';
import { computeNormals } from '../src/vendor/geometry.js';

const { model, rig, faces, muscle, paint, bodies } = people;
const man = (extra = {}, seed = 17) => { const { dna, kind, ...who } = withBuild({ build: 'athletic', seed, age: 30, ...extra }); return decodePerson(model, dna, { kind, ...who }); };
const rest = (p) => restBody(rig, bodies[p.sex], p);

test('the relief covers the whole mesh, stays small and is even on both sides', () => {
  assert.equal(muscle.length, rig.vertices);
  const mm = Array.from(muscle, (x) => x * MUSCLE_STEP * 1000);
  assert.ok(Math.max(...mm) < 5 && Math.min(...mm) > -6, `${Math.min(...mm)} to ${Math.max(...mm)} mm`);
  const { positions: P } = rest(man()), left = [], right = [];
  for (let v = 0; v < muscle.length; v++) if (muscle[v]) (P[v * 3] > 0 ? left : right).push(mm[v]);
  const mean = (x) => x.reduce((a, b) => a + b, 0) / x.length;
  assert.ok(Math.abs(mean(left) - mean(right)) < 0.1, `${mean(left)} and ${mean(right)} mm`);
});

test('face, eyes, hands and soles keep their shape', () => {
  const p = man(), { positions: P, joints } = rest(p), at = (j) => joints[rig.joints.indexOf(j)], jaw = at('head')[1], hand = at('left_hand');
  for (let v = 0; v < muscle.length; v++) {
    const x = Math.abs(P[v * 3]), y = P[v * 3 + 1];
    if (paint[v * 3 + 2] > 0 || y > jaw || y < 0.08 || x > hand[0] + 0.02) assert.equal(muscle[v], 0, `vertex ${v} at ${x.toFixed(2)}, ${y.toFixed(2)}`);
  }
});

test('people without a build are untouched, and so are women', () => {
  for (const [seed, kind] of [[3, 'man'], [4, 'woman'], [58, 'man']]) {
    const p = decodePerson(model, sampleDNA(seed), { kind }), a = rest(p).positions;
    assert.equal(p.muscleTone, 0);
    assert.deepEqual(sculptMuscleTone(a.slice(), faces, muscle, p), a);
  }
  const w = decodePerson(model, sampleDNA(4), { kind: 'woman', muscleTone: 1 }), a = rest(w).positions;
  assert.equal(w.muscleTone, 0);
  assert.ok(muscleToneOcclusion(muscle, w).every((x) => x === 0));
  const shade = muscleToneOcclusion(muscle, man());
  assert.ok(shade.every((x, v) => x >= 0 && x <= 1 && (muscle[v] < 0 || x === 0)) && shade.some((x) => x > 0.5), 'only furrows are shaded');
  assert.deepEqual(sculptMuscleTone(a.slice(), faces, muscle, w), a);
});

test('the athletic build is lean, broad in the shoulders and narrow in the waist', () => {
  const flat = new Array(DNA_DIMENSIONS).fill(0); flat[GENE.region] = 1;
  const p = man({ dna: flat }), average = decodePerson(model, flat, { kind: 'man', age: 30, height: p.height, bmi: p.bmi });
  assert.equal(p.fat, BUILDS.athletic.bodyFat);
  assert.ok(p.leanIndex > 20 && p.leanIndex < 22.5, `lean mass index ${p.leanIndex}`); // strong, but well inside what training alone gives
  assert.ok(p.tape.waist_girth < average.tape.waist_girth - 0.04, 'waist');
  assert.ok(p.tape.arm_girth > average.tape.arm_girth + 0.015, 'arms');
  assert.ok(p.tape.shoulder_girth / p.tape.waist_girth > 1.4, 'taper');
  assert.throws(() => withBuild({ build: 'athletic', kind: 'woman' }), RangeError);
  assert.throws(() => withBuild({ build: 'toString' }), RangeError);
  assert.equal(withBuild({ build: 'athletic', height: 1.7 }).height, 1.7);
  assert.equal(withBuild({ build: 'athletic', height: undefined }).height, BUILDS.athletic.height);
});

test('muscle tone keeps the volume and folds no skin', () => {
  for (const seed of [17, 31]) for (const muscleTone of [0.85, 1.5]) {
    const p = man({ muscleTone }, seed), a = rest(p).positions, b = sculptMuscleTone(a.slice(), faces, muscle, p);
    assert.ok(Math.abs(volume(b, faces) / volume(a, faces) - 1) < 0.015, `volume ${volume(b, faces) / volume(a, faces)}`);
    const N = computeNormals(a, faces); let turned = 0;
    for (let t = 0; t < faces.length; t += 3) {
      const [i, j, k] = [faces[t] * 3, faces[t + 1] * 3, faces[t + 2] * 3]; if (!muscle[i / 3] && !muscle[j / 3] && !muscle[k / 3]) continue;
      const face = (P) => { const u = [0, 1, 2].map((c) => P[j + c] - P[i + c]), w = [0, 1, 2].map((c) => P[k + c] - P[i + c]); return [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]]; };
      const f = face(a), g = face(b), was = f[0] * N[i] + f[1] * N[i + 1] + f[2] * N[i + 2];
      if (was > 0 && f[0] * g[0] + f[1] * g[1] + f[2] * g[2] <= 0) turned++;
    }
    assert.equal(turned, 0, `${turned} triangles turned over at tone ${muscleTone}, seed ${seed}`);
  }
});

test('a whole character can be built with it', () => {
  const c = buildHuman(people, { build: 'athletic', seed: 17, age: 30, outfit: { top: { type: 'none' }, bottom: { type: 'shorts', color: '#333b44' }, shoes: { type: 'none' } } });
  assert.equal(c.person.sex, 'male'); assert.equal(c.person.muscleTone, BUILDS.athletic.muscleTone); assert.equal(c.person.height, 1.82);
  assert.ok(c.rest.positions.every(Number.isFinite));
  c.dispose();
});
