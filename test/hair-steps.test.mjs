// node --test hair-steps.test.mjs      Hair moves the same however time is cut up: slow and quick screens, uneven frames, slow motion
import test from 'node:test';
import assert from 'node:assert/strict';
import { people } from './node.mjs';
import { createHuman } from '../src/character.js';
import { HAIR, Strands, createHairMotion } from '../src/hairMotion.js';

const I = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];

test('a swing dies down in short steps as it does in long ones', () => {
  const L = 0.3, n = 16, left = (dt, loss, a) => { // how much is left, in its second second, of the swing of a strand let go at angle `a`
    const rest = Float64Array.from({ length: n * 3 }, (_, i) => (i % 3 === 1 ? (-L * Math.floor(i / 3)) / (n - 1) : 0)), s = new Strands(rest, 1, n, { set: { ...HAIR, air: 0, rub: 0, curl: 0, loss } });
    for (let i = 2; i < n; i++) { const l = (L * (i - 1)) / (n - 1); s.x[i * 3] = l * Math.sin(a); s.x[i * 3 + 1] = -L / (n - 1) - l * Math.cos(a); }
    let far = 0; for (let k = 1; k * dt < 2; k++) { s.step(dt, I); if (k * dt > 1) far = Math.max(far, Math.abs(s.x[n * 3 - 3])); } return far / (L * Math.sin(a));
  };
  for (const [a, off] of [[0.05, 0.08], [0.5, 0.6]]) { // exact for small swings; in wide ones a long step loses more, by turning the hair far at once
    const long = left(1 / 180, 1 / 180, a), short = left(1 / 720, 1 / 180, a), bare = left(1 / 720, 0, a); console.log(`from ${a} rad, left of the swing: long steps ${long.toFixed(3)}, short ${short.toFixed(3)}, short without loss ${bare.toFixed(3)}`);
    assert.ok(Math.abs(short - long) < off * long, `${short} in short steps, ${long} in long ones`); assert.ok(bare - long > 2 * Math.abs(short - long), 'most of what short steps would lose is given back');
  }
});

const ease = (x) => { x = Math.max(0, Math.min(1, x)); return x * x * x * (10 + x * (6 * x - 15)); };
const FRAMES = { '60 fps': () => 1 / 60, '120 fps': () => 1 / 120, 'uneven frames': (i) => [1 / 60, 1 / 60, 1 / 30, 1 / 120][i % 4], 'very short steps, then a long one': (i) => (i % 25 === 24 ? 1 / 60 : 1 / 1440) };
const actor = createHuman(people, { seed: 55, kind: 'woman', age: 34, bmi: 24, params: { hair: { style: 'long', color: '#1d1512' } } }), c = actor.character; actor.root.scale.setScalar(1 / actor.scaleFactor);
for (const [name, dtOf] of Object.entries(FRAMES)) test(`long hair does not fly up over the head in a quick turn: ${name}`, () => {
  const hair = createHairMotion(people, c, { guides: 60 }), S = hair.strands, H = c.human.byName.Bip01_Head, pose = (t) => { actor.root.rotation.y = 3 * ease((t - 0.1) / 0.26); actor.root.updateMatrixWorld(true); c.human.solve?.(); };
  pose(0); for (let i = 0; i < 20; i++) hair.update(1 / 60, { draw: false }); let up = 0;
  for (let i = 0, t = 0; t < 0.7; i++) { const dt = dtOf(i); t += dt; pose(t); hair.update(dt, { draw: false }); const top = H.matrixWorld.elements[13] + 0.06; let k = 0, all = 0; for (let s = 0; s < S.count; s++) for (let j = 6; j < S.n; j++) { const q = s * S.n + j; all++; if (S.held[q] < 0.5 && S.x[q * 3 + 1] > top) k++; } up = Math.max(up, k / all); }
  console.log(name, 'above the head', (100 * up).toFixed(1), '%'); assert.ok(S.x.every(Number.isFinite)); assert.ok(up < 0.04, `${(100 * up).toFixed(1)} % of the hair above the head`);
});
