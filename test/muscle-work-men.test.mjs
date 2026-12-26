// What the muscles of men do in a walk and a squat (see muscleWork.mjs), and how strong they are.
import test from 'node:test';
import assert from 'node:assert/strict';
import { checkBody, made } from './muscleWork.mjs';
import { MUSCLE_NAMES, muscleStrength } from '../src/muscleForce.js';

const bodies = [1, 3].map(made); bodies.forEach(checkBody);

/** Newtons of one leg in Rajagopal2016.osim (opensim-org/opensim-models), the parts of a muscle added up; from scans of young, healthy adults. */
const MEASURED = {
  'gluteus maximus': 3338, 'gluteus medius': 2730, 'gluteus minimus': 1216, iliopsoas: 2448, 'rectus femoris': 2192, vastus: 9594, 'adductor magnus': 2389, hamstrings: 4105,
  'biceps femoris short': 557, gastrocnemius: 4691, soleus: 6195, 'tibialis posterior': 1730, 'calf deep': 1331, fibularis: 1637, 'tibialis anterior': 1227, 'toe extensors': 889,
};
test('the leg muscles of a man of 34 are about as strong as measured, and weaker at 80', () => {
  const [young, old] = bodies.map((b) => muscleStrength(b.inside)), of = (most, m) => most[MUSCLE_NAMES.indexOf(m) * 2]; let ours = 0, theirs = 0;
  for (const [m, n] of Object.entries(MEASURED)) { const x = of(young, m); ours += x; theirs += n; assert.ok(x > n * 0.5 && x < n * 2, `${m}: ${x.toFixed(0)} N, measured ${n} N`); }
  assert.ok(ours > theirs * 0.75 && ours < theirs * 1.25, `whole leg ${ours.toFixed(0)} N, measured ${theirs} N`);
  assert.ok(of(old, 'vastus') < of(young, 'vastus') * 0.8, 'an old man is as strong as a young one');
});
