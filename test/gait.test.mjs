// Standalone Phase 5 walking gate on unseen adults (barefoot & sneakers).
// node --test test/gait.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { people } from './node.mjs';
import { createGait } from '../src/gait.js';
import { ANGLES } from '../src/gaitAngles.js';
import { BARE, balance, gaitModel, measure, person, soles } from './gaitCheck.mjs';

const SPEEDS = [0.8, 1.2, 1.6];
const DRESSED = { top: { type: 'longsleeve' }, bottom: { type: 'jeans' }, shoes: { type: 'sneakers' } };
const rng = (n) => {
  let a = (n * 2654435761) >>> 0;
  return () => ((a = (Math.imul(a ^ (a >>> 15), 2246822519) + 0x9e3779b9) >>> 0) / 4294967296);
};
export function adult(n) {
  const r = rng(n + 5); r(); r();
  const kind = n % 2 ? 'man' : 'woman';
  return {
    seed: 900 + n,
    kind,
    age: Math.round(20 + 62 * r()),
    bmi: +(18.5 + 19 * r() ** 1.3).toFixed(1),
    height: +((kind === 'man' ? 1.62 : 1.5) + 0.28 * r()).toFixed(2),
  };
}

const [from, to] = (process.env.PEOPLE ?? '0,4').split(',').map(Number);
const shares = [];
for (let n = from; n < to; n++) {
  const who = adult(n);
  const name = `${who.kind} of ${who.age}, BMI ${who.bmi}, ${who.height} m`;
  test(`walk: ${name}`, () => {
    const shod = n % 3 === 2;
    const actor = person(people, who, shod ? DRESSED : BARE);
    const pts = soles(actor);
    const own = createGait(gaitModel, actor);
    const even = createGait(gaitModel, actor, { variation: 0 });
    for (const speed of SPEEDS) {
      const m = measure(actor, own.at(speed), speed, { strides: 3, points: pts });
      const b = balance(actor, even, even.at(speed), { points: pts });
      const share = m.inside.reduce((p, q) => p + q, 0) / ANGLES.length;
      shares.push(share);
      assert.ok(m.slip <= 5, `${name} @ ${speed}: slip ${m.slip.toFixed(2)} mm > 5 mm`);
      assert.ok(m.floor <= 1, `${name} @ ${speed}: floor ${m.floor.toFixed(2)} mm > 1 mm`);
      assert.ok(share >= 0.88, `${name} @ ${speed}: in band ${(100 * share).toFixed(1)}% < 88%`);
      assert.ok(b.within >= 0.8 && b.force[0] > 0.3 && b.force[1] < 2, `${name} @ ${speed}: balance ${JSON.stringify(b)}`);
    }
  });
}
test('walk: mean joint-angle band across cohort', () => {
  const mean = shares.reduce((a, b) => a + b, 0) / shares.length;
  if (to - from >= 12) assert.ok(mean >= 0.95, `mean in band ${(100 * mean).toFixed(1)}% < 95%`);
});
