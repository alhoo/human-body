// Scrubs and jackets: what is open in front and worn over something, with a hood or a collar sewn on.
import assert from 'node:assert/strict';
import test from 'node:test';
import { createSurface } from '../src/tailor/drape.js';
import { BODIES, dressed, fits, tailored, walks } from './tailorCheck.mjs';

const OUTFITS = { heavy: { top: { type: 'wooljacket' }, bottom: { type: 'cargotrousers' } }, slim: { inner: { type: 'croptop' }, top: { type: 'fieldjacket' }, bottom: { type: 'pleatedmini' } }, old: { top: { type: 'scrubtop' }, bottom: { type: 'scrubpants' } } }, made = new Map();
function person(name) { if (!made.has(name)) made.set(name, dressed(name, OUTFITS[name])); return made.get(name); }
const part = (name, what) => tailored(person(name)).find((m) => m.name === what), wide = (m, low, high) => { const P = m.geometry.getAttribute('position').array, xs = []; for (let i = 0; i < P.length; i += 3) if (P[i + 1] > low && P[i + 1] < high && P[i + 2] > 0.02 && Math.abs(P[i]) < 0.12) xs.push(P[i]); return xs; };

for (const name of Object.keys(BODIES)) test(`${Object.values(OUTFITS[name]).map((o) => o.type).join(', ')} on the ${name} body: hardly stretched, seams shut`, () => {
  const clothes = tailored(person(name)); assert.ok(clothes.length >= Object.keys(OUTFITS[name]).length); for (const m of clothes) assert.ok(fits(m, m.userData.tailored === 'croptop' ? 0.14 : 0.08) > 400, `${m.userData.tailored} has too few knots`);
});
test('a jacket comes with its hood or collar, and with something under it', () => {
  assert.deepEqual(tailored(person('slim')).map((m) => m.userData.tailored).sort(), ['croptop', 'fieldjacket', 'fieldjacket.hood', 'pleatedmini']); assert.deepEqual(tailored(person('heavy')).map((m) => m.userData.tailored).sort(), ['boxytee', 'cargotrousers', 'wooljacket', 'wooljacket.collar']);
});
test('a jacket is open in front: at the chest nothing of it lies over the middle', () => {
  for (const name of ['slim', 'heavy']) { const { character } = person(name), y = character.coords.yT(0.55), xs = wide(part(name, 'top'), y - 0.05, y + 0.05); assert.ok(xs.length > 20); assert.ok(Math.min(...xs.map(Math.abs)) > 0.015, `${name}: closed to ${(Math.min(...xs.map(Math.abs)) * 1000).toFixed(0)} mm`); }
});
test('a hood and a collar lie on the shoulders: outside the jacket, and hardly above the neck they are sewn to', () => {
  for (const [name, what] of [['slim', 'hood'], ['heavy', 'collar']]) {
    const over = part(name, what).userData.draped, on = part(name, 'top').userData.draped, s = createSurface(on.P, on.N, 0), plane = new Float64Array(5), n = over.P.length / 3; let count = 0, inside = 0, top = -Infinity, neck = -Infinity; for (let i = 1; i < on.P.length; i += 3) neck = Math.max(neck, on.P[i]);
    for (let i = 0; i < n; i++) { const [x, y, z] = over.P.subarray(i * 3, i * 3 + 3); top = Math.max(top, y); s.plane(x, y, z, plane, 0); if (!plane[4]) continue; count++; if (plane[0] * x + plane[1] * y + plane[2] * z < plane[3] - 0.003) inside++; }
    assert.ok(count > 100 && inside / count < 0.05, `${what}: ${inside} of ${count} points lie inside the jacket`); assert.ok(top - neck < 0.075, `${what} stands ${((top - neck) * 1000).toFixed(0)} mm above the neck`);
  }
});
// Behind, only the shoulder blades are looked at: further down a jacket hangs loose, and what is under it stays.
test('what a jacket hides of the clothes under it is cut away, but not what shows in the opening', () => {
  for (const name of ['slim', 'heavy']) { const { character } = person(name), m = part(name, 'inner'), I = m.geometry.index.array, P = m.geometry.getAttribute('position').array, chest = character.coords.yT(0.6), blades = character.coords.yT(0.75); let front = 0, back = 0; for (const i of I) { const x = P[i * 3], y = P[i * 3 + 1], z = P[i * 3 + 2]; if (z > 0 && Math.abs(x) < 0.03 && Math.abs(y - chest) < 0.06) front++; else if (z < -0.05 && Math.abs(x) < 0.05 && Math.abs(y - blades) < 0.03) back++; } assert.ok(front > 100, `${name}: ${front} corners left in front`); assert.equal(back, 0, `${name}: ${back} corners left behind`); }
});
for (const name of ['heavy', 'slim']) test(`somebody walks in a jacket on the ${name} body: no point flies off or leaves its seam`, () => walks(person(name), [0.3, 0.8]));
