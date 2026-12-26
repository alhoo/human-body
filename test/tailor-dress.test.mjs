// The flannel shirt, the trench coat, the jeans and the dress, and hats that keep their shape.
import assert from 'node:assert/strict';
import test from 'node:test';
import { people } from './node.mjs';
import { BODIES, SHOES, dressed, fits, tailored, walks } from './tailorCheck.mjs';
import { createHuman, wear } from '../src/character.js';

const OUTFITS = { slim: { top: { type: 'floraldress' }, bottom: { type: 'none' } }, heavy: { top: { type: 'plaidshirt' }, bottom: { type: 'bluejeans' } }, old: { inner: { type: 'boxytee', pattern: 'stripes' }, top: { type: 'trench' }, bottom: { type: 'bluejeans' } } }, made = new Map();
function person(name) { if (!made.has(name)) made.set(name, dressed(name, OUTFITS[name])); return made.get(name); }
const kinds = (actor) => tailored(actor).map((m) => m.userData.tailored).sort(), heights = (m) => { const P = m.geometry.getAttribute('position').array; let lo = Infinity, hi = -Infinity; for (let i = 1; i < P.length; i += 3) { lo = Math.min(lo, P[i]); hi = Math.max(hi, P[i]); } return [lo, hi]; };

for (const name of Object.keys(BODIES)) test(`${Object.values(OUTFITS[name]).map((o) => o.type).join(', ')} on the ${name} body: hardly stretched, seams shut`, () => {
  for (const m of tailored(person(name))) assert.ok(fits(m, 0.08) > 200, `${m.userData.tailored} has too few knots`);
});
test('a shirt and a coat come with their collars, and a dress is one garment from the shoulders to the knees', () => {
  assert.deepEqual(kinds(person('heavy')), ['bluejeans', 'plaidshirt', 'plaidshirt.collar']); assert.deepEqual(kinds(person('old')), ['bluejeans', 'boxytee', 'trench', 'trench.collar']); assert.deepEqual(kinds(person('slim')), ['floraldress']);
  const { character } = person('slim'), [lo, hi] = heights(tailored(person('slim'))[0]), { crotch } = character.coords; assert.ok(hi > character.coords.yT(0.8) && lo < crotch - 0.15 && lo > crotch * 0.4, `the dress goes from ${hi.toFixed(2)} to ${lo.toFixed(2)} m`);
});
for (const name of ['slim', 'old', 'heavy']) test(`somebody walks in a ${OUTFITS[name].top.type} on the ${name} body: no point flies off or leaves its seam`, () => walks(person(name), [0.3, 0.8], name === 'slim' ? 0.03 : 0.035)); // a little more room for a loose shirt folded under a heavy arm, and for the back of a coat between two legs that stride
test('trousers can be worn lower, and that needs new sewing', () => {
  const actor = createHuman(people, { ...BODIES.heavy, outfit: { top: { type: 'none' }, bottom: { type: 'cargotrousers' }, shoes: SHOES } }), top = () => heights(tailored(actor)[0])[1], before = top();
  wear(people, actor.character, { ...actor.character.outfit, bottom: { type: 'cargotrousers', at: 0.28 } }); assert.ok(top() < before - 0.02, `waist at ${before.toFixed(3)} m, then ${top().toFixed(3)} m`);
});
test('the brim of a hat is cut round: its edge has no teeth', () => {
  for (const type of ['fedora', 'hardhat', 'sunhat']) {
    const { character } = createHuman(people, { ...BODIES.slim, outfit: { top: { type: 'none' }, bottom: { type: 'none' }, shoes: { type: 'none' }, hat: { type } } }), hat = character.garments.find((g) => /hat/i.test(g.name)), P = hat.geometry.getAttribute('position').array; assert.ok(hat && P.every(Number.isFinite), type);
    let x = 0, z = 0; const n = P.length / 3; for (let i = 0; i < n; i++) { x += P[i * 3] / n; z += P[i * 3 + 2] / n; } const far = new Float64Array(48); for (let i = 0; i < n; i++) { const a = Math.atan2(P[i * 3] - x, P[i * 3 + 2] - z), b = Math.floor(((a / Math.PI + 2) % 2) * 24) % 48; far[b] = Math.max(far[b], Math.hypot(P[i * 3] - x, P[i * 3 + 2] - z)); }
    let bent = 0; for (let b = 0; b < 48; b++) bent = Math.max(bent, Math.abs(far[b] - (far[(b + 47) % 48] + far[(b + 1) % 48]) / 2)); assert.ok(bent < 0.004, `${type}: the edge jumps by ${(bent * 1000).toFixed(1)} mm`);
  }
});
