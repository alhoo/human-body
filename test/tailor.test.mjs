// Tailored clothes: patterns that close, cloth that keeps its lengths, seams that stay shut, on slim, heavy and old bodies and when they move.
import assert from 'node:assert/strict';
import test from 'node:test';
import { people } from './node.mjs';
import { BODIES, SHOES, dressed, fits, tailored, walks } from './tailorCheck.mjs';
import { wear } from '../src/character.js';
import { along, curve, cut, line } from '../src/tailor/cut.js';
import { createNet, createSurface, settle, strain } from '../src/tailor/drape.js';

const OUTFITS = { slim: ['croptop', 'pleatedmini'], heavy: ['boxytee', 'cargoshorts'], old: ['boxytee', 'sweatpants'] }, made = new Map();
function person(name) { if (!made.has(name)) made.set(name, dressed(name, { top: { type: OUTFITS[name][0] }, bottom: { type: OUTFITS[name][1] } })); return made.get(name); }
const square = { name: 'a', edges: [['low', line([0, 0], [0.3, 0])], ['right', line([0.3, 0], [0.3, 0.3])], ['high', line([0.3, 0.3], [0, 0.3])], ['left', line([0, 0.3], [0, 0])]] };

test('a cut piece is covered once, and edges sewn together share their points whatever their lengths', () => {
  const long = { name: 'b', edges: [['low', line([0, 0], [0.36, 0])], ['right', curve([0.36, 0], [0.4, 0.1], [0.34, 0.2], [0.36, 0.3])], ['high', line([0.36, 0.3], [0, 0.3])], ['left', line([0, 0.3], [0, 0])]] }, g = cut([square, long], [[['a', 'high'], ['b', 'low'], true]], 0.02);
  const area = (piece) => { let s = 0; for (let t = 0; t < g.faces.length; t += 3) { const [a, b, c] = [0, 1, 2].map((k) => g.faces[t + k]); if (g.piece[a] === piece) s += ((g.flat[b * 2] - g.flat[a * 2]) * (g.flat[c * 2 + 1] - g.flat[a * 2 + 1]) - (g.flat[b * 2 + 1] - g.flat[a * 2 + 1]) * (g.flat[c * 2] - g.flat[a * 2])) / 2; } return s; };
  assert.ok(Math.abs(area(0) - 0.09) < 1e-5, `area ${area(0)}`); assert.deepEqual(g.edge('a', 'high').map((i) => g.sewn[i]), g.edge('b', 'low').map((i) => g.sewn[i]).reverse()); assert.equal(along(square.edges[0][1], 7).length, 8);
});
test('hanging cloth keeps its lengths, and cloth with no weight stays as it is', () => {
  const g = cut([square], [], 0.02), lay = () => { const X = new Float64Array(g.knots * 3); for (let i = 0; i < g.piece.length; i++) { X[g.sewn[i] * 3] = g.flat[i * 2]; X[g.sewn[i] * 3 + 1] = g.flat[i * 2 + 1]; } return X; }, net = createNet(g, { stiff: () => 3e-5, weight: () => 0.25 }), nowhere = createSurface(new Float32Array(0), new Float32Array(0)), top = new Set(g.edge('a', 'high').map((i) => g.sewn[i]));
  const still = settle(net, lay(), nowhere, { steps: 200, gravity: 0 }), from = lay(); assert.ok(still.every((x, i) => Math.abs(x - from[i]) < 1e-3)); const s = strain(net, settle(net, lay(), nowhere, { steps: 300, held: (k) => !top.has(k) })); assert.ok(s.mean < 0.02, `stretched by ${s.mean}`);
});
for (const name of Object.keys(BODIES)) test(`clothes for the ${name} body fit: hardly stretched, outside the skin, seams shut`, () => {
  const { character } = person(name), clothes = tailored({ character }); assert.deepEqual(clothes.map((g) => g.userData.tailored).sort(), [...OUTFITS[name]].sort());
  for (const m of clothes) {
    assert.ok(fits(m, m.userData.tailored === 'croptop' ? 0.14 : 0.07) > 1500);
  }
});
test('trousers and shorts sit at the waist and a skirt covers the hips', () => {
  for (const name of Object.keys(BODIES)) { const { character } = person(name), m = tailored({ character }).find((g) => g.name !== 'top'), P = m.geometry.getAttribute('position').array, c = character.coords; let hi = -Infinity, lo = Infinity; for (let i = 1; i < P.length; i += 3) { hi = Math.max(hi, P[i]); lo = Math.min(lo, P[i]); } assert.ok(hi > c.yT(0.28) && hi < c.yT(0.5), `${m.userData.tailored}: upper edge at ${hi.toFixed(2)} m`); assert.ok(lo < c.crotch - 0.03, `${m.userData.tailored} ends at ${lo.toFixed(2)} m, above the crotch`); }
});
test('somebody walks and the cloth goes along: no point flies off, sinks into the skin, or leaves its seam', () => {
  walks(person('slim'), [0.2, 0.55, 0.9]);
});
test('another colour needs no new sewing, and what is taken off frees its texture', () => {
  const { character } = person('old'), before = tailored({ character }), [top] = before.filter((g) => g.name === 'top'); let freed = 0; top.material.userData.sheet.addEventListener('dispose', () => { freed++; }); const outfit = character.outfit;
  wear(people, character, { ...outfit, top: { ...outfit.top, color: '#224488' } }); const now = tailored({ character }).find((g) => g.name === 'top'); assert.equal(now.material.userData.uniforms.uCloth.value.getHexString(), '224488'); assert.equal(now.material.userData.sheet, top.material.userData.sheet); assert.equal(freed, 1);
});
test('worn over tailored trousers, an ordinary hoodie lies outside them', () => {
  const { character } = person('slim'); wear(people, character, { top: { type: 'hoodie', color: '#777777' }, bottom: { type: 'cargotrousers' }, shoes: SHOES }); const top = character.garments.find((g) => g.name === 'top').geometry.getAttribute('position'), under = character.garments.find((g) => g.userData.tailored).userData.draped, on = createSurface(under.P, under.N, 0), plane = new Float64Array(5); let lo = Infinity; for (let i = 0; i < top.count; i++) lo = Math.min(lo, top.getY(i)); let count = 0, inside = 0;
  for (let i = 0; i < top.count; i++) { if (Math.abs(top.getX(i)) > 0.24 || top.getY(i) > lo + 0.12) continue; on.plane(top.getX(i), top.getY(i), top.getZ(i), plane, 0); if (!plane[4]) continue; count++; if (plane[0] * top.getX(i) + plane[1] * top.getY(i) + plane[2] * top.getZ(i) < plane[3] - 0.002) inside++; } assert.ok(count > 200 && inside / count < 0.03, `${inside} of ${count} points of the hoodie lie inside the trousers`);
});
