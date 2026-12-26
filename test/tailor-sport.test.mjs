// Clothes to move in and knitted caps: they fit every body, stay on somebody who walks, and stay outside the skin under raised and lowered arms.
import assert from 'node:assert/strict';
import test from 'node:test';
import { people } from './node.mjs';
import { createHuman } from '../src/character.js';
import { BODIES, dressed, fits, tailored, walks } from './tailorCheck.mjs';

const SETS = [{ top: { type: 'singlet' }, bottom: { type: 'runshorts' } }, { top: { type: 'runtop' }, bottom: { type: 'tights' } }, { top: { type: 'tanktop' }, bottom: { type: 'shorttights' } }];
for (const name of ['slim', 'heavy', 'old']) test(`sportswear on a body that is ${name}`, () => {
  for (const [i, outfit] of SETS.entries()) {
    const actor = dressed(name, outfit), clothes = tailored(actor); assert.deepEqual(clothes.map((m) => m.userData.tailored).sort(), [outfit.top.type, outfit.bottom.type].sort());
    for (const m of clothes) fits(m, 0.13); if (i === ['slim', 'heavy', 'old'].indexOf(name)) walks(actor, [0.3, 0.8], name === 'slim' ? 0.03 : 0.035); // knits that are smaller than the body are meant to stretch
  }
});

test('tights fit a leg so slim that its skin has no point at some heights', () => {
  const [m] = tailored(createHuman(people, { ...BODIES.slim, bmi: 18.5, height: 1.72, outfit: { top: { type: 'none' }, bottom: { type: 'tights' }, shoes: { type: 'none' } } })); fits(m, 0.13); assert.ok(Number.isFinite(m.userData.strain.mean));
});

test('a knitted cap sits level on the head, clear of the ears, and outside the skull', () => {
  for (const [name, hair, type] of [['slim', 'bald', 'beanie'], ['heavy', 'buzz', 'beanie'], ['old', 'bob', 'bobble']]) {
    const { character: c } = createHuman(people, { ...BODIES[name], params: { hair: { style: hair } }, outfit: { shoes: { type: 'none' }, hat: { type, color: '#c89236' } } }), hats = c.garments.filter((m) => m.name === 'hat'), L = c.host.landmarks, k = L.H / 0.235; assert.equal(hats.length, type === 'bobble' ? 2 : 1);
    const P = hats[0].geometry.getAttribute('position').array, N = hats[0].geometry.getAttribute('normal').array, H = c.host.head.positions, C = [0, L.eyeY + 0.03 * k, L.center[2]]; assert.ok(P.every(Number.isFinite) && N.every(Number.isFinite)); let low = 9, high = -9; for (let i = 1; i < P.length; i += 3) { low = Math.min(low, P[i]); high = Math.max(high, P[i]); }
    assert.ok(low > L.eyeY - 0.03 * k && low < L.eyeY + 0.06 * k, `${name}: its edge is ${((low - L.eyeY) * 1000).toFixed(0)} mm from the eyes`); assert.ok(high > L.top && high < L.top + 0.05 * k, `${name}: it stands ${((high - L.top) * 1000).toFixed(0)} mm over the head`);
    const far = new Map(), key = (x, y, z) => { const th = Math.atan2(x, z), el = Math.atan2(y, Math.hypot(x, z)); return `${Math.round(th * 12)}|${Math.round(el * 12)}`; }; for (let i = 0; i < P.length; i += 3) { const q = [P[i], P[i + 1] - C[1], P[i + 2] - C[2]], id = key(...q); far.set(id, Math.max(far.get(id) ?? 0, Math.hypot(...q))); }
    let out = 0; for (let i = 0; i < H.length; i += 3) { if (c.host.head.rigid?.id?.[i / 3] >= 0 || H[i + 1] < L.eyeY + 0.07 * k) continue; const q = [H[i], H[i + 1] - C[1], H[i + 2] - C[2]], f = far.get(key(...q)); if (f !== undefined && Math.hypot(...q) > f + 0.001) out++; } assert.equal(out, 0, `${name}: ${out} points of the head stick out of the cap`);
  }
});
