// What a tailored garment must keep to, at rest and on somebody who walks. Used by tailor.test.mjs and tailor-outer.test.mjs, which run side by side.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { people } from './node.mjs';
import { createHuman } from '../src/character.js';
import { bendCharacter, loadCorrectives } from '../src/correctives.js';
import { createGait } from '../src/gait.js';

const read = (f) => fs.readFileSync(new URL(`../model/${f}`, import.meta.url)), learned = await loadCorrectives(async (f) => { const b = read(f); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); });
export const BODIES = { slim: { kind: 'woman', seed: 55, age: 25, height: 1.68, bmi: 21 }, heavy: { kind: 'man', seed: 12, age: 52, height: 1.76, bmi: 32 }, old: { kind: 'woman', seed: 9, age: 71, height: 1.6, bmi: 28 } }, SHOES = { type: 'sneakers' };
export const dressed = (name, outfit) => createHuman(people, { ...BODIES[name], outfit: { shoes: SHOES, ...outfit } }), tailored = (actor) => actor.character.garments.filter((g) => g.userData.tailored);

/** Hardly stretched, every point somewhere, seams shut. `most`: mean stretch. */
export function fits(m, most = 0.07) {
  const type = m.userData.tailored, g = m.geometry, P = g.getAttribute('position').array, W = g.getAttribute('skinWeight').array, I = g.index.array, { of, share, count } = g.userData.knots; assert.ok(P.every(Number.isFinite) && g.getAttribute('normal').array.every(Number.isFinite), `${type}: a point is nowhere`);
  assert.ok(m.userData.strain.mean < most, `${type} is stretched by ${(m.userData.strain.mean * 100).toFixed(1)} % on average`); assert.ok(I.every((i) => i < P.length / 3));
  for (let i = 0; i < W.length; i += 4) assert.ok(Math.abs(W[i] + W[i + 1] + W[i + 2] + W[i + 3] - 1) < 1e-3, `${type}: weights of a point do not add up to one`);
  const SI = g.getAttribute('skinIndex').array, at = new Map(); let apart = 0; for (let i = 0; i < P.length / 3; i++) { if (share[i * 3] !== 1) continue; const k = `${of[i * 3]}|${P[i * 3].toFixed(6)}|${P[i * 3 + 1].toFixed(6)}|${P[i * 3 + 2].toFixed(6)}`, w = `${SI.slice(i * 4, i * 4 + 4)}|${Array.from(W.slice(i * 4, i * 4 + 4), (x) => x.toFixed(4))}`; if (at.has(k) && at.get(k) !== w) apart++; at.set(k, w); } assert.equal(apart, 0, `${type}: a seam opens`); return count;
}
/** No point flies off or leaves its seam at any of `times`, in seconds of a walk. Between heavy thighs, which pull apart what lies over both, a side may grow a little more. */
export function walks(actor, times, most = 0.03) {
  const clothes = tailored(actor), { crotch } = actor.character.coords, between = (R, a) => Math.abs(R[a]) < 0.02 && Math.abs(R[a + 1] - crotch) < 0.08;
  const gait = createGait(JSON.parse(read('gait.json')), actor, { seed: 5, variation: 0 }).at(1.25), bend = bendCharacter(people, learned, actor.character);
  for (const t of times) {
    gait.pose(t); actor.root.updateMatrixWorld(true); bend.update(); const M = bend.bones;
    for (const m of clothes) {
      const g = m.geometry, P = g.getAttribute('position').array, K = g.getAttribute('skinIndex').array, W = g.getAttribute('skinWeight').array, n = P.length / 3, X = new Float32Array(P.length); for (let i = 0; i < n; i++) for (let k = i * 4; k < i * 4 + 4; k++) for (let r = 0, q = K[k] * 12; r < 3 && W[k]; r++) X[i * 3 + r] += W[k] * (M[q + r * 4] * P[i * 3] + M[q + r * 4 + 1] * P[i * 3 + 1] + M[q + r * 4 + 2] * P[i * 3 + 2] + M[q + r * 4 + 3]);
      const I = g.index.array, R = m.userData.atRest; let worst = 0; for (let f = 0; f < I.length; f += 3) for (let e = 0; e < 3; e++) { const a = I[f + e] * 3, b = I[f + ((e + 1) % 3)] * 3; worst = Math.max(worst, (between(R, a) && between(R, b) ? -0.01 : 0) + Math.hypot(X[a] - X[b], X[a + 1] - X[b + 1], X[a + 2] - X[b + 2]) - Math.hypot(R[a] - R[b], R[a + 1] - R[b + 1], R[a + 2] - R[b + 2])); } assert.ok(worst < most, `${m.userData.tailored} at ${t} s: a side grew by ${(worst * 1000).toFixed(0)} mm`);
      const { of, share } = g.userData.knots, at = new Map(); let gap = 0; for (let i = 0; i < n; i++) { if (share[i * 3] !== 1) continue; const k = `${of[i * 3]}|${R[i * 3].toFixed(6)}|${R[i * 3 + 1].toFixed(6)}|${R[i * 3 + 2].toFixed(6)}`, j = at.get(k); if (j === undefined) at.set(k, i); else gap = Math.max(gap, Math.hypot(X[i * 3] - X[j * 3], X[i * 3 + 1] - X[j * 3 + 1], X[i * 3 + 2] - X[j * 3 + 2])); } assert.ok(gap < 5e-4, `${m.userData.tailored} at ${t} s: a seam gapes ${(gap * 1000).toFixed(2)} mm`);
    }
  }
}
