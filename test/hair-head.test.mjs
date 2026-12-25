// node --test hair-head.test.mjs      Moving hair on a whole person, with the flesh of the joints under it
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import * as THREE from 'three';
import { people } from './node.mjs';
import { createHuman } from '../src/character.js';
import { createHairMotion } from '../src/hairMotion.js';
import { bendCharacter, loadCorrectives } from '../src/correctives.js';

const learned = await loadCorrectives(async (f) => { const b = fs.readFileSync(new URL(`../model/${f}`, import.meta.url)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); });
for (const style of ['long', 'bob']) test(`${style} hair stays out of the skin and keeps its length while the head shakes and the arms rise`, () => {
  const actor = createHuman(people, { seed: 55, kind: 'woman', age: 34, bmi: 24, params: { hair: { style, color: '#1d1512' } } }), c = actor.character; actor.root.scale.setScalar(1 / actor.scaleFactor); actor.root.updateMatrixWorld(true); actor.sync(); actor.root.updateMatrixWorld(true);
  const { byName } = c.human, bend = bendCharacter(people, learned, c).update({ rounds: 2 }), hair = createHairMotion(people, c, { guides: 160, exact: true, skin: (out, n) => bend.world(out, n) }), arms = ['L', 'R'].map((s) => [byName[`Bip01_${s}_UpperArm`], byName[`Bip01_${s}_UpperArm`].quaternion.clone(), s === 'L' ? 1 : -1]), turn = new THREE.Quaternion(), E = new THREE.Euler();
  hair.settle(0.5); let deepest = 0, stretch = 0; const { strands: S } = hair, long = Array.from({ length: S.count }, (_, s) => s).filter((s) => S.h[s] * (S.n - 1) > 0.1);
  for (let i = 0; i < 90; i++) {
    const on = Math.min(1, i / 15), a = 0.9 * Math.sin((i / 60) * Math.PI * 2 * 0.9) * on; byName.Bip01_Head.quaternion.setFromEuler(E.set(0.2 * Math.sin(i / 14) * on, a * 0.5, 0)); byName.Bip01_Neck.quaternion.setFromEuler(E.set(0, a * 0.5, 0)); for (const [b, q, s] of arms) b.quaternion.copy(q).premultiply(turn.setFromAxisAngle(new THREE.Vector3(0, 0, 1), s * 0.9 * Math.min(1, i / 60)));
    actor.root.updateMatrixWorld(true); c.human.solve?.(); bend.update({ rounds: 2 }); hair.update(1 / 60, { draw: i % 10 === 9 }); deepest = Math.max(deepest, hair.stats.deepest); for (const s of long) { let l = 0; for (let k = 2; k < S.n; k++) l += S.length(S.x, s, k); stretch = Math.max(stretch, Math.abs(l / (S.h[s] * (S.n - 2)) - 1)); }
  }
  console.log(style, 'deepest', deepest.toFixed(2), 'mm, stretch', (stretch * 100).toFixed(2), '%'); assert.ok(long.length > 40, `${long.length} long strands`); assert.ok(S.x.every(Number.isFinite)); assert.ok(deepest < 3); assert.ok(stretch < 0.012);
});
