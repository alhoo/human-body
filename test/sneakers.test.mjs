// Standalone sneaker topology, sole lift, C^2 last, and level pant-cuff tests for human-body.
// node --test test/sneakers.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { BONE } from '../src/vendor/bases.js';
import { people } from './node.mjs';
import { buildHuman } from '../src/character.js';

test('standalone human-body sneakers have all 7 clean components and exact sole lift', () => {
  const footBones = new Set([BONE.Bip01_L_Foot, BONE.Bip01_L_Toe0, BONE.Bip01_R_Foot, BONE.Bip01_R_Toe0]);
  for (const [label, opts] of [
    ['woman jeans+sneakers', { kind: 'woman', seed: 3, outfit: { top: { type: 'tee' }, bottom: { type: 'jeans' }, shoes: { type: 'sneakers', color: '#e9e6df', sole: '#f2efe8' } } }],
    ['man trousers+sneakers', { kind: 'man', seed: 4, outfit: { top: { type: 'longsleeve' }, bottom: { type: 'trousers' }, shoes: { type: 'sneakers', color: '#30343a', sole: '#e8e4da' } } }],
  ]) {
    const c = buildHuman(people, opts);
    const shoes = c.garments.find((m) => m.name === 'shoes');
    assert.ok(shoes && shoes.isSkinnedMesh, `${label}: missing shoes`);
    const g = shoes.geometry;
    const pos = g.getAttribute('position'), prt = g.getAttribute('part'), si = g.getAttribute('skinIndex'), sw = g.getAttribute('skinWeight');
    const idx = g.index.array;
    for (let t = 0; t < idx.length; t += 3) {
      assert.equal(prt.getX(idx[t]), prt.getX(idx[t + 1]), `${label}: mixed part ids`);
      assert.equal(prt.getX(idx[t + 1]), prt.getX(idx[t + 2]), `${label}: mixed part ids`);
    }
    const seen = new Set();
    let minY = Infinity;
    for (let i = 0; i < pos.count; i++) {
      minY = Math.min(minY, pos.getY(i));
      seen.add(prt.getX(i));
    }
    assert.deepEqual([...seen].sort((a, b) => a - b), [0, 1, 2, 3, 4, 5, 6]);
    assert.ok(Math.abs(minY + c.lift) < 5e-5, `${label}: sole bottom ${minY} + lift ${c.lift} != 0`);
    for (let i = 0; i < pos.count; i++) {
      if (pos.getY(i) - minY <= 0.045) {
        for (let k = 0; k < 4; k++) {
          if (sw.getComponent(i, k) > 1e-6) assert.ok(footBones.has(si.getComponent(i, k)));
        }
      }
    }
    c.dispose();
  }
});
