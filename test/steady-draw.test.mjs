// The demos must never draw with a shader that is still being compiled, and must not wait forever either.
import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { steadyDraw } from '../demo/steadyDraw.js';

function stage() {
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(), log = { drawn: 0, compiled: [] };
  let finish = null;
  const renderer = {
    shadowMap: { type: THREE.PCFSoftShadowMap },
    render() { log.drawn++; scene.traverse((o) => { if (o.material?.transparent) o.material.needsUpdate = true; }); }, // as three does in two passes
    compileAsync(shown) {
      const seen = []; shown.traverse((o) => { seen.push(o.material); if (o.material.transparent) o.material.needsUpdate = true; });
      log.compiled.push(seen); return new Promise((r) => { finish = r; });
    },
  };
  const settle = async () => { finish(); await new Promise((r) => setTimeout(r)); };
  const add = (m) => { const o = new THREE.Mesh(new THREE.BufferGeometry(), m); scene.add(o); return o; };
  return { scene, log, add, settle, renderer, draw: steadyDraw(renderer, scene, camera) };
}

test('drawing waits for new and changed materials, and only for those that show', async () => {
  const { log, add, settle, draw, renderer } = stage();
  assert.equal(renderer.shadowMap.type, THREE.PCFShadowMap);
  const skin = add(new THREE.MeshBasicMaterial()), hidden = add(new THREE.MeshBasicMaterial()); hidden.visible = false;
  assert.equal(draw(), false); assert.equal(draw(), false);
  assert.equal(log.drawn, 0); assert.deepEqual(log.compiled, [[skin.material]]);
  await settle();
  assert.equal(draw(), true);
  skin.material.needsUpdate = true;
  assert.equal(draw(), false); await settle(); assert.equal(draw(), true);
  hidden.visible = true;
  assert.equal(draw(), false); await settle(); assert.equal(draw(), true);
});

test('a see-through double-sided material does not hold the picture back forever', async () => {
  const { add, settle, draw } = stage();
  add(new THREE.MeshBasicMaterial({ transparent: true, side: THREE.DoubleSide }));
  assert.equal(draw(), false); await settle();
  for (let i = 0; i < 3; i++) assert.equal(draw(), true);
});
