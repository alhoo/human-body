// Hovering over the anatomy must leave the camera as it was: three's setViewOffset overwrites its aspect ratio.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import * as THREE from 'three';
import { people } from './node.mjs';
import { createHuman } from '../src/character.js';
import { fitAnatomy, parseAnatomy } from '../src/anatomy.js';
import { rigAnatomy } from '../src/anatomyRig.js';
import { createAnatomyView } from '../src/anatomyView.js';

test('picking a tissue aims at the pointer and keeps the proportions of the picture', () => {
  const actor = createHuman(people, { kind: 'woman', age: 35, seed: 5 });
  const buf = fs.readFileSync(new URL('../model/anatomy-female.bin', import.meta.url));
  const atlas = parseAnatomy(JSON.parse(fs.readFileSync(new URL('../model/anatomy-female.json', import.meta.url))), buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
  const inside = fitAnatomy(people, atlas, actor.character.person, { quick: true });
  const view = createAnatomyView(people, inside, rigAnatomy(people.rig, inside, actor.character.human));
  actor.character.human.root.parent.add(view.group);

  for (const aspect of [0.6, 1, 1.7]) {
    const camera = new THREE.PerspectiveCamera(20, aspect, 0.1, 40), before = camera.projectionMatrix.clone();
    const x = 0.8, y = 0.3, seen = new THREE.Vector3(x * 2 - 1, 1 - y * 2, 0.5).applyMatrix4(before.clone().invert());
    let drawn = null;
    const renderer = {
      getRenderTarget: () => null, setRenderTarget() {}, getClearColor: (c) => c, setClearColor() {}, getClearAlpha: () => 1, clear() {},
      render(_, c) { drawn = seen.clone().applyMatrix4(c.projectionMatrix); },
      readRenderTargetPixels(...a) { a.at(-1)[0] = 7; },
    };
    assert.equal(view.pick(renderer, camera, x, y), 7);
    assert.ok(Math.abs(drawn.x) <= 1.001 && Math.abs(drawn.y) <= 1.001, `the point under the pointer is outside the picked pixel at aspect ${aspect}`);
    assert.equal(camera.aspect, aspect);
    assert.deepEqual(camera.projectionMatrix.elements, before.elements);
  }
});
