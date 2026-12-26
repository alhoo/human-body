// The controller's world: distances, ways out and rays.
import assert from 'node:assert/strict';
import test from 'node:test';
import { createWorld } from '../src/controller/world.js';

const near = (a, b, within = 1e-4, what) => assert.ok(Math.abs(a - b) <= within, `${what ?? ''} ${a} is not ${b}`);

test('an empty world is a floor', () => {
  const w = createWorld({ floor: 0.2 });
  near(w.distance([3, 1.2, -4]), 1);
  near(w.distance([0, 0, 0]), -0.2);
  assert.deepEqual(w.nearest([1, 2, 1]).normal.map((v) => Math.round(v)), [0, 1, 0]);
  near(w.raycast([0, 1, 0], [0, -1, 0]).distance, 0.8, 1e-3);
  assert.equal(w.raycast([0, 1, 0], [0, 1, 0]), null);
});

test('each solid is measured from its skin, inside and out', () => {
  const w = createWorld({ floor: -10 });
  w.box({ center: [0, 0, 0], half: [1, 0.5, 0.25] });
  near(w.distance([2, 0, 0]), 1);
  near(w.distance([0, 0, 0]), -0.25);
  near(w.distance([2, 1.5, 0]), Math.SQRT2);
  w.clear();
  w.sphere({ center: [0, 0, 0], radius: 1 });
  near(w.distance([0, 3, 0]), 2);
  w.clear();
  w.capsule({ a: [0, 0, 0], b: [0, 1, 0], radius: 0.1 });
  near(w.distance([1, 0.5, 0]), 0.9);
  near(w.distance([0, 2, 0]), 0.9);
  w.clear();
  w.cylinder({ center: [0, 1, 0], radius: 0.5, height: 2 });
  near(w.distance([1.5, 1, 0]), 1);
  near(w.distance([0, 3, 0]), 1);
});

test('a turned box is turned, and the way out of it is square to its face', () => {
  const w = createWorld({ floor: -10 });
  const fence = w.box({ name: 'fence', center: [0, 0, 0], half: [1, 1, 0.1], yaw: Math.PI / 2 }); // now thin along x
  const hit = w.raycast([2, 0, 0.5], [-1, 0, 0]);
  near(hit.distance, 1.9, 1e-3);
  assert.equal(hit.shape, fence);
  near(hit.normal[0], 1);
  const spot = w.nearest([0.4, 0, 0]);
  near(spot.distance, 0.3);
  near(spot.point[0], 0.1);
});
