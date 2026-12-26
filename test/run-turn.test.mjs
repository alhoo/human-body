// Standalone running, curved-path turning, shin-clearance, and live C^1 steering splice tests.
// node --test test/run-turn.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { BONE } from '../src/vendor/bases.js';
import { people } from './node.mjs';
import { createGait } from '../src/gait.js';
import { ANGLES } from '../src/gaitAngles.js';
import { BARE, balance, gaitModel, measure, person, soles } from './gaitCheck.mjs';

const DRESSED = { top: { type: 'longsleeve' }, bottom: { type: 'jeans' }, shoes: { type: 'sneakers' } };

function segDist(a, b, c, d) {
  const u = b.clone().sub(a), v = d.clone().sub(c), w = a.clone().sub(c);
  const aa = u.dot(u), bb = u.dot(v), cc = v.dot(v), dd = u.dot(w), ee = v.dot(w);
  const det = aa * cc - bb * bb;
  let s = 0, t = 0;
  if (det > 1e-8) { s = (bb * ee - cc * dd) / det; t = (aa * ee - bb * dd) / det; }
  s = Math.max(0, Math.min(1, s));
  t = Math.max(0, Math.min(1, (bb * s + ee) / Math.max(1e-8, cc)));
  s = Math.max(0, Math.min(1, (bb * t - dd) / Math.max(1e-8, aa)));
  return a.clone().addScaledVector(u, s).distanceTo(c.clone().addScaledVector(v, t));
}

test('running has aerial flight, zero-slip contact, low mid-flight GRF, and human joint bands', () => {
  const cohort = [
    ['woman of 34', { kind: 'woman', seed: 3, age: 34, bmi: 24 }, BARE],
    ['man of 34', { kind: 'man', seed: 4, age: 34, bmi: 25 }, DRESSED],
    ['heavy woman', { kind: 'woman', seed: 8, age: 45, bmi: 38 }, BARE],
  ];
  for (const [label, who, outfit] of cohort) {
    const actor = person(people, who, outfit);
    const pts = soles(actor);
    const gait = createGait(gaitModel, actor);
    const even = createGait(gaitModel, actor, { variation: 0 });
    for (const speed of [2.2, 3.2, 4.2]) {
      const wEven = even.run(speed);
      const m = measure(actor, gait.run(speed), speed, { strides: 2, points: pts });
      const b = balance(actor, even, wEven, { points: pts });
      const share = m.inside.reduce((p, q) => p + q, 0) / ANGLES.length;
      const down = wEven.solution.down;
      const halfAir = (0.5 - down) * 0.35;
      const mid = 0.5 * (down + 0.5);
      const midFlight = wEven.solution.lift.filter((_, i) => {
        const p = (i / 64) % 0.5;
        return Math.abs(p - mid) <= Math.max(halfAir, 0.025);
      });
      const mfMin = midFlight.length ? Math.min(...midFlight) : 0;
      const mfMax = midFlight.length ? Math.max(...midFlight) : 0;
      assert.ok(m.slip <= 5, `${label} @ ${speed}: slip ${m.slip.toFixed(2)} mm`);
      assert.ok(m.floor <= 1, `${label} @ ${speed}: floor ${m.floor.toFixed(2)} mm`);
      assert.ok(m.flight > 0.05, `${label} @ ${speed}: missing aerial flight (${m.flight.toFixed(3)})`);
      assert.ok(share >= 0.88, `${label} @ ${speed}: angles in band ${(100 * share).toFixed(1)}%`);
      assert.ok(mfMin > -0.25 && mfMin < 0.10 && mfMax < 0.45, `${label} @ ${speed}: mid-flight solver GRF [${mfMin.toFixed(2)}, ${mfMax.toFixed(2)}]`);
      assert.ok(b.within >= 0.5, `${label} @ ${speed}: stance ZMP within ${(100 * b.within).toFixed(1)}%`);
    }
  }
});

test('tight curved turns avoid shin-through-shin intersection and keep planted soles locked', () => {
  const actor = person(people, { kind: 'man', seed: 4, age: 34, bmi: 25 }, DRESSED);
  const gait = createGait(gaitModel, actor);
  const p0 = new THREE.Vector3(), p1 = new THREE.Vector3(), q0 = new THREE.Vector3(), q1 = new THREE.Vector3();
  const invRoot = new THREE.Matrix4();
  for (const [mode, speed, turn] of [['walk', 0.6, 1.05], ['run', 4.6, 1.05], ['run', 4.6, -1.05]]) {
    actor.root.position.set(0, 0, 0);
    actor.root.rotation.set(0, 0, 0);
    actor.root.updateMatrixWorld(true);
    const mover = mode === 'run' ? gait.run(speed, { turn }) : gait.walk(speed, { turn });
    const m = measure(actor, mover, speed, { strides: 4 });
    assert.ok(m.slip <= 5, `${mode} ${speed} turn ${turn}: slip ${m.slip.toFixed(2)} mm`);
    assert.ok(m.floor <= 1, `${mode} ${speed} turn ${turn}: floor ${m.floor.toFixed(2)} mm`);
    let minShin = Infinity;
    let minLatGap = Infinity;
    for (let i = 0; i < 120; i++) {
      mover.pose(i * 0.04, { moveRoot: true });
      actor.root.updateMatrixWorld(true);
      actor.character.bones[BONE.Bip01_R_Calf].getWorldPosition(p0);
      actor.character.bones[BONE.Bip01_R_Foot].getWorldPosition(p1);
      actor.character.bones[BONE.Bip01_L_Calf].getWorldPosition(q0);
      actor.character.bones[BONE.Bip01_L_Foot].getWorldPosition(q1);
      minShin = Math.min(minShin, segDist(p0, p1, q0, q1));
      invRoot.copy(actor.root.matrixWorld).invert();
      minLatGap = Math.min(minLatGap, q1.clone().applyMatrix4(invRoot).x - p1.clone().applyMatrix4(invRoot).x);
    }
    assert.ok(minShin >= 0.06, `${mode} ${speed} turn ${turn}: minShin ${(minShin * 1000).toFixed(1)} mm < 60 mm`);
    assert.ok(minLatGap > 0.015, `${mode} ${speed} turn ${turn}: minLatGap ${(minLatGap * 1000).toFixed(1)} mm <= 15 mm`);
  }
});

test('live mid-stride steering change splices C^1-continuously without teleporting planted soles', () => {
  const actor = person(people, { kind: 'woman', seed: 3, age: 34, bmi: 24 }, DRESSED);
  const gait = createGait(gaitModel, actor);
  const mover = gait.walk(1.3, { turn: 0 });
  mover.pose(8.15, { turn: 0, moveRoot: true });
  const beforePos = mover.path(8.15);
  const standSide = mover.stands(8.15, 'R') ? 'R' : 'L';
  const bone = actor.character.bones[BONE[`Bip01_${standSide}_Foot`]];
  const footBefore = bone.getWorldPosition(new THREE.Vector3());

  mover.pose(8.167, { turn: 0.52, moveRoot: true });
  const afterPos = mover.path(8.167);
  const footAfter = bone.getWorldPosition(new THREE.Vector3());
  assert.ok(Math.hypot(afterPos.x - beforePos.x, afterPos.z - beforePos.z) < 0.04, 'path jumped on live turn splice');
  assert.ok(Math.abs(afterPos.yaw - beforePos.yaw) < 0.02, 'yaw jumped on live turn splice');
  assert.ok(footBefore.distanceTo(footAfter) < 0.004, `planted foot jumped ${(footBefore.distanceTo(footAfter) * 1000).toFixed(2)} mm`);
});
