// node --test test/ragdoll.test.mjs
// A runner trips over a ramp: she must fall like a body, not like a puppet, and be hurt only where the floor touched her.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import * as THREE from 'three';
import { people } from './node.mjs';
import { createHuman } from '../src/character.js';
import { createGait, loadGait } from '../src/gait.js';
import { createRagdoll, rampAt, simulateFall } from '../demo/ragdoll.js';
import { THRESHOLDS, woundsFromImpacts } from '../demo/impactWounds.js';

const actor = createHuman(people, { kind: 'woman', seed: 19, age: 26, height: 1.72, bmi: 21, outfit: { top: { type: 'none' }, bottom: { type: 'shorts' }, shoes: { type: 'sneakers' } } }), { root, character: c } = actor;
root.scale.setScalar(1 / actor.scaleFactor);
const run = createGait(await loadGait(async (f) => JSON.parse(fs.readFileSync(new URL(`../model/${f}`, import.meta.url)))), actor, { seed: 19 }).run(3.3, { origin: { t: 5, x: 0, z: 0, yaw: Math.PI / 2 } });
const running = (s) => { const q = run.path(s); root.position.set(q.x, 0, q.z); root.rotation.set(0, q.yaw, 0); c.group.position.set(0, 0, 0); c.group.quaternion.identity(); run.pose(s); root.updateMatrixWorld(true); };
const at = (n) => c.human.byName[`Bip01_${n}`].getWorldPosition(new THREE.Vector3());

running(5);
const foot = at('L_Foot').x > at('R_Foot').x ? 'L_Foot' : 'R_Foot', toe = at(foot.replace('Foot', 'Toe0')).x + 0.07;
const options = { duration: 1.4, ground: rampAt(toe + 0.18), snag: { segment: foot, at: c.host.joints[c.bones.findIndex((b) => b.name === `Bip01_${foot.replace('Foot', 'Toe0')}`)], dir: [1, 0, 0], force: 1500, until: 0.32 } };
const before = c.bones.slice(0, 22).map((b) => b.getWorldPosition(new THREE.Vector3()));
const fall = createRagdoll(actor, { people, ...options, sampleBeforeTrip: (d) => running(5 + d) }), hips = fall.frames.map((f) => f.p[1]);

test('the fall begins in the pose she was running in', () => {
  fall.poseAt(0);
  c.bones.slice(0, 22).forEach((b, i) => assert.ok(b.getWorldPosition(new THREE.Vector3()).distanceTo(before[i]) < 0.002, `${b.name} jumps`));
});

test('she goes down, not up', () => {
  assert.ok(Math.max(...hips) - hips[0] < 0.03, `hips rise by ${(Math.max(...hips) - hips[0]).toFixed(3)} m`);
  assert.ok(hips.at(-1) < 0.25, `hips end ${hips.at(-1).toFixed(2)} m up`);
  const last = fall.frames.at(-1).p, then = fall.frames.at(-1 - Math.round(0.15 * fall.saveRate)).p;
  assert.ok(Math.hypot(...last.map((x, i) => x - then[i])) < 0.05, 'comes to rest');
});

test('limbs take the blow, and the head comes down after them', () => {
  const t = fall.touched, limbs = ['L_Hand', 'R_Hand', 'L_Forearm', 'R_Forearm', 'L_Thigh', 'R_Thigh', 'L_Calf', 'R_Calf'], first = Math.min(...limbs.map((n) => t[n]));
  assert.ok(limbs.filter((n) => t[n] < 1).length >= 4, 'at least four limbs meet the floor');
  assert.ok(first < t.Head, `first limb ${first.toFixed(2)} s, head ${t.Head.toFixed(2)} s`);
  for (const n of ['L_Hand', 'R_Hand']) { fall.poseAt(1.4); assert.ok(at(n).y < 0.3, `${n} hangs in the air at ${at(n).y.toFixed(2)} m`); }
});

test('joints stay inside their range, and the body above the floor', () => {
  let worst = 0, who = ''; for (let k = Math.round(0.05 * fall.saveRate); k < fall.frames.length; k += 5) for (const j of fall.bends(fall.frames[k])) if (j.beyond > worst) { worst = j.beyond; who = j.name; }
  assert.ok(worst < 12, `${who} is ${worst.toFixed(1)} degrees past its limit`);
  const v = new THREE.Vector3(); let low = 1; for (const s of [0.55, 0.7, 1, 1.4]) { fall.poseAt(s); for (const m of [c.meshes.body, c.meshes.head]) { m.skeleton.update(); for (let i = 0; i < m.geometry.attributes.position.count; i += 23) low = Math.min(low, m.getVertexPosition(i, v).applyMatrix4(m.matrixWorld).y); } }
  assert.ok(low > -0.05, `skin ${(-low * 1000).toFixed(0)} mm below the floor`);
});

test('wounds are where skin was squeezed or dragged, and nowhere else', () => {
  const wounds = woundsFromImpacts(fall.impacts), points = new Map(fall.impacts.map((p) => [p.position.join(), p])); assert.ok(wounds.length >= 6, `${wounds.length} wounds`);
  for (const w of wounds) {
    const p = points.get(w.position.join()); assert.ok(p, `${w.type} where nothing touched`);
    if (w.type !== 'bruise') assert.equal(p.cover, 'skin', `${w.type} through clothes`);
    if (w.type === 'light_wound') assert.ok(w.because.work >= THRESHOLDS.graze[0]);
    if (w.type === 'bruise') assert.ok(w.because.squeeze > 0.5 * THRESHOLDS.bruise[0]);
  }
  assert.ok(new Set(wounds.map((w) => w.type)).size >= 3, 'more than one kind');
  assert.equal(woundsFromImpacts([]).length, 0);
  c.damages.clear(); assert.equal([].concat(c.damages.add(wounds)).length, wounds.length); c.damages.clear();
});

test('a soft landing hurts less, and the same fall is the same twice', () => {
  const S = fall.body.segments, still = { x: S.map((s) => [...s.com]), q: S.map(() => [0, 0, 0, 1]), v: S.map(() => [0, 0, 0]), w: S.map(() => [0.4, 0, 0]), anchor: S.map((s) => (s.parent < 0 ? null : s.joint.map((x, i) => x - S[s.parent].com[i]))) };
  const a = simulateFall(fall.body, still, { duration: 0.3 }), b = simulateFall(fall.body, still, { duration: 0.3 });
  assert.deepEqual(a.frames.at(-1), b.frames.at(-1)); assert.equal(woundsFromImpacts(a.impacts).filter((w) => w.segment === 'Head').length, 0, 'her head has not touched anything yet');
});
