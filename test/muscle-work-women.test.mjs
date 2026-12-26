// What the muscles of women do in a walk and a squat (see muscleWork.mjs), and what holds for every body.
import test from 'node:test';
import assert from 'node:assert/strict';
import { gaitModel } from './gaitCheck.mjs';
import { checkBody, made } from './muscleWork.mjs';
import { createGait } from '../src/gait.js';
import { CHANNELS, MUSCLES, MUSCLE_NAMES, SPLIT, muscleForces, strandAt } from '../src/muscleForce.js';

const bodies = [0, 2].map(made); bodies.forEach(checkBody);

test('efforts are shares of a strength, run on smoothly and repeat', () => {
  const { actor, inside } = bodies[0], walk = createGait(gaitModel, actor, { variation: 0 }).at(1.3), force = muscleForces(actor, inside, walk), dt = 0.005;
  assert.ok(force.levels.every((x) => x >= 0 && x <= 1.0001));
  let jump = 0; for (let t = 0; t < walk.period; t += dt) { const a = force.at(t), b = force.at(t + dt); for (let c = 0; c < CHANNELS; c++) jump = Math.max(jump, Math.abs(a[c] - b[c])); }
  assert.ok(jump < 0.12, `an effort jumps by ${(jump * 100).toFixed(0)}% in 5 ms`);
  const a = force.at(0.2), b = force.at(0.2 + 3 * walk.period); for (let c = 0; c < CHANNELS; c++) assert.ok(Math.abs(a[c] - b[c]) < 1e-3);
});

test('every muscle has a place in the anatomy, and broad ones are parted without a seam', () => {
  const names = new Set(bodies[0].inside.tissues.map((t) => t.name));
  for (const m of MUSCLE_NAMES) for (const t of MUSCLES[m].of ?? [m]) assert.ok(names.has(t), `${m}: the anatomy has no ${t}`);
  for (const t of Object.keys(SPLIT)) { const share = (u) => { const [a, b, x] = strandAt(t, u), w = {}; w[a] = (w[a] ?? 0) + 1 - x; w[b] = (w[b] ?? 0) + x; return w; }; let last = share(0); for (let u = 0; u <= 1; u += 0.01) { const now = share(u); for (const k of new Set([...Object.keys(last), ...Object.keys(now)])) assert.ok(Math.abs((now[k] ?? 0) - (last[k] ?? 0)) < 0.2, `${t} at ${u.toFixed(2)}`); last = now; } }
});
