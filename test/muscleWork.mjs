// Joint loads and muscle forces of a walk and a squat, against what gait laboratories measure: how hard the feet push, when in a stride each
// muscle works, and that the muscles together turn every joint as the movement needs.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { people } from './node.mjs';
import { CAST, gaitModel, person, soles } from './gaitCheck.mjs';
import { fitAnatomy, parseAnatomy } from '../src/anatomy.js';
import { createGait } from '../src/gait.js';
import { GRAVITY, jointLoads } from '../src/jointLoads.js';
import { MUSCLE_NAMES, channelOf, muscleForces } from '../src/muscleForce.js';
import { createSquat } from '../src/squat.js';

const atlas = {};
export function made(i) {
  const [name, who] = CAST[i], actor = person(people, who), sex = who.kind === 'man' ? 'male' : 'female';
  if (!atlas[sex]) { const buf = fs.readFileSync(new URL(`../model/anatomy-${sex}.bin`, import.meta.url)); atlas[sex] = parseAnatomy(JSON.parse(fs.readFileSync(new URL(`../model/anatomy-${sex}.json`, import.meta.url))), buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength)); }
  return { name, actor, inside: fitAnatomy(people, atlas[sex], actor.character.person, { quick: true }) };
}
const mean = (x) => x.reduce((a, b) => a + b, 0) / x.length, up = (f) => f[1];

/** All checks of one body of the cast. */
export function checkBody(body) {
  const { name, actor, inside } = body;
  test(`${name}, walking: feet and joints carry what they do in a gait laboratory`, () => {
    const walk = createGait(gaitModel, actor, { variation: 0 }).at(1.3), L = jointLoads(actor, walk), weight = L.kg * GRAVITY;
    const both = L.ground.L.map((f, i) => (up(f) + up(L.ground.R[i])) / weight);
    assert.ok(Math.abs(mean(both) - 1) < 0.01, `the feet carry ${mean(both).toFixed(3)} of the weight over a stride`);
    for (const s of 'LR') {
      const most = Math.max(...L.ground[s].map(up)) / weight; assert.ok(most > 1 && most < 1.35, `foot ${s} presses with up to ${most.toFixed(2)} x body weight`);
      assert.ok(Math.min(...L.ground[s].map(up)) > -1e-6, `foot ${s} pulls at the floor`);
      const ankle = L.moments[`${s}_Foot`].map((m) => m[0] / L.kg), push = Math.max(...ankle); assert.ok(push > 1.1 && push < 2, `ankle ${s} pushes with ${push.toFixed(2)} Nm/kg`);
    }
    // in body weight, and body weight x metre: the trunk of the recorded walk sways a little more than the feet can account for, most in the man of 34
    assert.ok(L.missing.force < 0.01 && L.missing.moment < 0.05, `not explained by the feet: ${L.missing.force.toFixed(3)}, ${L.missing.moment.toFixed(3)}`);
  });

  test(`${name}, walking: each muscle works at its time of the stride`, () => {
    const walk = createGait(gaitModel, actor, { variation: 0 }).at(1.3), force = muscleForces(actor, inside, walk), n = 100;
    for (const w of force.ways) assert.ok(force.undone[w] < 1.5, `${w}: ${force.undone[w].toFixed(1)} Nm left undone`);
    for (const s of 'LR') {
      const shift = walk.phase(0, s), curve = (m) => Array.from({ length: n }, (_, i) => force.at((((i / n - shift) % 1) + 1) % 1 * walk.period)[channelOf(m, s)]);
      const over = (m, from, to) => { const c = curve(m); return mean(Array.from({ length: Math.round((to - from) * n) }, (_, i) => c[(Math.round(from * n) + i + n) % n])); }; // 0: the heel lands, about 0.62: the toes leave
      const more = (m, [a, b], [c, d], times, what) => { const x = over(m, a, b), y = over(m, c, d); assert.ok(x > y * times, `${m} ${s}: ${(x * 100).toFixed(1)}% ${what}, against ${(y * 100).toFixed(1)}%`); };
      more('gastrocnemius', [0.35, 0.55], [0.65, 1], 5, 'at push-off');
      more('soleus', [0.3, 0.55], [0.65, 1], 5, 'at push-off');
      more('tibialis anterior', [0.02, 0.13], [0.25, 0.55], 5, 'while the foot is let down');
      more('tibialis anterior', [0.64, 0.8], [0.25, 0.5], 2, 'while the foot swings');
      more('vastus', [0.05, 0.2], [0.65, 0.9], 3, 'while the knee takes the weight');
      more('gluteus medius', [0.08, 0.5], [0.65, 0.9], 3, 'on one leg');
      more('hamstrings', [0.88, 1.15], [0.4, 0.75], 2, 'around landing');
      more('iliopsoas', [0.48, 0.75], [0.85, 1.15], 3, 'around toe-off');
    }
  });

  test(`${name}: a squat stays balanced over the whole feet and loads both sides alike`, () => {
    const feet = soles(actor), squat = createSquat(actor), L = jointLoads(actor, squat), weight = L.kg * GRAVITY, at = (p) => Math.round(p * L.frames) % L.frames;
    assert.ok(squat.knees >= 60 && squat.lean <= 46, `knees ${squat.knees}, lean ${squat.lean}`);
    assert.ok(L.missing.force < 0.005 && L.missing.moment < 0.005, `not explained by the feet: ${L.missing.force.toFixed(4)}, ${L.missing.moment.toFixed(4)}`);
    for (let i = 0; i < L.frames; i++) { const l = up(L.ground.L[i]), r = up(L.ground.R[i]); assert.ok(Math.abs(l - r) < 0.04 * weight, `frame ${i}: ${l.toFixed(0)} N left, ${r.toFixed(0)} N right`); assert.ok(l > 0.3 * weight && l < 0.7 * weight); }
    for (const t of [0, 0.25, 0.5, 0.75]) { squat.pose(t * squat.period); actor.root.updateMatrixWorld(true); const now = feet(), low = Math.min(...now.L.map(up), ...now.R.map(up)); assert.ok(Math.abs(low) < 0.003, `soles ${(low * 1000).toFixed(1)} mm from the floor at ${t}`); }

    const force = muscleForces(actor, inside, squat), low = force.at(0.47 * squat.period), high = force.at(0);
    for (const w of force.ways) assert.ok(force.undone[w] < 1, `${w}: ${force.undone[w].toFixed(1)} Nm left undone`);
    for (const s of 'LR') for (const [m, least] of [['vastus', 0.2], ['gluteus maximus', 0.12], ['erector spinae', 0.12]]) { const c = channelOf(m, s); assert.ok(low[c] > least && low[c] > high[c] * 1.8, `${m} ${s}: ${(low[c] * 100).toFixed(0)}% down there, ${(high[c] * 100).toFixed(0)}% standing`); }
    MUSCLE_NAMES.forEach((m, k) => { if (force.most[k * 2] > 300) assert.ok(Math.abs(low[k * 2] - low[k * 2 + 1]) < 0.06, `${m}: ${low[k * 2].toFixed(2)} left, ${low[k * 2 + 1].toFixed(2)} right`); });
  });
}
