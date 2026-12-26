// Milestone 2 of the controller, on one body: sitting down and getting up, and the yoga flow, measured all the way through. At 30 frames
// a second no joint goes further than 8 cm from one to the next; no body part turns faster than people do; what carries stays within
// 1 cm of where it was put; and no limb is more than 1 cm inside another. One file for each body, so that they run side by side.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import { people } from './node.mjs';
import { BODIES } from './bodies.mjs';

const { createHuman } = await import('../src/character.js');
const { bendCharacter, loadCorrectives } = await import('../src/correctives.js');
const { createController } = await import('../src/controller/index.js');
const { qconj, qlog, qmul, DEG } = await import('../src/controller/math.js');
const { inside } = await import('../src/controller/measure.js');
const { B, place } = await import('../src/controller/skeleton.js');
const { HUMAN_PEAK } = await import('../src/humanPace.js');
const { createLibrary, movementBlocks } = await import('../src/movement/index.js');

const learned = await loadCorrectives(async (f) => { const b = fs.readFileSync(new URL(`../model/${f}`, import.meta.url)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); });
const library = createLibrary(...movementBlocks(fs.readFileSync(new URL('../docs/motion-language.md', import.meta.url), 'utf8')));
library.add(`
  routine m2_sit { go cross_legged over 2.5s smooth; hold 1s; go stand over 3s; hold 0.5s }
  routine m2_yoga { go warrior_two over 3s smooth; hold 1s; go downward_dog over 4s smooth; hold 1s; go tree over 3s smooth; hold 1s }
`);

// each part with what it hangs from, as HUMAN_PEAK has them
const PARTS = [['chest', B.chest, B.pelvis], ['head', B.head, B.chest], ...['l', 'r'].flatMap((s) => [
  ['upper arm', B[s].arm, B.chest], ['forearm', B[s].forearm, B[s].arm], ['forearm', B[s].hand, B[s].forearm], ['thigh', B[s].thigh, B.pelvis], ['calf', B[s].calf, B[s].thigh], ['foot', B[s].foot, B[s].calf],
])];
// what of a contact lies still for as long as it carries: a heel may rise, a hand may stand on its fingers and a pelvis may tilt
const STILL = { foot: (n) => n !== 'heel' && n !== 'tip', palm: (n) => n.startsWith('knuckle'), seat: (n) => n !== 'back', knee: (n) => n === 'a' };

/** Runs what the controller is to do, tick by tick, and returns the worst of everything with when it was. */
function watch(controller, bend, skin) {
  const { body } = controller, worst = {}, frames = [], put = new Map(), tick = 1 / 120;
  const mark = (what, value, label) => { if (!(value <= worst[what]?.value)) worst[what] = { value: +value.toFixed(3), at: +controller.state.time.toFixed(2), label }; };
  let last = null;
  for (let i = 0; i / 120 < controller.state.duration; i++) {
    controller.update(tick);
    const state = controller.pose, quat = state.quat.map((q) => [...q]);
    if (last) for (const [part, bone, on] of PARTS) mark('speed', Math.hypot(...qlog(qmul(qmul(qconj(quat[on]), quat[bone]), qconj(qmul(qconj(last[on]), last[bone]))))) / tick / DEG / HUMAN_PEAK[part], part);
    last = quat;
    frames.push(Float64Array.from(state.pos));
    if (i >= 4) for (let b = 0; b < state.pos.length; b += 3) mark('step', Math.hypot(...[0, 1, 2].map((k) => frames[i][b + k] - frames[i - 4][b + k])) * 100, `bone ${b / 3}`);
    if (i % 4) continue;
    const support = controller.state.support;
    for (const name of [...put.keys()]) if (!support.includes(name)) put.delete(name);
    for (const name of support) {
      const points = Object.entries(body.contacts[name]).filter(([n]) => STILL[name.split('_')[0]](n)).map(([, p]) => place(state, p).at);
      if (!put.has(name)) put.set(name, points);
      points.forEach((p, k) => mark('slip', Math.hypot(p[0] - put.get(name)[k][0], p[2] - put.get(name)[k][2]) * 1000, name));
    }
    for (const pair of body.pairs) for (const p of pair.of.touch) if (p.t >= pair.from) { const hit = inside(state, pair.in, place(state, p).at); if (hit) mark('overlap', hit.depth * 1000, `${pair.of.name} in ${pair.in.name}`); }
    if (i % 12) continue;
    // and as it is drawn
    bend.update({ rounds: 0 });
    bend.world(skin);
    for (const name of support) mark('height', Math.abs(Math.min(...body.surface[name].filter((v) => v * 3 < skin.length).map((v) => skin[v * 3 + 1]))) * 1000, name);
  }
  return worst;
}

export function gate(name) {
  test(`${name}: moves smoothly into and out of positions`, async (t) => {
    const actor = createHuman(people, BODIES[name]), bend = bendCharacter(people, learned, actor.character);
    const controller = createController(actor, { library, skin: bend }), skin = new Float32Array(actor.character.rest.positions.length);
    for (const routine of ['m2_sit', 'm2_yoga']) {
      assert.ok(controller.play(routine).ok);
      const worst = watch(controller, bend, skin), label = `${routine}: ${JSON.stringify(worst)}`;
      t.diagnostic(label);
      if (process.env.LOOK) continue;
      assert.ok(worst.step.value < 8, label);
      assert.ok(worst.speed.value < 1, label);
      assert.ok(worst.slip.value <= 10, label);
      assert.ok(worst.height.value <= 10, label);
      assert.ok(worst.overlap.value <= 10, label);
    }
  });
}
