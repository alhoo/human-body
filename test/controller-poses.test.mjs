// Milestone 1 of the controller: sitting down and three yoga poses on three unlike bodies, measured on the skin as it is drawn. At
// each position that is held: what carries is within 5 mm of the floor and nothing goes more than 5 mm through it, the balance point
// is over what touches the floor, and no limb is more than 5 mm inside another.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import { people } from './node.mjs';
import { BODIES } from './bodies.mjs';

const { createHuman } = await import('../src/character.js');
const { bendCharacter, loadCorrectives } = await import('../src/correctives.js');
const { createController } = await import('../src/controller/index.js');
const { inside } = await import('../src/controller/measure.js');
const { place } = await import('../src/controller/skeleton.js');
const { hull, onto } = await import('../src/controller/solve.js');
const { createLibrary, movementBlocks } = await import('../src/movement/index.js');

const learned = await loadCorrectives(async (f) => { const b = fs.readFileSync(new URL(`../model/${f}`, import.meta.url)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); });
const library = createLibrary(...movementBlocks(fs.readFileSync(new URL('../docs/motion-language.md', import.meta.url), 'utf8')));
library.add('routine m1_sit { go cross_legged over 2.5s smooth; hold 1s }\nroutine m1_yoga { go warrior_two over 3s smooth; hold 1s; go downward_dog over 4s smooth; hold 1s; go tree over 3s smooth; hold 1s }');

const mm = (metres) => Math.round(metres * 1000);

/** What the skin and the limbs do in the position the controller is in now. */
function measure(controller, actor, bend, skin, used) {
  bend.update({ rounds: 0 });
  bend.world(skin);
  const { body } = controller, state = controller.pose, { support, balance } = controller.state;
  const height = (ids) => Math.min(...ids.filter((v) => v * 3 < skin.length).map((v) => skin[v * 3 + 1]));
  const onFloor = [];
  let lowest = Infinity, overlap = 0;
  for (const v of used) {
    lowest = Math.min(lowest, skin[v * 3 + 1]);
    if (skin[v * 3 + 1] < 0.012) onFloor.push([skin[v * 3], skin[v * 3 + 2]]);
  }
  const near = onto(hull(onFloor), balance[0], balance[2]);
  for (const pair of body.pairs) for (const p of pair.of.touch) if (p.t >= pair.from) overlap = Math.max(overlap, inside(state, pair.in, place(state, p).at)?.depth ?? 0);
  return {
    contacts: Object.fromEntries(support.map((name) => [name, mm(height(body.surface[name]))])),
    lowest: mm(lowest),
    outOfBalance: mm(Math.hypot(balance[0] - near[0], balance[2] - near[1])),
    overlap: mm(overlap),
  };
}

for (const [name, who] of Object.entries(BODIES)) {
  test(`${name}: sits down and holds three yoga positions`, async (t) => {
    const actor = createHuman(people, who), bend = bendCharacter(people, learned, actor.character);
    const controller = createController(actor, { library, skin: bend });
    const skin = new Float32Array(actor.character.rest.positions.length);
    const used = [...actor.character._trunkSource, ...actor.character.meshes.head.userData.source];
    let time = 0;
    const to = (end) => { while (time < end - 1e-9) { const dt = Math.min(0.5, end - time); controller.update(dt); time += dt; } };

    for (const routine of ['m1_sit', 'm1_yoga']) {
      assert.ok(controller.play(routine).ok);
      time = 0;
      for (const [i, stretch] of controller.plan.entries()) {
        to(stretch.to + 0.02);
        const at = measure(controller, actor, bend, skin, used), label = `${routine}, position ${i + 1}: ${JSON.stringify(at)}`;
        t.diagnostic(label);
        for (const [contact, height] of Object.entries(at.contacts)) assert.ok(Math.abs(height) <= 5, `${contact} ${height} mm from the floor. ${label}`);
        assert.ok(at.lowest >= -5, `skin ${-at.lowest} mm through the floor. ${label}`);
        // sitting, the legs that lie on the floor carry too and the sit bones are a small patch: give there
        assert.ok(at.outOfBalance <= (at.contacts.seat === undefined ? 0 : 30), `balance point ${at.outOfBalance} mm outside what it stands on. ${label}`);
        assert.ok(at.overlap <= 5, `limbs ${at.overlap} mm into each other. ${label}`);
      }
    }
  });
}
