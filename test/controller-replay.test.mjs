// The controller on a body: the same program gives the same motion, and what it says it did is what the bones show.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import * as THREE from 'three';
import { people } from './node.mjs';

const { createHuman } = await import('../src/character.js');
const { createController } = await import('../src/controller/index.js');
const { createLibrary, movementBlocks } = await import('../src/movement/index.js');

const library = createLibrary(...movementBlocks(fs.readFileSync(new URL('../docs/motion-language.md', import.meta.url), 'utf8')));
library.add(`
  routine check_replay { go warrior_two over 1s; go guard over 0.5s sharp; shape tuck; repeat 3 alternating { l_knee bent 30 over 0.1s } }
  routine squat { together { knees bent 90; hips bent 80 } over 0.5s; hold 1s }
  routine too_far { knees bent 170 }
`);
const actor = createHuman(people, { kind: 'woman', age: 28, height: 1.68, bmi: 22, seed: 3 });
const controller = createController(actor, { library });
const byName = actor.character.human.byName;
const rotations = () => [...Object.values(byName).flatMap((b) => b.quaternion.toArray()), ...actor.character.group.position.toArray()];
const at = (name) => byName[name].getWorldPosition(new THREE.Vector3());
const advance = (seconds, fps) => { for (let i = 0; i < Math.round(seconds * fps); i++) controller.update(1 / fps); };
const standing = rotations();
const rest = { foot: at('Bip01_L_Foot').y, head: at('Bip01_Head').y };

test('it stands at its true size, the balance point over its feet', () => {
  assert.ok(rest.head > 1.45 && rest.head < 1.62, `head at ${rest.head}`);
  const [x, y, z] = controller.state.balance;
  assert.ok(Math.abs(x) < 0.01 && y > 0.85 && y < 1.1, `balance point at ${x}, ${y}, ${z}`);
  assert.ok(z > at('Bip01_L_Foot').z - 0.02 && z < at('Bip01_L_Toe0').z, `balance point ${z} between heel and toes`);
});

test('a replay, and another frame rate, give the very same bones', () => {
  assert.ok(controller.play('check_replay').ok);
  const frames = [1 / 60, 1 / 144, 1 / 30, 0.004, 1 / 60];
  for (let i = 0; i < 100; i++) controller.update(frames[i % frames.length]);
  const first = rotations(), log = controller.log;
  assert.notDeepEqual(first, standing);
  controller.replay(log);
  assert.deepEqual(rotations(), first);

  controller.play('check_replay');
  advance(1.5, 60);
  const sixty = rotations();
  controller.play('check_replay');
  advance(1.5, 144);
  assert.deepEqual(rotations(), sixty);
  assert.equal(controller.state.time, 1.5);
});

test('stated angles are what the bones hold, and the lowest foot is on the floor', () => {
  controller.play('squat');
  advance(1, 60);
  const hip = at('Bip01_L_Thigh'), knee = at('Bip01_L_Calf'), ankle = at('Bip01_L_Foot');
  const bend = knee.clone().sub(hip).angleTo(ankle.clone().sub(knee)) * (180 / Math.PI);
  assert.ok(Math.abs(bend - 90) < 8, `knee bent ${bend}`); // the leg is not quite straight as built
  assert.ok(at('Bip01_Head').y < rest.head - 0.25, 'the body came down');
  const lowest = Math.min(at('Bip01_L_Foot').y, at('Bip01_R_Foot').y);
  assert.ok(Math.abs(lowest - rest.foot) < 0.03, `foot joint at ${lowest}, standing ${rest.foot}`);
});

test('what it cannot do yet it names', () => {
  assert.ok(controller.play('backflip').ok);
  advance(2, 60);
  assert.deepEqual(controller.state.notPerformed.map((m) => m.what), ['jumping']);
  assert.equal(controller.state.done, true);
});

test('a program the body cannot do is refused and moves nothing', () => {
  controller.stop();
  const result = controller.play('too_far');
  assert.equal(result.ok, false);
  assert.equal(result.problems[0].line, 4);
  advance(1, 60);
  assert.deepEqual(rotations(), standing);
});
