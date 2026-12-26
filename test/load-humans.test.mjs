// The man's shapes can be left for later, so that a page about a woman does not load them.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import './nodeCanvasShim.mjs';
const { BARE, createHuman, loadHumans } = await import('../src/character.js');

const asked = [], read = async (f) => { asked.push(f); const b = fs.readFileSync(new URL(`../model/${f}`, import.meta.url)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const man = (people) => createHuman(people, { kind: 'man', seed: 12, age: 40, outfit: BARE, params: { beard: 'none', hair: { style: 'bald' } } });

test('loads both bodies unless told otherwise, and the man on request', async () => {
  const both = await loadHumans(read); assert.deepEqual(Object.keys(both.bodies).sort(), ['female', 'male']);
  asked.length = 0;
  const people = await loadHumans(read, { sexes: ['female'] }); assert.ok(!asked.includes('male.bin')); assert.equal(people.bodies.male, undefined);
  await people.load('female'); assert.equal(asked.filter((f) => f === 'female.bin').length, 1, 'her shapes are not read twice');
  await people.load('male'); assert.ok(asked.includes('male.bin')); assert.deepEqual(people.bodies.male.shapes.length, both.bodies.male.shapes.length);
  assert.deepEqual(man(people).character.person, man(both).character.person, 'a man made after loading him late is the same man');
  const his = await loadHumans(read, { sexes: ['male'] }); assert.ok(his.bodies.female && his.bodies.male, 'she is needed for moles and birthmarks');
});
