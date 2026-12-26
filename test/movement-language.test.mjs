// The movement language: what parses, what it expands to and what is refused.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import { check, compile, createLibrary, movementBlocks, MovementError, parse } from '../src/movement/index.js';

const blocks = movementBlocks(fs.readFileSync(new URL('../docs/motion-language.md', import.meta.url), 'utf8'));
const run = (source, name = 'main', options) => compile(createLibrary(source), name, options);
const main = (body) => run(`routine main {\n${body}\n}`);
const parts = (timeline) => timeline.events.filter((e) => e.do === 'part').map((e) => `${e.part.name}:${e.part.side}`);

test('every example in the language document parses, expands and passes the check', () => {
  const library = createLibrary(...blocks);
  let compiled = 0;
  for (const kind of ['routine', 'move', 'pose']) {
    for (const name of library[kind].keys()) {
      const timeline = compile(library, name);
      assert.deepEqual(check(timeline).problems, [], name);
      assert.ok(timeline.events.length > 0 && timeline.duration > 0, name);
      assert.equal(JSON.stringify(compile(library, name)), JSON.stringify(timeline), `${name} is the same twice`);
      compiled++;
    }
  }
  assert.equal(compiled, 30); // 8 routines, 14 moves, 8 poses with `stand`
});

test('a mistake is named with its line and column', () => {
  const at = (source, line, col, reason) => assert.throws(() => parse(source), (e) => {
    assert.ok(e instanceof MovementError);
    assert.deepEqual([e.line, e.col], [line, col], e.message);
    assert.match(e.message, reason);
    return true;
  });
  at('move a {\n  knees wobble 3\n}', 2, 9, /'wobble' is not something a body part can do/);
  at('move a {\n  dance\n}', 2, 3, /unknown word 'dance'/);
  at('move a {\n  hand overhead\n}', 2, 3, /say which hand: l_hand or r_hand/);
  at('move a {\n  knees bent\n}', 2, 13, /expected an angle in degrees, found the end of the line/);
  at('move a {\n  jump 0.5m flip left 1\n}', 2, 18, /flip goes front or back/);
  at('move a {\n  hold 5\n}', 2, 8, /expected a time/);
  at('move a {', 1, 8, /never closed/);
  at('knees bent 3', 1, 1, /expected pose, shape, move or routine/);
});

test('names have to exist and programs have to end', () => {
  assert.throws(() => main('go nowhere'), /there is no pose called nowhere/);
  assert.throws(() => main('shape blob'), /there is no shape called blob/);
  assert.throws(() => main('leap()'), /there is no move called leap/);
  assert.throws(() => run('move main { main() }'), /without end/);
  assert.throws(() => run('move main { repeat 900 { repeat 900 { hold 1s } } }'), /never ends/);
  assert.throws(() => run('move a {} move a {}'), /declared twice/);
  assert.throws(() => main('at 20% arms overhead'), /only works inside a jump or a turn/);
});

test('time: lines follow one another, together takes the longest, over fits a whole block', () => {
  assert.equal(main('knees bent 40 over 1s\nhold 2s').duration, 3);
  assert.equal(main('together { knees bent 40 over 1s; arms back over 2s }').duration, 2);
  assert.equal(run('move half { hold 1s; hold 3s }\nroutine main { half() over 2s }').duration, 2);
  assert.equal(run('routine main at 120bpm { hold 4 beats; hold 1 breaths }').duration, 6);
  const groove = compile(createLibrary(...blocks), 'groove');
  assert.ok(Math.abs(groove.duration - (16 * 60) / 112) < 1e-9);
});

test('mirrors, stances and values', () => {
  assert.deepEqual(parts(main('mirror { l_knee bent 10; lead_foot front 0.2m; rear_fist down }')), ['knee:r', 'foot:r', 'fist:l']);
  assert.deepEqual(parts(main('repeat 4 alternating { l_knee bent 10 }')), ['knee:l', 'knee:r', 'knee:l', 'knee:r']);
  const source = 'move kick(side = left, deg = 30) { $side.knee bent $deg }\nroutine main { kick(); kick(right, 50) }';
  assert.deepEqual(run(source).events.map((e) => [e.part.side, e.is[0].angle]), [['l', 30], ['r', 50]]);
  assert.deepEqual(run(source, 'kick', { args: { side: 'right' } }).events[0].part, { name: 'knee', side: 'r' });
  const jab = compile(createLibrary(...blocks), 'jab');
  assert.deepEqual(jab.events[0].target, { var: 'target', path: [] }); // nothing fills it: a live input
});

test('a jump lasts as long as its height takes, and what happens in the air is placed in it', () => {
  const timeline = main('jump 0.55m flip back 1 {\n arms overhead\n at 20% arms back\n}');
  const [jump, up, back] = timeline.events, flight = 2 * Math.sqrt((2 * 0.55) / 9.81);
  assert.ok(Math.abs(jump.d - flight) < 1e-9 && up.t === 0 && Math.abs(back.t - 0.2 * flight) < 1e-9);
  assert.deepEqual(jump.turns, [{ axis: 'flip', dir: 'back', turns: 1 }]);
});

test('the check knows the joint ranges, the hamstrings and what can be let go', () => {
  const said = (body, person) => check(main(body), person).problems.map((p) => `${p.severity}: ${p.message}`);
  assert.match(said('knees bent 170')[0], /^error: the knee bends 150° at most/);
  assert.match(said('knees bent 170 ideally')[0], /^warning/);
  assert.match(said('spine arched 60')[0], /back arches 30° at most/);
  assert.match(said('legs apart 160')[0], /legs open 100°/);
  assert.match(said('knees crossed')[0], /'crossed' means nothing for the knee/);
  assert.match(said('together { hips bent 115; knees straight }')[0], /with straight knees the hip stops near 95°/);
  assert.deepEqual(said('hips bent 115\nknees straight'), []); // one after the other is not at once
  assert.equal(said('knees bent 146').length, 0);
  assert.equal(said('knees bent 146', { age: 80, bmi: 24 }).length, 1);
});

test('try takes the other way when the first is out of range', () => {
  const taken = (deg) => main(`try { knees bent ${deg} } else { knees bent 10 }`).events[0].is[0].angle;
  assert.equal(taken(90), 90);
  assert.equal(taken(170), 10);
});

test('when is a rule, not a moment', () => {
  const timeline = compile(createLibrary(...blocks), 'spar');
  assert.equal(timeline.rules.length, 2);
  assert.deepEqual(timeline.rules[0].event, { var: 'opponent', path: ['strikes'] });
});
