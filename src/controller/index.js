// The controller: takes a program of the movement language, checks it against the body it has, plans the way from stance to stance and
// moves that body in fixed steps, so that the same program and inputs give the same motion. So far it goes into poses and holds them
// (go, pose, hold, the shape of each part); walking, grasping, flight and reactions are not built, and it says so.

import * as THREE from 'three';
import { check, compile, createLibrary } from '../movement/index.js';
import { measureBody } from './measure.js';
import { createMotion } from './motion.js';
import { createPerformer } from './perform.js';
import { readBody } from './read.js';
import { balancePoint } from './solve.js';
import { BONES } from '../vendor/bases.js';
import { createWorld } from './world.js';

export { createWorld } from './world.js';

export const STEP = 1 / 120;

/**
 * Moves `actor` (from `createHuman`), which it scales to its true size; the controller works in metres. Put the actor where it is to
 * stand before this. `library` from `createLibrary`. The floor is at height 0; `world` is kept for what comes later. Where the bent
 * skin is drawn with `bendCharacter`, give that as `skin`: flesh that is sat or stood on is then set on the floor as it is drawn.
 */
export function createController(actor, { library = createLibrary(), world = createWorld(), step = STEP, skin } = {}) {
  const raw = readBody(actor), body = measureBody(raw), person = actor.character.person, { human, group, meshes } = actor.character;
  const names = BONES.map((b) => b.name), v = new THREE.Vector3(), toRig = new THREE.Matrix4();
  const fingers = { l: null, r: null };

  /** Puts the bones as `state` has them. */
  function bones(state, curls) {
    group.position.set(0, 0, 0);
    group.quaternion.identity();
    actor.root.updateWorldMatrix(true, false);
    group.updateWorldMatrix(false, false);
    human.root.updateWorldMatrix(true, false);
    toRig.copy(human.root.matrixWorld).invert();
    body.skeleton.apply(state, human, names, (p) => v.fromArray(p).applyMatrix4(toRig).toArray());
    for (const [s, side] of [['l', 'left'], ['r', 'right']]) if (fingers[s] !== curls[s]) { human.setHand(side, { curl: curls[s], spread: 0.08 }); fingers[s] = curls[s]; }
    human.solve();
    // not updateWorldMatrix: a skinned mesh only keeps its binding right through this one
    actor.root.updateMatrixWorld(true);
  }

  // where each numbered point of the skin is drawn: by the body and head meshes, and by the shoes
  const shoes = (actor.character.garments ?? []).find((m) => m.name === 'shoes');
  const maxDrawn = raw.nSkin + (shoes ? shoes.geometry.getAttribute('position').count : 0);
  const drawnMesh = new Array(maxDrawn);
  const drawnIdx = new Int32Array(maxDrawn).fill(-1);
  for (const [mesh, source] of [[meshes.body, meshes.body.userData.source ?? actor.character._trunkSource], [meshes.head, meshes.head.userData.source]]) {
    for (let i = 0; i < source.length; i++) {
      const id = source[i];
      drawnMesh[id] = mesh;
      drawnIdx[id] = i;
    }
  }
  for (let i = 0; shoes && i < shoes.geometry.getAttribute('position').count; i++) {
    const id = raw.nSkin + i;
    drawnMesh[id] = shoes;
    drawnIdx[id] = i;
  }
  /** How high the lowest of each list of points is drawn. */
  function lowest(state, lists) {
    bones(state, { l: -1, r: -1 });
    skin?.update({ rounds: 0, positionsOnly: true, skipShoulders: true });
    return lists.map((ids) => {
      let minY = Infinity;
      for (let k = 0; k < ids.length; k++) {
        const id = ids[k];
        const i = id < maxDrawn ? drawnIdx[id] : -1;
        if (i < 0) continue;
        const mesh = drawnMesh[id];
        const y = mesh.getVertexPosition(i, v).applyMatrix4(mesh.matrixWorld).y;
        if (y < minY) minY = y;
      }
      return minY;
    });
  }

  const performer = createPerformer(body, { lowest }), standing = performer.start(), motion = createMotion(body, performer, step);

  let timeline = null, plan = null, ticks = 0, carried = 0, log = [], missing = new Map();

  function show() {
    // fingers lie flat on what the hand bears on, and are at ease otherwise
    bones(motion.state, { l: motion.contacts.palm_l ? -1 : 0, r: motion.contacts.palm_r ? -1 : 0 });
  }
  /** Back to standing at rest, with the plan ahead. */
  function rewind() {
    ticks = 0; carried = 0; log = [];
    motion.reset(plan?.pieces ?? [], standing);
    show();
  }
  rewind();

  return {
    library, world, body,
    /** The position the body is in now, as the solver has it: see skeleton.js. */
    get pose() { return motion.state; },
    /** The way it has planned: each stretch, from when to when. */
    get plan() { return (plan?.pieces ?? []).map((p) => ({ from: p.t0, to: p.t1 })); },
    /**
     * Compiles and checks `name` and, if nothing is wrong, plans it from standing and starts it. A syntax or name error throws.
     * `from` is another library to take it from. -> { ok, problems, unchecked, timeline }
     */
    play(name, { args, from = library } = {}) {
      const next = compile(from, name, { args, person }), result = check(next, person);
      if (result.ok) {
        timeline = next;
        plan = performer.prepare(next, standing);
        missing = plan.missing;
        rewind();
      }
      return { ...result, timeline: next };
    },
    /** The same program from the start again, without planning it anew. */
    restart() {
      if (!timeline) return;
      rewind();
    },
    /** Back to standing, with nothing to do. */
    stop() {
      timeline = null;
      plan = null;
      missing = new Map();
      rewind();
    },
    update(dt, inputs) {
      if (!timeline) return;
      log.push(inputs === undefined ? [dt] : [dt, structuredClone(inputs)]);
      carried += dt;
      const steps = Math.floor(carried / step + 1e-6);
      if (steps <= 0) return;
      carried -= steps * step;
      ticks += steps;
      // where the body goes depends on how fast it was going, so no step is left out
      for (let i = 0; i < steps; i++) motion.tick();
      show();
    },
    /** Runs the program from the start again with the times and inputs of a recorded `log`. */
    replay(recorded) {
      if (!timeline) return;
      const copy = [...recorded];
      rewind();
      for (const [dt, inputs] of copy) this.update(dt, inputs);
    },
    get log() { return log; },
    get state() {
      const time = ticks * step, duration = plan ? Math.max(timeline.duration, plan.end) : 0;
      return {
        time,
        duration,
        playing: !!timeline,
        done: !!timeline && !timeline.open && time >= duration,
        support: Object.keys(motion.contacts),
        balance: balancePoint(body, motion.state),
        notPerformed: [...missing].map(([what, line]) => ({ what, line })),
        now: timeline ? timeline.events.filter((e) => e.t <= time && time < e.t + e.d) : [],
      };
    },
  };
}
