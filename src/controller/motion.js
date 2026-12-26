// Moves the body along a planned path, from tick to tick. It keeps how fast every number of the skeleton is going and carries that over:
// each tick the body goes on as it was, pulled toward where the path has it, and changes speed only as fast as human joints can. What
// carries it stays where it is on the floor.

import { HUMAN_PEAK } from '../humanPace.js';
import { clamp, DEG, qconj, qlog, qmul } from './math.js';
import { dof, DOFS } from './skeleton.js';

const PULL = 20; // how hard the path pulls, 1/s: what the body is behind is mostly made up in three times 1/PULL
const HOLD = 80; // how much the pull weighs against what has to stay on the floor
const RISE = 0.1; // seconds a joint takes at least to get to its highest speed

/** How far each number of position `a` is from that of `b`. The pelvis is turned as a whole, about the axes of the world. */
export function apart(a, b, out = new Float64Array(DOFS)) {
  const turn = qlog(qmul(a.base, qconj(b.base)));
  for (let d = 0; d < DOFS; d++) out[d] = d >= 3 && d < 6 ? turn[d - 3] : a.x[d] - b.x[d];
  return out;
}

/** The highest speed of every number, in its own unit per second. A joint turned by several numbers shares its speed among them. */
export const FASTEST = (() => {
  const most = new Float64Array(DOFS), set = (part, share, ...names) => { for (const n of names) most[dof[n]] = HUMAN_PEAK[part] * DEG * share; };
  most.fill(4, 0, 3);
  most.fill(HUMAN_PEAK.chest * DEG, 3, 6);
  set('chest', 0.55, 'spineFlex', 'spineTwist', 'spineSide');
  set('head', 0.55, 'nod', 'turn', 'tilt');
  for (const s of ['l', 'r']) {
    const n = (...names) => names.map((name) => `${name}_${s}`);
    set('upper arm', 0.1, ...n('shrug', 'reach'));
    set('upper arm', 0.55, ...n('swingA', 'swingB', 'armTwist'));
    set('forearm', 0.68, ...n('elbow', 'pronate', 'wrist', 'deviate'));
    set('thigh', 0.55, ...n('hip', 'spread', 'hipTurn'));
    set('calf', 0.95, ...n('knee'));
    set('foot', 0.55, ...n('point', 'roll', 'footTurn'));
    set('foot', 0.95, ...n('toe'));
  }
  return most;
})();

/** `performer` from perform.js, which says at every moment what the plan asks for. `dt`: the seconds of a tick. */
export function createMotion(body, performer, dt = 1 / 120) {
  const { skeleton } = body, n = DOFS, soft = 1 + 2 * PULL * dt + PULL * PULL * dt * dt;
  const zeros = () => new Float64Array(n), speed = zeros(), toward = zeros(), lo = zeros(), hi = zeros(), last = zeros(), pace = zeros(), was = zeros();
  let pieces = [], first = null, ticks = 0, state = null, goal = null, contacts = {};

  /** Puts the body in the position `standing`, at rest, with a plan ahead of it. */
  function reset(plan, standing) {
    pieces = plan;
    first = standing;
    ticks = 0;
    state = skeleton.forward(skeleton.makeState(first.x, first.base));
    speed.fill(0); pace.fill(0);
    ({ at: goal, contacts } = performer.moment(pieces, first, 0));
  }

  function tick() {
    ticks++;
    const now = performer.moment(pieces, first, ticks * dt);
    was.set(pace);
    apart(now.at, goal, pace);
    apart(now.at, state, toward);
    for (let d = 0; d < n; d++) {
      const most = FASTEST[d], sharp = most / RISE, room = (gap) => Math.sqrt(2 * sharp * Math.max(0, gap));
      // a spring that never overshoots, reckoned at the end of the tick so that it is steady, and that knows the pace of the path
      toward[d] = dt * (speed[d] + dt * PULL * PULL * toward[d] + 2 * PULL * pace[d] + (pace[d] - was[d]) / dt) / soft;
      let a = Math.max(-most, speed[d] - sharp * dt), b = Math.min(most, speed[d] + sharp * dt);
      if (d >= 6) { a = Math.max(a, Math.min(b, -room(state.x[d] - skeleton.lo[d]))); b = Math.min(b, Math.max(a, room(skeleton.hi[d] - state.x[d]))); }
      lo[d] = a * dt; hi[d] = b * dt;
    }
    last.set(state.x);
    const before = { x: last, base: state.base };
    performer.advance(state, { terms: now.terms.filter((t) => t.planted || t.lands), floor: 0, toward, lo, hi, hold: HOLD, share: 0.3 });
    apart(state, before, speed);
    for (let d = 0; d < n; d++) speed[d] = clamp(speed[d] / dt, -FASTEST[d], FASTEST[d]);
    goal = now.at;
    contacts = now.contacts;
  }

  return { reset, tick, get state() { return state; }, get goal() { return goal; }, get contacts() { return contacts; }, get ticks() { return ticks; }, speed };
}
