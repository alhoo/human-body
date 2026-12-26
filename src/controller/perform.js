// Turns a timeline into motion. Each statement changes the stance; the way there is planned as a chain of stances that moves one limb at a
// time, each solved beforehand; the weight is led so that the centre of pressure stays on what carries the body; and the whole way
// through them is made one smooth path (path.js), slower where a joint would have to go too fast. The body follows it in motion.js.

import { clamp, DEG, qslerp, smooth } from './math.js';
import { inside } from './measure.js';
import { dof, place } from './skeleton.js';
import { apart, FASTEST } from './motion.js';
import { along, createSmoother, through } from './path.js';
import { balancePoint, createSolver, hull, onto, WEIGHT } from './solve.js';
import { copyStance, createStances, kindOf } from './stance.js';

const GRAVITY = 9.81, SAMPLE = 1 / 60;
const SOONER = 1.12; // a limb gets to its place in this many times less than the time it has
const HASTE = 2.1; // the fastest that any joint goes about in space between two positions, m/s: jumps and strikes will be faster
const SIDES = ['l', 'r'], OTHER = { l: 'r', r: 'l' };
const moved = (a, b) => Math.hypot(a.x - b.x, a.z - b.z) > 0.035 || Math.abs((a.heading ?? 0) - (b.heading ?? 0)) > 14 * DEG;
const LIFT = { foot: 0.07, palm: 0.06, knee: 0.04, seat: 0, head: 0.03 };
/** What a timeline may say that is not built yet. */
const NOT_YET = {
  plant: 'moving a single support (plant, lift, step)', lift: 'moving a single support (plant, lift, step)', step: 'moving a single support (plant, lift, step)',
  on: 'changing supports outside a pose', grip: 'gripping', release: 'gripping', jump: 'jumping', turn: 'flips and turns', strike: 'strikes', block: 'strikes',
  keep: 'walking, pushing and climbing', walk: 'walking, pushing and climbing', run: 'walking, pushing and climbing', push: 'walking, pushing and climbing', climb: 'walking, pushing and climbing',
  follow: 'recorded clips',
};
const UNBUILT = { hands: 'standing on the hands needs a kick-up, which is not built', head: 'standing on the head is not built', nothing: 'a position with nothing on the floor is not one to hold' };

/**
 * `lowest(state, lists)`, if given, says how high the lowest point of each list is drawn in a position. The solver works with a lighter
 * skin than the rig draws, and what stands on the floor is set right by it, in the positions gone through and on the way. `solved` keeps the positions found.
 */
export function createPerformer(body, { lowest, solved = new Map() } = {}) {
  const stances = createStances(body), solver = createSolver(body), smoother = createSmoother(body, solver), { skeleton } = body, K = stances.scale;

  // ---- stances solved
  // the way to a position is searched with wishes that give a little; then what touches the floor is held to it, and what was stated
  // is pressed for harder
  const firm = (terms) => terms.map((t) => (t.contact ? { ...t, w: WEIGHT.contact } : t.kind === 'value' && t.w >= WEIGHT.angle ? { ...t, w: 2 * t.w } : t));
  /** The numbers that meet a stance, searched from where the body is and from the usual ways into such a stance. */
  function solve(stance, from) {
    const key = JSON.stringify([stance, from && [...from.x, ...from.base].map((v) => +v.toFixed(4))]);
    if (solved.has(key)) return solved.get(key);
    const terms = stances.terms(stance), seeds = stances.seeds(stance), ref = seeds[0];
    let best = null;
    // standing is a good place to set out from for anything done on the feet, wherever the body happens to be
    const upright = from && kindOf(stance) === 'feet' ? [solve(stances.stand(stance.centre), null)] : [];
    // a search can end in a poor spot; setting out a second time with the stated angles pressed hard gets past most of them
    const eager = terms.some((t) => t.kind === 'value' && t.w >= WEIGHT.angle) ? terms.map((t) => (t.kind === 'value' && t.w >= WEIGHT.angle ? { ...t, w: 4 * t.w } : t)) : null;
    const tried = [];
    for (const seed of [...(from ? [from] : []), ...upright, ...seeds]) {
      for (const way of eager ? [terms, eager] : [terms]) {
        const state = skeleton.makeState(seed.x, seed.base);
        if (way === eager) solver.settle(state, { terms: eager, floor: 0, ref }, 80);
        const cost = solver.settle(state, { terms, floor: 0, ref });
        tried.push({ state, cost, first: seed === from });
        // the way the body already is wins unless another is clearly better
        if (!best || cost < best.cost * (from && best.first ? 0.95 : 1) - 0.02) best = tried[tried.length - 1];
        if (best.cost < 0.3) break;
      }
      if (best.cost < 0.3) break;
    }
    const polish = (state) => solver.settle(state, { terms: firm(terms), floor: 0, ref }, 40);
    polish(best.state);
    // a comfortable position can leave out what was asked. Then the others are looked through, those nearest to where the body is first
    if (missed(stance, best.state)) {
      for (const other of tried) {
        if (other === best) continue;
        polish(other.state);
        if (!missed(stance, other.state) && shortfalls(stance, other.state).length === 0) {
          best = other;
          break;
        }
      }
    }
    let held = stance;
    for (let pass = 0; lowest && pass < 5; pass++) {
      const names = Object.keys(held.contacts), low = lowest(best.state, names.map((name) => body.surface[name])), off = names.map((name, i) => [name, low[i]]);
      if (off.every(([, low]) => Math.abs(low) < 0.002)) break;
      held = copyStance(held);
      for (const [name, low] of off) held.contacts[name].y = (held.contacts[name].y ?? 0) - low;
      solver.settle(best.state, { terms: firm(stances.terms(held)), floor: 0, ref }, 60);
    }
    const frame = { stance: held, x: Float64Array.from(best.state.x), base: [...best.state.base], com: balancePoint(body, best.state), cost: best.cost, short: shortfalls(held, best.state) };
    solved.set(key, frame);
    return frame;
  }

  /** Whether a stated angle is left out. */
  const missed = (stance, state) => Object.entries(stance.values).some(([name, [to, w]]) => w >= WEIGHT.angle && Math.abs(state.x[dof[name]] - to) > 9 * DEG);

  /** What a solved stance does not do that it was asked to. */
  function shortfalls(stance, state) {
    const out = [];
    for (const [name, at] of Object.entries(stance.contacts)) {
      const off = Math.max(...stances.pins(name, at).map((t) => { const p = place(state, t.p).at; return Math.hypot(...p.map((v, i) => (v - t.to[i]) * t.axes[i])); }));
      if (off > 0.008) out.push(`${name.replace(/(\w+)_([lr])/, '$2_$1')} is ${(off * 100).toFixed(1)} cm from its place`);
    }
    for (const [name, [to, w]] of Object.entries(stance.values)) {
      const off = Math.abs(state.x[dof[name]] - to) / DEG;
      if (w >= WEIGHT.angle && off > 9) out.push(`${name.replace('_l', ' (left)').replace('_r', ' (right)')}: ${Math.round(to / DEG)}° asked, ${Math.round(state.x[dof[name]] / DEG)}° reached`);
    }
    for (const [name, r] of Object.entries(stance.reaches)) {
      if (!r || r.kind !== 'join') continue;
      const a = place(state, r.a).at, b = place(state, r.b).at, off = Math.hypot(...a.map((v, i) => v - b[i] - r.offset[i]));
      if (off > 0.05) out.push(`${name.replace(/(\w+)_([lr])/, '$2_$1')} stops ${Math.round(off * 100)} cm short`);
    }
    if (kindOf(stance) !== 'seat') {
      const com = balancePoint(body, state), ring = hull(stances.footprint(stance.contacts)), near = onto(ring, com[0], com[2]);
      if (Math.hypot(com[0] - near[0], com[2] - near[1]) > 0.01) out.push('not in balance');
    }
    let deep = 0;
    for (const pair of body.pairs) for (const p of pair.of.touch) if (p.t >= pair.from) deep = Math.max(deep, inside(state, pair.in, place(state, p).at)?.depth ?? 0);
    if (deep > 0.012) out.push(`limbs press ${Math.round(deep * 1000)} mm into each other`);
    return out;
  }

  // ---- the way from one stance to another, as stances to pass through
  const neutral = (contacts, centre) => {
    const s = stances.stand(centre);
    s.contacts = Object.fromEntries(Object.entries(contacts).map(([k, v]) => [k, { ...v }]));
    return s;
  };
  const middle = (contacts) => {
    const all = Object.values(contacts);
    return [all.reduce((t, c) => t + c.x, 0) / all.length, all.reduce((t, c) => t + c.z, 0) / all.length];
  };
  const hop = (to, time, lifts) => ({ to, time, lifts });
  /**
   * A step: over quickly, and the wider the feet the quicker, because a body that stands on one of two far-apart feet cannot stay
   * where it is. It takes the same time however slowly the whole movement is asked to go.
   */
  const stride = (to, lifts, span) => ({ to, lifts, time: clamp(0.5 - 0.25 * (span - 0.35), 0.3, 0.5), quick: true });
  const spread = (contacts) => (contacts.foot_l && contacts.foot_r ? Math.hypot(contacts.foot_l.x - contacts.foot_r.x, contacts.foot_l.z - contacts.foot_r.z) : 0);

  /** On the feet: one step at a time, then the shape. `a` is where the body is. */
  function stepping(a, b) {
    const path = [], now = Object.fromEntries(Object.entries(a.contacts).map(([k, v]) => [k, { ...v }]));
    const goal = copyStance(b), down = (s) => now[`foot_${s}`], wanted = (s) => goal.contacts[`foot_${s}`];
    // a foot in the air is put down first
    for (const s of SIDES) {
      if (down(s) || !down(OTHER[s])) continue;
      if (!wanted(s) && !wanted(OTHER[s])) continue;
      if (!wanted(s) && !moved(down(OTHER[s]), wanted(OTHER[s]))) continue;
      const beside = stances.foot(s, down(OTHER[s]).x + (s === 'l' ? 2 : -2) * stances.stanceX, down(OTHER[s]).z);
      now[`foot_${s}`] = { ...(wanted(s) ?? beside) };
      path.push(hop(neutral(now, middle(now)), 0.7));
    }
    const order = SIDES.filter((s) => wanted(s) && down(s) && moved(down(s), wanted(s)));
    // the one that has furthest to go, first
    order.sort((p, q) => Math.hypot(wanted(q).x - down(q).x, wanted(q).z - down(q).z) - Math.hypot(wanted(p).x - down(p).x, wanted(p).z - down(p).z));
    for (const s of SIDES) if (wanted(s) && down(s) && !order.includes(s)) goal.contacts[`foot_${s}`] = { ...down(s), heel: wanted(s).heel };
    // out of a low, wide stance the body first comes up: from down there it cannot get off a foot
    const low = SIDES.some((s) => (a.values[`knee_${s}`]?.[0] ?? 0) > 45 * DEG);
    if (order.length && low && spread(now) > 2.5 * stances.stanceX * 2) {
      path.push(hop(neutral(now, middle(now)), 0.9));
    }
    for (const s of order) {
      const before = spread(now);
      now[`foot_${s}`] = { ...wanted(s) };
      path.push(stride(neutral(now, middle(now)), [`foot_${s}`], Math.max(before, spread(now))));
    }
    // the feet are where they have to be; now the shape
    path.push(hop(goal, 1.1));
    return path;
  }

  /** The ways down, from standing at `centre` to a stance near the floor: [stand, ..., goal]. */
  const hips = body.parts.find((p) => p.name === 'hips').touch, beside = Math.max(...hips.map((p) => Math.abs(p.rest[0]))), behind = -Math.min(...hips.map((p) => p.rest[2]));
  function down(goal) {
    const centre = goal.centre, stand = stances.stand(centre), kind = kindOf(goal);
    if (kind === 'feet') return [hop(stand, 0), ...stepping(stand, goal)];
    const squat = copyStance(stand);
    for (const s of SIDES) {
      squat.contacts[`foot_${s}`].heel = 0.04;
      squat.values[`knee_${s}`] = [125 * DEG, 1.6];
      squat.values[`hip_${s}`] = [105 * DEG, 0.8];
      squat.aims[`arm_${s}`] = { kind: 'aim', bone: s === 'l' ? 7 : 11, axis: armDown(s), to: [s === 'l' ? 0.1 : -0.1, -0.35, 0.93], w: 0.8, in: 3 };
    }
    squat.hips = { y: 0.42 * K, w: 3 };
    const onHands = (x_, z, extra) => {
      const s = copyStance(squat);
      s.aims = {};
      s.values.elbow_l = s.values.elbow_r = [5 * DEG, 0.6];
      for (const x of SIDES) s.contacts[`palm_${x}`] = stances.palm(x, centre[0] + (x === 'l' ? 1 : -1) * x_, z);
      return Object.assign(s, extra);
    };
    if (kind === 'hands_feet') {
      const planted = onHands(0, 0, { hips: { y: 0.66 * K, w: 1.5 } });
      for (const s of SIDES) { planted.contacts[`palm_${s}`] = { ...goal.contacts[`palm_${s}`], fingers: true }; planted.contacts[`foot_${s}`].heel = 0.04; }
      planted.values = { spineFlex: [30 * DEG, 0.5], elbow_l: [5 * DEG, 0.6], elbow_r: [5 * DEG, 0.6], knee_l: [90 * DEG, 0.4], knee_r: [90 * DEG, 0.4] };
      // the feet step back one by one
      const one = copyStance(planted);
      one.contacts.foot_r = { ...goal.contacts.foot_r };
      delete one.values.knee_r; delete one.values.hip_r; delete one.values.knee_l;
      one.values.knee_l = [70 * DEG, 0.8];
      one.hips = { y: 0.55 * K, w: 0.8 };
      return [hop(stand, 0), hop(squat, 0.9), hop(planted, 0.7), hop(one, 0.65, ['foot_r']), hop(goal, 0.75, ['foot_l'])];
    }
    if (kind === 'knees') return [hop(stand, 0), hop(squat, 0.9), hop(goal, 0.9)];
    // sitting down: hands behind, clear of the hips however wide they are; seat down, legs arranged
    const seat = goal.contacts.seat, back = onHands(Math.max(0.21 * K, beside + 0.045), seat.z - behind - 0.135, { hips: null });
    delete back.values.elbow_l; delete back.values.elbow_r;
    back.values.spineFlex = [15 * DEG, 0.5];
    for (const s of SIDES) { back.values[`knee_${s}`] = [115 * DEG, 1]; back.values[`hip_${s}`] = [100 * DEG, 0.8]; back.contacts[`foot_${s}`].heel = 0.3; }
    back.hips = { y: 0.34 * K, w: 3 };
    const sat = copyStance(back);
    sat.hips = null;
    sat.contacts.seat = { ...seat };
    const open = copyStance(goal);
    open.contacts = { seat: { ...seat } };
    open.aims = {}; open.values = {};
    open.reaches = {};
    for (const s of SIDES) {
      open.values[`hip_${s}`] = [85 * DEG, 0.8]; open.values[`spread_${s}`] = [32 * DEG, 1]; open.values[`hipTurn_${s}`] = [10 * DEG, 0.8]; open.values[`knee_${s}`] = [95 * DEG, 1.2];
    }
    // the arms go back round the outside of the legs
    const wide = copyStance(squat);
    for (const s of SIDES) wide.aims[`arm_${s}`] = { ...wide.aims[`arm_${s}`], to: [s === 'l' ? 0.85 : -0.85, -0.5, 0.15], w: 1.6 };
    // legs that cross fold one after the other, the one behind first
    const legs = [hop(open, 0.8)];
    if (goal.reaches.ankle_l && goal.reaches.ankle_r) {
      const one = copyStance(goal);
      for (const part of ['knee_l', 'ankle_l', 'rest_l']) delete one.reaches[part];
      for (const part of ['hip_l', 'spread_l', 'knee_l']) one.values[part] = open.values[part];
      one.values.knee_l = [55 * DEG, 1.2];
      legs.push(hop(one, 0.7));
    }
    return [hop(stand, 0), hop(wide, 0.9), hop(back, 1.1), hop(sat, 0.8), ...legs, hop(goal, 0.9)];
  }
  const armDown = (s) => {
    const J = skeleton.joints, a = J[s === 'l' ? 7 : 11], b = J[s === 'l' ? 8 : 12], d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], l = Math.hypot(...d);
    return d.map((v) => v / l);
  };

  const sameContacts = (a, b) => {
    const names = Object.keys(a.contacts);
    return names.length === Object.keys(b.contacts).length && names.every((n) => b.contacts[n] && !moved(a.contacts[n], b.contacts[n]));
  };

  /** -> [{ to, time, lifts }] */
  function route(a, b) {
    const from = kindOf(a), to = kindOf(b);
    if (sameContacts(a, b)) return [hop(b, 1)];
    if (from === 'feet' && to === 'feet') return stepping(a, b);
    if (from === to) return [hop(b, 1.1, Object.keys(b.contacts).filter((n) => a.contacts[n] && moved(a.contacts[n], b.contacts[n])))];
    // out of `a` to standing, then down into `b`; what both pass through is left out
    let up = [], into = [];
    if (from !== 'feet') {
      const way = down(a);
      way[way.length - 1] = hop(a, way[way.length - 1].time, way[way.length - 1].lifts);
      for (let i = way.length - 1; i > 0; i--) up.push(hop(way[i - 1].to, way[i].time, way[i].lifts));
    }
    if (to !== 'feet') into = down(b).slice(1);
    if (from !== 'feet' && to !== 'feet') {
      // both go by way of the squat: turn round there
      up = up.slice(0, -1);
      into = into.slice(1);
    }
    if (from === 'feet') {
      const stand = stances.stand(b.centre);
      return [...(sameContacts(a, stand) ? [] : stepping(a, stand)), ...into];
    }
    if (to === 'feet') {
      const stand = up[up.length - 1].to;
      return [...up, ...(sameContacts(stand, b) && !Object.keys(b.values).length && !Object.keys(b.aims).length && !Object.keys(b.reaches).length ? [] : stepping(stand, b))];
    }
    return [...up, ...into];
  }

  // ---- leading the weight
  /** The balance point over the way, such that the centre of pressure follows what carries: c - h/g c'' = p, ends given. */
  function lead(legs, total, first, last) {
    const n = Math.max(2, Math.ceil(total / SAMPLE)), dt = total / n;
    const pressure = [], height = [];
    let leg = 0;
    for (let i = 0; i <= n; i++) {
      const t = i * dt;
      while (leg < legs.length - 1 && t > legs[leg].t1) leg++;
      const l = legs[leg], share = clamp((t - l.t0) / Math.max(1e-6, l.t1 - l.t0), 0, 1), s = smooth(share);
      // the centre of pressure goes through the points of the leg one after another
      const at = share * (l.press.length - 1), j = Math.min(l.press.length - 2, Math.floor(at)), u = smooth(at - j), [a, b] = [l.press[j], l.press[j + 1]];
      pressure.push([a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u]);
      height.push(l.from.com[1] + (l.to.com[1] - l.from.com[1]) * s);
    }
    const out = [0, 1].map((axis) => {
      const start = first[axis === 0 ? 0 : 2], end = last[axis === 0 ? 0 : 2];
      const x = new Float64Array(n + 1), c = new Float64Array(n + 1), d = new Float64Array(n + 1);
      x[0] = start; x[n] = end;
      // Thomas algorithm on -k x[i-1] + (1 + 2k) x[i] - k x[i+1] = p[i]
      for (let i = 1; i < n; i++) {
        const k = height[i] / (GRAVITY * dt * dt), b = 1 + 2 * k, low = i === 1 ? 0 : -k, m = b - low * c[i - 1];
        c[i] = -k / m;
        d[i] = (pressure[i][axis] + (i === 1 ? k * start : 0) + (i === n - 1 ? k * end : 0) - low * d[i - 1]) / m;
      }
      for (let i = n - 1; i > 0; i--) x[i] = d[i] - (i < n - 1 ? c[i] * x[i + 1] : 0);
      return x;
    });
    return { dt, x: out[0], z: out[1] };
  }

  /** For every leg, how many times faster the body goes than it should: than most of what its joints can do, and than HASTE. */
  function haste({ legs, path }) {
    const out = legs.map(() => 0);
    let last = null;
    path.at.forEach((at, k) => {
      const state = skeleton.forward(skeleton.makeState(at.x, at.base)), pos = Float64Array.from(state.pos);
      if (last) {
        const turn = apart(at, path.at[k - 1]), t = (k - 0.5) * path.h;
        let most = 0;
        for (let d = 0; d < turn.length; d++) most = Math.max(most, Math.abs(turn[d]) / path.h / (0.7 * FASTEST[d]));
        for (let i = 0; i < pos.length; i += 3) most = Math.max(most, Math.hypot(pos[i] - last[i], pos[i + 1] - last[i + 1], pos[i + 2] - last[i + 2]) / path.h / HASTE);
        legs.forEach((l, i) => { if (t > l.t0 - path.h && t < l.t1 + path.h) out[i] = Math.max(out[i], most); });
      }
      last = pos;
    });
    return out;
  }

  /**
   * How much higher than planned each contact has to be on the way for the drawn skin to be on the floor: flesh that is sat on shifts
   * with every change of the hips. -> (name, time) => metres
   */
  function afloat(piece) {
    const { path, legs } = piece, long = path.h * (path.at.length - 1), count = Math.max(2, Math.round(long / 0.1)), found = {};
    // ten times a second, and right before what carries changes
    const times = [...Array.from({ length: count + 1 }, (_, i) => (i / count) * long), ...legs.slice(0, -1).map((l) => l.t1 - 1e-3)].sort((a, b) => a - b);
    for (const time of times) {
      const at = along(path, time), names = Object.keys(on(piece, time).contacts);
      if (!names.length) continue;
      lowest(skeleton.forward(skeleton.makeState(at.x, at.base)), names.map((name) => body.surface[name])).forEach((low, k) => { (found[names[k]] ??= []).push([time, -low]); });
    }
    return (name, time) => {
      const list = found[name];
      if (!list) return 0;
      let i = 0;
      while (i < list.length - 1 && list[i + 1][0] <= time) i++;
      const [t, y] = list[i], [t1, y1] = list[Math.min(i + 1, list.length - 1)];
      return time <= t || t1 === t ? y : y + (y1 - y) * (time - t) / (t1 - t);
    };
  }

  /** The pieces of a way that takes `duration`, starting at `t0` from the frame `from`. */
  function plan(path, from, t0, duration) {
    const legs = [];
    let at = from;
    for (const { to, time, lifts = [], quick = false } of path) {
      const next = solve(to, at);
      const shared = Object.fromEntries(Object.entries(at.stance.contacts).filter(([n, c]) => next.stance.contacts[n] && !lifts.includes(n) && !moved(c, next.stance.contacts[n])));
      const leaving = Object.keys(at.stance.contacts).some((n) => !shared[n] && !n.startsWith('seat'));
      const support = (contacts) => {
        const ring = hull(stances.footprint(contacts), 0.01);
        return ring.length ? ring.reduce((s, p) => [s[0] + p[0] / ring.length, s[1] + p[1] / ring.length], [0, 0]) : null;
      };
      const carried = support(shared);
      const within = (frame) => (kindOf(frame.stance) === 'seat' ? [frame.com[0], frame.com[2]] : onto(hull(stances.footprint(frame.stance.contacts), 0.015), frame.com[0], frame.com[2]));
      // before a limb that carries is taken away the weight goes off it, and a foot that steps first pushes off; where it lands it
      // catches what has begun to fall toward it
      const toward = (contacts) => {
        const own = quick ? support(Object.fromEntries(lifts.filter((n) => contacts[n]).map((n) => [n, contacts[n]]))) : null;
        return own ? [[carried[0] + (own[0] - carried[0]) * 0.8, carried[1] + (own[1] - carried[1]) * 0.8]] : [];
      };
      // Leaning back onto the hands, or pushing off from them, cannot be done in balance over the feet: the weight rocks over from one
      // to the other all the way through
      const ring = hull(stances.footprint(shared)), far = (frame) => { const p = onto(ring, frame.com[0], frame.com[2]); return Math.hypot(p[0] - frame.com[0], p[1] - frame.com[2]); };
      const rocks = !quick && ring.length > 0 && kindOf(at.stance) !== 'seat' && Math.max(far(at), far(next)) > 0.06, half = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
      if (leaving && carried) legs.push({ from: at, to: at, time: rocks ? 0.5 : 0.35, lifts: [], press: [within(at), ...toward(at.stance.contacts), rocks ? half(within(at), within(next)) : carried], shared: at.stance.contacts, quick: true, rocks });
      // what is not yet touching carries nothing: the pressure goes there once it has landed
      const takes = Object.keys(next.stance.contacts).some((n) => !at.stance.contacts[n]);
      const press = rocks ? [leaving && carried ? half(within(at), within(next)) : within(at), within(next)] : leaving && carried ? [carried, carried] : [within(at), ...(takes ? [within(at), within(at)] : []), within(next)];
      legs.push({ from: at, to: next, time, lifts, press, shared, quick, rocks });
      if (leaving && carried) legs.push({ from: next, to: next, time: 0.3, lifts: [], press: [rocks ? within(next) : carried, ...toward(next.stance.contacts), within(next)], shared: next.stance.contacts, quick: true });
      at = next;
    }
    // Time to spare goes to what can be done slowly; a step takes its own time. A body cannot be hurried much: if the way is longer
    // than the time asked for, it arrives late
    const sum = (list) => list.reduce((s, l) => s + l.time, 0);
    let slow = legs.filter((l) => !l.quick);
    const hurried = sum(legs.filter((l) => l.quick)), takes = duration > 0 ? Math.max(duration, hurried + 0.8 * sum(slow)) : 0;
    if (!slow.length && takes > hurried) legs.push((slow = [{ from: at, to: at, time: 0.01, lifts: [], press: [within(at), within(at)], shared: at.stance.contacts }])[0]);
    const pace = slow.length ? (takes - hurried) / sum(slow) : 1;
    for (const l of legs) l.time *= l.quick ? 1 : pace;
    const piece = { t0, t1: t0, legs, com: null, path: null, end: at };
    if (takes <= 0) return piece;
    const times = () => { let t = 0; for (const l of legs) { l.t0 = t; t += l.time; l.t1 = t; } return t; };
    const follow = (total, options) => {
      piece.com = lead(legs, total, from.com, at.com);
      piece.path = smoother(total, through([0, ...legs.map((l) => l.t1)], [legs[0].from, ...legs.map((l) => l.to)]), (time) => on(piece, time), options);
    };
    let total = times();
    follow(total);
    // where the body would have to move faster than people do, the way takes longer
    for (let round = 0; round < 3; round++) {
      const hurry = haste(piece);
      if (Math.max(...hurry) < 1.02) break;
      const old = piece.path, was = legs.map((l) => ({ t0: l.t0, long: l.t1 - l.t0 }));
      legs.forEach((l, i) => { l.time *= clamp(hurry[i] * 1.03, 1, 1.5); });
      total = times();
      follow(total, { first: (time) => { let i = 0; while (i < legs.length - 1 && time > legs[i].t1) i++; return along(old, was[i].t0 + clamp((time - legs[i].t0) / (legs[i].t1 - legs[i].t0), 0, 1) * was[i].long); } });
    }
    const rough = piece.path;
    follow(total, { first: (time) => along(rough, time), fine: true });
    if (lowest) {
      piece.raise = afloat(piece);
      const near = piece.path;
      follow(total, { first: (time) => along(near, time), fine: true });
    }
    piece.t1 = t0 + total;
    return piece;
  }

  const planned = new Map();

  // ---- a moment
  /** The stance on the way from `leg.from` to `leg.to`, a share `s` of it done. */
  function between(leg, s, com, raise = null) {
    const a = leg.from.stance, b = leg.to.stance, u = smooth(s), terms = [], contacts = {};
    for (const name of new Set([...Object.keys(a.contacts), ...Object.keys(b.contacts)])) {
      const p = a.contacts[name], q = b.contacts[name];
      if (p && q) {
        // a limb that is moved is down a little before the end, so that it lies still when weight comes on it
        const go = leg.shared[name] ? s : Math.min(1, s * SOONER), v = smooth(go);
        const at = { x: p.x + (q.x - p.x) * v, z: p.z + (q.z - p.z) * v, y: (p.y ?? 0) + ((q.y ?? 0) - (p.y ?? 0)) * v, heading: (p.heading ?? 0) + ((q.heading ?? 0) - (p.heading ?? 0)) * v, heel: (p.heel ?? 0.3) + ((q.heel ?? 0.3) - (p.heel ?? 0.3)) * v };
        // what carries holds hard; what is on its way may lag, so that it never pulls the body off its feet
        if (leg.shared[name]) {
          contacts[name] = { ...p, heel: at.heel, y: at.y + (raise?.(name) ?? 0) };
          terms.push(...[...stances.pins(name, contacts[name]), ...stances.resting(name, contacts[name])].map((t) => ({ ...t, w: WEIGHT.contact, planted: true })));
        } else {
          const lift = (LIFT[name.split('_')[0]] ?? 0.05) * Math.sin(Math.PI * v), air = (4 * go * (1 - go)) ** 2, w = 0.25 * WEIGHT.pin + (WEIGHT.contact - 0.25 * WEIGHT.pin) * (2 * go - 1) ** 6;
          // it leaves and lands as it stands, on the same points held in the same directions; in the air all of it is led
          terms.push(...stances.pins(name, { ...at, y: at.y + lift }).map((t) => ({ ...t, w, lands: true, axes: t.axes.map((a) => a + (1 - a) * air) })));
        }
      } else {
        // a contact taken up or let go fades in or out; the way between the two positions carries the limb until it is nearly there
        const weight = WEIGHT.contact * (p ? Math.max(0, 1 - 5 * u) : Math.max(0, 4 * u - 3)) ** 2;
        if (weight > 0.5) {
          const c = p ?? q, held = raise ? { ...c, y: (c.y ?? 0) + raise(name) } : c;
          terms.push(...[...stances.pins(name, held), ...stances.resting(name, held)].map((t) => ({ ...t, w: weight, lands: true })));
        }
      }
    }
    for (const [stance, share] of [[a, 1 - u], [b, u]]) {
      for (const [name, r] of Object.entries(stance.reaches)) {
        if (!r || (stance === a && b.reaches[name])) continue;
        const both = stance === b && a.reaches[name];
        const w = (r.w ?? WEIGHT.reach) * (both ? 1 : share * share);
        if (w > 0.05) terms.push({ ...r, w });
      }
    }
    terms.push({ kind: 'balance', at: com, atW: WEIGHT.balance * (leg.rocks ? 0.25 : 0.7), give: 0.05 });
    const x = leg.from.x.map((v, i) => v + (leg.to.x[i] - v) * u);
    return { terms, contacts, ref: { x, base: qslerp(leg.from.base, leg.to.base, u) } };
  }

  /** What a piece asks for `time` seconds after it began: { terms, ref, contacts }. */
  function on(piece, time) {
    let leg = piece.legs[0];
    for (const l of piece.legs) if (l.t0 <= time) leg = l;
    const s = clamp((time - leg.t0) / Math.max(1e-6, leg.t1 - leg.t0), 0, 1);
    const { x, z, dt } = piece.com, i = Math.min(x.length - 2, Math.floor(time / dt)), f = time / dt - i;
    return between(leg, s, [x[i] + (x[i + 1] - x[i]) * f, z[i] + (z[i + 1] - z[i]) * f], piece.raise && ((name) => piece.raise(name, time)));
  }

  /** The whole timeline as pieces of motion from the frame `standing`. -> { pieces, end, missing: Map of what -> line } */
  function prepare(timeline, standing) {
    const pieces = [], events = timeline.events, flights = events.filter((e) => e.do === 'jump' || e.do === 'turn'), missing = new Map();
    const note = (what, line) => { if (!missing.has(what)) missing.set(what, line); };
    for (const rule of timeline.rules) note('reactions (when)', rule.line);
    let frame = standing, free = 0;
    for (let i = 0; i < events.length;) {
      const t = events[i].t, now = [];
      for (; i < events.length && events[i].t <= t + 1e-9; i++) now.push(events[i]);
      const go = now.find((e) => e.do === 'go');
      // what a jump or a turn does on the way happens off the floor, which is not built
      const inAir = (e) => e.do !== 'jump' && e.do !== 'turn' && flights.some((f) => e.t >= f.t - 1e-9 && e.t < f.t + f.d - 1e-9);
      let stance = copyStance(frame.stance), duration = 0, changed = false;
      if (go) {
        const centre = frame.stance.centre, on = now.find((e) => e.do === 'on' && e.line !== go.line);
        stance = go.pose === 'stand' ? stances.stand(centre) : on ? stances.on(on.parts, centre) : copyStance(frame.stance);
        duration = go.d;
        changed = true;
      }
      for (const e of now) {
        if (e.do === 'go' || e.do === 'hold' || e.do === 'land' || (e.do === 'on' && go) || inAir(e)) continue;
        if (e.do !== 'part' && e.do !== 'look' && e.do !== 'reach') { note(NOT_YET[e.do] ?? e.do, e.line); continue; }
        for (const what of stances.apply(stance, e)) note(what, e.line);
        duration = Math.max(duration, e.d);
        changed = true;
      }
      if (!changed) continue;
      const line = (go ?? now[now.length - 1]).line;
      if (kindOf(stance) === 'unsupported') {
        const on = Object.keys(stance.contacts);
        note(UNBUILT[on.some((n) => n.startsWith('head')) ? 'head' : on.length ? 'hands' : 'nothing'], line);
        continue;
      }
      // the same way from the same position is planned once
      const key = JSON.stringify([stance, duration, [...frame.x, ...frame.base].map((v) => +v.toFixed(5)), frame.stance]), begin = Math.max(t, free);
      if (!planned.has(key)) planned.set(key, plan(route(frame.stance, stance), frame, 0, duration));
      const known = planned.get(key), piece = { ...known, t0: begin, t1: begin + known.t1 };
      for (const what of piece.end.short) note(what, line);
      pieces.push(piece);
      frame = piece.end;
      free = piece.t1;
    }
    return { pieces, end: free, missing };
  }

  return {
    stances,
    prepare,
    /** Standing, at rest. */
    start() {
      return solve(stances.stand([0, 0]), null);
    },
    plan,
    route,
    solve,
    /**
     * What the plan asks for at time `t`: { terms, ref: the numbers on the way between two positions, contacts: what carries the body }.
     * `first` is where it stands before the first piece.
     */
    moment(pieces, first, t) {
      let piece = null;
      for (const p of pieces) if (p.t0 <= t + 1e-9 && p.legs.length) piece = p;
      if (!piece) return { ...between({ from: first, to: first, shared: first.stance.contacts }, 1, [first.com[0], first.com[2]]), at: first, contacts: first.stance.contacts, held: true };
      const held = t >= piece.t1 - 1e-9;
      if (held) return { ...between({ from: piece.end, to: piece.end, shared: piece.end.stance.contacts }, 1, [piece.end.com[0], piece.end.com[2]]), at: piece.end, contacts: piece.end.stance.contacts, held };
      return { ...on(piece, t - piece.t0), at: along(piece.path, t - piece.t0), held };
    },
    advance: solver.advance,
  };
}
