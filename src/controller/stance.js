// A stance is what a position asks for: which skin is on the floor and where, the angles and directions stated, what reaches what.
// Statements of the movement language change a stance; `terms` turns it into wishes for the solver.

import { clamp, DEG, IDENTITY, qframe, qrotate, qy, sub, unit } from './math.js';
import { B, dof, place, skinPoint } from './skeleton.js';
import { hull, WEIGHT } from './solve.js';

const SIDES = ['l', 'r'], SIGN = { l: 1, r: -1 };
/** Which way the arm points for a word, as the chest sees it: forward and out for the left arm. */
const ARM = { overhead: [0.12, 1, 0.04], level: [1, 0, 0], side: [1, 0, 0], forward: [0.05, 0, 1], front: [0.05, 0, 1], back: [0.2, -0.75, -0.65], down: [0.16, -1, 0.02] };

export const kindOf = (stance) => {
  const c = Object.keys(stance.contacts), has = (k) => c.some((n) => n.startsWith(k));
  if (has('seat')) return 'seat';
  if (has('knee')) return 'knees';
  if (has('palm') && has('foot')) return 'hands_feet';
  if (has('foot') && !has('head')) return 'feet';
  return 'unsupported';
};

export const copyStance = (s) => ({
  ...s, contacts: Object.fromEntries(Object.entries(s.contacts).map(([k, v]) => [k, { ...v }])), values: { ...s.values }, aims: { ...s.aims }, reaches: { ...s.reaches },
});

export function createStances(body) {
  const S = body.sizes, J = body.skeleton.joints, skeleton = body.skeleton, k = (S.thigh + S.shin) / 0.87;
  // how wide the feet go in an easy stand: heavier thighs need more room
  const stanceX = clamp(0.115 + (body.person.bmi - 22) * 0.004, 0.11, 0.17);
  const kit = { stanceX, scale: k };

  // where the points of each patch are against each other, as one stands, sits or kneels on it
  const posed = (turns) => {
    const x = skeleton.neutral();
    for (const [n, v] of turns) x[dof[n]] = v * DEG;
    return skeleton.forward(skeleton.makeState(x));
  };
  const shapes = {};
  const shape = (name, state, centreOf, turn = IDENTITY) => {
    const points = Object.entries(body.contacts[name]).map(([n, p]) => [n, p, qrotate(turn, place(state, p).at)]);
    const c = centreOf(Object.fromEntries(points.map(([n, , at]) => [n, at]))), low = Math.min(...points.map(([, , at]) => at[1]));
    shapes[name] = points.map(([n, p, at]) => ({ name: n, p, rel: [at[0] - c[0], at[1] - low, at[2] - c[2]] }));
  };
  const flat = posed([]), sitting = posed([['hip_l', 90], ['hip_r', 90], ['knee_l', 90], ['knee_r', 90]]);
  const bindHeading = {};
  for (const s of SIDES) {
    shape(`foot_${s}`, flat, (at) => [flat.pos[B[s].foot * 3], 0, (at.heel[2] + at.tip[2]) / 2]);
    bindHeading[s] = Math.atan2(J[B[s].toe][0] - J[B[s].foot][0], J[B[s].toe][2] - J[B[s].foot][2]);
    // the hand laid flat, fingers ahead
    const palmAt = Object.values(body.contacts[`palm_${s}`]).map((p) => p.rest), centre = [0, 1, 2].map((i) => palmAt.reduce((t, p) => t + p[i], 0) / palmAt.length);
    const turn = qframe(body.hands[s].along, body.hands[s].normal, [0, 0, 1], [0, -1, 0]);
    const rel = Object.entries(body.contacts[`palm_${s}`]).map(([n, p]) => ({ name: n, p, rel: qrotate(turn, sub(p.rest, centre)) }));
    const low = Math.min(...rel.map((r) => r.rel[1]));
    shapes[`palm_${s}`] = rel.map((r) => ({ ...r, rel: [r.rel[0], r.rel[1] - low, r.rel[2]] }));
    shape(`knee_${s}`, posed([[`knee_${s}`, 100]]), (at) => at.a);
  }
  shape('seat', sitting, (at) => [(at.l[0] + at.r[0]) / 2, 0, (at.l[2] + at.r[2]) / 2]);
  shapes.head = [{ name: 'crown', p: body.contacts.head.crown, rel: [0, 0, 0] }];

  /** Where each point of a contact belongs: [{ p, to, axes }]. `at`: { x, z, heading, heel, y }. */
  kit.pins = (name, at) => {
    const foot = name.startsWith('foot'), s = name.slice(-1);
    const turn = qy((at.heading ?? 0) - (foot ? bindHeading[s] : 0));
    const pins = shapes[name].map(({ name: n, p, rel }) => {
      const r = qrotate(turn, rel), to = [at.x + r[0], (at.y ?? 0) + rel[1], at.z + r[2]];
      let axes = [1, 1, 1];
      if (foot) {
        const heel = at.heel ?? 0.3;
        if (n === 'heel') axes = heel < 0.2 ? [0, heel, 0] : [1, heel, 1];
        if (n === 'tip') axes = [0, 0.5, 0];
      }
      // on the way a hand may stand on its fingers: a wrist does not bend back far enough for a palm under a shoulder that is ahead of it
      if (at.fingers && n === 'wrist') axes = [0, 0, 0];
      // the seat rests on whatever is lowest; its sit bones only say where
      if (name === 'seat') axes = n === 'back' ? [0, 0, 0] : [1, 0, 1];
      if (name.startsWith('knee') && n === 'b') axes = [0, 0.5, 0];
      return { kind: 'pin', p, to, axes };
    });
    return pins;
  };
  /** What else a contact asks: a seat rests on the floor, on both sides of it. */
  const halves = [1, -1].map((g) => body.seat.filter((p) => g * p.rest[0] > 0));
  kit.resting = (name, at, w) => (name === 'seat' ? halves.map((points) => ({ kind: 'rest', points, y: at.y ?? 0, ...(w !== undefined && { w }) })) : []);
  /** The floor under a set of contacts, as points [x, z]. */
  kit.footprint = (contacts) => Object.entries(contacts).flatMap(([name, at]) => kit.pins(name, at).filter((t) => t.axes[0] && (t.to[1] - (at.y ?? 0) < 0.03 || name === 'seat')).map((t) => [t.to[0], t.to[2]]));

  /** A foot placement: `heading` is which way it points, + toward the body's left. */
  const foot = (s, x, z, turnedOut = 7) => ({ x, z, heading: SIGN[s] * turnedOut * DEG });

  kit.stand = (centre = [0, 0]) => ({
    centre: [...centre],
    contacts: { foot_l: foot('l', centre[0] + stanceX, centre[1]), foot_r: foot('r', centre[0] - stanceX, centre[1]) },
    values: {}, aims: {}, reaches: {}, hips: null, shift: [0, 0],
  });
  const palm = (s, x, z) => ({ x, z, heading: SIGN[s] * 4 * DEG });
  kit.palm = palm;
  kit.foot = foot;

  /** A fresh stance on the parts a pose says carry it. */
  kit.on = (parts, centre = [0, 0]) => {
    const s = kit.stand(centre), [cx, cz] = centre;
    s.contacts = {};
    const want = (name, side) => parts.some((p) => p.name === name && (p.side === side || p.side === 'both' || p.side === null));
    const feet = SIDES.filter((x) => want('foot', x)), hands = SIDES.filter((x) => want('hand', x)), knees = SIDES.filter((x) => want('knee', x));
    const shoulder = Math.abs(J[B.l.arm][0]) * 1.15;
    for (const x of feet) s.contacts[`foot_${x}`] = foot(x, cx + (feet.length === 1 ? 0.02 * SIGN[x] : SIGN[x] * stanceX), cz);
    for (const x of hands) s.contacts[`palm_${x}`] = palm(x, cx + SIGN[x] * shoulder, cz + 0.4 * k);
    for (const x of knees) s.contacts[`knee_${x}`] = { x: cx + SIGN[x] * stanceX, z: cz };
    if (want('seat', null)) s.contacts.seat = { x: cx, z: cz - 0.38 * k };
    if (want('head', null)) s.contacts.head = { x: cx, z: cz };
    if (hands.length && feet.length) {
      // hands well ahead of where one crouched, as far as wrists that bend no further need them; feet stepped back: about the length of
      // a plank less the fold at the hips
      const front = cz + 0.6 * k, long = 0.68 * body.person.height;
      for (const x of hands) s.contacts[`palm_${x}`] = palm(x, cx + SIGN[x] * shoulder, front);
      for (const x of feet) s.contacts[`foot_${x}`] = { ...foot(x, cx + SIGN[x] * stanceX, front - long), heel: 0.04 };
    }
    return s;
  };

  // ---- statements
  const aim = (stance, key, bone, axis, to, w = WEIGHT.aim, frame) => { stance.aims[key] = { kind: 'aim', bone, axis, to: unit(to), w, ...(frame !== undefined && { in: frame }) }; };
  const value = (stance, name, v, w = WEIGHT.angle) => { stance.values[name] = [v, w]; };
  const armAxis = (s, seg) => unit(sub(J[B[s][seg === 'arm' ? 'forearm' : 'hand']], J[B[s][seg]]));
  const palmCentre = (s) => {
    const p = body.contacts[`palm_${s}`], at = [0, 1, 2].map((i) => Object.values(p).reduce((t, q) => t + q.rest[i], 0) / 4);
    return skinPoint(J, at, [B[s].hand], [1]);
  };
  const soleCentre = (s) => {
    const p = body.contacts[`foot_${s}`];
    return skinPoint(J, [0, 1, 2].map((i) => (p.heel.rest[i] + p.ballIn.rest[i] + p.ballOut.rest[i]) / 3), [B[s].foot], [1]);
  };
  const ankle = (s) => skinPoint(J, J[B[s].foot], [B[s].calf], [1]);
  const kneeJoint = (s) => skinPoint(J, J[B[s].calf], [B[s].thigh], [1]);
  /** A place on the body named by a target, for the limb on side `s`. */
  const onSelf = (target, s) => {
    if (!target.part) return null;
    const { name, side } = target.part, x = side === 'both' || side === null ? s : side, inside = target.place === 'inside';
    if (name === 'knee') return body.anchors[inside ? `knee_inside_${x}` : `knee_${x}`];
    if (name === 'shin' || name === 'leg') return body.anchors[`shin_${x}`];
    if (name === 'hip' || name === 'hips') return body.anchors[`hip_${x}`];
    if (name === 'chin') return body.anchors.chin;
    if (name === 'head') return body.anchors.crown;
    return null;
  };

  const arms = (stance, s, word) => {
    const [out, up, ahead] = ARM[word], to = [SIGN[s] * out, up, ahead], level = word === 'level' || word === 'side';
    // level and side are measured against the floor, the others against the trunk
    aim(stance, `arm_${s}`, B[s].arm, armAxis(s, 'arm'), to, WEIGHT.aim, level ? undefined : B.chest);
    aim(stance, `forearm_${s}`, B[s].forearm, armAxis(s, 'forearm'), to, WEIGHT.aim * 0.4, level ? undefined : B.chest);
    // from the collarbone too
    if (word === 'overhead') value(stance, `shrug_${s}`, 25 * DEG, 0.6);
  };

  function legsCrossed(stance) {
    const seat = stance.contacts.seat ?? { x: stance.centre[0], z: stance.centre[1] };
    // knees out and forward as far as the thigh reaches, each shin back in to the middle
    const out = S.hipWidth / 2 + S.thigh * Math.sin(48 * DEG), ahead = S.thigh * Math.cos(48 * DEG);
    for (const s of SIDES) {
      const g = SIGN[s], front = s === 'l';
      stance.reaches[`knee_${s}`] = { kind: 'pin', p: kneeJoint(s), to: [seat.x + g * out, 0.13 * k, seat.z + ahead], axes: [1, 0.4, 1], w: 9 };
      // one shin in front of the other, so that they cross
      stance.reaches[`ankle_${s}`] = { kind: 'pin', p: ankle(s), to: [seat.x + g * (out - 0.97 * S.shin), (front ? 0.085 : 0.06) * k, seat.z + ahead + (front ? 0.06 : -0.07) * k], axes: [1, 1, 1], w: 14 };
      value(stance, `hipTurn_${s}`, 55 * DEG, 0.6);
      value(stance, `point_${s}`, 30 * DEG, 0.4);
      // the feet lie on the floor, and carry some of the sitter
      stance.reaches[`rest_${s}`] = { kind: 'rest', points: body.parts.find((p) => p.name === `foot_${s}`).under, y: 0, w: 20 };
    }
  }

  /** Applies one statement. Returns what of it cannot be performed, as a list of phrases. */
  kit.apply = (stance, e) => {
    const missing = [];
    if (e.do === 'on') return missing; // the contacts are chosen before the rest is applied
    if (e.do === 'look') {
      const d = e.target.dir;
      if (!d) return ['looking at something in the world'];
      value(stance, 'turn', (d === 'left' ? 70 : d === 'right' ? -70 : 0) * DEG, 1.5);
      value(stance, 'nod', (d === 'down' ? 35 : d === 'up' ? -35 : 0) * DEG, 1);
      return missing;
    }
    if (e.do === 'reach') {
      const { name, side } = e.part, sides = side === 'l' || side === 'r' ? [side] : SIDES;
      for (const s of sides) {
        const target = onSelf(e.target, s);
        if (!target || (name !== 'hand' && name !== 'fist' && name !== 'foot')) { missing.push(`reaching ${name} to there`); continue; }
        if (name === 'foot') {
          // the sole against the place, toes down
          delete stance.contacts[`foot_${s}`];
          stance.reaches[`foot_${s}`] = { kind: 'join', a: soleCentre(s), b: target, offset: [0, 0, 0] };
          aim(stance, `sole_${s}`, B[s].foot, [0, -1, 0], [-SIGN[s], 0, 0], 0.7);
          aim(stance, `toes_${s}`, B[s].foot, [0, 0, 1], [0, -1, 0.15], 0.7);
        } else stance.reaches[`hand_${s}`] = { kind: 'join', a: palmCentre(s), b: target, offset: [0, 0.015, 0], w: 30 };
      }
      return missing;
    }
    if (e.do !== 'part') return [e.do];
    const { name, side } = e.part, sides = side === 'l' || side === 'r' ? [side] : SIDES, soft = e.ideally ? 0.25 : 1;
    for (const d of e.is) {
      const angle = (typeof d.angle === 'number' ? d.angle : 0) * DEG, len = typeof d.length === 'number' ? d.length : undefined, outward = d.dir === 'in' ? -1 : 1;
      const each = (key, v, w = WEIGHT.angle) => { for (const s of sides) value(stance, `${key}_${s}`, typeof v === 'function' ? v(s) : v, w * soft); };
      const feet = () => sides.filter((s) => stance.contacts[`foot_${s}`]);
      let done = true;
      if (name === 'hips' || name === 'hip') {
        if (d.is === 'bent') each('hip', angle);
        else if (d.is === 'straight') each('hip', 0);
        else if (d.is === 'low') stance.hips = { y: S.pelvisHeight - (len ?? 0.35), w: 12 * soft };
        else if (d.is === 'high') stance.hips = { y: S.pelvisHeight * 1.02, w: 2.5 * soft };
        else if (d.is === 'sway') stance.shift = [(d.dir === 'left' ? 1 : -1) * (len ?? 0), 0];
        else if (d.is === 'turned') each('hipTurn', outward * angle);
        else done = false;
      } else if (name === 'knee' || name === 'leg' || name === 'foot') {
        if (d.is === 'bent') {
          each('knee', angle);
          // a bent leg that stands keeps its shin near upright
          if (angle > 45 * DEG) for (const s of feet()) aim(stance, `shin_${s}`, B[s].calf, unit(sub(J[B[s].foot], J[B[s].calf])), [0, -1, 0], 0.5 * soft);
        } else if (d.is === 'straight') each('knee', 0);
        else if (d.is === 'turned' && name === 'foot') {
          for (const s of sides) {
            const c = stance.contacts[`foot_${s}`];
            if (c) c.heading = SIGN[s] * outward * angle; else value(stance, `hipTurn_${s}`, outward * angle);
          }
        } else if (d.is === 'turned') {
          // the knee points out: the thigh swings round to the side
          for (const s of sides) aim(stance, `thigh_${s}`, B[s].thigh, unit(sub(J[B[s].calf], J[B[s].thigh])), [SIGN[s] * Math.sin(outward * angle), -0.75, Math.cos(angle)], 0.8 * soft);
          each('hipTurn', outward * angle, 0.5);
        } else if (d.is === 'apart') {
          const half = len !== undefined ? len / 2 : null;
          if (half !== null && feet().length) for (const s of feet()) stance.contacts[`foot_${s}`].x = stance.centre[0] + SIGN[s] * half;
          else each('spread', half !== null ? Math.asin(clamp(half / (S.thigh + S.shin), 0, 1)) : angle / 2);
        } else if (d.is === 'together' && name === 'foot') {
          for (const s of feet()) stance.contacts[`foot_${s}`].x = stance.centre[0] + SIGN[s] * 0.075;
        } else if (d.is === 'raised') each('hip', 90 * DEG);
        else if (d.is === 'crossed' && name === 'leg' && stance.contacts.seat) legsCrossed(stance);
        else if ((d.is === 'front' || d.is === 'back') && name === 'foot' && feet().length) {
          const half = ((d.is === 'front' ? 1 : -1) * (len ?? 0.3)) / 2;
          for (const s of SIDES) if (stance.contacts[`foot_${s}`]) stance.contacts[`foot_${s}`].z = stance.centre[1] + (sides.includes(s) ? half : -half);
        } else done = false;
      } else if (name === 'arm' || name === 'hand' || name === 'fist') {
        if (name === 'fist') for (const s of sides) stance.reaches[`fist_${s}`] ??= null;
        if (ARM[d.is]) for (const s of sides) { if (!stance.contacts[`palm_${s}`]) arms(stance, s, d.is); else if (d.is === 'overhead') arms(stance, s, d.is); }
        else if (d.is === 'straight') each('elbow', 0);
        else if (d.is === 'bent') each('elbow', angle);
        else if (d.is === 'together' && sides.length === 2) {
          stance.reaches.palms = { kind: 'join', a: palmCentre('l'), b: palmCentre('r'), offset: [0.026, 0, 0], w: 45 };
          for (const s of SIDES) aim(stance, `palm_${s}`, B[s].hand, body.hands[s].normal, [-SIGN[s], 0, 0], 1.6);
        } else if (d.is === 'to') {
          for (const s of sides) {
            const target = onSelf(d.target, s);
            if (!target) { missing.push(`reaching for that with the ${name}`); continue; }
            const chin = d.target.part.name === 'chin';
            stance.reaches[`hand_${s}`] = { kind: 'join', a: palmCentre(s), b: target, offset: chin ? [SIGN[s] * 0.055, -0.03, 0.075] : [0, 0.018, 0], w: 30 };
            if (d.target.part.name === 'knee') aim(stance, `palm_${s}`, B[s].hand, body.hands[s].normal, [0, -1, 0], 0.35);
          }
        } else done = false;
      } else if (name === 'elbow') {
        if (d.is === 'bent') each('elbow', angle);
        else if (d.is === 'straight') each('elbow', 0);
        else if (d.is === 'down' || d.is === 'back') for (const s of sides) aim(stance, `arm_${s}`, B[s].arm, armAxis(s, 'arm'), [SIGN[s] * 0.2, -1, d.is === 'back' ? -0.5 : 0.25], 0.7, B.chest);
        else done = false;
      } else if (name === 'spine' || name === 'back' || name === 'chest') {
        if (d.is === 'curled') value(stance, 'spineFlex', angle, WEIGHT.angle * soft);
        else if (d.is === 'arched') value(stance, 'spineFlex', -angle, WEIGHT.angle * soft);
        else if (d.is === 'straight') for (const n of ['spineFlex', 'spineTwist', 'spineSide']) value(stance, n, 0, WEIGHT.angle * soft);
        else if (d.is === 'twisted') value(stance, 'spineTwist', (d.dir === 'left' ? 1 : -1) * angle, WEIGHT.angle * soft);
        else done = false;
      } else done = false;
      if (!done) missing.push(`'${d.is}' for the ${name}`);
    }
    return missing;
  };

  /** What the solver is asked to meet for a stance held still. */
  kit.terms = (stance) => {
    const terms = [], kind = kindOf(stance);
    for (const [name, at] of Object.entries(stance.contacts)) terms.push(...kit.pins(name, at).map((t) => ({ ...t, contact: true })), ...kit.resting(name, at).map((t) => ({ ...t, contact: true })));
    for (const [name, [to, w]] of Object.entries(stance.values)) terms.push({ kind: 'value', i: dof[name], to, w });
    terms.push(...Object.values(stance.aims), ...Object.values(stance.reaches).filter(Boolean));
    if (stance.hips) terms.push({ kind: 'value', i: dof.y, to: stance.hips.y, w: stance.hips.w });
    // nothing is bent, twisted or hunched that is not asked to be
    for (const [n, w] of [['spineFlex', 0.6], ['spineTwist', 1], ['spineSide', 1], ['nod', 0.4], ['turn', 0.4], ['tilt', 0.8]]) if (!stance.values[n]) terms.push({ kind: 'value', i: dof[n], to: 0, w });
    for (const s of SIDES) for (const n of ['shrug', 'reach']) if (!stance.values[`${n}_${s}`]) terms.push({ kind: 'value', i: dof[`${n}_${s}`], to: 0, w: 0.8 });
    // hips square to the front
    terms.push({ kind: 'aim', bone: B.pelvis, axis: [1, 0, 0], to: [1, 0, 0], w: 0.5 });
    if (kind === 'feet' || kind === 'seat' || kind === 'knees') terms.push({ kind: 'aim', bone: B.chest, axis: [0, 1, 0], to: [0, 1, 0], w: kind === 'seat' ? 0.9 : 0.35 });
    for (const s of SIDES) {
      if (stance.contacts[`palm_${s}`]) continue;
      // arms that nothing is asked of hang
      if (!stance.aims[`arm_${s}`] && !stance.reaches[`hand_${s}`] && !stance.reaches.palms) {
        terms.push({ kind: 'aim', bone: B[s].arm, axis: armAxis(s, 'arm'), to: unit([SIGN[s] * 0.17, -1, 0.03]), w: 0.45, in: B.chest });
        if (!stance.values[`elbow_${s}`]) terms.push({ kind: 'value', i: dof[`elbow_${s}`], to: 14 * DEG, w: 0.3 });
      }
    }
    // a leg that stands and is asked nothing is straight
    const { foot_l: left, foot_r: right } = stance.contacts, wide = left && right && Math.hypot(left.x - right.x, left.z - right.z) > 0.7;
    if (kind === 'feet') for (const s of SIDES) if (stance.contacts[`foot_${s}`] && !stance.values[`knee_${s}`] && !stance.hips) terms.push({ kind: 'value', i: dof[`knee_${s}`], to: 3 * DEG, w: wide ? 0.8 : 0.7 });
    const ring = hull(kit.footprint(stance.contacts), 0.02);
    const centre = ring.reduce((a, p) => [a[0] + p[0] / ring.length, a[1] + p[1] / ring.length], [0, 0]);
    // seated, the legs that lie on the floor carry too: no pull to the middle of the sit bones
    terms.push({ kind: 'balance', ring: kind === 'seat' ? null : ring, at: kind === 'seat' ? [centre[0], centre[1] + 0.02 * k] : [centre[0] + stance.shift[0], centre[1] + stance.shift[1]], atW: kind === 'feet' && !stance.shift[0] ? 0.8 : stance.shift[0] ? 20 : kind === 'seat' ? 12 : 4 });
    return terms;
  };

  /** Points the limbs of a guess roughly where the stance wants them, so that the search starts on the right side of things. */
  function towards(x, stance) {
    const swing = (s, direction) => { [x[dof[`swingA_${s}`]], x[dof[`swingB_${s}`]]] = skeleton.swingOf(s, direction); };
    const set = (s, values) => { for (const [n, v] of Object.entries(values)) x[dof[`${n}_${s}`]] = v * DEG; };
    for (const s of SIDES) {
      const g = SIGN[s], arm = stance.aims[`arm_${s}`], hand = stance.reaches[`hand_${s}`];
      if (arm) swing(s, arm.to);
      else if (hand && hand.offset[2] > 0.05) { swing(s, [g * 0.15, -0.85, 0.5]); set(s, { elbow: 135 }); }
      else if (hand) { swing(s, [g * 0.3, -0.85, 0.45]); set(s, { elbow: 30 }); }
      if (stance.reaches[`foot_${s}`]) set(s, { hip: 50, spread: 40, hipTurn: 60, knee: 135, point: 20 });
      for (const [n, [v]] of Object.entries(stance.values)) if (n.endsWith(`_${s}`) && /^(knee|hip|elbow)_/.test(n)) x[dof[n]] = v;
    }
  }

  /** Starting guesses to search from, by the kind of stance. */
  kit.seeds = (stance) => {
    const kind = kindOf(stance), make = (turns, height, pitch = 0) => {
      const x = skeleton.neutral();
      if (kind !== 'hands_feet') towards(x, stance);
      for (const [n, v] of turns) for (const s of n.endsWith('_') ? SIDES : ['']) x[dof[n + s]] = v * DEG;
      const at = Object.values(stance.contacts);
      x[0] = at.reduce((t, c) => t + c.x, 0) / at.length;
      x[2] = at.reduce((t, c) => t + c.z, 0) / at.length;
      x[1] = height;
      return { x, base: [Math.sin((pitch * DEG) / 2), 0, 0, Math.cos((pitch * DEG) / 2)] };
    };
    const low = S.pelvisHeight;
    if (kind === 'seat') return [make([['hip_', 95], ['knee_', 100]], 0.13), make([['hip_', 100], ['knee_', 135], ['spread_', 45], ['hipTurn_', 50]], 0.13)];
    if (kind === 'hands_feet') {
      const overhead = [['swingA_', 0]];
      const x = make([['hip_', 85], ['knee_', 8], ...overhead], low * 0.82, 115);
      for (const s of SIDES) { const [a, c] = skeleton.swingOf(s, [SIGN[s] * 0.12, 1, 0.05]); x.x[dof[`swingA_${s}`]] = a; x.x[dof[`swingB_${s}`]] = c; }
      return [x, make([['hip_', 115], ['knee_', 110]], low * 0.45, 40)];
    }
    if (kind === 'knees') return [make([['knee_', 90]], low * 0.55)];
    return [make([], low), make([['hip_', 70], ['knee_', 80], ['point_', -20]], low * 0.7, 20)];
  };

  return kit;
}
