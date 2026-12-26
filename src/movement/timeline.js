// Programs to timelines: moves are expanded, repeats unrolled, mirrors applied and every event given a start and a duration.
// The result is plain JSON, and the same program always gives the same one.

import { checkEvents } from './check.js';
import { MovementError, parse } from './parse.js';

const GRAVITY = 9.81, BREATH = 4, TEMPO = 120, TURN = 1.2; // m/s^2, seconds a calm breath, bpm, seconds a turn on the floor
const DEFAULT = { part: 0.5, shape: 0.5, on: 0.2, lift: 0.3, release: 0.3, land: 0.3, plant: 0.4, step: 0.5, reach: 0.6, grip: 0.5, look: 0.3, go: 1.5, strike: 0.25, block: 0.3 };
const PACE = { walk: 1.2, run: 3 }; // m/s, when a distance is given
const BUILT_IN = 'pose stand { on feet }';

/** Declarations from any number of sources: strings, or { source, firstLine } as `movementBlocks` gives them. */
export function createLibrary(...sources) {
  const library = { pose: new Map(), shape: new Map(), move: new Map(), routine: new Map() };
  /** Adds the declarations of `source` and returns them. `override` lets them replace ones of the same name. */
  library.add = (source, { firstLine = 1, override = false } = {}) => {
    const { declarations } = parse(source, { firstLine });
    for (const d of declarations) {
      if (!override && library[d.kind].has(d.name)) throw new MovementError(`${d.kind} ${d.name} is declared twice`, d.line);
      library[d.kind].set(d.name, d);
    }
    return declarations;
  };
  library.add(BUILT_IN);
  for (const s of sources) library.add(s.source ?? s, { firstLine: s.firstLine });
  return library;
}

const OTHER = { l: 'r', r: 'l', left: 'right', right: 'left' };

/**
 * The timeline of a routine, a move or a pose. `args` fills its parameters; a `$name` nothing fills stays a live input.
 * -> { name, tempo, duration, open, events: [{ t, d, do, line, ... }], rules: [{ event, events }] }
 * `person` ({ age, bmi }) decides which side of a `try` is taken.
 */
export function compile(library, name, { args = {}, person } = {}) {
  const top = library.routine.get(name) ?? library.move.get(name) ?? library.pose.get(name);
  if (!top) throw new MovementError(`there is no routine, move or pose called ${name}`);
  const rules = [];
  let steps = 0, open = false;

  const fail = (reason, s) => { throw new MovementError(reason, s?.line, s?.col); };
  const resolve = (v, env) => {
    if (!v || typeof v !== 'object' || !('var' in v)) return v;
    const bound = env.vars.get(v.var), path = v.path ?? [];
    if (bound === undefined) return { var: v.var, path };
    if ('var' in bound) return { var: bound.var, path: [...bound.path, ...path] };
    return 'num' in bound && !path.length ? bound.num : bound;
  };
  const known = (v, env, s, what) => {
    const x = resolve(v, env);
    if (typeof x === 'number') return x;
    if (x && 'num' in x) return x.num;
    return fail(`${what} has to be known before the program starts`, s);
  };
  const seconds = (d, env, s) => {
    if (d.s !== undefined) return d.s;
    if (d.beats !== undefined) return (d.beats * 60) / env.tempo;
    if (d.breaths !== undefined) return d.breaths * BREATH;
    return known(d, env, s, 'a time');
  };
  const word = (v, env, s, allowed) => {
    const x = resolve(v, env), w = typeof x === 'string' ? x : x?.word;
    if (!allowed.includes(w)) fail(`expected ${allowed.join(' or ')}`, s);
    return w;
  };
  const sideways = (dir, env) => (env.mirrored ? OTHER[dir] ?? dir : dir);
  const direction = (dir, env, s) => sideways(typeof dir === 'string' ? dir : word(dir, env, s, ['front', 'back', 'left', 'right']), env);
  const limb = (part, env, s) => {
    let side = part.side;
    if (side && typeof side === 'object') side = word(side, env, s, ['left', 'right'])[0];
    else if (side === 'lead') side = 'l';
    else if (side === 'rear') side = 'r';
    return { name: part.name, side: env.mirrored ? OTHER[side] ?? side : side };
  };
  const aim = (t, env, s) => {
    if (t.dir) return { dir: sideways(t.dir, env) };
    if (t.part) return { ...t, part: limb(t.part, env, s) };
    const x = resolve(t, env);
    if (typeof x === 'number') return fail('a number is not something to aim at', s);
    return x.word ? { dir: sideways(x.word, env) } : x;
  };
  const value = (v, env, s) => (v && typeof v === 'object' && 'var' in v ? resolve(v, env) : v);
  const description = (d, env, s) => {
    const out = { is: d.is };
    if (d.angle !== undefined) out.angle = value(d.angle, env, s);
    if (d.length !== undefined) out.length = value(d.length, env, s);
    if (d.dir !== undefined) out.dir = d.is === 'turned' ? d.dir : direction(d.dir, env, s);
    if (d.target) out.target = aim(d.target, env, s);
    return out;
  };
  const bind = (decl, given, env, s) => {
    if (given.length > decl.params.length) fail(`${decl.name} takes ${decl.params.length} value${decl.params.length === 1 ? '' : 's'}, not ${given.length}`, s);
    const vars = new Map();
    decl.params.forEach((p, i) => {
      const v = i < given.length ? resolve(given[i], env) : p.default;
      if (v !== undefined) vars.set(p.name, typeof v === 'number' ? { num: v } : v);
    });
    return vars;
  };

  const sequence = (list, t, env, out) => {
    let at = t;
    for (const s of list) at += emit(s, at, env, out);
    return at - t;
  };
  // all at once, each taking `d` unless it says otherwise
  const atOnce = (list, t, d, env, out) => { for (const s of list) emit(s, t, env, out, d); };
  // what a jump or a turn does on the way: from the start, or `at` a share of it
  const during = (list, t, d, env, out) => {
    for (const s of list) {
      const inner = s.do === 'at' ? s.body[0] : s, after = s.do === 'at' ? s.share * d : 0;
      emit(inner, t + after, env, out, Math.min(0.25 * d, d - after));
    }
  };
  const stretch = (out, from, t, factor) => {
    for (let i = from; i < out.length; i++) { out[i].t = t + (out[i].t - t) * factor; out[i].d *= factor; }
  };

  /** Adds the events of one statement and returns how long it takes. */
  function emit(s, t, env, out, fallback) {
    if (++steps > 20000) fail('this program never ends, or is far too long', s);
    const m = s.mods, over = m.over && seconds(m.over, env, s);
    const event = (d, more, kind = s.do) => {
      out.push({ t, d, do: kind, line: s.line, ...(m.quality && { quality: m.quality }), ...(m.ideally && { ideally: true }), ...(m.effort !== undefined && { effort: resolve(m.effort, env) }), ...more });
      return d;
    };
    const lasting = over ?? fallback ?? DEFAULT[s.do];
    // a block that says `over` is squeezed or stretched to fit
    const fitted = (run) => {
      const from = out.length, length = run();
      if (over === undefined || !(length > 0)) return length;
      stretch(out, from, t, over / length);
      return over;
    };
    switch (s.do) {
      case 'part': return event(lasting, { part: limb(s.part, env, s), is: s.is.map((d) => description(d, env, s)) });
      case 'shape': {
        const decl = library.shape.get(s.shape) ?? fail(`there is no shape called ${s.shape}`, s);
        atOnce(decl.body, t, lasting, { ...env, vars: new Map() }, out);
        return lasting;
      }
      case 'on': case 'lift': case 'release': case 'land': return event(lasting, { parts: s.parts.map((p) => limb(p, env, s)) });
      case 'plant': return event(lasting, {
        part: limb(s.part, env, s),
        place: s.place.map((x) => (x.beside ? { beside: limb(x.beside, env, s) } : x.dir ? { dir: sideways(x.dir, env) } : x.length !== undefined ? { length: value(x.length, env, s) } : aim(x, env, s))),
      });
      case 'step': return event(lasting, {
        part: limb(s.part, env, s),
        ...(s.to ? { to: aim(s.to, env, s) } : { dir: direction(s.dir, env, s) }),
        ...(s.length !== undefined && { length: value(s.length, env, s) }),
      });
      case 'reach': case 'grip': return event(lasting, { part: limb(s.part, env, s), target: aim(s.target, env, s) });
      case 'look': return event(lasting, { target: aim(s.target, env, s) });
      case 'go': {
        const pose = library.pose.get(s.pose) ?? fail(`there is no pose called ${s.pose}`, s);
        if (env.depth > 32) fail('moves call each other without end', s);
        const inside = { ...env, vars: bind(pose, s.args, env, s), depth: env.depth + 1 };
        event(lasting, { pose: s.pose });
        atOnce(pose.body, t, lasting, inside, out);
        return lasting;
      }
      case 'hold': return event(seconds(s.time, env, s), {});
      case 'strike': return event(lasting, { part: limb(s.part, env, s), target: aim(s.target, env, s), with: (s.with ?? []).map((p) => limb(p, env, s)) });
      case 'block': return event(lasting, { height: s.height });
      case 'keep': open = true; return event(0, { distance: value(s.distance, env, s), target: aim(s.target, env, s) });
      case 'walk': case 'run': {
        if (s.distance !== undefined) { const distance = known(s.distance, env, s, 'a distance'); return event(over ?? distance / PACE[s.do], { distance }); }
        open = true;
        return event(over ?? 0, s.target ? { target: aim(s.target, env, s) } : {});
      }
      case 'push': case 'climb': open = true; return event(over ?? 0, { target: aim(s.target, env, s) });
      case 'jump': {
        const height = known(s.height, env, s, 'the height of a jump'), flight = 2 * Math.sqrt((2 * Math.max(0, height)) / GRAVITY), d = over ?? flight;
        event(d, { height, turns: s.rotations.map((r) => ({ axis: r.axis, dir: direction(r.dir, env, s), turns: known(r.turns, env, s, 'the number of turns') })) });
        during(s.body ?? [], t, d, env, out);
        return d;
      }
      case 'flip': case 'wheel': case 'twist': case 'spin': {
        const turns = known(s.turns, env, s, 'the number of turns'), d = over ?? Math.abs(turns) * TURN;
        event(d, { axis: s.do, dir: direction(s.dir, env, s), turns, through: (s.through ?? []).map((p) => limb(p, env, s)) }, 'turn');
        during(s.body ?? [], t, d, env, out);
        return d;
      }
      case 'follow': {
        const d = m.for ? seconds(m.for, env, s) : over ?? 0;
        if (!d) open = true;
        return event(d, { clip: s.clip });
      }
      case 'call': {
        const decl = library.move.get(s.move) ?? library.routine.get(s.move) ?? fail(`there is no move called ${s.move}`, s);
        if (env.depth > 32) fail('moves call each other without end', s);
        const inside = { ...env, vars: bind(decl, s.args, env, s), tempo: decl.tempo ?? env.tempo, depth: env.depth + 1 };
        return fitted(() => sequence(decl.body, t, inside, out));
      }
      case 'together': return fitted(() => {
        let longest = 0;
        for (const x of s.body) longest = Math.max(longest, emit(x, t, env, out));
        return longest;
      });
      case 'mirror': return fitted(() => sequence(s.body, t, { ...env, mirrored: !env.mirrored }, out));
      case 'repeat': {
        const count = known(s.count, env, s, 'the number of repeats');
        if (count > 1000) fail('that is too many repeats', s);
        return fitted(() => {
          let at = t;
          for (let i = 0; i < count; i++) at += sequence(s.body, at, s.alternating && i % 2 ? { ...env, mirrored: !env.mirrored } : env, out);
          return at - t;
        });
      }
      case 'when': {
        const events = [], event0 = s.event.word ? { word: s.event.word } : resolve(s.event, env);
        sequence(s.body, 0, env, events);
        rules.push({ line: s.line, event: event0, ...(s.part && { part: limb(s.part, env, s) }), events });
        return 0;
      }
      case 'try': return fitted(() => {
        const attempt = [];
        let length = sequence(s.body, t, env, attempt);
        if (s.else && checkEvents(attempt, person).some((p) => p.severity === 'error')) {
          attempt.length = 0;
          length = sequence(s.else, t, env, attempt);
        }
        out.push(...attempt);
        return length;
      });
      case 'at': return fail("'at' only works inside a jump or a turn", s);
      default: return fail(`${s.do} cannot be run`, s);
    }
  }

  const given = top.params.map((p) => {
    const a = args[p.name];
    if (a === undefined) return p.default ?? { var: p.name, path: [] };
    if (typeof a === 'number') return { num: a };
    if (!a.startsWith('$')) return { word: a };
    const [first, ...path] = a.slice(1).split('.');
    return { var: first, path };
  });
  const env = { vars: new Map(), mirrored: false, tempo: top.tempo ?? TEMPO, depth: 0 };
  env.vars = bind(top, given, env, top);
  const events = [];
  let duration;
  if (top.kind === 'pose') {
    // a pose on its own: get there
    duration = DEFAULT.go;
    events.push({ t: 0, d: duration, do: 'go', pose: name, line: top.line });
    atOnce(top.body, 0, duration, env, events);
  } else duration = sequence(top.body, 0, env, events);
  events.sort((a, b) => a.t - b.t);
  return { name, tempo: env.tempo, duration, open, events, rules };
}
