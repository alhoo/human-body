// Can the body that will run a program do what it says? So far: what each part can be asked, and whether stated angles are inside
// this person's joint ranges. Balance, forces, strength, air time and limbs passing through each other are not checked yet.

import { hipFlexionLimit, personLimits } from '../limits.js';

export const UNCHECKED = Object.freeze(['balance', 'forces at the floor', 'strength', 'time in the air', 'limbs passing through each other']);

const words = (s) => new Set(s.split(' '));
const MEANS = {
  hips: words('bent straight low high sway'), hip: words('bent straight'),
  knee: words('bent straight turned'),
  leg: words('bent straight apart crossed raised turned'),
  foot: words('apart turned front back together to'),
  toe: words('to straight'),
  shin: words('to'),
  arm: words('bent straight overhead back down forward front side level together swing to'),
  shoulder: words('back down forward raised'),
  elbow: words('bent straight down back to'),
  hand: words('overhead together to forward front back down side'),
  fist: words('overhead together to forward front back down side'),
  spine: words('curled arched straight twisted'), back: words('curled arched straight twisted'), chest: words('curled arched straight twisted'),
  head: words('straight turned twisted to'), chin: words('down raised to'),
  seat: words('to low high'),
};

/** Problems in a list of timeline events: [{ line, severity: 'error' | 'warning', message }]. */
export function checkEvents(events, { age, bmi } = {}) {
  const L = personLimits({ age, bmi }), problems = [], seen = new Set(), instants = new Map();
  const report = (e, message) => {
    const severity = e.ideally ? 'warning' : 'error', key = `${e.line}|${message}`;
    if (!seen.has(key)) { seen.add(key); problems.push({ line: e.line, severity, message }); }
  };
  const within = (e, angle, max, what) => {
    if (typeof angle !== 'number') return;
    if (angle > max + 1e-9) report(e, `${what} ${Math.round(max)}° at most, this asks for ${angle}°`);
  };
  for (const e of events) {
    if (e.do !== 'part') continue;
    const { name } = e.part;
    for (const d of e.is) {
      if (!MEANS[name]?.has(d.is)) { report(e, `'${d.is}' means nothing for the ${name}`); continue; }
      if (d.is === 'bent') {
        if (name === 'hips' || name === 'hip') { within(e, d.angle, L.hip.flex, 'the hip bends'); within(e, -d.angle, L.hip.ext, 'the hip stretches back'); }
        else {
          const elbow = name === 'arm' || name === 'elbow';
          if (d.angle < 0) report(e, `the ${elbow ? 'elbow' : 'knee'} does not bend backwards`);
          within(e, d.angle, elbow ? L.elbow.flex : L.knee.flex, `the ${elbow ? 'elbow' : 'knee'} bends`);
        }
      }
      if (d.is === 'curled') within(e, d.angle, L.spine.flex, 'the back curls');
      if (d.is === 'arched') within(e, d.angle, L.spine.ext, 'the back arches');
      if (d.is === 'twisted' && name !== 'head') within(e, d.angle, L.spine.twist, 'the back twists');
      if (d.is === 'apart' && name === 'leg') within(e, d.angle, 2 * L.hip.abd, 'the legs open');
      // a turned knee is partly the hip moving sideways, so only feet are judged
      if (d.is === 'turned' && name === 'foot') within(e, d.angle, (d.dir === 'out' ? L.hip.extRot : L.hip.intRot) + L.ankle.torsion, `a foot turns ${d.dir}`);
    }
    // the hamstrings: hips and knees asked for at the same moment
    const at = instants.get(e.t) ?? instants.set(e.t, {}).get(e.t);
    for (const d of e.is) {
      if (d.is === 'bent' && (name === 'hips' || name === 'hip') && typeof d.angle === 'number' && d.angle > hipFlexionLimit(0, L)) at.folded = { e, angle: d.angle };
      if (d.is === 'straight' && (name === 'knee' || name === 'leg')) at.straight = e;
    }
  }
  for (const { folded, straight } of instants.values()) {
    if (folded && straight) report(straight.ideally ? straight : folded.e, `with straight knees the hip stops near ${Math.round(hipFlexionLimit(0, L))}°, this asks for ${folded.angle}°`);
  }
  return problems.sort((a, b) => a.line - b.line);
}

/** -> { ok, problems, unchecked }. `person`: { age, bmi } of who will run it. */
export function check(timeline, person) {
  const problems = checkEvents([...timeline.events, ...timeline.rules.flatMap((r) => r.events)], person);
  return { ok: !problems.some((p) => p.severity === 'error'), problems, unchecked: UNCHECKED };
}
