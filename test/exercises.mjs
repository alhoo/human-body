// Lunges, curls and push-ups on any body: hands and feet stay where they are put, the body keeps its balance, the loads are those of
// mechanics and of published measurements, and the muscles that these exercises are done for do the work.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createCurl } from '../src/curl.js';
import { GRAVITY, jointLoads } from '../src/jointLoads.js';
import { createLunge } from '../src/lunge.js';
import { MUSCLE_NAMES, channelOf, muscleForces } from '../src/muscleForce.js';
import { createPoser, id } from '../src/poser.js';
import { createPushUp } from '../src/pushUp.js';

const up = (f) => f[1], cm = (x) => `${(x * 100).toFixed(1)} cm`, angle = (a, b, c) => { const u = a.map((x, i) => x - b[i]), v = c.map((x, i) => x - b[i]); return 180 - (Math.acos(u.reduce((t, x, i) => t + x * v[i], 0) / Math.hypot(...u) / Math.hypot(...v)) * 180) / Math.PI; };

/** No joint may jump, and a round ends as it began. */
function runsOn(actor, motion) {
  const all = () => { actor.root.updateMatrixWorld(true); return actor.character.bones.slice(0, 40).flatMap((b) => b.matrixWorld.elements.slice(12, 15)); }, dt = 1 / 60; let last = null, before = null, worst = 0;
  for (let t = 0; t < motion.period; t += dt) { motion.pose(t); const now = all(); if (before) now.forEach((x, i) => { worst = Math.max(worst, Math.abs(x - 2 * last[i] + before[i]) / dt ** 2); }); before = last; last = now; }
  assert.ok(worst < 60, `a joint is jerked with ${worst.toFixed(0)} m/s²`);
  motion.pose(0.4); const a = all(); motion.pose(0.4 + motion.period); all().forEach((x, i) => assert.ok(Math.abs(x - a[i]) < 1e-4, 'the second round is not like the first'));
}
/** Lowest point of the skin that follows some bones, and of what is not to touch the floor. */
function skins(actor) {
  const body = createPoser(actor), part = (test) => { const which = body.skinOf(test); return () => body.skinAt(which).reduce((l, p) => Math.min(l, p[1]), Infinity); };
  return { body, L: part((n) => /_L_(Foot|Toe0)$/.test(n)), R: part((n) => /_R_(Foot|Toe0)$/.test(n)), palms: ['L', 'R'].map((s) => part((n) => n === `Bip01_${s}_Hand`)), hands: part((n) => /_Hand$|_hand_/.test(n)), trunk: part((n) => /_(Pelvis|Spine\d?|Neck|Head|Thigh)$/.test(n)) };
}
const undone = (force, most) => { for (const w of force.ways) assert.ok(force.undone[w] < most, `${w}: ${force.undone[w].toFixed(1)} Nm left undone`); };

export function checkExercises(body, { strong = true } = {}) {
  const { name, actor, inside } = body;

  test(`${name}, lunging: long steps over feet that stay put`, () => {
    const lunge = createLunge(actor), L = jointLoads(actor, lunge), weight = L.kg * GRAVITY, skin = skins(actor), half = lunge.period / 2, n = L.frames; runsOn(actor, lunge);
    assert.ok(lunge.reach < 0.002, `a foot is ${cm(lunge.reach)} out of reach`);
    for (const k of lunge.knees) assert.ok(k > 88 && k < 112, `a knee bends by ${k.toFixed(0)}°`);
    assert.ok(L.missing.force < 0.005 && L.missing.moment < 0.02, `not explained by the feet: ${L.missing.force.toFixed(4)}, ${L.missing.moment.toFixed(4)}`);
    for (const [s, from] of [['L', 0], ['R', half]]) {
      // the ball of the foot from flat on the floor until it leaves; -> how far it wanders
      const toe = []; for (let u = 0.12; u < 1.7; u += 0.04) { const t = from + u * half; const went = lunge.pose(t); actor.root.updateMatrixWorld(true); assert.ok(Math.abs(skin[s]()) < 0.005, `foot ${s} is ${cm(skin[s]())} over the floor at ${u.toFixed(2)}`); const p = actor.character.bones[id(`${s}_Toe0`)].matrixWorld.elements; toe.push([p[12], p[14] + went]); }
      for (const k of [0, 1]) { const x = toe.map((p) => p[k]); assert.ok(Math.max(...x) - Math.min(...x) < 0.012, `foot ${s} slides by ${cm(Math.max(...x) - Math.min(...x))}`); }
      const o = s === 'L' ? 'R' : 'L', low = Math.round(((from + 0.4 * half) / lunge.period) * n) % n, knee = L.at[`${o}_Calf`][low][1]; assert.ok(knee > 0.07 && knee < 0.13, `the back knee is ${cm(knee)} over the floor`);
      const press = L.ground[s].map(up); assert.ok(Math.max(...press) < 1.4 * weight && Math.min(...press) > -1e-6, `foot ${s} presses with ${(Math.max(...press) / weight).toFixed(2)} x body weight`);
    }
  });

  test(`${name}, lunging: buttock and thigh of the front leg do most`, () => {
    const lunge = createLunge(actor), force = muscleForces(actor, inside, lunge), half = lunge.period / 2, most = (m, s, [a, b]) => { let x = 0; for (let u = a; u <= b; u += 0.02) x = Math.max(x, force.at((s === 'L' ? 0 : half) + u * half)[channelOf(m, s)]); return x; };
    if (strong) undone(force, 4);
    const kg = force.loads.kg; for (const s of 'LR') {
      // measured, in Nm/kg: at the bottom of a lunge with a barbell of a quarter of the body's weight about 1.5 to 2.2 at the front hip and 1.4 to 1.8 at
      // the back knee (Schütz et al. 2012, ISBS); in walking lunges without one at most about 2.2 at the hip and 1.3 at the knee (Park et al. 2016, ISBS)
      for (const [j, a, b] of [['Thigh', 1, 2.3], ['Calf', 1.2, 2.2], ['Foot', 0.5, 1.6]]) { const top = Math.max(...force.loads.moments[`${s}_${j}`].map((m) => (j === 'Calf' ? -m[0] : m[0]) / kg)); assert.ok(top > a && top < b, `${j} ${s}: up to ${top.toFixed(2)} Nm/kg`); }
      for (const m of ['gluteus maximus', 'vastus']) { const works = most(m, s, [0.1, 0.65]), rests = most(m, s, [1.75, 1.9]); assert.ok(works > 0.2 && works > rests * 3, `${m} ${s}: ${(works * 100).toFixed(0)}% in front, ${(rests * 100).toFixed(0)}% in the air`); }
    }
  });

  test(`${name}, curling: the dumbbells pull at the elbows as mechanics says`, () => {
    const curl = createCurl(actor), L = jointLoads(actor, curl), empty = jointLoads(actor, { ...curl, held: [] }), skin = skins(actor), n = L.frames; runsOn(actor, curl);
    assert.ok(curl.kg >= 2 && curl.kg <= 14 && curl.elbow >= 100, `${curl.kg} kg, elbow ${curl.elbow}°`);
    assert.ok(L.missing.force < 0.005 && L.missing.moment < 0.005, `not explained by the feet: ${L.missing.force.toFixed(4)}, ${L.missing.moment.toFixed(4)}`);
    const sum = L.ground.L.reduce((t, f, i) => t + f[1] + L.ground.R[i][1], 0) / n / GRAVITY; assert.ok(Math.abs(sum - L.kg - 2 * curl.kg) < 0.1, `the feet carry ${sum.toFixed(1)} kg`);
    curl.held.forEach(({ side: s, at, kg }) => {
      const i = Math.round((1.42 / curl.period) * n), rest = skin.body.V(id(`${s}_Hand`)), hang = skin.body.V(0).fromArray(at).sub(rest).applyQuaternion(L.turn[`${s}_Hand`][i]), ahead = L.at[`${s}_Hand`][i][2] + hang.z - L.at[`${s}_Forearm`][i][2], more = L.moments[`${s}_Forearm`][i][0] - empty.moments[`${s}_Forearm`][i][0];
      assert.ok(Math.abs(Math.abs(more) - kg * GRAVITY * ahead) < 0.12 * kg * GRAVITY * 0.3, `elbow ${s}, held at the top: ${more.toFixed(1)} Nm for ${kg} kg ${cm(ahead)} in front of it`); // but for the last of the movement
    });
    const near = skin.body.skinOf((x) => /_(Pelvis|Spine\d?|Thigh|Neck|Head)$/.test(x)), axis = skin.body.V(0);
    for (let k = 0; k <= 8; k++) { curl.pose((k / 8) * 1.4); const all = skin.body.skinAt(near); for (const h of curl.held) { const bone = actor.character.bones[id(`${h.side}_Hand`)], c = skin.body.V(0).fromArray(h.at).sub(skin.body.V(id(`${h.side}_Hand`))).applyMatrix4(bone.matrixWorld); axis.fromArray(h.axis).transformDirection(bone.matrixWorld); for (const e of [-1, 1]) { const o = c.clone().addScaledVector(axis, (e * (h.grip + h.thick)) / 2); for (const p of all) { const d = [p[0] - o.x, p[1] - o.y, p[2] - o.z], a = d[0] * axis.x + d[1] * axis.y + d[2] * axis.z, r = Math.sqrt(Math.max(0, d[0] ** 2 + d[1] ** 2 + d[2] ** 2 - a * a)); assert.ok(r > h.radius - 0.002 || Math.abs(a) > h.thick / 2 - 0.002, `a dumbbell cuts into the body at ${k}/8`); } } } }
    const force = muscleForces(actor, inside, curl), at = force.at(0.62); undone(force, 1.5);
    for (const s of 'LR') { for (const [m, least] of [['biceps brachii', 0.2], ['brachialis', 0.12], ['brachioradialis', 0.12]]) assert.ok(at[channelOf(m, s)] > least, `${m} ${s}: ${(at[channelOf(m, s)] * 100).toFixed(0)}%`); assert.ok(at[channelOf('triceps brachii', s)] < 0.05, 'the triceps works against the curl'); }
    const heavy = muscleForces(actor, inside, createCurl(actor, { kg: curl.kg * 1.5 })), most = (f) => Math.max(...f.needs.map((x) => x[f.ways.indexOf('L elbow')])); assert.ok(most(heavy) > most(force) * 1.2 && most(heavy) < most(force) * 1.6, `elbow ${most(force).toFixed(1)} Nm, and ${most(heavy).toFixed(1)} Nm with half as much again`);
  });

  test(`${name}, push-ups: a straight body on flat hands`, () => {
    const push = createPushUp(actor), L = jointLoads(actor, push), weight = L.kg * GRAVITY, skin = skins(actor), n = L.frames, at = (t) => Math.round((t / push.period) * n) % n, share = (i) => (L.hands.L[i][1] + L.hands.R[i][1]) / weight; runsOn(actor, push);
    assert.ok(push.elbow >= 60, `elbows bend by only ${push.elbow}°`); assert.ok(L.missing.force < 0.005 && L.missing.moment < 0.005, `not explained by hands and feet: ${L.missing.force.toFixed(4)}, ${L.missing.moment.toFixed(4)}`);
    // measured: 69% of the weight on the hands at the top and 75% at the bottom (Suprak, Dawes & Stephenson 2011, J Strength Cond Res 25)
    const top = share(at(3.05)), low = share(at(1.5)); assert.ok(top > 0.6 && top < 0.76 && low > 0.67 && low < 0.83 && low > top + 0.02, `hands carry ${(top * 100).toFixed(0)}% at the top, ${(low * 100).toFixed(0)}% at the bottom`);
    const first = {}; for (const t of [0, 0.5, 0.9, 1.5, 2.2]) {
      push.pose(t); actor.root.updateMatrixWorld(true); for (const [what, f] of [['left foot', skin.L], ['right foot', skin.R], ['hands', skin.hands], ['left palm', skin.palms[0]], ['right palm', skin.palms[1]]]) assert.ok(Math.abs(f()) < 0.005, `${what} ${cm(f())} over the floor at ${t}`);
      assert.ok(skin.trunk() > 0.02, `the body is ${cm(skin.trunk())} over the floor at ${t}`);
      for (const b of ['L_Hand', 'R_Hand', 'L_Toe0', 'R_Toe0']) { const p = actor.character.bones[id(b)].matrixWorld.elements.slice(12, 15); (first[b] ??= p).forEach((x, k) => assert.ok(Math.abs(x - p[k]) < 0.006, `${b} moves by ${cm(x - p[k])}`)); }
    }
    for (let i = 0; i < n; i += 4) for (const s of 'LR') { const bend = angle(L.at[`${s}_UpperArm`][i], L.at[`${s}_Thigh`][i], L.at[`${s}_Calf`][i]); assert.ok(bend < 16, `the hip bends by ${bend.toFixed(0)}°`); assert.ok(angle(L.at[`${s}_Thigh`][i], L.at[`${s}_Calf`][i], L.at[`${s}_Foot`][i]) < 8, 'a knee bends'); }

    const force = muscleForces(actor, inside, push), down = force.at(1.7), high = force.at(0); if (strong) undone(force, 7);
    for (const s of 'LR') { for (const [m, least] of [['triceps brachii', 0.3], ['front deltoid', 0.3], ['upper chest', 0.25], ['lower chest', 0.25], ['serratus anterior', 0.12]]) assert.ok(down[channelOf(m, s)] > least, `${m} ${s}: ${(down[channelOf(m, s)] * 100).toFixed(0)}%`); assert.ok(high[channelOf('rectus abdominis', s)] > 0.2 && high[channelOf('erector spinae', s)] < 0.05, 'the belly does not hold the trunk up'); }
    MUSCLE_NAMES.forEach((m, k) => { if (force.most[k * 2] > 400) assert.ok(Math.abs(down[k * 2] - down[k * 2 + 1]) < 0.15, `${m}: ${down[k * 2].toFixed(2)} left, ${down[k * 2 + 1].toFixed(2)} right`); });
  });
}
