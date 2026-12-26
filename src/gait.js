// Walking, running and turning made for one body.
//
// Nothing is stretched from a gait made for somebody else. For this person's bones, soles and weight, at the speed and turn asked for:
//   1. Steps: cadence and ground-contact share from speed, height, age and build (gaitAngles.js). Above the walk-run transition
//      (Froude number ~ 0.5) stance drops below half the stride, leaving two aerial flight phases per cycle. Somebody whose calves are
//      weak for their weight takes shorter, quicker steps.
//   2. Feet: a standing foot rolls over heel, ball and toes. How far the ankle travels for each degree is measured on the skin (or the
//      shoe) itself, so the part that touches the floor cannot slide—straight on or around a curve, where each planted sole holds its
//      world heading while the hips and swing leg turn over it.
//   3. Balance: hips and trunk move so that the whole body, all 22 segments represented by six Cholesky point masses each (bodyMass.js),
//      is held up by a force from inside the standing foot in stance, flies free under gravity alone in running flight, and banks inward
//      by v * omega / g in turns while trunk, head and gaze lead into the curve.
//   4. Joints: height of the hips and path of the swinging foot are fitted until hip, knee and ankle bend as in people of this age, sex,
//      build and speed.
// `variation` (0-1) adds what makes a person: their own way of carrying trunk, head and arms, and steps that are never quite the same,
// each drifting from the last as measured in people. The body answers an uneven step through the same balance.
//
//   const gait = createGait(await loadGait(), actor);
//   const walk = gait.at(1.3);                        // or gait.walk(1.3, { turn: 0.5 }), gait.run(3.2, { turn: -0.4 })
//   walk.pose(seconds)                                // poses the actor; returns metres travelled along the path

import * as THREE from 'three';
import { BONE, BONES } from './vendor/bases.js';
import { clamp, rng, smoothstep } from './vendor/geometry.js';
import { weighBody } from './bodyMass.js';
import {
  G, cadence, hanging, learned, legBending, relativeSpeed,
  runCadence, runLegBending, runStanceShare, stanceShare, throughPoints, walkRunTransition, wave,
} from './gaitAngles.js';

const DEG = Math.PI / 180, TAU = 2 * Math.PI, N = 64, FINE = 256, B = BONES.length, id = (n) => BONE[`Bip01_${n}`];
const COS1 = Array.from({ length: 12 }, (_, k) => Float64Array.from({ length: N }, (_, i) => Math.cos((TAU * k * i) / N)));
const SIN1 = Array.from({ length: 12 }, (_, k) => Float64Array.from({ length: N }, (_, i) => Math.sin((TAU * k * i) / N)));
const COS2 = Array.from({ length: 5 }, (_, k) => Float64Array.from({ length: N }, (_, i) => Math.cos(2 * TAU * (k + 1) * (i / N))));
const SIN2 = Array.from({ length: 5 }, (_, k) => Float64Array.from({ length: N }, (_, i) => Math.sin(2 * TAU * (k + 1) * (i / N))));
const FOURIER_F = Array.from({ length: 11 }, (_, idx) => [idx + 1, COS1[idx + 1], SIN1[idx + 1]]);
const wrap = (x) => x - Math.floor(x), lerp = (a, b, t) => a + (b - a) * t;
const wrapAngle = (a) => Math.atan2(Math.sin(a), Math.cos(a));
const PARENT = BONES.map((b) => b.parent), LEGS = ['R', 'L'].map((s, k) => ({ s, m: k ? 1 : -1, late: k * 0.5, thigh: id(`${s}_Thigh`), calf: id(`${s}_Calf`), foot: id(`${s}_Foot`), toe: id(`${s}_Toe0`), clavicle: id(`${s}_Clavicle`), arm: id(`${s}_UpperArm`), fore: id(`${s}_Forearm`), hand: id(`${s}_Hand`) }));
const TRUNK = [[id('Spine'), 0.18], [id('Spine1'), 0.6], [id('Spine2'), 1]];
const DEFAULT_TURN = { pelvisBank: 0.41, chestBankWalk: 0.19, chestBankRun: 0.15, spineLead: 0.051, headLead: 0.096 };
const WALK_HAND = [0.45, 0.2, 0.26, 0.32, 0.36], RUN_HAND = [0.6, 0.54, 0.6, 0.65, 0.7];

/** Learned part of the model: how pelvis, trunk, head and arms move in walking, running and turning, and how people differ. */
export async function loadGait(read = async (f) => (await fetch(new URL(`../model/${f}`, import.meta.url))).json()) { return read('gait.json'); }

// ---- the feet -------------------------------------------------------------------------------------------------------------------------

const LOW = -45, HIGH = 88, PER = 2; // entries per degree; tilt of the foot in degrees, heel up is positive
/** The toes stay flat behind a rising heel until they can bend no further. */
const toeBend = (tilt, most) => { const t = Math.max(0, tilt) / most; return most * (t < 0.6 ? t : 0.6 + 0.4 * Math.tanh((t - 0.6) / 0.4)); };

/** What each sole does on the floor: tables over the tilt of the foot. Lengths in metres from the ankle. */
function measureFeet(character) {
  const shoes = character.garments?.find((m) => m.name === 'shoes'), mesh = shoes ?? character.meshes.body, g = mesh.geometry, P = g.getAttribute('position'), SI = g.getAttribute('skinIndex'), SW = g.getAttribute('skinWeight'), J = character.host.joints;
  let floor = Infinity; for (let i = 0; i < P.count; i++) floor = Math.min(floor, P.getY(i));
  const most = shoes ? 15 : 48; // degrees the toes bend: more would drag the underside of a thick sole along the floor
  const feet = LEGS.map(({ m, foot, toe }) => {
    const cells = new Map(), A = J[foot], T = J[toe].map((x, c) => x - A[c]);
    for (let i = 0; i < P.count; i++) {
      const x = P.getX(i), y = P.getY(i) - floor, z = P.getZ(i);
      if (x * m < 0 || y > 0.045) continue;
      const key = `${Math.round(x / 0.006)},${Math.round(z / 0.006)}`, old = cells.get(key);
      if (old && old[1] <= y - A[1] + floor) continue;
      let w = 0; for (let k = 0; k < 4; k++) if (SI.getComponent(i, k) === toe) w += SW.getComponent(i, k);
      cells.set(key, [x - A[0], y + floor - A[1], z - A[2], w]);
    }
    const points = [...cells.values()];
    const at = (p, tilt, bend) => {
      const c = Math.cos(tilt * DEG), s = Math.sin(tilt * DEG), c2 = Math.cos((tilt - bend) * DEG), s2 = Math.sin((tilt - bend) * DEG), w = p[3], y = p[1] - T[1], z = p[2] - T[2];
      return [(1 - w) * (p[1] * c - p[2] * s) + w * (T[1] * c - T[2] * s + y * c2 - z * s2), (1 - w) * (p[1] * s + p[2] * c) + w * (T[1] * s + T[2] * c + y * s2 + z * c2)];
    };
    // rolling without sliding: from one tilt to the next, the skin that carries the weight stays where it is
    const n = (HIGH - LOW) * PER + 1, up = new Float64Array(n), along = new Float64Array(n), press = new Float64Array(n), side = new Float64Array(n);
    let before = null;
    for (let k = 0; k < n; k++) {
      const tilt = LOW + k / PER, now = points.map((p) => at(p, tilt, toeBend(tilt, most))), low = Math.min(...now.map((p) => p[0])), w = now.map((p) => Math.exp(-(p[0] - low) / 0.0006)), sum = w.reduce((a, b) => a + b, 0);
      up[k] = -low; press[k] = now.reduce((t, p, i) => t + w[i] * p[1], 0) / sum; side[k] = points.reduce((t, p, i) => t + w[i] * p[0], 0) / sum;
      if (before) { // half the mean slide of the loaded skin, half the middle of all that touches: no spot slides much more than the others
        let s = 0, t = 0, a = Infinity, b = -Infinity;
        now.forEach((p, i) => { const q = Math.sqrt(w[i] * before.w[i]), d = p[1] - before.now[i][1]; s += q * d; t += q; if (p[0] < low + 0.0015 && before.now[i][0] < before.low + 0.0015) { a = Math.min(a, d); b = Math.max(b, d); } });
        along[k] = along[k - 1] - (b < a ? s / t : 0.5 * (s / t) + 0.25 * (a + b));
      }
      before = { now, w, low };
    }
    const flat = along[-LOW * PER]; for (let k = 0; k < n; k++) along[k] -= flat;
    // a few points decide how far a swinging foot clears the floor
    const rows = new Map(); for (const p of points) { const key = Math.round(p[2] / 0.006), old = rows.get(key); if (!old || p[1] < old[1]) rows.set(key, p); }
    const few = [...rows.values()], read = (t) => (tilt) => { const f = clamp((tilt - LOW) * PER, 0, n - 1.001), k = Math.floor(f), u = f - k; return t[k] + (t[k + 1] - t[k]) * u; };
    return { up: read(up), along: read(along), press: read(press), side: read(side), lowest: (tilt, bend) => { let y = 0; for (const p of few) y = Math.min(y, at(p, tilt, bend)[0]); return -y; }, out: Math.atan2(T[0] * m, T[2]) };
  });
  return { feet, most, floor };
}

// ---- path integration for curved walking and running ----------------------------------------------------------------------------------

function createPath(speed, turnSpec, origin = { t: 0, x: 0, z: 0, yaw: 0 }) {
  const { t: t0 = 0, x: x0 = 0, z: z0 = 0, yaw: yaw0 = 0 } = origin;
  const s0 = Math.sin(yaw0), c0 = Math.cos(yaw0);
  if (!turnSpec) {
    return (t) => { const ds = speed * (t - t0); return { x: x0 + ds * s0, z: z0 + ds * c0, yaw: yaw0, turn: 0, distance: speed * t }; };
  }
  if (typeof turnSpec === 'number') {
    const om = turnSpec;
    if (Math.abs(om) < 1e-6) {
      return (t) => { const ds = speed * (t - t0); return { x: x0 + ds * s0, z: z0 + ds * c0, yaw: yaw0, turn: 0, distance: speed * t }; };
    }
    const R = speed / om;
    return (t) => {
      const yaw = yaw0 + om * (t - t0);
      return { x: x0 + R * (c0 - Math.cos(yaw)), z: z0 + R * (Math.sin(yaw) - s0), yaw, turn: om, distance: speed * t };
    };
  }
  const dt = 1 / 120;
  const fwd = [{ x: x0, z: z0, yaw: yaw0, turn: turnSpec(t0) }];
  const bwd = [{ x: x0, z: z0, yaw: yaw0, turn: turnSpec(t0) }];
  const step = (s, t, h) => {
    const k1 = turnSpec(t), k2 = turnSpec(t + 0.5 * h), k4 = turnSpec(t + h);
    const y1 = s.yaw, y2 = y1 + 0.5 * h * k1, y3 = y1 + 0.5 * h * k2, y4 = y1 + h * k2;
    return {
      x: s.x + (h * speed / 6) * (Math.sin(y1) + 2 * Math.sin(y2) + 2 * Math.sin(y3) + Math.sin(y4)),
      z: s.z + (h * speed / 6) * (Math.cos(y1) + 2 * Math.cos(y2) + 2 * Math.cos(y3) + Math.cos(y4)),
      yaw: y1 + (h / 6) * (k1 + 4 * k2 + k4),
      turn: k4,
    };
  };
  return (t) => {
    const rel = t - t0, pos = rel >= 0, arr = pos ? fwd : bwd, sign = pos ? 1 : -1;
    const u = Math.abs(rel) / dt, idx = Math.floor(u), frac = u - idx;
    while (arr.length <= idx + 1) { const n = arr.length - 1; arr.push(step(arr[n], t0 + sign * n * dt, sign * dt)); }
    const a = arr[idx], b = arr[idx + 1];
    return {
      x: lerp(a.x, b.x, frac),
      z: lerp(a.z, b.z, frac),
      yaw: lerp(a.yaw, b.yaw, frac),
      turn: turnSpec(t),
      distance: speed * t,
    };
  };
}

// ---- one body --------------------------------------------------------------------------------------------------------------------------

/** Steps drift: noise with as much slow wander as quick change, one value per whole number. Unit variance, the same every time. */
function wander(seed) {
  const octaves = [1, 2, 4, 8, 16, 32], cache = new Map();
  const value = (o, k) => { const key = o * 1e6 + k; if (!cache.has(key)) { const r = rng((seed ^ Math.imul(o + 1, 0x9e3779b1) ^ Math.imul(k + 7, 0x85ebca6b)) >>> 0); r(); cache.set(key, Math.sqrt(-2 * Math.log(1 - r() * 0.999)) * Math.cos(TAU * r())); } return cache.get(key); };
  return (k) => octaves.reduce((s, o, i) => { const f = k / o, a = Math.floor(f), u = f - a, t = u * u * (3 - 2 * u); return s + lerp(value(i, a), value(i, a + 1), t) / Math.hypot(t, 1 - t); }, 0) / Math.sqrt(octaves.length);
}

export function createGait(model, actor, { variation = 1, seed = actor.character.params.seed ?? 1 } = {}) {
  const { character, root, scaleFactor } = actor, { person, host } = character, J = host.joints, hang = hanging(J), bones = character.bones.slice(0, B);
  const V = (i) => new THREE.Vector3(...J[i]), offset = BONES.map((_, i) => (PARENT[i] < 0 ? V(i) : V(i).sub(V(PARENT[i]))));
  // bones differ a little from left to right, so each leg is bent with its own; `reach` leaves the knee 2.5 degrees
  const size = LEGS.map(({ thigh, calf, foot }) => { const upper = V(thigh).distanceTo(V(calf)), lower = V(calf).distanceTo(V(foot)), leg = upper + lower; return { upper, lower, leg, reach: leg * Math.sqrt(1 - (upper * lower * (2 - 2 * Math.cos(2.5 * DEG))) / (leg * leg)) }; });
  const leg = (size[0].leg + size[1].leg) / 2, reach = Math.min(size[0].reach, size[1].reach);
  const shoesMesh = character.garments?.find((m) => m.name === 'shoes') ?? null;
  if (character._gaitBody?.shoes !== shoesMesh) {
    character._gaitBody = { shoes: shoesMesh, ...measureFeet(character), mass: weighBody(character) };
  }
  const { feet, most, floor, mass } = character._gaitBody;
  const hipMid = V(id('L_Thigh')).add(V(id('R_Thigh'))).multiplyScalar(0.5).sub(V(0)); // from the pelvis bone
  const hipOff = LEGS.map(({ thigh }) => V(thigh).sub(V(0)).sub(hipMid));
  const runModel = model.run ?? model, turnCfg = { ...DEFAULT_TURN, ...(model.turn ?? {}) };

  // ---- who this is (keep exact draw order of walking genes so existing seeds match bit-for-bit) ----
  const draw = rng((seed ^ 0x5bd1e995) >>> 0); draw();
  const gene = (most = 1.6, r = draw) => clamp(Math.sqrt(-2 * Math.log(1 - r() * 0.999)) * Math.cos(TAU * r()), -most, most) * variation;
  const own = { modes: model.modes.shapes.map(() => 0.5 * gene(1.5)), tempo: Math.exp(0.035 * gene()), width: 0.018 * gene(), toes: 7 + 3 * gene(), knee: 1.8 * gene(), rise: 0 };
  const drawRun = rng((seed ^ 0x27d4eb2f) >>> 0); drawRun();
  own.runModes = (runModel.modes?.shapes ?? model.modes.shapes).map(() => 0.45 * gene(1.4, drawRun));
  own.runTempo = Math.exp(0.03 * gene(1.5, drawRun));
  own.runToes = clamp(0.55 * own.toes, 1.5, 9);

  const thighs = character.person.tape?.thigh_girth ? character.person.tape.thigh_girth / TAU : 0.09;
  // heavy people place their feet wider: about 30 % at a BMI of 35 (Browning & Kram 2007), and thighs have to pass each other
  const stepWidth = clamp(0.0475 * (leg / 0.87 + (hipOff[1].x - hipOff[0].x) / 0.17) * (1 + 0.3 * clamp((person.bmi - 24) / 11, 0, 1.5)) + own.width, 0.045, 0.24);
  // runners narrow their base toward the midline (Arellano & Kram 2011; 1.6 cm median in CMU), widening only for thigh clearance
  const runStepWidth = clamp(Math.max(0.024, 1.2 * Math.max(0, 2 * thighs - 0.175)) + 0.28 * stepWidth + 0.4 * own.width, 0.02, 0.17);
  // What the calves can do, newton metres per kilogram of body: about 2.6 in a lean young adult, less with age, and with weight
  // that is not muscle, though little: heavy people have trained calves and step as often as others at the same speed (Browning & Kram 2007).
  const tall = 0.5 * (person.height + leg / 0.49); // it is the legs that swing: somebody with short legs steps like a shorter person
  const strength = 2.6 * ((1 - person.fat) / 0.78) ** 0.4 * (1 - 0.009 * Math.max(0, person.age - 45));
  const maxModes = Math.max(own.modes.length, own.runModes.length);
  const noise = { time: wander(seed * 7 + 1), place: wander(seed * 7 + 2), side: wander(seed * 7 + 3), modes: Array.from({ length: maxModes }, (_, i) => wander(seed * 7 + 11 + i)) };

  // ---- skeleton ----
  const q = Array.from({ length: B }, () => new THREE.Quaternion()), at = Array.from({ length: B }, () => new THREE.Vector3());
  const _q = new THREE.Quaternion(), _a = new THREE.Vector3(), _u = new THREE.Vector3(), _f = new THREE.Vector3(), _n = new THREE.Vector3(), _y = new THREE.Vector3(), _z = new THREE.Vector3(), _m = new THREE.Matrix4(), X = new THREE.Vector3(1, 0, 0), Y = new THREE.Vector3(0, 1, 0);
  const turned = (v, k, out) => { const x = v[0] * k, y = v[1] * k, z = v[2] * k, l = Math.hypot(x, y, z), s = l < 1e-9 ? 0.5 : Math.sin(l / 2) / l; return out.set(x * s, y * s, z * s, Math.cos(l / 2)); };
  const modeAt = new Float64Array(maxModes);
  // The recordings count the forearm's turn from a palm that faces the thigh. The hands of this skeleton rest rolled forwards from there.
  const palms = LEGS.map(({ m, hand, fore }) => {
    const knuckle = (f) => character.human.byName[`${m > 0 ? 'left' : 'right'}_hand_${f}_1`].position, along = V(hand).sub(V(fore)).normalize(), h = hang[`${m > 0 ? 'L' : 'R'}_Forearm`];
    const palm = new THREE.Vector3().crossVectors(knuckle('index'), knuckle('pinky')).multiplyScalar(-m).applyQuaternion(h);
    return new THREE.Quaternion().setFromAxisAngle(along, Math.atan2(palm.z, -m * palm.x) * m);
  });
  let handMode = null;
  function setHands(isRun) {
    const tag = isRun ? 'run' : 'walk';
    if (handMode === tag) return;
    handMode = tag;
    const base = isRun ? RUN_HAND : WALK_HAND, m0 = isRun ? (own.runModes[0] ?? 0) : own.modes[0];
    for (const side of ['left', 'right']) character.human.setHand(side, { curl: base.map((c) => clamp(c + 0.05 * m0, 0, 1)), spread: isRun ? -0.9 : -0.8 });
  }
  setHands(false);

  /** Learned turn of a joint at a phase of its own side, with the person's manner; mirrored for the left. */
  function mannerOn(sub, nModes, joint, s, phase, left, out) {
    learned(sub, joint, s, phase, out);
    const k = sub.modes.joints.indexOf(joint);
    if (k >= 0) for (let i = 0; i < nModes; i++) { const w = modeAt[i], M = sub.modes.shapes[i][k]; if (w) for (let c = 0; c < 3; c++) out[c] += w * (wave(M[c], phase) - (joint === 'pelvis' && c === 0 ? 0.6 * M[c][0] : 0)); }
    if (left) { out[1] = -out[1]; out[2] = -out[2]; }
    return out;
  }
  const manner = (joint, s, phase, left, out) => mannerOn(model, own.modes.length, joint, s, phase, left, out);

  const v = [0, 0, 0], armOut = { R: 0, L: 0 }, armOutRun = { R: 0, L: 0 };
  /** Everything above the hip joints, then the pelvis: turns of the bones, and where they are if the middle of the hips is at `hip`. */
  function upperBody(s, phase, hip, { isRun = false, steer = null } = {}) {
    const sub = isRun ? runModel : model, nModes = isRun ? own.runModes.length : own.modes.length, outArm = isRun ? armOutRun : armOut;
    mannerOn(sub, nModes, 'pelvis', s, phase, false, v);
    if (steer) { v[1] += steer.pelvisYaw; v[2] += steer.pelvisRoll; }
    turned(v, 1, q[0]);
    mannerOn(sub, nModes, 'spine', s, phase, false, v);
    if (steer) { v[0] += steer.spinePitch; v[1] += steer.spineYaw; v[2] += steer.spineRoll; }
    for (const [b, share] of TRUNK) q[b].copy(q[0]).multiply(turned(v, share, _q));
    const chest = q[id('Spine2')];
    mannerOn(sub, nModes, 'head', s, phase, false, v);
    if (steer) { v[1] += steer.headYaw; v[2] += steer.headRoll; }
    q[id('Neck')].copy(chest).multiply(turned(v, 0.45, _q)); q[id('Head')].copy(chest).multiply(turned(v, 1, _q));
    for (const [k, { s: side, m, late, clavicle, arm, fore, hand }] of LEGS.entries()) {
      mannerOn(sub, nModes, 'arm', s, wrap(phase + late), m > 0, v);
      if (steer) {
        const meanSwing = sub.joints.arm.mean[0][0], ampScale = 1 - 0.16 * clamp(m * steer.omega, -1.2, 1.2);
        v[0] = meanSwing + (v[0] - meanSwing) * ampScale;
        v[2] += m * Math.max(0, -m * steer.bank) * 0.12;
      }
      v[2] += m * outArm[side];
      turned(v, 1, _q);
      _a.set(0, -1, 0).applyQuaternion(_q); // the collarbone gives a little with the arm, as for all other motion of these bodies
      const rest = V(fore).sub(V(arm)).normalize(), lift = clamp(0.38 * (Math.asin(clamp(_a.y, -1, 1)) - Math.asin(rest.y)), -0.13, 0.58), ahead = clamp(0.28 * (_a.z - rest.z), -0.22, 0.22);
      q[clavicle].setFromUnitVectors(_u.set(m, 0, 0), _f.set(m * Math.cos(lift), Math.sin(lift), ahead).normalize()).premultiply(chest);
      q[arm].copy(chest).multiply(_q); q[fore].copy(q[arm]).multiply(turned(mannerOn(sub, nModes, 'elbow', s, wrap(phase + late), m > 0, v), 1, _q));
      q[arm].multiply(hang[`${side}_UpperArm`]); q[fore].multiply(hang[`${side}_Forearm`]); q[hand].copy(q[fore]).multiply(palms[k]);
    }
    at[0].copy(hipMid).applyQuaternion(q[0]).negate().add(hip);
  }
  const place = (b) => at[b].copy(offset[b]).applyQuaternion(q[PARENT[b]]).add(at[PARENT[b]]);
  /** How free a foot is, 0 on the floor to 1 in the air: a free foot gives way before the hips do. */
  const freedom = (p, down) => { if (p <= down) return 0; const u = (p - down) / (1 - down); return smoothstep(0, 0.15, u) * smoothstep(1, 0.85, u); };
  /** Hip to ankle for a leg that may be asked for more than it has: a free leg comes to its full length softly. */
  const within = (d, most, free) => { const gap = most - d, e = 0.008 * free; return most - 0.5 * (gap + Math.sqrt(gap * gap + e * e)); };
  /** Bend a leg so that its ankle is at `ankle`; the knee points `forward` (a yaw). */
  function bendLeg({ s: side, m, thigh, calf, foot, toe }, ankle, forward, tilt, yaw, bend, free) {
    const { upper, lower, leg, reach } = size[m > 0 ? 1 : 0];
    const H = place(thigh); _u.subVectors(ankle, H);
    const d = Math.min(within(_u.length(), free ? reach : leg, free), leg * 0.99995); _u.normalize();
    _f.set(Math.sin(forward), 0, Math.cos(forward)); _f.addScaledVector(_u, -_f.dot(_u)).normalize();
    const x = (d * d + upper * upper - lower * lower) / (2 * d), h = Math.sqrt(Math.max(0, upper * upper - x * x));
    at[calf].copy(H).addScaledVector(_u, x).addScaledVector(_f, h);
    _n.crossVectors(_f, _u); // the axis the knee turns about, to the left
    const frame = (b, from, to, name) => { _y.subVectors(from, to).normalize(); _z.crossVectors(_n, _y); q[b].setFromRotationMatrix(_m.makeBasis(_n, _y, _z)).multiply(hang[`${side}_${name}`]); };
    frame(thigh, H, at[calf], 'Thigh'); _a.copy(H).addScaledVector(_u, d); frame(calf, at[calf], _a, 'Calf');
    at[foot].copy(_a);
    q[foot].setFromAxisAngle(Y, yaw).multiply(_q.setFromAxisAngle(X, tilt * DEG)); q[toe].setFromAxisAngle(Y, yaw).multiply(_q.setFromAxisAngle(X, (tilt - bend) * DEG));
    place(toe);
  }

  const points = mass.parts.flatMap((part) => part.points.map((pt) => ({ bone: part.bone, m: pt[3], at: new THREE.Vector3(pt[0], pt[1], pt[2]).sub(V(part.bone)) })));

  // ---- one walking speed (proven Phase 5 walking solver) ------------------------------------------------------------------------------

  function solveWalk(speed, quicker = 1) {
    speed = clamp(speed, 0.35, 2.1);
    const s = relativeSpeed(speed, leg), steps = cadence(speed, tall) * own.tempo * quicker, period = 120 / steps, length = speed * period, down = stanceShare(person, s), both = down - 0.5, h = 1 - down;
    const aim = legBending(person, s, N), hipTurn = new Float64Array(N), tiltAim = new Float64Array(N), pelvis = { tilt: new Float64Array(N), yaw: new Float64Array(N), hip: [] };
    for (let i = 0; i < N; i++) {
      modeAt.fill(0); modeAt.set(own.modes); manner('pelvis', s, i / N, false, v); pelvis.tilt[i] = v[0] / DEG; pelvis.yaw[i] = v[1];
      turned(v, 1, _q); const k = i & 1; _a.copy(hipOff[k]); if (k) _a.x = -_a.x; pelvis.hip.push(_a.applyQuaternion(_q).toArray()); // hip of the leg from the middle; the left as in a mirror
      hipTurn[i] = learned(model, 'hip', s, i / N, v)[1]; tiltAim[i] = learned(model, 'foot', s, i / N, v)[0] / DEG;
      aim.knee.mean[i] = Math.max(3.5, aim.knee.mean[i] + own.knee);
    }
    const row = () => new Float64Array(23), sway = row(), surge = row(); let land = 0.5 * down * length - 0.05 * leg;
    const foot = feet[0], flat = 0.16 * down, off0 = 0.5 * down, half = stepWidth / 2, push = lerp(off0, down, 0.55), pushAim = tiltAim[Math.round(push * N)] + 2;

    const height0 = Math.sqrt(reach * reach - Math.min(0.3 * leg, 0.27 * length) ** 2) * 0.995;
    const x = [height0, -0.015, 0, 0.002, 0, 0, 0, -20, pushAim, 45, 56, 2, off0, 0, 0, 0.02, 0];
    const unit = [0.01, 0.004, 0.004, 0.002, 0.002, 0.001, 0.001, 4, 4, 5, 5, 4, 0.02, 0.02, 0.02, 0.01, 0.01];
    const around = [null, null, null, 0, 0, 0, 0, tiltAim[0], pushAim, null, null, null, off0, 0, 0, null, 0], loose = [0, 0, 0, 0.004, 0.004, 0.0015, 0.0015, 5, 5, 0, 0, 0, 0.05, 0.12, 0.05, 0, 0.02];
    const quintic = (u, p0, v0, p1, v1) => { const d = p1 - p0, u3 = u * u * u, u4 = u3 * u, u5 = u4 * u; return p0 + v0 * u + (10 * d - 6 * v0 - 4 * v1) * u3 + (-15 * d + 8 * v0 + 7 * v1) * u4 + (6 * d - 3 * v0 - 3 * v1) * u5; };
    const bounce = 0.18 * clamp(s / 0.43, 0.2, 1.4) ** 2; let settled = null; let tilts = null; const legsLift = new Float64Array(N);
    let b7 = NaN, b8 = NaN, b9 = NaN, b10 = NaN, b11 = NaN, b12 = NaN;
    let bt0 = 0, bt0b = 0, bt1 = 0, bt1b = 0;
    const tiltAt = (p) => { const f = wrap(p) * FINE, i = Math.floor(f), u = f - i, g = (k) => tilts[(i + k + FINE) % FINE]; return g(0) + 0.5 * u * (g(1) - g(-1) + u * (2 * g(-1) - 5 * g(0) + 4 * g(1) - g(2) + u * (3 * (g(0) - g(1)) + g(2) - g(-1)))); };
    const bake = (x) => {
      if (tilts && x[7] === b7 && x[8] === b8 && x[9] === b9 && x[10] === b10 && x[11] === b11 && x[12] === b12) return;
      b7 = x[7]; b8 = x[8]; b9 = x[9]; b10 = x[10]; b11 = x[11]; b12 = x[12];
      const heel = clamp(x[12], flat + 0.05, 0.6 * down), a = clamp(x[7], -32, -6), t = clamp(x[9], 25, 70);
      tilts = throughPoints([[0, a], [flat, 0], [heel, 0], [lerp(heel, down, 0.55), clamp(x[8], 2, t)], [down, t], [down + 0.16 * h, Math.max(t, x[10])], [down + 0.72 * h, clamp(x[11], -12, 20)], [1 - 0.06 * h, a]], FINE);
      const b = tilts.slice(); for (let i = 0; i < FINE; i++) tilts[i] = 0.25 * b[(i + FINE - 1) % FINE] + 0.5 * b[i] + 0.25 * b[(i + 1) % FINE];
      const e = 0.004;
      bt0 = tiltAt(down); bt0b = tiltAt(down - e); bt1 = tiltAt(0); bt1b = tiltAt(e);
    };
    const ankle = (x, p, foot, out) => {
      const tilt = tiltAt(p);
      if (p <= down) { out[0] = foot.along(tilt); out[1] = foot.up(tilt); out[2] = tilt; out[3] = toeBend(tilt, most); return out; }
      const u = (p - down) / h, e = 0.004, t0 = bt0, t0b = bt0b, t1 = bt1, t1b = bt1b, slope = (f, a, b) => ((f(b) - f(a)) / e) * h;
      const z = quintic(u, foot.along(t0), slope(foot.along, t0b, t0), length + foot.along(t1), slope(foot.along, t1, t1b)), y = quintic(u, foot.up(t0), slope(foot.up, t0b, t0), foot.up(t1), slope(foot.up, t1, t1b));
      const hill = 16 * u * u * (1 - u) * (1 - u), skew = hill * (2 * u - 1), bend = toeBend(t0, most) * (1 - smoothstep(0, 0.55, u));
      out[0] = z + x[13] * hill + x[14] * skew; out[2] = tilt; out[3] = bend;
      const clear = foot.lowest(tilt, bend), want = clear + 0.014 * Math.min(1, u / 0.07) * smoothstep(1, 0.92, u), y1 = y + x[15] * hill + x[16] * skew, k = 0.004;
      out[1] = want + 0.5 * (y1 - want + Math.sqrt((y1 - want) ** 2 + k * k * hill));
      return out;
    };
    const hipHeight = (x, p) => { let y = x[0]; for (let k = 0; k < 3; k++) y += x[1 + 2 * k] * Math.cos(2 * TAU * (k + 1) * p) + x[2 + 2 * k] * Math.sin(2 * TAU * (k + 1) * p); return y; };
    const hipHeightAt = (x, i) => x[0] + x[1] * COS2[0][i] + x[2] * SIN2[0][i] + x[3] * COS2[1][i] + x[4] * SIN2[1][i] + x[5] * COS2[2][i] + x[6] * SIN2[2][i];
    const base = foot.up(0), A = [0, 0, 0, 0]; let tight = 0.1;
    const swayAt = new Float64Array(N), surgeAt = new Float64Array(N);
    const refreshWave = () => {
      for (let i = 0; i < N; i++) {
        const p = i / N, k = i & 1;
        swayAt[i] = k ? -wave(sway, wrap(p + 0.5)) : wave(sway, p);
        surgeAt[i] = wave(surge, wrap(p + k / 2));
      }
    };
    const residuals = (x) => {
      bake(x); const r = [];
      for (let i = 0; i < N; i++) {
        const p = i / N, o = pelvis.hip[i], k = i & 1, { upper, lower, reach } = size[k]; ankle(x, p, feet[k], A);
        const dx = -half - (swayAt[i] + o[0]), dy = A[1] - (base + hipHeightAt(x, i) + o[1]), dz = land + A[0] - length * p - (surgeAt[i] + o[2]), d = Math.hypot(dx, dy, dz), free = freedom(p, down), D = Math.min(within(d, reach, free), reach), over = 0.5 * (d - reach + Math.sqrt((d - reach) ** 2 + 2.5e-7)) * (1 - 0.95 * free);
        const knee = 180 - Math.acos(clamp((upper * upper + lower * lower - D * D) / (2 * upper * lower), -1, 1)) / DEG, atHip = Math.acos(clamp((upper * upper + D * D - lower * lower) / (2 * upper * D), -1, 1)) / DEG, thigh = Math.atan2(dz, -dy) / DEG + atHip;
        const w = p < down ? 1.3 : 1;
        r.push((w * (thigh + pelvis.tilt[i] - aim.hip.mean[i])) / 5.5, (w * (knee - aim.knee.mean[i])) / aim.knee.sd[i], (w * (knee - thigh - A[2] - aim.ankle.mean[i])) / aim.ankle.sd[i], over * 4000 * tight, (0.35 * (A[2] - tiltAim[i])) / 6);
      }
      for (let i = 0; i < N / 2; i += 2) {
        let a = legsLift[i]; for (let k = 0; k < 3; k++) { const w = (2 * TAU * (k + 1)) / period; a -= (w * w * (x[1 + 2 * k] * COS2[k][i] + x[2 + 2 * k] * SIN2[k][i])) / G; }
        r.push((a - bounce * Math.cos(2 * TAU * (i / N - 0.45 * both))) / 0.05);
      }
      x.forEach((a, k) => { if (around[k] !== null && loose[k]) r.push((2 * (a - around[k])) / loose[k]); });
      return r;
    };
    const cost = (r) => r.reduce((a, b) => a + b * b, 0);
    function fit(rounds) {
      refreshWave();
      let r = residuals(x), c = cost(r), damp = 0.01; const n = x.length;
      for (let it = 0; it < rounds; it++) {
        const D = x.map((_, k) => { const y = x.slice(), e = 0.05 * unit[k]; y[k] += e; const t = residuals(y); return t.map((a, i) => ((a - r[i]) / e) * unit[k]); });
        const M = D.map((a) => D.map((b) => a.reduce((t, y, i) => t + y * b[i], 0))), g = D.map((a) => a.reduce((t, y, i) => t + y * r[i], 0));
        let better = false;
        for (let trial = 0; trial < 5 && !better; trial++) {
          const step = linear(M.map((m, i) => m.map((y, j) => (i === j ? y * (1 + damp) + 1e-6 : y))), g), y = x.map((a, k) => a - clamp(step[k], -3, 3) * unit[k]), t = residuals(y), ct = cost(t);
          if (ct < c) { better = c - ct > 1e-4 * c; for (let k = 0; k < n; k++) x[k] = y[k]; r = t; c = ct; damp *= 0.3; if (!better) return c; } else damp *= 6;
        }
        if (!better) break;
      }
      bake(x); return c;
    }

    const hip = new THREE.Vector3(), goal = new THREE.Vector3(), knees = (p, l) => pelvis.yaw[Math.round(p * N) % N] + l.m * -hipTurn[Math.round(wrap(p + l.late) * N) % N];
    const out = own.toes * DEG;
    function footAt(l, k, p, into) {
      ankle(x, p, feet[k], A);
      const yaw = l.m * (out - feet[k].out), swing = p > down ? Math.sin((Math.PI * (p - down)) / h) ** 2 : 0;
      into.set(l.m * (half + 0.012 * swing), A[1], land - length * p + A[0]);
      const roll = A[0] - (p > down ? length * smoothstep(0, 1, (p - down) / h) : 0); into.x += roll * Math.sin(yaw); into.z -= roll * (1 - Math.cos(yaw));
      return { yaw, tilt: A[2], bend: A[3], free: freedom(p, down) };
    }
    function whole(real = 1) {
      const P = Array.from({ length: N }, () => new Float64Array(points.length * 3)), joint = [];
      for (let i = 0; i < N; i++) {
        const p = i / N; modeAt.fill(0); modeAt.set(own.modes);
        hip.set(wave(sway, p), base + hipHeight(x, p), wave(surge, p)); upperBody(s, p, hip);
        for (let b = 1; b < B; b++) if (!LEGS.some((l) => b === l.thigh || b === l.calf || b === l.foot || b === l.toe)) place(b);
        LEGS.forEach((l, k) => { const f = footAt(l, k, wrap(p + l.late), goal); bendLeg(l, goal, knees(p, l), f.tilt, f.yaw, f.bend, f.free); });
        points.forEach((pt, j) => { _a.copy(pt.at).applyQuaternion(q[pt.bone]).add(at[pt.bone]).toArray(P[i], j * 3); });
        joint.push([at[LEGS[0].thigh].toArray(), at[LEGS[0].calf].toArray(), at[LEGS[0].foot].toArray()]);
      }
      const W = TAU / period, F = FOURIER_F;
      const sum = Array.from({ length: N }, () => new Float64Array(8));
      points.forEach((pt, j) => {
        for (let c = 0; c < 3; c++) {
          const acc = new Float64Array(N);
          for (const [k, C, S] of F) { let a = 0, b = 0; for (let i = 0; i < N; i++) { a += P[i][j * 3 + c] * C[i]; b += P[i][j * 3 + c] * S[i]; } a *= (-2 / N) * (k * W) ** 2; b *= (-2 / N) * (k * W) ** 2; for (let i = 0; i < N; i++) acc[i] += a * C[i] + b * S[i]; }
          for (let i = 0; i < N; i++) { const t = sum[i], y = P[i][j * 3 + 1]; t[c] += pt.m * acc[i]; if (c === 1) { t[3] += pt.m * P[i][j * 3] * (real * acc[i] + G); t[4] += pt.m * P[i][j * 3 + 2] * (real * acc[i] + G); t[6] += pt.m * y; } if (c === 0) t[3] -= pt.m * y * acc[i]; if (c === 2) t[4] -= pt.m * y * acc[i]; }
        }
      });
      const M = mass.weight; let tallNow = 0;
      const force = sum.map((t) => { const Fy = t[1] + M * G; tallNow += t[6] / M / N; return { F: [t[0], Fy, t[2]], zero: [t[3], t[4]].map((x) => x / (real * t[1] + M * G)) }; });
      return { force, tall: tallNow, joint };
    }
    const load = (p) => (p >= down ? 0 : smoothstep(0, both, p) * smoothstep(down, 0.5, p));
    const press = (p, f) => { const t = tiltAt(p), a = f.along(t) + f.press(t), heel = f.along(-3) + f.press(-3), ball = f.along(4) + f.press(4); return p < flat || p > off0 ? a : lerp(heel, ball, smoothstep(flat, Math.max(off0, clamp(x[12], flat + 0.05, 0.6 * down)), p)); };
    const wanted = (p, k) => { const l = LEGS[k], t = wrap(p + l.late), w = load(t); return w ? [w, l.m * half, land - length * t + press(t, feet[k])] : [0, 0, 0]; };
    let last = null;
    function balance(real) {
      last = whole(real);
      for (let i = 0; i < N; i++) { let a = 0; for (let k = 0; k < 3; k++) { const w = (2 * TAU * (k + 1)) / period; a -= (w * w * (x[1 + 2 * k] * COS2[k][i] + x[2 + 2 * k] * SIN2[k][i])) / G; } legsLift[i] = clamp(last.force[i].F[1] / mass.weight / G - 1 - a, -0.4, 0.4); }
      const miss = [new Float64Array(N), new Float64Array(N)]; let worst = 0;
      for (let i = 0; i < N; i++) { const [a, b] = [wanted(i / N, 0), wanted(i / N, 1)], w = a[0] + b[0]; for (const c of [0, 1]) { miss[c][i] = last.force[i].zero[c] - (a[0] * a[1 + c] + b[0] * b[1 + c]) / w; worst = Math.max(worst, Math.abs(miss[c][i])); } }
      const W = TAU / period;
      for (const [c, to] of [[0, sway], [1, surge]]) for (let k = 0; k <= 11; k++) {
        const ck = COS1[k], sk = SIN1[k];
        let a = 0, b = 0; for (let i = 0; i < N; i++) { a += miss[c][i] * ck[i]; b += miss[c][i] * sk[i]; }
        const gain = 1 / (1 + ((k * W) ** 2 * last.tall) / G);
        if (!k) { if (c) land = clamp(land + clamp(a / N, -0.03, 0.03), settled ? settled - 0.015 : 0.2 * length, settled ? settled + 0.015 : 0.32 * length); else to[0] -= clamp(a / N, -0.02, 0.02); } else { const most = 0.012 / k, step = Math.min(1, most / (1e-9 + (2 / N) * gain * Math.hypot(a, b))); to[2 * k - 1] -= (2 / N) * a * gain * step; to[2 * k] -= (2 / N) * b * gain * step; }
      }
      return worst;
    }
    let c = 0, worst = 0;
    bake(x); for (let round = 0; round < 3; round++) balance(0);
    fit(6); for (const [real, hard, rounds] of [[0, 0.1, 4], [0.5, 0.2, 4], [1, 0.3, 4], [1, 0.6, 4], [1, 1, 4], [1, 1, 8]]) { if (real && !settled) settled = land; tight = hard; balance(real); balance(real); c = fit(rounds); }
    for (let round = 0; round < 5; round++) worst = balance(1);

    const moment = { ankle: 0, knee: 0, hip: 0 }, lift = [];
    for (let i = 0; i < N; i++) {
      const p = i / N, w = load(p), { F } = last.force[i]; lift.push(F[1] / mass.weight / G);
      if (!w) continue;
      const cop = land - length * p + press(p, feet[0]), t = (j) => (w * ((cop - j[2]) * F[1] + j[1] * F[2])) / mass.weight;
      moment.ankle = Math.max(moment.ankle, t(last.joint[i][2])); moment.knee = Math.max(moment.knee, -t(last.joint[i][1])); moment.hip = Math.max(moment.hip, Math.abs(t(last.joint[i][0])));
    }
    return { isRun: false, mode: 'walk', speed, s, period, length, down, both, flight: 0, x, tilts, sway, surge, land, half, out, fitted: c, worst, moment, lift, tall: last.tall, hipHeight, ankle, tiltAt, footAt, wanted, knees, base };
  }

  // ---- one running speed (spring-mass stance + aerial ballistic flight) ---------------------------------------------------------------

  function solveRun(speed, quicker = 1) {
    speed = clamp(speed, 1.7, 5.0);
    const s = relativeSpeed(speed, leg), steps = runCadence(speed, tall) * own.runTempo * quicker, period = 120 / steps, length = speed * period;
    const down = runStanceShare(person, s), flight = 0.5 - down, h = 1 - down;
    const aim = runLegBending(person, s, N), hipTurn = new Float64Array(N), tiltAim = new Float64Array(N), pelvis = { tilt: new Float64Array(N), yaw: new Float64Array(N), hip: [] };
    for (let i = 0; i < N; i++) {
      modeAt.fill(0); modeAt.set(own.runModes);
      mannerOn(runModel, own.runModes.length, 'pelvis', s, i / N, false, v);
      pelvis.tilt[i] = v[0] / DEG; pelvis.yaw[i] = v[1];
      turned(v, 1, _q); const k = i & 1; _a.copy(hipOff[k]); if (k) _a.x = -_a.x; pelvis.hip.push(_a.applyQuaternion(_q).toArray());
      hipTurn[i] = learned(runModel, 'hip', s, i / N, v)[1];
      tiltAim[i] = learned(runModel, 'foot', s, i / N, v)[0] / DEG;
      aim.knee.mean[i] = Math.max(8, aim.knee.mean[i] + 0.7 * own.knee);
    }
    const row = () => new Float64Array(23), sway = row(), surge = row();
    let land = 0.42 * down * length;
    const foot = feet[0], flat = 0.14 * down, off0 = 0.36 * down, half = runStepWidth / 2;
    const landingAim = clamp(-14 + 6 * clamp(s - 0.85, -0.3, 0.8), -20, 2);
    const pushAim = clamp(24 + 6 * (s - 1), 16, 36);
    const swingLift0 = (0.22 + 0.06 * clamp(s - 1, 0, 0.7)) * leg;
    const swingOut = 0.02 + 0.01 * clamp(s - 0.85, 0, 0.8);

    const height0 = Math.sqrt(reach * reach - Math.min(0.24 * leg, 0.2 * length) ** 2) * 0.945;
    // Running CoM is lowest near mid-stance and peaks in flight; 5 even stride harmonics (2,4,6,8,10) absorb rapid swing-leg vertical recoil.
    const x = [height0, 0.024, -0.012, 0.002, 0, 0, 0, landingAim, pushAim, 45, 62, 3, off0, 0.02, 0.02, swingLift0, -0.02, 0, 0, 0, 0];
    const unit = [0.01, 0.005, 0.005, 0.002, 0.002, 0.001, 0.001, 4, 4, 5, 6, 4, 0.02, 0.025, 0.025, 0.022, 0.015, 0.0008, 0.0008, 0.0005, 0.0005];
    const around = [null, null, null, 0, 0, 0, 0, landingAim, pushAim, 45, null, 3, off0, 0, 0, null, 0, 0, 0, 0, 0];
    const loose = [0, 0, 0, 0.006, 0.006, 0.002, 0.002, 6, 6, 9, 0, 8, 0.05, 0.22, 0.14, 0, 0.1, 0.0022, 0.0022, 0.0014, 0.0014];
    const quintic = (u, p0, v0, p1, v1) => { const d = p1 - p0, u3 = u * u * u, u4 = u3 * u, u5 = u4 * u; return p0 + v0 * u + (10 * d - 6 * v0 - 4 * v1) * u3 + (-15 * d + 8 * v0 + 7 * v1) * u4 + (6 * d - 3 * v0 - 3 * v1) * u5; };

    let settled = null, tilts = null;
    let b7 = NaN, b8 = NaN, b9 = NaN, b10 = NaN, b11 = NaN, b12 = NaN;
    let bt0 = 0, bt0b = 0, bt1 = 0, bt1b = 0;
    const legsLift = new Float64Array(N);
    const tiltAt = (p) => { const f = wrap(p) * FINE, i = Math.floor(f), u = f - i, g = (k) => tilts[(i + k + FINE) % FINE]; return g(0) + 0.5 * u * (g(1) - g(-1) + u * (2 * g(-1) - 5 * g(0) + 4 * g(1) - g(2) + u * (3 * (g(0) - g(1)) + g(2) - g(-1)))); };
    const bake = (x) => {
      if (tilts && x[7] === b7 && x[8] === b8 && x[9] === b9 && x[10] === b10 && x[11] === b11 && x[12] === b12) return;
      b7 = x[7]; b8 = x[8]; b9 = x[9]; b10 = x[10]; b11 = x[11]; b12 = x[12];
      const heel = clamp(x[12], flat + 0.1 * down, 0.56 * down), a = clamp(x[7], -18, 2), t = clamp(x[9], 26, 56);
      tilts = throughPoints([
        [0, a], [flat, Math.max(0, a)], [heel, Math.max(0, a)],
        [lerp(heel, down, 0.55), clamp(x[8], 4, t)], [down, t],
        [down + 0.18 * h, Math.max(t, clamp(x[10], t, 82))],
        [down + 0.75 * h, clamp(x[11], -10, 22)], [1 - 0.05 * h, a],
      ], FINE);
      const b = tilts.slice(); for (let i = 0; i < FINE; i++) tilts[i] = 0.25 * b[(i + FINE - 1) % FINE] + 0.5 * b[i] + 0.25 * b[(i + 1) % FINE];
      const e = 0.004;
      bt0 = tiltAt(down); bt0b = tiltAt(down - e); bt1 = tiltAt(0); bt1b = tiltAt(e);
    };
    const ankle = (x, p, foot, out) => {
      const tilt = tiltAt(p);
      if (p <= down) { out[0] = foot.along(tilt); out[1] = foot.up(tilt); out[2] = tilt; out[3] = toeBend(tilt, most); return out; }
      const u = (p - down) / h, e = 0.004, t0 = bt0, t0b = bt0b, t1 = bt1, t1b = bt1b, slope = (f, a, b) => ((f(b) - f(a)) / e) * h;
      const z = quintic(u, foot.along(t0), slope(foot.along, t0b, t0), length + foot.along(t1), slope(foot.along, t1, t1b)), y = quintic(u, foot.up(t0), slope(foot.up, t0b, t0), foot.up(t1), slope(foot.up, t1, t1b));
      const hill = 16 * u * u * (1 - u) * (1 - u), skew = hill * (2 * u - 1), bend = toeBend(t0, most) * (1 - smoothstep(0, 0.5, u));
      out[0] = z + x[13] * hill + x[14] * skew; out[2] = tilt; out[3] = bend;
      const clear = foot.lowest(tilt, bend), want = clear + 0.018 * Math.min(1, u / 0.07) * smoothstep(1, 0.93, u), y1 = y + x[15] * hill + x[16] * skew, k = 0.005;
      out[1] = want + 0.5 * (y1 - want + Math.sqrt((y1 - want) ** 2 + k * k * hill));
      return out;
    };
    const hipTerm = (x, k) => (k < 3 ? [x[1 + 2 * k], x[2 + 2 * k]] : [x[17 + 2 * (k - 3)], x[18 + 2 * (k - 3)]]);
    const hipHeight = (x, p) => {
      let y = x[0];
      for (let k = 0; k < 5; k++) { const [ck, sk] = hipTerm(x, k); y += ck * Math.cos(2 * TAU * (k + 1) * p) + sk * Math.sin(2 * TAU * (k + 1) * p); }
      return y;
    };
    const hipHeightAt = (x, i) => {
      let y = x[0];
      for (let k = 0; k < 3; k++) y += x[1 + 2 * k] * COS2[k][i] + x[2 + 2 * k] * SIN2[k][i];
      for (let k = 3; k < 5; k++) y += x[17 + 2 * (k - 3)] * COS2[k][i] + x[18 + 2 * (k - 3)] * SIN2[k][i];
      return y;
    };
    const base = foot.up(0), A = [0, 0, 0, 0]; let tight = 0.1;

    // Tapered spring-mass stance force pulse averaging to exactly 1 body weight over [0, 0.5), strictly 0 in flight [down, 0.5).
    const grfAim = (pHalf) => {
      if (pHalf >= down) return 0;
      const s1 = Math.sin((Math.PI * pHalf) / down);
      return (1 / (2 * down)) * (0.65 * (Math.PI / 2) * s1 + 0.35 * 2 * s1 * s1);
    };

    const swayAt = new Float64Array(N), surgeAt = new Float64Array(N);
    const refreshWave = () => {
      for (let i = 0; i < N; i++) {
        const p = i / N, k = i & 1;
        swayAt[i] = k ? -wave(sway, wrap(p + 0.5)) : wave(sway, p);
        surgeAt[i] = wave(surge, wrap(p + k / 2));
      }
    };
    const residuals = (x) => {
      bake(x); const r = [];
      for (let i = 0; i < N; i++) {
        const p = i / N, o = pelvis.hip[i], k = i & 1, { upper, lower, reach } = size[k]; ankle(x, p, feet[k], A);
        const swing = p > down ? Math.sin((Math.PI * (p - down)) / h) ** 2 : 0;
        const dx = -(half + swingOut * swing) - (swayAt[i] + o[0]), dy = A[1] - (base + hipHeightAt(x, i) + o[1]), dz = land + A[0] - length * p - (surgeAt[i] + o[2]);
        const d = Math.hypot(dx, dy, dz), free = freedom(p, down), D = Math.min(within(d, reach, free), reach), over = 0.5 * (d - reach + Math.sqrt((d - reach) ** 2 + 2.5e-7)) * (1 - 0.9 * free);
        const knee = 180 - Math.acos(clamp((upper * upper + lower * lower - D * D) / (2 * upper * lower), -1, 1)) / DEG;
        const atHip = Math.acos(clamp((upper * upper + D * D - lower * lower) / (2 * upper * D), -1, 1)) / DEG, thigh = Math.atan2(dz, -dy) / DEG + atHip;
        const w = p < down ? 1.35 : 1;
        r.push((w * (thigh + pelvis.tilt[i] - aim.hip.mean[i])) / 6, (w * (knee - aim.knee.mean[i])) / aim.knee.sd[i], (w * (knee - thigh - A[2] - aim.ankle.mean[i])) / aim.ankle.sd[i], over * 4000 * tight, (0.35 * (A[2] - tiltAim[i])) / 6);
      }
      for (let i = 0; i < N / 2; i++) {
        const pHalf = i / N;
        let a = legsLift[i];
        for (let k = 0; k < 5; k++) { const [ck, sk] = hipTerm(x, k), w = (2 * TAU * (k + 1)) / period; a -= (w * w * (ck * COS2[k][i] + sk * SIN2[k][i])) / G; }
        r.push((a - (grfAim(pHalf) - 1)) / (pHalf >= down ? 0.035 : 0.095));
      }
      x.forEach((a, k) => { if (around[k] !== null && loose[k]) r.push((2 * (a - around[k])) / loose[k]); });
      return r;
    };
    const cost = (r) => r.reduce((a, b) => a + b * b, 0);
    function fit(rounds) {
      refreshWave();
      let r = residuals(x), c = cost(r), damp = 0.01; const n = x.length;
      for (let it = 0; it < rounds; it++) {
        const D = x.map((_, k) => { const y = x.slice(), e = 0.05 * unit[k]; y[k] += e; const t = residuals(y); return t.map((a, i) => ((a - r[i]) / e) * unit[k]); });
        const M = D.map((a) => D.map((b) => a.reduce((t, y, i) => t + y * b[i], 0))), g = D.map((a) => a.reduce((t, y, i) => t + y * r[i], 0));
        let better = false;
        for (let trial = 0; trial < 5 && !better; trial++) {
          const step = linear(M.map((m, i) => m.map((y, j) => (i === j ? y * (1 + damp) + 1e-6 : y))), g), y = x.map((a, k) => a - clamp(step[k], -3, 3) * unit[k]), t = residuals(y), ct = cost(t);
          if (ct < c) { better = c - ct > 1e-4 * c; for (let k = 0; k < n; k++) x[k] = y[k]; r = t; c = ct; damp *= 0.3; if (!better) return c; } else damp *= 6;
        }
        if (!better) break;
      }
      bake(x); return c;
    }

    const hip = new THREE.Vector3(), goal = new THREE.Vector3(), knees = (p, l) => pelvis.yaw[Math.round(p * N) % N] + l.m * -hipTurn[Math.round(wrap(p + l.late) * N) % N];
    const out = own.runToes * DEG;
    function footAt(l, k, p, into) {
      ankle(x, p, feet[k], A);
      const yaw = l.m * (out - feet[k].out), swing = p > down ? Math.sin((Math.PI * (p - down)) / h) ** 2 : 0;
      into.set(l.m * (half + swingOut * swing), A[1], land - length * p + A[0]);
      const roll = A[0] - (p > down ? length * smoothstep(0, 1, (p - down) / h) : 0); into.x += roll * Math.sin(yaw); into.z -= roll * (1 - Math.cos(yaw));
      return { yaw, tilt: A[2], bend: A[3], free: freedom(p, down) };
    }
    function whole(real = 1) {
      const P = Array.from({ length: N }, () => new Float64Array(points.length * 3)), joint = [];
      for (let i = 0; i < N; i++) {
        const p = i / N; modeAt.fill(0); modeAt.set(own.runModes);
        hip.set(wave(sway, p), base + hipHeight(x, p), wave(surge, p)); upperBody(s, p, hip, { isRun: true });
        for (let b = 1; b < B; b++) if (!LEGS.some((l) => b === l.thigh || b === l.calf || b === l.foot || b === l.toe)) place(b);
        LEGS.forEach((l, k) => { const f = footAt(l, k, wrap(p + l.late), goal); bendLeg(l, goal, knees(p, l), f.tilt, f.yaw, f.bend, f.free); });
        points.forEach((pt, j) => { _a.copy(pt.at).applyQuaternion(q[pt.bone]).add(at[pt.bone]).toArray(P[i], j * 3); });
        joint.push([at[LEGS[0].thigh].toArray(), at[LEGS[0].calf].toArray(), at[LEGS[0].foot].toArray()]);
      }
      const W = TAU / period, F = FOURIER_F;
      const sum = Array.from({ length: N }, () => new Float64Array(8));
      points.forEach((pt, j) => {
        for (let c = 0; c < 3; c++) {
          const acc = new Float64Array(N);
          for (const [k, C, S] of F) { let a = 0, b = 0; for (let i = 0; i < N; i++) { a += P[i][j * 3 + c] * C[i]; b += P[i][j * 3 + c] * S[i]; } a *= (-2 / N) * (k * W) ** 2; b *= (-2 / N) * (k * W) ** 2; for (let i = 0; i < N; i++) acc[i] += a * C[i] + b * S[i]; }
          for (let i = 0; i < N; i++) { const t = sum[i], y = P[i][j * 3 + 1]; t[c] += pt.m * acc[i]; if (c === 1) { t[3] += pt.m * P[i][j * 3] * (real * acc[i] + G); t[4] += pt.m * P[i][j * 3 + 2] * (real * acc[i] + G); t[6] += pt.m * y; } if (c === 0) t[3] -= pt.m * y * acc[i]; if (c === 2) t[4] -= pt.m * y * acc[i]; }
        }
      });
      const M = mass.weight; let tallNow = 0;
      const force = sum.map((t) => {
        const Fy = t[1] + M * G, denom = Math.max(0.2 * M * G, real * t[1] + M * G);
        tallNow += t[6] / M / N;
        return { F: [t[0], Fy, t[2]], raw: [t[3], t[4]], zero: [t[3] / denom, t[4] / denom] };
      });
      return { force, tall: tallNow, joint };
    }
    const load = (p) => (p >= down ? 0 : Math.sin((Math.PI * p) / down));
    const press = (p, f) => {
      const t = tiltAt(p), a = f.along(t) + f.press(t), heel = f.along(-2) + f.press(-2), ball = f.along(6) + f.press(6);
      return p < flat || p > off0 ? a : lerp(heel, ball, smoothstep(flat, Math.max(off0, clamp(x[12], flat + 0.1 * down, 0.56 * down)), p));
    };
    const wanted = (p, k) => { const l = LEGS[k], t = wrap(p + l.late), w = load(t); return w ? [w, l.m * half, land - length * t + press(t, feet[k])] : [0, 0, 0]; };

    // Precompute Fourier basis [1, cos1, sin1, ..., cos11, sin11] across N phases for variable-load Hill balance across stance + flight.
    const PHI = Array.from({ length: N }, (_, i) => {
      const rowB = new Float64Array(23); rowB[0] = 1;
      for (let k = 1; k <= 11; k++) { rowB[2 * k - 1] = Math.cos((TAU * k * i) / N); rowB[2 * k] = Math.sin((TAU * k * i) / N); }
      return rowB;
    });
    let last = null;
    function balance(real) {
      last = whole(real);
      const MG = mass.weight * G, W = TAU / period;
      for (let i = 0; i < N; i++) {
        let a = 0;
        for (let k = 0; k < 5; k++) { const [ck, sk] = hipTerm(x, k), w = (2 * TAU * (k + 1)) / period, p = 2 * TAU * (k + 1) * (i / N); a -= (w * w * (ck * Math.cos(p) + sk * Math.sin(p))) / G; }
        legsLift[i] = clamp(last.force[i].F[1] / MG - 1 - a, -1.8, 1.8);
      }
      const err = [new Float64Array(N), new Float64Array(N)], nLoad = new Float64Array(N);
      let worst = 0;
      for (let i = 0; i < N; i++) {
        const [a, b] = [wanted(i / N, 0), wanted(i / N, 1)], w = a[0] + b[0], fi = last.force[i];
        if (w > 1e-4) {
          const nPos = real ? Math.max(0.15, (real * (fi.F[1] - MG) + MG) / MG) : 1;
          nLoad[i] = nPos;
          for (const c of [0, 1]) {
            const cop = (a[0] * a[1 + c] + b[0] * b[1 + c]) / w;
            err[c][i] = fi.raw[c] / MG - nPos * cop;
            if (a[0] > 0.2 || b[0] > 0.2) worst = Math.max(worst, Math.abs(fi.raw[c] / (nPos * MG) - cop));
          }
        } else {
          nLoad[i] = 0;
          err[0][i] = -(last.tall * fi.F[0]) / MG;
          err[1][i] = -(last.tall * fi.F[2]) / MG;
        }
      }
      const mu = new Float64Array(23);
      for (let k = 1; k <= 11; k++) mu[2 * k - 1] = mu[2 * k] = ((k * W) ** 2 * last.tall) / G;
      const ATA = Array.from({ length: 23 }, (_, r) => {
        const rowM = new Float64Array(23);
        rowM[r] = r === 0 ? 0.05 : 0.02 * (1 + (r >> 1));
        return rowM;
      });
      const ATb = [new Float64Array(23), new Float64Array(23)], qRow = new Float64Array(23);
      for (let i = 0; i < N; i++) {
        // The feet can only correct the balance while they carry it, so stance counts for more than flight.
        const phi = PHI[i], nl = nLoad[i], weight = nl > 0 ? 2.5 : 1;
        for (let j = 0; j < 23; j++) qRow[j] = weight * (nl + mu[j]) * phi[j];
        for (let r = 0; r < 23; r++) {
          const qr = qRow[r], qe = weight * qr;
          ATb[0][r] += qe * err[0][i];
          ATb[1][r] += qe * err[1][i];
          for (let col = r; col < 23; col++) ATA[r][col] += qr * qRow[col];
        }
      }
      for (let r = 0; r < 23; r++) for (let col = 0; col < r; col++) ATA[r][col] = ATA[col][r];
      for (const [c, to] of [[0, sway], [1, surge]]) {
        const dc = linear(ATA.map((rowM) => Array.from(rowM)), Array.from(ATb[c]));
        if (c) land = clamp(land + clamp(dc[0], -0.035, 0.035), settled ? settled - 0.02 : 0.06 * length, settled ? settled + 0.02 : 0.36 * length);
        else to[0] -= clamp(dc[0], -0.02, 0.02);
        for (let k = 1; k <= 11; k++) {
          const a = dc[2 * k - 1], b = dc[2 * k], most = 0.016 / k, step = Math.min(1, most / (1e-9 + Math.hypot(a, b)));
          to[2 * k - 1] -= a * step;
          to[2 * k] -= b * step;
        }
      }
      return worst;
    }

    let c = 0, worst = 0;
    bake(x); for (let round = 0; round < 3; round++) balance(0);
    fit(6);
    for (const [real, hard, rounds] of [[0, 0.1, 4], [0.5, 0.25, 4], [1, 0.4, 4], [1, 0.7, 4], [1, 1, 4], [1, 1, 8]]) {
      if (real && !settled) settled = land;
      tight = hard; balance(real); balance(real); c = fit(rounds);
    }
    for (let round = 0; round < 5; round++) worst = balance(1);

    const moment = { ankle: 0, knee: 0, hip: 0 }, lift = [];
    for (let i = 0; i < N; i++) {
      const p = i / N, w = p < down ? 1 : 0, { F } = last.force[i]; lift.push(F[1] / mass.weight / G);
      if (!w) continue;
      const cop = land - length * p + press(p, feet[0]), t = (j) => ((cop - j[2]) * Math.max(0, F[1]) + j[1] * F[2]) / mass.weight;
      moment.ankle = Math.max(moment.ankle, t(last.joint[i][2])); moment.knee = Math.max(moment.knee, -t(last.joint[i][1])); moment.hip = Math.max(moment.hip, Math.abs(t(last.joint[i][0])));
    }
    return { isRun: true, mode: 'run', speed, s, period, length, down, both: 0, flight, x, tilts, sway, surge, land, half, out, fitted: c, worst, moment, lift, tall: last.tall, hipHeight, ankle, tiltAt, footAt, wanted, knees, base };
  }

  // ---- arms clear of the body: held further out by as much as this person needs (separately for walk and folded-arm run)
  const volume = actor.rig?.userData?.syncAvatar?.bodyVolume, invMat = new THREE.Matrix4(), invQuat = new THREE.Quaternion();
  function clearArms(w) {
    if (!volume) return;
    const target = w.isRun ? armOutRun : armOut;
    const deepAt = (deg) => {
      target.L = target.R = deg * DEG; let deep = 0;
      for (let i = 0; i < 12; i++) { write(w, i / 12); root.updateMatrixWorld(true); invMat.copy(root.matrixWorld).invert(); root.getWorldQuaternion(invQuat).invert(); volume.refresh(invMat, invQuat); deep = Math.max(deep, volume.armDepth(invMat)); }
      return deep;
    };
    if (deepAt(0) < 0.004) return;
    for (let coarse = 4; coarse <= 28; coarse += 4) {
      if (deepAt(coarse) < 0.004) {
        for (let d = coarse - 3; d < coarse; d++) if (deepAt(d) < 0.004) return;
        target.L = target.R = coarse * DEG;
        return;
      }
    }
  }

  // ---- into the bones -------------------------------------------------------------------------------------------------------------------

  const hip = new THREE.Vector3(), goals = LEGS.map(() => new THREE.Vector3());
  const back = new THREE.Quaternion(), rel = new THREE.Matrix4(), wish = new THREE.Matrix4(), one = new THREE.Vector3(1, 1, 1), _v = new THREE.Vector3();
  function apply() {
    const { group } = character;
    _v.copy(at[0]).sub(V(0)); _v.y += floor; _v.multiplyScalar(scaleFactor);
    group.parent.updateWorldMatrix(true, false); rel.copy(group.parent.matrixWorld).invert().multiply(root.matrixWorld).multiply(wish.compose(_v, back.identity(), one));
    rel.decompose(group.position, group.quaternion, _v); group.scale.setScalar(scaleFactor);
    for (let b = 0; b < B; b++) bones[b].quaternion.copy(PARENT[b] < 0 ? q[b] : back.copy(q[PARENT[b]]).invert().multiply(q[b]));
    for (const l of LEGS) { const limb = actor.rig?.limbs?.find((x) => x.side === l.m); if (limb) { limb.footLift = undefined; } }
  }

  /** Pose at a phase of the right leg on a straight line; `uneven` shifts hips and feet. */
  function write(w, p, uneven = null) {
    const { s, isRun } = w;
    setHands(isRun);
    if (!uneven) { modeAt.fill(0); modeAt.set(isRun ? own.runModes : own.modes); }
    hip.set(wave(w.sway, p) + (uneven?.hip[0] ?? 0), w.base + w.hipHeight(w.x, p), wave(w.surge, p) + (uneven?.hip[1] ?? 0));
    const how = LEGS.map((l, k) => { const f = w.footAt(l, k, wrap(p + l.late), goals[k]); if (uneven) { goals[k].x += uneven.feet[k][0]; goals[k].z += uneven.feet[k][1]; } return f; });
    upperBody(s, p, hip, { isRun });
    let low = 0;
    LEGS.forEach((l, k) => { const H = place(l.thigh), r = size[k].reach + 0.04 * how[k].free, r2 = (H.x - goals[k].x) ** 2 + (H.z - goals[k].z) ** 2, need = H.y - goals[k].y - Math.sqrt(Math.max(0, r * r - r2)); low = Math.max(low, 0.5 * (need + Math.sqrt(need * need + 2e-6))); });
    at[0].y -= low;
    LEGS.forEach((l, k) => bendLeg(l, goals[k], w.knees(p, l), how[k].tilt, how[k].yaw, how[k].bend, how[k].free));
    apply();
  }

  /** Pose along a curved path with world-locked stance anchors, centripetal hip/trunk bank and top-down steering. */
  function writeCurved(w, p, hipShift, footGoals, steer) {
    const { s, isRun } = w;
    setHands(isRun);
    const bankDrop = w.base * (1 - 1 / Math.sqrt(1 + 0.55 * steer.gamma * steer.gamma));
    hip.set(
      wave(w.sway, p) + hipShift[0] + steer.hipBank,
      w.base + w.hipHeight(w.x, p) - bankDrop,
      wave(w.surge, p) + hipShift[1],
    );
    upperBody(s, p, hip, { isRun, steer });
    let low = 0;
    LEGS.forEach((l, k) => {
      goals[k].copy(footGoals[k].pos);
      const H = place(l.thigh), r = size[k].reach + 0.04 * footGoals[k].free, r2 = (H.x - goals[k].x) ** 2 + (H.z - goals[k].z) ** 2;
      const need = H.y - goals[k].y - Math.sqrt(Math.max(0, r * r - r2));
      low = Math.max(low, 0.5 * (need + Math.sqrt(need * need + 2e-6)));
    });
    at[0].y -= low;
    LEGS.forEach((l, k) => {
      const fg = footGoals[k], neutralYaw = l.m * (w.out - feet[k].out);
      const kneeYaw = w.knees(p, l) + 0.45 * wrapAngle(fg.yaw - neutralYaw);
      bendLeg(l, goals[k], kneeYaw, fg.tilt, fg.yaw, fg.bend, fg.free);
    });
    apply();
  }

  const transition = walkRunTransition(leg, person);
  const solvedWalk = new Map(), solvedRun = new Map();
  let armedWalk = false, armedRun = false;

  function solveMode(speed, mode = 'walk') {
    const isRun = mode === 'run' || (mode === 'auto' && speed >= transition);
    if (isRun) {
      const key = Math.round(clamp(speed, 1.7, 5.0) * 50) / 50;
      if (solvedRun.has(key)) return solvedRun.get(key);
      let w = solveRun(key);
      const cap = 2.05 * strength, use = w.moment.ankle / cap, quicker = 1 + clamp(0.45 * (use - 0.9), 0, 0.1);
      if (quicker > 1.01) w = solveRun(key, quicker);
      if (!armedRun) {
        armedRun = true; clearArms(w);
        // Arms held further out move the mass, so this first speed is balanced again; otherwise it would keep the arms-in solution.
        if (armOutRun.L > 0) w = solveRun(key, quicker > 1.01 ? quicker : 1);
      }
      w.strain = use;
      solvedRun.set(key, w);
      return w;
    }
    const key = Math.round(clamp(speed, 0.35, 2.1) * 50) / 50;
    if (solvedWalk.has(key)) return solvedWalk.get(key);
    let w = solveWalk(key); const use = w.moment.ankle / strength, quicker = 1 + clamp(0.5 * (use - 0.8), 0, 0.12);
    if (quicker > 1.01) w = solveWalk(key, quicker);
    w.strain = use;
    if (!armedWalk) { armedWalk = true; clearArms(w); }
    solvedWalk.set(key, w); return w;
  }

  /** One gait (walking or running) at `speed`, optionally turning at `turn` (rad/s or function of time). */
  function gaitAt(speed, options = {}) {
    const opts = typeof options === 'string' ? { mode: options } : (options ?? {});
    const mode = opts.mode ?? 'walk';
    let activeTurn = opts.turn ?? 0;
    const step0 = opts.step0 ?? 0;
    let origin = opts.origin ? { t: 0, x: 0, z: 0, yaw: 0, ...opts.origin } : { t: 0, x: 0, z: 0, yaw: 0 };
    const tBase = origin.t;
    const w = solveMode(speed, mode), isRun = w.isRun, T = w.period / 2, a = Math.sqrt(G / w.tall) * T;
    const late = [0], wide = 0.6;
    const SD = isRun
      ? { time: 0.009 * T, place: 0.009, side: 0.007, manner: 0.25 }
      : { time: 0.014 * T, place: 0.011, side: 0.012, manner: 0.3 };
    const lateness = (k) => { if (!variation || k <= 0) return 0; while (late.length <= k) late.push(late[late.length - 1] + variation * SD.time * noise.time(late.length)); return late[k]; };
    const stepAt = (k) => (variation && k >= 0 ? [variation * SD.side * noise.side(k), w.speed * lateness(k) + variation * SD.place * noise.place(k)] : [0, 0]);
    const respond = (x) => (x <= 0 ? 0.5 * (Math.exp(a * x) - Math.exp(a * (x - 1))) : x >= 1 ? 0.5 * (Math.exp(-a * (x - 1)) - Math.exp(-a * x)) : 1 - 0.5 * (Math.exp(-a * x) + Math.exp(a * (x - 1))));
    const uneven = { hip: [0, 0], feet: [[0, 0], [0, 0]] };

    function rawSteps(tau) {
      if (!variation || tau < 0) return tau / T;
      let k = Math.max(0, Math.floor(tau / T) - 1); while ((k + 1) * T + lateness(k + 1) <= tau) k++; while (k > 0 && k * T + lateness(k) > tau) k--;
      const t0 = k * T + lateness(k), t1 = (k + 1) * T + lateness(k + 1), before = k > 0 ? t0 - ((k - 1) * T + lateness(k - 1)) : t1 - t0, after = (k + 2) * T + lateness(k + 2) - t1, f = clamp((tau - t0) / (t1 - t0), 0, 1);
      const m0 = (2 * (t1 - t0)) / (before + t1 - t0), m1 = (2 * (t1 - t0)) / (after + t1 - t0), f2 = f * f, f3 = f2 * f;
      return k + (f3 - 2 * f2 + f) * m0 + (3 * f2 - 2 * f3) + (f3 - f2) * m1;
    }
    const steps = (t) => step0 + rawSteps(t - tBase);
    /** Inverse of `steps(t)`: exact time when step counter reaches `uTarget`. */
    function timeOf(uTarget) {
      const uRel = uTarget - step0;
      if (!variation || uRel <= 0) return tBase + uRel * T;
      const k = Math.floor(uRel), t0 = k * T + lateness(k), t1 = (k + 1) * T + lateness(k + 1);
      let lo = t0, hi = t1, tau = lerp(t0, t1, uRel - k);
      for (let it = 0; it < 6; it++) {
        const err = rawSteps(tau) - uRel;
        if (Math.abs(err) < 1e-9) break;
        if (err < 0) lo = tau; else hi = tau;
        tau = 0.5 * (lo + hi);
      }
      return tBase + tau;
    }

    let pathFn = createPath(w.speed, activeTurn, origin), anchors = new Map();
    let lastPoseTime = null, spliced = Boolean(origin.x || origin.z || origin.yaw), spliceAt = null, prevOmega = 0;
    const pRef = 0.3 * w.down, A = [0, 0, 0, 0];
    const quintic = (u, p0, v0, p1, v1) => { const d = p1 - p0, u3 = u * u * u, u4 = u3 * u, u5 = u4 * u; return p0 + v0 * u + (10 * d - 6 * v0 - 4 * v1) * u3 + (-15 * d + 8 * v0 + 7 * v1) * u4 + (6 * d - 3 * v0 - 3 * v1) * u5; };

    /** Fixed world-space contact anchor for step `k` (even = right, odd = left), so a planted sole never spins or slides on a curve. */
    function anchor(k) {
      if (anchors.has(k)) return anchors.get(k);
      const sideIdx = ((k % 2) + 2) % 2, l = LEGS[sideIdx], foot = feet[sideIdx];
      const tStrike = timeOf(k), tRef = timeOf(k + 2 * pRef), P = pathFn(tRef), om = P.turn;
      const halfTurn = w.half + 0.018 * Math.min(1.5, Math.abs(om));
      const dx = l.m * halfTurn + (variation && k >= 0 ? variation * SD.side * noise.side(k) : 0);
      const dz = w.land - w.length * pRef + (variation && k >= 0 ? variation * SD.place * noise.place(k) : 0);
      const c = Math.cos(P.yaw), s = Math.sin(P.yaw);
      const info = {
        tStrike,
        tRef,
        x: P.x + dx * c + dz * s,
        z: P.z - dx * s + dz * c,
        yaw: P.yaw + l.m * (w.out - foot.out) + 0.1 * om * T,
      };
      anchors.set(k, info);
      return info;
    }

    function ensureTurn(turnSpec, atTime) {
      if (turnSpec === undefined || turnSpec === activeTurn) return;
      const tSplice = lastPoseTime ?? atTime ?? 0;
      if (lastPoseTime === null || Math.abs(tSplice - tBase) < 1e-9) {
        activeTurn = turnSpec;
        pathFn = createPath(w.speed, activeTurn, origin);
        anchors = new Map();
        return;
      }
      // Lock any currently planted stance anchors on the pre-splice path before splicing C1-continuously from P(tSplice).
      const uNow = steps(tSplice), pNow = wrap(uNow / 2);
      LEGS.forEach((l, i) => {
        const mine = wrap(pNow + l.late), k = 2 * Math.floor((uNow - i) / 2 + 1e-9) + i;
        if (mine <= w.down) anchor(k);
      });
      const P0 = pathFn(tSplice);
      prevOmega = P0.turn;
      spliceAt = tSplice;
      spliced = true;
      origin = { t: tSplice, x: P0.x, z: P0.z, yaw: P0.yaw };
      activeTurn = turnSpec;
      pathFn = createPath(w.speed, activeTurn, origin);
      for (const [k, info] of anchors) {
        if (info.tStrike > tSplice + 1e-6) anchors.delete(k);
      }
    }

    const footGoals = LEGS.map(() => ({ pos: new THREE.Vector3(), yaw: 0, tilt: 0, bend: 0, free: 0 }));
    const ramp = isRun ? 0.25 : w.both, baseModes = isRun ? own.runModes : own.modes;
    const swingOutCurved = isRun ? 0.02 + 0.01 * clamp(w.s - 0.85, 0, 0.8) : 0.012;

    return {
      mode: w.mode, isRun, speed: w.speed, period: w.period, solution: w, strikes: { R: 0, L: 0.5 }, steps,
      phase: (t, side) => wrap(steps(t) / 2 + (side === 'L' ? 0.5 : 0)),
      stands(t, side) { const p = this.phase(t, side); return p > 0.004 && p < w.down - 0.004; },
      airborne(t) { return !this.stands(t, 'R') && !this.stands(t, 'L'); },
      path(t, turnOverride) { ensureTurn(turnOverride, t); return pathFn(t); },
      pose(t, { turn: turnOverride, moveRoot = false } = {}) {
        ensureTurn(turnOverride, t);
        lastPoseTime = t;
        const u = steps(t), uRel = u - step0, p = wrap(u / 2), zRel = w.speed * (t - tBase), z = w.speed * t;
        const turning = Boolean(spliced || (activeTurn && (typeof activeTurn === 'function' || Math.abs(activeTurn) >= 1e-6)));

        if (!turning && !moveRoot && !step0) {
          character.human.setGaze(0.035, 0.012);
          if (!variation) write(w, p);
          else {
            modeAt.fill(0);
            for (let i = 0; i < baseModes.length; i++) { const k = Math.floor(u / 2), f = u / 2 - k, e = f * f * (3 - 2 * f); modeAt[i] = baseModes[i] + variation * SD.manner * lerp(noise.modes[i](k), noise.modes[i](k + 1), e); }
            const slip = (w.length / 2) * uRel - zRel, h = uneven.hip; h[0] = 0; h[1] = 0;
            let rSum = 0;
            for (let k = Math.floor(u) - 5; k <= Math.floor(u) + 5; k++) { const d = stepAt(k), r = respond(u - k - ramp * wide); rSum += r; h[0] += r * d[0]; h[1] += r * (d[1] + slip); }
            h[1] += (1 - rSum) * slip;
            LEGS.forEach((l, i) => {
              const mine = wrap(p + l.late), k = 2 * Math.floor((u - i) / 2 + 1e-9) + i, from = stepAt(k), to = stepAt(k + 2);
              const uAir = mine > w.down ? (mine - w.down) / (1 - w.down) : 0;
              const e = mine > w.down ? ((x) => x * x * x * (10 - 15 * x + 6 * x * x))(isRun ? clamp((uAir - 0.08) / 0.84, 0, 1) : uAir) : 0;
              uneven.feet[i][0] = lerp(from[0], to[0], e); uneven.feet[i][1] = lerp(from[1], to[1], e) + slip;
            });
            write(w, p, uneven);
          }
          root.updateMatrixWorld(true);
          character.human.solve();
          return z;
        }

        // Curved path (or explicit world root motion): world-locked stance anchors + body-corridor C1 swing + centripetal banking.
        const P = pathFn(t), cYaw = Math.cos(P.yaw), sYaw = Math.sin(P.yaw);
        const om = spliceAt !== null ? lerp(prevOmega, P.turn, smoothstep(0, 0.18, Math.abs(t - spliceAt))) : P.turn;
        if (moveRoot) {
          root.position.set(P.x, 0, P.z);
          root.rotation.set(0, P.yaw, 0);
          root.updateMatrixWorld(true);
        }
        modeAt.fill(0);
        for (let i = 0; i < baseModes.length; i++) {
          if (!variation) modeAt[i] = baseModes[i];
          else { const k = Math.floor(u / 2), f = u / 2 - k, e = f * f * (3 - 2 * f); modeAt[i] = baseModes[i] + variation * SD.manner * lerp(noise.modes[i](k), noise.modes[i](k + 1), e); }
        }
        const hipShift = [0, 0];
        if (variation) {
          const slip = (w.length / 2) * uRel - zRel;
          for (let k = Math.floor(u) - 5; k <= Math.floor(u) + 5; k++) {
            const d = stepAt(Math.round(k - step0)), r = respond(u - k - ramp * wide);
            hipShift[0] += r * d[0];
            hipShift[1] += r * (d[1] + slip);
          }
        }

        const ePhase = 0.004, hAir = 1 - w.down;
        LEGS.forEach((l, i) => {
          const mine = wrap(p + l.late), k = 2 * Math.floor((u - i) / 2 + 1e-9) + i, foot = feet[i], fg = footGoals[i];
          w.ankle(w.x, mine, foot, A);
          fg.tilt = A[2]; fg.bend = A[3]; fg.free = freedom(mine, w.down);
          const a0 = anchor(k);
          if (mine <= w.down) {
            const r = foot.along(A[2]);
            const wx = a0.x + r * Math.sin(a0.yaw), wz = a0.z + r * Math.cos(a0.yaw);
            const dx = wx - P.x, dz = wz - P.z;
            fg.pos.set(dx * cYaw - dz * sYaw, A[1], dx * sYaw + dz * cYaw);
            fg.yaw = wrapAngle(a0.yaw - P.yaw);
          } else {
            const a1 = anchor(k + 2), us = (mine - w.down) / hAir;
            const tOff = timeOf(k + 2 * w.down), tOn = timeOf(k + 2), dtSwing = Math.max(0.05, tOn - tOff);
            const rOff = foot.along(w.tiltAt(w.down)), rOffB = foot.along(w.tiltAt(w.down - ePhase));
            const rOn = foot.along(w.tiltAt(0)), rOnF = foot.along(w.tiltAt(ePhase));
            const vOff = ((rOff - rOffB) / (ePhase * w.period)) * dtSwing;
            const vOn = ((rOnF - rOn) / (ePhase * w.period)) * dtSwing;
            const x0 = a0.x + rOff * Math.sin(a0.yaw), z0 = a0.z + rOff * Math.cos(a0.yaw);
            const x1 = a1.x + rOn * Math.sin(a1.yaw), z1 = a1.z + rOn * Math.cos(a1.yaw);
            let wx = quintic(us, x0, vOff * Math.sin(a0.yaw), x1, vOn * Math.sin(a1.yaw));
            let wz = quintic(us, z0, vOff * Math.cos(a0.yaw), z1, vOn * Math.cos(a1.yaw));
            const cdx = x1 - x0, cdz = z1 - z0, cl = Math.hypot(cdx, cdz) || 1, tx = cdx / cl, tz = cdz / cl;
            const hill = 16 * us * us * (1 - us) * (1 - us), skew = hill * (2 * us - 1);
            const along = w.x[13] * hill + w.x[14] * skew;
            wx += along * tx;
            wz += along * tz;
            const dx = wx - P.x, dz = wz - P.z;
            let xb = dx * cYaw - dz * sYaw;
            const zb = dx * sYaw + dz * cYaw;
            const xLane = l.m * (w.half + swingOutCurved + 0.028 * Math.min(1.5, Math.abs(om)));
            xb += l.m * Math.max(0, l.m * (xLane - xb)) * hill;
            fg.pos.set(xb, A[1], zb);
            const mj = us * us * us * (10 - 15 * us + 6 * us * us);
            const wyaw = a0.yaw + wrapAngle(a1.yaw - a0.yaw) * mj;
            fg.yaw = wrapAngle(wyaw - P.yaw);
          }
        });

        // Centripetal banking + top-down steering cascade (eyes -> head -> trunk -> pelvis)
        const gamma = clamp((w.speed * om) / G, -0.58, 0.58), bank = Math.atan(gamma);
        const pelRoll = -turnCfg.pelvisBank * bank;
        const chestWorld = -(isRun ? Math.max(0.46, turnCfg.chestBankRun) : Math.max(0.23, turnCfg.chestBankWalk)) * bank;
        let hipBank = w.tall * (isRun ? 0.86 : 0.82) * gamma;
        // Keep lateral hip bank within the geometric horizontal reach of any planted stance leg so tight sprint turns never pull a sole.
        LEGS.forEach((l, i) => {
          if (footGoals[i].free > 0.05) return;
          const gz = footGoals[i].pos.z - (wave(w.surge, p) + hipShift[1]);
          const maxHoriz = 0.94 * size[i].reach;
          const maxDx = Math.sqrt(Math.max(0.01, maxHoriz * maxHoriz - gz * gz));
          const baseX = wave(w.sway, p) + hipShift[0] + hipOff[i].x - footGoals[i].pos.x;
          hipBank = clamp(hipBank, -maxDx - baseX, maxDx - baseX);
        });
        const steer = {
          omega: om,
          gamma,
          bank,
          hipBank,
          pelvisYaw: clamp(0.03 * om, -0.08, 0.08),
          pelvisRoll: pelRoll,
          spinePitch: 0.04 * Math.abs(gamma),
          spineYaw: clamp(1.5 * turnCfg.spineLead * om, -0.22, 0.22),
          spineRoll: chestWorld - pelRoll,
          headYaw: clamp(1.6 * turnCfg.headLead * om, -0.36, 0.36),
          headRoll: -0.6 * chestWorld,
        };
        character.human.setGaze(clamp(0.14 * om + 0.035, -0.34, 0.34), 0.012);
        writeCurved(w, p, hipShift, footGoals, steer);
        root.updateMatrixWorld(true);
        character.human.solve();
        return z;
      },
    };
  }

  return {
    at: gaitAt,
    walk: (speed, opts = {}) => gaitAt(speed, { ...opts, mode: 'walk' }),
    run: (speed, opts = {}) => gaitAt(speed, { ...opts, mode: 'run' }),
    solve: (speed, mode = 'walk') => solveMode(speed, mode),
    leg, size, strength, stepWidth, runStepWidth, own, mass, feet, armOut, armOutRun,
    transition,
    preferred: 1.36 * Math.sqrt(leg / 0.86) * (1 - 0.0045 * Math.max(0, person.age - 55)) * (1 - 0.006 * Math.max(0, person.bmi - 27)),
    preferredRun: 2.95 * Math.sqrt(leg / 0.86) * (1 - 0.0055 * Math.max(0, person.age - 45)) * (1 - 0.012 * Math.max(0, person.bmi - 25)),
  };
}

/** Solves M x = b by elimination with pivots. */
function linear(M, b) {
  const n = b.length, A = M.map((r, i) => [...r, b[i]]);
  for (let i = 0; i < n; i++) {
    let p = i; for (let j = i + 1; j < n; j++) if (Math.abs(A[j][i]) > Math.abs(A[p][i])) p = j;
    [A[i], A[p]] = [A[p], A[i]];
    for (let j = i + 1; j < n; j++) { const f = A[j][i] / A[i][i]; if (f) for (let k = i; k <= n; k++) A[j][k] -= f * A[i][k]; }
  }
  const x = new Array(n); for (let i = n - 1; i >= 0; i--) { let s = A[i][n]; for (let k = i + 1; k < n; k++) s -= A[i][k] * x[k]; x[i] = s / A[i][i]; } return x;
}
