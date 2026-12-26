// How hard the joints of a moving body have to work: inverse dynamics of a movement that repeats, as a gait laboratory does it.
//
//   const loads = jointLoads(actor, walk);      // walk: createGait(...).at(1.3), or createSquat(...), createLunge(...), createCurl(...), createPushUp(...)
//   loads.moments.L_Calf[i], loads.ground.L[i]  // newton metres and newtons at frame i of loads.frames
//
// 1. The movement is sampled over one round. Each part of the body is six points with its weight and inertia (bodyMass.js).
// 2. Their paths are smoothed and give the accelerations. Gait laboratories cut at about 6 Hz; here it is three swings per round (2 to 6 Hz),
//    for movement made by a program has small jerks that nobody sees, but a force is a second derivative and shows them all.
// 3. Weight and acceleration together say what the floor must push with. It is shared among the parts of the soles that touch, as evenly
//    as can be; a foot that lands or leaves takes over or gives up its load gradually.
// 4. The moment at a joint is what holds everything beyond it: limbs and head from the free end, legs from the foot up. What the hands hold
//    or lean on counts with them.
// Lengths in metres in the frame of `actor.root` (+x left, +y up, +z forward), with the distance walked added to z.

import * as THREE from 'three';
import { weighBody } from './bodyMass.js';
import { BONES } from './vendor/bases.js';
import { smoothstep } from './vendor/geometry.js';

export const GRAVITY = 9.81;
const ALONG = 3;
const NAMES = BONES.map((b) => b.name.replace('Bip01_', '')), TAU = Math.PI * 2;
const id = (name) => NAMES.indexOf(name), arm = (s) => [`${s}_UpperArm`, `${s}_Forearm`, `${s}_Hand`];
const ARMS = ['L', 'R'].flatMap((s) => [`${s}_Clavicle`, ...arm(s)]);

/** What each joint carries, by the bone that turns in it. The legs are held against the floor, all else hangs free. */
const BEYOND = { Spine: ['Spine', 'Spine1', 'Spine2', 'Neck', 'Head', ...ARMS], Neck: ['Neck', 'Head'] };
for (const s of ['L', 'R']) Object.assign(BEYOND, {
  [`${s}_Clavicle`]: [`${s}_Clavicle`, ...arm(s)], [`${s}_UpperArm`]: arm(s), [`${s}_Forearm`]: arm(s).slice(1), [`${s}_Hand`]: arm(s).slice(2),
  [`${s}_Thigh`]: [`${s}_Thigh`, `${s}_Calf`, `${s}_Foot`, `${s}_Toe0`], [`${s}_Calf`]: [`${s}_Calf`, `${s}_Foot`, `${s}_Toe0`], [`${s}_Foot`]: [`${s}_Foot`, `${s}_Toe0`],
});
export const JOINTS = Object.keys(BEYOND);

/** What heel, ball and toes may carry while a foot rolls over the floor, as pressure plates show it. */
const ROLL = [(r) => 1 - 0.97 * smoothstep(0.2, 0.62, r), (r) => 0.03 + 0.97 * smoothstep(0.08, 0.5, r), (r) => 0.03 + 0.97 * smoothstep(0.4, 0.85, r)];
const PLANTED = [0.6, 1, 0.6]; // and in a foot that is set down flat to push the body up
const GIVE = 0.0003; // and how far the turning of the trunk may miss what they do

/** Six places under each sole that press on the floor: heel, ball and toes, inner and outer. Rest pose, with the bone that moves them. */
function solePoints(character) {
  const shoes = character.garments?.find((m) => m.name === 'shoes'), g = (shoes ?? character.meshes.body).geometry, P = g.getAttribute('position'), J = character.host.joints;
  let floor = Infinity; for (let i = 0; i < P.count; i++) floor = Math.min(floor, P.getY(i));
  return Object.fromEntries([['L', 1], ['R', -1]].map(([s, m]) => {
    const under = []; for (let i = 0; i < P.count; i++) if (P.getX(i) * m > 0 && P.getY(i) < floor + 0.012) under.push([P.getX(i), P.getZ(i)]);
    const zs = under.map((p) => p[1]), back = Math.min(...zs), front = Math.max(...zs), ball = J[id(`${s}_Toe0`)][2];
    const across = (z, bone) => { const xs = under.filter((p) => Math.abs(p[1] - z) < 0.012).map((p) => p[0]), a = Math.min(...xs), b = Math.max(...xs), in_ = 0.2 * (b - a); return [a + in_, b - in_].map((x) => ({ bone: id(bone), at: [x, floor, z] })); };
    return [s, [...across(back + 0.022, `${s}_Foot`), ...across(ball - 0.008, `${s}_Foot`), ...across(Math.max(ball + 0.02, front - 0.02), `${s}_Toe0`)]];
  }));
}

/**
 * How far a foot has taken over its load, 0 to 1: it comes and goes while the other one is down as well, a planted foot more quickly. `early`: share of the round by
 * which it begins before the sole is counted as standing. `roll`: how far through its time on the floor it is, null if it never leaves.
 */
function footLoad(motion, early) {
  const n = 480, most = motion.planted ? 0.06 * n : n, on = Object.fromEntries(['L', 'R'].map((s) => [s, Array.from({ length: n }, (_, k) => motion.stands((k / n) * motion.period, s))])), least = Math.max(2, Math.round((0.03 / motion.period) * n));
  const ahead = Math.round(early * n); for (const s of ['L', 'R']) { const was = on[s]; on[s] = was.map((d, k) => d || Array.from({ length: ahead }, (_, i) => was[(k + i + 1) % n]).some(Boolean)); }
  const table = (s, o) => {
    const down = on[s], other = on[o]; if (down.every(Boolean)) return { load: down.map(() => 1), roll: null };
    const run = (k, step, test) => { let c = 0; while (c < n && test((((k + c * step) % n) + n) % n)) c++; return c; };
    const roll = down.map(() => 0), load = down.map((d, k) => {
      if (!d) return 0;
      const since = run(k, -1, (i) => down[i]), left = run(k, 1, (i) => down[i]), start = k - since + 1, end = k + left - 1, both = (i) => down[i] && other[i]; roll[k] = since / (since + left);
      return smoothstep(0, 1, since / (Math.max(least, Math.min(most, run(start, 1, both))) + 1)) * smoothstep(0, 1, left / (Math.max(least, Math.min(most, run(end, -1, both))) + 1));
    });
    return { load, roll };
  };
  const tables = { L: table('L', 'R'), R: table('R', 'L') };
  return (t, s) => { const f = ((((t / motion.period) % 1) + 1) % 1) * n, k = Math.floor(f), u = f - k, T = tables[s].load; return { load: T[k % n] * (1 - u) + T[(k + 1) % n] * u, roll: tables[s].roll?.[Math.round(f) % n] ?? null }; };
}

/** Low pass of a round of N frames with D numbers each. -> the smooth values and their second derivative */
function smoothRound(X, N, D, period, cutoff) {
  const K = Math.floor(N / 2) - 1, x = new Float64Array(N * D), a = new Float64Array(N * D), cos = Float64Array.from({ length: N }, (_, i) => Math.cos((TAU * i) / N)), sin = Float64Array.from({ length: N }, (_, i) => Math.sin((TAU * i) / N));
  // a second-order Butterworth filter run forwards and backwards; what is left of the high waves is not worth adding up
  const waves = []; for (let k = 1; k <= K; k++) { const gain = 1 / (1 + (k / period / cutoff) ** 4); if (gain > 0.002) waves.push([k, gain, -(((TAU * k) / period) ** 2)]); }
  for (let d = 0; d < D; d++) {
    let mean = 0; for (let i = 0; i < N; i++) mean += X[i * D + d] / N;
    for (let i = 0; i < N; i++) x[i * D + d] = mean;
    for (const [k, gain, w2] of waves) {
      let p = 0, q = 0; for (let i = 0; i < N; i++) { const c = (i * k) % N, v = X[i * D + d]; p += v * cos[c]; q += v * sin[c]; }
      p *= (2 * gain) / N; q *= (2 * gain) / N;
      for (let i = 0; i < N; i++) { const c = (i * k) % N, v = p * cos[c] + q * sin[c]; x[i * D + d] += v; a[i * D + d] += w2 * v; }
    }
  }
  return { x, a };
}

/**
 * Forces at `spots` that add up to the push `F` and the moment `M` about the origin: least sum of squares, each spot counted by how much it
 * may carry, and only pushing. Legs push along themselves: with both feet down, what points past the balance point (`high` above the
 * origin) counts `legs` times more. Everything in units of the body's weight.
 */
function shareGround(spots, F, M, high, give, legs) {
  const want = [...F, ...M], left = spots.map((s, k) => k), A = spots.map(({ p: [x, y, z] }) => [[1, 0, 0, 0, z, -y], [0, 1, 0, -z, 0, x], [0, 0, 1, y, -x, 0]]);
  // a force f costs f'Cf / may^2 with C = 1 + ALONG (1 - dd'), d from the spot to the balance point; this is its inverse
  const R = spots.map(({ p, may }) => { const d = [-p[0], high - p[1], -p[2]], l = Math.hypot(...d), k = may ** 2, e = k / (1 + legs); return d.map((a, i) => d.map((b, j) => (i === j ? e : 0) + ((k - e) * a * b) / (l * l))); });
  for (;;) {
    const H = want.map((w, r) => want.map((_, c) => (r === c ? (r === 3 ? give : 1e-7) : 0)).concat(w)); // a trace of give everywhere, for when the weight is not over the feet
    for (const k of left) for (let r = 0; r < 6; r++) for (let c = 0; c < 6; c++) for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) H[r][c] += A[k][i][r] * R[k][i][j] * A[k][j][c];
    for (let i = 0; i < 6; i++) { let p = i; for (let r = i + 1; r < 6; r++) if (Math.abs(H[r][i]) > Math.abs(H[p][i])) p = r; [H[i], H[p]] = [H[p], H[i]]; for (let r = 0; r < 6; r++) if (r !== i) { const g = H[r][i] / H[i][i]; for (let c = i; c < 7; c++) H[r][c] -= g * H[i][c]; } }
    const pull = H.map((h, i) => h[6] / h[i]), f = new Float64Array(spots.length * 3), missing = [...want]; let worst = -1, least = -1e-9;
    for (const k of left) {
      const g = A[k].map((row) => row.reduce((t, v, r) => t + v * pull[r], 0));
      for (let i = 0; i < 3; i++) { const v = R[k][i][0] * g[0] + R[k][i][1] * g[1] + R[k][i][2] * g[2]; f[k * 3 + i] = v; for (let r = 0; r < 6; r++) missing[r] -= A[k][i][r] * v; }
      if (f[k * 3 + 1] < least) { least = f[k * 3 + 1]; worst = k; }
    }
    if (worst < 0 || left.length === 1) return { f, missing };
    left.splice(left.indexOf(worst), 1); // a spot that would have to pull lets go
  }
}

const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

/**
 * `motion`: { period, pose(t) -> distance walked, stands(t, 'L' | 'R') } that repeats every `period` seconds; leaves the actor in its last
 * pose. It may also have `held`: weights in the hands, [{ side, kg, at }], and `palms`: where the hands bear on the floor all the time,
 * [{ side, at, may }], both `at` in the rest pose; `may` is how much of its share a spot takes. With hands on the floor nothing pushes along
 * the legs. `planted`: feet that are set down and stay, as in a lunge, press with all of the sole that touches, and brake the body less than in a
 * walk, where they roll from heel to toe. `quick`: the low pass a movement wants. `frames` per round, `cutoff` of the low pass in hertz, `mass` from weighBody if it is known already.
 */
export function jointLoads(actor, motion, { frames: N = Math.round(Math.min(144, Math.max(64, motion.period * 16))), cutoff = motion.quick ?? Math.min(6, Math.max(2, 3 / motion.period)), early = 0.03, mass = actor.character._gaitBody?.mass ?? weighBody(actor.character) } = {}) {
  const { character, root } = actor, { period } = motion, bones = character.bones.slice(0, NAMES.length), inverse = character.skeleton.boneInverses, unit = root.scale.x * (actor.scaleFactor ?? 1);
  const { held = [], palms = [] } = motion, points = [...mass.parts.flatMap((part) => part.points.map((p) => ({ bone: part.bone, kg: p[3], at: p }))), ...held.map((h) => ({ bone: id(`${h.side}_Hand`), kg: h.kg, at: h.at }))];
  const soles = solePoints(character), spots = [...['L', 'R'].flatMap((s) => soles[s].map((p) => ({ ...p, side: s }))), ...palms.map((p) => ({ side: p.side, at: p.at, hand: p.may, bone: id(`${p.side}_Hand`) }))], legs = palms.length ? 0 : motion.planted ? ALONG / 6 : ALONG;
  const D = points.length * 3, X = new Float64Array(N * D), here = new THREE.Matrix4(), M = new THREE.Matrix4(), v = new THREE.Vector3(), one = new THREE.Vector3(1, 1, 1), kg = mass.weight, load = footLoad(motion, early);
  const at = Object.fromEntries(NAMES.map((n) => [n, []])), turn = Object.fromEntries(NAMES.map((n) => [n, []])), press = [], start = motion.pose(0) || 0, travel = (motion.pose(period) || 0) - start, went = [];

  for (let i = 0; i < N; i++) {
    const t = (i / N) * period; went.push((motion.pose(t) || 0) - start); root.updateMatrixWorld(true);
    here.compose(root.position, root.quaternion, one).invert();
    const E = bones.map((b, k) => new THREE.Matrix4().multiplyMatrices(here, M.multiplyMatrices(b.matrixWorld, inverse[k])));
    points.forEach((p, k) => { v.set(p.at[0], p.at[1], p.at[2]).applyMatrix4(E[p.bone]).divideScalar(unit); X[i * D + k * 3] = v.x; X[i * D + k * 3 + 1] = v.y; X[i * D + k * 3 + 2] = v.z + went[i] - (travel * i) / N; });
    NAMES.forEach((n, k) => { v.setFromMatrixPosition(M.multiplyMatrices(here, bones[k].matrixWorld)).divideScalar(unit); at[n].push([v.x, v.y, v.z + went[i]]); const q = new THREE.Quaternion(); E[k].decompose(v, q, new THREE.Vector3()); turn[n].push(q); });
    const foot = { L: load(t, 'L'), R: load(t, 'R') };
    press.push(spots.map((p, k) => { v.set(p.at[0], p.at[1], p.at[2]).applyMatrix4(E[p.bone]).divideScalar(unit); const place = [v.x, v.y, v.z + went[i]], down = smoothstep(0.03, 0.006, v.y); if (p.hand) return { side: p.side, bone: p.bone, hand: true, p: place, may: p.hand * down, rolls: false }; return { side: p.side, bone: p.bone, p: place, may: foot[p.side].load * down * (foot[p.side].roll === null ? 1 : motion.planted ? PLANTED[(k % 6) >> 1] : ROLL[(k % 6) >> 1](foot[p.side].roll)), rolls: foot[p.side].roll !== null }; }));
  }

  const { x, a } = smoothRound(X, N, D, period, cutoff), moments = Object.fromEntries(JOINTS.map((j) => [j, []])), ground = { L: [], R: [] }, hands = { L: [], R: [] }, centre = { L: [], R: [] }, balance = [], all = points.reduce((t, p) => t + p.kg, 0), BW = all * GRAVITY; let offF = 0, offM = 0;
  const beyond = Object.fromEntries(JOINTS.map((j) => { const set = new Set(BEYOND[j].map(id)); return [j, points.map((p, k) => (set.has(p.bone) ? k : -1)).filter((k) => k >= 0)]; })), carries = Object.fromEntries(JOINTS.map((j) => [j, new Set(BEYOND[j].map(id))]));
  for (let i = 0; i < N; i++) {
    const P = points.map((_, k) => [x[i * D + k * 3], x[i * D + k * 3 + 1], x[i * D + k * 3 + 2] + (travel * i) / N]), F = points.map((p, k) => [p.kg * a[i * D + k * 3], p.kg * (a[i * D + k * 3 + 1] + GRAVITY), p.kg * a[i * D + k * 3 + 2]]);
    const c = [0, 0, 0]; points.forEach((p, k) => { for (let r = 0; r < 3; r++) c[r] += (p.kg / all) * P[k][r]; }); balance.push(c);
    const O = [c[0], 0, c[2]], sum = [0, 0, 0], m = [0, 0, 0]; F.forEach((f, k) => { const g = cross([P[k][0] - O[0], P[k][1], P[k][2] - O[2]], f); for (let r = 0; r < 3; r++) { sum[r] += f[r] / BW; m[r] += g[r] / BW; } });
    const used = press[i].filter((s) => s.may > 0.004).map((s) => ({ ...s, p: [s.p[0] - O[0], s.p[1], s.p[2] - O[2]], world: s.p })), { f, missing } = shareGround(used, sum, m, c[1], used.some((s) => s.rolls) ? GIVE : 1e-7, legs);
    offF += (missing[0] ** 2 + missing[1] ** 2 + missing[2] ** 2) / N; offM += (missing[3] ** 2 + missing[4] ** 2 + missing[5] ** 2) / N;
    const push = used.map((s, k) => ({ side: s.side, bone: s.bone, hand: s.hand, p: s.world, f: [f[k * 3] * BW, f[k * 3 + 1] * BW, f[k * 3 + 2] * BW] }));
    for (const s of ['L', 'R']) { const g = [0, 0, 0], at_ = [0, 0, 0]; const palm = [0, 0, 0]; for (const q of push) if (q.side === s) for (let r = 0; r < 3; r++) { if (q.hand) { palm[r] += q.f[r]; continue; } g[r] += q.f[r]; at_[r] += q.f[1] * q.p[r]; } ground[s].push(g); hands[s].push(palm); centre[s].push(g[1] > 0.02 * BW ? at_.map((w) => w / g[1]) : null); }
    for (const j of JOINTS) {
      const J = at[j][i], out = [0, 0, 0], add = (p, q, k) => { const g = cross([p[0] - J[0], p[1] - J[1], p[2] - J[2]], q); for (let r = 0; r < 3; r++) out[r] += k * g[r]; };
      for (const k of beyond[j]) add(P[k], F[k], 1);
      for (const q of push) if (carries[j].has(q.bone)) add(q.p, q.f, -1);
      moments[j].push(out);
    }
  }
  return { frames: N, period, kg, moments, ground, hands, centre, balance, at, turn, soles: press, missing: { force: Math.sqrt(offF), moment: Math.sqrt(offM) }, load };
}
