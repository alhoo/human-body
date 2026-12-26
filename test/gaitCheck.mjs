// Measures a walk, run or turn on the finished skin/shoe mesh itself (standalone, no legacy actor deps):
//   node test/gaitCheck.mjs [walk|run|turn]
//   slip:   how far any point of a sole travels on the world floor while touching (<= 1.5 mm), worst point of each stance
//   floor:  height of the lowest skin/sole vertex of a standing foot over y = 0
//   angles: share of the stride that 13 joint angles spend within 2 sigma of recorded walkers/runners (gaitAngles.js)
import fs from 'node:fs';
import * as THREE from 'three';
import { BONE } from '../src/vendor/bases.js';
import { ANGLES, gaitBand, hanging, readAngles } from '../src/gaitAngles.js';
import { createHuman } from '../src/character.js';

export const gaitModel = JSON.parse(fs.readFileSync(new URL('../model/gait.json', import.meta.url), 'utf8'));
export const BARE = { top: { type: 'tee' }, bottom: { type: 'none' }, shoes: { type: 'none' } };
export const CAST = [
  ['woman of 34', { kind: 'woman', seed: 3, age: 34, bmi: 24 }],
  ['man of 34', { kind: 'man', seed: 4, age: 34, bmi: 25 }],
  ['heavy woman', { kind: 'woman', seed: 8, age: 45, bmi: 38 }],
  ['man of 80', { kind: 'man', seed: 6, age: 80, bmi: 23 }],
  ['small woman', { kind: 'woman', seed: 12, age: 60, bmi: 21, height: 1.5 }],
  ['tall man', { kind: 'man', seed: 14, age: 25, bmi: 22, height: 1.97 }],
];

export function person(people, who, outfit = BARE) {
  const a = createHuman(people, { ...who, outfit });
  a.root.scale.setScalar(1 / a.scaleFactor);
  return a;
}

/** Points of both soles on a 5 x 5 mm grid posed with the skeleton. */
export function soles(actor) {
  const mesh = actor.character.garments?.find((m) => m.name === 'shoes') ?? actor.character.meshes.body;
  const P = mesh.geometry.getAttribute('position');
  const v = new THREE.Vector3();
  const ids = { L: new Map(), R: new Map() };
  let floor = Infinity;
  for (let i = 0; i < P.count; i++) floor = Math.min(floor, P.getY(i));
  for (let i = 0; i < P.count; i++) {
    if (P.getY(i) > floor + 0.03) continue;
    const m = ids[P.getX(i) > 0 ? 'L' : 'R'];
    const key = `${Math.round(P.getX(i) * 200)},${Math.round(P.getZ(i) * 200)}`;
    const old = m.get(key);
    if (old === undefined || P.getY(i) < P.getY(old)) m.set(key, i);
  }
  const list = { L: [...ids.L.values()], R: [...ids.R.values()] };
  return () => {
    mesh.skeleton.update();
    return Object.fromEntries(['L', 'R'].map((s) => [s, list[s].map((i) => {
      const p = mesh.applyBoneTransform(i, v.fromBufferAttribute(P, i)).applyMatrix4(mesh.matrixWorld);
      return [p.x, p.y, p.z];
    })]));
  };
}

export function measure(actor, walk, speed, { strides = 1, rate = 120, model = gaitModel, points = soles(actor) } = {}) {
  const { character, root } = actor;
  const hang = hanging(character.host.joints);
  const J = (n) => new THREE.Vector3(...character.host.joints[BONE[`Bip01_${n}`]]);
  const leg = J('L_Thigh').distanceTo(J('L_Calf')) + J('L_Calf').distanceTo(J('L_Foot'));
  const n = Math.round(strides * walk.period * rate);
  const N = 64;
  const band = gaitBand(model, character.person, leg, speed, N, { run: Boolean(walk.isRun) });
  const inside = ANGLES.map(() => 0);
  const off = ANGLES.map(() => 0);
  const touch = { L: [], R: [] };
  const stances = [];
  const floors = [];
  const low = [];
  let seen = 0;
  let airFrames = 0;
  const run = { L: null, R: null };
  for (let i = 0; i <= n; i++) {
    const t = (i / n) * strides * walk.period;
    const z = walk.pose(t);
    const feet = points();
    const P = walk.path ? walk.path(t) : { x: 0, z, yaw: 0 };
    const cYaw = Math.cos(P.yaw), sYaw = Math.sin(P.yaw);
    let lowest = Infinity;
    for (const s of ['L', 'R']) {
      const ys = feet[s].map((p) => p[1]);
      const y = Math.min(...ys);
      lowest = Math.min(lowest, y);
      const phase = walk.phase ? walk.phase(t, s) : ((t / walk.period - walk.strikes[s]) % 1 + 1) % 1;
      const stands = walk.stands ? walk.stands(t, s) : y < 0.0015;
      if (stands) floors.push(y);
      if (y < 0.0015) run[s] ??= { worst: 0 };
      else if (run[s]) { stances.push(run[s]); run[s] = null; touch[s] = []; }
      if (run[s]) {
        feet[s].forEach((p, k) => {
          if (p[1] > 0.0015) { touch[s][k] = null; return; }
          const at = [P.x + p[0] * cYaw + p[2] * sYaw, P.z - p[0] * sYaw + p[2] * cYaw];
          const from = (touch[s][k] ??= at);
          run[s].worst = Math.max(run[s].worst, Math.hypot(at[0] - from[0], at[1] - from[1]));
        });
      }
      const a = readAngles(character, root, hang, s);
      const k = Math.min(N - 1, Math.floor(phase * N));
      a.forEach((x, j) => {
        const d = (x - band[j].mean[k]) / band[j].sd[k];
        if (Math.abs(d) <= 2) inside[j]++;
        off[j] += d;
      });
      seen++;
    }
    if (lowest > 0.004) airFrames++;
    low.push(lowest);
  }
  for (const s of ['L', 'R']) if (run[s]) stances.push(run[s]);
  return {
    slip: (stances.length ? Math.max(...stances.map((x) => x.worst)) : 0) * 1000,
    floor: (floors.length ? Math.max(...floors.map(Math.abs)) : 0) * 1000,
    lowest: [Math.min(...low) * 1000, Math.max(...low) * 1000],
    flight: airFrames / (n + 1),
    inside: inside.map((x) => x / seen),
    offset: off.map((x) => x / seen),
    all: inside.reduce((a, b) => a + b, 0) / seen / ANGLES.length,
    cadence: 120 / walk.period,
  };
}

export function balance(actor, gait, walk, { N = 64, points = soles(actor), harmonics = 11 } = {}) {
  const { character, root } = actor;
  const at = [], under = [];
  const _v = new THREE.Vector3();
  const TAU = 2 * Math.PI;
  const step = walk.speed * walk.period;
  const parts = gait.mass.parts.flatMap((p) => p.points.map((q) => ({
    bone: character.bones[p.bone],
    m: q[3],
    at: new THREE.Vector3(q[0], q[1], q[2]).sub(new THREE.Vector3(...character.host.joints[p.bone])),
  })));
  for (let i = 0; i < N; i++) {
    const t = (i / N) * walk.period;
    walk.pose(t);
    const feet = points();
    root.updateMatrixWorld(true);
    at.push(parts.map((p) => _v.copy(p.at).applyMatrix4(p.bone.matrixWorld).toArray()));
    const grounded = walk.isRun && !walk.stands(t, 'L') && !walk.stands(t, 'R')
      ? []
      : hull([...feet.L, ...feet.R].filter((p) => p[1] < 0.008).map((p) => [p[0], p[2]]));
    under.push(grounded);
  }
  const M = parts.reduce((s, p) => s + p.m, 0);
  const sum = Array.from({ length: N }, () => [0, 0, 0]);
  const W = TAU / walk.period;
  const cosTable = Array.from({ length: harmonics + 1 }, (_, k) => Float64Array.from({ length: N }, (_, i) => Math.cos((TAU * k * i) / N)));
  const sinTable = Array.from({ length: harmonics + 1 }, (_, k) => Float64Array.from({ length: N }, (_, i) => Math.sin((TAU * k * i) / N)));
  const acc0 = new Float64Array(N), acc1 = new Float64Array(N), acc2 = new Float64Array(N);
  const accs = [acc0, acc1, acc2];
  parts.forEach((p, j) => {
    for (let c = 0; c < 3; c++) {
      const a = accs[c];
      a.fill(0);
      for (let k = 1; k <= harmonics; k++) {
        const ck = cosTable[k], sk = sinTable[k];
        let A = 0, B = 0;
        for (let i = 0; i < N; i++) {
          const val = at[i][j][c];
          A += val * ck[i];
          B += val * sk[i];
        }
        const scale = -(2 / N) * (k * W) ** 2;
        const sA = scale * A, sB = scale * B;
        for (let i = 0; i < N; i++) {
          a[i] += sA * ck[i] + sB * sk[i];
        }
      }
    }
    for (let i = 0; i < N; i++) {
      const [x, y, z] = at[i][j];
      const up = p.m * (acc1[i] + 9.81);
      sum[i][0] += up;
      sum[i][1] += up * x - p.m * y * acc0[i];
      sum[i][2] += up * z - p.m * y * acc2[i];
    }
  });
  const lift = sum.map((s) => s[0] / M / 9.81);
  const stanceIdx = walk.isRun
    ? under.map((h, i) => (h.length > 2 && lift[i] > 0.35 ? i : -1)).filter((i) => i >= 0)
    : under.map((_, i) => i);
  const out = stanceIdx.map((i) => outsideOf(under[i], [sum[i][1] / sum[i][0], sum[i][2] / sum[i][0]]) * 1000);
  const flightLift = walk.isRun ? lift.filter((_, i) => under[i].length === 0) : [];
  return {
    force: [Math.min(...lift), Math.max(...lift)],
    flightForce: flightLift.length ? [Math.min(...flightLift), Math.max(...flightLift)] : [0, 0],
    outside: out.length ? Math.max(...out) : 0,
    within: out.length ? out.filter((d) => d <= 0).length / out.length : 1,
    step,
  };
}

const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
function hull(p) {
  p.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const half = (list) => {
    const h = [];
    for (const q of list) {
      while (h.length > 1 && cross(h[h.length - 2], h[h.length - 1], q) <= 0) h.pop();
      h.push(q);
    }
    h.pop();
    return h;
  };
  return [...half(p), ...half([...p].reverse())];
}
function outsideOf(h, q) {
  let inside = h.length > 2, best = Infinity;
  h.forEach((a, i) => {
    const b = h[(i + 1) % h.length];
    const dx = b[0] - a[0], dz = b[1] - a[1];
    const u = Math.min(1, Math.max(0, ((q[0] - a[0]) * dx + (q[1] - a[1]) * dz) / (dx * dx + dz * dz || 1)));
    if (cross(a, b, q) < 0) inside = false;
    best = Math.min(best, Math.hypot(q[0] - a[0] - u * dx, q[1] - a[1] - u * dz));
  });
  return inside ? 0 : best;
}

export const line = (name, speed, r) => `${name.padEnd(13)} ${speed.toFixed(1)} m/s ${r.cadence.toFixed(0).padStart(4)} steps/min | slip ${r.slip.toFixed(1).padStart(5)} mm | floor ${r.floor.toFixed(1).padStart(4)} mm, lowest ${r.lowest.map((x) => x.toFixed(1)).join(' to ')} | angles in band ${(100 * r.all).toFixed(0)} %`;

if (import.meta.url === `file://${process.argv[1]}`) {
  const { people } = await import('./node.mjs');
  const { createGait } = await import('../src/gait.js');
  const arg = process.argv[2] ?? 'walk';
  const speeds = arg === 'run' ? [2.2, 3.2, 4.2] : [0.8, 1.2, 1.6];
  const sums = ANGLES.map(() => 0), offs = ANGLES.map(() => 0);
  let runs = 0;
  for (const [name, who] of CAST) {
    const actor = person(people, who);
    const g = createGait(gaitModel, actor, { variation: 0 });
    for (const speed of speeds) {
      const w = arg === 'run' ? g.run(speed) : arg === 'turn' ? g.walk(speed, { turn: 0.55 }) : g.at(speed);
      const r = measure(actor, w, speed);
      console.log(line(name, speed, r));
      r.inside.forEach((x, i) => { sums[i] += x; offs[i] += r.offset[i]; });
      runs++;
    }
  }
  console.log(ANGLES.map((a, i) => `${a} ${((100 * sums[i]) / runs).toFixed(0)} % (${(offs[i] / runs).toFixed(1)} sd)`).join(', '));
}
