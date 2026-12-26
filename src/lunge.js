// Walking lunges, for any body: a long step, down until the back knee is just over the floor, up and on into the next step.
//
//   const lunge = createLunge(actor);  lunge.pose(t);   // -> metres walked, as a walk of createGait does
//
// Nobody stands still in a lunge that goes on into the next one, so the balance is that of a walk: where the feet press on the floor is
// given, and the body moves over it as its weight and speed demand (the cart-table model of Kajita et al. 2003). The path
// of the hips is solved for a point mass first and then corrected by what the whole body does.

import * as THREE from 'three';
import { DEG, SIDES, X, Y, Z, createPoser, ease } from './poser.js';
import { clamp, smoothstep } from './vendor/geometry.js';

const N = 120, G = 9.81, OUT = 4 * DEG;
// of the time between two landings: at the bottom from LOW to UP, the back foot leaves the floor at OFF and lands again at 1
const LOW = 0.36, UP = 0.44, OFF = 0.72;
const wrap = (x, n = 1) => ((x % n) + n) % n;

/** `length`: of a step, in lengths of the leg. `knee`: how high the back knee's joint stays above the floor, metres; the skin is about 5 cm lower. `seconds`: from one landing to the next. */
export function createLunge(actor, { length = 0.8, knee = 0.1, seconds = 2.6, mass } = {}) {
  const body = createPoser(actor, { mass }), { V, at, q, offset } = body, [upper, lower] = body.legs[0], leg = upper + lower, step = length * leg * 0.98, period = 2 * seconds, dt = period / N, half = body.hipHalf * 0.95;
  const toe = SIDES[0].toe, ball = offset[toe], heelAt = body.heel + 0.02 - V(SIDES[0].foot).z, mid = 0.9 * ball.z; // from the ankle, along the foot
  const hipAt = new THREE.Vector3(), ankle = new THREE.Vector3(), foot = new THREE.Quaternion(), toes = new THREE.Quaternion(), yaw = new THREE.Quaternion(), ahead = new THREE.Vector3(), out = new THREE.Quaternion(), _q = new THREE.Quaternion(), v = new THREE.Vector3();
  let heelUp = () => 0; const TILTS = [-14, 0, 15, 30, 45, 60, 72]; // how much lower the skin of a tilted foot reaches than its bones say

  /** Time since the foot of side k landed, in steps; it is down from 0 to 1 + OFF and in the air until 2. */
  const since = (t, k) => wrap(t / seconds - k, 2);
  /** How far the heel is up, in radians; below 0 the toes are. */
  const tilt = (u) => {
    if (u < 0.1) return -14 * DEG * (1 - ease(u / 0.1)); if (u < 0.88) return 0;
    if (u < 1 + LOW) return 60 * DEG * smoothstep(0.88, 1 + LOW, u); if (u < 1 + OFF) return (60 + 6 * smoothstep(1 + UP, 1 + OFF, u)) * DEG;
    const w = (u - 1 - OFF) / (1 - OFF); return (66 - 80 * smoothstep(0, 0.85, w)) * DEG;
  };
  /** Ankle, foot and toes of side k at time t, with z counted from where the left foot lands at t = 0. */
  function footAt(t, k) {
    const { m } = SIDES[k], u = since(t, k), a = tilt(u), landed = Math.round((t / seconds - k - u) / 2) * 2 + k, down = u < 1 + OFF;
    yaw.setFromAxisAngle(Y, m * OUT); foot.copy(yaw).multiply(_q.setFromAxisAngle(X, a)); toes.copy(a > 0 && down ? yaw : foot);
    const planted = (z, a) => { // about the ball when the heel is up, about the heel when the toes are
      const pivot = a > 0 ? ball : v.set(0, -body.ankle, heelAt), p = new THREE.Vector3(pivot.x, pivot.y, pivot.z), turned = p.clone().applyQuaternion(_q.setFromAxisAngle(X, a)); p.sub(turned).applyQuaternion(yaw); return p.add(v.set(m * half, body.ankle + heelUp(a, k), z));
    };
    if (down) ankle.copy(planted(landed * step, a));
    else { const w = (u - 1 - OFF) / (1 - OFF), from = planted(landed * step, tilt(1 + OFF - 1e-6)), to = planted((landed + 2) * step, tilt(0)), e = ease(1 - (1 - w) ** 1.3); ankle.lerpVectors(from, to, e); ankle.y = from.y + (to.y - from.y) * e + 0.12 * Math.sin(Math.PI * clamp(w, 0, 1) ** 0.75) ** 2 * (leg / 0.8); toes.copy(yaw).multiply(_q.setFromAxisAngle(X, Math.min(a, 0) + Math.max(a, 0) * smoothstep(0, 0.35, w))); }
    return u;
  }
  // How much of the weight the front foot takes. The body falls onto it and is caught, which moves it forward and stops it halfway; the back
  // foot then pushes it on over the front one.
  const TAKES = [[0, 0], [0.12, 0.8], [0.36, 0.6], [0.48, 0.52], [OFF - 0.01, 1], [1, 1]], shareAt = (u) => { const i = Math.max(1, TAKES.findIndex(([x]) => u <= x)), [a, x] = TAKES[i - 1], [b, y] = TAKES[i]; return x + (y - x) * smoothstep(a, b, u); };
  /** How far from the middle of the body a foot's own middle is, `z` metres ahead of the ankle: the front of the foot points and lies outwards. */
  const middle = (z) => half + (z / ball.z) * (Math.abs(ball.x) * 0.8 + ball.z * Math.sin(OUT));
  /** Where the feet should press on the floor: [aside, along]. */
  function pressAt(t) {
    const k = wrap(Math.floor(t / seconds), 2), u = wrap(t / seconds), n = Math.floor(t / seconds), { m } = SIDES[k], back = (n - 1) * step + ball.z * 0.92, front = n * step, share = shareAt(u);
    const on = mid + (ball.z * 0.92 - mid) * smoothstep(OFF, 1, u); return [m * (middle(on) * share - middle(ball.z) * (1 - share)), back + (front + on - back) * share];
  }

  const path = { x: new Float64Array(N), y: new Float64Array(N), z: new Float64Array(N) }, travel = 2 * step, times = Array.from({ length: N }, (_, i) => i * dt), lean = (u) => (5 + 13 * smoothstep(0, LOW, u) * (1 - smoothstep(OFF - 0.08, 0.95, u))) * DEG; // a little further forward while the front leg lifts, which spares its knee
  let short = 0;
  /** All bones at a time, with the middle of the hips where it is given. */
  function set(t, x, y, z) {
    const u = wrap(t / seconds), a = lean(u), swing = Math.cos((Math.PI * (t / seconds - 0.4))); // 1 when the left foot is in front at the bottom
    body.trunk([['Pelvis', a], ['Spine', a], ['Spine1', a * 0.9], ['Spine2', a * 0.8], ['Neck', a * 0.6], ['Head', a * 0.4]], hipAt.set(x, y, z)); short = 0;
    SIDES.forEach(({ m }, k) => {
      const down = footAt(t, k) < 1 + OFF, miss = body.leg(k, ankle, foot, toes, ahead.set(m * Math.sin(OUT), 0, Math.cos(OUT))); if (down) short = Math.max(short, miss);
      body.shoulder(k, 0); out.setFromAxisAngle(X, (m * swing * 13 - 5) * DEG).multiply(_q.setFromAxisAngle(Z, m * 9 * DEG)); body.freeArm(k, out, (20 - m * swing * 8) * DEG, 0);
    });
  }

  // the hips go up and down between nearly straight legs and the depth at which the back knee is where it should be
  const low = (() => { const t = 0.4 * seconds, p = pressAt(t); let lo = 0.3 * leg, hi = leg; for (let i = 0; i < 24; i++) { const y = (lo + hi) / 2; set(t, 0, y, p[1]); if (at[SIDES[1].calf].y > knee) hi = y; else lo = y; } return (lo + hi) / 2; })();
  const high = body.ankle + leg * 0.985, top = 0.78, wave = (u) => { const w = wrap(u - (top - 1)); const a = LOW - (top - 1), b = UP - (top - 1); return w < a ? ease(w / a) : w < b ? 1 : 1 - ease((w - b) / (1 - b)); };
  const plan = times.map((t) => high + (low - high) * wave(t / seconds));
  const blur = (f, width) => { const r = Math.ceil(3 * width), g = Array.from({ length: 2 * r + 1 }, (_, i) => Math.exp(-0.5 * ((i - r) / width) ** 2)), sum = g.reduce((a, b) => a + b, 0); return f.map((_, i) => g.reduce((t, w, j) => t + w * f[wrap(i + j - r, N)], 0) / sum); };
  /** Highest the hips can be for both legs to reach their feet with the knees a little bent; a leg pulled straight would snap. */
  const roof = (t, x, z) => { let y = Infinity; SIDES.forEach(({ m }, k) => { footAt(t, k); const dx = x + m * body.hipHalf - ankle.x, dz = z - ankle.z; y = Math.min(y, ankle.y + Math.sqrt(Math.max(0, (leg * 0.975) ** 2 - dx * dx - dz * dz))); }); return y; };

  // (z - p) (g + y'') = height z'': where the hips are, how high, and where the feet press. A ring of equations, one for every moment of the round
  function solver(height, rise) {
    const A = Array.from({ length: N }, (_, i) => { const r = new Float64Array(2 * N), k = height[i] / (G + rise[i]) / (dt * dt); r[i] = 1 + 2 * k; r[wrap(i - 1, N)] = -k; r[wrap(i + 1, N)] = -k; r[N + i] = 1; return r; });
    for (let i = 0; i < N; i++) { const d = A[i][i]; for (let c = i; c < 2 * N; c++) A[i][c] /= d; for (let r = 0; r < N; r++) { const g = A[r][i]; if (r !== i && g) for (let c = i; c < 2 * N; c++) A[r][c] -= g * A[i][c]; } }
    return (p) => p.map((_, i) => { let s = 0; for (let j = 0; j < N; j++) s += A[i][N + j] * p[j]; return s; });
  }
  const second = (f) => f.map((_, i) => (f[wrap(i + 1, N)] - 2 * f[i] + f[wrap(i - 1, N)]) / (dt * dt)), want = times.map(pressAt), drift = travel / N;
  let tall = blur(plan, 2), aside = want.map((p) => p[0]), along = want.map((p, i) => p[1] - drift * i);
  function press() { // where the whole body presses on the floor when the hips follow the path
    const P = body.points, all = new Float64Array(N * P.length * 3), got = [];
    for (let i = 0; i < N; i++) { set(times[i], aside[i], tall[i], along[i] + drift * i); P.forEach((p, k) => { v.copy(p.at).applyQuaternion(q[p.bone]).add(at[p.bone]); const o = (i * P.length + k) * 3; all[o] = v.x; all[o + 1] = v.y; all[o + 2] = v.z - drift * i; }); }
    for (let i = 0; i < N; i++) { const a = wrap(i - 1, N) * P.length * 3, b = i * P.length * 3, c = wrap(i + 1, N) * P.length * 3; let f = 0, x = 0, z = 0; P.forEach((p, k) => { const o = k * 3, acc = (r) => (all[a + o + r] - 2 * all[b + o + r] + all[c + o + r]) / (dt * dt), up = p.share * (G + acc(1)); f += up; x += up * all[b + o] - p.share * all[b + o + 1] * acc(0); z += up * all[b + o + 2] - p.share * all[b + o + 1] * acc(2); }); got.push([x / f, z / f]); }
    return got;
  }
  for (let round = 0; round < 7; round++) {
    const solve = solver(tall.map((y) => y + 0.12 * leg), second(tall)), got = press();
    const dx = solve(want.map((p, i) => p[0] - got[i][0])), dz = solve(want.map((p, i) => p[1] - drift * i - got[i][1])); aside = aside.map((x, i) => x + dx[i]); along = along.map((z, i) => z + dz[i]);
    if (round < 5) { const over = plan.map((y, i) => Math.max(0, y - roof(times[i], aside[i], along[i] + drift * i))); const wide = over.map((_, i) => Math.max(...[-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6].map((d) => over[wrap(i + d, N)]))), b = blur(wide, 3); tall = blur(plan, 2).map((y, i) => y - b[i]); }
  }
  // the skin of a foot that stands on its ball is a little lower than its bones say
  const lows = SIDES.map(({ s, m }, k) => { const skin = body.skinOf((n) => new RegExp(`_${s}_(Toe0|Foot)$`).test(n)); return TILTS.map((a) => {
    set(0, 0, high, 0); yaw.identity(); foot.setFromAxisAngle(X, a * DEG); const pivot = a > 0 ? new THREE.Vector3(m * Math.abs(ball.x), ball.y, ball.z) : new THREE.Vector3(0, -body.ankle, heelAt);
    body.leg(k, ankle.set(m * half, body.ankle, 0).add(pivot).sub(pivot.applyQuaternion(foot)), foot, a > 0 ? yaw : foot, ahead.set(0, 0, 1)); body.show(0, 0, REST); return -body.skinAt(skin).reduce((l, p) => Math.min(l, p[1]), Infinity);
  }); });
  heelUp = (a, k) => { const d = a / DEG, i = clamp(TILTS.findIndex((x) => d <= x), 1, TILTS.length - 1), u = clamp((d - TILTS[i - 1]) / (TILTS[i] - TILTS[i - 1]), 0, 1); return lows[k][i - 1] + (lows[k][i] - lows[k][i - 1]) * u; };

  const read = (f, t) => { const x = wrap(t / period) * N, i = Math.floor(x) % N, u = x - Math.floor(x), g = (k) => f[wrap(i + k, N)]; return g(0) + 0.5 * u * (g(1) - g(-1) + u * (2 * g(-1) - 5 * g(0) + 4 * g(1) - g(2) + u * (3 * (g(0) - g(1)) + g(2) - g(-1)))); };
  let reach = 0; for (const t of times) { set(t, read(aside, t), read(tall, t), read(along, t) + (travel * t) / period); reach = Math.max(reach, short); }
  const bends = SIDES.map(({ thigh, calf, foot: f }) => { set(0.4 * seconds, read(aside, 0.4 * seconds), read(tall, 0.4 * seconds), read(along, 0.4 * seconds) + travel * 0.2); const a = at[calf].clone().sub(at[thigh]), b = at[f].clone().sub(at[calf]); return a.angleTo(b) / DEG; });

  const behind = along.reduce((a, z) => a + z, 0) / N; // the hips trail the foot that lands; the root goes with the hips

  return {
    mode: 'lunge', period, quick: 4, planted: true, step, speed: step / seconds, knees: bends, reach,
    stands: (t, s) => since(t, s === 'L' ? 0 : 1) < 1 + OFF, phase: (t) => wrap(t / period),
    pose(t) { const went = (travel * t) / period; set(t, read(aside, t), read(tall, t), read(along, t) + went); body.show(0, went + behind, REST); return went; },
  };
}
const REST = [0.12, 0.16, 0.2, 0.24, 0.28];
