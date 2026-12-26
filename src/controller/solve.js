// Finds the numbers of the skeleton that best meet a list of wishes, by damped least squares with exact derivatives. Feet on the floor,
// balance, limbs out of each other, stated angles: each is a few rows, and its weight says which gives way to which.

import { cross, dot, length, qconj, qlog, qmul, qrotate, sub } from './math.js';
import { hipFlexionLimit } from '../limits.js';
import { inside } from './measure.js';
import { abductionLimit, dof, DOFS, place, velocity } from './skeleton.js';

const SKIN_GAP = 0.001; // how much two parts may press into each other before anything is done about it
export const WEIGHT = { pin: 120, contact: 360, floor: 120, apart: 90, clear: 220, balance: 40, centre: 6, reach: 60, angle: 2.5, wish: 0.5, aim: 1.2, rest: 0.04 };

/** The part of the floor that the points stand on: their convex hull, drawn in by `margin`, as [x, z] corners. */
export function hull(points, margin = 0) {
  const sorted = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const turn = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const half = (list) => {
    const out = [];
    for (const p of list) { while (out.length > 1 && turn(out[out.length - 2], out[out.length - 1], p) <= 0) out.pop(); out.push(p); }
    out.pop();
    return out;
  };
  const ring = sorted.length < 3 ? sorted : [...half(sorted), ...half([...sorted].reverse())];
  if (!margin) return ring;
  const cx = ring.reduce((s, p) => s + p[0], 0) / ring.length, cz = ring.reduce((s, p) => s + p[1], 0) / ring.length;
  return ring.map(([x, z]) => { const d = Math.hypot(x - cx, z - cz), k = d > margin ? (d - margin) / d : 0; return [cx + (x - cx) * k, cz + (z - cz) * k]; });
}

/** The nearest point of a hull to [x, z], or [x, z] itself when inside. */
export function onto(ring, x, z) {
  if (!ring.length) return [x, z];
  let outside = ring.length < 3, best = null, far = Infinity;
  for (let i = 0; i < ring.length; i++) {
    const [ax, az] = ring[i], [bx, bz] = ring[(i + 1) % ring.length], ex = bx - ax, ez = bz - az;
    if (ex * (z - az) - ez * (x - ax) < 0) outside = true;
    const t = Math.max(0, Math.min(1, ((x - ax) * ex + (z - az) * ez) / (ex * ex + ez * ez || 1)));
    const d = Math.hypot(x - ax - ex * t, z - az - ez * t);
    if (d < far) { far = d; best = [ax + ex * t, az + ez * t]; }
  }
  return outside ? best : [x, z];
}

export function balancePoint(body, state) {
  let x = 0, y = 0, z = 0;
  for (const m of body.mass) { const p = place(state, m.p).at; x += p[0] * m.share; y += p[1] * m.share; z += p[2] * m.share; }
  return [x, y, z];
}

function cholesky(A, b, n) {
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = A[i * n + j];
      for (let k = 0; k < j; k++) sum -= A[i * n + k] * A[j * n + k];
      A[i * n + j] = i === j ? Math.sqrt(Math.max(sum, 1e-12)) : sum / A[j * n + j];
    }
  }
  for (let i = 0; i < n; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= A[i * n + k] * b[k]; b[i] = s / A[i * n + i]; }
  for (let i = n - 1; i >= 0; i--) { let s = b[i]; for (let k = i + 1; k < n; k++) s -= A[k * n + i] * b[k]; b[i] = s / A[i * n + i]; }
  return b;
}

export function createSolver(body) {
  const { skeleton } = body, n = DOFS;
  const A = new Float64Array(n * n), g = new Float64Array(n);
  const J = [new Float64Array(n), new Float64Array(n), new Float64Array(n)], used = new Uint8Array(n), list = new Int32Array(n);
  let count = 0, rates = null, cost = 0;
  let gain = 1; // the share of what is off that a row asks to be put right at once
  // between two solved positions the legs and the pelvis do the work: the trunk and arms keep to their way, or they would be flung
  // about to balance
  const stiff = new Float64Array(n).fill(1);
  for (const name of ['spineFlex', 'spineTwist', 'spineSide', 'nod', 'turn', 'tilt']) stiff[dof[name]] = 25;
  for (const s of ['l', 'r']) for (const [names, by] of [[['swingA', 'swingB', 'armTwist', 'elbow'], 7], [['shrug', 'reach', 'pronate', 'wrist', 'deviate'], 10]]) for (const name of names) stiff[dof[`${name}_${s}`]] = by;

  const touch = (d) => { if (!used[d]) { used[d] = 1; list[count++] = d; } };
  const put = (d, vx, vy, vz) => { touch(d); J[0][d] += vx; J[1][d] += vy; J[2][d] += vz; };
  /** Adds up to three rows with residuals r0..r2 and whatever `put` gathered. */
  function close(r0, r1 = 0, r2 = 0, rows = 3) {
    cost += r0 * r0 + r1 * r1 + r2 * r2;
    if (rates) {
      const r = [r0, r1, r2];
      for (let k = 0; k < rows; k++) {
        const row = J[k], v = r[k];
        for (let a = 0; a < count; a++) {
          const i = list[a], x = row[i];
          if (!x) continue;
          g[i] += x * v * gain;
          for (let c = 0; c < count; c++) { const j = list[c]; if (j <= i) A[i * n + j] += x * row[j]; }
        }
      }
    }
    for (let a = 0; a < count; a++) { const i = list[a]; used[i] = 0; J[0][i] = J[1][i] = J[2][i] = 0; }
    count = 0;
  }
  /** One row on a single number. */
  function single(d, r, w) {
    cost += r * r;
    if (!rates) return;
    g[d] += w * r;
    A[d * n + d] += w * w;
  }
  // each point is placed once a step, into memory that is kept (direct integer slot lookup instead of Map)
  const points = [];
  let fallbackId = 100000;
  let stamp = 0;
  const where = (state, p) => {
    const id = (p._id ??= fallbackId++);
    let v = points[id];
    if (!v) { points[id] = (v = place(state, p)); v.stamp = stamp; } else if (v.stamp !== stamp) { place(state, p, v); v.stamp = stamp; }
    return v;
  };

  function putVelScaled(p, placed, sx, sy, sz) {
    put(0, sx, 0, 0); put(1, 0, sy, 0); put(2, 0, 0, sz);
    const bones = p.mask, dofMasks = rates.masks, rLen = rates.length;
    if (p.n === 1) {
      const q = placed.part[0], q0 = q[0], q1 = q[1], q2 = q[2];
      for (let d = 3; d < rLen; d++) {
        if (dofMasks && !(dofMasks[d] & bones)) continue;
        const rl = rates[d];
        let vx = 0, vy = 0, vz = 0, moved = false;
        for (let e = 0; e < rl.length; e++) {
          const r = rl[e];
          if (!(r.mask & bones)) continue;
          const ra = r.at, rw = r.w, dx = q0 - ra[0], dy = q1 - ra[1], dz = q2 - ra[2];
          vx += rw[1] * dz - rw[2] * dy; vy += rw[2] * dx - rw[0] * dz; vz += rw[0] * dy - rw[1] * dx;
          moved = true;
        }
        if (moved) put(d, sx * vx, sy * vy, sz * vz);
      }
      return;
    }
    const pb = p.b, pw = p.w, nb = pb.length, part = placed.part;
    for (let d = 3; d < rLen; d++) {
      if (dofMasks && !(dofMasks[d] & bones)) continue;
      const rl = rates[d];
      let vx = 0, vy = 0, vz = 0, moved = false;
      for (let e = 0; e < rl.length; e++) {
        const r = rl[e];
        if (!(r.mask & bones)) continue;
        const ra = r.at, rw = r.w, ra0 = ra[0], ra1 = ra[1], ra2 = ra[2], rw0 = rw[0], rw1 = rw[1], rw2 = rw[2];
        for (let k = 0; k < nb; k++) {
          if (!(r.mask & (1 << pb[k]))) continue;
          const q = part[k], dx = q[0] - ra0, dy = q[1] - ra1, dz = q[2] - ra2, w = pw[k];
          vx += w * (rw1 * dz - rw2 * dy); vy += w * (rw2 * dx - rw0 * dz); vz += w * (rw0 * dy - rw1 * dx);
          moved = true;
        }
      }
      if (moved) put(d, sx * vx, sy * vy, sz * vz);
    }
  }

  function putVelY(p, placed, wy) {
    put(0, 0, 0, 0); put(1, wy, 0, 0); put(2, 0, 0, 0);
    const bones = p.mask, dofMasks = rates.masks, rLen = rates.length;
    if (p.n === 1) {
      const q = placed.part[0], q0 = q[0], q2 = q[2];
      for (let d = 3; d < rLen; d++) {
        if (dofMasks && !(dofMasks[d] & bones)) continue;
        const rl = rates[d];
        let vy = 0, moved = false;
        for (let e = 0; e < rl.length; e++) {
          const r = rl[e];
          if (!(r.mask & bones)) continue;
          const ra = r.at, rw = r.w;
          vy += rw[2] * (q0 - ra[0]) - rw[0] * (q2 - ra[2]);
          moved = true;
        }
        if (moved) put(d, wy * vy, 0, 0);
      }
      return;
    }
    const pb = p.b, pw = p.w, nb = pb.length, part = placed.part;
    for (let d = 3; d < rLen; d++) {
      if (dofMasks && !(dofMasks[d] & bones)) continue;
      const rl = rates[d];
      let vy = 0, moved = false;
      for (let e = 0; e < rl.length; e++) {
        const r = rl[e];
        if (!(r.mask & bones)) continue;
        const ra = r.at, rw = r.w, ra0 = ra[0], ra2 = ra[2], rw0 = rw[0], rw2 = rw[2];
        for (let k = 0; k < nb; k++) {
          if (!(r.mask & (1 << pb[k]))) continue;
          const q = part[k];
          vy += pw[k] * (rw2 * (q[0] - ra0) - rw0 * (q[2] - ra2));
          moved = true;
        }
      }
      if (moved) put(d, wy * vy, 0, 0);
    }
  }

  function putVelDot(p, placed, mult, n0, n1, n2) {
    put(0, mult * n0, 0, 0); put(1, mult * n1, 0, 0); put(2, mult * n2, 0, 0);
    const bones = p.mask, dofMasks = rates.masks, rLen = rates.length;
    if (p.n === 1) {
      const q = placed.part[0], q0 = q[0], q1 = q[1], q2 = q[2];
      for (let d = 3; d < rLen; d++) {
        if (dofMasks && !(dofMasks[d] & bones)) continue;
        const rl = rates[d];
        let vx = 0, vy = 0, vz = 0, moved = false;
        for (let e = 0; e < rl.length; e++) {
          const r = rl[e];
          if (!(r.mask & bones)) continue;
          const ra = r.at, rw = r.w, dx = q0 - ra[0], dy = q1 - ra[1], dz = q2 - ra[2];
          vx += rw[1] * dz - rw[2] * dy; vy += rw[2] * dx - rw[0] * dz; vz += rw[0] * dy - rw[1] * dx;
          moved = true;
        }
        if (moved) put(d, mult * (n0 * vx + n1 * vy + n2 * vz), 0, 0);
      }
      return;
    }
    const pb = p.b, pw = p.w, nb = pb.length, part = placed.part;
    for (let d = 3; d < rLen; d++) {
      if (dofMasks && !(dofMasks[d] & bones)) continue;
      const rl = rates[d];
      let vx = 0, vy = 0, vz = 0, moved = false;
      for (let e = 0; e < rl.length; e++) {
        const r = rl[e];
        if (!(r.mask & bones)) continue;
        const ra = r.at, rw = r.w, ra0 = ra[0], ra1 = ra[1], ra2 = ra[2], rw0 = rw[0], rw1 = rw[1], rw2 = rw[2];
        for (let k = 0; k < nb; k++) {
          if (!(r.mask & (1 << pb[k]))) continue;
          const q = part[k], dx = q[0] - ra0, dy = q[1] - ra1, dz = q[2] - ra2, w = pw[k];
          vx += w * (rw1 * dz - rw2 * dy); vy += w * (rw2 * dx - rw0 * dz); vz += w * (rw0 * dy - rw1 * dx);
          moved = true;
        }
      }
      if (moved) put(d, mult * (n0 * vx + n1 * vy + n2 * vz), 0, 0);
    }
  }

  const move = (p, placed, w, ax = 1, ay = 1, az = 1) => putVelScaled(p, placed, w * ax, w * ay, w * az);

  const TERMS = {
    // whichever of these points is lowest, on the floor: a part that rests on what it happens to
    rest(state, t) {
      let low = null, at = null;
      for (const p of t.points) { const q = where(state, p); if (!at || q.at[1] < at.at[1]) { low = p; at = q; } }
      const w = t.w ?? WEIGHT.pin;
      if (rates) putVelY(low, at, w);
      close(w * (at.at[1] - t.y), 0, 0, 1);
    },
    // a skin point at a place; `axes` leaves some directions free
    pin(state, t) {
      const at = where(state, t.p), w = t.w ?? WEIGHT.pin, [ax, ay, az] = t.axes ?? [1, 1, 1];
      if (rates) move(t.p, at, w, ax, ay, az);
      close(w * ax * (at.at[0] - t.to[0]), w * ay * (at.at[1] - t.to[1]), w * az * (at.at[2] - t.to[2]));
    },
    // two skin points of the body to each other
    join(state, t) {
      const a = where(state, t.a), b = where(state, t.b), w = t.w ?? WEIGHT.reach, o = t.offset ?? [0, 0, 0];
      if (rates) { move(t.a, a, w); move(t.b, b, -w); }
      close(w * (a.at[0] - b.at[0] - o[0]), w * (a.at[1] - b.at[1] - o[1]), w * (a.at[2] - b.at[2] - o[2]));
    },
    // an axis of a bone pointing a way, given in the world or as another bone sees it
    aim(state, t) {
      const u = qrotate(state.quat[t.bone], t.axis), v = t.in === undefined ? t.to : qrotate(state.quat[t.in], t.to), w = t.w ?? WEIGHT.aim;
      if (rates) {
        for (let d = 3; d < n; d++) {
          for (const r of rates[d]) {
            if (r.mask & (1 << t.bone)) { const s = cross(r.w, u); put(d, w * s[0], w * s[1], w * s[2]); }
            if (t.in !== undefined && r.mask & (1 << t.in)) { const s = cross(r.w, v); put(d, -w * s[0], -w * s[1], -w * s[2]); }
          }
        }
      }
      close(w * (u[0] - v[0]), w * (u[1] - v[1]), w * (u[2] - v[2]));
    },
    // one of the skeleton's numbers
    value(state, t) {
      const w = t.w ?? WEIGHT.angle;
      single(t.i, w * (state.x[t.i] - t.to), w);
    },
    // the balance point: over the floor it stands on, and near a chosen spot
    balance(state, t) {
      let cx = 0, cy = 0, cz = 0;
      const mass = body.mass;
      for (let m = 0; m < mass.length; m++) {
        const item = mass[m], p = where(state, item.p).at, sh = item.share;
        cx += p[0] * sh; cy += p[1] * sh; cz += p[2] * sh;
      }
      const applyBalanceRow = (w, tx, tz) => {
        const rx = w * (cx - tx), rz = w * (cz - tz);
        if (!rx && !rz) return;
        if (rates) {
          for (let m = 0; m < mass.length; m++) {
            const item = mass[m];
            move(item.p, where(state, item.p), w * item.share, 1, 0, 1);
          }
        }
        close(rx, 0, rz);
      };
      if (t.ring) {
        const [px, pz] = onto(t.ring, cx, cz);
        applyBalanceRow(t.w ?? WEIGHT.balance, px, pz);
      }
      if (t.at) {
        const wAt = (t.atW ?? WEIGHT.centre) / (t.give ? (1 + (Math.hypot(cx - t.at[0], cz - t.at[1]) / t.give) ** 2) ** 0.25 : 1);
        applyBalanceRow(wAt, t.at[0], t.at[1]);
      }
    },
  };

  const nParts = body.parts.length;
  const partCentres = new Float64Array(nParts * 3);
  const partBox = new Float64Array(nParts * 6);
  const touchBox = new Float64Array(nParts * 6);
  const touchStamp = new Int32Array(nParts);
  const hitBox = { depth: 0, normal: [0, 0, 0] };
  const framePts = Array.from({ length: 22 }, (_, f) => ({ n: 1, mask: 1 << f, b: [f], w: [1] }));
  const framePlaced = { part: [[0, 0, 0]] };

  function updatePartCentres(state) {
    const { rot, pos } = state, parts = body.parts;
    for (let k = 0; k < nParts; k++) {
      const part = parts[k], i = part.frame, i3 = i * 3, m = i * 9, o = part.middle, c3 = k * 3;
      const px = pos[i3], py = pos[i3 + 1], pz = pos[i3 + 2];
      const r0 = rot[m], r1 = rot[m + 1], r2 = rot[m + 2];
      const r3 = rot[m + 3], r4 = rot[m + 4], r5 = rot[m + 5];
      const r6 = rot[m + 6], r7 = rot[m + 7], r8 = rot[m + 8];
      const o0 = o[0], o1 = o[1], o2 = o[2];
      partCentres[c3] = px + r0 * o0 + r1 * o1 + r2 * o2;
      partCentres[c3 + 1] = py + r3 * o0 + r4 * o1 + r5 * o2;
      partCentres[c3 + 2] = pz + r6 * o0 + r7 * o1 + r8 * o2;

      const s = part.start, d = part.dir, sp = part.span, rad = Math.min(0.3, part.maxR ?? 0.3);
      const sx = px + r0 * s[0] + r1 * s[1] + r2 * s[2];
      const sy = py + r3 * s[0] + r4 * s[1] + r5 * s[2];
      const sz = pz + r6 * s[0] + r7 * s[1] + r8 * s[2];
      const ex = sx + sp * (r0 * d[0] + r1 * d[1] + r2 * d[2]);
      const ey = sy + sp * (r3 * d[0] + r4 * d[1] + r5 * d[2]);
      const ez = sz + sp * (r6 * d[0] + r7 * d[1] + r8 * d[2]);
      const b6 = k * 6;
      partBox[b6] = (sx < ex ? sx : ex) - rad;
      partBox[b6 + 1] = (sx > ex ? sx : ex) + rad;
      partBox[b6 + 2] = (sy < ey ? sy : ey) - rad;
      partBox[b6 + 3] = (sy > ey ? sy : ey) + rad;
      partBox[b6 + 4] = (sz < ez ? sz : ez) - rad;
      partBox[b6 + 5] = (sz > ez ? sz : ez) + rad;
    }
  }

  function ensureTouchBox(state, part) {
    const idx = part.idx;
    if (touchStamp[idx] === stamp) return;
    touchStamp[idx] = stamp;
    const touch = part.touch;
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity, z0 = Infinity, z1 = -Infinity;
    for (let t = 0; t < touch.length; t++) {
      const a = where(state, touch[t]).at, ax = a[0], ay = a[1], az = a[2];
      if (ax < x0) x0 = ax;
      if (ax > x1) x1 = ax;
      if (ay < y0) y0 = ay;
      if (ay > y1) y1 = ay;
      if (az < z0) z0 = az;
      if (az > z1) z1 = az;
    }
    const b6 = idx * 6;
    touchBox[b6] = x0; touchBox[b6 + 1] = x1;
    touchBox[b6 + 2] = y0; touchBox[b6 + 3] = y1;
    touchBox[b6 + 4] = z0; touchBox[b6 + 5] = z1;
  }

  function floorRows(state, floor) {
    const w = WEIGHT.floor, parts = body.parts, { rot, pos } = state;
    for (let k = 0; k < nParts; k++) {
      const part = parts[k];
      if (partCentres[k * 3 + 1] - part.radius > floor) continue;
      const under = part.under;
      for (let u = 0; u < under.length; u++) {
        const p = under[u];
        if (p._pinStamp === stamp) continue;
        if (p.n === 1) {
          const b = p.b0, m = b * 9;
          const py = pos[b * 3 + 1] + rot[m + 3] * p.ox0 + rot[m + 4] * p.oy0 + rot[m + 5] * p.oz0;
          if (floor - py <= 0) continue;
        }
        const at = where(state, p), depth = floor - at.at[1];
        if (depth <= 0) continue;
        if (rates) putVelY(p, at, w);
        close(w * -depth, 0, 0, 1);
      }
    }
  }

  function apartRows(state, w = WEIGHT.apart) {
    const pairs = body.pairs;
    for (let idx = 0; idx < pairs.length; idx++) {
      const pair = pairs[idx], a = pair.of, b = pair.in;
      const ca = a.idx * 3, cb = b.idx * 3;
      const dx = partCentres[ca] - partCentres[cb], dy = partCentres[ca + 1] - partCentres[cb + 1], dz = partCentres[ca + 2] - partCentres[cb + 2];
      if (dx * dx + dy * dy + dz * dz > pair.maxDist2) continue;
      ensureTouchBox(state, a);
      const a6 = a.idx * 6, b6 = b.idx * 6;
      const bMinX = partBox[b6], bMaxX = partBox[b6 + 1];
      if (touchBox[a6 + 1] < bMinX || touchBox[a6] > bMaxX) continue;
      const bMinY = partBox[b6 + 2], bMaxY = partBox[b6 + 3];
      if (touchBox[a6 + 3] < bMinY || touchBox[a6 + 2] > bMaxY) continue;
      const bMinZ = partBox[b6 + 4], bMaxZ = partBox[b6 + 5];
      if (touchBox[a6 + 5] < bMinZ || touchBox[a6 + 4] > bMaxZ) continue;
      const touch = pair.touch;
      for (let t = 0; t < touch.length; t++) {
        const p = touch[t];
        const at = points[p._id], q = at.at, qx = q[0], qy = q[1], qz = q[2];
        if (qx < bMinX || qx > bMaxX || qy < bMinY || qy > bMaxY || qz < bMinZ || qz > bMaxZ) continue;
        const hit = inside(state, b, q, hitBox);
        if (!hit || hit.depth <= SKIN_GAP) continue;
        const n_ = hit.normal, n0 = n_[0], n1 = n_[1], n2 = n_[2];
        if (rates) {
          putVelDot(p, at, -w, n0, n1, n2);
          framePlaced.part[0] = q;
          putVelDot(framePts[b.frame], framePlaced, w, n0, n1, n2);
        }
        close(w * (hit.depth - SKIN_GAP), 0, 0, 1);
      }
    }
  }

  /**
   * Ranges that depend on another joint: a straight knee lets the hip fold only so far, and only a folded hip opens far to the side.
   * The solver has to see both ways out of them.
   */
  function coupledRows(state) {
    const x = state.x, w = 25, DEG = Math.PI / 180;
    for (const s of ['l', 'r']) {
      const hip = dof[`hip_${s}`], knee = dof[`knee_${s}`], spread = dof[`spread_${s}`];
      for (const [held, by, range] of [[hip, knee, hipFlexionLimit], [spread, hip, abductionLimit]]) {
        const allowed = range(x[by] / DEG, skeleton.limits), over = x[held] - allowed * DEG;
        if (over <= 0) continue;
        put(held, w, 0, 0);
        put(by, -w * (range(x[by] / DEG + 1, skeleton.limits) - allowed), 0, 0);
        close(w * over, 0, 0, 1);
      }
    }
  }

  /** The cost of `state`, and with `derive` the normal equations in A and g. */
  function weigh(state, job, derive) {
    skeleton.forward(state);
    rates = derive ? skeleton.rates(state) : null;
    cost = 0;
    stamp++;
    if (derive) { A.fill(0); g.fill(0); }
    for (const t of job.terms) { TERMS[t.kind](state, t); if (t.kind === 'pin') t.p._pinStamp = stamp; }
    updatePartCentres(state);
    floorRows(state, job.floor);
    coupledRows(state);
    if (job.apart !== false) apartRows(state, job.apart);
    // stay near the reference, which also settles what nothing else asks about
    const ref = job.ref, w = job.rest ?? WEIGHT.rest;
    const turn = qlog(qmul(state.base, qconj(ref.base)));
    const hips = job.stiff ? 6 * w : w;
    for (let k = 0; k < 3; k++) { single(k, w * 0.3 * (state.x[k] - ref.x[k]), w * 0.3); single(3 + k, hips * turn[k], hips); }
    for (let d = 6; d < n; d++) { const by = job.stiff ? w * stiff[d] : w; single(d, by * (state.x[d] - ref.x[d]), by); }
    return cost;
  }

  // the normal equations of the last accepted position, kept so that a step that makes things worse can be taken back
  const keptA = new Float64Array(n * n), keptG = new Float64Array(n), keptX = new Float64Array(n), keptBase = [0, 0, 0, 1], workA = new Float64Array(n * n), workG = new Float64Array(n);

  /** Damped steps that are only kept if they help. -> the cost left. */
  function descend(state, job, iterations, damping, patience) {
    let now = weigh(state, job, true), stale = 0;
    for (let i = 0; i < iterations && damping < 1e7; i++) {
      keptA.set(A); keptG.set(g); keptX.set(state.x);
      for (let k = 0; k < 4; k++) keptBase[k] = state.base[k];
      workA.set(A); workG.set(g);
      for (let d = 0; d < n; d++) { workA[d * n + d] += damping * (1 + 0.002 * workA[d * n + d]); workG[d] = -workG[d]; }
      cholesky(workA, workG, n);
      // too long a step is shortened as a whole, so that it keeps its direction
      let most = 1;
      for (let d = 0; d < n; d++) most = Math.max(most, Math.abs(workG[d]) / (d < 3 ? 0.08 : 0.25));
      for (let d = 0; d < n; d++) state.x[d] += workG[d] / most;
      skeleton.limit(state);
      const next = weigh(state, job, true);
      if (next < now) {
        stale = now - next < 1e-4 * now + 1e-7 ? stale + 1 : 0;
        now = next;
        damping = Math.max(0.02, damping * 0.35);
        if (stale > patience) break;
      } else {
        state.x.set(keptX);
        state.base = [...keptBase];
        A.set(keptA); g.set(keptG);
        damping *= 6;
      }
    }
    skeleton.forward(state);
    return now;
  }

  /**
   * The change of every number that best answers the rows in A and g, with none of them outside `lo`..`hi`. One that would go too far
   * is held at its bound, and the others make up for it.
   */
  const fixed = new Uint8Array(n);
  function bounded(lo, hi, out) {
    fixed.fill(0);
    for (let round = 0; round < 8; round++) {
      for (let i = 0; i < n; i++) {
        if (fixed[i]) continue;
        let r = -g[i];
        for (let j = 0; j < n; j++) if (fixed[j]) r -= (j <= i ? A[i * n + j] : A[j * n + i]) * out[j];
        workG[i] = r;
      }
      for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) workA[i * n + j] = fixed[i] || fixed[j] ? +(i === j) : A[i * n + j];
      for (let i = 0; i < n; i++) if (fixed[i]) workG[i] = out[i];
      cholesky(workA, workG, n);
      let again = false;
      for (let i = 0; i < n; i++) {
        if (fixed[i]) continue;
        out[i] = Math.min(hi[i], Math.max(lo[i], workG[i]));
        if (Math.abs(out[i] - workG[i]) > 1e-7) { fixed[i] = 1; again = true; }
      }
      if (!again) break;
    }
    return out;
  }

  const change = new Float64Array(n);
  /**
   * One step from where `state` is. `toward` is how much each number would change if left alone, and `hold` how much that weighs; `lo`
   * and `hi` are how much it can change; `terms` say what has to be kept or reached, and `share` how much of what is off is put right in
   * this step. Moves `state`.
   */
  function advance(state, { terms, floor, toward, lo, hi, hold, share }) {
    skeleton.forward(state);
    rates = skeleton.rates(state);
    cost = 0;
    stamp++;
    A.fill(0); g.fill(0);
    gain = share;
    for (const t of terms) { TERMS[t.kind](state, t); if (t.kind === 'pin') t.p._pinStamp = stamp; }
    updatePartCentres(state);
    floorRows(state, floor);
    apartRows(state, WEIGHT.clear);
    coupledRows(state);
    gain = 1;
    for (let d = 0; d < n; d++) single(d, -hold * toward[d], hold);
    bounded(lo, hi, change);
    for (let d = 0; d < n; d++) state.x[d] += change[d];
    skeleton.limit(state);
    skeleton.forward(state);
  }

  return {
    advance,
    /**
     * Searches until nothing improves: for the positions a movement goes through. `job`: { terms, floor, ref: { x, base }, rest, apart }.
     * The same job and guess always give the same answer.
     */
    settle: (state, job, iterations = 160) => descend(state, job, iterations, 1, 6),
    cost: (state, job) => weigh(state, job, false),
    /** The cost of a position with its normal equations, A the lower half. Both are overwritten by the next call. */
    weigh: (state, job) => ({ cost: weigh(state, job, true), A, g }),
    dot,
  };
}
