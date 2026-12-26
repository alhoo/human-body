// The way from one held position to the next as one smooth path. All its moments are solved at once: each has to keep on the floor what
// carries it, stay balanced and keep its limbs apart, and between them no joint may change its speed more than it has to. So a joint
// that has to be somewhere sets out for it early, instead of being thrown there at the last moment.

import { clamp, qconj, qexp, qlog, qmul, qnorm } from './math.js';
import { dof, DOFS } from './skeleton.js';
import { WEIGHT } from './solve.js';

const n = DOFS, S = 3 * n; // numbers in a moment; how far to the left of itself a row of the equations reaches
const EVEN = 3; // how much a change of speed weighs
const COARSE = 1 / 10, FINE = 1 / 30; // seconds between the moments of a path
const GUIDE = 0.1; // and how much being off the straight way between the positions gone through

const _bandWasm = (() => {
  try {
    const I32 = 0x7f, F64 = 0x7c, VOID = 0x40;
    const uleb = (v) => { const o = []; do { let b = v & 0x7f; v >>>= 7; if (v) b |= 0x80; o.push(b); } while (v); return o; };
    const sleb = (v) => { const o = []; for (;;) { let b = v & 0x7f; v >>= 7; if ((!v && !(b & 0x40)) || (v === -1 && (b & 0x40))) { o.push(b); return o; } o.push(b | 0x80); } };
    const f64b = (v) => { const b = new ArrayBuffer(8); new DataView(b).setFloat64(0, v, true); return [...new Uint8Array(b)]; };
    const vec = (a) => [...uleb(a.length), ...a.flat()];
    const sec = (id, b) => [id, ...uleb(b.length), ...b];
    const str = (s) => [...uleb(s.length), ...[...s].map((c) => c.charCodeAt(0))];
    const L = { band: 0, right: 1, reach: 2, rows: 3, S: 4, i: 5, j: 6, k: 7, from: 8, ri: 9, rj: 10, kLim: 11, p1: 12, p2: 13, sum: 14, s0: 15, s1: 16, s2: 17, s3: 18, v: 19 };
    const get = (l) => [0x20, ...uleb(l)], set = (l) => [0x21, ...uleb(l)], tee = (l) => [0x22, ...uleb(l)];
    const ic = (x) => [0x41, ...sleb(x)], fc = (x) => [0x44, ...f64b(x)];
    const iadd = [0x6a], isub = [0x6b], imul = [0x6c], shl = [0x74];
    const iload = [0x28, 2, 0], fload = (o = 0) => [0x2b, 3, ...uleb(o)], fstore = (o = 0) => [0x39, 3, ...uleb(o)];
    const fadd = [0xa0], fsub = [0xa1], fmul = [0xa2], fdiv = [0xa3], fsqrt = [0x9f], fmax = [0xa5];
    const rowBase = (idx, dst) => [...get(L.band), ...get(idx), ...get(L.S), ...imul, ...get(L.S), ...iadd, ...ic(1), ...isub, ...get(idx), ...isub, ...ic(3), ...shl, ...iadd, ...set(dst)];
    const code = [
      ...vec([[9, I32], [6, F64]].map(([c, t]) => [...uleb(c), t])),
      ...ic(0), ...set(L.i),
      0x02, VOID, 0x03, VOID,
        ...get(L.i), ...get(L.rows), 0x4e, 0x0d, 1,
        ...rowBase(L.i, L.ri),
        ...get(L.reach), ...get(L.i), ...ic(2), ...shl, ...iadd, ...iload, ...tee(L.from), ...set(L.j),
        0x02, VOID, 0x03, VOID,
          ...get(L.j), ...get(L.i), 0x4a, 0x0d, 1,
          ...rowBase(L.j, L.rj),
          ...get(L.ri), ...get(L.j), ...ic(3), ...shl, ...iadd, ...fload(0), ...set(L.sum),
          ...get(L.reach), ...get(L.j), ...ic(2), ...shl, ...iadd, ...iload, ...tee(L.k),
          ...get(L.from), 0x48, 0x04, VOID, ...get(L.from), ...set(L.k), 0x0b,
          ...fc(0), ...set(L.s0), ...fc(0), ...set(L.s1), ...fc(0), ...set(L.s2), ...fc(0), ...set(L.s3),
          ...get(L.j), ...ic(3), ...isub, ...set(L.kLim),
          0x02, VOID, 0x03, VOID,
            ...get(L.k), ...get(L.kLim), 0x4e, 0x0d, 1,
            ...get(L.k), ...ic(3), ...shl, ...tee(L.p1),
            ...get(L.ri), ...iadd, ...set(L.p2),
            ...get(L.rj), ...get(L.p1), ...iadd, ...set(L.p1),
            ...get(L.s0), ...get(L.p2), ...fload(0), ...get(L.p1), ...fload(0), ...fmul, ...fadd, ...set(L.s0),
            ...get(L.s1), ...get(L.p2), ...fload(8), ...get(L.p1), ...fload(8), ...fmul, ...fadd, ...set(L.s1),
            ...get(L.s2), ...get(L.p2), ...fload(16), ...get(L.p1), ...fload(16), ...fmul, ...fadd, ...set(L.s2),
            ...get(L.s3), ...get(L.p2), ...fload(24), ...get(L.p1), ...fload(24), ...fmul, ...fadd, ...set(L.s3),
            ...get(L.k), ...ic(4), ...iadd, ...set(L.k), 0x0c, 0,
          0x0b, 0x0b,
          0x02, VOID, 0x03, VOID,
            ...get(L.k), ...get(L.j), 0x4e, 0x0d, 1,
            ...get(L.s0), ...get(L.ri), ...get(L.k), ...ic(3), ...shl, ...iadd, ...fload(0), ...get(L.rj), ...get(L.k), ...ic(3), ...shl, ...iadd, ...fload(0), ...fmul, ...fadd, ...set(L.s0),
            ...get(L.k), ...ic(1), ...iadd, ...set(L.k), 0x0c, 0,
          0x0b, 0x0b,
          ...get(L.sum), ...get(L.s0), ...get(L.s1), ...fadd, ...get(L.s2), ...fadd, ...get(L.s3), ...fadd, ...fsub, ...set(L.sum),
          ...get(L.ri), ...get(L.j), ...ic(3), ...shl, ...iadd,
          ...get(L.i), ...get(L.j), 0x46,
          0x04, F64, ...get(L.sum), ...fc(1e-12), ...fmax, ...fsqrt,
          0x05, ...get(L.sum), ...get(L.rj), ...get(L.j), ...ic(3), ...shl, ...iadd, ...fload(0), ...fdiv, 0x0b,
          ...fstore(0),
          ...get(L.j), ...ic(1), ...iadd, ...set(L.j), 0x0c, 0,
        0x0b, 0x0b,
        ...get(L.right), ...get(L.i), ...ic(3), ...shl, ...iadd, ...fload(0), ...set(L.sum),
        ...get(L.from), ...set(L.k),
        0x02, VOID, 0x03, VOID,
          ...get(L.k), ...get(L.i), 0x4e, 0x0d, 1,
          ...get(L.sum), ...get(L.ri), ...get(L.k), ...ic(3), ...shl, ...iadd, ...fload(0), ...get(L.right), ...get(L.k), ...ic(3), ...shl, ...iadd, ...fload(0), ...fmul, ...fsub, ...set(L.sum),
          ...get(L.k), ...ic(1), ...iadd, ...set(L.k), 0x0c, 0,
        0x0b, 0x0b,
        ...get(L.right), ...get(L.i), ...ic(3), ...shl, ...iadd,
        ...get(L.sum), ...get(L.ri), ...get(L.i), ...ic(3), ...shl, ...iadd, ...fload(0), ...fdiv, ...fstore(0),
        ...get(L.i), ...ic(1), ...iadd, ...set(L.i), 0x0c, 0,
      0x0b, 0x0b,
      ...get(L.rows), ...ic(1), ...isub, ...set(L.i),
      0x02, VOID, 0x03, VOID,
        ...get(L.i), ...ic(0), 0x48, 0x0d, 1,
        ...rowBase(L.i, L.ri),
        ...get(L.right), ...get(L.i), ...ic(3), ...shl, ...iadd, ...tee(L.p1),
        ...get(L.p1), ...fload(0), ...get(L.ri), ...get(L.i), ...ic(3), ...shl, ...iadd, ...fload(0), ...fdiv, ...tee(L.v), ...fstore(0),
        ...get(L.reach), ...get(L.i), ...ic(2), ...shl, ...iadd, ...iload, ...set(L.k),
        0x02, VOID, 0x03, VOID,
          ...get(L.k), ...get(L.i), 0x4e, 0x0d, 1,
          ...get(L.right), ...get(L.k), ...ic(3), ...shl, ...iadd, ...tee(L.p1),
          ...get(L.p1), ...fload(0), ...get(L.ri), ...get(L.k), ...ic(3), ...shl, ...iadd, ...fload(0), ...get(L.v), ...fmul, ...fsub, ...fstore(0),
          ...get(L.k), ...ic(1), ...iadd, ...set(L.k), 0x0c, 0,
        0x0b, 0x0b,
        ...get(L.i), ...ic(1), ...isub, ...set(L.i), 0x0c, 0,
      0x0b, 0x0b,
      0x0b,
    ];
    const bytes = new Uint8Array([
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
      ...sec(1, vec([[0x60, ...vec([I32, I32, I32, I32, I32]), ...vec([])]])),
      ...sec(3, vec([[0]])),
      ...sec(5, vec([[0x00, ...uleb(1)]])),
      ...sec(7, vec([[...str('memory'), 0x02, 0], [...str('solve'), 0x00, 0]])),
      ...sec(10, vec([[...uleb(code.length), ...code]])),
    ]);
    return new WebAssembly.Instance(new WebAssembly.Module(bytes)).exports;
  } catch {
    return null;
  }
})();

/** What counts as a sharp change of speed, for every number, per second per second. */
const SHARP = (() => {
  const a = new Float64Array(n).fill(40);
  a.fill(12, 0, 3);
  a.fill(25, 3, 6);
  for (const name of ['spineFlex', 'spineTwist', 'spineSide', 'nod', 'turn', 'tilt']) a[dof[name]] = 20;
  for (const s of ['l', 'r']) for (const name of ['shrug', 'reach']) a[dof[`${name}_${s}`]] = 15;
  return a;
})();

const between = (a, b) => qlog(qmul(b, qconj(a)));
const least = (a, b) => (a * b <= 0 ? 0 : Math.sign(a) * Math.min(Math.abs(a), Math.abs(b), Math.abs(a + b) / 4) * 2);

/** A curve through positions `at[i]` = { x, base } at times `t[i]`, at rest at both ends, that never overshoots them. -> (time) => { x, base } */
export function through(t, at) {
  const m = at.length, steps = [], pace = [new Float64Array(n)];
  for (let i = 0; i < m - 1; i++) {
    const turn = between(at[i].base, at[i + 1].base);
    steps.push(Float64Array.from({ length: n }, (_, d) => (d >= 3 && d < 6 ? turn[d - 3] : at[i + 1].x[d] - at[i].x[d])));
  }
  for (let i = 1; i < m; i++) pace.push(Float64Array.from({ length: n }, (_, d) => (i === m - 1 ? 0 : least(steps[i - 1][d] / (t[i] - t[i - 1]), steps[i][d] / (t[i + 1] - t[i])))));
  return (time) => {
    let i = 0;
    while (i < m - 2 && time > t[i + 1]) i++;
    if (m < 2) return { x: Float64Array.from(at[0].x), base: [...at[0].base] };
    return hermite(at[i], steps[i], pace[i], pace[i + 1], t[i + 1] - t[i], clamp((time - t[i]) / (t[i + 1] - t[i]), 0, 1));
  };
}
function hermite(a, step, v0, v1, h, s) {
  const s2 = s * s, s3 = s2 * s, x = new Float64Array(n);
  for (let d = 0; d < n; d++) x[d] = (3 * s2 - 2 * s3) * step[d] + h * ((s3 - 2 * s2 + s) * v0[d] + (s3 - s2) * v1[d]);
  const base = qnorm(qmul(qexp([x[3], x[4], x[5]]), a.base));
  for (let d = 0; d < n; d++) x[d] = d >= 3 && d < 6 ? 0 : x[d] + a.x[d];
  return { x, base };
}

/** The path at `time`: a curve through its moments with an even pace. */
export function along(path, time) {
  const { h, at } = path, last = at.length - 1, i = Math.min(last - 1, Math.max(0, Math.floor(time / h))), s = clamp(time / h - i, 0, 1);
  const pace = (k) => {
    if (k <= 0 || k >= last) return new Float64Array(n);
    const turn = between(at[k - 1].base, at[k + 1].base);
    return Float64Array.from({ length: n }, (_, d) => (d >= 3 && d < 6 ? turn[d - 3] : at[k + 1].x[d] - at[k - 1].x[d]) / (2 * h));
  };
  const turn = between(at[i].base, at[i + 1].base), step = Float64Array.from({ length: n }, (_, d) => (d >= 3 && d < 6 ? turn[d - 3] : at[i + 1].x[d] - at[i].x[d]));
  return hermite(at[i], step, pace(i), pace(i + 1), h, s);
}

export function createSmoother(body, solver) {
  const { skeleton } = body;
  let band = new Float64Array(0), right = new Float64Array(0), kept = band, keptRight = right, reach = new Int32Array(0);

  /** Solves the banded equations in `band` for `right`, in place. Row i holds its columns i-S+1..i; `reach[i]` is the first that is not zero. */
  function solve(rows) {
    if (_bandWasm && rows > 0) {
      const bandLen = rows * S, pBand = 0, pRight = bandLen * 8, pReach = pRight + rows * 8, need = pReach + rows * 4 + 64;
      const cur = _bandWasm.memory.buffer.byteLength;
      if (need > cur) _bandWasm.memory.grow(Math.ceil((need - cur) / 65536));
      const buf = _bandWasm.memory.buffer;
      const wBand = new Float64Array(buf, pBand, bandLen);
      const wRight = new Float64Array(buf, pRight, rows);
      wBand.set(band.subarray(0, bandLen));
      wRight.set(right.subarray(0, rows));
      new Int32Array(buf, pReach, rows).set(reach.subarray(0, rows));
      _bandWasm.solve(pBand, pRight, pReach, rows, S);
      band.set(wBand);
      right.set(wRight);
      return;
    }
    for (let i = 0; i < rows; i++) {
      const ri = i * S + S - 1 - i, from = reach[i];
      for (let j = from; j <= i; j++) {
        const rj = j * S + S - 1 - j;
        let sum = band[ri + j], k = Math.max(from, reach[j]), s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        // four sums side by side: most of the time of planning goes by in this line
        for (; k + 3 < j; k += 4) { s0 += band[ri + k] * band[rj + k]; s1 += band[ri + k + 1] * band[rj + k + 1]; s2 += band[ri + k + 2] * band[rj + k + 2]; s3 += band[ri + k + 3] * band[rj + k + 3]; }
        for (; k < j; k++) s0 += band[ri + k] * band[rj + k];
        sum -= s0 + s1 + s2 + s3;
        band[ri + j] = i === j ? Math.sqrt(Math.max(sum, 1e-12)) : sum / band[rj + j];
      }
      let s = right[i];
      for (let k = from; k < i; k++) s -= band[ri + k] * right[k];
      right[i] = s / band[ri + i];
    }
    for (let i = rows - 1; i >= 0; i--) {
      const ri = i * S + S - 1 - i, v = (right[i] /= band[ri + i]);
      for (let k = reach[i]; k < i; k++) right[k] -= band[ri + k] * v;
    }
  }

  /**
   * Smooths `at`, moments `h` apart of which the first and the last stay. `job(k)` says what moment k has to meet, as for the solver.
   * `firm` is how much that weighs against an even pace, 1 in the end. Changes `at`.
   */
  function smooth(at, h, job, iterations, firm) {
    const last = at.length - 1, free = last - 1, rows = free * n, share = h / 0.05;
    if (free < 1) return;
    if (band.length < rows * S) { band = new Float64Array(rows * S); kept = new Float64Array(rows * S); right = new Float64Array(rows); keptRight = new Float64Array(rows); reach = new Int32Array(rows); }
    for (let i = 0; i < rows; i++) reach[i] = Math.max(0, i - 2 * n);
    const jobs = at.map((_, k) => (k && k < last ? job(k) : null)), even = SHARP.map((a) => (EVEN / a / (h * h)) ** 2 * share / firm);
    const states = at.map((a) => skeleton.forward(skeleton.makeState(a.x, a.base)));

    /** The cost of the whole path; its equations go to `band` and `right`. */
    function weigh() {
      let cost = 0;
      band.fill(0, 0, rows * S); right.fill(0, 0, rows);
      for (let k = 1; k < last; k++) {
        const { cost: c, A, g } = solver.weigh(states[k], jobs[k]), o = (k - 1) * n;
        cost += c * share;
        for (let i = 0; i < n; i++) {
          const r = (o + i) * S + S - 1 - i;
          for (let j = 0; j <= i; j++) band[r + j] = A[i * n + j] * share;
          right[o + i] = -g[i] * share;
        }
      }
      // the change of speed at every moment, the ends at rest
      const steps = [];
      for (let k = 0; k < last; k++) { const turn = between(states[k].base, states[k + 1].base); steps.push(turn); }
      const step = (k, d) => (k < 0 || k >= last ? 0 : d >= 3 && d < 6 ? steps[k][d - 3] : states[k + 1].x[d] - states[k].x[d]);
      const on = (k) => k >= 1 && k < last;
      for (let k = 0; k <= last; k++) {
        for (let d = 0; d < n; d++) {
          const r = step(k, d) - step(k - 1, d), w = even[d];
          cost += w * r * r;
          // r = x[k+1] - 2 x[k] + x[k-1], with what is beyond an end the same as the end
          const c = [k - 1 < 0 ? 0 : 1, k - 1 < 0 || k + 1 > last ? -1 : -2, k + 1 > last ? 0 : 1];
          for (let a = 0; a < 3; a++) {
            if (!c[a] || !on(k - 1 + a)) continue;
            const i = (k - 2 + a) * n + d;
            right[i] -= w * c[a] * r;
            for (let b = 0; b <= a; b++) if (c[b] && on(k - 1 + b)) band[i * S + S - 1 - (a - b) * n] += w * c[a] * c[b];
          }
        }
      }
      return cost;
    }

    let now = weigh(), damping = 1, stale = 0, tries = 0;
    for (; tries < iterations && damping < 1e6; tries++) {
      kept.set(band.subarray(0, rows * S)); keptRight.set(right.subarray(0, rows));
      const old = states.map((s) => ({ x: Float64Array.from(s.x), base: s.base }));
      for (let k = 1; k < last; k++) {
        for (let d = 0; d < n; d++) {
          const i = (k - 1) * n + d, p = i * S + S - 1;
          band[p] += damping * (1 + 0.002 * band[p]);
          // a joint at the end of its range that is pushed further stays there, and the others make up for it
          const x = states[k].x[d];
          if (d >= 6 && ((x <= skeleton.lo[d] + 1e-9 && right[i] < 0) || (x >= skeleton.hi[d] - 1e-9 && right[i] > 0))) { band[p] = 1e14; right[i] = 0; }
        }
      }
      solve(rows);
      let most = 1;
      for (let i = 0; i < rows; i++) most = Math.max(most, Math.abs(right[i]) / (i % n < 3 ? 0.12 : 0.45));
      for (let k = 1; k < last; k++) { for (let d = 0; d < n; d++) states[k].x[d] += right[(k - 1) * n + d] / most; skeleton.limit(states[k]); }
      const next = weigh();
      if (next < now) {
        stale = now - next < 2e-3 * now ? stale + 1 : 0;
        now = next;
        damping = Math.max(0.02, damping * 0.3);
        if (stale > 1) break;
      } else {
        for (let k = 1; k < last; k++) { states[k].x.set(old[k].x); states[k].base = old[k].base; }
        band.set(kept.subarray(0, rows * S)); right.set(keptRight.subarray(0, rows));
        damping *= 6;
      }
    }
    for (let k = 1; k < last; k++) at[k] = { x: Float64Array.from(states[k].x), base: [...states[k].base] };
  }

  /**
   * The path of a piece that takes `total` seconds. `guide(time)`: the straight way; `moment(time)`: { terms } to be met then. `first(time)`:
   * a path that is nearly right already. `fine`: with moments close enough together to be followed, else only good enough to see how
   * fast it goes. -> { h, at: [{ x, base }] }
   */
  return function path(total, guide, moment, { first = null, fine = false } = {}) {
    let result = null;
    // set out from an even pace that gives little to what has to be met, and make that firmer step by step: found all at once, the
    // way ends in a tangle
    const passes = fine ? [[FINE, 1, 8]] : first ? [[COARSE, 1, 6]] : [[COARSE, 0.02, 5], [COARSE, 0.15, 5], [COARSE, 1, 8]];
    for (const [grain, firm, iterations] of passes) {
      const count = Math.max(4, Math.ceil(total / grain)), h = total / count;
      const at = Array.from({ length: count + 1 }, (_, k) => (result ? along(result, (k / count) * result.h * (result.at.length - 1)) : (first ?? guide)(k * h)));
      smooth(at, h, (k) => ({ terms: moment(k * h).terms, floor: 0, ref: guide(k * h), rest: GUIDE / Math.sqrt(firm), stiff: true, apart: WEIGHT.clear }), iterations, firm);
      result = { h, at };
    }
    return result;
  };
}
