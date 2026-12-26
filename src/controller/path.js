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
