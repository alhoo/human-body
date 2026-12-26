// Scenarios that exercise every term of Strands.step: inertia, gravity, stretch, bending against natural curl, root motion,
// drag towards moving air, crowding pull, rubbing, grip to the head, contact with friction against a moving plane, and the
// length/skin guards after the solve. Shared by the golden-file generator and the parity test.
import { HAIR, Strands } from '../../src/hairMotion.js';

export function scenarios() {
  const out = [];
  // 1. arcs leaving a head and falling, under a violent head shake
  {
    const n = 18, count = 5, rest = new Float64Array(count * n * 3);
    for (let s = 0; s < count; s++) for (let i = 0, x = 0, y = 0; i < n; i++) { const a = 0.9 - 2.3 * Math.min(1, i / 8), h = 0.012; rest.set([x * Math.cos(s), y, x * Math.sin(s)], (s * n + i) * 3); x += Math.cos(a) * h; y += Math.sin(a) * h; }
    out.push({ name: 'shake', rest, count, n, set: { ...HAIR }, frames: 120, dt: 1 / 180, head: (k) => { const a = 1.1 * Math.sin((k / 180) * 2 * Math.PI * 2.5), c = Math.cos(a), q = Math.sin(a); return [c, 0, q, 0.1 * q, 0, 1, 0, 0, -q, 0, c, 0]; } });
  }
  // 2. hanging strands against a tilted moving plane, held near the root, in wind, crowded and pulled
  {
    const n = 14, count = 4, rest = new Float64Array(count * n * 3);
    for (let s = 0; s < count; s++) for (let i = 0; i < n; i++) rest.set([0.01 * s + 0.006 * i, 0.3 - 0.02 * i, 0.004 * i], (s * n + i) * 3); // equal segments, as createHairMotion makes them
    out.push({
      name: 'contact', rest, count, n, set: { ...HAIR }, frames: 150, dt: 1 / 120,
      head: (k) => [1, 0, 0, 0.02 * Math.sin(k / 15), 0, 1, 0, 0.01 * Math.sin(k / 9), 0, 0, 1, 0],
      prepare(S, k) {
        for (let q = 0; q < count * n; q++) {
          const i = q % n, c = q * 8, o = q * 3;
          S.held[q] = i < 4 ? 1 - i / 4 : 0; S.crowd[q] = 0.3 + 0.05 * (q % 7); S.clear[q] = 0.002;
          const nx = 0.3, ny = 0.2, nz = 1, l = Math.hypot(nx, ny, nz);
          S.plane[c] = nx / l; S.plane[c + 1] = ny / l; S.plane[c + 2] = nz / l; S.plane[c + 3] = (0.004 * i) / l - 0.001;
          S.plane[c + 4] = 0.05 * Math.sin(k / 10); S.plane[c + 5] = 0; S.plane[c + 6] = 0.02; S.plane[c + 7] = i > 2 ? 1 : 0;
          S.drift[o] = 0.8 + 0.3 * Math.sin(k / 7 + i); S.drift[o + 1] = 0.1; S.drift[o + 2] = -0.4;
          S.pull[o] = 0.3 * Math.sin(q); S.pull[o + 1] = 0; S.pull[o + 2] = 0.2 * Math.cos(q);
        }
      },
    });
  }
  // 3. straight rods with zero curl capacity, one stiff and one soft, swinging after a push
  {
    const n = 25, count = 2, rest = new Float64Array(count * n * 3);
    for (let s = 0; s < count; s++) for (let i = 0; i < n; i++) rest.set([0.02 * s, -0.02 * i, 0], (s * n + i) * 3);
    out.push({ name: 'swing', rest, count, n, set: { ...HAIR, curl: 0, air: 0.5 }, stiff: Float64Array.from([1, 0.05]), frames: 200, dt: 1 / 240, head: () => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0], push: (S) => { for (let i = 0; i < S.v.length; i += 3) S.v[i] = 0.1; } });
  }
  return out;
}

/** Run a scenario with the given Strands class and solver options; returns the final positions and a few snapshots. */
export function run(sc, { Cls = Strands, options = {} } = {}) {
  const S = new Cls(sc.rest, sc.count, sc.n, { set: sc.set, stiff: sc.stiff ?? null, ...options });
  sc.push?.(S);
  const snaps = [];
  for (let k = 0; k < sc.frames; k++) { sc.prepare?.(S, k); S.step(sc.dt, sc.head(k)); if (k % 40 === 39) snaps.push(Array.from(S.x)); }
  return { x: Array.from(S.x), snaps };
}
