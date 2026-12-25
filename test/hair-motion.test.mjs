import test from 'node:test';
import assert from 'node:assert/strict';
import { HAIR, Strands } from '../src/hairMotion.js';

const I = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0], line = (n, L, dir, from = [0, 0, 0]) => Float64Array.from({ length: n * 3 }, (_, i) => from[i % 3] + (dir[i % 3] * L * Math.floor(i / 3)) / (n - 1));
const straight = (s) => { for (let i = 0; i < s.natural.length; i += 3) { s.natural[i] = 1; s.natural[i + 1] = s.natural[i + 2] = 0; } return s; };

test('a hair held level sags like a heavy elastic rod', () => {
  // reference: B theta'' = g (L - s) cos(theta) over mass per length, clamped level at s = 0, free at L; solved by shooting
  const L = 0.06, B = HAIR.bend, g = HAIR.gravity, tip = (k0) => { let th = 0, k = k0, x = 0, y = 0; const m = 4000, h = L / m; for (let i = 0; i < m; i++) { const s = (i + 0.5) * h, a = (g * (L - s) * Math.cos(th)) / B; k += a * h; th += k * h; x += Math.cos(th) * h; y += Math.sin(th) * h; } return [k, x, y]; };
  let lo = -400, hi = 0; for (let i = 0; i < 60; i++) { const mid = (lo + hi) / 2; if (tip(mid)[0] > 0) hi = mid; else lo = mid; } // free end: no bend
  const n = 41, h = L / (n - 1), s = straight(new Strands(line(n, L, [1, 0, 0]), 1, n, { set: { ...HAIR, air: 6, curl: 0 } })); void h;
  for (let i = 0; i < 3000; i++) s.step(1 / 200, I);
  const x = s.x[(n - 1) * 3], y = s.x[(n - 1) * 3 + 1], [, rx, ry] = tip(hi); console.log('tip', (x * 1000).toFixed(2), (y * 1000).toFixed(2), 'mm; rod theory', (rx * 1000).toFixed(2), (ry * 1000).toFixed(2));
  assert.ok(Math.hypot(x - rx, y - ry) < 0.03 * L, 'within 3 % of the length');
});

test('long hair swings at the frequency of a hanging chain', () => {
  const L = 0.5, n = 31, s = straight(new Strands(line(n, L, [0, -1, 0]), 1, n, { set: { ...HAIR, bend: 1e-7, air: 0 } })), dt = 1 / 480; let last = 0; const cross = [];
  for (let i = 0; i < n; i++) s.v[i * 3] = 0.05 * (i / n) ** 1.0; // small push; the slowest swing outlives the others
  for (let k = 0; k < 480 * 12; k++) { s.step(dt, I); const x = s.x[(n - 1) * 3]; if (last < 0 && x >= 0) cross.push(k * dt); last = x; }
  const T = (cross.at(-1) - cross[1]) / (cross.length - 2), w = (2 * Math.PI) / T, theory = 1.2024 * Math.sqrt(9.81 / L); console.log('swing', w.toFixed(3), 'theory', theory.toFixed(3), '1/s');
  assert.ok(Math.abs(w / theory - 1) < 0.04);
});

test('a style stays as it was made, and keeps its length in a violent shake', () => {
  const n = 20, count = 6, rest = new Float64Array(count * n * 3); // arcs that leave a head and fall
  for (let s = 0; s < count; s++) for (let i = 0, x = 0, y = 0; i < n; i++) { const a = 0.9 - 2.3 * Math.min(1, i / 9), h = 0.005; rest.set([x * Math.cos(s), y, x * Math.sin(s)], (s * n + i) * 3); x += Math.cos(a) * h; y += Math.sin(a) * h; }
  const s = new Strands(rest, count, n, { set: { ...HAIR, curl: 9 } }); for (let i = 0; i < 600; i++) s.step(1 / 180, I);
  let far = 0; for (let i = 0; i < rest.length; i += 3) far = Math.max(far, Math.hypot(s.x[i] - rest[i], s.x[i + 1] - rest[i + 1], s.x[i + 2] - rest[i + 2])); console.log('drift after 3.3 s', (far * 1000).toFixed(3), 'mm'); assert.ok(far < 0.002);
  let worst = 0; for (let i = 0; i < 360; i++) { const a = 1.1 * Math.sin((i / 180) * 2 * Math.PI * 2.5), c = Math.cos(a), q = Math.sin(a); s.step(1 / 180, [c, 0, q, 0.1 * q, 0, 1, 0, 0, -q, 0, c, 0]); worst = Math.max(worst, s.strain()); }
  console.log('stretch in the shake', (worst * 100).toFixed(2), '%'); assert.ok(worst < 0.02); assert.ok(s.x.every(Number.isFinite));
});
