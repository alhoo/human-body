// Weight of each body part and how it is spread, read off the skin of this person.
//
// The body is filled with columns 8 mm apart; between the two skins a column passes through, the flesh belongs to the bones as the skin
// there does. Each part then becomes six points with the same weight, balance point and inertia, which is all a walk needs to know.
// Densities relative to each other: Winter 2009 (limbs denser than the trunk, the chest light with air); the sum is the person's weight.

import { BONES } from './vendor/bases.js';

const STEP = 0.008;
const DENSITY = { Pelvis: 1.02, Spine: 1.01, Spine1: 0.96, Spine2: 0.92, Neck: 1.08, Head: 1.11, Clavicle: 0.98, UpperArm: 1.07, Forearm: 1.13, Hand: 1.16, Thigh: 1.05, Calf: 1.09, Foot: 1.1, Toe0: 1.1 };

/** -> { weight, parts: [{ bone, mass, centre, points: [[x, y, z, kg] x 6] }] }, metres in the rest pose, relative to nothing. */
export function weighBody(character) {
  const { body, head } = character.host, B = BONES.length, cols = new Map(), key = (i, j) => (i + 500) * 2048 + j;
  for (const m of [body, head]) {
    const { positions: P, indices: I, skinIndex: SI, skinWeight: SW } = m;
    for (let t = 0; t < I.length; t += 3) {
      const a = I[t], b = I[t + 1], c = I[t + 2], ax = P[a * 3] / STEP, ay = P[a * 3 + 1] / STEP, bx = P[b * 3] / STEP, by = P[b * 3 + 1] / STEP, cx = P[c * 3] / STEP, cy = P[c * 3 + 1] / STEP;
      const area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
      if (Math.abs(area) < 1e-9) continue;
      // columns sit off the grid by an odd amount, so that none runs along an edge
      const o = 0.3137, x1 = Math.floor(Math.max(ax, bx, cx) - o), y1 = Math.floor(Math.max(ay, by, cy) - o);
      for (let i = Math.ceil(Math.min(ax, bx, cx) - o); i <= x1; i++) for (let j = Math.ceil(Math.min(ay, by, cy) - o); j <= y1; j++) {
        const x = i + o, y = j + o, v = ((x - ax) * (cy - ay) - (cx - ax) * (y - ay)) / area, w = ((bx - ax) * (y - ay) - (x - ax) * (by - ay)) / area, u = 1 - v - w;
        if (u < 0 || v < 0 || w < 0) continue;
        const k = key(i, j), share = new Float32Array(B);
        for (const [p, f] of [[a, u], [b, v], [c, w]]) for (let q = 0; q < 4; q++) share[SI[p * 4 + q]] += f * SW[p * 4 + q];
        if (!cols.has(k)) cols.set(k, []);
        cols.get(k).push({ z: u * P[a * 3 + 2] + v * P[b * 3 + 2] + w * P[c * 3 + 2], up: area > 0 ? 1 : -1, share, x: x * STEP, y: y * STEP });
      }
    }
  }
  const sum = Array.from({ length: B }, () => new Float64Array(10)), density = BONES.map((b) => DENSITY[b.name.replace(/^Bip01_([LR]_)?/, '')]);
  let litres = 0;
  for (const hits of cols.values()) {
    hits.sort((p, q) => p.z - q.z);
    for (let k = 0, depth = 0; k + 1 < hits.length; k++) {
      depth -= hits[k].up; // the skin faces back where a column goes in
      const p = hits[k], q = hits[k + 1], length = q.z - p.z;
      if (depth <= 0 || length < 1e-6) continue;
      const n = Math.max(1, Math.round(length / STEP)), v = (STEP * STEP * length) / n;
      litres += v * n * 1000;
      for (let i = 0; i < n; i++) {
        const f = (i + 0.5) / n, z = p.z + f * length;
        for (let b = 0; b < B; b++) {
          const w = p.share[b] * (1 - f) + q.share[b] * f;
          if (w < 1e-3) continue;
          const m = w * v * density[b], s = sum[b], { x, y } = p;
          s[0] += m; s[1] += m * x; s[2] += m * y; s[3] += m * z; s[4] += m * x * x; s[5] += m * y * y; s[6] += m * z * z; s[7] += m * x * y; s[8] += m * x * z; s[9] += m * y * z;
        }
      }
    }
  }
  const weight = character.person.weight, scale = weight / sum.reduce((t, s) => t + s[0], 0), parts = [];
  sum.forEach((s, bone) => {
    const m = s[0]; if (m * scale < 1e-3) return;
    const c = [s[1] / m, s[2] / m, s[3] / m], [x, y, z] = c, xx = s[4] / m - x * x, yy = s[5] / m - y * y, zz = s[6] / m - z * z, xy = s[7] / m - x * y, xz = s[8] / m - x * z, yz = s[9] / m - y * z;
    // two points along each column of the Cholesky factor of the spread
    const a = Math.sqrt(Math.max(xx, 1e-10)), b = xy / a, d = xz / a, e = Math.sqrt(Math.max(yy - b * b, 1e-10)), f = (yz - b * d) / e, g = Math.sqrt(Math.max(zz - d * d - f * f, 1e-10)), r = Math.sqrt(3);
    const points = [[a, b, d], [0, e, f], [0, 0, g]].flatMap((l) => [r, -r].map((k) => [x + k * l[0], y + k * l[1], z + k * l[2], (m * scale) / 6]));
    parts.push({ bone, mass: m * scale, centre: c, points });
  });
  return { weight, litres, parts };
}
