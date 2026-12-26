// What there is to stand on, lean on and walk into: a floor and simple solids, in metres, y up. The controller only ever asks
// how far the nearest surface is, which way is out, and what a ray meets; it is never told what anything is.
// Triangle meshes are not handled yet.

const length = Math.hypot;
const STEP = 1e-5;

const DISTANCE = {
  box: (s, x, y, z) => {
    const dx = x - s.center[0], dz = z - s.center[2], c = Math.cos(s.yaw), n = Math.sin(s.yaw);
    const qx = Math.abs(dx * c - dz * n) - s.half[0], qy = Math.abs(y - s.center[1]) - s.half[1], qz = Math.abs(dx * n + dz * c) - s.half[2];
    return length(Math.max(qx, 0), Math.max(qy, 0), Math.max(qz, 0)) + Math.min(Math.max(qx, qy, qz), 0);
  },
  sphere: (s, x, y, z) => length(x - s.center[0], y - s.center[1], z - s.center[2]) - s.radius,
  capsule: (s, x, y, z) => {
    const [ax, ay, az] = s.a, bx = s.b[0] - ax, by = s.b[1] - ay, bz = s.b[2] - az, px = x - ax, py = y - ay, pz = z - az;
    const t = Math.min(1, Math.max(0, (px * bx + py * by + pz * bz) / (bx * bx + by * by + bz * bz || 1)));
    return length(px - t * bx, py - t * by, pz - t * bz) - s.radius;
  },
  // upright
  cylinder: (s, x, y, z) => {
    const q = length(x - s.center[0], z - s.center[2]) - s.radius, h = Math.abs(y - s.center[1]) - s.height / 2;
    return length(Math.max(q, 0), Math.max(h, 0)) + Math.min(Math.max(q, h), 0);
  },
};

export function createWorld({ floor = 0 } = {}) {
  const shapes = [];
  const add = (shape) => { shapes.push(shape); return shape; };
  const of = (shape, x, y, z) => (shape ? DISTANCE[shape.kind](shape, x, y, z) : y - floor);
  // the nearest surface; `null` stands for the floor
  const closest = (x, y, z) => {
    let best = null, d = of(null, x, y, z);
    for (const s of shapes) { const e = of(s, x, y, z); if (e < d) { d = e; best = s; } }
    return [d, best];
  };
  const outwards = (shape, [x, y, z]) => {
    const g = [
      of(shape, x + STEP, y, z) - of(shape, x - STEP, y, z),
      of(shape, x, y + STEP, z) - of(shape, x, y - STEP, z),
      of(shape, x, y, z + STEP) - of(shape, x, y, z - STEP),
    ];
    const n = length(...g);
    return n > 0 ? g.map((v) => v / n) : [0, 1, 0];
  };
  return {
    floor, shapes,
    box: ({ center, half, yaw = 0, name }) => add({ kind: 'box', center: [...center], half: [...half], yaw, name }),
    sphere: ({ center, radius, name }) => add({ kind: 'sphere', center: [...center], radius, name }),
    capsule: ({ a, b, radius, name }) => add({ kind: 'capsule', a: [...a], b: [...b], radius, name }),
    cylinder: ({ center, radius, height, name }) => add({ kind: 'cylinder', center: [...center], radius, height, name }),
    clear: () => { shapes.length = 0; },
    /** How far `point` is from the nearest surface; negative inside it. */
    distance: (point) => closest(...point)[0],
    /** -> { distance, normal, point, shape }: the nearest surface, the way out of it and the closest spot on it. */
    nearest(point) {
      const [distance, shape] = closest(...point), normal = outwards(shape, point);
      return { distance, normal, point: point.map((v, i) => v - normal[i] * distance), shape };
    },
    /** -> { distance, point, normal, shape } of the first surface along `direction`, or null within `max` metres. */
    raycast(origin, direction, max = 20) {
      const n = length(...direction), dir = direction.map((v) => v / n);
      for (let t = 0, i = 0; i < 512 && t <= max; i++) {
        const point = origin.map((v, k) => v + dir[k] * t), [d, shape] = closest(...point);
        if (d < 1e-4) return { distance: t, point, normal: outwards(shape, point), shape };
        t += d;
      }
      return null;
    },
  };
}
