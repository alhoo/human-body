// Small vector and quaternion sums on plain arrays, for the solver. Quaternions are [x, y, z, w].

export const DEG = Math.PI / 180;
export const clamp = (x, lo, hi) => (x < lo ? lo : x > hi ? hi : x);
export const smooth = (t) => { const s = clamp(t, 0, 1); return s * s * (3 - 2 * s); };
export const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const scale = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const length = (a) => Math.hypot(a[0], a[1], a[2]);
export const unit = (a) => { const l = length(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
export const mix = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

export const IDENTITY = Object.freeze([0, 0, 0, 1]);
export const qaxis = (axis, angle) => { const s = Math.sin(angle / 2); return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(angle / 2)]; };
export const qx = (a) => [Math.sin(a / 2), 0, 0, Math.cos(a / 2)];
export const qy = (a) => [0, Math.sin(a / 2), 0, Math.cos(a / 2)];
export const qz = (a) => [0, 0, Math.sin(a / 2), Math.cos(a / 2)];
export const qconj = (q) => [-q[0], -q[1], -q[2], q[3]];
function qmul2(a, b) {
  const ax = a[0], ay = a[1], az = a[2], aw = a[3], bx = b[0], by = b[1], bz = b[2], bw = b[3];
  return [
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
    aw * bw - ax * bx - ay * by - az * bz,
  ];
}
export function qmul(a, b, c, d) {
  let out = qmul2(a, b);
  if (c !== undefined) {
    out = qmul2(out, c);
    if (d !== undefined) {
      out = qmul2(out, d);
      for (let i = 4; i < arguments.length; i++) out = qmul2(out, arguments[i]);
    }
  }
  return out;
}
export const qnorm = (q) => { const l = Math.hypot(q[0], q[1], q[2], q[3]) || 1; return [q[0] / l, q[1] / l, q[2] / l, q[3] / l]; };
export function qrotate(q, v) {
  const [x, y, z, w] = q, tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * tx + y * tz - z * ty, v[1] + w * ty + z * tx - x * tz, v[2] + w * tz + x * ty - y * tx];
}
/** The shortest turn that takes unit vector `a` to unit vector `b`. */
export function qbetween(a, b) {
  const d = dot(a, b);
  if (d < -0.999999) return qaxis(unit(Math.abs(a[0]) < 0.9 ? cross([1, 0, 0], a) : cross([0, 1, 0], a)), Math.PI);
  const c = cross(a, b);
  return qnorm([c[0], c[1], c[2], 1 + d]);
}
/** The turn that takes the frame (a1, a2) to the frame (b1, b2); the second vectors need not be square to the first. */
export function qframe(a1, a2, b1, b2) {
  const first = qbetween(unit(a1), unit(b1)), axis = unit(b1);
  const flat = (v) => unit(sub(v, scale(axis, dot(v, axis))));
  const from = flat(qrotate(first, a2)), to = flat(b2);
  return qmul(qaxis(axis, Math.atan2(dot(cross(from, to), axis), dot(from, to))), first);
}
/** Turn as a vector along its axis, its length the angle. */
export function qlog(q) {
  const s = Math.hypot(q[0], q[1], q[2]);
  if (s < 1e-12) return [0, 0, 0];
  const angle = 2 * Math.atan2(s, Math.abs(q[3])), k = (q[3] < 0 ? -angle : angle) / s;
  return [q[0] * k, q[1] * k, q[2] * k];
}
export function qexp(v) {
  const a = length(v);
  return a < 1e-12 ? [v[0] / 2, v[1] / 2, v[2] / 2, 1] : qaxis([v[0] / a, v[1] / a, v[2] / a], a);
}
export const qslerp = (a, b, t) => qmul(qexp(scale(qlog(qmul(b, qconj(a))), t)), a);
