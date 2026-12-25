// Hair that moves.
//
//   const hair = createHairMotion(character);        // takes the ribbons of character.hairMeshes, whatever style they are
//   parent.add(hair.group);                          // drawn instead of them; same materials
//   hair.update(dt);                                 // after the skeleton has been posed
//
// A few hundred of the ribbons are guides and are simulated; every other ribbon follows the three guides that lie closest along its
// whole length. A guide is an elastic rod: the bending stiffness and weight of a human hair, practically no stretch, no resistance to
// twist. Locks of hair bend like single hairs, since the hairs in them slide on each other.
//
// Per step and strand one banded system of equations is solved exactly (stretch, bending, contact, air and rubbing all at once), so the
// step may be long and nothing explodes. What the hair would do under its own weight is worked into its natural curl beforehand:
// standing still, a hairstyle stays the way it was made.
//
// Not modelled: single hairs crossing, static charge, wet hair.

import * as THREE from 'three';

export const HAIR = Object.freeze({
  bend: 9.4e-4, //     bending stiffness over mass per length, m^4/s^2: a hair 0.07 mm thick, 4 GPa, 1.3 g/cm^3
  stretch: 1e5, //     m^2/s^2. Real hair is 30 times stiffer still; here 1 g stretches 40 cm by 0.004 %
  air: 1.6, //         1/s, across the hair; a lock drags less air than its hairs would one by one. Along the hair half of it
  rub: 7, //           1/s, towards the mean speed of the hair around
  push: 14, //         m^2/s^2, how firmly crowded hair spreads
  friction: 0.3, //    on skin and cloth
  gravity: 9.81,
  curl: 0.42, //       most that the weight may be answered by natural curl, radians between two segments; the rest sags on to the head
  contact: 1.2e5, //   1/s^2
  grip: 2500, //        1/s^2, how hair that lies on the head is held to its place by the hair beneath,
  slipping: 30, //      m/s^2, up to this pull; beyond it, it slides
});

/** Elastic strands of `n` points. `rest`: count x n x 3, metres; the first two points are held by the head. */
export class Strands {
  constructor(rest, count, n, { set = HAIR, stiff = null } = {}) {
    Object.assign(this, { count, n, set });
    this.rest = Float64Array.from(rest); this.x = Float64Array.from(rest); this.v = new Float64Array(rest.length);
    this.h = new Float64Array(count); this.stiff = stiff ?? new Float64Array(count).fill(1);
    this.frames = new Float64Array(count * (n - 1) * 9); // tangent and two directions across, carried along without twist
    this.restFrames = new Float64Array(this.frames.length);
    this.natural = new Float64Array(count * n * 3); // direction of a segment as the frame of the one before it sees it, unloaded
    this.plane = new Float64Array(count * n * 8); // contact: normal, offset, speed of the surface, 1 if near
    this.clear = new Float64Array(count * n).fill(0.002); // how close the point may come to the skin
    this.drift = new Float64Array(count * n * 3); // speed of the air and hair around, and
    this.pull = new Float64Array(count * n * 3); // acceleration from crowding
    this.crowd = new Float64Array(count * n); // 0 alone, 1 in full hair
    this.held = new Float64Array(count * n); // 1 where the hair lies on the head
    for (let s = 0; s < count; s++) { let l = 0; for (let i = 1; i < n; i++) l += this.length(rest, s, i); this.h[s] = l / (n - 1); }
    const m = (n - 2) * 3; this.A = new Float64Array(m * 9); this.b = new Float64Array(m); this.head = new Float64Array(9).fill(0); this.head[0] = this.head[4] = this.head[8] = 1;
    this.carry(this.rest, this.restFrames); this.frames.set(this.restFrames);
    this.settle();
  }
  length(P, s, i) { const o = (s * this.n + i) * 3; return Math.hypot(P[o] - P[o - 3], P[o + 1] - P[o - 2], P[o + 2] - P[o - 1]); }

  /** Frames along the strands `P`; the first one goes with the head. */
  carry(P, F, R = null) {
    const { n } = this, S = n - 1;
    for (let s = 0; s < this.count; s++) {
      let tx = 0, ty = 0, tz = 0, ux = 0, uy = 0, uz = 0;
      for (let i = 0; i < S; i++) {
        const o = (s * n + i) * 3, f = (s * S + i) * 9; let x = P[o + 3] - P[o], y = P[o + 4] - P[o + 1], z = P[o + 5] - P[o + 2]; const l = 1 / (Math.sqrt(x * x + y * y + z * z) || 1); x *= l; y *= l; z *= l;
        if (!i) {
          if (R) { const r = this.restFrames, a = r[f + 3], b = r[f + 4], c = r[f + 5]; ux = R[0] * a + R[1] * b + R[2] * c; uy = R[3] * a + R[4] * b + R[5] * c; uz = R[6] * a + R[7] * b + R[8] * c; }
          else { const flat = Math.abs(y) < 0.9; ux = flat ? 0 : 1; uy = flat ? 1 : 0; uz = 0; }
        } else { const c = ux * x + uy * y + uz * z, k = c / Math.max(0.05, 1 + tx * x + ty * y + tz * z); ux -= k * (tx + x); uy -= k * (ty + y); uz -= k * (tz + z); }
        const c = ux * x + uy * y + uz * z; ux -= c * x; uy -= c * y; uz -= c * z; const q = 1 / (Math.sqrt(ux * ux + uy * uy + uz * uz) || 1); ux *= q; uy *= q; uz *= q;
        F[f] = x; F[f + 1] = y; F[f + 2] = z; F[f + 3] = ux; F[f + 4] = uy; F[f + 5] = uz; F[f + 6] = y * uz - z * uy; F[f + 7] = z * ux - x * uz; F[f + 8] = x * uy - y * ux; tx = x; ty = y; tz = z;
      }
    }
  }

  /** Natural shape for which the strands rest where they are, carried by nothing but their own stiffness. */
  settle(gravity = [0, -this.set.gravity, 0]) {
    const { n, set } = this, S = n - 1, r = [0, 0, 0];
    for (let s = 0; s < this.count; s++) {
      const h = this.h[s], c = (set.bend * this.stiff[s]) / (h * h), F = this.restFrames; r.fill(0); let mass = 0;
      for (let j = S - 1; j >= 1; j--) { // segment j, bent against segment j - 1 at point j
        mass += j === S - 1 ? h / 2 : h; const f = (s * S + j) * 9, g = f - 9, t = [F[f], F[f + 1], F[f + 2]];
        // the lever of everything beyond: its weight across this segment, and the moment handed on by the next bend
        const w = gravity.map((x) => (x * mass) / c); for (let d = 0; d < 3; d++) r[d] += w[d];
        const along = r[0] * t[0] + r[1] * t[1] + r[2] * t[2]; for (let d = 0; d < 3; d++) r[d] -= along * t[d];
        const l = Math.hypot(...r), most = Math.min(0.95, set.curl); if (l > most) for (let d = 0; d < 3; d++) r[d] *= most / l;
        const up = Math.sqrt(1 - Math.min(l, most) ** 2), e = [t[0] * up - r[0], t[1] * up - r[1], t[2] * up - r[2]], q = 1, o = (s * n + j) * 3; for (let d = 0; d < 3; d++) r[d] = t[d] - e[d];
        for (let a = 0; a < 3; a++) this.natural[o + a] = q * (e[0] * F[g + a * 3] + e[1] * F[g + a * 3 + 1] + e[2] * F[g + a * 3 + 2]);
        // what the segment before feels of this bend: r turned back by the turn between the two natural directions
        const a = [F[g], F[g + 1], F[g + 2]], b = e.map((x) => x * q), k = (a[0] + b[0]) * r[0] + (a[1] + b[1]) * r[1] + (a[2] + b[2]) * r[2], m = 1 + a[0] * b[0] + a[1] * b[1] + a[2] * b[2], ar = a[0] * r[0] + a[1] * r[1] + a[2] * r[2], br = b[0] * r[0] + b[1] * r[1] + b[2] * r[2]; void ar;
        for (let d = 0; d < 3; d++) r[d] += 2 * br * a[d] - (k / m) * (a[d] + b[d]); // transpose of the smallest turn a -> b
      }
    }
  }

  /** One step. `H`: 3 x 4 matrix of the head, rest to now, row by row, at the end of the step. */
  step(dt, H) {
    const { n, set, x, v, A, b, frames: F } = this, S = n - 1, m = n - 2, w = 1 / (dt * dt), R = [H[0], H[1], H[2], H[4], H[5], H[6], H[8], H[9], H[10]], D = new Float64Array(6), Q = new Float64Array(9);
    // the frames as they are now, with the head of the last step
    this.carry(x, F, this.head);
    const add = (i, j, k, a00, a01, a02, a10, a11, a12, a20, a21, a22) => { // block of rows i, columns j <= i (points), times k
      if (i < 2) return; const r = (i - 2) * 3;
      if (j < 2) { const d = j * 3; b[r] -= k * (a00 * D[d] + a01 * D[d + 1] + a02 * D[d + 2]); b[r + 1] -= k * (a10 * D[d] + a11 * D[d + 1] + a12 * D[d + 2]); b[r + 2] -= k * (a20 * D[d] + a21 * D[d + 1] + a22 * D[d + 2]); return; }
      const off = (i - j) * 3, p = r * 9; // entry (row, col) sits at row * 9 + row - col
      A[p + off] += k * a00; A[p + 9 + off + 1] += k * a10; A[p + 9 + off] += k * a11; A[p + 18 + off + 2] += k * a20; A[p + 18 + off + 1] += k * a21; A[p + 18 + off] += k * a22;
      if (off) { A[p + off - 1] += k * a01; A[p + off - 2] += k * a02; A[p + 9 + off - 1] += k * a12; }
    };
    for (let s = 0; s < this.count; s++) {
      const base = s * n * 3, h = this.h[s], cb = (set.bend * this.stiff[s]) / (h * h), kb = cb / h, ks = set.stretch / h; A.fill(0); b.fill(0);
      for (let i = 0; i < 2; i++) { const o = base + i * 3, a = this.rest[o], c = this.rest[o + 1], e = this.rest[o + 2]; for (let d = 0; d < 3; d++) D[i * 3 + d] = H[d * 4] * a + H[d * 4 + 1] * c + H[d * 4 + 2] * e + H[d * 4 + 3] - x[o + d]; }
      // weight, inertia, air, the hair around, contact
      for (let i = 2; i < n; i++) {
        const o = base + i * 3, r = (i - 2) * 3, q = s * n + i, mass = i === n - 1 ? h / 2 : h, f = (s * S + i - 1) * 9, tx = F[f], ty = F[f + 1], tz = F[f + 2], rub = set.rub * this.crowd[q], ca = (mass * (set.air + rub)) / dt, cl = (mass * (0.5 * set.air + rub)) / dt - ca;
        // drag towards the air, less of it along the hair
        const ux = this.drift[o] * dt, uy = this.drift[o + 1] * dt, uz = this.drift[o + 2] * dt, ut = tx * ux + ty * uy + tz * uz;
        b[r] += mass * w * dt * v[o] + mass * this.pull[o] + ca * ux + cl * ut * tx; b[r + 1] += mass * w * dt * v[o + 1] + mass * (this.pull[o + 1] - set.gravity) + ca * uy + cl * ut * ty; b[r + 2] += mass * w * dt * v[o + 2] + mass * this.pull[o + 2] + ca * uz + cl * ut * tz;
        const p = r * 9, k = mass * w + ca; A[p] += k + cl * tx * tx; A[p + 9] += k + cl * ty * ty; A[p + 18] += k + cl * tz * tz; A[p + 10] += cl * tx * ty; A[p + 20] += cl * tx * tz; A[p + 19] += cl * ty * tz;
        if (this.held[q] > 0) { // the place under the head where this point was combed to
          const a0 = this.rest[o], a1 = this.rest[o + 1], a2 = this.rest[o + 2], ex = H[0] * a0 + H[1] * a1 + H[2] * a2 + H[3] - x[o], ey = H[4] * a0 + H[5] * a1 + H[6] * a2 + H[7] - x[o + 1], ez = H[8] * a0 + H[9] * a1 + H[10] * a2 + H[11] - x[o + 2], l = Math.hypot(ex, ey, ez), kg = mass * this.held[q] * Math.min(set.grip, set.slipping / Math.max(l, 1e-6));
          b[r] += kg * ex; b[r + 1] += kg * ey; b[r + 2] += kg * ez; A[p] += kg; A[p + 9] += kg; A[p + 18] += kg;
        }
        const c = q * 8; if (this.plane[c + 7]) {
          const P = this.plane, nx = P[c], ny = P[c + 1], nz = P[c + 2], sx = P[c + 4] * dt, sy = P[c + 5] * dt, sz = P[c + 6] * dt, gap = nx * x[o] + ny * x[o + 1] + nz * x[o + 2] - P[c + 3], sn = nx * sx + ny * sy + nz * sz, vn = (nx * v[o] + ny * v[o + 1] + nz * v[o + 2]) * dt, need = this.clear[q];
          if (gap + Math.min(0, vn - sn) < need) {
            const kc = mass * set.contact, deep = Math.min(need - gap, 0.6 * dt) + sn; // what lies deep comes out at 0.6 m/s, not at once
            b[r] += kc * deep * nx; b[r + 1] += kc * deep * ny; b[r + 2] += kc * deep * nz;
            // friction: a drag towards the speed of the skin, as strong as the pressure allows
            const ex = v[o] * dt - sx, ey = v[o + 1] * dt - sy, ez = v[o + 2] * dt - sz, en = ex * nx + ey * ny + ez * nz, slide = Math.hypot(ex - en * nx, ey - en * ny, ez - en * nz), kf = (set.friction * kc * Math.max(0, Math.min(deep, 0.004))) / Math.max(slide, 2e-4), kn = kc - kf;
            b[r] += kf * (sx - sn * nx); b[r + 1] += kf * (sy - sn * ny); b[r + 2] += kf * (sz - sn * nz);
            A[p] += kf + kn * nx * nx; A[p + 9] += kf + kn * ny * ny; A[p + 18] += kf + kn * nz * nz; A[p + 10] += kn * nx * ny; A[p + 20] += kn * nx * nz; A[p + 19] += kn * ny * nz;
          }
        }
      }
      // stretch
      for (let i = 1; i < S; i++) {
        const o = base + i * 3, ex = x[o + 3] - x[o], ey = x[o + 4] - x[o + 1], ez = x[o + 5] - x[o + 2], l = Math.sqrt(ex * ex + ey * ey + ez * ez) || 1e-9, tx = ex / l, ty = ey / l, tz = ez / l, T = ks * (l - h), g = Math.max(0, T / l), a = ks - g;
        const xx = g + a * tx * tx, yy = g + a * ty * ty, zz = g + a * tz * tz, xy = a * tx * ty, xz = a * tx * tz, yz = a * ty * tz;
        add(i, i, 1, xx, xy, xz, xy, yy, yz, xz, yz, zz); add(i + 1, i + 1, 1, xx, xy, xz, xy, yy, yz, xz, yz, zz); add(i + 1, i, -1, xx, xy, xz, xy, yy, yz, xz, yz, zz);
        const r = (i - 1) * 3; b[r] -= T * tx; b[r + 1] -= T * ty; b[r + 2] -= T * tz; if (i > 1) { b[r - 3] += T * tx; b[r - 2] += T * ty; b[r - 1] += T * tz; }
      }
      // bending at point i, between segments i - 1 and i
      for (let i = 1; i < S; i++) {
        const o = base + i * 3, f = (s * S + i - 1) * 9, N = this.natural, d0 = N[o], d1 = N[o + 1], d2 = N[o + 2], ax = F[f], ay = F[f + 1], az = F[f + 2], bx = d0 * ax + d1 * F[f + 3] + d2 * F[f + 6], by = d0 * ay + d1 * F[f + 4] + d2 * F[f + 7], bz = d0 * az + d1 * F[f + 5] + d2 * F[f + 8];
        // Q: smallest turn from a to b
        const cx = ay * bz - az * by, cy = az * bx - ax * bz, cz = ax * by - ay * bx, c = ax * bx + ay * by + az * bz, k = 1 / Math.max(0.05, 1 + c);
        Q[0] = c + k * cx * cx; Q[1] = k * cx * cy - cz; Q[2] = k * cx * cz + cy; Q[3] = k * cx * cy + cz; Q[4] = c + k * cy * cy; Q[5] = k * cy * cz - cx; Q[6] = k * cx * cz - cy; Q[7] = k * cy * cz + cx; Q[8] = c + k * cz * cz;
        const g = f + 9, rx = F[g] - bx, ry = F[g + 1] - by, rz = F[g + 2] - bz, qx = Q[0] * rx + Q[3] * ry + Q[6] * rz, qy = Q[1] * rx + Q[4] * ry + Q[7] * rz, qz = Q[2] * rx + Q[5] * ry + Q[8] * rz, r = (i - 2) * 3;
        b[r + 3] -= cb * rx; b[r + 4] -= cb * ry; b[r + 5] -= cb * rz; if (i > 1) { b[r] += cb * (rx + qx); b[r + 1] += cb * (ry + qy); b[r + 2] += cb * (rz + qz); } if (i > 2) { b[r - 3] -= cb * qx; b[r - 2] -= cb * qy; b[r - 1] -= cb * qz; }
        add(i - 1, i - 1, kb, 1, 0, 0, 0, 1, 0, 0, 0, 1); add(i + 1, i + 1, kb, 1, 0, 0, 0, 1, 0, 0, 0, 1);
        add(i, i, kb, 2 + 2 * Q[0], Q[1] + Q[3], Q[2] + Q[6], Q[1] + Q[3], 2 + 2 * Q[4], Q[5] + Q[7], Q[2] + Q[6], Q[5] + Q[7], 2 + 2 * Q[8]);
        add(i, i - 1, -kb, 1 + Q[0], Q[1], Q[2], Q[3], 1 + Q[4], Q[5], Q[6], Q[7], 1 + Q[8]); add(i + 1, i, -kb, 1 + Q[0], Q[1], Q[2], Q[3], 1 + Q[4], Q[5], Q[6], Q[7], 1 + Q[8]);
        add(i + 1, i - 1, kb, Q[0], Q[1], Q[2], Q[3], Q[4], Q[5], Q[6], Q[7], Q[8]);
      }
      // solve A d = b: Cholesky inside the band
      const M = m * 3;
      for (let r = 0; r < M; r++) { const p = r * 9, from = r > 8 ? r - 8 : 0; for (let c = from; c <= r; c++) { let t = A[p + r - c]; const q = c * 9; for (let k = Math.max(from, c - 8); k < c; k++) t -= A[p + r - k] * A[q + c - k]; A[p + r - c] = c === r ? Math.sqrt(Math.max(t, 1e-9)) : t / A[q]; } let t = b[r]; for (let k = from; k < r; k++) t -= A[p + r - k] * b[k]; b[r] = t / A[p]; }
      for (let r = M - 1; r >= 0; r--) { let t = b[r]; for (let k = r + 1; k <= Math.min(M - 1, r + 8); k++) t -= A[k * 9 + k - r] * b[k]; b[r] = t / A[r * 9]; }
      for (let i = 0; i < 6; i++) { x[base + i] += D[i]; v[base + i] = D[i] / dt; } for (let r = 0; r < M; r++) { x[base + 6 + r] += b[r]; v[base + 6 + r] = b[r] / dt; }
      // a segment that turned far in one step came out too long: shorten it, from the root on, but not through the skin
      for (let i = 2; i < n; i++) {
        const o = base + i * 3, ex = x[o] - x[o - 3], ey = x[o + 1] - x[o - 2], ez = x[o + 2] - x[o - 1], l = Math.sqrt(ex * ex + ey * ey + ez * ez); if (l > 1.004 * h) { const k = (1.004 * h) / l - 1; for (let j = i; j < n; j++) { const q = base + j * 3; x[q] += k * ex; x[q + 1] += k * ey; x[q + 2] += k * ez; v[q] += (k * ex) / dt; v[q + 1] += (k * ey) / dt; v[q + 2] += (k * ez) / dt; } }
        const c = (s * n + i) * 8, P = this.plane; if (P[c + 7]) { const nx = P[c], ny = P[c + 1], nz = P[c + 2], gap = nx * x[o] + ny * x[o + 1] + nz * x[o + 2] - P[c + 3] - dt * (nx * P[c + 4] + ny * P[c + 5] + nz * P[c + 6]), least = Math.min(this.clear[s * n + i], 0) - 0.0005; if (gap < least) { const e = Math.min(least - gap, 1.5 * dt, 0.5 * h); for (let q = o; q < base + n * 3; q += 3) { x[q] += e * nx; x[q + 1] += e * ny; x[q + 2] += e * nz; } const vn = nx * (v[o] - P[c + 4]) + ny * (v[o + 1] - P[c + 5]) + nz * (v[o + 2] - P[c + 6]); if (vn < 0) { v[o] -= vn * nx; v[o + 1] -= vn * ny; v[o + 2] -= vn * nz; } } }
      }
    }
    this.head.set(R); for (let q = 0; q < this.plane.length; q += 8) if (this.plane[q + 7]) this.plane[q + 3] += dt * (this.plane[q] * this.plane[q + 4] + this.plane[q + 1] * this.plane[q + 5] + this.plane[q + 2] * this.plane[q + 6]);
  }
  /** Take the hair along when the head jumps from matrix `A` to `B`. */
  move(A, B) {
    const T = new Float64Array(12); for (let r = 0; r < 3; r++) { for (let c = 0; c < 3; c++) T[r * 4 + c] = B[r * 4] * A[c * 4] + B[r * 4 + 1] * A[c * 4 + 1] + B[r * 4 + 2] * A[c * 4 + 2]; T[r * 4 + 3] = B[r * 4 + 3] - T[r * 4] * A[3] - T[r * 4 + 1] * A[7] - T[r * 4 + 2] * A[11]; }
    for (const [P, w] of [[this.x, 1], [this.v, 0]]) for (let o = 0; o < P.length; o += 3) { const x = P[o], y = P[o + 1], z = P[o + 2]; for (let r = 0; r < 3; r++) P[o + r] = T[r * 4] * x + T[r * 4 + 1] * y + T[r * 4 + 2] * z + w * T[r * 4 + 3]; }
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) this.head[r * 3 + c] = B[r * 4 + c];
  }
  /** Put every strand back into its rest shape under the head `H`. */
  reset(H) { const { x, rest } = this; for (let o = 0; o < x.length; o += 3) for (let d = 0; d < 3; d++) x[o + d] = H[d * 4] * rest[o] + H[d * 4 + 1] * rest[o + 1] + H[d * 4 + 2] * rest[o + 2] + H[d * 4 + 3]; this.v.fill(0); this.head.set([H[0], H[1], H[2], H[4], H[5], H[6], H[8], H[9], H[10]]); }
  /** Largest relative change of length: of single segments, or of `whole` strands. */
  strain(whole = false) { let e = 0; for (let s = 0; s < this.count; s++) { let l = 0; for (let i = 2; i < this.n; i++) { const a = this.length(this.x, s, i); if (whole) l += a; else e = Math.max(e, Math.abs(a / this.h[s] - 1)); } if (whole) e = Math.max(e, Math.abs(l / (this.h[s] * (this.n - 2)) - 1)); } return e; }
}

/** Points with normals that stand for a surface; finds the nearest part of it. */
export class Surface {
  constructor(count, cell = 0.024) { Object.assign(this, { count, cell, P: new Float32Array(count * 3), N: new Float32Array(count * 3), V: new Float32Array(count * 3), pad: new Float32Array(count) }); this.size = 1 << 13; this.start = new Int32Array(this.size + 1); this.item = new Int32Array(count); this.out = new Float64Array(7); }
  key(x, y, z) { return ((Math.imul(x, 73856093) ^ Math.imul(y, 19349663) ^ Math.imul(z, 83492791)) >>> 0) & (this.size - 1); }
  index() {
    const { P, N, V, pad, start, cell, count } = this, k = 1 / cell, h = (this.h ??= new Int32Array(count)), R = (this.row ??= new Float32Array(count * 10)); start.fill(0);
    for (let i = 0; i < count; i++) start[(h[i] = this.key(Math.floor(P[i * 3] * k), Math.floor(P[i * 3 + 1] * k), Math.floor(P[i * 3 + 2] * k)))]++; let s = 0; for (let i = 0; i <= this.size; i++) { s += start[i]; start[i] = s; }
    for (let i = 0; i < count; i++) { const a = --start[h[i]], o = a * 10, p = i * 3; this.item[a] = i; R[o] = P[p]; R[o + 1] = P[p + 1]; R[o + 2] = P[p + 2]; R[o + 3] = N[p]; R[o + 4] = N[p + 1]; R[o + 5] = N[p + 2]; R[o + 6] = V[p]; R[o + 7] = V[p + 1]; R[o + 8] = V[p + 2]; R[o + 9] = pad[i]; }
  }
  /** Fills `out` with the normal, the height above the surface and the speed of the surface; false if nothing is within reach (one cell). */
  near(x, y, z) {
    const { row: R, start, cell, out, size } = this, k = 1 / cell, cx = Math.floor(x * k), cy = Math.floor(y * k), cz = Math.floor(z * k), found = (this.found ??= new Int32Array(4096)), far = (this.far ??= new Float64Array(4096)); let best = cell * cell, n = 0;
    for (let i = -1; i < 2; i++) for (let j = -1; j < 2; j++) for (let l = -1; l < 2; l++) {
      const q = ((Math.imul(cx + i, 73856093) ^ Math.imul(cy + j, 19349663) ^ Math.imul(cz + l, 83492791)) >>> 0) & (size - 1);
      for (let a = start[q] * 10, e = start[q + 1] * 10; a < e; a += 10) { const dx = R[a] - x, dy = R[a + 1] - y, dz = R[a + 2] - z, d = dx * dx + dy * dy + dz * dz; if (d < best) best = d; if (d < best + 4e-4 && n < 4096) { found[n] = a; far[n++] = d; } }
    }
    if (best >= cell * cell) return false; let nx = 0, ny = 0, nz = 0, h = 0, vx = 0, vy = 0, vz = 0, sum = 0; const top = best + 4e-4;
    for (let i = 0; i < n; i++) { if (far[i] > top) continue; const p = found[i], w = Math.exp((best - far[i]) * 1.1e4), a = R[p + 3], b = R[p + 4], c = R[p + 5]; sum += w; nx += w * a; ny += w * b; nz += w * c; h += w * ((x - R[p]) * a + (y - R[p + 1]) * b + (z - R[p + 2]) * c - R[p + 9]); vx += w * R[p + 6]; vy += w * R[p + 7]; vz += w * R[p + 8]; }
    const l = 1 / (Math.sqrt(nx * nx + ny * ny + nz * nz) || 1), t = 1 / sum; out[0] = nx * l; out[1] = ny * l; out[2] = nz * l; out[3] = h * t; out[4] = vx * t; out[5] = vy * t; out[6] = vz * t; return true;
  }
}

/** Speed and crowding of the hair, on a grid. */
class Crowd {
  constructor(cell = 0.024, max = 1 << 17) { this.cell = cell; this.g = new Float32Array(max * 4); this.lo = [0, 0, 0]; this.dim = [1, 1, 1]; }
  /** Spread mass and momentum of all points. */
  gather(X, V, M) {
    const { g, cell } = this, lo = [9e9, 9e9, 9e9], hi = [-9e9, -9e9, -9e9]; for (let i = 0; i < X.length; i++) { const d = i % 3; if (X[i] < lo[d]) lo[d] = X[i]; if (X[i] > hi[d]) hi[d] = X[i]; }
    this.dim = lo.map((x, d) => Math.min(48, Math.ceil((hi[d] - x) / cell) + 3)); this.lo = lo.map((x) => x - cell); g.fill(0, 0, this.dim[0] * this.dim[1] * this.dim[2] * 4);
    for (let i = 0, n = X.length / 3; i < n; i++) this.each(X, i * 3, (c, w) => { w *= M[i]; g[c] += w; g[c + 1] += w * V[i * 3]; g[c + 2] += w * V[i * 3 + 1]; g[c + 3] += w * V[i * 3 + 2]; });
  }
  each(X, o, f) { const { cell, lo, dim } = this, k = 1 / cell, x = (X[o] - lo[0]) * k, y = (X[o + 1] - lo[1]) * k, z = (X[o + 2] - lo[2]) * k, i = Math.min(dim[0] - 2, Math.floor(x)), j = Math.min(dim[1] - 2, Math.floor(y)), l = Math.min(dim[2] - 2, Math.floor(z)), a = x - i, b = y - j, c = z - l; for (let q = 0; q < 8; q++) f((((l + (q & 1)) * dim[1] + j + ((q >> 1) & 1)) * dim[0] + i + (q >> 2)) * 4, (q >> 2 ? a : 1 - a) * ((q >> 1) & 1 ? b : 1 - b) * (q & 1 ? c : 1 - c), q, a, b, c); }
  /** Mass, mean speed and slope of the mass at a point: out[0..6]. */
  read(X, o, out) { const { g, cell } = this; out.fill(0); this.each(X, o, (n, w, q, a, b, c) => { const m = g[n], wx = q >> 2 ? 1 : -1, wy = (q >> 1) & 1 ? 1 : -1, wz = q & 1 ? 1 : -1, A = q >> 2 ? a : 1 - a, B = (q >> 1) & 1 ? b : 1 - b, C = q & 1 ? c : 1 - c; out[0] += w * m; out[1] += w * g[n + 1]; out[2] += w * g[n + 2]; out[3] += w * g[n + 3]; out[4] += (wx * B * C * m) / cell; out[5] += (A * wy * C * m) / cell; out[6] += (A * B * wz * m) / cell; }); if (out[0] > 1e-9) { out[1] /= out[0]; out[2] /= out[0]; out[3] /= out[0]; } }
}

/** Ribbons of a hair mesh: rows of two points each, from root (v = 0) to tip. */
function ribbonsOf(mesh) {
  const uv = mesh.geometry.getAttribute('uv').array, P = mesh.geometry.getAttribute('position').array, out = []; let first = 0;
  for (let i = 1, rows = uv.length / 4; i <= rows; i++) if (i === rows || uv[i * 4 + 1] <= uv[i * 4 - 3]) {
    const n = i - first, c = new Float32Array(n * 3), s = new Float32Array(n); for (let r = 0; r < n; r++) { const o = (first + r) * 6; for (let d = 0; d < 3; d++) c[r * 3 + d] = (P[o + d] + P[o + 3 + d]) / 2; if (r) s[r] = s[r - 1] + Math.hypot(c[r * 3] - c[r * 3 - 3], c[r * 3 + 1] - c[r * 3 - 2], c[r * 3 + 2] - c[r * 3 - 1]); }
    if (n > 1) out.push({ mesh, first, n, c, s, length: s[n - 1] }); first = i;
  }
  return out;
}
/** Point at arc length `a`. */
function along({ c, s, n }, a, out) { let i = 0; while (i < n - 2 && s[i + 1] < a) i++; const t = (a - s[i]) / Math.max(1e-9, s[i + 1] - s[i]); for (let d = 0; d < 3; d++) out[d] = c[i * 3 + d] + (c[i * 3 + 3 + d] - c[i * 3 + d]) * t; return out; }

const HEAD_BONES = /^Bip01_(Head|Neck|Spine1|Spine2|[LR]_Clavicle|[LR]_UpperArm)$/;
/**
 * Dynamic hair for a character of `buildHuman`. Returns { group, update(dt), reset(), strands, stats, wind }.
 * `guides`: simulated strands; `rate`: steps per second; `skin(out, normals)`: gives the present skin (all vertices, metres; returns true if it filled in the normals too) if something other
 * than the skeleton moves it; `over`: points of more clothes, as they lie on the body at rest; `exact`: also keeps every ribbon out of the skin,
 * and looks for the skin at every step: for films.
 */
export function createHairMotion(people, character, { guides = 220, rate = 180, set = HAIR, exact = false, skin = null, over = [], wind = null } = {}) {
  const meshes = (character.hairMeshes ?? []).filter((m) => m.geometry.getAttribute('hairTang')); if (!meshes.length) return null;
  const { rig, faces } = people, human = character.human, rest = character.rest.positions, all = meshes.flatMap(ribbonsOf), long = all.filter((r) => r.length > 0.03), longest = Math.max(...long.map((r) => r.length)), n = Math.min(22, Math.max(6, Math.round(longest / 0.021) + 2));
  // ---- guides: spread as evenly as possible over roots, middles and tips
  const mark = (r) => { const p = [], q = [0, 0, 0]; for (const [t, w] of [[0, 1], [0.5, 0.45], [1, 0.3]]) { along(r, t * r.length, q); p.push(q[0] * w, q[1] * w, q[2] * w); } return p; }, marks = long.map(mark), far = new Float64Array(long.length).fill(1e9), chosen = [];
  for (let next = long.findIndex((r) => r.length > 0.6 * longest); chosen.length < Math.min(guides, long.length); ) { chosen.push(next); let best = -1; for (let i = 0; i < long.length; i++) { let d = 0; for (let k = 0; k < 9; k++) d += (marks[i][k] - marks[next][k]) ** 2; d /= (long[i].length / longest) ** 0.5; if (d < far[i]) far[i] = d; if (best < 0 || far[i] > far[best]) best = i; } next = best; }
  const G = chosen.map((i) => long[i]), R = new Float64Array(G.length * n * 3), q = [0, 0, 0]; G.forEach((g, s) => { for (let i = 0; i < n; i++) { along(g, (g.length * i) / (n - 1), q); R.set(q, (s * n + i) * 3); } });
  const R0 = Float64Array.from(R);
  // ---- the surface that hair lies on
  const lo = [9, 9, 9], hi = [-9, -9, -9]; for (let i = 0; i < R.length; i++) { lo[i % 3] = Math.min(lo[i % 3], R[i]); hi[i % 3] = Math.max(hi[i % 3], R[i]); }
  const wanted = rig.names.map((x, i) => HEAD_BONES.test(rig.names[rig.coarse[i]])), normal = vertexNormals(rest, faces), cells = new Map(), PICK = 0.0085;
  for (let v = 0; v < rig.vertices; v++) { let k = v * 4; for (let i = 1; i < 4; i++) if (rig.skinWeight[v * 4 + i] > rig.skinWeight[k]) k = v * 4 + i; if (!wanted[rig.skinIndex[k]] || rest[v * 3 + 1] < lo[1] - 0.12) continue; const key = [0, 1, 2].map((d) => Math.floor(rest[v * 3 + d] / PICK)), id = (key[0] + 500) * 1e6 + (key[1] + 500) * 1e3 + key[2] + 500, off = [0, 1, 2].reduce((t, d) => t + (rest[v * 3 + d] / PICK - key[d] - 0.5) ** 2, 0), old = cells.get(id); if (!old || off < old[1]) cells.set(id, [v, off]); }
  let use = [...cells.values()].map((x) => x[0]); const at = (v, d) => rest[v * 3 + d], nr = (v, d) => normal[v * 3 + d];
  { const head = use.filter((v) => rest[v * 3 + 1] > human.joints[5][1] - 0.03), hidden = new Set(); for (const v of head) for (const w of head) { const x = at(w, 0) - at(v, 0), y = at(w, 1) - at(v, 1), z = at(w, 2) - at(v, 2), l = Math.hypot(x, y, z); if (l > 0.004 && l < 0.035 && x * nr(v, 0) + y * nr(v, 1) + z * nr(v, 2) > 0.93 * l) { hidden.add(v); break; } } use = use.filter((v) => !hidden.has(v)); } // inside of the mouth, behind the eyes
  const surface = new Surface(use.length), near = new Float32Array(use.length * 3), nn = new Float32Array(use.length * 3); use.forEach((v, i) => { for (let d = 0; d < 3; d++) { near[i * 3 + d] = at(v, d); nn[i * 3 + d] = nr(v, d); } }); surface.P.set(near); surface.N.set(nn);
  for (const P of [...(character.garments ?? []).map((m) => m.userData.atRest ?? m.geometry.getAttribute('position').array), ...over]) { surface.index(); for (let v = 0; v < P.length; v += 3) { if (P[v + 1] < lo[1] - 0.12) continue; let best = -1, d = 0.03 ** 2; const k = 1 / surface.cell, c = [0, 1, 2].map((i) => Math.floor(P[v + i] * k)); for (let a = -1; a < 2; a++) for (let b = -1; b < 2; b++) for (let e = -1; e < 2; e++) { const h = surface.key(c[0] + a, c[1] + b, c[2] + e); for (let i = surface.start[h]; i < surface.start[h + 1]; i++) { const p = surface.item[i] * 3, f = (near[p] - P[v]) ** 2 + (near[p + 1] - P[v + 1]) ** 2 + (near[p + 2] - P[v + 2]) ** 2; if (f < d) { d = f; best = p; } } } if (best >= 0) { const up = (P[v] - near[best]) * nn[best] + (P[v + 1] - near[best + 1]) * nn[best + 1] + (P[v + 2] - near[best + 2]) * nn[best + 2]; surface.pad[best / 3] = Math.max(surface.pad[best / 3], Math.min(0.03, up)); } } }
  surface.index();
  // a style may have been combed through the body: bring its guides out first
  { const wide = Object.assign(new Surface(use.length, 0.06), { P: near, N: nn, pad: surface.pad }); wide.index(); for (let round = 0; round < 6; round++) { for (let s = 0; s < G.length; s++) for (let i = 2; i < n; i++) { const o = (s * n + i) * 3; if (wide.near(R[o], R[o + 1], R[o + 2]) && wide.out[3] < 0.002) { const e = Math.min(0.02, 0.0025 - wide.out[3]); for (let d = 0; d < 3; d++) R[o + d] += e * wide.out[d]; } } if (round < 5) for (let s = 0; s < G.length; s++) for (let i = 2; i < n - 1; i++) { const o = (s * n + i) * 3; for (let d = 0; d < 3; d++) R[o + d] += 0.25 * ((R[o - 3 + d] + R[o + 3 + d]) / 2 - R[o + d]); } } }
  const strands = new Strands(R, G.length, n, { set }), S = n - 1, restF = strands.restFrames;
  const headY = human.joints[5][1] - 0.02; // the skull holds the hair that lies on it, neck and shoulders do not
  for (let i = 0; i < G.length * n; i++) { const o = i * 3; if (surface.near(R[o], R[o + 1], R[o + 2])) { const d = surface.out[3]; const onHead = Math.min(1, Math.max(0, (R[o + 1] - headY - 0.02) / 0.04)); strands.clear[i] = d > 0.001 ? Math.min(0.97 * d, 0.005 + 0.017 * onHead) : d; strands.held[i] = onHead; } }
  // ---- every ribbon hangs on the guides that run beside it
  const B = new Float64Array(9), frameAt = (F, s, u, out) => { const c = Math.max(0, Math.min(S - 1.0001, u - 0.5)), j = Math.floor(c), t = c - j, a = (s * S + j) * 9; for (let i = 0; i < 9; i++) out[i] = F[a + i] + (F[a + 9 + i] - F[a + i]) * t; }; // turns smoothly from one segment to the next
  const rows = all.reduce((t, r) => t + r.n, 0), K = 3, bind = { guide: new Int32Array(rows * K), share: new Float32Array(rows * K), at: new Float32Array(rows * K), off: new Float32Array(rows * K * 3), gap: new Float32Array(rows * K), half: new Float32Array(rows * 3), up: new Float32Array(rows * 6), mesh: new Uint8Array(rows), pair: new Int32Array(rows), end: new Uint8Array(rows) };
  { const p = [0, 0, 0], g_ = [0, 0, 0]; let row = 0;
    const T = 5, sample = (r) => { const a = new Float32Array(T * 3); for (let t = 0; t < T; t++) { along(r, (r.length * t) / (T - 1), p); a.set(p, t * 3); } return a; }, onGuide = G.map((g) => (a) => along(g, Math.min(a, g.length), g_));
    for (const r of all) {
      const a = sample(r), score = G.map((g, s) => { let d = 2 * Math.hypot(a[0] - g.c[0], a[1] - g.c[1], a[2] - g.c[2]); for (let t = 1; t < T; t++) { const w = onGuide[s]((r.length * t) / (T - 1)); d += Math.hypot(a[t * 3] - w[0], a[t * 3 + 1] - w[1], a[t * 3 + 2] - w[2]); } return [d / (T + 1) + 0.25 * Math.max(0, r.length - g.length), s]; }).sort((x, y) => x[0] - y[0]).slice(0, K), w = score.map(([d], i) => (i && score[0][0] < 1e-6 ? 0 : 1 / (d + 0.002) ** 2)), sum = w.reduce((x, y) => x + y, 0), M = r.mesh.geometry, P = M.getAttribute('position').array, N = M.getAttribute('normal').array;
      for (let i = 0; i < r.n; i++, row++) {
        bind.mesh[row] = meshes.indexOf(r.mesh); bind.pair[row] = r.first + i; bind.end[row] = (i ? 0 : 1) | (i === r.n - 1 ? 2 : 0);
        for (let k = 0; k < K; k++) { const s = score[Math.min(k, score.length - 1)][1], h = strands.h[s], u = Math.min(S - 1e-4, r.s[i] / h), j = Math.floor(u), t = u - j, o = (s * n + j) * 3, f = (s * S + j) * 9; bind.guide[row * K + k] = s; bind.share[row * K + k] = k < score.length ? w[k] / sum : 0; bind.at[row * K + k] = u; const e = [0, 1, 2].map((d) => r.c[i * 3 + d] - (R0[o + d] + (R0[o + 3 + d] - R0[o + d]) * t)); frameAt(restF, s, u, B); solve3(B, e, bind.off, (row * K + k) * 3); { const z = (bind.guide[row * K] * n + j) * 3; bind.gap[row * K + k] = Math.hypot(R0[o] - R0[z], R0[o + 1] - R0[z + 1], R0[o + 2] - R0[z + 2]); } if (!k) { const v = (r.first + i) * 6; for (let c = 0; c < 3; c++) { const F = (x, y, z) => x * restF[f + c * 3] + y * restF[f + c * 3 + 1] + z * restF[f + c * 3 + 2]; bind.half[row * 3 + c] = F((P[v + 3] - P[v]) / 2, (P[v + 4] - P[v + 1]) / 2, (P[v + 5] - P[v + 2]) / 2); bind.up[row * 6 + c] = F(N[v], N[v + 1], N[v + 2]); bind.up[row * 6 + 3 + c] = F(N[v + 3], N[v + 4], N[v + 5]); } } }
      }
    } }
  // ---- drawing
  const group = new THREE.Group(); group.name = 'dynamic hair'; group.matrixAutoUpdate = false;
  const drawn = meshes.map((m) => { const g = m.geometry.clone(); for (const k of ['skinIndex', 'skinWeight']) g.deleteAttribute(k); for (const k of ['position', 'normal', 'hairTang']) g.getAttribute(k).setUsage(THREE.DynamicDrawUsage); const d = new THREE.Mesh(g, m.material); Object.assign(d, { name: m.name, castShadow: m.castShadow, receiveShadow: m.receiveShadow, renderOrder: m.renderOrder, frustumCulled: false, customDepthMaterial: m.customDepthMaterial }); m.visible = false; group.add(d); return d; });
  const buffers = drawn.map((d) => ['position', 'normal', 'hairTang'].map((k) => d.geometry.getAttribute(k).array)), centre = new Float32Array(rows * 3);

  // ---- the character now
  const M = new THREE.Matrix4(), bones = new Float64Array(rig.names.length * 12), head = new Float64Array(12), lastHead = new Float64Array(12), before = new Float32Array(use.length * 3), full = skin ? new Float32Array(rest.length) : null, fullN = skin ? new Float32Array(rest.length) : null, HEAD = rig.names.indexOf('Bip01_Head'); let fresh = true, unit = 1;
  function readBones() {
    M.multiplyMatrices(human.byName.Bip01_Head.matrixWorld, human.skeleton.boneInverses[HEAD]); unit = Math.cbrt(M.determinant()); // worlds of the older characters are scaled
    rig.names.forEach((x, i) => { const b = human.byName[x]; if (!b) return; M.multiplyMatrices(b.matrixWorld, human.skeleton.boneInverses[i]); const e = M.elements; for (let r = 0; r < 3; r++) for (let k = 0; k < 4; k++) bones[i * 12 + r * 4 + k] = e[k * 4 + r] / unit; });
    head.set(bones.subarray(HEAD * 12, HEAD * 12 + 12));
  }
  function poseSurface(dt) {
    const { P, N, V } = surface; before.set(P); const own = full && skin(full, fullN) === true; // true: the normals came along
    for (let i = 0; i < use.length; i++) { const v = use[i], x = near[i * 3], y = near[i * 3 + 1], z = near[i * 3 + 2], a = nn[i * 3], b = nn[i * 3 + 1], c = nn[i * 3 + 2]; let px = 0, py = 0, pz = 0, qx = 0, qy = 0, qz = 0; for (let k = v * 4; k < v * 4 + 4; k++) { const w = rig.skinWeight[k]; if (!w) continue; const o = rig.skinIndex[k] * 12; px += w * (bones[o] * x + bones[o + 1] * y + bones[o + 2] * z + bones[o + 3]); py += w * (bones[o + 4] * x + bones[o + 5] * y + bones[o + 6] * z + bones[o + 7]); pz += w * (bones[o + 8] * x + bones[o + 9] * y + bones[o + 10] * z + bones[o + 11]); qx += w * (bones[o] * a + bones[o + 1] * b + bones[o + 2] * c); qy += w * (bones[o + 4] * a + bones[o + 5] * b + bones[o + 6] * c); qz += w * (bones[o + 8] * a + bones[o + 9] * b + bones[o + 10] * c); }
      if (full) { px = full[v * 3]; py = full[v * 3 + 1]; pz = full[v * 3 + 2]; if (own) { qx = fullN[v * 3]; qy = fullN[v * 3 + 1]; qz = fullN[v * 3 + 2]; } } const l = 1 / (Math.sqrt(qx * qx + qy * qy + qz * qz) || 1); P[i * 3] = px; P[i * 3 + 1] = py; P[i * 3 + 2] = pz; N[i * 3] = qx * l; N[i * 3 + 1] = qy * l; N[i * 3 + 2] = qz * l; }
    for (let i = 0; i < V.length; i++) V[i] = fresh ? 0 : (P[i] - before[i]) / dt; surface.index();
  }
  const crowd = new Crowd(), mass = new Float64Array(G.length * n), dense = new Float64Array(G.length * n), out = new Float64Array(7), stats = { guides: G.length, points: n, ribbons: all.length, rows, surface: use.length, deepest: 0, strain: 0, ms: 0 };
  for (let s = 0; s < G.length; s++) for (let i = 0; i < n; i++) mass[s * n + i] = strands.h[s];
  crowd.gather(strands.rest, strands.v, mass); let typical = 0; for (let i = 0; i < mass.length; i++) { crowd.read(strands.rest, i * 3, out); dense[i] = out[0]; typical += out[0] / mass.length; } for (let i = 0; i < mass.length; i++) strands.crowd[i] = Math.min(1, dense[i] / typical);

  function around(time) { // what surrounds every point: other hair, wind, skin
    const { x, v, plane, drift, pull } = strands; crowd.gather(x, v, mass); let deepest = 0; if (stats.bad) stats.bad.length = 0;
    for (let i = 0; i < mass.length; i++) {
      const o = i * 3, c = i * 8; if (i % n < 2) continue; crowd.read(x, o, out); const w = wind ? wind(x[o], x[o + 1], x[o + 2], time) : null, a = set.air, b = set.rub * strands.crowd[i], over = Math.max(0, out[0] / (1.1 * dense[i]) - 1), k = over > 0 ? (-set.push * Math.min(1, over)) / Math.max(out[0], typical) : 0;
      for (let d = 0; d < 3; d++) { drift[o + d] = (a * (w ? w[d] : 0) + b * out[1 + d]) / (a + b); pull[o + d] = k * out[4 + d]; }
      if (surface.near(x[o], x[o + 1], x[o + 2])) { const q = surface.out; plane[c] = q[0]; plane[c + 1] = q[1]; plane[c + 2] = q[2]; plane[c + 3] = q[0] * x[o] + q[1] * x[o + 1] + q[2] * x[o + 2] - q[3]; plane[c + 4] = q[4]; plane[c + 5] = q[5]; plane[c + 6] = q[6]; plane[c + 7] = 1; deepest = Math.min(deepest, q[3] - Math.min(0, strands.clear[i])); if (stats.bad && q[3] - Math.min(0, strands.clear[i]) < -0.002) stats.bad.push([i, q[3], 'at', [x[o], x[o + 1], x[o + 2]].map((e) => e.toFixed(3)).join(' '), 'normal', [q[0], q[1], q[2]].map((e) => e.toFixed(2)).join(' '), 'speed', Math.hypot(v[o], v[o + 1], v[o + 2]).toFixed(2), 'surface', Math.hypot(q[4], q[5], q[6]).toFixed(2), 'clear', strands.clear[i].toFixed(4), 'held', strands.held[i].toFixed(2)]); } else plane[c + 7] = 0;
    }
    stats.deepest = -deepest * 1000;
  }
  const H = new Float64Array(12); let time = 0, fast = 0;
  function simulate(dt) {
    const L = lastHead, far = Math.hypot(head[3] - L[3], head[7] - L[7], head[11] - L[11]), cos = (head[0] * L[0] + head[1] * L[1] + head[2] * L[2] + head[4] * L[4] + head[5] * L[5] + head[6] * L[6] + head[8] * L[8] + head[9] * L[9] + head[10] * L[10] - 1) / 2;
    if (fresh) { strands.reset(head); L.set(head); surface.V.fill(0); fresh = false; }
    else if (cos < Math.cos(25 * dt) || Math.abs(far) > 12 * dt + 0.05) { strands.move(L, head); L.set(head); surface.V.fill(0); } // faster than any neck: a cut. The hair comes along
    const steps = Math.max(1, Math.round(dt * rate)), rounds = exact || fast > 0.5 ? steps : 1, each = steps / rounds, h = dt / steps, { plane } = strands;
    const back = (time) => { for (let c = 0; c < plane.length; c += 8) if (plane[c + 7]) plane[c + 3] -= time * (plane[c] * plane[c + 4] + plane[c + 1] * plane[c + 5] + plane[c + 2] * plane[c + 6]); };
    if (rounds > 1) { surface.end = (surface.end ?? new Float32Array(surface.P.length)); surface.end.set(surface.P); }
    for (let r = 0; r < rounds; r++) {
      if (rounds > 1) { const left = dt - r * each * h; for (let i = 0; i < surface.P.length; i++) surface.P[i] = surface.end[i] - left * surface.V[i]; surface.index(); around(time); }
      else { around(time); back(dt); } // the skin is where it will be at the end of this picture: put the planes back to its start
      for (let s = r * each + 1; s <= (r + 1) * each; s++) { const t = s / steps; for (let i = 0; i < 12; i++) H[i] = L[i] + (head[i] - L[i]) * t; upright(H); strands.step(h, H); }
    }
    if (rounds > 1) { surface.P.set(surface.end); surface.index(); }
    L.set(head); time += dt; fast = 0; for (let i = 0; i < strands.v.length; i += 9) { const e = strands.v; fast = Math.max(fast, e[i] * e[i] + e[i + 1] * e[i + 1] + e[i + 2] * e[i + 2]); } fast = Math.sqrt(fast); // quick hair looks for the skin at every step
  }
  function draw() {
    strands.carry(strands.x, strands.frames, strands.head); const X = strands.x, F = strands.frames, { guide, share, at: where, off, half, up } = bind;
    const { gap } = bind, { plane } = strands;
    for (let r = 0; r < rows; r++) {
      let x = 0, y = 0, z = 0, sum = 0, ax = 0, ay = 0, az = 0, close = 0;
      for (let k = r * K, last = k + K; k < last; k++) {
        let w = share[k]; if (w < 0.02) continue; const s = guide[k], u = where[k], j = Math.floor(u), t = u - j, o = (s * n + j) * 3;
        if (k === r * K) { ax = X[o]; ay = X[o + 1]; az = X[o + 2]; close = s * n + (t > 0.5 ? j + 1 : j); }
        else { const e = X[o] - ax, f = X[o + 1] - ay, g = X[o + 2] - az, away = Math.abs(Math.sqrt(e * e + f * f + g * g) - gap[k]); if (away > 0.012) { w *= 1 - (away - 0.012) / 0.03; if (w < 0.01) continue; } } // guides that part no longer share a ribbon
        const c = Math.max(0, Math.min(S - 1.0001, u - 0.5)), q = Math.floor(c), m = c - q, f = (s * S + q) * 9, l = 1 - m, a = off[k * 3], b = off[k * 3 + 1], d = off[k * 3 + 2]; sum += w;
        x += w * (X[o] + (X[o + 3] - X[o]) * t + a * (F[f] * l + F[f + 9] * m) + b * (F[f + 3] * l + F[f + 12] * m) + d * (F[f + 6] * l + F[f + 15] * m));
        y += w * (X[o + 1] + (X[o + 4] - X[o + 1]) * t + a * (F[f + 1] * l + F[f + 10] * m) + b * (F[f + 4] * l + F[f + 13] * m) + d * (F[f + 7] * l + F[f + 16] * m));
        z += w * (X[o + 2] + (X[o + 5] - X[o + 2]) * t + a * (F[f + 2] * l + F[f + 11] * m) + b * (F[f + 5] * l + F[f + 14] * m) + d * (F[f + 8] * l + F[f + 17] * m));
      }
      x /= sum; y /= sum; z /= sum;
      const c = close * 8; if (!exact && plane[c + 7] && where[r * K] > 1.2 && strands.held[close] < 0.5) { const e = x - X[close * 3], f = y - X[close * 3 + 1], g = z - X[close * 3 + 2], h = plane[c] * x + plane[c + 1] * y + plane[c + 2] * z - plane[c + 3] - 0.0025 + 7 * (e * e + f * f + g * g); if (h < 0) { x -= h * plane[c]; y -= h * plane[c + 1]; z -= h * plane[c + 2]; } } // out of the skin its guide lies on
      centre[r * 3] = x; centre[r * 3 + 1] = y; centre[r * 3 + 2] = z;
    }
    if (exact) for (let r = 0; r < rows; r++) if (!(bind.end[r] & 1) && where[r * K] > 1.2 && surface.near(centre[r * 3], centre[r * 3 + 1], centre[r * 3 + 2]) && surface.out[3] < 0.0015) { const e = 0.0015 - surface.out[3]; for (let d = 0; d < 3; d++) centre[r * 3 + d] += e * surface.out[d]; }
    for (let r = 0; r < rows; r++) {
      const a = bind.end[r] & 1 ? r : r - 1, b = bind.end[r] & 2 ? r : r + 1; let tx = centre[b * 3] - centre[a * 3], ty = centre[b * 3 + 1] - centre[a * 3 + 1], tz = centre[b * 3 + 2] - centre[a * 3 + 2]; const l = 1 / (Math.hypot(tx, ty, tz) || 1); tx *= l; ty *= l; tz *= l;
      const s = guide[r * K], f = (s * S + Math.floor(where[r * K])) * 9, [P, N, T] = buffers[bind.mesh[r]], v = bind.pair[r] * 6, q = bind.pair[r] * 8, turn = (B, o, d) => B[o] * F[f + d] + B[o + 1] * F[f + 3 + d] + B[o + 2] * F[f + 6 + d];
      let hx = turn(half, r * 3, 0), hy = turn(half, r * 3, 1), hz = turn(half, r * 3, 2); const wide = Math.hypot(hx, hy, hz), c = hx * tx + hy * ty + hz * tz; hx -= c * tx; hy -= c * ty; hz -= c * tz; const g = wide / (Math.hypot(hx, hy, hz) || 1); hx *= g; hy *= g; hz *= g;
      P[v] = centre[r * 3] - hx; P[v + 1] = centre[r * 3 + 1] - hy; P[v + 2] = centre[r * 3 + 2] - hz; P[v + 3] = centre[r * 3] + hx; P[v + 4] = centre[r * 3 + 1] + hy; P[v + 5] = centre[r * 3 + 2] + hz;
      for (let d = 0; d < 3; d++) { N[v + d] = turn(up, r * 6, d); N[v + 3 + d] = turn(up, r * 6 + 3, d); } T[q] = T[q + 4] = tx; T[q + 1] = T[q + 5] = ty; T[q + 2] = T[q + 6] = tz;
    }
    for (const d of drawn) for (const k of ['position', 'normal', 'hairTang']) d.geometry.getAttribute(k).needsUpdate = true; group.matrix.makeScale(unit, unit, unit); group.matrixWorldNeedsUpdate = true;
  }
  const hair = { group, strands, surface, stats, bind, centre, get wind() { return wind; }, set wind(f) { wind = f; },
    /** `dt` seconds after the last call. Pose and call at least 30 times per second of motion: at 20 a fast arm throws the hair up. */
    update(dt, { draw: show = true } = {}) { const t0 = performance.now(); dt = Math.min(dt, 0.05); readBones(); poseSurface(dt); if (dt > 0) simulate(dt); const t1 = performance.now(); if (show) draw(); stats.strain = strands.strain(true); stats.ms = t1 - t0; stats.drawMs = performance.now() - t1; return hair; },
    reset() { fresh = true; }, 
    /** Let the hair come to rest in the present pose. */
    settle(seconds = 1.5) { readBones(); poseSurface(1); for (let i = 0; i < surface.V.length; i++) surface.V[i] = 0; for (let t = 0; t < seconds; t += 1 / 60) simulate(1 / 60); draw(); return hair; },
    dispose() { for (const d of drawn) d.geometry.dispose(); for (const m of meshes) m.visible = true; group.removeFromParent(); } };
  return hair;
}
/** out with out[0] B0 + out[1] B1 + out[2] B2 = e; B0..2 the rows of B. */
function solve3(B, e, out, o) { const x = (i, j) => { const a = i * 3, b = j * 3; return [B[a + 1] * B[b + 2] - B[a + 2] * B[b + 1], B[a + 2] * B[b] - B[a] * B[b + 2], B[a] * B[b + 1] - B[a + 1] * B[b]]; }, c = [x(1, 2), x(2, 0), x(0, 1)], det = B[0] * c[0][0] + B[1] * c[0][1] + B[2] * c[0][2]; for (let i = 0; i < 3; i++) out[o + i] = (e[0] * c[i][0] + e[1] * c[i][1] + e[2] * c[i][2]) / det; }
/** Make the turn in a 3 x 4 matrix a clean one again after blending. */
function upright(H) { let l = Math.hypot(H[0], H[4], H[8]); H[0] /= l; H[4] /= l; H[8] /= l; const c = H[0] * H[1] + H[4] * H[5] + H[8] * H[9]; H[1] -= c * H[0]; H[5] -= c * H[4]; H[9] -= c * H[8]; l = Math.hypot(H[1], H[5], H[9]); H[1] /= l; H[5] /= l; H[9] /= l; H[2] = H[4] * H[9] - H[8] * H[5]; H[6] = H[8] * H[1] - H[0] * H[9]; H[10] = H[0] * H[5] - H[4] * H[1]; return H; }
function vertexNormals(P, F) { const N = new Float32Array(P.length); for (let f = 0; f < F.length; f += 3) { const a = F[f] * 3, b = F[f + 1] * 3, c = F[f + 2] * 3, x = P[b] - P[a], y = P[b + 1] - P[a + 1], z = P[b + 2] - P[a + 2], u = P[c] - P[a], v = P[c + 1] - P[a + 1], w = P[c + 2] - P[a + 2], p = y * w - z * v, q = z * u - x * w, r = x * v - y * u; for (const i of [a, b, c]) { N[i] += p; N[i + 1] += q; N[i + 2] += r; } } for (let i = 0; i < N.length; i += 3) { const l = Math.hypot(N[i], N[i + 1], N[i + 2]) || 1; N[i] /= l; N[i + 1] /= l; N[i + 2] /= l; } return N; }
