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
import { RodStep } from './nedo/rods.js';
import { WasmRodRunner, compileHairRodsWasmSync, getCompiledHairRodsWasm, loadHairRodsWasm } from './nedo/rodsWasm.js';
import { BodySdfCollider } from './nedo/sdf.js';
import { attachGpuGuideDeformation } from './hairGpu.js';
import { createHairSimWorker } from './hairWorker.js';
import { getNedoStringNetwork } from './necklaceString.js';

export { BodySdfCollider, WasmRodRunner, compileHairRodsWasmSync, getCompiledHairRodsWasm, loadHairRodsWasm };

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
  grip: 2500, //       1/s^2, how hair that lies on the head is held to its place by the hair beneath,
  slipping: 30, //     m/s^2, up to this pull; beyond it, it slides
});

/** Elastic strands of `n` points. `rest`: count x n x 3, metres; the first two points are held by the head. */
export class Strands {
  constructor(rest, count, n, {
    set = HAIR,
    stiff = null,
    twistStiff = null,
    solver = 'newton',
    iterations = null,
    linear = false,
    useWasm = true,
    gnnNetwork = null,
  } = {}) {
    Object.assign(this, { count, n, set, solver, iterations, linear, useWasm, gnnNetwork });
    this.rest = Float64Array.from(rest); this.x = Float64Array.from(rest); this.v = new Float64Array(rest.length);
    this.h = new Float64Array(count); this.stiff = stiff ? Float64Array.from(stiff) : new Float64Array(count).fill(1);
    this.twistStiff = twistStiff ? Float64Array.from(twistStiff) : null;
    this.frames = new Float64Array(count * (n - 1) * 9); // tangent and two directions across, carried along without twist
    this.restFrames = new Float64Array(this.frames.length);
    this.natural = new Float64Array(count * n * 3); // direction of a segment as the frame of the one before it sees it, unloaded
    this.plane = new Float64Array(count * n * 8); // contact: normal, offset, speed of the surface, 1 if near
    this.clear = new Float64Array(count * n).fill(0.002); // how close the point may come to the skin
    this.drift = new Float64Array(count * n * 3); // speed of the air and hair around, and
    this.airVel = null; // optional unmixed air velocity for quadratic aero drag (defaults to drift when null)
    this.pull = new Float64Array(count * n * 3); // acceleration from crowding
    this.crowd = new Float64Array(count * n); // 0 alone, 1 in full hair
    this.shield = new Float64Array(count * n).fill(1); // 1 exposed outer hair, exp(-kappa * depth) inside volume
    this.held = new Float64Array(count * n); // 1 where the hair lies on the head
    for (let s = 0; s < count; s++) { let l = 0; for (let i = 1; i < n; i++) l += this.length(rest, s, i); this.h[s] = l / (n - 1); }
    const m = Math.max(1, (n - 2) * 3); this.A = new Float64Array(m * 9); this.b = new Float64Array(m); this.head = new Float64Array(9).fill(0); this.head[0] = this.head[4] = this.head[8] = 1;
    this.carry(this.rest, this.restFrames); this.frames.set(this.restFrames);
    this.settle();
  }
  hasActiveTwist() {
    if ((this.set.twist ?? 0) > 0) return true;
    if (!this.twistStiff) return false;
    for (let s = 0; s < this.count; s++) if (this.twistStiff[s] > 0) return true;
    return false;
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

  /**
   * One step. `H`: 3 x 4 matrix of the head, rest to now, row by row, at the end of the step. The step is the minimum of the
   * incremental potential of src/nedo/rods.js, found by its Newton solver (exact, the default) or by Vertex Block Descent
   * (`solver: 'vbd'`, the parallel path); then two guards: no segment longer than 0.4 % over its length, no point through the skin.
   */
  step(dt, H) {
    const wasmMod = getCompiledHairRodsWasm();
    const canWasm = wasmMod && !this.hasActiveTwist()
      && (this.solver === 'wasm' || (this.useWasm !== false && this.solver === 'newton' && (this.iterations ?? 1) === 1));
    if (canWasm) {
      const runner = this.wasmRunner ?? (this.wasmRunner = new WasmRodRunner(this, wasmMod));
      runner.step(dt, H);
      return;
    }

    const { n, x, v, set } = this, R = [H[0], H[1], H[2], H[4], H[5], H[6], H[8], H[9], H[10]];
    const maxSegFactor = 1 + (set.maxSegStrain > 0 ? set.maxSegStrain : 0.004);
    const maxTotStrain = set.maxTotalStrain ?? 0;
    this.carry(x, this.frames, this.head); // the frames as they are now, with the head of the last step
    const model = this.model ?? (this.model = new RodStep(this));
    model.linearize(dt, H);
    if (this.solver === 'vbd') model.vbd(this.iterations ?? 12, { linear: !!this.linear });
    else if (this.solver === 'gnn') model.gnn(this.gnnNetwork ?? getNedoStringNetwork(), { polishIterations: this.iterations ?? 1 });
    else model.newton(this.iterations ?? 1);
    const d = model.d;
    for (let s = 0; s < this.count; s++) {
      const base = s * n * 3, h = this.h[s];
      for (let r = 0; r < n * 3; r++) { x[base + r] += d[base + r]; v[base + r] = d[base + r] / dt; }
      // a segment that turned far in one step came out too long: shorten it, from the root on, but not through the skin
      for (let i = 2; i < n; i++) {
        const o = base + i * 3, ex = x[o] - x[o - 3], ey = x[o + 1] - x[o - 2], ez = x[o + 2] - x[o - 1], l = Math.sqrt(ex * ex + ey * ey + ez * ez);
        if (l > maxSegFactor * h) {
          const k = (maxSegFactor * h) / l - 1;
          for (let j = i; j < n; j++) { const q = base + j * 3; x[q] += k * ex; x[q + 1] += k * ey; x[q + 2] += k * ez; v[q] += (k * ex) / dt; v[q + 1] += (k * ey) / dt; v[q + 2] += (k * ez) / dt; }
        }
        const c = (s * n + i) * 8, P = this.plane;
        if (P[c + 7]) {
          const nx = P[c], ny = P[c + 1], nz = P[c + 2], gap = nx * x[o] + ny * x[o + 1] + nz * x[o + 2] - P[c + 3] - dt * (nx * P[c + 4] + ny * P[c + 5] + nz * P[c + 6]), least = Math.min(this.clear[s * n + i], 0) - 0.0005;
          if (gap < least) {
            const e = Math.min(least - gap, 1.5 * dt, 0.5 * h);
            for (let q = o; q < base + n * 3; q += 3) { x[q] += e * nx; x[q + 1] += e * ny; x[q + 2] += e * nz; }
            const vn = nx * (v[o] - P[c + 4]) + ny * (v[o + 1] - P[c + 5]) + nz * (v[o + 2] - P[c + 6]);
            if (vn < 0) { v[o] -= vn * nx; v[o + 1] -= vn * ny; v[o + 2] -= vn * nz; }
          }
        }
      }
      if (maxTotStrain > 0 && n > 2) {
        let tot = 0; const restTot = h * (n - 2);
        for (let i = 2; i < n; i++) { const o = base + i * 3; tot += Math.hypot(x[o] - x[o - 3], x[o + 1] - x[o - 2], x[o + 2] - x[o - 1]); }
        const hiTot = restTot * (1 + maxTotStrain), loTot = restTot * Math.max(0.2, 1 - maxTotStrain);
        if ((tot > hiTot || tot < loTot) && tot > 1e-12) {
          const scale = (tot > hiTot ? hiTot : loTot) / tot;
          for (let i = 2; i < n; i++) {
            const o = base + i * 3, ex = (x[o] - x[o - 3]) * (scale - 1), ey = (x[o + 1] - x[o - 2]) * (scale - 1), ez = (x[o + 2] - x[o - 1]) * (scale - 1);
            for (let j = i; j < n; j++) { const q = base + j * 3; x[q] += ex; x[q + 1] += ey; x[q + 2] += ez; v[q] += ex / dt; v[q + 1] += ey / dt; v[q + 2] += ez / dt; }
          }
        }
      }
    }
    if (model.der) model.commitTwist(x);
    this.head.set(R);
    for (let q = 0; q < this.plane.length; q += 8) if (this.plane[q + 7]) this.plane[q + 3] += dt * (this.plane[q] * this.plane[q + 4] + this.plane[q + 1] * this.plane[q + 5] + this.plane[q + 2] * this.plane[q + 6]);
  }
  /** Take the hair along when the head jumps from matrix `A` to `B`. */
  move(A, B) {
    const T = new Float64Array(12); for (let r = 0; r < 3; r++) { for (let c = 0; c < 3; c++) T[r * 4 + c] = B[r * 4] * A[c * 4] + B[r * 4 + 1] * A[c * 4 + 1] + B[r * 4 + 2] * A[c * 4 + 2]; T[r * 4 + 3] = B[r * 4 + 3] - T[r * 4] * A[3] - T[r * 4 + 1] * A[7] - T[r * 4 + 2] * A[11]; }
    for (const [P, w] of [[this.x, 1], [this.v, 0]]) for (let o = 0; o < P.length; o += 3) { const x = P[o], y = P[o + 1], z = P[o + 2]; for (let r = 0; r < 3; r++) P[o + r] = T[r * 4] * x + T[r * 4 + 1] * y + T[r * 4 + 2] * z + w * T[r * 4 + 3]; }
    if (this.model?.der) {
      const M = this.model.der.matDir;
      for (let o = 0; o < M.length; o += 3) {
        const x = M[o], y = M[o + 1], z = M[o + 2];
        M[o] = T[0] * x + T[1] * y + T[2] * z;
        M[o + 1] = T[4] * x + T[5] * y + T[6] * z;
        M[o + 2] = T[8] * x + T[9] * y + T[10] * z;
      }
    }
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) this.head[r * 3 + c] = B[r * 4 + c];
  }
  /** Put every strand back into its rest shape under the head `H`. */
  reset(H) {
    const { x, rest } = this;
    for (let o = 0; o < x.length; o += 3) for (let d = 0; d < 3; d++) x[o + d] = H[d * 4] * rest[o] + H[d * 4 + 1] * rest[o + 1] + H[d * 4 + 2] * rest[o + 2] + H[d * 4 + 3];
    this.v.fill(0);
    this.head.set([H[0], H[1], H[2], H[4], H[5], H[6], H[8], H[9], H[10]]);
    if (this.model?.der) {
      this.model.der.initRest(this.restFrames, this.natural);
      const M = this.model.der.matDir;
      for (let o = 0; o < M.length; o += 3) {
        const ax = M[o], ay = M[o + 1], az = M[o + 2];
        M[o] = H[0] * ax + H[1] * ay + H[2] * az;
        M[o + 1] = H[4] * ax + H[5] * ay + H[6] * az;
        M[o + 2] = H[8] * ax + H[9] * ay + H[10] * az;
      }
    }
  }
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
    const { g, cell } = this, lo = [9e9, 9e9, 9e9], hi = [-9e9, -9e9, -9e9];
    for (let i = 0; i < X.length; i += 3) {
      const x0 = X[i], x1 = X[i + 1], x2 = X[i + 2];
      if (x0 < lo[0]) lo[0] = x0; if (x0 > hi[0]) hi[0] = x0;
      if (x1 < lo[1]) lo[1] = x1; if (x1 > hi[1]) hi[1] = x1;
      if (x2 < lo[2]) lo[2] = x2; if (x2 > hi[2]) hi[2] = x2;
    }
    const d0 = Math.min(48, Math.ceil((hi[0] - lo[0]) / cell) + 3);
    const d1 = Math.min(48, Math.ceil((hi[1] - lo[1]) / cell) + 3);
    const d2 = Math.min(48, Math.ceil((hi[2] - lo[2]) / cell) + 3);
    this.dim = [d0, d1, d2];
    const l0 = lo[0] - cell, l1 = lo[1] - cell, l2 = lo[2] - cell;
    this.lo = [l0, l1, l2];
    g.fill(0, 0, d0 * d1 * d2 * 4);
    const k = 1 / cell, d0Max = d0 - 2, d1Max = d1 - 2, d2Max = d2 - 2, sY = d0 * 4, sZ = d1 * sY;
    for (let idx = 0, n = X.length / 3; idx < n; idx++) {
      const o = idx * 3, mi = M[idx], vx = V[o], vy = V[o + 1], vz = V[o + 2];
      const x = (X[o] - l0) * k, y = (X[o + 1] - l1) * k, z = (X[o + 2] - l2) * k;
      const ix = Math.min(d0Max, Math.floor(x)), iy = Math.min(d1Max, Math.floor(y)), iz = Math.min(d2Max, Math.floor(z));
      const a = x - ix, b = y - iy, c = z - iz, oa = 1 - a, ob = 1 - b, oc = 1 - c;
      const base = iz * sZ + iy * sY + ix * 4;
      for (let q = 0; q < 8; q++) {
        const w = (q & 4 ? a : oa) * (q & 2 ? b : ob) * (q & 1 ? c : oc) * mi;
        const off = base + (q & 4 ? 4 : 0) + (q & 2 ? sY : 0) + (q & 1 ? sZ : 0);
        g[off] += w; g[off + 1] += w * vx; g[off + 2] += w * vy; g[off + 3] += w * vz;
      }
    }
  }
  each(X, o, f) { const { cell, lo, dim } = this, k = 1 / cell, x = (X[o] - lo[0]) * k, y = (X[o + 1] - lo[1]) * k, z = (X[o + 2] - lo[2]) * k, i = Math.min(dim[0] - 2, Math.floor(x)), j = Math.min(dim[1] - 2, Math.floor(y)), l = Math.min(dim[2] - 2, Math.floor(z)), a = x - i, b = y - j, c = z - l; for (let q = 0; q < 8; q++) f((((l + (q & 1)) * dim[1] + j + ((q >> 1) & 1)) * dim[0] + i + (q >> 2)) * 4, (q >> 2 ? a : 1 - a) * ((q >> 1) & 1 ? b : 1 - b) * (q & 1 ? c : 1 - c), q, a, b, c); }
  /** Mass, mean speed and slope of the mass at a point: out[0..6]. */
  read(X, o, out) {
    const { g, cell, lo, dim } = this, invC = 1 / cell;
    const d0 = dim[0], d1 = dim[1], d2 = dim[2], sY = d0 * 4, sZ = d1 * sY;
    const x = (X[o] - lo[0]) * invC, y = (X[o + 1] - lo[1]) * invC, z = (X[o + 2] - lo[2]) * invC;
    const ix = Math.min(d0 - 2, Math.floor(x)), iy = Math.min(d1 - 2, Math.floor(y)), iz = Math.min(d2 - 2, Math.floor(z));
    const a = x - ix, b = y - iy, c = z - iz, oa = 1 - a, ob = 1 - b, oc = 1 - c;
    const base = iz * sZ + iy * sY + ix * 4;
    let o0 = 0, o1 = 0, o2 = 0, o3 = 0, o4 = 0, o5 = 0, o6 = 0;
    for (let q = 0; q < 8; q++) {
      const A = q & 4 ? a : oa, B = q & 2 ? b : ob, C = q & 1 ? c : oc, w = A * B * C;
      const n = base + (q & 4 ? 4 : 0) + (q & 2 ? sY : 0) + (q & 1 ? sZ : 0), m = g[n];
      o0 += w * m; o1 += w * g[n + 1]; o2 += w * g[n + 2]; o3 += w * g[n + 3];
      o4 += ((q & 4 ? 1 : -1) * B * C * m) * invC;
      o5 += (A * (q & 2 ? 1 : -1) * C * m) * invC;
      o6 += (A * B * (q & 1 ? 1 : -1) * m) * invC;
    }
    if (o0 > 1e-9) { o1 /= o0; o2 /= o0; o3 /= o0; }
    out[0] = o0; out[1] = o1; out[2] = o2; out[3] = o3; out[4] = o4; out[5] = o5; out[6] = o6;
  }
}

/** Ribbons of a hair mesh: rows of two points each, from root (v = 0) to tip. */
function ribbonsOf(mesh) {
  const P = mesh.geometry.getAttribute('position').array;
  const groups = mesh.geometry.userData?.ribbonGroups ?? null;
  const rowCounts = mesh.geometry.userData?.ribbonRowCounts ?? null;
  const out = [];
  if (rowCounts && rowCounts.length) {
    let first = 0;
    for (let rIdx = 0; rIdx < rowCounts.length; rIdx++) {
      const n = rowCounts[rIdx];
      if (n > 1) {
        const c = new Float32Array(n * 3), s = new Float32Array(n);
        for (let r = 0; r < n; r++) {
          const o = (first + r) * 6;
          c[r * 3] = (P[o] + P[o + 3]) * 0.5;
          c[r * 3 + 1] = (P[o + 1] + P[o + 4]) * 0.5;
          c[r * 3 + 2] = (P[o + 2] + P[o + 5]) * 0.5;
          if (r) s[r] = s[r - 1] + Math.hypot(c[r * 3] - c[r * 3 - 3], c[r * 3 + 1] - c[r * 3 - 2], c[r * 3 + 2] - c[r * 3 - 1]);
        }
        out.push({ mesh, first, n, c, s, length: s[n - 1], group: groups ? groups[rIdx] : 0 });
      }
      first += n;
    }
    return out;
  }
  const uv = mesh.geometry.getAttribute('uv').array;
  let first = 0, rIdx = 0;
  for (let i = 1, rows = uv.length / 4; i <= rows; i++) if (i === rows || uv[i * 4 + 1] <= uv[i * 4 - 3]) {
    const n = i - first, c = new Float32Array(n * 3), s = new Float32Array(n);
    for (let r = 0; r < n; r++) {
      const o = (first + r) * 6;
      for (let d = 0; d < 3; d++) c[r * 3 + d] = (P[o + d] + P[o + 3 + d]) / 2;
      if (r) s[r] = s[r - 1] + Math.hypot(c[r * 3] - c[r * 3 - 3], c[r * 3 + 1] - c[r * 3 - 2], c[r * 3 + 2] - c[r * 3 - 1]);
    }
    const group = groups && rIdx < groups.length ? groups[rIdx] : 0;
    rIdx++;
    if (n > 1) out.push({ mesh, first, n, c, s, length: s[n - 1], group });
    first = i;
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
export function createHairMotion(people, character, {
  guides = 220,
  rate = 180,
  set = HAIR,
  exact = false,
  skin = null,
  over = [],
  hat = null,
  wind = null,
  solver = 'newton',
  useWasm = true,
  useSdf = true,
  gpuDeform = false,
  worker = false,
  maxSubsteps = 12,
} = {}) {
  const meshes = (character.hairMeshes ?? []).filter((m) => m.geometry.getAttribute('hairTang') && !m.userData?.isBeard); if (!meshes.length) return null;
  const { rig, faces } = people, human = character.human, rest = character.rest.positions, all = meshes.flatMap(ribbonsOf);
  if (!all.length) return null;

  const groom = character.hairGroom && !character.hairGroom.empty && character.hairGroom.guides?.count > 0 ? character.hairGroom : null;
  let n, gCount, R, R0, guideStiff = null, guideTwist = null, guideHeld = null, guideGroup = null, guideArcLen = null;

  if (groom) {
    const gg = groom.guides;
    n = gg.points;
    let indices;
    if (guides >= gg.count) {
      indices = Int32Array.from({ length: gg.count }, (_, i) => i);
    } else {
      const byGroup = new Map();
      for (let i = 0; i < gg.count; i++) {
        const grp = gg.group[i];
        if (!byGroup.has(grp)) byGroup.set(grp, []);
        byGroup.get(grp).push(i);
      }
      const picked = [];
      for (const [, list] of byGroup) {
        const share = Math.max(Math.min(3, list.length), Math.round((list.length / gg.count) * guides));
        for (let k = 0; k < share && k < list.length; k++) {
          picked.push(list[Math.min(list.length - 1, Math.floor((k + 0.5) * list.length / share))]);
        }
      }
      indices = Int32Array.from(picked);
    }
    gCount = indices.length;
    R = new Float64Array(gCount * n * 3);
    guideStiff = new Float64Array(gCount);
    guideTwist = new Float64Array(gCount);
    guideHeld = new Float64Array(gCount * n);
    guideGroup = new Uint8Array(gCount);
    guideArcLen = new Float64Array(gCount);
    let anyCurl = false;
    for (let s = 0; s < gCount; s++) {
      const src = indices[s];
      R.set(gg.rest.subarray(src * n * 3, (src + 1) * n * 3), s * n * 3);
      guideStiff[s] = gg.stiff[src];
      guideHeld.set(gg.held.subarray(src * n, (src + 1) * n), s * n);
      guideGroup[s] = gg.group[src];
      if (gg.curlTurns[src] > 0) {
        guideTwist[s] = set.twist ?? (set.bend * 0.68);
        anyCurl = true;
      }
      let len = 0;
      for (let i = 1; i < n; i++) {
        const o = (s * n + i) * 3;
        len += Math.hypot(R[o] - R[o - 3], R[o + 1] - R[o - 2], R[o + 2] - R[o - 1]);
      }
      guideArcLen[s] = len;
    }
    if (!anyCurl) guideTwist = null;
    R0 = Float64Array.from(R);
  } else {
    const long = all.filter((r) => r.length > 0.03);
    if (!long.length) return null;
    const longest = Math.max(...long.map((r) => r.length));
    n = Math.min(22, Math.max(6, Math.round(longest / 0.021) + 2));
    const mark = (r) => { const p = [], q = [0, 0, 0]; for (const [t, w] of [[0, 1], [0.5, 0.45], [1, 0.3]]) { along(r, t * r.length, q); p.push(q[0] * w, q[1] * w, q[2] * w); } return p; }, marks = long.map(mark), far = new Float64Array(long.length).fill(1e9), chosen = [];
    for (let next = long.findIndex((r) => r.length > 0.6 * longest); chosen.length < Math.min(guides, long.length); ) { chosen.push(next); let best = -1; for (let i = 0; i < long.length; i++) { let d = 0; for (let k = 0; k < 9; k++) d += (marks[i][k] - marks[next][k]) ** 2; d /= (long[i].length / longest) ** 0.5; if (d < far[i]) far[i] = d; if (best < 0 || far[i] > far[best]) best = i; } next = best; }
    const G = chosen.map((i) => long[i]);
    gCount = G.length;
    R = new Float64Array(gCount * n * 3);
    guideGroup = new Uint8Array(gCount);
    guideArcLen = new Float64Array(gCount);
    const q = [0, 0, 0];
    G.forEach((g, s) => {
      guideGroup[s] = g.group ?? 0;
      guideArcLen[s] = g.length;
      for (let i = 0; i < n; i++) { along(g, (g.length * i) / (n - 1), q); R.set(q, (s * n + i) * 3); }
    });
    R0 = Float64Array.from(R);
  }

  // ---- the surface that hair lies on (per-bone 3D SDF for real-time; point-hash Surface for exact/custom skin deformers)
  const useFastSdf = useSdf && !exact && !skin;
  let surface = null, sdfCollider = null, use = [], near = null, nn = null;
  if (useFastSdf) {
    sdfCollider = new BodySdfCollider(people, character, { over, hat });
    surface = sdfCollider;
    for (let round = 0; round < 2; round++) {
      for (let s = 0; s < gCount; s++) {
        for (let i = 2; i < n; i++) {
          const o = (s * n + i) * 3;
          if (sdfCollider.near(R[o], R[o + 1], R[o + 2]) && sdfCollider.out[3] < 0.002) {
            const e = Math.min(0.02, 0.0025 - sdfCollider.out[3]);
            for (let d = 0; d < 3; d++) R[o + d] += e * sdfCollider.out[d];
          }
        }
      }
    }
  } else {
    const lo = [9, 9, 9], hi = [-9, -9, -9]; for (let i = 0; i < R.length; i++) { lo[i % 3] = Math.min(lo[i % 3], R[i]); hi[i % 3] = Math.max(hi[i % 3], R[i]); }
    const wanted = rig.names.map((x, i) => HEAD_BONES.test(rig.names[rig.coarse[i]])), normal = vertexNormals(rest, faces), cells = new Map(), PICK = 0.0085;
    for (let v = 0; v < rig.vertices; v++) { let k = v * 4; for (let i = 1; i < 4; i++) if (rig.skinWeight[v * 4 + i] > rig.skinWeight[k]) k = v * 4 + i; if (!wanted[rig.skinIndex[k]] || rest[v * 3 + 1] < lo[1] - 0.12) continue; const key = [0, 1, 2].map((d) => Math.floor(rest[v * 3 + d] / PICK)), id = (key[0] + 500) * 1e6 + (key[1] + 500) * 1e3 + key[2] + 500, off = [0, 1, 2].reduce((t, d) => t + (rest[v * 3 + d] / PICK - key[d] - 0.5) ** 2, 0), old = cells.get(id); if (!old || off < old[1]) cells.set(id, [v, off]); }
    use = [...cells.values()].map((x) => x[0]); const at = (v, d) => rest[v * 3 + d], nr = (v, d) => normal[v * 3 + d];
    {
      const headV = use.filter((v) => rest[v * 3 + 1] > human.joints[5][1] - 0.03), hidden = new Set();
      const invHc = 1 / 0.035, hGrid = new Map();
      for (let i = 0; i < headV.length; i++) {
        const w = headV[i], w3 = w * 3;
        const hk = (Math.floor(rest[w3] * invHc) + 512) * 1048576 + (Math.floor(rest[w3 + 1] * invHc) + 512) * 1024 + (Math.floor(rest[w3 + 2] * invHc) + 512);
        const list = hGrid.get(hk);
        if (list) list.push(w); else hGrid.set(hk, [w]);
      }
      for (let i = 0; i < headV.length; i++) {
        const v = headV[i], v3 = v * 3, vx = rest[v3], vy = rest[v3 + 1], vz = rest[v3 + 2];
        const nx = nr(v, 0), ny = nr(v, 1), nz = nr(v, 2);
        const cx = Math.floor(vx * invHc) + 512, cy = Math.floor(vy * invHc) + 512, cz = Math.floor(vz * invHc) + 512;
        let isHid = false;
        for (let dx = -1; dx <= 1 && !isHid; dx++) {
          const kx = (cx + dx) * 1048576;
          for (let dy = -1; dy <= 1 && !isHid; dy++) {
            const kxy = kx + (cy + dy) * 1024;
            for (let dz = -1; dz <= 1; dz++) {
              const list = hGrid.get(kxy + cz + dz);
              if (!list) continue;
              for (let m = 0; m < list.length; m++) {
                const w3 = list[m] * 3, ex = rest[w3] - vx, ey = rest[w3 + 1] - vy, ez = rest[w3 + 2] - vz;
                const l2 = ex * ex + ey * ey + ez * ez;
                if (l2 <= 1.6e-5 || l2 >= 0.001225) continue;
                const dp = ex * nx + ey * ny + ez * nz;
                if (dp > 0 && dp * dp > 0.8649 * l2) { hidden.add(v); isHid = true; break; }
              }
              if (isHid) break;
            }
          }
        }
      }
      use = use.filter((v) => !hidden.has(v));
    }
    surface = new Surface(use.length); near = new Float32Array(use.length * 3); nn = new Float32Array(use.length * 3); use.forEach((v, i) => { for (let d = 0; d < 3; d++) { near[i * 3 + d] = at(v, d); nn[i * 3 + d] = nr(v, d); } }); surface.P.set(near); surface.N.set(nn);
    for (const P of [...(character.garments ?? []).map((m) => m.userData.atRest ?? m.geometry.getAttribute('position').array), ...over]) { surface.index(); for (let v = 0; v < P.length; v += 3) { if (P[v + 1] < lo[1] - 0.12) continue; let best = -1, d = 0.03 ** 2; const k = 1 / surface.cell, c = [0, 1, 2].map((i) => Math.floor(P[v + i] * k)); for (let a = -1; a < 2; a++) for (let b = -1; b < 2; b++) for (let e = -1; e < 2; e++) { const h = surface.key(c[0] + a, c[1] + b, c[2] + e); for (let i = surface.start[h]; i < surface.start[h + 1]; i++) { const p = surface.item[i] * 3, f = (near[p] - P[v]) ** 2 + (near[p + 1] - P[v + 1]) ** 2 + (near[p + 2] - P[v + 2]) ** 2; if (f < d) { d = f; best = p; } } } if (best >= 0) { const up = (P[v] - near[best]) * nn[best] + (P[v + 1] - near[best + 1]) * nn[best + 1] + (P[v + 2] - near[best + 2]) * nn[best + 2]; surface.pad[best / 3] = Math.max(surface.pad[best / 3], Math.min(0.03, up)); } } }
    surface.index();
    { const wide = Object.assign(new Surface(use.length, 0.06), { P: near, N: nn, pad: surface.pad }); wide.index();
      const rounds = groom ? 2 : 6;
      for (let round = 0; round < rounds; round++) {
        for (let s = 0; s < gCount; s++) for (let i = 2; i < n; i++) { const o = (s * n + i) * 3; if (wide.near(R[o], R[o + 1], R[o + 2]) && wide.out[3] < 0.002) { const e = Math.min(0.02, 0.0025 - wide.out[3]); for (let d = 0; d < 3; d++) R[o + d] += e * wide.out[d]; } }
        if (!groom && round < rounds - 1) for (let s = 0; s < gCount; s++) for (let i = 2; i < n - 1; i++) { const o = (s * n + i) * 3; for (let d = 0; d < 3; d++) R[o + d] += 0.25 * ((R[o - 3 + d] + R[o + 3 + d]) / 2 - R[o + d]); }
      }
    }
  }
  const motionSet = {
    ...set,
    aero: set.aero !== undefined ? set.aero : 0.42,
    aeroTangential: set.aeroTangential !== undefined ? set.aeroTangential : 0.08,
    maxTotalStrain: set.maxTotalStrain !== undefined ? set.maxTotalStrain : 0.008,
    // Friction inside the hair, seconds. A step damps by its own length; without this, hair that is stepped finer (fast heads, slow motion,
    // quick screens) would swing with next to no damping and fly apart.
    loss: set.loss !== undefined ? set.loss : 1 / Math.min(rate, 240),
  };
  const strands = new Strands(R, gCount, n, { set: motionSet, stiff: guideStiff, twistStiff: guideTwist, solver, useWasm }), S = n - 1, restF = strands.restFrames;
  strands.airVel = new Float64Array(gCount * n * 3);
  const headY = human.joints[5][1] - 0.02; // the skull holds the hair that lies on it, neck and shoulders do not
  for (let i = 0; i < gCount * n; i++) {
    const o = i * 3;
    const onHead = guideHeld ? guideHeld[i] : Math.min(1, Math.max(0, (R[o + 1] - headY - 0.02) / 0.04));
    strands.held[i] = onHead;
    if (surface.near(R[o], R[o + 1], R[o + 2])) {
      const d = surface.out[3];
      strands.clear[i] = d > 0.001 ? Math.min(0.97 * d, 0.005 + 0.017 * onHead) : d;
    }
  }
  // ---- every ribbon hangs on the guides that run beside it (within the same groom group: scalp vs tail vs bun)
  const B = new Float64Array(9), frameAt = (F, s, u, out) => { const c = Math.max(0, Math.min(S - 1.0001, u - 0.5)), j = Math.floor(c), t = c - j, a = (s * S + j) * 9; for (let i = 0; i < 9; i++) out[i] = F[a + i] + (F[a + 9 + i] - F[a + i]) * t; };
  const rows = all.reduce((t, r) => t + r.n, 0), K = 3, bind = { guide: new Int32Array(rows * K), share: new Float32Array(rows * K), at: new Float32Array(rows * K), off: new Float32Array(rows * K * 3), gap: new Float32Array(rows * K), half: new Float32Array(rows * 3), up: new Float32Array(rows * 6), mesh: new Uint8Array(rows), pair: new Int32Array(rows), end: new Uint8Array(rows) };
  { const p = [0, 0, 0], T = 5, rSample = new Float32Array(T * 3);
    const guideByGroup = new Map();
    for (let s = 0; s < gCount; s++) {
      const grp = guideGroup[s];
      if (!guideByGroup.has(grp)) guideByGroup.set(grp, []);
      guideByGroup.get(grp).push(s);
    }
    const allGuideIdx = Array.from({ length: gCount }, (_, s) => s);
    const bestS = new Int32Array(K), bestD = new Float64Array(K), w = new Float64Array(K);
    const sampleGuideAt = (s, arc, outPt) => {
      const h = strands.h[s] || 1e-6;
      const u = Math.max(0, Math.min(S, arc / h));
      const j = Math.min(S - 1, Math.floor(u)), t = u - j, o = (s * n + j) * 3;
      outPt[0] = R0[o] + (R0[o + 3] - R0[o]) * t;
      outPt[1] = R0[o + 1] + (R0[o + 4] - R0[o + 1]) * t;
      outPt[2] = R0[o + 2] + (R0[o + 5] - R0[o + 2]) * t;
    };
    const gPt = [0, 0, 0], e = [0, 0, 0];
    let row = 0;
    for (const r of all) {
      for (let t = 0; t < T; t++) { along(r, (r.length * t) / (T - 1), p); rSample[t * 3] = p[0]; rSample[t * 3 + 1] = p[1]; rSample[t * 3 + 2] = p[2]; }
      const pool = guideByGroup.get(r.group) ?? allGuideIdx;
      const kUse = Math.min(K, pool.length);
      bestD.fill(1e18); bestS.fill(pool[0] ?? 0);
      for (let pi = 0; pi < pool.length; pi++) {
        const s = pool[pi], gBase = s * n * 3, gLen = guideArcLen[s];
        let d = 2 * Math.hypot(rSample[0] - R0[gBase], rSample[1] - R0[gBase + 1], rSample[2] - R0[gBase + 2]);
        for (let t = 1; t < T; t++) {
          sampleGuideAt(s, Math.min((r.length * t) / (T - 1), gLen), gPt);
          d += Math.hypot(rSample[t * 3] - gPt[0], rSample[t * 3 + 1] - gPt[1], rSample[t * 3 + 2] - gPt[2]);
        }
        const sc = d / (T + 1) + 0.25 * Math.max(0, r.length - gLen);
        if (sc < bestD[kUse - 1]) {
          let ins = kUse - 1;
          while (ins > 0 && sc < bestD[ins - 1]) { bestD[ins] = bestD[ins - 1]; bestS[ins] = bestS[ins - 1]; ins--; }
          bestD[ins] = sc; bestS[ins] = s;
        }
      }
      let sum = 0;
      for (let k = 0; k < K; k++) {
        if (k >= kUse || (k > 0 && bestD[0] < 1e-6)) w[k] = 0;
        else { w[k] = 1 / (bestD[k] + 0.002) ** 2; sum += w[k]; }
      }
      sum = sum || 1;
      const M = r.mesh.geometry, P = M.getAttribute('position').array, N = M.getAttribute('normal').array;
      const meshIdx = meshes.indexOf(r.mesh);
      for (let i = 0; i < r.n; i++, row++) {
        bind.mesh[row] = meshIdx; bind.pair[row] = r.first + i; bind.end[row] = (i ? 0 : 1) | (i === r.n - 1 ? 2 : 0);
        for (let k = 0; k < K; k++) {
          const s = bestS[Math.min(k, kUse - 1)], h = strands.h[s], u = Math.min(S - 1e-4, r.s[i] / h), j = Math.floor(u), t = u - j, o = (s * n + j) * 3, f = (s * S + j) * 9;
          bind.guide[row * K + k] = s; bind.share[row * K + k] = w[k] / sum; bind.at[row * K + k] = u;
          e[0] = r.c[i * 3] - (R0[o] + (R0[o + 3] - R0[o]) * t);
          e[1] = r.c[i * 3 + 1] - (R0[o + 1] + (R0[o + 4] - R0[o + 1]) * t);
          e[2] = r.c[i * 3 + 2] - (R0[o + 2] + (R0[o + 5] - R0[o + 2]) * t);
          frameAt(restF, s, u, B); solve3(B, e, bind.off, (row * K + k) * 3);
          const z = (bind.guide[row * K] * n + j) * 3;
          bind.gap[row * K + k] = Math.hypot(R0[o] - R0[z], R0[o + 1] - R0[z + 1], R0[o + 2] - R0[z + 2]);
          if (!k) {
            const v = (r.first + i) * 6;
            for (let c = 0; c < 3; c++) {
              const F = (x, y, z_) => x * restF[f + c * 3] + y * restF[f + c * 3 + 1] + z_ * restF[f + c * 3 + 2];
              bind.half[row * 3 + c] = F((P[v + 3] - P[v]) / 2, (P[v + 4] - P[v + 1]) / 2, (P[v + 5] - P[v + 2]) / 2);
              bind.up[row * 6 + c] = F(N[v], N[v + 1], N[v + 2]);
              bind.up[row * 6 + 3 + c] = F(N[v + 3], N[v + 4], N[v + 5]);
            }
          }
        }
      }
    }
  }
  // ---- drawing (CPU ribbon expansion or zero-upload GPU guide-texture deformation)
  const group = new THREE.Group(); group.name = 'dynamic hair'; group.matrixAutoUpdate = false;
  const drawn = meshes.map((m) => {
    const g = m.geometry.clone();
    for (const k of ['skinIndex', 'skinWeight']) g.deleteAttribute(k);
    if (!gpuDeform) {
      for (const k of ['position', 'normal', 'hairTang']) g.getAttribute(k).setUsage(THREE.DynamicDrawUsage);
    }
    const d = new THREE.Mesh(g, m.material);
    Object.assign(d, { name: m.name, castShadow: m.castShadow, receiveShadow: m.receiveShadow, renderOrder: m.renderOrder, frustumCulled: false, customDepthMaterial: m.customDepthMaterial });
    m.visible = false;
    group.add(d);
    return d;
  });
  const buffers = drawn.map((d) => ['position', 'normal', 'hairTang'].map((k) => d.geometry.getAttribute(k).array)), centre = new Float32Array(rows * 3);
  const gpuDeformer = gpuDeform ? attachGpuGuideDeformation(drawn, bind, strands) : null;
  const simWorker = worker ? createHairSimWorker(strands) : null;
  if (sdfCollider && wind && typeof wind.attachCollider === 'function' && !wind.collider) {
    wind.attachCollider(sdfCollider);
  }

  // ---- the character now (with 3-frame bone history for C^1 cubic/Hermite sub-step interpolation)
  const M = new THREE.Matrix4(), bones = new Float64Array(rig.names.length * 12), prevBones = new Float64Array(rig.names.length * 12), prev2Bones = new Float64Array(rig.names.length * 12);
  const head = new Float64Array(12), lastHead = new Float64Array(12), prev2Head = new Float64Array(12);
  const before = sdfCollider ? null : new Float32Array(use.length * 3), full = skin ? new Float32Array(rest.length) : null, fullN = skin ? new Float32Array(rest.length) : null, HEAD = rig.names.indexOf('Bip01_Head');
  let fresh = true, hasPrev2 = false, unit = 1, paused = false, timeScale = 1.0, prevHeadVel = [0, 0, 0], prevDt = 0;

  function readBones() {
    M.multiplyMatrices(human.byName.Bip01_Head.matrixWorld, human.skeleton.boneInverses[HEAD]); unit = Math.cbrt(M.determinant()) || 1;
    rig.names.forEach((x, i) => { const b = human.byName[x]; if (!b) return; M.multiplyMatrices(b.matrixWorld, human.skeleton.boneInverses[i]); const e = M.elements; for (let r = 0; r < 3; r++) for (let k = 0; k < 4; k++) bones[i * 12 + r * 4 + k] = e[k * 4 + r] / unit; });
    head.set(bones.subarray(HEAD * 12, HEAD * 12 + 12));
  }
  function poseSurface(dt) {
    if (sdfCollider) {
      sdfCollider.updateBones(bones, dt, fresh);
      return;
    }
    const { P, N, V } = surface; before.set(P); const own = full && skin(full, fullN) === true;
    for (let i = 0; i < use.length; i++) { const v = use[i], x = near[i * 3], y = near[i * 3 + 1], z = near[i * 3 + 2], a = nn[i * 3], b = nn[i * 3 + 1], c = nn[i * 3 + 2]; let px = 0, py = 0, pz = 0, qx = 0, qy = 0, qz = 0; for (let k = v * 4; k < v * 4 + 4; k++) { const w = rig.skinWeight[k]; if (!w) continue; const o = rig.skinIndex[k] * 12; px += w * (bones[o] * x + bones[o + 1] * y + bones[o + 2] * z + bones[o + 3]); py += w * (bones[o + 4] * x + bones[o + 5] * y + bones[o + 6] * z + bones[o + 7]); pz += w * (bones[o + 8] * x + bones[o + 9] * y + bones[o + 10] * z + bones[o + 11]); qx += w * (bones[o] * a + bones[o + 1] * b + bones[o + 2] * c); qy += w * (bones[o + 4] * a + bones[o + 5] * b + bones[o + 6] * c); qz += w * (bones[o + 8] * a + bones[o + 9] * b + bones[o + 10] * c); }
      if (full) { px = full[v * 3]; py = full[v * 3 + 1]; pz = full[v * 3 + 2]; if (own) { qx = fullN[v * 3]; qy = fullN[v * 3 + 1]; qz = fullN[v * 3 + 2]; } } const l = 1 / (Math.sqrt(qx * qx + qy * qy + qz * qz) || 1); P[i * 3] = px; P[i * 3 + 1] = py; P[i * 3 + 2] = pz; N[i * 3] = qx * l; N[i * 3 + 1] = qy * l; N[i * 3 + 2] = qz * l; }
    for (let i = 0; i < V.length; i++) V[i] = fresh ? 0 : (P[i] - before[i]) / dt; surface.index();
  }
  const crowd = new Crowd(), mass = new Float64Array(gCount * n), dense = new Float64Array(gCount * n), out = new Float64Array(7);
  const stats = {
    guides: gCount, points: n, ribbons: all.length, rows, surface: sdfCollider ? sdfCollider.count : use.length,
    collider: sdfCollider ? 'sdf' : 'surface', gpuDeform: !!gpuDeformer, worker: !!simWorker,
    deepest: 0, strain: 0, ms: 0, drawMs: 0, substeps: 0, adaptiveBoosts: 0, strainClamps: 0, velocityClamps: 0, cuts: 0,
  };
  for (let s = 0; s < gCount; s++) for (let i = 0; i < n; i++) mass[s * n + i] = strands.h[s];
  crowd.gather(strands.rest, strands.v, mass); let typical = 0; for (let i = 0; i < mass.length; i++) { crowd.read(strands.rest, i * 3, out); dense[i] = out[0]; typical += out[0] / mass.length; } for (let i = 0; i < mass.length; i++) strands.crowd[i] = Math.min(1, dense[i] / typical);
  const windOut = [0, 0, 0], lastWindSample = [0, 0, 0];

  function around(time) { // what surrounds every point: other hair, wind, skin
    const { x, v, plane, drift, pull } = strands; crowd.gather(x, v, mass); let deepest = 0; if (stats.bad) stats.bad.length = 0;
    const isWindField = wind && typeof wind.sample === 'function';
    if (isWindField && typeof wind.computeHairShielding === 'function') {
      wind.computeHairShielding(crowd, x, strands.shield, time);
    } else {
      strands.shield.fill(1);
    }
    lastWindSample[0] = lastWindSample[1] = lastWindSample[2] = 0;
    let windCount = 0;
    for (let i = 0; i < mass.length; i++) {
      const o = i * 3, c = i * 8; if (i % n < 2) continue; crowd.read(x, o, out);
      const w = wind ? (isWindField ? wind.sample(x[o], x[o + 1], x[o + 2], time, windOut) : wind(x[o], x[o + 1], x[o + 2], time)) : null;
      if (w) { lastWindSample[0] += w[0]; lastWindSample[1] += w[1]; lastWindSample[2] += w[2]; windCount++; }
      const sh = strands.shield[i];
      const a = set.air, b = set.rub * strands.crowd[i], over = Math.max(0, out[0] / (1.1 * dense[i]) - 1), k = over > 0 ? (-set.push * Math.min(1, over)) / Math.max(out[0], typical) : 0;
      for (let d = 0; d < 3; d++) {
        const wd = w ? w[d] : 0;
        strands.airVel[o + d] = wd;
        drift[o + d] = (a * wd * sh + b * out[1 + d]) / (a + b);
        pull[o + d] = k * out[4 + d];
      }
      if (surface.near(x[o], x[o + 1], x[o + 2])) { const q = surface.out; plane[c] = q[0]; plane[c + 1] = q[1]; plane[c + 2] = q[2]; plane[c + 3] = q[0] * x[o] + q[1] * x[o + 1] + q[2] * x[o + 2] - q[3]; plane[c + 4] = q[4]; plane[c + 5] = q[5]; plane[c + 6] = q[6]; plane[c + 7] = 1; deepest = Math.min(deepest, q[3] - Math.min(0, strands.clear[i])); if (stats.bad && q[3] - Math.min(0, strands.clear[i]) < -0.002) stats.bad.push([i, q[3], 'at', [x[o], x[o + 1], x[o + 2]].map((e) => e.toFixed(3)).join(' '), 'normal', [q[0], q[1], q[2]].map((e) => e.toFixed(2)).join(' '), 'speed', Math.hypot(v[o], v[o + 1], v[o + 2]).toFixed(2), 'surface', Math.hypot(q[4], q[5], q[6]).toFixed(2), 'clear', strands.clear[i].toFixed(4), 'held', strands.held[i].toFixed(2)]); } else plane[c + 7] = 0;
    }
    if (windCount > 0) { lastWindSample[0] /= windCount; lastWindSample[1] /= windCount; lastWindSample[2] /= windCount; }
    stats.deepest = -deepest * 1000;
  }

  /** The head at `t` (0..1) of a step of `dt` seconds: Catmull-Rom through the last three poses, which may lie unevenly in time; linear on frame 1. */
  function interpHeadAt(t, outH, dt) {
    if (!hasPrev2) {
      for (let i = 0; i < 12; i++) outH[i] = lastHead[i] + (head[i] - lastHead[i]) * t;
    } else {
      const t2 = t * t, t3 = t2 * t;
      const h00 = 2 * t3 - 3 * t2 + 1;
      const h10 = t3 - 2 * t2 + t;
      const h01 = -2 * t3 + 3 * t2;
      const h11 = t3 - t2;
      const now = prevDt / (prevDt + dt), ago = (dt / (prevDt + dt)) * (dt / prevDt); // how much of the speed at the start each of the two steps tells
      for (let i = 0; i < 12; i++) {
        const m1 = head[i] - lastHead[i];
        const m0 = now * m1 + ago * (lastHead[i] - prev2Head[i]);
        outH[i] = h00 * lastHead[i] + h10 * m0 + h01 * head[i] + h11 * m1;
      }
    }
    return upright(outH);
  }

  const H = new Float64Array(12), sweptPos = [0, 0, 0], sweptVel = [0, 0, 0], turned = [0, 0, 0], prevStepX = new Float64Array(gCount * n * 3);
  let time = 0, fast = 0;

  function simulate(dt) {
    const L = lastHead, far = Math.hypot(head[3] - L[3], head[7] - L[7], head[11] - L[11]);
    const cos = Math.max(-1, Math.min(1, (head[0] * L[0] + head[1] * L[1] + head[2] * L[2] + head[4] * L[4] + head[5] * L[5] + head[6] * L[6] + head[8] * L[8] + head[9] * L[9] + head[10] * L[10] - 1) / 2));
    if (fresh) {
      strands.reset(head);
      L.set(head); prev2Head.set(head);
      prevBones.set(bones); prev2Bones.set(bones);
      prevHeadVel = [0, 0, 0];
      if (!sdfCollider) surface.V.fill(0);
      fresh = false; hasPrev2 = false;
    } else if (cos < Math.cos(25 * dt) || Math.abs(far) > 12 * dt + 0.05) {
      strands.move(L, head);
      L.set(head); prev2Head.set(head);
      prevBones.set(bones); prev2Bones.set(bones);
      prevHeadVel = [0, 0, 0];
      if (!sdfCollider) surface.V.fill(0);
      hasPrev2 = false;
      stats.cuts++;
      if (simWorker) simWorker.reset();
    }

    const headVel = [(head[3] - L[3]) / dt, (head[7] - L[7]) / dt, (head[11] - L[11]) / dt];
    const headSpeed = Math.hypot(headVel[0], headVel[1], headVel[2]);
    const headAccel = Math.hypot(headVel[0] - prevHeadVel[0], headVel[1] - prevHeadVel[1], headVel[2] - prevHeadVel[2]) / (hasPrev2 ? 0.5 * (dt + prevDt) : dt);
    const omega = Math.acos(cos) / dt;
    prevHeadVel = headVel;

    if (wind && typeof wind.setCharacterVelocity === 'function') {
      wind.setCharacterVelocity(headVel[0], headVel[1], headVel[2]);
    }

    const baseSteps = Math.max(1, Math.round(dt * rate));
    const motionFactor = Math.max(1, omega / 4.8, headAccel / 28);
    const steps = Math.min(Math.max(baseSteps, maxSubsteps), Math.max(baseSteps, Math.ceil(dt * rate * motionFactor - 1e-6)));
    if (steps > baseSteps) stats.adaptiveBoosts++;
    stats.substeps = steps;

    if (simWorker?.isReady) {
      around(time);
      simWorker.submitStep(dt, steps, L, head);
      prev2Head.set(L); L.set(head);
      prev2Bones.set(prevBones); prevBones.set(bones);
      hasPrev2 = true; prevDt = dt;
      time += dt;
      return;
    }

    const rounds = exact || fast > 0.45 || omega > 3.2 ? steps : 1, each = steps / rounds, h = dt / steps, { plane } = strands;
    const back = (tBack) => { for (let c = 0; c < plane.length; c += 8) if (plane[c + 7]) plane[c + 3] -= tBack * (plane[c] * plane[c + 4] + plane[c + 1] * plane[c + 5] + plane[c + 2] * plane[c + 6]); };
    if (!sdfCollider && rounds > 1) { surface.end = (surface.end ?? new Float32Array(surface.P.length)); surface.end.set(surface.P); }

    const maxRelSpeed = motionSet.maxSpeed ?? 14.0;
    for (let r = 0; r < rounds; r++) {
      const tRoundEnd = ((r + 1) * each) / steps;
      if (sdfCollider) {
        if (rounds > 1) {
          sdfCollider.setSubstepBones(prevBones, bones, tRoundEnd, dt);
          around(time + r * each * h);
          back(each * h);
        } else {
          around(time);
          back(dt);
        }
      } else if (rounds > 1) {
        const left = dt - r * each * h;
        for (let i = 0; i < surface.P.length; i++) surface.P[i] = surface.end[i] - left * surface.V[i];
        surface.index();
        around(time + r * each * h);
      } else {
        around(time);
        back(dt);
      }

      for (let s = Math.round(r * each) + 1; s <= Math.round((r + 1) * each); s++) {
        const t = s / steps;
        interpHeadAt(t, H, dt);
        if (sdfCollider && (fast > 0.6 || headSpeed > 1.5)) prevStepX.set(strands.x);
        const beforeStrain = strands.strain(true);
        strands.step(h, H);
        if (beforeStrain > motionSet.maxTotalStrain) stats.strainClamps++;

        const { x, v } = strands;
        const doSweep = sdfCollider && h >= 1 / 360 && (fast > 0.9 || headSpeed > 1.8);
        for (let sIdx = 0; sIdx < gCount; sIdx++) {
          const base = sIdx * n * 3, hSeg = strands.h[sIdx];
          for (let i = 2; i < n; i++) {
            const q = sIdx * n + i, o = q * 3;
            if (doSweep) {
              sweptVel[0] = v[o]; sweptVel[1] = v[o + 1]; sweptVel[2] = v[o + 2];
              const minClear = Math.min(strands.clear[q], 0) - 0.0003;
              if (sdfCollider.sweepPoint(prevStepX[o], prevStepX[o + 1], prevStepX[o + 2], x[o], x[o + 1], x[o + 2], minClear, 0.35 * hSeg, sweptPos, sweptVel)) {
                // Shift entire downstream tail together so segment lengths j > i stay completely unstretched!
                for (let pOff = o; pOff < base + n * 3; pOff += 3) {
                  x[pOff] += sweptPos[0]; x[pOff + 1] += sweptPos[1]; x[pOff + 2] += sweptPos[2];
                }
                v[o] = sweptVel[0]; v[o + 1] = sweptVel[1]; v[o + 2] = sweptVel[2];
              }
            }
            const rvx = v[o] - headVel[0], rvy = v[o + 1] - headVel[1], rvz = v[o + 2] - headVel[2];
            const rSpd = Math.hypot(rvx, rvy, rvz);
            if (rSpd > maxRelSpeed) {
              const sc = maxRelSpeed / rSpd;
              v[o] = headVel[0] + rvx * sc;
              v[o + 1] = headVel[1] + rvy * sc;
              v[o + 2] = headVel[2] + rvz * sc;
              stats.velocityClamps++;
            }
          }
          if (doSweep && motionSet.maxTotalStrain > 0 && n > 2) {
            let tot = 0; const restTot = hSeg * (n - 2);
            for (let i = 2; i < n; i++) { const o = base + i * 3; tot += Math.hypot(x[o] - x[o - 3], x[o + 1] - x[o - 2], x[o + 2] - x[o - 1]); }
            const hiTot = restTot * (1 + motionSet.maxTotalStrain), loTot = restTot * Math.max(0.2, 1 - motionSet.maxTotalStrain);
            if ((tot > hiTot || tot < loTot) && tot > 1e-12) {
              const sc = (tot > hiTot ? hiTot : loTot) / tot;
              for (let i = 2; i < n; i++) {
                const o = base + i * 3, ex = (x[o] - x[o - 3]) * (sc - 1), ey = (x[o + 1] - x[o - 2]) * (sc - 1), ez = (x[o + 2] - x[o - 1]) * (sc - 1);
                for (let j = i; j < n; j++) { const qo = base + j * 3; x[qo] += ex; x[qo + 1] += ey; x[qo + 2] += ez; }
              }
            }
          }
        }
      }
    }
    if (!sdfCollider && rounds > 1) { surface.P.set(surface.end); surface.index(); }
    else if (sdfCollider) {
      if (rounds > 1) sdfCollider.setSubstepBones(prevBones, bones, 1.0, dt);
      if (dt >= 1 / 240) {
        // Exact length-preserving tangent-circle SDF non-penetration projection (zero sagitta pull-in, zero stretch!)
        const { x, v } = strands;
        const projPad = Math.min(2e-4, 0.012 * dt), maxPush = 1.5 * dt, maxTurn = Math.min(1, 30 * dt);
        for (let sIdx = 0; sIdx < gCount; sIdx++) {
          const base = sIdx * n * 3;
          for (let pass = 0; pass < 4; pass++) {
            let moved = false;
            for (let i = 2; i < n; i++) {
              const q = sIdx * n + i, o = q * 3;
              const minClear = Math.min(strands.clear[q], 0);
              const sd = sdfCollider.signedDistance(x[o], x[o + 1], x[o + 2]);
              if (sd < minClear) {
                moved = true;
                const nx = sdfCollider.out[0], ny = sdfCollider.out[1], nz = sdfCollider.out[2];
                const need = Math.min((minClear - sd) + projPad, maxPush);
                const px = x[o - 3], py = x[o - 2], pz = x[o - 1];
                const ox0 = x[o] - px, oy0 = x[o + 1] - py, oz0 = x[o + 2] - pz;
                const Lseg = Math.hypot(ox0, oy0, oz0) || strands.h[sIdx];
                let ex = ox0 + nx * need, ey = oy0 + ny * need, ez = oz0 + nz * need;
                const en = ex * nx + ey * ny + ez * nz;
                if (Math.abs(en) < Lseg) {
                  const tx = ex - en * nx, ty = ey - en * ny, tz = ez - en * nz;
                  const tl = Math.hypot(tx, ty, tz);
                  if (tl > 1e-9) {
                    const wantT = Math.sqrt(Math.max(0, Lseg * Lseg - en * en)) / tl;
                    ex = en * nx + tx * wantT;
                    ey = en * ny + ty * wantT;
                    ez = en * nz + tz * wantT;
                  } else {
                    const el = Math.hypot(ex, ey, ez) || 1;
                    ex *= Lseg / el; ey *= Lseg / el; ez *= Lseg / el;
                  }
                } else {
                  const el = Math.hypot(ex, ey, ez) || 1;
                  ex *= Lseg / el; ey *= Lseg / el; ez *= Lseg / el;
                }
                const dx = (px + ex) - x[o], dy = (py + ey) - x[o + 1], dz = (pz + ez) - x[o + 2];
                for (let pOff = o; pOff < base + n * 3; pOff += 3) {
                  x[pOff] += dx; x[pOff + 1] += dy; x[pOff + 2] += dz;
                }
                const vn = (v[o] - sdfCollider.out[4]) * nx + (v[o + 1] - sdfCollider.out[5]) * ny + (v[o + 2] - sdfCollider.out[6]) * nz;
                if (vn < 0) { v[o] -= vn * nx; v[o + 1] -= vn * ny; v[o + 2] -= vn * nz; }
              }
            }
            if (!moved) break;
          }
          // A point past the middle of a limb or the trunk is nearest to the far side, so the push above drives it deeper. The strand came from
          // its parent's side: turn the segment towards the parent's outward normal, by the least that clears the body. Lengths stay the same.
          for (let i = 3; i < n; i++) {
            const q = sIdx * n + i, o = q * 3, minClear = Math.min(strands.clear[q], 0);
            if (sdfCollider.signedDistance(x[o], x[o + 1], x[o + 2]) >= minClear - 5e-4) continue;
            const px = x[o - 3], py = x[o - 2], pz = x[o - 1];
            if (sdfCollider.signedDistance(px, py, pz) > 1) continue; // the parent is far from the body, so it has no side to give
            const nx = sdfCollider.out[0], ny = sdfCollider.out[1], nz = sdfCollider.out[2];
            const sx = x[o] - px, sy = x[o + 1] - py, sz = x[o + 2] - pz, Lseg = Math.hypot(sx, sy, sz) || strands.h[sIdx];
            const en = (sx * nx + sy * ny + sz * nz) / Lseg, tx = sx / Lseg - en * nx, ty = sy / Lseg - en * ny, tz = sz / Lseg - en * nz, tl = Math.hypot(tx, ty, tz);
            const from = Math.atan2(en, tl), k = tl > 1e-9 ? 1 / tl : 0;
            const reach = (a) => {
              const angle = from + (0.5 * Math.PI - from) * a, c = Lseg * Math.cos(angle) * k, d = Lseg * Math.sin(angle);
              turned[0] = px + tx * c + nx * d; turned[1] = py + ty * c + ny * d; turned[2] = pz + tz * c + nz * d;
              return sdfCollider.signedDistance(turned[0], turned[1], turned[2]) - minClear;
            };
            let hi = 0;
            for (let a = 1; a <= 8 && !hi; a++) if (reach((a / 8) * maxTurn) >= projPad) hi = (a / 8) * maxTurn;
            if (!hi) continue;
            let lo = hi - (1 / 8) * maxTurn;
            for (let it = 0; it < 6; it++) { const mid = 0.5 * (lo + hi); if (reach(mid) >= projPad) hi = mid; else lo = mid; }
            reach(hi);
            const dx = turned[0] - x[o], dy = turned[1] - x[o + 1], dz = turned[2] - x[o + 2];
            for (let pOff = o; pOff < base + n * 3; pOff += 3) { x[pOff] += dx; x[pOff + 1] += dy; x[pOff + 2] += dz; }
            const [ox, oy, oz, , bx, by, bz] = sdfCollider.out, vn = (v[o] - bx) * ox + (v[o + 1] - by) * oy + (v[o + 2] - bz) * oz;
            if (vn < 0) { v[o] -= vn * ox; v[o + 1] -= vn * oy; v[o + 2] -= vn * oz; }
          }
        }
      }
    }

    prev2Head.set(L); L.set(head);
    prev2Bones.set(prevBones); prevBones.set(bones);
    hasPrev2 = true; prevDt = dt;
    time += dt;
    fast = 0;
    for (let i = 0; i < strands.v.length; i += 9) {
      const e = strands.v;
      fast = Math.max(fast, e[i] * e[i] + e[i + 1] * e[i + 1] + e[i + 2] * e[i + 2]);
    }
    fast = Math.sqrt(fast);
  }

  function syncCpu() {
    strands.carry(strands.x, strands.frames, strands.head); const X = strands.x, F = strands.frames, { guide, share, at: where, off, half, up } = bind;
    const { gap } = bind, { plane } = strands;
    for (let r = 0; r < rows; r++) {
      let x = 0, y = 0, z = 0, sum = 0, ax = 0, ay = 0, az = 0, close = 0;
      for (let k = r * K, last = k + K; k < last; k++) {
        let w = share[k]; if (w < 0.02) continue; const s = guide[k], u = where[k], j = Math.floor(u), t = u - j, o = (s * n + j) * 3;
        if (k === r * K) { ax = X[o]; ay = X[o + 1]; az = X[o + 2]; close = s * n + (t > 0.5 ? j + 1 : j); }
        else { const e = X[o] - ax, f = X[o + 1] - ay, g = X[o + 2] - az, away = Math.abs(Math.sqrt(e * e + f * f + g * g) - gap[k]); if (away > 0.012) { w *= 1 - (away - 0.012) / 0.03; if (w < 0.01) continue; } }
        const c = Math.max(0, Math.min(S - 1.0001, u - 0.5)), q = Math.floor(c), m = c - q, f = (s * S + q) * 9, l = 1 - m, a = off[k * 3], b = off[k * 3 + 1], d = off[k * 3 + 2]; sum += w;
        x += w * (X[o] + (X[o + 3] - X[o]) * t + a * (F[f] * l + F[f + 9] * m) + b * (F[f + 3] * l + F[f + 12] * m) + d * (F[f + 6] * l + F[f + 15] * m));
        y += w * (X[o + 1] + (X[o + 4] - X[o + 1]) * t + a * (F[f + 1] * l + F[f + 10] * m) + b * (F[f + 4] * l + F[f + 13] * m) + d * (F[f + 7] * l + F[f + 16] * m));
        z += w * (X[o + 2] + (X[o + 5] - X[o + 2]) * t + a * (F[f + 2] * l + F[f + 11] * m) + b * (F[f + 5] * l + F[f + 14] * m) + d * (F[f + 8] * l + F[f + 17] * m));
      }
      x /= sum; y /= sum; z /= sum;
      const c = close * 8; if (!exact && plane[c + 7] && where[r * K] > 1.2 && strands.held[close] < 0.5) { const e = x - X[close * 3], f = y - X[close * 3 + 1], g = z - X[close * 3 + 2], h = plane[c] * x + plane[c + 1] * y + plane[c + 2] * z - plane[c + 3] - 0.0025 + 7 * (e * e + f * f + g * g); if (h < 0) { x -= h * plane[c]; y -= h * plane[c + 1]; z -= h * plane[c + 2]; } }
      centre[r * 3] = x; centre[r * 3 + 1] = y; centre[r * 3 + 2] = z;
    }
    if (exact) for (let r = 0; r < rows; r++) if (!(bind.end[r] & 1) && where[r * K] > 1.2 && surface.near(centre[r * 3], centre[r * 3 + 1], centre[r * 3 + 2]) && surface.out[3] < 0.0015) { const e = 0.0015 - surface.out[3]; for (let d = 0; d < 3; d++) centre[r * 3 + d] += e * surface.out[d]; }
    for (let r = 0; r < rows; r++) {
      const a = bind.end[r] & 1 ? r : r - 1, b = bind.end[r] & 2 ? r : r + 1; let tx = centre[b * 3] - centre[a * 3], ty = centre[b * 3 + 1] - centre[a * 3 + 1], tz = centre[b * 3 + 2] - centre[a * 3 + 2]; const l = 1 / (Math.hypot(tx, ty, tz) || 1); tx *= l; ty *= l; tz *= l;
      const s = guide[r * K], f = (s * S + Math.floor(where[r * K])) * 9, [P, N, T] = buffers[bind.mesh[r]], v = bind.pair[r] * 6, q = bind.pair[r] * 8, turn = (B_, o, d) => B_[o] * F[f + d] + B_[o + 1] * F[f + 3 + d] + B_[o + 2] * F[f + 6 + d];
      let hx = turn(half, r * 3, 0), hy = turn(half, r * 3, 1), hz = turn(half, r * 3, 2); const wide = Math.hypot(hx, hy, hz), c = hx * tx + hy * ty + hz * tz; hx -= c * tx; hy -= c * ty; hz -= c * tz; const g = wide / (Math.hypot(hx, hy, hz) || 1); hx *= g; hy *= g; hz *= g;
      P[v] = centre[r * 3] - hx; P[v + 1] = centre[r * 3 + 1] - hy; P[v + 2] = centre[r * 3 + 2] - hz; P[v + 3] = centre[r * 3] + hx; P[v + 4] = centre[r * 3 + 1] + hy; P[v + 5] = centre[r * 3 + 2] + hz;
      for (let d = 0; d < 3; d++) { N[v + d] = turn(up, r * 6, d); N[v + 3 + d] = turn(up, r * 6 + 3, d); } T[q] = T[q + 4] = tx; T[q + 1] = T[q + 5] = ty; T[q + 2] = T[q + 6] = tz;
    }
    for (const d of drawn) for (const k of ['position', 'normal', 'hairTang']) d.geometry.getAttribute(k).needsUpdate = true;
    group.matrix.makeScale(unit, unit, unit); group.matrixWorldNeedsUpdate = true;
  }

  function draw() {
    if (gpuDeformer) {
      gpuDeformer.update(strands, wind ? lastWindSample : null, time);
      group.matrix.makeScale(unit, unit, unit);
      group.matrixWorldNeedsUpdate = true;
      return;
    }
    syncCpu();
  }

  const hair = {
    group, drawn, strands, surface, collider: sdfCollider ?? surface, gpuDeformer, simWorker, stats, bind, centre,
    get wind() { return wind; },
    set wind(f) {
      wind = f;
      if (sdfCollider && wind && typeof wind.attachCollider === 'function' && !wind.collider) wind.attachCollider(sdfCollider);
    },
    get paused() { return paused; },
    get timeScale() { return timeScale; },
    set timeScale(s) { timeScale = Math.max(0, Number(s) || 0); },
    pause() { paused = true; return hair; },
    resume() { paused = false; return hair; },
    syncCpu() { syncCpu(); return hair; },
    /** `dt` seconds after the last call. Pose and call at least 30 times per second of motion: at 20 a fast arm throws the hair up. */
    update(dt, { draw: show = true } = {}) {
      const t0 = performance.now();
      const effDt = paused ? 0 : Math.min(dt * timeScale, 0.05);
      readBones();
      if (effDt > 0) {
        poseSurface(effDt);
        simulate(effDt);
      } else if (fresh) {
        poseSurface(1 / 60);
        strands.reset(head);
        lastHead.set(head); prev2Head.set(head);
        prevBones.set(bones); prev2Bones.set(bones);
        fresh = false;
      }
      const t1 = performance.now();
      if (show) draw();
      stats.strain = strands.strain(true);
      stats.ms = t1 - t0;
      stats.drawMs = performance.now() - t1;
      if (simWorker) stats.workerMs = simWorker.workerMs;
      return hair;
    },
    reset() {
      fresh = true;
      hasPrev2 = false;
      time = 0;
      fast = 0;
      prevHeadVel = [0, 0, 0];
      strands.x.set(strands.rest);
      strands.v.fill(0);
      strands.plane.fill(0);
      strands.drift.fill(0);
      strands.airVel?.fill(0);
      strands.pull.fill(0);
      if (sdfCollider) sdfCollider._prevBones = null;
      return hair;
    },
    /** Let the hair come to rest in the present pose. */
    settle(seconds = 1.5) {
      readBones(); poseSurface(1);
      if (!sdfCollider) for (let i = 0; i < surface.V.length; i++) surface.V[i] = 0;
      for (let t = 0; t < seconds; t += 1 / 60) simulate(1 / 60);
      draw();
      return hair;
    },
    /** Pre-roll over `[-seconds .. 0]` driving optional `poseFn(t)` so playback begins already in dynamic equilibrium. */
    preroll(seconds = 1.0, poseFn = null, stepDt = 1 / 60) {
      hair.reset();
      const steps = Math.max(1, Math.round(seconds / stepDt));
      for (let i = 0; i <= steps; i++) {
        const t = -seconds + (i / steps) * seconds;
        if (poseFn) poseFn(t);
        hair.update(i === 0 ? 0 : stepDt, { draw: i === steps });
      }
      return hair;
    },
    dispose() {
      gpuDeformer?.dispose();
      simWorker?.dispose();
      for (const d of drawn) d.geometry.dispose();
      for (const m of meshes) m.visible = true;
      group.removeFromParent();
    },
  };
  return hair;
}
/** out with out[0] B0 + out[1] B1 + out[2] B2 = e; B0..2 the rows of B. */
function solve3(B, e, out, o) { const x = (i, j) => { const a = i * 3, b = j * 3; return [B[a + 1] * B[b + 2] - B[a + 2] * B[b + 1], B[a + 2] * B[b] - B[a] * B[b + 2], B[a] * B[b + 1] - B[a + 1] * B[b]]; }, c = [x(1, 2), x(2, 0), x(0, 1)], det = B[0] * c[0][0] + B[1] * c[0][1] + B[2] * c[0][2]; for (let i = 0; i < 3; i++) out[o + i] = (e[0] * c[i][0] + e[1] * c[i][1] + e[2] * c[i][2]) / det; }
/** Make the turn in a 3 x 4 matrix a clean one again after blending. */
function upright(H) { let l = Math.hypot(H[0], H[4], H[8]); H[0] /= l; H[4] /= l; H[8] /= l; const c = H[0] * H[1] + H[4] * H[5] + H[8] * H[9]; H[1] -= c * H[0]; H[5] -= c * H[4]; H[9] -= c * H[8]; l = Math.hypot(H[1], H[5], H[9]); H[1] /= l; H[5] /= l; H[9] /= l; H[2] = H[4] * H[9] - H[8] * H[5]; H[6] = H[8] * H[1] - H[0] * H[9]; H[10] = H[0] * H[5] - H[4] * H[1]; return H; }
function vertexNormals(P, F) { const N = new Float32Array(P.length); for (let f = 0; f < F.length; f += 3) { const a = F[f] * 3, b = F[f + 1] * 3, c = F[f + 2] * 3, x = P[b] - P[a], y = P[b + 1] - P[a + 1], z = P[b + 2] - P[a + 2], u = P[c] - P[a], v = P[c + 1] - P[a + 1], w = P[c + 2] - P[a + 2], p = y * w - z * v, q = z * u - x * w, r = x * v - y * u; for (const i of [a, b, c]) { N[i] += p; N[i + 1] += q; N[i + 2] += r; } } for (let i = 0; i < N.length; i += 3) { const l = Math.hypot(N[i], N[i + 1], N[i + 2]) || 1; N[i] /= l; N[i + 1] /= l; N[i + 2] /= l; } return N; }
