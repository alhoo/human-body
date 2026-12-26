// Shared NeDO (Neural Deformable Optimizer) incremental-potential rod core for hair guides & strings.
// Every optimiser minimises the exact same scalar incremental potential E(d):
//
//   newton  exact banded Cholesky per strand (reference; joint 4-DOF (x, theta) when DER twist > 0)
//   vbd     Vertex Block Descent: 3-colour per-vertex 3 x 3 Newton steps on the same energy
//   gnn     Optional pretrained NeDO GNN preconditioner step + VBD/Newton local polish
//
// Potential E(d) over step dt with start positions x:
//   E(d) =  sum  m/(2 dt^2) |d - dt v|^2 + m g d_y - m pull . d                          inertia, gravity, crowding
//         + sum  ca/2 |d - u|^2 + cl/2 (t . (d - u))^2                                    linear anisotropic air & rub
//         + sum  m/(3 dt^2) (q_perp |P_perp(d - u)|^3 + q_par |t . (d - u)|^3)            quadratic aerodynamic drag
//         + sum  kg/2 |d - e|^2                                                           root/scalp grip
//         + sum  kc/2 (n . d - deep)^2 + kf/2 |(I - n n^T)(d - s)|^2                      contact & smoothed Coulomb slip
//         + sum  ks/2 (|x_{j+1} + d_{j+1} - x_j - d_j| - l0)^2                            nonlinear inextensible stretch
//         + sum  E_bend(d)  (quadratic Bishop-frame bend, or full DER bend + twist when set.twist > 0)

import { DerTwistState } from './twist.js';

const BAND = 9;

export function buildRodChainGraph(count, n) {
  const N = count * n;
  const counts = new Int32Array(N).fill(1);
  for (let s = 0; s < count; s++) {
    for (let i = 0; i < n - 1; i++) {
      counts[s * n + i]++;
      counts[s * n + i + 1]++;
    }
  }
  const rowPtr = new Int32Array(N + 1);
  for (let i = 0; i < N; i++) rowPtr[i + 1] = rowPtr[i] + counts[i];
  const neighbors = new Int32Array(rowPtr[N]);
  const cursor = Int32Array.from(rowPtr.subarray(0, N));
  for (let s = 0; s < count; s++) {
    for (let i = 0; i < n - 1; i++) {
      const a = s * n + i, b = a + 1;
      neighbors[cursor[a]++] = b;
      neighbors[cursor[b]++] = a;
    }
  }
  for (let i = 0; i < N; i++) neighbors[cursor[i]++] = i;
  return { neighbors, rowPtr, numVertices: N };
}

export class RodStep {
  constructor(S) {
    this.S = S;
    const { count, n } = S, N = count * n;
    this.mass = new Float64Array(N);
    this.ca = new Float64Array(N); this.cl = new Float64Array(N);
    this.qPerp = new Float64Array(N); this.qPar = new Float64Array(N);
    this.u = new Float64Array(N * 3); this.uAero = new Float64Array(N * 3); this.t = new Float64Array(N * 3);
    this.kg = new Float64Array(N); this.e = new Float64Array(N * 3);
    this.kc = new Float64Array(N); this.kf = new Float64Array(N); this.deep = new Float64Array(N);
    this.cn = new Float64Array(N * 3); this.cs = new Float64Array(N * 3);
    this.Q = new Float64Array(N * 9);
    this.D = new Float64Array(count * 6);
    this.d = new Float64Array(N * 3);
    this.ks = new Float64Array(count);
    this.kb = new Float64Array(count);
    this.bStiff = new Float64Array(count);
    this.tStiff = new Float64Array(count);
    const m = Math.max(1, (n - 2) * 3);
    this.A = new Float64Array(m * BAND);
    this.b = new Float64Array(m);
    this.der = null;
    this.stats = { iterations: 0, residual: 0 };
  }

  ensureDer() {
    if (!this.der) {
      this.der = new DerTwistState(this.S.count, this.S.n);
      this.der.initRest(this.S.restFrames, this.S.natural);
    }
    return this.der;
  }

  hasTwist(s) {
    return this.tStiff[s] > 0;
  }

  /** Capture lagged start-of-step quantities (`F = S.frames` already carried). */
  linearize(dt, H) {
    const { S } = this, { n, set, x, v, frames: F } = S, Sg = n - 1;
    this.dt = dt;
    // A long step damps by its own length. `loss`, in seconds: the step whose damping shorter ones get too (0: none).
    this.more = Math.max(0, (set.loss ?? 0) - dt) / dt;
    const invDt2 = 1 / (dt * dt);
    const baseAero = set.aero ?? 0;
    const aeroTanRatio = set.aeroTangential ?? 0.08;
    const baseTwist = set.twist ?? 0;
    let anyTwist = false;

    for (let s = 0; s < S.count; s++) {
      const base = s * n * 3, h = S.h[s], st = S.stiff[s];
      const B = set.bend * st;
      const C = (S.twistStiff ? S.twistStiff[s] : baseTwist) * st;
      this.bStiff[s] = B;
      this.tStiff[s] = C;
      if (C > 0) anyTwist = true;
      const cb = B / (h * h);
      this.kb[s] = cb / h;
      this.ks[s] = set.stretch / h;

      for (let i = 0; i < 2; i++) {
        const o = base + i * 3, a = S.rest[o], c = S.rest[o + 1], e = S.rest[o + 2];
        for (let k = 0; k < 3; k++) {
          this.D[s * 6 + i * 3 + k] = H[k * 4] * a + H[k * 4 + 1] * c + H[k * 4 + 2] * e + H[k * 4 + 3] - x[o + k];
        }
      }

      for (let i = 2; i < n; i++) {
        const q = s * n + i, o = q * 3, mass = i === n - 1 ? h / 2 : h, f = (s * Sg + i - 1) * 9;
        const rub = set.rub * S.crowd[q];
        this.mass[q] = mass;
        const ca = (mass * (set.air + rub)) / dt;
        this.ca[q] = ca;
        this.cl[q] = (mass * (0.5 * set.air + rub)) / dt - ca;
        // Quadratic aero drag scaled by m / dt^2: E = (qPerp / 3) |r_perp|^3 + (qPar / 3) |r_par|^3
        const shield = S.shield ? S.shield[q] : 1;
        this.qPerp[q] = baseAero > 0 ? mass * baseAero * shield * invDt2 : 0;
        this.qPar[q] = baseAero > 0 ? this.qPerp[q] * aeroTanRatio : 0;

        const airSrc = S.airVel ?? S.drift;
        for (let k = 0; k < 3; k++) {
          this.u[o + k] = S.drift[o + k] * dt;
          this.uAero[o + k] = airSrc[o + k] * dt;
          this.t[o + k] = F[f + k];
        }

        this.kg[q] = 0;
        if (S.held[q] > 0) {
          const a0 = S.rest[o], a1 = S.rest[o + 1], a2 = S.rest[o + 2];
          const ex = H[0] * a0 + H[1] * a1 + H[2] * a2 + H[3] - x[o];
          const ey = H[4] * a0 + H[5] * a1 + H[6] * a2 + H[7] - x[o + 1];
          const ez = H[8] * a0 + H[9] * a1 + H[10] * a2 + H[11] - x[o + 2];
          const l = Math.hypot(ex, ey, ez);
          this.kg[q] = mass * S.held[q] * Math.min(set.grip, set.slipping / Math.max(l, 1e-6));
          this.e[o] = ex; this.e[o + 1] = ey; this.e[o + 2] = ez;
        }

        this.kc[q] = 0; this.kf[q] = 0;
        const c = q * 8, P = S.plane;
        if (P[c + 7]) {
          const nx = P[c], ny = P[c + 1], nz = P[c + 2];
          const sx = P[c + 4] * dt, sy = P[c + 5] * dt, sz = P[c + 6] * dt;
          const gap = nx * x[o] + ny * x[o + 1] + nz * x[o + 2] - P[c + 3];
          const sn = nx * sx + ny * sy + nz * sz;
          const vn = (nx * v[o] + ny * v[o + 1] + nz * v[o + 2]) * dt;
          const need = S.clear[q];
          if (gap + Math.min(0, vn - sn) < need) {
            const kc = mass * set.contact, deep = Math.min(need - gap, 0.6 * dt) + sn;
            const ex = v[o] * dt - sx, ey = v[o + 1] * dt - sy, ez = v[o + 2] * dt - sz;
            const en = ex * nx + ey * ny + ez * nz;
            const slide = Math.hypot(ex - en * nx, ey - en * ny, ez - en * nz);
            this.kc[q] = kc;
            this.kf[q] = (set.friction * kc * Math.max(0, Math.min(deep, 0.004))) / Math.max(slide, 2e-4);
            this.deep[q] = deep;
            this.cn[o] = nx; this.cn[o + 1] = ny; this.cn[o + 2] = nz;
            this.cs[o] = sx; this.cs[o + 1] = sy; this.cs[o + 2] = sz;
          }
        }
      }

      if (C <= 0 || this.more > 0) {
        for (let k = 1; k < Sg; k++) {
          const o = base + k * 3, f = (s * Sg + k - 1) * 9, N = S.natural;
          const d0 = N[o], d1 = N[o + 1], d2 = N[o + 2];
          const ax = F[f], ay = F[f + 1], az = F[f + 2];
          const bx = d0 * ax + d1 * F[f + 3] + d2 * F[f + 6];
          const by = d0 * ay + d1 * F[f + 4] + d2 * F[f + 7];
          const bz = d0 * az + d1 * F[f + 5] + d2 * F[f + 8];
          const cx = ay * bz - az * by, cy = az * bx - ax * bz, cz = ax * by - ay * bx;
          const cc = ax * bx + ay * by + az * bz, kk = 1 / Math.max(0.05, 1 + cc), Q = this.Q, g = (s * n + k) * 9;
          Q[g] = cc + kk * cx * cx; Q[g + 1] = kk * cx * cy - cz; Q[g + 2] = kk * cx * cz + cy;
          Q[g + 3] = kk * cx * cy + cz; Q[g + 4] = cc + kk * cy * cy; Q[g + 5] = kk * cy * cz - cx;
          Q[g + 6] = kk * cx * cz - cy; Q[g + 7] = kk * cy * cz + cx; Q[g + 8] = cc + kk * cz * cz;
        }
      }
    }

    if (anyTwist) {
      const der = this.ensureDer();
      der.syncAfterCarry(F, S.head, S.restFrames);
    }
    if (this.more > 0) this.gatherLoss();
    this.d.fill(0);
    return this;
  }

  /**
   * Friction inside the hair: `more` times the stiffness of stretch and bending as they are at the start of the step, against the
   * way moved in it. Per point three 3 x 3 blocks, coupling it with itself, the point before and the one before that.
   */
  gatherLoss() {
    const { S, Q, more } = this, { n, x } = S, Sg = n - 1, L = this.loss ?? (this.loss = new Float64Array(S.count * n * 27));
    L.fill(0);
    for (let s = 0; s < S.count; s++) {
      const base = s * n, ks = this.ks[s], kb = more * this.kb[s];
      for (let j = 1; j < Sg; j++) {
        const o = (base + j) * 3, ex = x[o + 3] - x[o], ey = x[o + 4] - x[o + 1], ez = x[o + 5] - x[o + 2], l = Math.sqrt(ex * ex + ey * ey + ez * ez) || 1e-9;
        const gg = Math.max(0, (ks * (l - S.h[s])) / l), t = [ex / l, ey / l, ez / l], a = (base + j) * 27, b = a + 27;
        for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) { const k = more * ((ks - gg) * t[r] * t[c] + (r === c ? gg : 0)), e = r * 3 + c; L[a + e] += k; L[b + e] += k; L[b + 9 + e] -= k; }
      }
      for (let k = 1; k < Sg; k++) {
        const g = (base + k) * 9, a = (base + k) * 27, b = a + 27, z = a - 27;
        for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) {
          const e = r * 3 + c, one = r === c ? 1 : 0, q = Q[g + e];
          L[z + e] += kb * one; L[a + e] += kb * (2 * one + q + Q[g + c * 3 + r]); L[b + e] += kb * one;
          L[a + 9 + e] -= kb * (one + q); L[b + 9 + e] -= kb * (one + q); L[b + 18 + e] += kb * q;
        }
      }
    }
  }

  /** What that friction adds to the gradient at point `i` of strand `s`, into `g3`. */
  lossAt(s, i, g3) {
    const { d, loss: L } = this, { n } = this.S, p = s * n + i;
    for (let j = Math.max(0, i - 2); j <= Math.min(n - 1, i + 2); j++) {
      const o = (s * n + j) * 3, x = d[o], y = d[o + 1], z = d[o + 2];
      if (j <= i) { const b = p * 27 + (i - j) * 9; for (let r = 0; r < 3; r++) g3[r] += L[b + r * 3] * x + L[b + r * 3 + 1] * y + L[b + r * 3 + 2] * z; }
      else { const b = (s * n + j) * 27 + (j - i) * 9; for (let r = 0; r < 3; r++) g3[r] += L[b + r] * x + L[b + 3 + r] * y + L[b + 6 + r] * z; }
    }
  }

  at(s, i, out) {
    const o = (this.S.n * s + i) * 3, x = this.S.x, d = this.d;
    out[0] = x[o] + d[o]; out[1] = x[o + 1] + d[o + 1]; out[2] = x[o + 2] + d[o + 2];
    return out;
  }

  placeHeld() {
    const { n } = this.S;
    for (let s = 0; s < this.S.count; s++) {
      for (let k = 0; k < 6; k++) this.d[s * n * 3 + k] = this.D[s * 6 + k];
    }
  }

  /** Evaluate scalar incremental potential E(d) at `this.d`. */
  energy() {
    const { S, d } = this, { n, set } = S, Sg = n - 1, g = set.gravity;
    let E = 0;
    const p = [0, 0, 0], r = [0, 0, 0], e0 = [0, 0, 0], e1 = [0, 0, 0];
    this.placeHeld();
    for (let s = 0; s < S.count; s++) {
      for (let i = 2; i < n; i++) {
        const q = s * n + i, o = q * 3, m = this.mass[q], dt = this.dt;
        let in2 = 0, du2 = 0, tdu = 0, de2 = 0;
        for (let k = 0; k < 3; k++) {
          const a = d[o + k] - dt * S.v[o + k], b = d[o + k] - this.u[o + k], c = d[o + k] - this.e[o + k];
          in2 += a * a; du2 += b * b; tdu += this.t[o + k] * b; de2 += c * c;
        }
        E += (m / (2 * dt * dt)) * in2 + m * g * d[o + 1]
          - m * (S.pull[o] * d[o] + S.pull[o + 1] * d[o + 1] + S.pull[o + 2] * d[o + 2]);
        E += 0.5 * this.ca[q] * du2 + 0.5 * this.cl[q] * tdu * tdu + 0.5 * this.kg[q] * de2;
        if (this.qPerp[q] > 0) {
          const arx = d[o] - this.uAero[o], ary = d[o + 1] - this.uAero[o + 1], arz = d[o + 2] - this.uAero[o + 2];
          const atdu = this.t[o] * arx + this.t[o + 1] * ary + this.t[o + 2] * arz;
          const px = arx - atdu * this.t[o], py = ary - atdu * this.t[o + 1], pz = arz - atdu * this.t[o + 2];
          const lPerp = Math.hypot(px, py, pz);
          E += (this.qPerp[q] / 3) * (lPerp ** 3) + (this.qPar[q] / 3) * (Math.abs(atdu) ** 3);
        }
        if (this.kc[q]) {
          const nd = this.cn[o] * d[o] + this.cn[o + 1] * d[o + 1] + this.cn[o + 2] * d[o + 2] - this.deep[q];
          let wx = d[o] - this.cs[o], wy = d[o + 1] - this.cs[o + 1], wz = d[o + 2] - this.cs[o + 2];
          const wn = wx * this.cn[o] + wy * this.cn[o + 1] + wz * this.cn[o + 2];
          wx -= wn * this.cn[o]; wy -= wn * this.cn[o + 1]; wz -= wn * this.cn[o + 2];
          E += 0.5 * this.kc[q] * nd * nd + 0.5 * this.kf[q] * (wx * wx + wy * wy + wz * wz);
        }
      }
      const ks = this.ks[s], kb = this.kb[s], l0 = S.h[s];
      for (let j = 1; j < Sg; j++) {
        this.at(s, j, e0); this.at(s, j + 1, e1);
        const l = Math.hypot(e1[0] - e0[0], e1[1] - e0[1], e1[2] - e0[2]);
        E += 0.5 * ks * (l - l0) ** 2;
      }
      if (this.hasTwist(s)) {
        E += this.ensureDer().strandEnergy(s, S.x, d, S.frames, this.bStiff[s], this.tStiff[s], l0);
      } else {
        for (let k = 1; k < Sg; k++) {
          this.at(s, k - 1, p); this.at(s, k, e0); this.at(s, k + 1, e1);
          const Q = this.Q, g9 = (s * n + k) * 9, ax = e0[0] - p[0], ay = e0[1] - p[1], az = e0[2] - p[2];
          r[0] = e1[0] - e0[0] - (Q[g9] * ax + Q[g9 + 1] * ay + Q[g9 + 2] * az);
          r[1] = e1[1] - e0[1] - (Q[g9 + 3] * ax + Q[g9 + 4] * ay + Q[g9 + 5] * az);
          r[2] = e1[2] - e0[2] - (Q[g9 + 6] * ax + Q[g9 + 7] * ay + Q[g9 + 8] * az);
          E += 0.5 * kb * (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
        }
      }
      if (this.more > 0) for (let i = 0; i < n; i++) { const o = (s * n + i) * 3; r[0] = r[1] = r[2] = 0; this.lossAt(s, i, r); E += 0.5 * (r[0] * d[o] + r[1] * d[o + 1] + r[2] * d[o + 2]); }
    }
    return E;
  }

  /** Evaluate point-term gradient (added into `g3[0..2]`) and 3x3 SPD Hessian (into `H9[0..8]`). */
  pointTermEval(q, o, d, g3, H9) {
    const S = this.S, dt = this.dt, gr = S.set.gravity;
    const m = this.mass[q], w = m / (dt * dt), t = this.t;
    const tx = t[o], ty = t[o + 1], tz = t[o + 2];
    const rx = d[o] - this.u[o], ry = d[o + 1] - this.u[o + 1], rz = d[o + 2] - this.u[o + 2];
    const tdu = tx * rx + ty * ry + tz * rz;
    const ca = this.ca[q], cl = this.cl[q], kg = this.kg[q];

    g3[0] += w * (d[o] - dt * S.v[o]) - m * S.pull[o] + ca * rx + cl * tdu * tx + kg * (d[o] - this.e[o]);
    g3[1] += w * (d[o + 1] - dt * S.v[o + 1]) - m * S.pull[o + 1] + ca * ry + cl * tdu * ty + kg * (d[o + 1] - this.e[o + 1]) + m * gr;
    g3[2] += w * (d[o + 2] - dt * S.v[o + 2]) - m * S.pull[o + 2] + ca * rz + cl * tdu * tz + kg * (d[o + 2] - this.e[o + 2]);

    if (H9) {
      const k0 = w + ca + kg;
      H9[0] = k0 + cl * tx * tx; H9[1] = cl * tx * ty; H9[2] = cl * tx * tz;
      H9[3] = H9[1]; H9[4] = k0 + cl * ty * ty; H9[5] = cl * ty * tz;
      H9[6] = H9[2]; H9[7] = H9[5]; H9[8] = k0 + cl * tz * tz;
    }

    const qp = this.qPerp[q];
    if (qp > 0) {
      const ql = this.qPar[q];
      const arx = d[o] - this.uAero[o], ary = d[o + 1] - this.uAero[o + 1], arz = d[o + 2] - this.uAero[o + 2];
      const atdu = tx * arx + ty * ary + tz * arz;
      const px = arx - atdu * tx, py = ary - atdu * ty, pz = arz - atdu * tz;
      const lPerp = Math.hypot(px, py, pz);
      const absPar = Math.abs(atdu);
      g3[0] += qp * lPerp * px + ql * absPar * atdu * tx;
      g3[1] += qp * lPerp * py + ql * absPar * atdu * ty;
      g3[2] += qp * lPerp * pz + ql * absPar * atdu * tz;
      if (H9) {
        // Exact Hessian: qp * (lPerp * (I - t t^T) + r_perp r_perp^T / lPerp) + 2 * ql * |r_par| * t t^T
        const invL = lPerp > 1e-15 ? 1 / lPerp : 0;
        const cIso = qp * lPerp;
        const cTan = 2 * ql * absPar - cIso;
        H9[0] += cIso + cTan * tx * tx + qp * px * px * invL;
        H9[4] += cIso + cTan * ty * ty + qp * py * py * invL;
        H9[8] += cIso + cTan * tz * tz + qp * pz * pz * invL;
        const h01 = cTan * tx * ty + qp * px * py * invL;
        const h02 = cTan * tx * tz + qp * px * pz * invL;
        const h12 = cTan * ty * tz + qp * py * pz * invL;
        H9[1] += h01; H9[3] += h01;
        H9[2] += h02; H9[6] += h02;
        H9[5] += h12; H9[7] += h12;
      }
    }

    if (this.kc[q]) {
      const nx = this.cn[o], ny = this.cn[o + 1], nz = this.cn[o + 2];
      const nd = nx * d[o] + ny * d[o + 1] + nz * d[o + 2] - this.deep[q];
      let wx = d[o] - this.cs[o], wy = d[o + 1] - this.cs[o + 1], wz = d[o + 2] - this.cs[o + 2];
      const wn = wx * nx + wy * ny + wz * nz;
      wx -= wn * nx; wy -= wn * ny; wz -= wn * nz;
      g3[0] += this.kc[q] * nd * nx + this.kf[q] * wx;
      g3[1] += this.kc[q] * nd * ny + this.kf[q] * wy;
      g3[2] += this.kc[q] * nd * nz + this.kf[q] * wz;
      if (H9) {
        const kn = this.kc[q] - this.kf[q], f = this.kf[q];
        H9[0] += f + kn * nx * nx; H9[4] += f + kn * ny * ny; H9[8] += f + kn * nz * nz;
        H9[1] += kn * nx * ny; H9[3] += kn * nx * ny;
        H9[2] += kn * nx * nz; H9[6] += kn * nx * nz;
        H9[5] += kn * ny * nz; H9[7] += kn * ny * nz;
      }
    }
  }

  gradient(G, { moveHeld = true } = {}) {
    const { S, d } = this, { n } = S, Sg = n - 1;
    G.fill(0);
    if (moveHeld) this.placeHeld();
    const p = [0, 0, 0], a = [0, 0, 0], b = [0, 0, 0], g3 = [0, 0, 0];
    for (let s = 0; s < S.count; s++) {
      for (let i = 2; i < n; i++) {
        const q = s * n + i, o = q * 3;
        g3[0] = g3[1] = g3[2] = 0;
        this.pointTermEval(q, o, d, g3, null);
        G[o] += g3[0]; G[o + 1] += g3[1]; G[o + 2] += g3[2];
      }
      const ks = this.ks[s], kb = this.kb[s], l0 = S.h[s], base = s * n * 3;
      for (let j = 1; j < Sg; j++) {
        this.at(s, j, a); this.at(s, j + 1, b);
        const dx = b[0] - a[0], dy = b[1] - a[1], dz = b[2] - a[2], l = Math.hypot(dx, dy, dz) || 1e-12;
        const T = (ks * (l - l0)) / l;
        G[base + j * 3] -= T * dx; G[base + j * 3 + 1] -= T * dy; G[base + j * 3 + 2] -= T * dz;
        G[base + j * 3 + 3] += T * dx; G[base + j * 3 + 4] += T * dy; G[base + j * 3 + 5] += T * dz;
      }
      if (this.hasTwist(s)) {
        this.ensureDer().addStrandGradient(s, S.x, d, S.frames, this.bStiff[s], this.tStiff[s], l0, G);
      } else {
        for (let k = 1; k < Sg; k++) {
          this.at(s, k - 1, p); this.at(s, k, a); this.at(s, k + 1, b);
          const Q = this.Q, g9 = (s * n + k) * 9, ex = a[0] - p[0], ey = a[1] - p[1], ez = a[2] - p[2];
          const rx = kb * (b[0] - a[0] - (Q[g9] * ex + Q[g9 + 1] * ey + Q[g9 + 2] * ez));
          const ry = kb * (b[1] - a[1] - (Q[g9 + 3] * ex + Q[g9 + 4] * ey + Q[g9 + 5] * ez));
          const rz = kb * (b[2] - a[2] - (Q[g9 + 6] * ex + Q[g9 + 7] * ey + Q[g9 + 8] * ez));
          const qx = Q[g9] * rx + Q[g9 + 3] * ry + Q[g9 + 6] * rz;
          const qy = Q[g9 + 1] * rx + Q[g9 + 4] * ry + Q[g9 + 7] * rz;
          const qz = Q[g9 + 2] * rx + Q[g9 + 5] * ry + Q[g9 + 8] * rz, o = base + k * 3;
          G[o + 3] += rx; G[o + 4] += ry; G[o + 5] += rz;
          G[o] -= rx + qx; G[o + 1] -= ry + qy; G[o + 2] -= rz + qz;
          G[o - 3] += qx; G[o - 2] += qy; G[o - 1] += qz;
        }
      }
      if (this.more > 0) for (let i = 0; i < n; i++) { const o = base + i * 3; g3[0] = g3[1] = g3[2] = 0; this.lossAt(s, i, g3); G[o] += g3[0]; G[o + 1] += g3[1]; G[o + 2] += g3[2]; }
    }
    return G;
  }

  /**
   * Banded Newton solver (exact O(n) Cholesky per strand; automatically uses joint 4-DOF (x, theta)
   * solve on strands with `twist > 0`).
   */
  newton(iterations = 1) {
    const { S } = this, { n, x } = S, Sg = n - 1, M = (n - 2) * 3, A = this.A, b = this.b, d = this.d;
    const Dl = new Float64Array(6), Q = this.Q, H9 = new Float64Array(9), g3 = new Float64Array(3);

    const add = (i, j, k, a00, a01, a02, a10, a11, a12, a20, a21, a22) => {
      if (i < 2) return;
      const r = (i - 2) * 3;
      if (j < 2) {
        const c = j * 3;
        b[r] -= k * (a00 * Dl[c] + a01 * Dl[c + 1] + a02 * Dl[c + 2]);
        b[r + 1] -= k * (a10 * Dl[c] + a11 * Dl[c + 1] + a12 * Dl[c + 2]);
        b[r + 2] -= k * (a20 * Dl[c] + a21 * Dl[c + 1] + a22 * Dl[c + 2]);
        return;
      }
      const off = (i - j) * 3, p = r * BAND;
      A[p + off] += k * a00; A[p + BAND + off + 1] += k * a10; A[p + BAND + off] += k * a11;
      A[p + 2 * BAND + off + 2] += k * a20; A[p + 2 * BAND + off + 1] += k * a21; A[p + 2 * BAND + off] += k * a22;
      if (off) { A[p + off - 1] += k * a01; A[p + off - 2] += k * a02; A[p + BAND + off - 1] += k * a12; }
    };
    const push = (i, gx, gy, gz) => {
      if (i < 2) return;
      const r = (i - 2) * 3;
      b[r] -= gx; b[r + 1] -= gy; b[r + 2] -= gz;
    };

    for (let it = 0; it < iterations; it++) {
      for (let s = 0; s < S.count; s++) {
        if (this.hasTwist(s)) {
          this.ensureDer().solveJointStrand(s, this, this.bStiff[s], this.tStiff[s]);
          continue;
        }
        const base = s * n * 3, ks = this.ks[s], kb = this.kb[s], l0 = S.h[s];
        for (let k = 0; k < 6; k++) Dl[k] = this.D[s * 6 + k] - d[base + k];
        A.fill(0); b.fill(0);

        for (let i = 2; i < n; i++) {
          const q = s * n + i, o = q * 3, r = (i - 2) * 3;
          g3[0] = g3[1] = g3[2] = 0;
          this.pointTermEval(q, o, d, g3, H9);
          b[r] -= g3[0]; b[r + 1] -= g3[1]; b[r + 2] -= g3[2];
          add(i, i, 1, H9[0], H9[1], H9[2], H9[3], H9[4], H9[5], H9[6], H9[7], H9[8]);
        }

        for (let j = 1; j < Sg; j++) {
          const o = base + j * 3;
          const ex = x[o + 3] + d[o + 3] - x[o] - d[o];
          const ey = x[o + 4] + d[o + 4] - x[o + 1] - d[o + 1];
          const ez = x[o + 5] + d[o + 5] - x[o + 2] - d[o + 2];
          const l = Math.sqrt(ex * ex + ey * ey + ez * ez) || 1e-9;
          const tx = ex / l, ty = ey / l, tz = ez / l, T = ks * (l - l0), gg = Math.max(0, T / l), aa = ks - gg;
          push(j + 1, T * tx, T * ty, T * tz);
          push(j, -T * tx, -T * ty, -T * tz);
          const xx = gg + aa * tx * tx, yy = gg + aa * ty * ty, zz = gg + aa * tz * tz;
          const xy = aa * tx * ty, xz = aa * tx * tz, yz = aa * ty * tz;
          add(j, j, 1, xx, xy, xz, xy, yy, yz, xz, yz, zz);
          add(j + 1, j + 1, 1, xx, xy, xz, xy, yy, yz, xz, yz, zz);
          add(j + 1, j, -1, xx, xy, xz, xy, yy, yz, xz, yz, zz);
        }

        for (let k = 1; k < Sg; k++) {
          const g = (s * n + k) * 9, o = base + k * 3;
          const ax = x[o] + d[o] - x[o - 3] - d[o - 3];
          const ay = x[o + 1] + d[o + 1] - x[o - 2] - d[o - 2];
          const az = x[o + 2] + d[o + 2] - x[o - 1] - d[o - 1];
          const rx = kb * (x[o + 3] + d[o + 3] - x[o] - d[o] - (Q[g] * ax + Q[g + 1] * ay + Q[g + 2] * az));
          const ry = kb * (x[o + 4] + d[o + 4] - x[o + 1] - d[o + 1] - (Q[g + 3] * ax + Q[g + 4] * ay + Q[g + 5] * az));
          const rz = kb * (x[o + 5] + d[o + 5] - x[o + 2] - d[o + 2] - (Q[g + 6] * ax + Q[g + 7] * ay + Q[g + 8] * az));
          const qx = Q[g] * rx + Q[g + 3] * ry + Q[g + 6] * rz;
          const qy = Q[g + 1] * rx + Q[g + 4] * ry + Q[g + 7] * rz;
          const qz = Q[g + 2] * rx + Q[g + 5] * ry + Q[g + 8] * rz;
          push(k + 1, rx, ry, rz); push(k, -rx - qx, -ry - qy, -rz - qz); push(k - 1, qx, qy, qz);
          add(k - 1, k - 1, kb, 1, 0, 0, 0, 1, 0, 0, 0, 1);
          add(k + 1, k + 1, kb, 1, 0, 0, 0, 1, 0, 0, 0, 1);
          add(k, k, kb, 2 + 2 * Q[g], Q[g + 1] + Q[g + 3], Q[g + 2] + Q[g + 6], Q[g + 1] + Q[g + 3], 2 + 2 * Q[g + 4], Q[g + 5] + Q[g + 7], Q[g + 2] + Q[g + 6], Q[g + 5] + Q[g + 7], 2 + 2 * Q[g + 8]);
          add(k, k - 1, -kb, 1 + Q[g], Q[g + 1], Q[g + 2], Q[g + 3], 1 + Q[g + 4], Q[g + 5], Q[g + 6], Q[g + 7], 1 + Q[g + 8]);
          add(k + 1, k, -kb, 1 + Q[g], Q[g + 1], Q[g + 2], Q[g + 3], 1 + Q[g + 4], Q[g + 5], Q[g + 6], Q[g + 7], 1 + Q[g + 8]);
          add(k + 1, k - 1, kb, Q[g], Q[g + 1], Q[g + 2], Q[g + 3], Q[g + 4], Q[g + 5], Q[g + 6], Q[g + 7], Q[g + 8]);
        }

        if (this.more > 0) for (let i = 2, L = this.loss; i < n; i++) {
          g3[0] = g3[1] = g3[2] = 0; this.lossAt(s, i, g3); push(i, g3[0], g3[1], g3[2]);
          for (let j = i - 2; j <= i; j++) { const e = (s * n + i) * 27 + (i - j) * 9; add(i, j, 1, L[e], L[e + 1], L[e + 2], L[e + 3], L[e + 4], L[e + 5], L[e + 6], L[e + 7], L[e + 8]); }
        }
        bandSolve(A, b, M);
        for (let k = 0; k < 6; k++) d[base + k] += Dl[k];
        for (let r = 0; r < M; r++) d[base + 6 + r] += b[r];
      }
    }
    this.stats.iterations = iterations;
    return d;
  }

  /** Commit frame-invariant DER material directors when `x` advances to `xNew`. */
  commitTwist(xNew) {
    if (this.der) this.der.commitStep(xNew, this.S.frames);
  }

  /**
   * Vertex Block Descent: 3-colour per-vertex 3 x 3 Newton steps on the exact same energy.
   */
  vbd(iterations = 10, { linear = false } = {}) {
    const { S } = this, { n, x } = S, Sg = n - 1, d = this.d;
    const H9 = new Float64Array(9), G = new Float64Array(3), step = new Float64Array(3);
    const p = [0, 0, 0], a = [0, 0, 0], b = [0, 0, 0];
    this.placeHeld();
    const lin = linear ? (this._lin ?? (this._lin = new Float64Array(S.count * n * 4))) : null;
    if (linear) {
      for (let s = 0; s < S.count; s++) {
        for (let j = 1; j < Sg; j++) {
          const o = (s * n + j) * 3;
          const ex = x[o + 3] - x[o], ey = x[o + 4] - x[o + 1], ez = x[o + 5] - x[o + 2];
          const l = Math.hypot(ex, ey, ez) || 1e-9, T = this.ks[s] * (l - S.h[s]), w = (s * n + j) * 4;
          lin[w] = T; lin[w + 1] = ex / l; lin[w + 2] = ey / l; lin[w + 3] = ez / l;
        }
      }
    }
    for (let it = 0; it < iterations; it++) {
      for (let colour = 0; colour < 3; colour++) {
        for (let s = 0; s < S.count; s++) {
          const ks = this.ks[s], kb = this.kb[s], l0 = S.h[s];
          for (let i = 2 + ((colour + 1) % 3); i < n; i += 3) {
            const q = s * n + i, o = q * 3;
            G[0] = G[1] = G[2] = 0;
            this.pointTermEval(q, o, d, G, H9);

            for (const j of [i - 1, i]) {
              if (j < 1 || j >= Sg) continue;
              const sign = j === i ? -1 : 1;
              let gx, gy, gz, tx, ty, tz, gg, aa;
              if (linear) {
                const w = (s * n + j) * 4, T = lin[w];
                tx = lin[w + 1]; ty = lin[w + 2]; tz = lin[w + 3];
                const o0 = (s * n + j) * 3;
                const l = Math.hypot(x[o0 + 3] - x[o0], x[o0 + 4] - x[o0 + 1], x[o0 + 5] - x[o0 + 2]) || 1e-9;
                gg = Math.max(0, T / l); aa = ks - gg;
                const ddx = d[o0 + 3] - d[o0], ddy = d[o0 + 4] - d[o0 + 1], ddz = d[o0 + 5] - d[o0 + 2];
                const td = tx * ddx + ty * ddy + tz * ddz;
                gx = T * tx + gg * ddx + aa * td * tx;
                gy = T * ty + gg * ddy + aa * td * ty;
                gz = T * tz + gg * ddz + aa * td * tz;
              } else {
                this.at(s, j, a); this.at(s, j + 1, b);
                const ex = b[0] - a[0], ey = b[1] - a[1], ez = b[2] - a[2], l = Math.hypot(ex, ey, ez) || 1e-9;
                const T = ks * (l - l0);
                tx = ex / l; ty = ey / l; tz = ez / l;
                gg = Math.max(0, T / l); aa = ks - gg;
                gx = T * tx; gy = T * ty; gz = T * tz;
              }
              G[0] += sign * gx; G[1] += sign * gy; G[2] += sign * gz;
              H9[0] += gg + aa * tx * tx; H9[4] += gg + aa * ty * ty; H9[8] += gg + aa * tz * tz;
              H9[1] += aa * tx * ty; H9[3] += aa * tx * ty;
              H9[2] += aa * tx * tz; H9[6] += aa * tx * tz;
              H9[5] += aa * ty * tz; H9[7] += aa * ty * tz;
            }

            for (let k = i - 1; k <= i + 1; k++) {
              if (k < 1 || k >= Sg) continue;
              this.at(s, k - 1, p); this.at(s, k, a); this.at(s, k + 1, b);
              const Q = this.Q, g9 = (s * n + k) * 9, ex = a[0] - p[0], ey = a[1] - p[1], ez = a[2] - p[2];
              const rx = kb * (b[0] - a[0] - (Q[g9] * ex + Q[g9 + 1] * ey + Q[g9 + 2] * ez));
              const ry = kb * (b[1] - a[1] - (Q[g9 + 3] * ex + Q[g9 + 4] * ey + Q[g9 + 5] * ez));
              const rz = kb * (b[2] - a[2] - (Q[g9 + 6] * ex + Q[g9 + 7] * ey + Q[g9 + 8] * ez));
              const qx = Q[g9] * rx + Q[g9 + 3] * ry + Q[g9 + 6] * rz;
              const qy = Q[g9 + 1] * rx + Q[g9 + 4] * ry + Q[g9 + 7] * rz;
              const qz = Q[g9 + 2] * rx + Q[g9 + 5] * ry + Q[g9 + 8] * rz;
              if (k === i - 1) {
                G[0] += rx; G[1] += ry; G[2] += rz;
                H9[0] += kb; H9[4] += kb; H9[8] += kb;
              } else if (k === i) {
                G[0] -= rx + qx; G[1] -= ry + qy; G[2] -= rz + qz;
                H9[0] += kb * (2 + 2 * Q[g9]); H9[4] += kb * (2 + 2 * Q[g9 + 4]); H9[8] += kb * (2 + 2 * Q[g9 + 8]);
                H9[1] += kb * (Q[g9 + 1] + Q[g9 + 3]); H9[3] += kb * (Q[g9 + 1] + Q[g9 + 3]);
                H9[2] += kb * (Q[g9 + 2] + Q[g9 + 6]); H9[6] += kb * (Q[g9 + 2] + Q[g9 + 6]);
                H9[5] += kb * (Q[g9 + 5] + Q[g9 + 7]); H9[7] += kb * (Q[g9 + 5] + Q[g9 + 7]);
              } else {
                G[0] += qx; G[1] += qy; G[2] += qz;
                H9[0] += kb; H9[4] += kb; H9[8] += kb;
              }
            }
            if (this.more > 0) { this.lossAt(s, i, G); for (let r = 0, L = this.loss; r < 9; r++) H9[r] += L[q * 27 + r]; }
            solveSym3(H9, G, step);
            d[o] -= step[0]; d[o + 1] -= step[1]; d[o + 2] -= step[2];
          }
        }
      }
    }
    this.stats.iterations = iterations;
    return d;
  }

  /**
   * Optional NeDO GNN preconditioner step on the rod graph followed by local Newton/VBD polish.
   */
  gnn(network, { gnnIterations = 1, polish = 'newton', polishIterations = 1 } = {}) {
    const { S, d } = this, { count, n } = S, N = count * n;
    this.placeHeld();
    if (network?.forward) {
      if (!this._gnn) {
        const pinned = new Uint8Array(N);
        for (let s = 0; s < count; s++) { pinned[s * n] = 1; pinned[s * n + 1] = 1; }
        this._gnn = {
          graph: buildRodChainGraph(count, n),
          pinned,
          grad64: new Float64Array(N * 3),
          grad32: new Float32Array(N * 3),
          upd32: new Float32Array(N * 3),
          rawGrad32: new Float32Array(N * 3),
          nextLogScale: new Float32Array(3),
          history: {
            lastGradient: new Float32Array(N * 3),
            lastUpdate: new Float32Array(N * 3),
            logScale: new Float32Array([Math.log(1e-4), Math.log(1e-4), Math.log(1e-4)]),
          },
        };
      }
      const g = this._gnn;
      for (let it = 0; it < gnnIterations; it++) {
        this.gradient(g.grad64, { moveHeld: false });
        for (let i = 0; i < N * 3; i++) g.grad32[i] = g.grad64[i];
        network.forward(g.grad32, g.history, g.pinned, g.graph, g.upd32, g.rawGrad32, g.nextLogScale);
        for (let s = 0; s < count; s++) {
          for (let i = 2; i < n; i++) {
            const o = (s * n + i) * 3;
            let ux = g.upd32[o], uy = g.upd32[o + 1], uz = g.upd32[o + 2];
            const ul = Math.hypot(ux, uy, uz);
            if (ul > 0.004) { const sc = 0.004 / ul; ux *= sc; uy *= sc; uz *= sc; }
            d[o] += ux; d[o + 1] += uy; d[o + 2] += uz;
          }
        }
        g.history.lastUpdate.set(g.upd32);
        g.history.lastGradient.set(g.rawGrad32);
        g.history.logScale.set(g.nextLogScale);
      }
    }
    if (polish === 'vbd') return this.vbd(polishIterations);
    return this.newton(polishIterations);
  }
}

export function bandSolve(A, b, M) {
  for (let r = 0; r < M; r++) {
    const p = r * BAND, from = r > 8 ? r - 8 : 0;
    for (let c = from; c <= r; c++) {
      let t = A[p + r - c];
      const q = c * BAND;
      for (let k = Math.max(from, c - 8); k < c; k++) t -= A[p + r - k] * A[q + c - k];
      A[p + r - c] = c === r ? Math.sqrt(Math.max(t, 1e-9)) : t / A[q];
    }
    let t = b[r];
    for (let k = from; k < r; k++) t -= A[p + r - k] * b[k];
    b[r] = t / A[p];
  }
  for (let r = M - 1; r >= 0; r--) {
    let t = b[r];
    for (let k = r + 1; k <= Math.min(M - 1, r + 8); k++) t -= A[k * BAND + k - r] * b[k];
    b[r] = t / A[r * BAND];
  }
  return b;
}

export function solveSym3(H, g, out) {
  const a = H[0], b = H[1], c = H[2], d = H[4], e = H[5], f = H[8];
  const A = d * f - e * e, B = c * e - b * f, C = b * e - c * d, det = a * A + b * B + c * C;
  if (!(Math.abs(det) > 1e-30)) {
    out[0] = g[0] / (a || 1); out[1] = g[1] / (d || 1); out[2] = g[2] / (f || 1);
    return out;
  }
  const D = a * f - c * c, E = b * c - a * e, F = a * d - b * b, i = 1 / det;
  out[0] = (A * g[0] + B * g[1] + C * g[2]) * i;
  out[1] = (B * g[0] + D * g[1] + E * g[2]) * i;
  out[2] = (C * g[0] + E * g[1] + F * g[2]) * i;
  return out;
}
