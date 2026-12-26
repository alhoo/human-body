// Discrete Elastic Rod (DER) twist & material-frame curvature coupling (Bergou et al. 2008),
// giving curly and coily hair rods true Kirchhoff super-helix extension and coiling mechanics.
//
// Solves centerline displacements d_i (i = 2..n-1) and material twist increments dtheta_j (j = 1..S-1,
// with theta_0 = 0 clamped at the root follicle) JOINTLY in a single O(n) banded Cholesky pass
// (half-bandwidth 11), and transports material directors frame-invariantly across Bishop frame updates.

const JBAND = 12; // lower-band width for interleaved [theta_1, d_2x, d_2y, d_2z, theta_2, d_3x, ...]

export function parallelTransport(t0x, t0y, t0z, t1x, t1y, t1z, vx, vy, vz, out) {
  const cx = t0y * t1z - t0z * t1y;
  const cy = t0z * t1x - t0x * t1z;
  const cz = t0x * t1y - t0y * t1x;
  const c = t0x * t1x + t0y * t1y + t0z * t1z;
  if (c > 0.999999999) {
    out[0] = vx; out[1] = vy; out[2] = vz;
    return out;
  }
  const k = 1 / Math.max(1e-8, 1 + c);
  const cv = cx * vx + cy * vy + cz * vz;
  out[0] = c * vx + (cy * vz - cz * vy) + k * cv * cx;
  out[1] = c * vy + (cz * vx - cx * vz) + k * cv * cy;
  out[2] = c * vz + (cx * vy - cy * vx) + k * cv * cz;
  return out;
}

function bandSolve12(A, b, M) {
  for (let r = 0; r < M; r++) {
    const p = r * JBAND, from = r >= JBAND ? r - (JBAND - 1) : 0;
    for (let c = from; c <= r; c++) {
      let t = A[p + r - c];
      const q = c * JBAND;
      for (let k = Math.max(from, c - (JBAND - 1)); k < c; k++) t -= A[p + r - k] * A[q + c - k];
      A[p + r - c] = c === r ? Math.sqrt(Math.max(t, 1e-11)) : t / A[q];
    }
    let t = b[r];
    for (let k = from; k < r; k++) t -= A[p + r - k] * b[k];
    b[r] = t / A[p];
  }
  for (let r = M - 1; r >= 0; r--) {
    let t = b[r];
    for (let k = r + 1; k <= Math.min(M - 1, r + (JBAND - 1)); k++) t -= A[k * JBAND + k - r] * b[k];
    b[r] = t / A[r * JBAND];
  }
  return b;
}

export class DerTwistState {
  constructor(count, n) {
    this.count = count;
    this.n = n;
    const S = n - 1;
    this.theta = new Float64Array(count * S); // current material twist angles relative to S.frames
    this.dTheta = new Float64Array(count * S); // step increment during nonlinear iterations
    this.omegaBar = new Float64Array(count * n * 4);
    this.mBar = new Float64Array(count * n);
    this.matDir = new Float64Array(count * S * 3); // world-space m1 director for drift-free frame updates
    const M = (S - 1) + (n - 2) * 3; // 4 * n - 8 unknowns per strand
    this.JA = new Float64Array(Math.max(1, M) * JBAND);
    this.Jb = new Float64Array(Math.max(1, M));
    this._diag = new Float64Array(S);
    this._off = new Float64Array(S);
    this._rhs = new Float64Array(S);
  }

  /** Record intrinsic rest material curvatures & twist from unloaded rest frames (or settled curvature). */
  initRest(restFrames, natural = null) {
    const { count, n } = this, S = n - 1;
    this.theta.fill(0);
    this.dTheta.fill(0);
    this.mBar.fill(0);
    const pt = [0, 0, 0];
    for (let s = 0; s < count; s++) {
      for (let j = 0; j < S; j++) {
        const f = (s * S + j) * 9;
        this.matDir[(s * S + j) * 3] = restFrames[f + 3];
        this.matDir[(s * S + j) * 3 + 1] = restFrames[f + 4];
        this.matDir[(s * S + j) * 3 + 2] = restFrames[f + 5];
      }
      for (let k = 1; k < S; k++) {
        const f0 = (s * S + k - 1) * 9, f1 = f0 + 9;
        const t0x = restFrames[f0], t0y = restFrames[f0 + 1], t0z = restFrames[f0 + 2];
        const u0x = restFrames[f0 + 3], u0y = restFrames[f0 + 4], u0z = restFrames[f0 + 5];
        const v0x = restFrames[f0 + 6], v0y = restFrames[f0 + 7], v0z = restFrames[f0 + 8];
        // If gravity-precompensated `natural` direction exists at vertex k, use it as the unloaded tangent t1
        let t1x = restFrames[f1], t1y = restFrames[f1 + 1], t1z = restFrames[f1 + 2];
        let u1x = restFrames[f1 + 3], u1y = restFrames[f1 + 4], u1z = restFrames[f1 + 5];
        let v1x = restFrames[f1 + 6], v1y = restFrames[f1 + 7], v1z = restFrames[f1 + 8];
        if (natural) {
          const no = (s * n + k) * 3;
          const d0 = natural[no], d1 = natural[no + 1], d2 = natural[no + 2];
          if (d0 * d0 + d1 * d1 + d2 * d2 > 0.5) {
            t1x = d0 * t0x + d1 * u0x + d2 * v0x;
            t1y = d0 * t0y + d1 * u0y + d2 * v0y;
            t1z = d0 * t0z + d1 * u0z + d2 * v0z;
            const tl = Math.hypot(t1x, t1y, t1z) || 1;
            t1x /= tl; t1y /= tl; t1z /= tl;
            parallelTransport(t0x, t0y, t0z, t1x, t1y, t1z, u0x, u0y, u0z, pt);
            const dt = pt[0] * t1x + pt[1] * t1y + pt[2] * t1z;
            u1x = pt[0] - dt * t1x; u1y = pt[1] - dt * t1y; u1z = pt[2] - dt * t1z;
            const ul = Math.hypot(u1x, u1y, u1z) || 1;
            u1x /= ul; u1y /= ul; u1z /= ul;
            v1x = t1y * u1z - t1z * u1y; v1y = t1z * u1x - t1x * u1z; v1z = t1x * u1y - t1y * u1x;
          }
        }
        const denom = Math.max(1e-6, 1 + t0x * t1x + t0y * t1y + t0z * t1z);
        const kbx = (2 * (t0y * t1z - t0z * t1y)) / denom;
        const kby = (2 * (t0z * t1x - t0x * t1z)) / denom;
        const kbz = (2 * (t0x * t1y - t0y * t1x)) / denom;

        const o = (s * n + k) * 4;
        this.omegaBar[o] = kbx * v0x + kby * v0y + kbz * v0z;
        this.omegaBar[o + 1] = -(kbx * u0x + kby * u0y + kbz * u0z);
        this.omegaBar[o + 2] = kbx * v1x + kby * v1y + kbz * v1z;
        this.omegaBar[o + 3] = -(kbx * u1x + kby * u1y + kbz * u1z);

        parallelTransport(t0x, t0y, t0z, t1x, t1y, t1z, u0x, u0y, u0z, pt);
        const cosP = pt[0] * u1x + pt[1] * u1y + pt[2] * u1z;
        const sinP = pt[0] * v1x + pt[1] * v1y + pt[2] * v1z;
        this.mBar[s * n + k] = -Math.atan2(sinP, cosP);
      }
    }
  }

  /** Re-express stored physical material directors `matDir` as angles `theta` in newly carried Bishop frames `F`. */
  syncAfterCarry(F, R = null, restFrames = null) {
    const { count, n, theta, matDir } = this, S = n - 1;
    for (let s = 0; s < count; s++) {
      theta[s * S] = 0;
      if (R && restFrames) {
        const f = s * S * 9;
        const a = restFrames[f + 3], b = restFrames[f + 4], c = restFrames[f + 5];
        matDir[s * S * 3] = R[0] * a + R[1] * b + R[2] * c;
        matDir[s * S * 3 + 1] = R[3] * a + R[4] * b + R[5] * c;
        matDir[s * S * 3 + 2] = R[6] * a + R[7] * b + R[8] * c;
      } else {
        const f = s * S * 9;
        matDir[s * S * 3] = F[f + 3];
        matDir[s * S * 3 + 1] = F[f + 4];
        matDir[s * S * 3 + 2] = F[f + 5];
      }
      for (let j = 1; j < S; j++) {
        const f = (s * S + j) * 9, m = (s * S + j) * 3;
        const mx = matDir[m], my = matDir[m + 1], mz = matDir[m + 2];
        const cu = mx * F[f + 3] + my * F[f + 4] + mz * F[f + 5];
        const cv = mx * F[f + 6] + my * F[f + 7] + mz * F[f + 8];
        theta[s * S + j] = Math.atan2(cv, cu);
      }
    }
    this.dTheta.fill(0);
  }

  /** Commit material directors `matDir` at the end of a step `x_new = x_old + d` using old reference frames `F0`. */
  commitStep(xNew, F0) {
    const { count, n, theta, dTheta, matDir } = this, S = n - 1;
    const u = [0, 0, 0];
    for (let s = 0; s < count; s++) {
      const base = s * n * 3;
      for (let j = 0; j < S; j++) {
        const th = j === 0 ? 0 : theta[s * S + j] + dTheta[s * S + j];
        theta[s * S + j] = th;
        dTheta[s * S + j] = 0;
        const o = base + j * 3, f = (s * S + j) * 9;
        const ex = xNew[o + 3] - xNew[o], ey = xNew[o + 4] - xNew[o + 1], ez = xNew[o + 5] - xNew[o + 2];
        const l = Math.hypot(ex, ey, ez) || 1e-12;
        const tx = ex / l, ty = ey / l, tz = ez / l;
        parallelTransport(F0[f], F0[f + 1], F0[f + 2], tx, ty, tz, F0[f + 3], F0[f + 4], F0[f + 5], u);
        const dt = u[0] * tx + u[1] * ty + u[2] * tz;
        let ux = u[0] - dt * tx, uy = u[1] - dt * ty, uz = u[2] - dt * tz;
        const ul = Math.hypot(ux, uy, uz) || 1; ux /= ul; uy /= ul; uz /= ul;
        const vx = ty * uz - tz * uy, vy = tz * ux - tx * uz, vz = tx * uy - ty * ux;
        const c = Math.cos(th), sn = Math.sin(th), m = (s * S + j) * 3;
        matDir[m] = c * ux + sn * vx;
        matDir[m + 1] = c * uy + sn * vy;
        matDir[m + 2] = c * uz + sn * vz;
      }
    }
  }

  /** Evaluate the 5 weighted DER residuals `[wB*dw0, wB*dw1, wB*dw2, wB*dw3, wC*mk]` at vertex `k` of strand `s`. */
  evalHinge(s, k, e0x, e0y, e0z, e1x, e1y, e1z, th0, th1, F0, wB, wC, outR) {
    const { n, omegaBar, mBar } = this, S = n - 1;
    const f0 = (s * S + k - 1) * 9, f1 = f0 + 9;
    const l0 = Math.hypot(e0x, e0y, e0z) || 1e-12, l1 = Math.hypot(e1x, e1y, e1z) || 1e-12;
    const t0x = e0x / l0, t0y = e0y / l0, t0z = e0z / l0;
    const t1x = e1x / l1, t1y = e1y / l1, t1z = e1z / l1;
    const u0p = [0, 0, 0], u1p = [0, 0, 0], pt = [0, 0, 0];

    parallelTransport(F0[f0], F0[f0 + 1], F0[f0 + 2], t0x, t0y, t0z, F0[f0 + 3], F0[f0 + 4], F0[f0 + 5], u0p);
    const d0 = u0p[0] * t0x + u0p[1] * t0y + u0p[2] * t0z;
    let u0x = u0p[0] - d0 * t0x, u0y = u0p[1] - d0 * t0y, u0z = u0p[2] - d0 * t0z;
    const ul0 = Math.hypot(u0x, u0y, u0z) || 1; u0x /= ul0; u0y /= ul0; u0z /= ul0;
    const v0x = t0y * u0z - t0z * u0y, v0y = t0z * u0x - t0x * u0z, v0z = t0x * u0y - t0y * u0x;

    parallelTransport(F0[f1], F0[f1 + 1], F0[f1 + 2], t1x, t1y, t1z, F0[f1 + 3], F0[f1 + 4], F0[f1 + 5], u1p);
    const d1 = u1p[0] * t1x + u1p[1] * t1y + u1p[2] * t1z;
    let u1x = u1p[0] - d1 * t1x, u1y = u1p[1] - d1 * t1y, u1z = u1p[2] - d1 * t1z;
    const ul1 = Math.hypot(u1x, u1y, u1z) || 1; u1x /= ul1; u1y /= ul1; u1z /= ul1;
    const v1x = t1y * u1z - t1z * u1y, v1y = t1z * u1x - t1x * u1z, v1z = t1x * u1y - t1y * u1x;

    const denom = Math.max(1e-6, 1 + t0x * t1x + t0y * t1y + t0z * t1z);
    const kbx = (2 * (t0y * t1z - t0z * t1y)) / denom;
    const kby = (2 * (t0z * t1x - t0x * t1z)) / denom;
    const kbz = (2 * (t0x * t1y - t0y * t1x)) / denom;

    const c0 = Math.cos(th0), s0 = Math.sin(th0), c1 = Math.cos(th1), s1 = Math.sin(th1);
    const m1_0x = c0 * u0x + s0 * v0x, m1_0y = c0 * u0y + s0 * v0y, m1_0z = c0 * u0z + s0 * v0z;
    const m2_0x = -s0 * u0x + c0 * v0x, m2_0y = -s0 * u0y + c0 * v0y, m2_0z = -s0 * u0z + c0 * v0z;
    const m1_1x = c1 * u1x + s1 * v1x, m1_1y = c1 * u1y + s1 * v1y, m1_1z = c1 * u1z + s1 * v1z;
    const m2_1x = -s1 * u1x + c1 * v1x, m2_1y = -s1 * u1y + c1 * v1y, m2_1z = -s1 * u1z + c1 * v1z;

    const o = (s * n + k) * 4;
    outR[0] = wB * ((kbx * m2_0x + kby * m2_0y + kbz * m2_0z) - omegaBar[o]);
    outR[1] = wB * (-(kbx * m1_0x + kby * m1_0y + kbz * m1_0z) - omegaBar[o + 1]);
    outR[2] = wB * ((kbx * m2_1x + kby * m2_1y + kbz * m2_1z) - omegaBar[o + 2]);
    outR[3] = wB * (-(kbx * m1_1x + kby * m1_1y + kbz * m1_1z) - omegaBar[o + 3]);

    parallelTransport(t0x, t0y, t0z, t1x, t1y, t1z, u0x, u0y, u0z, pt);
    const Pk = Math.atan2(pt[0] * v1x + pt[1] * v1y + pt[2] * v1z, pt[0] * u1x + pt[1] * u1y + pt[2] * u1z);
    outR[4] = wC * (th1 - th0 - Pk - mBar[s * n + k]);
  }

  /** Equilibrate `dTheta` for strand `s` at fixed centerline `x + d` (for `energy()` and `gradient()` queries). */
  equilibrateStrandTwist(s, x, d, F0, B, C, h) {
    const { n, theta, dTheta, _diag: diag, _off: off, _rhs: rhs } = this, S = n - 1, M = S - 1;
    if (M < 1) return;
    const base = s * n * 3, invH = 1 / h, wB = Math.sqrt(0.5 * B * invH), wC = Math.sqrt(C * invH);
    const r0 = new Float64Array(5), rp = new Float64Array(5);
    const epsT = 1e-7;
    for (let it = 0; it < 4; it++) {
      diag.fill(1e-12, 0, M); off.fill(0, 0, M); rhs.fill(0, 0, M);
      for (let k = 1; k < S; k++) {
        const o0 = base + (k - 1) * 3, o1 = base + k * 3, o2 = base + (k + 1) * 3;
        const e0x = x[o1] + d[o1] - x[o0] - d[o0], e0y = x[o1 + 1] + d[o1 + 1] - x[o0 + 1] - d[o0 + 1], e0z = x[o1 + 2] + d[o1 + 2] - x[o0 + 2] - d[o0 + 2];
        const e1x = x[o2] + d[o2] - x[o1] - d[o1], e1y = x[o2 + 1] + d[o2 + 1] - x[o1 + 1] - d[o1 + 1], e1z = x[o2 + 2] + d[o2 + 2] - x[o1 + 2] - d[o1 + 2];
        const th0 = k - 1 === 0 ? 0 : theta[s * S + k - 1] + dTheta[s * S + k - 1];
        const th1 = theta[s * S + k] + dTheta[s * S + k];
        this.evalHinge(s, k, e0x, e0y, e0z, e1x, e1y, e1z, th0, th1, F0, wB, wC, r0);

        let j0 = [0, 0, 0, 0, 0], j1 = [0, 0, 0, 0, 0];
        if (k - 1 >= 1) {
          this.evalHinge(s, k, e0x, e0y, e0z, e1x, e1y, e1z, th0 + epsT, th1, F0, wB, wC, rp);
          j0 = [0, 1, 2, 3, 4].map((q) => (rp[q] - r0[q]) / epsT);
        }
        this.evalHinge(s, k, e0x, e0y, e0z, e1x, e1y, e1z, th0, th1 + epsT, F0, wB, wC, rp);
        j1 = [0, 1, 2, 3, 4].map((q) => (rp[q] - r0[q]) / epsT);

        let g1 = 0, h11 = 0, g0 = 0, h00 = 0, h01 = 0;
        for (let q = 0; q < 5; q++) {
          g1 += j1[q] * r0[q]; h11 += j1[q] * j1[q];
          if (k - 1 >= 1) { g0 += j0[q] * r0[q]; h00 += j0[q] * j0[q]; h01 += j0[q] * j1[q]; }
        }
        rhs[k - 1] -= g1; diag[k - 1] += h11;
        if (k - 1 >= 1) { rhs[k - 2] -= g0; diag[k - 2] += h00; off[k - 2] += h01; }
      }
      for (let i = 1; i < M; i++) {
        const f = off[i - 1] / diag[i - 1];
        diag[i] = Math.max(1e-12, diag[i] - f * off[i - 1]);
        rhs[i] -= f * rhs[i - 1];
      }
      rhs[M - 1] /= diag[M - 1];
      for (let i = M - 2; i >= 0; i--) rhs[i] = (rhs[i] - off[i] * rhs[i + 1]) / diag[i];
      let mx = 0;
      for (let j = 1; j < S; j++) { dTheta[s * S + j] += rhs[j - 1]; mx = Math.max(mx, Math.abs(rhs[j - 1])); }
      if (mx < 1e-11) break;
    }
  }

  strandEnergy(s, x, d, F0, B, C, h) {
    const { n, theta, dTheta } = this, S = n - 1, base = s * n * 3;
    this.equilibrateStrandTwist(s, x, d, F0, B, C, h);
    const invH = 1 / h, wB = Math.sqrt(0.5 * B * invH), wC = Math.sqrt(C * invH);
    const r0 = new Float64Array(5);
    let E = 0;
    for (let k = 1; k < S; k++) {
      const o0 = base + (k - 1) * 3, o1 = base + k * 3, o2 = base + (k + 1) * 3;
      const e0x = x[o1] + d[o1] - x[o0] - d[o0], e0y = x[o1 + 1] + d[o1 + 1] - x[o0 + 1] - d[o0 + 1], e0z = x[o1 + 2] + d[o1 + 2] - x[o0 + 2] - d[o0 + 2];
      const e1x = x[o2] + d[o2] - x[o1] - d[o1], e1y = x[o2 + 1] + d[o2 + 1] - x[o1 + 1] - d[o1 + 1], e1z = x[o2 + 2] + d[o2 + 2] - x[o1 + 2] - d[o1 + 2];
      const th0 = k - 1 === 0 ? 0 : theta[s * S + k - 1] + dTheta[s * S + k - 1];
      const th1 = theta[s * S + k] + dTheta[s * S + k];
      this.evalHinge(s, k, e0x, e0y, e0z, e1x, e1y, e1z, th0, th1, F0, wB, wC, r0);
      for (let q = 0; q < 5; q++) E += 0.5 * r0[q] * r0[q];
    }
    return E;
  }

  addStrandGradient(s, x, d, F0, B, C, h, G) {
    const { n, theta, dTheta } = this, S = n - 1, base = s * n * 3;
    this.equilibrateStrandTwist(s, x, d, F0, B, C, h);
    const invH = 1 / h, wB = Math.sqrt(0.5 * B * invH), wC = Math.sqrt(C * invH);
    const r0 = new Float64Array(5), rp = new Float64Array(5), rm = new Float64Array(5);
    const eps = 1e-7 * Math.max(1e-3, h), inv2Eps = 1 / (2 * eps);
    for (let k = 1; k < S; k++) {
      const o0 = base + (k - 1) * 3, o1 = base + k * 3, o2 = base + (k + 1) * 3;
      const e = [
        x[o1] + d[o1] - x[o0] - d[o0], x[o1 + 1] + d[o1 + 1] - x[o0 + 1] - d[o0 + 1], x[o1 + 2] + d[o1 + 2] - x[o0 + 2] - d[o0 + 2],
        x[o2] + d[o2] - x[o1] - d[o1], x[o2 + 1] + d[o2 + 1] - x[o1 + 1] - d[o1 + 1], x[o2 + 2] + d[o2 + 2] - x[o1 + 2] - d[o1 + 2],
      ];
      const th0 = k - 1 === 0 ? 0 : theta[s * S + k - 1] + dTheta[s * S + k - 1];
      const th1 = theta[s * S + k] + dTheta[s * S + k];
      this.evalHinge(s, k, e[0], e[1], e[2], e[3], e[4], e[5], th0, th1, F0, wB, wC, r0);
      const ge = [0, 0, 0, 0, 0, 0];
      for (let c = 0; c < 6; c++) {
        e[c] += eps;
        this.evalHinge(s, k, e[0], e[1], e[2], e[3], e[4], e[5], th0, th1, F0, wB, wC, rp);
        e[c] -= 2 * eps;
        this.evalHinge(s, k, e[0], e[1], e[2], e[3], e[4], e[5], th0, th1, F0, wB, wC, rm);
        e[c] += eps;
        let sum = 0;
        for (let q = 0; q < 5; q++) sum += ((rp[q] - rm[q]) * inv2Eps) * r0[q];
        ge[c] = sum;
      }
      G[o0] -= ge[0]; G[o0 + 1] -= ge[1]; G[o0 + 2] -= ge[2];
      G[o1] += ge[0] - ge[3]; G[o1 + 1] += ge[1] - ge[4]; G[o1 + 2] += ge[2] - ge[5];
      G[o2] += ge[3]; G[o2 + 1] += ge[4]; G[o2 + 2] += ge[5];
    }
  }

  /**
   * Joint O(n) banded Newton step for strand `s` solving centerline `d` and material twist `dTheta` simultaneously!
   * Interleaved variable layout (length M = 4*n - 8):
   *   edge twist j in [1..S-1] -> idx = 4 * (j - 1)
   *   vertex disp i in [2..n-1], coord a in [0..2] -> idx = 4 * (i - 2) + 1 + a
   */
  solveJointStrand(s, rodStep, B, C) {
    const { S } = rodStep, { n, x } = S, Sg = n - 1, base = s * n * 3, h = S.h[s], ks = rodStep.ks[s];
    const M = 4 * n - 8;
    const A = this.JA, b = this.Jb, d = rodStep.d, F0 = S.frames;
    const Dl = new Float64Array(6);
    for (let k = 0; k < 6; k++) Dl[k] = rodStep.D[s * 6 + k] - d[base + k];
    A.fill(0, 0, M * JBAND);
    b.fill(0, 0, M);

    const vIdx = (i, a) => (i < 2 ? -1 : 4 * (i - 2) + 1 + a);
    const tIdx = (j) => (j < 1 ? -1 : 4 * (j - 1));
    const addEntry = (row, col, val) => {
      if (row < 0 || col < 0 || col > row) return;
      const off = row - col;
      if (off < JBAND) A[row * JBAND + off] += val;
    };

    // 1. Point terms (inertia, gravity, pull, linear + quadratic aero drag, grip, contact)
    const H9 = new Float64Array(9), g3 = new Float64Array(3);
    for (let i = 2; i < n; i++) {
      const q = s * n + i, o = q * 3;
      g3[0] = g3[1] = g3[2] = 0;
      rodStep.pointTermEval(q, o, d, g3, H9);
      for (let a = 0; a < 3; a++) {
        const r = vIdx(i, a);
        b[r] -= g3[a];
        for (let c = 0; c <= a; c++) addEntry(r, vIdx(i, c), H9[a * 3 + c]);
      }
    }

    // 2. Stretch terms on segment j in [1..Sg-1]
    for (let j = 1; j < Sg; j++) {
      const o = base + j * 3;
      const ex = x[o + 3] + d[o + 3] - x[o] - d[o];
      const ey = x[o + 4] + d[o + 4] - x[o + 1] - d[o + 1];
      const ez = x[o + 5] + d[o + 5] - x[o + 2] - d[o + 2];
      const l = Math.hypot(ex, ey, ez) || 1e-9;
      const tx = ex / l, ty = ey / l, tz = ez / l;
      const T = ks * (l - h), gg = Math.max(0, T / l), aa = ks - gg;
      const K = [
        gg + aa * tx * tx, aa * tx * ty, aa * tx * tz,
        aa * tx * ty, gg + aa * ty * ty, aa * ty * tz,
        aa * tx * tz, aa * ty * tz, gg + aa * tz * tz,
      ];
      const f = [T * tx, T * ty, T * tz];
      for (let a = 0; a < 3; a++) {
        const r1 = vIdx(j + 1, a), r0 = vIdx(j, a);
        if (r1 >= 0) b[r1] -= f[a];
        if (r0 >= 0) b[r0] += f[a];
        for (let c = 0; c < 3; c++) {
          const kVal = K[a * 3 + c];
          if (r0 >= 0 && c <= a) addEntry(r0, vIdx(j, c), kVal);
          if (r1 >= 0 && c <= a) addEntry(r1, vIdx(j + 1, c), kVal);
          if (r1 >= 0) {
            const c0 = vIdx(j, c);
            if (c0 >= 0) addEntry(r1, c0, -kVal);
            else b[r1] += kVal * Dl[j * 3 + c]; // j == 1 held point contribution
          }
        }
      }
    }

    // friction inside the hair (rods.js), against the way the points move; twist has none
    if (rodStep.more > 0) for (let i = 2, L = rodStep.loss; i < n; i++) {
      g3[0] = g3[1] = g3[2] = 0; rodStep.lossAt(s, i, g3);
      for (let a = 0; a < 3; a++) {
        const r = vIdx(i, a); b[r] -= g3[a];
        for (let j = i - 2; j <= i; j++) for (let c = 0, e = (s * n + i) * 27 + (i - j) * 9 + a * 3; c < 3; c++) {
          if (j < 2) b[r] -= L[e + c] * Dl[j * 3 + c]; else if (j < i || c <= a) addEntry(r, vIdx(j, c), L[e + c]);
        }
      }
    }

    // 3. Joint DER bending + twist hinges k in [1..Sg-1]
    const invH = 1 / h, wB = Math.sqrt(0.5 * B * invH), wC = Math.sqrt(C * invH);
    const r0 = new Float64Array(5), rp = new Float64Array(5), rm = new Float64Array(5);
    const Jv = new Float64Array(5 * 11); // 5 residuals x 11 local DOFs: [v_{k-1}(3), th_{k-1}(1), v_k(3), th_k(1), v_{k+1}(3)]
    const epsX = 1e-7 * Math.max(1e-3, h), inv2EpsX = 1 / (2 * epsX), epsT = 1e-7, inv2EpsT = 1 / (2 * epsT);
    const Je = new Float64Array(5 * 8); // wrt [e0(3), e1(3), th0, th1]

    for (let k = 1; k < Sg; k++) {
      const o0 = base + (k - 1) * 3, o1 = base + k * 3, o2 = base + (k + 1) * 3;
      const e = [
        x[o1] + d[o1] - x[o0] - d[o0], x[o1 + 1] + d[o1 + 1] - x[o0 + 1] - d[o0 + 1], x[o1 + 2] + d[o1 + 2] - x[o0 + 2] - d[o0 + 2],
        x[o2] + d[o2] - x[o1] - d[o1], x[o2 + 1] + d[o2 + 1] - x[o1 + 1] - d[o1 + 1], x[o2 + 2] + d[o2 + 2] - x[o1 + 2] - d[o1 + 2],
      ];
      const th0 = k - 1 === 0 ? 0 : this.theta[s * Sg + k - 1] + this.dTheta[s * Sg + k - 1];
      const th1 = this.theta[s * Sg + k] + this.dTheta[s * Sg + k];
      this.evalHinge(s, k, e[0], e[1], e[2], e[3], e[4], e[5], th0, th1, F0, wB, wC, r0);

      for (let c = 0; c < 6; c++) {
        e[c] += epsX;
        this.evalHinge(s, k, e[0], e[1], e[2], e[3], e[4], e[5], th0, th1, F0, wB, wC, rp);
        e[c] -= 2 * epsX;
        this.evalHinge(s, k, e[0], e[1], e[2], e[3], e[4], e[5], th0, th1, F0, wB, wC, rm);
        e[c] += epsX;
        for (let q = 0; q < 5; q++) Je[q * 8 + c] = (rp[q] - rm[q]) * inv2EpsX;
      }
      if (k - 1 >= 1) {
        this.evalHinge(s, k, e[0], e[1], e[2], e[3], e[4], e[5], th0 + epsT, th1, F0, wB, wC, rp);
        this.evalHinge(s, k, e[0], e[1], e[2], e[3], e[4], e[5], th0 - epsT, th1, F0, wB, wC, rm);
        for (let q = 0; q < 5; q++) Je[q * 8 + 6] = (rp[q] - rm[q]) * inv2EpsT;
      } else {
        for (let q = 0; q < 5; q++) Je[q * 8 + 6] = 0;
      }
      this.evalHinge(s, k, e[0], e[1], e[2], e[3], e[4], e[5], th0, th1 + epsT, F0, wB, wC, rp);
      this.evalHinge(s, k, e[0], e[1], e[2], e[3], e[4], e[5], th0, th1 - epsT, F0, wB, wC, rm);
      for (let q = 0; q < 5; q++) Je[q * 8 + 7] = (rp[q] - rm[q]) * inv2EpsT;

      // Map edge/twist Jacobian Je -> 11 local DOFs [v_{k-1}(0..2), th_{k-1}(3), v_k(4..6), th_k(7), v_{k+1}(8..10)]
      for (let q = 0; q < 5; q++) {
        const j8 = q * 8, j11 = q * 11;
        for (let a = 0; a < 3; a++) {
          Jv[j11 + a] = -Je[j8 + a];
          Jv[j11 + 4 + a] = Je[j8 + a] - Je[j8 + 3 + a];
          Jv[j11 + 8 + a] = Je[j8 + 3 + a];
        }
        Jv[j11 + 3] = Je[j8 + 6];
        Jv[j11 + 7] = Je[j8 + 7];
      }

      const globalIdx = [
        vIdx(k - 1, 0), vIdx(k - 1, 1), vIdx(k - 1, 2),
        tIdx(k - 1),
        vIdx(k, 0), vIdx(k, 1), vIdx(k, 2),
        tIdx(k),
        vIdx(k + 1, 0), vIdx(k + 1, 1), vIdx(k + 1, 2),
      ];
      const prescribed = [
        k - 1 < 2 ? Dl[(k - 1) * 3] : 0, k - 1 < 2 ? Dl[(k - 1) * 3 + 1] : 0, k - 1 < 2 ? Dl[(k - 1) * 3 + 2] : 0,
        0,
        k < 2 ? Dl[k * 3] : 0, k < 2 ? Dl[k * 3 + 1] : 0, k < 2 ? Dl[k * 3 + 2] : 0,
        0,
        0, 0, 0,
      ];

      for (let a = 0; a < 11; a++) {
        const ra = globalIdx[a];
        if (ra < 0) continue;
        let gradA = 0;
        for (let q = 0; q < 5; q++) gradA += Jv[q * 11 + a] * r0[q];
        b[ra] -= gradA;
        for (let c = 0; c < 11; c++) {
          let hAC = 0;
          for (let q = 0; q < 5; q++) hAC += Jv[q * 11 + a] * Jv[q * 11 + c];
          const rc = globalIdx[c];
          if (rc >= 0) {
            if (rc <= ra) addEntry(ra, rc, hAC);
          } else if (prescribed[c] !== 0) {
            b[ra] -= hAC * prescribed[c];
          }
        }
      }
      // Small twist regularization for numerical conditioning when curvature vanishes
      const rt = tIdx(k);
      if (rt >= 0) addEntry(rt, rt, 1e-10);
    }

    bandSolve12(A, b, M);
    for (let k = 0; k < 6; k++) d[base + k] += Dl[k];
    for (let j = 1; j < Sg; j++) this.dTheta[s * Sg + j] += b[tIdx(j)];
    for (let i = 2; i < n; i++) {
      for (let a = 0; a < 3; a++) d[base + i * 3 + a] += b[vIdx(i, a)];
    }
  }
}
