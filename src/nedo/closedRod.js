// Closed-loop 1D NeDO incremental-potential rod/string core (shared by necklace strings & closed hair loops).
// Uses the same `solveSym3` 3x3 block Newton primitive and NeDO GNN preconditioner protocol as `rods.js`,
// plus optional `WindField` aerodynamic drag so necklaces react to wind alongside hair.

import { solveSym3 } from './rods.js';

function hypot3(x, y, z) {
  return Math.sqrt(x * x + y * y + z * z);
}

export class ClosedRodStep {
  constructor({
    nodes,
    mass,
    hRest,
    ks,
    kb = 0,
    gravity = 9.81,
    contactRadius = 0.0055,
    contactK = 2200,
    friction = 0.20,
    aero = 0.35,
    lagFrictionLoad = false,
  }) {
    Object.assign(this, {
      N: nodes,
      mass,
      hRest,
      ks,
      kb,
      gravity,
      contactRadius,
      contactK,
      friction,
      aero,
      lagFrictionLoad,
    });
    this._H = new Float64Array(9);
    this._g = new Float64Array(3);
    this._step = new Float64Array(3);
  }

  /** Scalar incremental potential E(pos) of the closed 1D string loop. */
  energy(posArr, xStart, inert, hasContact, cp, cn, dyBody, eps, invDt2, windVel = null, dt = 1 / 300) {
    const { N, mass, hRest, ks, kb, gravity, contactRadius, contactK, friction, aero } = this;
    let E = 0;
    for (let i = 0; i < N; i++) {
      const i3 = i * 3, m = mass[i], mInvDt2 = m * invDt2;
      const dx = posArr[i3] - inert[i3], dy = posArr[i3 + 1] - inert[i3 + 1], dz = posArr[i3 + 2] - inert[i3 + 2];
      E += 0.5 * mInvDt2 * (dx * dx + dy * dy + dz * dz) + gravity * m * (posArr[i3 + 1] - xStart[i3 + 1]);
      if (windVel && aero > 0) {
        const rx = (posArr[i3] - xStart[i3]) - windVel[i3] * dt;
        const ry = (posArr[i3 + 1] - xStart[i3 + 1]) - windVel[i3 + 1] * dt;
        const rz = (posArr[i3 + 2] - xStart[i3 + 2]) - windVel[i3 + 2] * dt;
        E += (m * aero * invDt2 / 3) * (hypot3(rx, ry, rz) ** 3);
      }
    }
    const kStretch = ks / hRest;
    for (let i = 0; i < N; i++) {
      const j = (i + 1) % N, i3 = i * 3, j3 = j * 3;
      const len = hypot3(posArr[j3] - posArr[i3], posArr[j3 + 1] - posArr[i3 + 1], posArr[j3 + 2] - posArr[i3 + 2]);
      const diff = len - hRest;
      const kEff = diff >= 0 ? kStretch : kStretch * 0.035;
      E += 0.5 * kEff * diff * diff;
    }
    if (kb > 0) {
      for (let i = 0; i < N; i++) {
        const im = ((i - 1 + N) % N) * 3, i3 = i * 3, ip = ((i + 1) % N) * 3;
        const lx = posArr[ip] - 2 * posArr[i3] + posArr[im];
        const ly = posArr[ip + 1] - 2 * posArr[i3 + 1] + posArr[im + 1];
        const lz = posArr[ip + 2] - 2 * posArr[i3 + 2] + posArr[im + 2];
        E += 0.5 * kb * (lx * lx + ly * ly + lz * lz);
      }
    }
    for (let i = 0; i < N; i++) {
      if (!hasContact[i]) continue;
      const i3 = i * 3, nx = cn[i3], ny = cn[i3 + 1], nz = cn[i3 + 2];
      const gap = (posArr[i3] - cp[i3]) * nx + (posArr[i3 + 1] - cp[i3 + 1]) * ny + (posArr[i3 + 2] - cp[i3 + 2]) * nz;
      const pen = contactRadius - gap;
      if (pen <= 0) continue;
      E += (contactK / (3 * contactRadius)) * (pen ** 3);
      if (friction > 0) {
        const fSrc = this.lagFrictionLoad ? xStart : posArr;
        const fGap = (fSrc[i3] - cp[i3]) * nx + (fSrc[i3 + 1] - cp[i3 + 1]) * ny + (fSrc[i3 + 2] - cp[i3 + 2]) * nz;
        const fPen = Math.max(0, contactRadius - fGap);
        if (fPen > 0) {
          const load = contactK * (fPen / contactRadius) * fPen;
          const rx = posArr[i3] - xStart[i3], ry = (posArr[i3 + 1] - xStart[i3 + 1]) - dyBody, rz = posArr[i3 + 2] - xStart[i3 + 2];
          const rn = rx * nx + ry * ny + rz * nz;
          const dist = hypot3(rx - rn * nx, ry - rn * ny, rz - rn * nz);
          const fLoad = friction * load;
          E += dist < eps ? fLoad * (dist * dist / eps - (dist ** 3) / (3 * eps * eps)) : fLoad * (dist - eps / 3);
        }
      }
    }
    return E;
  }

  evaluateGradient(posArr, xStart, inert, hasContact, cp, cn, dyBody, eps, invDt2, gradOut, includeContacts = true, windVel = null, dt = 1 / 300) {
    const { N, mass, hRest, ks, kb, gravity, contactRadius, contactK, friction, aero } = this;
    for (let i = 0; i < N; i++) {
      const i3 = i * 3, m = mass[i], mInvDt2 = m * invDt2;
      gradOut[i3] = mInvDt2 * (posArr[i3] - inert[i3]);
      gradOut[i3 + 1] = mInvDt2 * (posArr[i3 + 1] - inert[i3 + 1]) + gravity * m;
      gradOut[i3 + 2] = mInvDt2 * (posArr[i3 + 2] - inert[i3 + 2]);
      if (windVel && aero > 0) {
        const rx = (posArr[i3] - xStart[i3]) - windVel[i3] * dt;
        const ry = (posArr[i3 + 1] - xStart[i3 + 1]) - windVel[i3 + 1] * dt;
        const rz = (posArr[i3 + 2] - xStart[i3 + 2]) - windVel[i3 + 2] * dt;
        const rl = hypot3(rx, ry, rz), q = m * aero * invDt2 * rl;
        gradOut[i3] += q * rx; gradOut[i3 + 1] += q * ry; gradOut[i3 + 2] += q * rz;
      }
    }

    const kStretch = ks / hRest;
    for (let i = 0; i < N; i++) {
      const j = (i + 1) % N, i3 = i * 3, j3 = j * 3;
      const ex = posArr[j3] - posArr[i3], ey = posArr[j3 + 1] - posArr[i3 + 1], ez = posArr[j3 + 2] - posArr[i3 + 2];
      const len = hypot3(ex, ey, ez) || 1e-9;
      const diff = len - hRest;
      const kEff = diff >= 0 ? kStretch : kStretch * 0.035;
      const f = (kEff * diff) / len;
      const fx = f * ex, fy = f * ey, fz = f * ez;
      gradOut[i3] -= fx; gradOut[i3 + 1] -= fy; gradOut[i3 + 2] -= fz;
      gradOut[j3] += fx; gradOut[j3 + 1] += fy; gradOut[j3 + 2] += fz;
    }

    if (kb > 0) {
      for (let i = 0; i < N; i++) {
        const im = ((i - 1 + N) % N) * 3, i3 = i * 3, ip = ((i + 1) % N) * 3;
        const lx = posArr[ip] - 2 * posArr[i3] + posArr[im];
        const ly = posArr[ip + 1] - 2 * posArr[i3 + 1] + posArr[im + 1];
        const lz = posArr[ip + 2] - 2 * posArr[i3 + 2] + posArr[im + 2];
        gradOut[im] += kb * lx; gradOut[im + 1] += kb * ly; gradOut[im + 2] += kb * lz;
        gradOut[i3] -= 2 * kb * lx; gradOut[i3 + 1] -= 2 * kb * ly; gradOut[i3 + 2] -= 2 * kb * lz;
        gradOut[ip] += kb * lx; gradOut[ip + 1] += kb * ly; gradOut[ip + 2] += kb * lz;
      }
    }

    if (!includeContacts) return gradOut;

    for (let i = 0; i < N; i++) {
      if (!hasContact[i]) continue;
      const i3 = i * 3, nx = cn[i3], ny = cn[i3 + 1], nz = cn[i3 + 2];
      const gap = (posArr[i3] - cp[i3]) * nx + (posArr[i3 + 1] - cp[i3 + 1]) * ny + (posArr[i3 + 2] - cp[i3 + 2]) * nz;
      const pen = contactRadius - gap;
      if (pen <= 0) continue;
      const load = contactK * (pen / contactRadius) * pen;
      gradOut[i3] -= load * nx; gradOut[i3 + 1] -= load * ny; gradOut[i3 + 2] -= load * nz;

      if (friction > 0) {
        let fLoad = friction * load;
        if (this.lagFrictionLoad) {
          const fGap = (xStart[i3] - cp[i3]) * nx + (xStart[i3 + 1] - cp[i3 + 1]) * ny + (xStart[i3 + 2] - cp[i3 + 2]) * nz;
          const fPen = Math.max(0, contactRadius - fGap);
          fLoad = friction * contactK * (fPen / contactRadius) * fPen;
        }
        if (fLoad > 0) {
          const rx = posArr[i3] - xStart[i3];
          const ry = (posArr[i3 + 1] - xStart[i3 + 1]) - dyBody;
          const rz = posArr[i3 + 2] - xStart[i3 + 2];
          const rDotN = rx * nx + ry * ny + rz * nz;
          const tx = rx - rDotN * nx, ty = ry - rDotN * ny, tz = rz - rDotN * nz;
          const dist = hypot3(tx, ty, tz);
          if (dist > 1e-12) {
            const ratio = Math.min(dist / eps, 1.0);
            const deriv = dist < eps ? fLoad * ratio * (2.0 - ratio) : fLoad;
            const sF = deriv / dist;
            gradOut[i3] += tx * sF; gradOut[i3 + 1] += ty * sF; gradOut[i3 + 2] += tz * sF;
          }
        }
      }
    }
    return gradOut;
  }

  sweepVbd(posArr, xStart, inert, hasContact, cp, cn, dyBody, eps, invDt2, reverse, windVel = null, dt = 1 / 300) {
    const { N, mass, hRest, ks, kb, gravity, contactRadius, contactK, friction, aero, _H: H, _g: g, _step: step } = this;
    const kStretch = ks / hRest;

    for (let sIdx = 0; sIdx < N; sIdx++) {
      const i = reverse ? (N - 1 - sIdx) : sIdx;
      const i3 = i * 3;
      const px = posArr[i3], py = posArr[i3 + 1], pz = posArr[i3 + 2];
      const m = mass[i], mInvDt2 = m * invDt2;

      let gx = mInvDt2 * (px - inert[i3]);
      let gy = mInvDt2 * (py - inert[i3 + 1]) + gravity * m;
      let gz = mInvDt2 * (pz - inert[i3 + 2]);
      let h00 = mInvDt2, h01 = 0, h02 = 0, h11 = mInvDt2, h12 = 0, h22 = mInvDt2;

      if (windVel && aero > 0) {
        const rx = (px - xStart[i3]) - windVel[i3] * dt;
        const ry = (py - xStart[i3 + 1]) - windVel[i3 + 1] * dt;
        const rz = (pz - xStart[i3 + 2]) - windVel[i3 + 2] * dt;
        const rl = hypot3(rx, ry, rz);
        const qp = m * aero * invDt2;
        gx += qp * rl * rx; gy += qp * rl * ry; gz += qp * rl * rz;
        if (rl > 1e-15) {
          const invR = qp / rl;
          h00 += qp * rl + invR * rx * rx;
          h11 += qp * rl + invR * ry * ry;
          h22 += qp * rl + invR * rz * rz;
          h01 += invR * rx * ry;
          h02 += invR * rx * rz;
          h12 += invR * ry * rz;
        }
      }

      for (let dir = -1; dir <= 1; dir += 2) {
        const j = ((i + dir + N) % N) * 3;
        const ex = px - posArr[j], ey = py - posArr[j + 1], ez = pz - posArr[j + 2];
        const len = hypot3(ex, ey, ez) || 1e-9;
        const diff = len - hRest;
        const kEff = diff >= 0 ? kStretch : kStretch * 0.035;
        const invL = 1.0 / len;
        const tx = ex * invL, ty = ey * invL, tz = ez * invL;
        const f = kEff * diff;
        gx += f * tx; gy += f * ty; gz += f * tz;
        const gIso = Math.max(0, f * invL), aAniso = kEff - gIso;
        h00 += gIso + aAniso * tx * tx;
        h01 += aAniso * tx * ty;
        h02 += aAniso * tx * tz;
        h11 += gIso + aAniso * ty * ty;
        h12 += aAniso * ty * tz;
        h22 += gIso + aAniso * tz * tz;
      }

      if (kb > 0) {
        const im2 = ((i - 2 + N) % N) * 3, im1 = ((i - 1 + N) % N) * 3;
        const ip1 = ((i + 1) % N) * 3, ip2 = ((i + 2 + N) % N) * 3;
        gx += kb * (posArr[im2] - 4 * posArr[im1] + 6 * px - 4 * posArr[ip1] + posArr[ip2]);
        gy += kb * (posArr[im2 + 1] - 4 * posArr[im1 + 1] + 6 * py - 4 * posArr[ip1 + 1] + posArr[ip2 + 1]);
        gz += kb * (posArr[im2 + 2] - 4 * posArr[im1 + 2] + 6 * pz - 4 * posArr[ip1 + 2] + posArr[ip2 + 2]);
        const hBend = 6 * kb;
        h00 += hBend; h11 += hBend; h22 += hBend;
      }

      if (hasContact[i]) {
        const nx = cn[i3], ny = cn[i3 + 1], nz = cn[i3 + 2];
        const gap = (px - cp[i3]) * nx + (py - cp[i3 + 1]) * ny + (pz - cp[i3 + 2]) * nz;
        const pen = contactRadius - gap;
        if (pen > 0) {
          const load = contactK * (pen / contactRadius) * pen;
          const kNorm = 2.0 * contactK * (pen / contactRadius);
          gx -= load * nx; gy -= load * ny; gz -= load * nz;
          h00 += kNorm * nx * nx; h01 += kNorm * nx * ny; h02 += kNorm * nx * nz;
          h11 += kNorm * ny * ny; h12 += kNorm * ny * nz;
          h22 += kNorm * nz * nz;

          if (friction > 0) {
            const rx = px - xStart[i3], ry = (py - xStart[i3 + 1]) - dyBody, rz = pz - xStart[i3 + 2];
            const rDotN = rx * nx + ry * ny + rz * nz;
            const tx = rx - rDotN * nx, ty = ry - rDotN * ny, tz = rz - rDotN * nz;
            const dist = hypot3(tx, ty, tz);
            if (dist > 1e-12) {
              const fLoad = friction * load;
              const ratio = Math.min(dist / eps, 1.0);
              const deriv = dist < eps ? fLoad * ratio * (2.0 - ratio) : fLoad;
              const sF = deriv / dist;
              gx += tx * sF; gy += ty * sF; gz += tz * sF;
              const kTan = fLoad / Math.max(eps, dist);
              h00 += kTan * (1 - nx * nx); h01 -= kTan * nx * ny; h02 -= kTan * nx * nz;
              h11 += kTan * (1 - ny * ny); h12 -= kTan * ny * nz;
              h22 += kTan * (1 - nz * nz);
            }
          }
        }
      }

      H[0] = h00; H[1] = h01; H[2] = h02;
      H[3] = h01; H[4] = h11; H[5] = h12;
      H[6] = h02; H[7] = h12; H[8] = h22;
      g[0] = gx; g[1] = gy; g[2] = gz;
      solveSym3(H, g, step);
      const stepL = hypot3(step[0], step[1], step[2]);
      const maxStep = 0.009;
      const sc = stepL > maxStep ? maxStep / stepL : 1.0;
      posArr[i3] = px - step[0] * sc;
      posArr[i3 + 1] = py - step[1] * sc;
      posArr[i3 + 2] = pz - step[2] * sc;
    }
  }
}
