// Shared biophysical WindField for hair rods, necklace strings, garments, and procedural tip flutter.
//
// Models:
//   1. Mean flow + directional fan cone falloff + character-velocity relative wind ("running")
//   2. Seeded, deterministic Kaimal boundary-layer gust spectrum:
//        S(f) = 4 sigma_u^2 (L_u / U) / (1 + 6 f L_u / U)^(5/3)
//   3. Analytically divergence-free 3D curl-noise turbulence (curl(psi)) advected with mean flow
//      across 5 cm - 1 m length scales (Taylor frozen turbulence)
//   4. Body wind shadow & lee-side wake recirculation queried from `BodySdfCollider`
//   5. Optical-depth hair self-shielding `exp(-kappa * opticalDepth)` marched upwind through `Crowd`

const TAU = Math.PI * 2;

export const WIND_PRESETS = Object.freeze({
  calm: Object.freeze({
    id: 'calm',
    label: 'Calm (0 m/s)',
    speed: 0,
    direction: [1, 0, 0],
    gustiness: 0,
    turbulence: 0,
    lengthScale: 12,
  }),
  breeze: Object.freeze({
    id: 'breeze',
    label: 'Gentle Breeze (3 m/s)',
    speed: 3.0,
    direction: [0.85, 0.04, 0.52],
    gustiness: 0.26,
    turbulence: 0.20,
    lengthScale: 14,
  }),
  strong: Object.freeze({
    id: 'strong',
    label: 'Strong Wind (8 m/s)',
    speed: 8.0,
    direction: [0.88, 0.05, 0.47],
    gustiness: 0.34,
    turbulence: 0.28,
    lengthScale: 20,
  }),
  storm: Object.freeze({
    id: 'storm',
    label: 'Storm Gale (15 m/s)',
    speed: 15.0,
    direction: [0.90, 0.08, 0.42],
    gustiness: 0.45,
    turbulence: 0.38,
    lengthScale: 28,
  }),
  fan: Object.freeze({
    id: 'fan',
    label: 'Studio Fan (cone)',
    speed: 6.5,
    direction: [0, 0.05, -1],
    source: [0, 1.55, 1.15],
    coneAngle: 0.42,
    falloff: 1.35,
    gustiness: 0.08,
    turbulence: 0.16,
    lengthScale: 6,
  }),
  running: Object.freeze({
    id: 'running',
    label: 'Running (relative air)',
    speed: 0,
    direction: [0, 0, -1],
    useCharacterVelocity: true,
    relativeScale: 1.0,
    gustiness: 0.12,
    turbulence: 0.18,
    lengthScale: 10,
  }),
});

function mulberry32(seed) {
  let a = (seed >>> 0) || 1;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function normalize3(v, fallback = [1, 0, 0]) {
  const l = Math.hypot(v[0], v[1], v[2]);
  if (!(l > 1e-12)) return fallback.slice();
  return [v[0] / l, v[1] / l, v[2] / l];
}

function hash3(ix, iy, iz, channel) {
  let h = (Math.imul(ix, 374761393) ^ Math.imul(iy, 668265263) ^ Math.imul(iz, 2147483647) ^ Math.imul(channel, 1597334677)) >>> 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177) >>> 0;
  return ((h ^ (h >>> 16)) >>> 0) / 2147483647.5 - 1.0;
}

/**
 * Smooth C^2 3D value noise scalar potential and analytical spatial gradient `outGrad[0..2]` for `channel`.
 */
function potentialAndGrad(x, y, z, channel, outGrad) {
  const ix = Math.floor(x), iy = Math.floor(y), iz = Math.floor(z);
  const fx = x - ix, fy = y - iy, fz = z - iz;
  // Quintic Hermite u(t) = 6t^5 - 15t^4 + 10t^3, du/dt = 30t^2(1-t)^2
  const ux = fx * fx * fx * (fx * (fx * 6 - 15) + 10);
  const uy = fy * fy * fy * (fy * (fy * 6 - 15) + 10);
  const uz = fz * fz * fz * (fz * (fz * 6 - 15) + 10);
  const dux = 30 * fx * fx * (1 - fx) * (1 - fx);
  const duy = 30 * fy * fy * (1 - fy) * (1 - fy);
  const duz = 30 * fz * fz * (1 - fz) * (1 - fz);

  const c000 = hash3(ix, iy, iz, channel), c100 = hash3(ix + 1, iy, iz, channel);
  const c010 = hash3(ix, iy + 1, iz, channel), c110 = hash3(ix + 1, iy + 1, iz, channel);
  const c001 = hash3(ix, iy, iz + 1, channel), c101 = hash3(ix + 1, iy, iz + 1, channel);
  const c011 = hash3(ix, iy + 1, iz + 1, channel), c111 = hash3(ix + 1, iy + 1, iz + 1, channel);

  const k0 = c000;
  const k1 = c100 - c000;
  const k2 = c010 - c000;
  const k3 = c001 - c000;
  const k4 = c000 - c100 - c010 + c110;
  const k5 = c000 - c010 - c001 + c011;
  const k6 = c000 - c100 - c001 + c101;
  const k7 = -c000 + c100 + c010 - c110 + c001 - c101 - c011 + c111;

  outGrad[0] = dux * (k1 + k4 * uy + k6 * uz + k7 * uy * uz);
  outGrad[1] = duy * (k2 + k4 * ux + k5 * uz + k7 * ux * uz);
  outGrad[2] = duz * (k3 + k6 * ux + k5 * uy + k7 * ux * uy);
  return k0 + k1 * ux + k2 * uy + k3 * uz + k4 * ux * uy + k5 * uy * uz + k6 * ux * uz + k7 * ux * uy * uz;
}

/**
 * Evaluate exact divergence-free 3D curl of vector potential psi = (psi_x, psi_y, psi_z) at scaled point `(sx, sy, sz)`.
 * Because u = curl(psi), div(u) = div(curl(psi)) === 0 identically everywhere!
 */
export function evalCurlNoise3D(x, y, z, freq, seedOffset, out) {
  const sx = x * freq + seedOffset * 13.37;
  const sy = y * freq + seedOffset * 7.91;
  const sz = z * freq + seedOffset * 19.73;
  const g0 = [0, 0, 0], g1 = [0, 0, 0], g2 = [0, 0, 0];
  potentialAndGrad(sx, sy, sz, 1 + seedOffset * 3, g0);
  potentialAndGrad(sx, sy, sz, 2 + seedOffset * 3, g1);
  potentialAndGrad(sx, sy, sz, 3 + seedOffset * 3, g2);
  // curl(psi) = (d psi_z / dy - d psi_y / dz, d psi_x / dz - d psi_z / dx, d psi_y / dx - d psi_x / dy)
  // Note: normalizing by `freq` keeps velocity amplitude independent of spatial octave frequency!
  out[0] = g2[1] - g1[2];
  out[1] = g0[2] - g2[0];
  out[2] = g1[0] - g0[1];
  return out;
}

/**
 * Theoretical one-sided Kaimal longitudinal wind gust PSD (m^2/s^2 / Hz):
 *   S(f) = 4 * sigma^2 * (L / U) / (1 + 6 * f * L / U)^(5/3)
 */
export function kaimalPsd(freqHz, meanSpeed, sigma, lengthScale = 18) {
  if (!(freqHz > 0 && meanSpeed > 0.05 && sigma > 0)) return 0;
  const tau = lengthScale / meanSpeed;
  return (4 * sigma * sigma * tau) / ((1 + 6 * freqHz * tau) ** (5 / 3));
}

export class WindField {
  constructor(options = {}) {
    this.seed = (options.seed ?? 20261225) >>> 0;
    this.modesCount = options.modesCount ?? 64;
    this.fMin = options.fMin ?? 0.04;
    this.fMax = options.fMax ?? 8.0;
    this._freqs = new Float64Array(this.modesCount);
    this._df = new Float64Array(this.modesCount);
    this._phasesU = new Float64Array(this.modesCount);
    this._phasesV = new Float64Array(this.modesCount);
    this._ampsU = new Float64Array(this.modesCount);
    this._ampsV = new Float64Array(this.modesCount);

    const rnd = mulberry32(this.seed);
    const logRatio = Math.log(this.fMax / this.fMin);
    const edges = new Float64Array(this.modesCount + 1);
    for (let m = 0; m <= this.modesCount; m++) {
      edges[m] = this.fMin * Math.exp((m / this.modesCount) * logRatio);
    }
    for (let m = 0; m < this.modesCount; m++) {
      this._freqs[m] = Math.sqrt(edges[m] * edges[m + 1]);
      this._df[m] = edges[m + 1] - edges[m];
      this._phasesU[m] = rnd() * TAU;
      this._phasesV[m] = rnd() * TAU;
    }

    this.charVel = [0, 0, 0];
    this.collider = options.collider ?? null;
    this.shadowStrength = options.shadowStrength ?? 0.80;
    this.shieldKappa = options.shieldKappa ?? 26.0;
    this._sdfOut = new Float64Array(7);
    this._curlTmp = [0, 0, 0];
    this._crowdOut = new Float64Array(7);

    this.configure(options);
  }

  configure(options = {}) {
    const preset = typeof options === 'string'
      ? WIND_PRESETS[options]
      : (options.preset ? WIND_PRESETS[options.preset] : null);
    const cfg = { ...(preset || WIND_PRESETS.calm), ...(typeof options === 'object' ? options : {}) };

    this.presetId = cfg.id ?? options.preset ?? 'custom';
    this.speed = Math.max(0, cfg.speed ?? 0);
    this.direction = normalize3(cfg.direction ?? [1, 0, 0]);
    this.gustiness = Math.max(0, cfg.gustiness ?? 0);
    this.turbulence = Math.max(0, cfg.turbulence ?? 0);
    this.lengthScale = Math.max(1.0, cfg.lengthScale ?? 16);
    this.source = cfg.source ? cfg.source.slice() : null;
    this.coneAngle = cfg.coneAngle ?? 0.45;
    this.falloff = cfg.falloff ?? 1.2;
    this.useCharacterVelocity = !!cfg.useCharacterVelocity;
    this.relativeScale = cfg.relativeScale ?? 1.0;
    if (cfg.collider !== undefined) this.collider = cfg.collider;
    if (cfg.shadowStrength !== undefined) this.shadowStrength = cfg.shadowStrength;
    if (cfg.shieldKappa !== undefined) this.shieldKappa = cfg.shieldKappa;

    // Lateral orthonormal basis perpendicular to mean wind direction
    const d = this.direction;
    const up = Math.abs(d[1]) < 0.92 ? [0, 1, 0] : [1, 0, 0];
    const sx = up[1] * d[2] - up[2] * d[1];
    const sy = up[2] * d[0] - up[0] * d[2];
    const sz = up[0] * d[1] - up[1] * d[0];
    this._latA = normalize3([sx, sy, sz]);
    this._latB = [
      d[1] * this._latA[2] - d[2] * this._latA[1],
      d[2] * this._latA[0] - d[0] * this._latA[2],
      d[0] * this._latA[1] - d[1] * this._latA[0],
    ];

    this._rebuildSpectrum();
    return this;
  }

  setPreset(name, overrides = {}) {
    return this.configure({ ...overrides, preset: name });
  }

  setCharacterVelocity(vx, vy, vz) {
    this.charVel[0] = vx;
    this.charVel[1] = vy;
    this.charVel[2] = vz;
    return this;
  }

  attachCollider(collider) {
    this.collider = collider ?? null;
    return this;
  }

  _rebuildSpectrum() {
    const U = Math.max(0.5, this.speed);
    const sigmaU = this.speed * this.gustiness;
    const sigmaV = sigmaU * 0.55;
    for (let m = 0; m < this.modesCount; m++) {
      const f = this._freqs[m], df = this._df[m];
      this._ampsU[m] = sigmaU > 0 ? Math.sqrt(2 * kaimalPsd(f, U, sigmaU, this.lengthScale) * df) : 0;
      this._ampsV[m] = sigmaV > 0 ? Math.sqrt(2 * kaimalPsd(f, U, sigmaV, this.lengthScale * 0.5) * df) : 0;
    }
  }

  /** Evaluate longitudinal & lateral Kaimal gust fluctuation `[du, dv]` (m/s) at `time` (s). */
  gustAt(time, out2 = [0, 0]) {
    if (!(this.gustiness > 0 && this.speed > 0)) {
      out2[0] = 0; out2[1] = 0;
      return out2;
    }
    let du = 0, dv = 0;
    const freqs = this._freqs, ampsU = this._ampsU, ampsV = this._ampsV, pU = this._phasesU, pV = this._phasesV;
    for (let m = 0; m < this.modesCount; m++) {
      const w = TAU * freqs[m] * time;
      du += ampsU[m] * Math.cos(w + pU[m]);
      dv += ampsV[m] * Math.cos(w + pV[m]);
    }
    out2[0] = du;
    out2[1] = dv;
    return out2;
  }

  /** Evaluate divergence-free 3D multi-octave curl turbulence `[tx, ty, tz]` (m/s) at `(x, y, z, time)`. */
  turbulenceAt(x, y, z, time, meanVx, meanVy, meanVz, out3 = [0, 0, 0]) {
    const baseSpeed = Math.hypot(meanVx, meanVy, meanVz);
    if (!(this.turbulence > 0 && baseSpeed > 0.02)) {
      out3[0] = 0; out3[1] = 0; out3[2] = 0;
      return out3;
    }
    // Frozen-turbulence advection frame x' = x - U_mean * t across 3 octaves: ~80 cm, ~24 cm, ~7 cm
    const ax = x - meanVx * time;
    const ay = y - meanVy * time;
    const az = z - meanVz * time;
    const c = this._curlTmp;
    const amp = baseSpeed * this.turbulence * 0.42;

    evalCurlNoise3D(ax, ay, az, 1.25, 1, c);
    let vx = c[0] * 0.58, vy = c[1] * 0.58, vz = c[2] * 0.58;

    evalCurlNoise3D(ax, ay, az, 4.20, 2, c);
    vx += c[0] * 0.30; vy += c[1] * 0.30; vz += c[2] * 0.30;

    evalCurlNoise3D(ax, ay, az, 14.0, 3, c);
    vx += c[0] * 0.12; vy += c[1] * 0.12; vz += c[2] * 0.12;

    out3[0] = vx * amp;
    out3[1] = vy * amp;
    out3[2] = vz * amp;
    return out3;
  }

  /**
   * Sample full 3D wind velocity `[wx, wy, wz]` (m/s) at world position `(x, y, z)` and `time` (s).
   */
  sample(x, y, z, time = 0, out = [0, 0, 0]) {
    let dirX = this.direction[0], dirY = this.direction[1], dirZ = this.direction[2];
    let coneGain = 1.0;

    if (this.source) {
      const rx = x - this.source[0], ry = y - this.source[1], rz = z - this.source[2];
      const dist = Math.hypot(rx, ry, rz) || 1e-6;
      const axial = rx * dirX + ry * dirY + rz * dirZ;
      if (axial <= 0.02) {
        coneGain = 0;
      } else {
        const cosAng = Math.min(1, axial / dist);
        const ang = Math.acos(cosAng);
        const sigma = Math.max(0.05, this.coneAngle);
        const radialMask = Math.exp(-((ang / sigma) ** 2) * 1.4);
        const distDecay = 1 / (1 + this.falloff * axial * axial);
        coneGain = radialMask * distDecay;
        // Slight jet spreading along cone ray
        dirX = 0.65 * dirX + 0.35 * (rx / dist);
        dirY = 0.65 * dirY + 0.35 * (ry / dist);
        dirZ = 0.65 * dirZ + 0.35 * (rz / dist);
        const dl = Math.hypot(dirX, dirY, dirZ) || 1;
        dirX /= dl; dirY /= dl; dirZ /= dl;
      }
    }

    const g = [0, 0];
    this.gustAt(time, g);
    const uLong = Math.max(0, this.speed + g[0]) * coneGain;
    const uLat = g[1] * coneGain;

    let wx = dirX * uLong + this._latA[0] * uLat;
    let wy = dirY * uLong + this._latA[1] * uLat;
    let wz = dirZ * uLong + this._latA[2] * uLat;

    if (this.useCharacterVelocity) {
      wx -= this.charVel[0] * this.relativeScale;
      wy -= this.charVel[1] * this.relativeScale;
      wz -= this.charVel[2] * this.relativeScale;
    }

    const meanSpeed = Math.hypot(wx, wy, wz);
    if (meanSpeed < 1e-5) {
      out[0] = 0; out[1] = 0; out[2] = 0;
      return out;
    }

    // Add divergence-free curl turbulence
    if (this.turbulence > 0) {
      const t = [0, 0, 0];
      this.turbulenceAt(x, y, z, time, wx, wy, wz, t);
      wx += t[0]; wy += t[1]; wz += t[2];
    }

    // Body wind shadow & lee-side wake recirculation behind head/neck/torso SDF
    if (this.collider && this.shadowStrength > 0 && typeof this.collider.signedDistance === 'function') {
      const sp = Math.hypot(wx, wy, wz) || 1;
      const hx = wx / sp, hy = wy / sp, hz = wz / sp;
      const d1 = this.collider.signedDistance(x - hx * 0.040, y - hy * 0.040, z - hz * 0.040, this._sdfOut);
      const d2 = this.collider.signedDistance(x - hx * 0.095, y - hy * 0.095, z - hz * 0.095, this._sdfOut);
      const dMin = Math.min(d1, d2);
      if (dMin < 0.024) {
        const occ = Math.max(0, Math.min(1, (0.024 - dMin) / 0.048)) * this.shadowStrength;
        const atten = 1 - 0.82 * occ;
        // Lee-side recirculation deflects residual wake flow tangentially around the body normal
        const nx = this._sdfOut[0], ny = this._sdfOut[1], nz = this._sdfOut[2];
        const wn = wx * nx + wy * ny + wz * nz;
        const swirl = 0.28 * occ;
        wx = wx * atten - Math.min(0, wn) * nx * occ + nx * sp * swirl * 0.25;
        wy = wy * atten - Math.min(0, wn) * ny * occ + ny * sp * swirl * 0.25;
        wz = wz * atten - Math.min(0, wn) * nz * occ + nz * sp * swirl * 0.25;
      }
    }

    out[0] = wx; out[1] = wy; out[2] = wz;
    return out;
  }

  /**
   * Compute optical-depth hair self-shielding `exp(-kappa * opticalDepth)` for every guide point
   * by marching 3 steps upwind through the `Crowd` hair mass-density grid.
   */
  computeHairShielding(crowd, X, outShield, time = 0) {
    const nPts = X.length / 3;
    const w = [0, 0, 0], qPt = [0, 0, 0], cOut = this._crowdOut;
    // Sample reference wind direction at hair centroid
    let cx = 0, cy = 0, cz = 0;
    const stride = Math.max(1, Math.floor(nPts / 16));
    let cnt = 0;
    for (let i = 0; i < nPts; i += stride) {
      cx += X[i * 3]; cy += X[i * 3 + 1]; cz += X[i * 3 + 2];
      cnt++;
    }
    if (cnt > 0) { cx /= cnt; cy /= cnt; cz /= cnt; }
    this.sample(cx, cy, cz, time, w);
    const sp = Math.hypot(w[0], w[1], w[2]);
    if (sp < 0.08) {
      outShield.fill(1);
      return outShield;
    }
    const hx = w[0] / sp, hy = w[1] / sp, hz = w[2] / sp;
    const ds = crowd.cell || 0.024;
    const { lo, dim } = crowd;
    const hiX = lo[0] + (dim[0] - 1) * ds, hiY = lo[1] + (dim[1] - 1) * ds, hiZ = lo[2] + (dim[2] - 1) * ds;

    for (let i = 0; i < nPts; i++) {
      const o = i * 3;
      const px = X[o], py = X[o + 1], pz = X[o + 2];
      let opticalDepth = 0;
      for (let step = 1; step <= 3; step++) {
        const s = step * ds;
        const ux = px - hx * s, uy = py - hy * s, uz = pz - hz * s;
        if (ux < lo[0] || ux > hiX || uy < lo[1] || uy > hiY || uz < lo[2] || uz > hiZ) break;
        qPt[0] = ux; qPt[1] = uy; qPt[2] = uz;
        crowd.read(qPt, 0, cOut);
        opticalDepth += cOut[0] * ds;
      }
      outShield[i] = Math.max(0.18, Math.exp(-this.shieldKappa * opticalDepth));
    }
    return outShield;
  }

  /** Callable compatibility function `(x, y, z, time) => [wx, wy, wz]` for legacy `wind` callbacks. */
  asFunction() {
    return (x, y, z, time = 0) => this.sample(x, y, z, time, [0, 0, 0]);
  }
}

export function createWindField(options = {}) {
  return new WindField(options);
}
