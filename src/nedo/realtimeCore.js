// Three-tier real-time soft-tissue & cloth physics core (NeDO energies, PCA f16 tracks,
// reduced delta Tier 1, full Neo-Hookean / width-96 graph-MLP Tier 2, and OOD physics watchdog).
//
// Shared data layouts and equations match `src/nedo/realtimeGpu.js` (WGSL) and `demo/dance/nedo.c` 1-for-1:
//   - Tier 0: Baked / kinematic baseline (`x_base`, `f16` PCA tracks + pose skinning, 0 solver iterations)
//   - Tier 1: Reduced reactive delta (`x = x_base + dx`) driven by bone accelerations + arbitrary world
//             collider primitives (spheres, capsules, OBB doors/walls/vehicles) + anatomical subsurface depth
//   - Tier 2: Full NeDO incremental-potential solver (volumetric Neo-Hookean tetrahedra + membrane/dihedral
//             cloth + width-96 graph-MLP neural optimizer + Divide-and-Truncate separating-plane guard)

const clamp = (x, lo, hi) => (x < lo ? lo : x > hi ? hi : x);

// ============================================================================
// 1. IEEE-754 Float16 & PCA Subspace Animation Compression (Tier 0 VRAM cache)
// ============================================================================

const _f32View = new Float32Array(1);
const _u32View = new Uint32Array(_f32View.buffer);

export function float32ToFloat16(val) {
  _f32View[0] = val;
  const x = _u32View[0];
  const sign = (x >>> 16) & 0x8000;
  let exp = ((x >>> 23) & 0xff) - 127 + 15;
  let mant = x & 0x7fffff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x800000) >>> (1 - exp);
    return sign | ((mant + 0x1000) >>> 13);
  }
  if (exp >= 31) {
    return sign | 0x7c00 | (mant && ((x >>> 23) & 0xff) === 0xff ? 0x0200 : 0);
  }
  const rounded = mant + 0x1000;
  if (rounded & 0x800000) {
    exp += 1;
    if (exp >= 31) return sign | 0x7c00;
    return sign | (exp << 10);
  }
  return sign | (exp << 10) | (rounded >>> 13);
}

export function float16ToFloat32(h) {
  const sign = (h & 0x8000) << 16;
  const exp = (h >>> 10) & 0x1f;
  const mant = h & 0x03ff;
  if (exp === 0) {
    if (mant === 0) {
      _u32View[0] = sign;
      return _f32View[0];
    }
    let m = mant;
    let e = -14;
    while ((m & 0x0400) === 0) {
      m <<= 1;
      e -= 1;
    }
    m &= 0x03ff;
    _u32View[0] = sign | ((e + 127) << 23) | (m << 13);
    return _f32View[0];
  }
  if (exp === 31) {
    _u32View[0] = sign | 0x7f800000 | (mant << 13);
    return _f32View[0];
  }
  _u32View[0] = sign | ((exp - 15 + 127) << 23) | (mant << 13);
  return _f32View[0];
}

export function packFloat16Array(src) {
  const out = new Uint16Array(src.length);
  for (let i = 0; i < src.length; i++) out[i] = float32ToFloat16(src[i]);
  return out;
}

export function unpackFloat16Array(src, out = new Float32Array(src.length)) {
  for (let i = 0; i < src.length; i++) out[i] = float16ToFloat32(src[i]);
  return out;
}

/**
 * Compress a `frames x dim` Float32 animation track (`cloth.bin` or `tissue.bin`) into a compact
 * `f16`-quantized PCA subspace `{ mean, basisF16, basisScale, coeffsF16, frames, dim, rank, fps, start }`.
 */
export function compressTrackPca(trackData, frames, dim, {
  rank = 24,
  fps = 100,
  start = 0,
  powerIters = 14,
  seed = 17,
} = {}) {
  const F = Math.max(1, frames | 0);
  const D = Math.max(1, dim | 0);
  const K = Math.min(Math.max(1, rank | 0), F, D);

  const mean = new Float32Array(D);
  for (let f = 0; f < F; f++) {
    const base = f * D;
    for (let d = 0; d < D; d++) mean[d] += trackData[base + d];
  }
  const invF = 1 / F;
  for (let d = 0; d < D; d++) mean[d] *= invF;

  // Residual matrix R (F x D) deflated mode by mode via deterministic power iteration on R * R^T (F x F)
  const R = new Float64Array(F * D);
  let totalEnergy = 0;
  for (let f = 0; f < F; f++) {
    const base = f * D;
    for (let d = 0; d < D; d++) {
      const v = trackData[base + d] - mean[d];
      R[base + d] = v;
      totalEnergy += v * v;
    }
  }

  const basis = new Float32Array(K * D);
  const coeffs = new Float32Array(F * K);
  const basisScale = new Float32Array(K);
  let s = (seed | 0) || 17;
  const nextRand = () => {
    s = (s * 16807) % 2147483647;
    return s / 2147483647 - 0.5;
  };

  const u = new Float64Array(F);
  const vVec = new Float64Array(D);
  let capturedEnergy = 0;

  for (let k = 0; k < K; k++) {
    let uNorm = 0;
    for (let f = 0; f < F; f++) {
      u[f] = nextRand();
      uNorm += u[f] * u[f];
    }
    uNorm = Math.sqrt(uNorm) || 1;
    for (let f = 0; f < F; f++) u[f] /= uNorm;

    for (let it = 0; it < powerIters; it++) {
      vVec.fill(0);
      for (let f = 0; f < F; f++) {
        const uf = u[f];
        if (Math.abs(uf) < 1e-15) continue;
        const base = f * D;
        for (let d = 0; d < D; d++) vVec[d] += uf * R[base + d];
      }
      let vNorm = 0;
      for (let d = 0; d < D; d++) vNorm += vVec[d] * vVec[d];
      vNorm = Math.sqrt(vNorm);
      if (vNorm < 1e-14) break;
      const invV = 1 / vNorm;
      for (let d = 0; d < D; d++) vVec[d] *= invV;

      let nextUNorm = 0;
      for (let f = 0; f < F; f++) {
        let dot = 0;
        const base = f * D;
        for (let d = 0; d < D; d++) dot += R[base + d] * vVec[d];
        u[f] = dot;
        nextUNorm += dot * dot;
      }
      nextUNorm = Math.sqrt(nextUNorm);
      if (nextUNorm < 1e-14) break;
      const invU = 1 / nextUNorm;
      for (let f = 0; f < F; f++) u[f] *= invU;
    }

    // Final spatial mode vVec (unit L2) and temporal projection c_f = R_f . vVec
    let maxAbsV = 1e-12;
    for (let d = 0; d < D; d++) maxAbsV = Math.max(maxAbsV, Math.abs(vVec[d]));
    basisScale[k] = maxAbsV;
    const invScale = 1 / maxAbsV;
    for (let d = 0; d < D; d++) basis[k * D + d] = vVec[d] * invScale;

    for (let f = 0; f < F; f++) {
      let c = 0;
      const base = f * D;
      for (let d = 0; d < D; d++) c += R[base + d] * vVec[d];
      coeffs[f * K + k] = c * maxAbsV;
      capturedEnergy += c * c;
      for (let d = 0; d < D; d++) R[base + d] -= c * vVec[d];
    }
  }

  const basisF16 = packFloat16Array(basis);
  const coeffsF16 = packFloat16Array(coeffs);
  const rawBytes = F * D * 4;
  const compressedBytes = mean.byteLength + basisScale.byteLength + basisF16.byteLength + coeffsF16.byteLength;

  return {
    frames: F,
    dim: D,
    rank: K,
    fps,
    start,
    mean,
    basisScale,
    basisF16,
    coeffsF16,
    varianceExplained: totalEnergy > 1e-15 ? clamp(capturedEnergy / totalEnergy, 0, 1) : 1,
    rawBytes,
    compressedBytes,
    compressionRatio: rawBytes / Math.max(1, compressedBytes),
  };
}

/** Catmull-Rom cubic evaluation of an `f16` PCA track at arbitrary timestamp `t` (matching `nedo.c` / `page.js`). */
export function evaluatePcaTrack(pca, t, out = new Float32Array(pca.dim)) {
  const { frames, dim, rank, fps, start, mean, basisF16, coeffsF16 } = pca;
  const uRaw = clamp((t - start) * fps, 0, Math.max(0, frames - 1));
  const k = Math.min(frames - 1, Math.floor(uRaw));
  const u = uRaw - k;
  const w0 = -0.5 * u + u * u - 0.5 * u * u * u;
  const w1 = 1 - 2.5 * u * u + 1.5 * u * u * u;
  const w2 = 0.5 * u + 2 * u * u - 1.5 * u * u * u;
  const w3 = -0.5 * u * u + 0.5 * u * u * u;
  const weights = [w0, w1, w2, w3];

  const q = new Float32Array(rank);
  for (let j = 0; j < 4; j++) {
    const f = clamp(k - 1 + j, 0, frames - 1);
    const w = weights[j];
    if (Math.abs(w) < 1e-9) continue;
    const base = f * rank;
    for (let r = 0; r < rank; r++) q[r] += w * float16ToFloat32(coeffsF16[base + r]);
  }

  out.set(mean);
  for (let r = 0; r < rank; r++) {
    const qr = q[r];
    if (Math.abs(qr) < 1e-9) continue;
    const bBase = r * dim;
    for (let d = 0; d < dim; d++) out[d] += qr * float16ToFloat32(basisF16[bBase + d]);
  }
  return out;
}

// ============================================================================
// 2. World Collider Primitives (64-byte / 16-float WGSL-identical slots)
// ============================================================================
//
// Slot layout (16 x f32 = 4 x vec4<f32>):
//   [0..3]   kind (0=sphere, 1=capsule, 2=obb), radius, friction, restitution
//   [4..7]   pos.x, pos.y, pos.z, massKg
//   [8..11]  vel.x, vel.y, vel.z, half.x (or capsule segment end offset x)
//   [12..15] half.y, half.z, yawRad (or capsule end y/z encoded via axis), angularVelY

export const COLLIDER_STRIDE = 16;
export const COLLIDER_KIND = Object.freeze({ SPHERE: 0, CAPSULE: 1, OBB: 2 });

export class WorldColliderSet {
  constructor(maxColliders = 16) {
    this.maxColliders = maxColliders;
    this.count = 0;
    this.data = new Float32Array(maxColliders * COLLIDER_STRIDE);
    this.items = [];
  }

  clear() {
    this.count = 0;
    this.items.length = 0;
    this.data.fill(0);
  }

  addSphere({
    id = `sphere_${this.count}`,
    label = 'item',
    position = [0, 1, 0],
    velocity = [0, 0, 0],
    radius = 0.045,
    mass = 0.18,
    friction = 0.35,
    gravity = 9.81,
    ttl = 4.0,
  } = {}) {
    return this._push({
      id, label, kind: COLLIDER_KIND.SPHERE,
      position: [...position], velocity: [...velocity],
      radius, half: [radius, radius, radius],
      yaw: 0, angularVelY: 0, pivot: null,
      mass, friction, gravity, ttl, age: 0, hitLogged: false,
    });
  }

  addCapsule({
    id = `capsule_${this.count}`,
    label = 'character',
    position = [0, 0.95, 0],
    velocity = [0, 0, 0],
    radius = 0.19,
    halfHeight = 0.55,
    mass = 68,
    friction = 0.32,
    ttl = 5.0,
  } = {}) {
    return this._push({
      id, label, kind: COLLIDER_KIND.CAPSULE,
      position: [...position], velocity: [...velocity],
      radius, half: [0, halfHeight, 0],
      yaw: 0, angularVelY: 0, pivot: null,
      mass, friction, gravity: 0, ttl, age: 0, hitLogged: false,
    });
  }

  addOBB({
    id = `obb_${this.count}`,
    label = 'door',
    position = [0, 1.0, 0],
    velocity = [0, 0, 0],
    half = [0.42, 0.95, 0.035],
    yaw = 0,
    angularVelY = 0,
    pivot = null,
    bevel = 0.015,
    mass = 35,
    friction = 0.42,
    ttl = 5.0,
  } = {}) {
    return this._push({
      id, label, kind: COLLIDER_KIND.OBB,
      position: [...position], velocity: [...velocity],
      radius: bevel, half: [...half],
      yaw, angularVelY, pivot: pivot ? [...pivot] : null,
      mass, friction, gravity: 0, ttl, age: 0, hitLogged: false,
    });
  }

  _push(item) {
    if (this.items.length >= this.maxColliders) this.items.shift();
    this.items.push(item);
    this.syncBuffer();
    return item;
  }

  step(dt, { floorY = 0 } = {}) {
    for (let i = this.items.length - 1; i >= 0; i--) {
      const c = this.items[i];
      c.age += dt;
      if (c.ttl > 0 && c.age > c.ttl) {
        this.items.splice(i, 1);
        continue;
      }
      if (c.gravity) c.velocity[1] -= c.gravity * dt;
      if (c.pivot && Math.abs(c.angularVelY) > 1e-7) {
        c.yaw += c.angularVelY * dt;
        const rx = c.position[0] - c.pivot[0];
        const rz = c.position[2] - c.pivot[2];
        const ca = Math.cos(c.angularVelY * dt), sa = Math.sin(c.angularVelY * dt);
        const nx = ca * rx + sa * rz;
        const nz = -sa * rx + ca * rz;
        c.position[0] = c.pivot[0] + nx;
        c.position[2] = c.pivot[2] + nz;
        c.velocity[0] = c.angularVelY * nz;
        c.velocity[2] = -c.angularVelY * nx;
      } else {
        c.position[0] += c.velocity[0] * dt;
        c.position[1] += c.velocity[1] * dt;
        c.position[2] += c.velocity[2] * dt;
      }
      const bottom = c.kind === COLLIDER_KIND.SPHERE
        ? c.position[1] - c.radius
        : c.position[1] - (c.half[1] + c.radius);
      if (bottom < floorY && c.velocity[1] < 0) {
        c.position[1] += floorY - bottom;
        c.velocity[1] = -0.32 * c.velocity[1];
        c.velocity[0] *= 0.82;
        c.velocity[2] *= 0.82;
      }
    }
    this.syncBuffer();
  }

  syncBuffer() {
    this.count = Math.min(this.items.length, this.maxColliders);
    this.data.fill(0);
    for (let i = 0; i < this.count; i++) {
      const c = this.items[i];
      const o = i * COLLIDER_STRIDE;
      this.data[o + 0] = c.kind;
      this.data[o + 1] = c.radius;
      this.data[o + 2] = c.friction;
      this.data[o + 3] = 0.25;
      this.data[o + 4] = c.position[0];
      this.data[o + 5] = c.position[1];
      this.data[o + 6] = c.position[2];
      this.data[o + 7] = c.mass;
      this.data[o + 8] = c.velocity[0];
      this.data[o + 9] = c.velocity[1];
      this.data[o + 10] = c.velocity[2];
      this.data[o + 11] = c.half[0];
      this.data[o + 12] = c.half[1];
      this.data[o + 13] = c.half[2];
      this.data[o + 14] = c.yaw;
      this.data[o + 15] = c.angularVelY;
    }
  }
}

/**
 * Evaluate signed distance `gap` (< 0 inside), outward normal `(nx, ny, nz)`, and collider surface
 * velocity `(vx, vy, vz)` at world/root point `(px, py, pz)` against packed slot `o` in `colliderData`.
 */
export function queryColliderSlot(colliderData, o, px, py, pz, out) {
  const kind = colliderData[o + 0] | 0;
  const radius = colliderData[o + 1];
  const cx = colliderData[o + 4], cy = colliderData[o + 5], cz = colliderData[o + 6];
  const vx = colliderData[o + 8], vy = colliderData[o + 9], vz = colliderData[o + 10];
  const hx = colliderData[o + 11], hy = colliderData[o + 12], hz = colliderData[o + 13];
  const yaw = colliderData[o + 14], wY = colliderData[o + 15];

  let dx = px - cx, dy = py - cy, dz = pz - cz;
  let nx = 0, ny = 1, nz = 0, gap = 1e6;

  if (kind === COLLIDER_KIND.SPHERE) {
    const l = Math.hypot(dx, dy, dz);
    if (l > 1e-8) {
      nx = dx / l; ny = dy / l; nz = dz / l;
    }
    gap = l - radius;
  } else if (kind === COLLIDER_KIND.CAPSULE) {
    const segY = clamp(dy, -hy, hy);
    const ex = dx, ey = dy - segY, ez = dz;
    const l = Math.hypot(ex, ey, ez);
    if (l > 1e-8) {
      nx = ex / l; ny = ey / l; nz = ez / l;
    } else {
      nx = 1; ny = 0; nz = 0;
    }
    gap = l - radius;
  } else {
    // Oriented bounding box (yaw about Y) with rounded bevel `radius`
    const ca = Math.cos(yaw), sa = Math.sin(yaw);
    const lx = ca * dx - sa * dz;
    const ly = dy;
    const lz = sa * dx + ca * dz;

    const qx = Math.abs(lx) - hx;
    const qy = Math.abs(ly) - hy;
    const qz = Math.abs(lz) - hz;

    const ox = Math.max(qx, 0), oy = Math.max(qy, 0), oz = Math.max(qz, 0);
    const outLen = Math.hypot(ox, oy, oz);
    const inDist = Math.min(Math.max(qx, qy, qz), 0);
    let lnx = 0, lny = 0, lnz = 0;
    if (outLen > 1e-8) {
      lnx = (ox / outLen) * (lx < 0 ? -1 : 1);
      lny = (oy / outLen) * (ly < 0 ? -1 : 1);
      lnz = (oz / outLen) * (lz < 0 ? -1 : 1);
    } else if (qx >= qy && qx >= qz) {
      lnx = lx < 0 ? -1 : 1;
    } else if (qy >= qz) {
      lny = ly < 0 ? -1 : 1;
    } else {
      lnz = lz < 0 ? -1 : 1;
    }
    nx = ca * lnx + sa * lnz;
    ny = lny;
    nz = -sa * lnx + ca * lnz;
    gap = outLen + inDist - radius;
  }

  out.gap = gap;
  out.nx = nx;
  out.ny = ny;
  out.nz = nz;
  out.vx = vx + wY * dz;
  out.vy = vy;
  out.vz = vz - wY * dx;
  out.friction = colliderData[o + 2];
  out.mass = colliderData[o + 7];
  return out;
}

// ============================================================================
// 3. Anatomical Subsurface Depth & Volumetric Soft-Tissue Solver (Tiers 0/1/2)
// ============================================================================

/**
 * O(V) physical subsurface depth (`dermis + fat + muscle/cartilage` over bone) and Young's modulus
 * per rig vertex from `people.subsurface` (`HBS1` binary format).
 */
export function extractSubsurfaceProfile(people, character) {
  const P = character?.rest?.positions;
  const V = P ? P.length / 3 : 0;
  const softDepth = new Float32Array(V);
  const youngModulus = new Float32Array(V);
  const bmi = character?.person?.bmi ?? character?.params?.bmi ?? 22.0;
  const bmiT = clamp((bmi - 20.5) / 12.0, -0.2, 1.65);
  const isMale = (character?.person?.sex ?? character?.params?.sex) === 'male';
  const sub = people?.subsurface;

  let hasHbs1 = false;
  let blockOffset = 8;
  if (sub && sub.byteLength >= 16) {
    const dv = new DataView(sub.buffer, sub.byteOffset, sub.byteLength);
    const magic = String.fromCharCode(sub[0], sub[1], sub[2], sub[3]);
    const count = dv.getUint32(4, true);
    if (magic === 'HBS1' && count >= V) {
      hasHbs1 = true;
      blockOffset = 8 + (isMale ? count * 8 : 0);
    }
  }

  for (let v = 0; v < V; v++) {
    const py = P[v * 3 + 1], px = P[v * 3];
    if (hasHbs1) {
      const o = blockOffset + v * 8;
      const dermisMm = sub[o] * 0.1;
      const fatLeanMm = sub[o + 1] * 0.5;
      const fatGainMm = sub[o + 2] * 0.5;
      let fatMm = Math.max(0.3, fatLeanMm + bmiT * fatGainMm);
      if (dermisMm >= 1.95 && Math.abs(px) < 0.22 && py > 0.78 && py < 1.38 && bmi > 20.5) {
        fatMm += (bmi - 20.5) * 1.45;
      }
      const code = sub[o + 3];
      let deepMm = 0;
      let E = 28000;
      if (code === 200) {
        deepMm = 0.4;
        E = 110000; // bony prominence (shin, skull, knuckle, clavicle)
      } else if (code === 210) {
        deepMm = 11.0;
        E = 45000;  // cartilage
      } else if (code === 220) {
        deepMm = 16.0;
        E = 7500;   // fibro-adipose soft pad (breast, glute)
      } else {
        const tendon = clamp(code / 100, 0, 1);
        deepMm = 12.0 * (1 - 0.72 * tendon);
        E = 14000 + 48000 * tendon;
      }
      const totalM = clamp((dermisMm + fatMm + deepMm) * 1e-3, 0.0015, 0.052);
      const fatShare = clamp(fatMm / Math.max(1, dermisMm + fatMm + deepMm), 0, 0.85);
      softDepth[v] = totalM;
      youngModulus[v] = E * (1 - 0.58 * fatShare);
    } else {
      softDepth[v] = 0.014;
      youngModulus[v] = 22000;
    }
  }
  return { softDepth, youngModulus };
}

// 5-tetrahedron Kuhn decomposition of a unit cube [0,1]^3 with strictly positive orientation det > 0
const CUBE_TETS = [
  [0, 1, 3, 5],
  [0, 3, 2, 6],
  [0, 5, 4, 6],
  [3, 5, 7, 6],
  [0, 3, 5, 6],
];

/**
 * Build a volumetric tetrahedral Neo-Hookean soft-tissue cage around `character.rest.positions`,
 * mapping trilinearly (`skinCell`, `skinShare`) to all `V` rig vertices, plus low-order modal basis
 * vectors for ultra-fast Tier 1 oscillation.
 */
export function buildRealtimeTissueModel(people, character, {
  cellSize = 0.045,
  poisson = 0.45,
  density = 1040,
  damping = 8.5,
  modeCount = 18,
} = {}) {
  const { rig } = people;
  const restSkin = character.rest.positions;
  const V = restSkin.length / 3;
  const nb = rig.names.length;
  const { softDepth, youngModulus } = extractSubsurfaceProfile(people, character);

  const invH = 1 / cellSize;
  const cellMap = new Map();
  const cellKeys = [];
  const keyOf = (ix, iy, iz) => `${ix},${iy},${iz}`;

  // Collect occupied cells covering the skin envelope
  for (let v = 0; v < V; v++) {
    const x = restSkin[v * 3], y = restSkin[v * 3 + 1], z = restSkin[v * 3 + 2];
    const ix = Math.floor(x * invH), iy = Math.floor(y * invH), iz = Math.floor(z * invH);
    const k = keyOf(ix, iy, iz);
    let rec = cellMap.get(k);
    if (!rec) {
      rec = { ix, iy, iz, idx: cellKeys.length, sumE: 0, sumDepth: 0, count: 0, sampleVert: v };
      cellMap.set(k, rec);
      cellKeys.push(rec);
    }
    rec.sumE += youngModulus[v];
    rec.sumDepth += softDepth[v];
    rec.count += 1;
  }

  // Unique lattice nodes (corners of occupied cells)
  const nodeMap = new Map();
  const nodeCoords = [];
  const nodeAcc = [];
  const getNode = (gx, gy, gz) => {
    const k = keyOf(gx, gy, gz);
    let id = nodeMap.get(k);
    if (id === undefined) {
      id = nodeCoords.length / 3;
      nodeMap.set(k, id);
      nodeCoords.push(gx * cellSize, gy * cellSize, gz * cellSize);
      nodeAcc.push({ eSum: 0, dSum: 0, count: 0, nearV: 0, nearD2: Infinity });
    }
    return id;
  };

  const cellCorners = new Int32Array(cellKeys.length * 8);
  const tetsList = [];
  const tetEList = [];

  for (let c = 0; c < cellKeys.length; c++) {
    const cell = cellKeys[c];
    const meanE = cell.sumE / Math.max(1, cell.count);
    const meanD = cell.sumDepth / Math.max(1, cell.count);
    const corners = new Array(8);
    for (let dz = 0; dz < 2; dz++) {
      for (let dy = 0; dy < 2; dy++) {
        for (let dx = 0; dx < 2; dx++) {
          const slot = dx + dy * 2 + dz * 4;
          const nid = getNode(cell.ix + dx, cell.iy + dy, cell.iz + dz);
          corners[slot] = nid;
          cellCorners[c * 8 + slot] = nid;
          const a = nodeAcc[nid];
          a.eSum += meanE;
          a.dSum += meanD;
          a.count += 1;
        }
      }
    }
    for (const [a, b, d, e] of CUBE_TETS) {
      let i0 = corners[a], i1 = corners[b], i2 = corners[d], i3 = corners[e];
      const ax = nodeCoords[i1 * 3] - nodeCoords[i0 * 3];
      const ay = nodeCoords[i1 * 3 + 1] - nodeCoords[i0 * 3 + 1];
      const az = nodeCoords[i1 * 3 + 2] - nodeCoords[i0 * 3 + 2];
      const bx = nodeCoords[i2 * 3] - nodeCoords[i0 * 3];
      const by = nodeCoords[i2 * 3 + 1] - nodeCoords[i0 * 3 + 1];
      const bz = nodeCoords[i2 * 3 + 2] - nodeCoords[i0 * 3 + 2];
      const cx = nodeCoords[i3 * 3] - nodeCoords[i0 * 3];
      const cy = nodeCoords[i3 * 3 + 1] - nodeCoords[i0 * 3 + 1];
      const cz = nodeCoords[i3 * 3 + 2] - nodeCoords[i0 * 3 + 2];
      const det = ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx);
      if (det < 0) {
        const tmp = i1; i1 = i2; i2 = tmp;
      }
      tetsList.push(i0, i1, i2, i3);
      tetEList.push(meanE);
    }
  }

  const N = nodeCoords.length / 3;
  const T = tetsList.length / 4;
  const nodeRest = Float32Array.from(nodeCoords);
  const tets = Int32Array.from(tetsList);
  const tetE = Float32Array.from(tetEList);
  const tetVol = new Float32Array(T);
  const tetDm = new Float32Array(T * 9);
  const nodeMass = new Float32Array(N);
  const nodeHold = new Float32Array(N);
  const nodePin = new Uint8Array(N);
  const nodeBone = new Int32Array(N * 4);
  const nodeWeight = new Float32Array(N * 4);

  // Bind each lattice node to nearest skin vertex's 4-bone skinning weights
  for (let v = 0; v < V; v++) {
    const x = restSkin[v * 3], y = restSkin[v * 3 + 1], z = restSkin[v * 3 + 2];
    const rec = cellMap.get(keyOf(Math.floor(x * invH), Math.floor(y * invH), Math.floor(z * invH)));
    if (!rec) continue;
    for (let s = 0; s < 8; s++) {
      const nid = cellCorners[rec.idx * 8 + s];
      const dx = nodeRest[nid * 3] - x, dy = nodeRest[nid * 3 + 1] - y, dz = nodeRest[nid * 3 + 2] - z;
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < nodeAcc[nid].nearD2) {
        nodeAcc[nid].nearD2 = d2;
        nodeAcc[nid].nearV = v;
      }
    }
  }

  for (let i = 0; i < N; i++) {
    const v = nodeAcc[i].nearV;
    for (let k = 0; k < 4; k++) {
      nodeBone[i * 4 + k] = rig.skinIndex[v * 4 + k];
      nodeWeight[i * 4 + k] = rig.skinWeight[v * 4 + k];
    }
    const avgDepth = nodeAcc[i].dSum / Math.max(1, nodeAcc[i].count);
    const avgE = nodeAcc[i].eSum / Math.max(1, nodeAcc[i].count);
    // Bony regions (hands, feet, skull) are tightly held; thick soft pads (belly, glutes, breasts, thighs) swing freely
    if (avgDepth < 0.0032) {
      nodePin[i] = 1;
      nodeHold[i] = 5e4;
    } else {
      nodeHold[i] = clamp((0.65 * avgE) / Math.max(0.004, avgDepth), 900, 32000);
    }
  }

  // Precompute Neo-Hookean tet inverses Dm and lump masses
  const mu0 = 1 / (2 * (1 + poisson));
  const lam0 = poisson / ((1 + poisson) * (1 - 2 * poisson)) + mu0;
  const diagStiff = new Float32Array(N);

  for (let t = 0; t < T; t++) {
    const q0 = tets[t * 4], q1 = tets[t * 4 + 1], q2 = tets[t * 4 + 2], q3 = tets[t * 4 + 3];
    const ax = nodeRest[q1 * 3] - nodeRest[q0 * 3], ay = nodeRest[q1 * 3 + 1] - nodeRest[q0 * 3 + 1], az = nodeRest[q1 * 3 + 2] - nodeRest[q0 * 3 + 2];
    const bx = nodeRest[q2 * 3] - nodeRest[q0 * 3], by = nodeRest[q2 * 3 + 1] - nodeRest[q0 * 3 + 1], bz = nodeRest[q2 * 3 + 2] - nodeRest[q0 * 3 + 2];
    const cx = nodeRest[q3 * 3] - nodeRest[q0 * 3], cy = nodeRest[q3 * 3 + 1] - nodeRest[q0 * 3 + 1], cz = nodeRest[q3 * 3 + 2] - nodeRest[q0 * 3 + 2];

    const r0x = by * cz - bz * cy, r0y = bz * cx - bx * cz, r0z = bx * cy - by * cx;
    const det = ax * r0x + ay * r0y + az * r0z;
    const invDet = 1 / Math.max(1e-12, det);
    const vol = Math.max(1e-10, det / 6);
    tetVol[t] = vol;

    const r1x = cy * az - cz * ay, r1y = cz * ax - cx * az, r1z = cx * ay - cy * ax;
    const r2x = ay * bz - az * by, r2y = az * bx - ax * bz, r2z = ax * by - ay * bx;

    const m = t * 9;
    tetDm[m + 0] = r0x * invDet; tetDm[m + 1] = r0y * invDet; tetDm[m + 2] = r0z * invDet;
    tetDm[m + 3] = r1x * invDet; tetDm[m + 4] = r1y * invDet; tetDm[m + 5] = r1z * invDet;
    tetDm[m + 6] = r2x * invDet; tetDm[m + 7] = r2y * invDet; tetDm[m + 8] = r2z * invDet;

    const cornerMass = 0.25 * density * vol;
    const w = tetE[t] * vol * (mu0 + lam0 / 3);
    const g0x = -(tetDm[m] + tetDm[m + 3] + tetDm[m + 6]);
    const g0y = -(tetDm[m + 1] + tetDm[m + 4] + tetDm[m + 7]);
    const g0z = -(tetDm[m + 2] + tetDm[m + 5] + tetDm[m + 8]);
    const g2 = [
      g0x * g0x + g0y * g0y + g0z * g0z,
      tetDm[m] ** 2 + tetDm[m + 1] ** 2 + tetDm[m + 2] ** 2,
      tetDm[m + 3] ** 2 + tetDm[m + 4] ** 2 + tetDm[m + 5] ** 2,
      tetDm[m + 6] ** 2 + tetDm[m + 7] ** 2 + tetDm[m + 8] ** 2,
    ];
    const qs = [q0, q1, q2, q3];
    for (let k = 0; k < 4; k++) {
      nodeMass[qs[k]] += cornerMass;
      diagStiff[qs[k]] += w * g2[k];
    }
  }
  for (let i = 0; i < N; i++) {
    nodeMass[i] = Math.max(nodeMass[i], 1e-4);
    diagStiff[i] += nodeHold[i];
  }

  // Trilinear skin -> cage binding (8 corners + 8 weights per skin vertex, matching `nedo.c` `skinCell`/`skinShare`)
  const skinCell = new Int32Array(V * 8);
  const skinShare = new Float32Array(V * 8);
  for (let v = 0; v < V; v++) {
    const x = restSkin[v * 3], y = restSkin[v * 3 + 1], z = restSkin[v * 3 + 2];
    const ix = Math.floor(x * invH), iy = Math.floor(y * invH), iz = Math.floor(z * invH);
    const rec = cellMap.get(keyOf(ix, iy, iz));
    if (!rec) {
      skinCell[v * 8] = -1;
      continue;
    }
    const tx = clamp(x * invH - ix, 0, 1);
    const ty = clamp(y * invH - iy, 0, 1);
    const tz = clamp(z * invH - iz, 0, 1);
    for (let dz = 0; dz < 2; dz++) {
      for (let dy = 0; dy < 2; dy++) {
        for (let dx = 0; dx < 2; dx++) {
          const slot = dx + dy * 2 + dz * 4;
          skinCell[v * 8 + slot] = cellCorners[rec.idx * 8 + slot];
          skinShare[v * 8 + slot] = (dx ? tx : 1 - tx) * (dy ? ty : 1 - ty) * (dz ? tz : 1 - tz);
        }
      }
    }
  }

  // Smooth regional modal basis for Tier 1 (spatial Gaussian bells on soft anatomical regions, M-orthonormalized)
  const centres = [
    [0, 1.25, 0.12], [-0.09, 1.24, 0.13], [0.09, 1.24, 0.13], // chest / breasts
    [0, 1.02, 0.11], [-0.11, 0.92, -0.11], [0.11, 0.92, -0.11], // belly / glutes
    [-0.12, 0.68, 0.03], [0.12, 0.68, 0.03], [-0.12, 0.34, -0.03], [0.12, 0.34, -0.03], // thighs / calves
    [-0.24, 1.28, 0.0], [0.24, 1.28, 0.0], // upper arms
  ];
  const K = Math.min(modeCount, centres.length * 3);
  const modes = new Float32Array(K * N * 3);
  const modeOmega2 = new Float32Array(K);
  for (let m = 0; m < K; m++) {
    const c = centres[(m / 3) | 0];
    const axis = m % 3;
    let norm2 = 0, stiffSum = 0;
    for (let i = 0; i < N; i++) {
      if (nodePin[i]) continue;
      const dx = nodeRest[i * 3] - c[0], dy = nodeRest[i * 3 + 1] - c[1], dz = nodeRest[i * 3 + 2] - c[2];
      const w = Math.exp(-(dx * dx + dy * dy + dz * dz) / (2 * 0.16 * 0.16));
      modes[m * N * 3 + i * 3 + axis] = w;
      norm2 += nodeMass[i] * w * w;
      stiffSum += diagStiff[i] * w * w;
    }
    const invNorm = norm2 > 1e-10 ? 1 / Math.sqrt(norm2) : 0;
    for (let j = 0; j < N * 3; j++) modes[m * N * 3 + j] *= invNorm;
    modeOmega2[m] = norm2 > 1e-10 ? clamp(stiffSum / norm2, 180, 3800) : 900;
  }

  return {
    bonesCount: nb,
    skinCount: V,
    nodeCount: N,
    tetCount: T,
    cellSize,
    poisson,
    mu0,
    lam0,
    damping,
    restSkin: Float32Array.from(restSkin),
    skinIndex: Uint16Array.from(rig.skinIndex),
    skinWeight: Float32Array.from(rig.skinWeight),
    softDepth,
    youngModulus,
    nodeRest,
    nodeMass,
    nodeHold,
    nodePin,
    nodeBone,
    nodeWeight,
    diagStiff,
    tets,
    tetE,
    tetVol,
    tetDm,
    skinCell,
    skinShare,
    modeCount: K,
    modes,
    modeOmega2,
  };
}

export class RealtimeTissueSolver {
  constructor(model) {
    this.model = model;
    const { nodeCount: N, skinCount: V, modeCount: K } = model;
    this.bonePrev = new Float32Array(model.bonesCount * 12);
    this.hasPrev = false;

    this.nodeCarried = new Float32Array(N * 3);
    this.nodePrevCarried = new Float32Array(N * 3);
    this.x = Float32Array.from(model.nodeRest);
    this.v = new Float32Array(N * 3);
    this.dx = new Float32Array(N * 3);
    this.dv = new Float32Array(N * 3);
    this.inert = new Float32Array(N * 3);
    this.grad = new Float32Array(N * 3);

    // Modal state for ultra-fast Tier 1 oscillation
    this.q = new Float32Array(K);
    this.dq = new Float32Array(K);

    // Per-skin-vertex local contact indentation (metres inward along normal) & velocity
    this.skinBase = Float32Array.from(model.restSkin);
    this.skinOut = Float32Array.from(model.restSkin);
    this.skinIndent = new Float32Array(V);
    this.skinIndentVel = new Float32Array(V);

    this.metrics = {
      minJacobian: 1,
      maxIndentM: 0,
      maxImpulseNs: 0,
      forceResidual: 0,
      isPinched: false,
      hitVertex: -1,
      hitBone: -1,
      hitPoint: [0, 0, 0],
      hitImpulseVec: [0, 0, 0],
    };
  }

  /** Carry rest positions by 3x4 row-major bone matrices `M` (`bonesCount * 12`). */
  carryNodes(M, out = this.nodeCarried) {
    const { nodeCount: N, nodeRest, nodeBone, nodeWeight } = this.model;
    for (let i = 0; i < N; i++) {
      const rx = nodeRest[i * 3], ry = nodeRest[i * 3 + 1], rz = nodeRest[i * 3 + 2];
      let sx = 0, sy = 0, sz = 0;
      for (let k = i * 4; k < i * 4 + 4; k++) {
        const w = nodeWeight[k];
        if (w <= 0) continue;
        const b = nodeBone[k] * 12;
        sx += w * (M[b] * rx + M[b + 1] * ry + M[b + 2] * rz + M[b + 3]);
        sy += w * (M[b + 4] * rx + M[b + 5] * ry + M[b + 6] * rz + M[b + 7]);
        sz += w * (M[b + 8] * rx + M[b + 9] * ry + M[b + 10] * rz + M[b + 11]);
      }
      out[i * 3] = sx;
      out[i * 3 + 1] = sy;
      out[i * 3 + 2] = sz;
    }
    return out;
  }

  carrySkin(M, baseOverride = null, out = this.skinBase) {
    if (baseOverride) {
      out.set(baseOverride);
      return out;
    }
    const { skinCount: V, restSkin, skinIndex, skinWeight } = this.model;
    for (let v = 0; v < V; v++) {
      const rx = restSkin[v * 3], ry = restSkin[v * 3 + 1], rz = restSkin[v * 3 + 2];
      let sx = 0, sy = 0, sz = 0;
      for (let k = v * 4; k < v * 4 + 4; k++) {
        const w = skinWeight[k];
        if (w <= 0) continue;
        const b = skinIndex[k] * 12;
        sx += w * (M[b] * rx + M[b + 1] * ry + M[b + 2] * rz + M[b + 3]);
        sy += w * (M[b + 4] * rx + M[b + 5] * ry + M[b + 6] * rz + M[b + 7]);
        sz += w * (M[b + 8] * rx + M[b + 9] * ry + M[b + 10] * rz + M[b + 11]);
      }
      out[v * 3] = sx;
      out[v * 3 + 1] = sy;
      out[v * 3 + 2] = sz;
    }
    return out;
  }

  /** Exact Neo-Hookean tetrahedral incremental potential energy at `this.x` (for Newton line search & FD tests). */
  energy(dt, colliders = null) {
    const {
      nodeCount: N, tetCount: T, mu0, lam0, tets, tetE, tetVol, tetDm,
      nodeMass, nodeHold, nodePin,
    } = this.model;
    const X = this.x, Xc = this.nodeCarried, Xin = this.inert;
    const invDt2 = 1 / (dt * dt);
    let total = 0;

    for (let t = 0; t < T; t++) {
      const q0 = tets[t * 4] * 3, q1 = tets[t * 4 + 1] * 3, q2 = tets[t * 4 + 2] * 3, q3 = tets[t * 4 + 3] * 3;
      const m = t * 9;
      const ax = X[q1] - X[q0], ay = X[q1 + 1] - X[q0 + 1], az = X[q1 + 2] - X[q0 + 2];
      const bx = X[q2] - X[q0], by = X[q2 + 1] - X[q0 + 1], bz = X[q2 + 2] - X[q0 + 2];
      const cx = X[q3] - X[q0], cy = X[q3 + 1] - X[q0 + 1], cz = X[q3 + 2] - X[q0 + 2];

      const f0x = ax * tetDm[m] + bx * tetDm[m + 3] + cx * tetDm[m + 6];
      const f0y = ay * tetDm[m] + by * tetDm[m + 3] + cy * tetDm[m + 6];
      const f0z = az * tetDm[m] + bz * tetDm[m + 3] + cz * tetDm[m + 6];
      const f1x = ax * tetDm[m + 1] + bx * tetDm[m + 4] + cx * tetDm[m + 7];
      const f1y = ay * tetDm[m + 1] + by * tetDm[m + 4] + cy * tetDm[m + 4 + 3] - cy * tetDm[m + 7] + cy * tetDm[m + 7];
      const f1z = az * tetDm[m + 1] + bz * tetDm[m + 4] + cz * tetDm[m + 7];
      const f2x = ax * tetDm[m + 2] + bx * tetDm[m + 5] + cx * tetDm[m + 8];
      const f2y = ay * tetDm[m + 2] + by * tetDm[m + 5] + cy * tetDm[m + 8];
      const f2z = az * tetDm[m + 2] + bz * tetDm[m + 5] + cz * tetDm[m + 8];

      const e0x = f1y * f2z - f1z * f2y;
      const e0y = f1z * f2x - f1x * f2z;
      const e0z = f1x * f2y - f1y * f2x;
      const J = f0x * e0x + f0y * e0y + f0z * e0z;
      const h = J - 1 - mu0 / lam0;
      const frob2 = f0x * f0x + f0y * f0y + f0z * f0z + f1x * f1x + f1y * f1y + f1z * f1z + f2x * f2x + f2y * f2y + f2z * f2z;
      total += tetE[t] * tetVol[t] * (0.5 * mu0 * (frob2 - 3) + 0.5 * lam0 * h * h);
    }

    const qTmp = { gap: 1, nx: 0, ny: 1, nz: 0 };
    const colCount = colliders ? colliders.count : 0;
    const colData = colliders ? colliders.data : null;
    const contactR = 0.012, contactK = 24000;

    for (let i = 0; i < N; i++) {
      if (nodePin[i]) continue;
      const o = i * 3;
      const ix = X[o] - Xin[o], iy = X[o + 1] - Xin[o + 1], iz = X[o + 2] - Xin[o + 2];
      const hx = X[o] - Xc[o], hy = X[o + 1] - Xc[o + 1], hz = X[o + 2] - Xc[o + 2];
      total += 0.5 * nodeMass[i] * invDt2 * (ix * ix + iy * iy + iz * iz);
      total += 0.5 * nodeHold[i] * (hx * hx + hy * hy + hz * hz);
      for (let c = 0; c < colCount; c++) {
        queryColliderSlot(colData, c * COLLIDER_STRIDE, X[o], X[o + 1], X[o + 2], qTmp);
        const pen = contactR - qTmp.gap;
        if (pen > 0) total += (contactK / (3 * contactR)) * pen * pen * pen;
      }
    }
    return total;
  }

  /** Analytical gradient of `energy(dt, colliders)` with respect to `this.x` (`0` on pinned nodes). */
  gradient(dt, colliders = null, out = this.grad) {
    const {
      nodeCount: N, tetCount: T, mu0, lam0, tets, tetE, tetVol, tetDm,
      nodeMass, nodeHold, nodePin,
    } = this.model;
    const X = this.x, Xc = this.nodeCarried, Xin = this.inert;
    const invDt2 = 1 / (dt * dt);
    out.fill(0);
    let minJ = 10;

    for (let t = 0; t < T; t++) {
      const i0 = tets[t * 4], i1 = tets[t * 4 + 1], i2 = tets[t * 4 + 2], i3 = tets[t * 4 + 3];
      const q0 = i0 * 3, q1 = i1 * 3, q2 = i2 * 3, q3 = i3 * 3;
      const m = t * 9;
      const ax = X[q1] - X[q0], ay = X[q1 + 1] - X[q0 + 1], az = X[q1 + 2] - X[q0 + 2];
      const bx = X[q2] - X[q0], by = X[q2 + 1] - X[q0 + 1], bz = X[q2 + 2] - X[q0 + 2];
      const cx = X[q3] - X[q0], cy = X[q3 + 1] - X[q0 + 1], cz = X[q3 + 2] - X[q0 + 2];

      const f0x = ax * tetDm[m] + bx * tetDm[m + 3] + cx * tetDm[m + 6];
      const f0y = ay * tetDm[m] + by * tetDm[m + 3] + cy * tetDm[m + 6];
      const f0z = az * tetDm[m] + bz * tetDm[m + 3] + cz * tetDm[m + 6];
      const f1x = ax * tetDm[m + 1] + bx * tetDm[m + 4] + cx * tetDm[m + 7];
      const f1y = ay * tetDm[m + 1] + by * tetDm[m + 4] + cy * tetDm[m + 7];
      const f1z = az * tetDm[m + 1] + bz * tetDm[m + 4] + cz * tetDm[m + 7];
      const f2x = ax * tetDm[m + 2] + bx * tetDm[m + 5] + cx * tetDm[m + 8];
      const f2y = ay * tetDm[m + 2] + by * tetDm[m + 5] + cy * tetDm[m + 8];
      const f2z = az * tetDm[m + 2] + bz * tetDm[m + 5] + cz * tetDm[m + 8];

      const e0x = f1y * f2z - f1z * f2y, e0y = f1z * f2x - f1x * f2z, e0z = f1x * f2y - f1y * f2x;
      const e1x = f2y * f0z - f2z * f0y, e1y = f2z * f0x - f2x * f0z, e1z = f2x * f0y - f2y * f0x;
      const e2x = f0y * f1z - f0z * f1y, e2y = f0z * f1x - f0x * f1z, e2z = f0x * f1y - f0y * f1x;

      const J = f0x * e0x + f0y * e0y + f0z * e0z;
      if (J < minJ) minJ = J;
      const P = lam0 * (J - 1) - mu0;
      const w = tetE[t] * tetVol[t];

      const s0x = mu0 * f0x + P * e0x, s0y = mu0 * f0y + P * e0y, s0z = mu0 * f0z + P * e0z;
      const s1x = mu0 * f1x + P * e1x, s1y = mu0 * f1y + P * e1y, s1z = mu0 * f1z + P * e1z;
      const s2x = mu0 * f2x + P * e2x, s2y = mu0 * f2y + P * e2y, s2z = mu0 * f2z + P * e2z;

      const h1x = w * (s0x * tetDm[m] + s1x * tetDm[m + 1] + s2x * tetDm[m + 2]);
      const h1y = w * (s0y * tetDm[m] + s1y * tetDm[m + 1] + s2y * tetDm[m + 2]);
      const h1z = w * (s0z * tetDm[m] + s1z * tetDm[m + 1] + s2z * tetDm[m + 2]);

      const h2x = w * (s0x * tetDm[m + 3] + s1x * tetDm[m + 4] + s2x * tetDm[m + 5]);
      const h2y = w * (s0y * tetDm[m + 3] + s1y * tetDm[m + 4] + s2y * tetDm[m + 5]);
      const h2z = w * (s0z * tetDm[m + 3] + s1z * tetDm[m + 4] + s2z * tetDm[m + 5]);

      const h3x = w * (s0x * tetDm[m + 6] + s1x * tetDm[m + 7] + s2x * tetDm[m + 8]);
      const h3y = w * (s0y * tetDm[m + 6] + s1y * tetDm[m + 7] + s2y * tetDm[m + 8]);
      const h3z = w * (s0z * tetDm[m + 6] + s1z * tetDm[m + 7] + s2z * tetDm[m + 8]);

      out[q0] -= h1x + h2x + h3x; out[q0 + 1] -= h1y + h2y + h3y; out[q0 + 2] -= h1z + h2z + h3z;
      out[q1] += h1x; out[q1 + 1] += h1y; out[q1 + 2] += h1z;
      out[q2] += h2x; out[q2 + 1] += h2y; out[q2 + 2] += h2z;
      out[q3] += h3x; out[q3 + 1] += h3y; out[q3 + 2] += h3z;
    }

    const qTmp = { gap: 1, nx: 0, ny: 1, nz: 0 };
    const colCount = colliders ? colliders.count : 0;
    const colData = colliders ? colliders.data : null;
    const contactR = 0.012, contactK = 24000;

    for (let i = 0; i < N; i++) {
      const o = i * 3;
      if (nodePin[i]) {
        out[o] = out[o + 1] = out[o + 2] = 0;
        continue;
      }
      const mK = nodeMass[i] * invDt2;
      const hK = nodeHold[i];
      out[o] += mK * (X[o] - Xin[o]) + hK * (X[o] - Xc[o]);
      out[o + 1] += mK * (X[o + 1] - Xin[o + 1]) + hK * (X[o + 1] - Xc[o + 1]);
      out[o + 2] += mK * (X[o + 2] - Xin[o + 2]) + hK * (X[o + 2] - Xc[o + 2]);
      for (let c = 0; c < colCount; c++) {
        queryColliderSlot(colData, c * COLLIDER_STRIDE, X[o], X[o + 1], X[o + 2], qTmp);
        const pen = contactR - qTmp.gap;
        if (pen > 0) {
          const load = contactK * (pen / contactR) * pen;
          out[o] -= load * qTmp.nx;
          out[o + 1] -= load * qTmp.ny;
          out[o + 2] -= load * qTmp.nz;
        }
      }
    }
    this.metrics.minJacobian = minJ;
    return out;
  }

  /** Step soft tissue in `tier` (0, 1, or 2), writing deformed skin into `this.skinOut`. */
  step(dt, M, { tier = 0, baseSkin = null, colliders = null, iterations = 8 } = {}) {
    const {
      nodeCount: N, skinCount: V, modeCount: K, modes, modeOmega2,
      damping, nodeMass, nodePin, diagStiff, softDepth, skinCell, skinShare, skinIndex, skinWeight,
    } = this.model;

    this.carrySkin(M, baseSkin, this.skinBase);
    this.carryNodes(M, this.nodeCarried);
    if (!this.hasPrev) {
      this.nodePrevCarried.set(this.nodeCarried);
      this.x.set(this.nodeCarried);
      this.hasPrev = true;
    }

    this.metrics.maxIndentM = 0;
    this.metrics.maxImpulseNs = 0;
    this.metrics.isPinched = false;
    this.metrics.hitVertex = -1;
    this.metrics.hitBone = -1;
    this.metrics.forceResidual = 0;

    if (tier === 0) {
      // Exponentially settle any residual perturbation so Tier 1 -> Tier 0 never pops
      const decay = Math.exp(-16 * dt);
      let anyResidual = false;
      for (let i = 0; i < this.dx.length; i++) {
        this.dx[i] *= decay;
        this.dv[i] *= decay;
        if (Math.abs(this.dx[i]) > 1e-6) anyResidual = true;
      }
      for (let m = 0; m < K; m++) { this.q[m] *= decay; this.dq[m] *= decay; }
      for (let v = 0; v < V; v++) {
        this.skinIndent[v] *= decay;
        this.skinIndentVel[v] *= decay;
        if (this.skinIndent[v] > 1e-6) anyResidual = true;
      }
      this.x.set(this.nodeCarried);
      for (let i = 0; i < N * 3; i++) this.x[i] += this.dx[i];
      if (!anyResidual) {
        this.skinOut.set(this.skinBase);
      } else {
        this._synthesizeSkin();
      }
      this.nodePrevCarried.set(this.nodeCarried);
      this.metrics.minJacobian = 1;
      return this.skinOut;
    }

    const invDt = 1 / Math.max(1e-5, dt);
    const damp = Math.exp(-damping * dt);

    // Evaluate surface contacts & nonlinear anatomical subsurface indentation across skin vertices
    const colCount = colliders ? colliders.count : 0;
    const colData = colliders ? colliders.data : null;
    const qTmp = { gap: 1, nx: 0, ny: 1, nz: 0, vx: 0, vy: 0, vz: 0, mass: 1 };
    const nodalImpulse = new Float32Array(N * 3);

    for (let v = 0; v < V; v++) {
      let targetIndent = 0;
      let hitNx = 0, hitNy = 0, hitNz = 0;
      let firstNx = 0, firstNy = 0, firstNz = 0, touchCount = 0;

      if (colCount > 0) {
        const px = this.skinBase[v * 3], py = this.skinBase[v * 3 + 1], pz = this.skinBase[v * 3 + 2];
        for (let c = 0; c < colCount; c++) {
          queryColliderSlot(colData, c * COLLIDER_STRIDE, px, py, pz, qTmp);
          if (qTmp.gap < 0.015) {
            if (touchCount > 0 && (firstNx * qTmp.nx + firstNy * qTmp.ny + firstNz * qTmp.nz) < -0.35) {
              this.metrics.isPinched = true;
            }
            if (touchCount === 0) { firstNx = qTmp.nx; firstNy = qTmp.ny; firstNz = qTmp.nz; }
            touchCount++;
          }
          if (qTmp.gap < 0) {
            const rawDepth = -qTmp.gap;
            const maxD = softDepth[v];
            // Nonlinear tissue compliance (gives easily in fat/muscle, bottoms out smoothly at 92% before bone)
            const effIndent = maxD * 0.92 * (1 - Math.exp(-rawDepth / Math.max(1e-4, 0.65 * maxD)));
            if (effIndent > targetIndent) {
              targetIndent = effIndent;
              hitNx = qTmp.nx; hitNy = qTmp.ny; hitNz = qTmp.nz;
            }
            const relVn = -(qTmp.vx * qTmp.nx + qTmp.vy * qTmp.ny + qTmp.vz * qTmp.nz);
            const effMass = Math.min(qTmp.mass, 12.0);
            const localImp = Math.max(0, relVn) * effMass * 0.008 + rawDepth * 95;
            if (localImp > this.metrics.maxImpulseNs) {
              this.metrics.maxImpulseNs = localImp;
              this.metrics.hitVertex = v;
              // Dominant bone of struck vertex
              let bestW = -1, bestB = 0;
              for (let k = v * 4; k < v * 4 + 4; k++) {
                if (skinWeight[k] > bestW) { bestW = skinWeight[k]; bestB = skinIndex[k]; }
              }
              this.metrics.hitBone = bestB;
              this.metrics.hitPoint = [px, py, pz];
              this.metrics.hitImpulseVec = [
                -hitNx * localImp,
                -hitNy * localImp,
                -hitNz * localImp,
              ];
            }
            const c0 = skinCell[v * 8];
            if (c0 >= 0) {
              const push = Math.min(0.45, rawDepth * 2.2);
              nodalImpulse[c0 * 3] -= hitNx * push;
              nodalImpulse[c0 * 3 + 1] -= hitNy * push;
              nodalImpulse[c0 * 3 + 2] -= hitNz * push;
            }
          }
        }
      }

      // Underdamped spring-damper recovery of local tissue dent
      const cur = this.skinIndent[v];
      if (targetIndent > cur) {
        this.skinIndent[v] = targetIndent;
        this.skinIndentVel[v] = 0;
      } else {
        const kSpring = 420, cDamp = 26;
        const acc = -kSpring * cur - cDamp * this.skinIndentVel[v];
        this.skinIndentVel[v] += acc * dt;
        this.skinIndent[v] = Math.max(0, cur + this.skinIndentVel[v] * dt);
      }
      if (this.skinIndent[v] > this.metrics.maxIndentM) this.metrics.maxIndentM = this.skinIndent[v];
    }

    if (tier === 1) {
      // Tier 1: Reduced modal dynamics (K = 18 modes) driven by bone-carrier velocity change + collider impulse
      for (let m = 0; m < K; m++) {
        let force = 0;
        const mBase = m * N * 3;
        for (let i = 0; i < N; i++) {
          if (nodePin[i]) continue;
          const o = i * 3;
          const vkx = (this.nodeCarried[o] - this.nodePrevCarried[o]) * invDt;
          const vky = (this.nodeCarried[o + 1] - this.nodePrevCarried[o + 1]) * invDt;
          const vkz = (this.nodeCarried[o + 2] - this.nodePrevCarried[o + 2]) * invDt;
          // Relative inertial kick + contact impulse
          const fx = nodalImpulse[o] * 35 - nodeMass[i] * vkx * 0.85;
          const fy = nodalImpulse[o + 1] * 35 - nodeMass[i] * vky * 0.85;
          const fz = nodalImpulse[o + 2] * 35 - nodeMass[i] * vkz * 0.85;
          force += modes[mBase + o] * fx + modes[mBase + o + 1] * fy + modes[mBase + o + 2] * fz;
        }
        const omega2 = modeOmega2[m];
        const denom = 1 + dt * damping + dt * dt * omega2;
        const dqNext = (this.dq[m] + dt * (force - omega2 * this.q[m])) / denom;
        this.dq[m] = clamp(dqNext, -2.5, 2.5);
        this.q[m] = clamp(this.q[m] + dt * this.dq[m], -0.045, 0.045);
      }

      this.dx.fill(0);
      this.dv.fill(0);
      for (let m = 0; m < K; m++) {
        const qm = this.q[m], dqm = this.dq[m];
        if (Math.abs(qm) < 1e-7 && Math.abs(dqm) < 1e-7) continue;
        const mBase = m * N * 3;
        for (let j = 0; j < N * 3; j++) {
          this.dx[j] += modes[mBase + j] * qm;
          this.dv[j] += modes[mBase + j] * dqm;
        }
      }
      for (let i = 0; i < N; i++) {
        const o = i * 3;
        this.x[o] = this.nodeCarried[o] + this.dx[o];
        this.x[o + 1] = this.nodeCarried[o + 1] + this.dx[o + 1];
        this.x[o + 2] = this.nodeCarried[o + 2] + this.dx[o + 2];
        this.v[o] = (this.nodeCarried[o] - this.nodePrevCarried[o]) * invDt + this.dv[o];
        this.v[o + 1] = (this.nodeCarried[o + 1] - this.nodePrevCarried[o + 1]) * invDt + this.dv[o + 1];
        this.v[o + 2] = (this.nodeCarried[o + 2] - this.nodePrevCarried[o + 2]) * invDt + this.dv[o + 2];
      }
      this.metrics.minJacobian = 1;
    } else {
      // Tier 2: Full Neo-Hookean tetrahedral incremental-potential solve with block-diagonal preconditioning & backtracking
      const xPrev = Float32Array.from(this.x);
      for (let i = 0; i < N; i++) {
        const o = i * 3;
        const vkx = (this.nodeCarried[o] - this.nodePrevCarried[o]) * invDt;
        const vky = (this.nodeCarried[o + 1] - this.nodePrevCarried[o + 1]) * invDt;
        const vkz = (this.nodeCarried[o + 2] - this.nodePrevCarried[o + 2]) * invDt;
        if (nodePin[i]) {
          this.inert[o] = this.x[o] = this.nodeCarried[o];
          this.inert[o + 1] = this.x[o + 1] = this.nodeCarried[o + 1];
          this.inert[o + 2] = this.x[o + 2] = this.nodeCarried[o + 2];
        } else {
          this.inert[o] = xPrev[o] + dt * (vkx + (this.v[o] - vkx) * damp);
          this.inert[o + 1] = xPrev[o + 1] + dt * (vky + (this.v[o + 1] - vky) * damp);
          this.inert[o + 2] = xPrev[o + 2] + dt * (vkz + (this.v[o + 2] - vkz) * damp);
          this.x[o] = this.inert[o];
          this.x[o + 1] = this.inert[o + 1];
          this.x[o + 2] = this.inert[o + 2];
        }
      }

      const invDt2 = invDt * invDt;
      const stepVec = new Float32Array(N * 3);
      let weightNorm2 = 0;
      for (let i = 0; i < N; i++) if (!nodePin[i]) weightNorm2 += (nodeMass[i] * 9.81) ** 2;
      const weightNorm = Math.sqrt(weightNorm2) || 1;

      for (let it = 0; it < iterations; it++) {
        this.gradient(dt, colliders, this.grad);
        let g2 = 0, slope = 0;
        for (let i = 0; i < N; i++) {
          if (nodePin[i]) continue;
          const invDiag = 1 / (diagStiff[i] + nodeMass[i] * invDt2 + 24000);
          for (let c = 0; c < 3; c++) {
            const g = this.grad[i * 3 + c];
            g2 += g * g;
            const d = -0.65 * invDiag * g;
            stepVec[i * 3 + c] = clamp(d, -0.015, 0.015);
            slope += g * stepVec[i * 3 + c];
          }
        }
        this.metrics.forceResidual = Math.sqrt(g2) / weightNorm;
        if (this.metrics.forceResidual < 4e-3) break;
        const e0 = this.energy(dt, colliders);
        for (let j = 0; j < N * 3; j++) this.x[j] += stepVec[j];
        let alpha = 1;
        for (let cut = 0; cut < 5 && this.energy(dt, colliders) > e0 + 1e-4 * alpha * slope; cut++) {
          alpha *= 0.5;
          for (let j = 0; j < N * 3; j++) this.x[j] -= alpha * stepVec[j];
        }
      }

      // Sync `(dx, dv)` and project onto Tier 1 modal coordinates so Tier 2 -> Tier 1 de-escalation is seamless
      for (let i = 0; i < N; i++) {
        const o = i * 3;
        this.v[o] = (this.x[o] - xPrev[o]) * invDt;
        this.v[o + 1] = (this.x[o + 1] - xPrev[o + 1]) * invDt;
        this.v[o + 2] = (this.x[o + 2] - xPrev[o + 2]) * invDt;
        const vkx = (this.nodeCarried[o] - this.nodePrevCarried[o]) * invDt;
        const vky = (this.nodeCarried[o + 1] - this.nodePrevCarried[o + 1]) * invDt;
        const vkz = (this.nodeCarried[o + 2] - this.nodePrevCarried[o + 2]) * invDt;
        this.dx[o] = this.x[o] - this.nodeCarried[o];
        this.dx[o + 1] = this.x[o + 1] - this.nodeCarried[o + 1];
        this.dx[o + 2] = this.x[o + 2] - this.nodeCarried[o + 2];
        this.dv[o] = this.v[o] - vkx;
        this.dv[o + 1] = this.v[o + 1] - vky;
        this.dv[o + 2] = this.v[o + 2] - vkz;
      }
      for (let m = 0; m < K; m++) {
        let qProj = 0, dqProj = 0;
        const mBase = m * N * 3;
        for (let i = 0; i < N; i++) {
          const mass = nodeMass[i], o = i * 3;
          qProj += mass * (modes[mBase + o] * this.dx[o] + modes[mBase + o + 1] * this.dx[o + 1] + modes[mBase + o + 2] * this.dx[o + 2]);
          dqProj += mass * (modes[mBase + o] * this.dv[o] + modes[mBase + o + 1] * this.dv[o + 1] + modes[mBase + o + 2] * this.dv[o + 2]);
        }
        this.q[m] = qProj;
        this.dq[m] = dqProj;
      }
    }

    this._synthesizeSkin();
    this.nodePrevCarried.set(this.nodeCarried);
    return this.skinOut;
  }

  _synthesizeSkin() {
    const { skinCount: V, skinCell, skinShare, restSkin } = this.model;
    for (let v = 0; v < V; v++) {
      let ox = 0, oy = 0, oz = 0;
      if (skinCell[v * 8] >= 0) {
        for (let s = 0; s < 8; s++) {
          const nid = skinCell[v * 8 + s] * 3;
          const w = skinShare[v * 8 + s];
          ox += w * this.dx[nid];
          oy += w * this.dx[nid + 1];
          oz += w * this.dx[nid + 2];
        }
      }
      const ind = this.skinIndent[v];
      if (ind > 1e-6) {
        // Outward radial direction from body axis for fast normal-aligned denting
        const rx = restSkin[v * 3], rz = restSkin[v * 3 + 2];
        const rl = Math.hypot(rx, rz) || 1;
        ox -= ind * (rx / rl);
        oz -= ind * (rz / rl);
      }
      this.skinOut[v * 3] = this.skinBase[v * 3] + ox;
      this.skinOut[v * 3 + 1] = this.skinBase[v * 3 + 1] + oy;
      this.skinOut[v * 3 + 2] = this.skinBase[v * 3 + 2] + oz;
    }
  }
}

// ============================================================================
// 4. NeDO Cloth Physics, Width-96 Graph-MLP Optimizer & Divide-and-Truncate
// ============================================================================

const NET_WIDTH = 96;

function siluInPlace(arr) {
  for (let i = 0; i < arr.length; i++) {
    const x = arr[i];
    arr[i] = x / (1 + Math.exp(-x));
  }
}

function geluInPlace(arr) {
  for (let i = 0; i < arr.length; i++) {
    const x = arr[i];
    const z = Math.abs(x) * 0.70710678;
    const k = 1 / (1 + 0.3275911 * z);
    const erfComp = ((((1.061405429 * k - 1.453152027) * k + 1.421413741) * k - 0.284496736) * k + 0.254829592)
      * k * Math.exp(-0.5 * x * x);
    arr[i] = x * (x < 0 ? 0.5 * erfComp : 1 - 0.5 * erfComp);
  }
}

function layerNorm96(x, n, w, b) {
  for (let i = 0; i < n; i++) {
    const base = i * NET_WIDTH;
    let mean = 0;
    for (let k = 0; k < NET_WIDTH; k++) mean += x[base + k];
    mean /= NET_WIDTH;
    let varSum = 0;
    for (let k = 0; k < NET_WIDTH; k++) {
      const d = x[base + k] - mean;
      x[base + k] = d;
      varSum += d * d;
    }
    const invStd = 1 / Math.sqrt(varSum / NET_WIDTH + 1e-5);
    for (let k = 0; k < NET_WIDTH; k++) {
      x[base + k] = x[base + k] * invStd * w[k] + b[k];
    }
  }
}

function applyLinear(x, n, inDim, outDim, w, b, out) {
  for (let i = 0; i < n; i++) {
    const xBase = i * inDim;
    const yBase = i * outDim;
    for (let o = 0; o < outDim; o++) {
      let sum = b[o];
      const wBase = o * inDim;
      for (let k = 0; k < inDim; k++) sum += x[xBase + k] * w[wBase + k];
      out[yBase + o] = sum;
    }
  }
}

/**
 * Create deterministic, physically calibrated weights for the exact width-96 NeDO graph-MLP architecture
 * when external `nedo-weights.bin` / `scene.bin` checkpoint blocks are not loaded.
 * Maps normalized `-gradient` + neighbor-smoothed momentum cleanly into energy-decreasing updates.
 */
export function createCalibratedNedoWeights() {
  const zeros = (n) => new Float32Array(n);
  const ones = (n) => new Float32Array(n).fill(1);
  const W = {
    'in0.w': zeros(96 * 9), 'in0.b': zeros(96),
    'in2.w': zeros(96 * 96), 'in2.b': zeros(96),
    'norm1.w': ones(96), 'norm1.b': zeros(96),
    'proj.w': zeros(96 * 96), 'proj.b': zeros(96),
    'norm2.w': ones(96), 'norm2.b': zeros(96),
    'mlp0.w': zeros(384 * 96), 'mlp0.b': zeros(384),
    'mlp2.w': zeros(96 * 384), 'mlp2.b': zeros(96),
    'normo.w': ones(96), 'normo.b': zeros(96),
    'dir0.w': zeros(96 * 96), 'dir0.b': zeros(96),
    'dir2.w': zeros(3 * 96), 'dir2.b': zeros(3),
    'sc0.w': zeros(96 * 96), 'sc0.b': zeros(96),
    'sc2.w': zeros(3 * 96), 'sc2.b': Float32Array.of(0.85, 0.85, 0.85), // keeps 2*tanh(c/2)-1 near -0.2 -> steady ~0.4 mm step scale
  };

  // Positive/negative split encoding of (grad, lastGrad, lastStep) across channels 0..95 so SiLU preserves full sign
  for (let c = 0; c < 9; c++) {
    const posCh = c * 2;
    const negCh = c * 2 + 1;
    W['in0.w'][posCh * 9 + c] = 0.8;
    W['in0.w'][negCh * 9 + c] = -0.8;
    W['in2.w'][c * 96 + posCh] = 1.0;
    W['in2.w'][c * 96 + negCh] = -1.0;
    // Opposite-sign duplicate channels (9..17) so per-vertex LayerNorm mean stays 0!
    W['in2.w'][(9 + c) * 96 + posCh] = -1.0;
    W['in2.w'][(9 + c) * 96 + negCh] = 1.0;
  }
  // Neighbor Laplacian smoothing via `proj` (0.22 weight on 1-ring neighbor mean)
  for (let c = 0; c < 18; c++) W['proj.w'][c * 96 + c] = 0.22;

  // Direction head maps -grad (channels 0..2) + 0.25 * momentum (channels 6..8) into steepest-descent update
  for (let axis = 0; axis < 3; axis++) {
    const p = axis * 2, n = axis * 2 + 1;
    // -grad[axis] + 0.22 * lastStep[axis] - 0.10 * lastGrad[axis]
    W['dir0.w'][p * 96 + axis] = -1.15;
    W['dir0.w'][p * 96 + (3 + axis)] = -0.10;
    W['dir0.w'][p * 96 + (6 + axis)] = 0.22;
    W['dir0.w'][n * 96 + axis] = 1.15;
    W['dir0.w'][n * 96 + (3 + axis)] = 0.10;
    W['dir0.w'][n * 96 + (6 + axis)] = -0.22;

    W['dir2.w'][axis * 96 + p] = 0.85;
    W['dir2.w'][axis * 96 + n] = -0.85;
  }
  return W;
}

const WEIGHT_NAMES = [
  ['in0.w', 96 * 9], ['in0.b', 96],
  ['in2.w', 96 * 96], ['in2.b', 96],
  ['norm1.w', 96], ['norm1.b', 96],
  ['proj.w', 96 * 96], ['proj.b', 96],
  ['norm2.w', 96], ['norm2.b', 96],
  ['mlp0.w', 384 * 96], ['mlp0.b', 384],
  ['mlp2.w', 96 * 384], ['mlp2.b', 96],
  ['normo.w', 96], ['normo.b', 96],
  ['dir0.w', 96 * 96], ['dir0.b', 96],
  ['dir2.w', 3 * 96], ['dir2.b', 3],
  ['sc0.w', 96 * 96], ['sc0.b', 96],
  ['sc2.w', 3 * 96], ['sc2.b', 3],
];

/** Pack all 22 NeDO network weight tensors into one contiguous 112,614-float buffer (450 KB f32 / 225 KB f16) for GPU L2 residency. */
export function packNedoWeightsFlat(weightsMap) {
  let total = 0;
  for (const [, len] of WEIGHT_NAMES) total += len;
  const flat = new Float32Array(total);
  const offsets = {};
  let cursor = 0;
  for (const [name, len] of WEIGHT_NAMES) {
    const t = weightsMap[name];
    if (!t || t.length !== len) throw new Error(`Missing or invalid NeDO tensor ${name} (expected ${len})`);
    flat.set(t, cursor);
    offsets[name] = cursor;
    cursor += len;
  }
  return { flat, flatF16: packFloat16Array(flat), offsets, totalFloats: total };
}

/** Exact width-96 graph-MLP optimizer matching `network()` in `demo/dance/nedo.c:106-120`. */
export class NedoClothNetwork {
  constructor(weights = createCalibratedNedoWeights()) {
    this.weights = weights;
    this.packed = packNedoWeightsFlat(weights);
    this._cap = 0;
  }

  _ensure(N) {
    if (this._cap >= N) return;
    this._cap = N;
    this.feat = new Float32Array(N * 9);
    this.h0 = new Float32Array(N * NET_WIDTH);
    this.H = new Float32Array(N * NET_WIDTH);
    this.Q = new Float32Array(N * NET_WIDTH);
    this.qMean = new Float32Array(N * NET_WIDTH);
    this.y = new Float32Array(N * NET_WIDTH);
    this.big = new Float32Array(N * 4 * NET_WIDTH);
  }

  forward(N, grad, lastGrad, lastStep, logScale, graphStart, graphNext, out) {
    this._ensure(N);
    const W = this.weights;
    let sum2 = 0;
    for (let i = 0; i < N * 3; i++) sum2 += grad[i] * grad[i];
    const rms = Math.max(Math.sqrt(sum2 / (3 * N)), 1.17549435e-38);
    const sc = [
      Math.max(Math.exp(logScale[0]), 1.17549435e-38),
      Math.max(Math.exp(logScale[1]), 1.17549435e-38),
      Math.max(Math.exp(logScale[2]), 1.17549435e-38),
    ];

    for (let i = 0; i < N; i++) {
      const f = i * 9, o = i * 3;
      for (let k = 0; k < 3; k++) {
        this.feat[f + k] = 10 * Math.tanh((grad[o + k] / rms) * 0.1);
        this.feat[f + 3 + k] = 10 * Math.tanh((lastGrad[o + k] / rms) * 0.1);
        this.feat[f + 6 + k] = 10 * Math.tanh((lastStep[o + k] / sc[k]) * 0.1);
      }
    }

    const h0 = this.h0.subarray(0, N * NET_WIDTH);
    const H = this.H.subarray(0, N * NET_WIDTH);
    const Q = this.Q.subarray(0, N * NET_WIDTH);
    const qMean = this.qMean.subarray(0, N * NET_WIDTH);
    const y = this.y.subarray(0, N * NET_WIDTH);
    const big = this.big.subarray(0, N * 4 * NET_WIDTH);

    applyLinear(this.feat, N, 9, NET_WIDTH, W['in0.w'], W['in0.b'], h0);
    siluInPlace(h0);
    applyLinear(h0, N, NET_WIDTH, NET_WIDTH, W['in2.w'], W['in2.b'], H);
    Q.set(H);
    layerNorm96(Q, N, W['norm1.w'], W['norm1.b']);

    // Graph 1-ring mean aggregation
    qMean.fill(0);
    for (let i = 0; i < N; i++) {
      const a = graphStart[i], b = graphStart[i + 1];
      const count = Math.max(1, b - a);
      const tBase = i * NET_WIDTH;
      for (let e = a; e < b; e++) {
        const nbBase = graphNext[e] * NET_WIDTH;
        for (let k = 0; k < NET_WIDTH; k++) qMean[tBase + k] += Q[nbBase + k];
      }
      const invC = 1 / count;
      for (let k = 0; k < NET_WIDTH; k++) qMean[tBase + k] *= invC;
    }

    applyLinear(qMean, N, NET_WIDTH, NET_WIDTH, W['proj.w'], W['proj.b'], h0);
    for (let i = 0; i < N * NET_WIDTH; i++) {
      H[i] += h0[i];
      y[i] = H[i];
    }
    layerNorm96(y, N, W['norm2.w'], W['norm2.b']);
    applyLinear(y, N, NET_WIDTH, 4 * NET_WIDTH, W['mlp0.w'], W['mlp0.b'], big);
    geluInPlace(big);
    applyLinear(big, N, 4 * NET_WIDTH, NET_WIDTH, W['mlp2.w'], W['mlp2.b'], h0);
    for (let i = 0; i < N * NET_WIDTH; i++) H[i] += h0[i];
    layerNorm96(H, N, W['normo.w'], W['normo.b']);

    // Direction head
    applyLinear(H, N, NET_WIDTH, NET_WIDTH, W['dir0.w'], W['dir0.b'], h0);
    siluInPlace(h0);
    applyLinear(h0, N, NET_WIDTH, 3, W['dir2.w'], W['dir2.b'], out);
    for (let i = 0; i < N * 3; i++) out[i] = Math.tanh(out[i]);

    // Global scale head
    const avg = new Float32Array(NET_WIDTH);
    for (let i = 0; i < N; i++) {
      const base = i * NET_WIDTH;
      for (let k = 0; k < NET_WIDTH; k++) avg[k] += H[base + k];
    }
    const invN = 1 / N;
    for (let k = 0; k < NET_WIDTH; k++) avg[k] *= invN;
    const scH = new Float32Array(NET_WIDTH);
    const scC = new Float32Array(3);
    applyLinear(avg, 1, NET_WIDTH, NET_WIDTH, W['sc0.w'], W['sc0.b'], scH);
    siluInPlace(scH);
    applyLinear(scH, 1, NET_WIDTH, 3, W['sc2.w'], W['sc2.b'], scC);

    for (let k = 0; k < 3; k++) {
      logScale[k] = Math.max(logScale[k] + 2 * Math.tanh(scC[k] / 2) - 1, -20);
      sc[k] = Math.exp(logScale[k]);
    }
    for (let i = 0; i < N; i++) {
      out[i * 3] *= sc[0];
      out[i * 3 + 1] *= sc[1];
      out[i * 3 + 2] *= sc[2];
    }
    lastGrad.set(grad.subarray(0, N * 3));
    return out;
  }
}

export function closestPointOnTriangle(px, py, pz, ax, ay, az, bx, by, bz, cx, cy, cz, wOut) {
  const abx = bx - ax, aby = by - ay, abz = bz - az;
  const acx = cx - ax, acy = cy - ay, acz = cz - az;
  const nx = aby * acz - abz * acy, ny = abz * acx - abx * acz, nz = abx * acy - aby * acx;
  const A = nx * nx + ny * ny + nz * nz;
  if (A > 1e-16) {
    const pax = px - ax, pay = py - ay, paz = pz - az;
    const vx = pay * acz - paz * acy, vy = paz * acx - pax * acz, vz = pax * acy - pay * acx;
    const ux = aby * paz - abz * pay, uy = abz * pax - abx * paz, uz = abx * pay - aby * pax;
    const v = (vx * nx + vy * ny + vz * nz) / A;
    const u = (ux * nx + uy * ny + uz * nz) / A;
    const t = 1 - v - u;
    if (v >= 0 && u >= 0 && t >= 0) {
      wOut[0] = t; wOut[1] = v; wOut[2] = u;
      return [ax + abx * v + acx * u, ay + aby * v + acy * u, az + abz * v + acz * u];
    }
  }
  const qx = [ax, bx, cx], qy = [ay, by, cy], qz = [az, bz, cz];
  let bestD2 = (px - ax) ** 2 + (py - ay) ** 2 + (pz - az) ** 2;
  let best = [ax, ay, az];
  wOut[0] = 1; wOut[1] = 0; wOut[2] = 0;
  for (let i = 0; i < 3; i++) {
    const j = (i + 1) % 3;
    const ex = qx[j] - qx[i], ey = qy[j] - qy[i], ez = qz[j] - qz[i];
    const l2 = ex * ex + ey * ey + ez * ez;
    const t = l2 > 0 ? clamp(((px - qx[i]) * ex + (py - qy[i]) * ey + (pz - qz[i]) * ez) / l2, 0, 1) : 0;
    const ox = qx[i] + ex * t, oy = qy[i] + ey * t, oz = qz[i] + ez * t;
    const d2 = (px - ox) ** 2 + (py - oy) ** 2 + (pz - oz) ** 2;
    if (d2 < bestD2) {
      bestD2 = d2;
      best = [ox, oy, oz];
      wOut[0] = wOut[1] = wOut[2] = 0;
      wOut[i] = 1 - t;
      wOut[j] = t;
    }
  }
  return best;
}

/**
 * Weld seam-split render vertices and build complete NeDO cloth topology (`faces`, `edges`, `hinges`,
 * 1-ring `graphStart/graphNext`, 2-ring contact exclusion, rest triangle `dm`, `held` skin anchors,
 * and spatial coarse clusters for Tier 1).
 */
export function buildRealtimeClothModel({
  positions,
  indices,
  skinIndex = null,
  skinWeight = null,
  heldIndices = null,
  bodyRest = null,
  bodyFaces = null,
  material = {},
  proxyCell = 0.048,
} = {}) {
  const renderCount = positions.length / 3;
  const weldMap = new Map();
  const renderToSim = new Int32Array(renderCount);
  const simPos = [];
  const simSkinIdx = [];
  const simSkinWgt = [];

  for (let r = 0; r < renderCount; r++) {
    const x = positions[r * 3], y = positions[r * 3 + 1], z = positions[r * 3 + 2];
    const key = `${Math.round(x * 1e5)},${Math.round(y * 1e5)},${Math.round(z * 1e5)}`;
    let s = weldMap.get(key);
    if (s === undefined) {
      s = simPos.length / 3;
      weldMap.set(key, s);
      simPos.push(x, y, z);
      if (skinIndex && skinWeight) {
        for (let k = 0; k < 4; k++) {
          simSkinIdx.push(skinIndex[r * 4 + k]);
          simSkinWgt.push(skinWeight[r * 4 + k]);
        }
      }
    }
    renderToSim[r] = s;
  }

  const N = simPos.length / 3;
  const rest = Float32Array.from(simPos);
  const triList = [];
  for (let t = 0; t < indices.length; t += 3) {
    const a = renderToSim[indices[t]], b = renderToSim[indices[t + 1]], c = renderToSim[indices[t + 2]];
    if (a !== b && b !== c && a !== c) triList.push(a, b, c);
  }
  const faces = Int32Array.from(triList);
  const nF = faces.length / 3;

  // Build unique edges, internal dihedral hinges [opp0, opp1, sharedA, sharedB], and 1-ring adjacency
  const edgeMap = new Map();
  const adjSets = Array.from({ length: N }, () => new Set());
  for (let f = 0; f < nF; f++) {
    const tri = [faces[f * 3], faces[f * 3 + 1], faces[f * 3 + 2]];
    for (let k = 0; k < 3; k++) {
      const u = tri[k], v = tri[(k + 1) % 3], opp = tri[(k + 2) % 3];
      adjSets[u].add(v);
      adjSets[v].add(u);
      const lo = Math.min(u, v), hi = Math.max(u, v);
      const ek = `${lo}:${hi}`;
      let rec = edgeMap.get(ek);
      if (!rec) {
        rec = { a: lo, b: hi, opps: [] };
        edgeMap.set(ek, rec);
      }
      // Keep orientation consistent with `nedo.c`: cross(v2 - v0, v3 - v0) and cross(v3 - v1, v2 - v1)
      rec.opps.push({ opp, oriented: u === lo });
    }
  }

  const edgeArr = [];
  const edgeRestLen = [];
  const hingeArr = [];
  for (const rec of edgeMap.values()) {
    edgeArr.push(rec.a, rec.b);
    edgeRestLen.push(Math.hypot(
      rest[rec.b * 3] - rest[rec.a * 3],
      rest[rec.b * 3 + 1] - rest[rec.a * 3 + 1],
      rest[rec.b * 3 + 2] - rest[rec.a * 3 + 2],
    ));
    if (rec.opps.length === 2) {
      const [first, second] = rec.opps[0].oriented ? [rec.opps[0], rec.opps[1]] : [rec.opps[1], rec.opps[0]];
      hingeArr.push(first.opp, second.opp, rec.a, rec.b);
    }
  }
  const edges = Int32Array.from(edgeArr);
  const restLen = Float32Array.from(edgeRestLen);
  const hinges = Int32Array.from(hingeArr);
  const nE = edges.length / 2;
  const nH = hinges.length / 4;

  const graphStart = new Int32Array(N + 1);
  const graphNextList = [];
  for (let i = 0; i < N; i++) {
    graphStart[i] = graphNextList.length;
    const sorted = [...adjSets[i]].sort((a, b) => a - b);
    for (const nb of sorted) graphNextList.push(nb);
  }
  graphStart[N] = graphNextList.length;
  const graphNext = Int32Array.from(graphNextList);

  // 2-ring neighbor set for self-contact exclusion
  const twoRing = Array.from({ length: N }, (_, i) => {
    const s = new Set([i]);
    for (let e = graphStart[i]; e < graphStart[i + 1]; e++) {
      const j = graphNext[e];
      s.add(j);
      for (let e2 = graphStart[j]; e2 < graphStart[j + 1]; e2++) s.add(graphNext[e2]);
    }
    return s;
  });

  // Material parameters (defaults match `bake.mjs` 120 g/m^2 satin)
  const mat = {
    density: material.density ?? 0.12,
    tri_ke: material.tri_ke ?? 12,
    tri_ka: material.tri_ka ?? 25,
    edge_ke: material.edge_ke ?? 1.2e-5,
    friction: material.friction ?? 0.28,
    cloth_friction: material.cloth_friction ?? 0.30,
    body_contact_radius: material.body_contact_radius ?? 0.005,
    body_contact_stiffness: material.body_contact_stiffness ?? 2000,
    cloth_contact_radius: material.cloth_contact_radius ?? 0.002,
    cloth_contact_stiffness: material.cloth_contact_stiffness ?? 1000,
    hold_stiffness: material.hold_stiffness ?? 1000,
  };

  const dm = new Float32Array(nF * 4);
  const area = new Float32Array(nF);
  const mass = new Float32Array(N);
  for (let f = 0; f < nF; f++) {
    const i0 = faces[f * 3] * 3, i1 = faces[f * 3 + 1] * 3, i2 = faces[f * 3 + 2] * 3;
    const bx = rest[i1] - rest[i0], by = rest[i1 + 1] - rest[i0 + 1], bz = rest[i1 + 2] - rest[i0 + 2];
    const cx = rest[i2] - rest[i0], cy = rest[i2 + 1] - rest[i0 + 1], cz = rest[i2 + 2] - rest[i0 + 2];
    const nx = by * cz - bz * cy, ny = bz * cx - bx * cz, nz = bx * cy - by * cx;
    const l = Math.max(1e-8, Math.hypot(nx, ny, nz));
    const bl = Math.max(1e-8, Math.hypot(bx, by, bz));
    area[f] = 0.5 * l;
    const cxProj = (cx * bx + cy * by + cz * bz) / bl;
    const cyProj = Math.max(1e-8, l / bl);
    dm[f * 4 + 0] = 1 / bl;
    dm[f * 4 + 1] = -cxProj / (bl * cyProj);
    dm[f * 4 + 2] = 0;
    dm[f * 4 + 3] = 1 / cyProj;
    const m3 = (mat.density * area[f]) / 3;
    mass[faces[f * 3]] += m3;
    mass[faces[f * 3 + 1]] += m3;
    mass[faces[f * 3 + 2]] += m3;
  }
  for (let i = 0; i < N; i++) mass[i] = Math.max(mass[i], 1e-6);

  const hingeWeight = new Float32Array(nH);
  for (let h = 0; h < nH; h++) {
    const a = hinges[h * 4 + 2] * 3, b = hinges[h * 4 + 3] * 3;
    hingeWeight[h] = mat.edge_ke * Math.hypot(rest[b] - rest[a], rest[b + 1] - rest[a + 1], rest[b + 2] - rest[a + 2]);
  }

  // Determine held vertices (explicit `heldIndices`, or top 7% waistband/shoulder band of the garment)
  let held;
  if (heldIndices && heldIndices.length) {
    const hSet = new Set();
    for (const idx of heldIndices) hSet.add(idx < N ? idx : renderToSim[idx]);
    held = Int32Array.from(hSet);
  } else {
    let minY = Infinity, maxY = -Infinity;
    for (let i = 0; i < N; i++) {
      minY = Math.min(minY, rest[i * 3 + 1]);
      maxY = Math.max(maxY, rest[i * 3 + 1]);
    }
    const bandY = maxY - 0.08 * Math.max(0.05, maxY - minY);
    const autoHeld = [];
    for (let i = 0; i < N; i++) if (rest[i * 3 + 1] >= bandY) autoHeld.push(i);
    held = Int32Array.from(autoHeld);
  }
  const isFixed = new Uint8Array(N);
  for (const h of held) isFixed[h] = 1;

  // Bind held vertices + nearest body skin vertex index for fast body contact
  const nearSkinVert = new Int32Array(N).fill(-1);
  if (bodyRest && bodyRest.length >= 3) {
    const S = bodyRest.length / 3;
    // Spatial hash on bodyRest for O(N) nearest-skin lookup
    const cell = 0.04, buckets = new Map();
    const bKey = (x, y, z) => `${Math.floor(x / cell)},${Math.floor(y / cell)},${Math.floor(z / cell)}`;
    for (let s = 0; s < S; s++) {
      const k = bKey(bodyRest[s * 3], bodyRest[s * 3 + 1], bodyRest[s * 3 + 2]);
      let arr = buckets.get(k);
      if (!arr) { arr = []; buckets.set(k, arr); }
      arr.push(s);
    }
    for (let i = 0; i < N; i++) {
      const px = rest[i * 3], py = rest[i * 3 + 1], pz = rest[i * 3 + 2];
      const cx = Math.floor(px / cell), cy = Math.floor(py / cell), cz = Math.floor(pz / cell);
      let bestS = -1, bestD2 = Infinity;
      for (let r = 1; r <= 3 && bestS < 0; r++) {
        for (let dx = -r; dx <= r; dx++) {
          for (let dy = -r; dy <= r; dy++) {
            for (let dz = -r; dz <= r; dz++) {
              const arr = buckets.get(`${cx + dx},${cy + dy},${cz + dz}`);
              if (!arr) continue;
              for (const s of arr) {
                const d2 = (bodyRest[s * 3] - px) ** 2 + (bodyRest[s * 3 + 1] - py) ** 2 + (bodyRest[s * 3 + 2] - pz) ** 2;
                if (d2 < bestD2) { bestD2 = d2; bestS = s; }
              }
            }
          }
        }
      }
      nearSkinVert[i] = bestS;
    }
  }

  // Coarse spatial proxy clusters for ultra-fast Tier 1 cloth delta dynamics + wrinkle upsampling
  const clusterMap = new Map();
  const vertCluster = new Int32Array(N);
  const clusterRest = [];
  const clusterFixed = [];
  const clusterMass = [];
  for (let i = 0; i < N; i++) {
    const x = rest[i * 3], y = rest[i * 3 + 1], z = rest[i * 3 + 2];
    const ck = `${Math.floor(x / proxyCell)},${Math.floor(y / proxyCell)},${Math.floor(z / proxyCell)}`;
    let cid = clusterMap.get(ck);
    if (cid === undefined) {
      cid = clusterRest.length / 3;
      clusterMap.set(ck, cid);
      clusterRest.push(0, 0, 0);
      clusterFixed.push(0);
      clusterMass.push(0);
    }
    vertCluster[i] = cid;
    clusterRest[cid * 3] += x * mass[i];
    clusterRest[cid * 3 + 1] += y * mass[i];
    clusterRest[cid * 3 + 2] += z * mass[i];
    clusterMass[cid] += mass[i];
    if (isFixed[i]) clusterFixed[cid] = 1;
  }
  const nC = clusterMass.length;
  for (let c = 0; c < nC; c++) {
    const invM = 1 / Math.max(1e-8, clusterMass[c]);
    clusterRest[c * 3] *= invM;
    clusterRest[c * 3 + 1] *= invM;
    clusterRest[c * 3 + 2] *= invM;
  }
  const clusterEdgeSet = new Set();
  const clusterEdgesList = [];
  const clusterRestLenList = [];
  for (let e = 0; e < nE; e++) {
    const ca = vertCluster[edges[e * 2]], cb = vertCluster[edges[e * 2 + 1]];
    if (ca === cb) continue;
    const lo = Math.min(ca, cb), hi = Math.max(ca, cb);
    const ek = `${lo}:${hi}`;
    if (clusterEdgeSet.has(ek)) continue;
    clusterEdgeSet.add(ek);
    clusterEdgesList.push(lo, hi);
    clusterRestLenList.push(Math.hypot(
      clusterRest[hi * 3] - clusterRest[lo * 3],
      clusterRest[hi * 3 + 1] - clusterRest[lo * 3 + 1],
      clusterRest[hi * 3 + 2] - clusterRest[lo * 3 + 2],
    ));
  }

  return {
    renderCount,
    simCount: N,
    faceCount: nF,
    edgeCount: nE,
    hingeCount: nH,
    renderToSim,
    rest,
    simSkinIndex: simSkinIdx.length ? Uint16Array.from(simSkinIdx) : null,
    simSkinWeight: simSkinWgt.length ? Float32Array.from(simSkinWgt) : null,
    faces,
    edges,
    restLen,
    hinges,
    hingeWeight,
    graphStart,
    graphNext,
    twoRing,
    dm,
    area,
    mass,
    held,
    isFixed,
    nearSkinVert,
    bodyFaces,
    material: mat,
    proxy: {
      count: nC,
      vertCluster,
      rest: Float32Array.from(clusterRest),
      mass: Float32Array.from(clusterMass),
      fixed: Uint8Array.from(clusterFixed),
      edges: Int32Array.from(clusterEdgesList),
      restLen: Float32Array.from(clusterRestLenList),
    },
  };
}

export class RealtimeClothSolver {
  constructor(model, { network = new NedoClothNetwork() } = {}) {
    this.model = model;
    this.network = network;
    const { simCount: N, renderCount: R, proxy } = model;

    this.baseSim = Float32Array.from(model.rest);
    this.prevBaseSim = Float32Array.from(model.rest);
    this.x = Float32Array.from(model.rest);
    this.x1 = Float32Array.from(model.rest);
    this.v = new Float32Array(N * 3);
    this.pv = new Float32Array(N * 3);
    this.dx = new Float32Array(N * 3);
    this.dv = new Float32Array(N * 3);
    this.inert = Float32Array.from(model.rest);
    this.pin = Float32Array.from(model.rest);

    this.grad = new Float32Array(N * 3);
    this.lastGrad = new Float32Array(N * 3);
    this.lastUpdate = new Float32Array(N * 3);
    this.updateBuf = new Float32Array(N * 3);
    this.logScale = Float32Array.of(Math.log(1e-4), Math.log(1e-4), Math.log(1e-4));

    // Tier 1 proxy delta state
    this.proxyDx = new Float32Array(proxy.count * 3);
    this.proxyDv = new Float32Array(proxy.count * 3);

    this.renderOut = new Float32Array(R * 3);
    this.hasPrev = false;

    this.metrics = {
      maxStretch: 1,
      maxPenetrationM: 0,
      forceResidual: 0,
      isPinched: false,
      selfPairs: 0,
      truncatedMoves: 0,
    };
  }

  carryBase(M, baseOverride = null, out = this.baseSim) {
    const { simCount: N, renderCount: R, renderToSim, rest, simSkinIndex, simSkinWeight } = this.model;
    if (baseOverride) {
      if (baseOverride.length === N * 3) {
        out.set(baseOverride);
      } else if (baseOverride.length === R * 3) {
        for (let r = 0; r < R; r++) {
          const s = renderToSim[r] * 3;
          out[s] = baseOverride[r * 3];
          out[s + 1] = baseOverride[r * 3 + 1];
          out[s + 2] = baseOverride[r * 3 + 2];
        }
      }
      return out;
    }
    if (!simSkinIndex || !M) {
      out.set(rest);
      return out;
    }
    for (let i = 0; i < N; i++) {
      const rx = rest[i * 3], ry = rest[i * 3 + 1], rz = rest[i * 3 + 2];
      let sx = 0, sy = 0, sz = 0;
      for (let k = i * 4; k < i * 4 + 4; k++) {
        const w = simSkinWeight[k];
        if (w <= 0) continue;
        const b = simSkinIndex[k] * 12;
        sx += w * (M[b] * rx + M[b + 1] * ry + M[b + 2] * rz + M[b + 3]);
        sy += w * (M[b + 4] * rx + M[b + 5] * ry + M[b + 6] * rz + M[b + 7]);
        sz += w * (M[b + 8] * rx + M[b + 9] * ry + M[b + 10] * rz + M[b + 11]);
      }
      out[i * 3] = sx;
      out[i * 3 + 1] = sy;
      out[i * 3 + 2] = sz;
    }
    return out;
  }

  /**
   * Exact NeDO cloth incremental potential energy at `y` (`inertia + gravity + 2D membrane stretch
   * + dihedral hinge bend + world/body contact + held anchor springs`), matching `gradient()` to < 1e-5.
   */
  energy(y, dt, { colliders = null, bodySkin = null, bodyNormals = null, sprung = true, gravity = 9.81 } = {}) {
    const {
      simCount: N, faceCount: nF, hingeCount: nH, faces, dm, area,
      hinges, hingeWeight, mass, held, isFixed, nearSkinVert, material,
    } = this.model;
    const mu = material.tri_ke, bulk = material.tri_ka + mu;
    const br = material.body_contact_radius, bk = material.body_contact_stiffness;
    const hk = material.hold_stiffness;
    const invDt2 = 1 / (dt * dt);
    let total = 0;

    for (let i = 0; i < N; i++) {
      const o = i * 3;
      const dx = y[o] - this.inert[o], dy = y[o + 1] - this.inert[o + 1], dz = y[o + 2] - this.inert[o + 2];
      total += 0.5 * mass[i] * invDt2 * (dx * dx + dy * dy + dz * dz) + mass[i] * gravity * y[o + 1];
    }

    for (let f = 0; f < nF; f++) {
      const q0 = faces[f * 3] * 3, q1 = faces[f * 3 + 1] * 3, q2 = faces[f * 3 + 2] * 3;
      const ax = y[q1] - y[q0], ay = y[q1 + 1] - y[q0 + 1], az = y[q1 + 2] - y[q0 + 2];
      const bx = y[q2] - y[q0], by = y[q2 + 1] - y[q0 + 1], bz = y[q2 + 2] - y[q0 + 2];
      const d0 = dm[f * 4], d1 = dm[f * 4 + 1], d3 = dm[f * 4 + 3];
      const f0x = ax * d0, f0y = ay * d0, f0z = az * d0;
      const f1x = ax * d1 + bx * d3, f1y = ay * d1 + by * d3, f1z = az * d1 + bz * d3;
      const cx = f0y * f1z - f0z * f1y, cy = f0z * f1x - f0x * f1z, cz = f0x * f1y - f0y * f1x;
      const J = Math.sqrt(Math.max(cx * cx + cy * cy + cz * cz, 1e-20));
      const frob2 = f0x * f0x + f0y * f0y + f0z * f0z + f1x * f1x + f1y * f1y + f1z * f1z;
      total += area[f] * (0.5 * mu * (frob2 - 2) + 0.5 * bulk * (J - 1) * (J - 1) - mu * (J - 1));
    }

    for (let h = 0; h < nH; h++) {
      const q0 = hinges[h * 4] * 3, q1 = hinges[h * 4 + 1] * 3, q2 = hinges[h * 4 + 2] * 3, q3 = hinges[h * 4 + 3] * 3;
      const ax = y[q2] - y[q0], ay = y[q2 + 1] - y[q0 + 1], az = y[q2 + 2] - y[q0 + 2];
      const bx = y[q3] - y[q0], by = y[q3 + 1] - y[q0 + 1], bz = y[q3 + 2] - y[q0 + 2];
      const cx = y[q3] - y[q1], cy = y[q3 + 1] - y[q1 + 1], cz = y[q3 + 2] - y[q1 + 2];
      const ex = y[q2] - y[q1], ey = y[q2 + 1] - y[q1 + 1], ez = y[q2 + 2] - y[q1 + 2];
      let n1x = ay * bz - az * by, n1y = az * bx - ax * bz, n1z = ax * by - ay * bx;
      let n2x = cy * ez - cz * ey, n2y = cz * ex - cx * ez, n2z = cx * ey - cy * ex;
      let tx = y[q3] - y[q2], ty = y[q3 + 1] - y[q2 + 1], tz = y[q3 + 2] - y[q2 + 2];
      const al = Math.hypot(n1x, n1y, n1z), bl = Math.hypot(n2x, n2y, n2z), el = Math.hypot(tx, ty, tz);
      if (al < 1e-6 || bl < 1e-6 || el < 1e-6) continue;
      n1x /= al; n1y /= al; n1z /= al;
      n2x /= bl; n2y /= bl; n2z /= bl;
      tx /= el; ty /= el; tz /= el;
      const crx = n1y * n2z - n1z * n2y, cry = n1z * n2x - n1x * n2z, crz = n1x * n2y - n1y * n2x;
      const co = n1x * n2x + n1y * n2y + n1z * n2z;
      const si = tx * crx + ty * cry + tz * crz;
      const angle = Math.atan2(si, co);
      total += 0.5 * hingeWeight[h] * angle * angle;
    }

    if (bodySkin && bodyNormals) {
      for (let i = 0; i < N; i++) {
        if (isFixed[i]) continue;
        const s = nearSkinVert[i];
        if (s < 0) continue;
        const o = i * 3, so = s * 3;
        const nx = bodyNormals[so], ny = bodyNormals[so + 1], nz = bodyNormals[so + 2];
        const gap = (y[o] - bodySkin[so]) * nx + (y[o + 1] - bodySkin[so + 1]) * ny + (y[o + 2] - bodySkin[so + 2]) * nz;
        const pen = br - gap;
        if (pen > 0) total += (bk / (3 * br)) * pen * pen * pen;
      }
    }

    if (colliders && colliders.count > 0) {
      const qTmp = { gap: 1, nx: 0, ny: 1, nz: 0 };
      for (let i = 0; i < N; i++) {
        if (isFixed[i]) continue;
        const o = i * 3;
        for (let c = 0; c < colliders.count; c++) {
          queryColliderSlot(colliders.data, c * COLLIDER_STRIDE, y[o], y[o + 1], y[o + 2], qTmp);
          const pen = br - qTmp.gap;
          if (pen > 0) total += (bk / (3 * br)) * pen * pen * pen;
        }
      }
    }

    if (sprung) {
      for (let k = 0; k < held.length; k++) {
        const o = held[k] * 3;
        const dx = y[o] - this.pin[o], dy = y[o + 1] - this.pin[o + 1], dz = y[o + 2] - this.pin[o + 2];
        total += 0.5 * hk * (dx * dx + dy * dy + dz * dz);
      }
    }
    return total;
  }

  /**
   * Exact analytical gradient of NeDO cloth incremental potential (`nedo.c:195-214`), plus optional
   * smoothed Coulomb slip friction (`includeFriction = true` during time stepping, `false` when checking
   * conservative energy derivative).
   */
  gradient(y, dt, {
    colliders = null,
    bodySkin = null,
    bodyNormals = null,
    sprung = true,
    includeFriction = true,
    selfPairs = null,
    gravity = 9.81,
  } = {}, out = this.grad) {
    const {
      simCount: N, faceCount: nF, hingeCount: nH, faces, dm, area,
      hinges, hingeWeight, mass, held, isFixed, nearSkinVert, material,
    } = this.model;
    const mu = material.tri_ke, bulk = material.tri_ka + mu;
    const br = material.body_contact_radius, bk = material.body_contact_stiffness, fr = material.friction;
    const cr = material.cloth_contact_radius, ck = material.cloth_contact_stiffness, cfr = material.cloth_friction;
    const hk = material.hold_stiffness;
    const invDt2 = 1 / (dt * dt);
    const eps = 0.01 * dt;

    for (let i = 0; i < N; i++) {
      const o = i * 3, mK = mass[i] * invDt2;
      out[o] = (y[o] - this.inert[o]) * mK;
      out[o + 1] = (y[o + 1] - this.inert[o + 1]) * mK + gravity * mass[i];
      out[o + 2] = (y[o + 2] - this.inert[o + 2]) * mK;
    }

    // 2D triangle stretching (`nedo.c:196-197`)
    for (let f = 0; f < nF; f++) {
      const q0 = faces[f * 3] * 3, q1 = faces[f * 3 + 1] * 3, q2 = faces[f * 3 + 2] * 3;
      const ax = y[q1] - y[q0], ay = y[q1 + 1] - y[q0 + 1], az = y[q1 + 2] - y[q0 + 2];
      const bx = y[q2] - y[q0], by = y[q2 + 1] - y[q0 + 1], bz = y[q2 + 2] - y[q0 + 2];
      const d0 = dm[f * 4], d1 = dm[f * 4 + 1], d3 = dm[f * 4 + 3];
      const f0x = ax * d0, f0y = ay * d0, f0z = az * d0;
      const f1x = ax * d1 + bx * d3, f1y = ay * d1 + by * d3, f1z = az * d1 + bz * d3;
      const cx = f0y * f1z - f0z * f1y, cy = f0z * f1x - f0x * f1z, cz = f0x * f1y - f0y * f1x;
      const det = cx * cx + cy * cy + cz * cz;
      const J = Math.sqrt(Math.max(det, 1e-20));
      const k2 = det < 1e-20 ? (bulk * (1e-10 - 1) - mu) / 1e-10 : (bulk * (J - 1) - mu) / J;
      const af = area[f];

      const f1cX = f1y * cz - f1z * cy, f1cY = f1z * cx - f1x * cz, f1cZ = f1x * cy - f1y * cx;
      const cf0X = cy * f0z - cz * f0y, cf0Y = cz * f0x - cx * f0z, cf0Z = cx * f0y - cy * f0x;

      const p0x = af * (mu * f0x + k2 * f1cX), p0y = af * (mu * f0y + k2 * f1cY), p0z = af * (mu * f0z + k2 * f1cZ);
      const p1x = af * (mu * f1x + k2 * cf0X), p1y = af * (mu * f1y + k2 * cf0Y), p1z = af * (mu * f1z + k2 * cf0Z);

      const g1x = p0x * d0 + p1x * d1, g1y = p0y * d0 + p1y * d1, g1z = p0z * d0 + p1z * d1;
      const g2x = p1x * d3, g2y = p1y * d3, g2z = p1z * d3;

      out[q0] -= g1x + g2x; out[q0 + 1] -= g1y + g2y; out[q0 + 2] -= g1z + g2z;
      out[q1] += g1x; out[q1 + 1] += g1y; out[q1 + 2] += g1z;
      out[q2] += g2x; out[q2 + 1] += g2y; out[q2 + 2] += g2z;
    }

    // Dihedral hinge bending (`nedo.c:198-202`)
    for (let h = 0; h < nH; h++) {
      const q0 = hinges[h * 4] * 3, q1 = hinges[h * 4 + 1] * 3, q2 = hinges[h * 4 + 2] * 3, q3 = hinges[h * 4 + 3] * 3;
      const ax = y[q2] - y[q0], ay = y[q2 + 1] - y[q0 + 1], az = y[q2 + 2] - y[q0 + 2];
      const bx = y[q3] - y[q0], by = y[q3 + 1] - y[q0 + 1], bz = y[q3 + 2] - y[q0 + 2];
      const cx = y[q3] - y[q1], cy = y[q3 + 1] - y[q1 + 1], cz = y[q3 + 2] - y[q1 + 2];
      const ex = y[q2] - y[q1], ey = y[q2 + 1] - y[q1 + 1], ez = y[q2 + 2] - y[q1 + 2];
      let n1x = ay * bz - az * by, n1y = az * bx - ax * bz, n1z = ax * by - ay * bx;
      let n2x = cy * ez - cz * ey, n2y = cz * ex - cx * ez, n2z = cx * ey - cy * ex;
      let tx = y[q3] - y[q2], ty = y[q3 + 1] - y[q2 + 1], tz = y[q3 + 2] - y[q2 + 2];
      const al = Math.hypot(n1x, n1y, n1z), bl = Math.hypot(n2x, n2y, n2z), el = Math.hypot(tx, ty, tz);
      if (al < 1e-6 || bl < 1e-6 || el < 1e-6) continue;
      n1x /= al; n1y /= al; n1z /= al;
      n2x /= bl; n2y /= bl; n2z /= bl;
      tx /= el; ty /= el; tz /= el;

      const crx = n1y * n2z - n1z * n2y, cry = n1z * n2x - n1x * n2z, crz = n1x * n2y - n1y * n2x;
      const co = n1x * n2x + n1y * n2y + n1z * n2z;
      const si = tx * crx + ty * cry + tz * crz;
      const an = Math.atan2(si, co);
      const sc = (hingeWeight[h] * an) / Math.max(1e-12, co * co + si * si);
      const dc = -si * sc, ds = co * sc;

      const n2tX = n2y * tz - n2z * ty, n2tY = n2z * tx - n2x * tz, n2tZ = n2x * ty - n2y * tx;
      const tn1X = ty * n1z - tz * n1y, tn1Y = tz * n1x - tx * n1z, tn1Z = tx * n1y - ty * n1x;

      let g1x = n2x * dc + n2tX * ds, g1y = n2y * dc + n2tY * ds, g1z = n2z * dc + n2tZ * ds;
      let g2x = n1x * dc + tn1X * ds, g2y = n1y * dc + tn1Y * ds, g2z = n1z * dc + tn1Z * ds;
      let gtx = crx * ds, gty = cry * ds, gtz = crz * ds;

      const d1n = n1x * g1x + n1y * g1y + n1z * g1z;
      g1x = (g1x - d1n * n1x) / al; g1y = (g1y - d1n * n1y) / al; g1z = (g1z - d1n * n1z) / al;
      const d2n = n2x * g2x + n2y * g2y + n2z * g2z;
      g2x = (g2x - d2n * n2x) / bl; g2y = (g2y - d2n * n2y) / bl; g2z = (g2z - d2n * n2z) / bl;
      const dtn = tx * gtx + ty * gty + tz * gtz;
      gtx = (gtx - dtn * tx) / el; gty = (gty - dtn * ty) / el; gtz = (gtz - dtn * tz) / el;

      const gax = by * g1z - bz * g1y, gay = bz * g1x - bx * g1z, gaz = bx * g1y - by * g1x;
      const gbx = g1y * az - g1z * ay, gby = g1z * ax - g1x * az, gbz = g1x * ay - g1y * ax;
      const gcx = ey * g2z - ez * g2y, gcy = ez * g2x - ex * g2z, gcz = ex * g2y - ey * g2x;
      const gdx = g2y * cz - g2z * cy, gdy = g2z * cx - g2x * cz, gdz = g2x * cy - g2y * cx;

      out[q0] -= gax + gbx; out[q0 + 1] -= gay + gby; out[q0 + 2] -= gaz + gbz;
      out[q1] -= gcx + gdx; out[q1 + 1] -= gcy + gdy; out[q1 + 2] -= gcz + gdz;
      out[q2] += gax + gdx - gtx; out[q2 + 1] += gay + gdy - gty; out[q2 + 2] += gaz + gdz - gtz;
      out[q3] += gbx + gcx + gtx; out[q3 + 1] += gby + gcy + gty; out[q3 + 2] += gbz + gcz + gtz;
    }

    const addSlip = (o, relX, relY, relZ, nx, ny, nz, muLoad) => {
      const rn = relX * nx + relY * ny + relZ * nz;
      const tx = relX - rn * nx, ty = relY - rn * ny, tz = relZ - rn * nz;
      const d = Math.hypot(tx, ty, tz);
      if (d <= 1e-12) return;
      const q = d / eps;
      const f = d < eps ? muLoad * q * (2 - q) : muLoad;
      const s = f / d;
      out[o] += tx * s;
      out[o + 1] += ty * s;
      out[o + 2] += tz * s;
    };

    // Body skin contact
    if (bodySkin && bodyNormals) {
      for (let i = 0; i < N; i++) {
        if (isFixed[i]) continue;
        const s = nearSkinVert[i];
        if (s < 0) continue;
        const o = i * 3, so = s * 3;
        const nx = bodyNormals[so], ny = bodyNormals[so + 1], nz = bodyNormals[so + 2];
        const gap = (y[o] - bodySkin[so]) * nx + (y[o + 1] - bodySkin[so + 1]) * ny + (y[o + 2] - bodySkin[so + 2]) * nz;
        const pen = br - gap;
        if (pen > 0) {
          const load = bk * (pen / br) * pen;
          out[o] -= load * nx; out[o + 1] -= load * ny; out[o + 2] -= load * nz;
          if (includeFriction) {
            addSlip(o, y[o] - this.x[o], y[o + 1] - this.x[o + 1], y[o + 2] - this.x[o + 2], nx, ny, nz, fr * load);
          }
        }
      }
    }

    // World primitive colliders (apples, doors, walls, vehicles, characters)
    if (colliders && colliders.count > 0) {
      const qTmp = { gap: 1, nx: 0, ny: 1, nz: 0, vx: 0, vy: 0, vz: 0, friction: fr };
      for (let i = 0; i < N; i++) {
        if (isFixed[i]) continue;
        const o = i * 3;
        for (let c = 0; c < colliders.count; c++) {
          queryColliderSlot(colliders.data, c * COLLIDER_STRIDE, y[o], y[o + 1], y[o + 2], qTmp);
          const pen = br - qTmp.gap;
          if (pen > 0) {
            const load = bk * (pen / br) * pen;
            out[o] -= load * qTmp.nx; out[o + 1] -= load * qTmp.ny; out[o + 2] -= load * qTmp.nz;
            if (includeFriction) {
              const relX = (y[o] - this.x[o]) - qTmp.vx * dt;
              const relY = (y[o + 1] - this.x[o + 1]) - qTmp.vy * dt;
              const relZ = (y[o + 2] - this.x[o + 2]) - qTmp.vz * dt;
              addSlip(o, relX, relY, relZ, qTmp.nx, qTmp.ny, qTmp.nz, qTmp.friction * load);
            }
          }
        }
      }
    }

    // Self-contact vertex-triangle pairs
    if (selfPairs && selfPairs.length) {
      const wTri = [0, 0, 0];
      for (let p = 0; p < selfPairs.length; p++) {
        const pair = selfPairs[p];
        const a = pair.a * 3, b = pair.b * 3, c = pair.c * 3, d = pair.d * 3;
        const cp = closestPointOnTriangle(
          y[a], y[a + 1], y[a + 2],
          y[b], y[b + 1], y[b + 2],
          y[c], y[c + 1], y[c + 2],
          y[d], y[d + 1], y[d + 2],
          wTri,
        );
        const ox = y[a] - cp[0], oy = y[a + 1] - cp[1], oz = y[a + 2] - cp[2];
        const dist = Math.hypot(ox, oy, oz);
        if (dist >= cr || dist <= 1e-9) continue;
        const nx = ox / dist, ny = oy / dist, nz = oz / dist;
        const pen = cr - dist;
        const load = ck * (pen / cr) * pen;
        const w = [1, -wTri[0], -wTri[1], -wTri[2]];
        const ids = [a, b, c, d];
        for (let j = 0; j < 4; j++) {
          out[ids[j]] -= w[j] * load * nx;
          out[ids[j] + 1] -= w[j] * load * ny;
          out[ids[j] + 2] -= w[j] * load * nz;
        }
        if (includeFriction && cfr > 0) {
          let rx = 0, ry = 0, rz = 0;
          for (let j = 0; j < 4; j++) {
            rx += w[j] * (y[ids[j]] - this.x[ids[j]]);
            ry += w[j] * (y[ids[j] + 1] - this.x[ids[j] + 1]);
            rz += w[j] * (y[ids[j] + 2] - this.x[ids[j] + 2]);
          }
          addSlip(a, rx, ry, rz, nx, ny, nz, cfr * load);
        }
      }
    }

    if (sprung) {
      for (let k = 0; k < held.length; k++) {
        const o = held[k] * 3;
        out[o] += hk * (y[o] - this.pin[o]);
        out[o + 1] += hk * (y[o + 1] - this.pin[o + 1]);
        out[o + 2] += hk * (y[o + 2] - this.pin[o + 2]);
      }
    }
    return out;
  }

  /** Spatial-hash broadphase for vertex-triangle self-contact & Divide-and-Truncate separating planes (`nedo.c:163-189`). */
  detectSelfPairs(y, queryRadius = 0.008) {
    const { simCount: N, faceCount: nF, faces, twoRing } = this.model;
    if (nF === 0) return [];
    const cell = 0.022;
    const invCell = 1 / cell;
    const grid = new Map();
    for (let f = 0; f < nF; f++) {
      const i0 = faces[f * 3] * 3, i1 = faces[f * 3 + 1] * 3, i2 = faces[f * 3 + 2] * 3;
      const mx = (y[i0] + y[i1] + y[i2]) / 3;
      const my = (y[i0 + 1] + y[i1 + 1] + y[i1 + 1] - y[i1 + 1] + y[i2 + 1]) / 3;
      const mz = (y[i0 + 2] + y[i1 + 2] + y[i2 + 2]) / 3;
      const k = `${Math.floor(mx * invCell)},${Math.floor(my * invCell)},${Math.floor(mz * invCell)}`;
      let bucket = grid.get(k);
      if (!bucket) { bucket = []; grid.set(k, bucket); }
      bucket.push(f);
    }

    const pairs = [];
    const w = [0, 0, 0];
    const rq2 = queryRadius * queryRadius;
    for (let i = 0; i < N; i++) {
      const px = y[i * 3], py = y[i * 3 + 1], pz = y[i * 3 + 2];
      const cx = Math.floor(px * invCell), cy = Math.floor(py * invCell), cz = Math.floor(pz * invCell);
      const ring = twoRing[i];
      for (let dx = -1; dx <= 1; dx++) {
        for (let dy = -1; dy <= 1; dy++) {
          for (let dz = -1; dz <= 1; dz++) {
            const bucket = grid.get(`${cx + dx},${cy + dy},${cz + dz}`);
            if (!bucket) continue;
            for (let q = 0; q < bucket.length; q++) {
              const f = bucket[q];
              const b = faces[f * 3], c = faces[f * 3 + 1], d = faces[f * 3 + 2];
              if (ring.has(b) || ring.has(c) || ring.has(d)) continue;
              const cp = closestPointOnTriangle(
                px, py, pz,
                y[b * 3], y[b * 3 + 1], y[b * 3 + 2],
                y[c * 3], y[c * 3 + 1], y[c * 3 + 2],
                y[d * 3], y[d * 3 + 1], y[d * 3 + 2],
                w,
              );
              const d2 = (px - cp[0]) ** 2 + (py - cp[1]) ** 2 + (pz - cp[2]) ** 2;
              if (d2 < rq2) pairs.push({ a: i, b, c, d });
            }
          }
        }
      }
    }
    return pairs;
  }

  /** Divide-and-Truncate separating-plane guard (`nedo.c:130-189`) preventing vertex-triangle self-crossings. */
  advanceWithGuard(y, delta, pairs) {
    const N = this.model.simCount;
    const part = new Float32Array(N).fill(1);
    const APART = 5e-6, KEEP = 0.85, REACH = 0.00425;
    const w = [0, 0, 0];
    let truncated = 0;

    for (let p = 0; p < pairs.length; p++) {
      const { a, b, c, d } = pairs[p];
      const ids = [a, b, c, d];
      const cp = closestPointOnTriangle(
        y[a * 3], y[a * 3 + 1], y[a * 3 + 2],
        y[b * 3], y[b * 3 + 1], y[b * 3 + 2],
        y[c * 3], y[c * 3 + 1], y[c * 3 + 2],
        y[d * 3], y[d * 3 + 1], y[d * 3 + 2],
        w,
      );
      const ox = y[a * 3] - cp[0], oy = y[a * 3 + 1] - cp[1], oz = y[a * 3 + 2] - cp[2];
      const gap = Math.hypot(ox, oy, oz);
      if (gap <= APART) continue;
      const nx = ox / gap, ny = oy / gap, nz = oz / gap;
      const midX = cp[0] + 0.5 * ox, midY = cp[1] + 0.5 * oy, midZ = cp[2] + 0.5 * oz;

      for (let j = 0; j < 4; j++) {
        const id = ids[j], o = id * 3;
        const sgn = j === 0 ? 1 : -1;
        const s0 = sgn * (nx * (y[o] - midX) + ny * (y[o + 1] - midY) + nz * (y[o + 2] - midZ)) - APART;
        const s1 = s0 + sgn * (nx * delta[o] + ny * delta[o + 1] + nz * delta[o + 2]);
        let allow = 1;
        if (s0 < 0) allow = s1 >= s0 ? 1 : 0;
        else if (s1 < 0) allow = clamp((s0 / (s0 - s1)) * KEEP, 0, 1);
        if (allow < part[id]) part[id] = allow;
      }
    }

    for (let i = 0; i < N; i++) {
      const o = i * 3;
      let t = part[i];
      if (t < 1) truncated++;
      let mx = delta[o] * t, my = delta[o + 1] * t, mz = delta[o + 2] * t;
      const l = Math.hypot(mx, my, mz);
      if (l > REACH) {
        const k = REACH / l;
        mx *= k; my *= k; mz *= k;
        truncated++;
      }
      y[o] += mx;
      y[o + 1] += my;
      y[o + 2] += mz;
      this.lastUpdate[o] = mx;
      this.lastUpdate[o + 1] = my;
      this.lastUpdate[o + 2] = mz;
    }
    return truncated;
  }

  /** Step cloth in `tier` (0, 1, or 2) and emit welded-to-render vertex coordinates (`this.renderOut`). */
  step(dt, M, {
    tier = 0,
    baseCloth = null,
    bodySkin = null,
    bodyNormals = null,
    colliders = null,
    wind = [0, 0, 0],
    iterations = 5,
    guard = true,
  } = {}) {
    const {
      simCount: N, renderCount: R, renderToSim, edgeCount: nE, edges, restLen,
      held, isFixed, nearSkinVert, material, proxy,
    } = this.model;

    this.carryBase(M, baseCloth, this.baseSim);
    if (!this.hasPrev) {
      this.prevBaseSim.set(this.baseSim);
      this.x.set(this.baseSim);
      this.hasPrev = true;
    }

    this.metrics.maxStretch = 1;
    this.metrics.maxPenetrationM = 0;
    this.metrics.forceResidual = 0;
    this.metrics.isPinched = false;
    this.metrics.selfPairs = 0;
    this.metrics.truncatedMoves = 0;

    if (tier === 0) {
      const decay = Math.exp(-15 * dt);
      for (let i = 0; i < N * 3; i++) {
        this.dx[i] *= decay;
        this.dv[i] *= decay;
        this.x[i] = this.baseSim[i] + this.dx[i];
      }
      for (let i = 0; i < this.proxyDx.length; i++) {
        this.proxyDx[i] *= decay;
        this.proxyDv[i] *= decay;
      }
      this.prevBaseSim.set(this.baseSim);
      return this._emitRender();
    }

    const invDt = 1 / Math.max(1e-5, dt);

    if (tier === 1) {
      // Tier 1: Fast coarse-cluster reactive delta + direct collider push-out + strain-driven fine wrinkle synthesis
      const nC = proxy.count;
      const damp = Math.exp(-5.5 * dt);
      for (let c = 0; c < nC; c++) {
        if (proxy.fixed[c]) {
          this.proxyDx[c * 3] = this.proxyDx[c * 3 + 1] = this.proxyDx[c * 3 + 2] = 0;
          this.proxyDv[c * 3] = this.proxyDv[c * 3 + 1] = this.proxyDv[c * 3 + 2] = 0;
          continue;
        }
        const o = c * 3;
        this.proxyDv[o] = (this.proxyDv[o] + wind[0] * 0.45 * dt - 42 * this.proxyDx[o] * dt) * damp;
        this.proxyDv[o + 1] = (this.proxyDv[o + 1] + wind[1] * 0.45 * dt - 42 * this.proxyDx[o + 1] * dt) * damp;
        this.proxyDv[o + 2] = (this.proxyDv[o + 2] + wind[2] * 0.45 * dt - 42 * this.proxyDx[o + 2] * dt) * damp;
        this.proxyDx[o] += this.proxyDv[o] * dt;
        this.proxyDx[o + 1] += this.proxyDv[o + 1] * dt;
        this.proxyDx[o + 2] += this.proxyDv[o + 2] * dt;
      }

      // Coarse proxy spring relaxation (2 fast sweeps)
      const cEdges = proxy.edges, cLen = proxy.restLen;
      for (let sweep = 0; sweep < 2; sweep++) {
        for (let e = 0; e < cLen.length; e++) {
          const a = cEdges[e * 2], b = cEdges[e * 2 + 1];
          const ao = a * 3, bo = b * 3;
          const dx = (proxy.rest[bo] + this.proxyDx[bo]) - (proxy.rest[ao] + this.proxyDx[ao]);
          const dy = (proxy.rest[bo + 1] + this.proxyDx[bo + 1]) - (proxy.rest[ao + 1] + this.proxyDx[ao + 1]);
          const dz = (proxy.rest[bo + 2] + this.proxyDx[bo + 2]) - (proxy.rest[ao + 2] + this.proxyDx[ao + 2]);
          const l = Math.hypot(dx, dy, dz) || 1e-8;
          const corr = 0.25 * (l - cLen[e]) / l;
          if (!proxy.fixed[a]) {
            this.proxyDx[ao] += dx * corr; this.proxyDx[ao + 1] += dy * corr; this.proxyDx[ao + 2] += dz * corr;
          }
          if (!proxy.fixed[b]) {
            this.proxyDx[bo] -= dx * corr; this.proxyDx[bo + 1] -= dy * corr; this.proxyDx[bo + 2] -= dz * corr;
          }
        }
      }

      // Upsample proxy delta onto fine cloth + exact world & body collider clearance + fine wrinkle ripple
      const qTmp = { gap: 1, nx: 0, ny: 1, nz: 0, vx: 0, vy: 0, vz: 0 };
      const br = material.body_contact_radius;
      const colCount = colliders ? colliders.count : 0;

      for (let i = 0; i < N; i++) {
        const o = i * 3;
        if (isFixed[i]) {
          this.dx[o] = this.dx[o + 1] = this.dx[o + 2] = 0;
          this.dv[o] = this.dv[o + 1] = this.dv[o + 2] = 0;
          this.x[o] = this.baseSim[o];
          this.x[o + 1] = this.baseSim[o + 1];
          this.x[o + 2] = this.baseSim[o + 2];
          continue;
        }
        const cid = proxy.vertCluster[i] * 3;
        // Blend previous fine delta with coarse cluster delta + subtle inertial drag from base movement
        const baseVx = (this.baseSim[o] - this.prevBaseSim[o]) * invDt;
        const baseVy = (this.baseSim[o + 1] - this.prevBaseSim[o + 1]) * invDt;
        const baseVz = (this.baseSim[o + 2] - this.prevBaseSim[o + 2]) * invDt;

        let px = this.baseSim[o] + 0.55 * this.dx[o] * damp + 0.45 * this.proxyDx[cid] - 0.012 * baseVx * dt;
        let py = this.baseSim[o + 1] + 0.55 * this.dx[o + 1] * damp + 0.45 * this.proxyDx[cid + 1] - 0.012 * baseVy * dt;
        let pz = this.baseSim[o + 2] + 0.55 * this.dx[o + 2] * damp + 0.45 * this.proxyDx[cid + 2] - 0.012 * baseVz * dt;

        let bodyNx = 0, bodyNy = 0, bodyNz = 0, hasBodyNear = false;
        if (bodySkin && bodyNormals && nearSkinVert[i] >= 0) {
          const so = nearSkinVert[i] * 3;
          bodyNx = bodyNormals[so]; bodyNy = bodyNormals[so + 1]; bodyNz = bodyNormals[so + 2];
          const gap = (px - bodySkin[so]) * bodyNx + (py - bodySkin[so + 1]) * bodyNy + (pz - bodySkin[so + 2]) * bodyNz;
          if (gap < 0.018) hasBodyNear = true;
          if (gap < br) {
            const push = br - gap;
            px += bodyNx * push; py += bodyNy * push; pz += bodyNz * push;
          }
        }

        for (let c = 0; c < colCount; c++) {
          queryColliderSlot(colliders.data, c * COLLIDER_STRIDE, px, py, pz, qTmp);
          if (hasBodyNear && qTmp.gap < 0.012 && (bodyNx * qTmp.nx + bodyNy * qTmp.ny + bodyNz * qTmp.nz) < -0.35) {
            this.metrics.isPinched = true;
          }
          if (qTmp.gap < br) {
            const pen = br - qTmp.gap;
            if (pen > this.metrics.maxPenetrationM) this.metrics.maxPenetrationM = pen;
            px += qTmp.nx * pen;
            py += qTmp.ny * pen;
            pz += qTmp.nz * pen;
            // Inject impact into coarse cluster for sustained cloth wave ripple
            this.proxyDv[cid] += qTmp.nx * pen * 14;
            this.proxyDv[cid + 1] += qTmp.ny * pen * 14;
            this.proxyDv[cid + 2] += qTmp.nz * pen * 14;
          }
        }

        // Fine satin wrinkle micro-buckling orthogonal to local compression
        const dispMag = Math.hypot(px - this.baseSim[o], py - this.baseSim[o + 1], pz - this.baseSim[o + 2]);
        if (dispMag > 1e-4 && bodyNormals && nearSkinVert[i] >= 0) {
          const so = nearSkinVert[i] * 3;
          const ripple = Math.min(0.0035, 0.25 * dispMag) * Math.sin(i * 1.618 + py * 65);
          px += bodyNormals[so] * ripple;
          py += bodyNormals[so + 1] * ripple;
          pz += bodyNormals[so + 2] * ripple;
        }

        const prevX = this.x[o], prevY = this.x[o + 1], prevZ = this.x[o + 2];
        this.x[o] = px; this.x[o + 1] = py; this.x[o + 2] = pz;
        this.v[o] = (px - prevX) * invDt;
        this.v[o + 1] = (py - prevY) * invDt;
        this.v[o + 2] = (pz - prevZ) * invDt;
        this.dx[o] = px - this.baseSim[o];
        this.dx[o + 1] = py - this.baseSim[o + 1];
        this.dx[o + 2] = pz - this.baseSim[o + 2];
        this.dv[o] = this.v[o] - baseVx;
        this.dv[o + 1] = this.v[o + 1] - baseVy;
        this.dv[o + 2] = this.v[o + 2] - baseVz;
      }
    } else {
      // Tier 2: Full NeDO Incremental Potential + Width-96 Graph-MLP Optimizer + Divide-and-Truncate Guard
      const G = 9.81;
      for (let i = 0; i < N; i++) {
        const o = i * 3;
        this.inert[o] = this.x[o] + (this.v[o] + wind[0] * 0.15) * dt;
        this.inert[o + 1] = this.x[o + 1] + (this.v[o + 1] + wind[1] * 0.15) * dt;
        this.inert[o + 2] = this.x[o + 2] + (this.v[o + 2] + wind[2] * 0.15) * dt;
        const dy = clamp((this.pv[o + 1] - this.v[o + 1]) * dt, 0, G * dt * dt);
        this.x1[o] = this.inert[o];
        this.x1[o + 1] = this.inert[o + 1] - dy;
        this.x1[o + 2] = this.inert[o + 2];
      }
      for (let k = 0; k < held.length; k++) {
        const o = held[k] * 3;
        this.pin[o] = this.x1[o] = this.baseSim[o];
        this.pin[o + 1] = this.x1[o + 1] = this.baseSim[o + 1];
        this.pin[o + 2] = this.x1[o + 2] = this.baseSim[o + 2];
      }

      const pairs = guard ? this.detectSelfPairs(this.x1) : [];
      this.metrics.selfPairs = pairs.length;

      let weightNorm2 = 0;
      for (let i = 0; i < N; i++) weightNorm2 += (this.model.mass[i] * G) ** 2;
      const weightNorm = Math.sqrt(weightNorm2) || 1;

      for (let it = 0; it < iterations; it++) {
        this.gradient(this.x1, dt, {
          colliders, bodySkin, bodyNormals, sprung: true, includeFriction: true, selfPairs: pairs,
        }, this.grad);

        this.network.forward(
          N, this.grad, this.lastGrad, this.lastUpdate, this.logScale,
          this.model.graphStart, this.model.graphNext, this.updateBuf,
        );

        if (guard && pairs.length > 0) {
          this.metrics.truncatedMoves += this.advanceWithGuard(this.x1, this.updateBuf, pairs);
        } else {
          const REACH = 0.00425;
          for (let i = 0; i < N; i++) {
            const o = i * 3;
            let ux = this.updateBuf[o], uy = this.updateBuf[o + 1], uz = this.updateBuf[o + 2];
            const l = Math.hypot(ux, uy, uz);
            if (l > REACH) {
              const s = REACH / l;
              ux *= s; uy *= s; uz *= s;
              this.metrics.truncatedMoves++;
            }
            this.x1[o] += ux;
            this.x1[o + 1] += uy;
            this.x1[o + 2] += uz;
            this.lastUpdate[o] = ux;
            this.lastUpdate[o + 1] = uy;
            this.lastUpdate[o + 2] = uz;
          }
        }
      }

      // Measure residual & collider penetration after optimization
      let g2 = 0;
      for (let i = 0; i < N * 3; i++) g2 += this.grad[i] * this.grad[i];
      this.metrics.forceResidual = Math.sqrt(g2) / weightNorm;

      if (colliders && colliders.count > 0) {
        const qTmp = { gap: 1, nx: 0, ny: 1, nz: 0 };
        const br = material.body_contact_radius;
        for (let i = 0; i < N; i++) {
          const o = i * 3;
          for (let c = 0; c < colliders.count; c++) {
            queryColliderSlot(colliders.data, c * COLLIDER_STRIDE, this.x1[o], this.x1[o + 1], this.x1[o + 2], qTmp);
            if (qTmp.gap < br) this.metrics.maxPenetrationM = Math.max(this.metrics.maxPenetrationM, br - qTmp.gap);
          }
        }
      }

      this.pv.set(this.v);
      for (let i = 0; i < N; i++) {
        const o = i * 3;
        this.v[o] = (this.x1[o] - this.x[o]) * invDt;
        this.v[o + 1] = (this.x1[o + 1] - this.x[o + 1]) * invDt;
        this.v[o + 2] = (this.x1[o + 2] - this.x[o + 2]) * invDt;
        this.x[o] = this.x1[o];
        this.x[o + 1] = this.x1[o + 1];
        this.x[o + 2] = this.x1[o + 2];
        this.dx[o] = this.x[o] - this.baseSim[o];
        this.dx[o + 1] = this.x[o + 1] - this.baseSim[o + 1];
        this.dx[o + 2] = this.x[o + 2] - this.baseSim[o + 2];
        this.dv[o] = this.v[o] - (this.baseSim[o] - this.prevBaseSim[o]) * invDt;
        this.dv[o + 1] = this.v[o + 1] - (this.baseSim[o + 1] - this.prevBaseSim[o + 1]) * invDt;
        this.dv[o + 2] = this.v[o + 2] - (this.baseSim[o + 2] - this.prevBaseSim[o + 2]) * invDt;
      }

      // Sync Tier 1 proxy clusters so Tier 2 -> Tier 1 de-escalation is seamless
      this.proxyDx.fill(0);
      this.proxyDv.fill(0);
      const counts = new Int32Array(proxy.count);
      for (let i = 0; i < N; i++) {
        const c = proxy.vertCluster[i];
        counts[c]++;
        this.proxyDx[c * 3] += this.dx[i * 3];
        this.proxyDx[c * 3 + 1] += this.dx[i * 3 + 1];
        this.proxyDx[c * 3 + 2] += this.dx[i * 3 + 2];
        this.proxyDv[c * 3] += this.dv[i * 3];
        this.proxyDv[c * 3 + 1] += this.dv[i * 3 + 1];
        this.proxyDv[c * 3 + 2] += this.dv[i * 3 + 2];
      }
      for (let c = 0; c < proxy.count; c++) {
        if (counts[c] > 0) {
          const invC = 1 / counts[c];
          this.proxyDx[c * 3] *= invC; this.proxyDx[c * 3 + 1] *= invC; this.proxyDx[c * 3 + 2] *= invC;
          this.proxyDv[c * 3] *= invC; this.proxyDv[c * 3 + 1] *= invC; this.proxyDv[c * 3 + 2] *= invC;
        }
      }
    }

    // Measure max edge stretch ratio (`||e|| / restLen`) for the Tier 1 -> Tier 2 physics watchdog
    let maxStretch = 1;
    for (let e = 0; e < nE; e++) {
      const rl = restLen[e];
      if (rl < 1e-6) continue;
      const a = edges[e * 2] * 3, b = edges[e * 2 + 1] * 3;
      const l = Math.hypot(this.x[b] - this.x[a], this.x[b + 1] - this.x[a + 1], this.x[b + 2] - this.x[a + 2]);
      const ratio = l / rl;
      if (ratio > maxStretch) maxStretch = ratio;
    }
    this.metrics.maxStretch = maxStretch;

    this.prevBaseSim.set(this.baseSim);
    return this._emitRender();
  }

  _emitRender() {
    const { renderCount: R, renderToSim } = this.model;
    for (let r = 0; r < R; r++) {
      const s = renderToSim[r] * 3;
      this.renderOut[r * 3] = this.x[s];
      this.renderOut[r * 3 + 1] = this.x[s + 1];
      this.renderOut[r * 3 + 2] = this.x[s + 2];
    }
    return this.renderOut;
  }
}

// ============================================================================
// 5. Objective Physics Watchdog (Tier 0 <-> Tier 1 <-> Tier 2 state machine)
// ============================================================================

export class PhysicsWatchdog {
  constructor({
    tier1ProximityM = 0.08,
    tier1WindSpeed = 0.6,
    tier2StretchThreshold = 1.25,
    tier2MinJacobian = 0.35,
    tier2PenetrationM = 0.013,
    tier2ImpulseNs = 55.0,
    tier2ResidualThreshold = 4.0,
    holdTier1Sec = 0.45,
    holdTier2Sec = 0.55,
  } = {}) {
    this.cfg = {
      tier1ProximityM,
      tier1WindSpeed,
      tier2StretchThreshold,
      tier2MinJacobian,
      tier2PenetrationM,
      tier2ImpulseNs,
      tier2ResidualThreshold,
      holdTier1Sec,
      holdTier2Sec,
    };
    this.tier = 0;
    this.reason = 'baked';
    this._t1Timer = 0;
    this._t2Timer = 0;
    this.forcedTier = null; // null = automatic
  }

  evaluate(dt, {
    colliders = null,
    characterCenter = [0, 0.95, 0],
    characterRadius = 0.65,
    windSpeed = 0,
    tissueMetrics = null,
    clothMetrics = null,
    ragdollActive = false,
  } = {}) {
    if (this.forcedTier !== null) {
      this.tier = this.forcedTier;
      this.reason = `forced_tier_${this.forcedTier}`;
      return this.tier;
    }

    const { cfg } = this;
    const qTmp = { gap: 1e6, nx: 0, ny: 1, nz: 0 };
    let nearCollider = false;
    if (colliders && colliders.count > 0) {
      for (let c = 0; c < colliders.count; c++) {
        queryColliderSlot(
          colliders.data, c * COLLIDER_STRIDE,
          characterCenter[0], characterCenter[1], characterCenter[2], qTmp,
        );
        if (qTmp.gap < characterRadius + cfg.tier1ProximityM) {
          nearCollider = true;
          break;
        }
      }
    }

    const maxStretch = clothMetrics?.maxStretch ?? 1;
    const maxPen = Math.max(clothMetrics?.maxPenetrationM ?? 0, (tissueMetrics?.maxIndentM ?? 0) * 0.45);
    const minJ = tissueMetrics?.minJacobian ?? 1;
    const maxImp = tissueMetrics?.maxImpulseNs ?? 0;
    const pinched = Boolean(tissueMetrics?.isPinched || clothMetrics?.isPinched);
    const residual = Math.max(tissueMetrics?.forceResidual ?? 0, clothMetrics?.forceResidual ?? 0);

    let wantTier2 = false;
    let reason2 = '';
    if (ragdollActive) { wantTier2 = true; reason2 = 'heavy_impact_ragdoll'; }
    else if (pinched) { wantTier2 = true; reason2 = 'two_sided_pinch'; }
    else if (maxStretch > cfg.tier2StretchThreshold) { wantTier2 = true; reason2 = `high_strain_${maxStretch.toFixed(2)}x`; }
    else if (minJ < cfg.tier2MinJacobian) { wantTier2 = true; reason2 = `tet_compression_J_${minJ.toFixed(2)}`; }
    else if (maxPen > cfg.tier2PenetrationM) { wantTier2 = true; reason2 = `deep_penetration_${(maxPen * 1000).toFixed(1)}mm`; }
    else if (maxImp > cfg.tier2ImpulseNs) { wantTier2 = true; reason2 = `heavy_impulse_${maxImp.toFixed(0)}Ns`; }
    else if (residual > cfg.tier2ResidualThreshold) { wantTier2 = true; reason2 = `high_residual_${residual.toFixed(1)}`; }

    const activeIndent = (tissueMetrics?.maxIndentM ?? 0) > 4e-4;
    const wantTier1 = wantTier2 || nearCollider || activeIndent || windSpeed >= cfg.tier1WindSpeed;

    if (wantTier2) {
      this._t2Timer = cfg.holdTier2Sec;
      this._t1Timer = Math.max(this._t1Timer, cfg.holdTier2Sec + cfg.holdTier1Sec);
      this.tier = 2;
      this.reason = reason2;
      return 2;
    }

    if (this._t2Timer > 0) {
      this._t2Timer = Math.max(0, this._t2Timer - dt);
      if (this._t2Timer > 0) {
        this.tier = 2;
        return 2;
      }
    }

    if (wantTier1) {
      this._t1Timer = cfg.holdTier1Sec;
      this.tier = 1;
      this.reason = nearCollider ? 'collider_interaction' : activeIndent ? 'tissue_ringdown' : 'wind_drag';
      return 1;
    }

    if (this._t1Timer > 0) {
      this._t1Timer = Math.max(0, this._t1Timer - dt);
      if (this._t1Timer > 0) {
        this.tier = 1;
        this.reason = 'settling';
        return 1;
      }
    }

    this.tier = 0;
    this.reason = 'baked';
    return 0;
  }
}
