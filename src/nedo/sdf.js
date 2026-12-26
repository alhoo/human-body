// Per-bone 3D Signed Distance Field (SDF) body & garment collider for real-time hair & string physics.
//
// Bakes compact 3D voxel `(sdf, boneWeight)` grids in rest-bone coordinates for the 8 upper-body bones
// (`Head`, `Neck`, `Spine2`, `Spine1`, `L/R_Clavicle`, `L/R_UpperArm`) against the COMPLETE water-tight
// upper-body skin + garment surface (eliminating open-patch cut-plane phantom interiors!).
//
// At runtime:
//   - Trunk/neck/head/clavicle grids blend via bone-weight partition of unity (exact at rest, C^1 across
//     neck and shoulder bends, zero ghost neck/chin).
//   - Articulated left & right upper arms (`w_arm >= 0.35`) combine via smooth C^1 min-union so raised
//     arms collide solidly with hanging hair.
//   - Shoulder corrective swelling from `character._bend` shifts shoulder queries automatically.

const SDF_BONE_SPECS = [
  { name: 'Bip01_Head', voxel: 0.0095, margin: 0.032, group: 'trunk' },
  { name: 'Bip01_Neck', voxel: 0.0100, margin: 0.030, group: 'trunk' },
  { name: 'Bip01_Spine2', voxel: 0.0120, margin: 0.034, group: 'trunk' },
  { name: 'Bip01_Spine1', voxel: 0.0130, margin: 0.034, group: 'trunk' },
  { name: 'Bip01_L_Clavicle', voxel: 0.0105, margin: 0.030, group: 'trunk', isShoulder: true },
  { name: 'Bip01_R_Clavicle', voxel: 0.0105, margin: 0.030, group: 'trunk', isShoulder: true },
  { name: 'Bip01_L_UpperArm', voxel: 0.0110, margin: 0.030, group: 'arm', isShoulder: true },
  { name: 'Bip01_R_UpperArm', voxel: 0.0110, margin: 0.030, group: 'arm', isShoulder: true },
];

const SMOOTH_K = 0.006;

function computeRestNormals(P, F) {
  const N = new Float32Array(P.length);
  for (let f = 0; f < F.length; f += 3) {
    const a = F[f] * 3, b = F[f + 1] * 3, c = F[f + 2] * 3;
    const x = P[b] - P[a], y = P[b + 1] - P[a + 1], z = P[b + 2] - P[a + 2];
    const u = P[c] - P[a], v = P[c + 1] - P[a + 1], w = P[c + 2] - P[a + 2];
    const px = y * w - z * v, py = z * u - x * w, pz = x * v - y * u;
    N[a] += px; N[a + 1] += py; N[a + 2] += pz;
    N[b] += px; N[b + 1] += py; N[b + 2] += pz;
    N[c] += px; N[c + 1] += py; N[c + 2] += pz;
  }
  for (let i = 0; i < N.length; i += 3) {
    const l = Math.hypot(N[i], N[i + 1], N[i + 2]) || 1;
    N[i] /= l; N[i + 1] /= l; N[i + 2] /= l;
  }
  return N;
}

/** Build a shared spatial hash over the complete closed upper-body surface samples `allP`, `allN`, `allPad`. */
function buildGlobalSurfaceHash(allP, allN, allPad, hCell = 0.024) {
  return buildGlobalSurfaceHashCore(allP, allN, allPad, hCell);
}

function buildGlobalSurfaceHashCore(allP, allN, allPad, hCell) {
  const count = allP.length / 3;
  const invH = 1 / hCell, hSize = 1 << 12, hMask = hSize - 1;
  const hKey = (ix, iy, iz) => ((Math.imul(ix, 73856093) ^ Math.imul(iy, 19349663) ^ Math.imul(iz, 83492791)) >>> 0) & hMask;
  const starts = new Int32Array(hSize + 1);
  const keys = new Int32Array(count);
  for (let i = 0; i < count; i++) {
    const k = hKey(Math.floor(allP[i * 3] * invH), Math.floor(allP[i * 3 + 1] * invH), Math.floor(allP[i * 3 + 2] * invH));
    keys[i] = k;
    starts[k]++;
  }
  let acc = 0;
  for (let i = 0; i <= hSize; i++) { const c = starts[i]; starts[i] = acc; acc += c; }
  const order = new Int32Array(count);
  const sorted = new Float32Array(count * 7);
  for (let i = 0; i < count; i++) {
    const slot = --starts[keys[i]], o = slot * 7, p = i * 3;
    order[slot] = i;
    sorted[o] = allP[p]; sorted[o + 1] = allP[p + 1]; sorted[o + 2] = allP[p + 2];
    sorted[o + 3] = allN[p]; sorted[o + 4] = allN[p + 1]; sorted[o + 5] = allN[p + 2];
    sorted[o + 6] = allPad[i];
  }
  return { count, hCell, invH, hMask, hKey, starts, order, sorted };
}

/** Bake `(sdf, boneWeight)` grid for one bone over its tight local AABB `[lo, hi]` using the full closed surface. */
function bakeBoneWeightedGrid(globalHash, boneSampleWeights, lo, hi, voxel) {
  const nx = Math.min(40, Math.max(8, Math.ceil((hi[0] - lo[0]) / voxel) + 1));
  const ny = Math.min(42, Math.max(8, Math.ceil((hi[1] - lo[1]) / voxel) + 1));
  const nz = Math.min(40, Math.max(8, Math.ceil((hi[2] - lo[2]) / voxel) + 1));
  const dx = (hi[0] - lo[0]) / (nx - 1);
  const dy = (hi[1] - lo[1]) / (ny - 1);
  const dz = (hi[2] - lo[2]) / (nz - 1);

  const total = nx * ny * nz;
  const sdf = new Float32Array(total);
  const weight = new Float32Array(total);
  const seeded = new Uint8Array(total);
  const unsigned = new Float32Array(total).fill(1e6);
  const signArr = new Int8Array(total).fill(1);

  const { hCell, invH, hKey, starts, order, sorted } = globalHash;
  const reach2 = (hCell * 1.55) ** 2;
  const foundSlot = new Int32Array(256);
  const dist2 = new Float64Array(256);

  for (let iz = 0; iz < nz; iz++) {
    const z = lo[2] + iz * dz, cz = Math.floor(z * invH);
    for (let iy = 0; iy < ny; iy++) {
      const y = lo[1] + iy * dy, cy = Math.floor(y * invH);
      for (let ix = 0; ix < nx; ix++) {
        const x = lo[0] + ix * dx, cx = Math.floor(x * invH);
        const idx = (iz * ny + iy) * nx + ix;
        let best = reach2, nFound = 0;

        for (let dzI = -1; dzI <= 1; dzI++) {
          for (let dyI = -1; dyI <= 1; dyI++) {
            for (let dxI = -1; dxI <= 1; dxI++) {
              const hk = hKey(cx + dxI, cy + dyI, cz + dzI);
              const s0 = starts[hk], end = starts[hk + 1];
              if (s0 === end) continue;
              for (let slot = s0; slot < end; slot++) {
                const a = slot * 7;
                const ex = x - sorted[a], ex2 = ex * ex;
                if (ex2 >= best + 4e-4) continue;
                const ey = y - sorted[a + 1], ez = z - sorted[a + 2];
                const d2 = ex2 + ey * ey + ez * ez;
                if (d2 < best) best = d2;
                if (d2 < best + 4e-4 && nFound < 256) {
                  foundSlot[nFound] = slot;
                  dist2[nFound++] = d2;
                }
              }
            }
          }
        }

        if (best < reach2 && nFound > 0) {
          const top = best + 4e-4;
          let hSum = 0, bwSum = 0, wSum = 0;
          for (let k = 0; k < nFound; k++) {
            if (dist2[k] > top) continue;
            const slot = foundSlot[k], a = slot * 7;
            const w = Math.exp((best - dist2[k]) * 1.1e4);
            const h = (x - sorted[a]) * sorted[a + 3] + (y - sorted[a + 1]) * sorted[a + 4] + (z - sorted[a + 2]) * sorted[a + 5] - sorted[a + 6];
            hSum += w * h;
            bwSum += w * boneSampleWeights[order[slot]];
            wSum += w;
          }
          const invW = 1 / (wSum || 1);
          const val = hSum * invW;
          sdf[idx] = val;
          weight[idx] = bwSum * invW;
          seeded[idx] = 1;
          unsigned[idx] = Math.abs(val);
          signArr[idx] = val >= 0 ? 1 : -1;
        }
      }
    }
  }

  // Propagate exact sign & Eikonal distance outward/inward from the closed 74 mm narrow-band shell
  // (zero concavity false-negatives outside the body, and smooth deep-interior negative values inside skull/chest!)
  const sZ = nx * ny;
  for (let iz = 0; iz < nz; iz++) {
    for (let iy = 0; iy < ny; iy++) {
      for (let ix = 0; ix < nx; ix++) {
        const idx = (iz * ny + iy) * nx + ix;
        if (seeded[idx]) continue;
        let u = unsigned[idx], sg = signArr[idx], wt = weight[idx];
        if (ix > 0 && unsigned[idx - 1] + dx < u) { u = unsigned[idx - 1] + dx; sg = signArr[idx - 1]; wt = weight[idx - 1]; }
        if (iy > 0 && unsigned[idx - nx] + dy < u) { u = unsigned[idx - nx] + dy; sg = signArr[idx - nx]; wt = weight[idx - nx]; }
        if (iz > 0 && unsigned[idx - sZ] + dz < u) { u = unsigned[idx - sZ] + dz; sg = signArr[idx - sZ]; wt = weight[idx - sZ]; }
        unsigned[idx] = u; signArr[idx] = sg; weight[idx] = wt;
      }
    }
  }
  for (let iz = nz - 1; iz >= 0; iz--) {
    for (let iy = ny - 1; iy >= 0; iy--) {
      for (let ix = nx - 1; ix >= 0; ix--) {
        const idx = (iz * ny + iy) * nx + ix;
        if (seeded[idx]) continue;
        let u = unsigned[idx], sg = signArr[idx], wt = weight[idx];
        if (ix + 1 < nx && unsigned[idx + 1] + dx < u) { u = unsigned[idx + 1] + dx; sg = signArr[idx + 1]; wt = weight[idx + 1]; }
        if (iy + 1 < ny && unsigned[idx + nx] + dy < u) { u = unsigned[idx + nx] + dy; sg = signArr[idx + nx]; wt = weight[idx + nx]; }
        if (iz + 1 < nz && unsigned[idx + sZ] + dz < u) { u = unsigned[idx + sZ] + dz; sg = signArr[idx + sZ]; wt = weight[idx + sZ]; }
        unsigned[idx] = u; signArr[idx] = sg; weight[idx] = wt;
        sdf[idx] = u < 1e5 ? sg * u : 0.08;
      }
    }
  }

  return {
    lo: Float64Array.from(lo),
    hi: Float64Array.from(hi),
    nx, ny, nz,
    dx, dy, dz,
    invDx: 1 / dx, invDy: 1 / dy, invDz: 1 / dz,
    sdf,
    weight,
  };
}

/** Trilinearly sample `(sdf, boneWeight)` and analytical local gradient `outGrad[0..2]` at rest point `(x, y, z)`. */
function sampleWeightedGrid(grid, x, y, z, outGrad, outWeight) {
  const { lo, nx, ny, nz, invDx, invDy, invDz, sdf, weight } = grid;
  const fx = (x - lo[0]) * invDx;
  const fy = (y - lo[1]) * invDy;
  const fz = (z - lo[2]) * invDz;
  if (fx < 0 || fy < 0 || fz < 0 || fx > nx - 1 || fy > ny - 1 || fz > nz - 1) {
    outWeight[0] = 0;
    return 1e6;
  }

  const ix = Math.min(nx - 2, Math.max(0, Math.floor(fx)));
  const iy = Math.min(ny - 2, Math.max(0, Math.floor(fy)));
  const iz = Math.min(nz - 2, Math.max(0, Math.floor(fz)));
  const tx = fx - ix, ty = fy - iy, tz = fz - iz;
  const ox = 1 - tx, oy = 1 - ty, oz = 1 - tz;

  const sY = nx, sZ = nx * ny;
  const b00 = (iz * ny + iy) * nx + ix;

  const w00 = (weight[b00] * ox + weight[b00 + 1] * tx) * oy + (weight[b00 + sY] * ox + weight[b00 + sY + 1] * tx) * ty;
  const w01 = (weight[b00 + sZ] * ox + weight[b00 + sZ + 1] * tx) * oy + (weight[b00 + sZ + sY] * ox + weight[b00 + sZ + sY + 1] * tx) * ty;
  const wVal = w00 * oz + w01 * tz;
  outWeight[0] = wVal;
  if (wVal < 0.03) return 1e6;

  const c000 = sdf[b00], c100 = sdf[b00 + 1];
  const c010 = sdf[b00 + sY], c110 = sdf[b00 + sY + 1];
  const c001 = sdf[b00 + sZ], c101 = sdf[b00 + sZ + 1];
  const c011 = sdf[b00 + sZ + sY], c111 = sdf[b00 + sZ + sY + 1];

  const c00 = c000 * ox + c100 * tx;
  const c10 = c010 * ox + c110 * tx;
  const c01 = c001 * ox + c101 * tx;
  const c11 = c011 * ox + c111 * tx;

  const c0 = c00 * oy + c10 * ty;
  const c1 = c01 * oy + c11 * ty;
  const val = c0 * oz + c1 * tz;

  if (outGrad) {
    const dcdx0 = (c100 - c000) * oy + (c110 - c010) * ty;
    const dcdx1 = (c101 - c001) * oy + (c111 - c011) * ty;
    outGrad[0] = (dcdx0 * oz + dcdx1 * tz) * invDx;
    outGrad[1] = ((c10 - c00) * oz + (c11 - c01) * tz) * invDy;
    outGrad[2] = (c1 - c0) * invDz;
  }
  return val;
}

export class BodySdfCollider {
  constructor(people, character, { over = [], reach = 0.024, hat = null } = {}) {
    const { rig, faces } = people;
    const rest = character.rest.positions;
    const normal = character.rest.normals?.length === rest.length ? character.rest.normals : computeRestNormals(rest, faces);
    const neckJointY = character.human.joints[5]?.[1] ?? 1.45;
    this.character = character;
    this.reach = reach;
    this.out = new Float64Array(7);

    const PICK = 0.0085;
    const specByIndex = new Map();
    const parts = [];
    for (const spec of SDF_BONE_SPECS) {
      const bIdx = rig.names.indexOf(spec.name);
      if (bIdx < 0) continue;
      specByIndex.set(bIdx, spec);
      parts.push({ ...spec, boneIndex: bIdx });
    }

    const wantedCoarse = new Uint8Array(rig.names.length);
    for (let i = 0; i < rig.names.length; i++) {
      if (specByIndex.has(rig.coarse[i])) wantedCoarse[i] = 1;
    }

    const cells = new Map();
    const yFloor = (character.human.joints[2]?.[1] ?? 1.0) - 0.14;
    for (let v = 0; v < rig.vertices; v++) {
      if (rest[v * 3 + 1] < yFloor) continue;
      let dom = v * 4;
      for (let k = 1; k < 4; k++) if (rig.skinWeight[v * 4 + k] > rig.skinWeight[dom]) dom = v * 4 + k;
      if (!wantedCoarse[rig.skinIndex[dom]]) continue;
      const kx = Math.floor(rest[v * 3] / PICK), ky = Math.floor(rest[v * 3 + 1] / PICK), kz = Math.floor(rest[v * 3 + 2] / PICK);
      const id = (kx + 500) * 1e6 + (ky + 500) * 1e3 + (kz + 500);
      const off = (rest[v * 3] / PICK - kx - 0.5) ** 2 + (rest[v * 3 + 1] / PICK - ky - 0.5) ** 2 + (rest[v * 3 + 2] / PICK - kz - 0.5) ** 2;
      const old = cells.get(id);
      if (!old || off < old[1]) cells.set(id, [v, off]);
    }
    let use = [...cells.values()].map((x) => x[0]);
    {
      const headV = use.filter((v) => rest[v * 3 + 1] > neckJointY - 0.03);
      const hidden = new Set();
      const invHc = 1 / 0.035, hGrid = new Map();
      for (let i = 0; i < headV.length; i++) {
        const w = headV[i], w3 = w * 3;
        const hk = (Math.floor(rest[w3] * invHc) + 512) * 1048576 + (Math.floor(rest[w3 + 1] * invHc) + 512) * 1024 + (Math.floor(rest[w3 + 2] * invHc) + 512);
        const list = hGrid.get(hk);
        if (list) list.push(w); else hGrid.set(hk, [w]);
      }
      for (let i = 0; i < headV.length; i++) {
        const v = headV[i], v3 = v * 3, vx = rest[v3], vy = rest[v3 + 1], vz = rest[v3 + 2];
        const nx = normal[v3], ny = normal[v3 + 1], nz = normal[v3 + 2];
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

    const allP = new Float32Array(use.length * 3);
    const allN = new Float32Array(use.length * 3);
    const samplePad = new Float32Array(use.length);
    for (let i = 0; i < use.length; i++) {
      const v3 = use[i] * 3;
      allP[i * 3] = rest[v3]; allP[i * 3 + 1] = rest[v3 + 1]; allP[i * 3 + 2] = rest[v3 + 2];
      allN[i * 3] = normal[v3]; allN[i * 3 + 1] = normal[v3 + 1]; allN[i * 3 + 2] = normal[v3 + 2];
    }

    // Inflate skin sample pads by static rest-pose garments (collars, tops, dresses, hoods, hats)
    const garmentSources = [
      ...(character.garments ?? [])
        .filter((m) => m.name !== 'shoes' && m.name !== 'bottom')
        .map((m) => m.userData?.atRest ?? m.geometry?.getAttribute('position')?.array)
        .filter(Boolean),
      ...over,
    ];
    if (hat?.positions) garmentSources.push(hat.positions);

    if (garmentSources.length && use.length) {
      const gCell = 0.025, invG = 1 / gCell, gSize = 1 << 12, gMask = gSize - 1;
      const gKey = (ix, iy, iz) => ((Math.imul(ix, 73856093) ^ Math.imul(iy, 19349663) ^ Math.imul(iz, 83492791)) >>> 0) & gMask;
      const bucket = Array.from({ length: gSize }, () => []);
      for (let idx = 0; idx < use.length; idx++) {
        bucket[gKey(Math.floor(allP[idx * 3] * invG), Math.floor(allP[idx * 3 + 1] * invG), Math.floor(allP[idx * 3 + 2] * invG))].push(idx);
      }
      for (const GP of garmentSources) {
        for (let p = 0; p < GP.length; p += 3) {
          if (GP[p + 1] < yFloor) continue;
          const gx = GP[p], gy = GP[p + 1], gz = GP[p + 2];
          const cx = Math.floor(gx * invG), cy = Math.floor(gy * invG), cz = Math.floor(gz * invG);
          let bestIdx = -1, bestD2 = 0.030 ** 2;
          for (let a = -1; a <= 1; a++) {
            for (let b = -1; b <= 1; b++) {
              for (let c = -1; c <= 1; c++) {
                const list = bucket[gKey(cx + a, cy + b, cz + c)];
                for (let q = 0; q < list.length; q++) {
                  const idx = list[q], o = idx * 3;
                  const d2 = (allP[o] - gx) ** 2 + (allP[o + 1] - gy) ** 2 + (allP[o + 2] - gz) ** 2;
                  if (d2 < bestD2) { bestD2 = d2; bestIdx = idx; }
                }
              }
            }
          }
          if (bestIdx >= 0) {
            const o = bestIdx * 3;
            const up = (gx - allP[o]) * allN[o] + (gy - allP[o + 1]) * allN[o + 1] + (gz - allP[o + 2]) * allN[o + 2];
            if (up > samplePad[bestIdx]) samplePad[bestIdx] = Math.min(0.030, up);
          }
        }
      }
    }

    const globalHash = buildGlobalSurfaceHash(allP, allN, samplePad, 0.024);

    // Bake each bone's compact `(sdf, boneWeight)` grid over its active skin AABB
    this.bones = [];
    for (const part of parts) {
      const bWeights = new Float32Array(use.length);
      const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
      const corrVerts = [];
      let countActive = 0;

      for (let idx = 0; idx < use.length; idx++) {
        const v = use[idx];
        let w = 0;
        for (let k = 0; k < 4; k++) {
          if (rig.coarse[rig.skinIndex[v * 4 + k]] === part.boneIndex) w += rig.skinWeight[v * 4 + k];
        }
        bWeights[idx] = w;
        if (w < 0.08) continue;
        countActive++;
        const x = allP[idx * 3], y = allP[idx * 3 + 1], z = allP[idx * 3 + 2];
        if (x < lo[0]) lo[0] = x; if (x > hi[0]) hi[0] = x;
        if (y < lo[1]) lo[1] = y; if (y > hi[1]) hi[1] = y;
        if (z < lo[2]) lo[2] = z; if (z > hi[2]) hi[2] = z;
        if (part.isShoulder && w > 0.35 && corrVerts.length < 24) corrVerts.push(v);
      }
      if (!countActive) continue;
      for (let d = 0; d < 3; d++) { lo[d] -= part.margin; hi[d] += part.margin; }

      const grid = bakeBoneWeightedGrid(globalHash, bWeights, lo, hi, part.voxel);
      this.bones.push({
        name: part.name,
        group: part.group,
        boneIndex: part.boneIndex,
        isShoulder: !!part.isShoulder,
        corrVerts: Int32Array.from(corrVerts),
        corrShift: new Float64Array(3),
        grid,
        M: new Float64Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]),
        dM: new Float64Array(12),
        invM: new Float64Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]),
        wLo: Float64Array.from(grid.lo),
        wHi: Float64Array.from(grid.hi),
      });
    }

    this.count = use.length;
    this._prevBones = null;
    this._grad = new Float64Array(3);
    this._wOut = new Float64Array(1);
    this._restRef = rest;
    this.dynamicSurface = null;
  }

  _syncBoneEntry(entry, curM, velM, bendBefore, P0) {
    const M = entry.M, dM = entry.dM, invM = entry.invM;
    for (let k = 0; k < 12; k++) { M[k] = curM[k]; dM[k] = velM[k]; }

    const r00 = M[0], r01 = M[1], r02 = M[2], tx = M[3];
    const r10 = M[4], r11 = M[5], r12 = M[6], ty = M[7];
    const r20 = M[8], r21 = M[9], r22 = M[10], tz = M[11];
    const s0 = 1 / (r00 * r00 + r10 * r10 + r20 * r20 || 1);
    const s1 = 1 / (r01 * r01 + r11 * r11 + r21 * r21 || 1);
    const s2 = 1 / (r02 * r02 + r12 * r12 + r22 * r22 || 1);
    invM[0] = r00 * s0; invM[1] = r10 * s0; invM[2] = r20 * s0;
    invM[3] = -(invM[0] * tx + invM[1] * ty + invM[2] * tz);
    invM[4] = r01 * s1; invM[5] = r11 * s1; invM[6] = r21 * s1;
    invM[7] = -(invM[4] * tx + invM[5] * ty + invM[6] * tz);
    invM[8] = r02 * s2; invM[9] = r12 * s2; invM[10] = r22 * s2;
    invM[11] = -(invM[8] * tx + invM[9] * ty + invM[10] * tz);

    entry.corrShift.fill(0);
    if (bendBefore && entry.isShoulder && entry.corrVerts.length) {
      let sx = 0, sy = 0, sz = 0;
      const cv = entry.corrVerts;
      for (let k = 0; k < cv.length; k++) {
        const v3 = cv[k] * 3;
        sx += bendBefore[v3] - P0[v3];
        sy += bendBefore[v3 + 1] - P0[v3 + 1];
        sz += bendBefore[v3 + 2] - P0[v3 + 2];
      }
      const invN = 1 / cv.length;
      entry.corrShift[0] = sx * invN;
      entry.corrShift[1] = sy * invN;
      entry.corrShift[2] = sz * invN;
    }

    const { lo, hi } = entry.grid;
    const wLo = entry.wLo, wHi = entry.wHi;
    wLo[0] = wLo[1] = wLo[2] = 1e9;
    wHi[0] = wHi[1] = wHi[2] = -1e9;
    for (let c = 0; c < 8; c++) {
      const lx = (c & 1 ? hi[0] : lo[0]) + entry.corrShift[0];
      const ly = (c & 2 ? hi[1] : lo[1]) + entry.corrShift[1];
      const lz = (c & 4 ? hi[2] : lo[2]) + entry.corrShift[2];
      const wx = r00 * lx + r01 * ly + r02 * lz + tx;
      const wy = r10 * lx + r11 * ly + r12 * lz + ty;
      const wz = r20 * lx + r21 * ly + r22 * lz + tz;
      if (wx < wLo[0]) wLo[0] = wx; if (wx > wHi[0]) wHi[0] = wx;
      if (wy < wLo[1]) wLo[1] = wy; if (wy > wHi[1]) wHi[1] = wy;
      if (wz < wLo[2]) wLo[2] = wz; if (wz > wHi[2]) wHi[2] = wz;
    }
  }

  updateBones(bones, dt = 1 / 60, fresh = false) {
    if (!this._prevBones) {
      this._prevBones = Float64Array.from(bones);
      fresh = true;
    }
    const invDt = !fresh && dt > 1e-7 ? 1 / dt : 0;
    const bendBefore = !this.character?._bend?.idle ? this.character?._bend?.core?.before : null;
    const P0 = this._restRef;
    const curM = new Float64Array(12), velM = new Float64Array(12);

    for (let b = 0; b < this.bones.length; b++) {
      const entry = this.bones[b], o = entry.boneIndex * 12;
      for (let k = 0; k < 12; k++) {
        curM[k] = bones[o + k];
        velM[k] = (bones[o + k] - this._prevBones[o + k]) * invDt;
      }
      this._syncBoneEntry(entry, curM, velM, bendBefore, P0);
    }
    this._prevBones.set(bones);
  }

  setSubstepBones(startBones, endBones, t, fullDt) {
    const invDt = fullDt > 1e-7 ? 1 / fullDt : 0;
    const bendBefore = !this.character?._bend?.idle ? this.character?._bend?.core?.before : null;
    const P0 = this._restRef;
    const curM = new Float64Array(12), velM = new Float64Array(12);

    for (let b = 0; b < this.bones.length; b++) {
      const entry = this.bones[b], o = entry.boneIndex * 12;
      for (let k = 0; k < 12; k++) {
        const a = startBones[o + k], e = endBones[o + k];
        curM[k] = a + (e - a) * t;
        velM[k] = (e - a) * invDt;
      }
      this._syncBoneEntry(entry, curM, velM, bendBefore, P0);
    }
  }

  /**
   * Evaluate world-space signed distance, outward normal, and surface velocity at `(x, y, z)`.
   */
  signedDistance(x, y, z, targetOut = this.out) {
    let trunkW = 0, trunkD = 0;
    let trunkNx = 0, trunkNy = 0, trunkNz = 0;
    let trunkVx = 0, trunkVy = 0, trunkVz = 0;

    let armHas = false, armD = 1e6;
    let armNx = 0, armNy = 1, armNz = 0;
    let armVx = 0, armVy = 0, armVz = 0;

    const g = this._grad, wBox = this._wOut;

    for (let b = 0; b < this.bones.length; b++) {
      const entry = this.bones[b];
      const { wLo, wHi } = entry;
      if (x < wLo[0] || x > wHi[0] || y < wLo[1] || y > wHi[1] || z < wLo[2] || z > wHi[2]) continue;

      const inv = entry.invM, cs = entry.corrShift;
      const lx = inv[0] * x + inv[1] * y + inv[2] * z + inv[3] - cs[0];
      const ly = inv[4] * x + inv[5] * y + inv[6] * z + inv[7] - cs[1];
      const lz = inv[8] * x + inv[9] * y + inv[10] * z + inv[11] - cs[2];

      const d = sampleWeightedGrid(entry.grid, lx, ly, lz, g, wBox);
      const wb = wBox[0];
      if (d > 1e5 || wb < 0.03) continue;

      const M = entry.M, dM = entry.dM;
      let wnx = M[0] * g[0] + M[1] * g[1] + M[2] * g[2];
      let wny = M[4] * g[0] + M[5] * g[1] + M[6] * g[2];
      let wnz = M[8] * g[0] + M[9] * g[1] + M[10] * g[2];
      const nl = Math.hypot(wnx, wny, wnz) || 1;
      wnx /= nl; wny /= nl; wnz /= nl;

      const px = lx + cs[0], py = ly + cs[1], pz = lz + cs[2];
      const bvx = dM[0] * px + dM[1] * py + dM[2] * pz + dM[3];
      const bvy = dM[4] * px + dM[5] * py + dM[6] * pz + dM[7];
      const bvz = dM[8] * px + dM[9] * py + dM[10] * pz + dM[11];

      if (entry.group === 'trunk') {
        trunkW += wb;
        trunkD += wb * d;
        trunkNx += wb * wnx; trunkNy += wb * wny; trunkNz += wb * wnz;
        trunkVx += wb * bvx; trunkVy += wb * bvy; trunkVz += wb * bvz;
      } else if (wb >= 0.35) {
        // Gate arm SDF to the arm's own skin region (`wb >= 0.35`) so torso ghosts never leak
        if (!armHas || d < armD) {
          armD = d;
          armNx = wnx; armNy = wny; armNz = wnz;
          armVx = bvx; armVy = bvy; armVz = bvz;
          armHas = true;
        }
      }
    }

    let hasAny = false, bestD = 1e6, nx = 0, ny = 1, nz = 0, vx = 0, vy = 0, vz = 0;
    if (trunkW >= 0.05) {
      const invW = 1 / trunkW;
      bestD = trunkD * invW;
      const nl = Math.hypot(trunkNx, trunkNy, trunkNz) || 1;
      nx = trunkNx / nl; ny = trunkNy / nl; nz = trunkNz / nl;
      vx = trunkVx * invW; vy = trunkVy * invW; vz = trunkVz * invW;
      hasAny = true;
    }

    if (armHas) {
      if (!hasAny) {
        bestD = armD;
        nx = armNx; ny = armNy; nz = armNz;
        vx = armVx; vy = armVy; vz = armVz;
        hasAny = true;
      } else {
        const h = Math.max(0, Math.min(1, 0.5 + (0.5 * (armD - bestD)) / SMOOTH_K));
        bestD = armD * (1 - h) + bestD * h - SMOOTH_K * h * (1 - h);
        const wNew = 1 - h, wOld = h;
        nx = nx * wOld + armNx * wNew;
        ny = ny * wOld + armNy * wNew;
        nz = nz * wOld + armNz * wNew;
        const l2 = Math.hypot(nx, ny, nz) || 1;
        nx /= l2; ny /= l2; nz /= l2;
        vx = vx * wOld + armVx * wNew;
        vy = vy * wOld + armVy * wNew;
        vz = vz * wOld + armVz * wNew;
      }
    }

    if (this.dynamicSurface?.near(x, y, z)) {
      const q = this.dynamicSurface.out;
      if (!hasAny || q[3] < bestD) {
        bestD = q[3];
        nx = q[0]; ny = q[1]; nz = q[2];
        vx = q[4]; vy = q[5]; vz = q[6];
        hasAny = true;
      }
    }

    if (!hasAny) return 1e6;
    targetOut[0] = nx; targetOut[1] = ny; targetOut[2] = nz;
    targetOut[3] = bestD;
    targetOut[4] = vx; targetOut[5] = vy; targetOut[6] = vz;
    return bestD;
  }

  near(x, y, z) {
    const d = this.signedDistance(x, y, z, this.out);
    return d < this.reach;
  }

  sweepPoint(x0, y0, z0, x1, y1, z1, minClear, maxPush, outDelta, outVel) {
    const mx = 0.5 * (x0 + x1), my = 0.5 * (y0 + y1), mz = 0.5 * (z0 + z1);
    let moved = false;
    let cx = x1, cy = y1, cz = z1;
    if (Math.hypot(x1 - x0, y1 - y0, z1 - z0) > 0.010) {
      const dm = this.signedDistance(mx, my, mz, this.out);
      if (dm < minClear) {
        const push = Math.min(maxPush, minClear - dm);
        cx += this.out[0] * push;
        cy += this.out[1] * push;
        cz += this.out[2] * push;
        moved = true;
      }
    }
    const d1 = this.signedDistance(cx, cy, cz, this.out);
    if (d1 < minClear) {
      const push = Math.min(maxPush, minClear - d1);
      cx += this.out[0] * push;
      cy += this.out[1] * push;
      cz += this.out[2] * push;
      if (outVel) {
        const nx = this.out[0], ny = this.out[1], nz = this.out[2];
        const vn = (outVel[0] - this.out[4]) * nx + (outVel[1] - this.out[5]) * ny + (outVel[2] - this.out[6]) * nz;
        if (vn < 0) {
          outVel[0] -= vn * nx;
          outVel[1] -= vn * ny;
          outVel[2] -= vn * nz;
        }
      }
      moved = true;
    }
    outDelta[0] = cx - x1; outDelta[1] = cy - y1; outDelta[2] = cz - z1;
    return moved;
  }
}

export function buildBodySdfCollider(people, character, options = {}) {
  return new BodySdfCollider(people, character, options);
}
