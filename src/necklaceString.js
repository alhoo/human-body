// 1D NeDO (Neural Deformable Optimizer) string physics & jump-settle draping for necklaces.
//
// Models a necklace as a closed loop of N mass nodes connected by 1D stretching & bending
// elements under gravity, colliding with the wearer's exact 3D sculpted skin + active upper-body
// garment triangle mesh (spatial-hashed closestPointOnTriangle + smooth Coulomb slip friction +
// Divide-and-Truncate half-space penetration guard).
//
// Supports both:
//   1. Pretrained `NedoNetwork` GNN (`nedo-weights.{json,bin}`, registered via `setNedoStringNetwork`)
//   2. Fast analytical 3x3 Vertex Block Descent (`vbd`) on the exact same physical incremental potential
//
// Simulates the character performing a vertical jump (crouch -> launch -> airborne freefall where
// collar/shoulder friction releases -> landing bounce -> quiet gravitational settling) so every
// string lands in its true physical equilibrium around the neck base, clavicles, chest & collar.

import { BONE } from './vendor/bases.js';
import { clamp, computeNormals } from './vendor/geometry.js';
import { ClosedRodStep } from './nedo/closedRod.js';

const TAU = Math.PI * 2;

function hypot3(x, y, z) {
  return Math.sqrt(x * x + y * y + z * z);
}

/**
 * Build CSR adjacency (1-ring neighbors + self-loop) matching NeDO `MeshGraph.build()`.
 */
export function buildStringGraph(edges, numVertices) {
  const counts = new Int32Array(numVertices).fill(1);
  for (let e = 0; e < edges.length; e += 2) {
    counts[edges[e]]++;
    counts[edges[e + 1]]++;
  }
  const rowPtr = new Int32Array(numVertices + 1);
  for (let i = 0; i < numVertices; i++) rowPtr[i + 1] = rowPtr[i] + counts[i];
  const neighbors = new Int32Array(rowPtr[numVertices]);
  const cursor = new Int32Array(rowPtr.subarray(0, numVertices));
  for (let e = 0; e < edges.length; e += 2) {
    const a = edges[e], b = edges[e + 1];
    neighbors[cursor[a]++] = b;
    neighbors[cursor[b]++] = a;
  }
  for (let i = 0; i < numVertices; i++) neighbors[cursor[i]++] = i;
  return { neighbors, rowPtr, numVertices };
}

/**
 * Closest point on 3D triangle (a, b, c) to point p.
 * Writes closest point into `out[0..2]` and barycentric weights into `out[3..5]`.
 */
export function closestPointOnTriangle(
  px, py, pz,
  ax, ay, az,
  bx, by, bz,
  cx, cy, cz,
  out,
) {
  const abx = bx - ax, aby = by - ay, abz = bz - az;
  const acx = cx - ax, acy = cy - ay, acz = cz - az;
  const apx = px - ax, apy = py - ay, apz = pz - az;

  const d1 = abx * apx + aby * apy + abz * apz;
  const d2 = acx * apx + acy * apy + acz * apz;
  if (d1 <= 0.0 && d2 <= 0.0) {
    out[0] = ax; out[1] = ay; out[2] = az;
    out[3] = 1.0; out[4] = 0.0; out[5] = 0.0;
    return;
  }

  const bpx = px - bx, bpy = py - by, bpz = pz - bz;
  const d3 = abx * bpx + aby * bpy + abz * bpz;
  const d4 = acx * bpx + acy * bpy + acz * bpz;
  if (d3 >= 0.0 && d4 <= d3) {
    out[0] = bx; out[1] = by; out[2] = bz;
    out[3] = 0.0; out[4] = 1.0; out[5] = 0.0;
    return;
  }

  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
    const v = d1 / (d1 - d3);
    out[0] = ax + v * abx; out[1] = ay + v * aby; out[2] = az + v * abz;
    out[3] = 1.0 - v; out[4] = v; out[5] = 0.0;
    return;
  }

  const cpx = px - cx, cpy = py - cy, cpz = pz - cz;
  const d5 = abx * cpx + aby * cpy + abz * cpz;
  const d6 = acx * cpx + acy * cpy + acz * cpz;
  if (d6 >= 0.0 && d5 <= d6) {
    out[0] = cx; out[1] = cy; out[2] = cz;
    out[3] = 0.0; out[4] = 0.0; out[5] = 1.0;
    return;
  }

  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
    const w = d2 / (d2 - d6);
    out[0] = ax + w * acx; out[1] = ay + w * acy; out[2] = az + w * acz;
    out[3] = 1.0 - w; out[4] = 0.0; out[5] = w;
    return;
  }

  const va = d3 * d6 - d5 * d4;
  if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
    const w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
    out[0] = bx + w * (cx - bx); out[1] = by + w * (cy - by); out[2] = bz + w * (cz - bz);
    out[3] = 0.0; out[4] = 1.0 - w; out[5] = w;
    return;
  }

  const denom = 1.0 / (va + vb + vc);
  const v = vb * denom;
  const w = vc * denom;
  out[0] = ax + abx * v + acx * w;
  out[1] = ay + aby * v + acy * w;
  out[2] = az + abz * v + acz * w;
  out[3] = 1.0 - v - w;
  out[4] = v;
  out[5] = w;
}

let _cachedNedoNetwork = null;

/** Register a pretrained `NedoNetwork` GNN instance for 1D NeDO string steps. */
export function setNedoStringNetwork(network) {
  _cachedNedoNetwork = network ?? null;
  return _cachedNedoNetwork;
}

export function getNedoStringNetwork() {
  return _cachedNedoNetwork;
}

/**
 * Vertical character jump trajectory `jumpTrajectoryAt(t)` ("jump a bit"):
 *   0.00..0.14 s : initial drop onto neck/collar while standing (`y = 0`)
 *   0.14..0.26 s : preparatory knee crouch (`-2.4 cm`)
 *   0.26..0.37 s : upward hop push-off (`v0 = 1.02 m/s`, gentle +5.3 cm hop!)
 *   0.37..0.58 s : airborne ballistic flight (`+5.3 cm` apex at `t = 0.474 s`; strings lift 2-4 cm off clavicles!)
 *   0.58..0.73 s : landing impact & soft knee absorption (`-1.8 cm -> 0`)
 *   0.73..1.35 s : quiet upright standing while strings glide smoothly into true 1g gravitational valleys
 */
export function jumpTrajectoryAt(t) {
  const g = 9.81;
  const tPrep = 0.12;
  const tCrouch = 0.25;
  const tTakeoff = 0.38;
  const v0 = 0.94; // ~4.5 cm vertical hop: lifts strings cleanly 2.5-4.5 cm in freefall without chin-level tangling
  const tAir = (2 * v0) / g; // ~0.192 s -> lands at ~0.572 s
  const tLand = tTakeoff + tAir;
  const tRecover = tLand + 0.15;

  if (t <= tPrep) return { y: 0, vy: 0, crouch: 0, phase: 'pre_jump' };

  if (t < tCrouch) {
    const dtC = tCrouch - tPrep;
    const u = (t - tPrep) / dtC;
    const y = -0.011 * (1 - Math.cos(Math.PI * u));
    const vy = (-0.011 * Math.PI / dtC) * Math.sin(Math.PI * u);
    return { y, vy, crouch: -y / 0.022, phase: 'crouch' };
  }

  if (t < tTakeoff) {
    const dtPush = tTakeoff - tCrouch;
    const u = (t - tCrouch) / dtPush;
    const y0 = -0.022;
    const h00 = 2 * u * u * u - 3 * u * u + 1;
    const y = h00 * y0 + (u * u * u - u * u) * dtPush * v0;
    const vy = ((6 * u * u - 6 * u) / dtPush) * y0 + (3 * u * u - 2 * u) * v0;
    return { y, vy, crouch: clamp(-y / 0.022, 0, 1), phase: 'launch' };
  }

  if (t < tLand) {
    const tau = t - tTakeoff;
    const y = v0 * tau - 0.5 * g * tau * tau;
    const vy = v0 - g * tau;
    return { y, vy, crouch: 0, phase: 'airborne' };
  }

  if (t < tRecover) {
    const dtRec = tRecover - tLand;
    const u = (t - tLand) / dtRec;
    const vIn = -v0 * 0.38;
    const y = (u * u * u - 2 * u * u + u) * dtRec * vIn;
    const vy = (3 * u * u - 4 * u + 1) * vIn;
    return { y, vy, crouch: clamp(-y / 0.016, 0, 1), phase: 'landing' };
  }

  return { y: 0, vy: 0, crouch: 0, phase: 'settled' };
}

/**
 * Spatial-hashed 3D triangle surface collider built from the character's sculpted
 * neck/shoulder/clavicle/chest skin AND active upper-body clothing (`top` / `inner`).
 * Uses tight 9 mm cells and excludes dense face micro-triangles above the chin for sub-ms queries.
 */
export function buildNeckChestCollider(people, character, { pad = 0.008, cell = 0.009 } = {}) {
  const { rig, faces, paint } = people;
  const P = character.rest.positions;
  const N = character.rest.normals;
  const c = character.coords;
  const s = c.s;
  const chinY = character.host.landmarks.chinY;
  const yMin = c.collarY - 0.30 * s;
  const yMax = chinY + 0.006 * s;
  const xMax = 0.165 * s;

  const armBones = new Set();
  rig.names.forEach((n, idx) => {
    if (/Forearm|Hand|elbow|finger|thumb|index|middle|ring|pinky/i.test(n)) armBones.add(idx);
  });

  const triPos = [];
  const triNrm = [];
  const neckSkinVerts = [];

  for (let v = 0; v < rig.vertices; v++) {
    if (paint[v * 3 + 2] > 0) continue;
    const x = P[v * 3], y = P[v * 3 + 1];
    if (y >= yMin && y <= yMax && Math.abs(x) <= xMax) {
      neckSkinVerts.push(v);
    }
  }

  for (let f = 0; f < faces.length; f += 3) {
    const a = faces[f], b = faces[f + 1], d = faces[f + 2];
    if (paint[a * 3 + 2] > 0 || paint[b * 3 + 2] > 0 || paint[d * 3 + 2] > 0) continue;
    const ay = P[a * 3 + 1], by = P[b * 3 + 1], dy = P[d * 3 + 1];
    if (Math.max(ay, by, dy) < yMin || Math.min(ay, by, dy) > yMax) continue;
    const ax = P[a * 3], bx = P[b * 3], dx = P[d * 3];
    if (Math.min(Math.abs(ax), Math.abs(bx), Math.abs(dx)) > xMax) continue;
    let armW = 0;
    for (let k = 0; k < 4; k++) if (armBones.has(rig.skinIndex[a * 4 + k])) armW += rig.skinWeight[a * 4 + k];
    if (armW > 0.5) continue;

    triPos.push(
      ax, ay, P[a * 3 + 2],
      bx, by, P[b * 3 + 2],
      dx, dy, P[d * 3 + 2],
    );
    triNrm.push(
      N[a * 3], N[a * 3 + 1], N[a * 3 + 2],
      N[b * 3], N[b * 3 + 1], N[b * 3 + 2],
      N[d * 3], N[d * 3 + 1], N[d * 3 + 2],
    );
  }

  const neckZ = c.neckZ;
  for (const g of character.garments ?? []) {
    if (g.name !== 'top' && g.name !== 'inner') continue;
    const gp = g.geometry?.getAttribute('position')?.array;
    if (!gp) continue;
    const gi = g.geometry.index?.array;
    const gn = g.geometry.getAttribute('normal')?.array ?? computeNormals(gp, gi);
    const triCount = gi ? gi.length : gp.length / 3;

    for (let f = 0; f < triCount; f += 3) {
      const a = gi ? gi[f] : f;
      const b = gi ? gi[f + 1] : f + 1;
      const d = gi ? gi[f + 2] : f + 2;
      const ay = gp[a * 3 + 1], by = gp[b * 3 + 1], dy = gp[d * 3 + 1];
      if (Math.max(ay, by, dy) < yMin || Math.min(ay, by, dy) > yMax) continue;
      const ax = gp[a * 3], bx = gp[b * 3], dx = gp[d * 3];
      if (Math.min(Math.abs(ax), Math.abs(bx), Math.abs(dx)) > xMax) continue;
      const az = gp[a * 3 + 2], bz = gp[b * 3 + 2], dz = gp[d * 3 + 2];

      const mx = (ax + bx + dx) / 3;
      const mz = (az + bz + dz) / 3 - neckZ;
      let nax = gn[a * 3], nay = gn[a * 3 + 1], naz = gn[a * 3 + 2];
      let nbx = gn[b * 3], nby = gn[b * 3 + 1], nbz = gn[b * 3 + 2];
      let ndx = gn[d * 3], ndy = gn[d * 3 + 1], ndz = gn[d * 3 + 2];
      if ((nax + nbx + ndx) * mx + (naz + nbz + ndz) * mz < 0) {
        nax = -nax; nay = -nay; naz = -naz;
        nbx = -nbx; nby = -nby; nbz = -nbz;
        ndx = -ndx; ndy = -ndy; ndz = -ndz;
      }

      triPos.push(ax, ay, az, bx, by, bz, dx, dy, dz);
      triNrm.push(nax, nay, naz, nbx, nby, nbz, ndx, ndy, ndz);
    }
  }

  const nTris = triPos.length / 9;
  const TP = new Float32Array(triPos);
  const TN = new Float32Array(triNrm);

  const tableSize = 1 << 16;
  const mask = tableSize - 1;
  const cellSize = Math.max(cell, pad * 1.35);
  const invCell = 1 / cellSize;
  const hash = (ix, iy, iz) => ((Math.imul(ix, 73856093) ^ Math.imul(iy, 19349663) ^ Math.imul(zHash(iz), 83492791)) >>> 0) & mask;
  function zHash(iz) { return iz; }

  const counts = new Int32Array(tableSize);
  for (let t = 0; t < nTris; t++) {
    const o = t * 9;
    const x0 = Math.floor((Math.min(TP[o], TP[o + 3], TP[o + 6]) - pad) * invCell);
    const x1 = Math.floor((Math.max(TP[o], TP[o + 3], TP[o + 6]) + pad) * invCell);
    const y0 = Math.floor((Math.min(TP[o + 1], TP[o + 4], TP[o + 7]) - pad) * invCell);
    const y1 = Math.floor((Math.max(TP[o + 1], TP[o + 4], TP[o + 7]) + pad) * invCell);
    const z0 = Math.floor((Math.min(TP[o + 2], TP[o + 5], TP[o + 8]) - pad) * invCell);
    const z1 = Math.floor((Math.max(TP[o + 2], TP[o + 5], TP[o + 8]) + pad) * invCell);
    for (let ix = x0; ix <= x1; ix++) {
      for (let iy = y0; iy <= y1; iy++) {
        for (let iz = z0; iz <= z1; iz++) {
          counts[hash(ix, iy, iz)]++;
        }
      }
    }
  }

  const start = new Int32Array(tableSize + 1);
  for (let h = 0; h < tableSize; h++) start[h + 1] = start[h] + counts[h];
  const items = new Int32Array(start[tableSize]);
  const cursor = new Int32Array(start.subarray(0, tableSize));

  for (let t = 0; t < nTris; t++) {
    const o = t * 9;
    const x0 = Math.floor((Math.min(TP[o], TP[o + 3], TP[o + 6]) - pad) * invCell);
    const x1 = Math.floor((Math.max(TP[o], TP[o + 3], TP[o + 6]) + pad) * invCell);
    const y0 = Math.floor((Math.min(TP[o + 1], TP[o + 4], TP[o + 7]) - pad) * invCell);
    const y1 = Math.floor((Math.max(TP[o + 1], TP[o + 4], TP[o + 7]) + pad) * invCell);
    const z0 = Math.floor((Math.min(TP[o + 2], TP[o + 5], TP[o + 8]) - pad) * invCell);
    const z1 = Math.floor((Math.max(TP[o + 2], TP[o + 5], TP[o + 8]) + pad) * invCell);
    for (let ix = x0; ix <= x1; ix++) {
      for (let iy = y0; iy <= y1; iy++) {
        for (let iz = z0; iz <= z1; iz++) {
          items[cursor[hash(ix, iy, iz)]++] = t;
        }
      }
    }
  }

  const _cp = new Float64Array(6);

  function queryLocal(lx, ly, lz, out) {
    const h = hash(Math.floor(lx * invCell), Math.floor(ly * invCell), Math.floor(lz * invCell));
    const sIdx = start[h], eIdx = start[h + 1];
    if (sIdx === eIdx) return false;

    let bestDistSq = pad * pad;
    let bestT = -1;
    let bqx = 0, bqy = 0, bqz = 0, bw0 = 0, bw1 = 0, bw2 = 0;

    for (let k = sIdx; k < eIdx; k++) {
      const t = items[k];
      const o = t * 9;
      closestPointOnTriangle(
        lx, ly, lz,
        TP[o], TP[o + 1], TP[o + 2],
        TP[o + 3], TP[o + 4], TP[o + 5],
        TP[o + 6], TP[o + 7], TP[o + 8],
        _cp,
      );
      const dx = lx - _cp[0], dy = ly - _cp[1], dz = lz - _cp[2];
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < bestDistSq) {
        bestDistSq = d2;
        bestT = t;
        bqx = _cp[0]; bqy = _cp[1]; bqz = _cp[2];
        bw0 = _cp[3]; bw1 = _cp[4]; bw2 = _cp[5];
      }
    }

    if (bestT < 0) return false;
    const o = bestT * 9;
    let nx = TN[o] * bw0 + TN[o + 3] * bw1 + TN[o + 6] * bw2;
    let ny = TN[o + 1] * bw0 + TN[o + 4] * bw1 + TN[o + 7] * bw2;
    let nz = TN[o + 2] * bw0 + TN[o + 5] * bw1 + TN[o + 8] * bw2;
    const nl = hypot3(nx, ny, nz) || 1;
    nx /= nl; ny /= nl; nz /= nl;

    const ex = lx - bqx, ey = ly - bqy, ez = lz - bqz;
    const dist = Math.sqrt(bestDistSq);
    const sign = (ex * nx + ey * ny + ez * nz) >= 0 ? 1 : -1;
    if (sign > 0 && dist > 1e-5) {
      const blend = clamp(dist / 0.0035, 0, 1);
      nx = nx * (1 - blend) + (ex / dist) * blend;
      ny = ny * (1 - blend) + (ey / dist) * blend;
      nz = nz * (1 - blend) + (ez / dist) * blend;
      const l2 = hypot3(nx, ny, nz) || 1;
      nx /= l2; ny /= l2; nz /= l2;
    }

    out[0] = bqx; out[1] = bqy; out[2] = bqz;
    out[3] = nx; out[4] = ny; out[5] = nz;
    out[6] = sign * dist;
    return true;
  }

  function nearestNeckSkinVertex(x, y, z) {
    let bestV = rig.landmarks.chin;
    let bestD = Infinity;
    for (let k = 0; k < neckSkinVerts.length; k++) {
      const v = neckSkinVerts[k];
      const dx = P[v * 3] - x, dy = P[v * 3 + 1] - y, dz = P[v * 3 + 2] - z;
      const d = dx * dx + dy * dy + dz * dz;
      if (d < bestD) { bestD = d; bestV = v; }
    }
    return bestV;
  }

  return { triangleCount: nTris, queryLocal, nearestNeckSkinVertex, neckSkinVerts };
}

/** Resolve physical total loop length `L` (metres) for a necklace style & drop setting. */
export function resolveNecklaceLength(character, { style = 'pendant', drop = 'medium', length = null } = {}) {
  const s = character.coords.s;
  const neckGirth = character.person?.tape?.neck_girth ?? (2 * Math.PI * character.coords.neckR);
  if (typeof length === 'number' && Number.isFinite(length)) {
    return Math.max(neckGirth + 0.020 * s, length);
  }
  if (style === 'choker') {
    return neckGirth + 0.028 * s;
  }
  if (typeof drop === 'number' && Number.isFinite(drop)) {
    return neckGirth + Math.max(0.05, 2.35 * drop) * s;
  }
  const extra = {
    collar: 0.048,
    short: 0.095,  // ~42-46 cm princess length
    medium: 0.165, // ~49-53 cm classic length
    long: 0.255,   // ~58-63 cm matinee length
  }[drop] ?? (style === 'pearls' ? 0.125 : 0.165);
  return neckGirth + extra * s;
}

/**
 * Create a live 1D NeDO closed-loop string simulator around the character's neck.
 *
 * Node `0` is at the anterior (+Z) apex (carrying extra pendant mass when `style === 'pendant'`),
 * `N/4` is on the left (+X) neck, `N/2` is at the posterior (-Z) nape, and `3N/4` is on the right (-X) neck.
 */
export function createNecklaceStringSim(people, character, {
  nodes = 60,
  style = 'pendant',
  drop = 'medium',
  length = null,
  clearance = 0.0020,
  collider = null,
  dt = 1 / 120,
  pendantMassRatio = null,
  wind = null,
} = {}) {
  const col = collider ?? buildNeckChestCollider(people, character);
  const c = character.coords;
  const L = character.host.landmarks;
  const s = c.s;
  const N = nodes;
  const totalLength = resolveNecklaceLength(character, { style, drop, length });
  const hRest = totalLength / N;

  const R0 = totalLength / TAU;
  const rNeckX = c.neckR + 0.012 * s; // hug neck column laterally so loop starts inside open shirt/polo collars
  const extraSlack = Math.max(0.016 * s, totalLength - TAU * rNeckX);
  const yNape = Math.min(L.chinY - 0.055 * L.H, c.collarY + 0.032 * s);
  const frontDip = Math.min(0.145 * s, 0.018 * s + extraSlack * 0.36);
  const frontReach = rNeckX + extraSlack * 0.34;
  const zBack = c.neckZ - (c.neckR + 0.013 * s);

  const x = new Float64Array(N * 3);
  const v = new Float64Array(N * 3);
  const prevV = new Float64Array(N * 3);
  const inert = new Float64Array(N * 3);
  const cand = new Float64Array(N * 3);

  const qOut = new Float64Array(7);
  // Build smooth teardrop loop around neck (back half = snug neck arc, front half = forward/downward chest drop)
  // then resample to uniform arc-length so every link starts near `hRest` before physics begins.
  const seedPts = [];
  const M = N * 4;
  for (let k = 0; k < M; k++) {
    const th = (TAU * k) / M; // th = 0 is anterior apex (+Z), th = pi is posterior nape (-Z)
    const frontFactor = Math.pow(0.5 * (1 + Math.cos(th)), 1.35);
    const px = Math.sin(th) * (rNeckX + 0.006 * s * frontFactor);
    const py = yNape - frontDip * frontFactor;
    const pz = zBack + (0.5 * (1 + Math.cos(th))) * (rNeckX + frontReach);
    seedPts.push([px, py, pz]);
  }
  const cum = new Float64Array(M + 1);
  for (let k = 0; k < M; k++) {
    const a = seedPts[k], b = seedPts[(k + 1) % M];
    cum[k + 1] = cum[k] + hypot3(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
  }
  const seedPerim = cum[M] || 1;
  let segCursor = 0;
  for (let i = 0; i < N; i++) {
    const targetS = (i / N) * seedPerim;
    while (segCursor < M - 1 && cum[segCursor + 1] < targetS) segCursor++;
    const segLen = Math.max(1e-9, cum[segCursor + 1] - cum[segCursor]);
    const alpha = clamp((targetS - cum[segCursor]) / segLen, 0, 1);
    const a = seedPts[segCursor], b = seedPts[(segCursor + 1) % M];
    let px = a[0] + (b[0] - a[0]) * alpha;
    let py = a[1] + (b[1] - a[1]) * alpha;
    let pz = a[2] + (b[2] - a[2]) * alpha;

    if (col.queryLocal(px, py, pz, qOut) && qOut[6] < clearance + 0.003) {
      const push = (clearance + 0.003) - qOut[6];
      px += qOut[3] * push;
      py += qOut[4] * push;
      pz += qOut[5] * push;
    }
    x[i * 3] = px;
    x[i * 3 + 1] = py;
    x[i * 3 + 2] = pz;
  }

  const edges = new Int32Array(N * 2);
  for (let i = 0; i < N; i++) {
    edges[i * 2] = i;
    edges[i * 2 + 1] = (i + 1) % N;
  }
  const graph = buildStringGraph(edges, N);
  const pinned = new Uint8Array(N);

  const lineDensity = 0.040;
  const baseMass = lineDensity * hRest;
  const mass = new Float64Array(N).fill(baseMass);
  const pRatio = pendantMassRatio ?? (style === 'pendant' ? 5.5 : 0.0);
  if (pRatio > 0) {
    mass[0] += baseMass * pRatio * 0.72;
    mass[1] += baseMass * pRatio * 0.14;
    mass[N - 1] += baseMass * pRatio * 0.14;
  }

  const ks = 28.0;
  const kb = style === 'choker' ? 0.11 : style === 'pearls' ? 0.055 : 0.034;
  const contactRadius = clearance + 0.0018;
  const contactK = 2600.0;
  const friction = style === 'choker' ? 0.14 : 0.045; // polished metal/silk slides smoothly into gravity minimum
  const gravity = 9.81;

  const grad32 = new Float32Array(N * 3);
  const rawGrad32 = new Float32Array(N * 3);
  const upd32 = new Float32Array(N * 3);
  const nextLogScale = new Float32Array(3);
  const history = {
    lastGradient: new Float32Array(N * 3),
    lastUpdate: new Float32Array(N * 3),
    logScale: new Float32Array([Math.log(2e-4), Math.log(2e-4), Math.log(2e-4)]),
  };

  const hasContact = new Uint8Array(N);
  const cp = new Float64Array(N * 3);
  const cn = new Float64Array(N * 3);
  const windBuf = new Float64Array(N * 3);
  const windTmp = [0, 0, 0];

  const rodCore = new ClosedRodStep({
    nodes: N,
    mass,
    hRest,
    ks,
    kb,
    gravity,
    contactRadius,
    contactK,
    friction,
    aero: 0.35,
  });

  let bodyY = 0;
  let prevBodyY = 0;
  let simTime = 0;
  let windFn = wind;

  function detectContacts(posArr, curBodyY) {
    for (let i = 0; i < N; i++) {
      const i3 = i * 3;
      if (col.queryLocal(posArr[i3], posArr[i3 + 1] - curBodyY, posArr[i3 + 2], qOut)) {
        hasContact[i] = 1;
        cp[i3] = qOut[0];
        cp[i3 + 1] = qOut[1] + curBodyY;
        cp[i3 + 2] = qOut[2];
        cn[i3] = qOut[3];
        cn[i3 + 1] = qOut[4];
        cn[i3 + 2] = qOut[5];
      } else {
        hasContact[i] = 0;
      }
    }
  }

  function projectHalfSpaces(posArr, minGap = clearance * 0.92) {
    for (let i = 0; i < N; i++) {
      if (!hasContact[i]) continue;
      const i3 = i * 3;
      const nx = cn[i3], ny = cn[i3 + 1], nz = cn[i3 + 2];
      const gap = (posArr[i3] - cp[i3]) * nx + (posArr[i3 + 1] - cp[i3 + 1]) * ny + (posArr[i3 + 2] - cp[i3 + 2]) * nz;
      if (gap < minGap) {
        const push = minGap - gap;
        posArr[i3] += nx * push;
        posArr[i3 + 1] += ny * push;
        posArr[i3 + 2] += nz * push;
      }
    }
  }

  function projectClearance(posArr, curBodyY, minGap = clearance * 0.90) {
    for (let i = 0; i < N; i++) {
      const i3 = i * 3;
      if (col.queryLocal(posArr[i3], posArr[i3 + 1] - curBodyY, posArr[i3 + 2], qOut)) {
        if (qOut[6] < minGap) {
          const push = minGap - qOut[6];
          posArr[i3] += qOut[3] * push;
          posArr[i3 + 1] += qOut[4] * push;
          posArr[i3 + 2] += qOut[5] * push;
        }
      }
    }
  }

  function sampleWind(posArr, activeWind) {
    if (!activeWind) return null;
    const isField = typeof activeWind.sample === 'function';
    for (let i = 0; i < N; i++) {
      const i3 = i * 3;
      const w = isField
        ? activeWind.sample(posArr[i3], posArr[i3 + 1], posArr[i3 + 2], simTime, windTmp)
        : activeWind(posArr[i3], posArr[i3 + 1], posArr[i3 + 2], simTime);
      windBuf[i3] = w ? w[0] : 0;
      windBuf[i3 + 1] = w ? w[1] : 0;
      windBuf[i3 + 2] = w ? w[2] : 0;
    }
    return windBuf;
  }

  function evaluateGradient(posArr, dyBody, eps, invDt2, gradOut, includeContacts = true, windVel = null) {
    rodCore.evaluateGradient(posArr, x, inert, hasContact, cp, cn, dyBody, eps, invDt2, gradOut, includeContacts, windVel, dt);
  }

  function sweepVbd(posArr, dyBody, eps, invDt2, reverse, windVel = null) {
    rodCore.sweepVbd(posArr, x, inert, hasContact, cp, cn, dyBody, eps, invDt2, reverse, windVel, dt);
  }

  /** Fast symmetric inextensible link-length projection keeping total string perimeter exact on sharp collar slits. */
  function projectLinkLengths(posArr) {
    const maxStretch = hRest * 1.008;
    for (let pass = 0; pass < 4; pass++) {
      for (let k = 0; k < N; k++) {
        const i = (pass & 1) ? (N - 1 - k) : k;
        const j = (i + 1) % N;
        const i3 = i * 3, j3 = j * 3;
        const ex = posArr[j3] - posArr[i3];
        const ey = posArr[j3 + 1] - posArr[i3 + 1];
        const ez = posArr[j3 + 2] - posArr[i3 + 2];
        const len = hypot3(ex, ey, ez);
        if (len > maxStretch) {
          const corr = 0.5 * (len - maxStretch) / len;
          const wi = mass[j] / (mass[i] + mass[j]);
          const wj = 1 - wi;
          posArr[i3] += ex * corr * 2 * wi;
          posArr[i3 + 1] += ey * corr * 2 * wi;
          posArr[i3 + 2] += ez * corr * 2 * wi;
          posArr[j3] -= ex * corr * 2 * wj;
          posArr[j3 + 1] -= ey * corr * 2 * wj;
          posArr[j3 + 2] -= ez * corr * 2 * wj;
        }
      }
      projectHalfSpaces(posArr);
    }
  }

  function step({ nextBodyY = 0, dampingRate = 0.45, solver = 'auto', nedoIterations = 1, vbdPolish = 12, wind: stepWind = undefined } = {}) {
    if (stepWind !== undefined) windFn = stepWind;
    prevBodyY = bodyY;
    bodyY = nextBodyY;
    const dyBody = bodyY - prevBodyY;
    const invDt = 1.0 / dt;
    const invDt2 = invDt * invDt;
    const eps = 0.008 * dt;
    const damp = Math.exp(-dampingRate * dt);
    const gravStep = gravity * dt * dt;

    for (let i = 0; i < N; i++) {
      const i3 = i * 3;
      const ix = x[i3] + dt * damp * v[i3];
      const iy = x[i3 + 1] + dt * damp * v[i3 + 1];
      const iz = x[i3 + 2] + dt * damp * v[i3 + 2];
      inert[i3] = ix; inert[i3 + 1] = iy; inert[i3 + 2] = iz;
      let dy = (prevV[i3 + 1] - v[i3 + 1]) * dt;
      if (dy < 0) dy = 0; else if (dy > gravStep) dy = gravStep;
      cand[i3] = ix;
      cand[i3 + 1] = iy - dy;
      cand[i3 + 2] = iz;
    }

    detectContacts(cand, bodyY);
    projectHalfSpaces(cand);
    const windVel = sampleWind(cand, windFn);

    const net = _cachedNedoNetwork;
    const useNedo = (solver === 'nedo' || (solver === 'auto' && net !== null)) && net !== null;

    if (useNedo) {
      for (let it = 0; it < nedoIterations; it++) {
        // Evaluate full physical incremental-potential gradient (inertia + gravity + tension + bending + contact)
        // for the pretrained 12-layer NeDO GNN global preconditioner, subtract any rigid lateral MLP bias drift,
        // then polish local contact & inextensibility with 12 analytical 3x3 Hessian VBD sweeps + Planar-DAT.
        evaluateGradient(cand, dyBody, eps, invDt2, grad32, true, windVel);
        net.forward(grad32, history, pinned, graph, upd32, rawGrad32, nextLogScale);
        let meanUx = 0;
        for (let i = 0; i < N; i++) meanUx += upd32[i * 3];
        meanUx /= N;
        for (let i = 0; i < N; i++) {
          const i3 = i * 3;
          let ux = upd32[i3] - meanUx, uy = upd32[i3 + 1], uz = upd32[i3 + 2];
          const ul = hypot3(ux, uy, uz);
          if (ul > 0.0008) { const sU = 0.0008 / ul; ux *= sU; uy *= sU; uz *= sU; }
          upd32[i3] = ux;
          cand[i3] += ux;
          cand[i3 + 1] += uy;
          cand[i3 + 2] += uz;
        }
        projectHalfSpaces(cand);
        for (let i = 0; i < N * 3; i++) {
          history.lastUpdate[i] = upd32[i];
          history.lastGradient[i] = rawGrad32[i];
        }
        const maxLog = Math.log(0.0008);
        history.logScale[0] = Math.min(maxLog, nextLogScale[0]);
        history.logScale[1] = Math.min(maxLog, nextLogScale[1]);
        history.logScale[2] = Math.min(maxLog, nextLogScale[2]);
      }
      for (let k = 0; k < vbdPolish; k++) {
        sweepVbd(cand, dyBody, eps, invDt2, (k & 1) === 1, windVel);
        projectHalfSpaces(cand);
      }
      projectLinkLengths(cand);
    } else {
      for (let it = 0; it < 16; it++) {
        sweepVbd(cand, dyBody, eps, invDt2, (it & 1) === 1, windVel);
        projectHalfSpaces(cand);
      }
      projectLinkLengths(cand);
    }

    projectClearance(cand, bodyY);

    const vyBody = dyBody * invDt;
    const maxRelUp = vyBody + 0.42; // cap excess normal-slope kick so light chains lift 2.5-4.5 cm without flying over the chin
    for (let i = 0; i < N; i++) {
      const i3 = i * 3;
      prevV[i3] = v[i3];
      prevV[i3 + 1] = v[i3 + 1];
      prevV[i3 + 2] = v[i3 + 2];
      v[i3] = (cand[i3] - x[i3]) * invDt;
      let vy = (cand[i3 + 1] - x[i3 + 1]) * invDt;
      if (vy > maxRelUp) {
        vy = maxRelUp;
        cand[i3 + 1] = x[i3 + 1] + vy * dt;
      }
      v[i3 + 1] = vy;
      v[i3 + 2] = (cand[i3 + 2] - x[i3 + 2]) * invDt;
      x[i3] = cand[i3];
      x[i3 + 1] = cand[i3 + 1];
      x[i3 + 2] = cand[i3 + 2];
    }
    simTime += dt;
  }

  function localPoints() {
    const pts = [];
    for (let i = 0; i < N; i++) {
      pts.push([x[i * 3], x[i * 3 + 1] - bodyY, x[i * 3 + 2]]);
    }
    return pts;
  }

  function stats() {
    let perim = 0, maxSegStrain = 0, minGap = Infinity, maxSpeed = 0;
    for (let i = 0; i < N; i++) {
      const j = (i + 1) % N;
      const seg = hypot3(x[j * 3] - x[i * 3], x[j * 3 + 1] - x[i * 3 + 1], x[j * 3 + 2] - x[i * 3 + 2]);
      perim += seg;
      maxSegStrain = Math.max(maxSegStrain, Math.abs(seg / hRest - 1));
      const sp = hypot3(v[i * 3], v[i * 3 + 1], v[i * 3 + 2]);
      if (sp > maxSpeed) maxSpeed = sp;
      if (col.queryLocal(x[i * 3], x[i * 3 + 1] - bodyY, x[i * 3 + 2], qOut)) {
        if (qOut[6] < minGap) minGap = qOut[6];
      }
    }
    return {
      time: simTime,
      bodyY,
      targetLength: totalLength,
      actualLength: perim,
      lengthErrorPct: ((perim / totalLength) - 1) * 100,
      maxSegStrainPct: maxSegStrain * 100,
      minGapMm: Number.isFinite(minGap) ? minGap * 1000 : 99,
      maxSpeedMps: maxSpeed,
      usedNedoGnn: _cachedNedoNetwork !== null,
    };
  }

  return {
    nodes: N,
    dt,
    totalLength,
    hRest,
    positions: x,
    velocities: v,
    collider: col,
    rodCore,
    get wind() { return windFn; },
    set wind(f) { windFn = f; },
    step,
    localPoints,
    stats,
  };
}

/**
 * Simulate the character jumping & settling under gravity to find the natural resting path of a necklace string.
 */
export function drapeNecklaceNedoString(people, character, {
  style = 'pendant',
  drop = 'medium',
  length = null,
  clearance = 0.0020,
  nodes = 60,
  duration = 1.35,
  dt = 1 / 90,
  jump = true,
  solver = 'auto',
  collider = null,
  captureTimes = null,
} = {}) {
  const { rig } = people;
  const col = collider ?? buildNeckChestCollider(people, character);
  const sim = createNecklaceStringSim(people, character, {
    nodes,
    style,
    drop,
    length,
    clearance,
    collider: col,
    dt,
  });

  const snapshots = [];
  const capQueue = captureTimes ? [...captureTimes].sort((a, b) => a - b) : [];
  const totalSteps = Math.round(duration / dt);

  if (capQueue.length && capQueue[0] <= 1e-6) {
    capQueue.shift();
    snapshots.push({ t: 0, jump: jumpTrajectoryAt(0), pts: sim.localPoints(), stats: sim.stats() });
  }

  for (let s = 1; s <= totalSteps; s++) {
    const t = s * dt;
    const jt = jump ? jumpTrajectoryAt(t) : { y: 0, vy: 0, crouch: 0, phase: 'static' };
    // Moderate air drag (1.45/s) during jump flight prevents chaotic tangling; strong damping (8.5/s)
    // and exact zero-bias 3x3 Hessian VBD after touchdown relax the string to true ∇E = 0 equilibrium.
    const isSettling = !jump || jt.phase === 'settled';
    const dampingRate = isSettling ? 8.5 : 1.45;
    const stepSolver = isSettling ? 'vbd' : solver;
    sim.step({ nextBodyY: jt.y, dampingRate, solver: stepSolver });
    while (capQueue.length && t >= capQueue[0] - 0.5 * dt) {
      const tc = capQueue.shift();
      snapshots.push({ t: tc, jump: jt, pts: sim.localPoints(), stats: sim.stats() });
    }
  }

  const rawPts = sim.localPoints();
  const qOut = new Float64Array(7);
  const neckZ = character.coords.neckZ;

  // Light arc-length & curvature relaxation on final settled loop while strictly preserving skin/cloth clearance
  // (removes micro-facet polygon kinks without altering the gravity-settled macroscopic catenary / V-shape)
  const Npts = rawPts.length;
  const keepApex = style === 'pendant';
  let rawApex = 0, bestFront = Infinity;
  for (let i = 0; i < Npts; i++) {
    if (rawPts[i][2] < neckZ) continue;
    const sc = rawPts[i][1] + Math.abs(rawPts[i][0]) * 0.18;
    if (sc < bestFront) { bestFront = sc; rawApex = i; }
  }
  for (let pass = 0; pass < 3; pass++) {
    const prev = rawPts.map((p) => [p[0], p[1], p[2]]);
    for (let i = 0; i < Npts; i++) {
      const wSelf = (keepApex && i === rawApex) ? 0.78 : 0.56;
      const wSide = 0.5 * (1 - wSelf);
      const pm = prev[(i - 1 + Npts) % Npts];
      const p0 = prev[i];
      const pp = prev[(i + 1) % Npts];
      let nx = wSide * pm[0] + wSelf * p0[0] + wSide * pp[0];
      let ny = wSide * pm[1] + wSelf * p0[1] + wSide * pp[1];
      let nz = wSide * pm[2] + wSelf * p0[2] + wSide * pp[2];
      if (col.queryLocal(nx, ny, nz, qOut) && qOut[6] < clearance * 0.92) {
        const push = clearance * 0.92 - qOut[6];
        nx += qOut[3] * push;
        ny += qOut[4] * push;
        nz += qOut[5] * push;
      }
      rawPts[i][0] = nx;
      rawPts[i][1] = ny;
      rawPts[i][2] = nz;
    }
  }

  // Re-find lowest anterior apex and cyclically rotate `pts` so index 0 is ALWAYS front apex & N/2 is nape clasp!
  let rotIdx = 0;
  let lowestFrontScore = Infinity;
  for (let i = 0; i < Npts; i++) {
    if (rawPts[i][2] < neckZ) continue;
    const score = rawPts[i][1] + Math.abs(rawPts[i][0]) * 0.18;
    if (score < lowestFrontScore) {
      lowestFrontScore = score;
      rotIdx = i;
    }
  }
  const pts = Array.from({ length: Npts }, (_, k) => rawPts[(rotIdx + k) % Npts]);

  const normals = pts.map((p) => {
    if (col.queryLocal(p[0], p[1], p[2], qOut)) {
      return [qOut[3], qOut[4], qOut[5]];
    }
    const dx = p[0], dz = p[2] - neckZ;
    const l = hypot3(dx, 0.15, dz) || 1;
    return [dx / l, 0.15 / l, dz / l];
  });

  const apexIdx = 0;

  const skinWeightsOf = (v) => {
    const pairs = [];
    for (let k = 0; k < 4; k++) {
      const w = rig.skinWeight[v * 4 + k];
      if (w > 1e-4) pairs.push([rig.skinIndex[v * 4 + k], w]);
    }
    return pairs.length ? pairs : [[BONE.Bip01_Neck, 1]];
  };

  const weightAt = (p) => skinWeightsOf(col.nearestNeckSkinVertex(p[0], p[1], p[2]));
  const apexPt = pts[apexIdx];
  const apexNormal = normals[apexIdx];
  const apexAnchorV = col.nearestNeckSkinVertex(apexPt[0], apexPt[1], apexPt[2]);

  return {
    pts,
    normals,
    apexIdx,
    apexPt,
    apexNormal,
    apexWeights: skinWeightsOf(apexAnchorV),
    apexAnchorV,
    weightAt,
    snapshots,
    stats: sim.stats(),
  };
}
