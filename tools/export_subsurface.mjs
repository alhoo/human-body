// Bake a compact 508 KB per-vertex subsurface anatomy lookup (`experiments/human-body/model/subsurface.bin`)
// directly from the Phase 3 BodyParts3D + GNM `anatomy-female` and `anatomy-male` models.
//
// Format: magic "HBS1" (4B) + uint32 vertices (32520) + 2 blocks (female, male) of 32520 * 8 bytes:
//   byte 0: dermis Tenth-mm (uint8, e.g. 15 = 1.5 mm regional dermis from anatomy.dermis[skinRegion])
//   byte 1: fatLean Half-mm (uint8, subcutaneous fat depth at BMI 20.5 in 0.5 mm units, 0..127.5 mm)
//   byte 2: fatGain Half-mm (uint8, extra subcutaneous fat depth added from BMI 20.5 -> BMI 32.5, 0.5 mm units)
//   byte 3: deepTissueCode  (uint8: 0 = skeletal muscle, 1..100 = muscle->tendon blend %, 200 = bone, 210 = cartilage, 220 = fibro-adipose)
//   byte 4..6: fibreDir xyz (int8[3], unit 3D anatomical muscle/tendon fibre axis in rest pose * 127)
//   byte 7: tissueId        (uint8, raw index into anatomy.tissues for diagnostics/inspection)

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as THREE from 'three';
import { people } from '../../experiments/human-body/node.mjs';
import { DNA_DIMENSIONS, GENE, decodePerson } from '../../experiments/human-body/dna.js';
import { fitAnatomy, parseAnatomy } from '../../experiments/human-body/anatomy.js';
import { computeNormals } from '../../experiments/character-generator/geometry.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const modelDir = path.resolve(here, '../../experiments/human-body/model');
const V = people.rig.vertices; // 32520

function loadSexAnatomy(sex) {
  const json = JSON.parse(fs.readFileSync(path.join(modelDir, `anatomy-${sex}.json`), 'utf8'));
  const buf = fs.readFileSync(path.join(modelDir, `anatomy-${sex}.bin`));
  return parseAnatomy(json, buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
}

/** Compute PCA principal 3D fibre axis & longitudinal extent for every muscle tissue (left/right separated). */
function computeMuscleFibreFrames(anatomy, positions) {
  const groups = new Map();
  for (let i = 0; i < anatomy.surface.length; i++) {
    const t = anatomy.surface[i];
    const p = anatomy.sides[t * 2], q = anatomy.sides[t * 2 + 1];
    const tid = p || q;
    const info = anatomy.tissues[tid];
    if (!info || info.layer !== 'muscle') continue;
    const ia = anatomy.index[t * 3], ib = anatomy.index[t * 3 + 1], ic = anatomy.index[t * 3 + 2];
    const mx = (positions[ia * 3] + positions[ib * 3] + positions[ic * 3]) / 3;
    const key = tid * 2 + (mx >= 0 ? 1 : 0);
    let list = groups.get(key);
    if (!list) { list = []; groups.set(key, list); }
    list.push(ia, ib, ic);
  }

  const frames = new Map();
  for (const [key, verts] of groups.entries()) {
    const uniq = [...new Set(verts)];
    if (uniq.length < 4) continue;
    let cx = 0, cy = 0, cz = 0;
    for (const v of uniq) {
      cx += positions[v * 3];
      cy += positions[v * 3 + 1];
      cz += positions[v * 3 + 2];
    }
    cx /= uniq.length; cy /= uniq.length; cz /= uniq.length;

    let c00 = 0, c01 = 0, c02 = 0, c11 = 0, c12 = 0, c22 = 0;
    for (const v of uniq) {
      const x = positions[v * 3] - cx, y = positions[v * 3 + 1] - cy, z = positions[v * 3 + 2] - cz;
      c00 += x * x; c01 += x * y; c02 += x * z;
      c11 += y * y; c12 += y * z; c22 += z * z;
    }
    let e = new THREE.Vector3(0.1, 1, 0.1).normalize();
    for (let it = 0; it < 28; it++) {
      e.set(
        c00 * e.x + c01 * e.y + c02 * e.z,
        c01 * e.x + c11 * e.y + c12 * e.z,
        c02 * e.x + c12 * e.y + c22 * e.z,
      ).normalize();
    }
    const ref = Math.abs(e.x) < 0.85 ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 0, 1);
    const f = ref.clone().cross(e).normalize();
    const g = e.clone().cross(f).normalize();
    let long = 0, wide = 0;
    for (const v of uniq) {
      const dx = positions[v * 3] - cx, dy = positions[v * 3 + 1] - cy, dz = positions[v * 3 + 2] - cz;
      const de = dx * e.x + dy * e.y + dz * e.z;
      const df = dx * f.x + dy * f.y + dz * f.z;
      const dg = dx * g.x + dy * g.y + dz * g.z;
      long = Math.max(long, Math.abs(de));
      wide += (df * df + dg * dg) / uniq.length;
    }
    const slim = long / Math.sqrt(wide * 2 + 1e-9);
    frames.set(key, { center: [cx, cy, cz], axis: [e.x, e.y, e.z], long: Math.max(1e-4, long), slim });
  }
  return frames;
}

/** Build a 2.5 cm uniform spatial grid over `anatomy.surface` triangles for fast inward raycasts. */
function buildSurfaceGrid(anatomy, P, cellSize = 0.025) {
  const grid = new Map();
  const tris = new Float32Array(anatomy.surface.length * 9);
  const triTissues = new Uint8Array(anatomy.surface.length);

  for (let i = 0; i < anatomy.surface.length; i++) {
    const t = anatomy.surface[i];
    const p = anatomy.sides[t * 2], q = anatomy.sides[t * 2 + 1];
    triTissues[i] = p || q;
    const ia = anatomy.index[t * 3] * 3, ib = anatomy.index[t * 3 + 1] * 3, ic = anatomy.index[t * 3 + 2] * 3;
    const ax = P[ia], ay = P[ia + 1], az = P[ia + 2];
    const bx = P[ib], by = P[ib + 1], bz = P[ib + 2];
    const cx = P[ic], cy = P[ic + 1], cz = P[ic + 2];
    const o = i * 9;
    tris[o] = ax; tris[o + 1] = ay; tris[o + 2] = az;
    tris[o + 3] = bx; tris[o + 4] = by; tris[o + 5] = bz;
    tris[o + 6] = cx; tris[o + 7] = cy; tris[o + 8] = cz;

    const x0 = Math.floor(Math.min(ax, bx, cx) / cellSize), x1 = Math.floor(Math.max(ax, bx, cx) / cellSize);
    const y0 = Math.floor(Math.min(ay, by, cy) / cellSize), y1 = Math.floor(Math.max(ay, by, cy) / cellSize);
    const z0 = Math.floor(Math.min(az, bz, cz) / cellSize), z1 = Math.floor(Math.max(az, bz, cz) / cellSize);
    for (let gx = x0; gx <= x1; gx++) {
      for (let gy = y0; gy <= y1; gy++) {
        for (let gz = z0; gz <= z1; gz++) {
          const key = `${gx},${gy},${gz}`;
          let arr = grid.get(key);
          if (!arr) { arr = []; grid.set(key, arr); }
          arr.push(i);
        }
      }
    }
  }
  return { grid, tris, triTissues, cellSize };
}

function raycastInward(sg, ox, oy, oz, dx, dy, dz, maxDist = 0.095) {
  const { grid, tris, triTissues, cellSize } = sg;
  const steps = Math.ceil(maxDist / (cellSize * 0.6));
  const visited = new Set();
  let bestT = Infinity, bestIdx = -1;

  for (let s = 0; s <= steps; s++) {
    const dist = (s / steps) * maxDist;
    if (dist > bestT + cellSize) break;
    const px = ox + dx * dist, py = oy + dy * dist, pz = oz + dz * dist;
    const gx = Math.floor(px / cellSize), gy = Math.floor(py / cellSize), gz = Math.floor(pz / cellSize);
    const cell = grid.get(`${gx},${gy},${gz}`);
    if (!cell) continue;
    for (let k = 0; k < cell.length; k++) {
      const i = cell[k];
      if (visited.has(i)) continue;
      visited.add(i);
      const o = i * 9;
      const ax = tris[o], ay = tris[o + 1], az = tris[o + 2];
      const e1x = tris[o + 3] - ax, e1y = tris[o + 4] - ay, e1z = tris[o + 5] - az;
      const e2x = tris[o + 6] - ax, e2y = tris[o + 7] - ay, e2z = tris[o + 8] - az;
      const hx = dy * e2z - dz * e2y, hy = dz * e2x - dx * e2z, hz = dx * e2y - dy * e2x;
      const det = e1x * hx + e1y * hy + e1z * hz;
      if (Math.abs(det) < 1e-11) continue;
      const inv = 1 / det;
      const sx = ox - ax, sy = oy - ay, sz = oz - az;
      const u = (sx * hx + sy * hy + sz * hz) * inv;
      if (u < -1e-4 || u > 1.0001) continue;
      const qx = sy * e1z - sz * e1y, qy = sz * e1x - sx * e1z, qz = sx * e1y - sy * e1x;
      const v = (dx * qx + dy * qy + dz * qz) * inv;
      if (v < -1e-4 || u + v > 1.0001) continue;
      const t = (e2x * qx + e2y * qy + e2z * qz) * inv;
      if (t >= -0.002 && t < bestT) {
        bestT = Math.max(0, t);
        bestIdx = i;
      }
    }
  }

  if (bestIdx >= 0) {
    return {
      depthM: bestT,
      tissueId: triTissues[bestIdx],
      hitPos: [ox + dx * bestT, oy + dy * bestT, oz + dz * bestT],
    };
  }

  // Fallback: nearest surface triangle centroid within 5 cm
  let nearD2 = Infinity, nearIdx = 0;
  for (let i = 0; i < triTissues.length; i++) {
    const o = i * 9;
    const mx = (tris[o] + tris[o + 3] + tris[o + 6]) / 3;
    const my = (tris[o + 1] + tris[o + 4] + tris[o + 7]) / 3;
    const mz = (tris[o + 2] + tris[o + 5] + tris[o + 8]) / 3;
    const d2 = (mx - ox) ** 2 + (my - oy) ** 2 + (mz - oz) ** 2;
    if (d2 < nearD2) { nearD2 = d2; nearIdx = i; }
  }
  return {
    depthM: Math.min(maxDist, Math.sqrt(nearD2)),
    tissueId: triTissues[nearIdx],
    hitPos: [ox, oy, oz],
  };
}

const outBuf = Buffer.alloc(8 + 2 * V * 8);
outBuf.write('HBS1', 0, 'ascii');
outBuf.writeUInt32LE(V, 4);

for (let sIdx = 0; sIdx < 2; sIdx++) {
  const sex = sIdx === 0 ? 'female' : 'male';
  const kind = sex === 'female' ? 'woman' : 'man';
  console.log(`Solving lean & heavy reference anatomies for ${sex}...`);
  const anatomy = loadSexAnatomy(sex);

  const dna = new Array(DNA_DIMENSIONS).fill(0);
  dna[GENE.region] = 1;
  const leanPerson = decodePerson(people.model, dna, { kind, age: 30, bmi: 20.5 });
  const heavyPerson = decodePerson(people.model, dna, { kind, age: 30, bmi: 32.5 });

  const leanInside = fitAnatomy(people, anatomy, leanPerson, { quick: true });
  const heavyInside = fitAnatomy(people, anatomy, heavyPerson, { quick: true });

  const leanSkinP = leanInside.rest.positions;
  const leanSkinN = computeNormals(leanSkinP, people.faces);
  const heavySkinP = heavyInside.rest.positions;
  const heavySkinN = computeNormals(heavySkinP, people.faces);

  const leanGrid = buildSurfaceGrid(anatomy, leanInside.positions);
  const heavyGrid = buildSurfaceGrid(anatomy, heavyInside.positions);
  const fibreFrames = computeMuscleFibreFrames(anatomy, leanInside.positions);

  const baseOffset = 8 + sIdx * V * 8;
  const counts = { muscle: 0, tendon: 0, bone: 0, cartilage: 0, fibro: 0 };

  for (let v = 0; v < V; v++) {
    const rec = baseOffset + v * 8;
    const dermisMm = anatomy.dermis[anatomy.skinRegion[v]] ?? 1.6;
    outBuf[rec + 0] = Math.max(8, Math.min(40, Math.round(dermisMm * 10)));

    if (people.paint[v * 3 + 2] > 0) {
      // Eyeball vertex
      outBuf[rec + 1] = 2;
      outBuf[rec + 2] = 0;
      outBuf[rec + 3] = 210;
      outBuf.writeInt8(0, rec + 4);
      outBuf.writeInt8(127, rec + 5);
      outBuf.writeInt8(0, rec + 6);
      outBuf[rec + 7] = 0;
      continue;
    }

    const ox = leanSkinP[v * 3], oy = leanSkinP[v * 3 + 1], oz = leanSkinP[v * 3 + 2];
    const nx = leanSkinN[v * 3], ny = leanSkinN[v * 3 + 1], nz = leanSkinN[v * 3 + 2];
    const hitLean = raycastInward(leanGrid, ox, oy, oz, -nx, -ny, -nz);

    const hox = heavySkinP[v * 3], hoy = heavySkinP[v * 3 + 1], hoz = heavySkinP[v * 3 + 2];
    const hnx = heavySkinN[v * 3], hny = heavySkinN[v * 3 + 1], hnz = heavySkinN[v * 3 + 2];
    const hitHeavy = raycastInward(heavyGrid, hox, hoy, hoz, -hnx, -hny, -hnz);

    const fatLeanMm = Math.max(0.3, hitLean.depthM * 1000 - dermisMm);
    const fatHeavyMm = Math.max(fatLeanMm, hitHeavy.depthM * 1000 - dermisMm);
    const fatGainMm = Math.max(0, fatHeavyMm - fatLeanMm);

    outBuf[rec + 1] = Math.min(255, Math.round(fatLeanMm * 2));
    outBuf[rec + 2] = Math.min(255, Math.round(fatGainMm * 2));

    const tid = hitLean.tissueId;
    const tInfo = anatomy.tissues[tid] ?? { name: 'muscle', layer: 'muscle' };
    const tName = tInfo.name.toLowerCase();
    let code = 0;
    let fx = 0, fy = 1, fz = 0;

    if (tInfo.layer === 'bone') {
      code = 200;
      counts.bone++;
    } else if (tInfo.layer === 'cartilage') {
      code = 210;
      counts.cartilage++;
    } else if (tName.includes('tendon') || tName.includes('tract') || tName.includes('aponeurosis') || tName.includes('ligament')) {
      code = 100;
      counts.tendon++;
      const frame = fibreFrames.get(tid * 2 + (hitLean.hitPos[0] >= 0 ? 1 : 0));
      if (frame) [fx, fy, fz] = frame.axis;
    } else if (tInfo.layer === 'muscle') {
      const frame = fibreFrames.get(tid * 2 + (hitLean.hitPos[0] >= 0 ? 1 : 0));
      let tendonPct = 0;
      if (frame) {
        [fx, fy, fz] = frame.axis;
        if (frame.slim > 3.6) {
          const dAlong = Math.abs(
            (hitLean.hitPos[0] - frame.center[0]) * fx +
            (hitLean.hitPos[1] - frame.center[1]) * fy +
            (hitLean.hitPos[2] - frame.center[2]) * fz,
          ) / frame.long;
          tendonPct = THREE.MathUtils.smoothstep(dAlong, 0.74, 0.96);
        }
      }
      code = Math.min(100, Math.round(tendonPct * 100));
      if (code >= 50) counts.tendon++;
      else counts.muscle++;
    } else {
      code = 220; // breast tissue / belly fat / loose tissue
      counts.fibro++;
    }

    outBuf[rec + 3] = code;
    outBuf.writeInt8(Math.max(-127, Math.min(127, Math.round(fx * 127))), rec + 4);
    outBuf.writeInt8(Math.max(-127, Math.min(127, Math.round(fy * 127))), rec + 5);
    outBuf.writeInt8(Math.max(-127, Math.min(127, Math.round(fz * 127))), rec + 6);
    outBuf[rec + 7] = tid & 0xff;
  }

  console.log(`  ${sex} subsurface vertex breakdown:`, counts);
  // Spot-check landmarks
  const L = people.rig.landmarks;
  for (const [label, v] of [['nose', L.nose], ['chin', L.chin], ['top_skull', L.top]]) {
    const rec = baseOffset + v * 8;
    const tid = outBuf[rec + 7];
    console.log(`  ${sex} ${label}: dermis=${(outBuf[rec] / 10).toFixed(1)}mm fatLean=${(outBuf[rec + 1] / 2).toFixed(1)}mm code=${outBuf[rec + 3]} (${anatomy.tissues[tid]?.layer}:${anatomy.tissues[tid]?.name})`);
  }
}

const outPath = path.join(modelDir, 'subsurface.bin');
fs.writeFileSync(outPath, outBuf);
console.log(`Wrote ${outPath} (${(outBuf.byteLength / 1024).toFixed(1)} KB)`);
