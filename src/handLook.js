// Photorealistic hand anatomy, physiological dorsal/palmar skin shading, C-infinity sub-pixel GLSL
// palmar & dorsal knuckle creases, velvety dorsal Langer's-line micro-skin, palmar friction ridges,
// subtle dorsal & volar wrist venous networks, and closed solid 3D rounded keratin fingernails.

import * as THREE from 'three';
import { skinned } from './vendor/meshUtils.js';
import { clamp, noise3, smoothstep } from './vendor/geometry.js';

const FINGERS = ['thumb', 'index', 'middle', 'ring', 'pinky'];
const SIDES = ['left', 'right'];

const gauss = (x, s) => Math.exp(-0.5 * (x / s) ** 2);
const mix = (a, b, t) => a + (b - a) * t;
const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub3 = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross3 = (a, b) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const norm3 = (a) => {
  const l = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
};

function segDist2(px, py, ax, ay, bx, by) {
  const ux = bx - ax, uy = by - ay;
  const l2 = ux * ux + uy * uy || 1e-12;
  const t = clamp(((px - ax) * ux + (py - ay) * uy) / l2, 0, 1);
  return { d: Math.hypot(px - (ax + ux * t), py - (ay + uy * t)), t };
}

// ---------------------------------------------------------------------------
// Exact Skin-Anchored Anatomical Hand & Finger Frame Measurement
// ---------------------------------------------------------------------------

function raycastDorsalHeight(tris, aVal, sVal) {
  let best = -9;
  for (let i = 0; i < tris.length; i++) {
    const [p0, p1, p2] = tris[i];
    const det = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
    if (Math.abs(det) < 1e-12) continue;
    const u = ((aVal - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (sVal - p0[1])) / det;
    if (u < -1e-4) continue;
    const v = ((p1[0] - p0[0]) * (sVal - p0[1]) - (aVal - p0[0]) * (p1[1] - p0[1])) / det;
    if (v < -1e-4 || u + v > 1 + 1e-4) continue;
    const h = p0[2] + u * (p1[2] - p0[2]) + v * (p2[2] - p0[2]);
    if (h > best) best = h;
  }
  return best;
}

function getHandTopoCache(rig, faces, nVerts) {
  let cache = rig._handTopoCache;
  if (cache && cache.faces === faces && cache.nVerts === nVerts) return cache;

  const nBones = rig.names.length;
  const boneSide = new Int8Array(nBones);
  const boneKind = new Int8Array(nBones);
  const distSlotOfBone = new Int8Array(nBones).fill(-1);
  const sideMeta = {};

  for (let si = 0; si < SIDES.length; si++) {
    const side = SIDES[si];
    const s = side === 'left' ? 1 : -1;
    const handBoneIdx = rig.names.indexOf(side === 'left' ? 'Bip01_L_Hand' : 'Bip01_R_Hand');
    const twist3Idx = rig.names.indexOf(`${side}_elbow_twist_3`);
    const twist2Idx = rig.names.indexOf(`${side}_elbow_twist_2`);
    if (twist3Idx >= 0) { boneSide[twist3Idx] = s; boneKind[twist3Idx] = 1; }
    if (twist2Idx >= 0) { boneSide[twist2Idx] = s; boneKind[twist2Idx] = 1; }
    if (handBoneIdx >= 0) { boneSide[handBoneIdx] = s; boneKind[handBoneIdx] = 2; }
    const fBones = {};
    for (let fi = 0; fi < FINGERS.length; fi++) {
      const f = FINGERS[fi];
      const bIds = [1, 2, 3].map((k) => rig.names.indexOf(`${side}_hand_${f}_${k}`));
      for (let k = 0; k < 3; k++) {
        if (bIds[k] >= 0) {
          boneSide[bIds[k]] = s;
          boneKind[bIds[k]] = 3 + fi * 3 + k;
        }
      }
      if (bIds[2] >= 0) distSlotOfBone[bIds[2]] = si * 5 + fi;
      fBones[f] = bIds;
    }
    sideMeta[side] = { handBoneIdx, twist3Idx, twist2Idx, fBones };
  }

  const straddle = new Map();
  const boneVerts45Lists = Array.from({ length: nBones }, () => []);
  const distVertLists = Array.from({ length: 10 }, () => []);
  const distStrongLists = Array.from({ length: 10 }, () => []);
  const vertDistBits = new Uint16Array(nVerts);
  const handVertList = [];

  const siArr = rig.skinIndex, swArr = rig.skinWeight;
  const uB = new Int32Array(4), uW = new Float64Array(4);

  for (let v = 0; v < nVerts; v++) {
    const o = v * 4;
    let uLen = 0;
    let wHandTotal = 0;
    for (let k = 0; k < 4; k++) {
      const w = swArr[o + k];
      if (w <= 0) continue;
      const b = siArr[o + k];
      if (boneSide[b] !== 0) wHandTotal += w;
      let found = -1;
      for (let m = 0; m < uLen; m++) if (uB[m] === b) { found = m; break; }
      if (found >= 0) uW[found] += w;
      else { uB[uLen] = b; uW[uLen] = w; uLen++; }
    }
    if (wHandTotal >= 0.08) handVertList.push(v);

    for (let a = 0; a < uLen; a++) {
      const bA = uB[a], wA = uW[a];
      if (wA >= 0.45) boneVerts45Lists[bA].push(v);
      const dSlot = distSlotOfBone[bA];
      if (dSlot >= 0 && wA >= 0.18) {
        distVertLists[dSlot].push(v);
        distStrongLists[dSlot].push(wA >= 0.45 ? 1 : 0);
        vertDistBits[v] |= (1 << dSlot);
      }
      if (wA < 0.08) continue;
      for (let c = a + 1; c < uLen; c++) {
        const wB = uW[c];
        if (wB < 0.08) continue;
        const bB = uB[c];
        const key = bA < bB ? bA * 4096 + bB : bB * 4096 + bA;
        let entry = straddle.get(key);
        if (!entry) {
          entry = { verts: [], weights: [], wSum: 0 };
          straddle.set(key, entry);
        }
        const wt = wA * wB;
        entry.verts.push(v);
        entry.weights.push(wt);
        entry.wSum += wt;
      }
    }
  }

  for (const [key, entry] of straddle.entries()) {
    straddle.set(key, {
      verts: Int32Array.from(entry.verts),
      weights: Float64Array.from(entry.weights),
      wSum: entry.wSum,
    });
  }

  const distFaceLists = Array.from({ length: 10 }, () => []);
  for (let t = 0; t < faces.length; t += 3) {
    const a0 = faces[t], a1 = faces[t + 1], a2 = faces[t + 2];
    let bits = vertDistBits[a0] | vertDistBits[a1] | vertDistBits[a2];
    while (bits) {
      const lsb = bits & -bits;
      const slot = 31 - Math.clz32(lsb);
      distFaceLists[slot].push(a0, a1, a2);
      bits ^= lsb;
    }
  }

  cache = {
    faces,
    nVerts,
    boneSide,
    boneKind,
    distSlotOfBone,
    sideMeta,
    straddle,
    boneVerts45: boneVerts45Lists.map((l) => Int32Array.from(l)),
    distVerts: distVertLists.map((l) => Int32Array.from(l)),
    distStrong: distStrongLists.map((l) => Uint8Array.from(l)),
    distFaces: distFaceLists.map((l) => Uint32Array.from(l)),
    handVerts: Int32Array.from(handVertList),
  };
  rig._handTopoCache = cache;
  return cache;
}

/**
 * Find the exact skin-space joint transition centroid between two adjacent bones (`boneA`, `boneB`).
 * Anchoring landmarks directly to skinned mesh vertices makes every palm crease, knuckle fold,
 * anatomical sculpt, and nail length 100% invariant to DNA left/right asymmetry offsets.
 */
function straddleCentroid(positions, topo, boneA, boneB, fallback) {
  if (boneA < 0 || boneB < 0 || boneA === boneB) return fallback.slice();
  const key = boneA < boneB ? boneA * 4096 + boneB : boneB * 4096 + boneA;
  const entry = topo.straddle.get(key);
  if (!entry || entry.wSum <= 0.02) return fallback.slice();
  const { verts, weights, wSum } = entry;
  let sx = 0, sy = 0, sz = 0;
  for (let i = 0; i < verts.length; i++) {
    const v3 = verts[i] * 3, wt = weights[i];
    sx += positions[v3] * wt;
    sy += positions[v3 + 1] * wt;
    sz += positions[v3 + 2] * wt;
  }
  return [sx / wSum, sy / wSum, sz / wSum];
}

/**
 * Measure the true dorsal-half lateral cross-section `[sLo, sHi]` of `distTris` at longitudinal
 * coordinate `aVal`, returning exact local centerline and width along the tapering fingertip.
 */
function sliceDistalWidth(tris, aVal, minDorsal) {
  let sLo = 9, sHi = -9;
  for (let i = 0; i < tris.length; i++) {
    const tri = tris[i];
    for (let e = 0; e < 3; e++) {
      const p0 = tri[e], p1 = tri[(e + 1) % 3];
      const da0 = p0[0] - aVal, da1 = p1[0] - aVal;
      if ((da0 < 0 && da1 < 0) || (da0 > 0 && da1 > 0)) continue;
      const denom = p1[0] - p0[0];
      const t = Math.abs(denom) > 1e-9 ? clamp((aVal - p0[0]) / denom, 0, 1) : 0.5;
      const s = p0[1] + t * (p1[1] - p0[1]);
      const d = p0[2] + t * (p1[2] - p0[2]);
      if (d >= minDorsal) {
        if (s < sLo) sLo = s;
        if (s > sHi) sHi = s;
      }
    }
  }
  return sHi > sLo + 1e-4 ? { cS: 0.5 * (sLo + sHi), halfW: 0.5 * (sHi - sLo) } : null;
}

/**
 * Measure exact skin-anchored rest-space palm frames, canonical `(uHand, vHand)` scaling, and all
 * 10 finger phalanx frames (including true flesh centerlines, per-slice tapering fingertip profiles,
 * tip apices, and distal-phalanx triangle caches for exact nail bed sculpting & conformal seating).
 */
export function measureHands(positions, faces, rig, joints) {
  const J = (name) => joints[rig.joints.indexOf(name)];
  const nVerts = positions.length / 3;
  const topo = getHandTopoCache(rig, faces, nVerts);
  const hands = {};

  for (const side of SIDES) {
    const sign = side === 'left' ? 1 : -1;
    const rawWrist = J(`${side}_hand`);
    const elbow = J(`${side}_elbow`);
    const rawM1 = J(`${side}_hand_middle_1`);
    const rawI1 = J(`${side}_hand_index_1`);
    const rawR1 = J(`${side}_hand_ring_1`);
    const rawP1 = J(`${side}_hand_pinky_1`);
    const rawT1 = J(`${side}_hand_thumb_1`);
    const rawT2 = J(`${side}_hand_thumb_2`);

    const { handBoneIdx, twist3Idx, twist2Idx, fBones } = topo.sideMeta[side];
    const fingerBoneSet = new Set();
    const fingerBoneToInfo = new Map();

    // Exact skin-space wrist landmark (straddling distal forearm twist_3 and hand bone)
    const wrist = straddleCentroid(positions, topo, twist3Idx, handBoneIdx, rawWrist);

    const fingers = {};
    for (let fi = 0; fi < FINGERS.length; fi++) {
      const f = FINGERS[fi];
      const isThumb = fi === 0;
      const jPts = [1, 2, 3, 4].map((k) => J(`${side}_hand_${f}_${k}`));
      const bIds = fBones[f];
      bIds.forEach((b, seg) => {
        fingerBoneSet.add(b);
        fingerBoneToInfo.set(b, { f, fi, seg });
      });

      // Exact skin-anchored joint positions (MCP, PIP, DIP) immune to DNA asymmetry shifts!
      const sJ0 = straddleCentroid(positions, topo, handBoneIdx, bIds[0], jPts[0]);
      const sJ1 = straddleCentroid(positions, topo, bIds[0], bIds[1], jPts[1]);
      const sJ2 = straddleCentroid(positions, topo, bIds[1], bIds[2], jPts[2]);
      const skinJoints = [sJ0, sJ1, sJ2];

      const segs = [];
      for (let k = 0; k < 3; k++) {
        const jA = jPts[k], jB = jPts[k + 1];
        const rawVec = sub3(jB, jA);
        const rawLen = Math.hypot(rawVec[0], rawVec[1], rawVec[2]) || 0.015;
        const a = [rawVec[0] / rawLen, rawVec[1] / rawLen, rawVec[2] / rawLen];
        const fx = rig.fingers[`${side}_hand_${f}_${k + 1}`].flex;
        // Flexion bends toward palm (+flex x a), so outward dorsal is a x flex = -flex x a
        const d = norm3(cross3(a, fx));
        // Right-handed orthonormal triad (dorsal, along, side): along x side = dorsal
        const s = norm3(cross3(d, a));
        const origin = skinJoints[k];
        const end = k < 2 ? skinJoints[k + 1] : [
          origin[0] + a[0] * rawLen,
          origin[1] + a[1] * rawLen,
          origin[2] + a[2] * rawLen,
        ];
        const len = k < 2 ? Math.max(0.008, dot3(sub3(end, origin), a)) : rawLen;
        segs.push({ origin, end, len, along: a, dorsal: d, side: s, bone: bIds[k] });
      }

      // Measure actual distal phalanx mesh geometry anchored directly to skin DIP (`segs[2].origin`)
      const distSeg = segs[2];
      const b3 = bIds[2];
      const dSlot = topo.distSlotOfBone[b3];
      const dVerts = topo.distVerts[dSlot];
      const dStrong = topo.distStrong[dSlot];
      const dFaces = topo.distFaces[dSlot];
      const orig0 = distSeg.origin[0], orig1 = distSeg.origin[1], orig2 = distSeg.origin[2];
      const al0 = distSeg.along[0], al1 = distSeg.along[1], al2 = distSeg.along[2];
      const sd0 = distSeg.side[0], sd1 = distSeg.side[1], sd2 = distSeg.side[2];
      const dr0 = distSeg.dorsal[0], dr1 = distSeg.dorsal[1], dr2 = distSeg.dorsal[2];
      let tipAlong = 0;
      for (let m = 0; m < dVerts.length; m++) {
        if (!dStrong[m]) continue;
        const v3 = dVerts[m] * 3;
        const al = (positions[v3] - orig0) * al0 + (positions[v3 + 1] - orig1) * al1 + (positions[v3 + 2] - orig2) * al2;
        if (al > tipAlong) tipAlong = al;
      }
      // True distal phalanx skin span from skin DIP crease to fingertip apex (100% left-right invariant!)
      const distSpan = Math.max(0.014, tipAlong);
      distSeg.len = distSpan;
      distSeg.end = [
        orig0 + al0 * distSpan,
        orig1 + al1 * distSpan,
        orig2 + al2 * distSpan,
      ];

      // Compute bulk distal flesh centerline & thickness in the nail-bearing zone
      let cS = 0, cD = 0, cN = 0, sLo = 9, sHi = -9, dLo = 9, dHi = -9;
      const zoneLo = distSpan * 0.22;
      const zoneHi = distSpan * 0.84;
      for (let m = 0; m < dVerts.length; m++) {
        const v3 = dVerts[m] * 3;
        const dx = positions[v3] - orig0, dy = positions[v3 + 1] - orig1, dz = positions[v3 + 2] - orig2;
        const al = dx * al0 + dy * al1 + dz * al2;
        if (al < zoneLo || al > zoneHi) continue;
        const sVal = dx * sd0 + dy * sd1 + dz * sd2;
        const dVal = dx * dr0 + dy * dr1 + dz * dr2;
        cS += sVal; cD += dVal; cN++;
        if (sVal < sLo) sLo = sVal;
        if (sVal > sHi) sHi = sVal;
        if (dVal < dLo) dLo = dVal;
        if (dVal > dHi) dHi = dVal;
      }
      if (cN > 0) { cS /= cN; cD /= cN; }
      const fingerThick = Math.max(0.0072, dHi - dLo);

      // Cache distal phalanx triangles projected into (alongFromSkinDIP, rawSide, rawDorsal)
      const distTrisRaw = new Array(dFaces.length / 3);
      for (let t = 0, ti = 0; t < dFaces.length; t += 3, ti++) {
        const a0 = dFaces[t] * 3, a1 = dFaces[t + 1] * 3, a2 = dFaces[t + 2] * 3;
        const dx0 = positions[a0] - orig0, dy0 = positions[a0 + 1] - orig1, dz0 = positions[a0 + 2] - orig2;
        const dx1 = positions[a1] - orig0, dy1 = positions[a1 + 1] - orig1, dz1 = positions[a1 + 2] - orig2;
        const dx2 = positions[a2] - orig0, dy2 = positions[a2 + 1] - orig1, dz2 = positions[a2 + 2] - orig2;
        distTrisRaw[ti] = [
          [dx0 * al0 + dy0 * al1 + dz0 * al2, dx0 * sd0 + dy0 * sd1 + dz0 * sd2, dx0 * dr0 + dy0 * dr1 + dz0 * dr2],
          [dx1 * al0 + dy1 * al1 + dz1 * al2, dx1 * sd0 + dy1 * sd1 + dz1 * sd2, dx1 * dr0 + dy1 * dr1 + dz1 * dr2],
          [dx2 * al0 + dy2 * al1 + dz2 * al2, dx2 * sd0 + dy2 * sd1 + dz2 * sd2, dx2 * dr0 + dy2 * dr1 + dz2 * dr2],
        ];
      }

      // Measure smooth per-slice local centerline cS(al) & half-width halfW(al) along the tapering tip
      const NS = 11;
      const sliceAl = new Float32Array(NS);
      const sliceCS = new Float32Array(NS);
      const sliceHW = new Float32Array(NS);
      const minDorsalCut = cD - fingerThick * 0.14;
      const fallbackHW = Math.max(0.0040, (sHi - sLo) * 0.48);
      for (let si = 0; si < NS; si++) {
        const al = distSpan * (0.16 + 0.80 * (si / (NS - 1)));
        sliceAl[si] = al;
        const sl = sliceDistalWidth(distTrisRaw, al, minDorsalCut);
        if (sl) {
          sliceCS[si] = sl.cS;
          sliceHW[si] = sl.halfW;
        } else {
          sliceCS[si] = si > 0 ? sliceCS[si - 1] : cS;
          sliceHW[si] = si > 0 ? sliceHW[si - 1] * 0.82 : fallbackHW;
        }
      }
      // Gentle 1-pass smoothing on per-slice centerline & width to eliminate triangulation jitter
      {
        const pCS = Float32Array.from(sliceCS), pHW = Float32Array.from(sliceHW);
        for (let si = 1; si < NS - 1; si++) {
          sliceCS[si] = 0.25 * pCS[si - 1] + 0.5 * pCS[si] + 0.25 * pCS[si + 1];
          sliceHW[si] = 0.25 * pHW[si - 1] + 0.5 * pHW[si] + 0.25 * pHW[si + 1];
        }
      }
      const sampleSlice = (al) => {
        const t = clamp((al - sliceAl[0]) / Math.max(1e-5, sliceAl[NS - 1] - sliceAl[0]), 0, 1) * (NS - 1);
        const i0 = Math.min(NS - 2, Math.floor(t)), f = t - i0;
        return {
          cS: mix(sliceCS[i0], sliceCS[i0 + 1], f),
          halfW: mix(sliceHW[i0], sliceHW[i0 + 1], f),
        };
      };

      const midSlice = sampleSlice(distSpan * 0.56);
      cS = midSlice.cS;
      const fingerWidth = Math.max(0.0080, midSlice.halfW * 2.0);

      // Re-center distTris relative to canonical cS (preserved for external tests & fast queries)
      const distTris = distTrisRaw.map(([p0, p1, p2]) => [
        [p0[0], p0[1] - cS, p0[2]],
        [p1[0], p1[1] - cS, p1[2]],
        [p2[0], p2[1] - cS, p2[2]],
      ]);

      // Compute true per-segment mesh centerlines (cS, cD) for proximal & middle phalanges
      const segCenters = segs.map((sg, k) => {
        if (k === 2) return { cS, cD, halfW: 0.5 * fingerWidth, halfH: 0.5 * fingerThick };
        let sSum = 0, dSum = 0, n = 0, sMin = 9, sMax = -9, dMin = 9, dMax = -9;
        const bVerts = topo.boneVerts45[sg.bone];
        const o0 = sg.origin[0], o1 = sg.origin[1], o2 = sg.origin[2];
        const a0 = sg.along[0], a1 = sg.along[1], a2 = sg.along[2];
        const s0 = sg.side[0], s1 = sg.side[1], s2 = sg.side[2];
        const d0 = sg.dorsal[0], d1 = sg.dorsal[1], d2 = sg.dorsal[2];
        const lo = sg.len * 0.12, hi = sg.len * 0.88;
        for (let m = 0; m < bVerts.length; m++) {
          const v3 = bVerts[m] * 3;
          const dx = positions[v3] - o0, dy = positions[v3 + 1] - o1, dz = positions[v3 + 2] - o2;
          const al = dx * a0 + dy * a1 + dz * a2;
          if (al < lo || al > hi) continue;
          const sv = dx * s0 + dy * s1 + dz * s2, dv = dx * d0 + dy * d1 + dz * d2;
          sSum += sv; dSum += dv; n++;
          if (sv < sMin) sMin = sv;
          if (sv > sMax) sMax = sv;
          if (dv < dMin) dMin = dv;
          if (dv > dMax) dMax = dv;
        }
        return n > 4
          ? { cS: sSum / n, cD: dSum / n, halfW: 0.5 * (sMax - sMin), halfH: 0.5 * (dMax - dMin) }
          : { cS: 0, cD: 0, halfW: 0.5 * fingerWidth * 1.15, halfH: 0.5 * fingerThick * 1.15 };
      });

      // Natural anatomical nail bed footprint anchored to true skin distal span (zero asymmetry!)
      const nailEndAttached = tipAlong - (isThumb ? 0.0032 : 0.0014);
      const bedLen = clamp(
        fingerWidth * (isThumb ? 0.74 : 0.92),
        distSpan * 0.36,
        Math.max(0.0065, distSpan * (isThumb ? 0.46 : 0.55)),
      );
      const nailStart = nailEndAttached - bedLen;
      const nailWidth = fingerWidth * (isThumb ? 0.68 : 0.745);

      fingers[f] = {
        name: f,
        index: fi,
        isThumb,
        joints: [sJ0, sJ1, sJ2, distSeg.end],
        rawJoints: jPts,
        bones: bIds,
        segs,
        segCenters,
        tipAlong,
        distSpan,
        fingerWidth,
        fingerThick,
        cS,
        cD,
        sampleSlice,
        nailStart,
        nailEndAttached,
        nailWidth,
        distTris,
        distTrisRaw,
      };
    }

    // Build skin-anchored palm frame using true skin wrist & true skin MCP knuckles!
    const i1 = fingers.index.joints[0];
    const m1 = fingers.middle.joints[0];
    const r1 = fingers.ring.joints[0];
    const p1 = fingers.pinky.joints[0];
    const t1 = fingers.thumb.joints[0];
    const t2 = fingers.thumb.joints[1];

    const along = norm3(sub3(m1, wrist));
    const rawRad = sub3(i1, p1);
    const radDot = dot3(rawRad, along);
    const radial = norm3([
      rawRad[0] - radDot * along[0],
      rawRad[1] - radDot * along[1],
      rawRad[2] - radDot * along[2],
    ]);
    const rawDor = cross3(radial, along);
    const dorsal = norm3([rawDor[0] * sign, rawDor[1] * sign, rawDor[2] * sign]);

    const palmLen = Math.max(0.055, dot3(sub3(m1, wrist), along));
    const palmMid = [0.5 * (i1[0] + p1[0]), 0.5 * (i1[1] + p1[1]), 0.5 * (i1[2] + p1[2])];
    const u0 = dot3(sub3(palmMid, wrist), radial);
    const halfW = Math.max(0.025, 0.5 * dot3(sub3(i1, p1), radial) * 1.32);

    const toPalmUV = (x, y, z) => {
      const dx = x - wrist[0], dy = y - wrist[1], dz = z - wrist[2];
      return [
        (dx * radial[0] + dy * radial[1] + dz * radial[2] - u0) / halfW,
        (dx * along[0] + dy * along[1] + dz * along[2]) / palmLen,
        dx * dorsal[0] + dy * dorsal[1] + dz * dorsal[2],
      ];
    };

    void rawM1; void rawI1; void rawR1; void rawP1; void rawT1; void rawT2;

    hands[side] = {
      side,
      sign,
      wrist,
      elbow,
      along,
      radial,
      dorsal,
      palmLen,
      halfW,
      u0,
      toPalmUV,
      handBoneIdx,
      twist3Idx,
      twist2Idx,
      fingerBoneSet,
      fingerBoneToInfo,
      fingers,
      mcpUV: {
        thumb: toPalmUV(...t1),
        thumbMcp: toPalmUV(...t2),
        index: toPalmUV(...i1),
        middle: toPalmUV(...m1),
        ring: toPalmUV(...r1),
        pinky: toPalmUV(...p1),
      },
    };
  }

  return hands;
}

// ---------------------------------------------------------------------------
// 1. Anatomical 3D Hand Sculpting
// ---------------------------------------------------------------------------

/**
 * Refine rest-space hand geometry with realistic, skin-anchored human hand anatomy:
 *   - Dorsal: distinct MCP knuckles, extensor digitorum tendon cords, intermetacarpal valleys,
 *     ulnar styloid prominence, anatomical snuffbox & EPL tendon, first dorsal interosseous fullness
 *   - Palmar: pillowy thenar & hypothenar eminences, central palmar hollow, distal MCP cushions,
 *     smooth meso contour depressions along the thenar ("life") & distal transverse ("heart") creases
 *   - Fingers: slender phalangeal taper with bony PIP/DIP joint condyle articulation, plump volar
 *     phalangeal fat pads & fingertip pulps separated by joint crease tucks, and recessed dorsal
 *     nail beds framed by raised proximal cuticle folds (eponychium) & lateral nail walls (paronychium)
 */
export function sculptRealisticHands(positions, faces, rig, joints, params = {}) {
  const hands = measureHands(positions, faces, rig, joints);
  const female = (params.sex ?? 'female') === 'female';
  const ageT = smoothstep(30, 75, params.age ?? 34);
  const nVerts = positions.length / 3;
  const topo = getHandTopoCache(rig, faces, nVerts);
  const { boneSide, boneKind, handVerts } = topo;

  for (let hv = 0; hv < handVerts.length; hv++) {
    const v = handVerts[hv];
    let wLeft = 0, wRight = 0, wPalm = 0, wWrist = 0, totalFingerW = 0;
    let fW0 = 0, fW1 = 0, fW2 = 0, fW3 = 0, fW4 = 0;
    const fSlots = [];
    for (let k = 0; k < 4; k++) {
      const b = rig.skinIndex[v * 4 + k];
      const w = rig.skinWeight[v * 4 + k];
      if (w <= 0) continue;
      const bs = boneSide[b];
      if (bs === 0) continue;
      if (bs > 0) wLeft += w; else wRight += w;
      const bk = boneKind[b];
      if (bk === 1) wWrist += w;
      else if (bk === 2) wPalm += w;
      else if (bk >= 3) {
        totalFingerW += w;
        const fi = Math.floor((bk - 3) / 3);
        const seg = (bk - 3) % 3;
        if (fi === 0) fW0 += w;
        else if (fi === 1) fW1 += w;
        else if (fi === 2) fW2 += w;
        else if (fi === 3) fW3 += w;
        else fW4 += w;
        fSlots.push(fi, seg, w);
      }
    }
    if (wLeft + wRight < 0.08) continue;

    const side = wLeft >= wRight ? 'left' : 'right';
    const H = hands[side];
    const scale = H.palmLen / 0.0886;
    let x = positions[v * 3], y = positions[v * 3 + 1], z = positions[v * 3 + 2];

    const [uH, vH, hD] = H.toPalmUV(x, y, z);
    const wristFade = smoothstep(-0.24, -0.02, vH);
    const palmZone = wristFade * (1 - smoothstep(0.98, 1.15, vH)) * clamp(wPalm + 0.90 * wWrist + 0.35 * totalFingerW, 0, 1);

    // -----------------------------------------------------------------------
    // A. PALM & DORSUM ANATOMICAL SCULPTING
    // -----------------------------------------------------------------------
    if (palmZone > 0.01) {
      const isDorsal = smoothstep(-0.002 * scale, 0.0055 * scale, hD);
      const isPalmar = smoothstep(0.0025 * scale, -0.0065 * scale, hD);
      let dispDorsal = 0;

      // 1. DORSAL BACK OF HAND (MCP knuckles, extensor tendons, valleys, ulnar styloid, snuffbox)
      if (isDorsal > 0.01) {
        const mcpList = [H.mcpUV.index, H.mcpUV.middle, H.mcpUV.ring, H.mcpUV.pinky];
        const knuckAmp = (female ? 0.00138 : 0.00195) * (1 + 0.25 * ageT) * scale;
        const tendAmp = (female ? 0.00102 : 0.00142) * (1 + 0.45 * ageT) * scale;

        let knuck = 0;
        for (let m = 0; m < 4; m++) {
          const [mu, mv] = mcpList[m];
          const dK = Math.hypot((uH - mu) / 0.19, (vH - (mv - 0.02)) / 0.13);
          knuck = Math.max(knuck, Math.exp(-0.5 * dK * dK) * (m === 1 ? 1.12 : m === 0 ? 1.02 : m === 3 ? 0.84 : 0.96));
        }
        // Soft inter-knuckle troughs right between the 4 MCP heads (broad radius prevents sharp facet jumps)
        let interKnuck = 0;
        for (let m = 0; m < 3; m++) {
          const mu = 0.5 * (mcpList[m][0] + mcpList[m + 1][0]);
          const mv = 0.5 * (mcpList[m][1] + mcpList[m + 1][1]) - 0.02;
          const dIK = Math.hypot((uH - mu) / 0.14, (vH - mv) / 0.13);
          interKnuck = Math.max(interKnuck, Math.exp(-0.5 * dIK * dIK));
        }
        dispDorsal += knuckAmp * knuck - (female ? 0.00044 : 0.00062) * scale * interKnuck;

        let tend = 0;
        const carpU = 0.06, carpV = 0.08;
        for (let m = 0; m < 4; m++) {
          const [mu, mv] = mcpList[m];
          const seg = segDist2(uH, vH, carpU + (mu - carpU) * 0.20, carpV, mu, mv - 0.03);
          const env = smoothstep(0.06, 0.28, seg.t) * (1 - smoothstep(0.84, 1.0, seg.t));
          tend = Math.max(tend, gauss(seg.d, 0.074) * env);
        }
        let valley = 0;
        for (let m = 0; m < 3; m++) {
          const midU = 0.5 * (mcpList[m][0] + mcpList[m + 1][0]);
          const midV = 0.5 * (mcpList[m][1] + mcpList[m + 1][1]);
          const seg = segDist2(uH, vH, carpU + (midU - carpU) * 0.28, 0.20, midU, midV - 0.04);
          const env = smoothstep(0.05, 0.25, seg.t) * (1 - smoothstep(0.80, 1.0, seg.t));
          valley = Math.max(valley, gauss(seg.d, 0.115) * env);
        }
        dispDorsal += tendAmp * tend - (female ? 0.00072 : 0.00094) * (1 + 0.35 * ageT) * scale * valley;

        const wUlnar = gauss(uH + 0.52, 0.16) * gauss(vH + 0.01, 0.10);
        dispDorsal += (female ? 0.00130 : 0.00165) * scale * wUlnar;

        const wSnuff = gauss(uH - 0.72, 0.18) * gauss(vH - 0.16, 0.13);
        const epl = segDist2(uH, vH, 0.56, 0.06, 1.18, 0.54);
        const wEpl = gauss(epl.d, 0.072) * smoothstep(0.05, 0.22, epl.t) * (1 - smoothstep(0.82, 1.0, epl.t));
        dispDorsal += (-0.00090 * wSnuff + 0.00076 * wEpl) * scale;

        const wWebMus = gauss(uH - 0.92, 0.22) * gauss(vH - 0.60, 0.20);
        dispDorsal += 0.00102 * scale * wWebMus;
      }

      // 2. PALMAR SURFACE (gentle plump thenar & hypothenar pads, smooth palmar hollow, subtle crease relief)
      if (isPalmar > 0.01) {
        let dispPalmar = 0;

        const dThenar = Math.hypot((uH - 0.62) / 0.37, (vH - 0.32) / 0.31);
        dispPalmar += 0.00175 * scale * Math.exp(-0.5 * dThenar * dThenar);

        const dHypo = Math.hypot((uH + 0.68) / 0.28, (vH - 0.35) / 0.34);
        dispPalmar += 0.00142 * scale * Math.exp(-0.5 * dHypo * dHypo);

        const dCup = Math.hypot((uH + 0.04) / 0.37, (vH - 0.44) / 0.27);
        dispPalmar -= 0.00132 * scale * Math.exp(-0.5 * dCup * dCup);

        const mcpCushions = [[0.72, 0.87], [0.22, 0.86], [-0.28, 0.81], [-0.70, 0.73]];
        let cush = 0;
        for (const [cu, cv] of mcpCushions) {
          const dc = Math.hypot((uH - cu) / 0.22, (vH - cv) / 0.12);
          cush = Math.max(cush, Math.exp(-0.5 * dc * dc));
        }
        dispPalmar += 0.00088 * scale * cush;

        // Ultra-broad, gentle anatomical meso crease contour (never a carved canyon wall!)
        const dLife = Math.abs(Math.hypot((uH - 0.96) * 1.04, (vH - 0.06) * 0.94) - 0.77);
        const lifeEnv = smoothstep(0.14, 0.30, vH) * (1 - smoothstep(0.56, 0.72, vH)) * smoothstep(0.06, 0.28, uH);
        const vHeartCurve = 0.74 + 0.15 * uH + 0.035 * uH * uH;
        const dHeart = Math.abs(vH - vHeartCurve);
        const heartEnv = smoothstep(-0.98, -0.76, uH) * (1 - smoothstep(0.32, 0.54, uH));
        const creaseValley = gauss(dLife, 0.082) * lifeEnv + 0.75 * gauss(dHeart, 0.072) * heartEnv;
        dispPalmar -= 0.00010 * scale * creaseValley;

        dispDorsal -= dispPalmar * isPalmar;
      }

      const dFinal = dispDorsal * palmZone * (isDorsal > 0.01 ? Math.max(isDorsal, isPalmar) : isPalmar);
      x += H.dorsal[0] * dFinal;
      y += H.dorsal[1] * dFinal;
      z += H.dorsal[2] * dFinal;
    }

    // -----------------------------------------------------------------------
    // B. FINGERS: SMOOTH MULTI-BONE WEIGHTED SCULPT (ZERO WEB DISCONTINUITY!)
    // -----------------------------------------------------------------------
    if (fSlots.length > 0 && totalFingerW > 0.22) {
      const fArr = [fW0, fW1, fW2, fW3, fW4];
      let topFW = 0, secFW = 0;
      for (let fi = 0; fi < 5; fi++) {
        if (fArr[fi] > topFW) { secFW = topFW; topFW = fArr[fi]; }
        else if (fArr[fi] > secFW) { secFW = fArr[fi]; }
      }
      // Single-finger purity drops smoothly to 0 across multi-finger interdigital webs
      const singlePurity = clamp((topFW - secFW) / Math.max(1e-4, topFW), 0, 1);
      const webSafe = singlePurity * singlePurity;
      const fWeightAll = smoothstep(0.22, 0.72, totalFingerW);

      let dxAcc = 0, dyAcc = 0, dzAcc = 0;
      for (let q = 0; q < fSlots.length; q += 3) {
        const fIdx = fSlots[q];
        const segIdx = fSlots[q + 1];
        const wShare = fSlots[q + 2] / totalFingerW;
        const fWeight = fWeightAll * wShare;
        const F = H.fingers[FINGERS[fIdx]];
        const sg = F.segs[segIdx];
        const sc = F.segCenters[segIdx];

        const dp = [x - sg.origin[0], y - sg.origin[1], z - sg.origin[2]];
        const along = dot3(dp, sg.along);
        const sRel = dot3(dp, sg.side) - sc.cS;
        const dRel = dot3(dp, sg.dorsal) - sc.cD;
        const tSeg = clamp(along / Math.max(0.006, sg.len), -0.15, 1.15);
        // Smooth proximal fade on seg 0 keeps interdigital webs completely smooth & pinch-free
        const proxSafe = segIdx === 0 ? smoothstep(0.10, 0.36, tSeg) : 1.0;

        // 1. Graceful phalangeal slimming mid-shaft while keeping natural PIP/DIP joint condyles
        if (female && tSeg > 0.04 && tSeg < 0.96 && webSafe > 0.01) {
          const midBell = Math.sin(Math.PI * clamp(tSeg, 0, 1)) ** 1.15;
          const taper = segIdx === 2 ? 0.036 * smoothstep(0.15, 0.85, tSeg) : 0;
          const sideShrink = ((F.isThumb ? 0.022 : 0.046) * midBell + taper) * webSafe * proxSafe;
          const dorShrink = ((F.isThumb ? 0.016 : 0.028) * midBell) * webSafe * proxSafe;
          dxAcc -= (sg.side[0] * sRel * sideShrink + sg.dorsal[0] * dRel * dorShrink) * fWeight;
          dyAcc -= (sg.side[1] * sRel * sideShrink + sg.dorsal[1] * dRel * dorShrink) * fWeight;
          dzAcc -= (sg.side[2] * sRel * sideShrink + sg.dorsal[2] * dRel * dorShrink) * fWeight;
        }

        // 2. Plump segmented volar phalangeal fat pads & joint crease tuck (NO circular collar on thumb base!)
        const volarMask = smoothstep(0.001, -0.0030, dRel);
        if (volarMask > 0.01 && webSafe > 0.01) {
          const padCenter = segIdx === 2 ? 0.56 : 0.50;
          const padW = gauss(tSeg - padCenter, 0.24) * gauss(sRel, Math.max(0.003, sc.halfW * 0.85)) * proxSafe;
          let tuckTerm = 0;
          if (F.isThumb) {
            // Only subtle volar tuck at thumb IP joint (seg 1 distal / seg 2 proximal), never at thumb MCP collar!
            if (segIdx === 1) tuckTerm = gauss(tSeg - 1.0, 0.11) * 0.65;
            else if (segIdx === 2) tuckTerm = gauss(tSeg, 0.11) * 0.65;
          } else {
            // On fingers, tuck cleanly at PIP & DIP (skip proximal seg 0 base to protect interdigital web!)
            tuckTerm = (segIdx > 0 ? gauss(tSeg, 0.10) : 0) + (segIdx < 2 ? gauss(tSeg - 1.0, 0.10) : 0);
          }
          const jointTuck = tuckTerm * gauss(sRel, Math.max(0.003, sc.halfW * 0.90));
          const padDisp = (0.00072 * padW - 0.00048 * jointTuck) * scale * volarMask * fWeight * webSafe;
          dxAcc -= sg.dorsal[0] * padDisp;
          dyAcc -= sg.dorsal[1] * padDisp;
          dzAcc -= sg.dorsal[2] * padDisp;
        }

        // 3. Bony dorsal & slight lateral condyle articulation right at skin PIP & DIP joints
        if (segIdx > 0 && Math.abs(along) < 0.0055 * scale) {
          const wJoint = gauss(along, 0.0024 * scale) * webSafe;
          if (dRel > 0) {
            const jAmp = (female ? 0.00044 : 0.00066) * scale * wJoint * smoothstep(0, 0.0022 * scale, dRel) * fWeight;
            dxAcc += sg.dorsal[0] * jAmp;
            dyAcc += sg.dorsal[1] * jAmp;
            dzAcc += sg.dorsal[2] * jAmp;
          }
          const latFlare = (female ? 0.00022 : 0.00036) * scale * wJoint * smoothstep(0.2, 0.9, Math.abs(sRel) / Math.max(0.003, sc.halfW)) * Math.sign(sRel) * fWeight;
          dxAcc += sg.side[0] * latFlare;
          dyAcc += sg.side[1] * latFlare;
          dzAcc += sg.side[2] * latFlare;
        }

        // 4. Anatomical Nail Bed Recess + Raised Proximal Cuticle Fold + Lateral Nail Walls
        if (segIdx === 2 && dRel > 0) {
          const dpNow = [x + dxAcc - sg.origin[0], y + dyAcc - sg.origin[1], z + dzAcc - sg.origin[2]];
          const al = dot3(dpNow, sg.along);
          const sl = F.sampleSlice(al);
          const lat = dot3(dpNow, sg.side) - sl.cS;
          const dH = dot3(dpNow, sg.dorsal) - F.cD;
          const topMask = smoothstep(0.0, 0.0018 * scale, dH);

          const bedLen = Math.max(0.004, F.nailEndAttached - F.nailStart);
          const vBed = (al - F.nailStart) / bedLen;
          const localHalfNW = Math.min(F.nailWidth * 0.50, sl.halfW * 0.80);
          const uLat = Math.abs(lat) / Math.max(0.0024, localHalfNW);

          if (vBed > -0.35 && vBed < 1.18 && uLat < 1.60 && topMask > 0.01) {
            const uCurve = 0.14 * uLat * uLat;
            const vEff = vBed - uCurve;
            // Recessed dorsal nail bed (-0.68 mm) so solid nail plate sits flush with surrounding fingertip
            const insideBed = smoothstep(-0.08, 0.09, vEff) * (1 - smoothstep(0.92, 1.12, vBed))
              * (1 - smoothstep(0.86, 1.14, uLat));
            // Distinct raised proximal cuticle fold / eponychium rim (+0.38 mm) that overlaps nail root
            const cuticleLip = gauss(vEff + 0.11, 0.10) * (1 - smoothstep(0.82, 1.18, uLat));
            // Raised lateral nail walls (paronychium, +0.26 mm) hugging the nail plate sides
            const lateralWall = gauss(uLat - 1.08, 0.17)
              * smoothstep(0.02, 0.16, vEff) * (1 - smoothstep(0.76, 0.98, vBed));

            const nailSculpt = (-0.00068 * insideBed + 0.00038 * cuticleLip + 0.00026 * lateralWall)
              * scale * topMask * fWeight;
            dxAcc += sg.dorsal[0] * nailSculpt;
            dyAcc += sg.dorsal[1] * nailSculpt;
            dzAcc += sg.dorsal[2] * nailSculpt;
          }
        }
      }

      x += dxAcc;
      y += dyAcc;
      z += dzAcc;
    }

    positions[v * 3] = x;
    positions[v * 3 + 1] = y;
    positions[v * 3 + 2] = z;
  }

  return hands;
}

// ---------------------------------------------------------------------------
// 2. High-Resolution Continuous Hand Coordinates & Physiological Painting
// ---------------------------------------------------------------------------

/**
 * Compute C0-continuous skin-anchored hand & finger coordinates (`handCoord`, `fingerCoord`),
 * replace legacy `surfaces.js` hand tint with complexion-accurate dorsal-vs-palmar pigmentation,
 * subtle vascularity and crevice AO, and calibrate velvety dry-satin hand `skinParam`.
 */
export function paintHands(people, trunkPart, geometry, params, skinColor, handData = null) {
  const { rig } = people;
  const pos = geometry.getAttribute('position');
  const nrm = geometry.getAttribute('normal');
  const col = geometry.getAttribute('color');
  const si = geometry.getAttribute('skinIndex');
  const sw = geometry.getAttribute('skinWeight');
  const sp = geometry.getAttribute('skinParam');
  const n = pos.count;

  const hands = handData ?? measureHands(
    people.lastRestPositions ?? pos.array,
    people.faces,
    rig,
    people.lastRestJoints,
  );

  const handCoord = new Float32Array(n * 4);
  const fingerCoord = new Float32Array(n * 4);
  const ageT = smoothstep(35, 78, params.age ?? 34);

  const sr = Math.max(0.015, skinColor[0]);
  const sgC = Math.max(0.010, skinColor[1]);
  const sb = Math.max(0.008, skinColor[2]);
  const skinLuma = 0.2126 * sr + 0.7152 * sgC + 0.0722 * sb;
  // Glabrous palmar skin has significantly lower melanin than dorsal skin across ALL ethnicities;
  // on dark skin tones (Fitzpatrick V-VI), palmoplantar hypopigmentation yields a distinctly lighter,
  // warm rosy-tan palm contrasting naturally against the dark dorsal hand & wrist!
  const darkTone = 1 - smoothstep(0.04, 0.30, skinLuma);
  const oliveBoost = smoothstep(0.04, 0.22, skinLuma) * (1 - smoothstep(0.28, 0.52, skinLuma));
  const palmTargetMul = [
    mix(1.12 + 0.14 * oliveBoost, Math.min(3.3, (sr + 0.135) / sr), darkTone),
    mix(1.09 + 0.09 * oliveBoost, Math.min(3.5, (sgC + 0.078) / sgC), darkTone),
    mix(1.10 + 0.09 * oliveBoost, Math.min(3.6, (sb + 0.056) / sb), darkTone),
  ];

  // Refine proximal MCP skin weights on this geometry's own skin attributes (NEVER mutating
  // `people.rig`) so vertices proximal to the actual MCP bone pivot cannot seesaw outward into a
  // sharp beak/horn when the pinky or fingers flex into a clenched fist, while keeping a smooth
  // gradient over the 5th metacarpal head so no rigid ulnar step forms.
  let weightsAdjusted = false;
  for (const side of SIDES) {
    const H = hands[side];
    const bHand = H.handBoneIdx;
    for (let fi = 1; fi < FINGERS.length; fi++) {
      const F = H.fingers[FINGERS[fi]];
      const bMcp = F.bones[0];
      const rawJ0 = F.rawJoints[0];
      const sg0 = F.segs[0];
      const loAl = fi === 4 ? -0.0054 : -0.0085;
      const hiAl = fi === 4 ? 0.0042 : 0.0025;
      for (let i = 0; i < n; i++) {
        const o = i * 4;
        let slotMcp = -1, slotHand = -1, slotZero = -1;
        for (let k = 0; k < 4; k++) {
          const b = si.array[o + k], w = sw.array[o + k];
          if (b === bMcp && w > 0.005) slotMcp = k;
          else if (b === bHand && w > 0) slotHand = k;
          else if (w <= 1e-6 && slotZero < 0) slotZero = k;
        }
        if (slotMcp < 0) continue;
        const dx = pos.getX(i) - rawJ0[0], dy = pos.getY(i) - rawJ0[1], dz = pos.getZ(i) - rawJ0[2];
        const alBone = dx * sg0.along[0] + dy * sg0.along[1] + dz * sg0.along[2];
        if (alBone >= hiAl) continue;
        const wMax = smoothstep(loAl, hiAl, alBone);
        const wCur = sw.array[o + slotMcp];
        if (wCur <= wMax) continue;
        const excess = wCur - wMax;
        if (slotHand >= 0) {
          sw.array[o + slotMcp] = wMax;
          sw.array[o + slotHand] += excess;
          weightsAdjusted = true;
        } else if (slotZero >= 0) {
          si.array[o + slotZero] = bHand;
          sw.array[o + slotMcp] = wMax;
          sw.array[o + slotZero] = excess;
          weightsAdjusted = true;
        }
        if (weightsAdjusted) {
          let wSum = 0;
          for (let k = 0; k < 4; k++) wSum += sw.array[o + k];
          if (wSum > 1e-6) for (let k = 0; k < 4; k++) sw.array[o + k] /= wSum;
        }
      }
    }
  }
  if (weightsAdjusted) {
    si.needsUpdate = true;
    sw.needsUpdate = true;
  }

  const boneSide = new Int8Array(rig.names.length);
  const boneRole = new Int8Array(rig.names.length);
  for (const side of SIDES) {
    const s = side === 'left' ? 1 : -1;
    const H = hands[side];
    if (H.twist3Idx >= 0) { boneSide[H.twist3Idx] = s; boneRole[H.twist3Idx] = 1; }
    if (H.twist2Idx >= 0) { boneSide[H.twist2Idx] = s; boneRole[H.twist2Idx] = 1; }
    boneSide[H.handBoneIdx] = s; boneRole[H.handBoneIdx] = 2;
    for (let fi = 0; fi < FINGERS.length; fi++) {
      const F = H.fingers[FINGERS[fi]];
      for (let k = 0; k < 3; k++) {
        boneSide[F.bones[k]] = s;
        boneRole[F.bones[k]] = 3 + fi * 3 + k;
      }
    }
  }

  // Pre-scan triangles to detect every vertex touching a multi-finger interdigital web triangle
  const domFreeFi = new Int8Array(n).fill(-1);
  const webBridge = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    let bestFi = -1, bestW = 0, secW = 0;
    const fw = [0, 0, 0, 0, 0];
    for (let k = 0; k < 4; k++) {
      const br = boneRole[si.array[i * 4 + k]];
      const w = sw.array[i * 4 + k];
      if (br >= 3 && w > 0) {
        const fi = Math.floor((br - 3) / 3);
        const seg = (br - 3) % 3;
        if (!(fi === 0 && seg === 0)) fw[fi] += w;
      }
    }
    for (let fi = 0; fi < 5; fi++) {
      if (fw[fi] > bestW) { secW = bestW; bestW = fw[fi]; bestFi = fi; }
      else if (fw[fi] > secW) { secW = fw[fi]; }
    }
    if (bestW > 0.04) domFreeFi[i] = bestFi;
    if (secW > 0.015) webBridge[i] = 1;
  }
  const idxAttr = geometry.getIndex();
  if (idxAttr) {
    const idxArr = idxAttr.array;
    for (let t = 0; t < idxArr.length; t += 3) {
      const a = idxArr[t], b = idxArr[t + 1], c = idxArr[t + 2];
      const fa = domFreeFi[a], fb = domFreeFi[b], fc = domFreeFi[c];
      if ((fa >= 0 && fb >= 0 && fa !== fb) || (fb >= 0 && fc >= 0 && fb !== fc) || (fc >= 0 && fa >= 0 && fc !== fa)) {
        webBridge[a] = 1; webBridge[b] = 1; webBridge[c] = 1;
      }
    }
  }

  const evalFingerFrame = (F, segIdx, x, y, z, nx, ny, nz) => {
    const sg = F.segs[segIdx];
    const sc = F.segCenters[segIdx];
    const fDor = clamp(nx * sg.dorsal[0] + ny * sg.dorsal[1] + nz * sg.dorsal[2], -1, 1);
    const d0 = dot3([x - F.segs[0].origin[0], y - F.segs[0].origin[1], z - F.segs[0].origin[2]], F.segs[0].along) / F.segs[0].len;
    const d1 = dot3([x - F.segs[1].origin[0], y - F.segs[1].origin[1], z - F.segs[1].origin[2]], F.segs[1].along) / F.segs[1].len;
    const d2 = dot3([x - F.segs[2].origin[0], y - F.segs[2].origin[1], z - F.segs[2].origin[2]], F.segs[2].along) / Math.max(0.005, F.distSpan);

    let vF;
    if (F.isThumb) {
      if (segIdx === 0) vF = clamp(1.0 + d1, 0.35, 1.05);
      else if (segIdx === 1) vF = d1 < 0.0 ? 1.0 + d1 : d1 > 1.0 ? 2.0 + Math.max(0, d2) : 1.0 + d1;
      else vF = d2 < 0.0 ? 2.0 + d2 : 2.0 + clamp(d2, 0, 1.05);
    } else if (segIdx === 0) {
      vF = d0 < 1.0 ? clamp(d0, -0.5, 1.0) : 1.0 + Math.max(0, d1);
    } else if (segIdx === 1) {
      vF = d1 < 0.0 ? 1.0 + d1 : d1 > 1.0 ? 2.0 + Math.max(0, d2) : 1.0 + d1;
    } else {
      vF = d2 < 0.0 ? 2.0 + d2 : 2.0 + clamp(d2, 0, 1.05);
    }

    const dp = [x - sg.origin[0], y - sg.origin[1], z - sg.origin[2]];
    const al = dot3(dp, sg.along);
    const localCS = segIdx === 2 ? F.sampleSlice(al).cS : sc.cS;
    const localHW = segIdx === 2 ? F.sampleSlice(al).halfW : sc.halfW;
    const sRel = dot3(dp, sg.side) - localCS;
    // Unsigned radial distance from finger centerline (0=center .. 1.2=lateral border/web):
    // keeping BOTH sides of every interdigital web >= +1.0 guarantees linear triangle interpolation
    // across web-straddling triangles NEVER crosses 0.0!
    const uEdge = clamp(Math.abs(sRel) / Math.max(0.0032, localHW), 0.0, 1.2);
    return { fDor, vF, uEdge, al, dp };
  };

  for (let i = 0; i < n; i++) {
    let wLeft = 0, wRight = 0, wPalm = 0, wWrist = 0, wFingerTotal = 0, wFreeFinger = 0;
    let bestRole = -1, bestRoleW = 0;
    let f0 = 0, f1 = 0, f2 = 0, f3 = 0, f4 = 0;
    const fSlots = [];
    for (let k = 0; k < 4; k++) {
      const b = si.array[i * 4 + k];
      const w = sw.array[i * 4 + k];
      if (w <= 0) continue;
      const bs = boneSide[b];
      if (bs === 0) continue;
      if (bs > 0) wLeft += w; else wRight += w;
      const br = boneRole[b];
      if (br === 1) wWrist += w;
      else if (br === 2) wPalm += w;
      else if (br >= 3) {
        wFingerTotal += w;
        const fi = Math.floor((br - 3) / 3);
        const seg = (br - 3) % 3;
        // Thumb segment 0 (`thumb_1`) is the metacarpal inside the thenar eminence (palm!),
        // NOT a free finger phalanx — keeping it in palm eliminates thenar digital-crease artifacts!
        if (fi === 0 && seg === 0) {
          wPalm += w;
        } else {
          wFreeFinger += w;
        }
        if (fi === 0) f0 += w;
        else if (fi === 1) f1 += w;
        else if (fi === 2) f2 += w;
        else if (fi === 3) f3 += w;
        else f4 += w;
        fSlots.push(fi, seg, w);
        if (w > bestRoleW) { bestRoleW = w; bestRole = br; }
      }
    }

    const wHand = wLeft + wRight;
    if (wHand < 0.02) {
      fingerCoord[i * 4] = -0.5;
      continue;
    }

    const side = wLeft >= wRight ? 'left' : 'right';
    const H = hands[side];
    const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
    const nx = nrm.getX(i), ny = nrm.getY(i), nz = nrm.getZ(i);
    const [uH, vH] = H.toPalmUV(x, y, z);

    const wristMask = smoothstep(-0.38, -0.15, vH);
    const handMask = clamp(wristMask * (wPalm + wFingerTotal + wWrist * smoothstep(-0.34, -0.10, vH)), 0, 1);

    const fWeights = [f0, f1, f2, f3, f4];
    let topFi = -1, topFW = 0, secFW = 0;
    for (let fi = 0; fi < 5; fi++) {
      if (fWeights[fi] > topFW) { secFW = topFW; topFW = fWeights[fi]; topFi = fi; }
      else if (fWeights[fi] > secFW) { secFW = fWeights[fi]; }
    }

    let nearestFi = topFi;
    if (nearestFi < 0) {
      let bestD2 = Infinity;
      for (let fi = 0; fi < 5; fi++) {
        const j1 = H.fingers[FINGERS[fi]].joints[fi === 0 ? 1 : 0];
        const d2 = (x - j1[0]) ** 2 + (y - j1[1]) ** 2 + (z - j1[2]) ** 2;
        if (d2 < bestD2) { bestD2 = d2; nearestFi = fi; }
      }
    }

    const F = H.fingers[FINGERS[nearestFi]];
    const segIdx = (topFi === nearestFi && bestRole >= 3) ? (bestRole - 3) % 3 : 0;

    // Smoothly blend finger coordinates across ALL influencing bones so web triangles never jump!
    let fDorBlend = 0, vFinger = 0, uEdge = 0;
    if (fSlots.length > 0 && wFingerTotal > 1e-4) {
      for (let q = 0; q < fSlots.length; q += 3) {
        const qFi = fSlots[q], qSeg = fSlots[q + 1], qW = fSlots[q + 2] / wFingerTotal;
        const fr = evalFingerFrame(H.fingers[FINGERS[qFi]], qSeg, x, y, z, nx, ny, nz);
        fDorBlend += fr.fDor * qW;
        vFinger += fr.vF * qW;
        uEdge += fr.uEdge * qW;
      }
    } else {
      const fr = evalFingerFrame(F, segIdx, x, y, z, nx, ny, nz);
      fDorBlend = fr.fDor;
      vFinger = fr.vF;
      uEdge = fr.uEdge;
    }

    // Smooth free-finger mask (0 across palm including thumb thenar eminence -> 1 on free digits)
    let fingerMask = smoothstep(0.15, 0.72, wFreeFinger);
    let dorsalFactor = clamp(nx * H.dorsal[0] + ny * H.dorsal[1] + nz * H.dorsal[2], -1, 1);
    dorsalFactor = mix(dorsalFactor, fDorBlend, fingerMask);

    // Protect EVERY interdigital web triangle (especially ring-pinky!) from crease artifacts:
    // keep uEdge >= 1.15 across both sides of multi-finger web triangles and damp base crease mask.
    const multiMix = Math.max(
      webBridge[i] ? 1.0 : 0.0,
      smoothstep(0.015, 0.16, secFW / Math.max(1e-4, topFW + secFW)),
    );
    const inWebHeight = 1.0 - smoothstep(0.32, 0.56, vFinger);
    const webLock = multiMix * inWebHeight;
    if (webLock > 0.001) {
      uEdge = Math.max(uEdge, mix(uEdge, 1.18, webLock));
    }

    const tipFactor = smoothstep(2.20, 2.88, vFinger) * fingerMask;
    let webFactor = 0.0;
    if (!F.isThumb && vFinger > -0.10 && vFinger < 0.42) {
      webFactor = smoothstep(0.45, 0.95, uEdge)
        * smoothstep(-0.10, 0.08, vFinger) * (1 - smoothstep(0.18, 0.42, vFinger)) * fingerMask;
    } else if (F.isThumb && vFinger > 0.35 && vFinger < 1.10) {
      webFactor = 0.65 * smoothstep(0.40, 0.95, uEdge) * gauss(vFinger - 0.72, 0.25) * fingerMask;
    }

    // Nail zone mask marks the sculpted nail bed + proximal cuticle fold + lateral nail walls
    let nailZone = 0.0;
    if (segIdx === 2 && fingerMask > 0.25 && dorsalFactor > 0.10) {
      const sg = F.segs[2];
      const dp = [x - sg.origin[0], y - sg.origin[1], z - sg.origin[2]];
      const al = dot3(dp, sg.along);
      const sl = F.sampleSlice(al);
      const lat = dot3(dp, sg.side) - sl.cS;
      const bedLen = Math.max(0.004, F.nailEndAttached - F.nailStart);
      const vBed = (al - F.nailStart) / bedLen;
      const halfNW = Math.min(F.nailWidth * 0.50, sl.halfW * 0.80);
      const uLat = Math.abs(lat) / Math.max(0.0024, halfNW);
      const vEff = vBed - 0.14 * uLat * uLat;
      const inBed = smoothstep(-0.18, 0.06, vEff) * (1 - smoothstep(0.95, 1.15, vBed))
        * (1 - smoothstep(0.88, 1.24, uLat));
      nailZone = clamp(inBed * smoothstep(0.10, 0.42, dorsalFactor), 0, 1);
    }

    handCoord[i * 4] = uH;
    handCoord[i * 4 + 1] = vH;
    handCoord[i * 4 + 2] = dorsalFactor;
    handCoord[i * 4 + 3] = handMask;

    fingerCoord[i * 4] = vFinger;
    fingerCoord[i * 4 + 1] = uEdge;
    fingerCoord[i * 4 + 2] = fingerMask;
    fingerCoord[i * 4 + 3] = nailZone;

    if (handMask <= 0.005) continue;

    // -----------------------------------------------------------------------
    // PHYSIOLOGICAL HAND COLOR ZONES (complexion-accurate across all skin tones)
    // -----------------------------------------------------------------------
    let tr = 1.0, tg = 1.0, tb = 1.0;

    // 1. Dorsal-to-palmar pigmentation transition gated strictly distal to the wrist crease
    //    so pale glabrous palm color never bleeds onto the volar forearm.
    const palmGlabrousV = smoothstep(-0.015, 0.065, vH);
    const palmMask = smoothstep(0.22, -0.36, dorsalFactor) * palmGlabrousV;
    const dorsalMask = smoothstep(-0.18, 0.40, dorsalFactor);
    // Smooth subtle lateral rosy-to-warm vascular transition along radial/ulnar borders
    const borderBelt = Math.exp(-0.5 * (dorsalFactor / 0.38) ** 2) * (1 - 0.32 * fingerMask) * palmGlabrousV;

    // Dorsal skin: subtle natural solar warmth matching forearm cleanly
    tr *= 1.0 + 0.008 * dorsalMask + 0.022 * borderBelt;
    tg *= 1.0 + 0.002 * dorsalMask - 0.012 * borderBelt;
    tb *= 1.0 - 0.010 * dorsalMask - 0.018 * borderBelt;

    // Glabrous palm & volar fingers: distinctly paler/rosier even on olive and deep skin tones
    tr *= mix(1.0, palmTargetMul[0], palmMask);
    tg *= mix(1.0, palmTargetMul[1], palmMask);
    tb *= mix(1.0, palmTargetMul[2], palmMask);

    // 2. Delicate rosy capillary flush on palmar pads & fingertip pulps
    const palmPadFlush = palmMask * (
      0.48 * gauss(uH - 0.60, 0.35) * gauss(vH - 0.32, 0.29)
      + 0.56 * gauss(uH + 0.66, 0.29) * gauss(vH - 0.35, 0.33)
      + 0.52 * gauss(vH - 0.85, 0.14) * (1 - smoothstep(0.88, 1.15, Math.abs(uH)))
      + 0.78 * tipFactor
    );
    tr *= 1.0 + 0.036 * palmPadFlush;
    tg *= 1.0 - 0.034 * palmPadFlush;
    tb *= 1.0 - 0.022 * palmPadFlush;

    // 3. Subtle vascular warmth over dorsal knuckles & periungual nail folds
    const mcpFlush = dorsalMask * gauss(vH - 0.96, 0.11) * (1 - smoothstep(0.82, 1.12, Math.abs(uH)));
    const pipFlush = dorsalMask * fingerMask * gauss(vFinger - 1.0, 0.22);
    const dipFlush = dorsalMask * fingerMask * gauss(vFinger - 2.0, 0.23);
    const periungualFlush = nailZone * 0.62 + dorsalMask * tipFactor * 0.36;
    const jointRosy = Math.min(1.0, 0.50 * mcpFlush + 0.52 * pipFlush + 0.44 * dipFlush + 0.52 * periungualFlush);
    tr *= 1.0 + 0.026 * jointRosy;
    tg *= 1.0 - 0.032 * jointRosy;
    tb *= 1.0 - 0.026 * jointRosy;

    // 4. Anatomical AO in interdigital webs & slight central palmar hollow
    const hollowAO = palmMask * 0.032 * Math.exp(-0.5 * (((uH + 0.04) / 0.36) ** 2 + ((vH - 0.44) / 0.27) ** 2));
    const webAO = webFactor * 0.105;
    const ao = hollowAO + webAO;
    tr *= 1.0 - 0.78 * ao;
    tg *= 1.0 - 1.00 * ao;
    tb *= 1.0 - 1.05 * ao;

    const oldR = col.getX(i), oldG = col.getY(i), oldB = col.getZ(i);
    col.setXYZ(
      i,
      mix(oldR, tr, handMask),
      mix(oldG, tg, handMask),
      mix(oldB, tb, handMask),
    );

    // -----------------------------------------------------------------------
    // VELVETY SATIN HAND SKIN PARAMETERS (NATURAL DIELECTRIC SHEEN ON DARK & FAIR SKIN)
    // -----------------------------------------------------------------------
    const handRough = clamp(mix(0.640, 0.585, palmMask) + 0.035 * ageT - 0.015 * tipFactor, 0.48, 0.80);
    const thinEdge = clamp(
      0.58 * webFactor
      + 0.48 * tipFactor
      + 0.20 * fingerMask * smoothstep(0.55, 0.96, uEdge),
      0,
      1,
    );
    const handTrans = clamp(0.10 + 0.24 * thinEdge, 0.09, 0.38);
    const handOil = clamp(mix(0.028, 0.034, palmMask) * (1 - 0.10 * ageT), 0.024, 0.045);
    const handMicro = 0.0;

    sp.setXYZW(
      i,
      mix(sp.getX(i), handRough, handMask),
      mix(sp.getY(i), handTrans, handMask),
      mix(sp.getZ(i), handOil, handMask),
      handMask >= 0.88 ? 0.0 : mix(sp.getW(i), handMicro, handMask),
    );
  }

  col.needsUpdate = true;
  sp.needsUpdate = true;
  geometry.setAttribute('handCoord', new THREE.BufferAttribute(handCoord, 4));
  geometry.setAttribute('fingerCoord', new THREE.BufferAttribute(fingerCoord, 4));
  return hands;
}

// ---------------------------------------------------------------------------
// 3. Dedicated C-Infinity Sub-Pixel GLSL Hand Micro-Anatomy Shader
// ---------------------------------------------------------------------------

/**
 * Injected into `createRealisticSkinMaterial` for the body mesh (`!isHead`).
 * Uses skin-anchored coordinates, C-infinity analytical curves, and Nyquist-bandlimited derivatives:
 *   - Fine organically branched palmar flexion creases (life, head, heart, fate, radial thenar &
 *     hypothenar fanning lines, plus rich multi-scale secondary palmar crease web)
 *   - Wrist flexion creases (rascettes) & delicate superficial volar wrist veins
 *   - Organic wavy volar digital flexion creases (palmar-digital, double PIP, DIP) with thumb-base
 *     collar eliminated and multi-finger interdigital webs 100% artifact-free
 *   - Delicate transverse wrapping skin creases along radial & ulnar hand borders (Image 3)
 *   - Gently arched multi-fold transverse PIP & DIP dorsal knuckle wrinkles
 *   - Velvety dorsal & lateral Langer's-line polygonal micro-skin vs. palmar friction ridges
 *   - Delicate C-infinity subcutaneous dorsal venous arch & soft periungual cuticle occlusion
 */
export const HAND_SKIN_GLSL = /* glsl */`
float hbHandCreaseLip;

// Fine organic dermal crease profile: crisp narrow core + gentle shallow trough.
float hbOrganicCrease( float d, float halfW, float fw ) {
  float w = max( halfW, fw * 1.30 );
  float core = exp( -pow( d / w, 1.85 ) );
  float broad = 0.24 * exp( -pow( d / ( w * 1.95 ), 2.0 ) );
  float aa = smoothstep( halfW * 6.0, halfW * 1.05, fw );
  return ( core + broad ) * aa;
}

// Physical crease fold returning vec2: x = sulcus V-trough depth, y = flanking compression pillow lip.
vec2 hbCreaseFold( float d, float halfW, float fw ) {
  float w = max( halfW, fw * 1.25 );
  float core = exp( -pow( d / w, 1.78 ) );
  float broad = 0.26 * exp( -pow( d / ( w * 1.92 ), 2.0 ) );
  float lip = 0.26 * exp( -pow( ( d - w * 2.15 ) / ( w * 1.15 ), 2.0 ) );
  float aa = smoothstep( halfW * 6.2, halfW * 1.02, fw );
  return vec2( ( core + broad ) * aa, lip * aa );
}

// Domain-warped directional finite-length linear dermal striae lattice.
float hbLinearStriae( vec2 p, vec2 dir, float pitch, float segPitch, float seed, float fw, float sharpness ) {
  vec2 d = normalize( dir );
  vec2 t = vec2( -d.y, d.x );
  float u = dot( p, d );
  float v = dot( p, t );
  float warp = ( cgNoise( vec3( u * 3.8 + seed, v * 3.8, seed * 0.7 ) ) - 0.5 ) * 0.55;
  float wave = 1.0 - abs( sin( ( u * pitch + warp ) * 3.14159 ) );
  float line = pow( max( 0.0, wave ), sharpness );
  float segEnv = smoothstep( 0.24, 0.74, cgNoise( vec3( u * pitch * 0.22 + 3.1, v * segPitch + seed * 1.3, 1.9 ) ) );
  float aa = smoothstep( 0.048, 0.005, fw * pitch );
  return line * segEnv * aa;
}

// Silky fine dorsal & lateral hand Langer's-line polygonal micro-skin [~0.37 mm pitch, gentle relief].
float hbVelvetDorsalSkin( vec3 restP ) {
  vec3 w = vec3(
    cgNoise( restP * 780.0 + 1.7 ) - 0.5,
    cgNoise( restP * 780.0 + 11.3 ) - 0.5,
    cgNoise( restP * 780.0 + 23.9 ) - 0.5
  ) * 0.00034;
  vec3 p = ( restP + w ) * 2650.0;
  float f1 = abs( sin( ( p.x * 0.84 + p.y * 0.54 + p.z * 0.40 ) * 3.14159 ) );
  float f2 = abs( sin( ( p.x * -0.52 + p.y * 0.85 - p.z * 0.46 ) * 3.14159 ) );
  float f3 = abs( sin( ( p.x * 0.24 - p.y * 0.44 + p.z * 0.86 ) * 3.14159 ) );
  float p1 = smoothstep( 0.0, 0.76, f1 );
  float p2 = smoothstep( 0.0, 0.76, f2 );
  float p3 = smoothstep( 0.0, 0.80, f3 );
  float cell = p1 * p2 * ( 0.76 + 0.24 * p3 );
  float grain = cgNoise( restP * 3200.0 + 4.3 ) - 0.5;
  return ( cell - 0.50 ) * 0.70 + grain * 0.30;
}

// Compute complete hand micro-anatomy: returns vec4 [heightMeters, creaseDarken, veinMask, roughBoost].
vec4 hbEvalHandDetail( vec4 handC, vec4 fingerC, vec3 restP, float ageT, float viewDist ) {
  // Hoist ALL screen-space derivatives into uniform control flow before any branch or return.
  float fwUV = length( fwidth( handC.xy ) );
  float fwVF = fwidth( fingerC.x );
  float pixMm = length( fwidth( restP ) ) * 1000.0;
  hbHandCreaseLip = 0.0;

  float hMask = handC.w;
  if ( hMask < 0.005 ) return vec4( 0.0 );

  float nearMacro = 1.0 - smoothstep( 0.75, 2.8, viewDist );
  float nearMid = 1.0 - smoothstep( 1.2, 4.2, viewDist );

  vec2 uv = handC.xy; // skin-anchored: uHand in [-1, 1.3], vHand 0=wrist .. 1=middle MCP
  float dorsal = handC.z; // -1 palm .. +1 dorsal
  float palmW = smoothstep( 0.18, -0.22, dorsal );
  float dorsalW = smoothstep( -0.10, 0.28, dorsal );
  float borderW = exp( -pow( dorsal / 0.36, 2.0 ) );
  float vF = fingerC.x; // skin-anchored: <0 palm, 0 MCP, 1 PIP, 2 DIP, 3 tip
  float uF = fingerC.y; // unsigned [0..1.2] radial distance from finger centerline
  float fMask = fingerC.z;
  float nailZone = fingerC.w;

  // Multi-scale organic dermal domain warp so every crease looks biological, never CAD-drawn.
  float nA = cgNoise( restP * 48.0 + 2.1 ) - 0.5;
  float nB = cgNoise( restP * 48.0 + 17.4 ) - 0.5;
  float nC = cgNoise( restP * 92.0 + 8.3 ) - 0.5;
  float nFine = cgNoise( restP * 175.0 + 5.7 ) - 0.5;
  vec2 uvW = uv + vec2( nA, nB ) * 0.042 + vec2( nC, -nC ) * 0.017 + vec2( nFine, -nFine ) * 0.009;

  float heightM = 0.0;
  float creaseDark = 0.0;
  float creaseLip = 0.0;
  float veinMask = 0.0;
  float roughAdd = 0.0;

  // -------------------------------------------------------------------------
  // 1. TIER 1 & TIER 3: FULL-SPAN PALMAR CREASES + CROSS-HATCHED LINEAR LATTICE
  // -------------------------------------------------------------------------
  float inPalm = palmW * smoothstep( -0.04, 0.045, uv.y ) * ( 1.0 - smoothstep( 0.90, 1.03, uv.y ) ) * ( 1.0 - smoothstep( 0.25, 0.85, fMask ) );
  if ( inPalm > 0.001 && nearMid > 0.005 ) {
    // A. Full-span Thenar crease sweeping from radial thumb-index margin down to central carpal base.
    vec2 lifeDelta = ( uvW - vec2( 0.94, 0.04 ) ) / vec2( 0.84, 0.70 );
    float lifeRad = length( lifeDelta );
    float dLife = abs( lifeRad - 1.0 ) * 0.72;
    float lifeEnv = smoothstep( 0.01, 0.09, uv.y ) * ( 1.0 - smoothstep( 0.68, 0.80, uv.y ) )
      * smoothstep( 0.02, 0.16, uv.x );
    vec2 fLife = hbCreaseFold( dLife, 0.0115, fwUV ) * lifeEnv * 0.96;
    // Feathered secondary medial & carpal branches diverging organically around the thenar ball.
    float uLifeFork = 0.30 - 0.56 * ( uvW.y - 0.16 ) + 0.035 * sin( uvW.y * 8.5 );
    vec2 fLifeFork = hbCreaseFold( abs( uvW.x - uLifeFork ), 0.0085, fwUV )
      * smoothstep( 0.10, 0.24, uv.y ) * ( 1.0 - smoothstep( 0.44, 0.58, uv.y ) ) * 0.42;
    vec2 fLifeCarpal = hbCreaseFold( abs( ( lifeRad - 0.90 ) * 0.68 ), 0.0080, fwUV )
      * smoothstep( 0.04, 0.12, uv.y ) * ( 1.0 - smoothstep( 0.34, 0.48, uv.y ) ) * smoothstep( 0.08, 0.22, uv.x ) * 0.38;

    // B. Proximal transverse crease converging near the radial thenar origin and sweeping to hypothenar.
    float vHeadCurve = 0.55 + 0.19 * uvW.x - 0.035 * uvW.x * uvW.x;
    float headSlope = 0.19 - 0.07 * uvW.x;
    float dHead = abs( uvW.y - vHeadCurve ) * inversesqrt( 1.0 + headSlope * headSlope );
    float headEnv = smoothstep( -0.78, -0.45, uv.x ) * ( 1.0 - smoothstep( 0.76, 0.92, uv.x ) );
    vec2 fHead = hbCreaseFold( dHead, 0.0112, fwUV ) * headEnv * 0.94;
    float vHeadFork = 0.48 + 0.11 * uvW.x - 0.045 * uvW.x * uvW.x;
    vec2 fHeadFork = hbCreaseFold( abs( uvW.y - vHeadFork ), 0.0082, fwUV )
      * smoothstep( -0.76, -0.48, uv.x ) * ( 1.0 - smoothstep( -0.14, 0.08, uv.x ) ) * 0.40;

    // C. Distal transverse crease from ulnar border under 5th MCP up toward index-middle web.
    float vHeartCurve = 0.76 + 0.165 * uvW.x + 0.025 * uvW.x * uvW.x;
    float heartSlope = 0.165 + 0.05 * uvW.x;
    float dHeart = abs( uvW.y - vHeartCurve ) * inversesqrt( 1.0 + heartSlope * heartSlope );
    float heartEnv = smoothstep( -1.04, -0.78, uv.x ) * ( 1.0 - smoothstep( 0.36, 0.56, uv.x ) );
    vec2 fHeart = hbCreaseFold( dHeart, 0.0118, fwUV ) * heartEnv * 0.96;
    float vHeartBranch = 0.79 + 0.24 * uvW.x;
    vec2 fHeartBranch = hbCreaseFold( abs( uvW.y - vHeartBranch ), 0.0082, fwUV )
      * smoothstep( -0.14, 0.06, uv.x ) * ( 1.0 - smoothstep( 0.42, 0.60, uv.x ) ) * 0.42;

    // D. Broken median longitudinal Fate crease intersecting both transverse creases + Apollo/hypothenar lines.
    float fateBreak = 0.60 + 0.40 * cgNoise( restP * 72.0 + 2.9 );
    float uFateCurve = -0.02 + 0.10 * sin( ( uvW.y - 0.18 ) * 4.8 );
    vec2 fFate = hbCreaseFold( abs( uvW.x - uFateCurve ), 0.0096, fwUV )
      * smoothstep( 0.06, 0.20, uv.y ) * ( 1.0 - smoothstep( 0.72, 0.85, uv.y ) ) * 0.48 * fateBreak;
    float uApollo = -0.34 + 0.16 * ( uvW.y - 0.42 );
    vec2 fApollo = hbCreaseFold( abs( uvW.x - uApollo ), 0.0086, fwUV )
      * smoothstep( 0.36, 0.50, uv.y ) * ( 1.0 - smoothstep( 0.74, 0.86, uv.y ) ) * 0.34;
    float uMerc = -0.58 + 0.24 * ( uvW.y - 0.18 );
    vec2 fMerc = hbCreaseFold( abs( uvW.x - uMerc ), 0.0080, fwUV )
      * smoothstep( 0.16, 0.30, uv.y ) * ( 1.0 - smoothstep( 0.52, 0.64, uv.y ) ) * 0.30;

    // E. Tier 3: Cross-hatched finite-length linear dermal striae replacing wormy isotropic noise.
    float thMask = smoothstep( 0.22, 0.52, uv.x ) * smoothstep( 0.04, 0.20, uv.y ) * ( 1.0 - smoothstep( 0.62, 0.80, uv.y ) );
    float thCross1 = hbLinearStriae( uvW, vec2( 0.82, 0.57 ), 13.5, 4.2, 2.3, fwUV, 3.8 );
    float thCross2 = hbLinearStriae( uvW, vec2( -0.46, 0.89 ), 11.0, 3.6, 7.1, fwUV, 4.2 );
    float thHatch = ( thCross1 * 0.68 + thCross2 * 0.52 ) * thMask;

    // Three-family central & hypothenar criss-cross web [22 deg, 68 deg, 122 deg].
    float hypMask = smoothstep( -0.26, -0.56, uv.x ) * smoothstep( 0.04, 0.20, uv.y ) * ( 1.0 - smoothstep( 0.70, 0.84, uv.y ) );
    float web22 = hbLinearStriae( uvW, vec2( 0.927, 0.375 ), 12.5, 3.8, 11.4, fwUV, 4.2 );
    float web68 = hbLinearStriae( uvW, vec2( 0.375, 0.927 ), 15.0, 4.4, 17.9, fwUV, 4.4 );
    float web122 = hbLinearStriae( uvW, vec2( -0.530, 0.848 ), 18.5, 5.1, 23.2, fwUV, 4.8 );
    float palmWeb = ( web22 * 0.52 + web68 * 0.46 + web122 * 0.36 ) * ( 0.55 + 0.55 * hypMask );

    // Distal sub-MCP longitudinal stress lines descending from the finger bases.
    float subMcpMask = smoothstep( 0.64, 0.80, uv.y ) * ( 1.0 - smoothstep( 0.90, 0.99, uv.y ) ) * ( 1.0 - smoothstep( 0.86, 1.08, abs( uv.x ) ) );
    float subMcpLines = hbLinearStriae( uvW, vec2( 0.98, 0.18 ), 19.0, 5.5, 31.7, fwUV, 4.6 ) * subMcpMask * 0.48;

    float secLine = clamp( thHatch * 0.85 + palmWeb * 0.82 + subMcpLines * 1.38, 0.0, 1.35 );

    vec2 majFold = fLife + fLifeFork + fLifeCarpal + fHead + fHeadFork + fHeart + fHeartBranch + fFate + fApollo + fMerc;
    float major = clamp( majFold.x, 0.0, 1.35 );
    float lip = clamp( majFold.y + secLine * 0.16, 0.0, 0.95 );
    heightM -= ( major * 0.00034 + secLine * 0.000160 ) * inPalm * nearMid;
    heightM += lip * 0.000125 * inPalm * nearMid;
    creaseDark += ( major * 0.34 + secLine * 0.195 ) * inPalm * nearMid;
    creaseLip += lip * inPalm * nearMid;
    roughAdd += ( major * 0.115 + secLine * 0.072 - lip * 0.036 ) * inPalm * nearMid;
  }

  // -------------------------------------------------------------------------
  // 2. TIER 2: FULL-WIDTH WRIST FLEXION CREASES [RASCETA] & VOLAR WRIST VEINS
  // -------------------------------------------------------------------------
  float inWrist = palmW * smoothstep( -0.28, -0.16, uv.y ) * ( 1.0 - smoothstep( 0.05, 0.14, uv.y ) )
    * ( 1.0 - smoothstep( 0.76, 1.04, abs( uv.x - 0.05 ) ) );
  if ( inWrist > 0.001 && nearMid > 0.005 ) {
    float wCurve = -0.022 * ( uvW.x - 0.08 ) * ( uvW.x - 0.08 );
    vec2 wr1 = hbCreaseFold( abs( uvW.y - ( -0.012 + wCurve ) ), 0.012, fwUV ) * 1.05;
    vec2 wr2 = hbCreaseFold( abs( uvW.y - ( -0.078 + wCurve ) ), 0.012, fwUV ) * 0.90;
    vec2 wr3 = hbCreaseFold( abs( uvW.y - ( -0.146 + wCurve ) ), 0.011, fwUV ) * 0.62;
    // Oblique radial/ulnar wrist fan lines at lateral ends of the bracelet creases.
    float latW = smoothstep( 0.36, 0.68, abs( uv.x - 0.05 ) );
    float wrFan = hbLinearStriae( uvW, vec2( 0.45 * sign( uv.x + 1e-4 ), 0.89 ), 16.0, 4.0, 41.3, fwUV, 4.2 ) * latW * 0.45;
    // Plump transverse inter-crease skin pillow between distal r1 and middle r2 creases.
    float wristPillow = exp( -pow( ( uvW.y - ( -0.045 + wCurve ) ) / 0.024, 2.0 ) ) * ( 1.0 - smoothstep( 0.70, 0.98, abs( uv.x - 0.05 ) ) );
    vec2 wrTot = wr1 + wr2 + wr3;
    float wCrease = ( wrTot.x + wrFan ) * inWrist * nearMid;
    float wLip = ( wrTot.y + wristPillow * 0.65 ) * inWrist * nearMid;
    heightM -= wCrease * 0.00038;
    heightM += ( wrTot.y * 0.000120 + wristPillow * 0.000105 ) * inWrist * nearMid;
    creaseDark += wCrease * 0.36;
    creaseLip += wLip * 0.90;
    roughAdd += ( wCrease * 0.105 - wristPillow * 0.030 ) * inWrist * nearMid;

    // Subtle bluish-teal superficial volar flexor veins visible through thin distal forearm skin.
    float wVeinEnv = smoothstep( -0.30, -0.16, uv.y ) * ( 1.0 - smoothstep( -0.01, 0.07, uv.y ) );
    float wv1 = exp( -pow( ( uvW.x - ( 0.16 + 0.06 * sin( uvW.y * 8.0 ) ) ) / 0.072, 2.0 ) );
    float wv2 = exp( -pow( ( uvW.x - ( -0.18 - 0.05 * cos( uvW.y * 7.0 ) ) ) / 0.078, 2.0 ) ) * 0.84;
    float wv3 = exp( -pow( ( uvW.x - ( 0.01 + 0.04 * sin( uvW.y * 9.5 + 1.2 ) ) ) / 0.058, 2.0 ) ) * 0.65;
    veinMask = max( veinMask, max( max( wv1, wv2 ), wv3 ) * wVeinEnv * inWrist * 0.68 );
  }

  // -------------------------------------------------------------------------
  // 3. TIER 4: VOLAR DIGITAL CREASES, INTER-CREASE BAND & VOLAR THUMB CREASES
  // -------------------------------------------------------------------------
  float inVolarFinger = smoothstep( 0.28, -0.18, dorsal ) * smoothstep( 0.18, 0.78, fMask ) * smoothstep( 0.06, 0.18, vF );
  if ( inVolarFinger > 0.001 && nearMid > 0.005 ) {
    float isThumb = smoothstep( 0.62, 0.98, uv.x ) * ( 1.0 - smoothstep( 0.76, 0.96, uv.y ) );
    float waveMain = nA * 0.040 + nC * 0.022 + nFine * 0.018;
    float waveAlt = nB * 0.036 - nC * 0.020 + nFine * 0.016;
    float bowV = 0.028 * ( uF * uF );
    float vFW = vF + waveMain + bowV;
    float vFW2 = vF + waveAlt + bowV * 0.80;
    float orgMod = 0.78 + 0.34 * cgNoise( restP * 115.0 + 6.4 );

    // Strict radial safety keeps interdigital webs clean because uF >= 1.15 across all webs.
    float baseSafe = smoothstep( 0.58, 0.94, fMask ) * ( 1.0 - smoothstep( 0.44, 0.76, uF ) ) * ( 1.0 - isThumb );
    float jointSafe = 1.0 - smoothstep( 0.66, 0.96, uF );

    // Paired basal palmar-digital creases.
    vec2 fBase1 = hbCreaseFold( abs( vFW - 0.225 ), 0.022, fwVF ) * 0.80 * baseSafe * orgMod;
    vec2 fBase2 = hbCreaseFold( abs( vFW2 - 0.295 ), 0.018, fwVF ) * 0.48 * baseSafe;

    // Paired finger PIP creases + subtle warm taupe-brown inter-crease skin band.
    float pipSplit = 0.056 + 0.014 * nA;
    vec2 fPip1 = hbCreaseFold( abs( vFW - ( 1.0 - pipSplit ) ), 0.022, fwVF ) * 0.96 * jointSafe * ( 1.0 - isThumb ) * orgMod;
    vec2 fPip2 = hbCreaseFold( abs( vFW2 - ( 1.0 + pipSplit ) ), 0.021, fwVF ) * 0.86 * jointSafe * ( 1.0 - isThumb );
    float pipBand = exp( -pow( ( vFW - 1.0 ) / 0.068, 2.0 ) ) * 0.36 * jointSafe * ( 1.0 - isThumb );

    // Clear paired oblique volar thumb MCP & IP creases strictly gated to volar thumb surface.
    float volarThumbGate = isThumb * smoothstep( 0.02, -0.44, dorsal ) * ( 1.0 - smoothstep( 0.40, 0.74, uF ) );
    float thumbMcpCurve = 1.01 + 0.05 * nA + 0.032 * uF;
    vec2 fThMcp1 = hbCreaseFold( abs( vFW - thumbMcpCurve ), 0.026, fwVF ) * 0.72 * volarThumbGate;
    vec2 fThMcp2 = hbCreaseFold( abs( vFW2 - ( thumbMcpCurve + 0.072 ) ), 0.022, fwVF ) * 0.46 * volarThumbGate;

    float dipSafe = mix( jointSafe, volarThumbGate * 0.92, isThumb );
    vec2 fDip1 = hbCreaseFold( abs( vFW - 1.985 ), 0.022, fwVF ) * 0.92 * dipSafe * orgMod;
    vec2 fDip2 = hbCreaseFold( abs( vFW2 - 2.052 ), 0.018, fwVF ) * 0.48 * dipSafe;
    float thIpBand = exp( -pow( ( vFW - 2.018 ) / 0.056, 2.0 ) ) * 0.24 * volarThumbGate;

    // Fine longitudinal phalangeal striae across middle & proximal finger pads.
    float fPadLines = hbLinearStriae( vec2( uF, vF ), vec2( 0.97, 0.24 ), 11.5, 4.2, 53.1, fwVF, 4.5 )
      * 0.26 * ( 1.0 - smoothstep( 0.68, 0.95, uF ) ) * ( 1.0 - smoothstep( 2.08, 2.38, vF ) );

    vec2 digFold = fBase1 + fBase2 + fPip1 + fPip2 + fThMcp1 + fThMcp2 + fDip1 + fDip2;
    float vDigit = clamp( digFold.x + fPadLines, 0.0, 1.28 ) * inVolarFinger * nearMid;
    float vLip = clamp( digFold.y, 0.0, 0.85 ) * inVolarFinger * nearMid;
    heightM -= vDigit * 0.00034;
    heightM += vLip * 0.000115;
    creaseDark += ( vDigit * 0.36 + ( pipBand + thIpBand ) * inVolarFinger * nearMid * 0.25 );
    creaseLip += vLip;
    roughAdd += vDigit * 0.105 - vLip * 0.034;
  }

  // -------------------------------------------------------------------------
  // 4. RADIAL & ULNAR BORDER WRAPPING CREASES
  // -------------------------------------------------------------------------
  if ( borderW > 0.02 && nearMid > 0.005 ) {
    float sideEdge = smoothstep( 0.40, 0.76, abs( uv.x ) ) * smoothstep( -0.14, 0.06, uv.y ) * ( 1.0 - smoothstep( 1.05, 1.24, uv.y ) );
    float bAA = smoothstep( 0.036, 0.004, fwUV );
    float bWarp = cgFbm( restP * 58.0 + 3.2 ) * 3.8 + nA * 1.4;
    float bEnv1 = smoothstep( 0.28, 0.72, cgNoise( restP * 52.0 + 7.1 ) );
    float bEnv2 = smoothstep( 0.30, 0.74, cgNoise( restP * 78.0 + 19.3 ) );
    float bPhase1 = uv.y * 22.0 + ( uv.x > 0.0 ? -uv.x : uv.x ) * 4.8 + bWarp;
    float bPhase2 = uv.y * 36.0 + ( uv.x > 0.0 ? -uv.x : uv.x ) * 7.2 - bWarp * 0.85;
    float bCr1 = pow( max( 0.0, 1.0 - abs( sin( bPhase1 * 3.14159 ) ) ), 4.2 ) * bEnv1 * 0.85;
    float bCr2 = pow( max( 0.0, 1.0 - abs( sin( bPhase2 * 3.14159 ) ) ), 4.8 ) * bEnv2 * 0.55;
    float sidePalmCrease = ( bCr1 + bCr2 ) * sideEdge * borderW * bAA * nearMid;
    float latFinger = fMask * smoothstep( 0.36, 0.78, uF ) * borderW * smoothstep( 0.20, 0.55, vF );
    float lfPip = hbOrganicCrease( abs( ( vF - 1.0 ) + nFine * 0.032 ), 0.028, fwVF ) * 0.68;
    float lfPip2 = hbOrganicCrease( abs( ( vF - 1.08 ) + nC * 0.026 ), 0.022, fwVF ) * 0.44;
    float lfDip = hbOrganicCrease( abs( ( vF - 2.0 ) + nFine * 0.028 ), 0.025, fwVF ) * 0.56;
    float lfPhal = pow( max( 0.0, 1.0 - abs( sin( ( vF * 8.5 + bWarp * 0.65 ) * 3.14159 ) ) ), 4.5 ) * bEnv2 * 0.42 * smoothstep( 0.06, 0.012, fwVF );
    float latFingerCrease = ( lfPip + lfPip2 + lfDip + lfPhal ) * latFinger * nearMid;

    float latTotal = clamp( sidePalmCrease + latFingerCrease, 0.0, 1.0 );
    heightM -= latTotal * 0.00023;
    creaseDark += latTotal * 0.135;
    roughAdd += latTotal * 0.072;
  }

  // -------------------------------------------------------------------------
  // 5. DORSAL KNUCKLE FOLDS: GENTLY ARCHED MULTI-FOLD TRANSVERSE CREASES
  // -------------------------------------------------------------------------
  float inDorsalFinger = dorsalW * fMask * smoothstep( 0.22, 0.52, vF );
  if ( inDorsalFinger > 0.001 && nearMid > 0.005 ) {
    float latFade = 1.0 - smoothstep( 0.38, 0.86, uF );
    float bow = -0.062 * ( uF * uF ) + nA * 0.032 + nFine * 0.016;
    float kOrg = 0.78 + 0.34 * cgNoise( restP * 110.0 + 3.2 );

    float yPip = ( vF - 1.0 ) + bow;
    float pF1 = hbOrganicCrease( abs( yPip + 0.140 ), 0.018, fwVF ) * 0.50;
    float pF2 = hbOrganicCrease( abs( yPip + 0.068 ), 0.020, fwVF ) * 0.84;
    float pF3 = hbOrganicCrease( abs( yPip - 0.004 ), 0.021, fwVF ) * 0.96;
    float pF4 = hbOrganicCrease( abs( yPip - 0.076 ), 0.020, fwVF ) * 0.82;
    float pF5 = hbOrganicCrease( abs( yPip - 0.145 ), 0.017, fwVF ) * 0.44;
    float pipPad = 0.16 * exp( -pow( yPip / 0.085, 2.0 ) ) * cos( yPip * 86.0 ) * smoothstep( 0.055, 0.012, fwVF );
    float pipFolds = ( pF1 + pF2 + pF3 + pF4 + pF5 ) * latFade * kOrg;

    float yDip = ( vF - 2.0 ) + bow * 0.85;
    float dF1 = hbOrganicCrease( abs( yDip + 0.080 ), 0.019, fwVF ) * 0.58;
    float dF2 = hbOrganicCrease( abs( yDip - 0.002 ), 0.020, fwVF ) * 0.80;
    float dF3 = hbOrganicCrease( abs( yDip - 0.078 ), 0.017, fwVF ) * 0.46;
    float dipFolds = ( dF1 + dF2 + dF3 ) * latFade * kOrg * ( 1.0 - nailZone );

    float ageMul = 0.84 + 0.58 * ageT;
    float kFolds = clamp( pipFolds + dipFolds, 0.0, 1.20 ) * ageMul * inDorsalFinger * nearMid;
    heightM -= kFolds * 0.00023;
    heightM += pipPad * latFade * 0.00007 * ageMul * inDorsalFinger * nearMid;
    creaseDark += kFolds * 0.112;
    roughAdd += kFolds * 0.075;
  }

  float inMcp = dorsalW * smoothstep( 0.80, 0.92, uv.y ) * ( 1.0 - smoothstep( 1.05, 1.15, uv.y ) );
  if ( inMcp > 0.001 && nearMid > 0.005 ) {
    float mcpArch = 0.98 - 0.06 * ( uvW.x - 0.35 ) * ( uvW.x - 0.35 ) - 0.11 * smoothstep( 0.0, -0.85, uvW.x );
    float mF1 = hbOrganicCrease( abs( uvW.y - ( mcpArch - 0.032 ) ), 0.014, fwUV ) * 0.62;
    float mF2 = hbOrganicCrease( abs( uvW.y - ( mcpArch + 0.012 ) ), 0.014, fwUV ) * 0.58;
    float mF3 = hbOrganicCrease( abs( uvW.y - ( mcpArch + 0.052 ) ), 0.013, fwUV ) * 0.42;
    float mcpLat = ( 1.0 - smoothstep( 0.84, 1.08, abs( uv.x ) ) );
    float mcpFolds = ( mF1 + mF2 + mF3 ) * mcpLat * ( 0.72 + 0.62 * ageT ) * inMcp * nearMid;
    heightM -= mcpFolds * 0.00018;
    creaseDark += mcpFolds * 0.095;
    roughAdd += mcpFolds * 0.06;
  }

  // -------------------------------------------------------------------------
  // 6. C-INFINITY SUBCUTANEOUS DORSAL VENOUS NETWORK
  // -------------------------------------------------------------------------
  float inDorsalHand = dorsalW * smoothstep( -0.14, 0.06, uv.y ) * ( 1.0 - smoothstep( 0.82, 0.96, uv.y ) );
  if ( inDorsalHand > 0.001 ) {
    vec2 vUv = uv + vec2( nA, nB ) * 0.075;
    float uV1 = 0.06 - 0.54 * smoothstep( -0.05, 0.78, vUv.y ) + 0.065 * sin( vUv.y * 5.2 );
    float uV2 = 0.14 + 0.44 * smoothstep( -0.02, 0.78, vUv.y ) - 0.055 * sin( vUv.y * 4.8 + 1.1 );
    float uV3 = -0.12 - 0.14 * smoothstep( 0.10, 0.76, vUv.y ) + 0.045 * cos( vUv.y * 6.0 );
    float vArchY = 0.58 - 0.065 * cos( ( vUv.x - 0.04 ) * 3.4 );

    float eV = smoothstep( -0.06, 0.12, uv.y ) * ( 1.0 - smoothstep( 0.68, 0.86, uv.y ) );
    float eArch = smoothstep( -0.48, -0.26, uv.x ) * ( 1.0 - smoothstep( 0.34, 0.54, uv.x ) );
    float vProfile = max(
      max(
        exp( -pow( ( vUv.x - uV1 ) / 0.060, 2.0 ) ) * eV,
        exp( -pow( ( vUv.x - uV2 ) / 0.064, 2.0 ) ) * eV * 0.92
      ),
      max(
        exp( -pow( ( vUv.x - uV3 ) / 0.052, 2.0 ) ) * smoothstep( 0.12, 0.28, uv.y ) * ( 1.0 - smoothstep( 0.64, 0.82, uv.y ) ) * 0.72,
        exp( -pow( ( vUv.y - vArchY ) / 0.048, 2.0 ) ) * eArch * 0.78
      )
    );
    float ageVein = 0.78 + 0.65 * ageT;
    float dVein = vProfile * inDorsalHand * ageVein;
    veinMask = max( veinMask, dVein );
    heightM += dVein * 0.00025 * nearMid;
  }

  // -------------------------------------------------------------------------
  // 7. TIER 5: DORSAL MICRO-SKIN vs. CONTINUOUS-FLOW PALMAR FRICTION RIDGES
  // -------------------------------------------------------------------------
  if ( nearMacro > 0.005 ) {
    float grainW = smoothstep( -0.34, 0.14, dorsal );
    if ( grainW > 0.01 ) {
      float aaDorsal = smoothstep( 0.52, 0.08, pixMm );
      float dSkin = hbVelvetDorsalSkin( restP ) * grainW * aaDorsal * nearMacro * ( 1.0 - 0.85 * nailZone );
      heightM += dSkin * ( 0.000020 + 0.000028 * ageT );
      creaseDark += max( 0.0, -dSkin ) * 0.018 * grainW * aaDorsal * nearMacro;
      roughAdd += max( 0.0, -dSkin ) * 0.036 * grainW * aaDorsal * nearMacro;
    }

    if ( palmW > 0.01 ) {
      float aaPalm = smoothstep( 0.42, 0.07, pixMm );
      float tipW = smoothstep( 2.08, 2.34, vF ) * fMask;
      // Curved elliptical whorl/loop ridge field on all 5 distal fingertip pulps.
      vec2 fp = vec2( uF * 0.62, ( vF - 2.60 ) * 1.08 );
      float pTip = length( fp ) * 26.0 + nA * 1.3;
      // Arched transverse-oblique palmar dermatoglyphic flow over palm & MCP cushions.
      vec2 pp = uvW + vec2( 0.0, 0.16 * sin( uvW.x * 2.8 ) + 0.08 * cgFbm( restP * 55.0 ) );
      float pPalm = ( pp.x * 92.0 + pp.y * 124.0 + restP.z * 850.0 );
      float rTip = sin( pTip * 3.14159 );
      float rPalm = sin( pPalm * 3.14159 );
      float ridges = mix( rPalm * 0.58, rTip, tipW ) * 0.5 * palmW * aaPalm * nearMacro * smoothstep( -0.02, 0.06, uv.y );
      heightM += ridges * 0.000022;
      // Fold unresolved friction-ridge variance into velvety-matte palmar roughness.
      roughAdd += ( 1.0 - aaPalm * aaPalm ) * 0.028 * palmW * smoothstep( -0.02, 0.06, uv.y );
    }
  }

  // -------------------------------------------------------------------------
  // 8. SOFT PERIUNGUAL CUTICLE / LATERAL NAIL FOLD MICRO-OCCLUSION
  // -------------------------------------------------------------------------
  if ( nailZone > 0.01 ) {
    float edgeRing = smoothstep( 0.15, 0.65, nailZone ) * ( 1.0 - 0.45 * smoothstep( 0.72, 0.98, nailZone ) );
    creaseDark += edgeRing * 0.050;
    roughAdd += edgeRing * 0.045;
  }

  hbHandCreaseLip = clamp( creaseLip * hMask, 0.0, 0.95 );
  return vec4( heightM * hMask, clamp( creaseDark * hMask, 0.0, 0.78 ), clamp( veinMask * hMask, 0.0, 0.90 ), clamp( roughAdd * hMask, 0.0, 0.30 ) );
}

// Per-pixel Wallace's line melanin transition, 5-zone palmar perfusion, crease pigmentation, and Bier mottling.
vec3 hbApplyHandChromophores( vec3 baseCol, vec4 handC, vec4 fingerC, vec4 handVal, float creaseLip, vec3 restP, float melShield ) {
  float hMask = handC.w;
  if ( hMask < 0.005 ) return baseCol;

  vec2 uv = handC.xy;
  float dorsal = handC.z;
  float vF = fingerC.x;
  float uF = fingerC.y;
  float fMask = fingerC.z;
  float handLum = dot( baseCol, vec3( 0.2126, 0.7152, 0.0722 ) );
  float veinVis = smoothstep( 0.025, 0.24, handLum );
  float wCurve = -0.022 * ( uv.x - 0.08 ) * ( uv.x - 0.08 );

  vec3 col = baseCol;

  // 1. Wallace's line & distal wrist rasceta melanin boundary.
  float proxWrist = smoothstep( 0.025 + wCurve, -0.045 + wCurve, uv.y ) * smoothstep( 0.30, -0.25, dorsal ) * ( 1.0 - fMask );
  float latFingerMel = fMask * smoothstep( 0.58, 0.96, uF ) * smoothstep( -0.32, 0.14, dorsal );
  float latPalmMel = ( 1.0 - fMask ) * smoothstep( 0.74, 1.04, abs( uv.x ) ) * smoothstep( -0.36, 0.16, dorsal ) * smoothstep( -0.04, 0.08, uv.y );
  float wallaceMel = clamp( max( proxWrist * 0.94, max( latFingerMel * 0.78, latPalmMel * 0.72 ) ), 0.0, 1.0 );
  col *= mix( vec3( 1.0 ), exp( -vec3( 0.56, 0.96, 1.40 ) * ( 0.34 + 0.18 * melShield ) ), wallaceMel * hMask );

  // 2. Five-zone palmar perfusion [aponeurosis blanching, hypothenar/thenar, MCP cushions, glomus tips].
  float palmPerfW = smoothstep( 0.20, -0.24, dorsal ) * smoothstep( -0.01 + wCurve, 0.07 + wCurve, uv.y ) * hMask;
  if ( palmPerfW > 0.005 ) {
    float mottVis = 0.58 + 0.42 * smoothstep( 0.02, 0.20, handLum );
    float apon = exp( -pow( ( uv.x + 0.02 ) / 0.30, 2.0 ) - pow( ( uv.y - 0.51 ) / 0.17, 2.0 ) ) * ( 1.0 - fMask );
    float hypo = exp( -pow( ( uv.x + 0.56 ) / 0.30, 2.0 ) - pow( ( uv.y - 0.31 ) / 0.28, 2.0 ) ) * ( 1.0 - fMask );
    float thenar = exp( -pow( ( uv.x - 0.58 ) / 0.32, 2.0 ) - pow( ( uv.y - 0.32 ) / 0.25, 2.0 ) ) * ( 1.0 - fMask );
    float m1 = exp( -pow( ( uv.x - 0.70 ) / 0.20, 2.0 ) - pow( ( uv.y - 0.86 ) / 0.11, 2.0 ) );
    float m2 = exp( -pow( ( uv.x - 0.22 ) / 0.20, 2.0 ) - pow( ( uv.y - 0.86 ) / 0.11, 2.0 ) );
    float m3 = exp( -pow( ( uv.x + 0.26 ) / 0.20, 2.0 ) - pow( ( uv.y - 0.81 ) / 0.11, 2.0 ) );
    float m4 = exp( -pow( ( uv.x + 0.68 ) / 0.19, 2.0 ) - pow( ( uv.y - 0.73 ) / 0.11, 2.0 ) );
    float mcpFlush = clamp( max( max( m1, m2 ), max( m3, m4 ) ), 0.0, 1.0 ) * ( 1.0 - fMask );
    float glomusTip = smoothstep( 2.05, 2.52, vF ) * fMask;
    float midPadBlanch = ( 1.0 - smoothstep( 0.42, 0.78, uF ) )
      * ( exp( -pow( ( vF - 0.62 ) / 0.22, 2.0 ) ) + exp( -pow( ( vF - 1.54 ) / 0.22, 2.0 ) ) ) * 0.62 * fMask;

    // Creamy-ivory keratin blanching in central hollow and mid-phalangeal pad centers.
    float blanch = clamp( apon * 0.94 + midPadBlanch * 0.68, 0.0, 1.0 );
    col *= mix( vec3( 1.0 ), vec3( 1.058, 1.066, 1.052 ), blanch * palmPerfW * mottVis );
    // Rich oxygenated hemoglobin flush on hypothenar heel, thenar eminence, MCP cushions, and glomus fingertips.
    float dHemePalm = clamp( hypo * 0.34 + thenar * 0.22 + mcpFlush * 0.24 + glomusTip * 0.44, 0.0, 0.50 );
    col *= exp( -dHemePalm * vec3( 0.05, 0.82, 0.68 ) * palmPerfW * mottVis );

    // Delicate 3-6 mm Bier spots & capillary reticulation across palm and volar pads.
    float pCapBroad = cgFbm( restP * 72.0 + 4.1 );
    float pCapMed = cgNoise( restP * 150.0 + 13.7 );
    float pCapFine = cgNoise( restP * 270.0 + 7.2 );
    float pBier1 = smoothstep( 0.54, 0.76, cgNoise( restP * 185.0 + 21.3 ) );
    float pBier2 = smoothstep( 0.56, 0.78, cgNoise( restP * 320.0 + 9.4 ) );
    float bierSpots = clamp( pBier1 * 0.78 + pBier2 * 0.52, 0.0, 1.0 );
    float pRosy = smoothstep( 0.32, 0.64, 0.42 * pCapBroad + 0.38 * pCapMed + 0.20 * pCapFine )
      * ( 1.0 - 0.82 * bierSpots );
    col *= mix( vec3( 1.0 ), vec3( 1.115, 0.840, 0.875 ), pRosy * 0.80 * palmPerfW * mottVis );
    col *= mix( vec3( 1.0 ), vec3( 1.115, 1.098, 1.072 ), bierSpots * 0.82 * palmPerfW * mottVis );
  }

  // 3. Crease sulcus warm taupe-brown Beer-Lambert pigmentation & compression-lip blanching.
  col *= exp( -handVal.y * vec3( 0.56, 0.80, 0.94 ) );
  col *= 1.0 + vec3( 0.048, 0.044, 0.038 ) * creaseLip;

  // 4. Delicate cool blue-teal subcutaneous veins on dorsal hand & volar wrist.
  col *= mix( vec3( 1.0 ), vec3( 0.64, 0.86, 0.96 ), handVal.z * 0.68 * veinVis );
  return col;
}
`;

/**
 * Pure CPU mirror of the upgraded palmar/wrist/digital crease model, Wallace's line rasceta
 * melanin boundary, and 5-zone palmar perfusion for quantitative verification.
 */
export function evalHandSkinDetailAt({
  u = 0,
  v = 0.5,
  dorsal = -1,
  vF = 0,
  uF = 0,
  fMask = 0,
  baseColor = [0.46, 0.31, 0.22],
  melShield = 0.72,
  age = 0,
} = {}) {
  const _fold = (d, halfW) => {
    const core = Math.exp(-((d / halfW) ** 1.78));
    const broad = 0.26 * Math.exp(-((d / (halfW * 1.92)) ** 2));
    const lip = 0.26 * Math.exp(-(((d - halfW * 2.15) / (halfW * 1.15)) ** 2));
    return [core + broad, lip];
  };
  const palmW = smoothstep(0.18, -0.22, dorsal);
  const inPalm = palmW * smoothstep(-0.04, 0.045, v) * (1 - smoothstep(0.90, 1.03, v)) * (1 - smoothstep(0.25, 0.85, fMask));
  let sulcus = 0, lip = 0, wristSulcus = 0, digitalSulcus = 0;
  let life = 0, head = 0, heart = 0, fate = 0;

  if (inPalm > 0.001) {
    const lifeRad = Math.hypot((u - 0.94) / 0.84, (v - 0.04) / 0.70);
    const lifeEnv = smoothstep(0.01, 0.09, v) * (1 - smoothstep(0.68, 0.80, v)) * smoothstep(0.02, 0.16, u);
    const fl = _fold(Math.abs(lifeRad - 1.0) * 0.72, 0.0115);
    life = fl[0] * lifeEnv * 0.96;

    const vHead = 0.55 + 0.19 * u - 0.035 * u * u;
    const hSlope = 0.19 - 0.07 * u;
    const fh = _fold(Math.abs(v - vHead) / Math.hypot(1, hSlope), 0.0112);
    head = fh[0] * smoothstep(-0.78, -0.45, u) * (1 - smoothstep(0.76, 0.92, u)) * 0.94;

    const vHeart = 0.76 + 0.165 * u + 0.025 * u * u;
    const htSlope = 0.165 + 0.05 * u;
    const fht = _fold(Math.abs(v - vHeart) / Math.hypot(1, htSlope), 0.0118);
    heart = fht[0] * smoothstep(-1.04, -0.78, u) * (1 - smoothstep(0.36, 0.56, u)) * 0.96;

    const uFate = -0.02 + 0.10 * Math.sin((v - 0.18) * 4.8);
    const ff = _fold(Math.abs(u - uFate), 0.0096);
    fate = ff[0] * smoothstep(0.06, 0.20, v) * (1 - smoothstep(0.72, 0.85, v)) * 0.48;

    sulcus += (life + head + heart + fate) * inPalm;
    lip += (fl[1] * lifeEnv * 0.96 + fh[1] * smoothstep(-0.78, -0.45, u) * (1 - smoothstep(0.76, 0.92, u)) * 0.94 + fht[1] * smoothstep(-1.04, -0.78, u) * (1 - smoothstep(0.36, 0.56, u)) * 0.96 + ff[1] * smoothstep(0.06, 0.20, v) * (1 - smoothstep(0.72, 0.85, v)) * 0.48) * inPalm;
  }

  const wCurve = -0.022 * (u - 0.08) * (u - 0.08);
  const inWrist = palmW * smoothstep(-0.28, -0.16, v) * (1 - smoothstep(0.05, 0.14, v)) * (1 - smoothstep(0.76, 1.04, Math.abs(u - 0.05)));
  if (inWrist > 0.001) {
    const r1 = _fold(Math.abs(v - (-0.012 + wCurve)), 0.012);
    const r2 = _fold(Math.abs(v - (-0.078 + wCurve)), 0.012);
    const r3 = _fold(Math.abs(v - (-0.146 + wCurve)), 0.011);
    wristSulcus = (r1[0] * 1.05 + r2[0] * 0.90 + r3[0] * 0.62) * inWrist;
    lip += (r1[1] * 1.05 + r2[1] * 0.90 + r3[1] * 0.62) * inWrist * 0.80;
    sulcus += wristSulcus;
  }

  const inVolarFinger = smoothstep(0.28, -0.18, dorsal) * smoothstep(0.18, 0.78, fMask) * smoothstep(0.06, 0.18, vF);
  if (inVolarFinger > 0.001) {
    const isThumb = smoothstep(0.62, 0.98, u) * (1 - smoothstep(0.76, 0.96, v));
    const jointSafe = 1 - smoothstep(0.66, 0.96, uF);
    const pip1 = _fold(Math.abs(vF - (1 - 0.056)), 0.022)[0] * 0.96 * jointSafe * (1 - isThumb);
    const pip2 = _fold(Math.abs(vF - (1 + 0.056)), 0.021)[0] * 0.86 * jointSafe * (1 - isThumb);
    const volarThumbGate = isThumb * smoothstep(0.02, -0.44, dorsal) * (1 - smoothstep(0.40, 0.74, uF));
    const thMcp = _fold(Math.abs(vF - (1.01 + 0.032 * uF)), 0.026)[0] * 0.72 * volarThumbGate;
    const thIp = _fold(Math.abs(vF - 1.985), 0.022)[0] * 0.84 * volarThumbGate;
    digitalSulcus = (pip1 + pip2 + thMcp + thIp) * inVolarFinger;
    sulcus += digitalSulcus;
  }

  // Chromophores: Wallace's line + 5-zone palmar perfusion.
  let [r, g, b] = baseColor;
  const proxWrist = smoothstep(0.025 + wCurve, -0.045 + wCurve, v) * smoothstep(0.30, -0.25, dorsal) * (1 - fMask);
  const latFingerMel = fMask * smoothstep(0.58, 0.96, uF) * smoothstep(-0.32, 0.14, dorsal);
  const wallaceMel = clamp(Math.max(proxWrist * 0.92, latFingerMel * 0.72), 0, 1);
  const mDepth = 0.22 + 0.12 * melShield;
  r *= mix(1, Math.exp(-0.56 * mDepth), wallaceMel);
  g *= mix(1, Math.exp(-0.96 * mDepth), wallaceMel);
  b *= mix(1, Math.exp(-1.40 * mDepth), wallaceMel);

  const palmPerfW = smoothstep(0.20, -0.24, dorsal) * smoothstep(-0.01 + wCurve, 0.07 + wCurve, v);
  const apon = Math.exp(-(((u + 0.02) / 0.30) ** 2) - (((v - 0.51) / 0.17) ** 2)) * (1 - fMask);
  const hypo = Math.exp(-(((u + 0.56) / 0.30) ** 2) - (((v - 0.31) / 0.28) ** 2)) * (1 - fMask);
  const thenar = Math.exp(-(((u - 0.58) / 0.32) ** 2) - (((v - 0.32) / 0.25) ** 2)) * (1 - fMask);
  const glomusTip = smoothstep(2.08, 2.55, vF) * fMask;
  const dHeme = clamp(hypo * 0.22 + thenar * 0.14 + glomusTip * 0.26, 0, 0.34);
  r *= mix(1, 1.040, apon * 0.88 * palmPerfW) * Math.exp(-dHeme * 0.05 * palmPerfW);
  g *= mix(1, 1.046, apon * 0.88 * palmPerfW) * Math.exp(-dHeme * 0.82 * palmPerfW);
  b *= mix(1, 1.032, apon * 0.88 * palmPerfW) * Math.exp(-dHeme * 0.68 * palmPerfW);

  const heightM = -sulcus * 0.00024 + lip * 0.000095 - age * 0.0;
  return {
    heightM,
    sulcus,
    lip,
    life,
    head,
    heart,
    fate,
    wristSulcus,
    digitalSulcus,
    wallaceMel,
    apon,
    hypo,
    thenar,
    glomusTip,
    color: [r, g, b],
  };
}

// ---------------------------------------------------------------------------
// 4. Photorealistic Procedural 512x512 Nail Textures (Complexion-True Keratin)
// ---------------------------------------------------------------------------

const NAIL_TEX_SIZE = 512;
const _nailTexCache = new Map();

const SRGB_LUT = Uint8Array.from({ length: 4097 }, (_, i) => {
  const x = i / 4096;
  return Math.round((x <= 0.0031308 ? x * 12.92 : 1.055 * (x ** (1 / 2.4)) - 0.055) * 255);
});
const toSrgbByte = (v) => SRGB_LUT[(clamp(v, 0, 1) * 4096 + 0.5) | 0];

/**
 * Generate shared 512x512 natural keratin fingernail maps faithfully adapted to complexion & sex:
 *   - `map`: complexion-true translucent dermal nail bed (rosy-peach on fair/medium skin, natural
 *     warm rose-taupe/brown on dark skin — NEVER bright Caucasian pink on dark hands!), delicate
 *     lunula half-moon, onychodermal band, organic curved smile line, and sheer translucent warm
 *     buff-ivory free edge (NEVER chalky opaque white paint!)
 *   - `bumpMap`: fine longitudinal keratin striations (~0.25 mm pitch) + subtle growth micro-waves
 *   - `roughnessMap`: refined natural keratin sheen at apex transitioning to satin cuticle & sulci
 */
export function createNailTextures(skinColor = [0.56, 0.34, 0.24], female = true) {
  const key = `${female ? 'f' : 'm'}:${skinColor.map((c) => Math.round(c * 48)).join(',')}`;
  if (_nailTexCache.has(key)) return _nailTexCache.get(key);

  const S = NAIL_TEX_SIZE;
  const rgba = new Uint8Array(S * S * 4);
  const bump = new Uint8Array(S * S * 4);
  const rough = new Uint8Array(S * S * 4);

  const sr = clamp(skinColor[0], 0.025, 0.85);
  const sg = clamp(skinColor[1], 0.015, 0.72);
  const sb = clamp(skinColor[2], 0.010, 0.65);
  const skinLuma = 0.2126 * sr + 0.7152 * sg + 0.0722 * sb;
  const lightT = smoothstep(0.03, 0.42, skinLuma);

  // Complexion-true vascular nail bed: translucent keratin lets dermal capillaries + skin tone
  // show through harmoniously (soft rose-peach on fair/medium; natural warm rose-umber on dark skin)
  const bedCol = [
    clamp(sr * mix(1.26, 0.97, lightT) + mix(0.024, 0.040, lightT), 0.075, 0.72),
    clamp(sg * mix(1.24, 0.89, lightT) + mix(0.016, 0.022, lightT), 0.036, 0.50),
    clamp(sb * mix(1.32, 0.95, lightT) + mix(0.016, 0.026, lightT), 0.032, 0.47),
  ];
  // Delicate deeper rosy-mauve onychodermal band right proximal to the smile line
  const onychoCol = [bedCol[0] * 0.89, bedCol[1] * 0.76, bedCol[2] * 0.78];
  // Soft translucent milky-rose lunula half-moon at base (clear on thumb, faded per-digit in shader)
  const lunulaCol = [
    clamp(bedCol[0] + mix(0.045, 0.125, lightT), 0.12, 0.84),
    clamp(bedCol[1] + mix(0.048, 0.200, lightT), 0.09, 0.74),
    clamp(bedCol[2] + mix(0.046, 0.200, lightT), 0.085, 0.71),
  ];
  // Delicate sheer warm-ivory free edge on fair/medium skin; harmonized translucent buff-taupe on dark skin
  const tipBoost = female ? 1.0 : 0.88;
  const tipCol = [
    clamp((bedCol[0] * 0.30 + mix(0.095, 0.47, lightT)) * tipBoost, 0.11, 0.66),
    clamp((bedCol[1] * 0.28 + mix(0.080, 0.46, lightT)) * tipBoost, 0.088, 0.59),
    clamp((bedCol[2] * 0.26 + mix(0.068, 0.41, lightT)) * tipBoost, 0.074, 0.52),
  ];
  // Seamless warm proximal cuticle eponychium transition matching periungual dorsal skin (zero dark ring!)
  const cuticleCol = [sr * 1.01, sg * 0.96, sb * 0.95];

  for (let y = 0; y < S; y++) {
    const v = y / (S - 1);
    for (let x = 0; x < S; x++) {
      const u = (x / (S - 1)) * 2 - 1;
      const edge = Math.abs(u);

      const nLong = noise3(u * 14.0 + 3.1, v * 2.2, 1.4);
      const nFine = noise3(u * 48.0 + 9.2, v * 7.5, 4.7);
      const nMicro = noise3(u * 110.0 + 1.3, v * 16.0, 8.2);

      // 1. Crisp, refined concave U-shaped smile line hugging the soft-squoval free edge with a
      //    graceful thin crescent (~11% center) terminating cleanly at the distal corners (Images 1 & 4!)
      const smileV = (female ? 0.886 : 0.914) - (female ? 0.096 : 0.064) * (edge ** 2.25) + (nLong - 0.5) * 0.008;
      const freeEdge = smoothstep(smileV - 0.020, smileV + 0.016, v);

      // 2. Delicate rosy onychodermal band right behind the smile line
      const onycho = gauss(v - (smileV - 0.026), 0.018) * (1 - freeEdge * 0.88) * (1 - 0.24 * edge);

      // 3. Refined compact lunula half-moon crescent (thumb-strength template; modulated per digit in shader!)
      const lunDist = Math.hypot(u * 1.02, (v - 0.015) * 3.55);
      const lunula = (1 - smoothstep(0.32, 0.68, lunDist + (nLong - 0.5) * 0.04))
        * smoothstep(0.015, 0.08, v);

      // 4. Seamless soft proximal cuticle blend + ultra-delicate sulcus shading (zero hard dark rim!)
      const cuticleRim = 1 - smoothstep(0.0, 0.070, v);
      const cuticleGroove = gauss(v - 0.038, 0.018);
      const sideSulcus = smoothstep(0.76, 1.0, edge) * (1 - 0.72 * freeEdge);

      // 5. Fine longitudinal keratin striations (delicate natural sheen, never corduroy stripes)
      const stria1 = Math.sin(u * 84.0 + (nLong - 0.5) * 2.4);
      const stria2 = Math.sin(u * 176.0 + 1.7 + (nFine - 0.5) * 1.8);
      const growthWave = Math.sin(v * 26.0 + nLong * 1.8) * 0.16;

      const bedVar = 0.965 + 0.06 * nLong + 0.030 * (nFine - 0.5);
      let r = bedCol[0] * bedVar;
      let g = bedCol[1] * bedVar;
      let b = bedCol[2] * bedVar;

      const centerFlush = (1 - edge * edge) * (1 - freeEdge) * smoothstep(0.16, 0.48, v);
      r *= 1 + 0.042 * centerFlush;
      g *= 1 - 0.026 * centerFlush;
      b *= 1 - 0.018 * centerFlush;

      const oW = onycho * 0.34;
      r = mix(r, onychoCol[0], oW);
      g = mix(g, onychoCol[1], oW);
      b = mix(b, onychoCol[2], oW);

      const lW = lunula * 0.46;
      r = mix(r, lunulaCol[0], lW);
      g = mix(g, lunulaCol[1], lW);
      b = mix(b, lunulaCol[2], lW);

      // Delicate sheer warm-ivory free-edge rim (crisp smile line, soft natural translucency)
      const tipBright = 0.97 + 0.04 * smoothstep(smileV, 1.0, v) + 0.018 * (nFine - 0.5);
      const fW = freeEdge * (female ? 0.65 : 0.50);
      r = mix(r, tipCol[0] * tipBright, fW);
      g = mix(g, tipCol[1] * tipBright, fW);
      b = mix(b, tipCol[2] * tipBright, fW);

      const cW = cuticleRim * 0.60;
      r = mix(r, cuticleCol[0], cW);
      g = mix(g, cuticleCol[1], cW);
      b = mix(b, cuticleCol[2], cW);

      const ao = 1 - 0.022 * sideSulcus - 0.024 * cuticleGroove;
      r *= ao; g *= ao * 0.996; b *= ao * 0.993;

      const idx = (y * S + x) * 4;
      rgba[idx] = toSrgbByte(r);
      rgba[idx + 1] = toSrgbByte(g);
      rgba[idx + 2] = toSrgbByte(b);
      rgba[idx + 3] = 255;

      const bVal = clamp(0.5 + 0.13 * stria1 + 0.06 * stria2 + 0.04 * growthWave + 0.04 * (nMicro - 0.5) - 0.06 * cuticleGroove, 0, 1);
      const bByte = Math.round(bVal * 255);
      bump[idx] = bump[idx + 1] = bump[idx + 2] = bByte;
      bump[idx + 3] = 255;

      const baseR = female ? 0.25 : 0.36;
      const rVal = clamp(
        baseR + 0.26 * cuticleRim + 0.13 * freeEdge + 0.06 * sideSulcus + 0.025 * Math.abs(stria1) + 0.02 * (nFine - 0.5),
        0.18,
        0.68,
      );
      const rByte = Math.round(rVal * 255);
      rough[idx] = rough[idx + 1] = rough[idx + 2] = rByte;
      rough[idx + 3] = 255;
    }
  }

  const makeTex = (data, srgb) => {
    const tex = new THREE.DataTexture(data, S, S, THREE.RGBAFormat);
    if (srgb) tex.colorSpace = THREE.SRGBColorSpace;
    tex.wrapS = tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.generateMipmaps = true;
    tex.minFilter = THREE.LinearMipmapLinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.anisotropy = 8;
    tex.userData.shared = true;
    tex.needsUpdate = true;
    return tex;
  };

  const out = {
    map: makeTex(rgba, true),
    bumpMap: makeTex(bump, false),
    roughnessMap: makeTex(rough, false),
    lunulaDiff: [
      Math.max(0, lunulaCol[0] - bedCol[0]),
      Math.max(0, lunulaCol[1] - bedCol[1]),
      Math.max(0, lunulaCol[2] - bedCol[2]),
    ],
  };
  _nailTexCache.set(key, out);
  return out;
}

// ---------------------------------------------------------------------------
// 5. Closed Solid 3D Rounded Keratin Fingernails Seated Conformally to Beds
// ---------------------------------------------------------------------------

/**
 * Build 10 high-resolution, closed solid 3D curved keratin fingernails with smooth soft-squoval /
 * rounded-oval silhouettes, exact per-vertex direct raycasted conformal bed seating, smooth
 * laterally-interpolated free-edge domes (zero apex V-notch!), tucked proximal cuticle & lateral
 * nail walls, genuine per-digit lunula modulation, beveled rims, and rigid distal phalanx skinning.
 */
export function buildRealisticNails(positions, faces, rig, joints, params, skinColor, skeleton, handData = null) {
  const hands = handData ?? measureHands(positions, faces, rig, joints);
  const female = (params.sex ?? 'female') === 'female';

  const P = [], N = [], UV = [], C = [], LUN = [], SI = [], SW = [], I = [];
  const U_SEG = 18;
  const V_BED_SEGS = 14;
  const V_TIP_SEGS = 12;
  const V_SEG = V_BED_SEGS + V_TIP_SEGS;
  // Genuine anatomical per-digit lunula visibility: clear on thumb, delicate on index,
  // faint whisper on middle, nearly absent on ring & pinky (Reference Images 1 & 4)
  const LUNULA_BY_FINGER = [1.0, 0.42, 0.20, 0.05, 0.0];

  for (const side of SIDES) {
    const H = hands[side];
    for (let fi = 0; fi < FINGERS.length; fi++) {
      const F = H.fingers[FINGERS[fi]];
      const sg = F.segs[2];
      const boneIdx = F.bones[2];

      const nailW = F.nailWidth;
      const bedLen = Math.max(0.0055, F.nailEndAttached - F.nailStart);
      // Graceful natural feminine free edge (~1.4-1.7 mm on fingers, sleek ~0.95 mm on thumb so
      // thumb edge seats smoothly inside the thumb silhouette with zero corner glints!)
      const freeLen = nailW * (female ? (F.isThumb ? 0.092 : 0.172) : 0.072);
      const totalLen = bedLen + freeLen;
      const vAttachEnd = bedLen / totalLen;

      // Refined feminine soft-squoval / rounded-oval silhouette (Reference Images 1, 3, 4!):
      // smooth rounded parabolic proximal cuticle U-arc, parallel sides hugging paronychia cleanly
      // through v=0.805, then broad C-infinity soft-squoval free-edge arc (never pointy!).
      const vRings = [];
      const wRings = [];
      const halfWRings = [];
      const cSRings = [];
      const roundStart = female ? 0.805 : 0.825;
      const tipPow = female ? 3.15 : 3.35;

      const evalWidthFrac = (v) => {
        if (v < 0.22) {
          const t0 = v / 0.22;
          return 0.48 + 0.52 * (Math.sin(t0 * Math.PI * 0.5) ** 0.78);
        }
        if (v <= roundStart) {
          const t1 = (v - 0.22) / Math.max(0.05, roundStart - 0.22);
          return 1.00 - 0.018 * t1;
        }
        const tt = clamp((v - roundStart) / Math.max(0.05, 1.0 - roundStart), 0, 1) * 0.992;
        return 0.982 * (Math.max(0, 1 - (tt ** tipPow)) ** (1 / tipPow));
      };

      // Longitudinal schedule: uniform along attached bed, cosine-spaced along free edge
      for (let iv = 0; iv <= V_SEG; iv++) {
        let v;
        if (iv <= V_BED_SEGS) {
          v = (iv / V_BED_SEGS) * vAttachEnd;
        } else {
          const tt = (iv - V_BED_SEGS) / V_TIP_SEGS;
          const theta = tt * (Math.PI * 0.5);
          v = vAttachEnd + (1 - vAttachEnd) * Math.sin(theta);
        }
        vRings.push(v);
        wRings.push(evalWidthFrac(v));
      }

      // Smoothly anchor every ring's centerline & max half-width to the local tapering fingertip slice
      // using a smooth soft-minimum so there is NEVER a shoulder kink on wide/heavy hands!
      let attachRatio = 1.0;
      const softMin = (a, b, k) => {
        const h = clamp(0.5 + 0.5 * (b - a) / k, 0, 1);
        return mix(b, a, h) - k * h * (1 - h);
      };
      for (let iv = 0; iv <= V_SEG; iv++) {
        const v = vRings[iv];
        const al = F.nailStart + v * totalLen;
        // Follow distal fingertip centerline smoothly (keeps thumb free edge seated inside thumb profile!)
        const sl = F.sampleSlice(Math.min(al, F.tipAlong * 0.94));
        cSRings.push(sl.cS);
        const targetHW = nailW * 0.5 * wRings[iv];
        if (iv <= V_BED_SEGS) {
          const maxSafeHW = sl.halfW * 0.84;
          const hw = Math.min(maxSafeHW, softMin(targetHW, maxSafeHW, nailW * 0.06));
          halfWRings.push(hw);
          if (iv === V_BED_SEGS && targetHW > 1e-6) attachRatio = hw / targetHW;
        } else {
          const freeCap = F.isThumb ? sl.halfW * 0.76 : Infinity;
          halfWRings.push(Math.min(targetHW * attachRatio, freeCap));
        }
      }
      // 1-pass gentle smoothing on halfWRings around the attachment transition for silky edge flow
      {
        const prevHW = halfWRings.slice();
        for (let iv = 1; iv < V_SEG; iv++) {
          halfWRings[iv] = 0.22 * prevHW[iv - 1] + 0.56 * prevHW[iv] + 0.22 * prevHW[iv + 1];
        }
      }

      // Direct per-vertex conformal raycast on ALL attached bed vertices (U_SEG+1 x V_BED_SEGS+1)
      const bedSkinH = Array.from({ length: V_BED_SEGS + 1 }, () => new Float32Array(U_SEG + 1));
      const baseFallback = F.cD + F.fingerThick * 0.44;
      for (let iv = 0; iv <= V_BED_SEGS; iv++) {
        const al = F.nailStart + vRings[iv] * totalLen;
        const cSLocal = cSRings[iv];
        const hw = halfWRings[iv];
        // Center column first for guaranteed interior fallback
        let hCenter = raycastDorsalHeight(F.distTrisRaw, al, cSLocal);
        if (hCenter < -1) hCenter = raycastDorsalHeight(F.distTrisRaw, Math.max(F.nailStart, al - 0.0014), cSLocal);
        if (hCenter < -1) hCenter = iv > 0 ? bedSkinH[iv - 1][U_SEG >> 1] : baseFallback;
        bedSkinH[iv][U_SEG >> 1] = hCenter;

        for (let iu = 0; iu <= U_SEG; iu++) {
          if (iu === (U_SEG >> 1)) continue;
          const u = (iu / U_SEG) * 2 - 1;
          const lat = u * hw;
          let h = raycastDorsalHeight(F.distTrisRaw, al, cSLocal + lat);
          if (h < -1) {
            // Walk smoothly inward toward finger centerline and follow cylindrical wall dropoff
            let hIn = hCenter, fracFound = 0;
            for (let step = 18; step >= 1; step--) {
              const f = step / 20;
              const ht = raycastDorsalHeight(F.distTrisRaw, al, cSLocal + lat * f);
              if (ht > -1) { hIn = ht; fracFound = f; break; }
            }
            h = hIn - 0.55 * Math.abs(lat) * (1 - fracFound);
          }
          bedSkinH[iv][iu] = h;
        }
      }

      // Three light smoothing passes remove raw 3 mm mesh facet ripples while preserving exact seating
      for (let pass = 0; pass < 3; pass++) {
        const prev = bedSkinH.map((r) => Float32Array.from(r));
        for (let iv = 0; iv <= V_BED_SEGS; iv++) {
          const v0 = Math.max(0, iv - 1), v1 = Math.min(V_BED_SEGS, iv + 1);
          for (let iu = 0; iu <= U_SEG; iu++) {
            const u0 = Math.max(0, iu - 1), u1 = Math.min(U_SEG, iu + 1);
            bedSkinH[iv][iu] = 0.56 * prev[iv][iu]
              + 0.11 * (prev[v0][iu] + prev[v1][iu] + prev[iv][u0] + prev[iv][u1]);
          }
        }
      }

      // Smooth quadratic cross-section fit on proximal cuticle rows (iv=0..4) eliminates any coarse
      // skin-facet wobble along the cuticle intersection so the visible cuticle is a silky U-arc!
      for (let iv = 0; iv <= 4; iv++) {
        const blend = 1.0 - smoothstep(0, 5, iv);
        let s0 = 0, s2 = 0, s4 = 0, sy = 0, sy1 = 0, sy2 = 0;
        for (let iu = 0; iu <= U_SEG; iu++) {
          const u = (iu / U_SEG) * 2 - 1;
          const u2 = u * u;
          const y = bedSkinH[iv][iu];
          s0 += 1; s2 += u2; s4 += u2 * u2;
          sy += y; sy1 += u * y; sy2 += u2 * y;
        }
        const det = s0 * s4 - s2 * s2 || 1e-9;
        const c0 = (sy * s4 - sy2 * s2) / det;
        const c1 = sy1 / (s2 || 1e-9);
        const c2 = (s0 * sy2 - s2 * sy) / det;
        for (let iu = 0; iu <= U_SEG; iu++) {
          const u = (iu / U_SEG) * 2 - 1;
          const hFit = c0 + c1 * u + c2 * u * u;
          bedSkinH[iv][iu] = mix(bedSkinH[iv][iu], hFit, blend);
        }
      }

      // Per-column distal tangent slope (m height per m along) for smooth free-edge continuation
      const slopeU = new Float32Array(U_SEG + 1);
      const dAlSlope = Math.max(1e-4, (vRings[V_BED_SEGS] - vRings[V_BED_SEGS - 2]) * totalLen);
      for (let iu = 0; iu <= U_SEG; iu++) {
        const rawSlope = (bedSkinH[V_BED_SEGS][iu] - bedSkinH[V_BED_SEGS - 2][iu]) / dAlSlope;
        slopeU[iu] = clamp(rawSlope, F.isThumb ? -0.36 : -0.26, 0.01);
      }

      const hwAttach = Math.max(1e-5, halfWRings[V_BED_SEGS]);
      const sampleBedRow = (arr, uNorm) => {
        const fCol = clamp((uNorm * 0.5 + 0.5) * U_SEG, 0, U_SEG);
        const c0 = Math.min(U_SEG - 1, Math.floor(fCol));
        return mix(arr[c0], arr[c0 + 1], fCol - c0);
      };

      const plateThick = (female ? 0.00032 : 0.00038) * (F.isThumb ? 1.06 : 1.0);

      const evalSurface = (iu, iv, layer) => {
        const u = (iu / U_SEG) * 2 - 1;
        const v = vRings[iv];
        const cSLocal = cSRings[iv];
        const lat = u * halfWRings[iv];
        const u2 = u * u;
        const al = F.nailStart + v * totalLen;
        const fBed = v / Math.max(0.1, vAttachEnd);
        // True geometric lateral coordinate relative to attachment width: prevents apex V-notch!
        const uAtBed = clamp(lat / hwAttach, -1, 1);

        let hBase;
        if (iv <= V_BED_SEGS) {
          hBase = bedSkinH[iv][iu];
        } else {
          const overAl = al - F.nailEndAttached;
          const fTip = clamp((v - vAttachEnd) / Math.max(0.04, 1 - vAttachEnd), 0, 1);
          const tipBend = -(F.isThumb ? 0.00128 : 0.00058) * (fTip ** 1.55);
          // Interpolate attachment height & slope at actual narrowed lateral coordinate `uAtBed`
          // so narrow tip rings form a silky C-infinity arch with ZERO center apex cleft!
          hBase = sampleBedRow(bedSkinH[V_BED_SEGS], uAtBed) + sampleBedRow(slopeU, uAtBed) * overAl + tipBend;
        }

        // Flush natural seating over recessed nail bed + delicate longitudinal apex & cylindrical C-curve
        const apexArch = 0.00017 * Math.sin(Math.PI * clamp(fBed, 0, 1));
        const crown = 0.00019 * (1 - uAtBed * uAtBed);
        // Proximal root tucks cleanly BELOW the raised eponychium (-0.30 mm at v=0) along a crisp
        // symmetrical parabolic U-arc so coarse skin facets can NEVER wobble the cuticle edge!
        const rootTuck = -0.00086 * ((1 - smoothstep(0.0, 0.14, v)) ** 1.35);
        // Attached lateral edges tuck snugly into the sculpted paronychium nail walls, fading
        // smoothly clear of the distal corners so zero skin bite appears on the nail shoulders
        const lateralTuck = -0.00044 * (u2 * u2) * smoothstep(0.04, 0.18, v)
          * (1 - smoothstep(vAttachEnd - 0.28, vAttachEnd - 0.04, v));

        const hTop = hBase + 0.00038 + apexArch + crown + rootTuck + lateralTuck;

        // Refined natural keratin plate thickness tapering slightly toward beveled rim
        const edgeBevel = smoothstep(0.0, 0.12, 1 - Math.abs(u)) * smoothstep(0.0, 0.10, 1 - v);
        const thick = plateThick * (0.48 + 0.52 * edgeBevel);
        const h = layer >= 0 ? hTop : hTop - thick;

        return [
          sg.origin[0] + sg.along[0] * al + sg.side[0] * (cSLocal + lat) + sg.dorsal[0] * h,
          sg.origin[1] + sg.along[1] * al + sg.side[1] * (cSLocal + lat) + sg.dorsal[1] * h,
          sg.origin[2] + sg.along[2] * al + sg.side[2] * (cSLocal + lat) + sg.dorsal[2] * h,
        ];
      };

      const lunMod = LUNULA_BY_FINGER[fi];
      const pushVert = (pos3, nrm3, uTex, vTex, cRgb) => {
        const idx = P.length / 3;
        P.push(pos3[0], pos3[1], pos3[2]);
        N.push(nrm3[0], nrm3[1], nrm3[2]);
        UV.push(uTex, vTex);
        C.push(cRgb[0], cRgb[1], cRgb[2]);
        LUN.push(lunMod);
        SI.push(boneIdx, 0, 0, 0);
        SW.push(1, 0, 0, 0);
        return idx;
      };

      const topGrid = [], botGrid = [], topPts = [], botPts = [];

      for (let iv = 0; iv <= V_SEG; iv++) {
        const tRow = [], bRow = [];
        for (let iu = 0; iu <= U_SEG; iu++) {
          tRow.push(evalSurface(iu, iv, +1));
          bRow.push(evalSurface(iu, iv, -1));
        }
        topPts.push(tRow);
        botPts.push(bRow);
      }

      for (let iv = 0; iv <= V_SEG; iv++) {
        const v = vRings[iv];
        const rowT = [], rowB = [];
        const iv0 = Math.max(0, iv - 1), iv1 = Math.min(V_SEG, iv + 1);
        for (let iu = 0; iu <= U_SEG; iu++) {
          const u = (iu / U_SEG) * 2 - 1;
          const iu0 = Math.max(0, iu - 1), iu1 = Math.min(U_SEG, iu + 1);
          const tU = sub3(topPts[iv][iu1], topPts[iv][iu0]);
          const tV = sub3(topPts[iv1][iu], topPts[iv0][iu]);
          let nT = norm3(cross3(tV, tU));
          if (dot3(nT, sg.dorsal) < 0) nT = [-nT[0], -nT[1], -nT[2]];
          const nB = [-nT[0], -nT[1], -nT[2]];

          const topTint = [1.0, 1.0, 1.0];
          const freeVis = smoothstep(vAttachEnd - 0.05, 1.0, v);
          const botShade = mix(0.72, 0.90, freeVis);
          const botTint = [botShade, botShade * 0.97, botShade * 0.92];

          rowT.push(pushVert(topPts[iv][iu], nT, u * 0.5 + 0.5, v, topTint));
          rowB.push(pushVert(botPts[iv][iu], nB, u * 0.5 + 0.5, v, botTint));
        }
        topGrid.push(rowT);
        botGrid.push(rowB);
      }

      for (let iv = 0; iv < V_SEG; iv++) {
        for (let iu = 0; iu < U_SEG; iu++) {
          const a = topGrid[iv][iu], b = topGrid[iv][iu + 1];
          const c = topGrid[iv + 1][iu], d = topGrid[iv + 1][iu + 1];
          I.push(a, c, b, b, c, d);

          const a2 = botGrid[iv][iu], b2 = botGrid[iv][iu + 1];
          const c2 = botGrid[iv + 1][iu], d2 = botGrid[iv + 1][iu + 1];
          I.push(a2, b2, c2, b2, d2, c2);
        }
      }

      // Stitch closed smooth rounded rim around entire perimeter (left side -> rounded tip -> right side)
      const perim = [];
      for (let iv = 1; iv <= V_SEG; iv++) {
        const v = vRings[iv];
        const tTip = clamp((v - roundStart) / Math.max(0.05, 1 - roundStart), 0, 1);
        const outDir = norm3([
          -sg.side[0] * (1 - 0.65 * tTip) + sg.along[0] * tTip,
          -sg.side[1] * (1 - 0.65 * tTip) + sg.along[1] * tTip,
          -sg.side[2] * (1 - 0.65 * tTip) + sg.along[2] * tTip,
        ]);
        perim.push({ pT: topPts[iv][0], pB: botPts[iv][0], uTex: 0, vTex: v, outDir });
      }
      for (let iu = 1; iu <= U_SEG; iu++) {
        const u = (iu / U_SEG) * 2 - 1;
        const outDir = norm3([
          sg.along[0] + sg.side[0] * u * 0.35,
          sg.along[1] + sg.side[1] * u * 0.35,
          sg.along[2] + sg.side[2] * u * 0.35,
        ]);
        perim.push({ pT: topPts[V_SEG][iu], pB: botPts[V_SEG][iu], uTex: u * 0.5 + 0.5, vTex: 1, outDir });
      }
      for (let iv = V_SEG - 1; iv >= 1; iv--) {
        const v = vRings[iv];
        const tTip = clamp((v - roundStart) / Math.max(0.05, 1 - roundStart), 0, 1);
        const outDir = norm3([
          sg.side[0] * (1 - 0.65 * tTip) + sg.along[0] * tTip,
          sg.side[1] * (1 - 0.65 * tTip) + sg.along[1] * tTip,
          sg.side[2] * (1 - 0.65 * tTip) + sg.along[2] * tTip,
        ]);
        perim.push({ pT: topPts[iv][U_SEG], pB: botPts[iv][U_SEG], uTex: 1, vTex: v, outDir });
      }

      const rimTop = [], rimMid = [], rimBot = [];
      for (let k = 0; k < perim.length; k++) {
        const { pT, pB, uTex, vTex, outDir } = perim[k];
        // Only the free edge gets a full outward rounded bevel; attached sides stay tucked smoothly
        // inside the paronychium with soft upward-blended normals (ZERO dark 1px lateral pen outline!)
        const freeRimT = smoothstep(vAttachEnd - 0.06, vAttachEnd + 0.04, vTex);
        const outPush = plateThick * 0.16 * freeRimT;
        const pMid = [
          0.5 * (pT[0] + pB[0]) + outDir[0] * outPush,
          0.5 * (pT[1] + pB[1]) + outDir[1] * outPush,
          0.5 * (pT[2] + pB[2]) + outDir[2] * outPush,
        ];
        const outW = mix(0.28, 0.68, freeRimT);
        const dorW = mix(0.96, 0.73, freeRimT);
        const nT = norm3([outDir[0] * outW + sg.dorsal[0] * dorW, outDir[1] * outW + sg.dorsal[1] * dorW, outDir[2] * outW + sg.dorsal[2] * dorW]);
        const nM = norm3([outDir[0] * mix(0.55, 1.0, freeRimT) + sg.dorsal[0] * mix(0.83, 0.0, freeRimT), outDir[1] * mix(0.55, 1.0, freeRimT) + sg.dorsal[1] * mix(0.83, 0.0, freeRimT), outDir[2] * mix(0.55, 1.0, freeRimT) + sg.dorsal[2] * mix(0.83, 0.0, freeRimT)]);
        const nB = norm3([outDir[0] * 0.70 - sg.dorsal[0] * 0.70, outDir[1] * 0.70 - sg.dorsal[1] * 0.70, outDir[2] * 0.70 - sg.dorsal[2] * 0.70]);
        rimTop.push(pushVert(pT, nT, uTex, vTex, [1.0, 1.0, 1.0]));
        rimMid.push(pushVert(pMid, nM, uTex, vTex, [0.98, 0.97, 0.96]));
        rimBot.push(pushVert(pB, nB, uTex, vTex, [0.92, 0.90, 0.88]));
      }
      for (let k = 0; k < perim.length - 1; k++) {
        I.push(rimTop[k], rimMid[k], rimTop[k + 1], rimTop[k + 1], rimMid[k], rimMid[k + 1]);
        I.push(rimMid[k], rimBot[k], rimMid[k + 1], rimMid[k + 1], rimBot[k], rimBot[k + 1]);
      }
    }
  }

  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(N, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(UV, 2));
  g.setAttribute('color', new THREE.Float32BufferAttribute(C, 3));
  g.setAttribute('lunulaWeight', new THREE.Float32BufferAttribute(LUN, 1));
  g.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(SI, 4));
  g.setAttribute('skinWeight', new THREE.Float32BufferAttribute(SW, 4));
  g.setIndex(I);

  const { map, bumpMap, roughnessMap, lunulaDiff } = createNailTextures(skinColor, female);

  const mat = new THREE.MeshPhysicalMaterial({
    map,
    bumpMap,
    bumpScale: 0.015,
    roughnessMap,
    roughness: 1.0,
    metalness: 0,
    vertexColors: true,
    ior: 1.50,
    specularIntensity: 0.44,
    clearcoat: female ? 0.38 : 0.20,
    clearcoatRoughness: female ? 0.22 : 0.32,
    envMapIntensity: female ? 0.62 : 0.48,
    name: 'fingerNails',
  });

  // Per-digit anatomical lunula modulation + subtle warm dermal scatter & delicate free-edge glow
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uLunulaDiff = { value: new THREE.Vector3(...lunulaDiff) };
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nattribute float lunulaWeight;\nvarying float vLunW;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvLunW = lunulaWeight;');
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', '#include <common>\nuniform vec3 uLunulaDiff;\nvarying float vLunW;')
      .replace('#include <map_fragment>', `#include <map_fragment>
        float lunU = vMapUv.x * 2.0 - 1.0;
        float lunD = length( vec2( lunU * 1.02, ( vMapUv.y - 0.015 ) * 3.55 ) );
        float lunM = ( 1.0 - smoothstep( 0.30, 0.70, lunD ) ) * smoothstep( 0.015, 0.08, vMapUv.y );
        diffuseColor.rgb = max( vec3( 0.012 ), diffuseColor.rgb - uLunulaDiff * ( ( 1.0 - vLunW ) * lunM * 0.48 ) );`)
      .replace('#include <lights_fragment_end>', `#include <lights_fragment_end>
        float nTip = smoothstep( 0.78, 0.96, vMapUv.y );
        float nBed = 1.0 - nTip;
        float nFres = pow( 1.0 - saturate( dot( normalize( vNormal ), normalize( vViewPosition ) ) ), 2.4 );
        reflectedLight.indirectDiffuse += diffuseColor.rgb * vec3( 0.062, 0.040, 0.034 ) * nBed;
        reflectedLight.indirectDiffuse += diffuseColor.rgb * vec3( 0.036, 0.032, 0.028 ) * nTip * ( 0.40 + 0.60 * nFres );`);
  };
  mat.customProgramCacheKey = () => (female ? 'hb-nails-f' : 'hb-nails-m');

  const mesh = skinned(g, mat, skeleton, 'fingerNails');
  mesh.castShadow = false;
  mesh.receiveShadow = true;
  mesh.frustumCulled = false;
  return mesh;
}
