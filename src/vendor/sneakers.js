// Parametric 3D court & athletic sneakers fitted to each wearer's anatomical foot last.
//
// Replaces clipped bare-foot vertex extrusion (which inherited individual toe bumps and produced
// jagged triangle-interpolated sole/lace borders) with a smooth C^2 periodic angular shoe last
// and separately meshed, hard-creased footwear components merged into one `shoes` SkinnedMesh:
//   - Rubber outsole tread (part 3) with flat load-bearing contact patch, heel bevel, toe spring,
//     and upward-recessed flex grooves (dense bottom vertex grid for gait.js / gaitCheck.mjs).
//   - Molded cupsole midsole (part 1) with stitched welt shelf, foxing groove, heel stabilizer,
//     and textured front toe bumper.
//   - Structured rounded-toe-box vamp, quarters, C^1 collar transition, plush 3D rolled padded
//     ankle collar, and snug inner mesh sockliner (part 0 / 6).
//   - Stitched forefoot suede mudguard, tonal suede heel counter, & U-throat eyestay plackets
//     (part 4) with 5 pairs of 3D eyelet rings (part 6).
//   - Contrast Achilles moustache heel tab & sleek tapered lateral/medial court stripes (part 5).
//   - Wide cushioned 3D padded tongue resting against the front ankle (part 0 / 6) with woven
//     crest label badge (part 5).
//   - 3D criss-crossed flat-oval braided shoelaces + compact low-profile tied bow (part 2).
//
// Skin weights on the lower 48 mm of the shoe use strictly `Bip01_{L|R}_Foot` and `Bip01_{L|R}_Toe0`
// so `gait.js` (`measureFeet`) matches posed linear-blend skinning to sub-millimetre precision.
// Meshes sculpted on tiptoe in bind pose (`FemaleCharBaseMesh`, ~23 deg plantarflexion) are
// normalized to flat standing space along the true foot lateral axis and mapped back via exact
// 2x2 analytical inverse LBS (accounting for Foot, Toe0, and Calf weights).

import { BONE } from './bases.js';
import { clamp, smoothstep } from './geometry.js';

const TAU = Math.PI * 2;

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function createPartBuilder() {
  const pos = [];
  const hem = [];
  const part = [];
  const si = [];
  const sw = [];
  const idx = [];
  let count = 0;

  return {
    get count() {
      return count;
    },
    vert(x, y, z, hVal, pVal, b0, w0, b1 = 0, w1 = 0, b2 = 0, w2 = 0) {
      pos.push(x, y, z);
      hem.push(hVal);
      part.push(pVal);
      const tot = (w0 + w1 + w2) || 1;
      si.push(b0, b1, b2, 0);
      sw.push(w0 / tot, w1 / tot, w2 / tot, 0);
      return count++;
    },
    tri(a, b, c, flip = false) {
      if (flip) idx.push(a, c, b);
      else idx.push(a, b, c);
    },
    quad(a, b, c, d, flip = false) {
      // a -- b
      // |    |
      // d -- c
      if (flip) idx.push(a, b, c, a, c, d);
      else idx.push(a, c, b, a, d, c);
    },
    finish() {
      if (!count || !idx.length) return null;
      return {
        positions: new Float32Array(pos),
        hem: new Float32Array(hem),
        part: new Float32Array(part),
        skinIndex: new Uint16Array(si),
        skinWeight: new Float32Array(sw),
        indices: new Uint32Array(idx),
      };
    },
  };
}

function hBelowFootDeck(h, ankleH, s) {
  return h < ankleH * lerp(0.94, 0.70, clamp(s, 0, 1));
}

/**
 * Measure one foot of `host` and build its periodic C^2 asymmetric sneaker last & coordinate transforms.
 */
function measureFootLast(host, side, soleThickness) {
  const m = side === 'L' ? 1 : -1;
  const bCalf = BONE[`Bip01_${side}_Calf`];
  const bFoot = BONE[`Bip01_${side}_Foot`];
  const bToe = BONE[`Bip01_${side}_Toe0`];

  const J = host.joints;
  const A = J[bFoot] || [m * 0.15, 0.08, -0.05];
  const Tbind = J[bToe] || [A[0], 0.018, A[2] + 0.125];
  const sc = clamp((host.params?.height || 1.75) / 1.75, 0.55, 1.35);

  const P = host.body.positions;
  const SI = host.body.skinIndex;
  const SW = host.body.skinWeight;
  const nVerts = P.length / 3;

  // Horizontal foot forward & lateral unit axes (matches runtime.js footRestFrame / toeRestFrame).
  const fdx = Tbind[0] - A[0], fdz = Tbind[2] - A[2];
  const fdl = Math.hypot(fdx, fdz);
  const fwd = fdl > 1e-4 ? [fdx / fdl, 0, fdz / fdl] : [0, 0, 1];
  // `+u` always points laterally outward (`+X` on Left foot, `-X` on Right foot).
  const lat = [m * fwd[2], 0, -m * fwd[0]];

  // Detect plantarflexed tiptoe bind pose (`FemaleCharBaseMesh` has ~45 mm heel lift in bind space).
  const vToeBind = fdl > 1e-4 ? fdl : 0.125 * sc;
  let heelBindMinY = Infinity;
  let foreBindMinY = Infinity;
  const footVerts = [];
  const shinFrontVerts = [];
  for (let i = 0; i < nVerts; i++) {
    const x = P[i * 3];
    if (x * m < -0.01) continue;
    let wF = 0, wT = 0, wC = 0;
    const o = i * 4;
    for (let k = 0; k < 4; k++) {
      const b = SI[o + k], w = SW[o + k];
      if (b === bFoot) wF += w;
      else if (b === bToe) wT += w;
      else if (b === bCalf) wC += w;
    }
    const y = P[i * 3 + 1], z = P[i * 3 + 2];
    const dx = x - A[0], dz = z - A[2];
    const uBind = dx * lat[0] + dz * lat[2];
    const vBind = dx * fwd[0] + dz * fwd[2];
    const hBindA = y - A[1];
    if (wF + wT < 0.12) {
      if (wC >= 0.20 && hBindA > -0.05 * sc && hBindA < 0.06 * sc && Math.abs(uBind) < 0.065 * sc && vBind > -0.02 * sc && vBind < 0.11 * sc) {
        shinFrontVerts.push({ uBind, vBind, hBindA, wF, wT, wC });
      }
      continue;
    }
    footVerts.push({ idx: i, x, y, z, uBind, vBind, hBindA, wF, wT, wC });
    if (wF + wT >= 0.35) {
      if (vBind < 0.25 * vToeBind) heelBindMinY = Math.min(heelBindMinY, y);
      if (vBind > 0.65 * vToeBind) foreBindMinY = Math.min(foreBindMinY, y);
    }
  }

  const restPitch = (
    Number.isFinite(heelBindMinY) &&
    Number.isFinite(foreBindMinY) &&
    heelBindMinY - foreBindMinY > 0.022 * sc
  ) ? 0.40 : 0;
  const cp = Math.cos(restPitch);
  const sp = Math.sin(restPitch);

  const hToeBindA = Tbind[1] - A[1];
  const hToeFlatA = restPitch === 0 ? hToeBindA : (hToeBindA * cp + vToeBind * sp);
  const vToe = restPitch === 0 ? vToeBind : (-hToeBindA * sp + vToeBind * cp);
  const dThToe = hToeFlatA - hToeBindA;
  const dTvToe = vToe - vToeBind;

  // Map bind-pose foot vertex `(uBind, hBindA, vBind)` to flat standing `(u, fy, v)` using exact LBS.
  const toFlatLocal = (uB, hBA, vB, wF, wT, wC) => {
    if (restPitch === 0) return { u: uB, fy: A[1] + hBA, v: vB };
    const tot = Math.max(1e-4, wF + wT + wC);
    const nf = wF / tot, nt = wT / tot, nc = wC / tot;
    const hF = hBA * cp + vB * sp;
    const vF = -hBA * sp + vB * cp;
    const hA = nf * hF + (nt + nc) * hBA + nt * dThToe;
    const v = nf * vF + (nt + nc) * vB + nt * dTvToe;
    return { u: uB, fy: A[1] + hA, v };
  };

  // Exact analytical 2x2 inverse LBS from flat standing `(u, fy, v)` to bind `[x, y, z]`.
  const toBind = (u, fy, v, wFoot, wToe, wCalf) => {
    if (restPitch === 0) {
      return [
        A[0] + u * lat[0] + v * fwd[0],
        fy,
        A[2] + u * lat[2] + v * fwd[2],
      ];
    }
    const hA = fy - A[1];
    const rh = hA - wToe * dThToe;
    const rv = v - wToe * dTvToe;
    const a = wFoot * cp + wToe + wCalf;
    const b = wFoot * sp;
    const det = Math.max(1e-8, a * a + b * b);
    const hb = (a * rh - b * rv) / det;
    const vb = (b * rh + a * rv) / det;
    return [
      A[0] + u * lat[0] + vb * fwd[0],
      A[1] + hb,
      A[2] + u * lat[2] + vb * fwd[2],
    ];
  };

  let minFlatY = Infinity;
  const flatPts = footVerts.map((fv) => {
    const fp = toFlatLocal(fv.uBind, fv.hBindA, fv.vBind, fv.wF, fv.wT, fv.wC);
    if (fv.wF + fv.wT >= 0.35) minFlatY = Math.min(minFlatY, fp.fy);
    return { ...fv, u: fp.u, fy: fp.fy, v: fp.v };
  });

  const baseFloor = restPitch > 0 && Number.isFinite(minFlatY) ? minFlatY : 0;
  const ankleH = clamp(A[1] - baseFloor, 0.052 * sc, 0.115 * sc);

  let vHeelSkin = Infinity, vTipSkin = -Infinity;
  const localPts = [];
  for (const fp of flatPts) {
    const h = fp.fy - baseFloor;
    localPts.push({ ...fp, h });
    if (fp.wF + fp.wT >= 0.35 && h < ankleH * 0.88) {
      vHeelSkin = Math.min(vHeelSkin, fp.v);
      vTipSkin = Math.max(vTipSkin, fp.v);
    }
  }
  if (!Number.isFinite(vHeelSkin) || !Number.isFinite(vTipSkin) || vTipSkin - vHeelSkin < 0.08 * sc) {
    vHeelSkin = -0.058 * sc;
    vTipSkin = Math.max(vToe + 0.064 * sc, 0.175 * sc);
  }

  const vHeel = vHeelSkin - 0.0045 * sc;
  const vTip = vTipSkin + 0.0092 * sc;
  const L = Math.max(0.14 * sc, vTip - vHeel);
  const sAnkle = clamp((0 - vHeel) / L, 0.18, 0.36);
  const sBall = clamp((vToe - vHeel) / L, 0.56, 0.78);

  // Measure bare foot cross-sections along s, ankle collar shaft, and 3D polar containment grid.
  const NB = 24;
  const binMinU = new Float32Array(NB).fill(Infinity);
  const binMaxU = new Float32Array(NB).fill(-Infinity);
  const binMaxH = new Float32Array(NB).fill(0);

  let ankMinU = Infinity, ankMaxU = -Infinity, ankMinV = Infinity, ankMaxV = -Infinity, ankCount = 0;
  const NHF = 16;
  const hFrontLo = 0.28 * ankleH;
  const hFrontHi = 1.22 * ankleH;
  const frontBins = new Float32Array(NHF).fill(-Infinity);

  for (const p of localPts) {
    const s = (p.v - vHeel) / L;
    if (p.wF + p.wT >= 0.30 && hBelowFootDeck(p.h, ankleH, s)) {
      const b = clamp(Math.floor(s * NB), 0, NB - 1);
      if (p.u < binMinU[b]) binMinU[b] = p.u;
      if (p.u > binMaxU[b]) binMaxU[b] = p.u;
      if (p.h > binMaxH[b]) binMaxH[b] = p.h;
    }
    // Supra-malleolar ankle shaft right around the padded collar band (`0.78..1.08 * ankleH`)
    if (p.h >= 0.78 * ankleH && p.h <= 1.08 * ankleH && Math.abs(p.v) < 0.088 * sc) {
      ankMinU = Math.min(ankMinU, p.u);
      ankMaxU = Math.max(ankMaxU, p.u);
      ankMinV = Math.min(ankMinV, p.v);
      ankMaxV = Math.max(ankMaxV, p.v);
      ankCount++;
    }
    // Full anterior ankle & dorsal instep profile across height so tongue/laces never clip skin
    if (p.h >= hFrontLo && p.h <= hFrontHi && p.v > -0.02 * sc && p.v < vHeel + 0.62 * L && Math.abs(p.u) < 0.062 * sc) {
      const hb = clamp(Math.floor(((p.h - hFrontLo) / Math.max(1e-4, hFrontHi - hFrontLo)) * NHF), 0, NHF - 1);
      if (p.v > frontBins[hb]) frontBins[hb] = p.v;
    }
  }
  for (const sv of shinFrontVerts) {
    const fp = toFlatLocal(sv.uBind, sv.hBindA, sv.vBind, sv.wF, sv.wT, sv.wC);
    const h = fp.fy - baseFloor;
    if (h >= hFrontLo && h <= hFrontHi && Math.abs(fp.u) < 0.062 * sc) {
      const hb = clamp(Math.floor(((h - hFrontLo) / Math.max(1e-4, hFrontHi - hFrontLo)) * NHF), 0, NHF - 1);
      if (fp.v > frontBins[hb]) frontBins[hb] = fp.v;
    }
  }

  let measuredW = 0;
  let heelUSum = 0, heelUN = 0, ballUSum = 0, ballUN = 0;
  for (let b = 0; b < NB; b++) {
    if (binMaxU[b] > binMinU[b]) {
      const w = binMaxU[b] - binMinU[b];
      if (w > measuredW) measuredW = w;
      const mid = 0.5 * (binMinU[b] + binMinU[b] !== Infinity ? binMinU[b] + binMaxU[b] : 0);
      const sb = (b + 0.5) / NB;
      if (sb < 0.28) { heelUSum += mid; heelUN++; }
      else if (sb > 0.56 && sb < 0.80) { ballUSum += mid; ballUN++; }
    }
  }
  const footW = clamp(measuredW || 0.094 * sc, 0.068 * sc, 0.145 * sc);
  const halfW = 0.5 * footW + 0.0016 * sc;
  const uHeel0 = heelUN ? heelUSum / heelUN : 0;
  const uBall0 = ballUN ? ballUSum / ballUN : 0.004 * sc;

  if (ankCount < 4) {
    ankMinU = uHeel0 - 0.34 * footW;
    ankMaxU = uHeel0 + 0.34 * footW;
    ankMinV = -0.042 * sc;
    ankMaxV = 0.042 * sc;
  }
  const uAnkle = 0.5 * (ankMinU + ankMaxU);
  const rxAnkle = clamp(0.5 * (ankMaxU - ankMinU), 0.022 * sc, 0.054 * sc);
  const vAnkleBack = clamp(ankMinV, vHeel + 0.010 * sc, -0.022 * sc);
  const vAnkleFront = clamp(ankMaxV, 0.018 * sc, vHeel + 0.48 * L);

  // Build smooth, strictly convex anterior ankle/instep envelope `frontSkinVAt(h)` so long bridging skin triangles
  // spanning empty height bins can never slice as a straight chord through a concave tongue bend!
  let lastValidV = vAnkleFront;
  for (let hb = NHF - 1; hb >= 0; hb--) {
    if (Number.isFinite(frontBins[hb])) lastValidV = Math.max(lastValidV, frontBins[hb]);
    else frontBins[hb] = lastValidV;
  }
  const frontDilated = new Float32Array(NHF);
  for (let hb = 0; hb < NHF; hb++) {
    let best = frontBins[hb];
    for (let d = -2; d <= 2; d++) {
      const idx = clamp(hb + d, 0, NHF - 1);
      best = Math.max(best, frontBins[idx] - Math.abs(d) * 0.0008 * sc);
    }
    frontDilated[hb] = clamp(best, 0.016 * sc, vHeel + 0.56 * L);
  }
  for (let pass = 0; pass < 6; pass++) {
    for (let hb = 1; hb < NHF - 1; hb++) {
      frontDilated[hb] = Math.max(frontDilated[hb], 0.5 * (frontDilated[hb - 1] + frontDilated[hb + 1]));
    }
  }
  const frontSkinVAt = (h) => {
    const f = clamp((h - hFrontLo) / Math.max(1e-4, hFrontHi - hFrontLo), 0, 1) * (NHF - 1);
    const b0 = Math.min(NHF - 2, Math.floor(f));
    return lerp(frontDilated[b0], frontDilated[b0 + 1], f - b0);
  };

  // Smooth anatomical shoe-last centerline axis uAxis(s)
  const uAxis = (s) => (
    lerp(uHeel0, uBall0, smoothstep(0.12, 0.70, s)) -
    0.050 * halfW * smoothstep(0.74, 1.0, s)
  );

  // Periodic C^2 angular base contour uRing[k] over M = 128 uniform angles theta in [0, 2pi).
  // Parameterizing and smoothing in theta (instead of s) guarantees genuine rounded circular/elliptical
  // toe-box and heel-cup curvature with zero vertical prow crease at theta = 0 or theta = pi!
  const M = 128;
  const uRing = new Float32Array(M);
  const vRing = new Float32Array(M);

  for (let k = 0; k < M; k++) {
    const th = (k / M) * TAU;
    const c = Math.cos(th);
    const sn = Math.sin(th);
    const s = 0.5 + 0.5 * c;
    vRing[k] = vHeel + s * L;

    // Sleek athletic court-sneaker planform: compact heel cup, sculpted medial arch waist,
    // natural forefoot ball at s ~ 0.65, and graceful elliptical toe taper (no square clog corners).
    const wSym = halfW * (0.69 + 0.31 * smoothstep(0.08, 0.64, s) - 0.10 * smoothstep(0.74, 1.0, s));
    const carrier = sn * (1 + (0.11 - 0.05 * c) * c * c);
    // C^2 asymmetric fifth-toe lateral taper & sculpted medial arch waist (vanishes as O(sn^2) at ends)
    const sn2 = sn * sn;
    const asym = sn >= 0
      ? (
        0.032 * halfW * sn2 * Math.exp(-(((s - 0.60) / 0.18) ** 2)) -
        0.044 * halfW * sn2 * Math.exp(-(((s - 0.84) / 0.14) ** 2))
      )
      : (
        0.165 * halfW * sn2 * Math.exp(-(((s - 0.40) / 0.13) ** 2)) -
        0.020 * halfW * sn2 * Math.exp(-(((s - 0.72) / 0.14) ** 2))
      );
    uRing[k] = uAxis(s) + wSym * carrier + asym;
  }

  // Enforce strict lateral/medial bare-foot containment around the rear/midfoot collar zone (`sb <= 0.54`;
  // forefoot bare toes `sb > 0.50` are strictly culled inside the closed shoe so splayed toes never bloat the last)
  for (let b = 0; b < NB; b++) {
    const sb = (b + 0.5) / NB;
    if (sb < 0.04 || sb > 0.54) continue;
    const thAbs = Math.acos(clamp(2 * sb - 1, -0.999, 0.999));

    if (binMaxU[b] > -Infinity) {
      const kLat = Math.round((thAbs / TAU) * M) % M;
      const needLat = binMaxU[b] + 0.0028 * sc;
      const deficit = needLat - uRing[kLat];
      if (deficit > 0) {
        for (let dk = -10; dk <= 10; dk++) {
          const kk = (kLat + dk + M) % M;
          const sinWeight = Math.max(0, Math.sin((kk / M) * TAU));
          const w = Math.exp(-0.08 * dk * dk) * sinWeight;
          uRing[kk] += deficit * w;
        }
      }
    }
    if (binMinU[b] < Infinity) {
      const kMed = Math.round(((TAU - thAbs) / TAU) * M) % M;
      const needMed = binMinU[b] - 0.0028 * sc;
      const deficit = uRing[kMed] - needMed;
      if (deficit > 0) {
        for (let dk = -10; dk <= 10; dk++) {
          const kk = (kMed + dk + M) % M;
          const sinWeight = Math.max(0, -Math.sin((kk / M) * TAU));
          const w = Math.exp(-0.08 * dk * dk) * sinWeight;
          uRing[kk] -= deficit * w;
        }
      }
    }
  }
  // Periodic circular Laplacian smoothing preserves harmonic rounded caps with zero end kink
  for (let pass = 0; pass < 6; pass++) {
    const tmp = uRing.slice();
    for (let k = 0; k < M; k++) {
      uRing[k] = 0.25 * tmp[(k - 1 + M) % M] + 0.5 * tmp[k] + 0.25 * tmp[(k + 1) % M];
    }
  }

  // Smooth periodic sampling of `(u, v, s)` at any angle `theta`
  const sampleBaseUV = (theta) => {
    let a = theta % TAU;
    if (a < 0) a += TAU;
    const f = (a / TAU) * M;
    const k0 = Math.floor(f) % M;
    const k1 = (k0 + 1) % M;
    const t = f - Math.floor(f);
    const u = lerp(uRing[k0], uRing[k1], t);
    const c = Math.cos(a);
    const s = 0.5 + 0.5 * c;
    const v = vHeel + s * L;
    return { u, v, s };
  };

  // Helper width lookups at longitudinal station `s` (for flat bottom outsole tread grid)
  const uLat = (s) => sampleBaseUV(Math.acos(clamp(2 * s - 1, -1, 1))).u;
  const uMed = (s) => sampleBaseUV(TAU - Math.acos(clamp(2 * s - 1, -1, 1))).u;

  // Sleek court-sneaker vamp & toe-box crown profile `hDeck(s)` over `K = 49` stations.
  // Low-slung athletic toe nose (~10.2 mm above front welt) rising smoothly into the U-throat base at s ~ 0.745.
  const K = 49;
  const hDeckTbl = new Float32Array(K);
  const collarH = Math.min(ankleH * 0.96, 0.077 * sc);
  for (let k = 0; k < K; k++) {
    const s = k / (K - 1);
    const toeRound = Math.pow(clamp((1.005 - s) / 0.12, 0, 1), 0.52);
    const foreCrown = (
      0.0102 * sc +
      0.0130 * sc * smoothstep(0.96, 0.68, s) +
      0.26 * collarH * smoothstep(0.66, 0.34, s)
    ) * toeRound;
    hDeckTbl[k] = Math.max(0.0070 * sc, foreCrown);
  }
  for (let pass = 0; pass < 3; pass++) {
    const tmp = hDeckTbl.slice();
    for (let k = 1; k < K - 1; k++) {
      hDeckTbl[k] = 0.25 * tmp[k - 1] + 0.5 * tmp[k] + 0.25 * tmp[k + 1];
    }
  }
  const hDeck = (s) => {
    const f = clamp(s, 0, 1) * (K - 1);
    const k = Math.min(K - 2, Math.floor(f));
    return lerp(hDeckTbl[k], hDeckTbl[k + 1], f - k);
  };

  // Hide interior bare-foot vertices strictly enclosed inside the closed shoe below the sockliner rim & tongue.
  // Keeps lateral/medial malleolus skin triangles (`s < 0.36`) 100% intact above the low-top collar dip (`0.70 * collarH`),
  // while culling all dorsal-instep & forefoot vertices (`s >= 0.42`) enclosed underneath the tongue & eyestays.
  const covered = [];
  for (const p of localPts) {
    const s = (p.v - vHeel) / L;
    const inTongueChannel = s >= 0.33 && Math.abs(p.u - uAxis(clamp(s, 0, 1))) < 0.58 * halfW;
    if (p.wF + p.wT < (inTongueChannel ? 0.12 : 0.22)) continue;
    const rearRise = 0.12 * collarH * (1 - smoothstep(0.05, 0.22, s));
    const foreBlend = smoothstep(0.38, 0.45, s);
    const foreCeiling = Math.max(hDeck(clamp(s, 0, 1)) + 0.032 * sc, 1.30 * collarH);
    const sideCut = 0.605 * collarH + rearRise;
    let hCut = lerp(sideCut, foreCeiling, foreBlend);
    if (inTongueChannel) {
      hCut = Math.max(hCut, lerp(0.76 * collarH, foreCeiling, smoothstep(0.34, 0.43, s)));
    }
    if (p.h < hCut) {
      covered.push(p.idx);
    }
  }

  // Outsole bottom profile:
  // - Dead-flat contact patch across [0.11, 0.72] at h = -soleThickness (exact y = -sole in rest pose)
  // - Smooth C^1 rounded heel-strike bevel on [0.00, 0.11]
  // - Smooth C^1 athletic forefoot toe-spring rocker on [0.72, 1.00]
  const heelBevel = 0.0044 * sc;
  const toeSpring = 0.0110 * sc;
  const hOutsole = (s) => {
    let h = -soleThickness;
    if (s < 0.11) {
      const t = (0.11 - s) / 0.11;
      h += heelBevel * t * t;
    } else if (s > 0.72) {
      const t = (s - 0.72) / 0.28;
      h += toeSpring * t * t;
    }
    return h;
  };

  // Cupsole midsole top welt line: trim low-profile heel cup, clean athletic midfoot rake, front toe bumper.
  const hWelt = (s) => {
    const heelCup = 0.0064 * sc * (1 - smoothstep(0.05, 0.56, s));
    const archTrim = 0.0026 * sc * smoothstep(0.22, 0.72, s);
    const bumper = 0.0014 * sc * smoothstep(0.86, 0.99, s);
    return hOutsole(s) + soleThickness + heelCup - archTrim + bumper;
  };

  // Bottom 48 mm above outsole (`h - (-soleThickness) <= max(48 mm, 48 mm * sc)`) uses strictly
  // `Foot` + `Toe0` (0% `Calf`) so `gait.js` (`measureFeet`, 45 mm unscaled) matches posed LBS identically.
  // Above 48 mm around the ankle collar & upper tongue, couple smoothly up to 54% `Calf` to match
  // the wearer's anterior ankle skin flexion during dorsiflexion & plantarflexion.
  const calfStartH = -soleThickness + Math.max(0.048, 0.048 * sc);
  const skinAt = (v, h) => {
    const wToe = smoothstep(vToe - 0.024 * sc, vToe + 0.024 * sc, v);
    const sLoc = (v - vHeel) / L;
    const collarZone = 1 - smoothstep(0.28, 0.42, sLoc);
    // Upper tongue crest (`h > 0.80 * collarH`) rests against the Calf-weighted anterior shin, while lower vamp stays Foot-locked
    const crestZone = smoothstep(0.78 * collarH, collarH + 0.012 * sc, h) * (1 - smoothstep(0.44, 0.58, sLoc));
    const wCalf = h > calfStartH
      ? (0.26 * smoothstep(calfStartH, ankleH + 0.008 * sc, h) * collarZone + 0.46 * crestZone) * (1 - wToe)
      : 0;
    const wFoot = Math.max(0, 1 - wToe - wCalf);
    return { wFoot, wToe, wCalf };
  };

  const emitVert = (builder, u, h, v, hemVal, partVal) => {
    const fy = baseFloor + h;
    const { wFoot, wToe, wCalf } = skinAt(v, h);
    const bp = toBind(u, fy, v, wFoot, wToe, wCalf);
    return builder.vert(bp[0], bp[1], bp[2], hemVal, partVal, bFoot, wFoot, bToe, wToe, bCalf, wCalf);
  };

  return {
    m,
    flip: m < 0,
    sc,
    restPitch,
    L,
    vHeel,
    vTip,
    vToe,
    sAnkle,
    sBall,
    ankleH,
    collarH,
    halfW,
    uAnkle,
    rxAnkle,
    vAnkleBack,
    vAnkleFront,
    frontSkinVAt,
    soleThickness,
    baseFloor,
    A,
    lat,
    fwd,
    bFoot,
    bToe,
    bCalf,
    toBind,
    localPts,
    sampleBaseUV,
    uLat,
    uMed,
    uAxis,
    hDeck,
    hOutsole,
    hWelt,
    emitVert,
    covered,
  };
}

/**
 * Evaluate the closed 360-degree base contour & C^1 upper throat/collar opening contour at angle `theta`
 * (`theta = 0` at front toe apex, `pi/2` lateral side, `pi` rear heel, `3pi/2` medial side).
 */
function buildUpperFrame(last) {
  const {
    sc, L, vHeel, sAnkle, sBall, collarH, halfW,
    uAnkle, rxAnkle, vAnkleBack,
    sampleBaseUV, uAxis, hDeck, hWelt,
  } = last;

  // Reach U-throat forward over the forefoot (`s ~ 0.745`) and span generously across the dorsal deck
  // (~48-55% of shoe width) for an authentic, sleek 6-eyelet court-sneaker vamp & laced throat!
  const sThroatBase = clamp(sBall + 0.080, 0.728, 0.775);
  const vTopFrontSkin = Math.max(last.vAnkleFront, last.frontSkinVAt(collarH - 0.008 * sc));
  const sAnkleFrontMin = (vTopFrontSkin + 0.0048 * sc - vHeel) / L;
  const sEyeTop = clamp(Math.max(sAnkle + 0.112, sAnkleFrontMin), 0.365, 0.462);
  const vCollarBack = Math.max(vHeel + 0.013 * sc, vAnkleBack - 0.0028 * sc);
  const sCollarBack = clamp((vCollarBack - vHeel) / L, 0.045, 0.16);
  const rxCollar = rxAnkle + 0.0018 * sc;
  const wThroatBase = clamp(0.47 * halfW, 0.0205 * sc, 0.0275 * sc);
  const wThroatTop = clamp(0.55 * halfW, 0.0245 * sc, 0.0315 * sc);
  const thEyeTop = 0.42 * Math.PI;

  function baseAt(theta) {
    const b = sampleBaseUV(theta);
    return { u: b.u, v: b.v, s: b.s, h: hWelt(b.s) };
  }

  // C^1 continuous opening contour C_open(theta):
  // Semicircular U-throat on [0, thEyeTop] flowing smoothly without any sideways cliff or notch
  // into the malleolus-dipped padded ankle collar [thEyeTop, pi].
  function openAt(theta) {
    let a = theta % TAU;
    if (a < 0) a += TAU;
    const sideSign = a <= Math.PI ? 1 : -1;
    const absA = a <= Math.PI ? a : TAU - a;

    const hBase = hDeck(sThroatBase) + 0.0015 * sc;
    const hEyePeak = collarH - 0.0055 * sc;
    const hDip = 0.70 * collarH;
    const hRear = collarH + 0.0025 * sc;

    if (absA <= thEyeTop) {
      const q = absA / thEyeTop; // 0 at U-throat front -> 1 at top of eyestay
      // ds/dq = 0 at q = 0 (perpendicular semicircular U-base) and ds/dq < 0 steady at q = 1
      const s = lerp(sThroatBase, sEyeTop, Math.pow(q, 1.24));
      const v = vHeel + s * L;
      // True semicircular arc `sqrt(u * (2 - u))` at the U-throat base (q in 0..0.18) instead of a V-point
      const uArc = clamp(q / 0.18, 0, 1);
      const semiRound = Math.sqrt(uArc * (2 - uArc));
      const wThr = lerp(wThroatBase, wThroatTop, Math.pow(q, 1.45)) * semiRound;
      const uCenter = lerp(uAxis(s), uAnkle, smoothstep(0.45, 1.0, q));
      // Smoothly begin widening into the ankle collar radius over the top 15% of the eyestay for C^1 tangency
      const preCollarFlare = (rxCollar * 0.46 - wThroatTop) * Math.pow(smoothstep(0.84, 1.0, q), 2);
      const u = uCenter + sideSign * (wThr + Math.max(0, preCollarFlare));

      // Rise smoothly along the ~26-deg laced instep, then gently crest over the rounded top eyestay corner
      const crestEase = q - 0.14 * Math.pow(smoothstep(0.78, 1.0, q), 2.0);
      const h = lerp(hBase, hEyePeak, Math.pow(clamp(crestEase / 0.86, 0, 1), 0.96))
        - 0.0032 * sc * Math.pow(smoothstep(0.85, 1.0, q), 2.0);
      return { u, v, s, h, inCollar: smoothstep(0.84, 1.0, q), qThroat: q, sideSign };
    }

    // Ankle collar loop from top of eyestay (qc = 0) to rear Achilles heel tab (qc = 1)
    const qc = (absA - thEyeTop) / (Math.PI - thEyeTop);
    // C^1 longitudinal progression: nonzero rearward slope at qc = 0 matching eyestay, zero slope at qc = 1
    const sProg = 0.34 * qc * (1 - 0.5 * qc) * 2 + 0.66 * (0.5 - 0.5 * Math.cos(qc * Math.PI));
    const s = lerp(sEyeTop, sCollarBack, clamp(sProg, 0, 1));
    const v = vHeel + s * L;

    const wStart = wThroatTop + Math.max(0, rxCollar * 0.46 - wThroatTop);
    // Smooth sin arch peaking at the malleolus (qc ~ 0.46) and closing cleanly to 0 at qc = 1 (rear heel)
    const sinCollar = Math.sin(qc * Math.PI);
    const wCollar = lerp(wStart * (1 - qc), rxCollar * sinCollar, smoothstep(0.0, 0.38, qc));
    const u = uAnkle + sideSign * wCollar;

    // Smooth C^1 S-curve collar height: top eyestay corner -> malleolus dip (qc ~ 0.42) -> cushioned Achilles tab
    const startH = hEyePeak - 0.0032 * sc;
    const dipBell = Math.sin(Math.pow(qc, 0.82) * Math.PI);
    const baseLine = lerp(startH, hRear, smoothstep(0.16, 0.92, qc));
    const achillesNotch = 0.0018 * sc * Math.exp(-(((1 - qc) / 0.12) ** 2));
    const h = baseLine - Math.max(0, baseLine - hDip) * Math.pow(dipBell, 1.35) - achillesNotch;
    return { u, v, s, h, inCollar: 1, qCollar: qc, sideSign };
  }

  // Smooth 3D loft from welt (t = 0) to opening rim (t = 1) at angle `theta`:
  // - Front toe box (`absA < 0.36pi`): rises with a crisp rounded vertical toe-box wall from the welt
  //   into a horizontal/gently-crowned forefoot vamp deck before meeting the U-throat.
  // - Sides & quarters: convex footwear cross-section guaranteed to clear the 3D bare-foot polar envelope.
  // - Rear heel cup: smooth rounded calcaneus cup tapering inward to the narrow Achilles collar.
  function rawPointAt(theta, t) {
    const b = baseAt(theta);
    const o = openAt(theta);
    let a = theta % TAU;
    if (a < 0) a += TAU;
    const absA = a <= Math.PI ? a : TAU - a;
    const sideSign = Math.sin(a) >= 0 ? 1 : -1;
    const sideWeight = Math.abs(Math.sin(a));
    const frontFactor = 1 - smoothstep(0.06 * Math.PI, 0.38 * Math.PI, absA);
    const rearFactor = smoothstep(0.66 * Math.PI, Math.PI, absA);

    // Tailored court-sneaker quarter & forefoot sidewall loft:
    // Rises cleanly out of the cupsole welt (`du/dt = 0` at `t = 0`), then tapers smoothly inward
    // into the wide U-throat eyestay & ankle collar without puffing out into bulbous forefoot cheeks.
    const rearArch = smoothstep(0.48 * Math.PI, 0.85 * Math.PI, absA);
    const cosT = Math.cos(t * Math.PI * 0.5);
    const sinT = Math.sin(t * Math.PI * 0.5);
    const uFore = Math.pow(t, 1.26);
    const uRear = 1 - Math.pow(Math.max(0, cosT), 0.90);
    const uEase = lerp(uFore, uRear, rearArch);
    const hEase = Math.pow(sinT, lerp(0.96, 0.88, rearArch));
    const quarterBelly = sideSign * sideWeight * Math.sin(t * Math.PI) * 0.0014 * sc;
    const heelCupOut = rearFactor * Math.sin(Math.min(1, t * 1.30) * Math.PI) * (1 - smoothstep(0.42, 0.90, t)) * 0.0024 * sc;

    const uq = lerp(b.u, o.u, uEase) + quarterBelly;
    const vq = lerp(b.v, o.v, Math.pow(t, 1.06)) - heelCupOut;
    const hq = lerp(b.h, o.h, hEase);

    let u = uq, v = vq, h = hq;
    if (frontFactor > 0.001) {
      // Single C^2 smooth streamlined court-sneaker nose & vamp:
      // Tight ~6 mm rounded nose tangent out of the front welt (`ds/dt = 0` at `t = 0`),
      // flowing seamlessly into a continuous ~16-deg tapered vamp slope to the U-throat base
      // with zero boxy vertical wall and zero horizontal forefoot crease!
      const sProg = Math.pow(t, 1.44);
      const uProg = Math.pow(t, 1.36);
      const sv = lerp(b.s, o.s, sProg);
      const vv = vHeel + sv * L;
      const uv = lerp(b.u, o.u, uProg);
      const noseRound = 1 - Math.pow(1 - t, 2.5);
      const hProg = 0.34 * noseRound + 0.66 * Math.pow(t, 0.92);
      const vampCrown = 0.0022 * sc * Math.sin(t * Math.PI) * (1 - smoothstep(0.0, 0.34 * Math.PI, absA));
      const hv = lerp(b.h, o.h, hProg) + vampCrown;

      u = lerp(uq, uv, frontFactor);
      v = lerp(vq, vv, frontFactor);
      h = lerp(hq, hv, frontFactor);
    }

    return { u, h, v, s: (v - vHeel) / L, base: b, open: o };
  }

  // Pre-sample & lightly smooth the upper surface grid so any local bare-foot containment push is C^2 smooth
  const pointAt = rawPointAt;

  function normalAt(theta, t) {
    const epsTh = 0.024;
    const epsT = 0.024;
    const pL = pointAt(theta - epsTh, t);
    const pR = pointAt(theta + epsTh, t);
    const t0 = Math.max(0, t - epsT), t1 = Math.min(1, t + epsT);
    const pD = pointAt(theta, t0);
    const pU = pointAt(theta, t1);

    const au = pR.u - pL.u, ah = pR.h - pL.h, av = pR.v - pL.v;
    const bu = pU.u - pD.u, bh = pU.h - pD.h, bv = pU.v - pD.v;
    let nu = ah * bv - av * bh;
    let nh = av * bu - au * bv;
    let nv = au * bh - ah * bu;
    const nl = Math.hypot(nu, nh, nv) || 1;
    return [nu / nl, nh / nl, nv / nl];
  }

  function offsetPoint(theta, t, dist) {
    const p = pointAt(theta, t);
    if (!dist) return p;
    const n = normalAt(theta, t);
    return { ...p, u: p.u + n[0] * dist, h: p.h + n[1] * dist, v: p.v + n[2] * dist };
  }

  return {
    sThroatBase,
    sEyeTop,
    sCollarBack,
    thEyeTop,
    wThroatBase,
    wThroatTop,
    rxCollar,
    baseAt,
    openAt,
    pointAt,
    normalAt,
    offsetPoint,
  };
}

/**
 * Component 1 & 2: Rubber Outsole Tread (part 3) + Sculpted Cupsole Midsole & Welt (part 1).
 */
function buildSoleParts(last, frame) {
  const { sc, flip, L, vHeel, hOutsole, uLat, uMed, emitVert } = last;
  const NTH = 52;

  const midsole = createPartBuilder();
  const outsole = createPartBuilder();

  const outsoleH = Math.min(0.0052 * sc, last.soleThickness * 0.26);
  const weltOut = 0.0013 * sc;
  const baseFlare = 0.0018 * sc;

  const midProfile = [
    [0.94, -0.0018 * sc, 0.88], // tucked inside upper base so zero seam gap ever opens
    [1.00, weltOut, 0.52],      // crisp stitched welt shelf
    [0.64, weltOut + 0.0004 * sc, 0.08],
    [0.52, weltOut - 0.0007 * sc, 0.74], // horizontal foxing channel
    [0.40, weltOut + 0.0005 * sc, 0.10],
    [0.00, baseFlare, 0.30],    // meets top of rubber outsole
  ];

  const midRings = midProfile.map(() => new Int32Array(NTH));
  for (let i = 0; i < NTH; i++) {
    const th = (i / NTH) * TAU;
    const b = frame.baseAt(th);
    const hBot = hOutsole(b.s) + outsoleH;
    const hTop = b.h;
    const bPrev = frame.baseAt(th - 0.025);
    const bNext = frame.baseAt(th + 0.025);
    const tu = bNext.u - bPrev.u, tv = bNext.v - bPrev.v;
    const tl = Math.hypot(tu, tv) || 1;
    const nu = -tv / tl, nv = tu / tl;

    // Front textured toe bumper (`s > 0.85`) + subtle rear cupsole heel stabilizer (`s < 0.22`)
    const isBumper = smoothstep(0.84, 0.94, b.s);
    const bumperRib = isBumper * (0.00085 * sc + 0.00025 * sc * Math.cos(th * 40));
    const isHeelStab = 1 - smoothstep(0.14, 0.26, b.s);

    for (let r = 0; r < midProfile.length; r++) {
      const [tr, rad, hm] = midProfile[r];
      const bump = (r >= 1 && r <= 4) ? bumperRib : 0;
      const stab = (r >= 3 && r <= 5) ? isHeelStab * 0.00065 * sc : 0;
      const u = b.u + nu * (rad + bump + stab);
      const v = b.v + nv * (rad + bump + stab);
      const h = lerp(hBot, hTop, tr);
      midRings[r][i] = emitVert(midsole, u, h, v, hm + isBumper * (r === 3 ? 0.12 : 0), 1);
    }
  }
  for (let r = 0; r < midProfile.length - 1; r++) {
    for (let i = 0; i < NTH; i++) {
      const j = (i + 1) % NTH;
      midsole.quad(midRings[r][i], midRings[r][j], midRings[r + 1][j], midRings[r + 1][i], flip);
    }
  }

  // Outsole sidewall (part = 3) + closed gridded bottom tread
  const outTopRing = new Int32Array(NTH);
  const outMidRing = new Int32Array(NTH);
  const outBotRing = new Int32Array(NTH);

  for (let i = 0; i < NTH; i++) {
    const th = (i / NTH) * TAU;
    const b = frame.baseAt(th);
    const bPrev = frame.baseAt(th - 0.025);
    const bNext = frame.baseAt(th + 0.025);
    const tu = bNext.u - bPrev.u, tv = bNext.v - bPrev.v;
    const tl = Math.hypot(tu, tv) || 1;
    const nu = -tv / tl, nv = tu / tl;

    const h0 = hOutsole(b.s);
    const h1 = h0 + outsoleH;
    const lugWave = 0.5 + 0.5 * Math.cos(th * 32);
    const lugOut = baseFlare + 0.00045 * sc * (lugWave - 0.5);

    outTopRing[i] = emitVert(outsole, b.u + nu * baseFlare, h1, b.v + nv * baseFlare, 0.30, 3);
    outMidRing[i] = emitVert(outsole, b.u + nu * lugOut, lerp(h0, h1, 0.45), b.v + nv * lugOut, 0.12 + 0.40 * (1 - lugWave), 3);
    outBotRing[i] = emitVert(outsole, b.u + nu * (baseFlare - 0.0008 * sc), h0, b.v + nv * (baseFlare - 0.0008 * sc), 0.18, 3);
  }
  for (let i = 0; i < NTH; i++) {
    const j = (i + 1) % NTH;
    outsole.quad(outTopRing[i], outTopRing[j], outMidRing[j], outMidRing[i], flip);
    outsole.quad(outMidRing[i], outMidRing[j], outBotRing[j], outBotRing[i], flip);
  }

  // Dense gridded bottom outsole tread (`NS x NU = 23 x 7`) for gait.js / gaitCheck.mjs
  const NS = 23, NU = 7;
  const botGrid = Array.from({ length: NS }, () => new Int32Array(NU));
  for (let r = 0; r < NS; r++) {
    const s = r / (NS - 1);
    const v = vHeel + s * L;
    const hBase = hOutsole(s);
    const flare = (baseFlare - 0.0009 * sc) * Math.sin(Math.acos(clamp(2 * s - 1, -1, 1)));
    const uMin = uMed(s) - flare;
    const uMax = uLat(s) + flare;

    const grooveS = (
      Math.exp(-(((s - 0.68) / 0.016) ** 2)) +
      Math.exp(-(((s - 0.56) / 0.016) ** 2)) +
      Math.exp(-(((s - 0.42) / 0.018) ** 2)) +
      Math.exp(-(((s - 0.24) / 0.018) ** 2))
    );
    const isEdgeS = r === 0 || r === NS - 1;

    for (let c = 0; c < NU; c++) {
      const q = c / (NU - 1);
      const u = lerp(uMin, uMax, q);
      const isEdgeU = c === 0 || c === NU - 1;
      const centerChannel = !isEdgeU && !isEdgeS && c === 3 && s > 0.18 && s < 0.84 ? 0.75 : 0;
      const recess = (!isEdgeU && !isEdgeS) ? Math.min(1, grooveS + centerChannel) : 0;
      const h = hBase + recess * 0.0010 * sc;
      botGrid[r][c] = emitVert(outsole, u, h, v, 0.12 + 0.72 * recess, 3);
    }
  }
  for (let r = 0; r < NS - 1; r++) {
    for (let c = 0; c < NU - 1; c++) {
      outsole.quad(botGrid[r][c], botGrid[r][c + 1], botGrid[r + 1][c + 1], botGrid[r + 1][c], !flip);
    }
  }

  return [midsole.finish(), outsole.finish()];
}

/**
 * Component 3: Main Upper Shell (Vamp + Quarters, part 0) + Plush Rolled Collar & Snug Inner Sockliner (part 6).
 */
function buildMainUpper(last, frame) {
  const { sc, flip, uAnkle, emitVert } = last;
  const NTH = 52;
  const tRows = [0.0, 0.14, 0.30, 0.46, 0.64, 0.82, 1.00];
  const upper = createPartBuilder();
  const lining = createPartBuilder();

  const rings = tRows.map(() => new Int32Array(NTH));
  for (let r = 0; r < tRows.length; r++) {
    const t = tRows[r];
    const hm = r === 0 ? 0.55 : r === tRows.length - 1 ? 0.35 : 0.0;
    for (let i = 0; i < NTH; i++) {
      const th = (i / NTH) * TAU;
      const p = frame.pointAt(th, t);
      const tuckH = r === 0 ? p.h - 0.0024 * sc : p.h;
      rings[r][i] = emitVert(upper, p.u, tuckH, p.v, hm, 0);
    }
  }
  for (let r = 0; r < tRows.length - 1; r++) {
    for (let i = 0; i < NTH; i++) {
      const j = (i + 1) % NTH;
      upper.quad(rings[r][i], rings[r][j], rings[r + 1][j], rings[r + 1][i], !flip);
    }
  }

  // Thick, plush 3D rolled padded foam collar curving inward right to the ankle skin surface,
  // then descending into a snug dark inner sockliner (`part = 6`) so zero gap ever shows around the ankle!
  const vAnkleCenter = last.vHeel + (last.sAnkle + 0.025) * last.L;
  const collarOuterRing = new Int32Array(NTH);
  const collarRollMid = new Int32Array(NTH);
  const collarCrestRing = new Int32Array(NTH);

  for (let i = 0; i < NTH; i++) {
    const th = (i / NTH) * TAU;
    const o = frame.openAt(th);
    const du = uAnkle - o.u;
    const dv = o.inCollar > 0.3 ? (vAnkleCenter - o.v) * o.inCollar : 0;
    const pad = 0.28 + 0.72 * o.inCollar;

    collarOuterRing[i] = rings[tRows.length - 1][i];
    collarRollMid[i] = emitVert(
      upper,
      o.u + du * (0.045 * pad),
      o.h + 0.0026 * sc * pad,
      o.v + dv * (0.045 * pad),
      0.14,
      0,
    );
    collarCrestRing[i] = emitVert(
      upper,
      o.u + du * (0.115 * pad),
      o.h + 0.0020 * sc * pad,
      o.v + dv * (0.115 * pad),
      0.24,
      0,
    );
  }
  for (let i = 0; i < NTH; i++) {
    const j = (i + 1) % NTH;
    upper.quad(collarOuterRing[i], collarOuterRing[j], collarRollMid[j], collarRollMid[i], !flip);
    upper.quad(collarRollMid[i], collarRollMid[j], collarCrestRing[j], collarCrestRing[i], !flip);
  }

  // Inner mesh sockliner (`part = 6`): rolls inward to seal against the ankle shaft (`inF = 0.36`)
  // and drops 21 mm inside the shoe cup with shaded interior hem values so dark shoes never show a pale silver collar ring.
  const linSteps = [
    [0.115, 0.0020 * sc, 0.66],
    [0.220, -0.0008 * sc, 0.76],
    [0.310, -0.0075 * sc, 0.86],
    [0.360, -0.0210 * sc, 0.95],
  ];
  const linRings = linSteps.map(() => new Int32Array(NTH));
  for (let i = 0; i < NTH; i++) {
    const th = (i / NTH) * TAU;
    const o = frame.openAt(th);
    const du = uAnkle - o.u;
    const dv = o.inCollar > 0.3 ? (vAnkleCenter - o.v) * o.inCollar : 0;
    const pad = 0.30 + 0.70 * o.inCollar;
    const depthScale = 0.25 + 0.75 * o.inCollar;

    for (let sIdx = 0; sIdx < linSteps.length; sIdx++) {
      const [inF, dh, hm] = linSteps[sIdx];
      const u = o.u + du * (inF * pad);
      const v = o.v + dv * (inF * pad);
      const h = Math.max(last.hWelt(o.s) + 0.004 * sc, o.h + (dh >= 0 ? dh * pad : dh * depthScale));
      linRings[sIdx][i] = emitVert(lining, u, h, v, hm, 6);
    }
  }
  for (let r = 0; r < linRings.length - 1; r++) {
    for (let i = 0; i < NTH; i++) {
      const j = (i + 1) % NTH;
      lining.quad(linRings[r][i], linRings[r][j], linRings[r + 1][j], linRings[r + 1][i], !flip);
    }
  }

  return [upper.finish(), lining.finish()];
}

/**
 * Helper: build a stitched 3D leather/suede overlay patch on `frame` with beveled perimeter tuck.
 */
function buildOverlayPatch(last, frame, {
  th0, th1, nTh, nT, thickness, partId, tRange, stitchTop = true, stitchBot = false, stitchSides = true,
}) {
  const { flip, emitVert } = last;
  const b = createPartBuilder();
  const rows = nT + 2;
  const cols = nTh + 2;
  const grid = Array.from({ length: rows }, () => new Int32Array(cols));

  for (let c = 0; c < cols; c++) {
    const isLeftBevel = c === 0;
    const isRightBevel = c === cols - 1;
    const uc = clamp((c - 0.5) / nTh, 0, 1);
    const th = lerp(th0, th1, isLeftBevel ? 0 : isRightBevel ? 1 : (c - 1) / (nTh - 1));
    const [tLo, tHi] = tRange(th, uc);

    for (let r = 0; r < rows; r++) {
      const isBotBevel = r === 0;
      const isTopBevel = r === rows - 1;
      const tr = isBotBevel ? 0 : isTopBevel ? 1 : (r - 1) / (nT - 1);
      const t = lerp(tLo, tHi, tr);
      const onBevel = isBotBevel || isTopBevel || isLeftBevel || isRightBevel;
      const off = onBevel ? 0.00005 : thickness;

      let hm = 0.04;
      if (onBevel) hm = 0.58;
      else if ((r === rows - 2 && stitchTop) || (r === 1 && stitchBot) || ((c === 1 || c === cols - 2) && stitchSides)) hm = 0.44;

      const p = frame.offsetPoint(th, t, off);
      grid[r][c] = emitVert(b, p.u, p.h, p.v, hm, partId);
    }
  }
  for (let r = 0; r < rows - 1; r++) {
    for (let c = 0; c < cols - 1; c++) {
      b.quad(grid[r][c], grid[r][c + 1], grid[r + 1][c + 1], grid[r + 1][c], !flip);
    }
  }
  return b.finish();
}

/**
 * Component 4 & 5:
 * - Sculpted Suede Forefoot Mudguard / T-Toe Wrap (part 4)
 * - U-Throat Stitched Suede Eyestay Placket (part 4) + 5 pairs of 3D Eyelet Rings (part 6)
 * - Tonal Suede Lower Heel Counter Cup (part 4)
 * - Rounded Contrast Achilles Moustache Heel Tab & Sleek Tapered Court Side-Stripes (part 5)
 */
function buildOverlaysAndEyelets(last, frame) {
  const { sc, flip, emitVert } = last;
  const parts = [];

  // 1. Classic court T-toe / forefoot suede mudguard (`theta` in [-0.35pi, +0.35pi], `part = 4`),
  //    with a subtle center T-toe tab and smooth swept side wings curving all the way into the welt seam (zero boxy vertical chop!)
  parts.push(buildOverlayPatch(last, frame, {
    th0: -0.35 * Math.PI,
    th1: 0.35 * Math.PI,
    nTh: 27,
    nT: 4,
    thickness: 0.00080 * sc,
    partId: 4,
    stitchTop: true,
    stitchSides: false,
    tRange: (th) => {
      const q = Math.abs(th) / (0.35 * Math.PI);
      const centerTab = 0.085 * Math.exp(-((q / 0.16) ** 2));
      const wingSweep = Math.pow(smoothstep(0.10, 1.0, q), 1.15);
      const tHi = lerp(0.275 + centerTab, 0.018, wingSweep);
      return [0.008, Math.max(0.022, tHi)];
    },
  }));

  // 2. U-throat stitched leather eyestay placket (`theta` in [-thE, +thE], `part = 0`), matching the main upper
  //    leather with a crisp 3D stitch-bevel so light sneakers have a clean heritage court throat instead of a dark grey V-patch.
  const thE = frame.thEyeTop * 1.03;
  parts.push(buildOverlayPatch(last, frame, {
    th0: -thE,
    th1: thE,
    nTh: 27,
    nT: 3,
    thickness: 0.00125 * sc,
    partId: 0,
    stitchTop: false,
    stitchBot: true,
    stitchSides: false,
    tRange: (th) => {
      const q = Math.abs(th) / thE;
      const topTaper = smoothstep(0.87, 1.0, q);
      return [lerp(lerp(0.71, 0.68, q), 0.97, topTaper), 0.994];
    },
  }));

  // 3. Tonal suede lower heel counter cup (`theta` in [0.70pi, 1.30pi], `part = 4`), sweeping smoothly into the welt at its front ends
  parts.push(buildOverlayPatch(last, frame, {
    th0: 0.70 * Math.PI,
    th1: 1.30 * Math.PI,
    nTh: 19,
    nT: 4,
    thickness: 0.00095 * sc,
    partId: 4,
    stitchTop: true,
    stitchSides: false,
    tRange: (th) => {
      const q = Math.abs(th - Math.PI) / (0.30 * Math.PI);
      return [0.008, Math.max(0.022, lerp(0.50, 0.020, Math.pow(q, 1.35)))];
    },
  }));

  // 4. Rounded contrast Achilles heel moustache tab (`theta` in [0.79pi, 1.21pi], `part = 5`)
  parts.push(buildOverlayPatch(last, frame, {
    th0: 0.79 * Math.PI,
    th1: 1.21 * Math.PI,
    nTh: 15,
    nT: 3,
    thickness: 0.00150 * sc,
    partId: 5,
    stitchTop: false,
    stitchBot: true,
    stitchSides: true,
    tRange: (th) => {
      const q = Math.abs(th - Math.PI) / (0.21 * Math.PI);
      return [lerp(0.60, 0.76, q * q), 0.985];
    },
  }));

  // 5. Iconic swept court vector stripes across the MIDDLE of lateral & medial quarters (`part = 5`),
  //    leaving balanced upper leather reveal both BELOW the stripe (above the midsole welt) and ABOVE the stripe (below the ankle collar).
  for (const side of [1, -1]) {
    const thStart = side > 0 ? 0.230 * Math.PI : 1.770 * Math.PI;
    const thEnd = side > 0 ? 0.790 * Math.PI : 1.210 * Math.PI;
    const thLo = Math.min(thStart, thEnd), thHi = Math.max(thStart, thEnd);
    parts.push(buildOverlayPatch(last, frame, {
      th0: thLo,
      th1: thHi,
      nTh: 21,
      nT: 3,
      thickness: 0.00130 * sc,
      partId: 5,
      stitchTop: true,
      stitchBot: true,
      stitchSides: true,
      tRange: (th) => {
        const q = side > 0 ? (th - thLo) / (thHi - thLo) : (thHi - th) / (thHi - thLo);
        const center = 0.355 + 0.025 * Math.sin(q * Math.PI) + 0.015 * q;
        const tipTaper = 0.28 + 0.72 * smoothstep(0.0, 0.16, q);
        const rearTaper = 1.0 - 0.20 * smoothstep(0.75, 1.0, q);
        const halfBand = lerp(0.096, 0.068, Math.pow(q, 0.75)) * tipTaper * rearTaper;
        return [clamp(center - halfBand, 0.245, 0.56), clamp(center + halfBand, 0.32, 0.60)];
      },
    }));
  }

  // 6. Six pairs of 3D circular eyelet rings seated along lateral & medial eyestays (`part = 6`)
  const eyelets = { lat: [], med: [] };
  const eyeletBuilder = createPartBuilder();
  const nEye = 6;
  const ringSides = 6;
  const rOuter = 0.0028 * sc;
  const rInner = 0.00115 * sc;

  for (let k = 0; k < nEye; k++) {
    const q = lerp(0.14, 0.91, k / (nEye - 1));
    for (const dir of [1, -1]) {
      const th = dir * q * frame.thEyeTop;
      const t = 0.905;
      const center = frame.offsetPoint(th, t, 0.00145 * sc);
      const nrm = frame.normalAt(th, t);
      const pA = frame.pointAt(th + 0.02, t), pB = frame.pointAt(th - 0.02, t);
      let e1 = [pA.u - pB.u, pA.h - pB.h, pA.v - pB.v];
      const l1 = Math.hypot(...e1) || 1;
      e1 = e1.map((x) => x / l1);
      const e2 = [
        nrm[1] * e1[2] - nrm[2] * e1[1],
        nrm[2] * e1[0] - nrm[0] * e1[2],
        nrm[0] * e1[1] - nrm[1] * e1[0],
      ];

      const outerRing = new Int32Array(ringSides);
      const crestRing = new Int32Array(ringSides);
      const holeRing = new Int32Array(ringSides);
      for (let s = 0; s < ringSides; s++) {
        const a = (s / ringSides) * TAU;
        const ca = Math.cos(a), sa = Math.sin(a);
        const off = (rad, lift) => [
          center.u + (e1[0] * ca + e2[0] * sa) * rad + nrm[0] * lift,
          center.h + (e1[1] * ca + e2[1] * sa) * rad + nrm[1] * lift,
          center.v + (e1[2] * ca + e2[2] * sa) * rad + nrm[2] * lift,
        ];
        const pOut = off(rOuter, 0);
        const pCrest = off(lerp(rInner, rOuter, 0.55), 0.00075 * sc);
        const pHole = off(rInner, -0.0004 * sc);
        outerRing[s] = emitVert(eyeletBuilder, pOut[0], pOut[1], pOut[2], 0.58, 6);
        crestRing[s] = emitVert(eyeletBuilder, pCrest[0], pCrest[1], pCrest[2], 0.05, 6);
        holeRing[s] = emitVert(eyeletBuilder, pHole[0], pHole[1], pHole[2], 0.95, 6);
      }
      for (let s = 0; s < ringSides; s++) {
        const sn = (s + 1) % ringSides;
        eyeletBuilder.quad(outerRing[s], outerRing[sn], crestRing[sn], crestRing[s], !flip);
        eyeletBuilder.quad(crestRing[s], crestRing[sn], holeRing[sn], holeRing[s], !flip);
      }

      const anchor = { u: center.u, h: center.h, v: center.v, nrm };
      if (dir > 0) eyelets.lat.push(anchor);
      else eyelets.med.push(anchor);
    }
  }
  parts.push(eyeletBuilder.finish());

  return { parts, eyelets };
}

/**
 * Component 6: Plush Cushioned 3D Padded Tongue (part 0, inner lining part 6) + Woven Crest Label (part 5).
 * Wide enough to tuck cleanly under both eyestays, cushioned just ~2.2 mm beneath the 5 lace bars,
 * and curving smoothly backward at its rounded top crest to rest snugly against the front ankle!
 */
function buildTongue(last, frame) {
  const { sc, flip, L, vHeel, frontSkinVAt, hDeck, emitVert } = last;
  const tongueFront = createPartBuilder();
  const liningBack = createPartBuilder();
  const badge = createPartBuilder();

  const NR = 13, NC = 9;

  const rowPose = (qr) => {
    const qEye = lerp(-0.06, 1.18, qr);
    const qClamped = clamp(qEye, 0.05, 0.96);
    const oLat = frame.openAt(qClamped * frame.thEyeTop);
    const oMed = frame.openAt(-qClamped * frame.thEyeTop);

    const uCenter = 0.5 * (oLat.u + oMed.u);
    let hEyestay = 0.5 * (oLat.h + oMed.h);
    let vEyestay = 0.5 * (oLat.v + oMed.v);

    if (qEye < 0.05) {
      const under = (0.05 - qEye) / 0.11;
      vEyestay += under * 0.015 * sc;
      hEyestay -= under * 0.0032 * sc;
    } else if (qEye > 0.96) {
      const above = (qEye - 0.96) / 0.22;
      hEyestay += above * 0.0108 * sc;
      vEyestay -= smoothstep(0, 1, above) * 0.0018 * sc;
    }

    // Cushion bed clears the full anterior ankle & dorsal instep profile at every row so skin never pokes through
    const laceZone = 1 - smoothstep(0.88, 1.06, qEye);
    const frontClearMargin = (last.restPitch > 0 ? 0.0110 : 0.0062) * sc;
    const skinClearV = frontSkinVAt(hEyestay) + frontClearMargin;
    const v = Math.max(vEyestay - 0.0005 * sc * laceZone, skinClearV);
    const s = (v - vHeel) / L;
    const hCenter = Math.max(hEyestay - 0.0012 * sc * laceZone, hDeck(clamp(s, 0, 1)) + 0.0032 * sc);

    const spanHalf = 0.5 * Math.abs(oLat.u - oMed.u);
    const crestArch = qr > 0.82 ? Math.sqrt(Math.max(0.24, 1 - (((qr - 0.82) / 0.19) ** 2))) : 1;
    const halfWidth = Math.max(0.0195 * sc, spanHalf + 0.0078 * sc) * crestArch;
    return { s, v, uCenter, hCenter, halfWidth, qEye };
  };

  const frontGrid = Array.from({ length: NR }, () => new Int32Array(NC));
  const rimMidGrid = Array.from({ length: NR }, () => new Int32Array(NC));
  const rimBackGrid = Array.from({ length: NR }, () => new Int32Array(NC));
  const backGrid = Array.from({ length: NR }, () => new Int32Array(NC));
  const padThick = 0.0046 * sc;

  for (let r = 0; r < NR; r++) {
    const qr = r / (NR - 1);
    const { v, uCenter, hCenter, halfWidth } = rowPose(qr);
    const pNext = rowPose(Math.min(1, qr + 0.06)), pPrev = rowPose(Math.max(0, qr - 0.06));
    const dv = pNext.v - pPrev.v, dh = pNext.hCenter - pPrev.hCenter;
    const nl = Math.hypot(dv, dh) || 1;
    const nh = -dv / nl, nv = dh / nl;

    const inLaceBed = 1 - smoothstep(0.68, 0.82, qr);

    for (let c = 0; c < NC; c++) {
      const qc = (c / (NC - 1)) * 2 - 1;
      const u = uCenter + qc * halfWidth;
      const arch = Math.cos(qc * Math.PI * 0.5);
      const dome = 0.0016 * sc * arch - 0.0020 * sc * (1 - arch);
      const thick = padThick * (0.45 + 0.55 * arch) * (r === NR - 1 ? 0.65 : 1);
      const fh = hCenter + dome * nh;
      const fv = v + dome * nv;

      const onEdge = r === NR - 1 || c === 0 || c === NC - 1;
      const hmFront = onEdge ? 0.44 : lerp(0.05, 0.28 * arch + 0.14, inLaceBed);
      frontGrid[r][c] = emitVert(tongueFront, u, fh, fv, hmFront, 0);
      rimMidGrid[r][c] = emitVert(
        tongueFront,
        u * 0.995,
        hCenter + (dome - 0.45 * thick) * nh + (r === NR - 1 ? 0.0010 * sc : 0),
        v + (dome - 0.45 * thick) * nv,
        0.24,
        0,
      );
      rimBackGrid[r][c] = emitVert(tongueFront, u, hCenter + (dome - thick) * nh, v + (dome - thick) * nv, 0.58, 0);
      backGrid[r][c] = emitVert(liningBack, u, hCenter + (dome - thick) * nh, v + (dome - thick) * nv, 0.86, 6);
    }
  }
  for (let r = 0; r < NR - 1; r++) {
    for (let c = 0; c < NC - 1; c++) {
      tongueFront.quad(frontGrid[r][c], frontGrid[r][c + 1], frontGrid[r + 1][c + 1], frontGrid[r + 1][c], !flip);
      liningBack.quad(backGrid[r][c], backGrid[r + 1][c], backGrid[r + 1][c + 1], backGrid[r][c + 1], !flip);
    }
  }
  // Plush 2-segment rounded top & upper-side foam roll on the exposed tongue crest
  const topR = NR - 1;
  for (let c = 0; c < NC - 1; c++) {
    tongueFront.quad(frontGrid[topR][c], frontGrid[topR][c + 1], rimMidGrid[topR][c + 1], rimMidGrid[topR][c], !flip);
    tongueFront.quad(rimMidGrid[topR][c], rimMidGrid[topR][c + 1], rimBackGrid[topR][c + 1], rimBackGrid[topR][c], !flip);
  }
  for (let r = 8; r < topR; r++) {
    tongueFront.quad(frontGrid[r][0], rimMidGrid[r][0], rimMidGrid[r + 1][0], frontGrid[r + 1][0], !flip);
    tongueFront.quad(rimMidGrid[r][0], rimBackGrid[r][0], rimBackGrid[r + 1][0], rimMidGrid[r + 1][0], !flip);
    tongueFront.quad(frontGrid[r][NC - 1], frontGrid[r + 1][NC - 1], rimMidGrid[r + 1][NC - 1], rimMidGrid[r][NC - 1], !flip);
    tongueFront.quad(rimMidGrid[r][NC - 1], rimMidGrid[r + 1][NC - 1], rimBackGrid[r + 1][NC - 1], rimBackGrid[r][NC - 1], !flip);
  }

  // Woven tongue crest label badge (`part = 5`) positioned cleanly above the top lace knot (`qr` in [0.84, 0.955])
  const bRows = [0.845, 0.860, 0.940, 0.955];
  const bCols = [-0.40, -0.34, 0.34, 0.40];
  const bGrid = Array.from({ length: 4 }, () => new Int32Array(4));
  for (let r = 0; r < 4; r++) {
    const qr = bRows[r];
    const { v, uCenter, hCenter, halfWidth } = rowPose(qr);
    const pNext = rowPose(Math.min(1, qr + 0.04)), pPrev = rowPose(Math.max(0, qr - 0.04));
    const dv = pNext.v - pPrev.v, dh = pNext.hCenter - pPrev.hCenter;
    const nl = Math.hypot(dv, dh) || 1;
    const nh = -dv / nl, nv = dh / nl;
    for (let c = 0; c < 4; c++) {
      const qc = bCols[c];
      const onRim = r === 0 || r === 3 || c === 0 || c === 3;
      const arch = Math.cos(qc * Math.PI * 0.5);
      const dome = 0.0016 * sc * arch - 0.0020 * sc * (1 - arch) + (onRim ? 0.0001 * sc : 0.00075 * sc);
      bGrid[r][c] = emitVert(badge, uCenter + qc * halfWidth, hCenter + dome * nh, v + dome * nv, onRim ? 0.65 : 0.10, 5);
    }
  }
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      badge.quad(bGrid[r][c], bGrid[r][c + 1], bGrid[r + 1][c + 1], bGrid[r + 1][c], !flip);
    }
  }

  return { parts: [tongueFront.finish(), liningBack.finish(), badge.finish()], rowPose };
}

/**
 * Component 7: 3D Criss-Crossed Flat-Oval Woven Shoelaces + Clean Low-Profile Tied Bow (part 2).
 */
function buildShoelaces(last, eyelets, rowPose = null) {
  const { sc, flip, emitVert } = last;
  const b = createPartBuilder();
  const halfW = 0.0029 * sc;
  const halfT = 0.00105 * sc;

  // Sample tongue front dome at height `hRef` so every lace ribbon sits strictly proud of the padded tongue
  const tongueFrontAt = (u, hRef) => {
    if (!rowPose) return null;
    let bestQr = 0.4, bestDiff = Infinity;
    for (let s = 0; s <= 16; s++) {
      const qr = s / 16;
      const rp = rowPose(qr);
      const diff = Math.abs(rp.hCenter - hRef);
      if (diff < bestDiff) { bestDiff = diff; bestQr = qr; }
    }
    const rp = rowPose(bestQr);
    const pNext = rowPose(Math.min(1, bestQr + 0.05)), pPrev = rowPose(Math.max(0, bestQr - 0.05));
    const dv = pNext.v - pPrev.v, dh = pNext.hCenter - pPrev.hCenter;
    const nl = Math.hypot(dv, dh) || 1;
    const nh = -dv / nl, nv = dh / nl;
    const qc = clamp((u - rp.uCenter) / Math.max(1e-4, rp.halfWidth), -1, 1);
    const arch = Math.cos(qc * Math.PI * 0.5);
    const dome = 0.0016 * sc * arch - 0.0020 * sc * (1 - arch);
    return { h: rp.hCenter + dome * nh, v: rp.v + dome * nv, nh, nv };
  };

  function addRibbon(pts, wScale = 1, tScale = 1) {
    const n = pts.length;
    const rings = Array.from({ length: n }, () => new Int32Array(4));
    for (let i = 0; i < n; i++) {
      const p = pts[i];
      const p0 = pts[Math.max(0, i - 1)], p1 = pts[Math.min(n - 1, i + 1)];
      let t = [p1.u - p0.u, p1.h - p0.h, p1.v - p0.v];
      const tl = Math.hypot(...t) || 1;
      t = t.map((x) => x / tl);

      let nrm = p.up || [0, 0.80, 0.60];
      const dt = nrm[0] * t[0] + nrm[1] * t[1] + nrm[2] * t[2];
      nrm = [nrm[0] - dt * t[0], nrm[1] - dt * t[1], nrm[2] - dt * t[2]];
      const nl = Math.hypot(...nrm) || 1;
      nrm = nrm.map((x) => x / nl);
      const bi = [
        t[1] * nrm[2] - t[2] * nrm[1],
        t[2] * nrm[0] - t[0] * nrm[2],
        t[0] * nrm[1] - t[1] * nrm[0],
      ];

      const endTaper = (i === 0 || i === n - 1) ? 0.62 : 1.0;
      const rw = halfW * wScale * endTaper;
      const rt = halfT * tScale * endTaper;
      const offsets = [
        [bi[0] * rw, bi[1] * rw, bi[2] * rw, 0.18],
        [nrm[0] * rt, nrm[1] * rt, nrm[2] * rt, 0.0],
        [-bi[0] * rw, -bi[1] * rw, -bi[2] * rw, 0.18],
        [-nrm[0] * rt, -nrm[1] * rt, -nrm[2] * rt, 0.45],
      ];
      for (let s = 0; s < 4; s++) {
        const [du, dh, dv, hExtra] = offsets[s];
        rings[i][s] = emitVert(b, p.u + du, p.h + dh, p.v + dv, clamp(p.hem + hExtra, 0, 1), 2);
      }
    }
    for (let i = 0; i < n - 1; i++) {
      for (let s = 0; s < 4; s++) {
        const sn = (s + 1) % 4;
        b.quad(rings[i][s], rings[i][sn], rings[i + 1][sn], rings[i + 1][s], flip);
      }
    }
  }

  function spanBetween(eA, eB, overBoost = 0, underDip = 0) {
    const N = 7;
    const pts = [];
    for (let i = 0; i < N; i++) {
      const q = i / (N - 1);
      const bell = Math.sin(q * Math.PI);
      const centerPeak = Math.exp(-(((q - 0.5) / 0.24) ** 2));
      const up = [
        lerp(eA.nrm[0], eB.nrm[0], q) * 0.32,
        lerp(eA.nrm[1], eB.nrm[1], q),
        lerp(eA.nrm[2], eB.nrm[2], q),
      ];
      const ul = Math.hypot(...up) || 1;
      up[0] /= ul; up[1] /= ul; up[2] /= ul;

      const endTuck = -0.0013 * sc * (1 - smoothstep(0.0, 0.22, Math.min(q, 1 - q)));
      const bridgeLift = 0.0022 * sc * bell + overBoost * centerPeak - underDip * centerPeak + endTuck;
      const u = lerp(eA.u, eB.u, q);
      let h = lerp(eA.h, eB.h, q) + up[1] * bridgeLift;
      let v = lerp(eA.v, eB.v, q) + up[2] * bridgeLift;
      if (i > 0 && i < N - 1) {
        const tf = tongueFrontAt(u, h);
        if (tf) {
          const minClear = (0.0017 * sc + overBoost - underDip * 0.5) * bell;
          const proj = (h - tf.h) * tf.nh + (v - tf.v) * tf.nv;
          if (proj < minClear) {
            const push = minClear - proj;
            h += tf.nh * push;
            v += tf.nv * push;
          }
        }
      }
      const hm = (i === 0 || i === N - 1) ? 0.72 : underDip > 0 ? 0.42 * centerPeak : 0.04;
      pts.push({ u, h, v, up, hem: hm });
    }
    return pts;
  }

  const nEye = eyelets.lat.length;
  if (nEye >= 2) {
    // 1. Clean bottom horizontal starter bar across eyelet pair 0
    addRibbon(spanBetween(eyelets.med[0], eyelets.lat[0], 0.0004 * sc, 0));

    // 2. Four crisp X-crossings up the U-throat, alternating over/under cleanly
    for (let k = 0; k < nEye - 1; k++) {
      const medOver = k % 2 === 0;
      addRibbon(spanBetween(
        eyelets.med[k],
        eyelets.lat[k + 1],
        medOver ? 0.0017 * sc : 0,
        medOver ? 0 : 0.0003 * sc,
      ));
      addRibbon(spanBetween(
        eyelets.lat[k],
        eyelets.med[k + 1],
        medOver ? 0 : 0.0017 * sc,
        medOver ? 0.0003 * sc : 0,
      ));
    }

    // 3. Top lock bar + neat tied center knot & angled bow loops below the woven tongue label
    const eL = eyelets.lat[nEye - 1];
    const eM = eyelets.med[nEye - 1];
    const topSpan = spanBetween(eM, eL, 0.0006 * sc, 0);
    addRibbon(topSpan, 0.88, 0.90);

    const mid = topSpan[Math.floor(topSpan.length / 2)];
    const up = mid.up;
    addRibbon([
      { u: mid.u - 0.0032 * sc, h: mid.h + up[1] * 0.0014 * sc, v: mid.v + up[2] * 0.0014 * sc, up, hem: 0.35 },
      { u: mid.u, h: mid.h + up[1] * 0.0024 * sc, v: mid.v + up[2] * 0.0024 * sc, up, hem: 0.06 },
      { u: mid.u + 0.0032 * sc, h: mid.h + up[1] * 0.0014 * sc, v: mid.v + up[2] * 0.0014 * sc, up, hem: 0.35 },
    ], 1.18, 1.35);

    for (const dir of [-1, 1]) {
      const loopW = 0.0135 * sc * dir;
      const loopPts = [];
      const NL = 9;
      for (let i = 0; i < NL; i++) {
        const a = (i / (NL - 1)) * Math.PI;
        const reach = Math.sin(a);
        const spread = Math.cos(a) * 0.0024 * sc;
        // Angle bow loops gently forward/downward across the upper eyestay so they sit clear of the tongue badge
        const droop = -0.0032 * sc * reach;
        const fwdTilt = 0.0038 * sc * reach;
        const lift = (0.0022 + 0.0014 * reach) * sc;
        loopPts.push({
          u: mid.u + loopW * reach,
          h: mid.h + up[1] * lift + droop - spread * 0.25,
          v: mid.v + up[2] * lift + fwdTilt + spread * 0.85,
          up,
          hem: (i === 0 || i === NL - 1) ? 0.55 : 0.08,
        });
      }
      addRibbon(loopPts, 0.76, 0.82);
    }
  }

  return b.finish();
}

function mergeShoeParts(parts) {
  const valid = parts.filter(Boolean);
  if (!valid.length) return null;
  let nv = 0, ni = 0;
  for (const p of valid) {
    nv += p.positions.length / 3;
    ni += p.indices.length;
  }
  const out = {
    positions: new Float32Array(nv * 3),
    hem: new Float32Array(nv),
    part: new Float32Array(nv),
    skinIndex: new Uint16Array(nv * 4),
    skinWeight: new Float32Array(nv * 4),
    indices: new Uint32Array(ni),
  };
  let ov = 0, oi = 0;
  for (const p of valid) {
    const n = p.positions.length / 3;
    out.positions.set(p.positions, ov * 3);
    out.hem.set(p.hem, ov);
    out.part.set(p.part, ov);
    out.skinIndex.set(p.skinIndex, ov * 4);
    out.skinWeight.set(p.skinWeight, ov * 4);
    for (let i = 0; i < p.indices.length; i++) out.indices[oi + i] = p.indices[i] + ov;
    ov += n;
    oi += p.indices.length;
  }
  return out;
}

/**
 * Build a complete pair (Left + Right) of parametric 3D sneakers for `host`.
 */
export function buildSneakers(host, spec) {
  const s = (host.params?.height || 1.75) / 1.75;
  const sole = (spec.sole ?? 0.024) * Math.max(0.7, s);
  const allParts = [];
  const covered = [];

  for (const side of ['L', 'R']) {
    const last = measureFootLast(host, side, sole);
    const frame = buildUpperFrame(last);
    allParts.push(...buildSoleParts(last, frame));
    allParts.push(...buildMainUpper(last, frame));
    const overlays = buildOverlaysAndEyelets(last, frame);
    allParts.push(...overlays.parts);
    const tongue = buildTongue(last, frame);
    allParts.push(...tongue.parts);
    if (spec.laces !== false) {
      allParts.push(buildShoelaces(last, overlays.eyelets, tongue.rowPose));
    }
    covered.push(...last.covered);
  }

  const merged = mergeShoeParts(allParts);
  if (!merged) return null;
  merged.sole = sole;
  merged.covered = covered;
  return merged;
}

/**
 * Build a complete pair (Left + Right) of sculpted parametric boots, rain boots, dress shoes,
 * or slippers fitted to each wearer's anatomical foot last and (for boots) calf contour.
 *
 * Uses separately meshed, hard-creased outsole (part 1) and upper (part 0) + inner lining (part 6)
 * so the sole/upper welt is razor-crisp with zero toe-mesh sawtooth, zero lateral duck-foot splay,
 * and balanced heel-to-forefoot proportions.
 */
export function buildFootwear(host, spec) {
  const sScale = (host.params?.height || 1.75) / 1.75;
  const sole = (spec.sole ?? 0.018) * Math.max(0.7, sScale);
  const isBoot = (spec.collar ?? 2) < 1.8;
  const isWellies = spec.fabric === 'rubber';
  const isSlipper = spec.fabric === 'fleece';
  const isDress = !isBoot && !isSlipper;

  const P = host.body.positions;
  const SI = host.body.skinIndex;
  const SW = host.body.skinWeight;
  const nBodyVerts = P.length / 3;
  const J = host.joints;

  const allParts = [];
  const covered = [];

  for (const side of ['L', 'R']) {
    const last = measureFootLast(host, side, sole);
    const {
      m, flip, sc, L, vHeel, vToe, ankleH, collarH, halfW,
      uAnkle, rxAnkle, vAnkleBack, vAnkleFront, frontSkinVAt,
      baseFloor, A, lat, fwd, bFoot, bToe, bCalf, toBind, localPts,
      sampleBaseUV, uAxis,
    } = last;

    // Style-tuned planform: refined almond-round toe for boots & dress shoes, cozy rounded oval for slippers.
    const toeNarrow = isDress ? 0.14 : isBoot ? (isWellies ? 0.04 : 0.07) : 0.02;
    const widthBoost = isSlipper ? 0.0022 * sc : isWellies ? 0.0018 * sc : 0;
    const baseUV = (theta) => {
      const b = sampleBaseUV(theta);
      const ax = uAxis(b.s);
      const shrink = 1 - toeNarrow * smoothstep(0.68, 1.0, b.s);
      const u = ax + (b.u - ax) * shrink + Math.sin(theta) * widthBoost;
      return { u, v: b.v, s: b.s };
    };
    const uLatF = (s) => baseUV(Math.acos(clamp(2 * s - 1, -1, 1))).u;
    const uMedF = (s) => baseUV(TAU - Math.acos(clamp(2 * s - 1, -1, 1))).u;

    // Sculpted outsole bottom & razor-clean horizontal welt profile.
    // Both heel and forefoot ball touch `h = -sole` so `soleLift` seats level with exact gait contact,
    // while heeled shoes carve a visible arch waist and slim forefoot sole thickness.
    const heelBevel = (isSlipper ? 0.0020 : 0.0024) * sc;
    const toeSpring = (isSlipper ? 0.0032 : isDress ? 0.0044 : 0.0052) * sc;
    const archLift = isSlipper ? 0 : (isWellies ? 0.0038 : isBoot ? 0.0052 : 0.0046) * sc;

    const hSoleBot = (s) => {
      let h = -sole;
      if (s < 0.04) {
        const t = (0.04 - s) / 0.04;
        h += heelBevel * t * t;
      } else if (!isSlipper && s > 0.28 && s < 0.52) {
        const q = (s - 0.28) / 0.24;
        h += archLift * Math.pow(Math.sin(q * Math.PI), 1.3);
      } else if (s > 0.80) {
        const t = (s - 0.80) / 0.20;
        h += toeSpring * t * t;
      }
      return h;
    };

    const foreSoleThick = isSlipper
      ? sole + 0.0012 * sc
      : (isWellies ? 0.0125 : isBoot ? 0.0102 : 0.0084) * sc;
    const heelSoleThick = sole + (isSlipper ? 0.0012 : 0.0010) * sc;

    const hWeltLine = (s) => {
      const thick = isSlipper
        ? foreSoleThick
        : lerp(heelSoleThick, foreSoleThick, smoothstep(0.28, 0.42, s));
      return hSoleBot(s) + thick;
    };

    // Skinning weights: bottom 48 mm strictly Foot + Toe0 (matching gait.js measureFeet),
    // smoothly blending into Calf above the ankle bend for tall boot shafts.
    const calfStartH = -sole + Math.max(0.048, 0.048 * sc);
    const emitVert = (builder, u, h, v, hemVal, partVal) => {
      const fy = baseFloor + h;
      const wToe = h < ankleH * 0.95 ? smoothstep(vToe - 0.024 * sc, vToe + 0.024 * sc, v) : 0;
      let wCalf = 0;
      if (isBoot) {
        wCalf = h > calfStartH
          ? smoothstep(calfStartH, ankleH + 0.032 * sc, h) * (1 - wToe)
          : 0;
      } else if (h > calfStartH) {
        const sLoc = (v - vHeel) / L;
        const collarZone = 1 - smoothstep(0.28, 0.44, sLoc);
        wCalf = 0.26 * smoothstep(calfStartH, ankleH + 0.008 * sc, h) * collarZone * (1 - wToe);
      }
      const wFoot = Math.max(0, 1 - wToe - wCalf);
      const bp = toBind(u, fy, v, wFoot, wToe, wCalf);
      return builder.vert(bp[0], bp[1], bp[2], hemVal, partVal, bFoot, wFoot, bToe, wToe, bCalf, wCalf);
    };

    // --- 1. Hard-creased Outsole & Welt (part = 1) + Dense Flat Contact Grid ---
    const NTH = 56;
    const solePart = createPartBuilder();
    const weltOut = (isWellies ? 0.0020 : isBoot ? 0.0016 : isDress ? 0.0012 : 0.0010) * sc;
    const soleProf = [
      [0.94, -0.0018 * sc, 0.72], // tucked cleanly inside upper base
      [1.00, weltOut, 0.48],      // crisp welt ledge
      [0.46, weltOut * 0.85, 0.08],
      [0.00, weltOut * 0.42, 0.24],
    ];
    const soleRings = soleProf.map(() => new Int32Array(NTH));
    for (let i = 0; i < NTH; i++) {
      const th = (i / NTH) * TAU;
      const b = baseUV(th);
      const bPrev = baseUV(th - 0.025);
      const bNext = baseUV(th + 0.025);
      const tu = bNext.u - bPrev.u, tv = bNext.v - bPrev.v;
      const tl = Math.hypot(tu, tv) || 1;
      const nu = -tv / tl, nv = tu / tl;
      const hBot = hSoleBot(b.s);
      const hTop = hWeltLine(b.s);
      for (let r = 0; r < soleProf.length; r++) {
        const [tr, rad, hm] = soleProf[r];
        soleRings[r][i] = emitVert(solePart, b.u + nu * rad, lerp(hBot, hTop, tr), b.v + nv * rad, hm, 1);
      }
    }
    for (let r = 0; r < soleProf.length - 1; r++) {
      for (let i = 0; i < NTH; i++) {
        const j = (i + 1) % NTH;
        solePart.quad(soleRings[r][i], soleRings[r][j], soleRings[r + 1][j], soleRings[r + 1][i], flip);
      }
    }

    // Dense bottom contact patch grid (`23 x 7`) for gait.js & crisp underside closure
    const NS = 23, NU = 7;
    const botGrid = Array.from({ length: NS }, () => new Int32Array(NU));
    for (let r = 0; r < NS; r++) {
      const s = r / (NS - 1);
      const v = vHeel + s * L;
      const hBase = hSoleBot(s);
      const flare = weltOut * 0.35 * Math.sin(Math.acos(clamp(2 * s - 1, -1, 1)));
      const uMin = uMedF(s) - flare;
      const uMax = uLatF(s) + flare;
      for (let c = 0; c < NU; c++) {
        botGrid[r][c] = emitVert(solePart, lerp(uMin, uMax, c / (NU - 1)), hBase, v, 0.20, 1);
      }
    }
    for (let r = 0; r < NS - 1; r++) {
      for (let c = 0; c < NU - 1; c++) {
        solePart.quad(botGrid[r][c], botGrid[r][c + 1], botGrid[r + 1][c + 1], botGrid[r + 1][c], !flip);
      }
    }
    allParts.push(solePart.finish());

    // --- 2. Sculpted Upper (part = 0) + Inner Lining (part = 6) ---
    const upper = createPartBuilder();
    const lining = createPartBuilder();

    if (isBoot) {
      // Measure bare calf/ankle cross-sections from ankle up to `spec.collar` along the knee-ankle segment.
      const K = J[bCalf] || [A[0], A[1] + 0.38 * sc, A[2]];
      const kneeH = Math.max(ankleH + 0.16 * sc, K[1] - baseFloor);
      const collarFrac = clamp(2 - (spec.collar ?? 1.5), 0.15, 0.85);
      const hAnkleStart = ankleH * 1.06;
      const hTop = Math.max(hAnkleStart + 0.08 * sc, lerp(ankleH, kneeH, collarFrac));
      const NSL = 8;
      const hSlices = Array.from({ length: NSL }, (_, r) => lerp(hAnkleStart, hTop, r / (NSL - 1)));
      const stepH = (hTop - hAnkleStart) / (NSL - 1);
      const sliceHalfH = Math.max(0.020 * sc, 0.78 * stepH);

      // Gather bare calf/ankle vertices on this leg into local `(u, h, v)` space.
      const legPts = [];
      for (let i = 0; i < nBodyVerts; i++) {
        const x = P[i * 3];
        if (x * m < -0.005) continue;
        let wLeg = 0;
        const o = i * 4;
        for (let k = 0; k < 4; k++) {
          const b = SI[o + k];
          if (b === bCalf || b === bFoot || b === bToe) wLeg += SW[o + k];
        }
        if (wLeg < 0.35) continue;
        const y = P[i * 3 + 1];
        const h = y - baseFloor;
        if (h < hAnkleStart - sliceHalfH || h > hTop + sliceHalfH) continue;
        const z = P[i * 3 + 2];
        const dx = x - A[0], dz = z - A[2];
        const u = dx * lat[0] + dz * lat[2];
        const v = dx * fwd[0] + dz * fwd[2];
        legPts.push({ idx: i, u, h, v });
      }

      // Compute smooth sculpted shaft rings around each measured leg slice.
      const shaftU = Array.from({ length: NSL }, () => new Float32Array(NTH));
      const shaftV = Array.from({ length: NSL }, () => new Float32Array(NTH));
      const shaftUC = new Float32Array(NSL);
      const shaftVC = new Float32Array(NSL);
      const bareRadMax = Array.from({ length: NSL }, () => new Float32Array(NTH));

      for (let r = 0; r < NSL; r++) {
        const hr = hSlices[r];
        const qr = r / (NSL - 1);
        let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity, cnt = 0;
        for (const p of legPts) {
          if (Math.abs(p.h - hr) > sliceHalfH) continue;
          if (p.u < minU) minU = p.u;
          if (p.u > maxU) maxU = p.u;
          if (p.v < minV) minV = p.v;
          if (p.v > maxV) maxV = p.v;
          cnt++;
        }
        const uc = cnt >= 6 ? 0.5 * (minU + maxU) : uAnkle;
        const vc = cnt >= 6 ? 0.5 * (minV + maxV) : 0.5 * (vAnkleBack + vAnkleFront);
        shaftUC[r] = uc;
        shaftVC[r] = vc;

        const bins = new Float32Array(NTH);
        for (const p of legPts) {
          if (Math.abs(p.h - hr) > sliceHalfH) continue;
          const du = p.u - uc, dv = p.v - vc;
          const rad = Math.hypot(du, dv);
          if (rad < 1e-4) continue;
          let ang = Math.atan2(du, dv);
          if (ang < 0) ang += TAU;
          const bi = Math.floor((ang / TAU) * NTH) % NTH;
          for (let d = -1; d <= 1; d++) {
            const k = (bi + d + NTH) % NTH;
            if (rad > bins[k]) bins[k] = rad;
          }
        }
        // Fill empty bins cleanly from circular neighbors
        let meanR = 0, nz = 0;
        for (let i = 0; i < NTH; i++) if (bins[i] > 0) { meanR += bins[i]; nz++; }
        meanR = nz ? meanR / nz : (rxAnkle + 0.008 * sc * qr);
        for (let pass = 0; pass < NTH; pass++) {
          let miss = 0;
          const nxt = bins.slice();
          for (let i = 0; i < NTH; i++) {
            if (bins[i] > 0) continue;
            miss++;
            const l = bins[(i - 1 + NTH) % NTH], rr = bins[(i + 1) % NTH];
            if (l > 0 || rr > 0) nxt[i] = (l + rr) / ((l > 0 ? 1 : 0) + (rr > 0 ? 1 : 0));
          }
          bins.set(nxt);
          if (!miss) break;
        }
        for (let i = 0; i < NTH; i++) if (bins[i] <= 0) bins[i] = meanR;
        bareRadMax[r].set(bins);

        // Smooth cylindrical leather ease (fitted at ankle, slightly structured & open at calf top)
        const ease = lerp(isWellies ? 0.0095 : 0.0055, isWellies ? 0.0145 : 0.0092, qr) * sc;
        const rad = new Float32Array(NTH);
        for (let i = 0; i < NTH; i++) rad[i] = Math.max(bins[i], meanR * 0.88) + ease;
        for (let pass = 0; pass < 10; pass++) {
          const tmp = rad.slice();
          for (let i = 0; i < NTH; i++) rad[i] = 0.25 * tmp[(i - 1 + NTH) % NTH] + 0.5 * tmp[i] + 0.25 * tmp[(i + 1) % NTH];
        }
        const minClr = (isWellies ? 0.006 : 0.0038) * sc;
        for (let i = 0; i < NTH; i++) rad[i] = Math.max(rad[i], bins[i] + minClr);
        for (let pass = 0; pass < 3; pass++) {
          const tmp = rad.slice();
          for (let i = 0; i < NTH; i++) rad[i] = Math.max(rad[i], 0.25 * tmp[(i - 1 + NTH) % NTH] + 0.5 * tmp[i] + 0.25 * tmp[(i + 1) % NTH]);
        }
        for (let i = 0; i < NTH; i++) {
          const th = (i / NTH) * TAU;
          shaftU[r][i] = uc + Math.sin(th) * rad[i];
          shaftV[r][i] = vc + Math.cos(th) * rad[i];
        }
      }

      // Light vertical smoothing on shaft coordinates while preserving bare-leg containment
      for (let pass = 0; pass < 2; pass++) {
        for (let r = 1; r < NSL - 1; r++) {
          for (let i = 0; i < NTH; i++) {
            const nu = 0.22 * shaftU[r - 1][i] + 0.56 * shaftU[r][i] + 0.22 * shaftU[r + 1][i];
            const nv = 0.22 * shaftV[r - 1][i] + 0.56 * shaftV[r][i] + 0.22 * shaftV[r + 1][i];
            const curR = Math.hypot(nu - shaftUC[r], nv - shaftVC[r]);
            const needR = bareRadMax[r][i] + 0.0036 * sc;
            if (curR >= needR) {
              shaftU[r][i] = nu;
              shaftV[r][i] = nv;
            }
          }
        }
      }

      // Lower foot-to-ankle vamp & heel counter loft (`t` from 0 at welt to 1 at ankle ring `shaft[0]`)
      const footT = [0.0, 0.14, 0.28, 0.44, 0.62, 0.80, 1.0];
      const footRings = footT.map(() => new Int32Array(NTH));
      for (let r = 0; r < footT.length; r++) {
        const t = footT[r];
        const hm = r === 0 ? 0.52 : 0.0;
        for (let i = 0; i < NTH; i++) {
          const th = (i / NTH) * TAU;
          const absA = th <= Math.PI ? th : TAU - th;
          const b = baseUV(th);
          const bH = hWeltLine(b.s) - (r === 0 ? 0.0018 * sc : 0);
          const oU = shaftU[0][i], oV = shaftV[0][i], oH = hAnkleStart;

          const rearW = smoothstep(0.62 * Math.PI, Math.PI, absA);
          const heelBelly = rearW * Math.sin(Math.min(1, t * 1.28) * Math.PI) * (1 - smoothstep(0.42, 0.88, t)) * 0.0024 * sc;

          // Unified sculpted boot foot-to-ankle loft:
          // Forefoot & midfoot sides rise into a rounded foot dome and curve inward cleanly to the slim ankle waist
          // BEFORE climbing into the vertical shaft (zero conical side-tent fins), while the rear heel counter rises smoothly.
          const uvProg = lerp(Math.pow(smoothstep(0.05, 0.80, t), 0.90), Math.pow(t, 0.95), rearW);
          const u = lerp(b.u, oU, uvProg);
          const v = lerp(b.v, oV, uvProg) - heelBelly;
          const noseRound = 1 - Math.pow(1 - t, 3.0);
          const hFoot = lerp(bH, oH, 0.25 * noseRound + 0.75 * Math.pow(t, 2.15))
            + 0.0024 * sc * Math.sin(t * Math.PI) * (1 - t);
          const hHeel = lerp(bH, oH, Math.pow(t, 1.04));
          const h = lerp(hFoot, hHeel, rearW);
          footRings[r][i] = emitVert(upper, u, h, v, hm, 0);
        }
      }
      for (let r = 0; r < footT.length - 1; r++) {
        for (let i = 0; i < NTH; i++) {
          const j = (i + 1) % NTH;
          upper.quad(footRings[r][i], footRings[r][j], footRings[r + 1][j], footRings[r + 1][i], !flip);
        }
      }

      // Calf shaft rings (`r = 1..NSL - 1`, sharing `footRings[last]` as ring 0)
      const shaftRings = [footRings[footT.length - 1]];
      for (let r = 1; r < NSL; r++) {
        const ring = new Int32Array(NTH);
        const qr = r / (NSL - 1);
        const hm = r === NSL - 1 ? 0.34 : 0.0;
        for (let i = 0; i < NTH; i++) {
          const th = (i / NTH) * TAU;
          // Subtle classic riding-boot cuff contour (+3.5 mm slightly higher on front/outer crest)
          const cuffCurve = qr * qr * 0.0035 * sc * Math.cos(th);
          ring[i] = emitVert(upper, shaftU[r][i], hSlices[r] + cuffCurve, shaftV[r][i], hm, 0);
        }
        shaftRings.push(ring);
      }
      for (let r = 0; r < shaftRings.length - 1; r++) {
        for (let i = 0; i < NTH; i++) {
          const j = (i + 1) % NTH;
          upper.quad(shaftRings[r][i], shaftRings[r][j], shaftRings[r + 1][j], shaftRings[r + 1][i], !flip);
        }
      }

      // Rolled top cuff edge + dark inner boot lining lip (24 mm deep) so top opening has solid thickness
      const topR = NSL - 1;
      const cuffMid = new Int32Array(NTH);
      const cuffIn = new Int32Array(NTH);
      const linSteps = [
        [0.08, 0.0018 * sc, 0.65],
        [0.14, -0.0020 * sc, 0.78],
        [0.16, -0.0240 * sc, 0.94],
      ];
      const linRings = linSteps.map(() => new Int32Array(NTH));
      for (let i = 0; i < NTH; i++) {
        const th = (i / NTH) * TAU;
        const u0 = shaftU[topR][i], v0 = shaftV[topR][i];
        const h0 = hSlices[topR] + 0.0035 * sc * Math.cos(th);
        const du = shaftUC[topR] - u0, dv = shaftVC[topR] - v0;
        cuffMid[i] = emitVert(upper, u0 + du * 0.035, h0 + 0.0020 * sc, v0 + dv * 0.035, 0.16, 0);
        cuffIn[i] = emitVert(upper, u0 + du * 0.080, h0 + 0.0018 * sc, v0 + dv * 0.080, 0.28, 0);
        for (let k = 0; k < linSteps.length; k++) {
          const [inF, dh, hm] = linSteps[k];
          linRings[k][i] = emitVert(lining, u0 + du * inF, h0 + dh, v0 + dv * inF, hm, 6);
        }
      }
      for (let i = 0; i < NTH; i++) {
        const j = (i + 1) % NTH;
        upper.quad(shaftRings[topR][i], shaftRings[topR][j], cuffMid[j], cuffMid[i], !flip);
        upper.quad(cuffMid[i], cuffMid[j], cuffIn[j], cuffIn[i], !flip);
        for (let k = 0; k < linSteps.length - 1; k++) {
          lining.quad(linRings[k][i], linRings[k][j], linRings[k + 1][j], linRings[k + 1][i], !flip);
        }
      }

      // Hide all bare foot & enclosed lower-calf skin strictly below the boot cuff
      for (const p of localPts) covered.push(p.idx);
      for (const p of legPts) if (p.h < hTop - 0.014 * sc) covered.push(p.idx);
    } else {
      // Low-cut dress shoes & cozy slippers: smooth closed vamp + dipped ankle collar + inner lining.
      const hFrontPeak = isSlipper ? 0.62 * collarH : 0.80 * collarH;
      const hSideDip = isSlipper ? 0.42 * collarH : 0.56 * collarH;
      const hRearRim = isSlipper ? 0.54 * collarH : 0.74 * collarH;
      const vFrontSkin = Math.max(vAnkleFront, frontSkinVAt(hFrontPeak));
      const sFrontOpen = clamp((vFrontSkin + (isSlipper ? 0.014 : 0.007) * sc - vHeel) / L, 0.36, 0.54);
      const vRearOpen = Math.max(vHeel + 0.012 * sc, vAnkleBack - (isSlipper ? 0.0045 : 0.0028) * sc);
      const sRearOpen = clamp((vRearOpen - vHeel) / L, 0.04, 0.16);
      const rxOpen = rxAnkle + (isSlipper ? 0.0065 : 0.0030) * sc;
      const vOpenCtr = vHeel + 0.5 * (sFrontOpen + sRearOpen) * L;
      const rvOpen = Math.max(0.025 * sc, 0.5 * (sFrontOpen - sRearOpen) * L);

      const openAt = (theta) => {
        const c = Math.cos(theta);
        const sn = Math.sin(theta);
        const q = 0.5 * (1 - c); // 0 at front instep -> 1 at rear heel
        const u = uAnkle + sn * rxOpen * (1 - 0.10 * smoothstep(0.5, 1.0, q));
        const v = vOpenCtr + c * rvOpen;
        const s = (v - vHeel) / L;
        const dip = Math.sin(Math.pow(q, 0.85) * Math.PI);
        const base = lerp(hFrontPeak, hRearRim, q);
        const h = base - Math.max(0, base - hSideDip) * Math.pow(dip, 1.25);
        return { u, v, s, h };
      };

      const tRows = [0.0, 0.14, 0.30, 0.46, 0.64, 0.82, 1.0];
      const rings = tRows.map(() => new Int32Array(NTH));
      for (let r = 0; r < tRows.length; r++) {
        const t = tRows[r];
        const hm = r === 0 ? 0.52 : r === tRows.length - 1 ? 0.28 : 0.0;
        for (let i = 0; i < NTH; i++) {
          const th = (i / NTH) * TAU;
          const absA = th <= Math.PI ? th : TAU - th;
          const b = baseUV(th);
          const o = openAt(th);
          const bH = hWeltLine(b.s) - (r === 0 ? 0.0018 * sc : 0);
          const frontW = 1 - smoothstep(0.06 * Math.PI, 0.44 * Math.PI, absA);
          const rearW = smoothstep(0.64 * Math.PI, Math.PI, absA);

          const uS = lerp(b.u, o.u, Math.pow(t, lerp(1.18, 0.90, rearW)));
          const vS = lerp(b.v, o.v, Math.pow(t, 1.06))
            - rearW * Math.sin(Math.min(1, t * 1.28) * Math.PI) * (1 - smoothstep(0.42, 0.90, t)) * 0.0022 * sc;
          const hS = lerp(bH, o.h, Math.pow(Math.sin(t * Math.PI * 0.5), 0.90));

          const uF = lerp(b.u, o.u, Math.pow(t, 1.32));
          const vF = lerp(b.v, o.v, Math.pow(t, 1.48));
          const noseRound = 1 - Math.pow(1 - t, isSlipper ? 2.8 : 2.4);
          const plushLoft = (isSlipper ? 0.0068 : 0.0026) * sc * Math.sin(t * Math.PI);
          const hF = lerp(bH, o.h, (isSlipper ? 0.42 : 0.26) * noseRound + (isSlipper ? 0.58 : 0.74) * Math.pow(t, 1.15)) + plushLoft;

          rings[r][i] = emitVert(upper, lerp(uS, uF, frontW), lerp(hS, hF, frontW), lerp(vS, vF, frontW), hm, 0);
        }
      }
      for (let r = 0; r < tRows.length - 1; r++) {
        for (let i = 0; i < NTH; i++) {
          const j = (i + 1) % NTH;
          upper.quad(rings[r][i], rings[r][j], rings[r + 1][j], rings[r + 1][i], !flip);
        }
      }

      // Soft rolled collar rim + dark inner sockliner
      const rimRoll = isSlipper ? 0.0032 * sc : 0.0018 * sc;
      const colMid = new Int32Array(NTH);
      const colCrest = new Int32Array(NTH);
      const linSteps = [
        [0.10, rimRoll * 0.85, 0.65],
        [0.22, -0.0015 * sc, 0.78],
        [0.32, -0.0180 * sc, 0.94],
      ];
      const linRings = linSteps.map(() => new Int32Array(NTH));
      for (let i = 0; i < NTH; i++) {
        const th = (i / NTH) * TAU;
        const o = openAt(th);
        const du = uAnkle - o.u, dv = vOpenCtr - o.v;
        colMid[i] = emitVert(upper, o.u + du * 0.045, o.h + rimRoll, o.v + dv * 0.045, 0.14, 0);
        colCrest[i] = emitVert(upper, o.u + du * 0.100, o.h + rimRoll * 0.85, o.v + dv * 0.100, 0.24, 0);
        for (let k = 0; k < linSteps.length; k++) {
          const [inF, dh, hm] = linSteps[k];
          const h = Math.max(hWeltLine(o.s) + 0.003 * sc, o.h + dh);
          linRings[k][i] = emitVert(lining, o.u + du * inF, h, o.v + dv * inF, hm, 6);
        }
      }
      for (let i = 0; i < NTH; i++) {
        const j = (i + 1) % NTH;
        upper.quad(rings[tRows.length - 1][i], rings[tRows.length - 1][j], colMid[j], colMid[i], !flip);
        upper.quad(colMid[i], colMid[j], colCrest[j], colCrest[i], !flip);
        for (let k = 0; k < linSteps.length - 1; k++) {
          lining.quad(linRings[k][i], linRings[k][j], linRings[k + 1][j], linRings[k + 1][i], !flip);
        }
      }

      // Hide interior bare-foot skin strictly inside the closed vamp & below the collar dip
      for (const p of localPts) {
        if (p.wF + p.wT < 0.22) continue;
        const s = (p.v - vHeel) / L;
        const foreBlend = smoothstep(sFrontOpen - 0.02, sFrontOpen + 0.05, s);
        const sideCut = hSideDip - 0.005 * sc;
        const hCut = lerp(sideCut, collarH * 1.15, foreBlend);
        if (p.h < hCut) covered.push(p.idx);
      }
    }

    allParts.push(upper.finish(), lining.finish());
  }

  const merged = mergeShoeParts(allParts);
  if (!merged) return null;
  merged.sole = sole;
  merged.covered = covered;
  return merged;
}
