// Procedural 3D layered clumped hair geometry, hairline baby hairs, flyaways, and anisotropic
// dual-lobe Kajiya-Kay / Marschner strand shading with soft self-shadowing for human-body actors.

import * as THREE from 'three';
import { BONE } from './vendor/bases.js';
import {
  clamp, computeNormals, noise3, rng, smoothstep, weld, writeSkin,
} from './vendor/geometry.js';
import { HAIR_STYLES } from './vendor/hair.js';
import { calmHair, hairlineField } from './vendor/hairline.js';
import { skinned } from './vendor/meshUtils.js';

const len3 = (a) => Math.hypot(a[0], a[1], a[2]) || 1e-9;
const unit = (a) => { const l = len3(a); return [a[0] / l, a[1] / l, a[2] / l]; };
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const add = (a, b, s = 1) => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s];
const flat = (a, n) => add(a, n, -dot(a, n));
const mix = (a, b, t) => a + (b - a) * t;

let _clumpTex = null;

/**
 * 1024x512 RGBA procedural hair clump atlas with 4 columns:
 *   col 0 (0.00..0.25): dense base clump (~42 tapered strands, staggered tips 0.72..0.99)
 *   col 1 (0.25..0.50): parted mid/outer clump (~24 strands, natural gaps & breakup tips 0.58..0.98)
 *   col 2 (0.50..0.75): wispy breakup / hairline baby-hair lock (~11 fine strands, soft root & tip)
 *   col 3 (0.75..1.00): 2-3 ultra-fine loose flyaway filaments
 * Every strand terminates before v = 1.0 so no card ever ends in a flat slab edge.
 */
export function hairClumpTexture() {
  if (_clumpTex) return _clumpTex;
  const W = 1024, H = 512, CW = 256, r = rng(19487);
  const alpha = new Float32Array(W * H);
  const shade = new Float32Array(W * H).fill(0.58);

  // Col 0: dense multi-layered fibrous inner-volume lock (~90% mid-shaft opacity, zero bald holes,
  //        staggered tapered tips 0.68..0.99, strictly 0 at v=1.0 so ends never form a slab).
  // Col 1: defined clumped mid/outer lock (~68% coverage, deep fiber grooves & breakup tips).
  // Col 2: wispy breakup & hairline baby-hair lock (~36% coverage, soft root & staggered tips).
  // Col 3: 3 ultra-fine loose flyaway filaments.
  const cols = [
    { n: 96, lo: 0.68, hi: 0.992, w: 2.85, pull: 0.42, rootFade: 0.030 },
    { n: 48, lo: 0.56, hi: 0.985, w: 2.15, pull: 0.48, rootFade: 0.045 },
    { n: 16, lo: 0.46, hi: 0.960, w: 1.45, pull: 0.30, rootFade: 0.085 },
    { n: 3, lo: 0.66, hi: 0.980, w: 1.15, pull: 0.14, rootFade: 0.080 },
  ];

  cols.forEach((cfg, col) => {
    const subClusters = [0.20, 0.40, 0.60, 0.80].map((u) => CW * (u + (r() - 0.5) * 0.06));
    for (let s = 0; s < cfg.n; s++) {
      const u0 = cfg.n <= 4
        ? 0.28 + 0.44 * (s / Math.max(1, cfg.n - 1)) + (r() - 0.5) * 0.10
        : (s + 0.5 + (r() - 0.5) * 1.25) / cfg.n;
      const x0 = 8 + clamp(u0, 0.015, 0.985) * (CW - 16);
      const start = (col === 0 ? 0.018 : 0.035) * r();
      const end = cfg.lo + (cfg.hi - cfg.lo) * (r() ** 0.70);
      const wid = cfg.w * (0.68 + 0.64 * r());
      const tone = 0.44 + 0.54 * r();
      const targetX = subClusters[s % subClusters.length];
      const tipX = mix(x0, targetX, cfg.pull * (0.55 + 0.45 * r())) + (r() - 0.5) * 22;
      const splayEnd = (r() - 0.5) * 16;
      const ph = r() * Math.PI * 2;
      const wob = (1.0 + r() * 2.8) * (col >= 2 ? 1.35 : 1);

      const yStart = Math.max(0, Math.floor(start * H));
      const yEnd = Math.min(H - 2, Math.ceil(end * H));
      for (let y = yStart; y <= yEnd; y++) {
        const t = y / (H - 1);
        const u = clamp((t - start) / Math.max(0.08, end - start), 0, 1);
        const xc = mix(x0, tipX, u ** 1.35) + splayEnd * Math.max(0, u - 0.68) ** 1.7 + wob * Math.sin(t * 8.5 + ph) * u;
        const rootEnv = smoothstep(0, cfg.rootFade, t - start + 0.014);
        const tipEnv = 1 - smoothstep(0.48, 1.0, u) * 0.88;
        const hw = Math.max(0.38, wid * tipEnv * (0.78 + 0.22 * rootEnv));
        const op = rootEnv * (1 - smoothstep(0.75, 1.0, u));
        if (op <= 0.01) continue;

        const xLo = Math.max(2, Math.floor(xc - hw - 1));
        const xHi = Math.min(CW - 3, Math.ceil(xc + hw + 1));
        for (let x = xLo; x <= xHi; x++) {
          const dist = Math.abs(x - xc);
          const cov = clamp(hw + 0.58 - dist, 0, 1) * op;
          if (cov <= 0.015) continue;
          const o = y * W + col * CW + x;
          const cyl = tone * (1.16 - 0.38 * (dist / (hw + 0.58)) ** 2);
          // Accumulate soft multi-fiber density while preserving crisp individual outer fiber ridges
          const prevA = alpha[o];
          alpha[o] = 1 - (1 - prevA) * (1 - cov);
          if (cov >= prevA * 0.82) {
            shade[o] = mix(shade[o], cyl, clamp(cov * 0.88, 0.25, 0.92));
          }
        }
      }
    }
  });

  // Build coverage-preserving mipmap chain so alphaTest cards don't thin out or alias at distance
  const levels = [];
  let a = alpha, s = shade, w = W, h = H;
  const CUT = 0.34;
  const covered = (A, cut) => { let c = 0; for (let i = 0; i < A.length; i++) if (A[i] > cut) c++; return c / A.length; };
  const target = covered(alpha, CUT);

  for (;;) {
    let gain = 1;
    if (w < W) {
      let lo = 0.5, hi = 6.0;
      for (let it = 0; it < 12; it++) {
        gain = 0.5 * (lo + hi);
        if (covered(a, CUT / gain) < target) lo = gain; else hi = gain;
      }
    }
    const data = new Uint8Array(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      const g = Math.round(clamp(s[i], 0, 1) * 255);
      data[i * 4] = g;
      data[i * 4 + 1] = g;
      data[i * 4 + 2] = g;
      data[i * 4 + 3] = Math.round(clamp(a[i] * gain, 0, 1) * 255);
    }
    levels.push({ data, width: w, height: h });
    if (w === 1 && h === 1) break;
    const nw = Math.max(1, w >> 1), nh = Math.max(1, h >> 1);
    const na = new Float32Array(nw * nh), ns = new Float32Array(nw * nh);
    for (let y = 0; y < nh; y++) {
      for (let x = 0; x < nw; x++) {
        let sa = 0, ss = 0, sw = 0;
        for (const [dx, dy] of [[0, 0], [1, 0], [0, 1], [1, 1]]) {
          const o = Math.min(h - 1, y * 2 + dy) * w + Math.min(w - 1, x * 2 + dx);
          const wt = a[o] + 0.02;
          sa += a[o];
          ss += s[o] * wt;
          sw += wt;
        }
        na[y * nw + x] = sa * 0.25;
        ns[y * nw + x] = ss / sw;
      }
    }
    a = na; s = ns; w = nw; h = nh;
  }

  const tex = new THREE.DataTexture(levels[0].data, W, H, THREE.RGBAFormat);
  tex.mipmaps = levels;
  tex.generateMipmaps = false;
  tex.userData.shared = true;
  tex.wrapS = tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.anisotropy = 8;
  tex.needsUpdate = true;
  return (_clumpTex = tex);
}

function weldedHead(host) {
  if (host._realisticWeldedHead) return host._realisticWeldedHead;
  const h = host.head;
  const w = weld(h.positions, h.indices, 1e5);
  const n = w.positions.length / 3;
  const interior = new Uint8Array(n);
  for (let i = 0; i < h.positions.length / 3; i++) {
    const t = w.map[i];
    if (h.rigid && h.rigid.id[i] >= 0) interior[t] = 1;
  }
  const normals = computeNormals(w.positions, w.indices);
  return (host._realisticWeldedHead = { positions: w.positions, normals, indices: w.indices, interior });
}

/**
 * Natural oval hairline signed distance field (in cm, > 0 inside hair) that frames the forehead
 * proportionally (~5.8 cm above eye level at trichion, rounded feminine temples, soft sideburns).
 */
export function realisticHairlineField(styleScalp, x, y, z, L, k, female = true) {
  if (!styleScalp || styleScalp.bald) return -9;
  if (styleScalp.crownBald || (styleScalp.hairline && styleScalp.hairline > 0.075)) {
    return hairlineField(styleScalp, x, y, z, L, k);
  }
  const xMid = L.nose[0] * 0.45;
  const dx = x - xMid;
  const adx = Math.abs(dx);
  const earZ = (L.earL[2] + L.earR[2]) * 0.5;
  const phi = (Math.atan2(adx, z - earZ - 0.012 * k) * 180) / Math.PI; // 0 front .. 90 ear .. 180 nape
  const hFront = female ? 0.0565 : 0.0625;
  let lineH;
  if (phi < 44) {
    // Gentle rounded oval frontal-temporal hairline with subtle natural temple curve
    const u = phi / 44;
    const templeLift = (female ? 0.0028 : 0.0075) * Math.sin(Math.PI * u) ** 1.4;
    const centerDip = female ? -0.0012 * Math.exp(-((phi / 10) ** 2)) : 0;
    lineH = hFront + centerDip + templeLift - (female ? 0.0125 : 0.0065) * (u ** 2.1);
  } else if (phi < 74) {
    // Temple rounding smoothly down into pre-auricular sideburn
    const u = (phi - 44) / 30;
    const yStart = hFront - (female ? 0.0125 : 0.0065);
    const ySideburn = female ? -0.010 : -0.026;
    lineH = mix(yStart, ySideburn, smoothstep(0, 1, u));
  } else if (phi < 104) {
    // Around the top of the ear attachment
    const u = (phi - 74) / 30;
    const ySideburn = female ? -0.010 : -0.026;
    const arch = 0.024 * Math.sin(Math.PI * clamp(u, 0, 1)) ** 0.85;
    lineH = mix(ySideburn, -0.016, u) + arch;
  } else {
    // Behind ear descending to nape
    const u = clamp((phi - 104) / 76, 0, 1);
    lineH = mix(-0.016, -0.088, smoothstep(0, 1, u));
  }
  const microBreak = 0.0022 * (noise3(x * 85, y * 85, z * 85) - 0.5);
  return (((y - L.eyeY) / k) - (lineH + microBreak)) * 100;
}

export function partLineAt(L, k, seed, z, stylePart) {
  const xMid = L.nose[0] * 0.4;
  const partSign = (seed || 1) % 3 === 0 ? -1 : 1;
  const basePart = (stylePart !== undefined ? Math.max(0.012, Math.abs(stylePart)) : 0.014) * partSign;
  const u = clamp((z - (L.center[2] - 0.03 * k)) / (0.12 * k), 0, 1);
  return xMid + k * mix(0.004 * partSign, basePart, u);
}

/** High-resolution spherical skull surface radius field + frontal face collision keepout. */
function buildSkullField(host, includeEars) {
  const L = host.landmarks, k = L.H / 0.235;
  const H = weldedHead(host), Q = H.positions;
  const xMid = L.nose[0] * 0.4;
  const c = [xMid, L.eyeY + 0.020 * k, L.center[2] - 0.005 * k];
  const pts = [];
  const stride = Math.max(1, Math.round(Q.length / 3 / 2400));
  for (let i = 0; i < Q.length / 3; i += stride) {
    if (H.interior[i]) continue;
    const px = Q[i * 3], py = Q[i * 3 + 1], pz = Q[i * 3 + 2];
    if (py < L.rimY + 0.008) continue;
    const isEar = Math.abs(px - xMid) > Math.abs(L.earL[0]) - 0.016 * k
      && Math.abs(pz - L.earL[2]) < 0.032 * k
      && Math.abs(py - L.eyeY + 0.014 * k) < 0.042 * k;
    if (isEar && !includeEars) continue;
    const d = [px - c[0], py - c[1], pz - c[2]], r = len3(d);
    pts.push(d[0] / r, d[1] / r, d[2] / r, r);
  }
  const W = 96, V = 52, R = new Float32Array((W + 1) * (V + 1));
  for (let j = 0; j <= V; j++) {
    const ph = (j / V) * Math.PI, cy = Math.cos(ph), sp = Math.sin(ph);
    for (let i = 0; i <= W; i++) {
      const th = (i / W) * 2 * Math.PI, sx = sp * Math.sin(th), sz = sp * Math.cos(th);
      let s = 0, w = 1e-12;
      for (let near = 0.965; w <= 1e-6 && near > -1.5; near -= 0.45) {
        for (let o = 0; o < pts.length; o += 4) {
          const d = sx * pts[o] + cy * pts[o + 1] + sz * pts[o + 2];
          if (d < near) continue;
          const g = Math.exp((d - 1) / 0.0028);
          s += g * pts[o + 3];
          w += g;
        }
      }
      R[j * (W + 1) + i] = s / w;
    }
  }
  const radius = (u) => {
    let a = Math.atan2(u[0], u[2]);
    if (a < 0) a += 2 * Math.PI;
    const x = (a / (2 * Math.PI)) * W;
    const y = (Math.acos(clamp(u[1], -1, 1)) / Math.PI) * V;
    const i = Math.min(W - 1, x | 0), j = Math.min(V - 1, y | 0);
    const fx = x - i, fy = y - j, o = j * (W + 1) + i;
    return (R[o] * (1 - fx) + R[o + 1] * fx) * (1 - fy) + (R[o + W + 1] * (1 - fx) + R[o + W + 2] * fx) * fy;
  };
  return { c, k, xMid, radius };
}

function buildBodyWall(character) {
  const host = character.host, L = host.landmarks;
  const S = 0.011, X0 = -0.36, W = 66, Y0 = L.eyeY - 0.85, H = 84;
  const back = new Float32Array(W * H).fill(9), front = new Float32Array(W * H).fill(-9);
  const sideMax = new Float32Array(H).fill(0);
  const B = host.body;
  const armSet = new Set(['UpperArm', 'Forearm', 'Hand', 'Finger'].flatMap((n) =>
    Object.keys(BONE).filter((b) => b.includes(n)).map((b) => BONE[b])));
  const P = B.positions;
  for (let i = 0; i < P.length / 3; i++) {
    const x = P[i * 3], y = P[i * 3 + 1], z = P[i * 3 + 2];
    if (y > L.chinY + 0.025) continue;
    let armW = 0;
    for (let q = 0; q < 4; q++) if (armSet.has(B.skinIndex[i * 4 + q])) armW += B.skinWeight[i * 4 + q];
    if (armW >= 0.3) continue;
    const a = Math.round((x - X0) / S), b = Math.round((y - Y0) / S);
    if (b >= 0 && b < H) sideMax[b] = Math.max(sideMax[b], Math.abs(x));
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        if (a + dx < 0 || a + dx >= W || b + dy < 0 || b + dy >= H) continue;
        const o = (b + dy) * W + a + dx;
        back[o] = Math.min(back[o], z);
        front[o] = Math.max(front[o], z);
      }
    }
  }
  for (let j = 1; j < H; j++) {
    for (let i = 0; i < W; i++) {
      const o = j * W + i;
      back[o] = Math.min(back[o], back[o - W] + S * 0.44);
      front[o] = Math.max(front[o], front[o - W] - S * 0.48);
    }
  }
  // Smooth neck-to-upper-back wall contour so nape hair drapes along a gentle curve without stepping
  for (let pass = 0; pass < 3; pass++) {
    const prevB = Float32Array.from(back);
    for (let j = 1; j < H - 1; j++) {
      for (let i = 1; i < W - 1; i++) {
        const o = j * W + i;
        if (prevB[o] > 4) continue;
        const nbs = [prevB[o - W], prevB[o], prevB[o + W], prevB[o - 1], prevB[o + 1]].filter((v) => v < 4);
        if (nbs.length >= 3) back[o] = Math.min(prevB[o], nbs.reduce((a, b) => a + b, 0) / nbs.length);
      }
    }
  }
  const tap = (arr, x, y) => {
    const u = clamp((x - X0) / S, 0, W - 1.001), v = clamp((y - Y0) / S, 0, H - 1.001);
    const i = u | 0, j = v | 0, fx = u - i, fy = v - j, o = j * W + i;
    return (arr[o] * (1 - fx) + arr[o + 1] * fx) * (1 - fy) + (arr[o + W] * (1 - fx) + arr[o + W + 1] * fx) * fy;
  };
  const halfWidth = (y) => {
    const v = clamp((y - Y0) / S, 0, H - 1.001), j = v | 0, fy = v - j;
    return sideMax[j] * (1 - fy) + sideMax[j + 1] * fy;
  };
  return { back: (x, y) => tap(back, x, y), front: (x, y) => tap(front, x, y), halfWidth };
}

function sampleScalpRoots(host, count, densityFn, r, edgeAccept = 0.25) {
  const H = weldedHead(host), Q = H.positions, I = H.indices;
  const nTri = I.length / 3, cum = new Float64Array(nTri);
  let tot = 0;
  for (let t = 0; t < nTri; t++) {
    const a = I[t * 3], b = I[t * 3 + 1], c = I[t * 3 + 2];
    if (!H.interior[a] && !H.interior[b] && !H.interior[c]) {
      const mx = (Q[a * 3] + Q[b * 3] + Q[c * 3]) / 3;
      const my = (Q[a * 3 + 1] + Q[b * 3 + 1] + Q[c * 3 + 1]) / 3;
      const mz = (Q[a * 3 + 2] + Q[b * 3 + 2] + Q[c * 3 + 2]) / 3;
      const w = densityFn([mx, my, mz]);
      if (w > -0.35) {
        const e = [Q[b * 3] - Q[a * 3], Q[b * 3 + 1] - Q[a * 3 + 1], Q[b * 3 + 2] - Q[a * 3 + 2]];
        const f = [Q[c * 3] - Q[a * 3], Q[c * 3 + 1] - Q[a * 3 + 1], Q[c * 3 + 2] - Q[a * 3 + 2]];
        tot += len3(cross(e, f)) * Math.max(0.15, Math.min(2.2, w + 0.5));
      }
    }
    cum[t] = tot;
  }
  const out = [];
  if (!tot) return out;
  for (let tries = 0; out.length < count && tries < count * 8; tries++) {
    const target = r() * tot;
    let lo = 0, hi = nTri - 1;
    while (lo < hi) {
      const m = (lo + hi) >> 1;
      if (cum[m] < target) lo = m + 1; else hi = m;
    }
    let u = r(), v = r();
    if (u + v > 1) { u = 1 - u; v = 1 - v; }
    const a = I[lo * 3], b = I[lo * 3 + 1], c = I[lo * 3 + 2];
    const interp = (A) => [
      A[a * 3] * (1 - u - v) + A[b * 3] * u + A[c * 3] * v,
      A[a * 3 + 1] * (1 - u - v) + A[b * 3 + 1] * u + A[c * 3 + 1] * v,
      A[a * 3 + 2] * (1 - u - v) + A[b * 3 + 2] * u + A[c * 3 + 2] * v,
    ];
    const p = interp(Q), w = densityFn(p);
    if (w > 0 && r() < edgeAccept + (1 - edgeAccept) * Math.min(1, w)) {
      out.push([p, unit(interp(H.normals)), w]);
    }
  }
  return out;
}

/**
 * Trace a 3D hair curve from `root` with natural part-line root arch, face-clearing temple sweep,
 * shoulder drape, and organic wave. Never deletes front-crown strands; routes them cleanly around face.
 */
function traceStrand(ctx, root, nrm, opt) {
  const { S, L, wall, partAtZ, flowKind, earTuck } = ctx;
  const { c, k, xMid } = S;
  const rows = opt.rows ?? 18, SUB = 3, steps = rows * SUB;
  const length = opt.length;
  const ds = length / steps;
  const layer = opt.layer ?? 0.5;
  const front = !!opt.front;
  const earZ = (L.earL[2] + L.earR[2]) * 0.5;

  const p0x = root[0], p0z = root[2];
  const partX0 = partAtZ(p0z);
  const side = p0x >= partX0 ? 1 : -1;
  const distFromPart = Math.abs(p0x - partX0);
  const isTuckedSide = (earTuck === 'left' && side > 0) || (earTuck === 'right' && side < 0) || earTuck === 'both';
  const hasStyledSweep = !!earTuck;
  const earRef = side > 0 ? L.earL : L.earR;
  // Strands right next to the part rise upward out of the follicle first, then arch gracefully across
  // so only a crisp ~2 mm scalp part line peeks through (never a wide bare trench!)
  const partArch = Math.exp(-((distFromPart / ((hasStyledSweep ? 0.020 : 0.018) * k)) ** 2));

  const p = [root[0] + nrm[0] * 0.0003 * k, root[1] + nrm[1] * 0.0003 * k, root[2] + nrm[2] * 0.0003 * k];
  const pts = [p.slice()];

  // Initial follicle emergence: upward/outward root lift arching smoothly away from the part
  let d = unit([
    nrm[0] * ((hasStyledSweep ? 0.60 : 0.62) + 0.28 * opt.lift) + side * ((hasStyledSweep ? 0.22 : 0.20) + (hasStyledSweep ? 0.28 : 0.24) * partArch),
    nrm[1] * ((hasStyledSweep ? 0.72 : 0.68) + (hasStyledSweep ? 0.44 : 0.42) * opt.lift) + (hasStyledSweep ? 0.58 : 0.44) * partArch,
    nrm[2] * (hasStyledSweep ? 0.36 : 0.42) - (isTuckedSide ? 0.38 : 0.24),
  ]);

  for (let s = 1; s <= steps; s++) {
    const t = s / steps;
    const rel = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
    const r = len3(rel), u = [rel[0] / r, rel[1] / r, rel[2] / r];
    const q = [rel[0] / k, rel[1] / k, rel[2] / k];
    const partHere = (partAtZ(p[2]) - c[0]) / k;
    const sHere = q[0] >= partHere ? 1 : -1;

    // Flow vector over skull: sweeps away from curved part line, back over temples/ears, then down
    let flow;
    if (flowKind === 'short') {
      const crown = [0.005, 0.075, -0.048];
      const away = unit([q[0] - crown[0], q[1] - crown[1], q[2] - crown[2]]);
      flow = [away[0] + sHere * 0.25, away[1] - 0.55 * (1 - smoothstep(0.02, 0.075, q[1])), away[2] - 0.25];
    } else {
      const topW = smoothstep(0.025, 0.082, q[1]);
      const frontW = smoothstep(-0.015, 0.075, q[2]);
      // Smooth face-avoidance sweep over forehead & cheekbones
      const onForehead = smoothstep(0.00, 0.045, q[2]) * (1 - smoothstep(0.058, (hasStyledSweep ? 0.078 : 0.076), Math.abs(q[0])));
      const earZone = isTuckedSide
        ? smoothstep(-0.055, 0.045, q[2]) * (1 - smoothstep(0.055, 0.095, q[1]))
        : (hasStyledSweep ? 0.55 * smoothstep(-0.025, 0.050, q[2]) * (1 - smoothstep(0.048, 0.088, q[1])) : 0);
      flow = hasStyledSweep
        ? [
          sHere * (0.68 * topW + 1.45 * onForehead + 0.20 * (1 - topW) + 0.26 * earZone),
          -0.42 - 0.90 * (1 - topW) + 0.34 * onForehead * (1 - smoothstep(0.04, 0.085, q[1])) + (isTuckedSide ? 0.48 * earZone : 0),
          -0.24 - 0.75 * frontW - 1.25 * onForehead - (isTuckedSide ? 2.10 : 1.15) * earZone,
        ]
        : [
          sHere * (0.64 * topW + 1.35 * onForehead + 0.16 * (1 - topW)),
          -0.44 - 0.90 * (1 - topW) + 0.30 * onForehead * (1 - smoothstep(0.04, 0.085, q[1])),
          -0.24 - 0.72 * frontW - 1.20 * onForehead,
        ];
    }

    flow = unit(flat(flow, u));
    flow = unit([flow[0] + opt.jitter[0], flow[1] + opt.jitter[1], flow[2] + opt.jitter[2]]);

    // Gravity takes over smoothly once past temple/ear height or away from skull
    const free = flowKind === 'short'
      ? 0.15 * t
      : clamp(
        smoothstep(hasStyledSweep ? 0.020 : 0.025, hasStyledSweep ? -0.048 : -0.045, q[1])
          * (q[2] > (hasStyledSweep ? 0.012 : 0.015) ? smoothstep(0.048, 0.068, Math.abs(q[0])) : 1),
        0,
        1,
      );

    // Subtle outward blowout fan over the shoulders so sunlit lengths frame both sides gracefully
    const blowoutOut = hasStyledSweep ? side * (0.065 + 0.04 * layer) * smoothstep(0.36, 0.88, t) : 0;
    const turnRate = 1 - (1 - 0.56) ** (ds / (0.006 * k));
    const targetDir = unit([
      flow[0] * (1 - free) + (opt.splay * (hasStyledSweep ? 0.055 : 0.07) + blowoutOut) * free,
      flow[1] * (1 - free) - 1.0 * free,
      flow[2] * (1 - free) + (front ? (hasStyledSweep ? 0.05 : 0.07) : (hasStyledSweep ? -0.10 : -0.03)) * free,
    ]);
    d = unit([
      mix(d[0], targetDir[0], turnRate),
      mix(d[1], targetDir[1], turnRate),
      mix(d[2], targetDir[2], turnRate),
    ]);

    p[0] += d[0] * ds;
    p[1] += d[1] * ds;
    p[2] += d[2] * ds;

    // 1. Skull & volume offset constraint
    const e = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
    const er = len3(e), v = [e[0] / er, e[1] / er, e[2] / er];
    const up = smoothstep(-0.01, 0.075, e[1] / k);
    const vol = mix(ctx.vol[0], ctx.vol[1], up) * k * (1 + (hasStyledSweep ? 0.45 : 0.34) * partArch * Math.sin(Math.PI * Math.min(1, t * 2.1)));
    const rise = smoothstep(0, Math.min(0.30, (0.013 * k) / Math.max(0.02, length) + 0.06), t);
    const flyLift = (opt.flyOffset ?? 0) * k * Math.sin(Math.PI * Math.min(1, t * 1.15)) ** 0.7;
    const want = S.radius(v) + 0.0009 * k + vol * layer * rise + flyLift;
    const cling = (1 - free) * 0.56;
    if (p[1] > L.chinY - 0.025 * k) {
      const R = er < want ? want : er + (want - er) * cling;
      p[0] = c[0] + v[0] * R;
      p[1] = c[1] + v[1] * R;
      p[2] = c[2] + v[2] * R;
    }

    // 2. Explicit smooth facial keep-out ellipsoid so locks frame cheekbones and never cross eyes/nose/mouth
    if (p[1] < L.eyeY + 0.048 * k && p[1] > L.chinY - 0.025 * k && p[2] > earZ + 0.014 * k) {
      const faceW = (hasStyledSweep ? 0.068 : 0.065) * k;
      const fx = (p[0] - xMid) / faceW;
      const fy = (p[1] - (L.eyeY - 0.022 * k)) / (0.082 * k);
      const fz = (p[2] - (earZ + 0.018 * k)) / (0.118 * k);
      const r2 = fx * fx + fy * fy;
      if (fz > 0 && r2 < 1.0) {
        const pushX = Math.sqrt(1.02) * faceW;
        const blend = smoothstep(0, 0.35, fz) * (1 - r2);
        p[0] = mix(p[0], xMid + side * pushX, Math.min(1, blend * 1.8));
      }
    }

    // 2b. Smooth behind-ear tuck keep-out on tucked side (clears entire upper helix & earlobe cleanly)
    if (isTuckedSide && !opt.isBaby && p[1] < earRef[1] + 0.056 * k && p[1] > L.chinY - 0.035 * k) {
      const zClear = earRef[2] - (0.020 + 0.006 * layer) * k;
      if (p[2] > zClear) {
        const earLat = smoothstep(0.036 * k, 0.062 * k, Math.abs(p[0] - xMid));
        const earVert = smoothstep(earRef[1] + 0.056 * k, earRef[1] + 0.022 * k, p[1]);
        const tRamp = smoothstep(0.03, 0.18, t);
        const tuckW = earLat * earVert * tRamp;
        if (tuckW > 0.01) {
          p[2] = mix(p[2], zClear, Math.min(1, tuckW * 0.94));
          // Lift strands sweeping over the top of the ear slightly so they arch smoothly over the superior helix
          const overEar = smoothstep(earRef[1] - 0.005 * k, earRef[1] + 0.030 * k, p[1]) * smoothstep(zClear, earRef[2] + 0.012 * k, p[2]);
          p[1] += 0.004 * k * overEar * tuckW;
          const e2 = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
          const er2 = len3(e2), v2 = [e2[0] / er2, e2[1] / er2, e2[2] / er2];
          const minR = S.radius(v2) + (0.0025 + 0.009 * layer) * k;
          if (er2 < minR) {
            p[0] = c[0] + v2[0] * minR;
            p[1] = c[1] + v2[1] * minR;
            p[2] = c[2] + v2[2] * minR;
          }
        }
      }
    }

    // 3. Continuous 3D neck, clavicle, and shoulder / back drape (ONLY displaces strands that actually
    //    intersect the body cross-section, pushing along the nearest exit direction — zero 60° neck snap!)
    if (wall && p[1] < L.chinY + 0.028 * k) {
      const wBlend = smoothstep(L.chinY + 0.028 * k, L.chinY - 0.028 * k, p[1]);
      const pad = ((hasStyledSweep ? 0.007 : 0.006) + 0.012 * layer + (opt.flyOffset ?? 0) * 0.8) * k;
      const zBack = wall.back(p[0], p[1]);
      const zFront = wall.front(p[0], p[1]);
      if (zFront > zBack - 0.05) {
        const zLo = zBack - pad;
        const zHi = zFront + pad;
        if (p[2] > zLo && p[2] < zHi) {
          const zMid = 0.5 * (zBack + zFront);
          const hw = wall.halfWidth(p[1]) + pad;
          const distBack = p[2] - zLo;
          const distFront = zHi - p[2];
          const distSide = Math.max(0, hw - Math.abs(p[0]));
          if ((front || (!hasStyledSweep && p[2] > zMid + 0.006 * k)) && distFront <= distBack + 0.014 * k) {
            p[2] = mix(p[2], zHi, wBlend);
          } else if (Math.abs(p[0]) > hw - 0.022 * k && (!hasStyledSweep || distSide < 0.022 * k) && distSide < Math.min(distBack, distFront)) {
            p[0] = mix(p[0], Math.sign(p[0] || side) * hw, wBlend);
          } else {
            p[2] = mix(p[2], zLo, wBlend);
          }
        }
      }
    }

    if (s % SUB === 0) {
      const outPt = p.slice();
      const waveAmp = (opt.wave ?? 0) * k * smoothstep(hasStyledSweep ? 0.16 : 0.14, hasStyledSweep ? 0.68 : 0.65, t);
      if (waveAmp) {
        const ph = opt.phase ?? 0;
        const wf = hasStyledSweep ? 11.5 : 13.5;
        const wf2 = hasStyledSweep ? 21 : 23;
        outPt[0] += Math.sin(t * wf + ph) * waveAmp + Math.sin(t * wf2 + ph * 1.7) * waveAmp * (hasStyledSweep ? 0.25 : 0.28);
        outPt[2] += Math.cos(t * (hasStyledSweep ? 9.5 : 11.5) + ph) * waveAmp * (hasStyledSweep ? 0.48 : 0.52);
      }
      pts.push(outPt);
    }
  }

  // Smooth interior curve points for styled sweep hair while preserving strict skull, neck & body clearance
  if (hasStyledSweep && flowKind === 'long' && pts.length > 5) {
    for (let pass = 0; pass < 3; pass++) {
      const prev = pts.map((pt) => pt.slice());
      for (let i = 2; i < pts.length - 1; i++) {
        for (let dIdx = 0; dIdx < 3; dIdx++) {
          pts[i][dIdx] = prev[i][dIdx] * 0.56 + (prev[i - 1][dIdx] + prev[i + 1][dIdx]) * 0.22;
        }
        const pt = pts[i];
        if (pt[1] > L.chinY - 0.025 * k) {
          const e = [pt[0] - c[0], pt[1] - c[1], pt[2] - c[2]];
          const er = len3(e), v = [e[0] / er, e[1] / er, e[2] / er];
          const minR = S.radius(v) + (0.0018 + 0.006 * layer) * k;
          if (er < minR) { pt[0] = c[0] + v[0] * minR; pt[1] = c[1] + v[1] * minR; pt[2] = c[2] + v[2] * minR; }
        }
        if (wall && pt[1] < L.chinY + 0.028 * k) {
          const pad = (0.007 + 0.012 * layer) * k;
          const zBack = wall.back(pt[0], pt[1]);
          const zFront = wall.front(pt[0], pt[1]);
          if (zFront > zBack - 0.05 && pt[2] > zBack - pad && pt[2] < zFront + pad) {
            const zMid = 0.5 * (zBack + zFront);
            pt[2] = (front || pt[2] > zMid + 0.01 * k) ? zFront + pad : zBack - pad;
          }
        }
      }
    }
  }
  return pts;
}

class HairBuilder {
  constructor(host, S) {
    this.host = host;
    this.S = S;
    this.P = [];
    this.N = [];
    this.UV = [];
    this.C = [];
    this.HT = []; // hair shaft tangent + layer packed in vec4(tx, ty, tz, layer)
    this.I = [];
    this.SK = [];
    this.neckY = host.joints[BONE.Bip01_Neck][1];
  }

  outDir(p) {
    const c = this.S.c;
    return unit([p[0] - c[0], Math.max(0, p[1] - c[1]), p[2] - c[2]]);
  }

  addRibbon(pts, {
    width, col = 0, shade = 1, layer = 0.5, roll = 0, taper = 0.82, rootAO = 0.48, twist = 0,
    balayage = null, hlStart = 0.28, hlAmp = 0.7,
  }) {
    const rows = pts.length - 1;
    const base = this.P.length / 3;
    const u0 = col * 0.25 + 0.004, u1 = col * 0.25 + 0.246;
    for (let i = 0; i <= rows; i++) {
      const t = i / rows;
      const p = pts[i];
      const a = pts[Math.max(0, i - 1)], b = pts[Math.min(rows, i + 1)];
      const tang = unit([b[0] - a[0], b[1] - a[1], b[2] - a[2]]);
      const out = this.outDir(p);
      let n = unit(flat(out, tang));
      let side = cross(tang, n);
      const ang = roll + twist * t;
      if (ang) {
        const ca = Math.cos(ang), sa = Math.sin(ang);
        const n2 = [n[0] * ca + side[0] * sa, n[1] * ca + side[1] * sa, n[2] * ca + side[2] * sa];
        side = [side[0] * ca - n[0] * sa, side[1] * ca - n[1] * sa, side[2] * ca - n[2] * sa];
        n = n2;
      }

      // Taper smoothly at root and gracefully toward tips so locks break into silky points
      const hw = 0.5 * width * (0.72 + 0.28 * smoothstep(0, 0.16, t)) * (1 - taper * (t ** 1.85));
      const m = unit(add(n, out, 0.75));
      const nl = unit(add(m, side, -0.34));
      const nr = unit(add(m, side, 0.34));

      this.P.push(
        p[0] - side[0] * hw, p[1] - side[1] * hw, p[2] - side[2] * hw,
        p[0] + side[0] * hw, p[1] + side[1] * hw, p[2] + side[2] * hw,
      );
      this.N.push(nl[0], nl[1], nl[2], nr[0], nr[1], nr[2]);
      this.UV.push(u0, t, u1, t);
      this.HT.push(tang[0], tang[1], tang[2], layer, tang[0], tang[1], tang[2], layer);

      if (balayage) {
        // Cohesive salon balayage: glossy warm chestnut roots -> caramel mid -> honey-bronde ends (zero stark stripes)
        const { rootC, midC, hiC } = balayage;
        const uMid = smoothstep(hlStart * 0.45, Math.min(0.95, hlStart + 0.36), t);
        const uHi = smoothstep(hlStart, Math.min(0.99, hlStart + 0.48), t) * hlAmp;
        const layerAO = 0.56 + 0.44 * smoothstep(0, 0.90, layer);
        const rootGrow = (0.64 + 0.36 * rootAO) + (1 - (0.64 + 0.36 * rootAO)) * smoothstep(0, 0.20, t);
        const gain = shade * layerAO * rootGrow;
        const cr = mix(mix(rootC[0], midC[0], uMid), hiC[0], uHi) * gain;
        const cg = mix(mix(rootC[1], midC[1], uMid), hiC[1], uHi) * gain;
        const cb = mix(mix(rootC[2], midC[2], uMid), hiC[2], uHi) * gain;
        this.C.push(cr, cg, cb, cr, cg, cb);
      } else {
        // Multi-scale depth AO: deeper layers darker, roots occluded, tips subtly sun-lightened
        const layerAO = 0.34 + 0.66 * smoothstep(0, 0.92, layer);
        const rootGrow = rootAO + (1 - rootAO) * smoothstep(0, 0.28, t);
        const tipWarm = 0.95 + 0.14 * smoothstep(0.45, 1.0, t);
        const v = shade * layerAO * rootGrow * tipWarm;
        this.C.push(v, v * 0.99, v * 0.98, v, v * 0.99, v * 0.98);
      }

      const wh = smoothstep(this.neckY - 0.035, this.neckY + 0.055, p[1]);
      const skin = [[BONE.Bip01_Head, wh], [BONE.Bip01_Neck, (1 - wh) * 0.38], [BONE.Bip01_Spine2, (1 - wh) * 0.62]];
      this.SK.push(skin, skin);

      if (i > 0) {
        const v0 = base + (i - 1) * 2;
        this.I.push(v0, v0 + 1, v0 + 2, v0 + 1, v0 + 3, v0 + 2);
      }
    }
  }

  buildGeometry() {
    if (!this.I.length) return null;
    const n = this.P.length / 3;
    const si = new Uint16Array(n * 4), sw = new Float32Array(n * 4);
    this.SK.forEach((pairs, i) => writeSkin(si, sw, i, pairs));
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(this.P, 3));
    g.setAttribute('normal', new THREE.Float32BufferAttribute(this.N, 3));
    g.setAttribute('uv', new THREE.Float32BufferAttribute(this.UV, 2));
    g.setAttribute('color', new THREE.Float32BufferAttribute(this.C, 3));
    g.setAttribute('hairTang', new THREE.Float32BufferAttribute(this.HT, 4));
    g.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(si, 4));
    g.setAttribute('skinWeight', new THREE.Float32BufferAttribute(sw, 4));
    g.setIndex(new THREE.Uint32BufferAttribute(this.I, 1));
    return g;
  }
}

const HAIR_ANISO_GLSL = /* glsl */`
varying vec3 vHairDir;
varying float vHairLayer;
varying vec2 vHairUv;

void RE_Direct_Hair( const in IncidentLight directLight, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in PhysicalMaterial material, inout ReflectedLight reflectedLight ) {
  vec3 L = directLight.direction;
  vec3 V = geometryViewDir;
  vec3 N = geometryNormal;
  vec3 T = normalize( vHairDir );

  // Rich melanin-absorbing diffuse wrap across hair clumps (soft silky sheen on lighter bronde strands too)
  float rawNdl = dot( N, L );
  float wrapDiff = clamp( ( rawNdl + 0.35 ) / 1.35, 0.0, 1.0 );
  reflectedLight.directDiffuse += wrapDiff * directLight.color * BRDF_Lambert( material.diffuseContribution ) * ( 0.46 + 0.54 * vHairLayer );

  // Marschner / Kajiya-Kay dual-shifted specular lobes along hair fiber tangent T
  vec3 H = normalize( L + V );
  float fiberJitter = ( fract( sin( floor( vHairUv.x * 340.0 ) * 127.1 ) * 43758.5453 ) - 0.5 ) * 0.08;
  vec3 T1 = normalize( T - N * ( 0.09 + fiberJitter ) );
  vec3 T2 = normalize( T + N * ( 0.16 + fiberJitter * 1.2 ) );

  float th1 = dot( T1, H );
  float th2 = dot( T2, H );
  float sinTH1 = sqrt( max( 0.0, 1.0 - th1 * th1 ) );
  float sinTH2 = sqrt( max( 0.0, 1.0 - th2 * th2 ) );

  // Only lit outer surfaces get primary cuticle sheen (prevents rear rim lights turning front hair silver!)
  float dirAtten = smoothstep( -0.05, 0.40, rawNdl );
  float outerMask = smoothstep( 0.20, 0.92, vHairLayer );
  float primarySpec = pow( sinTH1, 88.0 ) * dirAtten * ( 0.24 + 0.76 * outerMask );
  float secondarySpec = pow( sinTH2, 26.0 ) * dirAtten * ( 0.20 + 0.80 * outerMask );

  // Primary R lobe: soft natural keratin sheen; secondary TRT lobe: warm chestnut/golden internal glint
  vec3 coolCuticle = vec3( 0.028, 0.0275, 0.027 );
  vec3 warmInternal = material.diffuseColor * 1.85 + vec3( 0.024, 0.013, 0.0068 );

  // Grazing rim-light transmission on outer silhouette strands and flyaways
  float backLight = pow( saturate( dot( -V, L ) * 0.55 + 0.45 ), 2.5 );
  float fresnelRim = pow( 1.0 - abs( dot( N, V ) ), 3.4 );
  float sinTL = sqrt( max( 0.0, 1.0 - dot( T, L ) * dot( T, L ) ) );
  float rimOuter = smoothstep( 0.36, 1.0, vHairLayer );
  vec3 rimScatter = ( coolCuticle * 0.95 + warmInternal * 1.15 ) * backLight * fresnelRim * sinTL * rimOuter * 1.45;

  reflectedLight.directSpecular += directLight.color * ( coolCuticle * primarySpec + warmInternal * secondarySpec + rimScatter );
}
#undef RE_Direct
#define RE_Direct RE_Direct_Hair
`;

function createHairStrandMaterial(hex, { alphaTest = 0.34, kind = 'clumps', vertexColorTint = false } = {}) {
  const map = hairClumpTexture();
  let baseColor;
  if (vertexColorTint) {
    // Balayage / multi-tonal vertex colors carry full linear RGB directly from root -> mid -> highlights
    baseColor = new THREE.Color(0xffffff);
  } else {
    const baseArr = calmHair(new THREE.Color(hex).toArray());
    baseColor = new THREE.Color().fromArray(baseArr)
      .multiplyScalar(1.18)
      .lerp(new THREE.Color(0x20140e), 0.12);
  }

  const mat = new THREE.MeshPhysicalMaterial({
    color: baseColor,
    map,
    vertexColors: true,
    alphaTest,
    alphaToCoverage: true,
    side: THREE.DoubleSide,
    roughness: 0.54,
    metalness: 0,
    ior: 1.53,
    specularIntensity: 0.28,
    envMapIntensity: 0.18,
  });
  mat.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nattribute vec4 hairTang;\nvarying vec3 vHairDir;\nvarying float vHairLayer;\nvarying vec2 vHairUv;')
      .replace('#include <skinnormal_vertex>', `#include <skinnormal_vertex>
        vec3 hairObjTang = hairTang.xyz;
        #ifdef USE_SKINNING
          hairObjTang = vec4( skinMatrix * vec4( hairObjTang, 0.0 ) ).xyz;
        #endif`)
      .replace('#include <defaultnormal_vertex>', `#include <defaultnormal_vertex>
        vHairDir = normalize( normalMatrix * hairObjTang );
        vHairLayer = hairTang.w;
        vHairUv = uv;`);
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <lights_physical_pars_fragment>', `#include <lights_physical_pars_fragment>\n${HAIR_ANISO_GLSL}`);
  };
  mat.customProgramCacheKey = () => `hb-hair-${kind}-${alphaTest}`;

  const depthMat = new THREE.MeshDepthMaterial({
    depthPacking: THREE.RGBADepthPacking,
    map,
    alphaTest: Math.min(0.45, alphaTest + 0.05),
    side: THREE.DoubleSide,
  });
  return { mat, depthMat };
}

/**
 * Build realistic multi-layered 3D hair geometry (layered clumped locks, natural off-center part,
 * hairline baby-hair transition wisps, loose flyaways, tapered broken-up ends, and soft self-shadowing).
 */
export function buildRealisticHair(character) {
  const { host, params, skeleton } = character;
  if (!host?.head) return null;
  const styleKey = params.hair?.style ?? 'long';
  const style = HAIR_STYLES[styleKey] || HAIR_STYLES.crop;
  if (!style.groom || style.scalp?.bald) return [];

  const L = host.landmarks;
  const female = params.sex === 'female';
  const S = buildSkullField(host, !!style.ears);
  const { c, k, xMid } = S;
  const g = style.groom;
  const r = rng(((params.seed || 1) * 2654435761 + 313) >>> 0 || 17);

  const hangs = g.flow === 'fall' || !!style.tail;
  const flowKind = hangs || g.flow === 'side' || g.flow === 'swept' ? 'long' : 'short';
  const wall = flowKind === 'long' ? buildBodyWall(character) : null;

  // Natural slightly curved off-center part line (curves gently toward crown whorl at back)
  const partAtZ = (z) => partLineAt(L, k, params.seed, z, g.part);
  const earTuck = params.hair?.earTuck ?? null;

  // Optional dimensional salon balayage (warm chestnut-brown roots -> caramel mid -> honey-bronde highlights)
  const balayage = params.hair?.highlights
    ? {
      rootC: new THREE.Color(params.hair.rootColor || params.hair.color || '#56402f').multiplyScalar(1.12).toArray(),
      midC: new THREE.Color(params.hair.color || '#866649').multiplyScalar(1.12).toArray(),
      hiC: new THREE.Color(params.hair.highlights).multiplyScalar(1.06).toArray(),
    }
    : null;

  const line = (pt) => realisticHairlineField(style.scalp, pt[0], pt[1], pt[2], L, k, female);
  const vol = flowKind === 'long'
    ? (earTuck ? [0.0115, 0.022] : [0.009, 0.0175])
    : (g.vol ?? [0.005, 0.012]);
  const ctx = { S, L, wall, partAtZ, flowKind, vol, earTuck };

  const density = character.hairDensity ?? 1;
  const stature = (params.height || 1.66) / 1.7;
  const baseLen = g.len ?? [0.24, 0.38];
  const lengthAt = (root) => {
    const up = smoothstep(-0.02, 0.075, (root[1] - c[1]) / k);
    return mix(baseLen[0], baseLen[1], up) * (hangs ? 0.5 * k + 0.5 * stature : k);
  };

  const mainBuilder = new HairBuilder(host, S);
  const fineBuilder = new HairBuilder(host, S);
  const rows = flowKind === 'long' ? (earTuck ? 18 : 14) : 7;

  // 1. Build master guide clumps across the scalp so neighboring cards group into natural locks
  const guideRoots = sampleScalpRoots(host, flowKind === 'long' ? (earTuck ? 96 : 92) : 64, (pt) => {
    const hl = line(pt);
    const partGap = Math.abs(pt[0] - partAtZ(pt[2]));
    if (partGap < 0.0022 * k && pt[1] > L.eyeY + 0.04 * k && pt[2] > L.center[2] - 0.035 * k) return -1;
    return hl - 0.12;
  }, r, 0.3);

  const guides = [];
  for (const [root, nrm] of guideRoots) {
    const qz = (root[2] - c[2]) / k;
    const gSide = root[0] >= partAtZ(root[2]) ? 1 : -1;
    const tucked = (earTuck === 'left' && gSide > 0) || (earTuck === 'right' && gSide < 0) || earTuck === 'both';
    const frontProb = earTuck ? 0.0 : 0.52;
    const isFront = !tucked && !!g.front && qz > -0.022 && Math.abs(root[0] - xMid) > (earTuck ? 0.044 : 0.042) * k && r() < frontProb;
    const len = lengthAt(root) * (0.86 + 0.24 * r());
    const pts = traceStrand(ctx, root, nrm, {
      length: len,
      layer: 0.45 + 0.35 * r(),
      lift: (earTuck ? 0.36 : 0.28) + (earTuck ? 0.30 : 0.35) * r(),
      jitter: earTuck
        ? [(r() - 0.5) * 0.05, (r() - 0.5) * 0.035, (r() - 0.5) * 0.05]
        : [(r() - 0.5) * 0.07, (r() - 0.5) * 0.05, (r() - 0.5) * 0.07],
      front: isFront,
      splay: (r() - 0.5) * (earTuck ? 0.80 : 1.4),
      wave: (g.wave ?? 0.0055) * (earTuck ? (0.48 + 0.30 * r()) : (0.8 + 0.5 * r())),
      phase: r() * Math.PI * 2,
      rows,
    });
    guides.push({ root, pts, front: isFront, len, phase: r() * Math.PI * 2 });
  }

  const nearestGuide = (root, sameSide) => {
    let best = null, bestD = Infinity;
    const s0 = root[0] >= partAtZ(root[2]) ? 1 : -1;
    for (const gd of guides) {
      if (sameSide && (gd.root[0] >= partAtZ(gd.root[2]) ? 1 : -1) !== s0) continue;
      const d = (gd.root[0] - root[0]) ** 2 + (gd.root[1] - root[1]) ** 2 + (gd.root[2] - root[2]) ** 2;
      if (d < bestD) { bestD = d; best = gd; }
    }
    return best;
  };

  // 2. Base & Mid Volume Clumped Locks
  const mainCount = Math.round((flowKind === 'long' ? (earTuck ? 1580 : 1480) : 1520) * density);
  const mainRoots = sampleScalpRoots(host, mainCount, (pt) => {
    const hl = line(pt);
    // Crisp ~1.8 mm natural part corridor along the crown/top so delicate scalp skin peeks cleanly
    const partGap = Math.abs(pt[0] - partAtZ(pt[2]));
    if (partGap < 0.00095 * k && pt[1] > L.eyeY + 0.044 * k && pt[2] > L.center[2] - 0.04 * k) return -1;
    return hl;
  }, r, 0.24);

  const earZ = 0.5 * (L.earL[2] + L.earR[2]);
  for (const [root, nrm, dens] of mainRoots) {
    const up = smoothstep(-0.02, 0.085, (root[1] - c[1]) / k);
    const gd = nearestGuide(root, true);
    const layer = clamp((0.12 + 0.80 * up * (0.40 + 0.60 * r())) * (0.55 + 0.45 * Math.min(1, dens / 1.6)), 0.05, 0.96);
    const nearFrontHairline = root[2] > earZ - 0.005 * k && dens < (earTuck ? 0.95 : 0.72);
    const isUnderVolume = layer < (earTuck ? 0.48 : 0.46) && !nearFrontHairline;
    const edgeFactor = clamp(0.45 + dens * 0.35, 0.48, 1.0);
    const lenScale = (earTuck
      ? (isUnderVolume ? 0.82 + 0.22 * r() : 0.72 + 0.38 * (r() ** 0.85)) * (flowKind === 'long' ? 0.80 + 0.20 * edgeFactor : edgeFactor)
      : (isUnderVolume ? 0.80 + 0.24 * r() : 0.68 + 0.44 * (r() ** 0.85)) * (flowKind === 'long' ? 0.78 + 0.22 * edgeFactor : edgeFactor));
    const pts = traceStrand(ctx, root, nrm, {
      length: lengthAt(root) * lenScale,
      layer,
      lift: mix(g.lift?.[0] ?? (earTuck ? 0.22 : 0.16), g.lift?.[1] ?? (earTuck ? 0.56 : 0.48), up),
      jitter: earTuck
        ? [(r() - 0.5) * 0.09, (r() - 0.5) * 0.06, (r() - 0.5) * 0.09]
        : [(r() - 0.5) * 0.10, (r() - 0.5) * 0.07, (r() - 0.5) * 0.10],
      front: gd ? gd.front : false,
      splay: (r() - 0.5) * (earTuck ? 1.35 : 1.8),
      wave: (g.wave ?? 0.0055) * (earTuck ? (0.55 + 0.40 * r()) : (0.75 + 0.65 * r())),
      phase: (gd ? gd.phase : 0) + (r() - 0.5) * (earTuck ? 0.80 : 0.85),
      rows,
    });

    // Pull mid-shaft gently toward master guide clump, then release & break up toward the tip!
    if (gd && gd.pts.length === pts.length) {
      const pullStrength = ((earTuck ? 0.36 : 0.34) + 0.34 * r()) * Math.exp(-len3(add(root, gd.root, -1)) / (0.028 * k));
      for (let i = 1; i < pts.length; i++) {
        const t = i / (pts.length - 1);
        const clumpEnv = Math.sin(Math.PI * Math.min(1, t * 1.15)) * (1 - (earTuck ? 0.62 : 0.65) * smoothstep(earTuck ? 0.64 : 0.62, 1.0, t));
        const w = pullStrength * clumpEnv;
        pts[i][0] = mix(pts[i][0], gd.pts[i][0], w);
        pts[i][1] = mix(pts[i][1], gd.pts[i][1], w * 0.6);
        pts[i][2] = mix(pts[i][2], gd.pts[i][2], w);
      }
    }

    const col = isUnderVolume ? 0 : (r() < (earTuck ? 0.78 : 0.72) ? 1 : 2);
    const baseW = (flowKind === 'long'
      ? (isUnderVolume ? (earTuck ? 0.0155 : 0.0135) : (earTuck ? 0.0114 : 0.0094))
      : (g.width ?? 0.0078)) * k;
    // Cohesive salon balayage: glossy warm chestnut crown melting into golden honey-bronde from mid-length down
    const faceFrameBoost = root[2] > earZ - 0.01 * k ? 0.10 : 0.0;
    const hlAmp = balayage ? clamp(0.28 + 0.58 * layer + faceFrameBoost + (r() - 0.5) * 0.14, 0.20, 0.96) : 0;
    const hlStart = balayage ? clamp(0.42 - 0.12 * layer - faceFrameBoost * 0.25 + (r() - 0.5) * 0.12, 0.26, 0.56) : 0.3;
    mainBuilder.addRibbon(pts, {
      width: baseW * (0.74 + 0.52 * r()) * (0.65 + 0.35 * Math.min(1, dens)),
      col,
      shade: earTuck ? 0.84 + 0.24 * r() : 0.78 + 0.34 * r(),
      layer,
      roll: (r() - 0.5) * (isUnderVolume ? 0.28 : (earTuck ? 0.40 : 0.46)),
      twist: (r() - 0.5) * (earTuck ? 0.40 : 0.50),
      taper: isUnderVolume ? (earTuck ? 0.58 : 0.66) : (flowKind === 'long' ? (earTuck ? 0.72 : 0.84) : 0.76),
      rootAO: earTuck ? (nearFrontHairline ? 0.88 : (dens < 0.65 ? 0.82 : 0.62)) : (dens < 0.65 ? 0.80 : 0.48),
      balayage,
      hlStart,
      hlAmp,
    });
  }

  // 3. Outer Detail Sheen Locks (~640 narrow ribbons riding over the outer clumps)
  const sheenCount = Math.round(640 * density);
  const sheenRoots = sampleScalpRoots(host, sheenCount, (pt) => {
    const hl = line(pt);
    const partGap = Math.abs(pt[0] - partAtZ(pt[2]));
    if (partGap < 0.0016 * k && pt[1] > L.eyeY + 0.04 * k) return -1;
    const topBias = smoothstep(L.eyeY - 0.01 * k, L.top, pt[1]);
    return hl > (earTuck ? 0.14 : 0.08) ? hl * (0.35 + 0.95 * topBias) : -1;
  }, r, 0.35);

  for (const [root, nrm] of sheenRoots) {
    const gd = nearestGuide(root, true);
    const layer = 0.78 + 0.22 * r();
    const pts = traceStrand(ctx, root, nrm, {
      length: lengthAt(root) * (earTuck ? 0.70 + 0.38 * r() : 0.68 + 0.42 * r()),
      layer,
      lift: (earTuck ? 0.36 : 0.34) + (earTuck ? 0.24 : 0.28) * r(),
      jitter: earTuck
        ? [(r() - 0.5) * 0.08, (r() - 0.5) * 0.06, (r() - 0.5) * 0.08]
        : [(r() - 0.5) * 0.13, (r() - 0.5) * 0.09, (r() - 0.5) * 0.13],
      front: gd ? gd.front : false,
      splay: (r() - 0.5) * (earTuck ? 0.95 : 2.2),
      wave: (g.wave ?? 0.006) * (earTuck ? (0.50 + 0.35 * r()) : (0.85 + 0.65 * r())),
      phase: (gd ? gd.phase : 0) + (r() - 0.5) * (earTuck ? 0.90 : 1.1),
      rows,
    });
    const hlAmp = balayage ? clamp(0.68 + 0.28 * r(), 0.60, 0.98) : 0;
    const hlStart = balayage ? clamp(0.28 + 0.18 * r(), 0.24, 0.48) : 0.3;
    fineBuilder.addRibbon(pts, {
      width: (earTuck ? 0.0036 : 0.0031) * k * (0.65 + 0.6 * r()),
      col: r() < (earTuck ? 0.60 : 0.55) ? 1 : 2,
      shade: earTuck ? 0.90 + 0.22 * r() : 0.88 + 0.32 * r(),
      layer,
      roll: (r() - 0.5) * (earTuck ? 0.52 : 0.65),
      twist: (r() - 0.5) * (earTuck ? 0.58 : 0.75),
      taper: earTuck ? 0.80 : 0.88,
      rootAO: earTuck ? 0.72 : 0.58,
      balayage,
      hlStart,
      hlAmp,
    });
  }

  // 4. Hairline Baby Hairs & Temple Transition Wisps
  const babyCount = Math.round((earTuck ? 360 : 420) * density);
  const babyRoots = sampleScalpRoots(host, babyCount, (pt) => {
    if (pt[2] < L.earL[2] - 0.008 * k || pt[1] < L.eyeY - 0.022 * k) return -1;
    const hl = line(pt);
    if (earTuck) {
      if (hl < -0.02 || hl > 0.62) return -1;
      return 1.2 - Math.abs(hl - 0.26) * 1.8;
    }
    if (hl < -0.22 || hl > 0.58) return -1;
    return 1.2 - Math.abs(hl - 0.16) * 1.8;
  }, r, 0.55);

  for (const [root, nrm] of babyRoots) {
    const babyLen = (0.011 + (earTuck ? 0.022 : 0.024) * (r() ** 1.2)) * k;
    const pts = traceStrand(ctx, root, nrm, {
      length: babyLen,
      layer: 0.35 + 0.35 * r(),
      lift: 0.12 + 0.18 * r(),
      jitter: [(r() - 0.5) * 0.22, (r() - 0.5) * 0.14, (r() - 0.5) * 0.18],
      front: false,
      isBaby: true,
      splay: (r() - 0.5) * (earTuck ? 0.9 : 1.2),
      wave: earTuck ? 0.0014 : 0.0018,
      phase: r() * 6.28,
      rows: 6,
    });
    fineBuilder.addRibbon(pts, {
      width: (earTuck ? 0.0016 : 0.0018) * k * (0.65 + 0.55 * r()),
      col: r() < 0.72 ? 2 : 3,
      shade: earTuck ? 0.92 + 0.18 * r() : 0.82 + 0.26 * r(),
      layer: earTuck ? 0.68 : 0.65,
      roll: (r() - 0.5) * 0.35,
      taper: 0.90,
      rootAO: earTuck ? 0.92 : 0.86,
      balayage,
      hlStart: 0.60,
      hlAmp: 0.22,
    });
  }

  // 5. Loose 3D Flyaways & Rim-Light Halo Strands
  const flyCount = Math.round((earTuck ? 220 : 260) * density);
  const flyRoots = sampleScalpRoots(host, flyCount, (pt) => {
    const hl = line(pt);
    if (hl < (earTuck ? 0.18 : 0.15)) return -1;
    const nearPart = Math.exp(-((Math.abs(pt[0] - partAtZ(pt[2])) / (0.026 * k)) ** 2));
    const nearCrown = smoothstep(L.eyeY + 0.01 * k, L.top, pt[1]);
    return 0.35 + 0.95 * Math.max(nearPart, nearCrown);
  }, r, 0.45);

  for (const [root, nrm] of flyRoots) {
    const gd = nearestGuide(root, true);
    const flyLen = lengthAt(root) * (0.35 + (earTuck ? 0.65 : 0.72) * r());
    const pts = traceStrand(ctx, root, nrm, {
      length: flyLen,
      layer: 1.0,
      flyOffset: earTuck ? (0.0014 + 0.0030 * r()) : (0.0035 + 0.0085 * (r() ** 1.1)),
      lift: (earTuck ? 0.28 : 0.42) + (earTuck ? 0.32 : 0.45) * r(),
      jitter: earTuck
        ? [(r() - 0.5) * 0.12, (r() - 0.5) * 0.09, (r() - 0.5) * 0.12]
        : [(r() - 0.5) * 0.26, (r() - 0.5) * 0.18, (r() - 0.5) * 0.26],
      front: gd ? gd.front : false,
      splay: (r() - 0.5) * (earTuck ? 1.05 : 3.0),
      wave: (g.wave ?? 0.006) * (earTuck ? (0.65 + 0.45 * r()) : (1.2 + 0.9 * r())),
      phase: r() * 6.28,
      rows: flowKind === 'long' ? (earTuck ? 14 : 11) : 6,
    });
    const hlStartFly = balayage ? 0.30 + 0.16 * r() : 0.3;
    fineBuilder.addRibbon(pts, {
      width: 0.0011 * k * (0.7 + 0.6 * r()),
      col: 3,
      shade: earTuck ? 0.94 + 0.20 * r() : 0.96 + 0.28 * r(),
      layer: 1.0,
      roll: (r() - 0.5) * (earTuck ? 1.1 : 1.4),
      twist: (r() - 0.5) * (earTuck ? 0.9 : 1.2),
      taper: 0.92,
      rootAO: earTuck ? 0.82 : 0.78,
      balayage,
      hlStart: hlStartFly,
      hlAmp: 0.72,
    });
  }

  const hex = params.hair?.color || '#1d1512';
  const meshes = [];

  const mainGeo = mainBuilder.buildGeometry();
  if (mainGeo) {
    const { mat, depthMat } = createHairStrandMaterial(hex, { alphaTest: 0.34, kind: 'main', vertexColorTint: !!balayage });
    const m = skinned(mainGeo, mat, skeleton, 'hair');
    m.customDepthMaterial = depthMat;
    m.castShadow = true;
    m.receiveShadow = true;
    meshes.push(m);
  }

  const fineGeo = fineBuilder.buildGeometry();
  if (fineGeo) {
    const { mat, depthMat } = createHairStrandMaterial(hex, { alphaTest: 0.22, kind: 'fine', vertexColorTint: !!balayage });
    const m = skinned(fineGeo, mat, skeleton, 'hairCards');
    m.customDepthMaterial = depthMat;
    m.castShadow = true;
    m.receiveShadow = true;
    m.renderOrder = 1;
    meshes.push(m);
  }

  return meshes;
}
