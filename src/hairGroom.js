// Phase 1 Data-Driven Groom Compiler:
//   - 2D intrinsic scalp UV parameterization (`scalpUvAt`) over any shaped adult head
//   - Unified scalp density / hairline / part coverage field (`evaluateScalpCoverage`) shared with skin shading
//   - 9 deterministic seeded groom operators (scatter, flow, lift/volume, skull+body drape, tie gather,
//     tail/bun builders, guide clumping, helical curl/coil, hairline fringe/baby/flyaway breakup)
//   - Emits first-class simulation guide rods (`guides`) + grouped render ribbons so motion binding
//     and GPU strand expansion need zero post-hoc guide guessing.

import { BONE } from './vendor/bases.js';
import { clamp, computeNormals, noise3, rng, smoothstep, weld } from './vendor/geometry.js';
import { hairlineField } from './vendor/hairline.js';
import { resolveHairStyleSpec } from './hairStyles.js';

const TAU = Math.PI * 2;
const len3 = (a) => Math.hypot(a[0], a[1], a[2]) || 1e-9;
const unit = (a) => { const l = len3(a); return [a[0] / l, a[1] / l, a[2] / l]; };
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const add = (a, b, s = 1) => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s];
const flat = (a, n) => add(a, n, -dot(a, n));
const mix = (a, b, t) => a + (b - a) * t;

export function weldedHead(host) {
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

/** What sets one person's hairline apart: its height, how far the temples go back, a widow's peak, and how much it wanders. */
export function hairlineTraits(seed = null, female = true) {
  if (seed === null || seed === undefined) return { height: 0, temples: 0, peak: 0, side: 0, seed: 0 };
  const r = rng(((seed || 1) * 40503 + 77) >>> 0 || 5), n = () => r() * 2 - 1;
  return { height: 0.0035 * n(), temples: (female ? 0.0020 : 0.0045) * n(), peak: r() < 0.3 ? 0.004 + 0.003 * r() : 0, side: 0.0016 * n(), seed: (seed % 97) * 0.37 };
}
const NO_TRAITS = hairlineTraits();

/**
 * Natural oval hairline signed distance field (in cm, > 0 inside hair) framing the forehead: the hair starts about as far
 * above the brows as the nose ends below them (~6.7 cm above the eyes), and comes down in an arch to the temples.
 */
export function realisticHairlineField(styleScalp, x, y, z, L, k, female = true, traits = NO_TRAITS) {
  if (!styleScalp || styleScalp.bald) return -9;
  if (styleScalp.crownBald || (styleScalp.hairline && styleScalp.hairline > 0.075)) {
    return hairlineField(styleScalp, x, y, z, L, k);
  }
  const xMid = L.nose[0] * 0.45;
  const adx = Math.abs(x - xMid);
  const earZ = (L.earL[2] + L.earR[2]) * 0.5;
  const phi = (Math.atan2(adx, z - earZ - 0.012 * k) * 180) / Math.PI;
  const hFront = (female ? 0.0665 : 0.0685) + traits.height + traits.side * Math.sign(x - xMid) * Math.min(1, phi / 20);
  const fall = female ? 0.0185 : 0.0125; // from the middle of the forehead down to the temple
  let lineH;
  if (phi < 44) {
    const u = phi / 44;
    const templeLift = ((female ? 0.0022 : 0.0075) + traits.temples) * Math.sin(Math.PI * u) ** 1.4;
    const centerDip = -traits.peak * Math.exp(-((phi / 8) ** 2));
    lineH = hFront + centerDip + templeLift - fall * (u ** 2.0);
  } else if (phi < 74) {
    const u = (phi - 44) / 30;
    const yStart = hFront - fall;
    const ySideburn = female ? -0.010 : -0.026;
    lineH = mix(yStart, ySideburn, smoothstep(0, 1, u));
  } else if (phi < 104) {
    const u = (phi - 74) / 30;
    const ySideburn = female ? -0.010 : -0.026;
    const arch = 0.024 * Math.sin(Math.PI * clamp(u, 0, 1)) ** 0.85;
    lineH = mix(ySideburn, -0.016, u) + arch;
  } else {
    const u = clamp((phi - 104) / 76, 0, 1);
    lineH = mix(-0.016, -0.088, smoothstep(0, 1, u));
  }
  // a hairline wanders subtly by a millimetre or two, without artificial scalloped teeth
  const wander = phi < 80 ? 0.0022 * (noise3(x * 36 + traits.seed, y * 24, z * 32) - 0.5) : 0;
  const microBreak = wander + 0.0014 * (noise3(x * 210, y * 210, z * 210) - 0.5);
  return (((y - L.eyeY) / k) - (lineH + microBreak)) * 100;
}

export function partLineAt(L, k, seed, z, stylePart) {
  const xMid = L.nose[0] * 0.4;
  if (stylePart === 0) return xMid; // exact center part (e.g. pigtails)
  const partSign = (seed || 1) % 3 === 0 ? -1 : 1;
  const basePart = (stylePart !== undefined && stylePart !== null ? Math.max(0.012, Math.abs(stylePart)) : 0.014) * partSign;
  const u = clamp((z - (L.center[2] - 0.03 * k)) / (0.12 * k), 0, 1);
  return xMid + k * mix(0.004 * partSign, basePart, u);
}

/**
 * 2D intrinsic scalp UV parameterization over the shaped head:
 *   u in [0, 1]: azimuth around crown whorl (0.5 at front nose midline, 0 / 1 at nape)
 *   v in [0, 1]: normalized geodesic latitude from crown whorl (0) to anatomical hairline (~1)
 */
export function scalpUvAt(pt, L, k, styleScalp = null, female = true) {
  const xMid = L.nose[0] * 0.4;
  const whorlX = xMid + 0.005 * k;
  const whorlY = L.eyeY + 0.095 * k;
  const whorlZ = L.center[2] - 0.048 * k;
  const dx = (pt[0] - whorlX) / k;
  const dy = (pt[1] - whorlY) / k;
  const dz = (pt[2] - whorlZ) / k;
  const az = Math.atan2(dx, dz); // 0 front, +-pi back
  const u = clamp(0.5 + az / TAU, 0, 1);
  const arcDist = Math.hypot(dx, dz, Math.min(0, dy) * 0.85);
  const hl = styleScalp ? realisticHairlineField(styleScalp, pt[0], pt[1], pt[2], L, k, female) : 3.0;
  const v = clamp(arcDist / (arcDist + Math.max(0, hl * 0.01) + 1e-4), 0, 1.25);
  return [u, v];
}

/**
 * Shared scalp follicle coverage & part-line skin-peek evaluator used by both the groom compiler
 * and `faceLook.js` scalp shading so hair geometry and painted roots never disagree.
 */
export function evaluateScalpCoverage(styleSpec, x, y, z, L, k, female = true, seed = 1) {
  const scalp = styleSpec?.scalp;
  if (!scalp || scalp.bald) return { hl: -9, rootCov: 0, partKeepSkin: 0 };
  const hl = realisticHairlineField(scalp, x, y, z, L, k, female, hairlineTraits(seed, female));
  if (hl <= -0.10) return { hl, rootCov: 0, partKeepSkin: 0 };
  const partVal = scalp.part;
  const hasPart = partVal !== undefined && partVal !== null;
  let partKeepSkin = 0;
  if (hasPart && y > L.eyeY + 0.042 * k && z > L.center[2] - 0.045 * k) {
    const partX = partLineAt(L, k, seed, z, partVal);
    const distPart = Math.abs(x - partX);
    partKeepSkin = 1 - smoothstep(0.0005 * k, 0.0017 * k, distPart);
  }
  const n1 = noise3(x * 160, y * 160, z * 160);
  const rootCov = smoothstep(-0.08, 0.96, hl + (n1 - 0.5) * 0.28) * (1 - 0.48 * partKeepSkin);
  return { hl, rootCov, partKeepSkin, noise: n1 };
}

/** Fast cached spherical skull surface radius field. */
export function buildSkullField(host, includeEars) {
  const cacheKey = includeEars ? '_skullFieldEars' : '_skullFieldNoEars';
  if (host[cacheKey]) return host[cacheKey];
  const L = host.landmarks, k = L.H / 0.235;
  const H = weldedHead(host), Q = H.positions;
  const xMid = L.nose[0] * 0.4;
  const c = [xMid, L.eyeY + 0.020 * k, L.center[2] - 0.005 * k];
  const pts = [];
  const stride = Math.max(1, Math.round(Q.length / 3 / 1800));
  const earAbsX = Math.abs(L.earL[0]) - 0.016 * k;
  for (let i = 0; i < Q.length / 3; i += stride) {
    if (H.interior[i]) continue;
    const px = Q[i * 3], py = Q[i * 3 + 1], pz = Q[i * 3 + 2];
    if (py < L.rimY + 0.008) continue;
    if (!includeEars
      && Math.abs(px - xMid) > earAbsX
      && Math.abs(pz - L.earL[2]) < 0.032 * k
      && Math.abs(py - L.eyeY + 0.014 * k) < 0.042 * k) continue;
    const dx = px - c[0], dy = py - c[1], dz = pz - c[2];
    const r = Math.hypot(dx, dy, dz) || 1e-9;
    pts.push(dx / r, dy / r, dz / r, r);
  }
  const P = Float32Array.from(pts);
  const nPts = P.length;
  const G = 8, G2 = G * G;
  const bins = new Array(G * G2);
  const binIdx = (v) => Math.max(0, Math.min(G - 1, ((v + 1) * (G * 0.5)) | 0));
  for (let o = 0; o < nPts; o += 4) {
    const idx = binIdx(P[o]) * G2 + binIdx(P[o + 1]) * G + binIdx(P[o + 2]);
    if (bins[idx]) bins[idx].push(o); else bins[idx] = [o];
  }
  const W = 80, V = 44, R = new Float32Array((W + 1) * (V + 1));
  const invSigma = 1 / 0.0030;
  const rad0 = 0.277; // sqrt(2 * (1 - 0.962)) = 0.27568
  for (let j = 0; j <= V; j++) {
    const ph = (j / V) * Math.PI, cy = Math.cos(ph), sp = Math.sin(ph);
    const y0 = binIdx(cy - rad0), y1 = binIdx(cy + rad0);
    for (let i = 0; i <= W; i++) {
      const th = (i / W) * TAU, sx = sp * Math.sin(th), sz = sp * Math.cos(th);
      let s = 0, w = 1e-12;
      const x0 = binIdx(sx - rad0), x1 = binIdx(sx + rad0);
      const z0 = binIdx(sz - rad0), z1 = binIdx(sz + rad0);
      for (let bx = x0; bx <= x1; bx++) {
        const rx = bx * G2;
        for (let by = y0; by <= y1; by++) {
          const ry = rx + by * G;
          for (let bz = z0; bz <= z1; bz++) {
            const list = bins[ry + bz];
            if (!list) continue;
            for (let m = 0; m < list.length; m++) {
              const o = list[m];
              const d = sx * P[o] + cy * P[o + 1] + sz * P[o + 2];
              if (d < 0.962) continue;
              const g = Math.exp((d - 1) * invSigma);
              s += g * P[o + 3];
              w += g;
            }
          }
        }
      }
      for (let near = 0.962 - 0.48; w <= 1e-6 && near > -1.5; near -= 0.48) {
        for (let o = 0; o < nPts; o += 4) {
          const d = sx * P[o] + cy * P[o + 1] + sz * P[o + 2];
          if (d < near) continue;
          const g = Math.exp((d - 1) * invSigma);
          s += g * P[o + 3];
          w += g;
        }
      }
      R[j * (W + 1) + i] = s / w;
    }
  }
  const radius = (u) => {
    let a = Math.atan2(u[0], u[2]);
    if (a < 0) a += TAU;
    const x = (a / TAU) * W;
    const y = (Math.acos(clamp(u[1], -1, 1)) / Math.PI) * V;
    const i = Math.min(W - 1, x | 0), j = Math.min(V - 1, y | 0);
    const fx = x - i, fy = y - j, o = j * (W + 1) + i;
    return (R[o] * (1 - fx) + R[o + 1] * fx) * (1 - fy) + (R[o + W + 1] * (1 - fx) + R[o + W + 2] * fx) * fy;
  };
  return (host[cacheKey] = { c, k, xMid, radius });
}

export function buildBodyWall(character) {
  const host = character.host;
  if (host._realisticWall && host._realisticWallGarments === character.garments) return host._realisticWall;
  const L = host.landmarks;
  const S = 0.011, X0 = -0.36, W = 66, Y0 = L.eyeY - 0.85, H = 84;
  const back = new Float32Array(W * H).fill(9), front = new Float32Array(W * H).fill(-9);
  const sideMax = new Float32Array(H).fill(0);
  const B = host.body;
  const armSet = new Set(['UpperArm', 'Forearm', 'Hand', 'Finger'].flatMap((n) =>
    Object.keys(BONE).filter((b) => b.includes(n)).map((b) => BONE[b])));
  const putMesh = (P, filterFn) => {
    for (let i = 0; i < P.length / 3; i++) {
      const x = P[i * 3], y = P[i * 3 + 1], z = P[i * 3 + 2];
      if (y > L.chinY + 0.025 || (filterFn && !filterFn(i, x))) continue;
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
  };
  putMesh(B.positions, (i) => {
    let armW = 0;
    for (let q = 0; q < 4; q++) if (armSet.has(B.skinIndex[i * 4 + q])) armW += B.skinWeight[i * 4 + q];
    return armW < 0.3;
  });
  for (const m of character.garments || []) {
    if (/^(top|inner|dress|shawl|scarf|vest)$/.test(m.name)) {
      const gp = m.geometry.getAttribute('position')?.array;
      if (gp) putMesh(gp, (_, x) => Math.abs(x) < 0.22);
    }
  }
  for (let j = 1; j < H; j++) {
    for (let i = 0; i < W; i++) {
      const o = j * W + i;
      back[o] = Math.min(back[o], back[o - W] + S * 0.44);
      front[o] = Math.max(front[o], front[o - W] - S * 0.48);
    }
  }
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
  host._realisticWallGarments = character.garments;
  return (host._realisticWall = { back: (x, y) => tap(back, x, y), front: (x, y) => tap(front, x, y), halfWidth });
}

function sampleScalpRoots(host, count, densityFn, r, edgeAccept = 0.25) {
  if (count <= 0) return [];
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

/** Project a point strictly outside the skull surface by `clearance * k`. */
function liftAboveSkull(S, L, pt, clearance) {
  const { c, k } = S;
  if (pt[1] < L.chinY - 0.028 * k) return pt;
  const ex = pt[0] - c[0], ey = pt[1] - c[1], ez = pt[2] - c[2];
  const er = Math.hypot(ex, ey, ez) || 1e-9;
  const v = [ex / er, ey / er, ez / er];
  if (v[1] < -0.58) return pt;
  const minR = S.radius(v) + clearance * k;
  return er < minR ? [c[0] + v[0] * minR, c[1] + v[1] * minR, c[2] + v[2] * minR] : pt;
}

/** Resample a 3D polyline to `n` uniform arc-length points. */
export function resampleUniform(pts, n) {
  const m = pts.length;
  const s = new Float64Array(m);
  for (let i = 1; i < m; i++) {
    s[i] = s[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1], pts[i][2] - pts[i - 1][2]);
  }
  const total = s[m - 1] || 1e-9;
  const out = new Float64Array(n * 3);
  let j = 0;
  for (let i = 0; i < n; i++) {
    const a = (total * i) / (n - 1);
    while (j < m - 2 && s[j + 1] < a) j++;
    const t = (a - s[j]) / Math.max(1e-9, s[j + 1] - s[j]);
    out[i * 3] = mix(pts[j][0], pts[j + 1][0], t);
    out[i * 3 + 1] = mix(pts[j][1], pts[j + 1][1], t);
    out[i * 3 + 2] = mix(pts[j][2], pts[j + 1][2], t);
  }
  return out;
}

/**
 * Trace one scalp-rooted strand under the style's flow operator (`fall`, `side`, `back`, `crown`,
 * `swept`, `out`, or `tie`), keeping strict skull & facial clearance and smooth body drape.
 */
function traceScalpStrand(ctx, root, nrm, opt) {
  const { S, L, wall, partAtZ, flowMode, vol, earTuck, hasPart, ties, styleTuck } = ctx;
  const { c, k, xMid } = S;
  const rows = opt.rows ?? 16, SUB = 4, steps = rows * SUB;
  const earZ = (L.earL[2] + L.earR[2]) * 0.5;
  const p0x = root[0], p0z = root[2];
  const partX0 = partAtZ(p0z);
  const side = p0x >= partX0 ? 1 : -1;
  const distFromPart = Math.abs(p0x - partX0);
  const isTuckedSide = (earTuck === 'left' && side > 0) || (earTuck === 'right' && side < 0) || earTuck === 'both';
  const hasStyledSweep = !!earTuck;
  const earRef = side > 0 ? L.earL : L.earR;

  // For `tie` mode, trace a smooth monotonic spherical geodesic arc over the skull directly into the tie
  // anchor (arching gently above the ear helix, never overshooting or turning back inside the hairband).
  if (flowMode === 'tie' && ties?.length && !opt.isBaby) {
    const layer = opt.layer ?? 0.5;
    const targetTie = ties.length > 1 ? (side >= 0 ? ties[0] : ties[1]) : ties[0];
    const u0 = unit([root[0] - c[0], root[1] - c[1], root[2] - c[2]]);
    const r0 = len3([root[0] - c[0], root[1] - c[1], root[2] - c[2]]);
    const u1 = targetTie.dir;
    const cosAng = clamp(dot(u0, u1), -0.9995, 0.9995);
    const omega = Math.acos(cosAng);
    const sinOmega = Math.sin(omega) || 1e-6;
    // Temple strands arch gently upward so they sweep cleanly over the superior ear helix without lifting off the skull
    const templeArch = smoothstep(-0.02, 0.045, (root[2] - c[2]) / k)
      * (1 - smoothstep(0.015, 0.062, (root[1] - c[1]) / k))
      * smoothstep(0.032, 0.060, Math.abs(root[0] - xMid) / k);
    const pts = [[root[0] + nrm[0] * 0.0005 * k, root[1] + nrm[1] * 0.0005 * k, root[2] + nrm[2] * 0.0005 * k]];
    for (let i = 1; i <= rows; i++) {
      const t = i / rows;
      let dir;
      if (omega < 0.02) {
        dir = unit([mix(u0[0], u1[0], t), mix(u0[1], u1[1], t), mix(u0[2], u1[2], t)]);
      } else {
        const w0 = Math.sin((1 - t) * omega) / sinOmega;
        const w1 = Math.sin(t * omega) / sinOmega;
        dir = [
          u0[0] * w0 + u1[0] * w1 + opt.jitter[0] * 0.10 * Math.sin(Math.PI * t),
          u0[1] * w0 + u1[1] * w1 + (templeArch * 0.17 + opt.lift * 0.05) * Math.sin(Math.PI * t),
          u0[2] * w0 + u1[2] * w1 + opt.jitter[2] * 0.10 * Math.sin(Math.PI * t),
        ];
        dir = unit(dir);
      }
      const up = smoothstep(-0.01, 0.075, dir[1]);
      const volHere = mix(vol[0], vol[1], up) * k;
      const rise = Math.sin(Math.PI * Math.min(1, t * 0.92)) ** 0.85;
      // Blend smoothly from the true temple root radius into the ear-cleared skull envelope so strands never gap off the temples.
      const envR = S.radius(dir);
      const huggedR = mix(Math.min(envR, r0 + 0.0018 * k), envR, smoothstep(0.0, 0.42, t));
      const baseR = mix(huggedR + 0.0008 * k + volHere * layer * rise, targetTie.radius, smoothstep(0.72, 1.0, t));
      const pt = [c[0] + dir[0] * baseR, c[1] + dir[1] * baseR, c[2] + dir[2] * baseR];
      const clear = t < 0.35 ? 0.0005 : (0.0009 + 0.0008 * layer);
      pts.push(t < 0.35 ? pt : liftAboveSkull(S, L, pt, clear));
    }
    return pts;
  }

  let targetTie = null;

  // Geodesic arc length to the tie anchor so gathered hair lands neatly inside the hairband
  let length = opt.length;
  if (targetTie && !opt.isBaby) {
    const u0 = unit([root[0] - c[0], root[1] - c[1], root[2] - c[2]]);
    const u1 = targetTie.dir;
    const ang = Math.acos(clamp(dot(u0, u1), -1, 1));
    const rAvg = 0.5 * (S.radius(u0) + targetTie.radius);
    length = Math.max(0.018 * k, ang * rAvg * 1.04 + 0.004 * k);
  }
  const ds = length / steps;
  const layer = opt.layer ?? 0.5;
  const front = !!opt.front;

  const inPart = !hasPart ? 0 : smoothstep(L.center[2] - 0.075 * k, L.center[2] - 0.04 * k, p0z)
    * smoothstep(L.eyeY + 0.03 * k, L.eyeY + 0.05 * k, root[1]);
  const partArch = inPart * Math.exp(-((distFromPart / ((hasStyledSweep ? 0.018 : 0.016) * k)) ** 2));

  const p = [root[0] + nrm[0] * 0.0006 * k, root[1] + nrm[1] * 0.0006 * k, root[2] + nrm[2] * 0.0006 * k];
  const densePts = [p.slice()];
  let exitWay = null;

  // Initial emergence direction: smooth tangent sweep for ties & short hair, parted arch for parted styles
  let d;
  if (flowMode === 'tie' && ties?.length && opt.isBaby) {
    // Pulled-back tie styles (`bun`, `ponytail`, `pigtails`): fine baby hairs sweep softly back and up along the hairline, never hanging down as bangs
    const target = ties.length > 1 ? (side >= 0 ? ties[0] : ties[1]) : ties[0];
    const toTie = [target.at[0] - p[0], target.at[1] - p[1], target.at[2] - p[2]];
    const tang = unit(flat(toTie, nrm));
    d = unit(add(tang, nrm, 0.08 + 0.06 * opt.lift));
  } else if (targetTie && !opt.isBaby) {
    const toTie = [targetTie.at[0] - p[0], targetTie.at[1] - p[1], targetTie.at[2] - p[2]];
    const tang = unit(flat(toTie, nrm));
    d = unit(add(tang, nrm, 0.14 + 0.10 * opt.lift));
  } else if (flowMode === 'out') {
    d = unit(add(nrm, opt.jitter, 0.4));
  } else if (flowMode === 'crown' || flowMode === 'back' || flowMode === 'swept') {
    const q0 = [(p[0] - c[0]) / k, (p[1] - c[1]) / k, (p[2] - c[2]) / k];
    const crown = [0.005, 0.082, -0.048];
    let f0;
    if (flowMode === 'back') {
      const top = smoothstep(0.025, 0.070, q0[1]);
      f0 = [q0[0] * 0.9 * top, top * 0.18 - (1 - top) * 0.65, -1.0];
    } else if (flowMode === 'swept') {
      const away = unit([q0[0] - crown[0], q0[1] - crown[1], q0[2] - crown[2]]);
      const f = smoothstep(-0.01, 0.06, q0[2]) * smoothstep(0.03, 0.075, q0[1]);
      f0 = [away[0] * (1 - f) - 0.85 * f, away[1] * (1 - f) - 0.35 * f - 0.35 * (1 - smoothstep(0.02, 0.07, q0[1])), away[2] * (1 - f) + 0.35 * f];
    } else {
      // Natural crown whorl with slight clockwise swirl, sweeping forward on top and downward on temples/nape
      const dx = q0[0] - crown[0], dz = q0[2] - crown[2];
      const away = unit([dx + 0.14 * dz, q0[1] - crown[1], dz - 0.14 * dx]);
      const sideDown = 1 - smoothstep(0.015, 0.072, q0[1]);
      const onForehead = smoothstep(0.025, 0.075, q0[2]) * smoothstep(0.02, 0.065, q0[1]);
      f0 = [away[0] + 0.22 * onForehead, away[1] * 0.5 - 0.85 * sideDown - 0.25 * onForehead, away[2] * (1 - 0.35 * sideDown)];
    }
    const tang0 = unit(flat(f0, nrm));
    d = unit(add(tang0, nrm, 0.22 + 0.28 * opt.lift));
  } else {
    d = unit([
      nrm[0] * (0.42 + 0.16 * opt.lift) + side * (0.20 + 0.38 * inPart + 0.24 * partArch),
      nrm[1] * (0.48 + 0.16 * opt.lift) + (hasStyledSweep ? 0.14 : 0.08) * partArch,
      nrm[2] * 0.30 - (isTuckedSide ? 0.32 : 0.20),
    ]);
  }

  for (let s = 1; s <= steps; s++) {
    const t = s / steps;
    const rel = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
    const r = len3(rel), u = [rel[0] / r, rel[1] / r, rel[2] / r];
    const q = [rel[0] / k, rel[1] / k, rel[2] / k];
    const partHere = (partAtZ(p[2]) - c[0]) / k;
    const sHere = hasPart ? (q[0] >= partHere ? 1 : -1) : side;

    let flow;
    if (flowMode === 'tie' && ties?.length && opt.isBaby) {
      const target = ties.length > 1 ? (side >= 0 ? ties[0] : ties[1]) : ties[0];
      flow = [target.at[0] - p[0] + side * 0.015 * k, target.at[1] - p[1] + 0.012 * k, target.at[2] - p[2]];
    } else if (targetTie && !opt.isBaby) {
      // Geodesic pull toward tie anchor, arching cleanly over the ear helix when coming from temples
      const toTie = [targetTie.at[0] - p[0], targetTie.at[1] - p[1], targetTie.at[2] - p[2]];
      const overEar = smoothstep(-0.025, 0.045, q[2]) * (1 - smoothstep(0.015, 0.058, q[1]))
        * smoothstep(0.035, 0.065, Math.abs(q[0]));
      flow = [toTie[0], toTie[1] + overEar * 0.055 * k, toTie[2]];
    } else if (flowMode === 'out') {
      flow = [u[0], u[1] - 0.12 * t, u[2]];
    } else if (flowMode === 'crown') {
      const crown = [0.005, 0.082, -0.048];
      const dx = q[0] - crown[0], dz = q[2] - crown[2];
      const away = unit([dx + 0.12 * dz, q[1] - crown[1], dz - 0.12 * dx]);
      const sideDown = 1 - smoothstep(0.015, 0.072, q[1]);
      // Keep frontal crop fringe tidy along the upper brow hairline without stray locks dropping mid-forehead
      const browSweep = smoothstep(0.038, 0.075, q[2]) * (1 - smoothstep(0.040, 0.074, q[1]));
      flow = [away[0] + 0.95 * Math.sign(q[0] || 1) * browSweep, away[1] * 0.45 - 0.85 * sideDown + 0.52 * browSweep, away[2] - 0.68 * browSweep];
    } else if (flowMode === 'back') {
      const top = smoothstep(0.025, 0.070, q[1]);
      flow = [q[0] * 0.85 * top, top * 0.12 - (1 - top) * 0.78, -1.0];
    } else if (flowMode === 'swept') {
      const crown = [0.005, 0.082, -0.048];
      const away = unit([q[0] - crown[0], q[1] - crown[1], q[2] - crown[2]]);
      const f = smoothstep(-0.01, 0.06, q[2]) * smoothstep(0.03, 0.075, q[1]);
      flow = [away[0] * (1 - f) - 0.85 * f, away[1] * (1 - f) - 0.35 * f - 0.45 * (1 - smoothstep(0.02, 0.07, q[1])), away[2] * (1 - f) + 0.32 * f];
    } else if (flowMode === 'side') {
      const topW = smoothstep(0.015, 0.075, q[1]);
      const frontW = smoothstep(0.01, 0.075, q[2]);
      const onForehead = smoothstep(0.015, 0.055, q[2]) * (1 - smoothstep(0.055, 0.078, Math.abs(q[0])));
      flow = [
        sHere * (0.85 * topW + 1.25 * onForehead + 0.18 * (1 - topW)),
        -0.32 - 0.95 * (1 - topW) + 0.22 * onForehead,
        -0.32 - 0.45 * frontW - 0.95 * onForehead,
      ];
    } else {
      // `fall` (long / bob)
      const topW = smoothstep(0.025, 0.082, q[1]);
      const frontW = smoothstep(-0.015, 0.075, q[2]);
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

    if (flowMode !== 'out') flow = unit(flat(flow, u));
    flow = unit([flow[0] + opt.jitter[0], flow[1] + opt.jitter[1], flow[2] + opt.jitter[2]]);

    const isShortMode = flowMode === 'crown' || flowMode === 'back' || flowMode === 'swept' || flowMode === 'out' || flowMode === 'side';
    const free = targetTie
      ? 0
      : flowMode === 'out'
        ? 0.05 * t
        : isShortMode
          ? 0.18 * (t ** 1.4)
          : clamp(
            smoothstep(hasStyledSweep ? 0.020 : 0.025, hasStyledSweep ? -0.048 : -0.045, q[1])
              * (q[2] > (hasStyledSweep ? 0.012 : 0.015) ? smoothstep(0.048, 0.068, Math.abs(q[0])) : 1),
            0,
            1,
          );

    const blowoutOut = hasStyledSweep ? side * (0.065 + 0.04 * layer) * smoothstep(0.36, 0.88, t) : 0;
    const baseTurn = targetTie ? 0.74 : (flowMode === 'out' ? 0.32 : 0.56);
    const turnRate = 1 - (1 - baseTurn) ** (ds / (0.006 * k));
    const targetDir = flowMode === 'out'
      ? unit(add(u, [opt.jitter[0], -0.18 * t + opt.jitter[1], opt.jitter[2]], 0.65))
      : unit([
        flow[0] * (1 - free) + (opt.splay * (hasStyledSweep ? 0.055 : 0.07) + blowoutOut) * free,
        flow[1] * (1 - free) - 1.0 * free,
        flow[2] * (1 - free) + (front ? (hasStyledSweep ? 0.05 : 0.07) : (hasStyledSweep ? -0.10 : -0.03)) * free,
      ]);
    d = unit([
      mix(d[0], targetDir[0], turnRate),
      mix(d[1], targetDir[1], turnRate),
      mix(d[2], targetDir[2], turnRate),
    ]);

    const pPrev = p.slice();
    let pushedSide = false;
    p[0] += d[0] * ds;
    p[1] += d[1] * ds;
    p[2] += d[2] * ds;

    // Converge smoothly into the tie band over the final 25% of a gathered scalp strand
    if (targetTie && !opt.isBaby && t > 0.70) {
      const pullTie = smoothstep(0.70, 1.0, t) * 0.42;
      const ringOff = (layer - 0.5) * 0.006 * k;
      p[0] = mix(p[0], targetTie.at[0] + side * 0.003 * k, pullTie);
      p[1] = mix(p[1], targetTie.at[1] + ringOff, pullTie);
      p[2] = mix(p[2], targetTie.at[2], pullTie);
    }

    // 1. Skull & volume offset constraint
    const e = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
    const er = len3(e), v = [e[0] / er, e[1] / er, e[2] / er];
    const up = smoothstep(-0.01, 0.075, e[1] / k);
    const besidePart = hasPart ? mix(0.40, 1, smoothstep(0, 0.062, Math.abs(q[0] - partHere))) : 1;
    const volHere = mix(vol[0], vol[1], up) * besidePart * k * (1 + (hasStyledSweep ? 0.14 : 0.06) * partArch * Math.sin(Math.PI * Math.min(1, t * 2.0)));
    const tieTapering = targetTie ? (1 - 0.65 * smoothstep(0.75, 1.0, t)) : 1;
    const rise = flowMode === 'out'
      ? smoothstep(0, 0.85, t)
      : smoothstep(0, Math.min(0.32, (0.024 * k) / Math.max(0.012, length) + 0.04), t) * tieTapering;
    const flyLift = (opt.flyOffset ?? 0) * k * Math.sin(Math.PI * Math.min(1, t * 1.15)) ** 0.7;
    const want = S.radius(v) + 0.0011 * k + volHere * layer * rise + flyLift;
    const cling = flowMode === 'out' ? 0.85 : (1 - free) * (targetTie ? 0.88 : 0.68);
    if (p[1] > L.chinY - 0.025 * k) {
      const R = er < want ? want : er + (want - er) * cling;
      p[0] = c[0] + v[0] * R;
      p[1] = c[1] + v[1] * R;
      p[2] = c[2] + v[2] * R;
    }

    // 2. Facial keep-out ellipsoid so strands never cross eyes, nose, or mouth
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

    // 2b. Behind-ear tuck on tucked side
    if (isTuckedSide && !opt.isBaby && p[1] < earRef[1] + 0.056 * k && p[1] > L.chinY - 0.035 * k) {
      const zClear = earRef[2] - (0.020 + 0.006 * layer) * k;
      if (p[2] > zClear) {
        const earLat = smoothstep(0.036 * k, 0.062 * k, Math.abs(p[0] - xMid));
        const earVert = smoothstep(earRef[1] + 0.056 * k, earRef[1] + 0.022 * k, p[1]);
        const tRamp = smoothstep(0.03, 0.18, t);
        const tuckW = earLat * earVert * tRamp;
        if (tuckW > 0.01) {
          p[2] = mix(p[2], zClear, Math.min(1, tuckW * 0.94));
          const overEar = smoothstep(earRef[1] - 0.005 * k, earRef[1] + 0.030 * k, p[1]) * smoothstep(zClear, earRef[2] + 0.012 * k, p[2]);
          p[1] += 0.004 * k * overEar * tuckW;
          const lifted = liftAboveSkull(S, L, p, 0.0025 + 0.009 * layer);
          p[0] = lifted[0]; p[1] = lifted[1]; p[2] = lifted[2];
        }
      }
    }

    // Bob inward jaw-tip tuck
    if (styleTuck && t > 0.62 && free > 0.2) {
      const w = (t - 0.62) * styleTuck * ds;
      p[0] -= Math.sign(p[0] - xMid) * w * 1.8;
      p[2] += (c[2] - p[2]) * w * 4.5;
    }

    // 3. Smooth neck, clavicle & shoulder drape
    if (wall && !targetTie && p[1] < L.chinY + 0.028 * k) {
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
          if (distSide > 0) {
            const frontOk = front || (!hasStyledSweep && p[2] > zMid + 0.006 * k);
            const sideOk = Math.abs(p[0]) > hw - 0.022 * k && (!hasStyledSweep || distSide < 0.022 * k);
            let way = frontOk && distFront <= distBack + 0.014 * k ? 'front'
              : sideOk && distSide < Math.min(distBack, distFront) ? 'side' : 'back';
            const dist = { front: distFront, side: distSide, back: distBack };
            if (exitWay && exitWay !== way && (exitWay !== 'front' || frontOk) && (exitWay !== 'side' || sideOk)
              && dist[exitWay] < dist[way] + 0.012 * k) way = exitWay;
            exitWay = way;
            const most = 1.1 * ds;
            const toward = (from, to) => from + clamp((to - from) * wBlend, -most, most);
            if (way === 'front') {
              p[2] = toward(p[2], zHi);
            } else if (way === 'side') {
              p[0] = toward(p[0], Math.sign(p[0] || side) * hw);
              pushedSide = true;
            } else {
              p[2] = toward(p[2], zLo);
            }
          }
        }
      }
    }

    {
      const mv = [p[0] - pPrev[0], p[1] - pPrev[1], p[2] - pPrev[2]], ml = len3(mv);
      if (ml > 0.15 * ds && !pushedSide && pPrev[1] < L.chinY + 0.03 * k) {
        d = unit([mix(d[0], mv[0] / ml, 0.6), mix(d[1], mv[1] / ml, 0.6), mix(d[2], mv[2] / ml, 0.6)]);
      }
      if (pushedSide && d[0] * Math.sign(p[0] || side) < 0) d = unit([0, d[1], d[2]]);
    }

    const outPt = p.slice();
    const waveAmp = (opt.wave ?? 0) * k * smoothstep(hasStyledSweep ? 0.18 : 0.22, hasStyledSweep ? 0.68 : 0.72, t)
      * (ctx.curly ? 1 : smoothstep(0.06, 0.20, length / k));
    if (waveAmp) {
      const ph = opt.phase ?? 0;
      const wf = opt.waveFreq ?? (hasStyledSweep ? 11.5 : 13.5);
      const wf2 = hasStyledSweep ? 21 : 23;
      outPt[0] += Math.sin(t * wf + ph) * waveAmp + Math.sin(t * wf2 + ph * 1.7) * waveAmp * 0.26;
      outPt[2] += Math.cos(t * (wf - 2) + ph) * waveAmp * 0.50;
    }
    densePts.push(outPt);
  }

  // Smooth the skull-riding curve and enforce strict skull clearance on every point
  const smoothPasses = targetTie ? 4 : 3;
  for (let pass = 0; pass < smoothPasses; pass++) {
    const prev = densePts.map((pt) => pt.slice());
    for (let i = 1; i < densePts.length - 1; i++) {
      if (prev[i][1] < L.chinY + 0.03 * k && !targetTie) continue;
      for (let dIdx = 0; dIdx < 3; dIdx++) {
        densePts[i][dIdx] = prev[i][dIdx] * 0.50 + (prev[i - 1][dIdx] + prev[i + 1][dIdx]) * 0.25;
      }
      const lifted = liftAboveSkull(S, L, densePts[i], 0.0011 + 0.0016 * layer);
      densePts[i][0] = lifted[0]; densePts[i][1] = lifted[1]; densePts[i][2] = lifted[2];
    }
  }

  // Non-uniform resampling: pack rows over the curved skull, evenly down hanging length
  const warpLong = flowMode === 'fall';
  const pts = [];
  for (let i = 0; i <= rows; i++) {
    const u = i / rows;
    const warped = warpLong ? (0.45 * (u ** 1.65) + 0.55 * u) : u;
    const f = warped * (densePts.length - 1);
    const j = Math.min(densePts.length - 2, Math.floor(f));
    const a = f - j;
    const p0 = densePts[j], p1 = densePts[j + 1];
    const sample = [mix(p0[0], p1[0], a), mix(p0[1], p1[1], a), mix(p0[2], p1[2], a)];
    pts.push(i === 0 ? sample : liftAboveSkull(S, L, sample, 0.0010 + 0.0012 * layer));
  }
  return pts;
}

/** Operator 6: Helical 3D curl/coil displacement along a strand's local normal/binormal frame. */
function applyHelixCurl(pts, S, L, radius, turns, phase) {
  if (!(radius > 0 && turns > 0) || pts.length < 4) return pts;
  const { c, k } = S;
  const n = pts.length - 1;
  const out = pts.map((p) => p.slice());
  for (let i = 1; i <= n; i++) {
    const t = i / n;
    const a = pts[Math.max(0, i - 1)], b = pts[Math.min(n, i + 1)];
    const tang = unit([b[0] - a[0], b[1] - a[1], b[2] - a[2]]);
    const rad = unit([pts[i][0] - c[0], Math.max(0.01, pts[i][1] - c[1]), pts[i][2] - c[2]]);
    const nrm = unit(flat(rad, tang));
    const bin = cross(tang, nrm);
    const env = smoothstep(0.0, 0.22, t);
    const ang = turns * TAU * t + phase;
    const amp = radius * k * env;
    const q = [
      pts[i][0] + (nrm[0] * Math.cos(ang) + bin[0] * Math.sin(ang)) * amp,
      pts[i][1] + (nrm[1] * Math.cos(ang) + bin[1] * Math.sin(ang)) * amp,
      pts[i][2] + (nrm[2] * Math.cos(ang) + bin[2] * Math.sin(ang)) * amp,
    ];
    out[i] = liftAboveSkull(S, L, q, 0.0012);
  }
  return out;
}

/** Trace a hanging ponytail / pigtail lock emerging from a tie anchor and draping smoothly down the back/shoulders. */
function traceTailStrand(S, L, wall, tie, angle, spread, length, tailRadius, waveAmp, rows, r) {
  const { k } = S;
  const SUB = 3, steps = rows * SUB, ds = length / steps;
  const sideAxis = unit(cross([0, 1, 0], tie.out));
  const upAxis = unit(cross(tie.out, sideAxis));
  const ring = [
    sideAxis[0] * Math.cos(angle) + upAxis[0] * Math.sin(angle),
    sideAxis[1] * Math.cos(angle) + upAxis[1] * Math.sin(angle),
    sideAxis[2] * Math.cos(angle) + upAxis[2] * Math.sin(angle),
  ];
  const p0 = [
    tie.at[0] + ring[0] * 0.0055 * k * spread,
    tie.at[1] + ring[1] * 0.0055 * k * spread,
    tie.at[2] + ring[2] * 0.0055 * k * spread,
  ];
  let d = unit([
    tie.out[0] + ring[0] * 0.28 * spread,
    tie.out[1] + 0.14 + ring[1] * 0.24 * spread,
    tie.out[2] + ring[2] * 0.28 * spread,
  ]);
  let p = p0.slice();
  const dense = [p.slice()];
  const ph = r() * TAU;
  for (let s = 1; s <= steps; s++) {
    const t = s / steps;
    const stiff = 0.84 ** (ds / (0.009 * k));
    d = unit([d[0] * stiff, d[1] * stiff - (1 - stiff) * 1.15, d[2] * stiff]);
    p = [p[0] + d[0] * ds, p[1] + d[1] * ds, p[2] + d[2] * ds];
    const bulge = spread * tailRadius * k * Math.sin(Math.PI * Math.min(1, 0.14 + t * 0.78)) ** 0.85;
    let q = [p[0] + ring[0] * bulge, p[1] + ring[1] * bulge * 0.55, p[2] + ring[2] * bulge];
    q = liftAboveSkull(S, L, q, 0.0055);
    if (wall && q[1] < L.chinY + 0.03 * k) {
      const pad = (0.008 + 0.008 * spread) * k;
      if (Math.abs(tie.at[0] - S.xMid) > 0.04 * k) {
        // Side pigtails drape over shoulders / sides cleanly
        const hw = wall.halfWidth(q[1]) + pad;
        const zBack = wall.back(q[0], q[1]) - pad;
        const zFront = wall.front(q[0], q[1]) + pad;
        if (q[2] > zBack && q[2] < zFront && Math.abs(q[0]) < hw) {
          if (Math.abs(hw - Math.abs(q[0])) < Math.abs(q[2] - zBack)) q[0] = Math.sign(tie.at[0]) * hw;
          else q[2] = zBack;
        }
      } else {
        q[2] = Math.min(q[2], wall.back(q[0], q[1]) - pad);
      }
    }
    if (waveAmp > 0) {
      const wa = waveAmp * k * smoothstep(0.15, 0.75, t);
      q[0] += Math.sin(t * 10.5 + ph) * wa;
      q[2] += Math.cos(t * 8.5 + ph) * wa * 0.45;
    }
    dense.push(q);
  }
  const pts = [];
  for (let i = 0; i <= rows; i++) {
    const f = (i / rows) * (dense.length - 1);
    const j = Math.min(dense.length - 2, Math.floor(f)), a = f - j;
    pts.push([mix(dense[j][0], dense[j + 1][0], a), mix(dense[j][1], dense[j + 1][1], a), mix(dense[j][2], dense[j + 1][2], a)]);
  }
  return pts;
}

/** Trace a smooth coiled bun strand wrapping around the bun center `m = tie.at + tie.out * R * 0.54`. */
function traceBunStrand(S, L, tie, bunRadius, rows, r) {
  const { k } = S;
  const R = bunRadius * k;
  const m = add(tie.at, tie.out, R * 0.54);
  const axis = tie.out;
  const a = unit(cross(axis, [0.25, 1, 0]));
  const b = unit(cross(axis, a));
  const z0 = (r() * 2 - 1) * 0.78;
  const th0 = r() * TAU;
  const span = 1.05 + 0.85 * r();
  const tilt = (r() - 0.5) * 0.55;
  const rad = R * (0.78 + 0.24 * r());
  const pts = [];
  for (let j = 0; j <= rows; j++) {
    const u = j / rows;
    const w = th0 + span * u;
    const zz = clamp(z0 + tilt * u, -0.92, 0.92);
    const q = Math.sqrt(Math.max(0.04, 1 - zz * zz));
    const pt = [
      m[0] + axis[0] * zz * rad * 0.68 + (a[0] * Math.cos(w) + b[0] * Math.sin(w)) * q * rad,
      m[1] + axis[1] * zz * rad * 0.68 + (a[1] * Math.cos(w) + b[1] * Math.sin(w)) * q * rad,
      m[2] + axis[2] * zz * rad * 0.68 + (a[2] * Math.cos(w) + b[2] * Math.sin(w)) * q * rad,
    ];
    pts.push(liftAboveSkull(S, L, pt, 0.0022));
  }
  return { pts, center: m };
}

/** Trace a wrapped hair-tie band loop around a tie base. */
function traceTieBand(S, L, tie, bandRadius, rows, turnOffset) {
  const R = bandRadius * S.k;
  const axis = tie.out;
  const a = unit(cross(axis, [0.2, 1, 0]));
  const b = unit(cross(axis, a));
  const c0 = add(tie.at, axis, 0.003 * S.k);
  const pts = [];
  for (let j = 0; j <= rows; j++) {
    const ang = turnOffset + (j / rows) * Math.PI * 1.35;
    const pt = [
      c0[0] + (a[0] * Math.cos(ang) + b[0] * Math.sin(ang)) * R,
      c0[1] + (a[1] * Math.cos(ang) + b[1] * Math.sin(ang)) * R,
      c0[2] + (a[2] * Math.cos(ang) + b[2] * Math.sin(ang)) * R,
    ];
    pts.push(liftAboveSkull(S, L, pt, 0.0018));
  }
  return pts;
}

/**
 * Compile a declarative style specification onto `character`, producing:
 *   - `guides`: first-class simulation guide rods (uniform arc-length polylines, per-guide stiffness,
 *     held mask, group id, and curl parameters)
 *   - `mainRibbons` & `fineRibbons`: ribbon curves + appearance attributes + guide-group tag
 *   - `ties`: resolved 3D tie anchors in rest space
 */
export function compileHairGroom(character, customSpec = null) {
  const { host, params } = character;
  if (!host?.head) return null;
  const styleKey = params.hair?.style ?? 'long';
  const spec = resolveHairStyleSpec(styleKey, customSpec ?? params.hair?.groomSpec ?? null);
  if (!spec.operators || spec.scalp?.bald) {
    return { spec, empty: true, guides: null, mainRibbons: [], fineRibbons: [], ties: [] };
  }

  const L = host.landmarks;
  const female = params.sex === 'female';
  const S = buildSkullField(host, !!spec.ears);
  const { c, k, xMid } = S;
  const ops = spec.operators;
  const r = rng(((params.seed || 1) * 2654435761 + 313) >>> 0 || 17);

  const flowMode = ops.flow.mode;
  const needsWall = flowMode === 'fall' || !!ops.tail;
  const wall = needsWall ? buildBodyWall(character) : null;

  const hasPart = spec.scalp.part !== undefined && spec.scalp.part !== null;
  const partAtZ = (z) => partLineAt(L, k, params.seed, z, spec.scalp.part ?? 0.014);
  const earTuck = params.hair?.earTuck ?? null;

  // Resolve 3D tie anchors on skull surface
  const ties = (ops.ties || []).map((tSpec, idx) => {
    const dir = unit(tSpec.pos);
    const R = S.radius(dir) + (ops.volume.top * 0.55 + 0.0045) * k;
    return {
      index: idx,
      dir,
      radius: R,
      at: add(c, dir, R),
      out: unit([dir[0], dir[1] * 0.38 + 0.08, dir[2]]),
      bandRadius: tSpec.bandRadius ?? 0.013,
      bandWidth: tSpec.bandWidth ?? 0.008,
    };
  });

  const vol = earTuck && flowMode === 'fall'
    ? [ops.volume.sides * 1.25, ops.volume.top * 1.25]
    : [ops.volume.sides, ops.volume.top];
  const traits = hairlineTraits(params.seed ?? 1, female);
  const line = (pt) => realisticHairlineField(spec.scalp, pt[0], pt[1], pt[2], L, k, female, traits);
  const curly = ops.curl.radius > 0 && ops.curl.turns > 0;
  const ctx = {
    S, L, wall, partAtZ, flowMode, vol, earTuck, hasPart, ties, curly,
    styleTuck: ops.flow.tuck ?? 0,
  };

  const density = character.hairDensity ?? 1;
  const stature = (params.height || 1.66) / 1.7;
  const lengthAt = (root) => {
    const up = smoothstep(-0.02, 0.075, (root[1] - c[1]) / k);
    // curls and short forward-swept crops taper neatly at the forehead hairline so stray locks never spike over the brow
    const frontOfEar = root[2] > (L.earL[2] + L.earR[2]) * 0.5;
    const atFace = curly && frontOfEar ? mix(0.42, 1, smoothstep(0.2, 3.2, line(root)))
      : (flowMode === 'crown' && frontOfEar ? mix(0.36, 1, smoothstep(0.15, 2.4, line(root))) : 1);
    const raw = mix(ops.length.sides, ops.length.top, up) * atFace;
    return raw * (ops.length.hangs ? 0.5 * k + 0.5 * stature : k);
  };

  const rows = earTuck && flowMode === 'fall' ? Math.max(20, ops.ribbon.rows) : ops.ribbon.rows;
  const mainRibbons = [];
  const fineRibbons = [];
  const guideList = []; // { root, pts, front, phase, group, stiff, heldFrac, curlRadius, curlTurns }

  // -------------------------------------------------------------------------
  // 1. Master Scalp Guide Rods (Group 0)
  // -------------------------------------------------------------------------
  // Guides are not seen, so they stand on the hairline all people share: how hair moves does not hang on a person's own hairline
  const guideRoots = sampleScalpRoots(host, ops.clump.guides, (pt) => {
    const hl = realisticHairlineField(spec.scalp, pt[0], pt[1], pt[2], L, k, female);
    const partGap = Math.abs(pt[0] - partAtZ(pt[2]));
    if (hasPart && partGap < 0.0022 * k && pt[1] > L.eyeY + 0.04 * k && pt[2] > L.center[2] - 0.035 * k) return -1;
    return hl - 0.10;
  }, r, 0.35);

  for (const [root, nrm] of guideRoots) {
    const qz = (root[2] - c[2]) / k;
    const gSide = root[0] >= partAtZ(root[2]) ? 1 : -1;
    const tucked = (earTuck === 'left' && gSide > 0) || (earTuck === 'right' && gSide < 0) || earTuck === 'both';
    const frontProb = earTuck ? 0.0 : (ops.flow.frontProb ?? 0);
    const isFront = !tucked && frontProb > 0 && qz > -0.022 && Math.abs(root[0] - xMid) > 0.042 * k && r() < frontProb;
    const phase = r() * TAU;
    let pts = traceScalpStrand(ctx, root, nrm, {
      length: lengthAt(root) * (0.88 + 0.22 * r()),
      layer: 0.45 + 0.35 * r(),
      lift: mix(ops.volume.lift[0], ops.volume.lift[1], 0.5 + 0.4 * r()),
      jitter: [(r() - 0.5) * ops.flow.messy * 0.6, (r() - 0.5) * ops.flow.messy * 0.4, (r() - 0.5) * ops.flow.messy * 0.6],
      front: isFront,
      splay: (r() - 0.5) * ops.flow.splay * (earTuck ? 0.6 : 0.85),
      wave: ops.wave.amp * (earTuck ? 0.55 + 0.25 * r() : 0.8 + 0.45 * r()),
      waveFreq: ops.wave.freq,
      phase,
      rows,
    });
    if (curly) pts = applyHelixCurl(pts, S, L, ops.curl.radius, ops.curl.turns, phase);
    guideList.push({
      root,
      pts,
      front: isFront,
      phase,
      group: 0,
      stiff: flowMode === 'tie' ? 6.0 : (ops.length.hangs ? 1.0 : 2.5),
      heldFrac: flowMode === 'tie' ? 1.0 : (ops.length.hangs ? -1 : 0.65),
      curlRadius: ops.curl.radius * k,
      curlTurns: ops.curl.turns,
    });
  }

  const scalpGuides = guideList.filter((g) => g.group === 0);
  const nearestScalpGuide = (root) => {
    let best = null, bestD = Infinity;
    const s0 = root[0] >= partAtZ(root[2]) ? 1 : -1;
    for (const gd of scalpGuides) {
      if (hasPart && (gd.root[0] >= partAtZ(gd.root[2]) ? 1 : -1) !== s0) continue;
      const d = (gd.root[0] - root[0]) ** 2 + (gd.root[1] - root[1]) ** 2 + (gd.root[2] - root[2]) ** 2;
      if (d < bestD) { bestD = d; best = gd; }
    }
    return best ?? scalpGuides[0] ?? null;
  };

  // -------------------------------------------------------------------------
  // 2. Scalp Main Volume Clumped Locks + Crown Fill + Part Curtain + Fringe
  // -------------------------------------------------------------------------
  const earZ = 0.5 * (L.earL[2] + L.earR[2]);
  const mainCount = Math.round(ops.scatter.mainCount * density);
  const mainRoots = sampleScalpRoots(host, mainCount, (pt) => {
    const hl = line(pt);
    const partGap = Math.abs(pt[0] - partAtZ(pt[2]));
    if (hasPart && partGap < 0.0013 * k && pt[1] > L.eyeY + 0.044 * k && pt[2] > L.center[2] - 0.04 * k) return -1;
    // On pulled-back tie styles, keep dense main cards seated cleanly inside the feathered hairline transition so stray tips never spike onto the forehead.
    return flowMode === 'tie' && pt[2] > earZ - 0.005 * k ? hl - 0.16 : hl;
  }, r, ops.scatter.edgeAccept ?? 0.62);

  // Extra crown-whorl rosette fill so short styles (`crop`, `quiff`, `pixie`, `curly`, `tie`) never expose bare crown triangles
  const crownCount = Math.round((ops.scatter.crownFill ?? 0) * density);
  const crownRoots = sampleScalpRoots(host, crownCount, (pt) => {
    const hl = line(pt);
    if (hl < 0.6) return -1;
    const partGap = Math.abs(pt[0] - partAtZ(pt[2]));
    if (hasPart && partGap < 0.0024 * k) return -1;
    const dCrown = Math.hypot((pt[0] - xMid) / k, (pt[1] - (L.eyeY + 0.088 * k)) / k, (pt[2] - (L.center[2] - 0.048 * k)) / k);
    return dCrown < 0.072 ? (1.4 - dCrown * 15) : -1;
  }, r, 0.85);

  // What lies on top is seen lock by lock, so there one wide card becomes a few narrow ones beside each other. Below, wide
  // cards close the gaps.
  const split = Math.max(1, Math.round(ops.ribbon.split ?? 2));
  const lockRoots = [];
  for (const [root, nrm, dens] of [...mainRoots, ...crownRoots]) {
    const up = smoothstep(-0.02, 0.085, (root[1] - c[1]) / k);
    const layer = clamp((0.12 + 0.80 * up * (0.40 + 0.60 * r())) * (0.55 + 0.45 * Math.min(1, dens / 1.6)), 0.05, 0.96);
    const nearFrontHairline = root[2] > earZ - 0.005 * k && dens < (earTuck ? 0.95 : (flowMode === 'tie' ? 0.45 : 0.72));
    const hairlineZone = !earTuck && root[2] > earZ - 0.01 * k && dens < (flowMode === 'tie' ? 1.05 : 1.2);
    const isUnderVolume = layer < (earTuck ? 0.48 : 0.46) && !nearFrontHairline;
    const n = isUnderVolume && !hairlineZone ? 1 : split;
    const across = unit(cross(nrm, [0.3, 0.2, 1]));
    for (let j = 0; j < n; j++) {
      const off = n > 1 ? ((j + 0.5) / n - 0.5 + (r() - 0.5) * 0.4) * ops.ribbon.outerWidth * k : 0;
      const at = off ? liftAboveSkull(S, L, add(root, across, off), 0) : root;
      lockRoots.push({ root: at, nrm, dens, up, layer: clamp(layer + (n > 1 ? (r() - 0.5) * 0.10 : 0), 0.05, 0.96), nearFrontHairline, hairlineZone, isUnderVolume, slim: n > 1 ? 1.12 / n : 1 });
    }
  }
  for (const { root, nrm, dens, up, layer, nearFrontHairline, hairlineZone, isUnderVolume, slim } of lockRoots) {
    const gd = nearestScalpGuide(root);
    const edgeFactor = clamp(0.55 + dens * 0.35, 0.58, 1.0);
    const lenScale = mix(ops.length.minScale, ops.length.maxScale, r() ** 0.85)
      * (ops.length.hangs ? 0.80 + 0.20 * edgeFactor : edgeFactor);
    const phase = (gd ? gd.phase : 0) + (r() - 0.5) * 0.85;
    let pts = traceScalpStrand(ctx, root, nrm, {
      length: lengthAt(root) * lenScale,
      layer,
      lift: mix(ops.volume.lift[0], ops.volume.lift[1], up),
      jitter: [(r() - 0.5) * ops.flow.messy, (r() - 0.5) * ops.flow.messy * 0.7, (r() - 0.5) * ops.flow.messy],
      front: gd ? gd.front : false,
      splay: (r() - 0.5) * ops.flow.splay * (earTuck ? 0.75 : 1.0),
      wave: ops.wave.amp * (earTuck ? 0.55 + 0.40 * r() : 0.75 + 0.60 * r()),
      waveFreq: ops.wave.freq,
      phase,
      rows,
    });

    if (gd && gd.pts.length === pts.length && !curly) {
      const pullStrength = (ops.clump.pull * (0.7 + 0.6 * r())) * Math.exp(-len3(add(root, gd.root, -1)) / (0.028 * k));
      for (let i = 1; i < pts.length; i++) {
        const t = i / (pts.length - 1);
        const clumpEnv = Math.sin(Math.PI * Math.min(1, t * 1.15)) * (1 - ops.clump.tipBreakup * smoothstep(0.62, 1.0, t));
        const w = pullStrength * clumpEnv;
        pts[i] = liftAboveSkull(S, L, [
          mix(pts[i][0], gd.pts[i][0], w),
          mix(pts[i][1], gd.pts[i][1], w * 0.6),
          mix(pts[i][2], gd.pts[i][2], w),
        ], 0.0010);
      }
    }
    if (curly) pts = applyHelixCurl(pts, S, L, ops.curl.radius * (0.85 + 0.3 * r()), ops.curl.turns, phase);

    const col = ops.curl.coil ? (isUnderVolume ? 0 : 1)
      : isUnderVolume ? 0 : (hairlineZone ? (flowMode === 'tie' ? (r() < 0.42 ? 1 : 2) : (r() < 0.55 ? 2 : 1)) : nearFrontHairline && dens < 0.6 ? 2 : (r() < 0.74 ? 1 : 2));
    const rawW = (isUnderVolume ? ops.ribbon.underWidth : ops.ribbon.outerWidth) * (earTuck && flowMode === 'fall' ? 1.16 : 1.0);
    const baseW = rawW * slim * k * (hairlineZone ? (flowMode === 'tie' ? 0.64 : 0.52) : nearFrontHairline && dens < 0.6 ? 0.62 : 1.0);
    const faceFrameBoost = root[2] > earZ - 0.01 * k ? 0.10 : 0.0;
    mainRibbons.push({
      pts,
      group: 0,
      width: baseW * (0.76 + 0.48 * r()) * (0.68 + 0.32 * Math.min(1, dens)),
      col,
      shade: earTuck ? 0.84 + 0.24 * r() : 0.88 + 0.18 * r(),
      layer,
      roll: (r() - 0.5) * (curly ? 0.85 : isUnderVolume ? 0.12 : (earTuck ? 0.24 : 0.14)),
      twist: (r() - 0.5) * (curly ? 1.2 : 0.45),
      taper: isUnderVolume ? Math.min(0.66, ops.ribbon.taper) : ops.ribbon.taper,
      rootAO: earTuck ? (nearFrontHairline ? 0.88 : (dens < 0.65 ? 0.82 : 0.62)) : (dens < 0.65 ? 0.80 : 0.54),
      hlStart: clamp(0.42 - 0.12 * layer - faceFrameBoost * 0.25 + (r() - 0.5) * 0.12, 0.26, 0.56),
      hlAmp: clamp(0.28 + 0.58 * layer + faceFrameBoost + (r() - 0.5) * 0.14, 0.20, 0.96),
      rootSoft: hairlineZone ? (flowMode === 'tie' ? (0.008 + 0.004 * r()) : (0.007 + 0.003 * r())) * k : 0,
    });
  }

  // Dedicated dense part-curtain ribbons along parted styles (`long`, `bob`, `sidepart`, `pigtails`)
  if (hasPart && (ops.scatter.partCurtain ?? 0) > 0) {
    const zFront = L.center[2] + 0.085 * k;
    const zBack = L.center[2] - 0.068 * k;
    const nPart = Math.round(ops.scatter.partCurtain * Math.sqrt(density));
    for (const side of [-1, 1]) {
      for (let i = 0; i < nPart; i++) {
        const u = (i + 0.25 + 0.5 * r()) / nPart;
        const z = mix(zFront, zBack, u);
        const halfGap = mix(0.0010, 0.0004, smoothstep(0.55, 1.0, u)) * k;
        const x = partAtZ(z) + side * (halfGap + 0.0008 * k * r());
        const dx = x - c[0], dz = z - c[2];
        const yGuess = c[1] + Math.sqrt(Math.max(0.0004, (0.095 * k) ** 2 - dx * dx - dz * dz));
        const dir = unit([x - c[0], yGuess - c[1], z - c[2]]);
        const R = S.radius(dir);
        const root = [c[0] + dir[0] * R, c[1] + dir[1] * R, c[2] + dir[2] * R];
        if (line(root) < 0.08) continue;
        const gd = nearestScalpGuide(root);
        const layer = 0.72 + 0.24 * r();
        const pts = traceScalpStrand(ctx, root, dir, {
          length: lengthAt(root) * (0.84 + 0.22 * r()),
          layer,
          lift: 0.16 + 0.14 * r(),
          jitter: [(r() - 0.5) * 0.03, (r() - 0.5) * 0.02, (r() - 0.5) * 0.03],
          front: gd ? gd.front : false,
          splay: (r() - 0.5) * 0.55,
          wave: ops.wave.amp * (0.45 + 0.35 * r()),
          waveFreq: ops.wave.freq,
          phase: (gd ? gd.phase : 0) + (r() - 0.5) * 0.45,
          rows,
        });
        const faceFrameBoost = root[2] > earZ - 0.01 * k ? 0.08 : 0;
        mainRibbons.push({
          pts,
          group: 0,
          width: (earTuck ? 0.0108 : 0.0074) * k * (0.86 + 0.28 * r()),
          col: i % 3 === 0 ? 0 : 1,
          shade: 0.90 + 0.14 * r(),
          layer,
          roll: (r() - 0.5) * 0.12,
          twist: (r() - 0.5) * 0.22,
          taper: Math.min(0.76, ops.ribbon.taper),
          rootAO: 0.78,
          hlStart: clamp(0.36 + (r() - 0.5) * 0.10, 0.26, 0.50),
          hlAmp: clamp(0.50 + faceFrameBoost + 0.30 * r(), 0.35, 0.90),
          rootSoft: 0,
        });
      }
    }
  }

  // Soft-rooted frontal hairline fringe
  if (!earTuck && (ops.scatter.fringeCount ?? 0) > 0) {
    const isCropMode = flowMode === 'crown';
    const isTieMode = flowMode === 'tie';
    const edgeRoots = sampleScalpRoots(host, Math.round((isTieMode ? 2.4 : 2.2) * ops.scatter.fringeCount * density), (pt) => {
      if (pt[2] < earZ - 0.01 * k) return -1;
      const hl = line(pt);
      return hl > (isCropMode ? 0.30 : (isTieMode ? 0.18 : 0.05)) && hl < (isTieMode ? 0.80 : 0.85) ? 1 : -1;
    }, r, 1);
    for (const [root, nrm] of edgeRoots) {
      const gd = nearestScalpGuide(root);
      const layer = 0.55 + 0.3 * r();
      const phase = (gd ? gd.phase : 0) + (r() - 0.5) * 0.9;
      let pts = traceScalpStrand(ctx, root, nrm, {
        length: lengthAt(root) * (isCropMode ? 0.36 + 0.18 * r() : 0.72 + 0.32 * r()),
        layer,
        lift: 0.10 + 0.10 * r(),
        jitter: [(r() - 0.5) * 0.08, (r() - 0.5) * 0.05, (r() - 0.5) * 0.08],
        front: gd ? gd.front : false,
        splay: (r() - 0.5) * Math.min(1.2, ops.flow.splay),
        wave: ops.wave.amp * (0.6 + 0.5 * r()),
        waveFreq: ops.wave.freq,
        phase,
        rows,
      });
      if (curly) pts = applyHelixCurl(pts, S, L, ops.curl.radius * 0.8, ops.curl.turns, phase);
      mainRibbons.push({
        pts,
        group: 0,
        width: (isCropMode ? 0.0028 : (isTieMode ? 0.0031 : 0.0020)) * k * (0.72 + 0.54 * r()),
        col: isCropMode ? (r() < 0.50 ? 1 : 2) : (isTieMode ? (r() < 0.36 ? 1 : 2) : (r() < 0.65 ? 2 : 1)),
        shade: 0.86 + 0.20 * r(),
        layer,
        roll: (r() - 0.5) * 0.20,
        twist: (r() - 0.5) * 0.40,
        taper: isCropMode ? Math.min(0.48, ops.ribbon.taper) : ops.ribbon.taper,
        rootAO: isTieMode ? 0.84 : 0.85,
        hlStart: 0.34 + 0.10 * r(),
        hlAmp: 0.60 + 0.30 * r(),
        rootSoft: (isCropMode ? 0.006 : (isTieMode ? (0.009 + 0.004 * r()) : 0.008)) * k,
      });
    }
  }

  // -------------------------------------------------------------------------
  // 3. Scalp Outer Detail Sheen Locks, Baby Hairs & Loose Flyaways
  // -------------------------------------------------------------------------
  const sheenRoots = sampleScalpRoots(host, Math.round(ops.scatter.sheenCount * density), (pt) => {
    const hl = line(pt);
    const partGap = Math.abs(pt[0] - partAtZ(pt[2]));
    if (hasPart && partGap < 0.0016 * k && pt[1] > L.eyeY + 0.04 * k) return -1;
    const topBias = smoothstep(L.eyeY - 0.01 * k, L.top, pt[1]);
    return hl > (earTuck ? 0.14 : 0.08) ? hl * (0.35 + 0.95 * topBias) : -1;
  }, r, 0.42);

  for (const [root, nrm] of sheenRoots) {
    const gd = nearestScalpGuide(root);
    const layer = 0.78 + 0.22 * r();
    const phase = (gd ? gd.phase : 0) + (r() - 0.5) * 1.0;
    let pts = traceScalpStrand(ctx, root, nrm, {
      length: lengthAt(root) * (0.70 + 0.38 * r()),
      layer,
      lift: mix(ops.volume.lift[0], ops.volume.lift[1], 0.7 + 0.3 * r()),
      jitter: [(r() - 0.5) * ops.flow.messy * 1.1, (r() - 0.5) * ops.flow.messy * 0.8, (r() - 0.5) * ops.flow.messy * 1.1],
      front: gd ? gd.front : false,
      splay: (r() - 0.5) * ops.flow.splay,
      wave: ops.wave.amp * (0.75 + 0.55 * r()),
      waveFreq: ops.wave.freq,
      phase,
      rows,
    });
    if (curly) pts = applyHelixCurl(pts, S, L, ops.curl.radius, ops.curl.turns, phase);
    fineRibbons.push({
      pts,
      group: 0,
      width: (earTuck ? 0.0036 : 0.0031) * k * (0.65 + 0.60 * r()),
      col: r() < 0.58 ? 1 : 2,
      shade: 0.88 + 0.26 * r(),
      layer,
      roll: (r() - 0.5) * 0.55,
      twist: (r() - 0.5) * 0.65,
      taper: Math.max(0.75, ops.ribbon.taper),
      rootAO: 0.68,
      hlStart: 0.28 + 0.18 * r(),
      hlAmp: 0.68 + 0.28 * r(),
      rootSoft: 0,
    });
  }

  // Baby hairs along frontal-temporal hairline
  const babyRoots = sampleScalpRoots(host, Math.round(ops.scatter.babyCount * density), (pt) => {
    if (pt[2] < L.earL[2] + (flowMode === 'tie' ? 0.012 : -0.008) * k || pt[1] < L.eyeY + (flowMode === 'tie' ? 0.005 : -0.022) * k) return -1;
    const hl = line(pt);
    if (earTuck || flowMode === 'tie') {
      if (hl < -0.03 || hl > 0.52) return -1;
      return 1.2 - Math.abs(hl - 0.22) * 1.8;
    }
    if (hl < -0.22 || hl > 0.58) return -1;
    return 1.2 - Math.abs(hl - 0.16) * 1.8;
  }, r, 0.55);

  for (const [root, nrm] of babyRoots) {
    const babyLen = Math.min(lengthAt(root) * 0.8, (flowMode === 'tie' ? (0.006 + 0.010 * (r() ** 1.2)) : (0.010 + 0.020 * (r() ** 1.2))) * k);
    const pts = traceScalpStrand(ctx, root, nrm, {
      length: babyLen,
      layer: 0.35 + 0.35 * r(),
      lift: 0.10 + 0.16 * r(),
      jitter: [(r() - 0.5) * 0.20, (r() - 0.5) * 0.14, (r() - 0.5) * 0.18],
      front: false,
      isBaby: true,
      splay: (r() - 0.5) * 0.9,
      wave: 0.0014,
      phase: r() * TAU,
      rows: 6,
    });
    fineRibbons.push({
      pts,
      group: 0,
      width: (flowMode === 'tie' ? 0.00055 : 0.0008) * k * (0.65 + 0.55 * r()),
      col: flowMode === 'tie' ? 3 : (r() < 0.5 ? 2 : 3),
      shade: 0.98 + 0.24 * r(),
      layer: 0.66,
      roll: (r() - 0.5) * 0.35,
      twist: 0,
      taper: 0.90,
      rootAO: 0.88,
      hlStart: 0.60,
      hlAmp: 0.22,
      rootSoft: 0,
    });
  }

  // Loose 3D Flyaways (kept away from part corridor)
  const flyRoots = sampleScalpRoots(host, Math.round(ops.scatter.flyCount * density), (pt) => {
    const hl = line(pt);
    if (hl < 0.55) return -1;
    if (hasPart && Math.abs(pt[0] - partAtZ(pt[2])) < 0.012 * k) return -1;
    const nearCrown = smoothstep(L.eyeY + 0.01 * k, L.top, pt[1]);
    return 0.35 + 0.95 * nearCrown;
  }, r, 0.45);

  for (const [root, nrm] of flyRoots) {
    const gd = nearestScalpGuide(root);
    const phase = r() * TAU;
    let pts = traceScalpStrand(ctx, root, nrm, {
      length: lengthAt(root) * (0.38 + 0.62 * r()),
      layer: 1.0,
      flyOffset: 0.0012 + 0.0028 * (r() ** 1.1),
      lift: 0.25 + 0.32 * r(),
      jitter: [(r() - 0.5) * 0.16, (r() - 0.5) * 0.12, (r() - 0.5) * 0.16],
      front: gd ? gd.front : false,
      splay: (r() - 0.5) * Math.min(2.2, ops.flow.splay * 1.4),
      wave: (ops.wave.amp || 0.004) * (0.8 + 0.6 * r()),
      waveFreq: ops.wave.freq,
      phase,
      rows: Math.max(6, Math.min(12, rows - 4)),
    });
    if (curly) pts = applyHelixCurl(pts, S, L, ops.curl.radius * 1.1, ops.curl.turns, phase);
    fineRibbons.push({
      pts,
      group: 0,
      width: 0.0011 * k * (0.7 + 0.6 * r()),
      col: 3,
      shade: 0.94 + 0.22 * r(),
      layer: 1.0,
      roll: (r() - 0.5) * 1.1,
      twist: (r() - 0.5) * 0.9,
      taper: 0.92,
      rootAO: 0.80,
      hlStart: 0.30 + 0.16 * r(),
      hlAmp: 0.72,
      rootSoft: 0,
    });
  }

  // -------------------------------------------------------------------------
  // 4. Tie Band + Hanging Ponytail / Pigtails (`ops.tail`) or Coiled Bun (`ops.bun`)
  // -------------------------------------------------------------------------
  let nextGroup = 1;
  for (const tie of ties) {
    // Wrapped hairband of dark hair locks around the tie base
    for (let bIdx = 0; bIdx < 10; bIdx++) {
      const bandPts = traceTieBand(S, L, tie, tie.bandRadius * (0.94 + 0.10 * r()), 10, (bIdx / 10) * TAU);
      mainRibbons.push({
        pts: bandPts,
        group: 0,
        width: tie.bandWidth * k * (0.85 + 0.3 * r()),
        col: 0,
        shade: 0.66 + 0.14 * r(),
        layer: 0.55,
        roll: 0,
        twist: 0,
        taper: 0.25,
        rootAO: 0.85,
        hlStart: 0.8,
        hlAmp: 0.1,
        rootSoft: 0,
        rigidHead: true,
      });
    }

    if (ops.tail) {
      const grp = nextGroup++;
      const T = ops.tail;
      const L0 = T.len * (0.5 * k + 0.5 * stature);
      const tailGuides = [];
      for (let gIdx = 0; gIdx < T.guides; gIdx++) {
        const ang = (gIdx / T.guides) * TAU + (r() - 0.5) * 0.25;
        const spread = 0.22 + 0.72 * Math.sqrt(((gIdx * 0.618034) % 1));
        const pts = traceTailStrand(S, L, wall, tie, ang, spread, L0 * (0.86 + 0.22 * r()), T.radius, T.wave, T.rows, r);
        const gd = {
          root: pts[0],
          pts,
          angle: ang,
          spread,
          group: grp,
          stiff: 1.05,
          heldFrac: 0.0, // free swinging tail beyond its 2 pinned tie-anchor points!
          curlRadius: 0,
          curlTurns: 0,
        };
        guideList.push(gd);
        tailGuides.push(gd);
      }

      const nStrands = Math.round(T.strands * density);
      for (let i = 0; i < nStrands; i++) {
        const ang = r() * TAU;
        const spread = Math.sqrt(r());
        const pts = traceTailStrand(S, L, wall, tie, ang, spread, L0 * (0.74 + 0.34 * r()), T.radius, T.wave, T.rows, r);
        // Clump gently toward nearest tail guide
        let bestG = tailGuides[0], bestD = Infinity;
        for (const tg of tailGuides) {
          const d = (pts[3][0] - tg.pts[3][0]) ** 2 + (pts[3][2] - tg.pts[3][2]) ** 2;
          if (d < bestD) { bestD = d; bestG = tg; }
        }
        if (bestG && bestG.pts.length === pts.length) {
          const pull = 0.32 + 0.28 * r();
          for (let j = 2; j < pts.length; j++) {
            const u = j / (pts.length - 1);
            const w = pull * Math.sin(Math.PI * Math.min(1, u * 1.1)) * (1 - 0.55 * smoothstep(0.65, 1, u));
            pts[j] = liftAboveSkull(S, L, [
              mix(pts[j][0], bestG.pts[j][0], w),
              mix(pts[j][1], bestG.pts[j][1], w * 0.5),
              mix(pts[j][2], bestG.pts[j][2], w),
            ], 0.004);
          }
        }
        const isInner = spread < 0.62;
        mainRibbons.push({
          pts,
          group: grp,
          width: (isInner ? 0.0135 : 0.0102) * k * (0.78 + 0.46 * r()),
          col: isInner ? 0 : (r() < 0.72 ? 1 : 2),
          shade: (0.76 + 0.24 * spread) * (0.88 + 0.20 * r()),
          layer: clamp(0.30 + 0.68 * spread, 0.2, 0.98),
          roll: (r() - 0.5) * 0.38,
          twist: (r() - 0.5) * 0.45,
          taper: isInner ? 0.64 : 0.82,
          rootAO: 0.72,
          hlStart: 0.22 + 0.16 * r(),
          hlAmp: 0.55 + 0.38 * spread,
          rootSoft: 0,
          outCenter: [tie.at[0], pts[0][1], tie.at[2] + tie.out[2] * 0.025 * k],
        });
      }

      const nSheen = Math.round((T.sheen ?? 100) * density);
      for (let i = 0; i < nSheen; i++) {
        const ang = r() * TAU;
        const spread = 0.65 + 0.38 * r();
        const pts = traceTailStrand(S, L, wall, tie, ang, spread, L0 * (0.70 + 0.36 * r()), T.radius, T.wave * 1.15, T.rows, r);
        fineRibbons.push({
          pts,
          group: grp,
          width: (i % 5 === 0 ? 0.0013 : 0.0032) * k * (0.7 + 0.55 * r()),
          col: i % 5 === 0 ? 3 : (r() < 0.6 ? 1 : 2),
          shade: 0.90 + 0.24 * r(),
          layer: 0.88 + 0.12 * r(),
          roll: (r() - 0.5) * 0.65,
          twist: (r() - 0.5) * 0.7,
          taper: 0.88,
          rootAO: 0.78,
          hlStart: 0.20 + 0.15 * r(),
          hlAmp: 0.75 + 0.22 * r(),
          rootSoft: 0,
          outCenter: [tie.at[0], pts[0][1], tie.at[2] + tie.out[2] * 0.025 * k],
        });
      }
    }

    if (ops.bun) {
      const grp = nextGroup++;
      const B = ops.bun;
      for (let gIdx = 0; gIdx < B.guides; gIdx++) {
        const { pts } = traceBunStrand(S, L, tie, B.radius, B.rows, r);
        guideList.push({
          root: pts[0],
          pts,
          group: grp,
          stiff: 10.0,
          heldFrac: 1.0, // coiled bun moves cohesively with the head with subtle elastic cushion
          curlRadius: 0,
          curlTurns: 0,
        });
      }
      const nBun = Math.round(B.strands * density);
      for (let i = 0; i < nBun; i++) {
        const { pts, center } = traceBunStrand(S, L, tie, B.radius, B.rows, r);
        mainRibbons.push({
          pts,
          group: grp,
          width: 0.0112 * k * (0.82 + 0.38 * r()),
          col: i < nBun * 0.55 ? 0 : (r() < 0.78 ? 1 : 2),
          shade: 0.84 + 0.24 * r(),
          layer: 0.45 + 0.50 * (i / nBun),
          roll: (r() - 0.5) * 0.22,
          twist: (r() - 0.5) * 0.25,
          taper: 0.45,
          rootAO: 0.82,
          hlStart: 0.18 + 0.20 * r(),
          hlAmp: 0.45 + 0.40 * r(),
          rootSoft: 0,
          rigidHead: true,
          outCenter: center,
        });
      }
      const nBunSheen = Math.round((B.sheen ?? 90) * density);
      for (let i = 0; i < nBunSheen; i++) {
        const { pts, center } = traceBunStrand(S, L, tie, B.radius * 1.03, B.rows, r);
        fineRibbons.push({
          pts,
          group: grp,
          width: 0.0028 * k * (0.7 + 0.5 * r()),
          col: r() < 0.7 ? 1 : 2,
          shade: 0.90 + 0.22 * r(),
          layer: 0.85 + 0.15 * r(),
          roll: (r() - 0.5) * 0.45,
          twist: (r() - 0.5) * 0.4,
          taper: 0.78,
          rootAO: 0.86,
          hlStart: 0.15 + 0.20 * r(),
          hlAmp: 0.65 + 0.30 * r(),
          rootSoft: 0,
          rigidHead: true,
          outCenter: center,
        });
      }
    }
  }

  // -------------------------------------------------------------------------
  // 5. Pack First-Class Guide Rod Set (uniform arc-length points per guide)
  // -------------------------------------------------------------------------
  let longest = 0.04;
  for (const gd of guideList) {
    let l = 0;
    for (let i = 1; i < gd.pts.length; i++) {
      l += Math.hypot(gd.pts[i][0] - gd.pts[i - 1][0], gd.pts[i][1] - gd.pts[i - 1][1], gd.pts[i][2] - gd.pts[i - 1][2]);
    }
    gd.arcLen = l;
    if (l > longest) longest = l;
  }
  const nPoints = Math.min(22, Math.max(8, Math.round(longest / 0.021) + 2));
  const gCount = guideList.length;
  const guideRest = new Float64Array(gCount * nPoints * 3);
  const guideStiff = new Float64Array(gCount);
  const guideHeld = new Float64Array(gCount * nPoints);
  const guideGroup = new Uint8Array(gCount);
  const guideCurlRadius = new Float64Array(gCount);
  const guideCurlTurns = new Float64Array(gCount);

  const headY = host.joints[BONE.Bip01_Head]?.[1] ?? (L.eyeY - 0.02);
  guideList.forEach((gd, s) => {
    const resampled = resampleUniform(gd.pts, nPoints);
    guideRest.set(resampled, s * nPoints * 3);
    guideStiff[s] = gd.stiff;
    guideGroup[s] = gd.group;
    guideCurlRadius[s] = gd.curlRadius;
    guideCurlTurns[s] = gd.curlTurns;
    for (let i = 0; i < nPoints; i++) {
      if (gd.heldFrac >= 0) {
        guideHeld[s * nPoints + i] = gd.heldFrac * (1 - 0.25 * (i / (nPoints - 1)));
      } else {
        const py = resampled[i * 3 + 1];
        guideHeld[s * nPoints + i] = clamp((py - (headY - 0.02) - 0.02) / 0.04, 0, 1);
      }
    }
  });

  return {
    spec,
    empty: false,
    S,
    L,
    ties,
    mainRibbons,
    fineRibbons,
    guides: {
      count: gCount,
      points: nPoints,
      rest: guideRest,
      stiff: guideStiff,
      held: guideHeld,
      group: guideGroup,
      curlRadius: guideCurlRadius,
      curlTurns: guideCurlTurns,
      longest,
    },
  };
}
