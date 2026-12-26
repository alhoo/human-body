// Hair groomed strand by strand: strips of strands are rooted on the scalp inside the style's
// hairline and combed over the character's own skull by the style's flow, then fall under
// gravity around the neck, shoulders and clothes.
//
//   hair       a plain shell under the strands, all that is drawn from afar
//   hairCards  the strands. Each strip has `userData.strip` vertices (rows of two, root first)
//
// Everything is generated on the shaped head, so it follows face, head size and age.

import * as THREE from 'three';
import { mergeVertices } from 'three/addons/utils/BufferGeometryUtils.js';
import { BONE } from './bases.js';
import {
  adjacency, clamp, clipByField, computeNormals, edgeDistance,
  fbm3, noise3, rng, smoothPositions, smoothstep, weld, writeSkin,
} from './geometry.js';
import { beardField, calmHair, hairlineField } from './hairline.js';
import { skinned, withRestPosition } from './meshUtils.js';

// Lengths in metres on a 23.5 cm head. `len` and `vol` (how far the outer hair stands off the
// scalp) are [sides, top]; `n` strips of `width`; `rows` steps along each; `flow` combs them.
export const HAIR_STYLES = {
  bald: { label: 'Bald', scalp: { bald: true } },
  buzz: { label: 'Buzz cut', scalp: { hairline: 0.066 }, shade: 0.8 },
  crop: { label: 'Short crop', scalp: { hairline: 0.064 }, groom: { n: 1900, width: 0.0062, len: [0.013, 0.034], vol: [0.004, 0.0105], flow: 'crown', lift: [0.1, 0.25], messy: 0.3 } },
  sidepart: { label: 'Side part', scalp: { hairline: 0.064 }, groom: { n: 1300, width: 0.0072, len: [0.02, 0.085], vol: [0.006, 0.017], flow: 'side', lift: [0.15, 0.4], messy: 0.14, part: 0.03 } },
  quiff: { label: 'Quiff', scalp: { hairline: 0.066 }, groom: { n: 1450, width: 0.0072, len: [0.015, 0.075], vol: [0.005, 0.026], flow: 'back', lift: [0.16, 0.62], messy: 0.11 } },
  curly: { label: 'Short curls', scalp: { hairline: 0.064 }, groom: { n: 1500, width: 0.0085, len: [0.03, 0.06], vol: [0.014, 0.03], flow: 'crown', lift: [0.9, 1.1], messy: 0.7, curl: 0.0045, turns: 1.6, rows: 9 } },
  afro: { label: 'Afro', scalp: { hairline: 0.062 }, groom: { n: 2100, width: 0.0105, len: [0.05, 0.062], vol: [0.04, 0.052], flow: 'out', lift: [3, 3], messy: 0.9, curl: 0.0045, turns: 1.8, rows: 8, tex: 'coil' } },
  pixie: { label: 'Pixie', scalp: { hairline: 0.063 }, groom: { n: 1500, width: 0.0078, len: [0.034, 0.078], vol: [0.007, 0.018], flow: 'swept', lift: [0.2, 0.45], messy: 0.2 } },
  bob: { label: 'Bob', scalp: { hairline: 0.064 }, ears: true, groom: { n: 1250, width: 0.0095, len: [0.12, 0.225], vol: [0.009, 0.016], flow: 'fall', lift: [0.15, 0.5], messy: 0.07, part: 0.018, rows: 8, tuck: 0.35 } },
  long: { label: 'Long', scalp: { hairline: 0.064 }, ears: true, groom: { n: 1300, width: 0.0105, len: [0.33, 0.47], vol: [0.008, 0.015], flow: 'fall', lift: [0.15, 0.45], messy: 0.09, part: 0.008, rows: 10, wave: 0.006, front: 0.42 } },
  ponytail: { label: 'Ponytail', scalp: { hairline: 0.066 }, groom: { n: 1100, width: 0.0085, vol: [0.004, 0.007], flow: 'tie', lift: [0.05, 0.12], messy: 0.03, tie: [[0, 0.055, -0.105]], rows: 8 }, tail: { n: 190, len: 0.33, r: 0.03 } },
  pigtails: { label: 'Pigtails', scalp: { hairline: 0.066 }, groom: { n: 1100, width: 0.0085, vol: [0.004, 0.007], flow: 'tie', lift: [0.05, 0.12], messy: 0.03, tie: [[0.083, 0.02, -0.03], [-0.083, 0.02, -0.03]], part: 0, rows: 8 }, tail: { n: 110, len: 0.2, r: 0.022 } },
  bun: { label: 'Bun', scalp: { hairline: 0.066 }, groom: { n: 1100, width: 0.0085, vol: [0.004, 0.007], flow: 'tie', lift: [0.05, 0.12], messy: 0.03, tie: [[0, 0.075, -0.088]], rows: 8 }, bun: { n: 200, r: 0.036 } },
  receding: { label: 'Receding', scalp: { hairline: 0.086, temples: 0.026, crownBald: 0.045 }, shade: 0.9, groom: { n: 1150, width: 0.0058, len: [0.013, 0.028], vol: [0.004, 0.007], flow: 'crown', lift: [0.2, 0.3], messy: 0.2 } },
  horseshoe: { label: 'Horseshoe', scalp: { hairline: 0.12, temples: 0.03, crownBald: 0.082 }, shade: 0.9, groom: { n: 800, width: 0.0058, len: [0.013, 0.018], vol: [0.004, 0.006], flow: 'crown', lift: [0.2, 0.2], messy: 0.2 } },
};

export const BEARDS = {
  none: 'Clean shaven',
  shadow: "5 o'clock shadow",
  stubble: 'Stubble',
  short: 'Short boxed beard',
  moustache: 'Moustache',
  goatee: 'Goatee',
  vanDyke: 'Van Dyke',
  mutton: 'Mutton chops',
  full: 'Full beard',
  long: 'Long beard',
};

export function scalpLook(styleKey) {
  const s = HAIR_STYLES[styleKey] || HAIR_STYLES.crop;
  return { scalp: s.scalp, shade: s.shade ?? 1 };
}

function weldHead(host) {
  if (host._weldedHead) return host._weldedHead;
  const h = host.head;
  const w = weld(h.positions, h.indices, 1e5);
  const n = w.positions.length / 3;
  const si = new Uint16Array(n * 4), sw = new Float32Array(n * 4);
  const seen = new Uint8Array(n);
  // Exclude eyes, teeth and other interior parts.
  const interior = new Uint8Array(n);
  for (let i = 0; i < h.positions.length / 3; i++) {
    const t = w.map[i];
    if (h.rigid && h.rigid.id[i] >= 0) interior[t] = 1;
    if (seen[t]) continue;
    seen[t] = 1;
    for (let k = 0; k < 4; k++) { si[t * 4 + k] = h.skinIndex[i * 4 + k]; sw[t * 4 + k] = h.skinWeight[i * 4 + k]; }
  }
  const normals = computeNormals(w.positions, w.indices);
  host._weldedHead = { positions: w.positions, normals, indices: w.indices, skinIndex: si, skinWeight: sw, interior };
  return host._weldedHead;
}

// Generic "grow a shell from a region of the head" used for hair caps, beards and hats.
export function headShell(host, fieldFn, { offset, top = 0, smooth = 3, fringe = 0.012, curl = 0, round = 0, extraOffset = null }) {
  const H = weldHead(host);
  const L = host.landmarks;
  const k = L.H / 0.235;
  const n = H.positions.length / 3;
  const field = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    field[i] = H.interior[i] ? -1 : fieldFn([H.positions[i * 3], H.positions[i * 3 + 1], H.positions[i * 3 + 2]], i);
  }
  const clipped = clipByField({ ...H }, field);
  if (clipped.indices.length === 0) return null;
  const nv = clipped.positions.length / 3;
  const adj = adjacency(nv, clipped.indices);
  const rimDist = edgeDistance(clipped.positions, adj, clipped.rim, 0.2);
  const base = new Float32Array(clipped.positions);
  const P = clipped.positions, N = clipped.normals;
  const off = new Float32Array(nv);
  const c = L.center;
  for (let i = 0; i < nv; i++) {
    const x = base[i * 3], y = base[i * 3 + 1], z = base[i * 3 + 2];
    const height = smoothstep(L.eyeY, L.top, y);
    let o = offset * k + top * k * height ** 1.5;
    if (extraOffset) o += extraOffset([x, y, z]) * k;
    if (curl) o += curl * k * (fbm3(x * 90 / k, y * 90 / k, z * 90 / k, 3) - 0.35) * 2;
    o *= smoothstep(0, fringe * 1.6 * k, rimDist[i]) * 0.92 + 0.08;
    off[i] = o;
    if (round) {
      // Push toward a rounder silhouette (afro).
      const dx = x - c[0], dy = y - (c[1] + 0.02 * k), dz = z - c[2];
      const r = Math.hypot(dx, dy, dz) || 1;
      const target = 0.165 * k;
      const extra = Math.max(0, target - r) * round * smoothstep(0, fringe * 2 * k, rimDist[i]);
      P[i * 3] = x + dx / r * extra; P[i * 3 + 1] = y + dy / r * extra; P[i * 3 + 2] = z + dz / r * extra;
    }
    P[i * 3] += N[i * 3] * o; P[i * 3 + 1] += N[i * 3 + 1] * o; P[i * 3 + 2] += N[i * 3 + 2] * o;
  }
  if (smooth) {
    smoothPositions(P, adj, smooth, 0.5);
    // Re-inflate anything the smoothing pulled under its minimum offset.
    for (let i = 0; i < nv; i++) {
      const dx = P[i * 3] - base[i * 3], dy = P[i * 3 + 1] - base[i * 3 + 1], dz = P[i * 3 + 2] - base[i * 3 + 2];
      const along = dx * N[i * 3] + dy * N[i * 3 + 1] + dz * N[i * 3 + 2];
      const min = Math.max(0.0012, off[i] * 0.85);
      if (along < min) {
        P[i * 3] += N[i * 3] * (min - along); P[i * 3 + 1] += N[i * 3 + 1] * (min - along); P[i * 3 + 2] += N[i * 3 + 2] * (min - along);
      }
    }
  }
  const fr = new Float32Array(nv);
  for (let i = 0; i < nv; i++) fr[i] = clamp(rimDist[i] / (fringe * k), 0, 1);
  return { positions: P, indices: clipped.indices, skinIndex: clipped.skinIndex, skinWeight: clipped.skinWeight, fringe: fr, base, rimDist };
}

function merge(parts) {
  parts = parts.filter(Boolean);
  let nv = 0, ni = 0;
  for (const p of parts) { nv += p.positions.length / 3; ni += p.indices.length; }
  const P = new Float32Array(nv * 3), F = new Float32Array(nv), SI = new Uint16Array(nv * 4), SW = new Float32Array(nv * 4), I = new Uint32Array(ni);
  let ov = 0, oi = 0;
  for (const p of parts) {
    const n = p.positions.length / 3;
    P.set(p.positions, ov * 3); F.set(p.fringe, ov); SI.set(p.skinIndex, ov * 4); SW.set(p.skinWeight, ov * 4);
    for (let i = 0; i < p.indices.length; i++) I[oi + i] = p.indices[i] + ov;
    ov += n; oi += p.indices.length;
  }
  return { positions: P, fringe: F, skinIndex: SI, skinWeight: SW, indices: I };
}

export function hairMaterial(hex, { center, freq = 70, kind = 'hair' } = {}) {
  const color = new THREE.Color().fromArray(calmHair(new THREE.Color(hex).toArray()));
  const mat = new THREE.MeshPhysicalMaterial({
    color,
    roughness: 0.55,
    metalness: 0,
    side: THREE.DoubleSide,
    alphaTest: 0.5,
    specularIntensity: 0.6,
  });
  mat.onBeforeCompile = (shader) => {
    withRestPosition(shader);
    shader.uniforms.uCenter = { value: new THREE.Vector3(...center) };
    shader.uniforms.uFreq = { value: freq };
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nattribute float fringe;\nvarying float vFringe;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvFringe = fringe;');
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', '#include <common>\nuniform vec3 uCenter;\nuniform float uFreq;\nvarying float vFringe;')
      .replace('#include <color_fragment>', `#include <color_fragment>
        vec3 rel = vRest - uCenter;
        float az = atan(rel.x, rel.z);
        float strand = cgNoise(vec3(az * uFreq, rel.y * 4.0, length(rel.xz) * 30.0));
        float fine = cgNoise(vec3(az * uFreq * 4.0, rel.y * 9.0, 2.0));
        if (vFringe < 0.999 && vFringe < strand * 0.75 + fine * 0.35) discard;
        diffuseColor.rgb *= 0.62 + 0.55 * strand * (0.7 + 0.6 * fine);
        diffuseColor.rgb *= mix(0.75, 1.0, smoothstep(0.0, 0.6, vFringe));`)
      .replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>
        normal = normalize(normal + vec3(fine - 0.5, 0.0, strand - 0.5) * 0.35);`);
  };
  mat.customProgramCacheKey = () => 'cg-' + kind;
  return mat;
}

function toMesh(data, mat, skeleton, name) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(data.positions, 3));
  g.setAttribute('fringe', new THREE.BufferAttribute(data.fringe, 1));
  g.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(data.skinIndex, 4));
  g.setAttribute('skinWeight', new THREE.Float32BufferAttribute(data.skinWeight, 4));
  g.setIndex(new THREE.BufferAttribute(data.indices, 1));
  g.computeVertexNormals();
  const m = skinned(g, mat, skeleton, name);
  return m;
}

// ---------------------------------------------------------------------------
// Vectors
// ---------------------------------------------------------------------------

const len3 = (a) => Math.hypot(a[0], a[1], a[2]) || 1e-9;
const unit = (a) => { const l = len3(a); return [a[0] / l, a[1] / l, a[2] / l]; };
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const add = (a, b, s = 1) => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s];
const flat = (a, n) => add(a, n, -dot(a, n));

// ---------------------------------------------------------------------------
// What the hair lies on
// ---------------------------------------------------------------------------

/** The skull as a radius in every direction from its middle; the ears are left out or included. */
function skullMap(host, ears) {
  const key = ears ? '_skullEars' : '_skull';
  if (host[key]) return host[key];
  const L = host.landmarks, k = L.H / 0.235, H = weldHead(host), Q = H.positions;
  const c = [0, L.eyeY + 0.022 * k, L.center[2] - 0.004 * k];
  const pts = [];
  const stride = Math.max(1, Math.round(Q.length / 3 / 2400));
  for (let i = 0; i < Q.length / 3; i += stride) {
    if (H.interior[i]) continue;
    const p = [Q[i * 3], Q[i * 3 + 1], Q[i * 3 + 2]];
    if (p[1] < L.rimY + 0.01) continue;
    const ear = Math.abs(p[0]) > Math.abs(L.earL[0]) - 0.017 * k && Math.abs(p[2] - L.earL[2]) < 0.032 * k && Math.abs(p[1] - L.eyeY + 0.016 * k) < 0.042 * k;
    if (ear && !ears) continue;
    const d = add(p, c, -1), r = len3(d);
    pts.push([d[0] / r, d[1] / r, d[2] / r, r, ears ? Math.exp((r - 0.09 * k) / (0.007 * k)) : 1]);
  }
  const F = Float64Array.from(pts.flat());
  const G = 8, G2 = G * G;
  const bins = new Array(G * G2);
  const binIdx = (v) => Math.max(0, Math.min(G - 1, ((v + 1) * (G * 0.5)) | 0));
  for (let o = 0; o < F.length; o += 5) {
    const idx = binIdx(F[o]) * G2 + binIdx(F[o + 1]) * G + binIdx(F[o + 2]);
    if (bins[idx]) bins[idx].push(o); else bins[idx] = [o];
  }
  const W = 72, V = 40, R = new Float32Array((W + 1) * (V + 1));
  const rad0 = 0.298; // sqrt(2 * (1 - 0.956)) = 0.29665
  for (let j = 0; j <= V; j++) {
    const ph = (j / V) * Math.PI, y = Math.cos(ph), q = Math.sin(ph);
    const y0 = binIdx(y - rad0), y1 = binIdx(y + rad0);
    for (let i = 0; i <= W; i++) {
      const th = (i / W) * 2 * Math.PI, x = q * Math.sin(th), z = q * Math.cos(th);
      // Points more than 17 degrees away weigh next to nothing, unless there are no others (the neck).
      let s = 0, w = 1e-12;
      const x0 = binIdx(x - rad0), x1 = binIdx(x + rad0);
      const z0 = binIdx(z - rad0), z1 = binIdx(z + rad0);
      for (let bx = x0; bx <= x1; bx++) {
        const rx = bx * G2;
        for (let by = y0; by <= y1; by++) {
          const ry = rx + by * G;
          for (let bz = z0; bz <= z1; bz++) {
            const list = bins[ry + bz];
            if (!list) continue;
            for (let m = 0; m < list.length; m++) {
              const o = list[m];
              const d = x * F[o] + y * F[o + 1] + z * F[o + 2];
              if (d < 0.956) continue;
              const g = Math.exp((d - 1) / 0.0035) * F[o + 4];
              s += g * F[o + 3]; w += g;
            }
          }
        }
      }
      for (let near = 0.956 - 1.5; w <= 1e-6 && near > -2; near -= 1.5) for (let o = 0; o < F.length; o += 5) {
        const d = x * F[o] + y * F[o + 1] + z * F[o + 2];
        if (d < near) continue;
        const g = Math.exp((d - 1) / 0.0035) * F[o + 4];
        s += g * F[o + 3]; w += g;
      }
      R[j * (W + 1) + i] = s / w;
    }
  }
  const radius = (u) => {
    let a = Math.atan2(u[0], u[2]); if (a < 0) a += 2 * Math.PI;
    const x = (a / (2 * Math.PI)) * W, y = (Math.acos(clamp(u[1], -1, 1)) / Math.PI) * V;
    const i = Math.min(W - 1, x | 0), j = Math.min(V - 1, y | 0), fx = x - i, fy = y - j, o = j * (W + 1) + i;
    return (R[o] * (1 - fx) + R[o + 1] * fx) * (1 - fy) + (R[o + W + 1] * (1 - fx) + R[o + W + 2] * fx) * fy;
  };
  return (host[key] = { c, k, radius });
}

/** Front and back of the neck, shoulders and clothes as depth over (x, y), eased from above. */
function bodyWall(character) {
  const host = character.host;
  if (host._wall && host._wallFor === character.garments) return host._wall;
  const L = host.landmarks, S = 0.012, X0 = -0.36, W = 60, Y0 = L.eyeY - 0.85, H = 80;
  const back = new Float32Array(W * H).fill(9), front = new Float32Array(W * H).fill(-9);
  const put = (P, ok) => {
    for (let i = 0; i < P.length / 3; i++) {
      const x = P[i * 3], y = P[i * 3 + 1], z = P[i * 3 + 2];
      if (y > L.chinY + 0.02 || (ok && !ok(i))) continue;
      const a = Math.round((x - X0) / S), b = Math.round((y - Y0) / S);
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        if (a + dx < 0 || a + dx >= W || b + dy < 0 || b + dy >= H) continue;
        const o = (b + dy) * W + a + dx;
        back[o] = Math.min(back[o], z); front[o] = Math.max(front[o], z);
      }
    }
  };
  const B = host.body, arms = new Set(['UpperArm', 'Forearm', 'Hand', 'Finger'].flatMap((n) => Object.keys(BONE).filter((b) => b.includes(n)).map((b) => BONE[b])));
  put(B.positions, (i) => { let a = 0; for (let q = 0; q < 4; q++) if (arms.has(B.skinIndex[i * 4 + q])) a += B.skinWeight[i * 4 + q]; return a < 0.3; });
  for (const m of character.garments || []) if (/^(top|inner|dress|shawl|scarf|vest)$/.test(m.name)) put(m.geometry.attributes.position.array, (i) => Math.abs(m.geometry.attributes.position.array[i * 3]) < 0.2);
  // From the bottom up: a lock leans off a shoulder well before it reaches it.
  for (let j = 1; j < H; j++) for (let i = 0; i < W; i++) {
    const o = j * W + i;
    back[o] = Math.min(back[o], back[o - W] + S * 0.75); front[o] = Math.max(front[o], front[o - W] - S * 0.75);
  }
  const tap = (a, x, y) => {
    const u = clamp((x - X0) / S, 0, W - 1.001), v = clamp((y - Y0) / S, 0, H - 1.001), i = u | 0, j = v | 0, fx = u - i, fy = v - j, o = j * W + i;
    return (a[o] * (1 - fx) + a[o + 1] * fx) * (1 - fy) + (a[o + W] * (1 - fx) + a[o + W + 1] * fx) * fy;
  };
  host._wallFor = character.garments;
  return (host._wall = { back: (x, y) => tap(back, x, y), front: (x, y) => tap(front, x, y) });
}

// ---------------------------------------------------------------------------
// Combing
// ---------------------------------------------------------------------------

const CROWN = [0.006, 0.078, -0.05];
/** Direction the hair is combed at a point of the head (x left, y up, z forward, 1 = 1 m). */
const FLOW = {
  crown: (q) => add(unit(add(q, CROWN, -1)), [0.12, -0.45 * (1 - smoothstep(0.02, 0.07, q[1])), 0]),
  side: (q, g) => {
    // At the front the hair is swept across from the very edge.
    const s = q[0] > g.part ? 1 : -1, f = smoothstep(0.03, 0.065, q[2]), top = smoothstep(0.03 - 0.035 * f, 0.065 - 0.03 * f, q[1]);
    return [s * top, -0.25 - (1 - top) * 0.9, -0.28 - 0.25 * (1 - top)];
  },
  back: (q) => { const top = smoothstep(0.03, 0.065, q[1]); return [q[0] * 1.2 * top, top * 0.1 - (1 - top) * 0.6, -1]; },
  out: (q) => q,
  swept: (q) => {
    const a = unit(add(q, CROWN, -1)), f = smoothstep(0, 0.06, q[2]) * smoothstep(0.035, 0.07, q[1]);
    return [a[0] * (1 - f) - 0.85 * f, a[1] * (1 - f) - 0.3 * f - 0.3 * (1 - smoothstep(0.02, 0.07, q[1])), a[2] * (1 - f) + 0.45 * f];
  },
  fall: (q, g) => {
    const s = q[0] > g.part ? 1 : -1, top = smoothstep(0.045, 0.085, q[1]), f = smoothstep(-0.01, 0.07, q[2]);
    // Over the forehead it has to clear the face before it may fall.
    const face = smoothstep(0.01, 0.04, q[2]) * (1 - smoothstep(0.056, 0.07, Math.abs(q[0]))) * (1 - smoothstep(0.045, 0.075, q[1]));
    return [s * (top * (0.9 + 0.3 * f) + 1.5 * face), -0.35 - (1 - top) + 1.1 * face, -0.1 - 0.75 * f * (1 - 0.35 * top) - 2.6 * face];
  },
};

/** The nearest tie of a style gathering hair, in head units. */
const tieOf = (q, g) => (g.tie.length > 1 ? g.tie[q[0] > g.part ? 0 : 1] : g.tie[0]);

/**
 * One strand: `rows` + 1 points from `root`, held `layer` (0 to 1) of the style's volume off the
 * skull until it falls free, then draped behind (or before) the shoulders.
 */
function comb(ctx, root, { length, layer, lift, jitter, front = false, splay = 0, phase = 0, rows, cutY = -9, flat: press = null }) {
  const { S, g, wall, L } = ctx, { c, k } = S, SUB = 3, steps = rows * SUB, ds = length / steps;
  const q0 = [(root[0] - c[0]) / k, (root[1] - c[1]) / k, (root[2] - c[2]) / k];
  const tie = g.flow === 'tie' ? tieOf(q0, g) : null, flow = FLOW[g.flow];
  const pts = [root.slice()], p = root.slice();
  let d = null;
  for (let s = 1; s <= steps; s++) {
    const t = s / steps, rel = add(p, c, -1), r = len3(rel), u = [rel[0] / r, rel[1] / r, rel[2] / r];
    const q = [rel[0] / k, rel[1] / k, rel[2] / k];
    let f = tie ? add(tie, q, -1) : flow(q, g, q0);
    f = unit(flat(f, u));
    f = unit([f[0] + jitter[0], f[1] + jitter[1], f[2] + jitter[2]]);
    const free = (1 - smoothstep(-0.06, -0.015, q[1])) * (tie ? 0 : 1) * (g.flow === 'fall' && q[2] > 0.02 ? smoothstep(0.052, 0.064, Math.abs(q[0])) : 1);
    if (!d) d = unit(add(f, u, lift));
    else {
      const hold = 1 - (1 - (tie ? 0.9 : 0.6)) ** (ds / (0.006 * k)); // the same bend however fine the steps
      d = unit([0, 1, 2].map((i) => d[i] * (1 - hold) + (f[i] * (1 - free) + (i === 1 ? -1 : 0) * free) * hold));
    }
    for (let i = 0; i < 3; i++) p[i] += d[i] * ds;
    // The skull, plus this strand's place in the volume.
    const e = add(p, c, -1), er = len3(e), v = [e[0] / er, e[1] / er, e[2] / er];
    const up = smoothstep(0, 0.07, e[1] / k), vol = (g.vol[0] + (g.vol[1] - g.vol[0]) * up) * k * (press ? press(p) : 1);
    const rise = smoothstep(0, tie ? 0.12 : Math.min(0.5, (0.016 * k) / length + 0.12), t) * (tie ? 1 - 0.75 * smoothstep(0.75, 1, t) : 1);
    const want = S.radius(v) + 0.0012 * k + vol * layer * rise;
    const cling = 1 - free;
    const R = er < want ? want : er + (want - er) * cling * 0.55;
    if (p[1] > L.chinY - 0.03 * k) for (let i = 0; i < 3; i++) p[i] = c[i] + v[i] * R;
    if (splay && free > 0) { p[0] += splay * free * ds * (front ? 0.13 : 0.07); if (front) p[2] += splay * free * ds * 0.06; }
    if (free > 0 && wall && p[1] < L.chinY + 0.03 * k) {
      const pad = 0.007 + 0.012 * layer;
      if (front) p[2] = Math.max(p[2], wall.front(p[0], p[1]) + pad); else p[2] = Math.min(p[2], wall.back(p[0], p[1]) - pad);
      p[0] *= 1 - 0.012 * smoothstep(0.1 * k, 0.16 * k, Math.abs(p[0]));
    }
    if (g.tuck && t > 0.6) { const w = (t - 0.6) * g.tuck * ds; p[0] -= Math.sign(p[0]) * w * 2; p[2] += (c[2] - p[2]) * w * 6; }
    if (p[1] < cutY && p[2] > L.earL[2] + 0.035 * k && Math.abs(p[0]) < 0.05 * k) return null; // across the face
    if (s % SUB === 0) {
      const o = p.slice();
      const amp = (g.wave || 0) * k * smoothstep(0.15, 0.6, t);
      if (amp) { const w = Math.sin(t * 15 + phase); o[0] += w * amp; o[2] += Math.cos(t * 13 + phase) * amp * 0.5; }
      pts.push(o);
    }
  }
  return pts;
}

/** Collects strips of strands into one mesh. */
class Strips {
  constructor(host, S) { this.host = host; this.S = S; this.P = []; this.N = []; this.UV = []; this.C = []; this.T = []; this.I = []; this.SK = []; this.neckY = host.joints[BONE.Bip01_Neck][1]; }
  /** Which way is out at `p`: from the skull's middle, and from the neck's axis below it. */
  out(p) { const c = this.S.c; return unit([p[0] - c[0], Math.max(0, p[1] - c[1]), p[2] - c[2]]); }
  add(pts, { width, column = 0, shade = 1, roll = 0, taper = 0.75, rootShade = 0.5, curl = 0, turns = 0, phase = 0, bone = null, out = null }) {
    const rows = pts.length - 1, base = this.P.length / 3, k = this.S.k;
    for (let i = 0; i <= rows; i++) {
      const t = i / rows, p = pts[i], a = pts[Math.max(0, i - 1)], b = pts[Math.min(rows, i + 1)];
      const d = unit(add(b, a, -1)), o = out ? out(p) : this.out(p);
      let n = unit(flat(o, d)), side = cross(d, n);
      if (roll) { const c = Math.cos(roll), s = Math.sin(roll); const m = add(n.map((v) => v * c), side, s); side = add(side.map((v) => v * c), n, -s); n = m; }
      let q = p;
      if (curl) { const w = turns * 2 * Math.PI * t + phase, amp = curl * k * smoothstep(0, 0.25, t); q = add(add(p, side, Math.cos(w) * amp), n, Math.sin(w) * amp * 0.8); }
      const hw = (width / 2) * (0.7 + 0.3 * smoothstep(0, 0.2, t)) * (1 - taper * t ** 2.2);
      const m = unit(add(n, o, 0.8)), nl = unit(add(m, side, -0.28)), nr = unit(add(m, side, 0.28));
      this.P.push(...add(q, side, -hw), ...add(q, side, hw));
      this.N.push(...nl, ...nr);
      this.T.push(...side, 1, ...side, 1);
      this.UV.push(column + 0.004, t, column + 0.246, t);
      const s = shade * (rootShade + (1 - rootShade) * smoothstep(0, 0.35, t)) * (0.94 + 0.12 * t);
      this.C.push(s, s, s, s, s, s);
      const wh = smoothstep(this.neckY - 0.03, this.neckY + 0.05, p[1]);
      const skin = bone ?? [[BONE.Bip01_Head, wh], [BONE.Bip01_Neck, (1 - wh) * 0.35], [BONE.Bip01_Spine2, (1 - wh) * 0.65]];
      this.SK.push(skin, skin);
      if (i) { const v = base + (i - 1) * 2; this.I.push(v, v + 1, v + 2, v + 1, v + 3, v + 2); }
    }
  }
  data() {
    if (!this.I.length) return null;
    const n = this.P.length / 3, si = new Uint16Array(n * 4), sw = new Float32Array(n * 4);
    this.SK.forEach((pairs, i) => writeSkin(si, sw, i, pairs));
    return { positions: new Float32Array(this.P), normals: new Float32Array(this.N), uvs: new Float32Array(this.UV), colors: new Float32Array(this.C), tangents: new Float32Array(this.T), indices: new Uint32Array(this.I), skinIndex: si, skinWeight: sw };
  }
}

/** Random points on the welded head, denser where `density` is, as [point, normal, density]. */
function rootsOn(host, n, density, r, edge = 0.35) {
  const H = weldHead(host), Q = H.positions, I = H.indices, cum = new Float64Array(I.length / 3);
  let tot = 0;
  for (let t = 0; t < cum.length; t++) {
    const [a, b, c] = [I[t * 3], I[t * 3 + 1], I[t * 3 + 2]];
    if (!H.interior[a] && !H.interior[b] && !H.interior[c]) {
      const m = [0, 1, 2].map((i) => (Q[a * 3 + i] + Q[b * 3 + i] + Q[c * 3 + i]) / 3), w = density(m);
      if (w > -0.5) {
        const e = [0, 1, 2].map((i) => Q[b * 3 + i] - Q[a * 3 + i]), f = [0, 1, 2].map((i) => Q[c * 3 + i] - Q[a * 3 + i]);
        tot += len3(cross(e, f));
      }
    }
    cum[t] = tot;
  }
  const out = [];
  if (!tot) return out;
  for (let tries = 0; out.length < n && tries < n * 6; tries++) {
    const x = r() * tot;
    let lo = 0, hi = cum.length - 1;
    while (lo < hi) { const m = (lo + hi) >> 1; if (cum[m] < x) lo = m + 1; else hi = m; }
    let u = r(), v = r(); if (u + v > 1) { u = 1 - u; v = 1 - v; }
    const [a, b, c] = [I[lo * 3], I[lo * 3 + 1], I[lo * 3 + 2]], mix = (A) => [0, 1, 2].map((i) => A[a * 3 + i] * (1 - u - v) + A[b * 3 + i] * u + A[c * 3 + i] * v);
    const p = mix(Q), w = density(p);
    if (w > 0 && r() < edge + (1 - edge) * Math.min(1, w)) out.push([p, unit(mix(H.normals)), w]);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Strand picture and material
// ---------------------------------------------------------------------------

let _strandTex = null;
/** Four columns: a full sheet, a parted lock, a wispy one, and coils. Mips keep their coverage. */
function strandTexture() {
  if (_strandTex) return _strandTex;
  const W = 512, H = 512, CW = 128, r = rng(9173);
  const alpha = new Float32Array(W * H), shade = new Float32Array(W * H).fill(0.72);
  const kinds = [{ n: 40, lo: 0.72, w: 1.15 }, { n: 27, lo: 0.6, w: 1.05 }, { n: 10, lo: 0.5, w: 0.95 }, { n: 34, lo: 0.7, w: 1.25, coil: 5 }];
  kinds.forEach((q, col) => {
    for (let s = 0; s < q.n; s++) {
      const u0 = (s + 0.5 + (r() - 0.5) * 1.8) / q.n, x0 = 7 + clamp(u0, 0, 1) * (CW - 14);
      const start = 0.07 * r(), len = q.lo + (1 - q.lo) * r() ** 0.8, wid = q.w * (0.65 + 0.6 * r()), tone = 0.5 + 0.44 * r();
      // The strands of a lock draw together toward its tip.
      const tip = CW / 2 + (x0 - CW / 2) * (0.35 + 0.45 * r()) + (r() - 0.5) * 16, ph = r() * 6.28, wob = 1 + r() * 2.4;
      for (let y = Math.floor(start * H); y < H; y++) {
        const t = y / (H - 1);
        if (t > len) break;
        const xc = x0 + (tip - x0) * t ** 1.6 + wob * Math.sin(t * 7 + ph) * t + (q.coil ? q.coil * Math.sin(t * 46 + ph) : 0);
        const hw = wid * (1 - 0.75 * smoothstep(len * 0.5, len, t)) * smoothstep(start - 0.02, start + 0.05, t);
        for (let x = Math.max(1, Math.floor(xc - hw - 1)); x <= Math.min(CW - 2, Math.ceil(xc + hw + 1)); x++) {
          const e = Math.abs(x - xc), a = clamp(hw + 0.5 - e, 0, 1), o = y * W + col * CW + x;
          if (a <= 0.02) continue;
          const lit = tone * (1.1 - 0.35 * (e / (hw + 0.5)) ** 2);
          if (a >= alpha[o]) { alpha[o] = a; shade[o] = lit; } else if (a > 0.4 && r() < 0.3) shade[o] = lit;
        }
      }
    }
  });
  const levels = [];
  let a = alpha, s = shade, w = W, h = H;
  const covered = (A, cut) => { let c = 0; for (const v of A) if (v > cut) c++; return c / A.length; };
  const CUT = 0.4, target = covered(alpha, CUT);
  for (;;) {
    // Averaging thins strands out: scale each level until as much of it passes the cut-off.
    let k = 1;
    if (w < W) { let lo = 0.5, hi = 6; for (let i = 0; i < 12; i++) { k = (lo + hi) / 2; if (covered(a, CUT / k) < target) lo = k; else hi = k; } }
    const data = new Uint8Array(w * h * 4);
    for (let i = 0; i < w * h; i++) { data[i * 4] = data[i * 4 + 1] = data[i * 4 + 2] = Math.round(clamp(s[i], 0, 1) * 255); data[i * 4 + 3] = Math.round(clamp(a[i] * k, 0, 1) * 255); }
    levels.push({ data, width: w, height: h });
    if (w === 1 && h === 1) break;
    const nw = Math.max(1, w >> 1), nh = Math.max(1, h >> 1), na = new Float32Array(nw * nh), ns = new Float32Array(nw * nh);
    for (let y = 0; y < nh; y++) for (let x = 0; x < nw; x++) {
      let sa = 0, ss = 0, sw = 0;
      for (const [dx, dy] of [[0, 0], [1, 0], [0, 1], [1, 1]]) { const o = Math.min(h - 1, y * 2 + dy) * w + Math.min(w - 1, x * 2 + dx), g = a[o] + 0.02; sa += a[o]; ss += s[o] * g; sw += g; }
      na[y * nw + x] = sa / 4; ns[y * nw + x] = ss / sw;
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
  tex.anisotropy = 4;
  tex.needsUpdate = true;
  return (_strandTex = tex);
}

function stripMesh(data, hex, skeleton, name, rows, { gloss = 1 } = {}) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(data.positions, 3));
  g.setAttribute('normal', new THREE.BufferAttribute(data.normals, 3));
  g.setAttribute('uv', new THREE.BufferAttribute(data.uvs, 2));
  g.setAttribute('color', new THREE.BufferAttribute(data.colors, 3));
  // Strips a pixel wide have no usable derivatives to find this from.
  if (gloss) g.setAttribute('tangent', new THREE.BufferAttribute(data.tangents, 4));
  g.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(data.skinIndex, 4));
  g.setAttribute('skinWeight', new THREE.Float32BufferAttribute(data.skinWeight, 4));
  g.setIndex(new THREE.BufferAttribute(data.indices, 1));
  g.userData.strip = (rows + 1) * 2;
  // The highlight of hair is a band across the strands: stretch it along the strip's width (u).
  const color = hairColor(hex), dark = 1 - smoothstep(0.014, 0.05, color.g); // dark hair is seen by its shine
  const mat = new THREE.MeshPhysicalMaterial({
    color, map: strandTexture(), vertexColors: true,
    alphaTest: 0.4, alphaToCoverage: true, side: THREE.DoubleSide,
    roughness: gloss ? 0.55 - 0.06 * dark : 0.75, metalness: 0, anisotropy: gloss ? 0.65 : 0, ior: 1.5, specularIntensity: gloss ? 0.38 + 0.2 * dark : 0.2,
  });
  mat.name = name;
  // Recognised by the WebGPU port (characterMaterials.ts) as a plain textured card material.
  mat.customProgramCacheKey = () => 'cg-cards';
  const m = skinned(g, mat, skeleton, name);
  m.castShadow = false;
  return m;
}

/** The strand picture averages well under white, so strands are painted a little brighter. */
function hairColor(hex, gain = 1.2) {
  // Even black hair scatters a little light between its strands.
  const c = new THREE.Color().fromArray(calmHair(new THREE.Color(hex).toArray()));
  return c.multiplyScalar(gain).lerp(new THREE.Color(0x1a120c), 0.06).addScalar(0.006);
}

// ---------------------------------------------------------------------------
// Assembly
// ---------------------------------------------------------------------------

/** Locks falling from a tie: `out` is where they leave the head. */
function tailPath(ctx, tie, out, angle, spread, length, rows, r) {
  const { L, wall, S } = ctx, k = S.k, SUB = 3, steps = rows * SUB, ds = length / steps;
  const side = unit(cross([0, 1, 0], out)), up = cross(out, side), ring = add(side.map((v) => v * Math.cos(angle)), up, Math.sin(angle));
  let p = add(tie, ring, 0.006 * k), d = unit(add(out, ring, 0.35 * spread));
  const pts = [p.slice()], wave = r() * 6.28;
  for (let s = 1; s <= steps; s++) {
    const t = s / steps;
    const stiff = 0.83 ** (ds / 0.0095);
    d = unit([d[0] * stiff, d[1] * stiff - (1 - stiff) * 1.15, d[2] * stiff]);
    p = add(p, d, ds);
    // Fullest a third of the way down, gathered again toward the tip.
    const bulge = spread * ctx.tail.r * k * Math.sin(Math.PI * Math.min(1, 0.16 + t * 0.8)) ** 0.8;
    const e = add(p, S.c, -1), er = len3(e), R = S.radius([e[0] / er, e[1] / er, e[2] / er]) + 0.006 * k;
    if (er < R && p[1] > L.chinY) p = add(S.c, e, R / er);
    const o = add(p, ring, bulge);
    if (wall && o[1] < L.chinY + 0.03) o[2] = Math.min(o[2], wall.back(o[0], o[1]) - 0.008);
    o[0] += Math.sin(t * 9 + wave) * 0.0025 * k * t;
    if (s % SUB === 0) pts.push(o);
  }
  return pts;
}

/** A sheet through neighbouring strands, for the shell drawn from afar. */
function sheet(host, lines, closed = false) {
  const cols = lines.length, rows = lines[0].length - 1, P = [], fr = [], I = [], sk = [], neckY = host.joints[BONE.Bip01_Neck][1];
  lines.forEach((pts, c) => pts.forEach((p, r) => {
    P.push(...p);
    const edge = closed ? 1 : smoothstep(0, 0.05, Math.min(c, cols - 1 - c) / cols + 0.012);
    fr.push(Math.min(clamp((1 - r / rows) / 0.14, 0, 1), edge * 1.2));
    const wh = smoothstep(neckY - 0.03, neckY + 0.05, p[1]);
    sk.push([[BONE.Bip01_Head, wh], [BONE.Bip01_Neck, (1 - wh) * 0.35], [BONE.Bip01_Spine2, (1 - wh) * 0.65]]);
  }));
  for (let c = 0; c < cols - (closed ? 0 : 1); c++) for (let r = 0; r < rows; r++) {
    const a = c * (rows + 1) + r, b = ((c + 1) % cols) * (rows + 1) + r;
    I.push(a, a + 1, b, a + 1, b + 1, b);
  }
  const n = P.length / 3, si = new Uint16Array(n * 4), sw = new Float32Array(n * 4);
  sk.forEach((q, i) => writeSkin(si, sw, i, q));
  return { positions: new Float32Array(P), indices: new Uint32Array(I), skinIndex: si, skinWeight: sw, fringe: new Float32Array(fr) };
}

function ball(host, center, radii) {
  const g0 = new THREE.IcosahedronGeometry(1, 3);
  g0.deleteAttribute('normal'); g0.deleteAttribute('uv');
  const g = mergeVertices(g0), p = g.attributes.position.array, n = p.length / 3, P = new Float32Array(p.length);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) P[i * 3 + c] = center[c] + p[i * 3 + c] * radii[c];
  const si = new Uint16Array(n * 4), sw = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) { si[i * 4] = BONE.Bip01_Head; sw[i * 4] = 1; }
  return { positions: P, indices: new Uint32Array(g.index.array), skinIndex: si, skinWeight: sw, fringe: new Float32Array(n).fill(1) };
}

/** Hair and beard meshes for a character. `hat` presses the hair flat under its brim. */
export function buildHair(character, { hat = null } = {}) {
  const { host, params: p } = character;
  if (!host.head) return [];
  const style = HAIR_STYLES[p.hair.style] || HAIR_STYLES.crop, out = [];
  // A raised hood hides the hair entirely (the beard stays).
  if (style.groom && !(hat && hat.hood)) out.push(...groom(character, style, hat));
  if (['full', 'goatee', 'moustache'].includes(p.beard)) out.push(...beard(character, p.beard));
  return out;
}

function groom(character, style, hat) {
  const { host, params: p, skeleton } = character, L = host.landmarks;
  const S = skullMap(host, !!style.ears), { c, k } = S, g = { ...style.groom }, r = rng(((p.seed || 1) * 2654435761) >>> 0 || 7);
  const flip = (p.seed || 1) % 3 === 0 && g.part ? -1 : 1; // some part their hair on the other side
  if (g.part) g.part *= flip;
  const rows = g.rows ?? 4, hangs = g.flow === 'fall' || !!style.tail;
  const ctx = { S, g, L, wall: hangs ? bodyWall(character) : null, tail: style.tail };
  const line = (q) => hairlineField(style.scalp, q[0], q[1], q[2], L, k);
  const brim = L.eyeY + 0.035 * k;
  const press = hat ? (q) => 1 - 0.85 * smoothstep(brim - 0.02 * k, brim + 0.01 * k, q[1]) : null;
  const strips = new Strips(host, S);
  const stature = p.height / 1.7;
  const lengthAt = (q, tie) => {
    if (tie) return len3([tie[0] - q[0], tie[1] - q[1], tie[2] - q[2]]) * k * 1.12;
    const up = smoothstep(-0.02, 0.07, q[1]);
    return (g.len[0] + (g.len[1] - g.len[0]) * up) * (hangs ? 0.5 * k + 0.5 * stature : k);
  };
  const strand = (root, opt = {}) => {
    const q = add(root, c, -1).map((v) => v / k), tie = g.flow === 'tie' ? tieOf(q, g) : null, up = smoothstep(0, 0.075, q[1]);
    return comb(ctx, root, { length: lengthAt(q, tie) * (opt.grow ?? 1), layer: opt.layer ?? 0.5, lift: g.lift[0] + (g.lift[1] - g.lift[0]) * up, jitter: opt.jitter ?? [0, 0, 0], front: opt.front, splay: opt.splay, phase: opt.phase, rows: opt.rows ?? rows, cutY: opt.cutY, flat: press });
  };
  const cards = character.hairCards !== false, density = character.hairDensity ?? 1, wide = density ** -0.7;
  // Hair drawn back to a tie goes over the ear, never across it.
  const ear = [L.earR[1] - c[1], L.earR[2] - c[2]].map((v) => v / k);
  const crossesEar = (q) => {
    const tie = tieOf(q, g), t = (q[2] - ear[1]) / (q[2] - tie[2] || 1);
    return q[2] > ear[1] - 0.012 && q[1] + (tie[1] - q[1]) * clamp(t, 0, 1) < ear[0] + 0.036;
  };
  if (cards) {
    const tone = () => 0.86 + 0.28 * r();
    for (const [root, , dens] of rootsOn(host, Math.round(g.n * density), (q) => line(q), r, 0.12)) {
      const q = add(root, c, -1).map((v) => v / k), up = smoothstep(-0.02, 0.085, q[1]);
      if (g.flow === 'tie' && crossesEar(q)) continue;
      // Hair rooted higher lies over the hair below it; the last strands are the loose top ones.
      const fly = r() < 0.07, layer = fly ? 1 + 0.18 * r() : (hangs || g.flow === 'side' || g.flow === 'swept' ? 0.2 + 0.8 * up * (0.55 + 0.45 * r()) : r() ** 0.7) * (0.55 + 0.45 * Math.min(1, dens / 2));
      const m = g.messy * (fly ? 1.8 : 1), edge = clamp(0.35 + dens * 0.4, 0.4, 1);
      const o = { layer, grow: (0.78 + 0.34 * r()) * (g.flow === 'tie' ? 1 : hangs ? 0.7 + 0.3 * edge : edge), jitter: [(r() - 0.5) * m, (r() - 0.5) * m, (r() - 0.5) * m], front: g.front && q[2] > -0.034 && r() < 0.85, splay: r() * 2 - 1, phase: Math.sign(q[0]) + r() * 1.4, cutY: L.eyeY + 0.024 * k };
      if (g.front && Math.abs(p.seed % 5) < 2) o.front = false; // two in five wear it all behind
      let pts = null;
      for (let tries = 0; !pts && tries < 5; tries++) { pts = strand(root, o); o.grow *= 0.74; }
      if (!pts || (hat && pts.every((v) => v[1] > brim))) continue;
      strips.add(pts, {
        width: g.width * k * wide * (0.75 + 0.5 * r()) * (fly ? 0.7 : 1) * (0.5 + 0.5 * Math.min(1, dens / 1.2)), column: g.tex === 'coil' ? 0.75 : fly ? 0.5 : layer < 0.45 ? 0 : r() < 0.55 ? 0 : 0.25,
        shade: tone() * (0.5 + 0.5 * smoothstep(0, 0.75, layer)), roll: (r() - 0.5) * (g.curl ? 2.2 : 0.35 + g.messy), rootShade: dens < 0.8 ? 0.85 : 0.5,
        curl: g.curl, turns: g.turns, phase: r() * 6.28, taper: g.flow === 'tie' ? 0.45 : 0.75,
      });
    }
  }
  // The shell: the scalp raised to the middle of the hair, and sheets for what hangs from it.
  const parts = [];
  const shrink = hat ? 0.15 : 1, under = !cards ? 0.7 : g.curl ? 0.6 : 0.26; // keep below the strands
  parts.push(headShell(host, (q) => line(q) - 0.25, { offset: g.vol[0] * under * shrink, top: (g.vol[1] - g.vol[0]) * under * shrink, smooth: 4, fringe: 0.012, curl: g.curl && !hat ? g.curl * 0.6 : 0 }));
  if (g.flow === 'fall') {
    const lines = [], N = 34;
    for (let i = 0; i <= N; i++) {
      const th = 1.02 + (2 * Math.PI - 2.04) * (i / N), ph = 0.52, u = [Math.cos(ph) * Math.sin(th), Math.sin(ph), Math.cos(ph) * Math.cos(th)];
      lines.push(strand(add(c, u, S.radius(u)), { layer: 0.45, grow: 0.88 + 0.07 * noise3(i * 0.7, p.seed % 97, 1), rows: 14 }));
    }
    parts.push(sheet(host, lines));
  }
  const ties = (g.tie || []).map((t) => { const u = unit(t), R = S.radius(u) + (g.vol[1] * 0.6 + 0.004) * k; return { at: add(c, u, R), out: unit([u[0], u[1] * 0.4 + 0.1, u[2]]) }; });
  if (style.tail) for (const { at, out } of ties) {
    const T = style.tail, L0 = T.len * (0.5 * k + 0.5 * stature);
    if (cards) for (let i = 0; i < T.n * density; i++) {
      const a = r() * 6.28, s = Math.sqrt(r()), pts = tailPath(ctx, at, out, a, s, L0 * (0.72 + 0.34 * r()), rows, r);
      strips.add(pts, { width: 0.012 * k * wide * (0.8 + 0.5 * r()), column: s > 0.75 && r() < 0.4 ? 0.25 : 0, shade: (0.55 + 0.45 * s) * (0.88 + 0.24 * r()), rootShade: 0.75, roll: (r() - 0.5) * 0.9, taper: 0.7,
        out: (q) => unit(add(q, [at[0] * 1.15, q[1], at[2] + out[2] * 0.03 * k], -1)) });
    }
    parts.push(sheet(host, Array.from({ length: 12 }, (_, i) => tailPath(ctx, at, out, (i / 12) * 6.2832, 0.72, L0 * 0.88, 12, () => 0.5)), true));
    parts.push(ball(host, at, [0.013 * k, 0.013 * k, 0.013 * k]));
  }
  if (style.bun && !(hat && hat.hidesHair)) for (const { at, out } of ties) {
    const R = style.bun.r * k, m = add(at, out, R * 0.55), axis = out, a = unit(cross(axis, [0.3, 1, 0])), b = cross(axis, a);
    if (cards) for (let i = 0; i < style.bun.n * density; i++) {
      // Wound round the axis, each turn a little further out than the last.
      const z = (r() * 2 - 1) * 0.9, th = r() * 6.28, span = 0.8 + 0.7 * r(), tilt = (r() - 0.5) * 0.7, rad = R * (0.9 + 0.13 * r()), pts = [];
      for (let j = 0; j <= rows; j++) {
        const w = th + (span * j) / rows, zz = clamp(z + (tilt * j) / rows, -0.97, 0.97), q = Math.sqrt(1 - zz * zz);
        pts.push(add(add(add(m, axis, zz * rad * 0.72), a, Math.cos(w) * q * rad), b, Math.sin(w) * q * rad));
      }
      strips.add(pts, { width: 0.0115 * k * wide, column: r() < 0.75 ? 0 : 0.25, shade: 0.78 + 0.3 * r(), rootShade: 0.85, taper: 0.4, bone: [[BONE.Bip01_Head, 1]], out: (q) => unit(add(q, m, -1)) });
    }
    parts.push(ball(host, m, [R * 0.88, R * 0.88, R * 0.7]));
  }
  const mat = hairMaterial(p.hair.color, { center: L.center });
  if (cards) { mat.color.multiplyScalar(0.7); mat.roughness = 0.85; mat.specularIntensity = 0.3; } // seen only between strands
  const out = [toMesh(merge(parts), mat, skeleton, 'hair')];
  const data = strips.data();
  if (data) out.push(stripMesh(data, p.hair.color, skeleton, 'hairCards', rows));
  return out;
}

function beard(character, kind) {
  const { host, params: p, skeleton } = character, L = host.landmarks, k = L.H / 0.235, n = L.nose;
  const field = ([x, y, z]) => beardField(kind, x, y, z, L, k);
  const full = kind === 'full', out = [];
  const shell = headShell(host, (q) => field(q) - (full ? 1.3 : 0.7), { offset: full ? 0.0018 : 0.0012, top: 0, smooth: 3, fringe: 0.018, curl: 0.0008 });
  const mat = hairMaterial(p.hair.color, { center: [0, L.mouthY, L.center[2]], freq: 140, kind: 'beard' });
  mat.color.multiplyScalar(0.62);
  // Up close the strands stand on painted roots; from afar the shell is all there is.
  if (character.hairCards === false) { if (shell) out.push(toMesh(shell, mat, skeleton, 'beard')); return out; }
  const r = rng(((p.seed || 1) * 7919 + 517) >>> 0), S = { c: [0, L.mouthY + 0.02 * k, L.center[2] + 0.02 * k], k }, strips = new Strips(host, S), rows = 3;
  // Hairs this short must stay fine, or they read as specks: fewer of them show more painted roots.
  const density = character.hairDensity ?? 1, wide = density ** -0.25;
  const isLip = ([x, y, z]) => y > L.mouthY && Math.abs(x) < 0.036 * k && z > n[2] - 0.04 * k;
  // The lip gets a sowing of its own: finer, closer hairs than the jaw's.
  const jaw = kind === 'moustache' ? [] : rootsOn(host, (full ? 3000 : 900) * density, (q) => (isLip(q) ? -1 : field(q)), r, 0.12);
  const lips = rootsOn(host, 950 * density, (q) => (isLip(q) ? field(q) * 1.6 : -1), r, 0.3);
  for (const [root, nrm, dens] of [...jaw, ...lips]) {
    const [x, y] = root, lip = isLip(root), ax = Math.abs(x);
    // Down and forward on the chin, back along the jaw, parted at the middle over the lip.
    const comb0 = lip ? [Math.sign(x || 1) * (0.35 + ax / (0.02 * k)), -0.9, 0] : [(x / k) * 3, -1, -0.35 * smoothstep(0.03 * k, 0.06 * k, ax)];
    const f = unit(add(unit(flat(comb0, nrm)), lip ? [(r() - 0.5) * 0.4, (r() - 0.5) * 0.25, 0] : [(r() - 0.5) * 0.7, (r() - 0.5) * 0.4, (r() - 0.5) * 0.5]));
    const len = lip
      ? Math.min(0.0085 * k, 0.0025 * k + Math.max(0, y - L.mouthY - 0.004 * k) * (1 + ax / (0.03 * k))) * (0.75 + 0.4 * r()) // trimmed clear of the mouth
      : (full ? 0.0085 + 0.006 * (1 - smoothstep(L.chinY, L.mouthY, y)) : 0.0075) * k * (0.6 + 0.7 * r()) * clamp(0.3 + dens * 0.35, 0.3, 1);
    let d = unit(add(f, nrm, lip ? 0.16 : 0.14 + 0.24 * r())), q = add(root, nrm, 0.0003 * k);
    const pts = [q];
    for (let i = 1; i <= rows; i++) { d = unit(add(d, [0, -0.2, 0])); q = add(q, d, len / rows); pts.push(q); }
    strips.add(pts, { width: (lip ? 0.0024 : 0.0021 + 0.0011 * Math.min(1, dens)) * k * wide * (0.7 + 0.6 * r()), column: dens > 0.6 && r() < 0.7 ? 0.25 : 0.5, shade: 0.7 + 0.45 * r(), rootShade: 0.9, roll: (r() - 0.5) * (lip ? 0.6 : 1.2), out: () => nrm });
  }
  // Beards move with the jaw, so each strip takes the skin weights of the head.
  const data = strips.data();
  if (data) {
    for (let i = 0; i < data.positions.length / 3; i++) writeSkin(data.skinIndex, data.skinWeight, i, [[BONE.Bip01_Head, 1]]);
    const m = stripMesh(data, p.hair.color, skeleton, 'beardCards', rows, { gloss: 0 });
    // Light reaches the skin between hairs this sparse and comes back through them.
    m.material.color.lerp(new THREE.Color(p.skin), density < 1 ? 0.2 : 0.1);
    out.push(m);
  }
  return out;
}
