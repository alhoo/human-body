// Procedural 3D layered hair geometry from the data-driven groom compiler (`hairGroom.js`),
// biophysical eumelanin / pheomelanin + age-driven greying pigment model, and Marschner R/TT/TRT +
// dual-scattering multiple-scattering strand BRDF with soft self-shadowing.

import * as THREE from 'three';
import { BONE } from './vendor/bases.js';
import { clamp, rng, smoothstep, writeSkin } from './vendor/geometry.js';
import { calmHair } from './vendor/hairline.js';
import { skinned } from './vendor/meshUtils.js';
import {
  compileHairGroom,
  evaluateScalpCoverage,
  partLineAt,
  realisticHairlineField,
  scalpUvAt,
} from './hairGroom.js';
import { HAIR_STYLE_SPECS, resolveHairStyleSpec } from './hairStyles.js';

export {
  HAIR_STYLE_SPECS,
  compileHairGroom,
  evaluateScalpCoverage,
  partLineAt,
  realisticHairlineField,
  resolveHairStyleSpec,
  scalpUvAt,
};

const len3 = (a) => Math.hypot(a[0], a[1], a[2]) || 1e-9;
const unit = (a) => { const l = len3(a); return [a[0] / l, a[1] / l, a[2] / l]; };
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const add = (a, b, s = 1) => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s];
const flat = (a, n) => add(a, n, -dot(a, n));
const mix = (a, b, t) => a + (b - a) * t;

/** A hair without pigment, linear: a dull silver among dark hairs, near white on a head that has mostly gone grey. */
const greyAt = (share) => { const v = mix(0.36, 0.68, smoothstep(0.2, 0.7, share)); return [v, v * 0.975, v * 0.93]; };

let _clumpTex = null;

/**
 * Biophysical hair melanin chromophore absorption model (d'Eon et al. 2011):
 *   sigma_a(lambda) = eumelanin * [0.419, 0.697, 1.37] + pheomelanin * [0.187, 0.4, 1.05]
 *   reflectance R(lambda) = exp(-2 * sigma_a(lambda) * pathScale)
 */
export function melaninToLinearRgb(eumelanin, pheomelanin) {
  const eu = Math.max(0, eumelanin);
  const ph = Math.max(0, pheomelanin);
  const sr = eu * 0.419 + ph * 0.187;
  const sg = eu * 0.697 + ph * 0.400;
  const sb = eu * 1.370 + ph * 1.050;
  return [
    clamp(Math.exp(-1.55 * sr), 0.008, 0.96),
    clamp(Math.exp(-1.55 * sg), 0.006, 0.94),
    clamp(Math.exp(-1.55 * sb), 0.005, 0.92),
  ];
}

/** Fit biophysical (eumelanin, pheomelanin) concentrations from a target hex or `{ eumelanin, pheomelanin }` spec. */
export function inferMelaninFromColor(hexOrSpec) {
  if (hexOrSpec && typeof hexOrSpec === 'object' && ('eumelanin' in hexOrSpec || 'pheomelanin' in hexOrSpec)) {
    return { eumelanin: Math.max(0, hexOrSpec.eumelanin ?? 1.2), pheomelanin: Math.max(0, hexOrSpec.pheomelanin ?? 0.25) };
  }
  const c = new THREE.Color(hexOrSpec || '#1d1512');
  const r = Math.max(0.005, c.r), g = Math.max(0.004, c.g), b = Math.max(0.003, c.b);
  const ar = -Math.log(Math.min(0.99, r)) / 1.55;
  const ag = -Math.log(Math.min(0.99, g)) / 1.55;
  const det = 0.419 * 0.400 - 0.187 * 0.697;
  let eu = (0.400 * ar - 0.187 * ag) / det;
  let ph = (-0.697 * ar + 0.419 * ag) / det;
  if (ph < 0) { ph = 0; eu = (ar * 0.419 + ag * 0.697) / (0.419 ** 2 + 0.697 ** 2); }
  if (eu < 0) { eu = 0; ph = (ar * 0.187 + ag * 0.400) / (0.187 ** 2 + 0.400 ** 2); }
  void b;
  return { eumelanin: clamp(eu, 0, 8), pheomelanin: clamp(ph, 0, 6) };
}

/** Physiological age-driven grey/white unpigmented keratin fiber fraction. */
export function greyFractionForAge(age = 30, explicitGrey = null) {
  if (typeof explicitGrey === 'number') return clamp(explicitGrey, 0, 1);
  if (!(age > 36)) return 0;
  return clamp(((age - 36) / 46) ** 1.45 * 0.78, 0, 0.92);
}

/**
 * 1024x512 RGBA procedural hair clump atlas with 4 columns:
 *   col 0 (0.00..0.25): dense multi-layered inner-volume lock (>85% mid-shaft opacity, tapers before v=1.0)
 *   col 1 (0.25..0.50): parted mid/outer clump (~68% coverage, natural fiber grooves & breakup tips)
 *   col 2 (0.50..0.75): wispy breakup / hairline baby-hair lock (~36% coverage, soft root & staggered tips)
 *   col 3 (0.75..1.00): 3 ultra-fine loose flyaway filaments
 */
export function hairClumpTexture() {
  if (_clumpTex) return _clumpTex;
  const W = 1024, H = 512, CW = 256, r = rng(19487);
  const alpha = new Float32Array(W * H);
  const shade = new Float32Array(W * H).fill(0.58);

  const cols = [
    { n: 110, lo: 0.74, hi: 0.992, w: 2.80, pull: 0.50, rootFade: 0.0, start: 0.0, locks: 8, tone: 0.30 },
    { n: 64, lo: 0.66, hi: 0.985, w: 2.05, pull: 0.72, rootFade: 0.032, start: 0.018, locks: 7, tone: 0.40 },
    { n: 26, lo: 0.52, hi: 0.960, w: 1.55, pull: 0.78, rootFade: 0.038, start: 0.020, locks: 5, tone: 0.36 },
    { n: 3, lo: 0.66, hi: 0.980, w: 1.15, pull: 0.14, rootFade: 0.025, start: 0.006, locks: 3, tone: 0.10 },
  ];

  cols.forEach((cfg, col) => {
    // A card is a handful of locks lying side by side. They differ in tone and in length, so the card still reads as
    // hair (streaks, a ragged end) when it is so small on screen that its single fibres average out.
    const locks = Array.from({ length: cfg.locks }, (_, j) => ({
      x: 10 + ((j + 0.5 + (r() - 0.5) * 0.42) / cfg.locks) * (CW - 20),
      tone: 1 - cfg.tone * r(),
      long: 0.70 + 0.30 * r(),
    }));
    for (let s = 0; s < cfg.n; s++) {
      const u0 = cfg.n <= 4
        ? 0.28 + 0.44 * (s / Math.max(1, cfg.n - 1)) + (r() - 0.5) * 0.10
        : (s + 0.5 + (r() - 0.5) * 1.25) / cfg.n;
      const x0 = 8 + clamp(u0, 0.015, 0.985) * (CW - 16);
      const start = cfg.start * r();
      const lock = locks.reduce((a, b) => (Math.abs(b.x - x0) < Math.abs(a.x - x0) ? b : a));
      const end = (cfg.lo + (cfg.hi - cfg.lo) * (r() ** 0.70)) * lock.long;
      const wid = cfg.w * (0.68 + 0.64 * r());
      const tone = (0.76 + 0.24 * r()) * lock.tone;
      const tipX = mix(x0, lock.x, cfg.pull * (0.70 + 0.30 * r())) + (r() - 0.5) * 9;
      const splayEnd = (r() - 0.5) * 14;
      const ph = r() * Math.PI * 2;
      const wob = (1.0 + r() * 2.8) * (col >= 2 ? 1.35 : 1);

      const yStart = Math.max(0, Math.floor(start * H));
      const yEnd = Math.min(H - 2, Math.ceil(end * H));
      for (let y = yStart; y <= yEnd; y++) {
        const t = y / (H - 1);
        const u = clamp((t - start) / Math.max(0.08, end - start), 0, 1);
        const xc = mix(x0, tipX, u ** 1.35) + splayEnd * Math.max(0, u - 0.68) ** 1.7 + wob * Math.sin(t * 8.5 + ph) * u;
        const rootEnv = cfg.rootFade > 0 ? smoothstep(0, cfg.rootFade, t - start + 0.001) : 1.0;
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
          const prevA = alpha[o];
          alpha[o] = 1 - (1 - prevA) * (1 - cov);
          if (cov >= prevA * 0.82) {
            shade[o] = mix(shade[o], cyl, clamp(cov * 0.88, 0.25, 0.92));
          }
        }
      }
    }
  });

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
      const y0 = Math.min(h - 1, y * 2) * w, y1 = Math.min(h - 1, y * 2 + 1) * w;
      for (let x = 0; x < nw; x++) {
        const x0 = Math.min(w - 1, x * 2), x1 = Math.min(w - 1, x * 2 + 1);
        const o00 = y0 + x0, o10 = y0 + x1, o01 = y1 + x0, o11 = y1 + x1;
        const a00 = a[o00], a10 = a[o10], a01 = a[o01], a11 = a[o11];
        const w00 = a00 + 0.02, w10 = a10 + 0.02, w01 = a01 + 0.02, w11 = a11 + 0.02;
        na[y * nw + x] = (a00 + a10 + a01 + a11) * 0.25;
        ns[y * nw + x] = (s[o00] * w00 + s[o10] * w10 + s[o01] * w01 + s[o11] * w11) / (w00 + w10 + w01 + w11);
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

class HairBuilder {
  constructor(host, S) {
    this.host = host;
    this.S = S;
    this.P = [];
    this.N = [];
    this.UV = [];
    this.C = [];
    this.HT = [];
    this.I = [];
    this.SI = [];
    this.SW = [];
    this.ribbonGroups = [];
    this.ribbonRowCounts = [];
    this.neckY = host.joints[BONE.Bip01_Neck][1];
  }

  outDir(p, outCenter) {
    if (outCenter) return unit([p[0] - outCenter[0], p[1] - outCenter[1], p[2] - outCenter[2]]);
    const c = this.S.c;
    return unit([p[0] - c[0], Math.max(0, p[1] - c[1]), p[2] - c[2]]);
  }

  addRibbon(pts, {
    width, col = 0, shade = 1, layer = 0.5, roll = 0, taper = 0.82, rootAO = 0.48, twist = 0,
    pigment = null, balayage = null, hlStart = 0.28, hlAmp = 0.7, rootSoft = 0,
    group = 0, rigidHead = false, outCenter = null, isGrey = false, grey = null,
  }) {
    if (pts.length > 2 && !rigidHead && !outCenter) {
      const lerp3 = (a, b, f) => [mix(a[0], b[0], f), mix(a[1], b[1], f), mix(a[2], b[2], f)];
      const out = [pts[0]];
      for (let i = 1; i < pts.length; i++) {
        if (i <= 2) out.push(lerp3(pts[i - 1], pts[i], 0.5));
        out.push(pts[i]);
      }
      const { c, radius } = this.S, k = this.S.k ?? 1;
      pts = out.map((p, i) => {
        const e = [p[0] - c[0], p[1] - c[1], p[2] - c[2]], er = len3(e), v = [e[0] / er, e[1] / er, e[2] / er];
        if (v[1] < -0.45) return p;
        const want = radius(v) + (i ? 0.0010 : 0.0005) * k;
        return er < want ? [c[0] + v[0] * want, c[1] + v[1] * want, c[2] + v[2] * want] : p;
      });
    }
    const rows = pts.length - 1;
    if (rows < 1) return;
    this.ribbonGroups.push(group);
    this.ribbonRowCounts.push(rows + 1);

    const arc = [0];
    for (let i = 1; i <= rows; i++) {
      arc.push(arc[i - 1] + len3([pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1], pts[i][2] - pts[i - 1][2]]));
    }
    const total = arc[rows] || 1e-9;
    const rootLen = Math.min(0.28 * total, 0.018 * (this.S.k ?? 1));
    const rootShadeLen = Math.min(0.30 * total, 0.022 * (this.S.k ?? 1));
    const base = this.P.length / 3;
    const u0 = col * 0.25 + 0.004, u1 = col * 0.25 + 0.246;
    const bHead = BONE.Bip01_Head, bNeck = BONE.Bip01_Neck, bSpine = BONE.Bip01_Spine2;

    for (let i = 0; i <= rows; i++) {
      const t = arc[i] / total;
      const p = pts[i];
      const a = pts[Math.max(0, i - 1)], b = pts[Math.min(rows, i + 1)];
      const tang = unit([b[0] - a[0], b[1] - a[1], b[2] - a[2]]);
      const out = this.outDir(p, outCenter);
      let n = unit(flat(out, tang));
      let side = cross(tang, n);
      const ang = roll + twist * t;
      if (ang) {
        const ca = Math.cos(ang), sa = Math.sin(ang);
        const n2 = [n[0] * ca + side[0] * sa, n[1] * ca + side[1] * sa, n[2] * ca + side[2] * sa];
        side = [side[0] * ca - n[0] * sa, side[1] * ca - n[1] * sa, side[2] * ca - n[2] * sa];
        n = n2;
      }

      const fan = smoothstep(0, rootLen, arc[i]);
      const rootA = rootSoft > 0 ? mix(0.04, 1.0, smoothstep(0, rootSoft, arc[i])) : 1.0;
      const hw = 0.5 * width * (0.68 + 0.32 * fan) * (1 - taper * (t ** 1.85));
      const domeMix = mix(0.88, 0.45, smoothstep(0.0, 0.42, t));
      const m = unit(add(n, out, domeMix * 2.2));
      const sideTilt = mix(0.10, 0.28, smoothstep(0.0, 0.42, t));
      const nl = unit(add(m, side, -sideTilt));
      const nr = unit(add(m, side, sideTilt));

      this.P.push(
        p[0] - side[0] * hw, p[1] - side[1] * hw, p[2] - side[2] * hw,
        p[0] + side[0] * hw, p[1] + side[1] * hw, p[2] + side[2] * hw,
      );
      this.N.push(nl[0], nl[1], nl[2], nr[0], nr[1], nr[2]);
      this.UV.push(u0, t, u1, t);
      this.HT.push(tang[0], tang[1], tang[2], layer, tang[0], tang[1], tang[2], layer);

      if (isGrey && pigment) {
        const layerAO = 0.74 + 0.26 * smoothstep(0, 0.92, layer);
        const rootGrow = mix(Math.max(rootAO, 0.72), 1, smoothstep(0, rootShadeLen, arc[i]));
        const gVal = 0.88 * shade * layerAO * rootGrow;
        const cr = mix(pigment[0], grey[0], 0.86) * gVal;
        const cg = mix(pigment[1], grey[1], 0.86) * gVal;
        const cb = mix(pigment[2], grey[2], 0.86) * gVal;
        this.C.push(cr, cg, cb, rootA, cr, cg, cb, rootA);
      } else if (balayage) {
        const { rootC, midC, hiC } = balayage;
        const uMid = smoothstep(hlStart * 0.45, Math.min(0.95, hlStart + 0.36), t);
        const uHi = smoothstep(hlStart, Math.min(0.99, hlStart + 0.48), t) * hlAmp;
        const layerAO = 0.70 + 0.30 * smoothstep(0.0, 0.90, layer);
        const rootGrow = (0.64 + 0.36 * rootAO) + (1 - (0.64 + 0.36 * rootAO)) * smoothstep(0, rootShadeLen, arc[i]);
        const gain = shade * layerAO * rootGrow;
        const cr = mix(mix(rootC[0], midC[0], uMid), hiC[0], uHi) * gain;
        const cg = mix(mix(rootC[1], midC[1], uMid), hiC[1], uHi) * gain;
        const cb = mix(mix(rootC[2], midC[2], uMid), hiC[2], uHi) * gain;
        this.C.push(cr, cg, cb, rootA, cr, cg, cb, rootA);
      } else if (pigment) {
        const layerAO = 0.76 + 0.24 * smoothstep(0, 0.92, layer);
        const rootGrow = mix(Math.max(rootAO, 0.70), 1, smoothstep(0, rootShadeLen, arc[i]));
        const tipWarm = 0.95 + 0.14 * smoothstep(0.45, 1.0, t);
        const v = 0.90 * shade * layerAO * rootGrow * tipWarm;
        this.C.push(
          pigment[0] * v, pigment[1] * v * 0.99, pigment[2] * v * 0.98, rootA,
          pigment[0] * v, pigment[1] * v * 0.99, pigment[2] * v * 0.98, rootA,
        );
      } else {
        const layerAO = 0.76 + 0.24 * smoothstep(0, 0.92, layer);
        const rootGrow = mix(Math.max(rootAO, 0.70), 1, smoothstep(0, rootShadeLen, arc[i]));
        const tipWarm = 0.95 + 0.14 * smoothstep(0.45, 1.0, t);
        const v = 0.90 * shade * layerAO * rootGrow * tipWarm;
        this.C.push(v, v * 0.99, v * 0.98, rootA, v, v * 0.99, v * 0.98, rootA);
      }

      if (rigidHead) {
        this.SI.push(bHead, 0, 0, 0, bHead, 0, 0, 0);
        this.SW.push(1, 0, 0, 0, 1, 0, 0, 0);
      } else {
        const wh = smoothstep(this.neckY - 0.035, this.neckY + 0.055, p[1]);
        const wn = (1 - wh) * 0.38, ws = (1 - wh) * 0.62;
        this.SI.push(bHead, bSpine, bNeck, 0, bHead, bSpine, bNeck, 0);
        this.SW.push(wh, ws, wn, 0, wh, ws, wn, 0);
      }

      if (i > 0) {
        const v0 = base + (i - 1) * 2;
        this.I.push(v0, v0 + 1, v0 + 2, v0 + 1, v0 + 3, v0 + 2);
      }
    }
  }

  buildGeometry() {
    if (!this.I.length) return null;
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(this.P, 3));
    g.setAttribute('normal', new THREE.Float32BufferAttribute(this.N, 3));
    g.setAttribute('uv', new THREE.Float32BufferAttribute(this.UV, 2));
    g.setAttribute('color', new THREE.Float32BufferAttribute(this.C, 4));
    g.setAttribute('hairTang', new THREE.Float32BufferAttribute(this.HT, 4));
    g.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(this.SI, 4));
    g.setAttribute('skinWeight', new THREE.Float32BufferAttribute(this.SW, 4));
    g.setIndex(new THREE.Uint32BufferAttribute(this.I, 1));
    g.userData.ribbonGroups = Uint8Array.from(this.ribbonGroups);
    g.userData.ribbonRowCounts = Uint16Array.from(this.ribbonRowCounts);
    return g;
  }
}

/** One size of the clump map finer than the screen asks for: averaged down to the pixel, a card of hair is a flat chip. */
export const HAIR_MAP_GLSL = /* glsl */`
#ifdef USE_MAP
  diffuseColor *= texture2D( map, vMapUv, -1.0 );
#endif
`;

// Marschner R / TT / TRT longitudinal + azimuthal fiber scattering + Dual-Scattering multiple-scatter approximation
const HAIR_ANISO_GLSL = /* glsl */`
varying vec3 vHairDir;
varying float vHairLayer;
varying vec2 vHairUv;

void RE_Direct_Hair( const in IncidentLight directLight, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in PhysicalMaterial material, inout ReflectedLight reflectedLight ) {
  vec3 L = directLight.direction;
  vec3 V = geometryViewDir;
  vec3 N = geometryNormal;
  vec3 T = normalize( vHairDir );

  // Dual-scattering multiple-scattering diffuse + forward pigment transmittance (Zinke et al. 2008)
  float rawNdl = dot( N, L );
  float pigmentLuma = clamp( dot( material.diffuseColor, vec3( 0.3333 ) ), 0.005, 1.0 );
  float multiScatter = 1.0 + 0.30 * sqrt( pigmentLuma );
  float wrapDiff = clamp( ( rawNdl + 0.34 ) / 1.34, 0.0, 1.0 );
  reflectedLight.directDiffuse += wrapDiff * multiScatter * directLight.color * BRDF_Lambert( material.diffuseContribution ) * ( 0.62 + 0.38 * vHairLayer );

  // Marschner R (cuticle reflection), TRT (colored internal bounce), and TT (forward azimuthal transmission)
  vec3 H = normalize( L + V );
  float fiberJitter = ( fract( sin( floor( vHairUv.x * 340.0 ) * 127.1 ) * 43758.5453 ) - 0.5 ) * 0.075;
  vec3 T_R = normalize( T - N * ( 0.085 + fiberJitter ) );
  vec3 T_TRT = normalize( T + N * ( 0.145 + fiberJitter * 1.15 ) );
  vec3 T_TT = normalize( T - N * 0.042 );

  float thR = dot( T_R, H );
  float thTRT = dot( T_TRT, H );
  float thTT = dot( T_TT, L - V );
  float sinR = sqrt( max( 0.0, 1.0 - thR * thR ) );
  float sinTRT = sqrt( max( 0.0, 1.0 - thTRT * thTRT ) );
  float sinTT = sqrt( max( 0.0, 1.0 - min( 1.0, 0.25 * thTT * thTT ) ) );

  vec3 Lperp = L - T * dot( L, T );
  vec3 Vperp = V - T * dot( V, T );
  float cosPhi = dot( Lperp, Vperp ) / max( 1e-4, length( Lperp ) * length( Vperp ) );
  float azR = sqrt( max( 0.0, 0.5 + 0.5 * cosPhi ) );
  float azTT = pow( max( 0.0, 0.5 - 0.5 * cosPhi ), 2.2 );

  float dirAtten = smoothstep( 0.02, 0.46, rawNdl );
  float outerMask = smoothstep( 0.24, 0.94, vHairLayer );
  float lobeR = pow( sinR, 76.0 ) * ( 0.55 + 0.45 * azR ) * dirAtten * ( 0.20 + 0.80 * outerMask );
  float lobeTRT = pow( sinTRT, 32.0 ) * dirAtten * ( 0.18 + 0.82 * outerMask );
  float lobeTT = pow( sinTT, 18.0 ) * azTT * smoothstep( 0.34, 1.0, vHairLayer );

  // Pigment-proportional TRT and restrained cuticle Fresnel prevent dark/black hair from blowing out to tan/silver glare.
  vec3 coolCuticle = vec3( 0.0155, 0.0150, 0.0145 ) * ( 0.42 + 0.58 * sqrt( pigmentLuma ) );
  vec3 warmInternal = material.diffuseColor * ( 0.56 + 0.24 * ( 1.0 - pigmentLuma ) ) + vec3( 0.0025, 0.0014, 0.0007 ) * sqrt( pigmentLuma );
  vec3 transColor = sqrt( max( vec3( 0.002 ), material.diffuseColor ) ) * 0.085;

  float backLight = pow( saturate( dot( -V, L ) * 0.55 + 0.45 ), 2.6 );
  float fresnelRim = pow( 1.0 - abs( dot( N, V ) ), 3.4 );
  float sinTL = sqrt( max( 0.0, 1.0 - dot( T, L ) * dot( T, L ) ) );
  float rimOuter = smoothstep( 0.40, 1.0, vHairLayer );
  vec3 rimScatter = ( coolCuticle * 0.72 + warmInternal * 0.75 + transColor * lobeTT ) * backLight * ( 0.30 + 0.70 * fresnelRim ) * sinTL * rimOuter * 0.55;

  reflectedLight.directSpecular += directLight.color * ( coolCuticle * lobeR + warmInternal * lobeTRT + rimScatter );
}
#undef RE_Direct
#define RE_Direct RE_Direct_Hair
`;

export function createHairStrandMaterial(hex, {
  alphaTest = 0.26,
  kind = 'clumps',
  vertexColorTint = false,
  deepOpacity = null,
} = {}) {
  const map = hairClumpTexture();
  let baseColor;
  if (vertexColorTint) {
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
    roughness: 0.58,
    metalness: 0,
    ior: 1.55,
    specularIntensity: 0.20,
    envMapIntensity: 0.10,
  });
  mat.userData.deepOpacity = deepOpacity;
  mat.onBeforeCompile = (shader) => {
    mat.userData.shader = shader;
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
      .replace('#include <map_fragment>', HAIR_MAP_GLSL)
      .replace('#include <lights_physical_pars_fragment>', `#include <lights_physical_pars_fragment>\n${HAIR_ANISO_GLSL}`);
  };
  mat.customProgramCacheKey = () => `hb-hair-${kind}-${alphaTest}-${vertexColorTint ? 1 : 0}`;

  const depthMat = new THREE.MeshDepthMaterial({
    depthPacking: THREE.RGBADepthPacking,
    map,
    alphaTest: Math.min(0.42, alphaTest + 0.05),
    side: THREE.DoubleSide,
  });
  return { mat, depthMat };
}

/**
 * Build production 3D hair meshes (`hair` + `hairCards`) from the data-driven groom compiler,
 * storing `character.hairGroom` (first-class guide rods + grouped ribbons) for fast simulation & GPU binding.
 */
export function buildRealisticHair(character, { groomSpec = null } = {}) {
  const { host, params, skeleton } = character;
  if (!host?.head) return null;

  const groom = compileHairGroom(character, groomSpec);
  character.hairGroom = groom;
  if (!groom || groom.empty) return [];

  const hex = params.hair?.color || '#1d1512';
  const balayage = params.hair?.highlights
    ? {
        rootC: new THREE.Color(params.hair.rootColor || hex).multiplyScalar(1.12).toArray(),
        midC: new THREE.Color(hex).multiplyScalar(1.12).toArray(),
        hiC: new THREE.Color(params.hair.highlights).multiplyScalar(1.06).toArray(),
      }
    : null;

  const explicitMelanin = params.hair?.eumelanin !== undefined || params.hair?.pheomelanin !== undefined;
  const melanin = inferMelaninFromColor(explicitMelanin ? params.hair : hex);
  const baseLinear = explicitMelanin
    ? melaninToLinearRgb(melanin.eumelanin, melanin.pheomelanin)
    : new THREE.Color().fromArray(calmHair(new THREE.Color(hex).toArray()))
      .multiplyScalar(1.18)
      .lerp(new THREE.Color(0x20140e), 0.12)
      .toArray();
  const baseLuma = 0.2126 * baseLinear[0] + 0.7152 * baseLinear[1] + 0.0722 * baseLinear[2];
  const age = character.person?.age ?? params.age ?? 30;
  const greyFrac = baseLuma > 0.35 && params.hair?.greyFraction === undefined
    ? 0
    : greyFractionForAge(age, params.hair?.greyFraction ?? (params.hair?.autoGrey === false ? 0 : null));
  const useVertexPigment = !!balayage || explicitMelanin || greyFrac > 0.005;
  const rGrey = rng(((params.seed || 1) * 1597334677 + 911) >>> 0 || 23);

  const grey = greyAt(greyFrac);
  const mainBuilder = new HairBuilder(host, groom.S);
  const fineBuilder = new HairBuilder(host, groom.S);

  // A card stands for dozens of hairs, so it takes on the mean of their colours; the single grey hairs lie on top, below.
  for (const rb of groom.mainRibbons) {
    const p0 = rb.pts[0];
    const templeBias = Math.abs(p0[0] - groom.S.xMid) > 0.045 * groom.S.k ? 1.35 : 0.85;
    const pale = greyFrac > 0 ? clamp(greyFrac * templeBias * mix(0.25 + 0.75 * rGrey(), 0.7 + 0.6 * rGrey(), smoothstep(0.2, 0.7, greyFrac)), 0, 0.96) : 0;
    mainBuilder.addRibbon(rb.pts, {
      ...rb,
      balayage,
      pigment: useVertexPigment ? baseLinear.map((v, d) => mix(v, grey[d], pale)) : null,
    });
  }

  for (const rb of groom.fineRibbons) {
    const p0 = rb.pts[0];
    const templeBias = Math.abs(p0[0] - groom.S.xMid) > 0.045 * groom.S.k ? 1.30 : 0.92;
    const isGrey = greyFrac > 0 && rGrey() < greyFrac * templeBias;
    fineBuilder.addRibbon(rb.pts, {
      ...rb,
      width: isGrey ? Math.min(rb.width, 0.0008 * groom.S.k) : rb.width,
      balayage: isGrey ? null : balayage,
      pigment: useVertexPigment ? baseLinear : null,
      isGrey,
      grey,
    });
  }

  const meshes = [];
  const mainGeo = mainBuilder.buildGeometry();
  if (mainGeo) {
    const { mat, depthMat } = createHairStrandMaterial(hex, {
      alphaTest: 0.26,
      kind: 'main',
      vertexColorTint: useVertexPigment,
    });
    const m = skinned(mainGeo, mat, skeleton, 'hair');
    m.customDepthMaterial = depthMat;
    m.castShadow = true;
    m.receiveShadow = true;
    meshes.push(m);
  }

  const fineGeo = fineBuilder.buildGeometry();
  if (fineGeo) {
    const { mat, depthMat } = createHairStrandMaterial(hex, {
      alphaTest: 0.18,
      kind: 'fine',
      vertexColorTint: useVertexPigment,
    });
    const m = skinned(fineGeo, mat, skeleton, 'hairCards');
    m.customDepthMaterial = depthMat;
    m.castShadow = true;
    m.receiveShadow = true;
    m.renderOrder = 1;
    meshes.push(m);
  }

  return meshes;
}
