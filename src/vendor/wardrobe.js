import { screenPrint } from './surfaces.js';
// Procedural wardrobe. A garment is a *pattern* (where it covers the body, how loose, which
// fabric) rather than a mesh: it is cut from the wearer's own surface at dress time, so the same
// outfit fits a toddler, a heavy senior or a robot. Covered skin is hidden to stop poke-through.

import * as THREE from 'three';
import { mergeVertices } from 'three/addons/utils/BufferGeometryUtils.js';
import { createEvenHems, edgesOf } from '../hems.js';
import { hoodDown } from '../hoodDown.js';
import { BONE, BONES } from './bases.js';
import {
  adjacency, clamp, clipByField, computeNormals, edgeDistance, fbm3, rng, smoothPositions, smoothstep, writeSkin,
} from './geometry.js';
import { skinned, withRestPosition } from './meshUtils.js';
import { buildHair, headShell } from './hair.js';
import { buildFootwear, buildSneakers } from './sneakers.js';
import { canTailor, layOver, tailor } from '../tailor/wear.js';
import { knitCap } from '../tailor/cap.js';

// ---------------------------------------------------------------------------
// Catalog
// ---------------------------------------------------------------------------

// `tailored`: cut from a pattern, sewn and draped on the wearer (src/tailor); the other numbers are for those who have no measurements to cut it by.
export const TOPS = {
  none: { label: 'None' },
  boxytee: { label: 'Oversized heavy tee', tailored: true, sleeve: 0.75, hem: 0.06, neck: 'crew', offset: 0.009, loose: 8, fabric: 'jersey', folds: 0.8, drape: 0.8, sleeveDrape: 0.9, sleeveTaper: 1.2 },
  scrubtop: { label: 'Scrub top', tailored: true, sleeve: 0.62, hem: 0.03, neck: 'v', depth: 0.1, offset: 0.008, loose: 7, fabric: 'cotton', folds: 0.9, drape: 0.8, sleeveDrape: 0.9, sleeveTaper: 1.15 },
  fieldjacket: { label: 'Field jacket', tailored: true, outer: true, sleeve: 2.0, hem: 0.03, neck: 'v', depth: 0.1, offset: 0.016, loose: 9, fabric: 'canvas', collar: 0.014, zip: true, openDefault: 0.8, folds: 1.3, drape: 0.95, sleeveDrape: 0.85, sleeveTaper: 0.95 },
  wooljacket: { label: 'Plaid wool jacket', tailored: true, outer: true, sleeve: 2.0, hem: 0.1, neck: 'v', depth: 0.1, offset: 0.018, loose: 9, fabric: 'wool', collar: 0.018, buttons: 5, openDefault: 0.8, folds: 1, drape: 0.95, sleeveDrape: 0.85, sleeveTaper: 0.95 },
  plaidshirt: { label: 'Plaid flannel shirt', tailored: true, sleeve: 1.97, hem: 0.03, neck: 'v', depth: 0.05, offset: 0.008, loose: 7, fabric: 'flannel', collar: 0.008, buttons: 7, folds: 1, drape: 0.8, sleeveDrape: 0.8, sleeveTaper: 0.9, pattern: 'plaid', pocket2: true },
  trench: { label: 'Trench coat', tailored: true, outer: true, sleeve: 2.03, hem: 0.16, neck: 'v', depth: 0.12, offset: 0.018, loose: 10, fabric: 'canvas', collar: 0.018, buttons: 6, openDefault: 0.8, folds: 1.4, drape: 0.95, sleeveDrape: 0.88, sleeveTaper: 0.9, skirt: { to: 1.18, flare: 0.068, ease: 0.014, pleats: 5 } },
  floraldress: { label: 'Floral dress', tailored: true, gown: true, sleeve: 0.4, hem: 0.36, neck: 'v', depth: 0.12, offset: 0.005, loose: 2, fabric: 'cotton', pattern: 'floral', drape: 0.4, skirt: { to: 1.0, flare: 0.12, ease: 0.014 } },
  runtop: { label: 'Running top', tailored: true, sleeve: 0, hem: 0.5, neck: 'scoop', offset: 0.003, loose: 0, fabric: 'jersey' },
  singlet: { label: 'Running singlet', tailored: true, sleeve: 0, hem: 0.4, neck: 'scoop', offset: 0.006, loose: 5, fabric: 'jersey', drape: 0.7 },
  tanktop: { label: 'Ribbed tank top', tailored: true, sleeve: 0, hem: 0.06, neck: 'scoop', offset: 0.004, loose: 1, fabric: 'jersey' },
  croptop: { label: 'Cropped long sleeve', tailored: true, sleeve: 1.96, hem: 0.47, neck: 'crew', offset: 0.004, loose: 1, fabric: 'jersey', sleeveTaper: 0.8 },
  tank: { label: 'Tank top', sleeve: -1, hem: 0.13, neck: 'scoop', depth: 0.075, offset: 0.004, loose: 1, fabric: 'jersey', drape: 0.15 },
  tee: { label: 'T-shirt', sleeve: 0.42, hem: 0.1, neck: 'crew', offset: 0.0045, loose: 3, fabric: 'jersey', folds: 0.6, drape: 0.4, sleeveDrape: 0.8, sleeveTaper: 1.05 },
  longsleeve: { label: 'Long sleeve', sleeve: 1.96, hem: 0.1, neck: 'crew', offset: 0.0045, loose: 3, fabric: 'jersey', folds: 0.6, drape: 0.4, sleeveDrape: 0.45, sleeveTaper: 0.8 },
  polo: { label: 'Polo', sleeve: 0.4, hem: 0.08, neck: 'v', depth: 0.045, offset: 0.005, loose: 3, fabric: 'pique', collar: 0.006, buttons: 3, drape: 0.45, sleeveDrape: 0.8, sleeveTaper: 1.05 },
  shirt: { label: 'Button shirt', sleeve: 1.97, hem: 0.05, neck: 'v', depth: 0.06, offset: 0.005, loose: 4, fabric: 'cotton', collar: 0.007, buttons: 7, folds: 0.8, drape: 0.6, sleeveDrape: 0.6, sleeveTaper: 0.82 },
  flannel: { label: 'Flannel shirt', sleeve: 1.97, hem: 0.03, neck: 'v', depth: 0.07, offset: 0.006, loose: 5, fabric: 'flannel', collar: 0.008, buttons: 7, folds: 1, drape: 0.7, sleeveDrape: 0.7, sleeveTaper: 0.84, pattern: 'plaid', pocket2: true },
  blouse: { label: 'Blouse', sleeve: 1.45, hem: 0.14, neck: 'scoop', depth: 0.05, offset: 0.005, loose: 6, fabric: 'silk', folds: 1, drape: 0.6, sleeveDrape: 0.7, sleeveTaper: 0.9 },
  sweater: { label: 'Sweater', sleeve: 1.99, hem: 0.1, neck: 'crew', offset: 0.008, loose: 6, fabric: 'knit', rib: true, folds: 0.8, drape: 0.6, sleeveDrape: 0.65, sleeveTaper: 0.85 },
  turtleneck: { label: 'Turtleneck', sleeve: 1.99, hem: 0.1, neck: 'turtle', offset: 0.007, loose: 4, fabric: 'knit', rib: true, drape: 0.4, sleeveDrape: 0.4, sleeveTaper: 0.8 },
  hoodie: { label: 'Hoodie', sleeve: 1.99, hem: 0.08, neck: 'crew', offset: 0.011, loose: 8, fabric: 'fleece', rib: true, hood: true, pocket: true, folds: 1, drape: 0.8, sleeveDrape: 0.8, sleeveTaper: 0.88 },
  jacket: { label: 'Jacket', sleeve: 2.0, hem: 0.06, neck: 'v', depth: 0.1, offset: 0.015, loose: 9, fabric: 'canvas', collar: 0.012, zip: true, folds: 1.2, drape: 0.85, sleeveDrape: 0.85, sleeveTaper: 0.9, pocket2: true },
  denimjacket: { label: 'Denim jacket', sleeve: 1.99, hem: 0.1, neck: 'v', depth: 0.1, offset: 0.014, loose: 8, fabric: 'denim', collar: 0.013, buttons: 6, folds: 1.1, drape: 0.75, sleeveDrape: 0.8, sleeveTaper: 0.86, pocket2: true, yoke: true },
  leather: { label: 'Leather jacket', sleeve: 2.0, hem: 0.1, neck: 'v', depth: 0.09, offset: 0.013, loose: 7, fabric: 'leather', collar: 0.012, zip: true, folds: 1.2, drape: 0.6, sleeveDrape: 0.7, sleeveTaper: 0.85 },
  workcoat: { label: 'Canvas work coat', sleeve: 2.0, hem: 0.04, neck: 'v', depth: 0.1, offset: 0.017, loose: 10, fabric: 'canvas', collar: 0.016, buttons: 5, folds: 1.3, drape: 0.95, sleeveDrape: 0.9, sleeveTaper: 0.92, pocket2: true, skirt: { to: 0.42, flare: 0.03, ease: 0.02 } },
  coat: { label: 'Long coat', sleeve: 2.02, hem: 0.18, neck: 'v', depth: 0.11, offset: 0.017, loose: 10, fabric: 'wool', collar: 0.014, buttons: 4, drape: 0.9, sleeveDrape: 0.85, sleeveTaper: 0.9, skirt: { to: 0.8, flare: 0.055, ease: 0.030 } },
  trenchcoat: { label: 'Street trench coat', sleeve: 2.03, hem: 0.16, neck: 'v', depth: 0.12, offset: 0.018, loose: 10, fabric: 'canvas', collar: 0.018, buttons: 6, folds: 1.4, drape: 0.95, sleeveDrape: 0.88, sleeveTaper: 0.9, pocket2: true, skirt: { to: 1.18, flare: 0.068, ease: 0.014, pleats: 5 } },
  cardigan: { label: 'Longline cardigan', sleeve: 1.98, hem: 0.18, neck: 'v', depth: 0.14, offset: 0.015, loose: 8, fabric: 'knit', rib: true, folds: 1.1, drape: 0.9, sleeveDrape: 0.82, sleeveTaper: 0.88, openDefault: 0.85, skirt: { to: 0.72, flare: 0.042, ease: 0.012 } },
  poncho: { label: 'Woven street poncho', sleeve: 0.45, hem: 0.28, neck: 'scoop', depth: 0.06, offset: 0.020, loose: 12, fabric: 'wool', folds: 1.5, drape: 1.0, sleeveDrape: 1.0, sleeveTaper: 1.25, skirt: { to: 0.62, flare: 0.072, ease: 0.015, pleats: 8 } },
  cape: { label: 'Urban rain cape', sleeve: 0.24, hem: 0.34, neck: 'v', depth: 0.08, offset: 0.019, loose: 11, fabric: 'canvas', hood: true, folds: 1.5, drape: 1.0, sleeveDrape: 1.0, sleeveTaper: 1.2, skirt: { to: 1.14, flare: 0.095, ease: 0.014, backArc: true, pleats: 8 } },
  raincoat: { label: 'Raincoat', sleeve: 2.03, hem: 0.16, neck: 'v', depth: 0.08, offset: 0.018, loose: 10, fabric: 'nylon', collar: 0.012, zip: true, folds: 1.4, drape: 0.95, sleeveDrape: 0.95, sleeveTaper: 0.95, hood: true, skirt: { to: 0.6, flare: 0.05, ease: 0.024 } },
  dress: { label: 'Dress', sleeve: 0.3, hem: 0.36, neck: 'scoop', depth: 0.06, offset: 0.004, loose: 2, fabric: 'cotton', drape: 0.4, skirt: { to: 1.0, flare: 0.07, ease: 0.012 } },
  sundress: { label: 'Sundress', sleeve: -1, hem: 0.36, neck: 'scoop', depth: 0.08, offset: 0.004, loose: 1, fabric: 'cotton', drape: 0.3, skirt: { to: 0.75, flare: 0.1, ease: 0.012 } },
  vest: { label: 'Safety vest', sleeve: -1, hem: 0.12, neck: 'v', depth: 0.14, offset: 0.012, loose: 6, fabric: 'canvas', hiVis: true, layer: true, drape: 0.6 },
};

export const BOTTOMS = {
  none: { label: 'None' },
  cargoshorts: { label: 'Cargo shorts', tailored: true, waist: 0.44, leg: 0.5, offset: 0.006, loose: 4, fabric: 'cotton', drape: 0.8, taper: 1.05 },
  bluejeans: { label: 'Blue jeans', tailored: true, waist: 0.4, leg: 1.98, offset: 0.0055, loose: 4, fabric: 'denim', folds: 0.9, drape: 0.7, taper: 0.82 },
  cargotrousers: { label: 'Cargo trousers', tailored: true, waist: 0.41, leg: 1.96, offset: 0.007, loose: 7, fabric: 'canvas', folds: 1.2, drape: 0.9, taper: 0.9, cargo: true },
  runshorts: { label: 'Running shorts', tailored: true, waist: 0.38, leg: 0.3, offset: 0.006, loose: 4, fabric: 'cotton', drape: 0.6, taper: 1.05 },
  tights: { label: 'Running tights', tailored: true, waist: 0.42, leg: 1.96, offset: 0.003, loose: 0, fabric: 'jersey', taper: 1 },
  shorttights: { label: 'Short tights', tailored: true, waist: 0.42, leg: 0.42, offset: 0.003, loose: 0, fabric: 'jersey', taper: 1 },
  sweatpants: { label: 'Sweatpants', tailored: true, waist: 0.39, leg: 1.96, offset: 0.008, loose: 6, fabric: 'fleece', cuff: true, folds: 1, drape: 0.8, taper: 0.85 },
  scrubpants: { label: 'Scrub trousers', tailored: true, waist: 0.41, leg: 1.95, offset: 0.007, loose: 7, fabric: 'cotton', folds: 1, drape: 0.9, taper: 0.95 },
  pleatedmini: { label: 'Pleated denim mini', tailored: true, open: true, waist: 0.325, leg: 0.3, offset: 0.008, loose: 6, fabric: 'denim' },
  shorts: { label: 'Shorts', waist: 0.3, leg: 0.42, offset: 0.006, loose: 4, fabric: 'cotton', drape: 0.8, taper: 1.05 },
  trousers: { label: 'Trousers', waist: 0.3, leg: 2.04, offset: 0.006, loose: 5, flare: 0.006, fabric: 'wool', crease: true, drape: 0.8, taper: 0.88 },
  jeans: { label: 'Jeans', waist: 0.27, leg: 2.03, offset: 0.0045, loose: 2, fabric: 'denim', folds: 0.9, drape: 0.65, taper: 0.8 },
  cargo: { label: 'Cargo pants', waist: 0.28, leg: 2.04, offset: 0.007, loose: 7, fabric: 'canvas', folds: 1.2, drape: 0.9, taper: 0.9, cargo: true },
  joggers: { label: 'Joggers', waist: 0.3, leg: 1.96, offset: 0.008, loose: 6, fabric: 'fleece', cuff: true, folds: 1, drape: 0.8, taper: 0.85 },
  leggings: { label: 'Leggings', waist: 0.31, leg: 1.97, offset: 0.004, loose: 0, fabric: 'jersey' },
  skirt: { label: 'Skirt', radial: true, waist: 0.33, to: 1.0, flare: 0.07, ease: 0.01, fabric: 'cotton' },
  miniskirt: { label: 'Miniskirt', radial: true, waist: 0.28, to: 0.45, flare: 0.035, ease: 0.008, fabric: 'denim' },
  maxiskirt: { label: 'Long skirt', radial: true, waist: 0.33, to: 1.85, flare: 0.13, ease: 0.012, fabric: 'silk', pleats: 14 },
  pleated: { label: 'Pleated skirt', radial: true, waist: 0.32, to: 0.8, flare: 0.08, ease: 0.01, fabric: 'wool', pleats: 22 },
  flaredskirt: { label: 'Flared circle skirt', radial: true, waist: 0.33, to: 1.15, flare: 0.115, ease: 0.012, fabric: 'silk', pleats: 18 },
  wrapskirt: { label: 'Draped wrap skirt', radial: true, waist: 0.32, to: 0.92, flare: 0.070, ease: 0.010, fabric: 'cotton', pleats: 10 },
};

export const SHOES = {
  none: { label: 'Barefoot' },
  sneakers: { label: 'Sneakers', collar: 1.93, offset: 0.006, sole: 0.024, fabric: 'canvas', laces: true },
  boots: { label: 'Boots', collar: 1.5, offset: 0.007, sole: 0.020, fabric: 'leather' },
  dress: { label: 'Dress shoes', collar: 1.985, offset: 0.0045, sole: 0.016, fabric: 'leather', shine: true },
  wellies: { label: 'Rain boots', collar: 1.3, offset: 0.01, sole: 0.020, fabric: 'rubber' },
  slippers: { label: 'Slippers', collar: 2.02, offset: 0.009, sole: 0.011, fabric: 'fleece' },
};

export const HATS = {
  none: { label: 'None' },
  beanie: { label: 'Beanie', knitted: true, fabric: 'knit', front: 0.05, back: -0.035, offset: 0.013, top: 0.012, cuff: true },
  bobble: { label: 'Bobble hat', knitted: true, fabric: 'knit', front: 0.05, back: -0.035, offset: 0.013, top: 0.016, cuff: true, bobble: 0.035 },
  cap: { label: 'Baseball cap', fabric: 'cotton', front: 0.065, back: 0.03, offset: 0.012, top: 0.008, crown: { box: 0.56, high: 0.020 }, brim: { width: 0.075, front: true, droop: 0.012 } },
  sunhat: { label: 'Sun hat', fabric: 'straw', front: 0.06, back: 0.025, offset: 0.016, top: 0.025, crown: { box: 0.36, high: 0.03, band: 0.026 }, brim: { width: 0.11, droop: 0.03 }, band: true },
  fedora: { label: 'Fedora', fabric: 'felt', front: 0.065, back: 0.03, offset: 0.02, top: 0.04, crown: { box: 0.26, high: 0.042, dent: 0.03, band: 0.027 }, brim: { width: 0.055, droop: 0.008, upturn: 0.02 }, band: true },
  hardhat: { label: 'Hard hat', fabric: 'plastic', front: 0.06, back: 0.02, offset: 0.024, top: 0.02, crown: { box: 0.5, high: 0.034, ribs: 0.0045 }, brim: { width: 0.03, droop: 0.004 } },
};

export const GLOVES = {
  none: { label: 'None' },
  gloves: { label: 'Gloves', cuff: 0.12, offset: 0.0025, smooth: 1, fabric: 'leather' },
  mittens: { label: 'Mittens', cuff: 0.18, offset: 0.007, smooth: 10, fabric: 'knit', mitten: true },
  fingerless: { label: 'Fingerless', cuff: 0.14, offset: 0.003, smooth: 1, fabric: 'knit', fingerless: true },
  work: { label: 'Work gloves', cuff: 0.22, offset: 0.0045, smooth: 3, fabric: 'canvas' },
  boxing: { label: 'Boxing gloves', cuff: 0.42, offset: 0.034, smooth: 36, fabric: 'leather', boxing: true },
};

export const FABRICS = {
  jersey: { id: 0, rough: 0.86, sheen: 0.5, scale: 1 },
  knit: { id: 1, rough: 0.95, sheen: 0.85, scale: 1 },
  fleece: { id: 2, rough: 1, sheen: 1, scale: 1 },
  denim: { id: 3, rough: 0.82, sheen: 0.35, scale: 1 },
  cotton: { id: 4, rough: 0.8, sheen: 0.45, scale: 1 },
  canvas: { id: 5, rough: 0.86, sheen: 0.3, scale: 1 },
  wool: { id: 6, rough: 0.92, sheen: 0.7, scale: 1 },
  leather: { id: 7, rough: 0.56, sheen: 0.1, scale: 1, clearcoat: 0.12 },
  silk: { id: 8, rough: 0.38, sheen: 1, scale: 1 },
  rubber: { id: 9, rough: 0.35, sheen: 0, scale: 1, clearcoat: 0.5 },
  pique: { id: 10, rough: 0.85, sheen: 0.45, scale: 1 },
  straw: { id: 11, rough: 0.8, sheen: 0.2, scale: 1 },
  felt: { id: 12, rough: 0.95, sheen: 0.9, scale: 1 },
  plastic: { id: 13, rough: 0.3, sheen: 0, scale: 1, clearcoat: 0.6 },
  flannel: { id: 14, rough: 0.94, sheen: 0.9, scale: 1 },
  nylon: { id: 15, rough: 0.3, sheen: 0.15, scale: 1, clearcoat: 0.55 },
};
export const PATTERNS = { solid: 0, stripes: 1, plaid: 2, dots: 3, heather: 4, camo: 5, floral: 6 };

// ---------------------------------------------------------------------------
// Body coordinates: where every surface vertex sits along the arm and leg chains
// ---------------------------------------------------------------------------

function project(p, chain) {
  let best = Infinity, param = 0;
  for (let s = 0; s < chain.length - 1; s++) {
    const a = chain[s], b = chain[s + 1];
    const ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    const l2 = ab[0] ** 2 + ab[1] ** 2 + ab[2] ** 2;
    let t = ((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1] + (p[2] - a[2]) * ab[2]) / l2;
    const tc = s === 0 ? Math.min(t, 1) : s === chain.length - 2 ? Math.max(t, 0) : clamp(t, 0, 1);
    const q = [a[0] + ab[0] * tc, a[1] + ab[1] * tc, a[2] + ab[2] * tc];
    const d = Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
    if (d < best) { best = d; param = s + tc; }
  }
  return param;
}

export function bodyCoords(host) {
  if (host._coords) return host._coords;
  const { positions: P, skinIndex: SI, skinWeight: SW } = host.body;
  const J = host.joints;
  const n = P.length / 3;
  const s = host.params.height / 1.75;
  const armT = new Float32Array(n).fill(-1), legT = new Float32Array(n).fill(-1), pantT = new Float32Array(n).fill(-1);
  const arm = new Float32Array(n), leg = new Float32Array(n), torso = new Float32Array(n);
  const chains = {};
  const footRestPitch = { L: 0, R: 0 };
  for (const side of ['L', 'R']) {
    const j = (nm) => J[BONE[`Bip01_${side}_${nm}`]];
    const ua = j('UpperArm'), fa = j('Forearm'), hd = j('Hand');
    const tip = hd.map((v, k) => v + (hd[k] - fa[k]) * 0.75);
    const th = j('Thigh'), ca = j('Calf'), ft = j('Foot'), toe = j('Toe0');
    const toeTip = toe.map((v, k) => v + (toe[k] - ft[k]) * 0.45);
    toeTip[1] = Math.min(toeTip[1], toe[1]);
    chains[side] = { arm: [ua, fa, hd, tip], leg: [th, ca, ft, toeTip] };

    // Detect plantarflexed tiptoe bind pose (`FemaleCharBaseMesh` ~23 deg) so pant cuffs stay level when standing flat.
    const m = side === 'L' ? 1 : -1;
    const bFoot = BONE[`Bip01_${side}_Foot`], bToe = BONE[`Bip01_${side}_Toe0`];
    const fdl = Math.hypot(toe[0] - ft[0], toe[2] - ft[2]) || 0.125 * s;
    const fwdX = (toe[0] - ft[0]) / fdl, fwdZ = (toe[2] - ft[2]) / fdl;
    let heelMinY = Infinity, foreMinY = Infinity;
    for (let i = 0; i < n; i++) {
      if (P[i * 3] * m < -0.01) continue;
      let wf = 0;
      for (let k = 0; k < 4; k++) {
        const b = SI[i * 4 + k];
        if (b === bFoot || b === bToe) wf += SW[i * 4 + k];
      }
      if (wf < 0.35) continue;
      const vB = (P[i * 3] - ft[0]) * fwdX + (P[i * 3 + 2] - ft[2]) * fwdZ;
      if (vB < 0.25 * fdl) heelMinY = Math.min(heelMinY, P[i * 3 + 1]);
      if (vB > 0.65 * fdl) foreMinY = Math.min(foreMinY, P[i * 3 + 1]);
    }
    if (Number.isFinite(heelMinY) && Number.isFinite(foreMinY) && heelMinY - foreMinY > 0.022 * s) {
      footRestPitch[side] = 0.40;
    }
  }
  for (let i = 0; i < n; i++) {
    const p = [P[i * 3], P[i * 3 + 1], P[i * 3 + 2]];
    let a = 0, l = 0, t = 0, wf = 0;
    for (let k = 0; k < 4; k++) {
      const nm = BONES[SI[i * 4 + k]].name, w = SW[i * 4 + k];
      if (/UpperArm|Forearm|Hand/.test(nm)) a += w;
      else if (/Thigh|Calf|Foot|Toe/.test(nm)) {
        l += w;
        if (/Foot|Toe/.test(nm)) wf += w;
      } else if (/Pelvis|Spine/.test(nm)) t += w;
    }
    arm[i] = a; leg[i] = l; torso[i] = t;
    const side = p[0] >= 0 ? 'L' : 'R';
    const c = chains[side];
    if (a > 0.3) armT[i] = project(p, c.arm);
    if (l > 0.3) {
      const lt = project(p, c.leg);
      legT[i] = lt;
      const [, ca, ft] = c.leg;
      const sdx = ft[0] - ca[0], sdy = ft[1] - ca[1], sdz = ft[2] - ca[2];
      const shinLen = Math.max(0.12 * s, Math.hypot(sdx, sdy, sdz));
      if (lt < 1.15 && p[1] > ca[1] - 0.10 * s) {
        pantT[i] = lt;
      } else {
        const pitch = footRestPitch[side];
        let yFlat = p[1], zFlat = p[2];
        if (pitch > 0) {
          const cp = Math.cos(pitch), sp = Math.sin(pitch);
          const dyB = p[1] - ft[1], dzB = p[2] - ft[2];
          const wFootClamp = clamp(wf, 0, 1);
          yFlat = ft[1] + dyB * (1 - wFootClamp) + (dyB * cp + dzB * sp) * wFootClamp;
          zFlat = ft[2] + dzB * (1 - wFootClamp) + (-dyB * sp + dzB * cp) * wFootClamp;
        }
        const dzFlat = zFlat - ft[2];
        // On tiptoe A-stance rigs (`pitch > 0`), project along the full `Calf -> Foot` shin axis so cuffs stand
        // horizontal when posed upright; on flat-bind rigs (`pitch === 0`), keep horizontal bind levelness.
        const rearBreak = 0.0012 * s * clamp(dzFlat / (0.045 * s), -1, 1);
        const straightShinDeficit = Math.max(0, sdz - (-0.036 * s));
        const axX = pitch > 0 ? sdx : straightShinDeficit > 0 ? sdx * 0.5 : 0;
        const axY = sdy;
        const axZ = pitch > 0 ? sdz * 0.08 : straightShinDeficit * 1.85;
        const u = ((p[0] - ft[0]) * axX + ((yFlat - rearBreak) - ca[1]) * axY + (zFlat - ft[2]) * axZ) / Math.max(1e-4, axY * axY);
        let tHoriz = u <= 0.95 ? (1 + u) : (1.95 + (u - 0.95) * 1.80);
        if (yFlat < ft[1] + 0.018 * s && dzFlat > 0.076 * s) {
          tHoriz += smoothstep(0.076 * s, 0.104 * s, dzFlat) * 0.65;
        }
        const blend = smoothstep(0.32, 0.58, u);
        pantT[i] = lt * (1 - blend) + tHoriz * blend;
      }
    }
  }
  const crotch = host.body.crotchY;
  const neckY = J[BONE.Bip01_Neck][1];
  const rimY = host.landmarks.rimY;
  let neckR = 0, neckN = 0;
  const nz = J[BONE.Bip01_Neck][2];
  for (let i = 0; i < n; i++) {
    if (Math.abs(P[i * 3 + 1] - (rimY - 0.012 * s)) < 0.004) { neckR += Math.hypot(P[i * 3], P[i * 3 + 2] - nz); neckN++; }
  }
  neckR = neckN ? neckR / neckN : 0.055 * s;
  const coords = {
    armT, legT, pantT, arm, leg, torso, s, crotch, neckY, rimY, neckR,
    yT: (y) => crotch + (neckY - crotch) * y,
    collarY: rimY - 0.024 * s,
    neckZ: J[BONE.Bip01_Neck][2],
    kneeY: (J[BONE.Bip01_L_Calf][1] + J[BONE.Bip01_R_Calf][1]) / 2,
    chains,
    footRestPitch,
  };
  host._coords = coords;
  return coords;
}

// ---------------------------------------------------------------------------
// Shell builders
// ---------------------------------------------------------------------------

function bodyShell(host, field, { offset, loose = 0, extra = null, hemWidth = 0.022, evenHems = null }) {
  const B = host.body;
  const clipped = clipByField({ positions: B.positions, normals: B.normals, indices: B.indices, skinIndex: B.skinIndex, skinWeight: B.skinWeight }, field);
  if (!clipped.indices.length) return null;
  const nv = clipped.positions.length / 3;
  const adj = adjacency(nv, clipped.indices);
  const rimDist = edgeDistance(clipped.positions, adj, clipped.rim, 0.3);
  const base = new Float32Array(clipped.positions);
  const P = clipped.positions, N = clipped.normals;
  const off = new Float32Array(nv);
  for (let i = 0; i < nv; i++) {
    let o = offset;
    if (extra) o += extra(i, clipped.source[i], rimDist[i], [base[i * 3], base[i * 3 + 1], base[i * 3 + 2]], [N[i * 3], N[i * 3 + 1], N[i * 3 + 2]]);
    off[i] = o;
    P[i * 3] += N[i * 3] * o; P[i * 3 + 1] += N[i * 3 + 1] * o; P[i * 3 + 2] += N[i * 3 + 2] * o;
  }
  if (loose > 0) {
    // Relax: smoothing bridges concavities like real cloth, then re-inflate to stay outside skin.
    for (let pass = 0; pass < 2; pass++) {
      smoothShell(P, adj, clipped.rim, loose, 0.55);
      for (let i = 0; i < nv; i++) {
        const dx = P[i * 3] - base[i * 3], dy = P[i * 3 + 1] - base[i * 3 + 1], dz = P[i * 3 + 2] - base[i * 3 + 2];
        const along = dx * N[i * 3] + dy * N[i * 3 + 1] + dz * N[i * 3 + 2];
        const min = Math.max(0.0015, off[i] * 0.8);
        if (along < min) {
          const d = min - along;
          P[i * 3] += N[i * 3] * d; P[i * 3 + 1] += N[i * 3 + 1] * d; P[i * 3 + 2] += N[i * 3 + 2] * d;
        }
      }
    }
  }
  // The cut follows triangle edges of the body mesh, so the raw rim is a toothed line a
  // centimetre or two long. Relax it along itself so a hem reads as a hem, not a tear.
  for (let pass = 0; pass < 4; pass++) {
    const q = new Float32Array(P);
    for (let i = 0; i < nv; i++) {
      if (!clipped.rim[i]) continue;
      let x = 0, y = 0, z = 0, n = 0;
      for (let k = adj.offsets[i]; k < adj.offsets[i + 1]; k++) {
        const j = adj.list[k];
        if (!clipped.rim[j]) continue;
        x += P[j * 3]; y += P[j * 3 + 1]; z += P[j * 3 + 2]; n++;
      }
      if (n < 2) continue;
      q[i * 3] = P[i * 3] + 0.5 * (x / n - P[i * 3]);
      q[i * 3 + 1] = P[i * 3 + 1] + 0.5 * (y / n - P[i * 3 + 1]);
      q[i * 3 + 2] = P[i * 3 + 2] + 0.5 * (z / n - P[i * 3 + 2]);
    }
    P.set(q);
  }
  const evened = evenHems && Float32Array.from({ length: nv }, (_, i) => evenHems(clipped.source[i], P[i * 3 + 1]));
  if (evened) { const even = createEvenHems(clipped.indices, P, evened); for (let pass = 0; pass < 3; pass++) even(P, N); }
  // Re-enforce minimum outward skin clearance after rim relaxation so narrow straps over convex
  // shoulders/clavicles (where underlying skin within margin stays unculled) never z-fight.
  for (let i = 0; i < nv; i++) {
    const dx = P[i * 3] - base[i * 3], dy = P[i * 3 + 1] - base[i * 3 + 1], dz = P[i * 3 + 2] - base[i * 3 + 2];
    const along = dx * N[i * 3] + dy * N[i * 3 + 1] + dz * N[i * 3 + 2];
    const min = Math.max(0.0022, off[i] * 0.82);
    if (along < min) {
      const d = min - along;
      P[i * 3] += N[i * 3] * d; P[i * 3 + 1] += N[i * 3 + 1] * d; P[i * 3 + 2] += N[i * 3 + 2] * d;
    }
  }
  const hem = new Float32Array(nv);
  const inside = distanceFromEdge(P, clipped.indices, rimDist, hemWidth * 2);
  for (let i = 0; i < nv; i++) hem[i] = 1 - clamp(inside[i] / hemWidth, 0, 1);
  return {
    positions: P, indices: clipped.indices, skinIndex: clipped.skinIndex, skinWeight: clipped.skinWeight,
    hem, part: new Float32Array(nv), source: clipped.source, rimDist, cut: clipped.rim, evenHems: evened,
  };
}

// How far points near an edge are from it in a straight line. `rimDist` goes along the sides of the triangles, and a seam
// drawn by it would not run parallel to the edge.
function distanceFromEdge(P, indices, rimDist, upTo) {
  const out = Float32Array.from(rimDist), sides = edgesOf(indices, P.length / 3);
  if (!sides.length) return out;
  const nSides = sides.length;
  const seg = new Float64Array(nSides * 7);
  const reach = upTo * 1.4 + 0.012;
  const cell = Math.max(0.02, reach);
  const inv = 1 / cell;
  let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity, zMin = Infinity, zMax = -Infinity;
  for (let s = 0; s < nSides; s++) {
    const [a, b] = sides[s], o = s * 7;
    const ax = P[a * 3], ay = P[a * 3 + 1], az = P[a * 3 + 2];
    const bx = P[b * 3], by = P[b * 3 + 1], bz = P[b * 3 + 2];
    const ux = bx - ax, uy = by - ay, uz = bz - az;
    seg[o] = ax; seg[o + 1] = ay; seg[o + 2] = az;
    seg[o + 3] = ux; seg[o + 4] = uy; seg[o + 5] = uz;
    seg[o + 6] = ux * ux + uy * uy + uz * uz || 1;
    const lx = (ax < bx ? ax : bx) - reach, hx = (ax > bx ? ax : bx) + reach;
    const ly = (ay < by ? ay : by) - reach, hy = (ay > by ? ay : by) + reach;
    const lz = (az < bz ? az : bz) - reach, hz = (az > bz ? az : bz) + reach;
    if (lx < xMin) xMin = lx; if (hx > xMax) xMax = hx;
    if (ly < yMin) yMin = ly; if (hy > yMax) yMax = hy;
    if (lz < zMin) zMin = lz; if (hz > zMax) zMax = hz;
  }
  const nx = Math.max(1, Math.floor((xMax - xMin) * inv) + 1);
  const ny = Math.max(1, Math.floor((yMax - yMin) * inv) + 1);
  const nz = Math.max(1, Math.floor((zMax - zMin) * inv) + 1);
  const nyz = ny * nz;
  const grid = nx * nyz <= 131072 ? new Array(nx * nyz) : null;
  if (grid) {
    for (let s = 0; s < nSides; s++) {
      const o = s * 7;
      const ax = seg[o], ay = seg[o + 1], az = seg[o + 2];
      const bx = ax + seg[o + 3], by = ay + seg[o + 4], bz = az + seg[o + 5];
      const ix0 = Math.max(0, Math.floor(((ax < bx ? ax : bx) - reach - xMin) * inv));
      const ix1 = Math.min(nx - 1, Math.floor(((ax > bx ? ax : bx) + reach - xMin) * inv));
      const iy0 = Math.max(0, Math.floor(((ay < by ? ay : by) - reach - yMin) * inv));
      const iy1 = Math.min(ny - 1, Math.floor(((ay > by ? ay : by) + reach - yMin) * inv));
      const iz0 = Math.max(0, Math.floor(((az < bz ? az : bz) - reach - zMin) * inv));
      const iz1 = Math.min(nz - 1, Math.floor(((az > bz ? az : bz) + reach - zMin) * inv));
      for (let ix = ix0; ix <= ix1; ix++) {
        const rx = ix * nyz;
        for (let iy = iy0; iy <= iy1; iy++) {
          const ry = rx + iy * nz;
          for (let iz = iz0; iz <= iz1; iz++) {
            const idx = ry + iz;
            if (grid[idx]) grid[idx].push(o); else grid[idx] = [o];
          }
        }
      }
    }
  }
  const reach2 = reach * reach;
  for (let i = 0; i < out.length; i++) {
    if (rimDist[i] > upTo) continue;
    const x = P[i * 3], y = P[i * 3 + 1], z = P[i * 3 + 2];
    let best = Infinity;
    let bucket = null;
    if (grid) {
      const ix = Math.floor((x - xMin) * inv), iy = Math.floor((y - yMin) * inv), iz = Math.floor((z - zMin) * inv);
      if (ix >= 0 && ix < nx && iy >= 0 && iy < ny && iz >= 0 && iz < nz) bucket = grid[ix * nyz + iy * nz + iz];
    }
    if (bucket) {
      for (let k = 0; k < bucket.length; k++) {
        const o = bucket[k];
        const ax = seg[o], ay = seg[o + 1], az = seg[o + 2], ux = seg[o + 3], uy = seg[o + 4], uz = seg[o + 5];
        const t = clamp(((x - ax) * ux + (y - ay) * uy + (z - az) * uz) / seg[o + 6], 0, 1);
        const dx = ax + t * ux - x, dy = ay + t * uy - y, dz = az + t * uz - z;
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < best) best = d2;
      }
    }
    if (best >= reach2) {
      best = Infinity;
      for (let o = 0; o < seg.length; o += 7) {
        const ax = seg[o], ay = seg[o + 1], az = seg[o + 2], ux = seg[o + 3], uy = seg[o + 4], uz = seg[o + 5];
        const t = clamp(((x - ax) * ux + (y - ay) * uy + (z - az) * uz) / seg[o + 6], 0, 1);
        const dx = ax + t * ux - x, dy = ay + t * uy - y, dz = az + t * uz - z;
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < best) best = d2;
      }
    }
    out[i] = Math.sqrt(best);
  }
  return out;
}

// A collar stands well off the skin and is stiff. Taking over which bones move the skin right below it, which changes within
// a centimetre between neck and shoulder, would crumple it; that is evened out along it. `where(i)`: 0 to 1, how much at a point.
function stiffen(shell, where, passes = 40) {
  const { skinIndex: K, skinWeight: W, positions: P } = shell, n = P.length / 3, adj = adjacency(n, shell.indices);
  const share = new Float32Array(n), here = [];
  for (let i = 0; i < n; i++) {
    const s = where(i);
    share[i] = s;
    if (s > 0) here.push(i);
  }
  const hereArr = Int32Array.from(here), m = hereArr.length;
  const bones = new Set();
  for (let h = 0; h < m; h++) {
    const i4 = hereArr[h] * 4;
    for (let k = i4; k < i4 + 4; k++) if (W[k]) bones.add(K[k]);
  }
  const all = new Array(m);
  for (let h = 0; h < m; h++) all[h] = [];
  let w = new Float32Array(n), next = new Float32Array(n);
  const offsets = adj.offsets, list = adj.list;
  for (const b of bones) {
    w.fill(0);
    for (let k = 0; k < K.length; k++) if (K[k] === b) w[k >> 2] += W[k];
    next.set(w);
    for (let pass = 0; pass < passes; pass++) {
      for (let h = 0; h < m; h++) {
        const i = hereArr[h], k0 = offsets[i], k1 = offsets[i + 1];
        let sum = 0;
        for (let k = k0; k < k1; k++) sum += w[list[k]];
        next[i] = w[i] + 0.6 * share[i] * (sum / (k1 - k0 || 1) - w[i]);
      }
      const tmp = w; w = next; next = tmp;
    }
    for (let h = 0; h < m; h++) {
      const wi = w[hereArr[h]];
      if (wi > 1e-4) all[h].push([b, wi]);
    }
  }
  for (let h = 0; h < m; h++) writeSkin(K, W, hereArr[h], all[h]);
  shell.stiff = share;
}

// Laplacian smoothing where hem vertices only follow their hem neighbours, keeping hems clean.
function smoothShell(P, adj, rim, iterations, lambda) {
  const tmp = new Float32Array(P.length);
  for (let it = 0; it < iterations; it++) {
    for (let i = 0; i < P.length / 3; i++) {
      let x = 0, y = 0, z = 0, n = 0;
      for (let k = adj.offsets[i]; k < adj.offsets[i + 1]; k++) {
        const j = adj.list[k];
        if (rim[i] && !rim[j]) continue;
        x += P[j * 3]; y += P[j * 3 + 1]; z += P[j * 3 + 2]; n++;
      }
      const w = rim[i] ? lambda * 0.6 : lambda;
      if (!n) { tmp[i * 3] = P[i * 3]; tmp[i * 3 + 1] = P[i * 3 + 1]; tmp[i * 3 + 2] = P[i * 3 + 2]; continue; }
      tmp[i * 3] = P[i * 3] + w * (x / n - P[i * 3]);
      tmp[i * 3 + 1] = P[i * 3 + 1] + w * (y / n - P[i * 3 + 1]);
      tmp[i * 3 + 2] = P[i * 3 + 2] + w * (z / n - P[i * 3 + 2]);
    }
    P.set(tmp);
  }
}

// ---------------------------------------------------------------------------
// Drape: real cloth hangs from the widest point above it (chest, belly, shoulder blades, thigh,
// upper arm) instead of following every concavity of the body like a catsuit. These passes push
// shell vertices outward (never inward) toward a "hanging" envelope, so layering order survives.
// ---------------------------------------------------------------------------

// Torso: running maximum of the cross-section radius from the chest down to the hem.
function drapeTorso(host, shell, { drape, topY, hemY, slack = 0.0012 }) {
  if (!drape || !shell?.source) return;
  const c = bodyCoords(host);
  const cz = host.joints[BONE.Bip01_Pelvis][2];
  const P = shell.positions, src = shell.source;
  const A = 56, dy = 0.01;
  const rows = Math.max(2, Math.ceil((topY - hemY) / dy) + 8);
  const R = new Float32Array(rows * A);
  const nv = P.length / 3;
  const pick = new Int32Array(nv).fill(-1);
  const ang = new Float32Array(nv), rad = new Float32Array(nv);
  for (let i = 0; i < nv; i++) {
    const s = src[i];
    if (s < 0) continue;
    if (c.armT[s] >= 0 && c.arm[s] > 0.35) continue;
    if (c.leg[s] > 0.6) continue;
    const x = P[i * 3], y = P[i * 3 + 1], z = P[i * 3 + 2] - cz;
    if (y > topY + dy || y < hemY - 0.12) continue;
    let th = Math.atan2(x, z); if (th < 0) th += Math.PI * 2;
    const r = Math.hypot(x, z);
    const row = clamp(Math.floor((topY - y) / dy), 0, rows - 1);
    const a = Math.floor(th / (Math.PI * 2) * A) % A;
    pick[i] = row; ang[i] = th; rad[i] = r;
    if (r > R[row * A + a]) R[row * A + a] = r;
  }
  // Angular blur so single vertices do not tent the cloth, then the downward running max.
  const tmp = new Float32Array(A);
  for (let r = 0; r < rows; r++) {
    for (let a = 0; a < A; a++) tmp[a] = Math.max(R[r * A + a], 0.92 * Math.max(R[r * A + (a + 1) % A], R[r * A + (a + A - 1) % A]));
    for (let a = 0; a < A; a++) R[r * A + a] = tmp[a];
  }
  for (let r = 1; r < rows; r++) for (let a = 0; a < A; a++) R[r * A + a] = Math.max(R[r * A + a], R[(r - 1) * A + a] - slack);
  for (let i = 0; i < nv; i++) {
    const row = pick[i];
    if (row < 0) continue;
    const y = P[i * 3 + 1];
    const af = ang[i] / (Math.PI * 2) * A - 0.5;
    const a0 = (Math.floor(af) + A) % A, a1 = (a0 + 1) % A, t = af - Math.floor(af);
    const target = R[row * A + a0] * (1 - t) + R[row * A + a1] * t;
    const w = drape * smoothstep(topY, topY - 0.07, y);
    const r = rad[i];
    if (target <= r || r < 1e-4) continue;
    const nr = r + (target - r) * w;
    P[i * 3] *= nr / r;
    P[i * 3 + 2] = cz + (P[i * 3 + 2] - cz) * nr / r;
  }
}

// Point and direction along a joint chain at parameter t (segment index + fraction).
function chainAt(chain, t) {
  const s = clamp(Math.floor(t), 0, chain.length - 2);
  const f = clamp(t - s, 0, 1);
  const a = chain[s], b = chain[s + 1];
  const d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
  const l = Math.hypot(d[0], d[1], d[2]) || 1;
  return { p: [a[0] + d[0] * f, a[1] + d[1] * f, a[2] + d[2] * f], d: [d[0] / l, d[1] / l, d[2] / l] };
}

// Limbs (sleeves and trouser legs): a tube that keeps the upper-limb girth, tapering toward
// the cuff, so fabric stands off the elbow, forearm, knee and calf the way real cloth does.
function drapeLimb(host, shell, { drape, taper = 0.85, kind, ref = [0.25, 0.5], start = 0.35, end = 2, cuff = 0 }) {
  if (!drape || !shell?.source) return;
  const c = bodyCoords(host);
  const P = shell.positions, src = shell.source;
  const T = kind === 'arm' ? c.armT : (end >= 1.5 && c.pantT ? c.pantT : c.legT);
  const W = kind === 'arm' ? c.arm : c.leg;
  const maxChainT = kind === 'leg' ? 1.999 : undefined;
  const A = 32;
  const nv = P.length / 3;
  const info = new Array(nv);
  const Rref = { L: new Float32Array(A), R: new Float32Array(A) };
  for (let i = 0; i < nv; i++) {
    const s = src[i];
    if (s < 0 || T[s] < 0 || W[s] < 0.5) continue;
    const side = host.body.positions[s * 3] >= 0 ? 'L' : 'R';
    const chain = c.chains[side][kind];
    const t = T[s];
    const { p, d } = chainAt(chain, Math.min(t, maxChainT ?? (chain.length - 1.001)));
    const v = [P[i * 3] - p[0], P[i * 3 + 1] - p[1], P[i * 3 + 2] - p[2]];
    const along = v[0] * d[0] + v[1] * d[1] + v[2] * d[2];
    const q = [v[0] - d[0] * along, v[1] - d[1] * along, v[2] - d[2] * along];
    const r = Math.hypot(q[0], q[1], q[2]);
    if (r < 1e-4) continue;
    // Stable frame around the limb axis: e1 = d x up-ish, e2 = d x e1.
    const up = Math.abs(d[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
    let e1 = [d[1] * up[2] - d[2] * up[1], d[2] * up[0] - d[0] * up[2], d[0] * up[1] - d[1] * up[0]];
    const l1 = Math.hypot(e1[0], e1[1], e1[2]) || 1; e1 = e1.map((x) => x / l1);
    const e2 = [d[1] * e1[2] - d[2] * e1[1], d[2] * e1[0] - d[0] * e1[2], d[0] * e1[1] - d[1] * e1[0]];
    let th = Math.atan2(q[0] * e1[0] + q[1] * e1[1] + q[2] * e1[2], q[0] * e2[0] + q[1] * e2[1] + q[2] * e2[2]);
    if (th < 0) th += Math.PI * 2;
    const af = (th / (Math.PI * 2)) * A;
    const a = Math.floor(af) % A;
    info[i] = { side, t, r, a, af: af - 0.5, q };
    if (t >= ref[0] && t <= ref[1] && r > Rref[side][a]) Rref[side][a] = r;
  }
  for (const side of ['L', 'R']) {
    const R = Rref[side];
    let mean = 0, n = 0;
    for (let a = 0; a < A; a++) if (R[a] > 0) { mean += R[a]; n++; }
    mean = n ? mean / n : 0.05;
    const tmp = new Float32Array(A);
    // Fill gaps and round the reference section a little (fabric does not follow a flat inner thigh).
    for (let a = 0; a < A; a++) {
      const v = R[a] || mean;
      tmp[a] = Math.max(v, 0.85 * Math.max(R[(a + 1) % A] || mean, R[(a + A - 1) % A] || mean), mean * 0.82);
    }
    for (let pass = 0; pass < 2; pass++) {
      const sm = new Float32Array(A);
      for (let a = 0; a < A; a++) {
        sm[a] = 0.25 * tmp[(a + A - 1) % A] + 0.5 * tmp[a] + 0.25 * tmp[(a + 1) % A];
      }
      tmp.set(sm);
    }
    R.set(tmp);
  }
  for (let i = 0; i < nv; i++) {
    const f = info[i];
    if (!f) continue;
    const k = smoothstep(start, end, f.t);
    const a0 = (Math.floor(f.af) + A) % A;
    const a1 = (a0 + 1) % A;
    const ta = f.af - Math.floor(f.af);
    const refR = Rref[f.side][a0] * (1 - ta) + Rref[f.side][a1] * ta;
    let target = refR * (1 - (1 - taper) * k);
    if (cuff && f.t > end - cuff) target = f.r + (target - f.r) * (1 - smoothstep(end - cuff, end - cuff * 0.25, f.t));
    const w = drape * smoothstep(ref[0], start + 0.15, f.t);
    if (target <= f.r) continue;
    const nr = f.r + (target - f.r) * w;
    const sc = (nr - f.r) / f.r;
    P[i * 3] += f.q[0] * sc; P[i * 3 + 1] += f.q[1] * sc; P[i * 3 + 2] += f.q[2] * sc;
  }
}

// 2D convex hull (monotone chain).
function hull(pts) {
  if (pts.length < 3) return pts;
  pts.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower = [], upper = [];
  for (const p of pts) { while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop(); lower.push(p); }
  for (let i = pts.length - 1; i >= 0; i--) { const p = pts[i]; while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop(); upper.push(p); }
  return lower.slice(0, -1).concat(upper.slice(0, -1));
}
function hullRadius(h, theta) {
  const dx = Math.sin(theta), dz = Math.cos(theta);
  let best = 0;
  for (let i = 0; i < h.length; i++) {
    const a = h[i], b = h[(i + 1) % h.length];
    const ex = b[0] - a[0], ez = b[1] - a[1];
    const den = dx * ez - dz * ex;
    if (Math.abs(den) < 1e-9) continue;
    const t = (a[0] * ez - a[1] * ex) / den;
    const u = (a[0] * dz - a[1] * dx) / den;
    if (t > 0 && u >= -1e-6 && u <= 1 + 1e-6) best = Math.max(best, t);
  }
  return best;
}

// Skirt-like shell: convex hull of body cross-sections from waist to hem, draped vertically.
function radialShell(host, { yTop, yBottom, flare, ease, pleats = 0, offsetTop = 0.004, arc = null, arcCenter = 0, extraPts = null, waistY = null, matchShell = null }) {
  const B = host.body;
  const coords = bodyCoords(host);
  const cz = host.joints[BONE.Bip01_Pelvis][2];
  const rows = 34, cols = arc ? 40 : 96;
  const bins = Array.from({ length: rows + 1 }, () => []);
  const dy = (yTop - yBottom) / rows;
  const addPt = (x, y, z) => {
    if (y > yTop + dy || y < yBottom - dy * 2) return;
    const r = Math.round((yTop - y) / dy);
    for (let rr = Math.max(0, r - 1); rr <= Math.min(rows, r + 1); rr++) bins[rr].push([x, z - cz]);
  };
  for (let i = 0; i < B.positions.length / 3; i++) {
    if (coords.arm[i] > 0.2) continue;
    addPt(B.positions[i * 3], B.positions[i * 3 + 1], B.positions[i * 3 + 2]);
  }
  // Garments already worn underneath (an apron goes over the shirt and trousers).
  if (extraPts) for (const E of extraPts) for (let i = 0; i < E.length / 3; i++) addPt(E[i * 3], E[i * 3 + 1], E[i * 3 + 2]);

  // When continuing an upper shell (coat/workcoat/raincoat/dress), sample the upper shell's
  // actual waist cross-section radius around yTop so the skirt flows seamlessly with zero ledge.
  let topRad = null;
  if (matchShell) {
    const BINS = 72;
    const tr = new Float32Array(BINS);
    const tc = new Float32Array(BINS);
    const MP = matchShell.positions;
    const MS = matchShell.source;
    for (let i = 0; i < MP.length / 3; i++) {
      if (MS && MS[i] >= 0 && coords.arm[MS[i]] > 0.35) continue;
      const y = MP[i * 3 + 1];
      if (Math.abs(y - yTop) > 0.036) continue;
      const x = MP[i * 3], z = MP[i * 3 + 2] - cz;
      const rad = Math.hypot(x, z);
      if (rad < 0.05 || rad > 0.42) continue;
      let th = Math.atan2(x, z); if (th < 0) th += Math.PI * 2;
      const b = Math.floor(th / (Math.PI * 2) * BINS) % BINS;
      tr[b] = Math.max(tr[b], rad);
      tc[b] = 1;
    }
    // Fill any gaps from circular neighbors and softly blur to avoid faceted steps.
    for (let pass = 0; pass < BINS; pass++) {
      let missing = 0;
      const next = tr.slice();
      for (let b = 0; b < BINS; b++) {
        if (tc[b]) continue;
        missing++;
        const l = (b + BINS - 1) % BINS, r = (b + 1) % BINS;
        if (tc[l] || tc[r]) {
          next[b] = ((tc[l] ? tr[l] : 0) + (tc[r] ? tr[r] : 0)) / ((tc[l] ? 1 : 0) + (tc[r] ? 1 : 0));
          tc[b] = 1;
        }
      }
      tr.set(next);
      if (!missing) break;
    }
    for (let pass = 0; pass < 3; pass++) {
      const next = new Float32Array(BINS);
      for (let b = 0; b < BINS; b++) {
        next[b] = 0.25 * tr[(b + BINS - 1) % BINS] + 0.5 * tr[b] + 0.25 * tr[(b + 1) % BINS];
      }
      tr.set(next);
    }
    topRad = (th) => {
      let t = th % (Math.PI * 2); if (t < 0) t += Math.PI * 2;
      const f = t / (Math.PI * 2) * BINS;
      const b0 = Math.floor(f) % BINS, b1 = (b0 + 1) % BINS, u = f - Math.floor(f);
      return tr[b0] * (1 - u) + tr[b1] * u;
    };
  }

  const P = new Float32Array((rows + 1) * cols * 3);
  const hem = new Float32Array((rows + 1) * cols), part = new Float32Array((rows + 1) * cols);
  const si = new Uint16Array((rows + 1) * cols * 4), sw = new Float32Array((rows + 1) * cols * 4);
  const prev = new Float32Array(cols);
  const hipY = coords.yT(0.12);
  for (let r = 0; r <= rows; r++) {
    const y = yTop - r * dy;
    const h = bins[r].length >= 3 ? hull(bins[r]) : null;
    const fl = flare * smoothstep(hipY, yBottom, y) ** 1.2 * Math.max(0, (hipY - y)) / Math.max(0.05, hipY - yBottom) * 1.6;
    const half = arc ? arc(y) : 0;
    const seamBlend = matchShell ? smoothstep(0, 7, r) : 1;
    for (let c = 0; c < cols; c++) {
      const th = arc ? arcCenter - half + (2 * half * c) / (cols - 1) : (c / cols) * Math.PI * 2;
      let rad = h ? hullRadius(h, th) : 0;
      if (topRad) {
        const matched = topRad(th);
        const effEase = 0.004 + (ease - 0.004) * seamBlend;
        const bodyFloor = rad + effEase;
        if (r === 0) {
          // Match topShell's overlapping waist hem smoothly so there is zero step, gap, or bright edge.
          rad = Math.max(matched, rad + 0.008);
        } else {
          const target = matched * (1 - seamBlend) + Math.max(matched, bodyFloor) * seamBlend;
          rad = Math.max(target, prev[c] - 0.0005, bodyFloor) + fl * 0.036 * seamBlend;
          rad = Math.max(rad, prev[c] + fl * 0.016 * seamBlend);
        }
      } else {
        rad = Math.max(rad + (r === 0 ? offsetTop : ease), r > 0 ? prev[c] - 0.001 : 0) + (r > 0 ? fl * 0.04 : 0);
        if (r > 0) rad = Math.max(rad, prev[c] + fl * 0.02);
      }
      prev[c] = rad;
      let rr = rad;
      if (pleats) rr += Math.sin(th * pleats) * 0.006 * smoothstep(0, rows * 0.3, r);
      rr += 0.004 * Math.sin(th * 7 + y * 30) * smoothstep(0, rows, r) * (flare > 0.05 ? 1 : 0.3) * seamBlend;
      const i = r * cols + c;
      P[i * 3] = Math.sin(th) * rr;
      P[i * 3 + 1] = y;
      P[i * 3 + 2] = cz + Math.cos(th) * rr;
      const botHem = clamp(1 - (rows - r) * dy / 0.022, 0, 1);
      const topHem = matchShell ? 0 : clamp(1 - r * dy / 0.03, 0, 1);
      hem[i] = Math.max(botHem, topHem);
      const side = Math.sin(th);
      // Lower panels follow the thighs (both, blended across the centre seam) so a stepping
      // leg carries the skirt or coat front with it instead of pushing through it.
      // Pick up the advancing thigh before mid-panel. Give the moving
      // front and back enough room for fabric lag at the centre seam.
      const drop = Math.max(0,hipY-y);
      const legW = 0.60 * smoothstep(0, Math.min(.18,hipY-yBottom), drop);
      const clearance = smoothstep(0,.14,drop)*Math.cos(th);
      P[i*3+2] += clearance * (.012 + .014 * (1-smoothstep(0,.55,Math.abs(side))));
      const wL = legW * clamp(0.5 + side * .89, 0, 1), wR = legW * clamp(0.5 - side * .89, 0, 1);
      if (waistY !== null && y > waistY) {
        const up = smoothstep(waistY, waistY + 0.18, y);
        writeSkin(si, sw, i, [[BONE.Bip01_Pelvis, 1 - up], [BONE.Bip01_Spine1, up * 0.6], [BONE.Bip01_Spine2, up * 0.4]]);
      } else {
        writeSkin(si, sw, i, [
          [BONE.Bip01_Pelvis, 1 - wL - wR],
          [BONE.Bip01_L_Thigh, wL],
          [BONE.Bip01_R_Thigh, wR],
        ]);
      }
      if (arc) hem[i] = Math.max(hem[i], clamp(1 - Math.min(c, cols - 1 - c) / 2.5, 0, 1));
    }
  }
  const idx = [];
  for (let r = 0; r < rows; r++) for (let c = 0; c < (arc ? cols - 1 : cols); c++) {
    const a = r * cols + c, b = r * cols + (c + 1) % cols, d = a + cols, e = b + cols;
    idx.push(a, d, b, b, d, e);
  }
  return {
    positions: P, indices: new Uint32Array(idx), skinIndex: si, skinWeight: sw, hem, part, source: null,
    panelStart: 0, panelMeta: { rows: rows + 1, cols, closed: !arc },
  };
}

/** A closed line given at even angles, as the sum of its first `n` waves: a function of the angle. */
function roundOff(values, n) {
  const N = values.length, waves = [];
  for (let j = 0; j <= n; j++) {
    let a = 0, b = 0;
    for (let i = 0; i < N; i++) { const t = ((i + 0.5) / N) * Math.PI * 2; a += values[i] * Math.cos(j * t); b += values[i] * Math.sin(j * t); }
    waves.push([(a * (j ? 2 : 1)) / N, (b * 2) / N]);
  }
  return (t) => waves.reduce((s, [a, b], j) => s + a * Math.cos(j * t) + b * Math.sin(j * t), 0);
}

/** Where the rim of a hat runs round the head: radius and height by angle, 0 in front. */
function rimOf(host, shell) {
  const L = host.landmarks;
  const k = L.H / 0.235;
  // Inner radius from the crown's rim, measured in angular bins.
  const cz = L.center[2];
  const bins = 72;
  const inner = new Float32Array(bins), yAt = new Float32Array(bins), cnt = new Float32Array(bins);
  const P = shell.positions;
  for (let i = 0; i < P.length / 3; i++) {
    if (shell.rimDist[i] > 0.0005) continue;
    const x = P[i * 3], y = P[i * 3 + 1], z = P[i * 3 + 2] - cz;
    let th = Math.atan2(x, z); if (th < 0) th += Math.PI * 2;
    const b = Math.floor(th / (Math.PI * 2) * bins) % bins;
    inner[b] = Math.max(inner[b], Math.hypot(x, z));
    yAt[b] += y; cnt[b]++;
  }
  for (let pass = 0; pass < bins; pass++) for (let b = 0; b < bins; b++) {
    if (cnt[b]) continue;
    const l = (b + bins - 1) % bins, r = (b + 1) % bins;
    if (cnt[l] || cnt[r]) {
      const ws = (cnt[l] ? 1 : 0) + (cnt[r] ? 1 : 0);
      inner[b] = ((cnt[l] ? inner[l] : 0) + (cnt[r] ? inner[r] : 0)) / ws;
      yAt[b] = ((cnt[l] ? yAt[l] / cnt[l] : 0) + (cnt[r] ? yAt[r] / cnt[r] : 0)) / ws;
      cnt[b] = 1;
    }
  }
  // The rim runs through the triangles of the crown in small steps, but a brim is cut round: only the broad shape of it is kept.
  for (let b = 0; b < bins; b++) yAt[b] = cnt[b] ? yAt[b] / cnt[b] : L.eyeY + 0.05 * k;
  return { rim: roundOff(inner, 4), rimY: roundOff(yAt, 3), cz, k };
}

/** The crown of a hat that keeps its shape: walls that rise from the rim and turn over at the top, `box`: how sharply. `dent`: a crease along the middle and a pinch on both sides in front; `ribs`: three ridges from front to back. */
function crownMesh(host, spec, { rim, rimY, cz, k }) {
  const { box, high, dent = 0, ribs = 0, band = 0 } = spec.crown, L = host.landmarks, rows = 36, cols = 96, pos = [], idx = [], part = [];
  for (let r = 0; r <= rows; r++) for (let c = 0; c < cols; c++) {
    const th = (c / cols) * Math.PI * 2, y0 = rimY(th), top = L.top + high * k - y0, u = r / rows, fi = (u ** 1.15) * (Math.PI / 2), up = Math.sin(fi) ** (0.55 + 0.45 * box), rad = (rim(th) + 0.001) * Math.max(0, Math.cos(fi)) ** box * (1 - 0.05 * up);
    let x = Math.sin(th) * rad, y = y0 + top * up; const z = Math.cos(th) * rad, X = x / k, Z = z / k, over = smoothstep(0.45, 0.95, up);
    if (dent) { const front = smoothstep(-0.02, 0.07, Z), end = smoothstep(-0.105, -0.05, Z); y -= dent * k * over * end * Math.exp(-((X / 0.024) ** 2)) - 0.012 * k * over * front * (1 - Math.exp(-((X / 0.03) ** 2))); x *= 1 - 0.3 * smoothstep(0.2, 0.85, up) * smoothstep(0.0, 0.075, Z); }
    if (ribs) y += ribs * k * over * [0, -0.034, 0.034].reduce((t, a) => Math.max(t, smoothstep(0.009, 0.004, Math.abs(X - a))), 0);
    pos.push(x, y, cz + z); part.push(band && y - y0 < band * k ? 2 : 0);
  }
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) { const a = r * cols + c, b = r * cols + ((c + 1) % cols), d = a + cols, e = b + cols; idx.push(a, b, d); if (r < rows - 1) idx.push(b, e, d); }
  const n = pos.length / 3, si = new Uint16Array(n * 4).fill(0), sw = new Float32Array(n * 4); for (let i = 0; i < n; i++) { si[i * 4] = BONE.Bip01_Head; sw[i * 4] = 1; }
  return { positions: new Float32Array(pos), indices: new Uint32Array(idx), skinIndex: si, skinWeight: sw, hem: new Float32Array(n), part: Float32Array.from(part) };
}

/** A smooth knit beanie with a plump folded ribbed cuff, fitted snugly to the bare skull envelope so the cuff never floats off the occiput or nape. */
function beanieMesh(host, spec, crown, { rim, rimY, cz, k }) {
  const L = host.landmarks, cols = 96, domeRows = 28, cuffRows = 18, bins = 72;
  const H = host.head.positions, rigid = host.head.rigid?.id;
  const isBareHead = !host.params?.hair?.style || /^(bald|buzz)$/.test(host.params.hair.style);
  const hairPad = (isBareHead ? 0.0014 : 0.0044) * k;
  const topPad = (isBareHead ? 0.009 : spec.offset + spec.top) * k;
  const yTop = L.top + topPad;
  const earAbsX = Math.abs(L.earL[0]) - 0.016 * k;

  // Measure the true bare skull outer radius from slightly below rimY (u = -0.18) up to apex (u = 1.0),
  // ignoring interior eye/mouth vertices and pinnae, so the cuff hugs the narrowing occiput cleanly.
  const bands = 18, uMin = -0.18, uSpan = 1.0 - uMin;
  const ringFns = [];
  for (let b = 0; b <= bands; b++) {
    const f = uMin + (b / bands) * uSpan;
    const rads = new Float32Array(bins);
    for (let i = 0; i < H.length / 3; i++) {
      if (rigid && rigid[i] >= 0) continue;
      const x = H[i * 3], y = H[i * 3 + 1], z = H[i * 3 + 2] - cz;
      if (y < L.rimY + 0.005 * k) continue;
      if (Math.abs(x) > earAbsX && Math.abs(H[i * 3 + 2] - L.earL[2]) < 0.032 * k && y < L.eyeY + 0.025 * k) continue;
      let th = Math.atan2(x, z); if (th < 0) th += Math.PI * 2;
      const y0 = rimY(th);
      const u = (y - y0) / Math.max(0.02 * k, L.top - y0);
      if (Math.abs(u - f) > 0.10) continue;
      const bin = Math.floor((th / (Math.PI * 2)) * bins) % bins;
      const r = Math.hypot(x, z);
      if (r > rads[bin]) rads[bin] = r;
    }
    for (let pass = 0; pass < 3; pass++) {
      for (let j = 0; j < bins; j++) {
        if (rads[j] > 0) continue;
        const l = rads[(j + bins - 1) % bins], rr = rads[(j + 1) % bins];
        if (l > 0 && rr > 0) rads[j] = 0.5 * (l + rr);
        else if (l > 0) rads[j] = l;
        else if (rr > 0) rads[j] = rr;
      }
    }
    const capFallback = Math.sqrt(Math.max(0, 1 - Math.max(0, f) ** 2));
    for (let j = 0; j < bins; j++) {
      const th = ((j + 0.5) / bins) * Math.PI * 2;
      if (rads[j] <= 0) rads[j] = Math.max(0.002 * k, (rim(th) - spec.offset * k) * capFallback);
    }
    ringFns.push(roundOff(rads, 5));
  }
  const skullAt = (th, u) => {
    const f = ((clamp(u, uMin, 1) - uMin) / uSpan) * bands, i = Math.min(bands - 1, Math.floor(f)), t = f - i;
    return ringFns[i](th) * (1 - t) + ringFns[i + 1](th) * t;
  };

  const pos = [], hem = [], idx = [];
  // 1. Knit dome rising from cuff base to closed apex with fine knit rib undulations and gentle upper-back slouch.
  for (let r = 0; r <= domeRows; r++) {
    const u = r / domeRows;
    const ribScale = Math.sin(u * Math.PI) ** 0.45 * (1 - smoothstep(0.78, 1.0, u));
    for (let c = 0; c < cols; c++) {
      const th = (c / cols) * Math.PI * 2;
      const y0 = rimY(th), span = Math.max(0.02 * k, yTop - y0);
      const uY = Math.sin(u * Math.PI * 0.5) ** 0.92;
      const y = y0 + span * uY;
      const uSkull = clamp((y - y0) / Math.max(0.02 * k, L.top - y0), uMin, 1);
      const slouch = 0.0085 * k * smoothstep(-0.05, 0.85, -Math.cos(th)) * smoothstep(0.18, 0.65, u) * (1 - smoothstep(0.75, 1.0, u));
      const rib = 0.00055 * k * Math.cos(th * 64) * ribScale;
      const crownLift = hairPad * (1 + 0.55 * Math.sin(u * Math.PI));
      const fitR = skullAt(th, uSkull) + crownLift;
      const baseR = r === domeRows ? 0.0004 * k : Math.max(0.0004 * k, fitR + slouch + rib);
      pos.push(Math.sin(th) * baseR, y, cz + Math.cos(th) * baseR);
      hem.push(0);
    }
  }
  for (let r = 0; r < domeRows; r++) for (let c = 0; c < cols; c++) {
    const a = r * cols + c, b = r * cols + ((c + 1) % cols), d = a + cols, e = b + cols;
    idx.push(a, b, d); if (r < domeRows - 1) idx.push(b, e, d);
  }
  // 2. Plump folded ribbed cuff wrapping smoothly under the rim right onto the skull and rising up the outside of the dome.
  if (spec.cuff) {
    const cuffBase = pos.length / 3;
    const cuffH = 0.044 * k, thick = 0.0052 * k;
    for (let r = 0; r <= cuffRows; r++) {
      const s = r / cuffRows; // 0: tucked cleanly against skull -> 0.28: smooth rounded bottom roll -> 0.88: outer cuff top -> 1.0: tucked into dome
      let dy, dr, ribW, isSeam;
      if (s < 0.28) {
        const u0 = s / 0.28, a = u0 * Math.PI;
        dy = (0.007 * (1 - u0) - 0.0030 * Math.sin(a)) * k;
        dr = -hairPad * 0.92 + (thick * 0.92 + hairPad * 0.92) * (0.5 - 0.5 * Math.cos(a));
        ribW = 0.25 + 0.75 * u0;
        isSeam = 0.06;
      } else if (s < 0.88) {
        const t = (s - 0.28) / 0.60;
        dy = (t * cuffH) * k;
        dr = thick * (0.92 + 0.12 * Math.sin(t * Math.PI));
        ribW = 1.0;
        isSeam = 0.36 * smoothstep(0.80, 1.0, t);
      } else {
        const t = (s - 0.88) / 0.12;
        dy = (cuffH + 0.0012 * Math.sin(t * Math.PI * 0.5)) * k;
        dr = thick * (0.92 * Math.cos(t * Math.PI * 0.5));
        ribW = 1.0 - t;
        isSeam = 0.56;
      }
      for (let c = 0; c < cols; c++) {
        const th = (c / cols) * Math.PI * 2;
        const y0 = rimY(th), y = y0 + dy;
        const uSkull = clamp((y - y0) / Math.max(0.02 * k, L.top - y0), uMin, 0.92);
        const backPull = smoothstep(0.20, 0.90, -Math.cos(th)) * (1 - smoothstep(0.0, 0.45, s)) * 0.0022 * k;
        const domeR = skullAt(th, uSkull) + hairPad * (1 + 0.25 * Math.max(0, uSkull)) - backPull;
        const rib = 0.00080 * k * Math.cos(th * 64) * ribW;
        const rad = domeR + dr + rib;
        pos.push(Math.sin(th) * rad, y, cz + Math.cos(th) * rad);
        hem.push(isSeam);
      }
    }
    for (let r = 0; r < cuffRows; r++) for (let c = 0; c < cols; c++) {
      const a = cuffBase + r * cols + c, b = cuffBase + r * cols + ((c + 1) % cols), d = a + cols, e = b + cols;
      idx.push(a, b, d, b, e, d);
    }
  }
  const n = pos.length / 3, si = new Uint16Array(n * 4), sw = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) { si[i * 4] = BONE.Bip01_Head; sw[i * 4] = 1; }
  return { positions: new Float32Array(pos), indices: new Uint32Array(idx), skinIndex: si, skinWeight: sw, hem: Float32Array.from(hem), part: new Float32Array(n) };
}

function brimMesh(cfg, { rim, rimY, cz, k }) {
  const rings = 8;
  const pos = [], hem = [], idx = [];
  const width = cfg.width * k;
  const sector = cfg.front ? [-1.25, 1.25] : [0, Math.PI * 2];
  const cols = cfg.front ? 48 : 96;
  const edgeT = 0.0024 * k; // subtle turned edge thickness so brims never read as razor-thin sheets
  for (let c = 0; c <= cols; c++) {
    const th = sector[0] + (sector[1] - sector[0]) * (c / cols);
    const r0 = rim(th) - 0.005, y0 = rimY(th) + 0.001;
    const w = cfg.front ? width * Math.cos(th * 0.85) ** 0.6 : width;
    for (let r = 0; r <= rings; r++) {
      const isLip = r > rings - 2;
      const u = isLip ? 1.0 - (r - (rings - 2)) * 0.035 : r / (rings - 2);
      const lipDown = isLip ? edgeT * ((r - (rings - 2)) / 2) : 0;
      const rad = r0 + w * u + (r === rings - 1 ? edgeT * 0.35 : 0);
      const up = (cfg.upturn || 0) * k * Math.sin(th) ** 2 * u * u;
      const y = y0 - (cfg.droop || 0) * k * u * u + up - lipDown;
      pos.push(Math.sin(th) * rad, y, cz + Math.cos(th) * rad);
      hem.push(u > 0.82 ? 0.55 : 0);
    }
  }
  for (let c = 0; c < cols; c++) for (let r = 0; r < rings; r++) {
    const a = c * (rings + 1) + r, b2 = a + 1, d = a + rings + 1, e = d + 1;
    idx.push(a, b2, d, b2, e, d);
  }
  const n = pos.length / 3;
  const si = new Uint16Array(n * 4), sw = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) { si[i * 4] = BONE.Bip01_Head; sw[i * 4] = 1; }
  return { positions: new Float32Array(pos), indices: new Uint32Array(idx), skinIndex: si, skinWeight: sw, hem: new Float32Array(hem), part: new Float32Array(n) };
}

function sphereMesh(center, r, bone, detail = 3, fuzz = 0.12) {
  const g0 = new THREE.IcosahedronGeometry(1, detail);
  g0.deleteAttribute('normal');
  g0.deleteAttribute('uv');
  const g = mergeVertices(g0);
  const p = g.attributes.position.array;
  const n = p.length / 3;
  const P = new Float32Array(p.length);
  for (let i = 0; i < n; i++) {
    const w = 1 + fuzz * (fbm3(p[i * 3] * 5, p[i * 3 + 1] * 5, p[i * 3 + 2] * 5, 3) - 0.5);
    P[i * 3] = center[0] + p[i * 3] * r * w; P[i * 3 + 1] = center[1] + p[i * 3 + 1] * r * w; P[i * 3 + 2] = center[2] + p[i * 3 + 2] * r * w;
  }
  const si = new Uint16Array(n * 4), sw = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) { si[i * 4] = bone; sw[i * 4] = 1; }
  return { positions: P, indices: new Uint32Array(g.index.array), skinIndex: si, skinWeight: sw, hem: new Float32Array(n), part: new Float32Array(n) };
}

function cordMesh(start, length, radius, bone, zAt = null) {
  const segs = 8, rows = 8;
  const pos = [], idx = [];
  for (let r = 0; r <= rows; r++) {
    const y = start[1] - length * r / rows;
    const z = Math.max(start[2] + 0.002 * r, zAt ? zAt(y) + radius : -Infinity); // hangs straight, or on what lies under it
    for (let s = 0; s <= segs; s++) {
      const a = s / segs * Math.PI * 2;
      pos.push(start[0] + Math.cos(a) * radius, y, z + Math.sin(a) * radius);
    }
  }
  for (let r = 0; r < rows; r++) for (let s = 0; s < segs; s++) {
    const a = r * (segs + 1) + s;
    idx.push(a, a + segs + 1, a + 1, a + 1, a + segs + 1, a + segs + 2);
  }
  const n = pos.length / 3;
  const si = new Uint16Array(n * 4), sw = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) { si[i * 4] = bone; sw[i * 4] = 1; }
  return { positions: new Float32Array(pos), indices: new Uint32Array(idx), skinIndex: si, skinWeight: sw, hem: new Float32Array(n), part: new Float32Array(n).fill(2) };
}

// ---------------------------------------------------------------------------
// Garment patterns -> shells
// ---------------------------------------------------------------------------

// Where two cuts meet the cloth has no corner but a bend: the larger and the smaller of two distances, rounded over `r` metres.
const either = (a, b, r) => (a + b + Math.hypot(a - b, r)) / 2;
const both = (a, b, r) => (a + b - Math.hypot(a - b, r)) / 2;

// Neckline: a vertex is covered when it is below the collar line OR far enough from the neck axis. Returns how far, in metres.
function necklineField(spec, c, x, y, z) {
  const s = c.s;
  const th = Math.atan2(x, z - c.neckZ);
  const front = Math.max(0, Math.cos(th));
  const dist = Math.hypot(x, z - c.neckZ);
  const d = (spec.depth ?? 0.03) * s;
  const top = c.rimY - 0.007 * s - y;
  if (spec.neck === 'turtle') return top;
  const jaw = c.collarY + (0.075 - 0.06 * front) * s - y; // what is that far out higher up is the jaw, no shoulder
  let R, low, round = 0.03 * s;
  switch (spec.neck) {
    case 'v':
      R = c.neckR + 0.015 * s;
      low = c.collarY - 0.022 * s;
      break;
    case 'scoop':
      R = c.neckR + 0.03 * s + front * 0.025 * s;
      low = c.collarY - 0.025 * s - front ** 2 * d;
      round = 0.045 * s;
      break;
    default:
      R = c.neckR + 0.014 * s + front * 0.008 * s;
      low = c.collarY - 0.032 * s - front ** 2 * 0.014 * s;
  }
  let f = either(low - y, dist - R, round);
  if (spec.neck === 'v') {
    // The V runs straight from the sides of the neck down to its tip on the chest.
    const tip = c.collarY - 0.02 * s - d, wide = R * 0.92, high = c.collarY + 0.004 * s - tip;
    const slope = wide / high, side = (Math.hypot(x, 0.004 * s) - Math.min(wide, (y - tip) * slope)) / Math.hypot(1, slope);
    f = both(f, Math.max(side, (c.neckZ + 0.02 * s - z) * 2), 0.016 * s);
  }
  return Math.min(top, jaw, f);
}

// Armholes of a sleeveless top. The skin where arm and trunk meet lies folded in the armpit and is no line to cut cloth
// along, so each armhole is an oval around it: close to it on the shoulder, and a little below the pit, as a real one is
// cut. Both are cut alike. An oval that ends below the top of the shoulder leaves a cap of cloth on it, so if one goes over
// the top the other does too. Returns for a point of the trunk how far outside the nearest armhole it lies, in metres.
const ARMHOLE = { top: 0.032, drop: 0.026, side: 0.012, deep: 0.055, over: 0.006 };
function armholes(host) {
  const c = bodyCoords(host), { positions: P, indices: I } = host.body, seams = [];
  const onArm = (v) => c.arm[v] > 0.5 && c.armT[v] >= 0 && c.armT[v] < 1;
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity]; // of both sides, as if both were the left one
  for (let t = 0; t < I.length; t++) {
    const a = I[t], b = I[t % 3 === 2 ? t - 2 : t + 1];
    if (onArm(a) === onArm(b) || (onArm(a) ? c.arm[b] > 0.5 : c.arm[a] > 0.5)) continue;
    const v = onArm(a) ? b : a, p = [Math.abs(P[v * 3]), P[v * 3 + 1], P[v * 3 + 2]]; // its trunk side: all of that has to go
    seams.push(p);
    for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], p[k]); hi[k] = Math.max(hi[k], p[k]); }
  }
  if (!seams.length) return () => Infinity;
  const x0 = (lo[0] + hi[0]) / 2, z0 = (lo[2] + hi[2]) / 2, z1 = (hi[2] - lo[2]) / 2 + ARMHOLE.side * c.s;
  const ridge = [-Infinity, -Infinity]; // the top of each shoulder over the middle of its oval
  for (let v = 0; v < P.length; v += 3) if (Math.abs(Math.abs(P[v]) - x0) < 0.012 * c.s && Math.abs(P[v + 2] - z0) < z1 && P[v + 1] < hi[1] + 0.08 * c.s) { const side = P[v] > 0 ? 0 : 1; ridge[side] = Math.max(ridge[side], P[v + 1]); }
  let up = hi[1] + ARMHOLE.top * c.s; const down = lo[1] - ARMHOLE.drop * c.s;
  if (up > Math.min(...ridge)) up = Math.max(up, Math.max(...ridge) + ARMHOLE.over * c.s);
  const at = [x0, (up + down) / 2, z0], r = [ARMHOLE.deep * c.s, (up - down) / 2, z1];
  const norm = (x, y, z) => Math.hypot((Math.abs(x) - at[0]) / r[0], (y - at[1]) / r[1], (z - at[2]) / r[2]);
  const grow = Math.max(1, 1.03 * Math.max(...seams.map((p) => norm(...p))));
  return (x, y, z) => (norm(x, y, z) / grow - 1) * r[1];
}

function topShell(host, spec, layer = 0, opts = {}) {
  const c = bodyCoords(host);
  const B = host.body;
  const P = B.positions;
  const n = P.length / 3;
  const hemY = c.yT(spec.hem);
  const sleeve = opts.sleeve ?? spec.sleeve;
  const field = new Float32Array(n);
  const segLen = 0.27 * c.s;
  const cz = host.joints[BONE.Bip01_Pelvis][2];
  const armhole = sleeve < 0 ? armholes(host) : null;
  for (let i = 0; i < n; i++) {
    const x = P[i * 3], y = P[i * 3 + 1], z = P[i * 3 + 2];
    if (c.leg[i] > 0.6 && y < c.crotch + 0.04) { field[i] = -1; continue; }
    if (c.armT[i] >= 0 && c.arm[i] > 0.5) {
      field[i] = (sleeve - c.armT[i]) * segLen;
      if (sleeve < 0) field[i] = Math.min(field[i], -0.01);
      continue;
    }
    let f = Math.min(y - hemY, necklineField(spec, c, x, y, z));
    if (armhole) f = Math.min(f, armhole(x, y, z));
    if (opts.open && z > cz) {
      // Worn open: the fronts hang apart, a little wider toward the hem.
      const half = (0.012 + 0.03 * smoothstep(c.collarY - 0.05 * c.s, hemY, y) * opts.open) * c.s;
      f = both(f, Math.abs(x) - half, 0.02 * c.s);
    }
    field[i] = f;
  }
  const chestY = c.yT(0.72);
  const folds = (spec.folds || 0) * (1 + layer * 0.2);
  const shell = bodyShell(host, field, {
    offset: spec.offset + layer * 0.0045,
    loose: spec.loose,
    hemWidth: spec.rib ? 0.035 : 0.02,
    // All its edges but the lower one, which is even as it is and fits under the waistband of a skirt.
    evenHems: (v, y) => (c.arm[v] > 0.5 ? 1 : smoothstep(hemY + 0.02 * c.s, hemY + 0.08 * c.s, y)),
    extra: (i, src, rd, p, nrm) => {
      let e = 0;
      if (spec.collar && p[1] > chestY && rd < 0.035) e += spec.collar * (1 - rd / 0.035);
      if (spec.rib && rd < 0.03) e -= 0.002;
      if (folds && src >= 0) {
        const at = c.armT[src];
        if (at > 0.55 && at < 1.5) e += folds * 0.003 * Math.sin(at * 38 + p[0] * 40) * Math.sin(Math.PI * clamp((at - 0.55) / 0.95, 0, 1));
        if (at < 0 && p[1] < chestY - 0.05) {
          const th = Math.atan2(p[0], p[2]);
          e += folds * 0.0025 * Math.max(0, Math.sin(th * 9 + p[1] * 8)) * smoothstep(chestY - 0.05, hemY, p[1]);
        }
      }
      return e;
    },
  });
  if (shell && (spec.collar || spec.offset >= 0.01)) stiffen(shell, (i) => (shell.source[i] >= 0 && c.arm[shell.source[i]] > 0.5 ? 0 : smoothstep(c.collarY - 0.12 * c.s, c.collarY - 0.07 * c.s, shell.positions[i * 3 + 1]) * smoothstep(0.075, 0.04, shell.rimDist[i])));
  if (shell && !opts.noDrape) {
    const drape = (spec.drape || 0) * (opts.drapeScale ?? 1);
    drapeTorso(host, shell, { drape, topY: c.yT(host.sex === 'female' ? 0.74 : 0.8), hemY });
    if (sleeve > 0.3) {
      drapeLimb(host, shell, {
        kind: 'arm', drape: spec.sleeveDrape ?? drape * 0.7, taper: spec.sleeveTaper ?? 0.85,
        ref: [0.2, 0.45], start: 0.4, end: Math.max(0.5, sleeve), cuff: spec.rib ? 0.14 : 0,
      });
    }
  }
  // When a radial skirt continues seamlessly below this shell, clear the bottom hem shadow line.
  if (shell && opts.skirtContinues) {
    const SP = shell.positions, SS = shell.source;
    for (let i = 0; i < shell.hem.length; i++) {
      if (SS && SS[i] >= 0 && c.arm[SS[i]] > 0.35) continue;
      if (SP[i * 3 + 1] < hemY + 0.045) shell.hem[i] = 0;
    }
  }
  return shell;
}

function bottomShell(host, spec) {
  const c = bodyCoords(host);
  const P = host.body.positions;
  const n = P.length / 3;
  const waistY = c.yT(spec.waist);
  const field = new Float32Array(n);
  const segLen = 0.42 * c.s;
  const legCoord = spec.leg >= 1.5 && c.pantT ? c.pantT : c.legT;
  for (let i = 0; i < n; i++) {
    const y = P[i * 3 + 1];
    if (c.arm[i] > 0.4) { field[i] = -1; continue; }
    let f = waistY - y;
    if (legCoord[i] >= 0 && c.leg[i] > 0.5) f = Math.min(f, (spec.leg - legCoord[i]) * segLen);
    else if (y < c.crotch - 0.05) f = -1;
    field[i] = f;
  }
  const shell = bodyShell(host, field, {
    offset: spec.offset,
    loose: spec.loose,
    hemWidth: spec.cuff ? 0.04 : 0.022,
    extra: (i, src, rd, p, nrm) => {
      let e = 0;
      if (src < 0) return 0;
      const lt = legCoord[src];
      if (spec.flare && lt > 1) e += spec.flare * smoothstep(1, 2, lt) * 2;
      if (spec.cuff && rd < 0.04 && lt > 1.5) e -= 0.003;
      if (spec.folds && lt > 1.6 && lt < 2.05) e += spec.folds * 0.0035 * Math.sin(lt * 55) * smoothstep(1.6, 1.9, lt);
      if (spec.folds && lt > 0.85 && lt < 1.2) e += spec.folds * 0.002 * Math.sin(lt * 70 + p[0] * 30);
      // Cargo: a bellows pocket on the outside of each thigh.
      if (spec.cargo && lt > 0.45 && lt < 0.85) {
        const side = p[0] >= 0 ? 1 : -1;
        const out = nrm[0] * side;
        if (out > 0.55) e += 0.009 * smoothstep(0.45, 0.5, lt) * smoothstep(0.85, 0.8, lt) * smoothstep(0.55, 0.75, out);
      }
      return e;
    },
  });
  if (shell && spec.drape) {
    drapeLimb(host, shell, {
      kind: 'leg', drape: spec.drape, taper: spec.taper ?? 0.85,
      ref: [0.3, 0.55], start: 0.5, end: Math.max(0.6, Math.min(2, spec.leg)), cuff: spec.cuff ? 0.18 : 0,
    });
  }
  // Long pants (`spec.leg >= 1.5`) hang as a cylindrical cloth tube from `Bip01_Calf` rather than
  // gluing to `Bip01_Foot` / `Bip01_Toe0` (which would yank rear cuffs up the heel and plunge side/front
  // cuffs into 45-55 mm fangs during walking push-off & Salsa plantarflexion). On tiptoe-rigged bases
  // (`footRestPitch > 0`), map lower cuff vertices to flat-standing space before transferring `Foot -> Calf`.
  if (shell && spec.leg >= 1.5) {
    const SP = shell.positions, SI = shell.skinIndex, SW = shell.skinWeight;
    const nv = SP.length / 3;
    for (let i = 0; i < nv; i++) {
      const side = SP[i * 3] >= 0 ? 'L' : 'R';
      const bCalf = BONE[`Bip01_${side}_Calf`];
      const bFoot = BONE[`Bip01_${side}_Foot`];
      const bToe = BONE[`Bip01_${side}_Toe0`];
      const [, ca, ft] = c.chains[side].leg;
      const shinH = Math.max(0.12 * c.s, ca[1] - ft[1]);

      let wf = 0;
      for (let k = 0; k < 4; k++) {
        const b = SI[i * 4 + k];
        if (b === bFoot || b === bToe) wf += SW[i * 4 + k];
      }
      const pitch = c.footRestPitch?.[side] || 0;
      let yFlat = SP[i * 3 + 1], zFlat = SP[i * 3 + 2];
      if (pitch > 0 && wf > 1e-4) {
        const cp = Math.cos(pitch), sp = Math.sin(pitch);
        const dyB = yFlat - ft[1], dzB = zFlat - ft[2];
        const wfc = clamp(wf, 0, 1);
        yFlat = ft[1] + dyB * (1 - wfc) + (dyB * cp + dzB * sp) * wfc;
        zFlat = ft[2] + dzB * (1 - wfc) + (-dyB * sp + dzB * cp) * wfc;
      }

      const u = (ca[1] - yFlat) / shinH;
      const wTube = smoothstep(0.42, 0.68, u);
      if (wTube <= 1e-4) continue;

      if (pitch > 0 && wf > 1e-4) {
        SP[i * 3 + 1] = SP[i * 3 + 1] + (yFlat - SP[i * 3 + 1]) * wTube;
        SP[i * 3 + 2] = SP[i * 3 + 2] + (zFlat - SP[i * 3 + 2]) * wTube;
      }

      if (wf > 1e-4) {
        let shiftSum = 0;
        let calfSlot = -1, minSlot = 0, minW = Infinity;
        for (let k = 0; k < 4; k++) {
          const b = SI[i * 4 + k], w = SW[i * 4 + k];
          if (b === bCalf) calfSlot = k;
          if (w < minW) { minW = w; minSlot = k; }
        }
        for (let k = 0; k < 4; k++) {
          const b = SI[i * 4 + k];
          if (b === bFoot || b === bToe) {
            const take = SW[i * 4 + k] * wTube;
            SW[i * 4 + k] -= take;
            shiftSum += take;
            if (SW[i * 4 + k] < minW) { minW = SW[i * 4 + k]; minSlot = k; }
          }
        }
        if (shiftSum > 1e-5) {
          if (calfSlot < 0) {
            calfSlot = minSlot;
            SI[i * 4 + calfSlot] = bCalf;
            SW[i * 4 + calfSlot] = 0;
          }
          SW[i * 4 + calfSlot] += shiftSum;
          const tot = SW[i * 4] + SW[i * 4 + 1] + SW[i * 4 + 2] + SW[i * 4 + 3] || 1;
          for (let k = 0; k < 4; k++) SW[i * 4 + k] /= tot;
        }
      }
    }
  }
  return shell;
}

function shoeShell(host, spec) {
  if (spec.laces) return buildSneakers(host, spec);
  return buildFootwear(host, spec);
}

function gloveShell(host, spec) {
  const c = bodyCoords(host);
  const n = host.body.positions.length / 3;
  const field = new Float32Array(n);
  const segLen = 0.26 * c.s;
  for (let i = 0; i < n; i++) {
    if (c.armT[i] < 0 || c.armT[i] > 4 || c.arm[i] < 0.5) { field[i] = -1; continue; }
    let f = (c.armT[i] - (2 - spec.cuff)) * segLen;
    if (spec.fingerless) f = Math.min(f, (2.42 - c.armT[i]) * segLen);
    field[i] = f;
  }
  return bodyShell(host, field, { offset: spec.offset, loose: spec.smooth, hemWidth: 0.025 });
}

function hatShells(host, spec) {
  const L = host.landmarks;
  const k = L.H / 0.235;
  const earZ = L.earL[2];
  const parts = [];
  const fieldFn = (q) => {
    const t = smoothstep(earZ + 0.04 * k, earZ - 0.06 * k, q[2]);
    const yb = L.eyeY + (spec.front + (spec.back - spec.front) * t) * k;
    return (q[1] - yb) / (0.006 * k);
  };
  // Knit hats slouch a little at the back of the crown instead of sitting like a helmet.
  const slouch = spec.fabric === 'knit'
    ? (q) => 0.009 * smoothstep(L.center[2], L.backZ, q[2]) * smoothstep(L.eyeY + 0.05 * k, L.top, q[1])
    : null;
  const crown = headShell(host, fieldFn, { offset: spec.offset, top: spec.top, smooth: 8, fringe: 0.001, extraOffset: slouch });
  if (!crown) return [];
  crown.hem = new Float32Array(crown.positions.length / 3);
  crown.part = new Float32Array(crown.positions.length / 3);
  for (let i = 0; i < crown.hem.length; i++) {
    const rd = crown.rimDist[i];
    if (spec.band && rd < 0.022 * k) crown.part[i] = 2;
  }
  const round = (spec.brim || spec.crown || spec.cuff) ? rimOf(host, crown) : null;
  const mainCrown = spec.crown ? crownMesh(host, spec, round) : spec.cuff ? beanieMesh(host, spec, crown, round) : crown;
  parts.push(mainCrown);
  if (spec.brim) parts.push(brimMesh(spec.brim, round));
  if (spec.bobble) {
    let top = 0, ti = 0;
    for (let i = 0; i < mainCrown.positions.length / 3; i++) if (mainCrown.positions[i * 3 + 1] > top) { top = mainCrown.positions[i * 3 + 1]; ti = i; }
    const r = spec.bobble * k;
    parts.push(sphereMesh([mainCrown.positions[ti * 3], top + r * 0.7, mainCrown.positions[ti * 3 + 2]], r, BONE.Bip01_Head, 3, 0.25));
  }
  return parts;
}

// ---------------------------------------------------------------------------
// Fabric material
// ---------------------------------------------------------------------------

const FABRIC_GLSL = /* glsl */`
uniform int uFabric; uniform int uPattern; uniform vec3 uColA; uniform vec3 uColB; uniform vec3 uColTrim;
uniform float uScale; uniform float uHiVis; uniform vec4 uPocket; uniform vec4 uChest; uniform float uPlacket; uniform float uSeed;
varying float vHem; varying float vPart;
float cgBand(float x, float w) { return smoothstep(w, w * 0.5, abs(fract(x) - 0.5)); }
`;

export function fabricMaterial(item) {
  const fab = FABRICS[item.fabric] || FABRICS.cotton;
  const mat = new THREE.MeshPhysicalMaterial({
    color: 0xffffff,
    roughness: fab.rough,
    metalness: 0,
    sheen: fab.sheen,
    sheenRoughness: 0.75,
    sheenColor: new THREE.Color(item.color).lerp(new THREE.Color(0xffffff), 0.35),
    clearcoat: item.shine ? 0.8 : fab.clearcoat || 0,
    clearcoatRoughness: 0.35,
    side: THREE.DoubleSide,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1,
    specularIntensity: fab.id === 7 || fab.id === 9 || fab.id === 13 ? 0.8 : 0.35,
  });
  const uniforms = {
    uFabric: { value: fab.id },
    uPattern: { value: PATTERNS[item.pattern || 'solid'] ?? 0 },
    uColA: { value: new THREE.Color(item.color) },
    uColB: { value: new THREE.Color(item.color2 || '#ffffff') },
    uColTrim: { value: new THREE.Color(item.trim || '#f2f0ea') },
    uScale: { value: item.patternScale || 1 },
    uHiVis: { value: item.hiVis ? 1 : 0 },
    uPocket: { value: new THREE.Vector4(...(Array.isArray(item.pocket) ? item.pocket : [0, 0, 0, 0])) },
    // Chest patch pockets: x offset of each pocket centre, bottom y, top y, half width.
    uChest: { value: new THREE.Vector4(...(item.chestPockets || [0, 0, 0, 0])) },
    uPlacket: { value: item.placket || 0 },
    uSeed: { value: (item.seed || 1) % 97 },
  };
  mat.userData.uniforms = uniforms;
  mat.onBeforeCompile = (shader) => {
    withRestPosition(shader);
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nattribute float hem;\nattribute float part;\nvarying float vHem;\nvarying float vPart;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvHem = hem;\nvPart = part;');
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', '#include <common>\n' + FABRIC_GLSL)
      .replace('#include <color_fragment>', `#include <color_fragment>
        vec3 an = abs(normalize(vRestN));
        float hu = an.z > an.x ? vRest.x : vRest.z;
        float vv = vRest.y;
        vec3 col = uColA;
        float sc = uScale;
        if (uPattern == 1) col = mix(uColA, uColB, cgBand(vv * 14.0 * sc, 0.25));
        else if (uPattern == 2) {
          float a = cgBand(vv * 9.0 * sc, 0.22), b = cgBand(hu * 9.0 * sc, 0.22);
          float t = cgBand(vv * 9.0 * sc + 0.5, 0.06) + cgBand(hu * 9.0 * sc + 0.5, 0.06);
          col = mix(uColA, uColB, clamp(a * 0.55 + b * 0.55, 0.0, 1.0));
          col = mix(col, uColA * 0.45, a * b * 0.6);
          col = mix(col, vec3(0.92), clamp(t, 0.0, 1.0) * 0.35);
        } else if (uPattern == 3) {
          vec2 g = vec2(hu, vv) * 22.0 * sc; vec2 cell = fract(g) - 0.5;
          col = mix(uColA, uColB, smoothstep(0.22, 0.18, length(cell)));
        } else if (uPattern == 4) {
          col *= 0.82 + 0.36 * cgNoise(vRest * 260.0);
        } else if (uPattern == 5) {
          float n1 = cgFbm(vRest * 7.0 * sc + uSeed), n2 = cgFbm(vRest * 7.0 * sc + 31.0 + uSeed);
          col = mix(uColA, uColB, step(0.52, n1));
          col = mix(col, uColA * 0.55, step(0.58, n2));
        } else if (uPattern == 6) {
          vec2 g = vec2(hu, vv) * 9.0 * sc; vec2 id = floor(g); vec2 f = fract(g) - 0.5;
          float r = length(f + (vec2(cgHash(vec3(id, 1.0)), cgHash(vec3(id, 2.0))) - 0.5) * 0.4);
          float ang = atan(f.y, f.x);
          float petal = 0.2 + 0.08 * cos(ang * 5.0);
          col = mix(uColA, uColB, smoothstep(petal, petal - 0.03, r));
          col = mix(col, vec3(0.95, 0.85, 0.4), smoothstep(0.06, 0.04, r));
        }
        float weave = 1.0;
        if (uFabric == 3) {
          float diagonal = (vRest.x + vRest.z + vRest.y) * 1400.0;
          float tw = sin(diagonal) * (1.0 - smoothstep(1.0, 3.14, fwidth(diagonal)));
          weave = 0.86 + 0.14 * tw;
          col = mix(col, col * 1.45 + 0.04, cgFbm(vRest * vec3(6.0, 2.0, 6.0) + uSeed) * 0.35);
        } else if (uFabric == 1) {
          weave = 0.78 + 0.22 * abs(sin(hu * 520.0)) * (0.8 + 0.2 * sin(vv * 900.0));
        } else if (uFabric == 2 || uFabric == 12) {
          weave = 0.9 + 0.12 * cgNoise(vRest * 900.0);
        } else if (uFabric == 7) {
          weave = 0.88 + 0.14 * cgFbm(vRest * 120.0);
        } else if (uFabric == 11) {
          weave = 0.72 + 0.28 * abs(sin((hu + vv) * 900.0)) * abs(sin((hu - vv) * 900.0));
          col *= vec3(1.0, 0.95, 0.8);
        } else if (uFabric != 9 && uFabric != 13) {
          weave = 0.92 + 0.08 * sin(hu * 1800.0) * sin(vv * 1800.0);
        }
        col *= weave;
        if (uHiVis > 0.5) {
          float tape = cgBand(vv * 7.0, 0.07);
          col = mix(vec3(0.85, 0.95, 0.05), vec3(0.82), tape);
        }
        if (uPlacket > 0.5 && abs(vRest.x) < 0.006 && vRestN.z > 0.3) {
          col = uPlacket > 1.5 ? vec3(0.55, 0.55, 0.58) : col * 0.82;
          if (uPlacket < 1.5 && cgBand(vRest.y * 11.0, 0.12) > 0.5) col = vec3(0.9, 0.88, 0.82);
        }
        if (uPocket.w > 0.5 && vRestN.z > 0.4 && abs(vRest.x) < uPocket.x && vRest.y > uPocket.y && vRest.y < uPocket.z) {
          float e = min(uPocket.x - abs(vRest.x), min(vRest.y - uPocket.y, uPocket.z - vRest.y));
          col *= 1.0 - 0.25 * smoothstep(0.006, 0.0, e);
        }
        if (uChest.w > 0.0 && vRestN.z > 0.35) {
          float px = abs(abs(vRest.x) - uChest.x);
          if (px < uChest.w && vRest.y > uChest.y && vRest.y < uChest.z) {
            float e = min(uChest.w - px, min(vRest.y - uChest.y, uChest.z - vRest.y));
            col *= 1.0 - 0.3 * smoothstep(0.004, 0.0, e);
            col *= 1.0 - 0.22 * smoothstep(0.003, 0.0, abs(vRest.y - (uChest.z - 0.018)));
          }
        }
        if (uFabric == 14) col *= 0.9 + 0.2 * cgNoise(vRest * 520.0);
        float stitch = smoothstep(0.08, 0.0, abs(vHem - 0.5)) * step(0.5, fract(hu * 220.0 + vv * 220.0));
        col *= 1.0 - 0.12 * vHem;
        col = mix(col, col * 0.7, stitch * 0.5);
        float lumA = dot(uColA, vec3(0.299, 0.587, 0.114));
        float lumT = dot(uColTrim, vec3(0.299, 0.587, 0.114));
        float isLight = step(0.58, lumA);
        if (vPart > 0.5 && vPart < 1.5) {
          col = uColTrim * (0.96 + 0.04 * cgNoise(vRest * 520.0)) * (1.0 - 0.34 * vHem);
          col = mix(col, col * 0.62, stitch * 0.55);
        } else if (vPart > 1.5 && vPart < 2.5) {
          float braid = cgBand((vRest.x + vRest.z) * 280.0 + vRest.y * 150.0, 0.28);
          col = uColB * (0.80 + 0.22 * braid) * (1.0 - 0.48 * vHem);
        } else if (vPart > 2.5 && vPart < 3.5) {
          vec3 darkRubber = mix(uColA * 0.45, vec3(0.045, 0.048, 0.055), 0.78);
          vec3 gumRubber = mix(uColTrim * vec3(0.32, 0.20, 0.11), vec3(0.28, 0.175, 0.092), 0.76);
          vec3 outCol = lumT < 0.28 ? uColTrim * 0.68 : mix(darkRubber, gumRubber, isLight);
          col = outCol * (0.94 + 0.06 * cgNoise(vRest * 600.0)) * (1.0 - 0.30 * vHem);
        } else if (vPart > 3.5 && vPart < 4.5) {
          vec3 veryDarkSuede = uColA * 1.42 + vec3(0.013, 0.014, 0.017);
          vec3 midToneSuede = uColA * 0.72;
          vec3 darkRegimeSuede = mix(veryDarkSuede, midToneSuede, smoothstep(0.08, 0.26, lumA));
          vec3 lightSuede = mix(uColA * vec3(0.62, 0.59, 0.54), vec3(0.46, 0.43, 0.38), 0.48);
          col = mix(darkRegimeSuede, lightSuede, isLight);
          col *= (0.93 + 0.11 * cgNoise(vRest * 820.0)) * (1.0 - 0.28 * vHem);
          col = mix(col, col * 0.66, stitch * 0.52);
        } else if (vPart > 4.5 && vPart < 5.5) {
          vec3 onDark = mix(uColTrim, uColB, 0.45) * 0.96;
          vec3 onLight = mix(uColA * 0.12, vec3(0.048, 0.068, 0.108), 0.76);
          col = mix(onDark, onLight, isLight) * (1.0 - 0.22 * vHem);
          col = mix(col, col * 0.68, stitch * 0.48);
        } else if (vPart > 5.5) {
          vec3 eyeDark = vec3(0.20, 0.21, 0.23);
          vec3 eyeLight = vec3(0.11, 0.125, 0.15);
          col = mix(eyeDark, eyeLight, isLight) * (0.94 + 0.08 * cgNoise(vRest * 700.0)) * (1.0 - 0.82 * vHem);
        }
        #ifdef USE_MAP
          col = mix(col, uColTrim, diffuseColor.r * smoothstep(.1,.55,vRestN.z));
        #endif
        // Undersides (hat brims, hems, sleeves' lower faces) sit in their own shadow; the ground
        // bounce in the hemisphere light would otherwise light them up as pale strips.
        col *= mix(0.4, 1.0, smoothstep(-0.8, 0.1, normalize(vRestN).y));
        if (!gl_FrontFacing) col *= 0.6;
        diffuseColor.rgb = col;`)
      .replace('#include <roughnessmap_fragment>', `#include <roughnessmap_fragment>
        if (vPart > 0.5 && vPart < 1.5) roughnessFactor = 0.52;
        else if (vPart > 2.5 && vPart < 3.5) roughnessFactor = 0.72;
        else if (vPart > 3.5 && vPart < 4.5) roughnessFactor = 0.90;
        else if (vPart > 4.5 && vPart < 5.5) roughnessFactor = 0.46;`)
      .replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>
        vec3 wn = vec3(cgNoise(vRest * 700.0), cgNoise(vRest * 700.0 + 9.0), cgNoise(vRest * 700.0 + 17.0)) - 0.5;
        float amt = uFabric == 9 || uFabric == 13 ? 0.02 : uFabric == 7 ? 0.12 : uFabric == 1 ? 0.35 : 0.22;
        if (vPart > 0.5 && vPart < 1.5) amt = 0.04;
        else if (vPart > 2.5 && vPart < 3.5) amt = 0.06;
        else if (vPart > 4.5 && vPart < 5.5) amt = 0.07;
        normal = normalize(normal + wn * amt);`);
  };
  mat.customProgramCacheKey = () => 'cg-fabric';
  return mat;
}

function toGarmentMesh(data, item, skeleton, name) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(data.positions, 3));
  g.setAttribute('hem', new THREE.BufferAttribute(data.hem, 1));
  g.setAttribute('part', new THREE.BufferAttribute(data.part, 1));
  g.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(data.skinIndex, 4));
  g.setAttribute('skinWeight', new THREE.Float32BufferAttribute(data.skinWeight, 4));
  g.setIndex(new THREE.BufferAttribute(data.indices, 1));
  g.computeVertexNormals();
  const mat = fabricMaterial(item);
  if (item.text && item.printArea) mat.map = screenPrint(g, item);
  g.userData.evenHems = data.evenHems ?? null; // 0 to 1: how much its edges are evened out there (hems.js)
  g.userData.stiff = data.stiff ?? null; // 0 to 1: how little it goes into the folds of the skin (clothOnSkin.js)
  g.userData.source = data.source ?? null; // the point of the body each point was cut from, -1 if none
  g.userData.panelStart = data.panelStart;
  if (data.panelMeta) g.userData.panelMeta = data.panelMeta;
  return skinned(g, mat, skeleton, name);
}

function mergeParts(parts) {
  parts = parts.filter(Boolean);
  if (!parts.length) return null;
  let nv = 0, ni = 0;
  for (const p of parts) { nv += p.positions.length / 3; ni += p.indices.length; }
  const out = { positions: new Float32Array(nv * 3), hem: new Float32Array(nv), part: new Float32Array(nv), skinIndex: new Uint16Array(nv * 4), skinWeight: new Float32Array(nv * 4), indices: new Uint32Array(ni) };
  let ov = 0, oi = 0;
  for (const p of parts) {
    const n = p.positions.length / 3;
    if (p.panelStart !== undefined) out.panelStart = ov + p.panelStart;
    if (p.panelMeta) out.panelMeta = p.panelMeta;
    if (p.evenHems) (out.evenHems ??= new Float32Array(nv)).set(p.evenHems, ov);
    if (p.stiff) (out.stiff ??= new Float32Array(nv)).set(p.stiff, ov);
    if (p.source) (out.source ??= new Int32Array(nv).fill(-1)).set(p.source, ov);
    out.positions.set(p.positions, ov * 3); out.hem.set(p.hem, ov); out.part.set(p.part, ov);
    out.skinIndex.set(p.skinIndex, ov * 4); out.skinWeight.set(p.skinWeight, ov * 4);
    for (let i = 0; i < p.indices.length; i++) out.indices[oi + i] = p.indices[i] + ov;
    ov += n; oi += p.indices.length;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Dressing
// ---------------------------------------------------------------------------

const UNDER_TOP = { sleeve: -1, hem: 0.63, neck: 'scoop', depth: 0.1, offset: 0.003, loose: 1, fabric: 'jersey' };
const UNDER_VEST = { sleeve: -1, hem: 0.16, neck: 'scoop', depth: 0.06, offset: 0.003, loose: 1, fabric: 'jersey' };
const UNDER_BOTTOM = { waist: 0.17, leg: 0.06, offset: 0.0025, loose: 0, fabric: 'jersey' };

// The points of the body nobody can see under a shell: those deeper than `margin` inside its edge, and deeper where the edge
// stands off the body, as that of a collar or a wide cuff does, since one looks in under it there.
function outOfSight(host, shell, margin) {
  const B = host.body.positions, P = shell.positions, out = [];
  const edgeX = [], edgeY = [], edgeZ = [], edgeFar = [];
  let most = margin;
  for (let i = 0; i < shell.source.length; i++) {
    if (!shell.cut[i]) continue;
    const v = shell.source[i];
    const ex = P[i * 3], ey = P[i * 3 + 1], ez = P[i * 3 + 2];
    const g = Math.hypot(ex - B[v * 3], ey - B[v * 3 + 1], ez - B[v * 3 + 2]);
    const far = margin + 3.7 * Math.max(0, g - 0.008);
    edgeX.push(ex); edgeY.push(ey); edgeZ.push(ez); edgeFar.push(far);
    if (far > most) most = far;
  }
  const nEdge = edgeX.length;
  const exArr = Float64Array.from(edgeX), eyArr = Float64Array.from(edgeY), ezArr = Float64Array.from(edgeZ), efArr = Float64Array.from(edgeFar);
  const cell = 0.03;
  let minIx = Infinity, maxIx = -Infinity, minIy = Infinity, maxIy = -Infinity, minIz = Infinity, maxIz = -Infinity;
  if (most > margin && nEdge > 32) {
    for (let e = 0; e < nEdge; e++) {
      const ix = Math.floor(exArr[e] / cell), iy = Math.floor(eyArr[e] / cell), iz = Math.floor(ezArr[e] / cell);
      if (ix < minIx) minIx = ix; if (ix > maxIx) maxIx = ix;
      if (iy < minIy) minIy = iy; if (iy > maxIy) maxIy = iy;
      if (iz < minIz) minIz = iz; if (iz > maxIz) maxIz = iz;
    }
  }
  const nx = minIx <= maxIx ? maxIx - minIx + 1 : 0;
  const ny = minIy <= maxIy ? maxIy - minIy + 1 : 0;
  const nz = minIz <= maxIz ? maxIz - minIz + 1 : 0;
  const nyz = ny * nz;
  const cells = (nx > 0 && nx * nyz <= 65536) ? new Array(nx * nyz) : null;
  if (cells) {
    for (let e = 0; e < nEdge; e++) {
      const idx = (Math.floor(exArr[e] / cell) - minIx) * nyz + (Math.floor(eyArr[e] / cell) - minIy) * nz + (Math.floor(ezArr[e] / cell) - minIz);
      if (cells[idx]) cells[idx].push(e); else cells[idx] = [e];
    }
  }
  const maxR = cells ? Math.max(nx, ny, nz) + 2 : 0;
  for (let i = 0; i < shell.source.length; i++) {
    const d = shell.rimDist[i];
    if (shell.cut[i] || d <= margin) continue;
    let need = margin;
    if (d < most) {
      const px = P[i * 3], py = P[i * 3 + 1], pz = P[i * 3 + 2];
      let best = Infinity;
      if (cells) {
        const cx = Math.floor(px / cell), cy = Math.floor(py / cell), cz = Math.floor(pz / cell);
        for (let r = 0; r <= maxR; r++) {
          if (best < Infinity && ((r - 1) * cell) ** 2 > best) break;
          const iLo = Math.max(-r, minIx - cx), iHi = Math.min(r, maxIx - cx);
          const jLo = Math.max(-r, minIy - cy), jHi = Math.min(r, maxIy - cy);
          const kLo = Math.max(-r, minIz - cz), kHi = Math.min(r, maxIz - cz);
          if (iLo > iHi || jLo > jHi || kLo > kHi) continue;
          for (let di = iLo; di <= iHi; di++) {
            const ai = di < 0 ? -di : di;
            const rx = (cx + di - minIx) * nyz;
            for (let dj = jLo; dj <= jHi; dj++) {
              const aj = dj < 0 ? -dj : dj;
              const ry = rx + (cy + dj - minIy) * nz;
              if ((ai > aj ? ai : aj) === r) {
                for (let dk = kLo; dk <= kHi; dk++) {
                  const bucket = cells[ry + (cz + dk - minIz)];
                  if (!bucket) continue;
                  for (let m = 0; m < bucket.length; m++) {
                    const e = bucket[m];
                    const dx = px - exArr[e], dy = py - eyArr[e], dz = pz - ezArr[e];
                    const l = dx * dx + dy * dy + dz * dz;
                    if (l < best || (l === best && e < 0)) { best = l; need = efArr[e]; }
                  }
                }
              } else {
                if (-r >= kLo && -r <= kHi) {
                  const bucket = cells[ry + (cz - r - minIz)];
                  if (bucket) {
                    for (let m = 0; m < bucket.length; m++) {
                      const e = bucket[m];
                      const dx = px - exArr[e], dy = py - eyArr[e], dz = pz - ezArr[e];
                      const l = dx * dx + dy * dy + dz * dz;
                      if (l < best) { best = l; need = efArr[e]; }
                    }
                  }
                }
                if (r >= kLo && r <= kHi) {
                  const bucket = cells[ry + (cz + r - minIz)];
                  if (bucket) {
                    for (let m = 0; m < bucket.length; m++) {
                      const e = bucket[m];
                      const dx = px - exArr[e], dy = py - eyArr[e], dz = pz - ezArr[e];
                      const l = dx * dx + dy * dy + dz * dz;
                      if (l < best) { best = l; need = efArr[e]; }
                    }
                  }
                }
              }
            }
          }
        }
      } else {
        for (let e = 0; e < nEdge; e++) {
          const dx = px - exArr[e], dy = py - eyArr[e], dz = pz - ezArr[e];
          const l = dx * dx + dy * dy + dz * dz;
          if (l < best) { best = l; need = efArr[e]; }
        }
      }
    }
    if (d > need) out.push(shell.source[i]);
  }
  return out;
}

/** Lays `inner` under `outer` where it would stick out through it, such as a thick hoodie under a thin shirt. Next to the
 *  opening it goes down gradually, so that there is no step. */
function layUnder(host, inner, outer, gap = 0.003) {
  const { positions: B, normals: N } = host.body, P = inner.positions, n = inner.source.length;
  const height = (shell, i, v) => [0, 1, 2].reduce((sum, k) => sum + (shell.positions[i * 3 + k] - B[v * 3 + k]) * N[v * 3 + k], 0);
  const above = new Map();
  outer.source.forEach((v, i) => { if (v >= 0) above.set(v, Math.min(above.get(v) ?? Infinity, height(outer, i, v))); });
  const own = new Float32Array(n), adj = adjacency(n, inner.indices);
  for (let i = 0; i < n; i++) {
    const v = inner.source[i], top = v >= 0 ? above.get(v) : undefined;
    if (top !== undefined) own[i] = Math.max(0, height(inner, i, v) - Math.max(0.0015, top - gap));
  }
  let down = own;
  for (let pass = 0; pass < 12; pass++) {
    const next = Float32Array.from(own);
    for (let i = 0; i < n; i++) {
      let sum = 0; const from = adj.offsets[i], to = adj.offsets[i + 1];
      for (let k = from; k < to; k++) sum += down[adj.list[k]];
      if (to > from) next[i] = Math.max(own[i], sum / (to - from));
    }
    down = next;
  }
  for (let i = 0; i < n; i++) {
    const v = inner.source[i];
    if (v < 0 || !down[i]) continue;
    const d = Math.min(down[i], Math.max(0, height(inner, i, v) - 0.0015));
    for (let k = 0; k < 3; k++) P[i * 3 + k] -= N[v * 3 + k] * d;
  }
}

export function dress(character, outfit) {
  if (character.detailHands) {
    character.detailHands.removeFromParent();
    character.detailHands.geometry.dispose();
    character.detailHands = null;
    character.meshes.body.geometry.setDrawRange(0, Infinity);
  }
  character.updateMotion = null;
  const host = character.host;
  for (const m of character.garments || []) {
    m.material.map?.dispose();
    m.parent?.remove(m);
    m.geometry.dispose();
    m.material.dispose();
  }
  for (const m of character.hairMeshes || []) {
    m.parent?.remove(m);
    m.geometry.dispose();
    m.material.dispose();
  }
  const meshes = [];
  const nBodyVerts = host.body.positions.length / 3;
  const covered = new Uint8Array(nBodyVerts);
  const shoeCovered = new Uint8Array(nBodyVerts);
  const cover = (shell, margin = 0.012, target = covered) => {
    if (shell?.covered) for (const v of shell.covered) target[v] = 1;
    if (!shell?.source) return;
    for (const v of outOfSight(host, shell, margin)) target[v] = 1;
  };
  const skel = character.skeleton;
  const c = bodyCoords(host);
  const robot = host.kind === 'robot';

  const topSpec = TOPS[outfit.top?.type] || TOPS.none;
  const bottomSpec = BOTTOMS[outfit.bottom?.type] || BOTTOMS.none;
  const cutToFit = canTailor(character); // others get a plain shell of the same kind
  const beneath = () => ({ worn: meshes.slice(), under: covered.some(Boolean) ? (v) => covered[v] : null });
  let tailoredBottom = null;
  const dressLike = outfit.top?.type === 'dress' || outfit.top?.type === 'sundress' || !!topSpec.gown;
  // Base layer keeps every human character decently dressed.
  if (!robot) {
    const bareTop = topSpec.label === 'None';
    if (bareTop && (host.sex === 'female' || host.kind === 'child')) {
      const spec = host.sex === 'female' && host.kind !== 'child' ? UNDER_TOP : UNDER_VEST;
      const sh = topShell(host, spec);
      if (sh) { meshes.push(toGarmentMesh(sh, { fabric: 'jersey', color: outfit.underwear || '#e9e4dc' }, skel, 'undershirt')); cover(sh); }
    }
    if (bottomSpec.label === 'None' || bottomSpec.radial || bottomSpec.open || dressLike) {
      const sh = bottomShell(host, UNDER_BOTTOM);
      if (sh) { meshes.push(toGarmentMesh(sh, { fabric: 'jersey', color: outfit.underwear || '#e9e4dc' }, skel, 'briefs')); cover(sh); }
    }
  }
  const worn = [];
  if (bottomSpec.label !== 'None' && outfit.bottom) {
    const item = { ...bottomSpec, ...outfit.bottom };
    if (bottomSpec.tailored && cutToFit) {
      const shoes = bottomSpec.leg > 1.5 && SHOES[outfit.shoes?.type]?.sole ? shoeShell(host, SHOES[outfit.shoes.type]) : null, on = beneath(); // long legs fall over the shoes
      if (shoes) { const N = computeNormals(shoes.positions, shoes.indices); on.worn.push({ P: shoes.positions.map((x, i) => x + 0.005 * N[i]), N }); } // clear of the tongue and the laces
      const made = tailor(character, outfit.bottom.type, outfit.bottom, { ...on, name: bottomSpec.open ? 'skirt' : 'bottom', key: `${meshes.map((m) => m.name)}|${shoes ? outfit.shoes.type : ''}` });
      const [mesh] = made.meshes; tailoredBottom = mesh; cover(made); meshes.push(mesh); worn.push(mesh.geometry.getAttribute('position').array);
    } else if (bottomSpec.radial) {
      const yTop = c.yT(bottomSpec.waist);
      const yBottom = legHeight(host, bottomSpec.to);
      // Tuck skirt smoothly inside any coat/trenchcoat/cardigan/poncho/cape worn over it
      const underOuterSkirt = Boolean(TOPS[outfit.top?.type]?.skirt && !['dress', 'sundress'].includes(outfit.top?.type));
      const sh = radialShell(host, {
        yTop,
        yBottom,
        flare: underOuterSkirt ? bottomSpec.flare * 0.62 : bottomSpec.flare,
        ease: underOuterSkirt ? 0.006 : bottomSpec.ease,
        pleats: underOuterSkirt ? Math.round((bottomSpec.pleats || 0) * 0.5) : bottomSpec.pleats,
      });
      meshes.push(toGarmentMesh(sh, item, skel, 'skirt'));
      worn.push(sh.positions);
    } else {
      const sh = bottomShell(host, bottomSpec);
      if (sh) { meshes.push(toGarmentMesh(sh, item, skel, 'bottom')); cover(sh); worn.push(sh.positions); }
    }
  }
  let hoodUp = false;
  if (topSpec.tailored && cutToFit) {
    let inside = '';
    if (topSpec.outer) { // worn open, so there is always something in it
      const own = TOPS[outfit.inner?.type], fits = own && own.label !== 'None' && !own.outer && !own.skirt, inner = fits ? outfit.inner : { type: 'boxytee', color: '#d8d3c7' }, spec = TOPS[inner.type]; inside = inner.type;
      if (spec.tailored) { const made = tailor(character, inner.type, inner, { ...beneath(), name: 'inner', key: `${outfit.bottom?.type}|${meshes.map((m) => m.name)}` }); cover(made); meshes.push(...made.meshes); } else {
        const sh = topShell(host, spec, 0, { sleeve: Math.min(spec.sleeve, 0.3), drapeScale: 0.75 }), item = { ...spec, ...inner, pocket: null }; if (spec.buttons) item.placket = 1; if (spec.zip) item.placket = 2; if (item.text) item.printArea = { x: 0, y: c.yT(0.72), width: 0.2 * c.s };
        if (sh) { if (tailoredBottom) layOver(sh.positions, sh.indices, tailoredBottom.userData.draped, (i) => !(c.arm[sh.source[i]] > 0.35)); meshes.push(toGarmentMesh(sh, item, skel, 'inner')); cover(sh); }
      }
      worn.push(...meshes.slice(-1).map((m) => m.geometry.getAttribute('position').array));
    }
    const made = tailor(character, outfit.top.type, outfit.top, { ...beneath(), key: `${outfit.bottom?.type}|${meshes.map((m) => m.name)}|${inside}` });
    cover(made); meshes.push(...made.meshes); worn.push(...made.meshes.map((m) => m.geometry.getAttribute('position').array));
  } else if (topSpec.label !== 'None' && outfit.top) {
    const innerSpec = TOPS[outfit.inner?.type];
    const layered = !robot && !dressLike && innerSpec && innerSpec.label !== 'None' && !innerSpec.skirt;
    let innerBuild = null;
    if (layered) {
      // Inner layer (tee, hoodie, flannel...) under an outer layer worn open. Its sleeves are cut
      // short under long outer sleeves so they can never poke through.
      const item = { ...innerSpec, ...outfit.inner };
      if (innerSpec.buttons) item.placket = 1;
      if (innerSpec.zip) item.placket = 2;
      if (item.text) item.printArea = { x: 0, y: c.yT(.72), width: .2*c.s };
      item.pocket = innerSpec.pocket ? [0.1 * c.s, c.yT(innerSpec.hem) + 0.03 * c.s, c.yT(innerSpec.hem) + 0.17 * c.s, 1] : null;
      const sleeve = topSpec.sleeve > 1.5 ? Math.min(innerSpec.sleeve, 0.3) : innerSpec.sleeve;
      const sh = topShell(host, innerSpec, 0, { sleeve, drapeScale: 0.75 });
      const innerHoodUp = !!(innerSpec.hood && !topSpec.hood && outfit.inner.hoodUp && host.head);
      const extras = [];
      if (innerSpec.hood && !topSpec.hood) {
        const hood = innerHoodUp ? null : loweredHood(host, innerSpec, { over: topSpec });
        if (hood) extras.push(hood);
        if (innerHoodUp) { extras.push(hoodUpShell(host)); hoodUp = true; }
        if (sh) extras.push(...hoodStrings(host, hood, { sheet: sh, length: 0.13 }));
      }
      innerBuild = { sh, extras, item };
      cover(sh);
    }
    const item = { ...topSpec, ...outfit.top };
    if (item.text) item.printArea = topSpec.zip || topSpec.buttons || layered
      ? { x: .083*c.s, y: c.yT(.74), width: .093*c.s }
      : { x: 0, y: c.yT(.72), width: .22*c.s };
    if (topSpec.buttons) item.placket = 1;
    if (topSpec.zip) item.placket = 2;
    if (topSpec.pocket) item.pocket = [0.1 * c.s, c.yT(topSpec.hem) + 0.03 * c.s, c.yT(topSpec.hem) + 0.17 * c.s, 1];
    if (topSpec.pocket2) item.chestPockets = [0.075 * c.s, c.yT(0.7), c.yT(0.79), 0.045 * c.s];
    const open = layered ? (outfit.top.open ?? 0.8) : (outfit.top.open ?? topSpec.openDefault ?? 0);
    if (open) item.placket = 0;
    // Let thin shirts end just inside the waistband. Two independently
    // draped shells at near-identical offsets otherwise intersect at the hips.
    const tucked = !layered && !robot && bottomSpec.waist && !bottomSpec.radial &&
      ['tee', 'polo', 'tank', 'shirt', 'blouse', 'longsleeve'].includes(item.type);
    const cut = tucked ? { ...topSpec, hem: Math.max(topSpec.hem, bottomSpec.waist - .035) } : topSpec;
    const sh = topShell(host, cut, layered ? 1 : 0, { open, skirtContinues: !!topSpec.skirt });
    if (tucked && sh) {
      const waist = c.yT(bottomSpec.waist);
      for (let i = 0; i < sh.source.length; i++) {
        const j = sh.source[i];
        if (j < 0 || c.arm[j] > .35) continue;
        const w = 1 - smoothstep(waist - .01*c.s, waist + .045*c.s, sh.positions[3*i+1]);
        for (let k = 0; k < 3; k++) {
          const inside = host.body.positions[3*j+k] + host.body.normals[3*j+k]*.002;
          sh.positions[3*i+k] += w*(inside-sh.positions[3*i+k]);
        }
      }
    }
    if (tailoredBottom && !tucked && sh) layOver(sh.positions, sh.indices, tailoredBottom.userData.draped, (i) => !(c.arm[sh.source[i]] > 0.35)); // it stands off the body more than a shell does
    if (innerBuild) {
      // Hide inner-layer torso/shoulder triangles completely covered by the outer jacket so the
      // inner tee can never poke through the outer back or shoulders during walk/action poses.
      if (innerBuild.sh && sh?.source) {
        const topCov = new Uint8Array(host.body.positions.length / 3);
        for (const v of outOfSight(host, sh, 0.018)) topCov[v] = 1;
        const iSrc = innerBuild.sh.source;
        const iIdx = innerBuild.sh.indices;
        const kept = [];
        for (let t = 0; t < iIdx.length; t += 3) {
          const a = iIdx[t], b = iIdx[t + 1], d = iIdx[t + 2];
          if (iSrc[a] >= 0 && iSrc[b] >= 0 && iSrc[d] >= 0 && topCov[iSrc[a]] && topCov[iSrc[b]] && topCov[iSrc[d]]) continue;
          kept.push(a, b, d);
        }
        layUnder(host, innerBuild.sh, sh);
        innerBuild.sh.indices = new Uint32Array(kept);
        // Where it was cut away under the outer layer it has no hem.
        for (const side of edgesOf(kept, iSrc.length)) for (const i of side) if (!innerBuild.sh.cut[i]) innerBuild.sh.evenHems[i] = 0;
      }
      const mergedInner = mergeParts([innerBuild.sh, ...innerBuild.extras]);
      if (mergedInner) { meshes.push(toGarmentMesh(mergedInner, innerBuild.item, skel, 'inner')); worn.push(mergedInner.positions); }
    }
    const parts = [sh];
    hoodUp = hoodUp || !!(topSpec.hood && outfit.top.hoodUp && host.head);
    const outerHoodUp = !!(topSpec.hood && outfit.top.hoodUp && host.head);
    const hood = topSpec.hood && !outerHoodUp ? loweredHood(host, topSpec, { open }) : null;
    if (hood) parts.push(hood);
    if (outerHoodUp) parts.push(hoodUpShell(host));
    if (topSpec.hood && !open && sh) parts.push(...hoodStrings(host, hood, { sheet: sh, length: outerHoodUp ? 0.17 : 0.13, lift: outerHoodUp ? 0.01 : 0 }));
    if (topSpec.skirt) {
      const yTop = c.yT(topSpec.hem + 0.028);
      const yBottom = legHeight(host, topSpec.skirt.to);
      const useArc = open || topSpec.skirt.backArc;
      const overRadialSkirt = Boolean(bottomSpec.radial);
      // Tuck any inner skirt mesh strictly inside the outer coat's rigid upper torso shell (no waist poke-through)
      // and cull upper skirt triangles completely hidden behind the coat's rigid back/sides.
      if (overRadialSkirt && sh) {
        const innerSkirtMesh = meshes.find((m) => m.name === 'skirt');
        const sp = innerSkirtMesh?.geometry?.attributes?.position?.array;
        const sIdxAttr = innerSkirtMesh?.geometry?.index;
        if (sp && sh.positions) {
          const cz = host.joints[BONE.Bip01_Pelvis][2];
          const TB = 48, TY = 14;
          let yMin = 1e9, yMax = -1e9;
          for (let i = 0; i < sh.positions.length; i += 3) {
            if (sh.source?.[i / 3] >= 0 && c.arm[sh.source[i / 3]] > 0.35) continue;
            const y = sh.positions[i + 1];
            if (y < yMin) yMin = y;
            if (y > yMax) yMax = y;
          }
          const topEnv = new Float32Array(TY * TB);
          if (yMax > yMin + 0.01) {
            for (let i = 0; i < sh.positions.length; i += 3) {
              if (sh.source?.[i / 3] >= 0 && c.arm[sh.source[i / 3]] > 0.35) continue;
              const x = sh.positions[i], y = sh.positions[i + 1], z = sh.positions[i + 2] - cz;
              const iy = Math.min(TY - 1, Math.max(0, Math.floor(((y - yMin) / (yMax - yMin)) * TY)));
              let th = Math.atan2(x, z); if (th < 0) th += Math.PI * 2;
              const it = Math.floor((th / (Math.PI * 2)) * TB) % TB;
              const r = Math.hypot(x, z);
              if (r > topEnv[iy * TB + it]) topEnv[iy * TB + it] = r;
            }
            // Note: keep open front bins at 0 so inner skirt stays visible cleanly in open coat lapel gap.
            const tuckedV = new Uint8Array(sp.length / 3);
            for (let i = 0; i < sp.length; i += 3) {
              const vi = i / 3;
              const y = sp[i + 1];
              if (y < yMin - 0.01 || y > yMax + 0.01) continue;
              const iy = Math.min(TY - 1, Math.max(0, Math.floor(((y - yMin) / (yMax - yMin)) * TY)));
              const x = sp[i], z = sp[i + 2] - cz;
              let th = Math.atan2(x, z); if (th < 0) th += Math.PI * 2;
              const it = Math.floor((th / (Math.PI * 2)) * TB) % TB;
              // Require neighboring bins also covered so we never cull/pin right along the visible front lapel edge
              const lim = topEnv[iy * TB + it];
              const limL = topEnv[iy * TB + ((it + TB - 1) % TB)];
              const limR = topEnv[iy * TB + ((it + 1) % TB)];
              const r = Math.hypot(x, z);
              if (lim > 0.06 && r > lim - 0.012) {
                const sc = Math.max(0.04, lim - 0.012) / r;
                sp[i] = x * sc;
                sp[i + 2] = cz + z * sc;
              }
              if (y > yMin + 0.018 && lim > 0.06 && limL > 0.06 && limR > 0.06) tuckedV[vi] = 1;
            }
            if (sIdxAttr) {
              const oldI = sIdxAttr.array;
              const kept = [];
              for (let t = 0; t < oldI.length; t += 3) {
                const a = oldI[t], b = oldI[t + 1], d = oldI[t + 2];
                if (tuckedV[a] && tuckedV[b] && tuckedV[d]) continue;
                kept.push(a, b, d);
              }
              innerSkirtMesh.geometry.setIndex(kept);
            }
            innerSkirtMesh.geometry.attributes.position.needsUpdate = true;
            const wIdx = worn.length - 1;
            if (wIdx >= 0 && worn[wIdx].length === sp.length) worn[wIdx] = sp;
          }
        }
      }
      const sk = radialShell(host, {
        yTop, yBottom,
        flare: topSpec.skirt.flare,
        // extraPts already includes the inner skirt/trousers silhouette — keep ease crisp with zero boxy hip shelf
        ease: overRadialSkirt ? 0.008 : topSpec.skirt.ease + (topSpec.offset > 0.01 ? 0.004 : 0),
        offsetTop: topSpec.offset + (overRadialSkirt ? 0.002 : 0.004),
        pleats: topSpec.skirt.pleats || 0,
        // Worn open or cape-backed: cleanly frame the front opening to match upper bodice lapels (~28-34 deg half-angle)
        arc: useArc ? (() => Math.PI - 0.28 - 0.22 * (open || 0.75)) : null,
        arcCenter: Math.PI,
        extraPts: worn,
        matchShell: sh,
      });
      // Mask inner-skirt triangles occluded behind the closed back/sides of an outer coat/cardigan/cape,
      // keeping the inner skirt 100% visible in the open front lapels and cleanly below shorter coat hems.
      if (overRadialSkirt) {
        const innerSkirtMesh = meshes.find((m) => m.name === 'skirt');
        const sp = innerSkirtMesh?.geometry?.attributes?.position?.array;
        const sIdxAttr = innerSkirtMesh?.geometry?.index;
        if (sp && sIdxAttr) {
          const cz = host.joints[BONE.Bip01_Pelvis][2];
          const outerHalfArc = useArc ? (Math.PI - 0.28 - 0.22 * (open || 0.75)) : Math.PI;
          const hiddenHalfArc = Math.max(0, outerHalfArc - 0.24); // leave ~14 deg visible inside front lapels
          // If the coat reaches as low as (or lower than) the inner skirt, mask right to the hem so no sliver peeks out;
          // otherwise leave the inner skirt visible cleanly beneath a shorter coat/cardigan hem.
          const innerBottomY = legHeight(host, bottomSpec.to);
          const coatBottom = innerBottomY >= yBottom - 0.04 ? yBottom - 0.02 : yBottom + 0.032;
          const occV = new Uint8Array(sp.length / 3);
          for (let i = 0; i < sp.length; i += 3) {
            const vi = i / 3;
            const y = sp[i + 1];
            if (y < coatBottom) continue;
            const x = sp[i], z = sp[i + 2] - cz;
            let dBack = Math.atan2(x, z) - Math.PI;
            while (dBack > Math.PI) dBack -= Math.PI * 2;
            while (dBack < -Math.PI) dBack += Math.PI * 2;
            if (Math.abs(dBack) <= hiddenHalfArc) occV[vi] = 1;
          }
          const oldI = sIdxAttr.array;
          const kept = [];
          for (let t = 0; t < oldI.length; t += 3) {
            const a = oldI[t], b = oldI[t + 1], d = oldI[t + 2];
            if (occV[a] && occV[b] && occV[d]) continue;
            kept.push(a, b, d);
          }
          innerSkirtMesh.geometry.setIndex(kept);
        }
      }
      parts.push(sk);
    }
    const merged = mergeParts(parts);
    if (merged) { meshes.push(toGarmentMesh(merged, item, skel, 'top')); worn.push(merged.positions); }
    cover(sh);
  }
  if (outfit.shawl && !robot) {
    // A wool blanket wrapped round the shoulders: a thick, very loose open poncho that hangs off
    // the upper arms and settles over the lap line.
    const spec = { sleeve: 0.62, hem: 0.18, neck: 'v', depth: 0.16, offset: 0.03, loose: 16, fabric: 'wool', collar: 0.018, drape: 1, sleeveDrape: 1, sleeveTaper: 1.45, folds: 1.6 };
    const sh = topShell(host, spec, 3, { open: 0.9 });
    if (sh) {
      meshes.push(toGarmentMesh(sh, { ...spec, color: outfit.shawl.color || '#6d6f6c', color2: outfit.shawl.color2 || '#3a3c3a', pattern: outfit.shawl.pattern || 'stripes', patternScale: 0.5, seed: outfit.seed }, skel, 'shawl'));
      worn.push(sh.positions);
    }
  }
  if (outfit.apron && !robot) {
    // A bib apron over everything: hangs flat from the chest, wraps the hips below the waist.
    const waistY = c.yT(0.3);
    const sh = radialShell(host, {
      yTop: c.yT(0.8), yBottom: legHeight(host, 0.95), flare: 0.02, ease: 0.006, offsetTop: 0.008,
      arc: (y) => 0.62 + 0.6 * smoothstep(waistY + 0.05, waistY - 0.03, y), extraPts: worn, waistY,
    });
    meshes.push(toGarmentMesh(sh, { fabric: 'canvas', color: outfit.apron.color || '#c7b99e', trim: outfit.apron.trim || '#6b5a44', seed: outfit.seed }, skel, 'apron'));
  }
  if (outfit.scarf && !robot) {
    const sh = scarfShell(host, outfit.scarf, topSpec.offset || 0.012, worn);
    if (sh) {
      meshes.push(toGarmentMesh(sh, {
        fabric: outfit.scarf.fabric || 'wool',
        color: outfit.scarf.color || '#a63e2e',
        color2: outfit.scarf.color2 || '#e6dcc8',
        pattern: outfit.scarf.pattern || 'stripes',
        patternScale: 0.6,
        seed: outfit.seed,
      }, skel, 'scarf'));
      worn.push(sh.positions);
    }
  }
  let lift = 0;
  const shoeSpec = SHOES[outfit.shoes?.type] || SHOES.none;
  if (shoeSpec.label !== 'Barefoot' && outfit.shoes) {
    const sh = shoeShell(host, shoeSpec);
    if (sh) {
      const item = {
        ...shoeSpec,
        ...outfit.shoes,
        color: outfit.shoes.color || '#2f333a',
        trim: outfit.shoes.sole || '#f2f0ea',
        color2: outfit.shoes.laces || '#f4f4f0',
      };
      const shoeMesh = toGarmentMesh(sh, item, skel, 'shoes');
      meshes.push(shoeMesh);
      // Keep footwear skin-hiding separate from trouser/skirt coverage so exposed ankle triangles
      // spanning between a pant hem and a low-top sneaker collar are never culled.
      cover(sh, 0.008, shoeCovered);
      const bottomMesh = !bottomSpec.radial && (bottomSpec.leg ?? 0) >= 1.98
        ? meshes.find((m) => m.name === 'bottom')
        : null;
      if (bottomMesh) drapePantsOverShoes(host, bottomMesh, shoeMesh);
      lift = sh.sole;
    }
  }
  const gloveSpec = GLOVES[outfit.gloves?.type] || GLOVES.none;
  if (gloveSpec.label !== 'None' && outfit.gloves) {
    const sleeved = topSpec.tailored && cutToFit && topSpec.sleeve > 1.5 && !gloveSpec.boxing; // the cuff of a glove goes under a sewn sleeve, not through it
    const sh = gloveShell(host, sleeved ? { ...gloveSpec, cuff: Math.min(gloveSpec.cuff, 0.09) } : gloveSpec);
    if (sh) { meshes.push(toGarmentMesh(sh, { ...gloveSpec, ...outfit.gloves }, skel, 'gloves')); cover(sh, 0.006); }
  }
  if (outfit.mask && !robot && host.head) {
    const mCfg = typeof outfit.mask === 'object' ? outfit.mask : {};
    const sh = surgicalMaskShell(host, mCfg);
    if (sh) {
      meshes.push(toGarmentMesh(sh, {
        fabric: 'cotton',
        color: mCfg.color || '#dde6e8',
        color2: mCfg.strapColor || '#eef2f3',
        trim: '#edf2f4',
        seed: outfit.seed,
      }, skel, 'mask'));
    }
  }
  const hatSpec = HATS[outfit.hat?.type] || HATS.none;
  let hatInfo = hoodUp ? { hidesHair: true, hood: true } : null;
  if (!hoodUp && hatSpec.knitted && outfit.hat && host.head) {
    meshes.push(...knitCap(character, outfit.hat, { bobble: hatSpec.bobble })); hatInfo = hatSpec;
  } else if (!hoodUp && hatSpec.label !== 'None' && outfit.hat && (host.head || host.robotHead)) {
    const parts = hatShells(host, hatSpec);
    const merged = mergeParts(parts);
    if (merged) {
      const item = { ...hatSpec, ...outfit.hat, color2: outfit.hat.color2 || '#222222', trim: outfit.hat.trim || outfit.hat.band || '#1d1b1a' };
      if (item.text) item.printArea = { x: 0, y: host.landmarks.eyeY + (hatSpec.front + .025)*host.landmarks.H/.235, width: .085*host.landmarks.H/.235 };
      meshes.push(toGarmentMesh(merged, item, skel, 'hat'));
      hatInfo = hatSpec;
    }
  }
  // Hide skin under tight garments (evaluating body/leg garments and footwear separately so
  // bridging ankle skin triangles between pant hems and low-top shoes stay intact).
  const B = host.body;
  const idx = [];
  for (let t = 0; t < B.indices.length; t += 3) {
    const a = B.indices[t], b = B.indices[t + 1], d = B.indices[t + 2];
    if ((covered[a] && covered[b] && covered[d]) || (shoeCovered[a] && shoeCovered[b] && shoeCovered[d])) continue;
    idx.push(a, b, d);
  }
  character.meshes.body.geometry.setIndex(new THREE.BufferAttribute(new Uint32Array(idx), 1));
  for (const m of meshes) character.rig.add(m);
  character.garments = meshes;
  character.hairMeshes = (robot || character.skipDressHair) ? [] : buildHair(character, { hat: hatInfo });
  for (const m of character.hairMeshes) character.rig.add(m);
  character.lift = lift;
  character.rig.position.y = lift;
  character.outfit = outfit;
}

function drapePantsOverShoes(host, bottomMesh, shoeMesh) {
  const sc = clamp((host.params?.height || 1.75) / 1.75, 0.55, 1.35);
  const c = bodyCoords(host);
  const bGeo = bottomMesh.geometry;
  const sGeo = shoeMesh.geometry;
  const bp = bGeo.getAttribute('position');
  const sp = sGeo.getAttribute('position');
  const ssi = sGeo.getAttribute('skinIndex');
  const ssw = sGeo.getAttribute('skinWeight');
  const sprt = sGeo.getAttribute('part');
  if (!bp || !sp) return;

  const NA = 36, NY = 18;
  const PITCHES = [-0.38, 0, 0.52]; // -22 deg dorsiflexion .. +30 deg plantarflexion
  let changed = false;

  for (const side of ['L', 'R']) {
    const m = side === 'L' ? 1 : -1;
    const bCalf = BONE[`Bip01_${side}_Calf`];
    const bFoot = BONE[`Bip01_${side}_Foot`];
    const A = host.joints?.[bFoot];
    if (!A) continue;

    const restPitch = c.footRestPitch?.[side] || 0;
    const cp0 = Math.cos(restPitch), sp0 = Math.sin(restPitch);
    let minPantY = Infinity;
    for (let i = 0; i < bp.count; i++) {
      if (bp.getX(i) * m > 0.005) minPantY = Math.min(minPantY, bp.getY(i));
    }
    if (!Number.isFinite(minPantY)) continue;

    // Only measure shoe collar, tongue crest, & heel tab in the actual overlap band near/above the pant hem
    // (never include low midfoot vamp/laces 40 mm below the hem, which would flare the front cuff into a horn!).
    const yLo = Math.max(A[1] - 0.024 * sc, minPantY - 0.012 * sc);
    const yHi = A[1] + 0.048 * sc;
    if (yHi <= yLo + 0.005) continue;
    const ySpan = yHi - yLo;
    const env = new Float32Array(NY * NA);
    let maxCollarY = -Infinity;

    for (let i = 0; i < sp.count; i++) {
      const x = sp.getX(i);
      if (x * m < -0.005) continue;
      const pId = sprt ? sprt.getX(i) : 0;
      if (pId === 1 || pId === 3) continue; // upper collar, heel tab, tongue, eyestay, laces only
      let wCalfShoe = 0;
      if (ssi && ssw) {
        for (let k = 0; k < 4; k++) if (ssi.getComponent(i, k) === bCalf) wCalfShoe += ssw.getComponent(i, k);
      }
      const wFootEff = clamp(1 - wCalfShoe, 0, 1);
      const dyB = sp.getY(i) - A[1], dzB = sp.getZ(i) - A[2];
      // Normalize tiptoe-sculpted bind pose to flat-standing frame first
      const dy0 = restPitch > 0 ? (dyB * (1 - wFootEff) + (dyB * cp0 + dzB * sp0) * wFootEff) : dyB;
      const dz0 = restPitch > 0 ? (dzB * (1 - wFootEff) + (-dyB * sp0 + dzB * cp0) * wFootEff) : dzB;
      const dx = x - A[0];
      // Strictly exclude forefoot vamp/laces ahead of the ankle collar shaft (`dz0 > 58 mm`) so cuffs never flare into bells
      if (Math.abs(dx) > 0.056 * sc || dz0 > 0.058 * sc || dz0 < -0.064 * sc) continue;
      if (A[1] + dy0 >= yLo && A[1] + dy0 <= yHi) {
        maxCollarY = Math.max(maxCollarY, A[1] + dy0);
      }

      // Sweep across walking/Salsa ankle pitch angles so a pure Calf-skinned level cuff never clips collar or heel tab
      for (const alpha of PITCHES) {
        const effA = alpha * wFootEff;
        const ca = Math.cos(effA), sa = Math.sin(effA);
        const dy = dy0 * ca - dz0 * sa;
        const dz = dy0 * sa + dz0 * ca;
        const y = A[1] + dy;
        if (y < yLo || y > yHi || dz > 0.060 * sc || dz < -0.066 * sc) continue;
        const r = Math.hypot(dx, dz);
        let ang = Math.atan2(dx, dz);
        if (ang < 0) ang += Math.PI * 2;
        const iy = clamp(Math.floor(((y - yLo) / ySpan) * NY), 0, NY - 1);
        const ia = Math.floor((ang / (Math.PI * 2)) * NA) % NA;
        if (r > env[iy * NA + ia]) env[iy * NA + ia] = r;
      }
    }
    if (!Number.isFinite(maxCollarY) || maxCollarY < minPantY - 0.010 * sc) continue;

    // Smooth & propagate downward (a trouser cuff hangs down from its upper overlap, never balloons above)
    const dilated = new Float32Array(NY * NA);
    for (let iy = 0; iy < NY; iy++) {
      for (let ia = 0; ia < NA; ia++) {
        let best = 0;
        for (let dy = -1; dy <= 2; dy++) {
          const y2 = clamp(iy + dy, 0, NY - 1);
          const wy = dy === 0 ? 1.0 : 0.96;
          for (let da = -2; da <= 2; da++) {
            const a2 = (ia + da + NA) % NA;
            const wa = Math.abs(da) <= 1 ? 1.0 : 0.95;
            const cand = env[y2 * NA + a2] * wy * wa;
            if (cand > best) best = cand;
          }
        }
        dilated[iy * NA + ia] = best;
      }
    }
    for (let iy = NY - 2; iy >= 0; iy--) {
      for (let ia = 0; ia < NA; ia++) {
        if (dilated[iy * NA + ia] < dilated[(iy + 1) * NA + ia]) {
          dilated[iy * NA + ia] = dilated[(iy + 1) * NA + ia];
        }
      }
    }
    for (let iy = 1; iy < NY; iy++) {
      for (let ia = 0; ia < NA; ia++) {
        if (dilated[iy * NA + ia] < dilated[(iy - 1) * NA + ia] * 0.92) {
          dilated[iy * NA + ia] = dilated[(iy - 1) * NA + ia] * 0.92;
        }
      }
    }
    for (let pass = 0; pass < 2; pass++) {
      const sm = dilated.slice();
      for (let iy = 0; iy < NY; iy++) {
        const yPrev = Math.max(0, iy - 1), yNext = Math.min(NY - 1, iy + 1);
        for (let ia = 0; ia < NA; ia++) {
          const aPrev = (ia + NA - 1) % NA, aNext = (ia + 1) % NA;
          const v = 0.40 * sm[iy * NA + ia]
            + 0.15 * (sm[iy * NA + aPrev] + sm[iy * NA + aNext])
            + 0.15 * (sm[yPrev * NA + ia] + sm[yNext * NA + ia]);
          dilated[iy * NA + ia] = Math.max(sm[iy * NA + ia] * 0.985, v);
        }
      }
    }

    const fadeTop = maxCollarY + 0.036 * sc;
    for (let i = 0; i < bp.count; i++) {
      const x = bp.getX(i);
      if (x * m < -0.005) continue;
      const y = bp.getY(i);
      if (y < yLo - 0.015 * sc || y > fadeTop) continue;
      const z = bp.getZ(i);
      const dx = x - A[0], dz = z - A[2];
      const r = Math.hypot(dx, dz);
      if (r < 1e-4 || r > 0.14 * sc) continue;

      let ang = Math.atan2(dx, dz);
      if (ang < 0) ang += Math.PI * 2;
      const af = (ang / (Math.PI * 2)) * NA - 0.5;
      const a0 = (Math.floor(af) + NA) % NA, a1 = (a0 + 1) % NA;
      const ta = af - Math.floor(af);

      const yf = clamp(((y - yLo) / ySpan) * NY - 0.5, 0, NY - 1.001);
      const iy0 = Math.floor(yf), iy1 = Math.min(NY - 1, iy0 + 1);
      const ty = yf - iy0;
      const r0 = dilated[iy0 * NA + a0] * (1 - ta) + dilated[iy0 * NA + a1] * ta;
      const r1 = dilated[iy1 * NA + a0] * (1 - ta) + dilated[iy1 * NA + a1] * ta;
      const shoeR = r0 * (1 - ty) + r1 * ty;

      if (shoeR > 0.01 * sc) {
        const wFade = 1 - smoothstep(maxCollarY - 0.004 * sc, fadeTop, y);
        const needR = shoeR + 0.0062 * sc;
        const targetR = r + Math.max(0, needR - r) * wFade;
        if (targetR > r + 1e-5) {
          const scale = targetR / r;
          bp.setX(i, A[0] + dx * scale);
          bp.setZ(i, A[2] + dz * scale);
          changed = true;
        }
      }
    }
  }

  if (changed) {
    bp.needsUpdate = true;
    bGeo.computeVertexNormals();
  }
}

function legHeight(host, legT) {
  const c = bodyCoords(host);
  const ch = c.chains.L.leg;
  const s = Math.floor(clamp(legT, 0, 1.999));
  const t = legT - s;
  return ch[s][1] + (ch[s + 1][1] - ch[s][1]) * t;
}

function frontZAt(host, x, y) {
  const P = host.body.positions;
  let z = -Infinity;
  for (let i = 0; i < P.length / 3; i++) {
    if (Math.abs(P[i * 3] - x) < 0.015 && Math.abs(P[i * 3 + 1] - y) < 0.015) z = Math.max(z, P[i * 3 + 2]);
  }
  return Number.isFinite(z) ? z : 0.1;
}

// A hood pulled up: a soft shell over the crown, sides and back of the head, framing the face.
function hoodUpShell(host) {
  const L = host.landmarks;
  const k = L.H / 0.235;
  const earZ = L.earL[2];
  const cy = L.eyeY - 0.01 * k;
  const fieldFn = (q) => {
    const fx = q[0] / (0.068 * k);
    const fy = (q[1] - cy) / (q[1] < cy ? 0.3 * k : 0.075 * k);
    const ell = Math.hypot(fx, fy) - 1;
    const front = (q[2] - (earZ + 0.03 * k)) / (0.012 * k);
    return Math.max(ell * 3, -front);
  };
  const sh = headShell(host, fieldFn, { offset: 0.012, top: 0, smooth: 6, fringe: 0.004 });
  if (!sh) return null;
  const n = sh.positions.length / 3;
  const P = sh.positions, B = sh.base;
  // A hood is a soft bag, not a second skull: it bridges over the ears and any bumps, so the
  // shell is pushed out to a smoothed radial hull of the head (max radius per direction,
  // dilated and blurred), with slack gathering behind and below the back of the skull.
  const c = [0, L.center[1] + 0.005 * k, L.center[2]];
  const NA = 28, NE = 14;
  const binOf = (x, y, z) => {
    const dx = x - c[0], dy = y - c[1], dz = z - c[2];
    const r = Math.hypot(dx, dy, dz) || 1e-6;
    const a = (Math.atan2(dx, dz) / (2 * Math.PI) + 0.5) * NA;
    const e = (Math.asin(clamp(dy / r, -1, 1)) / Math.PI + 0.5) * NE;
    return { r, a, e };
  };
  let hull = new Float32Array(NA * NE);
  for (let i = 0; i < n; i++) {
    const b = binOf(B[i * 3], B[i * 3 + 1], B[i * 3 + 2]);
    const ai = Math.min(NA - 1, Math.floor(b.a)), ei = Math.min(NE - 1, Math.floor(b.e));
    hull[ei * NA + ai] = Math.max(hull[ei * NA + ai], b.r);
  }
  // Fill empty bins from neighbours, dilate, then blur.
  for (let pass = 0; pass < 6; pass++) {
    const nx = new Float32Array(hull);
    for (let e = 0; e < NE; e++) for (let a = 0; a < NA; a++) {
      let m = hull[e * NA + a];
      for (let de = -1; de <= 1; de++) for (let da = -1; da <= 1; da++) {
        const ee = e + de; if (ee < 0 || ee >= NE) continue;
        const aa = (a + da + NA) % NA;
        if (pass < 2 || m === 0) m = Math.max(m, hull[ee * NA + aa]);
      }
      nx[e * NA + a] = m;
    }
    hull = nx;
  }
  for (let pass = 0; pass < 3; pass++) {
    const nx = new Float32Array(hull.length);
    for (let e = 0; e < NE; e++) for (let a = 0; a < NA; a++) {
      let sum = 0, w = 0;
      for (let de = -1; de <= 1; de++) for (let da = -1; da <= 1; da++) {
        const ee = e + de; if (ee < 0 || ee >= NE) continue;
        const v = hull[ee * NA + (a + da + NA) % NA]; if (!v) continue;
        const ww = de === 0 && da === 0 ? 2 : 1; sum += v * ww; w += ww;
      }
      nx[e * NA + a] = w ? sum / w : 0;
    }
    hull = nx;
  }
  const sample = (a, e) => {
    a -= 0.5; e = clamp(e - 0.5, 0, NE - 1.001);
    const a0 = Math.floor(a), e0 = Math.floor(e), fa = a - a0, fe = e - e0;
    const A0 = (a0 + NA) % NA, A1 = (a0 + 1 + NA) % NA, E1 = Math.min(NE - 1, e0 + 1);
    return (hull[e0 * NA + A0] * (1 - fa) + hull[e0 * NA + A1] * fa) * (1 - fe)
      + (hull[E1 * NA + A0] * (1 - fa) + hull[E1 * NA + A1] * fa) * fe;
  };
  sh.hem = new Float32Array(n);
  sh.part = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const x = P[i * 3], y = P[i * 3 + 1], z = P[i * 3 + 2];
    const b = binOf(x, y, z);
    const rd = sh.rimDist[i];
    // Fade the hull in away from the face opening so the edge still frames the face.
    const away = smoothstep(0.004 * k, 0.03 * k, rd);
    const back = smoothstep(c[2], L.backZ, z);
    const low = 1 - smoothstep(L.eyeY, L.top - 0.02 * k, y);
    const target = sample(b.a, b.e) + (0.012 + 0.026 * back * low + 0.005 * (1 - low)) * k;
    // Toward the face the hood hugs the cheeks instead of ballooning out over the ears.
    const front = smoothstep(earZ - 0.01 * k, earZ + 0.035 * k, z);
    let r = b.r + Math.max(0, target - b.r) * away * (1 - 0.62 * front);
    // Rolled drawstring edge standing just off the face.
    r += 0.005 * k * clamp(1 - rd / (0.012 * k), 0, 1);
    const s = r / b.r;
    P[i * 3] = c[0] + (x - c[0]) * s; P[i * 3 + 1] = c[1] + (y - c[1]) * s; P[i * 3 + 2] = c[2] + (z - c[2]) * s;
    // Only shade the front face opening as a hem, not the bottom neck seam.
    const isFaceRim = z > earZ - 0.01 * k && y > L.chinY - 0.01 * k;
    sh.hem[i] = isFaceRim ? clamp(1 - rd / (0.028 * k), 0, 1) : 0;
  }
  // Smoothly drape the hood collar down from the lower head rim onto the neck and shoulders so
  // there is no ragged cliff between the head-skinned hood and the torso collar.
  const neckDrape = hoodNeckCollar(host, sh);
  return neckDrape ? mergeParts([sh, neckDrape]) : sh;
}

// Continuous draped hood collar bridging from the lower rim of hoodUpShell down onto the shoulders.
function hoodNeckCollar(host, headHood) {
  const L = host.landmarks;
  const coords = bodyCoords(host);
  const k = L.H / 0.235;
  const cx = 0, cz = coords.neckZ;
  const yTop = L.chinY + 0.015 * k;
  const yBot = coords.collarY - 0.048 * coords.s;
  if (yTop <= yBot + 0.02) return null;

  // Measure the lower rim radius of the head hood across angles around the back & sides.
  const cols = 32, rows = 8;
  const arcHalf = Math.PI * 0.78; // open at the throat/front, continuous over cheeks/sides/nape
  const rimR = new Float32Array(cols).fill(coords.neckR + 0.032 * k);
  const MP = headHood.positions;
  for (let c = 0; c < cols; c++) {
    const th = Math.PI - arcHalf + (2 * arcHalf * c) / (cols - 1);
    let best = 0;
    for (let i = 0; i < MP.length / 3; i++) {
      const y = MP[i * 3 + 1];
      if (y > yTop + 0.03 * k || y < yBot) continue;
      const dx = MP[i * 3] - cx, dz = MP[i * 3 + 2] - cz;
      let a = Math.atan2(dx, dz); if (a < 0) a += Math.PI * 2;
      let diff = Math.abs(a - th); if (diff > Math.PI) diff = Math.PI * 2 - diff;
      if (diff < 0.22) best = Math.max(best, Math.hypot(dx, dz));
    }
    if (best > 0.05) rimR[c] = best;
  }
  for (let pass = 0; pass < 3; pass++) {
    const tmp = rimR.slice();
    for (let c = 1; c < cols - 1; c++) tmp[c] = 0.25 * rimR[c - 1] + 0.5 * rimR[c] + 0.25 * rimR[c + 1];
    rimR.set(tmp);
  }

  const nv = (rows + 1) * cols;
  const P = new Float32Array(nv * 3);
  const hem = new Float32Array(nv);
  const part = new Float32Array(nv);
  const si = new Uint16Array(nv * 4), sw = new Float32Array(nv * 4);
  for (let r = 0; r <= rows; r++) {
    const v = r / rows; // 0 = tucked into headHood lower rim, 1 = seated smoothly on shoulders/collar
    for (let c = 0; c < cols; c++) {
      const th = Math.PI - arcHalf + (2 * arcHalf * c) / (cols - 1);
      const back = clamp(-Math.cos(th), 0, 1);
      const side = Math.abs(Math.sin(th));
      // Flare gently over the trapezius/shoulders as the hood settles into the garment neckline.
      const flare = (0.022 * side + 0.018 * back) * coords.s * (v * v);
      const fold = 0.004 * k * Math.sin(th * 5 + v * 3.2) * Math.sin(v * Math.PI);
      const rad = rimR[c] - 0.002 * (1 - v) + flare + fold;
      const y = yTop + (yBot - yTop) * v + (1 - back) * 0.018 * k * (1 - v);
      const i = r * cols + c;
      P[i * 3] = cx + Math.sin(th) * rad;
      P[i * 3 + 1] = y;
      P[i * 3 + 2] = cz + Math.cos(th) * rad;
      hem[i] = (c === 0 || c === cols - 1) ? 0.65 : 0;
      const wHead = clamp(1 - v * 1.45, 0, 1);
      const wSpine = clamp((v - 0.35) / 0.65, 0, 1);
      const wNeck = Math.max(0, 1 - wHead - wSpine);
      writeSkin(si, sw, i, [
        [BONE.Bip01_Head, wHead],
        [BONE.Bip01_Neck, wNeck],
        [BONE.Bip01_Spine2, wSpine],
      ]);
    }
  }
  const idx = [];
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols - 1; c++) {
    const a = r * cols + c, b = a + 1, d = a + cols, e = b + cols;
    idx.push(a, d, b, b, d, e);
  }
  return { positions: P, indices: new Uint32Array(idx), skinIndex: si, skinWeight: sw, hem, part, source: null };
}

// Contoured pleated medical surgical mask spanning nose bridge, cheeks and chin, with ear loops.
function surgicalMaskShell(host, { pulledDown = false } = {}) {
  const L = host.landmarks;
  const k = L.H / 0.235;
  const earZ = L.earL[2];
  const yTop = pulledDown ? (L.mouthY - 0.008 * k) : (L.nose[1] + 0.015 * k);
  const yBot = pulledDown ? (L.chinY - 0.032 * k) : (L.chinY - 0.014 * k);
  const halfW = 0.068 * k;
  const fieldFn = (q) => {
    const [x, y, z] = q;
    const ax = Math.abs(x);
    const topCurve = yTop - 0.018 * k * (ax / halfW) ** 1.6;
    const botCurve = yBot + 0.012 * k * (ax / halfW) ** 1.8;
    const fTop = (topCurve - y) / (0.006 * k);
    const fBot = (y - botCurve) / (0.006 * k);
    const fSide = (halfW - ax) / (0.008 * k);
    const fFront = (z - (earZ + 0.022 * k)) / (0.008 * k);
    return Math.min(fTop, fBot, fSide, fFront);
  };
  const sh = headShell(host, fieldFn, { offset: 0.0065, top: 0, smooth: 6, fringe: 0.003 });
  if (!sh) return null;
  const nv = sh.positions.length / 3;
  const P = sh.positions;
  const noseZ = L.nose[2] + 0.007 * k;
  const spanY = Math.max(0.02, yTop - yBot);
  sh.hem = new Float32Array(nv);
  sh.part = new Float32Array(nv);
  for (let i = 0; i < nv; i++) {
    const x = P[i * 3], y = P[i * 3 + 1], z = P[i * 3 + 2];
    const u = clamp((y - yBot) / spanY, 0, 1);
    const cx = clamp(1 - Math.abs(x) / halfW, 0, 1);
    // Bridge smoothly from the nose tip down to the chin instead of pinching into the lips.
    const bridgeZ = noseZ - 0.024 * k * (1 - cx) * (1 - cx) - 0.012 * k * Math.pow(1 - u, 1.4);
    const pleat = 0.0022 * k * Math.sin(u * Math.PI * 6) * cx;
    if (z < bridgeZ) P[i * 3 + 2] = z + (bridgeZ - z) * 0.72 * cx + pleat;
    else P[i * 3 + 2] = z + pleat;
    sh.hem[i] = clamp(1 - sh.rimDist[i] / (0.008 * k), 0, 1);
  }

  // Thin elastic ear loops connecting the mask side corners back around each ear.
  const parts = [sh];
  for (const s of [1, -1]) {
    const ear = s > 0 ? L.earL : L.earR;
    const loopPts = [
      [s * (halfW * 0.88), yTop - 0.018 * k, earZ + 0.032 * k],
      [s * (Math.abs(ear[0]) + 0.008 * k), ear[1] + 0.016 * k, ear[2] - 0.012 * k],
      [s * (Math.abs(ear[0]) + 0.008 * k), ear[1] - 0.022 * k, ear[2] - 0.010 * k],
      [s * (halfW * 0.84), yBot + 0.018 * k, earZ + 0.030 * k],
    ];
    parts.push(strapTube(loopPts, 0.0018 * k, BONE.Bip01_Head));
  }
  return mergeParts(parts);
}

function strapTube(pts, radius, bone) {
  const curve = new THREE.CatmullRomCurve3(pts.map((p) => new THREE.Vector3(...p)));
  const segs = 12, radial = 5;
  const frames = curve.computeFrenetFrames(segs, false);
  const pos = [], idx = [];
  for (let i = 0; i <= segs; i++) {
    const p = curve.getPoint(i / segs);
    const N = frames.normals[i], B = frames.binormals[i];
    for (let j = 0; j <= radial; j++) {
      const a = (j / radial) * Math.PI * 2;
      const ca = Math.cos(a) * radius, sa = Math.sin(a) * radius;
      pos.push(p.x + N.x * ca + B.x * sa, p.y + N.y * ca + B.y * sa, p.z + N.z * ca + B.z * sa);
    }
  }
  for (let i = 0; i < segs; i++) for (let j = 0; j < radial; j++) {
    const a = i * (radial + 1) + j, b = a + 1, d = a + radial + 1, e = d + 1;
    idx.push(a, d, b, b, d, e);
  }
  const n = pos.length / 3;
  const si = new Uint16Array(n * 4), sw = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) { si[i * 4] = bone; sw[i * 4] = 1; }
  return { positions: new Float32Array(pos), indices: new Uint32Array(idx), skinIndex: si, skinWeight: sw, hem: new Float32Array(n), part: new Float32Array(n).fill(2) };
}

// The hood of a top worn down. `over`: what is worn over that top, with the hood outside.
function loweredHood(host, spec, { open = 0, over = null } = {}) {
  const c = bodyCoords(host);
  const layer = (t, extra) => ({ field: (x, y, z) => necklineField(t, c, x, y, z), offset: t.offset + extra, collar: t.collar });
  return hoodDown(host.body, {
    s: c.s, neckZ: c.neckZ, top: c.collarY + 0.075 * c.s, bones: { head: BONE.Bip01_Head, neck: BONE.Bip01_Neck },
    layers: [layer(spec, 0.002), ...(over ? [layer(over, 0.0065)] : [])],
    front: spec.neck === 'v' ? 0.6 : open ? 0.35 : -0.12,
  });
}

// The strings of a hood, one on each side of the throat. `hood`: the hood if it is down; they come out of its edge.
function hoodStrings(host, hood, { sheet, length, lift = 0 }) {
  const c = bodyCoords(host), out = [];
  for (const m of [1, -1]) {
    const x = m * 0.032 * c.s;
    const at = [x, c.collarY - 0.012 * c.s, frontZAt(host, x, c.collarY - 0.02 * c.s) + 0.008 + lift];
    if (hood) {
      const P = hood.positions;
      let best = Infinity;
      for (let i = 0; i < P.length; i += 3) {
        if (hood.hem[i / 3] > 0.7 || hood.hem[i / 3] < 0.3 || P[i + 2] < c.neckZ) continue; // on the outside, just below the edge
        const d = Math.abs(P[i] - x);
        if (d < best - 0.002 || (d < best + 0.002 && P[i + 2] > at[2])) { best = Math.min(best, d); at[1] = P[i + 1]; at[2] = P[i + 2] + 0.001; }
      }
    }
    // The furthest any cloth stands out along the string.
    const near = [];
    for (const { positions: S } of [sheet, hood ?? {}]) for (let i = 0; i < (S?.length ?? 0); i += 3) if (Math.abs(S[i] - x) < 0.014 * c.s && S[i + 2] > c.neckZ && S[i + 1] < at[1] + 0.02) near.push([S[i + 1], S[i + 2]]);
    const zAt = (y) => near.reduce((z, [py, pz]) => (Math.abs(py - y) < 0.014 * c.s ? Math.max(z, pz) : z), -Infinity);
    const cord = cordMesh(at, length * c.s, 0.0025, BONE.Bip01_Spine2, zAt), n = cord.positions.length / 3, ring = 9;
    // Each ring of it goes along with one point of the body, so that it stays round.
    const { positions: B, skinIndex, skinWeight } = host.body;
    cord.source = new Int32Array(n);
    cord.stiff = new Float32Array(n).fill(1);
    for (let i = 0; i < n; i += ring) {
      const y = cord.positions[i * 3 + 1];
      let best = Infinity, v = 0;
      for (let j = 0; j < B.length / 3; j++) {
        if (B[j * 3 + 2] < c.neckZ || c.arm[j] > 0.3) continue;
        const d = (B[j * 3] - x) ** 2 + (B[j * 3 + 1] - y) ** 2;
        if (d < best && B[j * 3 + 1] < c.collarY) { best = d; v = j; }
      }
      cord.source.fill(v, i, i + ring);
      for (let k = i; k < i + ring; k++) for (let q = 0; q < 4; q++) { cord.skinIndex[k * 4 + q] = skinIndex[v * 4 + q]; cord.skinWeight[k * 4 + q] = skinWeight[v * 4 + q]; }
    }
    out.push(cord);
  }
  return out;
}

function scarfShell(host, cfg = {}, outerOffset = 0.012, worn = []) {
  const c = bodyCoords(host);
  const s = c.s;
  const neckZ = c.neckZ;
  const surfaces = [host.body.positions, ...(worn || [])];

  // Sample actual outer garment/body envelope around the neck, shoulder crest, chest & upper back
  // so the scarf wraps strictly OUTSIDE collars, jackets, coats, and shoulder blades.
  const maxRadiusAroundNeck = (yMin, yMax, thCenter, thHalf) => {
    let best = c.neckR + 0.018 * s;
    for (const P of surfaces) {
      for (let i = 0; i < P.length; i += 3) {
        const y = P[i + 1];
        if (y < yMin || y > yMax) continue;
        const x = P[i], z = P[i + 2] - neckZ;
        const r = Math.hypot(x, z);
        if (r > 0.16 * s) continue;
        let dTh = Math.atan2(x, z) - thCenter;
        while (dTh > Math.PI) dTh -= Math.PI * 2;
        while (dTh < -Math.PI) dTh += Math.PI * 2;
        if (Math.abs(dTh) <= thHalf && r > best) best = r;
      }
    }
    return best;
  };

  const maxBackSurfaceZ = (xTarget, yTarget, xBand = 0.065 * s, yBand = 0.045 * s) => {
    let minZ = neckZ - c.neckR - 0.04 * s;
    for (const P of surfaces) {
      for (let i = 0; i < P.length; i += 3) {
        const x = P[i], y = P[i + 1], z = P[i + 2];
        if (Math.abs(x - xTarget) <= xBand && Math.abs(y - yTarget) <= yBand && z < minZ) minZ = z;
      }
    }
    return minZ;
  };

  const maxFrontSurfaceZ = (xTarget, yTarget, xBand = 0.065 * s, yBand = 0.045 * s) => {
    let maxZ = neckZ + c.neckR + 0.04 * s;
    for (const P of surfaces) {
      for (let i = 0; i < P.length; i += 3) {
        const x = P[i], y = P[i + 1], z = P[i + 2];
        if (Math.abs(x - xTarget) <= xBand && Math.abs(y - yTarget) <= yBand && z > maxZ) maxZ = z;
      }
    }
    return maxZ;
  };

  const maxShoulderY = (xTarget, xBand = 0.055 * s) => {
    let maxY = c.collarY + 0.005 * s;
    for (const P of surfaces) {
      for (let i = 0; i < P.length; i += 3) {
        const x = P[i], y = P[i + 1];
        if (y > c.collarY + 0.095 * s || y < c.collarY - 0.04 * s) continue;
        if (Math.abs(x - xTarget) <= xBand && y > maxY) maxY = y;
      }
    }
    return maxY;
  };

  // Part 1: Snug wrapped knit scarf collar resting right at the base of the neck (never floating wide!)
  const collarY = c.collarY - 0.006 * s;
  const tubeR = 0.015 * s;
  const ringU = 28, ringV = 12;
  const ringN = ringU * ringV;
  const rP = new Float32Array(ringN * 3);
  const rHem = new Float32Array(ringN);
  const rPart = new Float32Array(ringN);
  const rSi = new Uint16Array(ringN * 4);
  const rSw = new Float32Array(ringN * 4);

  const ringRad = new Float32Array(ringU);
  const maxNeckRingR = c.neckR + 0.025 * s + Math.min(0.012 * s, outerOffset * 0.45);
  for (let u = 0; u < ringU; u++) {
    const th = (u / ringU) * Math.PI * 2;
    const measured = maxRadiusAroundNeck(collarY - 0.010 * s, collarY + 0.032 * s, th, 0.35);
    ringRad[u] = Math.min(maxNeckRingR, Math.max(c.neckR + 0.018 * s, measured + 0.007 * s));
  }
  for (let pass = 0; pass < 3; pass++) {
    const tmp = ringRad.slice();
    for (let u = 0; u < ringU; u++) {
      ringRad[u] = 0.25 * tmp[(u + ringU - 1) % ringU] + 0.5 * tmp[u] + 0.25 * tmp[(u + 1) % ringU];
    }
  }

  for (let u = 0; u < ringU; u++) {
    const th = (u / ringU) * Math.PI * 2;
    const sinT = Math.sin(th), cosT = Math.cos(th);
    const dip = -0.022 * s * Math.max(0, cosT) + 0.004 * s * Math.max(0, -cosT);
    const rCenter = ringRad[u];
    const foldWave = Math.sin(th * 6) * 0.0018 * s;
    for (let v = 0; v < ringV; v++) {
      const phi = (v / ringV) * Math.PI * 2;
      // Vertically oval cross-section reads as wrapped knit cloth, not a round inflatable ring
      const rr = rCenter + Math.cos(phi) * tubeR * 0.92 + foldWave;
      const yy = collarY + dip + Math.sin(phi) * tubeR * 1.75;
      const idx = u * ringV + v;
      rP[idx * 3] = sinT * rr;
      rP[idx * 3 + 1] = yy;
      rP[idx * 3 + 2] = neckZ + cosT * rr;
      rHem[idx] = 0.12;
      rPart[idx] = 0;
      const neckW = smoothstep(collarY - 0.02 * s, collarY + 0.03 * s, yy) * 0.35;
      writeSkin(rSi, rSw, idx, [[BONE.Bip01_Spine2, 1 - neckW], [BONE.Bip01_Neck, neckW]]);
    }
  }
  const rIdx = [];
  for (let u = 0; u < ringU; u++) {
    const uNext = (u + 1) % ringU;
    for (let v = 0; v < ringV; v++) {
      const vNext = (v + 1) % ringV;
      const a = u * ringV + v, b = uNext * ringV + v, d = u * ringV + vNext, e = uNext * ringV + vNext;
      rIdx.push(a, d, b, b, d, e);
    }
  }
  const collarPart = { positions: rP, indices: new Uint32Array(rIdx), skinIndex: rSi, skinWeight: rSw, hem: rHem, part: rPart };

  // Helper: build a short decorative front lapel tail tucked smoothly down the chest
  const side = cfg.side ?? -1; // main long tail over this shoulder; short tail on opposite front chest
  const buildFrontLapel = () => {
    const fRows = 9, fCols = 7;
    const fN = fRows * fCols;
    const fP = new Float32Array(fN * 3);
    const fHem = new Float32Array(fN);
    const fPart = new Float32Array(fN);
    const fSi = new Uint16Array(fN * 4);
    const fSw = new Float32Array(fN * 4);
    const fSide = -side;
    const fX = fSide * (c.neckR + 0.028 * s);
    const fW = 0.095 * s;
    const fLen = 0.28 * s;
    for (let r = 0; r < fRows; r++) {
      const t = r / (fRows - 1);
      const y = (collarY - 0.012 * s) - t * fLen;
      const zSurf = maxFrontSurfaceZ(fX, y, 0.055 * s, 0.04 * s) + 0.013 * s;
      const widthScale = 0.85 + 0.2 * t;
      for (let col = 0; col < fCols; col++) {
        const u = col / (fCols - 1) - 0.5;
        const idx = r * fCols + col;
        const pleat = Math.cos(u * Math.PI * 2) * 0.004 * s;
        fP[idx * 3] = fX + u * fW * widthScale;
        fP[idx * 3 + 1] = y;
        fP[idx * 3 + 2] = zSurf + pleat;
        fHem[idx] = r === fRows - 1 ? 0.9 : 0.15;
        fPart[idx] = 0;
        writeSkin(fSi, fSw, idx, [[BONE.Bip01_Spine2, 1]]);
      }
    }
    const fIdx = [];
    for (let r = 0; r < fRows - 1; r++) {
      for (let col = 0; col < fCols - 1; col++) {
        const a = r * fCols + col, b = a + 1, d = a + fCols, e = d + 1;
        fIdx.push(a, d, b, b, d, e);
      }
    }
    return { positions: fP, indices: new Uint32Array(fIdx), skinIndex: fSi, skinWeight: fSw, hem: fHem, part: fPart };
  };

  // Part 2: Flowing cloth tail draping OVER the shoulder crest and STRICTLY outside the entire back surface
  const rows = 16, cols = 8;
  const tailN = rows * cols;
  const tP = new Float32Array(tailN * 3);
  const tHem = new Float32Array(tailN);
  const tPart = new Float32Array(tailN);
  const tSi = new Uint16Array(tailN * 4);
  const tSw = new Float32Array(tailN * 4);

  const trailBack = cfg.back !== false;
  const widthM = (cfg.width ?? 0.118) * s;
  const lengthM = (cfg.length ?? 0.54) * s;
  const baseX = side * (c.neckR + 0.015 * s);
  const shoulderRidgeY = maxShoulderY(baseX, 0.06 * s) + 0.010 * s;

  const rowY = new Float32Array(rows);
  const rowZ = new Float32Array(rows);
  const rowX = new Float32Array(rows);
  for (let r = 0; r < rows; r++) {
    const t = r / (rows - 1);
    const y = t < 0.18
      ? (collarY + 0.008 * s) * (1 - t / 0.18) + shoulderRidgeY * (t / 0.18)
      : shoulderRidgeY - ((t - 0.18) / 0.82) * lengthM;
    const xCenter = baseX + side * (0.018 * s * Math.sin(t * Math.PI * 0.7));
    if (trailBack) {
      const startZ = neckZ - (c.neckR + 0.020 * s);
      const blend = smoothstep(0.0, 0.22, t);
      const localBack = maxBackSurfaceZ(xCenter, y, 0.060 * s, 0.036 * s) - 0.008 * s;
      // Gently hug the back contour with slight gravity drop — never project rigidly backward like a stiff plank
      rowZ[r] = startZ * (1 - blend) + (localBack - 0.006 * s * t) * blend;
    } else {
      const localFront = maxFrontSurfaceZ(xCenter, y, 0.060 * s, 0.036 * s) + 0.012 * s;
      rowZ[r] = localFront + 0.005 * s * t;
    }
    rowY[r] = y;
    rowX[r] = xCenter;
  }
  if (trailBack) {
    // Light 2-pass smoothing so the tail drapes softly over the shoulder blades instead of kinking
    for (let pass = 0; pass < 2; pass++) {
      const tmp = rowZ.slice();
      for (let r = 1; r < rows - 1; r++) {
        rowZ[r] = 0.25 * tmp[r - 1] + 0.5 * tmp[r] + 0.25 * tmp[r + 1];
      }
    }
    for (let r = 0; r < rows; r++) {
      const localBack = maxBackSurfaceZ(rowX[r], rowY[r], 0.060 * s, 0.036 * s) - 0.007 * s;
      if (rowZ[r] > localBack) rowZ[r] = localBack;
    }
  }

  for (let r = 0; r < rows; r++) {
    const t = r / (rows - 1);
    const wScale = 0.88 + 0.24 * t;
    for (let col = 0; col < cols; col++) {
      const u = col / (cols - 1) - 0.5;
      const idx = r * cols + col;
      // Soft vertical cloth pleat curvature + subtle inward edge roll
      const edgeCurl = -0.008 * s * (u * u * 4.0) * (trailBack ? -1 : 1);
      const ripple = Math.sin(u * Math.PI * 2 + t * 5.0) * 0.006 * s * t;
      tP[idx * 3] = rowX[r] + u * widthM * wScale;
      tP[idx * 3 + 1] = rowY[r];
      tP[idx * 3 + 2] = rowZ[r] + edgeCurl + (trailBack ? -ripple : ripple);
      tHem[idx] = r >= rows - 2 ? 0.95 : (col === 0 || col === cols - 1 ? 0.55 : 0);
      tPart[idx] = 0;
      const sp1W = smoothstep(0.38, 1.0, t) * 0.45;
      writeSkin(tSi, tSw, idx, [[BONE.Bip01_Spine2, 1 - sp1W], [BONE.Bip01_Spine1, sp1W]]);
    }
  }
  const tIdx = [];
  for (let r = 0; r < rows - 1; r++) {
    for (let col = 0; col < cols - 1; col++) {
      const a = r * cols + col, b = a + 1, d = a + cols, e = d + 1;
      if (trailBack) tIdx.push(a, b, d, b, e, d);
      else tIdx.push(a, d, b, b, d, e);
    }
  }
  const tailPart = {
    positions: tP,
    indices: new Uint32Array(tIdx),
    skinIndex: tSi,
    skinWeight: tSw,
    hem: tHem,
    part: tPart,
    panelStart: 0,
    panelMeta: { rows, cols, closed: false, isScarf: true },
  };
  return mergeParts([collarPart, buildFrontLapel(), tailPart]);
}

// ---------------------------------------------------------------------------
// Outfit generator
// ---------------------------------------------------------------------------

const PALETTES = {
  neutral: ['#1f2326', '#3b3f45', '#6b6f75', '#a8a39a', '#d8d2c4', '#efeae0', '#5a4a3a', '#2c3a4f'],
  earth: ['#6b4f3a', '#8a6f4e', '#a88a5c', '#556045', '#3f4a3a', '#7b3f2a', '#c2a27a', '#4a3b30'],
  bright: ['#d93a3a', '#f2a541', '#f5d547', '#3bb273', '#2f7dd1', '#7a4fd1', '#e86aa6', '#1fb5c1'],
  pastel: ['#f4c2c2', '#f9e0a8', '#c8e6c9', '#b3d4f5', '#d7c4f2', '#f6d1b8', '#bfe3e0', '#fff1c1'],
  denim: ['#2b3a55', '#3d5a80', '#4f6d8f', '#1e2a3d', '#6d86a3'],
  winter: ['#7a1f2b', '#1f3b5a', '#2f4f3f', '#5a5a5a', '#c9b79c', '#e8e2d6', '#8a4b2a'],
  formal: ['#14161a', '#22262e', '#2e3440', '#3c2f2f', '#f3f1ec', '#d9dde3', '#4a1f2a'],
  work: ['#2f3b4a', '#4a4f3a', '#7a6a4a', '#3a3a3a', '#d9772b'],
};

export const THEMES = {
  casual: 'Casual',
  work: 'Workwear',
  formal: 'Formal',
  winter: 'Winter',
  rain: 'Rain',
  sport: 'Sport',
  summer: 'Summer',
  school: 'School',
};

export function generateOutfit(seed, { kind, sex, theme }) {
  const r = rng(seed * 7919 + 13);
  const pick = (o) => {
    const total = Object.values(o).reduce((s, w) => s + w, 0);
    let x = r() * total;
    for (const [k, w] of Object.entries(o)) { x -= w; if (x <= 0) return k; }
    return Object.keys(o)[0];
  };
  const col = (pal) => r.pick(PALETTES[pal]);
  const fem = sex === 'female';
  const child = kind === 'child', senior = kind === 'senior', robot = kind === 'robot';
  theme ||= child ? r.pick(['casual', 'school', 'summer', 'winter', 'sport']) : robot ? r.pick(['work', 'casual', 'winter', 'formal']) : r.pick(Object.keys(THEMES).filter((t) => t !== 'school'));
  const o = { theme, seed };
  const pattern = (weights = { solid: 6, stripes: 1, plaid: 1, dots: 0.5, heather: 1 }) => pick(weights);
  switch (theme) {
    case 'work':
      o.top = { type: pick({ shirt: 2, polo: 1.5, workcoat: 3, jacket: 1.5, cardigan: 1, vest: robot ? 3 : 1 }), color: col('work'), pattern: pattern({ solid: 5, plaid: 2 }) };
      o.bottom = { type: pick({ trousers: 3, jeans: 3 }), color: col(r.chance(0.5) ? 'work' : 'denim') };
      o.shoes = { type: pick({ boots: 4, sneakers: 1 }), color: col('earth'), sole: '#2a2522' };
      if (r.chance(0.45)) o.hat = { type: pick({ hardhat: 3, cap: 2, beanie: 1 }), color: r.pick(['#f2c230', '#f07a20', '#f4f4f0', '#2f7dd1']) };
      if (r.chance(0.35)) o.gloves = { type: 'work', color: col('earth') };
      break;
    case 'formal':
      o.top = { type: fem ? pick({ blouse: 2, dress: 3, trenchcoat: 2.5, coat: 1.5, cardigan: 1.5, cape: 1 }) : pick({ shirt: 3, trenchcoat: 3, coat: 2, turtleneck: 1 }), color: col('formal'), pattern: 'solid' };
      o.bottom = { type: fem ? pick({ flaredskirt: 2.5, pleated: 1.5, wrapskirt: 1.5, skirt: 1.5, maxiskirt: 1.5, trousers: 1.5 }) : 'trousers', color: col('formal') };
      o.shoes = { type: 'dress', color: r.pick(['#1a1412', '#3a2418', '#5a3420']), sole: '#151210' };
      if (r.chance(0.2)) o.hat = { type: 'fedora', color: col('formal') };
      break;
    case 'winter':
      o.top = { type: pick({ trenchcoat: 3, coat: 3, poncho: 2.2, cape: 1.6, cardigan: 1.8, hoodie: 1.5, sweater: 1.5 }), color: col('winter'), pattern: pattern({ solid: 4, plaid: 1.5, stripes: 1, heather: 2 }) };
      o.bottom = { type: pick({ jeans: 3, trousers: 2, flaredskirt: fem ? 1.5 : 0, wrapskirt: fem ? 1.2 : 0, joggers: 1, leggings: fem ? 1 : 0 }), color: col(r.chance(0.6) ? 'denim' : 'neutral') };
      o.shoes = { type: pick({ boots: 4, wellies: 1, sneakers: 1 }), color: col('earth'), sole: '#2a2522' };
      if (r.chance(0.75)) o.hat = { type: pick({ beanie: 2, bobble: 2 }), color: col('winter'), pattern: pick({ solid: 3, stripes: 1 }), color2: col('pastel') };
      if (r.chance(0.6)) o.gloves = { type: pick({ mittens: child ? 3 : 1, gloves: 2, fingerless: 1 }), color: col('winter') };
      break;
    case 'sport':
      o.top = { type: pick({ tee: 3, tank: 2, hoodie: 2, longsleeve: 1 }), color: col('bright'), pattern: pattern({ solid: 4, stripes: 2 }), color2: col('neutral') };
      o.bottom = { type: pick({ shorts: 3, joggers: 3, leggings: fem ? 2 : 0 }), color: col('neutral') };
      o.shoes = { type: 'sneakers', color: col(r.chance(0.5) ? 'bright' : 'neutral'), sole: '#f4f2ee', laces: '#f8f8f6' };
      if (r.chance(0.3)) o.hat = { type: 'cap', color: col('bright') };
      break;
    case 'summer':
      o.top = { type: fem ? pick({ sundress: 3.5, dress: 1.5, poncho: 1, tank: 1.5, tee: 1.5, blouse: 1 }) : pick({ tee: 3, tank: 1, polo: 2, cardigan: 1.2, shirt: 1 }), color: col(r.chance(0.5) ? 'pastel' : 'bright'), pattern: pattern({ solid: 3, stripes: 1, dots: 1, floral: fem ? 2 : 0.3, plaid: 0.5 }), color2: col('pastel') };
      o.bottom = { type: fem ? pick({ flaredskirt: 2.5, wrapskirt: 2, skirt: 1.5, miniskirt: 1.5, shorts: 1.5 }) : pick({ shorts: 3, jeans: 1 }), color: col(r.chance(0.5) ? 'denim' : 'earth') };
      o.shoes = { type: pick({ sneakers: 3, slippers: 1 }), color: col('pastel'), sole: '#f2efe8' };
      if (r.chance(0.45)) o.hat = { type: pick({ sunhat: fem ? 3 : 1, cap: 2 }), color: r.pick(['#d9c79e', '#c9b07a', '#f1ece2']) };
      break;
    case 'school':
      o.top = { type: pick({ polo: 2, sweater: 2, hoodie: 2, cardigan: 1.5, tee: 2 }), color: r.pick(['#1f3b5a', '#7a1f2b', '#2f4f3f', '#efeae0', '#3b3f45']), pattern: pattern({ solid: 5, stripes: 1 }) };
      o.bottom = { type: fem ? pick({ pleated: 2.5, flaredskirt: 1.5, skirt: 1, trousers: 1 }) : pick({ trousers: 2, shorts: 1, jeans: 1 }), color: r.pick(['#2a2f38', '#3b3f45', '#5b5f66', '#2b3a55']), pattern: r.chance(0.3) ? 'plaid' : 'solid', color2: '#7a1f2b' };
      o.shoes = { type: pick({ sneakers: 2, dress: 1 }), color: col('neutral'), sole: '#f2efe8' };
      break;
    default:
      o.top = { type: pick({ tee: 2.5, cardigan: 2.2, trenchcoat: 1.8, poncho: 1.4, cape: 0.9, longsleeve: 1.5, hoodie: 1.8, sweater: 1, shirt: 1, leather: 0.5, dress: fem ? 1.8 : 0 }), color: col(r.chance(0.5) ? 'neutral' : r.pick(['bright', 'earth', 'pastel'])), pattern: pattern(), color2: col('neutral') };
      o.bottom = { type: pick({ jeans: 3.5, trousers: 1, shorts: 1, flaredskirt: fem ? 2.4 : 0, wrapskirt: fem ? 1.8 : 0, skirt: fem ? 1.5 : 0, joggers: 1 }), color: col(r.chance(0.65) ? 'denim' : 'neutral') };
      o.shoes = { type: pick({ sneakers: 4, boots: 1 }), color: col(r.chance(0.5) ? 'neutral' : 'bright'), sole: '#f2efe8' };
      if (r.chance(0.2)) o.hat = { type: pick({ cap: 2, beanie: 1 }), color: col('neutral') };
  }
  // Everyday layering: an open outer layer over a lighter inner one, the commonest real-world look.
  const layerChance = { casual: 0.55, work: 0.6, winter: 0.45, rain: 0.35, sport: 0.15, formal: 0.1, summer: 0.08, school: 0.25 }[theme] ?? 0.3;
  if (!robot && !child && TOPS[o.top.type] && !TOPS[o.top.type].skirt && r.chance(layerChance)) {
    const outer = theme === 'work'
      ? pick({ workcoat: 3.5, trenchcoat: 1.5, flannel: 1.5, jacket: 1.5, denimjacket: 1 })
      : theme === 'winter' ? pick({ trenchcoat: 2.5, coat: 2.5, poncho: 1.5, workcoat: 1, jacket: 1.5 })
        : theme === 'formal' ? pick({ trenchcoat: 2, coat: 2 })
          : pick({ cardigan: 2.5, trenchcoat: 2, workcoat: 2, denimjacket: 2, flannel: 2, poncho: 1.2, jacket: 1.5, hoodie: 1, leather: senior ? 0 : 0.6 });
    const inner = outer === 'hoodie' ? pick({ tee: 3, longsleeve: 1 }) : pick({ tee: 4, hoodie: outer === 'flannel' ? 0.5 : 2, longsleeve: 1, sweater: theme === 'winter' ? 2 : 0.3 });
    o.inner = { type: inner, color: r.pick(['#efeae0', '#d8d2c4', '#2a2c30', '#8a8f96', '#a8a39a', col('earth'), col('neutral')]), pattern: inner === 'tee' && r.chance(0.2) ? 'stripes' : 'solid', color2: col('neutral') };
    const outerCol = outer === 'denimjacket' ? r.pick(['#3d5a80', '#4f6d8f', '#2b3a55', '#6d86a3'])
      : outer === 'flannel' ? r.pick(['#7a1f2b', '#2f4f3f', '#1f3b5a', '#8a4b2a', '#5a5a5a'])
        : outer === 'workcoat' ? r.pick(['#8a6f4e', '#6b5a3a', '#4a4f3a', '#3f4a3a', '#7b5a36'])
          : outer === 'trenchcoat' ? r.pick(['#b8a07a', '#7a6e58', '#3c4348', '#2a333f', '#5f5243'])
            : outer === 'leather' ? r.pick(['#1b1716', '#3a2418'])
              : col(r.chance(0.5) ? 'earth' : 'neutral');
    o.top = {
      type: outer, color: outerCol, color2: outer === 'flannel' ? r.pick(['#1a1a1c', '#2a2c30', '#e8e2d6']) : col('neutral'),
      pattern: outer === 'flannel' ? 'plaid' : 'solid', open: 0.5 + r() * 0.5,
    };
  }
  if (theme === 'rain' && !o.inner && !robot) {
    o.top = { type: pick({ raincoat: 3, cape: 2.5, trenchcoat: 2, hoodie: 1.5, jacket: 1 }), color: r.pick(['#2b3a2f', '#1f3b5a', '#3a3a3a', '#5a2a22', '#c9a23a', '#2a2c30']), pattern: 'solid' };
  }
  // Flowing neck scarves on a rich share of city walkers (simulated live via VBD + Planar-DAT!)
  const scarfChance = { winter: 0.72, rain: 0.50, casual: 0.36, formal: 0.32, work: 0.25, school: 0.22, summer: 0.05, sport: 0.05 }[theme] ?? 0.30;
  if (!robot && r.chance(scarfChance)) {
    o.scarf = {
      color: r.pick(['#a63e2e', '#c98b3e', '#2a5a68', '#385840', '#7a3048', '#d8cbb4', '#263854', '#b8622e']),
      color2: r.pick(['#e8dfd0', '#1e242c', '#d4a85a', '#9eb8b4']),
      pattern: pick({ stripes: 3, plaid: 2, solid: 2, heather: 1 }),
      fabric: r.pick(['wool', 'knit', 'cotton', 'silk']),
      side: r.chance(0.5) ? -1 : 1,
      back: r.chance(0.75),
    };
  }
  // Hoods up in the rain or the cold, caps and beanies on a good share of everyone else.
  if (!robot && TOPS[o.top.type]?.hood && !o.inner && r.chance(theme === 'rain' ? 0.65 : theme === 'winter' ? 0.3 : 0.12)) {
    o.top.hoodUp = true;
    delete o.hat;
  } else if (!robot && !o.hat && r.chance(theme === 'formal' ? 0.03 : 0.3)) {
    o.hat = { type: pick({ cap: 2, beanie: 2 }), color: r.pick(['#1f2326', '#3b3f45', '#5a4a3a', '#2c3a4f', '#7a1f2b', '#556045', '#c9b79c']), pattern: 'solid' };
  }
  if (!robot && !child && o.bottom && (o.bottom.type === 'trousers' || o.bottom.type === 'jeans') && (theme === 'work' || (o.inner && r.chance(0.3)))) {
    o.bottom = { type: 'cargo', color: r.pick(['#4a4f3a', '#6b5a3a', '#3a3a3a', '#2a313b', '#5a4a3a']) };
  }
  if (senior && o.top.type === 'tank') o.top.type = 'tee';
  if (senior && r.chance(0.4) && theme !== 'sport') o.top.type = r.pick(['sweater', 'shirt', 'coat']);
  if (child && (o.top.type === 'coat' || o.top.type === 'leather')) o.top.type = 'hoodie';
  if (o.top.type === 'dress' || o.top.type === 'sundress') o.bottom = { type: 'none' };
  if (o.top.type === 'leather' && !o.inner) { o.top.color = r.pick(['#1b1716', '#3a2418', '#4a2a1a']); o.top.pattern = 'solid'; }
  if (o.bottom.type === 'jeans') o.bottom.color = col('denim');
  o.top.seed = seed; o.bottom.seed = seed + 1;
  if (o.inner) o.inner.seed = seed + 2;
  o.underwear = r.pick(['#efeae0', '#d9d4ca', '#2a2a2a', '#c9b8a8']);
  const print = o.inner || o.top;
  if (o.hat?.type === 'cap' && r.chance(.62)) {
    Object.assign(o.hat, { text: r.pick(['HC','NORTH','06']), logo: r.pick(['orbit','ridge']), trim: '#ede2ca' });
  }
  if (['jacket','workcoat','raincoat'].includes(o.top.type) && r.chance(.35)) {
    Object.assign(o.top, { text: theme === 'work' ? 'WORKS' : 'ALPINE', logo: 'ridge', trim: '#edddbd' });
  }
  if (['tee','longsleeve','hoodie','sweater'].includes(print.type) && r.chance(theme === 'sport' ? .85 : .43)) {
    print.logo = r.pick(['orbit','ridge']);
    print.text = r.pick(['HALSTEAD','NORTH 06','TRACK CLUB','EAST END','TRANSIT']);
    const ink = new THREE.Color(print.color);
    print.trim = ink.r + ink.g + ink.b > 1.15 ? '#182335' : '#f5e9d8';
  }
  return o;
}
