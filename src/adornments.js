// Parametric 3D jewellery, wristwatches, and anatomical body/facial piercings for `human-body` actors.
//
// Fits every piece directly to the individual's sculpted 32,520-vertex rest skin and active wardrobe:
//   - Jewellery : comfort-fit finger rings (band, solitaire, signet, eternity) conformal to any
//                 phalanx cross-section; draped chains, pendant necklaces (medallion, gem, cross,
//                 bar, pearl), chokers & pearl strands clearing skin, clavicles, breasts & collars;
//                 oval-wrist bangles, link chains, open C-cuffs, beaded & tennis bracelets; anklets;
//                 stud, hoop, huggie, pearl & drop earrings.
//   - Watches   : mechanical dress/classic, sport chronograph (with twin pushers & 3-register dial),
//                 rotating-bezel dive watch, and squircle OLED smartwatch; fitted to the oval distal
//                 forearm (`elbow_twist_3`) with chirality-invariant 12/3-o'clock orientation on left
//                 or right wrist (dorsal or volar), leather/silicone/NATO/oyster-link straps, domed
//                 sapphire crystal, 12 applied 3D indices, and live-updatable 3D hour/minute/second hands.
//   - Piercings : 15 anatomical sites — earlobe, upper_lobe, helix, tragus, industrial, nostril,
//                 septum, bridge, eyebrow, lip (snakebites), labret, philtrum (medusa), monroe,
//                 navel (topological umbilicus 3965 / hood 3961), and nipple — tracking pose
//                 correctives and FACS facial expressions in sub-millimetre rigid lockstep.

import * as THREE from 'three';
import { BONE } from './vendor/bases.js';
import { skinned } from './vendor/meshUtils.js';
import { clamp, rng, smoothstep } from './vendor/geometry.js';
import { computeInnerCavityMask } from './damage.js';
import { measureHands } from './handLook.js';

const TAU = Math.PI * 2;
const DEG = Math.PI / 180;

const mix = (a, b, t) => a + (b - a) * t;
const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const add3 = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub3 = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const scale3 = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const addScaled3 = (a, b, s) => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s];
const cross3 = (a, b) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const norm3 = (a) => {
  const l = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
};
const dist3 = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

function orthoBasis(normal, hint = [0, 1, 0]) {
  const n = norm3(normal);
  let t = sub3(hint, scale3(n, dot3(hint, n)));
  if (Math.hypot(t[0], t[1], t[2]) < 1e-5) {
    const alt = Math.abs(n[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
    t = sub3(alt, scale3(n, dot3(alt, n)));
  }
  const axX = norm3(t);
  const axY = norm3(cross3(n, axX)); // axX x axY = n
  return { axX, axY, axOut: n };
}

// ---------------------------------------------------------------------------
// Physical Alloys, Gemstones, Dial Palettes & Catalogs
// ---------------------------------------------------------------------------

export const ADORNMENT_METALS = Object.freeze({
  gold: { label: '18k Yellow Gold', color: [0.96, 0.74, 0.30], roughness: 0.16, metalness: 1.0 },
  rose_gold: { label: '18k Rose Gold', color: [0.94, 0.62, 0.50], roughness: 0.17, metalness: 1.0 },
  silver: { label: 'Sterling Silver', color: [0.93, 0.94, 0.96], roughness: 0.15, metalness: 1.0 },
  platinum: { label: 'Platinum', color: [0.87, 0.89, 0.91], roughness: 0.14, metalness: 1.0 },
  white_gold: { label: '18k White Gold', color: [0.89, 0.90, 0.92], roughness: 0.15, metalness: 1.0 },
  surgical_steel: { label: '316L Surgical Steel', color: [0.80, 0.83, 0.86], roughness: 0.18, metalness: 1.0 },
  titanium: { label: 'Implant Titanium', color: [0.68, 0.71, 0.75], roughness: 0.23, metalness: 1.0 },
  black_titanium: { label: 'PVD Black Titanium', color: [0.11, 0.12, 0.14], roughness: 0.22, metalness: 0.95 },
  gunmetal: { label: 'Brushed Gunmetal', color: [0.22, 0.24, 0.27], roughness: 0.25, metalness: 0.96 },
  brass: { label: 'Antiqued Brass', color: [0.80, 0.58, 0.25], roughness: 0.26, metalness: 1.0 },
  bronze: { label: 'Warm Bronze', color: [0.72, 0.46, 0.26], roughness: 0.28, metalness: 1.0 },
  copper: { label: 'Polished Copper', color: [0.90, 0.48, 0.34], roughness: 0.20, metalness: 1.0 },
});

export const ADORNMENT_GEMS = Object.freeze({
  diamond: { label: 'Diamond', color: [0.95, 0.97, 1.0], ior: 2.42, roughness: 0.04 },
  emerald: { label: 'Emerald', color: [0.05, 0.58, 0.25], ior: 1.58, roughness: 0.06 },
  ruby: { label: 'Ruby', color: [0.74, 0.04, 0.15], ior: 1.77, roughness: 0.06 },
  sapphire: { label: 'Sapphire', color: [0.06, 0.20, 0.70], ior: 1.77, roughness: 0.06 },
  amethyst: { label: 'Amethyst', color: [0.44, 0.15, 0.68], ior: 1.54, roughness: 0.07 },
  pearl: { label: 'Cultured Pearl', color: [0.94, 0.90, 0.82], ior: 1.53, roughness: 0.18, isPearl: true },
  onyx: { label: 'Black Onyx', color: [0.03, 0.03, 0.038], ior: 1.50, roughness: 0.08 },
  turquoise: { label: 'Turquoise', color: [0.14, 0.68, 0.64], ior: 1.61, roughness: 0.22 },
  opal: { label: 'White Opal', color: [0.84, 0.92, 0.96], ior: 1.45, roughness: 0.12 },
});

const DIAL_PALETTES = Object.freeze({
  navy: [0.045, 0.095, 0.21],
  black: [0.035, 0.038, 0.044],
  silver: [0.78, 0.80, 0.83],
  white: [0.90, 0.90, 0.88],
  champagne: [0.82, 0.73, 0.54],
  green: [0.045, 0.17, 0.11],
  burgundy: [0.22, 0.045, 0.075],
  anthracite: [0.12, 0.13, 0.15],
});

export const JEWELLERY_TYPES = Object.freeze(['ring', 'necklace', 'bracelet', 'anklet', 'earrings']);
export const WATCH_STYLES = Object.freeze(['classic', 'chronograph', 'dive', 'smart']);
export const PIERCING_SITES = Object.freeze([
  'earlobe', 'upper_lobe', 'helix', 'tragus', 'industrial',
  'nostril', 'septum', 'bridge', 'eyebrow',
  'lip', 'labret', 'philtrum', 'monroe',
  'navel', 'nipple',
]);

export const ADORNMENT_PRESETS = Object.freeze({
  everyday: {
    label: 'Everyday classic',
    watch: { style: 'classic', side: 'left', strap: 'leather', metal: 'surgical_steel', dialColor: 'navy', strapColor: '#352218' },
    jewellery: [
      { type: 'ring', side: 'left', finger: 'ring', style: 'band', metal: 'gold' },
      { type: 'necklace', style: 'pendant', pendant: 'medallion', metal: 'gold', drop: 'short' },
    ],
    piercings: [
      { site: 'earlobe', side: 'both', style: 'stud', metal: 'gold', gem: 'diamond' },
    ],
  },
  formal: {
    label: 'Evening & formal',
    watch: { style: 'classic', side: 'left', strap: 'metal', metal: 'gold', dialColor: 'champagne' },
    jewellery: [
      { type: 'ring', side: 'left', finger: 'ring', style: 'solitaire', metal: 'platinum', gem: 'diamond' },
      { type: 'ring', side: 'right', finger: 'index', style: 'signet', metal: 'gold' },
      { type: 'necklace', style: 'pearls', gem: 'pearl', metal: 'gold' },
      { type: 'bracelet', side: 'right', style: 'tennis', metal: 'platinum', gem: 'diamond' },
    ],
    piercings: [
      { site: 'earlobe', side: 'both', style: 'drop', metal: 'gold', gem: 'pearl' },
    ],
  },
  street: {
    label: 'Modern street',
    watch: { style: 'chronograph', side: 'left', strap: 'metal', metal: 'surgical_steel', dialColor: 'black' },
    jewellery: [
      { type: 'necklace', style: 'chain', metal: 'silver', drop: 'medium' },
      { type: 'bracelet', side: 'right', style: 'cuff', metal: 'silver' },
      { type: 'ring', side: 'right', finger: 'middle', style: 'signet', metal: 'silver' },
    ],
    piercings: [
      { site: 'earlobe', side: 'both', style: 'hoop', metal: 'silver', radius: 0.0085 },
      { site: 'helix', side: 'right', style: 'hoop', metal: 'silver' },
      { site: 'nostril', side: 'left', style: 'hoop', metal: 'silver' },
    ],
  },
  sport: {
    label: 'Smart & athletic',
    watch: { style: 'smart', side: 'left', strap: 'silicone', metal: 'black_titanium', strapColor: '#1e242b' },
    jewellery: [
      { type: 'ring', side: 'right', finger: 'index', style: 'band', metal: 'black_titanium' },
    ],
    piercings: [
      { site: 'earlobe', side: 'both', style: 'huggie', metal: 'titanium' },
    ],
  },
  punk: {
    label: 'Pierced & alternative',
    watch: { style: 'dive', side: 'left', strap: 'rubber', metal: 'black_titanium', dialColor: 'black', strapColor: '#17181b' },
    jewellery: [
      { type: 'necklace', style: 'choker', metal: 'surgical_steel', bandColor: '#151518' },
      { type: 'ring', side: 'left', finger: 'index', style: 'band', metal: 'surgical_steel' },
      { type: 'ring', side: 'right', finger: 'middle', style: 'signet', metal: 'gunmetal' },
      { type: 'bracelet', side: 'right', style: 'chain', metal: 'surgical_steel' },
    ],
    piercings: [
      { site: 'earlobe', side: 'both', style: 'plug', metal: 'black_titanium' },
      { site: 'upper_lobe', side: 'both', style: 'hoop', metal: 'surgical_steel' },
      { site: 'industrial', side: 'left', metal: 'surgical_steel' },
      { site: 'helix', side: 'right', style: 'hoop', metal: 'surgical_steel' },
      { site: 'tragus', side: 'right', style: 'stud', metal: 'surgical_steel' },
      { site: 'eyebrow', side: 'left', style: 'barbell', metal: 'surgical_steel' },
      { site: 'bridge', style: 'barbell', metal: 'surgical_steel' },
      { site: 'nostril', side: 'right', style: 'hoop', metal: 'surgical_steel' },
      { site: 'septum', style: 'horseshoe', metal: 'surgical_steel' },
      { site: 'lip', side: 'both', style: 'ring', metal: 'surgical_steel' },
      { site: 'navel', style: 'banana', metal: 'surgical_steel', gem: 'onyx' },
    ],
  },
  summer: {
    label: 'Summer resort',
    watch: { style: 'classic', side: 'left', strap: 'nato', metal: 'rose_gold', dialColor: 'white', strapColor: '#253c59' },
    jewellery: [
      { type: 'necklace', style: 'pendant', pendant: 'gem', metal: 'rose_gold', gem: 'turquoise', drop: 'medium' },
      { type: 'bracelet', side: 'right', style: 'beads', metal: 'rose_gold', gem: 'turquoise' },
      { type: 'anklet', side: 'right', style: 'chain', metal: 'rose_gold' },
      { type: 'ring', side: 'left', finger: 'middle', style: 'solitaire', metal: 'rose_gold', gem: 'opal' },
    ],
    piercings: [
      { site: 'earlobe', side: 'both', style: 'hoop', metal: 'rose_gold', radius: 0.013 },
      { site: 'nostril', side: 'left', style: 'stud', metal: 'rose_gold', gem: 'diamond' },
      { site: 'navel', style: 'banana', metal: 'rose_gold', gem: 'turquoise' },
    ],
  },
  showcase_all: {
    label: 'Full adornment & piercing showcase',
    watch: { style: 'chronograph', side: 'left', strap: 'metal', metal: 'surgical_steel', dialColor: 'navy', time: '10:10:35' },
    jewellery: [
      { type: 'ring', side: 'left', finger: 'ring', style: 'solitaire', metal: 'platinum', gem: 'diamond' },
      { type: 'ring', side: 'right', finger: 'index', style: 'signet', metal: 'gold' },
      { type: 'necklace', style: 'pendant', pendant: 'medallion', metal: 'gold', drop: 'medium' },
      { type: 'bracelet', side: 'right', style: 'bangle', metal: 'gold' },
      { type: 'anklet', side: 'right', style: 'chain', metal: 'gold' },
    ],
    piercings: [
      { site: 'earlobe', side: 'both', style: 'hoop', metal: 'gold', radius: 0.011 },
      { site: 'upper_lobe', side: 'left', style: 'stud', metal: 'gold', gem: 'diamond' },
      { site: 'helix', side: 'right', style: 'hoop', metal: 'gold' },
      { site: 'tragus', side: 'left', style: 'stud', metal: 'gold', gem: 'diamond' },
      { site: 'industrial', side: 'left', metal: 'surgical_steel' },
      { site: 'eyebrow', side: 'right', style: 'barbell', metal: 'surgical_steel' },
      { site: 'bridge', style: 'barbell', metal: 'surgical_steel' },
      { site: 'nostril', side: 'left', style: 'stud', metal: 'gold', gem: 'diamond' },
      { site: 'septum', style: 'horseshoe', metal: 'gold' },
      { site: 'philtrum', style: 'stud', metal: 'gold', gem: 'diamond' },
      { site: 'monroe', side: 'left', style: 'stud', metal: 'gold', gem: 'diamond' },
      { site: 'lip', side: 'right', style: 'ring', metal: 'gold' },
      { site: 'labret', style: 'stud', metal: 'gold' },
      { site: 'navel', style: 'banana', metal: 'gold', gem: 'sapphire' },
      { site: 'nipple', side: 'both', style: 'barbell', metal: 'surgical_steel' },
    ],
  },
});

function resolveMetal(key) {
  const k = String(key ?? 'gold').trim().toLowerCase().replace(/[\s-]+/g, '_');
  return ADORNMENT_METALS[k] ?? ADORNMENT_METALS.gold;
}

function resolveGem(key) {
  const k = String(key ?? 'diamond').trim().toLowerCase().replace(/[\s-]+/g, '_');
  return ADORNMENT_GEMS[k] ?? ADORNMENT_GEMS.diamond;
}

function parseLinearColor(c, fallback = [0.22, 0.14, 0.10]) {
  if (Array.isArray(c) && c.length >= 3) return [c[0], c[1], c[2]];
  if (typeof c === 'string') {
    const key = c.trim().toLowerCase();
    if (DIAL_PALETTES[key]) return [...DIAL_PALETTES[key]];
    const col = new THREE.Color(c);
    return [col.r, col.g, col.b];
  }
  return [...fallback];
}

export function parseWatchTime(time = '10:10:35') {
  if (time instanceof Date) {
    return { hours: time.getHours(), minutes: time.getMinutes(), seconds: time.getSeconds() + time.getMilliseconds() / 1000 };
  }
  if (typeof time === 'number' && Number.isFinite(time)) {
    const t = ((time % 86400) + 86400) % 86400;
    return { hours: Math.floor(t / 3600), minutes: Math.floor((t % 3600) / 60), seconds: t % 60 };
  }
  if (typeof time === 'string') {
    const parts = time.trim().split(':').map(Number);
    if (parts.every(Number.isFinite)) {
      return { hours: parts[0] ?? 10, minutes: parts[1] ?? 10, seconds: parts[2] ?? 0 };
    }
  }
  if (time && typeof time === 'object') {
    return {
      hours: Number(time.hours ?? 10) || 0,
      minutes: Number(time.minutes ?? 10) || 0,
      seconds: Number(time.seconds ?? 0) || 0,
    };
  }
  return { hours: 10, minutes: 10, seconds: 35 };
}

/**
 * Deterministic procedural adornment generator calibrated to sex, age, and wardrobe theme.
 */
export function generateAdornments(seed = 1, { kind = 'woman', sex = 'female', age = 32, theme = 'casual' } = {}) {
  const r = rng((seed * 6151 + 97) >>> 0);
  const fem = sex === 'female';
  const metal = r.pick(fem ? ['gold', 'rose_gold', 'silver', 'platinum'] : ['surgical_steel', 'silver', 'gold', 'gunmetal', 'titanium']);
  const gem = r.pick(fem ? ['diamond', 'pearl', 'emerald', 'sapphire', 'ruby', 'opal'] : ['onyx', 'diamond', 'sapphire']);
  const jewellery = [];
  const piercings = [];
  let watch = null;

  const watchChance = theme === 'formal' ? 0.85 : theme === 'work' ? 0.72 : theme === 'sport' ? 0.80 : 0.65;
  if (r.chance(watchChance)) {
    const style = theme === 'sport'
      ? 'smart'
      : theme === 'formal'
        ? 'classic'
        : r.pick(['classic', 'chronograph', 'dive', 'smart']);
    watch = {
      style,
      side: r.chance(0.88) ? 'left' : 'right',
      metal: style === 'smart' ? r.pick(['black_titanium', 'titanium', 'silver']) : metal,
      strap: style === 'smart' ? 'silicone' : theme === 'formal' ? r.pick(['leather', 'metal']) : r.pick(['metal', 'leather', 'nato']),
      dialColor: r.pick(['navy', 'black', 'silver', 'white', 'green', 'champagne']),
      strapColor: r.pick(['#2d1e16', '#181a1e', '#5e3a22', '#233448']),
    };
  }

  if (age >= 24 && r.chance(0.52)) {
    jewellery.push({
      type: 'ring',
      side: 'left',
      finger: 'ring',
      style: fem && r.chance(0.55) ? 'solitaire' : 'band',
      metal,
      gem: 'diamond',
    });
  }
  if (r.chance(fem ? 0.45 : 0.25)) {
    jewellery.push({
      type: 'ring',
      side: 'right',
      finger: r.pick(['index', 'middle', 'ring']),
      style: fem ? r.pick(['band', 'solitaire', 'eternity']) : r.pick(['signet', 'band']),
      metal,
      gem,
    });
  }

  if (theme !== 'sport' && r.chance(fem ? 0.68 : 0.34)) {
    jewellery.push({
      type: 'necklace',
      style: theme === 'formal' && fem && r.chance(0.45)
        ? 'pearls'
        : fem ? r.pick(['pendant', 'chain', 'choker']) : 'chain',
      pendant: r.pick(['medallion', 'gem', 'cross', 'bar', 'pearl']),
      metal,
      gem,
      drop: r.pick(['short', 'medium']),
    });
  }

  if (theme !== 'work' && r.chance(fem ? 0.52 : 0.24)) {
    jewellery.push({
      type: 'bracelet',
      side: watch?.side === 'right' ? 'left' : 'right',
      style: fem ? r.pick(['bangle', 'chain', 'tennis', 'beads']) : r.pick(['chain', 'cuff', 'beads']),
      metal,
      gem,
    });
  }

  if (theme === 'summer' && fem && r.chance(0.45)) {
    jewellery.push({ type: 'anklet', side: 'right', style: r.pick(['chain', 'beads']), metal, gem });
  }

  if (r.chance(fem ? 0.82 : 0.26)) {
    piercings.push({
      site: 'earlobe',
      side: fem || r.chance(0.65) ? 'both' : 'left',
      style: theme === 'formal' && fem ? r.pick(['drop', 'stud']) : r.pick(['stud', 'hoop', 'huggie']),
      metal,
      gem,
    });
  }

  if (age < 48 && theme !== 'formal' && r.chance(fem ? 0.28 : 0.16)) {
    const extra = r.pick(['nostril', 'helix', 'septum', 'eyebrow']);
    piercings.push({
      site: extra,
      side: r.pick(['left', 'right']),
      style: extra === 'septum' ? 'horseshoe' : extra === 'eyebrow' ? 'barbell' : r.pick(['stud', 'hoop']),
      metal: r.pick([metal, 'surgical_steel']),
      gem: 'diamond',
    });
  }

  if (theme === 'summer' && fem && age < 44 && r.chance(0.35)) {
    piercings.push({ site: 'navel', style: 'banana', metal, gem });
  }

  void kind;
  return { watch, jewellery, piercings };
}

// ---------------------------------------------------------------------------
// Geometry Layer Builder & Exact Outward-Wound 3D Primitives
// ---------------------------------------------------------------------------

function createLayerBuilder(name) {
  const pos = [];
  const nrm = [];
  const col = [];
  const uv = [];
  const si = [];
  const sw = [];
  const idx = [];
  const pieces = [];
  let count = 0;

  return {
    name,
    pieces,
    get count() { return count; },
    get triCount() { return idx.length / 3; },
    vert(p, n, c, uTex, vTex, weights) {
      pos.push(p[0], p[1], p[2]);
      const nl = Math.hypot(n[0], n[1], n[2]) || 1;
      nrm.push(n[0] / nl, n[1] / nl, n[2] / nl);
      col.push(c[0], c[1], c[2]);
      uv.push(uTex, vTex);
      let wSum = 0;
      for (let k = 0; k < 4; k++) wSum += weights[k]?.[1] ?? 0;
      const inv = wSum > 1e-8 ? 1 / wSum : 1;
      for (let k = 0; k < 4; k++) {
        si.push(weights[k]?.[0] ?? 0);
        sw.push(k === 0 && wSum <= 1e-8 ? 1 : (weights[k]?.[1] ?? 0) * inv);
      }
      return count++;
    },
    tri(a, b, c) {
      if (a === b || b === c || a === c) return;
      idx.push(a, b, c);
    },
    quad(a, b, c, d) {
      // Outward winding where (b - a) x (c - a) points outward:
      // a -- b
      // |  / |
      // c -- d
      idx.push(a, b, c, b, d, c);
    },
    recordPiece(meta) {
      if (meta.vEnd > meta.vStart) pieces.push(meta);
    },
    buildGeometry() {
      if (!count || !idx.length) return null;
      const g = new THREE.BufferGeometry();
      const posArr = new Float32Array(pos);
      const nrmArr = new Float32Array(nrm);
      g.setAttribute('position', new THREE.BufferAttribute(posArr, 3));
      g.setAttribute('normal', new THREE.BufferAttribute(nrmArr, 3));
      g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
      g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
      g.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(si, 4));
      g.setAttribute('skinWeight', new THREE.Float32BufferAttribute(sw, 4));
      g.setIndex(idx.length > 65535 ? new THREE.Uint32BufferAttribute(idx, 1) : new THREE.Uint16BufferAttribute(idx, 1));
      g.userData.basePos = posArr.slice();
      g.userData.baseNrm = nrmArr.slice();
      g.userData.pieces = pieces;
      return g;
    },
  };
}

/** Closed UV sphere with exact analytical outward normals and zero degenerate pole triangles. */
function addSphere(b, center, radius, uSeg, vSeg, color, weights, aoDir = null) {
  const rings = [];
  for (let iv = 0; iv <= vSeg; iv++) {
    const theta = (Math.PI * iv) / vSeg;
    const sinT = Math.sin(theta), cosT = Math.cos(theta);
    const row = [];
    for (let iu = 0; iu <= uSeg; iu++) {
      const phi = (TAU * iu) / uSeg;
      const dir = [sinT * Math.cos(phi), cosT, sinT * Math.sin(phi)];
      const p = addScaled3(center, dir, radius);
      let c = color;
      if (aoDir) {
        const shade = 0.72 + 0.28 * clamp(0.5 + 0.5 * dot3(dir, aoDir), 0, 1);
        c = [color[0] * shade, color[1] * shade, color[2] * shade];
      }
      row.push(b.vert(p, dir, c, iu / uSeg, iv / vSeg, weights));
    }
    rings.push(row);
  }
  for (let iv = 0; iv < vSeg; iv++) {
    for (let iu = 0; iu < uSeg; iu++) {
      const a0 = rings[iv][iu], b0 = rings[iv][iu + 1];
      const c0 = rings[iv + 1][iu], d0 = rings[iv + 1][iu + 1];
      if (iv > 0) b.tri(a0, b0, c0);
      if (iv < vSeg - 1) b.tri(b0, d0, c0);
    }
  }
}

/**
 * Watertight parallel-transported 3D tube along an open or closed polyline `pts`.
 * Supports circular or elliptical `(rN, rB)` cross-sections, per-point frames, and per-point weights.
 */
function addTube(b, pts, {
  rN = 0.001,
  rB = rN,
  radialSegs = 12,
  closed = false,
  color = [0.9, 0.8, 0.5],
  weights = [[0, 1]],
  normalsHint = null,
  profileFn = null, // optional (phi, uAlong, i) => [dN, dB, nN, nB, shade]
  cap = true,
} = {}) {
  const M = pts.length;
  if (M < 2) return;
  const weightAt = typeof weights === 'function' ? weights : () => weights;

  // Compute tangents T_i
  const T = new Array(M);
  for (let i = 0; i < M; i++) {
    let prev, next;
    if (closed) {
      prev = pts[(i - 1 + M) % M];
      next = pts[(i + 1) % M];
    } else {
      prev = pts[Math.max(0, i - 1)];
      next = pts[Math.min(M - 1, i + 1)];
    }
    T[i] = norm3(sub3(next, prev));
  }

  // Parallel-transport frame (N_i, B_i) with B_i = normalize(T_i x N_i)
  const N = new Array(M);
  const B = new Array(M);
  if (normalsHint && normalsHint.length === M) {
    for (let i = 0; i < M; i++) {
      const h = normalsHint[i];
      const proj = sub3(h, scale3(T[i], dot3(h, T[i])));
      N[i] = Math.hypot(...proj) > 1e-5 ? norm3(proj) : orthoBasis(T[i]).axX;
      B[i] = norm3(cross3(T[i], N[i]));
    }
  } else {
    N[0] = orthoBasis(T[0]).axX;
    B[0] = norm3(cross3(T[0], N[0]));
    for (let i = 1; i < M; i++) {
      const axis = cross3(T[i - 1], T[i]);
      const sinA = Math.hypot(axis[0], axis[1], axis[2]);
      const cosA = clamp(dot3(T[i - 1], T[i]), -1, 1);
      if (sinA < 1e-6) {
        N[i] = [...N[i - 1]];
      } else {
        const k = scale3(axis, 1 / sinA);
        const v = N[i - 1];
        const kCrossV = cross3(k, v);
        const kDotV = dot3(k, v);
        N[i] = norm3([
          v[0] * cosA + kCrossV[0] * sinA + k[0] * kDotV * (1 - cosA),
          v[1] * cosA + kCrossV[1] * sinA + k[1] * kDotV * (1 - cosA),
          v[2] * cosA + kCrossV[2] * sinA + k[2] * kDotV * (1 - cosA),
        ]);
      }
      // Re-orthogonalize against T[i]
      N[i] = norm3(sub3(N[i], scale3(T[i], dot3(N[i], T[i]))));
      B[i] = norm3(cross3(T[i], N[i]));
    }
    // Distribute any holonomy seam twist around closed loops
    if (closed) {
      const axis = cross3(T[M - 1], T[0]);
      const sinA = Math.hypot(axis[0], axis[1], axis[2]);
      const cosA = clamp(dot3(T[M - 1], T[0]), -1, 1);
      let nEnd = N[M - 1];
      if (sinA >= 1e-6) {
        const k = scale3(axis, 1 / sinA);
        const kCrossV = cross3(k, nEnd);
        const kDotV = dot3(k, nEnd);
        nEnd = norm3([
          nEnd[0] * cosA + kCrossV[0] * sinA + k[0] * kDotV * (1 - cosA),
          nEnd[1] * cosA + kCrossV[1] * sinA + k[1] * kDotV * (1 - cosA),
          nEnd[2] * cosA + kCrossV[2] * sinA + k[2] * kDotV * (1 - cosA),
        ]);
      }
      const twistErr = Math.atan2(dot3(nEnd, B[0]), dot3(nEnd, N[0]));
      for (let i = 0; i < M; i++) {
        const a = -twistErr * (i / M);
        const ca = Math.cos(a), sa = Math.sin(a);
        const ni = N[i], bi = B[i];
        N[i] = [ni[0] * ca + bi[0] * sa, ni[1] * ca + bi[1] * sa, ni[2] * ca + bi[2] * sa];
        B[i] = [-ni[0] * sa + bi[0] * ca, -ni[1] * sa + bi[1] * ca, -ni[2] * sa + bi[2] * ca];
      }
    }
  }

  const rings = [];
  const totalRings = closed ? M : M;
  for (let i = 0; i < totalRings; i++) {
    const uAlong = closed ? i / M : i / (M - 1);
    const rn = typeof rN === 'function' ? rN(uAlong, i) : rN;
    const rb = typeof rB === 'function' ? rB(uAlong, i) : rB;
    const w = weightAt(pts[i], uAlong, i);
    const row = [];
    for (let j = 0; j <= radialSegs; j++) {
      const phi = (TAU * j) / radialSegs;
      let dN, dB, nLocalN, nLocalB, shade = 1;
      if (profileFn) {
        [dN, dB, nLocalN, nLocalB, shade = 1] = profileFn(phi, uAlong, i, rn, rb);
      } else {
        const cp = Math.cos(phi), sp = Math.sin(phi);
        dN = cp * rn;
        dB = sp * rb;
        nLocalN = cp * rb;
        nLocalB = sp * rn;
        shade = 0.88 + 0.12 * cp;
      }
      const p = [
        pts[i][0] + dN * N[i][0] + dB * B[i][0],
        pts[i][1] + dN * N[i][1] + dB * B[i][1],
        pts[i][2] + dN * N[i][2] + dB * B[i][2],
      ];
      const nVec = norm3([
        nLocalN * N[i][0] + nLocalB * B[i][0],
        nLocalN * N[i][1] + nLocalB * B[i][1],
        nLocalN * N[i][2] + nLocalB * B[i][2],
      ]);
      const c = [color[0] * shade, color[1] * shade, color[2] * shade];
      row.push(b.vert(p, nVec, c, uAlong, j / radialSegs, w));
    }
    rings.push(row);
  }

  const segCount = closed ? M : M - 1;
  for (let i = 0; i < segCount; i++) {
    const iNext = (i + 1) % M;
    for (let j = 0; j < radialSegs; j++) {
      b.quad(rings[i][j], rings[i][j + 1], rings[iNext][j], rings[iNext][j + 1]);
    }
  }

  if (!closed && cap) {
    // Start cap (-T[0] outward) & End cap (+T[M-1] outward)
    const w0 = weightAt(pts[0], 0, 0);
    const nStart = scale3(T[0], -1);
    const cStart = b.vert(pts[0], nStart, color, 0, 0.5, w0);
    const rimStart = [];
    for (let j = 0; j <= radialSegs; j++) {
      const phi = (TAU * j) / radialSegs;
      const rn0 = typeof rN === 'function' ? rN(0, 0) : rN;
      const rb0 = typeof rB === 'function' ? rB(0, 0) : rB;
      const [dN, dB] = profileFn ? profileFn(phi, 0, 0, rn0, rb0) : [Math.cos(phi) * rn0, Math.sin(phi) * rb0];
      const p = [
        pts[0][0] + dN * N[0][0] + dB * B[0][0],
        pts[0][1] + dN * N[0][1] + dB * B[0][1],
        pts[0][2] + dN * N[0][2] + dB * B[0][2],
      ];
      rimStart.push(b.vert(p, nStart, color, 0, j / radialSegs, w0));
    }
    for (let j = 0; j < radialSegs; j++) b.tri(cStart, rimStart[j + 1], rimStart[j]);

    const last = M - 1;
    const wEnd = weightAt(pts[last], 1, last);
    const nEnd = T[last];
    const cEnd = b.vert(pts[last], nEnd, color, 1, 0.5, wEnd);
    const rimEnd = [];
    for (let j = 0; j <= radialSegs; j++) {
      const phi = (TAU * j) / radialSegs;
      const rn1 = typeof rN === 'function' ? rN(1, last) : rN;
      const rb1 = typeof rB === 'function' ? rB(1, last) : rB;
      const [dN, dB] = profileFn ? profileFn(phi, 1, last, rn1, rb1) : [Math.cos(phi) * rn1, Math.sin(phi) * rb1];
      const p = [
        pts[last][0] + dN * N[last][0] + dB * B[last][0],
        pts[last][1] + dN * N[last][1] + dB * B[last][1],
        pts[last][2] + dN * N[last][2] + dB * B[last][2],
      ];
      rimEnd.push(b.vert(p, nEnd, color, 1, j / radialSegs, wEnd));
    }
    for (let j = 0; j < radialSegs; j++) b.tri(cEnd, rimEnd[j], rimEnd[j + 1]);
  }
}

/**
 * Watertight surface of revolution (or superellipse squircle when `squirclePow > 2` and `aspectXY != 1`).
 * `profile` is an array of `[r, z, shade?, uvMode?]` ordered from bottom center `(0, z0)` around the
 * outer wall up to top center `(0, zK)` (or closed loop for hollow tunnels).
 * Right-handed frame `(axX, axY, axOut)` MUST satisfy `axX x axY = axOut`.
 */
function addRevolvedProfile(b, center, axX, axYIn, axOut, profile, {
  radialSegs = 28,
  color = [0.85, 0.86, 0.88],
  weights = [[0, 1]],
  squirclePow = 2,
  scaleX = 1,
  scaleY = 1,
  closedProfile = false,
  uvDial = false,
} = {}) {
  const K = profile.length;
  if (K < 2) return;
  const axY = dot3(cross3(axX, axYIn), axOut) < 0 ? scale3(axYIn, -1) : axYIn;

  const evalRadial = (theta) => {
    const ct = Math.cos(theta), st = Math.sin(theta);
    if (squirclePow === 2 && scaleX === 1 && scaleY === 1) {
      return {
        ux: ct,
        uy: st,
        nx: ct,
        ny: st,
      };
    }
    const exp = 2 / squirclePow;
    const ux = Math.sign(ct) * (Math.abs(ct) ** exp) * scaleX;
    const uy = Math.sign(st) * (Math.abs(st) ** exp) * scaleY;
    // Outward normal of superellipse (x/scaleX)^p + (y/scaleY)^p = 1
    const gx = Math.sign(ct) * (Math.abs(ct) ** Math.max(0.1, 2 - exp)) / (scaleX || 1);
    const gy = Math.sign(st) * (Math.abs(st) ** Math.max(0.1, 2 - exp)) / (scaleY || 1);
    const gl = Math.hypot(gx, gy) || 1;
    return { ux, uy, nx: gx / gl, ny: gy / gl };
  };

  const countK = closedProfile ? K : K - 1;
  for (let k = 0; k < countK; k++) {
    const kNext = (k + 1) % K;
    const [r0, z0, sh0 = 1] = profile[k];
    const [r1, z1, sh1 = 1] = profile[kNext];
    const dr = r1 - r0, dz = z1 - z0;
    if (Math.hypot(dr, dz) < 1e-8) continue;

    // Each profile segment gets crisp hard/smooth normals matching its exact slope (dz, -dr)
    const row0 = [], row1 = [];
    for (let j = 0; j <= radialSegs; j++) {
      const theta = (TAU * j) / radialSegs;
      const { ux, uy, nx, ny } = evalRadial(theta);

      // Outward normal direction = dz * radialNormal - dr * axOut
      const radDir = [nx * axX[0] + ny * axY[0], nx * axX[1] + ny * axY[1], nx * axX[2] + ny * axY[2]];
      const nVec = norm3([
        dz * radDir[0] - dr * axOut[0],
        dz * radDir[1] - dr * axOut[1],
        dz * radDir[2] - dr * axOut[2],
      ]);

      const mkVert = (r, z, sh, vCoord) => {
        const px = r * ux, py = r * uy;
        const p = [
          center[0] + px * axX[0] + py * axY[0] + z * axOut[0],
          center[1] + px * axX[1] + py * axY[1] + z * axOut[1],
          center[2] + px * axX[2] + py * axY[2] + z * axOut[2],
        ];
        const uTex = uvDial ? clamp(0.5 + 0.5 * (px / Math.max(1e-5, Math.max(r0, r1) * scaleX)), 0, 1) : j / radialSegs;
        const vTex = uvDial ? clamp(0.5 + 0.5 * (py / Math.max(1e-5, Math.max(r0, r1) * scaleY)), 0, 1) : vCoord;
        return b.vert(p, nVec, [color[0] * sh, color[1] * sh, color[2] * sh], uTex, vTex, weights);
      };

      row0.push(mkVert(r0, z0, sh0, k / countK));
      row1.push(mkVert(r1, z1, sh1, (k + 1) / countK));
    }

    for (let j = 0; j < radialSegs; j++) {
      if (r0 <= 1e-7) {
        b.tri(row0[j], row1[j + 1], row1[j]); // wait: check normal when r0=0 -> dr > 0, dz = 0 -> n = -axOut!
      } else if (r1 <= 1e-7) {
        b.tri(row0[j], row0[j + 1], row1[j]);
      } else {
        b.quad(row0[j], row0[j + 1], row1[j], row1[j + 1]);
      }
    }
  }
}

/**
 * Watertight 3D cuboid / tapered baton with crisp per-face outward normals.
 * Right-handed frame `(axX, axY, axZ)` MUST satisfy `axX x axY = axZ`.
 */
function addBox(b, center, axX, axY, axZ, hx, hy, hz, color, weights, taperTop = 1.0) {
  const pt = (sx, sy, sz) => {
    const t = sz > 0 ? taperTop : 1.0;
    return [
      center[0] + (sx * hx * t) * axX[0] + (sy * hy) * axY[0] + (sz * hz) * axZ[0],
      center[1] + (sx * hx * t) * axX[1] + (sy * hy) * axY[1] + (sz * hz) * axZ[1],
      center[2] + (sx * hx * t) * axX[2] + (sy * hy) * axY[2] + (sz * hz) * axZ[2],
    ];
  };
  const face = (p0, p1, p2, p3, shade = 1) => {
    // Outward normal = (p1 - p0) x (p2 - p0) -> quad(v0, v1, v2, v3)
    const n = norm3(cross3(sub3(p1, p0), sub3(p2, p0)));
    const c = [color[0] * shade, color[1] * shade, color[2] * shade];
    const v0 = b.vert(p0, n, c, 0, 0, weights);
    const v1 = b.vert(p1, n, c, 1, 0, weights);
    const v2 = b.vert(p2, n, c, 0, 1, weights);
    const v3 = b.vert(p3, n, c, 1, 1, weights);
    b.quad(v0, v1, v2, v3);
  };
  // +Z top
  face(pt(-1, -1, 1), pt(1, -1, 1), pt(-1, 1, 1), pt(1, 1, 1), 1.0);
  // -Z bottom
  face(pt(-1, 1, -1), pt(1, 1, -1), pt(-1, -1, -1), pt(1, -1, -1), 0.75);
  // +X right
  face(pt(1, -1, -1), pt(1, 1, -1), pt(1, -1, 1), pt(1, 1, 1), 0.92);
  // -X left
  face(pt(-1, 1, -1), pt(-1, -1, -1), pt(-1, 1, 1), pt(-1, -1, 1), 0.90);
  // +Y front/top-12
  face(pt(1, 1, -1), pt(-1, 1, -1), pt(1, 1, 1), pt(-1, 1, 1), 0.95);
  // -Y back/6
  face(pt(-1, -1, -1), pt(1, -1, -1), pt(-1, -1, 1), pt(1, -1, 1), 0.85);
}

/**
 * Multi-faceted brilliant-cut (or pear/teardrop) 3D gemstone with flat per-facet optical normals.
 */
function addFacetedGem(b, center, normal, hint, radius, color, weights, {
  facets = 10,
  crownH = radius * 0.46,
  pavilionH = radius * 0.58,
  pearStretch = 0, // >0 elongates +axY tip into a teardrop pear cut
} = {}) {
  const { axX, axY, axOut } = orthoBasis(normal, hint);
  const tableR = radius * 0.58;

  const ringPt = (r, z, j) => {
    const th = (TAU * j) / facets;
    const ct = Math.cos(th), st = Math.sin(th);
    const stretch = st > 0 ? 1 + pearStretch * (st ** 1.4) : 1;
    const narrow = st > 0 ? 1 - 0.25 * pearStretch * (st ** 1.6) : 1;
    const px = r * ct * narrow;
    const py = r * st * stretch;
    return [
      center[0] + px * axX[0] + py * axY[0] + z * axOut[0],
      center[1] + px * axX[1] + py * axY[1] + z * axOut[1],
      center[2] + px * axX[2] + py * axY[2] + z * axOut[2],
    ];
  };

  const addFlatTri = (p0, p1, p2, shade = 1) => {
    const n = norm3(cross3(sub3(p1, p0), sub3(p2, p0)));
    const c = [
      Math.min(1, color[0] * shade),
      Math.min(1, color[1] * shade),
      Math.min(1, color[2] * shade),
    ];
    const v0 = b.vert(p0, n, c, 0, 0, weights);
    const v1 = b.vert(p1, n, c, 1, 0, weights);
    const v2 = b.vert(p2, n, c, 0.5, 1, weights);
    b.tri(v0, v1, v2);
  };

  const topCenter = addScaled3(center, axOut, crownH);
  const culet = addScaled3(center, axOut, -pavilionH);
  const tablePts = [];
  const girdleHi = [];
  const girdleLo = [];
  for (let j = 0; j < facets; j++) {
    tablePts.push(ringPt(tableR, crownH, j));
    girdleHi.push(ringPt(radius, radius * 0.05, j));
    girdleLo.push(ringPt(radius, -radius * 0.05, j));
  }

  for (let j = 0; j < facets; j++) {
    const j1 = (j + 1) % facets;
    const sparkle = 0.94 + 0.12 * ((j % 2) ? 1 : -0.4);
    // Flat octagonal/decagonal table
    addFlatTri(topCenter, tablePts[j], tablePts[j1], 1.04);
    // Crown bezel & star facets
    addFlatTri(tablePts[j], girdleHi[j], girdleHi[j1], sparkle);
    addFlatTri(tablePts[j], girdleHi[j1], tablePts[j1], 2.0 - sparkle);
    // Girdle rim
    addFlatTri(girdleHi[j], girdleLo[j], girdleLo[j1], 0.88);
    addFlatTri(girdleHi[j], girdleLo[j1], girdleHi[j1], 0.90);
    // Pavilion facets down to culet
    addFlatTri(girdleLo[j], culet, girdleLo[j1], 0.78);
  }
}

/**
 * 3D alternating interlocking oval curb/cable chain links along `pts`.
 */
function addChainLinks(b, pts, {
  linkLen = 0.0048,
  linkHalfW = 0.0016,
  wireR = 0.00052,
  color = [0.95, 0.74, 0.31],
  weightAt,
  closed = false,
} = {}) {
  if (pts.length < 2) return;
  // Arc-length table along polyline
  const cum = [0];
  for (let i = 1; i < pts.length; i++) cum.push(cum[i - 1] + dist3(pts[i], pts[i - 1]));
  if (closed) cum.push(cum[cum.length - 1] + dist3(pts[0], pts[pts.length - 1]));
  const totalLen = cum[cum.length - 1];
  if (totalLen < linkLen * 0.8) return;

  const sampleAt = (s) => {
    const sClamped = closed ? ((s % totalLen) + totalLen) % totalLen : clamp(s, 0, totalLen);
    let idx = 0;
    while (idx < cum.length - 2 && cum[idx + 1] < sClamped) idx++;
    const segLen = Math.max(1e-7, cum[idx + 1] - cum[idx]);
    const t = clamp((sClamped - cum[idx]) / segLen, 0, 1);
    const pA = pts[idx % pts.length];
    const pB = pts[(idx + 1) % pts.length];
    const pos = [mix(pA[0], pB[0], t), mix(pA[1], pB[1], t), mix(pA[2], pB[2], t)];
    const tan = norm3(sub3(pB, pA));
    return { pos, tan, u: sClamped / totalLen };
  };

  const stride = Math.max(linkLen * 0.64, 0.0022);
  const nLinks = Math.max(3, Math.round(totalLen / stride));
  const actualStride = totalLen / nLinks;
  const linkLoopSegs = 10;
  const wireSegs = 6;

  for (let k = 0; k < nLinks; k++) {
    const sMid = (k + 0.5) * actualStride;
    const { pos: cPos, tan, u } = sampleAt(sMid);
    const { axX, axY } = orthoBasis(tan);
    const roll = (k % 2) * (Math.PI * 0.48); // ~86 deg alternating link interlock
    const cr = Math.cos(roll), sr = Math.sin(roll);
    const latAxis = [axX[0] * cr + axY[0] * sr, axX[1] * cr + axY[1] * sr, axX[2] * cr + axY[2] * sr];
    const halfA = actualStride * 0.64;
    const w = weightAt(cPos, u);

    const loopPts = [];
    for (let j = 0; j < linkLoopSegs; j++) {
      const a = (TAU * j) / linkLoopSegs;
      const ca = Math.cos(a), sa = Math.sin(a);
      loopPts.push([
        cPos[0] + tan[0] * (ca * halfA) + latAxis[0] * (sa * linkHalfW),
        cPos[1] + tan[1] * (ca * halfA) + latAxis[1] * (sa * linkHalfW),
        cPos[2] + tan[2] * (ca * halfA) + latAxis[2] * (sa * linkHalfW),
      ]);
    }
    addTube(b, loopPts, {
      rN: wireR,
      rB: wireR * 0.88,
      radialSegs: wireSegs,
      closed: true,
      color,
      weights: w,
    });
  }
}

// ---------------------------------------------------------------------------
//Procedural 256x256 Watch Dial DataTexture (Pure JS: Node + WebGL + WebGPU)
// ---------------------------------------------------------------------------

export function createWatchDialTexture({
  style = 'classic',
  dialColor = 'navy',
  metalColor = [0.88, 0.89, 0.91],
} = {}) {
  const W = 256, H = 256;
  const data = new Uint8Array(W * H * 4);
  const baseLin = parseLinearColor(dialColor, DIAL_PALETTES.navy);
  const toSrgbByte = (lin) => {
    const c = clamp(lin, 0, 1);
    const s = c <= 0.0031308 ? c * 12.92 : 1.055 * (c ** (1 / 2.4)) - 0.055;
    return Math.round(clamp(s, 0, 1) * 255);
  };
  const isLightDial = (baseLin[0] + baseLin[1] + baseLin[2]) > 1.45;
  const tickCol = isLightDial ? [0.08, 0.09, 0.11] : [0.90, 0.91, 0.93];

  for (let y = 0; y < H; y++) {
    const ny = (y + 0.5) / H * 2 - 1; // +1 at 12 o'clock (top UV), -1 at 6 o'clock
    for (let x = 0; x < W; x++) {
      const nx = (x + 0.5) / W * 2 - 1; // +1 at 3 o'clock
      const r = Math.hypot(nx, ny);
      const o = (y * W + x) * 4;

      if (style === 'smart') {
        // Deep glossy OLED black watchface with anti-aliased tricolor activity rings & tick bezel
        let rl = 0.010, gl = 0.012, bl = 0.016;
        const bezelTick = smoothstep(0.84, 0.86, r) * (1 - smoothstep(0.93, 0.95, r));
        if (bezelTick > 0) {
          const ang = Math.atan2(nx, ny);
          const tick60 = Math.abs(Math.sin(ang * 30));
          const mark = (1 - smoothstep(0.0, 0.16, tick60)) * bezelTick;
          rl = mix(rl, 0.32, mark); gl = mix(gl, 0.38, mark); bl = mix(bl, 0.46, mark);
        }
        // Activity rings centered slightly above center (ny - 0.06)
        const ar = Math.hypot(nx, ny - 0.05);
        const aAng = (Math.atan2(nx, ny - 0.05) + TAU) % TAU;
        const rings = [
          [0.62, 0.052, 4.9, [0.95, 0.12, 0.32]],
          [0.48, 0.052, 4.1, [0.22, 0.92, 0.34]],
          [0.34, 0.052, 5.4, [0.10, 0.76, 0.98]],
        ];
        for (const [rad, hw, sweep, rc] of rings) {
          const band = 1 - smoothstep(hw * 0.65, hw, Math.abs(ar - rad));
          if (band > 0.01) {
            const lit = aAng <= sweep ? 1.0 : 0.16;
            rl = mix(rl, rc[0] * lit, band);
            gl = mix(gl, rc[1] * lit, band);
            bl = mix(bl, rc[2] * lit, band);
          }
        }
        // Digital readout bar glyphs below center
        if (Math.abs(ny + 0.56) < 0.055 && Math.abs(nx) < 0.36) {
          const seg = Math.abs(Math.sin(nx * 24)) > 0.32 ? 0.85 : 0.0;
          rl = mix(rl, 0.85, seg); gl = mix(gl, 0.90, seg); bl = mix(bl, 0.96, seg);
        }
        data[o] = toSrgbByte(rl);
        data[o + 1] = toSrgbByte(gl);
        data[o + 2] = toSrgbByte(bl);
        data[o + 3] = 255;
        continue;
      }

      // Analog sunburst metallic dial
      const ang = Math.atan2(ny, nx);
      const sunburst = 0.86 + 0.22 * (Math.cos(ang * 2 - 0.8) ** 2)
        + 0.035 * Math.sin(ang * 90 + r * 8);
      const vig = 1.0 - 0.18 * smoothstep(0.55, 0.98, r);
      let rl = baseLin[0] * sunburst * vig;
      let gl = baseLin[1] * sunburst * vig;
      let bl = baseLin[2] * sunburst * vig;

      // Chronograph 3-register recessed guilloche sub-dials at 3, 6, and 9 o'clock
      if (style === 'chronograph') {
        for (const [sx, sy, subHandAng] of [[-0.44, 0, 0.9], [0.44, 0, 2.2], [0, -0.44, 4.1]]) {
          const dx = nx - sx, dy = ny - sy;
          const sr = Math.hypot(dx, dy);
          if (sr < 0.245) {
            const rim = smoothstep(0.22, 0.245, sr);
            const groove = 0.82 + 0.10 * Math.sin(sr * 210);
            rl *= mix(groove * 0.78, 1.15, rim * 0.5);
            gl *= mix(groove * 0.78, 1.15, rim * 0.5);
            bl *= mix(groove * 0.78, 1.15, rim * 0.5);
            // Sub-dial ticks
            if (sr > 0.175 && sr < 0.225) {
              const sa = Math.atan2(dx, dy);
              const st = 1 - smoothstep(0.0, 0.18, Math.abs(Math.sin(sa * 6)));
              rl = mix(rl, tickCol[0], st * 0.75);
              gl = mix(gl, tickCol[1], st * 0.75);
              bl = mix(bl, tickCol[2], st * 0.75);
            }
            // Sub-dial mini hand
            const hx = Math.sin(subHandAng), hy = Math.cos(subHandAng);
            const proj = dx * hx + dy * hy;
            const perp = Math.abs(-dx * hy + dy * hx);
            if (proj > -0.03 && proj < 0.175 && perp < 0.016) {
              const hw = 1 - smoothstep(0.006, 0.016, perp);
              rl = mix(rl, metalColor[0], hw);
              gl = mix(gl, metalColor[1], hw);
              bl = mix(bl, metalColor[2], hw);
            }
          }
        }
      }

      // Outer 60-minute railroad / chapter track (r in 0.83..0.93)
      if (r > 0.81 && r < 0.945) {
        const clockA = (Math.atan2(nx, ny) + TAU) % TAU;
        const fMin = (clockA / TAU) * 60;
        const dMin = Math.abs(fMin - Math.round(fMin));
        const isHour5 = (Math.round(fMin) % 5) === 0;
        const innerR = isHour5 ? 0.815 : 0.855;
        const widthMin = isHour5 ? 0.13 : 0.075;
        if (r >= innerR && r <= 0.935 && dMin < widthMin) {
          const wTick = (1 - smoothstep(widthMin * 0.45, widthMin, dMin))
            * smoothstep(innerR, innerR + 0.015, r) * (1 - smoothstep(0.92, 0.938, r));
          rl = mix(rl, tickCol[0], wTick * 0.92);
          gl = mix(gl, tickCol[1], wTick * 0.92);
          bl = mix(bl, tickCol[2], wTick * 0.92);
        }
      }

      // Crisp framed date aperture at 4:30 (chronograph) or 3:00 (classic/dive)
      const datePos = style === 'chronograph' ? [0.44, -0.44] : [0.60, 0.0];
      const ddx = Math.abs(nx - datePos[0]), ddy = Math.abs(ny - datePos[1]);
      if (ddx < 0.095 && ddy < 0.072) {
        if (ddx > 0.076 || ddy > 0.054) {
          rl = metalColor[0] * 0.85; gl = metalColor[1] * 0.85; bl = metalColor[2] * 0.85;
        } else {
          rl = 0.92; gl = 0.91; bl = 0.89;
          // Crisp dark numeral strokes inside date window ("25")
          if (ddy < 0.032 && (Math.abs(nx - (datePos[0] - 0.024)) < 0.014 || Math.abs(nx - (datePos[0] + 0.024)) < 0.014)) {
            rl = 0.08; gl = 0.08; bl = 0.10;
          }
        }
      }

      data[o] = toSrgbByte(rl);
      data[o + 1] = toSrgbByte(gl);
      data[o + 2] = toSrgbByte(bl);
      data[o + 3] = 255;
    }
  }

  const tex = new THREE.DataTexture(data, W, H, THREE.RGBAFormat);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = true;
  tex.anisotropy = 4;
  tex.needsUpdate = true;
  return tex;
}

// ---------------------------------------------------------------------------
// Skin & Garment Anatomical Measurement Helpers
// ---------------------------------------------------------------------------

function smoothPeriodic(arr, passes = 4) {
  const n = arr.length;
  const out = Float32Array.from(arr);
  for (let p = 0; p < passes; p++) {
    const prev = Float32Array.from(out);
    for (let i = 0; i < n; i++) {
      out[i] = 0.25 * prev[(i - 1 + n) % n] + 0.5 * prev[i] + 0.25 * prev[(i + 1) % n];
    }
  }
  return out;
}

function fillAndSmoothBins(bins, fallbackR, passes = 4) {
  const n = bins.length;
  const valid = [];
  for (let i = 0; i < n; i++) if (bins[i] > 0) valid.push(i);
  if (!valid.length) return new Float32Array(n).fill(fallbackR);
  const filled = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    if (bins[i] > 0) { filled[i] = bins[i]; continue; }
    let dPrev = 1, dNext = 1;
    while (dPrev < n && bins[(i - dPrev + n) % n] <= 0) dPrev++;
    while (dNext < n && bins[(i + dNext) % n] <= 0) dNext++;
    const rPrev = bins[(i - dPrev + n) % n];
    const rNext = bins[(i + dNext) % n];
    filled[i] = mix(rPrev, rNext, dPrev / (dPrev + dNext));
  }
  const smoothed = smoothPeriodic(filled, passes);
  // Chord-sagitta envelope guard so straight polygon segments never dip inside convex skin facets
  const chordBoost = 1 / Math.cos(Math.PI / n);
  for (let i = 0; i < n; i++) {
    smoothed[i] = Math.max(smoothed[i], filled[i] * 0.992) * chordBoost;
  }
  return smoothPeriodic(smoothed, 2);
}

function samplePeriodic(arr, theta) {
  const n = arr.length;
  const u = (((theta % TAU) + TAU) % TAU) / TAU * n;
  const i0 = Math.floor(u) % n;
  const i1 = (i0 + 1) % n;
  return mix(arr[i0], arr[i1], u - Math.floor(u));
}

function skinWeightsOfVertex(rig, v) {
  const out = [];
  for (let k = 0; k < 4; k++) {
    const w = rig.skinWeight[v * 4 + k];
    if (w > 1e-5) out.push([rig.skinIndex[v * 4 + k], w]);
  }
  return out.length ? out : [[0, 1]];
}

function nearestSkinVertex(P, paint, innerMask, x, y, z, maxDist = 0.12) {
  let best = 0, bestD2 = maxDist * maxDist;
  const n = P.length / 3;
  for (let v = 0; v < n; v++) {
    if (paint[v * 3 + 2] > 0 || (innerMask && innerMask[v] > 0.5)) continue;
    const dx = P[v * 3] - x, dy = P[v * 3 + 1] - y, dz = P[v * 3 + 2] - z;
    if (Math.abs(dy) > maxDist || Math.abs(dx) > maxDist) continue;
    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < bestD2) { bestD2 = d2; best = v; }
  }
  return best;
}

function rayTriHit(ox, oy, oz, dx, dy, dz, ax, ay, az, bx, by, bz, cx, cy, cz, maxT = 0.15) {
  const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
  const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
  const px = dy * e2z - dz * e2y, py = dz * e2x - dx * e2z, pz = dx * e2y - dy * e1x * 0 - dy * e2x;
  const pzFix = dx * e2y - dy * e2x;
  void pz;
  const det = e1x * px + e1y * py + e1z * pzFix;
  if (Math.abs(det) < 1e-11) return null;
  const inv = 1 / det;
  const tx = ox - ax, ty = oy - ay, tz = oz - az;
  const u = (tx * px + ty * py + tz * pzFix) * inv;
  if (u < -1e-5 || u > 1 + 1e-5) return null;
  const qx = ty * e1z - tz * e1y, qy = tz * e1x - tx * e1z, qz = tx * e1y - ty * e1x;
  const v = (dx * qx + dy * qy + dz * qz) * inv;
  if (v < -1e-5 || u + v > 1 + 1e-5) return null;
  const t = (e2x * qx + e2y * qy + e2z * qz) * inv;
  if (t < -0.008 || t > maxT) return null;
  return { t, u: clamp(u, 0, 1), v: clamp(v, 0, 1) };
}

function raycastSkinOutward(people, P, N, innerMask, origin, dir, maxT = 0.10) {
  const { faces, paint } = people;
  const d = norm3(dir);
  let best = null;
  const pad = maxT + 0.035;
  for (let t = 0; t < faces.length; t += 3) {
    const ia = faces[t], ib = faces[t + 1], ic = faces[t + 2];
    if (paint[ia * 3 + 2] > 0 || paint[ib * 3 + 2] > 0 || paint[ic * 3 + 2] > 0) continue;
    if (innerMask && (innerMask[ia] > 0.5 || innerMask[ib] > 0.5 || innerMask[ic] > 0.5)) continue;
    const ax = P[ia * 3], ay = P[ia * 3 + 1], az = P[ia * 3 + 2];
    if (Math.abs(ax - origin[0]) > pad || Math.abs(ay - origin[1]) > pad || Math.abs(az - origin[2]) > pad) continue;
    const hit = rayTriHit(
      origin[0], origin[1], origin[2], d[0], d[1], d[2],
      ax, ay, az,
      P[ib * 3], P[ib * 3 + 1], P[ib * 3 + 2],
      P[ic * 3], P[ic * 3 + 1], P[ic * 3 + 2],
      maxT,
    );
    if (!hit) continue;
    const w0 = 1 - hit.u - hit.v;
    const nx = w0 * N[ia * 3] + hit.u * N[ib * 3] + hit.v * N[ic * 3];
    const ny = w0 * N[ia * 3 + 1] + hit.u * N[ib * 3 + 1] + hit.v * N[ic * 3 + 1];
    const nz = w0 * N[ia * 3 + 2] + hit.u * N[ib * 3 + 2] + hit.v * N[ic * 3 + 2];
    if (nx * d[0] + ny * d[1] + nz * d[2] < 0.05) continue;
    if (!best || hit.t > best.t) {
      const anchorV = w0 >= hit.u && w0 >= hit.v ? ia : (hit.u >= hit.v ? ib : ic);
      best = {
        t: hit.t,
        position: addScaled3(origin, d, hit.t),
        normal: norm3([nx, ny, nz]),
        anchorV,
      };
    }
  }
  return best;
}

/** Check whether an opaque torso/leg/hat garment covers rest-space point `pt` along `outNormal`. */
function isCoveredByGarment(character, pt, outNormal, garmentFilter = null) {
  const garments = character.garments ?? [];
  for (const m of garments) {
    if (!m.visible || (garmentFilter && !garmentFilter(m.name))) continue;
    const pos = m.geometry?.getAttribute('position');
    const idx = m.geometry?.index;
    if (!pos) continue;
    const arr = pos.array;
    if (idx) {
      const ix = idx.array;
      for (let t = 0; t < ix.length; t += 3) {
        const a = ix[t] * 3, b = ix[t + 1] * 3, c = ix[t + 2] * 3;
        if (Math.abs(arr[a + 1] - pt[1]) > 0.07 || Math.abs(arr[a] - pt[0]) > 0.07) continue;
        const hit = rayTriHit(
          pt[0] - outNormal[0] * 0.004, pt[1] - outNormal[1] * 0.004, pt[2] - outNormal[2] * 0.004,
          outNormal[0], outNormal[1], outNormal[2],
          arr[a], arr[a + 1], arr[a + 2],
          arr[b], arr[b + 1], arr[b + 2],
          arr[c], arr[c + 1], arr[c + 2],
          0.048,
        );
        if (hit && hit.t > 0.0035) return true;
      }
    }
  }
  return false;
}

/**
 * Measure exact oval wrist cross-section along distal forearm (`elbow -> wrist`) at `distFromWrist`.
 * `theta = 0` is `+wDorsal`, `theta = PI/2` is `+wRadial` (thumb / 12-o'clock side).
 */
function measureWristSection(people, character, side, distFromWrist) {
  const hd = character.handData[side];
  const P = character.rest.positions;
  const { rig } = people;
  const foreAlong = norm3(sub3(hd.wrist, hd.elbow)); // points distally toward hand
  const wDorsal = norm3(sub3(hd.dorsal, scale3(foreAlong, dot3(hd.dorsal, foreAlong))));
  let wRadial = sub3(hd.radial, add3(scale3(foreAlong, dot3(hd.radial, foreAlong)), scale3(wDorsal, dot3(hd.radial, wDorsal))));
  wRadial = norm3(wRadial);

  const sliceOrigin = addScaled3(hd.wrist, foreAlong, -distFromWrist);
  const validBones = new Set([hd.twist3Idx, hd.twist2Idx, hd.handBoneIdx, rig.names.indexOf(side === 'left' ? 'left_elbow' : 'right_elbow')]);

  const pts2D = [];
  const bandHalf = 0.013;
  for (let v = 0; v < rig.vertices; v++) {
    let wArm = 0;
    for (let k = 0; k < 4; k++) if (validBones.has(rig.skinIndex[v * 4 + k])) wArm += rig.skinWeight[v * 4 + k];
    if (wArm < 0.30) continue;
    const dp = sub3([P[v * 3], P[v * 3 + 1], P[v * 3 + 2]], sliceOrigin);
    const al = dot3(dp, foreAlong);
    if (Math.abs(al) > bandHalf) continue;
    pts2D.push([dot3(dp, wDorsal), dot3(dp, wRadial)]);
  }

  let cDor = 0, cRad = 0;
  if (pts2D.length >= 6) {
    let dMin = 9, dMax = -9, rMin = 9, rMax = -9;
    for (const [d, r] of pts2D) {
      if (d < dMin) dMin = d; if (d > dMax) dMax = d;
      if (r < rMin) rMin = r; if (r > rMax) rMax = r;
    }
    cDor = 0.5 * (dMin + dMax);
    cRad = 0.5 * (rMin + rMax);
  }

  const NB = 36;
  const bins = new Float32Array(NB);
  for (const [d, r] of pts2D) {
    const dd = d - cDor, dr = r - cRad;
    const rad = Math.hypot(dd, dr);
    const th = (Math.atan2(dr, dd) + TAU) % TAU;
    const bi = Math.floor((th / TAU) * NB) % NB;
    if (rad > bins[bi]) bins[bi] = rad;
  }

  const fallbackR = (character.person?.tape?.wrist_girth ?? 0.16) / TAU;
  const profile = fillAndSmoothBins(bins, fallbackR, 4);
  const center = add3(sliceOrigin, add3(scale3(wDorsal, cDor), scale3(wRadial, cRad)));
  const boneIdx = hd.twist3Idx >= 0 ? hd.twist3Idx : hd.handBoneIdx;

  return {
    side,
    center,
    foreAlong,
    wDorsal,
    wRadial,
    profile,
    boneIdx,
    weights: [[boneIdx, 1]],
    rDorsal: samplePeriodic(profile, 0),
    rVolar: samplePeriodic(profile, Math.PI),
    rRadial: samplePeriodic(profile, Math.PI * 0.5),
    rUlnar: samplePeriodic(profile, Math.PI * 1.5),
  };
}

/** Gently push long-sleeve shirt/sweater cuffs back 14 mm behind a worn wristwatch so the dial stays clear. */
function tuckSleeveBehindWatch(character, wristSec, watchHalfSpanAlong) {
  const garments = character.garments ?? [];
  const { center, foreAlong, side } = wristSec;
  const sign = side === 'left' ? 1 : -1;
  const cutoffAl = -watchHalfSpanAlong - 0.003; // proximal edge of watch lugs

  for (const m of garments) {
    if (m.name !== 'top' && m.name !== 'inner') continue;
    const pos = m.geometry?.getAttribute('position');
    if (!pos) continue;
    if (!m.userData.preAdornmentPos) m.userData.preAdornmentPos = pos.array.slice();
    const arr = pos.array;
    let touched = false;
    for (let i = 0; i < pos.count; i++) {
      const x = arr[i * 3], y = arr[i * 3 + 1], z = arr[i * 3 + 2];
      if (x * sign < 0.12) continue;
      const dp = sub3([x, y, z], center);
      const al = dot3(dp, foreAlong);
      if (al < cutoffAl - 0.035 || al > 0.065) continue;
      const radialDist = Math.hypot(...sub3(dp, scale3(foreAlong, al)));
      if (radialDist > 0.075) continue;
      if (al > cutoffAl) {
        const pushBack = al - (cutoffAl - 0.002 * smoothstep(cutoffAl, cutoffAl + 0.028, al));
        arr[i * 3] -= foreAlong[0] * pushBack;
        arr[i * 3 + 1] -= foreAlong[1] * pushBack;
        arr[i * 3 + 2] -= foreAlong[2] * pushBack;
        touched = true;
      }
    }
    if (touched) {
      pos.needsUpdate = true;
      if (m.userData.atRest) m.userData.atRest.set(arr);
    }
  }
}

function restoreGarmentsBeforeAdornments(character) {
  for (const m of character.garments ?? []) {
    if (m.userData?.preAdornmentPos) {
      const pos = m.geometry.getAttribute('position');
      pos.array.set(m.userData.preAdornmentPos);
      pos.needsUpdate = true;
      if (m.userData.atRest) m.userData.atRest.set(m.userData.preAdornmentPos);
      delete m.userData.preAdornmentPos;
    }
  }
}

/** Measure exact 360-degree cross-section of a finger phalanx (`segIdx = 0` proximal, `1` middle). */
function measureFingerSection(people, character, side, fingerName, segIdx = 0, tAlong = 0.48) {
  const hd = character.handData[side];
  const F = hd.fingers[fingerName] ?? hd.fingers.ring;
  const sg = F.segs[clamp(segIdx, 0, 1)];
  const sc = F.segCenters[clamp(segIdx, 0, 1)];
  const P = character.rest.positions;
  const { rig } = people;

  const targetAl = sg.len * clamp(tAlong, 0.22, 0.78);
  const band = Math.max(0.0055, sg.len * 0.22);
  const NB = 24;
  const bins = new Float32Array(NB);

  for (let v = 0; v < rig.vertices; v++) {
    let wSeg = 0;
    for (let k = 0; k < 4; k++) if (rig.skinIndex[v * 4 + k] === sg.bone) wSeg += rig.skinWeight[v * 4 + k];
    if (wSeg < 0.25) continue;
    const dp = sub3([P[v * 3], P[v * 3 + 1], P[v * 3 + 2]], sg.origin);
    const al = dot3(dp, sg.along);
    if (Math.abs(al - targetAl) > band) continue;
    const dVal = dot3(dp, sg.dorsal) - sc.cD;
    const sVal = dot3(dp, sg.side) - sc.cS;
    const rad = Math.hypot(dVal, sVal);
    const th = (Math.atan2(sVal, dVal) + TAU) % TAU; // 0 = +dorsal, PI/2 = +side
    const bi = Math.floor((th / TAU) * NB) % NB;
    if (rad > bins[bi]) bins[bi] = rad;
  }

  const fallbackR = Math.max(0.0068, 0.5 * (sc.halfW + sc.halfH));
  const profile = fillAndSmoothBins(bins, fallbackR, 3);
  const center = add3(
    addScaled3(sg.origin, sg.along, targetAl),
    add3(scale3(sg.dorsal, sc.cD), scale3(sg.side, sc.cS)),
  );

  return {
    center,
    along: sg.along,
    dorsal: sg.dorsal,
    sideAxis: sg.side,
    profile,
    boneIdx: sg.bone,
    weights: [[sg.bone, 1]],
    rDorsal: samplePeriodic(profile, 0),
  };
}

/** Measure supramalleolar ankle cross-section above low-top shoe collar. */
function measureAnkleSection(people, character, side) {
  const P = character.rest.positions;
  const { rig } = people;
  const footJ = character.rest.joints[rig.joints.indexOf(`${side}_foot`)];
  const kneeJ = character.rest.joints[rig.joints.indexOf(`${side}_knee`)];
  const s = character.coords.s;
  const shinAlong = norm3(sub3(kneeJ, footJ)); // upward along shin
  const sliceOrigin = addScaled3(footJ, shinAlong, 0.048 * s);
  const fwd = [0, 0, 1];
  const aFwd = norm3(sub3(fwd, scale3(shinAlong, dot3(fwd, shinAlong))));
  const aLat = norm3(cross3(shinAlong, aFwd));

  const sign = side === 'left' ? 1 : -1;
  const pts2D = [];
  for (let v = 0; v < rig.vertices; v++) {
    if (P[v * 3] * sign < 0) continue;
    const dp = sub3([P[v * 3], P[v * 3 + 1], P[v * 3 + 2]], sliceOrigin);
    if (Math.abs(dot3(dp, shinAlong)) > 0.012) continue;
    if (Math.hypot(dp[0], dp[2]) > 0.085) continue;
    pts2D.push([dot3(dp, aFwd), dot3(dp, aLat), v]);
  }
  let cF = 0, cL = 0, anchorV = 0;
  if (pts2D.length >= 4) {
    let fMin = 9, fMax = -9, lMin = 9, lMax = -9;
    for (const [f, l, v] of pts2D) {
      if (f < fMin) fMin = f; if (f > fMax) fMax = f;
      if (l < lMin) lMin = l; if (l > lMax) lMax = l;
      anchorV = v;
    }
    cF = 0.5 * (fMin + fMax);
    cL = 0.5 * (lMin + lMax);
  }
  const NB = 32;
  const bins = new Float32Array(NB);
  for (const [f, l] of pts2D) {
    const df = f - cF, dl = l - cL;
    const th = (Math.atan2(dl, df) + TAU) % TAU;
    const bi = Math.floor((th / TAU) * NB) % NB;
    bins[bi] = Math.max(bins[bi], Math.hypot(df, dl));
  }
  const profile = fillAndSmoothBins(bins, 0.036 * s, 4);
  const center = add3(sliceOrigin, add3(scale3(aFwd, cF), scale3(aLat, cL)));
  const twistBone = rig.names.indexOf(`${side}_knee_twist_3`);
  const weights = twistBone >= 0 ? [[twistBone, 1]] : skinWeightsOfVertex(rig, anchorV);
  return { center, shinAlong, aFwd, aLat, profile, weights };
}

/**
 * Measure closed 3D necklace / choker / pearl drape loop clearing skin, clavicles, sternum & garments.
 */
function measureNecklacePath(people, character, {
  style = 'chain',
  drop = 'medium',
  clearance = 0.0018,
} = {}) {
  const { coords: c, rest, host } = character;
  const { rig, paint } = people;
  const s = c.s;
  const neckZ = c.neckZ;
  const P = rest.positions;

  // Pre-filter neck, shoulder & upper-chest vertices once (~1,100 verts instead of 32,520 x 48)
  const yMinChest = c.collarY - 0.24 * s;
  const yMaxNeck = host.landmarks.chinY + 0.025 * s;
  const xMaxNeck = 0.22 * s;
  const neckSkinVerts = [];
  const neckSkinCoords = [];
  for (let v = 0; v < rig.vertices; v++) {
    if (paint[v * 3 + 2] > 0) continue;
    const x = P[v * 3], y = P[v * 3 + 1], z = P[v * 3 + 2];
    if (y < yMinChest || y > yMaxNeck || Math.abs(x) > xMaxNeck) continue;
    neckSkinVerts.push(v);
    neckSkinCoords.push(x, y, z);
  }
  const surfaces = [new Float32Array(neckSkinCoords)];
  for (const m of character.garments ?? []) {
    if (!m.visible || (m.name !== 'top' && m.name !== 'inner')) continue;
    const pos = m.geometry?.getAttribute('position');
    if (!pos) continue;
    const arr = pos.array, sub = [];
    for (let q = 0; q < arr.length; q += 3) {
      if (arr[q + 1] >= yMinChest && arr[q + 1] <= yMaxNeck && Math.abs(arr[q]) <= xMaxNeck) {
        sub.push(arr[q], arr[q + 1], arr[q + 2]);
      }
    }
    if (sub.length) surfaces.push(new Float32Array(sub));
  }

  const nearestNeckSkinVertex = (x, y, z) => {
    let bestV = neckSkinVerts[0] ?? 0, bestD2 = Infinity;
    for (let i = 0; i < neckSkinVerts.length; i++) {
      const dx = neckSkinCoords[i * 3] - x;
      const dy = neckSkinCoords[i * 3 + 1] - y;
      const dz = neckSkinCoords[i * 3 + 2] - z;
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < bestD2) { bestD2 = d2; bestV = neckSkinVerts[i]; }
    }
    return bestV;
  };

  const N = 48;
  const pts = [];
  const normals = [];

  if (style === 'choker') {
    const yBase = host.landmarks.chinY - 0.105 * host.landmarks.H;
    const rawR = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      const th = (TAU * i) / N; // 0 = +Z front, PI/2 = +X left, PI = -Z nape
      const yTh = yBase - 0.004 * s * Math.cos(th);
      let bestR = c.neckR * 0.88;
      for (let k = 0; k < neckSkinVerts.length; k++) {
        const y = neckSkinCoords[k * 3 + 1];
        if (Math.abs(y - yTh) > 0.008 * s) continue;
        const dx = neckSkinCoords[k * 3], dz = neckSkinCoords[k * 3 + 2] - neckZ;
        const r = Math.hypot(dx, dz);
        if (r > c.neckR * 1.42) continue;
        let dTh = Math.atan2(dx, dz) - th;
        while (dTh > Math.PI) dTh -= TAU;
        while (dTh < -Math.PI) dTh += TAU;
        if (Math.abs(dTh) < 0.24 && r > bestR) bestR = r;
      }
      rawR[i] = bestR + clearance;
    }
    const smR = smoothPeriodic(rawR, 4);
    for (let i = 0; i < N; i++) {
      const th = (TAU * i) / N;
      const yTh = yBase - 0.004 * s * Math.cos(th);
      const r = smR[i];
      pts.push([Math.sin(th) * r, yTh, neckZ + Math.cos(th) * r]);
      normals.push([Math.sin(th), 0, Math.cos(th)]);
    }
  } else {
    const dropMeters = (typeof drop === 'number'
      ? drop
      : ({ short: 0.046, medium: 0.082, long: 0.122 }[drop] ?? 0.082)) * s;
    const yBack = c.collarY + 0.014 * s;
    const isPendant = style === 'pendant';

    // Plan view oval (x(th), yTarget(th), z(th)) draped from nape -> lateral neck/clavicle -> front sternum
    const rawPts = [];
    for (let i = 0; i < N; i++) {
      // th in [-PI, PI), 0 = front sternum midline
      const th = ((TAU * i) / N + Math.PI) % TAU - Math.PI;
      const ath = Math.abs(th);
      const lateralW = (c.neckR + 0.012 * s) * (1 + 0.08 * Math.sin(ath));
      const x = Math.sin(th) * lateralW * (isPendant && ath < 1.2 ? mix(0.84, 1.0, ath / 1.2) : 1.0);

      if (ath >= Math.PI * 0.48) {
        // Back half around neck base & trapezius crest
        const backU = (ath - Math.PI * 0.48) / (Math.PI * 0.52);
        const yWant = mix(c.collarY + 0.004 * s, yBack, backU);
        let bestR = c.neckR + 0.004 * s;
        for (const S of surfaces) {
          for (let q = 0; q < S.length; q += 3) {
            if (Math.abs(S[q + 1] - yWant) > 0.012 * s) continue;
            const dx = S[q], dz = S[q + 2] - neckZ;
            const r = Math.hypot(dx, dz);
            if (r > 0.125 * s) continue;
            let dTh = Math.atan2(dx, dz) - th;
            while (dTh > Math.PI) dTh -= TAU;
            while (dTh < -Math.PI) dTh += TAU;
            if (Math.abs(dTh) < 0.25 && r > bestR) bestR = r;
          }
        }
        const r = bestR + clearance;
        // Also ensure y clears trapezius shoulder ridge at lateral neck
        let maxY = yWant;
        if (ath < Math.PI * 0.68) {
          const px = Math.sin(th) * r, pz = neckZ + Math.cos(th) * r;
          for (const S of surfaces) {
            for (let q = 0; q < S.length; q += 3) {
              if (Math.abs(S[q] - px) < 0.014 * s && Math.abs(S[q + 2] - pz) < 0.016 * s && S[q + 1] < yBack + 0.03 * s) {
                if (S[q + 1] + clearance > maxY) maxY = S[q + 1] + clearance;
              }
            }
          }
        }
        rawPts.push([Math.sin(th) * r, maxY, neckZ + Math.cos(th) * r]);
      } else {
        // Front chest catenary (smooth U-curve or tensioned V-catenary for pendant)
        const uFront = ath / (Math.PI * 0.48); // 0 at front sternum, 1 at lateral clavicle
        const sagShape = isPendant ? (1 - (uFront ** 1.18)) : Math.cos(uFront * Math.PI * 0.5);
        const y = (c.collarY + 0.004 * s) - dropMeters * sagShape;

        // Query outermost anterior Z of skin & active shirt/sweater at (x, y)
        let bestZ = neckZ + c.neckR * 0.7;
        for (const S of surfaces) {
          for (let q = 0; q < S.length; q += 3) {
            if (S[q + 2] < neckZ - 0.01) continue;
            if (Math.abs(S[q] - x) < 0.016 * s && Math.abs(S[q + 1] - y) < 0.015 * s) {
              if (S[q + 2] > bestZ) bestZ = S[q + 2];
            }
          }
        }
        rawPts.push([x, y, bestZ + clearance]);
      }
    }

    // Smooth 3D loop while strictly preserving anterior/radial skin & garment clearance
    for (let pass = 0; pass < 3; pass++) {
      const prev = rawPts.map((p) => [...p]);
      for (let i = 0; i < N; i++) {
        const p0 = prev[(i - 1 + N) % N], p1 = prev[i], p2 = prev[(i + 1) % N];
        const keepV = isPendant && i === 0 ? 0.80 : 0.52;
        const sideW = 0.5 * (1 - keepV);
        rawPts[i][0] = sideW * p0[0] + keepV * p1[0] + sideW * p2[0];
        rawPts[i][1] = sideW * p0[1] + keepV * p1[1] + sideW * p2[1];
        rawPts[i][2] = Math.max(p1[2] - 0.0004, sideW * p0[2] + keepV * p1[2] + sideW * p2[2]);
      }
    }

    for (let i = 0; i < N; i++) {
      pts.push(rawPts[i]);
      const dx = rawPts[i][0], dz = rawPts[i][2] - neckZ;
      normals.push(norm3([dx, 0.15, dz]));
    }
  }

  const weightAt = (p) => skinWeightsOfVertex(rig, nearestNeckSkinVertex(p[0], p[1], p[2]));
  const apexPt = pts[0];
  const apexAnchorV = nearestNeckSkinVertex(apexPt[0], apexPt[1], apexPt[2]);

  return { pts, normals, weightAt, apexPt, apexNormal: normals[0], apexWeights: skinWeightsOfVertex(rig, apexAnchorV), apexAnchorV };
}

/**
 * Measure exact anatomical ear pinna anchors (`earlobe`, `upper_lobe`, `helix`, `tragus`, `industrial`)
 * directly from the sculpted head vertices around `landmarks.earL` / `landmarks.earR`.
 */
function measureEarAnchors(people, character, side) {
  const sgn = side === 'left' ? 1 : -1;
  const L = character.host.landmarks;
  const earRef = side === 'left' ? L.earL : L.earR;
  const s = (L.H || 0.223) / 0.223;
  const P = character.rest.positions;
  const N = character.rest.normals;
  const { rig, paint } = people;
  const headWeights = [[BONE.Bip01_Head, 1]];

  const earVerts = [];
  let yMin = 9, yMax = -9, lobeTipV = rig.landmarks[side === 'left' ? 'earL' : 'earR'];
  for (let v = 0; v < rig.vertices; v++) {
    if (paint[v * 3 + 2] > 0) continue;
    const x = P[v * 3], y = P[v * 3 + 1], z = P[v * 3 + 2];
    if (x * sgn < Math.abs(earRef[0]) - 0.013 * s) continue;
    if (Math.abs(y - earRef[1]) > 0.044 * s || Math.abs(z - earRef[2]) > 0.030 * s) continue;
    earVerts.push(v);
    if (y < yMin && x * sgn > Math.abs(earRef[0]) - 0.010 * s) { yMin = y; lobeTipV = v; }
    if (y > yMax) yMax = y;
  }
  if (!Number.isFinite(yMin)) yMin = earRef[1] - 0.032 * s;

  const sampleThickness = (yT, zT, rSearch = 0.0065 * s) => {
    let xOuter = -9, xInner = 9, outerV = lobeTipV;
    for (const v of earVerts) {
      const y = P[v * 3 + 1], z = P[v * 3 + 2];
      if (Math.hypot(y - yT, z - zT) > rSearch) continue;
      const ax = P[v * 3] * sgn;
      if (ax > xOuter) { xOuter = ax; outerV = v; }
      if (ax < xInner && N[v * 3] * sgn < 0.15) xInner = ax;
    }
    if (xOuter < 0) xOuter = Math.abs(earRef[0]);
    if (xInner > xOuter - 0.0025 || xInner > 1) xInner = xOuter - 0.0046 * s;
    const thickness = clamp(xOuter - xInner, 0.0032 * s, 0.0075 * s);
    return {
      outer: [sgn * xOuter, yT, zT],
      inner: [sgn * (xOuter - thickness), yT, zT],
      mid: [sgn * (xOuter - 0.5 * thickness), yT, zT],
      normal: norm3([sgn * 0.94, -0.08, 0.32]),
      thickness,
      anchorV: outerV,
    };
  };

  // 1. Primary earlobe piercing (~5.8 mm above lowest lobule rim)
  const lobeTip = [P[lobeTipV * 3], P[lobeTipV * 3 + 1], P[lobeTipV * 3 + 2]];
  const lobePierce = sampleThickness(yMin + 0.0058 * s, lobeTip[2] + 0.0006 * s);

  // 2. Upper lobe piercing (~11.5 mm above lobe tip, 4.2 mm posterior)
  const upperLobe = sampleThickness(yMin + 0.0115 * s, lobeTip[2] - 0.0042 * s);

  // 3. Outer superior-posterior helix rim
  let helixV = lobeTipV, bestHelix = -9;
  for (const v of earVerts) {
    const x = P[v * 3] * sgn, y = P[v * 3 + 1], z = P[v * 3 + 2];
    if (y < earRef[1] + 0.008 * s || y > earRef[1] + 0.028 * s) continue;
    const score = -(z - earRef[2]) * 1.1 + (x - Math.abs(earRef[0])) * 0.65 + (y - earRef[1]) * 0.35;
    if (score > bestHelix) { bestHelix = score; helixV = v; }
  }
  const hxPt = [P[helixV * 3], P[helixV * 3 + 1], P[helixV * 3 + 2]];
  const helixOutDir = norm3([sgn * 0.62, 0.32, -0.72]);

  // 4. Tragus anterior prominence
  let tragusV = lobeTipV, bestTragus = -9;
  for (const v of earVerts) {
    const x = P[v * 3] * sgn, y = P[v * 3 + 1], z = P[v * 3 + 2];
    if (Math.abs(y - earRef[1]) > 0.008 * s || z < earRef[2] + 0.006 * s) continue;
    const score = x + z * 0.85;
    if (score > bestTragus) { bestTragus = score; tragusV = v; }
  }
  const trPt = [P[tragusV * 3], P[tragusV * 3 + 1], P[tragusV * 3 + 2]];

  // 5. Industrial diagonal upper-ear helix pair (anterior-superior helix -> posterior-mid helix)
  let indAntV = helixV, indPostV = helixV, scAnt = -9, scPost = -9;
  for (const v of earVerts) {
    const x = P[v * 3] * sgn, y = P[v * 3 + 1], z = P[v * 3 + 2];
    if (y > earRef[1] + 0.014 * s && z > earRef[2] + 0.002 * s) {
      const sc = (y - earRef[1]) + (z - earRef[2]) * 0.8 + x * 0.4;
      if (sc > scAnt) { scAnt = sc; indAntV = v; }
    }
    if (y > earRef[1] + 0.002 * s && y < earRef[1] + 0.016 * s && z < earRef[2] - 0.004 * s) {
      const sc = -(z - earRef[2]) + x * 0.5;
      if (sc > scPost) { scPost = sc; indPostV = v; }
    }
  }
  const indA = [P[indAntV * 3], P[indAntV * 3 + 1], P[indAntV * 3 + 2]];
  const indB = [P[indPostV * 3], P[indPostV * 3 + 1], P[indPostV * 3 + 2]];

  return {
    side,
    sgn,
    s,
    yLobeMin: yMin,
    weights: headWeights,
    lobe: lobePierce,
    upperLobe,
    helix: {
      rim: hxPt,
      outDir: helixOutDir,
      anchorV: helixV,
    },
    tragus: {
      outer: trPt,
      normal: norm3([sgn * 0.88, 0.0, 0.46]),
      anchorV: tragusV,
    },
    industrial: {
      ant: indA,
      post: indB,
      anchorV: indAntV,
    },
  };
}

/**
 * Measure exact facial & body piercing anchors in rest space.
 */
function measureBodyAndFaceAnchors(people, character, innerMask) {
  const P = character.rest.positions;
  const N = character.rest.normals;
  const L = character.host.landmarks;
  const { rig, paint } = people;
  const s = (L.H || 0.223) / 0.223;
  const headWeights = [[BONE.Bip01_Head, 1]];

  // Mouth bounds from rig.lips
  let lipXMin = 9, lipXMax = -9, lipYMin = 9, lipYMax = -9;
  for (const v of rig.lips) {
    const x = P[v * 3], y = P[v * 3 + 1];
    if (x < lipXMin) lipXMin = x;
    if (x > lipXMax) lipXMax = x;
    if (y < lipYMin) lipYMin = y;
    if (y > lipYMax) lipYMax = y;
  }
  const mouthMidX = Number.isFinite(lipXMin) ? 0.5 * (lipXMin + lipXMax) : 0;
  const mouthHalfW = Number.isFinite(lipXMin) ? Math.max(0.018 * s, 0.5 * (lipXMax - lipXMin)) : 0.024 * s;
  const mouthY = L.mouthY;

  const castFace = (ox, oy, oz, dx, dy, dz) => {
    const hit = raycastSkinOutward(people, P, N, innerMask, [ox, oy, oz], [dx, dy, dz], 0.075);
    if (hit) return hit;
    const v = nearestSkinVertex(P, paint, innerMask, ox + dx * 0.02, oy + dy * 0.02, oz + dz * 0.02, 0.05);
    return {
      position: [P[v * 3], P[v * 3 + 1], P[v * 3 + 2]],
      normal: norm3([N[v * 3], N[v * 3 + 1], N[v * 3 + 2]]),
      anchorV: v,
    };
  };

  // Columella / septum underside (topological vertex 26053 neighborhood)
  const colV = 26053 < rig.vertices ? 26053 : nearestSkinVertex(P, paint, innerMask, L.nose[0], L.nose[1] - 0.014 * s, L.nose[2] - 0.014 * s, 0.02);
  const septumPt = [P[colV * 3], P[colV * 3 + 1] - 0.0006 * s, P[colV * 3 + 2] + 0.0005 * s];

  // Nostril wings (left & right)
  const nostril = {};
  for (const side of ['left', 'right']) {
    const sgn = side === 'left' ? 1 : -1;
    const hit = castFace(
      L.nose[0] + sgn * 0.004 * s,
      L.nose[1] - 0.0045 * s,
      L.nose[2] - 0.0145 * s,
      sgn * 0.84,
      -0.06,
      0.54,
    );
    // Find lowest alar rim right below nostril hit for conformal nostril hoop loop
    let rimY = hit.position[1] - 0.0052 * s;
    for (let v = 0; v < rig.vertices; v++) {
      if (paint[v * 3 + 2] > 0 || innerMask[v] > 0.5) continue;
      if (Math.abs(P[v * 3] - hit.position[0]) < 0.0045 * s && Math.abs(P[v * 3 + 2] - hit.position[2]) < 0.006 * s) {
        if (P[v * 3 + 1] < hit.position[1] && P[v * 3 + 1] > L.mouthY + 0.008 * s && N[v * 3 + 1] < -0.25) {
          rimY = Math.min(rimY, P[v * 3 + 1]);
        }
      }
    }
    nostril[side] = { ...hit, rimY, sgn };
  }

  // Nasal bridge (horizontal barbell across nasal root between the eyes)
  const bridgeY = mix(L.nose[1], L.eyeY, 0.62);
  const bridgeHitC = castFace(L.nose[0], bridgeY, L.nose[2] - 0.030 * s, 0, 0.1, 1);
  const bridgeZ = bridgeHitC.position[2] - 0.0026 * s;
  const bridgeL = castFace(L.nose[0], bridgeY, bridgeZ, 0.92, 0, 0.38);
  const bridgeR = castFace(L.nose[0], bridgeY, bridgeZ, -0.92, 0, 0.38);

  // Eyebrows (lateral arch peak u ~ 0.74 above each eye aperture)
  const eyebrow = {};
  for (const side of ['left', 'right']) {
    const sgn = side === 'left' ? 1 : -1;
    const ap = character.eyeApertures?.find((a) => a.side === sgn);
    const archX = ap ? ap.center[0] + sgn * 0.0082 * s : sgn * 0.039 * s;
    const archY = (ap ? ap.center[1] : L.eyeY) + 0.0175 * s;
    const archZ = (ap ? ap.frontZ : L.nose[2] - 0.02) - 0.012 * s;
    const tiltX = sgn * 0.0016 * s;
    const topHit = castFace(archX + tiltX, archY + 0.0046 * s, archZ, sgn * 0.24, 0.12, 0.96);
    const botHit = castFace(archX - tiltX, archY - 0.0046 * s, archZ, sgn * 0.24, -0.18, 0.95);
    eyebrow[side] = { topHit, botHit, sgn, anchorV: topHit.anchorV };
  }

  // Lip, Labret, Philtrum (Medusa) & Monroe
  const lowerBorderY = Math.min(mouthY - 0.0074 * s, lipYMin + 0.0012 * s);
  const upperBorderY = Math.max(mouthY + 0.0068 * s, lipYMax - 0.0012 * s);
  const mouthBackZ = L.nose[2] - 0.035 * s;

  const labretHit = castFace(mouthMidX, lowerBorderY - 0.0024 * s, mouthBackZ, 0, -0.12, 0.99);
  const labretCrest = castFace(mouthMidX, 0.5 * (mouthY + lowerBorderY), mouthBackZ, 0, 0.05, 1.0);
  const philtrumHit = castFace(mouthMidX, upperBorderY + 0.0036 * s, mouthBackZ, 0, 0.08, 1.0);

  const lip = {}, monroe = {};
  for (const side of ['left', 'right']) {
    const sgn = side === 'left' ? 1 : -1;
    const lx = mouthMidX + sgn * mouthHalfW * 0.58;
    const lipBorderY = mouthY - 0.0064 * s;
    const lowHit = castFace(lx, lipBorderY - 0.0022 * s, mouthBackZ, sgn * 0.24, -0.12, 0.96);
    const crestHit = castFace(lx, mouthY - 0.0024 * s, mouthBackZ, sgn * 0.22, 0.08, 0.97);
    const seamHit = castFace(lx, mouthY + 0.0002 * s, mouthBackZ, sgn * 0.20, 0.15, 0.97);
    lip[side] = { lowHit, crestHit, seamHit, sgn, anchorV: lowHit.anchorV };

    const mx = mouthMidX + sgn * mouthHalfW * 0.68;
    monroe[side] = castFace(mx, mouthY + 0.0092 * s, mouthBackZ, sgn * 0.28, 0.06, 0.96);
  }

  // Topological Navel (umbilicus center 3964 / hollow 3965 & superior hood rim 3961; outie-safe anterior Z)
  const navHollowV = 3965 < rig.vertices ? 3965 : nearestSkinVertex(P, paint, null, 0, character.rest.joints[1][1], 0.15, 0.12);
  const navCenterV = 3964 < rig.vertices ? 3964 : navHollowV;
  const navHoodV = 3961 < rig.vertices ? 3961 : navHollowV;
  const navFrontZ = Math.max(P[navHollowV * 3 + 2], P[navCenterV * 3 + 2]);
  const navel = {
    hollowPt: [P[navHollowV * 3], P[navHollowV * 3 + 1], navFrontZ],
    hollowN: norm3([N[navHollowV * 3], N[navHollowV * 3 + 1], Math.max(0.45, N[navHollowV * 3 + 2])]),
    hoodPt: [P[navHoodV * 3], P[navHoodV * 3 + 1], Math.max(P[navHoodV * 3 + 2], navFrontZ - 0.0015)],
    hoodN: norm3([N[navHoodV * 3], Math.max(-0.25, N[navHoodV * 3 + 1]), Math.max(0.5, N[navHoodV * 3 + 2])]),
    anchorV: navHollowV,
    weights: skinWeightsOfVertex(rig, navHollowV),
  };

  // Nipple / anterior pectoral apex (left & right)
  const sp2Y = character.rest.joints[rig.joints.indexOf('spine_2')][1];
  const neckY = character.rest.joints[rig.joints.indexOf('neck')][1];
  const nipple = {};
  for (const side of ['left', 'right']) {
    const sgn = side === 'left' ? 1 : -1;
    let bestV = -1, bestScore = -9;
    for (let v = 0; v < rig.vertices; v++) {
      if (paint[v * 3 + 2] > 0) continue;
      const x = P[v * 3] * sgn, y = P[v * 3 + 1], z = P[v * 3 + 2];
      if (x < 0.048 * s || x > 0.180 * s || y < sp2Y - 0.045 * s || y > neckY - 0.065 * s || z < 0.05) continue;
      const score = z + 0.16 * x - 0.06 * Math.abs(y - (sp2Y + 0.095 * s));
      if (score > bestScore) { bestScore = score; bestV = v; }
    }
    if (bestV < 0) bestV = navHollowV;
    nipple[side] = {
      position: [P[bestV * 3], P[bestV * 3 + 1], P[bestV * 3 + 2]],
      normal: norm3([N[bestV * 3], N[bestV * 3 + 1], N[bestV * 3 + 2]]),
      anchorV: bestV,
      weights: skinWeightsOfVertex(rig, bestV),
      sgn,
    };
  }

  return {
    s,
    headWeights,
    septum: { position: septumPt, anchorV: colV },
    nostril,
    bridge: { left: bridgeL, right: bridgeR, anchorV: bridgeHitC.anchorV },
    eyebrow,
    labret: { hit: labretHit, crest: labretCrest, mouthY, mouthMidX, anchorV: labretHit.anchorV },
    philtrum: philtrumHit,
    lip,
    monroe,
    navel,
    nipple,
  };
}

// ---------------------------------------------------------------------------
// Parametric Item Builders (Jewellery, Watch, Piercings)
// ---------------------------------------------------------------------------

function buildFingerRing(layers, people, character, spec) {
  const outfitGloves = character.outfit?.gloves?.type;
  if (outfitGloves && outfitGloves !== 'none' && !(outfitGloves === 'fingerless' && (spec.segment ?? 0) >= 1)) {
    if (!spec.forceVisible) return;
  }
  const side = spec.side === 'right' ? 'right' : 'left';
  const finger = ['thumb', 'index', 'middle', 'ring', 'pinky'].includes(spec.finger) ? spec.finger : 'ring';
  const segIdx = spec.segment === 'midi' || spec.segment === 'middle' || spec.segment === 1 ? 1 : 0;
  const style = spec.style ?? 'band';
  const metal = resolveMetal(spec.metal);
  const gem = resolveGem(spec.gem);

  const sec = measureFingerSection(people, character, side, finger, segIdx, spec.t ?? 0.48);
  const { center, along, dorsal, sideAxis, profile, weights } = sec;

  const bandHalfW = style === 'signet' ? 0.0019 : style === 'solitaire' ? 0.00115 : 0.00165;
  const baseThick = style === 'solitaire' ? 0.00115 : 0.00135;
  const seatClearance = 0.00018;

  const vStartM = layers.metal.count;
  const vStartG = layers.gem.count;

  const NS = 32;
  const loopPts = [];
  const loopNormals = [];
  const thickScale = [];
  const widthScale = [];

  for (let i = 0; i < NS; i++) {
    const th = (TAU * i) / NS; // 0 = +dorsal
    const rSkin = samplePeriodic(profile, th);
    const dorsalBump = style === 'signet' ? Math.exp(-0.5 * ((Math.sin(th * 0.5)) / 0.28) ** 2) : 0;
    const thk = baseThick * (1 + 1.15 * dorsalBump);
    const wid = bandHalfW * (1 + 1.25 * dorsalBump);
    const rMid = rSkin + seatClearance + 0.5 * thk;
    const dir = add3(scale3(dorsal, Math.cos(th)), scale3(sideAxis, Math.sin(th)));
    loopPts.push(addScaled3(center, dir, rMid));
    loopNormals.push(dir);
    thickScale.push(0.5 * thk);
    widthScale.push(wid);
  }

  // Comfort-fit D-section profile: flat inner skin contact, domed outer surface
  addTube(layers.metal, loopPts, {
    rN: (_, i) => thickScale[i],
    rB: (_, i) => widthScale[i],
    radialSegs: 12,
    closed: true,
    color: metal.color,
    weights,
    normalsHint: loopNormals,
    profileFn: (phi, _u, _i, rn, rb) => {
      const cp = Math.cos(phi), sp = Math.sin(phi);
      const rOut = cp > 0 ? rn * 1.12 : rn * 0.88;
      return [cp * rOut, sp * rb, cp * rb, sp * rOut, 0.86 + 0.16 * Math.max(0, cp)];
    },
  });

  if (style === 'signet') {
    // Beveled flat oval signet bezel plateau on dorsal crest (theta = 0; along x sideAxis = dorsal)
    const signetBase = addScaled3(center, dorsal, sec.rDorsal + seatClearance + baseThick * 1.05);
    addRevolvedProfile(
      layers.metal,
      signetBase,
      along,
      sideAxis,
      dorsal,
      [[0, -0.0004, 0.85], [0.0046, -0.0004, 0.88], [0.0048, 0.0009, 0.96], [0.0040, 0.00145, 1.02], [0, 0.00145, 1.04]],
      { radialSegs: 24, color: metal.color, weights, squirclePow: 2.6, scaleX: 0.92, scaleY: 1.05 },
    );
  } else if (style === 'solitaire') {
    const crownBase = addScaled3(center, dorsal, sec.rDorsal + seatClearance + baseThick * 0.85);
    const gemR = clamp(sec.rDorsal * 0.34, 0.0023, 0.0034);
    // Gallery collet ring & 4 tapered claws gripping girdle
    addRevolvedProfile(
      layers.metal,
      crownBase,
      along,
      sideAxis,
      dorsal,
      [[0, 0, 0.85], [gemR * 0.62, 0, 0.88], [gemR * 0.88, gemR * 0.55, 0.96], [gemR * 0.70, gemR * 0.62, 0.92], [0, gemR * 0.25, 0.80]],
      { radialSegs: 16, color: metal.color, weights },
    );
    for (let c = 0; c < 4; c++) {
      const a = (c + 0.5) * (Math.PI * 0.5);
      const radDir = add3(scale3(sideAxis, Math.cos(a)), scale3(along, Math.sin(a)));
      const p0 = add3(crownBase, scale3(radDir, gemR * 0.62));
      const p1 = add3(addScaled3(crownBase, dorsal, gemR * 0.72), scale3(radDir, gemR * 1.03));
      const p2 = add3(addScaled3(crownBase, dorsal, gemR * 0.96), scale3(radDir, gemR * 0.88));
      addTube(layers.metal, [p0, p1, p2], { rN: 0.00034, radialSegs: 6, color: metal.color, weights });
      addSphere(layers.metal, p2, 0.00038, 8, 6, metal.color, weights);
    }
    const gemCenter = addScaled3(crownBase, dorsal, gemR * 0.78);
    if (gem.isPearl) addSphere(layers.gem, gemCenter, gemR * 0.95, 16, 12, gem.color, weights, dorsal);
    else addFacetedGem(layers.gem, gemCenter, dorsal, along, gemR, gem.color, weights, { facets: 12 });
  } else if (style === 'eternity' || style === 'pave') {
    const nStones = 9;
    for (let k = 0; k < nStones; k++) {
      const th = ((k / (nStones - 1)) - 0.5) * (Math.PI * 0.88);
      const dir = add3(scale3(dorsal, Math.cos(th)), scale3(sideAxis, Math.sin(th)));
      const rSkin = samplePeriodic(profile, th);
      const stoneBase = addScaled3(center, dir, rSkin + seatClearance + baseThick * 1.18);
      addFacetedGem(layers.gem, stoneBase, dir, along, 0.0011, gem.color, weights, { facets: 8 });
    }
  }

  const pieceBase = { id: spec.id, category: 'jewellery', type: 'ring', side, finger, style };
  layers.metal.recordPiece({ ...pieceBase, vStart: vStartM, vEnd: layers.metal.count });
  layers.gem.recordPiece({ ...pieceBase, vStart: vStartG, vEnd: layers.gem.count });
}

function buildNecklace(layers, people, character, spec) {
  const style = spec.style ?? 'pendant';
  const metal = resolveMetal(spec.metal);
  const gem = resolveGem(spec.gem ?? (style === 'pearls' ? 'pearl' : 'diamond'));
  const clearance = style === 'pearls' ? 0.0040 : style === 'choker' ? 0.0015 : 0.0019;
  const path = measureNecklacePath(people, character, { style, drop: spec.drop ?? 'medium', clearance });
  const s = character.coords.s;

  const vStartM = layers.metal.count;
  const vStartG = layers.gem.count;
  const vStartS = layers.strap.count;

  if (style === 'choker') {
    const useVelvet = Boolean(spec.bandColor);
    const bandBuilder = useVelvet ? layers.strap : layers.metal;
    const bandCol = useVelvet ? parseLinearColor(spec.bandColor, [0.07, 0.07, 0.09]) : metal.color;
    addTube(bandBuilder, path.pts, {
      rN: 0.0010 * s,
      rB: 0.0048 * s,
      radialSegs: 12,
      closed: true,
      color: bandCol,
      weights: (p) => path.weightAt(p),
      normalsHint: path.normals,
    });
    // Front metallic ring / charm accent at throat midline
    const front = addScaled3(path.apexPt, path.apexNormal, 0.0015 * s);
    const { axX, axY } = orthoBasis(path.apexNormal, [1, 0, 0]);
    const ringPts = [];
    for (let j = 0; j < 20; j++) {
      const a = (TAU * j) / 20;
      ringPts.push(add3(front, add3(scale3(axX, Math.cos(a) * 0.0052 * s), scale3(axY, Math.sin(a) * 0.0052 * s))));
    }
    addTube(layers.metal, ringPts, { rN: 0.00085 * s, radialSegs: 8, closed: true, color: metal.color, weights: path.apexWeights });
  } else if (style === 'pearls') {
    // Graduated strand of lustrous pearls + metallic nape clasp
    const cum = [0];
    for (let i = 1; i < path.pts.length; i++) cum.push(cum[i - 1] + dist3(path.pts[i], path.pts[i - 1]));
    cum.push(cum[cum.length - 1] + dist3(path.pts[0], path.pts[path.pts.length - 1]));
    const total = cum[cum.length - 1];
    const pearlR = 0.0034 * s;
    const nPearls = Math.max(24, Math.floor(total / (pearlR * 2.02)));
    for (let k = 0; k < nPearls; k++) {
      const distTarget = (k / nPearls) * total;
      let idx = 0;
      while (idx < cum.length - 2 && cum[idx + 1] < distTarget) idx++;
      const t = clamp((distTarget - cum[idx]) / Math.max(1e-6, cum[idx + 1] - cum[idx]), 0, 1);
      const pA = path.pts[idx % path.pts.length], pB = path.pts[(idx + 1) % path.pts.length];
      const pos = [mix(pA[0], pB[0], t), mix(pA[1], pB[1], t), mix(pA[2], pB[2], t)];
      const frontGrad = 0.86 + 0.24 * Math.cos((k / nPearls) * TAU);
      if (k === Math.floor(nPearls * 0.5)) {
        // Metallic barrel clasp at nape
        addSphere(layers.metal, pos, pearlR * 0.92, 10, 8, metal.color, path.weightAt(pos));
      } else {
        addSphere(layers.gem, pos, pearlR * frontGrad, 12, 10, gem.color, path.weightAt(pos), [0, 0.4, 0.9]);
      }
    }
  } else {
    // 3D articulated chain links (heavier curb links for 'chain', delicate fine cable links for 'pendant')
    const fine = style === 'pendant';
    addChainLinks(layers.metal, path.pts, {
      linkLen: (fine ? 0.0036 : 0.0056) * s,
      linkHalfW: (fine ? 0.0012 : 0.0020) * s,
      wireR: (fine ? 0.00042 : 0.00068) * s,
      color: metal.color,
      weightAt: (p) => path.weightAt(p),
      closed: true,
    });
  }

  // Record conformal chain vertices first so bendCharacter carries the chain smoothly over clavicles
  const chainEndM = layers.metal.count;
  const chainEndG = layers.gem.count;
  const chainEndS = layers.strap.count;
  const chainBase = { id: spec.id, category: 'jewellery', type: 'necklace', style, conformal: true };
  layers.metal.recordPiece({ ...chainBase, vStart: vStartM, vEnd: chainEndM });
  layers.gem.recordPiece({ ...chainBase, vStart: vStartG, vEnd: chainEndG });
  layers.strap.recordPiece({ ...chainBase, vStart: vStartS, vEnd: chainEndS });

  // Rigid pendant charm suspended from the V-apex bail (rigidly translates with apexAnchorV!)
  if (style === 'pendant') {
    const pStartM = layers.metal.count;
    const pStartG = layers.gem.count;
    const pendantKind = spec.pendant ?? 'medallion';
    const w = path.apexWeights;
    const outN = norm3([path.apexNormal[0] * 0.25, Math.max(-0.15, path.apexNormal[1]), Math.max(0.75, path.apexNormal[2])]);
    const { axX, axY } = orthoBasis(outN, [1, 0, 0]); // axX = right/left, axY = up (+Y)

    // Tapered bail loop gripping the chain apex
    const bailPts = [];
    for (let j = 0; j < 14; j++) {
      const a = (TAU * j) / 14;
      bailPts.push(add3(
        addScaled3(path.apexPt, outN, 0.0008 * s),
        add3(scale3(axY, Math.cos(a) * 0.0022 * s - 0.0012 * s), scale3(outN, Math.sin(a) * 0.0013 * s)),
      ));
    }
    addTube(layers.metal, bailPts, { rN: 0.00045 * s, radialSegs: 6, closed: true, color: metal.color, weights: w });

    const charmCenter = add3(addScaled3(path.apexPt, axY, -0.0095 * s), scale3(outN, 0.0014 * s));
    if (pendantKind === 'medallion') {
      const R = 0.0068 * s;
      addRevolvedProfile(
        layers.metal,
        charmCenter,
        axX,
        axY,
        outN,
        [
          [0, -0.0008 * s, 0.86],
          [R, -0.0008 * s, 0.90],
          [R * 1.03, 0.0008 * s, 1.0],
          [R * 0.84, 0.0011 * s, 1.04],
          [R * 0.80, 0.0005 * s, 0.92],
          [R * 0.36, 0.0009 * s, 1.02],
          [0, 0.0011 * s, 1.05],
        ],
        { radialSegs: 28, color: metal.color, weights: w },
      );
    } else if (pendantKind === 'cross') {
      addBox(layers.metal, charmCenter, axX, axY, outN, 0.0012 * s, 0.0082 * s, 0.0009 * s, metal.color, w);
      const barC = addScaled3(charmCenter, axY, 0.0026 * s);
      addBox(layers.metal, barC, axX, axY, outN, 0.0054 * s, 0.0012 * s, 0.00095 * s, metal.color, w);
    } else if (pendantKind === 'bar') {
      const barC = addScaled3(path.apexPt, axY, -0.011 * s);
      addBox(layers.metal, addScaled3(barC, outN, 0.0013 * s), axX, axY, outN, 0.0013 * s, 0.0095 * s, 0.0011 * s, metal.color, w);
    } else if (pendantKind === 'pearl') {
      const capC = addScaled3(charmCenter, axY, 0.0042 * s);
      addSphere(layers.metal, capC, 0.0018 * s, 10, 8, metal.color, w);
      addSphere(layers.gem, charmCenter, 0.0048 * s, 16, 12, ADORNMENT_GEMS.pearl.color, w, outN);
    } else {
      // Bezel-set pear/round faceted crystal gemstone pendant
      const gR = 0.0046 * s;
      addRevolvedProfile(
        layers.metal,
        charmCenter,
        axX,
        axY,
        outN,
        [[0, -gR * 0.45, 0.85], [gR * 1.06, -gR * 0.20, 0.94], [gR * 1.08, gR * 0.16, 1.0], [gR * 0.88, gR * 0.18, 0.95], [0, 0, 0.85]],
        { radialSegs: 20, color: metal.color, weights: w },
      );
      addFacetedGem(layers.gem, addScaled3(charmCenter, outN, gR * 0.12), outN, axY, gR, gem.color, w, { facets: 12, pearStretch: 0.38 });
    }

    const pMeta = { id: spec.id, category: 'jewellery', type: 'necklace_pendant', style, anchorV: path.apexAnchorV, conformal: false };
    layers.metal.recordPiece({ ...pMeta, vStart: pStartM, vEnd: layers.metal.count });
    layers.gem.recordPiece({ ...pMeta, vStart: pStartG, vEnd: layers.gem.count });
  }
}

function buildBraceletOrAnklet(layers, people, character, spec, isAnklet = false, wristOffsetM = 0) {
  const side = spec.side === 'left' ? 'left' : 'right';
  const style = spec.style ?? (isAnklet ? 'chain' : 'bangle');
  const metal = resolveMetal(spec.metal);
  const gem = resolveGem(spec.gem);
  const s = character.coords.s;

  let center, axA, axB, alongAxis, profile, weights;
  if (isAnklet) {
    const sec = measureAnkleSection(people, character, side);
    center = sec.center;
    axA = sec.aFwd;
    axB = sec.aLat;
    alongAxis = sec.shinAlong;
    profile = sec.profile;
    weights = sec.weights;
  } else {
    const dist = (0.022 + wristOffsetM) * clamp(character.handData[side].palmLen / 0.084, 0.75, 1.3);
    const sec = measureWristSection(people, character, side, dist);
    center = sec.center;
    axA = sec.wDorsal;
    axB = sec.wRadial;
    alongAxis = sec.foreAlong;
    profile = sec.profile;
    weights = sec.weights;
  }

  const vStartM = layers.metal.count;
  const vStartG = layers.gem.count;
  const NS = 36;
  const clear = (style === 'beads' ? 0.0030 : style === 'chain' ? 0.0014 : 0.0016) * s;

  if (style === 'cuff' && !isAnklet) {
    // Open C-cuff with rounded terminal caps (305 deg arc, open gap on volar wrist theta = PI)
    const pts = [], norms = [];
    const arcSteps = 30;
    for (let i = 0; i <= arcSteps; i++) {
      const th = -Math.PI * 0.84 + (i / arcSteps) * (Math.PI * 1.68);
      const dir = add3(scale3(axA, Math.cos(th)), scale3(axB, Math.sin(th)));
      const r = samplePeriodic(profile, (th + TAU) % TAU) + 0.0015 * s;
      pts.push(addScaled3(center, dir, r));
      norms.push(dir);
    }
    addTube(layers.metal, pts, {
      rN: 0.0011 * s,
      rB: 0.0042 * s,
      radialSegs: 12,
      closed: false,
      color: metal.color,
      weights,
      normalsHint: norms,
    });
    addSphere(layers.metal, pts[0], 0.0017 * s, 10, 8, metal.color, weights);
    addSphere(layers.metal, pts[pts.length - 1], 0.0017 * s, 10, 8, metal.color, weights);
  } else if (style === 'beads') {
    const loopPts = [];
    for (let i = 0; i < NS; i++) {
      const th = (TAU * i) / NS;
      const dir = add3(scale3(axA, Math.cos(th)), scale3(axB, Math.sin(th)));
      loopPts.push(addScaled3(center, dir, samplePeriodic(profile, th) + clear));
    }
    let perim = 0;
    for (let i = 0; i < NS; i++) perim += dist3(loopPts[i], loopPts[(i + 1) % NS]);
    const beadR = (isAnklet ? 0.0024 : 0.0031) * s;
    const nBeads = Math.max(16, Math.floor(perim / (beadR * 2.02)));
    for (let k = 0; k < nBeads; k++) {
      const th = (TAU * k) / nBeads;
      const dir = add3(scale3(axA, Math.cos(th)), scale3(axB, Math.sin(th)));
      const pos = addScaled3(center, dir, samplePeriodic(profile, th) + beadR + 0.0005 * s);
      if (k % 6 === 0) addSphere(layers.metal, pos, beadR * 0.78, 10, 8, metal.color, weights);
      else addSphere(layers.gem, pos, beadR, 12, 10, gem.color, weights, dir);
    }
  } else if (style === 'chain') {
    const loopPts = [];
    for (let i = 0; i < NS; i++) {
      const th = (TAU * i) / NS;
      const dir = add3(scale3(axA, Math.cos(th)), scale3(axB, Math.sin(th)));
      loopPts.push(addScaled3(center, dir, samplePeriodic(profile, th) + clear));
    }
    addChainLinks(layers.metal, loopPts, {
      linkLen: (isAnklet ? 0.0040 : 0.0052) * s,
      linkHalfW: (isAnklet ? 0.0014 : 0.0019) * s,
      wireR: (isAnklet ? 0.00046 : 0.00064) * s,
      color: metal.color,
      weightAt: () => weights,
      closed: true,
    });
  } else if (style === 'tennis') {
    const nLinks = 30;
    for (let k = 0; k < nLinks; k++) {
      const th = (TAU * k) / nLinks;
      const dir = add3(scale3(axA, Math.cos(th)), scale3(axB, Math.sin(th)));
      const tan = add3(scale3(axA, -Math.sin(th)), scale3(axB, Math.cos(th)));
      const r = samplePeriodic(profile, th) + 0.0013 * s;
      const pos = addScaled3(center, dir, r);
      addBox(layers.metal, pos, tan, alongAxis, dir, 0.0016 * s, 0.0015 * s, 0.0009 * s, metal.color, weights);
      addFacetedGem(layers.gem, addScaled3(pos, dir, 0.0011 * s), dir, alongAxis, 0.00135 * s, gem.color, weights, { facets: 8 });
    }
  } else {
    // Classic polished oval bangle
    const pts = [], norms = [];
    for (let i = 0; i < NS; i++) {
      const th = (TAU * i) / NS;
      const dir = add3(scale3(axA, Math.cos(th)), scale3(axB, Math.sin(th)));
      pts.push(addScaled3(center, dir, samplePeriodic(profile, th) + clear));
      norms.push(dir);
    }
    addTube(layers.metal, pts, {
      rN: 0.00125 * s,
      rB: 0.0020 * s,
      radialSegs: 12,
      closed: true,
      color: metal.color,
      weights,
      normalsHint: norms,
    });
  }

  const meta = { id: spec.id, category: 'jewellery', type: isAnklet ? 'anklet' : 'bracelet', side, style };
  layers.metal.recordPiece({ ...meta, vStart: vStartM, vEnd: layers.metal.count });
  layers.gem.recordPiece({ ...meta, vStart: vStartG, vEnd: layers.gem.count });
}

// ---------------------------------------------------------------------------
// Horological Parametric 3D Wristwatch Builder
// ---------------------------------------------------------------------------

function buildWristwatch(layers, people, character, spec) {
  const side = spec.side === 'right' ? 'right' : 'left';
  const style = WATCH_STYLES.includes(spec.style) ? spec.style : 'classic';
  const isInner = spec.face === 'inner' || spec.face === 'volar';
  const metal = resolveMetal(spec.metal ?? (style === 'smart' ? 'black_titanium' : 'surgical_steel'));
  const strapType = spec.strap ?? (style === 'smart' ? 'silicone' : style === 'chronograph' || style === 'dive' ? 'metal' : 'leather');
  const strapColor = parseLinearColor(spec.strapColor, style === 'smart' ? [0.11, 0.13, 0.16] : [0.20, 0.12, 0.08]);

  const wristScale = clamp(character.handData[side].palmLen / 0.084, 0.78, 1.25);
  const sec = measureWristSection(people, character, side, 0.025 * wristScale);
  const { center, wDorsal, wRadial, profile, weights } = sec;

  // Chirality-invariant watch dial basis:
  //   axis12 = +wRadial (thumb edge -> always UP when looking at your wrist!)
  //   axisOut = +wDorsal (outer wrist) or -wDorsal (inner/volar wrist)
  //   axis3 = axis12 x axisOut (3 o'clock -> always RIGHT of 12 o'clock; axis3 x axis12 = axisOut!)
  const axisOut = isInner ? scale3(wDorsal, -1) : wDorsal;
  const axis12 = wRadial;
  const axis3 = norm3(cross3(axis12, axisOut));

  const fem = character.params?.sex === 'female';
  const caseR = (spec.diameter ? spec.diameter * 0.5 : (style === 'dive' || style === 'chronograph' ? (fem ? 0.0185 : 0.0205) : (fem ? 0.0170 : 0.0192))) * wristScale;
  const caseH = (style === 'smart' ? 0.0046 : style === 'dive' ? 0.0056 : 0.0048) * wristScale;
  const strapHalfW = caseR * (style === 'smart' ? 0.54 : 0.50);
  const strapThick = (strapType === 'metal' ? 0.0024 : 0.0020) * wristScale;

  // Gently push overlapping shirt/sweater cuffs back behind the watch lugs so the dial is never buried
  if (spec.tuckSleeve !== false) {
    tuckSleeveBehindWatch(character, sec, caseR * 1.12);
  }

  const vStartM = layers.metal.count;
  const vStartS = layers.strap.count;
  const vStartD = layers.dial.count;
  const vStartC = layers.crystal.count;

  const rMount = isInner ? sec.rVolar : sec.rDorsal;
  const caseBase = addScaled3(center, axisOut, rMount + 0.0005 * wristScale);
  const dialZ = caseH * 0.72;
  const dialR = caseR * (style === 'dive' ? 0.76 : 0.83);

  const isSmart = style === 'smart';
  const sqPow = isSmart ? 4.2 : 2.0;
  const sqX = isSmart ? 0.88 : 1.0;
  const sqY = isSmart ? 1.06 : 1.0;

  // 1. Watch Case, Stepped Bezel, Recessed Dial Well & Caseback
  const caseProfile = isSmart
    ? [
        [0, -0.0004 * wristScale, 0.70],
        [caseR * 0.62, -0.0002 * wristScale, 0.78], // optical HR sensor dome
        [caseR * 0.92, 0.0006 * wristScale, 0.88],
        [caseR, caseH * 0.45, 0.98],
        [caseR * 0.96, caseH * 0.94, 1.02],
        [caseR * 0.88, caseH * 0.96, 0.95],
        [caseR * 0.86, dialZ, 0.85],
        [0, dialZ, 0.78],
      ]
    : [
        [0, 0, 0.78],
        [caseR * 0.84, 0, 0.82],
        [caseR * 0.98, caseH * 0.18, 0.92],
        [caseR, caseH * 0.68, 1.0],
        [caseR * 0.96, caseH * 0.96, 1.04], // chamfered bezel peak
        [dialR * 1.02, caseH * 1.0, 1.02],
        [dialR, dialZ, 0.82], // inner rehaut ring wall
        [0, dialZ, 0.78],
      ];
  addRevolvedProfile(layers.metal, caseBase, axis3, axis12, axisOut, caseProfile, {
    radialSegs: 36,
    color: metal.color,
    weights,
    squirclePow: sqPow,
    scaleX: sqX,
    scaleY: sqY,
  });

  // 2. Four Ergonomic Curved Lugs (for mechanical/analog cases)
  const lugTipAngle = 0.44; // radians down wrist arc toward 12 and 6 o'clock
  if (!isSmart) {
    for (const ySign of [1, -1]) {
      for (const xSign of [-1, 1]) {
        const xOff = xSign * (strapHalfW + 0.0011 * wristScale);
        const p0 = add3(addScaled3(caseBase, axisOut, caseH * 0.50), add3(scale3(axis3, xOff), scale3(axis12, ySign * caseR * 0.82)));
        const p1 = add3(addScaled3(caseBase, axisOut, caseH * 0.30), add3(scale3(axis3, xOff * 0.98), scale3(axis12, ySign * caseR * 1.06)));
        const p2 = add3(addScaled3(caseBase, axisOut, -0.0014 * wristScale), add3(scale3(axis3, xOff * 0.95), scale3(axis12, ySign * caseR * 1.24)));
        addTube(layers.metal, [p0, p1, p2], {
          rN: 0.0015 * wristScale,
          rB: 0.0011 * wristScale,
          radialSegs: 8,
          color: metal.color,
          weights,
        });
      }
      // Spring bar cylinder between lugs
      const sbA = add3(addScaled3(caseBase, axisOut, -0.0008 * wristScale), add3(scale3(axis3, -strapHalfW), scale3(axis12, ySign * caseR * 1.18)));
      const sbB = add3(addScaled3(caseBase, axisOut, -0.0008 * wristScale), add3(scale3(axis3, strapHalfW), scale3(axis12, ySign * caseR * 1.18)));
      addTube(layers.metal, [sbA, sbB], { rN: 0.0011 * wristScale, radialSegs: 8, color: metal.color, weights });
    }
  }

  // 3. Knurled 3-o'clock Winding Crown (+ Digital Crown / Chronograph Twin Pushers)
  const crownYOff = isSmart ? caseR * 0.24 : 0;
  const crownBase = add3(
    addScaled3(caseBase, axisOut, caseH * 0.50),
    add3(scale3(axis3, caseR * sqX * 0.98), scale3(axis12, crownYOff)),
  );
  const crownR = (isSmart ? 0.0024 : 0.0026) * wristScale;
  const crownLen = (isSmart ? 0.0019 : 0.0024) * wristScale;
  // axisOut x (-axis12) = axis3! wait: axis3 x axis12 = axisOut -> axis12 x axisOut = axis3!
  addRevolvedProfile(
    layers.metal,
    crownBase,
    axis12,
    axisOut,
    axis3,
    [[0, 0, 0.85], [crownR * 0.78, 0, 0.90], [crownR, crownLen * 0.22, 0.98], [crownR, crownLen * 0.84, 1.02], [crownR * 0.75, crownLen, 1.05], [0, crownLen, 1.05]],
    { radialSegs: 16, color: metal.color, weights },
  );

  if (style === 'chronograph') {
    for (const pushAng of [30 * DEG, -30 * DEG]) {
      const pDir = norm3(add3(scale3(axis3, Math.cos(pushAng)), scale3(axis12, Math.sin(pushAng))));
      const pCross = norm3(cross3(axisOut, pDir)); // pCross x axisOut = pDir
      const pBase = add3(addScaled3(caseBase, axisOut, caseH * 0.50), scale3(pDir, caseR * 0.97));
      addRevolvedProfile(
        layers.metal,
        pBase,
        pCross,
        axisOut,
        pDir,
        [[0, 0, 0.85], [0.0013 * wristScale, 0, 0.92], [0.0013 * wristScale, 0.0015 * wristScale, 0.96], [0.0018 * wristScale, 0.0017 * wristScale, 1.02], [0.0018 * wristScale, 0.0027 * wristScale, 1.04], [0, 0.0027 * wristScale, 1.05]],
        { radialSegs: 12, color: metal.color, weights },
      );
    }
  } else if (isSmart) {
    // Flush side button below digital crown
    const btnC = add3(addScaled3(caseBase, axisOut, caseH * 0.48), add3(scale3(axis3, caseR * sqX * 1.01), scale3(axis12, -caseR * 0.28)));
    addBox(layers.metal, btnC, axisOut, axis12, axis3, caseH * 0.16, 0.0032 * wristScale, 0.0005 * wristScale, metal.color, weights);
  }

  // 4. Textured Dial Disc (UV-mapped so +axis3 = U=1 [3 o'clock] and +axis12 = V=1 [12 o'clock], outward normal = +axisOut)
  const dialCenter = addScaled3(caseBase, axisOut, (isSmart ? caseH * 0.95 : dialZ) + 0.00008 * wristScale);
  const dialRadEff = isSmart ? caseR * 0.88 : dialR * 1.01;
  addRevolvedProfile(
    layers.dial,
    dialCenter,
    axis3,
    axis12,
    axisOut,
    [[dialRadEff, 0, 1.0], [0, 0, 1.0]],
    { radialSegs: 36, color: [1, 1, 1], weights, squirclePow: sqPow, scaleX: sqX, scaleY: sqY, uvDial: true },
  );

  // 5. Applied 3D Metallic Hour Indices + Live-Rotatable 3D Hands (for analog styles)
  let handControl = null;
  if (!isSmart) {
    const indexCol = metal.color[0] < 0.35 ? ADORNMENT_METALS.silver.color : metal.color;
    for (let h = 0; h < 12; h++) {
      if (h === 3 && style !== 'chronograph') continue; // date window at 3:00
      const ang = (h / 12) * TAU; // clockwise from 12 o'clock: dir = sin(ang)*axis3 + cos(ang)*axis12
      const radDir = add3(scale3(axis3, Math.sin(ang)), scale3(axis12, Math.cos(ang)));
      const tanDir = add3(scale3(axis3, Math.cos(ang)), scale3(axis12, -Math.sin(ang))); // tanDir x radDir = axisOut
      const idxLen = (h % 3 === 0 ? dialR * 0.13 : dialR * 0.095);
      const idxCenter = add3(addScaled3(dialCenter, axisOut, 0.00028 * wristScale), scale3(radDir, dialR * 0.72));
      if (h === 0) {
        // Double applied baton at 12 o'clock
        for (const sgn of [-1, 1]) {
          addBox(layers.metal, addScaled3(idxCenter, tanDir, sgn * 0.00072 * wristScale), tanDir, radDir, axisOut, 0.00042 * wristScale, idxLen, 0.00026 * wristScale, indexCol, weights);
        }
      } else {
        addBox(layers.metal, idxCenter, tanDir, radDir, axisOut, 0.00048 * wristScale, idxLen, 0.00026 * wristScale, indexCol, weights);
      }
    }

    // Build 3D Hour, Minute & Seconds hands in canonical 12-o'clock rest templates so setWatchTime()
    // can rotate them cleanly in place around (dialCenter, axis3, axis12, axisOut)!
    const handRecords = [];
    const buildHand = (kind, lengthF, tailF, halfW, zLift, col) => {
      const start = layers.metal.count;
      const midOff = 0.5 * (lengthF - tailF) * dialR;
      const halfLen = 0.5 * (lengthF + tailF) * dialR;
      const hc = add3(addScaled3(dialCenter, axisOut, zLift * wristScale), scale3(axis12, midOff));
      addBox(layers.metal, hc, axis3, axis12, axisOut, halfW * wristScale, halfLen, 0.00016 * wristScale, col, weights, 0.65);
      const end = layers.metal.count;
      handRecords.push({ kind, vStart: start, vEnd: end });
    };

    buildHand('hour', 0.52, 0.11, 0.00072, 0.00058, indexCol);
    buildHand('minute', 0.76, 0.13, 0.00052, 0.00086, indexCol);
    const secCol = style === 'chronograph' || style === 'dive' ? [0.86, 0.12, 0.10] : indexCol;
    buildHand('second', 0.82, 0.20, 0.00024, 0.00112, secCol);

    // Center pinion cap
    addRevolvedProfile(
      layers.metal,
      addScaled3(dialCenter, axisOut, 0.0004 * wristScale),
      axis3,
      axis12,
      axisOut,
      [[0, 0, 0.9], [0.0011 * wristScale, 0, 0.95], [0.0011 * wristScale, 0.00095 * wristScale, 1.04], [0, 0.00105 * wristScale, 1.06]],
      { radialSegs: 14, color: indexCol, weights },
    );

    handControl = {
      dialCenter,
      axis3,
      axis12,
      axisOut,
      hands: handRecords,
    };
  }

  // 6. Domed Sapphire Crystal Glass over Dial & Hands
  const crystalBase = addScaled3(caseBase, axisOut, caseH * 0.95);
  const crysR = isSmart ? caseR * 0.90 : dialR * 1.01;
  const domeH = (isSmart ? 0.00055 : 0.0011) * wristScale;
  addRevolvedProfile(
    layers.crystal,
    crystalBase,
    axis3,
    axis12,
    axisOut,
    [
      [crysR, 0, 1.0],
      [crysR * 0.82, domeH * 0.52, 1.0],
      [crysR * 0.48, domeH * 0.86, 1.0],
      [0, domeH, 1.0],
    ],
    { radialSegs: 32, color: [0.96, 0.98, 1.0], weights, squirclePow: sqPow, scaleX: sqX, scaleY: sqY },
  );

  // 7. Conformal Wrap-Around Strap & Clasp/Buckle following exact oval wrist contour
  const baseTheta = isInner ? Math.PI : 0;
  const startOff = lugTipAngle * (isSmart ? 0.82 : 1.0);
  const strapArc = TAU - 2 * startOff;
  const strapSteps = 34;
  const strapPts = [];
  const strapNorms = [];

  for (let i = 0; i <= strapSteps; i++) {
    const th = (baseTheta + startOff + (i / strapSteps) * strapArc) % TAU;
    const dir = add3(scale3(wDorsal, Math.cos(th)), scale3(wRadial, Math.sin(th)));
    const rSkin = samplePeriodic(profile, th);
    const lugLift = (1 - smoothstep(0, 0.14, i / strapSteps)) + (1 - smoothstep(0, 0.14, 1 - i / strapSteps));
    const rMid = rSkin + 0.00035 * wristScale + 0.5 * strapThick + lugLift * 0.0005 * wristScale;
    strapPts.push(addScaled3(center, dir, rMid));
    strapNorms.push(dir);
  }

  if (strapType === 'metal') {
    // Articulated 3-link Oyster bracelet with brushed outer links, polished center links & folding clasp
    const nLinks = 22;
    for (let k = 0; k < nLinks; k++) {
      const u0 = k / nLinks, u1 = (k + 0.86) / nLinks;
      const uMid = 0.5 * (u0 + u1);
      const th = (baseTheta + startOff + uMid * strapArc) % TAU;
      const dir = add3(scale3(wDorsal, Math.cos(th)), scale3(wRadial, Math.sin(th)));
      const tan = norm3(add3(scale3(wDorsal, -Math.sin(th)), scale3(wRadial, Math.cos(th))));
      const linkLat = norm3(cross3(tan, dir)); // linkLat x tan = -dir -> use (linkLat, tan, ...) check:
      const axLinkX = norm3(cross3(tan, dir)); // Wait: tan x axLinkX: let's use ortho:
      // Right-handed box axes: (alongWidth, alongArc, outwardDir) where alongWidth x alongArc = outwardDir!
      const alongWidth = norm3(cross3(tan, dir)); // (tan x dir) x tan = dir -> so alongWidth = tan x dir!
      const rSkin = samplePeriodic(profile, th);
      const taper = 1 - 0.16 * Math.sin(Math.PI * uMid);
      const hw = strapHalfW * taper;
      const linkHalfLen = (strapArc * (rSkin + 0.0015)) / (nLinks * 2.25);
      const linkPos = addScaled3(center, dir, rSkin + 0.00035 * wristScale + 0.5 * strapThick);

      // Center polished link + twin outer links
      addBox(layers.metal, linkPos, alongWidth, tan, dir, hw * 0.36, linkHalfLen * 1.04, 0.52 * strapThick, metal.color, weights);
      for (const sgn of [-1, 1]) {
        const sidePos = addScaled3(linkPos, alongWidth, sgn * hw * 0.70);
        const sideCol = [metal.color[0] * 0.92, metal.color[1] * 0.92, metal.color[2] * 0.92];
        addBox(layers.metal, sidePos, alongWidth, tan, dir, hw * 0.28, linkHalfLen, 0.48 * strapThick, sideCol, weights);
      }
      void axLinkX; void linkLat;
    }
    // Folding deployant clasp on opposite side of wrist
    const oppTh = (baseTheta + Math.PI) % TAU;
    const oppDir = add3(scale3(wDorsal, Math.cos(oppTh)), scale3(wRadial, Math.sin(oppTh)));
    const oppTan = norm3(add3(scale3(wDorsal, -Math.sin(oppTh)), scale3(wRadial, Math.cos(oppTh))));
    const oppWid = norm3(cross3(oppTan, oppDir));
    const claspPos = addScaled3(center, oppDir, samplePeriodic(profile, oppTh) + strapThick * 0.85);
    addBox(layers.metal, claspPos, oppWid, oppTan, oppDir, strapHalfW * 0.88, 0.0085 * wristScale, strapThick * 0.42, metal.color, weights);
  } else {
    // Tapered padded leather, silicone, or NATO strap + metallic buckle/pin & keeper loop
    addTube(layers.strap, strapPts, {
      rN: 0.5 * strapThick,
      rB: (u) => strapHalfW * (1 - (isSmart ? 0.14 : 0.18) * Math.sin(Math.PI * u)),
      radialSegs: 12,
      closed: false,
      color: strapColor,
      weights,
      normalsHint: strapNorms,
    });
    const oppTh = (baseTheta + Math.PI) % TAU;
    const oppDir = add3(scale3(wDorsal, Math.cos(oppTh)), scale3(wRadial, Math.sin(oppTh)));
    const oppTan = norm3(add3(scale3(wDorsal, -Math.sin(oppTh)), scale3(wRadial, Math.cos(oppTh))));
    const oppWid = norm3(cross3(oppTan, oppDir));
    const bucklePos = addScaled3(center, oppDir, samplePeriodic(profile, oppTh) + strapThick * 0.95);
    if (isSmart) {
      // Pin-and-tuck metallic stud on underside of sport band
      addRevolvedProfile(
        layers.metal,
        bucklePos,
        oppWid,
        oppTan,
        oppDir,
        [[0, 0, 0.9], [0.0022 * wristScale, 0, 0.96], [0.0022 * wristScale, 0.0008 * wristScale, 1.02], [0, 0.0009 * wristScale, 1.04]],
        { radialSegs: 16, color: metal.color, weights },
      );
    } else {
      // Classic rectangular pin-buckle frame + keeper loop
      const bw = strapHalfW * 0.86, bl = 0.0048 * wristScale;
      const framePts = [
        add3(bucklePos, add3(scale3(oppWid, -bw), scale3(oppTan, -bl))),
        add3(bucklePos, add3(scale3(oppWid, bw), scale3(oppTan, -bl))),
        add3(bucklePos, add3(scale3(oppWid, bw), scale3(oppTan, bl))),
        add3(bucklePos, add3(scale3(oppWid, -bw), scale3(oppTan, bl))),
      ];
      addTube(layers.metal, framePts, { rN: 0.00075 * wristScale, radialSegs: 8, closed: true, color: metal.color, weights });
      // Keeper loop offset 9 mm along strap
      const keepPos = addScaled3(bucklePos, oppTan, 0.009 * wristScale);
      addBox(layers.strap, keepPos, oppWid, oppTan, oppDir, bw * 1.04, 0.0018 * wristScale, strapThick * 0.65, strapColor, weights);
    }
  }

  const pieceMeta = { id: spec.id, category: 'watch', type: 'watch', side, style, strap: strapType };
  layers.metal.recordPiece({ ...pieceMeta, vStart: vStartM, vEnd: layers.metal.count });
  layers.strap.recordPiece({ ...pieceMeta, vStart: vStartS, vEnd: layers.strap.count });
  layers.dial.recordPiece({ ...pieceMeta, vStart: vStartD, vEnd: layers.dial.count });
  layers.crystal.recordPiece({ ...pieceMeta, vStart: vStartC, vEnd: layers.crystal.count });

  return {
    dialStyle: style,
    dialColor: spec.dialColor ?? (isSmart ? 'black' : 'navy'),
    metalColor: metal.color,
    time: parseWatchTime(spec.time ?? '10:10:35'),
    handControl,
  };
}

function rotateWatchHandsInPlace(metalGeometry, handControl, timeObj) {
  if (!metalGeometry || !handControl) return;
  const pos = metalGeometry.getAttribute('position');
  const nrm = metalGeometry.getAttribute('normal');
  const basePos = metalGeometry.userData.basePos;
  const baseNrm = metalGeometry.userData.baseNrm;
  if (!pos || !basePos) return;

  const { hours, minutes, seconds } = parseWatchTime(timeObj);
  const angles = {
    hour: (((hours % 12) + minutes / 60 + seconds / 3600) / 12) * TAU,
    minute: ((minutes + seconds / 60) / 60) * TAU,
    second: (seconds / 60) * TAU,
  };

  const { dialCenter: C, axis3: X, axis12: Y, axisOut: Z, hands } = handControl;
  const P = pos.array, N = nrm.array;

  for (const { kind, vStart, vEnd } of hands) {
    const a = angles[kind] ?? 0;
    const ca = Math.cos(a), sa = Math.sin(a); // clockwise from +Y toward +X: (x', y') = (x*ca + y*sa, -x*sa + y*ca)
    for (let v = vStart; v < vEnd; v++) {
      const o = v * 3;
      const dx = basePos[o] - C[0], dy = basePos[o + 1] - C[1], dz = basePos[o + 2] - C[2];
      const lx = dx * X[0] + dy * X[1] + dz * X[2];
      const ly = dx * Y[0] + dy * Y[1] + dz * Y[2];
      const lz = dx * Z[0] + dy * Z[1] + dz * Z[2];
      const rx = lx * ca + ly * sa;
      const ry = -lx * sa + ly * ca;
      P[o] = C[0] + rx * X[0] + ry * Y[0] + lz * Z[0];
      P[o + 1] = C[1] + rx * X[1] + ry * Y[1] + lz * Z[1];
      P[o + 2] = C[2] + rx * X[2] + ry * Y[2] + lz * Z[2];

      const nx = baseNrm[o], ny = baseNrm[o + 1], nz = baseNrm[o + 2];
      const nlx = nx * X[0] + ny * X[1] + nz * X[2];
      const nly = nx * Y[0] + ny * Y[1] + nz * Y[2];
      const nlz = nx * Z[0] + ny * Z[1] + nz * Z[2];
      const nrx = nlx * ca + nly * sa;
      const nry = -nlx * sa + nly * ca;
      N[o] = nrx * X[0] + nry * Y[0] + nlz * Z[0];
      N[o + 1] = nrx * X[1] + nry * Y[1] + nlz * Z[1];
      N[o + 2] = nrx * X[2] + nry * Y[2] + nlz * Z[2];
    }
  }
  pos.needsUpdate = true;
  nrm.needsUpdate = true;
}

// ---------------------------------------------------------------------------
// Anatomical Ear, Facial & Body Piercing Hardware Builders
// ---------------------------------------------------------------------------

function addStudHardware(layers, outerPt, normal, metal, gem, weights, {
  size = 0.0016,
  withGem = true,
  backPt = null,
} = {}) {
  const { axX, axY, axOut } = orthoBasis(normal);
  if (backPt) {
    // Post shaft through ear + rear disc/butterfly clutch behind lobule
    addTube(layers.metal, [backPt, addScaled3(outerPt, axOut, size * 0.35)], {
      rN: 0.00042,
      radialSegs: 6,
      color: metal.color,
      weights,
    });
    addRevolvedProfile(
      layers.metal,
      backPt,
      axY,
      axX,
      scale3(axOut, -1),
      [[0, 0, 0.85], [size * 1.15, 0, 0.92], [size * 1.15, 0.00065, 0.98], [0, 0.00075, 1.0]],
      { radialSegs: 14, color: metal.color, weights },
    );
  }
  if (!withGem) {
    addSphere(layers.metal, addScaled3(outerPt, axOut, size * 0.72), size, 12, 10, metal.color, weights, axOut);
    return;
  }
  // Cup collet setting + faceted gem or pearl
  addRevolvedProfile(
    layers.metal,
    outerPt,
    axX,
    axY,
    axOut,
    [[0, -size * 0.15, 0.85], [size * 0.82, 0, 0.92], [size * 1.04, size * 0.55, 1.0], [size * 0.88, size * 0.58, 0.95], [0, size * 0.25, 0.85]],
    { radialSegs: 16, color: metal.color, weights },
  );
  const gemC = addScaled3(outerPt, axOut, size * 0.65);
  if (gem.isPearl) addSphere(layers.gem, gemC, size * 1.08, 14, 12, gem.color, weights, axOut);
  else addFacetedGem(layers.gem, gemC, axOut, axY, size, gem.color, weights, { facets: 10 });
}

function buildOnePiercing(layers, earCache, anchors, character, spec, side) {
  const site = spec.site;
  const metal = resolveMetal(spec.metal ?? 'surgical_steel');
  const gem = resolveGem(spec.gem ?? 'diamond');
  const s = anchors.s;

  const vStartM = layers.metal.count;
  const vStartG = layers.gem.count;
  let anchorV = -1;
  let isFacial = false;

  if (['earlobe', 'upper_lobe', 'helix', 'tragus', 'industrial'].includes(site)) {
    const ear = (earCache[side] ??= measureEarAnchors(character._peopleRef, character, side));
    const w = ear.weights;
    const style = spec.style ?? (site === 'helix' ? 'hoop' : site === 'industrial' ? 'barbell' : 'stud');

    if (site === 'earlobe' || site === 'upper_lobe') {
      const E = site === 'earlobe' ? ear.lobe : ear.upperLobe;
      anchorV = E.anchorV;
      if (style === 'plug' || style === 'tunnel' || style === 'gauge') {
        const pR = (spec.radius ?? 0.0038) * s;
        const halfT = 0.5 * E.thickness + 0.0007 * s;
        const axOut = [ear.sgn, 0, 0];
        const { axX, axY } = orthoBasis(axOut);
        // Hollow double-flared eyelet tunnel
        const innerR = pR * 0.66;
        addRevolvedProfile(
          layers.metal,
          E.mid,
          axX,
          axY,
          axOut,
          [
            [innerR, -halfT, 0.85],
            [pR * 1.14, -halfT, 0.96],
            [pR, 0, 0.92],
            [pR * 1.14, halfT, 1.02],
            [innerR, halfT, 0.95],
            [innerR, 0, 0.72],
          ],
          { radialSegs: 24, color: metal.color, weights: w, closedProfile: true },
        );
      } else if (style === 'hoop' || style === 'huggie') {
        const minClearR = Math.max(0.0048 * s, (E.mid[1] - ear.yLobeMin) + 0.0024 * s);
        const hoopR = Math.max(minClearR, (spec.radius ?? (style === 'huggie' ? 0.0056 : 0.0115)) * s);
        const wireR = (style === 'huggie' ? 0.00095 : 0.00078) * s;
        // Hoop hangs in oblique lateral-anterior plane below piercing hole
        const hPlaneU = norm3([ear.sgn * 0.84, 0, 0.54]);
        const hCenter = [E.mid[0], E.mid[1] - hoopR, E.mid[2]];
        const pts = [];
        for (let j = 0; j < 28; j++) {
          const a = (TAU * j) / 28;
          pts.push([
            hCenter[0] + hPlaneU[0] * Math.sin(a) * hoopR,
            hCenter[1] + Math.cos(a) * hoopR,
            hCenter[2] + hPlaneU[2] * Math.sin(a) * hoopR,
          ]);
        }
        addTube(layers.metal, pts, { rN: wireR, radialSegs: 8, closed: true, color: metal.color, weights: w });
      } else if (style === 'drop' || style === 'dangle') {
        addStudHardware(layers, E.outer, E.normal, metal, gem, w, { size: 0.0014 * s, withGem: false, backPt: E.inner });
        const dropTop = [E.outer[0] + ear.sgn * 0.0010 * s, E.outer[1] - 0.0012 * s, E.outer[2]];
        const dropLen = (spec.length ?? 0.014) * s;
        const dropBot = [dropTop[0], Math.min(ear.yLobeMin - 0.004 * s, dropTop[1] - dropLen), dropTop[2]];
        addTube(layers.metal, [dropTop, dropBot], { rN: 0.00036 * s, radialSegs: 6, color: metal.color, weights: w });
        if (gem.isPearl || spec.style === 'pearl') {
          addSphere(layers.gem, [dropBot[0], dropBot[1] - 0.0032 * s, dropBot[2]], 0.0036 * s, 16, 12, ADORNMENT_GEMS.pearl.color, w, E.normal);
        } else {
          addFacetedGem(layers.gem, [dropBot[0], dropBot[1] - 0.0034 * s, dropBot[2]], E.normal, [0, 1, 0], 0.0030 * s, gem.color, w, { facets: 10, pearStretch: 0.45 });
        }
      } else {
        const usePearl = spec.style === 'pearl' || spec.gem === 'pearl';
        addStudHardware(layers, E.outer, E.normal, metal, usePearl ? ADORNMENT_GEMS.pearl : gem, w, {
          size: (usePearl ? 0.0022 : 0.00175) * s,
          withGem: spec.withGem !== false,
          backPt: E.inner,
        });
      }
    } else if (site === 'helix') {
      anchorV = ear.helix.anchorV;
      if (style === 'stud') {
        addStudHardware(layers, ear.helix.rim, ear.helix.outDir, metal, gem, w, { size: 0.0013 * s, withGem: Boolean(spec.gem) });
      } else {
        const rHoop = 0.0044 * s;
        const cH = addScaled3(ear.helix.rim, ear.helix.outDir, rHoop * 0.42);
        const { axX } = orthoBasis(ear.helix.outDir, [0, 1, 0]);
        const tan = norm3(cross3(ear.helix.outDir, axX));
        const pts = [];
        for (let j = 0; j < 22; j++) {
          const a = (TAU * j) / 22;
          pts.push(add3(cH, add3(scale3(ear.helix.outDir, Math.cos(a) * rHoop), scale3(tan, Math.sin(a) * rHoop * 0.55))));
        }
        addTube(layers.metal, pts, { rN: 0.00062 * s, radialSegs: 8, closed: true, color: metal.color, weights: w });
        if (style === 'captive') {
          addSphere(layers.metal, addScaled3(cH, ear.helix.outDir, rHoop), 0.00115 * s, 10, 8, metal.color, w);
        }
      }
    } else if (site === 'tragus') {
      anchorV = ear.tragus.anchorV;
      addStudHardware(layers, ear.tragus.outer, ear.tragus.normal, metal, gem, w, {
        size: 0.00125 * s,
        withGem: Boolean(spec.gem),
      });
    } else if (site === 'industrial') {
      anchorV = ear.industrial.anchorV;
      const dir = norm3(sub3(ear.industrial.post, ear.industrial.ant));
      const pA = addScaled3(ear.industrial.ant, dir, -0.0024 * s);
      const pB = addScaled3(ear.industrial.post, dir, 0.0024 * s);
      addTube(layers.metal, [pA, pB], { rN: 0.00078 * s, radialSegs: 8, color: metal.color, weights: w });
      addSphere(layers.metal, pA, 0.00185 * s, 12, 10, metal.color, w);
      addSphere(layers.metal, pB, 0.00185 * s, 12, 10, metal.color, w);
    }
  } else if (site === 'nostril') {
    isFacial = true;
    const ns = anchors.nostril[side];
    anchorV = ns.anchorV;
    const style = spec.style ?? 'stud';
    if (style === 'hoop' || style === 'ring') {
      const rV = Math.max(0.0038 * s, (ns.position[1] - ns.rimY) * 0.62 + 0.0014 * s);
      const outLat = norm3([ns.sgn * 0.90, 0, 0.42]);
      const cH = [ns.position[0] - outLat[0] * rV * 0.32, ns.position[1] - rV * 0.88, ns.position[2] - outLat[2] * rV * 0.32];
      const pts = [];
      for (let j = 0; j < 22; j++) {
        const a = (TAU * j) / 22;
        pts.push([
          cH[0] + outLat[0] * Math.sin(a) * rV * 0.92,
          cH[1] + Math.cos(a) * rV,
          cH[2] + outLat[2] * Math.sin(a) * rV * 0.92,
        ]);
      }
      addTube(layers.metal, pts, { rN: 0.00052 * s, radialSegs: 8, closed: true, color: metal.color, weights: anchors.headWeights });
    } else {
      addStudHardware(layers, ns.position, ns.normal, metal, gem, anchors.headWeights, {
        size: 0.00115 * s,
        withGem: spec.withGem !== false,
      });
    }
  } else if (site === 'septum') {
    isFacial = true;
    anchorV = anchors.septum.anchorV;
    const style = spec.style ?? 'horseshoe';
    const rS = (spec.radius ?? 0.0044) * s;
    const cS = [anchors.septum.position[0], anchors.septum.position[1] - rS * 0.78, anchors.septum.position[2] + 0.0006 * s];
    if (style === 'clicker' || style === 'ring' || style === 'captive') {
      const pts = [];
      for (let j = 0; j < 24; j++) {
        const a = (TAU * j) / 24;
        pts.push([cS[0] + Math.sin(a) * rS, cS[1] + Math.cos(a) * rS, cS[2] - Math.cos(a) * rS * 0.14]);
      }
      addTube(layers.metal, pts, { rN: 0.00060 * s, radialSegs: 8, closed: true, color: metal.color, weights: anchors.headWeights });
      if (style === 'captive') {
        addSphere(layers.metal, [cS[0], cS[1] - rS, cS[2] + rS * 0.14], 0.0012 * s, 10, 8, metal.color, anchors.headWeights);
      }
    } else {
      // Circular horseshoe barbell open at bottom gap
      const pts = [];
      const arcSteps = 20;
      for (let i = 0; i <= arcSteps; i++) {
        // Sweep from bottom-left (-142 deg from top) over top (+0) to bottom-right (+142 deg)
        const a = -142 * DEG + (i / arcSteps) * (284 * DEG);
        pts.push([cS[0] + Math.sin(a) * rS, cS[1] + Math.cos(a) * rS, cS[2] - Math.cos(a) * rS * 0.14]);
      }
      addTube(layers.metal, pts, { rN: 0.00060 * s, radialSegs: 8, closed: false, color: metal.color, weights: anchors.headWeights });
      addSphere(layers.metal, pts[0], 0.00125 * s, 10, 8, metal.color, anchors.headWeights);
      addSphere(layers.metal, pts[pts.length - 1], 0.00125 * s, 10, 8, metal.color, anchors.headWeights);
    }
  } else if (site === 'bridge') {
    isFacial = true;
    anchorV = anchors.bridge.anchorV;
    const pL = addScaled3(anchors.bridge.left.position, anchors.bridge.left.normal, 0.0011 * s);
    const pR = addScaled3(anchors.bridge.right.position, anchors.bridge.right.normal, 0.0011 * s);
    addTube(layers.metal, [pR, pL], { rN: 0.00062 * s, radialSegs: 8, color: metal.color, weights: anchors.headWeights });
    addSphere(layers.metal, pL, 0.00155 * s, 12, 10, metal.color, anchors.headWeights);
    addSphere(layers.metal, pR, 0.00155 * s, 12, 10, metal.color, anchors.headWeights);
  } else if (site === 'eyebrow') {
    isFacial = true;
    const eb = anchors.eyebrow[side];
    anchorV = eb.anchorV;
    const pTop = addScaled3(eb.topHit.position, eb.topHit.normal, 0.00135 * s);
    const pBot = addScaled3(eb.botHit.position, eb.botHit.normal, 0.00135 * s);
    const pMid = addScaled3(scale3(add3(pTop, pBot), 0.5), eb.topHit.normal, -0.0016 * s);
    addTube(layers.metal, [pBot, pMid, pTop], { rN: 0.00058 * s, radialSegs: 8, color: metal.color, weights: anchors.headWeights });
    addSphere(layers.metal, pTop, 0.00155 * s, 12, 10, metal.color, anchors.headWeights);
    addSphere(layers.metal, pBot, 0.00155 * s, 12, 10, metal.color, anchors.headWeights);
  } else if (site === 'lip' || site === 'side_lip') {
    isFacial = true;
    const lp = anchors.lip[side];
    anchorV = lp.anchorV;
    const style = spec.style ?? 'ring';
    if (style === 'stud') {
      addStudHardware(layers, lp.lowHit.position, lp.lowHit.normal, metal, gem, anchors.headWeights, {
        size: 0.0013 * s,
        withGem: Boolean(spec.gem),
      });
    } else {
      // Conformal lower-lip ring hugging smoothly around the sculpted lower vermilion cushion
      const outN = lp.crestHit.normal;
      const rV = Math.max(0.0044 * s, 0.56 * (lp.seamHit.position[1] - lp.lowHit.position[1]));
      const cRing = [
        0.5 * (lp.lowHit.position[0] + lp.seamHit.position[0]),
        0.5 * (lp.lowHit.position[1] + lp.seamHit.position[1]),
        Math.max(lp.crestHit.position[2] - rV * 0.62, lp.lowHit.position[2] - 0.0015 * s),
      ];
      const pts = [];
      for (let j = 0; j < 22; j++) {
        const a = (TAU * j) / 22;
        pts.push([
          cRing[0] + outN[0] * Math.sin(a) * rV * 0.92,
          cRing[1] + Math.cos(a) * rV,
          cRing[2] + outN[2] * Math.sin(a) * rV * 0.96,
        ]);
      }
      addTube(layers.metal, pts, { rN: 0.00058 * s, radialSegs: 8, closed: true, color: metal.color, weights: anchors.headWeights });
    }
  } else if (site === 'labret') {
    isFacial = true;
    anchorV = anchors.labret.anchorV;
    if (spec.style === 'ring') {
      const hit = anchors.labret.hit, cr = anchors.labret.crest;
      const rV = Math.max(0.0046 * s, 0.55 * (anchors.labret.mouthY - hit.position[1]));
      const cRing = [anchors.labret.mouthMidX, 0.5 * (hit.position[1] + anchors.labret.mouthY), cr.position[2] - rV * 0.58];
      const pts = [];
      for (let j = 0; j < 22; j++) {
        const a = (TAU * j) / 22;
        pts.push([cRing[0], cRing[1] + Math.cos(a) * rV, cRing[2] + Math.sin(a) * rV]);
      }
      addTube(layers.metal, pts, { rN: 0.00058 * s, radialSegs: 8, closed: true, color: metal.color, weights: anchors.headWeights });
    } else {
      addStudHardware(layers, anchors.labret.hit.position, anchors.labret.hit.normal, metal, gem, anchors.headWeights, {
        size: 0.00145 * s,
        withGem: Boolean(spec.gem),
      });
    }
  } else if (site === 'philtrum' || site === 'medusa') {
    isFacial = true;
    anchorV = anchors.philtrum.anchorV;
    addStudHardware(layers, anchors.philtrum.position, anchors.philtrum.normal, metal, gem, anchors.headWeights, {
      size: 0.0013 * s,
      withGem: spec.withGem !== false,
    });
  } else if (site === 'monroe' || site === 'madonna') {
    isFacial = true;
    const mn = anchors.monroe[side];
    anchorV = mn.anchorV;
    addStudHardware(layers, mn.position, mn.normal, metal, gem, anchors.headWeights, {
      size: 0.00125 * s,
      withGem: spec.withGem !== false,
    });
  } else if (site === 'navel') {
    const nv = anchors.navel;
    anchorV = nv.anchorV;
    if (!spec.overClothes && isCoveredByGarment(character, nv.hollowPt, nv.hollowN, (n) => n === 'top' || n === 'inner' || n === 'bottom')) {
      return;
    }
    const pTop = addScaled3(nv.hoodPt, nv.hoodN, 0.0018 * s);
    const pBot = addScaled3(nv.hollowPt, nv.hollowN, 0.0028 * s);
    const pMid = addScaled3(scale3(add3(pTop, pBot), 0.5), nv.hollowN, -0.0018 * s);
    addTube(layers.metal, [pBot, pMid, pTop], { rN: 0.00072 * s, radialSegs: 8, color: metal.color, weights: nv.weights });
    addSphere(layers.metal, pTop, 0.0020 * s, 12, 10, metal.color, nv.weights, nv.hoodN);
    addSphere(layers.metal, pBot, 0.0030 * s, 14, 12, metal.color, nv.weights, nv.hollowN);
    if (spec.withGem !== false) {
      addFacetedGem(layers.gem, addScaled3(pBot, nv.hollowN, 0.0020 * s), nv.hollowN, [0, 1, 0], 0.0025 * s, gem.color, nv.weights, { facets: 10 });
    }
  } else if (site === 'nipple') {
    const np = anchors.nipple[side];
    anchorV = np.anchorV;
    if (!spec.overClothes && isCoveredByGarment(character, np.position, np.normal, (n) => n === 'top' || n === 'inner')) {
      return;
    }
    const { axX } = orthoBasis(np.normal, [0, 1, 0]); // horizontal tangent across pectoral apex
    const center = addScaled3(np.position, np.normal, 0.0016 * s);
    if (spec.style === 'ring' || spec.style === 'captive') {
      const rR = 0.0056 * s;
      const cR = [center[0], center[1] - rR * 0.85, center[2] + np.normal[2] * 0.0008 * s];
      const pts = [];
      for (let j = 0; j < 22; j++) {
        const a = (TAU * j) / 22;
        pts.push(add3(cR, add3(scale3(axX, Math.sin(a) * rR), [0, Math.cos(a) * rR, 0])));
      }
      addTube(layers.metal, pts, { rN: 0.00072 * s, radialSegs: 8, closed: true, color: metal.color, weights: np.weights });
      addSphere(layers.metal, [cR[0], cR[1] - rR, cR[2]], 0.0016 * s, 10, 8, metal.color, np.weights);
    } else {
      const halfSpan = 0.0068 * s;
      const pA = addScaled3(center, axX, -halfSpan);
      const pB = addScaled3(center, axX, halfSpan);
      addTube(layers.metal, [pA, pB], { rN: 0.00076 * s, radialSegs: 8, color: metal.color, weights: np.weights });
      addSphere(layers.metal, pA, 0.0021 * s, 12, 10, metal.color, np.weights, np.normal);
      addSphere(layers.metal, pB, 0.0021 * s, 12, 10, metal.color, np.weights, np.normal);
    }
  }

  const meta = { id: spec.id, category: 'piercing', type: 'piercing', site, side, anchorV, isFacial, conformal: false };
  layers.metal.recordPiece({ ...meta, vStart: vStartM, vEnd: layers.metal.count });
  layers.gem.recordPiece({ ...meta, vStart: vStartG, vEnd: layers.gem.count });
}

// ---------------------------------------------------------------------------
// Input Spec Normalization
// ---------------------------------------------------------------------------

const BILATERAL_SITES = new Set(['earlobe', 'upper_lobe', 'helix', 'tragus', 'industrial', 'nostril', 'eyebrow', 'lip', 'side_lip', 'monroe', 'madonna', 'nipple']);
const SITE_ALIASES = Object.freeze({
  lobe: 'earlobe',
  ear: 'earlobe',
  earlobe: 'earlobe',
  earrings: 'earlobe',
  earring: 'earlobe',
  upper_lobe: 'upper_lobe',
  second_lobe: 'upper_lobe',
  helix: 'helix',
  cartilage: 'helix',
  tragus: 'tragus',
  industrial: 'industrial',
  scaffold: 'industrial',
  nostril: 'nostril',
  nose: 'nostril',
  septum: 'septum',
  bridge: 'bridge',
  eyebrow: 'eyebrow',
  brow: 'eyebrow',
  lip: 'lip',
  side_lip: 'lip',
  snakebite: 'lip',
  snakebites: 'lip',
  labret: 'labret',
  philtrum: 'philtrum',
  medusa: 'philtrum',
  monroe: 'monroe',
  madonna: 'monroe',
  navel: 'navel',
  belly: 'navel',
  belly_button: 'navel',
  umbilicus: 'navel',
  nipple: 'nipple',
  nipples: 'nipple',
});

function normalizeItemList(input, character, nextIdFn) {
  if (!input) return [];
  if (typeof input === 'string') {
    if (input === 'none' || input === 'off') return [];
    if (input === 'auto' || input === 'random') {
      return normalizeItemList(
        generateAdornments(character.params?.seed ?? 7, {
          kind: character.params?.kind,
          sex: character.params?.sex,
          age: character.params?.age,
          theme: character.outfit?.theme ?? 'casual',
        }),
        character,
        nextIdFn,
      );
    }
    const preset = ADORNMENT_PRESETS[input];
    if (!preset) throw new RangeError(`Unknown adornment preset "${input}"`);
    return normalizeItemList(preset, character, nextIdFn);
  }
  if (input === true) return normalizeItemList('auto', character, nextIdFn);

  if (Array.isArray(input)) {
    return input.flatMap((x) => normalizeItemList(x, character, nextIdFn));
  }

  if (typeof input !== 'object') return [];

  // Structured container `{ watch, jewellery / jewelry, piercings, preset }`
  const hasGroupKeys = 'watch' in input || 'jewellery' in input || 'jewelry' in input || 'piercings' in input || 'preset' in input;
  if (hasGroupKeys && !input.category && !input.type && !input.site) {
    const out = [];
    if (input.preset) out.push(...normalizeItemList(input.preset, character, nextIdFn));
    if (input.watch && input.watch !== 'none' && input.watch?.type !== 'none') {
      const wSpec = typeof input.watch === 'string' ? { style: input.watch } : input.watch === true ? {} : input.watch;
      out.push({ id: wSpec.id ?? `adn_${nextIdFn()}`, ...wSpec, category: 'watch', type: 'watch' });
    }
    const jRaw = input.jewellery ?? input.jewelry;
    if (Array.isArray(jRaw)) {
      for (const j of jRaw) out.push(...normalizeItemList({ category: 'jewellery', ...j }, character, nextIdFn));
    } else if (jRaw && typeof jRaw === 'object') {
      for (const [k, val] of Object.entries(jRaw)) {
        if (!val || val === 'none') continue;
        const arr = Array.isArray(val) ? val : [val];
        for (const entry of arr) {
          const obj = typeof entry === 'string' ? { style: entry } : entry === true ? {} : entry;
          out.push(...normalizeItemList({ category: 'jewellery', type: k.replace(/s$/, '') === 'earring' ? 'earrings' : k.replace(/s$/, ''), ...obj }, character, nextIdFn));
        }
      }
    }
    const pRaw = input.piercings;
    if (Array.isArray(pRaw)) {
      for (const p of pRaw) out.push(...normalizeItemList({ category: 'piercing', ...p }, character, nextIdFn));
    } else if (pRaw && typeof pRaw === 'object') {
      for (const [k, val] of Object.entries(pRaw)) {
        if (!val || val === 'none') continue;
        const arr = Array.isArray(val) ? val : [val];
        for (const entry of arr) {
          const obj = typeof entry === 'string' ? { style: entry } : entry === true ? {} : entry;
          out.push(...normalizeItemList({ category: 'piercing', site: k, ...obj }, character, nextIdFn));
        }
      }
    }
    return out;
  }

  // Single item normalization
  const rawType = String(input.type ?? '').trim().toLowerCase();
  const rawCat = String(input.category ?? '').trim().toLowerCase();
  const rawSite = input.site ? String(input.site).trim().toLowerCase().replace(/[\s-]+/g, '_') : '';

  if (rawCat === 'watch' || rawType === 'watch' || WATCH_STYLES.includes(rawType)) {
    const style = WATCH_STYLES.includes(rawType) ? rawType : (input.style ?? 'classic');
    return [{ id: input.id ?? `adn_${nextIdFn()}`, ...input, category: 'watch', type: 'watch', style }];
  }

  if (rawCat === 'piercing' || rawType === 'piercing' || rawSite || SITE_ALIASES[rawType] || rawType === 'earrings' || rawType === 'earring') {
    const siteKey = SITE_ALIASES[rawSite] ?? SITE_ALIASES[rawType] ?? 'earlobe';
    const defaultSide = siteKey === 'earlobe' && (rawType === 'earrings' || !input.side) ? 'both' : (input.side ?? 'left');
    return [{
      id: input.id ?? `adn_${nextIdFn()}`,
      ...input,
      category: 'piercing',
      type: 'piercing',
      site: siteKey,
      side: BILATERAL_SITES.has(siteKey) ? defaultSide : 'center',
    }];
  }

  const jType = rawType === 'rings' ? 'ring'
    : rawType === 'necklaces' || rawType === 'chain' || rawType === 'pendant' || rawType === 'choker' || rawType === 'pearls' ? 'necklace'
      : rawType === 'bracelets' || rawType === 'bangle' || rawType === 'cuff' ? 'bracelet'
        : rawType === 'anklets' ? 'anklet'
          : (JEWELLERY_TYPES.includes(rawType) ? rawType : 'ring');
  const inferredStyle = !input.style && ['chain', 'pendant', 'choker', 'pearls', 'bangle', 'cuff'].includes(rawType) ? rawType : input.style;

  return [{
    id: input.id ?? `adn_${nextIdFn()}`,
    ...input,
    category: 'jewellery',
    type: jType,
    ...(inferredStyle ? { style: inferredStyle } : {}),
  }];
}

// ---------------------------------------------------------------------------
// Live Per-Character Adornment Controller (`character.adornments`)
// ---------------------------------------------------------------------------

/**
 * Create a live jewellery, watch & piercing controller attached to a `human-body` character.
 */
export function createAdornmentController(people, character) {
  character._peopleRef = people;
  if (!character.handData) {
    character.handData = measureHands(character.rest.positions, people.faces, people.rig, character.rest.joints);
  }

  let nextId = 1;
  const allocId = () => nextId++;
  let items = [];
  let builtMeshes = [];
  let ownedTextures = [];
  let activeWatchRuntime = null;
  let innerCavityMask = null;
  let correctiveMap = null; // lazy 3-nearest skin-vertex index/weight map for conformal necklaces

  function disposeBuilt() {
    restoreGarmentsBeforeAdornments(character);
    for (const m of builtMeshes) {
      m.removeFromParent();
      m.geometry?.dispose();
      for (const mat of [].concat(m.material ?? [])) mat.dispose();
    }
    for (const t of ownedTextures) t.dispose();
    builtMeshes = [];
    ownedTextures = [];
    activeWatchRuntime = null;
    correctiveMap = null;
    character.adornmentMeshes = builtMeshes;
  }

  function rebuild() {
    disposeBuilt();
    if (!items.length) return;

    if (!innerCavityMask) {
      innerCavityMask = computeInnerCavityMask(character.rest.positions, people.faces, people.paint, people.rig);
    }

    const layers = {
      metal: createLayerBuilder('adornmentsMetal'),
      gem: createLayerBuilder('adornmentsGem'),
      strap: createLayerBuilder('watchStrap'),
      dial: createLayerBuilder('watchDial'),
      crystal: createLayerBuilder('watchCrystal'),
    };

    const earCache = {};
    let faceBodyAnchors = null;
    const ensureAnchors = () => (faceBodyAnchors ??= measureBodyAndFaceAnchors(people, character, innerCavityMask));

    // Track wrist occupancy so bracelets on the same wrist as a watch stack cleanly upstream
    const wristCount = { left: 0, right: 0 };
    for (const it of items) {
      if (it.category === 'watch') {
        const wSide = it.side === 'right' ? 'right' : 'left';
        wristCount[wSide]++;
        activeWatchRuntime = buildWristwatch(layers, people, character, it);
      }
    }

    for (const it of items) {
      if (it.category === 'watch') continue;
      if (it.category === 'jewellery') {
        if (it.type === 'ring') {
          if (it.side === 'both') {
            buildFingerRing(layers, people, character, { ...it, side: 'left' });
            buildFingerRing(layers, people, character, { ...it, side: 'right' });
          } else {
            buildFingerRing(layers, people, character, it);
          }
        } else if (it.type === 'necklace') {
          buildNecklace(layers, people, character, it);
        } else if (it.type === 'bracelet') {
          const bSide = it.side === 'left' ? 'left' : 'right';
          const offset = wristCount[bSide] > 0 ? 0.019 * wristCount[bSide] : 0;
          wristCount[bSide]++;
          buildBraceletOrAnklet(layers, people, character, { ...it, side: bSide }, false, offset);
        } else if (it.type === 'anklet') {
          if (it.side === 'both') {
            buildBraceletOrAnklet(layers, people, character, { ...it, side: 'left' }, true, 0);
            buildBraceletOrAnklet(layers, people, character, { ...it, side: 'right' }, true, 0);
          } else {
            buildBraceletOrAnklet(layers, people, character, it, true, 0);
          }
        } else if (it.type === 'earrings') {
          const anchors = ensureAnchors();
          const sides = it.side === 'left' ? ['left'] : it.side === 'right' ? ['right'] : ['left', 'right'];
          for (const s of sides) buildOnePiercing(layers, earCache, anchors, character, { ...it, site: 'earlobe' }, s);
        }
      } else if (it.category === 'piercing') {
        const anchors = ensureAnchors();
        const sides = BILATERAL_SITES.has(it.site)
          ? (it.side === 'both' ? ['left', 'right'] : [it.side === 'right' ? 'right' : 'left'])
          : ['center'];
        for (const s of sides) buildOnePiercing(layers, earCache, anchors, character, it, s);
      }
    }

    // Materialize non-empty layers into SkinnedMeshes bound to character.skeleton
    const addMesh = (builder, material, { castShadow = false, renderOrder = 0 } = {}) => {
      const g = builder.buildGeometry();
      if (!g) {
        material.dispose();
        return null;
      }
      const mesh = skinned(g, material, character.skeleton, builder.name);
      mesh.castShadow = castShadow;
      mesh.receiveShadow = true;
      mesh.frustumCulled = false;
      if (renderOrder) mesh.renderOrder = renderOrder;
      character.rig.add(mesh);
      builtMeshes.push(mesh);
      return mesh;
    };

    const metalMesh = addMesh(layers.metal, new THREE.MeshPhysicalMaterial({
      vertexColors: true,
      metalness: 1.0,
      roughness: 0.18,
      clearcoat: 0.18,
      clearcoatRoughness: 0.16,
      envMapIntensity: 1.25,
      name: 'adornmentsMetal',
    }), { castShadow: true });

    addMesh(layers.gem, new THREE.MeshPhysicalMaterial({
      vertexColors: true,
      metalness: 0.0,
      roughness: 0.08,
      ior: 2.15,
      specularIntensity: 1.0,
      clearcoat: 1.0,
      clearcoatRoughness: 0.05,
      envMapIntensity: 1.45,
      name: 'adornmentsGem',
    }));

    addMesh(layers.strap, new THREE.MeshPhysicalMaterial({
      vertexColors: true,
      metalness: 0.0,
      roughness: 0.54,
      clearcoat: 0.12,
      clearcoatRoughness: 0.45,
      name: 'watchStrap',
    }), { castShadow: true });

    if (layers.dial.count > 0 && activeWatchRuntime) {
      const dialTex = createWatchDialTexture({
        style: activeWatchRuntime.dialStyle,
        dialColor: activeWatchRuntime.dialColor,
        metalColor: activeWatchRuntime.metalColor,
      });
      ownedTextures.push(dialTex);
      const isSmart = activeWatchRuntime.dialStyle === 'smart';
      addMesh(layers.dial, new THREE.MeshPhysicalMaterial({
        map: dialTex,
        roughness: isSmart ? 0.10 : 0.34,
        metalness: isSmart ? 0.0 : 0.32,
        clearcoat: isSmart ? 0.9 : 0.25,
        emissive: isSmart ? new THREE.Color(0xffffff) : new THREE.Color(0x000000),
        emissiveMap: isSmart ? dialTex : null,
        emissiveIntensity: isSmart ? 0.42 : 0.0,
        name: 'watchDial',
      }));
    }

    addMesh(layers.crystal, new THREE.MeshPhysicalMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.20,
      roughness: 0.04,
      metalness: 0.0,
      ior: 1.77,
      specularIntensity: 1.0,
      clearcoat: 1.0,
      clearcoatRoughness: 0.03,
      depthWrite: false,
      name: 'watchCrystal',
    }), { renderOrder: 3 });

    if (metalMesh && activeWatchRuntime?.handControl) {
      activeWatchRuntime.metalGeometry = metalMesh.geometry;
      rotateWatchHandsInPlace(metalMesh.geometry, activeWatchRuntime.handControl, activeWatchRuntime.time);
    }

    character.adornmentMeshes = builtMeshes;
  }

  /** Build lazy skin-shift lookup for `bendCharacter` (pose correctives). */
  function ensureCorrectiveMap(usedVertices, P0) {
    if (correctiveMap) return correctiveMap;
    const cell = 0.03;
    const key = (x, y, z) => (Math.floor(x / cell) + 200) * 1e6 + (Math.floor(y / cell) + 200) * 1e3 + Math.floor(z / cell) + 200;
    const grid = new Map();
    for (const v of usedVertices) {
      const k = key(P0[v * 3], P0[v * 3 + 1], P0[v * 3 + 2]);
      if (!grid.has(k)) grid.set(k, []);
      grid.get(k).push(v);
    }

    correctiveMap = builtMeshes.map((mesh) => {
      const g = mesh.geometry;
      const basePos = g.userData.basePos;
      const pieces = g.userData.pieces ?? [];
      const conformalEntries = [];
      const rigidPieces = [];

      for (const pc of pieces) {
        if (pc.conformal) {
          const count = pc.vEnd - pc.vStart;
          const from = new Int32Array(count * 3);
          const share = new Float32Array(count * 3);
          for (let i = 0; i < count; i++) {
            const vi = pc.vStart + i;
            const x = basePos[vi * 3], y = basePos[vi * 3 + 1], z = basePos[vi * 3 + 2];
            const best = [[1, 0], [1, 0], [1, 0]];
            for (let a = -1; a < 2; a++) for (let b = -1; b < 2; b++) for (let c = -1; c < 2; c++) {
              for (const v of grid.get(key(x + a * cell, y + b * cell, z + c * cell)) ?? []) {
                const d = (P0[v * 3] - x) ** 2 + (P0[v * 3 + 1] - y) ** 2 + (P0[v * 3 + 2] - z) ** 2;
                if (d < best[2][0]) { best[2] = [d, v]; best.sort((q, r) => q[0] - r[0]); }
              }
            }
            const loose = clamp(1.6 - Math.sqrt(best[0][0]) / 0.03, 0, 1);
            const w = best.map(([d]) => (d < 1 ? 1 / (d + 1e-6) : 0));
            const sum = w[0] + w[1] + w[2] || 1;
            for (let k = 0; k < 3; k++) {
              from[i * 3 + k] = best[k][1];
              share[i * 3 + k] = (loose * w[k]) / sum;
            }
          }
          conformalEntries.push({ vStart: pc.vStart, vEnd: pc.vEnd, from, share });
        } else if (pc.anchorV >= 0 && !pc.isFacial) {
          rigidPieces.push(pc);
        }
      }
      return { mesh, pos: g.getAttribute('position'), basePos, conformalEntries, rigidPieces };
    });
    return correctiveMap;
  }

  const controller = {
    get count() { return items.length; },
    get meshes() { return builtMeshes; },
    list() { return items.map((x) => ({ ...x })); },

    /** Replace all active adornments with `spec` (object, array, or preset name). */
    set(spec) {
      items = normalizeItemList(spec, character, allocId);
      rebuild();
      return controller.list();
    },

    /** Append one or more jewellery, watch, or piercing specs. Replaces existing watch if a new watch is added on the same wrist. */
    add(spec) {
      const added = normalizeItemList(spec, character, allocId);
      for (const a of added) {
        if (a.category === 'watch') {
          const wSide = a.side === 'right' ? 'right' : 'left';
          items = items.filter((x) => !(x.category === 'watch' && (x.side ?? 'left') === wSide));
        }
        items.push(a);
      }
      if (added.length) rebuild();
      return added.length === 1 ? added[0].id : added.map((a) => a.id);
    },

    /** Remove an item by `id` or predicate function. */
    remove(idOrPred) {
      const before = items.length;
      items = typeof idOrPred === 'function'
        ? items.filter((x) => !idOrPred(x))
        : items.filter((x) => x.id !== idOrPred);
      if (items.length !== before) rebuild();
      return items.length !== before;
    },

    clear() {
      items = [];
      disposeBuilt();
    },

    applyPreset(presetName, { clear = true } = {}) {
      const preset = ADORNMENT_PRESETS[presetName];
      if (!preset) throw new RangeError(`Unknown adornment preset "${presetName}"`);
      if (clear) return controller.set(preset);
      return controller.add(preset);
    },

    /** Re-drape necklaces, re-tuck sleeves, and update garment occlusion after `wear()` changes clothes. */
    refit() {
      if (items.length) rebuild();
    },

    /** Live-update the 3D hour, minute, and second hands on the character's analog wristwatch. */
    setWatchTime(time) {
      const parsed = parseWatchTime(time);
      for (const it of items) if (it.category === 'watch') it.time = parsed;
      if (activeWatchRuntime?.handControl && activeWatchRuntime.metalGeometry) {
        activeWatchRuntime.time = parsed;
        rotateWatchHandsInPlace(activeWatchRuntime.metalGeometry, activeWatchRuntime.handControl, parsed);
        // Refresh basePos snapshot for watch hands so expression/corrective resets preserve the new time
        const bp = activeWatchRuntime.metalGeometry.userData.basePos;
        const pArr = activeWatchRuntime.metalGeometry.getAttribute('position').array;
        const bn = activeWatchRuntime.metalGeometry.userData.baseNrm;
        const nArr = activeWatchRuntime.metalGeometry.getAttribute('normal').array;
        for (const h of activeWatchRuntime.handControl.hands) {
          bp.set(pArr.subarray(h.vStart * 3, h.vEnd * 3), h.vStart * 3);
          bn.set(nArr.subarray(h.vStart * 3, h.vEnd * 3), h.vStart * 3);
        }
        return true;
      }
      return false;
    },

    /** Move conformal chains & body-anchored piercings with `bendCharacter` pose correctives. */
    syncCorrectives(before, P0, usedVertices) {
      if (!builtMeshes.length) return;
      const map = ensureCorrectiveMap(usedVertices, P0);
      for (const { pos, basePos, conformalEntries, rigidPieces } of map) {
        if (!conformalEntries.length && !rigidPieces.length) continue;
        const A = pos.array;
        for (const { vStart, vEnd, from, share } of conformalEntries) {
          for (let i = 0; i < vEnd - vStart; i++) {
            const vo = (vStart + i) * 3;
            let dx = 0, dy = 0, dz = 0;
            for (let k = 0; k < 3; k++) {
              const sv = from[i * 3 + k] * 3, w = share[i * 3 + k];
              if (!w) continue;
              dx += w * (before[sv] - P0[sv]);
              dy += w * (before[sv + 1] - P0[sv + 1]);
              dz += w * (before[sv + 2] - P0[sv + 2]);
            }
            A[vo] = basePos[vo] + dx;
            A[vo + 1] = basePos[vo + 1] + dy;
            A[vo + 2] = basePos[vo + 2] + dz;
          }
        }
        for (const pc of rigidPieces) {
          const sv = pc.anchorV * 3;
          const dx = before[sv] - P0[sv], dy = before[sv + 1] - P0[sv + 1], dz = before[sv + 2] - P0[sv + 2];
          for (let v = pc.vStart; v < pc.vEnd; v++) {
            const vo = v * 3;
            A[vo] = basePos[vo] + dx;
            A[vo + 1] = basePos[vo + 1] + dy;
            A[vo + 2] = basePos[vo + 2] + dz;
          }
        }
        pos.needsUpdate = true;
      }
    },

    /** Move rigid facial piercings (brow, nostril, septum, lip, labret, philtrum, monroe) in lockstep with FACS expressions. */
    syncExpression(exprPositions, baseRestPositions) {
      if (!builtMeshes.length || !exprPositions || !baseRestPositions) return;
      for (const mesh of builtMeshes) {
        const g = mesh.geometry;
        const basePos = g.userData.basePos;
        const pieces = g.userData.pieces ?? [];
        const pos = g.getAttribute('position');
        const A = pos.array;
        let moved = false;
        for (const pc of pieces) {
          if (!pc.isFacial || pc.anchorV < 0) continue;
          const sv = pc.anchorV * 3;
          const dx = exprPositions[sv] - baseRestPositions[sv];
          const dy = exprPositions[sv + 1] - baseRestPositions[sv + 1];
          const dz = exprPositions[sv + 2] - baseRestPositions[sv + 2];
          for (let v = pc.vStart; v < pc.vEnd; v++) {
            const vo = v * 3;
            A[vo] = basePos[vo] + dx;
            A[vo + 1] = basePos[vo + 1] + dy;
            A[vo + 2] = basePos[vo + 2] + dz;
          }
          moved = true;
        }
        if (moved) pos.needsUpdate = true;
      }
    },

    /** Restore unshifted rest positions (when `bend.off()` or neutral expression is restored). */
    resetRest() {
      for (const mesh of builtMeshes) {
        const g = mesh.geometry;
        if (g.userData?.basePos) {
          const pos = g.getAttribute('position');
          pos.array.set(g.userData.basePos);
          pos.needsUpdate = true;
        }
      }
    },

    serialize() {
      return items.map((x) => structuredClone(x));
    },

    restore(serialized) {
      items = Array.isArray(serialized) ? normalizeItemList(serialized, character, allocId) : [];
      rebuild();
    },

    dispose() {
      items = [];
      disposeBuilt();
    },
  };

  return controller;
}
