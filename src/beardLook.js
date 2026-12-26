// Procedural realistic 3D facial hair subsystem for adult human-body characters.
//
// Supports 10 canonical beard styles (clean-shaven, 5 o'clock shadow, stubble, short boxed,
// moustache, goatee, Van Dyke, mutton chops, full, and long) and 10 independently composable
// moustache styles (none, shadow, stubble, natural, chevron, pencil, handlebar, walrus,
// horseshoe, and english), including beardstaches (e.g. stubble + chevron). Features per-region
// anatomical density fields, strict exterior-surface follicle filtering (zero oral-cavity, lip,
// nostril, or eye leakage), spherical head + cylindrical neck/collar collision draping, dermal
// 5-o'clock follicle root shadow painting, procedural androgenic fiber clump atlas,
// Marschner/Kajiya-Kay anisotropic strand shading, age-coupled salt-and-pepper greying, and
// live FACS jaw/lip/smile expression lockstep.

import * as THREE from 'three';
import { BONE } from './vendor/bases.js';
import {
  clamp, computeNormals, noise3, rng, smoothstep, writeSkin,
} from './vendor/geometry.js';
import { HAIR_MAP_GLSL } from './hairLook.js';
import { calmHair } from './vendor/hairline.js';
import { skinned } from './vendor/meshUtils.js';

const gauss = (x, s) => Math.exp(-0.5 * (x / s) ** 2);
const mix = (a, b, t) => a + (b - a) * t;
const len3 = (a) => Math.hypot(a[0], a[1], a[2]) || 1e-9;
const unit = (a) => { const l = len3(a); return [a[0] / l, a[1] / l, a[2] / l]; };
const cross = (a, b) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const add = (a, b, s = 1) => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s];
const flat = (a, n) => add(a, n, -dot(a, n));

// ---------------------------------------------------------------------------
// 1. Style Taxonomy & Configuration
// ---------------------------------------------------------------------------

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

export const BEARD_STYLES = {
  none: {
    label: BEARDS.none,
    enabled: false,
    hasCards: false,
    shadowGain: 0,
  },
  shadow: {
    label: BEARDS.shadow,
    enabled: true,
    hasCards: false,
    shadowGain: 0.72,
    cheekLineDefault: 0,
    neckLineDrop: -0.004,
    zones: { moustache: true, soulPatch: true, connectors: true, chin: true, cheekJaw: true, sideburn: true },
  },
  stubble: {
    label: BEARDS.stubble,
    enabled: true,
    hasCards: true,
    isStubble: true,
    shadowGain: 0.84,
    cheekLineDefault: -0.08,
    neckLineDrop: -0.003,
    mainCount: 3400,
    fineCount: 0,
    flyCount: 0,
    strayCount: 160,
    rows: 2,
    len: { moustache: 0.0022, soulPatch: 0.0023, connector: 0.0021, chin: 0.0028, jaw: 0.0024, cheek: 0.0020, sideburn: 0.0020 },
    vol: 0.0005,
    zones: { moustache: true, soulPatch: true, connectors: true, chin: true, cheekJaw: true, sideburn: true },
  },
  short: {
    label: BEARDS.short,
    enabled: true,
    hasCards: true,
    shadowGain: 0.94,
    cheekLineDefault: -0.2,
    neckLineDrop: -0.002,
    guides: 72,
    mainCount: 3600,
    moustacheCount: 440,
    soulPatchCount: 190,
    fineCount: 740,
    flyCount: 110,
    strayCount: 85,
    rows: 5,
    len: { moustache: 0.0092, soulPatch: 0.0115, connector: 0.011, chin: 0.016, jaw: 0.0145, cheek: 0.0110, sideburn: 0.0085 },
    width: 0.0030,
    vol: 0.0034,
    zones: { moustache: true, soulPatch: true, connectors: true, chin: true, cheekJaw: true, sideburn: true },
  },
  moustache: {
    label: BEARDS.moustache,
    enabled: true,
    hasCards: true,
    shadowGain: 0.82,
    cheekLineDefault: 0,
    neckLineDrop: 0,
    guides: 34,
    mainCount: 0,
    moustacheCount: 820,
    soulPatchCount: 0,
    fineCount: 260,
    flyCount: 65,
    strayCount: 40,
    rows: 6,
    len: { moustache: 0.0115, soulPatch: 0, connector: 0, chin: 0, jaw: 0, cheek: 0, sideburn: 0 },
    width: 0.0022,
    vol: 0.0026,
    zones: { moustache: true, soulPatch: false, connectors: false, chin: false, cheekJaw: false, sideburn: false },
  },
  goatee: {
    label: BEARDS.goatee,
    enabled: true,
    hasCards: true,
    shadowGain: 0.92,
    cheekLineDefault: 0,
    neckLineDrop: -0.006,
    guides: 48,
    mainCount: 1100,
    moustacheCount: 540,
    soulPatchCount: 180,
    fineCount: 460,
    flyCount: 100,
    strayCount: 55,
    rows: 6,
    len: { moustache: 0.0105, soulPatch: 0.013, connector: 0.012, chin: 0.022, jaw: 0.014, cheek: 0, sideburn: 0 },
    width: 0.0026,
    vol: 0.0038,
    zones: { moustache: true, soulPatch: true, connectors: true, chin: true, cheekJaw: false, sideburn: false },
  },
  vanDyke: {
    label: BEARDS.vanDyke,
    enabled: true,
    hasCards: true,
    shadowGain: 0.90,
    cheekLineDefault: 0,
    neckLineDrop: -0.007,
    guides: 44,
    mainCount: 1050,
    moustacheCount: 580,
    soulPatchCount: 200,
    fineCount: 440,
    flyCount: 90,
    strayCount: 50,
    rows: 7,
    len: { moustache: 0.0125, soulPatch: 0.014, connector: 0, chin: 0.026, jaw: 0, cheek: 0, sideburn: 0 },
    width: 0.0025,
    vol: 0.0040,
    zones: { moustache: true, soulPatch: true, connectors: false, chin: true, cheekJaw: false, sideburn: false },
  },
  mutton: {
    label: BEARDS.mutton,
    enabled: true,
    hasCards: true,
    shadowGain: 0.92,
    cheekLineDefault: 0.05,
    neckLineDrop: 0.002,
    guides: 58,
    mainCount: 1950,
    moustacheCount: 480,
    soulPatchCount: 0,
    fineCount: 620,
    flyCount: 130,
    strayCount: 150,
    rows: 6,
    len: { moustache: 0.010, soulPatch: 0, connector: 0, chin: 0, jaw: 0.022, cheek: 0.016, sideburn: 0.013 },
    width: 0.0030,
    vol: 0.0045,
    zones: { moustache: true, soulPatch: false, connectors: false, chin: false, cheekJaw: true, sideburn: true },
  },
  full: {
    label: BEARDS.full,
    enabled: true,
    hasCards: true,
    shadowGain: 1.0,
    cheekLineDefault: 0,
    neckLineDrop: 0.008,
    guides: 88,
    mainCount: 3150,
    moustacheCount: 600,
    soulPatchCount: 200,
    fineCount: 920,
    flyCount: 170,
    strayCount: 110,
    rows: 7,
    len: { moustache: 0.012, soulPatch: 0.0155, connector: 0.017, chin: 0.029, jaw: 0.025, cheek: 0.017, sideburn: 0.011 },
    width: 0.0033,
    vol: 0.0052,
    zones: { moustache: true, soulPatch: true, connectors: true, chin: true, cheekJaw: true, sideburn: true },
  },
  long: {
    label: BEARDS.long,
    enabled: true,
    hasCards: true,
    shadowGain: 1.04,
    cheekLineDefault: 0.06,
    neckLineDrop: 0.014,
    guides: 104,
    mainCount: 3400,
    moustacheCount: 720,
    soulPatchCount: 220,
    fineCount: 1100,
    flyCount: 260,
    strayCount: 210,
    rows: 10,
    len: { moustache: 0.018, soulPatch: 0.024, connector: 0.028, chin: 0.112, jaw: 0.082, cheek: 0.038, sideburn: 0.017 },
    width: 0.0036,
    vol: 0.0082,
    zones: { moustache: true, soulPatch: true, connectors: true, chin: true, cheekJaw: true, sideburn: true },
  },
};

export const MOUSTACHES = {
  none: 'None',
  shadow: "5 o'clock shadow",
  stubble: 'Stubble',
  natural: 'Natural moustache',
  chevron: 'Chevron',
  pencil: 'Pencil',
  handlebar: 'Handlebar',
  walrus: 'Walrus',
  horseshoe: 'Horseshoe',
  english: 'English',
};

export const MOUSTACHE_STYLES = {
  none: {
    style: 'none',
    label: MOUSTACHES.none,
    enabled: false,
    hasCards: false,
    shadowGain: 0,
  },
  shadow: {
    style: 'shadow',
    label: MOUSTACHES.shadow,
    enabled: true,
    hasCards: false,
    shadowGain: 0.76,
    latSpan: 1.12,
    philtrumDip: 0.24,
  },
  stubble: {
    style: 'stubble',
    label: MOUSTACHES.stubble,
    enabled: true,
    hasCards: true,
    isStubble: true,
    shadowGain: 0.86,
    count: 980,
    fineCount: 0,
    flyCount: 0,
    rows: 2,
    width: 0.0017,
    vol: 0.0005,
    len: 0.0023,
    latSpan: 1.12,
    philtrumDip: 0.28,
    trimOverhang: 0.0006,
    trimClean: 0.72,
    sweep: 0.60,
  },
  natural: {
    style: 'natural',
    label: MOUSTACHES.natural,
    enabled: true,
    hasCards: true,
    shadowGain: 0.86,
    count: 960,
    fineCount: 320,
    flyCount: 50,
    rows: 7,
    width: 0.0021,
    vol: 0.0030,
    len: 0.0115,
    latSpan: 1.08,
    philtrumDip: 0.14,
    trimOverhang: 0.0010,
    trimClean: 0.70,
    sweep: 0.66,
    wingDrop: 0.0018,
  },
  chevron: {
    style: 'chevron',
    label: MOUSTACHES.chevron,
    enabled: true,
    hasCards: true,
    shadowGain: 0.94,
    count: 1320,
    fineCount: 380,
    flyCount: 40,
    rows: 7,
    width: 0.0023,
    vol: 0.0044,
    len: 0.0135,
    latSpan: 1.12,
    philtrumDip: 0.04,
    trimOverhang: 0.0022,
    trimClean: 0.90,
    sweep: 0.32,
    wingDrop: 0.0042,
  },
  pencil: {
    style: 'pencil',
    label: MOUSTACHES.pencil,
    enabled: true,
    hasCards: true,
    shadowGain: 0.80,
    count: 680,
    fineCount: 220,
    flyCount: 20,
    rows: 5,
    width: 0.0016,
    vol: 0.0018,
    len: 0.0068,
    latSpan: 1.06,
    bandBottomOffset: 0.0012,
    bandHeight: 0.0044,
    philtrumGap: 0.0013,
    trimOverhang: -0.0006,
    trimClean: 0.94,
    sweep: 0.76,
  },
  handlebar: {
    style: 'handlebar',
    label: MOUSTACHES.handlebar,
    enabled: true,
    hasCards: true,
    shadowGain: 0.90,
    count: 1280,
    fineCount: 360,
    flyCount: 45,
    rows: 12,
    width: 0.0022,
    vol: 0.0038,
    len: 0.0155,
    latSpan: 1.12,
    philtrumDip: 0.12,
    trimOverhang: 0.0014,
    trimClean: 0.62,
    sweep: 0.86,
    wingDrop: 0,
    waxCurl: 1.0,
    wingReach: 0.018,
    curlHeight: 0.010,
  },
  walrus: {
    style: 'walrus',
    label: MOUSTACHES.walrus,
    enabled: true,
    hasCards: true,
    shadowGain: 0.96,
    count: 1480,
    fineCount: 440,
    flyCount: 80,
    rows: 10,
    width: 0.0026,
    vol: 0.0022,
    len: 0.0225,
    latSpan: 1.18,
    philtrumDip: 0.04,
    trimOverhang: 0.0085,
    trimClean: 0.52,
    sweep: 0.20,
    wingDrop: 0.0075,
  },
  horseshoe: {
    style: 'horseshoe',
    label: MOUSTACHES.horseshoe,
    enabled: true,
    hasCards: true,
    shadowGain: 0.92,
    count: 1460,
    fineCount: 420,
    flyCount: 60,
    rows: 8,
    width: 0.0024,
    vol: 0.0038,
    len: 0.0135,
    latSpan: 1.16,
    philtrumDip: 0.16,
    trimOverhang: 0.0016,
    trimClean: 0.78,
    sweep: 0.36,
    pipes: true,
  },
  english: {
    style: 'english',
    label: MOUSTACHES.english,
    enabled: true,
    hasCards: true,
    shadowGain: 0.84,
    count: 1080,
    fineCount: 300,
    flyCount: 30,
    rows: 11,
    width: 0.0019,
    vol: 0.0028,
    len: 0.0145,
    latSpan: 1.08,
    bandHeight: 0.0072,
    philtrumGap: 0.0011,
    trimOverhang: 0.0004,
    trimClean: 0.84,
    sweep: 0.96,
    waxPoint: 1.0,
    wingReach: 0.022,
    tipLift: 0.0035,
  },
};

const MOUSTACHE_ALIASES = {
  '': 'none',
  none: 'none',
  clean: 'none',
  cleanshaven: 'none',
  'clean-shaven': 'none',
  clean_shaven: 'none',
  shadow: 'shadow',
  '5oclock': 'shadow',
  '5-oclock': 'shadow',
  five_oclock: 'shadow',
  fiveoclock: 'shadow',
  stubble: 'stubble',
  natural: 'natural',
  classic: 'natural',
  moustache: 'natural',
  mustache: 'natural',
  chevron: 'chevron',
  pencil: 'pencil',
  handlebar: 'handlebar',
  walrus: 'walrus',
  horseshoe: 'horseshoe',
  biker: 'horseshoe',
  fumanchu: 'horseshoe',
  fu_manchu: 'horseshoe',
  'fu-manchu': 'horseshoe',
  english: 'english',
  imperial: 'english',
};

const MOUSTACHE_ONLY_STYLES = new Set(['chevron', 'pencil', 'handlebar', 'walrus', 'horseshoe', 'english']);

function resolveMoustacheStyleName(raw) {
  if (raw === false || raw === null || raw === undefined) return 'none';
  if (raw === true) return 'natural';
  const s = String(raw).trim();
  if (!s) return 'none';
  if (MOUSTACHE_STYLES[s]) return s;
  const key = s.toLowerCase();
  if (MOUSTACHE_ALIASES[key]) return MOUSTACHE_ALIASES[key];
  return 'none';
}

const STYLE_ALIASES = {
  '': 'none',
  none: 'none',
  clean: 'none',
  cleanshaven: 'none',
  'clean-shaven': 'none',
  clean_shaven: 'none',
  shadow: 'shadow',
  '5oclock': 'shadow',
  '5-oclock': 'shadow',
  five_oclock: 'shadow',
  fiveoclock: 'shadow',
  stubble: 'stubble',
  short: 'short',
  boxed: 'short',
  trimmed: 'short',
  moustache: 'moustache',
  mustache: 'moustache',
  goatee: 'goatee',
  vandyke: 'vanDyke',
  van_dyke: 'vanDyke',
  'van-dyke': 'vanDyke',
  mutton: 'mutton',
  muttonchops: 'mutton',
  'mutton-chops': 'mutton',
  mutton_chops: 'mutton',
  sideburns: 'mutton',
  chops: 'mutton',
  full: 'full',
  long: 'long',
  heavy: 'long',
  yeard: 'long',
};

function resolveStyleName(raw) {
  if (raw === false || raw === null || raw === undefined) return 'none';
  if (raw === true) return 'full';
  const s = String(raw).trim();
  if (!s) return 'none';
  if (BEARD_STYLES[s]) return s;
  const key = s.toLowerCase();
  if (STYLE_ALIASES[key]) return STYLE_ALIASES[key];
  if (MOUSTACHE_ALIASES[key] && MOUSTACHE_ONLY_STYLES.has(MOUSTACHE_ALIASES[key])) return 'moustache';
  return 'none';
}

function autoCurlFromHairStyle(hairStyle) {
  if (hairStyle === 'afro') return 0.88;
  if (hairStyle === 'curly') return 0.58;
  return 0.18;
}

function autoGreyFromAge(age, colorHex) {
  const c = new THREE.Color(colorHex);
  const lum = 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;
  if (lum > 0.28) return 0; // already grey, silver, or white
  return clamp(smoothstep(38, 72, age) * 0.68, 0, 0.85);
}

/**
 * Normalize an independent moustache spec (string, boolean, number, null, or object).
 * When `raw` is `undefined`/`null`, derives the coupled moustache automatically from `beardCfg`.
 */
export function normalizeMoustache(raw, beardCfg = null, params = {}) {
  const bCfg = beardCfg && typeof beardCfg === 'object' ? beardCfg : null;
  const bStyle = bCfg?.style ?? 'none';
  const bNum = typeof bCfg?.moustache === 'number' && Number.isFinite(bCfg.moustache) ? bCfg.moustache : 1.0;
  const isObj = raw && typeof raw === 'object';
  const isNum = typeof raw === 'number' && Number.isFinite(raw);

  let style;
  let derivedLen = 1.0;
  let derivedDens = 1.0;

  if (raw === undefined || raw === null) {
    if (!bCfg || !bCfg.enabled || bStyle === 'none' || bNum <= 0.001) {
      style = 'none';
    } else if (bStyle === 'shadow') {
      style = 'shadow';
      derivedDens = clamp(bNum * (bCfg.density ?? 1.0), 0.3, 1.8);
    } else if (bStyle === 'stubble') {
      style = 'stubble';
      derivedDens = clamp(bNum * (bCfg.density ?? 1.0), 0.3, 1.8);
    } else {
      style = 'natural';
      derivedLen = (bCfg.length ?? 1.0) * (bStyle === 'long' ? 1.25 : 1.0);
      derivedDens = clamp(bNum * (bCfg.density ?? 1.0), 0.3, 1.8);
    }
  } else if (isNum) {
    const d = clamp(raw, 0, 1.5);
    if (d <= 0.001) style = 'none';
    else if (bStyle === 'shadow') style = 'shadow';
    else if (bStyle === 'stubble') style = 'stubble';
    else style = 'natural';
    derivedDens = d > 0.001 ? d : 1.0;
  } else if (isObj) {
    if (raw.enabled === false) style = 'none';
    else style = resolveMoustacheStyleName(raw.style ?? 'natural');
  } else {
    style = resolveMoustacheStyleName(raw);
  }

  const mSpec = MOUSTACHE_STYLES[style] || MOUSTACHE_STYLES.none;
  const fallbackColor = bCfg?.color || params.hair?.rootColor || params.hair?.color || '#241a14';
  const color = (isObj && raw.color) ? String(raw.color) : fallbackColor;
  const highlights = (isObj && raw.highlights)
    ? String(raw.highlights)
    : (raw === undefined || raw === null ? (bCfg?.highlights ?? null) : null);
  const age = Number.isFinite(params.age) ? params.age : 30;
  const rawGrey = isObj ? (raw.grey ?? raw.gray) : undefined;
  const grey = rawGrey !== undefined && Number.isFinite(Number(rawGrey))
    ? clamp(Number(rawGrey), 0, 1)
    : (bCfg && Number.isFinite(bCfg.grey) && !isObj ? bCfg.grey : autoGreyFromAge(age, color));
  const length = isObj && Number.isFinite(Number(raw.length))
    ? clamp(Number(raw.length), 0.4, 2.2)
    : clamp(derivedLen, 0.4, 2.2);
  const density = isObj && Number.isFinite(Number(raw.density))
    ? clamp(Number(raw.density), 0.3, 1.8)
    : clamp(derivedDens, 0.3, 1.8);
  const rawCurl = isObj ? raw.curl : undefined;
  const curl = rawCurl !== undefined && Number.isFinite(Number(rawCurl))
    ? clamp(Number(rawCurl), 0, 1)
    : (bCfg && Number.isFinite(bCfg.curl) ? bCfg.curl : autoCurlFromHairStyle(params.hair?.style));
  const rawWax = isObj ? raw.wax : undefined;
  const defaultWax = (mSpec.waxCurl || mSpec.waxPoint) ? 1.0 : 0;
  const wax = rawWax !== undefined && Number.isFinite(Number(rawWax))
    ? clamp(Number(rawWax), 0, 1.5)
    : defaultWax;

  return {
    style,
    enabled: style !== 'none',
    color,
    highlights,
    grey,
    length,
    density,
    curl,
    wax,
  };
}

/**
 * Normalize a string, boolean, null, or configuration object into a canonical beard spec.
 * Moustache-only names (e.g. `'chevron'`, `'handlebar'`, `'walrus'`, `'pencil'`, `'english'`)
 * normalize to `style: 'moustache'` with `moustacheConfig` set to that moustache style.
 */
export function normalizeBeard(raw, params = {}) {
  const isObj = raw && typeof raw === 'object';
  let style;
  let impliedMoustache = null;
  if (isObj) {
    if (raw.enabled === false) {
      style = 'none';
    } else {
      const rawStyleStr = raw.style ?? 'full';
      const key = String(rawStyleStr).trim().toLowerCase();
      if (MOUSTACHE_ALIASES[key] && MOUSTACHE_ONLY_STYLES.has(MOUSTACHE_ALIASES[key])) {
        style = 'moustache';
        impliedMoustache = MOUSTACHE_ALIASES[key];
      } else {
        style = resolveStyleName(rawStyleStr);
      }
    }
  } else {
    if (raw && typeof raw !== 'boolean') {
      const key = String(raw).trim().toLowerCase();
      if (MOUSTACHE_ALIASES[key] && MOUSTACHE_ONLY_STYLES.has(MOUSTACHE_ALIASES[key])) {
        style = 'moustache';
        impliedMoustache = MOUSTACHE_ALIASES[key];
      } else {
        style = resolveStyleName(raw);
      }
    } else {
      style = resolveStyleName(raw);
    }
  }
  const spec = BEARD_STYLES[style] || BEARD_STYLES.none;
  const defaultColor = params.hair?.rootColor || params.hair?.color || '#241a14';
  const color = (isObj && raw.color) ? String(raw.color) : defaultColor;
  const highlights = (isObj && raw.highlights) ? String(raw.highlights) : null;
  const age = Number.isFinite(params.age) ? params.age : 30;
  const rawGrey = isObj ? (raw.grey ?? raw.gray) : undefined;
  const grey = rawGrey !== undefined && Number.isFinite(Number(rawGrey))
    ? clamp(Number(rawGrey), 0, 1)
    : autoGreyFromAge(age, color);
  const length = isObj && Number.isFinite(Number(raw.length))
    ? clamp(Number(raw.length), 0.4, 2.2)
    : 1.0;
  const density = isObj && Number.isFinite(Number(raw.density))
    ? clamp(Number(raw.density), 0.3, 1.8)
    : 1.0;
  const rawCurl = isObj ? raw.curl : undefined;
  const curl = rawCurl !== undefined && Number.isFinite(Number(rawCurl))
    ? clamp(Number(rawCurl), 0, 1)
    : autoCurlFromHairStyle(params.hair?.style);
  const cheekLine = isObj && Number.isFinite(Number(raw.cheekLine))
    ? clamp(Number(raw.cheekLine), -1, 1)
    : (spec.cheekLineDefault ?? 0);
  const neckLine = isObj && Number.isFinite(Number(raw.neckLine))
    ? clamp(Number(raw.neckLine), -1, 1)
    : 0;
  const rawMoustache = isObj ? (raw.moustache ?? raw.mustache) : undefined;
  const moustacheNum = typeof rawMoustache === 'number' && Number.isFinite(rawMoustache)
    ? clamp(rawMoustache, 0, 1.5)
    : (rawMoustache === false || rawMoustache === 'none' ? 0 : 1.0);
  const soulPatch = isObj && Number.isFinite(Number(raw.soulPatch))
    ? clamp(Number(raw.soulPatch), 0, 1.4)
    : 1.0;

  const base = {
    style,
    enabled: style !== 'none',
    color,
    highlights,
    grey,
    length,
    density,
    curl,
    cheekLine,
    neckLine,
    moustache: moustacheNum,
    soulPatch,
  };
  const mInput = rawMoustache !== undefined && rawMoustache !== null
    ? rawMoustache
    : (impliedMoustache ?? undefined);
  base.moustacheConfig = normalizeMoustache(mInput, base, params);
  if (rawMoustache !== undefined && typeof rawMoustache !== 'number') {
    base.moustache = base.moustacheConfig.enabled ? clamp(base.moustacheConfig.density, 0, 1.5) : 0;
  }
  return base;
}

// ---------------------------------------------------------------------------
// 2. Procedural Androgenic Beard Fiber Atlas (512x512 RGBA, mipmap-preserved)
// ---------------------------------------------------------------------------

let _beardClumpTex = null;

/**
 * 512x512 RGBA procedural beard fiber atlas with 4 columns (128 px each):
 *   col 0 (0.00..0.25): dense inner-volume crinkled lock (~44 coarse fibers, >76% mid-shaft opacity)
 *   col 1 (0.25..0.50): defined clumped outer lock (~22 coarse fibers, deep fiber grooves & breakup tips)
 *   col 2 (0.50..0.75): feathered transition tuft (~8 separated coarse fibers, soft root & staggered tips)
 *   col 3 (0.75..1.00): 2 crisp single-hair coarse bristles (stubble, stray cheek hairs, flyaways)
 * Every fiber tapers to alpha = 0 before row H - 1 (v = 1.0).
 */
export function beardClumpTexture() {
  if (_beardClumpTex) return _beardClumpTex;
  const W = 512, H = 512, CW = 128, r = rng(31991);
  const alpha = new Float32Array(W * H);
  const shade = new Float32Array(W * H).fill(0.56);

  const cols = [
    { n: 64, lo: 0.72, hi: 0.985, w: 2.20, pull: 0.34, rootFade: 0.035, start: 0.005, kink: 1.35, locks: 5, tone: 0.30 },
    { n: 38, lo: 0.62, hi: 0.980, w: 1.95, pull: 0.42, rootFade: 0.12, start: 0.022, kink: 1.75, locks: 4, tone: 0.30 },
    { n: 18, lo: 0.54, hi: 0.955, w: 1.70, pull: 0.36, rootFade: 0.14, start: 0.026, kink: 1.90, locks: 3, tone: 0.24 },
    { n: 6, lo: 0.60, hi: 0.975, w: 1.85, pull: 0.12, rootFade: 0.10, start: 0.015, kink: 1.3, locks: 3, tone: 0.12 },
  ];

  cols.forEach((cfg, col) => {
    // Fibres gather in the lock next to them; locks differ in tone and length, which survives when the card is a few pixels wide
    const locks = Array.from({ length: cfg.locks }, (_, j) => ({ x: 16 + ((j + 0.5 + (r() - 0.5) * 0.4) / cfg.locks) * (CW - 32), tone: 1 - cfg.tone * r(), long: 0.74 + 0.26 * r() }));
    for (let s = 0; s < cfg.n; s++) {
      const u0 = col === 3
        ? 0.16 + 0.68 * (s / Math.max(1, cfg.n - 1)) + (r() - 0.5) * 0.04
        : (s + 0.5 + (r() - 0.5) * 1.10) / cfg.n;
      // Pull outer strands gently inward from card left/right borders so cards never show boxy side edges
      const sideArch = 1 - Math.abs(u0 - 0.5) * 1.4;
      const x0 = 14 + clamp(u0, 0.02, 0.98) * (CW - 28);
      const start = clamp(cfg.start * (0.4 + 1.4 * r()) + Math.max(0, (col === 0 ? 0.02 : 0.08) * (1 - sideArch)), 0.004, 0.22);
      const lock = locks.reduce((a, b) => (Math.abs(b.x - x0) < Math.abs(a.x - x0) ? b : a));
      const end = (cfg.lo + (cfg.hi - cfg.lo) * (r() ** 0.72) * (0.86 + 0.14 * clamp(sideArch, 0, 1))) * lock.long;
      const wid = cfg.w * (0.72 + 0.52 * r());
      const tone = (0.72 + 0.26 * r()) * lock.tone;
      const tipX = mix(x0, lock.x, cfg.pull * (0.70 + 0.30 * r())) + (r() - 0.5) * 6;
      const splayEnd = (r() - 0.5) * 6;
      const ph = r() * Math.PI * 2;
      const ph2 = r() * Math.PI * 2;
      const freq1 = 9 + r() * 6;
      const freq2 = 22 + r() * 12;

      const yStart = Math.max(1, Math.floor(start * H));
      const yEnd = Math.min(H - 2, Math.ceil(end * H));
      for (let y = yStart; y <= yEnd; y++) {
        const t = y / (H - 1);
        const u = clamp((t - start) / Math.max(0.08, end - start), 0, 1);
        // Subtle androgenic elliptical micro-kink along shaft
        const kink = cfg.kink * (0.65 * Math.sin(t * freq1 + ph) + 0.35 * Math.sin(t * freq2 + ph2)) * (0.25 + 0.75 * u);
        const xc = mix(x0, tipX, u ** 1.28) + splayEnd * Math.max(0, u - 0.68) ** 1.6 + kink;
        const rootEnv = smoothstep(0, cfg.rootFade, t - start + 0.001);
        const tipEnv = 1 - smoothstep(0.60, 1.0, u) * 0.78;
        const hw = Math.max(0.35, wid * tipEnv * (0.48 + 0.52 * rootEnv));
        const op = rootEnv * (1 - smoothstep(0.74, 1.0, u));
        if (op <= 0.01) continue;

        const xLo = Math.max(2, Math.floor(xc - hw - 1));
        const xHi = Math.min(CW - 3, Math.ceil(xc + hw + 1));
        for (let x = xLo; x <= xHi; x++) {
          const dist = Math.abs(x - xc);
          const cov = clamp(hw + 0.56 - dist, 0, 1) * op;
          if (cov <= 0.015) continue;
          const o = y * W + col * CW + x;
          const cyl = tone * (1.18 - 0.42 * (dist / (hw + 0.56)) ** 2);
          const prevA = alpha[o];
          alpha[o] = 1 - (1 - prevA) * (1 - cov);
          if (cov >= prevA * 0.8) {
            shade[o] = mix(shade[o], cyl, clamp(cov * 0.88, 0.25, 0.94));
          }
        }
      }
    }
  });

  // Strictly clear both root border row y = 0 and tip border row y = H - 1
  for (let x = 0; x < W; x++) {
    alpha[x] = 0;
    alpha[(H - 1) * W + x] = 0;
  }

  // Per-column coverage-preserving mipmap chain down to 1x1 so sparse columns (stubble/flyaways)
  // never drop below alphaTest at distance due to dense Col 0 dominating a global gain.
  const levels = [];
  let a = alpha, s = shade, w = W, h = H;
  const CUT = 0.32;
  const coveredCol = (A, width, height, col, cut) => {
    const cw = Math.max(1, width >> 2);
    const x0 = col * cw;
    const x1 = col === 3 ? width : Math.min(width, x0 + cw);
    let c = 0, n = 0;
    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = x0; x < x1; x++) {
        if (A[row + x] > cut) c++;
        n++;
      }
    }
    return n ? c / n : 0;
  };
  const targets = [0, 1, 2, 3].map((col) => coveredCol(alpha, W, H, col, CUT));
  const globalTarget = targets.reduce((acc, v) => acc + v, 0) * 0.25;

  for (;;) {
    const gains = [1, 1, 1, 1];
    if (w < W) {
      if (w >= 4) {
        for (let col = 0; col < 4; col++) {
          let lo = 0.5, hi = 8.0, gCol = 1;
          for (let it = 0; it < 12; it++) {
            gCol = 0.5 * (lo + hi);
            if (coveredCol(a, w, h, col, CUT / gCol) < targets[col]) lo = gCol; else hi = gCol;
          }
          gains[col] = gCol;
        }
      } else {
        let lo = 0.5, hi = 8.0, gAll = 1;
        for (let it = 0; it < 12; it++) {
          gAll = 0.5 * (lo + hi);
          let c = 0;
          for (let i = 0; i < a.length; i++) if (a[i] > CUT / gAll) c++;
          if (c / a.length < globalTarget) lo = gAll; else hi = gAll;
        }
        gains[0] = gains[1] = gains[2] = gains[3] = gAll;
      }
    }
    const cw = Math.max(1, w >> 2);
    const data = new Uint8Array(w * h * 4);
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        const i = row + x;
        const col = w >= 4 ? Math.min(3, Math.floor(x / cw)) : 0;
        const g = Math.round(clamp(s[i], 0, 1) * 255);
        data[i * 4] = g;
        data[i * 4 + 1] = g;
        data[i * 4 + 2] = g;
        data[i * 4 + 3] = Math.round(clamp(a[i] * gains[col], 0, 1) * 255);
      }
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
  return (_beardClumpTex = tex);
}

// ---------------------------------------------------------------------------
// 3. Anisotropic Dual-Lobe Marschner / Kajiya-Kay Beard Material
// ---------------------------------------------------------------------------

const BEARD_ANISO_GLSL = /* glsl */`
varying vec3 vBeardDir;
varying float vBeardLayer;
varying vec2 vBeardUv;

void RE_Direct_Beard( const in IncidentLight directLight, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in PhysicalMaterial material, inout ReflectedLight reflectedLight ) {
  vec3 L = directLight.direction;
  vec3 V = geometryViewDir;
  vec3 N = geometryNormal;
  vec3 T = normalize( vBeardDir );

  // Melanin-wrapped diffuse lighting tailored for dense coarse facial hair
  float rawNdl = dot( N, L );
  float wrapDiff = clamp( ( rawNdl + 0.32 ) / 1.32, 0.0, 1.0 );
  reflectedLight.directDiffuse += wrapDiff * directLight.color * BRDF_Lambert( material.diffuseContribution ) * ( 0.68 + 0.32 * vBeardLayer );

  // Dual-shifted Marschner / Kajiya-Kay lobes along coarse elliptical beard keratin fibers
  vec3 H = normalize( L + V );
  float fiberJitter = ( fract( sin( floor( vBeardUv.x * 260.0 ) * 127.1 ) * 43758.5453 ) - 0.5 ) * 0.11;
  vec3 T1 = normalize( T - N * ( 0.10 + fiberJitter ) );
  vec3 T2 = normalize( T + N * ( 0.18 + fiberJitter * 1.15 ) );

  float th1 = dot( T1, H );
  float th2 = dot( T2, H );
  float sinTH1 = sqrt( max( 0.0, 1.0 - th1 * th1 ) );
  float sinTH2 = sqrt( max( 0.0, 1.0 - th2 * th2 ) );

  float dirAtten = smoothstep( 0.02, 0.48, rawNdl );
  float outerMask = smoothstep( 0.26, 0.94, vBeardLayer );
  float primarySpec = pow( sinTH1, 52.0 ) * dirAtten * ( 0.20 + 0.80 * outerMask );
  float secondarySpec = pow( sinTH2, 24.0 ) * dirAtten * ( 0.18 + 0.82 * outerMask );

  float bLuma = clamp( dot( material.diffuseColor, vec3( 0.3333 ) ), 0.005, 1.0 );
  vec3 coolCuticle = vec3( 0.013, 0.0125, 0.012 ) * ( 0.68 + 0.32 * sqrt( bLuma ) );
  vec3 warmInternal = material.diffuseColor * ( 0.34 + 0.18 * ( 1.0 - bLuma ) ) + vec3( 0.003, 0.0018, 0.0010 ) * sqrt( bLuma );

  // Grazing backlit rim scatter on outer beard silhouette and loose flyaways
  float backLight = pow( saturate( dot( -V, L ) * 0.55 + 0.45 ), 2.6 );
  float fresnelRim = pow( 1.0 - abs( dot( N, V ) ), 3.4 );
  float sinTL = sqrt( max( 0.0, 1.0 - dot( T, L ) * dot( T, L ) ) );
  float rimOuter = smoothstep( 0.46, 1.0, vBeardLayer );
  vec3 rimScatter = ( coolCuticle * 0.72 + warmInternal * 0.70 ) * backLight * fresnelRim * sinTL * rimOuter * 0.48;

  reflectedLight.directSpecular += directLight.color * ( coolCuticle * primarySpec + warmInternal * secondarySpec + rimScatter );
}
#undef RE_Direct
#define RE_Direct RE_Direct_Beard
`;

export function createBeardStrandMaterial({ alphaTest = 0.25, kind = 'main' } = {}) {
  const map = beardClumpTexture();
  const mat = new THREE.MeshPhysicalMaterial({
    color: 0xffffff,
    map,
    vertexColors: true,
    alphaTest,
    alphaToCoverage: true,
    side: THREE.DoubleSide,
    roughness: 0.64,
    metalness: 0,
    ior: 1.54,
    specularIntensity: 0.18,
    envMapIntensity: 0.09,
  });
  mat.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        '#include <common>\nattribute vec4 beardTang;\nvarying vec3 vBeardDir;\nvarying float vBeardLayer;\nvarying vec2 vBeardUv;',
      )
      .replace(
        '#include <skinnormal_vertex>',
        `#include <skinnormal_vertex>
        vec3 beardObjTang = beardTang.xyz;
        #ifdef USE_SKINNING
          beardObjTang = vec4( skinMatrix * vec4( beardObjTang, 0.0 ) ).xyz;
        #endif`,
      )
      .replace(
        '#include <defaultnormal_vertex>',
        `#include <defaultnormal_vertex>
        vBeardDir = normalize( normalMatrix * beardObjTang );
        vBeardLayer = beardTang.w;
        vBeardUv = uv;`,
      );
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <map_fragment>', HAIR_MAP_GLSL)
      .replace(
        '#include <lights_physical_pars_fragment>',
        `#include <lights_physical_pars_fragment>\n${BEARD_ANISO_GLSL}`,
      );
  };
  mat.customProgramCacheKey = () => `hb-beard-${kind}-${alphaTest}`;

  const depthMat = new THREE.MeshDepthMaterial({
    depthPacking: THREE.RGBADepthPacking,
    map,
    alphaTest: Math.min(0.46, alphaTest + 0.05),
    side: THREE.DoubleSide,
  });
  return { mat, depthMat };
}

// ---------------------------------------------------------------------------
// 4. Facial Landmarks, Strict Exterior Filtering & Anatomical Zone Field
// ---------------------------------------------------------------------------

function maxTriZAtXY(tris, x, y) {
  let best = -9;
  for (let i = 0; i < tris.length; i++) {
    const t = tris[i];
    if (x < t[9] || x > t[10] || y < t[11] || y > t[12]) continue;
    const ax = t[0], ay = t[1], az = t[2];
    const bx = t[3], by = t[4], bz = t[5];
    const cx = t[6], cy = t[7], cz = t[8];
    const det = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
    if (Math.abs(det) < 1e-12) continue;
    const u = ((x - ax) * (cy - ay) - (cx - ax) * (y - ay)) / det;
    if (u < -1e-5) continue;
    const v = ((bx - ax) * (y - ay) - (x - ax) * (by - ay)) / det;
    if (v < -1e-5 || u + v > 1 + 1e-5) continue;
    const z = az + u * (bz - az) + v * (cz - az);
    if (z > best) best = z;
  }
  return best;
}

/**
 * Measure facial landmarks, exact sculpted lip envelopes, and strictly filtered exterior
 * skin triangles spanning both head and upper-neck (across `landmarks.rimY`).
 */
export function measureBeardContext(people, character) {
  const seedKey = character.params?.seed ?? 55;
  const baldKey = (character.params?.hair?.style ?? '') === 'bald';
  const cachedCtx = character._beardCtx;
  if (cachedCtx && cachedCtx.P === character.rest.positions && cachedCtx._seedKey === seedKey && cachedCtx.scalpIsBald === baldKey) {
    return cachedCtx;
  }
  const { rig, faces, paint } = people;
  const P = character.rest.positions;
  const N = character.rest.normals ?? computeNormals(P, faces);
  const nv = P.length / 3;
  const L = character.host.landmarks;
  const k = L.H / 0.235;
  const eyeL = L.eyeL, eyeR = L.eyeR;
  const earL = L.earL, earR = L.earR;
  const earY = 0.5 * (earL[1] + earR[1]);
  const earZ = 0.5 * (earL[2] + earR[2]);
  const xMid = 0.5 * (eyeL[0] + eyeR[0]);
  const seed = character.params?.seed ?? 55;
  const asym = seed % 2 === 0 ? -1 : 1;

  // Measure sculpted lip vertices
  const lipsSet = (people.lips ??= new Set(rig.lips));
  let lipMinX = 9, lipMaxX = -9, lipMinY = 9, lipMaxY = -9, mouthY = 0, lipPeakZ = -9;
  for (const v of rig.lips) {
    const lx = P[v * 3], ly = P[v * 3 + 1], lz = P[v * 3 + 2];
    if (lx < lipMinX) lipMinX = lx;
    if (lx > lipMaxX) lipMaxX = lx;
    if (ly < lipMinY) lipMinY = ly;
    if (ly > lipMaxY) lipMaxY = ly;
    if (lz > lipPeakZ) lipPeakZ = lz;
    mouthY += ly;
  }
  mouthY /= Math.max(1, rig.lips.length);
  const mouthMidX = 0.5 * (lipMinX + lipMaxX);
  const mouthHalfW = Math.max(0.019 * k, 0.5 * (lipMaxX - lipMinX));
  const mouthZ = P[rig.landmarks.mouth * 3 + 2];
  const nose = L.nose;
  const chinY = L.chinY;
  const chinZ = L.chinZ;

  // Build empirical binned upper/lower vermilion boundary curves across mouth width
  const BINS = 16;
  const binUp = new Float32Array(BINS).fill(-9);
  const binLo = new Float32Array(BINS).fill(9);
  for (const v of rig.lips) {
    const lx = P[v * 3], ly = P[v * 3 + 1];
    const u = clamp(((lx - mouthMidX) / mouthHalfW + 1) * 0.5, 0, 0.9999);
    const bi = Math.floor(u * BINS);
    if (ly > binUp[bi]) binUp[bi] = ly;
    if (ly < binLo[bi]) binLo[bi] = ly;
  }
  // Fill any empty bins symmetrically / from neighbors
  for (let i = 0; i < BINS; i++) {
    if (binUp[i] < -1) {
      let bestU = mouthY + 0.006 * k, bestL = mouthY - 0.006 * k, bestD = 99;
      for (let j = 0; j < BINS; j++) {
        if (binUp[j] > -1 && Math.abs(j - i) < bestD) { bestD = Math.abs(j - i); bestU = binUp[j]; bestL = binLo[j]; }
      }
      binUp[i] = bestU;
      binLo[i] = bestL;
    }
  }
  const sampleBin = (arr, x) => {
    const f = clamp(((x - mouthMidX) / mouthHalfW + 1) * 0.5 * (BINS - 1), 0, BINS - 1);
    const i = Math.min(BINS - 2, Math.floor(f));
    return mix(arr[i], arr[i + 1], f - i);
  };

  // Exact upper & lower vermilion curves (union of sculpted mesh bounds and smooth Cupid's bow model)
  const upLipY = (x) => {
    const mx = x - mouthMidX, amx = Math.abs(mx);
    const span = clamp(1 - (amx / (mouthHalfW * 1.03)) ** 2, 0, 1);
    const cupidDip = 0.0011 * k * gauss(amx, 0.0024 * k);
    const cornerLift = (mx >= 0 ? 1 : -1) === asym
      ? 0.00145 * k * smoothstep(0.006 * k, mouthHalfW * 1.15, amx)
      : -0.00035 * k * smoothstep(0.006 * k, mouthHalfW * 1.15, amx);
    const modelY = mouthY + cornerLift + Math.max(0.002 * k, lipMaxY - mouthY) * (span ** 0.45) - cupidDip;
    const empY = sampleBin(binUp, x);
    return amx <= mouthHalfW * 1.04 ? Math.max(modelY, empY) : mouthY + cornerLift;
  };
  const loLipY = (x) => {
    const mx = x - mouthMidX, amx = Math.abs(mx);
    const span = clamp(1 - (amx / (mouthHalfW * 1.03)) ** 2, 0, 1);
    const cornerLift = (mx >= 0 ? 1 : -1) === asym
      ? 0.00145 * k * smoothstep(0.006 * k, mouthHalfW * 1.15, amx)
      : -0.00035 * k * smoothstep(0.006 * k, mouthHalfW * 1.15, amx);
    const modelY = mouthY + cornerLift - Math.max(0.002 * k, mouthY - lipMinY) * (span ** 0.55);
    const empY = sampleBin(binLo, x);
    return amx <= mouthHalfW * 1.04 ? Math.min(modelY, empY) : mouthY + cornerLift;
  };

  const ySubnasale = (x) => {
    const ax = Math.abs(x - nose[0]);
    const nostrilDip = 0.0024 * gauss(ax - 0.0105 * k, 0.0048 * k);
    const alarArch = 0.0102 * (smoothstep(0.0085 * k, mouthHalfW * 1.18, ax) ** 1.25);
    return nose[1] - (0.0060 + nostrilDip + alarArch) * k;
  };

  // Build strict exclusion mask for eyeballs, vermilion lips, innerCavity, and mouth_sock
  const isExcluded = new Uint8Array(nv);
  for (let v = 0; v < nv; v++) {
    if (paint[v * 3 + 2] > 0 || lipsSet.has(v)) isExcluded[v] = 1;
  }
  const headMesh = character.meshes?.head;
  const headSrc = headMesh?.userData?.source;
  const headRN = headMesh?.geometry?.getAttribute('restNorm');
  if (headSrc && headRN) {
    for (let hi = 0; hi < headSrc.length; hi++) {
      if (headRN.getW(hi) > 0.5) isExcluded[headSrc[hi]] = 1;
    }
  }

  // Exact +Z ray-occlusion check inside the perioral box to catch any remaining interior mouth_sock verts
  const mouthBoxX = mouthHalfW + 0.018 * k;
  const mouthBoxY = 0.030 * k;
  const perioralTris = [];
  let pxMin = Infinity, pxMax = -Infinity, pyMin = Infinity, pyMax = -Infinity;
  for (let t = 0; t < faces.length; t += 3) {
    const a = faces[t], b = faces[t + 1], c = faces[t + 2];
    if (paint[a * 3 + 2] > 0 || paint[b * 3 + 2] > 0 || paint[c * 3 + 2] > 0) continue;
    const ax = P[a * 3], ay = P[a * 3 + 1], az = P[a * 3 + 2];
    const bx = P[b * 3], by = P[b * 3 + 1], bz = P[b * 3 + 2];
    const cx = P[c * 3], cy = P[c * 3 + 1], cz = P[c * 3 + 2];
    if (az < earZ + 0.030 * k && bz < earZ + 0.030 * k && cz < earZ + 0.030 * k) continue;
    const xLo = Math.min(ax, bx, cx), xHi = Math.max(ax, bx, cx);
    const yLo = Math.min(ay, by, cy), yHi = Math.max(ay, by, cy);
    if (xHi < mouthMidX - mouthBoxX || xLo > mouthMidX + mouthBoxX) continue;
    if (yHi < mouthY - mouthBoxY || yLo > mouthY + mouthBoxY) continue;
    const lx = xLo - 1e-5, hx = xHi + 1e-5, ly = yLo - 1e-5, hy = yHi + 1e-5;
    if (lx < pxMin) pxMin = lx; if (hx > pxMax) pxMax = hx;
    if (ly < pyMin) pyMin = ly; if (hy > pyMax) pyMax = hy;
    perioralTris.push([ax, ay, az, bx, by, bz, cx, cy, cz, lx, hx, ly, hy]);
  }
  const pInv = 1 / 0.0025;
  const pGw = perioralTris.length ? Math.max(1, Math.floor((pxMax - pxMin) * pInv) + 1) : 0;
  const pGh = perioralTris.length ? Math.max(1, Math.floor((pyMax - pyMin) * pInv) + 1) : 0;
  const pGrid = pGw ? new Array(pGw * pGh) : null;
  if (pGrid) {
    for (let i = 0; i < perioralTris.length; i++) {
      const tr = perioralTris[i];
      const gx0 = Math.max(0, Math.floor((tr[9] - pxMin) * pInv));
      const gx1 = Math.min(pGw - 1, Math.floor((tr[10] - pxMin) * pInv));
      const gy0 = Math.max(0, Math.floor((tr[11] - pyMin) * pInv));
      const gy1 = Math.min(pGh - 1, Math.floor((tr[12] - pyMin) * pInv));
      for (let gy = gy0; gy <= gy1; gy++) {
        const row = gy * pGw;
        for (let gx = gx0; gx <= gx1; gx++) {
          const idx = row + gx;
          if (pGrid[idx]) pGrid[idx].push(tr); else pGrid[idx] = [tr];
        }
      }
    }
  }
  for (let v = 0; v < nv; v++) {
    if (isExcluded[v]) continue;
    const x = P[v * 3], y = P[v * 3 + 1], z = P[v * 3 + 2];
    const amx = Math.abs(x - mouthMidX), amy = Math.abs(y - mouthY);
    if (amx < mouthHalfW + 0.016 * k && amy < 0.028 * k && z > earZ + 0.020 * k) {
      if (N[v * 3 + 2] < -0.15 && amx < mouthHalfW) { isExcluded[v] = 1; continue; }
      let zOuter = -9;
      if (pGrid) {
        const gx = Math.floor((x - pxMin) * pInv), gy = Math.floor((y - pyMin) * pInv);
        if (gx >= 0 && gx < pGw && gy >= 0 && gy < pGh) {
          const bucket = pGrid[gy * pGw + gx];
          if (bucket) zOuter = maxTriZAtXY(bucket, x, y);
        }
      }
      if (zOuter > -1 && zOuter - z > 0.0022 * k) { isExcluded[v] = 1; continue; }
    }
    // Also exclude deep inside nostrils / upper socket interior
    if (y > nose[1] - 0.006 * k && y < nose[1] + 0.004 * k && Math.abs(x - nose[0]) < 0.018 * k && z > nose[2] - 0.022 * k && N[v * 3 + 1] < -0.82 && N[v * 3 + 2] < 0.05) {
      isExcluded[v] = 1;
    }
  }

  // Collect exterior triangles spanning lower head and upper neck across `landmarks.rimY`
  const yLoDomain = chinY - 0.068 * k;
  const yHiDomain = L.eyeY + 0.020 * k;
  const zLoDomain = earZ - 0.012 * k;
  const extTris = [];
  for (let t = 0; t < faces.length; t += 3) {
    const a = faces[t], b = faces[t + 1], c = faces[t + 2];
    if (isExcluded[a] || isExcluded[b] || isExcluded[c]) continue;
    const my = (P[a * 3 + 1] + P[b * 3 + 1] + P[c * 3 + 1]) / 3;
    const mz = (P[a * 3 + 2] + P[b * 3 + 2] + P[c * 3 + 2]) / 3;
    if (my < yLoDomain || my > yHiDomain || mz < zLoDomain) continue;
    extTris.push(a, b, c);
  }

  const hairStyle = character.params?.hair?.style ?? '';
  const scalpIsBald = hairStyle === 'bald';
  const hasScalpSideburn = !scalpIsBald;
  const neckY = character.host.joints?.[BONE.Bip01_Neck]?.[1] ?? (chinY - 0.055 * k);

  const builtCtx = {
    _seedKey: seed,
    L,
    k,
    P,
    N,
    xMid,
    eyeY: L.eyeY,
    earY,
    earZ,
    earL,
    earR,
    nose,
    chinY,
    chinZ,
    mouthMidX,
    mouthY,
    mouthZ,
    mouthHalfW,
    lipMinY,
    lipMaxY,
    lipPeakZ,
    neckY,
    asym,
    scalpIsBald,
    hasScalpSideburn,
    upLipY,
    loLipY,
    ySubnasale,
    isExcluded,
    extTris: Int32Array.from(extTris),
  };
  character._beardCtx = builtCtx;
  return builtCtx;
}

/**
 * Evaluate anatomical moustache zone density (including `pencil` narrow band + central philtrum
 * part, `english` sculpted band, and `horseshoe` vertical lateral pipes) at `(x, y, z)`.
 */
export function evalMoustacheZone(x, y, z, nrm, mCfg, ctx, edgeNoise = null, isVanDyke = false) {
  if (!mCfg || !mCfg.enabled || mCfg.style === 'none') return 0;
  const mSpec = MOUSTACHE_STYLES[mCfg.style];
  if (!mSpec) return 0;
  const { k, xMid, earY, earZ, nose, chinY, mouthMidX, mouthY, mouthZ, mouthHalfW, upLipY, loLipY, ySubnasale } = ctx;
  const dxM = x - mouthMidX;
  const adxM = Math.abs(dxM);
  const adx = Math.abs(x - xMid);

  // Strict nostril & subnasale keep-out
  const ySub = ySubnasale(x);
  const dNosL = Math.hypot((x - (nose[0] + 0.0105 * k)) / (0.0058 * k), (y - (nose[1] - 0.0046 * k)) / (0.0038 * k));
  const dNosR = Math.hypot((x - (nose[0] - 0.0105 * k)) / (0.0058 * k), (y - (nose[1] - 0.0046 * k)) / (0.0038 * k));
  if ((dNosL < 1.0 || dNosR < 1.0) && z > nose[2] - 0.025 * k) return 0;
  if (y > ySub && adxM < mouthHalfW * 1.18 && z > nose[2] - 0.028 * k) return 0;

  // Strict oral aperture & closed vermilion lip keep-out
  const yUp = upLipY(x);
  const yLo = loLipY(x);
  if (adxM < mouthHalfW * 1.03 && y < yUp + 0.0007 * k && y > yLo - 0.0007 * k && z > mouthZ - 0.022 * k) {
    return 0;
  }

  // Strictly anterior to ear attachment
  const zEarFront = earZ + (0.015 + 0.006 * smoothstep(earY - 0.015 * k, earY + 0.015 * k, y)) * k;
  if (z < zEarFront - 0.002 * k) return 0;
  if (nrm && nrm[2] < -0.58 && adx < 0.045 * k) return 0;

  const eNoise = edgeNoise !== null ? edgeNoise : (noise3(x * 165, y * 165, z * 165) - 0.5) * 0.0030 * k;
  const latMax = mouthHalfW * (isVanDyke ? 1.16 : (mSpec.latSpan ?? 1.10));

  let upper = 0;
  if (mSpec.bandHeight) {
    // Crisp trimmed lower lip-line band (`pencil` or `english`)
    const botOff = (mSpec.bandBottomOffset ?? 0.0007) * k;
    const yBot = adxM < mouthHalfW * 1.02 ? yUp + botOff : mouthY + 0.0005 * k;
    const yTop = Math.min(ySub - 0.0005 * k, yBot + mSpec.bandHeight * k) + eNoise * 0.22;
    const gap = (mSpec.philtrumGap ?? 0) * k;
    if (gap > 0 && adxM < gap * 0.72) {
      upper = 0;
    } else if (y >= yBot - 0.0004 * k && y <= yTop + 0.0010 * k && adxM <= latMax + 0.003 * k && z > mouthZ - 0.028 * k) {
      const mBot = smoothstep(yBot - 0.0004 * k, yBot + 0.0014 * k, y);
      const mTop = 1 - smoothstep(yTop - 0.0018 * k, yTop + 0.0008 * k, y);
      const mLat = 1 - smoothstep(latMax - 0.0045 * k, latMax + 0.0022 * k, adxM);
      const mGap = gap > 0 ? smoothstep(gap * 0.72, gap * 1.48, adxM) : 1.0;
      upper = clamp(mBot * mTop * mLat * mGap, 0, 1);
    }
  } else {
    const wingDrop = (isVanDyke ? 0.0022 : (mSpec.wingDrop ?? 0.0072)) * k * smoothstep(mouthHalfW * 0.88, latMax, adxM);
    const yBot = adxM < mouthHalfW * 1.02
      ? yUp + 0.0007 * k
      : (mSpec.waxCurl
        ? mouthY + 0.0008 * k
        : (isVanDyke ? Math.max(mouthY - 0.0022 * k, mouthY - wingDrop) : (mouthY - wingDrop - 0.004 * k)));
    const yTop = ySub - 0.0005 * k + eNoise * 0.45;
    if (y >= yBot - 0.0005 * k && y <= yTop + 0.0015 * k && adxM <= latMax + 0.004 * k && z > mouthZ - 0.028 * k) {
      const mBot = smoothstep(yBot - 0.0004 * k, yBot + 0.0020 * k, y);
      const mTop = 1 - smoothstep(yTop - 0.0028 * k, yTop + 0.0010 * k, y);
      const mLat = 1 - smoothstep(latMax - 0.0055 * k, latMax + 0.0025 * k, adxM);
      const philDip = 1 - (mSpec.philtrumDip ?? 0.34) * gauss(dxM, 0.0017 * k);
      upper = clamp(mBot * mTop * mLat * philDip, 0, 1);
    }
  }

  let pipes = 0;
  if (mSpec.pipes) {
    // Horseshoe vertical lateral pipes framing the mouth while strictly clearing central chin
    const pipeCenter = mouthHalfW + 0.0052 * k;
    const pipeHalfW = 0.0048 * k;
    const pipeTop = mouthY + 0.0045 * k;
    const pipeBot = chinY + 0.0020 * k;
    if (Math.abs(adxM - pipeCenter) <= pipeHalfW + 0.0032 * k && y <= pipeTop + 0.003 * k && y >= pipeBot - 0.003 * k && z > earZ + 0.032 * k) {
      const mX = 1 - smoothstep(pipeHalfW * 0.60, pipeHalfW + 0.0022 * k, Math.abs(adxM - pipeCenter));
      const mY = smoothstep(pipeBot - 0.0028 * k, pipeBot + 0.0045 * k, y) * (1 - smoothstep(pipeTop - 0.0040 * k, pipeTop + 0.0030 * k, y));
      pipes = clamp(mX * mY, 0, 1);
    }
  }

  return clamp(Math.max(upper, pipes) * clamp(mCfg.density, 0.3, 1.5), 0, 1);
}

/**
 * Evaluate anatomical facial-hair zone densities at world/rest point (x, y, z) with outward normal `nrm`.
 * Returns `{ total, moustache, soulPatch, connector, chin, cheekJaw, sideburn, subLabial, edge }`.
 */
export function evalBeardZones(x, y, z, nrm, cfg, ctx) {
  const zero = { total: 0, moustache: 0, soulPatch: 0, connector: 0, chin: 0, cheekJaw: 0, sideburn: 0, subLabial: 0, edge: 0 };
  if (!cfg) return zero;
  const mCfg = cfg.moustacheConfig ?? normalizeMoustache(undefined, cfg);
  const beardEnabled = Boolean(cfg.enabled && cfg.style !== 'none');
  const stacheEnabled = Boolean(mCfg && mCfg.enabled && mCfg.style !== 'none');
  if (!beardEnabled && !stacheEnabled) return zero;
  const spec = BEARD_STYLES[cfg.style] || BEARD_STYLES.none;
  const { k, xMid, eyeY, earY, earZ, nose, chinY, mouthMidX, mouthY, mouthHalfW, upLipY, loLipY, ySubnasale, hasScalpSideburn, scalpIsBald } = ctx;

  const dx = x - xMid;
  const adx = Math.abs(dx);
  const dxM = x - mouthMidX;
  const adxM = Math.abs(dxM);

  // Strict nostril & subnasale keep-out
  const ySub = ySubnasale(x);
  const dNosL = Math.hypot((x - (nose[0] + 0.0105 * k)) / (0.0058 * k), (y - (nose[1] - 0.0046 * k)) / (0.0038 * k));
  const dNosR = Math.hypot((x - (nose[0] - 0.0105 * k)) / (0.0058 * k), (y - (nose[1] - 0.0046 * k)) / (0.0038 * k));
  const inNostril = (dNosL < 1.0 || dNosR < 1.0) && z > nose[2] - 0.025 * k;
  const aboveSubnasale = y > ySub && adxM < mouthHalfW * 1.18 && z > nose[2] - 0.028 * k;
  if (inNostril || aboveSubnasale) return zero;

  // Strict oral aperture & closed vermilion lip keep-out
  const yUp = upLipY(x);
  const yLo = loLipY(x);
  if (adxM < mouthHalfW * 1.03 && y < yUp + 0.0007 * k && y > yLo - 0.0007 * k && z > ctx.mouthZ - 0.022 * k) {
    return zero;
  }

  // Strictly anterior to ear attachment (clear of tragus & earlobe)
  const earAbsX = Math.abs(ctx.earL[0] - xMid);
  if (adx > earAbsX - 0.016 * k && y < earY + 0.010 * k && z < earZ + 0.029 * k) return zero;
  const zEarFront = earZ + (0.018 + 0.004 * smoothstep(earY - 0.018 * k, earY + 0.015 * k, y)) * k;
  if (z < zEarFront - 0.002 * k) return zero;
  const earFade = smoothstep(zEarFront - 0.001 * k, zEarFront + 0.006 * k, z);

  // Subtle natural follicle boundary breakup (~1.5 mm)
  const edgeNoise = (noise3(x * 165, y * 165, z * 165) - 0.5) * 0.0030 * k;
  const Z = spec.zones || {};

  // 1. Moustache (driven independently by `mCfg`, even when `beard` is `'none'` or `'stubble'`)
  const moustache = stacheEnabled
    ? evalMoustacheZone(x, y, z, nrm, mCfg, ctx, edgeNoise, cfg.style === 'vanDyke')
    : 0;

  // 2. Soul patch (sub-labial tuft)
  let soulPatch = 0;
  if (Z.soulPatch && cfg.soulPatch > 0.01) {
    const spTop = yLo - 0.0008 * k;
    const spBot = mouthY - 0.023 * k;
    if (y <= spTop + 0.001 * k && y >= spBot - 0.003 * k && z > ctx.mouthZ - 0.028 * k) {
      const u = clamp((spTop - y) / Math.max(0.004 * k, spTop - spBot), 0, 1);
      const halfW = mix(0.0082, 0.0045, u) * k;
      const mW = 1 - smoothstep(halfW * 0.65, halfW + 0.0025 * k, adxM);
      const mTop = smoothstep(spTop + 0.0004 * k, spTop - 0.0020 * k, y);
      const mBot = smoothstep(spBot - 0.0025 * k, spBot + 0.004 * k, y);
      soulPatch = clamp(mW * mTop * mBot * cfg.soulPatch, 0, 1);
    }
  }

  // 3. Twin sub-labial low-density hollows beneath the lateral lower lip
  const hollowX = 0.56 * mouthHalfW;
  const hollowY = loLipY(mouthMidX + hollowX) - 0.0055 * k;
  const dHollow = Math.hypot((adxM - hollowX) / (0.0072 * k), (y - hollowY) / (0.0048 * k));
  const subLabialSuppress = Math.exp(-0.5 * dHollow * dHollow) * smoothstep(ctx.mouthZ - 0.026 * k, ctx.mouthZ - 0.008 * k, z);

  // 4. Oral-commissure connectors
  let connector = 0;
  if (Z.connectors) {
    const cCenter = mouthHalfW + 0.0045 * k;
    const cHalfW = 0.0048 * k;
    const cTop = mouthY + 0.0055 * k;
    const cBot = mouthY - 0.024 * k;
    if (y <= cTop + 0.003 * k && y >= cBot - 0.004 * k && z > ctx.mouthZ - 0.030 * k) {
      const mX = 1 - smoothstep(cHalfW * 0.55, cHalfW + 0.0035 * k, Math.abs(adxM - cCenter));
      const mY = smoothstep(cBot - 0.0035 * k, cBot + 0.005 * k, y) * (1 - smoothstep(cTop - 0.004 * k, cTop + 0.003 * k, y));
      connector = clamp(mX * mY * (1 - 0.5 * subLabialSuppress), 0, 1);
    }
  }

  // 5. Chin (mental protuberance & anterior mandibular border)
  let chin = 0;
  const chinHalfW = (cfg.style === 'vanDyke' ? 0.020 : 0.028) * k;
  if (Z.chin) {
    const chinTop = cfg.style === 'vanDyke' ? (mouthY - 0.019 * k) : (yLo - 0.008 * k);
    const neckShift = (spec.neckLineDrop ?? 0) * k + cfg.neckLine * 0.012 * k;
    const chinBot = chinY - 0.014 * k - Math.max(0, neckShift * 0.65);
    if (y <= chinTop + 0.004 * k && y >= chinBot - 0.005 * k && adxM <= chinHalfW + 0.008 * k && z > earZ + 0.038 * k) {
      const mX = 1 - smoothstep(chinHalfW * 0.72, chinHalfW + (cfg.style === 'vanDyke' ? 0.002 : 0.006) * k, adxM);
      const mTop = 1 - smoothstep(chinTop - 0.005 * k, chinTop + (cfg.style === 'vanDyke' ? 0.001 : 0.003) * k, y);
      const mBot = smoothstep(chinBot - 0.004 * k, chinBot + 0.0055 * k, y);
      chin = clamp(mX * mTop * mBot * (1 - 0.90 * subLabialSuppress), 0, 1);
    }
  }

  // 6. Cheek / Jaw & Sideburns
  let cheekJaw = 0;
  let sideburn = 0;
  if (Z.cheekJaw || Z.sideburn) {
    // Upper cheek catenary curve swooping down from sideburn top toward lateral moustache wing
    const ySideburnTop = hasScalpSideburn ? eyeY - 0.004 * k : earY + 0.010 * k;
    const yCheekLow = mouthY + (0.002 + 0.007 * cfg.cheekLine) * k;
    const uCheek = clamp((adx - 0.022 * k) / (0.048 * k), 0, 1);
    const catenary = uCheek ** 1.55;
    const yUpperLine = mix(yCheekLow, ySideburnTop, catenary) + edgeNoise;

    // Lower supra-hyoid neckline rising from under anterior chin toward cervicomental junction
    const neckShift = (spec.neckLineDrop ?? 0) * k + cfg.neckLine * 0.014 * k;
    const zBlend = smoothstep(ctx.chinZ - 0.018 * k, earZ + 0.018 * k, z);
    const yNeckMin = chinY - 0.016 * k - neckShift + zBlend * (0.024 * k + 0.004 * cfg.neckLine * k);
    // Keep neck border slightly anterior below jaw only so pre-auricular sideburns meet scalp hair cleanly
    const latKeepIn = y < chinY ? (1 - smoothstep(0.064 * k, 0.084 * k, adx)) : 1.0;

    const mUpper = 1 - smoothstep(yUpperLine - 0.0070 * k, yUpperLine + 0.0035 * k, y);
    const mLower = smoothstep(yNeckMin - 0.0045 * k, yNeckMin + 0.0065 * k, y);
    const mFront = cfg.style === 'mutton'
      ? smoothstep(0.018 * k, 0.028 * k, adxM) // strictly clears central chin for mutton chops
      : smoothstep(0.014 * k, 0.026 * k, adxM);

    // Smooth 14 mm barber fade at top of sideburn when scalp is bald
    const sideburnFade = scalpIsBald
      ? 1 - smoothstep(ySideburnTop - 0.014 * k, ySideburnTop + 0.001 * k, y)
      : 1 - smoothstep(ySideburnTop - 0.004 * k, ySideburnTop + 0.004 * k, y);

    const raw = mUpper * mLower * mFront * earFade * latKeepIn * (1 - 0.90 * subLabialSuppress);
    if (raw > 0.001) {
      const isSb = smoothstep(0.048 * k, 0.060 * k, adx) * smoothstep(earY - 0.022 * k, earY + 0.002 * k, y);
      sideburn = Z.sideburn ? clamp(raw * isSb * sideburnFade, 0, 1) : 0;
      cheekJaw = Z.cheekJaw ? clamp(raw * (1 - isSb) * (y < yUpperLine + 0.0025 * k ? 1 : 0), 0, 1) : 0;
      // Blend smoothly into upper sideburn without seam
      if (Z.cheekJaw && Z.sideburn && isSb > 0 && isSb < 1) {
        const comb = raw * mix(1, sideburnFade, isSb);
        sideburn = comb * isSb;
        cheekJaw = comb * (1 - isSb);
      }
    }
  }

  // Strictly forbid mutton chops on central chin
  if (cfg.style === 'mutton' && adxM < 0.018 * k && y < mouthY - 0.005 * k) {
    cheekJaw = 0;
    chin = 0;
    soulPatch = 0;
  }

  // Guard normal orientation slightly so interior/back-facing folds get zero weight
  if (nrm && nrm[2] < -0.58 && adx < 0.045 * k) {
    return zero;
  }

  const total = clamp(Math.max(moustache, soulPatch, connector, chin, cheekJaw, sideburn), 0, 1);
  // 0..1 proximity to outer feather edge (1 deep interior, 0 feathered edge)
  const edge = smoothstep(0.08, 0.68, total);
  return {
    total,
    moustache,
    soulPatch,
    connector,
    chin,
    cheekJaw,
    sideburn,
    subLabial: subLabialSuppress,
    edge,
  };
}

// ---------------------------------------------------------------------------
// 5. Dermal Follicle Bed & 5-O'Clock Shadow Painting
// ---------------------------------------------------------------------------

/**
 * Paint physiological dermal follicle shadow and rough/matte skinParams onto `meshes.head`
 * and upper-neck `meshes.body` vertices. Always restores clean pre-beard snapshots first so
 * switching styles or calling `setBeard('none')` leaves zero stale pigment.
 */
export function paintBeardSkin(people, character, beardSpec = null, moustacheSpec = null) {
  const headMesh = character.meshes?.head;
  const bodyMesh = character.meshes?.body;
  if (!headMesh?.geometry) return;

  const hGeo = headMesh.geometry;
  const hCol = hGeo.getAttribute('color');
  const hSp = hGeo.getAttribute('skinParam');
  if (!hCol || !hSp) return;

  const L = character.host.landmarks;
  const neckCutY = L.chinY - 0.075 * L.H;

  // Snapshot pristine head skin once
  if (!hGeo.userData._cleanBeard) {
    hGeo.userData._cleanBeard = {
      color: new Float32Array(hCol.array),
      skinParam: new Float32Array(hSp.array),
    };
  }

  // Snapshot pristine upper-neck body skin once (compact vertex list)
  const bGeo = bodyMesh?.geometry;
  const bCol = bGeo?.getAttribute('color');
  const bSp = bGeo?.getAttribute('skinParam');
  if (bGeo && bCol && bSp && !bGeo.userData._cleanBeard) {
    const bPos = bGeo.getAttribute('position');
    const indices = [];
    for (let i = 0; i < bPos.count; i++) {
      if (bPos.getY(i) > neckCutY) indices.push(i);
    }
    const idxArr = Int32Array.from(indices);
    const colArr = new Float32Array(idxArr.length * 3);
    const spArr = new Float32Array(idxArr.length * 4);
    for (let k = 0; k < idxArr.length; k++) {
      const i = idxArr[k];
      colArr[k * 3] = bCol.array[i * 3];
      colArr[k * 3 + 1] = bCol.array[i * 3 + 1];
      colArr[k * 3 + 2] = bCol.array[i * 3 + 2];
      spArr[k * 4] = bSp.array[i * 4];
      spArr[k * 4 + 1] = bSp.array[i * 4 + 1];
      spArr[k * 4 + 2] = bSp.array[i * 4 + 2];
      spArr[k * 4 + 3] = bSp.array[i * 4 + 3];
    }
    bGeo.userData._cleanBeard = { indices: idxArr, color: colArr, skinParam: spArr };
  }

  // 1. Always restore pristine snapshots first
  hCol.array.set(hGeo.userData._cleanBeard.color);
  hSp.array.set(hGeo.userData._cleanBeard.skinParam);

  const bClean = bGeo?.userData?._cleanBeard;
  if (bClean && bCol && bSp) {
    const idxArr = bClean.indices;
    for (let k = 0; k < idxArr.length; k++) {
      const i = idxArr[k];
      bCol.array[i * 3] = bClean.color[k * 3];
      bCol.array[i * 3 + 1] = bClean.color[k * 3 + 1];
      bCol.array[i * 3 + 2] = bClean.color[k * 3 + 2];
      bSp.array[i * 4] = bClean.skinParam[k * 4];
      bSp.array[i * 4 + 1] = bClean.skinParam[k * 4 + 1];
      bSp.array[i * 4 + 2] = bClean.skinParam[k * 4 + 2];
      bSp.array[i * 4 + 3] = bClean.skinParam[k * 4 + 3];
    }
  }

  const cfg = beardSpec && typeof beardSpec === 'object' && 'enabled' in beardSpec
    ? beardSpec
    : normalizeBeard(beardSpec ?? character.beard ?? character.params?.beard, character.params);
  const mCfg = moustacheSpec && typeof moustacheSpec === 'object' && 'enabled' in moustacheSpec
    ? moustacheSpec
    : (moustacheSpec !== null && moustacheSpec !== undefined
      ? normalizeMoustache(moustacheSpec, cfg, character.params)
      : (cfg.moustacheConfig ?? character.moustache ?? normalizeMoustache(undefined, cfg, character.params)));

  if ((!cfg.enabled && !mCfg.enabled) || character.host.kind === 'robot') {
    hCol.needsUpdate = true;
    hSp.needsUpdate = true;
    if (bCol) bCol.needsUpdate = true;
    if (bSp) bSp.needsUpdate = true;
    return;
  }

  const evalCfg = { ...cfg, moustacheConfig: mCfg };
  const spec = BEARD_STYLES[cfg.style] || BEARD_STYLES.none;
  const mSpec = MOUSTACHE_STYLES[mCfg.style] || MOUSTACHE_STYLES.none;
  const bShadowGain = cfg.enabled ? (spec?.shadowGain ?? 0.85) * clamp(cfg.density, 0.3, 1.5) : 0;
  const mShadowGain = mCfg.enabled ? (mSpec?.shadowGain ?? 0.85) * clamp(mCfg.density, 0.3, 1.5) : 0;
  const ctx = measureBeardContext(people, character);

  const skinLin = character.host.skinColor ?? [0.55, 0.36, 0.25];
  const skinLum = 0.2126 * skinLin[0] + 0.7152 * skinLin[1] + 0.0722 * skinLin[2];
  const isDeepSkin = skinLum < 0.14;
  const darkTint = isDeepSkin
    ? [0.46, 0.42, 0.40] // avoids chalky grey cast on melanin-rich skin
    : [0.42, 0.45, 0.49]; // subtle cool blue-taupe sub-epidermal 5 o'clock shadow
  const greyTint = [0.76, 0.77, 0.79];

  const tintFor = (c) => {
    const hCol = calmHair(new THREE.Color(c.color).toArray());
    const hLum = 0.2126 * hCol[0] + 0.7152 * hCol[1] + 0.0722 * hCol[2];
    const silverBlend = clamp(c.grey * 0.85 + smoothstep(0.14, 0.44, hLum) * 0.92, 0, 0.94);
    return [
      mix(darkTint[0], greyTint[0], silverBlend),
      mix(darkTint[1], greyTint[1], silverBlend),
      mix(darkTint[2], greyTint[2], silverBlend),
    ];
  };
  const bTint = tintFor(cfg);
  const mTint = tintFor(mCfg);

  const applyAtVertex = (colArr, spArr, vi, sv, x, y, z, nx, ny, nz) => {
    if (sv >= 0 && ctx.isExcluded[sv]) return;
    if (y < neckCutY || y > ctx.eyeY + 0.020 * ctx.k || z < ctx.earZ - 0.012 * ctx.k) return;
    const zVal = evalBeardZones(x, y, z, [nx, ny, nz], evalCfg, ctx);
    if (zVal.total <= 0.01) return;

    const bodyMax = Math.max(zVal.soulPatch, zVal.connector, zVal.chin, zVal.cheekJaw, zVal.sideburn);
    const useMoustache = zVal.moustache >= bodyMax && zVal.moustache > 0.01;
    const gain = useMoustache ? mShadowGain : bShadowGain;
    const hasCards = useMoustache ? mSpec.hasCards : spec.hasCards;
    const tint = useMoustache ? mTint : bTint;

    // 3D high-frequency follicle ostia stipple
    const stipple = noise3(x * 420, y * 420, z * 420);
    const fineStip = noise3(x * 780 + 7.1, y * 780, z * 780);
    const cov = clamp(zVal.total * gain * (0.72 + 0.28 * stipple + 0.14 * (fineStip - 0.5)), 0, 0.92);

    // Stronger root bed on denser core styles, softer subtle blue-taupe shadow on 5-o'clock and feathered cheek edges
    const edgeFeather = useMoustache ? smoothstep(0.08, 0.65, zVal.edge) : smoothstep(0.16, 0.85, zVal.edge);
    const coreDarken = hasCards ? mix(0.30, 0.74, edgeFeather) : 0.46;
    const darkenAmt = clamp(cov * coreDarken, 0, 0.76);
    colArr[vi * 3] *= mix(1.0, tint[0], darkenAmt);
    colArr[vi * 3 + 1] *= mix(1.0, tint[1], darkenAmt);
    colArr[vi * 3 + 2] *= mix(1.0, tint[2], darkenAmt);

    // Follicle hair bed scatters diffusely (matte/rough ~0.76..0.84, lower specular oil sheen)
    const targetRough = mix(0.76, 0.84, stipple);
    spArr[vi * 4] = clamp(mix(spArr[vi * 4], targetRough, clamp(cov * 0.85, 0, 0.9)), 0.16, 0.94);
    spArr[vi * 4 + 2] = clamp(spArr[vi * 4 + 2] * (1 - 0.72 * clamp(cov, 0, 1)), 0.02, 0.65);
  };

  // Paint head vertices
  const hPos = hGeo.getAttribute('position');
  const hNorm = hGeo.getAttribute('normal');
  const hSrc = hGeo.userData?.source ?? headMesh.userData?.source;
  for (let i = 0; i < hPos.count; i++) {
    const sv = hSrc ? hSrc[i] : -1;
    applyAtVertex(
      hCol.array,
      hSp.array,
      i,
      sv,
      hPos.getX(i), hPos.getY(i), hPos.getZ(i),
      hNorm ? hNorm.getX(i) : 0, hNorm ? hNorm.getY(i) : 0, hNorm ? hNorm.getZ(i) : 1,
    );
  }
  hCol.needsUpdate = true;
  hSp.needsUpdate = true;

  // Paint sub-rimY upper-neck body vertices seamlessly
  if (bClean && bCol && bSp) {
    const bPos = bGeo.getAttribute('position');
    const bNorm = bGeo.getAttribute('normal');
    const bSrc = bGeo.userData?.source ?? bodyMesh?.userData?.source;
    for (let k = 0; k < bClean.indices.length; k++) {
      const i = bClean.indices[k];
      const sv = bSrc ? bSrc[i] : -1;
      applyAtVertex(
        bCol.array,
        bSp.array,
        i,
        sv,
        bPos.getX(i), bPos.getY(i), bPos.getZ(i),
        bNorm ? bNorm.getX(i) : 0, bNorm ? bNorm.getY(i) : 0, bNorm ? bNorm.getZ(i) : 1,
      );
    }
    bCol.needsUpdate = true;
    bSp.needsUpdate = true;
  }
}

// ---------------------------------------------------------------------------
// 6. Fast Local Cylindrical Face / Neck / Collar Collider
// ---------------------------------------------------------------------------

function buildFaceNeckCollider(people, character, ctx) {
  const garmentsRef = character.garments ?? null;
  const cachedCol = character._faceNeckCollider;
  if (cachedCol && cachedCol._ctx === ctx && cachedCol._garments === garmentsRef) {
    return cachedCol;
  }
  const { k, xMid, eyeY, earZ, earL, chinY, chinZ, mouthY, P } = ctx;
  const cx = xMid;
  const cz = earZ + 0.015 * k;
  const y0 = chinY - 0.18 * k;
  const y1 = chinY - 0.010 * k;

  // 1. Spherical lower-head radial field centered inside the oral/mandibular core so every ray
  //    pierces cheeks, lips, chin tip, AND submental underside cleanly once (no overhang smearing).
  const cHead = [xMid, mouthY + 0.012 * k, earZ + 0.024 * k];
  const earAbsX = Math.abs(earL[0] - xMid);
  const headPts = [];
  for (let v = 0; v < P.length / 3; v++) {
    if (ctx.isExcluded[v]) continue;
    const px = P[v * 3], py = P[v * 3 + 1], pz = P[v * 3 + 2];
    if (py <= chinY - 0.032 * k || py > eyeY + 0.035 * k) continue;
    const isEar = Math.abs(px - xMid) > earAbsX - 0.016 * k && Math.abs(pz - earZ) < 0.030 * k;
    if (isEar) continue;
    const dx = px - cHead[0], dy = py - cHead[1], dz = pz - cHead[2];
    const r = Math.hypot(dx, dy, dz);
    if (r < 0.02 * k) continue;
    headPts.push(dx / r, dy / r, dz / r, r);
  }
  const HP = Float32Array.from(headPts);
  const nHP = HP.length;
  const HG = 8, HG2 = HG * HG;
  const hBins = new Array(HG * HG2);
  const hBinIdx = (v) => Math.max(0, Math.min(HG - 1, ((v + 1) * (HG * 0.5)) | 0));
  for (let o = 0; o < nHP; o += 4) {
    const idx = hBinIdx(HP[o]) * HG2 + hBinIdx(HP[o + 1]) * HG + hBinIdx(HP[o + 2]);
    if (hBins[idx]) hBins[idx].push(o); else hBins[idx] = [o];
  }
  const HW = 72, HV = 44;
  const HR = new Float32Array((HW + 1) * (HV + 1));
  const hInvSig = 1 / 0.0032;
  const hRad0 = 0.284; // sqrt(2 * (1 - 0.960)) = 0.28284
  for (let j = 0; j <= HV; j++) {
    const ph = (j / HV) * Math.PI, cy = Math.cos(ph), sp = Math.sin(ph);
    const y0b = hBinIdx(cy - hRad0), y1b = hBinIdx(cy + hRad0);
    for (let i = 0; i <= HW; i++) {
      const th = (i / HW) * Math.PI * 2, sx = sp * Math.sin(th), sz = sp * Math.cos(th);
      let s = 0, w = 1e-12;
      const x0b = hBinIdx(sx - hRad0), x1b = hBinIdx(sx + hRad0);
      const z0b = hBinIdx(sz - hRad0), z1b = hBinIdx(sz + hRad0);
      for (let bx = x0b; bx <= x1b; bx++) {
        const rx = bx * HG2;
        for (let by = y0b; by <= y1b; by++) {
          const ry = rx + by * HG;
          for (let bz = z0b; bz <= z1b; bz++) {
            const list = hBins[ry + bz];
            if (!list) continue;
            for (let m = 0; m < list.length; m++) {
              const o = list[m];
              const d = sx * HP[o] + cy * HP[o + 1] + sz * HP[o + 2];
              if (d < 0.960) continue;
              const g = Math.exp((d - 1) * hInvSig);
              s += g * HP[o + 3];
              w += g;
            }
          }
        }
      }
      for (let near = 0.960 - 0.45; w <= 1e-6 && near > -1.5; near -= 0.45) {
        for (let o = 0; o < nHP; o += 4) {
          const d = sx * HP[o] + cy * HP[o + 1] + sz * HP[o + 2];
          if (d < near) continue;
          const g = Math.exp((d - 1) * hInvSig);
          s += g * HP[o + 3];
          w += g;
        }
      }
      HR[j * (HW + 1) + i] = s / w;
    }
  }
  const headRadius = (ux, uy, uz) => {
    let a = Math.atan2(ux, uz);
    if (a < 0) a += Math.PI * 2;
    const x = (a / (Math.PI * 2)) * HW;
    const y = (Math.acos(clamp(uy, -1, 1)) / Math.PI) * HV;
    const i = Math.min(HW - 1, x | 0), j = Math.min(HV - 1, y | 0);
    const fx = x - i, fy = y - j, o = j * (HW + 1) + i;
    return mix(mix(HR[o], HR[o + 1], fx), mix(HR[o + HW + 1], HR[o + HW + 2], fx), fy);
  };

  // 2. Lower neck & garment collar cylindrical radius map (strictly neck cylinder, never shoulders)
  const NT = 96, NY = 48;
  const R = new Float32Array(NT * NY);
  const splatNeck = (px, py, pz, margin = 0) => {
    if (py < y0 || py > y1 || Math.abs(px - cx) > 0.064 * k) return;
    const dx = px - cx, dz = pz - cz;
    const r = Math.hypot(dx, dz) + margin;
    if (r > 0.072 * k) return;
    let th = Math.atan2(dx, dz);
    if (th < 0) th += Math.PI * 2;
    const ti = Math.floor((th / (Math.PI * 2)) * NT) % NT;
    const yi = clamp(Math.round(((py - y0) / (y1 - y0)) * (NY - 1)), 0, NY - 1);
    for (let dt = -1; dt <= 1; dt++) {
      const t = (ti + dt + NT) % NT;
      for (let dy = -1; dy <= 1; dy++) {
        const y = yi + dy;
        if (y < 0 || y >= NY) continue;
        const o = y * NT + t;
        if (r > R[o]) R[o] = r;
      }
    }
  };
  // 3. Anterior 2D throat/collar/sternum Z-map so hanging long beards drape forward over the chest
  const NX = 40, xSpan = 0.095 * k;
  const FZ = new Float32Array(NX * NY).fill(-Infinity);
  const splatFront = (px, py, pz, margin = 0) => {
    if (py < y0 || py > y1 || Math.abs(px - cx) > xSpan || pz <= cz - 0.010 * k) return;
    const xi = clamp(Math.round((((px - cx) / xSpan) * 0.5 + 0.5) * (NX - 1)), 0, NX - 1);
    const yi = clamp(Math.round(((py - y0) / (y1 - y0)) * (NY - 1)), 0, NY - 1);
    const zVal = pz + margin;
    for (let dx = -1; dx <= 1; dx++) {
      const x = xi + dx;
      if (x < 0 || x >= NX) continue;
      for (let dy = -1; dy <= 1; dy++) {
        const y = yi + dy;
        if (y < 0 || y >= NY) continue;
        const o = y * NX + x;
        if (zVal > FZ[o]) FZ[o] = zVal;
      }
    }
  };
  for (let v = 0; v < P.length / 3; v++) {
    if (ctx.isExcluded[v]) continue;
    const px = P[v * 3], py = P[v * 3 + 1], pz = P[v * 3 + 2];
    if (py < chinY - 0.016 * k || pz < chinZ - 0.034 * k) {
      splatNeck(px, py, pz, 0);
      splatFront(px, py, pz, 0);
    }
  }
  for (const m of character.garments ?? []) {
    if (!/^(top|inner|dress|scarf|vest)$/.test(m.name)) continue;
    const gp = m.geometry?.getAttribute('position')?.array;
    if (!gp) continue;
    for (let i = 0; i < gp.length; i += 3) {
      if (gp[i + 1] > y0 && gp[i + 1] <= y1 && Math.abs(gp[i] - cx) < 0.18) {
        splatNeck(gp[i], gp[i + 1], gp[i + 2], 0.0018 * k);
        splatFront(gp[i], gp[i + 1], gp[i + 2], 0.0020 * k);
      }
    }
  }
  const tmp = new Float32Array(R.length);
  for (let pass = 0; pass < 2; pass++) {
    tmp.set(R);
    for (let y = 1; y < NY - 1; y++) {
      for (let t = 0; t < NT; t++) {
        const tl = (t - 1 + NT) % NT, tr = (t + 1) % NT;
        const o = y * NT + t;
        const avg = (tmp[o] * 2 + tmp[y * NT + tl] + tmp[y * NT + tr] + tmp[(y - 1) * NT + t] + tmp[(y + 1) * NT + t]) / 6;
        R[o] = Math.max(tmp[o] * 0.96, avg);
      }
    }
  }
  const ftmp = new Float32Array(FZ.length);
  for (let pass = 0; pass < 2; pass++) {
    ftmp.set(FZ);
    for (let y = 1; y < NY - 1; y++) {
      for (let x = 1; x < NX - 1; x++) {
        const o = y * NX + x;
        let maxN = ftmp[o], sum = 0, cnt = 0;
        for (const no of [o, o - 1, o + 1, o - NX, o + NX]) {
          if (ftmp[no] > -1) {
            if (ftmp[no] > maxN) maxN = ftmp[no];
            sum += ftmp[no];
            cnt++;
          }
        }
        if (cnt > 0) FZ[o] = Math.max(maxN * 0.995, sum / cnt);
      }
    }
  }
  const neckRadiusAt = (px, py, pz) => {
    if (py > y1 + 0.004 * k || py < y0) return 0;
    const dx = px - cx, dz = pz - cz;
    let th = Math.atan2(dx, dz);
    if (th < 0) th += Math.PI * 2;
    const fx = (th / (Math.PI * 2)) * NT;
    const fy = clamp(((py - y0) / (y1 - y0)) * (NY - 1), 0, NY - 1.001);
    const i0 = Math.floor(fx) % NT, i1 = (i0 + 1) % NT, ax = fx - Math.floor(fx);
    const j0 = Math.floor(fy), j1 = j0 + 1, ay = fy - j0;
    return mix(mix(R[j0 * NT + i0], R[j0 * NT + i1], ax), mix(R[j1 * NT + i0], R[j1 * NT + i1], ax), ay);
  };
  const frontZAt = (px, py) => {
    if (py > y1 + 0.004 * k || py < y0 || Math.abs(px - cx) > xSpan) return -Infinity;
    const fx = clamp((((px - cx) / xSpan) * 0.5 + 0.5) * (NX - 1), 0, NX - 1.001);
    const fy = clamp(((py - y0) / (y1 - y0)) * (NY - 1), 0, NY - 1.001);
    const i0 = Math.floor(fx), i1 = i0 + 1, ax = fx - i0;
    const j0 = Math.floor(fy), j1 = j0 + 1, ay = fy - j0;
    const v00 = FZ[j0 * NX + i0], v10 = FZ[j0 * NX + i1], v01 = FZ[j1 * NX + i0], v11 = FZ[j1 * NX + i1];
    if (v00 < -1 || v10 < -1 || v01 < -1 || v11 < -1) {
      return Math.max(v00, v10, v01, v11);
    }
    return mix(mix(v00, v10, ax), mix(v01, v11, ax), ay);
  };

  const colObj = { _ctx: ctx, _garments: garmentsRef, cHead, cx, cz, y0, y1, headRadius, neckRadiusAt, frontZAt };
  character._faceNeckCollider = colObj;
  return colObj;
}

// ---------------------------------------------------------------------------
// 7. Follicle Sampling, Master Guide Tracing & Multi-Layer Ribbon Builder
// ---------------------------------------------------------------------------

function sampleExteriorFollicles(ctx, count, densityFn, r, edgeAccept = 0.25) {
  const { P, N, extTris } = ctx;
  const nTri = extTris.length / 3;
  if (!nTri || count <= 0) return [];

  const cum = new Float64Array(nTri);
  let tot = 0;
  for (let t = 0; t < nTri; t++) {
    const a = extTris[t * 3], b = extTris[t * 3 + 1], c = extTris[t * 3 + 2];
    const mx = (P[a * 3] + P[b * 3] + P[c * 3]) / 3;
    const my = (P[a * 3 + 1] + P[b * 3 + 1] + P[c * 3 + 1]) / 3;
    const mz = (P[a * 3 + 2] + P[b * 3 + 2] + P[c * 3 + 2]) / 3;
    const mnx = (N[a * 3] + N[b * 3] + N[c * 3]) / 3;
    const mny = (N[a * 3 + 1] + N[b * 3 + 1] + N[c * 3 + 1]) / 3;
    const mnz = (N[a * 3 + 2] + N[b * 3 + 2] + N[c * 3 + 2]) / 3;
    const z = densityFn(mx, my, mz, [mnx, mny, mnz]);
    if (z.total > 0.005) {
      const e = [P[b * 3] - P[a * 3], P[b * 3 + 1] - P[a * 3 + 1], P[b * 3 + 2] - P[a * 3 + 2]];
      const f = [P[c * 3] - P[a * 3], P[c * 3 + 1] - P[a * 3 + 1], P[c * 3 + 2] - P[a * 3 + 2]];
      tot += len3(cross(e, f)) * (0.2 + z.total);
    }
    cum[t] = tot;
  }
  if (!tot) return [];

  const out = [];
  const maxTries = Math.max(200, Math.round(count * 10));
  for (let tries = 0; out.length < count && tries < maxTries; tries++) {
    const target = r() * tot;
    let lo = 0, hi = nTri - 1;
    while (lo < hi) {
      const m = (lo + hi) >> 1;
      if (cum[m] < target) lo = m + 1; else hi = m;
    }
    let u = r(), v = r();
    if (u + v > 1) { u = 1 - u; v = 1 - v; }
    const b0 = 1 - u - v, b1 = u, b2 = v;
    const v0 = extTris[lo * 3], v1 = extTris[lo * 3 + 1], v2 = extTris[lo * 3 + 2];
    const px = P[v0 * 3] * b0 + P[v1 * 3] * b1 + P[v2 * 3] * b2;
    const py = P[v0 * 3 + 1] * b0 + P[v1 * 3 + 1] * b1 + P[v2 * 3 + 1] * b2;
    const pz = P[v0 * 3 + 2] * b0 + P[v1 * 3 + 2] * b1 + P[v2 * 3 + 2] * b2;
    const nrm = unit([
      N[v0 * 3] * b0 + N[v1 * 3] * b1 + N[v2 * 3] * b2,
      N[v0 * 3 + 1] * b0 + N[v1 * 3 + 1] * b1 + N[v2 * 3 + 1] * b2,
      N[v0 * 3 + 2] * b0 + N[v1 * 3 + 2] * b1 + N[v2 * 3 + 2] * b2,
    ]);
    const z = densityFn(px, py, pz, nrm);
    if (z.total > 0.01 && r() < edgeAccept + (1 - edgeAccept) * Math.min(1, z.total)) {
      out.push({ root: [px, py, pz], nrm, zone: z, zoneName: dominantZone(z), tri: [v0, v1, v2], bary: [b0, b1, b2] });
    }
  }
  return out;
}

/** Tufts of a beard are soft and cohesive: `SLIM` times the width of a style's lock, and `MANY` times as many. */
const SLIM = 0.82, MANY = 1.9;

function dominantZone(z) {
  let name = 'cheek', best = z.cheekJaw;
  if (z.moustache > best) { name = 'moustache'; best = z.moustache; }
  if (z.soulPatch > best) { name = 'soulPatch'; best = z.soulPatch; }
  if (z.connector > best) { name = 'connector'; best = z.connector; }
  if (z.chin > best) { name = 'chin'; best = z.chin; }
  if (z.sideburn > best) { name = 'sideburn'; best = z.sideburn; }
  return name;
}

function regionalLength(zoneName, x, y, spec, ctx, cfg, mSpec = null, mCfg = null) {
  const { k, chinY, mouthY, mouthHalfW, mouthMidX, upLipY } = ctx;
  const scale = k * cfg.length;
  if (zoneName === 'moustache') {
    const ms = mSpec || MOUSTACHE_STYLES.natural;
    const mc = mCfg || cfg;
    const mScale = k * (mc.length ?? cfg.length);
    const amx = Math.abs(x - mouthMidX);
    const base = (ms.len ?? spec?.len?.moustache ?? 0.0115) * mScale;
    // Horseshoe vertical pipes below oral corner
    if (ms.pipes && y < mouthY - 0.002 * k) {
      return base * 0.92;
    }
    // Waxed handlebar / english wings stretch laterally into full sculpted wing tips
    if (ms.waxCurl || ms.waxPoint) {
      const centralTrim = Math.min(base * 0.72, Math.max(0.0042 * k, (y - upLipY(x)) + 0.0014 * k));
      const wingT = smoothstep(mouthHalfW * 0.40, mouthHalfW * 0.96, amx);
      return mix(centralTrim, base + (ms.wingReach ?? 0.018) * 1.15 * mScale, wingT);
    }
    if (ms.isStubble) return base;
    // Shingled upper-lip trim blended by trimClean
    const overhang = (ms.trimOverhang ?? 0.0010) * k + (ms.wingDrop ?? 0) * k * smoothstep(mouthHalfW * 0.72, mouthHalfW * 1.12, amx);
    const yTrim = upLipY(x) - overhang;
    const distToTrim = Math.max(0.0025 * k, y - yTrim);
    const clean = ms.trimClean ?? 0.70;
    const isWing = smoothstep(mouthHalfW * 0.72, mouthHalfW * 1.12, amx);
    if (ms.style === 'walrus' || (cfg.style === 'long' && !mSpec)) {
      return mix(base, distToTrim + base * 0.35, clean * (1 - 0.55 * isWing));
    }
    return mix(base, Math.min(base, distToTrim + base * 0.22), clean * (1 - 0.45 * isWing));
  }
  const L = spec.len;
  if (zoneName === 'soulPatch') return L.soulPatch * scale;
  if (zoneName === 'connector') return L.connector * scale;
  if (zoneName === 'chin') return L.chin * scale;
  if (zoneName === 'sideburn') return L.sideburn * scale;
  // Blend cheek -> jaw smoothly downward toward mandible border
  const jawBlend = 1 - smoothstep(chinY + 0.014 * k, mouthY + 0.004 * k, y);
  return mix(L.cheek, L.jaw, jawBlend) * scale;
}

function buildWaxedWingGuides(ctx, collider, mCfg, mSpec) {
  if (!mSpec || (!mSpec.waxCurl && !mSpec.waxPoint)) return null;
  const { k, mouthMidX, mouthY, mouthHalfW, mouthZ } = ctx;
  const N = 24;
  const wax = mCfg.wax ?? 1.0;
  const mLen = mCfg.length ?? 1.0;
  const reach = (mSpec.wingReach ?? 0.018) * k * mLen;

  const pushProud = (px, py, pz, extra = 0.0022) => {
    const ch = collider.cHead;
    const ex = px - ch[0], ey = py - ch[1], ez = pz - ch[2];
    const er = Math.hypot(ex, ey, ez) || 1e-6;
    const ux = ex / er, uy = ey / er, uz = ez / er;
    const want = collider.headRadius(ux, uy, uz) + extra * k;
    if (er < want) {
      return [ch[0] + ux * want, ch[1] + uy * want, ch[2] + uz * want];
    }
    return [px, py, pz];
  };

  const makeSide = (side) => {
    const pts = [];
    for (let i = 0; i < N; i++) {
      const t = i / (N - 1);
      let gx, gy, gz;
      if (mSpec.waxCurl) {
        // Handlebar: sweep smoothly outward across cheek then spiral upward & inward
        const uOut = smoothstep(0, 0.58, t);
        const uCurl = clamp((t - 0.48) / 0.52, 0, 1);
        const xBase = mouthMidX + side * (mouthHalfW * 0.80 + reach * uOut);
        const yBase = mouthY + 0.0020 * k - 0.0022 * k * Math.sin(clamp(t / 0.54, 0, 1) * Math.PI * 0.72);
        const theta = uCurl * Math.PI * (1.28 + 0.22 * wax);
        const rCurl = (mSpec.curlHeight ?? 0.010) * 0.52 * k * mLen * (0.78 + 0.22 * wax);
        gx = xBase + side * Math.sin(theta) * rCurl * 0.58;
        gy = yBase + (1 - Math.cos(theta)) * rCurl;
        gz = mouthZ - 0.006 * k * uOut + 0.0032 * k * uCurl;
        pts.push(pushProud(gx, gy, gz, 0.0024 + 0.0012 * uCurl));
      } else {
        // English: taut horizontal sweep into crisp slightly upturned waxed needle point
        gx = mouthMidX + side * (mouthHalfW * 0.80 + reach * t);
        gy = mouthY + 0.0022 * k + (mSpec.tipLift ?? 0.0035) * k * (t ** 1.45) * (0.60 + 0.40 * wax);
        gz = mouthZ - 0.007 * k * t + 0.0020 * k * t;
        pts.push(pushProud(gx, gy, gz, 0.0025 + 0.0008 * t));
      }
    }
    return pts;
  };

  return { L: makeSide(1), R: makeSide(-1) };
}

function regionalCombDirection(root, nrm, zoneName, ctx, isStubble, mSpec = null) {
  const { k, xMid, mouthMidX, mouthY, mouthHalfW } = ctx;
  const x = root[0], dx = x - xMid, dxM = x - mouthMidX, adxM = Math.abs(dxM);
  const side = dxM >= 0 ? 1 : -1;

  let comb;
  if (zoneName === 'moustache') {
    if (mSpec?.pipes && root[1] < mouthY - 0.002 * k) {
      // Horseshoe vertical pipe: comb strictly downward along corner pillar
      comb = [side * 0.06, -1.0, 0.04];
    } else if (mSpec?.style === 'walrus') {
      comb = [side * (mSpec.sweep ?? 0.20) * smoothstep(0.002 * k, mouthHalfW * 0.95, adxM), -1.0, 0.03];
    } else if (mSpec?.waxCurl || mSpec?.waxPoint) {
      const u = smoothstep(0.0, mouthHalfW * 0.42, adxM);
      comb = [side * (0.96 * u), mix(-0.68, -0.05, u), 0.06];
    } else {
      const sweep = (mSpec?.sweep ?? 0.66) * smoothstep(0.0, mouthHalfW * 0.62, adxM);
      comb = [side * sweep, -0.86, 0.05];
    }
  } else if (zoneName === 'chin' || zoneName === 'soulPatch') {
    // Downward and slightly forward along the mental protuberance
    comb = [-Math.sign(dx || 1) * Math.min(0.18, Math.abs(dx) / (0.04 * k)), -1.0, 0.16];
  } else if (zoneName === 'connector') {
    comb = [side * 0.12, -1.0, -0.05];
  } else {
    // Cheeks, jaw & sideburns: sweep downward & gently inward/forward along mandible toward chin (never outward!)
    const inward = -Math.sign(dx || 1) * (0.14 + 0.12 * smoothstep(0.045 * k, 0.072 * k, Math.abs(dx)));
    comb = [inward, -0.94, 0.26];
  }

  const tang = unit(flat(comb, nrm));
  const lift = isStubble ? 0.42 : (mSpec?.style === 'walrus' ? 0.03 : (zoneName === 'moustache' ? 0.08 : 0.09));
  return unit(add(tang, nrm, lift));
}

function traceBeardStrand(ctx, collider, follicle, opt) {
  const { k, mouthMidX, mouthY, mouthHalfW, upLipY } = ctx;
  const { root, nrm, zoneName } = follicle;
  const rows = opt.rows;
  const SUB = rows <= 2 ? 1 : 2;
  const steps = rows * SUB;
  const length = opt.length;
  const ds = length / steps;
  const layer = opt.layer;
  const vol = opt.vol;
  const mSpec = opt.mSpec ?? null;
  const isMoustache = zoneName === 'moustache';
  const isPipe = Boolean(isMoustache && mSpec?.pipes && root[1] < mouthY - 0.002 * k);
  const isWalrus = Boolean(isMoustache && mSpec?.style === 'walrus');
  const wingGuide = isMoustache && !isPipe ? (opt.wingGuide ?? null) : null;
  const side = root[0] >= mouthMidX ? 1 : -1;
  const wingPts = wingGuide ? (side >= 0 ? wingGuide.L : wingGuide.R) : null;
  const wingPullScale = wingPts
    ? smoothstep(mouthHalfW * 0.34, mouthHalfW * 0.72, Math.abs(root[0] - mouthMidX))
    : 0;
  const isLongHanging = !wingPts && length > 0.032 * k;

  const p = [root[0] + nrm[0] * 0.00035 * k, root[1] + nrm[1] * 0.00035 * k, root[2] + nrm[2] * 0.00035 * k];
  const pts = [p.slice()];
  let d = regionalCombDirection(root, nrm, zoneName, ctx, !!opt.isStubble, mSpec);
  d = unit([d[0] + opt.jitter[0], d[1] + opt.jitter[1], d[2] + opt.jitter[2]]);

  const gravityStrength = wingPts
    ? 0.0
    : (isWalrus
      ? 0.94
      : (isMoustache && !isPipe
        ? (length > 0.015 * k ? 0.24 : 0.10)
        : (isLongHanging ? 0.88 : 0.36)));

  for (let s = 1; s <= steps; s++) {
    const t = s / steps;
    const pPrev = p.slice();

    // Smooth gravity transition down the shaft (converging proportionally without crossing xMid)
    const gravW = gravityStrength * smoothstep(0.05, 0.48, t);
    const turn = isWalrus ? 0.30 : (isLongHanging ? 0.34 * clamp(ds / (0.006 * k), 0.7, 1.4) : 0.16);
    const targetX = ctx.xMid + (root[0] - ctx.xMid) * (isLongHanging ? 0.56 : 0.78);
    const pullX = !isMoustache
      ? clamp((targetX - p[0]) / Math.max(0.018 * k, length * 0.55), -0.22, 0.22)
      : 0;
    const tgt = isWalrus
      ? unit([Math.sign(p[0] - mouthMidX || 1) * 0.10 * smoothstep(0, mouthHalfW, Math.abs(p[0] - mouthMidX)), -1.0, -0.05])
      : (isMoustache && !isPipe && !wingPts && Math.abs(p[0] - mouthMidX) < mouthHalfW * 0.96
        ? unit([Math.sign(p[0] - mouthMidX || 1) * (mSpec?.sweep ?? 0.66) * smoothstep(0, mouthHalfW * 0.62, Math.abs(p[0] - mouthMidX)), -0.86, 0.05])
        : unit([
          mix(d[0] * (1 - 0.85 * gravW), pullX + opt.splayX * 0.10, gravW),
          mix(d[1], -1.0, gravW),
          mix(d[2] * (1 - 0.70 * gravW), opt.splayZ * 0.12 + (isLongHanging ? 0.03 : 0.01), gravW),
        ]));
    d = unit([mix(d[0], tgt[0], clamp(turn, 0.05, 0.55)), mix(d[1], tgt[1], clamp(turn, 0.05, 0.55)), mix(d[2], tgt[2], clamp(turn, 0.05, 0.55))]);

    p[0] += d[0] * ds;
    p[1] += d[1] * ds;
    p[2] += d[2] * ds;

    // Guide handlebar/english wing strands cleanly along the 3D waxed wing curve
    if (wingPts && wingPullScale > 0.02) {
      const uStart = clamp((Math.abs(root[0] - mouthMidX) - mouthHalfW * 0.35) / (mouthHalfW * 0.85), 0, 0.38);
      const gf = mix(uStart, 1.0, t) * (wingPts.length - 1);
      const gi0 = Math.min(wingPts.length - 2, Math.floor(gf));
      const ga = gf - gi0;
      const gx = mix(wingPts[gi0][0], wingPts[gi0 + 1][0], ga);
      const gy = mix(wingPts[gi0][1], wingPts[gi0 + 1][1], ga);
      const gz = mix(wingPts[gi0][2], wingPts[gi0 + 1][2], ga);
      const pull = wingPullScale * 0.90 * smoothstep(0.04, 0.45, t);
      const offSpread = (1 - smoothstep(0.25, 0.95, t)) * opt.layer * 0.0014 * k;
      p[0] = mix(p[0], gx, pull);
      p[1] = mix(p[1], gy + (opt.splayX * 0.4) * offSpread, pull);
      p[2] = mix(p[2], gz + offSpread, pull);
    }

    // Keep winged handlebar/english lateral strands cleanly above oral corner bend
    if (wingPts && Math.abs(p[0] - mouthMidX) > mouthHalfW * 0.72 && p[1] < mouthY + 0.0002 * k) {
      p[1] = mouthY + 0.0002 * k;
    }

    // Keep beard strands tucked smoothly forward of ears (never clip tragus or earlobe)
    if (!isMoustache && p[1] > ctx.earY - 0.032 * k && p[1] < ctx.earY + 0.028 * k && Math.abs(p[0] - ctx.xMid) > 0.052 * k) {
      const minZ = ctx.earZ + 0.016 * k;
      if (p[2] < minZ) p[2] = mix(p[2], minZ, 0.85);
    }

    // 1. Spherical lower-head radial clearance (above chin bottom; smooth single-valued chin/submental curve)
    const minClear = wingPts
      ? (0.0022 + 0.0012 * layer * (1 - 0.5 * t)) * k
      : (isWalrus
        ? (0.00035 + layer * 0.0016 * smoothstep(0, 0.5, t)) * k
        : (0.0003 + layer * vol * smoothstep(0, 0.55, t)) * k + (opt.flyOffset ?? 0) * k * Math.sin(Math.PI * t));
    if (p[1] > ctx.chinY - 0.014 * k) {
      const ch = collider.cHead;
      const ex = p[0] - ch[0], ey = p[1] - ch[1], ez = p[2] - ch[2];
      const er = Math.hypot(ex, ey, ez) || 1e-6;
      const ux = ex / er, uy = ey / er, uz = ez / er;
      const want = collider.headRadius(ux, uy, uz) + minClear;
      if (er < want) {
        const push = wingPts ? (want - er) : Math.min(want - er, 0.85 * ds);
        p[0] += ux * push;
        p[1] += uy * push;
        p[2] += uz * push;
      }
    }

    // 2. Anterior throat/collar/sternum drape + restricted neck cylinder (never catches shoulders)
    if ((!isMoustache || isPipe) && p[1] < ctx.chinY - 0.010 * k) {
      const zSurf = collider.frontZAt(p[0], p[1]);
      if (zSurf > -1 && p[2] < zSurf + minClear * 0.80) {
        p[2] += Math.min(zSurf + minClear * 0.80 - p[2], 0.90 * ds);
      }
      if (p[1] > ctx.neckY - 0.012 * k && Math.abs(p[0] - collider.cx) < 0.058 * k) {
        const dx = p[0] - collider.cx, dz = p[2] - collider.cz;
        const rNow = Math.hypot(dx, dz) || 1e-6;
        const rSurf = collider.neckRadiusAt(p[0], p[1], p[2]);
        if (rSurf > 0.01 && rNow < rSurf + minClear * 0.72) {
          const push = Math.min(rSurf + minClear * 0.72 - rNow, 0.95 * ds);
          p[0] += (dx / rNow) * push;
          p[2] += (dz / rNow) * push;
        }
      }
    }

    // 3. Moustache lip-clearance guard: keep non-walrus moustaches clear of central oral aperture
    if (isMoustache && !isPipe && Math.abs(p[0] - mouthMidX) < mouthHalfW * 0.94) {
      if (isWalrus) {
        const minY = mouthY - 0.0105 * k;
        if (p[1] < minY) p[1] = minY;
      } else {
        const minY = Math.max(mouthY + 0.0008 * k, upLipY(p[0]) - 0.0020 * k);
        if (p[1] < minY) {
          p[1] = minY;
          p[0] += Math.sign(p[0] - mouthMidX || 1) * ds * 0.6;
        }
      }
    }

    // Carry forward pushed motion direction to prevent sawtooth hooks over collars
    const mv = [p[0] - pPrev[0], p[1] - pPrev[1], p[2] - pPrev[2]];
    const ml = len3(mv);
    if (ml > 0.15 * ds) {
      d = unit([mix(d[0], mv[0] / ml, 0.5), mix(d[1], mv[1] / ml, 0.5), mix(d[2], mv[2] / ml, 0.5)]);
    }

    if (s % SUB === 0) pts.push(p.slice());
  }
  return pts;
}

class BeardBuilder {
  constructor(ctx, neckY) {
    this.ctx = ctx;
    this.neckY = neckY;
    this.P = [];
    this.N = [];
    this.UV = [];
    this.C = [];
    this.BT = []; // vec4(tx, ty, tz, layer)
    this.I = [];
    this.SI = [];
    this.SW = [];
    // Per-ribbon binding metadata for live FACS expression sync
    this.tri = [];
    this.bary = [];
    this.zone = [];
    this.len = [];
    this.vStart = [];
    this.vCount = [];
  }

  addRibbon(pts, follicle, {
    width, col = 0, layer = 0.5, roll = 0, twist = 0, taper = 0.80,
    rootColor, tipColor, rootAO = 0.72, curlAmp = 0, curlTurns = 0, phase = 0,
    length = 0.01, zoneId = 1,
  }) {
    const rows = pts.length - 1;
    if (rows < 1) return;
    const base = this.P.length / 3;
    const u0 = col * 0.25 + 0.004;
    const u1 = col * 0.25 + 0.246;
    const k = this.ctx.k;
    const fNrm = follicle.nrm;
    const arc = [0];
    for (let i = 1; i <= rows; i++) {
      arc.push(arc[i - 1] + len3([pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1], pts[i][2] - pts[i - 1][2]]));
    }
    const total = arc[rows] || 1e-9;

    for (let i = 0; i <= rows; i++) {
      const t = arc[i] / total;
      let p = pts[i];
      const a = pts[Math.max(0, i - 1)], b = pts[Math.min(rows, i + 1)];
      const tang = unit([b[0] - a[0], b[1] - a[1], b[2] - a[2]]);
      const outBase = i < 2 ? fNrm : unit([p[0] - this.ctx.xMid, 0.1 * (p[1] - this.ctx.chinY), Math.max(0.02, p[2] - this.ctx.earZ)]);
      let n = flat(outBase, tang);
      if (len3(n) < 1e-4) n = flat([0, 0, 1], tang);
      n = unit(n);
      let side = unit(cross(tang, n));

      const ang = roll + twist * t;
      if (ang) {
        const ca = Math.cos(ang), sa = Math.sin(ang);
        const n2 = [n[0] * ca + side[0] * sa, n[1] * ca + side[1] * sa, n[2] * ca + side[2] * sa];
        side = [side[0] * ca - n[0] * sa, side[1] * ca - n[1] * sa, side[2] * ca - n[2] * sa];
        n = n2;
      }

      // 3D helical coil / androgenic crinkle along ribbon Frenet frame
      if (curlAmp > 0 && i > 0) {
        const w = curlTurns * Math.PI * 2 * t + phase;
        const amp = curlAmp * k * smoothstep(0.05, 0.45, t);
        p = [
          p[0] + side[0] * Math.cos(w) * amp + n[0] * Math.sin(w) * amp * 0.72,
          p[1] + side[1] * Math.cos(w) * amp + n[1] * Math.sin(w) * amp * 0.72,
          p[2] + side[2] * Math.cos(w) * amp + n[2] * Math.sin(w) * amp * 0.72,
        ];
      }

      const fan = smoothstep(0, Math.min(0.32 * total, 0.006 * k), arc[i]);
      const hw = 0.5 * width * (0.62 + 0.38 * fan) * (1 - taper * (t ** 1.55));
      const m = unit(add(n, outBase, 1.4));
      const nl = unit(add(m, side, -0.18));
      const nr = unit(add(m, side, 0.18));

      this.P.push(
        p[0] - side[0] * hw, p[1] - side[1] * hw, p[2] - side[2] * hw,
        p[0] + side[0] * hw, p[1] + side[1] * hw, p[2] + side[2] * hw,
      );
      this.N.push(nl[0], nl[1], nl[2], nr[0], nr[1], nr[2]);
      this.UV.push(u0, t, u1, t);
      this.BT.push(tang[0], tang[1], tang[2], layer, tang[0], tang[1], tang[2], layer);

      const layerAO = 0.66 + 0.34 * smoothstep(0, 0.92, layer);
      const rootEnv = rootAO + (1 - rootAO) * smoothstep(0, 0.30, t);
      const gain = layerAO * rootEnv;
      const cr = mix(rootColor[0], tipColor[0], t) * gain;
      const cg = mix(rootColor[1], tipColor[1], t) * gain;
      const cb = mix(rootColor[2], tipColor[2], t) * gain;
      this.C.push(cr, cg, cb, cr, cg, cb);

      // Head-anchored above neckY + 0.025; smooth drape to Neck/Spine2 below for long beards
      const wh = length > 0.035 * k ? smoothstep(this.neckY - 0.035, this.neckY + 0.025, p[1]) : 1.0;
      const bHead = BONE.Bip01_Head, bNeck = BONE.Bip01_Neck, bSpine = BONE.Bip01_Spine2;
      if (wh >= 0.999) {
        this.SI.push(bHead, 0, 0, 0, bHead, 0, 0, 0);
        this.SW.push(1, 0, 0, 0, 1, 0, 0, 0);
      } else {
        const wn = (1 - wh) * 0.38, ws = (1 - wh) * 0.62, s = (wh + wn + ws) || 1;
        let i0, w0, i1, w1, i2, w2;
        if (wh >= ws) { i0 = bHead; w0 = wh / s; i1 = bSpine; w1 = ws / s; i2 = bNeck; w2 = wn / s; }
        else if (wh >= wn) { i0 = bSpine; w0 = ws / s; i1 = bHead; w1 = wh / s; i2 = bNeck; w2 = wn / s; }
        else if (wh > 0) { i0 = bSpine; w0 = ws / s; i1 = bNeck; w1 = wn / s; i2 = bHead; w2 = wh / s; }
        else { i0 = bSpine; w0 = ws / s; i1 = bNeck; w1 = wn / s; i2 = 0; w2 = 0; }
        this.SI.push(i0, i1, i2, 0, i0, i1, i2, 0);
        this.SW.push(w0, w1, w2, 0, w0, w1, w2, 0);
      }

      if (i > 0) {
        const v0 = base + (i - 1) * 2;
        this.I.push(v0, v0 + 1, v0 + 2, v0 + 1, v0 + 3, v0 + 2);
      }
    }

    this.tri.push(follicle.tri[0], follicle.tri[1], follicle.tri[2]);
    this.bary.push(follicle.bary[0], follicle.bary[1], follicle.bary[2]);
    this.zone.push(zoneId);
    this.len.push(length);
    this.vStart.push(base);
    this.vCount.push((rows + 1) * 2);
  }

  buildMesh(name, skeleton, { alphaTest, kind, renderOrder = 0, mStyle = '' }) {
    if (!this.I.length) return null;
    const si = new Uint16Array(this.SI);
    const sw = new Float32Array(this.SW);

    const posArr = new Float32Array(this.P);
    const normArr = new Float32Array(this.N);
    const tangArr = new Float32Array(this.BT);

    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(posArr, 3));
    g.setAttribute('normal', new THREE.BufferAttribute(normArr, 3));
    g.setAttribute('uv', new THREE.Float32BufferAttribute(this.UV, 2));
    g.setAttribute('color', new THREE.Float32BufferAttribute(this.C, 3));
    g.setAttribute('beardTang', new THREE.BufferAttribute(tangArr, 4));
    g.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(si, 4));
    g.setAttribute('skinWeight', new THREE.Float32BufferAttribute(sw, 4));
    g.setIndex(new THREE.Uint32BufferAttribute(this.I, 1));

    g.userData.beardBind = {
      count: this.vStart.length,
      mStyle,
      tri: Int32Array.from(this.tri),
      bary: Float32Array.from(this.bary),
      zone: Uint8Array.from(this.zone),
      len: Float32Array.from(this.len),
      vStart: Int32Array.from(this.vStart),
      vCount: Int32Array.from(this.vCount),
      restPos: posArr.slice(),
      restNorm: normArr.slice(),
      restTang: tangArr.slice(),
    };

    const { mat, depthMat } = createBeardStrandMaterial({ alphaTest, kind });
    const mesh = skinned(g, mat, skeleton, name);
    mesh.customDepthMaterial = depthMat;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    mesh.renderOrder = renderOrder;
    mesh.userData.isBeard = true;
    return mesh;
  }
}

/**
 * Sample per-follicle melanin root/tip colors with natural pheomelanin warmth and anatomical
 * salt-and-pepper greying (stronger on anterolateral chin pillars and sideburns).
 */
function sampleStrandColor(follicle, zoneName, baseLin, hiLin, cfg, ctx, r) {
  const { k, mouthMidX } = ctx;
  const adxM = Math.abs(follicle.root[0] - mouthMidX);
  let greyBias = 1.0;
  if (zoneName === 'sideburn') greyBias = 1.35;
  else if (zoneName === 'chin' && adxM > 0.008 * k && adxM < 0.028 * k) greyBias = 1.35;
  else if (zoneName === 'moustache' || zoneName === 'cheek') greyBias = 0.80;

  const isGrey = cfg.grey > 0.001 && r() < clamp(cfg.grey * greyBias, 0, 0.96);
  if (isGrey) {
    // Scale silver linear luminance smoothly relative to baseLin so dark hair greys into
    // natural cool pewter/ash-silver (clearly brighter without glowing zebra-white stripes).
    const baseLum = 0.2126 * baseLin[0] + 0.7152 * baseLin[1] + 0.0722 * baseLin[2];
    const mixAmt = 0.50 + 0.50 * r();
    const sv = mix(0.075, 0.28, smoothstep(0.01, 0.22, baseLum)) * (0.78 + 0.48 * r());
    const sr = sv * 0.95;
    const sg = sv * 0.97;
    const sb = sv * 1.04;
    const rootColor = [
      mix(baseLin[0] * 1.2, sr * 0.86, mixAmt),
      mix(baseLin[1] * 1.2, sg * 0.86, mixAmt),
      mix(baseLin[2] * 1.2, sb * 0.86, mixAmt),
    ];
    const tipColor = [
      mix(baseLin[0] * 1.35, sr, mixAmt),
      mix(baseLin[1] * 1.35, sg, mixAmt),
      mix(baseLin[2] * 1.35, sb, mixAmt),
    ];
    return { rootColor, tipColor };
  }

  const jit = 0.82 + 0.36 * r();
  const rootColor = [baseLin[0] * jit, baseLin[1] * jit, baseLin[2] * jit];
  const tipColor = hiLin
    ? [hiLin[0] * (0.9 + 0.2 * r()), hiLin[1] * (0.9 + 0.2 * r()), hiLin[2] * (0.9 + 0.2 * r())]
    : [
      clamp(rootColor[0] * 1.18 + 0.014, 0, 1),
      clamp(rootColor[1] * 1.10 + 0.006, 0, 1),
      clamp(rootColor[2] * 1.04 + 0.002, 0, 1),
    ];
  return { rootColor, tipColor };
}

/**
 * Build realistic 3D facial hair meshes for `character`, independently composing `beardSpec`
 * (cheek/jaw/chin/soul patch/connectors) and `moustacheSpec` (upper lip + horseshoe pipes).
 * Supports beardstaches (e.g. `{ beard: 'stubble', moustache: 'chevron' }`) by emitting both
 * `beardStubble` and `beard`/`beardFine` meshes when needed.
 */
export function buildRealisticBeard(people, character, beardSpec = null, moustacheSpec = null) {
  if (!character?.host?.head || character.host.kind === 'robot') return [];
  const cfg = beardSpec && typeof beardSpec === 'object' && 'enabled' in beardSpec
    ? beardSpec
    : normalizeBeard(beardSpec ?? character.beard ?? character.params?.beard, character.params);
  const mCfg = moustacheSpec && typeof moustacheSpec === 'object' && 'enabled' in moustacheSpec
    ? moustacheSpec
    : (moustacheSpec !== null && moustacheSpec !== undefined
      ? normalizeMoustache(moustacheSpec, cfg, character.params)
      : (cfg.moustacheConfig ?? character.moustache ?? normalizeMoustache(undefined, cfg, character.params)));

  const spec = BEARD_STYLES[cfg.style] || BEARD_STYLES.none;
  const mSpec = MOUSTACHE_STYLES[mCfg.style] || MOUSTACHE_STYLES.none;
  const buildBody = Boolean(cfg.enabled && spec?.hasCards);
  const buildMoustache = Boolean(mCfg.enabled && mSpec?.hasCards);
  if (!buildBody && !buildMoustache) return [];

  const ctx = measureBeardContext(people, character);
  const { k } = ctx;
  const r = rng((((character.params?.seed || 1) * 7919) + 1237) >>> 0 || 41);
  const collider = buildFaceNeckCollider(people, character, ctx);

  const toneLin = (hex) => {
    const c = calmHair(new THREE.Color(hex).toArray());
    const lum = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    const scale = mix(1.10, 0.88, smoothstep(0.14, 0.36, lum)); // keep silver/white beards shaded instead of blowing out
    return c.map((v) => v * scale);
  };
  const bBaseLin = toneLin(cfg.color);
  const bHiLin = cfg.highlights ? toneLin(cfg.highlights) : null;
  const mBaseLin = toneLin(mCfg.color);
  const mHiLin = mCfg.highlights ? toneLin(mCfg.highlights) : null;

  const charDensity = character.hairDensity ?? 1;
  const bDensity = clamp(cfg.density * charDensity, 0.2, 2.2);
  const mDensity = clamp(mCfg.density * charDensity, 0.2, 2.2);

  const evalCfg = { ...cfg, moustacheConfig: mCfg };
  const zoneFn = (x, y, z, nrm) => evalBeardZones(x, y, z, nrm, evalCfg, ctx);
  const skeleton = character.skeleton;

  const stubBuilder = new BeardBuilder(ctx, ctx.neckY);
  const mainBuilder = new BeardBuilder(ctx, ctx.neckY);
  const fineBuilder = new BeardBuilder(ctx, ctx.neckY);

  // --- PART A: Beard body zones (cheeks, jaw, sideburns, chin, connectors, soul patch) ---
  if (buildBody) {
    const bodyOnlyFn = (x, y, z, nrm) => {
      const zv = zoneFn(x, y, z, nrm);
      const body = Math.max(zv.soulPatch, zv.connector, zv.chin, zv.cheekJaw, zv.sideburn);
      return { ...zv, moustache: 0, total: body };
    };
    const bodyNoSoulFn = (x, y, z, nrm) => {
      const zv = zoneFn(x, y, z, nrm);
      const body = Math.max(zv.connector, zv.chin, zv.cheekJaw, zv.sideburn);
      return { ...zv, moustache: 0, soulPatch: 0, total: body };
    };
    const soulPatchFn = (x, y, z, nrm) => {
      const zv = zoneFn(x, y, z, nrm);
      return { ...zv, moustache: 0, connector: 0, chin: 0, cheekJaw: 0, sideburn: 0, total: zv.soulPatch };
    };

    if (spec.isStubble) {
      const count = Math.round(spec.mainCount * bDensity);
      const follicles = sampleExteriorFollicles(ctx, count, bodyOnlyFn, r, 0.22);
      for (const fol of follicles) {
        const zName = fol.zoneName;
        const isTransition = fol.zone.total < 0.65;
        const baseLen = regionalLength(zName, fol.root[0], fol.root[1], spec, ctx, cfg);
        const len = (isTransition ? baseLen * (0.58 + 0.28 * r()) : baseLen) * (0.72 + 0.56 * r());
        const pts = traceBeardStrand(ctx, collider, fol, {
          rows: spec.rows,
          length: len,
          layer: 0.35 + 0.65 * r(),
          vol: spec.vol,
          isStubble: true,
          jitter: [(r() - 0.5) * 0.26, (r() - 0.5) * 0.22, (r() - 0.5) * 0.22],
          splayX: (r() - 0.5) * 0.2,
          splayZ: 0.1 * r(),
        });
        const { rootColor, tipColor } = sampleStrandColor(fol, zName, bBaseLin, bHiLin, cfg, ctx, r);
        stubBuilder.addRibbon(pts, fol, {
          width: (0.0014 + 0.0007 * r()) * k,
          col: 3,
          layer: 0.45 + 0.55 * r(),
          roll: (r() - 0.5) * 0.8,
          taper: 0.86,
          rootColor,
          tipColor,
          rootAO: 0.84,
          length: len,
          zoneId: 1,
        });
      }
    } else if (spec.mainCount > 0 || (spec.soulPatchCount ?? 0) > 0) {
      // Master guide clumps for beard body
      const guideCount = Math.max(10, Math.round((spec.guides ?? 48) * Math.sqrt(bDensity)));
      const guideFollicles = sampleExteriorFollicles(ctx, guideCount, bodyOnlyFn, r, 0.35);
      const guides = [];
      for (const fol of guideFollicles) {
        const zName = fol.zoneName;
        const len = regionalLength(zName, fol.root[0], fol.root[1], spec, ctx, cfg) * (0.88 + 0.24 * r());
        const pts = traceBeardStrand(ctx, collider, fol, {
          rows: spec.rows,
          length: len,
          layer: 0.45 + 0.35 * r(),
          vol: spec.vol,
          jitter: [(r() - 0.5) * 0.14, (r() - 0.5) * 0.10, (r() - 0.5) * 0.12],
          splayX: (r() - 0.5) * (cfg.style === 'long' ? 0.06 : 0.14),
          splayZ: (r() - 0.5) * 0.16,
        });
        guides.push({ root: fol.root, pts, zName });
      }
      const nearestGuide = (root) => {
        let best = null, bestD = Infinity;
        for (const gd of guides) {
          const d = (gd.root[0] - root[0]) ** 2 + (gd.root[1] - root[1]) ** 2 + (gd.root[2] - root[2]) ** 2;
          if (d < bestD) { bestD = d; best = gd; }
        }
        return best;
      };

      const bodyFollicles = [
        ...(spec.mainCount > 0 ? sampleExteriorFollicles(ctx, Math.round(MANY * spec.mainCount * bDensity), bodyNoSoulFn, r, 0.16) : []),
        ...((spec.soulPatchCount ?? 0) > 0 && cfg.soulPatch > 0.01 ? sampleExteriorFollicles(ctx, Math.round(MANY * spec.soulPatchCount * bDensity * cfg.soulPatch), soulPatchFn, r, 0.42) : []),
      ];
      for (const fol of bodyFollicles) {
        const zName = fol.zoneName;
        const layer = clamp(0.10 + 0.86 * (r() ** 0.82), 0.08, 0.96);
        const isUnder = layer < 0.44 && fol.zone.edge > 0.45;
        const baseLen = regionalLength(zName, fol.root[0], fol.root[1], spec, ctx, cfg);
        const edgeLen = 0.56 + 0.44 * fol.zone.edge;
        const len = baseLen * edgeLen * (isUnder ? (0.82 + 0.20 * r()) : (0.72 + 0.36 * r()));
        const pts = traceBeardStrand(ctx, collider, fol, {
          rows: spec.rows,
          length: len,
          layer,
          vol: spec.vol * (zName === 'cheek' || zName === 'sideburn' ? 0.55 : 1.0),
          jitter: [(r() - 0.5) * 0.09, (r() - 0.5) * 0.06, (r() - 0.5) * 0.07],
          splayX: (r() - 0.5) * 0.12,
          splayZ: (r() - 0.5) * 0.08,
        });

        const gd = nearestGuide(fol.root);
        if (gd && gd.pts.length === pts.length) {
          const pullStr = (0.08 + 0.12 * r()) * Math.exp(-len3(add(fol.root, gd.root, -1)) / ((cfg.style === 'long' ? 0.015 : 0.020) * k));
          for (let i = 1; i < pts.length; i++) {
            const t = i / (pts.length - 1);
            const env = Math.sin(Math.PI * Math.min(1, t * 1.10)) * (1 - 0.72 * smoothstep(0.55, 1.0, t));
            const w = pullStr * env;
            pts[i][0] = mix(pts[i][0], gd.pts[i][0], w);
            pts[i][1] = mix(pts[i][1], gd.pts[i][1], w * 0.65);
            pts[i][2] = mix(pts[i][2], gd.pts[i][2], w);
          }
        }

        const isCoreUnder = isUnder && fol.zone.edge > 0.50 && zName !== 'soulPatch';
        const col = isCoreUnder ? 0 : (fol.zone.edge < 0.42 ? 2 : 1);
        // short hair reads softly without ant-dot speckles; longer hair blends into rounded fuller tufts (zero needle icicles)
        const widthScale = (isCoreUnder ? 1.80 : 1.15) * mix(0.76, 1.0, smoothstep(0.005 * k, 0.020 * k, len));
        const { rootColor, tipColor } = sampleStrandColor(fol, zName, bBaseLin, bHiLin, cfg, ctx, r);
        const effCurl = Math.max(cfg.curl, len > 0.015 * k ? 0.46 : 0.28);
        const curlAmp = len > 0.007 * k ? Math.min(0.0032, 0.0005 + effCurl * 0.0024) * Math.min(1.25, len / (0.022 * k)) : 0;
        const curlTurns = len > 0.007 * k ? (0.6 + effCurl * 1.55) * clamp(len / (0.026 * k), 0.35, 1.8) : 0;

        mainBuilder.addRibbon(pts, fol, {
          width: spec.width * SLIM * widthScale * k * (0.78 + 0.44 * r()),
          col,
          layer,
          roll: (r() - 0.5) * (isUnder ? 0.14 : 0.28),
          twist: (r() - 0.5) * (0.24 + 0.48 * effCurl),
          taper: isUnder ? 0.28 : 0.38,
          rootColor,
          tipColor,
          rootAO: isUnder ? 0.62 : 0.74,
          curlAmp,
          curlTurns,
          phase: r() * Math.PI * 2,
          length: len,
          zoneId: 1,
        });
      }

      // Feathered body transition tufts
      const bodyFineCount = Math.round((spec.fineCount ?? 0) * bDensity * 0.78);
      if (bodyFineCount > 0) {
        const fineFn = (x, y, z, nrm) => {
          const zv = bodyOnlyFn(x, y, z, nrm);
          if (zv.total <= 0.005) return zv;
          const bias = zv.edge < 0.7 ? 1.35 : 0.65;
          return { ...zv, total: clamp(zv.total * bias, 0, 1) };
        };
        const fineFollicles = sampleExteriorFollicles(ctx, bodyFineCount, fineFn, r, 0.48);
        for (const fol of fineFollicles) {
          const zName = fol.zoneName;
          const isEdge = fol.zone.edge < 0.72;
          const len = regionalLength(zName, fol.root[0], fol.root[1], spec, ctx, cfg) * (isEdge ? (0.48 + 0.35 * r()) : (0.72 + 0.36 * r()));
          const pts = traceBeardStrand(ctx, collider, fol, {
            rows: Math.max(4, Math.min(spec.rows, 9)),
            length: len,
            layer: isEdge ? 0.38 + 0.32 * r() : 0.72 + 0.24 * r(),
            vol: spec.vol * (zName === 'cheek' || zName === 'sideburn' ? 0.55 : 0.90),
            jitter: [(r() - 0.5) * 0.11, (r() - 0.5) * 0.08, (r() - 0.5) * 0.09],
            splayX: (r() - 0.5) * 0.16,
            splayZ: (r() - 0.5) * 0.10,
          });
          const { rootColor, tipColor } = sampleStrandColor(fol, zName, bBaseLin, bHiLin, cfg, ctx, r);
          const curlAmp = cfg.curl > 0.02 && len > 0.009 * k ? (0.00025 + cfg.curl * 0.0014) * Math.min(1.1, len / (0.022 * k)) : 0;
          fineBuilder.addRibbon(pts, fol, {
            width: spec.width * SLIM * 0.65 * k * (0.68 + 0.48 * r()),
            col: isEdge ? 2 : (r() < 0.72 ? 2 : 3),
            layer: isEdge ? 0.55 + 0.25 * r() : 0.80 + 0.18 * r(),
            roll: (r() - 0.5) * 0.20,
            twist: (r() - 0.5) * 0.26,
            taper: 0.90,
            rootColor,
            tipColor,
            rootAO: 0.86,
            curlAmp,
            curlTurns: cfg.curl * 0.95,
            phase: r() * Math.PI * 2,
            length: len,
            zoneId: 1,
          });
        }
      }

      // Stray upper-cheek transition follicles (overlapping feather into upper cheek border)
      const strayCount = Math.round((spec.strayCount ?? 0) * bDensity);
      if (strayCount > 0 && spec.zones?.cheekJaw) {
        const noStacheCfg = { ...cfg, moustacheConfig: { enabled: false, style: 'none' } };
        const strayFn = (x, y, z, nrm) => {
          const baseZ = bodyOnlyFn(x, y, z, nrm);
          if (baseZ.total > 0.62) return { ...baseZ, total: 0 };
          const shiftedZ = evalBeardZones(x, y - 0.0042 * k, z, nrm, noStacheCfg, ctx);
          if (shiftedZ.cheekJaw <= 0.05) return { ...shiftedZ, total: 0 };
          const w = shiftedZ.cheekJaw * (1 - smoothstep(0.18, 0.62, baseZ.total));
          return { ...shiftedZ, total: w * 0.85 };
        };
        const strayFollicles = sampleExteriorFollicles(ctx, strayCount, strayFn, r, 0.5);
        for (const fol of strayFollicles) {
          const len = (0.0022 + 0.0038 * r()) * k * cfg.length;
          const pts = traceBeardStrand(ctx, collider, fol, {
            rows: 3,
            length: len,
            layer: 0.35 + 0.35 * r(),
            vol: 0.0008,
            jitter: [(r() - 0.5) * 0.18, (r() - 0.5) * 0.14, (r() - 0.5) * 0.14],
            splayX: (r() - 0.5) * 0.14,
            splayZ: 0.05,
          });
          const { rootColor, tipColor } = sampleStrandColor(fol, 'cheek', bBaseLin, bHiLin, cfg, ctx, r);
          fineBuilder.addRibbon(pts, fol, {
            width: (0.00048 + 0.00038 * r()) * k,
            col: 3,
            layer: 0.68,
            roll: (r() - 0.5) * 0.4,
            taper: 0.90,
            rootColor,
            tipColor,
            rootAO: 0.88,
            length: len,
            zoneId: 1,
          });
        }
      }

      // Outer backlit silhouette flyaways for body
      const bodyFlyCount = Math.round((spec.flyCount ?? 0) * bDensity * 0.80);
      if (bodyFlyCount > 0) {
        const flyFollicles = sampleExteriorFollicles(ctx, bodyFlyCount, bodyOnlyFn, r, 0.4);
        for (const fol of flyFollicles) {
          const zName = fol.zoneName;
          const len = regionalLength(zName, fol.root[0], fol.root[1], spec, ctx, cfg) * (0.55 + 0.48 * r());
          const pts = traceBeardStrand(ctx, collider, fol, {
            rows: Math.max(5, Math.min(spec.rows, 10)),
            length: len,
            layer: 0.95,
            vol: spec.vol * (zName === 'cheek' || zName === 'sideburn' ? 0.55 : 0.88),
            flyOffset: 0.0006 + 0.0014 * r(),
            jitter: [(r() - 0.5) * 0.16, (r() - 0.5) * 0.12, (r() - 0.5) * 0.13],
            splayX: (r() - 0.5) * 0.22,
            splayZ: (r() - 0.5) * 0.16,
          });
          const { rootColor, tipColor } = sampleStrandColor(fol, zName, bBaseLin, bHiLin, cfg, ctx, r);
          const curlAmp = (0.0003 + cfg.curl * 0.0018) * Math.min(1.2, len / (0.022 * k));
          fineBuilder.addRibbon(pts, fol, {
            width: (0.00045 + 0.00035 * r()) * k,
            col: 3,
            layer: 0.95,
            roll: (r() - 0.5) * 0.45,
            twist: (r() - 0.5) * 0.40,
            taper: 0.92,
            rootColor,
            tipColor,
            rootAO: 0.82,
            curlAmp,
            curlTurns: 0.5 + cfg.curl * 1.2,
            phase: r() * Math.PI * 2,
            length: len,
            zoneId: 1,
          });
        }
      }
    }
  }

  // --- PART B: Dedicated moustache pass (supports standalone, coupled, & beardstache) ---
  if (buildMoustache) {
    const moustacheFn = (x, y, z, nrm) => {
      const m = evalMoustacheZone(x, y, z, nrm, mCfg, ctx, null, cfg.style === 'vanDyke');
      return {
        total: m,
        moustache: m,
        soulPatch: 0,
        connector: 0,
        chin: 0,
        cheekJaw: 0,
        sideburn: 0,
        subLabial: 0,
        edge: smoothstep(0.08, 0.68, m),
      };
    };

    if (mSpec.isStubble) {
      const mCount = Math.round((mSpec.count ?? 980) * mDensity);
      const follicles = sampleExteriorFollicles(ctx, mCount, moustacheFn, r, 0.25);
      for (const fol of follicles) {
        const isTransition = fol.zone.total < 0.65;
        const baseLen = (mSpec.len ?? 0.0023) * k * mCfg.length;
        const len = (isTransition ? baseLen * (0.58 + 0.28 * r()) : baseLen) * (0.72 + 0.56 * r());
        const pts = traceBeardStrand(ctx, collider, fol, {
          rows: mSpec.rows ?? 2,
          length: len,
          layer: 0.35 + 0.65 * r(),
          vol: mSpec.vol ?? 0.0005,
          isStubble: true,
          mSpec,
          jitter: [(r() - 0.5) * 0.24, (r() - 0.5) * 0.20, (r() - 0.5) * 0.20],
          splayX: (r() - 0.5) * 0.16,
          splayZ: 0.08 * r(),
        });
        const { rootColor, tipColor } = sampleStrandColor(fol, 'moustache', mBaseLin, mHiLin, mCfg, ctx, r);
        stubBuilder.addRibbon(pts, fol, {
          width: (0.0014 + 0.0006 * r()) * k,
          col: 3,
          layer: 0.45 + 0.55 * r(),
          roll: (r() - 0.5) * 0.8,
          taper: 0.86,
          rootColor,
          tipColor,
          rootAO: 0.84,
          length: len,
          zoneId: 0,
        });
      }
    } else {
      const wingGuide = buildWaxedWingGuides(ctx, collider, mCfg, mSpec);
      const isWinged = Boolean(wingGuide);
      const mCount = Math.round(1.6 * (mSpec.count ?? 960) * mDensity);
      const mFollicles = sampleExteriorFollicles(ctx, mCount, moustacheFn, r, 0.42);
      for (const fol of mFollicles) {
        const isPipe = Boolean(mSpec.pipes && fol.root[1] < ctx.mouthY - 0.002 * k);
        const layer = clamp(0.14 + 0.82 * (r() ** 0.80), 0.10, 0.96);
        const isLushCore = fol.zone.edge > 0.42;
        const baseLen = regionalLength('moustache', fol.root[0], fol.root[1], spec, ctx, cfg, mSpec, mCfg);
        const edgeLen = isWinged ? (0.76 + 0.24 * fol.zone.edge) : (0.64 + 0.36 * fol.zone.edge);
        const len = baseLen * edgeLen * (isLushCore ? (0.86 + 0.20 * r()) : (0.72 + 0.34 * r()));
        const pts = traceBeardStrand(ctx, collider, fol, {
          rows: mSpec.rows ?? 7,
          length: len,
          layer,
          vol: mSpec.vol ?? 0.0030,
          mSpec,
          wingGuide,
          jitter: [(r() - 0.5) * 0.08, (r() - 0.5) * 0.05, (r() - 0.5) * 0.06],
          splayX: (r() - 0.5) * 0.10,
          splayZ: (r() - 0.5) * 0.06,
        });

        // Lush dense col 0 cushion for interior chevron/walrus/handlebar/natural locks
        const col = isLushCore && layer < 0.62 ? 0 : (fol.zone.edge < 0.40 ? 2 : 1);
        const widthScale = col === 0 ? 1.25 : (isWinged ? 0.92 : 0.90);
        const { rootColor, tipColor } = sampleStrandColor(fol, 'moustache', mBaseLin, mHiLin, mCfg, ctx, r);
        const curlAmp = !isWinged && mCfg.curl > 0.04 && len > 0.010 * k
          ? Math.min(0.0014, 0.0002 + mCfg.curl * 0.0011) * Math.min(1.1, len / (0.020 * k))
          : 0;
        const curlTurns = curlAmp > 0 ? (0.3 + mCfg.curl * 0.9) * clamp(len / (0.025 * k), 0.3, 1.3) : 0;

        mainBuilder.addRibbon(pts, fol, {
          width: (mSpec.width ?? 0.0021) * 0.55 * widthScale * k * (0.78 + 0.42 * r()),
          col,
          layer,
          roll: (r() - 0.5) * (col === 0 ? 0.08 : 0.14),
          twist: (r() - 0.5) * (isWinged ? 0.08 : (0.12 + 0.28 * mCfg.curl)),
          taper: isWinged && Math.abs(fol.root[0] - ctx.mouthMidX) > ctx.mouthHalfW * 0.40 ? 0.95 : (col === 0 ? 0.72 : 0.84),
          rootColor,
          tipColor,
          rootAO: col === 0 ? 0.62 : 0.74,
          curlAmp,
          curlTurns,
          phase: r() * Math.PI * 2,
          length: len,
          zoneId: isPipe ? 1 : 0,
        });
      }

      // Feathered moustache edge & sheen tufts
      const mFineCount = Math.round((mSpec.fineCount ?? 320) * mDensity);
      if (mFineCount > 0) {
        const mFineFollicles = sampleExteriorFollicles(ctx, mFineCount, moustacheFn, r, 0.46);
        for (const fol of mFineFollicles) {
          const isPipe = Boolean(mSpec.pipes && fol.root[1] < ctx.mouthY - 0.002 * k);
          const isEdge = fol.zone.edge < 0.72;
          const len = regionalLength('moustache', fol.root[0], fol.root[1], spec, ctx, cfg, mSpec, mCfg)
            * (isEdge && !isWinged ? (0.55 + 0.32 * r()) : (0.76 + 0.30 * r()));
          const pts = traceBeardStrand(ctx, collider, fol, {
            rows: mSpec.rows ?? 7,
            length: len,
            layer: isEdge ? 0.42 + 0.28 * r() : 0.76 + 0.20 * r(),
            vol: (mSpec.vol ?? 0.0030) * 0.92,
            mSpec,
            wingGuide,
            jitter: [(r() - 0.5) * 0.09, (r() - 0.5) * 0.06, (r() - 0.5) * 0.07],
            splayX: (r() - 0.5) * 0.12,
            splayZ: (r() - 0.5) * 0.08,
          });
          const { rootColor, tipColor } = sampleStrandColor(fol, 'moustache', mBaseLin, mHiLin, mCfg, ctx, r);
          fineBuilder.addRibbon(pts, fol, {
            width: (mSpec.width ?? 0.0021) * 0.42 * k * (0.68 + 0.46 * r()),
            col: isEdge ? 2 : (r() < 0.72 ? 2 : 3),
            layer: isEdge ? 0.58 + 0.24 * r() : 0.82 + 0.16 * r(),
            roll: (r() - 0.5) * 0.18,
            twist: (r() - 0.5) * (isWinged ? 0.10 : 0.22),
            taper: isWinged ? 0.95 : 0.90,
            rootColor,
            tipColor,
            rootAO: 0.86,
            length: len,
            zoneId: isPipe ? 1 : 0,
          });
        }
      }

      // Backlit moustache flyaways (suppressed slightly on waxed winged styles so tips stay crisp)
      const mFlyCount = Math.round((mSpec.flyCount ?? 45) * mDensity * (isWinged ? 0.35 : 1.0));
      if (mFlyCount > 0 && !isWinged) {
        const mFlyFollicles = sampleExteriorFollicles(ctx, mFlyCount, moustacheFn, r, 0.42);
        for (const fol of mFlyFollicles) {
          const isPipe = Boolean(mSpec.pipes && fol.root[1] < ctx.mouthY - 0.002 * k);
          const len = regionalLength('moustache', fol.root[0], fol.root[1], spec, ctx, cfg, mSpec, mCfg) * (0.62 + 0.40 * r());
          const pts = traceBeardStrand(ctx, collider, fol, {
            rows: mSpec.rows ?? 7,
            length: len,
            layer: 0.95,
            vol: (mSpec.vol ?? 0.0030) * 0.92,
            flyOffset: 0.0004 + 0.0010 * r(),
            mSpec,
            wingGuide,
            jitter: [(r() - 0.5) * 0.14, (r() - 0.5) * 0.10, (r() - 0.5) * 0.11],
            splayX: (r() - 0.5) * 0.18,
            splayZ: (r() - 0.5) * 0.12,
          });
          const { rootColor, tipColor } = sampleStrandColor(fol, 'moustache', mBaseLin, mHiLin, mCfg, ctx, r);
          fineBuilder.addRibbon(pts, fol, {
            width: (0.00042 + 0.00032 * r()) * k,
            col: 3,
            layer: 0.95,
            roll: (r() - 0.5) * 0.40,
            twist: (r() - 0.5) * 0.30,
            taper: 0.94,
            rootColor,
            tipColor,
            rootAO: 0.82,
            length: len,
            zoneId: isPipe ? 1 : 0,
          });
        }
      }
    }
  }

  const out = [];
  const mStyleTag = buildMoustache ? mCfg.style : '';
  const stubMesh = stubBuilder.buildMesh('beardStubble', skeleton, { alphaTest: 0.18, kind: 'stubble', mStyle: mStyleTag });
  if (stubMesh) out.push(stubMesh);
  const mainMesh = mainBuilder.buildMesh('beard', skeleton, { alphaTest: 0.25, kind: 'main', renderOrder: 0, mStyle: mStyleTag });
  if (mainMesh) out.push(mainMesh);
  const fineMesh = fineBuilder.buildMesh('beardFine', skeleton, { alphaTest: 0.17, kind: 'fine', renderOrder: 1, mStyle: mStyleTag });
  if (fineMesh) out.push(fineMesh);
  return out;
}

// ---------------------------------------------------------------------------
// 8. Live FACS Expression Lockstep (Barycentric Root + Patch Frame + TMJ Jaw)
// ---------------------------------------------------------------------------

function triFrame(P, i0, i1, i2, out) {
  const e1x = P[i1 * 3] - P[i0 * 3], e1y = P[i1 * 3 + 1] - P[i0 * 3 + 1], e1z = P[i1 * 3 + 2] - P[i0 * 3 + 2];
  const e2x = P[i2 * 3] - P[i0 * 3], e2y = P[i2 * 3 + 1] - P[i0 * 3 + 1], e2z = P[i2 * 3 + 2] - P[i0 * 3 + 2];
  const l1 = Math.hypot(e1x, e1y, e1z) || 1e-9;
  const tx = e1x / l1, ty = e1y / l1, tz = e1z / l1;
  let nx = e1y * e2z - e1z * e2y;
  let ny = e1z * e2x - e1x * e2z;
  let nz = e1x * e2y - e1y * e2x;
  const ln = Math.hypot(nx, ny, nz) || 1e-9;
  nx /= ln; ny /= ln; nz /= ln;
  const bx = ny * tz - nz * ty;
  const by = nz * tx - nx * tz;
  const bz = nx * ty - ny * tx;
  // Columns: T, B, N
  out[0] = tx; out[1] = bx; out[2] = nx;
  out[3] = ty; out[4] = by; out[5] = ny;
  out[6] = tz; out[7] = bz; out[8] = nz;
}

const _F0 = new Float64Array(9);
const _F1 = new Float64Array(9);
const _R = new Float64Array(9);

/**
 * Synchronize all mounted 3D beard meshes in lockstep with live FACS facial expressions.
 */
export function syncBeardExpression(character, st, deformedPositions, restPositions, ctx = {}) {
  const meshes = character?.hairMeshes;
  if (!meshes?.length || !deformedPositions || !restPositions) return;

  const cosJaw = ctx.cosJaw ?? 1;
  const sinJaw = ctx.sinJaw ?? 0;
  const jawWeightArr = ctx.jawWeight ?? null;
  const mouthMidX = ctx.mouthMidX ?? 0;
  const mouthY = ctx.mouthY ?? 0;
  const mouthHalfW = ctx.mouthHalfW ?? 0.025;
  const s = ctx.s ?? 1;
  const jawOpen = st?.jawOpen ?? 0;
  const lipPart = st?.lipPart ?? 0;
  const smile = Math.max(st?.smile ?? 0, 0.5 * ((st?.smileL ?? 0) + (st?.smileR ?? 0)));
  const upperLift = 0.5 * ((st?.upperLipRaiseL ?? 0) + (st?.upperLipRaiseR ?? 0)) * 0.0028 * s;
  const mouthOpenGuard = jawOpen > 0.02 || lipPart > 0.05;
  const minMoustacheY = mouthY + 0.0012 * s + lipPart * 0.0018 * s + upperLift;

  for (const mesh of meshes) {
    if (!mesh?.userData?.isBeard) continue;
    const bind = mesh.geometry?.userData?.beardBind;
    if (!bind) continue;
    const mStyle = bind.mStyle ?? '';
    const isWingedMoustache = mStyle === 'handlebar' || mStyle === 'english';

    const posAttr = mesh.geometry.getAttribute('position');
    const normAttr = mesh.geometry.getAttribute('normal');
    const tangAttr = mesh.geometry.getAttribute('beardTang');
    const P = posAttr.array;
    const N = normAttr.array;
    const T = tangAttr?.array;
    const P0 = bind.restPos;
    const N0 = bind.restNorm;
    const T0 = bind.restTang;

    for (let rIdx = 0; rIdx < bind.count; rIdx++) {
      const i0 = bind.tri[rIdx * 3];
      const i1 = bind.tri[rIdx * 3 + 1];
      const i2 = bind.tri[rIdx * 3 + 2];
      const b0 = bind.bary[rIdx * 3];
      const b1 = bind.bary[rIdx * 3 + 1];
      const b2 = bind.bary[rIdx * 3 + 2];
      const zoneId = bind.zone[rIdx];
      const strandLen = bind.len[rIdx];
      const vStart = bind.vStart[rIdx];
      const vCount = bind.vCount[rIdx];

      // Rest & deformed follicle root positions
      const r0x = restPositions[i0 * 3] * b0 + restPositions[i1 * 3] * b1 + restPositions[i2 * 3] * b2;
      const r0y = restPositions[i0 * 3 + 1] * b0 + restPositions[i1 * 3 + 1] * b1 + restPositions[i2 * 3 + 1] * b2;
      const r0z = restPositions[i0 * 3 + 2] * b0 + restPositions[i1 * 3 + 2] * b1 + restPositions[i2 * 3 + 2] * b2;

      const r1x = deformedPositions[i0 * 3] * b0 + deformedPositions[i1 * 3] * b1 + deformedPositions[i2 * 3] * b2;
      const r1y = deformedPositions[i0 * 3 + 1] * b0 + deformedPositions[i1 * 3 + 1] * b1 + deformedPositions[i2 * 3 + 1] * b2;
      const r1z = deformedPositions[i0 * 3 + 2] * b0 + deformedPositions[i1 * 3 + 2] * b1 + deformedPositions[i2 * 3 + 2] * b2;

      // Local triangle patch rotation R = F1 * F0^T
      triFrame(restPositions, i0, i1, i2, _F0);
      triFrame(deformedPositions, i0, i1, i2, _F1);
      for (let row = 0; row < 3; row++) {
        for (let col = 0; col < 3; col++) {
          _R[row * 3 + col] = _F1[row * 3] * _F0[col * 3]
            + _F1[row * 3 + 1] * _F0[col * 3 + 1]
            + _F1[row * 3 + 2] * _F0[col * 3 + 2];
        }
      }

      // Blend slightly toward clean analytical TMJ pitch for jaw-weighted strands
      const wJaw = jawWeightArr && zoneId !== 0
        ? clamp(jawWeightArr[i0] * b0 + jawWeightArr[i1] * b1 + jawWeightArr[i2] * b2, 0, 1)
        : 0;
      const cJ = mix(1, cosJaw, wJaw);
      const sJ = mix(0, sinJaw, wJaw);
      const isLong = strandLen > 0.032;

      for (let k = 0; k < vCount; k++) {
        const vi = vStart + k;
        const o3 = vi * 3;
        const o4 = vi * 4;

        const rx = P0[o3] - r0x;
        const ry = P0[o3 + 1] - r0y;
        const rz = P0[o3 + 2] - r0z;

        // Rotate via triangle patch frame; blend smoothly with identity on long hanging tips so gravity stays vertical
        let px = _R[0] * rx + _R[1] * ry + _R[2] * rz;
        let py = _R[3] * rx + _R[4] * ry + _R[5] * rz;
        let pz = _R[6] * rx + _R[7] * ry + _R[8] * rz;

        if (wJaw > 0.05) {
          const jx = rx;
          const jy = ry * cJ - rz * sJ;
          const jz = ry * sJ + rz * cJ;
          px = mix(px, jx, wJaw * 0.45);
          py = mix(py, jy, wJaw * 0.45);
          pz = mix(pz, jz, wJaw * 0.45);
          const rl = Math.hypot(rx, ry, rz);
          const pl = Math.hypot(px, py, pz);
          if (pl > 1e-9 && rl > 1e-9) {
            const sc = rl / pl;
            px *= sc; py *= sc; pz *= sc;
          }
        }

        if (isLong) {
          const arcMeters = Math.hypot(rx, ry, rz);
          const rotW = 1 - 0.72 * smoothstep(0.028, 0.095, arcMeters);
          px = mix(rx, px, rotW);
          py = mix(ry, py, rotW);
          pz = mix(rz, pz, rotW);
        }

        let fx = r1x + px;
        let fy = r1y + py;
        const fz = r1z + pz;

        // Dynamic oral-aperture guard keeps moustache tips (incl. walrus) clear of parted lips
        if (zoneId === 0 && mouthOpenGuard && Math.abs(fx - mouthMidX) < mouthHalfW * 0.90) {
          if (fy < minMoustacheY) fy = minMoustacheY;
        }
        // Zygomatic smile lift raises waxed handlebar/english lateral wings
        if (zoneId === 0 && isWingedMoustache && smile > 0.01) {
          const wWing = smoothstep(mouthHalfW * 0.65, mouthHalfW * 1.25, Math.abs(P0[o3] - mouthMidX));
          fy += smile * 0.0042 * s * wWing;
        }

        P[o3] = fx;
        P[o3 + 1] = fy;
        P[o3 + 2] = fz;

        const nx0 = N0[o3], ny0 = N0[o3 + 1], nz0 = N0[o3 + 2];
        const nx = _R[0] * nx0 + _R[1] * ny0 + _R[2] * nz0;
        const ny = _R[3] * nx0 + _R[4] * ny0 + _R[5] * nz0;
        const nz = _R[6] * nx0 + _R[7] * ny0 + _R[8] * nz0;
        const nl = Math.hypot(nx, ny, nz) || 1;
        N[o3] = nx / nl;
        N[o3 + 1] = ny / nl;
        N[o3 + 2] = nz / nl;

        if (T && T0) {
          const tx0 = T0[o4], ty0 = T0[o4 + 1], tz0 = T0[o4 + 2];
          const tx = _R[0] * tx0 + _R[1] * ty0 + _R[2] * tz0;
          const ty = _R[3] * tx0 + _R[4] * ty0 + _R[5] * tz0;
          const tz = _R[6] * tx0 + _R[7] * ty0 + _R[8] * tz0;
          const tl = Math.hypot(tx, ty, tz) || 1;
          T[o4] = tx / tl;
          T[o4 + 1] = ty / tl;
          T[o4 + 2] = tz / tl;
          T[o4 + 3] = T0[o4 + 3];
        }
      }
    }

    posAttr.needsUpdate = true;
    normAttr.needsUpdate = true;
    if (tangAttr) tangAttr.needsUpdate = true;
  }
}
