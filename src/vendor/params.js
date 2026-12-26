// Seeded random character parameters for each category.

import { BODY_AXES, decodeBody, sampleDNA } from './population.js';
import { clamp, rng } from './geometry.js';
import { FACE_FEATURES } from './faceFeatures.js';

export const KINDS = { child: 'Child', woman: 'Woman', man: 'Man', senior: 'Senior', robot: 'Robot' };

export const SKIN_TONES = ['#f3d4c0', '#eac0a2', '#dcaa86', '#c99572', '#b57e5a', '#9c6845', '#835437', '#6a412a', '#53321f', '#3d2417'];

export const HAIR_COLORS = {
  black: '#141110', darkbrown: '#2b1d14', brown: '#4a3020', chestnut: '#6b3e22', auburn: '#7d3520', ginger: '#a6502a',
  darkblonde: '#8a6a42', blonde: '#b8955f', platinum: '#d8c8a4', grey: '#8a8580', silver: '#b9b6b0', white: '#e0ddd6',
};
export const EYE_COLORS = {
  brown: '#4b2e1a', darkbrown: '#2e1b10', hazel: '#6e5a30', green: '#4b7046', blue: '#4a78a8', grey: '#6f7d88', amber: '#8a5a22',
};
export const LIP_TINTS = ['#9c3a40', '#b0565a', '#7a2a35', '#c26a6a', '#8a4a4a'];
export const ROBOT_PAINTS = ['#e8e6e1', '#d9dde2', '#2f3337', '#c9a227', '#d9662b', '#3c6e9e', '#4f7a5a', '#8c2f2f', '#b8bcc2', '#f2f2ee'];
export const ROBOT_GLOWS = ['#5ce1e6', '#7cf29a', '#ff935e', '#ff5d6c', '#c59bff', '#ffe066', '#8ab8ff'];

export const AGE_RANGE = { child: [4, 13], woman: [18, 60], man: [18, 60], senior: [61, 92], robot: [1, 1] };
export const HEIGHT_RANGE = { child: [0.95, 1.65], woman: [1.45, 1.9], man: [1.55, 2.05], senior: [1.4, 1.95], robot: [1.4, 2.15] };

const weighted = (r, o) => {
  const total = Object.values(o).reduce((s, w) => s + w, 0);
  let x = r() * total;
  for (const [k, w] of Object.entries(o)) { x -= w; if (x <= 0) return k; }
  return Object.keys(o)[0];
};

export function childHeight(age) {
  return 1.02 + (age - 4) * 0.062;
}

export function hairOptionsFor(kind, sex) {
  const fem = sex === 'female';
  if (kind === 'child') return fem ? { long: 2, ponytail: 2, pigtails: 2, bob: 2, bun: 1, curly: 1, afro: 0.6, pixie: 0.5 } : { crop: 3, curly: 1.2, buzz: 1, sidepart: 1, quiff: 0.6, afro: 0.5, bob: 0.4 };
  if (kind === 'senior') return fem ? { bob: 2, bun: 2, pixie: 2, curly: 1.5, sidepart: 0.5, long: 0.4 } : { receding: 3, horseshoe: 2, bald: 1.5, crop: 1.5, sidepart: 1 };
  return fem ? { long: 3, bob: 2, ponytail: 2, bun: 1.5, pixie: 1, curly: 1, afro: 0.7, sidepart: 0.3 } : { crop: 3, sidepart: 2, quiff: 1.5, buzz: 2, curly: 1, afro: 0.5, receding: 1, bald: 0.8, long: 0.3, ponytail: 0.2 };
}

export function randomFace(r) {
  return Object.fromEntries(FACE_FEATURES.map(([k]) => [k, clamp(r.normal() * 0.42, -1, 1)]));
}

export const DNA_DIMENSIONS = BODY_AXES.length + FACE_FEATURES.length;
export function characterDNA(seed) {
  return sampleDNA(seed, DNA_DIMENSIONS);
}

export function randomParams(kind, seed, sexOverride) {
  return paramsFromDNA(characterDNA(seed), {kind, seed, sex: sexOverride});
}

export function paramsFromDNA(dna, {kind, seed, sex: sexOverride} = {}) {
  if (dna.length !== DNA_DIMENSIONS) throw new RangeError('Wrong DNA dimension');
  // Style variation for callers supplying just a vector.
  seed ??= dna.reduce((h,x) => Math.imul(h ^ Math.round(x*65536), 16777619) >>> 0, 2166136261);
  const r = rng(seed);
  const body = decodeBody(dna, kind, sexOverride);
  kind = body.kind;
  const {sex, tone: toneIdx} = body;
  const fem = sex === 'female';
  let {age,height,fat,muscle} = body;
  if (kind === 'robot') {
    age = 1; height = r.range(1.55, 2.05); fat = r.range(-0.4, 0.6); muscle = r.range(-0.2, 0.9);
  }
  const skin = SKIN_TONES[toneIdx];
  const dark = toneIdx / (SKIN_TONES.length - 1);
  let hairKey;
  if (kind === 'senior') hairKey = weighted(r, { grey: 3, silver: 3, white: 2, darkbrown: 0.4, black: 0.3 });
  else if (dark > 0.45) hairKey = weighted(r, { black: 5, darkbrown: 3, brown: 1 });
  else hairKey = weighted(r, { black: 1.5, darkbrown: 2.5, brown: 2.5, chestnut: 1.5, auburn: 0.7, ginger: 0.6, darkblonde: 1.5, blonde: kind === 'child' ? 2.5 : 1.3, platinum: 0.4 });
  const hairColor = HAIR_COLORS[hairKey];
  const styles = hairOptionsFor(kind, sex);
  let style = weighted(r, styles);
  if (dark > 0.5 && r.chance(0.25) && styles.afro) style = 'afro';
  const eyes = dark > 0.4 ? EYE_COLORS[weighted(r, { brown: 3, darkbrown: 3, hazel: 0.6, amber: 0.4 })]
    : EYE_COLORS[weighted(r, { brown: 2, hazel: 1.3, green: 1, blue: 2, grey: 1, amber: 0.3 })];
  let beard = 'none';
  if (sex === 'male' && kind === 'man') beard = weighted(r, { none: 3.8, stubble: 2.4, short: 1.5, goatee: 0.8, moustache: 0.5, vanDyke: 0.3, full: 1.3, long: 0.3 });
  if (sex === 'male' && kind === 'senior') beard = weighted(r, { none: 3.5, stubble: 0.9, short: 1.1, moustache: 1.1, goatee: 0.6, full: 1.3, long: 0.6 });
  const face = Object.fromEntries(FACE_FEATURES.map(([key], i) => [key, Math.tanh(.2*dna[BODY_AXES.length+i])]));
  const params = {
    ...body, kind, sex, age, height, fat, muscle, seed,
    face,
    skin,
    eyes,
    hair: { style, color: hairColor, browColor: hairKey === 'blonde' || hairKey === 'platinum' ? HAIR_COLORS.darkblonde : hairColor },
    beard,
    lipTint: fem && kind === 'woman' && r.chance(0.35) ? r.pick(LIP_TINTS) : null,
  };
  if (kind === 'robot') {
    params.robot = {
      head: r.pick(['dome', 'box', 'capsule', 'tall', 'wide']),
      visor: r.pick(['band', 'twin', 'mono', 'screen']),
      gear: weighted(r, { none: 2, antenna: 2, twin: 1, crest: 1, halo: 0.6 }),
      finish: r.pick(['satin', 'gloss', 'brushed', 'chrome']),
      paint: r.pick(ROBOT_PAINTS),
      trim: r.pick(['#2a2d31', '#5b6067', '#d8dade', '#c9a227', '#9a3b2c', '#1e3a5f']),
      glow: r.pick(ROBOT_GLOWS),
      wear: r.chance(0.5) ? r.range(0, 0.25) : r.range(0.3, 0.8),
      chestLight: r.chance(0.7),
    };
    params.skin = '#9a9a9a';
  }
  return params;
}
