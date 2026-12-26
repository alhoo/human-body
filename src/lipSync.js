// Anatomically and acoustically realistic lip sync engine for `human-body`.
// Built directly on top of the rest-space FACS + 3D tongue rig in `src/faceExpression.js`
// with zero external dependencies or API keys:
//   - Canonical 15-viseme & 40-phoneme articulatory targets with dominance & asymmetric inertia
//   - Zero-dependency English G2P (lexicon, numbers, orthographic rules, [ARPABET], /IPA/)
//   - External viseme timeline import (Oculus/Meta OVR, Rhubarb A-H/X, ARKit/Polly/Azure)
//   - Cohen-Massaro dominance coarticulation solver with anticipatory lip rounding & jaw damping
//   - Multi-band acoustic audio lip sync (AudioBuffer, PCM Float32Array, WebAudio live stream)
//   - Hybrid text-to-audio alignment warping G2P syllables onto real acoustic speech islands
//   - High-level `createLipSync` controller with emotion blending, auto-blinks & head micro-motion

import { createFaceExpression } from './faceExpression.js';

const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const mix = (a, b, t) => a + (b - a) * t;
const smoothstep = (a, b, x) => {
  const t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};

// ---------------------------------------------------------------------------
// 1. Canonical 15-Viseme & 40-Phoneme Articulatory Tables
// ---------------------------------------------------------------------------

export const VISEME_NAMES = [
  'sil', 'PP', 'FF', 'TH', 'DD', 'kk', 'CH', 'SS', 'nn', 'RR', 'aa', 'E', 'I', 'O', 'U',
];

export const SPEECH_CHANNELS = [
  'jawOpen',
  'jawForward',
  'lipPart',
  'upperLipRaise',
  'lowerLipDepress',
  'lipPucker',
  'lipFunnel',
  'lipStretch',
  'lipPress',
  'lowerLipTuck',
  'dimpler',
  'chinRaise',
  'tongueUp',
  'tongueOut',
  'tongueBack',
];

/** Canonical 15 visemes (Oculus/Meta OVR layout) mapped to anatomical FACS + 3D tongue targets. */
export const VISEMES = {
  sil: {
    dominance: 0.35, leadMs: 65, lagMs: 85,
    weights: {},
  },
  PP: {
    dominance: 1.0, leadMs: 42, lagMs: 52,
    weights: { lipPress: 0.88, chinRaise: 0.22, jawOpen: 0.01 },
  },
  FF: {
    dominance: 0.94, leadMs: 50, lagMs: 56,
    weights: { lowerLipTuck: 0.86, upperLipRaise: 0.16, lipPart: 0.20, jawOpen: 0.05 },
  },
  TH: {
    dominance: 0.88, leadMs: 48, lagMs: 52,
    weights: { tongueOut: 0.82, tongueUp: 0.28, lipPart: 0.42, jawOpen: 0.13, lowerLipDepress: 0.14 },
  },
  DD: {
    dominance: 0.80, leadMs: 44, lagMs: 48,
    weights: { tongueUp: 0.84, lipPart: 0.34, lipStretch: 0.14, jawOpen: 0.10, jawForward: 0.18 },
  },
  kk: {
    dominance: 0.72, leadMs: 52, lagMs: 56,
    weights: { tongueBack: 0.82, lipPart: 0.36, jawOpen: 0.15, lowerLipDepress: 0.10 },
  },
  CH: {
    dominance: 0.86, leadMs: 95, lagMs: 72,
    weights: { lipFunnel: 0.82, lipPart: 0.28, jawOpen: 0.09, jawForward: 0.36 },
  },
  SS: {
    dominance: 0.86, leadMs: 56, lagMs: 60,
    weights: { lipStretch: 0.34, lipPart: 0.30, lowerLipDepress: 0.16, jawOpen: 0.055, jawForward: 0.42, tongueUp: 0.45 },
  },
  nn: {
    dominance: 0.78, leadMs: 46, lagMs: 50,
    weights: { tongueUp: 0.88, lipPart: 0.38, jawOpen: 0.13, lipStretch: 0.10 },
  },
  RR: {
    dominance: 0.76, leadMs: 95, lagMs: 72,
    weights: { lipFunnel: 0.54, lipPucker: 0.22, lipPart: 0.32, jawOpen: 0.12, tongueUp: 0.52, tongueBack: 0.28 },
  },
  aa: {
    dominance: 0.58, leadMs: 80, lagMs: 88,
    weights: { jawOpen: 0.34, lipPart: 0.55, lowerLipDepress: 0.22, upperLipRaise: 0.08, tongueBack: 0.26, lipStretch: 0.12 },
  },
  E: {
    dominance: 0.56, leadMs: 76, lagMs: 82,
    weights: { jawOpen: 0.21, lipPart: 0.48, lipStretch: 0.36, lowerLipDepress: 0.14, tongueUp: 0.18 },
  },
  I: {
    dominance: 0.60, leadMs: 74, lagMs: 80,
    weights: { jawOpen: 0.11, lipPart: 0.42, lipStretch: 0.58, lowerLipDepress: 0.12, dimpler: 0.10, tongueUp: 0.32 },
  },
  O: {
    dominance: 0.68, leadMs: 115, lagMs: 84,
    weights: { jawOpen: 0.26, lipFunnel: 0.68, lipPucker: 0.30, lipPart: 0.34, tongueBack: 0.38 },
  },
  U: {
    dominance: 0.78, leadMs: 125, lagMs: 86,
    weights: { jawOpen: 0.09, lipPucker: 0.78, lipFunnel: 0.34, lipPart: 0.14, tongueBack: 0.32 },
  },
};

export const ARPABET_TO_VISEME = {
  SIL: 'sil', SP: 'sil',
  P: 'PP', B: 'PP', M: 'PP',
  F: 'FF', V: 'FF',
  TH: 'TH', DH: 'TH',
  T: 'DD', D: 'DD',
  N: 'nn', L: 'nn',
  K: 'kk', G: 'kk', NG: 'kk', HH: 'kk', Y: 'I',
  CH: 'CH', JH: 'CH', SH: 'CH', ZH: 'CH',
  S: 'SS', Z: 'SS',
  R: 'RR', ER: 'RR',
  AA: 'aa', AE: 'aa', AH: 'aa',
  EH: 'E', EY: 'E',
  IH: 'I', IY: 'I',
  AO: 'O', OW: 'O',
  UH: 'U', UW: 'U', W: 'U',
  AY: 'aa', AW: 'aa', OY: 'O',
};

const DIPHTHONGS = {
  AY: ['AA', 'IY'],
  AW: ['AA', 'UW'],
  OY: ['AO', 'IY'],
  EY: ['EH', 'IY'],
  OW: ['AO', 'UW'],
};

// Fine-grained articulatory profiles per ARPAbet phone (refines base viseme target + duration)
export const PHONEME_PROFILES = {
  SIL: { viseme: 'sil', durMs: 140, isVowel: false },
  P:   { viseme: 'PP', durMs: 64, dominance: 1.0,  isStop: true,  weights: { lipPress: 0.94, chinRaise: 0.25, jawOpen: 0.0 } },
  B:   { viseme: 'PP', durMs: 60, dominance: 0.98, isStop: true,  weights: { lipPress: 0.90, chinRaise: 0.22, jawOpen: 0.01 } },
  M:   { viseme: 'PP', durMs: 68, dominance: 0.96, isNasal: true, weights: { lipPress: 0.86, chinRaise: 0.18, jawOpen: 0.01 } },
  F:   { viseme: 'FF', durMs: 78, dominance: 0.95, isFric: true,  weights: { lowerLipTuck: 0.90, upperLipRaise: 0.18, lipPart: 0.20, jawOpen: 0.05 } },
  V:   { viseme: 'FF', durMs: 68, dominance: 0.92, isFric: true,  weights: { lowerLipTuck: 0.82, upperLipRaise: 0.14, lipPart: 0.20, jawOpen: 0.05 } },
  TH:  { viseme: 'TH', durMs: 76, dominance: 0.89, isFric: true },
  DH:  { viseme: 'TH', durMs: 62, dominance: 0.84, isFric: true,  weights: { tongueOut: 0.70, tongueUp: 0.30, lipPart: 0.38, jawOpen: 0.11, lowerLipDepress: 0.12 } },
  T:   { viseme: 'DD', durMs: 62, dominance: 0.82, isStop: true },
  D:   { viseme: 'DD', durMs: 56, dominance: 0.78, isStop: true },
  N:   { viseme: 'nn', durMs: 64, dominance: 0.78, isNasal: true },
  L:   { viseme: 'nn', durMs: 70, dominance: 0.78, weights: { tongueUp: 0.90, lipPart: 0.42, jawOpen: 0.16, lipStretch: 0.12 } },
  K:   { viseme: 'kk', durMs: 66, dominance: 0.74, isStop: true },
  G:   { viseme: 'kk', durMs: 60, dominance: 0.70, isStop: true },
  NG:  { viseme: 'kk', durMs: 72, dominance: 0.72, isNasal: true },
  HH:  { viseme: 'kk', durMs: 58, dominance: 0.42, weights: { lipPart: 0.28, jawOpen: 0.12 } },
  Y:   { viseme: 'I',  durMs: 64, dominance: 0.68, weights: { jawOpen: 0.09, lipPart: 0.38, lipStretch: 0.56, tongueUp: 0.36 } },
  CH:  { viseme: 'CH', durMs: 88, dominance: 0.88, isFric: true, leadMs: 95 },
  JH:  { viseme: 'CH', durMs: 80, dominance: 0.86, isFric: true, leadMs: 95 },
  SH:  { viseme: 'CH', durMs: 90, dominance: 0.88, isFric: true, leadMs: 105 },
  ZH:  { viseme: 'CH', durMs: 76, dominance: 0.84, isFric: true, leadMs: 95 },
  S:   { viseme: 'SS', durMs: 88, dominance: 0.88, isFric: true },
  Z:   { viseme: 'SS', durMs: 74, dominance: 0.84, isFric: true },
  R:   { viseme: 'RR', durMs: 68, dominance: 0.78, leadMs: 100 },
  ER:  { viseme: 'RR', durMs: 98, dominance: 0.72, isVowel: true, leadMs: 95 },
  W:   { viseme: 'U',  durMs: 68, dominance: 0.84, leadMs: 125, weights: { jawOpen: 0.07, lipPucker: 0.84, lipFunnel: 0.34, lipPart: 0.12, tongueBack: 0.34 } },
  AA:  { viseme: 'aa', durMs: 108, isVowel: true, weights: { jawOpen: 0.38, lipPart: 0.58, lowerLipDepress: 0.24, upperLipRaise: 0.08, tongueBack: 0.34, lipStretch: 0.06 } },
  AE:  { viseme: 'aa', durMs: 106, isVowel: true, weights: { jawOpen: 0.32, lipPart: 0.54, lowerLipDepress: 0.20, upperLipRaise: 0.10, lipStretch: 0.32, tongueUp: 0.14 } },
  AH:  { viseme: 'aa', durMs: 80,  isVowel: true, weights: { jawOpen: 0.24, lipPart: 0.44, lowerLipDepress: 0.14, tongueBack: 0.14 } },
  AO:  { viseme: 'O',  durMs: 110, isVowel: true, leadMs: 115, weights: { jawOpen: 0.29, lipFunnel: 0.72, lipPucker: 0.28, lipPart: 0.38, tongueBack: 0.40 } },
  EH:  { viseme: 'E',  durMs: 94,  isVowel: true },
  EY:  { viseme: 'E',  durMs: 132, isVowel: true, isDiphthong: true },
  IH:  { viseme: 'I',  durMs: 78,  isVowel: true, weights: { jawOpen: 0.15, lipPart: 0.44, lipStretch: 0.42, lowerLipDepress: 0.12, tongueUp: 0.24 } },
  IY:  { viseme: 'I',  durMs: 104, isVowel: true, weights: { jawOpen: 0.09, lipPart: 0.40, lipStretch: 0.66, lowerLipDepress: 0.14, dimpler: 0.12, tongueUp: 0.34 } },
  OW:  { viseme: 'O',  durMs: 136, isVowel: true, isDiphthong: true, leadMs: 115 },
  UH:  { viseme: 'U',  durMs: 82,  isVowel: true, leadMs: 110, weights: { jawOpen: 0.14, lipPucker: 0.58, lipFunnel: 0.38, lipPart: 0.22, tongueBack: 0.30 } },
  UW:  { viseme: 'U',  durMs: 110, isVowel: true, leadMs: 125, weights: { jawOpen: 0.08, lipPucker: 0.82, lipFunnel: 0.36, lipPart: 0.12, tongueBack: 0.34 } },
  AY:  { viseme: 'aa', durMs: 146, isVowel: true, isDiphthong: true },
  AW:  { viseme: 'aa', durMs: 148, isVowel: true, isDiphthong: true },
  OY:  { viseme: 'O',  durMs: 146, isVowel: true, isDiphthong: true, leadMs: 110 },
};

/** Normalize Oculus OVR, Rhubarb (A-H/X), Polly, Azure, and ARPAbet labels to canonical 15 visemes. */
export const EXTERNAL_VISEME_MAP = {
  // Canonical / Oculus / Meta OVR
  sil: 'sil', silence: 'sil', rest: 'sil', neutral: 'sil',
  pp: 'PP', ff: 'FF', th: 'TH', dd: 'DD', kk: 'kk', ch: 'CH', ss: 'SS', nn: 'nn', rr: 'RR',
  aa: 'aa', e: 'E', i: 'I', o: 'O', u: 'U',
  // Rhubarb Lip Sync (Preston Blair A-H, X)
  X: 'sil', A: 'PP', B: 'kk', C: 'E', D: 'aa', E: 'O', F: 'U', G: 'FF', H: 'nn',
  // Polly / Azure / SpeechViseme aliases
  p: 'PP', b: 'PP', m: 'PP', f: 'FF', v: 'FF', t: 'DD', d: 'DD', k: 'kk', g: 'kk',
  s: 'SS', z: 'SS', n: 'nn', l: 'nn', r: 'RR', w: 'U', y: 'I',
  '@': 'E', a: 'aa', S: 'CH', T: 'TH',
  // ARKit / numeric Azure Viseme IDs (0..21)
  0: 'sil', 1: 'aa', 2: 'aa', 3: 'O', 4: 'E', 5: 'RR', 6: 'I', 7: 'U',
  8: 'O', 9: 'aa', 10: 'O', 11: 'aa', 12: 'kk', 13: 'RR', 14: 'nn',
  15: 'SS', 16: 'CH', 17: 'TH', 18: 'FF', 19: 'DD', 20: 'kk', 21: 'PP',
  // Full word aliases
  viseme_sil: 'sil', viseme_PP: 'PP', viseme_FF: 'FF', viseme_TH: 'TH',
  viseme_DD: 'DD', viseme_kk: 'kk', viseme_CH: 'CH', viseme_SS: 'SS',
  viseme_nn: 'nn', viseme_RR: 'RR', viseme_aa: 'aa', viseme_E: 'E',
  viseme_I: 'I', viseme_O: 'O', viseme_U: 'U',
};

function normalizeViseme(raw) {
  if (raw == null) return 'sil';
  if (typeof raw === 'number') return EXTERNAL_VISEME_MAP[raw] ?? 'sil';
  const s = String(raw).trim();
  if (VISEMES[s]) return s;
  if (EXTERNAL_VISEME_MAP[s]) return EXTERNAL_VISEME_MAP[s];
  const low = s.toLowerCase();
  if (EXTERNAL_VISEME_MAP[low]) return EXTERNAL_VISEME_MAP[low];
  const upper = s.toUpperCase().replace(/[0-2]$/, '');
  if (ARPABET_TO_VISEME[upper]) return ARPABET_TO_VISEME[upper];
  return 'sil';
}

// ---------------------------------------------------------------------------
// 2. Zero-Dependency English G2P (Lexicon, Numbers, Rules, [ARPABET], /IPA/)
// ---------------------------------------------------------------------------

const LEXICON = {
  a: 'AH0', an: 'AE1 N', the: 'DH AH0', of: 'AH1 V', to: 'T UW1', in: 'IH1 N', is: 'IH1 Z',
  it: 'IH1 T', be: 'B IY1', as: 'AE1 Z', at: 'AE1 T', on: 'AA1 N', by: 'B AY1', he: 'HH IY1',
  we: 'W IY1', me: 'M IY1', my: 'M AY1', no: 'N OW1', so: 'S OW1', do: 'D UW1', go: 'G OW1',
  or: 'AO1 R', up: 'AH1 P', us: 'AH1 S', am: 'AE1 M', if: 'IH1 F', oh: 'OW1', ah: 'AA1',
  hi: 'HH AY1', ok: 'OW2 K EY1', i: 'AY1',
  you: 'Y UW1', your: 'Y AO1 R', are: 'AA1 R', was: 'W AA1 Z', were: 'W ER1', been: 'B IH1 N',
  have: 'HH AE1 V', has: 'HH AE1 Z', had: 'HH AE1 D', does: 'D AH1 Z', done: 'D AH1 N',
  said: 'S EH1 D', says: 'S EH1 Z', come: 'K AH1 M', some: 'S AH1 M', from: 'F R AH1 M',
  they: 'DH EY1', them: 'DH EH1 M', their: 'DH EH1 R', there: 'DH EH1 R', where: 'W EH1 R',
  here: 'HH IH1 R', this: 'DH IH1 S', that: 'DH AE1 T', these: 'DH IY1 Z', those: 'DH OW1 Z',
  what: 'W AH1 T', when: 'W EH1 N', who: 'HH UW1', whom: 'HH UW1 M', whose: 'HH UW1 Z',
  which: 'W IH1 CH', why: 'W AY1', how: 'HH AW1', now: 'N AW1', out: 'AW1 T',
  one: 'W AH1 N', two: 'T UW1', three: 'TH R IY1', four: 'F AO1 R', five: 'F AY1 V',
  six: 'S IH1 K S', seven: 'S EH1 V AH0 N', eight: 'EY1 T', nine: 'N AY1 N', ten: 'T EH1 N',
  eleven: 'IH0 L EH1 V AH0 N', twelve: 'T W EH1 L V', thirteen: 'TH ER1 T IY1 N',
  fourteen: 'F AO1 R T IY1 N', fifteen: 'F IH1 F T IY1 N', sixteen: 'S IH1 K S T IY1 N',
  seventeen: 'S EH1 V AH0 N T IY1 N', eighteen: 'EY1 T IY1 N', nineteen: 'N AY1 N T IY1 N',
  twenty: 'T W EH1 N T IY0', thirty: 'TH ER1 T IY0', forty: 'F AO1 R T IY0',
  fifty: 'F IH1 F T IY0', sixty: 'S IH1 K S T IY0', seventy: 'S EH1 V AH0 N T IY0',
  eighty: 'EY1 T IY0', ninety: 'N AY1 N T IY0', hundred: 'HH AH1 N D R AH0 D',
  thousand: 'TH AW1 Z AH0 N D', zero: 'Z IH1 R OW0',
  with: 'W IH1 DH', would: 'W UH1 D', could: 'K UH1 D', should: 'SH UH1 D',
  shouldnt: 'SH UH1 D AH0 N T', give: 'G IH1 V', live: 'L IH1 V', love: 'L AH1 V',
  move: 'M UW1 V', prove: 'P R UW1 V', above: 'AH0 B AH1 V', glove: 'G L AH1 V',
  none: 'N AH1 N', gone: 'G AO1 N', once: 'W AH1 N S',
  many: 'M EH1 N IY0', any: 'EH1 N IY0', very: 'V EH1 R IY0', every: 'EH1 V R IY0',
  only: 'OW1 N L IY0', also: 'AO1 L S OW0', both: 'B OW1 TH', other: 'AH1 DH ER0',
  another: 'AH0 N AH1 DH ER0', mother: 'M AH1 DH ER0', father: 'F AA1 DH ER0',
  brother: 'B R AH1 DH ER0', water: 'W AO1 T ER0', woman: 'W UH1 M AH0 N',
  women: 'W IH1 M IH0 N', man: 'M AE1 N', men: 'M EH1 N', people: 'P IY1 P AH0 L',
  human: 'HH Y UW1 M AH0 N', humans: 'HH Y UW1 M AH0 N Z', body: 'B AA1 D IY0',
  bodies: 'B AA1 D IY0 Z', gene: 'JH IY1 N', genes: 'JH IY1 N Z',
  hello: 'HH AH0 L OW1', world: 'W ER1 L D', word: 'W ER1 D', words: 'W ER1 D Z',
  work: 'W ER1 K', know: 'N OW1', knew: 'N UW1', new: 'N UW1', few: 'F Y UW1',
  eye: 'AY1', eyes: 'AY1 Z', mouth: 'M AW1 TH', lip: 'L IH1 P', lips: 'L IH1 P S',
  tongue: 'T AH1 NG', tooth: 'T UW1 TH', teeth: 'T IY1 TH', jaw: 'JH AO1',
  smile: 'S M AY1 L', laugh: 'L AE1 F', voice: 'V OY1 S', sound: 'S AW1 N D',
  speech: 'S P IY1 CH', speak: 'S P IY1 K', speaks: 'S P IY1 K S', talk: 'T AO1 K',
  think: 'TH IH1 NG K', thought: 'TH AO1 T', though: 'DH OW1', through: 'TH R UW1',
  enough: 'IH0 N AH1 F', rough: 'R AH1 F', tough: 'T AH1 F', cough: 'K AO1 F',
  because: 'B IH0 K AO1 Z', about: 'AH0 B AW1 T', around: 'AH0 R AW1 N D',
  before: 'B IH0 F AO1 R', after: 'AE1 F T ER0', again: 'AH0 G EH1 N',
  against: 'AH0 G EH1 N S T', always: 'AO1 L W EY0 Z', almost: 'AO1 L M OW0 S T',
  already: 'AO0 L R EH1 D IY0', right: 'R AY1 T', light: 'L AY1 T', night: 'N AY1 T',
  great: 'G R EY1 T', break: 'B R EY1 K', heart: 'HH AA1 R T', head: 'HH EH1 D',
  bread: 'B R EH1 D', breath: 'B R EH1 TH', breathe: 'B R IY1 DH',
  put: 'P UH1 T', push: 'P UH1 SH', pull: 'P UH1 L', full: 'F UH1 L',
  good: 'G UH1 D', look: 'L UH1 K', book: 'B UH1 K', foot: 'F UH1 T', feet: 'F IY1 T',
  blood: 'B L AH1 D', flood: 'F L AH1 D', door: 'D AO1 R', floor: 'F L AO1 R',
  science: 'S AY1 AH0 N S', anatomy: 'AH0 N AE1 T AH0 M IY0', muscle: 'M AH1 S AH0 L',
  muscles: 'M AH1 S AH0 L Z', bone: 'B OW1 N', bones: 'B OW1 N Z',
  skin: 'S K IH1 N', hair: 'HH EH1 R', face: 'F EY1 S', hand: 'HH AE1 N D',
  finger: 'F IH1 NG G ER0', watch: 'W AA1 CH', walk: 'W AO1 K', warm: 'W AO1 R M',
  blue: 'B L UW1', true: 'T R UW1', sure: 'SH UH1 R',
  pure: 'P Y UH1 R', picture: 'P IH1 K CH ER0', future: 'F Y UW1 CH ER0',
  nature: 'N EY1 CH ER0', measure: 'M EH1 ZH ER0', pleasure: 'P L EH1 ZH ER0',
  vision: 'V IH1 ZH AH0 N', motion: 'M OW1 SH AH0 N', action: 'AE1 K SH AH0 N',
  sync: 'S IH1 NG K', realistic: 'R IY2 AH0 L IH1 S T IH0 K',
  welcome: 'W EH1 L K AH0 M', please: 'P L IY1 Z',
  thank: 'TH AE1 NG K', thanks: 'TH AE1 NG K S', yes: 'Y EH1 S', yeah: 'Y AE1',
  mama: 'M AA1 M AH0', papa: 'P AA1 P AH0', baby: 'B EY1 B IY0',
  brown: 'B R AW1 N', quick: 'K W IH1 K', fox: 'F AA1 K S', jumps: 'JH AH1 M P S',
  over: 'OW1 V ER0', lazy: 'L EY1 Z IY0', dog: 'D AO1 G', sheep: 'SH IY1 P',
  seashells: 'S IY1 SH EH2 L Z', seashore: 'S IY1 SH AO2 R', sells: 'S EH1 L Z',
  peter: 'P IY1 T ER0', piper: 'P AY1 P ER0', picked: 'P IH1 K T',
  pack: 'P AE1 K', pickled: 'P IH1 K AH0 L D', peppers: 'P EH1 P ER0 Z',
  smooth: 'S M UW1 DH', natural: 'N AE1 CH ER0 AH0 L', subtle: 'S AH1 T AH0 L',
  often: 'AO1 F AH0 N', listen: 'L IH1 S AH0 N', island: 'AY1 L AH0 N D',
  hour: 'AW1 ER0', honest: 'AA1 N AH0 S T', honor: 'AA1 N ER0',
  knee: 'N IY1', write: 'R AY1 T', wrong: 'R AO1 NG',
  sign: 'S AY1 N', design: 'D IH0 Z AY1 N', align: 'AH0 L AY1 N',
  calm: 'K AA1 M', half: 'HH AE1 F', could: 'K UH1 D', would: 'W UH1 D',
  should: 'SH UH1 D', build: 'B IH1 L D', built: 'B IH1 L T',
  friend: 'F R EH1 N D', friends: 'F R EH1 N D Z', beauty: 'B Y UW1 T IY0',
  beautiful: 'B Y UW1 T AH0 F AH0 L', real: 'R IY1 L', really: 'R IY1 L IY0',
  every: 'EH1 V R IY0', everyone: 'EH1 V R IY0 W AH2 N',
  everything: 'EH1 V R IY0 TH IH2 NG', something: 'S AH1 M TH IH0 NG',
  nothing: 'N AH1 TH IH0 NG', anything: 'EH1 N IY0 TH IH0 NG',
  open: 'OW1 P AH0 N', close: 'K L OW1 Z', closed: 'K L OW1 Z D',
  round: 'R AW1 N D', vowel: 'V AW1 AH0 L', vowels: 'V AW1 AH0 L Z',
  consonant: 'K AA1 N S AH0 N AH0 N T', viseme: 'V AY1 Z IY0 M',
  phoneme: 'F OW1 N IY0 M', audio: 'AO1 D IY0 OW0',
};

const ONES = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine',
  'ten', 'eleven', 'twelve', 'thirteen', 'fourteen', 'fifteen', 'sixteen', 'seventeen', 'eighteen', 'nineteen'];
const TENS = ['', '', 'twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy', 'eighty', 'ninety'];

function numberToWords(n) {
  if (!Number.isFinite(n) || n < 0 || n > 9999) return String(n);
  if (n < 20) return ONES[n];
  if (n < 100) return TENS[Math.floor(n / 10)] + (n % 10 ? ` ${ONES[n % 10]}` : '');
  if (n < 1000) {
    const rem = n % 100;
    return `${ONES[Math.floor(n / 100)]} hundred${rem ? ` ${numberToWords(rem)}` : ''}`;
  }
  const rem = n % 1000;
  return `${ONES[Math.floor(n / 1000)]} thousand${rem ? ` ${numberToWords(rem)}` : ''}`;
}

const IPA_MAP = [
  ['tʃ', 'CH'], ['dʒ', 'JH'], ['aɪ', 'AY'], ['aʊ', 'AW'], ['ɔɪ', 'OY'], ['eɪ', 'EY'], ['oʊ', 'OW'],
  ['θ', 'TH'], ['ð', 'DH'], ['ʃ', 'SH'], ['ʒ', 'ZH'], ['ŋ', 'NG'], ['ɹ', 'R'], ['ɚ', 'ER'], ['ɝ', 'ER'],
  ['ɑ', 'AA'], ['æ', 'AE'], ['ʌ', 'AH'], ['ə', 'AH'], ['ɔ', 'AO'], ['ɛ', 'EH'], ['ɪ', 'IH'],
  ['i', 'IY'], ['ʊ', 'UH'], ['u', 'UW'], ['p', 'P'], ['b', 'B'], ['m', 'M'], ['f', 'F'], ['v', 'V'],
  ['t', 'T'], ['d', 'D'], ['n', 'N'], ['l', 'L'], ['k', 'K'], ['g', 'G'], ['ɡ', 'G'],
  ['s', 'S'], ['z', 'Z'], ['r', 'R'], ['h', 'HH'], ['j', 'Y'], ['w', 'W'], ['e', 'EH'], ['o', 'OW'], ['a', 'AA'],
];

function parseIpaToken(ipa) {
  const out = [];
  let i = 0;
  while (i < ipa.length) {
    const ch = ipa[i];
    if (ch === 'ˈ' || ch === 'ˌ' || ch === 'ː' || ch === '.' || ch === ' ') { i++; continue; }
    let matched = false;
    for (const [sym, arp] of IPA_MAP) {
      if (ipa.startsWith(sym, i)) {
        out.push(arp + (PHONEME_PROFILES[arp]?.isVowel ? '1' : ''));
        i += sym.length;
        matched = true;
        break;
      }
    }
    if (!matched) i++;
  }
  return out;
}

const isVowelChar = (c) => c === 'a' || c === 'e' || c === 'i' || c === 'o' || c === 'u' || c === 'y';

function wordToArpabet(rawWord) {
  const clean = rawWord.toLowerCase().replace(/[^a-z']/g, '');
  if (!clean) return [];
  const noApos = clean.replace(/'/g, '');
  if (LEXICON[noApos]) return LEXICON[noApos].split(' ');
  if (LEXICON[clean]) return LEXICON[clean].split(' ');

  // Simple plural/past stem reuse
  if (noApos.length > 3 && noApos.endsWith('s') && LEXICON[noApos.slice(0, -1)]) {
    const base = LEXICON[noApos.slice(0, -1)].split(' ');
    const last = base[base.length - 1].replace(/[0-2]$/, '');
    if (/^(S|Z|SH|ZH|CH|JH)$/.test(last)) return [...base, 'IH0', 'Z'];
    if (/^(P|T|K|F|TH)$/.test(last)) return [...base, 'S'];
    return [...base, 'Z'];
  }
  if (noApos.length > 4 && noApos.endsWith('ing') && LEXICON[noApos.slice(0, -3)]) {
    return [...LEXICON[noApos.slice(0, -3)].split(' '), 'IH0', 'NG'];
  }

  // Ordered orthographic rules
  const w = noApos;
  const out = [];
  const hasSilentE = w.length > 2 && w.endsWith('e') && !isVowelChar(w[w.length - 2]) && !w.endsWith('le') && !w.endsWith('he');
  const len = hasSilentE ? w.length - 1 : w.length;

  let i = 0;
  let stressed = false;
  const pushV = (v) => {
    out.push(v + (stressed ? '0' : '1'));
    stressed = true;
  };

  while (i < len) {
    const rest = w.slice(i);
    const ch = w[i];
    const next = w[i + 1] ?? '';

    // Suffix & multi-char clusters
    if (rest.startsWith('tion') || rest.startsWith('sion')) {
      out.push(rest.startsWith('sion') && i > 0 && isVowelChar(w[i - 1]) ? 'ZH' : 'SH');
      pushV('AH');
      out.push('N');
      i += 4; continue;
    }
    if (rest.startsWith('ture')) { out.push('CH'); pushV('ER'); i += 4; continue; }
    if (rest.startsWith('ough')) { pushV('AO'); i += 4; continue; }
    if (rest.startsWith('igh'))  { pushV('AY'); i += 3; continue; }
    if (rest.startsWith('tch'))  { out.push('CH'); i += 3; continue; }
    if (rest.startsWith('dge'))  { out.push('JH'); i += 3; continue; }
    if (rest.startsWith('qu'))   { out.push('K', 'W'); i += 2; continue; }
    if (i === 0 && (rest.startsWith('kn') || rest.startsWith('gn'))) { out.push('N'); i += 2; continue; }
    if (i === 0 && rest.startsWith('wr')) { out.push('R'); i += 2; continue; }
    if (rest.startsWith('th')) { out.push(i === 0 && w.length <= 4 ? 'DH' : 'TH'); i += 2; continue; }
    if (rest.startsWith('sh')) { out.push('SH'); i += 2; continue; }
    if (rest.startsWith('ch')) { out.push('CH'); i += 2; continue; }
    if (rest.startsWith('ph')) { out.push('F'); i += 2; continue; }
    if (rest.startsWith('ng')) { out.push('NG'); i += 2; continue; }
    if (rest.startsWith('wh')) { out.push('W'); i += 2; continue; }
    if (rest.startsWith('ck')) { out.push('K'); i += 2; continue; }
    if (rest.startsWith('mb') && i + 2 === w.length) { out.push('M'); i += 2; continue; }

    // Vowel teams
    if (rest.startsWith('ee') || rest.startsWith('ea')) { pushV('IY'); i += 2; continue; }
    if (rest.startsWith('oo')) { pushV('UW'); i += 2; continue; }
    if (rest.startsWith('ou') || rest.startsWith('ow')) { pushV(rest.startsWith('ow') && i + 2 === len ? 'OW' : 'AW'); i += 2; continue; }
    if (rest.startsWith('oi') || rest.startsWith('oy')) { pushV('OY'); i += 2; continue; }
    if (rest.startsWith('au') || rest.startsWith('aw')) { pushV('AO'); i += 2; continue; }
    if (rest.startsWith('ai') || rest.startsWith('ay') || rest.startsWith('ey')) { pushV('EY'); i += 2; continue; }
    if (rest.startsWith('ei') || rest.startsWith('ie')) { pushV('IY'); i += 2; continue; }
    if (rest.startsWith('ue') || rest.startsWith('ui')) { pushV('UW'); i += 2; continue; }

    // R-colored vowels
    if (next === 'r' && (ch === 'a' || ch === 'e' || ch === 'i' || ch === 'o' || ch === 'u')) {
      if (ch === 'a') { pushV('AA'); out.push('R'); }
      else if (ch === 'o') { pushV('AO'); out.push('R'); }
      else { pushV('ER'); }
      i += 2; continue;
    }

    // Deduplicate double consonants
    if (!isVowelChar(ch) && ch === next) { i++; continue; }

    // Single letters
    const magicLong = hasSilentE && i === len - 2;
    switch (ch) {
      case 'a': pushV(magicLong ? 'EY' : 'AE'); break;
      case 'e': pushV(magicLong ? 'IY' : 'EH'); break;
      case 'i': pushV(magicLong ? 'AY' : 'IH'); break;
      case 'o': pushV(magicLong ? 'OW' : 'AA'); break;
      case 'u': pushV(magicLong ? 'UW' : 'AH'); break;
      case 'y':
        if (i === 0) out.push('Y');
        else pushV(i === len - 1 ? (w.length <= 3 ? 'AY' : 'IY') : 'IH');
        break;
      case 'b': out.push('B'); break;
      case 'c': out.push(next === 'e' || next === 'i' || next === 'y' ? 'S' : 'K'); break;
      case 'd': out.push('D'); break;
      case 'f': out.push('F'); break;
      case 'g': out.push(next === 'e' || next === 'i' || next === 'y' ? 'JH' : 'G'); break;
      case 'h': if (i === 0 || !isVowelChar(w[i - 1])) out.push('HH'); break;
      case 'j': out.push('JH'); break;
      case 'k': out.push('K'); break;
      case 'l': out.push('L'); break;
      case 'm': out.push('M'); break;
      case 'n': out.push('N'); break;
      case 'p': out.push('P'); break;
      case 'q': out.push('K'); break;
      case 'r': out.push('R'); break;
      case 's': out.push(i > 0 && isVowelChar(w[i - 1]) && (i + 1 === w.length || isVowelChar(next)) ? 'Z' : 'S'); break;
      case 't': out.push('T'); break;
      case 'v': out.push('V'); break;
      case 'w': out.push('W'); break;
      case 'x': out.push('K', 'S'); break;
      case 'z': out.push('Z'); break;
      default: break;
    }
    i++;
  }
  return out;
}

/**
 * Convert English text (with optional numbers, inline `[ARPABET]` brackets, and `/IPA/` tokens)
 * into a flat sequence of phoneme descriptors with stress and punctuation pause cues.
 */
export function textToPhonemes(text) {
  const input = String(text ?? '');
  const result = [];
  const tokenRe = /\[([^\]]+)\]|\/([^/]+)\/|\d+|[A-Za-z']+|([.,!?;:—–-])/g;
  let m;
  let lastWordIdx = -1;

  while ((m = tokenRe.exec(input)) !== null) {
    if (m[1]) {
      // Inline [ARPABET] override
      const parts = m[1].trim().split(/\s+/);
      for (const raw of parts) {
        const up = raw.toUpperCase();
        const base = up.replace(/[0-2]$/, '');
        const stress = /[0-2]$/.test(up) ? Number(up[up.length - 1]) : (PHONEME_PROFILES[base]?.isVowel ? 1 : 0);
        const viseme = ARPABET_TO_VISEME[base];
        if (!viseme) continue;
        result.push({
          phoneme: base,
          viseme,
          word: m[1],
          stress,
          pause: 0,
          isVowel: Boolean(PHONEME_PROFILES[base]?.isVowel),
          isDiphthong: Boolean(PHONEME_PROFILES[base]?.isDiphthong),
        });
        lastWordIdx = result.length - 1;
      }
      continue;
    }
    if (m[2]) {
      // Inline /IPA/ token
      for (const raw of parseIpaToken(m[2])) {
        const base = raw.replace(/[0-2]$/, '');
        const stress = /[0-2]$/.test(raw) ? Number(raw[raw.length - 1]) : 0;
        const viseme = ARPABET_TO_VISEME[base] ?? 'sil';
        result.push({
          phoneme: base,
          viseme,
          word: m[2],
          stress,
          pause: 0,
          isVowel: Boolean(PHONEME_PROFILES[base]?.isVowel),
          isDiphthong: Boolean(PHONEME_PROFILES[base]?.isDiphthong),
        });
        lastWordIdx = result.length - 1;
      }
      continue;
    }
    if (m[3]) {
      const p = m[3];
      const pause = (p === '.' || p === '!' || p === '?') ? 0.34
        : (p === ',' || p === ';' || p === ':') ? 0.18
          : 0.11;
      if (lastWordIdx >= 0) {
        result[lastWordIdx].phraseEnd = true;
        result[lastWordIdx].pause = Math.max(result[lastWordIdx].pause, pause);
      } else {
        result.push({ phoneme: 'SIL', viseme: 'sil', word: '', stress: 0, pause, isVowel: false, isDiphthong: false });
      }
      continue;
    }

    const token = m[0];
    const spokenWords = /^\d+$/.test(token) ? numberToWords(Number(token)).split(/\s+/) : [token];
    for (const w of spokenWords) {
      const phones = wordToArpabet(w);
      for (let pi = 0; pi < phones.length; pi++) {
        const raw = phones[pi];
        const base = raw.replace(/[0-2]$/, '');
        const stress = /[0-2]$/.test(raw) ? Number(raw[raw.length - 1]) : 0;
        const viseme = ARPABET_TO_VISEME[base] ?? 'sil';
        result.push({
          phoneme: base,
          viseme,
          word: w,
          wordStart: pi === 0,
          wordEnd: pi === phones.length - 1,
          stress,
          pause: 0,
          isVowel: Boolean(PHONEME_PROFILES[base]?.isVowel),
          isDiphthong: Boolean(PHONEME_PROFILES[base]?.isDiphthong),
        });
        lastWordIdx = result.length - 1;
      }
    }
  }
  return result;
}

// ---------------------------------------------------------------------------
// 3. Cohen–Massaro Dominance Coarticulation Engine
// ---------------------------------------------------------------------------

function targetWeightsFor(phoneme, viseme) {
  const prof = PHONEME_PROFILES[phoneme];
  const base = VISEMES[viseme] ?? VISEMES.sil;
  const src = prof?.weights ?? base.weights;
  const out = {};
  for (const ch of SPEECH_CHANNELS) out[ch] = src[ch] ?? 0;
  return out;
}

// Asymmetric raised-cosine / Gaussian articulatory influence kernels per physical group
const CHANNEL_GROUP = {
  lipPress:        { lead: 0.048, lag: 0.052, sharp: 1.85 },
  lowerLipTuck:    { lead: 0.050, lag: 0.056, sharp: 1.80 },
  lipPucker:       { lead: 0.125, lag: 0.085, sharp: 1.45 },
  lipFunnel:       { lead: 0.118, lag: 0.082, sharp: 1.45 },
  lipStretch:      { lead: 0.075, lag: 0.075, sharp: 1.55 },
  dimpler:         { lead: 0.075, lag: 0.075, sharp: 1.55 },
  lipPart:         { lead: 0.065, lag: 0.072, sharp: 1.55 },
  upperLipRaise:   { lead: 0.062, lag: 0.068, sharp: 1.60 },
  lowerLipDepress: { lead: 0.065, lag: 0.072, sharp: 1.60 },
  chinRaise:       { lead: 0.058, lag: 0.062, sharp: 1.70 },
  tongueUp:        { lead: 0.042, lag: 0.046, sharp: 1.90 },
  tongueOut:       { lead: 0.044, lag: 0.048, sharp: 1.90 },
  tongueBack:      { lead: 0.056, lag: 0.062, sharp: 1.65 },
  jawOpen:         { lead: 0.085, lag: 0.095, sharp: 1.40 },
  jawForward:      { lead: 0.062, lag: 0.068, sharp: 1.65 },
};

function dominanceKernel(t, start, end, lead, lag, sharp) {
  if (t >= start && t <= end) return 1;
  const d = t < start ? (start - t) / lead : (t - end) / lag;
  if (d >= 2.2) return 0;
  return Math.exp(-(d ** sharp) * 1.65);
}

function zeroWeights() {
  const out = {};
  for (const ch of SPEECH_CHANNELS) out[ch] = 0;
  return out;
}

function evaluateEventTrack(events, duration, tRaw, { intensity = 1.0, loop = false } = {}) {
  const t = loop && duration > 0 ? ((tRaw % duration) + duration) % duration : tRaw;
  const weights = zeroWeights();
  const visemeWeights = {};
  for (const v of VISEME_NAMES) visemeWeights[v] = 0;

  if (!events.length || t < -0.18 || t > duration + 0.18) {
    visemeWeights.sil = 1;
    return {
      weights,
      viseme: 'sil',
      phoneme: 'SIL',
      visemeWeights,
      speaking: false,
      progress: duration > 0 ? clamp(t / duration, 0, 1) : 1,
      stress: 0,
      headMotion: { pitch: 0, yaw: 0, roll: 0 },
    };
  }

  let activeEvent = null;
  let activeScore = 0;
  let speakingEnergy = 0;
  let stressVal = 0;
  let vSum = 0;

  const num = new Float32Array(SPEECH_CHANNELS.length);
  const den = new Float32Array(SPEECH_CHANNELS.length);

  for (let i = 0; i < events.length; i++) {
    const ev = events[i];
    if (t < ev.start - 0.28 || t > ev.end + 0.24) continue;

    const kCenter = dominanceKernel(t, ev.start, ev.end, 0.052, 0.058, 1.7);
    if (kCenter > activeScore) {
      activeScore = kCenter;
      activeEvent = ev;
    }
    const vis = ev.viseme ?? 'sil';
    const dom = ev.dominance ?? VISEMES[vis]?.dominance ?? 0.55;
    if (vis !== 'sil' && kCenter > 0.01) {
      const vw = kCenter * (ev.weight ?? 1);
      visemeWeights[vis] = (visemeWeights[vis] ?? 0) + vw;
      vSum += vw;
      speakingEnergy = Math.max(speakingEnergy, kCenter * (ev.weight ?? 1));
      if (ev.stress) stressVal = Math.max(stressVal, kCenter * (ev.stress === 1 ? 1.0 : 0.5));
    }

    const stressGain = ev.isVowel && ev.stress != null ? (ev.stress === 1 ? 1.12 : ev.stress === 2 ? 1.02 : 0.90) : 1.0;
    const evAmp = (ev.weight ?? 1) * intensity * stressGain;

    for (let c = 0; c < SPEECH_CHANNELS.length; c++) {
      const ch = SPEECH_CHANNELS[c];
      const spec = CHANNEL_GROUP[ch];
      const tgt = ev.target[ch] ?? 0;
      const k = dominanceKernel(t, ev.start, ev.end, spec.lead, spec.lag, spec.sharp);
      if (k <= 0.002) continue;

      // High-dominance labial closures & labiodentals strongly suppress competing vowel targets
      let effDom = dom;
      if ((ch === 'lipPress' || ch === 'lowerLipTuck') && tgt > 0.1) effDom *= 2.4;
      else if ((ch === 'tongueUp' || ch === 'tongueOut') && tgt > 0.1) effDom *= 1.85;
      else if ((ch === 'lipPucker' || ch === 'lipFunnel') && tgt > 0.1) effDom *= 1.45;
      else if (vis === 'sil') effDom = 0.24;

      const w = k * effDom;
      num[c] += w * tgt * evAmp;
      den[c] += w;
    }
  }

  for (let c = 0; c < SPEECH_CHANNELS.length; c++) {
    const ch = SPEECH_CHANNELS[c];
    // Relax smoothly toward neutral rest during pauses without diluting active articulatory targets
    const silenceFade = 1 - clamp(speakingEnergy * 1.15, 0, 0.92);
    const baseRest = (ch === 'lipPress' || ch === 'lowerLipTuck' || ch === 'tongueOut' || ch === 'tongueUp') ? 0.14 : 0.18;
    const restBias = baseRest * silenceFade;
    const d = den[c] + restBias;
    weights[ch] = d > 1e-6 ? clamp(num[c] / d, 0, 1) : 0;
  }

  // Non-linear physical jaw-to-lip closure compensation:
  // bilabial seals (/p, b, m/) and labiodental tucks (/f, v/) close mandible smoothly
  const press = weights.lipPress;
  const tuck = weights.lowerLipTuck;
  weights.jawOpen *= clamp(1 - 0.85 * press - 0.55 * tuck, 0.05, 1);
  weights.lipPart *= clamp(1 - 0.92 * press, 0, 1);
  // Rounding attenuates horizontal spread
  const round = Math.max(weights.lipPucker, weights.lipFunnel * 0.85);
  weights.lipStretch *= clamp(1 - 0.72 * round - 0.55 * press, 0, 1);

  if (vSum > 1e-4) {
    for (const v of VISEME_NAMES) visemeWeights[v] /= vSum;
  } else {
    visemeWeights.sil = 1;
  }

  const dominantViseme = activeEvent && activeScore > 0.20 ? (activeEvent.viseme ?? 'sil') : 'sil';
  const dominantPhoneme = activeEvent && activeScore > 0.20 ? (activeEvent.phoneme ?? 'SIL') : 'SIL';
  const speaking = speakingEnergy > 0.16 && t >= 0 && t <= duration;

  // Subtle prosodic head micro-dynamics driven by stress & phrasing
  const headPitch = speaking ? (-0.018 * stressVal + 0.008 * Math.sin(t * 2.1)) * clamp(intensity, 0.5, 1.3) : 0;
  const headYaw = speaking ? 0.014 * Math.sin(t * 1.15 + 0.4) * speakingEnergy : 0;
  const headRoll = speaking ? 0.012 * Math.sin(t * 1.45) * (0.4 + 0.6 * stressVal) : 0;

  return {
    weights,
    viseme: dominantViseme,
    phoneme: dominantPhoneme,
    visemeWeights,
    speaking,
    progress: duration > 0 ? clamp(t / duration, 0, 1) : 1,
    stress: stressVal,
    headMotion: { pitch: headPitch, yaw: headYaw, roll: headRoll },
  };
}

/**
 * Compile a timed coarticulation track from G2P phoneme descriptors.
 */
export function phonemesToTrack(phonemes, {
  wpm = 155,
  rate = 1.0,
  leadPad = 0.04,
  tailPad = 0.14,
} = {}) {
  const speed = clamp((wpm / 155) * rate, 0.35, 3.0);
  const events = [];
  const words = [];
  let t = leadPad;
  let curWord = null;

  for (let i = 0; i < phonemes.length; i++) {
    const p = phonemes[i];
    const prof = PHONEME_PROFILES[p.phoneme] ?? { viseme: p.viseme ?? 'sil', durMs: 75 };
    const viseme = p.viseme ?? prof.viseme ?? 'sil';
    let baseDur = (prof.durMs ?? 75) / 1000;
    if (p.isVowel) baseDur *= p.stress === 1 ? 1.16 : p.stress === 2 ? 1.02 : 0.78;
    if (p.phraseEnd) baseDur *= 1.25;
    const dur = Math.max(0.028, baseDur / speed);

    if (p.word && p.wordStart) {
      curWord = { word: p.word, start: t, end: t + dur };
      words.push(curWord);
    }

    const diph = DIPHTHONGS[p.phoneme];
    if (diph) {
      const d1 = dur * 0.62;
      const d2 = dur * 0.38;
      const [p1, p2] = diph;
      const v1 = ARPABET_TO_VISEME[p1] ?? viseme;
      const v2 = ARPABET_TO_VISEME[p2] ?? viseme;
      events.push({
        phoneme: p1,
        viseme: v1,
        word: p.word,
        start: t,
        end: t + d1,
        stress: p.stress ?? 0,
        isVowel: true,
        weight: 1.0,
        dominance: PHONEME_PROFILES[p1]?.dominance ?? VISEMES[v1]?.dominance ?? 0.6,
        leadMs: PHONEME_PROFILES[p1]?.leadMs ?? VISEMES[v1]?.leadMs ?? 75,
        target: targetWeightsFor(p1, v1),
      });
      events.push({
        phoneme: p2,
        viseme: v2,
        word: p.word,
        start: t + d1,
        end: t + d1 + d2,
        stress: p.stress ?? 0,
        isVowel: true,
        weight: 0.94,
        dominance: PHONEME_PROFILES[p2]?.dominance ?? VISEMES[v2]?.dominance ?? 0.62,
        leadMs: PHONEME_PROFILES[p2]?.leadMs ?? VISEMES[v2]?.leadMs ?? 90,
        target: targetWeightsFor(p2, v2),
      });
    } else if (p.phoneme !== 'SIL') {
      events.push({
        phoneme: p.phoneme,
        viseme,
        word: p.word,
        start: t,
        end: t + dur,
        stress: p.stress ?? 0,
        isVowel: Boolean(p.isVowel),
        weight: 1.0,
        dominance: prof.dominance ?? VISEMES[viseme]?.dominance ?? 0.65,
        leadMs: prof.leadMs ?? VISEMES[viseme]?.leadMs ?? 70,
        target: targetWeightsFor(p.phoneme, viseme),
      });
    }

    t += dur;
    if (curWord) curWord.end = t;
    if (p.pause > 0) t += p.pause / speed;
  }

  const duration = Math.max(0.05, t + tailPad);
  return {
    source: 'text',
    duration,
    events,
    words,
    phonemes,
    evaluate: (time, opts) => evaluateEventTrack(events, duration, time, opts),
  };
}

/** Convenience: convert English text directly into a timed coarticulated lip-sync track. */
export function textToLipSync(text, options = {}) {
  const phonemes = textToPhonemes(text);
  const track = phonemesToTrack(phonemes, options);
  track.text = String(text ?? '');
  return track;
}

/**
 * Import external viseme timelines (Oculus/Meta OVR, Rhubarb `mouthCues` A-H/X, Polly/Azure/ARKit).
 */
export function visemesToTrack(input, { duration = null, defaultHold = 0.09 } = {}) {
  const list = Array.isArray(input) ? input : (input?.mouthCues ?? input?.visemes ?? []);
  const events = [];
  let maxEnd = 0;

  for (let i = 0; i < list.length; i++) {
    const item = list[i];
    const start = Number(item.start ?? item.time ?? (item.timeMs != null ? item.timeMs / 1000 : 0));
    const next = list[i + 1];
    const nextStart = next ? Number(next.start ?? next.time ?? (next.timeMs != null ? next.timeMs / 1000 : start + defaultHold)) : null;
    const end = Number(item.end ?? (item.duration != null ? start + Number(item.duration) : (nextStart ?? start + defaultHold)));
    const viseme = normalizeViseme(item.viseme ?? item.value ?? item.id ?? 'sil');
    const weight = clamp(Number(item.weight ?? 1), 0, 1.5);
    const base = VISEMES[viseme] ?? VISEMES.sil;
    const target = targetWeightsFor(null, viseme);

    events.push({
      phoneme: viseme,
      viseme,
      start,
      end: Math.max(start + 0.015, end),
      stress: null,
      isVowel: viseme === 'aa' || viseme === 'E' || viseme === 'I' || viseme === 'O' || viseme === 'U',
      weight,
      dominance: base.dominance,
      leadMs: base.leadMs,
      target,
    });
    maxEnd = Math.max(maxEnd, end);
  }

  const totalDuration = Math.max(0.05, duration ?? maxEnd + 0.08);
  return {
    source: 'visemes',
    duration: totalDuration,
    events,
    evaluate: (time, opts) => evaluateEventTrack(events, totalDuration, time, opts),
  };
}

// ---------------------------------------------------------------------------
// 4. Multi-Band Acoustic Audio Lip Sync & Hybrid Text-Audio Alignment
// ---------------------------------------------------------------------------

function extractPcm(audio, options = {}) {
  if (audio && typeof audio.getChannelData === 'function') {
    return {
      samples: audio.getChannelData(0),
      sampleRate: audio.sampleRate || 44100,
    };
  }
  if (audio instanceof Float32Array) {
    return { samples: audio, sampleRate: options.sampleRate || 16000 };
  }
  if (audio && audio.samples) {
    return { samples: audio.samples, sampleRate: audio.sampleRate || options.sampleRate || 16000 };
  }
  throw new TypeError('analyzeAudioLipSync expects an AudioBuffer, { samples, sampleRate }, or Float32Array');
}

function goertzelPower(frame, len, sampleRate, freq) {
  if (freq >= sampleRate * 0.46) return 0;
  const k = Math.round((len * freq) / sampleRate);
  const w = (2 * Math.PI * k) / len;
  const coeff = 2 * Math.cos(w);
  let s1 = 0, s2 = 0;
  for (let i = 0; i < len; i++) {
    const s0 = frame[i] + coeff * s1 - s2;
    s2 = s1;
    s1 = s0;
  }
  return Math.max(0, s1 * s1 + s2 * s2 - coeff * s1 * s2) / (len * len);
}

function bandEnergy(frame, len, sampleRate, freqs) {
  let sum = 0, count = 0;
  for (let i = 0; i < freqs.length; i++) {
    if (freqs[i] < sampleRate * 0.46) {
      sum += goertzelPower(frame, len, sampleRate, freqs[i]);
      count++;
    }
  }
  return count > 0 ? Math.sqrt(sum / count) : 0;
}

const BANDS = {
  low:      [140, 220, 310],
  f1Lo:     [330, 420, 510],
  f1Hi:     [640, 760, 900],
  f2Back:   [780, 980, 1200],
  f2Front:  [1850, 2200, 2600],
  fricLo:   [3000, 3600, 4200],
  fricHi:   [5100, 6000, 7000],
};

function quantile(arr, q) {
  if (!arr.length) return 0;
  const sorted = Float32Array.from(arr).sort();
  const idx = clamp(Math.floor(q * (sorted.length - 1)), 0, sorted.length - 1);
  return sorted[idx];
}

function extractAcousticFrames(samples, sampleRate) {
  const hop = Math.max(1, Math.round(sampleRate * 0.010)); // 100 Hz frames
  const win = Math.max(64, Math.min(2048, Math.round(sampleRate * 0.020)));
  const hann = new Float32Array(win);
  for (let i = 0; i < win; i++) hann[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (win - 1)));
  const buf = new Float32Array(win);

  const nFrames = Math.max(1, Math.ceil(samples.length / hop));
  const frames = new Array(nFrames);
  const rmsArr = new Float32Array(nFrames);

  let prevSpec = 0;
  for (let f = 0; f < nFrames; f++) {
    const start = f * hop;
    let sumSq = 0, zc = 0, prev = 0;
    for (let i = 0; i < win; i++) {
      const idx = start + i;
      const x = idx < samples.length ? samples[idx] : 0;
      sumSq += x * x;
      if (i > 0 && ((x >= 0 && prev < 0) || (x < 0 && prev >= 0))) zc++;
      prev = x;
      buf[i] = x * hann[i];
    }
    const rms = Math.sqrt(sumSq / win);
    rmsArr[f] = rms;
    const zcr = zc / Math.max(1, win - 1);

    const bLow = bandEnergy(buf, win, sampleRate, BANDS.low);
    const bF1Lo = bandEnergy(buf, win, sampleRate, BANDS.f1Lo);
    const bF1Hi = bandEnergy(buf, win, sampleRate, BANDS.f1Hi);
    const bF2Back = bandEnergy(buf, win, sampleRate, BANDS.f2Back);
    const bF2Front = bandEnergy(buf, win, sampleRate, BANDS.f2Front);
    const bFricLo = bandEnergy(buf, win, sampleRate, BANDS.fricLo);
    const bFricHi = bandEnergy(buf, win, sampleRate, BANDS.fricHi);

    const specSum = bLow + bF1Lo + bF1Hi + bF2Back + bF2Front + bFricLo + bFricHi;
    const flux = Math.max(0, specSum - prevSpec);
    prevSpec = specSum;

    frames[f] = {
      time: f * 0.010,
      rms,
      zcr,
      flux,
      bLow,
      bF1Lo,
      bF1Hi,
      bF2Back,
      bF2Front,
      bFricLo,
      bFricHi,
    };
  }

  const floor = quantile(rmsArr, 0.15);
  const peak = Math.max(floor + 1e-4, quantile(rmsArr, 0.96), 0.02);
  const range = Math.max(1e-4, peak - floor);
  return { frames, floor, peak, range, duration: samples.length / sampleRate };
}

function classifyAcousticFrame(fr, normEnergy, gain = 1.0) {
  const weights = zeroWeights();
  const visemeWeights = {};
  for (const v of VISEME_NAMES) visemeWeights[v] = 0;

  if (normEnergy < 0.07) {
    visemeWeights.sil = 1;
    return { weights, viseme: 'sil', visemeWeights, speaking: false };
  }

  const e = clamp(normEnergy * gain, 0, 1.15);
  const eps = 1e-6;
  const f1Lo = fr.bF1Lo, f1Hi = fr.bF1Hi;
  const f2Back = fr.bF2Back, f2Front = fr.bF2Front;
  const fricLo = fr.bFricLo, fricHi = fr.bFricHi;
  const voice = fr.bLow + f1Lo + f1Hi + f2Back * 0.5;
  const fric = fricLo + fricHi;

  // Fricative vs voiced vowel ratio
  const fricRatio = fric / (fric + voice + eps);
  const sibilantBias = fricHi / (fricHi + fricLo + eps);
  const openRatio = f1Hi / (f1Hi + f1Lo + eps);
  const frontRatio = f2Front / (f2Front + f2Back + eps);

  let viseme = 'aa';
  if (fricRatio > 0.38 || (fr.zcr > 0.24 && fric > voice * 0.32)) {
    // Unvoiced sibilant / postalveolar / labiodental fricative
    if (sibilantBias > 0.48) {
      viseme = 'SS';
      Object.assign(weights, VISEMES.SS.weights);
      visemeWeights.SS = 0.85;
      visemeWeights.FF = 0.15;
    } else if (fricLo > fricHi * 1.15 && fr.zcr > 0.16) {
      viseme = 'CH';
      Object.assign(weights, VISEMES.CH.weights);
      visemeWeights.CH = 0.80;
      visemeWeights.SS = 0.20;
    } else {
      viseme = 'FF';
      Object.assign(weights, VISEMES.FF.weights);
      visemeWeights.FF = 0.78;
      visemeWeights.CH = 0.22;
    }
    const fScale = clamp(0.45 + 0.55 * e, 0.35, 1.0);
    for (const ch of SPEECH_CHANNELS) weights[ch] *= fScale;
  } else {
    // Voiced vowel continuum using F1 (openness) & F2 (front spread vs back round)
    const wAA = smoothstep(0.42, 0.76, openRatio) * smoothstep(0.65, 0.25, frontRatio);
    const wI = smoothstep(0.55, 0.22, openRatio) * smoothstep(0.42, 0.76, frontRatio);
    const wU = smoothstep(0.56, 0.22, openRatio) * smoothstep(0.48, 0.18, frontRatio);
    const wO = smoothstep(0.28, 0.62, openRatio) * smoothstep(0.55, 0.20, frontRatio) * 0.85;
    const wE = Math.max(0.05, 1 - Math.min(1, wAA + wI + wU + wO) * 0.75) * smoothstep(0.25, 0.58, frontRatio);
    const total = wAA + wI + wU + wO + wE + eps;
    const comps = [['aa', wAA / total], ['I', wI / total], ['U', wU / total], ['O', wO / total], ['E', wE / total]];

    let bestV = 'aa', bestW = -1;
    for (const [vn, vw] of comps) {
      visemeWeights[vn] = vw;
      if (vw > bestW) { bestW = vw; bestV = vn; }
      const tgt = VISEMES[vn].weights;
      for (const ch of SPEECH_CHANNELS) weights[ch] += (tgt[ch] ?? 0) * vw;
    }
    viseme = bestV;
    const vScale = clamp(0.35 + 0.72 * e, 0.25, 1.12);
    weights.jawOpen *= vScale;
    weights.lipPart *= vScale;
    weights.lowerLipDepress *= vScale;
    weights.lipPucker *= clamp(0.55 + 0.45 * e, 0.4, 1.0);
    weights.lipFunnel *= clamp(0.55 + 0.45 * e, 0.4, 1.0);
    weights.lipStretch *= clamp(0.55 + 0.45 * e, 0.4, 1.0);
  }

  return { weights, viseme, visemeWeights, speaking: true };
}

function buildAcousticTrack(ac, { gain = 1.0 } = {}) {
  const { frames, floor, range, duration } = ac;
  const n = frames.length;
  const normE = new Float32Array(n);
  const outFrames = new Array(n);

  for (let i = 0; i < n; i++) {
    normE[i] = clamp((frames[i].rms - floor) / range, 0, 1.15);
  }

  // Lookahead plosive stop-closure detection: brief dip (20..95 ms) between voiced energy followed by burst
  const stopClosure = new Float32Array(n);
  for (let i = 2; i < n - 3; i++) {
    if (normE[i] > 0.14) continue;
    let voicedBefore = false;
    for (let k = Math.max(0, i - 10); k < i; k++) if (normE[k] > 0.24) { voicedBefore = true; break; }
    if (!voicedBefore) continue;
    let burstAfter = false;
    let burstFlux = 0;
    for (let k = i + 1; k < Math.min(n, i + 9); k++) {
      if (normE[k] > 0.22 && frames[k].flux > 0.008) {
        burstAfter = true;
        burstFlux = Math.max(burstFlux, frames[k].bFricLo + frames[k].bFricHi);
        break;
      }
    }
    if (burstAfter) stopClosure[i] = burstFlux > 0.01 ? 0.65 : 0.90; // 0.90 -> PP, 0.65 -> DD
  }

  // Smooth asymmetric attack/release filtering over the 100 Hz frame sequence
  const smoothW = zeroWeights();
  for (let i = 0; i < n; i++) {
    let raw = classifyAcousticFrame(frames[i], normE[i], gain);
    if (stopClosure[i] > 0.75) {
      raw = {
        weights: targetWeightsFor('P', 'PP'),
        viseme: 'PP',
        visemeWeights: { sil: 0, PP: 1 },
        speaking: true,
      };
    } else if (stopClosure[i] > 0.5) {
      raw = {
        weights: targetWeightsFor('D', 'DD'),
        viseme: 'DD',
        visemeWeights: { sil: 0, DD: 1 },
        speaking: true,
      };
    }

    for (const ch of SPEECH_CHANNELS) {
      const target = raw.weights[ch] ?? 0;
      const rising = target > smoothW[ch];
      const alpha = (ch === 'lipPress' || ch === 'lowerLipTuck')
        ? (rising ? 0.65 : 0.45)
        : (rising ? 0.42 : 0.26);
      smoothW[ch] += (target - smoothW[ch]) * alpha;
    }

    outFrames[i] = {
      time: frames[i].time,
      energy: normE[i],
      viseme: raw.viseme,
      visemeWeights: raw.visemeWeights,
      speaking: raw.speaking,
      weights: { ...smoothW },
    };
  }

  // Compress runs into discrete events for easy inspection
  const events = [];
  for (let i = 0; i < n; i++) {
    const f = outFrames[i];
    if (!events.length || events[events.length - 1].viseme !== f.viseme) {
      events.push({ viseme: f.viseme, start: f.time, end: f.time + 0.010, energy: f.energy });
    } else {
      const ev = events[events.length - 1];
      ev.end = f.time + 0.010;
      ev.energy = Math.max(ev.energy, f.energy);
    }
  }

  return {
    source: 'audio',
    duration,
    fps: 100,
    frames: outFrames,
    events,
    evaluate(tRaw, { intensity = 1.0, loop = false } = {}) {
      const t = loop && duration > 0 ? ((tRaw % duration) + duration) % duration : tRaw;
      if (n === 0 || t < 0 || t > duration) {
        return {
          weights: zeroWeights(),
          viseme: 'sil',
          phoneme: 'SIL',
          visemeWeights: { sil: 1 },
          speaking: false,
          progress: duration > 0 ? clamp(t / duration, 0, 1) : 1,
          stress: 0,
          headMotion: { pitch: 0, yaw: 0, roll: 0 },
        };
      }
      const fi = t * 100;
      const i0 = clamp(Math.floor(fi), 0, n - 1);
      const i1 = Math.min(n - 1, i0 + 1);
      const u = fi - i0;
      const a = outFrames[i0], b = outFrames[i1];
      const weights = zeroWeights();
      for (const ch of SPEECH_CHANNELS) {
        weights[ch] = clamp(mix(a.weights[ch], b.weights[ch], u) * intensity, 0, 1);
      }
      const energy = mix(a.energy, b.energy, u);
      const speaking = a.speaking || b.speaking || energy > 0.08;
      return {
        weights,
        viseme: u < 0.5 ? a.viseme : b.viseme,
        phoneme: u < 0.5 ? a.viseme : b.viseme,
        visemeWeights: u < 0.5 ? a.visemeWeights : b.visemeWeights,
        speaking,
        progress: duration > 0 ? clamp(t / duration, 0, 1) : 1,
        stress: energy,
        headMotion: {
          pitch: speaking ? -0.015 * energy : 0,
          yaw: speaking ? 0.012 * Math.sin(t * 1.2) * energy : 0,
          roll: speaking ? 0.010 * Math.sin(t * 1.55) * energy : 0,
        },
      };
    },
  };
}

/**
 * Hybrid acoustic-phonetic alignment: detects voiced/active speech islands in the audio,
 * warps the G2P phoneme timeline onto those islands, and modulates intensity by the real RMS contour.
 */
export function alignTextToAudio(audio, text, options = {}) {
  const { samples, sampleRate } = extractPcm(audio, options);
  const ac = extractAcousticFrames(samples, sampleRate);
  const { frames, floor, range, duration } = ac;
  const n = frames.length;
  const normE = Float32Array.from(frames, (fr) => clamp((fr.rms - floor) / range, 0, 1.15));

  // Find active speech islands separated by >= 110 ms silence
  const islands = [];
  let inSpeech = false, sStart = 0, silCount = 0;
  for (let i = 0; i < n; i++) {
    const active = normE[i] > 0.08 || (frames[i].bFricHi + frames[i].bFricLo) > floor * 0.9;
    if (active) {
      if (!inSpeech) { inSpeech = true; sStart = i * 0.010; }
      silCount = 0;
    } else if (inSpeech) {
      silCount++;
      if (silCount >= 11) {
        const end = (i - silCount + 1) * 0.010;
        if (end - sStart >= 0.04) islands.push([sStart, end]);
        inSpeech = false;
      }
    }
  }
  if (inSpeech) {
    const end = duration;
    if (end - sStart >= 0.04) islands.push([sStart, end]);
  }

  const baseTrack = textToLipSync(text, { wpm: options.wpm ?? 155, rate: 1.0, leadPad: 0, tailPad: 0 });
  if (!baseTrack.events.length || !islands.length) {
    return buildAcousticTrack(ac, { gain: options.gain ?? 1.0 });
  }

  const speechStart = islands[0][0];
  const speechEnd = islands[islands.length - 1][1];
  const totalAudioSpan = Math.max(0.05, speechEnd - speechStart);
  const rawStart = baseTrack.events[0].start;
  const rawEnd = baseTrack.events[baseTrack.events.length - 1].end;
  const rawSpan = Math.max(0.05, rawEnd - rawStart);

  // Map cumulative G2P speech time onto cumulative active acoustic island time
  const islandCum = [];
  let totalIsland = 0;
  for (const [a, b] of islands) {
    islandCum.push({ start: a, end: b, c0: totalIsland, c1: totalIsland + (b - a) });
    totalIsland += (b - a);
  }
  const mapTime = (tG2p) => {
    const u = clamp((tG2p - rawStart) / rawSpan, 0, 1);
    if (islands.length === 1) return speechStart + u * totalAudioSpan;
    const target = u * totalIsland;
    for (const isl of islandCum) {
      if (target <= isl.c1 + 1e-6) {
        const lu = (target - isl.c0) / Math.max(1e-5, isl.c1 - isl.c0);
        return isl.start + clamp(lu, 0, 1) * (isl.end - isl.start);
      }
    }
    return speechEnd;
  };

  const events = baseTrack.events.map((ev) => {
    const start = mapTime(ev.start);
    const end = Math.max(start + 0.018, mapTime(ev.end));
    const midIdx = clamp(Math.round(((start + end) * 0.5) * 100), 0, n - 1);
    const eMod = clamp(0.68 + 0.45 * normE[midIdx], 0.55, 1.15);
    return { ...ev, start, end, weight: (ev.weight ?? 1) * eMod };
  });

  return {
    source: 'hybrid',
    duration,
    events,
    islands,
    words: baseTrack.words,
    text: String(text ?? ''),
    evaluate: (t, opts) => evaluateEventTrack(events, duration, t, opts),
  };
}

/**
 * Analyze an AudioBuffer or raw PCM `{ samples, sampleRate }` into a lip-sync track.
 * Pass `{ text }` to enable hybrid acoustic-phonetic alignment (`alignTextToAudio`).
 */
export function analyzeAudioLipSync(audio, options = {}) {
  if (options.text) return alignTextToAudio(audio, options.text, options);
  const { samples, sampleRate } = extractPcm(audio, options);
  const ac = extractAcousticFrames(samples, sampleRate);
  return buildAcousticTrack(ac, { gain: options.gain ?? 1.0 });
}

// ---------------------------------------------------------------------------
// 5. Emotion Blending & Real-Time Streaming Controller (`createLipSync`)
// ---------------------------------------------------------------------------

/**
 * Physiologically layer a speech FACS frame over a base emotional expression.
 * Attenuates `smile`/`dimpler` during rounded, bilabial, and labiodental consonants so lips
 * can still physically seal (`/p, b, m/`) or round (`/u, o/`) while smiling warmly.
 */
export function blendSpeechWithExpression(baseExpr = {}, speechWeights = {}, { speechAmount = 1 } = {}) {
  const out = { ...baseExpr };
  const s = clamp(speechAmount, 0, 1.5);
  const seal = Math.max(speechWeights.lipPress ?? 0, speechWeights.lowerLipTuck ?? 0);
  const round = Math.max(speechWeights.lipPucker ?? 0, speechWeights.lipFunnel ?? 0);
  const smileKeep = clamp(1 - (0.62 * seal + 0.52 * round) * s, 0.20, 1);

  for (const k of ['smile', 'smileL', 'smileR', 'dimpler', 'dimplerL', 'dimplerR']) {
    if (out[k] != null) out[k] *= smileKeep;
  }

  for (const ch of SPEECH_CHANNELS) {
    const bv = baseExpr[ch] ?? 0;
    const sv = (speechWeights[ch] ?? 0) * s;
    if (ch === 'jawOpen' || ch === 'lipPart') {
      out[ch] = Math.max(bv * (1 - 0.65 * clamp(seal * s, 0, 1)), sv);
    } else if (ch === 'dimpler') {
      out[ch] = clamp(Math.max(bv, sv), 0, 1);
    } else {
      out[ch] = clamp(bv + sv, 0, 1);
    }
  }
  return out;
}

function asymmetricBlink(phase, dur = 0.165) {
  const u = phase / dur;
  if (u <= 0 || u >= 1) return 0;
  if (u < 0.38) {
    const k = u / 0.38;
    return k * k * (3 - 2 * k);
  }
  const k = (u - 0.38) / 0.62;
  return (1 - k) ** 1.65;
}

/**
 * Create a high-level real-time lip-sync controller attached to an `actor` or `character`.
 *
 * @param {object} people - Loaded humans pack from `loadHumans()`
 * @param {object} target - Actor from `createHuman()` or character from `buildHuman()`
 * @param {object} [options]
 */
export function createLipSync(people, target, {
  autoBlink = true,
  naturalMotion = true,
  applyHeadMotion = false,
  intensity = 1.0,
  faceExpression = null,
} = {}) {
  const character = target?.character ?? target;
  const face = faceExpression ?? target?._faceExpression ?? character?._faceExpression ?? createFaceExpression(people, character);

  let track = null;
  let playing = false;
  let paused = false;
  let loop = false;
  let playTime = 0;
  let playRate = 1.0;
  let curIntensity = intensity;
  let baseExpr = {};

  // Manual viseme audition hold
  let holdViseme = null;
  let holdWeight = 0;
  const smoothedManual = zeroWeights();

  // Live audio / streaming PCM state
  let liveAnalyser = null;
  let liveCtx = null;
  let liveSourceNode = null;
  let liveBuf = null;
  const liveSmooth = zeroWeights();
  let liveViseme = 'sil';
  let liveEnergy = 0;
  let liveMode = false;

  // Auto-blink state
  let blinkTimer = 2.6;
  let blinkPhase = -1;
  let elapsed = 0;

  const state = {
    viseme: 'sil',
    phoneme: 'SIL',
    speaking: false,
    progress: 0,
    time: 0,
    duration: 0,
    source: 'idle',
    headMotion: { pitch: 0, yaw: 0, roll: 0 },
    weights: zeroWeights(),
  };

  function disconnectAudio() {
    try { liveSourceNode?.disconnect?.(); } catch { /* noop */ }
    try { liveAnalyser?.disconnect?.(); } catch { /* noop */ }
    liveSourceNode = null;
    liveAnalyser = null;
    liveBuf = null;
    liveCtx = null;
    liveMode = false;
  }

  function stepAudioSamples(samples, sampleRate = 16000, dt = 1 / 60) {
    if (!samples || !samples.length) return state;
    liveMode = true;
    const win = Math.min(samples.length, Math.max(64, Math.round(sampleRate * 0.024)));
    const slice = samples.length > win ? samples.subarray(samples.length - win) : samples;
    const buf = new Float32Array(win);
    let sumSq = 0, zc = 0;
    for (let i = 0; i < win; i++) {
      const x = slice[i];
      sumSq += x * x;
      if (i > 0 && ((x >= 0 && slice[i - 1] < 0) || (x < 0 && slice[i - 1] >= 0))) zc++;
      buf[i] = x * 0.5 * (1 - Math.cos((2 * Math.PI * i) / Math.max(1, win - 1)));
    }
    const rms = Math.sqrt(sumSq / win);
    const fr = {
      rms,
      zcr: zc / Math.max(1, win - 1),
      bLow: bandEnergy(buf, win, sampleRate, BANDS.low),
      bF1Lo: bandEnergy(buf, win, sampleRate, BANDS.f1Lo),
      bF1Hi: bandEnergy(buf, win, sampleRate, BANDS.f1Hi),
      bF2Back: bandEnergy(buf, win, sampleRate, BANDS.f2Back),
      bF2Front: bandEnergy(buf, win, sampleRate, BANDS.f2Front),
      bFricLo: bandEnergy(buf, win, sampleRate, BANDS.fricLo),
      bFricHi: bandEnergy(buf, win, sampleRate, BANDS.fricHi),
    };
    const normE = clamp((rms - 0.008) / 0.14, 0, 1.15);
    const raw = classifyAcousticFrame(fr, normE, curIntensity);
    const kAtk = clamp(dt * 28, 0.15, 0.85);
    const kRel = clamp(dt * 14, 0.08, 0.55);
    for (const ch of SPEECH_CHANNELS) {
      const tgt = raw.weights[ch] ?? 0;
      const k = tgt > liveSmooth[ch] ? kAtk : kRel;
      liveSmooth[ch] += (tgt - liveSmooth[ch]) * k;
    }
    liveViseme = raw.viseme;
    liveEnergy = normE;
    return state;
  }

  function update(dt = 1 / 60) {
    elapsed += Math.max(0, dt);
    let speech = null;

    if (liveAnalyser && liveBuf && liveCtx) {
      liveAnalyser.getFloatTimeDomainData(liveBuf);
      stepAudioSamples(liveBuf, liveCtx.sampleRate, dt);
    }

    if (holdViseme != null) {
      const tgt = targetWeightsFor(null, normalizeViseme(holdViseme));
      const k = clamp(dt * 18, 0.18, 0.75);
      for (const ch of SPEECH_CHANNELS) {
        smoothedManual[ch] += ((tgt[ch] ?? 0) * holdWeight - smoothedManual[ch]) * k;
      }
      speech = {
        weights: smoothedManual,
        viseme: normalizeViseme(holdViseme),
        phoneme: normalizeViseme(holdViseme),
        visemeWeights: { [normalizeViseme(holdViseme)]: holdWeight },
        speaking: holdViseme !== 'sil' && holdWeight > 0.05,
        progress: 0,
        stress: holdWeight * 0.5,
        headMotion: { pitch: 0, yaw: 0, roll: 0 },
      };
      state.source = 'manual';
    } else if (liveMode) {
      speech = {
        weights: liveSmooth,
        viseme: liveViseme,
        phoneme: liveViseme,
        visemeWeights: { [liveViseme]: 1 },
        speaking: liveEnergy > 0.08,
        progress: 0,
        stress: liveEnergy,
        headMotion: {
          pitch: liveEnergy > 0.08 ? -0.015 * liveEnergy : 0,
          yaw: liveEnergy > 0.08 ? 0.011 * Math.sin(elapsed * 1.2) * liveEnergy : 0,
          roll: liveEnergy > 0.08 ? 0.009 * Math.sin(elapsed * 1.55) * liveEnergy : 0,
        },
      };
      state.source = 'live';
    } else if (track && playing) {
      if (!paused) playTime += Math.max(0, dt) * playRate;
      if (!loop && playTime > track.duration) {
        playTime = track.duration;
        playing = false;
      }
      speech = track.evaluate(playTime, { intensity: curIntensity, loop });
      state.source = track.source ?? 'track';
    } else {
      speech = {
        weights: zeroWeights(),
        viseme: 'sil',
        phoneme: 'SIL',
        visemeWeights: { sil: 1 },
        speaking: false,
        progress: track ? clamp(playTime / Math.max(1e-5, track.duration), 0, 1) : 0,
        stress: 0,
        headMotion: { pitch: 0, yaw: 0, roll: 0 },
      };
      state.source = track ? (track.source ?? 'track') : 'idle';
    }

    const combined = blendSpeechWithExpression(baseExpr, speech.weights, { speechAmount: 1 });

    // Natural prosodic brow/nostril micro-dynamics while speaking
    if (naturalMotion && speech.speaking) {
      const sAmt = clamp(speech.stress, 0, 1);
      combined.innerBrowL = clamp((combined.innerBrowL ?? combined.innerBrow ?? 0) + 0.14 * sAmt, -0.5, 1.1);
      combined.innerBrowR = clamp((combined.innerBrowR ?? combined.innerBrow ?? 0) + 0.14 * sAmt, -0.5, 1.1);
      combined.outerBrowL = clamp((combined.outerBrowL ?? combined.outerBrow ?? 0) + 0.10 * sAmt, -0.5, 1.1);
      combined.outerBrowR = clamp((combined.outerBrowR ?? combined.outerBrow ?? 0) + 0.10 * sAmt, -0.5, 1.1);
      combined.nostrilFlare = clamp((combined.nostrilFlare ?? 0) + 0.12 * sAmt, 0, 1);
    }

    // Optional physiological auto-blink (~every 2.8..5.4 s)
    if (autoBlink) {
      if (blinkPhase >= 0) {
        blinkPhase += Math.max(0, dt);
        const bv = asymmetricBlink(blinkPhase, 0.165);
        combined.blinkL = Math.max(combined.blinkL ?? combined.blink ?? 0, bv);
        combined.blinkR = Math.max(combined.blinkR ?? combined.blink ?? 0, bv);
        if (blinkPhase >= 0.165) {
          blinkPhase = -1;
          blinkTimer = 2.8 + ((Math.sin(elapsed * 12.9898) * 43758.5453) % 1 + 1) % 1 * 2.6;
        }
      } else {
        blinkTimer -= Math.max(0, dt);
        if (blinkTimer <= 0) blinkPhase = 0;
      }
    }

    face.update(combined);

    if (applyHeadMotion && character.human?.byName?.Bip01_Head) {
      const head = character.human.byName.Bip01_Head;
      head.rotation.x += speech.headMotion.pitch * 0.25;
      head.rotation.y += speech.headMotion.yaw * 0.25;
      head.rotation.z += speech.headMotion.roll * 0.25;
    }

    state.viseme = speech.viseme;
    state.phoneme = speech.phoneme;
    state.speaking = speech.speaking;
    state.progress = speech.progress;
    state.time = playTime;
    state.duration = track?.duration ?? 0;
    state.headMotion = speech.headMotion;
    state.weights = combined;
    return state;
  }

  return {
    face,
    state,
    visemes: VISEME_NAMES,
    get track() { return track; },

    playTrack(nextTrack, opts = {}) {
      disconnectAudio();
      holdViseme = null;
      track = nextTrack;
      playTime = Number(opts.startTime ?? 0);
      playRate = Number(opts.rate ?? 1.0);
      loop = Boolean(opts.loop);
      if (opts.intensity != null) curIntensity = Number(opts.intensity);
      playing = true;
      paused = false;
      return track;
    },

    speakText(text, opts = {}) {
      const t = textToLipSync(text, opts);
      return this.playTrack(t, { ...opts, rate: 1.0 }); // rate already baked into G2P durations
    },

    speakAudio(audioOrPcm, opts = {}) {
      const t = analyzeAudioLipSync(audioOrPcm, opts);
      return this.playTrack(t, opts);
    },

    connectAudio(source, { audioContext = null, fftSize = 1024, smoothingTimeConstant = 0.55 } = {}) {
      disconnectAudio();
      holdViseme = null;
      const AC = globalThis.AudioContext || globalThis.webkitAudioContext;
      const ctx = audioContext ?? (AC ? new AC() : null);
      if (!ctx) throw new Error('WebAudio AudioContext is unavailable in this environment');
      const analyser = ctx.createAnalyser();
      analyser.fftSize = fftSize;
      analyser.smoothingTimeConstant = smoothingTimeConstant;
      let node = null;
      if (typeof MediaStream !== 'undefined' && source instanceof MediaStream) {
        node = ctx.createMediaStreamSource(source);
      } else if (typeof HTMLMediaElement !== 'undefined' && source instanceof HTMLMediaElement) {
        node = ctx.createMediaElementSource(source);
        node.connect(ctx.destination);
      } else if (source && typeof source.connect === 'function') {
        node = source;
      } else {
        throw new TypeError('connectAudio expects a MediaStream, HTMLMediaElement, or AudioNode');
      }
      node.connect(analyser);
      liveCtx = ctx;
      liveAnalyser = analyser;
      liveSourceNode = node;
      liveBuf = new Float32Array(analyser.fftSize);
      liveMode = true;
      playing = false;
      return analyser;
    },

    disconnectAudio,
    stepAudioSamples,

    setViseme(name, weight = 1) {
      if (name == null) {
        holdViseme = null;
        holdWeight = 0;
        return;
      }
      holdViseme = normalizeViseme(name);
      holdWeight = clamp(Number(weight), 0, 1.2);
      playing = false;
    },

    setExpression(expr = {}) {
      baseExpr = { ...expr };
    },

    setIntensity(value) {
      curIntensity = clamp(Number(value), 0, 2);
    },

    seek(time) {
      playTime = clamp(Number(time), 0, track?.duration ?? 0);
      if (track) {
        const saved = playing;
        playing = true;
        paused = true;
        update(0);
        playing = saved;
        paused = false;
      }
    },

    pause() { paused = true; },
    resume() { paused = false; },
    stop() {
      playing = false;
      paused = false;
      playTime = 0;
      holdViseme = null;
      disconnectAudio();
      update(0);
    },

    update,
    dispose() {
      disconnectAudio();
    },
  };
}
