import { clamp, rng } from './geometry.js';

// Independent N(0,1) coordinates. Keep the order stable for persisted vectors.
export const BODY_AXES = [
  'region',
  'sex',
  'age',
  'stature',
  'mass',
  'strength',
  'frame',
  'leg',
  'reach',
  'hand',
  'pigment',
];
export function sampleDNA(seed, dimensions = BODY_AXES.length) {
  const r = rng(seed ^ 0x4ab35);
  return Array.from({ length: dimensions }, () => r.normal());
}

// Normal CDF via the Abramowitz and Stegun erf approximation.
function percentile(z) {
  const t = 1 / (1 + 0.2316419 * Math.abs(z));
  const tail =
    Math.exp((-z * z) / 2) *
    0.39894228 *
    t *
    (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
  return z < 0 ? tail : 1 - tail;
}

// Approximate art priors. Region weights and the BMI-to-morph transfer are tunable,
// not measurements of the volume of the final clothed mesh.
export function decodeBody(dna, kind, sexOverride) {
  if (dna.length < BODY_AXES.length || !dna.every(Number.isFinite)) throw new TypeError('Expected finite body DNA');
  const [region, sexGene, ageGene, stature, mass, strength, frame, leg, reach, hand, pigment] = Array.from(
    dna.slice(0, BODY_AXES.length),
    (x) => clamp(x, -6, 6),
  );
  const sex = sexOverride || (kind === 'woman' ? 'female' : kind === 'man' ? 'male' : sexGene < 0 ? 'female' : 'male');
  const female = sex === 'female';
  let u = percentile(ageGene);
  const automatic = kind == null;
  kind ??= u < 0.14 ? 'child' : u > 0.76 ? 'senior' : female ? 'woman' : 'man';
  const child = kind === 'child',
    senior = kind === 'senior';
  if (automatic) u = child ? u / 0.14 : senior ? (u - 0.76) / 0.24 : (u - 0.14) / 0.62;
  const age = child
    ? 4 + Math.floor(10 * u)
    : senior
      ? 61 + Math.floor(32 * (1 - Math.sqrt(1 - u)))
      : 18 + Math.floor(43 * u);
  const japan = percentile(region) < 0.12;
  const mean = japan ? (female ? 1.58 : 1.71) : female ? 1.635 : 1.765;
  const sigma = japan ? (female ? 0.054 : 0.06) : female ? 0.064 : 0.071;
  const height = child
    ? clamp(1.02 + 0.062 * (age - 4) + 0.045 * stature, 0.95, 1.65)
    : clamp(
        mean + sigma * stature - Math.max(0, age - 52) * 0.00165,
        senior ? 1.4 : female ? 1.45 : 1.55,
        senior ? 1.95 : female ? 1.9 : 2.05,
      );
  const muscle = Math.tanh(0.37 * strength + 0.1 * frame - (senior ? 0.32 : child ? 0.18 : female ? 0.06 : -0.1));
  const bmi = child
    ? null
    : clamp(
        14 +
          (japan ? 8.6 : 12.6) * Math.exp(0.37 * mass + 0.05 * frame) +
          0.06 * (Math.min(age, 60) - 38) +
          1.4 * muscle,
        16,
        49,
      );
  const fat = child
    ? -0.1 + 0.25 * Math.tanh(mass)
    : (senior ? 0.4 : 0.35) * Math.tanh((bmi - 25 - 1.4 * muscle) / 6) - (senior ? 0 : 0.05);
  return {
    kind,
    sex,
    age,
    height,
    muscle,
    fat,
    bmi,
    frame: Math.tanh(0.5 * frame),
    leg: Math.tanh(0.45 * leg + 0.14 * stature),
    reach: Math.tanh(0.5 * reach + 0.12 * leg),
    hand: Math.tanh(0.48 * hand + 0.19 * frame),
    tone: clamp(Math.round(2.4 + 1.65 * pigment + 0.21 * pigment * pigment), 0, 9),
  };
}

export function bodyFat(seed, kind) {
  return decodeBody(sampleDNA(seed), kind).fat;
}
