// DNA v2: a vector of independent standard-normal genes -> a measured, plausible adult body.
//
// Layout: 0-10 body genes of version 1, 11-21 face genes, 22-46 new body genes. New genes are only ever appended, so a
// version 1 vector (22 numbers) still decodes, to the same sex, age, height and BMI as before.
// Data and method: model/model.json, built by tools/human-body (see its README).

import { BODY_AXES, decodeBody, sampleDNA as sampleGenes } from './vendor/population.js';
import { clamp, rng } from './vendor/geometry.js';
import { decodeBellyButton } from './bellyButton.js';
import { decodeAxillaHair } from './axillaHair.js';

export const DNA_VERSION = 2;
export const V1_DIMENSIONS = 22;
export const RESIDUALS = Array.from({ length: 12 }, (_, i) => `r${i + 1}`); // unnamed modes, largest first
export const NEW_AXES = ['breast', 'waistHip', 'visceral', 'upperLower', 'torso', 'shoulderHip', 'ribcage', 'foot', 'head',
  'asymmetry', 'definition', 'spine', 'laxity', ...RESIDUALS];
export const DNA_DIMENSIONS = V1_DIMENSIONS + NEW_AXES.length;
// Stored and passed on, but no effect on the mesh yet: definition and laxity need surface detail, spine needs the skeleton.
export const PENDING_AXES = ['definition', 'spine', 'laxity'];
export const GENE = Object.fromEntries([...BODY_AXES.map((k, i) => [k, i]), ...NEW_AXES.map((k, i) => [k, V1_DIMENSIONS + i])]);
const LIMIT = 3.5;

/** The first 22 genes are those of version 1 for the same seed. */
export const sampleDNA = (seed) => sampleGenes(seed, DNA_DIMENSIONS);

/** Version 1 vector -> version 2, with every new gene at its average. */
export function upgradeDNA(dna) {
  if (dna.length !== V1_DIMENSIONS && dna.length !== DNA_DIMENSIONS) throw new RangeError(`Expected ${V1_DIMENSIONS} or ${DNA_DIMENSIONS} genes, got ${dna.length}`);
  return Array.from({ length: DNA_DIMENSIONS }, (_, i) => dna[i] ?? 0);
}

function interpolate(x, xs, ys) {
  if (x <= xs[0]) return ys[0];
  for (let i = 1; i < xs.length; i++) if (x <= xs[i]) return ys[i - 1] + ((ys[i] - ys[i - 1]) * (x - xs[i - 1])) / (xs[i] - xs[i - 1]);
  return ys[ys.length - 1];
}

/** Height (m) and BMI of a US adult: NHANES 2017-18 by sex and age. */
export function heightAndBmi(model, sex, age, stature, mass) {
  const m = model.sexes[sex], a = (Math.min(age, 80) - 45) / 17;
  const at = (c) => c[0] + c[1] * a + c[2] * a * a;
  const g = m.r * stature + Math.sqrt(1 - m.r * m.r) * mass;
  return { height: at(m.height) + m.height[3] * stature, bmi: Math.exp(at(m.bmi) + interpolate(g, model.knots, m.curve)) };
}

function covariates(model, sex, { age, height, bmi }) {
  const s = (height - model.sexes[sex].stature) / 0.07, b = clamp(Math.log(bmi / 27) / 0.2, -3.2, 4.2), a = (Math.min(age, 80) - 45) / 17;
  return [1, s, b, b * b, a, s * s, s * b, b * b * b];
}

/** Genes as they act on this body: heavy people differ more from each other in their soft tissue. */
function grown(model, f, axes) {
  const s = Math.exp(model.softGrowth * f[2]);
  return model.axes.map((k) => (axes[k] ?? 0) * (model.softAxes.includes(k) ? s : 1));
}

/** Coefficients of the shapes in model/<sex>.bin. `axes`: { name: gene }, `skew`: left-right coefficients. */
export function shapeCoefficients(model, sex, body, axes = {}, skew = []) {
  const f = covariates(model, sex, body);
  return Float32Array.from([...f.slice(1), ...grown(model, f, axes),
    ...Array.from({ length: model.skew }, (_, i) => skew[i] ?? 0)]);
}

/** What a tape would read on that body (m), without building it. `bulk` is the cube root of weight / 1000. */
export function tapeMeasure(model, sex, body, axes = {}) {
  const f = covariates(model, sex, body), g = grown(model, f, axes);
  const x = [...f, ...g, ...g.map((v) => v * f[2])];
  return Object.fromEntries(model.tape.map((k, i) => [k, model.sexes[sex].tape[i].reduce((t, w, j) => t + w * x[j], 0)]));
}

/** Body fat share from height and waist: relative fat mass, Woolcott & Bergman 2018. */
export const bodyFat = (sex, height, waist) => clamp(((sex === 'female' ? 76 : 64) - (20 * height) / waist) / 100, 0.04, 0.65);

const ADULTS = ['man', 'woman', 'senior'];
/**
 * DNA -> person. `shape` is null for children, robots and anyone under 18: this model is built from adults only, so they keep their own bodies.
 * `age`, `height` (m) and `bmi` override what the genes say, for editors. `muscleTone` (0 to 1.5, men only) lets the muscles show through
 * the skin, see muscleTone.js; `bodyFat` (share) replaces the estimate from height and waist, which reads strong, lean people as fatter.
 */
export function decodePerson(model, dna, { kind, sex: sexOverride, age, height, bmi, fatPads = null, navel = null, axillaHair = null, muscleTone = 0, bodyFat: statedFat = null } = {}) {
  const version = dna.length === V1_DIMENSIONS ? 1 : 2;
  dna = upgradeDNA(dna).map((x) => clamp(x, -6, 6));
  const old = decodeBody(dna, kind, sexOverride);
  if (![...ADULTS, 'child', 'robot'].includes(old.kind)) throw new RangeError(`Unknown kind of person: ${old.kind}`);
  const gene = (k) => clamp(dna[GENE[k]], -LIMIT, LIMIT);
  const japan = isJapan(dna[GENE.region]);
  age ??= old.age;
  const { sex, tone } = old, adult = ADULTS.includes(old.kind) && age >= 18;
  // Version 1 and Japan keep the earlier height and BMI tables; NHANES describes US residents.
  const table = version === 1 || japan || !adult ? old : heightAndBmi(model, sex, age, gene('stature'), gene('mass'));
  height ??= table.height;
  bmi ??= table.bmi;
  const person = { version, kind: old.kind, sex, age, height, bmi, tone, region: japan ? 'japan' : 'us',
    pending: Object.fromEntries(PENDING_AXES.map((k) => [k, gene(k)])), shape: null, navel: null, axillaHair: null };
  if (!adult) return person;
  const axes = Object.fromEntries(model.axes.map((k) => [k, gene(k)]));
  if (japan) axes.leg = clamp(axes.leg + model.sexes[sex].asianLeg, -LIMIT, LIMIT);
  // Left and right differ in everyone, by a random pattern; the gene sets how much (0 to twice the average).
  const seed = dna.reduce((h, x) => Math.imul(h ^ Math.round(x * 65536), 16777619) >>> 0, 2166136261), r = rng(seed);
  const amount = 2 * normalCdf(gene('asymmetry'));
  const skew = Array.from({ length: model.skew }, () => amount * clamp(r.normal(), -2.5, 2.5));
  const tape = tapeMeasure(model, sex, person, axes);
  const extraCc = fatPads ? ((sex === 'female' ? 2 * (fatPads.breastCc ?? 0) : 0) + 2 * (fatPads.gluteCc ?? 0) + 2 * (fatPads.thighCc ?? 0) + (fatPads.bellyCc ?? 0)) : 0;
  const weight = bmi * height * height + (extraCc / 1000) * 0.95, fat = statedFat ?? bodyFat(sex, height, tape.waist_girth_iliac);
  Object.assign(person, { weight, fat, fatPads, muscleTone: sex === 'male' ? clamp(muscleTone, 0, 1.5) : 0, leanIndex: (weight * (1 - fat)) / height ** 2, axes, tape, shape: shapeCoefficients(model, sex, person, axes, skew) });
  person.navel = decodeBellyButton(person, dna, navel);
  person.axillaHair = decodeAxillaHair(person, dna, axillaHair);
  return person;
}

export function normalCdf(z) { // Abramowitz and Stegun, as in version 1
  const t = 1 / (1 + 0.2316419 * Math.abs(z));
  const tail = Math.exp((-z * z) / 2) * 0.39894228 * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
  return z < 0 ? tail : 1 - tail;
}
const isJapan = (gene) => normalCdf(gene) < 0.12; // the share used by version 1
