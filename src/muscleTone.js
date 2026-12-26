// Muscle that shows through lean skin. The genes set how big a body is and how it is proportioned, but their shapes were learnt from
// clothed and average people, so even a strong, lean man comes out smooth. `muscleTone` adds the relief of the muscles under the skin,
// baked from the fitted male atlas by tools/export_muscle.mjs. Opt-in, and for men only: there is no relief for women yet.

import { GENE, sampleDNA } from './dna.js';
import { computeNormals } from './vendor/geometry.js';

export const MUSCLE_STEP = 0.00005; // metres per step of model/muscle-male.bin

/**
 * Ready-made builds: genes (standard deviations from the average adult) and the options of `decodePerson` that go with them.
 * `bodyFat` is a stated share, because the tape formula behind `person.fat` was fitted to the public and reads lean, strong men as fatter.
 */
export const BUILDS = {
  athletic: { label: 'Lean, semi-muscular', sex: 'male', height: 1.82, bmi: 24, muscleTone: 1, bodyFat: 0.12,
    genes: { strength: 2.3, shoulderHip: 1.3, upperLower: 0.8, visceral: -1.2, waistHip: -0.8, breast: -0.6 } },
};

/** Options with a `build` -> the same options with that build filled in. Anything given explicitly wins; other genes stay the person's own. */
export function withBuild({ build, ...who }) {
  if (!build) return who;
  const spec = Object.hasOwn(BUILDS, build) ? BUILDS[build] : null;
  if (!spec) throw new RangeError(`Unknown build: ${build}. Known: ${Object.keys(BUILDS).join(', ')}`);
  if ((who.sex ?? (who.kind === 'woman' ? 'female' : 'male')) !== spec.sex) throw new RangeError(`The build ${build} is made for ${spec.sex} bodies only`);
  const { label, genes, sex, ...body } = spec, dna = [...(who.dna ?? sampleDNA(who.seed ?? 1))];
  for (const [k, v] of Object.entries(genes)) dna[GENE[k]] = v;
  const given = Object.fromEntries(Object.entries(who).filter(([, v]) => v !== undefined));
  return { kind: 'man', ...body, ...given, dna };
}

/** Moves the skin of a man over his muscles, in place. `relief`: model/muscle-male.bin. Works standing and at rest. */
export function sculptMuscleTone(positions, faces, relief, person = {}) {
  const tone = Math.min(1.5, Math.max(0, person.muscleTone ?? 0));
  if (!tone || !relief || person.sex !== 'male' || relief.length * 3 !== positions.length) return positions;
  const N = computeNormals(positions, faces), k = tone * MUSCLE_STEP * ((person.height ?? 1.8) / 1.82);
  for (let v = 0; v < relief.length; v++) {
    const d = relief[v] * k; if (!d) continue;
    positions[v * 3] += N[v * 3] * d; positions[v * 3 + 1] += N[v * 3 + 1] * d; positions[v * 3 + 2] += N[v * 3 + 2] * d;
  }
  return positions;
}

/** Shade (0 to 1) in the furrows between muscles, per vertex. The mesh is too coarse there for light alone to show them. */
export function muscleToneOcclusion(relief, person = {}, out = new Float32Array(relief?.length ?? 0)) {
  out.fill(0);
  const tone = person.sex === 'male' ? Math.min(1.5, Math.max(0, person.muscleTone ?? 0)) : 0;
  if (tone && relief) for (let v = 0; v < relief.length; v++) if (relief[v] < 0) out[v] = Math.min(1, (-relief[v] * MUSCLE_STEP * tone) / 0.004);
  return out;
}
