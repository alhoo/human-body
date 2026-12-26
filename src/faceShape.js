// One person's own face: width, jaw, chin, nose, cheekbones, lips, brow ridge, ears, eyes and mouth, bent out of the average head.
//
// `params.face` holds a value in (-1, 1) for each feature, tanh(0.2 z) of a standard normal z. A feature that is missing is average.
// One step of z is about one standard deviation between adults, as face measurements have it (a few millimetres).
import { BODY_AXES } from './vendor/population.js';
import { FACE_FEATURES } from './vendor/faceFeatures.js';
import { clamp, rng, smoothstep } from './vendor/geometry.js';

const gauss = (x, s) => Math.exp(-0.5 * (x / s) ** 2), mix = (a, b, t) => a + (b - a) * t;
const squash = (z) => Math.tanh(0.2 * z), LIMIT = 2.4;
/** Features without a gene of their own; they follow from the others by chance, the same for the same DNA. */
export const FACE_EXTRAS = ['eyeSpacing', 'eyeSize', 'eyeTilt', 'mouthWidth', 'noseTip', 'cheekFullness', 'midface'];

/** A face told in steps of one standard deviation, for `params.face`: `{ jaw: 1.5, noseLength: -1 }`. What is not named is average. */
export const faceOf = (steps) => Object.fromEntries(Object.entries(steps).map(([k, z]) => [k, squash(z)]));

/** The face in a DNA vector. */
export function faceFromDNA(dna) {
  const genes = FACE_FEATURES.map((_, i) => clamp(dna[BODY_AXES.length + i] ?? 0, -6, 6));
  const r = rng(genes.reduce((h, x) => Math.imul(h ^ Math.round(x * 65536), 16777619) >>> 0, 2166136261) || 1);
  return Object.fromEntries([...FACE_FEATURES.map(([k], i) => [k, squash(genes[i])]), ...FACE_EXTRAS.map((k) => [k, squash(r.normal())])]);
}

/** Bend `positions` (rest space, already sculpted) into the face `params.face`. Eyeballs move and grow together with their lids. */
export function shapeFace(positions, rig, paint, params = {}) {
  const f = params.face; if (!f) return positions;
  const g = {}; let any = false;
  for (const k of [...FACE_FEATURES.map(([n]) => n), ...FACE_EXTRAS]) { g[k] = clamp(Math.atanh(clamp(f[k] ?? 0, -0.999, 0.999)) / 0.2, -LIMIT, LIMIT); any ||= g[k] !== 0; }
  if (!any) return positions;
  // noses and ears go on growing, lips thin and cheeks sink with age
  const old = smoothstep(50, 85, params.age ?? 34); g.noseLength += 0.8 * old; g.ears += 1.2 * old; g.lips -= 0.8 * old; g.cheekFullness -= 0.7 * old;

  const at = (v) => [positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2]], M = rig.landmarks, n = positions.length / 3;
  const top = at(M.top), nose = at(M.nose), mouth = at(M.mouth), chin = at(M.chin), ears = [at(M.earL), at(M.earR)], s = (top[1] - chin[1]) / 0.223, mm = 0.001 * s;
  const eyes = [1, -1].map((side) => { // the ball's centre lies behind the middle of its front
    let x0 = 9, x1 = -9, y0 = 9, y1 = -9, front = -9;
    for (let v = 0; v < n; v++) if (paint[v * 3 + 2] > 0 && Math.sign(positions[v * 3]) === side) { const [x, y, z] = at(v); x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); front = Math.max(front, z); }
    return { side, c: [(x0 + x1) / 2, (y0 + y1) / 2, front - 0.25 * (x1 - x0 + y1 - y0)] };
  });
  const xMid = (eyes[0].c[0] + eyes[1].c[0]) / 2, eyeY = (eyes[0].c[1] + eyes[1].c[1]) / 2, eyeZ = (eyes[0].c[2] + eyes[1].c[2]) / 2, earZ = (ears[0][2] + ears[1][2]) / 2, chinY = chin[1], mouthY = mouth[1], noseY = nose[1];
  if (!(mouthY > chinY && noseY > mouthY && eyeY > noseY)) return positions;

  /** How far a point of the skin goes, in metres. Smooth everywhere, so that the skin neither folds nor steps. */
  const bend = (x, y, z, out) => {
    const dx = x - xMid, a = Math.abs(dx), side = dx < 0 ? -1 : 1, off = Math.tanh(dx / (3 * mm)); // `off`: the side, without a step in the middle
    const front = smoothstep(earZ, earZ + 45 * mm, z), face = smoothstep(eyeZ - 45 * mm, eyeZ - 10 * mm, z), nz = smoothstep(mouth[2] - 14 * mm, mouth[2] + 4 * mm, z);
    const head = smoothstep(chinY - 45 * mm, chinY + 5 * mm, y);
    let X = 0, Y = 0, Z = 0;
    X += dx * 0.036 * g.faceWidth * head;
    // jaw: the corners below the ears most, the chin a little
    X += off * 2.7 * mm * g.jaw * smoothstep(14 * mm, 48 * mm, a) * gauss(y - (chinY + 26 * mm), 21 * mm) * smoothstep(earZ - 25 * mm, earZ + 10 * mm, z);
    X += dx * 0.05 * g.jaw * gauss(a, 20 * mm) * gauss(y - (chinY + 4 * mm), 13 * mm) * face;
    // chin: all below the lips goes down, and the throat takes it up
    Y -= 2.6 * mm * g.chin * (1 - smoothstep(chinY + 4 * mm, mouthY - 7 * mm, y)) * smoothstep(chinY - 60 * mm, chinY - 8 * mm, y) * front;
    Z += 2.4 * mm * g.chinProjection * gauss(a, 21 * mm) * gauss(y - (chinY + 6 * mm), 13 * mm) * face;
    // the middle of the face: nose, mouth and chin sit lower or higher under the eyes
    Y -= 1.9 * mm * g.midface * (1 - smoothstep(noseY + 4 * mm, eyeY - 8 * mm, y)) * smoothstep(chinY - 65 * mm, chinY - 5 * mm, y) * front;
    // nose
    const onNose = gauss(a, 15 * mm) * nz, bridge = smoothstep(noseY + 4 * mm, noseY + 18 * mm, y) * (1 - smoothstep(eyeY + 2 * mm, eyeY + 16 * mm, y));
    Y -= 2.3 * mm * g.noseLength * onNose * (1 - smoothstep(noseY + 2 * mm, eyeY - 4 * mm, y)) * smoothstep(mouthY + 5 * mm, noseY - 7 * mm, y);
    X += off * 1.65 * mm * g.noseWidth * smoothstep(3 * mm, 12 * mm, a) * (1 - smoothstep(17 * mm, 30 * mm, a)) * gauss(y - (noseY - 1 * mm), 9 * mm) * nz;
    X += off * 0.55 * mm * g.noseWidth * smoothstep(1 * mm, 6 * mm, a) * (1 - smoothstep(9 * mm, 18 * mm, a)) * bridge * nz;
    Z += 1.9 * mm * g.noseBridge * gauss(a, 6.5 * mm) * bridge * nz;
    Z += 1.7 * mm * g.noseTip * gauss(a, 10 * mm) * gauss(y - noseY, 9 * mm) * nz;
    Y += 0.9 * mm * (g.noseTip - 0.4 * g.noseLength) * gauss(a, 9 * mm) * gauss(y - noseY, 7 * mm) * nz;
    // cheekbones, and the flesh below them
    { const w = g.cheekbones * gauss(a - 45 * mm, 15 * mm) * gauss(y - (eyeY - 23 * mm), 13 * mm) * face; X += off * 1.7 * mm * w; Z += 1.6 * mm * w; }
    { const w = g.cheekFullness * gauss(a - 44 * mm, 15 * mm) * gauss(y - (mouthY + 6 * mm), 18 * mm) * face; X += off * 1.9 * mm * w; Z += 1.2 * mm * w; }
    Z += 1.35 * mm * g.brow * gauss(a - 20 * mm, 19 * mm) * gauss(y - (eyeY + 17 * mm), 8 * mm) * face;
    // mouth: wider about its middle; fuller away from the line where the lips meet, which stays
    { const w = gauss(y - mouthY, 11 * mm) * nz, m = x - mouth[0]; X += m * 0.062 * g.mouthWidth * w * (1 - smoothstep(26 * mm, 44 * mm, Math.abs(m)));
      Y += (y - mouthY) * 0.15 * g.lips * gauss(m, 17 * mm) * gauss(y - mouthY, 8 * mm) * nz; Z += 0.55 * mm * g.lips * gauss(m, 15 * mm) * gauss(y - mouthY, 7 * mm) * nz; }
    // ears grow out of where they are attached
    if (a > 60 * mm) { const e = ears[side > 0 ? 0 : 1], w = 0.055 * g.ears * smoothstep(Math.abs(e[0] - xMid) - 16 * mm, Math.abs(e[0] - xMid) - 5 * mm, a) * (1 - smoothstep(34 * mm, 48 * mm, Math.hypot(y - e[1], z - e[2]))); Y += (y - e[1]) * w; Z += (z - e[2]) * w; }
    // both eyes apart or together, with all that is around them
    X += off * 1.45 * mm * g.eyeSpacing * gauss(a - 31 * mm, 15 * mm) * gauss(y - eyeY, 20 * mm) * face;
    out[0] = X; out[1] = Y; out[2] = Z;
  };
  const o = [0, 0, 0], grow = 1 + 0.028 * g.eyeSize, tilt = 0.034 * g.eyeTilt;
  for (const e of eyes) { bend(...e.c, o); e.go = o.slice(); }
  for (let v = 0; v < n; v++) {
    const [x, y, z] = at(v); if (y < chinY - 70 * mm) continue;
    const ball = paint[v * 3 + 2] > 0; bend(x, y, z, o);
    for (const { side, c, go } of eyes) {
      const ex = x - c[0], ey = y - c[1], ez = z - c[2], r = Math.hypot(ex, ey, ez), hold = ball ? (Math.sign(x) === side ? 1 : 0) : 1 - smoothstep(17 * mm, 31 * mm, r); if (hold <= 0) continue;
      for (let d = 0; d < 3; d++) o[d] = mix(o[d], go[d], hold); // the ball and its lids as one piece,
      const t = side * tilt * hold, k = 1 + (grow - 1) * hold, C = Math.cos(t), N = Math.sin(t); // turned and grown about the ball's centre
      o[0] += k * (C * ex - N * ey) - ex; o[1] += k * (N * ex + C * ey) - ey; o[2] += (k - 1) * ez;
    }
    positions[v * 3] = x + o[0]; positions[v * 3 + 1] = y + o[1]; positions[v * 3 + 2] = z + o[2];
  }
  return positions;
}
