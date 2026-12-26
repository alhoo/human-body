// Clothes to move in: cut close and without sleeves, of cloth that stretches, or short and light.
import { trouserSize } from './legs.js';

/** What the tops without sleeves share. `straps`: how wide they are at the shoulder, `scoop`: how deep the neckline is cut in front. */
function sleeveless(fig, tape, { half, hemY, hem, straps, scoop, back, wide, armhole }) {
  const s = fig.s, neck = fig.coords.neckR + wide * s, [y0] = fig.ridge(neck), across = tape.biacromial_breadth / 2, shoulder = Math.min(neck + straps * s, across - 0.004 * s);
  return { half, hem, length: y0 - hemY, neck, front: scoop * s, back: back * s, shoulder, slope: 0.05 * s * ((shoulder - neck) / Math.max(0.05, across - neck)), armhole: armhole * s, hollow: 0.03 * s, arm: [tape.arm_girth, tape.wrist_girth] };
}
/** A running top that ends below the bust. Smaller than the body: it is the stretch that makes it fit. */
export function runningTop(fig, tape) {
  const hemY = fig.yT(0.5); return sleeveless(fig, tape, { half: (tape.chest_girth / 2) * 0.95, hemY, hem: (fig.girth(hemY) / 2) * 0.95, straps: 0.05, scoop: 0.115, back: 0.055, wide: 0.03, armhole: 0.185 });
}
/** A light running singlet to the waist. It hangs from the shoulders and the bust, clear of the body below. */
export function runningSinglet(fig, tape) {
  const s = fig.s, half = tape.chest_girth / 2 + 0.05 * s; return sleeveless(fig, tape, { half, hemY: fig.yT(0.415), hem: half + 0.012 * s, straps: 0.052, scoop: 0.105, back: 0.045, wide: 0.026, armhole: 0.205 });
}
/** A ribbed tank top to the hips. */
export function tankTop(fig, tape) {
  let hip = 0; for (let y = fig.crotch + 0.04; y < fig.yT(0.34); y += 0.02) hip = Math.max(hip, fig.girth(y));
  return sleeveless(fig, tape, { half: tape.chest_girth / 2 + 0.008 * fig.s, hemY: fig.crotch + 0.035 * fig.s, hem: hip / 2 + 0.004 * fig.s, straps: 0.046, scoop: 0.125, back: 0.06, wide: 0.028, armhole: 0.2 });
}
/** Running shorts of light woven cloth, gathered at the waist. */
export function runningShorts(fig, tape, opts = null) {
  const s = fig.s, d = trouserSize(fig, tape, { ease: 0.075, at: opts?.at ?? 0.33, band: 0.034, gather: 0.08 }); return { ...d, pinch: d.pinch * 0.88, inseam: 0.075 * s, hem: tape.thigh_girth + 0.085 * s, knee: null };
}
/** Tights to the ankles, or halfway down the thighs if `short`: smaller than the legs all the way down, with a high waistband. */
export function runningTights(fig, tape, opts = null) {
  const s = fig.s, d = trouserSize(fig, tape, { ease: 0, at: 0.4, band: 0.055, short: 0.088 }), calf = tape.calf_girth ?? tape.thigh_girth * 0.66, ankle = tape.ankle_girth ?? 0.22 * s;
  if (opts?.short) return { ...d, waist: d.waist * 0.95, hip: d.hip * 0.93, fork: d.hip * 0.04, inseam: 0.12 * s, hem: tape.thigh_girth * 0.93, knee: null, pinch: 0.985 };
  return { ...d, waist: d.waist * 0.95, hip: d.hip * 0.93, fork: d.hip * 0.04, hem: ankle * 0.98, knee: [calf * 0.97, 0.4 * s], pinch: 0.985 };
}
