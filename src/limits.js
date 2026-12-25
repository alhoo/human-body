// Range of motion of a generated person, in degrees.
//
// The base table is character-generator/jointLimits.js, which already guards all existing motion; it is set for trained, flexible
// adults. Here it is narrowed by age and bulk, and extended with what it lacks: fingers, eyes and the hamstrings (how far a hip can
// flex depends on the knee). Shoulder and collarbone are coupled in the binder (runtime.js).
//
// Age: hip and knee, Soucie et al. 2011 (674 people: hip flexion 130 -> 127 between men of 20-44 and 45-69; knee flexion 138 at 20-44);
// back, Troke et al. 2005 (flexion -45 %, side bending -48 %, extension -79 %, rotation unchanged over adult life, mostly after 40);
// neck, 2-4 degrees per decade. The loss at the knee, shoulder, wrist and ankle is an estimate. Bulk: that heavy people lose range in the back, shoulder and knee is published (Park et al. 2010);
// how much is an estimate here, until soft tissue itself stops the joint.

import { JOINT_LIMITS } from './vendor/jointLimits.js';
import { clamp, smoothstep } from './vendor/geometry.js';

/** Per finger joint, from the knuckle out. `relaxed` and `fist` are poses, the rest are limits. The thumb starts at its saddle joint. */
export const FINGER_LIMITS = Object.freeze({
  finger: Object.freeze({ flex: [90, 105, 80], ext: [30, 0, 8], spread: 20, relaxed: [20, 28, 14], fist: [80, 98, 62] }),
  thumb: Object.freeze({ flex: [45, 55, 80], ext: [15, 10, 15], spread: 25, relaxed: [6, 12, 12], fist: [26, 38, 48] }),
});
export const EYE_LIMITS = Object.freeze({ side: 45, up: 30, down: 45 });

/**
 * Movable axes of the skeleton: 96, or 54 without fingers. Motion made for the old characters drives fewer: it bends the back as one
 * curve over three joints, and turns a wrist one way.
 */
export const DEGREES_OF_FREEDOM = Object.freeze({
  pelvis: 6, hips: 6, knees: 2, 'ankles, heels and toes': 6, 'back, neck and head': 12, 'shoulder girdle': 8, shoulders: 6,
  'elbows and forearms': 4, wrists: 4, fingers: 42,
});

/** A table like JOINT_LIMITS for one person, for `bindCharacterToDanceRig(..., { jointLimits })`. */
export function personLimits({ age = 30, bmi = 24 } = {}) {
  const old = 0.35 * smoothstep(38, 52, age) + 0.65 * smoothstep(52, 82, age); // of what a lifetime takes from the back
  const decades = Math.max(0, age - 32) / 10, heavy = clamp((bmi - 27) / 15, 0, 1.4);
  const L = JOINT_LIMITS, less = (x, share) => x * (1 - share);
  const neck = { flex: 1 - (decades * 2) / 70, ext: 1 - (decades * 3.3) / 85, lat: 1 - (decades * 3) / 55, twist: 1 - (decades * 3) / 90 };
  const scaled = (t, k) => Object.fromEntries(Object.entries(t).map(([n, v]) => [n, v * k[n]]));
  return {
    spine: { flex: less(L.spine.flex, 0.45 * old + 0.12 * heavy), ext: less(L.spine.ext, 0.6 * old + 0.15 * heavy), lat: less(L.spine.lat, 0.48 * old + 0.15 * heavy), twist: less(L.spine.twist, 0.1 * heavy) },
    neck: scaled(L.neck, neck),
    head: scaled(L.head, neck),
    shoulder: { extension: less(L.shoulder.extension, 0.12 * old + 0.2 * heavy), twist: less(L.shoulder.twist, 0.08 * old) },
    elbow: { ...L.elbow, flex: L.elbow.flex - 8 * heavy },
    wrist: scaled(L.wrist, { flex: 1 - 0.12 * old, ext: 1 - 0.12 * old }),
    hip: { flex: L.hip.flex - 1.3 * decades - 10 * heavy, ext: L.hip.ext - 1.2 * decades, abd: L.hip.abd - 2 * decades, add: less(L.hip.add, 0.25 * heavy + 0.1 * old), extRot: L.hip.extRot - 2 * decades, intRot: L.hip.intRot - 1.5 * decades },
    knee: { flex: L.knee.flex - 1.8 * decades - 14 * heavy },
    ankle: { dorsi: L.ankle.dorsi - 0.8 * decades, plantar: L.ankle.plantar - 2 * decades, torsion: L.ankle.torsion },
    body: { ...L.body },
  };
}

/**
 * The hamstrings run past both joints: with a straight knee the hip stops near 95 degrees in a flexible adult (60-100 is usual in a
 * straight leg raise), and it gains the rest as the knee bends. Degrees in, degrees out.
 */
export function hipFlexionLimit(kneeFlexion, limits = JOINT_LIMITS, straight = 95) {
  const full = limits.hip.flex;
  return Math.min(full, straight + (full - straight) * smoothstep(0, 80, kneeFlexion) + 0.15 * clamp(kneeFlexion, 0, 80));
}
/** Smallest knee flexion that lets the hip flex that far. */
export function kneeForHip(hipFlexion, limits = JOINT_LIMITS, straight = 95) {
  if (hipFlexion <= straight) return 0;
  let lo = 0, hi = 90;
  for (let i = 0; i < 24; i++) { const m = (lo + hi) / 2; if (hipFlexionLimit(m, limits, straight) < hipFlexion) lo = m; else hi = m; }
  return hi;
}
