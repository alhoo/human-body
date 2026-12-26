// Biomechanical maximum surviving forces (in Newtons) for skin, tendons, muscles, and bones.
//
// Each person's thresholds are scaled from their 47-gene DNA body (height, weight, lean mass,
// sex, age, muscle tone, and strength gene) with optional game multipliers (`scale`, `skinScale`,
// `tendonScale`, `muscleScale`, `boneScale`).
//
// Values represent peak force (N) over a ~1.5-2.0 ms filtered loading window before catastrophic
// failure: dermal splitting/tearing for skin, tendon/ligament rupture for tendons, blunt crush or
// eccentric tear for muscles, and cortical fracture for bones.

import { GENE } from './dna.js';
import { clamp, smoothstep } from './vendor/geometry.js';

const mix = (a, b, t) => a + (b - a) * t;

export const TISSUE_CATEGORIES = Object.freeze(['skin', 'tendon', 'muscle', 'bone']);

export const SKIN_STRENGTH_DEFAULTS = Object.freeze({
  bareBonySplitPa: 6.0e5, // matches THRESHOLDS.split[0] over cortical bone ridges
  bareSoftSplitPa: 1.9e6, // over deep soft muscle/fat cushion
  clothMultiplier: 2.45,
  shoeMultiplier: 4.5,
  shearWeightBare: 2.1,
  shearWeightCloth: 0.35,
  shearWeightShoe: 0.15,
});

/** 21 anatomical bone units mapped to ragdoll segments and exact `anatomy-*.json` tissue names. */
export const BONE_SPECS = Object.freeze([
  { id: 'skull', label: 'Skull', segments: ['Head'], maxForceN: 6800, axialWeight: 0.35, side: null, anatomyTissues: ['skull'] },
  { id: 'jaw_face', label: 'Jaw & face', segments: ['Head'], maxForceN: 1900, axialWeight: 0.15, side: null, anatomyTissues: ['mandible', 'teeth', 'hyoid'] },
  { id: 'cervical_spine', label: 'Cervical spine', segments: ['Neck'], maxForceN: 3100, axialWeight: 0.75, side: null, anatomyTissues: ['C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7'] },
  { id: 'thoracic_spine', label: 'Thoracic spine', segments: ['Spine2'], maxForceN: 4600, axialWeight: 0.75, side: null, anatomyTissues: ['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T8', 'T9', 'T10', 'T11', 'T12'] },
  { id: 'lumbar_spine', label: 'Lumbar spine', segments: ['Spine', 'Spine1'], maxForceN: 5000, axialWeight: 0.82, side: null, anatomyTissues: ['L1', 'L2', 'L3', 'L4', 'L5'] },
  {
    id: 'rib_cage',
    label: 'Rib cage & sternum',
    segments: ['Spine2', 'Spine1'],
    maxForceN: 2400,
    axialWeight: 0.25,
    side: null,
    anatomyTissues: [
      'sternum', 'first rib', 'second rib', 'third rib', 'fourth rib', 'fifth rib', 'sixth rib',
      'seventh rib', 'eighth rib', 'ninth rib', 'tenth rib', 'eleventh rib', 'twelfth rib', 'rib cartilage',
    ],
  },
  { id: 'left_clavicle', label: 'Left clavicle', segments: ['Spine2'], joints: ['L_UpperArm'], maxForceN: 2100, axialWeight: 0.42, side: 'left', anatomyTissues: ['clavicle', 'scapula'] },
  { id: 'right_clavicle', label: 'Right clavicle', segments: ['Spine2'], joints: ['R_UpperArm'], maxForceN: 2100, axialWeight: 0.42, side: 'right', anatomyTissues: ['clavicle', 'scapula'] },
  { id: 'pelvis', label: 'Pelvis', segments: ['Pelvis'], maxForceN: 5800, axialWeight: 0.55, side: null, anatomyTissues: ['hip bone', 'sacrum'] },
  { id: 'left_humerus', label: 'Left humerus', segments: ['L_UpperArm'], maxForceN: 3400, axialWeight: 0.45, side: 'left', anatomyTissues: ['humerus'] },
  { id: 'right_humerus', label: 'Right humerus', segments: ['R_UpperArm'], maxForceN: 3400, axialWeight: 0.45, side: 'right', anatomyTissues: ['humerus'] },
  { id: 'left_radius_ulna', label: 'Left radius & ulna', segments: ['L_Forearm'], maxForceN: 2800, axialWeight: 0.50, side: 'left', anatomyTissues: ['radius', 'ulna'] },
  { id: 'right_radius_ulna', label: 'Right radius & ulna', segments: ['R_Forearm'], maxForceN: 2800, axialWeight: 0.50, side: 'right', anatomyTissues: ['radius', 'ulna'] },
  {
    id: 'left_hand_bones',
    label: 'Left hand bones',
    segments: ['L_Hand'],
    maxForceN: 1450,
    axialWeight: 0.50,
    side: 'left',
    anatomyTissues: [
      'carpals', 'first metacarpal bone', 'second metacarpal bone', 'third metacarpal bone',
      'fourth metacarpal bone', 'fifth metacarpal bone', 'proximal phalanx of thumb',
      'distal phalanx of thumb', 'proximal phalanx of index finger', 'middle phalanx of index finger',
      'distal phalanx of index finger', 'proximal phalanx of middle finger',
      'middle phalanx of middle finger', 'distal phalanx of middle finger',
      'proximal phalanx of ring finger', 'middle phalanx of ring finger',
      'distal phalanx of ring finger', 'proximal phalanx of little finger',
      'middle phalanx of little finger', 'distal phalanx of little finger',
    ],
  },
  {
    id: 'right_hand_bones',
    label: 'Right hand bones',
    segments: ['R_Hand'],
    maxForceN: 1450,
    axialWeight: 0.50,
    side: 'right',
    anatomyTissues: [
      'carpals', 'first metacarpal bone', 'second metacarpal bone', 'third metacarpal bone',
      'fourth metacarpal bone', 'fifth metacarpal bone', 'proximal phalanx of thumb',
      'distal phalanx of thumb', 'proximal phalanx of index finger', 'middle phalanx of index finger',
      'distal phalanx of index finger', 'proximal phalanx of middle finger',
      'middle phalanx of middle finger', 'distal phalanx of middle finger',
      'proximal phalanx of ring finger', 'middle phalanx of ring finger',
      'distal phalanx of ring finger', 'proximal phalanx of little finger',
      'middle phalanx of little finger', 'distal phalanx of little finger',
    ],
  },
  { id: 'left_femur', label: 'Left femur', segments: ['L_Thigh'], maxForceN: 5800, axialWeight: 0.48, side: 'left', anatomyTissues: ['femur'] },
  { id: 'right_femur', label: 'Right femur', segments: ['R_Thigh'], maxForceN: 5800, axialWeight: 0.48, side: 'right', anatomyTissues: ['femur'] },
  { id: 'left_patella', label: 'Left patella', segments: ['L_Calf'], maxForceN: 4000, axialWeight: 0.15, side: 'left', anatomyTissues: ['patella'] },
  { id: 'right_patella', label: 'Right patella', segments: ['R_Calf'], maxForceN: 4000, axialWeight: 0.15, side: 'right', anatomyTissues: ['patella'] },
  { id: 'left_tibia_fibula', label: 'Left tibia & fibula', segments: ['L_Calf'], maxForceN: 3600, axialWeight: 0.60, side: 'left', anatomyTissues: ['tibia', 'fibula'] },
  { id: 'right_tibia_fibula', label: 'Right tibia & fibula', segments: ['R_Calf'], maxForceN: 3600, axialWeight: 0.60, side: 'right', anatomyTissues: ['tibia', 'fibula'] },
  {
    id: 'left_foot_bones',
    label: 'Left foot bones',
    segments: ['L_Foot'],
    maxForceN: 3000,
    axialWeight: 0.75,
    side: 'left',
    anatomyTissues: [
      'calcaneus', 'talus', 'tarsals', 'first metatarsal bone', 'second metatarsal bone',
      'third metatarsal bone', 'fourth metatarsal bone', 'fifth metatarsal bone', 'sesamoids',
      'proximal phalanx of big toe', 'distal phalanx of big toe',
      'proximal phalanx of second toe', 'middle phalanx of second toe', 'distal phalanx of second toe',
      'proximal phalanx of third toe', 'middle phalanx of third toe', 'distal phalanx of third toe',
      'proximal phalanx of fourth toe', 'middle phalanx of fourth toe', 'distal phalanx of fourth toe',
      'proximal phalanx of little toe', 'middle phalanx of little toe', 'distal phalanx of little toe',
    ],
  },
  {
    id: 'right_foot_bones',
    label: 'Right foot bones',
    segments: ['R_Foot'],
    maxForceN: 3000,
    axialWeight: 0.75,
    side: 'right',
    anatomyTissues: [
      'calcaneus', 'talus', 'tarsals', 'first metatarsal bone', 'second metatarsal bone',
      'third metatarsal bone', 'fourth metatarsal bone', 'fifth metatarsal bone', 'sesamoids',
      'proximal phalanx of big toe', 'distal phalanx of big toe',
      'proximal phalanx of second toe', 'middle phalanx of second toe', 'distal phalanx of second toe',
      'proximal phalanx of third toe', 'middle phalanx of third toe', 'distal phalanx of third toe',
      'proximal phalanx of fourth toe', 'middle phalanx of fourth toe', 'distal phalanx of fourth toe',
      'proximal phalanx of little toe', 'middle phalanx of little toe', 'distal phalanx of little toe',
    ],
  },
]);

/** 16 major myotendinous / joint-stabilizing tendon units. */
export const TENDON_SPECS = Object.freeze([
  { id: 'cervical_tendons', label: 'Cervical tendons', joints: ['Neck', 'Head'], axes: [0, 1, 2], side: null, momentArmM: 0.038, maxForceN: 1900, widenDeg: 18, anatomyTissues: ['sternocleidomastoid', 'splenius', 'trapezius', 'scalenes', 'neck deep'] },
  { id: 'thoracolumbar_fascia', label: 'Thoracolumbar fascia', joints: ['Spine', 'Spine1', 'Spine2'], axes: [0, 1, 2], side: null, momentArmM: 0.050, maxForceN: 4200, widenDeg: 12, anatomyTissues: ['erector spinae', 'latissimus dorsi', 'multifidus', 'quadratus lumborum'] },
  { id: 'left_shoulder_rotator', label: 'Left rotator cuff tendon', joints: ['L_UpperArm'], axes: [0, 1, 2], side: 'left', momentArmM: 0.034, maxForceN: 2400, widenDeg: 22, anatomyTissues: ['supraspinatus', 'infraspinatus', 'subscapularis', 'teres minor', 'deltoid'] },
  { id: 'right_shoulder_rotator', label: 'Right rotator cuff tendon', joints: ['R_UpperArm'], axes: [0, 1, 2], side: 'right', momentArmM: 0.034, maxForceN: 2400, widenDeg: 22, anatomyTissues: ['supraspinatus', 'infraspinatus', 'subscapularis', 'teres minor', 'deltoid'] },
  { id: 'left_biceps_triceps_tendon', label: 'Left elbow tendons', joints: ['L_Forearm'], axes: [0, 1, 2], side: 'left', momentArmM: 0.030, maxForceN: 2500, widenDeg: 22, anatomyTissues: ['biceps brachii', 'triceps brachii', 'brachialis'] },
  { id: 'right_biceps_triceps_tendon', label: 'Right elbow tendons', joints: ['R_Forearm'], axes: [0, 1, 2], side: 'right', momentArmM: 0.030, maxForceN: 2500, widenDeg: 22, anatomyTissues: ['biceps brachii', 'triceps brachii', 'brachialis'] },
  { id: 'left_wrist_tendons', label: 'Left wrist tendons', joints: ['L_Hand'], axes: [0, 1, 2], side: 'left', momentArmM: 0.020, maxForceN: 1500, widenDeg: 24, anatomyTissues: ['flexor carpi radialis', 'flexor carpi ulnaris', 'extensor carpi radialis', 'wrist extensors', 'flexor digitorum superficialis', 'palmaris longus'] },
  { id: 'right_wrist_tendons', label: 'Right wrist tendons', joints: ['R_Hand'], axes: [0, 1, 2], side: 'right', momentArmM: 0.020, maxForceN: 1500, widenDeg: 24, anatomyTissues: ['flexor carpi radialis', 'flexor carpi ulnaris', 'extensor carpi radialis', 'wrist extensors', 'flexor digitorum superficialis', 'palmaris longus'] },
  { id: 'left_hamstring_tendon', label: 'Left hamstring tendon', joints: ['L_Thigh'], axes: [0, 1, 2], side: 'left', momentArmM: 0.052, maxForceN: 5000, widenDeg: 20, anatomyTissues: ['biceps femoris long', 'semitendinosus', 'semimembranosus', 'iliotibial tract'] },
  { id: 'right_hamstring_tendon', label: 'Right hamstring tendon', joints: ['R_Thigh'], axes: [0, 1, 2], side: 'right', momentArmM: 0.052, maxForceN: 5000, widenDeg: 20, anatomyTissues: ['biceps femoris long', 'semitendinosus', 'semimembranosus', 'iliotibial tract'] },
  { id: 'left_patellar_quad', label: 'Left patellar tendon', joints: ['L_Calf'], axes: [0], axisSide: 'hi', side: 'left', momentArmM: 0.044, maxForceN: 5600, widenDeg: 18, anatomyTissues: ['rectus femoris', 'vastus lateralis', 'vastus medialis', 'vastus intermedius'] },
  { id: 'right_patellar_quad', label: 'Right patellar tendon', joints: ['R_Calf'], axes: [0], axisSide: 'hi', side: 'right', momentArmM: 0.044, maxForceN: 5600, widenDeg: 18, anatomyTissues: ['rectus femoris', 'vastus lateralis', 'vastus medialis', 'vastus intermedius'] },
  { id: 'left_knee_stabilizers', label: 'Left knee ligaments', joints: ['L_Calf'], axes: [0, 1, 2], axis0Side: 'lo', side: 'left', momentArmM: 0.038, maxForceN: 3200, widenDeg: 28, anatomyTissues: ['iliotibial tract', 'sartorius', 'gracilis', 'biceps femoris short'] },
  { id: 'right_knee_stabilizers', label: 'Right knee ligaments', joints: ['R_Calf'], axes: [0, 1, 2], axis0Side: 'lo', side: 'right', momentArmM: 0.038, maxForceN: 3200, widenDeg: 28, anatomyTissues: ['iliotibial tract', 'sartorius', 'gracilis', 'biceps femoris short'] },
  { id: 'left_achilles', label: 'Left Achilles tendon', joints: ['L_Foot'], axes: [0, 1, 2], side: 'left', momentArmM: 0.046, maxForceN: 5000, widenDeg: 24, anatomyTissues: ['calf tendon', 'gastrocnemius lateral', 'gastrocnemius medial', 'soleus'] },
  { id: 'right_achilles', label: 'Right Achilles tendon', joints: ['R_Foot'], axes: [0, 1, 2], side: 'right', momentArmM: 0.046, maxForceN: 5000, widenDeg: 24, anatomyTissues: ['calf tendon', 'gastrocnemius lateral', 'gastrocnemius medial', 'soleus'] },
]);

/** 16 skeletal muscle groups mapped to ragdoll segments and exact `anatomy-*.json` tissue names. */
export const MUSCLE_SPECS = Object.freeze([
  { id: 'neck_muscles', label: 'Neck muscles', segments: ['Neck'], joints: ['Neck', 'Head'], side: null, momentArmM: 0.038, maxForceN: 1450, anatomyTissues: ['sternocleidomastoid', 'neck front', 'neck deep', 'scalenes', 'splenius', 'levator scapulae'] },
  { id: 'pectorals', label: 'Pectorals', segments: ['Spine2'], joints: ['Spine2'], side: null, momentArmM: 0.045, maxForceN: 2600, anatomyTissues: ['pectoralis major', 'pectoralis minor', 'serratus anterior', 'intercostals'] },
  { id: 'upper_back_muscles', label: 'Upper back muscles', segments: ['Spine2'], joints: ['Spine2'], side: null, momentArmM: 0.048, maxForceN: 3200, anatomyTissues: ['trapezius', 'latissimus dorsi', 'rhomboids', 'serratus posterior', 'erector spinae'] },
  { id: 'abdominal_core', label: 'Abdominal & core', segments: ['Spine', 'Spine1'], joints: ['Spine', 'Spine1'], side: null, momentArmM: 0.055, maxForceN: 2700, anatomyTissues: ['rectus abdominis', 'external oblique', 'abdominal wall', 'psoas major', 'quadratus lumborum', 'multifidus'] },
  { id: 'gluteals', label: 'Gluteals & hip', segments: ['Pelvis'], joints: ['Pelvis'], side: null, momentArmM: 0.058, maxForceN: 3800, anatomyTissues: ['gluteus maximus', 'gluteus medius', 'gluteus minimus', 'iliacus', 'hip rotators'] },
  { id: 'left_deltoid_cuff', label: 'Left deltoid & cuff', segments: ['L_UpperArm'], joints: ['L_UpperArm'], side: 'left', momentArmM: 0.035, maxForceN: 2100, anatomyTissues: ['deltoid', 'supraspinatus', 'infraspinatus', 'teres major', 'teres minor', 'subscapularis'] },
  { id: 'right_deltoid_cuff', label: 'Right deltoid & cuff', segments: ['R_UpperArm'], joints: ['R_UpperArm'], side: 'right', momentArmM: 0.035, maxForceN: 2100, anatomyTissues: ['deltoid', 'supraspinatus', 'infraspinatus', 'teres major', 'teres minor', 'subscapularis'] },
  { id: 'left_upper_arm_muscles', label: 'Left biceps & triceps', segments: ['L_UpperArm'], joints: ['L_Forearm'], side: 'left', momentArmM: 0.032, maxForceN: 2200, anatomyTissues: ['biceps brachii', 'triceps brachii', 'brachialis', 'coracobrachialis'] },
  { id: 'right_upper_arm_muscles', label: 'Right biceps & triceps', segments: ['R_UpperArm'], joints: ['R_Forearm'], side: 'right', momentArmM: 0.032, maxForceN: 2200, anatomyTissues: ['biceps brachii', 'triceps brachii', 'brachialis', 'coracobrachialis'] },
  { id: 'left_forearm_muscles', label: 'Left forearm muscles', segments: ['L_Forearm'], joints: ['L_Hand'], side: 'left', momentArmM: 0.025, maxForceN: 1650, anatomyTissues: ['brachioradialis', 'extensor carpi radialis', 'wrist extensors', 'flexor carpi radialis', 'flexor carpi ulnaris', 'flexor digitorum superficialis', 'flexor digitorum profundus', 'pronator teres', 'supinator'] },
  { id: 'right_forearm_muscles', label: 'Right forearm muscles', segments: ['R_Forearm'], joints: ['R_Hand'], side: 'right', momentArmM: 0.025, maxForceN: 1650, anatomyTissues: ['brachioradialis', 'extensor carpi radialis', 'wrist extensors', 'flexor carpi radialis', 'flexor carpi ulnaris', 'flexor digitorum superficialis', 'flexor digitorum profundus', 'pronator teres', 'supinator'] },
  { id: 'left_quadriceps', label: 'Left quadriceps', segments: ['L_Thigh'], joints: ['L_Thigh'], side: 'left', momentArmM: 0.048, maxForceN: 4300, anatomyTissues: ['rectus femoris', 'vastus lateralis', 'vastus medialis', 'vastus intermedius', 'sartorius', 'tensor fasciae latae'] },
  { id: 'right_quadriceps', label: 'Right quadriceps', segments: ['R_Thigh'], joints: ['R_Thigh'], side: 'right', momentArmM: 0.048, maxForceN: 4300, anatomyTissues: ['rectus femoris', 'vastus lateralis', 'vastus medialis', 'vastus intermedius', 'sartorius', 'tensor fasciae latae'] },
  { id: 'left_hamstrings_adductors', label: 'Left hamstrings', segments: ['L_Thigh'], joints: ['L_Thigh'], side: 'left', momentArmM: 0.052, maxForceN: 4000, anatomyTissues: ['biceps femoris long', 'biceps femoris short', 'semitendinosus', 'semimembranosus', 'adductor magnus', 'adductor longus', 'adductor brevis', 'gracilis', 'pectineus'] },
  { id: 'right_hamstrings_adductors', label: 'Right hamstrings', segments: ['R_Thigh'], joints: ['R_Thigh'], side: 'right', momentArmM: 0.052, maxForceN: 4000, anatomyTissues: ['biceps femoris long', 'biceps femoris short', 'semitendinosus', 'semimembranosus', 'adductor magnus', 'adductor longus', 'adductor brevis', 'gracilis', 'pectineus'] },
  { id: 'left_calf_muscles', label: 'Left calf muscles', segments: ['L_Calf'], joints: ['L_Calf'], side: 'left', momentArmM: 0.044, maxForceN: 2900, anatomyTissues: ['gastrocnemius lateral', 'gastrocnemius medial', 'soleus', 'tibialis anterior', 'tibialis posterior', 'fibularis', 'calf deep', 'toe extensors'] },
  { id: 'right_calf_muscles', label: 'Right calf muscles', segments: ['R_Calf'], joints: ['R_Calf'], side: 'right', momentArmM: 0.044, maxForceN: 2900, anatomyTissues: ['gastrocnemius lateral', 'gastrocnemius medial', 'soleus', 'tibialis anterior', 'tibialis posterior', 'fibularis', 'calf deep', 'toe extensors'] },
]);

/**
 * Compute per-person maximum surviving forces (in Newtons) for skin, tendons, muscles, and bones.
 * Accepts either a `character` (from `buildHuman` / `createHuman`) or a decoded `person`.
 */
export function measureTissueStrengths(characterOrPerson, {
  scale = 1,
  skinScale = 1,
  tendonScale = 1,
  muscleScale = 1,
  boneScale = 1,
} = {}) {
  const person = characterOrPerson?.person ?? characterOrPerson ?? {};
  const sex = person.sex === 'female' ? 'female' : 'male';
  const age = Number.isFinite(person.age) ? person.age : 30;
  const height = Number.isFinite(person.height) ? person.height : (sex === 'female' ? 1.64 : 1.76);
  const weight = Number.isFinite(person.weight) ? person.weight : (sex === 'female' ? 64 : 78);
  const fat = Number.isFinite(person.fat) ? person.fat : (sex === 'female' ? 0.28 : 0.18);
  const leanKg = Math.max(25, weight * (1 - clamp(fat, 0.04, 0.62)));
  const muscleTone = clamp(person.muscleTone ?? 0, 0, 2);
  const dna = characterOrPerson?._dna ?? person.dna ?? null;
  const strengthGene = dna && dna[GENE.strength] != null ? clamp(dna[GENE.strength], -2.5, 2.5) : 0;

  const boneFactor =
    (height / 1.75) *
    Math.pow(leanKg / 58, 0.35) *
    (sex === 'female' ? 0.88 : 1.0) *
    (1 - (sex === 'female' ? 0.42 : 0.32) * smoothstep(42, 85, age)) *
    scale *
    boneScale;

  const tendonFactor =
    Math.pow(leanKg / 58, 0.60) *
    (1 + 0.08 * strengthGene) *
    (1 - 0.25 * smoothstep(38, 82, age)) *
    scale *
    tendonScale;

  const muscleFactor =
    Math.pow(leanKg / 58, 0.67) *
    (1 + 0.12 * strengthGene + 0.08 * muscleTone) *
    (1 - 0.30 * smoothstep(40, 82, age)) *
    scale *
    muscleScale;

  const skinFactor =
    Math.pow(height / 1.75, 0.25) *
    (1 - 0.30 * smoothstep(40, 85, age)) *
    scale *
    skinScale;

  const bareBonySplitPa = SKIN_STRENGTH_DEFAULTS.bareBonySplitPa * skinFactor;
  const bareSoftSplitPa = SKIN_STRENGTH_DEFAULTS.bareSoftSplitPa * skinFactor;

  const skin = {
    bareBonySplitPa,
    bareSoftSplitPa,
    clothMultiplier: SKIN_STRENGTH_DEFAULTS.clothMultiplier,
    shoeMultiplier: SKIN_STRENGTH_DEFAULTS.shoeMultiplier,
    shearWeightBare: SKIN_STRENGTH_DEFAULTS.shearWeightBare,
    shearWeightCloth: SKIN_STRENGTH_DEFAULTS.shearWeightCloth,
    shearWeightShoe: SKIN_STRENGTH_DEFAULTS.shearWeightShoe,
    maxForceAt({
      area = 0.0004,
      dermisM = 0.0015,
      fatM = 0.004,
      bony = 0,
      cover = 'skin',
      fine = false,
    } = {}) {
      const b = clamp(bony, 0, 1);
      const thickFactor = clamp(dermisM / 0.0015, 0.55, 1.85) * (1 + 6.0 * clamp(fatM, 0, 0.025) * (1 - 0.75 * b));
      const coverMult = cover === 'cloth'
        ? SKIN_STRENGTH_DEFAULTS.clothMultiplier
        : cover === 'shoe'
          ? SKIN_STRENGTH_DEFAULTS.shoeMultiplier
          : 1.0;
      const critPa = mix(bareSoftSplitPa, bareBonySplitPa, b) * thickFactor * (fine ? 0.82 : 1.0) * coverMult;
      return critPa * Math.max(1e-6, area);
    },
    shearWeightFor(cover = 'skin') {
      return cover === 'cloth'
        ? SKIN_STRENGTH_DEFAULTS.shearWeightCloth
        : cover === 'shoe'
          ? SKIN_STRENGTH_DEFAULTS.shearWeightShoe
          : SKIN_STRENGTH_DEFAULTS.shearWeightBare;
    },
  };

  const bones = Object.fromEntries(BONE_SPECS.map((s) => [s.id, {
    ...s,
    segments: [...s.segments],
    joints: s.joints ? [...s.joints] : [],
    anatomyTissues: [...s.anatomyTissues],
    maxForceN: Math.round(s.maxForceN * boneFactor),
  }]));

  const tendons = Object.fromEntries(TENDON_SPECS.map((s) => [s.id, {
    ...s,
    joints: [...s.joints],
    axes: [...s.axes],
    anatomyTissues: [...s.anatomyTissues],
    maxForceN: Math.round(s.maxForceN * tendonFactor),
  }]));

  const muscles = Object.fromEntries(MUSCLE_SPECS.map((s) => [s.id, {
    ...s,
    segments: [...s.segments],
    joints: [...s.joints],
    anatomyTissues: [...s.anatomyTissues],
    maxForceN: Math.round(s.maxForceN * muscleFactor),
  }]));

  return {
    factors: {
      skin: skinFactor,
      tendon: tendonFactor,
      muscle: muscleFactor,
      bone: boneFactor,
      leanKg,
      strengthGene,
    },
    skin,
    tendons,
    muscles,
    bones,
  };
}

/**
 * Map a rest-space skin patch on `segmentName` to its underlying `{ boneId, muscleId, tendonId }`
 * using the segment's rest CoM/joint and `querySubsurfaceAt` stratigraphy.
 */
export function classifyRestPointTissues(segmentName, restPos, restNorm, segInfo, subsurface = null) {
  const [x, y, z] = restPos;
  const nz = restNorm?.[2] ?? 0;
  const com = segInfo?.com ?? restPos;
  const joint = segInfo?.joint ?? com;
  const tip = segInfo?.tip ?? com;
  const sidePrefix = segmentName.startsWith('L_') ? 'left' : segmentName.startsWith('R_') ? 'right' : null;
  const base = segmentName.replace(/^[LR]_/, '');

  let boneId = null;
  let muscleId = null;
  let tendonId = null;

  switch (base) {
    case 'Head': {
      boneId = (z > com[2] + 0.035 && y < com[1] + 0.025) ? 'jaw_face' : 'skull';
      break;
    }
    case 'Neck': {
      boneId = 'cervical_spine';
      muscleId = 'neck_muscles';
      tendonId = 'cervical_tendons';
      break;
    }
    case 'Spine2': {
      if (Math.abs(x) > 0.05 && y > com[1] + 0.04) {
        boneId = x >= 0 ? 'left_clavicle' : 'right_clavicle';
      } else if (z < com[2] - 0.03 && Math.abs(x) < 0.075) {
        boneId = 'thoracic_spine';
      } else {
        boneId = 'rib_cage';
      }
      muscleId = z >= com[2] ? 'pectorals' : 'upper_back_muscles';
      tendonId = z < com[2] - 0.02 ? 'thoracolumbar_fascia' : null;
      break;
    }
    case 'Spine1': {
      boneId = (z < com[2] - 0.025 && Math.abs(x) < 0.075) ? 'lumbar_spine' : 'rib_cage';
      muscleId = 'abdominal_core';
      tendonId = z < com[2] - 0.02 ? 'thoracolumbar_fascia' : null;
      break;
    }
    case 'Spine': {
      boneId = 'lumbar_spine';
      muscleId = 'abdominal_core';
      tendonId = 'thoracolumbar_fascia';
      break;
    }
    case 'Pelvis': {
      boneId = 'pelvis';
      muscleId = 'gluteals';
      tendonId = 'thoracolumbar_fascia';
      break;
    }
    case 'UpperArm': {
      boneId = `${sidePrefix}_humerus`;
      const dJoint = Math.hypot(x - joint[0], y - joint[1], z - joint[2]);
      const len = Math.max(0.15, Math.hypot(tip[0] - joint[0], tip[1] - joint[1], tip[2] - joint[2]));
      const t = dJoint / len;
      muscleId = t < 0.45 ? `${sidePrefix}_deltoid_cuff` : `${sidePrefix}_upper_arm_muscles`;
      tendonId = t < 0.30 ? `${sidePrefix}_shoulder_rotator` : t > 0.78 ? `${sidePrefix}_biceps_triceps_tendon` : null;
      break;
    }
    case 'Forearm': {
      boneId = `${sidePrefix}_radius_ulna`;
      muscleId = `${sidePrefix}_forearm_muscles`;
      const dJoint = Math.hypot(x - joint[0], y - joint[1], z - joint[2]);
      const len = Math.max(0.15, Math.hypot(tip[0] - joint[0], tip[1] - joint[1], tip[2] - joint[2]));
      const t = dJoint / len;
      tendonId = t < 0.22 ? `${sidePrefix}_biceps_triceps_tendon` : t > 0.74 ? `${sidePrefix}_wrist_tendons` : null;
      break;
    }
    case 'Hand': {
      boneId = `${sidePrefix}_hand_bones`;
      tendonId = `${sidePrefix}_wrist_tendons`;
      break;
    }
    case 'Thigh': {
      boneId = `${sidePrefix}_femur`;
      const anterior = nz >= -0.25 || z >= com[2];
      muscleId = anterior ? `${sidePrefix}_quadriceps` : `${sidePrefix}_hamstrings_adductors`;
      const dJoint = Math.hypot(x - joint[0], y - joint[1], z - joint[2]);
      const len = Math.max(0.25, Math.hypot(tip[0] - joint[0], tip[1] - joint[1], tip[2] - joint[2]));
      const t = dJoint / len;
      if (t > 0.78) tendonId = anterior ? `${sidePrefix}_patellar_quad` : `${sidePrefix}_hamstring_tendon`;
      else if (t < 0.25 && !anterior) tendonId = `${sidePrefix}_hamstring_tendon`;
      break;
    }
    case 'Calf': {
      const nearKnee = Math.abs(y - joint[1]) < 0.055 && z > joint[2] + 0.008;
      boneId = nearKnee ? `${sidePrefix}_patella` : `${sidePrefix}_tibia_fibula`;
      muscleId = `${sidePrefix}_calf_muscles`;
      const dJoint = Math.hypot(x - joint[0], y - joint[1], z - joint[2]);
      const len = Math.max(0.25, Math.hypot(tip[0] - joint[0], tip[1] - joint[1], tip[2] - joint[2]));
      const t = dJoint / len;
      if (nearKnee) tendonId = `${sidePrefix}_patellar_quad`;
      else if (t < 0.16 && Math.abs(x - joint[0]) > 0.025) tendonId = `${sidePrefix}_knee_stabilizers`;
      else if (t > 0.72 && (z < tip[2] + 0.015 || subsurface?.deepTissueType === 'tendon')) tendonId = `${sidePrefix}_achilles`;
      break;
    }
    case 'Foot': {
      boneId = `${sidePrefix}_foot_bones`;
      if (z < joint[2] + 0.02 && y > joint[1] - 0.04) tendonId = `${sidePrefix}_achilles`;
      break;
    }
    default:
      break;
  }

  // Upgrade superficial tendon attribution when subsurface anatomy directly identifies tendon tissue
  if (!tendonId && subsurface && subsurface.deepCode <= 1.0 && subsurface.deepCode >= 0.48) {
    if (base === 'Calf' || base === 'Foot') tendonId = `${sidePrefix}_achilles`;
    else if (base === 'Forearm' || base === 'Hand') tendonId = `${sidePrefix}_wrist_tendons`;
  }

  return { boneId, muscleId, tendonId };
}
