// Public entry point for the standalone human-body generator package.
export * from './character.js';
export {
  DAMAGE_TYPE_IDS,
  MAX_DAMAGES,
  evaluateDamageAt,
  normalizeDamageType,
} from './damage.js';
export {
  DNA_DIMENSIONS,
  GENE,
  NEW_AXES,
  V1_DIMENSIONS,
  decodePerson,
  sampleDNA,
  shapeCoefficients,
  upgradeDNA,
} from './dna.js';
export {
  bellyButtonOcclusion,
  breastCleftOcclusion,
  buildBody,
  glutealCleftOcclusion,
  parseBody,
  parseFaces,
  sculptBellyButton,
  sculptBreastCleft,
  sculptGlutealCleft,
  sculptSoftFatPads,
  shapeJoints,
  shapeVertices,
  volume,
} from './shape.js';
export {
  bipName,
  buildRig,
  followSkin,
  hangSkirt,
  parseRig,
  restBody,
  tuckIn,
} from './rig.js';
export {
  DEGREES_OF_FREEDOM,
  EYE_LIMITS,
  FINGER_LIMITS,
  hipFlexionLimit,
  kneeForHip,
  personLimits,
} from './limits.js';
export { createGait, loadGait } from './gait.js';
export { bendCharacter, createCorrective, loadCorrectives } from './correctives.js';
export {
  BodySdfCollider,
  HAIR,
  Strands,
  WasmRodRunner,
  compileHairRodsWasmSync,
  createHairMotion,
  getCompiledHairRodsWasm,
  loadHairRodsWasm,
} from './hairMotion.js';
export { createHair, createHairBudgetManager } from './hair.js';
export {
  HAIR_STYLE_SPECS,
  compileHairGroom,
  evaluateScalpCoverage,
  greyFractionForAge,
  hairClumpTexture,
  inferMelaninFromColor,
  melaninToLinearRgb,
  partLineAt,
  realisticHairlineField,
  resolveHairStyleSpec,
  scalpUvAt,
} from './hairLook.js';
export { WIND_PRESETS, WindField, createWindField, evalCurlNoise3D, kaimalPsd } from './wind.js';
export { RodStep } from './nedo/rods.js';
export { HUMAN_PEAK, createPace } from './humanPace.js';
export {
  MOCAP_DANCES,
  PROCEDURAL_DANCES,
  createMotionClip,
  loadDanceClip,
  loadMotionClip,
  poseDanceProcedural,
  poseIdle,
  poseSitIdle,
  sampleClipFromPoser,
} from './motion.js';
export { buildDentalArches, buildTongue, createFaceExpression } from './faceExpression.js';
export {
  SHY_BEAT_DURATION,
  SHY_BEAT_STAGES,
  createShyLook,
  evaluateShyBeat,
  poseGuardedStance,
} from './shyLook.js';
export {
  ARPABET_TO_VISEME,
  EXTERNAL_VISEME_MAP,
  PHONEME_PROFILES,
  VISEMES,
  VISEME_NAMES,
  alignTextToAudio,
  analyzeAudioLipSync,
  blendSpeechWithExpression,
  createLipSync,
  phonemesToTrack,
  textToLipSync,
  textToPhonemes,
  visemesToTrack,
} from './lipSync.js';
export { BUILDS, muscleToneOcclusion, sculptMuscleTone, withBuild } from './muscleTone.js';
export { DENSITY, LIPID, PARTS, densityOf, fitAnatomy, loadAnatomy, parseAnatomy } from './anatomy.js';
export { rigAnatomy } from './anatomyRig.js';
export { FAT, SKIN, section } from './section.js';
export { weighBody } from './bodyMass.js';
export { jointLoads } from './jointLoads.js';
export { MUSCLES, MUSCLE_NAMES, channelOf, muscleForces, muscleStrength } from './muscleForce.js';
export { createSquat } from './squat.js';
export { createLunge } from './lunge.js';
export { createCurl, usualDumbbell } from './curl.js';
export { createPushUp } from './pushUp.js';
export { createDumbbells } from './dumbbells.js';
export { createSkinVeil } from './skinVeil.js';
export {
  BONE_SPECS,
  MUSCLE_SPECS,
  SKIN_STRENGTH_DEFAULTS,
  TENDON_SPECS,
  TISSUE_CATEGORIES,
  classifyRestPointTissues,
  measureTissueStrengths,
} from './tissueStrength.js';
export {
  VEHICLE_PRESETS,
  createBoxCollider,
  createCapsuleCollider,
  createImpactWorld,
  createRagdoll,
  createSphereCollider,
  createVehicleCollider,
  evened,
  evaluateColliderSdf,
  flatFloor,
  measureBody,
  rampAt,
  simulateFall,
  simulateImpact,
  startOf,
} from './ragdoll.js';
export { THRESHOLDS, woundsFromImpacts } from './impactWounds.js';
export { BONE, BONES } from './vendor/bases.js';
export { SKIN_TONES } from './vendor/params.js';
export { BOTTOMS, TOPS, generateOutfit } from './vendor/wardrobe.js';
