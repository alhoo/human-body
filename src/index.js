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
export { HAIR, Strands, createHairMotion } from './hairMotion.js';
export { HUMAN_PEAK, createPace } from './humanPace.js';
export { createFaceExpression } from './faceExpression.js';
export { DENSITY, LIPID, PARTS, densityOf, fitAnatomy, loadAnatomy, parseAnatomy } from './anatomy.js';
export { rigAnatomy } from './anatomyRig.js';
export { FAT, SKIN, section } from './section.js';
export { BONE, BONES } from './vendor/bases.js';
export { SKIN_TONES } from './vendor/params.js';
export { BOTTOMS, TOPS, generateOutfit } from './vendor/wardrobe.js';
