// TypeScript declarations for `human-body` (Phase 9).
import type * as THREE from 'three';

export type HairStyleId =
  | 'bald'
  | 'buzz'
  | 'crop'
  | 'sidepart'
  | 'quiff'
  | 'curly'
  | 'afro'
  | 'pixie'
  | 'bob'
  | 'long'
  | 'ponytail'
  | 'pigtails'
  | 'bun'
  | 'receding'
  | 'horseshoe';

export type HairLodTier = 'hero' | 'mid' | 'far';
export type WindPresetId = 'calm' | 'breeze' | 'strong' | 'storm' | 'fan' | 'running';

export interface HairPhysicsSet {
  readonly bend: number;
  readonly stretch: number;
  readonly air: number;
  readonly rub: number;
  readonly push: number;
  readonly friction: number;
  readonly gravity: number;
  readonly curl: number;
  readonly contact: number;
  readonly grip: number;
  readonly slipping: number;
  readonly aero?: number;
  readonly aeroTangential?: number;
  readonly twist?: number;
  readonly maxSegStrain?: number;
  readonly maxTotalStrain?: number;
  readonly maxSpeed?: number;
  /** Seconds: steps shorter than this damp stretch and bending as much as one of this length. Default in `createHairMotion`: one step of `rate`. */
  readonly loss?: number;
}

export declare const HAIR: HairPhysicsSet;

export interface HairStyleSpec {
  id: string;
  label: string;
  scalp: {
    bald?: boolean;
    hairline?: number;
    temples?: number;
    crownBald?: number;
    part?: number | null;
  };
  ears?: boolean;
  shade?: number;
  operators: Record<string, unknown> | null;
}

export declare const HAIR_STYLE_SPECS: Readonly<Record<HairStyleId, HairStyleSpec>>;
export declare function resolveHairStyleSpec(styleKey?: string, customSpec?: Partial<HairStyleSpec> | null): HairStyleSpec;
export declare function compileHairGroom(character: Record<string, any>, customSpec?: Partial<HairStyleSpec> | null): Record<string, any>;
export declare function melaninToLinearRgb(eumelanin: number, pheomelanin: number): [number, number, number];
export declare function inferMelaninFromColor(hexOrSpec: string | { eumelanin?: number; pheomelanin?: number }): { eumelanin: number; pheomelanin: number };
export declare function greyFractionForAge(age?: number, explicitGrey?: number | null): number;

export interface WindFieldOptions {
  preset?: WindPresetId;
  seed?: number;
  speed?: number;
  direction?: [number, number, number];
  gustiness?: number;
  turbulence?: number;
  lengthScale?: number;
  source?: [number, number, number] | null;
  coneAngle?: number;
  falloff?: number;
  useCharacterVelocity?: boolean;
  relativeScale?: number;
  collider?: BodySdfCollider | null;
  shadowStrength?: number;
  shieldKappa?: number;
}

export declare const WIND_PRESETS: Readonly<Record<WindPresetId, Readonly<WindFieldOptions & { id: WindPresetId; label: string }>>>;

export declare class WindField {
  seed: number;
  presetId: string;
  speed: number;
  direction: [number, number, number];
  gustiness: number;
  turbulence: number;
  lengthScale: number;
  constructor(options?: WindFieldOptions | WindPresetId);
  configure(options?: WindFieldOptions | WindPresetId): this;
  setPreset(name: WindPresetId, overrides?: WindFieldOptions): this;
  setCharacterVelocity(vx: number, vy: number, vz: number): this;
  attachCollider(collider: BodySdfCollider | null): this;
  gustAt(time: number, out2?: number[]): number[];
  turbulenceAt(x: number, y: number, z: number, time: number, meanVx: number, meanVy: number, meanVz: number, out3?: number[]): number[];
  sample(x: number, y: number, z: number, time?: number, out?: number[]): number[];
  asFunction(): (x: number, y: number, z: number, time?: number) => number[];
}

export declare function createWindField(options?: WindFieldOptions | WindPresetId): WindField;
export declare function kaimalPsd(freqHz: number, meanSpeed: number, sigma: number, lengthScale?: number): number;
export declare function evalCurlNoise3D(x: number, y: number, z: number, freq: number, seedOffset: number, out: number[]): number[];

export declare class Strands {
  count: number;
  n: number;
  set: HairPhysicsSet;
  rest: Float64Array;
  x: Float64Array;
  v: Float64Array;
  h: Float64Array;
  stiff: Float64Array;
  twistStiff: Float64Array | null;
  frames: Float64Array;
  restFrames: Float64Array;
  natural: Float64Array;
  plane: Float64Array;
  clear: Float64Array;
  drift: Float64Array;
  airVel: Float64Array | null;
  pull: Float64Array;
  crowd: Float64Array;
  shield: Float64Array;
  held: Float64Array;
  head: Float64Array;
  constructor(
    rest: ArrayLike<number>,
    count: number,
    n: number,
    options?: {
      set?: HairPhysicsSet;
      stiff?: ArrayLike<number> | null;
      twistStiff?: ArrayLike<number> | null;
      solver?: 'newton' | 'vbd' | 'gnn' | 'wasm';
      iterations?: number | null;
      linear?: boolean;
      useWasm?: boolean;
    }
  );
  hasActiveTwist(): boolean;
  carry(P: Float64Array, F: Float64Array, R?: ArrayLike<number> | null): void;
  settle(gravity?: [number, number, number]): void;
  step(dt: number, H: ArrayLike<number>): void;
  move(A: ArrayLike<number>, B: ArrayLike<number>): void;
  reset(H: ArrayLike<number>): void;
  strain(whole?: boolean): number;
}

export declare class RodStep {
  S: Strands;
  d: Float64Array;
  constructor(strands: Strands);
  linearize(dt: number, H: ArrayLike<number>): this;
  energy(): number;
  gradient(out: Float64Array, options?: { moveHeld?: boolean }): Float64Array;
  newton(iterations?: number): Float64Array;
  vbd(iterations?: number, options?: { linear?: boolean }): Float64Array;
  gnn(network: any, options?: { gnnIterations?: number; polish?: 'newton' | 'vbd'; polishIterations?: number }): Float64Array;
  commitTwist(xNew: Float64Array): void;
}

export declare class BodySdfCollider {
  out: Float64Array;
  count: number;
  constructor(people: Record<string, any>, character: Record<string, any>, options?: { over?: Float32Array[]; reach?: number; hat?: any });
  updateBones(bones: ArrayLike<number>, dt?: number, fresh?: boolean): void;
  setSubstepBones(startBones: ArrayLike<number>, endBones: ArrayLike<number>, t: number, fullDt: number): void;
  signedDistance(x: number, y: number, z: number, targetOut?: Float64Array): number;
  near(x: number, y: number, z: number): boolean;
}

export declare function loadHairRodsWasm(read?: ((file: string) => Promise<ArrayBuffer>) | null): Promise<WebAssembly.Module>;

export interface HairStats {
  readonly lod?: HairLodTier;
  readonly guides: number;
  readonly points: number;
  readonly ribbons: number;
  readonly strandCount?: number;
  readonly collider: string;
  readonly gpuDeform: boolean;
  readonly deepest: number;
  readonly strain: number;
  readonly ms: number;
  readonly drawMs: number;
  readonly substeps: number;
  readonly adaptiveBoosts: number;
  readonly strainClamps: number;
  readonly velocityClamps: number;
  readonly cuts: number;
}

export interface CreateHairOptions {
  style?: HairStyleId | string | null;
  color?: string | null;
  groom?: Partial<HairStyleSpec> | null;
  lod?: HairLodTier;
  wind?: WindPresetId | WindFieldOptions | WindField | ((x: number, y: number, z: number, time: number) => number[]) | null;
  set?: HairPhysicsSet;
  rate?: number | null;
  guides?: number | null;
  gpuDeform?: boolean;
  worker?: boolean;
  strands?: boolean;
  strandCount?: number;
  deepOpacity?: boolean;
  deepOpacityOptions?: Record<string, unknown>;
  webgpuDevice?: any;
  useSdf?: boolean;
  exact?: boolean;
  skin?: ((out: Float32Array, normals?: Float32Array | null) => boolean | void) | null;
  over?: Float32Array[];
  hat?: any;
}

export interface HairController {
  readonly group: THREE.Group;
  readonly character: Record<string, any>;
  readonly motion: Record<string, any> | null;
  readonly strands: Strands | null;
  readonly windField: WindField | null;
  readonly gpuStrands: Record<string, any> | null;
  readonly deepOpacity: Record<string, any> | null;
  readonly lod: HairLodTier;
  readonly stats: HairStats;
  paused: boolean;
  timeScale: number;
  update(dt: number, options?: { draw?: boolean; renderer?: THREE.WebGLRenderer | null }): this;
  preroll(seconds?: number, poseFn?: ((t: number) => void) | null, stepDt?: number): this;
  settle(seconds?: number): this;
  pause(): this;
  resume(): this;
  setWind(wind: CreateHairOptions['wind']): this;
  setLod(lod: HairLodTier): this;
  syncCpu(): this;
  reset(): this;
  dispose(): void;
}

export declare function createHair(people: Record<string, any>, character: Record<string, any>, options?: CreateHairOptions): HairController;
export declare function createHairMotion(people: Record<string, any>, character: Record<string, any>, options?: Record<string, any>): Record<string, any> | null;

export interface HairBudgetManager {
  readonly size: number;
  register(hair: HairController, options?: { priority?: number }): () => boolean;
  unregister(hair: HairController): void;
  updateAll(
    dt: number,
    cameraOrPosition?: THREE.Camera | [number, number, number] | null,
    options?: { draw?: boolean; renderer?: THREE.WebGLRenderer | null }
  ): { totalMs: number; heroCount: number; midCount: number; farCount: number };
}

export declare function createHairBudgetManager(options?: {
  budgetMs?: number;
  maxHeroes?: number;
  heroDistance?: number;
  midDistance?: number;
}): HairBudgetManager;

/** `sexes: ['female']` leaves the man's shapes for later: `await people.load('male')` before the first man is made. */
export declare function loadHumans(readOrBaseUrl?: string | ((file: string) => Promise<ArrayBuffer>), options?: { sexes?: ('female' | 'male')[] }): Promise<Record<string, any>>;
export declare function createHuman(people: Record<string, any>, options?: Record<string, any>): Record<string, any>;
export declare function sampleDNA(seed?: number): Float32Array;
/** `build: 'athletic'` in `createHuman` / `buildHuman`. Men only. */
export type BuildId = 'athletic';
export interface BuildSpec {
  label: string;
  sex: 'male' | 'female';
  height: number;
  bmi: number;
  /** 0 (smooth) to 1.5: how far the muscles show through the skin. */
  muscleTone: number;
  /** Stated share of body weight. */
  bodyFat: number;
  genes: Record<string, number>;
}
export declare const BUILDS: Record<BuildId, BuildSpec>;
export declare function withBuild(options: Record<string, any> & { build?: BuildId }): Record<string, any>;
export declare function muscleToneOcclusion(relief: Int8Array | null, person?: Record<string, any>, out?: Float32Array): Float32Array;
export declare function sculptMuscleTone(positions: Float32Array, faces: ArrayLike<number>, relief: Int8Array | null, person?: Record<string, any>): Float32Array;
export declare function decodePerson(model: Record<string, any>, dna: ArrayLike<number>, overrides?: Record<string, any>): Record<string, any>;

export interface ShyBeatStage {
  readonly index: number;
  readonly id: string;
  readonly label: string;
  readonly start: number;
  readonly end: number;
}

export interface ShyBeatSample {
  time: number;
  canonicalTime: number;
  duration: number;
  stage: number;
  stageId: string;
  stageLabel: string;
  side: number;
  eyeContact: number;
  headContact: number;
  eyeAway: number;
  headAway: number;
  eyeAwayYaw: number;
  eyeAwayPitch: number;
  headYawOffset: number;
  headPitchOffset: number;
  headRoll: number;
  shoulderLift: number;
  torsoHunch: number;
  browLift: number;
  innerBrow: number;
  outerBrow: number;
  blink: number;
  smile: number;
  smileL: number;
  smileR: number;
  cheekRaise: number;
  dimpler: number;
  lipPress: number;
  lipPart: number;
  chinRaise: number;
  lidLower: number;
  lidOpen: number;
  lidDroop: number;
  lidTighten: number;
  blush: number;
  done: boolean;
}

export interface ShyLookOptions {
  side?: number;
  mode?: 'idle' | 'look' | 'beat';
  faceChannels?: 'auto' | boolean;
  faceExpression?: Record<string, any> | null;
  eyeLag?: number;
  headLag?: number;
  maxHeadYaw?: number;
  maxHeadUp?: number;
  maxHeadDown?: number;
  beatDuration?: number;
  loopBeat?: boolean;
  autoNotice?: boolean;
  guard?: number;
  bend?: Record<string, any>;
}

export interface ShyLookState {
  mode: 'idle' | 'look' | 'beat';
  stage: number;
  stageId: string;
  stageLabel: string;
  beatTime: number;
  beatDuration: number;
  noticed: boolean;
  engagement: number;
  hasFaceChannels: boolean;
  hasFaceSupport: boolean;
  headYaw: number;
  headPitch: number;
  headRoll: number;
  eyeYaw: number;
  eyePitch: number;
  shoulderLift: number;
  torsoHunch: number;
  blush: number;
  smile: number;
  blink: number;
  browLift: number;
  lidOpen: number;
  weights: Record<string, number>;
}

export interface ShyLookController {
  readonly state: ShyLookState;
  readonly face: Record<string, any> | null;
  readonly stages: readonly ShyBeatStage[];
  readonly duration: number;
  readonly hasFaceChannels: boolean;
  readonly hasFaceSupport: boolean;
  readonly maxHeadYaw: number;
  readonly maxHeadUp: number;
  readonly maxHeadDown: number;
  setTarget(nextTarget: THREE.Object3D | THREE.Vector3 | [number, number, number] | { x: number; y: number; z: number } | null): this;
  setSide(nextSide: number): this;
  setMode(nextMode: 'idle' | 'look' | 'beat'): this;
  setFaceChannels(enabled: boolean): this;
  setLoop(enabled: boolean): this;
  noticeNow(): this;
  triggerShyBeat(options?: { side?: number | null; loop?: boolean | null }): this;
  pauseBeat(): this;
  resumeBeat(): this;
  seekBeat(time: number): ShyLookState;
  resetNeutral(): ShyLookState;
  update(dt?: number): ShyLookState;
  dispose(): void;
}

export declare const SHY_BEAT_DURATION: number;
export declare const SHY_BEAT_STAGES: readonly ShyBeatStage[];
export declare function poseGuardedStance(
  target: Record<string, any>,
  t?: number,
  options?: { guard?: number; shoulderLift?: number; torsoHunch?: number; side?: number }
): void;
export declare function evaluateShyBeat(
  time?: number,
  options?: { side?: number; duration?: number }
): ShyBeatSample;
export declare function createShyLook(
  people: Record<string, any> | null | undefined,
  target: Record<string, any>,
  options?: ShyLookOptions
): ShyLookController;

export type TissueCategory = 'skin' | 'tendon' | 'muscle' | 'bone';

export interface TissueStrengthOptions {
  scale?: number;
  skinScale?: number;
  tendonScale?: number;
  muscleScale?: number;
  boneScale?: number;
}

export interface TissueThresholdSpec {
  id: string;
  label: string;
  side: 'left' | 'right' | null;
  maxForceN: number;
  anatomyTissues: string[];
  segments?: string[];
  joints?: string[];
  axes?: number[];
  momentArmM?: number;
  widenDeg?: number;
  axialWeight?: number;
}

export interface SkinStrengthSpec {
  bareBonySplitPa: number;
  bareSoftSplitPa: number;
  clothMultiplier: number;
  shoeMultiplier: number;
  shearWeightBare: number;
  shearWeightCloth: number;
  shearWeightShoe: number;
  maxForceAt(opts?: { area?: number; dermisM?: number; fatM?: number; bony?: number; cover?: 'skin' | 'cloth' | 'shoe'; fine?: boolean }): number;
  shearWeightFor(cover?: 'skin' | 'cloth' | 'shoe'): number;
}

export interface TissueStrengths {
  factors: { skin: number; tendon: number; muscle: number; bone: number; leanKg: number; strengthGene: number };
  skin: SkinStrengthSpec;
  tendons: Record<string, TissueThresholdSpec>;
  muscles: Record<string, TissueThresholdSpec>;
  bones: Record<string, TissueThresholdSpec>;
}

export declare const TISSUE_CATEGORIES: readonly TissueCategory[];
export declare const SKIN_STRENGTH_DEFAULTS: Readonly<Record<string, number>>;
export declare const BONE_SPECS: readonly TissueThresholdSpec[];
export declare const TENDON_SPECS: readonly TissueThresholdSpec[];
export declare const MUSCLE_SPECS: readonly TissueThresholdSpec[];
export declare function measureTissueStrengths(characterOrPerson: Record<string, any>, options?: TissueStrengthOptions): TissueStrengths;
export declare function classifyRestPointTissues(
  segmentName: string,
  restPos: [number, number, number],
  restNorm: [number, number, number],
  segInfo?: Record<string, any> | null,
  subsurface?: Record<string, any> | null
): { boneId: string | null; muscleId: string | null; tendonId: string | null };

export interface TissueTraumaEntry {
  id: string;
  label: string;
  side: 'left' | 'right' | null;
  anatomyTissues: string[];
  maxForceN: number;
  peakForceN: number;
  peakContactForceN?: number;
  peakJointForceN?: number;
  loadRatio: number;
  broken: boolean;
  brokenAt: number | null;
  mechanism: string | null;
  position: [number, number, number] | null;
  normal: [number, number, number] | null;
  collider: string | null;
}

export interface TraumaEvent {
  time: number;
  category: TissueCategory;
  id: string;
  label: string;
  forceN: number;
  maxForceN: number;
  loadRatio: number;
  position: [number, number, number] | null;
  collider: string | null;
}

export interface TraumaReport {
  bones: Record<string, TissueTraumaEntry>;
  tendons: Record<string, TissueTraumaEntry>;
  muscles: Record<string, TissueTraumaEntry>;
  events: TraumaEvent[];
  summary: {
    peakForceN: number;
    headPeakG: number;
    hic15: number;
    brokenBoneCount: number;
    brokenTendonCount: number;
    brokenMuscleCount: number;
    brokenSkinPatchCount: number;
    brokenBoneIds: string[];
    brokenTendonIds: string[];
    brokenMuscleIds: string[];
    functional: {
      canWalk: boolean;
      leftArmOk: boolean;
      rightArmOk: boolean;
      armsOk: boolean;
      conscious: boolean;
    };
  };
}

export interface ImpactPoint {
  segment: string;
  position: [number, number, number];
  normal: [number, number, number];
  area: number;
  soft: number;
  bony: number;
  dermis: number;
  fat: number;
  deepCode: number;
  deepTissueType: string;
  boneId: string | null;
  muscleId: string | null;
  tendonId: string | null;
  cover: 'skin' | 'cloth' | 'shoe';
  squeeze: number;
  pressure: number;
  impulse: number;
  work: number;
  slide: number;
  first: number;
  drag: [number, number, number];
  forceN: number;
  normalForceN: number;
  shearForceN: number;
  maxForceN: number;
  loadRatio: number;
  broken: boolean;
  brokenAt: number | null;
  collider: string | null;
}

export interface ColliderSpec {
  id: string;
  kind: 'compound' | 'capsule' | 'sphere';
  vehicleKind?: string;
  position: [number, number, number];
  velocity: [number, number, number];
  yaw?: number;
  mass: number;
  invMass: number;
  boundRadius: number;
  localCenter: [number, number, number];
  parts?: Array<Record<string, any>>;
  radius?: number;
}

export interface ImpactSimOptions {
  duration?: number;
  rate?: number;
  saveRate?: number;
  ground?: (x: number, z?: number) => [number, number];
  snag?: Record<string, any> | null;
  colliders?: ColliderSpec[] | null;
  reflex?: number;
  brace?: number;
  grit?: number;
  lift?: number;
  recordFrames?: boolean;
}

export interface ImpactSimResult {
  frames: Array<{ p: [number, number, number]; q: number[][] }>;
  colliderFrames: Array<Array<{ id: string; position: [number, number, number]; velocity: [number, number, number]; yaw: number; hit: boolean }>>;
  saveRate: number;
  duration: number;
  touched: Record<string, number>;
  impacts: ImpactPoint[];
  trauma: TraumaReport;
  bends(frame: { p: number[]; q: number[][] }): Array<{ name: string; now: number[]; beyond: number; range: number[][] }>;
}

export declare const VEHICLE_PRESETS: Readonly<Record<string, Record<string, any>>>;
export declare function createVehicleCollider(opts?: {
  id?: string;
  kind?: 'sedan' | 'compact' | 'suv' | 'truck' | 'van';
  speedKmh?: number;
  speed?: number | null;
  position?: [number, number, number];
  direction?: [number, number, number];
  yaw?: number | null;
  mass?: number | null;
  brakeDecel?: number;
  brakeOnHit?: boolean;
  friction?: number | null;
  grounded?: boolean;
}): ColliderSpec;
export declare function createBoxCollider(opts?: Record<string, any>): ColliderSpec;
export declare function createCapsuleCollider(opts?: Record<string, any>): ColliderSpec;
export declare function createSphereCollider(opts?: Record<string, any>): ColliderSpec;
export declare function evaluateColliderSdf(
  collider: ColliderSpec,
  wx: number,
  wy: number,
  wz: number
): { deep: number; nx: number; ny: number; nz: number; compliance: number; friction: number; partName: string } | null;
export declare function measureBody(people: Record<string, any>, character: Record<string, any>, strengthOptions?: TissueStrengthOptions): Record<string, any>;
export declare function createImpactWorld(body: Record<string, any>, start: Record<string, any>, options?: ImpactSimOptions): {
  readonly body: Record<string, any>;
  readonly rate: number;
  readonly saveRate: number;
  readonly time: number;
  readonly frames: ImpactSimResult['frames'];
  readonly colliderFrames: ImpactSimResult['colliderFrames'];
  step(seconds: number): number;
  stepCount(count: number): number;
  applyImpulse(segmentName: string, impulseNs: [number, number, number], worldPoint?: [number, number, number] | null): void;
  getColliderState(id: string): { id: string; position: [number, number, number]; velocity: [number, number, number]; yaw: number; hit: boolean } | null;
  getCurrentPose(): { p: [number, number, number]; q: number[][] };
  touched(): Record<string, number>;
  impacts(): ImpactPoint[];
  trauma(): TraumaReport;
  bends: ImpactSimResult['bends'];
  poseActor(actor: Record<string, any>): void;
};
export declare function simulateImpact(body: Record<string, any>, start: Record<string, any>, options?: ImpactSimOptions): ImpactSimResult;
export declare function simulateFall(body: Record<string, any>, start: Record<string, any>, options?: ImpactSimOptions): ImpactSimResult;
export declare function createRagdoll(actor: Record<string, any>, options: { people: Record<string, any>; sampleBeforeTrip?: (d: number) => void; sampleBefore?: (d: number) => void; strengthOptions?: TissueStrengthOptions } & ImpactSimOptions): ImpactSimResult & {
  body: Record<string, any>;
  poseAt(seconds: number): void;
  colliderAt(id: string, seconds: number): { id: string; position: [number, number, number]; velocity: [number, number, number]; yaw: number; hit: boolean } | null;
};
export declare const THRESHOLDS: Readonly<Record<'rash' | 'graze' | 'bruise' | 'split', readonly [number, number]>>;
export declare function woundsFromImpacts(felt: ImpactPoint[], options?: { most?: number; ageHours?: number; seed?: number; trauma?: TraumaReport | null }): Array<Record<string, any>>;
export declare function weighBody(character: Record<string, any>): { weight: number; litres: number; parts: Array<{ bone: number; mass: number; centre: [number, number, number]; points: number[][] }> };
/** A movement that repeats: `pose` places the actor at a time and returns the distance walked, `stands` tells whether a foot is on the floor. */
export interface RepeatingMotion {
  period: number; pose(seconds: number): number | void; stands(seconds: number, side: 'L' | 'R'): boolean;
  /** Weights in the hands, placed in the rest pose. */ held?: HeldWeight[];
  /** Where the hands bear on the floor all the time, in the rest pose; `may`: how much of its share a spot takes. */ palms?: Array<{ side: 'L' | 'R'; at: [number, number, number]; may: number }>;
  /** Feet that are set down flat and stay, instead of rolling from heel to toe. */ planted?: boolean;
  /** Hertz up to which the movement counts, instead of what follows from its period. */ quick?: number;
}
export interface HeldWeight { side: 'L' | 'R'; kg: number; at: [number, number, number]; axis?: [number, number, number]; radius?: number; thick?: number; grip?: number }
export interface JointLoads {
  frames: number; period: number; kg: number;
  /** Newton metres that hold each joint, by bone and frame. */ moments: Record<string, Array<[number, number, number]>>;
  /** Newtons of the floor on each foot, by frame. */ ground: Record<'L' | 'R', Array<[number, number, number]>>;
  /** The same for each hand. */ hands: Record<'L' | 'R', Array<[number, number, number]>>;
  /** What the feet leave unexplained: body weight, and body weight x metre. */ missing: { force: number; moment: number };
  [more: string]: any;
}
export declare function jointLoads(actor: Record<string, any>, motion: RepeatingMotion, options?: { frames?: number; cutoff?: number; early?: number; mass?: Record<string, any> }): JointLoads;
export declare function createSquat(actor: Record<string, any>, options?: { knees?: number; lean?: number; seconds?: [number, number, number, number]; mass?: Record<string, any> }): RepeatingMotion & { mode: 'squat'; knees: number; ankles: number; lean: number; depth(seconds: number): number };
export declare function createLunge(actor: Record<string, any>, options?: { length?: number; knee?: number; seconds?: number; mass?: Record<string, any> }): RepeatingMotion & { mode: 'lunge'; step: number; speed: number; knees: number[]; reach: number };
export declare function createCurl(actor: Record<string, any>, options?: { kg?: number; elbow?: number; seconds?: [number, number, number, number]; mass?: Record<string, any> }): RepeatingMotion & { mode: 'curl'; kg: number; held: HeldWeight[]; elbow: number; wide: number; lean: number; bent(seconds: number): number };
export declare function usualDumbbell(person: Record<string, any>): number;
export declare function createPushUp(actor: Record<string, any>, options?: { elbow?: number; seconds?: [number, number, number, number]; mass?: Record<string, any> }): RepeatingMotion & { mode: 'pushUp'; elbow: number; incline: [number, number]; down(seconds: number): number };
export declare function createDumbbells(actor: Record<string, any>, held: HeldWeight[]): { show(yes: boolean): void; dispose(): void };
export interface Muscle { label: string; group: string; fibre: number; levers(bend: { h: number; k: number; e: number }): Record<string, number | number[]>; of?: string[] }
export declare const MUSCLES: Readonly<Record<string, Muscle>>;
export declare const MUSCLE_NAMES: readonly string[];
export declare function channelOf(muscle: string, side: 'L' | 'R'): number;
export declare function muscleStrength(inside: Record<string, any>): Float64Array;
export declare function muscleForces(actor: Record<string, any>, inside: Record<string, any>, motion: RepeatingMotion, options?: { loads?: JointLoads; frames?: number; cutoff?: number }): {
  period: number; frames: number; loads: JointLoads;
  /** Newtons each muscle can pull at most, by channel. */ most: Float64Array;
  /** Share of its strength each muscle uses, by channel (see channelOf). */ at(seconds: number, out?: Float32Array): Float32Array;
  newtons(seconds: number, muscle: string, side: 'L' | 'R'): number;
  [more: string]: any;
};
export declare function createSkinVeil(character: Record<string, any>): { on(yes: boolean): void; set(amount: number): void; readonly amount: number };
/** One garment of an outfit, as `createHuman(people, { outfit: { inner, top, bottom, shoes } })` and `wear` take it. */
export interface Garment {
  /** A name in TOPS or BOTTOMS. Sewn from a pattern and draped: `boxytee`, `croptop`, `singlet`, `runtop`, `tanktop`, `scrubtop`, `plaidshirt`, `fieldjacket`, `wooljacket`, `trench`, `floraldress`; `bluejeans`, `cargoshorts`, `cargotrousers`, `sweatpants`, `scrubpants`, `runshorts`, `tights`, `shorttights`, `pleatedmini`. */ type: string;
  color?: string;
  /** Tailored jackets: the inside with the hood or the collar. */ lining?: string;
  /** Three more colours: `camo` of its spots, `plaid` of its broad stripes, thin stripes and pale stripes, `flowers` of two kinds of petals and the leaves. */ camo?: [string, string, string]; plaid?: [string, string, string]; flowers?: [string, string, string];
  /** Stripes across: their colour; `sett`: metres from one to the next and the share that is coloured. */ stripes?: [string]; sett?: number[];
  /** Tailored shorts, tights and trousers: height of the waist, as a share of the way from the fork to the neck. */ at?: number;
  /** `solid`, `stripes`, `camo` or `plaid`; `solid` leaves out a print the garment comes with. */ pattern?: string; [more: string]: any;
}
export declare const TOPS: Readonly<Record<string, { label: string; tailored?: boolean; [more: string]: any }>>;
export declare const BOTTOMS: Readonly<Record<string, { label: string; tailored?: boolean; [more: string]: any }>>;
export declare function generateOutfit(seed: number, options: { kind?: string; sex?: 'female' | 'male'; theme?: string }): Record<string, any>;
