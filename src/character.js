// A generated person as a character object that the existing wardrobe, hair and motion code accept.
//
//   const people = await loadHumans();
//   const actor = createHuman(people, { parent: scene, seed: 7, kind: 'woman' });
//   poseIdle(actor, t), createGait(gaitData, actor).at(1.2).pose(t), or createMotionClip(clip, actor).apply(t)
//
// The wardrobe sees this body through the 22 `Bip01_` bones, and what it sews is then
// moved to the full skeleton.

import * as THREE from 'three';
import { BONE, BONES } from './vendor/bases.js';
import { paintBody } from './vendor/surfaces.js';
import { SKIN_TONES, randomParams } from './vendor/params.js';
import { adjacency, computeNormals, smoothstep } from './vendor/geometry.js';
import { bindCharacterToDanceRig } from './vendor/rigBinder.js';
import { BOTTOMS, TOPS, bodyCoords, dress, generateOutfit } from './vendor/wardrobe.js';
import { skinAlbedo } from './vendor/skinColor.js';
import { skinned } from './vendor/meshUtils.js';
import { makeCharacter } from './vendor/danceRig.js';
import { decodePerson, sampleDNA } from './dna.js';
import { createArmClearance } from './armClearance.js';
import { createFooting } from './footing.js';
import { hipFlexionLimit, kneeForHip, personLimits } from './limits.js';
import { faceFromDNA, shapeFace } from './faceShape.js';
import { buildRig, followSkin, hangSkirt, parseRig, restBody, tuckIn } from './rig.js';
import { evenBones } from './tailor/wear.js';
import { muscleToneOcclusion, sculptMuscleTone, withBuild } from './muscleTone.js';
import {
  bellyButtonOcclusion,
  breastCleftOcclusion,
  glutealCleftOcclusion,
  parseBody,
  parseFaces,
  sculptBellyButton,
  sculptBreastCleft,
  sculptSoftFatPads,
} from './shape.js';
import { buildBellyButtonSkinData, smoothBellyButton } from './bellyButton.js';
import {
  AXILLA_APEX_LEFT,
  AXILLA_APEX_RIGHT,
  AXILLA_HAIR_STYLES,
  axillaFrame,
  buildAxillaSkinData,
  createAxillaHairController,
  decodeAxillaHair,
} from './axillaHair.js';
import {
  applyBodySkinAttributes,
  buildBrows,
  buildLashes,
  buildRealisticEyes,
  computeSkinCurvature,
  createRealisticSkinMaterial,
  eyeApertures,
  paintFace,
  sculptRealisticFace,
  syncHeadMaterialLandmarks,
} from './faceLook.js';
import { buildRealisticHair } from './hairLook.js';
import {
  BEARDS,
  BEARD_STYLES,
  MOUSTACHES,
  MOUSTACHE_STYLES,
  beardClumpTexture,
  buildRealisticBeard,
  evalBeardZones,
  evalMoustacheZone,
  normalizeBeard,
  normalizeMoustache,
  paintBeardSkin,
} from './beardLook.js';
import { buildRealisticNails, measureHands, paintHands, sculptRealisticHands } from './handLook.js';
import {
  DAMAGE_PRESETS,
  DAMAGE_REGIONS,
  DAMAGE_TYPES,
  createDamageController,
  hitToRestSpace,
  querySubsurfaceAt,
  resolveDamageRegion,
} from './damage.js';
import {
  BIRTHMARK_KINDS,
  MOLE_KINDS,
  SKIN_MARK_REGIONS,
  evalSkinMarkAt,
  generateSkinMarks,
  projectSkinMarks,
} from './skinMarks.js';
import {
  ADORNMENT_GEMS,
  ADORNMENT_METALS,
  ADORNMENT_PRESETS,
  JEWELLERY_TYPES,
  PIERCING_SITES,
  WATCH_STYLES,
  buildNeckChestCollider,
  createAdornmentController,
  createNecklaceStringSim,
  drapeNecklaceNedoString,
  generateAdornments,
  getNedoStringNetwork,
  jumpTrajectoryAt,
  parseWatchTime,
  resolveNecklaceLength,
  setNedoStringNetwork,
} from './adornments.js';

export {
  ADORNMENT_GEMS,
  ADORNMENT_METALS,
  ADORNMENT_PRESETS,
  AXILLA_APEX_LEFT,
  AXILLA_APEX_RIGHT,
  AXILLA_HAIR_STYLES,
  BEARDS,
  BEARD_STYLES,
  MOUSTACHES,
  MOUSTACHE_STYLES,
  DAMAGE_PRESETS,
  DAMAGE_REGIONS,
  DAMAGE_TYPES,
  JEWELLERY_TYPES,
  PIERCING_SITES,
  WATCH_STYLES,
  axillaFrame,
  beardClumpTexture,
  buildNeckChestCollider,
  buildRealisticBeard,
  createAdornmentController,
  createAxillaHairController,
  createNecklaceStringSim,
  decodeAxillaHair,
  drapeNecklaceNedoString,
  createDamageController,
  evalBeardZones,
  evalMoustacheZone,
  generateAdornments,
  getNedoStringNetwork,
  hitToRestSpace,
  jumpTrajectoryAt,
  normalizeBeard,
  normalizeMoustache,
  paintBeardSkin,
  parseWatchTime,
  resolveNecklaceLength,
  setNedoStringNetwork,
  querySubsurfaceAt,
  resolveDamageRegion,
};

const HANDS = [BONE.Bip01_L_Hand, BONE.Bip01_R_Hand];

/** Everything shared by all people. Accepts a `read(name) => Promise<ArrayBuffer>` function or a base URL string; by default fetches from `../model/`. */
/**
 * `sexes: ['female']` leaves the man's shapes (8 MB) for later: `await people.load('male')` before the first man is made. The woman's are always
 * loaded, because moles and birthmarks are placed on her.
 */
export async function loadHumans(readOrBaseUrl = new URL('../model/', import.meta.url).href, { sexes = ['female', 'male'] } = {}) {
  const read = typeof readOrBaseUrl === 'function'
    ? readOrBaseUrl
    : async (f) => {
        const base = String(readOrBaseUrl).endsWith('/') ? String(readOrBaseUrl) : `${readOrBaseUrl}/`;
        const r = await fetch(`${base}${f}`);
        if (!r.ok) throw new Error(`${f}: ${r.status}`);
        return r.arrayBuffer();
      };
  const [model, rig, weights, faces, paint, female, male, subsurface, muscle] = await Promise.all([
    ...['model.json', 'rig.json', 'rig.bin', 'faces.bin', 'paint.bin', 'female.bin'].map(read),
    sexes.includes('male') ? read('male.bin') : null,
    Promise.resolve().then(() => read('subsurface.bin')).catch(() => null),
    Promise.resolve().then(() => read('muscle-male.bin')).catch(() => null),
  ]);
  const json = (b) => JSON.parse(new TextDecoder().decode(b)), m = json(model), bodies = { female: parseBody(m, female) }; if (male) bodies.male = parseBody(m, male);
  return {
    model: m,
    rig: parseRig(json(rig), weights, m.vertices),
    faces: Uint32Array.from(parseFaces(m, faces)),
    paint: new Int8Array(paint),
    subsurface: subsurface ? new Uint8Array(subsurface) : null,
    muscle: muscle ? new Int8Array(muscle) : null,
    bodies,
    load: async (sex) => { bodies[sex] ??= parseBody(m, await read(`${sex}.bin`)); },
  };
}

/** Part of the mesh with its own vertex numbers. */
function part(people, whole, keep) {
  const { rig, faces } = people, map = new Int32Array(rig.vertices).fill(-1), source = [], indices = [];
  for (let t = 0; t < faces.length; t += 3) {
    if (!keep(faces[t], faces[t + 1], faces[t + 2])) continue;
    for (let k = 0; k < 3; k++) { const v = faces[t + k]; if (map[v] < 0) { map[v] = source.length; source.push(v); } indices.push(map[v]); }
  }
  const n = source.length;
  const take = (a, size, Type = a.constructor) => {
    const out = new Type(n * size);
    if (size === 3) {
      for (let i = 0; i < n; i++) { const v3 = source[i] * 3, i3 = i * 3; out[i3] = a[v3]; out[i3 + 1] = a[v3 + 1]; out[i3 + 2] = a[v3 + 2]; }
    } else if (size === 4) {
      for (let i = 0; i < n; i++) { const v4 = source[i] * 4, i4 = i * 4; out[i4] = a[v4]; out[i4 + 1] = a[v4 + 1]; out[i4 + 2] = a[v4 + 2]; out[i4 + 3] = a[v4 + 3]; }
    } else {
      for (let i = 0; i < n; i++) { const vs = source[i] * size, is = i * size; for (let k = 0; k < size; k++) out[is + k] = a[vs + k]; }
    }
    return out;
  };
  return { source, indices: new Uint32Array(indices), positions: take(whole.positions, 3), normals: take(whole.normals, 3), take,
    fine: { skinIndex: take(rig.skinIndex, 4), skinWeight: take(rig.skinWeight, 4) }, coarse: { skinIndex: take(rig.coarseIndex, 4), skinWeight: take(rig.coarseWeight, 4) } };
}
function geometry(p) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(p.positions, 3));
  g.setAttribute('normal', new THREE.BufferAttribute(p.normals, 3));
  g.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(p.fine.skinIndex, 4));
  g.setAttribute('skinWeight', new THREE.Float32BufferAttribute(p.fine.skinWeight, 4));
  g.setIndex(new THREE.BufferAttribute(p.indices.slice(), 1));
  return g;
}

/** Points of the face and neck that hair, hats and collars are fitted to. */
function measureHead(rig, P, joints) {
  const p = (v) => [P[v * 3], P[v * 3 + 1], P[v * 3 + 2]], L = rig.landmarks, at = (j) => joints[rig.joints.indexOf(j)];
  const top = p(L.top)[1], nose = p(L.nose), chin = p(L.chin), back = p(L.back)[2], eyeL = at('left_eye'), eyeR = at('right_eye'), H = top - chin[1];
  return { top, eyeY: (eyeL[1] + eyeR[1]) / 2, chinY: chin[1], chinZ: chin[2], nose, eyeL, eyeR, earL: p(L.earL), earR: p(L.earR), center: [0, (top + chin[1]) / 2, (nose[2] + back) / 2],
    frontZ: nose[2], backZ: back, mouthY: p(L.mouth)[1], rimY: chin[1] - 0.06 * H, H };
}

/**
 * Build one person. Give `dna` or `seed`; `kind`, `sex`, `age`, `height` (m) and `bmi` override the genes.
 * `build: 'athletic'` gives a lean, semi-muscular man (see BUILDS in muscleTone.js); `muscleTone` and `bodyFat` can also be set by themselves.
 * `outfit` as in the wardrobe, or a `theme` to draw one from the seed. Adults only: children keep the earlier characters.
 */
export function buildHuman(people, options = {}) {
  const {
    seed = 1, dna = sampleDNA(seed), kind, sex, age, height, bmi, fatPads = null, muscleTone = 0, bodyFat = null, navel = null, axillaHair = undefined,
    beard = undefined, moustache = undefined, mustache = undefined, outfit = null, theme = 'casual', damages = null, skinMarks = undefined,
    adornments = null, jewellery = null, jewelry = null, watch = null, piercings = null,
    params: style = {},
  } = withBuild(options);
  const navelOverride = navel ?? style?.navel ?? null;
  const axillaOverride = axillaHair !== undefined ? axillaHair : (style?.axillaHair ?? null);
  const person = decodePerson(people.model, dna, { kind, sex, age, height, bmi, fatPads, muscleTone, bodyFat, navel: navelOverride, axillaHair: axillaOverride });
  if (!person.shape) throw new RangeError('Only adults have this body');
  const params = { ...randomParams(person.kind, seed, person.sex), kind: person.kind, sex: person.sex, age: person.age, height: person.height, bmi: person.bmi, skin: SKIN_TONES[person.tone], seed, face: faceFromDNA(dna), ...style };
  const beardSpec = normalizeBeard(beard !== undefined ? beard : (style.beard ?? params.beard), params);
  const rawMoustacheOpt = moustache !== undefined
    ? moustache
    : (mustache !== undefined ? mustache : (style.moustache !== undefined ? style.moustache : style.mustache));
  const moustacheExplicit = rawMoustacheOpt !== undefined;
  const moustacheSpec = moustacheExplicit
    ? normalizeMoustache(rawMoustacheOpt, beardSpec, params)
    : beardSpec.moustacheConfig;
  beardSpec.moustacheConfig = moustacheSpec;
  params.beard = beardSpec.style;
  params.beardConfig = beardSpec;
  params.moustache = moustacheSpec.style;
  params.moustacheConfig = moustacheSpec;
  const rest = restBody(people.rig, people.bodies[person.sex], person), { rig } = people;
  sculptSoftFatPads(rest.positions, person);
  sculptMuscleTone(rest.positions, people.faces, people.muscle, person);
  if (fatPads?.bellyCc > 0 || navelOverride) sculptBellyButton(rest.positions, person, navelOverride);
  sculptBreastCleft(rest.positions, person);
  sculptRealisticFace(rest.positions, rig, rest.joints, people.paint, params);
  shapeFace(rest.positions, rig, people.paint, params);
  sculptRealisticHands(rest.positions, people.faces, rig, rest.joints, params);
  const whole = { positions: rest.positions, normals: computeNormals(rest.positions, people.faces) };
  const handData = measureHands(rest.positions, people.faces, rig, rest.joints);
  const apertures = eyeApertures(rest.positions, people.faces, people.paint, rest.joints, rig);
  for (const ap of apertures) {
    const jIdx = rig.joints.indexOf(ap.side > 0 ? 'left_eye' : 'right_eye');
    if (jIdx >= 0) rest.joints[jIdx] = [
      0.48 * ap.sphereCenter[0] + 0.52 * ap.apertureMid[0],
      ap.apertureMid[1] + 0.00055 * (ap.radius / 0.0144),
      ap.sphereCenter[2],
    ];
  }
  const landmarks = measureHead(rig, rest.positions, rest.joints), eye = (v) => people.paint[v * 3 + 2] > 0;
  // The head is a mesh of its own from the throat up. Beside the neck the border climbs, so that the slope of the shoulders, which in many
  // people reaches the height of the chin, belongs to the body and gets clothes.
  const neckR = person.tape.neck_girth / (2 * Math.PI), y = (v) => rest.positions[v * 3 + 1];
  const up = (v) => y(v) > landmarks.rimY + 2.5 * Math.max(0, Math.abs(rest.positions[v * 3]) - 1.05 * neckR);
  const trunk = part(people, whole, (a, b, c) => !eye(a) && !(up(a) && up(b) && up(c)));
  const face = part(people, whole, (a, b, c) => !eye(a) && up(a) && up(b) && up(c));
  const balls = part(people, whole, (a) => eye(a));
  // Garments drape over the smooth abdominal dome so shirts never stamp the navel pit, rim, outie, or linea alba.
  const garmentPositions = smoothBellyButton(rest.positions.slice());
  const garmentWhole = { positions: garmentPositions, normals: computeNormals(garmentPositions, people.faces) };
  const garmentTrunk = {
    positions: trunk.take(garmentWhole.positions, 3),
    normals: trunk.take(garmentWhole.normals, 3),
  };

  rest.normals = whole.normals;
  const curvature = computeSkinCurvature(rest.positions, whole.normals, people.faces);
  const built = buildRig(rig, rest.joints), group = new THREE.Group(), stand = new THREE.Group();
  group.name = 'character'; group.add(stand); stand.add(built.root);
  const skinColor = skinAlbedo(params.skin), meshes = {}, handBones = rig.names.map((_, i) => i).filter((i) => HANDS.includes(rig.coarse[i]));
  const ageT = smoothstep(45, 78, params.age);
  for (const [name, p] of [['body', trunk], ['head', face]]) {
    const g = geometry(p), m = createRealisticSkinMaterial(skinColor, {
      age: ageT,
      isHead: name === 'head',
      seed: params.seed,
      sex: params.sex,
      beard: params.beard,
      freckles: params.freckles,
    });
    paintBody(g, params, handBones, false);
    // Body skin uses 3D rest-space physical micro-relief in createRealisticSkinMaterial;
    // avoid stretched planar legacy bumpMap sparkles on arms, wrists, and hands.
    if (name === 'body') m.bumpScale = 0;
    meshes[name] = skinned(g, m, built.skeleton, name);
    meshes[name].userData.source = p.source;
  }
  applyBodySkinAttributes(meshes.body.geometry, handBones, {
    people,
    trunkSource: trunk.source,
    restPositions: rest.positions,
    person,
    params,
    skinColor,
    curvature,
  });
  let axillaFrames = null;
  {
    const cleftAo = glutealCleftOcclusion(rest.positions);
    const breastAo = breastCleftOcclusion(rest.positions, person);
    const navelAo = bellyButtonOcclusion(rest.positions, person);
    const toneAo = person.muscleTone > 0 && people.muscle ? muscleToneOcclusion(people.muscle, person) : null;
    const col = meshes.body.geometry.getAttribute('color');
    const sp = meshes.body.geometry.getAttribute('skinParam');
    for (let i = 0; i < trunk.source.length; i++) {
      const sv = trunk.source[i];
      const a = Math.max(cleftAo[sv], breastAo[sv] * 0.88, navelAo[sv] * 0.92, toneAo ? toneAo[sv] * 0.5 : 0);
      if (a <= 1e-4) continue;
      col.array[i * 3] *= 1 - 0.30 * a;
      col.array[i * 3 + 1] *= 1 - 0.37 * a;
      col.array[i * 3 + 2] *= 1 - 0.39 * a;
      if (sp) {
        sp.array[i * 4] = Math.min(0.95, sp.array[i * 4] + 0.16 * a);
        sp.array[i * 4 + 2] *= 1 - 0.7 * a;
      }
    }
    const { navelCoord, navelMorph } = buildBellyButtonSkinData(
      trunk.source,
      rest.positions,
      col.array,
      sp?.array ?? null,
      person,
      navelOverride,
    );
    meshes.body.geometry.setAttribute('navelCoord', new THREE.BufferAttribute(navelCoord, 4));
    meshes.body.geometry.setAttribute('navelMorph', new THREE.BufferAttribute(navelMorph, 4));
    const axData = buildAxillaSkinData(
      trunk.source,
      rest.positions,
      people.faces,
      rig,
      col.array,
      sp?.array ?? null,
      person,
      axillaOverride,
      rest.joints,
    );
    axillaFrames = axData.frames;
    meshes.body.geometry.setAttribute('axillaCoord', new THREE.BufferAttribute(axData.axillaCoord, 4));
    col.needsUpdate = true;
    if (sp) sp.needsUpdate = true;
  }
  paintHands(people, trunk, meshes.body.geometry, params, skinColor, handData);
  paintFace(people, face, meshes.head.geometry, params, skinColor, apertures, landmarks, curvature);
  syncHeadMaterialLandmarks(meshes.head.material, meshes.head.geometry);
  Object.assign(meshes, buildRealisticEyes(people, apertures, params, built.skeleton));
  meshes.brows = buildBrows(rest.positions, people.faces, people.paint, apertures, params, built.skeleton);
  meshes.lashes = buildLashes(apertures, params, built.skeleton);
  meshes.fingerNails = buildRealisticNails(rest.positions, people.faces, rig, rest.joints, params, skinColor, built.skeleton, handData);
  built.setGaze(0.035, 0.012);
  for (const m of Object.values(meshes)) stand.add(m);

  const id = new Int32Array(face.source.length + balls.source.length).fill(-1); id.fill(0, face.source.length);
  const join = (a, b) => { const out = new a.constructor(a.length + b.length); out.set(a); out.set(b, a.length); return out; };
  const host = {
    kind: params.kind, sex: params.sex, params, joints: built.joints, landmarks, skinColor,
    body: { positions: garmentTrunk.positions, normals: garmentTrunk.normals, indices: trunk.indices, ...trunk.coarse, adj: adjacency(trunk.source.length, trunk.indices), crotchY: y(rig.landmarks.crotch) },
    head: { positions: join(face.positions, balls.positions), normals: join(face.normals, balls.normals), indices: join(face.indices, balls.indices.map((i) => i + face.source.length)),
      skinIndex: join(face.coarse.skinIndex, balls.coarse.skinIndex), skinWeight: join(face.coarse.skinWeight, balls.coarse.skinWeight), rigid: { id }, scale: rest.scale },
  };
  const coords = tailorsMarks(host, neckR);
  const character = {
    params, person, group, coords, rig: stand, bones: built.bones, skeleton: built.skeleton, meshes, host, human: built, rest,
    garmentRest: garmentWhole,
    handData,
    eyeApertures: apertures,
    outfit: null,
    adornmentMeshes: [],
    detail: 'fine', hairDensity: 1, hairCards: true, lift: 0, pose: {},
    enableMotion() {}, // the soft-tissue cages belong to the earlier bodies; these get their own in a later phase
    dispose() {
      this.axillaHair?.dispose?.();
      this.adornments?.dispose?.();
      this.damages?.dispose?.();
      if (this.skinMarks?.texture && !this.skinMarks.texture.userData?.shared) {
        this.skinMarks.texture.dispose();
      }
      const maps = new Set();
      group.traverse((o) => {
        o.geometry?.dispose();
        o.customDepthMaterial?.dispose?.();
        for (const m of [].concat(o.material ?? [])) {
          for (const k of ['map', 'bumpMap', 'normalMap', 'roughnessMap', 'emissiveMap']) if (m[k]) maps.add(m[k]);
          m.dispose();
        }
      });
      maps.forEach((t) => { if (!t.userData?.shared) t.dispose(); });
      built.skeleton.dispose();
    },
  };
  character._dna = dna;
  character._trunkSource = trunk.source;
  character._axillaFrames = axillaFrames;
  character._moustacheExplicit = moustacheExplicit;
  character.beard = beardSpec;
  character.moustache = moustacheSpec;
  paintBeardSkin(people, character, beardSpec, moustacheSpec);
  character.setBeard = (nextSpec) => setBeard(people, character, nextSpec);
  character.setMoustache = (nextSpec) => setMoustache(people, character, nextSpec);
  character.setMustache = character.setMoustache;
  character.setSkinMarks = (markOpts = {}) => applySkinMarks(people, character, markOpts);
  applySkinMarks(people, character, skinMarks !== undefined ? skinMarks : (params.skinMarks ?? {}));
  character.damages = createDamageController(people, character);
  character.adornments = createAdornmentController(people, character);
  character.axillaHair = createAxillaHairController(people, character, axillaOverride);
  character.setAxillaHair = (opts) => character.axillaHair.set(opts);
  if (typeof damages === 'string') character.damages.applyPreset(damages);
  else if (damages) character.damages.add(damages);
  wear(people, character, outfit ?? generateOutfit(seed, { kind: params.kind, sex: params.sex, theme }));
  const hasExplicitAdornments = adornments != null || jewellery != null || jewelry != null || watch != null || piercings != null || style.adornments != null;
  if (hasExplicitAdornments) {
    const spec = adornments ?? style.adornments;
    if (spec != null && jewellery == null && jewelry == null && watch == null && piercings == null) {
      character.adornments.set(spec);
    } else {
      const items = [];
      if (spec != null) items.push(spec);
      if (watch != null || jewellery != null || jewelry != null || piercings != null) {
        items.push({ watch, jewellery: jewellery ?? jewelry, piercings });
      }
      character.adornments.set(items);
    }
  }
  return character;
}

/** Generate or update procedural moles and congenital birthmarks on an existing character. */
export function applySkinMarks(people, character, options = {}) {
  const prevTex = character.skinMarks?.texture && !character.skinMarks.texture.userData?.shared
    ? character.skinMarks.texture
    : null;
  const hairStyle = character.params?.hair?.style ?? '';
  const bald = /^(bald|horseshoe|receding|buzz)$/.test(hairStyle);
  const opts = options === false
    ? { enabled: false, texture: prevTex }
    : {
        dna: character._dna,
        seed: character.params?.seed ?? 1,
        skinColor: character.host?.skinColor,
        bald,
        texture: prevTex,
        ...(typeof options === 'object' && options !== null ? options : {}),
      };
  const marks = generateSkinMarks(people, character.person, character.rest.positions, opts);
  character.skinMarks = marks;
  for (const name of ['body', 'head']) {
    const mat = character.meshes[name]?.material;
    const u = mat?.userData?.uniforms;
    if (u?.uSkinMarkTex) u.uSkinMarkTex.value = marks.texture;
    if (u?.uSkinMarkMoles) u.uSkinMarkMoles.value = marks.tslMoleCount ?? 0;
    if (u?.uSkinMarkBirths) u.uSkinMarkBirths.value = marks.tslBirthCount ?? 0;
    if (mat?.userData?.cg) {
      if (marks.tslBuf instanceof Float32Array) {
        if (mat.userData.cg.skinMarkBuf instanceof Float32Array && mat.userData.cg.skinMarkBuf.length === marks.tslBuf.length) {
          mat.userData.cg.skinMarkBuf.set(marks.tslBuf);
        } else {
          mat.userData.cg.skinMarkBuf = marks.tslBuf;
        }
      }
    }
  }
  return marks;
}

export {
  BIRTHMARK_KINDS,
  MOLE_KINDS,
  SKIN_MARK_REGIONS,
  evalSkinMarkAt,
  generateSkinMarks,
  projectSkinMarks,
};

/** Where the wardrobe measures this body: as it does itself, except for the neck, which it takes to be a free-standing tube. */
function tailorsMarks(host, neckR) {
  const c = bodyCoords(host), P = host.body.positions, { chinY, H } = host.landmarks, throat = chinY - 0.23 * H;
  let front = -Infinity;
  for (let i = 0; i < P.length; i += 3) if (Math.abs(P[i]) < 0.012 && Math.abs(P[i + 1] - throat) < 0.006) front = Math.max(front, P[i + 2]);
  const neckZ = front - neckR;
  // skin under the chin, which stands out as far as a collar does: no collar goes there
  const chin = c.arm.map((_, i) => +(P[i * 3 + 2] > neckZ && P[i * 3 + 1] > chinY - 0.2 * H && Math.abs(P[i * 3]) < 1.3 * neckR));
  return Object.assign(c, { neckR, neckZ, chin, collarY: chinY - 0.125 * H - 0.024 * c.s });
}

/** Change clothes. */
export function wear(people, character, outfit) {
  character.outfit = outfit;
  const { host, coords: c } = character, none = (g) => !g || g.type === 'none';
  // Only a turtleneck ends at the throat. Every other collar is drawn around the neck and may climb the shoulders; the skin under the
  // chin is passed off as a far part of an arm, which no top covers.
  host._coords = outfit.top?.type === 'turtleneck' ? c : { ...c, rimY: c.rimY + 0.1, arm: c.arm.map((w, i) => (c.chin[i] ? 1 : w)), armT: c.armT.map((t, i) => (c.chin[i] ? 9 : t)) };
  // The wardrobe's briefs are cut for narrower hips. Longer legs and a higher waist make them shorts that cover everyone.
  if (none(outfit.top) && none(outfit.bottom)) Object.assign(host._coords, { legT: c.legT.map((t) => (t < 0 ? t : Math.max(0, t - 0.22))), yT: (t) => c.yT(t) + (t < 0.2 ? 0.045 * c.s : 0) });
  const useCustomHair = (!outfit.hat || !outfit.hat.type || outfit.hat.type === 'none') && !outfit.top?.hoodUp;
  const prevCards = character.hairCards;
  const savedBeard = character.params.beard;
  if (useCustomHair) {
    character.hairCards = false;
    character.skipDressHair = true;
  }
  character.params.beard = 'none';
  dress(character, outfit);
  character.params.beard = savedBeard;
  character.hairCards = prevCards;
  character.skipDressHair = false;

  let scalpMeshes = character.hairMeshes || [];
  if (useCustomHair) {
    const realisticHair = buildRealisticHair(character);
    if (realisticHair) {
      for (const old of scalpMeshes) {
        old.removeFromParent();
        old.geometry?.dispose();
        old.customDepthMaterial?.dispose?.();
        old.material?.dispose?.();
      }
      for (const m of realisticHair) character.rig.add(m);
      scalpMeshes = realisticHair;
    }
  }
  const realisticBeard = character.host.kind === 'robot' ? [] : buildRealisticBeard(people, character, character.beard, character.moustache);
  for (const m of realisticBeard) character.rig.add(m);
  character.hairMeshes = [...scalpMeshes, ...realisticBeard];
  const find = (name) => character.garments.find((m) => m.name === name), skirted = TOPS[outfit.top?.type]?.skirt, hips = c.yT(0.12), { rig } = people;
  for (const m of character.garments) if (!m.userData.tailored && (m.name === 'skirt' || m.name === 'apron' || (m.name === 'top' && skirted))) hangSkirt(rig, character.rest.positions, m.geometry, hips);
  if (BOTTOMS[outfit.bottom?.type]?.radial && find('top') && !skirted && TUCKED.includes(outfit.top.type)) tuckIn(rig, character.garmentRest ?? character.rest, find('top').geometry, c.yT(BOTTOMS[outfit.bottom.type].waist), c.s);
  for (const m of character.garments) { followSkin(rig, character.rest.positions, m.geometry, m.geometry.userData.knots?.first); if (m.userData.tailored) evenBones(m.geometry); } // of tailored cloth only its knots: evenBones takes the rest along
  character.axillaHair?.updateClothing?.(outfit);
  if (outfit && ('adornments' in outfit || 'jewellery' in outfit || 'jewelry' in outfit || 'watch' in outfit || 'piercings' in outfit)) {
    const oSpec = outfit.adornments;
    const oGroup = ('watch' in outfit || 'jewellery' in outfit || 'jewelry' in outfit || 'piercings' in outfit)
      ? { watch: outfit.watch, jewellery: outfit.jewellery ?? outfit.jewelry, piercings: outfit.piercings }
      : null;
    character.adornments?.set(oSpec && oGroup ? [oSpec, oGroup] : (oSpec ?? oGroup));
  } else {
    character.adornments?.refit?.();
  }
  character._syncLastExpression?.();
}

function rebuildFacialHair(people, character) {
  paintBeardSkin(people, character, character.beard, character.moustache);
  const keepScalp = [];
  for (const old of character.hairMeshes || []) {
    if (old?.userData?.isBeard || /^beard/.test(old.name)) {
      old.removeFromParent();
      old.geometry?.dispose();
      old.customDepthMaterial?.dispose?.();
      old.material?.dispose?.();
    } else {
      keepScalp.push(old);
    }
  }
  const built = character.host.kind === 'robot' ? [] : buildRealisticBeard(people, character, character.beard, character.moustache);
  for (const m of built) character.rig.add(m);
  character.hairMeshes = [...keepScalp, ...built];
  character._syncLastExpression?.();
}

/** Update or remove a character's beard style, dermal follicle shadow, and 3D strand meshes live. */
export function setBeard(people, character, nextSpec) {
  const spec = normalizeBeard(nextSpec, character.params);
  const objSpecifiesMoustache = Boolean(nextSpec && typeof nextSpec === 'object' && ('moustache' in nextSpec || 'mustache' in nextSpec));
  if (objSpecifiesMoustache) {
    character._moustacheExplicit = true;
    character.moustache = spec.moustacheConfig;
  } else if (!character._moustacheExplicit || !character.moustache) {
    character.moustache = spec.moustacheConfig;
  } else {
    spec.moustacheConfig = character.moustache;
  }
  character.beard = spec;
  character.params.beard = spec.style;
  character.params.beardConfig = spec;
  character.params.moustache = character.moustache.style;
  character.params.moustacheConfig = character.moustache;
  rebuildFacialHair(people, character);
  return spec;
}

/** Update or remove a character's moustache independently (supports beardstaches & standalone styles). */
export function setMoustache(people, character, nextSpec) {
  let mSpec;
  if (nextSpec === undefined || nextSpec === null) {
    character._moustacheExplicit = false;
    mSpec = normalizeMoustache(undefined, character.beard, character.params);
  } else {
    character._moustacheExplicit = true;
    mSpec = normalizeMoustache(nextSpec, character.beard, character.params);
  }
  character.moustache = mSpec;
  if (character.beard && typeof character.beard === 'object') {
    character.beard.moustacheConfig = mSpec;
    character.beard.moustache = mSpec.enabled ? Math.min(1.5, Math.max(0, mSpec.density)) : 0;
  }
  character.params.moustache = mSpec.style;
  character.params.moustacheConfig = mSpec;
  rebuildFacialHair(people, character);
  return mSpec;
}

export const setMustache = setMoustache;
const TUCKED = ['tee', 'polo', 'tank', 'shirt', 'blouse', 'longsleeve']; // tops the wardrobe tucks into trousers

// ---------------------------------------------------------------------------
// Motion
// ---------------------------------------------------------------------------

const RAD = 180 / Math.PI, _dir = new THREE.Vector3(), _shin = new THREE.Vector3(), _bend = new THREE.Quaternion(), X = new THREE.Vector3(1, 0, 0);

/** Hip and knee flexion in degrees, from the bones. `shin`, `thigh`: directions of the leg at rest. */
export function legFlexion(character, side) {
  const { bones, joints: J } = character.human, id = (n) => BONE[`Bip01_${side}_${n}`], along = (v, a, b) => v.fromArray(J[id(b)]).sub(_v.fromArray(J[id(a)])).normalize();
  const thigh = bones[id('Thigh')], calf = bones[id('Calf')];
  along(_dir, 'Thigh', 'Calf').applyQuaternion(thigh.quaternion);
  along(_shin, 'Calf', 'Foot').applyQuaternion(calf.quaternion).applyQuaternion(thigh.quaternion);
  return { hip: _dir.z > 0 ? Math.acos(THREE.MathUtils.clamp(-_dir.y, -1, 1)) * RAD : 0, knee: _dir.angleTo(_shin) * RAD, calf };
}
const _v = new THREE.Vector3();
/** A raised leg cannot stay straight past what the hamstrings allow: bend its knee. A leg that carries weight is left to the motion. */
function guardHamstrings(character, rig, limits) {
  rig.limbs?.forEach((limb, i) => {
    if (limb.footLoad > 0) return;
    const { hip, knee, calf } = legFlexion(character, (limb.side ?? (i ? -1 : 1)) > 0 ? 'L' : 'R');
    if (hip > hipFlexionLimit(knee, limits)) calf.quaternion.premultiply(_bend.setFromAxisAngle(X, Math.max(0, kneeForHip(Math.min(hip, limits.hip.flex), limits) - knee) / RAD));
  });
}

/** Let a rig made for the earlier characters drive this one. Returns the same `update()` as `bindCharacterToDanceRig`. */
export function bindHuman(character, parent, rig, { jointLimits = true, ...options } = {}) {
  const own = personLimits(character.person);
  let limits = null;
  // the arms are kept out of the body here, not by the binder, which guesses the body from the width of the shoulders
  const table = (v) => { limits = v === true ? own : v || null; return limits ? { ...limits, body: null } : false; };
  // The binder tilts the old woman's feet flat, as she was sculpted on tiptoe. Everyone here stands flat, so both sexes take the other path.
  // It also lifts the whole body when a shoe goes through the floor, once it finds shoes; footing.js corrects each leg by itself instead.
  const flat = Object.create(character, { params: { value: { ...character.params, sex: 'male' } }, garments: { value: [] } });
  const pose = bindCharacterToDanceRig(flat, parent, rig, { ...options, jointLimits: table(jointLimits) });
  const volume = createArmClearance(character, pose.scaleFactor);
  const footing = createFooting(character, parent, rig, pose.scaleFactor);
  const update = () => {
    pose();
    if (limits) guardHamstrings(character, rig, limits);
    footing();
    if (limits?.body) { character.group.updateMatrixWorld(true); volume.clear(parent, limits); }
    character.human.solve();
  };
  Object.assign(update, { character, limits: own, scaleFactor: pose.scaleFactor, bodyVolume: volume, getBone: pose.getBone, setJointLimits: (v) => pose.setJointLimits(table(v)) });
  rig.userData.syncAvatar = update;
  rig.userData.character = character;
  return update;
}

/** Drop-in for `createUnifiedActor`, built at once. Rig metres: `actor.root.scale.setScalar(1 / actor.scaleFactor)` gives true size. */
export function createHuman(people, { parent = null, jointLimits = true, onReady = null, ...who } = {}) {
  const character = buildHuman(people, who), root = new THREE.Group();
  parent?.add(root);
  const rig = makeCharacter(root, character.params.sex);
  rig.userData = { ...rig.userData, isRobot: false };
  const update = bindHuman(character, root, rig, { jointLimits });
  root.updateMatrixWorld(true);
  update();
  const actor = { root, rig, character, ready: Promise.resolve(character), limits: update.limits, scaleFactor: update.scaleFactor,
    sync() { root.updateWorldMatrix(true, true); update(); }, getBone: update.getBone, setJointLimits: update.setJointLimits,
    dispose() { root.removeFromParent(); character.dispose(); } };
  onReady?.(actor, character);
  return actor;
}
