// Interactive macro inspection lab for realistic axilla hair on `human-body`.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { HAIR_COLORS, SKIN_TONES } from '../src/vendor/params.js';
import {
  AXILLA_APEX_LEFT,
  AXILLA_APEX_RIGHT,
  AXILLA_HAIR_STYLES,
  createHuman,
  loadHumans,
  wear,
} from '../src/character.js';
import { bendCharacter, loadCorrectives } from '../src/correctives.js';
import { poseIdle } from '../src/motion.js';

const $ = (id) => document.getElementById(id);
const DEG = Math.PI / 180;
const query = new URLSearchParams(location.search);

const TONE_LABELS = [
  'Fair ivory',
  'Light peach',
  'Warm sand',
  'Light olive',
  'Golden tan',
  'Rich caramel',
  'Warm umber',
  'Deep mahogany',
  'Deep ebony',
  'Obsidian',
];

const OUTFITS = {
  bare: { top: { type: 'none' }, bottom: { type: 'shorts', color: '#333b44' }, shoes: { type: 'none' } },
  tank: { top: { type: 'tank', color: '#2b333d' }, bottom: { type: 'shorts', color: '#333b44' }, shoes: { type: 'none' } },
  tee: { top: { type: 'tee', color: '#45544d' }, bottom: { type: 'shorts', color: '#333b44' }, shoes: { type: 'none' } },
};

const state = {
  sex: query.get('sex') === 'female' ? 'female' : 'male',
  seed: +(query.get('seed') ?? 17),
  age: +(query.get('age') ?? 30),
  toneIdx: +(query.get('tone') ?? 2),
  hairKey: query.get('hair') ?? 'darkbrown',
  style: AXILLA_HAIR_STYLES.includes(query.get('style')) ? query.get('style') : 'natural',
  build: query.get('build') === 'athletic' ? 'athletic' : 'average',
  clothing: OUTFITS[query.get('clothing')] ? query.get('clothing') : 'tank',
  elevation: +(query.get('elevation') ?? 132),
  custom: null,
};

const renderer = new THREE.WebGLRenderer({ canvas: $('view'), antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.06;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x181d22);
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.56;

scene.add(new THREE.HemisphereLight(0xe4edf8, 0x3b3530, 0.9));
const key = new THREE.DirectionalLight(0xfff4e6, 2.3);
key.position.set(2.2, 2.8, 3.0);
key.castShadow = true;
key.shadow.mapSize.set(2048, 2048);
key.shadow.bias = -0.0002;
key.shadow.normalBias = 0.006;
Object.assign(key.shadow.camera, { left: -1.8, right: 1.8, top: 2.2, bottom: -0.4, near: 0.5, far: 10 });
const fill = new THREE.DirectionalLight(0xc2d8f2, 1.05);
fill.position.set(-2.5, 1.6, 2.4);
const rim = new THREE.DirectionalLight(0xf6efe6, 1.15);
rim.position.set(-0.8, 2.2, -3.0);
const lowFill = new THREE.DirectionalLight(0xe6dfd6, 0.85);
lowFill.position.set(0.8, 0.3, 2.2);
scene.add(key, fill, rim, lowFill);

const floor = new THREE.Mesh(
  new THREE.CircleGeometry(1.4, 64),
  new THREE.MeshStandardMaterial({ color: 0x262c32, roughness: 0.92 }),
);
floor.rotation.x = -Math.PI / 2;
floor.receiveShadow = true;
scene.add(floor);

const camera = new THREE.PerspectiveCamera(26, 1, 0.02, 25);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = false;
controls.minDistance = 0.08;
controls.maxDistance = 6.0;

let people = null;
let learned = null;
let actor = null;
let bend = null;
let baseArmQ = { L: null, R: null, LClav: null, RClav: null };

function populateSelects() {
  $('style').innerHTML = AXILLA_HAIR_STYLES.map((s) => `<option value="${s}">${s[0].toUpperCase() + s.slice(1)}</option>`).join('');
  $('style').value = state.style;

  $('tone').innerHTML = SKIN_TONES.map((hex, i) => `<option value="${i}">${TONE_LABELS[i] ?? `Tone ${i + 1}`} (${hex})</option>`).join('');
  $('tone').value = String(state.toneIdx);

  $('hair-color').innerHTML = Object.entries(HAIR_COLORS).map(([k, hex]) => `<option value="${k}">${k[0].toUpperCase() + k.slice(1)} (${hex})</option>`).join('');
  $('hair-color').value = state.hairKey;
  $('clothing').value = state.clothing;
  $('build').value = state.build;
  $('build').disabled = state.sex === 'female';
  $('elevation').value = String(state.elevation);
  $('elevation-out').textContent = `${state.elevation}°`;
  $('age').value = String(state.age);
  $('age-out').textContent = String(state.age);
}

function syncSlidersFromConfig(cfg) {
  if (!cfg) return;
  $('style').value = cfg.style;
  $('density').value = cfg.density.toFixed(2);
  $('density-out').textContent = cfg.density.toFixed(2);
  const mm = Math.round(cfg.length * 1000);
  $('length').value = String(mm);
  $('length-out').textContent = `${mm} mm`;
  $('curl').value = cfg.curl.toFixed(2);
  $('curl-out').textContent = cfg.curl.toFixed(2);
  const um = Math.round(cfg.thickness * 1e6);
  $('thickness').value = String(um);
  $('thickness-out').textContent = `${um} µm`;
  $('spread').value = cfg.spread.toFixed(2);
  $('spread-out').textContent = cfg.spread.toFixed(2);
  $('follicle-shadow').value = cfg.follicleShadow.toFixed(2);
  $('follicle-shadow-out').textContent = cfg.follicleShadow.toFixed(2);
}

function updateFacts() {
  if (!actor) return;
  const ah = actor.character.axillaHair;
  const cfg = ah?.config;
  const vis = ah?.mesh ? (ah.mesh.visible ? 'Visible' : 'Occluded') : 'Skin only';
  $('facts').innerHTML = [
    ['Style', cfg?.style ?? 'none'],
    ['Strands', ah?.strandCount ?? 0],
    ['Status', vis],
  ].map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join('');
}

const _q = new THREE.Quaternion();
const _z = new THREE.Vector3(0, 0, 1);

let stale = true; // nothing moves by itself here, so it is only drawn again when something has changed
controls.addEventListener('change', () => { stale = true; });

function applyPose() {
  stale = true;
  if (!actor) return;
  const c = actor.character;
  const byName = c.human.byName;
  // Rest pose has arms abducted ~45 deg from vertical. Slider 0 deg = arms down, 145 deg = overhead.
  const deltaDeg = state.elevation - 45;
  const clavDeg = Math.max(0, (state.elevation - 45) * 0.22);
  byName.Bip01_L_UpperArm.quaternion.copy(baseArmQ.L).premultiply(_q.setFromAxisAngle(_z, deltaDeg * DEG));
  byName.Bip01_R_UpperArm.quaternion.copy(baseArmQ.R).premultiply(_q.setFromAxisAngle(_z, -deltaDeg * DEG));
  byName.Bip01_L_Clavicle.quaternion.copy(baseArmQ.LClav).premultiply(_q.setFromAxisAngle(_z, clavDeg * DEG));
  byName.Bip01_R_Clavicle.quaternion.copy(baseArmQ.RClav).premultiply(_q.setFromAxisAngle(_z, -clavDeg * DEG));
  c.human.solve();
  actor.root.updateMatrixWorld(true);
  bend?.update({ rounds: 2 });
}

function getWorldApex(side) {
  if (!actor) return new THREE.Vector3(side === 'left' ? 0.2 : -0.2, 1.35, 0);
  const v = side === 'left' ? AXILLA_APEX_LEFT : AXILLA_APEX_RIGHT;
  const moved = bend?.core?.moved ?? actor.character.rest.positions;
  const e = actor.character.human.root.matrixWorld.elements;
  const x = moved[v * 3], y = moved[v * 3 + 1], z = moved[v * 3 + 2];
  return new THREE.Vector3(
    e[0] * x + e[4] * y + e[8] * z + e[12],
    e[1] * x + e[5] * y + e[9] * z + e[13],
    e[2] * x + e[6] * y + e[10] * z + e[14],
  );
}

function focus(mode = 'both') {
  if (!actor) return;
  const pL = getWorldApex('left');
  const pR = getWorldApex('right');
  const mid = pL.clone().add(pR).multiplyScalar(0.5);
  if (mode === 'left') {
    controls.target.copy(pL).add(new THREE.Vector3(0.005, -0.010, 0));
    camera.position.copy(controls.target).add(new THREE.Vector3(0.13, -0.11, 0.34));
  } else if (mode === 'right') {
    controls.target.copy(pR).add(new THREE.Vector3(-0.005, -0.010, 0));
    camera.position.copy(controls.target).add(new THREE.Vector3(-0.13, -0.11, 0.34));
  } else if (mode === 'threeq') {
    controls.target.copy(mid).add(new THREE.Vector3(0, -0.05, 0));
    camera.position.copy(controls.target).add(new THREE.Vector3(1.05, 0.14, 1.55));
  } else {
    controls.target.copy(mid).add(new THREE.Vector3(0, -0.02, 0));
    camera.position.copy(controls.target).add(new THREE.Vector3(0.04, -0.02, 1.65));
  }
  controls.update();
}

function rebuildActor({ keepView = false } = {}) {
  if (!people || !learned) return;
  if (actor) {
    actor.dispose();
    actor = null;
    bend = null;
  }
  const hairColor = HAIR_COLORS[state.hairKey] ?? HAIR_COLORS.darkbrown;
  const axillaOpts = state.custom ? { ...state.custom, style: state.style } : { style: state.style };
  actor = createHuman(people, {
    parent: scene,
    seed: state.seed,
    kind: state.sex === 'female' ? 'woman' : 'man',
    sex: state.sex,
    age: state.age,
    ...(state.sex === 'male' && state.build === 'athletic' ? { build: 'athletic' } : { bmi: state.sex === 'female' ? 21.8 : 23.8 }),
    params: {
      skin: SKIN_TONES[state.toneIdx] ?? SKIN_TONES[2],
      hair: { style: state.sex === 'female' ? 'ponytail' : 'crop', color: hairColor },
    },
    axillaHair: axillaOpts,
    outfit: OUTFITS[state.clothing] ?? OUTFITS.tank,
  });
  actor.root.scale.setScalar(1 / actor.scaleFactor);
  actor.root.traverse((o) => {
    if (o.isMesh && !/^(axillaHair|brows|lashes|eyes|cornea|eyeCornea|eyeLidShadow|eyeMeniscus|eyeCaruncle|fingerNails)$/.test(o.name)) {
      o.castShadow = true;
      o.receiveShadow = true;
    }
  });
  // Put the character into a natural standing idle pose before capturing rest arm/clavicle orientations
  poseIdle(actor, 0);
  const byName = actor.character.human.byName;
  baseArmQ = {
    L: byName.Bip01_L_UpperArm.quaternion.clone(),
    R: byName.Bip01_R_UpperArm.quaternion.clone(),
    LClav: byName.Bip01_L_Clavicle.quaternion.clone(),
    RClav: byName.Bip01_R_Clavicle.quaternion.clone(),
  };
  bend = bendCharacter(people, learned, actor.character);
  applyPose();
  syncSlidersFromConfig(actor.character.axillaHair.config);
  updateFacts();
  if (!keepView) focus(query.get('focus') ?? 'both');
}

function applyCustomAxilla(partial) {
  if (!actor) return;
  const next = { ...(state.custom ?? {}), ...partial };
  state.custom = next;
  if (partial.style) state.style = partial.style;
  const cfg = actor.character.setAxillaHair(next);
  syncSlidersFromConfig(cfg);
  applyPose();
  updateFacts();
}

function resize() {
  const { clientWidth: w, clientHeight: h } = renderer.domElement.parentElement;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  stale = true;
}

try {
  [people, learned] = await Promise.all([loadHumans(), loadCorrectives()]);
  populateSelects();
  for (const s of ['female', 'male']) $(s).setAttribute('aria-pressed', s === state.sex);
  resize();
  rebuildActor();
  addEventListener('resize', resize);

  const setSex = (sex) => {
    state.sex = sex;
    state.custom = null;
    $('build').disabled = sex === 'female';
    for (const s of ['female', 'male']) $(s).setAttribute('aria-pressed', s === sex);
    rebuildActor({ keepView: true });
    focus('left');
  };
  $('female').onclick = () => setSex('female');
  $('male').onclick = () => setSex('male');
  $('random').onclick = () => {
    state.seed = ((state.seed * 1664525 + 1013904223) >>> 0) % 10000 + 1;
    state.custom = null;
    rebuildActor({ keepView: true });
  };
  $('style').onchange = (e) => {
    state.style = e.target.value;
    state.custom = null;
    const cfg = actor.character.setAxillaHair({ style: state.style });
    syncSlidersFromConfig(cfg);
    applyPose();
    updateFacts();
  };
  $('build').onchange = (e) => {
    state.build = e.target.value;
    rebuildActor({ keepView: true });
  };
  $('clothing').onchange = (e) => {
    state.clothing = e.target.value;
    wear(people, actor.character, OUTFITS[state.clothing] ?? OUTFITS.tank);
    applyPose();
    updateFacts();
  };
  $('elevation').oninput = (e) => {
    state.elevation = +e.target.value;
    $('elevation-out').textContent = `${state.elevation}°`;
    applyPose();
  };
  $('age').oninput = (e) => {
    state.age = +e.target.value;
    $('age-out').textContent = String(state.age);
    state.custom = null;
    rebuildActor({ keepView: true });
  };
  $('tone').onchange = (e) => {
    state.toneIdx = +e.target.value;
    rebuildActor({ keepView: true });
  };
  $('hair-color').onchange = (e) => {
    state.hairKey = e.target.value;
    rebuildActor({ keepView: true });
  };
  $('density').oninput = (e) => applyCustomAxilla({ density: +e.target.value });
  $('length').oninput = (e) => applyCustomAxilla({ length: +e.target.value / 1000 });
  $('curl').oninput = (e) => applyCustomAxilla({ curl: +e.target.value });
  $('thickness').oninput = (e) => applyCustomAxilla({ thickness: +e.target.value / 1e6 });
  $('spread').oninput = (e) => applyCustomAxilla({ spread: +e.target.value });
  $('follicle-shadow').oninput = (e) => applyCustomAxilla({ follicleShadow: +e.target.value });

  for (const b of document.querySelectorAll('[data-focus]')) {
    b.onclick = () => focus(b.dataset.focus);
  }

  renderer.setAnimationLoop(() => {
    controls.update();
    if (!stale) return;
    stale = false;
    renderer.render(scene, camera);
  });
  $('status').textContent = '';
} catch (err) {
  $('status').textContent = `Could not load axilla lab: ${err.message}`;
  console.error(err);
}

Object.assign(window, {
  axillaLab: {
    state,
    focus,
    setElevation(deg) { state.elevation = deg; $('elevation').value = String(deg); $('elevation-out').textContent = `${deg}°`; applyPose(); },
    setStyle(style) { state.style = style; state.custom = null; const cfg = actor.character.setAxillaHair({ style }); syncSlidersFromConfig(cfg); applyPose(); updateFacts(); },
    setClothing(c) { state.clothing = c; $('clothing').value = c; wear(people, actor.character, OUTFITS[c] ?? OUTFITS.tank); applyPose(); updateFacts(); },
    setBuild(build) { state.build = build; $('build').value = build; rebuildActor({ keepView: true }); },
    setSex(sex) { state.sex = sex; state.custom = null; $('build').disabled = sex === 'female'; for (const s of ['female', 'male']) $(s).setAttribute('aria-pressed', s === sex); rebuildActor({ keepView: true }); focus('left'); },
    setTone(idx) { state.toneIdx = idx; $('tone').value = String(idx); rebuildActor({ keepView: true }); },
    setHair(key) { state.hairKey = key; $('hair-color').value = key; rebuildActor({ keepView: true }); },
    setAge(age) { state.age = age; $('age').value = String(age); $('age-out').textContent = String(age); state.custom = null; rebuildActor({ keepView: true }); },
    get actor() { return actor; },
    get bend() { return bend; },
    renderNow() { renderer.render(scene, camera); },
  },
});
