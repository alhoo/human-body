// Interactive macro look-dev & clinical verification lab for hyper-realistic skin damages on `human-body`.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { SKIN_TONES } from '../src/vendor/params.js';
import { createGait, loadGait } from '../src/gait.js';
import { createMotionClip, loadDanceClip, poseDanceProcedural, poseIdle } from '../src/motion.js';
import {
  DAMAGE_PRESETS,
  DAMAGE_REGIONS,
  DAMAGE_TYPES,
  createHuman,
  loadHumans,
  wear,
} from '../src/character.js';
import { steadyDraw } from './steadyDraw.js';

const $ = (id) => document.getElementById(id);
const query = new URLSearchParams(location.search);

const BARE = { top: { type: 'none' }, bottom: { type: 'none' }, shoes: { type: 'none' }, underwear: '#2f454c' };
const CLOTHED = {
  woman: { top: { type: 'tank', color: '#cfc4b4' }, bottom: { type: 'shorts', color: '#334860' }, shoes: { type: 'sneakers', color: '#eae6de', sole: '#f3f0e8' } },
  man: { top: { type: 'tee', color: '#5c6e65' }, bottom: { type: 'shorts', color: '#36393f' }, shoes: { type: 'sneakers', color: '#2f3339', sole: '#e8e4da' } },
};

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
];

const state = {
  sex: query.get('sex') === 'male' ? 'male' : 'female',
  seed: +(query.get('seed') ?? 55),
  age: +(query.get('age') ?? 30),
  bmi: +(query.get('bmi') ?? 22.5),
  toneIndex: query.get('tone') != null ? +query.get('tone') : 2,
  preset: query.get('preset') ?? 'showcase_all',
  tool: query.get('tool') ?? 'flesh_wound',
  region: query.get('region') ?? 'left_forearm',
  severity: +(query.get('severity') ?? 0.88),
  scale: +(query.get('scale') ?? 1.0),
  stage: +(query.get('stage') ?? 0.12),
  tracks: +(query.get('tracks') ?? 2),
  mode: query.get('mode') ?? 'rest',
  focus: query.get('focus') ?? 'full',
  clothes: query.get('clothes') === '1',
  time: 0,
  distance: 0,
};

const canvas = $('view');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.04;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;

const dark = matchMedia('(prefers-color-scheme: dark)').matches;
const scene = new THREE.Scene();
scene.background = new THREE.Color(dark ? 0x1e2425 : 0xdde1df);

const camera = new THREE.PerspectiveCamera(24, 1, 0.04, 30);
const draw = steadyDraw(renderer, scene, camera, $('status'));
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.minDistance = 0.14;
controls.maxDistance = 8.0;
controls.maxPolarAngle = Math.PI * 0.62;

// Studio softbox PMREM environment so wet blood, serous plasma, corneas, and taut wheals catch realistic highlights
{
  const studio = new THREE.Scene();
  studio.add(new THREE.Mesh(
    new THREE.SphereGeometry(16, 24, 12),
    new THREE.MeshBasicMaterial({ color: new THREE.Color(0.08, 0.09, 0.11), side: THREE.BackSide }),
  ));
  for (const [x, y, z, w, h, col] of [
    [-3.6, 3.2, 4.8, 4.2, 5.4, [20, 19, 17.5]],
    [5.2, 2.4, 2.8, 3.0, 5.2, [2.2, 2.6, 3.2]],
    [-1.8, 4.8, -5.2, 4.8, 3.6, [3.0, 3.6, 4.5]],
  ]) {
    const card = new THREE.Mesh(
      new THREE.PlaneGeometry(w, h),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(...col), side: THREE.DoubleSide }),
    );
    card.position.set(x, y, z);
    card.lookAt(0, 1.1, 0);
    studio.add(card);
  }
  scene.environment = new THREE.PMREMGenerator(renderer).fromScene(studio, 0.015).texture;
  scene.environmentIntensity = 0.30;
}

scene.add(new THREE.HemisphereLight(0xf3f6ff, 0x8b8175, 0.95));
const keyLight = new THREE.DirectionalLight(0xfff3e6, 2.65);
keyLight.position.set(-2.6, 3.1, 2.9);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(4096, 4096);
Object.assign(keyLight.shadow.camera, { left: -1.6, right: 1.6, top: 2.1, bottom: -0.2, near: 0.5, far: 9 });
keyLight.shadow.radius = 2.8;
keyLight.shadow.bias = -0.00025;
keyLight.shadow.normalBias = 0.006;
scene.add(keyLight, keyLight.target);

function updateShadowFrustum(macro) {
  if (macro) {
    keyLight.target.position.copy(controls.target);
    keyLight.position.copy(controls.target).add(new THREE.Vector3(-2.6, 3.1, 2.9));
    Object.assign(keyLight.shadow.camera, { left: -0.45, right: 0.45, top: 0.45, bottom: -0.45, near: 0.5, far: 9 });
  } else {
    keyLight.target.position.set(0, 0, 0);
    keyLight.position.set(-2.6, 3.1, 2.9);
    Object.assign(keyLight.shadow.camera, { left: -1.6, right: 1.6, top: 2.1, bottom: -0.2, near: 0.5, far: 9 });
  }
  keyLight.target.updateMatrixWorld();
  keyLight.shadow.camera.updateProjectionMatrix();
}

const fillLight = new THREE.DirectionalLight(0xc8daf4, 0.68);
fillLight.position.set(2.8, 1.9, 2.2);
const rimLight = new THREE.DirectionalLight(0xd4e5ff, 1.05);
rimLight.position.set(-1.6, 2.7, -3.1);
scene.add(fillLight, rimLight);

const floor = new THREE.Mesh(
  new THREE.CircleGeometry(1.4, 64),
  new THREE.MeshStandardMaterial({ color: dark ? 0x2d3536 : 0xc5cbc8, roughness: 0.92 }),
);
floor.rotation.x = -Math.PI / 2;
floor.receiveShadow = true;
scene.add(floor);

let people = null;
let gaitData = null;
let actor = null;
let walkCycle = null;
const clipData = {};
const clipPending = {};
let clipPlayers = {};
let clipActor = null;
function syncClipPlayers() {
  if (clipActor !== actor) {
    clipPlayers = {};
    clipActor = actor;
  }
  if (!actor) return;
  for (const [k, d] of Object.entries(clipData)) {
    if (!clipPlayers[k]) clipPlayers[k] = createMotionClip(d, actor);
  }
}
async function ensureClip(name) {
  if (clipData[name]) { syncClipPlayers(); return; }
  if (clipPending[name]) return clipPending[name];
  clipPending[name] = loadDanceClip(name).then((d) => {
    clipData[name] = d;
    syncClipPlayers();
  }).catch((err) => console.error(err));
  return clipPending[name];
}
const stageSpot = new THREE.Group();
scene.add(stageSpot);

function currentKind() {
  return state.sex === 'male' ? 'man' : 'woman';
}

function currentOutfit() {
  return state.clothes ? structuredClone(CLOTHED[currentKind()]) : BARE;
}

function populateSelects() {
  $('tone').innerHTML = SKIN_TONES.map((hex, i) => (
    `<option value="${i}">${TONE_LABELS[i] ?? `Tone ${i + 1}`} (${hex})</option>`
  )).join('');
  $('tone').value = String(Math.min(SKIN_TONES.length - 1, Math.max(0, state.toneIndex)));

  $('preset').innerHTML = [
    ...Object.entries(DAMAGE_PRESETS).map(([k, v]) => `<option value="${k}">${v.label}</option>`),
    '<option value="none">Clean (no damages)</option>',
  ].join('');
  $('preset').value = DAMAGE_PRESETS[state.preset] ? state.preset : 'none';

  $('tool').innerHTML = Object.values(DAMAGE_TYPES)
    .map((t) => `<option value="${t.key}">${t.label}</option>`)
    .join('');
  $('tool').value = state.tool;

  $('region').innerHTML = Object.keys(DAMAGE_REGIONS)
    .map((k) => `<option value="${k}">${k.replaceAll('_', ' ')}</option>`)
    .join('');
  $('region').value = DAMAGE_REGIONS[state.region] ? state.region : 'left_forearm';
}

function updateOutputs() {
  $('severity').value = state.severity;
  $('severity-out').textContent = state.severity.toFixed(2);
  $('scale').value = state.scale;
  $('scale-out').textContent = `${state.scale.toFixed(2)}×`;
  $('stage').value = state.stage;
  $('stage-out').textContent = state.stage.toFixed(2);
  $('tracks').value = state.tracks;
  $('tracks-out').textContent = String(state.tracks);
  $('female').setAttribute('aria-pressed', state.sex === 'female');
  $('male').setAttribute('aria-pressed', state.sex === 'male');
  $('clothes').checked = state.clothes;
  for (const b of document.querySelectorAll('[data-mode]')) {
    b.setAttribute('aria-pressed', b.dataset.mode === state.mode);
  }
}

function renderLesionTable() {
  if (!actor) return;
  const list = actor.character.damages.list();
  $('count').textContent = String(list.length);
  if (!list.length) {
    $('lesions').innerHTML = '<tr><td colspan="4" class="quiet">No active lesions — click on skin or choose a preset.</td></tr>';
    return;
  }
  $('lesions').innerHTML = '<thead><tr><th>Type</th><th>Region / Tissue</th><th>Stage</th><th></th></tr></thead><tbody>'
    + list.map((l, idx) => {
      const tissueTag = l.exposedTissue?.label ? ` <span class="quiet note-small">(${l.exposedTissue.label})</span>` : '';
      return `<tr data-focus-idx="${idx}" class="row-link">`
        + `<td>${DAMAGE_TYPES[l.type]?.label ?? l.type}</td>`
        + `<td>${String(l.region).replaceAll('_', ' ')}${tissueTag}</td>`
        + `<td>${Math.round(l.stage * 100)}%</td>`
        + `<td><button type="button" data-remove="${l.id}" class="tiny">×</button></td>`
        + '</tr>';
    }).join('')
    + '</tbody>';
}

function applyPose() {
  if (!actor) return;
  if (state.mode === 'walk' && walkCycle) {
    walkCycle.pose(state.time);
  } else if (state.mode === 'dance') {
    poseDanceProcedural(actor, 'athleticGroove', state.time);
  } else if (state.mode === 'shuffle' || state.mode === 'salsa') {
    syncClipPlayers();
    const player = clipPlayers[state.mode];
    if (player) player.apply(state.time);
    else { ensureClip(state.mode); poseIdle(actor, state.time); }
  } else {
    poseIdle(actor, state.time);
    if (state.focus === 'palm') {
      const byName = actor.character.human.byName;
      const DEG = Math.PI / 180;
      const setE = (n, x, y, z) => { if (byName[n]) byName[n].quaternion.setFromEuler(new THREE.Euler(x * DEG, y * DEG, z * DEG, 'YXZ')); };
      setE('Bip01_L_Clavicle', 0, 0, -2);
      setE('Bip01_L_UpperArm', -52, 8, -20);
      setE('Bip01_L_Forearm', -112, 4, 16);
      actor.root.updateMatrixWorld(true);
      const handBone = byName.Bip01_L_Hand;
      const Lh = actor.character.handData?.left;
      if (handBone && Lh) {
        const yRest = new THREE.Vector3(...Lh.along).normalize();
        const zRest = new THREE.Vector3(...Lh.dorsal).negate().normalize();
        const xRest = new THREE.Vector3().crossVectors(yRest, zRest).normalize();
        yRest.crossVectors(zRest, xRest).normalize();
        const mRest = new THREE.Matrix4().makeBasis(xRest, yRest, zRest);
        const qRest = new THREE.Quaternion().setFromRotationMatrix(mRest);
        const zTgt = new THREE.Vector3(0.05, 0.05, 1.0).normalize();
        const yTgt = new THREE.Vector3(0.06, 0.99, -0.05).normalize();
        const xTgt = new THREE.Vector3().crossVectors(yTgt, zTgt).normalize();
        yTgt.crossVectors(zTgt, xTgt).normalize();
        const mTgt = new THREE.Matrix4().makeBasis(xTgt, yTgt, zTgt);
        const qTgt = new THREE.Quaternion().setFromRotationMatrix(mTgt);
        const qParent = new THREE.Quaternion();
        handBone.parent.getWorldQuaternion(qParent);
        handBone.quaternion.copy(qParent.invert().multiply(qTgt.multiply(qRest.invert())));
      }
      actor.character.human.setHand('left', { curl: -0.62, spread: 0.54 });
      actor.character.human.solve();
      actor.root.updateMatrixWorld(true);
    }
  }
}

const _restPt = new THREE.Vector3(), _worldPt = new THREE.Vector3(), _worldN = new THREE.Vector3();

/** Transform a rest-space point + normal to current posed world coordinates for macro camera framing. */
function restToCurrentWorld(restPos, restNorm) {
  const c = actor.character;
  let bestMesh = c.meshes.body, bestIdx = 0, bestD2 = Infinity;
  for (const m of [c.meshes.head, c.meshes.body]) {
    const rp = m.geometry.getAttribute('restPos');
    for (let i = 0; i < rp.count; i++) {
      const dx = rp.getX(i) - restPos[0], dy = rp.getY(i) - restPos[1], dz = rp.getZ(i) - restPos[2];
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < bestD2) { bestD2 = d2; bestMesh = m; bestIdx = i; }
    }
  }
  c.group.updateMatrixWorld(true);
  bestMesh.getVertexPosition(bestIdx, _worldPt).applyMatrix4(bestMesh.matrixWorld);
  // Estimate posed outward normal by probing a small step along restNorm or nearest bone rotation
  _restPt.fromArray(restNorm).normalize();
  const si = bestMesh.geometry.getAttribute('skinIndex');
  const boneIdx = si ? si.getX(bestIdx) : 0;
  const bone = bestMesh.skeleton?.bones?.[boneIdx];
  if (bone) {
    _worldN.copy(_restPt).transformDirection(bone.matrixWorld).normalize();
  } else {
    _worldN.copy(_restPt);
  }
  return { point: _worldPt.clone(), normal: _worldN.clone() };
}

function focusView(name) {
  if (!actor) return;
  state.focus = name;
  applyPose();
  const c = actor.character;
  const H = c.person.height;
  if (name === 'full') {
    controls.target.set(0, H * 0.53, 0);
    camera.position.set(0.55, H * 0.58, 3.85);
  } else if (name === 'face') {
    const L = c.host.landmarks;
    const { point } = restToCurrentWorld([0, L.eyeY - 0.03, L.frontZ], [0.18, 0.04, 0.98]);
    controls.target.copy(point);
    camera.position.copy(point).add(new THREE.Vector3(0.10, 0.03, 0.44));
  } else if (name === 'palm') {
    const Lh = c.handData?.left;
    const handBone = c.human.byName.Bip01_L_Hand;
    if (Lh && handBone) {
      c.group.updateMatrixWorld(true);
      const restMid = [
        Lh.wrist[0] + Lh.along[0] * Lh.palmLen * 0.62,
        Lh.wrist[1] + Lh.along[1] * Lh.palmLen * 0.62,
        Lh.wrist[2] + Lh.along[2] * Lh.palmLen * 0.62,
      ];
      const palmN = new THREE.Vector3(...Lh.dorsal).negate().transformDirection(handBone.matrixWorld).normalize();
      const { point } = restToCurrentWorld(restMid, Lh.dorsal.map((v) => -v));
      controls.target.copy(point);
      const camDir = palmN.clone().add(new THREE.Vector3(-0.06, 0.03, 0.06)).normalize();
      camera.position.copy(point).addScaledVector(camDir, 0.44);
    }
  } else if (name === 'shoulder') {
    focusRegion('left_shoulder', 0.36);
    return;
  } else if (name === 'forearm') {
    focusRegion('right_forearm', 0.34);
    return;
  } else if (name === 'chest') {
    focusRegion('chest', 0.44);
    return;
  } else if (name === 'knee') {
    focusRegion('right_knee', 0.38);
    return;
  }
  controls.update();
  updateShadowFrustum(name !== 'full');
}

function focusRegion(regionName, dist = 0.32) {
  if (!actor || !people) return;
  applyPose();
  const list = actor.character.damages.list();
  const match = list.find((l) => l.region === regionName);
  const H = actor.character.person.height;
  const fallback = {
    left_shoulder: [[0.18, H * 0.81, 0.02], [0.55, 0.35, 0.76]],
    right_forearm: [[-0.26, H * 0.60, 0.04], [-0.55, 0.10, 0.82]],
    chest: [[0.0, H * 0.74, 0.12], [0.0, 0.10, 0.99]],
    right_knee: [[-0.10, H * 0.28, 0.08], [-0.12, 0.10, 0.99]],
  };
  let restP, restN;
  if (match) {
    restP = match.center;
    restN = match.normal;
  } else if (fallback[regionName]) {
    [restP, restN] = fallback[regionName];
  } else {
    const m = actor.character.meshes.body;
    const rp = m.geometry.getAttribute('restPos');
    restP = [rp.getX(0), rp.getY(0), rp.getZ(0)];
    restN = [0, 0, 1];
  }
  const { point, normal } = restToCurrentWorld(restP, restN);
  controls.target.copy(point);
  const camDir = normal.clone().add(new THREE.Vector3(-0.18, 0.14, 0.15)).normalize();
  camera.position.copy(point).addScaledVector(camDir, dist);
  controls.update();
  updateShadowFrustum(true);
}

function focusLesion(index) {
  if (!actor) return;
  const list = actor.character.damages.list();
  const l = list[index];
  if (!l) return;
  applyPose();
  const { point, normal } = restToCurrentWorld(l.center, l.normal);
  const dist = Math.max(0.20, Math.min(0.46, l.boundR * 5.2));
  controls.target.copy(point);
  const camDir = normal.clone().add(new THREE.Vector3(-0.16, 0.12, 0.10)).normalize();
  camera.position.copy(point).addScaledVector(camDir, dist);
  controls.update();
  updateShadowFrustum(true);
}

function buildActor() {
  actor?.dispose();
  const skin = SKIN_TONES[Math.min(SKIN_TONES.length - 1, Math.max(0, state.toneIndex))];
  actor = createHuman(people, {
    parent: stageSpot,
    kind: currentKind(),
    seed: state.seed,
    age: state.age,
    bmi: state.bmi,
    outfit: currentOutfit(),
    damages: DAMAGE_PRESETS[state.preset] ? state.preset : null,
    params: {
      skin,
      ...(state.sex === 'male' ? { beard: 'none' } : {}),
    },
  });
  actor.character.damages.prepare();
  actor.root.scale.setScalar(1 / actor.scaleFactor);
  walkCycle = gaitData ? createGait(gaitData, actor, { seed: state.seed, variation: 0 }).at(1.18) : null;
  actor.root.traverse((o) => {
    if (!o.isMesh) return;
    if (/^(fingerNails|eyes|cornea|eyeLidShadow|eyeMeniscus|eyeCaruncle|brows|lashes|teeth)$/.test(o.name)) return;
    o.castShadow = o.receiveShadow = true;
  });
  applyPose();
  renderLesionTable();
}

function resize() {
  const { clientWidth: w, clientHeight: h } = canvas.parentElement;
  renderer.setPixelRatio(Math.min(2, devicePixelRatio));
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(canvas.parentElement);

// Pointer click / Shift+drag slash directly on the 3D skin
const raycaster = new THREE.Raycaster();
const ndc = new THREE.Vector2();
let downEvent = null;

function pointerToNdc(ev) {
  const rect = canvas.getBoundingClientRect();
  ndc.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
  ndc.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
}

canvas.addEventListener('pointerdown', (ev) => {
  if (ev.button !== 0 || !actor) return;
  downEvent = { x: ev.clientX, y: ev.clientY, shift: ev.shiftKey };
  if (ev.shiftKey) controls.enabled = false;
});

addEventListener('pointerup', (ev) => {
  controls.enabled = true;
  if (!downEvent || !actor) return;
  const start = downEvent;
  downEvent = null;
  const movePx = Math.hypot(ev.clientX - start.x, ev.clientY - start.y);
  if (!start.shift && movePx > 5) return; // normal orbit drag

  const rect = canvas.getBoundingClientRect();
  ndc.x = ((start.x - rect.left) / rect.width) * 2 - 1;
  ndc.y = -((start.y - rect.top) / rect.height) * 2 + 1;
  actor.root.updateMatrixWorld(true);
  raycaster.setFromCamera(ndc, camera);
  const targets = [actor.character.meshes.head, actor.character.meshes.body].filter(Boolean);
  const hits = raycaster.intersectObjects(targets, false);
  if (!hits.length) return;

  let worldDirection = null;
  let customLen = null;
  if (start.shift && movePx > 8) {
    pointerToNdc(ev);
    raycaster.setFromCamera(ndc, camera);
    const endHits = raycaster.intersectObjects(targets, false);
    if (endHits.length) {
      const delta = endHits[0].point.clone().sub(hits[0].point);
      if (delta.length() > 0.004) {
        customLen = Math.min(0.14, Math.max(0.016, delta.length()));
        worldDirection = delta.normalize();
      }
    }
  }

  const isCluster = state.tool === 'mosquito_bite';
  actor.character.damages.addHit(
    { ...hits[0], worldDirection },
    {
      type: state.tool,
      severity: state.severity,
      scale: state.scale,
      stage: state.stage,
      ...(customLen ? { length: customLen } : {}),
      ...(state.tool === 'scratch' ? { tracks: state.tracks } : {}),
      ...(isCluster ? { count: state.tracks } : {}),
    },
  );
  renderLesionTable();
});

// UI Wiring
async function setSex(sex) { await people?.load(sex); state.sex = sex; updateOutputs(); buildActor(); }
$('female').addEventListener('click', () => setSex('female'));
$('male').addEventListener('click', () => setSex('male'));
$('random').addEventListener('click', () => { state.seed = (state.seed + 7) % 1000 + 1; buildActor(); });
$('tone').addEventListener('change', (e) => { state.toneIndex = +e.target.value; buildActor(); });
$('preset').addEventListener('change', (e) => {
  state.preset = e.target.value;
  if (!actor) return;
  if (state.preset === 'none') actor.character.damages.clear();
  else actor.character.damages.applyPreset(state.preset);
  renderLesionTable();
});
$('tool').addEventListener('change', (e) => { state.tool = e.target.value; });
$('region').addEventListener('change', (e) => { state.region = e.target.value; });

for (const key of ['severity', 'scale', 'stage', 'tracks']) {
  $(key).addEventListener('input', (e) => {
    state[key] = +e.target.value;
    updateOutputs();
    if (key === 'stage' && $('scrub-all').checked && actor) {
      actor.character.damages.setStageAll(state.stage);
      renderLesionTable();
    }
  });
}

$('add-region').addEventListener('click', () => {
  if (!actor) return;
  actor.character.damages.add({
    type: state.tool,
    region: state.region,
    severity: state.severity,
    scale: state.scale,
    stage: state.stage,
    ...(state.tool === 'scratch' ? { tracks: state.tracks } : {}),
    ...(state.tool === 'mosquito_bite' ? { count: state.tracks } : {}),
  });
  renderLesionTable();
});

$('heal-step').addEventListener('click', () => {
  if (!actor) return;
  actor.character.damages.advanceTime(24);
  renderLesionTable();
});

$('clear-all').addEventListener('click', () => {
  if (!actor) return;
  state.preset = 'none';
  actor.character.damages.clear();
  $('preset').value = 'none';
  renderLesionTable();
});

$('clothes').addEventListener('change', (e) => {
  state.clothes = e.target.checked;
  if (!actor) return;
  wear(people, actor.character, currentOutfit());
});

document.querySelectorAll('[data-mode]').forEach((b) => b.addEventListener('click', () => {
  state.mode = b.dataset.mode;
  if (state.mode === 'shuffle' || state.mode === 'salsa') ensureClip(state.mode);
  updateOutputs();
  applyPose();
}));

document.querySelectorAll('[data-focus]').forEach((b) => b.addEventListener('click', () => {
  focusView(b.dataset.focus);
}));

$('lesions').addEventListener('click', (e) => {
  const rm = e.target.closest('[data-remove]');
  if (rm && actor) {
    actor.character.damages.remove(rm.dataset.remove);
    renderLesionTable();
    return;
  }
  const row = e.target.closest('[data-focus-idx]');
  if (row) focusLesion(+row.dataset.focusIdx);
});

let last = performance.now();
function tick(now) {
  const dt = Math.min(1 / 30, (now - last) / 1000);
  last = now;
  if (actor && state.mode !== 'rest') {
    state.time += dt;
    if (state.mode === 'walk') state.distance += dt * 1.18;
    applyPose();
  }
  controls.update();
  draw();
  requestAnimationFrame(tick);
}

populateSelects();
updateOutputs();
resize();

try {
  [people, gaitData] = await Promise.all([loadHumans(undefined, { sexes: [state.sex] }), loadGait()]);
  buildActor();
  focusView(query.get('focus') ?? 'full');
  $('status').textContent = '';
  requestAnimationFrame(tick);
} catch (err) {
  $('status').textContent = `Could not load human-body model: ${err.message}`;
  console.error(err);
}

window.damageLab = {
  state,
  scene,
  camera,
  controls,
  renderer,
  get people() { return people; },
  get actor() { return actor; },
  rebuild: buildActor,
  focusView,
  focusLesion,
  focusRegion,
  setSkinTone(index) { state.toneIndex = index; $('tone').value = String(index); buildActor(); },
  setSex,
  setPreset(name) {
    state.preset = name;
    $('preset').value = name;
    if (name === 'none') actor.character.damages.clear();
    else actor.character.damages.applyPreset(name);
    renderLesionTable();
  },
};
