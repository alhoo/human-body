// Interactive Car Collision & Multi-Tissue Trauma Lab (`demo/collision.html`).
// Simulates moving vehicles, pendulums, vertical drops, and running trips against any generated
// person, dynamically breaking skin, tendons, muscles, and bones when peak forces exceed maxForceN.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { fitting, loadAnatomy } from '../src/anatomy.js';
import { rigAnatomy } from '../src/anatomyRig.js';
import { createAnatomyView } from '../src/anatomyView.js';
import { createHuman, loadHumans } from '../src/character.js';
import { createGait, loadGait } from '../src/gait.js';
import { woundsFromImpacts } from '../src/impactWounds.js';
import { poseIdle } from '../src/motion.js';
import {
  createRagdoll,
  createSphereCollider,
  createVehicleCollider,
  rampAt,
} from '../src/ragdoll.js';
import { SKIN_TONES } from '../src/vendor/params.js';
import { steadyDraw } from './steadyDraw.js';

const $ = (id) => document.getElementById(id);
const query = new URLSearchParams(location.search);

const CLOTHED = {
  woman: { top: { type: 'tee', color: '#4d6f82' }, bottom: { type: 'shorts', color: '#2f3542' }, shoes: { type: 'sneakers', color: '#eae6de', sole: '#f3f0e8' } },
  man: { top: { type: 'tee', color: '#5b6e65' }, bottom: { type: 'shorts', color: '#33363c' }, shoes: { type: 'sneakers', color: '#2f3339', sole: '#e8e4da' } },
};
const BARE = { top: { type: 'none' }, bottom: { type: 'none' }, shoes: { type: 'none' }, underwear: '#2f454c' };

const SCENARIOS = {
  sedan_40: { label: 'Sedan pedestrian collision', kind: 'vehicle', vehicleKind: 'sedan', speedMin: 10, speedMax: 80, speedStep: 1, speedDefault: 40, unit: 'km/h', duration: 1.65 },
  sedan_60: { label: 'Sedan high-speed crash', kind: 'vehicle', vehicleKind: 'sedan', speedMin: 10, speedMax: 80, speedStep: 1, speedDefault: 60, unit: 'km/h', duration: 1.75 },
  suv_45: { label: 'SUV high-front collision', kind: 'vehicle', vehicleKind: 'suv', speedMin: 10, speedMax: 80, speedStep: 1, speedDefault: 45, unit: 'km/h', duration: 1.65 },
  sedan_18: { label: 'Sedan low-speed tap', kind: 'vehicle', vehicleKind: 'sedan', speedMin: 10, speedMax: 80, speedStep: 1, speedDefault: 18, unit: 'km/h', duration: 1.65 },
  trip_12: { label: 'Running trip & track fall', kind: 'trip', speedMin: 6, speedMax: 24, speedStep: 1, speedDefault: 12, unit: 'km/h', duration: 1.45 },
  drop_5m: { label: 'Vertical drop onto floor', kind: 'drop', speedMin: 0.5, speedMax: 10, speedStep: 0.5, speedDefault: 5.0, unit: 'm', duration: 1.85 },
  pendulum_9: { label: 'Crash-test pendulum (25 kg)', kind: 'pendulum', speedMin: 2, speedMax: 20, speedStep: 0.5, speedDefault: 9, unit: 'm/s', duration: 1.50 },
};

const state = {
  scenario: query.get('scenario') && SCENARIOS[query.get('scenario')] ? query.get('scenario') : 'sedan_40',
  speed: null,
  strength: 1.0,
  sex: query.get('sex') === 'male' ? 'male' : 'female',
  presetPerson: 'default', // 'default' | 'senior' | 'athletic'
  seed: +(query.get('seed') ?? 19),
  orient: 'side', // 'side' | 'front' | 'walk'
  clothes: query.get('clothes') !== '0',
  viewMode: query.get('view') === 'xray' || query.get('view') === 'anatomy' ? query.get('view') : 'skin',
  filter: 'all',
  playing: true,
  playRate: 0.25,
  time: 0,
  duration: 1.65,
};
state.speed = SCENARIOS[state.scenario].speedDefault;

const canvas = $('view');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.04;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;

const dark = matchMedia('(prefers-color-scheme: dark)').matches;
const scene = new THREE.Scene();
scene.background = new THREE.Color(dark ? 0x1c2124 : 0xdbe0e2);

const camera = new THREE.PerspectiveCamera(28, 1, 0.05, 60);
const draw = steadyDraw(renderer, scene, camera, $('status'));
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.minDistance = 0.45;
controls.maxDistance = 18;
controls.maxPolarAngle = Math.PI * 0.495;

// Lighting
scene.add(new THREE.HemisphereLight(0xf3f6ff, 0x7b756c, 1.0));
const keyLight = new THREE.DirectionalLight(0xfff4e8, 2.75);
keyLight.position.set(4.5, 6.5, 6.0);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(2048, 2048);
Object.assign(keyLight.shadow.camera, { left: -6, right: 6, top: 5, bottom: -3, near: 1, far: 24 });
keyLight.shadow.radius = 2.5;
keyLight.shadow.bias = -0.0003;
scene.add(keyLight);

const fillLight = new THREE.DirectionalLight(0xc8dcf4, 0.72);
fillLight.position.set(-4.0, 3.0, 4.0);
const rimLight = new THREE.DirectionalLight(0xd9e8ff, 1.0);
rimLight.position.set(-2.5, 3.5, -5.0);
scene.add(fillLight, rimLight);

// Crash-test track floor with 1 m calibration ticks
const floorGroup = new THREE.Group();
const floorMat = new THREE.MeshStandardMaterial({ color: dark ? 0x2c3236 : 0xc6cccf, roughness: 0.90 });
const floorMesh = new THREE.Mesh(new THREE.PlaneGeometry(36, 20), floorMat);
floorMesh.rotation.x = -Math.PI / 2;
floorMesh.receiveShadow = true;
floorGroup.add(floorMesh);

const stripeMat = new THREE.MeshBasicMaterial({ color: dark ? 0x5f6b70 : 0xf4f2ea });
for (const z of [-1.8, 1.8]) {
  const line = new THREE.Mesh(new THREE.PlaneGeometry(32, 0.06), stripeMat);
  line.rotation.x = -Math.PI / 2;
  line.position.set(2, 0.002, z);
  floorGroup.add(line);
}
const tickMat = new THREE.MeshBasicMaterial({ color: dark ? 0x4b555a : 0x9aa2a6 });
for (let x = -6; x <= 14; x += 1) {
  const tick = new THREE.Mesh(new THREE.PlaneGeometry(x === 0 ? 0.07 : 0.025, x % 5 === 0 ? 3.5 : 0.5), x === 0 ? new THREE.MeshBasicMaterial({ color: 0xe6a127 }) : tickMat);
  tick.rotation.x = -Math.PI / 2;
  tick.position.set(x, 0.003, 0);
  floorGroup.add(tick);
}
scene.add(floorGroup);

const stageGroup = new THREE.Group();
scene.add(stageGroup);

// Shared state
let people = null;
let gaitData = null;
const atlas = {};
let actor = null;
let sim = null;
let wounds = [];
let lastWoundCount = -1;
let activeColliderId = null;
let activeColliderSpec = null;
let colliderVisual = null;
let anatomyData = null; // { personKey, inside, move, view }
const savedSkinMats = new Map();
let anatomyJobId = 0;

function personKey() {
  return `${state.sex}|${state.presetPerson}|${state.seed}|${state.clothes ? 1 : 0}`;
}

function makeVehicleMesh(collider) {
  const g = new THREE.Group();
  const bodyColor = collider.vehicleKind === 'suv' ? 0x3b4d63 : 0xb53c32;
  const paintMat = new THREE.MeshPhysicalMaterial({ color: bodyColor, roughness: 0.30, metalness: 0.25, clearcoat: 0.85, clearcoatRoughness: 0.12 });
  const trimMat = new THREE.MeshStandardMaterial({ color: 0x26292e, roughness: 0.72, metalness: 0.15 });
  const glassMat = new THREE.MeshPhysicalMaterial({ color: 0x9cc0d6, roughness: 0.08, metalness: 0.05, transparent: true, opacity: 0.52, clearcoat: 1.0 });

  for (const p of collider.parts) {
    if (p.name === 'body') continue; // interior backing slab
    const geo = new THREE.BoxGeometry((p.hx + p.r * 0.7) * 2, (p.hy + p.r * 0.7) * 2, (p.hz + p.r * 0.7) * 2);
    const mat = p.name === 'windshield' ? glassMat : p.name.includes('bumper') ? trimMat : paintMat;
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.set(p.cx, p.cy, p.cz);
    mesh.rotation.z = p.pitch || 0;
    mesh.castShadow = mesh.receiveShadow = true;
    g.add(mesh);
  }
  // Wheels matched to wheelbase and wheelRadius
  const wr = collider.wheelRadius ?? 0.33;
  const wb = collider.wheelbase ?? 2.7;
  const fo = collider.frontOverhang ?? 0.85;
  const wz = (collider.width ?? 1.8) * 0.5 - 0.11;
  const wheelGeo = new THREE.CylinderGeometry(wr, wr, 0.22, 24);
  wheelGeo.rotateX(Math.PI / 2);
  const tireMat = new THREE.MeshStandardMaterial({ color: 0x1e2022, roughness: 0.88 });
  const rimGeo = new THREE.CylinderGeometry(wr * 0.56, wr * 0.56, 0.235, 12);
  rimGeo.rotateX(Math.PI / 2);
  const rimMat = new THREE.MeshStandardMaterial({ color: 0xc8cfd4, roughness: 0.25, metalness: 0.85 });
  const wheels = [];
  for (const wx of [-fo, -fo - wb]) {
    for (const side of [-1, 1]) {
      const wg = new THREE.Group();
      wg.position.set(wx, wr, side * wz);
      const t = new THREE.Mesh(wheelGeo, tireMat);
      t.castShadow = true;
      wg.add(t, new THREE.Mesh(rimGeo, rimMat));
      g.add(wg);
      wheels.push(wg);
    }
  }
  g.userData.wheels = wheels;
  g.userData.wheelRadius = wr;
  // Headlights on front bumper edge for immediate directional read
  const lampGeo = new THREE.BoxGeometry(0.06, 0.10, 0.26);
  const lampMat = new THREE.MeshBasicMaterial({ color: 0xfff8dc });
  for (const side of [-1, 1]) {
    const lamp = new THREE.Mesh(lampGeo, lampMat);
    lamp.position.set(-0.02, Math.max(0.55, (collider.parts.find((p) => p.name === 'hood_edge')?.cy ?? 0.65)), side * ((collider.width ?? 1.8) * 0.36));
    g.add(lamp);
  }
  return g;
}

function makePendulumMesh(collider) {
  const g = new THREE.Group();
  const sphere = new THREE.Mesh(
    new THREE.SphereGeometry(collider.radius, 28, 20),
    new THREE.MeshStandardMaterial({ color: 0xd99b26, roughness: 0.38, metalness: 0.35 }),
  );
  sphere.castShadow = sphere.receiveShadow = true;
  g.add(sphere);
  const band = new THREE.Mesh(
    new THREE.TorusGeometry(collider.radius * 1.005, 0.012, 8, 32),
    new THREE.MeshBasicMaterial({ color: 0x1d1e20 }),
  );
  g.add(band);
  return g;
}

function makeRampMesh(x0) {
  const g = new THREE.Group();
  const mat = new THREE.MeshStandardMaterial({ color: 0xe8a825, roughness: 0.6 });
  const body = new THREE.Mesh(new THREE.BoxGeometry(0.4, 0.08, 1.4), mat);
  body.position.set(x0, 0.04, 0);
  body.receiveShadow = body.castShadow = true;
  g.add(body);
  return g;
}

function buildActor() {
  anatomyJobId++;
  anatomyData?.view?.dispose();
  anatomyData = null;
  savedSkinMats.clear();
  const before = actor;

  const isMale = state.sex === 'male';
  const isSenior = state.presetPerson === 'senior';
  const isAthletic = state.presetPerson === 'athletic';
  const opts = {
    parent: stageGroup,
    kind: isMale ? 'man' : 'woman',
    seed: state.seed,
    age: isSenior ? 80 : 28,
    height: isAthletic ? 1.84 : isMale ? 1.77 : 1.68,
    bmi: isAthletic ? 23.0 : isMale ? 24.0 : 21.8,
    muscleTone: isAthletic && isMale ? 0.85 : 0,
    outfit: state.clothes ? structuredClone(CLOTHED[isMale ? 'man' : 'woman']) : structuredClone(BARE),
    params: {
      skin: SKIN_TONES[isMale ? 3 : 2],
      hair: { style: isMale ? 'crop' : 'ponytail', color: isSenior ? '#a8a8aa' : '#3a271c' },
      ...(isMale ? { beard: isSenior ? 'short' : 'none' } : {}),
    },
  };
  actor = createHuman(people, opts);
  actor.character.damages.prepare();
  before?.dispose();
  actor.root.scale.setScalar(1 / actor.scaleFactor);
  actor.root.traverse((o) => {
    if (!o.isMesh) return;
    if (/^(fingerNails|eyes|cornea|eyeLidShadow|eyeMeniscus|eyeCaruncle|brows|lashes|teeth)$/.test(o.name)) return;
    o.castShadow = o.receiveShadow = true;
  });
}

function setSkinViewMode(mode) {
  if (!actor) return;
  const hideOuter = mode === 'anatomy';
  const translucent = mode === 'xray';

  actor.character.group.traverse((o) => {
    if (!o.isMesh) return;
    if (anatomyData && anatomyData.view.group.children.includes(o)) return;
    if (o.name === 'body' || o.name === 'head') {
      o.visible = !hideOuter;
      const m = o.material;
      if (!savedSkinMats.has(m)) {
        savedSkinMats.set(m, {
          transparent: m.transparent,
          opacity: m.opacity,
          depthWrite: m.depthWrite,
          castShadow: o.castShadow,
        });
      }
      const orig = savedSkinMats.get(m);
      if (translucent) {
        m.transparent = true;
        m.opacity = 0.34;
        m.depthWrite = false;
        o.castShadow = false;
      } else {
        m.transparent = orig.transparent;
        m.opacity = orig.opacity;
        m.depthWrite = orig.depthWrite;
        o.castShadow = orig.castShadow;
      }
      m.needsUpdate = true;
    } else {
      // Clothes, hair, eyes, nails
      o.visible = mode === 'skin';
    }
  });

  if (anatomyData) {
    anatomyData.view.group.visible = mode !== 'skin';
    if (mode !== 'skin') {
      anatomyData.view.show(new Set(['bones', 'muscles']));
      anatomyData.view.setTrauma(sim?.trauma ?? null, { upToTime: state.time });
      anatomyData.move.solve();
    }
  }
}

async function ensureAnatomy() {
  const key = personKey();
  if (anatomyData && anatomyData.personKey === key) return anatomyData;
  const myJob = ++anatomyJobId;
  const sex = actor.character.person.sex;
  if (!atlas[sex]) {
    $('status').textContent = 'Loading internal anatomy atlas…';
    atlas[sex] = await loadAnatomy(sex);
    if (myJob !== anatomyJobId) return null;
  }
  $('status').textContent = 'Fitting internal anatomy for X-ray trauma…';
  const gen = fitting(people, atlas[sex], actor.character.person, { quick: true });
  let t0 = performance.now();
  let inside = null;
  for (;;) {
    const step = gen.next();
    if (step.done) { inside = step.value; break; }
    if (performance.now() - t0 > 20) {
      await new Promise((r) => setTimeout(r));
      if (myJob !== anatomyJobId) return null;
      t0 = performance.now();
    }
  }
  if (!inside || myJob !== anatomyJobId) return null;
  const move = rigAnatomy(people.rig, inside, actor.character.human);
  const view = createAnatomyView(people, inside, move);
  actor.character.human.root.parent.add(view.group);
  view.bindFat(actor.character.skeleton);
  view.show(new Set(['bones', 'muscles']));
  view.setTrauma(sim?.trauma ?? null, { upToTime: state.time });
  anatomyData = { personKey: key, inside, move, view };
  $('status').textContent = '';
  setSkinViewMode(state.viewMode);
  return anatomyData;
}

function clearColliderVisual() {
  if (colliderVisual) {
    colliderVisual.removeFromParent();
    colliderVisual.traverse((o) => { o.geometry?.dispose?.(); });
    colliderVisual = null;
  }
}

function runSimulation() {
  if (!people || !gaitData) return;
  const sc = SCENARIOS[state.scenario];
  $('status').textContent = `Simulating ${sc.label}…`;

  // Rebuild actor only if identity/clothes changed
  if (!actor || actor._key !== personKey()) {
    buildActor();
    actor._key = personKey();
  }
  actor.character.damages.clear();
  lastWoundCount = 0;

  clearColliderVisual();
  activeColliderId = null;
  activeColliderSpec = null;

  const yaw = state.orient === 'front' ? -Math.PI / 2 : 0; // side-on faces +Z (left side struck by +X vehicle)
  const standSample = () => {
    actor.root.position.set(0, sc.kind === 'drop' ? state.speed : 0, 0);
    actor.root.rotation.set(0, yaw, 0);
    actor.character.group.position.set(0, 0, 0);
    actor.character.group.quaternion.identity();
    poseIdle(actor, 0);
    actor.root.updateMatrixWorld(true);
  };

  let sampleFn = standSample;
  let simOpts = { duration: sc.duration, strengthOptions: { scale: state.strength } };

  if (sc.kind === 'vehicle') {
    const col = createVehicleCollider({
      id: 'car',
      kind: sc.vehicleKind,
      speedKmh: state.speed,
      position: [-0.85, 0, 0],
      direction: [1, 0, 0],
      brakeDecel: 7.5,
      brakeOnHit: true,
    });
    activeColliderId = 'car';
    activeColliderSpec = col;
    colliderVisual = makeVehicleMesh(col);
    stageGroup.add(colliderVisual);
    simOpts.colliders = [col];
    if (state.orient === 'walk') {
      const walk = createGait(gaitData, actor, { seed: state.seed, variation: 0 }).at(1.3);
      sampleFn = (d) => {
        const q = walk.path(2 + d);
        actor.root.position.set(q.x, 0, q.z);
        actor.root.rotation.set(0, q.yaw, 0);
        actor.character.group.position.set(0, 0, 0);
        actor.character.group.quaternion.identity();
        walk.pose(2 + d);
        actor.root.updateMatrixWorld(true);
      };
    }
  } else if (sc.kind === 'pendulum') {
    const col = createSphereCollider({
      id: 'pendulum',
      position: [-0.75, 1.15, 0],
      radius: 0.16,
      velocity: [state.speed, 0, 0],
      mass: 25,
      compliance: 0.014,
      friction: 0.35,
    });
    activeColliderId = 'pendulum';
    activeColliderSpec = col;
    colliderVisual = makePendulumMesh(col);
    stageGroup.add(colliderVisual);
    simOpts.colliders = [col];
  } else if (sc.kind === 'drop') {
    simOpts.duration = Math.max(1.2, Math.sqrt((2 * state.speed) / 9.81) + 0.85);
    simOpts.reflex = 0.6;
    simOpts.brace = 0.25;
  } else if (sc.kind === 'trip') {
    const speedMs = state.speed / 3.6;
    const run = createGait(gaitData, actor, { seed: state.seed }).run(speedMs, { origin: { t: 5, x: 0, z: 0, yaw: Math.PI / 2 } });
    const running = (s) => {
      const q = run.path(s);
      actor.root.position.set(q.x, 0, q.z);
      actor.root.rotation.set(0, q.yaw, 0);
      actor.character.group.position.set(0, 0, 0);
      actor.character.group.quaternion.identity();
      run.pose(s);
      actor.root.updateMatrixWorld(true);
    };
    running(5);
    const by = actor.character.human.byName;
    const foot = by.Bip01_L_Foot.getWorldPosition(new THREE.Vector3()).x > by.Bip01_R_Foot.getWorldPosition(new THREE.Vector3()).x ? 'L_Foot' : 'R_Foot';
    const toeX = by[`Bip01_${foot.replace('Foot', 'Toe0')}`].getWorldPosition(new THREE.Vector3()).x + 0.07;
    const rampX = toeX + 0.18;
    colliderVisual = makeRampMesh(rampX);
    stageGroup.add(colliderVisual);
    sampleFn = (d) => running(5 + d);
    simOpts.ground = rampAt(rampX);
    simOpts.lift = 42;
    simOpts.snag = {
      segment: foot,
      at: actor.character.host.joints[actor.character.bones.findIndex((b) => b.name === `Bip01_${foot.replace('Foot', 'Toe0')}`)],
      dir: [1, 0, 0],
      force: 1500,
      until: 0.32,
    };
  }

  sim = createRagdoll(actor, { people, sampleBeforeTrip: sampleFn, ...simOpts });
  wounds = woundsFromImpacts(sim.impacts, { trauma: sim.trauma });
  state.duration = (sim.frames.length - 1) / sim.saveRate;
  state.time = 0;

  $('timeline').max = state.duration.toFixed(3);
  $('timeline').value = '0';

  if (anatomyData && anatomyData.personKey === personKey()) {
    anatomyData.view.setTrauma(sim.trauma, { upToTime: state.time });
  }
  setSkinViewMode(state.viewMode);
  applyTime(0);
  renderTelemetry();
  if (state.viewMode !== 'skin') ensureAnatomy();
  $('status').textContent = '';
}

function applyTime(t) {
  if (!sim || !actor) return;
  state.time = Math.max(0, Math.min(state.duration, t));
  sim.poseAt(state.time);

  // Move collider visual from recorded physics frames
  if (colliderVisual && activeColliderId) {
    const cs = sim.colliderAt(activeColliderId, state.time);
    if (cs) {
      colliderVisual.position.set(cs.position[0], cs.position[1], cs.position[2]);
      colliderVisual.rotation.y = cs.yaw;
      if (colliderVisual.userData.wheels) {
        const dist = Math.hypot(cs.position[0] - activeColliderSpec.position[0], cs.position[2] - activeColliderSpec.position[2]);
        const angle = -dist / colliderVisual.userData.wheelRadius;
        for (const w of colliderVisual.userData.wheels) w.rotation.z = angle;
      }
    }
  }

  // Reveal wounds progressively when `t >= w.first`, rebuilding only on count change
  const due = wounds.filter((w) => (w.first ?? 0) <= state.time);
  if (due.length !== lastWoundCount) {
    lastWoundCount = due.length;
    actor.character.damages.clear();
    if (due.length) actor.character.damages.add(due);
  }

  if (anatomyData && state.viewMode !== 'skin') {
    anatomyData.view.setTrauma(sim.trauma, { upToTime: state.time });
    anatomyData.move.solve();
  }

  $('timeline').value = state.time.toFixed(3);
  $('timeline-out').textContent = `${state.time.toFixed(2)} s`;
  const sum = sim.trauma.summary;
  $('hud').textContent = `t = ${state.time.toFixed(3)} s · Peak ${(sum.peakForceN / 1000).toFixed(1)} kN · Head ${sum.headPeakG.toFixed(0)} g · HIC-15 ${Math.round(sum.hic15)}`;
}

function renderTelemetry() {
  if (!sim) return;
  const sum = sim.trauma.summary;
  const skinSplits = wounds.filter((w) => w.type === 'flesh_wound').length;
  $('summary').innerHTML = [
    ['Peak force', `${(sum.peakForceN / 1000).toFixed(1)} kN`],
    ['Head peak', `${sum.headPeakG.toFixed(0)} g`],
    ['HIC-15', `${Math.round(sum.hic15)}`],
    ['Broken bones', `${sum.brokenBoneCount}`],
    ['Ruptured tendons', `${sum.brokenTendonCount}`],
    ['Torn muscles', `${sum.brokenMuscleCount}`],
    ['Skin splits', `${sum.brokenSkinPatchCount} (${skinSplits} Gashes)`],
    ['Total wounds', `${wounds.length}`],
    ['Can walk', sum.functional.canWalk ? 'Yes' : 'No'],
  ].map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join('');

  renderForceTable();
}

function renderForceTable() {
  if (!sim) return;
  const rows = [];
  if (state.filter === 'all' || state.filter === 'bone') {
    for (const b of Object.values(sim.trauma.bones)) {
      rows.push({ kind: 'bone', label: b.label, peak: b.peakForceN, max: b.maxForceN, ratio: b.loadRatio, broken: b.broken, brokenAt: b.brokenAt, pos: b.position });
    }
  }
  if (state.filter === 'all' || state.filter === 'tendon') {
    for (const t of Object.values(sim.trauma.tendons)) {
      rows.push({ kind: 'tendon', label: t.label, peak: t.peakForceN, max: t.maxForceN, ratio: t.loadRatio, broken: t.broken, brokenAt: t.brokenAt, pos: t.position });
    }
  }
  if (state.filter === 'all' || state.filter === 'muscle') {
    for (const m of Object.values(sim.trauma.muscles)) {
      rows.push({ kind: 'muscle', label: m.label, peak: m.peakForceN, max: m.maxForceN, ratio: m.loadRatio, broken: m.broken, brokenAt: m.brokenAt, pos: m.position });
    }
  }
  if (state.filter === 'all' || state.filter === 'skin') {
    const worstBySeg = new Map();
    for (const p of sim.impacts) {
      const prev = worstBySeg.get(p.segment);
      if (!prev || p.loadRatio > prev.loadRatio) worstBySeg.set(p.segment, p);
    }
    for (const p of worstBySeg.values()) {
      rows.push({ kind: 'skin', label: `Skin: ${p.segment.replaceAll('_', ' ')}`, peak: p.forceN, max: p.maxForceN, ratio: p.loadRatio, broken: p.broken, brokenAt: p.brokenAt, pos: p.position });
    }
  }

  rows.sort((a, b) => (b.broken - a.broken) || (b.ratio - a.ratio));
  const shown = rows.slice(0, state.filter === 'all' ? 24 : 30);
  $('forces').innerHTML = '<thead><tr><th>Tissue</th><th>Peak / Max</th><th>Load</th><th>Status</th></tr></thead><tbody>'
    + shown.map((r, i) => {
      const pct = Math.round(r.ratio * 100);
      const status = r.broken
        ? `<span class="broken">BROKEN @ ${Math.round((r.brokenAt ?? 0) * 1000)} ms</span>`
        : 'Survived';
      return `<tr data-row-idx="${i}" class="row-link">`
        + `<td>${r.label}</td>`
        + `<td>${Math.round(r.peak)} / ${Math.round(r.max)} N</td>`
        + `<td>${pct}%</td>`
        + `<td>${status}</td>`
        + '</tr>';
    }).join('')
    + '</tbody>';
  $('forces')._rows = shown;
}

function focusCamera(name) {
  const H = actor?.character?.person?.height ?? 1.72;
  const px = actor ? actor.character.human.byName.Bip01_Pelvis.getWorldPosition(new THREE.Vector3()) : new THREE.Vector3(0, H * 0.52, 0);
  if (name === 'overview') {
    controls.target.set(0.8, 0.9, 0);
    camera.position.set(1.4, 2.2, 6.2);
  } else if (name === 'side') {
    controls.target.set(px.x, px.y, px.z);
    camera.position.set(px.x, px.y + 0.5, px.z + 3.4);
  } else if (name === 'legs') {
    const k = actor?.character?.human?.byName?.Bip01_L_Calf?.getWorldPosition(new THREE.Vector3()) ?? new THREE.Vector3(0, 0.45, 0);
    controls.target.copy(k);
    camera.position.copy(k).add(new THREE.Vector3(0.4, 0.25, 1.55));
  } else if (name === 'torso') {
    const s = actor?.character?.human?.byName?.Bip01_Spine2?.getWorldPosition(new THREE.Vector3()) ?? new THREE.Vector3(0, 1.25, 0);
    controls.target.copy(s);
    camera.position.copy(s).add(new THREE.Vector3(0.6, 0.45, 1.6));
  } else if (name === 'head') {
    const h = actor?.character?.human?.byName?.Bip01_Head?.getWorldPosition(new THREE.Vector3()) ?? new THREE.Vector3(0, 1.58, 0);
    controls.target.copy(h);
    camera.position.copy(h).add(new THREE.Vector3(0.45, 0.2, 0.95));
  }
  controls.update();
}

function syncSpeedUi() {
  const sc = SCENARIOS[state.scenario];
  const inp = $('speed');
  inp.min = String(sc.speedMin);
  inp.max = String(sc.speedMax);
  inp.step = String(sc.speedStep);
  inp.value = String(state.speed);
  $('speed-label').textContent = sc.kind === 'drop' ? 'Drop height' : 'Impact speed';
  $('speed-out').textContent = `${state.speed} ${sc.unit}`;
}

function syncToggleUi() {
  $('female').setAttribute('aria-pressed', String(state.sex === 'female'));
  $('male').setAttribute('aria-pressed', String(state.sex === 'male'));
  $('senior').setAttribute('aria-pressed', String(state.presetPerson === 'senior'));
  $('athletic').setAttribute('aria-pressed', String(state.presetPerson === 'athletic'));
  $('clothes').checked = state.clothes;
  $('strength').value = String(state.strength);
  $('strength-out').textContent = `${state.strength.toFixed(2)}×`;
  $('play').textContent = state.playing ? 'Pause' : 'Play';
  $('play').setAttribute('aria-pressed', String(state.playing));
  document.querySelectorAll('[data-orient]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.orient === state.orient)));
  document.querySelectorAll('[data-rate]').forEach((b) => b.setAttribute('aria-pressed', String(+b.dataset.rate === state.playRate)));
  document.querySelectorAll('[data-view]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.view === state.viewMode)));
  document.querySelectorAll('[data-filter]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.filter === state.filter)));
}

// UI listeners
$('scenario').addEventListener('change', (e) => {
  state.scenario = e.target.value;
  state.speed = SCENARIOS[state.scenario].speedDefault;
  syncSpeedUi();
  runSimulation();
});
$('speed').addEventListener('input', (e) => {
  state.speed = +e.target.value;
  $('speed-out').textContent = `${state.speed} ${SCENARIOS[state.scenario].unit}`;
});
$('speed').addEventListener('change', runSimulation);

$('strength').addEventListener('input', (e) => {
  state.strength = +e.target.value;
  $('strength-out').textContent = `${state.strength.toFixed(2)}×`;
});
$('strength').addEventListener('change', runSimulation);

for (const sex of ['female', 'male']) $(sex).addEventListener('click', async () => { await people?.load(sex); state.sex = sex; syncToggleUi(); runSimulation(); });
$('senior').addEventListener('click', () => { state.presetPerson = state.presetPerson === 'senior' ? 'default' : 'senior'; syncToggleUi(); runSimulation(); });
$('athletic').addEventListener('click', () => { state.presetPerson = state.presetPerson === 'athletic' ? 'default' : 'athletic'; syncToggleUi(); runSimulation(); });
$('random').addEventListener('click', () => { state.seed = ((state.seed * 13 + 7) % 997) + 1; state.presetPerson = 'default'; syncToggleUi(); runSimulation(); });
$('clothes').addEventListener('change', (e) => { state.clothes = e.target.checked; runSimulation(); });
$('run-sim').addEventListener('click', runSimulation);

document.querySelectorAll('[data-orient]').forEach((b) => b.addEventListener('click', () => {
  state.orient = b.dataset.orient;
  syncToggleUi();
  runSimulation();
}));

$('timeline').addEventListener('input', (e) => {
  state.playing = false;
  syncToggleUi();
  applyTime(+e.target.value);
});
$('play').addEventListener('click', () => {
  state.playing = !state.playing;
  if (state.playing && state.time >= state.duration - 0.01) state.time = 0;
  syncToggleUi();
});
document.querySelectorAll('[data-rate]').forEach((b) => b.addEventListener('click', () => {
  state.playRate = +b.dataset.rate;
  syncToggleUi();
}));

document.querySelectorAll('[data-view]').forEach((b) => b.addEventListener('click', () => {
  state.viewMode = b.dataset.view;
  syncToggleUi();
  setSkinViewMode(state.viewMode);
  if (state.viewMode !== 'skin') ensureAnatomy();
}));

document.querySelectorAll('[data-focus]').forEach((b) => b.addEventListener('click', () => focusCamera(b.dataset.focus)));
document.querySelectorAll('[data-filter]').forEach((b) => b.addEventListener('click', () => {
  state.filter = b.dataset.filter;
  syncToggleUi();
  renderForceTable();
}));

$('forces').addEventListener('click', (e) => {
  const tr = e.target.closest('[data-row-idx]');
  if (!tr || !$('forces')._rows) return;
  const row = $('forces')._rows[+tr.dataset.rowIdx];
  if (!row || !row.pos) return;
  // Approximate current world position by offsetting pelvis height or focusing legs/torso/head
  const y = row.pos[1];
  focusCamera(y < 0.72 ? 'legs' : y > 1.48 ? 'head' : 'torso');
});

function resize() {
  const { clientWidth: w, clientHeight: h } = canvas.parentElement;
  renderer.setPixelRatio(Math.min(2, devicePixelRatio));
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(canvas.parentElement);

let last = performance.now(), drawn = false;
function tick(now) {
  const dt = Math.min(0.05, (now - last) / 1000);
  last = now;
  if (sim && state.playing && drawn) { // the crash waits for its picture
    let next = state.time + dt * state.playRate;
    if (next > state.duration) next = 0;
    applyTime(next);
  }
  controls.update();
  drawn = draw();
  requestAnimationFrame(tick);
}

syncSpeedUi();
syncToggleUi();
resize();
focusCamera('overview');

try {
  [people, gaitData] = await Promise.all([loadHumans(undefined, { sexes: [state.sex] }), loadGait()]);
  $('status').textContent = 'Simulating the crash…';
  await new Promise((r) => setTimeout(r, 30)); // show it
  runSimulation();
  focusCamera('overview');
  requestAnimationFrame(tick);
} catch (err) {
  $('status').textContent = `Could not load collision lab: ${err.message}`;
  console.error(err);
}

window.collisionLab = {
  state,
  scene,
  camera,
  controls,
  renderer,
  get actor() { return actor; },
  get sim() { return sim; },
  get wounds() { return wounds; },
  get anatomy() { return anatomyData; },
  runSimulation,
  applyTime,
  setViewMode(mode) {
    state.viewMode = mode;
    syncToggleUi();
    setSkinViewMode(mode);
    return mode === 'skin' ? null : ensureAnatomy();
  },
  setScenario(name, speed = null) {
    state.scenario = name;
    state.speed = speed ?? SCENARIOS[name].speedDefault;
    $('scenario').value = name;
    syncSpeedUi();
    runSimulation();
  },
  focusCamera,
};
