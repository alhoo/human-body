// Interactive Hair, Wind & NeDO Rod Physics Lab (`demo/wind.html`).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { HAIR_COLORS } from '../src/vendor/params.js';
import { createHuman, loadHumans } from '../src/character.js';
import { bendCharacter, loadCorrectives } from '../src/correctives.js';
import { HAIR_STYLE_SPECS } from '../src/hairStyles.js';
import { WIND_PRESETS, createHair, createWindField, loadHairRodsWasm } from '../src/hair.js';
import { createMotionClip, loadDanceClip, poseDanceProcedural, poseIdle } from '../src/motion.js';

const $ = (id) => document.getElementById(id);
const DEG = Math.PI / 180;

const state = {
  sex: 'female',
  seed: 24,
  age: 28,
  style: 'long',
  hairColorKey: 'darkbrown',
  windPreset: 'breeze',
  windSpeed: 3.0,
  windAzimuth: 30,
  windGust: 0.26,
  windTurb: 0.20,
  motionMode: 'shake',
  renderTier: 'hero-cards',
  timeScale: 1.0,
};

const renderer = new THREE.WebGLRenderer({ canvas: $('view'), antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.06;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x161b20);
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.55;

scene.add(new THREE.HemisphereLight(0xe4edf8, 0x3b3530, 0.9));
const key = new THREE.DirectionalLight(0xfff4e6, 2.35);
key.position.set(2.2, 2.9, 2.8);
key.castShadow = true;
key.shadow.mapSize.set(2048, 2048);
key.shadow.bias = -0.0002;
key.shadow.normalBias = 0.006;
Object.assign(key.shadow.camera, { left: -1.6, right: 1.6, top: 2.2, bottom: -0.3, near: 0.5, far: 9 });
const fill = new THREE.DirectionalLight(0xc2d8f2, 1.0);
fill.position.set(-2.4, 1.7, 2.2);
const rim = new THREE.DirectionalLight(0xffe8d2, 1.35);
rim.position.set(-0.9, 2.3, -2.8);
scene.add(key, fill, rim);

const floor = new THREE.Mesh(
  new THREE.CircleGeometry(1.6, 64),
  new THREE.MeshStandardMaterial({ color: 0x22282e, roughness: 0.92 }),
);
floor.rotation.x = -Math.PI / 2;
floor.receiveShadow = true;
scene.add(floor);

// Subtle 3D wind vector indicator arrow next to character
const windArrow = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(-0.55, 1.58, 0), 0.25, 0x6cb6ff, 0.06, 0.035);
scene.add(windArrow);

const camera = new THREE.PerspectiveCamera(28, 1, 0.02, 25);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.target.set(0, 1.56, 0);
camera.position.set(0.18, 1.64, 0.88);

function resize() {
  const stage = $('view').parentElement;
  const w = stage.clientWidth, h = stage.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / Math.max(1, h);
  camera.updateProjectionMatrix();
  hair?.gpuStrands?.setViewport(w * renderer.getPixelRatio(), h * renderer.getPixelRatio());
}
window.addEventListener('resize', resize);

// Populate dropdowns
for (const [id, spec] of Object.entries(HAIR_STYLE_SPECS)) {
  const opt = document.createElement('option');
  opt.value = id;
  opt.textContent = spec.label;
  if (id === state.style) opt.selected = true;
  $('style').appendChild(opt);
}
for (const [k, hex] of Object.entries(HAIR_COLORS)) {
  const opt = document.createElement('option');
  opt.value = k;
  opt.textContent = `${k} (${hex})`;
  if (k === state.hairColorKey) opt.selected = true;
  $('hair-color').appendChild(opt);
}
for (const [id, preset] of Object.entries(WIND_PRESETS)) {
  const opt = document.createElement('option');
  opt.value = id;
  opt.textContent = preset.label;
  if (id === state.windPreset) opt.selected = true;
  $('wind-preset').appendChild(opt);
}

const windField = createWindField({ preset: state.windPreset });
let people = null, correctives = null, actor = null, bend = null, hair = null;
const danceClips = {};
let activeClip = null;
let simClock = 0;

function syncWindFromSliders() {
  const az = state.windAzimuth * DEG;
  windField.configure({
    preset: state.windPreset,
    speed: state.windSpeed,
    direction: [Math.cos(az), 0.05, Math.sin(az)],
    gustiness: state.windGust,
    turbulence: state.windTurb,
  });
}

function focusCamera(view) {
  const headY = actor ? actor.character.host.landmarks.eyeY / actor.scaleFactor : 1.56;
  if (view === 'closeup') {
    controls.target.set(0, headY + 0.03, 0.01);
    camera.position.set(0.05, headY + 0.08, 0.34);
  } else if (view === 'profile') {
    controls.target.set(0, headY - 0.02, 0);
    camera.position.set(0.0, headY + 0.04, 1.05);
  } else if (view === 'full') {
    controls.target.set(0, 0.92, 0);
    camera.position.set(0.45, 1.15, 2.85);
  } else {
    controls.target.set(0, headY - 0.02, 0);
    camera.position.set(0.18, headY + 0.06, 0.85);
  }
  controls.update();
}

function rebuildHairOnly() {
  if (!actor) return;
  hair?.dispose();
  const useStrands = state.renderTier === 'hero-strands';
  const lod = state.renderTier === 'mid' ? 'mid' : state.renderTier === 'far' ? 'far' : 'hero';
  hair = createHair(people, actor.character, {
    style: state.style,
    color: HAIR_COLORS[state.hairColorKey] || '#241811',
    lod,
    wind: windField,
    gpuDeform: true,
    strands: useStrands,
    strandCount: 52000,
  });
  scene.add(hair.group);
  hair.timeScale = state.timeScale;
  resize();
}

async function rebuildCharacter() {
  if (!people) return;
  hair?.dispose();
  hair = null;
  if (actor) {
    actor.root.removeFromParent();
    actor.dispose?.();
  }
  actor = createHuman(people, {
    parent: scene,
    seed: state.seed,
    kind: state.sex === 'female' ? 'woman' : 'man',
    age: state.age,
    params: {
      hair: {
        style: state.style,
        color: HAIR_COLORS[state.hairColorKey] || '#241811',
      },
    },
  });
  actor.root.scale.setScalar(1 / actor.scaleFactor);
  actor.root.updateMatrixWorld(true);
  bend = bendCharacter(people, correctives, actor.character);
  activeClip = null;
  if (state.motionMode === 'shuffle' || state.motionMode === 'salsa') {
    danceClips[state.motionMode] ??= await loadDanceClip(state.motionMode);
    activeClip = createMotionClip(danceClips[state.motionMode], actor);
  }
  rebuildHairOnly();
}

function poseCharacterAt(t) {
  if (!actor) return;
  const { byName } = actor.character.human;
  if (state.motionMode === 'idle') {
    poseIdle(actor, t);
  } else if (state.motionMode === 'shake') {
    poseIdle(actor, t);
    byName.Bip01_Head.rotateY(0.52 * Math.sin(t * 2.6));
    byName.Bip01_Head.rotateX(0.18 * Math.sin(t * 1.9));
    byName.Bip01_Neck.rotateY(0.20 * Math.sin(t * 2.6));
  } else if (state.motionMode === 'spin') {
    poseDanceProcedural(actor, 'swayTurn', t);
  } else if (activeClip) {
    activeClip.apply(t);
  }
  actor.root.updateMatrixWorld(true);
  actor.character.human.solve?.();
  bend?.update({ live: true });
}

// Wire UI controls
$('female').onclick = () => { state.sex = 'female'; $('female').setAttribute('aria-pressed', 'true'); $('male').setAttribute('aria-pressed', 'false'); if (state.style === 'crop') { state.style = 'long'; $('style').value = 'long'; } rebuildCharacter(); };
$('male').onclick = () => { state.sex = 'male'; $('male').setAttribute('aria-pressed', 'true'); $('female').setAttribute('aria-pressed', 'false'); if (state.style === 'long') { state.style = 'sidepart'; $('style').value = 'sidepart'; } rebuildCharacter(); };
$('random').onclick = () => { state.seed = Math.floor(Math.random() * 100000) + 1; rebuildCharacter(); };
$('style').onchange = (e) => { state.style = e.target.value; rebuildHairOnly(); };
$('hair-color').onchange = (e) => { state.hairColorKey = e.target.value; rebuildHairOnly(); };
$('age').oninput = (e) => { state.age = +e.target.value; $('age-out').value = state.age; rebuildCharacter(); };

$('wind-preset').onchange = (e) => {
  state.windPreset = e.target.value;
  const p = WIND_PRESETS[state.windPreset];
  state.windSpeed = p.speed ?? 0;
  state.windGust = p.gustiness ?? 0;
  state.windTurb = p.turbulence ?? 0;
  $('wind-speed').value = state.windSpeed; $('wind-speed-out').value = `${state.windSpeed.toFixed(1)} m/s`;
  $('wind-gust').value = state.windGust; $('wind-gust-out').value = state.windGust.toFixed(2);
  $('wind-turb').value = state.windTurb; $('wind-turb-out').value = state.windTurb.toFixed(2);
  syncWindFromSliders();
};
$('wind-speed').oninput = (e) => { state.windSpeed = +e.target.value; $('wind-speed-out').value = `${state.windSpeed.toFixed(1)} m/s`; syncWindFromSliders(); };
$('wind-dir').oninput = (e) => { state.windAzimuth = +e.target.value; $('wind-dir-out').value = `${state.windAzimuth}°`; syncWindFromSliders(); };
$('wind-gust').oninput = (e) => { state.windGust = +e.target.value; $('wind-gust-out').value = state.windGust.toFixed(2); syncWindFromSliders(); };
$('wind-turb').oninput = (e) => { state.windTurb = +e.target.value; $('wind-turb-out').value = state.windTurb.toFixed(2); syncWindFromSliders(); };

$('motion-clip').onchange = async (e) => {
  state.motionMode = e.target.value;
  activeClip = null;
  if (state.motionMode === 'shuffle' || state.motionMode === 'salsa') {
    danceClips[state.motionMode] ??= await loadDanceClip(state.motionMode);
    activeClip = createMotionClip(danceClips[state.motionMode], actor);
  }
};
$('render-tier').onchange = (e) => { state.renderTier = e.target.value; rebuildHairOnly(); };
$('time-scale').oninput = (e) => { state.timeScale = +e.target.value; $('time-scale-out').value = `${state.timeScale.toFixed(2)}×`; if (hair) hair.timeScale = state.timeScale; };
$('toggle-pause').onclick = () => {
  if (!hair) return;
  if (hair.paused) { hair.resume(); $('toggle-pause').textContent = 'Pause'; }
  else { hair.pause(); $('toggle-pause').textContent = 'Resume'; }
};
$('preroll').onclick = () => { hair?.preroll(1.0, (t) => poseCharacterAt(simClock + t)); };
document.querySelectorAll('[data-focus]').forEach((btn) => { btn.onclick = () => focusCamera(btn.dataset.focus); });

// Boot
[people, correctives] = await Promise.all([loadHumans(), loadCorrectives(), loadHairRodsWasm().catch(() => null)]);
syncWindFromSliders();
await rebuildCharacter();
focusCamera('portrait');
resize();
$('status').textContent = '';

let lastT = performance.now();
let hudCounter = 0;
function frame(now) {
  requestAnimationFrame(frame);
  const dt = Math.min(0.05, (now - lastT) / 1000);
  lastT = now;
  if (!hair?.paused) simClock += dt * state.timeScale;

  poseCharacterAt(simClock);
  hair?.update(dt, { renderer });

  const wNow = windField.sample(0, 1.58, 0, simClock);
  const wSpd = Math.hypot(wNow[0], wNow[1], wNow[2]);
  windArrow.visible = wSpd > 0.08;
  if (windArrow.visible) {
    windArrow.setDirection(new THREE.Vector3(wNow[0], wNow[1], wNow[2]).normalize());
    windArrow.setLength(Math.min(0.55, 0.10 + wSpd * 0.028), 0.06, 0.035);
  }

  if (++hudCounter % 12 === 0 && hair) {
    const s = hair.stats;
    $('facts').innerHTML = [
      ['LOD / Guides', `${s.lod} (${s.guides}×${s.points})`],
      ['Sim / GPU upload', `${s.ms.toFixed(2)} / ${s.drawMs.toFixed(2)} ms`],
      ['Wind now', `${wSpd.toFixed(1)} m/s`],
      ['Pen / Stretch', `${s.deepest.toFixed(2)} mm / ${(s.strain * 100).toFixed(2)}%`],
    ].map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('');
  }

  controls.update();
  renderer.render(scene, camera);
}
requestAnimationFrame(frame);
