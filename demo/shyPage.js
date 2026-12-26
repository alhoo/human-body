// Interactive studio lab for "The look and the shy beat" on `human-body`.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { SKIN_TONES } from '../src/vendor/params.js';
import { createHuman, loadHumans } from '../src/character.js';
import { SHY_BEAT_DURATION, SHY_BEAT_STAGES, createShyLook } from '../src/shyLook.js';
import { steadyDraw } from './steadyDraw.js';

const $ = (id) => document.getElementById(id);
const query = new URLSearchParams(location.search);

const TONE_LABELS = [
  'Fair ivory', 'Light peach', 'Warm sand', 'Light olive', 'Golden tan',
  'Rich caramel', 'Warm umber', 'Deep mahogany', 'Deep ebony',
];

const state = {
  sex: query.get('sex') === 'male' ? 'male' : 'female',
  seed: +(query.get('seed') ?? 17),
  toneIndex: query.get('tone') != null ? +query.get('tone') : 1,
  focus: query.get('focus') ?? 'bust',
  mode: query.get('mode') ?? 'look',
  targetMode: 'camera',
  side: -1,
  faceChannels: query.get('face') !== '0',
  loopBeat: false,
  paused: false,
  pointerX: 0,
  pointerY: 1.55,
  manualX: 0,
  manualY: 1.55,
};

const canvas = $('view');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.06;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;

const dark = matchMedia('(prefers-color-scheme: dark)').matches;
const scene = new THREE.Scene();
scene.background = new THREE.Color(dark ? 0x1e2425 : 0xdde1df);

const camera = new THREE.PerspectiveCamera(22, 1, 0.05, 25);
const draw = steadyDraw(renderer, scene, camera, $('status'));
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.minDistance = 0.25;
controls.maxDistance = 6.0;
controls.maxPolarAngle = Math.PI * 0.62;

// Studio softbox PMREM so iris reflections, skin sheen, and cheek blush read clearly
{
  const studio = new THREE.Scene();
  studio.add(new THREE.Mesh(
    new THREE.SphereGeometry(16, 24, 12),
    new THREE.MeshBasicMaterial({ color: new THREE.Color(0.08, 0.09, 0.11), side: THREE.BackSide }),
  ));
  for (const [x, y, z, w, h, col] of [
    [-3.4, 3.0, 4.6, 4.0, 5.2, [22, 20.5, 19]],
    [5.0, 2.2, 2.6, 3.0, 5.0, [2.4, 2.8, 3.5]],
    [-1.6, 4.5, -5.0, 4.6, 3.4, [3.2, 3.8, 4.8]],
  ]) {
    const card = new THREE.Mesh(
      new THREE.PlaneGeometry(w, h),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(...col), side: THREE.DoubleSide }),
    );
    card.position.set(x, y, z);
    card.lookAt(0, 1.45, 0);
    studio.add(card);
  }
  scene.environment = new THREE.PMREMGenerator(renderer).fromScene(studio, 0.014).texture;
  scene.environmentIntensity = 0.34;
}

scene.add(new THREE.HemisphereLight(0xf3f6ff, 0x8b8175, 0.95));
const keyLight = new THREE.DirectionalLight(0xfff3e6, 2.55);
keyLight.position.set(-2.2, 2.6, 3.0);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(2048, 2048);
Object.assign(keyLight.shadow.camera, { left: -1.4, right: 1.4, top: 2.1, bottom: -0.2, near: 0.5, far: 9 });
keyLight.shadow.bias = -0.00025;
keyLight.shadow.normalBias = 0.006;
scene.add(keyLight);

const fillLight = new THREE.DirectionalLight(0xc8daf4, 0.78);
fillLight.position.set(2.4, 1.9, 2.4);
const rimLight = new THREE.DirectionalLight(0xd4e5ff, 1.05);
rimLight.position.set(-1.5, 2.6, -2.8);
scene.add(fillLight, rimLight);

const floor = new THREE.Mesh(
  new THREE.CircleGeometry(1.4, 64),
  new THREE.MeshStandardMaterial({ color: dark ? 0x2d3536 : 0xc5cbc8, roughness: 0.92 }),
);
floor.rotation.x = -Math.PI / 2;
floor.receiveShadow = true;
scene.add(floor);

let people = null;
let actor = null;
let shyLook = null;
let scrubbing = false;
const targetVec = new THREE.Vector3(0, 1.55, 1.6);
const stageButtons = new Map();

function syncModeButtons() {
  const m = shyLook?.state.mode ?? state.mode;
  $('mode-idle').setAttribute('aria-pressed', String(m === 'idle'));
  $('mode-look').setAttribute('aria-pressed', String(m === 'look'));
  $('mode-beat').setAttribute('aria-pressed', String(m === 'beat'));
}

function syncStageButtons() {
  const activeStage = shyLook?.state.mode === 'beat' ? shyLook.state.stage : 0;
  for (const [idx, btn] of stageButtons.entries()) {
    btn.setAttribute('aria-pressed', String(idx === activeStage));
  }
}

function syncViewerTarget() {
  if (!shyLook) return;
  if (state.targetMode === 'camera') {
    targetVec.copy(camera.position);
  } else if (state.targetMode === 'pointer') {
    targetVec.set(state.pointerX, state.pointerY, 1.45);
  } else {
    targetVec.set(state.manualX, state.manualY, 1.25);
  }
  shyLook.setTarget(targetVec);
}

function focusCamera(name = state.focus) {
  state.focus = name;
  if (!actor) return;
  actor.root.updateWorldMatrix(true, true);
  const headBone = actor.character.human.byName.Bip01_Head;
  const hPos = new THREE.Vector3();
  if (headBone) headBone.getWorldPosition(hPos);
  else hPos.set(0, 1.52, 0);

  if (name === 'face') {
    controls.target.set(hPos.x, hPos.y + 0.06, hPos.z + 0.02);
    camera.position.set(hPos.x + 0.06, hPos.y + 0.08, hPos.z + 0.62);
  } else if (name === 'bust') {
    controls.target.set(hPos.x, hPos.y - 0.04, hPos.z);
    camera.position.set(hPos.x + 0.14, hPos.y + 0.03, hPos.z + 1.25);
  } else if (name === 'threequarter') {
    controls.target.set(hPos.x, hPos.y - 0.06, hPos.z);
    camera.position.set(hPos.x + 0.72, hPos.y + 0.05, hPos.z + 1.22);
  } else {
    controls.target.set(0, 0.92, 0);
    camera.position.set(0.42, 1.18, 4.4);
  }
  controls.update();
}

function buildActor() {
  if (shyLook) { shyLook.dispose(); shyLook = null; }
  if (actor) { actor.dispose(); actor = null; }

  const isFemale = state.sex === 'female';
  actor = createHuman(people, {
    parent: scene,
    kind: isFemale ? 'woman' : 'man',
    seed: state.seed,
    age: isFemale ? 27 : 29,
    bmi: isFemale ? 21.4 : 23.5,
    params: {
      skin: SKIN_TONES[state.toneIndex] ?? SKIN_TONES[1],
      hair: { style: isFemale ? 'bob' : 'sidepart', color: isFemale ? '#4a3122' : '#2d231c' },
      beard: 'none',
      eyes: isFemale ? '#4a3120' : '#354840',
      ...(isFemale ? { lipTint: '#a14b48' } : {}),
    },
    outfit: {
      top: { type: isFemale ? 'tank' : 'tee', color: isFemale ? '#cfc2b4' : '#4a5a5c' },
      bottom: { type: 'trousers', color: '#2b323b' },
      shoes: { type: 'sneakers', color: '#ece8e0', sole: '#f5f2eb' },
    },
  });
  actor.root.scale.setScalar(1 / actor.scaleFactor);

  shyLook = createShyLook(people, actor, {
    side: state.side,
    mode: state.mode,
    faceChannels: state.faceChannels,
    loopBeat: state.loopBeat,
    autoNotice: state.mode === 'look',
  });
  shyLook.update(0);
  focusCamera(state.focus);
  syncViewerTarget();
  shyLook.update(0);
  syncModeButtons();
  syncStageButtons();
}

function populateUI() {
  $('tone').innerHTML = TONE_LABELS.map((label, i) => `<option value="${i}"${i === state.toneIndex ? ' selected' : ''}>${label}</option>`).join('');
  $('face-channels').checked = state.faceChannels;
  $('loop-beat').checked = state.loopBeat;

  const list = $('stages');
  list.innerHTML = '';
  for (const st of SHY_BEAT_STAGES) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.setAttribute('aria-pressed', 'false');
    btn.innerHTML = `<span class="idx">${st.index}</span><span>${st.label}</span><span class="t">${st.start.toFixed(1)}s</span>`;
    btn.onclick = () => {
      if (!shyLook) return;
      state.mode = 'beat';
      state.paused = true;
      shyLook.pauseBeat();
      const mid = (st.start + st.end) * 0.5;
      shyLook.seekBeat(mid);
      $('timeline').value = String(mid);
      $('timeline-out').textContent = `${mid.toFixed(2)} s`;
      syncModeButtons();
      syncStageButtons();
    };
    list.appendChild(btn);
    stageButtons.set(st.index, btn);
  }
}

function resize() {
  const { clientWidth: w, clientHeight: h } = renderer.domElement.parentElement;
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}

function updateHud(st) {
  const deg = (r) => `${Math.round((r * 180) / Math.PI)}°`;
  const blushPct = `${Math.round(st.blush * 100)}%`;
  const modeLabel = st.mode === 'beat' ? `Beat ${st.stage}/7` : (st.mode === 'look' ? 'Look' : 'Soft-focus');
  $('hud').innerHTML = `${modeLabel} · Head: <strong>${deg(st.headYaw)}</strong> · Blush: <strong>${blushPct}</strong>`;
}

async function init() {
  populateUI();
  resize();
  addEventListener('resize', resize);
  people = await loadHumans(undefined, { sexes: [state.sex] });
  buildActor();
  $('status').textContent = '';

  const tParam = query.get('t');
  if (query.get('mode') === 'beat') {
    state.mode = 'beat';
    shyLook.triggerShyBeat({ side: state.side, loop: state.loopBeat });
    if (tParam != null) {
      state.paused = true;
      shyLook.pauseBeat();
      shyLook.seekBeat(+tParam);
      $('timeline').value = String(+tParam);
      $('timeline-out').textContent = `${(+tParam).toFixed(2)} s`;
    }
    syncModeButtons();
    syncStageButtons();
  }

  $('female').onclick = () => {
    state.sex = 'female';
    $('female').setAttribute('aria-pressed', 'true');
    $('male').setAttribute('aria-pressed', 'false');
    buildActor();
  };
  $('male').onclick = async () => {
    await people.load('male');
    state.sex = 'male';
    $('female').setAttribute('aria-pressed', 'false');
    $('male').setAttribute('aria-pressed', 'true');
    buildActor();
  };
  $('random').onclick = () => {
    state.seed = ((state.seed * 1664525 + 1013904223) >>> 0) % 9999 + 1;
    buildActor();
  };
  $('tone').onchange = (e) => {
    state.toneIndex = +e.target.value;
    buildActor();
  };

  $('mode-idle').onclick = () => {
    state.mode = 'idle';
    shyLook?.resetNeutral();
    syncModeButtons();
    syncStageButtons();
  };
  $('mode-look').onclick = () => {
    state.mode = 'look';
    shyLook?.setMode('look');
    shyLook?.noticeNow();
    syncModeButtons();
    syncStageButtons();
  };
  $('mode-beat').onclick = () => {
    state.mode = 'beat';
    state.paused = false;
    shyLook?.triggerShyBeat({ side: state.side, loop: state.loopBeat });
    syncModeButtons();
    syncStageButtons();
  };

  $('target-mode').onchange = (e) => {
    state.targetMode = e.target.value;
    $('manual-sliders').hidden = state.targetMode !== 'manual';
    syncViewerTarget();
  };
  $('viewer-x').oninput = (e) => {
    state.manualX = +e.target.value;
    $('viewer-x-out').textContent = `${state.manualX.toFixed(2)} m`;
    syncViewerTarget();
  };
  $('viewer-y').oninput = (e) => {
    state.manualY = +e.target.value;
    $('viewer-y-out').textContent = `${state.manualY.toFixed(2)} m`;
    syncViewerTarget();
  };
  canvas.addEventListener('pointermove', (e) => {
    if (state.targetMode !== 'pointer') return;
    const rect = canvas.getBoundingClientRect();
    const nx = ((e.clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1;
    const ny = -(((e.clientY - rect.top) / Math.max(1, rect.height)) * 2 - 1);
    state.pointerX = nx * 1.1;
    state.pointerY = 1.48 + ny * 0.45;
  });

  $('notice').onclick = () => {
    state.mode = 'look';
    shyLook?.noticeNow();
    syncModeButtons();
    syncStageButtons();
  };
  $('face-channels').onchange = (e) => {
    state.faceChannels = e.target.checked;
    shyLook?.setFaceChannels(state.faceChannels);
  };

  $('play-beat').onclick = () => {
    state.mode = 'beat';
    state.paused = false;
    shyLook?.triggerShyBeat({ side: state.side, loop: state.loopBeat });
    syncModeButtons();
    syncStageButtons();
  };
  $('pause-beat').onclick = () => {
    if (!shyLook) return;
    state.paused = !state.paused;
    if (state.paused) shyLook.pauseBeat();
    else shyLook.resumeBeat();
    $('pause-beat').textContent = state.paused ? 'Resume' : 'Pause';
  };
  $('reset').onclick = () => {
    state.mode = 'idle';
    state.paused = false;
    $('pause-beat').textContent = 'Pause';
    shyLook?.resetNeutral();
    $('timeline').value = '0';
    $('timeline-out').textContent = '0.00 s';
    syncModeButtons();
    syncStageButtons();
  };
  $('side-right').onclick = () => {
    state.side = -1;
    $('side-right').setAttribute('aria-pressed', 'true');
    $('side-left').setAttribute('aria-pressed', 'false');
    shyLook?.setSide(-1);
  };
  $('side-left').onclick = () => {
    state.side = 1;
    $('side-right').setAttribute('aria-pressed', 'false');
    $('side-left').setAttribute('aria-pressed', 'true');
    shyLook?.setSide(1);
  };
  $('loop-beat').onchange = (e) => {
    state.loopBeat = e.target.checked;
    shyLook?.setLoop(state.loopBeat);
  };
  $('timeline').oninput = (e) => {
    scrubbing = true;
    const t = +e.target.value;
    $('timeline-out').textContent = `${t.toFixed(2)} s`;
    state.mode = 'beat';
    state.paused = true;
    $('pause-beat').textContent = 'Resume';
    shyLook?.pauseBeat();
    shyLook?.seekBeat(t);
    syncModeButtons();
    syncStageButtons();
  };
  $('timeline').onchange = () => { scrubbing = false; };

  for (const b of document.querySelectorAll('[data-focus]')) {
    b.onclick = () => focusCamera(b.dataset.focus);
  }

  let last = performance.now();
  renderer.setAnimationLoop((now) => {
    const dt = Math.min(0.05, Math.max(0.001, (now - last) / 1000));
    last = now;
    controls.update();
    if (shyLook) {
      syncViewerTarget();
      const st = shyLook.update(dt);
      updateHud(st);
      if (!scrubbing && st.mode === 'beat') {
        $('timeline').value = String(Math.min(SHY_BEAT_DURATION, st.beatTime));
        $('timeline-out').textContent = `${st.beatTime.toFixed(2)} s`;
      }
      syncStageButtons();
    }
    draw();
  });
}

init().catch((err) => {
  $('status').textContent = `Failed to initialize shy look lab: ${err.message}`;
});

Object.assign(window, {
  shyLab: {
    state,
    get actor() { return actor; },
    get shyLook() { return shyLook; },
    focusCamera,
    setTarget(x, y, z) {
      state.targetMode = 'manual';
      $('target-mode').value = 'manual';
      $('manual-sliders').hidden = false;
      state.manualX = x;
      state.manualY = y;
      if (typeof z === 'number') targetVec.set(x, y, z);
      syncViewerTarget();
    },
    seekBeat(t) {
      state.mode = 'beat';
      state.paused = true;
      shyLook?.pauseBeat();
      const st = shyLook?.seekBeat(t);
      $('timeline').value = String(t);
      $('timeline-out').textContent = `${Number(t).toFixed(2)} s`;
      syncModeButtons();
      syncStageButtons();
      return st;
    },
    triggerShyBeat(opts) {
      state.mode = 'beat';
      state.paused = false;
      shyLook?.triggerShyBeat(opts);
      syncModeButtons();
      syncStageButtons();
    },
  },
});
