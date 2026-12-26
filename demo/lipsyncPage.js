// Interactive macro look-dev & phonetic verification lab for realistic lip sync on `human-body`.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { SKIN_TONES } from '../src/vendor/params.js';
import { createHuman, loadHumans } from '../src/character.js';
import { poseIdle } from '../src/motion.js';
import {
  VISEME_NAMES,
  analyzeAudioLipSync,
  createLipSync,
  textToLipSync,
} from '../src/lipSync.js';
import { steadyDraw } from './steadyDraw.js';

const $ = (id) => document.getElementById(id);
const query = new URLSearchParams(location.search);

const TONE_LABELS = [
  'Fair ivory', 'Light peach', 'Warm sand', 'Light olive', 'Golden tan',
  'Rich caramel', 'Warm umber', 'Deep mahogany', 'Deep ebony',
];

const PRESETS = [
  {
    id: 'genes',
    label: '47 genes intro',
    text: 'Forty-seven genes shape every adult body, from the curve of the lips to the motion of the tongue and jaw.',
  },
  {
    id: 'articulation',
    label: 'Articulation showcase',
    text: 'Please watch both smooth vowels and crisp consonants move naturally together.',
  },
  {
    id: 'bilabial',
    label: 'Bilabial & labiodental',
    text: 'Mama and papa bought five fresh peaches from the friendly farmer.',
  },
  {
    id: 'sibilant',
    label: 'Sibilants & tongue tip',
    text: 'She sells smooth seashells by the seashore while thinking through three sharp phrases.',
  },
  {
    id: 'vowels',
    label: 'Vowel sweep (aa / E / I / O / U)',
    text: 'Ah, eh, ee, oh, oo! How now, brown cow, toy boy.',
  },
  {
    id: 'arpabet',
    label: 'Custom [ARPABET]',
    text: 'Hello! [HH Y UW1 M AH0 N] [B AA1 D IY0] [S P IY1 CH] with [TH IY1 TH].',
  },
];

const EMOTIONS = {
  neutral: {},
  warm: { smile: 0.56, cheekRaise: 0.34, innerBrow: 0.10, outerBrow: 0.14 },
  concerned: { innerBrow: 0.52, browLower: 0.38, lowerLipDepress: 0.10 },
  focused: { browLower: 0.36, lidTighten: 0.24, dimpler: 0.10 },
};

const FORMANT_MAP = {
  AA: { f: [740, 1180, 2500], bw: [90, 120, 170], amp: 0.85 },
  AE: { f: [660, 1720, 2410], bw: [85, 115, 170], amp: 0.82 },
  AH: { f: [560, 1240, 2450], bw: [90, 120, 170], amp: 0.72 },
  AO: { f: [570, 880,  2410], bw: [85, 110, 160], amp: 0.84 },
  EH: { f: [530, 1840, 2480], bw: [80, 110, 165], amp: 0.80 },
  ER: { f: [490, 1350, 1690], bw: [85, 110, 150], amp: 0.76 },
  IH: { f: [400, 1990, 2550], bw: [75, 110, 170], amp: 0.76 },
  IY: { f: [290, 2320, 2980], bw: [70, 105, 175], amp: 0.80 },
  UH: { f: [440, 1020, 2240], bw: [75, 105, 160], amp: 0.70 },
  UW: { f: [310, 840,  2240], bw: [70, 100, 160], amp: 0.76 },
  M:  { f: [260, 1050, 2200], bw: [90, 160, 220], amp: 0.30, nasal: true },
  N:  { f: [280, 1350, 2400], bw: [90, 160, 220], amp: 0.28, nasal: true },
  NG: { f: [260, 1900, 2500], bw: [90, 160, 220], amp: 0.26, nasal: true },
  L:  { f: [360, 1050, 2500], bw: [80, 130, 180], amp: 0.56 },
  R:  { f: [440, 1320, 1660], bw: [80, 120, 160], amp: 0.60 },
  W:  { f: [300, 740,  2200], bw: [75, 110, 165], amp: 0.58 },
  Y:  { f: [290, 2200, 2900], bw: [75, 110, 170], amp: 0.60 },
  HH: { f: [520, 1500, 2500], bw: [120, 180, 250], amp: 0.22, noise: 0.65, noiseFreq: 1800 },
  S:  { noise: 0.90, noiseFreq: 5900, noiseBw: 1400, amp: 0.28 },
  Z:  { f: [250, 1600, 2600], bw: [100, 180, 240], noise: 0.65, noiseFreq: 5500, noiseBw: 1500, amp: 0.32 },
  SH: { noise: 0.90, noiseFreq: 3500, noiseBw: 1200, amp: 0.28 },
  ZH: { f: [260, 1600, 2400], bw: [100, 180, 240], noise: 0.62, noiseFreq: 3300, noiseBw: 1200, amp: 0.30 },
  CH: { noise: 0.95, noiseFreq: 3600, noiseBw: 1400, amp: 0.30 },
  JH: { f: [260, 1500, 2400], bw: [100, 180, 240], noise: 0.55, noiseFreq: 3400, noiseBw: 1400, amp: 0.30 },
  F:  { noise: 0.72, noiseFreq: 3900, noiseBw: 2000, amp: 0.16 },
  V:  { f: [260, 1100, 2300], bw: [100, 180, 240], noise: 0.45, noiseFreq: 3600, noiseBw: 1900, amp: 0.24 },
  TH: { noise: 0.66, noiseFreq: 4200, noiseBw: 2200, amp: 0.14 },
  DH: { f: [260, 1300, 2400], bw: [100, 180, 240], noise: 0.38, noiseFreq: 3900, noiseBw: 2200, amp: 0.24 },
  P:  { stop: true, burstFreq: 1800, amp: 0.20 },
  B:  { stop: true, f: [220, 850, 2100], bw: [120, 200, 250], burstFreq: 1600, amp: 0.22 },
  T:  { stop: true, burstFreq: 4200, amp: 0.22 },
  D:  { stop: true, f: [230, 1400, 2400], bw: [120, 200, 250], burstFreq: 3900, amp: 0.24 },
  K:  { stop: true, burstFreq: 2500, amp: 0.22 },
  G:  { stop: true, f: [220, 1200, 2200], bw: [120, 200, 250], burstFreq: 2300, amp: 0.24 },
};

/**
 * Sample-exact offline Klatt-style formant synthesizer (Rosenberg glottal pulse + 3 cascaded
 * biquad resonators + bandpass fricative noise) producing a clean synchronized PCM Float32Array
 * directly from a `textToLipSync()` track. Zero external libraries or network calls.
 */
function synthesizeFormantSpeech(track, { sampleRate = 22050, sex = 'female' } = {}) {
  const nSamples = Math.max(1, Math.ceil((track.duration + 0.08) * sampleRate));
  const out = new Float32Array(nSamples);
  const f0Base = sex === 'female' ? 198 : 118;
  const fmtScale = sex === 'female' ? 1.12 : 1.0;

  // Resonator states (3 parallel/cascade biquads + 1 noise bandpass)
  const res = [0, 1, 2, 3].map(() => ({ y1: 0, y2: 0 }));
  const stepRes = (r, x, freq, bw) => {
    const fc = Math.max(80, Math.min(sampleRate * 0.44, freq));
    const rad = Math.exp(-Math.PI * Math.max(30, bw) / sampleRate);
    const a1 = -2 * rad * Math.cos((2 * Math.PI * fc) / sampleRate);
    const a2 = rad * rad;
    const g = 1 - rad;
    const y = g * x - a1 * r.y1 - a2 * r.y2;
    r.y2 = r.y1;
    r.y1 = y;
    return y;
  };

  let phase = 0;
  let noiseSeed = 1337;
  const randNoise = () => {
    noiseSeed = (noiseSeed * 1664525 + 1013904223) >>> 0;
    return (noiseSeed / 2147483648) - 1;
  };

  let evIdx = 0;
  const events = track.events ?? [];
  let curF = [480 * fmtScale, 1450 * fmtScale, 2500 * fmtScale];
  let curBw = [85, 115, 170];
  let curAmp = 0;
  let curNoise = 0;
  let curNoiseFreq = 4200;
  let curNoiseBw = 1600;

  for (let i = 0; i < nSamples; i++) {
    const t = i / sampleRate;
    while (evIdx < events.length && events[evIdx].end < t) evIdx++;
    const ev = (evIdx < events.length && events[evIdx].start <= t && events[evIdx].end >= t)
      ? events[evIdx]
      : null;

    let tgtF = curF;
    let tgtBw = curBw;
    let tgtAmp = 0;
    let tgtNoise = 0;
    let tgtNoiseFreq = curNoiseFreq;
    let tgtNoiseBw = curNoiseBw;
    let f0 = f0Base * (1.0 - 0.14 * (t / Math.max(0.5, track.duration)));

    if (ev) {
      const prof = FORMANT_MAP[ev.phoneme] ?? FORMANT_MAP.AH;
      const dur = Math.max(0.02, ev.end - ev.start);
      const u = (t - ev.start) / dur;
      const env = Math.min(1, u / 0.16) * Math.min(1, (1 - u) / 0.18);
      if (ev.stress === 1) f0 *= 1.12;
      if (prof.f) tgtF = prof.f.map((x) => x * (prof.nasal ? 1.0 : fmtScale));
      if (prof.bw) tgtBw = prof.bw;
      if (prof.stop) {
        // Silent closure during first 68% of stop, sharp plosive burst in final 32%
        if (u > 0.68) {
          tgtNoise = 0.85 * Math.exp(-(u - 0.68) * 14);
          tgtNoiseFreq = prof.burstFreq ?? 2500;
          tgtNoiseBw = 1500;
          tgtAmp = prof.f ? (prof.amp ?? 0.2) * 0.65 : 0;
        } else {
          tgtAmp = prof.f ? 0.10 * env : 0;
          tgtNoise = 0;
        }
      } else {
        tgtAmp = (prof.f ? (prof.amp ?? 0.5) : 0) * env;
        tgtNoise = (prof.noise ?? 0) * (prof.amp ?? 0.28) * env * 1.4;
        if (prof.noiseFreq) tgtNoiseFreq = prof.noiseFreq;
        if (prof.noiseBw) tgtNoiseBw = prof.noiseBw;
      }
    }

    const sm = 0.0028;
    for (let k = 0; k < 3; k++) {
      curF[k] += (tgtF[k] - curF[k]) * sm;
      curBw[k] += (tgtBw[k] - curBw[k]) * sm;
    }
    curAmp += (tgtAmp - curAmp) * 0.0055;
    curNoise += (tgtNoise - curNoise) * 0.014;
    curNoiseFreq += (tgtNoiseFreq - curNoiseFreq) * 0.008;
    curNoiseBw += (tgtNoiseBw - curNoiseBw) * 0.008;

    // Rosenberg glottal pulse train
    phase += f0 / sampleRate;
    if (phase >= 1) phase -= 1;
    let glot = 0;
    if (phase < 0.42) glot = 0.5 * (1 - Math.cos((Math.PI * phase) / 0.42));
    else if (phase < 0.60) glot = Math.cos((Math.PI * (phase - 0.42)) / 0.36);

    const voiced = (
      stepRes(res[0], glot, curF[0], curBw[0]) * 1.0 +
      stepRes(res[1], glot, curF[1], curBw[1]) * 0.58 +
      stepRes(res[2], glot, curF[2], curBw[2]) * 0.32
    ) * curAmp * 0.52;

    const fric = stepRes(res[3], randNoise(), curNoiseFreq, curNoiseBw) * curNoise * 0.85;
    out[i] = Math.tanh((voiced + fric) * 1.35) * 0.72;
  }
  return { samples: out, sampleRate };
}

const state = {
  sex: query.get('sex') === 'male' ? 'male' : 'female',
  seed: +(query.get('seed') ?? 55),
  toneIndex: query.get('tone') != null ? +query.get('tone') : 2,
  emotion: 'neutral',
  mode: 'hybrid',
  rate: 1.0,
  intensity: 1.0,
  focus: query.get('focus') ?? 'mouth',
  holdViseme: null,
  time: 0,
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

const camera = new THREE.PerspectiveCamera(22, 1, 0.03, 25);
const draw = steadyDraw(renderer, scene, camera, $('status'));
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.minDistance = 0.14;
controls.maxDistance = 6.0;
controls.maxPolarAngle = Math.PI * 0.62;

// Studio softbox PMREM so teeth enamel, wet tongue, corneas, and lip gloss read crisply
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
let lipSync = null;
let audioCtx = null;
let activeAudioNode = null;
let micStream = null;
let scrubbing = false;
const visemeButtons = new Map();

function ensureAudioContext() {
  const AC = globalThis.AudioContext || globalThis.webkitAudioContext;
  if (!AC) return null;
  if (!audioCtx) audioCtx = new AC();
  if (audioCtx.state === 'suspended') audioCtx.resume().catch(() => {});
  return audioCtx;
}

function stopPlaybackAudio() {
  if (activeAudioNode) {
    try { activeAudioNode.stop(); } catch { /* noop */ }
    try { activeAudioNode.disconnect(); } catch { /* noop */ }
    activeAudioNode = null;
  }
  if (globalThis.speechSynthesis) {
    try { globalThis.speechSynthesis.cancel(); } catch { /* noop */ }
  }
  if (micStream) {
    micStream.getTracks().forEach((t) => t.stop());
    micStream = null;
    $('mic').setAttribute('aria-pressed', 'false');
    $('mic').textContent = 'Live Mic';
  }
}

function playPcmBuffer(samples, sampleRate) {
  const ctx = ensureAudioContext();
  if (!ctx) return;
  const buf = ctx.createBuffer(1, samples.length, sampleRate);
  buf.getChannelData(0).set(samples);
  const src = ctx.createBufferSource();
  src.buffer = buf;
  src.connect(ctx.destination);
  src.start();
  activeAudioNode = src;
}

function focusCamera(name = state.focus) {
  state.focus = name;
  if (!actor || !lipSync) return;
  actor.root.updateWorldMatrix(true, true);
  const lm = lipSync.face.landmarks;
  const mouthW = new THREE.Vector3(lipSync.face.mouthMidX, lipSync.face.mouthY, lipSync.face.mouthZ);
  actor.character.rig.localToWorld(mouthW);
  const eyeW = new THREE.Vector3(lipSync.face.mouthMidX, lm.eyeY, lipSync.face.mouthZ);
  actor.character.rig.localToWorld(eyeW);
  const mx = mouthW.x;
  const my = mouthW.y;
  const mz = mouthW.z;
  const ey = eyeW.y;

  if (name === 'mouth') {
    controls.target.set(mx, my, mz - 0.01);
    camera.position.set(mx + 0.05, my + 0.008, mz + 0.30);
  } else if (name === 'portrait') {
    controls.target.set(mx, (ey + my) * 0.5, mz - 0.03);
    camera.position.set(mx + 0.14, ey + 0.01, mz + 0.68);
  } else if (name === 'threequarter') {
    controls.target.set(mx, my + 0.025, mz - 0.02);
    camera.position.set(mx + 0.28, my + 0.035, mz + 0.42);
  } else if (name === 'profile') {
    controls.target.set(mx, my + 0.02, mz - 0.03);
    camera.position.set(mx + 0.46, my + 0.025, mz + 0.02);
  } else {
    controls.target.set(0, 0.90, 0);
    camera.position.set(0.75, 1.15, 4.8);
  }
  controls.update();
}

function buildActor() {
  stopPlaybackAudio();
  if (lipSync) { lipSync.dispose(); lipSync = null; }
  if (actor) { actor.dispose(); actor = null; }

  const isFemale = state.sex === 'female';
  actor = createHuman(people, {
    parent: scene,
    kind: isFemale ? 'woman' : 'man',
    seed: state.seed,
    age: isFemale ? 28 : 31,
    bmi: isFemale ? 21.6 : 23.8,
    params: {
      skin: SKIN_TONES[state.toneIndex] ?? SKIN_TONES[2],
      hair: { style: isFemale ? 'long' : 'sidepart', color: isFemale ? '#4a3122' : '#2d231c' },
      beard: isFemale ? 'none' : 'none',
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
  poseIdle(actor, 0);
  actor.character.human.solve();

  lipSync = createLipSync(people, actor, {
    autoBlink: true,
    naturalMotion: true,
    intensity: state.intensity,
  });
  lipSync.setExpression(EMOTIONS[state.emotion] ?? {});
  if (state.holdViseme) lipSync.setViseme(state.holdViseme, 1);
  lipSync.update(0);
  focusCamera(state.focus);
}

function populateUI() {
  $('tone').innerHTML = TONE_LABELS.map((label, i) => `<option value="${i}"${i === state.toneIndex ? ' selected' : ''}>${label}</option>`).join('');
  $('preset').innerHTML = PRESETS.map((p) => `<option value="${p.id}">${p.label}</option>`).join('');
  $('script').value = PRESETS[0].text;

  const grid = $('visemes');
  grid.innerHTML = '';
  for (const name of VISEME_NAMES) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.textContent = name;
    btn.dataset.viseme = name;
    btn.setAttribute('aria-pressed', 'false');
    btn.onclick = () => toggleViseme(name);
    grid.appendChild(btn);
    visemeButtons.set(name, btn);
  }
}

function syncVisemeButtons() {
  for (const [name, btn] of visemeButtons.entries()) {
    btn.setAttribute('aria-pressed', String(state.holdViseme === name));
    btn.dataset.active = String(lipSync?.state.viseme === name);
  }
}

function toggleViseme(name) {
  stopPlaybackAudio();
  if (state.holdViseme === name) {
    state.holdViseme = null;
    lipSync?.setViseme(null);
  } else {
    state.holdViseme = name;
    lipSync?.setViseme(name, 1);
  }
  syncVisemeButtons();
}

function speakCurrent() {
  if (!lipSync) return;
  stopPlaybackAudio();
  state.holdViseme = null;
  const text = $('script').value.trim();
  if (!text) return;

  const rate = state.rate;
  const intensity = state.intensity;
  const mode = state.mode;

  if (mode === 'text') {
    const tr = lipSync.speakText(text, { rate, intensity });
    updateTimelineMax(tr.duration);
    $('status').textContent = `Playing silent G2P timeline (${tr.duration.toFixed(2)} s).`;
  } else if (mode === 'tts') {
    const tr = lipSync.speakText(text, { rate, intensity });
    updateTimelineMax(tr.duration);
    if (globalThis.speechSynthesis) {
      const utt = new SpeechSynthesisUtterance(text);
      utt.rate = rate;
      globalThis.speechSynthesis.speak(utt);
      $('status').textContent = `Playing browser TTS + G2P (${tr.duration.toFixed(2)} s).`;
    } else {
      $('status').textContent = 'Browser speechSynthesis unavailable; playing silent G2P timeline.';
    }
  } else {
    const g2p = textToLipSync(text, { rate });
    const pcm = synthesizeFormantSpeech(g2p, { sex: state.sex });
    const tr = mode === 'hybrid'
      ? lipSync.speakAudio(pcm, { text, intensity })
      : lipSync.speakAudio(pcm, { intensity });
    playPcmBuffer(pcm.samples, pcm.sampleRate);
    updateTimelineMax(tr.duration);
    $('status').textContent = mode === 'hybrid'
      ? `Playing formant voice with hybrid text+audio sync (${tr.duration.toFixed(2)} s).`
      : `Playing formant voice with pure acoustic sync (${tr.duration.toFixed(2)} s).`;
  }
  syncVisemeButtons();
}

function updateTimelineMax(dur) {
  const tl = $('timeline');
  tl.max = String(Math.max(0.1, dur));
  tl.value = '0';
  $('timeline-out').textContent = '0.00 s';
}

function resize() {
  const { clientWidth: w, clientHeight: h } = renderer.domElement.parentElement;
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}

async function init() {
  populateUI();
  resize();
  addEventListener('resize', resize);
  people = await loadHumans(undefined, { sexes: [state.sex] });
  buildActor();
  $('status').textContent = '';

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
  $('emotion').onchange = (e) => {
    state.emotion = e.target.value;
    lipSync?.setExpression(EMOTIONS[state.emotion] ?? {});
  };
  $('preset').onchange = (e) => {
    const p = PRESETS.find((x) => x.id === e.target.value);
    if (p) $('script').value = p.text;
  };
  $('mode').onchange = (e) => { state.mode = e.target.value; };
  $('rate').oninput = (e) => {
    state.rate = +e.target.value;
    $('rate-out').textContent = `${state.rate.toFixed(2)}×`;
  };
  $('intensity').oninput = (e) => {
    state.intensity = +e.target.value;
    $('intensity-out').textContent = `${state.intensity.toFixed(2)}×`;
    lipSync?.setIntensity(state.intensity);
  };
  $('timeline').oninput = (e) => {
    scrubbing = true;
    const t = +e.target.value;
    $('timeline-out').textContent = `${t.toFixed(2)} s`;
    state.holdViseme = null;
    lipSync?.setViseme(null);
    lipSync?.seek(t);
    syncVisemeButtons();
  };
  $('timeline').onchange = () => { scrubbing = false; };

  $('speak').onclick = speakCurrent;
  $('stop').onclick = () => {
    stopPlaybackAudio();
    state.holdViseme = null;
    lipSync?.stop();
    syncVisemeButtons();
    $('status').textContent = '';
  };

  $('mic').onclick = async () => {
    if (micStream) {
      stopPlaybackAudio();
      lipSync?.disconnectAudio();
      $('status').textContent = '';
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const ctx = ensureAudioContext();
      micStream = stream;
      state.holdViseme = null;
      lipSync.connectAudio(stream, { audioContext: ctx });
      $('mic').setAttribute('aria-pressed', 'true');
      $('mic').textContent = 'Stop Mic';
      $('status').textContent = 'Listening to live microphone input…';
    } catch (err) {
      $('status').textContent = `Microphone unavailable: ${err.message}`;
    }
  };

  $('audio-file').onchange = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      stopPlaybackAudio();
      state.holdViseme = null;
      const ctx = ensureAudioContext();
      const arr = await file.arrayBuffer();
      const decoded = await ctx.decodeAudioData(arr);
      const text = state.mode === 'hybrid' ? $('script').value.trim() : '';
      const tr = lipSync.speakAudio(decoded, text ? { text, intensity: state.intensity } : { intensity: state.intensity });
      const src = ctx.createBufferSource();
      src.buffer = decoded;
      src.connect(ctx.destination);
      src.start();
      activeAudioNode = src;
      updateTimelineMax(tr.duration);
      $('status').textContent = `Playing ${file.name} (${tr.duration.toFixed(2)} s).`;
    } catch (err) {
      $('status').textContent = `Could not decode audio: ${err.message}`;
    }
  };

  for (const b of document.querySelectorAll('[data-focus]')) {
    b.onclick = () => focusCamera(b.dataset.focus);
  }

  let last = performance.now();
  renderer.setAnimationLoop((now) => {
    const dt = Math.min(0.05, Math.max(0.001, (now - last) / 1000));
    last = now;
    state.time += dt;
    if (actor) {
      poseIdle(actor, state.time * 0.85);
      actor.character.human.solve();
    }
    if (lipSync) {
      const st = lipSync.update(dt);
      $('hud').innerHTML = `Viseme: <strong>${st.viseme}</strong> · Phone: <strong>${st.phoneme}</strong>`;
      if (!scrubbing && st.duration > 0 && st.speaking) {
        $('timeline').value = String(Math.min(st.duration, st.time));
        $('timeline-out').textContent = `${st.time.toFixed(2)} s`;
      }
      syncVisemeButtons();
    }
    controls.update();
    draw();
  });

  if (query.get('viseme')) toggleViseme(query.get('viseme'));
}

init().catch((err) => {
  $('status').textContent = `Failed to initialize lip sync lab: ${err.message}`;
});

Object.assign(window, {
  lipSyncLab: {
    state,
    get actor() { return actor; },
    get lipSync() { return lipSync; },
    speakCurrent,
    holdViseme: toggleViseme,
    focusCamera,
    analyzeAudioLipSync,
    textToLipSync,
  },
});
