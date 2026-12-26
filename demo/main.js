import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { SKIN_TONES } from '../src/vendor/params.js';
import { skinChromophoreProfile } from '../src/vendor/skinColor.js';
import { DNA_DIMENSIONS, GENE, RESIDUALS, decodePerson, heightAndBmi, sampleDNA } from '../src/dna.js';
import { BUILDS, muscleToneOcclusion, sculptMuscleTone } from '../src/muscleTone.js';
import { bellyButtonOcclusion, breastCleftOcclusion, buildBody, glutealCleftOcclusion, parseBody, parseFaces, sculptBreastCleft, shapeJoints } from '../src/shape.js';
import { applyBodySkinAttributes, computeSkinCurvature, createRealisticSkinMaterial } from '../src/faceLook.js';
import { paintHands, sculptRealisticHands } from '../src/handLook.js';
import { buildBellyButtonSkinData } from '../src/bellyButton.js';
import { parseRig, restBody } from '../src/rig.js';
import { computeNormals } from '../src/vendor/geometry.js';
import { generateSkinMarks, projectSkinMarks } from '../src/skinMarks.js';
import { steadyDraw } from './steadyDraw.js';

const GROUPS = [
  ['Size', { age: 'Age', stature: 'Height', mass: 'Weight for height' }],
  ['Build', { strength: 'Muscle', frame: 'Bone width', upperLower: 'Upper body to legs', shoulderHip: 'Shoulders to hips', ribcage: 'Ribcage depth', breast: 'Chest fullness' }],
  ['Fat', { waistHip: 'Waist to hips', visceral: 'Belly depth' }],
  ['Proportions', { leg: 'Leg length', torso: 'Torso length', reach: 'Arm length', hand: 'Hands', foot: 'Feet', head: 'Head' }],
  ['Other', { asymmetry: 'Left-right difference', ...Object.fromEntries(RESIDUALS.slice(0, 6).map((k, i) => [k, `Unnamed ${i + 1}`])) }],
];
const $ = (id) => document.getElementById(id);
const state = { sex: 'female', dna: new Array(DNA_DIMENSIONS).fill(0), age: 35, markSeed: 17, moleDensity: 1.0, birthmarks: 'auto', customTone: false, muscleTone: 0, bodyFat: null };
state.dna[GENE.region] = 1;
const BIRTHMARK_LABELS = { cafeAuLait: 'Café-au-lait', portWine: 'Port-wine', melanocytic: 'Melanocytic', hypopigmented: 'Hypopigmented' };

const get = async (f, type = 'arrayBuffer') => { const r = await fetch(`../model/${f}`); if (!r.ok) throw new Error(`${f}: ${r.status}`); return r[type](); };
let model, rig, faces, paint, subsurface = null, muscle = null; const bodies = {}; let need;

const renderer = new THREE.WebGLRenderer({ canvas: $('view'), antialias: true, alpha: true, preserveDrawingBuffer: true });
renderer.toneMapping = THREE.NeutralToneMapping;
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(24, 1, 0.1, 30), controls = new OrbitControls(camera, renderer.domElement);
const draw = steadyDraw(renderer, scene, camera, $('status'));
let stale = true; // nothing moves by itself here, so it is only drawn again when something has changed
controls.addEventListener('change', () => { stale = true; });
controls.target.set(0, 0.88, 0); controls.minDistance = 0.22; controls.maxDistance = 9; controls.maxPolarAngle = Math.PI * 0.55;
scene.add(new THREE.HemisphereLight(0xf4f7ff, 0x8d8478, 1.5));
for (const [x, y, z, i] of [[2.5, 3.2, 2.6, 2.3], [-3, 1.8, 1.2, 0.6], [-0.5, 2.5, -3, 1.2]]) { const l = new THREE.DirectionalLight(0xffffff, i); l.position.set(x, y, z); scene.add(l); }
const floor = new THREE.Mesh(new THREE.CircleGeometry(0.75, 64), new THREE.MeshBasicMaterial({ color: 0x7c8783, transparent: true, opacity: 0.18 }));
floor.rotation.x = -Math.PI / 2; floor.position.y = -0.001; scene.add(floor);

const suit = { value: new THREE.Vector2(1, 1) };
const suitColour = { value: new THREE.Color('#2f4a52') };
const material = createRealisticSkinMaterial([1, 1, 1], { age: 0.0, isHead: false, seed: state.markSeed, sex: state.sex });
const _baseCompile = material.onBeforeCompile;
material.onBeforeCompile = (s, r) => {
  _baseCompile(s, r);
  s.uniforms.suit = suit;
  s.uniforms.suitColour = suitColour;
  s.vertexShader = s.vertexShader
    .replace('#include <common>', '#include <common>\nattribute vec2 hem;\nattribute float skinMask;\nvarying vec2 vHem;\nvarying float vSkinMask;')
    .replace('#include <begin_vertex>', '#include <begin_vertex>\nvHem = hem;\nvSkinMask = skinMask;');
  s.fragmentShader = s.fragmentShader
    .replace('#include <common>', '#include <common>\nuniform vec2 suit;\nuniform vec3 suitColour;\nvarying vec2 vHem;\nvarying float vSkinMask;\nfloat hbLabSuitCover = 0.0;\nfloat hbLabBareSkin = 1.0;\nvec3 hbLabOrigDiffuse = vec3( 1.0 );')
    .replace('#include <color_fragment>', `#include <color_fragment>
        vec2 hemEdge = suit * smoothstep( -fwidth( vHem ), fwidth( vHem ), vHem );
        hbLabSuitCover = max( hemEdge.x, hemEdge.y );
        hbLabBareSkin = ( 1.0 - hbLabSuitCover ) * smoothstep( 0.85, 1.0, vSkinMask );
        hbLabOrigDiffuse = diffuseColor.rgb;`)
    .replace('#include <metalnessmap_fragment>', `diffuseColor.rgb = mix( hbLabOrigDiffuse, diffuseColor.rgb, hbLabBareSkin );
        diffuseColor.rgb = mix( diffuseColor.rgb, suitColour, hbLabSuitCover );
        roughnessFactor = mix( mix( 0.36, 0.78, hbLabSuitCover ), roughnessFactor, hbLabBareSkin );
        hbOilWeight *= hbLabBareSkin;
        hbTranslucency *= hbLabBareSkin;
        hbMicroCavityAO *= hbLabBareSkin;
        hbCavitySpecOcc = mix( 1.0, hbCavitySpecOcc, hbLabBareSkin );
        #include <metalnessmap_fragment>`)
    .replace('normal = hbOutMicroN;', `normal = normalize( mix( hbMacroN, hbOutMicroN, hbLabBareSkin ) );
        hbMesoN = normalize( mix( hbMacroN, hbOutMesoN, hbLabBareSkin ) );`);
};
material.customProgramCacheKey = () => 'hb-body-lab-skin-v4';
const uSkinMarkTex = material.userData.uniforms.uSkinMarkTex;
const figure = new THREE.Mesh(new THREE.BufferGeometry(), material);
const ghost = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshStandardMaterial({ color: 0x9aa5a1, roughness: 0.8 }));
const bones = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0xd2452f, depthTest: false })); bones.renderOrder = 2;
scene.add(figure, ghost, bones);

const TONES = ['#c08a68', '#e9e4dc', '#3a2a1e'].map((c) => new THREE.Color(c)); // skin, eye, iris
const activeSkinColor = new THREE.Color('#c08a68');
let cleftAo = null, breastAo = null, navelAo = null, skinMarks = null, marksDirty = true;
function paintFigure() {
  const n = model.vertices, colour = new Float32Array(n * 3), hem = new Float32Array(n * 2), skinMask = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    TONES[paint[i * 3 + 2]].toArray(colour, i * 3);
    hem[i * 2] = paint[i * 3];
    hem[i * 2 + 1] = paint[i * 3 + 1];
    skinMask[i] = paint[i * 3 + 2] === 0 ? 1 : 0;
  }
  figure.geometry.setAttribute('color', new THREE.BufferAttribute(colour, 3));
  figure.geometry.setAttribute('hem', new THREE.BufferAttribute(hem, 2));
  figure.geometry.setAttribute('skinMask', new THREE.BufferAttribute(skinMask, 1));
  const zero4 = () => new THREE.BufferAttribute(new Float32Array(n * 4), 4);
  figure.geometry.setAttribute('handCoord', zero4());
  figure.geometry.setAttribute('fingerCoord', zero4());
  figure.geometry.setAttribute('navelCoord', zero4());
  figure.geometry.setAttribute('navelMorph', zero4());
  figure.geometry.setAttribute('axillaCoord', zero4());
  figure.geometry.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(rig.skinIndex, 4));
  figure.geometry.setAttribute('skinWeight', new THREE.Float32BufferAttribute(rig.skinWeight, 4));
  cleftAo = new Float32Array(n);
  breastAo = new Float32Array(n);
  navelAo = new Float32Array(n);
}
function shadeCleft(positions, person) {
  const attr = figure.geometry.getAttribute('color');
  if (!attr || !cleftAo || !breastAo || !navelAo) return;
  glutealCleftOcclusion(positions, cleftAo);
  breastCleftOcclusion(positions, person, breastAo);
  bellyButtonOcclusion(positions, person, navelAo);
  activeSkinColor.set(state.customTone ? (SKIN_TONES[person.tone] ?? '#c08a68') : '#c08a68');
  const toneAo = person.muscleTone > 0 && muscle ? muscleToneOcclusion(muscle, person) : null;
  const col = attr.array, skin = activeSkinColor;
  for (let i = 0; i < cleftAo.length; i++) {
    if (paint[i * 3 + 2] !== 0) continue;
    const g = cleftAo[i], b = breastAo[i], nv = navelAo[i], o = i * 3;
    const a = Math.max(g, b * 0.88, nv * 0.92, toneAo ? toneAo[i] * 0.5 : 0);
    col[o] = skin.r * (1 - 0.34 * a);
    col[o + 1] = skin.g * (1 - 0.42 * a);
    col[o + 2] = skin.b * (1 - 0.44 * a);
  }
  const u = material.userData.uniforms;
  const prof = skinChromophoreProfile([skin.r, skin.g, skin.b]);
  u.uAge.value = Math.min(1, Math.max(0, (person.age - 45) / 33));
  u.uMelShield.value = prof.melaninShield;
  u.uFreckleAmt.value = 0.45 * prof.freckleBase;
  u.uSkinSeed.value = ((Math.abs(state.markSeed | 0) * 1.6180339) % 97) + 1.13;
  u.uStubbleAmt.value = person.sex === 'male' ? 0.32 : 0.0;
  attr.needsUpdate = true;
}
function syncBodySkinAttrs(geometry, positions, person) {
  const norm = geometry.getAttribute('normal');
  if (!norm) return;
  const n = positions.length / 3;
  const skinLin = [activeSkinColor.r, activeSkinColor.g, activeSkinColor.b];
  const curvature = computeSkinCurvature(positions, norm.array, faces);
  const src = Int32Array.from({ length: n }, (_, i) => i);
  const handBones = rig.names.map((_, i) => i).filter((i) => i === rig.names.indexOf('Bip01_L_Hand') || i === rig.names.indexOf('Bip01_R_Hand'));
  applyBodySkinAttributes(geometry, handBones, {
    people: { subsurface },
    trunkSource: src,
    restPositions: positions,
    person,
    skinColor: skinLin,
    curvature,
  });
  const colAttr = geometry.getAttribute('color');
  const spAttr = geometry.getAttribute('skinParam');
  if (rig && colAttr && spAttr) {
    const rest = restBody(rig, bodies[person.sex], person);
    const params = { sex: person.sex, age: person.age, seed: state.markSeed };
    const handData = sculptRealisticHands(rest.positions, faces, rig, rest.joints, params);
    const restNorms = computeNormals(rest.positions, faces);
    const proxyGeo = new THREE.BufferGeometry();
    proxyGeo.setAttribute('position', new THREE.BufferAttribute(rest.positions, 3));
    proxyGeo.setAttribute('normal', new THREE.BufferAttribute(restNorms, 3));
    const unitCol = new Float32Array(n * 3).fill(1);
    proxyGeo.setAttribute('color', new THREE.BufferAttribute(unitCol, 3));
    proxyGeo.setAttribute('skinParam', new THREE.BufferAttribute(new Float32Array(spAttr.array), 4));
    proxyGeo.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(new Uint16Array(rig.skinIndex), 4));
    proxyGeo.setAttribute('skinWeight', new THREE.Float32BufferAttribute(new Float32Array(rig.skinWeight), 4));
    proxyGeo.setIndex(new THREE.BufferAttribute(faces, 1));
    paintHands({ rig, faces, lastRestPositions: rest.positions, lastRestJoints: rest.joints }, null, proxyGeo, params, skinLin, handData);
    const hc = proxyGeo.getAttribute('handCoord');
    const fc = proxyGeo.getAttribute('fingerCoord');
    const pSp = proxyGeo.getAttribute('skinParam');
    geometry.setAttribute('handCoord', hc);
    geometry.setAttribute('fingerCoord', fc);
    for (let i = 0; i < n; i++) {
      const hm = hc.getW(i);
      if (hm <= 0.005 || paint[i * 3 + 2] !== 0) continue;
      colAttr.array[i * 3] *= unitCol[i * 3];
      colAttr.array[i * 3 + 1] *= unitCol[i * 3 + 1];
      colAttr.array[i * 3 + 2] *= unitCol[i * 3 + 2];
      spAttr.array[i * 4] = pSp.array[i * 4];
      spAttr.array[i * 4 + 1] = pSp.array[i * 4 + 1];
      spAttr.array[i * 4 + 2] = pSp.array[i * 4 + 2];
      spAttr.array[i * 4 + 3] = pSp.array[i * 4 + 3];
    }
    const { navelCoord, navelMorph } = buildBellyButtonSkinData(src, positions, colAttr.array, spAttr.array, person, null);
    geometry.setAttribute('navelCoord', new THREE.BufferAttribute(navelCoord, 4));
    geometry.setAttribute('navelMorph', new THREE.BufferAttribute(navelMorph, 4));
    colAttr.needsUpdate = true;
    spAttr.needsUpdate = true;
    proxyGeo.dispose();
  }
}
function syncSkinMarks(positions) {
  if (!model || !person) return;
  if (marksDirty || !skinMarks) {
    const prevTex = skinMarks?.texture && !skinMarks.texture.userData?.shared ? skinMarks.texture : null;
    skinMarks = generateSkinMarks({ model, faces, paint, bodies }, person, positions, {
      seed: state.markSeed,
      dna: state.dna,
      skinColor: [activeSkinColor.r, activeSkinColor.g, activeSkinColor.b],
      moleDensity: state.moleDensity,
      birthmarks: state.birthmarks === 'none' ? false : state.birthmarks,
      texture: prevTex,
    });
    uSkinMarkTex.value = skinMarks.texture;
    marksDirty = false;
  } else {
    projectSkinMarks(skinMarks, positions, faces);
  }
}
function dress() { stale = true; const on = $('swimwear').checked ? 1 : 0; suit.value.set(on, state.sex === 'female' ? on : 0); }
function place(mesh, person) {
  const g = mesh.geometry, old = g.getAttribute('position'), built = buildBody(bodies[person.sex], person, old?.array);
  sculptMuscleTone(built.positions, faces, muscle, person);
  sculptBreastCleft(built.positions, person);
  if (old) old.needsUpdate = true; else { g.setAttribute('position', new THREE.BufferAttribute(built.positions, 3)); g.setIndex(new THREE.BufferAttribute(faces, 1)); }
  if (mesh === figure) { shadeCleft(built.positions, person); syncSkinMarks(built.positions); }
  g.computeVertexNormals(); g.computeBoundingSphere();
  if (mesh === figure) syncBodySkinAttrs(g, built.positions, person);
  return built;
}
const cm = (x) => `${(x * 100).toFixed(1)} cm`;
let person;
function update() {
  stale = true;
  const kind = state.sex === 'female' ? 'woman' : 'man';
  person = decodePerson(model, state.dna, { kind, age: state.age, muscleTone: state.muscleTone, bodyFat: state.sex === 'male' ? state.bodyFat : null });
  const built = place(figure, person);
  const both = $('compare').checked;
  if (both) { const flat = new Array(DNA_DIMENSIONS).fill(0); flat[GENE.region] = 1; place(ghost, decodePerson(model, flat, { kind, age: state.age })); }
  ghost.visible = both; ghost.position.x = -0.42; figure.position.x = both ? 0.42 : 0;
  bones.visible = $('skeleton').checked; bones.position.x = figure.position.x;
  if (bones.visible) {
    const J = shapeJoints(model, person.sex, person.shape).map(([x, y, z]) => [x * built.scale, (y - built.floor) * built.scale, z * built.scale]);
    bones.geometry.setAttribute('position', new THREE.Float32BufferAttribute(model.parents.flatMap((p, i) => (p < 0 ? [] : [...J[p], ...J[i]])), 3));
  }
  const t = person.tape;
  const bmSummary = skinMarks?.birthmarks?.length
    ? skinMarks.birthmarks.map((b) => BIRTHMARK_LABELS[b.kind] ?? b.kind).join(', ')
    : 'None';
  $('facts').innerHTML = [['Age', person.age], ['Height', cm(person.height)], ['Weight', `${person.weight.toFixed(1)} kg`], ['BMI', person.bmi.toFixed(1)], ['Body fat', `${Math.round(person.fat * 100)}%`],
    ['Chest', cm(t.chest_girth)], ['Waist', cm(t.waist_girth_iliac)], ['Hips', cm(t.hip_girth)], ['Inside leg', cm(t.crotch_height)],
    ['Moles', skinMarks?.summary.moleCount ?? 0], ['Birthmark', bmSummary]].map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join('');
}
function sliders() {
  $('sliders').innerHTML = GROUPS.map(([title, genes]) => `<h2>${title}</h2>` + Object.entries(genes).map(([k, name]) => {
    const [lo, hi, step] = k === 'age' ? [18, 90, 1] : [-3, 3, 0.05];
    return `<div class="gene"><label for="g-${k}">${name}</label><input type="range" id="g-${k}" data-gene="${k}" min="${lo}" max="${hi}" step="${step}"><output for="g-${k}"></output></div>`;
  }).join('')).join('');
  $('sliders').addEventListener('input', (e) => {
    const k = e.target.dataset.gene, v = +e.target.value;
    if (k === 'age') state.age = v; else { state.dna[GENE[k]] = v; state.bodyFat = null; } // another body: back to the estimate
    show(k); schedule();
  });
}
function show(only) {
  for (const i of document.querySelectorAll('[data-gene]')) {
    const k = i.dataset.gene; if (only && k !== only) continue;
    const v = k === 'age' ? state.age : state.dna[GENE[k]];
    i.value = v; i.nextElementSibling.textContent = k === 'age' ? v : v.toFixed(1);
  }
  if (!only) {
    if ($('mole-density')) { $('mole-density').value = state.moleDensity; $('mole-density-out').textContent = `${state.moleDensity.toFixed(1)}×`; }
    if ($('birthmark-kind')) $('birthmark-kind').value = state.birthmarks;
    $('muscle-tone').value = state.muscleTone; $('muscle-tone-out').textContent = state.muscleTone.toFixed(2);
  }
}
let queued = false;
function schedule() { if (!queued) { queued = true; requestAnimationFrame(() => { queued = false; update(); }); } }
function rebuildMarks() { marksDirty = true; schedule(); }
/** The lean, semi-muscular man: his genes, with the two for height and weight set so that the sliders agree with his measures. */
async function athletic() {
  await need('male');
  const b = BUILDS.athletic, solve = (f, goal) => { let lo = -3, hi = 3; for (let i = 0; i < 40; i++) { const x = (lo + hi) / 2; if (f(x) < goal) lo = x; else hi = x; } return +((lo + hi) / 2).toFixed(2); };
  state.age = 30; state.dna = new Array(DNA_DIMENSIONS).fill(0); state.dna[GENE.region] = 1; for (const [k, v] of Object.entries(b.genes)) state.dna[GENE[k]] = v;
  const stature = solve((x) => heightAndBmi(model, 'male', state.age, x, 0).height, b.height);
  state.dna[GENE.stature] = stature; state.dna[GENE.mass] = solve((x) => heightAndBmi(model, 'male', state.age, stature, x).bmi, b.bmi);
  state.muscleTone = b.muscleTone; state.bodyFat = b.bodyFat; state.markSeed = 17; state.customTone = false; setSex('male'); show();
}
function setSex(sex) { state.sex = sex; $('muscle-tone').disabled = sex !== 'male'; marksDirty = true; for (const s of ['female', 'male']) $(s).setAttribute('aria-pressed', s === sex); dress(); schedule(); }
function look(yaw) {
  const a = (yaw * Math.PI) / 180, d = Math.max(5.1, 5.1 / Math.min(1, camera.aspect * 1.25));
  camera.position.set(Math.sin(a) * d, 1.05, Math.cos(a) * d); controls.target.set(0, 0.88, 0); controls.update();
}
function resize() {
  const { clientWidth: w, clientHeight: h } = renderer.domElement.parentElement;
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); stale = true;
}

try {
  let rigJson, rigBin;
  [model, rigJson, rigBin, faces, paint, subsurface, muscle] = await Promise.all([
    get('model.json', 'json'),
    get('rig.json', 'json'),
    get('rig.bin'),
    get('faces.bin'),
    get('paint.bin'),
    get('subsurface.bin').then((b) => new Uint8Array(b)).catch(() => null),
    get('muscle-male.bin').then((b) => new Int8Array(b)).catch(() => null),
  ]);
  rig = parseRig(rigJson, rigBin, model.vertices);
  faces = parseFaces(model, faces); paint = new Int8Array(paint);
  need = async (s) => { bodies[s] ??= parseBody(model, await get(`${s}.bin`)); };
  await Promise.all([...new Set(['female', state.sex])].map(need)); // moles are placed on her body, whoever is shown
  $('muscle-tone').disabled = state.sex !== 'male'; sliders(); show(); paintFigure(); dress(); resize(); look(20); update();
  addEventListener('resize', resize);
  $('female').onclick = () => setSex('female'); $('male').onclick = async () => { await need('male'); setSex('male'); };
  $('random').onclick = () => { state.muscleTone = 0; state.bodyFat = null; const s = (Math.random() * 2 ** 31) | 0; state.dna = sampleDNA(s); state.dna[GENE.region] = 1; state.markSeed = s || 1; state.customTone = true; marksDirty = true; state.age = decodePerson(model, state.dna, { kind: state.sex === 'female' ? 'woman' : 'man' }).age; show(); schedule(); };
  $('average').onclick = () => { state.muscleTone = 0; state.bodyFat = null; state.dna = new Array(DNA_DIMENSIONS).fill(0); state.dna[GENE.region] = 1; state.age = 35; state.markSeed = 17; state.customTone = false; marksDirty = true; show(); schedule(); };
  if ($('mole-density')) $('mole-density').oninput = (e) => { state.moleDensity = +e.target.value; $('mole-density-out').textContent = `${state.moleDensity.toFixed(1)}×`; rebuildMarks(); };
  if ($('birthmark-kind')) $('birthmark-kind').onchange = (e) => { state.birthmarks = e.target.value; rebuildMarks(); };
  if ($('reroll-marks')) $('reroll-marks').onclick = () => { state.markSeed = ((state.markSeed * 1664525 + 1013904223) >>> 0) || 1; rebuildMarks(); };
  for (const id of ['skeleton', 'compare']) $(id).onchange = schedule;
  $('swimwear').onchange = dress;
  $('athletic').onclick = athletic;
  $('muscle-tone').oninput = (e) => { state.muscleTone = +e.target.value; $('muscle-tone-out').textContent = state.muscleTone.toFixed(2); schedule(); };
  for (const b of document.querySelectorAll('[data-yaw]')) b.onclick = () => look(+b.dataset.yaw);
  renderer.setAnimationLoop(() => { controls.update(); if (stale && draw()) stale = false; });
  $('status').textContent = '';
} catch (e) {
  $('status').textContent = `The body model could not be loaded (${e.message}). Build it with tools/human-body/export.py.`;
}
Object.assign(window, { bodyLab: { state, setSex, athletic, look, update, show, rebuildMarks, get person() { return person; }, get skinMarks() { return skinMarks; } } });
