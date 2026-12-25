import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { NOISE_GLSL } from '../src/vendor/meshUtils.js';
import { SKIN_TONES } from '../src/vendor/params.js';
import { DNA_DIMENSIONS, GENE, RESIDUALS, decodePerson, sampleDNA } from '../src/dna.js';
import { bellyButtonOcclusion, breastCleftOcclusion, buildBody, glutealCleftOcclusion, parseBody, parseFaces, sculptBreastCleft, shapeJoints } from '../src/shape.js';
import { SKIN_MARK_GLSL, emptySkinMarksTexture, generateSkinMarks, projectSkinMarks } from '../src/skinMarks.js';

const GROUPS = [
  ['Size', { age: 'Age', stature: 'Height', mass: 'Weight for height' }],
  ['Build', { strength: 'Muscle', frame: 'Bone width', upperLower: 'Upper body to legs', shoulderHip: 'Shoulders to hips', ribcage: 'Ribcage depth', breast: 'Chest fullness' }],
  ['Fat', { waistHip: 'Waist to hips', visceral: 'Belly depth' }],
  ['Proportions', { leg: 'Leg length', torso: 'Torso length', reach: 'Arm length', hand: 'Hands', foot: 'Feet', head: 'Head' }],
  ['Other', { asymmetry: 'Left-right difference', ...Object.fromEntries(RESIDUALS.slice(0, 6).map((k, i) => [k, `Unnamed ${i + 1}`])) }],
];
const $ = (id) => document.getElementById(id);
const state = { sex: 'female', dna: new Array(DNA_DIMENSIONS).fill(0), age: 35, markSeed: 17, moleDensity: 1.0, birthmarks: 'auto', customTone: false };
state.dna[GENE.region] = 1;
const BIRTHMARK_LABELS = { cafeAuLait: 'Café-au-lait', portWine: 'Port-wine', melanocytic: 'Melanocytic', hypopigmented: 'Hypopigmented' };

const get = async (f, type = 'arrayBuffer') => { const r = await fetch(`../model/${f}`); if (!r.ok) throw new Error(`${f}: ${r.status}`); return r[type](); };
let model, faces, paint; const bodies = {};

const renderer = new THREE.WebGLRenderer({ canvas: $('view'), antialias: true, alpha: true, preserveDrawingBuffer: true });
renderer.toneMapping = THREE.NeutralToneMapping;
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(24, 1, 0.1, 30), controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0.88, 0); controls.minDistance = 0.6; controls.maxDistance = 9; controls.maxPolarAngle = Math.PI * 0.55;
scene.add(new THREE.HemisphereLight(0xf4f7ff, 0x8d8478, 1.5));
for (const [x, y, z, i] of [[2.5, 3.2, 2.6, 2.3], [-3, 1.8, 1.2, 0.6], [-0.5, 2.5, -3, 1.2]]) { const l = new THREE.DirectionalLight(0xffffff, i); l.position.set(x, y, z); scene.add(l); }
const floor = new THREE.Mesh(new THREE.CircleGeometry(0.75, 64), new THREE.MeshBasicMaterial({ color: 0x7c8783, transparent: true, opacity: 0.18 }));
floor.rotation.x = -Math.PI / 2; floor.position.y = -0.001; scene.add(floor);

const suit = { value: new THREE.Vector2(1, 1) };
const uSkinMarkTex = { value: emptySkinMarksTexture() };
const material = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.62 });
material.onBeforeCompile = (s) => { // swimwear + sub-millimetre procedural moles & birthmarks with 3D physical relief
  s.uniforms.suit = suit; s.uniforms.suitColour = { value: new THREE.Color('#2f4a52') };
  s.uniforms.uSkinMarkTex = uSkinMarkTex;
  s.vertexShader = s.vertexShader
    .replace('#include <common>', '#include <common>\nattribute vec2 hem;\nattribute float skinMask;\nvarying vec2 vHem;\nvarying vec3 vRestP;\nvarying float vSkinMask;')
    .replace('#include <begin_vertex>', '#include <begin_vertex>\nvHem = hem;\nvRestP = position;\nvSkinMask = skinMask;');
  s.fragmentShader = s.fragmentShader
    .replace('#include <common>', `#include <common>
uniform vec2 suit;
uniform vec3 suitColour;
varying vec2 vHem;
varying vec3 vRestP;
varying float vSkinMask;
${NOISE_GLSL}
${SKIN_MARK_GLSL}
vec4 hbMarkVal;
float hbMarkPoreKeep;
vec3 hbPerturbMarkHeight( vec3 surfPos, vec3 surfNorm, float h, float faceDir ) {
  vec3 vSigmaX = dFdx( surfPos );
  vec3 vSigmaY = dFdy( surfPos );
  vec3 R1 = cross( vSigmaY, surfNorm );
  vec3 R2 = cross( surfNorm, vSigmaX );
  float fDet = dot( vSigmaX, R1 ) * faceDir;
  vec2 dHdxy = vec2( dFdx( h ), dFdy( h ) );
  vec3 vGrad = sign( fDet ) * ( dHdxy.x * R1 + dHdxy.y * R2 );
  return normalize( max( 1e-11, abs( fDet ) ) * surfNorm - vGrad );
}`)
    .replace('#include <color_fragment>', `#include <color_fragment>
vec2 hemEdge = suit * smoothstep( -fwidth( vHem ), fwidth( vHem ), vHem );
float suitCover = max( hemEdge.x, hemEdge.y );
float bareSkin = ( 1.0 - suitCover ) * smoothstep( 0.85, 1.0, vSkinMask );
float pixFootM = length( fwidth( vRestP ) );
vec3 preMarkCol = diffuseColor.rgb;
hbMarkVal = hbEvalSkinMarks( vRestP, pixFootM, diffuseColor.rgb, hbMarkPoreKeep );
diffuseColor.rgb = mix( preMarkCol, diffuseColor.rgb, bareSkin );
hbMarkVal *= bareSkin;
diffuseColor.rgb = mix( diffuseColor.rgb, suitColour, suitCover );`)
    .replace('#include <roughnessmap_fragment>', '#include <roughnessmap_fragment>\nroughnessFactor = clamp( roughnessFactor + hbMarkVal.y, 0.20, 0.95 );')
    .replace('#include <normal_fragment_maps>', '#include <normal_fragment_maps>\nnormal = hbPerturbMarkHeight( -vViewPosition, normal, hbMarkVal.x, faceDirection );');
};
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
  const col = attr.array, skin = activeSkinColor;
  for (let i = 0; i < cleftAo.length; i++) {
    if (paint[i * 3 + 2] !== 0) continue;
    const g = cleftAo[i], b = breastAo[i], nv = navelAo[i], o = i * 3;
    const a = Math.max(g, b * 0.88, nv * 0.92);
    col[o] = skin.r * (1 - 0.34 * a);
    col[o + 1] = skin.g * (1 - 0.42 * a);
    col[o + 2] = skin.b * (1 - 0.44 * a);
  }
  attr.needsUpdate = true;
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
function dress() { const on = $('swimwear').checked ? 1 : 0; suit.value.set(on, state.sex === 'female' ? on : 0); }
function place(mesh, person) {
  const g = mesh.geometry, old = g.getAttribute('position'), built = buildBody(bodies[person.sex], person, old?.array);
  sculptBreastCleft(built.positions, person);
  if (old) old.needsUpdate = true; else { g.setAttribute('position', new THREE.BufferAttribute(built.positions, 3)); g.setIndex(new THREE.BufferAttribute(faces, 1)); }
  if (mesh === figure) { shadeCleft(built.positions, person); syncSkinMarks(built.positions); }
  g.computeVertexNormals(); g.computeBoundingSphere();
  return built;
}
const cm = (x) => `${(x * 100).toFixed(1)} cm`;
let person;
function update() {
  const kind = state.sex === 'female' ? 'woman' : 'man';
  person = decodePerson(model, state.dna, { kind, age: state.age });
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
    if (k === 'age') state.age = v; else state.dna[GENE[k]] = v;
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
  }
}
let queued = false;
function schedule() { if (!queued) { queued = true; requestAnimationFrame(() => { queued = false; update(); }); } }
function rebuildMarks() { marksDirty = true; schedule(); }
function setSex(sex) { state.sex = sex; marksDirty = true; for (const s of ['female', 'male']) $(s).setAttribute('aria-pressed', s === sex); dress(); schedule(); }
function look(yaw) {
  const a = (yaw * Math.PI) / 180, d = Math.max(5.1, 5.1 / Math.min(1, camera.aspect * 1.25));
  camera.position.set(Math.sin(a) * d, 1.05, Math.cos(a) * d); controls.target.set(0, 0.88, 0); controls.update();
}
function resize() {
  const { clientWidth: w, clientHeight: h } = renderer.domElement.parentElement;
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
}

try {
  [model, faces, paint] = await Promise.all([get('model.json', 'json'), get('faces.bin'), get('paint.bin')]);
  faces = parseFaces(model, faces); paint = new Int8Array(paint);
  await Promise.all(['female', 'male'].map(async (s) => { bodies[s] = parseBody(model, await get(`${s}.bin`)); }));
  sliders(); show(); paintFigure(); dress(); resize(); look(20); update();
  addEventListener('resize', resize);
  $('female').onclick = () => setSex('female'); $('male').onclick = () => setSex('male');
  $('random').onclick = () => { const s = (Math.random() * 2 ** 31) | 0; state.dna = sampleDNA(s); state.dna[GENE.region] = 1; state.markSeed = s || 1; state.customTone = true; marksDirty = true; state.age = decodePerson(model, state.dna, { kind: state.sex === 'female' ? 'woman' : 'man' }).age; show(); schedule(); };
  $('average').onclick = () => { state.dna = new Array(DNA_DIMENSIONS).fill(0); state.dna[GENE.region] = 1; state.age = 35; state.markSeed = 17; state.customTone = false; marksDirty = true; show(); schedule(); };
  if ($('mole-density')) $('mole-density').oninput = (e) => { state.moleDensity = +e.target.value; $('mole-density-out').textContent = `${state.moleDensity.toFixed(1)}×`; rebuildMarks(); };
  if ($('birthmark-kind')) $('birthmark-kind').onchange = (e) => { state.birthmarks = e.target.value; rebuildMarks(); };
  if ($('reroll-marks')) $('reroll-marks').onclick = () => { state.markSeed = ((state.markSeed * 1664525 + 1013904223) >>> 0) || 1; rebuildMarks(); };
  for (const id of ['skeleton', 'compare']) $(id).onchange = schedule;
  $('swimwear').onchange = dress;
  for (const b of document.querySelectorAll('[data-yaw]')) b.onclick = () => look(+b.dataset.yaw);
  renderer.setAnimationLoop(() => { controls.update(); renderer.render(scene, camera); });
  $('status').textContent = '';
} catch (e) {
  $('status').textContent = `The body model could not be loaded (${e.message}). Build it with tools/human-body/export.py.`;
}
Object.assign(window, { bodyLab: { state, setSex, look, update, show, rebuildMarks, get person() { return person; }, get skinMarks() { return skinMarks; } } });
