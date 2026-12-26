// Anatomy viewer: a generated adult with bones, muscles, organs and fat, cut open anywhere, standing or moving.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { DENSITY, PARTS, fitting, loadAnatomy } from '../src/anatomy.js';
import { rigAnatomy } from '../src/anatomyRig.js';
import { LAYERS, createAnatomyView, effortColour } from '../src/anatomyView.js';
import { createHuman, loadHumans } from '../src/character.js';
import { DNA_DIMENSIONS, GENE, decodePerson, sampleDNA } from '../src/dna.js';
import { createGait, loadGait } from '../src/gait.js';
import { createMotionClip, loadDanceClip, poseDanceProcedural, poseIdle, poseSitIdle } from '../src/motion.js';
import { CHANNELS, MUSCLES, MUSCLE_NAMES, channelOf, muscleForces } from '../src/muscleForce.js';
import { createSkinVeil } from '../src/skinVeil.js';
import { createCurl } from '../src/curl.js';
import { createDumbbells } from '../src/dumbbells.js';
import { createLunge } from '../src/lunge.js';
import { createPushUp } from '../src/pushUp.js';
import { createSquat } from '../src/squat.js';
import { steadyDraw } from './steadyDraw.js';

const GENES = { age: 'Age', stature: 'Height', mass: 'Weight for height', strength: 'Muscle', waistHip: 'Waist to hips', visceral: 'Belly depth' };
const BARE = { top: { type: 'none' }, bottom: { type: 'none' }, shoes: { type: 'none' }, underwear: '#3c5a63' };
const WORK = { walk: null, squat: createSquat, lunge: createLunge, curl: createCurl, pushup: createPushUp }; // the walk is made with the body
const $ = (id) => document.getElementById(id), query = new URLSearchParams(location.search);
const state = { sex: query.get('sex') === 'male' ? 'male' : 'female', dna: new Array(DNA_DIMENSIONS).fill(0), age: 35, layers: new Set(['muscles', 'bones', 'organs', 'filling']), axis: null, at: [0.5, 0.6, 0.5], mode: 'rest', time: 0, distance: 0, speed: 1.2, show: query.has('work') ? 'work' : 'anatomy', work: query.get('work') in WORK ? query.get('work') : 'squat', veil: 0, fading: query.has('work'), went: 0, yaw: query.get('work') === 'pushup' ? 62 : query.has('work') ? 50 : 0, pitch: query.get('work') === 'pushup' ? 13 : 4 };

const renderer = new THREE.WebGLRenderer({ canvas: $('view'), antialias: true, alpha: true, preserveDrawingBuffer: true });
renderer.toneMapping = THREE.NeutralToneMapping; renderer.localClippingEnabled = true; renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(20, 1, 0.1, 40), controls = new OrbitControls(camera, renderer.domElement);
const draw = steadyDraw(renderer, scene, camera, $('status'));
controls.minDistance = 0.4; controls.maxDistance = 14;
scene.add(new THREE.HemisphereLight(0xf4f7ff, 0x8d8478, 1.35));
const sun = new THREE.DirectionalLight(0xfff6ea, 2.5); sun.position.set(2.2, 4.2, 3.4); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); sun.shadow.bias = -0.0003; sun.shadow.normalBias = 0.003; sun.shadow.radius = 3; Object.assign(sun.shadow.camera, { left: -1.4, right: 1.4, top: 1.5, bottom: -1.5, near: 1, far: 10 });
const side = new THREE.DirectionalLight(0xffffff, 0.6), rim = new THREE.DirectionalLight(0xe6efff, 1.2); side.position.set(-3, 1.8, 1.2); rim.position.set(-0.6, 2.4, -3); scene.add(sun, side, rim);
const floor = new THREE.Mesh(new THREE.CircleGeometry(0.75, 64), new THREE.MeshBasicMaterial({ color: 0x7c8783, transparent: true, opacity: 0.18 })); floor.rotation.x = -Math.PI / 2; floor.position.y = -0.002; scene.add(floor);
// the floor of the muscles at work: its lines pass by under somebody who walks
const GRID = 0.5, grid = new THREE.GridHelper(16, 32, 0x5d6a70, 0x5d6a70), shade = new THREE.Mesh(new THREE.CircleGeometry(4, 48), new THREE.ShadowMaterial({ opacity: 0.35 })); grid.material.transparent = true; grid.position.y = -0.006; shade.rotation.x = -Math.PI / 2; shade.position.y = -0.003; shade.receiveShadow = true; grid.visible = shade.visible = false; scene.add(grid, shade);

const knife = new THREE.Plane(), home = new THREE.Plane(), planes = [knife]; // the cut; everything on its far side is hidden
let people = null, gaitData = null, atlas = {}, now = null; // now: { actor, inside, move, view, walk }
const clipData = {}, clipPending = {};
async function ensureClip(name) {
  if (clipData[name]) {
    if (now && !now.clips[name]) now.clips[name] = createMotionClip(clipData[name], now.actor);
    return;
  }
  if (clipPending[name]) return clipPending[name];
  clipPending[name] = loadDanceClip(name).then((d) => {
    clipData[name] = d;
    if (now) now.clips[name] = createMotionClip(d, now.actor);
  }).catch((e) => fail(e));
  return clipPending[name];
}
const kg = (x) => (x < 0.1 ? `${Math.round(x * 1000)} g` : `${x.toFixed(x < 1 ? 2 : 1)} kg`);
const status = (t) => { $('status').textContent = t; }, fail = (e) => { status(`The anatomy could not be shown: ${e.message}`); console.error(e); };

/** Run a generator in slices, so that the picture keeps moving; null if a newer job has begun. */
let job = 0;
async function run(steps, mine) {
  let from = performance.now();
  for (;;) { const s = steps.next(); if (s.done) return s.value; if (performance.now() - from > 24) { await new Promise((r) => setTimeout(r)); if (mine !== job) return null; from = performance.now(); } }
}
async function rebuild() {
  const mine = ++job, kind = state.sex === 'female' ? 'woman' : 'man';
  try {
    if (!atlas[state.sex]) { status('Loading the anatomy…'); atlas[state.sex] = await loadAnatomy(state.sex); if (mine !== job) return; }
    status('Fitting the anatomy to this body…'); await new Promise((r) => setTimeout(r)); if (mine !== job) return;
    const person = decodePerson(people.model, state.dna, { kind, age: state.age }); facts(person);
    for (const quick of [true, false]) {
      const inside = await run(fitting(people, atlas[state.sex], person, { quick }), mine); if (!inside) return;
      swap(inside, kind); tables(inside);
      status(quick ? 'Refining…' : '');
    }
  } catch (e) { fail(e); }
}
function swap(inside, kind) {
  const old = now, actor = old?.actor.character.person === inside.person ? old.actor : createHuman(people, { parent: scene, kind, dna: state.dna, age: state.age, seed: 5, outfit: BARE, params: kind === 'man' ? { beard: 'none' } : {} });
  if (old && old.actor !== actor) { old.actor.root.removeFromParent(); old.actor.dispose?.(); }
  old?.view.dispose(); old?.bells?.dispose();
  actor.character.person = inside.person; actor.root.scale.setScalar(1 / actor.scaleFactor);
  const move = rigAnatomy(people.rig, inside, actor.character.human), view = createAnatomyView(people, inside, move);
  const gait = gaitData ? createGait(gaitData, actor, { seed: 5, variation: 0 }) : null;
  const walk = gait ? gait.at(state.speed) : null;
  actor.character.human.root.parent.add(view.group); view.bindFat(actor.character.skeleton); view.materials.forEach((m) => { m.clipShadows = true; }); view.mesh.castShadow = view.mesh.receiveShadow = view.fat.castShadow = view.fat.receiveShadow = true;
  const veil = old?.actor === actor ? old.veil : null;
  now = { actor, inside, move, view, walk, veil, work: {}, skin: [], clips: {} };
  for (const [k, d] of Object.entries(clipData)) now.clips[k] = createMotionClip(d, actor);
  actor.character.group.traverse((o) => {
    if (!o.isMesh || view.group.children.includes(o)) return;
    now.skin.push(o);
    if (/^(fingerNails|eyes|eyeCornea|eyeLidShadow|eyeMeniscus|eyeCaruncle|brows|lashes)$/.test(o.name)) return;
    o.castShadow = o.receiveShadow = true;
  });
  show(); pose();
}

function pose() {
  if (!now) return; const { actor, move, walk } = now, { root, character } = actor;
  root.position.set(0, 0, 0); root.rotation.set(0, 0, 0);
  if (state.show === 'work') { const { motion, force } = working(); state.went = motion.pose(state.time) || 0; root.updateMatrixWorld(true); move.solve(); now.view.setEffort(force.at(state.time, levels)); return; }
  if (state.mode === 'rest') { character.group.position.set(0, 0, 0); character.group.quaternion.identity(); move.rest(); poseIdle(actor, state.time); }
  else if (state.mode === 'walk' && walk) { walk.pose(state.time); }
  else if (state.mode === 'dance') { poseDanceProcedural(actor, 'stepBounce', state.time); }
  else if (state.mode === 'shuffle' || state.mode === 'salsa') {
    const player = now.clips[state.mode];
    if (player) player.apply(state.time);
    else { ensureClip(state.mode); poseIdle(actor, state.time); }
  }
  else { poseSitIdle(actor, state.time); }
  root.updateMatrixWorld(true); move.solve(); cut();
}
/** The movement of the muscles at work and what they do in it; worked out once for every body. */
const levels = new Float32Array(CHANNELS);
function working() {
  const { actor, inside, work, walk } = now;
  if (!work[state.work]) { const motion = state.work === 'walk' ? walk : WORK[state.work](actor); work[state.work] = { motion, force: muscleForces(actor, inside, motion) }; if (motion.held) now.bells = createDumbbells(actor, motion.held); }
  return work[state.work];
}
/** Hands and joints as they are at rest, so that nothing of one movement is left in the next. */
function loosen() {
  if (!now) return; const { character } = now.actor; character.bones.forEach((b) => b.quaternion.identity()); for (const side of ['left', 'right']) character.human.setHand(side, { curl: 0, spread: 0 });
}
/** How much of the skin is gone; the room gets dark with it. */
function veil(x) {
  state.veil = x; if (!now) return; const work = state.show === 'work';
  if (work && !now.veil) now.veil = createSkinVeil(now.actor.character);
  now.veil?.on(work); if (work) now.veil.set(x);
  now.view.group.visible = !work || x > 0.01; grid.material.opacity = 0.3 * x; shade.material.opacity = 0.4 - 0.1 * x; $('forces').style.opacity = x; $('view').parentElement.style.setProperty('--veil', x);
  $('veil').value = x; $('veil-out').textContent = `${Math.round(x * 100)}%`;
}
/** Bars of the force panel, by channel. */
const bars = [];
function buildBars() {
  const groups = new Map(); for (const n of MUSCLE_NAMES) { const { group } = MUSCLES[n]; if (!groups.has(group)) groups.set(group, []); groups.get(group).push(n); }
  const columns = [['Hip', 'Thigh', 'Lower leg'], ['Trunk', 'Neck', 'Shoulder', 'Chest and back', 'Arm']].map((names) => {
    const column = document.createElement('div');
    for (const group of names) {
      const s = document.createElement('section'), h = document.createElement('h3'); h.textContent = group; s.append(h);
      for (const n of groups.get(group)) {
        const name = document.createElement('span'), pair = document.createElement('span'); name.className = 'name'; name.textContent = MUSCLES[n].label; pair.className = 'pair';
        for (const side of ['L', 'R']) { const track = document.createElement('i'), fill = document.createElement('b'); track.append(fill); pair.append(track); bars[channelOf(n, side)] = { fill, name, shown: -1 }; }
        s.append(name, pair);
      }
      column.append(s);
    }
    return column;
  });
  $('bars').replaceChildren(...columns);
}
const paint = new THREE.Color();
function drawBars() {
  for (let c = 0; c < CHANNELS; c++) {
    const b = bars[c], x = Math.round(Math.min(1, levels[c]) * 200) / 200; if (b.shown === x) continue; b.shown = x;
    const rgb = effortColour(Math.max(0.1, x)); b.fill.style.transform = `scaleX(${x})`; b.fill.style.backgroundColor = paint.setRGB(...rgb).getStyle();
    if (c % 2) b.name.classList.toggle('on', Math.max(x, bars[c - 1].shown) > 0.12);
  }
}

/** Cut where the slider stands; the plane keeps to the frame of the body. */
function cut() {
  const { view, inside, actor, move } = now, on = state.axis !== null, stand = actor.character.human.root.parent;
  for (const m of [...view.materials, ...now.skin.flatMap((o) => o.material)]) if ((m.clippingPlanes?.length ?? 0) !== +on) { m.clippingPlanes = on ? planes : null; m.needsUpdate = true; }
  if (!on) { now.section = view.cut(null); return; }
  const k = state.axis, P = inside.rest.positions; let lo = 9, hi = -9; for (let i = k; i < P.length; i += 3) { lo = Math.min(lo, P[i]); hi = Math.max(hi, P[i]); }
  const at = lo + (hi - lo) * state.at[k] + 1e-5, moving = state.mode !== 'rest';
  now.section = view.cut({ axis: k, at, pitch: moving ? 0.003 : 0.001, posed: moving });
  home.setComponents(k === 0 ? -1 : 0, k === 1 ? -1 : 0, k === 2 ? -1 : 0, at); knife.copy(home).applyMatrix4(stand.matrixWorld);
  $('at-out').textContent = k === 1 ? `${Math.round(at * 100)} cm` : `${at < 0 ? '−' : ''}${Math.abs(at * 100).toFixed(1)} cm`;
}
function show() {
  for (const b of document.querySelectorAll('[data-axis]')) b.setAttribute('aria-pressed', b.dataset.axis === String(state.axis ?? ''));
  for (const b of document.querySelectorAll('[data-mode]')) b.setAttribute('aria-pressed', b.dataset.mode === state.mode);
  for (const s of ['female', 'male']) $(s).setAttribute('aria-pressed', s === state.sex);
  for (const i of document.querySelectorAll('#layers input')) i.checked = state.layers.has(i.value);
  $('cut-at').hidden = state.axis === null; if (state.axis !== null) $('at').value = state.at[state.axis];
  const work = state.show === 'work'; $('view').parentElement.dataset.show = state.show;
  for (const b of document.querySelectorAll('[data-show]')) if (b.type === 'button') b.setAttribute('aria-pressed', b.dataset.show === state.show);
  for (const b of document.querySelectorAll('[data-work]')) b.setAttribute('aria-pressed', b.dataset.work === state.work);
  for (const id of ['layers', 'section', 'movement']) $(id).hidden = work; for (const id of ['work', 'forces']) $(id).hidden = !work;
  floor.visible = !work; grid.visible = shade.visible = work; const { motion, force } = work && now ? working() : {}, says = []; now?.bells?.show(Boolean(motion?.held));
  if (motion?.held) says.push(`Each dumbbell weighs ${motion.kg} kg.`); if (force && Object.values(force.undone).some((nm) => nm > 4)) says.push('This movement asks more than the muscles of this person can give.'); $('held').hidden = !says.length; $('held').textContent = says.join(' ');
  if (now) { now.view.show(work ? ['muscles', 'bones'] : state.layers); if (!work) now.view.setEffort(null); for (const o of now.skin) o.visible = work || state.layers.has('skin'); veil(state.veil); }
}
const cm = (x) => `${(x * 100).toFixed(1)} cm`;
function facts(p) { $('facts').innerHTML = [['Height', cm(p.height)], ['Weight', `${p.weight.toFixed(1)} kg`], ['BMI', p.bmi.toFixed(1)], ['Age', p.age], ['Body fat', `${Math.round(p.fat * 100)}%`], ['Waist', cm(p.tape.waist_girth_iliac)]].map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join(''); }
function tables(inside) {
  const sum = (f) => inside.tissues.reduce((t, q) => t + (f(q) ? q.kg : 0), 0), of = (...names) => sum((q) => names.includes(q.name)), under = inside.under.litres.reduce((t, x) => t + x, 0) * DENSITY.fat;
  const rows = [['Muscles', sum((q) => q.layer === 'muscle')], ['Bones and cartilage', sum((q) => q.layer === 'bone' || q.layer === 'cartilage')], ['Fat under the skin', under], ['Fat among the organs', of('belly fat')], ['Fatty and loose tissue between muscles', of('loose tissue')], ...(inside.person.sex === 'female' ? [['Breast tissue', of('breast tissue')]] : []),
    ['Skin', inside.skin.litres * DENSITY.skin], ['Brain', of('brain')], ['Heart', of('heart')], ['Lungs', of('lung')], ['Liver', of('liver')], ['Kidneys', of('kidney')], ['Stomach and bowels', of('stomach', 'small bowel', 'large bowel')]];
  const total = inside.weight; rows.push(['Other organs, vessels and fluids', total - rows.reduce((t, r) => t + r[1], 0)], ['Whole body', total]);
  $('parts').innerHTML = '<tr><th>Tissue</th><th>Weight</th><th>Share</th></tr>' + rows.map(([n, x]) => `<tr><td>${n}</td><td>${kg(x)}</td><td>${((x / total) * 100).toFixed(1)}%</td></tr>`).join('');
  const names = ['Arms', 'Legs', 'Trunk', 'Head'], t = inside.target;
  $('fat').innerHTML = '<tr><th>Part</th><th>Fat</th><th>Expected from scans</th></tr>' + PARTS.map((_, i) => `<tr><td>${names[i]}</td><td>${kg(inside.fat[i])}</td><td>${i === 3 ? 'not measured' : kg(t.parts[i])}</td></tr>`).join('');
}

// the force panel: next to the body where there is room, else among the controls
const roomy = matchMedia('(min-width: 1180px)'), seat = () => { if (roomy.matches) $('view').after($('forces')); else $('work').after($('forces')); };
function look(yaw = 0, pitch = 4) { // who lies across the picture needs more room than who stands
  const low = state.show === 'work' && state.work === 'pushup', y = low ? 0.42 : 0.9, a = (yaw * Math.PI) / 180, b = (pitch * Math.PI) / 180, beside = state.show === 'work' && roomy.matches, d = (Math.max(5.9, (beside ? 6.6 : 5.0) / camera.aspect) + 0.2) * (low ? 1 + (beside ? 0.45 : 0.5 / Math.min(1.4, camera.aspect)) * Math.abs(Math.sin(a)) : 1); controls.target.set(0, y, 0);
  // the force panel takes the left of the picture, so the body stands in the middle of what is left
  const { clientWidth: w, clientHeight: h } = $('view').parentElement; if (beside) camera.setViewOffset(w, h, -Math.min(low ? 250 : 180, w * (low ? 0.235 : 0.17)), 0, w, h); else camera.clearViewOffset();
  camera.position.set(Math.sin(a) * Math.cos(b) * d, y + Math.sin(b) * d, Math.cos(a) * Math.cos(b) * d); controls.update();
}
function resize() { const { clientWidth: w, clientHeight: h } = $('view').parentElement; renderer.setPixelRatio(Math.min(2, devicePixelRatio)); renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); look(state.yaw ?? 0, state.pitch); }

/** Name of what is under the pointer: on the face of the cut, or the surface of a tissue. */
const ray = new THREE.Raycaster(); let pointer = null;
function nameAt(x, y) {
  const { view, section: s } = now; let found = null;
  if (s) { ray.setFromCamera(new THREE.Vector2(x * 2 - 1, 1 - y * 2), camera); const hit = ray.intersectObject(view.cap)[0]; if (hit) { const p = view.cap.worldToLocal(hit.point.clone()).toArray(), i = Math.floor((p[s.u] - s.box[0]) / s.pitch), j = Math.round((p[s.v] - s.box[1]) / s.pitch); found = view.nameOf(s.labels[j * s.width + i] ?? 0); } }
  if (found) return found; const work = state.show === 'work'; if (work ? state.veil < 0.6 : state.layers.has('skin')) return '';
  const t = !work && state.layers.has('fat') ? 0 : view.pick(renderer, camera, x, y); return t ? view.nameOf(t) : '';
}
$('view').addEventListener('pointermove', (e) => { pointer = e.buttons ? null : e; });
$('view').addEventListener('pointerleave', () => { pointer = null; $('tissue').hidden = true; });
function label() {
  if (!pointer || !now) { $('tissue').hidden = true; return; }
  const box = $('view').getBoundingClientRect(), x = pointer.clientX - box.left, y = pointer.clientY - box.top, n = nameAt(x / box.width, y / box.height), l = $('tissue');
  l.hidden = !n; if (n) { l.textContent = n[0].toUpperCase() + n.slice(1); l.style.transform = `translate(${Math.min(x + 14, box.width - l.offsetWidth - 6)}px, ${Math.max(4, y - 30)}px)`; }
  if (state.mode === 'rest') pointer = null, (label.kept = true);
}

let last = performance.now();
function frame(t) {
  const dt = Math.min(0.05, (t - last) / 1000); last = t;
  if (now && state.show === 'work') {
    state.time += dt; if (state.fading) { const x = Math.min(1, state.veil + dt / 1.6); veil(x); if (x >= 1) state.fading = false; }
    pose(); drawBars(); grid.position.z = -(state.went % GRID);
  } else if (now && state.mode !== 'rest') { state.time += dt; if (state.mode === 'walk') state.distance += dt * state.speed; pose(); }
  controls.update(); draw(); if (pointer) label(); requestAnimationFrame(frame);
}

$('layers').insertAdjacentHTML('beforeend', Object.entries(LAYERS).map(([k, n]) => `<label><input type="checkbox" value="${k}"> ${n}</label>`).join(''));
$('layers').addEventListener('change', (e) => { state.layers[e.target.checked ? 'add' : 'delete'](e.target.value); show(); });
$('sliders').innerHTML = '<h2>Body</h2>' + Object.entries(GENES).map(([k, n]) => { const [lo, hi, step] = k === 'age' ? [18, 90, 1] : [-3, 3, 0.05]; return `<div class="gene"><label for="g-${k}">${n}</label><input type="range" id="g-${k}" data-gene="${k}" min="${lo}" max="${hi}" step="${step}"><output for="g-${k}"></output></div>`; }).join('');
function genes() { for (const i of document.querySelectorAll('[data-gene]')) { const k = i.dataset.gene, v = k === 'age' ? state.age : state.dna[GENE[k]]; i.value = v; i.nextElementSibling.textContent = k === 'age' ? v : v.toFixed(1); } }
$('sliders').addEventListener('input', (e) => { const k = e.target.dataset.gene, v = +e.target.value; if (k === 'age') state.age = v; else state.dna[GENE[k]] = v; genes(); facts(decodePerson(people.model, state.dna, { kind: state.sex === 'female' ? 'woman' : 'man', age: state.age })); });
$('sliders').addEventListener('change', rebuild);
for (const s of ['female', 'male']) $(s).onclick = async () => { await people?.load(s); state.sex = s; show(); rebuild(); };
$('random').onclick = () => { state.dna = sampleDNA((Math.random() * 2 ** 31) | 0); state.dna[GENE.region] = 1; state.age = decodePerson(people.model, state.dna, { kind: state.sex === 'female' ? 'woman' : 'man' }).age; genes(); rebuild(); };
$('average').onclick = () => { state.dna = new Array(DNA_DIMENSIONS).fill(0); state.dna[GENE.region] = 1; state.age = 35; genes(); rebuild(); };
for (const b of document.querySelectorAll('[data-yaw]')) b.onclick = () => look((state.yaw = +b.dataset.yaw), (state.pitch = 4));
for (const b of document.querySelectorAll('[data-axis]')) b.onclick = () => { state.axis = b.dataset.axis === '' ? null : +b.dataset.axis; show(); if (now) pose(); [state.yaw, state.pitch] = state.axis === 1 ? [20, 42] : state.axis === 0 ? [70, 6] : [20, 6]; if (state.axis !== null) look(state.yaw, state.pitch); };
for (const b of document.querySelectorAll('[data-mode]')) b.onclick = () => {
  state.mode = b.dataset.mode;
  if (state.mode === 'shuffle' || state.mode === 'salsa') ensureClip(state.mode);
  show(); pose();
};
/** The view a movement is best seen from. */
function turn() { const work = state.show === 'work', low = work && state.work === 'pushup'; look((state.yaw = low ? 62 : work ? 50 : 0), (state.pitch = low ? 13 : 4)); }
/** Between the anatomy and the muscles at work. */
function turnTo(what) {
  if (state.show === what) return; state.show = what; state.time = 0; state.axis = null;
  if (what === 'work') { state.veil = 0; state.fading = true; }
  loosen(); if (now) cut(); show(); pose(); turn();
}
for (const b of document.querySelectorAll('button[data-show]')) b.onclick = () => turnTo(b.dataset.show);
for (const b of document.querySelectorAll('[data-work]')) b.onclick = () => { const lay = state.work === 'pushup'; state.work = b.dataset.work; state.time = 0; loosen(); show(); pose(); if (lay !== (state.work === 'pushup')) turn(); };
$('veil').addEventListener('input', (e) => { state.fading = false; veil(+e.target.value); });
roomy.addEventListener('change', seat); seat(); buildBars(); $('forces').style.opacity = 0; // until there is a body
$('at').addEventListener('input', (e) => { state.at[state.axis] = +e.target.value; if (now) cut(); });
new ResizeObserver(resize).observe($('view').parentElement);

window.anatomyLab = { state, scene, camera, controls, renderer, look, show, pose, cut, rebuild, nameAt, get now() { return now; } };
try {
  state.dna[GENE.region] = 1; if (query.get('seed')) { state.dna = sampleDNA(+query.get('seed')); state.dna[GENE.region] = 1; }
  [people, gaitData] = await Promise.all([loadHumans(undefined, { sexes: [state.sex] }), loadGait()]); if (query.get('seed')) state.age = decodePerson(people.model, state.dna, { kind: state.sex === 'female' ? 'woman' : 'man' }).age;
  genes(); show(); resize(); requestAnimationFrame(frame); await rebuild();
} catch (e) { fail(e); }
