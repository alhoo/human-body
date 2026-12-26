// Movement Lab (`demo/controller.html`): write a program of the movement language and watch a body run it.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { createController, createWorld } from '../src/controller/index.js';
import { createHuman, loadHumans } from '../src/character.js';
import { bendCharacter, loadCorrectives } from '../src/correctives.js';
import { createLibrary, movementBlocks, MovementError } from '../src/movement/index.js';

const $ = (id) => document.getElementById(id);
const OVERLAY = /nail|eyes|cornea|lidshadow|meniscus|caruncle|brow|lash|teeth|tongue|axilla/i;

const FIRST = `routine try_me {
  go warrior_two over 3s smooth
  hold 2s
  go cross_legged over 3s smooth
  hold 2s
  go stand over 3s
}
`;

// ---- scene

const renderer = new THREE.WebGLRenderer({ canvas: $('view'), antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x161b20);
scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.55;
scene.add(new THREE.HemisphereLight(0xe4edf8, 0x3b3530, 0.9));
const sun = new THREE.DirectionalLight(0xfff4e6, 2.2);
sun.position.set(2.2, 3.2, 2.8);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
sun.shadow.normalBias = 0.006;
Object.assign(sun.shadow.camera, { left: -2.5, right: 2.5, top: 3, bottom: -1, near: 0.5, far: 10 });
scene.add(sun);
const floor = new THREE.Mesh(new THREE.CircleGeometry(3, 64), new THREE.MeshStandardMaterial({ color: 0x22282e, roughness: 0.92 }));
floor.rotation.x = -Math.PI / 2;
floor.receiveShadow = true;
const grid = new THREE.GridHelper(6, 12, 0x3a444d, 0x2c343b);
grid.position.y = 0.001;
scene.add(floor, grid);

// the world the controller is given, and drawn as it is given
const world = createWorld();
world.box({ name: 'fence', center: [-1.6, 0.45, 0], half: [0.04, 0.45, 0.8] });
world.box({ name: 'step', center: [1.5, 0.09, -0.3], half: [0.3, 0.09, 0.3] });
const solid = new THREE.MeshStandardMaterial({ color: 0x3d4a54, roughness: 0.8, transparent: true, opacity: 0.75 });
for (const s of world.shapes) {
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(...s.half.map((h) => 2 * h)), solid);
  mesh.position.set(...s.center);
  mesh.rotation.y = s.yaw;
  mesh.castShadow = mesh.receiveShadow = true;
  scene.add(mesh);
}

// debug drawing: the balance point, its shadow on the floor and the line between them
const mark = new THREE.MeshBasicMaterial({ color: 0xff9f43, depthTest: false, transparent: true });
const dot = new THREE.Mesh(new THREE.SphereGeometry(0.022, 16, 12), mark);
const ring = new THREE.Mesh(new THREE.RingGeometry(0.035, 0.05, 32), mark);
ring.rotation.x = -Math.PI / 2;
const drop = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3(0, 1, 0)]), new THREE.LineBasicMaterial({ color: 0xff9f43, depthTest: false, transparent: true }));
for (const o of [dot, ring, drop]) { o.renderOrder = 10; o.visible = false; scene.add(o); }

const camera = new THREE.PerspectiveCamera(30, 1, 0.05, 30);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.target.set(0, 0.95, 0);
const VIEWS = { front: [0, 1.15, 4.2], side: [4.2, 1.15, 0], three: [2.6, 1.6, 3.2] };
const view = (name) => camera.position.set(...VIEWS[name]);
view('three');
for (const b of document.querySelectorAll('[data-view]')) b.onclick = () => view(b.dataset.view);
const resize = () => {
  const { clientWidth: w, clientHeight: h } = $('view').parentElement;
  renderer.setSize(w, h, false);
  camera.aspect = w / Math.max(1, h);
  camera.updateProjectionMatrix();
};
addEventListener('resize', resize);
resize();

// ---- programs

let blocks = [], people = null, correctives = null, actor = null, bend = null, controller = null, female = false, current = null, looping = false;

/** The library of the document, with what is written in the box on top; and which of it to play. */
function read() {
  const library = createLibrary(...blocks);
  let source = $('source').value, firstLine = 1;
  // statements on their own are a routine
  if (!/^\s*(#[^\n]*\n\s*)*(pose|shape|move|routine)\s+\w+[^\n;]*\{/.test(source)) { source = `routine try_me {\n${source}\n}`; firstLine = 0; }
  const added = library.add(source, { firstLine, override: true });
  const last = ['routine', 'move', 'pose'].map((kind) => added.findLast((d) => d.kind === kind)).find(Boolean);
  if (!last) throw new MovementError('write a routine, a move, a pose or some statements');
  return { library, name: last.name };
}

const partName = (p) => (p.side === 'l' || p.side === 'r' ? `${p.side}_${p.name}` : p.side === 'both' ? (p.name === 'foot' ? 'feet' : `${p.name}s`) : p.name);
const aimName = (t) => (t.dir ?? (t.var ? `$${[t.var, ...t.path].join('.')}` : [partName(t.part), t.place].filter(Boolean).join('.')));
function describe(e) {
  if (e.target) return [e.do, e.part && partName(e.part), e.do === 'reach' ? 'to' : e.do === 'strike' ? 'at' : '', aimName(e.target)].filter(Boolean).join(' ');
  if (e.do === 'part') return `${partName(e.part)} ${e.is.map((d) => [d.is, d.dir, d.angle, d.length !== undefined ? `${d.length}m` : ''].filter((x) => x !== undefined && x !== '').join(' ')).join(' ')}`;
  if (e.do === 'go') return `go ${e.pose}`;
  if (e.do === 'hold') return `hold ${+e.d.toFixed(2)}s`;
  if (e.parts) return `${e.do} ${e.parts.map(partName).join(', ')}`;
  if (e.do === 'turn') return `${e.axis} ${e.dir} ${e.turns}`;
  if (e.do === 'jump') return `jump ${e.height}m${e.turns.map((r) => `, ${r.axis} ${r.dir} ${r.turns}`).join('')}`;
  return [e.do, e.part && partName(e.part), e.pose, e.clip].filter(Boolean).join(' ');
}

function showTimeline(timeline) {
  $('timeline').tBodies[0].replaceChildren(...timeline.events.slice(0, 300).map((e) => {
    const row = document.createElement('tr');
    row.dataset.from = e.t;
    row.dataset.to = e.t + e.d;
    for (const text of [`${e.t.toFixed(2)}s`, describe(e)]) row.insertCell().textContent = text;
    return row;
  }));
}

function say(text, failed = false) {
  $('result').textContent = text;
  $('result').dataset.failed = failed;
}

/** Selects line `n` (from 1) of the program box. */
function pick(n) {
  const lines = $('source').value.split('\n');
  if (!(n >= 1 && n <= lines.length)) return;
  const from = lines.slice(0, n - 1).reduce((sum, l) => sum + l.length + 1, 0);
  $('source').focus();
  $('source').setSelectionRange(from, from + lines[n - 1].length);
}

async function play() {
  if (!controller) return;
  // the way is planned before it starts, which takes a moment: say so first
  say('planning the way…');
  await new Promise((done) => setTimeout(done, 30));
  try {
    const { library, name } = read(), result = controller.play(name, { from: library });
    const problems = result.problems.map((p) => `${p.severity}, line ${p.line}: ${p.message}`);
    say([result.ok ? `playing ${name}, ${controller.state.duration.toFixed(1)} s${result.timeline.open ? ' and on' : ''}` : `${name} refused`, ...problems, `not checked beforehand: ${result.unchecked.join(', ')}`].join('\n'), !result.ok);
    current = result.ok ? { library, name } : null;
    if (!result.ok) pick(result.problems.find((p) => p.severity === 'error').line);
    showTimeline(result.timeline);
  } catch (error) {
    if (!(error instanceof MovementError)) throw error;
    say(error.message, true);
    pick(error.line);
  }
}

$('play').onclick = play;
$('source').addEventListener('keydown', (e) => { if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) { e.preventDefault(); play(); } });
$('stop').onclick = () => { current = null; controller.stop(); say(''); };
$('loop').onclick = () => { looping = !looping; $('loop').setAttribute('aria-pressed', looping); };
$('speed').oninput = () => { $('speed-out').value = `${(+$('speed').value).toFixed(1)}×`; };
$('example').onchange = () => {
  const [kind, name] = $('example').value.split(' ');
  $('source').value = kind ? `${createLibrary(...blocks)[kind].get(name).source}\n` : FIRST;
  play();
};

function body() {
  if (actor) { actor.root.removeFromParent(); actor.dispose(); }
  // barefoot and lightly dressed, so that one sees what meets the floor
  const outfit = { top: { type: 'tank', color: '#35506b' }, bottom: { type: 'briefs', color: '#2b2b30' }, shoes: { type: 'none' } };
  actor = createHuman(people, { parent: scene, kind: female ? 'woman' : 'man', age: 25, height: female ? 1.68 : 1.78, bmi: 23, seed: female ? 24 : 7, outfit });
  // eyes, lashes and the like are see-through overlays: they neither cast nor take shadows
  actor.root.traverse((o) => { if (o.isMesh && !OVERLAY.test(o.name)) o.castShadow = o.receiveShadow = true; });
  bend = bendCharacter(people, correctives, actor.character);
  controller = createController(actor, { world, skin: bend });
  for (const o of [dot, ring, drop]) o.visible = true;
}
$('sex').onclick = () => { female = !female; body(); if (current) play(); };

// ---- start

$('source').value = FIRST;
const response = await fetch('../docs/motion-language.md');
if (!response.ok) throw new Error(`motion-language.md: ${response.status}`);
blocks = movementBlocks(await response.text());
const library = createLibrary(...blocks);
$('example').append(new Option('Try me', ''));
for (const kind of ['routine', 'move', 'pose']) {
  const group = document.createElement('optgroup');
  group.label = `${kind}s`;
  group.append(...[...library[kind].values()].filter((d) => d.source && d.name !== 'stand').map((d) => new Option(d.name, `${kind} ${d.name}`)));
  $('example').append(group);
}
[people, correctives] = await Promise.all([loadHumans(), loadCorrectives()]);
body();
for (const id of ['play', 'stop', 'sex']) $(id).disabled = false;
$('status').textContent = '';
play();

let last = performance.now(), frames = 0;
renderer.setAnimationLoop((now) => {
  // the controller takes its own fixed steps, so a slow frame may be a long one; after a pause, do not leap
  const dt = Math.min(0.5, Math.max(0, (now - last) / 1000)) * +$('speed').value;
  last = now;
  controller.update(dt);
  bend?.update({ rounds: 0 });
  const state = controller.state;
  if (looping && current && state.done) controller.restart();
  const [x, y, z] = state.balance;
  dot.position.set(x, y, z);
  ring.position.set(x, 0.004, z);
  drop.position.set(x, 0, z);
  drop.scale.y = y;
  if (++frames % 6 === 0) {
    $('facts').innerHTML = '';
    for (const [term, text] of [['Time', `${Math.min(state.time, state.duration).toFixed(1)} / ${state.duration.toFixed(1)} s`], ['Rests on', state.support.map((name) => name.replace(/^(\w+)_([lr])$/, '$2 $1')).join(', ') || 'nothing'], ['Balance point', `${y.toFixed(2)} m up`]]) {
      const box = document.createElement('div'), dt_ = document.createElement('dt'), dd = document.createElement('dd');
      dt_.textContent = term;
      dd.textContent = text;
      box.append(dt_, dd);
      $('facts').append(box);
    }
    $('missing').replaceChildren(...(state.notPerformed.length ? state.notPerformed.map((m) => `${m.what} (line ${m.line})`) : ['nothing']).map((text) => Object.assign(document.createElement('li'), { textContent: text })));
    for (const row of $('timeline').tBodies[0].rows) row.dataset.now = state.time >= +row.dataset.from && state.time < +row.dataset.to;
  }
  controls.update();
  renderer.render(scene, camera);
});
