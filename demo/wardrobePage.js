// The wardrobe, photographed the way a shop photographs clothes: pale sweep, one large softbox, sky light from everywhere.
import * as THREE from 'three';
import { createHuman, loadHumans, wear } from '../src/character.js';
import { bendCharacter, loadCorrectives } from '../src/correctives.js';
import { createGait, loadGait } from '../src/gait.js';
import { poseIdle } from '../src/motion.js';
import { SKIN_TONES } from '../src/vendor/params.js';
import { BOTTOMS, TOPS } from '../src/vendor/wardrobe.js';
import { createFilmRenderer, onDisc } from './film/render.js';

const $ = (id) => document.getElementById(id), query = new URLSearchParams(location.search);
export const LOOKS = {
  tee: { label: 'Heavy tee', who: { kind: 'man', seed: 31, age: 26, height: 1.86, bmi: 24, muscleTone: 0.5, params: { skin: SKIN_TONES[5], hair: { style: 'crop', color: '#15110f' } }, beard: 'stubble' },
    outfit: { top: { type: 'boxytee' }, bottom: { type: 'sweatpants' }, shoes: { type: 'sneakers', color: '#eceae4', sole: '#ffffff' } }, view: { y: 1.22, span: 1.05 } },
  longsleeve: { label: 'Cropped long sleeve', who: { kind: 'woman', seed: 48, age: 27, height: 1.73, bmi: 20.2, params: { skin: SKIN_TONES[3], hair: { style: 'bun', color: '#3a2619' } } },
    outfit: { top: { type: 'croptop' }, bottom: { type: 'cargotrousers', pattern: 'camo' }, shoes: { type: 'sneakers', color: '#eceae4', sole: '#ffffff' } }, view: { y: 1.12, span: 0.95 } },
  scrubs: { label: 'Nurse scrubs', who: { kind: 'woman', seed: 21, age: 33, height: 1.67, bmi: 24.5, params: { skin: SKIN_TONES[6], hair: { style: 'curly', color: '#2a1b13' } } },
    outfit: { top: { type: 'scrubtop' }, bottom: { type: 'scrubpants' }, shoes: { type: 'sneakers', color: '#eceae4', sole: '#ffffff' } }, view: { y: 1.12, span: 1.0 } },
  jacket: { label: 'Field jacket', who: { kind: 'man', seed: 14, age: 41, height: 1.84, bmi: 26, muscleTone: 0.55, params: { skin: SKIN_TONES[3], hair: { style: 'crop', color: '#3a2a1e' } }, beard: 'stubble' },
    outfit: { inner: { type: 'boxytee', color: '#d8d3c7' }, top: { type: 'fieldjacket' }, bottom: { type: 'cargotrousers', color: '#3a4048' }, shoes: { type: 'boots', color: '#3a2c20', sole: '#1c1713' } }, view: { y: 1.2, span: 1.1 } },
  wool: { label: 'Plaid wool jacket', who: { kind: 'man', seed: 8, age: 37, height: 1.85, bmi: 25.5, muscleTone: 0.55, params: { skin: SKIN_TONES[2], hair: { style: 'sidepart', color: '#4a2f1d' } }, beard: 'full' },
    outfit: { inner: { type: 'boxytee', color: '#23262f' }, top: { type: 'wooljacket' }, bottom: { type: 'cargotrousers', color: '#2b3038' }, shoes: { type: 'boots', color: '#4a3323', sole: '#1c1713' } }, view: { y: 1.25, span: 1.0 } },
  shorts: { label: 'Cargo shorts', who: { kind: 'woman', seed: 17, age: 29, height: 1.70, bmi: 21.5, params: { skin: SKIN_TONES[4], hair: { style: 'ponytail', color: '#241811' } } },
    outfit: { top: { type: 'tanktop', color: '#efece6' }, bottom: { type: 'cargoshorts' }, shoes: { type: 'sneakers', color: '#eceae4', sole: '#ffffff' } }, view: { y: 0.84, span: 0.8 } },
  flannel: { label: 'Flannel shirt', who: { kind: 'man', seed: 12, age: 34, height: 1.82, bmi: 24.5, muscleTone: 0.5, params: { skin: SKIN_TONES[2], hair: { style: 'quiff', color: '#4a2f1d' } }, beard: 'short' },
    outfit: { top: { type: 'plaidshirt' }, bottom: { type: 'bluejeans' }, shoes: { type: 'boots', color: '#5c3a21', sole: '#201a16' } }, view: { y: 1.15, span: 1.05 } },
  trench: { label: 'Trench coat', who: { kind: 'woman', seed: 9, age: 38, height: 1.74, bmi: 21.5, params: { skin: SKIN_TONES[5], hair: { style: 'bob', color: '#1d1512' } } },
    outfit: { inner: { type: 'boxytee', color: '#f2ede1', color2: '#243542', pattern: 'stripes' }, top: { type: 'trench' }, bottom: { type: 'bluejeans', color: '#23272f' }, shoes: { type: 'dress', color: '#3b2416', sole: '#181c1a' } }, view: { y: 1.05, span: 1.3 } },
  dress: { label: 'Floral dress', who: { kind: 'woman', seed: 45, age: 30, height: 1.71, bmi: 21.5, params: { skin: SKIN_TONES[4], hair: { style: 'long', color: '#2a1b13' } } },
    outfit: { top: { type: 'floraldress' }, bottom: { type: 'none' }, shoes: { type: 'sneakers', color: '#eceae4', sole: '#ffffff' } }, view: { y: 1.0, span: 1.25 } },
  running: { label: 'Running kit', who: { kind: 'woman', seed: 19, age: 26, height: 1.72, bmi: 20.2, bodyFat: 0.17, params: { skin: SKIN_TONES[2], hair: { style: 'ponytail', color: '#4d301e' } } },
    outfit: { top: { type: 'singlet' }, bottom: { type: 'runshorts' }, shoes: { type: 'sneakers', color: '#eceae4', sole: '#ffffff' } }, view: { y: 1.1, span: 0.95 } },
  training: { label: 'Training kit', who: { kind: 'woman', seed: 23, age: 41, height: 1.68, bmi: 25, params: { skin: SKIN_TONES[6], hair: { style: 'bun', color: '#1c1412' } } },
    outfit: { top: { type: 'runtop', color: '#257c78' }, bottom: { type: 'tights' }, shoes: { type: 'sneakers', color: '#eceae4', sole: '#ffffff' } }, view: { y: 1.05, span: 1.05 } },
  beanie: { label: 'Knitted beanie', who: { kind: 'man', seed: 31, age: 29, height: 1.84, bmi: 23.5, params: { skin: SKIN_TONES[3], hair: { style: 'buzz', color: '#1c1512' } }, beard: 'stubble' },
    outfit: { top: { type: 'tanktop', color: '#2b3038' }, bottom: { type: 'sweatpants' }, shoes: { type: 'sneakers', color: '#eceae4', sole: '#ffffff' }, hat: { type: 'beanie', color: '#c89236' } }, view: { y: 1.62, span: 0.55 } },
  skirt: { label: 'Denim skirt', who: { kind: 'woman', seed: 55, age: 25, height: 1.68, bmi: 21, params: { skin: SKIN_TONES[3], hair: { style: 'long', color: '#5b3a24' } } },
    outfit: { top: { type: 'croptop', color: '#5e1424' }, bottom: { type: 'pleatedmini' }, shoes: { type: 'boots', color: '#1b1817', sole: '#121010' } }, view: { y: 0.9, span: 0.75 } },
};
const people = await loadHumans(), correctives = await loadCorrectives();
const film = createFilmRenderer($('view')), scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(20, 1, 0.1, 40);

{ // what the cloth and the skin reflect: a pale room with one large window of light
  const room = new THREE.Scene(); room.add(new THREE.Mesh(new THREE.SphereGeometry(20, 32, 16), new THREE.MeshBasicMaterial({ color: new THREE.Color(0.62, 0.62, 0.61), side: THREE.BackSide })));
  for (const [x, y, z, w, h, c] of [[-5, 4, 5, 5, 6, 9], [6, 3, 3, 3, 6, 2.6], [0, 8, 0, 8, 8, 2.2]]) { const card = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color(c, c, c), side: THREE.DoubleSide })); card.position.set(x, y, z); card.lookAt(0, 1, 0); room.add(card); }
  scene.environment = new THREE.PMREMGenerator(film.renderer).fromScene(room, 0.02).texture;
}
scene.background = new THREE.Color(1.75, 1.74, 1.72); scene.environmentIntensity = 0.3;
const lamp = (color, intensity, size) => { const l = new THREE.DirectionalLight(color, intensity); l.castShadow = true; l.shadow.mapSize.set(size, size); Object.assign(l.shadow.camera, { left: -1.1, right: 1.1, top: 1.1, bottom: -1.1, near: 1, far: 14 }); l.shadow.bias = -0.0004; l.shadow.normalBias = 0.004; l.shadow.radius = 2; l.target.position.set(0, 1, 0); scene.add(l, l.target); return l; };
const key = lamp('#fff8ef', 3.3, 4096), sky = lamp('#f2f5ff', 1.5, 2048), KEY = new THREE.Vector3(-0.62, 0.62, 0.72).normalize();
const floor = new THREE.Mesh(new THREE.PlaneGeometry(30, 30), new THREE.ShadowMaterial({ opacity: 0.22 })); floor.rotation.x = -Math.PI / 2; floor.receiveShadow = true; scene.add(floor);
const A = new THREE.Vector3(), B = new THREE.Vector3(), UP = new THREE.Vector3(0, 1, 0);
/** Light `i` of `n`: the key from another point of its softbox, the sky from another direction. */
function light(i, n) {
  A.crossVectors(UP, KEY).normalize(); B.crossVectors(KEY, A); const [u, v] = onDisc(i, n, 1); key.position.copy(KEY).multiplyScalar(6).addScaledVector(A, u * 1.5).addScaledVector(B, v * 1.5).add(key.target.position);
  const [a, b] = onDisc((i * 5 + 1) % n, n, 2), h = Math.sqrt(Math.max(0.02, 1 - a * a - b * b)); sky.position.set(a, h, b).multiplyScalar(6).add(sky.target.position);
}

let actor = null, bend = null, look = null, walk = null, time = 0;
const gait = await loadGait(), wish = {}; // wish[look]: colours somebody picked
export function show(name) {
  actor?.dispose(); look = LOOKS[name]; actor = createHuman(people, { parent: scene, ...look.who, skinMarks: { moleDensity: 0.3 }, outfit: dressed(name) }); actor.root.scale.setScalar(1 / actor.scaleFactor);
  walk = createGait(gait, actor, { seed: 5, variation: 0 }).at(1.25); bend = bendCharacter(people, correctives, actor.character); pose(null);
}
const dressed = (name) => { const { outfit } = LOOKS[name], own = wish[name] ?? {}; return { ...outfit, top: { ...outfit.top, ...(own.top && { color: own.top }) }, bottom: { ...outfit.bottom, ...(own.bottom && { color: own.bottom }) } }; };
/** Standing for the photograph, or `t` seconds into a walk. */
function pose(t) { if (t === null) { actor.root.position.set(0, 0, 0); poseIdle(actor, 0.4); } else walk.pose(t); actor.root.updateMatrixWorld(true); bend.update(); }

const VIEWS = { front: 0, threeq: 32, side: 90, back: 180 }, FAR = 5.2, at = { yaw: 0, y: 1.2, span: 1.05 };
function draw(each, w, h, x = 0) {
  film.size(w, h); const a = (at.yaw * Math.PI) / 180; camera.fov = (2 * Math.atan(at.span / 2 / FAR) * 180) / Math.PI; camera.aspect = w / h; camera.position.set(Math.sin(a) * FAR, at.y + 0.12, Math.cos(a) * FAR); camera.lookAt(x * Math.cos(a), at.y, -x * Math.sin(a)); camera.updateProjectionMatrix(); camera.updateMatrixWorld();
  film.render(scene, { moments: 1, each, pose() {}, shot: () => ({ camera, focus: FAR, lens: each > 4 ? 0.004 : 0 }), light, grade: { exposure: 0.95, bloom: 0.04, vignette: 0, grain: 0.004, punch: 1.12, saturation: 1.12 } });
}
/** One picture, for scripts. `walking`: seconds into a walk. */
export function shoot({ look: name = 'tee', view = 'front', each = 24, w = 900, h = 1100, span, y, x = 0, yaw, walking = null } = {}) {
  if (look !== LOOKS[name]) show(name); pose(walking); Object.assign(at, { yaw: yaw ?? VIEWS[view], y: y ?? look.view.y, span: span ?? look.view.span }); draw(each, w, h, x);
}
window.wardrobe = { shoot, show, LOOKS, scene, get actor() { return actor; }, THREE };

// ---- the page: choose, turn, walk
const state = { look: LOOKS[query.get('look')] ? query.get('look') : 'tee', walking: query.has('walk'), dirty: 0 }, canvas = $('view'), title = (type) => (TOPS[type] ?? BOTTOMS[type]).label;
const pressed = (group, id) => { for (const b of $(group).children) b.setAttribute('aria-pressed', b.dataset.id === id); }, touch = () => { state.dirty = 2; };
function button(group, id, label, go) { const b = document.createElement('button'); b.type = 'button'; b.dataset.id = id; b.textContent = label; b.addEventListener('click', go); $(group).append(b); }
function swatch(part) {
  const { type, color } = dressed(state.look)[part], row = document.createElement('label'), pick = document.createElement('input'), name = document.createElement('span'); row.className = 'swatch'; pick.type = 'color'; name.textContent = title(type);
  const [m] = actor.character.garments.filter((g) => g.userData.tailored === type), c = color ?? (m ? `#${m.material.userData.uniforms.uCloth.value.getHexString()}` : '#888888'); pick.value = c; pick.addEventListener('change', () => { (wish[state.look] ??= {})[part] = pick.value; wear(people, actor.character, dressed(state.look)); pose(state.walking ? time : null); touch(); }); row.append(pick, name); $('controls').append(row);
}
function choose(name) {
  state.look = name; pressed('looks', name); $('status').textContent = 'Sewing…'; // after the next frame, so that the word shows
  requestAnimationFrame(() => setTimeout(() => {
    show(name); Object.assign(at, LOOKS[name].view); if (state.walking) pose(time); $('status').textContent = ''; $('controls').replaceChildren(); swatch('top'); swatch('bottom');
    const cloth = actor.character.garments.filter((g) => g.userData.tailored), points = cloth.reduce((n, g) => n + g.geometry.getAttribute('position').count, 0); $('facts').replaceChildren(...[['Sewn and draped in', `${(cloth.reduce((s, g) => s + g.userData.took, 0) / 1000).toFixed(1)} s`], ['Points of cloth', points.toLocaleString('en')]].flatMap(([k, v]) => { const d = document.createElement('dt'), e = document.createElement('dd'); d.textContent = k; e.textContent = v; return [d, e]; })); touch(); document.title = 'Wardrobe — human-body';
  }, 0));
}
const VIEW_NAMES = { front: 'Front', threeq: 'Three-quarter', side: 'Side', back: 'Back' };
if (!query.has('manual')) {
  for (const [id, l] of Object.entries(LOOKS)) button('looks', id, l.label, () => choose(id));
  for (const [id, label] of Object.entries(VIEW_NAMES)) button('views', id, label, () => { at.yaw = VIEWS[id]; pressed('views', id); touch(); });
  button('move', 'stand', 'Stand', () => { state.walking = false; pressed('move', 'stand'); pose(null); touch(); }); button('move', 'walk', 'Walk', () => { state.walking = true; pressed('move', 'walk'); }); pressed('views', 'front'); pressed('move', state.walking ? 'walk' : 'stand');
  let from = null; canvas.addEventListener('pointerdown', (e) => { from = [e.clientX, e.clientY, at.yaw, at.y]; canvas.setPointerCapture(e.pointerId); }); canvas.addEventListener('pointerup', () => { from = null; });
  canvas.addEventListener('pointermove', (e) => { if (!from) return; at.yaw = from[2] - (e.clientX - from[0]) * 0.4; at.y = Math.min(1.75, Math.max(0.1, from[3] + ((e.clientY - from[1]) / canvas.clientHeight) * at.span)); pressed('views', null); touch(); });
  canvas.addEventListener('wheel', (e) => { e.preventDefault(); at.span = Math.min(2.2, Math.max(0.12, at.span * Math.exp(e.deltaY * 0.0012))); touch(); }, { passive: false }); addEventListener('resize', touch);
  let last = performance.now(), quiet = 0; const frame = (now) => {
    requestAnimationFrame(frame); const dt = Math.min(0.05, (now - last) / 1000); last = now; if (!actor) return; const k = Math.min(2, devicePixelRatio), w = Math.round(canvas.clientWidth * k), h = Math.round(canvas.clientHeight * k); if (!w || !h) return;
    if (state.walking) { time += dt; pose(time); draw(2, w, h); state.dirty = 1; quiet = 0; } else if (state.dirty > 1) { draw(2, w, h); state.dirty = 1; quiet = 0; } else if (state.dirty && ++quiet > 10) { draw(20, w, h); state.dirty = 0; } // a clean picture once it is still
  };
  choose(state.look); requestAnimationFrame(frame);
} else { $('status').textContent = ''; document.title = 'ready'; }
