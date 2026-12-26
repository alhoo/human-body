// "Forty-Seven Genes": the 73-second musical about `human-body`, played by its own characters and cut to the words of
// `site/media/soundtrack.mp3`. This file is the director: it knows which act, camera, light and title belong to every
// moment. The acts are in `film/acts`, and are only built when they are needed. `tools/record-showcase.mjs` shoots it.
import * as THREE from 'three';
import { loadHumans } from '../src/character.js';
import { loadCorrectives } from '../src/correctives.js';
import { createFilmRenderer } from './film/render.js';
import { between } from './film/between.js';
import { createSet } from './film/set.js';
import { drawTitles } from './film/titles.js';
import { economy, performer } from './film/cast.js';

const query = new URLSearchParams(location.search);
export const LENGTH = 73, FPS = Number(query.get('fps') ?? 60);
const record = query.has('record'), [W, H] = (query.get('size') ?? (record ? '1920x1080' : '960x540')).split('x').map(Number), quality = Number(query.get('quality') ?? (record ? 1 : 0.12));

await Promise.all(['800 40px "Host Grotesk"', '500 40px "Host Grotesk"', '500 20px "JetBrains Mono"'].map((f) => document.fonts.load(f).catch(() => null)));
const gl = document.createElement('canvas'), film = createFilmRenderer(gl, { width: W, height: H }), scene = new THREE.Scene(), set = createSet(film.renderer, scene);
const screen = document.getElementById('screen'); screen.width = W; screen.height = H; const page = screen.getContext('2d');
const [people, learned] = await Promise.all([loadHumans(), loadCorrectives()]);
const files = ['casting', 'crash', 'clinic', 'wardrobe', 'jewels', 'tissue', 'finale'];
const acts = (await Promise.all(files.map((f) => import(`./film/acts/${f}.js`).catch((e) => { if (query.has('strict')) throw e; console.error(`${f}: ${e.message}`); return null; })))).filter(Boolean);
const shots = acts.flatMap((act) => act.shots.map((s) => ({ ...s, act }))).sort((a, b) => a.a - b.a);
shots.forEach((s, i) => { s.b = shots[i + 1]?.a ?? LENGTH; s.first = Math.ceil(s.a * FPS - 1e-6); }); shots.forEach((s, i) => { s.frames = (shots[i + 1]?.first ?? LENGTH * FPS) - s.first; });

const stages = new Map(), note = (text) => { if (record) console.info(text); };
/** Gives back the memory of an act: a film of eight casts does not fit in one tab at once. */
function strike(act) { const stage = stages.get(act); stages.delete(act); stage?.then(({ group }) => { group.removeFromParent(); group.traverse((o) => { o.geometry?.dispose?.(); for (const m of [].concat(o.material ?? [])) { for (const v of Object.values(m)) if (v?.isTexture && v !== scene.environment) v.dispose(); m.dispose?.(); } o.skeleton?.dispose?.(); }); }); }
async function stageOf(act) {
  if (!stages.has(act)) { for (const other of [...stages.keys()]) strike(other); const group = new THREE.Group(), company = []; scene.add(group); stages.set(act, Promise.resolve(act.build({ THREE, people, learned, set, scene, group, renderer: film.renderer, cast: (who) => { const t0 = performance.now(), p = performer(people, learned, { parent: group, ...who }); company.push(p); note(`cast ${who.kind} ${who.seed}: ${Math.round(performance.now() - t0)} ms`); return p; } })).then((A) => ({ ...A, group, company }))); }
  return stages.get(act);
}

const camera = new THREE.PerspectiveCamera(30, W / H, 0.02, 160), target = new THREE.Vector3(), forward = new THREE.Vector3();
let last = null;
async function frame(t, live = false) {
  t = Math.min(LENGTH - 1e-4, Math.max(0, t)); const s = shots.findLast((x) => t >= x.first / FPS - 1e-6) ?? shots[0], A = await stageOf(s.act), cut = last !== s; last = s;
  for (const [, stage] of stages) (await stage).group.visible = false; A.group.visible = true;
  set.hide(); set.look({ ...s.act.look, ...s.look }); A.enter?.(s);
  // people far outside the last picture of this shot keep the flesh they have
  if (cut) economy.sees = () => true; else { camera.updateMatrixWorld(true); const view = new THREE.Frustum().setFromProjectionMatrix(new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse)), body = new THREE.Sphere(new THREE.Vector3(), 1.35); economy.sees = (p) => { body.center.copy(p.at('Pelvis')); return view.intersectsSphere(body); }; }
  const samples = Math.max(quality < 0.2 ? 2 : 4, Math.round((s.samples ?? 24) * quality)), moments = (s.moments ?? 1) > 1 && quality >= 0.4 ? samples : 1, each = samples / moments, shutter = (s.shutter ?? 0.5) / FPS, from = s.first / FPS, to = s.first / FPS + s.frames / FPS - 1e-4, during = (u, n) => Math.min(to, Math.max(from, t + (n > 1 ? (u - 0.5) * shutter : 0)));
  const grade = { ...s.act.grade, ...s.grade, ...(typeof s.expose === 'function' ? s.expose(t) : null) };
  let slide = null; const slides = s.act.solves && moments > 1;
  film.render(scene, {
    moments, each, light: set.light, grade, frame: Math.round(t * FPS),
    pose(k, n) {
      if (slides) { slide ??= between(A.group, (end) => { A.update(during(end, n), s, { cut: cut && !end, live }); A.group.updateMatrixWorld(true); }); slide.at((k + 0.5) / n); A.group.updateMatrixWorld(true); return; }
      economy.hold = k > 0; A.update(during((k + 0.5) / n, n), s, { cut: cut && k === 0, live }); A.group.updateMatrixWorld(true); },
    shot(u) {
      const now = during(u, 2), c = s.cam(now, (now - s.a) / (s.b - s.a), A), shake = c.shake ?? 0; camera.fov = c.fov ?? 30; camera.updateProjectionMatrix(); if (c.up) camera.up.set(...c.up); else camera.up.set(Math.sin(c.roll ?? 0), Math.cos(c.roll ?? 0), 0); camera.position.set(...c.pos); target.set(...c.at);
      if (shake) { const w = (f, p) => Math.sin(now * f + p) * shake; camera.position.x += w(71, 0) * 0.5; camera.position.y += w(83, 1); target.x += w(77, 2) * 0.5; target.y += w(91, 3); }
      else if (c.hand !== 0) { const h = 0.0035 * (c.hand ?? 1) * camera.position.distanceTo(target); target.x += h * (Math.sin(now * 0.9 + 1) + 0.5 * Math.sin(now * 2.3)); target.y += h * (Math.sin(now * 1.1 + 4) + 0.5 * Math.sin(now * 1.9)); }
      camera.lookAt(target); set.aim(new THREE.Vector3(...(c.light ?? c.at)), c.radius ?? 2.6); forward.set(0, 0, -1).applyQuaternion(camera.quaternion);
      const focus = (c.focus ? new THREE.Vector3(...c.focus) : target.clone()).sub(camera.position).dot(forward); return { camera, focus: Math.max(0.03, focus), lens: c.lens ?? 0.012 };
    },
  });
  slide?.done(); page.drawImage(gl, 0, 0); if (query.get('titles') !== '0') drawTitles(page, t, W, H, { camera, A, shot: s }); return s;
}

/** Twitches of a shot: bones that move `least` metres more between two frames than just before and just after. Nothing is drawn. */
async function twitches(id, least = 0.003) {
  const s = shots.find((x) => x.id === id), A = await stageOf(s.act), was = new Map(), found = []; last = null; A.enter?.(s); economy.sees = () => true;
  for (let k = 0; k < s.frames; k++) {
    economy.hold = true; A.update((s.first + k) / FPS, s, { cut: k === 0, live: false }); A.group.updateMatrixWorld(true);
    for (const p of A.company) { if (!p.root.visible) { was.delete(p); continue; } const at = p.c.bones.map((b) => new THREE.Vector3().setFromMatrixPosition(b.matrixWorld)), h = was.get(p) ?? []; h.push(at); if (h.length > 4) h.shift(); was.set(p, h); if (h.length < 4) continue;
      let worst = 0, bone = ''; at.forEach((_, i) => { const v = [0, 1, 2].map((j) => h[j + 1][i].clone().sub(h[j][i])), a = v[1].clone().sub(v[0]), b = v[1].sub(v[2]); if (a.dot(b) <= 0) return; const d = Math.min(a.length(), b.length()); if (d > worst) { worst = d; bone = p.c.bones[i].name; } });
      if (worst > least) found.push({ shot: id, frame: k - 1, who: `${p.who.kind} ${p.who.seed}`, bone: bone.replace('Bip01_', ''), mm: Math.round(worst * 1e4) / 10 }); }
  }
  economy.hold = false; return found;
}

// While the graphics chip finishes one picture, the people of the next one are already posed: `next` is its time.
const held = [0, 1].map(() => { const c = document.createElement('canvas'); c.width = W; c.height = H; return { c, t: null, to: c.getContext('2d') }; });
async function picture(t, live) { const kept = held.find((h) => h.t === t); if (kept) return kept; await frame(t, live); const h = held.find((x) => x.t === null); h.to.drawImage(screen, 0, 0); h.t = t; return h; }

let lost = false; gl.addEventListener('webglcontextlost', () => { lost = true; }); // whatever is drawn after this is black
const sound = () => { if (lost || film.renderer.getContext().isContextLost()) throw new Error('the graphics chip was lost'); return true; };
window.film = {
  shots: shots.map(({ id, a, b, first, frames, act }) => ({ id, a, b, first, frames, act: acts.indexOf(act) })), frame, sound, twitches,
  async send(t, to, live, next = null) { const t0 = performance.now(), mine = await picture(t, live); if (next !== null) await picture(next, live); const t1 = performance.now(), blob = await new Promise((r) => mine.c.toBlob(r, 'image/jpeg', 0.97)); mine.t = null; sound(); await fetch(to, { method: 'POST', body: blob }); if (!live) note(`frame ${t}: ${Math.round(t1 - t0)} ms, picture ${Math.round(performance.now() - t1)} ms`); },
};
document.getElementById('wait').remove();

// watched by itself, the stage plays as fast as it can, along with the song
if (!record) {
  const song = new Audio('../site/media/soundtrack.mp3'), bar = document.getElementById('bar'), play = document.getElementById('play'), seek = document.getElementById('seek'), clock = document.getElementById('clock'); bar.hidden = false; let wanted = Number(query.get('t') ?? 0), shown = -1;
  play.onclick = () => { if (song.paused) { song.currentTime = wanted; song.play(); play.textContent = 'Pause'; } else { song.pause(); play.textContent = 'Play'; } }; song.onended = () => { play.textContent = 'Play'; };
  seek.oninput = () => { wanted = Number(seek.value); song.currentTime = wanted; };
  (async function loop() { if (!song.paused) wanted = song.currentTime; if (wanted !== shown) { shown = wanted; await frame(wanted, !song.paused); seek.value = wanted; clock.textContent = `${wanted.toFixed(2)} s`; } requestAnimationFrame(loop); }());
}
