// Act 7, 1:00-1:13. Everybody dances, down to the bones, under their own name in lights.
import * as T3 from 'three';
import { createHairMotion } from '../../../src/hairMotion.js';
import { createMotionClip, loadDanceClip } from '../../../src/motion.js';
import { V, bump, clamp, ease, evenly, hurray, lerp, rested, spring } from '../cast.js';
import { BEAT, beat, pulse } from '../lyrics.js';
import { name } from '../titles.js';
import { COMPANY } from './casting.js';
import { JEWELS } from './jewels.js';
import { STAR } from './wardrobe.js';
import { anatomyBody } from './tissue.js';

export const look = { paper: '#1a6462', keyI: 4.7, skyI: 0.54, env: 0.30, rim: 0.55, rimWarm: 1.25, glowI: 28, from: [-0.78, 0.62, 0.58] };
export const grade = { exposure: 1.01, bloom: 0.20 };
const SHOUT = 67.4, BPM = 60 / BEAT;
// who, where, dancing what, and how many beats of the dance go into one of the song
const CAST = [['senior', -1.95, 0.12, 'shuffleRunningMan', 1], ['giant', -1.02, -0.3, 'salsaMaleShines', 1], ['runner', 0, 0.3, 'shuffleGroove', 1], ['star', 1.0, 0.02, 'salsaFemaleShines', 1], ['petite', 1.92, 0.14, 'shuffle', 1]];

/** The dances were read from video and tremble a little from frame to frame: each frame becomes the mean of itself and its neighbours, twice over. */
function steady(clip) {
  const mix = (track, turn) => track.map((q, i) => { const n = track.length, a = track[(i + n - 1) % n], b = track[(i + 1) % n], end = !turn && (i === 0 || i === n - 1), same = (r) => (turn && r.reduce((s, x, k) => s + x * q[k], 0) < 0 ? -1 : 1), m = end ? [...q] : q.map((x, k) => (same(a) * a[k] + 2 * x + same(b) * b[k]) / 4), l = turn ? Math.hypot(...m) : 1; return m.map((x) => x / l); });
  return { ...clip, rootPosition: mix(mix(clip.rootPosition, false), false), bones: Object.fromEntries(Object.entries(clip.bones).map(([n, f]) => [n, f[0]?.length === 4 ? mix(mix(f, true), true) : f])) };
}

export async function build({ people, cast, set, group }) {
  const { cone, sign, confetti } = set.props, hat = cone.clone(); group.add(hat);
  const who = { ...COMPANY, runner: { ...COMPANY.runner, damages: [{ type: 'bruise', region: 'left_forearm', severity: 0.7, stage: 0.6 }] }, star: { ...STAR, params: { ...STAR.params, hair: { style: 'long', color: '#201713' } }, outfit: { top: { type: 'floraldress', color: '#9e261d', pattern: 'solid' }, bottom: { type: 'none' }, shoes: { type: 'sneakers', color: '#f0ebe2', sole: '#f8f6f0' } }, jewellery: JEWELS.jewellery, watch: JEWELS.watch } };
  who.giant = { ...who.giant, axillaHair: 'trimmed' };
  const line = []; for (const [id, x, z, clip, rate] of CAST) { const p = cast({ ...who[id] }); const data = steady(await loadDanceClip(clip)); Object.assign(p, { id, x, z, clip: createMotionClip(data, p.actor), rate: (rate * BPM) / data.bpm }); line.push(p); } const by = Object.fromEntries(line.map((p) => [p.id, p]));
  const bones = await anatomyBody(people, group, { kind: 'man', seed: 31, bmi: 24.4, height: 1.84, strength: 0.9, quick: true }), salsa = steady(await loadDanceClip('shuffle')), jig = createMotionClip(salsa, bones.actor); bones.show('bones', 'organs'); bones.slice(null);
  const hair = createHairMotion(people, by.star.c, { guides: 120, rate: 100, useSdf: false, maxSubsteps: 1 }); if (hair) group.add(hair.group);

  // each body once more, as the mesh it is: dark inside, a line for every edge
  const solid = new T3.Plane(V(1, 0, 0), 9), mesh = new T3.Plane(V(-1, 0, 0), -9), inner = new T3.MeshStandardMaterial({ color: '#0a2f33', roughness: 0.6, polygonOffset: true, polygonOffsetFactor: 1.5, polygonOffsetUnits: 2, clippingPlanes: [mesh], side: T3.DoubleSide }), wire = new T3.MeshStandardMaterial({ color: '#c9f3e4', emissive: '#1f5a50', roughness: 0.5, wireframe: true, transparent: true, opacity: 0.6, clippingPlanes: [mesh] }), nets = [];
  for (const p of line) { const parts = [p.c.meshes.head, p.c.meshes.body, ...(p.c.garments ?? [])].filter((o) => o?.isSkinnedMesh); p.root.traverse((o) => { if (o.isMesh) for (const m of [].concat(o.material)) { m.clippingPlanes = [solid]; m.needsUpdate = true; } }); for (const o of parts) for (const m of [inner, wire]) { const w = new T3.SkinnedMesh(o.geometry, m); w.bindMode = o.bindMode; w.bind(o.skeleton, o.bindMatrix); w.frustumCulled = false; w.position.copy(o.position); w.quaternion.copy(o.quaternion); w.scale.copy(o.scale); o.parent.add(w); nets.push(w); } }

  let near = 1; // the salsa couple dances closer together
  const freeze = (t) => ease(SHOUT - 0.12, SHOUT + 0.14, t);
  function pose(p, t) { const f = freeze(t), when = Math.min(t, SHOUT) - 59.8; p.place(p.x * near, p.z, -p.x * 0.1).begin(t, () => p.clip.apply(when * p.rate + (p.id === 'petite' ? 0.8 : 0))); if (f > 0 && p.id !== 'whisper') { const y = pulse(t); p.c.group.position.multiplyScalar(1 - f); for (const b of p.c.bones) if (/Thigh|Calf|Foot|Pelvis|Spine/.test(b.name)) b.quaternion.slerp(new T3.Quaternion(), f); const jump = Math.max(0, 0.11 * Math.sin(Math.PI * clamp((t - SHOUT) / 0.42))); p.root.position.y = jump; p.update(); hurray(p, f, 0.26 + 0.06 * y); } p.c.human.solve(); p.update(); }

  let was = -1, shot = null;
  function update(t, s) {
    near = s.id === 'pair' ? 0.62 : 1;
    const wink = s.id === 'wink', x = s.id === 'mesh' ? (t < 61.5 ? lerp(-3, 3.1, ease(60.0, 61.35, t)) : lerp(3.1, -3, ease(61.5, 62.35, t))) : -9; solid.constant = -x; mesh.constant = x; for (const w of nets) w.visible = x > -2.9;
    const deep = s.id === 'bones' || s.id === 'body'; bones.actor.root.visible = deep; if (deep) { const solo = s.id === 'bones', q = Math.floor(beat(t)) % 4; bones.actor.root.position.set(solo ? 0 : 0.52, 0, solo ? 0 : -1.0); bones.actor.root.rotation.y = 0; jig.apply(Math.min(t, SHOUT) * BPM / salsa.bpm); if (!solo) { const f = freeze(t); for (const [n, k] of [['L', 1], ['R', -1]]) bones.c.human.byName[`Bip01_${n}_UpperArm`].quaternion.slerp(new T3.Quaternion().setFromEuler(new T3.Euler(-0.25, 0, k * 1.9)), f); bones.c.human.solve(); } bones.solve(); bones.show(...(solo ? [['bones'], ['bones', 'organs'], ['bones', 'organs', 'muscles', 'filling'], ['bones', 'organs']][q] : ['bones', 'organs'])); }
    for (const p of line) {
      p.root.visible = s.id === 'bones' ? false : s.id === 'pair' ? p.id === 'star' || p.id === 'giant' : s.id === 'eighty2' ? p.id === 'senior' : s.id === 'groove' ? p.id !== 'senior' : wink ? p.id === 'runner' : true; if (!p.root.visible) continue;
      if (p.id === 'star' && hair) { if (s !== shot || t < was || t - was > 0.3) { was = Math.max(59.8, t - 0.6); pose(p, was); rested(hair); } for (let n = t - was > 1e-6 ? evenly(t - was) : 0, h = (t - was) / n; n > 0; n--) { was = n > 1 ? was + h : t; pose(p, was); hair.update(h); } } else pose(p, t);
      if (wink) { p.begin(t); p.look(V(0.02, p.at('Head').y + 0.06, 1.6), 1, { head: 0.95, roll: 6 * ease(72.1, 72.5, t), pitch: 2 }); } else { const f = freeze(t); p.look(V(p.x * 0.6 + 0.1, p.at('Head').y - 0.05, 5), 0.55 + 0.4 * f, { roll: 5 * Math.sin(beat(t) * Math.PI / 2 + p.x) }); }
      const shut = wink && p.id === 'runner' ? ease(72.42, 72.5, t) * (1 - ease(72.66, 72.78, t)) : 0, f = freeze(t); p.end(t, wink ? { smile: 0.35 + 0.35 * ease(72.2, 72.6, t), blinkR: shut, lidTightenR: 0.5 * shut, cheekRaise: 0.35 * shut, outerBrowL: 0.5 * shut, lipFunnel: 0.15 } : { smile: 0.72 + 0.2 * f, cheekRaise: 0.55, outerBrow: 0.35 * f, lipPart: 0.2 }, { sing: wink ? 0.7 : 1, blinks: wink ? 0 : 1 });
    }
    if (hair) hair.group.visible = by.star.root.visible; shot = s;
    // she keeps the cone on; at the very end it slips over her eyes
    { const h = by.runner.bone('Head'), q = h.getWorldQuaternion(new T3.Quaternion()), slip = wink ? ease(72.84, 72.93, t) : 0; hat.visible = by.runner.root.visible; hat.position.copy(V(0, 0.095 - 0.085 * slip, 0.012 + 0.012 * slip).applyQuaternion(q).add(h.getWorldPosition(V()))); hat.quaternion.copy(q).multiply(new T3.Quaternion().setFromEuler(new T3.Euler(-0.1 + 0.16 * slip, 0.4, -0.07))); hat.scale.set(1.08, 1, 1.08); }

    // the name in lights
    sign.visible = ['groove', 'body'].includes(s.id); if (sign.visible) { const on = t < SHOUT ? 0.12 : 1, b = beat(t), pop = t < SHOUT ? 0 : spring(t - SHOUT, 2.4, 7); sign.position.set(0, lerp(2.62, 2.55, pop), -1.85); sign.scale.setScalar(0.94 + 0.06 * pop); sign.userData.light((a, i) => t < SHOUT ? (Math.sin(i * 12.9 + Math.floor(t * 14) * 7.7) > 0.86 ? 0.7 : 0.04) : t < 67.92 ? (a < 0.05 ? 1 : 0.05) : 0.5 + 0.5 * ((i + Math.floor(b * 2)) % 3 === 0 ? 1 : 0.35) + 0.3 * pulse(t)); }
    confetti.visible = s.id === 'body'; if (confetti.visible) confetti.userData.at(Math.max(0.001, t - 67.95)); if (t < 67.95) confetti.visible = false;
  }

  const draw = (g, t, { shot: s, project, pill, out, SANS, MONO }) => {
    if (s.id === 'mesh') { const a = out((t - 60.15) / 0.25) * clamp((62.4 - t) / 0.15), v = Math.round(32520 * ease(60.1, 61.35, t)); g.save(); g.globalAlpha = a; g.textAlign = 'center'; g.fillStyle = '#fffaf0'; g.shadowColor = 'rgb(4 20 20 / .5)'; g.shadowBlur = 30; g.font = `800 150px ${SANS}`; g.letterSpacing = '-4px'; g.fillText(v.toLocaleString('en-US'), 960, 190); g.letterSpacing = '0px'; g.font = `500 34px ${MONO}`; g.fillText('vertices in every body', 960, 246); g.restore(); }
    if (s.id === 'body' && t > 69.3) { const a = ease(69.3, 69.75, t), q = g.createLinearGradient(0, 560, 0, 1080); q.addColorStop(0, 'rgb(8 28 30 / 0)'); q.addColorStop(0.5, `rgb(8 28 30 / ${0.82 * a})`); q.addColorStop(1, `rgb(8 28 30 / ${0.96 * a})`); g.fillStyle = q; g.fillRect(0, 560, 1920, 520); g.save(); g.textAlign = 'center'; g.globalAlpha = out((t - 69.42) / 0.35); g.fillStyle = '#fffaf0'; g.font = `800 92px ${SANS}`; g.letterSpacing = '-2.6px'; g.fillText('People, generated.', 960, 880); g.restore(); pill(g, 960, 968, 'github.com/alhoo/human-body', { a: out((t - 69.75) / 0.3), size: 40, bg: '#fffaf0', ink: '#10302f' }); }
  };
  return { update, draw, by, line };
}

export const shots = [
  { id: 'mesh', a: 59.8, moments: 3, samples: 24, cam: (t, u) => ({ pos: [lerp(-0.9, 0.7, u), 1.4, lerp(6.6, 6.1, u)], at: [0, 1.44, 0], focus: [0, 1.1, 0.1], fov: 31, lens: 0.014, radius: 2.7 }) },
  { id: 'pair', a: 62.42, moments: 4, samples: 24, cam: (t, u) => ({ pos: [lerp(0.6, -0.5, u), 1.16, lerp(4.25, 4.05, u)], at: [-0.24, 0.94, -0.1], focus: [0.2, 1.2, 0], fov: 32, lens: 0.013, radius: 1.9 }) },
  { id: 'eighty2', a: 64.34, moments: 5, samples: 25, cam: (t, u) => ({ pos: [-1.95 + lerp(0.8, 0.2, u), 0.55, 3.85], at: [-1.95, 0.93, 0], focus: [-1.95, 1.1, 0.2], fov: 35, lens: 0.012, radius: 1.6 }) },
  { id: 'bones', a: 65.38, moments: 4, samples: 24, cam: (t, u) => ({ pos: [lerp(-0.9, 0.2, u), 1.1, 3.85], at: [-0.36, 0.95, 0], focus: [0, 1.1, 0.1], fov: 34, lens: 0.012, radius: 1.6 }) },
  { id: 'groove', a: 66.4, moments: 4, samples: 24, cam: (t, u) => ({ pos: [lerp(-0.5, 0.1, u), 0.42, lerp(4.3, 5.2, u)], at: [0.1, lerp(1.2, 1.42, u), -0.2], focus: [0, 1.2, 0.3], fov: 34, lens: 0.014, radius: 2.4 }) },
  { id: 'body', a: SHOUT, moments: 3, samples: 26, cam: (t, u) => { const w = ease(0, 0.55, u); return { pos: [lerp(0.1, -0.3, u), lerp(0.5, 1.2, w), lerp(5.3, 6.5, w)], at: [0, lerp(1.42, 1.36, w), -0.2], focus: [0, 1.2, 0.2], fov: 34, lens: 0.012, radius: 3, shake: 0.02 * Math.exp(-(t - SHOUT) * 8) }; } },
  { id: 'wink', a: 71.5, moments: 2, samples: 30, look: { keyI: 4.0, glowI: 18, skyI: 0.52 }, cam: (t, u, A) => { const e = A.by.runner.eyes(); return { pos: [0.1, 1.63, 0.3 + lerp(1.12, 0.98, u)], at: [0, 1.62, 0.36], focus: e.toArray(), fov: 28, lens: 0.009, radius: 0.8 }; }, expose: (t) => ({ fade: 1 - ease(72.94, 73, t) }) },
];

name(62.6, 64.2, 'Dances from video', 'human-body/motion'); name(64.42, 65.3, 'At any age', 'human-body/motion'); name(65.45, 66.35, 'Anatomy that dances along', 'human-body/anatomyRig');
