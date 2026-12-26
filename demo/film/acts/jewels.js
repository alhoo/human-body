// Act 5, 0:44-0:52. Rings, a watch that ticks on the beat, fifteen piercing sites, and pearls that obey gravity.
import * as T3 from 'three';
import { drapeNecklaceNedoString, jumpTrajectoryAt } from '../../../src/character.js';
import { SKIN_TONES } from '../../../src/vendor/params.js';
import { V, bump, clamp, ease, lerp } from '../cast.js';
import { beat } from '../lyrics.js';
import { name } from '../titles.js';
import { STAR } from './wardrobe.js';

export const look = { paper: '#123b34', keyI: 4.8, skyI: 0.48, env: 0.68, rim: 0.55, rimWarm: 1.35, glowI: 18, from: [-0.74, 0.58, 0.64] };
export const grade = { exposure: 1.04, bloom: 0.24 };
const JUMP = 49.12, SLOW = 50.08;
/** Seconds since she got ready to jump: once from afar, then again up close and slow. */
const since = (t) => (t < JUMP ? 1.4 : t < SLOW ? lerp(0.13, 0.74, (t - JUMP) / (SLOW - JUMP)) : 0.32 + (t - SLOW) * 0.55);
export const JEWELS = {
  watch: { style: 'chronograph', side: 'left', strap: 'metal', metal: 'gold', dialColor: 'navy' },
  jewellery: [
    { type: 'ring', side: 'left', finger: 'ring', style: 'solitaire', metal: 'platinum', gem: 'diamond' }, { type: 'ring', side: 'left', finger: 'index', style: 'signet', metal: 'gold' },
    { type: 'ring', side: 'left', finger: 'middle', segment: 'midi', style: 'band', metal: 'rose_gold' }, { type: 'ring', side: 'left', finger: 'pinky', style: 'eternity', metal: 'silver', gem: 'emerald' },
    { type: 'bracelet', side: 'right', style: 'tennis', metal: 'platinum', gem: 'diamond' }, { type: 'ring', side: 'right', finger: 'ring', style: 'band', metal: 'gold' },
  ],
  piercings: [
    { site: 'earlobe', side: 'both', style: 'drop', metal: 'gold', gem: 'pearl' }, { site: 'upper_lobe', side: 'both', style: 'stud', metal: 'gold', gem: 'diamond' },
    { site: 'eyebrow', side: 'left', metal: 'gold' }, { site: 'nostril', side: 'left', style: 'stud', metal: 'gold', gem: 'diamond' }, { site: 'septum', style: 'hoop', metal: 'gold' }, { site: 'labret', style: 'stud', metal: 'gold' },
  ],
};

// fifteen piercings: the one who wears most of them, and no hair in the way
const PUNK = { kind: 'woman', seed: 48, age: 30, height: 1.72, bmi: 20.8, bend: false, params: { skin: SKIN_TONES[6], hair: { style: 'bald' }, eyes: '#5a4326' }, outfit: { top: { type: 'tanktop', color: '#cf5a32' }, bottom: { type: 'runshorts', color: '#17191d' }, shoes: { type: 'none' }, hat: { type: 'beanie', color: '#c89236' } }, piercings: JEWELS.piercings };
const SITES = ['earlobe', 'upper lobe', 'eyebrow', 'nostril', 'septum', 'labret'];

export function build({ people, cast, group }) {
  const punk = cast(PUNK);
  const p = cast({ ...STAR, params: { ...STAR.params, hair: { style: 'bun', color: '#201713' } }, outfit: { top: { type: 'floraldress', color: '#1d2430', pattern: 'solid' }, bottom: { type: 'none' }, shoes: { type: 'dress', color: '#1c1817', sole: '#121010' } }, ...JEWELS });
  // the string of pearls, worked out once for the whole jump
  const times = Array.from({ length: 57 }, (_, i) => +(i * 0.025).toFixed(4)), frames = drapeNecklaceNedoString(people, p.c, { style: 'pearls', drop: 'short', captureTimes: times }).snapshots.map((s) => s.pts), n = frames[0].length, N = frames.length, END = times[N - 1]; console.info(`pearls: ${n} on the string, ${N} moments`);
  const pearls = new T3.InstancedMesh(new T3.SphereGeometry(0.0046, 28, 20), new T3.MeshPhysicalMaterial({ color: '#f7f0e4', roughness: 0.2, metalness: 0, clearcoat: 1, clearcoatRoughness: 0.08, iridescence: 0.35, iridescenceIOR: 1.4, sheen: 0.5, sheenColor: new T3.Color('#ffe2cf') }), n); pearls.castShadow = pearls.receiveShadow = true; pearls.frustumCulled = false; group.add(pearls);
  const chest = p.bone('Spine2'), inverse = p.c.skeleton.boneInverses[p.c.skeleton.bones.indexOf(chest)] ?? new T3.Matrix4(), M = new T3.Matrix4(), I = new T3.Matrix4(), at = V(), size = V();
  const string = (sim) => { const f = clamp(sim / END) * (N - 1), a = Math.floor(f), b = Math.min(N - 1, a + 1), u = f - a; p.update(); M.multiplyMatrices(chest.matrixWorld, inverse); for (let k = 0; k < n; k++) { at.fromArray(frames[a][k]).lerp(V(...frames[b][k]), u).applyMatrix4(M); I.compose(at, new T3.Quaternion(), size.setScalar(k === Math.floor(n / 2) ? 1.24 : 1)); pearls.setMatrixAt(k, I); } pearls.instanceMatrix.needsUpdate = true; };

  function update(t, s) {
    const solo = s.id === 'pierce'; punk.root.visible = solo; p.root.visible = pearls.visible = !solo;
    if (solo) { punk.place(0, 0, 0, 0).begin(t * 0.7); punk.look(V(-0.75, punk.at('Head').y + 0.1, 1.3), 1, { head: 0.92 }); punk.end(t, { smile: 0.5, cheekRaise: 0.35, outerBrow: 0.2 }, { sing: 0.75 }); return; }
    const hand = s.id === 'rings' || s.id === 'watch' ? 1 : s.id === 'loves' ? 1 - 0.75 * ease(47.2, 47.8, t) : 0, sim = since(t), hop = jumpTrajectoryAt(sim), jump = s.id === 'jump' || s.id === 'pearls';
    p.place(0, 0, 0, 0).begin(t * 0.7);
    if (hand > 0) { p.set('L_UpperArm', -52.7, 31, -9, hand).set('L_Forearm', -71, -39, -92.8, hand).set('L_Hand', 3.4 + 2 * Math.sin(t * 2.6), -3.4, 3, hand); p.hand('L', [0.1, 0.03, 0.03, 0.05, 0.08].map((c, i) => c + (s.id === 'rings' ? 0.03 * Math.sin(t * 5 - i * 0.7) : 0)), 0.22); p.palm('L', V(-1, 0.1 + 0.03 * Math.sin(t * 2.6), 0.3), V(-0.28, -0.42, -1), hand); }
    if (jump) {
      // the legs fold and stretch evenly, and the feet stay on the floor until she takes off
      const q = ease(0.1, 0.26, sim) * (1 - ease(0.26, 0.42, sim)) + 0.5 * ease(0.54, 0.64, sim) * (1 - ease(0.64, 0.78, sim)), air = ease(0.33, 0.47, sim) * (1 - ease(0.49, 0.64, sim)), sole = p.at('L_Foot').y; p.set('L_Thigh', -34 * q, 0, 2, q).set('R_Thigh', -34 * q, 0, -2, q).set('L_Calf', 62 * q, 0, 0, q).set('R_Calf', 62 * q, 0, 0, q); for (const f of ['L_Foot', 'R_Foot']) p.turn(f, -28 * q + 34 * air); p.turn('Spine', 12 * q);
      for (const [n, k] of [['L', 1], ['R', -1]]) p.reach(n, p.at(`${n}_UpperArm`).add(V(k * (0.22 + 0.12 * air), -0.42 + 0.34 * air, 0.12 - 0.3 * q)), V(k, -0.3, -0.7)); p.update(); p.root.position.y += sole - p.at('L_Foot').y + Math.max(0, hop.y) * (s.id === 'jump' ? 3.6 : 1); p.update();
    }
    p.look(jump ? V(s.id === 'jump' ? 0.32 : 0.25, s.id === 'jump' ? 1 : 1.46, s.id === 'jump' ? 3.9 : 1.6) : V(0.02, p.at('Head').y + 0.09, 1.6), 1, { roll: 5 * Math.sin(t * 2.2), head: 0.92 });
    const joy = jump ? 1 : 0; p.end(t, { smile: 0.62 + 0.2 * joy, cheekRaise: 0.45, outerBrow: 0.25 + 0.4 * joy, lipPart: 0.2 }, { sing: 1 });
    // the watch ticks once on every beat; `setWatchTime` turns the hands on from where they are, so they are put back to twelve first
    for (const { g, P, N } of dials) { g.userData.basePos.set(P); g.userData.baseNrm.set(N); }
    p.c.adornments.setWatchTime(`10:09:${String((36 + Math.floor(beat(t))) % 60).padStart(2, '0')}`); string(sim);
  }
  const dials = []; p.root.traverse(({ geometry: g }) => { if (g?.userData.basePos && g.userData.baseNrm) dials.push({ g, P: g.userData.basePos.slice(), N: g.userData.baseNrm.slice() }); });
  const wrist = () => p.at('L_Hand').lerp(p.at('L_Forearm'), 0.2);
  const draw = (g, t, { shot: s, pill, out, SANS }) => { if (s.id === 'pierce') { SITES.forEach((w, i) => { const at = 47.95 + i * 0.14; pill(g, 1824, 208 + i * 74, w, { a: out((t - at) / 0.16), size: 34, align: 'right' }); }); } };
  return { update, draw, p, punk, wrist };
}

export const shots = [
  { id: 'rings', a: 44.0, moments: 2, look: { from: [-0.92, 0.62, 0.3], keyI: 4.8, skyI: 0.7 }, samples: 32, cam: (t, u, A) => { const k = A.p.at('left_hand_middle_1').lerp(A.p.at('left_hand_ring_1'), 0.6).add(V(-0.008, -0.012, 0)); return { pos: [k.x + lerp(-0.07, 0.05, u), k.y + 0.05, k.z + 0.27], at: k.toArray(), focus: [k.x, k.y, k.z + 0.008], fov: 27, lens: 0.0036, radius: 0.24, light: k.toArray(), hand: 0.5 }; } },
  { id: 'watch', a: 45.42, moments: 1, samples: 32, cam: (t, u, A) => { const w = A.wrist(); return { pos: [w.x + lerp(0.05, -0.02, u), w.y + 0.035, w.z + lerp(0.2, 0.175, u)], at: w.toArray(), focus: [w.x, w.y, w.z + 0.022], fov: 25, lens: 0.0026, radius: 0.2, light: w.toArray(), hand: 0.5 }; } },
  { id: 'loves', a: 46.5, moments: 2, cam: (t, u, A) => { const e = A.p.eyes(); return { pos: [lerp(-0.18, 0.12, u), e.y + 0.02, e.z + lerp(1.12, 0.95, u)], at: [0.03, e.y - 0.13, 0.05], focus: e.toArray(), fov: 28, lens: 0.009, radius: 0.8 }; } },
  { id: 'pierce', a: 47.84, moments: 2, samples: 30, cam: (t, u, A) => { const h = A.punk.at('Head').add(V(0.0, 0.055, 0.02)), a = lerp(1.02, 0.34, ease(0.1, 0.95, u)), d = lerp(0.44, 0.52, u); return { pos: [h.x + Math.sin(a) * d, h.y + 0.02, h.z + Math.cos(a) * d], at: [h.x + 0.055 * Math.cos(a), h.y, h.z - 0.055 * Math.sin(a)], focus: h.clone().add(V(Math.sin(a) * 0.072, 0, Math.cos(a) * 0.085)).toArray(), fov: 27, lens: 0.003, radius: 0.34, light: h.toArray(), hand: 0.4 }; } },
  { id: 'jump', a: 49.12, moments: 12, samples: 24, cam: (t, u) => ({ pos: [0.32, 0.95, 3.9], at: [-0.2, 0.99, 0], focus: [0, 1.2, 0.1], fov: 32, lens: 0.012, radius: 1.5 }) },
  { id: 'pearls', a: SLOW, moments: 3, samples: 30, cam: (t, u, A) => { const c = A.p.at('Neck'); return { pos: [c.x + lerp(-0.16, 0.1, u), 1.44, c.z + 0.62], at: [c.x, 1.42, c.z + 0.05], focus: [c.x, 1.4, c.z + 0.1], fov: 27, lens: 0.0045, radius: 0.42 }; } },
];

name(44.1, 45.36, 'Rings, bracelets, gemstones', 'human-body/adornments'); name(45.5, 46.44, 'A watch that tells the time', 'human-body/adornments'); name(47.9, 49.06, '15 piercing sites', 'human-body/adornments'); name(50.15, 51.65, 'Pearls on a simulated string', 'human-body/necklaceString');
