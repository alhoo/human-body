// Act 1, 0:00-0:16. A casting call. Five adults who could not be less alike, one clapperboard, and forty-seven genes.
import { GENE, sampleDNA } from '../../../src/dna.js';
import { faceOf } from '../../../src/faceShape.js';
import { BUILDS } from '../../../src/muscleTone.js';
import { SKIN_TONES } from '../../../src/vendor/params.js';
import { V, akimbo, bump, clamp, ease, flex, lerp, spring, wave } from '../cast.js';
import { pulse } from '../lyrics.js';
import { name } from '../titles.js';

const gene = (seed, set) => { const d = sampleDNA(seed).slice(); for (const [k, v] of Object.entries(set)) d[GENE[k]] = v; return d; };
/** Lean and trained: the engine's own athletic build, and its like for a woman. */
const TRAINED = { ...BUILDS.athletic.genes, region: 1 }, TONED = { strength: 1.7, shoulderHip: 0.55, upperLower: 0.25, visceral: -1.3, waistHip: -1.1 };
export const GIANT = gene(31, TRAINED), RUNNER_GENES = gene(19, TONED), STAR_GENES = gene(48, { ...TONED, strength: 1.2, shoulderHip: 0.2 }), SENIOR = gene(62, { region: 1, breast: -0.85, strength: -0.25 }), HEAVY = gene(58, { region: 1, breast: -0.65, strength: 0.25, shoulderHip: 0.35 });
/** The company. They come back in later acts, in other clothes. */
export const COMPANY = {
  petite: { kind: 'woman', seed: 14, age: 22, height: 1.54, bmi: 19.6, hipOut: 0.148, params: { face: faceOf({ jaw: -1.6, faceWidth: 0.3, chin: -1.1, chinProjection: -0.2, eyeSize: 1.8, eyeSpacing: 0.8, eyeTilt: 0.8, noseLength: -1.2, noseWidth: 0.8, noseBridge: -0.6, noseTip: 0.4, lips: 1.6, mouthWidth: 0.3, cheekbones: 1, cheekFullness: 1, midface: -1, brow: -1.2 }), skin: SKIN_TONES[7], hair: { style: 'afro', color: '#191412' }, eyes: '#382214' }, outfit: { top: { type: 'croptop', color: '#deb23c' }, bottom: { type: 'pleatedmini', color: '#28456e' }, shoes: { type: 'sneakers', color: '#f0ebe2', sole: '#f8f6f0', laces: '#deb23c' } } },
  giant: { kind: 'man', dna: GIANT, seed: 31, age: 30, height: 1.95, bmi: 24.6, muscleTone: 1.25, bodyFat: 0.1, hipOut: 0.172, navel: { type: 'hooded' }, params: { face: faceOf({ jaw: 2, faceWidth: -0.4, chin: 1.4, chinProjection: 1.5, cheekbones: 1.3, brow: 1.3, noseBridge: 1, noseWidth: 0.4, noseLength: 0.6, cheekFullness: -1, eyeSize: -0.6, mouthWidth: 1, lips: 0.5, midface: 0.5 }), skin: SKIN_TONES[4], beard: 'goatee', hair: { style: 'curly', color: '#281c15' }, eyes: '#4a2c18' }, outfit: { top: { type: 'none' }, bottom: { type: 'cargoshorts', color: '#233b5c', at: 0.29 }, shoes: { type: 'sneakers', color: '#1d2329', sole: '#f0ebe2', laces: '#f0ebe2' } } },
  heavy: { kind: 'man', dna: HEAVY, seed: 58, age: 46, height: 1.78, bmi: 33.6, hipOut: 0.215, fatPads: { bellyCc: 620, flankCc: 380 }, navel: { type: 'outie' }, skinMarks: { moleCount: 16, birthmarks: [] }, params: { face: faceOf({ faceWidth: 1.5, jaw: 1.2, cheekFullness: 2, chin: -0.8, chinProjection: -0.5, noseWidth: 1.7, noseLength: -0.6, noseTip: 0.9, noseBridge: -0.6, eyeSize: -0.6, eyeSpacing: 0.4, brow: 0.5, lips: 0.2, ears: 0.5 }), skin: SKIN_TONES[2], beard: 'short', hair: { style: 'crop', color: '#4e3426' } }, outfit: { top: { type: 'none' }, bottom: { type: 'cargotrousers', color: '#9a462f', at: 0.28 }, shoes: { type: 'boots', color: '#543822', sole: '#201a16' } } },
  senior: { kind: 'man', dna: SENIOR, seed: 62, age: 82, height: 1.69, bmi: 23.6, hipOut: 0.18, params: { face: faceOf({ faceWidth: -1.1, jaw: -0.4, chin: 0.8, noseLength: 1.2, noseBridge: 1.5, noseTip: 0.3, cheekbones: 1, cheekFullness: -1.2, brow: 1.1, ears: 1, eyeTilt: -1.7, eyeSize: -0.5, eyeSpacing: -0.5, lips: -0.8, mouthWidth: 0.5 }), skin: SKIN_TONES[1], beard: 'full', hair: { style: 'horseshoe', color: '#8d8a84' } }, outfit: { top: { type: 'wooljacket', color: '#394f63', plaid: ['#202e3d', '#17202b', '#6d7c88'], lining: '#d4cab8' }, inner: { type: 'boxytee', color: '#ece6d8' }, bottom: { type: 'bluejeans', color: '#363c44', fade: '#58626e', thread: '#7a6850' }, shoes: { type: 'dress', color: '#3b2416', sole: '#1a1410' } } },
  runner: { kind: 'woman', dna: RUNNER_GENES, axillaHair: 'shaved', seed: 19, age: 26, height: 1.72, bmi: 20.2, bodyFat: 0.17, hipOut: 0.15, params: { face: faceOf({ faceWidth: -1.3, jaw: 0.4, chin: 0.9, noseLength: 0.8, noseBridge: 1.2, noseWidth: -0.8, cheekbones: 1.3, cheekFullness: -1.4, lips: -0.4, mouthWidth: 1.5, eyeSpacing: -0.3, eyeSize: 0.3, eyeTilt: -0.5, midface: 0.9 }), skin: SKIN_TONES[2], hair: { style: 'ponytail', color: '#4d301e' }, eyes: '#355846' }, outfit: { top: { type: 'singlet', color: '#d95832' }, bottom: { type: 'runshorts', color: '#212e3d' }, shoes: { type: 'sneakers', color: '#f2eee6', sole: '#f8f6f0', laces: '#d95832' } } },
};
const ORDER = [['petite', -1.42, 0.06], ['giant', -0.72, -0.04], ['heavy', 0.06, 0], ['senior', 0.82, 0.02], ['runner', 1.5, 0.08]], CLAP = 6.94;

// "in five milliseconds flat": another body on every half beat
const TYPES = [[101, 'woman', 24, 1.62, 18.9, 'pixie', 'plaidshirt'], [58, 'man', 51, 1.72, 34, 'sidepart', 'boxytee'], [12, 'woman', 67, 1.58, 27, 'bob', 'wooljacket'], [31, 'man', 28, 1.95, 25, 'afro', 'tanktop'], [45, 'woman', 33, 1.78, 22, 'curly', 'floraldress'], [77, 'man', 74, 1.66, 22.4, 'receding', 'scrubtop'], [23, 'woman', 41, 1.68, 32, 'long', 'croptop'], [88, 'man', 19, 1.83, 19.4, 'quiff', 'fieldjacket']];
const TOP = ['#b84c32', '#2b5878', '#cfc5b2', '#d6aa3c', '#9c362c', '#335970', '#2b4a78', '#68614e'], SWAP = [9.3, 9.72, 10.14, 10.52, 10.9, 11.24, 11.56, 11.86];

// two of them train: [index in TYPES] -> what is different
const FIT = {
  3: { dna: gene(31, { ...TRAINED, region: 0 }), height: 1.86, bmi: 24.2, muscleTone: 1.25, bodyFat: 0.1, outfit: { top: { type: 'none' }, bottom: { type: 'cargoshorts', color: '#94442e' }, shoes: { type: 'sneakers', color: '#f0ebe2', sole: '#f8f6f0' } } },
  4: { dna: gene(45, TONED), bmi: 20.2, bodyFat: 0.17, outfit: { top: { type: 'runtop', color: '#257c78' }, bottom: { type: 'tights', color: '#1b343c' }, shoes: { type: 'sneakers', color: '#f0ebe2', sole: '#f8f6f0', laces: '#257c78' } } },
};
export const look = { paper: '#638f80', keyI: 4.7, skyI: 0.52, from: [-0.84, 0.58, 0.48] };
export const grade = { exposure: 1 };

// three faces on three beats: a fright, a suspicion, a laugh. [from, face, roll, pitch]
const BITS = {
  heavy: [[7.6, { lidOpen: 1, outerBrow: 1, innerBrow: 0.9, jawOpen: 0.75, lipFunnel: 0.45, nostrilFlare: 0.5 }, 0, -7], [8.14, { browLowerL: 1, browLowerR: 0.25, outerBrowR: 1, lidTightenL: 0.9, lipPress: 0.6, jawSide: 0.5, noseWrinkle: 0.35, smirk: 0.4 }, -9, 4], [8.64, { smile: 1, cheekRaise: 1, jawOpen: 0.5, lipPart: 0.7, lidTighten: 0.35, outerBrow: 0.35, dimpler: 0.5 }, 5, -5]],
  senior: [[7.64, { lidOpen: 1, innerBrow: 1, outerBrow: 0.8, lipStretch: 0.8, jawOpen: 0.35, lipPart: 0.6 }, 3, -4], [8.18, { lipPucker: 1, chinRaise: 0.5, outerBrowL: 1, browLowerR: 0.7, lidTightenR: 0.6 }, 8, 3], [8.68, { smile: 1, cheekRaise: 1, jawOpen: 0.6, lipPart: 0.8, noseWrinkle: 0.3, innerBrow: 0.3 }, -7, -7]],
};
const play = (bits, t) => { const i = Math.max(0, bits.findLastIndex(([a]) => t >= a)), [a, to, r, x] = bits[i], [, from, r0, x0] = bits[Math.max(0, i - 1)], k = i ? ease(a, a + 0.13, t) : 1, face = {}; for (const n of new Set([...Object.keys(from), ...Object.keys(to)])) face[n] = lerp(from[n] ?? 0, to[n] ?? 0, k); return [face, lerp(r0, r, k), lerp(x0, x, k)]; };

export function build({ cast, set, people }) {
  const line = [], swap = [], by = {}, once = (list, make) => { if (!list.length) list.push(...make()); };
  const company = () => { const all = ORDER.map(([k, x, z]) => Object.assign(cast(COMPANY[k]).place(x, z, -x * 0.09), { id: k, x, z, hipOut: COMPANY[k].hipOut })); all.forEach((p) => { by[p.id] = p; }); return all; };
  const bodies = () => TYPES.map(([seed, kind, age, height, bmi, hair, top], i) => Object.assign(cast({ kind, seed, age, height, bmi, bend: false, params: { skin: SKIN_TONES[[3, 1, 5, 7, 6, 0, 2, 4][i]], hair: { style: hair, color: ['#3a2418', '#6b4a32', '#b9b4aa', '#15110f', '#241712', '#cfcac0', '#7a4526', '#2a1c14'][i] }, eyes: ['#5a3a22', '#5c7a86', '#3b2416', '#2c1b11', '#352113', '#5f7f6a', '#4f6b3a', '#4a2e1a'][i] }, outfit: { top: { type: top, color: TOP[i] }, ...(top === 'wooljacket' || top === 'fieldjacket' ? { inner: { type: 'boxytee', color: '#ece6d8' } } : {}), bottom: { type: top === 'floraldress' ? 'none' : ['bluejeans', 'cargotrousers', 'bluejeans', 'cargoshorts', 'none', 'cargotrousers', 'bluejeans', 'sweatpants'][i], color: ['#2b4a78', '#3c4148', '#2a3a52', '#1f2d3d', '#000', '#5a4e42', '#263344', '#4a4e54'][i] }, shoes: { type: ['sneakers', 'dress', 'dress', 'sneakers', 'dress', 'slippers', 'sneakers', 'sneakers'][i], color: ['#f0ebe2', '#3b2416', '#5c2a22', '#f0ebe2', '#221c1a', '#7a4b34', '#c95632', '#f0ebe2'][i] } }, ...FIT[i] }), { hipOut: 0.165 + (bmi - 20) * 0.003, dna: FIT[i]?.dna ?? sampleDNA(seed) }));
  const { clapper, chart } = set.props;

  function update(t, s) {
    const cards = s.id === 'genes'; if (cards) once(swap, bodies); else once(line, company); chart.visible = true; line.forEach((p) => { p.root.visible = !cards; }); swap.forEach((p, i) => { p.root.visible = cards && (t >= SWAP[i] || i === 0) && !(t >= SWAP[i + 1]); });
    if (cards) { swap.forEach((p, i) => { if (!p.root.visible) return; const since = t - SWAP[i]; p.place(0.38, 0, 0.06); p.begin(t * 0.7); if (TYPES[i][6] !== 'boxytee') akimbo(p, i % 2 ? [1, 0] : [0, 1]); /* a wide sleeve sticks out at a bent elbow */ if (i % 3 === 1) wave(p, 'L', t, 0); p.look(V(0.2, 1.45, 4), 1, { roll: i % 2 ? 4 : -4 }); p.end(t, { smile: 0.55, outerBrow: 0.35 * Math.exp(-since * 5) }, { sing: 1, blinks: 0 }); p.root.scale.setScalar((1 / p.actor.scaleFactor) * (1 - 0.05 * Math.exp(-Math.max(0, since) * 16))); }); return; }
    const eye = V(0, 1.45, 4.6), startle = ease(CLAP, CLAP + 0.1, t) * Math.exp(-Math.max(0, t - CLAP) * 2.6), jolt = bump(t, CLAP + 0.12, 0.06), bob = pulse(t) * (t < CLAP ? 1 : 0.5);
    for (const p of line) {
      p.place(p.x, p.z, -p.x * 0.09); p.begin(t); const { id } = p; let mood = { smile: 0.4 }, sing = 0, gaze = eye, roll = 0, pitch = 0;
      if (id === 'petite') { akimbo(p); roll = 5; mood = { smile: 0.62, outerBrowL: 0.4 }; sing = t < 6 ? 1 : 0; }
      if (id === 'giant') { const up = ease(1.5, 2.1, t) * (1 - ease(CLAP, CLAP + 0.2, t)) + ease(8.1, 8.5, t); flex(p, clamp(up), bob); pitch = -4; mood = { smile: 0.3, browLower: 0.25, chinRaise: 0.3 }; sing = t < 6 ? 0.9 : 0; }
      if (id === 'heavy' && s.id === 'navels') { akimbo(p); mood = { smile: 0.8, cheekRaise: 0.6 }; } else if (id === 'heavy') { const q = p.at('Spine1'), pat = 0.016 * bob; p.reach('L', q.clone().add(V(0.135, 0.02, 0.265 - pat)), V(1, -0.5, -0.4)); p.reach('R', q.clone().add(V(-0.135, 0.02, 0.265 - pat)), V(-1, -0.5, -0.4)); p.set('L_Hand', 8, -62, -10).set('R_Hand', 8, 62, 10); p.hand('L', 0.12, 0.25).hand('R', 0.12, 0.25); mood = { smile: 0.8, cheekRaise: 0.6 }; sing = t < 6 || t > 15.3 ? 1 : 0; roll = -3; }
      if (id === 'senior') { const c = p.at('Spine2'); p.reach('L', c.clone().add(V(0.125, -0.02, 0.17)), V(1, -0.55, 0)); p.reach('R', c.clone().add(V(-0.125, -0.02, 0.17)), V(-1, -0.55, 0)); p.set('L_Hand', 0, -40, 26).set('R_Hand', 0, 40, -26); p.hand('L', [0, 0.6, 0.7, 0.75, 0.8]).hand('R', [0, 0.6, 0.7, 0.75, 0.8]); mood = { smile: 0.7, cheekRaise: 0.6, outerBrow: 0.3 }; sing = t < 6 || (t > 13.4 && t < 14.6) ? 1 : 0; pitch = 5 * bob; }
      if (id === 'runner') { const up = s.id === 'faces' ? 0 : ease(3.55, 3.95, t) * (1 - ease(5.4, 5.9, t)); akimbo(p); wave(p, 'L', t, up, [0.2, 0.36]); const wink = ease(3.22, 3.3, t) * (1 - ease(3.5, 3.6, t)); mood = { smile: 0.75 + 0.2 * wink, cheekRaise: 0.5 }; if (wink > 0) mood = { ...mood, blinkL: wink, cheekRaiseL: 0.5 + 0.5 * wink, outerBrowR: 0.6 * wink }; sing = t < 6 ? 1 : 0; roll = 4 * Math.sin(t * 3.1); }
      if (s.id === 'faces') gaze = V(p.x + 0.1, p.at('Head').y + 0.08, 1.4);
      if (s.id === 'tall') { if (id === 'giant') { gaze = by.petite.at('Head').add(V(0.02, 0.1, 0.05)); mood = { smile: 0.25 + 0.5 * ease(13.1, 13.4, t), outerBrow: 0.7 * ease(12.9, 13.2, t) }; sing = t < 13 ? 1 : 0; } if (id === 'petite') { gaze = by.giant.at('Head').add(V(0, 0.08, 0.06)); mood = { smile: 0.5, innerBrow: 0.2, outerBrow: 0.55, chinRaise: 0.4 }; sing = t > 12.98 ? 1 : 0; roll = 0; } }
      if (s.id === 'eighty') { const w = 0.5 + 0.5 * Math.sin((t - 13.6) * 21); mood = { ...mood, outerBrowL: 0.9 * w, outerBrowR: 0.9 * (1 - w) }; }
      if (s.id === 'startle' && BITS[id]) { const [m, r, x] = play(BITS[id], t); mood = m; roll = r; pitch = x; }
      p.turn('Spine1', 5 * bob * (id === 'senior' ? 1 : 0.35)); p.turn('Spine2', -13 * jolt, 0, 0);
      p.look(gaze, 1, { head: 0.72, roll, pitch: pitch - 9 * jolt }); if (startle > 0.02 && s.id !== 'startle') mood = { ...mood, smile: (mood.smile ?? 0) * (1 - startle), outerBrow: 1.05 * startle, innerBrow: 0.9 * startle, lipFunnel: 0.35 * startle, jawOpen: 0.45 * startle, lidOpen: 0.9 * startle, blink: jolt }; p.end(t, mood, { sing, blinks: startle > 0.1 || s.id === 'startle' || (id === 'runner' && t > 2.9 && t < 3.67) ? 0 : 1 });
    }
    if (t > 5.7 && t < 8.2) { const y = 1.17 - 0.75 * (1 - spring(t - 5.78, 1.5, 6)) - 0.9 * ease(7.62, 7.95, t); clapper.visible = true; clapper.position.set(0.5, y, 2.72); clapper.rotation.set(-0.06, -0.12, 0.045 * Math.sin(t * 2) + 0.05 * jolt); clapper.userData.hinge.rotation.z = t < CLAP ? 0.52 * ease(6.1, 6.5, t) * (1 - ease(CLAP - 0.07, CLAP, t)) : 0.05 * jolt; }
  }

  const draw = (g, t, { shot, project, pill, out, SANS, MONO }) => {
    if (shot.id === 'line' && t > 3.62 && t < 5.95) { const a = out((t - 3.7) / 0.3) * clamp((5.95 - t) / 0.2); g.save(); g.globalAlpha = a; g.textAlign = 'center'; g.fillStyle = '#fffaf0'; g.shadowColor = 'rgb(10 16 14 / .35)'; g.shadowBlur = 34; g.font = `800 148px ${SANS}`; g.letterSpacing = '-4px'; ['Forty-', 'Seven', 'Genes'].forEach((w, i) => { const at = [3.72, 4.4, 5.02][i], k = spring(t - at, 2.6, 8); if (k <= 0) return; g.save(); g.translate([560, 958, 1400][i], 176); g.scale(0.8 + 0.2 * k, 0.8 + 0.2 * k); g.fillText(w, 0, 0); g.restore(); }); g.restore(); }
    if (shot.id === 'genes') { const i = Math.max(0, SWAP.findLastIndex((x) => t >= x)), p = swap[i].c.person, rows = [['sex', p.sex], ['age', `${Math.round(p.age)}`], ['height', `${p.height.toFixed(2)} m`], ['weight', `${p.weight.toFixed(1)} kg`], ['BMI', p.bmi.toFixed(1)]]; g.save(); g.globalAlpha = out((t - 9.24) / 0.25); g.fillStyle = 'rgb(22 28 26 / .9)'; g.beginPath(); g.roundRect(1290, 262, 500, 556, 26); g.fill(); g.textBaseline = 'alphabetic'; rows.forEach(([a, b], k) => { const y = 336 + k * 56; g.font = `500 30px ${MONO}`; g.textAlign = 'left'; g.fillStyle = '#9fb3aa'; g.fillText(a, 1332, y); g.textAlign = 'right'; g.fillStyle = '#fffaf0'; g.fillText(b, 1748, y); }); const d = swap[i].dna; const n = 47, w = 416 / n; for (let k = 0; k < n; k++) { const v = clamp((d[k] ?? 0) / 2.4, -1, 1), h = Math.max(3, Math.abs(v) * 66); g.fillStyle = v < 0 ? '#ff8a5c' : '#9fc7b8'; g.fillRect(1332 + k * w, 706 - (v > 0 ? h : 0), w - 2.4, h); } g.font = `500 24px ${MONO}`; g.textAlign = 'left'; g.fillStyle = '#9fb3aa'; g.fillText('47 genes', 1332, 794); g.restore(); }
    if (shot.id === 'tall') { const tag = (p, text, at) => { const [x, y] = project(p.at('Head').add(V(0, 0.33, 0))); pill(g, x, Math.max(64, y), text, { a: out((t - at) / 0.2), size: 38, bg: '#d9482b' }); }; tag(by.giant, '1.95 m', 12.66); tag(by.petite, '1.54 m', 13.06); }
    if (shot.id === 'eighty') { const [x, y] = project(by.senior.at('Head').add(V(0.24, 0.12, 0))); pill(g, x + 60, y, 'age 82', { a: out((t - 13.94) / 0.2), size: 40, bg: '#d9482b' }); }
    if (shot.id === 'navels') { for (const [p, text, at] of [[V(by.giant.x, 1.196, 0.15), 'hooded', 14.62], [V(by.heavy.x, 1.04, 0.3), 'outie', 14.86]]) { const [x, y] = project(p); pill(g, x, y - 118, text, { a: out((t - at) / 0.2), size: 34 }); } }
  };
  return { update, draw, by, line, swap };
}

const cams = {
  faces: (t, u, A) => { const v = clamp((t - 1.7) / 0.4, 0, 4.98), i = Math.floor(v), k = Math.min(4, i + 1), w = ease(0.7, 1, v - i) * (i < 4 ? 1 : 0), e = A.line[i].eyes().lerp(A.line[k].eyes(), w), z = lerp(1.32, 1.24, (v - i) * (1 - w)); return { pos: [e.x + 0.1, e.y + 0.02, e.z + z], at: [e.x, e.y - 0.06, e.z], focus: e.toArray(), fov: 25, lens: 0.012, radius: 1.5, light: [e.x, 1.4, 0] }; },
};
export const shots = [
  { id: 'feet', a: 0, moments: 3, cam: (t) => { const x = lerp(-1.62, 1.35, ease(-0.5, 1.95, t)); return { pos: [x + 0.25, 0.2, 1.75], at: [x, 0.17, 0], fov: 27, lens: 0.022, radius: 2.4, light: [0, 1.1, 0] }; } },
  { id: 'faces', a: 1.7, moments: 2, cam: cams.faces },
  { id: 'line', a: 3.7, moments: 2, cam: (t, u) => ({ pos: [lerp(-0.45, 0.25, u), 1.22, lerp(5.95, 4.95, ease(0.5, 1, u))], at: [0.04, lerp(1.32, 1.1, ease(0.5, 0.75, u)), 0], focus: [0.4, 1.1, 2.72 * ease(5.95, 6.4, t) * (1 - ease(7.2, 7.5, t))], fov: 31, lens: 0.02, radius: 3, shake: 0.012 * Math.exp(-Math.max(0, t - CLAP) * 9) * (t > CLAP ? 1 : 0) }) },
  { id: 'startle', a: 7.67, moments: 3, cam: (t, u, A) => ({ pos: [lerp(0.55, 0.45, u), 1.6, 1.95], at: [0.44, 1.545, 0], focus: A.by.senior.eyes().toArray(), fov: 21.5, lens: 0.011, radius: 2.4, light: [0, 1.2, 0] }) },
  { id: 'genes', a: 9.17, cam: (t, u) => ({ pos: [lerp(0.62, 0.5, u), 1.16, 5.1], at: [0.5, 0.99, 0], fov: 26, lens: 0.02 }) },
  { id: 'tall', a: 12.14, moments: 2, look: { from: [-0.94, 0.66, 0.34], keyI: 5.0, skyI: 0.44 }, cam: (t, u, A) => { const d = ease(12.86, 13.12, t); return { pos: [lerp(-0.72, -1.06, d), lerp(1.86, 1.55, d), lerp(1.75, 2.5, d)], at: [lerp(-0.72, -1.05, d), lerp(1.76, 1.5, d), 0], focus: (d < 0.5 ? A.by.giant : A.by.petite).eyes().toArray(), fov: 28, lens: 0.014, radius: 2.4, light: [-0.8, 1.2, 0] }; } },
  { id: 'eighty', a: 13.6, cam: (t, u, A) => ({ pos: [lerp(0.66, 0.76, u), 1.56, 1.02], at: [0.86, 1.52, 0.06], focus: A.by.senior.eyes().toArray(), fov: 26, lens: 0.009, radius: 1.6 }) },
  { id: 'navels', a: 14.52, cam: (t, u) => ({ pos: [lerp(-0.33, -0.28, u), 1.32, 1.68], at: [lerp(-0.33, -0.28, u), 1.31, 0], fov: 25, lens: 0.016, radius: 1.8 }) },
  { id: 'softfat', a: 15.36, cam: (t, u, A) => ({ pos: [0.32, 1.42, lerp(1.95, 1.7, ease(0, 1, u))], at: [0.07, 1.34, 0.05], focus: A.by.heavy.eyes().toArray(), fov: 29, lens: 0.012, radius: 1.8 }) },
];

name(1.75, 3.65, 'Adults of every build', 'human-body/shape'); name(7.75, 9.1, 'A face that can act', 'human-body/faceExpression'); name(9.3, 12.1, 'New genes, new body', 'human-body/dna'); name(12.2, 13.5, 'Lean, muscular, low fat', 'human-body/muscleTone'); name(14.6, 15.34, 'Five kinds of navel', 'human-body/bellyButton', 'left'); name(15.44, 16.3, 'Soft-fat sculpting', 'human-body/shape');
