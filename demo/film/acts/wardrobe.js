// Act 4, 0:38-0:44. A spin for every outfit, until one of them hits back.
import { SKIN_TONES } from '../../../src/vendor/params.js';
import { wear } from '../../../src/character.js';
import { V, akimbo, bump, clamp, ease, lerp, shadows } from '../cast.js';
import { pulse } from '../lyrics.js';
import { name } from '../titles.js';
import { STAR_GENES } from './casting.js';

export const look = { paper: '#e9a63a', keyI: 3.9, skyI: 1.25, env: 0.45, rimWarm: 1.3, from: [-0.5, 0.5, 0.86] };
export const grade = { exposure: 0.96 };
/** The star of the second half: she comes back for the jewels and the finale. */
export const STAR = { kind: 'woman', axillaHair: 'shaved', dna: STAR_GENES, seed: 48, age: 27, height: 1.73, bmi: 19.9, hipOut: 0.148, params: { skin: SKIN_TONES[4], hair: { style: 'bob', color: '#201713' }, eyes: '#3d281a' } };
const LOOKS = [
  [37.0, 'raincoat', { top: { type: 'raincoat', color: '#ffd23c' }, inner: { type: 'turtleneck', color: '#f4eee0' }, bottom: { type: 'leggings', color: '#22303c' }, shoes: { type: 'wellies', color: '#c8412f', sole: '#181c1a' } }],
  [38.51, 'hoodie, joggers', { top: { type: 'hoodie', color: '#3b7d72' }, bottom: { type: 'joggers', color: '#2b3138' }, shoes: { type: 'sneakers', color: '#f4efe6', sole: '#ffffff', laces: '#e0522e' }, hat: { type: 'bobble', color: '#e0522e', color2: '#f4eee0' } }],
  [39.0, 'leather, pleats', { top: { type: 'leather', color: '#1f1b1c' }, inner: { type: 'tee', color: '#f4eee0' }, bottom: { type: 'pleated', color: '#a3321f' }, shoes: { type: 'boots', color: '#1b1817', sole: '#121010' } }],
  [39.52, 'plaid flannel', { top: { type: 'flannel', color: '#a8301f', color2: '#1c2226', pattern: 'plaid' }, bottom: { type: 'jeans', color: '#2f4a70' }, shoes: { type: 'boots', color: '#5c3a21', sole: '#201a16' }, hat: { type: 'hardhat', color: '#f4eee0' }, gloves: { type: 'work', color: '#7c5d3f' } }],
  [40.68, 'trench coat', { top: { type: 'trenchcoat', color: '#c9a877', open: 0.7 }, inner: { type: 'sweater', color: '#243542', color2: '#efe9dc', pattern: 'stripes' }, bottom: { type: 'trousers', color: '#222730' }, shoes: { type: 'dress', color: '#3b2416', sole: '#181c1a' }, hat: { type: 'fedora', color: '#332b26' } }],
  [41.34, 'floral dress', { top: { type: 'sundress', color: '#1f5a5c', color2: '#ffd9a0', pattern: 'floral' }, bottom: { type: 'none' }, shoes: { type: 'sneakers', color: '#f2eee6', sole: '#faf8f2' }, hat: { type: 'none' } }],
  [42.8, 'boxing gloves', { top: { type: 'sundress', color: '#1f5a5c', color2: '#ffd9a0', pattern: 'floral' }, bottom: { type: 'none' }, shoes: { type: 'sneakers', color: '#f2eee6', sole: '#faf8f2' }, hat: { type: 'none' }, gloves: { type: 'boxing', color: '#d42a20' } }],
];
const PUNCH = 43.8;

export function build({ people, cast, set }) {
  const p = cast({ ...STAR, outfit: LOOKS[0][2], bend: false }); p.hipOut = STAR.hipOut; let worn = 0; const { rail } = set.props;
  const dress = (i) => { if (i === worn) return; worn = i; wear(people, p.c, LOOKS[i][2]); shadows(p.root); };

  function update(t, s) {
    const i = Math.max(0, LOOKS.findLastIndex(([a]) => t >= a)); dress(i); rail.visible = true; rail.position.set(-1.35, 0, -0.95); rail.rotation.y = 0.32;
    // she turns once round for every outfit: the change is in the fastest part of the turn
    let turn = 0; for (const [a] of LOOKS.slice(1, 6)) { const w = ease(a - 0.17, a + 0.17, t); if (w > 0 && w < 1) turn = w * Math.PI * 2; }
    const wait = ease(41.98, 42.16, t), glove = ease(42.66, 42.86, t), beat = pulse(t), jab = (a, l = 0.09) => ease(a - l, a, t) * (1 - ease(a + 0.05, a + 0.2, t)), J1 = jab(43.16), J2 = jab(43.42), KO = ease(PUNCH - 0.17, PUNCH, t), wind = ease(43.52, 43.62, t) * (1 - KO);
    p.place(0, 0, (0.12 + turn) * (1 - glove) - 0.18 * glove).begin(t);
    if (wait < 1) { const side = i % 2; p.turn('Pelvis', 0, 0, (side ? 4 : -4) * (1 - wait)); akimbo(p, side ? [1 - wait, 0.001] : [0.001, 1 - wait]); if (i === 3) { p.reach('R', p.at('Head').add(V(-0.13, 0.12, 0.1)), V(-1, 0.1, 0), 1 - wait); p.hand('R', 0.3, 0.1); } p.look(V(0.1, 1.45, 4), 1, { roll: (side ? -6 : 6) * (1 - wait) }); }
    if (wait > 0 && glove < 1) { for (const [n, k] of [['L', 1], ['R', -1]]) { if (k > 0) { p.reach(n, p.at('Pelvis').add(V(0.24, 0.1, 0.05)), V(1, -0.1, -0.6), wait); p.hand(n, [0.1, 0.35, 0.4, 0.45, 0.5], 0.1, wait); continue; } const stop = ease(41.98, 42.2, t); p.reach(n, p.at('R_UpperArm').add(V(0.07, 0.02, lerp(0.2, 0.46, stop))), V(-0.7, -1, 0), wait); p.palm(n, V(0.08, 1, -0.05), V(0.06, 0.02, 1), wait); p.hand(n, 0.03, 0.4, wait); } p.look(p.at('Head').add(V(0.24 * clamp(3 * Math.sin((t - 42.02) * 8.5), -1, 1), -0.02, 0.5)), wait, { head: 0.55, pitch: -3 }); }
    if (glove > 0) {
      for (const [n, k, j] of [['L', 1, Math.max(J1, 0)], ['R', -1, Math.max(J2, 0)]]) { const guard = p.at('Head').add(V(k * 0.19, -0.2 + 0.02 * beat, 0.23)), hit = V(k * 0.17, 1.42, 0.66); p.reach(n, guard.lerp(hit, j), V(k * 0.8, -1, 0.1), glove); p.set(`${n}_Hand`, 0, 0, 0, glove); p.hand(n, 0.9, 0, glove); }
      if (KO > 0 || wind > 0) { p.turn('Spine2', 0, 26 * wind - 26 * KO); p.reach('R', p.at('R_UpperArm').add(V(-0.1, -0.12, -0.05)).lerp(V(0.03, 1.46, 0.95), KO), V(-1, -0.7, 0), Math.max(KO, wind)); }
      p.look(V(0.05, 1.45, 3), glove, { roll: 5 * Math.sin(t * 8), pitch: 7 });
    }
    const worry = wait * (1 - glove), mood = glove > 0.5 ? { smile: 0.25 + 0.5 * (1 - KO), browLower: 0.6, lidTighten: 0.4, lipPress: 0.2, noseWrinkle: 0.3 * KO } : { smile: 0.75 * (1 - wait), cheekRaise: 0.5 * (1 - wait), innerBrow: 0.8 * worry, outerBrow: 0.7 * worry, jawOpen: 0.2 * worry };
    p.end(t, mood, { sing: t > 39.4 ? 1 : 0 });
  }

  const draw = (g, t, { pill, out, SANS }) => {
    const i = LOOKS.findLastIndex(([a]) => t >= a); if (i >= 0 && t < PUNCH - 0.12 && !(t > 41.95 && t < 42.8)) pill(g, 1824, 958, LOOKS[i][1], { a: out((t - LOOKS[i][0]) / 0.16), size: 38, align: 'right', bg: i === 6 ? '#d42a20' : '#161c1a' });
    // the glove fills the lens
    const k = ease(PUNCH - 0.035, PUNCH + 0.05, t); if (k > 0) { g.save(); const q = g.createRadialGradient(900, 480, 60, 960, 540, 1250); q.addColorStop(0, '#e23a2c'); q.addColorStop(0.55, '#b81d16'); q.addColorStop(1, '#5e0d0b'); g.globalAlpha = k; g.fillStyle = q; g.fillRect(0, 0, 1920, 1080); g.restore(); const f = 1 - ease(PUNCH + 0.02, PUNCH + 0.12, t); if (f > 0 && k > 0.9) { g.globalAlpha = f; g.fillStyle = '#fff6e8'; g.fillRect(0, 0, 1920, 1080); g.globalAlpha = 1; } }
  };
  return { update, draw, p };
}

export const shots = [
  { id: 'rail', a: 38.14, moments: 6, samples: 24, cam: (t, u) => ({ pos: [lerp(-0.55, 0.5, u), 1.05, lerp(4.5, 4.2, u)], at: [-0.12, 0.96, 0], focus: [0, 1.2, 0.1], fov: 28, lens: 0.02, radius: 2 }) },
  { id: 'runway', a: 39.42, moments: 6, samples: 24, cam: (t, u) => ({ pos: [lerp(0.5, -0.3, u), 1.18, lerp(3.35, 3.1, u)], at: [-0.04, 1.08, 0], focus: [0, 1.3, 0.1], fov: 31, lens: 0.02, radius: 1.8 }) },
  { id: 'wait', a: 41.98, moments: 3, samples: 28, cam: (t, u, A) => ({ pos: [-0.02, 1.46, lerp(1.34, 1.26, u)], at: [-0.05, 1.43, 0.2], focus: A.p.at('right_hand_middle_1').lerp(A.p.at('R_Hand'), 0.4).add(V(0, 0, 0.02)).toArray(), fov: 28, lens: 0.0045, radius: 1.1 }) },
  { id: 'gloves', look: { skyI: 1.25, hemiI: 0.22 }, a: 42.78, moments: 6, samples: 24, cam: (t, u, A) => { const pop = 0.12 * Math.exp(-(t - 42.78) * 14); return { pos: [0.02, 1.44, 1.72 + pop], at: [0, 1.4, 0.05], focus: A.p.eyes().toArray(), fov: 30, lens: 0.011, radius: 1.3, shake: 0.02 * (bump(t, 43.18, 0.05) + bump(t, 43.44, 0.05)) }; } },
];

name(38.2, 39.4, 'A wardrobe that fits everyone', 'human-body/character'); name(42.05, 42.76, 'Palm lines and creases', 'human-body/handLook'); name(39.55, 41.9, 'Plaid, floral, stripes, denim', 'human-body/character');
