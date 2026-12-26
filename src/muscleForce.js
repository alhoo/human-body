// How hard each muscle pulls while a body moves.
//
//   const force = muscleForces(actor, inside, walk);      // inside: fitAnatomy(...), walk: createGait(...).at(1.3) or createSquat(...)
//   force.at(t, levels)                                   // share of its strength that each muscle uses, for createAnatomyView's setEffort
//   force.newtons(t, 'soleus', 'L')
//
// 1. jointLoads.js says what turning force every joint needs at every moment.
// 2. A muscle turns a joint by its pull times its lever. The levers are those of a body of 1.70 m, scaled to this person's height;
//    those of hip, knee and elbow change as the joint bends. A muscle over two joints turns both.
// 3. What a muscle can pull at most follows from this person's own muscle: its volume in the fitted anatomy divided by the length of its
//    fibres, times what a square centimetre of muscle can pull.
// 4. Many muscles can do the same work. The body shares it so that none tires early; the usual model of that is the least sum of squared
//    efforts (Crowninshield & Brand 1981), which is solved here for all joints together.
//
// An estimate, not a measurement: tendons that store energy, muscles that brace a joint from both sides, and what a muscle loses by being
// short, long or fast are left out. Not for medical use.
//
// Fibre lengths of the leg are those of the full-body model of Rajagopal et al. 2016 (opensim-org/opensim-models), which has them from Ward
// et al. 2009; test/muscle-work-men.test.mjs also holds the strengths against that model. The levers, and the fibres of arm, neck and trunk,
// are rounded typical values that have not been checked against a published table one by one.

import * as THREE from 'three';
import { jointLoads } from './jointLoads.js';
import { clamp, smoothstep } from './vendor/geometry.js';

export const PULL = 55; // newtons per square centimetre of muscle across its fibres
const TALL = 1.7; // metres; the body the table is written for
const { sin, min } = Math;

/**
 * The joints' ways to turn, for one side of the body. Levers in centimetres; positive turns the way of the name.
 *   hipBend forwards, hipIn towards the other leg, hipOut foot outwards, knee straight, ankle toes down, sole inwards;
 *   arm: a pull of the upper arm towards a direction from the shoulder [aside, up, forwards], and `armOut` turning it outwards;
 *   girdle: collarbone and shoulder up; protract: shoulder forward around the chest; blade: shoulder blade turned up under a raised arm; elbow bent, palm turned up, wrist bent to the palm;
 *   back straightened, backSide leant to this side, backTurn turned to this side; the same for the neck.
 */
const WAYS = ['hipBend', 'hipIn', 'hipOut', 'knee', 'ankle', 'sole', 'armX', 'armY', 'armZ', 'girdle', 'protract', 'blade', 'elbow', 'palm', 'wrist'], SHARED = ['back', 'backSide', 'backTurn', 'neck', 'neckSide', 'neckTurn'];

/**
 * One line per muscle: label, group, length of its fibres in cm, levers. `of`: the tissues of the anatomy it is made of, if not its own name;
 * `part`: which part of a broad muscle, see SPLIT. `share` of the volume of `size` (or else of its tissues) that is its own. h: bend of the hip, k: of the knee, e: of the elbow, in radians.
 */
const M = (label, group, fibre, levers, more = {}) => ({ label, group, fibre, levers, ...more });
// the atlas draws the border between the two calf muscles too deep; their shares are those of Ward et al. 2009
const CALF = ['soleus', 'gastrocnemius medial', 'gastrocnemius lateral'];
export const MUSCLES = {
  // hip
  'gluteus maximus': M('Gluteus maximus', 'Hip', 15.7, ({ h }) => ({ hipBend: -(6.5 - 1.9 * h), hipOut: 1 - 0.4 * h })),
  'gluteus medius': M('Gluteus medius', 'Hip', 7.3, ({ h }) => ({ hipBend: -1, hipIn: -6, hipOut: 0.2 - 1.6 * h })),
  'gluteus minimus': M('Gluteus minimus', 'Hip', 5.4, ({ h }) => ({ hipBend: -0.2, hipIn: -5.4, hipOut: -0.6 - 1.2 * h })),
  'hip rotators': M('Deep rotators', 'Hip', 4, ({ h }) => ({ hipBend: -0.5, hipIn: -0.8 - 1.8 * h, hipOut: 2.8 - 1.6 * h })),
  iliopsoas: M('Iliopsoas', 'Hip', 11.2, ({ h }) => ({ hipBend: 3.4 + 0.6 * h, hipIn: 0.3 }), { of: ['iliacus', 'psoas major'] }),
  'tensor fasciae latae': M('Tensor fasciae latae', 'Hip', 9.5, () => ({ hipBend: 5, hipIn: -5, hipOut: -1, knee: 0.4 })),
  // thigh
  'rectus femoris': M('Rectus femoris', 'Thigh', 7.6, ({ k }) => ({ hipBend: 4.3, hipIn: -1.6, knee: 3.8 + 0.9 * sin(2.4 * min(k, 2)) })),
  vastus: M('Vastus', 'Thigh', 9.8, ({ k }) => ({ knee: 3.8 + 0.9 * sin(2.4 * min(k, 2)) }), { of: ['vastus lateralis', 'vastus medialis', 'vastus intermedius'] }),
  sartorius: M('Sartorius', 'Thigh', 40.3, ({ k }) => ({ hipBend: 5, hipIn: -2.5, hipOut: 1, knee: -1.8 - 1.2 * sin(k) })),
  'adductor longus': M('Adductor longus', 'Thigh', 10.6, ({ h }) => ({ hipBend: Math.max(-3.5, 4 - 3.9 * h), hipIn: 6.6, hipOut: 0.4 }), { of: ['adductor longus', 'adductor brevis', 'pectineus'] }),
  'adductor magnus': M('Adductor magnus', 'Thigh', 14.4, ({ h }) => ({ hipBend: -2 - 3 * clamp(h / 1.3, 0, 1), hipIn: 5, hipOut: 0.3 })),
  gracilis: M('Gracilis', 'Thigh', 22.8, ({ h, k }) => ({ hipBend: Math.max(-3, 2.5 - 4 * h), hipIn: 7, knee: -3.2 - 1.5 * sin(k) })),
  hamstrings: M('Hamstrings', 'Thigh', 9.5, ({ h, k }) => ({ hipBend: -(5.6 + sin(2.6 * h)), hipIn: 2, knee: -2.7 - 1.7 * sin(k) }), { of: ['biceps femoris long', 'semimembranosus', 'semitendinosus'] }),
  'biceps femoris short': M('Short biceps femoris', 'Thigh', 11, ({ k }) => ({ knee: -2.2 - 1.3 * sin(k) })),
  // lower leg
  gastrocnemius: M('Gastrocnemius', 'Lower leg', 5.5, ({ k }) => ({ knee: -1.9 - 0.6 * sin(k), ankle: 4.7 }), { of: ['gastrocnemius medial', 'gastrocnemius lateral'], size: CALF, share: 0.4 }),
  soleus: M('Soleus', 'Lower leg', 4.4, () => ({ ankle: 4.7 }), { size: CALF, share: 0.6 }),
  'tibialis posterior': M('Tibialis posterior', 'Lower leg', 3.8, () => ({ ankle: 1, sole: 2.2 })),
  'calf deep': M('Toe benders', 'Lower leg', 5, () => ({ ankle: 1.8, sole: 1.5 })),
  fibularis: M('Peroneus', 'Lower leg', 4.9, () => ({ ankle: 1, sole: -2.5 })),
  'tibialis anterior': M('Tibialis anterior', 'Lower leg', 6.8, () => ({ ankle: -3.9, sole: 0.8 })),
  'toe extensors': M('Toe lifters', 'Lower leg', 7, () => ({ ankle: -3.6, sole: -1.5 })),
  // trunk
  'erector spinae': M('Erector spinae', 'Trunk', 11, () => ({ back: 6, backSide: 2.8, backTurn: 0.5 }), { of: ['erector spinae', 'multifidus'] }),
  'quadratus lumborum': M('Quadratus lumborum', 'Trunk', 7, () => ({ back: 2.5, backSide: 6.5 })),
  'rectus abdominis': M('Rectus abdominis', 'Trunk', 29, () => ({ back: -8.5, backSide: 3.5 })),
  'external oblique': M('Outer oblique', 'Trunk', 15, () => ({ back: -3.5, backSide: 10, backTurn: -7 })),
  'abdominal wall': M('Inner oblique', 'Trunk', 12, () => ({ back: -2.5, backSide: 9, backTurn: 7 })),
  // neck
  'neck back': M('Back of neck', 'Neck', 8, () => ({ neck: 3.5, neckSide: 2.5, neckTurn: 2.5 }), { of: ['splenius'] }),
  'neck front': M('Front of neck', 'Neck', 6, () => ({ neck: -2.4, neckSide: 0.8 }), { of: ['neck front', 'neck deep'] }),
  'neck side': M('Side of neck', 'Neck', 14, () => ({ neck: -2.2, neckSide: 3.8, neckTurn: -3 }), { of: ['sternocleidomastoid', 'scalenes'] }),
  // shoulder
  'upper trapezius': M('Upper trapezius', 'Shoulder', 9, () => ({ girdle: 7, blade: 1.5, neck: 1.6, neckSide: 1.5 }), { of: ['trapezius'], part: ['trapezius', 0], share: 0.35 }),
  'middle trapezius': M('Middle trapezius', 'Shoulder', 11, () => ({ girdle: 1.5, protract: -8, blade: 0.8 }), { of: ['trapezius'], part: ['trapezius', 1], share: 0.35 }),
  'lower trapezius': M('Lower trapezius', 'Shoulder', 13, () => ({ girdle: -1.5, blade: 4.5, protract: -4 }), { of: ['trapezius'], part: ['trapezius', 2], share: 0.3 }),
  'levator scapulae': M('Levator scapulae', 'Shoulder', 12, () => ({ girdle: 3, blade: -2, neck: 1.5, neckSide: 3 })),
  rhomboids: M('Rhomboids', 'Shoulder', 10, () => ({ girdle: 1, protract: -7, blade: -3 })),
  'serratus anterior': M('Serratus', 'Shoulder', 10, () => ({ blade: 6, protract: 8 })),
  'front deltoid': M('Front deltoid', 'Shoulder', 9.8, () => ({ arm: [0.2, 0.75, 0.6, 3.5], armOut: -0.5 }), { of: ['deltoid'], part: ['deltoid', 0], share: 0.4 }),
  'side deltoid': M('Side deltoid', 'Shoulder', 9.5, () => ({ arm: [0.5, 0.85, 0.1, 3] }), { of: ['deltoid'], part: ['deltoid', 1], share: 0.4 }),
  'back deltoid': M('Back deltoid', 'Shoulder', 10.5, () => ({ arm: [0.15, -0.05, -0.97, 4.2], armOut: 0.6 }), { of: ['deltoid'], part: ['deltoid', 2], share: 0.2 }),
  supraspinatus: M('Supraspinatus', 'Shoulder', 6.8, () => ({ arm: [-0.2, 0.97, 0.05, 2.1], armOut: 0.3 })),
  infraspinatus: M('Infraspinatus', 'Shoulder', 7.6, () => ({ arm: [-0.5, 0.3, -0.8, 1], armOut: 2.2 }), { of: ['infraspinatus', 'teres minor'] }),
  subscapularis: M('Subscapularis', 'Shoulder', 8.7, () => ({ arm: [-0.8, 0.3, 0.4, 0.9], armOut: -2.1 })),
  // chest and side of the back
  'upper chest': M('Upper chest', 'Chest and back', 14.5, () => ({ arm: [-0.72, 0.3, 0.63, 4], armOut: -0.9 }), { of: ['pectoralis major'], part: ['pectoralis major', 0], share: 0.35 }),
  'lower chest': M('Lower chest', 'Chest and back', 15, () => ({ arm: [-0.75, -0.4, 0.53, 4.4], armOut: -1, girdle: -2, protract: 2 }), { of: ['pectoralis major'], part: ['pectoralis major', 1], share: 0.65 }),
  'latissimus dorsi': M('Latissimus dorsi', 'Chest and back', 26, () => ({ arm: [-0.5, -0.6, -0.62, 4], armOut: -1, girdle: -3, protract: -4 }), { of: ['latissimus dorsi', 'teres major'] }),
  // arm
  'biceps brachii': M('Biceps', 'Arm', 13, ({ e }) => ({ elbow: 2.5 + 2 * sin(e), palm: 0.9, arm: [-0.1, 0.5, 0.85, 1.4] })),
  brachialis: M('Brachialis', 'Arm', 8.6, ({ e }) => ({ elbow: 1.5 + sin(e) }), { of: ['brachialis', 'coracobrachialis'] }),
  'triceps brachii': M('Triceps', 'Arm', 12, () => ({ elbow: -2.2, arm: [-0.1, -0.1, -1, 0.9] })),
  brachioradialis: M('Brachioradialis', 'Arm', 17, ({ e }) => ({ elbow: 3.5 + 3.5 * sin(e) })),
  pronators: M('Forearm twist', 'Arm', 4.5, ({ e }) => ({ elbow: 0.8 + 0.6 * sin(e), palm: -0.9 }), { of: ['pronator teres', 'pronator quadratus', 'supinator'] }),
  'inner forearm': M('Inner forearm', 'Arm', 7, () => ({ wrist: 1.6, elbow: 0.2 }), { of: ['flexor carpi radialis', 'flexor carpi ulnaris', 'flexor digitorum superficialis', 'flexor digitorum profundus', 'palmaris longus'] }),
  'outer forearm': M('Outer forearm', 'Arm', 7, ({ e }) => ({ wrist: -1.5, elbow: 0.4 + 0.4 * sin(e) }), { of: ['extensor carpi radialis', 'wrist extensors', 'thumb long'] }),
};
export const MUSCLE_NAMES = Object.keys(MUSCLES);

/**
 * Broad muscles that the anatomy holds in one piece: along which way they are parted (0 aside, 1 up, 2 forwards), and where, as shares of
 * its length that way from the top or front.
 */
export const SPLIT = { deltoid: { axis: 2, at: [0.4, 0.66] }, trapezius: { axis: 1, at: [0.3, 0.58] }, 'pectoralis major': { axis: 1, at: [0.36] } };

/** Number of a muscle's channel in the levels: every muscle left, then right. */
export const channelOf = (name, side) => MUSCLE_NAMES.indexOf(name) * 2 + (side === 'R' ? 1 : 0);
export const CHANNELS = MUSCLE_NAMES.length * 2;

/** What each muscle can pull at most, in newtons, by channel. */
export function muscleStrength(inside) {
  const { person } = inside, litres = Object.fromEntries(inside.tissues.map((t) => [t.name, t.litres])), size = person.height / TALL, age = 1 - 0.008 * Math.max(0, person.age - 40), out = new Float64Array(CHANNELS);
  MUSCLE_NAMES.forEach((name, i) => { const m = MUSCLES[name], volume = (m.size ?? m.of ?? [name]).reduce((t, x) => t + (litres[x] ?? 0), 0) * 500 * (m.share ?? 1); out[i * 2] = out[i * 2 + 1] = Math.max(1, (volume / (m.fibre * size)) * PULL * age); });
  return out;
}

const X = new THREE.Vector3(1, 0, 0), Y = new THREE.Vector3(0, 1, 0), Z = new THREE.Vector3(0, 0, 1);

/**
 * How much of a load is left to the muscles where ligaments and the shape of the bones carry a good part of it: the turn of the thigh about
 * itself, the sideways tilt of the foot, and shoulders that hang or lie against the chest. A knee that is nearly straight is kept from bending backwards the same way.
 */
const LEFT_OVER = { hipOut: 0.6, sole: 0.35, girdle: 0.3, protract: 0.6 };

/** What the joints need at one frame, by way, and how they are bent; for one side (m: 1 left, -1 right). Newton metres. */
function needs(loads, i, s, m, rest) {
  const { at, turn, moments } = loads, V = (n) => new THREE.Vector3(...at[n][i]), T = (n) => new THREE.Vector3(...moments[n][i]), Q = (n) => turn[n][i], dir = (a, b) => V(b).sub(V(a)).normalize(), out = {};
  const thigh = dir(`${s}_Thigh`, `${s}_Calf`), shin = dir(`${s}_Calf`, `${s}_Foot`), pelvis = Q('Pelvis'), across = X.clone().applyQuaternion(pelvis), seen = thigh.clone().applyQuaternion(pelvis.clone().invert());
  const up = thigh.clone().negate(), front = across.clone().cross(up).normalize(), hip = T(`${s}_Thigh`);
  out.hipBend = -hip.dot(across); out.hipIn = -m * hip.dot(front); out.hipOut = m * hip.dot(up);
  out.knee = -T(`${s}_Calf`).dot(X.clone().applyQuaternion(Q(`${s}_Thigh`)));
  const ankle = T(`${s}_Foot`); out.ankle = ankle.dot(X.clone().applyQuaternion(Q(`${s}_Calf`))); out.sole = -m * ankle.dot(Z.clone().applyQuaternion(Q(`${s}_Foot`)));
  const chest = Q('Spine2'), arm = dir(`${s}_UpperArm`, `${s}_Forearm`), fore = dir(`${s}_Forearm`, `${s}_Hand`), shoulder = T(`${s}_UpperArm`); [out.armX, out.armY, out.armZ] = shoulder.toArray();
  out.girdle = m * T(`${s}_Clavicle`).dot(Z.clone().applyQuaternion(chest));
  out.protract = -m * T(`${s}_Clavicle`).dot(Y.clone().applyQuaternion(chest));
  const lift = arm.clone().cross(Y.clone().applyQuaternion(chest)); out.blade = lift.length() > 1e-3 ? 0.7 * Math.max(0, shoulder.dot(lift.normalize())) : 0;
  const hinge = rest.hinge.clone().applyQuaternion(Q(`${s}_UpperArm`)), elbow = T(`${s}_Forearm`); out.elbow = elbow.dot(hinge.multiplyScalar(0.15).add(arm.clone().cross(fore)).normalize()); out.palm = -m * elbow.dot(fore);
  // a wrist that is bent far back, as in a push-up, rests on its ligaments and bones for a good part
  const hand = Q(`${s}_Hand`), palm = rest.palm.clone().applyQuaternion(hand), ahead = rest.ahead.clone().applyQuaternion(hand), held = 1 - 0.6 * smoothstep(0.8, 1.5, Math.abs(Math.atan2(-fore.dot(palm), fore.dot(ahead))));
  out.wrist = T(`${s}_Hand`).dot(ahead.cross(palm).normalize()) * held; out.palm *= held;
  for (const w in LEFT_OVER) out[w] *= LEFT_OVER[w];
  const k = Math.acos(clamp(thigh.dot(shin), -1, 1)); if (out.knee < 0) out.knee *= 0.35 + 0.65 * smoothstep(0.15, 0.6, k);
  return { need: out, bend: { h: clamp(Math.atan2(seen.z, -seen.y), -0.5, 2.3), k, e: Math.acos(clamp(arm.dot(fore), -1, 1)) }, arm, chest };
}

/**
 * Least sum of squared efforts, each between 0 and 1, that turns every joint as needed; what is out of reach is left undone. Every way to
 * turn has a price, and a muscle works as hard as the turning it gives is worth: effort = clamp(turning . prices). The prices are found with
 * Newton's method, starting from those of the frame before. `soft`: how readily a way to turn may be missed. -> what is left undone
 */
function shareWork(rows, want, effort, size, price, soft) {
  const n = want.length, R = rows.map((r) => r.map(([w, v]) => [w, v / size[w]])), goal = want.map((w, i) => w / size[i]), worth = (p, j) => { let t = 0; for (const [w, v] of R[j]) t += v * p[w]; return t; };
  const gain = (p) => { let g = 0; for (let w = 0; w < n; w++) g += p[w] * goal[w] - 0.5 * soft[w] * p[w] * p[w]; for (let j = 0; j < R.length; j++) { const x = worth(p, j); g -= x <= 0 ? 0 : x < 1 ? 0.5 * x * x : x - 0.5; } return g; };
  const short = new Float64Array(n), H = Array.from({ length: n }, () => new Float64Array(n + 1)); let now = gain(price);
  for (let round = 0; round < 40; round++) {
    for (let w = 0; w < n; w++) { short[w] = goal[w] - soft[w] * price[w]; H[w].fill(0); H[w][w] = soft[w]; }
    for (let j = 0; j < R.length; j++) { const x = worth(price, j), a = clamp(x, 0, 1); effort[j] = a; if (!a) continue; for (const [w, v] of R[j]) short[w] -= v * a; if (x < 1) for (const [w, v] of R[j]) for (const [c, u] of R[j]) H[w][c] += v * u; }
    let off = 0; for (let w = 0; w < n; w++) { off = Math.max(off, Math.abs(short[w])); H[w][n] = short[w]; } if (off < 1e-5) break;
    for (let i = 0; i < n; i++) { const d = H[i][i]; for (let r = i + 1; r < n; r++) { const g = H[r][i] / d; if (g) for (let c = i; c <= n; c++) H[r][c] -= g * H[i][c]; } }
    const step = new Float64Array(n); for (let i = n - 1; i >= 0; i--) { let t = H[i][n]; for (let c = i + 1; c < n; c++) t -= H[i][c] * step[c]; step[i] = t / H[i][i]; }
    const slope = step.reduce((t, x, w) => t + x * short[w], 0); let k = 1;
    for (; k > 1e-6; k /= 2) { const next = price.map((x, w) => x + k * step[w]), g = gain(next); if (g >= now + 1e-4 * k * slope) { price.set(next); now = g; break; } }
    if (k <= 1e-6) break;
  }
  const left = [...want]; rows.forEach((r, j) => { for (const [w, v] of r) left[w] -= v * effort[j]; }); return left;
}

/**
 * The pull of every muscle over one round of `motion` (see jointLoads.js). `inside`: the fitted anatomy of the same person. Everything is
 * worked out at once, so `at` only looks it up.
 */
export function muscleForces(actor, inside, motion, options = {}) {
  const loads = options.loads ?? jointLoads(actor, motion, options), { frames: N, period, kg } = loads, most = muscleStrength(inside), size = inside.person.height / TALL, J = actor.character.host.joints, by = actor.character.human.byName;
  const ways = [...WAYS.map((w) => `L ${w}`), ...WAYS.map((w) => `R ${w}`), ...SHARED], row = Object.fromEntries(ways.map((w, i) => [w, i])), levels = new Float32Array(N * CHANNELS), undone = new Float64Array(ways.length), needed = [];
  const rest = Object.fromEntries([['L', 1, 'left'], ['R', -1, 'right']].map(([s, m, side]) => {
    const j = (n) => new THREE.Vector3(...J[actor.character.bones.indexOf(by[`Bip01_${s}_${n}`])]), arm = j('Forearm').sub(j('UpperArm')).normalize(), knuckle = (f) => by[`${side}_hand_${f}_1`].position;
    return [s, { hinge: X.clone().negate().addScaledVector(arm, arm.x).normalize(), palm: new THREE.Vector3().crossVectors(knuckle('index'), knuckle('pinky')).multiplyScalar(-m).normalize(), ahead: knuckle('middle').clone().normalize() }];
  }));
  // a miss counts by what is usual at the joint: a tenth of a newton metre is nothing at the hip and much at the wrist
  const usual = { hipBend: 1, hipIn: 1, hipOut: 0.6, knee: 1, ankle: 1, sole: 0.6, armX: 0.25, armY: 0.25, armZ: 0.25, girdle: 0.4, protract: 0.4, blade: 0.25, elbow: 0.15, palm: 0.15, wrist: 0.05, back: 1.4, backSide: 1.4, backTurn: 1, neck: 0.3, neckSide: 0.3, neckTurn: 0.3 };
  const scale = ways.map((w) => usual[w.replace(/^[LR] /, '')] * kg), effort = new Float64Array(CHANNELS), price = new Float64Array(ways.length), soft = new Float64Array(ways.length).fill(1e-4), v = new THREE.Vector3(), d = new THREE.Vector3();
  for (let i = 0; i < N; i++) {
    const want = new Array(ways.length).fill(0), rows = [];
    const sides = Object.fromEntries([['L', 1], ['R', -1]].map(([s, m]) => { const n = needs(loads, i, s, m, rest[s]); for (const w of WAYS) want[row[`${s} ${w}`]] = n.need[w]; return [s, n]; }));
    for (const [bone, below, a, b, c] of [['Spine', 'Pelvis', 'back', 'backSide', 'backTurn'], ['Neck', 'Spine2', 'neck', 'neckSide', 'neckTurn']]) { const q = loads.turn[below][i], T = v.fromArray(loads.moments[bone][i]); want[row[a]] = -T.dot(d.copy(X).applyQuaternion(q)); want[row[b]] = -T.dot(d.copy(Z).applyQuaternion(q)); want[row[c]] = T.dot(d.copy(Y).applyQuaternion(q)); }
    MUSCLE_NAMES.forEach((name, k) => { for (const [s, m] of [['L', 1], ['R', -1]]) {
      const { bend, arm, chest } = sides[s], F = most[k * 2 + (m < 0 ? 1 : 0)] * 0.01 * size, r = [], L = MUSCLES[name].levers(bend);
      for (const [w, c] of Object.entries(L)) {
        if (w === 'arm') { d.set(c[0] * m, c[1], c[2]).normalize().applyQuaternion(chest); v.copy(arm).cross(d); const l = v.length(); v.multiplyScalar((c[3] * F * min(1, l / 0.5)) / Math.max(l, 1e-6)); r.push([row[`${s} armX`], v.x], [row[`${s} armY`], v.y], [row[`${s} armZ`], v.z]); }
        else if (w === 'armOut') for (const [a, c1] of [['armX', arm.x], ['armY', arm.y], ['armZ', arm.z]]) r.push([row[`${s} ${a}`], -m * c1 * c * F]);
        else if (SHARED.includes(w)) r.push([row[w], (w.endsWith('Side') || w.endsWith('Turn') ? m : 1) * c * F]);
        else r.push([row[`${s} ${w}`], c * F]);
      }
      rows.push(r);
    } });
    // a shoulder blade that a load on the hands presses against the ribs does not turn freely, and needs less holding
    for (const s of ['L', 'R']) { const press = clamp(want[row[`${s} protract`]] / (0.2 * kg), 0, 1); soft[row[`${s} blade`]] = 1e-4 + 4 * press; soft[row[`${s} girdle`]] = 1e-4 + 0.5 * press; }
    shareWork(rows, want, effort, scale, price, soft).forEach((x, w) => { if (soft[w] < 0.05) undone[w] += (x * x) / N; }); needed.push(want); levels.set(effort, i * CHANNELS);
  }
  // a muscle does not switch on and off at once: it takes about 0.03 s
  const eased = new Float32Array(levels.length), reach = Math.ceil((0.06 / period) * N), g = Array.from({ length: reach * 2 + 1 }, (_, i) => Math.exp(-0.5 * (((i - reach) * period) / N / 0.022) ** 2)), all = g.reduce((a, b) => a + b, 0);
  for (let i = 0; i < N; i++) for (let j = 0; j < g.length; j++) { const from = ((i + j - reach + N) % N) * CHANNELS, w = g[j] / all; for (let c = 0; c < CHANNELS; c++) eased[i * CHANNELS + c] += w * levels[from + c]; }

  const at = (t, out = new Float32Array(CHANNELS)) => { const f = ((((t / period) % 1) + 1) % 1) * N, i = Math.floor(f) % N, u = f - Math.floor(f), a = i * CHANNELS, b = ((i + 1) % N) * CHANNELS; for (let c = 0; c < CHANNELS; c++) out[c] = eased[a + c] * (1 - u) + eased[b + c] * u; return out; };
  return { period, frames: N, loads, most, levels: eased, at, newtons(t, name, side) { const c = channelOf(name, side); return at(t)[c] * most[c]; }, needs: needed, ways, undone: Object.fromEntries(ways.map((w, i) => [w, Math.sqrt(undone[i])])) };
}

/** Which muscle, and which part of a broad one, a point of a tissue belongs to: [name, name, share of the second], or null. */
export function strandAt(tissue, along) {
  const split = SPLIT[tissue];
  if (!split) { const name = MUSCLE_NAMES.find((n) => (MUSCLES[n].of ?? [n]).includes(tissue)); return name ? [name, name, 0] : null; }
  const parts = MUSCLE_NAMES.filter((n) => MUSCLES[n].part?.[0] === tissue).sort((a, b) => MUSCLES[a].part[1] - MUSCLES[b].part[1]);
  for (let i = split.at.length - 1; i >= 0; i--) { const u = smoothstep(split.at[i] - 0.05, split.at[i] + 0.05, along); if (u > 0) return [parts[i], parts[i + 1], u]; }
  return [parts[0], parts[0], 0];
}
