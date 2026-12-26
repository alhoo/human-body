// The muscles on top of the shoulder, as far as they shape the skin of a raised arm.
//
// The deltoid comes from the collarbone, the tip of the shoulder (acromion) and the ridge of the shoulder blade, goes over the head of the arm bone and
// ends halfway down it. The upper trapezius goes from the neck to the tip of the shoulder. When the arm goes up their ends come together and they get
// as much thicker as they get shorter: the deltoid stands as a cap over the joint, the trapezius rises beside the neck, and between them the
// tip of the shoulder, where there is only skin on bone, stays behind as a dip. Smoothing the skin (raisedArm.js) knows nothing of that and leaves half
// of this flesh on the trunk. So each muscle is a row of balls here, from where it begins to where it ends on the bones as they are now, and the skin
// over it keeps the distance to it that it has at rest ("implicit skinning", Vaillant et al. 2013).
//
// Where the muscles begin and end was read off the fitted anatomy (anatomy.js) of six people, 1.70 m tall in these numbers; how thick they are
// follows from the skin of this body and the fat that people of its weight have there.
import { clamp, smoothstep } from './vendor/geometry.js';

const DEG = Math.PI / 180, BALLS = 7;
const TIP_LEFT = 3039, TIP_RIGHT = 12720; // the skin over the tip of the shoulder
const PLACE = { // metres from the shoulder joint, left side: outwards, up from the tip of the shoulder, forwards
  front: [-0.042, -0.004, 0.02], middle: [0, -0.005, 0], back: [-0.038, -0.022, -0.028],
  neck: [0.026, 0.045, -0.022], // of the trapezius, from the joint of the neck
};
const BALL = [-0.002, 0.013, 0.008]; // middle of the head of the arm bone, from the shoulder joint of the skeleton: it lies a little higher, and stays in its socket when the arm turns
const BONE = { head: 0.024, shaft: 0.013, tip: 0.009, end: 0.44 }; // radii, and how far down the arm bone the deltoid ends
const FORM = {
  blend: [0.009, 0.02],      // how softly one muscle runs into the next, on lean people and under much fat
  lean: [0.017, 0.0095],     // fat over the deltoid from which on its form is lost, and under which all of it shows
  swell: 0.85, most: 1.45,   // thickness goes with this power of the shortening, up to that much
  past: [0.014, 0.004],      // the front of the deltoid goes past the arm bone in front and the back behind it, the middle outside: how much of that is added half-way
  bow: 0.02,                 // how far the middle of the deltoid rises off the bone, for each time it is shorter than at rest
  from: 48, to: 88,          // degrees between arm and hanging down: the skin does not follow up to the first, and does in full from the second on
  over: [0.014, 0.055],      // skin this much further from a muscle than its fat is thick follows it in full, and not at all from the second on
  rise: 0.04, rounds: 9,     // how far the skin may go out, and the steps it takes to find out
  sink: [0.002, 0.007, 0.012], dip: [0.075, 0.035], // and in: in front, behind, where the deltoid stands out from the shoulder blade, and round the tip of the shoulder (to the first distance, in full from the second on), where there is only bone below
  top: [0.2, 0.14], fore: [-0.045, -0.015], // skin that is squeezed between shoulder and arm: so far from the tip of the shoulder it ends, and to there it is all of it; and so far behind the joint, for the fold at the back is a real one
  pit: [0.045, 0.085],       // so near to the armpit it is not on these muscles, and from there on it is
  nape: [0.5, 0.95],          // share of the way from the neck to the tip of the shoulder: skin beside the first part of the trapezius is left alone, for it hangs on the neck
};
/** Share of its greatest thickness that a muscle has along its way. */
const BELLY = { deltoid: (s) => 0.28 + 0.72 * Math.sin(Math.PI * (0.1 + 0.85 * s)), trapezius: (s) => 0.5 + 0.5 * Math.sin(Math.PI * s) };

const add = (p, q, k = 1) => [p[0] + k * q[0], p[1] + k * q[1], p[2] + k * q[2]], dot = (p, q) => p[0] * q[0] + p[1] * q[1] + p[2] * q[2], gap = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]), mix = (p, q, t) => add(add([0, 0, 0], p, 1 - t), q, t);
/** Where the movement of bone `b` in M takes a point, or (`w` 0) a direction. */
const carry = (M, b, p, w = 1) => [0, 4, 8].map((r) => M[b * 12 + r] * p[0] + M[b * 12 + r + 1] * p[1] + M[b * 12 + r + 2] * p[2] + w * M[b * 12 + r + 3]);
const turn = (p, axis, angle) => { const c = Math.cos(angle), s = Math.sin(angle), k = (1 - c) * dot(p, axis); return [c * p[0] + s * (axis[1] * p[2] - axis[2] * p[1]) + k * axis[0], c * p[1] + s * (axis[2] * p[0] - axis[0] * p[2]) + k * axis[1], c * p[2] + s * (axis[0] * p[1] - axis[1] * p[0]) + k * axis[2]]; };

/** Fat and skin over the deltoid, metres on a body of 1.70 m. */
const fatOver = ({ bmi = 24, sex }) => (sex === 'male' ? 0.008 + 0.00035 * Math.max(-3, bmi - 20) : 0.010 + 0.0009 * Math.max(-3, bmi - 20));

/**
 * `rest`: skin at rest, `normals` of it; `points`: those round this shoulder; `at(joint)`; `side`: 0 left, 1 right; `size`: of the body, 1 at 1.70 m;
 * `person`: its `bmi` and `sex`. `pose(M, bones)` takes the muscles along, `lack(X, w, to)` says how far the skin X then is from where it belongs. `hold`: how much each point follows, `top`: and lies on the top, front and outer side of the shoulder, 0 to 1.
 * `armpit(v)`: how far a point is from it, on a body of 1.70 m; `share`: how freely each of the points moves, 0 to 1.
 */
export function createShoulderMuscles(rest, normals, points, at, side, size, person, armpit, share) {
  const out = side ? -1 : 1, name = side ? 'right' : 'left', joint = at(`${name}_arm`), elbow = at(`${name}_elbow`), neck = at('neck'), long = gap(elbow, joint), arm = add(elbow, joint, -1).map((x) => x / long); // `arm`: the way it points at rest
  const place = (p, from) => add(from, [out * p[0] * size, p[1] * size, p[2] * size]), fat = fatOver(person) * size, lean = smoothstep(...FORM.lean, fat / size), over = 0.016 + 0.00055 * Math.max(-3, (person.bmi ?? 24) - 20), skinTip = (side ? TIP_RIGHT : TIP_LEFT) * 3;
  const socket = place(BALL, joint), tip = [joint[0], rest[skinTip + 1] - normals[skinTip + 1] * over * size, joint[2]], blade = [-Math.sin(35 * DEG), 0, out * Math.cos(35 * DEG)];
  const lateral = (() => { const v = add([0, 1, 0], arm, -arm[1]), l = Math.hypot(...v); return v.map((x) => x / l); })(), end = add(add(joint, arm, BONE.end * long), lateral, BONE.shaft * size);
  const begin = { front: place(PLACE.front, tip), middle: place(PLACE.middle, tip), back: place(PLACE.back, tip) }, nape = place(PLACE.neck, neck);
  const lift = (d) => Math.max(0, Math.acos(clamp(-d[1], -1, 1)) - 30 * DEG) / 3; // the shoulder blade turns up by a third of what the arm does (scapulohumeral rhythm)

  /** The bones as they are: ends of the muscles and the line of the arm bone. */
  function bones(M, { chest, clavicle, upperArm, neck: n }) {
    const J = M ? carry(M, upperArm, joint) : joint, a = M ? carry(M, upperArm, arm, 0) : arm, H = M ? carry(M, clavicle, socket) : socket, E = M ? carry(M, upperArm, elbow) : elbow, reach = gap(E, H), seen = M ? [0, 1, 2].map((k) => M[chest * 12 + k] * a[0] + M[chest * 12 + 4 + k] * a[1] + M[chest * 12 + 8 + k] * a[2]) : arm, up = lift(seen) - lift(arm);
    const onBlade = (p) => (M ? add(J, carry(M, chest, turn(add(p, joint, -1), blade, up), 0)) : p), onClavicle = (p) => (M ? carry(M, clavicle, p) : p);
    return { H, line: add(E, H, -1).map((x) => x / reach), reach, tip: onBlade(tip), end: M ? carry(M, upperArm, end) : end, front: mix(onClavicle(begin.front), onBlade(begin.front), 0.5), middle: onBlade(begin.middle), back: onBlade(begin.back), nape: M ? mix(carry(M, n, nape), carry(M, chest, nape), 0.5) : nape, ahead: M ? carry(M, chest, [0, 0, 1], 0) : [0, 0, 1], aside: M ? carry(M, upperArm, lateral, 0) : lateral };
  }
  /** Middle of a ball of the deltoid: on the straight way between its ends, but not in the arm bone. That way may lead right through the bone: `past` says on which side of it the muscle lies. */
  function rideOn({ H, line, reach }, p, r, bow, past) {
    const d = add(p, H, -1), t = clamp(dot(d, line), 0, reach), foot = add(H, line, t), away = add(add(p, foot, -1), add(past, line, -dot(past, line))), l = Math.hypot(...away) || 1e-6, bone = (BONE.shaft + (BONE.head - BONE.shaft) * smoothstep(0.24 * reach, 0.08 * reach, t)) * size, least = bone + 0.9 * r, k = 0.006 * size;
    const to = least + k * Math.log(1 + Math.exp((l - least) / k)); return add(foot, away, (to + bow) / l);
  }
  const chains = [['front', 'deltoid'], ['middle', 'deltoid'], ['back', 'deltoid'], ['nape', 'trapezius']], ends = (b, from) => [b[from], from === 'nape' ? b.tip : b.end];
  const ball = (b, [from, kind], s, thick, short = 0) => { const p = mix(...ends(b, from), s), r = thick * BELLY[kind](s); if (kind !== 'deltoid') return [p, r];
    const past = (from === 'back' ? -1 : 1) * FORM.past[from === 'middle' ? 1 : 0] * size * Math.sin(Math.PI * s); return [rideOn(b, p, r, FORM.bow * size * short * Math.sin(Math.PI * s), (from === 'middle' ? b.aside : b.ahead).map((x) => x * past)), r]; };

  // how thick: until fat and skin are all that is left over it where it comes nearest to them
  const still = bones(null, {}), room = (p) => { let d = 1, o = 0; for (const v of points) { const e = (rest[v * 3] - p[0]) ** 2 + (rest[v * 3 + 1] - p[1]) ** 2 + (rest[v * 3 + 2] - p[2]) ** 2; if (e < d) { d = e; o = v * 3; } } return Math.sqrt(d) * ((rest[o] - p[0]) * normals[o] + (rest[o + 1] - p[1]) * normals[o + 1] + (rest[o + 2] - p[2]) * normals[o + 2] < 0 ? -1 : 1); }; // below zero outside
  const thick = chains.map((c) => { let lo = 0.004 * size, hi = 0.03 * size; for (let i = 0; i < 9; i++) { const r = (lo + hi) / 2; if (Math.min(...[0.35, 0.5, 0.65].map((s) => { const [p, q] = ball(still, c, s, r); return room(p) - q; })) > fat) lo = r; else hi = r; } return lo; }), length = chains.map(([from]) => gap(...ends(still, from)));

  const B = new Float32Array((chains.length * BALLS + 1) * 4), best = new Float32Array(chains.length + 1), way = new Float32Array(chains.length + 1), soft = (FORM.blend[1] + lean * (FORM.blend[0] - FORM.blend[1])) * size;
  function put(b) {
    chains.forEach((c, i) => { const short = length[i] / gap(...ends(b, c[0])), by = clamp(short ** FORM.swell, 0.85, FORM.most); for (let k = 0; k < BALLS; k++) { const [p, r] = ball(b, c, k / (BALLS - 1), thick[i] * by, clamp(short - 1, 0, 1)); B.set([...p, r], (i * BALLS + k) * 4); } });
    B.set([...b.tip, BONE.tip * size], chains.length * BALLS * 4);
  }
  /** Distance to the muscles; below zero inside. */
  function field(x, y, z) {
    let least = 9;
    for (let i = 0; i <= chains.length; i++) {
      let d = 9; const o = i * BALLS * 4, n = i < chains.length ? BALLS - 1 : 1;
      for (let k = 0; k < n; k++) {
        const p = o + k * 4, q = i < chains.length ? p + 4 : p, ux = B[q] - B[p], uy = B[q + 1] - B[p + 1], uz = B[q + 2] - B[p + 2], px = x - B[p], py = y - B[p + 1], pz = z - B[p + 2], t = clamp((px * ux + py * uy + pz * uz) / (ux * ux + uy * uy + uz * uz + 1e-12), 0, 1);
        const ax = px - t * ux, ay = py - t * uy, az = pz - t * uz, e = Math.sqrt(ax * ax + ay * ay + az * az) - B[p + 3] - t * (B[q + 3] - B[p + 3]); if (e < d) { d = e; way[i] = (k + t) / n; }
      }
      best[i] = d; if (d < least) least = d;
    }
    let sum = 0; for (let i = 0; i <= chains.length; i++) sum += Math.exp((least - best[i]) / soft); return least - soft * Math.log(sum);
  }
  put(still); const hold = new Float32Array(points.length), low = Float32Array.from(points, (v) => { const k = smoothstep(...FORM.dip, gap([rest[v * 3], rest[v * 3 + 1], rest[v * 3 + 2]], tip) / size), b = smoothstep(0, -0.03 * size, rest[v * 3 + 2] - joint[2]), f = FORM.sink[0] + b * (FORM.sink[1] - FORM.sink[0]); return -size * (0.4 + 0.6 * lean) * (f + k * (FORM.sink[2] - f)); }), away = Float32Array.from(points, (v, i) => {
    const d = field(rest[v * 3], rest[v * 3 + 1], rest[v * 3 + 2]), t = chains.length - 1, nape = best[t] <= d + 2 * soft ? smoothstep(...FORM.nape, way[t]) : 1; hold[i] = Math.min(1, 1.6 * share[i]) * nape * smoothstep(...FORM.pit, armpit(v)) * smoothstep(fat + FORM.over[1] * size, fat + FORM.over[0] * size, d); return d;
  });
  const top = Float32Array.from(points, (v, i) => share[i] * smoothstep(...FORM.top, gap([rest[v * 3], rest[v * 3 + 1], rest[v * 3 + 2]], tip) / size) * smoothstep(...FORM.fore, (rest[v * 3 + 2] - joint[2]) / size) * smoothstep(...FORM.pit, armpit(v)));
  return {
    hold, top, lean,
    /** How much the skin follows an arm this many degrees from hanging down. */
    strength: (degrees) => smoothstep(FORM.from, FORM.to, degrees),
    pose(M, which) { put(bones(M, which)); },
    /** How far each point of the skin has to go along its normal, `w` of it: `to` holds the normals, and then the ways. Out of a muscle the way is always outwards, however deep the skin has got into it. `aside`: how
     *  much the arm goes up at the side, 0 to 1; in front the shoulder blade comes along, and nothing sinks in behind it. */
    lack(X, w, to, aside = 1) {
      for (let i = 0; i < points.length; i++) {
        const g = w * hold[i], o = points[i] * 3, a = to[i * 3], b = to[i * 3 + 1], c = to[i * 3 + 2]; let h = 0;
        if (g > 1e-3) for (let t = 0; t < FORM.rounds; t++) { const d = away[i] - field(X[o] + h * a, X[o + 1] + h * b, X[o + 2] + h * c); h = clamp(h + d, aside * low[i], FORM.rise * size); if (Math.abs(d) < 2e-4) break; }
        to[i * 3] = g * h * a; to[i * 3 + 1] = g * h * b; to[i * 3 + 2] = g * h * c;
      }
    },
  };
}
