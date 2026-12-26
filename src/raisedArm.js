// The shoulder under a raised arm.
//
// Raised arms are where skinning and the learned flesh (correctives.js) are weakest: the arm meets the ribs in a sharp ledge, and the end of the
// collarbone stands up like a pad with a groove beside it. Real skin does neither. It is one sheet, drawn from the ribs and the chest up into the arm,
// and it lies smooth over what is below. So with the arm up the skin around the shoulder is relaxed until it runs smoothly from its surroundings, and
// then gets back what the relaxing takes from the body at rest: its own forms, turned along with the skin ("delta mush", Mancewicz et al. 2014).
// Last the armpit sinks in between the edge of the chest muscle and that of the back. An arm that hangs is left alone.
//
// Smooth skin alone would leave half of the deltoid behind on the trunk. So the skin on top also follows the muscles below it (shoulderMuscles.js), which
// get thicker as they get shorter: it is laid on them before contact and volume are solved, and once more after. Where it is squeezed between shoulder
// and arm it is relaxed again, for skin goes across a narrow valley, not into it.
import { AXILLA_APEX_LEFT, AXILLA_APEX_RIGHT } from './axillaHair.js';
import { createShoulderMuscles } from './shoulderMuscles.js';
import { computeNormals, smoothstep } from './vendor/geometry.js';

const DEG = Math.PI / 180;
const FORM = {
  from: 65, to: 120,         // degrees between arm and hanging down: nothing is done up to the first, all of it from the second on
  reach: 0.21, core: 0.45,   // metres from the shoulder joint on a body of 1.70 m, and the share of it that is relaxed in full
  spare: 0.75, below: [0.05, -0.02], // what the muscles take or leave comes from and goes to the trunk beside and below the shoulder: an arm gives this much less, and skin higher than this over the joint (the neck) nothing
  iron: 16, crease: [0.95, 0.65], // rounds of relaxing skin that has folded, and the cosine between the normals of neighbours from which it counts as folded, and fully
  bridge: 5,                 // rounds of relaxing the skin that is squeezed between shoulder and arm: it does not follow a narrow valley, it goes across
  even: [11, 8],              // rounds of evening out how far the skin goes with the muscles: first roughly, then closely
  soft: 10,                  // and so many more where fat hides the form of the muscles
  rounds: 30, polish: 6, last: 5, // of relaxing: before the body's own forms come back, after that, and after contact and volume
  vault: 0.08, open: 0.85,   // the pit of a hanging arm: how far it goes from its highest point, and how much of it opens
  pit: 0.018, wide: 0.065,   // the hollow of a raised arm: depth, and how far it goes
  fold: 0.13,                // how far from the armpit skin may meet skin when the arm comes forward: no flesh is added there
  ahead: [0.6, 0.35],        // how much the arm goes up in front and not at the side: its fold then stays as contact left it, and there is no hollow to see
  front: 0.45,               // and how much of the muscles' work shows then: held in front, the arm hides less of it from the learned flesh
  across: [0.45, 0.05],      // how far the arm points to the other side: such an arm lies on the chest, which the learned flesh knows better
};

/**
 * `faces`: of the whole skin; `rest`: the skin at rest; `free`: how far each point may move, 0 to 1; `at(joint)`: joints at rest; `size`: of the body,
 * 1 at 1.70 m; `onArm(v)`, `onNeck(v)`: how much a point belongs to an arm, and to neck and head, 0 to 1. In all that follows `side` is 0 left or 1 right, `X` the bent skin, changed in
 * place, and `how` what `raised` says of the arm. `person`: `bmi` and `sex`, for the muscles under the skin.
 */
export function createRaisedArm(faces, rest, free, at, size = 1, onArm = () => 0, onNeck = () => 0, person = {}) {
  const F = new Float32Array(9), R = new Float32Array(rest.length), N0 = computeNormals(rest, faces);

  /** Every point goes towards the middle of its neighbours, `w` of the way, and `open` of that near the armpit. The near ones count for more: else the
   *  fine skin of the neck would be dragged to the coarse skin beside it, and bunch up. */
  function relax({ points, share, swell, about, ring, pull, next }, P, times, w = 1, open = 1) {
    for (let t = 0; t < times; t++) {
      for (let i = 0; i < points.length; i++) {
        const a = about[i], b = about[i + 1], o = points[i] * 3, g = w * (swell[i] + open * (share[i] - swell[i])), h = 1 - g; let x = 0, y = 0, z = 0; if (!g) { next[i * 3] = P[o]; next[i * 3 + 1] = P[o + 1]; next[i * 3 + 2] = P[o + 2]; continue; }
        for (let j = a; j < b; j++) { const q = ring[j], c = pull[j]; x += c * P[q]; y += c * P[q + 1]; z += c * P[q + 2]; }
        next[i * 3] = h * P[o] + g * x; next[i * 3 + 1] = h * P[o + 1] + g * y; next[i * 3 + 2] = h * P[o + 2] + g * z;
      }
      for (let i = 0; i < points.length; i++) { const o = points[i] * 3; P[o] = next[i * 3]; P[o + 1] = next[i * 3 + 1]; P[o + 2] = next[i * 3 + 2]; }
    }
  }
  /** Two directions along the skin at a point and the one out of it, as rows of F. Returns the area that belongs to the point. */
  function frame({ points, from, fan }, P, i) {
    const o = points[i] * 3, x = P[o], y = P[o + 1], z = P[o + 2]; let a = 0, b = 0, c = 0;
    for (let j = from[i]; j < from[i + 1]; j += 2) {
      const p = fan[j] * 3, q = fan[j + 1] * 3, px = P[p] - x, py = P[p + 1] - y, pz = P[p + 2] - z, qx = P[q] - x, qy = P[q + 1] - y, qz = P[q + 2] - z;
      a += py * qz - pz * qy; b += pz * qx - px * qz; c += px * qy - py * qx;
    }
    const whole = Math.hypot(a, b, c), n = 1 / (whole || 1), q = fan[from[i]] * 3; a *= n; b *= n; c *= n;
    let u = P[q] - x, v = P[q + 1] - y, w = P[q + 2] - z; const d = u * a + v * b + w * c; u -= d * a; v -= d * b; w -= d * c;
    const l = 1 / (Math.hypot(u, v, w) || 1); u *= l; v *= l; w *= l;
    F[0] = u; F[1] = v; F[2] = w; F[3] = b * w - c * v; F[4] = c * u - a * w; F[5] = a * v - b * u; F[6] = a; F[7] = b; F[8] = c; return whole / 6;
  }
  /** Volume below the skin round a shoulder, seen from `eye`: only its changes mean something. */
  function volume({ near }, P, [x, y, z]) {
    let sum = 0;
    for (let j = 0; j < near.length; j += 3) {
      const p = near[j] * 3, q = near[j + 1] * 3, r = near[j + 2] * 3, bx = P[q] - x, by = P[q + 1] - y, bz = P[q + 2] - z, cx = P[r] - x, cy = P[r + 1] - y, cz = P[r + 2] - z;
      sum += (P[p] - x) * (by * cz - bz * cy) + (P[p + 1] - y) * (bz * cx - bx * cz) + (P[p + 2] - z) * (bx * cy - by * cx);
    }
    return sum / 6;
  }

  const sides = ['left', 'right'].map((side, k) => {
    const c = at(`${side}_arm`), e = at(`${side}_elbow`), arm = [0, 1, 2].map((k) => e[k] - c[k]), long = Math.hypot(...arm), slot = new Map(), points = [], share = [];
    for (let v = 0; v < rest.length / 3; v++) {
      const d = Math.hypot(rest[v * 3] - c[0], rest[v * 3 + 1] - c[1], rest[v * 3 + 2] - c[2]) / (FORM.reach * size);
      if (d < 1 && free[v]) { slot.set(v, points.length); points.push(v); share.push(free[v] * smoothstep(1, FORM.core, d)); }
    }
    const fans = points.map(() => []), near = []; // the triangles round each point: its two other corners, in turn
    for (let f = 0; f < faces.length; f += 3) {
      let any = false; for (let k = 0; k < 3; k++) { const i = slot.get(faces[f + k]); if (i !== undefined) { any = true; fans[i].push(faces[f + (k + 1) % 3], faces[f + (k + 2) % 3]); } }
      if (any) near.push(faces[f], faces[f + 1], faces[f + 2]);
    }
    const nearness = (l, i) => { const v = points[i] * 3, p = l.map((q) => 1 / Math.max(1e-5, Math.hypot(rest[q * 3] - rest[v], rest[q * 3 + 1] - rest[v + 1], rest[q * 3 + 2] - rest[v + 2]))), all = p.reduce((x, y) => x + y, 0); return p.map((x) => x / all); };
    const starts = (lists) => { const a = new Int32Array(lists.length + 1); lists.forEach((l, i) => { a[i + 1] = a[i] + l.length; }); return a; }, rings = fans.map((l) => [...new Set(l)]);
    const apex = (side === 'left' ? AXILLA_APEX_LEFT : AXILLA_APEX_RIGHT) * 3, far = (v) => Math.hypot(rest[v * 3] - rest[apex], rest[v * 3 + 1] - rest[apex + 1], rest[v * 3 + 2] - rest[apex + 2]) / size;
    const s = {
      arm: arm.map((x) => x / long), points: Int32Array.from(points), share: Float32Array.from(share), from: starts(fans), fan: Int32Array.from(fans.flat()), about: starts(rings), ring: Int32Array.from(rings.flat(), (v) => v * 3), beside: Int32Array.from(rings.flat(), (v) => (slot.has(v) ? slot.get(v) * 3 : -1)), pull: Float32Array.from(rings.flatMap(nearness)), near: Int32Array.from(near),
      trunk: Float32Array.from(points, (v, i) => share[i] * (1 - onArm(v))), sink: Float32Array.from(points, (v, i) => share[i] * smoothstep(FORM.wide, 0, far(v))),
      swell: Float32Array.from(points, (v, i) => share[i] * smoothstep(0.5 * FORM.fold, FORM.fold, far(v))), out: side === 'left' ? 1 : -1,
      next: new Float32Array(points.length * 3), creased: new Float32Array(points.length), normal: new Float32Array(points.length * 3), turned: new Uint8Array(points.length), looked: new Uint8Array(points.length), detail: new Float32Array(points.length * 3), muscles: createShoulderMuscles(rest, N0, points, at, k, size, person, far, points.map((v, i) => share[i] * smoothstep(0.35, 0.02, onNeck(v)))),
    };
    s.bridge = { ...s, share: s.muscles.top, swell: s.muscles.top };
    s.give = s.swell.map((g, i) => g * (1 - s.muscles.hold[i]) * (1 - FORM.spare * onArm(points[i])) * smoothstep(...FORM.below, (rest[points[i] * 3 + 1] - c[1]) / size));
    // What relaxing takes from the body at rest, as seen from the relaxed skin. The pit is there because the arm hangs: most of it is not given back
    R.set(rest); relax(s, R, FORM.rounds);
    points.forEach((v, i) => {
      frame(s, R, i); const o = v * 3, x = rest[o] - R[o], y = rest[o + 1] - R[o + 1], z = rest[o + 2] - R[o + 2], keep = 1 - FORM.open * smoothstep(FORM.vault, 0.4 * FORM.vault, far(v));
      for (let r = 0; r < 3; r++) s.detail[i * 3 + r] = keep * (F[r * 3] * x + F[r * 3 + 1] * y + F[r * 3 + 2] * z);
    });
    return s;
  });

  function smooth(s, X, w) {
    const { points, detail } = s; R.set(X); relax(s, R, FORM.rounds);
    for (let i = 0; i < points.length; i++) {
      frame(s, R, i); const o = points[i] * 3, a = detail[i * 3], b = detail[i * 3 + 1], c = detail[i * 3 + 2];
      for (let k = 0; k < 3; k++) X[o + k] += w * (R[o + k] + F[k] * a + F[3 + k] * b + F[6 + k] * c - X[o + k]);
    }
    relax(s, X, FORM.polish, w);
  }

  /** Skin goes along with the muscles below it. How far it goes is evened out over its neighbours, not where it lies: so its own forms stay. */
  function follow(s, X, w, aside) {
    const { points, about, beside, next, detail: { length }, muscles } = s; let D = next, E = R.subarray(0, length); // R is free here
    for (const least of FORM.even) {
      const rounds = least + Math.round(FORM.soft * (1 - muscles.lean));
      for (let i = 0; i < points.length; i++) if (muscles.hold[i]) { frame(s, X, i); D[i * 3] = F[6]; D[i * 3 + 1] = F[7]; D[i * 3 + 2] = F[8]; } else D[i * 3] = D[i * 3 + 1] = D[i * 3 + 2] = 0; muscles.lack(X, w, D, aside);
      for (let t = 0; t < rounds; t++) {
        for (let i = 0; i < points.length; i++) { const a = about[i], b = about[i + 1], n = 0.5 / (b - a); let x = 0, y = 0, z = 0; for (let j = a; j < b; j++) { const q = beside[j]; if (q >= 0) { x += D[q]; y += D[q + 1]; z += D[q + 2]; } } E[i * 3] = 0.5 * D[i * 3] + n * x; E[i * 3 + 1] = 0.5 * D[i * 3 + 1] + n * y; E[i * 3 + 2] = 0.5 * D[i * 3 + 2] + n * z; }
        [D, E] = [E, D];
      }
      for (let i = 0; i < points.length; i++) { const o = points[i] * 3; X[o] += D[i * 3]; X[o + 1] += D[i * 3 + 1]; X[o + 2] += D[i * 3 + 2]; }
    }
  }

  /** Where muscles come so close together that the skin between them folds up, it is relaxed until it lies in one valley. After the first round only the skin round what has moved is looked at again. */
  function iron(s, X, w) {
    const { points, share, about, ring, beside, pull, next, creased, normal, turned, looked } = s, n = points.length; turned.fill(1); looked.fill(1);
    for (let t = 0; t < FORM.iron; t++) {
      for (let i = 0; i < n; i++) if (turned[i]) { frame(s, X, i); normal[i * 3] = F[6]; normal[i * 3 + 1] = F[7]; normal[i * 3 + 2] = F[8]; } let any = false;
      for (let i = 0; i < n; i++) {
        if (looked[i]) { let least = 1; if (share[i] > 0.02) for (let j = about[i]; j < about[i + 1]; j++) { const q = beside[j]; if (q >= 0) least = Math.min(least, normal[i * 3] * normal[q] + normal[i * 3 + 1] * normal[q + 1] + normal[i * 3 + 2] * normal[q + 2]); } creased[i] = w * share[i] * smoothstep(...FORM.crease, least); }
        any ||= creased[i] > 0.01;
      }
      if (!any) return;
      for (let i = 0; i < n; i++) { // with the skin next to it, but less of that
        let g = creased[i]; for (let j = about[i]; j < about[i + 1]; j++) { const q = beside[j]; if (q >= 0) g = Math.max(g, 0.5 * creased[q / 3]); } const o = points[i] * 3; let x = 0, y = 0, z = 0; if (g > 0.01) for (let j = about[i]; j < about[i + 1]; j++) { const q = ring[j], c = pull[j]; x += c * X[q]; y += c * X[q + 1]; z += c * X[q + 2]; } else g = 0;
        next[i * 3] = g * (x - X[o]); next[i * 3 + 1] = g * (y - X[o + 1]); next[i * 3 + 2] = g * (z - X[o + 2]); turned[i] = g ? 1 : 0;
      }
      for (let i = 0; i < n; i++) if (turned[i]) { const o = points[i] * 3; X[o] += next[i * 3]; X[o + 1] += next[i * 3 + 1]; X[o + 2] += next[i * 3 + 2]; }
      spread(s, turned, looked); turned.set(looked); spread(s, turned, looked);
    }
  }
  /** Marks in `to` what is marked in `from`, and all points next to it. */
  function spread({ about, beside }, from, to) {
    to.set(from); for (let i = 0; i < from.length; i++) if (from[i]) for (let j = about[i]; j < about[i + 1]; j++) if (beside[j] >= 0) to[beside[j] / 3] = 1;
  }
  /** Gives the skin its volume back, by the same way out for all, `much` of it at each point. */
  function refill(s, X, eye, full, much) {
    const { points, next } = s;
    for (let t = 0; t < 2; t++) {
      let area = 0; for (let i = 0; i < points.length; i++) { const g = much[i]; area += g * frame(s, X, i); next[i * 3] = g * F[6]; next[i * 3 + 1] = g * F[7]; next[i * 3 + 2] = g * F[8]; }
      const h = (full - volume(s, X, eye)) / (area || 1); for (let i = 0; i < points.length; i++) { const o = points[i] * 3; X[o] += h * next[i * 3]; X[o + 1] += h * next[i * 3 + 1]; X[o + 2] += h * next[i * 3 + 2]; } 
    }
  }

  return {
    /** `w`: how much an arm counts as raised, `open`: and its armpit as open to the front, `flesh`: and its muscles as drawn together, all 0 to 1. `M`: movement of all bones from rest,
     *  3 x 4 row by row; `bones`: which of them are { chest, clavicle, upperArm, neck }. */
    raised(side, M, bones) {
      const { arm: a, out, muscles } = sides[side], A = bones.upperArm * 12, C = bones.chest * 12, d = [0, 0, 0]; // the way the arm points, as the chest sees it
      for (let r = 0; r < 3; r++) { const x = M[A + r * 4] * a[0] + M[A + r * 4 + 1] * a[1] + M[A + r * 4 + 2] * a[2]; for (let k = 0; k < 3; k++) d[k] += M[C + r * 4 + k] * x; }
      const up = Math.acos(Math.min(1, Math.max(-1, -d[1]))) / DEG, near = smoothstep(...FORM.across, -out * d[0]), open = smoothstep(...FORM.ahead, d[2] / (Math.hypot(d[0], d[2]) + 0.1));
      const flesh = muscles.strength(up) * near * (FORM.front + (1 - FORM.front) * open); if (flesh > 1e-3) muscles.pose(M, bones);
      return { w: smoothstep(FORM.from, FORM.to, up) * near, flesh, open };
    },
    /** The learned shifts of the trunk give way where the shoulder is formed here. `slot`: where in `shift` a point stands. */
    calm(side, shift, slot, { w }) {
      if (w < 1e-3) return; const { points, trunk } = sides[side];
      for (let i = 0; i < points.length; i++) { const o = slot[points[i]] * 3, k = 1 - w * trunk[i]; shift[o] *= k; shift[o + 1] *= k; shift[o + 2] *= k; }
    },
    /** Before contact and volume: skin that runs smoothly, with the forms of the body on it, over muscles that keep their flesh. */
    form(side, X, { w, flesh, open }) {
      if (w >= 1e-3) smooth(sides[side], X, w); if (flesh >= 1e-3) follow(sides[side], X, flesh, open);
    },
    /** After them: evens out what they left uneven, sinks the armpit and lays the skin on the muscles again. Flesh is not lost: what the first two take goes to the whole shoulder, what
     *  the muscles leave or take goes to or comes from the skin beside and below them. */
    finish(side, X, { w, open, flesh }) {
      if (w < 1e-3 && flesh < 1e-3) return; const s = sides[side], { points, sink, swell, give, bridge } = s, eye = X.slice(points[0] * 3, points[0] * 3 + 3), full = volume(s, X, eye);
      if (w >= 1e-3) {
        relax(s, X, FORM.last, w, open); let a = 0, b = 0, c = 0;
        for (let i = 0; i < points.length; i++) if (sink[i]) { frame(s, X, i); a += sink[i] * F[6]; b += sink[i] * F[7]; c += sink[i] * F[8]; }
        const l = (w * open * FORM.pit * size) / (Math.hypot(a, b, c) || 1);
        for (let i = 0; i < points.length; i++) if (sink[i]) { const o = points[i] * 3, k = l * sink[i]; X[o] -= k * a; X[o + 1] -= k * b; X[o + 2] -= k * c; }
        refill(s, X, eye, full, swell);
      }
      if (flesh >= 1e-3) { follow(s, X, flesh, open); iron(s, X, flesh); relax(bridge, X, FORM.bridge, flesh); refill(s, X, eye, full, give); }
    },
  };
}
