// Act 2, 0:16-0:32. She sprints round a corner, warns everybody about the cable, and finds it herself.
import { createGait, loadGait } from '../../../src/gait.js';
import { createHairMotion } from '../../../src/hairMotion.js';
import { woundsFromImpacts } from '../../impactWounds.js';
import { createRagdoll, rampAt } from '../../ragdoll.js';
import { V, bump, clamp, ease, evenly, lerp, rested, spring } from '../cast.js';
import { pulse } from '../lyrics.js';
import { name } from '../titles.js';
import { COMPANY } from './casting.js';

export const look = { paper: '#35618c', keyI: 4.8, skyI: 0.54, rimWarm: 1.05, from: [-0.82, 0.62, 0.52] };
export const grade = { exposure: 1.0 };

const TRIP = 22.3, HIT = 23.78, SPEED = 3.3;
// how fast time runs on the stage, from each moment of the film on
// (how slowly she falls is worked out in `build`, so that her face meets the floor on HIT; the blow itself stays slow for a moment)
const RATES = [[15.55, 1], [18.3, 0.28], [20.15, 1], [TRIP, 0.36], [HIT, 0.4], [HIT + 0.3, 1]];
/** Seconds that have passed on the stage at a moment of the film. */
const clock = (t) => RATES.reduce((s, [a, r], i) => s + r * Math.max(0, Math.min(t, RATES[i + 1]?.[0] ?? 1e9) - a), 0);
/** What the callouts call the kinds of damage, and their beats (the sound ticks on each): a ring on one, its name on the next. */
const CALLED = { light_wound: 'graze', flesh_wound: 'cut', bruise: 'bruise', rash: 'friction rash', scratch: 'scratch' }, CALLS = [28.62, 28.87, 29.12, 29.37, 29.62, 29.87];
export const RUNNER = { ...COMPANY.runner, params: { ...COMPANY.runner.params, hair: { style: 'ponytail', color: '#4d301e' } } };

export async function build({ THREE, people, cast, set, group }) {
  const p = cast(RUNNER), gait = createGait(await loadGait(), p.actor, { seed: 19, variation: 0.25 }), { ramp, cone } = set.props;
  // round the corner; then, in the next shot, straight at the cable
  const bend = gait.run(SPEED + 0.3, { turn: -0.9, origin: { t: 0.75, x: -3.3, z: -1.75, yaw: Math.PI / 2 } }), T = clock(TRIP), straight = gait.run(SPEED, { origin: { t: T, x: -0.25, z: 0.25, yaw: Math.PI / 2 } });
  const running = (run, s) => { const q = run.path(s); p.root.position.set(q.x, 0, q.z); p.root.rotation.set(0, q.yaw, 0); p.c.group.position.set(0, 0, 0); p.c.group.quaternion.identity(); run.pose(s); };

  // the ramp over the cable lies where the toe of her front foot is when she trips over it
  p.begin(0, () => running(straight, T)); const foot = ['L_Foot', 'R_Foot'].sort((a, b) => p.at(b).x - p.at(a).x)[0], ball = p.at(foot), shoe = p.c.garments.find((m) => m.name === 'shoes'), tip = V(-1e9), rest = V(); shoe.skeleton.update();
  for (let i = 0, q = V(); i < shoe.geometry.attributes.position.count; i++) { shoe.getVertexPosition(i, q).applyMatrix4(shoe.matrixWorld); if (q.x > tip.x && Math.abs(q.z - ball.z) < 0.08) { tip.copy(q); rest.fromBufferAttribute(shoe.geometry.attributes.position, i); } }
  const trap = V(tip.x + 0.18, 0, ball.z);
  // it holds her toe for a third of a second; the rest is hers, and gravity's. She pulls her face up, so that nose and lip land with the brow
  const fall = createRagdoll(p.actor, { people, duration: 1.5, lift: 44, ground: rampAt(trap.x), snag: { segment: foot, at: rest.toArray(), dir: [1, 0, 0], force: 1500, until: 0.32 }, sampleBeforeTrip: (d) => { p.begin(0, () => running(straight, T + d)); } });
  RATES[3][1] = fall.touched.Head / (HIT - TRIP);
  const land = (() => { fall.poseAt(1.2); return p.at('Spine2').setY(0); })();
  // the cone stands where her hands come down
  const kick = Math.min(fall.touched.L_Hand, fall.touched.R_Hand) - 0.03, stand = (() => { fall.poseAt(kick); const [l, r] = [p.at('L_Hand'), p.at('R_Hand')]; return V(Math.max(l.x, r.x) + 0.24, 0, (l.x > r.x ? l : r).z); })();

  // running lanes, painted on the paper: they show the speed, and that a planted foot stays where it is
  const paint = new THREE.MeshStandardMaterial({ color: '#f3efe4', roughness: 0.9, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 });
  const lanes = (run, s0, s1) => {
    const g = new THREE.Group(), P = [], I = [], strip = (points) => { const o = P.length / 3; points.forEach((q) => P.push(...q)); for (let i = 0; i < points.length / 2 - 1; i++) { const a = o + i * 2; I.push(a, a + 1, a + 2, a + 1, a + 3, a + 2); } }, spot = (s, side) => { const q = run.path(s); return [q.x + Math.cos(q.yaw) * side, 0.0015, q.z - Math.sin(q.yaw) * side]; };
    for (const side of [-1.65, -0.55, 0.55, 1.65]) { const pts = []; for (let i = 0; i <= 160; i++) { const s = lerp(s0, s1, i / 160); pts.push(spot(s, side + 0.025), spot(s, side - 0.025)); } strip(pts); }
    for (let s = s0; s < s1; s += 0.5 / SPEED) strip([spot(s, 0.5), spot(s, 0.32), spot(s + 0.012, 0.5), spot(s + 0.012, 0.32)]);
    const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); geo.setAttribute('normal', new THREE.Float32BufferAttribute(P.map((_, i) => (i % 3 === 1 ? 1 : 0)), 3)); geo.setIndex(I); paint.side = THREE.DoubleSide; const m = new THREE.Mesh(geo, paint); m.receiveShadow = true; g.add(m); group.add(g); return g;
  };
  const corner = lanes(bend, 0.6, 4.4), track = lanes(straight, 0, T + 1.6), cones = new THREE.Group(); group.add(cones);
  for (let i = 0; i < 7; i++) { const q = bend.path(1 + i * 0.36), c = cone.clone(); c.visible = true; c.position.set(q.x + Math.cos(q.yaw) * -0.78, 0, q.z + Math.sin(q.yaw) * 0.78); c.rotation.y = i * 1.3; cones.add(c); }

  const hair = createHairMotion(people, p.c, { guides: 112, rate: 100, useSdf: false }); if (hair) group.add(hair.group);

  // what the floor did to her: every wound is where her skin was squeezed or dragged, see impactWounds.js
  // plus subtle studio-paper dust & floor scuffs on her shorts and sneaker toes once she hits
  const scuffU = { value: 0 };
  for (const m of p.c.garments ?? []) {
    if (!/^(bottom|undershirt|shoes)$/.test(m.name)) continue;
    const isShoe = m.name === 'shoes', isTop = m.name === 'undershirt', sewn = Boolean(m.userData.tailored);
    // sewn clothes have no place on the body in their shader yet, nor the noise the dust is made of
    if (sewn) for (const [to, from, kept] of [['scRest', 'position', 'atRest'], ['scRestN', 'normal', 'atRestNormals']]) m.geometry.setAttribute(to, new THREE.BufferAttribute((m.userData[kept] ?? m.geometry.getAttribute(from).array).slice(), 3));
    for (const mat of [].concat(m.material)) {
      const prev = mat.onBeforeCompile, prevKey = mat.customProgramCacheKey?.() ?? '';
      mat.onBeforeCompile = (shader, r) => {
        prev?.call(mat, shader, r);
        shader.uniforms.uFallScuff = scuffU;
        if (sewn) {
          shader.vertexShader = shader.vertexShader.replace('#include <common>', '#include <common>\nattribute vec3 scRest, scRestN; varying vec3 vRest, vRestN;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvRest = scRest; vRestN = scRestN;');
          shader.fragmentShader = shader.fragmentShader.replace('#include <common>', `#include <common>
            varying vec3 vRest, vRestN;
            float cgHash( vec3 p ) { p = fract( p * 0.3183099 + 0.1 ); p *= 17.0; return fract( p.x * p.y * p.z * ( p.x + p.y + p.z ) ); }
            float cgNoise( vec3 x ) { vec3 i = floor( x ), f = fract( x ); f = f * f * ( 3.0 - 2.0 * f ); return mix( mix( mix( cgHash( i ), cgHash( i + vec3( 1, 0, 0 ) ), f.x ), mix( cgHash( i + vec3( 0, 1, 0 ) ), cgHash( i + vec3( 1, 1, 0 ) ), f.x ), f.y ), mix( mix( cgHash( i + vec3( 0, 0, 1 ) ), cgHash( i + vec3( 1, 0, 1 ) ), f.x ), mix( cgHash( i + vec3( 0, 1, 1 ) ), cgHash( i + vec3( 1, 1, 1 ) ), f.x ), f.y ), f.z ); }
            float cgFbm( vec3 p ) { return 0.55 * cgNoise( p ) + 0.29 * cgNoise( p * 2.1 + 3.7 ) + 0.16 * cgNoise( p * 4.3 + 9.1 ); }`);
        }
        shader.fragmentShader = shader.fragmentShader
          .replace('#include <common>', '#include <common>\nuniform float uFallScuff;')
          .replace('#include <alphamap_fragment>', `#include <alphamap_fragment>
            if ( uFallScuff > 0.01 ) {
              float scFront = smoothstep( -0.08, 0.45, vRestN.z );
              float scPatch = smoothstep( 0.34, 0.72, cgFbm( vRest * ${isShoe ? '32.0' : '15.0'} + vec3( 3.1, 1.7, 5.3 ) ) );
              float scStreak = smoothstep( 0.38, 0.78, cgNoise( vec3( vRest.x * 24.0, vRest.y * 8.5, vRest.z * 24.0 ) + 7.4 ) );
              float scZone = ${isShoe
                ? 'smoothstep( 0.035, 0.105, vRest.z ) * ( 1.0 - smoothstep( 0.045, 0.072, vRest.y ) )'
                : isTop
                  ? 'scFront * ( smoothstep( 1.16, 1.24, vRest.y ) * ( 1.0 - smoothstep( 1.32, 1.42, vRest.y ) ) + 0.55 * smoothstep( 0.08, 0.16, abs( vRest.x ) ) * smoothstep( 1.26, 1.40, vRest.y ) )'
                  : 'scFront * smoothstep( 0.69, 0.80, vRest.y ) * ( 1.0 - smoothstep( 0.89, 0.96, vRest.y ) )'};
              float scAmt = clamp( uFallScuff * scZone * ( 0.52 * scPatch + 0.48 * scStreak ), 0.0, 1.0 );
              vec3 dustCol = ${isShoe ? 'vec3( 0.22, 0.23, 0.25 )' : isTop ? 'vec3( 0.48, 0.43, 0.40 )' : 'vec3( 0.34, 0.40, 0.47 )'};
              diffuseColor.rgb = mix( diffuseColor.rgb, dustCol, scAmt * ${isShoe ? '0.42' : isTop ? '0.32' : '0.46'} );
            }`)
          .replace('#include <metalnessmap_fragment>', `#include <metalnessmap_fragment>
            if ( uFallScuff > 0.01 ) roughnessFactor = min( 0.98, roughnessFactor + 0.10 * uFallScuff );`);
      };
      mat.customProgramCacheKey = () => `${prevKey}-fallscuff-${isShoe ? 2 : isTop ? 1 : 0}${sewn ? 's' : ''}`;
      mat.needsUpdate = true;
    }
  }
  const WOUNDS = woundsFromImpacts(fall.impacts); let hurt = false; const damages = p.c.damages, wound = (on) => { scuffU.value = on ? 1 : 0; if (on === hurt) return; hurt = on; damages.clear(); damages.day = 0; if (on) damages.add(WOUNDS); };
  // the callouts: on her face where the cone leaves it bare, one for each kind and then the next worst, none too close to another
  const calls = []; { const face = WOUNDS.filter((w) => w.segment === 'Head' && w.position[2] > 0.1 && w.position[1] < 1.65), far = (w) => calls.every((c) => Math.hypot(...c.position.map((x, i) => x - w.position[i])) > 0.02); for (const type of ['flesh_wound', 'light_wound', 'bruise', 'scratch', 'rash']) { const w = face.find((x) => (x.split ? 'flesh_wound' : x.type) === type && far(x)); if (w) calls.push(w); } for (const w of face) if (far(w)) calls.push(w); calls.length = Math.min(calls.length, CALLS.length / 2); }

  /** Sitting on the floor: one leg out, one knee up. */
  const floor = (t) => {
    const { root, c } = p; c.group.position.set(0, 0, 0); c.group.quaternion.identity(); for (const b of c.bones) b.quaternion.identity(); root.position.set(0, 0, 0); root.rotation.set(0, 0.62, 0);
    const breath = Math.sin(t * 1.9); p.set('Pelvis', -9, 0, 0).set('Spine', 7, 0, 0).set('Spine1', 8 + 0.6 * breath, 0, 2).set('Spine2', 5 + 0.8 * breath, 0, 2).set('L_Thigh', -83, 15, 0).set('L_Calf', 14, 0, 0).set('L_Foot', 8, 6, 0).set('R_Thigh', -121, -9, 0).set('R_Calf', 104, 0, 0).set('R_Foot', 16, 0, 0);
    root.updateMatrixWorld(true); root.position.y -= p.at('Pelvis').y - 0.135;
  };

  /** Everything that moves the skeleton. */
  function pose(t, s) {
    const c = clock(t);
    if (t < TRIP) {
      p.begin(t, () => running(s.id === 'run' ? bend : straight, c)); const show = s.id === 'warn' ? ease(20.4, 20.75, t) : 0;
      if (show) { const e = p.at('Head'); p.turn('Spine2', 0, 9 * show); p.reach('R', p.at('R_UpperArm').add(V(0.14, 0.4, 0.23 + 0.05 * Math.sin(t * 15))), V(-0.3, -0.7, 1), show); p.set('R_Hand', -10, 0, 16 * Math.sin(t * 15), show); p.hand('R', 0.05, 0.5); p.look(e.add(V(1.68, 0.05, 1.32)), show, { head: 0.85, roll: 5 * Math.sin(t * 4) }); }
      else p.look(p.at('Head').add(V(0, -0.1, 0).add(V(Math.sin(p.root.rotation.y), 0, Math.cos(p.root.rotation.y)).multiplyScalar(4))), 0.35);
    } else if (t < 24.4) { fall.poseAt(c - T); p.update(); p.gaze = [0, 0.1]; } else {
      p.begin(t, floor); const study = ease(27.9, 28.3, t), shrug = bump(t, 27.72, 0.3), beat = pulse(t), look = V(0.1, 0.92, 4), hips = p.at('Pelvis');
      p.turn('Spine1', 2.4 * beat, 0, 0); p.reach('R', p.at('R_Calf').add(V(-0.015, 0.075, 0.0)), V(-1, -0.3, 0), (1 - shrug) * (1 - study)); p.set('R_Hand', 34, 0, 0, (1 - shrug) * (1 - study)); if (study > 0) p.reach('R', hips.clone().add(V(-0.34, -0.02, -0.22)), V(-1, 0, -0.8), study); p.hand('R', 0.3, 0.1);
      p.reach('L', hips.clone().add(V(0.36, 0.02, -0.14)), V(1, 0, -0.8), 1 - shrug); p.set('L_Hand', -62, 0, 0, 1 - shrug); p.hand('L', 0.05, 0.3);
      if (shrug > 0.001) for (const [side, k] of [['L', 1], ['R', -1]]) { p.reach(side, p.at(`${side}_UpperArm`).add(V(k * 0.2, -0.17, 0.27)), V(k, -0.9, -0.2), shrug); p.set(`${side}_Hand`, 0, 0, 0, shrug); p.twist(side, 125, shrug); p.hand(side, 0.08, 0.3, shrug); }
      const up = ease(26.62, 26.86, t) * (1 - ease(27.1, 27.3, t)); p.look(look.lerp(V(0, 2.6, 0.9), up * 0.75).lerp(p.at('Head').add(V(0.1, -0.02, 2)), study), 1, { roll: 4 * Math.sin(t * 2) - 5 * shrug, pitch: 7 * bump(t, 27.02, 0.09) });
    }
    p.c.human.solve(); p.update();
  }

  /** Hair starts at rest. Before a shot she gets up to speed over half a second and runs on for a while: a jerk at the start would throw her ponytail about. */
  const settle = (t, s) => {
    const from = t < 24.4 ? 15.56 : 24.4, end = clock(t), whole = 1.0, soft = 0.5, n = evenly(whole), film = (c) => { let a = from, b = t; for (let i = 0; i < 30; i++) { const m = (a + b) / 2; if (clock(m) < c) a = m; else b = m; } return b; };
    for (let k = 0; k <= n; k++) { const w = (k / n) * whole, left = whole - w - (w < soft ? (soft - w) ** 2 / (2 * soft) : 0); pose(k === n ? t : film(end - left), s); if (k) hair.update(whole / n); else rested(hair); }
  };
  let now = -1, shot = null; const walked = new THREE.Matrix4(); // her head, turned round, when the hair was last walked
  function update(t, s) {
    corner.visible = cones.visible = s.id === 'run'; track.visible = !corner.visible && t < 24.4; ramp.visible = t >= 18.3 && s.id !== 'study'; if (ramp.visible) { ramp.position.set(t < 24.4 ? trap.x : 0.1, 0, t < 24.4 ? trap.z : -1.35); ramp.rotation.set(0, t < 24.4 ? Math.PI / 2 : 0.2, 0); }
    wound(t >= HIT + 0.05); if (hurt) { const day = t < 28.28 ? 0.1 : t < 30.16 ? 1 : lerp(1, 15, ease(30.16, 31.85, t)); if (Math.abs(day - damages.day) > 0.04) { damages.advanceTime((day - damages.day) * 24); damages.day = day; } }
    // Hair remembers: it is walked up to every frame, in the stage's own time. While the shutter is open it goes with her head.
    if (!hair) pose(t, s); else {
      const head = p.bone('Head'), gap = t - now, open = s === shot && gap >= 0 && gap < 0.02;
      if (open) pose(t, s); else if (s !== shot || gap < 0 || gap > 0.3) settle(t, s);
      else for (let n = evenly(clock(t) - clock(now)), h = gap / n, a = now; n > 0; n--) { const b = n > 1 ? a + h : t; pose(b, s); hair.update(clock(b) - clock(a)); a = b; }
      if (!open) { now = t; walked.copy(head.matrixWorld).invert(); } shot = s;
      hair.group.matrixAutoUpdate = false; hair.group.matrix.multiplyMatrices(head.matrixWorld, walked); hair.group.updateMatrixWorld(true);
    }

    let mood = { smile: 0.5, cheekRaise: 0.3, lipPart: 0.25 }, sing = 0, blinks = 1; const c = clock(t) - T;
    if (s.id === 'warn') { mood = { smile: 0.72, cheekRaise: 0.5, outerBrow: 0.3 }; sing = 1; }
    if (t >= TRIP - 0.12 && t < 24.4) { const w = ease(TRIP - 0.12, TRIP + 0.1, t); mood = { outerBrow: 1.05 * w, innerBrow: 0.95 * w, jawOpen: 0.95 * w, lipFunnel: 0.12 * w, lidOpen: 0.95 * w, lipPart: 0.5 * w }; blinks = 0; if (t > HIT - 0.05) { const h = bump(t, HIT + 0.05, 0.2); mood = { ...mood, blink: h, lidTighten: h, noseWrinkle: 0.7 * h, jawOpen: 0.4 }; } }
    if (t >= 24.4 && t < 28.3) { const hit = bump(t, 27.02, 0.12); mood = { smile: 0.42 + 0.3 * ease(27.3, 27.8, t), innerBrow: 0.5, outerBrowL: 0.35, cheekRaise: 0.3, blink: hit, noseWrinkle: 0.4 * hit }; sing = 1; }
    if (s.id === 'study') { mood = { smile: 0.4, outerBrow: 0.4, lipPart: 0.2 }; }
    p.end(t, mood, { sing, blinks });

    // the cone: beside the cable, up in the air when she lands on it, and down again as a hat
    cone.visible = t >= 18.3 && s.id !== 'plant'; const up = Math.max(0, c - kick);
    if (t < 24.4) { cone.position.set(stand.x + 0.9 * up, 0.02 + Math.max(0, 5.6 * up - 4.9 * up * up), stand.z); cone.rotation.set(up * 5, up * 2, -up * 9); if (!up) cone.position.y = 0; } else {
      const h = p.bone('Head'), q = h.getWorldQuaternion(new THREE.Quaternion()), top = V(0, 0.095, 0.012).applyQuaternion(q).add(h.getWorldPosition(V())), down = clamp((t - 26.62) / 0.36), drop = 1.7 * (1 - down * down), wobble = t > 26.98 ? Math.exp(-(t - 26.98) * 5) * Math.sin((t - 26.98) * 34) : 0;
      cone.position.copy(top).add(V(0, drop, 0)); cone.quaternion.copy(q).multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(-0.1 + 0.1 * wobble, 0.4, -0.07 + 0.16 * wobble))); cone.visible = t > 26.55; const squash = 1 - 0.16 * bump(t, 27.02, 0.05); cone.scale.set(1.08, squash, 1.08); return;
    } cone.scale.set(1, 1, 1);
  }

  /** The middle of her face and the way it looks. */
  const face = () => { const q = p.bone('Head').getWorldQuaternion(new THREE.Quaternion()); return { point: p.face(-0.008, 0.058, 0.1), out: V(-0.16, -0.02, 1).normalize().applyQuaternion(q), up: V(0, 1, 0).applyQuaternion(q) }; };
  const draw = (g, t, { shot: s, project, pill, out, SANS, MONO }) => {
    if (s.id !== 'study') return;
    // names down both sides of her face, each level with its wound or as near as the others let it
    const spots = calls.map((w) => { const [x, y] = project(p.skin(w.position, w.normal).point); return { w, x, y }; }), middle = [...spots].sort((a, b) => a.x - b.x), sides = [middle.slice(0, Math.ceil(spots.length / 2)), middle.slice(Math.ceil(spots.length / 2))];
    sides.forEach((list, right) => { list.sort((a, b) => a.y - b.y).forEach((q, i) => { q.yy = 480 + ((i + 0.5) * 380) / list.length; q.xx = right ? 1500 : 420; }); });
    spots.forEach(({ w, x, y, xx, yy }, i) => { const at = CALLS[2 * i + 1], fade = 1 - ease(30.2, 30.6, t), ring = out((t - CALLS[2 * i]) / 0.2) * fade, a = out((t - at) / 0.2) * fade, go = out((t - at) / 0.24), d = Math.hypot(xx - x, yy - y), k = 24 / d; if (ring <= 0) return; g.save(); g.globalAlpha = ring; g.strokeStyle = '#fffaf0'; g.lineWidth = 3; if (go > k) { g.beginPath(); g.moveTo(x + (xx - x) * k, y + (yy - y) * k); g.lineTo(lerp(x, xx, go), lerp(y, yy, go)); g.stroke(); } g.beginPath(); g.arc(x, y, 24, 0, 7); g.stroke(); g.restore(); if (a > 0) pill(g, xx, yy, CALLED[w.split ? 'flesh_wound' : w.type], { a, size: 34 }); });
    if (t > 30.12) { const a = out((t - 30.12) / 0.2), day = Math.round(lerp(1, 15, ease(30.16, 31.85, t))); g.save(); g.globalAlpha = a; g.textAlign = 'right'; g.fillStyle = '#fffaf0'; g.shadowColor = 'rgb(10 16 14 / .4)'; g.shadowBlur = 24; g.font = `500 40px ${MONO}`; g.fillText('DAY', 1572, 200); g.font = `800 190px ${SANS}`; g.letterSpacing = '-6px'; g.textAlign = 'left'; g.fillText(`${day}`, 1590, 254); g.restore(); }
  };
  return { update, draw, p, bend, straight, trap, land, clock, T, face, fall };
}

const track = (A, t, run, s = A.clock(t)) => { const q = run.path(s); return { x: q.x, z: q.z, f: [Math.sin(q.yaw), Math.cos(q.yaw)] }; };
export const shots = [
  { id: 'run', a: 16.35, moments: 6, samples: 24, cam: (t, u, A) => { const q = track(A, t, A.bend), x = lerp(1.9, 1.2, u), z = lerp(4.6, 5.6, u); return { pos: [x, lerp(0.5, 0.85, u), z], at: [q.x * 0.8 + 0.1, 0.92, q.z * 0.8], focus: [q.x, 1.2, q.z], fov: 31, lens: 0.014, light: [q.x, 0.9, q.z], radius: 2 }; } },
  { id: 'plant', a: 18.3, moments: 4, samples: 32, cam: (t, u, A) => { const q = track(A, t, A.straight), x = q.x + lerp(0.5, -0.1, u); return { pos: [x + 0.5, 0.13, q.z + 1.5], at: [x, 0.2, q.z], focus: [x, 0.1, q.z + 0.05], fov: 28, lens: 0.012, radius: 1.3 }; } },
  { id: 'warn', a: 20.15, moments: 5, cam: (t, u, A) => { const q = track(A, t, A.straight); return { pos: [q.x + lerp(1.95, 1.8, u), 1.46, q.z + 1.55], at: [q.x + 0.06, 1.42, q.z], focus: A.p.eyes().toArray(), fov: 29, lens: 0.013, radius: 1.8, light: [q.x, 1, q.z] }; } },
  { id: 'cable', a: 21.92, moments: 6, samples: 30, cam: (t, u, A) => ({ pos: [A.trap.x + 0.75, 0.2, A.trap.z + 1.05], at: [A.trap.x - 0.12, 0.13, A.trap.z], focus: [A.trap.x, 0.08, A.trap.z + 0.1], fov: 34, lens: 0.012, radius: 1.5 }) },
  { id: 'whoa', a: 22.42, moments: 3, cam: (t, u, A) => { const e = A.p.eyes(); return { pos: [e.x + 0.72, e.y - 0.02, e.z + 0.82], at: [e.x + 0.02, e.y - 0.05, e.z], focus: e.toArray(), fov: 32, lens: 0.008, radius: 1.3, roll: 0.14 * u }; } },
  { id: 'core', a: 23.02, moments: 4, cam: (t, u, A) => { const x = lerp(A.trap.x + 0.35, A.land.x - 0.15, ease(0, 0.6, u)), low = ease(0, 0.5, u); return { pos: [x + 0.5, lerp(0.75, 0.5, low), A.trap.z + lerp(4.1, 3.3, low)], at: [x, lerp(0.74, 0.42, low), A.trap.z], fov: 31, lens: 0.014, shake: t > HIT ? 0.045 * Math.exp(-(t - HIT) * 7) : 0, radius: 2.4 }; } },
  { id: 'mess', a: 24.4, moments: 2, cam: (t, u) => ({ pos: [lerp(0.5, 0.34, u), 0.92, lerp(2.5, 2.75, ease(0.5, 0.75, u))], at: [0.05, lerp(0.66, 0.79, ease(0.5, 0.75, u)), 0.1], focus: [0.02, 0.85, 0.12], fov: 30, lens: 0.013, radius: 1.5, light: [0, 0.5, 0.2] }) },
  { id: 'study', a: 28.28, moments: 1, samples: 32, grade: { exposure: 0.98 }, cam: (t, u, A) => { const m = A.face(), d = lerp(0.6, 0.53, ease(0, 1, u)); return { pos: m.point.clone().addScaledVector(m.out, d).toArray(), at: m.point.toArray(), focus: m.point.clone().addScaledVector(m.out, 0.012).toArray(), up: m.up.toArray(), fov: 25, lens: 0.0035, radius: 0.36, light: m.point.toArray(), hand: 0.5 }; } },
];

name(16.6, 18.15, 'A running gait for every body', 'human-body/gait'); name(18.45, 20.05, 'Planted feet stay planted', 'human-body/gait'); name(20.5, 21.85, 'Lips in sync with the words', 'human-body/lipSync', 'left'); name(23.1, 24.3, 'Ragdoll with real joint limits', 'human-body/limits');
name(28.45, 30.05, 'Wounds where she hit the floor', 'human-body/damage'); name(30.2, 31.95, 'Healing, day by day', 'human-body/damage');
