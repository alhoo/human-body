// Plays the baked dance: on the left the dancer in satin, on the right the same body cut open from side to side.
// ?t=3.2 holds one moment; window.dance.show(t) draws a moment for the recorder. Nothing is simulated here.
import * as THREE from 'three';
import { createHuman, loadHumans } from '../../src/character.js';
import { FAT, SKIN } from '../../src/section.js';
import { createFaceExpression } from '../../src/faceExpression.js';
import { sculptRealisticFace } from '../../src/faceLook.js';
import { sculptRealisticHands } from '../../src/handLook.js';
import { sculptBreastCleft, sculptGlutealCleft } from '../../src/shape.js';
import { spin, WHO } from './choreography.js';
import { danceExpressionAt } from './expression.js';
import { dancerHair } from './hair.js';
import { dancerFlesh } from './bend.js';
import { createWhiteBikini } from './bikini.js';

const query = new URLSearchParams(location.search), status = document.getElementById('status');
const LOOK = {
  ...WHO,
  params: {
    skin: '#c88f68',
    face: { petiteChin: true },
    hair: {
      style: query.get('hair') ?? 'long',
      color: '#88674a',
      rootColor: '#584130',
      highlights: '#bfa074',
      browColor: '#503c2e',
      earTuck: 'left',
    },
    lipTint: '#a14b48',
    eyes: '#442817',
  },
};
const none = { type: 'none' };
const file = async (n, must = true) => {
  const r = await fetch(`out/${n}`, { cache: 'no-store' });
  if (!r.ok) {
    if (must) {
      status.innerHTML = 'This dance is simulated on your own computer before it plays. In a copy of <a href="https://github.com/alhoo/human-body#bake-the-dance">the repository</a>, run <code>npm run bake</code>, then reload.';
      throw new Error(`${n} is missing: run \`npm run bake\` first`);
    }
    return null;
  }
  return r.arrayBuffer();
};
function blocks(buffer) {
  const d = new DataView(buffer), t = new TextDecoder(), out = {};
  for (let o = 0; o < buffer.byteLength;) {
    const name = t.decode(new Uint8Array(buffer, o, 24)).replace(/\0.*$/s, '');
    const type = d.getInt32(o + 24, true), n = Number(d.getBigInt64(o + 28, true));
    const at = buffer.slice(o + 36, o + 36 + n * 4);
    out[name] = type ? new Int32Array(at) : new Float32Array(at);
    o += 36 + n * 4;
  }
  return out;
}
const baked = (b) => (b ? { n: new Int32Array(b, 0, 1)[0], x: new Float32Array(b, 4) } : null);
const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

const [people, B, rawTissue, rawCloth, tissues] = await Promise.all([
  loadHumans(),
  file('scene.bin').then(blocks),
  file('tissue.bin', false).then(baked),
  file('cloth.bin', false).then(baked),
  file('tissues.json').then((b) => JSON.parse(new TextDecoder().decode(b))),
]);
const tissue = rawTissue && rawTissue.n === B.nodeRest.length / 3 ? rawTissue : null;
const cloth = rawCloth && rawCloth.n === B.clothRest.length / 3 ? rawCloth : null;
const actor = createHuman(people, { ...LOOK, outfit: { top: none, bottom: none, shoes: none } });
const c = actor.character, { rig } = people;
const nb = B.bones[0], first = nb - rig.names.length, start = B.start[0], fps = B.fps[0];

// Apply identical facial/neck/ear, hand, gluteal, and breast sculpting to the baked rest skin so vertices match actor rest mesh
sculptGlutealCleft(B.skinRest);
sculptBreastCleft(B.skinRest, c.person);
sculptRealisticFace(B.skinRest, rig, c.rest.joints, people.paint, c.params);
sculptRealisticHands(B.skinRest, people.faces, rig, c.rest.joints, c.params);

// ------------------------------------------------------------------ where everything is at time t
const M = new Float32Array(nb * 12);
const cubic = (u) => [-0.5 * u + u * u - 0.5 * u ** 3, 1 - 2.5 * u * u + 1.5 * u ** 3, 0.5 * u + 2 * u * u - 1.5 * u ** 3, -0.5 * u * u + 0.5 * u ** 3];
function blend(x, n, rate, t, out) {
  const count = Math.floor(x.length / n), v = Math.max(0, (t - start) * rate);
  const k = Math.min(count - 1, Math.floor(v)), w = cubic(v - k);
  out.fill(0);
  for (let j = 0; j < 4; j++) {
    const o = Math.min(count - 1, Math.max(0, k - 1 + j)) * n;
    if (w[j]) for (let i = 0; i < n; i++) out[i] += w[j] * x[o + i];
  }
  return out;
}
function carry(P, bone, weight, per, shift, out) {
  for (let v = 0; v < P.length / 3; v++) {
    const x = P[v * 3], y = P[v * 3 + 1], z = P[v * 3 + 2];
    let a = 0, b = 0, d = 0;
    for (let k = v * per; k < v * per + per; k++) {
      const w = weight[k];
      if (!w) continue;
      const m = (bone[k] + shift) * 12;
      a += w * (M[m] * x + M[m + 1] * y + M[m + 2] * z + M[m + 3]);
      b += w * (M[m + 4] * x + M[m + 5] * y + M[m + 6] * z + M[m + 7]);
      d += w * (M[m + 8] * x + M[m + 9] * y + M[m + 10] * z + M[m + 11]);
    }
    out[v * 3] = a; out[v * 3 + 1] = b; out[v * 3 + 2] = d;
  }
  return out;
}
const nodes = B.nodeRest.length / 3, off = new Float32Array(nodes * 3), nodeAt = new Float32Array(nodes * 3);
const skinAt = new Float32Array(B.skinRest.length), clothN = B.clothRest.length / 3, clothAt = new Float32Array(clothN * 3);
function spread(cell, share, x, out, add) {
  for (let v = 0; v < cell.length / 8; v++) {
    let a = 0, b = 0, d = 0;
    for (let k = v * 8; k < v * 8 + 8; k++) {
      const o = cell[k] * 3, w = share[k];
      a += w * x[o]; b += w * x[o + 1]; d += w * x[o + 2];
    }
    if (add) { out[v * 3] += a; out[v * 3 + 1] += b; out[v * 3 + 2] += d; }
    else { out[v * 3] = a; out[v * 3 + 1] = b; out[v * 3 + 2] = d; }
  }
  return out;
}
function normals(P, index, N) {
  N.fill(0);
  for (let t = 0; t < index.length; t += 3) {
    const a = index[t] * 3, b = index[t + 1] * 3, d = index[t + 2] * 3;
    const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2];
    const vx = P[d] - P[a], vy = P[d + 1] - P[a + 1], vz = P[d + 2] - P[a + 2];
    const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
    for (const o of [a, b, d]) { N[o] += x; N[o + 1] += y; N[o + 2] += z; }
  }
  for (let i = 0; i < N.length; i += 3) {
    const l = Math.hypot(N[i], N[i + 1], N[i + 2]) || 1;
    N[i] /= l; N[i + 1] /= l; N[i + 2] /= l;
  }
  return N;
}

// ------------------------------------------------------------------ stage, 4-point portrait lighting & studio cyclorama
const canvas = document.getElementById('view');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
const scene = new THREE.Scene(), APART = +(query.get('apart') ?? 0.86);
renderer.setPixelRatio(+(query.get('ratio') ?? Math.min(2, devicePixelRatio)));
renderer.toneMapping = THREE.NoToneMapping; // linear HDR rendered to target; ACES + DOF + grain applied in post
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;

// Asymmetric studio softbox environment for realistic satin reflections & crisp rectangular eye catchlights
const studio = new THREE.Scene();
studio.add(new THREE.Mesh(
  new THREE.SphereGeometry(20, 32, 16),
  new THREE.MeshBasicMaterial({ color: new THREE.Color(0.055, 0.065, 0.080), side: THREE.BackSide }),
));
for (const [x, y, z, w, h, col] of [
  [-4.5, 3.8, 6.2, 5.0, 6.6, [28.0, 26.5, 24.5]], // 45-deg warm key softbox (classic 11-o'clock corneal catchlight)
  [7.8, 2.8, 3.2, 3.2, 7.0, [1.5, 1.85, 2.4]], // dim cool fill strip
  [-2.5, 6.5, -7.5, 6.0, 4.5, [2.4, 3.0, 3.9]], // cool hair/rim overhead strip
  [0, -4.0, 3.5, 8.0, 5.0, [1.2, 1.0, 0.85]], // soft warm floor bounce card
]) {
  const b = new THREE.Mesh(
    new THREE.PlaneGeometry(w, h),
    new THREE.MeshBasicMaterial({ color: new THREE.Color(...col), side: THREE.DoubleSide }),
  );
  b.position.set(x, y, z);
  b.lookAt(0, 1.2, 0);
  studio.add(b);
}
scene.environment = new THREE.PMREMGenerator(renderer).fromScene(studio, 0.012).texture;
scene.environmentIntensity = 0.26;

// 4-point cinematic lighting: ~45 deg warm key, dim cool fill, cooler hair/shoulder rim, soft warm bounce
const lamp = (x, y, z, tx, ty, tz, color, power, shadow = false) => {
  const l = new THREE.DirectionalLight(color, power);
  l.position.set(x, y, z);
  l.target.position.set(tx, ty, tz);
  scene.add(l, l.target);
  if (shadow) {
    l.castShadow = true;
    l.shadow.mapSize.set(4096, 4096);
    Object.assign(l.shadow.camera, { left: -2.5, right: 2.5, top: 2.05, bottom: -1.55, near: 0.5, far: 12 });
    l.shadow.radius = 4.2;
    l.shadow.bias = -0.00018;
    l.shadow.normalBias = 0.0042;
  }
  return l;
};
// 1. ~45° Key light (warm-neutral studio softbox)
lamp(-3.75, 3.25, 2.45, -0.42, 1.22, 0, 0xfff3e6, 2.85, true);
// 2. Dim cool fill (~ -55° opposite side)
lamp(3.5, 2.05, 2.25, 0, 1.18, 0, 0xbcd0ee, 0.42);
// 3. Cooler rim / hair backlight separating dark hair strands & flyaways from the backdrop
lamp(-1.85, 2.85, -3.45, -0.82, 1.45, 0, 0xb6d6ff, 1.22);
lamp(1.35, 2.55, -3.55, 0.45, 1.20, 0, 0xc8deff, 0.72);
// 4. Soft warm upward floor bounce lifting chin, jaw, nostrils & lower lip underside
lamp(-0.65, -0.95, 1.85, -0.65, 1.42, 0, 0xf5d6bc, 0.46);
// 5. Rear-quarter studio key softbox (zero from front; smoothly illuminates glute/thigh contours on rear close-ups)
const rearKey = lamp(-2.45, 2.35, -3.10, 0, 0.92, 0, 0xfff1e4, 0);
const rearFill = lamp(2.35, 1.65, -2.65, 0, 0.86, 0, 0xc4d6f2, 0);

// Tonal-graduated photographic studio cyclorama (2-triangle clip-space quad -> w_clip = 1 everywhere, zero behind-camera clipping)
const backdropUniforms = {
  uInvProj: { value: new THREE.Matrix4() },
  uCamWorldMat: { value: new THREE.Matrix4() },
};
const backdrop = new THREE.Mesh(
  new THREE.PlaneGeometry(2, 2),
  new THREE.ShaderMaterial({
    uniforms: backdropUniforms,
    depthTest: false,
    depthWrite: false,
    fog: false,
    vertexShader: /* glsl */`
      varying vec2 vNdc;
      void main() {
        vNdc = position.xy;
        gl_Position = vec4( position.xy, 0.9999, 1.0 );
      }
    `,
    fragmentShader: /* glsl */`
      uniform mat4 uInvProj;
      uniform mat4 uCamWorldMat;
      varying vec2 vNdc;
      float hash( vec2 p ) { return fract( sin( dot( p, vec2( 127.1, 311.7 ) ) ) * 43758.5453 ); }
      float noise( vec2 p ) {
        vec2 i = floor( p ), f = fract( p );
        f = f * f * ( 3.0 - 2.0 * f );
        return mix( mix( hash( i ), hash( i + vec2(1,0) ), f.x ), mix( hash( i + vec2(0,1) ), hash( i + vec2(1,1) ), f.x ), f.y );
      }
      float fbm( vec2 p ) {
        float s = 0.0, a = 0.5;
        for ( int i = 0; i < 4; i++ ) { s += a * noise( p ); p *= 2.07; a *= 0.5; }
        return s;
      }
      void main() {
        vec4 viewPt = uInvProj * vec4( vNdc, 1.0, 1.0 );
        vec3 rayDir = normalize( ( uCamWorldMat * vec4( normalize( viewPt.xyz / viewPt.w ), 0.0 ) ).xyz );
        vec3 camPos = ( uCamWorldMat * vec4( 0.0, 0.0, 0.0, 1.0 ) ).xyz;
        vec3 virtWorld = camPos + rayDir * 16.0;
        vec3 d = normalize( virtWorld - vec3( -0.35, 1.18, 0.0 ) );
        // Seamless studio infinity-cove cyclorama: soft key-spill halo behind subject, gentle floor-to-wall sweep
        float spotL = exp( -2.4 * length( vec2( ( d.x + 0.10 ) * 1.05, ( d.y - 0.05 ) * 1.25 ) ) );
        float spotR = exp( -3.0 * length( vec2( ( d.x - 0.22 ) * 1.15, ( d.y - 0.02 ) * 1.35 ) ) );
        float mus = fbm( d.xy * 6.0 + 2.3 ) * 0.55 + fbm( d.xy * 14.0 + 7.1 ) * 0.45;
        float coveSweep = smoothstep( -0.42, 0.24, d.y );
        vec3 baseDark = mix( vec3( 0.052, 0.062, 0.076 ), vec3( 0.044, 0.055, 0.070 ), coveSweep );
        vec3 haloWarm = vec3( 0.132, 0.148, 0.168 );
        vec3 haloCool = vec3( 0.095, 0.116, 0.142 );
        vec3 col = baseDark + haloWarm * ( spotL * 0.80 ) + haloCool * ( spotR * 0.45 );
        col *= 0.86 + 0.26 * mus;
        gl_FragColor = vec4( col, 1.0 );
      }
    `,
  }),
);
backdrop.frustumCulled = false;
backdrop.renderOrder = -1000;
scene.add(backdrop);

// Subdivided studio infinity-cove floor: catches crisp grounded shadows and feathers seamlessly into the cyclorama
const floorMat = new THREE.MeshStandardMaterial({
  color: 0x3a4450,
  roughness: 0.88,
  envMapIntensity: 0.42,
  transparent: true,
  depthWrite: false,
});
floorMat.onBeforeCompile = (shader) => {
  shader.vertexShader = shader.vertexShader
    .replace('#include <common>', '#include <common>\nvarying vec3 vFloorWorld;')
    .replace('#include <worldpos_vertex>', '#include <worldpos_vertex>\nvFloorWorld = ( modelMatrix * vec4( transformed, 1.0 ) ).xyz;');
  shader.fragmentShader = shader.fragmentShader
    .replace('#include <common>', '#include <common>\nvarying vec3 vFloorWorld;')
    .replace('#include <opaque_fragment>', `#include <opaque_fragment>
      gl_FragColor.a *= 1.0 - smoothstep( 2.6, 8.2, length( vFloorWorld.xz ) );`);
};
const floor = new THREE.Mesh(
  new THREE.PlaneGeometry(18, 18, 28, 28).rotateX(-Math.PI / 2),
  floorMat,
);
floor.receiveShadow = true;
floor.renderOrder = -10;
scene.add(floor);

const camera = new THREE.PerspectiveCamera(23, 16 / 9, 0.1, 40);
camera.position.set(0, 1.12, 5.35);
camera.lookAt(0, 0.88, 0);
const left = new THREE.Group(), right = new THREE.Group();
left.position.x = -APART; right.position.x = APART;
scene.add(left, right);

// ------------------------------------------------------------------ dancer in satin
left.add(actor.root);
actor.root.scale.setScalar(1 / actor.scaleFactor);
const bones = c.human.skeleton.bones;
const bind = c.human.skeleton.boneInverses.map((m) => m.clone().invert());
for (const b of bones) b.matrixAutoUpdate = b.matrixWorldAutoUpdate = false;
// Keep custom shadow/overlay flags on eye cornea, meniscus, lid-shadow, brows, lashes, and hair
c.group.position.set(0, 0, 0);
c.group.quaternion.identity();
c.human.root.matrixWorldAutoUpdate = false;

/** A mesh of the body whose points are set here instead of by its skeleton. */
function taken(mesh, fill, material = mesh.material, index = mesh.geometry.index) {
  mesh.visible = false;
  const g = new THREE.BufferGeometry();
  const P = new Float32Array(mesh.geometry.getAttribute('position').count * 3);
  const N = new Float32Array(P.length);
  g.setIndex(index);
  g.setAttribute('position', new THREE.BufferAttribute(P, 3));
  g.setAttribute('normal', new THREE.BufferAttribute(N, 3));
  for (const k of ['color', 'uv', 'tangent', 'restPos', 'restNorm', 'skinParam', 'skinAnat', 'creaseCoord', 'lipCoord', 'handCoord', 'fingerCoord', 'navelCoord', 'navelMorph']) {
    if (mesh.geometry.getAttribute(k)) g.setAttribute(k, mesh.geometry.getAttribute(k));
  }
  const m = new THREE.Mesh(g, material);
  m.castShadow = m.receiveShadow = true;
  m.frustumCulled = false;
  left.add(m);
  return {
    mesh: m,
    update() {
      fill(P, N, g.index.array);
      g.attributes.position.needsUpdate = g.attributes.normal.needsUpdate = true;
    },
  };
}

const skinN = new Float32Array(skinAt.length), { faces } = people;
const P0 = B.skinRest, R0 = c.rest.positions, same = new Map();
for (let v = 0; v < R0.length / 3; v++) {
  same.set(`${Math.fround(R0[v * 3])},${Math.fround(R0[v * 3 + 1])},${Math.fround(R0[v * 3 + 2])}`, v);
}

// Match body & head mesh vertices to baked skin indices BEFORE indenting P0 under the satin straps
const bodyFromMap = {};
for (const name of ['body', 'head']) {
  const p = c.meshes[name].geometry.getAttribute('position').array;
  const from = Int32Array.from({ length: p.length / 3 }, (_, v) => same.get(`${p[v * 3]},${p[v * 3 + 1]},${p[v * 3 + 2]}`) ?? -1);
  if (from.includes(-1)) throw new Error(`${name}: points without a place in the baked skin`);
  bodyFromMap[name] = from;
}

// Soft-tissue strap indentation groove & contact ambient occlusion along the shoulder/clavicle straps
const strapColumns = B.held.findIndex((v, i) => v !== i);
const strapStart = B.held[strapColumns];
const strapCount = clothN - strapStart;
const strapSkinNearest = new Int32Array(strapCount);
{
  // Gather rest center-spine vertices of both shoulder straps
  const spinePts = [];
  for (let v = strapStart; v < clothN; v++) {
    if ((v - strapStart) % 3 === 1) {
      spinePts.push([B.clothRest[v * 3], B.clothRest[v * 3 + 1], B.clothRest[v * 3 + 2]]);
    }
  }
  const restN = normals(P0, faces, new Float32Array(P0.length));
  const strapDist = new Float32Array(P0.length / 3).fill(9);

  const shoulderY = c.rest.joints[rig.joints.indexOf('left_arm')][1];
  for (let v = 0; v < P0.length / 3; v++) {
    if (people.paint[v * 3 + 2] > 0) continue;
    const x = P0[v * 3], y = P0[v * 3 + 1], z = P0[v * 3 + 2];
    if (y < shoulderY - 0.15 || y > shoulderY + 0.11 || Math.abs(x) < 0.045 || Math.abs(x) > 0.135) continue;
    let best = 9;
    for (let i = 0; i < spinePts.length; i++) {
      const q = spinePts[i];
      if (Math.sign(q[0]) !== Math.sign(x)) continue;
      const d = Math.hypot(x - q[0], y - q[1], z - q[2]);
      if (d < best) best = d;
    }
    strapDist[v] = best;
    if (best < 0.020) {
      // 2.25 mm soft flesh indentation right beneath the strap + 0.55 mm displaced flesh cushion rim
      const groove = -0.00225 * Math.exp(-0.5 * (best / 0.0060) ** 2)
        + 0.00055 * Math.exp(-0.5 * ((best - 0.0092) / 0.0032) ** 2);
      P0[v * 3] += restN[v * 3] * groove;
      P0[v * 3 + 1] += restN[v * 3 + 1] * groove;
      P0[v * 3 + 2] += restN[v * 3 + 2] * groove;
    }
  }

  // Paint soft strap contact shadow & slight skin pressure warmth onto body mesh vertex colors
  const bodyFrom = bodyFromMap.body;
  const bodyCol = c.meshes.body.geometry.getAttribute('color');
  for (let i = 0; i < bodyFrom.length; i++) {
    const d = strapDist[bodyFrom[i]];
    if (d < 0.017) {
      const ao = 0.38 * Math.exp(-0.5 * (d / 0.0072) ** 2);
      bodyCol.setXYZ(
        i,
        bodyCol.getX(i) * (1 - 0.70 * ao),
        bodyCol.getY(i) * (1 - 0.96 * ao),
        bodyCol.getZ(i) * (1 - 1.02 * ao),
      );
    }
  }
  bodyCol.needsUpdate = true;

  // Map every strap vertex to its nearest underlying shoulder/trunk skin vertex for snug seating
  for (let sIdx = 0; sIdx < strapCount; sIdx++) {
    const v = strapStart + sIdx;
    const sx = B.clothRest[v * 3], sy = B.clothRest[v * 3 + 1], sz = B.clothRest[v * 3 + 2];
    let bestV = 0, bestD = Infinity;
    for (let sv = 0; sv < P0.length / 3; sv++) {
      if (Math.abs(P0[sv * 3 + 1] - sy) > 0.035 || Math.abs(P0[sv * 3] - sx) > 0.035) continue;
      const d = (P0[sv * 3] - sx) ** 2 + (P0[sv * 3 + 1] - sy) ** 2 + (P0[sv * 3 + 2] - sz) ** 2;
      if (d < bestD) { bestD = d; bestV = sv; }
    }
    strapSkinNearest[sIdx] = bestV;
  }
}

const face = query.get('expression') === '0' ? null : createFaceExpression(people, c, P0, {
  headMesh: c.meshes.head,
  headFrom: bodyFromMap.head,
});
const skinExpr = new Float32Array(P0);

const parts = [];
for (const name of ['body', 'head']) {
  const from = bodyFromMap[name];
  const own = new Map([...from].map((v, i) => [v, i])), whole = [];
  if (name === 'body') {
    for (let t = 0; t < faces.length; t += 3) {
      const q = [0, 1, 2].map((k) => own.get(faces[t + k]));
      if (!q.includes(undefined)) whole.push(...q);
    }
  }
  parts.push(taken(
    c.meshes[name],
    (P, N) => from.forEach((v, i) => {
      for (let k = 0; k < 3; k++) { P[i * 3 + k] = skinAt[v * 3 + k]; N[i * 3 + k] = skinN[v * 3 + k]; }
    }),
    undefined,
    whole.length ? new THREE.BufferAttribute(Uint32Array.from(whole), 1) : undefined,
  ));
}
const garmentEntries = [];
c.garments.forEach((g, i) => {
  if (!B[`g${i}Cell`]) return;
  if (/undershirt/.test(g.name)) { g.visible = false; return; }
  const p = g.geometry.getAttribute('position').array;
  const si = g.geometry.getAttribute('skinIndex').array;
  const sw = g.geometry.getAttribute('skinWeight').array;
  const mat = new THREE.MeshPhysicalMaterial({
    color: 0xf1efec,
    roughness: 0.8,
    metalness: 0.0,
    clearcoat: 0.0,
    side: THREE.DoubleSide,
  });
  const entry = taken(g, (P, N, index) => {
    carry(p, si, sw, 4, first, P);
    if (tissue) spread(B[`g${i}Cell`], B[`g${i}Share`], off, P, true);
    normals(P, index, N);
  }, mat);
  parts.push(entry);
  garmentEntries.push({ isTop: false, mesh: entry.mesh, mat });
});

// Smooth second-skin sculpted athletic sports-bra shell (follows skinAt + 0.55 mm skinN -> zero poke-through & sub-pixel smooth borders)
{
  const bodyMesh = c.meshes.body;
  const from = bodyFromMap.body;
  const own = new Map([...from].map((v, i) => [v, i])), braIdx = [];
  for (let t = 0; t < faces.length; t += 3) {
    const a0 = faces[t], b0 = faces[t + 1], c0 = faces[t + 2];
    // Keep only upper-torso candidate triangles around y in [1.13, 1.45] and |x| < 0.20
    if (P0[a0 * 3 + 1] < 1.13 && P0[b0 * 3 + 1] < 1.13 && P0[c0 * 3 + 1] < 1.13) continue;
    if (P0[a0 * 3 + 1] > 1.45 && P0[b0 * 3 + 1] > 1.45 && P0[c0 * 3 + 1] > 1.45) continue;
    if (Math.abs(P0[a0 * 3]) > 0.20 && Math.abs(P0[b0 * 3]) > 0.20 && Math.abs(P0[c0 * 3]) > 0.20) continue;
    const q = [own.get(a0), own.get(b0), own.get(c0)];
    if (!q.includes(undefined)) braIdx.push(...q);
  }
  const braMat = new THREE.MeshPhysicalMaterial({
    color: 0x3a2624,
    roughness: 0.34,
    metalness: 0.14,
    clearcoat: 0.26,
    clearcoatRoughness: 0.30,
    side: THREE.DoubleSide,
  });
  braMat.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nattribute vec3 restPos;\nvarying vec3 vBraRest;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvBraRest = restPos;');
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>
        varying vec3 vBraRest;
        float braMaskAt( vec3 p ) {
          float ax = abs( p.x );
          if ( ax > 0.162 ) return 0.0;
          float front = smoothstep( -0.025, 0.035, p.z );
          // Under-bust band sits cleanly below inframammary fold (1.162 front, 1.176 back)
          float yBot = mix( 1.176, 1.162, front ) + 0.006 * smoothstep( 0.04, 0.13, ax );
          if ( p.y < yBot ) return 0.0;
          // Seamless sculpted sweetheart bandeau neckline (stays well below body/head neck seam)
          float cupArch = 0.022 * exp( -pow( ( ax - 0.076 ) / 0.046, 2.0 ) );
          float vDip = 0.056 * exp( -pow( ax / 0.030, 2.0 ) );
          float sideTaper = 0.024 * smoothstep( 0.105, 0.155, ax );
          float yFront = 1.284 + cupArch - vDip - sideTaper;
          float yBack = 1.250 - 0.012 * smoothstep( 0.06, 0.15, ax );
          float yTop = mix( yBack, yFront, front );
          if ( p.y > yTop ) return 0.0;
          return 1.0;
        }`)
      .replace('#include <clipping_planes_fragment>', '#include <clipping_planes_fragment>\nif ( braMaskAt( vBraRest ) < 0.5 ) discard;');
  };
  braMat.customProgramCacheKey = () => 'dance-second-skin-bra-v1';
  const braEntry = taken(
    bodyMesh,
    (P, N) => from.forEach((v, i) => {
      for (let k = 0; k < 3; k++) {
        const nrm = skinN[v * 3 + k];
        P[i * 3 + k] = skinAt[v * 3 + k] + nrm * 0.00065;
        N[i * 3 + k] = nrm;
      }
    }),
    braMat,
    new THREE.BufferAttribute(Uint32Array.from(braIdx), 1),
  );
  braEntry.mesh.visible = false;
  braEntry.mesh.castShadow = false;
  parts.push(braEntry);
  garmentEntries.push({ isTop: true, mesh: braEntry.mesh, mat: braMat });
}

// Tailored white string-tie bikini (halter triangle top with 3D back bow + high-cut cheeky V-back bottom)
const bikini = createWhiteBikini({ P0, faces, parent: left });

// The dress, drawn with every triangle split in four by Loop's rule, with cambered 3D straps seated in shoulder grooves
const clothSeated = new Float32Array(clothN * 3);
const satin = (() => {
  const F = B.clothFaces, n = clothN, mid = new Map(), pairs = [], opposite = [];
  const key = (a, b) => (a < b ? a * n + b : b * n + a);
  for (let t = 0; t < F.length; t += 3) {
    for (let k = 0; k < 3; k++) {
      const a = F[t + k], b = F[t + ((k + 1) % 3)], o = F[t + ((k + 2) % 3)], q = key(a, b);
      if (!mid.has(q)) { mid.set(q, pairs.length); pairs.push([a, b]); opposite.push([]); }
      opposite[mid.get(q)].push(o);
    }
  }
  const ring = Array.from({ length: n }, () => []), rim = Array.from({ length: n }, () => []);
  pairs.forEach(([a, b], e) => {
    ring[a].push(b); ring[b].push(a);
    if (opposite[e].length < 2) { rim[a].push(b); rim[b].push(a); }
  });
  const index = new Uint32Array(F.length * 4);
  for (let t = 0, o = 0; t < F.length; t += 3) {
    const [a, b, d] = [F[t], F[t + 1], F[t + 2]];
    const x = n + mid.get(key(a, b)), y = n + mid.get(key(b, d)), z = n + mid.get(key(d, a));
    for (const i of [a, x, z, x, b, y, z, y, d, x, y, z]) index[o++] = i;
  }
  const total = n + pairs.length;
  const refine = (X, out) => {
    for (let v = 0; v < n; v++) {
      for (let k = 0; k < 3; k++) {
        const r = rim[v];
        if (r.length) {
          out[v * 3 + k] = r.length === 2 ? 0.75 * X[v * 3 + k] + 0.125 * (X[r[0] * 3 + k] + X[r[1] * 3 + k]) : X[v * 3 + k];
          continue;
        }
        const q = ring[v], m = q.length, beta = m === 3 ? 3 / 16 : 3 / (8 * m);
        let s = 0;
        for (const u of q) s += X[u * 3 + k];
        out[v * 3 + k] = (1 - m * beta) * X[v * 3 + k] + beta * s;
      }
    }
    pairs.forEach(([a, b], e) => {
      const o = opposite[e];
      for (let k = 0; k < 3; k++) {
        out[(n + e) * 3 + k] = o.length === 2
          ? 0.375 * (X[a * 3 + k] + X[b * 3 + k]) + 0.125 * (X[o[0] * 3 + k] + X[o[1] * 3 + k])
          : 0.5 * (X[a * 3 + k] + X[b * 3 + k]);
      }
    });
    return out;
  };

  const rest = refine(B.clothRest, new Float32Array(total * 3));
  const columns = strapColumns, body = strapStart;
  const thread = Array.from({ length: n }, (_, v) => (v < body
    ? [Math.max(v % columns, v - columns), v + columns < body ? v + columns : v]
    : [v - 3 >= body ? v - 3 : v, v + 3 < n ? v + 3 : v]));
  const warp = new Float32Array(n * 3), smoothN = new Float32Array(total * 3);
  const next = Array.from({ length: total }, () => new Set());
  for (let t = 0; t < index.length; t += 3) {
    for (let k = 0; k < 3; k++) next[index[t + k]].add(index[t + ((k + 1) % 3)]).add(index[t + ((k + 2) % 3)]);
  }
  const near = next.map((q) => [...q]);

  const g = new THREE.BufferGeometry();
  const P = new Float32Array(total * 3), N = new Float32Array(total * 3), T = new Float32Array(total * 4), uv = new Float32Array(total * 2);
  for (let v = 0; v < total; v++) {
    uv[v * 2] = Math.atan2(rest[v * 3], rest[v * 3 + 2]);
    uv[v * 2 + 1] = rest[v * 3 + 1];
  }
  g.setIndex(new THREE.BufferAttribute(index, 1));
  g.setAttribute('position', new THREE.BufferAttribute(P, 3));
  g.setAttribute('normal', new THREE.BufferAttribute(N, 3));
  g.setAttribute('tangent', new THREE.BufferAttribute(T, 4));
  g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));

  const m = new THREE.Mesh(g, new THREE.MeshPhysicalMaterial({
    color: 0xf1eeec,
    roughness: 0.34,
    metalness: 0.36,
    anisotropy: 0.55,
    envMapIntensity: 1.5,
    side: THREE.DoubleSide,
  }));
  m.castShadow = m.receiveShadow = true;
  m.frustumCulled = false;
  left.add(m);

  return {
    mesh: m,
    update() {
      clothSeated.set(clothAt);
      // Seat straps snugly into the indented shoulder groove with a cambered 3D rolled-ribbon cross section
      for (let sIdx = 0; sIdx < strapCount; sIdx++) {
        const v = body + sIdx;
        const sv = strapSkinNearest[sIdx];
        const nx = skinN[sv * 3], ny = skinN[sv * 3 + 1], nz = skinN[sv * 3 + 2];
        const dx = clothSeated[v * 3] - skinAt[sv * 3];
        const dy = clothSeated[v * 3 + 1] - skinAt[sv * 3 + 1];
        const dz = clothSeated[v * 3 + 2] - skinAt[sv * 3 + 2];
        const gap = dx * nx + dy * ny + dz * nz;
        const isCenter = (sIdx % 3) === 1;
        // Center spine stands 1.95 mm proud; outer strap rims tuck down to 0.30 mm for 3D rolled ribbon thickness
        const want = isCenter ? 0.00195 : 0.00030;
        const seatW = smooth(1.185, 1.235, B.clothRest[v * 3 + 1]);
        const newGap = Math.max(want, gap - (gap - want) * 0.92 * seatW);
        const shift = newGap - gap;
        clothSeated[v * 3] += nx * shift;
        clothSeated[v * 3 + 1] += ny * shift;
        clothSeated[v * 3 + 2] += nz * shift;
      }

      refine(clothSeated, P);
      normals(P, index, N);
      for (let round = 0; round < 2; round++) {
        for (let v = 0; v < total; v++) {
          for (let k = 0; k < 3; k++) {
            let q = 0;
            for (const u of near[v]) q += N[u * 3 + k];
            smoothN[v * 3 + k] = N[v * 3 + k] + q / near[v].length;
          }
        }
        for (let v = 0; v < total; v++) {
          const l = Math.hypot(smoothN[v * 3], smoothN[v * 3 + 1], smoothN[v * 3 + 2]) || 1;
          for (let k = 0; k < 3; k++) N[v * 3 + k] = smoothN[v * 3 + k] / l;
        }
      }
      for (let v = 0; v < n; v++) {
        for (let k = 0; k < 3; k++) warp[v * 3 + k] = clothSeated[thread[v][0] * 3 + k] - clothSeated[thread[v][1] * 3 + k];
      }
      for (let v = 0; v < total; v++) {
        const [i, j] = v < n ? [v, v] : pairs[v - n];
        const q = [0, 1, 2].map((k) => warp[i * 3 + k] + warp[j * 3 + k]);
        const d = q[0] * N[v * 3] + q[1] * N[v * 3 + 1] + q[2] * N[v * 3 + 2];
        for (let k = 0; k < 3; k++) q[k] -= d * N[v * 3 + k];
        const l = Math.hypot(...q) || 1;
        T[v * 4] = q[0] / l; T[v * 4 + 1] = q[1] / l; T[v * 4 + 2] = q[2] / l; T[v * 4 + 3] = 1;
      }
      for (const k of ['position', 'normal', 'tangent']) g.attributes[k].needsUpdate = true;
    },
  };
})();

// ------------------------------------------------------------------ the cut body
const COLOURS = {
  bone: '#e9dfc6', cartilage: '#bcd3dc', muscle: '#a8453a', organ: '#8a4a58', vessel: '#6d5a9c',
  brain: '#c9a3a6', lung: '#d79a94', 'brain fluid': '#9db8c8', 'belly fat': '#e2b04a',
  'loose tissue': '#d9b98c', fat: '#efcb6b', skin: '#d8a588',
};
const cut = (() => {
  const colour = new Map();
  const of = (l) => {
    if (!colour.has(l)) {
      const [name, layer] = l === FAT ? ['fat', 'fat'] : l === SKIN ? ['skin', 'skin'] : tissues[l];
      const q = new THREE.Color(COLOURS[name] ?? COLOURS[layer] ?? '#c98f7a'), hsl = q.getHSL({});
      if (l < SKIN && layer !== 'bone') q.setHSL(hsl.h, hsl.s, hsl.l * (0.93 + 0.14 * ((l * 0.618) % 1)));
      colour.set(l, q.convertLinearToSRGB().toArray().map((x) => Math.round(x * 255)));
    }
    return colour.get(l);
  };
  const buildSlice = (sizeArr, labelsArr, atVal, cellArr, shareArr, axisCoord) => {
    const [width, rows, step, w, h] = sizeArr;
    const data = new Uint8Array(width * rows * 4);
    for (let i = 0; i < width * rows; i++) {
      const l = labelsArr[i];
      if (l) { data.set(of(l), i * 4); data[i * 4 + 3] = 255; }
    }
    for (let round = 0; round < 3; round++) {
      const old = data.slice();
      for (let y = 1; y < rows - 1; y++) {
        for (let x = 1; x < width - 1; x++) {
          const i = (y * width + x) * 4;
          if (old[i] || old[i + 1]) continue;
          for (const j of [i - 4, i + 4, i - width * 4, i + width * 4]) {
            if (old[j] || old[j + 1]) { data[i] = old[j]; data[i + 1] = old[j + 1]; data[i + 2] = old[j + 2]; break; }
          }
        }
      }
    }
    const map = new THREE.DataTexture(data, width, rows);
    map.colorSpace = THREE.SRGBColorSpace;
    map.magFilter = THREE.LinearFilter;
    map.minFilter = THREE.LinearMipmapLinearFilter;
    map.generateMipmaps = true;
    map.anisotropy = 8;
    map.needsUpdate = true;

    const n = (w + 1) * (h + 1), P = new Float32Array(n * 3), N = new Float32Array(n * 3), uv = new Float32Array(n * 2), index = [];
    for (let j = 0; j <= h; j++) for (let i = 0; i <= w; i++) { uv[(j * (w + 1) + i) * 2] = (i * step) / width; uv[(j * (w + 1) + i) * 2 + 1] = (j * step) / rows; }
    for (let j = 0; j < h; j++) {
      for (let i = 0; i < w; i++) {
        let any = false;
        for (let y = Math.max(0, j * step - 1); y <= Math.min(rows - 1, (j + 1) * step) && !any; y++) {
          for (let x = Math.max(0, i * step - 1); x <= Math.min(width - 1, (i + 1) * step); x++) {
            if (labelsArr[y * width + x]) { any = true; break; }
          }
        }
        if (!any) continue;
        const a = j * (w + 1) + i;
        index.push(a, a + 1, a + w + 2, a, a + w + 2, a + w + 1);
      }
    }
    const g = new THREE.BufferGeometry();
    g.setIndex(index);
    g.setAttribute('position', new THREE.BufferAttribute(P, 3));
    g.setAttribute('normal', new THREE.BufferAttribute(N, 3));
    g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    const ix = Uint32Array.from(index);
    const m = new THREE.Mesh(g, new THREE.MeshPhysicalMaterial({ map, alphaTest: 0.5, roughness: 0.42, clearcoat: 0.35, clearcoatRoughness: 0.25, side: THREE.DoubleSide }));
    m.receiveShadow = true; m.frustumCulled = false; right.add(m);

    const keep = [];
    for (let t = 0; t < faces.length; t += 3) if ([0, 1, 2].every((k) => P0[faces[t + k] * 3 + axisCoord] <= atVal + 0.0015)) keep.push(faces[t], faces[t + 1], faces[t + 2]);
    const sg = new THREE.BufferGeometry();
    sg.setIndex(keep);
    sg.setAttribute('position', new THREE.BufferAttribute(skinAt, 3));
    sg.setAttribute('normal', new THREE.BufferAttribute(skinN, 3));
    const sm = new THREE.Mesh(sg, new THREE.MeshStandardMaterial({ color: 0x798490, roughness: 0.82, side: THREE.DoubleSide }));
    sm.castShadow = sm.receiveShadow = true; sm.frustumCulled = false; right.add(sm);
    return {
      setVisible(vis) { m.visible = sm.visible = vis; },
      update() {
        if (!m.visible) return;
        spread(cellArr, shareArr, nodeAt, P, false);
        normals(P, ix, N);
        g.attributes.position.needsUpdate = g.attributes.normal.needsUpdate = sg.attributes.position.needsUpdate = sg.attributes.normal.needsUpdate = true;
      },
    };
  };

  const cor = buildSlice(B.cutSize, B.cutLabels, B.cutAt[0], B.cutCell, B.cutShare, 2);
  const sag = B.sagSize ? buildSlice(B.sagSize, B.sagLabels, B.sagAt[0], B.sagCell, B.sagShare, 0) : null;
  let mode = query.get('cut') === 'sag' && sag ? 'sag' : 'cor';
  const syncMode = () => { cor.setVisible(mode !== 'sag'); sag?.setVisible(mode === 'sag'); };
  syncMode();
  return {
    setMode(next) { mode = next === 'sag' && sag ? 'sag' : 'cor'; syncMode(); },
    update() { cor.update(); sag?.update(); },
  };
})();

// ------------------------------------------------------------------ Photographic Post-Processing:
// Real Depth of Field (28-tap Vogel disc bokeh in linear HDR), subtle optical lens dispersion
// & highlight halation, ACES Filmic tone mapping, vignette, and organic 35mm film grain.
const post = (() => {
  const SSAA = 1.35;
  let rt = null, rtW = 0, rtH = 0;
  const quadScene = new THREE.Scene();
  const quadCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const uniforms = {
    tColor: { value: null },
    tDepth: { value: null },
    uResolution: { value: new THREE.Vector2(1280, 720) },
    uNear: { value: camera.near },
    uFar: { value: camera.far },
    uFocusDist: { value: 2.0 },
    uAperture: { value: 0.25 },
    uMaxBlur: { value: 9.0 },
    uGrainSeed: { value: 1.0 },
    uDofEnabled: { value: query.get('dof') === '0' ? 0.0 : 1.0 },
  };
  const mat = new THREE.ShaderMaterial({
    uniforms,
    depthTest: false,
    depthWrite: false,
    vertexShader: /* glsl */`
      varying vec2 vUv;
      void main() { vUv = uv; gl_Position = vec4( position.xy, 0.0, 1.0 ); }
    `,
    fragmentShader: /* glsl */`
      precision highp float;
      uniform sampler2D tColor;
      uniform sampler2D tDepth;
      uniform vec2 uResolution;
      uniform float uNear;
      uniform float uFar;
      uniform float uFocusDist;
      uniform float uAperture;
      uniform float uMaxBlur;
      uniform float uGrainSeed;
      uniform float uDofEnabled;
      varying vec2 vUv;

      float linearDepth( float d ) {
        float z = 2.0 * d - 1.0;
        return ( 2.0 * uNear * uFar ) / ( uFar + uNear - z * ( uFar - uNear ) );
      }

      float signedCoC( float viewZ ) {
        return clamp( ( viewZ - uFocusDist ) / max( 0.12, viewZ ) * uAperture, -1.0, 1.0 );
      }

      // ACES Filmic (Stephen Hill fit, matches Three.js ACESFilmicToneMapping)
      vec3 RRTAndODTFit( vec3 v ) {
        vec3 a = v * ( v + 0.0245786 ) - 0.000090537;
        vec3 b = v * ( 0.983729 * v + 0.4329510 ) + 0.238081;
        return a / b;
      }
      vec3 acesFilmic( vec3 color ) {
        const mat3 ACESInput = mat3(
          0.59719, 0.07600, 0.02840,
          0.35458, 0.90834, 0.13383,
          0.04823, 0.01566, 0.83777
        );
        const mat3 ACESOutput = mat3(
           1.60475, -0.10208, -0.00327,
          -0.53108,  1.10813, -0.07276,
          -0.07367, -0.00605,  1.07602
        );
        color *= 1.0 / 0.6;
        color = ACESInput * color;
        color = RRTAndODTFit( color );
        color = ACESOutput * color;
        return clamp( color, 0.0, 1.0 );
      }

      vec3 toSRGB( vec3 c ) {
        return mix( c * 12.92, 1.055 * pow( max( c, vec3(0.0) ), vec3( 1.0 / 2.4 ) ) - 0.055, step( vec3( 0.0031308 ), c ) );
      }

      float filmHash( vec2 p ) {
        vec3 p3 = fract( vec3( p.xyx ) * 0.1031 );
        p3 += dot( p3, p3.yzx + 33.33 );
        return fract( ( p3.x + p3.y ) * p3.z );
      }

      // Guard HalfFloatType FBO samples against fp16 +Inf overflow & silhouette NaN before DOF/ACES
      float safeChan( float x ) {
        if ( !( x >= 0.0 ) ) return 0.0;
        if ( !( x <= 65000.0 ) ) return 20.0;
        return x > 14.0 ? 14.0 + log( 1.0 + ( x - 14.0 ) ) : x;
      }
      vec3 safeSample( vec2 uv ) {
        vec3 c = texture2D( tColor, uv ).rgb;
        return vec3( safeChan( c.r ), safeChan( c.g ), safeChan( c.b ) );
      }

      void main() {
        vec2 texel = 1.0 / uResolution;
        vec2 fromCenter = vUv - 0.5;
        float r2 = dot( fromCenter, fromCenter );

        // 1. Subtle lateral optical lens chromatic dispersion & micro-softness (zero at center)
        vec2 caShift = fromCenter * ( 0.0014 * r2 );
        float centerD = linearDepth( texture2D( tDepth, vUv ).r );
        float centerCoC = signedCoC( centerD ) * uDofEnabled;
        // Minimum ~0.34 px photographic lens micro-softness so skin/hair never look clinically synthetic
        float radiusPx = max( 0.34, abs( centerCoC ) * uMaxBlur );

        vec3 acc = vec3( 0.0 );
        float wSum = 0.0;

        // Center tap with subtle R/B lateral lens dispersion
        vec3 c0;
        c0.r = safeSample( clamp( vUv + caShift, 0.001, 0.999 ) ).r;
        c0.g = safeSample( vUv ).g;
        c0.b = safeSample( clamp( vUv - caShift, 0.001, 0.999 ) ).b;
        acc += c0 * 1.25;
        wSum += 1.25;

        // 2. 28-tap Vogel golden-angle spiral bokeh disc in linear HDR space
        const int TAPS = 28;
        const float GOLDEN = 2.39996323;
        float jitterAng = filmHash( floor( vUv * uResolution ) ) * 6.2831853;
        for ( int i = 0; i < TAPS; i++ ) {
          float fi = ( float( i ) + 0.5 ) / float( TAPS );
          float rad = sqrt( fi );
          float ang = float( i ) * GOLDEN + jitterAng;
          vec2 offset = vec2( cos( ang ), sin( ang ) ) * ( rad * radiusPx ) * texel;
          vec2 sUv = clamp( vUv + offset, 0.001, 0.999 );

          float sDepth = linearDepth( texture2D( tDepth, sUv ).r );
          float sCoC = signedCoC( sDepth ) * uDofEnabled;
          float sBlur = max( 0.34, abs( sCoC ) * uMaxBlur );

          // Prevent sharp foreground edges (lashes/hair) from bleeding onto out-of-focus backdrop
          float bgAllow = sDepth >= centerD - 0.015 ? smoothstep( rad * radiusPx * 0.65, rad * radiusPx * 1.15 + 0.5, sBlur + 0.35 ) : 1.0;
          float fgAllow = sDepth < centerD - 0.015 ? smoothstep( rad * radiusPx * 0.7, rad * radiusPx * 1.2 + 0.4, sBlur ) : 1.0;
          float w = max( 0.06, bgAllow * fgAllow );

          vec3 sCol = safeSample( sUv );
          // Subtle bokeh highlight energy preservation
          float lum = dot( sCol, vec3( 0.2126, 0.7152, 0.0722 ) );
          w *= 1.0 + 0.20 * smoothstep( 0.8, 2.8, lum ) * abs( sCoC );
          acc += sCol * w;
          wSum += w;
        }
        vec3 hdr = acc / wSum;

        // 3. Smooth radially-weighted photographic highlight halation (clamped so catchlights glow softly without star dots)
        vec3 glow = vec3( 0.0 );
        for ( int k = 0; k < 12; k++ ) {
          float fk = ( float( k ) + 0.5 ) / 12.0;
          float a = float( k ) * GOLDEN;
          float rTap = mix( 1.5, 4.2, sqrt( fk ) );
          vec2 gUv = clamp( vUv + vec2( cos( a ), sin( a ) ) * texel * rTap, 0.001, 0.999 );
          vec3 gc = min( safeSample( gUv ), vec3( 4.5 ) );
          glow += max( vec3( 0.0 ), gc - vec3( 1.05 ) ) * ( 1.15 - 0.55 * fk );
        }
        hdr += ( glow / 12.0 ) * vec3( 0.048, 0.036, 0.028 );

        // 4. Subtle natural optical vignette
        hdr *= 1.0 - 0.34 * r2;

        // 5. ACES Filmic tone mapping -> sRGB
        vec3 srgb = toSRGB( acesFilmic( hdr ) );

        // 6. Fine organic 35mm photographic film grain (midtone-weighted silver-halide response)
        vec2 grainCoord = floor( vUv * uResolution * 0.92 ) + vec2( uGrainSeed * 71.7, uGrainSeed * 37.3 );
        float g1 = filmHash( grainCoord );
        float g2 = filmHash( grainCoord + vec2( 19.1, 47.7 ) );
        // Triangular distribution centered at 0
        float grain = ( g1 + g2 - 1.0 );
        float luma = dot( srgb, vec3( 0.299, 0.587, 0.114 ) );
        float grainMask = ( 0.32 + 0.68 * smoothstep( 0.02, 0.22, luma ) ) * ( 1.0 - 0.55 * smoothstep( 0.78, 1.0, luma ) );
        srgb += vec3( grain * 1.03, grain * 0.99, grain * 0.96 ) * ( 0.0155 * grainMask );

        gl_FragColor = vec4( clamp( srgb, 0.0, 1.0 ), 1.0 );
      }
    `,
  });
  quadScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), mat));

  return {
    render(outW, outH, focusDist, camDist, t) {
      const targetW = Math.max(2, Math.round(outW * SSAA));
      const targetH = Math.max(2, Math.round(outH * SSAA));
      if (!rt || rtW !== targetW || rtH !== targetH) {
        rt?.dispose();
        const depthTexture = new THREE.DepthTexture(targetW, targetH);
        depthTexture.type = THREE.UnsignedIntType;
        rt = new THREE.WebGLRenderTarget(targetW, targetH, {
          type: THREE.HalfFloatType,
          minFilter: THREE.LinearFilter,
          magFilter: THREE.LinearFilter,
          depthTexture,
        });
        rtW = targetW; rtH = targetH;
      }
      renderer.setRenderTarget(rt);
      renderer.render(scene, camera);
      renderer.setRenderTarget(null);

      uniforms.tColor.value = rt.texture;
      uniforms.tDepth.value = rt.depthTexture;
      uniforms.uResolution.value.set(outW, outH);
      uniforms.uNear.value = camera.near;
      uniforms.uFar.value = camera.far;
      uniforms.uFocusDist.value = focusDist;
      // Portrait DOF strength scales naturally with proximity: pronounced bokeh on close-ups, subtle in wide full-body view
      const closeFactor = 1.0 - smooth(1.6, 4.6, camDist);
      uniforms.uAperture.value = 0.22 + 1.05 * closeFactor;
      uniforms.uMaxBlur.value = (8.5 + 3.0 * closeFactor) * (outH / 720);
      uniforms.uGrainSeed.value = 1.0 + Math.floor((t * 24) % 997) * 0.013;
      renderer.render(quadScene, quadCam);
    },
  };
})();

// ------------------------------------------------------------------
const dressed = (t) => activeDress === 'bikini' || activeDress === 'fitted' || (cloth && (t - start) * fps <= Math.floor(cloth.x.length / clothN / 3) - 1);
const W = new THREE.Matrix4(), END = B.end[0], view = query.get('view');
if (view) {
  const [x, y, z, ax, ay, az, f] = view.split(',').map(Number);
  camera.position.set(x, y, z); camera.lookAt(ax, ay, az); camera.fov = f;
}

const lift = (() => {
  const soles = [];
  for (let v = 0; v < P0.length / 3; v++) if (P0[v * 3 + 1] < 0.09) soles.push(v);
  const sink = [], R = 30, n = Math.ceil(END * R) + 1;
  for (let f = 0; f < n; f++) {
    blend(B.keys, nb * 12, B.keyRate[0], f / R, M);
    let y = 0;
    for (const v of soles) {
      let h = 0;
      for (let q = v * 4; q < v * 4 + 4; q++) {
        const w = B.skinWeight[q], m = B.skinBone[q] * 12 + 4;
        if (w) h += w * (M[m] * P0[v * 3] + M[m + 1] * P0[v * 3 + 1] + M[m + 2] * P0[v * 3 + 2] + M[m + 3]);
      }
      y = Math.max(y, -h);
    }
    sink.push(y);
  }
  const near = (a, f, w, go) => {
    const out = [];
    for (let k = -w; k <= w; k++) out.push(a[Math.min(n - 1, Math.max(0, f + k))]);
    return go(out);
  };
  const most = sink.map((_, f) => near(sink, f, 3, (x) => Math.max(...x)));
  const even = most.map((_, f) => near(most, f, 3, (x) => x.reduce((a, b) => a + b) / x.length));
  return Object.assign((t) => {
    const x = Math.min(n - 1.001, Math.max(0, t * R)), f = Math.floor(x);
    return even[f] + (even[f + 1] - even[f]) * (x - f);
  }, { sink, even });
})();

// Precompute rest head/neck/eye pivots and indices for subtle head tilt & 3D binocular gaze tracking
const headBoneIdx = rig.names.indexOf('Bip01_Head');
const neckBoneIdx = rig.names.indexOf('Bip01_Neck');
const leftEyeBoneIdx = rig.names.indexOf('left_eye');
const rightEyeBoneIdx = rig.names.indexOf('right_eye');
const headRestPivot = new THREE.Vector3(...c.rest.joints[rig.joints.indexOf('head')]);
const neckRestPivot = new THREE.Vector3(...c.rest.joints[rig.joints.indexOf('neck')]);
const eyeRestL = new THREE.Vector3(...c.rest.joints[rig.joints.indexOf('left_eye')]);
const eyeRestR = new THREE.Vector3(...c.rest.joints[rig.joints.indexOf('right_eye')]);

const _mBone = new THREE.Matrix4(), _mTilt = new THREE.Matrix4(), _mT1 = new THREE.Matrix4(), _mT2 = new THREE.Matrix4();
const _mHead = new THREE.Matrix4(), _mHeadInv = new THREE.Matrix4(), _mLeftInv = new THREE.Matrix4();
const _qTiltFull = new THREE.Quaternion(), _qTiltNeck = new THREE.Quaternion(), _qGaze = new THREE.Quaternion();
const _eTilt = new THREE.Euler(), _eGaze = new THREE.Euler();
const _vTarget = new THREE.Vector3(), _vDir = new THREE.Vector3(), _vEyeWorld = new THREE.Vector3();

function readM(slot, mat) {
  const m = slot * 12;
  return mat.set(M[m], M[m + 1], M[m + 2], M[m + 3], M[m + 4], M[m + 5], M[m + 6], M[m + 7], M[m + 8], M[m + 9], M[m + 10], M[m + 11], 0, 0, 0, 1);
}
function writeM(slot, mat) {
  const m = slot * 12, e = mat.elements;
  M[m] = e[0]; M[m + 1] = e[4]; M[m + 2] = e[8]; M[m + 3] = e[12];
  M[m + 4] = e[1]; M[m + 5] = e[5]; M[m + 6] = e[9]; M[m + 7] = e[13];
  M[m + 8] = e[2]; M[m + 9] = e[6]; M[m + 10] = e[10]; M[m + 11] = e[14];
}

const flesh = query.get('flesh') === '0' ? null : await dancerFlesh(people, c, B.clothRest);
function pose(t, expressive = true) {
  left.position.y = right.position.y = lift(t);
  blend(B.keys, nb * 12, B.keyRate[0], t, M);

  const expr = face ? danceExpressionAt(t) : null;

  // 1. Musical expressive head poise & chin framing applied coherently to M before skinning
  const tiltRoll = expr ? expr.headRoll : (-0.066 + 0.012 * Math.sin(t * 0.9));
  const tiltPitch = expr ? expr.headPitch : (-0.022 + 0.010 * Math.cos(t * 0.7));
  const tiltYaw = expr ? expr.headYaw : -0.025;
  _qTiltFull.setFromEuler(_eTilt.set(tiltPitch, tiltYaw, tiltRoll, 'YXZ'));
  _qTiltNeck.slerpQuaternions(_qGaze.identity(), _qTiltFull, 0.38);

  if (neckBoneIdx >= 0) {
    const slot = first + neckBoneIdx;
    readM(slot, _mBone);
    _mTilt.compose(neckRestPivot, _qTiltNeck, _vDir.set(1, 1, 1)).multiply(_mT1.makeTranslation(-neckRestPivot.x, -neckRestPivot.y, -neckRestPivot.z));
    _mBone.multiply(_mTilt);
    writeM(slot, _mBone);
  }
  for (const idx of [headBoneIdx, leftEyeBoneIdx, rightEyeBoneIdx]) {
    if (idx < 0) continue;
    const slot = first + idx;
    readM(slot, _mBone);
    _mTilt.compose(headRestPivot, _qTiltFull, _vDir.set(1, 1, 1)).multiply(_mT1.makeTranslation(-headRestPivot.x, -headRestPivot.y, -headRestPivot.z));
    _mBone.multiply(_mTilt);
    writeM(slot, _mBone);
  }

  const w = innerWidth, h = innerHeight;
  if (canvas.width !== w * renderer.getPixelRatio() || canvas.height !== h * renderer.getPixelRatio()) {
    renderer.setSize(w, h, false);
  }
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld(true);
  backdropUniforms.uInvProj.value.copy(camera.projectionMatrixInverse);
  backdropUniforms.uCamWorldMat.value.copy(camera.matrixWorld);

  // 2. Coherent 3D binocular gaze: alternates between direct warm camera eye contact (`expr.eyeContact`)
  //    and bashful downward-aside shy glances (`expr.shyYaw`, `expr.shyPitch`), both converged in 3D
  //    so the two eyes stay 100% conjugate without cross-eye or wall-eye divergence.
  left.updateMatrixWorld(true);
  readM(first + headBoneIdx, _mHead);
  _mHeadInv.copy(_mHead).invert();
  _mLeftInv.copy(left.matrixWorld).invert();
  _vTarget.copy(camera.position).add(_vDir.set(0.020, 0.022, 0)).applyMatrix4(_mLeftInv).applyMatrix4(_mHeadInv);
  const frontCos = _vTarget.z / Math.max(0.25, _vTarget.length());
  const frontWeight = smooth(0.08, 0.52, frontCos);
  const contactWeight = frontWeight * (expr ? expr.eyeContact : 1.0);
  const midDirX = _vTarget.x * 0.78;
  const targetDepth = Math.max(0.42, _vTarget.z);
  const sacYaw = expr ? expr.saccadeYaw : (0.042 * Math.sin(t * 0.85 + 0.4));
  const sacPitch = expr ? expr.saccadePitch : 0.014;
  const shyDist = 1.45;
  const shyYaw = expr ? expr.shyYaw : 0;
  const shyPitch = expr ? expr.shyPitch : 0;
  const shyTx = shyDist * Math.sin(shyYaw);
  const shyTyOff = shyDist * Math.sin(shyPitch);
  const shyTz = Math.max(0.55, shyDist * Math.cos(shyYaw) * Math.cos(shyPitch));

  const solveEyeAngles = (eyeC) => {
    const dxCam = midDirX - eyeC.x;
    const dyCam = (_vTarget.y - eyeC.y) * 0.82;
    const camYaw = Math.atan2(dxCam, targetDepth) + sacYaw;
    const camPitch = Math.atan2(dyCam, Math.hypot(dxCam, targetDepth)) + sacPitch;

    const dxShy = shyTx - eyeC.x;
    const dyShy = shyTyOff;
    const avertedYaw = Math.atan2(dxShy, shyTz);
    const avertedPitch = Math.atan2(dyShy, Math.hypot(dxShy, shyTz));

    return {
      yaw: THREE.MathUtils.clamp(avertedYaw + (camYaw - avertedYaw) * contactWeight, -0.30, 0.30),
      pitch: THREE.MathUtils.clamp(avertedPitch + (camPitch - avertedPitch) * contactWeight, -0.24, 0.075),
    };
  };

  const gazeL = solveEyeAngles(eyeRestL);
  const gazeR = solveEyeAngles(eyeRestR);
  const meanGazePitch = 0.5 * (gazeL.pitch + gazeR.pitch);

  // 3. Apply anatomical FACS facial expression + lid-gaze tracking in rest space before skinning
  if (face && expressive) {
    face.apply({ ...expr, gazePitch: meanGazePitch }, skinExpr);
  }

  carry(B.nodeRest, B.nodeBone, B.nodeWeight, B.nodePer[0], 0, nodeAt);
  if (tissue) {
    blend(tissue.x, nodes * 3, fps, t, off);
    for (let i = 0; i < off.length; i++) nodeAt[i] += off[i];
  }
  carry(face ? skinExpr : B.skinRest, B.skinBone, B.skinWeight, 4, 0, skinAt);
  if (tissue) spread(B.skinCell, B.skinShare, off, skinAt, true);
  flesh?.add(M, first, skinAt);
  if (cloth) blend(cloth.x, clothN * 3, fps, t, clothAt); else clothAt.set(B.clothRest);

  // 4. Natural asymmetrical shoulder poise: relax her left clavicle/shoulder ~10.2 mm lower
  //    in exact lockstep across skinAt & clothAt, tapering out cleanly before the upper arm (rx < 0.25)
  //    so wrists, fingers, and fingerNails stay 100% aligned with the skeleton!
  const shY = c.rest.joints[rig.joints.indexOf('left_arm')][1];
  const shLo = shY - 0.255, shMid = shY - 0.095, shHi0 = shY + 0.035, shHi1 = shY + 0.105;
  for (let v = 0; v < P0.length / 3; v++) {
    const rx = P0[v * 3], ry = P0[v * 3 + 1];
    if (rx > 0.025 && rx < 0.26 && ry > shLo && ry < shHi1) {
      const shMask = smooth(0.025, 0.115, rx) * (1 - smooth(0.180, 0.255, rx))
        * smooth(shLo, shMid, ry) * (1 - smooth(shHi0, shHi1, ry));
      skinAt[v * 3 + 1] -= 0.0102 * shMask;
    }
  }
  for (let v = 0; v < clothN; v++) {
    const rx = B.clothRest[v * 3], ry = B.clothRest[v * 3 + 1];
    if (rx > 0.025 && rx < 0.26 && ry > shLo && ry < shHi1) {
      const shMask = smooth(0.025, 0.115, rx) * (1 - smooth(0.180, 0.255, rx))
        * smooth(shLo, shMid, ry) * (1 - smooth(shHi0, shHi1, ry));
      clothAt[v * 3 + 1] -= 0.0102 * shMask;
    }
  }
  normals(skinAt, faces, skinN);

  bones.forEach((b, i) => {
    readM(first + i, W);
    if (i === leftEyeBoneIdx || i === rightEyeBoneIdx) {
      const eyeC = i === leftEyeBoneIdx ? eyeRestL : eyeRestR;
      const { yaw, pitch } = i === leftEyeBoneIdx ? gazeL : gazeR;
      _qGaze.setFromEuler(_eGaze.set(-pitch, yaw, 0, 'YXZ'));
      _mT1.compose(eyeC, _qGaze, _vDir.set(1, 1, 1)).multiply(_mT2.makeTranslation(-eyeC.x, -eyeC.y, -eyeC.z));
      W.copy(_mHead).multiply(_mT1);
    }
    b.matrixWorld.multiplyMatrices(W, bind[i]).premultiply(left.matrixWorld);
  });
}
const hair = query.get('hairmotion') === '0' ? null : dancerHair(people, c, scene, {
  pose: (tSub) => pose(tSub, false), over: [B.clothRest],
  skin: (out) => { const { x, y, z } = left.position; for (let i = 0; i < skinAt.length; i += 3) { out[i] = skinAt[i] + x; out[i + 1] = skinAt[i + 1] + y; out[i + 2] = skinAt[i + 2] + z; } },
});

const pelvisBoneIdx = rig.names.indexOf('Bip01_Pelvis');
const _shotCam = new THREE.Vector3(), _shotTarget = new THREE.Vector3(), _liveTarget = new THREE.Vector3();
let activeOnly = query.get('only'); // 'cut' | 'body' | null
let activeApart = APART;
let activeDress = query.get('dress') ?? 'satin'; // 'satin' | 'sheer' | 'fitted' | 'bikini'
let hasCustomShotCam = false;
let shotTrackHip = 0;

function applyDressAndLayout() {
  const isBikini = activeDress === 'bikini';
  const isFitted = activeDress === 'fitted';
  const isSheer = activeDress === 'sheer';
  satin.mesh.visible = !isFitted && !isBikini;
  satin.mesh.material.transparent = isSheer;
  satin.mesh.material.opacity = isSheer ? 0.24 : 1.0;
  satin.mesh.material.depthWrite = !isSheer;
  satin.mesh.castShadow = !isSheer && !isFitted && !isBikini;
  satin.mesh.material.needsUpdate = true;
  bikini.setVisible(isBikini);

  for (const g of garmentEntries) {
    if (isBikini) {
      g.mesh.visible = false;
    } else if (isFitted || isSheer) {
      g.mesh.visible = true;
      g.mat.color.setHex(0x3a2624);
      g.mat.roughness = 0.34;
      g.mat.metalness = 0.14;
      g.mat.clearcoat = 0.26;
      g.mat.clearcoatRoughness = 0.30;
    } else {
      g.mesh.visible = !g.isTop;
      g.mat.color.setHex(0xf1efec);
      g.mat.roughness = 0.80;
      g.mat.metalness = 0.0;
      g.mat.clearcoat = 0.0;
    }
    g.mat.needsUpdate = true;
  }

  if (activeOnly === 'body') {
    left.position.x = 0;
    right.visible = false;
  } else if (activeOnly === 'cut') {
    right.position.x = 0;
    right.visible = true;
  } else {
    left.position.x = -activeApart;
    right.position.x = activeApart;
    right.visible = true;
  }
}
applyDressAndLayout();

function setShot(opts = {}) {
  if ('dress' in opts) activeDress = opts.dress ?? 'satin';
  if ('only' in opts) activeOnly = opts.only ?? null;
  if ('apart' in opts) activeApart = opts.apart ?? APART;
  if ('cut' in opts) cut.setMode(opts.cut);
  const prevX = left.position.x;
  applyDressAndLayout();
  if (Math.abs(left.position.x - prevX) > 1e-5) hair?.invalidate?.();
  if (opts.cam && opts.target) {
    hasCustomShotCam = true;
    _shotCam.set(...opts.cam);
    _shotTarget.set(...opts.target);
    shotTrackHip = opts.trackHip ?? 0;
    if (opts.fov) camera.fov = opts.fov;
    camera.position.copy(_shotCam);
    camera.lookAt(_shotTarget);
  } else {
    hasCustomShotCam = false;
    shotTrackHip = 0;
  }
}

function show(t) {
  hair?.to(t);
  pose(t);

  if (hasCustomShotCam) {
    let hx = 0, hz = 0;
    if (shotTrackHip && pelvisBoneIdx >= 0) {
      const pm = (first + pelvisBoneIdx) * 12;
      hx = M[pm + 3] * shotTrackHip;
      hz = M[pm + 11] * shotTrackHip * 0.5;
    }
    camera.position.set(_shotCam.x + hx, _shotCam.y, _shotCam.z + hz);
    _liveTarget.set(_shotTarget.x + hx, _shotTarget.y, _shotTarget.z + hz);
    camera.lookAt(_liveTarget);
    camera.updateMatrixWorld(true);
    backdropUniforms.uCamWorldMat.value.copy(camera.matrixWorld);
  }

  // Smoothly illuminate rear/3-4-rear close-ups when camera views from z < 0.15
  const rearW = smooth(0.15, -0.75, camera.position.z);
  rearKey.intensity = 2.25 * rearW;
  rearFill.intensity = 0.55 * rearW;

  // Exact world distance from camera to the active focal point for true optical DOF focus
  _vEyeWorld.copy(eyeRestR).applyMatrix4(_mHead).applyMatrix4(left.matrixWorld);
  const dR = camera.position.distanceTo(_vEyeWorld);
  _vEyeWorld.copy(eyeRestL).applyMatrix4(_mHead).applyMatrix4(left.matrixWorld);
  const dL = camera.position.distanceTo(_vEyeWorld);
  const eyeDist = Math.min(dL, dR);
  const centerDist = camera.position.distanceTo(_vDir.set(0, 1.1, 0));
  const focusDist = hasCustomShotCam
    ? camera.position.distanceTo(_liveTarget)
    : activeOnly === 'cut'
      ? camera.position.distanceTo(right.position)
      : (eyeDist < 3.6 ? eyeDist : Math.min(eyeDist, centerDist));
  const dofCamDist = hasCustomShotCam ? Math.max(2.3, focusDist) : eyeDist;

  left.visible = activeOnly !== 'cut' && dressed(t);
  if (hair) hair.group.visible = left.visible;
  for (const p of parts) p.update();
  bikini.update(skinAt, skinN);
  satin.update();
  cut.update();
  right.rotation.y = -spin(t);

  post.render(canvas.width, canvas.height, focusDist, dofCamDist, t);
}

status.textContent = '';
window.dance = { hair, flesh, face, lift, show, setShot, END, scene, camera, satin, bikini, cut, parts, c, B };
const fixed = query.get('t');
if (query.get('turn')) right.rotation.y = left.rotation.y = +query.get('turn');
if (fixed !== null) {
  show(+fixed);
  requestAnimationFrame(() => { show(+fixed); document.title = 'ready'; });
} else {
  const t0 = performance.now();
  (function loop() { show(((performance.now() - t0) / 1000) % END); requestAnimationFrame(loop); })();
}
