// Pictures of the anatomy: one mesh for all tissues, of which any layers can be shown, and the face of a cut through the body.
import * as THREE from 'three';
import { CHANNELS, SPLIT, channelOf, strandAt } from './muscleForce.js';
import { FAT, SKIN, section, underDermis } from './section.js';

export const LAYERS = { fat: 'Fat under the skin', muscles: 'Muscles', bones: 'Bones and cartilage', organs: 'Organs', filling: 'Fat inside the body' };
const COLOURS = {
  bone: '#e4d9bd', teeth: '#f1ece0', cartilage: '#c3cfcb', muscle: '#a9483d', 'calf tendon': '#e6dcc6', 'iliotibial tract': '#ddd0b8', brain: '#cfa79c', 'spinal cord': '#dcc7a2', eye: '#e9e6df', heart: '#8e2a2a', lung: '#c98f8a', liver: '#6f2f26',
  stomach: '#c78d76', 'small bowel': '#d59f86', 'large bowel': '#b98a72', kidney: '#7b352c', spleen: '#5d2a38', pancreas: '#d3ad74', gallbladder: '#6e7f3c', bladder: '#d8bb95', uterus: '#bf6f6a', ovary: '#d9c0b0', 'uterine tube': '#c98078', adrenal: '#c69a4c',
  thymus: '#d2a79c', gullet: '#b9776a', windpipe: '#c9d0cb', 'bronchial tree': '#c9d0cb', tongue: '#b0605a', prostate: '#b07a68', 'great vessels': '#8a2f45', 'brain fluid': '#aebfcb', 'loose tissue': '#dfcfa0', 'belly fat': '#e8cb74', 'breast tissue': '#e2b9a2', fat: '#efd488', skin: '#c99a7c',
};
const layerOf = (t) => (t.layer === 'muscle' ? 'muscles' : t.layer === 'bone' || t.layer === 'cartilage' ? 'bones' : t.name === 'belly fat' || t.name === 'loose tissue' || t.name === 'breast tissue' ? 'filling' : t.layer === 'outside' ? null : 'organs');

/** Colour of every tissue, neighbours a little apart; linear RGB. */
export function tissueColours(anatomy) {
  return anatomy.tissues.map((t, i) => {
    const c = new THREE.Color(COLOURS[t.name] ?? COLOURS[t.layer] ?? '#b08070'), h = Math.sin(i * 12.9898) * 43758.5453, k = h - Math.floor(h);
    return t.layer === 'muscle' && !COLOURS[t.name] ? c.offsetHSL(0.008 * (k - 0.5), 0.1 * (k - 0.5), 0.05 * (((i * 7) % 5) / 4 - 0.5)) : c;
  });
}
export const FAT_COLOUR = new THREE.Color(COLOURS.fat), SKIN_COLOUR = new THREE.Color(COLOURS.skin);

/** Every tissue as a closed surface with vertices of its own, so that each has its own colour and shading. Once per template. */
function shells(a) {
  if (a.shells) return a.shells;
  const T = a.tissues.length, of = Array.from({ length: T }, () => []); // [triangle, turned over, tissue on the other side]
  a.pairs.forEach(([p, q, from, n]) => { if (p) of[p].push([from, n, 0, q]); if (q) of[q].push([from, n, 1, p]); });
  const source = [], blocks = [], index = [], last = new Int32Array(a.count).fill(-1);
  for (let t = 1; t < T; t++) {
    const start = source.length;
    for (const [from, n, over, other] of of[t]) {
      const first = index.length;
      for (let i = from; i < from + n; i++) for (const k of over ? [0, 2, 1] : [0, 1, 2]) { const v = a.index[i * 3 + k]; if (last[v] < start) { last[v] = source.length; source.push(v); } index.push(last[v]); }
      blocks.push({ tissue: t, other, from: first, count: n * 3 });
    }
  }
  return (a.shells = { source: Uint32Array.from(source), index: Uint32Array.from(index), blocks });
}

/** Coordinates along and across the fibres of each muscle (metres, from its middle), and how far a point is into the tendon. */
function fibres(a, inside, { source, blocks, index }) {
  const out = new Float32Array(source.length * 4), P = inside.positions, tissueAt = new Int16Array(source.length).fill(-1);
  for (const b of blocks) for (let i = b.from; i < b.from + b.count; i++) tissueAt[index[i]] = b.tissue;
  const groups = new Map(); tissueAt.forEach((t, i) => { if (a.tissues[t]?.layer !== 'muscle') return; const k = t * 2 + (P[source[i] * 3] > 0 ? 1 : 0); if (!groups.has(k)) groups.set(k, []); groups.get(k).push(i); });
  for (const list of groups.values()) {
    const c = [0, 0, 0], C = [0, 0, 0, 0, 0, 0]; for (const i of list) for (let k = 0; k < 3; k++) c[k] += P[source[i] * 3 + k] / list.length;
    for (const i of list) { const x = P[source[i] * 3] - c[0], y = P[source[i] * 3 + 1] - c[1], z = P[source[i] * 3 + 2] - c[2]; C[0] += x * x; C[1] += x * y; C[2] += x * z; C[3] += y * y; C[4] += y * z; C[5] += z * z; }
    let e = new THREE.Vector3(0.1, 1, 0.1); for (let i = 0; i < 30; i++) e = new THREE.Vector3(C[0] * e.x + C[1] * e.y + C[2] * e.z, C[1] * e.x + C[3] * e.y + C[4] * e.z, C[2] * e.x + C[4] * e.y + C[5] * e.z).normalize();
    const f = new THREE.Vector3(1, 0, 0).cross(e).normalize(), g = e.clone().cross(f), d = new THREE.Vector3(); let long = 0, wide = 0;
    for (const i of list) { d.set(P[source[i] * 3] - c[0], P[source[i] * 3 + 1] - c[1], P[source[i] * 3 + 2] - c[2]); long = Math.max(long, Math.abs(d.dot(e))); wide += (d.dot(f) ** 2 + d.dot(g) ** 2) / list.length; }
    const slim = long / Math.sqrt(wide * 2 + 1e-9); // only long muscles end in a tendon that shows
    for (const i of list) { d.set(P[source[i] * 3] - c[0], P[source[i] * 3 + 1] - c[1], P[source[i] * 3 + 2] - c[2]); const s = Math.abs(d.dot(e)) / long; out[i * 4] = d.dot(e); out[i * 4 + 1] = d.dot(f); out[i * 4 + 2] = d.dot(g); out[i * 4 + 3] = slim > 4 ? THREE.MathUtils.smoothstep(s, 0.78, 0.97) : 0; }
  }
  return out;
}

const NOISE = `
float hash31(vec3 p) { p = fract(p * 0.1031); p += dot(p, p.zyx + 31.32); return fract((p.x + p.y) * p.z); }
float grain3(vec3 p) { vec3 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(hash31(i), hash31(i + vec3(1,0,0)), f.x), mix(hash31(i + vec3(0,1,0)), hash31(i + vec3(1,1,0)), f.x), f.y), mix(mix(hash31(i + vec3(0,0,1)), hash31(i + vec3(1,0,1)), f.x), mix(hash31(i + vec3(0,1,1)), hash31(i + vec3(1,1,1)), f.x), f.y), f.z); }`;
/** Colours of a muscle at work, linear RGB, by the share of its strength in use: dark at rest, red, orange, yellow from 60 % on. */
export const EFFORT_COLOURS = [[0, [0.075, 0.017, 0.014]], [0.06, [0.17, 0.026, 0.014]], [0.18, [0.55, 0.062, 0.012]], [0.35, [0.95, 0.2, 0.012]], [0.6, [1, 0.56, 0.05]]];
export function effortColour(e, out = [0, 0, 0]) {
  let i = 0; while (i < EFFORT_COLOURS.length - 2 && EFFORT_COLOURS[i + 1][0] < e) i++;
  const [a, p] = EFFORT_COLOURS[i], [b, q] = EFFORT_COLOURS[i + 1], u = Math.min(1, Math.max(0, (e - a) / (b - a))); for (let k = 0; k < 3; k++) out[k] = p[k] + (q[k] - p[k]) * u; return out;
}
const glsl = (c) => `vec3(${c.map((x) => x.toFixed(4)).join(', ')})`;
const RAMP = `vec3 effortColour(float e) { vec3 c = ${glsl(EFFORT_COLOURS[0][1])}; ${EFFORT_COLOURS.slice(1).map(([b, q], i) => `c = mix(c, ${glsl(q)}, clamp((e - ${EFFORT_COLOURS[i][0].toFixed(3)}) / ${(b - EFFORT_COLOURS[i][0]).toFixed(3)}, 0.0, 1.0));`).join(' ')} return c; }`;

/**
 * Moist tissue; along the fibres of muscles run fine bundles, and their ends pale into tendon. With `glow` above 0 muscles take the colour
 * of their effort instead of their own.
 */
function tissueMaterial(work) {
  const m = new THREE.MeshPhysicalMaterial({ vertexColors: true, roughness: 0.55, clearcoat: 0.22, clearcoatRoughness: 0.4, side: THREE.DoubleSide });
  m.onBeforeCompile = (s) => {
    Object.assign(s.uniforms, work);
    s.vertexShader = s.vertexShader
      .replace('#include <common>', '#include <common>\nattribute vec4 fibre; attribute float trauma; attribute vec3 strand; uniform highp sampler2D effortMap; varying vec4 vFibre; varying float vTrauma; varying float vEffort;')
      .replace('#include <begin_vertex>', `#include <begin_vertex>
        vFibre = fibre; vTrauma = trauma;
        vEffort = strand.x < 0.0 ? 0.0 : mix(texelFetch(effortMap, ivec2(int(strand.x + 0.5), 0), 0).r, texelFetch(effortMap, ivec2(int(strand.y + 0.5), 0), 0).r, strand.z);`);
    s.fragmentShader = s.fragmentShader
      .replace('#include <common>', `#include <common>\nvarying vec4 vFibre; varying float vTrauma; varying float vEffort; uniform float glow; float ember = 0.0; vec3 heat = vec3(0.0);${NOISE}${RAMP}`)
      .replace('#include <color_fragment>', `#include <color_fragment>
        if (dot(vFibre.yz, vFibre.yz) > 0.0) {
          float detail = 1.0 - smoothstep(0.0004, 0.0016, max(fwidth(vFibre.y), fwidth(vFibre.z)));
          heat = effortColour(vEffort); diffuseColor.rgb = mix(diffuseColor.rgb, heat, glow);
          float g = grain3(vec3(vFibre.x * 9.0, vFibre.yz * 420.0)) * 0.6 + grain3(vec3(vFibre.x * 16.0, vFibre.yz * 1100.0)) * 0.4;
          diffuseColor.rgb = mix(diffuseColor.rgb * mix(1.0, 0.72 + 0.56 * g, detail), vec3(0.72, 0.62, 0.48) * (0.85 + 0.3 * g), vFibre.w * 0.85 * (1.0 - clamp(vTrauma, 0.0, 0.92)));
          ember = glow * smoothstep(0.03, 0.5, vEffort) * (1.0 - vFibre.w) * mix(1.0, 0.7 + 0.6 * g, detail);
        }`)
      .replace('#include <emissivemap_fragment>', '#include <emissivemap_fragment>\ntotalEmissiveRadiance += heat * ember * 0.55;');
  };
  return m;
}

/**
 * The anatomy as an object for the character's frame. `move`: rigAnatomy(...). `show(layers)` takes the names of LAYERS; surfaces between
 * two shown tissues are left out, since nothing can be seen of them.
 */
export function createAnatomyView(people, inside, move) {
  const { anatomy: a } = inside, shell = shells(a), { source, index, blocks } = shell, group = new THREE.Group(), n = source.length, colours = tissueColours(a), layers = a.tissues.map(layerOf);
  const take = (from, size, Type) => { const out = new Type(n * size); for (let i = 0; i < n; i++) for (let k = 0; k < size; k++) out[i * size + k] = from[source[i] * size + k]; return out; };
  const g = new THREE.BufferGeometry(), colour = new Uint8Array(n * 3), linear = (x) => Math.round(255 * Math.min(1, x)); // vertex colours are linear
  for (const b of blocks) { const c = colours[b.tissue]; for (let i = b.from; i < b.from + b.count; i++) { const v = index[i] * 3; colour[v] = linear(c.r); colour[v + 1] = linear(c.g); colour[v + 2] = linear(c.b); } }
  const baseColour = colour.slice();
  const fibreData = fibres(a, inside, shell);
  const traumaArr = new Float32Array(n);
  const colorAttr = new THREE.BufferAttribute(colour, 3, true);
  const traumaAttr = new THREE.BufferAttribute(traumaArr, 1);
  g.setAttribute('position', new THREE.BufferAttribute(take(inside.positions, 3, Float32Array), 3));
  g.setAttribute('color', colorAttr); g.setAttribute('fibre', new THREE.BufferAttribute(fibreData, 4));
  g.setAttribute('trauma', traumaAttr);
  g.setAttribute('skinIndex', new THREE.BufferAttribute(take(a.boneIndex, 4, Uint8Array), 4)); g.setAttribute('skinWeight', new THREE.BufferAttribute(take(a.boneShare, 4, Uint8Array), 4, true));
  g.setIndex(new THREE.BufferAttribute(index, 1)); g.computeVertexNormals();
  // which channel of the efforts each point of a muscle takes: two and a share, so that the parts of a broad muscle run into each other
  const strand = new Float32Array(n * 3).fill(-1), sideOf = (v) => (inside.positions[source[v] * 3] >= 0 ? 'L' : 'R'), reach = new Map();
  for (const b of blocks) { const split = SPLIT[a.tissues[b.tissue].name]; if (split) for (let i = b.from; i < b.from + b.count; i++) { const k = b.tissue + sideOf(index[i]), x = inside.positions[source[index[i]] * 3 + split.axis], r = reach.get(k); if (r) { r[0] = Math.min(r[0], x); r[1] = Math.max(r[1], x); } else reach.set(k, [x, x]); } }
  const known = new Map(); for (const b of blocks) {
    const { name, layer } = a.tissues[b.tissue], split = SPLIT[name]; if (layer !== 'muscle') continue; if (!split && !known.has(name)) known.set(name, strandAt(name)); if (!split && !known.get(name)) continue;
    for (let i = b.from; i < b.from + b.count; i++) { const v = index[i], s = sideOf(v); let p = known.get(name); if (split) { const [lo, hi] = reach.get(b.tissue + s); p = strandAt(name, (hi - inside.positions[source[v] * 3 + split.axis]) / (hi - lo)); } strand[v * 3] = channelOf(p[0], s); strand[v * 3 + 1] = channelOf(p[1], s); strand[v * 3 + 2] = p[2]; }
  }
  g.setAttribute('strand', new THREE.BufferAttribute(strand, 3));
  const efforts = new Float32Array(CHANNELS), effortMap = new THREE.DataTexture(efforts, CHANNELS, 1, THREE.RedFormat, THREE.FloatType), work = { effortMap: { value: effortMap }, glow: { value: 0 } };
  const material = tissueMaterial(work), mesh = new THREE.SkinnedMesh(g, material); mesh.bindMode = THREE.DetachedBindMode; mesh.bind(move.skeleton, new THREE.Matrix4()); mesh.frustumCulled = false; mesh.name = 'anatomy'; group.add(mesh);
  // the fat under the skin, as the surface of the dermis from below
  const fatG = new THREE.BufferGeometry(), F = new Uint32Array(a.skinFace.length * 3); a.skinFace.forEach((f, i) => { for (let k = 0; k < 3; k++) F[i * 3 + k] = people.faces[f * 3 + k]; });
  const { rig } = people, dermis = underDermis(inside, people.faces); fatG.setAttribute('position', new THREE.BufferAttribute(dermis, 3)); fatG.setAttribute('skinIndex', new THREE.BufferAttribute(rig.skinIndex, 4)); fatG.setAttribute('skinWeight', new THREE.BufferAttribute(rig.skinWeight, 4)); fatG.setIndex(new THREE.BufferAttribute(F, 1)); fatG.computeVertexNormals();
  const fat = new THREE.SkinnedMesh(fatG, new THREE.MeshPhysicalMaterial({ color: FAT_COLOUR, roughness: 0.45, clearcoat: 0.3, clearcoatRoughness: 0.4, side: THREE.DoubleSide })); fat.frustumCulled = false; fat.name = 'fat'; group.add(fat);

  let shown = new Set();
  function show(names) {
    shown = new Set(names); fat.visible = shown.has('fat');
    const on = layers.map((l) => l !== null && shown.has(l)), out = new Uint32Array(blocks.reduce((t, b) => t + (on[b.tissue] && !on[b.other] ? b.count : 0), 0)); let o = 0;
    for (const b of blocks) if (on[b.tissue] && !on[b.other]) { out.set(index.subarray(b.from, b.from + b.count), o); o += b.count; }
    g.setIndex(new THREE.BufferAttribute(out, 1)); mesh.visible = out.length > 0;
  }

  // which tissue is under the pointer: the same surfaces drawn with the number of their tissue as colour
  const tissue = new Uint8Array(n); for (const b of blocks) for (let i = b.from; i < b.from + b.count; i++) tissue[index[i]] = b.tissue;
  g.setAttribute('tissue', new THREE.BufferAttribute(tissue, 1));
  const pickM = new THREE.MeshBasicMaterial({ side: THREE.DoubleSide, toneMapped: false }), target = new THREE.WebGLRenderTarget(1, 1), pixel = new Uint8Array(4);
  pickM.onBeforeCompile = (s) => {
    s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nattribute float tissue; varying float vTissue;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvTissue = tissue;');
    s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nvarying float vTissue;').replace('#include <dithering_fragment>', 'gl_FragColor = vec4(floor(vTissue + 0.5) / 255.0, 0.0, 0.0, 1.0);');
  };
  /** Number of the tissue at the pointer (x, y in 0..1 from the top left), 0 for none. */
  function pick(renderer, camera, x, y) {
    if (!mesh.visible) return 0;
    const { aspect } = camera, shift = camera.view?.enabled ? { ...camera.view } : null, part = shift ? [shift.offsetX / shift.fullWidth, shift.offsetY / shift.fullHeight, shift.width / shift.fullWidth, shift.height / shift.fullHeight] : [0, 0, 1, 1], tall = 1000, wide = tall * aspect, scene = pick.scene ??= new THREE.Scene(), parent = group.parent, was = renderer.getRenderTarget(), clear = renderer.getClearColor(new THREE.Color()), alpha = renderer.getClearAlpha();
    pickM.clippingPlanes = material.clippingPlanes; mesh.material = pickM; camera.setViewOffset(wide, tall, (part[0] + x * part[2]) * wide, (part[1] + y * part[3]) * tall, 1, 1);
    const others = group.children.map((c) => c.visible); group.children.forEach((c) => { c.visible = c === mesh; });
    scene.matrixWorldAutoUpdate = false; scene.children = [group]; renderer.setRenderTarget(target); renderer.setClearColor(0, 0); renderer.clear(); renderer.render(scene, camera); renderer.readRenderTargetPixels(target, 0, 0, 1, 1, pixel);
    renderer.setRenderTarget(was); renderer.setClearColor(clear, alpha); camera.aspect = aspect; if (shift) camera.setViewOffset(shift.fullWidth, shift.fullHeight, shift.offsetX, shift.offsetY, shift.width, shift.height); else camera.clearViewOffset(); mesh.material = material; group.children.forEach((c, i) => { c.visible = others[i]; }); scene.children = []; group.parent = parent;
    return pixel[0];
  }

  // the face of a cut
  const capG = new THREE.BufferGeometry(), capM = new THREE.MeshBasicMaterial({ transparent: true, alphaTest: 0.5, side: THREE.DoubleSide, toneMapped: false }), cap = new THREE.Mesh(capG, capM); cap.visible = false; cap.frustumCulled = false; group.add(cap);
  const srgb = [...colours, ...Array(256 - colours.length).fill(null)].map((c) => (c ? c.clone().convertLinearToSRGB() : null)).map((c) => c && [c.r * 255, c.g * 255, c.b * 255]); srgb[FAT] = FAT_COLOUR.clone().convertLinearToSRGB().toArray().map((x) => x * 255); srgb[SKIN] = SKIN_COLOUR.clone().convertLinearToSRGB().toArray().map((x) => x * 255); srgb[0] = null;
  /** Cut where coordinate `axis` of the character's frame is `at`; null takes the cut away. Returns the picture: labels, size, box. */
  function cut(plane) {
    cap.visible = Boolean(plane); if (!plane) return null;
    const { axis, at, pitch = 0.0015, posed = false } = plane, s = section(inside, people.faces, { axis, at, pitch, dermis: posed ? move.posedSkin(dermis) : dermis, ...(posed ? { net: move.posed(), skin: move.posedSkin(inside.rest.positions) } : {}) });
    const px = new Uint8ClampedArray(s.width * s.rows * 4), { labels: L, width: w } = s;
    for (let i = 0; i < L.length; i++) { const c = srgb[L[i]]; if (!c) continue; const edge = L[i] !== L[i + 1] || L[i] !== L[i + w] ? 0.72 : 1; px[i * 4] = c[0] * edge; px[i * 4 + 1] = c[1] * edge; px[i * 4 + 2] = c[2] * edge; px[i * 4 + 3] = 255; }
    s.pixels = px;
    const old = capM.map; if (!old || old.image.width !== w || old.image.height !== s.rows) { old?.dispose(); const t = new THREE.DataTexture(px, w, s.rows); t.colorSpace = THREE.SRGBColorSpace; t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearMipmapLinearFilter; t.generateMipmaps = true; capM.map = t; capM.needsUpdate = true; } else old.image.data = px;
    capM.map.needsUpdate = true;
    const [x0, y0] = s.box, x1 = x0 + w * pitch, y1 = y0 + s.rows * pitch, point = (u, v) => { const p = [0, 0, 0]; p[axis] = at; p[s.u] = u; p[s.v] = v; return p; }, half = 0.5 / s.rows;
    capG.setAttribute('position', new THREE.Float32BufferAttribute([...point(x0, y0), ...point(x1, y0), ...point(x1, y1), ...point(x0, y1)], 3)); capG.setAttribute('uv', new THREE.Float32BufferAttribute([0, half, 1, half, 1, 1 + half, 0, 1 + half], 2)); capG.setIndex([0, 1, 2, 0, 2, 3]);
    return s;
  }
  /**
   * Highlight stressed and broken bones, ruptured tendons, and torn/crushed muscles directly on the
   * 3D internal anatomy mesh from a ragdoll `trauma` report. Passing `null` restores baseline colors.
   */
  const vertexTissue = new Int16Array(n).fill(-1);
  const vertexSide = new Uint8Array(n); // 0 = right (x < 0), 1 = left (x >= 0)
  for (const b of blocks) {
    for (let i = b.from; i < b.from + b.count; i++) {
      const v = index[i];
      vertexTissue[v] = b.tissue;
      vertexSide[v] = inside.positions[source[v] * 3] >= 0 ? 1 : 0;
    }
  }
  const TENDON_TISSUES = new Set(['calf tendon', 'iliotibial tract']);
  const mixByte = (base, target, t) => Math.round(Math.min(255, Math.max(0, base + (target - base) * t)));
  const clamp01 = (v) => Math.max(0, Math.min(1, v));
  const smooth01 = (lo, hi, v) => { const u = clamp01((v - lo) / (hi - lo)); return u * u * (3 - 2 * u); };

  function setTrauma(trauma, { upToTime = Infinity } = {}) {
    if (!trauma) {
      colour.set(baseColour);
      traumaArr.fill(0);
      colorAttr.needsUpdate = true;
      traumaAttr.needsUpdate = true;
      return;
    }
    const buildMap = (dict) => {
      const map = new Map();
      for (const entry of Object.values(dict ?? {})) {
        if (!entry?.anatomyTissues) continue;
        for (const tName of entry.anatomyTissues) {
          const sides = entry.side === 'left' ? [1] : entry.side === 'right' ? [0] : [0, 1];
          for (const s of sides) {
            const k = `${tName}|${s}`;
            if (!map.has(k)) map.set(k, []);
            map.get(k).push(entry);
          }
        }
      }
      return map;
    };
    const boneMap = buildMap(trauma.bones);
    const tendonMap = buildMap(trauma.tendons);
    const muscleMap = buildMap(trauma.muscles);
    const P = inside.positions;

    for (let v = 0; v < n; v++) {
      const o = v * 3;
      const tid = vertexTissue[v];
      const info = a.tissues[tid];
      if (!info) {
        colour[o] = baseColour[o]; colour[o + 1] = baseColour[o + 1]; colour[o + 2] = baseColour[o + 2];
        traumaArr[v] = 0;
        continue;
      }
      const key = `${info.name}|${vertexSide[v]}`;
      const srcO = source[v] * 3;
      const px = P[srcO], py = P[srcO + 1], pz = P[srcO + 2];
      let r = baseColour[o], gr = baseColour[o + 1], bl = baseColour[o + 2];
      let trVal = 0;

      if (info.layer === 'bone' || info.layer === 'cartilage') {
        const list = boneMap.get(key);
        if (list) {
          let bestBroken = null, bestStress = 0;
          for (const e of list) {
            const isBroken = e.broken && (e.brokenAt == null || upToTime >= e.brokenAt);
            if (isBroken) {
              bestBroken = e;
              break;
            }
            const stress = upToTime === Infinity ? (e.loadRatio ?? 0) : Math.min(0.95, e.loadRatio ?? 0) * (e.brokenAt != null && upToTime < e.brokenAt ? 0.85 : 1);
            if (stress > bestStress) bestStress = stress;
          }
          if (bestBroken) {
            const dist = bestBroken.position ? Math.hypot(px - bestBroken.position[0], py - bestBroken.position[1], pz - bestBroken.position[2]) : 0.25;
            if (dist < 0.012) {
              // Dark fracture crack line band right at peak impact site
              r = Math.round(0.14 * 255); gr = Math.round(0.02 * 255); bl = Math.round(0.01 * 255);
            } else {
              const hot = 1 - smooth01(0.012, 0.11, dist);
              const tR = (0.68 + (0.92 - 0.68) * hot) * 255;
              const tG = (0.18 + (0.14 - 0.18) * hot) * 255;
              const tB = (0.06 + (0.04 - 0.06) * hot) * 255;
              const mixK = 0.72 + 0.26 * hot;
              r = mixByte(r, tR, mixK); gr = mixByte(gr, tG, mixK); bl = mixByte(bl, tB, mixK);
            }
            trVal = 0.9;
          } else if (bestStress > 0.38) {
            const k = smooth01(0.38, 0.98, bestStress) * 0.65;
            r = mixByte(r, 0.94 * 255, k); gr = mixByte(gr, 0.56 * 255, k); bl = mixByte(bl, 0.10 * 255, k);
            trVal = k * 0.5;
          }
        }
      } else if (info.layer === 'muscle') {
        const isTendon = fibreData[v * 4 + 3] > 0.30 || TENDON_TISSUES.has(info.name);
        if (isTendon) {
          const list = tendonMap.get(key);
          if (list) {
            let bestBroken = null, bestStress = 0;
            for (const e of list) {
              if (e.broken && (e.brokenAt == null || upToTime >= e.brokenAt)) { bestBroken = e; break; }
              if ((e.loadRatio ?? 0) > bestStress) bestStress = e.loadRatio;
            }
            if (bestBroken) {
              const dist = bestBroken.position ? Math.hypot(px - bestBroken.position[0], py - bestBroken.position[1], pz - bestBroken.position[2]) : 0.2;
              const hot = 1 - smooth01(0.01, 0.14, dist);
              const k = 0.75 + 0.23 * hot;
              r = mixByte(r, 0.90 * 255, k); gr = mixByte(gr, 0.06 * 255, k); bl = mixByte(bl, 0.16 * 255, k);
              trVal = 0.95;
            } else if (bestStress > 0.40) {
              const k = smooth01(0.40, 0.98, bestStress) * 0.60;
              r = mixByte(r, 0.95 * 255, k); gr = mixByte(gr, 0.44 * 255, k); bl = mixByte(bl, 0.14 * 255, k);
              trVal = k * 0.85;
            }
          }
        }
        if (trVal < 0.5 && fibreData[v * 4 + 3] <= 0.35) {
          const list = muscleMap.get(key);
          if (list) {
            let bestBroken = null, bestStress = 0;
            for (const e of list) {
              if (e.broken && (e.brokenAt == null || upToTime >= e.brokenAt)) { bestBroken = e; break; }
              if ((e.loadRatio ?? 0) > bestStress) bestStress = e.loadRatio;
            }
            if (bestBroken) {
              const dist = bestBroken.position ? Math.hypot(px - bestBroken.position[0], py - bestBroken.position[1], pz - bestBroken.position[2]) : 0.2;
              const hot = 1 - smooth01(0.02, 0.18, dist);
              const k = 0.60 + 0.32 * hot;
              r = mixByte(r, 0.38 * 255, k); gr = mixByte(gr, 0.025 * 255, k); bl = mixByte(bl, 0.09 * 255, k);
              trVal = 0.85;
            } else if (bestStress > 0.42) {
              const k = smooth01(0.42, 0.98, bestStress) * 0.45;
              r = mixByte(r, 0.56 * 255, k); gr = mixByte(gr, 0.10 * 255, k); bl = mixByte(bl, 0.08 * 255, k);
              trVal = k * 0.5;
            }
          }
        }
      }

      colour[o] = r; colour[o + 1] = gr; colour[o + 2] = bl;
      traumaArr[v] = trVal;
    }

    colorAttr.needsUpdate = true;
    traumaAttr.needsUpdate = true;
  }

  /** Lets the muscles glow by the share of their strength they use: `levels` from muscleForces(...).at(t), null for their own colours again. */
  function setEffort(levels, glow = 1) { work.glow.value = levels ? glow : 0; if (levels) { efforts.set(levels); effortMap.needsUpdate = true; } }

  /** Name of a label of the picture. */
  const nameOf = (label) => (label === FAT ? 'fat under the skin' : label === SKIN ? 'skin' : label ? a.tissues[label].name : '');
  return { group, mesh, fat, cap, show, cut, pick, nameOf, setTrauma, setEffort, bindFat(skeleton) { fat.bind(skeleton, new THREE.Matrix4()); }, get shown() { return shown; }, materials: [material, fat.material],
    dispose() { group.removeFromParent(); g.dispose(); fatG.dispose(); capG.dispose(); capM.map?.dispose(); capM.dispose(); material.dispose(); fat.material.dispose(); pickM.dispose(); target.dispose(); effortMap.dispose(); } };
}
