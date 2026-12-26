// Procedural realistic axilla (underarm) hair support for adult `human-body` characters.
//
// Combines:
//   1. Deterministic DNA / physiological & grooming model (`decodeAxillaHair`) preserving the
//      47-gene DNA contract and excluding children (`person.shape === null`).
//   2. Canonical bilateral geodesic axillary fossa mapping (`axillaFrame`, `buildAxillaSkinData`)
//      anchored to the exact GNM vault apex ridges, scaling cleanly across all adult builds while
//      excluding front chest, back, and upper deltoid skin.
//   3. True 3D curved, clumped, tapered terminal hair strands rendered in a single `SkinnedMesh`
//      (`character.meshes.axillaHair`, mounted on `character.rig`, NOT in `character.hairMeshes`)
//      with Marschner / Kajiya-Kay dual-lobe anisotropic shading, exact barycentric per-root
//      skinning weights (zero rubbery stretching during arm abduction), and WASM joint corrective
//      lockstep (`syncCorrectives` / `resetRest`).
//   4. Sub-millimetre axillary skin shader integration (`AXILLA_SKIN_GLSL`) injected into
//      `createRealisticSkinMaterial` via `axillaCoord` `vec4` + live `uAxillaStyle` /
//      `uAxillaColor` uniforms for follicular ostia, subsurface root stipple ("shaved shadow"),
//      natural vault root bed shading, and fine transverse axillary skin flexion creases.

import * as THREE from 'three';
import { clamp, computeNormals, noise3, rng, smoothstep, writeSkin } from './vendor/geometry.js';
import { calmHair } from './vendor/hairline.js';
import { skinned } from './vendor/meshUtils.js';
import { TOPS } from './vendor/wardrobe.js';

const GNM_VERTICES = 32520;
const TAU = Math.PI * 2;

export const AXILLA_HAIR_STYLES = ['natural', 'trimmed', 'stubble', 'shaved', 'sparse', 'none'];

export const AXILLA_APEX_LEFT = 1482;
export const AXILLA_APEX_RIGHT = 11180;

export const AXILLA_RIDGE_LEFT = [1695, 1483, 1482, 1481, 1692];
export const AXILLA_RIDGE_RIGHT = [11393, 11181, 11180, 11179, 11390];

const AXILLA_EXT_RIDGE_LEFT = [1551, 1688, 1690, 1695, 1483, 1482, 1481, 1692, 445, 444];
const AXILLA_EXT_RIDGE_RIGHT = [11249, 11386, 11388, 11393, 11181, 11180, 11179, 11390, 10143, 10142];

const mix = (a, b, t) => a + (b - a) * t;
const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub3 = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add3 = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const scale3 = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const cross3 = (a, b) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const len3 = (a) => Math.hypot(a[0], a[1], a[2]);
const norm3 = (a) => {
  const l = len3(a) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
};

function quintic01(x) {
  const t = clamp(x, 0, 1);
  return t * t * t * (10 + t * (-15 + 6 * t));
}

function hashSeed(person, dna) {
  let h = 0x811c9dc5 >>> 0;
  const src = Array.isArray(dna) || ArrayBuffer.isView(dna) ? dna : person?.shape;
  if (src) {
    for (let i = 0; i < src.length; i++) {
      h = Math.imul(h ^ (Math.round(src[i] * 65536) + i * 2654435761), 16777619) >>> 0;
    }
  }
  const sexTag = person?.sex === 'male' ? 0x4d414c45 : 0x46454d41;
  h = Math.imul(h ^ sexTag, 16777619) >>> 0;
  return h || 1;
}

function normalizeOverrides(overrides) {
  if (overrides == null) return null;
  if (overrides === false || overrides === 'none') return { style: 'none' };
  if (typeof overrides === 'string') {
    if (!AXILLA_HAIR_STYLES.includes(overrides)) {
      throw new RangeError(`Unknown axilla hair style: ${overrides}. Expected one of ${AXILLA_HAIR_STYLES.join(', ')}`);
    }
    return { style: overrides };
  }
  if (typeof overrides === 'object') {
    if (overrides.style != null && !AXILLA_HAIR_STYLES.includes(overrides.style)) {
      throw new RangeError(`Unknown axilla hair style: ${overrides.style}. Expected one of ${AXILLA_HAIR_STYLES.join(', ')}`);
    }
    return overrides;
  }
  return null;
}

/**
 * Deterministic physiological & grooming decoder for adult axilla hair.
 * Consumes zero extra DNA slots (hashes existing `dna` / `person.shape` + `sex`).
 * Returns `null` for children / non-adults (`!person?.shape`).
 */
export function decodeAxillaHair(person, dna = null, overrides = null) {
  if (!person || !person.shape) return null;
  const ov = normalizeOverrides(overrides);
  const seed = (ov?.seed != null ? (ov.seed >>> 0) : hashSeed(person, dna)) || 1;
  const r = rng(seed);

  const male = person.sex === 'male';
  const age = person.age ?? 35;
  const regionScale = person.region === 'japan' ? 0.78 : 1.0;
  const ageThin = 1.0 - 0.28 * smoothstep(55, 88, age);

  // Base genetic physiological traits prior to grooming style
  let baseDensity = (male ? r.range(0.88, 1.28) : r.range(0.56, 0.92)) * regionScale * ageThin;
  let baseLength = male ? r.range(0.030, 0.052) : r.range(0.020, 0.036);
  let baseThickness = male ? r.range(0.00027, 0.00038) : r.range(0.00020, 0.00029);
  let baseSpread = male ? r.range(0.90, 1.08) : r.range(0.78, 0.98);
  let baseCurl = male ? r.range(0.75, 1.25) : r.range(0.65, 1.10);
  let baseClumping = r.range(0.38, 0.68);
  let baseShadow = r.range(0.42, 0.62);

  // Occasional naturally sparse adult axillae on low-density/older seeds
  const naturalRoll = r();
  let style = ov?.style ?? ((naturalRoll < 0.09 || (age >= 72 && naturalRoll < 0.26)) ? 'sparse' : 'natural');

  // Grey / silver transition starting around age 46..52
  const ageGrey = smoothstep(46, 88, age);
  const greyShare = ageGrey > 0 ? clamp(ageGrey * r.range(0.28, 0.85), 0, 0.82) : 0;

  let density = baseDensity;
  let length = baseLength;
  let thickness = baseThickness;
  let spread = baseSpread;
  let curl = baseCurl;
  let clumping = baseClumping;
  let follicleShadow = baseShadow;

  if (style === 'trimmed') {
    length = r.range(0.009, 0.017);
    curl = r.range(0.35, 0.65);
    follicleShadow = r.range(0.48, 0.68);
  } else if (style === 'stubble') {
    length = r.range(0.0016, 0.0036);
    curl = r.range(0.08, 0.20);
    follicleShadow = r.range(0.72, 0.92);
  } else if (style === 'shaved') {
    length = 0;
    curl = 0;
    follicleShadow = r.range(0.42, 0.65);
  } else if (style === 'sparse') {
    density = baseDensity * 0.45;
    length = baseLength * 0.72;
    thickness = baseThickness * 0.82;
    follicleShadow = r.range(0.25, 0.42);
  } else if (style === 'none') {
    density = 0;
    length = 0;
    curl = 0;
    follicleShadow = 0;
  }

  // Apply explicit caller overrides after style defaults
  if (ov) {
    if (ov.density != null && Number.isFinite(ov.density)) density = clamp(ov.density, 0, 2.2);
    if (ov.length != null && Number.isFinite(ov.length)) length = clamp(ov.length, 0, 0.09);
    if (ov.thickness != null && Number.isFinite(ov.thickness)) thickness = clamp(ov.thickness, 0.0001, 0.0008);
    if (ov.spread != null && Number.isFinite(ov.spread)) spread = clamp(ov.spread, 0.45, 1.5);
    if (ov.curl != null && Number.isFinite(ov.curl)) curl = clamp(ov.curl, 0, 2.0);
    if (ov.clumping != null && Number.isFinite(ov.clumping)) clumping = clamp(ov.clumping, 0, 1.0);
    if (ov.follicleShadow != null && Number.isFinite(ov.follicleShadow)) follicleShadow = clamp(ov.follicleShadow, 0, 1.2);
  }

  return {
    style,
    seed,
    density,
    length,
    thickness,
    spread,
    curl,
    clumping,
    follicleShadow,
    greyShare: ov?.greyShare != null && Number.isFinite(ov.greyShare) ? clamp(ov.greyShare, 0, 1) : greyShare,
    color: ov?.color ?? null,
    ignoreSleeves: Boolean(ov?.ignoreSleeves),
    hidden: Boolean(ov?.hidden),
  };
}

/**
 * Derive biologically authentic axillary hair color (linear RGB + `THREE.Color`) from scalp hair.
 * Very light blonde/platinum scalp colors shift slightly darker toward natural dark-blonde/ash-brown
 * eumelanin; auburn, brown, black, and grey hues are preserved and calmed via `calmHair`.
 */
export function resolveAxillaHairColor(params, config) {
  const explicitHex = config?.color;
  const srcHex = explicitHex || params?.hair?.rootColor || params?.hair?.color || '#2b1d14';
  const c = new THREE.Color(srcHex);
  const calmed = calmHair(c.toArray());
  let out = new THREE.Color().setRGB(calmed[0], calmed[1], calmed[2], THREE.LinearSRGBColorSpace);

  if (!explicitHex) {
    const lum = 0.2126 * out.r + 0.7152 * out.g + 0.0722 * out.b;
    // Blonde/platinum scalp hair typically presents slightly darker eumelanin underarm hair.
    if (lum > 0.28) {
      const darkT = smoothstep(0.28, 0.72, lum) * 0.52;
      out.lerp(new THREE.Color(0x523b28), darkT);
    }
    // Natural slightly richer root pigment on terminal axillary hairs
    out.multiplyScalar(0.90);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Cached Mesh Adjacency & Canonical Bilateral Geodesic Axillary Fossa Frame
// ---------------------------------------------------------------------------

const _adjCache = new WeakMap();

function getAdjacency(faces, vertexCount) {
  const cached = _adjCache.get(faces);
  if (cached && cached.length === vertexCount) return cached;
  const adj = Array.from({ length: vertexCount }, () => []);
  const addEdge = (a, b) => {
    const la = adj[a];
    if (!la.includes(b)) la.push(b);
  };
  for (let t = 0; t < faces.length; t += 3) {
    const a = faces[t], b = faces[t + 1], c = faces[t + 2];
    addEdge(a, b); addEdge(b, a);
    addEdge(b, c); addEdge(c, b);
    addEdge(c, a); addEdge(a, c);
  }
  _adjCache.set(faces, adj);
  return adj;
}

// Minimal binary min-heap for fast localized Dijkstra geodesic floods (~400 verts, < 0.3 ms)
function dijkstraGeodesic(seedVerts, positions, adj, maxDist) {
  const dist = new Map();
  const heapV = [];
  const heapD = [];

  const push = (v, d) => {
    let i = heapV.length;
    heapV.push(v);
    heapD.push(d);
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (heapD[p] <= heapD[i]) break;
      const tv = heapV[p]; heapV[p] = heapV[i]; heapV[i] = tv;
      const td = heapD[p]; heapD[p] = heapD[i]; heapD[i] = td;
      i = p;
    }
  };
  const pop = () => {
    const topV = heapV[0], topD = heapD[0];
    const lastV = heapV.pop(), lastD = heapD.pop();
    if (heapV.length > 0) {
      heapV[0] = lastV;
      heapD[0] = lastD;
      let i = 0;
      const n = heapV.length;
      for (;;) {
        const l = i * 2 + 1, r = l + 1;
        let m = i;
        if (l < n && heapD[l] < heapD[m]) m = l;
        if (r < n && heapD[r] < heapD[m]) m = r;
        if (m === i) break;
        const tv = heapV[m]; heapV[m] = heapV[i]; heapV[i] = tv;
        const td = heapD[m]; heapD[m] = heapD[i]; heapD[i] = td;
        i = m;
      }
    }
    return [topV, topD];
  };

  for (const s of seedVerts) {
    dist.set(s, 0);
    push(s, 0);
  }

  while (heapV.length > 0) {
    const [u, du] = pop();
    if (du > (dist.get(u) ?? Infinity) + 1e-12) continue;
    if (du >= maxDist) continue;
    const ux = positions[u * 3], uy = positions[u * 3 + 1], uz = positions[u * 3 + 2];
    const nbs = adj[u];
    for (let i = 0; i < nbs.length; i++) {
      const w = nbs[i];
      const wx = positions[w * 3], wy = positions[w * 3 + 1], wz = positions[w * 3 + 2];
      const nd = du + Math.hypot(wx - ux, wy - uy, wz - uz);
      if (nd <= maxDist && nd < (dist.get(w) ?? Infinity)) {
        dist.set(w, nd);
        push(w, nd);
      }
    }
  }
  return dist;
}

/**
 * Compute the bilateral geodesic coordinate frame & smooth C2 mask for one axillary fossa.
 * `side`: `'left'` or `'right'`.
 */
export function axillaFrame(restPositions, faces, rig, side = 'left', { spread = 1.0, restNormals = null } = {}) {
  const isLeft = side === 'left';
  const sideSign = isLeft ? 1 : -1;
  const ridge = isLeft ? AXILLA_RIDGE_LEFT : AXILLA_RIDGE_RIGHT;
  const extRidge = isLeft ? AXILLA_EXT_RIDGE_LEFT : AXILLA_EXT_RIDGE_RIGHT;
  const nv = restPositions.length / 3;
  const N = restNormals ?? computeNormals(restPositions, faces);
  const adj = getAdjacency(faces, nv);

  const pt = (v) => [restPositions[v * 3], restPositions[v * 3 + 1], restPositions[v * 3 + 2]];
  const nrm = (v) => [N[v * 3], N[v * 3 + 1], N[v * 3 + 2]];

  // Apex centroid & average vault normal over the 5 canonical ridge vertices
  let ax = 0, ay = 0, az = 0;
  let nx = 0, ny = 0, nz = 0;
  for (const v of ridge) {
    const p = pt(v), n = nrm(v);
    ax += p[0]; ay += p[1]; az += p[2];
    nx += n[0]; ny += n[1]; nz += n[2];
  }
  const apex = [ax / ridge.length, ay / ridge.length, az / ridge.length];
  const outVault = norm3([nx, ny, nz]);

  // Anteroposterior axis from posterior ridge vertex to anterior ridge vertex, orthogonalized to outVault
  const apRaw = sub3(pt(ridge[ridge.length - 1]), pt(ridge[0]));
  const frontAP = norm3(sub3(apRaw, scale3(outVault, dot3(apRaw, outVault))));

  // Mediolateral axis orthogonal to frontAP and outVault, oriented laterally (+sideSign X)
  let latML = norm3(cross3(frontAP, outVault));
  if (latML[0] * sideSign < 0) latML = scale3(latML, -1);

  // Scale cleanly by upper-arm segment length (falls back to torso width if joints unavailable)
  let armLen = 0.255;
  if (rig?.joints && rig?.names) {
    // Support either raw rest joints (rig.joints = string[]) passed via `rig.restJoints`,
    // or approximate from ridge/apex relative to the arm root geometry
    const jArmName = isLeft ? 'left_arm' : 'right_arm';
    const jElbName = isLeft ? 'left_elbow' : 'right_elbow';
    const jList = rig.joints;
    const jPos = rig._lastRestJoints;
    if (jPos && Array.isArray(jList)) {
      const ia = jList.indexOf(jArmName), ie = jList.indexOf(jElbName);
      if (ia >= 0 && ie >= 0 && jPos[ia] && jPos[ie]) {
        armLen = len3(sub3(jPos[ie], jPos[ia]));
      }
    }
  }
  const scale = clamp(armLen / 0.255, 0.78, 1.32);

  // Semi-axes (metres on rest mesh; opens onto a natural ~5-7 cm vault/arm patch at 140 deg abduction)
  const sp = clamp(spread, 0.45, 1.5);
  const rAP = 0.030 * scale * sp;
  const rMed = 0.019 * scale * sp;
  const rLat = 0.028 * scale * sp;
  const rGuard = Math.max(0.072 * scale, Math.max(rAP, rMed, rLat) * 2.15);

  const dGeoMap = dijkstraGeodesic(extRidge, restPositions, adj, rGuard);
  const verts = new Map();

  for (const [v, dGeo] of dGeoMap.entries()) {
    const p = pt(v);
    const n = nrm(v);
    const dp = sub3(p, apex);
    const uAP_m = dot3(dp, frontAP);
    const dxML = dot3(dp, latML);
    const nML = dot3(n, latML);
    const nAP = dot3(n, frontAP);
    const nOut = dot3(n, outVault);

    // On the medial wall (thoracic ribcage), skin normal points laterally (+latML);
    // on the lateral wall (proximal medial arm), skin normal points medially (-latML).
    const sSign = clamp((dxML / (0.0085 * scale)) - nML * 1.35, -1, 1);
    const vML_m = dGeo * sSign;

    // Anatomical fold wall gates prevent any leak onto front chest, back scapula, or top deltoid cap
    const foldGate = (1 - smoothstep(0.36, 0.58, Math.abs(nAP))) * smoothstep(-0.22, 0.08, nOut);

    const uNorm = clamp(uAP_m / Math.max(0.005, rAP), -12, 12);
    const vDen = vML_m < 0 ? rMed : rLat;
    const vNorm = clamp(vML_m / Math.max(0.005, vDen), -12, 12);

    // Fusiform diamond/elliptical axillary hair patch shape
    const rho = Math.hypot(uNorm * (1 + 0.22 * Math.abs(vNorm)), vNorm);
    const mask = (1 - quintic01((rho - 0.52) / (1.18 - 0.52))) * foldGate;

    verts.set(v, { uNorm, vNorm, rho, dGeo, mask, foldGate, sSign });
  }

  return { side, sideSign, apex, frontAP, outVault, latML, scale, rAP, rMed, rLat, verts };
}

/**
 * Compute bilateral `axillaCoord` (`vec4`) attributes on the split body trunk geometry
 * (`trunkSource[i] -> GNM vertex sv`) and apply subtle physiological concavity AO & roughness
 * adjustment inside the axillary vault dermis.
 *
 * Attribute packing contract (consumed by `faceLook.js` -> `hbEvalAxillaDetail`):
 *   - `axillaCoord` (`vec4`):
 *       `.x` = `uNorm`    — anteroposterior coordinate normalized by `rAP`
 *       `.y` = `vNorm`    — signed mediolateral geodesic coordinate (`< 0` thoracic wall, `> 0` medial arm)
 *       `.z` = `sideSign` — `+1.0` anatomical left, `-1.0` anatomical right
 *       `.w` = `mask`     — C2 quintic axillary vault influence weight `[0, 1]`
 */
export function buildAxillaSkinData(
  trunkSource,
  restPositions,
  faces,
  rig,
  colorArray,
  skinParamArray,
  person,
  overrides = null,
  restJoints = null,
) {
  const n = trunkSource.length;
  const axillaCoord = new Float32Array(n * 4);
  if (!person?.shape || !restPositions || restPositions.length !== GNM_VERTICES * 3) {
    return { axillaCoord, frames: null };
  }

  const config = overrides != null || !person.axillaHair
    ? decodeAxillaHair(person, null, overrides)
    : person.axillaHair;
  const spread = config?.spread ?? (person.sex === 'male' ? 1.05 : 0.92);

  // Temporarily attach restJoints for exact arm-length scaling without mutating shared rig
  const rigRef = restJoints ? { ...rig, _lastRestJoints: restJoints } : rig;
  const restNormals = computeNormals(restPositions, faces);
  const left = axillaFrame(restPositions, faces, rigRef, 'left', { spread, restNormals });
  const right = axillaFrame(restPositions, faces, rigRef, 'right', { spread, restNormals });

  for (let i = 0; i < n; i++) {
    const sv = trunkSource[i];
    const infoL = left.verts.get(sv);
    const infoR = right.verts.get(sv);
    let info = null;
    let sSign = 0;
    if (infoL && infoR) {
      if (infoL.dGeo <= infoR.dGeo) { info = infoL; sSign = 1.0; }
      else { info = infoR; sSign = -1.0; }
    } else if (infoL) {
      info = infoL; sSign = 1.0;
    } else if (infoR) {
      info = infoR; sSign = -1.0;
    }
    if (!info) continue;

    // CRITICAL GUARD-RING INVARIANT: populate `(uNorm, vNorm, sideSign)` across the entire
    // `rGuard` neighborhood even where `mask === 0` so triangles straddling the mask boundary
    // never interpolate UV backward toward `(0, 0)` and stamp a ghost follicle patch.
    const o4 = i * 4;
    axillaCoord[o4] = info.uNorm;
    axillaCoord[o4 + 1] = info.vNorm;
    axillaCoord[o4 + 2] = sSign;
    axillaCoord[o4 + 3] = info.mask;

    if (info.mask > 0.01) {
      const m = info.mask;
      if (colorArray) {
        const o3 = i * 3;
        // Faint intertriginous warmth & concavity AO inside the vault
        colorArray[o3] *= 1 - 0.045 * m;
        colorArray[o3 + 1] *= 1 - 0.062 * m;
        colorArray[o3 + 2] *= 1 - 0.068 * m;
      }
      if (skinParamArray) {
        skinParamArray[o4] = clamp(skinParamArray[o4] + 0.045 * m, 0.20, 0.92);
        skinParamArray[o4 + 2] = clamp(skinParamArray[o4 + 2] * (1 - 0.18 * m), 0.025, 0.65);
      }
    }
  }

  return { axillaCoord, frames: { left, right } };
}

// ---------------------------------------------------------------------------
// Sub-Pixel GLSL Axillary Follicle, Root-Bed & Flexion-Crease Skin Shader
// ---------------------------------------------------------------------------

/**
 * Injected into `createRealisticSkinMaterial` in `faceLook.js` for the body mesh only.
 * Evaluates stationary 3D follicular ostia, subsurface hair-bulb stipple ("shaved shadow"),
 * natural vault root-bed melanin darkening, and fine transverse axillary skin flexion creases.
 *
 * MAINTAINER INVARIANTS (enforced by `axilla-hair.test.mjs`):
 *   1. All braces and parentheses are strictly balanced including inside comments.
 *   2. Screen-space derivative executes in uniform control flow prior to the early mask exit.
 *   3. No backtick characters appear inside comments.
 */
export const AXILLA_SKIN_GLSL = /* glsl */`
// Evaluates procedural axillary skin micro-detail in stationary rest space.
// Output: vec4( heightMeters, follicleTintWeight, creaseAO, roughAdd )
vec4 hbEvalAxillaDetail( vec4 axC, vec3 restP, vec4 axStyle, float ageT, float viewDist ) {
  float fwAx = length( fwidth( axC.xy ) );

  float aMask = axC.w;
  if ( aMask < 0.005 ) return vec4( 0.0 );
  float softMask = smoothstep( 0.005, 0.12, aMask );

  float stippleAmt = axStyle.x;
  float rootShadeAmt = axStyle.y;
  float creaseAmt = axStyle.z;

  float nearMid = 1.0 - smoothstep( 1.2, 4.2, viewDist );
  float nearMacro = 1.0 - smoothstep( 0.65, 2.2, viewDist );

  // Noise-warped organic patch envelope matching the 3D terminal hair follicle scatter
  vec2 uv = axC.xy;
  float wA = cgNoise( restP * 95.0 + vec3( 4.1, 7.3, 2.9 ) ) - 0.5;
  float wB = cgNoise( restP * 95.0 + vec3( 15.7, 3.2, 11.4 ) ) - 0.5;
  vec2 uvW = uv + vec2( wA, wB ) * 0.14;
  float rho = length( vec2( uvW.x * ( 1.0 + 0.22 * abs( uvW.y ) ), uvW.y ) );
  float patchEnv = ( 1.0 - smoothstep( 0.48, 1.12, rho ) ) * softMask;

  // Stationary 3D cellular follicle ostia (~1.8 mm unit pitch) with Nyquist fade
  float aaFoll = ( 1.0 - smoothstep( 0.12, 0.42, fwAx ) ) * nearMacro;
  float follDot = 0.0;
  float follHeight = 0.0;
  if ( stippleAmt > 0.005 && patchEnv > 0.01 && aaFoll > 0.01 ) {
    float cell = hbCellularPores( restP * 540.0 + vec3( 2.3, 1.7, 8.9 ) );
    float jitter = cgNoise( restP * 280.0 + vec3( 9.4, 5.1, 3.7 ) );
    float dotMask = smoothstep( 0.34, 0.72, cell ) * ( 0.45 + 0.55 * jitter );
    follDot = dotMask * stippleAmt * patchEnv * aaFoll;
    follHeight = dotMask * 0.000018 * stippleAmt * patchEnv * aaFoll;
  }

  // Subsurface root-bed shadow softening bare skin underneath hair tufts or shaved shadow
  float rootBed = rootShadeAmt * patchEnv * ( 0.62 + 0.38 * cgNoise( restP * 120.0 + vec3( 6.1, 2.4, 4.7 ) ) );
  float follicleTint = clamp( follDot * 0.85 + rootBed * 0.42, 0.0, 0.92 );

  // Fine transverse axillary skin flexion creases across the vault
  float creaseAO = 0.0;
  float creaseH = 0.0;
  float roughAdd = 0.0;
  if ( creaseAmt > 0.01 && nearMid > 0.01 ) {
    float aaCrease = ( 1.0 - smoothstep( 0.16, 0.55, fwAx ) ) * nearMid;
    float latEnv = ( 1.0 - smoothstep( 0.55, 0.98, abs( uvW.y ) ) ) * ( 1.0 - smoothstep( 0.75, 1.18, abs( uvW.x ) ) );
    float wave = sin( ( uvW.y * 10.5 + wA * 2.1 + wB * 0.9 ) * 3.14159 );
    float furrow = pow( max( 0.0, 0.5 - 0.5 * wave ), 2.6 );
    float cStr = furrow * latEnv * creaseAmt * ( 0.75 + 0.55 * ageT ) * aaCrease * softMask;
    creaseAO = cStr * 0.24;
    creaseH = -cStr * 0.00011;
    roughAdd = cStr * 0.09 + follDot * 0.06;
  }

  return vec4( creaseH + follHeight, follicleTint, clamp( creaseAO, 0.0, 0.45 ), clamp( roughAdd, 0.0, 0.24 ) );
}
`;

// ---------------------------------------------------------------------------
// 3D Curved, Clumped, Tapered Axillary Terminal Hair Strands + Aniso Shader
// ---------------------------------------------------------------------------

const AXILLA_HAIR_ANISO_GLSL = /* glsl */`
varying vec3 vAxHairDir;
varying float vAxHairLayer;
varying float vAxHairT;

void RE_Direct_AxillaHair( const in IncidentLight directLight, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in PhysicalMaterial material, inout ReflectedLight reflectedLight ) {
  vec3 L = directLight.direction;
  vec3 V = geometryViewDir;
  vec3 N = geometryNormal;
  vec3 T = normalize( vAxHairDir );

  // Soft diffuse wrap across layered curls with gentle root self-shadowing
  float rawNdl = dot( N, L );
  float wrapDiff = clamp( ( rawNdl + 0.42 ) / 1.42, 0.0, 1.0 );
  float layerOcc = 0.42 + 0.58 * vAxHairLayer;
  reflectedLight.directDiffuse += wrapDiff * directLight.color * BRDF_Lambert( material.diffuseContribution ) * layerOcc;

  // Dual-lobe Marschner / Kajiya-Kay keratin specular along curved shaft tangent
  vec3 H = normalize( L + V );
  vec3 T1 = normalize( T - N * 0.11 );
  vec3 T2 = normalize( T + N * 0.18 );
  float th1 = dot( T1, H );
  float th2 = dot( T2, H );
  float sinTH1 = sqrt( max( 0.0, 1.0 - th1 * th1 ) );
  float sinTH2 = sqrt( max( 0.0, 1.0 - th2 * th2 ) );

  float dirAtten = smoothstep( -0.10, 0.35, rawNdl );
  float outerMask = smoothstep( 0.18, 0.90, vAxHairLayer );
  float primarySpec = pow( sinTH1, 56.0 ) * dirAtten * ( 0.24 + 0.76 * outerMask );
  float secondarySpec = pow( sinTH2, 18.0 ) * dirAtten * ( 0.22 + 0.78 * outerMask );

  vec3 coolCuticle = vec3( 0.032, 0.031, 0.030 );
  vec3 warmInternal = material.diffuseColor * 1.65 + vec3( 0.022, 0.012, 0.006 );

  // Backlit grazing rim scatter through outer curled tips
  float backLight = pow( saturate( dot( -V, L ) * 0.52 + 0.48 ), 2.2 );
  float fresnelRim = pow( 1.0 - abs( dot( N, V ) ), 2.8 );
  float sinTL = sqrt( max( 0.0, 1.0 - dot( T, L ) * dot( T, L ) ) );
  vec3 rimScatter = ( coolCuticle * 0.8 + warmInternal * 1.35 ) * backLight * fresnelRim * sinTL * outerMask * 1.25;

  reflectedLight.directSpecular += directLight.color * ( coolCuticle * primarySpec + warmInternal * secondarySpec + rimScatter );
}
#undef RE_Direct
#define RE_Direct RE_Direct_AxillaHair
`;

function makeNoShadowDepth() {
  const dm = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking });
  dm.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace('void main() {', 'void main() {\n  discard;');
  };
  dm.customProgramCacheKey = () => 'hb-no-shadow-depth';
  return dm;
}

export function createAxillaHairMaterial(colorLinearOrObj) {
  const baseColor = colorLinearOrObj?.isColor
    ? colorLinearOrObj.clone()
    : new THREE.Color(colorLinearOrObj ?? '#2b1d14');

  const mat = new THREE.MeshPhysicalMaterial({
    color: baseColor,
    vertexColors: true,
    side: THREE.DoubleSide,
    roughness: 0.56,
    metalness: 0,
    ior: 1.54,
    specularIntensity: 0.30,
    envMapIntensity: 0.20,
    name: 'axillaHair',
  });
  mat.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nattribute vec4 hairTang;\nvarying vec3 vAxHairDir;\nvarying float vAxHairLayer;\nvarying float vAxHairT;')
      .replace('#include <skinnormal_vertex>', `#include <skinnormal_vertex>
        vec3 axHairObjTang = hairTang.xyz;
        #ifdef USE_SKINNING
          axHairObjTang = vec4( skinMatrix * vec4( axHairObjTang, 0.0 ) ).xyz;
        #endif`)
      .replace('#include <defaultnormal_vertex>', `#include <defaultnormal_vertex>
        vAxHairDir = normalize( normalMatrix * axHairObjTang );
        vAxHairLayer = hairTang.w;
        vAxHairT = uv.y;`);
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <lights_physical_pars_fragment>', `#include <lights_physical_pars_fragment>\n${AXILLA_HAIR_ANISO_GLSL}`);
  };
  mat.customProgramCacheKey = () => 'hb-axilla-hair';
  return mat;
}

function blendRootSkinWeights(rig, v0, v1, v2, b0, b1, b2) {
  const accum = new Map();
  const tri = [[v0, b0], [v1, b1], [v2, b2]];
  for (let ti = 0; ti < 3; ti++) {
    const v = tri[ti][0], bv = tri[ti][1];
    if (bv <= 1e-6) continue;
    const o = v * 4;
    for (let k = 0; k < 4; k++) {
      const w = rig.skinWeight[o + k] * bv;
      if (w <= 1e-6) continue;
      const bi = rig.skinIndex[o + k];
      accum.set(bi, (accum.get(bi) ?? 0) + w);
    }
  }
  const sorted = Array.from(accum.entries()).sort((a, b) => b[1] - a[1]).slice(0, 4);
  if (!sorted.length) return [[0, 1]];
  const sum = sorted.reduce((s, e) => s + e[1], 0) || 1;
  return sorted.map(([bi, w]) => [bi, w / sum]);
}

function sampleCdf(cdf, u) {
  let lo = 0, hi = cdf.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (cdf[mid] < u) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/**
 * Build the combined bilateral 3D axilla hair strand `BufferGeometry` + compact corrective anchors.
 * Returns `{ geometry, anchors, strandCount, tipWidthRatio }` (`geometry` is `null` for `shaved`/`none`).
 */
export function buildAxillaHairGeometry(people, restPositions, frames, config, restNormals = null) {
  const style = config?.style ?? 'natural';
  if (!config || style === 'none' || style === 'shaved' || config.density <= 0.01 || config.length <= 1e-5) {
    return { geometry: null, anchors: null, strandCount: 0, tipWidthRatio: 0 };
  }

  const { rig, faces } = people;
  const N = restNormals ?? computeNormals(restPositions, faces);
  const r = rng(((config.seed || 1) * 1597334677 + style.length * 97) >>> 0 || 13);

  let targetPerSide;
  let segs;
  let tipRatio;
  if (style === 'stubble') {
    targetPerSide = Math.round(clamp(820 * config.density, 220, 1300));
    segs = 2;
    tipRatio = 0.78;
  } else if (style === 'trimmed') {
    targetPerSide = Math.round(clamp(700 * config.density, 180, 1200));
    segs = 4;
    tipRatio = 0.62;
  } else if (style === 'sparse') {
    targetPerSide = Math.round(clamp(400 * config.density, 120, 750));
    segs = 5;
    tipRatio = 0.14;
  } else {
    targetPerSide = Math.round(clamp(740 * config.density, 180, 1250));
    segs = 6;
    tipRatio = 0.14;
  }

  const P = [], NR = [], UV = [], C = [], HT = [], IDX = [];
  const SK = [];
  const anchorIdxArr = [];
  const anchorBaryArr = [];
  const strandVertsArr = [];
  let strandCount = 0;

  const pt = (v) => [restPositions[v * 3], restPositions[v * 3 + 1], restPositions[v * 3 + 2]];
  const nrm = (v) => [N[v * 3], N[v * 3 + 1], N[v * 3 + 2]];

  for (const side of ['left', 'right']) {
    const frame = frames?.[side];
    if (!frame || !frame.verts?.size) continue;
    const { frontAP, latML, scale, verts } = frame;

    // Gather eligible triangles weighted by area * densityMask
    const tris = [];
    const cdf = [];
    let totalW = 0;
    for (let t = 0; t < faces.length; t += 3) {
      const v0 = faces[t], v1 = faces[t + 1], v2 = faces[t + 2];
      const i0 = verts.get(v0), i1 = verts.get(v1), i2 = verts.get(v2);
      if (!i0 || !i1 || !i2) continue;
      const avgMask = (i0.mask + i1.mask + i2.mask) / 3;
      const avgGate = (i0.foldGate + i1.foldGate + i2.foldGate) / 3;
      if (avgMask <= 0.02 || avgGate <= 0.15) continue;

      const p0 = pt(v0), p1 = pt(v1), p2 = pt(v2);
      const area = 0.5 * len3(cross3(sub3(p1, p0), sub3(p2, p0)));
      if (area <= 1e-10) continue;
      const avgV = (i0.vNorm + i1.vNorm + i2.vNorm) / 3;
      // Extra density near the apex ridge so 140-145 deg abduction never opens a horizontal split
      const apexBoost = 1.0 + 1.65 * Math.exp(-0.5 * (avgV / 0.34) ** 2);
      const w = area * (0.25 + 0.75 * avgMask) * avgGate * apexBoost;
      totalW += w;
      tris.push({ v0, v1, v2, i0, i1, i2 });
      cdf.push(totalW);
    }
    if (!tris.length || totalW <= 0) continue;

    // Deterministic guide clump attractors inside the core fossa patch
    const clumpCount = 30;
    const clumps = [];
    for (let ci = 0; ci < clumpCount; ci++) {
      const ang = r() * TAU;
      const rad = Math.sqrt(r()) * 0.78;
      clumps.push({ u: Math.cos(ang) * rad * 0.85, v: Math.sin(ang) * rad });
    }

    let placed = 0;
    const maxAttempts = targetPerSide * 8;
    for (let attempt = 0; attempt < maxAttempts && placed < targetPerSide; attempt++) {
      const tri = tris[sampleCdf(cdf, r() * totalW)];
      let r1 = r(), r2 = r();
      if (r1 + r2 > 1) { r1 = 1 - r1; r2 = 1 - r2; }
      const b0 = 1 - r1 - r2, b1 = r1, b2 = r2;

      const { v0, v1, v2, i0, i1, i2 } = tri;
      const uNorm = b0 * i0.uNorm + b1 * i1.uNorm + b2 * i2.uNorm;
      const vNorm = b0 * i0.vNorm + b1 * i1.vNorm + b2 * i2.vNorm;
      const foldGate = b0 * i0.foldGate + b1 * i1.foldGate + b2 * i2.foldGate;
      if (foldGate < 0.22) continue;

      const pA = pt(v0), pB = pt(v1), pC = pt(v2);
      const p0 = [
        b0 * pA[0] + b1 * pB[0] + b2 * pC[0],
        b0 * pA[1] + b1 * pB[1] + b2 * pC[1],
        b0 * pA[2] + b1 * pB[2] + b2 * pC[2],
      ];

      // Organic noise-warped radial acceptance with ~8% sparse outer wisps up to rho = 1.16
      const warpN = (noise3(p0[0] * 85, p0[1] * 85, p0[2] * 85) - 0.5) * 0.28;
      const rho = Math.hypot(uNorm * (1 + 0.22 * Math.abs(vNorm)), vNorm) + warpN * 0.5;
      if (rho > 1.16) continue;
      const accept = rho < 0.62 ? 1.0 : rho < 0.96 ? (1.0 - smoothstep(0.62, 0.98, rho)) * 0.92 + 0.08 : (1.0 - smoothstep(0.96, 1.18, rho)) * 0.16;
      if (r() > accept) continue;

      const nA = nrm(v0), nB = nrm(v1), nC = nrm(v2);
      const n = norm3([
        b0 * nA[0] + b1 * nB[0] + b2 * nC[0],
        b0 * nA[1] + b1 * nB[1] + b2 * nC[1],
        b0 * nA[2] + b1 * nB[2] + b2 * nC[2],
      ]);

      // Local triangle tangent basis projected onto the skin plane
      let tAP = sub3(frontAP, scale3(n, dot3(frontAP, n)));
      if (len3(tAP) < 1e-4) tAP = sub3([0, 0, 1], scale3(n, n[2]));
      tAP = norm3(tAP);
      let tML = sub3(latML, scale3(n, dot3(latML, n)));
      if (len3(tML) < 1e-4) tML = cross3(n, tAP);
      tML = norm3(tML);

      // Inferior gravity vector projected onto skin tangent plane
      const grav = sub3([0, -1, 0], scale3(n, -n[1]));
      const gravLen = len3(grav);
      const gravT = gravLen > 1e-4 ? scale3(grav, 1 / gravLen) : scale3(tAP, 0);

      // Anatomical convergence bridging naturally across the vault crease
      let sweep = add3(
        add3(scale3(tML, -0.24 * vNorm), scale3(tAP, -0.24 * uNorm)),
        scale3(gravT, 0.42),
      );
      if (len3(sweep) < 1e-4) sweep = add3(tAP, scale3(tML, 0.15));
      sweep = norm3(sweep);

      // Pull gently toward nearest clump attractor
      let bestC = clumps[0], bestCd = Infinity;
      for (let ci = 0; ci < clumps.length; ci++) {
        const d2 = (clumps[ci].u - uNorm) ** 2 + (clumps[ci].v - vNorm) ** 2;
        if (d2 < bestCd) { bestCd = d2; bestC = clumps[ci]; }
      }
      let clumpDir = add3(scale3(tAP, bestC.u - uNorm), scale3(tML, bestC.v - vNorm));
      const clLen = len3(clumpDir);
      if (clLen > 1e-4) {
        clumpDir = scale3(clumpDir, 1 / clLen);
        sweep = norm3(add3(scale3(sweep, 1 - config.clumping * 0.45), scale3(clumpDir, config.clumping * 0.45)));
      }

      // Organic strand-to-strand angular disorder
      const sideOrtho = norm3(cross3(n, sweep));
      const jitterAng = (r() - 0.5) * (style === 'stubble' ? 0.55 : 0.95);
      const dirT = norm3(add3(scale3(sweep, Math.cos(jitterAng)), scale3(sideOrtho, Math.sin(jitterAng))));
      const binormT = norm3(cross3(n, dirT));

      // Peripheral grading: rim strands are naturally shorter & finer
      const rimGrade = 1 - smoothstep(0.55, 1.16, rho);
      const lenScale = (0.50 + 0.50 * rimGrade) * (0.72 + 0.56 * r());
      const strandLen = config.length * lenScale;
      const w0 = config.thickness * (0.70 + 0.30 * rimGrade) * (0.76 + 0.48 * r());

      const curlAmt = config.curl;
      const turns = style === 'stubble' ? 0 : (0.95 + 1.35 * r()) * curlAmt;
      const turnSign = r() < 0.5 ? -1 : 1;
      const curlAmp = style === 'stubble' ? 0 : (0.0018 + 0.0030 * r()) * scale * curlAmt * (style === 'trimmed' ? 0.65 : 1.0);
      const curlPhase = r() * TAU;

      let maxLift;
      if (style === 'stubble') maxLift = strandLen * 0.85;
      else if (style === 'trimmed') maxLift = Math.min(0.0075 * scale, strandLen * 0.55);
      else maxLift = Math.min(0.0135 * scale, strandLen * 0.38);

      const liftRatio = style === 'stubble' ? r.range(0.62, 0.90) : style === 'trimmed' ? r.range(0.32, 0.56) : r.range(0.22, 0.42);
      const tanAdv = style === 'stubble' ? strandLen * 0.45 : strandLen * (0.64 + 0.24 * (1 - clamp(curlAmt * 0.4, 0, 0.6)));
      const roll0 = r() * Math.PI;
      const twist = (r() - 0.5) * (style === 'stubble' ? 0.3 : 2.2);

      // Build 3D curve points; root seated 0.18 mm inside skin, all non-root points strictly >= 0.25 mm above skin
      const pts = [];
      pts.push(add3(p0, scale3(n, -0.00018)));
      for (let k = 1; k <= segs; k++) {
        const f = k / segs;
        const nLiftRaw = Math.sin(Math.min(1, f * 1.15) * Math.PI * 0.5) * Math.min(maxLift, strandLen * liftRatio);
        const droop = style === 'natural' || style === 'sparse' ? Math.max(0, f - 0.55) ** 2 * 0.0035 * scale : 0;
        const nOff = Math.max(0.00025, nLiftRaw - droop);

        const sEnv = 0.35 + 0.65 * Math.sin(Math.min(1, f * 0.95) * Math.PI * 0.5);
        const cAng = curlPhase + turnSign * f * turns * TAU;
        const latCurl = Math.sin(cAng) * curlAmp * sEnv * (0.45 + 0.55 * f);
        const fwdCurl = (Math.cos(cAng) - Math.cos(curlPhase)) * curlAmp * 0.52 * f;
        const sAdv = tanAdv * (f ** 0.96) + fwdCurl;

        pts.push([
          p0[0] + dirT[0] * sAdv + binormT[0] * latCurl + n[0] * nOff,
          p0[1] + dirT[1] * sAdv + binormT[1] * latCurl + n[1] * nOff,
          p0[2] + dirT[2] * sAdv + binormT[2] * latCurl + n[2] * nOff,
        ]);
      }

      // Per-strand linear melanin variation + probabilistic grey/silver strands for older adults
      const isGrey = config.greyShare > 0 && r() < config.greyShare;
      const toneJit = 0.82 + 0.34 * r();
      const greyVal = isGrey ? r.range(1.65, 2.35) : 1.0;

      // Identical exact barycentric bone weights assigned to EVERY vertex of the strand
      const skinPairs = blendRootSkinWeights(rig, v0, v1, v2, b0, b1, b2);
      const baseV = P.length / 3;
      const layerBase = clamp(0.18 + 0.52 * (1 - Math.min(1, rho)) + 0.30 * r(), 0.15, 0.95);

      for (let k = 0; k <= segs; k++) {
        const f = k / segs;
        const pk = pts[k];
        const prev = pts[Math.max(0, k - 1)];
        const next = pts[Math.min(segs, k + 1)];
        const tang = norm3(sub3(next, prev));

        let sideVec = cross3(tang, n);
        if (len3(sideVec) < 1e-4) sideVec = binormT;
        sideVec = norm3(sideVec);
        let ribN = norm3(cross3(sideVec, tang));
        if (dot3(ribN, n) < 0) { ribN = scale3(ribN, -1); sideVec = scale3(sideVec, -1); }

        // Progressive axial roll along the curl so ribbons read volumetrically from every camera angle
        const ang = roll0 + twist * f;
        const ca = Math.cos(ang), sa = Math.sin(ang);
        const sR = add3(scale3(sideVec, ca), scale3(ribN, sa));
        const nR = add3(scale3(ribN, ca), scale3(sideVec, -sa));

        // Width taper: pointed terminal tip for natural/sparse vs blunt cut tip for trimmed/stubble
        const hw = 0.5 * w0 * mix(1.0, tipRatio, f ** (style === 'natural' || style === 'sparse' ? 1.35 : 0.85));

        // Cylindrical edge normal tilt (+-42 deg) so strands never flatten into razor planes
        const tiltC = 0.743, tiltS = 0.669;
        const nL = norm3(add3(scale3(nR, tiltC), scale3(sR, -tiltS)));
        const nRt = norm3(add3(scale3(nR, tiltC), scale3(sR, tiltS)));

        P.push(
          pk[0] - sR[0] * hw, pk[1] - sR[1] * hw, pk[2] - sR[2] * hw,
          pk[0] + sR[0] * hw, pk[1] + sR[1] * hw, pk[2] + sR[2] * hw,
        );
        NR.push(nL[0], nL[1], nL[2], nRt[0], nRt[1], nRt[2]);
        UV.push(0, f, 1, f);

        const layerK = clamp(layerBase * (0.45 + 0.55 * f), 0.15, 1.0);
        HT.push(tang[0], tang[1], tang[2], layerK, tang[0], tang[1], tang[2], layerK);

        // Root AO -> mid melanin -> slightly warmer translucent tip
        const rootAo = 0.60 + 0.40 * smoothstep(0.0, 0.34, f);
        const tipWarm = 1.0 + 0.12 * smoothstep(0.55, 1.0, f);
        const cr = (isGrey ? 0.62 * greyVal : toneJit) * rootAo * tipWarm;
        const cg = (isGrey ? 0.61 * greyVal : toneJit * (0.98 + 0.02 * f)) * rootAo * (1.0 + 0.09 * smoothstep(0.55, 1.0, f));
        const cb = (isGrey ? 0.60 * greyVal : toneJit * 0.94) * rootAo * (1.0 + 0.04 * smoothstep(0.55, 1.0, f));
        C.push(cr, cg, cb, cr, cg, cb);

        SK.push(skinPairs, skinPairs);

        if (k > 0) {
          const a = baseV + (k - 1) * 2;
          IDX.push(a, a + 1, a + 2, a + 1, a + 3, a + 2);
        }
      }

      anchorIdxArr.push(v0, v1, v2);
      anchorBaryArr.push(b0, b1, b2);
      strandVertsArr.push(baseV, P.length / 3);
      strandCount++;
      placed++;
    }
  }

  if (!strandCount || !IDX.length) {
    return { geometry: null, anchors: null, strandCount: 0, tipWidthRatio: tipRatio };
  }

  const nv = P.length / 3;
  const si = new Uint16Array(nv * 4), sw = new Float32Array(nv * 4);
  SK.forEach((pairs, i) => writeSkin(si, sw, i, pairs));

  const g = new THREE.BufferGeometry();
  const posArr = new Float32Array(P);
  g.setAttribute('position', new THREE.BufferAttribute(posArr, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(NR, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(UV, 2));
  g.setAttribute('color', new THREE.Float32BufferAttribute(C, 3));
  g.setAttribute('hairTang', new THREE.Float32BufferAttribute(HT, 4));
  g.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(si, 4));
  g.setAttribute('skinWeight', new THREE.Float32BufferAttribute(sw, 4));
  g.setIndex(new THREE.Uint32BufferAttribute(IDX, 1));
  g.userData.basePos = posArr.slice();
  g.userData.tipWidthRatio = tipRatio;

  const anchors = {
    count: strandCount,
    anchorIdx: Uint32Array.from(anchorIdxArr),
    anchorBary: Float32Array.from(anchorBaryArr),
    strandVerts: Uint32Array.from(strandVertsArr),
    basePos: posArr.slice(),
  };

  return { geometry: g, anchors, strandCount, tipWidthRatio: tipRatio };
}

// ---------------------------------------------------------------------------
// Controller: Live Grooming, Skin Uniforms, Sleeve Occlusion & Correctives
// ---------------------------------------------------------------------------

function isSleeveCoveringAxilla(outfit) {
  const topSleeve = TOPS[outfit?.top?.type]?.sleeve ?? -1;
  const innerSleeve = TOPS[outfit?.inner?.type]?.sleeve ?? -1;
  return topSleeve > 0 || innerSleeve > 0;
}

function skinUniformValuesFor(config, hairColor) {
  const s = config?.style ?? 'none';
  let stipple = 0, rootShade = 0, crease = 0.58;
  const densFactor = clamp(config?.density ?? 0, 0, 1.5);
  const fShadow = clamp(config?.follicleShadow ?? 0.5, 0, 1.2);
  if (s === 'natural') {
    stipple = 0.34 * fShadow * (0.65 + 0.35 * densFactor);
    rootShade = 0.38 * fShadow * (0.60 + 0.40 * densFactor);
  } else if (s === 'trimmed') {
    stipple = 0.48 * fShadow * (0.65 + 0.35 * densFactor);
    rootShade = 0.34 * fShadow * (0.60 + 0.40 * densFactor);
  } else if (s === 'stubble') {
    stipple = 0.92 * fShadow * (0.65 + 0.35 * densFactor);
    rootShade = 0.48 * fShadow * (0.60 + 0.40 * densFactor);
  } else if (s === 'shaved') {
    stipple = 0.68 * fShadow;
    rootShade = 0.28 * fShadow;
  } else if (s === 'sparse') {
    stipple = 0.22 * fShadow;
    rootShade = 0.18 * fShadow;
  } else {
    stipple = 0;
    rootShade = 0;
    crease = 0.52;
  }
  const lum = 0.2126 * hairColor.r + 0.7152 * hairColor.g + 0.0722 * hairColor.b;
  const darkness = clamp(1.0 - lum * 1.15, 0.25, 1.0);
  return {
    styleVec: [stipple, rootShade, crease, darkness],
    color: hairColor.clone().multiplyScalar(0.58),
  };
}

/**
 * Create a live controller managing `character.meshes.axillaHair`, axillary skin shader uniforms,
 * clothing sleeve occlusion, live style updates, and WASM joint corrective displacement lockstep.
 */
export function createAxillaHairController(people, character, initialOverrides = null) {
  let config = decodeAxillaHair(character.person, character._dna, initialOverrides);
  if (!config) {
    config = {
      style: 'none', seed: 1, density: 0, length: 0, thickness: 0, spread: 1,
      curl: 0, clumping: 0, follicleShadow: 0, greyShare: 0, color: null,
      ignoreSleeves: false, hidden: true,
    };
  }
  let frames = character._axillaFrames ?? null;
  let mesh = null;
  let anchors = null;
  let strandCount = 0;
  let lastTipWidthRatio = 0;
  let lastSpread = frames?.left?.rAP ? config.spread : -1;

  function ensureFrames() {
    if (!character.person?.shape) return null;
    if (frames && Math.abs(lastSpread - config.spread) < 1e-4) return frames;
    const rigRef = character.rest?.joints ? { ...people.rig, _lastRestJoints: character.rest.joints } : people.rig;
    const restNormals = character.rest?.normals ?? computeNormals(character.rest.positions, people.faces);
    frames = {
      left: axillaFrame(character.rest.positions, people.faces, rigRef, 'left', { spread: config.spread, restNormals }),
      right: axillaFrame(character.rest.positions, people.faces, rigRef, 'right', { spread: config.spread, restNormals }),
    };
    character._axillaFrames = frames;
    lastSpread = config.spread;
    return frames;
  }

  function pushSkinUniforms(hairColor) {
    const bodyMat = character.meshes?.body?.material;
    const u = bodyMat?.userData?.uniforms;
    if (!u) return;
    const { styleVec, color } = skinUniformValuesFor(config, hairColor);
    if (u.uAxillaStyle?.value) u.uAxillaStyle.value.set(styleVec[0], styleVec[1], styleVec[2], styleVec[3]);
    if (u.uAxillaColor?.value) u.uAxillaColor.value.copy(color);
  }

  function disposeMesh() {
    if (!mesh) return;
    mesh.removeFromParent();
    mesh.geometry?.dispose();
    mesh.customDepthMaterial?.dispose?.();
    mesh.material?.dispose?.();
    mesh = null;
    anchors = null;
    strandCount = 0;
    if (character.meshes?.axillaHair) delete character.meshes.axillaHair;
  }

  function rebuild() {
    disposeMesh();
    const hairColor = resolveAxillaHairColor(character.params, config);
    pushSkinUniforms(hairColor);

    const activeFrames = ensureFrames();
    if (!activeFrames || config.style === 'none' || config.style === 'shaved' || config.density <= 0.01 || config.length <= 1e-5) {
      lastTipWidthRatio = 0;
      return null;
    }

    const built = buildAxillaHairGeometry(
      people,
      character.rest.positions,
      activeFrames,
      config,
      character.rest.normals,
    );
    anchors = built.anchors;
    strandCount = built.strandCount;
    lastTipWidthRatio = built.tipWidthRatio;
    if (!built.geometry) return null;

    const mat = createAxillaHairMaterial(hairColor);
    mesh = skinned(built.geometry, mat, character.skeleton, 'axillaHair');
    mesh.customDepthMaterial = makeNoShadowDepth();
    mesh.castShadow = false;
    mesh.receiveShadow = true;
    mesh.frustumCulled = false;
    mesh.userData.strandCount = strandCount;
    mesh.userData.tipWidthRatio = lastTipWidthRatio;

    character.rig.add(mesh);
    character.meshes.axillaHair = mesh;
    updateClothing(character.outfit);
    return mesh;
  }

  function updateClothing(outfit = character.outfit) {
    if (!mesh) return;
    const covered = !config.ignoreSleeves && isSleeveCoveringAxilla(outfit);
    mesh.visible = !covered && !config.hidden && strandCount > 0;
  }

  function syncCorrectives(before, P0) {
    if (!mesh || !anchors || !before || !P0) return;
    const pos = mesh.geometry.getAttribute('position');
    const A = pos.array;
    const { count, anchorIdx, anchorBary, strandVerts, basePos } = anchors;
    for (let s = 0; s < count; s++) {
      const i3 = s * 3;
      const v0 = anchorIdx[i3] * 3;
      const v1 = anchorIdx[i3 + 1] * 3;
      const v2 = anchorIdx[i3 + 2] * 3;
      const b0 = anchorBary[i3];
      const b1 = anchorBary[i3 + 1];
      const b2 = anchorBary[i3 + 2];
      const dx = b0 * (before[v0] - P0[v0]) + b1 * (before[v1] - P0[v1]) + b2 * (before[v2] - P0[v2]);
      const dy = b0 * (before[v0 + 1] - P0[v0 + 1]) + b1 * (before[v1 + 1] - P0[v1 + 1]) + b2 * (before[v2 + 1] - P0[v2 + 1]);
      const dz = b0 * (before[v0 + 2] - P0[v0 + 2]) + b1 * (before[v1 + 2] - P0[v1 + 2]) + b2 * (before[v2 + 2] - P0[v2 + 2]);
      const vStart = strandVerts[s * 2];
      const vEnd = strandVerts[s * 2 + 1];
      for (let v = vStart; v < vEnd; v++) {
        const vo = v * 3;
        A[vo] = basePos[vo] + dx;
        A[vo + 1] = basePos[vo + 1] + dy;
        A[vo + 2] = basePos[vo + 2] + dz;
      }
    }
    pos.needsUpdate = true;
  }

  function resetRest() {
    if (!mesh || !anchors) return;
    const pos = mesh.geometry.getAttribute('position');
    pos.array.set(anchors.basePos);
    pos.needsUpdate = true;
  }

  function set(overrides) {
    const prevColor = config.color;
    const prevSeed = config.seed;
    const nextOv = typeof overrides === 'object' && overrides !== null
      ? { seed: prevSeed, ...(overrides.color === undefined && prevColor ? { color: prevColor } : {}), ...overrides }
      : overrides;
    const next = decodeAxillaHair(character.person, character._dna, nextOv);
    if (!next) return config;
    const prevSpread = config.spread;
    config = next;
    character.person.axillaHair = config;
    // Update body geometry axillaCoord if spread changed noticeably
    if (Math.abs(config.spread - prevSpread) > 0.02 && character.meshes?.body?.geometry && character.rest?.positions) {
      const trunkAttr = character.meshes.body.geometry.getAttribute('axillaCoord');
      if (trunkAttr && character._trunkSource) {
        const updated = buildAxillaSkinData(
          character._trunkSource,
          character.rest.positions,
          people.faces,
          people.rig,
          null,
          null,
          character.person,
          config,
          character.rest.joints,
        );
        trunkAttr.array.set(updated.axillaCoord);
        trunkAttr.needsUpdate = true;
        frames = updated.frames;
        character._axillaFrames = frames;
        lastSpread = config.spread;
      }
    }
    rebuild();
    return config;
  }

  rebuild();

  return {
    get config() { return config; },
    get mesh() { return mesh; },
    get frames() { return frames; },
    get anchors() { return anchors; },
    get strandCount() { return strandCount; },
    get tipWidthRatio() { return lastTipWidthRatio; },
    set,
    updateClothing,
    syncCorrectives,
    resetRest,
    rebuild,
    dispose: disposeMesh,
  };
}
