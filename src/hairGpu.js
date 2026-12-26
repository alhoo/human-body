// GPU guide-texture ribbon deformation & high-detail camera-facing micro-strand tier (Phases 6.1 & 7).
//
// Eliminates the 8-9 ms per-frame CPU `draw()` loop and 118k-vertex buffer upload:
//   1. `GuideStateTexture`: packs `count` guides x `n` points of positions + 3x3 Bishop frames into
//      an `RGBAFloatType` DataTexture (`width = n * 4`, `height = count`, ~140 KB) updated in < 0.08 ms.
//   2. `attachGpuGuideDeformation`: attaches static K=3 guide binding attributes (`aGuideIdx`, `aGuideShare`,
//      `aGuideAt`, `aGuideOff0..2`, `aGuideGap`, `aRibbonSide`, `aRibbonUp`) to card meshes and reconstructs
//      world/object positions, normals, tangents, and sub-guide wind tip-flutter entirely in the vertex shader.
//   3. `buildGpuHairStrands`: generates 50k-100k individual guide-interpolated micro-strands expanded to
//      camera-facing ribbons in the vertex shader with sub-pixel screen-width clamping + alpha-to-coverage
//      energy-conserving coverage compensation (zero card edges in 30 cm portrait close-ups).

import * as THREE from 'three';
import { rng, clamp, smoothstep } from './vendor/geometry.js';
import { calmHair } from './vendor/hairline.js';
import { greyFractionForAge, inferMelaninFromColor, melaninToLinearRgb } from './hairLook.js';

export class GuideStateTexture {
  constructor(count, n) {
    this.count = count;
    this.n = n;
    this.width = n * 4;
    this.height = Math.max(1, count);
    this.data = new Float32Array(this.width * this.height * 4);
    const tex = new THREE.DataTexture(this.data, this.width, this.height, THREE.RGBAFormat, THREE.FloatType);
    tex.magFilter = THREE.NearestFilter;
    tex.minFilter = THREE.NearestFilter;
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.generateMipmaps = false;
    tex.needsUpdate = true;
    this.texture = tex;
  }

  /** Pack `strands.x` and `strands.frames` into `this.data` (< 0.08 ms for 120 x 22 guides). */
  updateFromStrands(strands) {
    const { count, n, width, data } = this;
    const S = n - 1;
    const X = strands.x, F = strands.frames, H = strands.h;
    for (let s = 0; s < count; s++) {
      const rowBase = s * width * 4;
      const h = H[s];
      for (let i = 0; i < n; i++) {
        const dst = rowBase + i * 16;
        const xo = (s * n + i) * 3;
        data[dst] = X[xo];
        data[dst + 1] = X[xo + 1];
        data[dst + 2] = X[xo + 2];
        data[dst + 3] = h;

        const j = i < S ? i : S - 1;
        const fo = (s * S + j) * 9;
        data[dst + 4] = F[fo];
        data[dst + 5] = F[fo + 1];
        data[dst + 6] = F[fo + 2];
        data[dst + 7] = 0;

        data[dst + 8] = F[fo + 3];
        data[dst + 9] = F[fo + 4];
        data[dst + 10] = F[fo + 5];
        data[dst + 11] = 0;

        data[dst + 12] = F[fo + 6];
        data[dst + 13] = F[fo + 7];
        data[dst + 14] = F[fo + 8];
        data[dst + 15] = 0;
      }
    }
    this.texture.needsUpdate = true;
  }

  dispose() {
    this.texture.dispose();
  }
}

const GPU_GUIDE_PARS_GLSL = /* glsl */`
uniform sampler2D uHairGuideTex;
uniform vec2 uHairGuideDim; // (nPoints, nGuides)
uniform vec4 uHairWindVec;  // (wx, wy, wz, flutterAmp)
uniform float uHairTime;

attribute vec3 aGuideIdx;
attribute vec3 aGuideShare;
attribute vec3 aGuideAt;
attribute vec3 aGuideOff0;
attribute vec3 aGuideOff1;
attribute vec3 aGuideOff2;
attribute vec3 aGuideGap;
attribute vec4 aRibbonSide; // xyz = local half-width vector, w = -1 or +1
attribute vec3 aRibbonUp;

vec3 hbFetchGuidePos( float s, float i ) {
  float u = ( i * 4.0 + 0.5 ) / ( uHairGuideDim.x * 4.0 );
  float v = ( s + 0.5 ) / uHairGuideDim.y;
  return texture2D( uHairGuideTex, vec2( u, v ) ).xyz;
}

mat3 hbFetchGuideFrame( float s, float j ) {
  float base = j * 4.0;
  float invW = 1.0 / ( uHairGuideDim.x * 4.0 );
  float v = ( s + 0.5 ) / uHairGuideDim.y;
  vec3 t = texture2D( uHairGuideTex, vec2( ( base + 1.5 ) * invW, v ) ).xyz;
  vec3 u = texture2D( uHairGuideTex, vec2( ( base + 2.5 ) * invW, v ) ).xyz;
  vec3 b = texture2D( uHairGuideTex, vec2( ( base + 3.5 ) * invW, v ) ).xyz;
  return mat3( t, u, b );
}

vec3 hbEvalBoundCentre( float uShift, out mat3 primaryFrame ) {
  float Smax = uHairGuideDim.x - 1.0;
  vec3 sumPos = vec3( 0.0 );
  float sumW = 0.0;
  vec3 anchor0 = vec3( 0.0 );
  primaryFrame = mat3( 1.0 );

  for ( int k = 0; k < 3; k++ ) {
    float w = k == 0 ? aGuideShare.x : ( k == 1 ? aGuideShare.y : aGuideShare.z );
    if ( w < 0.015 ) continue;
    float s = k == 0 ? aGuideIdx.x : ( k == 1 ? aGuideIdx.y : aGuideIdx.z );
    float uRaw = ( k == 0 ? aGuideAt.x : ( k == 1 ? aGuideAt.y : aGuideAt.z ) ) + uShift;
    float u = clamp( uRaw, 0.0, Smax - 0.0001 );
    float j = floor( u );
    float t = u - j;
    vec3 p0 = hbFetchGuidePos( s, j );
    vec3 p1 = hbFetchGuidePos( s, min( Smax, j + 1.0 ) );

    if ( k == 0 ) {
      anchor0 = p0;
    } else {
      float gap0 = k == 1 ? aGuideGap.y : aGuideGap.z;
      float away = abs( length( p0 - anchor0 ) - gap0 );
      if ( away > 0.012 ) {
        w *= clamp( 1.0 - ( away - 0.012 ) / 0.03, 0.0, 1.0 );
        if ( w < 0.01 ) continue;
      }
    }

    float c = clamp( u - 0.5, 0.0, max( 0.0, Smax - 1.0001 ) );
    float q = floor( c );
    float m = c - q;
    mat3 F0 = hbFetchGuideFrame( s, q );
    mat3 F1 = hbFetchGuideFrame( s, min( Smax - 1.0, q + 1.0 ) );
    mat3 F = F0 * ( 1.0 - m ) + F1 * m;
    if ( k == 0 ) primaryFrame = F;

    vec3 off = k == 0 ? aGuideOff0 : ( k == 1 ? aGuideOff1 : aGuideOff2 );
    vec3 pos = mix( p0, p1, t ) + F * off;
    sumPos += w * pos;
    sumW += w;
  }
  return sumPos / max( 1e-5, sumW );
}

vec3 hbTipFlutter( vec3 pos, float uNorm, float seed ) {
  float amp = uHairWindVec.w * smoothstep( 0.25, 1.0, uNorm );
  if ( amp <= 1e-5 ) return vec3( 0.0 );
  float ph = uHairTime * 11.5 + seed * 19.7 + dot( pos, vec3( 23.0, 17.0, 29.0 ) );
  vec3 wave = vec3( sin( ph ), cos( ph * 1.31 + 1.1 ) * 0.55, cos( ph * 0.87 + 2.4 ) );
  return wave * amp;
}
`;

/**
 * Attach static K=3 guide binding attributes and vertex-shader deformation to drawn hair card meshes.
 * Returns `{ guideTex, uniforms, update(strands, windVec, time), dispose() }`.
 */
export function attachGpuGuideDeformation(drawnMeshes, bind, strands, { flutterScale = 0.0018 } = {}) {
  const guideTex = new GuideStateTexture(strands.count, strands.n);
  guideTex.updateFromStrands(strands);

  const sharedUniforms = {
    uHairGuideTex: { value: guideTex.texture },
    uHairGuideDim: { value: new THREE.Vector2(strands.n, strands.count) },
    uHairWindVec: { value: new THREE.Vector4(0, 0, 0, 0) },
    uHairTime: { value: 0 },
  };

  // Build per-mesh vertex attributes from `bind`
  const K = 3;
  const rows = bind.pair.length;
  const perMesh = drawnMeshes.map((m) => {
    const vCount = m.geometry.getAttribute('position').count;
    return {
      mesh: m,
      idx: new Float32Array(vCount * 3),
      share: new Float32Array(vCount * 3),
      at: new Float32Array(vCount * 3),
      off0: new Float32Array(vCount * 3),
      off1: new Float32Array(vCount * 3),
      off2: new Float32Array(vCount * 3),
      gap: new Float32Array(vCount * 3),
      side: new Float32Array(vCount * 4),
      up: new Float32Array(vCount * 3),
    };
  });

  for (let r = 0; r < rows; r++) {
    const target = perMesh[bind.mesh[r]];
    if (!target) continue;
    const pair = bind.pair[r];
    for (let sideIdx = 0; sideIdx < 2; sideIdx++) {
      const v = pair * 2 + sideIdx;
      const v3 = v * 3, v4 = v * 4;
      for (let k = 0; k < K; k++) {
        target.idx[v3 + k] = bind.guide[r * K + k];
        target.share[v3 + k] = bind.share[r * K + k];
        target.at[v3 + k] = bind.at[r * K + k];
        target.gap[v3 + k] = bind.gap[r * K + k];
      }
      target.off0[v3] = bind.off[(r * K + 0) * 3];
      target.off0[v3 + 1] = bind.off[(r * K + 0) * 3 + 1];
      target.off0[v3 + 2] = bind.off[(r * K + 0) * 3 + 2];

      target.off1[v3] = bind.off[(r * K + 1) * 3];
      target.off1[v3 + 1] = bind.off[(r * K + 1) * 3 + 1];
      target.off1[v3 + 2] = bind.off[(r * K + 1) * 3 + 2];

      target.off2[v3] = bind.off[(r * K + 2) * 3];
      target.off2[v3 + 1] = bind.off[(r * K + 2) * 3 + 1];
      target.off2[v3 + 2] = bind.off[(r * K + 2) * 3 + 2];

      target.side[v4] = bind.half[r * 3];
      target.side[v4 + 1] = bind.half[r * 3 + 1];
      target.side[v4 + 2] = bind.half[r * 3 + 2];
      target.side[v4 + 3] = sideIdx === 0 ? -1 : 1;

      const uo = r * 6 + sideIdx * 3;
      target.up[v3] = bind.up[uo];
      target.up[v3 + 1] = bind.up[uo + 1];
      target.up[v3 + 2] = bind.up[uo + 2];
    }
  }

  const ownedMaterials = [];
  for (const pm of perMesh) {
    const g = pm.mesh.geometry;
    g.setAttribute('aGuideIdx', new THREE.Float32BufferAttribute(pm.idx, 3));
    g.setAttribute('aGuideShare', new THREE.Float32BufferAttribute(pm.share, 3));
    g.setAttribute('aGuideAt', new THREE.Float32BufferAttribute(pm.at, 3));
    g.setAttribute('aGuideOff0', new THREE.Float32BufferAttribute(pm.off0, 3));
    g.setAttribute('aGuideOff1', new THREE.Float32BufferAttribute(pm.off1, 3));
    g.setAttribute('aGuideOff2', new THREE.Float32BufferAttribute(pm.off2, 3));
    g.setAttribute('aGuideGap', new THREE.Float32BufferAttribute(pm.gap, 3));
    g.setAttribute('aRibbonSide', new THREE.Float32BufferAttribute(pm.side, 4));
    g.setAttribute('aRibbonUp', new THREE.Float32BufferAttribute(pm.up, 3));

    const baseMat = pm.mesh.material;
    const gpuMat = baseMat.clone();
    const prevCompile = baseMat.onBeforeCompile;
    gpuMat.onBeforeCompile = (shader, renderer) => {
      if (prevCompile) prevCompile(shader, renderer);
      Object.assign(shader.uniforms, sharedUniforms);
      shader.vertexShader = shader.vertexShader
        .replace('#include <common>', `#include <common>\n${GPU_GUIDE_PARS_GLSL}`)
        .replace('#include <beginnormal_vertex>', /* glsl */`
          mat3 hbFrameC;
          vec3 hbCentre = hbEvalBoundCentre( 0.0, hbFrameC );
          mat3 hbFrameM, hbFrameP;
          vec3 hbCentreM = hbEvalBoundCentre( -0.35, hbFrameM );
          vec3 hbCentreP = hbEvalBoundCentre( 0.35, hbFrameP );
          vec3 hbTang = normalize( hbCentreP - hbCentreM + vec3( 1e-7, 0.0, 0.0 ) );
          vec3 objectNormal = normalize( hbFrameC * aRibbonUp );
          #ifdef USE_TANGENT
            vec3 objectTangent = vec3( tangent.xyz );
          #endif
        `)
        .replace('vec3 hairObjTang = hairTang.xyz;', 'vec3 hairObjTang = hbTang;')
        .replace('#include <begin_vertex>', /* glsl */`
          vec3 hbHalf = hbFrameC * aRibbonSide.xyz;
          float hbWide = length( hbHalf );
          hbHalf -= hbTang * dot( hbHalf, hbTang );
          hbHalf *= hbWide / max( 1e-6, length( hbHalf ) );
          float hbUNorm = clamp( aGuideAt.x / max( 1.0, uHairGuideDim.x - 1.0 ), 0.0, 1.0 );
          vec3 hbFlut = hbTipFlutter( hbCentre, hbUNorm, aGuideIdx.x );
          vec3 transformed = hbCentre + hbFlut + hbHalf * aRibbonSide.w;
        `);
    };
    gpuMat.customProgramCacheKey = () => `${baseMat.customProgramCacheKey ? baseMat.customProgramCacheKey() : 'hb-hair'}-gpu-deform`;
    pm.mesh.material = gpuMat;
    ownedMaterials.push(gpuMat);

    if (pm.mesh.customDepthMaterial) {
      const depthMat = pm.mesh.customDepthMaterial.clone();
      depthMat.onBeforeCompile = (shader) => {
        Object.assign(shader.uniforms, sharedUniforms);
        shader.vertexShader = shader.vertexShader
          .replace('#include <common>', `#include <common>\n${GPU_GUIDE_PARS_GLSL}`)
          .replace('#include <begin_vertex>', /* glsl */`
            mat3 hbFrameC, hbFrameM, hbFrameP;
            vec3 hbCentre = hbEvalBoundCentre( 0.0, hbFrameC );
            vec3 hbCentreM = hbEvalBoundCentre( -0.35, hbFrameM );
            vec3 hbCentreP = hbEvalBoundCentre( 0.35, hbFrameP );
            vec3 hbTang = normalize( hbCentreP - hbCentreM + vec3( 1e-7, 0.0, 0.0 ) );
            vec3 hbHalf = hbFrameC * aRibbonSide.xyz;
            float hbWide = length( hbHalf );
            hbHalf -= hbTang * dot( hbHalf, hbTang );
            hbHalf *= hbWide / max( 1e-6, length( hbHalf ) );
            float hbUNorm = clamp( aGuideAt.x / max( 1.0, uHairGuideDim.x - 1.0 ), 0.0, 1.0 );
            vec3 transformed = hbCentre + hbTipFlutter( hbCentre, hbUNorm, aGuideIdx.x ) + hbHalf * aRibbonSide.w;
          `);
      };
      depthMat.customProgramCacheKey = () => 'hb-hair-depth-gpu-deform';
      pm.mesh.customDepthMaterial = depthMat;
      ownedMaterials.push(depthMat);
    }
  }

  return {
    guideTex,
    uniforms: sharedUniforms,
    update(curStrands, windVec = null, time = 0) {
      curStrands.carry(curStrands.x, curStrands.frames, curStrands.head);
      guideTex.updateFromStrands(curStrands);
      sharedUniforms.uHairTime.value = time;
      if (windVec) {
        const sp = Math.hypot(windVec[0], windVec[1], windVec[2]);
        const amp = Math.min(0.008, sp * flutterScale * 0.25);
        sharedUniforms.uHairWindVec.value.set(windVec[0], windVec[1], windVec[2], amp);
      } else {
        sharedUniforms.uHairWindVec.value.set(0, 0, 0, 0);
      }
    },
    dispose() {
      guideTex.dispose();
      for (const m of ownedMaterials) m.dispose();
    },
  };
}

/**
 * Phase 7 High-Detail Render Tier: build 50k-100k camera-facing guide-interpolated micro-strands
 * with sub-pixel screen-space minimum-width clamping + MSAA alpha-to-coverage compensation.
 */
export function buildGpuHairStrands(character, strands, {
  strandCount = 52000,
  segments = null,
  fiberRadius = 0.000055, // 110 um fine micro-lock / fiber bundle
  minPixelWidth = 0.85,
  guideTex = null,
  seed = 7319,
} = {}) {
  const groom = character.hairGroom;
  if (!groom || groom.empty || !strands || strands.count < 1) return null;

  const ownedTex = !guideTex;
  const gTex = guideTex ?? new GuideStateTexture(strands.count, strands.n);
  if (ownedTex) gTex.updateFromStrands(strands);

  const gCount = strands.count, nPts = strands.n, S = nPts - 1;
  const segs = segments ?? Math.min(14, Math.max(5, Math.round(nPts * 0.72)));
  const rowsPerStrand = segs + 1;
  const r = rng(((character.params?.seed || 1) * 2654435761 + seed) >>> 0 || 17);

  // Group guides by groom group so scalp, ponytail, and bun micro-strands never cross-interpolate!
  const guideGroups = groom.guides?.group ?? new Uint8Array(gCount);
  const byGroup = new Map();
  for (let s = 0; s < gCount; s++) {
    const grp = guideGroups[Math.min(s, guideGroups.length - 1)] ?? 0;
    if (!byGroup.has(grp)) byGroup.set(grp, []);
    byGroup.get(grp).push(s);
  }
  const groupEntries = [...byGroup.entries()];

  // Precompute pairwise guide rest root positions for K=3 local neighborhood selection
  const rootPos = new Float32Array(gCount * 3);
  for (let s = 0; s < gCount; s++) {
    rootPos[s * 3] = strands.rest[s * nPts * 3];
    rootPos[s * 3 + 1] = strands.rest[s * nPts * 3 + 1];
    rootPos[s * 3 + 2] = strands.rest[s * nPts * 3 + 2];
  }

  const neighbors = new Int32Array(gCount * 3);
  for (const [, list] of groupEntries) {
    for (const s of list) {
      let b1 = s, b2 = s, d1 = 1e9, d2 = 1e9;
      const sx = rootPos[s * 3], sy = rootPos[s * 3 + 1], sz = rootPos[s * 3 + 2];
      for (const q of list) {
        if (q === s) continue;
        const d = (rootPos[q * 3] - sx) ** 2 + (rootPos[q * 3 + 1] - sy) ** 2 + (rootPos[q * 3 + 2] - sz) ** 2;
        if (d < d1) { d2 = d1; b2 = b1; d1 = d; b1 = q; }
        else if (d < d2) { d2 = d; b2 = q; }
      }
      neighbors[s * 3] = s;
      neighbors[s * 3 + 1] = b1;
      neighbors[s * 3 + 2] = b2;
    }
  }

  // Biophysical melanin + age-driven greying per micro-strand
  const hex = character.params?.hair?.color || '#1d1512';
  const explicitMelanin = character.params?.hair?.eumelanin !== undefined || character.params?.hair?.pheomelanin !== undefined;
  const melanin = inferMelaninFromColor(explicitMelanin ? character.params.hair : hex);
  const baseRgb = explicitMelanin
    ? melaninToLinearRgb(melanin.eumelanin, melanin.pheomelanin)
    : new THREE.Color().fromArray(calmHair(new THREE.Color(hex).toArray()))
      .multiplyScalar(1.18)
      .lerp(new THREE.Color(0x20140e), 0.12)
      .toArray();
  const age = character.person?.age ?? character.params?.age ?? 30;
  const greyFrac = greyFractionForAge(age, character.params?.hair?.greyFraction ?? null);

  const actualStrands = Math.max(64, strandCount);
  const totalVerts = actualStrands * rowsPerStrand * 2;
  const totalTris = actualStrands * segs * 2;

  const pos = new Float32Array(totalVerts * 3); // placeholder rest bounds
  const aGuideIdx = new Float32Array(totalVerts * 3);
  const aGuideShare = new Float32Array(totalVerts * 3);
  const aStrandParam = new Float32Array(totalVerts * 4); // (uSeg, side, radius, frizzSeed)
  const aStrandOff = new Float32Array(totalVerts * 3); // local radial offset in primary guide frame
  const color = new Float32Array(totalVerts * 3);
  const index = new Uint32Array(totalTris * 3);

  let vCursor = 0, iCursor = 0;
  for (let st = 0; st < actualStrands; st++) {
    const s0 = st % gCount;
    const s1 = neighbors[s0 * 3 + 1], s2 = neighbors[s0 * 3 + 2];
    // Dirichlet-like barycentric weights biased slightly toward primary guide for crisp clumping
    let w0 = 0.35 + 0.65 * r(), w1 = r() * 0.65, w2 = r() * 0.55;
    if (s1 === s0) w1 = 0;
    if (s2 === s0 || s2 === s1) w2 = 0;
    const wSum = w0 + w1 + w2 || 1;
    w0 /= wSum; w1 /= wSum; w2 /= wSum;

    const ang = r() * Math.PI * 2;
    const spreadR = 0.0048 * Math.sqrt(r());
    const ox = Math.cos(ang) * spreadR, oy = Math.sin(ang) * spreadR;
    const lenScale = 0.78 + 0.24 * r();
    const isGrey = greyFrac > 0 && r() < greyFrac;
    const shadeJit = 0.78 + 0.36 * r();
    const cr = (isGrey ? 0.74 : baseRgb[0]) * shadeJit;
    const cg = (isGrey ? 0.73 : baseRgb[1]) * shadeJit;
    const cb = (isGrey ? 0.71 : baseRgb[2]) * shadeJit;
    const frizzSeed = r();
    const rad0 = fiberRadius * (0.82 + 0.36 * r());

    const baseVert = vCursor;
    for (let row = 0; row < rowsPerStrand; row++) {
      const t = row / segs;
      const u = Math.min(S - 1e-4, t * S * lenScale);
      const clumpEnv = 1 - 0.45 * smoothstep(0.08, 0.72, t) + 0.35 * smoothstep(0.75, 1.0, t);
      const taper = Math.max(0.18, 1 - 0.82 * (t ** 1.85));
      const rootGrow = 0.68 + 0.32 * smoothstep(0, 0.14, t);
      const j = Math.floor(u), frac = u - j;
      const ro = (s0 * nPts + j) * 3;
      const rx = strands.rest[ro] + (strands.rest[ro + 3] - strands.rest[ro]) * frac;
      const ry = strands.rest[ro + 1] + (strands.rest[ro + 4] - strands.rest[ro + 1]) * frac;
      const rz = strands.rest[ro + 2] + (strands.rest[ro + 5] - strands.rest[ro + 2]) * frac;

      for (let sideIdx = 0; sideIdx < 2; sideIdx++) {
        const v3 = vCursor * 3, v4 = vCursor * 4;
        pos[v3] = rx; pos[v3 + 1] = ry; pos[v3 + 2] = rz;
        aGuideIdx[v3] = s0; aGuideIdx[v3 + 1] = s1; aGuideIdx[v3 + 2] = s2;
        aGuideShare[v3] = w0; aGuideShare[v3 + 1] = w1; aGuideShare[v3 + 2] = w2;
        aStrandParam[v4] = u;
        aStrandParam[v4 + 1] = sideIdx === 0 ? -1 : 1;
        aStrandParam[v4 + 2] = rad0 * taper;
        aStrandParam[v4 + 3] = frizzSeed;
        aStrandOff[v3] = 0;
        aStrandOff[v3 + 1] = ox * clumpEnv;
        aStrandOff[v3 + 2] = oy * clumpEnv;
        color[v3] = cr * rootGrow;
        color[v3 + 1] = cg * rootGrow;
        color[v3 + 2] = cb * rootGrow;
        vCursor++;
      }

      if (row > 0) {
        const v0 = baseVert + (row - 1) * 2;
        index[iCursor++] = v0;
        index[iCursor++] = v0 + 1;
        index[iCursor++] = v0 + 2;
        index[iCursor++] = v0 + 1;
        index[iCursor++] = v0 + 3;
        index[iCursor++] = v0 + 2;
      }
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('color', new THREE.Float32BufferAttribute(color, 3));
  geo.setAttribute('aGuideIdx', new THREE.Float32BufferAttribute(aGuideIdx, 3));
  geo.setAttribute('aGuideShare', new THREE.Float32BufferAttribute(aGuideShare, 3));
  geo.setAttribute('aStrandParam', new THREE.Float32BufferAttribute(aStrandParam, 4));
  geo.setAttribute('aStrandOff', new THREE.Float32BufferAttribute(aStrandOff, 3));
  geo.setIndex(new THREE.Uint32BufferAttribute(index, 1));
  geo.computeBoundingSphere();

  const uniforms = {
    uHairGuideTex: { value: gTex.texture },
    uHairGuideDim: { value: new THREE.Vector2(nPts, gCount) },
    uHairViewport: { value: new THREE.Vector2(1280, 720) },
    uHairMinPx: { value: minPixelWidth },
    uHairWindVec: { value: new THREE.Vector4(0, 0, 0, 0) },
    uHairTime: { value: 0 },
  };

  const mat = new THREE.MeshPhysicalMaterial({
    color: 0xffffff,
    vertexColors: true,
    transparent: false,
    alphaToCoverage: true,
    side: THREE.DoubleSide,
    roughness: 0.48,
    metalness: 0,
    ior: 1.55,
    specularIntensity: 0.32,
  });

  mat.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', /* glsl */`
        #include <common>
        uniform sampler2D uHairGuideTex;
        uniform vec2 uHairGuideDim;
        uniform vec2 uHairViewport;
        uniform float uHairMinPx;
        uniform vec4 uHairWindVec;
        uniform float uHairTime;
        attribute vec3 aGuideIdx;
        attribute vec3 aGuideShare;
        attribute vec4 aStrandParam;
        attribute vec3 aStrandOff;
        varying float vStrandCoverage;
        varying vec3 vHairDir;
        varying float vHairLayer;

        vec3 hbStrandGuidePos( float s, float i ) {
          return texture2D( uHairGuideTex, vec2( ( i * 4.0 + 0.5 ) / ( uHairGuideDim.x * 4.0 ), ( s + 0.5 ) / uHairGuideDim.y ) ).xyz;
        }
        mat3 hbStrandGuideFrame( float s, float j ) {
          float b = j * 4.0, invW = 1.0 / ( uHairGuideDim.x * 4.0 ), v = ( s + 0.5 ) / uHairGuideDim.y;
          return mat3(
            texture2D( uHairGuideTex, vec2( ( b + 1.5 ) * invW, v ) ).xyz,
            texture2D( uHairGuideTex, vec2( ( b + 2.5 ) * invW, v ) ).xyz,
            texture2D( uHairGuideTex, vec2( ( b + 3.5 ) * invW, v ) ).xyz
          );
        }
        vec3 hbStrandEval( float uVal, out vec3 tangOut ) {
          float Smax = uHairGuideDim.x - 1.0;
          float u = clamp( uVal, 0.0, Smax - 0.0001 );
          float j = floor( u ), t = u - j;
          vec3 p = vec3( 0.0 ), tSum = vec3( 0.0 );
          for ( int k = 0; k < 3; k++ ) {
            float w = k == 0 ? aGuideShare.x : ( k == 1 ? aGuideShare.y : aGuideShare.z );
            if ( w < 0.01 ) continue;
            float s = k == 0 ? aGuideIdx.x : ( k == 1 ? aGuideIdx.y : aGuideIdx.z );
            vec3 p0 = hbStrandGuidePos( s, j );
            vec3 p1 = hbStrandGuidePos( s, min( Smax, j + 1.0 ) );
            mat3 F = hbStrandGuideFrame( s, min( Smax - 1.0, j ) );
            p += w * ( mix( p0, p1, t ) + F * aStrandOff );
            tSum += w * F[0];
          }
          tangOut = normalize( tSum + vec3( 1e-7, 0.0, 0.0 ) );
          return p;
        }
      `)
      .replace('#include <beginnormal_vertex>', /* glsl */`
        vec3 hbSTang;
        vec3 hbSCentre = hbStrandEval( aStrandParam.x, hbSTang );
        vec3 hbViewObj = normalize( ( inverse( modelMatrix ) * vec4( cameraPosition, 1.0 ) ).xyz - hbSCentre );
        vec3 hbSideDir = normalize( cross( hbViewObj, hbSTang ) + vec3( 1e-6, 0.0, 0.0 ) );
        vec3 objectNormal = normalize( hbViewObj + hbSideDir * ( 0.32 * aStrandParam.y ) );
      `)
      .replace('#include <defaultnormal_vertex>', /* glsl */`
        #include <defaultnormal_vertex>
        vHairDir = normalize( normalMatrix * hbSTang );
        vHairLayer = 0.85;
      `)
      .replace('#include <begin_vertex>', /* glsl */`
        float hbU = clamp( aStrandParam.x / max( 1.0, uHairGuideDim.x - 1.0 ), 0.0, 1.0 );
        float flAmp = uHairWindVec.w * smoothstep( 0.22, 1.0, hbU );
        float ph = uHairTime * 12.0 + aStrandParam.w * 37.0 + aGuideIdx.x * 3.1;
        vec3 hbFlut = vec3( sin( ph ), cos( ph * 1.27 ) * 0.5, cos( ph * 0.91 ) ) * flAmp;
        vec4 clipC = projectionMatrix * modelViewMatrix * vec4( hbSCentre + hbFlut, 1.0 );
        float pxPerMetre = 0.5 * uHairViewport.y * projectionMatrix[1][1] / max( 0.05, clipC.w );
        float physPx = max( 0.05, aStrandParam.z * 2.0 * pxPerMetre );
        float clampedPx = max( physPx, uHairMinPx );
        vStrandCoverage = clamp( physPx / clampedPx, 0.08, 1.0 );
        float effRadius = 0.5 * clampedPx / max( 1.0, pxPerMetre );
        vec3 transformed = hbSCentre + hbFlut + hbSideDir * ( aStrandParam.y * effRadius );
      `);
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', '#include <common>\nvarying float vStrandCoverage;\nvarying vec3 vHairDir;\nvarying float vHairLayer;')
      .replace('#include <alphatest_fragment>', 'diffuseColor.a *= vStrandCoverage;');
  };
  mat.customProgramCacheKey = () => `hb-gpu-strands-${minPixelWidth}`;

  const mesh = new THREE.Mesh(geo, mat);
  mesh.name = 'hairGpuStrands';
  mesh.frustumCulled = false;
  mesh.castShadow = true;
  mesh.receiveShadow = true;

  return {
    mesh,
    strandCount: actualStrands,
    triangleCount: totalTris,
    guideTex: gTex,
    uniforms,
    setViewport(w, h) {
      uniforms.uHairViewport.value.set(Math.max(1, w), Math.max(1, h));
    },
    update(curStrands, windVec = null, time = 0) {
      if (ownedTex) {
        curStrands.carry(curStrands.x, curStrands.frames, curStrands.head);
        gTex.updateFromStrands(curStrands);
      }
      uniforms.uHairTime.value = time;
      if (windVec) {
        const sp = Math.hypot(windVec[0], windVec[1], windVec[2]);
        uniforms.uHairWindVec.value.set(windVec[0], windVec[1], windVec[2], Math.min(0.008, sp * 0.00045));
      } else {
        uniforms.uHairWindVec.value.set(0, 0, 0, 0);
      }
    },
    dispose() {
      geo.dispose();
      mat.dispose();
      if (ownedTex) gTex.dispose();
    },
  };
}
