// 4-Slice Deep Opacity Maps (Yuksel & Keyser 2008) for soft volumetric hair self-shadowing (Phase 7).
//
// Replaces harsh binary alpha-test shadow cutoffs with a key-light orthographic front-depth map
// plus 4 optical-density accumulation slices `[z0..z1, z1..z2, z2..z3, z3..z4]`, giving inner hair
// layers and forehead/neck skin soft, multi-layered keratin transmittance shadows.

import * as THREE from 'three';

export function createHairDeepOpacity({
  lightDirection = [0.45, 0.78, 0.43],
  resolution = 512,
  frustumRadius = 0.28,
  sliceStep = 0.018, // 18 mm per slice -> covers 7.2 cm of hair depth in 4 RGBA channels
  extinction = 1.65,
} = {}) {
  const dir = new THREE.Vector3(...lightDirection).normalize();
  const lightCam = new THREE.OrthographicCamera(
    -frustumRadius,
    frustumRadius,
    frustumRadius,
    -frustumRadius,
    0.05,
    1.6,
  );
  const viewProj = new THREE.Matrix4();

  const depthTarget = new THREE.WebGLRenderTarget(resolution, resolution, {
    minFilter: THREE.NearestFilter,
    magFilter: THREE.NearestFilter,
    format: THREE.RGBAFormat,
    type: THREE.UnsignedByteType,
    depthBuffer: true,
  });

  const sliceTarget = new THREE.WebGLRenderTarget(resolution, resolution, {
    minFilter: THREE.LinearFilter,
    magFilter: THREE.LinearFilter,
    format: THREE.RGBAFormat,
    type: THREE.HalfFloatType,
    depthBuffer: false,
  });

  const frontDepthMat = new THREE.MeshDepthMaterial({
    depthPacking: THREE.RGBADepthPacking,
    side: THREE.DoubleSide,
  });

  const sliceUniforms = {
    uDomFrontTex: { value: depthTarget.texture },
    uDomSliceStep: { value: sliceStep },
    uDomNearFar: { value: new THREE.Vector2(lightCam.near, lightCam.far) },
    uDomMap: { value: null },
  };

  const sliceAccumMat = new THREE.ShaderMaterial({
    uniforms: sliceUniforms,
    transparent: true,
    depthTest: false,
    depthWrite: false,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
    vertexShader: /* glsl */`
      varying vec2 vUv;
      varying vec4 vClipPos;
      void main() {
        vUv = uv;
        vClipPos = projectionMatrix * modelViewMatrix * vec4( position, 1.0 );
        gl_Position = vClipPos;
      }
    `,
    fragmentShader: /* glsl */`
      #include <packing>
      uniform sampler2D uDomFrontTex;
      uniform sampler2D uDomMap;
      uniform float uDomSliceStep;
      uniform vec2 uDomNearFar;
      varying vec2 vUv;
      varying vec4 vClipPos;
      void main() {
        float cov = texture2D( uDomMap, vUv ).a;
        if ( cov < 0.12 ) discard;
        vec2 ndc = vClipPos.xy / max( 1e-6, vClipPos.w ) * 0.5 + 0.5;
        float front01 = unpackRGBAToDepth( texture2D( uDomFrontTex, ndc ) );
        float cur01 = vClipPos.z / max( 1e-6, vClipPos.w ) * 0.5 + 0.5;
        float span = uDomNearFar.y - uDomNearFar.x;
        float dz = max( 0.0, ( cur01 - front01 ) * span );
        float s = dz / max( 1e-4, uDomSliceStep );
        vec4 w = vec4(
          clamp( 1.0 - s, 0.0, 1.0 ),
          clamp( 1.0 - abs( s - 1.0 ), 0.0, 1.0 ),
          clamp( 1.0 - abs( s - 2.0 ), 0.0, 1.0 ),
          clamp( s - 2.0, 0.0, 1.5 )
        );
        gl_FragColor = w * ( cov * 0.35 );
      }
    `,
  });

  const uniforms = {
    uDomDepthTex: { value: depthTarget.texture },
    uDomSliceTex: { value: sliceTarget.texture },
    uDomMatrix: { value: viewProj },
    uDomParams: { value: new THREE.Vector4(sliceStep, extinction, lightCam.near, lightCam.far) },
    uDomActive: { value: 0.0 },
  };

  const DOM_GLSL = /* glsl */`
    uniform sampler2D uDomDepthTex;
    uniform sampler2D uDomSliceTex;
    uniform mat4 uDomMatrix;
    uniform vec4 uDomParams;
    uniform float uDomActive;

    float hbSampleDeepOpacity( vec3 worldPos ) {
      if ( uDomActive < 0.5 ) return 1.0;
      vec4 lc = uDomMatrix * vec4( worldPos, 1.0 );
      vec3 ndc = lc.xyz / max( 1e-6, lc.w ) * 0.5 + 0.5;
      if ( ndc.x < 0.0 || ndc.x > 1.0 || ndc.y < 0.0 || ndc.y > 1.0 ) return 1.0;
      float front01 = unpackRGBAToDepth( texture2D( uDomDepthTex, ndc.xy ) );
      float span = uDomParams.w - uDomParams.z;
      float dz = max( 0.0, ( ndc.z - front01 ) * span - 0.002 );
      if ( dz <= 0.0 ) return 1.0;
      vec4 slices = texture2D( uDomSliceTex, ndc.xy );
      float s = dz / max( 1e-4, uDomParams.x );
      float tau = slices.x * clamp( s, 0.0, 1.0 )
                + slices.y * clamp( s - 1.0, 0.0, 1.0 )
                + slices.z * clamp( s - 2.0, 0.0, 1.0 )
                + slices.w * clamp( s - 3.0, 0.0, 1.0 );
      return exp( -uDomParams.y * tau );
    }
  `;

  function attachMaterial(material) {
    const prev = material.onBeforeCompile;
    material.onBeforeCompile = (shader, renderer) => {
      if (prev) prev(shader, renderer);
      Object.assign(shader.uniforms, uniforms);
      shader.vertexShader = shader.vertexShader
        .replace('#include <common>', '#include <common>\nvarying vec3 vDomWorldPos;')
        .replace('#include <worldpos_vertex>', '#include <worldpos_vertex>\nvDomWorldPos = ( modelMatrix * vec4( transformed, 1.0 ) ).xyz;');
      shader.fragmentShader = shader.fragmentShader
        .replace('#include <common>', `#include <common>\n#include <packing>\nvarying vec3 vDomWorldPos;\n${DOM_GLSL}`)
        .replace('reflectedLight.directDiffuse +=', 'float hbDomTrans = hbSampleDeepOpacity( vDomWorldPos );\n  reflectedLight.directDiffuse += hbDomTrans *')
        .replace('reflectedLight.directSpecular +=', 'reflectedLight.directSpecular += hbDomTrans *');
    };
    return material;
  }

  const _center = new THREE.Vector3();
  function update(renderer, hairGroup, headCenterWorld = null) {
    if (!renderer || !hairGroup) return;
    if (headCenterWorld) _center.set(headCenterWorld[0], headCenterWorld[1], headCenterWorld[2]);
    else hairGroup.getWorldPosition(_center);

    lightCam.position.copy(_center).addScaledVector(dir, 0.65);
    lightCam.lookAt(_center);
    lightCam.updateMatrixWorld(true);
    viewProj.multiplyMatrices(lightCam.projectionMatrix, lightCam.matrixWorldInverse);

    const prevTarget = renderer.getRenderTarget();
    const prevClearAlpha = renderer.getClearAlpha();
    const prevClearColor = renderer.getClearColor(new THREE.Color());

    // Pass 1: Front hair surface depth
    const savedMats = [];
    hairGroup.traverse((obj) => {
      if (obj.isMesh) {
        savedMats.push([obj, obj.material]);
        if (obj.material?.map && !sliceUniforms.uDomMap.value) sliceUniforms.uDomMap.value = obj.material.map;
        obj.material = obj.customDepthMaterial || frontDepthMat;
      }
    });
    renderer.setRenderTarget(depthTarget);
    renderer.setClearColor(0xffffff, 1);
    renderer.clear(true, true, false);
    renderer.render(hairGroup, lightCam);

    // Pass 2: Additive 4-slice optical thickness accumulation
    for (const [obj] of savedMats) obj.material = sliceAccumMat;
    renderer.setRenderTarget(sliceTarget);
    renderer.setClearColor(0x000000, 0);
    renderer.clear(true, false, false);
    renderer.render(hairGroup, lightCam);

    for (const [obj, orig] of savedMats) obj.material = orig;
    renderer.setRenderTarget(prevTarget);
    renderer.setClearColor(prevClearColor, prevClearAlpha);
    uniforms.uDomActive.value = 1.0;
  }

  return {
    lightCamera: lightCam,
    depthTarget,
    sliceTarget,
    uniforms,
    setLightDirection(x, y, z) {
      dir.set(x, y, z).normalize();
    },
    attachMaterial,
    update,
    dispose() {
      depthTarget.dispose();
      sliceTarget.dispose();
      frontDepthMat.dispose();
      sliceAccumMat.dispose();
    },
  };
}
