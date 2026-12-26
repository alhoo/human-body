// Shared Three.js skinning and shader noise helpers (extracted from character-generator/body.js).
import * as THREE from 'three';

const NOISE_GLSL = /* glsl */`
float cgHash(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float cgNoise(vec3 x) {
  // cgHash of the eight corners, with what they share per axis worked out once: this runs a hundred times per pixel of skin
  vec3 i = floor(x); vec3 f = fract(x); f = f * f * (3.0 - 2.0 * f);
  vec3 a = fract(i * 0.3183099 + 0.1) * 17.0, b = fract((i + 1.0) * 0.3183099 + 0.1) * 17.0;
  vec4 px = vec4(a.x, b.x, a.x, b.x), py = vec4(a.y, a.y, b.y, b.y), m = px * py, s = px + py;
  vec4 n = mix(fract(m * a.z * (s + a.z)), fract(m * b.z * (s + b.z)), f.z);
  vec2 k = mix(n.xy, n.zw, f.y);
  return mix(k.x, k.y, f.x);
}
float cgFbm(vec3 p) { float s = 0.0, a = 0.5; for (int i = 0; i < 4; i++) { s += a * cgNoise(p); p *= 2.03; a *= 0.5; } return s; }
`;
export { NOISE_GLSL };

export function withRestPosition(shader) {
  shader.vertexShader = shader.vertexShader
    .replace('#include <common>', '#include <common>\nvarying vec3 vRest;\nvarying vec3 vRestN;')
    .replace('#include <begin_vertex>', '#include <begin_vertex>\nvRest = position;\nvRestN = normal;');
  shader.fragmentShader = shader.fragmentShader
    .replace('#include <common>', `#include <common>\nvarying vec3 vRest;\nvarying vec3 vRestN;\n${NOISE_GLSL}`);
}

export function skinned(geometry, material, skeleton, name) {
  const m = new THREE.SkinnedMesh(geometry, material);
  m.name = name;
  m.bind(skeleton, new THREE.Matrix4());
  m.castShadow = true;
  m.receiveShadow = true;
  m.frustumCulled = false;
  return m;
}
