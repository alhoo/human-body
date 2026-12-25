// Shared Three.js skinning and shader noise helpers (extracted from character-generator/body.js).
import * as THREE from 'three';

const NOISE_GLSL = /* glsl */`
float cgHash(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float cgNoise(vec3 x) {
  vec3 i = floor(x); vec3 f = fract(x); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(cgHash(i), cgHash(i + vec3(1,0,0)), f.x), mix(cgHash(i + vec3(0,1,0)), cgHash(i + vec3(1,1,0)), f.x), f.y),
             mix(mix(cgHash(i + vec3(0,0,1)), cgHash(i + vec3(1,0,1)), f.x), mix(cgHash(i + vec3(0,1,1)), cgHash(i + vec3(1,1,1)), f.x), f.y), f.z);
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
