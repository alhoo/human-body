// Lets the skin of a body fade so that the muscles under it show, while face, hands and feet stay.
//
//   const veil = createSkinVeil(actor.character);  veil.on(true);  veil.set(1);   // 0: all skin, 1: only an outline of it
//
// A face without skin is a skull, and hands and feet have more tendon than muscle, so the picture is easier to read with their skin on.

import { FrontSide } from 'three';
import { smoothstep } from './vendor/geometry.js';

const STAYS = /_(Hand|Foot|Toe0)$|_Head$|_hand_/;
const RIM = 'vec3(0.32, 0.46, 0.6)';
// Before anything else of the skin is worked out: where it is all gone only its outline is left, which costs next to nothing.
const START = `void main() {
  float veilStay = smoothstep(0.3, 0.8, vVeilStay), veilSkin = mix(1.0 - veil, 1.0, veilStay);
  float veilRim = (1.0 - veilSkin) * 0.5 * pow(1.0 - clamp(abs(dot(normalize(vViewPosition), normalize(vNormal))), 0.0, 1.0), 2.5), veilAll = veilSkin + veilRim;
  if (veilAll < 0.015) discard;
  if (veilSkin < 0.004) {
    gl_FragColor = vec4(${RIM}, veilAll);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
    return;
  }`;
const END = `outgoingLight = (outgoingLight * veilSkin + ${RIM} * veilRim) / veilAll;
#include <opaque_fragment>
gl_FragColor.a = veilAll;`;

export function createSkinVeil(character) {
  // underwear fades like skin, for the skin under it is cut out and the outline would have gaps; everything else worn just goes
  const veil = { value: 0 }, { body, head } = character.meshes, skins = [body, head], rest = [];
  character.group.traverse((o) => { if (o.isMesh && /^(undershirt|briefs)$/.test(o.name)) skins.push(o); else if (o.isMesh && o.name === 'axillaHair') rest.push(o); });
  for (const o of character.garments ?? []) if (!rest.includes(o) && !skins.includes(o)) rest.push(o);

  for (const mesh of skins) {
    // worked out from the bones in the shader: the skin has no room left for another vertex attribute
    const stays = { value: mesh.skeleton.bones.map((b) => (STAYS.test(b.name) ? 1 : 0)) }, n = stays.value.length;
    for (const m of [mesh.material].flat()) {
      const before = m.onBeforeCompile, key = m.customProgramCacheKey();
      m.onBeforeCompile = function (s, renderer) {
        before.call(this, s, renderer); s.uniforms.veil = veil; s.uniforms.veilBones = stays;
        s.vertexShader = s.vertexShader.replace('#include <common>', `#include <common>\nuniform float veilBones[${n}]; varying float vVeilStay;`).replace('#include <begin_vertex>', `#include <begin_vertex>\nvVeilStay = dot(skinWeight, vec4(veilBones[int(skinIndex.x)], veilBones[int(skinIndex.y)], veilBones[int(skinIndex.z)], veilBones[int(skinIndex.w)]));`);
        s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nvarying float vVeilStay; uniform float veil;').replace('void main() {', START).replace('#include <opaque_fragment>', END);
      };
      m.customProgramCacheKey = () => `${key}-veil${n}`; m.needsUpdate = true;
    }
  }
  const materials = (o) => [o.material].flat(), was = new Map(); for (const o of [...skins, ...rest]) for (const m of materials(o)) was.set(m, { transparent: m.transparent, opacity: m.opacity, side: m.side });
  const fade = (x) => { veil.value = x; for (const o of rest) for (const m of materials(o)) m.opacity = was.get(m).opacity * smoothstep(1, 0.1, x); };
  return {
    /** See-through skin takes other shaders, so they are only used between on(true) and on(false). What is shown afterwards is up to the caller. */
    on(yes) { for (const [m, w] of was) if (m.transparent !== (yes || w.transparent)) { m.transparent = yes || w.transparent; m.side = yes ? FrontSide : w.side; m.needsUpdate = true; } if (!yes) fade(0); },
    set(x) { fade(x); for (const o of rest) o.visible = x < 0.98; },
    get amount() { return veil.value; },
  };
}
