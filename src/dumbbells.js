// The weights of a curl: round black heads on a steel handle, one in each hand.
//
//   const bells = createDumbbells(actor, curl.held);  bells.show(true);  bells.dispose();

import * as THREE from 'three';
import { id } from './poser.js';

/** `held`: [{ side, at, axis, radius, thick, grip }] in the rest pose, as createCurl gives it. */
export function createDumbbells(actor, held) {
  const { character } = actor, rubber = new THREE.MeshStandardMaterial({ color: 0x17191b, roughness: 0.62 }), steel = new THREE.MeshStandardMaterial({ color: 0xc3c8cb, roughness: 0.28, metalness: 0.9 }), made = [];
  for (const { side, at, axis, radius: r, thick, grip } of held) {
    const bone = id(`${side}_Hand`), J = character.host.joints[bone], bell = new THREE.Group(), edge = Math.min(r, thick) * 0.16, h = thick / 2, profile = [new THREE.Vector2(0, -h), new THREE.Vector2(r * 0.55, -h), new THREE.Vector2(r * 0.6, -h + 0.002)];
    for (const [y, a] of [[-h + edge, -90], [h - edge, 0]]) for (let k = 0; k <= 4; k++) { const b = ((a + k * 22.5) * Math.PI) / 180; profile.push(new THREE.Vector2(r - edge + edge * Math.cos(b), y + edge * Math.sin(b))); }
    profile.push(new THREE.Vector2(r * 0.6, h - 0.002), new THREE.Vector2(r * 0.55, h), new THREE.Vector2(0, h));
    const head = new THREE.LatheGeometry(profile, 40), bar = new THREE.CylinderGeometry(0.0145, 0.0145, grip + 0.01, 20);
    for (const e of [-1, 1]) { const m = new THREE.Mesh(head, rubber); m.position.y = (e * (grip + thick)) / 2; bell.add(m); } bell.add(new THREE.Mesh(bar, steel));
    bell.name = 'dumbbell'; bell.position.set(at[0] - J[0], at[1] - J[1], at[2] - J[2]); bell.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), new THREE.Vector3(...axis).normalize());
    bell.traverse((o) => { if (o.isMesh) o.castShadow = o.receiveShadow = true; }); character.bones[bone].add(bell); made.push({ bell, head, bar });
  }
  return { show(yes) { for (const { bell } of made) bell.visible = yes; }, dispose() { for (const { bell, head, bar } of made) { bell.removeFromParent(); head.dispose(); bar.dispose(); } rubber.dispose(); steel.dispose(); } };
}
