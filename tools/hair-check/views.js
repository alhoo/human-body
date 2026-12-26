// Six fixed views of one character's hair, for eyeballing and for the screenshot regression in shoot.mjs.
// Sets document.title to 'ready' when drawn; window.hairCheck.luma(w) returns a downsampled grey image for diffs.
import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { SKIN_TONES } from '../../src/vendor/params.js';
import { createHuman, loadHumans } from '../../src/character.js';
import { poseIdle } from '../../src/motion.js';

const q = new URLSearchParams(location.search);
const [W, H] = (q.get('size') ?? '1600x1000').split('x').map(Number);
const canvas = document.getElementById('view');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(1); renderer.setSize(W, H, false);
renderer.toneMapping = THREE.NeutralToneMapping; renderer.toneMappingExposure = 1.05;
renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFShadowMap;
renderer.setScissorTest(true);
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x13171d);
scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture; scene.environmentIntensity = 0.52;
scene.add(new THREE.HemisphereLight(0xdce6f5, 0x32363e, 0.75));
const key = new THREE.DirectionalLight(0xfff1e0, 2.45); key.position.set(2.4, 3.8, 3.2); key.castShadow = true;
key.shadow.mapSize.set(2048, 2048); key.shadow.bias = -0.0002; key.shadow.normalBias = 0.008;
Object.assign(key.shadow.camera, { left: -2.4, right: 2.4, top: 2.4, bottom: -1.0, near: 0.5, far: 12 });
const fill = new THREE.DirectionalLight(0xbad0ee, 0.85); fill.position.set(-2.8, 2.0, 2.2);
const rim = new THREE.DirectionalLight(0xdceaff, 1.35); rim.position.set(-1.1, 2.8, -3.4);
scene.add(key, fill, rim);

const people = await loadHumans();
const kind = q.get('kind') ?? 'woman';
const actor = createHuman(people, {
  parent: scene, kind, seed: +(q.get('seed') ?? 24), age: 30, height: kind === 'man' ? 1.8 : 1.7, bmi: 22,
  params: { skin: SKIN_TONES[2], hair: { style: q.get('style') ?? 'long', color: q.get('color') ?? '#5b3a24' } },
  outfit: { top: { type: 'tank', color: '#2b323d' }, bottom: { type: 'shorts', color: '#22262e' }, shoes: { type: 'none' } },
  skinMarks: { moleDensity: 0, birthmarks: 'none' },
});
actor.root.scale.setScalar(1 / actor.scaleFactor);
actor.root.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
if (q.has('nohair')) actor.character.hairMeshes.forEach((m) => { m.visible = false; });
if (q.has('nohead')) actor.character.meshes.head.material = new THREE.MeshBasicMaterial({ color: 0x00ff00 });
poseIdle(actor, 0);
actor.root.updateMatrixWorld(true);
const head = actor.character.human.byName.Bip01_Head.getWorldPosition(new THREE.Vector3());

// [name, camera offset from the head, target offset, fov]
const VIEWS = [
  ['close', [0.0, 0.07, 0.42], [0, 0.07, 0.02], 24],
  ['front', [0.14, 0.06, 0.88], [0, 0.02, 0.02], 24],
  ['top', [0.0, 0.75, 0.25], [0, 0.07, 0], 24],
  ['side', [0.85, 0.05, 0.1], [0, 0.0, 0], 24],
  ['back', [-0.2, 0.15, -0.9], [0, -0.03, 0], 24],
  ['threeq', [0.55, 0.12, 0.6], [0, 0.03, 0.02], 24],
];
const only = q.get('only'), views = only ? VIEWS.filter((v) => v[0] === only) : VIEWS;
const cols = only ? 1 : 3, rows = only ? 1 : 2, cw = W / cols, ch = H / rows, cam = new THREE.PerspectiveCamera(24, 1, 0.02, 20);
views.forEach(([, p, t, fov], i) => {
  const x = (i % cols) * cw, y = H - (Math.floor(i / cols) + 1) * ch;
  renderer.setViewport(x, y, cw, ch); renderer.setScissor(x, y, cw, ch);
  cam.aspect = cw / ch; cam.fov = fov; cam.updateProjectionMatrix();
  cam.position.set(head.x + p[0], head.y + p[1], head.z + p[2]);
  cam.lookAt(head.x + t[0], head.y + t[1], head.z + t[2]);
  renderer.render(scene, cam);
});

window.hairCheck = {
  views: views.map((v) => v[0]),
  /** Grey image of the whole canvas at `w` pixels wide, rows top first, one byte per pixel, base64. */
  luma(w = 320) {
    const h = Math.round((w * H) / W), c = document.createElement('canvas'); c.width = w; c.height = h;
    const g = c.getContext('2d'); g.drawImage(canvas, 0, 0, w, h); const d = g.getImageData(0, 0, w, h).data, out = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) out[i] = Math.round(0.2126 * d[i * 4] + 0.7152 * d[i * 4 + 1] + 0.0722 * d[i * 4 + 2]);
    let s = ''; for (let i = 0; i < out.length; i += 8192) s += String.fromCharCode(...out.subarray(i, i + 8192));
    return { w, h, data: btoa(s) };
  },
};
document.title = 'ready';
