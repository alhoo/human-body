// The studio: one seamless sweep of coloured paper, a softbox, light from the whole sky, two rims and a glow on the backdrop,
// and the props of the gags.
import * as THREE from 'three';
import { onDisc } from './render.js';

const canvasMap = (w, h, draw) => { const c = document.createElement('canvas'); c.width = w; c.height = h; draw(c.getContext('2d'), w, h); const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 16; return t; };
const std = (color, roughness = 0.6, metalness = 0, more = {}) => new THREE.MeshPhysicalMaterial({ color, roughness, metalness, ...more });
const SANS = '"Host Grotesk", "Avenir Next", "Helvetica Neue", sans-serif', MONO = '"JetBrains Mono", Menlo, monospace';

export function createSet(renderer, scene) {
  const shade = (o) => { o.traverse((m) => { if (m.isMesh) m.castShadow = m.receiveShadow = true; }); return o; };
  const mesh = (g, m, x = 0, y = 0, z = 0) => { const o = new THREE.Mesh(g, m); o.position.set(x, y, z); return o; };

  // ---- reflections: softboxes in a dim room
  {
    const room = new THREE.Scene();
    room.add(new THREE.Mesh(new THREE.SphereGeometry(22, 32, 16), new THREE.MeshBasicMaterial({ color: new THREE.Color(0.16, 0.17, 0.18), side: THREE.BackSide })));
    for (const [x, y, z, w, h, c] of [[-4.6, 4.2, 5.6, 4.6, 5.4, [17, 16, 14.6]], [6.6, 2.8, 3.2, 2.2, 6.6, [4.2, 4.7, 5.4]], [-3.2, 5.8, -6.8, 5.4, 2.6, [6.5, 7, 8]], [5.2, 4.2, -5.6, 2.2, 5, [7, 5.8, 4.4]], [0, -4, 3, 9, 6, [0.9, 0.8, 0.7]]]) {
      const card = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color(...c), side: THREE.DoubleSide })); card.position.set(x, y, z); card.lookAt(0, 1.2, 0); room.add(card);
    }
    scene.environment = new THREE.PMREMGenerator(renderer).fromScene(room, 0.02).texture;
  }

  // ---- the sweep of paper
  const profile = []; const R = 2.6, BACK = -4.6;
  profile.push([18, 0]); for (let z = 14; z > BACK + R; z -= 1.2) profile.push([z, 0]);
  for (let i = 0; i <= 24; i++) { const a = (i / 24) * Math.PI / 2; profile.push([BACK + R - R * Math.sin(a), R - R * Math.cos(a)]); } profile.push([BACK, 12]);
  const paper = new THREE.BufferGeometry(); { const P = [], I = [], half = 90; profile.forEach(([z, y]) => P.push(-half, y, z, half, y, z)); for (let i = 0; i < profile.length - 1; i++) { const a = i * 2; I.push(a, a + 1, a + 2, a + 1, a + 3, a + 2); } paper.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); paper.setIndex(I); paper.computeVertexNormals(); }
  const paperMat = new THREE.MeshStandardMaterial({ color: 0x86b3a2, roughness: 0.96, envMapIntensity: 0.35, side: THREE.DoubleSide });
  const sweep = new THREE.Mesh(paper, paperMat); sweep.receiveShadow = true; scene.add(sweep);

  // ---- light
  const key = new THREE.DirectionalLight(0xfff1e0, 3), sky = new THREE.DirectionalLight(0xe9f1ff, 1.5), hemi = new THREE.HemisphereLight(0xffffff, 0xffffff, 0.25);
  const rimL = new THREE.DirectionalLight(0xdfeaff, 1.6), rimR = new THREE.DirectionalLight(0xffe3c4, 1.1), glow = new THREE.SpotLight(0xffffff, 60, 0, 1.2, 1, 1.15);
  for (const [l, res] of [[key, 2048], [sky, 1024]]) { l.castShadow = true; l.shadow.mapSize.set(res, res); scene.add(l, l.target); }
  key.shadow.radius = 1.4; sky.shadow.radius = 3; scene.add(hemi, rimL, rimL.target, rimR, rimR.target, glow, glow.target);
  const at = new THREE.Vector3(0, 1, 0), dir = new THREE.Vector3(), U = new THREE.Vector3(), V = new THREE.Vector3(); let reach = 3, soft = 0.09, keyDir = new THREE.Vector3(-0.62, 0.72, 0.62);
  /** Light for a scene about `at` (m), as wide as `reach`. */
  function look({ paper: p = '#86b3a2', keyI = 4.3, skyI = 0.95, hemiI = 0.1, env = 0.34, rim = 1.0, rimWarm = 0.9, glowI = 30, glowColor = null, keyColor = '#fff1e0', skyColor = '#eaf1ff', from = [-0.8, 0.66, 0.56], softness = 0.075 } = {}) {
    paperMat.color.set(p); hemi.color.set('#ffffff'); hemi.groundColor.set(p); hemi.intensity = hemiI; key.intensity = keyI; key.color.set(keyColor); sky.intensity = skyI; sky.color.set(skyColor); scene.environmentIntensity = env;
    rimL.intensity = rim; rimR.intensity = rimWarm; glow.intensity = glowI; glow.color.set(glowColor ?? p).lerp(new THREE.Color('#ffffff'), 0.45); soft = softness; keyDir.set(...from).normalize(); scene.background = paperMat.color;
  }
  function aim(center, radius = 3) {
    at.copy(center); reach = radius; const D = Math.max(6, radius * 2.5);
    for (const l of [key, sky]) { const c = l.shadow.camera; c.left = c.bottom = -radius; c.right = c.top = radius; c.near = 0.1; c.far = D * 2; c.updateProjectionMatrix(); l.shadow.bias = -0.0001 * Math.max(0.25, radius / 3); l.shadow.normalBias = (l === key ? 1.6 : 2.4) * (2 * radius) / l.shadow.mapSize.x; l.target.position.copy(at); }
    rimL.position.copy(at).add(dir.set(-2.2, 2.3, -3.2)); rimR.position.copy(at).add(dir.set(2.8, 1.7, -2.7)); rimL.target.position.copy(at); rimR.target.position.copy(at);
    glow.position.set(at.x, 1.4, -1.4); glow.target.position.set(at.x, 2.1, BACK);
  }
  /** Sample `i` of `n`: the key somewhere on its softbox, the sky from somewhere else. */
  function light(i, n) {
    const D = Math.max(6, reach * 2.5), [x, y] = onDisc(i, n, 1.1); U.crossVectors(keyDir, dir.set(0, 1, 0)).normalize(); V.crossVectors(U, keyDir);
    key.position.copy(at).addScaledVector(keyDir, D).addScaledVector(U, x * soft * D * 2).addScaledVector(V, y * soft * D * 2);
    const [sx, sz] = onDisc((i * 5 + 1) % n, n, 0.4), up = Math.sqrt(Math.max(0.06, 1 - sx * sx - sz * sz)); // even over the disc: cosine-weighted sky
    sky.position.copy(at).add(dir.set(sx, up, sz).normalize().multiplyScalar(D));
  }

  const props = {}; const prop = (name, o) => { props[name] = shade(o); o.visible = false; scene.add(o); return o; };
  const cream = '#f3ead8', ink = '#18211f';

  // ---- height chart, painted on a freestanding board
  {
    const g = new THREE.Group(), w = 4.7, h = 2.3;
    const map = canvasMap(2048, 1002, (c, W, H) => {
      c.fillStyle = cream; c.fillRect(0, 0, W, H); const y = (m) => H - (m / h) * H;
      for (let cm = 5; cm < 230; cm += 5) { const major = cm % 10 === 0; c.fillStyle = ink; c.globalAlpha = major ? 0.55 : 0.18; c.fillRect(0, y(cm / 100) - 1.5, W, major ? 3 : 2); } c.globalAlpha = 1;
      c.font = `700 46px ${SANS}`; c.textBaseline = 'bottom'; for (let cm = 100; cm <= 220; cm += 10) for (const [x, a] of [[34, 'left'], [W - 34, 'right']]) { c.textAlign = a; c.fillStyle = cm % 50 === 0 ? '#d9482b' : ink; c.fillText((cm / 100).toFixed(1), x, y(cm / 100) - 3); }
    });
    const board = mesh(new THREE.BoxGeometry(w, h, 0.05), [cream, cream, cream, cream].map((c) => std(c, 0.8)).concat([new THREE.MeshPhysicalMaterial({ map, roughness: 0.82 }), std(cream, 0.8)]), 0, h / 2, 0); g.add(board); g.position.set(0, 0, -0.95); prop('chart', g);
  }

  // ---- clapperboard with a readable slate
  {
    const g = new THREE.Group(), W = 0.36, H = 0.25;
    const slate = canvasMap(1024, 712, (c, w, h) => { c.fillStyle = '#1b2220'; c.fillRect(0, 0, w, h); c.strokeStyle = c.fillStyle = '#f4efe4'; c.lineWidth = 5; c.strokeRect(26, 26, w - 52, h - 52); c.font = `800 104px ${SANS}`; c.textBaseline = 'middle'; c.fillText('Forty-Seven', 60, 130); c.fillText('Genes', 60, 236); c.fillRect(26, 316, w - 52, 5); c.fillRect(26, 500, w - 52, 5); c.fillRect(w / 3, 316, 5, 184); c.fillRect((2 * w) / 3, 316, 5, 184);
      [['SCENE', '1'], ['TAKE', '47'], ['ROLL', 'A']].forEach(([a, b], i) => { const x = 58 + (i * w) / 3; c.font = `500 34px ${MONO}`; c.fillText(a, x, 356); c.font = `800 92px ${SANS}`; c.fillText(b, x, 440); }); c.font = `500 40px ${MONO}`; c.fillText('DIR.  human-body', 58, 566); c.fillText('three.js  /  WebGL2', 58, 632); });
    const stripes = canvasMap(1024, 110, (c, w, h) => { c.fillStyle = '#f4efe4'; c.fillRect(0, 0, w, h); c.fillStyle = '#1b2220'; for (let x = -100; x < w; x += 180) { c.beginPath(); c.moveTo(x, h); c.lineTo(x + 90, h); c.lineTo(x + 150, 0); c.lineTo(x + 60, 0); c.fill(); } });
    const side = std('#1b2220', 0.5), face = (map) => [side, side, side, side, new THREE.MeshPhysicalMaterial({ map, roughness: 0.55, clearcoat: 0.2 }), side];
    g.add(mesh(new THREE.BoxGeometry(W, H, 0.014), face(slate)), mesh(new THREE.BoxGeometry(W, 0.036, 0.018), face(stripes), 0, H / 2 + 0.019, 0)); const hinge = new THREE.Group(); hinge.position.set(-W / 2, H / 2 + 0.038, 0); hinge.add(mesh(new THREE.BoxGeometry(W, 0.036, 0.018), face(stripes), W / 2, 0.018, 0)); g.add(hinge); g.userData.hinge = hinge; prop('clapper', g);
  }

  // ---- cable ramp, cable and cone
  {
    const g = new THREE.Group(), tape = canvasMap(1024, 128, (c, w, h) => { c.fillStyle = '#ffc61a'; c.fillRect(0, 0, w, h); c.fillStyle = '#17191a'; for (let x = -128; x < w; x += 128) { c.beginPath(); c.moveTo(x, h); c.lineTo(x + 64, h); c.lineTo(x + 192, 0); c.lineTo(x + 128, 0); c.fill(); } });
    const shape = new THREE.Shape(); shape.moveTo(-0.2, 0); shape.lineTo(-0.075, 0.075); shape.lineTo(0.075, 0.075); shape.lineTo(0.2, 0); const body = new THREE.ExtrudeGeometry(shape, { depth: 1.5, bevelEnabled: true, bevelSize: 0.008, bevelThickness: 0.008, bevelSegments: 3 }); body.translate(0, 0, -0.75); body.rotateY(Math.PI / 2);
    const uv = body.attributes.uv, p = body.attributes.position; for (let i = 0; i < p.count; i++) uv.setXY(i, p.getX(i) / 1.5 + 0.5, p.getZ(i) / 0.4 + 0.5); g.add(mesh(body, new THREE.MeshPhysicalMaterial({ map: tape, roughness: 0.6 })));
    const run = new THREE.CatmullRomCurve3([[-3.4, 0.02, 0.9], [-2.2, 0.02, -0.25], [-0.9, 0.05, 0], [0.9, 0.05, 0], [2, 0.02, 0.35], [3.6, 0.02, -0.7]].map((q) => new THREE.Vector3(...q))); g.add(mesh(new THREE.TubeGeometry(run, 90, 0.02, 12), std('#1a1c1d', 0.45))); prop('ramp', g);
    const cone = new THREE.Group(), orange = std('#ff5a1f', 0.45, 0, { clearcoat: 0.25 }), white = std('#f7f4ee', 0.5), base = new THREE.CylinderGeometry(0.15, 0.17, 0.028, 4, 1); base.rotateY(Math.PI / 4);
    const pts = [[0.112, 0], [0.108, 0.02], [0.026, 0.42], [0.018, 0.428], [0, 0.428]].map((q) => new THREE.Vector2(...q)); const band = (a, b) => new THREE.CylinderGeometry(0.11 - 0.2 * b + 0.0022, 0.11 - 0.2 * a + 0.0022, b - a, 40, 1, true); cone.add(mesh(base, orange, 0, 0.014, 0), mesh(new THREE.LatheGeometry(pts, 40), orange, 0, 0.026, 0), mesh(band(0.14, 0.22), white, 0, 0.206, 0), mesh(band(0.28, 0.33), white, 0, 0.331, 0)); prop('cone', cone);
  }

  // ---- clothes rail
  {
    const g = new THREE.Group(), brass = std('#d9ac5a', 0.24, 1), w = 1.7, h = 1.68; for (const x of [-w / 2, w / 2]) g.add(mesh(new THREE.CylinderGeometry(0.014, 0.014, h, 20), brass, x, h / 2, 0), mesh(new THREE.BoxGeometry(0.03, 0.03, 0.52), brass, x, 0.03, 0)); const rail = mesh(new THREE.CylinderGeometry(0.014, 0.014, w + 0.1, 20), brass, 0, h, 0); rail.rotation.z = Math.PI / 2; g.add(rail);
    // a garment on its hanger: a flat tube from the shoulders to the hem, with folds that deepen on the way down
    const cloth = (color, len, wide, x, turn) => {
      const q = new THREE.PlaneGeometry(1, 1, 96, 48), P = q.attributes.position;
      for (let k = 0; k < P.count; k++) {
        const a = (P.getX(k) + 0.5) * Math.PI * 2, v = 0.5 - P.getY(k), y = v * len, s = Math.min(1, y / 0.1), half = 0.03 + 0.18 * s ** 0.55 + (wide - 0.01) * Math.max(0, (y - 0.1) / (len - 0.1)), fold = v * Math.sin(a * 7 + x * 9) + 0.5 * v * Math.sin(a * 12 + x * 23);
        P.setXYZ(k, half * Math.cos(a) * (1 + 0.03 * fold), -y + 0.006 * v * Math.sin(a * 3 + x * 5), (0.02 + 0.022 * v) * Math.sin(a) + 0.011 * fold);
      }
      q.computeVertexNormals(); { const n = q.attributes.normal; for (let r = 0; r <= 48; r++) { const i0 = r * 97, i1 = i0 + 96, m = new THREE.Vector3(n.getX(i0) + n.getX(i1), n.getY(i0) + n.getY(i1), n.getZ(i0) + n.getZ(i1)).normalize(); n.setXYZ(i0, m.x, m.y, m.z); n.setXYZ(i1, m.x, m.y, m.z); } }
      const m = mesh(q, std(color, 0.9, 0, { sheen: 0.4, side: THREE.DoubleSide }), x, h - 0.07, 0); m.rotation.y = Math.PI / 2 + turn; const hook = mesh(new THREE.TorusGeometry(0.024, 0.0035, 8, 20, Math.PI * 1.3), brass, x, h - 0.012, 0); hook.rotation.y = Math.PI / 2; g.add(m, hook);
    };
    [['#c8412f', 0.72, 0.02], ['#f3ead8', 0.95, 0.05], ['#2f6fb0', 0.66, 0], ['#1f4d42', 1.05, 0.08], ['#ef9f27', 0.7, 0.02], ['#e8b9a4', 0.98, 0.1], ['#22303c', 0.8, 0.02], ['#7fae9c', 0.7, 0.04]].forEach(([c, l, d], i) => cloth(c, l, d, -0.66 + i * 0.185, 0.16 * Math.sin(i * 2.3))); g.position.set(1.35, 0, -0.9); g.rotation.y = -0.3; prop('rail', g);
  }

  // ---- surgeon's scissors: ground blades, bowed shanks, finger rings; the cut happens at the origin, blades along +x
  {
    const g = new THREE.Group(), steel = std('#dfe6ea', 0.16, 1), dark = std('#8b949b', 0.3, 1), half = (s) => {
      const q = new THREE.Group(), b = new THREE.Shape(); b.moveTo(-0.004, -0.0022); b.lineTo(0.016, -0.0012); b.quadraticCurveTo(0.027, -0.0006, 0.032, 0.0004); b.quadraticCurveTo(0.024, 0.0022, 0.012, 0.003); b.lineTo(-0.004, 0.0026); const blade = new THREE.ExtrudeGeometry(b, { depth: 0.0009, bevelEnabled: true, bevelSize: 0.0002, bevelThickness: 0.0002, bevelSegments: 2, curveSegments: 16 });
      const m = mesh(blade, steel, 0, 0, s > 0 ? 0.0001 : -0.0012); m.scale.y = s; q.add(m); const bow = new THREE.CatmullRomCurve3([[-0.003, 0, 0], [-0.014, -s * 0.0022, 0], [-0.032, -s * 0.0052, 0], [-0.05, -s * 0.0068, 0]].map((v) => new THREE.Vector3(...v))); q.add(mesh(new THREE.TubeGeometry(bow, 40, 0.0014, 12), steel)); const ring = mesh(new THREE.TorusGeometry(0.0088, 0.0015, 14, 48), steel, -0.0585, -s * 0.0098, 0); ring.scale.set(1.18, 1, 1); q.add(ring); return q; };
    const A = half(1), B = half(-1), screw = mesh(new THREE.CylinderGeometry(0.0016, 0.0016, 0.0032, 24), dark); screw.rotation.x = Math.PI / 2; g.add(A, B, screw); Object.assign(g.userData, { A, B }); prop('scissors', g);
    const dome = new THREE.SphereGeometry(0.0036, 32, 20); dome.scale(1.1, 0.72, 1); prop('mole', new THREE.Group().add(mesh(dome, std('#5a3220', 0.5, 0, { clearcoat: 0.3 }))));
  }

  // ---- marquee: big letters full of bulbs, drawn from the letters' own pixels
  {
    const g = new THREE.Group(), text = 'HUMAN BODY', W = 1900, H = 300, c = document.createElement('canvas'); c.width = W; c.height = H; const x = c.getContext('2d', { willReadFrequently: true }); x.font = `800 ${H * 0.92}px ${SANS}`; x.textAlign = 'center'; x.textBaseline = 'middle'; x.fillStyle = '#fff'; x.fillText(text, W / 2, H / 2 + 8);
    const d = x.getImageData(0, 0, W, H).data, on = (i, j) => i >= 0 && j >= 0 && i < W && j < H && d[(j * W + i) * 4 + 3] > 128, spots = [], step = 21; for (let j = step / 2; j < H; j += step) for (let i = step / 2; i < W; i += step) { const r = 7; if ([[0, 0], [r, 0], [-r, 0], [0, r], [0, -r]].every(([a, b]) => on(Math.round(i + a), Math.round(j + b)))) spots.push([(i - W / 2) * 0.0026, (H / 2 - j) * 0.0026]); }
    const bulb = new THREE.InstancedMesh(new THREE.SphereGeometry(0.0175, 14, 10), new THREE.MeshBasicMaterial({ color: '#ffffff' }), spots.length), M = new THREE.Matrix4(); spots.forEach(([a, b], i) => bulb.setMatrixAt(i, M.makeTranslation(a, b, 0.045)));
    const plate = canvasMap(W, H, (q) => { q.font = x.font; q.textAlign = 'center'; q.textBaseline = 'middle'; q.lineJoin = 'round'; q.strokeStyle = q.fillStyle = '#ffffff'; q.lineWidth = 26; q.strokeText(text, W / 2, H / 2 + 8); q.fillText(text, W / 2, H / 2 + 8); }); const back = mesh(new THREE.PlaneGeometry(W * 0.0026, H * 0.0026), new THREE.MeshPhysicalMaterial({ color: '#d8432a', alphaMap: plate, alphaTest: 0.5, roughness: 0.45, side: THREE.DoubleSide })); g.add(back, bulb); g.position.set(0, 2.52, -1.75); g.userData.spots = spots; prop('sign', g); bulb.castShadow = false;
    const C = new THREE.Color(); /** How brightly the bulbs burn: `lit(x, i)` for each. */ g.userData.light = (lit) => { spots.forEach(([a], i) => { const v = lit(a, i); bulb.setColorAt(i, C.setRGB(0.34 + 7.5 * v, 0.26 + 5.2 * v, 0.17 + 2.6 * v)); }); bulb.instanceColor.needsUpdate = true; };
  }

  // ---- confetti, falling with drag and flutter
  {
    const n = 520, g = new THREE.InstancedMesh(new THREE.PlaneGeometry(0.03, 0.045), new THREE.MeshStandardMaterial({ side: THREE.DoubleSide, roughness: 0.6 }), n), M = new THREE.Matrix4(), Q = new THREE.Quaternion(), E = new THREE.Euler(), P = new THREE.Vector3(), one = new THREE.Vector3(1, 1, 1), rnd = (i, k) => { const x = Math.sin(i * 127.1 + k * 311.7) * 43758.5453; return x - Math.floor(x); }, colors = ['#ffcf3f', '#ff5a3c', '#f7f1e4', '#2f6fb0', '#9fc7b8', '#ff9aa2'].map((c) => new THREE.Color(c)); for (let i = 0; i < n; i++) g.setColorAt(i, colors[i % colors.length]); g.frustumCulled = false; prop('confetti', g);
    g.userData.at = (s) => { for (let i = 0; i < n; i++) { const side = i % 2 ? 1 : -1, vx = -side * (0.8 + 3.4 * rnd(i, 1)), vy = 4.6 + 3.8 * rnd(i, 2), vz = -0.4 + 2.2 * rnd(i, 3), k = 1.9 + rnd(i, 4), f = (1 - Math.exp(-k * s)) / k, fall = 0.75 + 0.45 * rnd(i, 5); P.set(side * 3.3 + vx * f + 0.12 * Math.sin(s * 3 + i), Math.max(0.004, 0.5 + (vy + fall) * f - fall * s), 0.7 + vz * f + 0.1 * Math.cos(s * 2.6 + i * 2)); const lying = P.y < 0.01; Q.setFromEuler(lying ? E.set(-Math.PI / 2, 0, i) : E.set(s * (3 + 5 * rnd(i, 6)) + i, i * 2, s * (2 + 4 * rnd(i, 7)))); g.setMatrixAt(i, M.compose(P, Q, one)); } g.instanceMatrix.needsUpdate = true; };
  }
  return { look, aim, light, props, sweep, key, sky, glow, hide() { for (const p of Object.values(props)) p.visible = false; } };
}
