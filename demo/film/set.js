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

  // ---- reflections: directional key softbox, gentle shadow-side return and negative fill
  {
    const room = new THREE.Scene();
    room.add(new THREE.Mesh(new THREE.SphereGeometry(22, 32, 16), new THREE.MeshBasicMaterial({ color: new THREE.Color(0.095, 0.10, 0.11), side: THREE.BackSide })));
    for (const [x, y, z, w, h, c] of [
      [-4.8, 3.9, 4.9, 4.4, 5.2, [17.5, 16.2, 14.5]], // main key softbox (gives crisp catchlights)
      [6.4, 2.6, 2.8, 2.4, 6.2, [1.9, 2.1, 2.5]],     // subdued cool shadow-side return (keeps real form)
      [-3.4, 5.6, -6.6, 4.8, 2.4, [3.2, 3.5, 4.0]],   // gentle overhead hair separation
      [4.9, 4.0, -5.6, 2.4, 5.2, [6.2, 5.7, 5.2]],    // shadow-side rim card
      [0, -4, 3, 10, 7, [0.75, 0.70, 0.65]],          // subtle warm floor bounce
    ]) {
      const card = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color(...c), side: THREE.DoubleSide })); card.position.set(x, y, z); card.lookAt(0, 1.2, 0); room.add(card);
    }
    scene.environment = new THREE.PMREMGenerator(renderer).fromScene(room, 0.02).texture;
  }

  // ---- the sweep of seamless studio paper (with fine tactile paper tooth and subtle floor sheen variation)
  const profile = []; const R = 2.6, BACK = -4.6;
  profile.push([18, 0]); for (let z = 14; z > BACK + R; z -= 1.2) profile.push([z, 0]);
  for (let i = 0; i <= 24; i++) { const a = (i / 24) * Math.PI / 2; profile.push([BACK + R - R * Math.sin(a), R - R * Math.cos(a)]); } profile.push([BACK, 12]);
  const paper = new THREE.BufferGeometry(); {
    const P = [], UV = [], I = [], half = 90; let arc = 0;
    profile.forEach(([z, y], idx) => {
      if (idx > 0) arc += Math.hypot(z - profile[idx - 1][0], y - profile[idx - 1][1]);
      P.push(-half, y, z, half, y, z);
      UV.push(-half / 3.6, arc / 3.6, half / 3.6, arc / 3.6);
    });
    for (let i = 0; i < profile.length - 1; i++) { const a = i * 2; I.push(a, a + 1, a + 2, a + 1, a + 3, a + 2); }
    paper.setAttribute('position', new THREE.Float32BufferAttribute(P, 3));
    paper.setAttribute('uv', new THREE.Float32BufferAttribute(UV, 2));
    paper.setIndex(I); paper.computeVertexNormals();
  }
  const tileTex = (draw, linear = false) => {
    const t = canvasMap(512, 512, draw);
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    if (linear) t.colorSpace = THREE.NoColorSpace;
    return t;
  };
  let pr = 1337; const prng = () => { pr = (pr * 16807) % 2147483647; return (pr - 1) / 2147483646; };
  const paperAlbedo = tileTex((c, W, H) => {
    c.fillStyle = '#fafafa'; c.fillRect(0, 0, W, H);
    // Soft broad paper tone clouds (seamless via wrapped stamps)
    for (let i = 0; i < 64; i++) {
      const x = prng() * W, y = prng() * H, r = 36 + prng() * 88, v = prng() > 0.5 ? 255 : 232, a = 0.045 + prng() * 0.04;
      for (const ox of [-W, 0, W]) for (const oy of [-H, 0, H]) {
        const g = c.createRadialGradient(x + ox, y + oy, 2, x + ox, y + oy, r);
        g.addColorStop(0, `rgba(${v},${v},${v},${a})`); g.addColorStop(1, `rgba(${v},${v},${v},0)`);
        c.fillStyle = g; c.fillRect(x + ox - r, y + oy - r, r * 2, r * 2);
      }
    }
    // Fine matte seamless paper grain & subtle fiber streaks
    const img = c.getImageData(0, 0, W, H), d = img.data;
    for (let i = 0; i < d.length; i += 4) {
      const n = (prng() - 0.5) * 10;
      d[i] = Math.min(255, Math.max(0, d[i] + n)); d[i + 1] = Math.min(255, Math.max(0, d[i + 1] + n)); d[i + 2] = Math.min(255, Math.max(0, d[i + 2] + n));
    }
    c.putImageData(img, 0, 0);
  });
  const paperRough = tileTex((c, W, H) => {
    c.fillStyle = 'rgb(236,236,236)'; c.fillRect(0, 0, W, H);
    for (let i = 0; i < 70; i++) {
      const x = prng() * W, y = prng() * H, r = 28 + prng() * 82, v = 212 + Math.round(prng() * 34);
      for (const ox of [-W, 0, W]) for (const oy of [-H, 0, H]) {
        const g = c.createRadialGradient(x + ox, y + oy, 2, x + ox, y + oy, r);
        g.addColorStop(0, `rgba(${v},${v},${v},0.22)`); g.addColorStop(1, `rgba(${v},${v},${v},0)`);
        c.fillStyle = g; c.fillRect(x + ox - r, y + oy - r, r * 2, r * 2);
      }
    }
  }, true);
  const paperMat = new THREE.MeshStandardMaterial({ color: 0x769e8e, map: paperAlbedo, roughnessMap: paperRough, bumpMap: paperAlbedo, bumpScale: 0.0022, roughness: 0.94, envMapIntensity: 0.30, side: THREE.DoubleSide });
  const sweep = new THREE.Mesh(paper, paperMat); sweep.receiveShadow = true; scene.add(sweep);

  // ---- light: directional studio key, crisp multi-sample sky AO, and a single motivated shadow-side rim
  const key = new THREE.DirectionalLight(0xfff3e4, 4.6), sky = new THREE.DirectionalLight(0xdce7f7, 0.55), hemi = new THREE.HemisphereLight(0xf6f8fc, 0x86b3a2, 0.06);
  const rimL = new THREE.DirectionalLight(0xdce8ff, 0.35), rimR = new THREE.DirectionalLight(0xffe7cf, 1.0), glow = new THREE.SpotLight(0xffffff, 60, 0, 1.2, 1, 1.15);
  for (const [l, res] of [[key, 2048], [sky, 2048]]) { l.castShadow = true; l.shadow.mapSize.set(res, res); scene.add(l, l.target); }
  key.shadow.radius = 1.05; sky.shadow.radius = 2.0; scene.add(hemi, rimL, rimL.target, rimR, rimR.target, glow, glow.target);
  const at = new THREE.Vector3(0, 1, 0), dir = new THREE.Vector3(), U = new THREE.Vector3(), V = new THREE.Vector3(); let reach = 3, soft = 0.062, keyDir = new THREE.Vector3(-0.84, 0.60, 0.50);
  /** Light for a scene about `at` (m), as wide as `reach`. */
  function look({ paper: p = '#6c9686', keyI = 4.6, skyI = 0.54, hemiI = 0.06, env = 0.25, rim = 0.32, rimWarm = 0.95, glowI = 24, glowColor = null, keyColor = '#fff3e4', skyColor = '#dce7f7', from = [-0.84, 0.60, 0.50], softness = 0.062 } = {}) {
    paperMat.color.set(p); hemi.color.set('#f4f7fc'); hemi.groundColor.set(p).lerp(new THREE.Color('#2a2824'), 0.28); hemi.intensity = hemiI; key.intensity = keyI; key.color.set(keyColor); sky.intensity = skyI; sky.color.set(skyColor); scene.environmentIntensity = env;
    rimL.intensity = rim; rimR.intensity = rimWarm; glow.intensity = glowI; glow.color.set(glowColor ?? p).lerp(new THREE.Color('#ffffff'), 0.38); soft = softness; keyDir.set(...from).normalize(); scene.background = paperMat.color;
  }
  function aim(center, radius = 3) {
    at.copy(center); reach = radius; const D = Math.max(6, radius * 2.5);
    for (const l of [key, sky]) { const c = l.shadow.camera; c.left = c.bottom = -radius; c.right = c.top = radius; c.near = 0.1; c.far = D * 2; c.updateProjectionMatrix(); l.shadow.bias = (l === key ? -0.00014 : -0.00018) * Math.max(0.25, radius / 3); l.shadow.normalBias = (l === key ? 1.15 : 1.35) * (2 * radius) / l.shadow.mapSize.x; l.target.position.copy(at); }
    rimL.position.copy(at).add(dir.set(-2.3, 2.5, -3.1)); rimR.position.copy(at).add(dir.set(2.9, 2.0, -2.6)); rimL.target.position.copy(at); rimR.target.position.copy(at);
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

  // ---- clothes rail: studio rolling garment rack with wooden hangers, collars, sleeves and woven fabrics
  {
    const g = new THREE.Group(), brass = std('#c29c56', 0.28, 0.92), iron = std('#26282a', 0.42, 0.7), wood = std('#7c5636', 0.58, 0), w = 1.80, h = 1.68;
    // Frame: vertical posts, curved top bar, lower crossbars, and 4 studio caster wheels flush on y = 0
    for (const x of [-w / 2, w / 2]) {
      g.add(
        mesh(new THREE.CylinderGeometry(0.013, 0.013, h - 0.06, 20), brass, x, (h + 0.06) / 2, 0),
        mesh(new THREE.CylinderGeometry(0.017, 0.017, 0.03, 18), brass, x, h - 0.015, 0),
        mesh(new THREE.BoxGeometry(0.026, 0.024, 0.50), brass, x, 0.056, 0),
      );
      for (const z of [-0.22, 0.22]) {
        const wheel = mesh(new THREE.CylinderGeometry(0.022, 0.022, 0.014, 18), iron, x, 0.022, z); wheel.rotation.z = Math.PI / 2;
        const fork = mesh(new THREE.CylinderGeometry(0.006, 0.008, 0.024, 10), brass, x, 0.042, z);
        g.add(wheel, fork);
      }
    }
    const bar = (rad, len, y, z = 0) => { const m = mesh(new THREE.CylinderGeometry(rad, rad, len, 20), brass, 0, y, z); m.rotation.z = Math.PI / 2; return m; };
    g.add(bar(0.013, w + 0.14, h), bar(0.009, w, 0.064, -0.09), bar(0.009, w, 0.064, 0.09));
    for (const x of [-w / 2 - 0.07, w / 2 + 0.07]) g.add(mesh(new THREE.SphereGeometry(0.016, 16, 12), brass, x, h, 0));

    // Procedural cloth texture for hanging wardrobe pieces (weave + optional plaid/stripes/denim/floral)
    const fabricTex = (base, accent = null, pat = 'weave') => canvasMap(256, 256, (c, W, H) => {
      c.fillStyle = base; c.fillRect(0, 0, W, H);
      if (pat === 'plaid' && accent) {
        c.fillStyle = accent; c.globalAlpha = 0.42;
        for (let k = 0; k < W; k += 42) { c.fillRect(k, 0, 12, H); c.fillRect(0, k, W, 12); }
        c.fillStyle = '#e6decb'; c.globalAlpha = 0.26;
        for (let k = 18; k < W; k += 42) { c.fillRect(k, 0, 3, H); c.fillRect(0, k, W, 3); }
      } else if (pat === 'stripe' && accent) {
        c.fillStyle = accent; c.globalAlpha = 0.48;
        for (let k = 0; k < H; k += 14) c.fillRect(0, k, W, 5);
      } else if (pat === 'denim') {
        c.fillStyle = '#a8bed4'; c.globalAlpha = 0.12;
        for (let k = 0; k < W; k += 3) c.fillRect(k, 0, 1, H);
      }
      c.globalAlpha = 0.09; c.fillStyle = '#000000';
      for (let y = 0; y < H; y += 3) c.fillRect(0, y, W, 1);
      c.globalAlpha = 0.06; c.fillStyle = '#ffffff';
      for (let x = 0; x < W; x += 4) c.fillRect(x, 0, 1, H);
      c.globalAlpha = 1;
    });

    // Shared wooden hanger geometry (hook wraps cleanly over the rail bar; arched wood shoulder arms along local X)
    const hookCurve = new THREE.CatmullRomCurve3([[-0.015, 0.004, 0], [-0.012, 0.018, 0], [0.009, 0.018, 0], [0.016, 0.002, 0], [0.004, -0.022, 0], [0, -0.056, 0]].map((v) => new THREE.Vector3(...v)));
    const hookGeo = new THREE.TubeGeometry(hookCurve, 22, 0.0026, 8, false);
    const armCurve = new THREE.CatmullRomCurve3([[-0.205, -0.106, 0], [-0.12, -0.072, 0], [0, -0.055, 0], [0.12, -0.072, 0], [0.205, -0.106, 0]].map((v) => new THREE.Vector3(...v)));
    const armGeo = new THREE.TubeGeometry(armCurve, 24, 0.0085, 10, false);

    // A recognizable hanging garment: wooden hanger + collar + sculpted torso with shoulder curve, soft gravity pleats, and draped sleeves
    const cloth = ({ color, accent = null, pat = 'weave', len, wide, sleeves = 0.56, flare = 0.04, open = false, collar = false, x, turn }) => {
      const piece = new THREE.Group(); piece.position.set(x, h, 0); piece.rotation.y = Math.PI / 2 + turn;
      piece.add(new THREE.Mesh(hookGeo, brass), new THREE.Mesh(armGeo, wood));
      const tex = fabricTex(color, accent, pat); tex.wrapS = tex.wrapT = THREE.RepeatWrapping; tex.repeat.set(2.2, len * 2.8);
      const mat = new THREE.MeshPhysicalMaterial({ map: tex, roughness: pat === 'denim' ? 0.88 : 0.92, metalness: 0, sheen: 0.35, sheenRoughness: 0.72, side: THREE.DoubleSide });
      // Sculpted draped torso tube fitted to the curved wooden shoulders down to a softly pleated curved hem
      const q = new THREE.PlaneGeometry(1, 1, 64, 40), P = q.attributes.position;
      for (let k = 0; k < P.count; k++) {
        const u = P.getX(k) + 0.5, a = u * Math.PI * 2, v = 0.5 - P.getY(k);
        const ca = Math.cos(a), sa = Math.sin(a), absC = Math.abs(ca);
        const neckCut = Math.exp(-((absC / 0.35) ** 2)) * (sa > 0 ? 0.050 : 0.016);
        const shSlope = 0.046 * (absC ** 1.35);
        const y0 = -0.060 - shSlope - neckCut * (1 - Math.min(1, v * 4.2));
        const hemCurve = 0.022 * (1 - absC * absC) * (v ** 2);
        const y = y0 - v * len - hemCurve;
        const waistIn = 0.014 * Math.sin(v * Math.PI) * (flare > 0.045 ? 1 : 0.35);
        const halfX = (0.192 + wide) * (0.94 + 0.06 * Math.min(1, v * 3)) - waistIn + flare * (v ** 1.25);
        const shoulderFull = 0.032 * (1 - 0.5 * absC * absC) * (1 - Math.min(1, v * 1.4));
        const depth = (0.032 + shoulderFull + 0.032 * v + 0.014 * Math.sin(v * Math.PI)) * (open ? 1.12 : 1);
        const fold = (v ** 1.15) * (0.020 * Math.sin(a * 5 + x * 11) + 0.010 * Math.sin(a * 9 + x * 19));
        const frontGap = open && sa > 0.70 ? 0.018 * (sa - 0.70) * (0.45 + v) : 0;
        P.setXYZ(k, halfX * ca + (ca >= 0 ? frontGap : -frontGap), y + 0.008 * v * Math.sin(a * 4 + x * 7), depth * sa + fold);
      }
      q.computeVertexNormals();
      { const n = q.attributes.normal; for (let r = 0; r <= 40; r++) { const i0 = r * 65, i1 = i0 + 64, m = new THREE.Vector3(n.getX(i0) + n.getX(i1), n.getY(i0) + n.getY(i1), n.getZ(i0) + n.getZ(i1)).normalize(); n.setXYZ(i0, m.x, m.y, m.z); n.setXYZ(i1, m.x, m.y, m.z); } }
      piece.add(new THREE.Mesh(q, mat));
      // Folded tailored collar wrap at the neckline for jackets and collared shirts
      if (collar) {
        const cq = new THREE.PlaneGeometry(1, 1, 36, 8), CP = cq.attributes.position;
        for (let k = 0; k < CP.count; k++) {
          const u = CP.getX(k) + 0.5, a = (u - 0.5) * Math.PI * 1.65 + Math.PI, v = 0.5 - CP.getY(k);
          const ca = Math.cos(a), sa = Math.sin(a);
          const rx = 0.068 + 0.022 * v, rz = 0.044 + 0.016 * v;
          const cy = -0.048 - 0.042 * v - 0.012 * Math.max(0, sa);
          CP.setXYZ(k, rx * Math.sin(a), cy, rz * ca);
        }
        cq.computeVertexNormals();
        piece.add(new THREE.Mesh(cq, mat));
      }
      // Soft tapered hanging sleeves draping naturally off the shoulders
      if (sleeves > 0.05) {
        for (const s of [-1, 1]) {
          const sq = new THREE.PlaneGeometry(1, 1, 24, 24), SP = sq.attributes.position;
          for (let k = 0; k < SP.count; k++) {
            const a = (SP.getX(k) + 0.5) * Math.PI * 2, v = 0.5 - SP.getY(k);
            const rx = 0.046 * (1 - 0.30 * v), rz = 0.032 * (1 - 0.22 * v);
            const sx = s * (0.188 + wide + 0.016 * (1 - v) + 0.012 * Math.sin(v * Math.PI * 0.8));
            const sy = -0.104 - v * sleeves;
            const sz = 0.018 * Math.sin(v * 2.1 + s * 0.7) + 0.014 * v;
            SP.setXYZ(k, sx + rx * Math.cos(a), sy, sz + rz * Math.sin(a) + 0.005 * v * Math.sin(a * 3 + x * 9));
          }
          sq.computeVertexNormals();
          piece.add(new THREE.Mesh(sq, mat));
        }
      }
      g.add(piece);
    };
    [
      { color: '#8f392c', accent: '#23272c', pat: 'plaid', len: 0.68, wide: 0.014, sleeves: 0.54, flare: 0.02, collar: true, x: -0.74, turn: 0.42 },
      { color: '#e4dccb', len: 0.90, wide: 0.006, sleeves: 0, flare: 0.055, x: -0.56, turn: 0.34 },
      { color: '#335378', pat: 'denim', len: 0.64, wide: 0.016, sleeves: 0.52, flare: 0.015, open: true, collar: true, x: -0.37, turn: 0.46 },
      { color: '#2b4a42', len: 0.96, wide: 0.008, sleeves: 0.24, flare: 0.06, x: -0.19, turn: 0.36 },
      { color: '#b58d58', len: 0.92, wide: 0.018, sleeves: 0.55, flare: 0.04, open: true, collar: true, x: 0.00, turn: 0.44 },
      { color: '#d8cfc0', accent: '#2c3d4c', pat: 'stripe', len: 0.62, wide: 0.008, sleeves: 0.24, flare: 0.01, x: 0.19, turn: 0.34 },
      { color: '#585242', len: 0.72, wide: 0.016, sleeves: 0.54, flare: 0.02, open: true, collar: true, x: 0.37, turn: 0.46 },
      { color: '#3b424a', len: 0.78, wide: 0.016, sleeves: 0.55, flare: 0.02, open: true, collar: true, x: 0.56, turn: 0.40 },
      { color: '#9c5646', len: 0.86, wide: 0.008, sleeves: 0.22, flare: 0.045, x: 0.74, turn: 0.36 },
    ].forEach(cloth);
    g.position.set(1.35, 0, -0.9); g.rotation.y = -0.3; prop('rail', g);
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
