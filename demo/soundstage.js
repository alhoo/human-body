// Art-directed 3-plane architectural soundstage, 4-point lighting, and comedic props
// (stadiometer height wall, clapperboard, cable-trip hazard, surgical mole micro-scissors,
// boutique wardrobe rack, and foreground parallax C-stands/softboxes).
import * as THREE from 'three';

function makeFloorMaps() {
  const S = 1024;
  const colC = document.createElement('canvas');
  colC.width = colC.height = S;
  const g = colC.getContext('2d');

  // Warm studio architectural oak-slate deck
  g.fillStyle = '#252b31';
  g.fillRect(0, 0, S, S);

  // Subtle plank bands with slight tonal variation
  const planks = 28;
  const pw = S / planks;
  for (let i = 0; i < planks; i++) {
    const v = 35 + ((i * 17) % 7) - 3;
    g.fillStyle = `rgb(${v + 4}, ${v + 7}, ${v + 11})`;
    g.fillRect(0, i * pw, S, pw - 1.2);
    g.fillStyle = 'rgba(14, 17, 21, 0.55)';
    g.fillRect(0, (i + 1) * pw - 1.2, S, 1.2);
  }

  // Subtle architectural stage calibration arcs & crosshair in center
  const cx = S / 2, cy = S / 2;
  g.strokeStyle = 'rgba(159, 199, 184, 0.16)';
  g.lineWidth = 2;
  for (const rad of [110, 220, 340]) {
    g.beginPath();
    g.arc(cx, cy, rad, 0, Math.PI * 2);
    g.stroke();
  }
  g.strokeStyle = 'rgba(227, 226, 218, 0.12)';
  g.lineWidth = 1.5;
  g.beginPath();
  g.moveTo(cx - 380, cy); g.lineTo(cx + 380, cy);
  g.moveTo(cx, cy - 380); g.lineTo(cx, cy + 380);
  g.stroke();

  // Radial vignette fade into cyclorama base #14191e
  const vig = g.createRadialGradient(cx, cy, S * 0.22, cx, cy, S * 0.50);
  vig.addColorStop(0, 'rgba(20, 25, 30, 0.0)');
  vig.addColorStop(0.72, 'rgba(20, 25, 30, 0.42)');
  vig.addColorStop(1, 'rgba(20, 25, 30, 1.0)');
  g.fillStyle = vig;
  g.fillRect(0, 0, S, S);

  const map = new THREE.CanvasTexture(colC);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 8;
  return map;
}

function makeStadiometerTexture() {
  const W = 1024, H = 512;
  const c = document.createElement('canvas');
  c.width = W; c.height = H;
  const g = c.getContext('2d');

  // Warm architectural slate-charcoal board with sage calibration lines (zero violet!)
  const bg = g.createLinearGradient(0, 0, 0, H);
  bg.addColorStop(0, '#232c2b');
  bg.addColorStop(1, '#1a2120');
  g.fillStyle = bg;
  g.fillRect(0, 0, W, H);

  // Subtle vertical grid columns
  g.strokeStyle = 'rgba(227, 226, 218, 0.06)';
  g.lineWidth = 1;
  for (let x = 64; x < W; x += 64) {
    g.beginPath(); g.moveTo(x, 0); g.lineTo(x, H); g.stroke();
  }

  // Height range mapped on board: bottom y = 0.0m, top y = 2.20m
  const yForMeters = (m) => H - (m / 2.20) * H;
  g.font = '600 18px ui-monospace, SFMono-Regular, Menlo, monospace';
  g.textBaseline = 'middle';

  for (let cm = 20; cm <= 210; cm += 5) {
    const m = cm / 100;
    const y = yForMeters(m);
    const isMajor = cm % 10 === 0;
    const isHero = cm >= 150 && cm <= 200 && isMajor;
    g.strokeStyle = isHero
      ? 'rgba(159, 199, 184, 0.50)'
      : isMajor
        ? 'rgba(227, 226, 218, 0.20)'
        : 'rgba(227, 226, 218, 0.09)';
    g.lineWidth = isHero ? 2.2 : 1.2;
    g.beginPath();
    g.moveTo(28, y);
    g.lineTo(W - 28, y);
    g.stroke();

    if (isMajor && cm >= 100 && cm <= 200) {
      g.fillStyle = isHero ? '#9fc7b8' : 'rgba(227, 226, 218, 0.45)';
      const label = `${m.toFixed(2)} m`;
      g.fillText(label, 36, y - 11);
      g.fillText(label, W - 112, y - 11);
    }
  }

  // Top studio header badge centered cleanly between left/right height labels
  g.fillStyle = 'rgba(159, 199, 184, 0.14)';
  g.fillRect(W / 2 - 172, 14, 344, 28);
  g.fillStyle = '#e3e2da';
  g.font = '600 14px ui-monospace, SFMono-Regular, Menlo, monospace';
  g.fillText('NHANES / ANSUR II  ·  47-GENE STAGE', W / 2 - 156, 28);

  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}

function makeHazardStripeTexture() {
  const c = document.createElement('canvas');
  c.width = 256; c.height = 64;
  const g = c.getContext('2d');
  g.fillStyle = '#eab308';
  g.fillRect(0, 0, 256, 64);
  g.fillStyle = '#181a1c';
  for (let x = -64; x < 320; x += 42) {
    g.beginPath();
    g.moveTo(x, 64); g.lineTo(x + 22, 64); g.lineTo(x + 54, 0); g.lineTo(x + 32, 0);
    g.closePath();
    g.fill();
  }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.repeat.set(3, 1);
  return t;
}

function makeClapperStripeTexture() {
  const c = document.createElement('canvas');
  c.width = 256; c.height = 64;
  const g = c.getContext('2d');
  g.fillStyle = '#f1efe8';
  g.fillRect(0, 0, 256, 64);
  g.fillStyle = '#171a1d';
  for (let x = -32; x < 288; x += 48) {
    g.beginPath();
    g.moveTo(x, 64); g.lineTo(x + 24, 64); g.lineTo(x + 44, 0); g.lineTo(x + 20, 0);
    g.closePath();
    g.fill();
  }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

export function createSoundstage(renderer, scene) {
  // 1. Custom HDR softbox environment for crisp corneal catchlights, gleaming watches/rings & satin
  const envScene = new THREE.Scene();
  envScene.add(new THREE.Mesh(
    new THREE.SphereGeometry(22, 32, 16),
    new THREE.MeshBasicMaterial({ color: new THREE.Color(0.06, 0.075, 0.09), side: THREE.BackSide }),
  ));
  for (const [x, y, z, w, h, col] of [
    [-4.2, 3.9, 6.0, 5.2, 6.4, [24.0, 22.5, 20.5]], // warm key softbox
    [6.8, 2.8, 3.6, 3.6, 6.6, [2.2, 2.7, 3.4]],     // cool sky fill strip
    [-2.2, 6.2, -7.2, 6.4, 4.2, [3.0, 3.7, 4.6]],   // overhead hair rim
    [0, -3.8, 3.4, 8.2, 5.0, [1.5, 1.3, 1.1]],      // warm floor bounce
  ]) {
    const card = new THREE.Mesh(
      new THREE.PlaneGeometry(w, h),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(...col), side: THREE.DoubleSide }),
    );
    card.position.set(x, y, z);
    card.lookAt(0, 1.15, 0);
    envScene.add(card);
  }
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(envScene, 0.018).texture;
  scene.environmentIntensity = 0.42;

  scene.background = new THREE.Color(0x14191e);
  scene.fog = new THREE.FogExp2(0x14191e, 0.042);

  // 2. 4-point cinematic studio lights
  const hemi = new THREE.HemisphereLight(0xdce8f2, 0x2b2824, 0.62);
  scene.add(hemi);

  const keyLight = new THREE.DirectionalLight(0xfff2e2, 2.55);
  keyLight.position.set(-3.1, 4.1, 3.4);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(2048, 2048);
  keyLight.shadow.bias = -0.00022;
  keyLight.shadow.normalBias = 0.0065;
  Object.assign(keyLight.shadow.camera, { left: -3.6, right: 3.6, top: 2.8, bottom: -1.2, near: 0.5, far: 14 });
  scene.add(keyLight, keyLight.target);

  const fillLight = new THREE.DirectionalLight(0xb8d0ea, 0.72);
  fillLight.position.set(3.4, 2.2, 2.6);
  const rimLight = new THREE.DirectionalLight(0xd4e7ff, 1.35);
  rimLight.position.set(-1.6, 3.1, -3.8);
  const rimLightR = new THREE.DirectionalLight(0xffe5c4, 0.85);
  rimLightR.position.set(2.2, 2.6, -3.4);
  const bounceLight = new THREE.DirectionalLight(0xf3d7be, 0.42);
  bounceLight.position.set(0, -1.2, 2.2);
  scene.add(fillLight, rimLight, rimLightR, bounceLight);

  // 3. Midground stage deck
  const floor = new THREE.Mesh(
    new THREE.CircleGeometry(10.5, 96),
    new THREE.MeshStandardMaterial({
      map: makeFloorMaps(),
      roughness: 0.78,
      metalness: 0.05,
    }),
  );
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = -0.001;
  floor.receiveShadow = true;
  scene.add(floor);

  // 4. Background architectural depth plane (z = -3.4 .. -6.2m) for genuine multi-plane 3D parallax
  const backgroundGroup = new THREE.Group();
  scene.add(backgroundGroup);

  // Curved infinity cove backdrop wall
  const coveGeo = new THREE.CylinderGeometry(8.2, 8.2, 5.2, 64, 1, true, Math.PI * 0.68, Math.PI * 0.64);
  const coveMat = new THREE.MeshStandardMaterial({
    color: 0x1e262d,
    roughness: 0.92,
    metalness: 0.02,
    side: THREE.BackSide,
  });
  const cove = new THREE.Mesh(coveGeo, coveMat);
  cove.position.set(0, 2.55, 1.8);
  backgroundGroup.add(cove);

  // Slatted warm walnut acoustic wall panels (left & right wings) + warm tungsten vertical accent tubes
  const slatMat = new THREE.MeshStandardMaterial({ color: 0x4b3526, roughness: 0.72, metalness: 0.05 });
  const frameDarkMat = new THREE.MeshStandardMaterial({ color: 0x181d22, roughness: 0.55, metalness: 0.45 });
  const warmLedMat = new THREE.MeshBasicMaterial({ color: 0xffd59e });
  const sageLedMat = new THREE.MeshBasicMaterial({ color: 0x9fc7b8 });

  for (const side of [-1, 1]) {
    const panel = new THREE.Group();
    panel.position.set(side * 2.85, 0, -3.35);
    panel.rotation.y = -side * 0.24;
    const backing = new THREE.Mesh(new THREE.BoxGeometry(1.95, 3.1, 0.08), frameDarkMat);
    backing.position.y = 1.55;
    panel.add(backing);
    const slatGeo = new THREE.BoxGeometry(0.055, 2.94, 0.045);
    for (let i = -10; i <= 10; i++) {
      const slat = new THREE.Mesh(slatGeo, slatMat);
      slat.position.set(i * 0.086, 1.55, 0.055);
      slat.castShadow = true;
      panel.add(slat);
    }
    // Warm vertical practical LED tube beside acoustic panel (creates lush bokeh circles in close-ups!)
    const led = new THREE.Mesh(new THREE.CylinderGeometry(0.018, 0.018, 2.65, 12), warmLedMat);
    led.position.set(-side * 1.06, 1.45, 0.08);
    panel.add(led);
    backgroundGroup.add(panel);
  }

  // Overhead studio lighting truss & practical fresnel cans (z = -2.8m, y = 3.25m)
  const truss = new THREE.Group();
  truss.position.set(0, 3.25, -2.9);
  const barMain = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.032, 8.4, 16), frameDarkMat);
  barMain.rotation.z = Math.PI / 2;
  truss.add(barMain);
  for (const lx of [-2.8, -1.4, 0, 1.4, 2.8]) {
    const can = new THREE.Group();
    can.position.set(lx, -0.16, 0.08);
    can.rotation.x = 0.42;
    const body = new THREE.Mesh(new THREE.CylinderGeometry(0.09, 0.11, 0.22, 16), frameDarkMat);
    body.rotation.x = Math.PI / 2;
    const lens = new THREE.Mesh(
      new THREE.CircleGeometry(0.082, 20),
      lx === 0 ? sageLedMat : warmLedMat,
    );
    lens.position.z = 0.115;
    can.add(body, lens);
    truss.add(can);
  }
  backgroundGroup.add(truss);

  // Subtle practical background bokeh bulbs along back baseboard
  for (const bx of [-3.4, -1.9, -0.65, 0.65, 1.9, 3.4]) {
    const footLamp = new THREE.Mesh(
      new THREE.SphereGeometry(0.035, 12, 12),
      Math.abs(bx) < 1 ? sageLedMat : warmLedMat,
    );
    footLamp.position.set(bx, 0.06, -4.1);
    backgroundGroup.add(footLamp);
  }

  // 5. Calibrated Stadiometer Height Wall (Act 1 Casting Call)
  const stadiometer = new THREE.Group();
  stadiometer.position.set(0, 0, -1.12);
  const stadBoard = new THREE.Mesh(
    new THREE.BoxGeometry(3.85, 2.20, 0.06),
    new THREE.MeshStandardMaterial({ map: makeStadiometerTexture(), roughness: 0.82, metalness: 0.04 }),
  );
  stadBoard.position.y = 1.10;
  stadBoard.receiveShadow = true;
  stadBoard.castShadow = true;
  const stadBase = new THREE.Mesh(new THREE.BoxGeometry(4.0, 0.05, 0.26), frameDarkMat);
  stadBase.position.y = 0.025;
  stadiometer.add(stadBoard, stadBase);
  scene.add(stadiometer);

  // 6. Tailored Boutique Wardrobe Rack (Act 6 Dressing Up & Cast Finale)
  const wardrobeRack = new THREE.Group();
  wardrobeRack.position.set(1.55, 0, -1.15);
  wardrobeRack.rotation.y = -0.38;
  const brassMat = new THREE.MeshStandardMaterial({ color: 0xc9a35e, roughness: 0.26, metalness: 0.88 });
  const rackW = 1.35, rackH = 1.66;
  for (const sx of [-rackW / 2, rackW / 2]) {
    const upright = new THREE.Mesh(new THREE.CylinderGeometry(0.016, 0.016, rackH, 14), brassMat);
    upright.position.set(sx, rackH / 2, 0);
    upright.castShadow = true;
    const foot = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.03, 0.48), frameDarkMat);
    foot.position.set(sx, 0.015, 0);
    wardrobeRack.add(upright, foot);
  }
  const topRail = new THREE.Mesh(new THREE.CylinderGeometry(0.016, 0.016, rackW + 0.08, 14), brassMat);
  topRail.rotation.z = Math.PI / 2;
  topRail.position.y = rackH;
  const bottomShelf = new THREE.Mesh(new THREE.BoxGeometry(rackW, 0.03, 0.36), slatMat);
  bottomShelf.position.y = 0.11;
  wardrobeRack.add(topRail, bottomShelf);

  // Hanging stylized 3D garments on the rack for rich visual context
  const garmentColors = [0x8f3a32, 0x3b596a, 0xc9a978, 0x385848, 0xd8cec0, 0x6b4b3a];
  garmentColors.forEach((hex, idx) => {
    const gx = -0.46 + idx * 0.185;
    const len = 0.62 + ((idx * 3) % 4) * 0.11;
    const gMesh = new THREE.Mesh(
      new THREE.CylinderGeometry(0.035, 0.075, len, 10),
      new THREE.MeshStandardMaterial({ color: hex, roughness: 0.78 }),
    );
    gMesh.scale.set(0.45, 1, 1.85);
    gMesh.position.set(gx, rackH - 0.12 - len / 2, 0);
    gMesh.rotation.y = 0.18 + (idx % 2) * 0.1;
    gMesh.castShadow = true;
    const hook = new THREE.Mesh(new THREE.TorusGeometry(0.025, 0.004, 8, 14, Math.PI), brassMat);
    hook.position.set(gx, rackH + 0.01, 0);
    wardrobeRack.add(gMesh, hook);
  });
  scene.add(wardrobeRack);

  // 7. Yellow & Black "CAUTION" Cable Ramp + Knockable Orange Safety Cone (Act 2/3 Trip Gag)
  const cableHazard = new THREE.Group();
  const rampMesh = new THREE.Mesh(
    new THREE.BoxGeometry(1.35, 0.13, 0.28),
    new THREE.MeshStandardMaterial({ map: makeHazardStripeTexture(), roughness: 0.55, metalness: 0.1 }),
  );
  rampMesh.position.y = 0.065;
  rampMesh.castShadow = rampMesh.receiveShadow = true;
  // Thick black studio power cable snaking out of both ends of the ramp
  const cableCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(-1.8, 0.018, 0.22),
    new THREE.Vector3(-0.68, 0.03, 0.0),
    new THREE.Vector3(0.68, 0.03, 0.0),
    new THREE.Vector3(1.9, 0.018, -0.35),
  ]);
  const cableTube = new THREE.Mesh(
    new THREE.TubeGeometry(cableCurve, 32, 0.022, 10, false),
    new THREE.MeshStandardMaterial({ color: 0x15171a, roughness: 0.48 }),
  );
  cableTube.castShadow = true;

  const conePivot = new THREE.Group();
  conePivot.position.set(0.56, 0, 0.22);
  const coneMat = new THREE.MeshStandardMaterial({ color: 0xf97316, roughness: 0.42 });
  const coneWhite = new THREE.MeshStandardMaterial({ color: 0xf3f4f6, roughness: 0.5 });
  const coneBase = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.025, 0.24), coneMat);
  coneBase.position.y = 0.0125;
  const coneBody = new THREE.Mesh(new THREE.ConeGeometry(0.088, 0.36, 18), coneMat);
  coneBody.position.y = 0.19;
  coneBody.castShadow = true;
  const coneBand = new THREE.Mesh(new THREE.CylinderGeometry(0.048, 0.064, 0.08, 18), coneWhite);
  coneBand.position.y = 0.22;
  conePivot.add(coneBase, coneBody, coneBand);

  cableHazard.add(rampMesh, cableTube, conePivot);
  cableHazard.visible = false;
  scene.add(cableHazard);

  // 8. 3D Hinged Studio Clapperboard (snaps on "ACTION!" at 7.55s!)
  const clapper = new THREE.Group();
  const slateBoard = new THREE.Mesh(
    new THREE.BoxGeometry(0.36, 0.24, 0.016),
    new THREE.MeshStandardMaterial({ color: 0x171b20, roughness: 0.65 }),
  );
  const stripeTex = makeClapperStripeTexture();
  const lowerBar = new THREE.Mesh(
    new THREE.BoxGeometry(0.36, 0.038, 0.018),
    new THREE.MeshStandardMaterial({ map: stripeTex, roughness: 0.5 }),
  );
  lowerBar.position.y = 0.138;
  const upperHinge = new THREE.Group();
  upperHinge.position.set(-0.18, 0.157, 0);
  const upperBar = new THREE.Mesh(
    new THREE.BoxGeometry(0.36, 0.038, 0.018),
    new THREE.MeshStandardMaterial({ map: stripeTex, roughness: 0.5 }),
  );
  upperBar.position.set(0.18, 0.019, 0);
  upperHinge.add(upperBar);
  clapper.add(slateBoard, lowerBar, upperHinge);
  clapper.visible = false;
  scene.add(clapper);

  // 9. Gleaming 3D Surgical Micro-Scissors + Popping 3D Mole Dome (Act 5 Mole-Snip Gag)
  const moleRig = new THREE.Group();
  const steelMat = new THREE.MeshStandardMaterial({ color: 0xe7edf2, roughness: 0.14, metalness: 0.96 });
  const scissors = new THREE.Group();
  const makeBlade = (sign) => {
    const pivot = new THREE.Group();
    const blade = new THREE.Mesh(new THREE.BoxGeometry(0.036, 0.0028, 0.0012), steelMat);
    blade.position.set(0.017, 0, sign * 0.0007);
    const shank = new THREE.Mesh(new THREE.CylinderGeometry(0.0013, 0.0016, 0.044, 10), steelMat);
    shank.rotation.z = Math.PI / 2;
    shank.position.set(-0.022, sign * 0.003, sign * 0.0007);
    const ring = new THREE.Mesh(new THREE.TorusGeometry(0.0085, 0.0015, 10, 22), steelMat);
    ring.position.set(-0.050, sign * 0.009, sign * 0.0007);
    pivot.add(blade, shank, ring);
    return pivot;
  };
  const bladeA = makeBlade(1);
  const bladeB = makeBlade(-1);
  const screw = new THREE.Mesh(new THREE.CylinderGeometry(0.0018, 0.0018, 0.0035, 12), brassMat);
  screw.rotation.x = Math.PI / 2;
  scissors.add(bladeA, bladeB, screw);

  // Detached 3D raised intradermal mole dome that pops off when snipped!
  const moleMat = new THREE.MeshStandardMaterial({ color: 0x4e2e1e, roughness: 0.52, metalness: 0.02 });
  const detachedMole = new THREE.Mesh(
    new THREE.SphereGeometry(0.0036, 18, 14),
    moleMat,
  );
  detachedMole.scale.set(1.15, 0.72, 1.0);
  moleRig.add(scissors, detachedMole);
  moleRig.visible = false;
  scene.add(moleRig);

  // 10. Foreground Parallax Plane (C-stand tripods & softbox diffusion frames at z = +2.1 .. +3.1m)
  const foregroundGroup = new THREE.Group();
  scene.add(foregroundGroup);

  function makeCStand(x, z, yaw, height = 1.95) {
    const g = new THREE.Group();
    g.position.set(x, 0, z);
    g.rotation.y = yaw;
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.015, 0.018, height, 12), frameDarkMat);
    pole.position.y = height / 2;
    g.add(pole);
    for (let k = 0; k < 3; k++) {
      const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.011, 0.011, 0.52, 10), frameDarkMat);
      leg.position.set(Math.cos(k * 2.09) * 0.18, 0.16, Math.sin(k * 2.09) * 0.18);
      leg.rotation.z = -Math.cos(k * 2.09) * 0.72;
      leg.rotation.x = Math.sin(k * 2.09) * 0.72;
      g.add(leg);
    }
    const softbox = new THREE.Group();
    softbox.position.set(0, height, 0);
    softbox.rotation.y = -yaw * 0.6;
    const boxHousing = new THREE.Mesh(new THREE.BoxGeometry(0.54, 0.38, 0.18), frameDarkMat);
    const diffuser = new THREE.Mesh(
      new THREE.PlaneGeometry(0.48, 0.32),
      new THREE.MeshBasicMaterial({ color: 0x2d373d }),
    );
    diffuser.position.z = -0.092;
    diffuser.rotation.y = Math.PI;
    const rimPip = new THREE.Mesh(new THREE.BoxGeometry(0.52, 0.018, 0.02), warmLedMat);
    rimPip.position.set(0, 0.18, 0.08);
    softbox.add(boxHousing, diffuser, rimPip);
    g.add(softbox);
    return g;
  }

  // Placed wide off-axis in foreground so lateral camera dollies sweep past their edges for rich 3D parallax
  foregroundGroup.add(
    makeCStand(-2.25, 2.35, 0.45, 1.82),
    makeCStand(2.30, 2.25, -0.48, 1.88),
    makeCStand(-3.15, 1.25, 0.65, 2.10),
    makeCStand(3.10, 1.15, -0.62, 2.05),
  );

  function setMood(mode = 'studio') {
    if (mode === 'surgical') {
      keyLight.color.setHex(0xf7fbff);
      keyLight.intensity = 2.75;
      fillLight.intensity = 0.92;
      scene.background.setHex(0x11171c);
    } else if (mode === 'finale') {
      keyLight.color.setHex(0xffe9cf);
      keyLight.intensity = 2.85;
      fillLight.intensity = 0.65;
      rimLightR.intensity = 1.25;
      scene.background.setHex(0x13181d);
    } else {
      keyLight.color.setHex(0xfff2e2);
      keyLight.intensity = 2.55;
      fillLight.intensity = 0.75;
      rimLightR.intensity = 0.85;
      scene.background.setHex(0x14191e);
    }
    scene.fog.color.copy(scene.background);
  }

  return {
    keyLight,
    fillLight,
    rimLight,
    floor,
    backgroundGroup,
    foregroundGroup,
    stadiometer,
    wardrobeRack,
    cableHazard,
    conePivot,
    clapper,
    clapperHinge: upperHinge,
    moleRig,
    scissors,
    scissorBladeA: bladeA,
    scissorBladeB: bladeB,
    detachedMole,
    setMood,
  };
}
