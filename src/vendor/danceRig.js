import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const material = (color, roughness = 0.35, metalness = 0.18) =>
  new THREE.MeshStandardMaterial({ color, roughness, metalness });

const ceramic = new THREE.MeshPhysicalMaterial({color: 0xb9c6cb, roughness: 0.34, metalness: 0.18, clearcoat: 0.5, clearcoatRoughness: 0.26});
const sage = material(0xa6b8bf, 0.37);
const steel = material(0x707a7b, 0.27, 0.73);
const joint = material(0x192024, 0.64);
const visor = new THREE.MeshPhysicalMaterial({color: 0x09191e, roughness: 0.19, metalness: 0.32, clearcoat: 1, clearcoatRoughness: 0.12});
const lens = new THREE.MeshBasicMaterial({ color: 0x88e2d4, toneMapped: false });
const skinMale = material(0xa36747, 0.83, 0);
const skinFemale = material(0xc48a6c, 0.81, 0);
const hair = material(0x302523, 0.88, 0);
const teal = material(0x336463, 0.90, 0);
const plum = material(0xa25768, 0.89, 0);
const denim = material(0x344354, 0.96, 0);
const shoe = material(0xdbdad1, 0.84, 0);
const unitSphere = new THREE.SphereGeometry(1, 28, 20);

function attach(parent, object, x, y, z) {
  parent.add(object);
  object.position.set(x, y, z);
  return object;
}

function pivot(parent, x, y, z) {
  return attach(parent, new THREE.Group(), x, y, z);
}

function surface(parent, geometry, finish, x, y, z) {
  const part = new THREE.Mesh(geometry, finish);
  part.castShadow = true;
  return attach(parent, part, x, y, z);
}

function oval(parent, finish, x, y, z, width, height, depth) {
  const part = surface(parent, unitSphere, finish, x, y, z);
  part.scale.set(width, height, depth);
  return part;
}

// Profile rings are listed from bottom to top, in joint-local coordinates.
function shell(parent, finish, rings, depth, y = 0) {
  const points = rings.map(([height, radius]) => new THREE.Vector2(radius, height));
  const part = surface(parent, new THREE.LatheGeometry(points, 40), finish, 0, y, 0);
  part.scale.z = depth;
  return part;
}

// A studio reflection gives curved glass and lacquer readable highlights at any orbit angle.
export function lightRobotMaterials(renderer) {
  const studio = new RoomEnvironment();
  const generator = new THREE.PMREMGenerator(renderer);
  const reflection = generator.fromScene(studio, 0.04);
  for (const finish of [ceramic, sage, steel, visor]) {
    finish.envMap = reflection.texture;
    finish.envMapIntensity = finish === visor ? 0.30 : 0.34;
  }
  studio.dispose();
  generator.dispose();
}

// Sweep elliptical sections around the vertical axis. Each section specifies height,
// width, depth, forward offset and half-angle, allowing a panel to follow the casing.
function panel(parent, finish, rows) {
  const positions = [], uvs = [], indices = [];
  const columns = 48;
  rows.forEach(([y, width, depth, offset, arc = Math.PI], row) => {
    for (let column = 0; column <= columns; column++) {
      const u = column / columns;
      const angle = (2 * u - 1) * arc;
      positions.push(width * Math.sin(angle), y, offset + depth * Math.cos(angle));
      uvs.push(u, (y - rows[0][0]) / (rows.at(-1)[0] - rows[0][0]));
      if (row && column) {
        const d = row * (columns + 1) + column;
        const a = d - columns - 2;
        indices.push(a, a + 1, d, a, d, d - 1);
      }
    }
  });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  return surface(parent, geometry, finish, 0, 0, 0);
}

function axle(parent, side, x, y, z, radius, finish) {
  const disc = surface(parent, new THREE.CylinderGeometry(radius, radius, .012, 36),
    finish, side * x, y, z);
  disc.rotation.z = Math.PI / 2;
}

function chestMark(torso) {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 144;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#294044';
  ctx.font = '500 102px Arial, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('CIVIC', 256, 111);
  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  const ink = new THREE.MeshStandardMaterial({map, transparent: true, depthWrite: false, roughness: 0.45});
  panel(torso, ink, [[.391,.303,.214,.016,.40],[.454,.318,.217,.015,.40]]);
}

function makeHead(head, robot, female, skin) {
  if (robot) {
    const profile = [
      [.006,.050,.064,.043,.19], [.022,.078,.088,.035,.49],
      [.055,.105,.113,.025,.67], [.112,.137,.140,.009,.82],
      [.178,.156,.155,0,.91], [.233,.161,.156,-.007,.94],
      [.275,.157,.148,-.010,.89], [.305,.146,.136,-.012,.73],
      [.322,.135,.126,-.012,.43], [.328,.128,.120,-.012,.09],
    ];
    panel(head, ceramic, [[0,.001,.001,.04],
      ...profile.map(([y,w,d,z]) => [y,w,d,z]),
      [.349,.099,.098,-.011],[.364,.063,.065,-.010],[.372,.001,.001,-.010]]);
    panel(head, sage, profile.map(([y,w,d,z,arc]) => [y,w+.002,d+.003,z,arc+.04]));
    panel(head, visor, profile.map(([y,w,d,z,arc]) => [y,w+.005,d+.006,z,arc]));
    for (const side of [-1,1]) {
      const eye = oval(head, lens, side*.061,.185,.150,.020,.020,.008);
      eye.rotation.y = side*.39;
      axle(head,side,.151,.207,-.028,.076,joint);
      axle(head,side,.158,.207,-.028,.071,lens);
      axle(head,side,.164,.207,-.028,.064,sage);
      axle(head,side,.170,.207,-.028,.053,ceramic);
    }
    return [];
  }
  shell(head, skin, [[0,.045],[.021,.078],[.075,.111],[.16,.135],[.23,.131],[.28,.098],[.30,0]], .91);
  oval(head, skin, 0,.129,.117,.027,.039,.037);
  oval(head, hair, 0,.067,.088,.035,.005,.009).name = "mouth";
  oval(head, hair, 0,.231,-.015,.143,.098,.14);
  if (female) {
    oval(head, hair, 0,.19,-.122,.132,.16,.074);
    oval(head, hair, 0,.263,-.17,.085,.081,.075);
  }
  const eyes = [];
  for (const side of [-1,1]) {
    oval(head, skin, side*.13,.14,0,.026,.041,.025);
    const eye = oval(head, hair, side*.054,.155,.112,.018,.009,.009);
    eye.userData.openHeight = eye.scale.y;
    eyes.push(eye);
    oval(head, hair, side*.056,.177,.109,.026,.005,.008).rotation.z = side*.11;
  }
  return eyes;
}

function makeArm(torso, side, robot, shoulderWidth, shirt, skin) {
  const shoulder = pivot(torso, side*shoulderWidth,.56,0);
  shoulder.rotation.order = 'ZXY';
  oval(shoulder, robot ? joint : shirt, 0,0,0,.132,.134,.137);
  shell(shoulder, robot ? ceramic : shirt, [[-.32,.071],[-.27,.086],[-.14,.103],[-.045,.132],[.035,.122],[.089,.065],[.099,0]], .96);
  oval(shoulder, robot ? steel : skin, 0,-.335,0,.074,.10,.079);
  if (robot) {
    const cap = oval(shoulder,ceramic,side*.039,.004,0,.117,.146,.136);
    cap.rotation.z = -side*.29;
    oval(shoulder,lens,side*.096,-.156,.027,.009,.012,.008);
  }
  const elbow = pivot(shoulder,0,-.375,0);
  oval(elbow, robot ? joint : skin, 0,0,0,.085,.08,.08);
  shell(elbow, robot ? ceramic : skin, [[-.335,.051],[-.29,.058],[-.18,.076],[-.085,.09],[-.02,.067]], .88);
  oval(elbow, robot ? joint : skin, 0,-.335,0,.054,.047,.05);
  const wrist = pivot(elbow,0,-.335,0);
  const fingers = [];
  oval(wrist, robot ? ceramic : skin, 0,-.065,0,.063,.078,.042);
  for (let finger = 0; finger < 4; finger++) {
    const knuckle = pivot(wrist,side*(finger-1.5)*.026,-.09,.012);
    fingers.push(knuckle);
    oval(knuckle, robot ? steel : skin, 0,-.038,0,.014,.047-Math.abs(finger-1)*.005,.016);
  }
  oval(wrist, robot ? sage : skin, -side*.054,-.067,.028,.021,.047,.022).rotation.z = -side*.34;
  if (robot) {
    axle(elbow,side,.077,0,0,.055,joint);
    axle(elbow,side,.084,0,0,.035,sage);
    for (let i=0; i<4; i++) {
      oval(fingers[i],ceramic,0,-.028,.012,.012,.021,.011);
    }
  }
  return { shoulder, elbow, wrist, fingers };
}

const legLength = 0.52;

function makeLeg(scene, hips, side, robot) {
  const socket = pivot(hips,side*.164,-.045,0);
  const thigh = pivot(scene,0,0,0);
  oval(thigh, robot ? joint : denim,0,-.038,0,.116,.135,.13);
  shell(thigh, robot ? ceramic : denim, [[-.49,.078],[-.42,.105],[-.23,.14],[-.085,.153],[.018,.123]], .96);
  const shin = pivot(scene,0,0,0);
  oval(shin, robot ? steel : denim,0,0,0,.095,.104,.096);
  if (robot) {
    oval(shin,ceramic,0,-.018,.077,.081,.096,.043);
    axle(shin,side,.085,0,0,.058,joint);
    axle(shin,side,.092,0,0,.035,sage);
    const plate = oval(thigh,ceramic,side*.067,-.213,.054,.088,.199,.073);
    plate.rotation.z = -side*.09;
  }
  shell(shin, robot ? ceramic : denim, [[-.49,.065],[-.40,.07],[-.24,.104],[-.13,.115],[-.063,.093]], .98);
  const foot = pivot(scene,0,0,0);
  oval(foot,robot ? joint : denim,0,.027,0,.069,.10,.078);
  oval(foot,joint,0,-.103,.076,.112,.041,.203);
  oval(foot,robot ? ceramic : shoe,0,-.063,.071,.11,.08,.202);
  return { socket, thigh, shin, foot };
}

export function makeCharacter(scene, type) {
  const robot = type === 'robot';
  const female = type === 'female' || type === 'human3d-female';
  const skin = female ? skinFemale : skinMale;
  const shirt = female ? plum : teal;
  const hips = pivot(scene,0,0,0);
  oval(hips,robot ? ceramic : denim,0,.012,0,female ? .294 : .275,.202,.176);
  const torso = pivot(hips,0,.15,0);
  const waist = female ? .189 : .216;
  const shoulder = female ? .279 : .324;
  const core = shell(torso,robot ? joint : shirt, [[-.12,.224],[.02,waist],[.19,waist+.015],[.34,.265],[.52,shoulder],[.58,shoulder-.034],[.64,.12]], .62);
  core.name = "torsoShell";
  if (robot) {
    core.scale.x = 0.89;
    core.scale.z *= 0.84;
    panel(torso, ceramic, [[.115,.183,.126,.012],[.165,.212,.145,.010],
      [.24,.241,.163,.012],[.32,.259,.175,.012]]);
    panel(torso, ceramic, [[.252,.224,.160,.017],[.28,.252,.183,.019],
      [.325,.277,.203,.018],[.391,.302,.211,.016],[.454,.317,.214,.015],
      [.516,.326,.202,.007],[.558,.314,.181,.001],[.6,.252,.151,-.002],
      [.641,.142,.118,0],[.644,.109,.097,0]]);
    chestMark(torso);
    shell(torso, sage, [[.629,.151],[.637,.146],[.646,.117]], .82);
    for (const side of [-1,1]) axle(hips,side,.249,.004,0,.099,steel);
  }
  const neck = pivot(torso,0,.644,0);
  oval(neck,robot ? joint : skin,0,0,0,.082,.112,.081);
  const head = pivot(neck,0,.060,.009);
  const eyes = makeHead(head,robot,female,skin);
  const limbs = [-1,1].map(side => ({
    side, ...makeArm(torso,side,robot,shoulder,shirt,skin), ...makeLeg(scene,hips,side,robot),
  }));
  return { hips, torso, neck, head, eyes, limbs };
}

const down = new THREE.Vector3(0, -1, 0);
const hipPoint = new THREE.Vector3();
const knee = new THREE.Vector3();
const span = new THREE.Vector3();
const bend = new THREE.Vector3();
const bone = new THREE.Vector3();

export function poseLeg(limb, x, lift, z, yaw, pitch) {
  const { socket, foot, thigh, shin } = limb;
  limb.footLift = lift;
  limb.footYaw = yaw;
  limb.footPitch = pitch;
  const rocker = pitch > 0 ? 0.22 * Math.sin(pitch) : 0.12 * Math.sin(-pitch);
  foot.position.set(x, 0.144 + lift + rocker, z);
  foot.rotation.set(pitch, yaw, 0, 'YXZ');
  socket.getWorldPosition(hipPoint);

  // The knee is halfway along the hip-to-ankle line, offset forward
  // by the height of the isosceles triangle formed by the two leg segments.
  span.subVectors(foot.position, hipPoint);
  const distance = span.length();
  span.divideScalar(distance);
  bend.set(Math.sin(yaw + limb.kneeTurn), 0, Math.cos(yaw + limb.kneeTurn));
  bend.addScaledVector(span, -bend.dot(span)).normalize();
  const kneeOffset = Math.sqrt(Math.max(0, legLength ** 2 - (distance / 2) ** 2));
  knee.copy(hipPoint).lerp(foot.position, 0.5).addScaledVector(bend, kneeOffset);
  thigh.position.copy(hipPoint);
  thigh.quaternion.setFromUnitVectors(down, bone.subVectors(knee, hipPoint).normalize());
  shin.position.copy(knee);
  shin.quaternion.setFromUnitVectors(down, bone.subVectors(foot.position, knee).normalize());
}
