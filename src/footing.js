// Feet on the floor. A gait decides where the ankle goes and how far the foot tips; what the joints and the size of the foot leave of
// that can push the ball of the foot into the floor (28 mm for a stiff ankle of 80 at a fast walk). A real leg then gives at the knee, so
// here the ankle of that leg is raised until the sole touches, with the foot kept as it was. The same frees the toes of a foot that swings
// through too low. Only motions that say how much weight each foot carries
// (`limb.footLoad`) are treated: walking and some of the dances.
import * as THREE from 'three';
import { BONE } from './vendor/bases.js';

const _a = new THREE.Vector3(), _b = new THREE.Vector3(), _c = new THREE.Vector3(), _span = new THREE.Vector3(), _bend = new THREE.Vector3(), _p = new THREE.Vector3(), _q = new THREE.Quaternion(), _r = new THREE.Quaternion(), _w = new THREE.Quaternion();

export function createFooting(character, parent, rig, scale) {
  const bone = (n) => character.bones[BONE[`Bip01_${n}`]], toParent = new THREE.Matrix4(), upQ = new THREE.Quaternion();
  const legs = rig.limbs.map((limb) => { const s = limb.side > 0 ? 'L' : 'R'; return { limb, side: limb.side, thigh: bone(`${s}_Thigh`), calf: bone(`${s}_Calf`), foot: bone(`${s}_Foot`), points: [] }; });
  let mesh = null;

  /** Lowest points of each foot, or of its shoe: one for every 2 x 2 cm. */
  function sample() {
    const now = character.garments?.find((m) => m.name === 'shoes') ?? character.meshes.body;
    if (now === mesh) return;
    mesh = now;
    const P = mesh.geometry.getAttribute('position'), cells = new Map();
    let floor = Infinity; for (let i = 0; i < P.count; i++) floor = Math.min(floor, P.getY(i));
    for (let i = 0; i < P.count; i++) {
      if (P.getY(i) > floor + 0.03) continue;
      const key = `${P.getX(i) > 0 ? 1 : -1},${Math.round(P.getX(i) / 0.02)},${Math.round(P.getZ(i) / 0.02)}`, old = cells.get(key);
      if (old === undefined || P.getY(i) < P.getY(old)) cells.set(key, i);
    }
    for (const leg of legs) leg.points = [...cells.values()].filter((i) => P.getX(i) > 0 === leg.side > 0);
  }
  const lowest = (leg) => leg.points.reduce((y, i) => Math.min(y, mesh.getVertexPosition(i, _p).applyMatrix4(mesh.matrixWorld).applyMatrix4(toParent).y), Infinity);
  const place = (node, out) => node.getWorldPosition(out).applyMatrix4(toParent);
  const turn = (node, from, to) => { // turn a bone so that `from`, a direction in the parent's space, becomes `to`
    node.getWorldQuaternion(_q).premultiply(upQ);
    _q.premultiply(_r.setFromUnitVectors(from.normalize(), to.normalize()));
    node.quaternion.copy(node.parent.getWorldQuaternion(_r).premultiply(upQ).invert().multiply(_q));
    node.updateMatrixWorld(true);
  };
  function raise({ thigh, calf, foot }, by) {
    const H = place(thigh, new THREE.Vector3()), K = place(calf, new THREE.Vector3()), A = place(foot, new THREE.Vector3()), upper = H.distanceTo(K), lower = K.distanceTo(A);
    foot.getWorldQuaternion(_w);
    const goal = A.clone(); goal.y += by;
    _span.subVectors(goal, H);
    const d = THREE.MathUtils.clamp(_span.length(), Math.abs(upper - lower) + 1e-4, upper + lower - 1e-5); _span.normalize();
    // the knee keeps its direction; a straight one gives to the front of its own thigh
    const front = _c.set(0, 0, 1).applyQuaternion(thigh.getWorldQuaternion(_q).premultiply(upQ));
    _bend.subVectors(K, H); _bend.addScaledVector(_span, -_bend.dot(_span));
    if (_bend.length() < 0.02 * upper || _bend.dot(front) < 0) _bend.copy(front).addScaledVector(_span, -front.dot(_span));
    _bend.normalize();
    const x = (d * d + upper * upper - lower * lower) / (2 * d), knee = H.clone().addScaledVector(_span, x).addScaledVector(_bend, Math.sqrt(Math.max(0, upper * upper - x * x)));
    turn(thigh, _a.subVectors(K, H), _b.subVectors(knee, H));
    place(calf, K); place(foot, A);
    turn(calf, _a.subVectors(A, K), _b.copy(H).addScaledVector(_span, d).sub(K));
    foot.quaternion.copy(calf.getWorldQuaternion(_r).invert().multiply(_w));
    foot.updateMatrixWorld(true);
  }

  return () => {
    const walking = legs.filter(({ limb }) => limb.footLoad !== undefined && !limb.kneeTarget), stands = ({ limb }) => limb.footLoad > 0 && limb.footLift === 0;
    if (!walking.some(stands)) return;
    sample();
    character.group.updateMatrixWorld(true);
    toParent.copy(parent.matrixWorld).invert(); parent.getWorldQuaternion(upQ).invert();
    const heights = walking.map(lowest), high = Math.min(...heights.filter((_, i) => stands(walking[i])));
    const down = Math.max(0, Math.min(high, 0.02 * scale)); // nothing touches: come down
    if (down) { character.group.position.y -= down; character.group.updateMatrixWorld(true); }
    walking.forEach((leg, i) => { const deep = down - heights[i]; if (deep > 1e-4) raise(leg, Math.min(deep, 0.06 * scale)); });
  };
}
