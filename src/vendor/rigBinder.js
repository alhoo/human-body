// Dance-rig skeletal retargeter (extracted from character-generator/runtime.js).
import * as THREE from 'three';
import { BONE } from './bases.js';
import {
  buildAnatomicalFrame,
  computeFrameDeltaQuat,
  solveAnatomicalFoot,
  SPINE_FRACTIONS,
} from './skeletonMath.js';
import {
  JOINT_LIMITS,
  limitElbow,
  limitSegment,
  limitShoulder,
  limitWrist,
  createBodyVolume,
  swingArmClear,
  makeArmModel,
  solveLimitedLeg,
} from './jointLimits.js';

const FOOT_PITCH_AIRBORNE = [-Math.PI, Math.PI];
const DOWN = new THREE.Vector3(0, -1, 0);
const IDENTITY_QUAT = new THREE.Quaternion();

const _wVec = () => new THREE.Vector3();
const _wPos = (node) => node.getWorldPosition(_wVec());

function bindGeneratorSegment(node, child) {
  const rest = node.getWorldQuaternion(new THREE.Quaternion());
  const direction = child ? _wPos(child).sub(_wPos(node)).normalize() : null;
  return { node, rest, direction };
}

/**
 * Mounts a Character Generator `character` onto a `dance/robot.js` kinematic rig `parent`
 * (hiding the fallback procedural geometry) and returns a per-frame `update()` function
 * that solves full anatomical legs (2-bone IK + 3-rocker MTP toes), vertebral spine,
 * clavicle-coupled arms, and head tracking.
 */
export function bindCharacterToDanceRig(character, parent, rig, {
  matchLegLength = true,
  scaleOverride = null,
  // Anatomical range of motion for every joint (see jointLimits.js). Poses inside the limits are
  // untouched; `false` restores raw choreography, or pass a JOINT_LIMITS-shaped object.
  jointLimits = true,
} = {}) {
  const resolveLimits = (value) => (value ? (value === true ? JOINT_LIMITS : value) : null);
  let limits = resolveLimits(jointLimits);
  const model = character.group;
  const bone = (name) => character.bones[BONE['Bip01_' + name]];

  // Ensure bind pose with identity bone rotations before measuring anatomical landmarks
  for (const b of character.bones) b.quaternion.identity();
  model.position.set(0, 0, 0);
  model.rotation.set(0, 0, 0);
  model.scale.set(1, 1, 1);
  model.updateMatrixWorld(true);

  const hip = bone('Pelvis');
  const spineNode = bone('Spine');
  const spine1Node = bone('Spine1');
  const spine2Node = bone('Spine2');
  const neckNode = bone('Neck');
  const headNode = bone('Head');

  const dist = (a, b) => _wPos(a).distanceTo(_wPos(b));
  const restLeg = dist(bone('L_Thigh'), bone('L_Calf')) + dist(bone('L_Calf'), bone('L_Foot'));
  const scaleFactor = scaleOverride ?? (matchLegLength ? 1.04 / restLeg : 1.0);

  model.scale.setScalar(scaleFactor);
  model.updateMatrixWorld(true);

  // Measure pelvis rest position & true shoe-sole floor in scaled bind space
  const restHip = _wPos(hip);
  // Wardrobe already lifts the rig by the sole thickness.
  const floor = 0;

  const pelvis = bindGeneratorSegment(hip);
  const spine = bindGeneratorSegment(spineNode);
  const spine1 = bindGeneratorSegment(spine1Node);
  const spine2 = bindGeneratorSegment(spine2Node);
  const neck = bindGeneratorSegment(neckNode);
  const head = bindGeneratorSegment(headNode);

  const isMaleFrame = character.params.sex === 'male';
  // FemaleCharBaseMesh is sculpted with a ~24 deg high-arch plantarflexed foot;
  // baking that rest arch into footRestFrame dorsiflexes the ankle to a natural
  // flat walking boot when footPitch = 0 while Toe0 stays flush with the floor.
  const restFootPitch = isMaleFrame ? 0 : 0.40;
  const restFootCos = Math.cos(restFootPitch);
  const restFootSin = Math.sin(restFootPitch);

  const legs = rig.limbs.map((limb) => {
    const prefix = limb.side > 0 ? 'L_' : 'R_';
    const joint = (name) => bone(prefix + name);

    const clavNode = joint('Clavicle');
    const upperArmNode = joint('UpperArm');
    const forearmNode = joint('Forearm');
    const handNode = joint('Hand');
    const thighNode = joint('Thigh');
    const calfNode = joint('Calf');
    const footNode = joint('Foot');
    const toeNode = joint('Toe0');

    const clavicle = bindGeneratorSegment(clavNode, upperArmNode);
    const arm = bindGeneratorSegment(upperArmNode, forearmNode);
    const forearm = bindGeneratorSegment(forearmNode, handNode);
    for (const seg of [arm, forearm]) {
      seg.rest.premultiply(new THREE.Quaternion().setFromUnitVectors(seg.direction, DOWN));
    }

    // Where the shoulder sits against the chest, for keeping the upper arm out of the torso.
    const shoulderPosW = _wPos(upperArmNode);
    const chestPosW = _wPos(spine2Node);
    const armModel = makeArmModel({
      shoulderX: Math.abs(shoulderPosW.x - chestPosW.x),
      shoulderZ: shoulderPosW.z - chestPosW.z,
      upperLen: dist(upperArmNode, forearmNode),
    });

    const thighPosW = _wPos(thighNode);
    const calfPosW = _wPos(calfNode);
    const footPosW = _wPos(footNode);
    const toePosW = _wPos(toeNode);

    // Character Generator bones keep world-aligned identity rest axes (+Z is anterior!).
    const thighDir = calfPosW.clone().sub(thighPosW).normalize();
    const thighRestFrame = buildAnatomicalFrame([thighDir.x, thighDir.y, thighDir.z], [0, 0, 1]);

    const calfDir = footPosW.clone().sub(calfPosW).normalize();
    const calfRestFrame = buildAnatomicalFrame([calfDir.x, calfDir.y, calfDir.z], [0, 0, 1]);

    const footFwdLen = Math.hypot(toePosW.x - footPosW.x, toePosW.z - footPosW.z) || 1;
    const footFwdUnit = [(toePosW.x - footPosW.x) / footFwdLen, 0, (toePosW.z - footPosW.z) / footFwdLen];
    const footRestFwd = [footFwdUnit[0] * restFootCos, -restFootSin, footFwdUnit[2] * restFootCos];
    const footRestDown = [-footFwdUnit[0] * restFootSin, -restFootCos, -footFwdUnit[2] * restFootSin];
    const footRestFrame = buildAnatomicalFrame(footRestDown, footRestFwd);
    const toeRestFrame = buildAnatomicalFrame(footFwdUnit, [0, 1, 0]);

    const ballOffset = Math.max(0.10, footFwdLen);
    const rawAnkleHeight = footPosW.y - floor;
    // Account for forefoot lift when dorsiflexing female high-arch rest pose to flat stance
    const leveledAnkleHeight = restFootPitch > 0
      ? Math.max(0.08, rawAnkleHeight * restFootCos - ballOffset * restFootSin)
      : rawAnkleHeight;
    const ankleDrop = Math.max(0.05, Math.min(leveledAnkleHeight, footPosW.y - toePosW.y));

    return {
      limb,
      armModel,
      clavicle,
      arm,
      forearm,
      hand: handNode,
      handRest: handNode.quaternion.clone(),
      // Fingertip is about this far past the wrist; the limited shoulder / elbow poses are kept
      // so the body-clearance pass can swing the arm without redoing the limits.
      handLen: 0.66 * dist(forearmNode, handNode),
      qShLimited: new THREE.Quaternion(),
      qElbowLimited: new THREE.Quaternion(),
      thigh: bindGeneratorSegment(thighNode, calfNode),
      shin: bindGeneratorSegment(calfNode, footNode),
      foot: bindGeneratorSegment(footNode),
      toe: bindGeneratorSegment(toeNode),
      thighRestFrame,
      calfRestFrame,
      footRestFrame,
      toeRestFrame,
      ankleHeight: leveledAnkleHeight,
      ballOffset,
      ankleDrop,
      heelOffset: 0.048,
      upper: dist(thighNode, calfNode),
      lower: dist(calfNode, footNode),
    };
  });

  // Torso slices and thigh capsules the arms must stay out of (see jointLimits.js).
  const bodyVolume = createBodyVolume({
    pelvis: pelvis.node,
    spine: spine.node,
    spine1: spine1.node,
    spine2: spine2.node,
    neck: neck.node,
    thighs: legs.map((entry) => [entry.thigh.node, entry.shin.node]),
    shoulderX: legs[0].armModel.shoulderX,
    hipX: Math.abs(_wPos(bone('L_Thigh')).x - _wPos(hip).x),
    thighLen: legs[0].upper,
  });

  // Preserve exact gaitPhysics hip-socket-to-ankle clearance across all body profiles
  // (human: socketOffsetY = 0, ankleRestY = 0.1218; robot: socketOffsetY = -0.045, ankleRestY = 0.144).
  const restThighY = (_wPos(bone('L_Thigh')).y + _wPos(bone('R_Thigh')).y) * 0.5;
  const avgAnkleHeight = (legs[0].ankleHeight + legs[1].ankleHeight) * 0.5;
  const basePelvisYOffset = (restHip.y - restThighY) + avgAnkleHeight;

  // Keep the bottom profile of each shoe, sampled once in leveled standing space using the
  // shoe's actual Foot/Toe0 skin weights and 6 mm (X, Z) cells so curved heel-strike and
  // toe-spring rims stay sub-millimetre accurate across flat and tiptoe-sculpted bind poses.
  const contact = new THREE.Vector3();
  const shoe = character.garments?.find(m => m.name === 'shoes');
  const sole = new Map();
  if (shoe) {
    const pos = shoe.geometry.attributes.position;
    const si = shoe.geometry.attributes.skinIndex;
    const sw = shoe.geometry.attributes.skinWeight;
    const joints = character.host?.joints;
    const sideInfo = ['L', 'R'].map((s) => {
      const bFoot = BONE[`Bip01_${s}_Foot`], bToe = BONE[`Bip01_${s}_Toe0`];
      const A = joints?.[bFoot] || [s === 'L' ? 0.1 : -0.1, 0.09, -0.06];
      const Tb = joints?.[bToe] || [A[0], 0.015, 0.02];
      const fdx = Tb[0] - A[0], fdz = Tb[2] - A[2], fl = Math.hypot(fdx, fdz) || 1;
      const fwd = [fdx / fl, fdz / fl];
      const hTb = Tb[1] - A[1], vTb = fl;
      const dTh = (hTb * restFootCos + vTb * restFootSin) - hTb;
      const dTv = (-hTb * restFootSin + vTb * restFootCos) - vTb;
      return { bFoot, bToe, A, fwd, dTh, dTv };
    });
    const xs = new Float32Array(pos.count);
    const ys = new Float32Array(pos.count);
    const zs = new Float32Array(pos.count);
    let minY = Infinity;
    for (let i = 0; i < pos.count; ++i) {
      const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
      if (!restFootPitch || !si || !sw) {
        xs[i] = x;
        ys[i] = y;
        zs[i] = z;
      } else {
        const info = x >= 0 ? sideInfo[0] : sideInfo[1];
        let wF = 0, wT = 0;
        for (let k = 0; k < 4; ++k) {
          const b = si.getComponent(i, k), w = sw.getComponent(i, k);
          if (b === info.bFoot) wF += w;
          else if (b === info.bToe) wT += w;
        }
        const wC = Math.max(0, 1 - wF - wT);
        const hB = y - info.A[1];
        const dx = x - info.A[0], dz = z - info.A[2];
        const vB = dx * info.fwd[0] + dz * info.fwd[1];
        const latX = dx - vB * info.fwd[0], latZ = dz - vB * info.fwd[1];
        const hF = hB * restFootCos + vB * restFootSin;
        const vF = -hB * restFootSin + vB * restFootCos;
        const hFlat = wF * hF + (wT + wC) * hB + wT * info.dTh;
        const vFlat = wF * vF + (wT + wC) * vB + wT * info.dTv;
        xs[i] = info.A[0] + latX + vFlat * info.fwd[0];
        ys[i] = info.A[1] + hFlat;
        zs[i] = info.A[2] + latZ + vFlat * info.fwd[1];
      }
      if (ys[i] < minY) minY = ys[i];
    }
    for (let i = 0; i < pos.count; ++i) {
      if (ys[i] > minY + 0.024) continue;
      const bin = `${xs[i] >= 0 ? 1 : -1},${Math.round(xs[i] / 0.006)},${Math.round(zs[i] / 0.006)}`;
      const old = sole.get(bin);
      if (old === undefined || ys[i] < ys[old]) sole.set(bin, i);
    }
  }
  const soleIndices = Array.from(sole.values());

  // Hide fallback procedural meshes on `parent` (preserving any explicitly marked attachments)
  for (const child of parent.children) {
    if (!child.userData?.keepVisible) child.visible = false;
  }
  parent.add(model);

  // Scratch math objects (zero per-frame allocations)
  const parentQuat = new THREE.Quaternion();
  const invParentQuat = new THREE.Quaternion();
  const invParentMat = new THREE.Matrix4();
  const qPelvis = new THREE.Quaternion();
  const qTorso = new THREE.Quaternion();
  const qRelTorso = new THREE.Quaternion();
  const qSpineStep = new THREE.Quaternion();
  const qSpineTarget = new THREE.Quaternion();
  const qNeck = new THREE.Quaternion();
  const qHead = new THREE.Quaternion();
  const qTorsoLimited = new THREE.Quaternion();
  const qNeckRel = new THREE.Quaternion();
  const qHeadRel = new THREE.Quaternion();
  const qShWorld = new THREE.Quaternion();
  const qShRel = new THREE.Quaternion();
  const qElbowRel = new THREE.Quaternion();
  const qShAuthored = new THREE.Quaternion();
  const qClav = new THREE.Quaternion();
  const qDelta = new THREE.Quaternion();
  const qLocal = new THREE.Quaternion();
  const armInTorso = new THREE.Vector3();
  const armPoints = Array.from({ length: 6 }, () => new THREE.Vector3());
  const armShoulder = new THREE.Vector3();
  const qArmSwing = new THREE.Quaternion();
  const vHandDir = new THREE.Vector3();
  const clavicleAxis = new THREE.Vector3();
  const clavicleDirection = new THREE.Vector3();
  const vPelvisFwd = new THREE.Vector3();
  const vHipLocal = new THREE.Vector3();
  const vAnkleLocal = new THREE.Vector3();
  const vFootPosWorld = new THREE.Vector3();

  function orientInParent(segment, change) {
    segment.node.parent.getWorldQuaternion(qLocal).premultiply(invParentQuat).invert();
    segment.node.quaternion.copy(qLocal).multiply(change).multiply(segment.rest);
    segment.node.updateMatrixWorld(true);
  }

  function getDriverQuatInParent(driver, out) {
    return driver.getWorldQuaternion(out).premultiply(invParentQuat);
  }

  function update() {
    parent.updateWorldMatrix(true, true);
    parent.getWorldQuaternion(parentQuat);
    invParentQuat.copy(parentQuat).invert();
    invParentMat.copy(parent.matrixWorld).invert();

    // 1. Place pelvis with anatomical hip-socket & ankle clearance matched to the active gait profile
    const refAnkleY = rig.userData?.refAnkleY ?? 0.1218;
    const refSocketOffsetY = rig.userData?.refSocketOffsetY ?? 0;
    const pelvisYOffset = basePelvisYOffset - refAnkleY + refSocketOffsetY;
    model.position.set(
      rig.hips.position.x - restHip.x,
      rig.hips.position.y + pelvisYOffset - restHip.y,
      rig.hips.position.z - restHip.z,
    );
    model.updateMatrixWorld(true);

    // 2. Pelvis & multi-segment vertebral column (Spine 18% -> Spine1 60% -> Spine2 100%)
    getDriverQuatInParent(rig.hips, qPelvis);
    getDriverQuatInParent(rig.torso, qTorso);
    orientInParent(pelvis, qPelvis);

    qRelTorso.copy(qPelvis).invert().multiply(qTorso);
    if (qRelTorso.w < 0) qRelTorso.set(-qRelTorso.x, -qRelTorso.y, -qRelTorso.z, -qRelTorso.w);
    // Everything hung off the torso (neck, head, arms) is authored against `qTorso`. When the
    // torso itself has to be held inside the spine's range, those parts follow the limited one.
    if (limits) limitSegment(qRelTorso, limits.spine);
    qTorsoLimited.copy(qPelvis).multiply(qRelTorso);

    const spineChain = [spine, spine1, spine2];
    for (let i = 0; i < spineChain.length; i++) {
      qSpineStep.copy(IDENTITY_QUAT).slerp(qRelTorso, SPINE_FRACTIONS[i]);
      qSpineTarget.copy(qPelvis).multiply(qSpineStep);
      orientInParent(spineChain[i], qSpineTarget);
    }

    getDriverQuatInParent(rig.neck, qNeck);
    getDriverQuatInParent(rig.head, qHead);
    if (limits) {
      // Neck against torso, head against neck, each in its own parent's authored frame.
      qNeckRel.copy(qTorso).invert().multiply(qNeck);
      qHeadRel.copy(qNeck).invert().multiply(qHead);
      limitSegment(qNeckRel, limits.neck);
      limitSegment(qHeadRel, limits.head);
      qNeck.copy(qTorsoLimited).multiply(qNeckRel);
      qHead.copy(qNeck).multiply(qHeadRel);
    }
    orientInParent(neck, qNeck);
    orientInParent(head, qHead);

    vPelvisFwd.set(0, 0, 1).applyQuaternion(qPelvis);

    // 3. Limbs: clavicle-coupled arms + anatomical 2-bone IK legs + 3-rocker MTP feet
    for (let idx = 0; idx < legs.length; idx++) {
      const entry = legs[idx];
      const {
        limb, armModel, clavicle, arm, forearm, hand, handRest,
        thigh, shin, foot, toe,
        thighRestFrame, calfRestFrame, footRestFrame, toeRestFrame,
        ankleHeight, ballOffset, ankleDrop, heelOffset, upper, lower,
      } = entry;

      getDriverQuatInParent(limb.shoulder, qShWorld);
      qShAuthored.copy(qShWorld);
      qShRel.copy(qTorso).invert().multiply(qShWorld);
      if (limits) {
        if (qShRel.w < 0) qShRel.set(-qShRel.x, -qShRel.y, -qShRel.z, -qShRel.w);
        limitShoulder(qShRel, limb.side, armModel, limits.shoulder);
        qShWorld.copy(qTorsoLimited).multiply(qShRel);
      }
      if (isMaleFrame) {
        armInTorso.copy(DOWN).applyQuaternion(qShRel);
        const elevation = Math.asin(THREE.MathUtils.clamp(armInTorso.y, -1, 1));
        const bindElevation = Math.asin(arm.direction.y);
        const lift = THREE.MathUtils.clamp(0.38 * (elevation - bindElevation), -0.13, 0.58);
        const reach = THREE.MathUtils.clamp(0.28 * (armInTorso.z - arm.direction.z), -0.22, 0.22);
        clavicleAxis.set(limb.side, 0, 0);
        clavicleDirection.set(limb.side * Math.cos(lift), Math.sin(lift), reach).normalize();
        qClav.setFromUnitVectors(clavicleAxis, clavicleDirection);
      } else {
        if (qShRel.w < 0) qShRel.set(-qShRel.x, -qShRel.y, -qShRel.z, -qShRel.w);
        qClav.copy(IDENTITY_QUAT).slerp(qShRel, 0.22);
      }
      qClav.premultiply(limits ? qTorsoLimited : qTorso);
      orientInParent(clavicle, qClav);
      orientInParent(arm, qShWorld);
      getDriverQuatInParent(limb.elbow, qDelta);
      if (limits) {
        // The forearm is authored against the authored upper arm; hang it off the limited one.
        qElbowRel.copy(qShAuthored).invert().multiply(qDelta);
        limitElbow(qElbowRel, limits.elbow);
        qDelta.copy(qShWorld).multiply(qElbowRel);
        entry.qShLimited.copy(qShWorld);
        entry.qElbowLimited.copy(qElbowRel);
      }
      orientInParent(forearm, qDelta);
      hand.quaternion.copy(handRest);
      hand.rotateX(limits ? limitWrist(limb.wrist.rotation.x, limits.wrist) : limb.wrist.rotation.x);

      thigh.node.getWorldPosition(vHipLocal).applyMatrix4(invParentMat);

      const footPitch = limb.footPitch ?? limb.foot.rotation.x ?? 0;
      const footYaw = limb.footYaw ?? limb.foot.rotation.y ?? 0;
      const fallbackRocker = footPitch > 0 ? 0.145 * Math.sin(footPitch) : 0.048 * Math.sin(-footPitch);
      // During ragdoll collapse (`limb.kneeTarget` set), read foot height directly from the
      // ragdoll's foot position instead of a stale pre-collapse `limb.footLift`.
      const isRagdoll = Boolean(limb.kneeTarget);
      const footLift = (!isRagdoll && limb.footLift !== undefined)
        ? limb.footLift
        : Math.max(0, limb.foot.position.y - 0.144 - fallbackRocker);
      const footSolFree = solveAnatomicalFoot({
        footYaw,
        footPitch,
        footLift,
        ballOffset,
        heelOffset,
        ankleDrop,
      });

      vFootPosWorld.copy(limb.foot.position);
      vAnkleLocal.set(
        vFootPosWorld.x,
        ankleHeight + footLift + footSolFree.ankleRockerRise,
        vFootPosWorld.z,
      );

      const legSol = solveLimitedLeg({
        hipPos: [vHipLocal.x, vHipLocal.y, vHipLocal.z],
        anklePos: [vAnkleLocal.x, vAnkleLocal.y, vAnkleLocal.z],
        upperLen: upper,
        lowerLen: lower,
        footYaw,
        footPitch,
        kneeTurn: limb.kneeTurn ?? 0,
        kneeTarget: limb.kneeTarget?.toArray(),
        pelvisForward: [vPelvisFwd.x, vPelvisFwd.y, vPelvisFwd.z],
        side: limb.side,
      }, { qPelvis, thighRestFrame, limits });

      // The foot may not turn or tilt past what the knee plane and shank allow.
      let footSol = footSolFree;
      if (limits && (Math.abs(legSol.footYaw - footYaw) > 1e-6 || Math.abs(legSol.footPitch - footPitch) > 1e-6)) {
        footSol = solveAnatomicalFoot({
          footYaw: legSol.footYaw,
          footPitch: legSol.footPitch,
          footLift,
          ballOffset,
          heelOffset,
          ankleDrop,
          // The foot-on-shank limit decides the range, not the floor-contact default.
          pitchRange: footLift > 0.03 ? FOOT_PITCH_AIRBORNE : undefined,
        });
      }

      const qThighDelta = computeFrameDeltaQuat(thighRestFrame, legSol.femurFrame);
      qDelta.set(qThighDelta[0], qThighDelta[1], qThighDelta[2], qThighDelta[3]);
      orientInParent(thigh, qDelta);

      const qShinDelta = computeFrameDeltaQuat(calfRestFrame, legSol.tibiaFrame);
      qDelta.set(qShinDelta[0], qShinDelta[1], qShinDelta[2], qShinDelta[3]);
      orientInParent(shin, qDelta);

      const qFootDelta = computeFrameDeltaQuat(footRestFrame, footSol.footFrame);
      qDelta.set(qFootDelta[0], qFootDelta[1], qFootDelta[2], qFootDelta[3]);
      orientInParent(foot, qDelta);

      const qToeDelta = computeFrameDeltaQuat(toeRestFrame, footSol.toeFrame);
      qDelta.set(qToeDelta[0], qToeDelta[1], qToeDelta[2], qToeDelta[3]);
      orientInParent(toe, qDelta);
    }

    // 4. Arms against the body. Every joint is in range by now, but a forearm can still cross
    // the belly or a hand sink into the hip; swing the arm about the shoulder until it is clear.
    if (limits?.body) {
      bodyVolume.refresh(invParentMat, invParentQuat);
      for (const entry of legs) {
        const { arm, forearm, hand, handLen, armModel, limb } = entry;
        arm.node.getWorldPosition(armShoulder).applyMatrix4(invParentMat);
        const [mid, elbow, fore, wrist, palm, tip] = armPoints;
        forearm.node.getWorldPosition(elbow).applyMatrix4(invParentMat);
        hand.getWorldPosition(wrist).applyMatrix4(invParentMat);
        mid.copy(armShoulder).lerp(elbow, 0.5);
        fore.copy(elbow).lerp(wrist, 0.5);
        hand.getWorldQuaternion(qLocal).premultiply(invParentQuat);
        vHandDir.copy(DOWN).applyQuaternion(qLocal);
        palm.copy(wrist).addScaledVector(vHandDir, 0.5 * handLen);
        tip.copy(wrist).addScaledVector(vHandDir, handLen);
        if (swingArmClear(bodyVolume, armShoulder, armPoints, qArmSwing, limits.body) === 0) continue;

        qShWorld.copy(entry.qShLimited).premultiply(qArmSwing);
        qShRel.copy(qTorsoLimited).invert().multiply(qShWorld);
        if (qShRel.w < 0) qShRel.set(-qShRel.x, -qShRel.y, -qShRel.z, -qShRel.w);
        limitShoulder(qShRel, limb.side, armModel, limits.shoulder);
        qShWorld.copy(qTorsoLimited).multiply(qShRel);
        orientInParent(arm, qShWorld);
        qDelta.copy(qShWorld).multiply(entry.qElbowLimited);
        orientInParent(forearm, qDelta);
      }
    }

    // Check contacts in rig space, independent of world position and actor scale.
    // Leave airborne and ragdoll poses alone.
    if (soleIndices.length && legs.some(({limb}) => limb.footLoad > 0 && !limb.kneeTarget && limb.footLift === 0)) {
      let lowest = Infinity;
      for (const index of soleIndices) {
        shoe.getVertexPosition(index, contact).applyMatrix4(shoe.matrixWorld).applyMatrix4(invParentMat);
        lowest = Math.min(lowest, contact.y);
      }
      model.position.y -= THREE.MathUtils.clamp(lowest, -0.05, 0.05);
      model.updateMatrixWorld(true);
    }
  }

  update.character = character;
  update.scaleFactor = scaleFactor;
  update.bodyVolume = bodyVolume;
  // Switch joint limits on, off, or to another table while the actor is live (A/B comparisons).
  update.setJointLimits = (value) => { limits = resolveLimits(value); };
  update.getBone = (fullName) => character.bones[BONE[fullName]];
  rig.userData = rig.userData || {};
  rig.userData.syncAvatar = update;
  rig.userData.character = character;
  rig.userData.getBone = update.getBone;
  return update;
}
