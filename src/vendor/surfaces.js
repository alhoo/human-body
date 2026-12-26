import * as THREE from 'three';

import { skinPixels } from './skinPixels.js';

export function skinRelief(seed, age = 35, size = 512, pixels = skinPixels(seed, age, size)) {
  const map = new THREE.DataTexture(
    pixels,
    size,
    size,
    THREE.RedFormat,
  );
  map.wrapS = map.wrapT = THREE.RepeatWrapping;
  map.generateMipmaps = true;
  map.minFilter = THREE.LinearMipmapLinearFilter;
  map.magFilter = THREE.LinearFilter;
  map.needsUpdate = true;
  return map;
}

export function paintBody(geometry, params, wristIndices, pixels) {
  const { position, normal, skinIndex, skinWeight } = geometry.attributes;
  const count = position.count;
  const posArr = position.array, normArr = normal.array, siArr = skinIndex.array, swArr = skinWeight.array;
  const isWrist = new Uint8Array(256);
  for (let w = 0; w < wristIndices.length; w++) isWrist[wristIndices[w]] = 1;
  const uv = new Float32Array(count * 2),
    tint = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    const i3 = 3 * i, i4 = 4 * i;
    const x = posArr[i3],
      y = posArr[i3 + 1],
      z = posArr[i3 + 2];
    uv[2 * i] = 14 * (x + 0.42 * z);
    uv[2 * i + 1] = 14 * (y - 0.65 * z);
    let hand = 0;
    for (let k = 0; k < 4; k++)
      if (isWrist[siArr[i4 + k]]) hand += swArr[i4 + k];
    // Warm distal skin, soften pigmentation on the palm-facing surface, and add subtle
    // knuckle/dorsal vascular contrast so close-up hands read organically.
    const nx = normArr[i3];
    const sx = Math.sign(x || 1);
    const palm = Math.max(0, -sx * nx) * hand;
    const dorsal = Math.max(0, sx * nx) * hand;
    const knuckle = dorsal * Math.max(0, 1 - Math.abs(Math.sin(z * 115 + y * 24)) * 2.5);
    tint[i3] = 1 + 0.068 * hand + 0.095 * palm - 0.03 * knuckle;
    tint[i3 + 1] = 1 - 0.052 * hand + 0.155 * palm - 0.06 * knuckle;
    tint[i3 + 2] = 1 - 0.032 * hand + 0.135 * palm - 0.055 * knuckle;
  }
  geometry.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  geometry.setAttribute('color', new THREE.BufferAttribute(tint, 3));
  if (pixels === false) return null;
  return skinRelief(params.seed, params.age, 512, pixels);
}

// Monochrome screen print in garment bind coordinates. A black border keeps
// clamped UVs outside the badge empty, including the back of the garment.
export function screenPrint(geometry, item) {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 256;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = 'black';
  ctx.fillRect(0, 0, 512, 256);
  ctx.strokeStyle = ctx.fillStyle = 'white';
  ctx.lineWidth = 9;
  if (item.logo !== 'none') {
    ctx.beginPath();
    if (item.logo === 'orbit') ctx.arc(256, 78, 48, 0, Math.PI * 2);
    else {
      ctx.moveTo(163, 119);
      ctx.lineTo(225, 40);
      ctx.lineTo(289, 119);
      ctx.moveTo(245, 119);
      ctx.lineTo(300, 53);
      ctx.lineTo(351, 119);
    }
    ctx.stroke();
    ctx.fillRect(155, 102, 202, 7);
  }
  ctx.font = '900 62px sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText(item.text.slice(0, 20), 256, item.logo === 'none' ? 150 : 203, 456);
  const p = geometry.attributes.position,
    uv = new Float32Array(p.count * 2);
  const { x, y, width } = item.printArea;
  for (let i = 0; i < p.count; i++) {
    uv[2 * i] = 0.5 + (p.getX(i) - x) / width;
    uv[2 * i + 1] = 0.5 + ((p.getY(i) - y) * 2) / width;
  }
  geometry.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  const map = new THREE.CanvasTexture(canvas);
  map.anisotropy = 4;
  return map;
}
