// Self-contained Three.js playback module for the baked 100fps Volumetric Neo-Hookean
// Soft-Tissue FEM (66,620 tets, 180 Hz) + 12,228-vertex Satin Nightdress Cloth Simulation (300 Hz)
// + Live Deforming Sagittal & Coronal Internal-Anatomy Cutaways (`demo/dance/out/*`).
import * as THREE from 'three';
import { createHuman } from '../src/character.js';
import { FAT, SKIN } from '../src/section.js';
import { createFaceExpression } from '../src/faceExpression.js';
import { sculptRealisticFace } from '../src/faceLook.js';
import { sculptRealisticHands } from '../src/handLook.js';
import { sculptBreastCleft, sculptGlutealCleft } from '../src/shape.js';
import { spin, WHO } from './dance/choreography.js';
import { danceExpressionAt } from './dance/expression.js';
import { dancerHair } from './dance/hair.js';
import { dancerFlesh } from './dance/bend.js';
import { createWhiteBikini } from './dance/bikini.js';

const smooth = (a, b, x) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

function parseBlocks(buffer) {
  const d = new DataView(buffer), t = new TextDecoder(), out = {};
  for (let o = 0; o < buffer.byteLength;) {
    const name = t.decode(new Uint8Array(buffer, o, 24)).replace(/\0.*$/s, '');
    const type = d.getInt32(o + 24, true), n = Number(d.getBigInt64(o + 28, true));
    const at = buffer.slice(o + 36, o + 36 + n * 4);
    out[name] = type ? new Int32Array(at) : new Float32Array(at);
    o += 36 + n * 4;
  }
  return out;
}

const parseBaked = (b) => (b ? { n: new Int32Array(b, 0, 1)[0], x: new Float32Array(b, 4) } : null);

function normals(P, index, N) {
  N.fill(0);
  for (let t = 0; t < index.length; t += 3) {
    const a = index[t] * 3, b = index[t + 1] * 3, d = index[t + 2] * 3;
    const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2];
    const vx = P[d] - P[a], vy = P[d + 1] - P[a + 1], vz = P[d + 2] - P[a + 2];
    const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
    for (const o of [a, b, d]) { N[o] += x; N[o + 1] += y; N[o + 2] += z; }
  }
  for (let i = 0; i < N.length; i += 3) {
    const l = Math.hypot(N[i], N[i + 1], N[i + 2]) || 1;
    N[i] /= l; N[i + 1] /= l; N[i + 2] /= l;
  }
  return N;
}

export async function loadBakedDanceStage(people, parentGroup) {
  const fetchBin = async (name, must = false) => {
    try {
      const r = await fetch(`./dance/out/${name}`, { cache: 'no-store' });
      if (!r.ok) return must ? Promise.reject(new Error(`Missing ${name}`)) : null;
      return r.arrayBuffer();
    } catch {
      return null;
    }
  };

  const sceneBuf = await fetchBin('scene.bin', false);
  const tissuesBuf = await fetchBin('tissues.json', false);
  if (!sceneBuf || !tissuesBuf) return null;

  const [tissueBuf, clothBuf] = await Promise.all([
    fetchBin('tissue.bin', false),
    fetchBin('cloth.bin', false),
  ]);

  const B = parseBlocks(sceneBuf);
  const rawTissue = parseBaked(tissueBuf);
  const rawCloth = parseBaked(clothBuf);
  const tissue = rawTissue && rawTissue.n === B.nodeRest.length / 3 ? rawTissue : null;
  const cloth = rawCloth && rawCloth.n === B.clothRest.length / 3 ? rawCloth : null;
  const tissues = JSON.parse(new TextDecoder().decode(tissuesBuf));

  const LOOK = {
    ...WHO,
    params: {
      skin: '#c88f68',
      face: { petiteChin: true },
      hair: {
        style: 'long',
        color: '#5a3b26',
        rootColor: '#3a2417',
        highlights: '#8c6648',
        browColor: '#432f22',
        earTuck: 'left',
      },
      lipTint: '#a14b48',
      eyes: '#442817',
    },
  };
  const none = { type: 'none' };
  const actor = createHuman(people, { ...LOOK, outfit: { top: none, bottom: none, shoes: none } });
  const c = actor.character, { rig } = people;
  const nb = B.bones[0], first = nb - rig.names.length, start = B.start[0], fps = B.fps[0];

  sculptGlutealCleft(B.skinRest);
  sculptBreastCleft(B.skinRest, c.person);
  sculptRealisticFace(B.skinRest, rig, c.rest.joints, people.paint, c.params);
  sculptRealisticHands(B.skinRest, people.faces, rig, c.rest.joints, c.params);

  const M = new Float32Array(nb * 12);
  const cubic = (u) => [-0.5 * u + u * u - 0.5 * u ** 3, 1 - 2.5 * u * u + 1.5 * u ** 3, 0.5 * u + 2 * u * u - 1.5 * u ** 3, -0.5 * u * u + 0.5 * u ** 3];
  function blend(x, n, rate, t, out) {
    const count = Math.floor(x.length / n), v = Math.max(0, (t - start) * rate);
    const k = Math.min(count - 1, Math.floor(v)), w = cubic(v - k);
    out.fill(0);
    for (let j = 0; j < 4; j++) {
      const o = Math.min(count - 1, Math.max(0, k - 1 + j)) * n;
      if (w[j]) for (let i = 0; i < n; i++) out[i] += w[j] * x[o + i];
    }
    return out;
  }
  function carry(P, bone, weight, per, shift, out) {
    for (let v = 0; v < P.length / 3; v++) {
      const x = P[v * 3], y = P[v * 3 + 1], z = P[v * 3 + 2];
      let a = 0, b = 0, d = 0;
      for (let k = v * per; k < v * per + per; k++) {
        const w = weight[k];
        if (!w) continue;
        const m = (bone[k] + shift) * 12;
        a += w * (M[m] * x + M[m + 1] * y + M[m + 2] * z + M[m + 3]);
        b += w * (M[m + 4] * x + M[m + 5] * y + M[m + 6] * z + M[m + 7]);
        d += w * (M[m + 8] * x + M[m + 9] * y + M[m + 10] * z + M[m + 11]);
      }
      out[v * 3] = a; out[v * 3 + 1] = b; out[v * 3 + 2] = d;
    }
    return out;
  }
  function spread(cell, share, x, out, add) {
    for (let v = 0; v < cell.length / 8; v++) {
      let a = 0, b = 0, d = 0;
      for (let k = v * 8; k < v * 8 + 8; k++) {
        const o = cell[k] * 3, w = share[k];
        a += w * x[o]; b += w * x[o + 1]; d += w * x[o + 2];
      }
      if (add) { out[v * 3] += a; out[v * 3 + 1] += b; out[v * 3 + 2] += d; }
      else { out[v * 3] = a; out[v * 3 + 1] = b; out[v * 3 + 2] = d; }
    }
    return out;
  }

  const nodes = B.nodeRest.length / 3, off = new Float32Array(nodes * 3), nodeAt = new Float32Array(nodes * 3);
  const skinAt = new Float32Array(B.skinRest.length), skinN = new Float32Array(skinAt.length);
  const clothN = B.clothRest.length / 3, clothAt = new Float32Array(clothN * 3);

  const left = new THREE.Group(), right = new THREE.Group();
  parentGroup.add(left, right);
  left.add(actor.root);
  actor.root.scale.setScalar(1 / actor.scaleFactor);

  const bones = c.human.skeleton.bones;
  const bind = c.human.skeleton.boneInverses.map((m) => m.clone().invert());
  for (const b of bones) b.matrixAutoUpdate = b.matrixWorldAutoUpdate = false;
  c.group.position.set(0, 0, 0);
  c.group.quaternion.identity();
  c.human.root.matrixWorldAutoUpdate = false;

  function taken(mesh, fill, material = mesh.material, index = mesh.geometry.index) {
    mesh.visible = false;
    const g = new THREE.BufferGeometry();
    const P = new Float32Array(mesh.geometry.getAttribute('position').count * 3);
    const N = new Float32Array(P.length);
    g.setIndex(index);
    g.setAttribute('position', new THREE.BufferAttribute(P, 3));
    g.setAttribute('normal', new THREE.BufferAttribute(N, 3));
    for (const k of ['color', 'uv', 'tangent', 'restPos', 'restNorm', 'skinParam', 'skinAnat', 'creaseCoord', 'lipCoord', 'handCoord', 'fingerCoord', 'navelCoord', 'navelMorph']) {
      if (mesh.geometry.getAttribute(k)) g.setAttribute(k, mesh.geometry.getAttribute(k));
    }
    const m = new THREE.Mesh(g, material);
    m.castShadow = m.receiveShadow = true;
    m.frustumCulled = false;
    left.add(m);
    return {
      mesh: m,
      update() {
        fill(P, N, g.index.array);
        g.attributes.position.needsUpdate = g.attributes.normal.needsUpdate = true;
      },
    };
  }

  const { faces } = people;
  const P0 = B.skinRest, R0 = c.rest.positions, same = new Map();
  for (let v = 0; v < R0.length / 3; v++) {
    same.set(`${Math.fround(R0[v * 3])},${Math.fround(R0[v * 3 + 1])},${Math.fround(R0[v * 3 + 2])}`, v);
  }
  const bodyFromMap = {};
  for (const name of ['body', 'head']) {
    const p = c.meshes[name].geometry.getAttribute('position').array;
    bodyFromMap[name] = Int32Array.from({ length: p.length / 3 }, (_, v) => same.get(`${p[v * 3]},${p[v * 3 + 1]},${p[v * 3 + 2]}`) ?? 0);
  }

  // Strap indentation groove
  const strapColumns = B.held.findIndex((v, i) => v !== i);
  const strapStart = B.held[strapColumns];
  const strapCount = clothN - strapStart;
  const strapSkinNearest = new Int32Array(strapCount);
  {
    const spinePts = [];
    for (let v = strapStart; v < clothN; v++) {
      if ((v - strapStart) % 3 === 1) spinePts.push([B.clothRest[v * 3], B.clothRest[v * 3 + 1], B.clothRest[v * 3 + 2]]);
    }
    const restN = normals(P0, faces, new Float32Array(P0.length));
    const shoulderY = c.rest.joints[rig.joints.indexOf('left_arm')][1];
    for (let v = 0; v < P0.length / 3; v++) {
      if (people.paint[v * 3 + 2] > 0) continue;
      const x = P0[v * 3], y = P0[v * 3 + 1], z = P0[v * 3 + 2];
      if (y < shoulderY - 0.15 || y > shoulderY + 0.11 || Math.abs(x) < 0.045 || Math.abs(x) > 0.135) continue;
      let best = 9;
      for (const q of spinePts) {
        if (Math.sign(q[0]) !== Math.sign(x)) continue;
        const d = Math.hypot(x - q[0], y - q[1], z - q[2]);
        if (d < best) best = d;
      }
      if (best < 0.020) {
        const groove = -0.0022 * Math.exp(-0.5 * (best / 0.006) ** 2) + 0.0005 * Math.exp(-0.5 * ((best - 0.009) / 0.0032) ** 2);
        P0[v * 3] += restN[v * 3] * groove;
        P0[v * 3 + 1] += restN[v * 3 + 1] * groove;
        P0[v * 3 + 2] += restN[v * 3 + 2] * groove;
      }
    }
    for (let sIdx = 0; sIdx < strapCount; sIdx++) {
      const v = strapStart + sIdx;
      const sx = B.clothRest[v * 3], sy = B.clothRest[v * 3 + 1], sz = B.clothRest[v * 3 + 2];
      let bestV = 0, bestD = Infinity;
      for (let sv = 0; sv < P0.length / 3; sv++) {
        if (Math.abs(P0[sv * 3 + 1] - sy) > 0.035 || Math.abs(P0[sv * 3] - sx) > 0.035) continue;
        const d = (P0[sv * 3] - sx) ** 2 + (P0[sv * 3 + 1] - sy) ** 2 + (P0[sv * 3 + 2] - sz) ** 2;
        if (d < bestD) { bestD = d; bestV = sv; }
      }
      strapSkinNearest[sIdx] = bestV;
    }
  }

  const face = createFaceExpression(people, c, P0, { headMesh: c.meshes.head, headFrom: bodyFromMap.head });
  const skinExpr = new Float32Array(P0);

  const parts = [];
  for (const name of ['body', 'head']) {
    const from = bodyFromMap[name];
    const own = new Map([...from].map((v, i) => [v, i])), whole = [];
    if (name === 'body') {
      for (let t = 0; t < faces.length; t += 3) {
        const q = [0, 1, 2].map((k) => own.get(faces[t + k]));
        if (!q.includes(undefined)) whole.push(...q);
      }
    }
    parts.push(taken(
      c.meshes[name],
      (P, N) => from.forEach((v, i) => {
        for (let k = 0; k < 3; k++) { P[i * 3 + k] = skinAt[v * 3 + k]; N[i * 3 + k] = skinN[v * 3 + k]; }
      }),
      undefined,
      whole.length ? new THREE.BufferAttribute(Uint32Array.from(whole), 1) : undefined,
    ));
  }

  const garmentEntries = [];
  c.garments.forEach((g, i) => {
    if (!B[`g${i}Cell`]) return;
    if (/undershirt/.test(g.name)) { g.visible = false; return; }
    const p = g.geometry.getAttribute('position').array;
    const si = g.geometry.getAttribute('skinIndex').array;
    const sw = g.geometry.getAttribute('skinWeight').array;
    const mat = new THREE.MeshPhysicalMaterial({ color: 0xf1efec, roughness: 0.8, side: THREE.DoubleSide });
    const entry = taken(g, (P, N, index) => {
      carry(p, si, sw, 4, first, P);
      if (tissue) spread(B[`g${i}Cell`], B[`g${i}Share`], off, P, true);
      normals(P, index, N);
    }, mat);
    parts.push(entry);
    garmentEntries.push({ isTop: false, mesh: entry.mesh, mat });
  });

  // Sculpted second-skin top for sheer/fitted soft-tissue showcase beats
  {
    const bodyMesh = c.meshes.body, from = bodyFromMap.body;
    const own = new Map([...from].map((v, i) => [v, i])), braIdx = [];
    for (let t = 0; t < faces.length; t += 3) {
      const a0 = faces[t], b0 = faces[t + 1], c0 = faces[t + 2];
      if (P0[a0 * 3 + 1] < 1.13 && P0[b0 * 3 + 1] < 1.13 && P0[c0 * 3 + 1] < 1.13) continue;
      if (P0[a0 * 3 + 1] > 1.45 && P0[b0 * 3 + 1] > 1.45 && P0[c0 * 3 + 1] > 1.45) continue;
      if (Math.abs(P0[a0 * 3]) > 0.20 && Math.abs(P0[b0 * 3]) > 0.20 && Math.abs(P0[c0 * 3]) > 0.20) continue;
      const q = [own.get(a0), own.get(b0), own.get(c0)];
      if (!q.includes(undefined)) braIdx.push(...q);
    }
    const braMat = new THREE.MeshPhysicalMaterial({ color: 0x3a2624, roughness: 0.34, metalness: 0.14, clearcoat: 0.26, side: THREE.DoubleSide });
    braMat.onBeforeCompile = (shader) => {
      shader.vertexShader = shader.vertexShader
        .replace('#include <common>', '#include <common>\nattribute vec3 restPos;\nvarying vec3 vBraRest;')
        .replace('#include <begin_vertex>', '#include <begin_vertex>\nvBraRest = restPos;');
      shader.fragmentShader = shader.fragmentShader
        .replace('#include <common>', `#include <common>
          varying vec3 vBraRest;
          float braMaskAt( vec3 p ) {
            float ax = abs( p.x );
            if ( ax > 0.162 ) return 0.0;
            float front = smoothstep( -0.025, 0.035, p.z );
            float yBot = mix( 1.176, 1.162, front ) + 0.006 * smoothstep( 0.04, 0.13, ax );
            if ( p.y < yBot ) return 0.0;
            float cupArch = 0.022 * exp( -pow( ( ax - 0.076 ) / 0.046, 2.0 ) );
            float vDip = 0.056 * exp( -pow( ax / 0.030, 2.0 ) );
            float sideTaper = 0.024 * smoothstep( 0.105, 0.155, ax );
            float yFront = 1.284 + cupArch - vDip - sideTaper;
            float yBack = 1.250 - 0.012 * smoothstep( 0.06, 0.15, ax );
            if ( p.y > mix( yBack, yFront, front ) ) return 0.0;
            return 1.0;
          }`)
        .replace('#include <clipping_planes_fragment>', '#include <clipping_planes_fragment>\nif ( braMaskAt( vBraRest ) < 0.5 ) discard;');
    };
    braMat.customProgramCacheKey = () => 'showcase-second-skin-bra';
    const braEntry = taken(
      bodyMesh,
      (P, N) => from.forEach((v, i) => {
        for (let k = 0; k < 3; k++) {
          const nrm = skinN[v * 3 + k];
          P[i * 3 + k] = skinAt[v * 3 + k] + nrm * 0.00065;
          N[i * 3 + k] = nrm;
        }
      }),
      braMat,
      new THREE.BufferAttribute(Uint32Array.from(braIdx), 1),
    );
    braEntry.mesh.visible = false;
    braEntry.mesh.castShadow = false;
    parts.push(braEntry);
    garmentEntries.push({ isTop: true, mesh: braEntry.mesh, mat: braMat });
  }

  // Tailored white string-tie bikini (halter triangle top with 3D back bow + high-cut cheeky V-back bottom)
  const bikini = createWhiteBikini({ P0, faces, parent: left });

  // Loop-subdivided 4x anisotropic satin nightdress
  const clothSeated = new Float32Array(clothN * 3);
  const satin = (() => {
    const F = B.clothFaces, n = clothN, mid = new Map(), pairs = [], opposite = [];
    const key = (a, b) => (a < b ? a * n + b : b * n + a);
    for (let t = 0; t < F.length; t += 3) {
      for (let k = 0; k < 3; k++) {
        const a = F[t + k], b = F[t + ((k + 1) % 3)], o = F[t + ((k + 2) % 3)], q = key(a, b);
        if (!mid.has(q)) { mid.set(q, pairs.length); pairs.push([a, b]); opposite.push([]); }
        opposite[mid.get(q)].push(o);
      }
    }
    const ring = Array.from({ length: n }, () => []), rim = Array.from({ length: n }, () => []);
    pairs.forEach(([a, b], e) => {
      ring[a].push(b); ring[b].push(a);
      if (opposite[e].length < 2) { rim[a].push(b); rim[b].push(a); }
    });
    const index = new Uint32Array(F.length * 4);
    for (let t = 0, o = 0; t < F.length; t += 3) {
      const [a, b, d] = [F[t], F[t + 1], F[t + 2]];
      const x = n + mid.get(key(a, b)), y = n + mid.get(key(b, d)), z = n + mid.get(key(d, a));
      for (const i of [a, x, z, x, b, y, z, y, d, x, y, z]) index[o++] = i;
    }
    const total = n + pairs.length;
    const refine = (X, out) => {
      for (let v = 0; v < n; v++) {
        for (let k = 0; k < 3; k++) {
          const r = rim[v];
          if (r.length) {
            out[v * 3 + k] = r.length === 2 ? 0.75 * X[v * 3 + k] + 0.125 * (X[r[0] * 3 + k] + X[r[1] * 3 + k]) : X[v * 3 + k];
            continue;
          }
          const q = ring[v], m = q.length, beta = m === 3 ? 3 / 16 : 3 / (8 * m);
          let s = 0;
          for (const u of q) s += X[u * 3 + k];
          out[v * 3 + k] = (1 - m * beta) * X[v * 3 + k] + beta * s;
        }
      }
      pairs.forEach(([a, b], e) => {
        const o = opposite[e];
        for (let k = 0; k < 3; k++) {
          out[(n + e) * 3 + k] = o.length === 2
            ? 0.375 * (X[a * 3 + k] + X[b * 3 + k]) + 0.125 * (X[o[0] * 3 + k] + X[o[1] * 3 + k])
            : 0.5 * (X[a * 3 + k] + X[b * 3 + k]);
        }
      });
      return out;
    };

    const rest = refine(B.clothRest, new Float32Array(total * 3));
    const columns = strapColumns, body = strapStart;
    const thread = Array.from({ length: n }, (_, v) => (v < body
      ? [Math.max(v % columns, v - columns), v + columns < body ? v + columns : v]
      : [v - 3 >= body ? v - 3 : v, v + 3 < n ? v + 3 : v]));
    const warp = new Float32Array(n * 3), smoothN = new Float32Array(total * 3);
    const next = Array.from({ length: total }, () => new Set());
    for (let t = 0; t < index.length; t += 3) {
      for (let k = 0; k < 3; k++) next[index[t + k]].add(index[t + ((k + 1) % 3)]).add(index[t + ((k + 2) % 3)]);
    }
    const near = next.map((q) => [...q]);

    const g = new THREE.BufferGeometry();
    const P = new Float32Array(total * 3), N = new Float32Array(total * 3), T = new Float32Array(total * 4), uv = new Float32Array(total * 2);
    for (let v = 0; v < total; v++) {
      uv[v * 2] = Math.atan2(rest[v * 3], rest[v * 3 + 2]);
      uv[v * 2 + 1] = rest[v * 3 + 1];
    }
    g.setIndex(new THREE.BufferAttribute(index, 1));
    g.setAttribute('position', new THREE.BufferAttribute(P, 3));
    g.setAttribute('normal', new THREE.BufferAttribute(N, 3));
    g.setAttribute('tangent', new THREE.BufferAttribute(T, 4));
    g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));

    const m = new THREE.Mesh(g, new THREE.MeshPhysicalMaterial({
      color: 0xf2eeea,
      roughness: 0.32,
      metalness: 0.34,
      anisotropy: 0.58,
      envMapIntensity: 1.45,
      side: THREE.DoubleSide,
    }));
    m.castShadow = m.receiveShadow = true;
    m.frustumCulled = false;
    left.add(m);

    return {
      mesh: m,
      update() {
        clothSeated.set(clothAt);
        for (let sIdx = 0; sIdx < strapCount; sIdx++) {
          const v = body + sIdx, sv = strapSkinNearest[sIdx];
          const nx = skinN[sv * 3], ny = skinN[sv * 3 + 1], nz = skinN[sv * 3 + 2];
          const gap = (clothSeated[v * 3] - skinAt[sv * 3]) * nx + (clothSeated[v * 3 + 1] - skinAt[sv * 3 + 1]) * ny + (clothSeated[v * 3 + 2] - skinAt[sv * 3 + 2]) * nz;
          const want = (sIdx % 3) === 1 ? 0.00195 : 0.00030;
          const seatW = smooth(1.185, 1.235, B.clothRest[v * 3 + 1]);
          const shift = Math.max(want, gap - (gap - want) * 0.92 * seatW) - gap;
          clothSeated[v * 3] += nx * shift; clothSeated[v * 3 + 1] += ny * shift; clothSeated[v * 3 + 2] += nz * shift;
        }
        refine(clothSeated, P);
        normals(P, index, N);
        for (let round = 0; round < 2; round++) {
          for (let v = 0; v < total; v++) {
            for (let k = 0; k < 3; k++) {
              let q = 0;
              for (const u of near[v]) q += N[u * 3 + k];
              smoothN[v * 3 + k] = N[v * 3 + k] + q / near[v].length;
            }
          }
          for (let v = 0; v < total; v++) {
            const l = Math.hypot(smoothN[v * 3], smoothN[v * 3 + 1], smoothN[v * 3 + 2]) || 1;
            for (let k = 0; k < 3; k++) N[v * 3 + k] = smoothN[v * 3 + k] / l;
          }
        }
        for (let v = 0; v < n; v++) {
          for (let k = 0; k < 3; k++) warp[v * 3 + k] = clothSeated[thread[v][0] * 3 + k] - clothSeated[thread[v][1] * 3 + k];
        }
        for (let v = 0; v < total; v++) {
          const [i, j] = v < n ? [v, v] : pairs[v - n];
          const q = [0, 1, 2].map((k) => warp[i * 3 + k] + warp[j * 3 + k]);
          const d = q[0] * N[v * 3] + q[1] * N[v * 3 + 1] + q[2] * N[v * 3 + 2];
          for (let k = 0; k < 3; k++) q[k] -= d * N[v * 3 + k];
          const l = Math.hypot(...q) || 1;
          T[v * 4] = q[0] / l; T[v * 4 + 1] = q[1] / l; T[v * 4 + 2] = q[2] / l; T[v * 4 + 3] = 1;
        }
        for (const k of ['position', 'normal', 'tangent']) g.attributes[k].needsUpdate = true;
      },
    };
  })();

  // Coronal & Parasagittal Deforming Volumetric Tissue Slices (zero violet: vessel uses deep crimson-slate #6b525a)
  const COLOURS = {
    bone: '#e9dfc6', cartilage: '#bcd3dc', muscle: '#a8453a', organ: '#8a4a58', vessel: '#72464f',
    brain: '#c9a3a6', lung: '#d79a94', 'brain fluid': '#9db8c8', 'belly fat': '#e2b04a',
    'loose tissue': '#d9b98c', fat: '#efcb6b', skin: '#d8a588',
  };
  const cut = (() => {
    const colour = new Map();
    const of = (l) => {
      if (!colour.has(l)) {
        const [name, layer] = l === FAT ? ['fat', 'fat'] : l === SKIN ? ['skin', 'skin'] : tissues[l];
        const q = new THREE.Color(COLOURS[name] ?? COLOURS[layer] ?? '#c98f7a'), hsl = q.getHSL({});
        if (l < SKIN && layer !== 'bone') q.setHSL(hsl.h, hsl.s, hsl.l * (0.93 + 0.14 * ((l * 0.618) % 1)));
        colour.set(l, q.convertLinearToSRGB().toArray().map((x) => Math.round(x * 255)));
      }
      return colour.get(l);
    };
    const buildSlice = (sizeArr, labelsArr, atVal, cellArr, shareArr, axisCoord) => {
      const [width, rows, step, w, h] = sizeArr;
      const data = new Uint8Array(width * rows * 4);
      for (let i = 0; i < width * rows; i++) {
        const l = labelsArr[i];
        if (l) { data.set(of(l), i * 4); data[i * 4 + 3] = 255; }
      }
      for (let round = 0; round < 3; round++) {
        const old = data.slice();
        for (let y = 1; y < rows - 1; y++) {
          for (let x = 1; x < width - 1; x++) {
            const i = (y * width + x) * 4;
            if (old[i] || old[i + 1]) continue;
            for (const j of [i - 4, i + 4, i - width * 4, i + width * 4]) {
              if (old[j] || old[j + 1]) { data[i] = old[j]; data[i + 1] = old[j + 1]; data[i + 2] = old[j + 2]; break; }
            }
          }
        }
      }
      const map = new THREE.DataTexture(data, width, rows);
      map.colorSpace = THREE.SRGBColorSpace;
      map.magFilter = THREE.LinearFilter;
      map.minFilter = THREE.LinearMipmapLinearFilter;
      map.generateMipmaps = true;
      map.anisotropy = 8;
      map.needsUpdate = true;

      const n = (w + 1) * (h + 1), P = new Float32Array(n * 3), N = new Float32Array(n * 3), uv = new Float32Array(n * 2), index = [];
      for (let j = 0; j <= h; j++) for (let i = 0; i <= w; i++) { uv[(j * (w + 1) + i) * 2] = (i * step) / width; uv[(j * (w + 1) + i) * 2 + 1] = (j * step) / rows; }
      for (let j = 0; j < h; j++) {
        for (let i = 0; i < w; i++) {
          let any = false;
          for (let y = Math.max(0, j * step - 1); y <= Math.min(rows - 1, (j + 1) * step) && !any; y++) {
            for (let x = Math.max(0, i * step - 1); x <= Math.min(width - 1, (i + 1) * step); x++) {
              if (labelsArr[y * width + x]) { any = true; break; }
            }
          }
          if (!any) continue;
          const a = j * (w + 1) + i;
          index.push(a, a + 1, a + w + 2, a, a + w + 2, a + w + 1);
        }
      }
      const g = new THREE.BufferGeometry();
      g.setIndex(index);
      g.setAttribute('position', new THREE.BufferAttribute(P, 3));
      g.setAttribute('normal', new THREE.BufferAttribute(N, 3));
      g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
      const ix = Uint32Array.from(index);
      const m = new THREE.Mesh(g, new THREE.MeshPhysicalMaterial({ map, alphaTest: 0.5, roughness: 0.42, clearcoat: 0.35, clearcoatRoughness: 0.25, side: THREE.DoubleSide }));
      m.receiveShadow = true; m.frustumCulled = false; right.add(m);

      const keep = [];
      for (let t = 0; t < faces.length; t += 3) if ([0, 1, 2].every((k) => P0[faces[t + k] * 3 + axisCoord] <= atVal + 0.0015)) keep.push(faces[t], faces[t + 1], faces[t + 2]);
      const sg = new THREE.BufferGeometry();
      sg.setIndex(keep);
      sg.setAttribute('position', new THREE.BufferAttribute(skinAt, 3));
      sg.setAttribute('normal', new THREE.BufferAttribute(skinN, 3));
      const sm = new THREE.Mesh(sg, new THREE.MeshStandardMaterial({ color: 0x798490, roughness: 0.82, side: THREE.DoubleSide }));
      sm.castShadow = sm.receiveShadow = true; sm.frustumCulled = false; right.add(sm);
      return {
        setVisible(vis) { m.visible = sm.visible = vis; },
        update() {
          if (!m.visible) return;
          spread(cellArr, shareArr, nodeAt, P, false);
          normals(P, ix, N);
          g.attributes.position.needsUpdate = g.attributes.normal.needsUpdate = sg.attributes.position.needsUpdate = sg.attributes.normal.needsUpdate = true;
        },
      };
    };

    const cor = buildSlice(B.cutSize, B.cutLabels, B.cutAt[0], B.cutCell, B.cutShare, 2);
    const sag = B.sagSize ? buildSlice(B.sagSize, B.sagLabels, B.sagAt[0], B.sagCell, B.sagShare, 0) : null;
    let mode = 'sag';
    const syncMode = () => { cor.setVisible(mode !== 'sag' || !sag); sag?.setVisible(mode === 'sag'); };
    syncMode();
    return {
      setMode(next) { mode = next === 'sag' && sag ? 'sag' : 'cor'; syncMode(); },
      update() { cor.update(); sag?.update(); },
    };
  })();

  const END = B.end[0];
  const lift = (() => {
    const soles = [];
    for (let v = 0; v < P0.length / 3; v++) if (P0[v * 3 + 1] < 0.09) soles.push(v);
    const sink = [], R = 30, n = Math.ceil(END * R) + 1;
    for (let f = 0; f < n; f++) {
      blend(B.keys, nb * 12, B.keyRate[0], f / R, M);
      let y = 0;
      for (const v of soles) {
        let h = 0;
        for (let q = v * 4; q < v * 4 + 4; q++) {
          const w = B.skinWeight[q], m = B.skinBone[q] * 12 + 4;
          if (w) h += w * (M[m] * P0[v * 3] + M[m + 1] * P0[v * 3 + 1] + M[m + 2] * P0[v * 3 + 2] + M[m + 3]);
        }
        y = Math.max(y, -h);
      }
      sink.push(y);
    }
    const near = (a, f, w, go) => {
      const out = [];
      for (let k = -w; k <= w; k++) out.push(a[Math.min(n - 1, Math.max(0, f + k))]);
      return go(out);
    };
    const most = sink.map((_, f) => near(sink, f, 3, (x) => Math.max(...x)));
    const even = most.map((_, f) => near(most, f, 3, (x) => x.reduce((a, b) => a + b) / x.length));
    return (t) => {
      const x = Math.min(n - 1.001, Math.max(0, t * R)), f = Math.floor(x);
      return even[f] + (even[f + 1] - even[f]) * (x - f);
    };
  })();

  const headBoneIdx = rig.names.indexOf('Bip01_Head');
  const neckBoneIdx = rig.names.indexOf('Bip01_Neck');
  const leftEyeBoneIdx = rig.names.indexOf('left_eye');
  const rightEyeBoneIdx = rig.names.indexOf('right_eye');
  const pelvisBoneIdx = rig.names.indexOf('Bip01_Pelvis');
  const headRestPivot = new THREE.Vector3(...c.rest.joints[rig.joints.indexOf('head')]);
  const neckRestPivot = new THREE.Vector3(...c.rest.joints[rig.joints.indexOf('neck')]);
  const eyeRestL = new THREE.Vector3(...c.rest.joints[rig.joints.indexOf('left_eye')]);
  const eyeRestR = new THREE.Vector3(...c.rest.joints[rig.joints.indexOf('right_eye')]);

  const _mBone = new THREE.Matrix4(), _mTilt = new THREE.Matrix4(), _mT1 = new THREE.Matrix4(), _mT2 = new THREE.Matrix4();
  const _mHead = new THREE.Matrix4(), _mHeadInv = new THREE.Matrix4(), _mLeftInv = new THREE.Matrix4(), W = new THREE.Matrix4();
  const _qTiltFull = new THREE.Quaternion(), _qTiltNeck = new THREE.Quaternion(), _qGaze = new THREE.Quaternion();
  const _eTilt = new THREE.Euler(), _eGaze = new THREE.Euler();
  const _vTarget = new THREE.Vector3(), _vDir = new THREE.Vector3();

  function readM(slot, mat) {
    const m = slot * 12;
    return mat.set(M[m], M[m + 1], M[m + 2], M[m + 3], M[m + 4], M[m + 5], M[m + 6], M[m + 7], M[m + 8], M[m + 9], M[m + 10], M[m + 11], 0, 0, 0, 1);
  }
  function writeM(slot, mat) {
    const m = slot * 12, e = mat.elements;
    M[m] = e[0]; M[m + 1] = e[4]; M[m + 2] = e[8]; M[m + 3] = e[12];
    M[m + 4] = e[1]; M[m + 5] = e[5]; M[m + 6] = e[9]; M[m + 7] = e[13];
    M[m + 8] = e[2]; M[m + 9] = e[6]; M[m + 10] = e[10]; M[m + 11] = e[14];
  }

  const flesh = await dancerFlesh(people, c, B.clothRest);

  function pose(t, camera, expressive = true) {
    left.position.y = right.position.y = lift(t);
    blend(B.keys, nb * 12, B.keyRate[0], t, M);
    const expr = danceExpressionAt(t);

    _qTiltFull.setFromEuler(_eTilt.set(expr.headPitch, expr.headYaw, expr.headRoll, 'YXZ'));
    _qTiltNeck.slerpQuaternions(_qGaze.identity(), _qTiltFull, 0.38);

    if (neckBoneIdx >= 0) {
      const slot = first + neckBoneIdx;
      readM(slot, _mBone);
      _mTilt.compose(neckRestPivot, _qTiltNeck, _vDir.set(1, 1, 1)).multiply(_mT1.makeTranslation(-neckRestPivot.x, -neckRestPivot.y, -neckRestPivot.z));
      _mBone.multiply(_mTilt);
      writeM(slot, _mBone);
    }
    for (const idx of [headBoneIdx, leftEyeBoneIdx, rightEyeBoneIdx]) {
      if (idx < 0) continue;
      const slot = first + idx;
      readM(slot, _mBone);
      _mTilt.compose(headRestPivot, _qTiltFull, _vDir.set(1, 1, 1)).multiply(_mT1.makeTranslation(-headRestPivot.x, -headRestPivot.y, -headRestPivot.z));
      _mBone.multiply(_mTilt);
      writeM(slot, _mBone);
    }

    parentGroup.updateMatrixWorld(true);
    readM(first + headBoneIdx, _mHead);
    _mHeadInv.copy(_mHead).invert();
    _mLeftInv.copy(left.matrixWorld).invert();
    _vTarget.copy(camera.position).add(_vDir.set(0.02, 0.02, 0)).applyMatrix4(_mLeftInv).applyMatrix4(_mHeadInv);
    const frontCos = _vTarget.z / Math.max(0.25, _vTarget.length());
    const contactWeight = smooth(0.08, 0.52, frontCos) * expr.eyeContact;
    const midDirX = _vTarget.x * 0.78;
    const targetDepth = Math.max(0.42, _vTarget.z);
    const shyDist = 1.45;
    const shyTx = shyDist * Math.sin(expr.shyYaw), shyTyOff = shyDist * Math.sin(expr.shyPitch);
    const shyTz = Math.max(0.55, shyDist * Math.cos(expr.shyYaw) * Math.cos(expr.shyPitch));

    const solveEye = (eyeC) => {
      const dxCam = midDirX - eyeC.x, dyCam = (_vTarget.y - eyeC.y) * 0.82;
      const camYaw = Math.atan2(dxCam, targetDepth) + expr.saccadeYaw;
      const camPitch = Math.atan2(dyCam, Math.hypot(dxCam, targetDepth)) + expr.saccadePitch;
      const avertedYaw = Math.atan2(shyTx - eyeC.x, shyTz);
      const avertedPitch = Math.atan2(shyTyOff, Math.hypot(shyTx - eyeC.x, shyTz));
      return {
        yaw: THREE.MathUtils.clamp(avertedYaw + (camYaw - avertedYaw) * contactWeight, -0.30, 0.30),
        pitch: THREE.MathUtils.clamp(avertedPitch + (camPitch - avertedPitch) * contactWeight, -0.24, 0.075),
      };
    };
    const gazeL = solveEye(eyeRestL), gazeR = solveEye(eyeRestR);
    if (expressive) face.apply({ ...expr, gazePitch: 0.5 * (gazeL.pitch + gazeR.pitch) }, skinExpr);

    carry(B.nodeRest, B.nodeBone, B.nodeWeight, B.nodePer[0], 0, nodeAt);
    if (tissue) {
      blend(tissue.x, nodes * 3, fps, t, off);
      for (let i = 0; i < off.length; i++) nodeAt[i] += off[i];
    }
    carry(skinExpr, B.skinBone, B.skinWeight, 4, 0, skinAt);
    if (tissue) spread(B.skinCell, B.skinShare, off, skinAt, true);
    flesh?.add(M, first, skinAt);
    if (cloth) blend(cloth.x, clothN * 3, fps, t, clothAt); else clothAt.set(B.clothRest);

    const shY = c.rest.joints[rig.joints.indexOf('left_arm')][1];
    const shLo = shY - 0.255, shMid = shY - 0.095, shHi0 = shY + 0.035, shHi1 = shY + 0.105;
    for (let v = 0; v < P0.length / 3; v++) {
      const rx = P0[v * 3], ry = P0[v * 3 + 1];
      if (rx > 0.025 && rx < 0.26 && ry > shLo && ry < shHi1) {
        skinAt[v * 3 + 1] -= 0.0102 * smooth(0.025, 0.115, rx) * (1 - smooth(0.180, 0.255, rx)) * smooth(shLo, shMid, ry) * (1 - smooth(shHi0, shHi1, ry));
      }
    }
    for (let v = 0; v < clothN; v++) {
      const rx = B.clothRest[v * 3], ry = B.clothRest[v * 3 + 1];
      if (rx > 0.025 && rx < 0.26 && ry > shLo && ry < shHi1) {
        clothAt[v * 3 + 1] -= 0.0102 * smooth(0.025, 0.115, rx) * (1 - smooth(0.180, 0.255, rx)) * smooth(shLo, shMid, ry) * (1 - smooth(shHi0, shHi1, ry));
      }
    }
    normals(skinAt, faces, skinN);

    bones.forEach((b, i) => {
      readM(first + i, W);
      if (i === leftEyeBoneIdx || i === rightEyeBoneIdx) {
        const eyeC = i === leftEyeBoneIdx ? eyeRestL : eyeRestR;
        const { yaw, pitch } = i === leftEyeBoneIdx ? gazeL : gazeR;
        _qGaze.setFromEuler(_eGaze.set(-pitch, yaw, 0, 'YXZ'));
        _mT1.compose(eyeC, _qGaze, _vDir.set(1, 1, 1)).multiply(_mT2.makeTranslation(-eyeC.x, -eyeC.y, -eyeC.z));
        W.copy(_mHead).multiply(_mT1);
      }
      b.matrixWorld.multiplyMatrices(W, bind[i]).premultiply(left.matrixWorld);
    });
  }

  // Modest warm-up window (0.45s @ 1/60s) keeps dynamic hair responsive and recording fast
  let lastCam = new THREE.PerspectiveCamera();
  const hair = dancerHair(people, c, parentGroup, {
    pose: (tSub) => pose(tSub, lastCam, false),
    over: [B.clothRest],
    step: 1 / 48,
    warm: 0.45,
    skin: (out) => {
      const { x, y, z } = left.position, ry = curYaw, cs = Math.cos(ry), sn = Math.sin(ry);
      for (let i = 0; i < skinAt.length; i += 3) {
        const sx = skinAt[i], sy = skinAt[i + 1], sz = skinAt[i + 2];
        out[i] = sx * cs + sz * sn + x;
        out[i + 1] = sy + y;
        out[i + 2] = -sx * sn + sz * cs + z;
      }
    },
  });

  let curDress = 'satin', curShowCut = true, curApart = 0.56, curCutYaw = null, curYaw = 0;
  function setMode({ dress = curDress, showCut = curShowCut, cutAxis = 'sag', apart = curApart, cutYaw = null, yaw = 0 } = {}) {
    curDress = dress; curShowCut = showCut; curApart = apart; curCutYaw = cutYaw;
    const isBikini = dress === 'bikini', isFitted = dress === 'fitted', isSheer = dress === 'sheer';
    satin.mesh.visible = !isFitted && !isBikini;
    satin.mesh.material.transparent = isSheer;
    satin.mesh.material.opacity = isSheer ? 0.28 : 1.0;
    satin.mesh.material.depthWrite = !isSheer;
    satin.mesh.castShadow = !isSheer && !isFitted && !isBikini;
    satin.mesh.material.needsUpdate = true;
    bikini.setVisible(isBikini);

    for (const g of garmentEntries) {
      if (isBikini) {
        g.mesh.visible = false;
      } else if (isFitted || isSheer) {
        g.mesh.visible = true;
        g.mat.color.setHex(0x3a2624);
        g.mat.roughness = 0.34; g.mat.metalness = 0.14; g.mat.clearcoat = 0.26;
      } else {
        g.mesh.visible = !g.isTop;
        g.mat.color.setHex(0xf1efec);
        g.mat.roughness = 0.80; g.mat.metalness = 0.0; g.mat.clearcoat = 0.0;
      }
      g.mat.needsUpdate = true;
    }

    const prevX = left.position.x, prevYaw = curYaw;
    left.rotation.set(0, yaw, 0); curYaw = yaw;
    if (showCut) {
      left.position.x = -apart;
      right.position.x = apart;
      right.visible = true;
    } else {
      left.position.x = 0;
      right.visible = false;
    }
    if (Math.abs(left.position.x - prevX) > 1e-4 || Math.abs(curYaw - prevYaw) > 1e-4) {
      left.updateMatrixWorld(true);
      hair?.invalidate?.();
    }
    cut.setMode(cutAxis);
  }
  setMode({ dress: 'satin', showCut: true, cutAxis: 'sag', apart: 0.56 });

  function update(danceT, camera) {
    lastCam = camera;
    const ct = Math.max(0.05, Math.min(END - 0.05, danceT));
    left.updateMatrixWorld(true);
    hair?.to(ct);
    pose(ct, camera, true);
    for (const p of parts) p.update();
    bikini.update(skinAt, skinN);
    satin.update();
    cut.update();
    right.rotation.set(0, curCutYaw !== null ? curCutYaw : -spin(ct), 0);
    let hx = 0, hz = 0;
    if (pelvisBoneIdx >= 0) {
      const pm = (first + pelvisBoneIdx) * 12;
      const rx = M[pm + 3], rz = M[pm + 11], cs = Math.cos(curYaw), sn = Math.sin(curYaw);
      hx = rx * cs + rz * sn; hz = -rx * sn + rz * cs;
    }
    return { hipX: left.position.x + hx, hipZ: left.position.z + hz };
  }

  // `lattice`: the simulated tetrahedra, with their nodes as they are now and how far each has moved from where the bones carry it
  return { END, left, right, hair, setMode, update, lattice: { tets: B.tets, rest: B.nodeRest, nodes: nodeAt, moved: off }, satin: satin.mesh, bikini };
}
