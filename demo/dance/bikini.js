// Tailored 2.6-3.2 mm thick 3D volumetric black-and-white contrast-piped bikini with polished silver & pearl clasp links,
// real 3D oval elastic halter/back/hip straps, 3D neck & mid-back tied white bows, and minimal cheeky back triangle
// deforming live with the volumetric soft-tissue FEM skin.
import * as THREE from 'three';

const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);
const smoothstep = (a, b, x) => {
  const t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};
const mix = (a, b, t) => a + (b - a) * t;

function nearestSkinVertex(P0, tx, ty, tz) {
  let best = 0, bestD = Infinity;
  for (let v = 0; v < P0.length / 3; v++) {
    const dx = P0[v * 3] - tx, dy = P0[v * 3 + 1] - ty, dz = P0[v * 3 + 2] - tz;
    const d = dx * dx + dy * dy + dz * dz;
    if (d < bestD) { bestD = d; best = v; }
  }
  return best;
}

/** Closest point on a subset of skin triangles to (tx, ty, tz), returning barycentric reference { a, b, c, wa, wb, wc }. */
function projectToSkin(P0, candTris, tx, ty, tz) {
  let bestD = Infinity;
  let best = { a: 0, b: 0, c: 0, wa: 1, wb: 0, wc: 0 };
  for (let i = 0; i < candTris.length; i += 3) {
    const a = candTris[i], b = candTris[i + 1], c = candTris[i + 2];
    const ax = P0[a * 3], ay = P0[a * 3 + 1], az = P0[a * 3 + 2];
    const bx = P0[b * 3], by = P0[b * 3 + 1], bz = P0[b * 3 + 2];
    const cx = P0[c * 3], cy = P0[c * 3 + 1], cz = P0[c * 3 + 2];
    const abx = bx - ax, aby = by - ay, abz = bz - az;
    const acx = cx - ax, acy = cy - ay, acz = cz - az;
    const apx = tx - ax, apy = ty - ay, apz = tz - az;
    const d1 = abx * apx + aby * apy + abz * apz;
    const d2 = acx * apx + acy * apy + acz * apz;
    let wa, wb, wc;
    if (d1 <= 0 && d2 <= 0) { wa = 1; wb = 0; wc = 0; }
    else {
      const bpx = tx - bx, bpy = ty - by, bpz = tz - bz;
      const d3 = abx * bpx + aby * bpy + abz * bpz;
      const d4 = acx * bpx + acy * bpy + acz * bpz;
      if (d3 >= 0 && d4 <= d3) { wa = 0; wb = 1; wc = 0; }
      else {
        const vc = d1 * d4 - d3 * d2;
        if (vc <= 0 && d1 >= 0 && d3 <= 0) { const v = d1 / (d1 - d3); wa = 1 - v; wb = v; wc = 0; }
        else {
          const cpx = tx - cx, cpy = ty - cy, cpz = tz - cz;
          const d5 = abx * cpx + aby * cpy + abz * cpz;
          const d6 = acx * cpx + acy * cpy + acz * cpz;
          if (d6 >= 0 && d5 <= d6) { wa = 0; wb = 0; wc = 1; }
          else {
            const vb = d5 * d2 - d1 * d6;
            if (vb <= 0 && d2 >= 0 && d6 <= 0) { const w = d2 / (d2 - d6); wa = 1 - w; wb = 0; wc = w; }
            else {
              const va = d3 * d6 - d5 * d4;
              if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
                const w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
                wa = 0; wb = 1 - w; wc = w;
              } else {
                const denom = 1 / (va + vb + vc);
                wb = vb * denom; wc = vc * denom; wa = 1 - wb - wc;
              }
            }
          }
        }
      }
    }
    const px = wa * ax + wb * bx + wc * cx;
    const py = wa * ay + wb * by + wc * cy;
    const pz = wa * az + wb * bz + wc * cz;
    const d = (px - tx) ** 2 + (py - ty) ** 2 + (pz - tz) ** 2;
    if (d < bestD) { bestD = d; best = { a, b, c, wa, wb, wc }; }
  }
  return best;
}

function computeRestNormals(P0, faces) {
  const N = new Float32Array(P0.length);
  for (let t = 0; t < faces.length; t += 3) {
    const a = faces[t] * 3, b = faces[t + 1] * 3, c = faces[t + 2] * 3;
    const ux = P0[b] - P0[a], uy = P0[b + 1] - P0[a + 1], uz = P0[b + 2] - P0[a + 2];
    const vx = P0[c] - P0[a], vy = P0[c + 1] - P0[a + 1], vz = P0[c + 2] - P0[a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    N[a] += nx; N[a + 1] += ny; N[a + 2] += nz;
    N[b] += nx; N[b + 1] += ny; N[b + 2] += nz;
    N[c] += nx; N[c + 1] += ny; N[c + 2] += nz;
  }
  for (let i = 0; i < N.length; i += 3) {
    const l = Math.hypot(N[i], N[i + 1], N[i + 2]) || 1;
    N[i] /= l; N[i + 1] /= l; N[i + 2] /= l;
  }
  return N;
}

/** Build a polished silver & lustrous white pearl horsebit clasp link (width ~30 mm along local X). */
function buildPearlClasp(silverMat, pearlMat, span = 0.032) {
  const g = new THREE.Group();
  const half = span * 0.5;
  // Central lustrous pearl + silver bezel ring
  const pearl = new THREE.Mesh(new THREE.SphereGeometry(0.0042, 16, 12), pearlMat);
  pearl.scale.set(1.0, 1.0, 0.82);
  pearl.castShadow = true;
  g.add(pearl);
  const bezel = new THREE.Mesh(new THREE.TorusGeometry(0.0048, 0.0010, 10, 22), silverMat);
  bezel.castShadow = true;
  g.add(bezel);

  // Symmetric left & right silver bar links + micro bead + end D-ring
  for (const s of [-1, 1]) {
    const barLen = half - 0.0085;
    const bar = new THREE.Mesh(new THREE.CylinderGeometry(0.00095, 0.00095, barLen, 10), silverMat);
    bar.rotation.z = Math.PI / 2;
    bar.position.x = s * (0.0052 + barLen * 0.5);
    bar.castShadow = true;
    g.add(bar);

    const bead = new THREE.Mesh(new THREE.SphereGeometry(0.0016, 10, 8), silverMat);
    bead.position.x = s * (0.0052 + barLen * 0.45);
    g.add(bead);

    const ring = new THREE.Mesh(new THREE.TorusGeometry(0.0036, 0.00105, 10, 18), silverMat);
    ring.position.x = s * (half - 0.0018);
    ring.castShadow = true;
    g.add(ring);
  }
  return g;
}

/** Build a 3D white tied bow with knotted ends (`scale` controls overall size). */
function buildTiedBow(stringMat, scale = 1.0) {
  const g = new THREE.Group();
  const knotGeo = new THREE.SphereGeometry(0.0066 * scale, 14, 10);
  knotGeo.scale(1.22, 0.90, 0.72);
  const knot = new THREE.Mesh(knotGeo, stringMat);
  knot.castShadow = true;
  g.add(knot);

  const addStrand = (pts, radius = 0.0027 * scale, tipKnot = false) => {
    const vecs = pts.map(([x, y, z]) => new THREE.Vector3(x * scale, y * scale, z * scale));
    const curve = new THREE.CatmullRomCurve3(vecs);
    const mesh = new THREE.Mesh(new THREE.TubeGeometry(curve, 22, radius, 8, false), stringMat);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    g.add(mesh);
    if (tipKnot) {
      const tip = new THREE.Mesh(new THREE.SphereGeometry(radius * 1.45, 10, 8), stringMat);
      tip.position.copy(vecs[vecs.length - 1]);
      tip.castShadow = true;
      mesh.add(tip);
    }
    return mesh;
  };
  // Two crisp drooping white loops
  addStrand([
    [0.0, 0.0, 0.001], [-0.015, -0.016, 0.009], [-0.024, -0.048, 0.011],
    [-0.011, -0.062, 0.007], [-0.002, -0.032, 0.004], [0.0, -0.002, 0.002],
  ], 0.0027 * scale);
  addStrand([
    [0.0, 0.0, 0.001], [0.017, -0.018, 0.010], [0.025, -0.046, 0.011],
    [0.012, -0.059, 0.007], [0.002, -0.030, 0.004], [0.0, -0.002, 0.002],
  ], 0.0027 * scale);
  // Two trailing ribbon ties with knotted tips
  const tailL = addStrand([
    [-0.003, -0.003, 0.003], [-0.014, -0.038, 0.009], [-0.022, -0.078, 0.013], [-0.018, -0.106, 0.016],
  ], 0.0026 * scale, true);
  const tailR = addStrand([
    [0.003, -0.003, 0.003], [0.012, -0.035, 0.010], [0.019, -0.074, 0.014], [0.014, -0.102, 0.017],
  ], 0.0026 * scale, true);
  return { group: g, tailL, tailR };
}

/**
 * Create a real 2.6-3.2 mm thick volumetric black-and-white contrast-piped bikini with silver/pearl clasps attached to `parent`.
 * Call `update(skinAt, skinN)` after skin vertices and normals are computed each frame.
 */
export function createWhiteBikini({ P0, faces, parent }) {
  const group = new THREE.Group();
  group.name = 'whiteBikini';
  parent.add(group);

  // Measure bust and glute rest landmarks so the pattern auto-tracks sculpted soft tissue
  let bustY = 1.243, bustZ = -9, bustX = 0.080, gluteY = 0.895, gluteZ = 9, crotchY = 0.812;
  for (let v = 0; v < P0.length / 3; v++) {
    const x = P0[v * 3], ax = Math.abs(x), y = P0[v * 3 + 1], z = P0[v * 3 + 2];
    if (ax > 0.04 && ax < 0.16 && y > 1.15 && y < 1.35 && z > bustZ) { bustZ = z; bustY = y; bustX = ax; }
    if (ax > 0.03 && ax < 0.15 && y > 0.80 && y < 0.98 && z < gluteZ) { gluteZ = z; gluteY = y; }
    if (ax < 0.015 && y > 0.72 && y < 0.87 && z > -0.04 && z < 0.03 && y < crotchY) crotchY = y;
  }

  const restN = computeRestNormals(P0, faces);

  // ---- Signed distance fields returning { d: inside margin (m), trim: white contrast piping margin (0..1) }
  // 1. Two separate black triangle cups with crisp 8.5 mm white contrast binding along inner & outer diagonal edges (gathered black bottom)
  const topCupEval = (x, y, z) => {
    const ax = Math.abs(x);
    if (ax > 0.185 || y < bustY - 0.105 || y > bustY + 0.115 || z < -0.012) return { d: -1, trim: 0 };
    const yBot = bustY - 0.068 + 0.010 * (((ax - bustX) / 0.085) ** 2);
    const yApex = bustY + 0.088;
    const u = clamp((y - yBot) / Math.max(0.01, yApex - yBot), 0, 1);
    // Clean 34 mm center gap at bottom inner corners for the silver & pearl chest clasp
    const xIn = mix(0.017, bustX - 0.012, u ** 1.38);
    const xOut = mix(0.160, bustX + 0.014, u ** 1.24);
    const dBot = y - yBot;
    const dTop = yApex - y;
    const dIn = ax - xIn;
    const dOut = xOut - ax;
    const dFront = z - 0.002;
    const d = Math.min(Math.min(dBot, dTop), Math.min(Math.min(dIn, dOut), dFront));
    // Crisp 8.5 mm white contrast piping along both diagonal triangle edges (leaving gathered bottom hem jet-black)
    const trim = d >= -0.003 && (dIn < 0.0086 || dOut < 0.0086 || dTop < 0.009) && dBot > 0.0015 ? 1 : 0;
    return { d, trim };
  };

  // 2. Front black high-leg triangle (white piping on all 3 sides) stopping cleanly before the rear glute silhouette
  const botFrontEval = (x, y, z) => {
    const ax = Math.abs(x);
    if (z < -0.010 || y < crotchY - 0.010 || y > gluteY + 0.075 || ax > 0.125) return { d: -1, trim: 0 };
    const yTop = gluteY + 0.016 + 0.032 * smoothstep(0.015, 0.095, ax);
    const u = clamp((y - (crotchY - 0.002)) / Math.max(0.02, yTop - (crotchY - 0.002)), 0, 1);
    const halfW = mix(0.020, 0.094, u ** 1.05);
    const dTop = yTop - y;
    const dCrotch = y - (crotchY - 0.002);
    const dSide = halfW - ax;
    const dFront = z - 0.006;
    const d = Math.min(Math.min(dTop, dCrotch), Math.min(dSide, dFront));
    // Crisp 8.0 mm white contrast binding along top edge and both leg edges
    const trim = d >= -0.003 && (dTop < 0.0082 || dSide < 0.0082) ? 1 : 0;
    return { d, trim };
  };

  // 3. Compact high-set back black inverted triangle over the upper sacrum (graceful concave sides tapering smoothly into the upper cleft)
  const botBackEval = (x, y, z) => {
    const ax = Math.abs(x);
    if (z > -0.035 || y < gluteY - 0.005 || y > gluteY + 0.088 || ax > 0.075) return { d: -1, trim: 0 };
    // Gentle elastic sag at center back matching the continuous white hip waistband flush
    const yTop = gluteY + 0.066 + 0.003 * smoothstep(0.0, 0.056, ax);
    const yTip = gluteY + 0.006;
    const u = clamp((y - yTip) / Math.max(0.02, yTop - yTip), 0, 1);
    // Graceful concave flare (matches the exact sculpted inverted-triangle silhouette in the reference photo)
    const halfW = mix(0.0055, 0.054, u ** 1.32);
    const dTop = yTop - y;
    const dBot = y - yTip;
    const dSide = halfW - ax;
    const d = Math.min(Math.min(dTop, dBot), dSide);
    const trim = d >= -0.003 && (dTop < 0.0072 || dSide < 0.0076) ? 1 : 0;
    return { d, trim };
  };

  // Candidate skin triangles
  const topCand = [], botFrontCand = [], botBackCand = [], strapCand = [], hipStrapCand = [];
  for (let t = 0; t < faces.length; t += 3) {
    const a = faces[t], b = faces[t + 1], c = faces[t + 2];
    const ay = P0[a * 3 + 1], by = P0[b * 3 + 1], cy = P0[c * 3 + 1];
    const ax = Math.abs(P0[a * 3]), bx = Math.abs(P0[b * 3]), cx = Math.abs(P0[c * 3]);
    if (ax > 0.23 && bx > 0.23 && cx > 0.23) continue;
    const minY = Math.min(ay, by, cy), maxY = Math.max(ay, by, cy);
    if (maxY >= bustY - 0.12 && minY <= bustY + 0.12) topCand.push(a, b, c);
    if (maxY >= crotchY - 0.04 && minY <= gluteY + 0.10) {
      botFrontCand.push(a, b, c);
      botBackCand.push(a, b, c);
    }
    if (maxY >= bustY - 0.12 && minY <= bustY + 0.24) strapCand.push(a, b, c);
    if (maxY >= crotchY - 0.04 && minY <= gluteY + 0.14) hipStrapCand.push(a, b, c);
  }

  // ---- Marching-triangles clipped volumetric thick fabric shell (2.65-3.25 mm outer face + rolled bevel hem + inner lining)
  const bV0 = [], bV1 = [], bV2 = [];
  const bW0 = [], bW1 = [], bW2 = [];
  const bOffN = [];
  const bEdgeDist = [];
  const bTrim = [];       // 1 = crisp raised white contrast piping, 0 = jet-black matte swim jersey
  const bRestX = [], bRestY = [], bRestZ = [];
  const meshIdx = [];

  const evalRef = (ref) => {
    const { a, b, c, wa, wb, wc } = ref;
    return [
      wa * P0[a * 3] + wb * P0[b * 3] + wc * P0[c * 3],
      wa * P0[a * 3 + 1] + wb * P0[b * 3 + 1] + wc * P0[c * 3 + 1],
      wa * P0[a * 3 + 2] + wb * P0[b * 3 + 2] + wc * P0[c * 3 + 2],
    ];
  };
  const evalRefN = (ref) => {
    const { a, b, c, wa, wb, wc } = ref;
    let nx = wa * restN[a * 3] + wb * restN[b * 3] + wc * restN[c * 3];
    let ny = wa * restN[a * 3 + 1] + wb * restN[b * 3 + 1] + wc * restN[c * 3 + 1];
    let nz = wa * restN[a * 3 + 2] + wb * restN[b * 3 + 2] + wc * restN[c * 3 + 2];
    const l = Math.hypot(nx, ny, nz) || 1;
    return [nx / l, ny / l, nz / l];
  };
  const lerpRef = (r0, r1, t) => ({
    a: r0.a, b: r0.b, c: r0.c,
    wa: r0.wa + (r1.wa - r0.wa) * t,
    wb: r0.wb + (r1.wb - r0.wb) * t,
    wc: r0.wc + (r1.wc - r0.wc) * t,
  });
  const shiftRefInPlane = (ref, dx, dy, dz) => {
    const { a, b, c } = ref;
    const ux = P0[b * 3] - P0[a * 3], uy = P0[b * 3 + 1] - P0[a * 3 + 1], uz = P0[b * 3 + 2] - P0[a * 3 + 2];
    const vx = P0[c * 3] - P0[a * 3], vy = P0[c * 3 + 1] - P0[a * 3 + 1], vz = P0[c * 3 + 2] - P0[a * 3 + 2];
    const uu = ux * ux + uy * uy + uz * uz, uv = ux * vx + uy * vy + uz * vz, vv = vx * vx + vy * vy + vz * vz;
    const det = uu * vv - uv * uv;
    if (Math.abs(det) < 1e-12) return ref;
    const du = dx * ux + dy * uy + dz * uz, dv = dx * vx + dy * vy + dz * vz;
    const dwb = (vv * du - uv * dv) / det, dwc = (uu * dv - uv * du) / det;
    return { a, b, c, wa: ref.wa - dwb - dwc, wb: ref.wb + dwb, wc: ref.wc + dwc };
  };

  const emitVertex = (ref, offN, edgeDist, trimFlag) => {
    const p = evalRef(ref);
    const id = bV0.length;
    bV0.push(ref.a); bV1.push(ref.b); bV2.push(ref.c);
    bW0.push(ref.wa); bW1.push(ref.wb); bW2.push(ref.wc);
    bOffN.push(offN);
    bEdgeDist.push(edgeDist);
    bTrim.push(trimFlag);
    bRestX.push(p[0]); bRestY.push(p[1]); bRestZ.push(p[2]);
    return id;
  };

  function addClippedPanel(candTris, evalFn, baseThick, plumpAdd, isTopCup = false) {
    const subRefs = [
      [{ wa: 1, wb: 0, wc: 0 }, { wa: 0.5, wb: 0.5, wc: 0 }, { wa: 0.5, wb: 0, wc: 0.5 }],
      [{ wa: 0.5, wb: 0.5, wc: 0 }, { wa: 0, wb: 1, wc: 0 }, { wa: 0, wb: 0.5, wc: 0.5 }],
      [{ wa: 0.5, wb: 0, wc: 0.5 }, { wa: 0, wb: 0.5, wc: 0.5 }, { wa: 0, wb: 0, wc: 1 }],
      [{ wa: 0.5, wb: 0.5, wc: 0 }, { wa: 0, wb: 0.5, wc: 0.5 }, { wa: 0.5, wb: 0, wc: 0.5 }],
    ];
    const outerMap = new Map();
    const innerMap = new Map();
    const keyOf = (p) => `${Math.round(p[0] * 20000)},${Math.round(p[1] * 20000)},${Math.round(p[2] * 20000)}`;

    const getOuter = (ref, d) => {
      const p = evalRef(ref);
      const k = keyOf(p);
      let id = outerMap.get(k);
      if (id === undefined) {
        const res = evalFn(p[0], p[1], p[2]);
        const cleftBridge = 0.0008 * Math.exp(-((p[0] / 0.020) ** 2)) * (p[2] < -0.05 ? 1.0 : 0.35);
        // Subtle gathered-fabric ripples along the bottom hem of the triangle cups
        const gather = isTopCup && res.trim < 0.5 ? 0.00045 * Math.sin(p[0] * 280) * smoothstep(0.025, 0.0, p[1] - (bustY - 0.068)) : 0;
        // White contrast binding stands slightly prouder (+0.55 mm) like real folded elastane piping
        const pipingBump = res.trim * 0.00055;
        const offN = baseThick + plumpAdd * smoothstep(0, 0.010, d) + cleftBridge + gather + pipingBump;
        id = emitVertex(ref, offN, Math.max(0, d), res.trim);
        outerMap.set(k, id);
      }
      return id;
    };
    const getInner = (ref) => {
      const p = evalRef(ref);
      const k = keyOf(p);
      let id = innerMap.get(k);
      if (id === undefined) {
        id = emitVertex(ref, 0.00055, -0.004, 0);
        innerMap.set(k, id);
      }
      return id;
    };

    const addHemWall = (r0, r1, rInside) => {
      const p0 = evalRef(r0), p1 = evalRef(r1), pi = evalRef(rInside);
      const n0 = evalRefN(r0), n1 = evalRefN(r1);
      const ex = p1[0] - p0[0], ey = p1[1] - p0[1], ez = p1[2] - p0[2];
      const el = Math.hypot(ex, ey, ez);
      if (el < 1e-6) return;
      const anX = n0[0] + n1[0], anY = n0[1] + n1[1], anZ = n0[2] + n1[2];
      let ox = ey * anZ - ez * anY, oy = ez * anX - ex * anZ, oz = ex * anY - ey * anX;
      const ol = Math.hypot(ox, oy, oz) || 1;
      ox /= ol; oy /= ol; oz /= ol;
      const toInX = pi[0] - 0.5 * (p0[0] + p1[0]);
      const toInY = pi[1] - 0.5 * (p0[1] + p1[1]);
      const toInZ = pi[2] - 0.5 * (p0[2] + p1[2]);
      if (ox * toInX + oy * toInY + oz * toInZ > 0) { ox = -ox; oy = -oy; oz = -oz; }

      const midX = 0.5 * (p0[0] + p1[0]), midY = 0.5 * (p0[1] + p1[1]), midZ = 0.5 * (p0[2] + p1[2]);
      const trimFlag = evalFn(midX, midY, midZ).trim;
      const edgeThick = baseThick + trimFlag * 0.00055;

      const o0 = getOuter(r0, 0), o1 = getOuter(r1, 0);
      const rM0 = shiftRefInPlane(r0, ox * 0.0009, oy * 0.0009, oz * 0.0009);
      const rM1 = shiftRefInPlane(r1, ox * 0.0009, oy * 0.0009, oz * 0.0009);
      const rI0 = shiftRefInPlane(r0, -ox * 0.0002, -oy * 0.0002, -oz * 0.0002);
      const rI1 = shiftRefInPlane(r1, -ox * 0.0002, -oy * 0.0002, -oz * 0.0002);
      const m0 = emitVertex(rM0, edgeThick * 0.60, -0.0008, trimFlag);
      const m1 = emitVertex(rM1, edgeThick * 0.60, -0.0008, trimFlag);
      const i0 = emitVertex(rI0, 0.00025, -0.0032, trimFlag);
      const i1 = emitVertex(rI1, 0.00025, -0.0032, trimFlag);

      const pO0 = [p0[0] + n0[0] * edgeThick, p0[1] + n0[1] * edgeThick, p0[2] + n0[2] * edgeThick];
      const pM0 = [p0[0] + n0[0] * (edgeThick * 0.60) + ox * 0.0009, p0[1] + n0[1] * (edgeThick * 0.60) + oy * 0.0009, p0[2] + n0[2] * (edgeThick * 0.60) + oz * 0.0009];
      const ux = p1[0] - p0[0], uy = p1[1] - p0[1], uz = p1[2] - p0[2];
      const vx = pM0[0] - pO0[0], vy = pM0[1] - pO0[1], vz = pM0[2] - pO0[2];
      const wnX = uy * vz - uz * vy, wnY = uz * vx - ux * vz, wnZ = ux * vy - uy * vx;
      const flip = wnX * ox + wnY * oy + wnZ * oz < 0;
      if (!flip) {
        meshIdx.push(o0, o1, m1, o0, m1, m0);
        meshIdx.push(m0, m1, i1, m0, i1, i0);
      } else {
        meshIdx.push(o0, m1, o1, o0, m0, m1);
        meshIdx.push(m0, i1, m1, m0, i0, i1);
      }
    };

    const emitTri = (r0, d0, r1, d1, r2, d2) => {
      const a = getOuter(r0, d0), b = getOuter(r1, d1), c = getOuter(r2, d2);
      meshIdx.push(a, b, c);
      const ia = getInner(r0), ib = getInner(r1), ic = getInner(r2);
      meshIdx.push(ia, ic, ib);
    };

    for (let t = 0; t < candTris.length; t += 3) {
      const a = candTris[t], b = candTris[t + 1], c = candTris[t + 2];
      for (let s = 0; s < 4; s++) {
        const sr = subRefs[s];
        const refs = sr.map((w) => ({ a, b, c, wa: w.wa, wb: w.wb, wc: w.wc }));
        const ds = refs.map((r) => {
          const p = evalRef(r);
          return evalFn(p[0], p[1], p[2]).d;
        });
        const inside = [ds[0] >= 0, ds[1] >= 0, ds[2] >= 0];
        const count = (inside[0] ? 1 : 0) + (inside[1] ? 1 : 0) + (inside[2] ? 1 : 0);
        if (count === 0) continue;
        if (count === 3) {
          emitTri(refs[0], ds[0], refs[1], ds[1], refs[2], ds[2]);
        } else if (count === 1) {
          const k = inside[0] ? 0 : inside[1] ? 1 : 2;
          const k1 = (k + 1) % 3, k2 = (k + 2) % 3;
          const t1 = ds[k] / (ds[k] - ds[k1]);
          const t2 = ds[k] / (ds[k] - ds[k2]);
          const e1 = lerpRef(refs[k], refs[k1], t1);
          const e2 = lerpRef(refs[k], refs[k2], t2);
          emitTri(refs[k], ds[k], e1, 0, e2, 0);
          addHemWall(e1, e2, refs[k]);
        } else {
          const k = !inside[0] ? 0 : !inside[1] ? 1 : 2;
          const k1 = (k + 1) % 3, k2 = (k + 2) % 3;
          const t1 = ds[k1] / (ds[k1] - ds[k]);
          const t2 = ds[k2] / (ds[k2] - ds[k]);
          const e1 = lerpRef(refs[k1], refs[k], t1);
          const e2 = lerpRef(refs[k2], refs[k], t2);
          emitTri(refs[k1], ds[k1], refs[k2], ds[k2], e2, 0);
          emitTri(refs[k1], ds[k1], e2, 0, e1, 0);
          addHemWall(e2, e1, refs[k1]);
        }
      }
    }
  }

  // Build thick 2.65-3.25 mm volumetric top cups + front triangle + minimal back triangle
  addClippedPanel(topCand, topCupEval, 0.00265, 0.00045, true);
  addClippedPanel(botFrontCand, botFrontEval, 0.00265, 0.00045, false);
  addClippedPanel(botBackCand, botBackEval, 0.00265, 0.00045, false);

  const nv = bV0.length;
  const v0Arr = Int32Array.from(bV0), v1Arr = Int32Array.from(bV1), v2Arr = Int32Array.from(bV2);
  const w0Arr = Float32Array.from(bW0), w1Arr = Float32Array.from(bW1), w2Arr = Float32Array.from(bW2);
  const offNArr = Float32Array.from(bOffN);
  const posArr = new Float32Array(nv * 3);
  const nrmArr = new Float32Array(nv * 3);

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(posArr, 3).setUsage(THREE.DynamicDrawUsage));
  geo.setAttribute('normal', new THREE.BufferAttribute(nrmArr, 3).setUsage(THREE.DynamicDrawUsage));
  geo.setAttribute('restPos', new THREE.BufferAttribute(Float32Array.from(bRestX.flatMap((x, i) => [x, bRestY[i], bRestZ[i]])), 3));
  geo.setAttribute('edgeDist', new THREE.BufferAttribute(Float32Array.from(bEdgeDist), 1));
  geo.setAttribute('trimAttr', new THREE.BufferAttribute(Float32Array.from(bTrim), 1));
  geo.setIndex(meshIdx);

  // Jet-black matte-stretch swimwear fabric with crisp raised white contrast piping (sharp fragment-level boundary!)
  const uBust = { value: new THREE.Vector3(bustX, bustY, bustZ) };
  const uPelvis = { value: new THREE.Vector3(crotchY, gluteY, gluteZ) };
  const fabricMat = new THREE.MeshPhysicalMaterial({
    color: 0xffffff,
    roughness: 0.68,
    metalness: 0.0,
    sheen: 0.28,
    sheenRoughness: 0.65,
    sheenColor: new THREE.Color(0x30343b),
    clearcoat: 0.02,
    clearcoatRoughness: 0.70,
    side: THREE.FrontSide,
  });
  fabricMat.onBeforeCompile = (shader) => {
    shader.uniforms.uBust = uBust;
    shader.uniforms.uPelvis = uPelvis;
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nattribute vec3 restPos;\nattribute float edgeDist;\nattribute float trimAttr;\nvarying vec3 vBkRest;\nvarying float vBkEdge;\nvarying float vBkTrim;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvBkRest = restPos;\nvBkEdge = edgeDist;\nvBkTrim = trimAttr;');
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>
        uniform vec3 uBust;
        uniform vec3 uPelvis;
        varying vec3 vBkRest;
        varying float vBkEdge;
        varying float vBkTrim;

        // Exact sub-pixel white contrast piping mask (matches the 8 mm white binding in the reference)
        float exactTrimMask( vec3 p ) {
          float ax = abs( p.x );
          if ( p.y > uBust.y - 0.11 ) {
            float by = uBust.y, bx = uBust.x;
            float yBot = by - 0.068 + 0.010 * pow( ( ax - bx ) / 0.085, 2.0 );
            float yApex = by + 0.088;
            float u = clamp( ( p.y - yBot ) / max( 0.01, yApex - yBot ), 0.0, 1.0 );
            float xIn = mix( 0.017, bx - 0.012, pow( u, 1.38 ) );
            float xOut = mix( 0.160, bx + 0.014, pow( u, 1.24 ) );
            float dBot = p.y - yBot;
            float dIn = ax - xIn;
            float dOut = xOut - ax;
            float dTop = yApex - p.y;
            float mDiag = 1.0 - smoothstep( 0.0076, 0.0086, min( min( dIn, dOut ), dTop ) );
            return mDiag * smoothstep( 0.0010, 0.0028, dBot );
          } else if ( p.z > -0.010 ) {
            float yC = uPelvis.x, yG = uPelvis.y;
            float yTop = yG + 0.016 + 0.032 * smoothstep( 0.015, 0.095, ax );
            float u = clamp( ( p.y - ( yC - 0.002 ) ) / max( 0.02, yTop - ( yC - 0.002 ) ), 0.0, 1.0 );
            float halfW = mix( 0.020, 0.094, pow( u, 1.05 ) );
            float dBorder = min( yTop - p.y, halfW - ax );
            return 1.0 - smoothstep( 0.0072, 0.0082, dBorder );
          } else {
            float yG = uPelvis.y;
            float yTop = yG + 0.066 + 0.003 * smoothstep( 0.0, 0.056, ax );
            float yTip = yG + 0.006;
            float u = clamp( ( p.y - yTip ) / max( 0.02, yTop - yTip ), 0.0, 1.0 );
            float halfW = mix( 0.0055, 0.054, pow( u, 1.32 ) );
            float dBorder = min( yTop - p.y, halfW - ax );
            return 1.0 - smoothstep( 0.0066, 0.0076, dBorder );
          }
        }
      `)
      .replace('#include <color_fragment>', `#include <color_fragment>
        float isWhite = clamp( exactTrimMask( vBkRest ), 0.0, 1.0 );
        vec3 blackCol = vec3( 0.010, 0.011, 0.014 );
        vec3 whiteCol = vec3( 0.955, 0.962, 0.975 );
        // Subtle seam groove right where the raised white binding meets the matte-black panel
        float seamLine = smoothstep( 0.05, 0.45, isWhite ) * ( 1.0 - smoothstep( 0.55, 0.95, isWhite ) );
        float rib = 0.5 + 0.5 * sin( vBkRest.x * 1650.0 + vBkRest.z * 820.0 );
        float knit = 0.5 + 0.5 * sin( vBkRest.y * 2100.0 );
        float tuckAo = mix( 0.65, 1.0, smoothstep( -0.0034, -0.0002, vBkEdge ) );
        vec3 baseFabric = mix( blackCol, whiteCol, isWhite );
        diffuseColor.rgb = baseFabric * tuckAo * ( 0.965 + 0.025 * rib + 0.010 * knit ) * ( 1.0 - 0.22 * seamLine );
      `)
      .replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>
        float isWhiteN = exactTrimMask( vBkRest );
        float hRib = 0.00018 * sin( vBkRest.x * 1650.0 + vBkRest.z * 820.0 )
                   + 0.00008 * sin( vBkRest.y * 2100.0 )
                   + 0.00045 * isWhiteN;
        vec3 dPdx = dFdx( vViewPosition );
        vec3 dPdy = dFdy( vViewPosition );
        vec3 r1 = cross( dPdy, normal );
        vec3 r2 = cross( normal, dPdx );
        float det = dot( dPdx, r1 );
        if ( abs( det ) > 1e-10 ) {
          vec3 surfGrad = sign( det ) * ( dFdx( hRib ) * r1 + dFdy( hRib ) * r2 );
          normal = normalize( abs( det ) * normal - surfGrad );
        }
      `);
  };
  fabricMat.customProgramCacheKey = () => 'dance-bw-piped-bikini-v3';

  const shellMesh = new THREE.Mesh(geo, fabricMat);
  shellMesh.castShadow = true;
  shellMesh.receiveShadow = true;
  shellMesh.frustumCulled = false;
  group.add(shellMesh);

  // ---- Real 3D oval-cross-section white elastic straps (back tie band, halter neck straps, high-cut hip straps, back thong cord)
  const stringMat = new THREE.MeshPhysicalMaterial({
    color: 0xf4f6f9,
    roughness: 0.56,
    metalness: 0.0,
    sheen: 0.38,
    sheenRoughness: 0.62,
    clearcoat: 0.04,
  });

  const strapUpdaters = [];
  function addSkinStrap(candTris, rawPoints, { rNormal = 0.0017, rSide = 0.0036, lift = 0.0023, segs = 10, taper = null } = {}) {
    const anchors = rawPoints.map(([tx, ty, tz]) => projectToSkin(P0, candTris, tx, ty, tz));
    const M = anchors.length;
    const sPos = new Float32Array(M * segs * 3);
    const sNrm = new Float32Array(M * segs * 3);
    const sIdx = [];
    for (let i = 0; i < M - 1; i++) {
      for (let j = 0; j < segs; j++) {
        const j1 = (j + 1) % segs;
        const a = i * segs + j, b = i * segs + j1, c = (i + 1) * segs + j, d = (i + 1) * segs + j1;
        sIdx.push(a, c, b, b, c, d);
      }
    }
    const sGeo = new THREE.BufferGeometry();
    sGeo.setAttribute('position', new THREE.BufferAttribute(sPos, 3).setUsage(THREE.DynamicDrawUsage));
    sGeo.setAttribute('normal', new THREE.BufferAttribute(sNrm, 3).setUsage(THREE.DynamicDrawUsage));
    sGeo.setIndex(sIdx);
    const sMesh = new THREE.Mesh(sGeo, stringMat);
    sMesh.castShadow = true;
    sMesh.receiveShadow = true;
    sMesh.frustumCulled = false;
    group.add(sMesh);

    const cx = new Float32Array(M), cy = new Float32Array(M), cz = new Float32Array(M);
    const nx = new Float32Array(M), ny = new Float32Array(M), nz = new Float32Array(M);
    const cosT = Float32Array.from({ length: segs }, (_, j) => Math.cos((j / segs) * Math.PI * 2));
    const sinT = Float32Array.from({ length: segs }, (_, j) => Math.sin((j / segs) * Math.PI * 2));

    strapUpdaters.push((skinAt, skinN) => {
      for (let i = 0; i < M; i++) {
        const u = i / Math.max(1, M - 1);
        const sc = taper ? taper(u) : 1;
        const li = lift * sc;
        const { a, b, c, wa, wb, wc } = anchors[i];
        const px = wa * skinAt[a * 3] + wb * skinAt[b * 3] + wc * skinAt[c * 3];
        const py = wa * skinAt[a * 3 + 1] + wb * skinAt[b * 3 + 1] + wc * skinAt[c * 3 + 1];
        const pz = wa * skinAt[a * 3 + 2] + wb * skinAt[b * 3 + 2] + wc * skinAt[c * 3 + 2];
        let qx = wa * skinN[a * 3] + wb * skinN[b * 3] + wc * skinN[c * 3];
        let qy = wa * skinN[a * 3 + 1] + wb * skinN[b * 3 + 1] + wc * skinN[c * 3 + 1];
        let qz = wa * skinN[a * 3 + 2] + wb * skinN[b * 3 + 2] + wc * skinN[c * 3 + 2];
        const l = Math.hypot(qx, qy, qz) || 1;
        qx /= l; qy /= l; qz /= l;
        cx[i] = px + qx * li; cy[i] = py + qy * li; cz[i] = pz + qz * li;
        nx[i] = qx; ny[i] = qy; nz[i] = qz;
      }
      for (let i = 0; i < M; i++) {
        const u = i / Math.max(1, M - 1);
        const sc = taper ? taper(u) : 1;
        const rn = Math.max(0.0004, rNormal * sc), rs = Math.max(0.0008, rSide * sc);
        const i0 = Math.max(0, i - 1), i1 = Math.min(M - 1, i + 1);
        let tx = cx[i1] - cx[i0], ty = cy[i1] - cy[i0], tz = cz[i1] - cz[i0];
        const tl = Math.hypot(tx, ty, tz) || 1;
        tx /= tl; ty /= tl; tz /= tl;
        let sx = ny[i] * tz - nz[i] * ty, sy = nz[i] * tx - nx[i] * tz, sz = nx[i] * ty - ny[i] * tx;
        const sl = Math.hypot(sx, sy, sz) || 1;
        sx /= sl; sy /= sl; sz /= sl;
        let ox = ty * sz - tz * sy, oy = tz * sx - tx * sz, oz = tx * sy - ty * sx;
        if (ox * nx[i] + oy * ny[i] + oz * nz[i] < 0) { ox = -ox; oy = -oy; oz = -oz; }
        for (let j = 0; j < segs; j++) {
          const ct = cosT[j], st = sinT[j];
          const k = (i * segs + j) * 3;
          sPos[k] = cx[i] + ox * (rn * ct) + sx * (rs * st);
          sPos[k + 1] = cy[i] + oy * (rn * ct) + sy * (rs * st);
          sPos[k + 2] = cz[i] + oz * (rn * ct) + sz * (rs * st);
          let rnx = ox * (ct / rn) + sx * (st / rs);
          let rny = oy * (ct / rn) + sy * (st / rs);
          let rnz = oz * (ct / rn) + sz * (st / rs);
          const rl = Math.hypot(rnx, rny, rnz) || 1;
          sNrm[k] = rnx / rl; sNrm[k + 1] = rny / rl; sNrm[k + 2] = rnz / rl;
        }
      }
      sGeo.attributes.position.needsUpdate = true;
      sGeo.attributes.normal.needsUpdate = true;
    });
  }

  // 1. Horizontal white mid-back tie string connecting outer bottom corners of the two cups around the back
  {
    const backPts = [];
    const steps = 42;
    for (let i = 0; i <= steps; i++) {
      const ang = mix(0.32 * Math.PI, 1.68 * Math.PI, i / steps);
      const sx = Math.sin(ang) * 0.165;
      const sz = Math.cos(ang) * 0.145;
      const sy = mix(bustY - 0.015, bustY - 0.064, smoothstep(-0.055, 0.055, sz));
      backPts.push([sx, sy, sz]);
    }
    addSkinStrap(strapCand, backPts, { rNormal: 0.0017, rSide: 0.0038, lift: 0.0022, segs: 10 });
  }

  // 2. Left & right white halter neck-tie straps rising cleanly from each cup apex up over the collarbone & around the nape
  for (const side of [1, -1]) {
    const halterPts = [];
    const steps = 28;
    for (let i = 0; i <= steps; i++) {
      const u = i / steps;
      if (u <= 0.76) {
        const t = u / 0.76;
        halterPts.push([
          side * mix(bustX, 0.054, smoothstep(0, 1, t)),
          mix(bustY + 0.078, bustY + 0.188, t),
          mix(0.16, 0.03, t),
        ]);
      } else {
        const t = (u - 0.76) / 0.24;
        halterPts.push([
          side * mix(0.054, 0.002, t),
          bustY + 0.184,
          mix(0.02, -0.075, smoothstep(0, 1, t)),
        ]);
      }
    }
    addSkinStrap(strapCand, halterPts, { rNormal: 0.0016, rSide: 0.0034, lift: 0.0022, segs: 10 });
  }

  const topStraps = group.children.filter((o) => o !== shellMesh);

  // 3. ONE continuous seamless white high-cut hip waistband sweeping from left front clasp -> over left iliac crest -> right across top of back triangle -> over right iliac crest -> right front clasp
  {
    const hipLoop = [];
    const steps = 64;
    for (let i = 0; i <= steps; i++) {
      const u = i / steps;
      // Angle around hips from front-left clasp (0.28*PI) around the back (PI) to front-right clasp (1.72*PI)
      const ang = mix(0.28 * Math.PI, 1.72 * Math.PI, u);
      const x = Math.sin(ang) * 0.174;
      const z = Math.cos(ang) * 0.128;
      // Graceful gull-wing arch: dips gently at center back (y = gluteY + 0.066), arches smoothly over upper outer hips (y = gluteY + 0.094), meets front clasps (y = gluteY + 0.068)
      const backW = Math.exp(-(((ang - Math.PI) / 0.42) ** 2));
      const hipCrest = Math.exp(-(((Math.abs(ang - Math.PI) - 0.56 * Math.PI) / 0.28) ** 2));
      const y = gluteY + 0.072 - 0.006 * backW + 0.022 * hipCrest;
      hipLoop.push([x, y, z]);
    }
    addSkinStrap(hipStrapCand, hipLoop, { rNormal: 0.0018, rSide: 0.0040, lift: 0.0024, segs: 10 });
  }

  // 4. Slim white intergluteal cord entering the upper cleft from the back triangle tip and tucking dead-center between the gluteal cheeks
  {
    const cleftCand = [];
    for (let t = 0; t < hipStrapCand.length; t += 3) {
      const a = hipStrapCand[t], b = hipStrapCand[t + 1], c = hipStrapCand[t + 2];
      const mx = (P0[a * 3] + P0[b * 3] + P0[c * 3]) / 3;
      const mz = (P0[a * 3 + 2] + P0[b * 3 + 2] + P0[c * 3 + 2]) / 3;
      if (Math.abs(mx) < 0.016 && mz < -0.03) cleftCand.push(a, b, c);
    }
    const cleftPts = [];
    const steps = 16;
    for (let i = 0; i <= steps; i++) {
      const u = i / steps;
      const y = mix(gluteY + 0.012, gluteY - 0.036, u);
      const z = mix(-0.078, -0.062, u);
      cleftPts.push([-0.001, y, z]);
    }
    addSkinStrap(cleftCand.length ? cleftCand : hipStrapCand, cleftPts, {
      rNormal: 0.0014, rSide: 0.0034, lift: 0.0018, segs: 10,
      taper: (u) => mix(1.0, 0.18, smoothstep(0.10, 0.90, u)),
    });
  }

  // ---- 3D White Tied Bows (mid-back + nape of neck)
  const backBow = buildTiedBow(stringMat, 1.05);
  group.add(backBow.group);
  const neckBow = buildTiedBow(stringMat, 0.78);
  group.add(neckBow.group);

  // ---- Three Polished Silver & Lustrous Pearl Clasp Links (1 center-front chest + 2 diagonal front-hip)
  const silverMat = new THREE.MeshStandardMaterial({ color: 0xe8edf2, metalness: 0.94, roughness: 0.16 });
  const pearlMat = new THREE.MeshPhysicalMaterial({
    color: 0xfbfaf6,
    roughness: 0.14,
    metalness: 0.06,
    clearcoat: 1.0,
    clearcoatRoughness: 0.08,
    iridescence: 0.55,
    iridescenceIOR: 1.35,
  });

  const chestClasp = buildPearlClasp(silverMat, pearlMat, 0.034);
  const hipClaspL = buildPearlClasp(silverMat, pearlMat, 0.036);
  const hipClaspR = buildPearlClasp(silverMat, pearlMat, 0.036);
  group.add(chestClasp, hipClaspL, hipClaspR);

  // Anchor vertices on rest skin for bows and clasps
  const vBow = nearestSkinVertex(P0, 0, bustY - 0.015, -0.055);
  const vBowUp = nearestSkinVertex(P0, 0, bustY + 0.022, -0.065);
  const vBowR = nearestSkinVertex(P0, 0.035, bustY - 0.015, -0.055);

  const vNeck = nearestSkinVertex(P0, 0, bustY + 0.184, -0.072);
  const vNeckUp = nearestSkinVertex(P0, 0, bustY + 0.214, -0.066);
  const vNeckR = nearestSkinVertex(P0, 0.032, bustY + 0.184, -0.072);

  const vChest = nearestSkinVertex(P0, 0, bustY - 0.064, 0.130);
  const vChestUp = nearestSkinVertex(P0, 0, bustY - 0.034, 0.128);
  const vChestR = nearestSkinVertex(P0, 0.032, bustY - 0.064, 0.132);

  const vHipL = nearestSkinVertex(P0, 0.104, gluteY + 0.058, 0.114);
  const vHipLUp = nearestSkinVertex(P0, 0.104, gluteY + 0.088, 0.112);
  const vHipLR = nearestSkinVertex(P0, 0.134, gluteY + 0.058, 0.095);

  const vHipR = nearestSkinVertex(P0, -0.104, gluteY + 0.058, 0.114);
  const vHipRUp = nearestSkinVertex(P0, -0.104, gluteY + 0.088, 0.112);
  const vHipRR = nearestSkinVertex(P0, -0.074, gluteY + 0.058, 0.125);

  const _p = new THREE.Vector3(), _pU = new THREE.Vector3(), _pR = new THREE.Vector3();
  const _x = new THREE.Vector3(), _y = new THREE.Vector3(), _z = new THREE.Vector3();
  const _m = new THREE.Matrix4(), _qRoll = new THREE.Quaternion(), _prevBow = new THREE.Vector3();
  let hasPrevBow = false;

  const placeOnSkin = (obj, skinAt, v0, vUp, vRight, normalOffset, isBack, rollZ = 0) => {
    _p.set(skinAt[v0 * 3], skinAt[v0 * 3 + 1], skinAt[v0 * 3 + 2]);
    _pU.set(skinAt[vUp * 3], skinAt[vUp * 3 + 1], skinAt[vUp * 3 + 2]);
    _pR.set(skinAt[vRight * 3], skinAt[vRight * 3 + 1], skinAt[vRight * 3 + 2]);
    _y.subVectors(_pU, _p).normalize();
    _x.subVectors(_pR, _p);
    if (isBack) _z.crossVectors(_y, _x).normalize(); // outward (-Z) on back
    else _z.crossVectors(_x, _y).normalize();        // outward (+Z) on front
    _x.crossVectors(_y, _z).normalize();
    _m.makeBasis(_x, _y, _z);
    obj.position.copy(_p).addScaledVector(_z, normalOffset);
    obj.quaternion.setFromRotationMatrix(_m);
    if (rollZ !== 0) {
      _qRoll.setFromAxisAngle(_z, rollZ);
      obj.quaternion.premultiply(_qRoll);
    }
  };

  function recomputeShellNormals() {
    nrmArr.fill(0);
    for (let t = 0; t < meshIdx.length; t += 3) {
      const a = meshIdx[t] * 3, b = meshIdx[t + 1] * 3, c = meshIdx[t + 2] * 3;
      const ux = posArr[b] - posArr[a], uy = posArr[b + 1] - posArr[a + 1], uz = posArr[b + 2] - posArr[a + 2];
      const vx = posArr[c] - posArr[a], vy = posArr[c + 1] - posArr[a + 1], vz = posArr[c + 2] - posArr[a + 2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      nrmArr[a] += nx; nrmArr[a + 1] += ny; nrmArr[a + 2] += nz;
      nrmArr[b] += nx; nrmArr[b + 1] += ny; nrmArr[b + 2] += nz;
      nrmArr[c] += nx; nrmArr[c + 1] += ny; nrmArr[c + 2] += nz;
    }
    for (let i = 0; i < nrmArr.length; i += 3) {
      const l = Math.hypot(nrmArr[i], nrmArr[i + 1], nrmArr[i + 2]) || 1;
      nrmArr[i] /= l; nrmArr[i + 1] /= l; nrmArr[i + 2] /= l;
    }
  }

  function update(skinAt, skinN) {
    if (!group.visible) return;
    for (let i = 0; i < nv; i++) {
      const a = v0Arr[i] * 3, b = v1Arr[i] * 3, c = v2Arr[i] * 3;
      const wa = w0Arr[i], wb = w1Arr[i], wc = w2Arr[i];
      const px = wa * skinAt[a] + wb * skinAt[b] + wc * skinAt[c];
      const py = wa * skinAt[a + 1] + wb * skinAt[b + 1] + wc * skinAt[c + 1];
      const pz = wa * skinAt[a + 2] + wb * skinAt[b + 2] + wc * skinAt[c + 2];
      let nx = wa * skinN[a] + wb * skinN[b] + wc * skinN[c];
      let ny = wa * skinN[a + 1] + wb * skinN[b + 1] + wc * skinN[c + 1];
      let nz = wa * skinN[a + 2] + wb * skinN[b + 2] + wc * skinN[c + 2];
      const nl = Math.hypot(nx, ny, nz) || 1;
      nx /= nl; ny /= nl; nz /= nl;
      const off = offNArr[i];
      posArr[i * 3] = px + nx * off;
      posArr[i * 3 + 1] = py + ny * off;
      posArr[i * 3 + 2] = pz + nz * off;
    }
    recomputeShellNormals();
    geo.attributes.position.needsUpdate = true;
    geo.attributes.normal.needsUpdate = true;

    for (const fn of strapUpdaters) fn(skinAt, skinN);

    placeOnSkin(backBow.group, skinAt, vBow, vBowUp, vBowR, 0.0044, true);
    placeOnSkin(neckBow.group, skinAt, vNeck, vNeckUp, vNeckR, 0.0042, true);
    if (hasPrevBow) {
      const dx = THREE.MathUtils.clamp((backBow.group.position.x - _prevBow.x) * 8.0, -0.25, 0.25);
      const dy = THREE.MathUtils.clamp((backBow.group.position.y - _prevBow.y) * 6.0, -0.12, 0.12);
      backBow.tailL.rotation.z = dx;
      backBow.tailR.rotation.z = dx * 0.85;
      backBow.tailL.rotation.x = Math.max(-0.04, dy);
      backBow.tailR.rotation.x = Math.max(-0.04, dy * 0.9);
    }
    _prevBow.copy(backBow.group.position);
    hasPrevBow = true;

    placeOnSkin(chestClasp, skinAt, vChest, vChestUp, vChestR, 0.0056, false, 0);
    placeOnSkin(hipClaspL, skinAt, vHipL, vHipLUp, vHipLR, 0.0042, false, 0.72);
    placeOnSkin(hipClaspR, skinAt, vHipR, vHipRUp, vHipRR, 0.0042, false, -0.72);
  }

  // what is left when only the bottom is worn, under a dress
  const allIndex = geo.index, lowIndex = new THREE.BufferAttribute(Uint32Array.from(meshIdx.filter((_, i) => { const t = i - (i % 3); return [0, 1, 2].every((k) => bRestY[meshIdx[t + k]] < (gluteY + bustY) / 2); })), 1);
  const ofTop = [...topStraps, backBow.group, neckBow.group, chestClasp];
  function setVisible(visible, { top = true } = {}) {
    group.visible = Boolean(visible);
    geo.setIndex(top ? allIndex : lowIndex);
    for (const o of ofTop) o.visible = top;
    if (!visible) hasPrevBow = false;
  }

  setVisible(false);

  return {
    group,
    mesh: shellMesh,
    materials: [fabricMat, stringMat, silverMat, pearlMat],
    update,
    setVisible,
  };
}
